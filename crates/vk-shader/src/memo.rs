//! The results of the generators for the inputs they were given lately. An application creates a pipeline for each variant of its
//! state (a conformance test makes thousands) from the same few modules, and each pipeline would translate them again. The results are
//! plain text, so every pipeline shares them.

use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;

use crate::prerast::StageRef;
use crate::spirv::storage_tiers;
use crate::Robust;

/// The bytes of inputs and results a memo keeps; the oldest go first.
const BUDGET: usize = 64 << 20;

/// What the inputs of a generator weigh besides their modules (a binding map, a configuration).
pub(crate) const SMALL_INPUTS: usize = 8 << 10;

struct Entry<K, V> {
    hash: u64,
    key: K,
    value: V,
    bytes: usize,
}

struct Memory<K, V> {
    list: VecDeque<Entry<K, V>>,
    bytes: usize,
}

/// Recent results, found by the hash of their inputs and then by comparing the inputs, so a collision never gives another input's result.
pub(crate) struct Memo<K, V> {
    memory: Mutex<Memory<K, V>>,
}

impl<K: PartialEq, V: Clone> Memo<K, V> {
    pub(crate) const fn new() -> Memo<K, V> {
        Memo { memory: Mutex::new(Memory { list: VecDeque::new(), bytes: 0 }) }
    }

    /// The result for `key` (`hash` is of the same inputs; `bytes` is what they weigh): the one kept, else what `make` returns, which is
    /// kept when it is not an error. `weight` is the size of a result.
    pub(crate) fn get_or_make<E>(&self, hash: u64, key: K, bytes: usize, weight: fn(&V) -> usize, make: impl FnOnce() -> Result<V, E>) -> Result<V, E> {
        if let Some(e) = self.lock().list.iter().find(|e| e.hash == hash && e.key == key) {
            return Ok(e.value.clone());
        }
        // (Made outside the lock: a translation takes long, and the others may make theirs meanwhile.)
        let value = make()?;
        let bytes = bytes + weight(&value);
        if bytes <= BUDGET / 4 {
            let mut m = self.lock();
            while m.bytes + bytes > BUDGET {
                let Some(old) = m.list.pop_front() else { break };
                m.bytes -= old.bytes;
            }
            m.bytes += bytes;
            m.list.push_back(Entry { hash, key, value: value.clone(), bytes });
        }
        Ok(value)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Memory<K, V>> {
        self.memory.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What a generator reads of a shader module (and the storage texture tiers of the device, which the translation depends on).
#[derive(Clone, PartialEq)]
pub(crate) struct ModuleKey {
    words: Vec<u32>,
    entry: String,
    spec: Vec<(u32, Vec<u8>)>,
    robust: Robust,
    tiers: (bool, bool),
}

impl ModuleKey {
    pub(crate) fn new(words: &[u32], entry: &str, spec: &HashMap<u32, Vec<u8>>, robust: Robust) -> ModuleKey {
        let mut spec: Vec<(u32, Vec<u8>)> = spec.iter().map(|(k, v)| (*k, v.clone())).collect();
        spec.sort();
        ModuleKey { words: words.to_vec(), entry: entry.to_string(), spec, robust, tiers: storage_tiers() }
    }

    pub(crate) fn of(stage: &StageRef) -> ModuleKey {
        ModuleKey::new(stage.words, stage.entry, stage.spec, stage.robust)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.words.len() * 4 + self.entry.len() + self.spec.iter().map(|(_, v)| v.len() + 4).sum::<usize>()
    }

    /// Adds the module to a hash (a few words from along it: the keys are compared in full afterwards).
    pub(crate) fn hash_into(&self, h: &mut DefaultHasher) {
        self.words.len().hash(h);
        self.entry.hash(h);
        for w in self.words.iter().step_by((self.words.len() / 32).max(1)) {
            w.hash(h);
        }
        self.spec.hash(h);
    }
}

/// The hash of the module `key` and `other` things (the keys are compared in full afterwards).
pub(crate) fn module_hash(key: &ModuleKey, other: impl Hash) -> u64 {
    hash_of(|h| {
        key.hash_into(h);
        other.hash(h);
    })
}

/// A hash of what `add` puts in.
pub(crate) fn hash_of(add: impl FnOnce(&mut DefaultHasher)) -> u64 {
    let mut h = DefaultHasher::new();
    add(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn weight(v: &String) -> usize {
        v.len()
    }

    #[test]
    fn equal_inputs_are_made_once_and_others_again() {
        let memo: Memo<u32, String> = Memo::new();
        let made = Cell::new(0);
        let make = |s: &str| {
            made.set(made.get() + 1);
            Ok::<String, ()>(s.to_string())
        };
        assert_eq!(memo.get_or_make(1, 7, 0, weight, || make("a")), Ok("a".to_string()));
        assert_eq!(memo.get_or_make(1, 7, 0, weight, || make("b")), Ok("a".to_string()));
        assert_eq!(made.get(), 1);
        // (The same hash and another input is another entry.)
        assert_eq!(memo.get_or_make(1, 8, 0, weight, || make("c")), Ok("c".to_string()));
        assert_eq!(memo.get_or_make(1, 7, 0, weight, || make("d")), Ok("a".to_string()));
        assert_eq!(made.get(), 2);
    }

    #[test]
    fn a_failure_is_not_kept() {
        let memo: Memo<u32, String> = Memo::new();
        assert_eq!(memo.get_or_make(1, 1, 0, weight, || Err::<String, &str>("no")), Err("no"));
        assert_eq!(memo.get_or_make(1, 1, 0, weight, || Ok::<String, &str>("yes".to_string())), Ok("yes".to_string()));
    }

    #[test]
    fn the_oldest_results_go_when_the_budget_is_spent() {
        let memo: Memo<u32, String> = Memo::new();
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Ok::<String, ()>(String::new())
        };
        // (Each takes a quarter of the budget: the fifth pushes the first out.)
        for k in 0..5 {
            memo.get_or_make(k, k as u32, BUDGET / 4, weight, make).unwrap();
        }
        assert_eq!(made.get(), 5);
        memo.get_or_make(4, 4, BUDGET / 4, weight, make).unwrap();
        assert_eq!(made.get(), 5);
        memo.get_or_make(0, 0, BUDGET / 4, weight, make).unwrap();
        assert_eq!(made.get(), 6);
    }

    #[test]
    fn a_result_that_would_fill_the_budget_is_not_kept() {
        let memo: Memo<u32, String> = Memo::new();
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Ok::<String, ()>(String::new())
        };
        memo.get_or_make(1, 1, BUDGET, weight, make).unwrap();
        memo.get_or_make(1, 1, BUDGET, weight, make).unwrap();
        assert_eq!(made.get(), 2);
    }

    #[test]
    fn the_spec_constants_of_a_module_key_do_not_depend_on_their_order() {
        let a: HashMap<u32, Vec<u8>> = [(1, vec![1]), (2, vec![2])].into_iter().collect();
        let b: HashMap<u32, Vec<u8>> = [(2, vec![2]), (1, vec![1])].into_iter().collect();
        assert!(ModuleKey::new(&[1, 2, 3], "main", &a, Robust::default()) == ModuleKey::new(&[1, 2, 3], "main", &b, Robust::default()));
        assert!(ModuleKey::new(&[1, 2, 3], "main", &a, Robust::default()) != ModuleKey::new(&[1, 2, 4], "main", &a, Robust::default()));
    }
}
