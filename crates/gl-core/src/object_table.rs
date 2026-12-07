//! `ObjectTable<T>`: the GL-name-keyed arena of one object type.

use std::collections::BTreeMap;

/// How far past the end of the dense array a name may lie and still extend it (names further out are kept in the sparse map,
/// so binding one huge name does not allocate an array up to it).
const DENSE_GAP: usize = 4096;

/// A number no other object of the process had or will have (from 1): the identity of an object behind a name, for caches
/// keyed by name that must not serve an object made under the same name later (`glBindTexture` of a deleted name in a
/// compatibility context, names generated again after wrapping).
pub(crate) fn next_object_uid() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// What a name stands for.
#[derive(Debug)]
enum Slot<T> {
    /// Not a name (never generated, or deleted).
    Free,
    /// Generated or reserved, no object yet.
    Reserved,
    Object(Box<T>),
}

/// Objects by GL name (names start at 1). A name can be reserved without an object (`glGen*`, or a bind of a
/// name that was never generated): `glIs*` is false for it until the object is created.
///
/// Draws look up their textures, programs and buffers by name, so the names (small, mostly consecutive integers) index an
/// array; names far beyond its end live in a map. Every name of the map is at or past the array's end, so iteration in
/// name order is the array and then the map.
#[derive(Debug)]
pub struct ObjectTable<T> {
    /// The array ends at the highest name that is still a name (deleting the last names shrinks it, so names that only come
    /// and go, as the vertex array and buffer of a draw that makes its own, do not grow it).
    dense: Vec<Slot<T>>,
    /// The `Slot::Object`s in `dense`: iteration stops after this many, so it costs the objects there are, not the names there
    /// have been.
    dense_objects: usize,
    sparse: BTreeMap<u32, Option<T>>,
    next: u32,
}

impl<T> Default for ObjectTable<T> {
    fn default() -> Self {
        ObjectTable { dense: Vec::new(), dense_objects: 0, sparse: BTreeMap::new(), next: 1 }
    }
}

impl<T> ObjectTable<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes the array reach `name` when that is not far past its end (moving the map's names it now covers).
    fn extend_to(&mut self, name: u32) {
        let need = name as usize + 1;
        if need <= self.dense.len() || need > self.dense.len() + DENSE_GAP {
            return;
        }
        self.dense.resize_with(need, || Slot::Free);
        while let Some(entry) = self.sparse.first_entry() {
            let k = *entry.key() as usize;
            if k >= self.dense.len() {
                break;
            }
            self.dense[k] = match entry.remove() {
                Some(o) => {
                    self.dense_objects += 1;
                    Slot::Object(Box::new(o))
                }
                None => Slot::Reserved,
            };
        }
    }

    /// Reserves `n` unused names (increasing), without objects.
    pub fn gen_names(&mut self, n: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let name = self.next;
            self.next = self.next.wrapping_add(1).max(1);
            if !self.is_name(name) {
                self.reserve(name);
                out.push(name);
            }
        }
        out
    }

    /// Reserves a specific name (no effect when it is in use); false for name 0.
    pub fn reserve(&mut self, name: u32) -> bool {
        if name == 0 {
            return false;
        }
        self.extend_to(name);
        match self.dense.get_mut(name as usize) {
            Some(s @ Slot::Free) => *s = Slot::Reserved,
            Some(_) => {}
            None => {
                self.sparse.entry(name).or_insert(None);
            }
        }
        true
    }

    /// Creates the object of `name` (reserving the name), returning the previous object.
    pub fn insert(&mut self, name: u32, obj: T) -> Option<T> {
        debug_assert!(name != 0, "object name 0");
        self.extend_to(name);
        match self.dense.get_mut(name as usize) {
            Some(s) => match std::mem::replace(s, Slot::Object(Box::new(obj))) {
                Slot::Object(old) => Some(*old),
                _ => {
                    self.dense_objects += 1;
                    None
                }
            },
            None => self.sparse.insert(name, Some(obj)).flatten(),
        }
    }

    #[inline]
    pub fn get(&self, name: u32) -> Option<&T> {
        match self.dense.get(name as usize) {
            Some(Slot::Object(o)) => Some(o),
            Some(_) => None,
            None if self.sparse.is_empty() => None,
            None => self.sparse.get(&name)?.as_ref(),
        }
    }

    #[inline]
    pub fn get_mut(&mut self, name: u32) -> Option<&mut T> {
        match self.dense.get_mut(name as usize) {
            Some(Slot::Object(o)) => Some(o),
            Some(_) => None,
            None if self.sparse.is_empty() => None,
            None => self.sparse.get_mut(&name)?.as_mut(),
        }
    }

    /// Deletes the name and its object.
    pub fn remove(&mut self, name: u32) -> Option<T> {
        match self.dense.get_mut(name as usize) {
            Some(s) => {
                let old = match std::mem::replace(s, Slot::Free) {
                    Slot::Object(o) => {
                        self.dense_objects -= 1;
                        Some(*o)
                    }
                    _ => None,
                };
                // (Every name of the map lies at or past the array's end, which only moves down here.)
                while matches!(self.dense.last(), Some(Slot::Free)) {
                    self.dense.pop();
                }
                old
            }
            None => self.sparse.remove(&name)?,
        }
    }

    /// Whether the name was generated or reserved (or has an object).
    pub fn is_name(&self, name: u32) -> bool {
        match self.dense.get(name as usize) {
            Some(s) => !matches!(s, Slot::Free),
            None => self.sparse.contains_key(&name),
        }
    }

    /// Whether the name has an object.
    pub fn is_object(&self, name: u32) -> bool {
        self.get(name).is_some()
    }

    /// The objects in name order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)> {
        let dense = self
            .dense
            .iter()
            .enumerate()
            .filter_map(|(n, s)| match s {
                Slot::Object(o) => Some((n as u32, &**o)),
                _ => None,
            })
            .take(self.dense_objects);
        dense.chain(self.sparse.iter().filter_map(|(n, o)| o.as_ref().map(|o| (*n, o))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_objects() {
        let mut t: ObjectTable<&str> = ObjectTable::new();
        assert_eq!(t.gen_names(3), vec![1, 2, 3]);
        assert!(t.is_name(2) && !t.is_object(2));
        assert_eq!(t.insert(2, "two"), None);
        assert!(t.is_object(2));
        assert_eq!(t.get(2), Some(&"two"));
        *t.get_mut(2).unwrap() = "deux";
        assert_eq!(t.get(2), Some(&"deux"));
        assert_eq!(t.get(1), None);
        assert_eq!(t.insert(2, "zwei"), Some("deux"));
        assert_eq!(t.remove(2), Some("zwei"));
        assert!(!t.is_name(2));
        assert_eq!(t.remove(2), None);
    }

    #[test]
    fn reserve_skips_used_names() {
        let mut t: ObjectTable<u8> = ObjectTable::new();
        assert!(!t.reserve(0));
        assert!(t.reserve(2));
        t.insert(3, 9);
        assert_eq!(t.gen_names(3), vec![1, 4, 5]);
        let all: Vec<_> = t.iter().collect();
        assert_eq!(all, vec![(3, &9)]);
    }

    #[test]
    fn far_names_are_sparse_and_move_into_the_array() {
        let mut t: ObjectTable<u32> = ObjectTable::new();
        let far = 1_000_000;
        t.insert(far, 7);
        t.reserve(far + 5);
        assert!(t.dense.len() < 10);
        assert_eq!(t.get(far), Some(&7));
        assert!(t.is_name(far + 5) && !t.is_object(far + 5));
        t.insert(u32::MAX, 9);
        assert_eq!(t.get(u32::MAX), Some(&9));
        // Names approach the far ones step by step: the array reaches them and takes them over.
        let mut n = 1;
        while n < far + 10 {
            n += DENSE_GAP as u32 / 2;
            t.reserve(n.min(far + 9));
        }
        assert!(t.dense.len() > far as usize);
        assert!(t.sparse.len() == 1);
        assert_eq!(t.get(far), Some(&7));
        assert!(t.is_name(far + 5) && !t.is_object(far + 5));
        assert_eq!(t.get(u32::MAX), Some(&9));
        let all: Vec<_> = t.iter().map(|(n, v)| (n, *v)).collect();
        assert_eq!(all, vec![(far, 7), (u32::MAX, 9)]);
        assert_eq!(t.remove(far), Some(7));
        assert_eq!(t.remove(u32::MAX), Some(9));
        assert!(!t.is_name(far) && !t.is_name(u32::MAX));
    }

    #[test]
    fn names_that_come_and_go_do_not_grow_the_table() {
        // A draw that makes a buffer and a vertex array of its own and deletes both: millions of names, a few objects.
        let mut t: ObjectTable<u32> = ObjectTable::new();
        t.insert(t.next, 0);
        let keep = t.next;
        t.next += 1;
        for round in 0..3 * DENSE_GAP as u32 {
            let n = t.gen_names(2);
            t.insert(n[0], round);
            t.insert(n[1], round);
            assert_eq!(t.iter().count(), 3);
            assert!(t.dense.len() <= 2 * DENSE_GAP + 8, "{}", t.dense.len());
            t.remove(n[0]);
            t.remove(n[1]);
        }
        assert_eq!(t.iter().map(|(n, _)| n).collect::<Vec<_>>(), vec![keep]);
        assert!(t.dense.len() <= 2 && t.sparse.is_empty());
    }

    #[test]
    fn iteration_costs_the_objects() {
        let mut t: ObjectTable<u32> = ObjectTable::new();
        for n in t.gen_names(1000) {
            t.insert(n, n);
        }
        for n in 1..=1000 {
            if n != 500 && n != 1000 {
                t.remove(n);
            }
        }
        assert_eq!(t.dense_objects, 2);
        assert_eq!(t.iter().collect::<Vec<_>>(), vec![(500, &500), (1000, &1000)]);
        t.remove(1000);
        assert_eq!(t.dense.len(), 501);
        assert_eq!(t.iter().collect::<Vec<_>>(), vec![(500, &500)]);
    }
}
