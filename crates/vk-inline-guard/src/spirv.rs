//! The SPIR-V side of the layer: finds call graphs whose full inlining explodes and marks the fewest call targets
//! `DontInline` that bound it.
//!
//! Drivers inline every function call before register allocation (NVIDIA's NVVM does, whatever the module asks for
//! unless a function carries `DontInline`). A call graph where each function calls the next one twice is linear in
//! the module but exponential once inlined: Piglit's `glsl-*-inline-explosion` (64 levels) makes the NVIDIA compiler
//! allocate tens of gigabytes. Tint writes every function with `FunctionControlMaskNone`, and the generated WGSL has
//! no way to ask for anything else, so the layer patches the SPIR-V the driver receives.
//!
//! Ordinary modules are returned untouched: only when full inlining of the entry points would exceed
//! [`TRIGGER`] instructions are functions marked, bottom-up, so that no function grows beyond [`LIMIT`]
//! instructions with its inlinable callees expanded, and only when inlining multiplies the module's size by more than
//! [`GROWTH`] (a large straight-line function is not a call explosion).
//!
//! Functions that reach subgroup operations, barriers or `OpKill` (themselves or through their callees) are never
//! marked: they depend on the invocations that run them together, and the NVIDIA driver loses the device on a
//! geometry stage (emulated as compute) whose emulated subgroup reduction runs as a real call.

use std::collections::HashMap;

/// Total instructions of all entry points with every call inlined above which the module is patched: only a real explosion. Kept calls are not
/// harmless on the NVIDIA driver: modules that inline to 120 to 234 thousand instructions (the shaders that read images by hand, emulated stages)
/// compile in seconds as they are, and with functions marked they lose the device, read wrong values or crash the compiler, whichever functions are
/// marked. (The `subgroups` `dvec3` / `dvec4` cases this once was lower for take as long unmarked now.)
pub const TRIGGER: u64 = 2 << 20;
/// Growth of the module by full inlining below which it is not patched.
pub const GROWTH: u64 = 8;
/// Instructions a function may reach with its inlinable callees expanded, once the module is patched.
pub const LIMIT: u64 = 1024;

const MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const FUNCTION_CONTROL_INLINE: u32 = 0x1;
const FUNCTION_CONTROL_DONT_INLINE: u32 = 0x2;
const OP_KILL: u32 = 252;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_MEMORY_BARRIER: u32 = 225;

/// Instructions that tie a function to the invocations executing it together (see the module documentation).
fn is_collective(op: u32) -> bool {
    // OpKill, OpTerminateInvocation, OpDemoteToHelperInvocation, the barriers, OpGroup*, OpGroupNonUniform*,
    // OpSubgroup*KHR.
    matches!(op, OP_KILL | 4416 | 5380 | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | 259..=270 | 333..=366 | 4421..=4431)
}

struct Function {
    /// Word index of the `OpFunction` instruction.
    at: usize,
    /// Instructions of the body.
    size: u64,
    /// Callee function id -> number of call sites.
    calls: Vec<(u32, u64)>,
    /// Contains a collective instruction ([`is_collective`]).
    collective: bool,
}

/// The patched module, or `None` when the module is left as it is (not SPIR-V, malformed, or not explosive).
pub fn guard(words: &[u32]) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != MAGIC {
        return None;
    }
    let mut functions: HashMap<u32, Function> = HashMap::new();
    let mut entries: Vec<u32> = Vec::new();
    let mut current: Option<u32> = None;
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if count == 0 || at + count > words.len() {
            return None;
        }
        match op {
            OP_ENTRY_POINT if count >= 3 => entries.push(words[at + 2]),
            OP_FUNCTION if count >= 5 => {
                let id = words[at + 2];
                functions.insert(id, Function { at, size: 0, calls: Vec::new(), collective: false });
                current = Some(id);
            }
            OP_FUNCTION_END => current = None,
            _ => {}
        }
        if let Some(f) = current.and_then(|id| functions.get_mut(&id)) {
            f.size += 1;
            f.collective |= is_collective(op);
            if op == OP_FUNCTION_CALL && count >= 4 {
                let callee = words[at + 3];
                match f.calls.iter_mut().find(|(c, _)| *c == callee) {
                    Some((_, n)) => *n += 1,
                    None => f.calls.push((callee, 1)),
                }
            }
        }
        at += count;
    }

    // Callees before callers (SPIR-V forbids recursion; a cycle in a malformed module is cut where it is found).
    let mut order: Vec<u32> = Vec::new();
    let mut state: HashMap<u32, u8> = HashMap::new();
    let mut ids: Vec<u32> = functions.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        post_order(id, &functions, &mut state, &mut order);
    }

    // Full inlining, and which functions reach a collective instruction.
    let mut full: HashMap<u32, u64> = HashMap::new();
    let mut collective: HashMap<u32, bool> = HashMap::new();
    for id in &order {
        let f = &functions[id];
        let c = f.collective || f.calls.iter().any(|(c, _)| collective.get(c).copied().unwrap_or(false));
        collective.insert(*id, c);
        let s = f.calls.iter().fold(f.size, |s, (c, n)| s.saturating_add(n.saturating_mul(full.get(c).copied().unwrap_or(1))));
        full.insert(*id, s);
    }
    let total = entries.iter().fold(0u64, |t, e| t.saturating_add(full.get(e).copied().unwrap_or(0)));
    let module = functions.values().fold(0u64, |t, f| t.saturating_add(f.size));
    if total <= TRIGGER || total <= module.saturating_mul(GROWTH) {
        return None;
    }

    // Bottom-up: mark the largest expanded callees of each function until it fits.
    let mut size: HashMap<u32, u64> = HashMap::new();
    let mut dont: Vec<u32> = Vec::new();
    for id in &order {
        let f = &functions[id];
        let cost = |c: u32, size: &HashMap<u32, u64>, dont: &[u32]| if dont.contains(&c) { 1 } else { size.get(&c).copied().unwrap_or(1) };
        loop {
            let s = f.calls.iter().fold(f.size, |s, (c, n)| s.saturating_add(n.saturating_mul(cost(*c, &size, &dont))));
            if s <= LIMIT {
                size.insert(*id, s);
                break;
            }
            let worst = f
                .calls
                .iter()
                .filter(|(c, _)| !dont.contains(c) && functions.contains_key(c) && !collective[c])
                .max_by_key(|(c, n)| n.saturating_mul(cost(*c, &size, &dont)))
                .map(|(c, _)| *c);
            match worst {
                Some(c) => dont.push(c),
                None => {
                    size.insert(*id, s);
                    break;
                }
            }
        }
    }
    if dont.is_empty() {
        return None;
    }
    let mut out = words.to_vec();
    for id in dont {
        let control = &mut out[functions[&id].at + 3];
        *control = (*control & !FUNCTION_CONTROL_INLINE) | FUNCTION_CONTROL_DONT_INLINE;
    }
    Some(out)
}

fn post_order(id: u32, functions: &HashMap<u32, Function>, state: &mut HashMap<u32, u8>, order: &mut Vec<u32>) {
    // 1: on the stack, 2: done.
    if state.contains_key(&id) {
        return;
    }
    state.insert(id, 1);
    if let Some(f) = functions.get(&id) {
        for (c, _) in &f.calls {
            if functions.contains_key(c) {
                post_order(*c, functions, state, order);
            }
        }
    }
    state.insert(id, 2);
    order.push(id);
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOID: u32 = 1;
    const FN_TYPE: u32 = 2;

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![((operands.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(operands);
        v
    }

    /// A module with `levels + 1` functions: function `i` (id 10 + i) calls function `i + 1` `fanout` times; the last
    /// one has `leaf` body instructions. Function 0 is the entry point.
    fn chain(levels: u32, fanout: u32, leaf: u32) -> Vec<u32> {
        let mut w = vec![MAGIC, 0x0001_0300, 0, 100, 0];
        w.extend(inst(OP_ENTRY_POINT, &[4, 10, 0x6e69_616d, 0]));
        for i in 0..=levels {
            let id = 10 + i;
            w.extend(inst(OP_FUNCTION, &[VOID, id, 0, FN_TYPE]));
            w.extend(inst(248, &[50 + i])); // OpLabel
            if i < levels {
                for k in 0..fanout {
                    w.extend(inst(OP_FUNCTION_CALL, &[VOID, 1000 + i * 8 + k, id + 1]));
                }
            } else {
                for _ in 0..leaf {
                    w.extend(inst(0, &[])); // OpNop
                }
            }
            w.extend(inst(253, &[])); // OpReturn
            w.extend(inst(OP_FUNCTION_END, &[]));
        }
        w
    }

    fn controls(w: &[u32]) -> Vec<u32> {
        let mut v = Vec::new();
        let mut at = 5;
        while at < w.len() {
            if w[at] & 0xffff == OP_FUNCTION {
                v.push(w[at + 3]);
            }
            at += (w[at] >> 16) as usize;
        }
        v
    }

    #[test]
    fn ordinary_modules_are_untouched() {
        assert_eq!(guard(&chain(8, 2, 10)), None, "2^8 copies of a small leaf");
        assert_eq!(guard(&chain(3, 1, 100_000)), None, "a large straight-line function is not a call explosion");
        assert_eq!(guard(&[1, 2, 3]), None, "not SPIR-V");
        let mut bad = chain(2, 2, 1);
        bad[5] = (100 << 16) | OP_ENTRY_POINT;
        assert_eq!(guard(&bad), None, "an instruction running past the end");
    }

    #[test]
    fn explosive_chain_gets_dont_inline() {
        // Piglit's inline-explosion: 64 levels, two calls each.
        let w = chain(64, 2, 1);
        let out = guard(&w).expect("patched");
        assert_eq!(out.len(), w.len(), "only control words change");
        let c = controls(&out);
        let marked = c.iter().filter(|c| **c & FUNCTION_CONTROL_DONT_INLINE != 0).count();
        assert!((64 / 13..20).contains(&marked), "a cut every ~12 levels, got {marked}: {c:?}");
        assert_eq!(c[0], 0, "the entry point is never marked");
        // Every function now fits the limit with its inlinable callees expanded (sizes count OpFunction, OpLabel,
        // the calls and OpReturn: 5 for a caller, 4 for the leaf).
        let mut size = vec![0u64; 65];
        for i in (0..=64).rev() {
            size[i] = if i == 64 { 4 } else { 5 + 2 * if c[i + 1] != 0 { 1 } else { size[i + 1] } };
            assert!(size[i] <= LIMIT, "function {i} expands to {}", size[i]);
        }
    }

    #[test]
    fn collective_functions_are_not_marked() {
        // The same explosive chain, with a subgroup operation (OpGroupNonUniformIAdd) in the leaf: every function
        // reaches it, so none is marked.
        let mut w = chain(64, 2, 0);
        let leaf_end = w.len() - 2; // before OpReturn, OpFunctionEnd
        w.splice(leaf_end..leaf_end, inst(349, &[3, 900, 4, 0, 901]));
        assert_eq!(guard(&w), None);
    }

    #[test]
    fn inline_hint_is_replaced() {
        let mut w = chain(40, 2, 1);
        let mut at = 5;
        while at < w.len() {
            if w[at] & 0xffff == OP_FUNCTION {
                w[at + 3] = FUNCTION_CONTROL_INLINE;
            }
            at += (w[at] >> 16) as usize;
        }
        let c = controls(&guard(&w).expect("patched"));
        assert!(c.contains(&FUNCTION_CONTROL_DONT_INLINE));
        assert!(!c.contains(&(FUNCTION_CONTROL_INLINE | FUNCTION_CONTROL_DONT_INLINE)));
    }

    #[test]
    fn wide_fan_out_of_a_large_helper() {
        // Called from a great many sites: linear, but too large once inlined.
        assert_eq!(guard(&chain(1, 200, 300)), None, "some calls of a large helper");
        let c = controls(&guard(&chain(1, 8000, 300)).expect("patched"));
        assert_eq!(c, vec![0, FUNCTION_CONTROL_DONT_INLINE]);
    }
}
