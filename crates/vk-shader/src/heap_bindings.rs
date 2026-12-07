//! Descriptor heaps (`VK_EXT_descriptor_heap`): a pipeline made for a heap has no layout. The mappings of its stages say where
//! the descriptors of each (set, binding) are, and a mapping applies to the kinds of resource its mask names, so two variables of
//! a module may share a set and a binding (a storage image and a uniform block at binding 0 of set 0). Everything after the
//! frontend identifies a descriptor by its set and binding: [`heap_variables`] lists the descriptor variables of a module with
//! the kind of resource each is, and [`retarget_bindings`] gives them the sets and bindings the pipeline made for them.

use std::collections::{HashMap, HashSet};

/// `VkSpirvResourceTypeFlagBitsEXT`.
pub const RESOURCE_SAMPLER: u32 = 0x1;
pub const RESOURCE_SAMPLED_IMAGE: u32 = 0x2;
pub const RESOURCE_READ_ONLY_IMAGE: u32 = 0x4;
pub const RESOURCE_READ_WRITE_IMAGE: u32 = 0x8;
pub const RESOURCE_COMBINED_SAMPLED_IMAGE: u32 = 0x10;
pub const RESOURCE_UNIFORM_BUFFER: u32 = 0x20;
pub const RESOURCE_READ_ONLY_STORAGE_BUFFER: u32 = 0x40;
pub const RESOURCE_READ_WRITE_STORAGE_BUFFER: u32 = 0x80;

const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_UNTYPED_VARIABLE: u32 = 4418;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;

const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;

/// A variable of a module that a descriptor backs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapVariable {
    pub id: u32,
    pub set: u32,
    pub binding: u32,
    /// The `RESOURCE_*` bit of the kind of resource the variable is.
    pub class: u32,
    /// The length of the array of descriptors the variable is (1 when it is not an array, 0 when the array is unbounded).
    pub count: u32,
}

#[derive(Clone, Copy)]
enum Ty {
    Sampler,
    Image { sampled: u32 },
    SampledImage,
    Array(u32, u32),
    Struct(u32),
    Other,
}

/// The instructions of a module after its header: `(opcode, words)`, the first word of `words` being the head.
fn instructions(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let head = *words.get(at)?;
        let n = (head >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return None;
        }
        let w = &words[at..at + n];
        at += n;
        Some((head & 0xffff, w))
    })
}

/// The descriptor variables of `words` (those with a set and a binding).
pub fn heap_variables(words: &[u32]) -> Vec<HeapVariable> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Vec::new();
    }
    let mut types: HashMap<u32, Ty> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    // (Each variable: its id, the type it holds and its storage class.)
    let mut variables: Vec<(u32, Option<u32>, u32)> = Vec::new();
    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    let mut block: HashMap<u32, bool> = HashMap::new();
    let mut read_only: HashMap<u32, bool> = HashMap::new();
    let mut members_read_only: HashMap<u32, u32> = HashMap::new();
    for (op, w) in instructions(words) {
        match op {
            OP_TYPE_SAMPLER if w.len() >= 2 => {
                types.insert(w[1], Ty::Sampler);
            }
            OP_TYPE_IMAGE if w.len() >= 9 => {
                types.insert(w[1], Ty::Image { sampled: w[7] });
            }
            OP_TYPE_SAMPLED_IMAGE if w.len() >= 3 => {
                types.insert(w[1], Ty::SampledImage);
            }
            OP_TYPE_ARRAY if w.len() >= 4 => {
                types.insert(w[1], Ty::Array(w[2], constants.get(&w[3]).copied().unwrap_or(1)));
            }
            OP_TYPE_RUNTIME_ARRAY if w.len() >= 3 => {
                types.insert(w[1], Ty::Array(w[2], 0));
            }
            OP_TYPE_STRUCT if w.len() >= 2 => {
                types.insert(w[1], Ty::Struct(w.len() as u32 - 2));
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], w[3]);
            }
            OP_CONSTANT if w.len() >= 4 => {
                constants.insert(w[2], w[3]);
            }
            OP_VARIABLE if w.len() >= 4 => variables.push((w[2], pointers.get(&w[1]).copied(), w[3])),
            // (A variable of an untyped pointer says what it holds itself.)
            OP_UNTYPED_VARIABLE if w.len() >= 5 => variables.push((w[2], Some(w[4]), w[3])),
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_DESCRIPTOR_SET => {
                set_of.insert(w[1], w[3]);
            }
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_BINDING => {
                binding_of.insert(w[1], w[3]);
            }
            OP_DECORATE if w.len() >= 3 && w[2] == DECORATION_BLOCK => {
                block.insert(w[1], false);
            }
            OP_DECORATE if w.len() >= 3 && w[2] == DECORATION_BUFFER_BLOCK => {
                block.insert(w[1], true);
            }
            OP_DECORATE if w.len() >= 3 && w[2] == DECORATION_NON_WRITABLE => {
                read_only.insert(w[1], true);
            }
            OP_MEMBER_DECORATE if w.len() >= 4 && w[3] == DECORATION_NON_WRITABLE => {
                *members_read_only.entry(w[1]).or_default() += 1;
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    for &(id, pointee, class) in &variables {
        if !matches!(class, STORAGE_UNIFORM_CONSTANT | STORAGE_UNIFORM | STORAGE_STORAGE_BUFFER) {
            continue;
        }
        let (Some(&set), Some(&binding)) = (set_of.get(&id), binding_of.get(&id)) else { continue };
        let Some(pointee) = pointee else { continue };
        let mut ty = types.get(&pointee).copied().unwrap_or(Ty::Other);
        let mut inner = pointee;
        let mut count = 1u32;
        let mut unbounded = false;
        while let Ty::Array(elem, n) = ty {
            unbounded |= n == 0;
            count = count.saturating_mul(n.max(1));
            inner = elem;
            ty = types.get(&elem).copied().unwrap_or(Ty::Other);
        }
        let storage = |members: u32| {
            if read_only.contains_key(&id) || (members > 0 && members_read_only.get(&inner) == Some(&members)) {
                RESOURCE_READ_ONLY_STORAGE_BUFFER
            } else {
                RESOURCE_READ_WRITE_STORAGE_BUFFER
            }
        };
        let kind = match (ty, class) {
            (Ty::Sampler, _) => RESOURCE_SAMPLER,
            (Ty::SampledImage, _) => RESOURCE_COMBINED_SAMPLED_IMAGE,
            (Ty::Image { sampled: 2, .. }, _) if read_only.contains_key(&id) => RESOURCE_READ_ONLY_IMAGE,
            (Ty::Image { sampled: 2, .. }, _) => RESOURCE_READ_WRITE_IMAGE,
            (Ty::Image { .. }, _) => RESOURCE_SAMPLED_IMAGE,
            (Ty::Struct(members), STORAGE_STORAGE_BUFFER) => storage(members),
            (Ty::Struct(members), STORAGE_UNIFORM) if block.get(&inner) == Some(&true) => storage(members),
            (Ty::Struct(_), STORAGE_UNIFORM) => RESOURCE_UNIFORM_BUFFER,
            _ => continue,
        };
        out.push(HeapVariable { id, set, binding, class: kind, count: if unbounded { 0 } else { count } });
    }
    out
}

/// `words` with the set and the binding of each variable `target` names (`target(variable)` is its new `(set, binding)`)
/// replaced; `None` when no variable changes.
pub fn retarget_bindings(words: &[u32], target: &mut dyn FnMut(&HeapVariable) -> Option<(u32, u32)>) -> Option<Vec<u32>> {
    let moves: HashMap<u32, (u32, u32)> = heap_variables(words).iter().filter_map(|v| target(v).map(|t| (v.id, t))).collect();
    if moves.is_empty() {
        return None;
    }
    let mut out = words.to_vec();
    let mut at = 5;
    let mut changed = false;
    while at < out.len() {
        let head = out[at];
        let (op, n) = (head & 0xffff, (head >> 16) as usize);
        if n == 0 || at + n > out.len() {
            return None;
        }
        if op == OP_DECORATE && n >= 4 {
            if let Some(&(set, binding)) = moves.get(&out[at + 1]) {
                match out[at + 2] {
                    DECORATION_DESCRIPTOR_SET => {
                        changed |= out[at + 3] != set;
                        out[at + 3] = set;
                    }
                    DECORATION_BINDING => {
                        changed |= out[at + 3] != binding;
                        out[at + 3] = binding;
                    }
                    _ => {}
                }
            }
        }
        at += n;
    }
    changed.then_some(out)
}

/// `words` with the arrays of descriptors that `collapse` accepts made arrays of one element, for arrays whose every element is the
/// same descriptor (a heap mapping with an array stride of 0): the variable needs one binding, and each access chain that
/// indexes it indexes element 0. A variable that is used otherwise than as the base of access chains (passed whole to a function,
/// say), or that is an array of arrays, stays as it is. `None` when no variable changes.
pub fn collapse_descriptor_arrays(words: &[u32], collapse: &mut dyn FnMut(&HeapVariable) -> bool) -> Option<Vec<u32>> {
    let mut chosen: HashSet<u32> = heap_variables(words).iter().filter(|v| v.count > 1 && collapse(v)).map(|v| v.id).collect();
    if chosen.is_empty() {
        return None;
    }
    let mut arrays: HashMap<u32, u32> = HashMap::new();
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut variables: HashMap<u32, u32> = HashMap::new();
    let mut u32_type: Option<u32> = None;
    for (op, w) in instructions(words) {
        match op {
            OP_TYPE_INT if w.len() >= 4 && w[2] == 32 && w[3] == 0 => u32_type = u32_type.or(Some(w[1])),
            OP_TYPE_ARRAY if w.len() >= 4 => {
                arrays.insert(w[1], w[2]);
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            OP_VARIABLE if w.len() >= 4 => {
                variables.insert(w[2], w[1]);
            }
            _ => {}
        }
    }
    // (The element type and the storage class of each variable that stays a candidate.)
    let mut shape: HashMap<u32, (u32, u32)> = HashMap::new();
    for &id in &chosen {
        let array = variables.get(&id).and_then(|p| pointers.get(p)).and_then(|&(sc, pointee)| arrays.get(&pointee).map(|&elem| (sc, elem)));
        match array {
            Some((sc, elem)) if !arrays.contains_key(&elem) => {
                shape.insert(id, (sc, elem));
            }
            _ => {}
        }
    }
    chosen.retain(|id| shape.contains_key(id));
    for (op, w) in instructions(words) {
        let from = match op {
            OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE | OP_ENTRY_POINT | OP_CONSTANT | OP_VARIABLE => continue,
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if w.len() >= 5 => 4,
            _ => 1,
        };
        for id in w[from..].iter().filter(|id| chosen.contains(id)).copied().collect::<Vec<_>>() {
            chosen.remove(&id);
        }
    }
    if chosen.is_empty() {
        return None;
    }

    let mut bound = words[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 32);
    out.extend_from_slice(&words[..5]);
    let mut seen_u32: Option<u32> = None;
    // The constants 1 (the new length) and 0 (the index), made before the first variable that changes.
    let mut constants: Option<(u32, u32)> = None;
    // (storage class, element type) to the pointer to the array of one element.
    let mut made: HashMap<(u32, u32), u32> = HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let head = words[at];
        let (op, n) = (head & 0xffff, (head >> 16) as usize);
        if n == 0 || at + n > words.len() {
            return None;
        }
        let w = &words[at..at + n];
        at += n;
        if op == OP_TYPE_INT && n >= 4 && w[2] == 32 && w[3] == 0 {
            seen_u32 = seen_u32.or(Some(w[1]));
        }
        if op == OP_VARIABLE && n >= 4 && chosen.contains(&w[2]) {
            let (one, _) = *constants.get_or_insert_with(|| {
                let int = seen_u32.unwrap_or_else(|| {
                    let t = fresh();
                    out.extend_from_slice(&[4 << 16 | OP_TYPE_INT, t, 32, 0]);
                    t
                });
                let (one, zero) = (fresh(), fresh());
                out.extend_from_slice(&[4 << 16 | OP_CONSTANT, int, one, 1]);
                out.extend_from_slice(&[4 << 16 | OP_CONSTANT, int, zero, 0]);
                (one, zero)
            });
            let (sc, elem) = shape[&w[2]];
            let pointer = *made.entry((sc, elem)).or_insert_with(|| {
                let (array, pointer) = (fresh(), fresh());
                out.extend_from_slice(&[4 << 16 | OP_TYPE_ARRAY, array, elem, one]);
                out.extend_from_slice(&[4 << 16 | OP_TYPE_POINTER, pointer, sc, array]);
                pointer
            });
            out.push(head);
            out.push(pointer);
            out.extend_from_slice(&w[2..]);
            continue;
        }
        if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && n >= 5 && chosen.contains(&w[3]) {
            out.extend_from_slice(&w[..4]);
            out.push(constants.map_or(w[4], |(_, zero)| zero));
            out.extend_from_slice(&w[5..]);
            continue;
        }
        out.extend_from_slice(w);
    }
    out[3] = bound;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: [u32; 5] = [0x0723_0203, 0x0001_0600, 0, 40, 0];

    fn module(body: &[&[u32]]) -> Vec<u32> {
        let mut words = HEADER.to_vec();
        for inst in body {
            words.push(((inst.len() as u32) << 16) | inst[0]);
            words.extend_from_slice(&inst[1..]);
        }
        words
    }

    /// A storage image (`sampled` 2, id 2) and a uniform block (id 6) that share set 0 and binding 0.
    fn shared_binding(read_only_image: bool) -> Vec<u32> {
        let mut body: Vec<Vec<u32>> = vec![
            vec![OP_TYPE_IMAGE, 2, 1, 1, 0, 0, 0, 2, 0],
            vec![OP_TYPE_POINTER, 3, STORAGE_UNIFORM_CONSTANT, 2],
            vec![OP_VARIABLE, 3, 4, STORAGE_UNIFORM_CONSTANT],
            vec![OP_TYPE_STRUCT, 5, 1],
            vec![OP_TYPE_POINTER, 6, STORAGE_UNIFORM, 5],
            vec![OP_VARIABLE, 6, 7, STORAGE_UNIFORM],
            vec![OP_DECORATE, 5, DECORATION_BLOCK],
            vec![OP_DECORATE, 4, DECORATION_DESCRIPTOR_SET, 0],
            vec![OP_DECORATE, 4, DECORATION_BINDING, 0],
            vec![OP_DECORATE, 7, DECORATION_DESCRIPTOR_SET, 0],
            vec![OP_DECORATE, 7, DECORATION_BINDING, 0],
        ];
        if read_only_image {
            body.push(vec![OP_DECORATE, 4, DECORATION_NON_WRITABLE]);
        }
        let refs: Vec<&[u32]> = body.iter().map(|v| v.as_slice()).collect();
        module(&refs)
    }

    #[test]
    fn the_kind_of_a_resource_comes_from_its_type() {
        let vars = heap_variables(&shared_binding(false));
        assert_eq!(vars.len(), 2);
        assert_eq!(vars[0].class, RESOURCE_READ_WRITE_IMAGE);
        assert_eq!(vars[1].class, RESOURCE_UNIFORM_BUFFER);
        assert_eq!(heap_variables(&shared_binding(true))[0].class, RESOURCE_READ_ONLY_IMAGE);
    }

    #[test]
    fn an_input_attachment_is_read_only_only_when_the_shader_says_so() {
        // (An image with the dimension SubpassData and `sampled` 2, id 2.)
        let module_of = |read_only: bool| {
            let mut body: Vec<Vec<u32>> = vec![
                vec![OP_TYPE_IMAGE, 2, 1, 6, 0, 0, 0, 2, 0],
                vec![OP_TYPE_POINTER, 3, STORAGE_UNIFORM_CONSTANT, 2],
                vec![OP_VARIABLE, 3, 4, STORAGE_UNIFORM_CONSTANT],
                vec![OP_DECORATE, 4, DECORATION_DESCRIPTOR_SET, 0],
                vec![OP_DECORATE, 4, DECORATION_BINDING, 0],
            ];
            if read_only {
                body.push(vec![OP_DECORATE, 4, DECORATION_NON_WRITABLE]);
            }
            let refs: Vec<&[u32]> = body.iter().map(|v| v.as_slice()).collect();
            module(&refs)
        };
        assert_eq!(heap_variables(&module_of(false))[0].class, RESOURCE_READ_WRITE_IMAGE);
        assert_eq!(heap_variables(&module_of(true))[0].class, RESOURCE_READ_ONLY_IMAGE);
    }

    #[test]
    fn variables_that_share_a_binding_are_told_apart() {
        let words = shared_binding(false);
        let retargeted = retarget_bindings(&words, &mut |v| (v.class == RESOURCE_UNIFORM_BUFFER).then_some((0, 3))).unwrap();
        let vars = heap_variables(&retargeted);
        assert_eq!((vars[0].set, vars[0].binding), (0, 0));
        assert_eq!((vars[1].set, vars[1].binding), (0, 3));
        assert!(retarget_bindings(&words, &mut |_| None).is_none());
    }

    /// A uniform block array of 4 (id 7, a block of id 3) with one access chain on it with the index of id 2.
    fn block_array(extra: &[&[u32]]) -> Vec<u32> {
        let mut body: Vec<&[u32]> = vec![
            &[OP_TYPE_INT, 1, 32, 0],
            &[OP_CONSTANT, 1, 2, 4],
            &[OP_TYPE_STRUCT, 3, 1],
            &[OP_TYPE_ARRAY, 4, 3, 2],
            &[OP_TYPE_POINTER, 5, STORAGE_UNIFORM, 4],
            &[OP_TYPE_POINTER, 6, STORAGE_UNIFORM, 3],
            &[OP_VARIABLE, 5, 7, STORAGE_UNIFORM],
            &[OP_DECORATE, 3, DECORATION_BLOCK],
            &[OP_DECORATE, 7, DECORATION_DESCRIPTOR_SET, 0],
            &[OP_DECORATE, 7, DECORATION_BINDING, 2],
            &[OP_ACCESS_CHAIN, 6, 8, 7, 2],
        ];
        body.extend_from_slice(extra);
        module(&body)
    }

    #[test]
    fn an_array_of_one_descriptor_becomes_one_element_indexed_at_zero() {
        let words = block_array(&[]);
        assert_eq!(heap_variables(&words)[0].count, 4);
        assert!(collapse_descriptor_arrays(&words, &mut |_| false).is_none());
        let collapsed = collapse_descriptor_arrays(&words, &mut |v| v.class == RESOURCE_UNIFORM_BUFFER).unwrap();
        let vars = heap_variables(&collapsed);
        assert_eq!((vars[0].binding, vars[0].count), (2, 1));
        // The chain indexes a constant that is 0 now, of the unsigned type that was there.
        let chain = instructions(&collapsed).find(|(op, _)| *op == OP_ACCESS_CHAIN).unwrap().1.to_vec();
        let zero = instructions(&collapsed).find(|(op, w)| *op == OP_CONSTANT && w[2] == chain[4]).expect("the index is a constant").1.to_vec();
        assert_eq!((zero[1], zero[3]), (1, 0));
        // (A second pass finds nothing to collapse.)
        assert!(collapse_descriptor_arrays(&collapsed, &mut |_| true).is_none());
    }

    #[test]
    fn an_array_that_is_used_whole_stays_an_array() {
        // (A copy of the pointer to the whole array.)
        let words = block_array(&[&[83, 5, 9, 7]]);
        assert!(collapse_descriptor_arrays(&words, &mut |_| true).is_none());
    }
}
