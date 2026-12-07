//! Mutable descriptor bindings (`VK_EXT_mutable_descriptor_type`): a shader declares such a binding once for each type
//! it may hold at the time (`buffer Block { .. } ssbo[4]` and `texture2D tex[4]` on the same set and binding), and
//! uses the declaration of the type the descriptors have then. Everything after the frontend identifies a descriptor
//! by its set and binding, so the declarations must not share them: [`tag_mutable_bindings`] gives each declaration at
//! a mutable binding a binding number of its own, the real number with the kind of the declaration above bit
//! [`TAG_SHIFT`]. [`real_binding`] takes the tag off again.

use std::collections::HashMap;

/// The binding number's bits that a descriptor layout has; the kind of declaration is above them.
pub const TAG_SHIFT: u32 = 24;

/// `binding` without the tag [`tag_mutable_bindings`] put on it.
pub fn real_binding(binding: u32) -> u32 {
    binding & ((1 << TAG_SHIFT) - 1)
}

const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_TYPE_STRUCT: u32 = 30;

const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;

const DIM_BUFFER: u32 = 5;
const DIM_SUBPASS_DATA: u32 = 6;

const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;

#[derive(Clone, Copy)]
enum Ty {
    Sampler,
    Image { dim: u32, sampled: u32 },
    SampledImage,
    Array(u32),
    Struct,
    Other,
}

/// `words` with the binding of every descriptor variable at a mutable binding (`is_mutable(set, binding)`) tagged
/// with the kind of descriptor it declares; `None` when there is no such variable.
pub fn tag_mutable_bindings(words: &[u32], is_mutable: &dyn Fn(u32, u32) -> bool) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut types: HashMap<u32, Ty> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new();
    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    let mut block: HashMap<u32, bool> = HashMap::new();
    for (op, w) in instructions(words) {
        match op {
            OP_TYPE_SAMPLER if w.len() >= 2 => {
                types.insert(w[1], Ty::Sampler);
            }
            OP_TYPE_IMAGE if w.len() >= 9 => {
                types.insert(w[1], Ty::Image { dim: w[3], sampled: w[7] });
            }
            OP_TYPE_SAMPLED_IMAGE if w.len() >= 3 => {
                types.insert(w[1], Ty::SampledImage);
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if w.len() >= 3 => {
                types.insert(w[1], Ty::Array(w[2]));
            }
            OP_TYPE_STRUCT if w.len() >= 2 => {
                types.insert(w[1], Ty::Struct);
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], w[3]);
            }
            OP_VARIABLE if w.len() >= 4 => variables.push((w[2], w[1], w[3])),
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
            _ => {}
        }
    }

    // The kind of each descriptor variable at a mutable binding.
    let mut tags: HashMap<u32, u32> = HashMap::new();
    for &(var, pointer, class) in &variables {
        let (Some(&set), Some(&binding)) = (set_of.get(&var), binding_of.get(&var)) else { continue };
        if !is_mutable(set, binding) {
            continue;
        }
        let Some(&pointee) = pointers.get(&pointer) else { continue };
        let mut ty = types.get(&pointee).copied().unwrap_or(Ty::Other);
        let mut id = pointee;
        while let Ty::Array(elem) = ty {
            id = elem;
            ty = types.get(&elem).copied().unwrap_or(Ty::Other);
        }
        let kind = match (ty, class) {
            (Ty::Sampler, _) => 1,
            (Ty::SampledImage, _) => 3,
            (Ty::Image { dim: DIM_SUBPASS_DATA, .. }, _) => 9,
            (Ty::Image { dim: DIM_BUFFER, sampled: 2 }, _) => 6,
            (Ty::Image { dim: DIM_BUFFER, .. }, _) => 4,
            (Ty::Image { sampled: 2, .. }, _) => 5,
            (Ty::Image { .. }, _) => 2,
            (Ty::Struct, STORAGE_STORAGE_BUFFER) => 8,
            (Ty::Struct, STORAGE_UNIFORM) if block.get(&id) == Some(&true) => 8,
            (Ty::Struct, STORAGE_UNIFORM) => 7,
            _ => continue,
        };
        tags.insert(var, kind);
    }
    if tags.is_empty() {
        return None;
    }

    let mut out = words.to_vec();
    let mut at = 5;
    while at < out.len() {
        let head = out[at];
        let (op, n) = (head & 0xffff, (head >> 16) as usize);
        if n == 0 || at + n > out.len() {
            return None;
        }
        if op == OP_DECORATE && n >= 4 && out[at + 2] == DECORATION_BINDING {
            if let Some(&kind) = tags.get(&out[at + 1]) {
                out[at + 3] |= kind << TAG_SHIFT;
            }
        }
        at += n;
    }
    Some(out)
}

/// The instructions of a module after its header: `(opcode, words)`, the first word of `words` being the head.
pub(crate) fn instructions(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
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
