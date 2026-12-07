//! Unbounded descriptor arrays (`runtimeDescriptorArray`): a module declares `texture2D tex[]`, the layout of the
//! pipeline says how many descriptors the binding has. Every element of an array is a binding of its own here, so the
//! frontend wants the length: [`size_runtime_descriptor_arrays`] rewrites each such variable to an array of the
//! layout's length before the module is analyzed.

use std::collections::HashMap;

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_ARRAY_LENGTH: u32 = 68;
const OP_UNTYPED_ARRAY_LENGTH: u32 = 4425;
const OP_RAW_ACCESS_CHAIN: u32 = 5398;
const OP_EXECUTION_MODE: u32 = 16;
/// The `Shader64BitIndexingEXT` execution mode (`SPV_EXT_shader_64bit_indexing`; the capability of that name only allows it).
const EXECUTION_MODE_SHADER_64_BIT_INDEXING: u32 = 5427;
const OP_DECORATE: u32 = 71;

const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;

/// `words` with every descriptor variable of an unbounded array type (`OpTypeRuntimeArray` of images, samplers or
/// blocks) retyped as an array of `count_of(set, binding)` elements; `None` when there is no such variable (or the
/// layout has no count for it). A trailing runtime array inside a storage block is not a descriptor array and stays.
pub fn size_runtime_descriptor_arrays(words: &[u32], count_of: &dyn Fn(u32, u32) -> Option<u32>) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut runtime: HashMap<u32, u32> = HashMap::new();
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    for (op, w) in instructions(words) {
        match op {
            OP_TYPE_RUNTIME_ARRAY if w.len() >= 3 => {
                runtime.insert(w[1], w[2]);
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_DESCRIPTOR_SET => {
                set_of.insert(w[1], w[3]);
            }
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_BINDING => {
                binding_of.insert(w[1], w[3]);
            }
            _ => {}
        }
    }
    if runtime.is_empty() {
        return None;
    }

    // (The unsigned 32-bit type is the last one declared before the variable, else one is made.)
    let mut u32_type: Option<u32> = None;
    let mut bound = words[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 32);
    out.extend_from_slice(&words[..5]);
    let mut changed = false;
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
            u32_type = Some(w[1]);
        }
        if op == OP_VARIABLE && n >= 4 && matches!(w[3], STORAGE_UNIFORM_CONSTANT | STORAGE_UNIFORM | STORAGE_STORAGE_BUFFER) {
            let sized = (|| {
                let &(sc, pointee) = pointers.get(&w[1])?;
                let &elem = runtime.get(&pointee)?;
                let count = count_of(*set_of.get(&w[2])?, *binding_of.get(&w[2])?)?;
                Some((elem, sc, count))
            })();
            if let Some((elem, sc, count)) = sized {
                let int = match u32_type {
                    Some(t) => t,
                    None => {
                        let t = fresh();
                        out.extend_from_slice(&[4 << 16 | OP_TYPE_INT, t, 32, 0]);
                        u32_type = Some(t);
                        t
                    }
                };
                let (len, array, pointer) = (fresh(), fresh(), fresh());
                out.extend_from_slice(&[4 << 16 | OP_CONSTANT, int, len, count.max(1)]);
                out.extend_from_slice(&[4 << 16 | OP_TYPE_ARRAY, array, elem, len]);
                out.extend_from_slice(&[4 << 16 | OP_TYPE_POINTER, pointer, sc, array]);
                out.push(head);
                out.push(pointer);
                out.extend_from_slice(&w[2..]);
                changed = true;
                continue;
            }
        }
        out.extend_from_slice(w);
    }
    out[3] = bound;
    changed.then_some(out)
}

/// Whether the module asks for the length of a storage block's trailing runtime array (`OpArrayLength` or
/// `OpUntypedArrayLengthKHR`) or addresses a block by bytes with its robustness bounded by the descriptor
/// (`OpRawAccessChainNV`). WebGPU binds such a block with room for one element at least and counts the whole binding, so
/// the length (or the range) is exact only when the stage reads the descriptor's range from its state record (the way a
/// robust stage does).
pub fn needs_buffer_range(words: &[u32]) -> bool {
    words.len() >= 5
        && words[0] == 0x0723_0203
        && instructions(words).any(|(op, _)| op == OP_ARRAY_LENGTH || op == OP_UNTYPED_ARRAY_LENGTH || op == OP_RAW_ACCESS_CHAIN)
}

/// Whether the module asks for 64-bit indexing itself (`SPV_EXT_shader_64bit_indexing`: the `Shader64BitIndexingEXT` execution mode,
/// the `#pragma shader_64bit_indexing` of GLSL). A pipeline created with `VK_PIPELINE_CREATE_2_64_BIT_INDEXING_BIT_EXT` does the
/// same for every module it has.
pub fn indexes_64bit(words: &[u32]) -> bool {
    words.len() >= 5 && words[0] == 0x0723_0203 && instructions(words).any(|(op, w)| op == OP_EXECUTION_MODE && w.get(2) == Some(&EXECUTION_MODE_SHADER_64_BIT_INDEXING))
}

/// Whether a module that asks for 64-bit indexing can be translated with it (`TranslateFeatures::wide_indexing`): not when it uses
/// variable or untyped pointers (a pointer selected or passed on at run time is one word), cooperative vectors or raw access chains
/// (their code reads a location as one word). Such a module keeps 32-bit offsets, as before.
pub fn wide_compatible(words: &[u32]) -> bool {
    const OP_CAPABILITY: u32 = 17;
    const NOT_WIDE: [u32; 5] = [
        4441, // VariablePointersStorageBuffer
        4442, // VariablePointers
        4473, // UntypedPointersKHR
        5394, // CooperativeVectorNV
        5414, // RawAccessChainsNV
    ];
    words.len() >= 5 && words[0] == 0x0723_0203 && !instructions(words).any(|(op, w)| op == OP_CAPABILITY && w.get(1).is_some_and(|c| NOT_WIDE.contains(c)))
}

/// Whether the module addresses a block by bytes (`OpRawAccessChainNV`): the descriptor's range then counts the words that
/// hold any byte of it, and the state record holds the range in bytes.
pub fn uses_raw_access_chains(words: &[u32]) -> bool {
    words.len() >= 5 && words[0] == 0x0723_0203 && instructions(words).any(|(op, _)| op == OP_RAW_ACCESS_CHAIN)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_array_length_instruction_is_found() {
        let header = [0x0723_0203, 0x0001_0600, 0, 10, 0];
        let mut words = header.to_vec();
        words.extend_from_slice(&[4 << 16 | OP_TYPE_INT, 1, 32, 0]);
        assert!(!needs_buffer_range(&words));
        words.extend_from_slice(&[5 << 16 | OP_ARRAY_LENGTH, 1, 2, 3, 1]);
        assert!(needs_buffer_range(&words));
        assert!(!needs_buffer_range(&[]));
        assert!(!uses_raw_access_chains(&words));
        words.extend_from_slice(&[7 << 16 | OP_RAW_ACCESS_CHAIN, 1, 2, 3, 4, 5, 6]);
        assert!(needs_buffer_range(&words) && uses_raw_access_chains(&words));
    }
}
