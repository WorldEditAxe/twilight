//! Storage images declared in another format than the view bound to them has.
//!
//! A shader names the format of a storage image (`layout(rgba32ui) uimage2D`), and WebGPU takes a storage texture of exactly that
//! format. Vulkan lets a view of the same kind of texels but another format be bound (the conformance tests store four components
//! through a declaration of a 128-bit format into a view of the 64-bit texels of a compressed image: the components the view has
//! are written, the others dropped). [`retype_storage_images`] gives the declarations the format of the views, and
//! [`spirv_image_format`] names that format.

use std::collections::HashMap;

use crate::mutable_bindings::instructions;

const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;

const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;

const DIM_SUBPASS_DATA: u32 = 6;

/// The SPIR-V `ImageFormat` of the WebGPU storage texture format `gpu` (`rg32uint`), if a shader can declare it.
pub fn spirv_image_format(gpu: &str) -> Option<u32> {
    (1..=39).find(|&f| gl_shader::spirv::spirv::image_format_name(f).and_then(gl_shader::translator::util::image_format) == Some(gpu))
}

/// `words` with the image type of each storage image variable at `(set, binding)` declared in the SPIR-V `ImageFormat`
/// `to(set, binding)` names (`None`: as it is); `None` when nothing changes. An image type that variables share is changed when
/// all of them ask for the same format, and left as it is when they do not.
pub fn retype_storage_images(words: &[u32], to: &dyn Fn(u32, u32) -> Option<u32>) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    // (The image types: where each one's format operand is, the image types arrays and pointers lead to.)
    let mut images: HashMap<u32, (usize, u32)> = HashMap::new();
    let mut elements: HashMap<u32, u32> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    let mut at = 5;
    for (op, w) in instructions(words) {
        let here = at;
        at += w.len();
        match op {
            // (A storage image is a type with Sampled 2; the format operand is the eighth word.)
            OP_TYPE_IMAGE if w.len() >= 9 && w[7] == 2 && w[3] != DIM_SUBPASS_DATA => {
                images.insert(w[1], (here + 8, w[8]));
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY if w.len() >= 3 => {
                elements.insert(w[1], w[2]);
            }
            OP_TYPE_POINTER if w.len() >= 4 => {
                pointers.insert(w[1], w[3]);
            }
            OP_VARIABLE if w.len() >= 4 => variables.push((w[2], w[1])),
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_DESCRIPTOR_SET => {
                set_of.insert(w[1], w[3]);
            }
            OP_DECORATE if w.len() >= 4 && w[2] == DECORATION_BINDING => {
                binding_of.insert(w[1], w[3]);
            }
            _ => {}
        }
    }
    // What the variables of each image type ask for: a format, or `None` for a variable that keeps its own.
    let mut asked: HashMap<u32, Vec<Option<u32>>> = HashMap::new();
    for &(var, pointer) in &variables {
        let Some(&pointee) = pointers.get(&pointer) else { continue };
        let mut ty = pointee;
        while let Some(&elem) = elements.get(&ty) {
            ty = elem;
        }
        if !images.contains_key(&ty) {
            continue;
        }
        let want = match (set_of.get(&var), binding_of.get(&var)) {
            (Some(&set), Some(&binding)) => to(set, binding),
            _ => None,
        };
        asked.entry(ty).or_default().push(want);
    }
    let mut out = words.to_vec();
    let mut changed = false;
    for (ty, wants) in asked {
        let Some(Some(format)) = wants.first().copied() else { continue };
        let (at, current) = images[&ty];
        if wants.iter().all(|&w| w == Some(format)) && current != format {
            out[at] = format;
            changed = true;
        }
    }
    changed.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analyze, ResourceKind, Stage};

    fn fixture() -> Vec<u32> {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/storage.comp.spv")).expect("fixture");
        bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn format_at(words: &[u32], binding: u32) -> Option<String> {
        let info = analyze(words, "main", Stage::Compute).expect("analyzes");
        info.resources.iter().find(|r| r.binding == binding).and_then(|r| match &r.kind {
            ResourceKind::StorageImage(facts, _) => facts.format.clone(),
            _ => None,
        })
    }

    #[test]
    fn the_formats_of_the_webgpu_storage_textures_are_the_enumerants_of_spirv() {
        assert_eq!(spirv_image_format("rgba32uint"), Some(30));
        assert_eq!(spirv_image_format("rg32uint"), Some(35));
        assert_eq!(spirv_image_format("rgba8unorm"), Some(4));
        assert_eq!(spirv_image_format("bgra8unorm"), None);
    }

    #[test]
    fn a_storage_image_is_declared_in_the_format_asked_for_and_the_others_are_left_as_they_are() {
        let words = fixture();
        assert_eq!(format_at(&words, 2).as_deref(), Some("rgba8unorm"));
        let asked = |set: u32, binding: u32| (set == 0 && binding == 2).then(|| spirv_image_format("rgba16float").unwrap());
        let retyped = retype_storage_images(&words, &asked).expect("changed");
        assert_eq!(format_at(&retyped, 2).as_deref(), Some("rgba16float"));
        // (Nothing else is touched: the other bindings keep their kinds.)
        let kinds = |w: &[u32]| analyze(w, "main", Stage::Compute).unwrap().resources.iter().map(|r| (r.binding, std::mem::discriminant(&r.kind))).collect::<Vec<_>>();
        assert_eq!(kinds(&words), kinds(&retyped));
        // A format the image has, or a binding nothing is asked for, changes nothing.
        assert!(retype_storage_images(&words, &|_, _| None).is_none());
        assert!(retype_storage_images(&words, &|_, b| (b == 2).then(|| spirv_image_format("rgba8unorm").unwrap())).is_none());
    }
}
