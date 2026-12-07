//! GL 4.6 section 7.3.1 program interfaces (glGetProgramInterfaceiv / glGetProgramResource*): the active resources
//! of a linked program, their GL names and their properties.
//!
//! Ports `src/gl/program-interface.ts`. A resource is a name and a property function (the TS `ProgramResource`); the
//! functions borrow the program, so a list only lives as long as the share lock the caller holds. Shader input /
//! output resources are in `program_interface_io.rs`.

use gl_shader::linker::{gl_type_enum, ProgramLayout, UniformInfo};
use gl_shader::translator::util::attrib_location_count;
use gl_shader::translator::ShaderStage;
use gl_shader::types::GType;
use gl_shader::types_layout::{layout_of, LayoutInfo};

use super::program_interface_io::{
    builtin_io, compute_builtin_input, io_resource, ordered_stages, stage_io, xfb_resources,
};
use super::subroutines::{subroutine_interface, subroutine_uniform_name};
use super::Program;
use crate::enums::*;
use crate::types::GLenum;

/// A property value (TS `PropValue`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PropValue {
    /// The property does not apply to the interface (INVALID_OPERATION).
    None,
    One(i64),
    Many(Vec<i64>),
}

impl PropValue {
    /// `Number(v ?? default)` of a scalar property.
    pub fn num(&self, default: i64) -> i64 {
        match self {
            PropValue::One(v) => *v,
            _ => default,
        }
    }
}

/// One active resource (TS `ProgramResource`).
pub struct ProgramResource<'a> {
    pub name: String,
    prop: Box<dyn Fn(GLenum) -> PropValue + 'a>,
}

impl<'a> ProgramResource<'a> {
    pub fn new(name: impl Into<String>, prop: impl Fn(GLenum) -> PropValue + 'a) -> Self {
        ProgramResource { name: name.into(), prop: Box::new(prop) }
    }

    pub fn prop(&self, pname: GLenum) -> PropValue {
        (self.prop)(pname)
    }
}

/// Program interfaces accepted by the program interface queries (TS `PROGRAM_INTERFACES`).
pub fn is_program_interface(iface: GLenum) -> bool {
    matches!(
        iface,
        GL_UNIFORM
            | GL_UNIFORM_BLOCK
            | GL_ATOMIC_COUNTER_BUFFER
            | GL_PROGRAM_INPUT
            | GL_PROGRAM_OUTPUT
            | GL_TRANSFORM_FEEDBACK_VARYING
            | GL_TRANSFORM_FEEDBACK_BUFFER
            | GL_BUFFER_VARIABLE
            | GL_SHADER_STORAGE_BLOCK
            | GL_VERTEX_SUBROUTINE
            | GL_TESS_CONTROL_SUBROUTINE
            | GL_TESS_EVALUATION_SUBROUTINE
            | GL_GEOMETRY_SUBROUTINE
            | GL_FRAGMENT_SUBROUTINE
            | GL_COMPUTE_SUBROUTINE
            | GL_VERTEX_SUBROUTINE_UNIFORM
            | GL_TESS_CONTROL_SUBROUTINE_UNIFORM
            | GL_TESS_EVALUATION_SUBROUTINE_UNIFORM
            | GL_GEOMETRY_SUBROUTINE_UNIFORM
            | GL_FRAGMENT_SUBROUTINE_UNIFORM
            | GL_COMPUTE_SUBROUTINE_UNIFORM
    )
}

/// Every property token of glGetProgramResourceiv (others are INVALID_ENUM; TS `RESOURCE_PROPERTIES`).
pub fn is_resource_property(p: GLenum) -> bool {
    matches!(
        p,
        GL_NAME_LENGTH
            | GL_TYPE
            | GL_ARRAY_SIZE
            | GL_OFFSET
            | GL_BLOCK_INDEX
            | GL_ARRAY_STRIDE
            | GL_MATRIX_STRIDE
            | GL_IS_ROW_MAJOR
            | GL_ATOMIC_COUNTER_BUFFER_INDEX
            | GL_BUFFER_BINDING
            | GL_BUFFER_DATA_SIZE
            | GL_NUM_ACTIVE_VARIABLES
            | GL_ACTIVE_VARIABLES
            | GL_REFERENCED_BY_VERTEX_SHADER
            | GL_REFERENCED_BY_TESS_CONTROL_SHADER
            | GL_REFERENCED_BY_TESS_EVALUATION_SHADER
            | GL_REFERENCED_BY_GEOMETRY_SHADER
            | GL_REFERENCED_BY_FRAGMENT_SHADER
            | GL_REFERENCED_BY_COMPUTE_SHADER
            | GL_TOP_LEVEL_ARRAY_SIZE
            | GL_TOP_LEVEL_ARRAY_STRIDE
            | GL_LOCATION
            | GL_LOCATION_INDEX
            | GL_IS_PER_PATCH
            | GL_LOCATION_COMPONENT
            | GL_NUM_COMPATIBLE_SUBROUTINES
            | GL_COMPATIBLE_SUBROUTINES
            | GL_TRANSFORM_FEEDBACK_BUFFER_INDEX
            | GL_TRANSFORM_FEEDBACK_BUFFER_STRIDE
    )
}

const REFERENCED_BY: [(GLenum, ShaderStage); 6] = [
    (GL_REFERENCED_BY_VERTEX_SHADER, ShaderStage::Vertex),
    (GL_REFERENCED_BY_TESS_CONTROL_SHADER, ShaderStage::TessControl),
    (GL_REFERENCED_BY_TESS_EVALUATION_SHADER, ShaderStage::TessEvaluation),
    (GL_REFERENCED_BY_GEOMETRY_SHADER, ShaderStage::Geometry),
    (GL_REFERENCED_BY_FRAGMENT_SHADER, ShaderStage::Fragment),
    (GL_REFERENCED_BY_COMPUTE_SHADER, ShaderStage::Compute),
];

/// REFERENCED_BY_* of a resource used by `stages` (`None` for other properties; TS `referencedBy`).
pub(super) fn referenced_by(pname: GLenum, stages: &[ShaderStage]) -> Option<i64> {
    let (_, s) = REFERENCED_BY.iter().find(|(p, _)| *p == pname)?;
    Some(i64::from(stages.contains(s)))
}

/// The innermost element type of nested arrays.
pub(super) fn leaf_type(t: &GType) -> &GType {
    let mut t = t;
    while let GType::Array(of, _) = t {
        t = of;
    }
    t
}

/// The stages among `stages` that statically use the resource `key` (`TranslatedStage::used_resources`; a stage
/// without usage information, such as a SPIR-V module, uses every resource it declares).
fn using_stages(l: &ProgramLayout, stages: Vec<ShaderStage>, key: &str) -> Vec<ShaderStage> {
    stages
        .into_iter()
        .filter(|s| match l.stages.get(s).and_then(|st| st.used_resources.as_ref()) {
            Some(used) => used.contains(key),
            None => true,
        })
        .collect()
}

/// Usage key of a uniform / storage block (the elements of an array of blocks are separate: `B[1]`).
fn block_key(name: &str) -> String {
    format!("block:{name}")
}

/// Name of the top-level variable of a resource name ("a" for "a[0].b"; TS `rootName`).
pub(super) fn root_name(name: &str) -> &str {
    let b = name.as_bytes();
    if b.is_empty() || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return name;
    }
    let mut i = 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    &name[..i]
}

/// Byte size of a value of a GL type (transform feedback varyings; TS `glTypeBytes`).
#[allow(non_upper_case_globals)]
pub(super) fn gl_type_bytes(t: GLenum) -> i64 {
    match t {
        GL_FLOAT_VEC2 | GL_INT_VEC2 | GL_UNSIGNED_INT_VEC2 => 8,
        GL_FLOAT_VEC3 | GL_INT_VEC3 | GL_UNSIGNED_INT_VEC3 => 12,
        GL_FLOAT_VEC4 | GL_INT_VEC4 | GL_UNSIGNED_INT_VEC4 | GL_FLOAT_MAT2 => 16,
        GL_FLOAT_MAT2x3 | GL_FLOAT_MAT3x2 => 24,
        GL_FLOAT_MAT2x4 | GL_FLOAT_MAT4x2 => 32,
        GL_FLOAT_MAT3 => 36,
        GL_FLOAT_MAT3x4 | GL_FLOAT_MAT4x3 => 48,
        GL_FLOAT_MAT4 => 64,
        GL_DOUBLE => 8,
        // (Double types: 8 bytes per component; captured as they are laid out in the buffer.)
        GL_DOUBLE_VEC2 | GL_INT64_VEC2_ARB | GL_UNSIGNED_INT64_VEC2_ARB => 16,
        GL_DOUBLE_VEC3 | GL_INT64_VEC3_ARB | GL_UNSIGNED_INT64_VEC3_ARB => 24,
        GL_DOUBLE_VEC4 | GL_INT64_VEC4_ARB | GL_UNSIGNED_INT64_VEC4_ARB | GL_DOUBLE_MAT2 => 32,
        GL_INT64_ARB | GL_UNSIGNED_INT64_ARB => 8,
        GL_DOUBLE_MAT2x3 | GL_DOUBLE_MAT3x2 => 48,
        GL_DOUBLE_MAT2x4 | GL_DOUBLE_MAT4x2 => 64,
        GL_DOUBLE_MAT3 => 72,
        GL_DOUBLE_MAT3x4 | GL_DOUBLE_MAT4x3 => 96,
        GL_DOUBLE_MAT4 => 128,
        _ => 4,
    }
}

/// A buffer variable of a shader storage block (TS `BufferVar`).
#[derive(Clone)]
struct BufferVar {
    name: String,
    ty: GType,
    size: i64,
    offset: i64,
    array_stride: i64,
    matrix_stride: i64,
    row_major: bool,
    top_size: i64,
    top_stride: i64,
    block: usize,
}

fn layout_info(t: &GType, layout: gl_shader::types_layout::BlockLayout) -> LayoutInfo {
    layout_of(t, layout).unwrap_or(LayoutInfo { size: 0, align: 1, stride: None, matrix_stride: None })
}

/// Top-level array of a buffer variable (`TOP_LEVEL_ARRAY_*`).
#[derive(Clone, Copy)]
struct Top {
    size: i64,
    stride: i64,
}

#[allow(clippy::too_many_arguments)]
fn buffer_rec(
    out: &mut Vec<BufferVar>, name: &str, t: &GType, offset: i64, top: Top, is_top: bool, layout: gl_shader::types_layout::BlockLayout, block: usize,
) {
    let push = |out: &mut Vec<BufferVar>, name: String, ty: GType, size: i64, offset: i64, array_stride: i64, matrix_stride: i64, row_major: bool| {
        out.push(BufferVar { name, ty, size, offset, array_stride, matrix_stride, row_major, top_size: top.size, top_stride: top.stride, block });
    };
    match t {
        GType::Struct(s) => {
            let mut off = offset;
            for f in &s.fields {
                let l = layout_info(&f.ty, layout);
                let align = l.align.max(1);
                off = (off + align - 1).div_euclid(align) * align;
                buffer_rec(out, &format!("{name}.{}", f.name), &f.ty, off, top, false, layout, block);
                off += l.size;
            }
        }
        GType::Array(of, n) => {
            let stride = layout_info(t, layout).stride.unwrap_or(0);
            let mut top = top;
            let aggregate = matches!(**of, GType::Struct(_) | GType::Array(..));
            // TOP_LEVEL_ARRAY_*: only a top-level array of an aggregate type counts (GL 4.6 §7.3.1.1).
            if is_top && aggregate {
                top = Top { size: (*n).max(0), stride };
            }
            if aggregate {
                // The top-level array enumerates only its first element; inner arrays every element.
                let count = if is_top { 1 } else { (*n).max(1) };
                for i in 0..count {
                    buffer_rec(out, &format!("{name}[{i}]"), of, offset + i * stride, top, false, layout, block);
                }
                return;
            }
            let (matrix_stride, row_major) = match &**of {
                GType::Matrix(m) => (layout_info(of, layout).matrix_stride.unwrap_or(0), m.row_major),
                _ => (0, false),
            };
            out.push(BufferVar {
                name: format!("{name}[0]"),
                ty: (**of).clone(),
                size: (*n).max(0),
                offset,
                array_stride: stride,
                matrix_stride,
                row_major,
                top_size: top.size,
                top_stride: top.stride,
                block,
            });
        }
        _ => {
            let (matrix_stride, row_major) = match t {
                GType::Matrix(m) => (layout_info(t, layout).matrix_stride.unwrap_or(0), m.row_major),
                _ => (0, false),
            };
            push(out, name.to_string(), t.clone(), 1, offset, 0, matrix_stride, row_major);
        }
    }
}

/// All buffer variables of a program's storage blocks, in block order (TS `storageBufferVariables` with
/// `bufferVariables`: GL 4.6 §7.3.1.1 enumeration rules).
/// Members of an array of blocks are enumerated once (§7.3.1.1), with the index of the array's first block (§7.3.1.1
/// BLOCK_INDEX): elements after the first are skipped.
fn storage_buffer_variables(p: &Program, l: &ProgramLayout) -> Vec<BufferVar> {
    let mut out = Vec::new();
    let firsts = storage_block_firsts(l);
    for (bi, b) in l.storage_blocks.iter().enumerate() {
        if firsts[bi] != bi {
            continue;
        }
        let instance = p
            .linked_stages
            .values()
            .flat_map(|s| s.blocks.iter())
            .find(|x| x.borrow().block_name == b.name)
            .map(|x| !x.borrow().instance_name.is_empty())
            .unwrap_or(false);
        let prefix = if instance { format!("{}.", strip_array_suffixes(&b.name)) } else { String::new() };
        for m in &b.members {
            buffer_rec(&mut out, &format!("{prefix}{}", m.name), &m.ty, m.offset, Top { size: 1, stride: 0 }, true, b.layout, bi);
        }
    }
    out
}

/// For each storage block, the index of the first block of its block array (its own index when it is not an element
/// of a block array; the first active element when element 0 is not active).
fn storage_block_firsts(l: &ProgramLayout) -> Vec<usize> {
    let keys: Vec<Option<String>> = l.storage_blocks.iter().map(|b| b.name.contains(']').then(|| zero_indices(&b.name))).collect();
    keys.iter()
        .enumerate()
        .map(|(i, k)| match k {
            None => i,
            Some(k) => {
                let target = keys.iter().position(|x| x.as_deref() == Some(k.as_str())).unwrap_or(i);
                l.storage_blocks.iter().position(|x| x.name == *k).unwrap_or(target)
            }
        })
        .collect()
}

/// `name.replace(/\[\d+\]/g, '[0]')`.
fn zero_indices(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && after[digits..].starts_with(']') {
            out.push_str("[0]");
            rest = &after[digits + 1..];
        } else {
            out.push('[');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// `name.replace(/(\[\d+\])+$/, '')`.
fn strip_array_suffixes(name: &str) -> &str {
    let mut s = name;
    while let Some(t) = strip_index_suffix(s) {
        s = t.0;
    }
    s
}

/// `name[digits]` -> (`name`, digits text) (the trailing group of `/^(.*)\[(\d+)\]$/`).
pub(super) fn strip_index_suffix(name: &str) -> Option<(&str, &str)> {
    let inner = name.strip_suffix(']')?;
    let open = inner.rfind('[')?;
    let digits = &inner[open + 1..];
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((&inner[..open], digits))
}

/// Stages that reference a uniform (TS `uniformStages`).
fn uniform_stages(l: &ProgramLayout, u: &UniformInfo) -> Vec<ShaderStage> {
    if u.block_index >= 0 {
        return l.uniform_blocks.get(u.block_index as usize).map(|b| b.vars.iter().map(|v| v.stage).collect()).unwrap_or_default();
    }
    if let Some(binding) = u.atomic_counter_binding {
        return l.atomic_counter_buffers.iter().find(|b| b.binding == binding).map(|b| b.vars.iter().map(|v| v.stage).collect()).unwrap_or_default();
    }
    if let Some(i) = u.sampler_index {
        return usize::try_from(i).ok().and_then(|i| l.samplers.get(i)).map(|s| s.vars.iter().map(|v| v.stage).collect()).unwrap_or_default();
    }
    if let Some(i) = u.image_index {
        return usize::try_from(i).ok().and_then(|i| l.images.get(i)).map(|s| s.vars.iter().map(|v| v.stage).collect()).unwrap_or_default();
    }
    let root = root_name(&u.name);
    ordered_stages(l).into_iter().filter(|s| s.default_uniforms.iter().any(|d| root_name(&d.borrow().name) == root)).map(|s| s.stage).collect()
}

/// TS `uniformProperty` for a valid property (the glGetActiveUniformsiv error for an invalid one is in
/// `interface.rs`).
pub(super) fn uniform_property_value(from_spirv: bool, l: &ProgramLayout, u: &UniformInfo, pname: GLenum) -> Option<i64> {
    let buffered = u.block_index >= 0 || u.atomic_counter_binding.is_some();
    Some(match pname {
        GL_UNIFORM_TYPE | GL_TYPE => i64::from(u.gl_type),
        GL_UNIFORM_SIZE | GL_ARRAY_SIZE => u.size,
        GL_UNIFORM_NAME_LENGTH | GL_NAME_LENGTH => {
            if from_spirv {
                1
            } else {
                u.name.len() as i64 + 1
            }
        }
        GL_UNIFORM_BLOCK_INDEX | GL_BLOCK_INDEX => u.block_index,
        GL_UNIFORM_OFFSET | GL_OFFSET => {
            if buffered {
                u.offset
            } else {
                -1
            }
        }
        GL_UNIFORM_ARRAY_STRIDE | GL_ARRAY_STRIDE => {
            if buffered {
                u.array_stride
            } else {
                -1
            }
        }
        // Buffer-backed variables (block members, atomic counters: 0) report a matrix stride; default-block uniforms -1.
        GL_UNIFORM_MATRIX_STRIDE | GL_MATRIX_STRIDE => {
            if buffered {
                u.matrix_stride
            } else {
                -1
            }
        }
        GL_UNIFORM_IS_ROW_MAJOR | GL_IS_ROW_MAJOR => {
            let t = leaf_type(&u.ty);
            i64::from(u.block_index >= 0 && matches!(t, GType::Matrix(m) if m.row_major))
        }
        GL_UNIFORM_ATOMIC_COUNTER_BUFFER_INDEX | GL_ATOMIC_COUNTER_BUFFER_INDEX => match u.atomic_counter_binding {
            Some(b) => l.atomic_counter_buffers.iter().position(|x| x.binding == b).map_or(-1, |i| i as i64),
            None => -1,
        },
        GL_LOCATION => u.location,
        _ => return None,
    })
}

fn one(v: i64) -> PropValue {
    PropValue::One(v)
}

/// Active resources of `iface` (`None` for an invalid interface). Indices into the returned list are the GL
/// resource indices (TS `programResources`).
pub fn program_resources(p: &Program, iface: GLenum) -> Option<Vec<ProgramResource<'_>>> {
    if !is_program_interface(iface) {
        return None;
    }
    let l: &ProgramLayout = match (p.link_status, p.layout.as_ref()) {
        (true, Some(l)) => l,
        _ => return Some(Vec::new()),
    };
    let stages = ordered_stages(l);
    let from_spirv = p.from_spirv;
    Some(match iface {
        GL_UNIFORM => l
            .uniforms
            .iter()
            .map(|u| {
                let key = if u.block_index >= 0 {
                    block_key(l.uniform_blocks.get(u.block_index as usize).map_or("", |b| b.name.as_str()))
                } else {
                    format!("uniform:{}", root_name(&u.name))
                };
                let users = using_stages(l, uniform_stages(l, u), &key);
                ProgramResource::new(u.name.clone(), move |pn| {
                    if let Some(r) = referenced_by(pn, &users) {
                        return one(r);
                    }
                    match pn {
                        GL_NAME_LENGTH | GL_TYPE | GL_ARRAY_SIZE | GL_OFFSET | GL_BLOCK_INDEX | GL_ARRAY_STRIDE | GL_MATRIX_STRIDE | GL_IS_ROW_MAJOR => {
                            one(uniform_property_value(from_spirv, l, u, pn).unwrap_or(0))
                        }
                        GL_ATOMIC_COUNTER_BUFFER_INDEX => one(match u.atomic_counter_binding {
                            Some(b) => l.atomic_counter_buffers.iter().position(|x| x.binding == b).map_or(-1, |i| i as i64),
                            None => -1,
                        }),
                        GL_LOCATION => one(if u.block_index >= 0 || u.atomic_counter_binding.is_some() {
                            -1
                        } else {
                            p.uniform_location_names.get(&u.name).copied().unwrap_or(-1)
                        }),
                        _ => PropValue::None,
                    }
                })
            })
            .collect(),
        GL_UNIFORM_BLOCK | GL_SHADER_STORAGE_BLOCK => {
            let ubo = iface == GL_UNIFORM_BLOCK;
            let blocks = if ubo { &l.uniform_blocks } else { &l.storage_blocks };
            let bindings = if ubo { &p.ubo_bindings } else { &p.ssbo_bindings };
            let vars = if ubo { None } else { Some((storage_buffer_variables(p, l), storage_block_firsts(l))) };
            blocks
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let active: Vec<i64> = match &vars {
                        // The elements of a block array share the variables of the first element.
                        Some((vars, firsts)) => vars.iter().enumerate().filter(|(_, v)| v.block == firsts[i]).map(|(k, _)| k as i64).collect(),
                        None => b.uniform_indices.clone(),
                    };
                    let users = using_stages(l, b.vars.iter().map(|v| v.stage).collect(), &block_key(&b.name));
                    let binding = bindings.get(i).copied();
                    ProgramResource::new(b.name.clone(), move |pn| {
                        if let Some(r) = referenced_by(pn, &users) {
                            return one(r);
                        }
                        match pn {
                            GL_NAME_LENGTH => one(b.name.len() as i64 + 1),
                            GL_BUFFER_BINDING => binding.map_or(PropValue::None, one),
                            GL_BUFFER_DATA_SIZE => one(b.data_size.unwrap_or(b.size)),
                            GL_NUM_ACTIVE_VARIABLES => one(active.len() as i64),
                            GL_ACTIVE_VARIABLES => PropValue::Many(active.clone()),
                            _ => PropValue::None,
                        }
                    })
                })
                .collect()
        }
        GL_BUFFER_VARIABLE => storage_buffer_variables(p, l)
            .into_iter()
            .map(|v| {
                let block = &l.storage_blocks[v.block];
                let users = using_stages(l, block.vars.iter().map(|x| x.stage).collect(), &block_key(&block.name));
                ProgramResource::new(v.name.clone(), move |pn| {
                    if let Some(r) = referenced_by(pn, &users) {
                        return one(r);
                    }
                    match pn {
                        GL_NAME_LENGTH => one(v.name.len() as i64 + 1),
                        GL_TYPE => one(i64::from(gl_type_enum(&v.ty))),
                        GL_ARRAY_SIZE => one(v.size),
                        GL_OFFSET => one(v.offset),
                        GL_BLOCK_INDEX => one(v.block as i64),
                        GL_ARRAY_STRIDE => one(v.array_stride),
                        GL_MATRIX_STRIDE => one(v.matrix_stride),
                        GL_IS_ROW_MAJOR => one(i64::from(v.row_major)),
                        GL_TOP_LEVEL_ARRAY_SIZE => one(v.top_size),
                        GL_TOP_LEVEL_ARRAY_STRIDE => one(v.top_stride),
                        _ => PropValue::None,
                    }
                })
            })
            .collect(),
        GL_ATOMIC_COUNTER_BUFFER => l
            .atomic_counter_buffers
            .iter()
            .map(|b| {
                let active: Vec<i64> =
                    l.uniforms.iter().enumerate().filter(|(_, u)| u.atomic_counter_binding == Some(b.binding)).map(|(k, _)| k as i64).collect();
                let users = using_stages(l, b.vars.iter().map(|v| v.stage).collect(), &format!("ac:{}", b.binding));
                ProgramResource::new("", move |pn| {
                    if let Some(r) = referenced_by(pn, &users) {
                        return one(r);
                    }
                    match pn {
                        GL_BUFFER_BINDING => one(b.binding),
                        GL_BUFFER_DATA_SIZE => one(b.data_size),
                        GL_NUM_ACTIVE_VARIABLES => one(active.len() as i64),
                        GL_ACTIVE_VARIABLES => PropValue::Many(active.clone()),
                        _ => PropValue::None,
                    }
                })
            })
            .collect(),
        GL_PROGRAM_INPUT => {
            let Some(first) = stages.first() else { return Some(Vec::new()) };
            if first.stage == ShaderStage::Compute {
                // Compute shaders: the built-in inputs they use (dEQP-GLES31 program_input.resource_list.compute).
                let mut res = Vec::new();
                for b in &first.builtin_inputs {
                    if let Some((name, ty)) = compute_builtin_input(b) {
                        res.push(io_resource(name.to_string(), ty, 1, -1, ShaderStage::Compute, false, None, 0));
                    }
                }
                return Some(res);
            }
            if first.stage != ShaderStage::Vertex {
                return Some(stage_io(first, false));
            }
            let mut res = Vec::new();
            for a in &l.attributes {
                if !a.referenced && !from_spirv {
                    continue;
                }
                let t = first.inputs.iter().find(|v| v.borrow().name == a.name).map(|v| v.borrow().ty.clone());
                let loc = if a.slot.is_some() { -1 } else { a.location };
                if let Some(GType::Array(of, _)) = &t {
                    if let GType::Array(..) = **of {
                        // Arrays of arrays: one resource per array of the innermost dimension ("a[1][0]", GL 4.6 section 7.3.1.1).
                        let mut dims: Vec<i64> = Vec::new();
                        let mut e = t.as_ref().expect("array");
                        while let GType::Array(of, n) = e {
                            dims.push((*n).max(1));
                            e = of;
                        }
                        let inner = dims.pop().unwrap_or(1);
                        let per = attrib_location_count(e) * inner;
                        let count: i64 = dims.iter().product();
                        for i in 0..count {
                            let mut idx = String::new();
                            let mut r = i;
                            for k in (0..dims.len()).rev() {
                                idx = format!("[{}]{idx}", r % dims[k]);
                                r /= dims[k];
                            }
                            res.push(io_resource(
                                format!("{}{idx}[0]", a.name),
                                a.gl_type,
                                inner,
                                if loc < 0 { -1 } else { loc + i * per },
                                ShaderStage::Vertex,
                                false,
                                None,
                                a.component.unwrap_or(0),
                            ));
                        }
                        continue;
                    }
                }
                let arrayed = a.size > 1 || matches!(t, Some(GType::Array(..)));
                res.push(io_resource(
                    if arrayed { format!("{}[0]", a.name) } else { a.name.clone() },
                    a.gl_type,
                    a.size,
                    loc,
                    ShaderStage::Vertex,
                    false,
                    None,
                    a.component.unwrap_or(0),
                ));
            }
            for b in &first.builtin_inputs {
                for x in builtin_io(b) {
                    res.push(io_resource(x.name.to_string(), x.ty, 1, -1, ShaderStage::Vertex, false, None, 0));
                }
            }
            res
        }
        GL_PROGRAM_OUTPUT => {
            let Some(last) = stages.last() else { return Some(Vec::new()) };
            if last.stage == ShaderStage::Compute {
                return Some(Vec::new());
            }
            if last.stage != ShaderStage::Fragment {
                return Some(stage_io(last, true));
            }
            let outs = l.frag_outputs_reflect.as_ref().unwrap_or(&l.frag_outputs);
            let mut res: Vec<ProgramResource> = outs
                .iter()
                .map(|o| {
                    let arr = matches!(o.ty, GType::Array(..)) && !o.name.ends_with(']');
                    let size = match &o.ty {
                        GType::Array(_, n) => (*n).max(1),
                        _ => 1,
                    };
                    io_resource(
                        if arr { format!("{}[0]", o.name) } else { o.name.clone() },
                        gl_type_enum(leaf_type(&o.ty)),
                        size,
                        o.location,
                        ShaderStage::Fragment,
                        false,
                        Some(o.index),
                        o.component.unwrap_or(0),
                    )
                })
                .collect();
            for b in &last.builtin_outputs {
                for x in builtin_io(b) {
                    if !res.iter().any(|r| r.name == x.name) {
                        res.push(io_resource(x.name.to_string(), x.ty, x.size.unwrap_or(1), -1, ShaderStage::Fragment, false, Some(-1), 0));
                    }
                }
            }
            res
        }
        GL_TRANSFORM_FEEDBACK_VARYING | GL_TRANSFORM_FEEDBACK_BUFFER => match &p.xfb {
            Some(xfb) => xfb_resources(p, xfb, iface == GL_TRANSFORM_FEEDBACK_VARYING),
            None => Vec::new(),
        },
        _ => return Some(subroutine_resources(l, iface)),
    })
}

/// The subroutine / subroutine uniform interfaces (the tail of TS `programResources`).
fn subroutine_resources(l: &ProgramLayout, iface: GLenum) -> Vec<ProgramResource<'_>> {
    let Some((stage, uniform)) = subroutine_interface(iface) else { return Vec::new() };
    let Some(info) = l.stages.get(&stage).and_then(|s| s.subroutines.as_ref()) else { return Vec::new() };
    if !uniform {
        // The resource index of a subroutine is its subroutine index (explicit layout(index) may leave gaps, which
        // hold unnamed placeholders).
        let count = info.functions.iter().map(|f| f.index + 1).fold(0, i64::max);
        return (0..count)
            .map(|i| {
                let name = info.functions.iter().find(|f| f.index == i).map(|f| f.name.clone()).unwrap_or_default();
                let len = name.len() as i64 + 1;
                ProgramResource::new(name, move |pn| if pn == GL_NAME_LENGTH { one(len) } else { PropValue::None })
            })
            .collect();
    }
    info.uniforms
        .iter()
        .map(|u| {
            let name = subroutine_uniform_name(u);
            let len = name.len() as i64 + 1;
            ProgramResource::new(name, move |pn| match pn {
                GL_NAME_LENGTH => one(len),
                GL_ARRAY_SIZE => one(u.size),
                GL_LOCATION => one(u.location),
                GL_NUM_COMPATIBLE_SUBROUTINES => one(u.compatible.len() as i64),
                GL_COMPATIBLE_SUBROUTINES => PropValue::Many(u.compatible.clone()),
                _ => PropValue::None,
            })
        })
        .collect()
}

/// Location of a program input / output name ("x", "x[2]", "Block.member"), or -1 (TS `ioLocation`).
pub fn io_location(resources: &[ProgramResource], name: &str) -> i64 {
    // /^(.*?)(?:\[(\d+)\])?$/: a trailing index group is split off.
    let (base, idx) = match strip_index_suffix(name) {
        Some((b, d)) => (b, Some(d.parse::<i64>().unwrap_or(i64::MAX))),
        None => (name, None),
    };
    let k = idx.unwrap_or(0);
    for r in resources {
        let rb = r.name.strip_suffix("[0]").unwrap_or(&r.name);
        if rb != base && r.name != name {
            continue;
        }
        if r.name == name && idx.is_some() && !r.name.ends_with("[0]") {
            return r.prop(GL_LOCATION).num(-1);
        }
        let loc = r.prop(GL_LOCATION).num(-1);
        let size = r.prop(GL_ARRAY_SIZE).num(1);
        if loc < 0 {
            return -1;
        }
        if k >= size.max(1) {
            return -1;
        }
        if k != 0 && !r.name.ends_with("[0]") {
            return -1;
        }
        // Each array element of these types takes as many locations as its matrix columns (vectors: one).
        let cols = matrix_columns(r.prop(GL_TYPE).num(0) as GLenum);
        return loc + k * cols;
    }
    -1
}

#[allow(non_upper_case_globals)]
fn matrix_columns(t: GLenum) -> i64 {
    match t {
        GL_FLOAT_MAT2 | GL_FLOAT_MAT2x3 | GL_FLOAT_MAT2x4 => 2,
        GL_FLOAT_MAT3 | GL_FLOAT_MAT3x2 | GL_FLOAT_MAT3x4 => 3,
        GL_FLOAT_MAT4 | GL_FLOAT_MAT4x2 | GL_FLOAT_MAT4x3 => 4,
        _ => 1,
    }
}

/// Resource index of `name`: exact match, or the array base name of an "x[0]" resource (TS `resourceIndex`).
pub fn resource_index(resources: &[ProgramResource], name: &str) -> Option<usize> {
    // The transform feedback placeholders are resources without an index by name.
    if name == "gl_NextBuffer" || (name.len() == 18 && name.starts_with("gl_SkipComponents") && matches!(name.as_bytes()[17], b'1'..=b'4')) {
        return None;
    }
    // "a" and "a[2][1]" name the arrays whose first element resources are "a[0]" / "a[2][1][0]".
    resources.iter().position(|r| r.name == name).or_else(|| {
        let with = format!("{name}[0]");
        resources.iter().position(|r| r.name == with)
    })
}
