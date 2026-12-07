//! Program input / output and transform feedback resources of the program interface queries.
//!
//! Ports the shader I/O half of `src/gl/program-interface.ts` (`ioResource`, `stageIo`, the built-in tables and the
//! transform feedback varying / buffer resources); the rest is in `program_interface.rs`.

use gl_shader::linker::{gl_type_enum, ProgramLayout};
use gl_shader::translator::util::location_count;
use gl_shader::translator::{InterfaceVar, ShaderStage, TranslatedStage};
use gl_shader::types::GType;

use super::program_interface::{gl_type_bytes, leaf_type, referenced_by, PropValue, ProgramResource};
use super::{Program, XfbLayout};
use crate::enums::*;
use crate::types::GLenum;

/// Built-in shader input / output as a program resource: name, GL type, array size, per-patch.
pub(super) struct BuiltinIo {
    pub name: &'static str,
    pub ty: GLenum,
    pub size: Option<i64>,
    pub patch: bool,
}

const fn b(name: &'static str, ty: GLenum) -> BuiltinIo {
    BuiltinIo { name, ty, size: None, patch: false }
}

const fn bs(name: &'static str, ty: GLenum, size: i64) -> BuiltinIo {
    BuiltinIo { name, ty, size: Some(size), patch: false }
}

/// TS `BUILTIN_IO[name] ?? []`.
pub(super) fn builtin_io(name: &str) -> &'static [BuiltinIo] {
    const VERTEX_ID: [BuiltinIo; 1] = [b("gl_VertexID", GL_INT)];
    const INSTANCE_ID: [BuiltinIo; 1] = [b("gl_InstanceID", GL_INT)];
    const DRAW_ID: [BuiltinIo; 1] = [b("gl_DrawID", GL_INT)];
    const BASE_VERTEX: [BuiltinIo; 1] = [b("gl_BaseVertex", GL_INT)];
    const BASE_INSTANCE: [BuiltinIo; 1] = [b("gl_BaseInstance", GL_INT)];
    const POSITION: [BuiltinIo; 1] = [b("gl_Position", GL_FLOAT_VEC4)];
    const POINT_SIZE: [BuiltinIo; 1] = [b("gl_PointSize", GL_FLOAT)];
    const CLIP_DISTANCE: [BuiltinIo; 1] = [bs("gl_ClipDistance[0]", GL_FLOAT, 8)];
    const CULL_DISTANCE: [BuiltinIo; 1] = [bs("gl_CullDistance[0]", GL_FLOAT, 8)];
    const PER_VERTEX: [BuiltinIo; 1] = [b("gl_PerVertex.gl_Position", GL_FLOAT_VEC4)];
    const FRAG_COORD: [BuiltinIo; 1] = [b("gl_FragCoord", GL_FLOAT_VEC4)];
    const FRONT_FACING: [BuiltinIo; 1] = [b("gl_FrontFacing", GL_BOOL)];
    const POINT_COORD: [BuiltinIo; 1] = [b("gl_PointCoord", GL_FLOAT_VEC2)];
    const PRIMITIVE_ID: [BuiltinIo; 1] = [b("gl_PrimitiveID", GL_INT)];
    const PRIMITIVE_ID_IN: [BuiltinIo; 1] = [b("gl_PrimitiveIDIn", GL_INT)];
    const INVOCATION_ID: [BuiltinIo; 1] = [b("gl_InvocationID", GL_INT)];
    const PATCH_VERTICES_IN: [BuiltinIo; 1] = [b("gl_PatchVerticesIn", GL_INT)];
    const TESS_COORD: [BuiltinIo; 1] = [b("gl_TessCoord", GL_FLOAT_VEC3)];
    const TESS_LEVEL_OUTER: [BuiltinIo; 1] = [BuiltinIo { name: "gl_TessLevelOuter[0]", ty: GL_FLOAT, size: Some(4), patch: true }];
    const TESS_LEVEL_INNER: [BuiltinIo; 1] = [BuiltinIo { name: "gl_TessLevelInner[0]", ty: GL_FLOAT, size: Some(2), patch: true }];
    const SAMPLE_ID: [BuiltinIo; 1] = [b("gl_SampleID", GL_INT)];
    const SAMPLE_POSITION: [BuiltinIo; 1] = [b("gl_SamplePosition", GL_FLOAT_VEC2)];
    const SAMPLE_MASK_IN: [BuiltinIo; 1] = [bs("gl_SampleMaskIn[0]", GL_INT, 1)];
    const SAMPLE_MASK: [BuiltinIo; 1] = [bs("gl_SampleMask[0]", GL_INT, 1)];
    const FRAG_DEPTH: [BuiltinIo; 1] = [b("gl_FragDepth", GL_FLOAT)];
    const LAYER: [BuiltinIo; 1] = [b("gl_Layer", GL_INT)];
    const VIEWPORT_INDEX: [BuiltinIo; 1] = [b("gl_ViewportIndex", GL_INT)];
    const HELPER_INVOCATION: [BuiltinIo; 1] = [b("gl_HelperInvocation", GL_BOOL)];
    match name {
        "gl_VertexID" => &VERTEX_ID,
        "gl_InstanceID" => &INSTANCE_ID,
        "gl_DrawID" => &DRAW_ID,
        "gl_BaseVertex" => &BASE_VERTEX,
        "gl_BaseInstance" => &BASE_INSTANCE,
        "gl_Position" => &POSITION,
        "gl_PointSize" => &POINT_SIZE,
        "gl_ClipDistance" => &CLIP_DISTANCE,
        "gl_CullDistance" => &CULL_DISTANCE,
        "gl_in" | "gl_out" => &PER_VERTEX,
        "gl_FragCoord" => &FRAG_COORD,
        "gl_FrontFacing" => &FRONT_FACING,
        "gl_PointCoord" => &POINT_COORD,
        "gl_PrimitiveID" => &PRIMITIVE_ID,
        "gl_PrimitiveIDIn" => &PRIMITIVE_ID_IN,
        "gl_InvocationID" => &INVOCATION_ID,
        "gl_PatchVerticesIn" => &PATCH_VERTICES_IN,
        "gl_TessCoord" => &TESS_COORD,
        "gl_TessLevelOuter" => &TESS_LEVEL_OUTER,
        "gl_TessLevelInner" => &TESS_LEVEL_INNER,
        "gl_SampleID" => &SAMPLE_ID,
        "gl_SamplePosition" => &SAMPLE_POSITION,
        "gl_SampleMaskIn" => &SAMPLE_MASK_IN,
        "gl_SampleMask" => &SAMPLE_MASK,
        "gl_FragDepth" => &FRAG_DEPTH,
        "gl_Layer" => &LAYER,
        "gl_ViewportIndex" => &VIEWPORT_INDEX,
        "gl_HelperInvocation" => &HELPER_INVOCATION,
        _ => &[],
    }
}

/// TS `COMPUTE_BUILTIN_INPUTS[name]`: (resource name, GL type).
pub(super) fn compute_builtin_input(name: &str) -> Option<(&'static str, GLenum)> {
    Some(match name {
        "gl_NumWorkGroups" => ("gl_NumWorkGroups", GL_UNSIGNED_INT_VEC3),
        "gl_WorkGroupID" => ("gl_WorkGroupID", GL_UNSIGNED_INT_VEC3),
        "gl_LocalInvocationID" => ("gl_LocalInvocationID", GL_UNSIGNED_INT_VEC3),
        "gl_GlobalInvocationID" => ("gl_GlobalInvocationID", GL_UNSIGNED_INT_VEC3),
        "gl_LocalInvocationIndex" => ("gl_LocalInvocationIndex", GL_UNSIGNED_INT),
        _ => return None,
    })
}

/// One property set for a shader input/output resource (TS `ioResource`).
#[allow(clippy::too_many_arguments)]
pub(super) fn io_resource<'a>(
    name: String, ty: GLenum, size: i64, location: i64, stage: ShaderStage, patch: bool, location_index: Option<i64>, component: i64,
) -> ProgramResource<'a> {
    let len = name.len() as i64 + 1;
    ProgramResource::new(name, move |pn| match pn {
        GL_NAME_LENGTH => PropValue::One(len),
        GL_TYPE => PropValue::One(i64::from(ty)),
        GL_ARRAY_SIZE => PropValue::One(size),
        GL_LOCATION => PropValue::One(location),
        GL_IS_PER_PATCH => PropValue::One(i64::from(patch)),
        GL_LOCATION_COMPONENT => PropValue::One(component),
        GL_LOCATION_INDEX => location_index.map_or(PropValue::None, PropValue::One),
        _ => referenced_by(pn, &[stage]).map_or(PropValue::None, PropValue::One),
    })
}

/// Linked stages in pipeline order (TS `orderedStages`).
pub(super) fn ordered_stages(l: &ProgramLayout) -> Vec<&TranslatedStage> {
    const ORDER: [ShaderStage; 6] =
        [ShaderStage::Vertex, ShaderStage::TessControl, ShaderStage::TessEvaluation, ShaderStage::Geometry, ShaderStage::Fragment, ShaderStage::Compute];
    ORDER.iter().filter_map(|s| l.stages.get(s).map(|st| &**st)).collect()
}

/// `/^(\w+)\[(\d+)\]\.(.*)$/`: (block name, index text, member).
fn split_block_array_member(name: &str) -> Option<(&str, &str, &str)> {
    let w = name.bytes().take_while(|c| c.is_ascii_alphanumeric() || *c == b'_').count();
    if w == 0 {
        return None;
    }
    let rest = name[w..].strip_prefix('[')?;
    let d = rest.bytes().take_while(u8::is_ascii_digit).count();
    if d == 0 {
        return None;
    }
    let member = rest[d..].strip_prefix("].")?;
    Some((&name[..w], &rest[..d], member))
}

/// Structures: one resource per basic-type member, "s.a", "s[1].b" (GL 4.6 / ES 3.2 section 7.3.1.1).
fn add_struct_members(res: &mut Vec<ProgramResource<'_>>, nm: &str, ty: &GType, mut loc: i64, st: &TranslatedStage, patch: bool, out: bool) {
    match ty {
        GType::Struct(s) => {
            for f in &s.fields {
                add_struct_members(res, &format!("{nm}.{}", f.name), &f.ty, loc, st, patch, out);
                if loc >= 0 {
                    loc += location_count(&f.ty);
                }
            }
        }
        GType::Array(of, n) if matches!(leaf_type(ty), GType::Struct(_)) => {
            for i in 0..(*n).max(1) {
                add_struct_members(res, &format!("{nm}[{i}]"), of, if loc >= 0 { loc + i * location_count(of) } else { -1 }, st, patch, out);
            }
        }
        _ => {
            let (a, size) = match ty {
                GType::Array(_, n) => (true, (*n).max(1)),
                _ => (false, 1),
            };
            res.push(io_resource(
                if a { format!("{nm}[0]") } else { nm.to_string() },
                gl_type_enum(leaf_type(ty)),
                size,
                loc,
                st.stage,
                patch,
                if out { Some(-1) } else { None },
                0,
            ));
        }
    }
}

/// Inputs or outputs of a stage that is not the vertex input / fragment output stage (TS `stageIo`).
pub(super) fn stage_io<'a>(st: &TranslatedStage, out: bool) -> Vec<ProgramResource<'a>> {
    let mut res: Vec<ProgramResource<'a>> = Vec::new();
    // Per-vertex arrays of these stages drop their outermost array dimension.
    let per_vertex = if !out {
        matches!(st.stage, ShaderStage::TessControl | ShaderStage::TessEvaluation | ShaderStage::Geometry)
    } else {
        st.stage == ShaderStage::TessControl
    };
    let vars = match &st.io_reflect {
        Some(io) => {
            if out {
                &io.outputs
            } else {
                &io.inputs
            }
        }
        None => {
            if out {
                &st.outputs
            } else {
                &st.inputs
            }
        }
    };
    for v0 in vars {
        let mut v: InterfaceVar = v0.borrow().clone();
        if v.hidden {
            continue;
        }
        if st.es_version != 0 {
            // ESSL interface blocks (dEQP-GLES31 program_interface_query): members of blocks without an instance name are
            // named by the member alone; members of block arrays once, without the block index ("Block.member").
            if v.anonymous_block {
                v.name = match v.name.find('.') {
                    Some(i) => v.name[i + 1..].to_string(),
                    None => v.name.clone(),
                };
            } else if let Some((blk, idx, member)) = split_block_array_member(&v.name) {
                if idx != "0" {
                    continue;
                }
                v.name = format!("{blk}.{member}");
            }
        }
        let mut t = v.ty.clone();
        // A per-vertex variable outside a block keeps its per-vertex array ("x[0]", ARRAY_SIZE = vertices), as Mesa
        // (piglit arb_program_interface_query resource-query); members of per-vertex blocks drop it ("Block.member").
        let plain = !v.name.contains('.') && !v.anonymous_block && !v.name.starts_with("gl_");
        if per_vertex && !v.patch && plain {
            let elem: Option<GType> = if v.per_vertex {
                Some(t.clone())
            } else if let GType::Array(of, _) = &t {
                Some((**of).clone())
            } else {
                None
            };
            // (Unsized tessellation inputs have gl_MaxPatchVertices elements.)
            let n = if v.per_vertex {
                if st.stage == ShaderStage::Geometry || out {
                    st.geometry.as_ref().map_or(1, |g| g.verts)
                } else {
                    32
                }
            } else if let GType::Array(_, n) = &t {
                if *n < 0 && st.stage != ShaderStage::Geometry {
                    32
                } else {
                    *n
                }
            } else {
                0
            };
            if let Some(elem) = elem {
                if !matches!(elem, GType::Array(..)) && n > 0 {
                    res.push(io_resource(
                        format!("{}[0]", v.name),
                        gl_type_enum(&elem),
                        n,
                        v.location.unwrap_or(-1),
                        st.stage,
                        false,
                        if out { Some(-1) } else { None },
                        v.component.unwrap_or(0),
                    ));
                    continue;
                }
            }
        }
        let vertex_arrayed = per_vertex && !v.patch && (v.per_vertex || matches!(t, GType::Array(..)));
        if per_vertex && !v.patch && !v.per_vertex {
            if let GType::Array(of, _) = &t {
                t = (**of).clone();
            }
        }
        let arr = matches!(t, GType::Array(..));
        if matches!(leaf_type(&t), GType::Struct(_)) {
            // A plain per-vertex variable keeps its per-vertex array, first element ("x[0][0].a", KHR-GL46
            // enhanced_layouts varying_structure_locations; as the non-aggregate "x[0]" above).
            let base = if vertex_arrayed && plain { format!("{}[0]", v.name) } else { v.name.clone() };
            add_struct_members(&mut res, &base, &t, v.location.unwrap_or(-1), st, v.patch, out);
            continue;
        }
        let name = if arr && !v.name.ends_with(']') { format!("{}[0]", v.name) } else { v.name.clone() };
        let size = match &t {
            GType::Array(_, n) => (*n).max(1),
            _ => 1,
        };
        res.push(io_resource(
            name,
            gl_type_enum(leaf_type(&t)),
            size,
            v.location.unwrap_or(-1),
            st.stage,
            v.patch,
            if out { Some(-1) } else { None },
            v.component.unwrap_or(0),
        ));
    }
    let builtins = if out { &st.builtin_outputs } else { &st.builtin_inputs };
    for bn in builtins {
        for x in builtin_io(bn) {
            if res.iter().any(|r| r.name == x.name) {
                continue;
            }
            res.push(io_resource(x.name.to_string(), x.ty, x.size.unwrap_or(1), -1, st.stage, x.patch, if out { Some(-1) } else { None }, 0));
        }
    }
    res
}

/// One captured varying with its capture position (the TS local record of the transform feedback case).
struct Varying {
    name: String,
    ty: GLenum,
    size: i64,
    offset: i64,
    buffer: i64,
}

/// The transform feedback varying (`varyings_iface`) or buffer resources of a linked program.
pub(super) fn xfb_resources<'a>(p: &Program, xfb: &'a XfbLayout, varyings_iface: bool) -> Vec<ProgramResource<'a>> {
    let separate = p.tf_mode == GL_SEPARATE_ATTRIBS;
    let mut varyings: Vec<Varying> = Vec::new();
    let mut buffer: i64 = 0;
    let mut offset: i64 = 0;
    for v in &xfb.varyings {
        if let Some(b) = v.buffer {
            // Declared in the shader (xfb_buffer / xfb_offset), or by SPIR-V Offset / XfbBuffer decorations.
            varyings.push(Varying { name: v.name.clone(), ty: v.ty, size: v.size, offset: v.offset.unwrap_or(0), buffer: b });
            continue;
        }
        if v.name == "gl_NextBuffer" {
            // A resource of its own (TYPE NONE, ARRAY_SIZE 0) that moves capture to the next buffer.
            varyings.push(Varying { name: v.name.clone(), ty: GL_NONE, size: 0, offset: -1, buffer });
            buffer += 1;
            offset = 0;
            continue;
        }
        let skip = v.name.strip_prefix("gl_SkipComponents").filter(|d| d.len() == 1 && matches!(d.as_bytes()[0], b'1'..=b'4')).map(|d| i64::from(d.as_bytes()[0] - b'0'));
        let bytes = match skip {
            Some(n) => n * 4,
            None => gl_type_bytes(v.ty) * v.size.max(1),
        };
        varyings.push(Varying {
            name: v.name.clone(),
            ty: if skip.is_some() { GL_NONE } else { v.ty },
            size: skip.unwrap_or(v.size),
            offset: if skip.is_some() { -1 } else { offset },
            buffer,
        });
        if separate {
            buffer += 1;
        } else {
            offset += bytes;
        }
    }
    let mut buffers: Vec<i64> = varyings.iter().map(|v| v.buffer).collect();
    buffers.sort_unstable();
    buffers.dedup();
    if varyings_iface {
        return varyings
            .into_iter()
            .map(|v| {
                let index = buffers.iter().position(|b| *b == v.buffer).map_or(-1, |i| i as i64);
                let len = v.name.len() as i64 + 1;
                ProgramResource::new(v.name, move |pn| match pn {
                    GL_NAME_LENGTH => PropValue::One(len),
                    GL_TYPE => PropValue::One(i64::from(v.ty)),
                    GL_ARRAY_SIZE => PropValue::One(v.size),
                    GL_OFFSET => PropValue::One(v.offset),
                    GL_TRANSFORM_FEEDBACK_BUFFER_INDEX => PropValue::One(index),
                    _ => PropValue::None,
                })
            })
            .collect();
    }
    buffers
        .iter()
        .map(|bi| {
            let bi = *bi;
            let active: Vec<i64> = varyings.iter().enumerate().filter(|(_, v)| v.buffer == bi && v.ty != GL_NONE).map(|(k, _)| k as i64).collect();
            let binding = i64::from(xfb.binding_of(bi as u32));
            let stride = usize::try_from(bi).ok().and_then(|i| xfb.strides.get(i)).copied().unwrap_or(0);
            ProgramResource::new("", move |pn| match pn {
                GL_BUFFER_BINDING => PropValue::One(binding),
                GL_NUM_ACTIVE_VARIABLES => PropValue::One(active.len() as i64),
                GL_ACTIVE_VARIABLES => PropValue::Many(active.clone()),
                GL_TRANSFORM_FEEDBACK_BUFFER_STRIDE => PropValue::One(i64::from(stride)),
                _ => PropValue::None,
            })
        })
        .collect()
}
