//! `glGet*` of the implementation-dependent limits that do not belong to one subsystem (shader, vertex, draw and
//! debug limits, the compute work group sizes, point / line ranges). Values follow the TypeScript engine
//! (`GL46.getParameter`): WebGPU device limits where they exist, the engine's fixed capacities otherwise.

use crate::context::Profile;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};
use gpu::Feature;

/// Vertex attributes (and bindings) of a context.
pub(crate) const MAX_VERTEX_ATTRIBS: i64 = 32;
/// Default uniform block components per stage.
const MAX_DEFAULT_UNIFORM_COMPONENTS: i64 = 16384;
/// Uniform blocks per stage: WebGPU uniform buffer slots plus read-only storage buffers beyond them.
const MAX_STAGE_UNIFORM_BLOCKS: i64 = 14;
/// Shader storage blocks per stage.
const MAX_SSBO_BLOCKS: i64 = 16;
const MAX_ATOMIC_COUNTER_BINDINGS: i64 = 8;
const MAX_ATOMIC_COUNTERS: i64 = 4096;
const MAX_ATOMIC_COUNTER_BUFFER_SIZE: i64 = 16384;
const MAX_IMAGE_UNITS: i64 = 8;
const MAX_DRAW_BUFFERS: i64 = 8;
const MAX_SAMPLE_COUNT: i64 = 32;
const MAX_UNIFORM_LOCATIONS: i64 = 16384;
const MAX_VERTEX_STREAMS: i64 = 4;
/// `GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS`: the reported limit and what linking a geometry shader enforces.
pub(crate) const MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS: i64 = 1024;
const SPARSE_MAX_3D_SIZE: i64 = 2048;
const SPARSE_BUFFER_PAGE_SIZE: i64 = 65536;
const MAX_LABEL_LENGTH: i64 = 256;
const MAX_DEBUG_MESSAGE_LENGTH: i64 = 1024;
const MAX_DEBUG_LOGGED_MESSAGES: i64 = 64;
const MAX_DEBUG_GROUP_STACK_DEPTH: i64 = 64;
/// Fixed function texture units / coordinate sets of the compatibility profile.
const FF_MAX_TEXTURE_UNITS: i64 = 8;

/// `GL_MAX_COMPUTE_VARIABLE_GROUP_SIZE_ARB` and `GL_MAX_COMPUTE_VARIABLE_GROUP_INVOCATIONS_ARB`.
const MAX_COMPUTE_VARIABLE_GROUP_SIZE: u32 = 0x9345;
const MAX_COMPUTE_VARIABLE_GROUP_INVOCATIONS: u32 = 0x9344;
/// `GL_MAX_GEOMETRY_VARYING_COMPONENTS_ARB` / `GL_MAX_VERTEX_VARYING_COMPONENTS_ARB`.
const MAX_GEOMETRY_VARYING_COMPONENTS: u32 = 0x8DDD;
const MAX_VERTEX_VARYING_COMPONENTS: u32 = 0x8DDE;
/// `GL_ALIASED_POINT_SIZE_RANGE`.
const ALIASED_POINT_SIZE_RANGE: u32 = 0x846D;
/// `GL_MIN_MAP_BUFFER_ALIGNMENT`.
const MIN_MAP_BUFFER_ALIGNMENT: u32 = 0x90BC;

/// `glGet*` of the limits; `None`: not a limit pname.
/// EXT_shader_framebuffer_fetch: `GL_FRAGMENT_SHADER_DISCARDS_SAMPLES_EXT` (see `get_state`).
const FRAGMENT_SHADER_DISCARDS_SAMPLES: bool = true;

pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    use Value::*;
    let lim = ctx.limits().clone();
    let es = ctx.attribs.profile == Profile::Es;
    let compat = ctx.attribs.profile == Profile::Compatibility;
    let dim_2d = lim.max_texture_dimension_2d.min(i32::MAX as u64) as i64;
    let stage_ssbo = MAX_SSBO_BLOCKS.min(lim.max_storage_buffers_per_shader_stage as i64);
    // Vertex, tessellation and geometry stages keep up to 4 internal storage buffers in the same WebGPU stage.
    let pulled_ssbo = MAX_SSBO_BLOCKS.min((lim.max_storage_buffers_per_shader_stage as i64 - 4).max(0));
    // (The images past the storage textures of a stage are bound as buffers: see `LinkOptions::max_storage_textures`.)
    let image_uniforms = MAX_IMAGE_UNITS;
    let inter = lim.max_inter_stage_shader_variables as i64;
    let block_comps = MAX_STAGE_UNIFORM_BLOCKS * (lim.max_uniform_buffer_binding_size.min(i64::MAX as u64) as i64) / 4 + MAX_DEFAULT_UNIFORM_COMPONENTS;
    let atomic_buffers = MAX_ATOMIC_COUNTER_BINDINGS.min(lim.max_storage_buffers_per_shader_stage as i64);
    let int = |v: i64| Some(Ok(Values::new(&[Int(v)])));
    let float = |v: f64| Some(Ok(Values::new(&[Float(v)])));
    let boolean = |v: bool| Some(Ok(Values::new(&[Bool(v)])));
    let range = |a: f64, b: f64| Some(Ok(Values::new(&[Float(a), Float(b)])));
    let triple = |v: [u64; 3]| Some(Ok(Values::new(&v.map(|x| Int(x.min(i32::MAX as u64) as i64)))));
    match pname {
        GL_MAX_VIEWPORTS => int(16),
        GL_VIEWPORT_BOUNDS_RANGE => range((-2.0 * dim_2d as f64).min(-32768.0), (2.0 * dim_2d as f64 - 1.0).max(32767.0)),
        GL_VIEWPORT_SUBPIXEL_BITS => int(8),
        GL_SUBPIXEL_BITS => int(8),
        GL_MAX_VERTEX_ATTRIBS | GL_MAX_VERTEX_ATTRIB_BINDINGS => int(ctx.vertex.limit as i64),
        GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET => int(2047),
        GL_MAX_VERTEX_ATTRIB_STRIDE => int(lim.max_vertex_buffer_array_stride.min(i32::MAX as u64) as i64),
        GL_MAX_ELEMENTS_VERTICES | GL_MAX_ELEMENTS_INDICES => int(1 << 24),
        GL_MAX_ELEMENT_INDEX => int(0xffff_ffff),
        GL_MAX_DUAL_SOURCE_DRAW_BUFFERS => int(i64::from(!es || ctx.adapter.features().has(Feature::DualSourceBlending))),
        GL_MAX_COLOR_TEXTURE_SAMPLES | GL_MAX_DEPTH_TEXTURE_SAMPLES | GL_MAX_INTEGER_SAMPLES | GL_MAX_IMAGE_SAMPLES => int(MAX_SAMPLE_COUNT),
        GL_MAX_SAMPLE_MASK_WORDS => int(1),
        // EXT_shader_framebuffer_fetch(_non_coherent): whether a fragment shader discard drops individual samples of a
        // multisampled framebuffer that the shader fetches (the per-sample discard of the emulated multisample passes).
        GL_FRAGMENT_SHADER_DISCARDS_SAMPLES_EXT => boolean(FRAGMENT_SHADER_DISCARDS_SAMPLES),
        GL_MAX_UNIFORM_BLOCK_SIZE => int(lim.max_uniform_buffer_binding_size.min(i32::MAX as u64) as i64),
        GL_MAX_VERTEX_UNIFORM_BLOCKS
        | GL_MAX_FRAGMENT_UNIFORM_BLOCKS
        | GL_MAX_COMPUTE_UNIFORM_BLOCKS
        | GL_MAX_GEOMETRY_UNIFORM_BLOCKS
        | GL_MAX_TESS_CONTROL_UNIFORM_BLOCKS
        | GL_MAX_TESS_EVALUATION_UNIFORM_BLOCKS => int(MAX_STAGE_UNIFORM_BLOCKS),
        GL_MAX_COMBINED_UNIFORM_BLOCKS => int(5 * MAX_STAGE_UNIFORM_BLOCKS),
        GL_MAX_VERTEX_UNIFORM_COMPONENTS
        | GL_MAX_FRAGMENT_UNIFORM_COMPONENTS
        | GL_MAX_COMPUTE_UNIFORM_COMPONENTS
        | GL_MAX_GEOMETRY_UNIFORM_COMPONENTS
        | GL_MAX_TESS_CONTROL_UNIFORM_COMPONENTS
        | GL_MAX_TESS_EVALUATION_UNIFORM_COMPONENTS => int(MAX_DEFAULT_UNIFORM_COMPONENTS),
        GL_MAX_COMBINED_VERTEX_UNIFORM_COMPONENTS
        | GL_MAX_COMBINED_FRAGMENT_UNIFORM_COMPONENTS
        | GL_MAX_COMBINED_COMPUTE_UNIFORM_COMPONENTS
        | GL_MAX_COMBINED_GEOMETRY_UNIFORM_COMPONENTS
        | GL_MAX_COMBINED_TESS_CONTROL_UNIFORM_COMPONENTS
        | GL_MAX_COMBINED_TESS_EVALUATION_UNIFORM_COMPONENTS => int(block_comps),
        GL_MAX_VERTEX_UNIFORM_VECTORS | GL_MAX_FRAGMENT_UNIFORM_VECTORS => int(MAX_DEFAULT_UNIFORM_COMPONENTS / 4),
        // The device maximum, rounded down to 16: a std140 block's size is rounded up to 16 bytes, so a block whose last
        // member ends at the limit must still fit (KHR enhanced_layouts ssb_member_invalid_offset_alignment places
        // members at `limit - 2 * size`; 2147483644 is not a multiple of 16 and those blocks failed to link).
        GL_MAX_SHADER_STORAGE_BLOCK_SIZE => int((lim.max_storage_buffer_binding_size.min(lim.max_buffer_size).min(i64::MAX as u64) as i64) & !15),
        // (A stage's blocks past its storage buffers are members of one binding: `Context::block_pool_plan`.)
        GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS
        | GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS
        | GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS
        | GL_MAX_TESS_EVALUATION_SHADER_STORAGE_BLOCKS
        | GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS
        | GL_MAX_TESS_CONTROL_SHADER_STORAGE_BLOCKS => int(MAX_SSBO_BLOCKS),
        GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS => int(5 * MAX_SSBO_BLOCKS),
        GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE => int(MAX_ATOMIC_COUNTER_BUFFER_SIZE),
        GL_MAX_VERTEX_ATOMIC_COUNTER_BUFFERS
        | GL_MAX_TESS_EVALUATION_ATOMIC_COUNTER_BUFFERS
        | GL_MAX_FRAGMENT_ATOMIC_COUNTER_BUFFERS
        | GL_MAX_COMPUTE_ATOMIC_COUNTER_BUFFERS
        | GL_MAX_GEOMETRY_ATOMIC_COUNTER_BUFFERS
        | GL_MAX_TESS_CONTROL_ATOMIC_COUNTER_BUFFERS
        | GL_MAX_COMBINED_ATOMIC_COUNTER_BUFFERS => int(atomic_buffers),
        GL_MAX_VERTEX_ATOMIC_COUNTERS
        | GL_MAX_TESS_EVALUATION_ATOMIC_COUNTERS
        | GL_MAX_FRAGMENT_ATOMIC_COUNTERS
        | GL_MAX_COMPUTE_ATOMIC_COUNTERS
        | GL_MAX_GEOMETRY_ATOMIC_COUNTERS
        | GL_MAX_TESS_CONTROL_ATOMIC_COUNTERS
        | GL_MAX_COMBINED_ATOMIC_COUNTERS => int(MAX_ATOMIC_COUNTERS),
        GL_MAX_VERTEX_IMAGE_UNIFORMS
        | GL_MAX_TESS_EVALUATION_IMAGE_UNIFORMS
        | GL_MAX_FRAGMENT_IMAGE_UNIFORMS
        | GL_MAX_COMPUTE_IMAGE_UNIFORMS
        | GL_MAX_GEOMETRY_IMAGE_UNIFORMS
        | GL_MAX_TESS_CONTROL_IMAGE_UNIFORMS => int(image_uniforms),
        GL_MAX_COMBINED_IMAGE_UNIFORMS => int(5 * image_uniforms),
        // (GL_MAX_COMBINED_IMAGE_UNITS_AND_FRAGMENT_OUTPUTS is the same enumerant.)
        // (Past what the device binds, blocks and images are members of pools.)
        GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES => int(6 * (MAX_SSBO_BLOCKS + MAX_IMAGE_UNITS) + MAX_DRAW_BUFFERS),
        GL_MAX_UNIFORM_LOCATIONS => int(MAX_UNIFORM_LOCATIONS),
        // Desktop GL: varyings beyond the inter-stage variables are packed / spilled (the linker accepts 128
        // components, as GL_MAX_FRAGMENT_INPUT_COMPONENTS).
        GL_MAX_VARYING_COMPONENTS => int(if es { inter * 4 } else { (inter * 4).max(128) }),
        // A patch's inputs are the vertex shader's outputs (GL_MAX_TESS_CONTROL_INPUT_COMPONENTS is 128): native ES
        // contexts report the 128 the linker spills to, as desktop ones; WebGL-style ones the device's variables.
        GL_MAX_VERTEX_OUTPUT_COMPONENTS => int(if es && !ctx.is_native_es() { inter * 4 } else { (inter * 4).max(128) }),
        GL_MAX_FRAGMENT_INPUT_COMPONENTS => int((inter * 4).max(128)),
        GL_MAX_VARYING_VECTORS => int(if es { inter } else { inter.max(32) }),
        // (A workgroup larger than the device's is several of the device's, and what it shares past the device's storage is in a buffer: `virtual_workgroup`.)
        GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS | MAX_COMPUTE_VARIABLE_GROUP_INVOCATIONS => int((lim.max_compute_invocations_per_workgroup as i64).max(1024)),
        GL_MAX_COMPUTE_WORK_GROUP_COUNT => triple([lim.max_compute_workgroups_per_dimension; 3]),
        GL_MAX_COMPUTE_WORK_GROUP_SIZE | MAX_COMPUTE_VARIABLE_GROUP_SIZE => {
            triple([lim.max_compute_workgroup_size_x.max(1024), lim.max_compute_workgroup_size_y.max(1024), lim.max_compute_workgroup_size_z.max(1024)])
        }
        GL_MAX_COMPUTE_SHARED_MEMORY_SIZE => int((lim.max_compute_workgroup_storage_size as i64).max(32768)),
        // GL_KHR_shader_subgroup: every stage (WebGPU has subgroups in compute and fragment shaders; vertex shaders using
        // them run as compute passes, tessellation and geometry shaders always do).
        GL_SUBGROUP_SIZE_KHR if ctx.subgroup_size() != 0 => int(ctx.subgroup_size() as i64),
        GL_SUBGROUP_SUPPORTED_STAGES_KHR if ctx.subgroup_size() != 0 => int((GL_VERTEX_SHADER_BIT
            | GL_TESS_CONTROL_SHADER_BIT
            | GL_TESS_EVALUATION_SHADER_BIT
            | GL_GEOMETRY_SHADER_BIT
            | GL_FRAGMENT_SHADER_BIT
            | GL_COMPUTE_SHADER_BIT) as i64),
        // (0x100: GL_SUBGROUP_FEATURE_PARTITIONED_BIT_NV.)
        GL_SUBGROUP_SUPPORTED_FEATURES_KHR if ctx.subgroup_size() != 0 => int(0x1ff),
        GL_SUBGROUP_QUAD_ALL_STAGES_KHR if ctx.subgroup_size() != 0 => boolean(true),
        GL_MAX_CLIP_DISTANCES => int(8),
        GL_MAX_SPARSE_TEXTURE_SIZE_ARB => int(dim_2d),
        GL_MAX_SPARSE_3D_TEXTURE_SIZE_ARB => int(SPARSE_MAX_3D_SIZE.min(lim.max_texture_dimension_3d as i64)),
        GL_MAX_SPARSE_ARRAY_TEXTURE_LAYERS_ARB => int(lim.max_texture_array_layers as i64),
        GL_SPARSE_TEXTURE_FULL_ARRAY_CUBE_MIPMAPS_ARB => boolean(true),
        GL_SPARSE_BUFFER_PAGE_SIZE_ARB => int(SPARSE_BUFFER_PAGE_SIZE),
        // Cull distances are emulated (primitive culling before rasterization); clip + cull share 8 slots.
        GL_MAX_CULL_DISTANCES | GL_MAX_COMBINED_CLIP_AND_CULL_DISTANCES => int(8),
        // glWaitSync only takes GL_TIMEOUT_IGNORED; desktop GL reports a positive maximum (piglit gl-3.2-get-integer-64v).
        GL_MAX_SERVER_WAIT_TIMEOUT => int(if es { 0 } else { 1_000_000_000 }),
        GL_MAX_LABEL_LENGTH => int(MAX_LABEL_LENGTH),
        GL_MAX_DEBUG_MESSAGE_LENGTH => int(MAX_DEBUG_MESSAGE_LENGTH),
        GL_MAX_DEBUG_GROUP_STACK_DEPTH => int(MAX_DEBUG_GROUP_STACK_DEPTH),
        GL_MAX_DEBUG_LOGGED_MESSAGES => int(MAX_DEBUG_LOGGED_MESSAGES),
        GL_MAX_PROGRAM_TEXEL_OFFSET | GL_MAX_PROGRAM_TEXTURE_GATHER_OFFSET => int(7),
        GL_MIN_PROGRAM_TEXEL_OFFSET | GL_MIN_PROGRAM_TEXTURE_GATHER_OFFSET => int(-8),
        GL_MAX_PROGRAM_TEXTURE_GATHER_COMPONENTS_ARB => int(4),
        GL_ALIASED_LINE_WIDTH_RANGE | GL_SMOOTH_LINE_WIDTH_RANGE => range(1.0, 256.0),
        GL_POINT_SIZE_RANGE => range(1.0, 2048.0),
        ALIASED_POINT_SIZE_RANGE if compat || es => range(1.0, 2048.0),
        GL_POINT_SIZE_GRANULARITY | GL_SMOOTH_LINE_WIDTH_GRANULARITY => float(0.125),
        GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS => int(4),
        GL_MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS => int(128),
        GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS => int(if es && !ctx.is_native_es() { 4 } else { 64 }),
        // EXT_disjoint_timer_query: timers never become disjoint.
        GL_GPU_DISJOINT_EXT if ctx.is_native_es() => int(0),
        GL_MAX_VERTEX_STREAMS => int(MAX_VERTEX_STREAMS),
        GL_MAX_GEOMETRY_OUTPUT_VERTICES => int(256),
        GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS => int(MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS),
        MAX_GEOMETRY_VARYING_COMPONENTS | MAX_VERTEX_VARYING_COMPONENTS => int(64),
        GL_MAX_GEOMETRY_SHADER_INVOCATIONS => int(32),
        GL_MAX_GEOMETRY_INPUT_COMPONENTS | GL_MAX_GEOMETRY_OUTPUT_COMPONENTS => int(128),
        GL_MAX_PATCH_VERTICES => int(32),
        GL_PRIMITIVE_RESTART_FOR_PATCHES_SUPPORTED => boolean(false),
        GL_MAX_TESS_GEN_LEVEL => int(64),
        GL_MAX_TESS_PATCH_COMPONENTS => int(120),
        GL_MAX_TESS_CONTROL_INPUT_COMPONENTS
        | GL_MAX_TESS_CONTROL_OUTPUT_COMPONENTS
        | GL_MAX_TESS_EVALUATION_INPUT_COMPONENTS
        | GL_MAX_TESS_EVALUATION_OUTPUT_COMPONENTS => int(128),
        GL_MAX_TESS_CONTROL_TOTAL_OUTPUT_COMPONENTS => int(4096),
        GL_MIN_FRAGMENT_INTERPOLATION_OFFSET => float(-0.5),
        GL_MAX_FRAGMENT_INTERPOLATION_OFFSET => float(0.5),
        GL_FRAGMENT_INTERPOLATION_OFFSET_BITS => int(4),
        GL_SHADER_COMPILER => boolean(true),
        GL_MAX_SUBROUTINES => int(256),
        GL_MAX_SUBROUTINE_UNIFORM_LOCATIONS => int(1024),
        GL_LAYER_PROVOKING_VERTEX | GL_VIEWPORT_INDEX_PROVOKING_VERTEX => Some(Ok(Values::new(&[Enum(GL_UNDEFINED_VERTEX)]))),
        MIN_MAP_BUFFER_ALIGNMENT => int(64),
        GL_CONTEXT_ROBUST_ACCESS => boolean(ctx.attribs.robust_access),
        // Contexts are never lost on a GPU reset by request (there is no robust context attribute).
        GL_RESET_NOTIFICATION_STRATEGY => Some(Ok(Values::new(&[Enum(if ctx.attribs.lose_context_on_reset { GL_LOSE_CONTEXT_ON_RESET } else { GL_NO_RESET_NOTIFICATION })]))),
        // Compatibility profile.
        GL_MAX_TEXTURE_COORDS | GL_MAX_TEXTURE_UNITS if compat => int(FF_MAX_TEXTURE_UNITS),
        GL_RGBA_MODE if compat => boolean(true),
        GL_INDEX_MODE if compat => boolean(false),
        GL_INDEX_BITS | GL_AUX_BUFFERS if compat => int(0),
        _ => None,
    }
}

/// `glGet*i_v` of the limits that are indexed (the compute work group sizes); `None`: not one.
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    if !matches!(pname, GL_MAX_COMPUTE_WORK_GROUP_COUNT | GL_MAX_COMPUTE_WORK_GROUP_SIZE | MAX_COMPUTE_VARIABLE_GROUP_SIZE) {
        return None;
    }
    let v = match get_state(ctx, pname)? {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    Some(v.as_slice().get(index as usize).map(|&x| Values::new(&[x])).ok_or_else(|| GlError::invalid_value("glGet*i_v: index out of range")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};

    fn ints(v: &Values) -> Vec<i32> {
        let mut o = vec![0; v.len()];
        v.write_i32(&mut o);
        o
    }

    #[test]
    fn limits_follow_the_device_and_the_engine_capacities() {
        let (mut c, _) = test_context();
        assert_eq!(ints(&c.get(GL_MAX_VERTEX_ATTRIBS).unwrap()), vec![32]);
        assert_eq!(ints(&c.get(GL_MAX_UNIFORM_LOCATIONS).unwrap()), vec![16384]);
        assert_eq!(ints(&c.get(GL_MAX_VERTEX_UNIFORM_BLOCKS).unwrap()), vec![14]);
        assert_eq!(ints(&c.get(GL_MAX_COMBINED_UNIFORM_BLOCKS).unwrap()), vec![70]);
        assert_eq!(ints(&c.get(GL_MAX_COMPUTE_WORK_GROUP_COUNT).unwrap()).len(), 3);
        assert_eq!(ints(&c.get_indexed(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 2).unwrap()).len(), 1);
        assert_eq!(c.get_indexed(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 3).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(ints(&c.get(GL_MAX_SERVER_WAIT_TIMEOUT).unwrap()), vec![1_000_000_000]);
        assert_eq!(ints(&c.get(GL_MAX_LABEL_LENGTH).unwrap()), vec![256]);
        assert_eq!(c.get(GL_POINT_SIZE_RANGE).unwrap().as_slice(), &[Value::Float(1.0), Value::Float(2048.0)]);
        // Core: no compatibility limits; compatibility: texture units and the aliased point size range.
        assert_eq!(c.get(GL_MAX_TEXTURE_COORDS).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get(ALIASED_POINT_SIZE_RANGE).unwrap_err().code, GL_INVALID_ENUM);
        let (mut compat, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        assert_eq!(ints(&compat.get(GL_MAX_TEXTURE_COORDS).unwrap()), vec![8]);
        assert_eq!(ints(&compat.get(ALIASED_POINT_SIZE_RANGE).unwrap()), vec![1, 2048]);
        let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
        assert_eq!(ints(&es.get(GL_MAX_SERVER_WAIT_TIMEOUT).unwrap()), vec![0]);
        assert_eq!(ints(&es.get(GL_MAX_VARYING_VECTORS).unwrap()), vec![es.adapter.limits().max_inter_stage_shader_variables as i32]);
    }

    #[test]
    fn max_shader_storage_block_size_is_a_multiple_of_16_within_the_device_limits() {
        let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        let size = ints(&c.get(GL_MAX_SHADER_STORAGE_BLOCK_SIZE).unwrap())[0] as i64;
        let lim = c.adapter.limits();
        assert_eq!(size % 16, 0);
        assert!(size as u64 <= lim.max_storage_buffer_binding_size.min(lim.max_buffer_size));
        assert!(size >= 1 << 27);
    }

    #[test]
    fn fragment_shader_discards_samples_is_a_boolean_in_gl_and_es() {
        // EXT_shader_framebuffer_fetch: queryable (not GL_INVALID_ENUM) and TRUE, which reads back as 1 from glGetIntegerv.
        let (mut c, _) = test_context();
        assert_eq!(ints(&c.get(GL_FRAGMENT_SHADER_DISCARDS_SAMPLES_EXT).unwrap()), vec![1]);
        let (mut es, _) = test_context_with(|a| {
            a.profile = Profile::Es;
            a.api_gles = true;
        });
        assert_eq!(ints(&es.get(GL_FRAGMENT_SHADER_DISCARDS_SAMPLES_EXT).unwrap()), vec![1]);
    }

    #[test]
    fn geometry_total_output_components_is_the_limit_the_linker_enforces() {
        // ARB_geometry_shader4 tests derive the largest vertex count from this query; the link check uses the same value.
        let (mut c, _) = test_context();
        assert_eq!(ints(&c.get(GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS).unwrap()), vec![MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS as i32]);
    }
}
