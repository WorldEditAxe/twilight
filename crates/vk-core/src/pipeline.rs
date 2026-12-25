//! Shader modules, pipeline layouts and pipelines.
//!
//! A pipeline decides the WebGPU bind group layouts: they hold the bindings the shaders use (from
//! `vk_shader::analyze`) at slots numbered in (set, binding, element) order, and the lowest group also holds the
//! push constant / state buffer. The shaders are generated against that [`BindingMap`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use gpu::{
    BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingType, BlendComponent, BlendFactor, BlendOperation,
    BlendState, BufferBindingType, BufferId, ColorTargetState, ComputePipelineDesc, ComputePipelineRef, CullMode, DepthStencilState,
    IndexFormat, ModuleRef, MultisampleState, PipelineLayoutId, PipelineLayoutRef, PrimitiveState, PrimitiveTopology,
    ProgrammableStage, RenderPipelineDesc, RenderPipelineRef, SampleType, SamplerBindingType, ShaderModuleDesc, ShaderModuleId,
    StencilFaceState, StencilOperation, StorageTextureAccess, TextureFormat, VertexAttribute, VertexBufferLayout,
    ViewDimension,
};
use gpu::shader_stage;
use vk_shader::{
    BindingEntry, BindingMap, ImageDim, ImageFacts, Resource, ResourceKind, SampleKind, ShaderInfo, Stage, StorageAccess,
    ENTRY_POINT, SAMPLER_STATE_BYTES, STATE_BYTES, VK_ABORT_BINDING, VK_ARENA_BINDING, VK_LOCKS_BINDING, VK_MS_BINDING, VK_STATE_BINDING,
};
use vk_types::*;

use crate::descriptor::{state_buffer_bytes, DescriptorSetLayout, DstEntry, EntryKind, GroupEntry, GroupSpec};
use crate::device::Device;
use crate::formats::{self, FormatInfo};
use crate::gfxstate::GraphicsState;
use crate::handle::np_handle;
use crate::resource::compare_function;
use crate::util::{find, cstr, diag, lock, slice};

// ---------------------------------------------------------------------------------------------------------------
// Shader modules and layouts
// ---------------------------------------------------------------------------------------------------------------

pub struct ShaderModule {
    pub words: Arc<Vec<u32>>,
}

np_handle!(ShaderModule, VkShaderModule);

pub struct PipelineLayout {
    pub id: u64,
    pub sets: Vec<Arc<DescriptorSetLayout>>,
    pub push_ranges: Vec<VkPushConstantRange>,
    /// The layout of a pipeline for a descriptor heap (`VK_EXT_descriptor_heap`): its one set is read from the heaps and the push data
    /// when a draw or a dispatch runs.
    pub heap: Option<Arc<crate::heap::HeapPlan>>,
}

np_handle!(PipelineLayout, VkPipelineLayout);

impl PipelineLayout {
    /// # Safety
    /// `ci` must be a valid create info whose set layouts are live handles.
    pub unsafe fn from_create_info(dev: &Device, ci: &VkPipelineLayoutCreateInfo) -> Arc<PipelineLayout> {
        // SAFETY: valid create info.
        let sets = unsafe { slice(ci.pSetLayouts, ci.setLayoutCount) }
            .iter()
            .map(|&h| {
                if h.is_null() {
                    Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: Vec::new() })
                } else {
                    // SAFETY: a live handle.
                    unsafe { DescriptorSetLayout::arc_from_vk(h) }
                }
            })
            .collect();
        // SAFETY: valid create info.
        let push_ranges = unsafe { slice(ci.pPushConstantRanges, ci.pushConstantRangeCount) }.to_vec();
        Arc::new(PipelineLayout { id: dev.next_id(), sets, push_ranges, heap: None })
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------------------------------------------

/// Dynamic state the pipeline leaves to the command buffer.
#[derive(Clone, Copy, Default, Debug)]
pub struct DynamicFlags {
    pub viewport: bool,
    pub scissor: bool,
    pub blend_constants: bool,
    pub stencil_reference: bool,
    pub stencil_compare_mask: bool,
    pub stencil_write_mask: bool,
    pub depth_bias: bool,
    // Extended dynamic state (Vulkan 1.3).
    pub cull_mode: bool,
    pub front_face: bool,
    pub primitive_topology: bool,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: bool,
    pub stencil_test_enable: bool,
    pub stencil_op: bool,
    pub rasterizer_discard_enable: bool,
    pub primitive_restart_enable: bool,
    pub depth_bias_enable: bool,
    pub vertex_stride: bool,
    pub patch_control_points: bool,
    pub tess_domain_origin: bool,
    pub vertex_input: bool,
    // Extended dynamic state 3 and the other states of the EXT dynamic state extensions.
    pub logic_op: bool,
    pub logic_op_enable: bool,
    pub depth_clamp_enable: bool,
    pub depth_clip_enable: bool,
    pub depth_clip_neg_one: bool,
    pub depth_clamp_range: bool,
    pub discard_rectangles: bool,
    pub discard_enable: bool,
    pub discard_mode: bool,
    pub viewport_swizzle: bool,
    pub viewport_w_scaling: bool,
    pub viewport_w_scaling_enable: bool,
    pub exclusive_scissor: bool,
    pub exclusive_scissor_enable: bool,
    pub fragment_shading_rate: bool,
    pub raster_stream: bool,
    pub polygon_mode: bool,
    pub rasterization_samples: bool,
    pub sample_mask: bool,
    pub sample_locations: bool,
    pub sample_locations_enable: bool,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub coverage_to_color: bool,
    pub coverage_location: bool,
    pub color_blend_enable: bool,
    pub color_blend_equation: bool,
    pub color_write_mask: bool,
    pub color_write_enable: bool,
    pub provoking_vertex: bool,
    pub line_width: bool,
    pub line_mode: bool,
    pub line_stipple_enable: bool,
    pub line_stipple: bool,
    pub depth_bounds: bool,
    pub depth_bounds_test_enable: bool,
    pub color_blend_advanced: bool,
    pub conservative_mode: bool,
    pub extra_overestimation: bool,
}

impl DynamicFlags {
    /// Marks the Vulkan dynamic state `state` as dynamic.
    pub fn set(&mut self, state: VkDynamicState) {
        match state {
            VK_DYNAMIC_STATE_VIEWPORT => self.viewport = true,
            VK_DYNAMIC_STATE_SCISSOR => self.scissor = true,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS => self.blend_constants = true,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE => self.stencil_reference = true,
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK => self.stencil_compare_mask = true,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK => self.stencil_write_mask = true,
            VK_DYNAMIC_STATE_DEPTH_BIAS => self.depth_bias = true,
            VK_DYNAMIC_STATE_CULL_MODE => self.cull_mode = true,
            VK_DYNAMIC_STATE_FRONT_FACE => self.front_face = true,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY => self.primitive_topology = true,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE => self.depth_test_enable = true,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE => self.depth_write_enable = true,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP => self.depth_compare_op = true,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE => self.stencil_test_enable = true,
            VK_DYNAMIC_STATE_STENCIL_OP => self.stencil_op = true,
            VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE => self.rasterizer_discard_enable = true,
            VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE => self.primitive_restart_enable = true,
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE => self.depth_bias_enable = true,
            VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE => self.vertex_stride = true,
            VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT => self.patch_control_points = true,
            VK_DYNAMIC_STATE_TESSELLATION_DOMAIN_ORIGIN_EXT => self.tess_domain_origin = true,
            VK_DYNAMIC_STATE_VERTEX_INPUT_EXT => self.vertex_input = true,
            VK_DYNAMIC_STATE_LOGIC_OP_EXT => self.logic_op = true,
            VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT => self.logic_op_enable = true,
            VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT => self.depth_clamp_enable = true,
            VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT => self.depth_clip_enable = true,
            VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT => self.depth_clip_neg_one = true,
            VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT => self.depth_clamp_range = true,
            VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT => self.discard_rectangles = true,
            VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT => self.discard_enable = true,
            VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT => self.discard_mode = true,
            VK_DYNAMIC_STATE_VIEWPORT_SWIZZLE_NV => self.viewport_swizzle = true,
            VK_DYNAMIC_STATE_VIEWPORT_W_SCALING_NV => self.viewport_w_scaling = true,
            VK_DYNAMIC_STATE_VIEWPORT_W_SCALING_ENABLE_NV => self.viewport_w_scaling_enable = true,
            VK_DYNAMIC_STATE_EXCLUSIVE_SCISSOR_NV => self.exclusive_scissor = true,
            VK_DYNAMIC_STATE_EXCLUSIVE_SCISSOR_ENABLE_NV => self.exclusive_scissor_enable = true,
            VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR => self.fragment_shading_rate = true,
            VK_DYNAMIC_STATE_RASTERIZATION_STREAM_EXT => self.raster_stream = true,
            VK_DYNAMIC_STATE_POLYGON_MODE_EXT => self.polygon_mode = true,
            VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT => self.rasterization_samples = true,
            VK_DYNAMIC_STATE_SAMPLE_MASK_EXT => self.sample_mask = true,
            VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT => self.sample_locations = true,
            VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT => self.sample_locations_enable = true,
            VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT => self.alpha_to_coverage = true,
            VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT => self.alpha_to_one = true,
            VK_DYNAMIC_STATE_COVERAGE_TO_COLOR_ENABLE_NV => self.coverage_to_color = true,
            VK_DYNAMIC_STATE_COVERAGE_TO_COLOR_LOCATION_NV => self.coverage_location = true,
            VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT => self.color_blend_enable = true,
            VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT => self.color_blend_equation = true,
            VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT => self.color_write_mask = true,
            VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT => self.color_write_enable = true,
            VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT => self.provoking_vertex = true,
            VK_DYNAMIC_STATE_LINE_WIDTH => self.line_width = true,
            VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT => self.line_mode = true,
            VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT => self.line_stipple_enable = true,
            VK_DYNAMIC_STATE_LINE_STIPPLE => self.line_stipple = true,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS => self.depth_bounds = true,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE => self.depth_bounds_test_enable = true,
            VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT => self.color_blend_advanced = true,
            VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT => self.conservative_mode = true,
            VK_DYNAMIC_STATE_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT => self.extra_overestimation = true,
            // The viewport and scissor counts are one; the rest has nothing to change.
            VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT => self.viewport = true,
            VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT => self.scissor = true,
            _ => {}
        }
    }

    /// Adds the states `o` leaves dynamic.
    pub fn merge(&mut self, o: &DynamicFlags) {
        self.viewport |= o.viewport;
        self.scissor |= o.scissor;
        self.blend_constants |= o.blend_constants;
        self.stencil_reference |= o.stencil_reference;
        self.stencil_compare_mask |= o.stencil_compare_mask;
        self.stencil_write_mask |= o.stencil_write_mask;
        self.depth_bias |= o.depth_bias;
        self.cull_mode |= o.cull_mode;
        self.front_face |= o.front_face;
        self.primitive_topology |= o.primitive_topology;
        self.depth_test_enable |= o.depth_test_enable;
        self.depth_write_enable |= o.depth_write_enable;
        self.depth_compare_op |= o.depth_compare_op;
        self.stencil_test_enable |= o.stencil_test_enable;
        self.stencil_op |= o.stencil_op;
        self.rasterizer_discard_enable |= o.rasterizer_discard_enable;
        self.primitive_restart_enable |= o.primitive_restart_enable;
        self.depth_bias_enable |= o.depth_bias_enable;
        self.vertex_stride |= o.vertex_stride;
        self.patch_control_points |= o.patch_control_points;
        self.tess_domain_origin |= o.tess_domain_origin;
        self.vertex_input |= o.vertex_input;
        self.logic_op |= o.logic_op;
        self.logic_op_enable |= o.logic_op_enable;
        self.depth_clamp_enable |= o.depth_clamp_enable;
        self.depth_clip_enable |= o.depth_clip_enable;
        self.depth_clip_neg_one |= o.depth_clip_neg_one;
        self.depth_clamp_range |= o.depth_clamp_range;
        self.discard_rectangles |= o.discard_rectangles;
        self.discard_enable |= o.discard_enable;
        self.discard_mode |= o.discard_mode;
        self.viewport_swizzle |= o.viewport_swizzle;
        self.viewport_w_scaling |= o.viewport_w_scaling;
        self.viewport_w_scaling_enable |= o.viewport_w_scaling_enable;
        self.exclusive_scissor |= o.exclusive_scissor;
        self.exclusive_scissor_enable |= o.exclusive_scissor_enable;
        self.fragment_shading_rate |= o.fragment_shading_rate;
        self.raster_stream |= o.raster_stream;
        self.polygon_mode |= o.polygon_mode;
        self.rasterization_samples |= o.rasterization_samples;
        self.sample_mask |= o.sample_mask;
        self.sample_locations |= o.sample_locations;
        self.sample_locations_enable |= o.sample_locations_enable;
        self.alpha_to_coverage |= o.alpha_to_coverage;
        self.alpha_to_one |= o.alpha_to_one;
        self.coverage_to_color |= o.coverage_to_color;
        self.coverage_location |= o.coverage_location;
        self.color_blend_enable |= o.color_blend_enable;
        self.color_blend_equation |= o.color_blend_equation;
        self.color_write_mask |= o.color_write_mask;
        self.color_write_enable |= o.color_write_enable;
        self.provoking_vertex |= o.provoking_vertex;
        self.line_width |= o.line_width;
        self.line_mode |= o.line_mode;
        self.line_stipple_enable |= o.line_stipple_enable;
        self.line_stipple |= o.line_stipple;
        self.depth_bounds |= o.depth_bounds;
        self.depth_bounds_test_enable |= o.depth_bounds_test_enable;
        self.color_blend_advanced |= o.color_blend_advanced;
        self.conservative_mode |= o.conservative_mode;
        self.extra_overestimation |= o.extra_overestimation;
    }

    /// Whether any part of the color targets (blend, write masks) is left to the command buffer.
    pub fn targets(&self) -> bool {
        self.color_blend_enable || self.color_blend_equation || self.color_write_mask || self.color_write_enable || self.logic_op_enable || self.color_blend_advanced
    }

    /// Every state a shader object pipeline leaves to the command buffer.
    pub fn all() -> DynamicFlags {
        DynamicFlags {
            viewport: true,
            scissor: true,
            blend_constants: true,
            stencil_reference: true,
            stencil_compare_mask: true,
            stencil_write_mask: true,
            depth_bias: true,
            cull_mode: true,
            front_face: true,
            primitive_topology: true,
            depth_test_enable: true,
            depth_write_enable: true,
            depth_compare_op: true,
            stencil_test_enable: true,
            stencil_op: true,
            rasterizer_discard_enable: true,
            primitive_restart_enable: true,
            depth_bias_enable: true,
            vertex_stride: false,
            patch_control_points: true,
            tess_domain_origin: true,
            vertex_input: true,
            logic_op: true,
            logic_op_enable: true,
            depth_clamp_enable: true,
            depth_clip_enable: true,
            depth_clip_neg_one: true,
            depth_clamp_range: true,
            discard_rectangles: true,
            discard_enable: true,
            discard_mode: true,
            viewport_swizzle: true,
            viewport_w_scaling: true,
            viewport_w_scaling_enable: true,
            exclusive_scissor: true,
            exclusive_scissor_enable: true,
            fragment_shading_rate: true,
            raster_stream: true,
            polygon_mode: true,
            rasterization_samples: true,
            sample_mask: true,
            sample_locations: true,
            sample_locations_enable: true,
            alpha_to_coverage: true,
            alpha_to_one: true,
            coverage_to_color: true,
            coverage_location: true,
            color_blend_enable: true,
            color_blend_equation: true,
            color_write_mask: true,
            color_write_enable: true,
            provoking_vertex: true,
            line_width: true,
            line_mode: true,
            line_stipple_enable: true,
            line_stipple: true,
            depth_bounds: true,
            depth_bounds_test_enable: true,
            color_blend_advanced: true,
            conservative_mode: true,
            extra_overestimation: true,
        }
    }
}

/// The values extended dynamic state gives a draw in place of the pipeline's own (`None`: the pipeline's).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct DynamicDraw {
    pub cull: Option<CullMode>,
    pub front_ccw: Option<bool>,
    pub topology: Option<PrimitiveTopology>,
    pub depth_test: Option<bool>,
    pub depth_write: Option<bool>,
    pub depth_compare: Option<gpu::CompareFunction>,
    pub stencil_test: Option<bool>,
    /// The front and back face's compare function and operations.
    pub stencil_ops: Option<[StencilFaceState; 2]>,
    /// The stride of each vertex buffer slot.
    pub strides: Option<[u32; 8]>,
    /// The color targets with their blend states and write masks.
    pub targets: Option<Arc<[Option<ColorTargetState>]>>,
    /// The vertex input of `vkCmdSetVertexInputEXT`.
    pub vertex: Option<VertexKey>,
    /// Depth is not clipped (WebGPU's `unclipped-depth`, which also clamps).
    pub unclipped: Option<bool>,
}

/// What distinguishes the WebGPU render pipelines made from one Vulkan graphics pipeline.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct VariantKey {
    pub strip_index: Option<IndexFormat>,
    pub bias: (i32, u32, u32),
    /// `bias` replaces the pipeline's own depth bias state even where that is static (a ranged depth image keeps the bias clamp in
    /// its range).
    pub bias_ranged: bool,
    /// Stencil read and write mask: WebGPU has one pair for both faces, so a draw with different masks per face is
    /// two draws, each with its own variant.
    pub stencil_masks: (u32, u32),
    /// The faces to cull when this variant draws one face of a draw whose faces differ in stencil values
    /// (0: the pipeline's own culling, 1: front faces, 2: back faces).
    pub cull: u8,
    /// The unfilterable-float bindings (see [`Pipeline::binding_variant`]).
    pub unfilt: u64,
    /// The pulled vertex module the variant draws with (0: the pipeline's own vertex stage).
    pub pulled: u64,
    /// The group of color targets the variant draws (see [`target_width`]): its targets and the fragment outputs of the group.
    pub group: u8,
    /// The attachments of the pass, when the pipeline is not for them (see [`PassFit`]).
    pub fit: Option<Arc<PassFit>>,
    /// The variant makes the depth and stencil updates of a draw whose fragment shader declares `EarlyFragmentTests` and nothing else: its
    /// fragment stage is empty and it writes no color (see [`Early`]).
    pub ds_only: bool,
    /// The fragment module maps the depth of the draw into the viewport's range itself (`vk_shader::BindingMap::depth_map`): the
    /// draw is clipped, not clamped, in a range the attachment cannot hold.
    pub depth_map: bool,
    /// The fragment module rounds the depth of each fragment to the steps of the attachment's unorm format (see [`Graphics::round_depth`]):
    /// the attachment holds depths that were rounded so.
    pub round_depth: bool,
    /// The draw renders into natively multisampled attachments (see [`crate::native_ms`]): `0x100` and the draw's sample mask of the
    /// 4 samples (0: the pipeline is single-sampled, the layered emulation's).
    pub native_ms: u32,
    /// The draw is counted exactly ([`crate::exact_count`]): the count attachment of a precise occlusion query, the fragment shader
    /// invocations of a statistics query.
    pub count: Option<CountKey>,
    /// The sampler state records (the first 64) whose lookups the hardware makes (see [`vk_shader::plain_variant`]): those of the
    /// draw's records that need no emulation, for a pipeline with such lookups (else 0).
    pub plain: u64,
    pub dynamic: DynamicDraw,
}

/// What a draw counts exactly (see [`crate::exact_count`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CountKey {
    /// The color target of the count attachment in the pass: the variant has it there (r16float, additive).
    pub samples_at: Option<u8>,
    /// ... and its fragment module writes 1 to it (else the target takes nothing).
    pub samples: bool,
    /// The fragment module adds 1 to the invocation counter as it begins.
    pub invocations: bool,
}

/// How the engine makes the early fragment tests of a fragment shader that has effects the tests decide (stores, atomic operations,
/// discards, a sample mask): WebGPU's tests come after the shader. The fragment module tests the fragment against the attachments as
/// the draw found them and discards what fails (see [`vk_shader::DstReads::early`]; the draw is made a primitive at a time so that the
/// copy the module reads is the one the primitive finds). With `EarlyFragmentTests` the updates come before the shader too, whether it
/// discards or not: a draw with an empty fragment stage makes them (`VariantKey::ds_only`), and the shader's draw has the tests off.
/// (With `EarlyAndLateFragmentTestsAMD` the updates are the late tests' unless the shader stops fragments of its own: the shader's draw
/// keeps them.)
pub struct Early {
    /// The depth and stencil are updated ahead of the shader (`EarlyFragmentTests`).
    pub update_first: bool,
    /// The fragment module of the draw that makes the updates.
    pub empty_fs: Option<ModuleRef>,
}

/// The attachments of the pass a draw is made in, where they are not the pipeline's (`VK_EXT_dynamic_rendering_unused_attachments`):
/// a pipeline need not state a format for an attachment the pass has, nor have the attachment a pass states a format for. WebGPU
/// wants the pipeline's targets and the pass's attachments to be the same, so the variant that draws is made for the pass: it writes
/// nothing of the attachments the pipeline leaves out and leaves out those the pass does not have.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PassFit {
    /// The format of the pass's color attachment at each target slot.
    pub colors: Vec<Option<TextureFormat>>,
    pub depth: Option<TextureFormat>,
    /// The target slots whose fragment outputs the draw leaves out: the pass's attachment is not the pipeline's target.
    pub dropped: Vec<u32>,
    /// The pass has no depth to write: the fragment module leaves out `frag_depth`.
    pub no_depth: bool,
    /// The aspects of the pass's depth/stencil attachment that the pass does not attach and the pipeline tests or writes (see
    /// [`Targets::unused_aspects`]): the draw does neither.
    pub unused_aspects: VkImageAspectFlags,
}

impl PassFit {
    /// The fit of `pass` to the targets of `base`, or `None` if they are the same.
    pub(crate) fn of(pass: &Targets, targets: &[Option<ColorTargetState>], depth_stencil: Option<&DepthStencilState>) -> Option<Arc<PassFit>> {
        let (colors, depth) = pass.by_slot();
        let at = |s: usize| targets.get(s).and_then(Option::as_ref).map(|t| t.format);
        let dropped: Vec<u32> = (0..colors.len().max(targets.len())).filter(|&s| colors.get(s).copied().flatten() != at(s)).map(|s| s as u32).collect();
        if dropped.is_empty() && depth == depth_stencil.map(|d| d.format) && pass.unused_aspects == 0 {
            return None;
        }
        let no_depth = !depth.is_some_and(TextureFormat::has_depth) || pass.unused_aspects & VK_IMAGE_ASPECT_DEPTH_BIT != 0;
        Some(Arc::new(PassFit { colors, depth, dropped, no_depth, unused_aspects: pass.unused_aspects }))
    }

    /// The depth and stencil state `ds` of a draw without the tests and writes of the aspects the pass does not attach.
    fn leave_out_unused(&self, ds: &mut DepthStencilState) {
        if self.unused_aspects & VK_IMAGE_ASPECT_DEPTH_BIT != 0 {
            ds.depth_write_enabled = false;
            ds.depth_compare = gpu::CompareFunction::Always;
        }
        if self.unused_aspects & VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
            (ds.stencil_front, ds.stencil_back, ds.stencil_write_mask) = (StencilFaceState::default(), StencilFaceState::default(), 0);
        }
    }

    /// The targets of a pipeline with the attachments of the pass.
    fn apply(&self, targets: &mut Vec<Option<ColorTargetState>>, depth_stencil: &mut Option<DepthStencilState>) {
        targets.resize(targets.len().max(self.colors.len()), None);
        for (slot, t) in targets.iter_mut().enumerate() {
            *t = match (t.take(), self.colors.get(slot).copied().flatten()) {
                (_, None) => None,
                (Some(t), Some(f)) if t.format == f => Some(t),
                (_, Some(f)) => Some(ColorTargetState { format: f, blend: None, write_mask: 0 }),
            };
        }
        while targets.last().is_some_and(Option::is_none) {
            targets.pop();
        }
        *depth_stencil = match (depth_stencil.take(), self.depth) {
            (_, None) => None,
            (Some(d), Some(f)) if d.format == f => Some(d),
            (_, Some(f)) => Some(DepthStencilState {
                format: f,
                depth_write_enabled: false,
                depth_compare: gpu::CompareFunction::Always,
                stencil_front: StencilFaceState::default(),
                stencil_back: StencilFaceState::default(),
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0,
                depth_bias: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            }),
        };
    }
}

/// What the fragment modules of a pipeline are made from, for the draws whose pass has other attachments than the pipeline
/// states (see [`PassFit`]): the module of such a draw leaves out the outputs that no attachment takes. And for the draws that map
/// their depth into the viewport's range in the fragment stage (see [`VariantKey::depth_map`]).
pub(crate) struct FragmentSource {
    stage: StageSetup,
    /// The binding map of the module, for every group of color targets.
    map: BindingMap,
    /// The color targets of a group (see [`target_width`]) and the number of groups the pipeline has modules for.
    width: usize,
    own_groups: usize,
    /// The `(group, binding)` of the invocation counter in the pipeline's layout (`vk_shader::VK_COUNT_BINDING`), when it has one.
    pub(crate) count_binding: Option<(u32, u32)>,
    /// The steps the depth is rounded to by the modules of the draws that round it ([`VariantKey::round_depth`]).
    round_max: Option<u32>,
    modules: Mutex<HashMap<(u8, Vec<u32>, bool, bool, bool, Option<CountKey>), ModuleRef>>,
}

impl FragmentSource {
    /// The module of the draw of `group` in a pass `fit` describes (`None`: the pipeline's), with the depth mapped when `depth_map`
    /// and rounded when `round`; `None`: the pipeline's own module is the right one.
    fn module(&self, dev: &Device, group: u8, fit: Option<&PassFit>, depth_map: bool, round: bool, count: Option<CountKey>) -> Option<ModuleRef> {
        let round = round && self.round_max.is_some();
        let dropped: Vec<u32> = fit.map_or_else(Vec::new, |f| f.dropped.iter().copied().filter(|l| self.stage.info.outputs.iter().any(|o| o.location == *l)).collect());
        // (The module exports a depth when the shader writes one, and when the driver does for it: the depth of an unclipped or
        // ranged draw, or the depth rounded for the format.)
        let exports_depth = self.stage.info.builtins_out.iter().any(|b| b == "gl_FragDepth") || self.map.soft_depth_varying.is_some() || round || depth_map;
        let no_depth = fit.is_some_and(|f| f.no_depth) && !self.map.drop_frag_depth && exports_depth;
        // (A pass with more groups of attachments than the pipeline has targets for has no module of the pipeline's for them.)
        // (A count the layout has no binding for is not made: the caller checked.)
        let count = count
            .map(|c| CountKey { samples_at: c.samples_at.filter(|_| c.samples), samples: c.samples && c.samples_at.is_some(), invocations: c.invocations && self.count_binding.is_some() })
            .filter(|c| *c != CountKey::default());
        if dropped.is_empty() && !no_depth && !depth_map && !round && count.is_none() && (group as usize) < self.own_groups {
            return None;
        }
        let key = (group, dropped.clone(), no_depth, depth_map, round, count);
        if let Some(m) = lock(&self.modules).get(&key) {
            return Some(m.clone());
        }
        let mut map = self.map.clone();
        map.output_slots = Some((group as u32 * self.width as u32, self.width as u32));
        map.dropped_outputs = dropped;
        map.drop_frag_depth |= no_depth;
        map.depth_map = depth_map;
        map.depth_round = self.round_max.filter(|_| round);
        map.count_output = count.and_then(|c| c.samples_at).map(u32::from);
        map.count_invocations = count.filter(|c| c.invocations).and(self.count_binding);
        let m = module_for(dev, &self.stage, &map, "vk fragment").ok()?;
        lock(&self.modules).insert(key, m.clone());
        Some(m)
    }
}

/// The stencil read mask, write mask and reference of one face.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct StencilValues {
    pub read: u32,
    pub write: u32,
    pub reference: u32,
}

/// How a vertex input maps onto WebGPU vertex buffer slots.
///
/// Only the bindings that carry an attribute the vertex shader reads get a slot. WebGPU wants an attribute inside
/// the stride, Vulkan only inside the buffer: an attribute that reaches past a static stride is fetched through a
/// second slot bound to the same buffer, offset by the part of the attribute offset that does not fit. WebGPU also
/// wants strides that are multiples of 4: vertex data with another static stride is repacked at draw time (see
/// `Exec::repacked_vertices`), the slot remembers the Vulkan stride.
#[derive(Debug, PartialEq)]
pub struct VertexLayout {
    pub buffers: Vec<VertexBufferLayout>,
    /// The Vulkan vertex binding behind each WebGPU vertex buffer slot.
    pub bindings: Vec<u32>,
    /// The bytes each of those slots is bound past the Vulkan binding's offset.
    pub shifts: Vec<u64>,
    /// The Vulkan stride of each slot whose data is repacked to a stride that is a multiple of 4 (else 0).
    pub repack: Vec<u32>,
    /// The slots whose attributes are in a vertex format WebGPU cannot fetch: a compute pass decodes them from the
    /// Vulkan binding into the slot's own buffer (see `transfer::convert_vertices`).
    pub convert: Vec<Option<VertexConversion>>,
    /// The bytes past a vertex's start that the slot's attributes read (0 for a slot of decoded attributes).
    pub reach: Vec<u64>,
    /// Identifies the layout in variant keys.
    pub hash: u64,
}

/// The emulated attributes of a vertex slot, which holds their decoded data one after the other.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct VertexConversion {
    /// The static stride of the Vulkan binding (a dynamic stride is the command buffer's).
    pub stride: u32,
    pub attrs: Vec<ConvAttr>,
}

/// One emulated vertex attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvAttr {
    /// Byte offset in the Vulkan vertex.
    pub src_offset: u32,
    /// Byte offset in the decoded vertex.
    pub dst_offset: u32,
    pub emu: formats::VertexEmu,
}

/// The vertex binding the slot of the default input values has (no Vulkan binding has this number).
pub const DEFAULT_VERTEX_BINDING: u32 = u32::MAX;

/// The default values of the vertex shader inputs no attribute describes (`VkPhysicalDeviceMaintenance9PropertiesKHR::
/// defaultVertexAttributeValue` is `ZERO_ZERO_ZERO_ONE`): the bytes of the buffer behind the slot of
/// [`DEFAULT_VERTEX_BINDING`]. Floating-point inputs read the first 16 bytes, integer ones the other 16.
pub fn default_vertex_values() -> [u8; 32] {
    let mut b = [0u8; 32];
    b[12..16].copy_from_slice(&1.0f32.to_le_bytes());
    b[28..32].copy_from_slice(&1u32.to_le_bytes());
    b
}

impl VertexLayout {
    /// `inputs`: the locations the vertex shader reads. `dynamic_stride`: the strides come from the command buffer.
    pub fn new(
        inputs: &[u32],
        bindings: &[VkVertexInputBindingDescription],
        attributes: &[VkVertexInputAttributeDescription],
        dynamic_stride: bool,
    ) -> Result<VertexLayout, VkResult> {
        VertexLayout::with_defaults(inputs, &[], bindings, attributes, dynamic_stride)
    }

    /// Like [`VertexLayout::new`], with the locations of `kinds` that no attribute describes reading the default value
    /// (0, 0, 0, 1) from a slot of their own (`kinds`: each location the vertex shader reads and its scalar type).
    pub fn with_defaults(
        inputs: &[u32],
        kinds: &[(u32, vk_shader::SampleKind)],
        bindings: &[VkVertexInputBindingDescription],
        attributes: &[VkVertexInputAttributeDescription],
        dynamic_stride: bool,
    ) -> Result<VertexLayout, VkResult> {
        let mut buffers: Vec<VertexBufferLayout> = Vec::new();
        let mut slot_bindings: Vec<u32> = Vec::new();
        let mut shifts: Vec<u64> = Vec::new();
        let mut convert: Vec<Option<VertexConversion>> = Vec::new();
        let mut reach: Vec<u64> = Vec::new();
        for a in attributes {
            if !inputs.contains(&a.location) {
                continue;
            }
            // (A 64-bit attribute is fetched by the vertex shader: its pipeline pulls the vertices.)
            if formats::vertex_64bit_components(a.format).is_some() {
                continue;
            }
            if let Some(emu) = formats::vertex_emulation(a.format) {
                // Decoded attributes of a binding share one slot, bound to the decoded copy of the binding.
                let b = bindings.iter().find(|b| b.binding == a.binding).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
                let slot = match (0..slot_bindings.len()).find(|&s| slot_bindings[s] == a.binding && convert[s].is_some()) {
                    Some(s) => s,
                    None => {
                        slot_bindings.push(a.binding);
                        shifts.push(0);
                        convert.push(Some(VertexConversion { stride: b.stride, attrs: Vec::new() }));
                        reach.push(0);
                        buffers.push(VertexBufferLayout { array_stride: 0, step_instance: b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE, attributes: Vec::new() });
                        slot_bindings.len() - 1
                    }
                };
                let dst_offset = buffers[slot].array_stride as u32;
                if let Some(c) = convert[slot].as_mut() {
                    c.attrs.push(ConvAttr { src_offset: a.offset, dst_offset, emu });
                }
                buffers[slot].attributes.push(VertexAttribute { format: emu.native(), offset: dst_offset as u64, shader_location: a.location });
                buffers[slot].array_stride += emu.out_bytes() as u64;
                continue;
            }
            let Some(format) = formats::vertex_format(a.format) else {
                diag(&format!("vertex format {} is not supported", a.format));
                return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
            };
            let b = bindings.iter().find(|b| b.binding == a.binding).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            let bytes = formats::vertex_format_bytes(a.format) as u64;
            let (offset, shift) = if !dynamic_stride && b.stride > 0 && a.offset as u64 + bytes > b.stride as u64 {
                ((a.offset % 4) as u64, (a.offset - a.offset % 4) as u64)
            } else {
                (a.offset as u64, 0)
            };
            let slot = match (0..slot_bindings.len()).find(|&s| slot_bindings[s] == a.binding && shifts[s] == shift && convert[s].is_none()) {
                Some(s) => s,
                None => {
                    slot_bindings.push(a.binding);
                    shifts.push(shift);
                    convert.push(None);
                    reach.push(0);
                    buffers.push(VertexBufferLayout { array_stride: b.stride as u64, step_instance: b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE, attributes: Vec::new() });
                    slot_bindings.len() - 1
                }
            };
            reach[slot] = reach[slot].max(offset + bytes);
            buffers[slot].attributes.push(VertexAttribute { format, offset, shader_location: a.location });
            // The stride of a dynamic-stride pipeline is given at bind time (`variant` applies it); a pipeline
            // description still needs one WebGPU accepts for the attributes.
            let stride = &mut buffers[slot].array_stride;
            if dynamic_stride || offset + bytes > *stride {
                *stride = (*stride).max((offset + bytes).next_multiple_of(4));
            }
        }
        // Every vertex of a binding with stride 0 reads the same data, decoded once.
        for ((b, c), &binding) in buffers.iter_mut().zip(&convert).zip(&slot_bindings) {
            let zero = match c {
                Some(c) => c.stride == 0,
                None => bindings.iter().any(|d| d.binding == binding && d.stride == 0),
            };
            if zero && !dynamic_stride {
                b.array_stride = 0;
            }
        }
        let mut repack: Vec<u32> = buffers
            .iter_mut()
            .map(|b| {
                if !dynamic_stride && b.array_stride % 4 != 0 {
                    let stride = b.array_stride as u32;
                    b.array_stride = b.array_stride.next_multiple_of(4);
                    stride
                } else {
                    0
                }
            })
            .collect();
        // The inputs no attribute describes: one slot, every vertex reading the same default values.
        // (A location several variables share, by component, has one slot.)
        let mut seen: Vec<u32> = Vec::new();
        let undescribed: Vec<VertexAttribute> = kinds
            .iter()
            .filter(|(l, _)| inputs.contains(l) && !attributes.iter().any(|a| a.location == *l))
            .filter(|(l, _)| {
                let first = !seen.contains(l);
                seen.push(*l);
                first
            })
            .filter_map(|&(shader_location, kind)| match kind {
                vk_shader::SampleKind::Float => Some(VertexAttribute { format: gpu::VertexFormat::Float32x4, offset: 0, shader_location }),
                vk_shader::SampleKind::Sint => Some(VertexAttribute { format: gpu::VertexFormat::Sint32x4, offset: 16, shader_location }),
                vk_shader::SampleKind::Uint => Some(VertexAttribute { format: gpu::VertexFormat::Uint32x4, offset: 16, shader_location }),
                vk_shader::SampleKind::Depth => None,
            })
            .collect();
        if !undescribed.is_empty() {
            buffers.push(VertexBufferLayout { array_stride: 0, step_instance: false, attributes: undescribed });
            slot_bindings.push(DEFAULT_VERTEX_BINDING);
            shifts.push(0);
            convert.push(None);
            reach.push(0);
            repack.push(0);
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        buffers.hash(&mut h);
        (&slot_bindings, &shifts, &repack).hash(&mut h);
        convert.hash(&mut h);
        Ok(VertexLayout { buffers, bindings: slot_bindings, shifts, repack, convert, reach, hash: h.finish() })
    }

    /// Whether [`VertexLayout::new`] makes more than `max` WebGPU vertex buffer slots (`Err`: it makes no layout), without
    /// making it: the slot of an attribute is the one `with_defaults` puts it in (a decoded attribute shares the decoded slot of
    /// its binding, a native one the slot of its binding and shift), and a draw asks this for every pull plan it makes.
    pub fn exceeds_slots(
        inputs: &[u32],
        bindings: &[VkVertexInputBindingDescription],
        attributes: &[VkVertexInputAttributeDescription],
        dynamic_stride: bool,
        max: usize,
    ) -> Result<bool, VkResult> {
        // (The binding, the bytes the slot is bound past the binding's offset, whether the slot holds decoded attributes.)
        const ROOM: usize = 32;
        if max >= ROOM {
            return Ok(VertexLayout::new(inputs, bindings, attributes, dynamic_stride)?.len() > max);
        }
        let mut slots = [(0u32, 0u64, false); ROOM];
        let mut n = 0;
        for a in attributes {
            if !inputs.contains(&a.location) || formats::vertex_64bit_components(a.format).is_some() {
                continue;
            }
            let b = bindings.iter().find(|b| b.binding == a.binding).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            let key = if formats::vertex_emulation(a.format).is_some() {
                (a.binding, 0, true)
            } else {
                if formats::vertex_format(a.format).is_none() {
                    return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
                }
                let bytes = formats::vertex_format_bytes(a.format) as u64;
                let shift = if !dynamic_stride && b.stride > 0 && a.offset as u64 + bytes > b.stride as u64 { (a.offset - a.offset % 4) as u64 } else { 0 };
                (a.binding, shift, false)
            };
            if !slots[..n].contains(&key) {
                if n == max {
                    return Ok(true);
                }
                slots[n] = key;
                n += 1;
            }
        }
        Ok(false)
    }

    /// The number of WebGPU vertex buffer slots.
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }
}

/// A vertex layout in a variant key: layouts with the same hash are the same.
#[derive(Clone, Debug)]
pub struct VertexKey(pub Arc<VertexLayout>);

impl PartialEq for VertexKey {
    fn eq(&self, o: &VertexKey) -> bool {
        Arc::ptr_eq(&self.0, &o.0) || self.0.hash == o.0.hash
    }
}
impl Eq for VertexKey {}
impl std::hash::Hash for VertexKey {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.0.hash.hash(h);
    }
}

/// A color target as a pipeline creation states it.
#[derive(Clone, Copy, Debug)]
pub struct StaticTarget {
    pub format: TextureFormat,
    pub enable: bool,
    pub equation: VkColorBlendEquationEXT,
    pub write_mask: u32,
    /// `VK_EXT_color_write_enable` allows writes (a static state; true when the state is dynamic).
    pub write_enable: bool,
    /// The fragment shader writes this target (else nothing is written to it).
    pub has_output: bool,
    /// The target's blending is made by the fragment module: the shader has a second source and the adapter no `dual-source-blending`.
    pub dual_in_shader: bool,
    /// The Vulkan format has no alpha but its WebGPU container does (an emulated format): the destination alpha of a
    /// blend is 1, whatever the container holds.
    pub no_alpha: bool,
    /// The Vulkan format keeps alpha alone, in a red texture (see [`StaticTarget::seen`]).
    pub alpha_only: bool,
    /// How the destination of the target reads for logical and advanced blend operations (see [`vk_shader::dst`]): none for a
    /// format those operations leave alone.
    pub dst: Option<vk_shader::DstClass>,
}

/// Whether the blend `equation` reads the fragment's second source (a SRC1 factor of an operation that takes its factors). An
/// equation that does not is the target's own blend, also for a shader with a second source on an adapter without
/// `dual-source-blending`: the hardware blends the first source as it blends any other target.
pub fn reads_second_source(equation: &VkColorBlendEquationEXT) -> bool {
    let src1 = |f: VkBlendFactor| matches!(f, VK_BLEND_FACTOR_SRC1_COLOR | VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR | VK_BLEND_FACTOR_SRC1_ALPHA | VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA);
    let factors = |op: VkBlendOp| !matches!(op, VK_BLEND_OP_MIN | VK_BLEND_OP_MAX);
    (factors(equation.colorBlendOp) && (src1(equation.srcColorBlendFactor) || src1(equation.dstColorBlendFactor)))
        || (factors(equation.alphaBlendOp) && (src1(equation.srcAlphaBlendFactor) || src1(equation.dstAlphaBlendFactor)))
}

/// Whether `op` is one of the blend operations of `VK_EXT_blend_operation_advanced`.
pub fn is_advanced_op(op: VkBlendOp) -> bool {
    (VK_BLEND_OP_ZERO_EXT..=VK_BLEND_OP_BLUE_EXT).contains(&op)
}

impl StaticTarget {
    /// The equation and the write mask the WebGPU target is given for the Vulkan ones. A target that keeps alpha alone is a red
    /// texture (the fragment's alpha is moved to red): its blend is the alpha equation made the color one, the factors that read
    /// the destination's alpha read its red, SRC_ALPHA_SATURATE is 1 there, the factors of the constant's color read its alpha
    /// (the constant is the alpha in every channel) and so do those of the second source's color; the write bit of alpha is red's.
    fn seen(&self, equation: &VkColorBlendEquationEXT, mask: u32) -> (VkColorBlendEquationEXT, u32) {
        if !self.alpha_only {
            return (*equation, mask);
        }
        let factor = |f: VkBlendFactor| match f {
            VK_BLEND_FACTOR_DST_ALPHA => VK_BLEND_FACTOR_DST_COLOR,
            VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA => VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
            VK_BLEND_FACTOR_SRC_ALPHA_SATURATE => VK_BLEND_FACTOR_ONE,
            VK_BLEND_FACTOR_CONSTANT_COLOR => VK_BLEND_FACTOR_CONSTANT_ALPHA,
            VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR => VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
            VK_BLEND_FACTOR_SRC1_COLOR => VK_BLEND_FACTOR_SRC1_ALPHA,
            VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR => VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA,
            f => f,
        };
        let (src, dst, op) = (factor(equation.srcAlphaBlendFactor), factor(equation.dstAlphaBlendFactor), equation.alphaBlendOp);
        let seen = VkColorBlendEquationEXT {
            srcColorBlendFactor: src,
            dstColorBlendFactor: dst,
            colorBlendOp: op,
            srcAlphaBlendFactor: src,
            dstAlphaBlendFactor: dst,
            alphaBlendOp: op,
        };
        (seen, mask >> 3 & 1)
    }

    /// The WebGPU target for a blend `enable`d with `equation` and the color components `mask`. (An advanced blend operation is
    /// the fragment shader's: the target does not blend.)
    pub fn state(&self, enable: bool, equation: &VkColorBlendEquationEXT, mask: u32) -> ColorTargetState {
        // (The fragment module blends when the equation the application states reads the second source: see `Exec`'s destination words.)
        let in_shader = self.dual_in_shader && reads_second_source(equation);
        let (equation, mask) = self.seen(equation, mask);
        let equation = &equation;
        let blend = (enable && !is_advanced_op(equation.colorBlendOp) && !in_shader).then(|| {
            let mut color = blend_component(equation.colorBlendOp, equation.srcColorBlendFactor, equation.dstColorBlendFactor);
            if self.no_alpha {
                // Destination alpha 1: DST_ALPHA is 1, ONE_MINUS_DST_ALPHA and SRC_ALPHA_SATURATE (min(As, 1 - Ad)) are 0.
                let fix = |f: BlendFactor| match f {
                    BlendFactor::DstAlpha => BlendFactor::One,
                    BlendFactor::OneMinusDstAlpha | BlendFactor::SrcAlphaSaturated => BlendFactor::Zero,
                    f => f,
                };
                color.src_factor = fix(color.src_factor);
                color.dst_factor = fix(color.dst_factor);
            }
            BlendState { color, alpha: blend_component(equation.alphaBlendOp, equation.srcAlphaBlendFactor, equation.dstAlphaBlendFactor) }
        });
        ColorTargetState { format: self.format, blend, write_mask: if self.has_output { mask } else { 0 } }
    }
}

/// What a color blend factor reads of the blend constant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConstUse {
    None,
    /// CONSTANT_COLOR: the constant's red, green and blue.
    Color,
    /// CONSTANT_ALPHA: the constant's alpha in all three color channels.
    Alpha,
}

fn const_use(f: VkBlendFactor) -> ConstUse {
    match f {
        VK_BLEND_FACTOR_CONSTANT_COLOR | VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR => ConstUse::Color,
        VK_BLEND_FACTOR_CONSTANT_ALPHA | VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA => ConstUse::Alpha,
        _ => ConstUse::None,
    }
}

/// How the color channels of a target read the blend constant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConstRole {
    /// The target does not read it as a color.
    None,
    Color,
    Alpha,
    /// The source and destination factors read it differently.
    Both { src: ConstUse, dst: ConstUse },
}

/// The blend state of one color target of a draw.
#[derive(Clone, Copy, Debug)]
pub struct TargetBlend {
    pub target: StaticTarget,
    pub enable: bool,
    pub equation: VkColorBlendEquationEXT,
    pub mask: u32,
}

impl TargetBlend {
    pub fn state(&self) -> ColorTargetState {
        self.target.state(self.enable, &self.equation, self.mask)
    }

    pub fn role(&self) -> ConstRole {
        let (e, mask) = self.target.seen(&self.equation, self.mask);
        if !self.enable || !self.target.has_output || mask & 7 == 0 || matches!(e.colorBlendOp, VK_BLEND_OP_MIN | VK_BLEND_OP_MAX) {
            return ConstRole::None;
        }
        match (const_use(e.srcColorBlendFactor), const_use(e.dstColorBlendFactor)) {
            (ConstUse::None, ConstUse::None) => ConstRole::None,
            (ConstUse::Alpha, ConstUse::Alpha | ConstUse::None) | (ConstUse::None, ConstUse::Alpha) => ConstRole::Alpha,
            (ConstUse::Color, ConstUse::Color | ConstUse::None) | (ConstUse::None, ConstUse::Color) => ConstRole::Color,
            (src, dst) => ConstRole::Both { src, dst },
        }
    }

    /// The destination term of the color blend alone: `dst * F_dst` (the alpha channel is left alone).
    fn dst_state(&self) -> ColorTargetState {
        let e = VkColorBlendEquationEXT { colorBlendOp: VK_BLEND_OP_ADD, srcColorBlendFactor: VK_BLEND_FACTOR_ZERO, ..self.equation };
        self.target.state(true, &e, self.mask & 7)
    }

    /// The source term added to what [`TargetBlend::dst_state`] left: `src * F_src (+ - ) dst`.
    fn src_state(&self) -> ColorTargetState {
        let e = VkColorBlendEquationEXT { dstColorBlendFactor: VK_BLEND_FACTOR_ONE, ..self.equation };
        self.target.state(true, &e, self.mask)
    }
}

/// One of the draws a draw is made of for the blend constant.
#[derive(Clone, Debug)]
pub struct ConstPass {
    /// WebGPU's blend constant is the constant's alpha in all four channels (else the constant as it is).
    pub alpha_constant: bool,
    /// The targets this draw writes, with the blend each uses (`None`: the draw's own).
    pub targets: Option<Arc<[Option<ColorTargetState>]>>,
}

/// The draws that make up a draw with the blend states `blends`.
///
/// WebGPU has one blend constant, with which CONSTANT_COLOR reads red, green and blue and CONSTANT_ALPHA reads the
/// constant's alpha in every channel: that is one constant for the factors that read the color and another for the
/// factors that read the alpha. Targets that read one kind are drawn with it; a draw whose targets read both is drawn
/// once per kind, each draw writing the targets of its kind. A target that reads both kinds itself
/// (`C_s * C_color + C_d * C_alpha`) is blended in two steps: first `C_d * F_dst` with the destination factor's
/// constant, then `C_s * F_src` added to the result with the source factor's constant. The source factor is a constant
/// then and does not read the destination, so splitting leaves the result as it was.
pub fn split_constants(blends: &[Option<TargetBlend>]) -> Vec<ConstPass> {
    #[derive(Clone, Copy, PartialEq)]
    enum Step {
        Off,
        Full,
        Dst,
        Src,
    }
    let roles: Vec<ConstRole> = blends.iter().map(|b| b.map_or(ConstRole::None, |b| b.role())).collect();
    let (color, alpha) = (roles.contains(&ConstRole::Color), roles.contains(&ConstRole::Alpha));
    let both = roles.iter().any(|r| matches!(r, ConstRole::Both { .. }));
    if !both && !(color && alpha) {
        return vec![ConstPass { alpha_constant: alpha, targets: None }];
    }
    // The draws, in order: the color constant, the alpha constant, the color constant again.
    let mut steps = vec![vec![Step::Off; roles.len()]; 3];
    for (i, role) in roles.iter().enumerate() {
        match *role {
            ConstRole::None | ConstRole::Color => steps[0][i] = Step::Full,
            ConstRole::Alpha => steps[1][i] = Step::Full,
            ConstRole::Both { dst: ConstUse::Color, .. } => {
                steps[0][i] = Step::Dst;
                steps[1][i] = Step::Src;
            }
            ConstRole::Both { .. } => {
                steps[1][i] = Step::Dst;
                steps[2][i] = Step::Src;
            }
        }
    }
    let mut out = Vec::new();
    for (n, step) in steps.iter().enumerate() {
        if step.iter().all(|s| *s == Step::Off) {
            continue;
        }
        let targets: Vec<Option<ColorTargetState>> = blends
            .iter()
            .zip(step)
            .map(|(b, s)| {
                b.map(|b| match s {
                    Step::Off => ColorTargetState { format: b.target.format, blend: None, write_mask: 0 },
                    Step::Full => b.state(),
                    Step::Dst => b.dst_state(),
                    Step::Src => b.src_state(),
                })
            })
            .collect();
        out.push(ConstPass { alpha_constant: n == 1, targets: Some(targets.into()) });
    }
    out
}

pub struct Graphics {
    pub vs: ModuleRef,
    pub fs: Option<ModuleRef>,
    /// The fragment modules of the groups of color targets after the first (the module of group `n` is at `n - 1`); empty
    /// for a pipeline of at most [`target_width`] targets.
    pub group_fs: Vec<ModuleRef>,
    /// What the fragment modules are made from, for a pipeline used in passes of other attachments (`dynamicRenderingUnusedAttachments`).
    pub(crate) fs_source: Option<FragmentSource>,
    /// The color targets of one WebGPU pass (see [`target_width`]).
    pub target_width: usize,
    pub layout: PipelineLayoutRef,
    pub base: RenderPipelineDesc,
    pub dynamic: DynamicFlags,
    pub static_viewports: Vec<VkViewport>,
    pub static_scissors: Vec<VkRect2D>,
    pub static_blend_constants: [f32; 4],
    /// A draw may need its blend constant split (a target reads CONSTANT_ALPHA as a color, or the blend is dynamic).
    pub uses_const_alpha: bool,
    /// The vertex shader stores to buffers or images: it runs as a compute pass ahead of each draw.
    pub vs_capture: bool,
    /// The evaluation shader stores to buffers or images: it runs as a compute pass ahead of each draw too.
    pub tes_stores: bool,
    /// The last pre-rasterization stage writes `gl_CullDistance`.
    pub writes_cull: bool,
    /// The fragment shader exports the stencil reference (`gl_FragStencilRefARB`).
    pub exports_stencil: bool,
    /// The fragment shader exports a depth that counts (`gl_FragDepth`, without early fragment tests, which ignore it).
    pub exports_depth: bool,
    /// The draws may round the depth of their fragments to the steps of the depth attachment's unorm format (`VariantKey::round_depth`),
    /// which a texture of other bits (a 24-bit depth is a float on most adapters) does not do. That makes the depth compare equal with
    /// the clears and copies the image holds, which are rounded so; it costs the early depth test (the module writes `frag_depth`), so
    /// only a draw into an image that holds such depths rounds (see `Image::holds_rounded_depth`), and the others leave the depth to the
    /// rasterizer.
    pub round_depth: bool,
    /// The fragment module of the draws that round the depth, for a pipeline without a fragment shader of its own.
    pub(crate) round_fs: Option<ModuleRef>,
    /// The last pre-rasterization stage writes `gl_Layer` / `gl_ViewportIndex`: the draw is repeated for every layer and viewport.
    pub routes_layer: bool,
    pub routes_viewport: bool,
    /// The fragment shader reads `gl_PrimitiveID`: the last pre-rasterization stage passes it on.
    pub reads_primitive_id: bool,
    /// The fragment shader has effects on memory (stores, atomic operations) that a draw of a multisampled image makes once for
    /// each fragment, with the records of the device and the tag of the primitive a pulled vertex stage passes on (see
    /// [`crate::ms_gpu`]).
    pub ms_once: bool,
    /// The fragment shader reads `gl_SampleMaskIn` and the stage before it passes the offsets to the vertices of a triangle: a
    /// multisampled draw works out the samples the triangle covers in the fragment's pixel from them.
    pub sample_mask_offsets: bool,
    /// ... and declares `PostDepthCoverage`: the mask holds the samples that pass the depth and stencil tests, which the fragment module
    /// tests against the depth and the stencil of every sample (copies the draw takes before each primitive, as it is made one primitive
    /// at a time: see [`vk_shader::DstReads::post_depth`]).
    pub post_depth: bool,
    /// The fragment shader reads attachments as tile images and sees the writes of the primitives before it in the draw
    /// (`VK_EXT_shader_tile_image`, coherent reads), or reads as input attachments the ones it writes in the order of the
    /// primitives (`VK_EXT_rasterization_order_attachment_access`): the draw is made one primitive at a time.
    pub serial_prims: bool,
    /// The fragment shader declares early fragment tests and has effects they decide: the tests are made by its module (see [`Early`]).
    pub early: Option<Early>,
    /// The last pre-rasterization stage writes a `gl_PointSize` other than 1 (its points are squares of that size), and the
    /// fragment shader reads `gl_PointCoord` (the corners of those squares).
    pub writes_point_size: bool,
    pub reads_point_coord: bool,
    /// The width of lines the pipeline states (a dynamic state replaces it).
    pub static_line_width: f32,
    /// The pipeline's line rasterization mode, whether it stipples lines, and the factor and pattern of the stipple (dynamic
    /// states replace them).
    pub static_line_mode: VkLineRasterizationMode,
    pub static_stipple_enable: bool,
    pub static_stipple: (u32, u16),
    /// The fragment shader reads the line coordinates the last pre-rasterization stage writes (lines can be stippled).
    pub line_coord: bool,
    /// The pipeline has a geometry shader.
    pub geom: Option<crate::geometry::Geometry>,
    /// The pipeline has a mesh shader (and perhaps a task shader).
    pub mesh: Option<crate::mesh::Mesh>,
    /// The stencil values of the front and back face given at pipeline creation.
    pub static_stencil: [StencilValues; 2],
    pub stencil_test: bool,
    pub static_bias: (f32, f32, f32),
    /// The constant bias the vertex stage adds (see [`crate::formats::bias_plan`]).
    pub static_bias_shader: crate::formats::ShaderBias,
    pub static_bias_enable: bool,
    /// The constant of the bias, and what it counts, as given at pipeline creation (the lines and points of a polygon mode have it
    /// added by the vertex stage: see [`crate::formats::bias_plan`]).
    pub static_bias_constant: f32,
    pub static_bias_repr: Option<crate::formats::BiasRepr>,
    /// The pipeline's depth test, depth write and compare function.
    pub static_depth: (bool, bool, VkCompareOp),
    /// The stencil operations of the front and back face given at pipeline creation (whether or not the test is on).
    pub static_stencil_ops: [StencilFaceState; 2],
    /// Whether the depth/stencil attachment has a depth aspect (that the rendering attaches: see [`Targets::unused_aspects`]).
    pub has_depth: bool,
    /// Whether the depth/stencil attachment has a stencil aspect (that the rendering attaches).
    pub has_stencil: bool,
    pub rasterizer_discard: bool,
    /// The vertex stream of a geometry shader that is rasterized.
    pub raster_stream: u32,
    /// The pipeline culls both faces: triangles are not drawn (WebGPU cannot cull both, the draw is skipped).
    pub static_cull_both: bool,
    /// Triangle fans are drawn as triangle lists with generated indices.
    pub fan: bool,
    /// The vertex stage reads its draw's index within a multi-draw (`DrawIndex`): each draw of an indirect draw gets a
    /// state slot of its own.
    pub uses_draw_id: bool,
    /// The vertex stage reads the first vertex or the first instance of its draw (`BaseVertex`, `BaseInstance`).
    pub reads_base: bool,
    /// A stage ahead of the rasterizer reads the view index (`ViewIndex`, multiview).
    pub uses_view_index: bool,
    /// The vertex buffer slots of the pipeline's own vertex input (a dynamic one is made at draw time).
    pub vertex: Arc<VertexLayout>,
    /// The locations of the inputs the vertex shader reads.
    pub vs_inputs: Vec<u32>,
    /// The scalar type of each of those inputs.
    pub vs_input_kinds: Vec<(u32, vk_shader::SampleKind)>,
    /// Vertex attributes are read exactly (robustBufferAccess2): a draw is pulled, and reads zeros past the buffers.
    pub robust_vertex: bool,
    /// The color targets as the pipeline states them (what dynamic blend state starts from).
    pub static_targets: Vec<Option<StaticTarget>>,
    /// The color attachment each of `static_targets` is (dynamic blend state is indexed by attachment).
    pub slot_attachment: Vec<usize>,
    /// The logical operation of the pipeline's blend state, when it is on (static; `VK_EXT_extended_dynamic_state2` may change it).
    pub static_logic: Option<VkLogicOp>,
    /// The operation the blend state names, on or off (dynamic logic operation enable turns it on).
    pub static_logic_op: VkLogicOp,
    /// The depth bounds `(min, max)` of the pipeline's depth bounds test, when it is on.
    pub static_bounds: Option<(f32, f32)>,
    /// The bounds the depth state names, on or off (dynamic depth bounds test enable turns it on).
    pub static_bounds_range: (f32, f32),
    /// `VkPipelineColorBlendAdvancedStateCreateInfoEXT`: the colors are premultiplied (source, destination) and how the coverage
    /// of the two overlaps.
    pub static_advanced: (bool, bool, u32),
    /// The depth of a draw that is not clipped is the fragment stage's (`vk_shader::DEPTH_SOFT`).
    pub soft_depth: bool,
    pub static_clamp: bool,
    /// The depth clip state when the pipeline states one (else clipping follows the clamp).
    pub static_clip: Option<bool>,
    /// Whether the pipeline's clip volume has depths from -w to w (a dynamic state replaces it).
    pub static_neg_one: bool,
    /// The range depth is clamped to instead of the viewport's, when the pipeline states one (a dynamic state replaces it).
    pub static_clamp_range: Option<(f32, f32)>,
    /// The discard rectangles the pipeline states (`VK_EXT_discard_rectangles`).
    pub static_discard: Option<crate::gfxstate::DiscardState>,
    /// The swizzle of each viewport (as the state buffer's `nv` block packs it), whether the W scaling is on and its coefficients
    /// per viewport (`VK_NV_viewport_swizzle`, `VK_NV_clip_space_w_scaling`; a dynamic state replaces each).
    pub static_swizzles: Vec<u32>,
    pub static_w_scaling_enable: bool,
    pub static_w_scalings: Vec<(f32, f32)>,
    /// The number of exclusive scissors the pipeline states and their rectangles (`VK_NV_scissor_exclusive`; none stated: the test is off).
    pub static_exclusive_count: u32,
    pub static_exclusive: Vec<VkRect2D>,
    /// The fragment size and combiner operations the pipeline states (`VK_KHR_fragment_shading_rate`).
    pub static_fragment_rate: crate::fsr::Rate,
    pub samples: u32,
    /// The coverage mask of the pipeline (`pSampleMask`; a dynamic state replaces it).
    pub static_sample_mask: u64,
    /// The sample locations the pipeline states, and whether it draws at them (dynamic states replace either).
    pub static_sample_locations: Option<crate::gfxstate::SampleLocations>,
    pub static_sample_locations_enable: bool,
    /// The pipeline shades every sample (`sampleShadingEnable`; a single-sampled draw is then shaded per pixel).
    pub sample_shading: bool,
    /// ... and the fraction of the samples it asks to be shaded (`minSampleShading`, the invocations a fragment may have).
    pub min_sample_shading: f32,
    /// The fragment shader applies alpha-to-coverage itself and the pipeline state stays off: it writes `gl_SampleMask`
    /// (WebGPU rejects the state beside that output), or the pipeline may turn alpha-to-one on too (the coverage comes
    /// from the alpha before it is replaced).
    pub writes_sample_mask: bool,
    /// The fragment shader leaves everything per sample to the rasterizer: it reads no sample builtin, writes no sample mask or stencil
    /// reference, reads no input attachment and interpolates at no sample or offset (see [`crate::native_ms`]).
    pub fs_sample_free: bool,
    /// The alpha-to-coverage and alpha-to-one states the pipeline sets (a dynamic state replaces them).
    pub static_alpha_to_coverage: bool,
    pub static_alpha_to_one: bool,
    /// The coverage-to-color state the pipeline sets (`VK_NV_fragment_coverage_to_color`; a dynamic state replaces it).
    pub static_coverage_to_color: bool,
    pub static_coverage_location: u32,
    /// The passes that stand in for the tessellation stages (the draw is then a patch list).
    pub tess: Option<crate::tessellation::Tessellation>,
    /// The vertex stage as pulled draws need it (polygon mode LINE and POINT); not for tessellated pipelines.
    pub pull: Option<crate::pulled::PullSource>,
    /// The polygon mode and the primitive topology the pipeline states (a dynamic state replaces them).
    pub static_polygon: VkPolygonMode,
    pub static_topology: VkPrimitiveTopology,
    /// Primitive restart at the maximum index (of strips and fans), when the pipeline fixes it.
    pub static_restart: bool,
    /// The last vertex of a primitive provokes its flat attributes (a dynamic state replaces it).
    pub static_provoking_last: bool,
    /// The conservative rasterization mode and extra overestimation the pipeline states (a dynamic state replaces them).
    pub static_conservative: VkConservativeRasterizationModeEXT,
    pub static_overestimation: f32,
    /// The fragment stage tests its pixels against the triangles (the pipeline can rasterize conservatively and has a fragment stage
    /// with the offsets to their vertices: see `vk_shader::BindingMap::conservative`).
    pub conservative: bool,
    /// The vertex input the pipeline states.
    pub static_input: Option<crate::gfxstate::VertexInput>,
    /// What the last pre-rasterization stage captures to transform feedback buffers.
    pub xfb: Option<vk_shader::XfbLayout>,
    variants: Mutex<gpu::FxHashMap<VariantKey, RenderPipelineRef>>,
}

pub enum Kind {
    /// The compute pipeline and the invocations of a workgroup.
    Compute(ComputePipelineRef, u64),
    Graphics(Box<Graphics>),
    /// A graphics pipeline library (`VK_EXT_graphics_pipeline_library`): the stages and state of the parts it was made
    /// for, kept to make the pipelines that link it. It cannot be bound.
    Library(Box<Library>),
    /// A data graph (`VK_ARM_data_graph`): TOSA operators on tensors, run by the host at dispatch ([`crate::datagraph`]).
    DataGraph(Arc<crate::datagraph::DataGraph>),
}

/// The parts of a graphics pipeline a library states, with their shaders and state.
pub struct Library {
    /// `VkGraphicsPipelineLibraryFlagBitsEXT`s of the parts, linked libraries included.
    pub parts: VkGraphicsPipelineLibraryFlagsEXT,
    pub(crate) stages: Vec<StageSetup>,
    pub(crate) state: GraphicsState,
}

/// Every part of a graphics pipeline.
const ALL_PARTS: VkGraphicsPipelineLibraryFlagsEXT = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT
    | VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT
    | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT
    | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;

/// The parts of a graphics pipeline a create info states: all of them, unless it is a piece of a pipeline made of libraries.
///
/// # Safety
/// `ci` must be a valid create info.
pub(crate) unsafe fn own_parts(ci: &VkGraphicsPipelineCreateInfo) -> VkGraphicsPipelineLibraryFlagsEXT {
    // SAFETY: a valid chain.
    unsafe {
        match find::<VkGraphicsPipelineLibraryCreateInfoEXT>(ci.pNext) {
            Some(g) => g.flags,
            None if find::<VkPipelineLibraryCreateInfoKHR>(ci.pNext).map_or(true, |l| l.libraryCount == 0) => ALL_PARTS,
            None => 0,
        }
    }
}

pub struct Pipeline {
    pub dev: Arc<Device>,
    pub id: u64,
    pub layout: Arc<PipelineLayout>,
    pub bind_point: VkPipelineBindPoint,
    /// WebGPU groups 0.., one per Vulkan set up to the highest used.
    pub groups: Vec<GroupSpec>,
    /// The group holding the push constant / state buffer.
    pub state_group: u32,
    /// The uniform and storage buffers have no binding: the shaders read them from the device address arena, from the words their
    /// state records give.
    pub arena_buffers: bool,
    /// A stage dereferences device addresses: the arena holds the buffers that have one at their addresses for its draws.
    pub reads_addresses: bool,
    /// The descriptors (set, binding, element) whose sampler state records follow the state header, in record order.
    pub state_records: Vec<(u32, u32, u32)>,
    /// The highest push constant bank (`VK_NV_push_constant_bank`) a stage of the pipeline reads: the state buffer holds the banks
    /// 1 to this after its records.
    pub push_banks: u32,
    /// A stage of the pipeline reads the shader clock: the state buffer holds the time of the submission (else the draws that
    /// differ in nothing else bind the one record of it).
    pub reads_clock: bool,
    /// The records after those of `state_records`: textures sampled with several samplers, once per sampler.
    pub pair_records: Vec<vk_shader::PairState>,
    /// The tables of the descriptors read by hand (see `crate::bindless`).
    pub bindless: Option<BindlessPlan>,
    /// What the variant for views across textures is made from, on a device whose textures have fewer layers than Vulkan's minimum.
    pub(crate) wide_source: Option<WideSource>,
    pub(crate) wide_made: std::sync::OnceLock<Option<Arc<Pipeline>>>,
    /// What the variants with the arena in windows are made from, for a pipeline that reads its buffers from the arena and has no
    /// `wide_source` (see [`Pipeline::arena_variant`]).
    pub(crate) arena_source: Option<WideSource>,
    /// The variants with the arena in windows, by the number of windows.
    pub(crate) arena_made: Mutex<HashMap<u32, Option<Arc<Pipeline>>>>,
    pub kind: Kind,
    /// The separate images and samplers the shaders sample together (a sampler used with a texture WebGPU reads
    /// unfiltered must not filter).
    pub sampler_pairs: Vec<vk_shader::SamplerPair>,
    /// The same pairs by array element (the first of a texture element is the sampler its own record takes).
    pub element_pairs: Vec<vk_shader::ElementPair>,
    /// The compute shader, to build compute pipelines for binding variants.
    compute_module: Option<ModuleRef>,
    /// Layouts (and compute pipelines) for textures WebGPU can only read unfiltered, by mask: bit `i` is set when
    /// the `i`-th float-sampled entry (in group order) is bound to such a texture.
    alt: Mutex<HashMap<u64, Arc<BindingVariant>>>,
    /// A stage has lookups the hardware makes for the sampler state records that need no emulation (`vk_plain`, see
    /// [`vk_shader::plain_variant`]): the draws choose their variant by [`VariantKey::plain`], the dispatches by `plain_made`.
    pub(crate) plain_lookups: bool,
    /// The compute pipelines with plain lookups, by the unfilterable-float mask (see `alt`) and the plain records.
    plain_made: Mutex<HashMap<(u64, u64), Option<ComputePipelineRef>>>,
    /// What the pipeline needs to be made again checking the memory bound to its sparse buffers (see [`Pipeline::sparse_checked`]);
    /// only a pipeline that writes storage buffers of a device with sparse buffers has it.
    sparse: Option<Box<Variant>>,
    /// What the pipeline needs to be made again reading its buffers from the arena (see [`Pipeline::alias_safe`]); only a pipeline
    /// with two writable storage blocks has it.
    aliased: Option<Box<Variant>>,
    /// What the pipeline needs to be made again with its storage images declared in the formats of the views bound to them (see
    /// [`Pipeline::format_variant`]); only a pipeline with storage images has it.
    formats: Option<Box<FormatVariants>>,
    /// What the pipeline needs to be made again with the unbounded arrays of descriptors as long as the heaps hold descriptors for
    /// (see [`Pipeline::heap_array_variant`]); only a pipeline for a descriptor heap with such arrays has it.
    heap_arrays: Option<Box<HeapArrays>>,
    /// The bytes of the workgroup memory of each workgroup in `Device::workgroup_buffer` (0: it is the workgroups' own).
    pub workgroup_memory: u32,
}

/// The stages (and state) of a pipeline, kept to make it again with other accesses to its buffers: the first of the variants tests
/// every access of the writable storage blocks against the memory bound to a sparse buffer (`residencyNonResidentStrict`: a word of
/// a range without memory reads zero and keeps no write, in the dispatch or draw that writes it too), the second reads every
/// buffer from the arena.
struct Variant {
    stages: Vec<StageSetup>,
    /// The state of a graphics pipeline.
    state: Option<GraphicsState>,
    built: OnceLock<Option<Arc<Pipeline>>>,
    /// The pipeline made again from the same stages with its storage buffers in windows (the variant reading every buffer from the
    /// arena keeps it: see [`Pipeline::windowed`]).
    windowed: OnceLock<Option<Arc<Pipeline>>>,
}

impl Variant {
    fn new(stages: &[StageSetup], state: Option<&GraphicsState>) -> Box<Variant> {
        Box::new(Variant { stages: stages.to_vec(), state: state.cloned(), built: OnceLock::new(), windowed: OnceLock::new() })
    }

    /// The pipeline made again from the kept stages, each changed by `change` (built on first use).
    fn built(&self, of: &Pipeline, what: &str, change: fn(&mut StageSetup)) -> Option<Arc<Pipeline>> {
        self.built_in(&self.built, of, what, change)
    }

    /// [`Variant::built`], kept in `cell`.
    fn built_in(&self, cell: &OnceLock<Option<Arc<Pipeline>>>, of: &Pipeline, what: &str, change: fn(&mut StageSetup)) -> Option<Arc<Pipeline>> {
        cell
            .get_or_init(|| {
                let mut stages = self.stages.clone();
                stages.iter_mut().for_each(change);
                rebuilt(of, stages, self.state.as_ref()).map_err(|e| diag(&format!("the pipeline {what} is not made ({e})"))).ok()
            })
            .clone()
    }
}

/// The pipeline of `stages` (and `state` for a graphics pipeline) in the layout of `of`.
fn rebuilt(of: &Pipeline, stages: Vec<StageSetup>, state: Option<&GraphicsState>) -> Result<Arc<Pipeline>, VkResult> {
    rebuilt_in(of, of.layout.clone(), stages, state)
}

/// The pipeline of `stages` (and `state` for a graphics pipeline) in another `layout` than the one of `of`.
fn rebuilt_in(of: &Pipeline, layout: Arc<PipelineLayout>, mut stages: Vec<StageSetup>, state: Option<&GraphicsState>) -> Result<Arc<Pipeline>, VkResult> {
    match state {
        Some(st) => Pipeline::build_graphics(&of.dev, layout, stages, st),
        None => Pipeline::build_compute(&of.dev, layout, stages.swap_remove(0)),
    }
}

/// A storage image view's format for each `(set, binding)` of a pipeline, as the SPIR-V `ImageFormat` its declaration gets.
type StorageFormats = Vec<(u32, u32, u32)>;

/// The stages (and state) of a pipeline with storage images, kept to make it again for the views bound to them: a shader names the
/// format of a storage image, and a view of the same kind of texels in another format may be bound to it (the components the view
/// has are stored, the others dropped). WebGPU takes a storage texture of the format of its declaration only, so the pipeline is
/// made again with the declarations in the formats of the views.
struct FormatVariants {
    stages: Vec<StageSetup>,
    state: Option<GraphicsState>,
    built: Mutex<HashMap<StorageFormats, Option<Arc<Pipeline>>>>,
}

impl FormatVariants {
    fn get(&self, of: &Pipeline, formats: &StorageFormats) -> Option<Arc<Pipeline>> {
        lock(&self.built)
            .entry(formats.clone())
            .or_insert_with(|| {
                let mut stages = self.stages.clone();
                for st in &mut stages {
                    let to = |set: u32, binding: u32| formats.iter().find(|f| f.0 == set && f.1 == binding).map(|f| f.2);
                    let Some(words) = vk_shader::retype_storage_images(&st.words, &to) else { continue };
                    match vk_shader::analyze_specialized(&words, &st.entry, st.stage, &st.spec) {
                        Ok(info) => (st.words, st.info) = (Arc::new(words), info),
                        Err(e) => {
                            diag(&format!("the pipeline with its storage images in the formats of their views is not analyzed ({e})"));
                            return None;
                        }
                    }
                }
                let mut made = rebuilt(of, stages, self.state.as_ref()).map_err(|e| diag(&format!("the pipeline with its storage images in the formats of their views is not made ({e})"))).ok()?;
                // (It keeps nothing to be made again from: the formats it was made for are the ones to use.)
                if let Some(p) = Arc::get_mut(&mut made) {
                    p.formats = None;
                }
                Some(made)
            })
            .clone()
    }
}

/// What a pipeline of `stages` keeps to be made again with the formats of the views of its storage images: none for a pipeline
/// without storage images (or one for a descriptor heap, whose declarations the plan numbers).
fn format_variants(stages: &[StageSetup], state: Option<&GraphicsState>) -> Option<Box<FormatVariants>> {
    let images = stages.iter().any(|s| s.heap_source.is_none() && s.info.resources.iter().any(|r| matches!(r.kind, ResourceKind::StorageImage(..))));
    images.then(|| Box::new(FormatVariants { stages: stages.to_vec(), state: state.cloned(), built: Mutex::new(HashMap::new()) }))
}

/// The lengths `(set, binding, count)` of the unbounded arrays of descriptors of a pipeline for a descriptor heap.
type HeapExtents = Vec<(u32, u32, u32)>;

/// The stages (and state) of a pipeline for a descriptor heap with unbounded arrays of descriptors, kept to make it again for the
/// lengths the heaps give them (see [`crate::heap::array_extents`]): each element of an array is a binding of the pipeline, so its
/// length is part of what the shaders are made from, and a mapping says no more of it than the bindings it spans.
struct HeapArrays {
    stages: Vec<StageSetup>,
    state: Option<GraphicsState>,
    /// The pipeline for each assignment of lengths, `None` for one that WebGPU's limits do not allow.
    built: Mutex<HashMap<HeapExtents, Option<Arc<Pipeline>>>>,
}

impl HeapArrays {
    fn get(&self, of: &Pipeline, extents: &HeapExtents) -> Option<Arc<Pipeline>> {
        lock(&self.built)
            .entry(extents.clone())
            .or_insert_with(|| {
                let mut stages = self.stages.clone();
                let layout = bind_to_heap_sized(&of.dev, &mut stages, extents).map_err(|e| diag(&format!("the pipeline with its arrays of descriptors as long as the heap's is not made ({e})"))).ok()?;
                if let Some(what) = exceeds_stage_limits(&of.dev, &stages) {
                    diag(&format!("the arrays of descriptors are not as long as the heap's: the {what} of a stage would exceed WebGPU's limit"));
                    return None;
                }
                let mut made = rebuilt_in(of, layout, stages, self.state.as_ref()).map_err(|e| diag(&format!("the pipeline with its arrays of descriptors as long as the heap's is not made ({e})"))).ok()?;
                // (It keeps nothing to be made again from: the lengths it was made for are the ones to use.)
                if let Some(p) = Arc::get_mut(&mut made) {
                    p.heap_arrays = None;
                }
                Some(made)
            })
            .clone()
    }
}

/// What a pipeline of `stages` in `layout` keeps to be made again with the lengths of its unbounded arrays: none for a pipeline without
/// such arrays.
fn heap_arrays(layout: &PipelineLayout, stages: &[StageSetup], state: Option<&GraphicsState>) -> Option<Box<HeapArrays>> {
    let open = layout.heap.as_ref().is_some_and(|h| !h.open.is_empty());
    (open && stages.iter().all(|s| s.heap_source.is_some())).then(|| Box::new(HeapArrays { stages: stages.to_vec(), state: state.cloned(), built: Mutex::new(HashMap::new()) }))
}

/// Which kind of descriptor a stage of `stages` has more of than WebGPU has bindings for (`None`: none): the sampled textures and the
/// samplers, which nothing makes up for but the pooling of the arrays of them and leaving out the samplers of the integer textures
/// (see [`PoolPlan`]; a storage buffer or image beyond the budget is another binding or a copy: see `spilled_images` and `arena_buffers`).
fn exceeds_stage_limits(dev: &Device, stages: &[StageSetup]) -> Option<&'static str> {
    let limits = dev.adapter.limits();
    let plan = pool_plan(dev, stages);
    for st in stages {
        let (textures, samplers) = plan.cost(&st.info);
        if textures > limits.max_sampled_textures_per_shader_stage as usize {
            return Some("sampled textures");
        }
        if samplers > limits.max_samplers_per_shader_stage as usize {
            return Some("samplers");
        }
    }
    None
}

/// What a pipeline does to keep the sampled textures and the samplers of its stages in WebGPU's limits (see `vk_shader::Robust`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct PoolPlan {
    /// The arrays of at least this many sampled images, combined image samplers and uniform texel buffers are read by hand, and bind nothing
    /// (0: none; 1: every one of them, and every sampler: see `vk_shader::Robust::pool_textures_from`).
    from: u32,
    /// The combined image samplers of integer textures have no sampler, nor have the samplers that only integer textures are looked up
    /// with (their lookups are made by hand).
    sampler_less: bool,
    /// The bindings that stay what they are (Y'CbCr samplers).
    excluded: vk_shader::StorageBlocks,
}

/// The length from which an array is read by hand whatever a pipeline binds.
const BINDLESS_ALWAYS_FROM: u32 = vk_shader::BINDLESS_ALWAYS_FROM;

impl PoolPlan {
    /// Whether the array of descriptors `r` is read by hand.
    fn pools(self, r: &Resource) -> bool {
        by_hand(&r.kind, r.count, self.from, self.excluded, r.set, r.binding)
    }

    /// The sampled textures and the samplers a stage with the analysis `info` binds.
    fn cost(self, info: &vk_shader::ShaderInfo) -> (usize, usize) {
        info.resources.iter().fold((0, 0), |(textures, samplers), r| {
            let (t, s) = self.cost_of(info, r);
            (textures + t, samplers + s)
        })
    }

    fn cost_of(self, info: &vk_shader::ShaderInfo, r: &Resource) -> (usize, usize) {
        let n = r.count.max(1) as usize;
        if self.pools(r) {
            return (0, 0);
        }
        let textures = match &r.kind {
            ResourceKind::SampledImage(_) | ResourceKind::CombinedImageSampler(_) | ResourceKind::InputAttachment { .. } | ResourceKind::UniformTexelBuffer(_) => n,
            _ => 0,
        };
        let samplers = match &r.kind {
            ResourceKind::CombinedImageSampler(f) if self.sampler_less && matches!(f.sample_type, SampleKind::Sint | SampleKind::Uint) => 0,
            ResourceKind::Sampler { comparison: false } if self.sampler_less && int_only_sampler(info, r) => 0,
            ResourceKind::CombinedImageSampler(_) | ResourceKind::Sampler { .. } => n,
            _ => 0,
        };
        (textures, samplers)
    }
}

/// Whether the shaders read a descriptor array of the kind `kind` by hand (see `gl_shader::spirv::frontend::bindless`, which decides the same).
fn by_hand(kind: &ResourceKind, count: u32, from: u32, excluded: vk_shader::StorageBlocks, set: u32, binding: u32) -> bool {
    if excluded.contains(set, binding) {
        return false;
    }
    let long = (from > 0 && count >= from) || count >= BINDLESS_ALWAYS_FROM;
    match kind {
        ResourceKind::Sampler { .. } => from == 1 || count >= BINDLESS_ALWAYS_FROM,
        k => long && vk_shader::poolable_texture(k),
    }
}

/// The bindings of Y'CbCr samplers of `layout`.
fn pool_excluded(layout: &PipelineLayout) -> vk_shader::StorageBlocks {
    let mut out = vk_shader::StorageBlocks::default();
    for (set, l) in layout.sets.iter().enumerate() {
        for b in &l.bindings {
            if b.immutable_samplers.iter().any(|s| s.ycbcr.is_some()) {
                out.insert(set as u32, b.binding);
            }
        }
    }
    out
}

/// Whether the elements of the array `r` have their descriptors in the table of the draw and their data in the arena: the storage buffers of
/// a very long array, and the storage images and texel buffers of one, or all of them when the stage has no room for a buffer for each
/// (all: an image that a single descriptor and an element of an array both name has one copy for the draw, which goes back once).
fn in_arena_table(kind: &ResourceKind, count: u32, storage_table: bool) -> bool {
    match kind {
        ResourceKind::StorageBuffer { .. } => count >= BINDLESS_ALWAYS_FROM,
        ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..) | ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_) => count >= BINDLESS_ALWAYS_FROM || storage_table,
        _ => false,
    }
}

/// Whether a stage of `stages` has no room for a buffer for each of its arrays of storage images, next to what it binds anyway (see
/// [`in_arena_table`]), and makes the stages use the arena for them.
fn use_storage_table(dev: &Device, layout: &PipelineLayout, stages: &mut [StageSetup]) {
    // (And whether the workgroup memory of task and mesh shaders is in a buffer: it is decided with them.)
    if crate::mesh::shared_in_buffer(dev.adapter.limits()) {
        for s in stages.iter_mut().filter(|s| matches!(s.stage, Stage::Task | Stage::Mesh)) {
            s.robust.shared_in_buffer = true;
        }
    }
    // (A heap's descriptors have their own way into the arena.)
    if layout.heap.is_some() {
        return;
    }
    // (What the state and the buffers of the stage's own pass leave: a mesh pass has the most; a tessellation, geometry or vertex pass has four.)
    let meshy = stages.iter().any(|s| matches!(s.stage, Stage::Mesh | Stage::Task));
    let passes = stages.iter().any(|s| matches!(s.stage, Stage::TessControl | Stage::TessEval | Stage::Geometry) || (s.stage == Stage::Vertex && (stores(&s.info) || s.info.subgroups)));
    let own = if meshy { 6 } else if passes { 4 } else { 0 };
    // (And the arena and the two tables of what is read by hand, when the pipeline has them anyway.)
    let extra = usize::from(arena_buffers(dev, layout, stages)) + 2 * usize::from(stages.iter().any(reads_by_hand));
    let budget = (dev.adapter.limits().max_storage_buffers_per_shader_stage as usize).saturating_sub(1 + own + extra);
    // (Only what is bound as a buffer counts: a storage texture is no storage buffer.)
    let buffered = |s: &StageSetup, r: &Resource| matches!(r.kind, ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_)) || (matches!(r.kind, ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..)) && s.robust.buffered_images.contains(r.set, r.binding));
    // (The same for storage images: a view across textures is in the arena.)
    let wide = stages.iter().any(|s| s.wide_views)
        && stages.iter().flat_map(|s| s.info.resources.iter()).any(|r| matches!(&r.kind, ResourceKind::StorageImage(f, _) | ResourceKind::BufferedStorageImage(f) if f.arrayed));
    let over = wide || stages.iter().any(|s| s.info.resources.iter().filter(|r| buffered(s, r)).count() + usize::from(s.robust.pooled_tensors) > budget) || {
        // (The stages before the rasterizer that run as compute passes have one layout.)
        let mut seen = std::collections::HashSet::new();
        let images = stages.iter().filter(|s| s.stage != Stage::Fragment).flat_map(|s| s.info.resources.iter().map(move |r| (s, r))).filter(|(s, r)| buffered(s, r) && seen.insert((r.set, r.binding))).count();
        images > budget
    };
    if over {
        for s in stages.iter_mut() {
            s.robust.storage_table = true;
        }
    }
}

/// Whether the stage reads images by hand: it has the table and the texels bound as well.
fn reads_by_hand(s: &StageSetup) -> bool {
    let plan = PoolPlan { from: s.robust.pool_textures_from, sampler_less: false, excluded: s.robust.pool_excluded };
    s.info.resources.iter().any(|r| plan.pools(r))
}

/// Whether the sampler `r` is only used with integer textures (not compared against) by the stage `info`: those lookups are made by
/// hand, from the texels and the sampler's state record, so the sampler needs no binding of its own. (A sampler that no lookup uses
/// is kept.)
fn int_only_sampler(info: &vk_shader::ShaderInfo, r: &Resource) -> bool {
    let int = |texture: (u32, u32)| {
        info.resources.iter().any(|t| (t.set, t.binding) == texture && matches!(&t.kind, ResourceKind::SampledImage(f) | ResourceKind::CombinedImageSampler(f) if matches!(f.sample_type, SampleKind::Sint | SampleKind::Uint)))
    };
    let mut pairs = info.sampler_pairs.iter().filter(|p| p.sampler == (r.set, r.binding)).peekable();
    pairs.peek().is_some() && pairs.all(|p| int(p.texture))
}

/// The samplers (by `(set, binding)`) that no stage of a pipeline uses with anything but integer textures: it binds none of them when
/// its [`PoolPlan`] leaves the integer textures without samplers (a binding is the same in all the stages that use it).
fn int_only_samplers(stages: &[StageSetup]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for r in stages.iter().flat_map(|s| s.info.resources.iter()).filter(|r| matches!(r.kind, ResourceKind::Sampler { comparison: false })) {
        let key = (r.set, r.binding);
        let int_in = |s: &StageSetup| s.info.resources.iter().filter(|x| (x.set, x.binding) == key).all(|x| int_only_sampler(&s.info, x));
        if !out.contains(&key) && stages.iter().all(int_in) {
            out.push(key);
        }
    }
    out
}

/// The [`PoolPlan`] of a pipeline of `stages`: nothing when no stage has more sampled textures or samplers than WebGPU has bindings
/// for. Else, if the samplers are too many, the integer textures lose theirs; then a stage that still has too many has its arrays read
/// by hand, the longest first, until it fits, and the arrays as long as the shortest it took and longer are in every stage (a binding
/// is the same in all the stages that use it). A stage that does not fit then has all its images and samplers read by hand.
fn pool_plan(dev: &Device, stages: &[StageSetup]) -> PoolPlan {
    let limits = dev.adapter.limits();
    // (One sampled texture of every stage is left to the emulation: see `crate::instance::RESERVED_SAMPLED`.)
    let sampled = limits.max_sampled_textures_per_shader_stage as usize;
    let budget_textures = if sampled <= 16 { sampled } else { sampled - crate::instance::RESERVED_SAMPLED as usize };
    let budget_samplers = limits.max_samplers_per_shader_stage as usize;
    let fits = |(textures, samplers): (usize, usize)| textures <= budget_textures && samplers <= budget_samplers;
    let excluded = stages.iter().fold(vk_shader::StorageBlocks::default(), |a, s| a.union(s.robust.pool_excluded));
    let int_samplers = |s: &StageSetup| {
        let some = PoolPlan { from: 0, sampler_less: true, excluded };
        s.info.resources.iter().any(|r| some.cost_of(&s.info, r).1 != PoolPlan { excluded, ..PoolPlan::default() }.cost_of(&s.info, r).1)
    };
    let mut plan = PoolPlan { excluded, ..PoolPlan::default() };
    // (The variant of a pipeline for a view across the textures of an image of several: it can only be read by hand. See `Pipeline::wide_variant`.)
    let arrayed = |r: &Resource| matches!(&r.kind, ResourceKind::SampledImage(f) | ResourceKind::CombinedImageSampler(f) if f.arrayed);
    if stages.iter().any(|s| s.wide_views) && stages.iter().flat_map(|s| s.info.resources.iter()).any(arrayed) {
        plan.from = 1;
        return plan;
    }
    // (An array of samplers too long to bind: the textures they are looked up with are read by hand too.)
    // (And a stage whose arrays of images and samplers, indexed apart, have too many pairs for a bound texture and sampler each.)
    if stages.iter().any(|s| s.info.needs_bindless) || stages.iter().flat_map(|s| s.info.resources.iter()).any(|r| matches!(r.kind, ResourceKind::Sampler { .. }) && r.count >= BINDLESS_ALWAYS_FROM) {
        plan.from = 1;
        return plan;
    }
    plan.sampler_less = stages.iter().any(|s| plan.cost(&s.info).1 > budget_samplers && int_samplers(s));
    let base = plan;
    for s in stages {
        let mut cost = base.cost(&s.info);
        if fits(cost) {
            continue;
        }
        let mut arrays: Vec<&Resource> = s.info.resources.iter().filter(|r| vk_shader::poolable_texture(&r.kind) && !excluded.contains(r.set, r.binding)).collect();
        arrays.sort_by_key(|r| std::cmp::Reverse(r.count));
        let mut shortest = 0;
        for r in arrays {
            if fits(cost) {
                break;
            }
            let (before, after) = (base.cost_of(&s.info, r), PoolPlan { from: r.count.max(1), ..base }.cost_of(&s.info, r));
            cost = (cost.0 - (before.0 - after.0), cost.1 - (before.1 - after.1));
            shortest = r.count.max(1);
        }
        if !fits(cost) {
            shortest = 1;
        }
        if shortest > 0 {
            plan.from = if plan.from == 0 { shortest } else { plan.from.min(shortest) };
        }
    }
    plan
}

/// The WebGPU objects of one assignment of unfilterable-float bindings.
pub struct BindingVariant {
    pub groups: Vec<GroupSpec>,
    pub layout: PipelineLayoutRef,
    pub compute: Option<ComputePipelineRef>,
}

/// What a pipeline of `stages` keeps to be made again with checked sparse buffers: none for a pipeline that is one already, or that
/// writes no storage buffer, or on a device without sparse buffers.
fn sparse_check(dev: &Device, stages: &[StageSetup], state: Option<&GraphicsState>) -> Option<Box<Variant>> {
    let writes = stages.iter().any(|s| s.info.resources.iter().any(|r| matches!(r.kind, ResourceKind::StorageBuffer { writable: true, .. })));
    (writes && dev.enabled.has_feature("sparseResidencyBuffer") && !stages.iter().any(|s| s.robust.sparse_buffers)).then(|| Variant::new(stages, state))
}

/// What a pipeline of `stages` keeps to be made again reading its buffers from the arena: WebGPU rejects a pass whose bindings
/// give one buffer range to two writable storage blocks, and Vulkan allows it (the blocks alias). Only a pipeline with two
/// (blocks, or the elements of an array of them) can be bound that way; the arena holds one copy of each buffer, so the blocks
/// share its memory.
fn alias_check(stages: &[StageSetup], state: Option<&GraphicsState>) -> Option<Box<Variant>> {
    // (Any storage block may be bound at an offset only the arena reaches: see `Exec::with_alias_safety`.)
    let storage = stages.iter().flat_map(|s| s.info.resources.iter()).any(|r| matches!(r.kind, ResourceKind::StorageBuffer { .. }));
    (storage && !stages.iter().any(|s| s.robust.arena_buffers)).then(|| Variant::new(stages, state))
}

impl Pipeline {
    /// Bytes of the draw block of the pipeline's draws and dispatches (see `GroupSpec::draw_bytes`); 0: they have none.
    pub(crate) fn draw_bytes(&self) -> u64 {
        self.groups.iter().find(|g| g.with_state).map_or(0, |g| g.draw_bytes)
    }

    /// Whether the pipeline can be made again checking its sparse buffers (see [`Pipeline::sparse_checked`]).
    pub(crate) fn keeps_sparse_check(&self) -> bool {
        self.sparse.is_some()
    }

    /// The pipeline made again with every access of a writable storage block checked against the memory bound to the sparse buffer
    /// behind it (built on first use); `None` for a pipeline that has no such blocks.
    pub(crate) fn sparse_checked(&self) -> Option<Arc<Pipeline>> {
        self.sparse.as_ref()?.built(self, "checking its sparse buffers", |s| (s.robust.buffers, s.robust.sparse_buffers) = (true, true))
    }

    /// Whether the pipeline can be made again with its storage images in the formats of their views (see
    /// [`Pipeline::format_variant`]).
    pub(crate) fn keeps_format_variants(&self) -> bool {
        self.formats.is_some()
    }

    /// The pipeline made again with the storage image of each `(set, binding, SPIR-V ImageFormat)` of `formats` declared in that
    /// format (built on first use for each assignment).
    pub(crate) fn format_variant(&self, formats: &StorageFormats) -> Option<Arc<Pipeline>> {
        self.formats.as_ref()?.get(self, formats)
    }

    /// Whether the pipeline can be made again with the lengths the heaps give its unbounded arrays of descriptors (see
    /// [`Pipeline::heap_array_variant`]).
    pub(crate) fn keeps_heap_arrays(&self) -> bool {
        self.heap_arrays.is_some()
    }

    /// The pipeline made again with each unbounded array of descriptors `(set, binding, count)` of `extents` that long (built on first
    /// use for each assignment); `None` when the pipeline cannot have them (WebGPU has no bindings for so many sampled textures).
    pub(crate) fn heap_array_variant(&self, extents: &[(u32, u32, u32)]) -> Option<Arc<Pipeline>> {
        self.heap_arrays.as_ref()?.get(self, &extents.to_vec())
    }

    /// Whether the pipeline can be made again reading its buffers from the arena (see [`Pipeline::alias_safe`]).
    pub(crate) fn keeps_alias_variant(&self) -> bool {
        self.aliased.is_some()
    }

    /// The pipeline made again reading every uniform and storage buffer from the arena, where two writable storage blocks bound to
    /// one range of a buffer are one memory (built on first use); `None` for a pipeline that cannot have such blocks.
    pub(crate) fn alias_safe(&self) -> Option<Arc<Pipeline>> {
        self.aliased.as_ref()?.built(self, "reading its buffers from the arena", |s| s.robust.arena_buffers = true)
    }

    /// The pipeline made again with each storage buffer that is not dynamic spread over windows (see [`crate::windows`]), for a storage
    /// descriptor whose range is larger than one WebGPU binding holds (built on first use; its stages index in 64 bits, as those of a
    /// pipeline that asks for 64-bit indexing). `None` for a pipeline that has no storage buffers or reads them from the arena. It has no
    /// windows when its stages cannot have them (see [`use_windows`]).
    pub(crate) fn windowed(&self) -> Option<Arc<Pipeline>> {
        let kept = self.aliased.as_ref().filter(|_| !self.arena_buffers)?;
        kept.built_in(&kept.windowed, self, "with its storage buffers in windows", |s| s.spread = true)
    }

    /// The layout and pipeline for the float-sampled entries flagged in `mask` bound as `unfilterable-float` with
    /// non-filtering samplers (created on first use).
    pub fn binding_variant(&self, mask: u64) -> Arc<BindingVariant> {
        if let Some(v) = lock(&self.alt).get(&mask) {
            return v.clone();
        }
        let dev = &self.dev;
        let mut j = 0usize;
        let mut groups = Vec::new();
        // The textures flagged in the mask, by (set, binding).
        let mut unfiltered: Vec<(u32, u32)> = Vec::new();
        for g in &self.groups {
            let mut spec = g.clone();
            let mut changed = false;
            for e in spec.entries.iter_mut().filter(|e| e.float_sampled) {
                if j < 64 && mask & (1 << j) != 0 {
                    e.nonfiltering = true;
                    changed = true;
                    unfiltered.push((e.set, e.binding));
                    for be in spec.desc.entries.iter_mut() {
                        if be.binding == e.slot {
                            if let BindingType::Texture { sample_type, .. } = &mut be.ty {
                                *sample_type = SampleType::UnfilterableFloat;
                            }
                        }
                        if Some(be.binding) == e.sampler_slot {
                            be.ty = BindingType::Sampler(SamplerBindingType::NonFiltering);
                        }
                    }
                }
                j += 1;
            }
            groups.push((spec, changed));
        }
        // A sampler used with such a texture must not filter either (the texture and sampler of a combined image
        // sampler were handled with it).
        for p in self.sampler_pairs.iter().filter(|p| unfiltered.contains(&p.texture)) {
            for (spec, changed) in groups.iter_mut().filter(|(s, _)| s.entries.iter().any(|e| e.set == p.sampler.0)) {
                // (Every element of an array of samplers: the shader may pick any of them.)
                for e in spec.entries.iter_mut().filter(|e| e.set == p.sampler.0 && e.kind == EntryKind::Sampler && e.binding == p.sampler.1) {
                    if let Some(be) = spec.desc.entries.iter_mut().find(|be| be.binding == e.slot) {
                        if matches!(be.ty, BindingType::Sampler(SamplerBindingType::Filtering)) {
                            be.ty = BindingType::Sampler(SamplerBindingType::NonFiltering);
                            e.nonfiltering = true;
                            *changed = true;
                        }
                    }
                }
            }
        }
        let groups: Vec<GroupSpec> = groups
            .into_iter()
            .map(|(mut spec, changed)| {
                if changed {
                    spec.layout_id = dev.intern_group(&spec.desc, &spec.entries);
                    spec.bgl = dev.cache.bind_group_layout(&dev.adapter, &spec.desc);
                }
                spec
            })
            .collect();
        let bgls: Vec<BindGroupLayoutRef> = groups.iter().map(|g| g.bgl.clone()).collect();
        let layout = dev.cache.pipeline_layout(&dev.adapter, &bgls);
        let compute = self.compute_module.as_ref().map(|m| {
            let desc = ComputePipelineDesc {
                label: "vk compute pipeline".into(),
                layout: PipelineLayoutId(0),
                compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() },
            };
            dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, m)
        });
        let v = Arc::new(BindingVariant { groups, layout, compute });
        lock(&self.alt).insert(mask, v.clone());
        v
    }
}

/// Whether the module `m` has lookups the hardware can make for some sampler state records (see [`vk_shader::plain_variant`]).
fn has_plain_lookups(m: &ModuleRef) -> bool {
    m.source().is_some_and(|w| w.contains("vk_plain["))
}

/// The module `m` with the lookups of the records in `plain` made by the hardware; None when that changes nothing in it.
fn plain_module(dev: &Device, m: &ModuleRef, plain: u64) -> Option<ModuleRef> {
    let wgsl = vk_shader::plain_variant(m.source()?, plain)?;
    Some(dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk plain lookups".into(), wgsl }))
}

/// Which of the sampler state records `records` (each [`vk_shader::SAMPLER_STATE_BYTES`] long, the first 64) a lookup by the
/// hardware reads as the emulation would (see `sampler_state` for the layout): no flag but the ones that change no lookup (the
/// clamp of a comparison's reference, which the translated code makes outside the lookup; the alpha of a fetch outside the view,
/// which the plain lookups leave to the emulation), no LOD bias, and a level range of the sampler that holds 0 and no minimum
/// level of the view (a comparison at level 0 then reads level 0 with the magnification filter, as WebGPU's does).
pub(crate) fn plain_records(records: &[u8]) -> u64 {
    const IGNORED: i32 = 2048 | 262144;
    let word = |r: &[u8], at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
    let f = |r: &[u8], at: usize| f32::from_bits(word(r, at));
    records.chunks_exact(SAMPLER_STATE_BYTES as usize).take(64).enumerate().fold(0, |mask, (i, r)| {
        let plain = word(r, 20) as i32 & !IGNORED == 0 && word(r, 24) == 0 && f(r, 32) <= 0.0 && f(r, 36) >= 0.0 && f(r, 44) <= 0.0;
        if plain { mask | 1 << i } else { mask }
    })
}

impl Pipeline {
    /// The compute pipeline of the binding variant `unfilt` (see [`Pipeline::binding_variant`]) with the lookups of the records in
    /// `plain` made by the hardware (built on first use); None when that changes nothing in its module.
    pub(crate) fn plain_compute(&self, unfilt: u64, plain: u64) -> Option<ComputePipelineRef> {
        if let Some(p) = lock(&self.plain_made).get(&(unfilt, plain)) {
            return p.clone();
        }
        let dev = &self.dev;
        let made = self.compute_module.as_ref().and_then(|m| plain_module(dev, m, plain)).map(|module| {
            let layout = if unfilt != 0 {
                self.binding_variant(unfilt).layout.clone()
            } else {
                let bgls: Vec<BindGroupLayoutRef> = self.groups.iter().map(|g| g.bgl.clone()).collect();
                dev.cache.pipeline_layout(&dev.adapter, &bgls)
            };
            let desc = ComputePipelineDesc {
                label: "vk compute pipeline".into(),
                layout: PipelineLayoutId(0),
                compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() },
            };
            dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module)
        });
        lock(&self.plain_made).insert((unfilt, plain), made.clone());
        made
    }
}

np_handle!(Pipeline, VkPipeline);

impl Graphics {
    /// Whether draws of points that follow one another in the vertices (each from the vertex after the last of the one before, of one
    /// instance) are one draw of all their vertices: nothing the pipeline does tells the draws apart (no stage numbers the
    /// primitives of a draw or reads where it begins, and the topology is the pipeline's).
    pub fn merges_point_draws(&self) -> bool {
        self.static_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST
            && !self.dynamic.primitive_topology
            && self.geom.is_none()
            && self.mesh.is_none()
            && self.tess.is_none()
            && self.xfb.is_none()
            && !self.reads_primitive_id
            && !self.reads_base
            && !self.uses_draw_id
            && !self.serial_prims
    }

    /// Whether a draw can write the count attachment of a precise occlusion query at target `slot` (see [`crate::exact_count`]):
    /// the fragment shader has no output there and does not blend with two sources (WebGPU's dual-source blending has location 0
    /// alone), and its module can be made again with the count.
    pub(crate) fn can_count_samples(&self, slot: u32) -> bool {
        match (&self.fs, &self.fs_source) {
            (None, _) => true,
            (Some(_), Some(src)) => !src.stage.info.outputs.iter().any(|o| o.location == slot || (o.index != 0 && !src.map.dual_in_shader)),
            (Some(_), None) => false,
        }
    }

    /// Whether the fragment shader invocations of a draw can be counted (the layout has the invocation counter); a pipeline without
    /// a fragment shader invokes none.
    pub(crate) fn can_count_invocations(&self) -> bool {
        self.fs.is_none() || self.fs_source.as_ref().is_some_and(|s| s.count_binding.is_some())
    }

    /// The WebGPU pipeline for `key` (created on first use).
    pub fn variant(&self, dev: &Device, key: &VariantKey, layout: &PipelineLayoutRef) -> RenderPipelineRef {
        self.variant_with(dev, key, layout, &self.vs)
    }

    /// The WebGPU pipeline for `key` with the vertex module `vs`: the pipeline's own, or the one of a pulled draw
    /// (`key.pulled`), which takes no vertex buffers and has no faces to cull (the module drops those).
    pub fn variant_with(&self, dev: &Device, key: &VariantKey, layout: &PipelineLayoutRef, vs: &ModuleRef) -> RenderPipelineRef {
        if let Some(p) = lock(&self.variants).get(key) {
            return p.clone();
        }
        let mut desc = self.base.clone();
        let d = &key.dynamic;
        if let Some(v) = &d.vertex {
            desc.vertex_buffers = v.0.buffers.clone();
        }
        if key.pulled != 0 {
            desc.vertex_buffers.clear();
        }
        if let Some(t) = &d.targets {
            desc.targets = t.to_vec();
        }
        if let Some(fit) = &key.fit {
            fit.apply(&mut desc.targets, &mut desc.depth_stencil);
        }
        // The targets of a group (the color attachments past the first pass's are drawn by passes of their own).
        let first = key.group as usize * self.target_width;
        if first > 0 || desc.targets.len() > self.target_width {
            desc.targets = desc.targets.iter().skip(first).take(self.target_width).cloned().collect();
        }
        if key.ds_only {
            // (Nothing is written but depth and stencil: the fragment stage outputs nothing.)
            desc.targets.iter_mut().flatten().for_each(|t| {
                t.write_mask = 0;
                t.blend = None;
            });
        }
        let fit_fs = match &self.fs_source {
            Some(source) if key.fit.is_some() || key.depth_map || key.round_depth || key.count.is_some() => {
                source.module(dev, key.group, key.fit.as_deref(), key.depth_map, key.round_depth, key.count.filter(|_| !key.ds_only))
            }
            // (A pipeline without a fragment shader rounds with a module of its own; a pass without depth has nothing to round.)
            None if key.round_depth && !key.fit.as_ref().is_some_and(|f| f.no_depth) => self.round_fs.clone(),
            _ => None,
        };
        let fs = match key.group {
            _ if fit_fs.is_some() => fit_fs.as_ref(),
            0 => self.fs.as_ref(),
            n => self.group_fs.get(n as usize - 1).or(self.fs.as_ref()),
        };
        let fs = if key.ds_only { self.early.as_ref().and_then(|e| e.empty_fs.as_ref()).or(fs) } else { fs };
        // The count attachment of a precise occlusion query (see `crate::exact_count`): a target of its own, which the fragment module
        // writes 1 to. A draw without a fragment shader of its own (none, or the empty one of the depth and stencil updates) gets a
        // module that writes nothing else.
        let bare_fs;
        let fs = match key.count.and_then(|c| c.samples_at) {
            Some(slot) => {
                let slot = slot as usize;
                if desc.targets.len() <= slot {
                    desc.targets.resize(slot + 1, None);
                }
                let counts = key.count.is_some_and(|c| c.samples);
                desc.targets[slot] = Some(crate::exact_count::count_target_state());
                if !counts {
                    if let Some(t) = desc.targets[slot].as_mut() {
                        t.write_mask = 0;
                        t.blend = None;
                    }
                    fs
                } else if key.ds_only || self.fs.is_none() {
                    for (i, t) in desc.targets.iter_mut().enumerate() {
                        if let (Some(t), false) = (t.as_mut(), i == slot) {
                            t.write_mask = 0;
                            t.blend = None;
                        }
                    }
                    bare_fs = dev.cache.shader_module(&dev.adapter, &gpu::ShaderModuleDesc { label: "vk count fragment".into(), wgsl: crate::exact_count::bare_count_wgsl(slot as u32) });
                    desc.fragment = Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() });
                    Some(&bare_fs)
                } else if fit_fs.is_none() {
                    // (The module could not be made: the target stays, as the pass has it, but takes nothing.)
                    crate::exact_count::loud("a draw under a precise occlusion query has no fragment module that counts: its samples are not counted");
                    if let Some(t) = desc.targets[slot].as_mut() {
                        t.write_mask = 0;
                    }
                    fs
                } else {
                    fs
                }
            }
            None => fs,
        };
        if let Some(u) = d.unclipped {
            desc.primitive.unclipped_depth = u;
        }
        if let Some(t) = d.topology {
            desc.primitive.topology = t;
        }
        if let Some(c) = d.cull {
            desc.primitive.cull_mode = c;
        }
        if let Some(ccw) = d.front_ccw {
            desc.primitive.front_ccw = ccw;
        }
        if let Some(s) = d.strides {
            for (slot, b) in desc.vertex_buffers.iter_mut().enumerate() {
                b.array_stride = s[slot.min(7)] as u64;
            }
        }
        if matches!(desc.primitive.topology, PrimitiveTopology::LineStrip | PrimitiveTopology::TriangleStrip) {
            desc.primitive.strip_index_format = key.strip_index;
        }
        if let Some(ds) = desc.depth_stencil.as_mut() {
            if d.depth_test.is_some() || d.depth_write.is_some() || d.depth_compare.is_some() {
                let test = d.depth_test.unwrap_or(self.static_depth.0) && self.has_depth;
                let write = d.depth_write.unwrap_or(self.static_depth.1);
                ds.depth_write_enabled = test && write;
                ds.depth_compare = if test { d.depth_compare.unwrap_or_else(|| compare_function(self.static_depth.2)) } else { gpu::CompareFunction::Always };
            }
            if d.stencil_test.is_some() || d.stencil_ops.is_some() {
                let on = d.stencil_test.unwrap_or(self.stencil_test) && self.has_stencil;
                let ops = d.stencil_ops.unwrap_or(self.static_stencil_ops);
                (ds.stencil_front, ds.stencil_back) = if on { (ops[0], ops[1]) } else { (StencilFaceState::default(), StencilFaceState::default()) };
            }
            if self.dynamic.depth_bias || self.dynamic.depth_bias_enable || key.bias_ranged {
                ds.depth_bias = key.bias.0;
                ds.depth_bias_slope_scale = f32::from_bits(key.bias.1);
                ds.depth_bias_clamp = f32::from_bits(key.bias.2);
            }
            ds.stencil_read_mask = key.stencil_masks.0;
            ds.stencil_write_mask = key.stencil_masks.1;
            if let Some(fit) = &key.fit {
                fit.leave_out_unused(ds);
            }
            // WebGPU has no bias for lines and points (the lines and points of a polygon mode have it added by the vertex stage).
            if matches!(desc.primitive.topology, PrimitiveTopology::LineList | PrimitiveTopology::LineStrip | PrimitiveTopology::PointList) {
                (ds.depth_bias, ds.depth_bias_slope_scale, ds.depth_bias_clamp) = (0, 0.0, 0.0);
            }
        }
        match key.cull {
            1 => desc.primitive.cull_mode = CullMode::Front,
            2 => desc.primitive.cull_mode = CullMode::Back,
            _ => {}
        }
        if key.native_ms != 0 {
            desc.multisample = MultisampleState { count: crate::native_ms::SAMPLES, mask: key.native_ms & 0xF, alpha_to_coverage_enabled: false };
        }
        let (plain_vs, plain_fs) = if key.plain != 0 { (plain_module(dev, vs, key.plain), fs.and_then(|m| plain_module(dev, m, key.plain))) } else { (None, None) };
        let (vs, fs) = (plain_vs.as_ref().unwrap_or(vs), plain_fs.as_ref().or(fs));
        let p = dev.cache.render_pipeline(&dev.adapter, &desc, layout, vs, fs);
        lock(&self.variants).insert(key.clone(), p.clone());
        p
    }
}

// ---- stages ----

/// What a stage of a pipeline for the descriptor heaps was made from: its variables are given the bindings of a plan again
/// when the stage is put together with others (those of other libraries, other shader objects).
#[derive(Clone)]
pub(crate) struct HeapSource {
    pub(crate) words: Arc<Vec<u32>>,
    pub(crate) mappings: Vec<Arc<crate::heap::Mapping>>,
}

/// Whether a view that stages read could be across textures: on a device with fewer array layers than Vulkan's minimum, an arrayed image.
fn needs_wide_source(dev: &Device, stages: &[StageSetup]) -> bool {
    let arrayed = dev.adapter.limits().max_texture_array_layers < 2048
        && stages.iter().flat_map(|s| s.info.resources.iter()).any(|r| {
            matches!(&r.kind, ResourceKind::SampledImage(f) | ResourceKind::CombinedImageSampler(f) | ResourceKind::StorageImage(f, _) | ResourceKind::BufferedStorageImage(f) if f.arrayed)
        });
    // (Addresses can pass what one binding of the arena holds.)
    !stages.iter().any(|s| s.wide_views || s.arena_windows > 1) && (arrayed || stages.iter().any(|s| s.info.bda))
}

/// Whether a pipeline of `stages` keeps what it is made from for the variants with the arena in windows, in case it reads its buffers
/// from the arena (see [`Pipeline::arena_variant`]): it has buffers, and is not such a variant already.
fn keeps_arena_source(stages: &[StageSetup]) -> bool {
    !stages.iter().any(|s| s.wide_views || s.arena_windows > 1)
        && stages.iter().flat_map(|s| s.info.resources.iter()).any(|r| matches!(r.kind, ResourceKind::StorageBuffer { .. } | ResourceKind::UniformBuffer { .. }))
}

/// What a pipeline is made from.
pub(crate) enum WideSource {
    Compute(Arc<PipelineLayout>, StageSetup),
    Graphics(Arc<PipelineLayout>, Vec<StageSetup>, GraphicsState),
}

#[derive(Clone)]
pub(crate) struct StageSetup {
    pub(crate) stage: Stage,
    pub(crate) words: Arc<Vec<u32>>,
    pub(crate) heap_source: Option<Arc<HeapSource>>,
    pub(crate) entry: String,
    pub(crate) spec: HashMap<u32, Vec<u8>>,
    pub(crate) info: ShaderInfo,
    /// The vertex stage of a tessellated pipeline, or an evaluation shader that stores: it runs as a compute pass.
    pub(crate) pulled: bool,
    /// The vertex stage also runs as a compute pass beside the pipeline's vertex stage (transform feedback captures its outputs).
    pub(crate) compute_too: bool,
    /// The accesses the stage makes exactly (robustBufferAccess2 and robustImageAccess2, from the device's features or
    /// the pipeline's robustness state).
    pub(crate) robust: vk_shader::Robust,
    /// The pipeline or shader object asks for 64-bit indexing (`VK_PIPELINE_CREATE_2_64_BIT_INDEXING_BIT_EXT`,
    /// `VK_SHADER_CREATE_64_BIT_INDEXING_BIT_EXT`; a module may ask by itself too): see [`use_windows`].
    pub(crate) wide: bool,
    /// The stage is of the variant of a pipeline that reads views across the textures of an image of several (see [`Pipeline::wide_variant`]).
    pub(crate) wide_views: bool,
    /// The windows of the arena of the variant of a pipeline for addresses past one storage binding (0: one).
    pub(crate) arena_windows: u32,
    /// The stage is of the variant of a pipeline for a storage descriptor whose range is larger than one WebGPU binding holds: its
    /// storage buffers are spread over windows though it does not ask for 64-bit indexing (see [`use_windows`] and [`Pipeline::windowed`]).
    pub(crate) spread: bool,
}

impl StageSetup {
    pub(crate) fn new(stage: Stage, words: Arc<Vec<u32>>, entry: String, spec: HashMap<u32, Vec<u8>>, info: ShaderInfo) -> StageSetup {
        StageSetup { stage, words, heap_source: None, entry, spec, info, pulled: false, compute_too: false, robust: vk_shader::Robust::default(), wide: false, wide_views: false, arena_windows: 0, spread: false }
    }

    fn visibility(&self) -> u32 {
        match self.stage {
            Stage::Vertex if self.pulled => shader_stage::COMPUTE,
            Stage::Vertex if self.compute_too => shader_stage::VERTEX | shader_stage::COMPUTE,
            Stage::Vertex => shader_stage::VERTEX,
            Stage::Fragment => shader_stage::FRAGMENT,
            Stage::Compute => shader_stage::COMPUTE,
            // The pre-rasterization stages of a tessellated or geometry pipeline run as compute passes (the
            // evaluation shader as the vertex stage).
            Stage::TessControl | Stage::Geometry => shader_stage::COMPUTE,
            // (The task and mesh stages run as compute passes.)
            Stage::Task | Stage::Mesh => shader_stage::COMPUTE,
            Stage::TessEval if self.pulled => shader_stage::COMPUTE,
            Stage::TessEval => shader_stage::VERTEX | shader_stage::COMPUTE,
        }
    }
}

/// The specialization constants of `si` (null: none) by constant id, each as its first four bytes.
///
/// # Safety
/// `si` must be null or a valid specialization info.
pub(crate) unsafe fn read_spec(si: *const VkSpecializationInfo) -> HashMap<u32, Vec<u8>> {
    let mut spec = HashMap::new();
    // SAFETY: a valid specialization info.
    if let Some(si) = unsafe { si.as_ref() } {
        // SAFETY: valid counts and data.
        let (entries, data) = unsafe { (slice(si.pMapEntries, si.mapEntryCount), slice(si.pData as *const u8, si.dataSize as u32)) };
        for e in entries {
            // (A constant is its bytes: a scalar takes up to eight, the data of an array as many as it has.)
            if let Some(b) = data.get(e.offset as usize..(e.offset as usize).saturating_add(e.size as usize)) {
                spec.insert(e.constantID, b.to_vec());
            }
        }
    }
    spec
}

/// What a pipeline makes exactly: the device's robustness features, overridden by the robustness state of the
/// pipeline (VK_EXT_pipeline_robustness; the first of `chains` that has one).
///
/// # Safety
/// The chains must be valid `pNext` chains.
pub(crate) unsafe fn robustness(dev: &Device, chains: &[*const std::ffi::c_void]) -> vk_shader::Robust {
    // SAFETY: per the contract above.
    let mut r = unsafe { robustness_of(dev, chains) };
    // (`VK_TWILIGHT_INEXACT_ROBUSTNESS=vertex,buffers,images`, a diagnostic: those exact checks are not made at any level.)
    static SKIP: std::sync::OnceLock<(bool, bool, bool)> = std::sync::OnceLock::new();
    let &(vertex, buffers, images) = SKIP.get_or_init(|| {
        let v = std::env::var("VK_TWILIGHT_INEXACT_ROBUSTNESS").unwrap_or_default();
        let has = |w: &str| v.split(',').any(|p| p.trim() == w);
        (has("vertex"), has("buffers"), has("images"))
    });
    r.vertex &= !vertex;
    r.buffers &= !buffers;
    r.images &= !images;
    r
}

/// [`robustness`] as the device and the pipeline ask for it.
///
/// # Safety
/// The chains must be valid `pNext` chains.
unsafe fn robustness_of(dev: &Device, chains: &[*const std::ffi::c_void]) -> vk_shader::Robust {
    // (At the conformance level `unsafe` the vertex fetches of robust vertex access are WebGPU's own: a fetch outside its buffer
    // reads some value of the buffer (or the draw is dropped) instead of zeros. Draws whose fetches are proven in range are drawn
    // that way at every level (`Exec::prove_vertex_range`); `unsafe` also draws the others so. The exact checks of uniform and
    // storage blocks and of image lookups stay at every level: they cost a compare per access, while WebGPU's clamped values
    // change what a shader computes (Veloren's clouds: a raymarch reading clamped texels and words past its ranges ran 3-12
    // times as long, 2.6 -> 30 ms a frame).)
    let exact = !crate::conformance::webgpu_robustness();
    let buffers = dev.enabled.has_feature("robustBufferAccess2");
    // (Sampler reduction modes need no state of the pipeline: a device that enabled them translates every shader for them.
    // The views' minimum level of detail and the samplers of non-seamless cube maps are read the same way: a lookup by hand,
    // taken for the samplers whose record says so.)
    let filter_minmax = dev.enabled.has_feature("samplerFilterMinmax")
        || dev.enabled.has_extension("VK_EXT_sampler_filter_minmax")
        || dev.enabled.has_extension("VK_EXT_image_view_min_lod")
        || dev.enabled.has_extension("VK_EXT_non_seamless_cube_map");
    let filter_cubic = dev.enabled.has_extension("VK_EXT_filter_cubic") || dev.enabled.has_extension("VK_IMG_filter_cubic");
    let depth_range = dev.enabled.has_extension("VK_EXT_depth_range_unrestricted");
    // (The fragment shaders of a device with fragment shading rates are translated to shade a coarse fragment once: see `crate::fsr`.)
    let fragment_rate = fragment_rate_enabled(dev);
    // (A null descriptor is an image of no size: only the lookups by hand know it, so a device that may bind one has them.)
    let device = vk_shader::Robust { storage_table: false, shared_in_buffer: false, buffers, images: dev.enabled.has_feature("robustImageAccess2") || dev.enabled.has_feature("nullDescriptor"), vertex: exact && (buffers || dev.enabled.has_feature("vertexAttributeRobustness")), filter_minmax, filter_cubic, depth_range, fragment_rate, uniform_storage: Default::default(), buffered_images: Default::default(), pooled_images: Default::default(), pooled_tensors: false, pool_textures_from: 0, pool_excluded: Default::default(), sampler_less_ints: false, arena_buffers: false, ms_once: false, sparse_buffers: false, const_pool: false, heap_lengths: Default::default(), window_words: 0, window_count: 0 };
    // SAFETY: per the contract above.
    let Some(r) = chains.iter().find_map(|&c| unsafe { find::<VkPipelineRobustnessCreateInfo>(c) }) else { return device };
    let buffer = |b: VkPipelineRobustnessBufferBehavior, default: bool| match b {
        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2 => true,
        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT => default,
        _ => false,
    };
    vk_shader::Robust {
        // (The stage's uniform and storage blocks share one set of bindings: either asks for the exact checks.)
        buffers: buffer(r.storageBuffers, device.buffers) || buffer(r.uniformBuffers, device.buffers),
        images: match r.images {
            VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 => true,
            VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT => device.images,
            _ => false,
        },
        vertex: exact && buffer(r.vertexInputs, device.vertex),
        filter_minmax,
        filter_cubic,
        depth_range,
        fragment_rate,
        uniform_storage: Default::default(),
        buffered_images: Default::default(),
        pooled_images: Default::default(),
        pooled_tensors: false,
        storage_table: false, shared_in_buffer: false, pool_textures_from: 0, pool_excluded: Default::default(),
        sampler_less_ints: false,
        arena_buffers: false,
        ms_once: false,
        sparse_buffers: false,
        const_pool: false,
        heap_lengths: Default::default(),
        window_words: 0,
        window_count: 0,
    }
}

/// Whether the device enabled the extension and one of the shading rate features, or the fragment density map (whose fragments
/// are shaded the same way).
fn fragment_rate_enabled(dev: &Device) -> bool {
    (dev.enabled.has_extension("VK_KHR_fragment_shading_rate")
        && ["pipelineFragmentShadingRate", "primitiveFragmentShadingRate", "attachmentFragmentShadingRate"].iter().any(|f| dev.enabled.has_feature(f)))
        || fragment_density_enabled(dev)
}

/// Whether the device enabled `VK_EXT_fragment_density_map` and its feature.
fn fragment_density_enabled(dev: &Device) -> bool {
    dev.enabled.has_extension("VK_EXT_fragment_density_map") && dev.enabled.has_feature("fragmentDensityMap")
}

/// The subset of `blocks` (`(set, binding, buffers)`) with the most uniform buffers that is within `limit`, as a bit set of the
/// block numbers (at most 64 blocks are considered).
fn keep_best(blocks: &[(u32, u32, usize)], limit: usize) -> u64 {
    // `best[w]` is a subset with `w` buffers in all.
    let mut best: Vec<Option<u64>> = vec![None; limit + 1];
    best[0] = Some(0);
    for (n, &(_, _, count)) in blocks.iter().enumerate().take(64) {
        for w in (count..=limit).rev() {
            if let (None, Some(prev)) = (best[w], best[w - count]) {
                best[w] = Some(prev | 1 << n);
            }
        }
    }
    best.iter().rev().find_map(|b| *b).unwrap_or(0)
}

/// The uniform blocks that the pipeline binds as storage buffers, when a stage has more uniform blocks than WebGPU allows
/// uniform buffers in a stage (`maxPerStageDescriptorUniformBuffers` of them are the application's, and the inline blocks,
/// which take a binding of their own here, come on top): raw word arrays bound as read-only storage, as every block of a
/// robust pipeline is. A binding is converted whole (an array of blocks is one variable of the shader), so a stage keeps as
/// many of its uniform blocks as the best subset of its bindings that fits the limit, and converts the others; a block
/// converted for one stage is converted in all of them (a binding has one type in the layout).
fn uniform_storage_blocks(dev: &Device, stages: &[StageSetup]) -> vk_shader::StorageBlocks {
    let all = dev.adapter.limits().max_uniform_buffers_per_shader_stage as usize;
    let mut converted = vk_shader::StorageBlocks::default();
    for s in stages {
        // (A mesh pass has a uniform buffer of its own.)
        let limit = all - usize::from(s.stage == Stage::Mesh);
        let blocks: Vec<(u32, u32, usize)> = s
            .info
            .resources
            .iter()
            .filter(|r| matches!(r.kind, ResourceKind::UniformBuffer { .. }) && !converted.contains(r.set, r.binding))
            .map(|r| (r.set, r.binding, r.count.max(1) as usize))
            .collect();
        if blocks.iter().map(|b| b.2).sum::<usize>() <= limit {
            continue;
        }
        let kept = keep_best(&blocks, limit);
        for (n, &(set, binding, _)) in blocks.iter().enumerate() {
            if kept >> n & 1 == 0 {
                converted.insert(set, binding);
            }
        }
    }
    converted
}

/// The storage images and storage texel buffers that the pipeline binds as buffers, when a stage has more of them than WebGPU
/// allows storage textures in a stage (a mutable descriptor binding declares every type it may hold, and the stage of a pipeline
/// library or a random layout may have more than the device's limit): the engine copies the texels of their views into storage
/// buffers around the draw or dispatch, as it does for the images used with atomics. A binding is converted whole (an array of
/// images is one variable of the shader), so a stage keeps as many of its storage textures as the best subset of its bindings
/// that fits the limit, and converts the others; a binding converted for one stage is converted in all of them.
fn spilled_images(dev: &Device, stages: &[StageSetup]) -> vk_shader::StorageBlocks {
    let limit = dev.adapter.limits().max_storage_textures_per_shader_stage as usize;
    let mut spilled = vk_shader::StorageBlocks::default();
    for s in stages {
        let images: Vec<(u32, u32, usize)> = s
            .info
            .resources
            .iter()
            .filter(|r| matches!(r.kind, ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..)) && !spilled.contains(r.set, r.binding))
            .map(|r| (r.set, r.binding, r.count.max(1) as usize))
            .collect();
        // (An array of them may hold one image or buffer in several elements, which WebGPU does not bind for writing twice: it is always
        // bound as a buffer, where its elements share the bytes.)
        for &(set, binding, count) in &images {
            if count > 1 {
                spilled.insert(set, binding);
            }
        }
        let images: Vec<(u32, u32, usize)> = images.into_iter().filter(|b| b.2 == 1).collect();
        if images.iter().map(|b| b.2).sum::<usize>() <= limit {
            continue;
        }
        let kept = keep_best(&images, limit);
        for (n, &(set, binding, _)) in images.iter().enumerate() {
            if kept >> n & 1 == 0 {
                spilled.insert(set, binding);
            }
        }
    }
    spilled
}

/// The buffers a stage of a pipeline for descriptor sets binds beyond the storage images and storage texel buffers it binds as
/// buffers: its storage buffers and the uniform blocks past WebGPU's uniform buffers (which are bound as storage buffers).
fn stage_buffers_beside_images(dev: &Device, s: &StageSetup) -> usize {
    let over = dev.adapter.limits().max_uniform_buffers_per_shader_stage as usize;
    let count = |kind: fn(&ResourceKind) -> bool| s.info.resources.iter().filter(|r| kind(&r.kind)).map(|r| r.count.max(1) as usize).sum::<usize>();
    count(|k| matches!(k, ResourceKind::StorageBuffer { .. })) + count(|k| matches!(k, ResourceKind::UniformBuffer { .. })).saturating_sub(over)
}

/// The arrays of storage images and storage texel buffers that the pipeline binds as buffers (the images used with atomics and the
/// ones in a format or with an access WebGPU's storage textures lack, and the ones `spilled_images` binds as buffers) whose elements
/// share one buffer, when the buffers a stage would bind one by one are more than WebGPU's storage buffers leave it room for: the
/// engine copies the texels of each element into a part of a pool buffer, from the word its state record gives
/// (`vk_shader::Robust::pooled_images`). The arrays with the most elements are pooled first, as many as the stage needs; a binding
/// pooled for one stage is pooled in all of them.
fn pooled_images(dev: &Device, stages: &[StageSetup]) -> vk_shader::StorageBlocks {
    let limits = dev.adapter.limits();
    // (The state buffer and the buffers of a stage that runs over a draw's vertices are the stage's own: see `arena_buffers`.)
    let budget = (limits.max_storage_buffers_per_shader_stage as usize).saturating_sub(1 + crate::instance::CAPTURE_STORAGE as usize);
    let mut pooled = vk_shader::StorageBlocks::default();
    for s in stages {
        let image = |r: &&Resource| match r.kind {
            ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_) => true,
            ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..) => s.robust.buffered_images.contains(r.set, r.binding),
            _ => false,
        };
        let mut arrays: Vec<(u32, u32, usize)> = s.info.resources.iter().filter(image).map(|r| (r.set, r.binding, r.count.max(1) as usize)).collect();
        let mut buffers = stage_buffers_beside_images(dev, s) + arrays.iter().map(|&(set, binding, count)| if pooled.contains(set, binding) { 1 } else { count }).sum::<usize>();
        arrays.sort_by_key(|&(.., count)| std::cmp::Reverse(count));
        for (set, binding, count) in arrays {
            if count < 2 {
                break;
            }
            // (Always, whether or not the stage has the bindings: see `spilled_images`.)
            let _ = budget;
            if !pooled.contains(set, binding) {
                pooled.insert(set, binding);
                buffers -= count - 1;
            }
        }
    }
    pooled
}

/// The tensors a stage binds (the elements of the arrays too).
fn stage_tensors(s: &StageSetup) -> usize {
    s.info.resources.iter().filter(|r| matches!(r.kind, ResourceKind::Tensor { .. })).map(|r| r.count.max(1) as usize).sum()
}

/// The buffers a stage of a pipeline for descriptor sets binds beyond its tensors: its storage buffers, the uniform blocks past WebGPU's
/// uniform buffers, and the storage images and storage texel buffers bound as buffers (the elements of an array that shares a buffer are
/// one: see `pooled_images`).
fn stage_buffers_beside_tensors(dev: &Device, s: &StageSetup) -> usize {
    let images: usize = s
        .info
        .resources
        .iter()
        .filter(|r| match r.kind {
            ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_) => true,
            ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..) => s.robust.buffered_images.contains(r.set, r.binding),
            _ => false,
        })
        .map(|r| if s.robust.pooled_images.contains(r.set, r.binding) { 1 } else { r.count.max(1) as usize })
        .sum();
    stage_buffers_beside_images(dev, s) + images
}

/// Whether the pipeline binds its tensors as one storage buffer, a pool (`vk_shader::Robust::pooled_tensors`): a tensor is a storage
/// buffer to WebGPU, and a stage with more of them than the storage buffers it has left next to its other buffers cannot bind them one by
/// one. (The state buffer and the buffers of a stage that runs over a draw's vertices are the stage's own: see `arena_buffers`.) The
/// pool is one binding whatever the tensors, so all of a pipeline's are pooled or none is.
fn pooled_tensors(dev: &Device, stages: &[StageSetup]) -> bool {
    let budget = (dev.adapter.limits().max_storage_buffers_per_shader_stage as usize).saturating_sub(1 + crate::instance::CAPTURE_STORAGE as usize);
    stages.iter().any(|s| {
        let tensors = stage_tensors(s);
        tensors > 0 && (crate::tensor::pool_always() || tensors + stage_buffers_beside_tensors(dev, s) > budget)
    })
}

/// The uniform and storage buffers a stage of a pipeline for descriptor heaps can have and stay within what WebGPU binds in a
/// stage: with these and the state buffer, the capture buffers of a vertex stage and the uniform blocks past WebGPU's uniform
/// buffers, a stage is always within its storage buffers.
const HEAP_BUFFER_BINDINGS: usize = 8;

/// Whether a pipeline reads its uniform and storage buffers from the device address arena. A pipeline for descriptor heaps does
/// when a stage has more buffers than WebGPU has bindings for: a heap holds as many descriptors as the application likes, and none
/// of them is bound (the descriptors give addresses, which the arena holds the memory of). A pipeline of descriptor sets does when
/// the arrays of buffer descriptors of a stage (indexed by the shader, `descriptorIndexing`) are more than the storage bindings
/// WebGPU has left in a stage; the buffers without an address are then copied into the arena for each draw (`Exec::stage_buffers`).
fn arena_buffers(dev: &Device, layout: &PipelineLayout, stages: &[StageSetup]) -> bool {
    // (A very long array of buffers or storage images has its elements in the arena.)
    if stages.iter().any(|s| s.robust.storage_table) || stages.iter().flat_map(|s| s.info.resources.iter()).any(|r| r.count >= BINDLESS_ALWAYS_FROM && matches!(r.kind, ResourceKind::StorageBuffer { .. } | ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..))) {
        return true;
    }
    // (An array the shader does not size has the elements of the layout's binding.)
    let elements = |r: &Resource| {
        if r.count > 0 {
            return r.count as usize;
        }
        layout.sets.get(r.set as usize).and_then(|s| s.bindings.iter().find(|b| b.binding == r.binding)).map_or(1, |b| b.count as usize).max(1)
    };
    let count = |s: &StageSetup, kind: fn(&ResourceKind) -> bool| s.info.resources.iter().filter(|r| kind(&r.kind)).map(elements).sum::<usize>();
    let storage = |k: &ResourceKind| matches!(k, ResourceKind::StorageBuffer { .. });
    let uniform = |k: &ResourceKind| matches!(k, ResourceKind::UniformBuffer { .. });
    if layout.heap.is_some() {
        // (The state, the arena, the tables of what is read by hand and the buffers of a pass take theirs first.)
        let passes = stages.iter().any(|s| matches!(s.stage, Stage::TessControl | Stage::TessEval | Stage::Geometry | Stage::Mesh | Stage::Task) || (s.stage == Stage::Vertex && (stores(&s.info) || s.info.subgroups)));
        let own = if stages.iter().any(|s| matches!(s.stage, Stage::Mesh | Stage::Task)) { 6 } else if passes { 4 } else { 0 };
        let room = (dev.adapter.limits().max_storage_buffers_per_shader_stage as usize).saturating_sub(4 + own);
        return stages.iter().any(|s| count(s, uniform) + count(s, storage) > HEAP_BUFFER_BINDINGS.min(room));
    }
    let limits = dev.adapter.limits();
    // (More dynamic buffers than a layout of WebGPU has: their offsets are in the records of the arena.)
    let dynamic = |ty: VkDescriptorType| layout.sets.iter().flat_map(|s| s.bindings.iter()).filter(|b| b.ty == ty).map(|b| b.count as usize).sum::<usize>();
    // (The state buffer is one of the dynamic storage buffers.)
    if dynamic(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) + 1 > limits.max_dynamic_storage_buffers_per_pipeline_layout as usize
        || dynamic(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) > limits.max_dynamic_uniform_buffers_per_pipeline_layout as usize
    {
        return true;
    }
    // (The state buffer and the buffers of a stage that runs over a draw's vertices are the stage's own; the uniform blocks past
    // WebGPU's uniform buffers are storage buffers.)
    // (A stage of a tessellation, geometry or mesh pass has more of them: the records it reads and writes, and the arguments it leaves.)
    // (So has a vertex stage that runs as a compute pass: its parameters, its records, its vertex buffers and its index buffer.)
    let passes = stages.iter().any(|s| matches!(s.stage, Stage::TessControl | Stage::TessEval | Stage::Geometry | Stage::Mesh | Stage::Task) || (s.stage == Stage::Vertex && (stores(&s.info) || s.info.subgroups)));
    let own = if passes { PASS_STAGE_BUFFERS } else { crate::instance::CAPTURE_STORAGE as usize };
    let budget = (limits.max_storage_buffers_per_shader_stage as usize).saturating_sub(1 + own);
    let over = limits.max_uniform_buffers_per_shader_stage as usize;
    // (And the storage images and texel buffers bound as buffers: see `spilled_images`; the elements of an array that shares a buffer
    // are one: see `pooled_images`.)
    let spilled = |s: &StageSetup| {
        let image = |k: &ResourceKind| matches!(k, ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..));
        let buffers = |r: &&Resource| if s.robust.pooled_images.contains(r.set, r.binding) { 1 } else { r.count.max(1) as usize };
        s.info.resources.iter().filter(|r| image(&r.kind) && s.robust.buffered_images.contains(r.set, r.binding)).map(|r| buffers(&r)).sum::<usize>()
    };
    // (And the tensors: one binding when they share a pool, see `pooled_tensors`.)
    let tensors = |s: &StageSetup| if s.robust.pooled_tensors { stage_tensors(s).min(1) } else { stage_tensors(s) };
    // (And the two buffers of a stage that reads images by hand: see `crate::bindless`.)
    let by_hand = |s: &StageSetup| if reads_by_hand(s) { 2 } else { 0 };
    // (The uniform blocks bound as storage buffers: whole bindings, see `uniform_storage_blocks`, so an array past the limit by one is
    // all of its elements; at least those past WebGPU's uniform buffers.)
    let uniform_storage = |s: &StageSetup| {
        let converted = s.info.resources.iter().filter(|r| uniform(&r.kind) && s.robust.uniform_storage.contains(r.set, r.binding)).map(elements).sum::<usize>();
        converted.max(count(s, uniform).saturating_sub(over))
    };
    if stages.iter().any(|s| count(s, storage) + spilled(s) + tensors(s) + by_hand(s) + uniform_storage(s) > budget) {
        return true;
    }
    // (The stages before the rasterizer that run as compute passes have one layout: the bindings of each are visible to the others.)
    let mut seen = std::collections::HashSet::new();
    let early = stages.iter().filter(|s| s.stage != Stage::Fragment);
    let (mut buffers, mut uniforms, mut hand, mut pooled_tensor) = (0, 0, 0, 0);
    for s in early {
        hand = hand.max(by_hand(s));
        pooled_tensor = pooled_tensor.max(tensors(s));
        for r in s.info.resources.iter().filter(|r| seen.insert((r.set, r.binding))) {
            let n = r.count.max(1) as usize;
            match &r.kind {
                ResourceKind::StorageBuffer { .. } => buffers += n,
                ResourceKind::UniformBuffer { .. } if s.robust.uniform_storage.contains(r.set, r.binding) => buffers += n,
                ResourceKind::UniformBuffer { .. } => uniforms += n,
                ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..) if s.robust.buffered_images.contains(r.set, r.binding) => {
                    buffers += if s.robust.pooled_images.contains(r.set, r.binding) { 1 } else { n };
                }
                _ => {}
            }
        }
    }
    buffers + hand + pooled_tensor + uniforms.saturating_sub(over) > budget
}

/// Makes the buffers of the stages read through the arena (see [`arena_buffers`]): the accessors check the range, as a robust
/// pipeline's, and no uniform block is converted to a storage buffer.
fn use_arena_buffers(stages: &mut [StageSetup]) {
    for s in stages {
        s.robust.buffers = true;
        s.robust.arena_buffers = true;
        s.robust.uniform_storage = Default::default();
    }
}

/// The storage buffers a stage of a tessellation, geometry or mesh pass binds besides the application's: those of the mesh pass are the most
/// (outputs, records, indices, tasks, payloads, workgroup memory and the primitive counter).
const PASS_STAGE_BUFFERS: usize = 7;

/// The storage buffers a stage before the rasterizer binds besides the application's when it runs as a compute pass (the vertex
/// buffers it reads as storage, the records it writes and the indirect arguments): the windows of such a stage leave them room.
pub(crate) const PULLED_STAGE_BUFFERS: usize = 8;

/// Spreads the storage buffers of a pipeline that asks for 64-bit indexing, or of the variant of a pipeline for a storage descriptor
/// larger than one WebGPU binding (see [`Pipeline::windowed`]), over windows (see [`crate::windows`]): its stages index in 64
/// bits and check every access against the descriptor's range (as a robust pipeline's do), and each storage binding that is not dynamic
/// gets as many WebGPU bindings as the stage has left, so a range may be larger than one WebGPU binding holds. A pipeline whose modules
/// cannot be translated with 64-bit offsets (`vk_shader::wide_compatible`), that reads its buffers through the arena or the descriptor
/// heaps, that checks its sparse buffers or binds tensors, or whose stages have no storage binding to spare keeps 32-bit offsets.
fn use_windows(dev: &Device, layout: &PipelineLayout, stages: &mut [StageSetup]) {
    // (Or the pipeline is the variant for a descriptor larger than one binding: see `Pipeline::windowed`.)
    let asked = dev.enabled.has_feature("shader64BitIndexing") && stages.iter().any(|s| s.wide || vk_shader::indexes_64bit(&s.words));
    if !asked && !stages.iter().any(|s| s.spread) {
        return;
    }
    let tensors = |s: &StageSetup| s.info.resources.iter().any(|r| matches!(r.kind, ResourceKind::Tensor { .. }));
    if layout.heap.is_some()
        || stages.iter().any(|s| s.heap_source.is_some() || s.robust.arena_buffers || s.robust.sparse_buffers || tensors(s) || !vk_shader::wide_compatible(&s.words))
    {
        return;
    }
    // (The state buffer and the capture buffers of a vertex stage are the stage's own. The uniform blocks of a robust pipeline are storage
    // buffers, and so may be its storage images and texel buffers: counted as such, they leave fewer bindings to the windows, never more.)
    let budget = (dev.adapter.limits().max_storage_buffers_per_shader_stage as usize).saturating_sub(1 + crate::instance::CAPTURE_STORAGE as usize);
    let mut count: Option<usize> = None;
    for s in stages.iter() {
        let n = |kind: fn(&ResourceKind) -> bool| s.info.resources.iter().filter(|r| kind(&r.kind)).map(|r| r.count.max(1) as usize).sum::<usize>();
        let storage = n(|k| matches!(k, ResourceKind::StorageBuffer { .. }));
        let others = n(|k| matches!(k, ResourceKind::UniformBuffer { .. } | ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..)));
        // (A stage before the rasterizer may run as a compute pass, which binds buffers of its own: see `PULLED_STAGE_BUFFERS`.)
        let reserve = if matches!(s.stage, Stage::Compute | Stage::Fragment) { 0 } else { PULLED_STAGE_BUFFERS };
        if storage > 0 {
            let here = 1 + budget.saturating_sub(storage + others + reserve) / storage;
            count = Some(count.map_or(here, |c| c.min(here)));
        }
    }
    // (No more windows than a range whose words a 32-bit count holds touches: see `windows::MAX_RANGE_BYTES`.)
    let window = dev.windows.window;
    let most = 1 + crate::windows::MAX_RANGE_BYTES.div_ceil(window) as usize;
    let Some(count) = count.map(|c| c.min(most)).filter(|&c| c >= 2) else { return };
    let words = (window / 4).min(u64::from(u32::MAX)) as u32;
    for s in stages {
        s.robust.buffers = true;
        s.robust.window_words = words;
        s.robust.window_count = count as u32;
    }
}

/// Gives every stage of a pipeline the same robustness: they share the bindings and the state records. (A stage that asks
/// for the length of a runtime array is robust in its buffers: see `vk_shader::needs_buffer_range`.)
fn unify_robustness(stages: &mut [StageSetup]) {
    let all = stages.iter().fold(vk_shader::Robust::default(), |a, s| vk_shader::Robust { storage_table: a.storage_table || s.robust.storage_table, shared_in_buffer: a.shared_in_buffer || s.robust.shared_in_buffer, pool_excluded: a.pool_excluded.union(s.robust.pool_excluded), buffers: a.buffers || s.robust.buffers || vk_shader::needs_buffer_range(&s.words), images: a.images || s.robust.images, vertex: a.vertex || s.robust.vertex, filter_minmax: a.filter_minmax || s.robust.filter_minmax, filter_cubic: a.filter_cubic || s.robust.filter_cubic, depth_range: a.depth_range || s.robust.depth_range, fragment_rate: a.fragment_rate || s.robust.fragment_rate, uniform_storage: a.uniform_storage.union(s.robust.uniform_storage), buffered_images: a.buffered_images.union(s.robust.buffered_images), pooled_images: a.pooled_images.union(s.robust.pooled_images), pooled_tensors: a.pooled_tensors || s.robust.pooled_tensors, pool_textures_from: [a.pool_textures_from, s.robust.pool_textures_from].into_iter().filter(|&n| n > 0).min().unwrap_or(0), sampler_less_ints: a.sampler_less_ints || s.robust.sampler_less_ints, arena_buffers: a.arena_buffers || s.robust.arena_buffers, ms_once: a.ms_once || s.robust.ms_once, sparse_buffers: a.sparse_buffers || s.robust.sparse_buffers, const_pool: false, heap_lengths: a.heap_lengths.union(s.robust.heap_lengths), window_words: a.window_words.max(s.robust.window_words), window_count: a.window_count.max(s.robust.window_count) });
    for s in stages {
        s.robust = all;
    }
}

/// The module `words` with each unbounded descriptor array (`runtimeDescriptorArray`) as long as the binding of the
/// layout `sets` that it is declared for, and the declarations at mutable bindings told apart (each has a binding
/// number of its own: `vk_shader::tag_mutable_bindings`).
pub(crate) fn sized_by_layout(words: Arc<Vec<u32>>, sets: &[Arc<DescriptorSetLayout>]) -> Arc<Vec<u32>> {
    let count_of = |set: u32, binding: u32| sets.get(set as usize)?.find(binding).map(|(_, b)| b.count);
    let words = match vk_shader::size_runtime_descriptor_arrays(&words, &count_of) {
        Some(sized) => Arc::new(sized),
        None => words,
    };
    let mutable = |set: u32, binding: u32| sets.get(set as usize).and_then(|s| s.find(binding)).is_some_and(|(_, b)| b.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT);
    match vk_shader::tag_mutable_bindings(&words, &mutable) {
        Some(tagged) => Arc::new(tagged),
        None => words,
    }
}

/// How the early fragment tests of a fragment shader are made (see [`Early`]): `Some(true)` when the shader declares
/// `EarlyFragmentTests` and has effects (stores, atomic operations, a discard, a sample mask) that the tests decide and the updates
/// of depth and stencil go ahead of it, `Some(false)` when it declares `EarlyAndLateFragmentTestsAMD` and makes effects on memory
/// (`Some(true)` when it also stops fragments of its own, or sets the sample mask, which the occlusion count comes before: they are
/// updated by the early tests all the same).
/// `None`: the order WebGPU has gives the shader what it should see.
fn early_mode(info: &ShaderInfo) -> Option<bool> {
    let writes = |b: &str| info.builtins_out.iter().any(|o| o == b);
    // (A shader that exports the depth or the stencil reference replaces what the tests are made of: the hardware's order stays.)
    if writes("gl_FragStencilRefARB") {
        return None;
    }
    if info.early_fragment_tests && (info.effects || info.discards || writes("gl_SampleMask")) {
        return Some(true);
    }
    // (So does one that declares it replaces the depth, written or not: the depth tests are the late ones then, as for any shader with effects.)
    // (The late tests update what the early ones would, but for the fragments the shader stops: a discard or a sample mask does not undo
    // the update the early tests made.)
    if info.early_and_late && (info.effects || writes("gl_SampleMask")) && !writes("gl_FragDepth") && !info.depth_replacing {
        return Some(info.discards || writes("gl_SampleMask"));
    }
    None
}

/// A fragment shader that does nothing: a pipeline without one that still tests the depth bounds runs it for the test.
fn empty_fragment() -> Result<StageSetup, VkResult> {
    // OpCapability Shader; OpMemoryModel Logical GLSL450; OpEntryPoint Fragment %1 "main"; OpExecutionMode %1 OriginUpperLeft;
    // %2 = OpTypeVoid; %3 = OpTypeFunction %2; %1 = OpFunction %2 None %3; %4 = OpLabel; OpReturn; OpFunctionEnd.
    let words = vec![
        0x0723_0203, 0x0001_0000, 0, 5, 0, (2 << 16) | 17, 1, (3 << 16) | 14, 0, 1, (5 << 16) | 15, 4, 1, 0x6e69_616d, 0, (3 << 16) | 16, 1, 7,
        (2 << 16) | 19, 2, (3 << 16) | 33, 3, 2, (5 << 16) | 54, 2, 1, 0, 3, (2 << 16) | 248, 4, (1 << 16) | 253, (1 << 16) | 56,
    ];
    let info = vk_shader::analyze(&words, "main", Stage::Fragment).map_err(|e| {
        diag(&format!("analyze failed: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    Ok(StageSetup::new(Stage::Fragment, Arc::new(words), "main".to_string(), HashMap::new(), info))
}

/// # Safety
/// `s` must be a valid stage create info whose module handle is live; `layout` is the pipeline's, when it has one.
/// A module named by an identifier nothing was asked for is `VK_PIPELINE_COMPILE_REQUIRED`.
unsafe fn read_stage(dev: &Arc<Device>, s: &VkPipelineShaderStageCreateInfo, layout: Option<&PipelineLayout>, heap: Option<&mut crate::heap::Allocation>, view_from_device: bool) -> Result<StageSetup, VkResult> {
    let stage = match s.stage {
        VK_SHADER_STAGE_VERTEX_BIT => Stage::Vertex,
        VK_SHADER_STAGE_FRAGMENT_BIT => Stage::Fragment,
        VK_SHADER_STAGE_COMPUTE_BIT => Stage::Compute,
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT => Stage::TessControl,
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT => Stage::TessEval,
        VK_SHADER_STAGE_GEOMETRY_BIT => Stage::Geometry,
        VK_SHADER_STAGE_TASK_BIT_EXT => Stage::Task,
        VK_SHADER_STAGE_MESH_BIT_EXT => Stage::Mesh,
        _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
    };
    // SAFETY: a live module, a module create info chained in its place (maintenance5) or an identifier, and a NUL-terminated name.
    let (words, entry) = unsafe {
        (crate::pipeline_ext::stage_words(s)?, cstr(s.pName).to_string())
    };
    // A stage of a pipeline made with VIEW_INDEX_FROM_DEVICE_INDEX reads the index of the device where it reads the view index.
    let words = match view_from_device.then(|| vk_shader::view_index_as_device_index(&words)).flatten() {
        Some(moved) => Arc::new(moved),
        None => words,
    };
    let mut heap_source = None;
    let words = match (layout, heap) {
        // A pipeline for a descriptor heap: the stage's variables get the bindings of the plan, by the mappings the stage carries.
        (_, Some(alloc)) => {
            // SAFETY: a valid chain.
            let mappings = unsafe { crate::heap::stage_mappings(dev, s.pNext) };
            let bound = alloc.retarget(words.clone(), &mappings);
            heap_source = Some(Arc::new(HeapSource { words, mappings }));
            bound
        }
        (Some(l), None) => sized_by_layout(words, &l.sets),
        (None, None) => words,
    };
    // SAFETY: a valid specialization info.
    let spec = unsafe { read_spec(s.pSpecializationInfo) };
    let info = vk_shader::analyze_specialized(&words, &entry, stage, &spec).map_err(|e| {
        diag(&format!("analyze failed: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    Ok(StageSetup { stage, words, heap_source, entry, spec, info, pulled: false, compute_too: false, robust: vk_shader::Robust::default(), wide: false, wide_views: false, arena_windows: 0, spread: false })
}

/// The stages that were made for the descriptor heaps, bound to one plan: the variables of every stage get the bindings of the
/// plan from the mappings the stage carries (the stages of two libraries each started their own numbering). The layout of the
/// plan.
pub(crate) fn bind_to_heap(dev: &Arc<Device>, stages: &mut [StageSetup]) -> Result<Arc<PipelineLayout>, VkResult> {
    bind_to_heap_sized(dev, stages, &[])
}

/// [`bind_to_heap`] with the unbounded arrays of descriptors of `extents` (`(set, binding, count)`) as long as it says.
pub(crate) fn bind_to_heap_sized(dev: &Arc<Device>, stages: &mut [StageSetup], extents: &[(u32, u32, u32)]) -> Result<Arc<PipelineLayout>, VkResult> {
    let mut alloc = crate::heap::Allocation::with_extents(extents);
    // (The arrays a module reaches through the heaps by itself have bindings of their own: see `vk_shader::NATIVE_RESOURCE_BINDING`.)
    let mut lengths = vk_shader::HeapLengths::default();
    for &(set, binding, count) in extents {
        if set == 0 && binding >= vk_shader::NATIVE_RESOURCE_BINDING {
            lengths.insert(binding, count);
        }
    }
    for st in stages.iter_mut() {
        let Some(source) = st.heap_source.clone() else { continue };
        st.words = alloc.retarget(source.words.clone(), &source.mappings);
        st.robust.heap_lengths = lengths;
        st.info = vk_shader::analyze_heap(&st.words, &st.entry, st.stage, &st.spec, lengths).map_err(|e| {
            diag(&format!("analyze failed: {e}"));
            VK_ERROR_INVALID_SHADER_NV
        })?;
    }
    Ok(alloc.finish(dev, &stages.iter().map(|s| &s.info).collect::<Vec<_>>()))
}

// ---- groups ----

struct Merged {
    set: u32,
    binding: u32,
    count: u32,
    kind: ResourceKind,
    vis: u32,
    /// A stage asks whether texels of the image are resident (it is bound with the residency record of its view).
    sparse: bool,
}

/// Whether a binding of the layout takes the resource `kind` of a shader: a mutable binding when any type it may hold does.
pub(crate) fn compatible(kind: &ResourceKind, lb: &crate::descriptor::LayoutBinding) -> bool {
    match lb.ty {
        VK_DESCRIPTOR_TYPE_MUTABLE_EXT => lb.mutable.iter().any(|&t| compatible_type(kind, t)),
        ty => compatible_type(kind, ty),
    }
}

fn compatible_type(kind: &ResourceKind, ty: VkDescriptorType) -> bool {
    matches!(
        (kind, ty),
        (
            ResourceKind::UniformBuffer { .. },
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC | VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
        )
            | (ResourceKind::StorageBuffer { .. }, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            | (ResourceKind::Tensor { .. }, VK_DESCRIPTOR_TYPE_TENSOR_ARM)
            | (ResourceKind::SampledImage(_), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE | VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM | VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM)
            | (ResourceKind::CombinedImageSampler(_), VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            | (ResourceKind::Sampler { .. }, VK_DESCRIPTOR_TYPE_SAMPLER)
            | (ResourceKind::StorageImage(..) | ResourceKind::BufferedStorageImage(_), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            | (ResourceKind::InputAttachment { .. }, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            | (ResourceKind::UniformTexelBuffer(_), VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
            | (ResourceKind::StorageTexelBuffer(..) | ResourceKind::BufferedTexelBuffer(_), VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
    )
}

/// The sample type of a binding of `f`: a multisampled image is read by fetches, so a float one is bound as unfilterable.
fn facts_sample_type(f: &ImageFacts) -> SampleType {
    match sample_type(f.sample_type) {
        SampleType::Float if f.multisampled => SampleType::UnfilterableFloat,
        t => t,
    }
}

fn sample_type(k: SampleKind) -> SampleType {
    match k {
        SampleKind::Float => SampleType::Float,
        SampleKind::Sint => SampleType::Sint,
        SampleKind::Uint => SampleType::Uint,
        SampleKind::Depth => SampleType::Depth,
    }
}

/// The dimension of the view a binding of `f` reads. A multisampled image is read as the array of its sample layers.
fn view_dimension(f: &ImageFacts) -> ViewDimension {
    if f.multisampled {
        return ViewDimension::D2Array;
    }
    plain_view_dimension(f)
}

/// [`view_dimension`] of the image without the samples (an input attachment reads the layer of the sample being drawn).
fn plain_view_dimension(f: &ImageFacts) -> ViewDimension {
    match (f.dim, f.arrayed) {
        // 1D images are 2D textures one texel high.
        (ImageDim::D1 | ImageDim::D2, false) => ViewDimension::D2,
        (ImageDim::D1 | ImageDim::D2, true) => ViewDimension::D2Array,
        (ImageDim::D3, _) => ViewDimension::D3,
        // WebGPU does not sample integer cube maps: the shaders read the faces of one as the layers of a 2D array.
        (ImageDim::Cube, _) if integer_cube(f) => ViewDimension::D2Array,
        (ImageDim::Cube, false) => ViewDimension::Cube,
        (ImageDim::Cube, true) => ViewDimension::CubeArray,
    }
}

/// A cube map of integer texels, which the shaders read as the 2D array of its faces.
fn integer_cube(f: &ImageFacts) -> bool {
    f.dim == ImageDim::Cube && matches!(f.sample_type, SampleKind::Sint | SampleKind::Uint)
}

/// Storage textures are never cubes: a cube image is bound as the array of its faces.
fn storage_view_dimension(f: &ImageFacts) -> ViewDimension {
    match view_dimension(f) {
        ViewDimension::Cube | ViewDimension::CubeArray => ViewDimension::D2Array,
        d => d,
    }
}

fn storage_format(f: &ImageFacts) -> Option<TextureFormat> {
    let name = f.format.as_deref()?;
    TextureFormat::ALL.iter().copied().find(|t| t.as_str() == name)
}

/// The most sampler state records a pipeline has; later descriptors read the last record.
const MAX_STATE_RECORDS: usize = 128;
/// The records of a pipeline whose buffers are checked (every buffer descriptor has one).
const MAX_ROBUST_STATE_RECORDS: usize = 1024;
/// ... of a pipeline whose buffers are in the arena (one record each, and a heap holds many).
const MAX_ARENA_STATE_RECORDS: usize = 16384;

/// See [`Pipeline::bindless`].
#[derive(Clone)]
pub struct BindlessPlan {
    pub tables: Vec<vk_shader::BindlessTable>,
}

struct Groups {
    /// The tables of the descriptors read by hand (see `crate::bindless`).
    bindless: Option<Vec<vk_shader::BindlessTable>>,
    specs: Vec<GroupSpec>,
    state_group: u32,
    /// The descriptors that have a sampler state record (the record index is the position).
    arena_buffers: bool,
    state_records: Vec<(u32, u32, u32)>,
    push_banks: u32,
    reads_clock: bool,
    pair_records: Vec<vk_shader::PairState>,
    /// Per stage: the binding map for `generate`.
    maps: Vec<BindingMap>,
    sampler_pairs: Vec<vk_shader::SamplerPair>,
    element_pairs: Vec<vk_shader::ElementPair>,
}

/// The components of the WebGPU texture a color attachment of format `f` is rendered through.
fn container_components(f: TextureFormat) -> u32 {
    let n = f.as_str();
    if n.starts_with("rgba") || n.starts_with("bgra") || n.starts_with("rgb10a2") {
        4
    } else if n.starts_with("rg11b10") {
        3
    } else if n.starts_with("rg") {
        2
    } else {
        1
    }
}

/// What the fragment shader's module depends on in the pipeline's multisample state.
#[derive(Clone, Default)]
struct FragmentKnobs {
    /// Sample shading is on (the shader runs once per sample).
    per_sample: bool,
    /// The pipeline may turn alpha-to-coverage (static or dynamic) or alpha-to-one on.
    alpha_to_coverage: bool,
    alpha_to_one: bool,
    /// The shader applies alpha-to-coverage itself (see `vk_shader::BindingMap::coverage_in_shader`).
    coverage_in_shader: bool,
    /// The pipeline may turn coverage-to-color on (the fragment shader then replaces the color output the state says with the coverage).
    coverage_to_color: bool,
    /// The pipeline can draw stippled or smooth lines (the fragment shader then reads the coordinates of their quads).
    line_state: bool,
    /// The device has no `depth-clip-control` and a draw of the pipeline may leave depth unclipped (`vk_shader::DEPTH_SOFT`).
    soft_depth: bool,
    /// The components of the color target at each fragment output location.
    target_components: Vec<(u32, u32)>,
    /// The locations of the color targets whose format is a scaled one.
    scaled_targets: Vec<u32>,
    /// The locations of the color targets whose format is an integer one (and whether it is signed).
    int_targets: Vec<(u32, bool)>,
    /// The locations of the color targets whose format keeps alpha alone.
    alpha_targets: Vec<u32>,
    /// The pipeline's depth attachment, if any, has no depth aspect.
    drop_frag_depth: bool,
    /// What the fragment module reads of the attachments before the draw (see [`vk_shader::dst`]): the depth for the depth bounds
    /// test, the colors for logical and advanced blend operations; `build_groups` places the textures.
    dst: vk_shader::DstReads,
    dst_advanced: bool,
    dst_logic: bool,
    dual_in_shader: bool,
    depth_round: Option<u32>,
    /// The device has discard rectangles or exclusive scissors: every fragment shader tests those of the draw.
    discard_rects: bool,
    /// The device has the viewport swizzle or the clip space W scaling: the last pre-rasterization stage applies those of the draw's viewport.
    viewport_nv: bool,
    /// The device has fragment shading rates: the fragment shader may shade fragments of several pixels (see `vk_shader::fsr`).
    fragment_rate: bool,
    /// ... and the device has fragment density maps: the fragment shader may read the density map of the draw.
    fragment_density: bool,
    /// The pipeline can rasterize conservatively (a mode other than disabled, static or dynamic): the fragment shader then tests
    /// its pixel against the triangle from the offsets the vertex stage passes it.
    conservative: bool,
    /// The pipeline can draw a multisampled image, one sample at a time, and its fragment shader is translated to make its
    /// effects on memory once for each fragment (see [`crate::ms_gpu`]).
    ms_once: bool,
    /// The pipeline can draw a multisampled image and its fragment shader reads the mask of the samples its fragment covers: the
    /// vertex stage passes the offsets to the vertices of a triangle, from which the mask of the other samples is worked out. (A
    /// shader that runs once for each sample has the sample alone in its mask.)
    mask_in: bool,
}

/// What a fragment shader needs of the vertex records of its primitive: where they are (`records`), and the weights of the
/// fragment among the vertices (see `vk_shader::Barycentric`), each of which takes an inter-stage variable.
#[derive(Clone, Copy, Default)]
struct BaryNeeds {
    records: bool,
    perspective: bool,
    linear: bool,
    centroid: bool,
}

impl BaryNeeds {
    fn locations(self) -> u32 {
        if self.records { 1 + u32::from(self.perspective) + u32::from(self.linear) + u32::from(self.centroid) } else { 0 }
    }
}

/// Whether the locations of the last stage before the rasterizer and of the fragment shader, with every varying the emulation may add to them
/// (the clip and cull distances of an adapter without them, the primitive id, the point and line coordinates, the shading rate, what a
/// conservatively rasterized or multisampled draw is tested with, the unclipped depth, the weights among the vertices), can be more than the adapter's
/// inter-stage variables. What the emulation adds is not known here in full (it is a matter of the draw's state), so this may say so of a shader
/// that would just fit; that shader runs as a pass, which only costs time.
fn varyings_overflow(dev: &Device, stages: &[StageSetup]) -> bool {
    let Some(fragment) = stages.iter().find(|s| s.stage == Stage::Fragment) else { return false };
    let Some(last) = stages.iter().rev().find(|s| s.stage != Stage::Fragment) else { return false };
    if crate::mesh::spill_all() {
        return !fragment.info.inputs.is_empty();
    }
    let reads = |name: &str| fragment.info.builtins_in.iter().any(|b| b == name);
    let past = fragment.info.inputs.iter().chain(&last.info.outputs).map(|v| v.location + 1).max().unwrap_or(0);
    let clip = !dev.physical.has(gpu::Feature::ClipDistances) && last.info.writes_clip_distance;
    let added = 2 * u32::from(reads("gl_ClipDistance") || clip)
        + 2 * u32::from(reads("gl_CullDistance"))
        + u32::from(reads("gl_PrimitiveID"))
        + u32::from(reads("gl_PointCoord"))
        // (The line coordinates and the tag of the primitive.)
        + 2
        + 3 * u32::from(reads("gl_BaryCoordEXT") || reads("gl_BaryCoordNoPerspEXT"))
        + u32::from(reads("gl_HelperInvocation"))
        + u32::from(reads("gl_FrontFacing"))
        + u32::from(reads("gl_SampleID"));
    past + added > dev.adapter.limits().max_inter_stage_shader_variables as u32
}

/// The fragment inputs of a mesh pipeline that are read from the vertex records (see `vk_shader::Barycentric::spilled`).
struct SpillPlan {
    /// The first location read from the records: the inputs from here on.
    from: u32,
    locations: Vec<u32>,
    /// What the fragment shader reads of the records then.
    needs: BaryNeeds,
    /// The finest sampling of the spilled inputs interpolated perspective-correctly and linearly.
    sampling: (&'static str, &'static str),
}

/// The sampling (`sample`, `centroid` or none) a WebGPU interpolation attribute asks for.
fn attr_sampling(attr: &str) -> &'static str {
    if attr.contains("sample") {
        "sample"
    } else if attr.contains("centroid") {
        "centroid"
    } else {
        ""
    }
}

/// The finer of two samplings (the pixel's center, the centroid, the sample).
fn finer_sampling(a: &'static str, b: &'static str) -> &'static str {
    let rank = |s: &str| match s {
        "sample" => 2,
        "centroid" => 1,
        _ => 0,
    };
    if rank(b) > rank(a) { b } else { a }
}

/// The plan that reads the inputs (`inputs`, the `(location, interpolation)` of each) from location `from` on from the vertex records,
/// on top of what `base` needs of them already.
fn spill_from(inputs: &[(u32, String)], from: u32, base: BaryNeeds) -> SpillPlan {
    let spilled: Vec<&(u32, String)> = inputs.iter().filter(|(l, _)| *l >= from).collect();
    let mut needs = BaryNeeds { records: true, ..base };
    let mut sampling = ("", "");
    for (_, attr) in &spilled {
        if attr.contains("flat") {
            continue;
        }
        if attr.contains("linear") {
            needs.linear = true;
            sampling.1 = finer_sampling(sampling.1, attr_sampling(attr));
        } else {
            needs.perspective = true;
            sampling.0 = finer_sampling(sampling.0, attr_sampling(attr));
        }
    }
    SpillPlan { from, locations: spilled.iter().map(|(l, _)| *l).collect(), needs, sampling }
}

/// Which fragment inputs of a mesh pipeline are read from the vertex records, when the inter-stage variables (`room`) do not hold
/// the locations of the inputs (`inputs`, up to `end`) and the varyings of the emulation (`fixed` of them, and the ones for `base`
/// that the records add to): the ones from the highest location down that make it fit. `None`: they all fit.
fn spill_plan(inputs: &[(u32, String)], end: u32, room: u32, fixed: u32, base: BaryNeeds) -> Option<SpillPlan> {
    if end + fixed + base.locations() <= room {
        return None;
    }
    (0..end).rev().map(|from| spill_from(inputs, from, base)).find(|p| p.from + fixed + p.needs.locations() <= room)
}

fn build_groups(dev: &Device, layout: &PipelineLayout, stages: &[StageSetup], flip_y_stage: Option<usize>, frag: FragmentKnobs) -> Result<Groups, VkResult> {
    // Merge the resources of all stages.
    let mut merged: Vec<Merged> = Vec::new();
    let spilled = stages.iter().fold(vk_shader::StorageBlocks::default(), |a, s| a.union(s.robust.buffered_images));
    // (The elements of an array of buffered storage images or texel buffers that share a buffer: see `pooled_images`.)
    let pooled = stages.iter().fold(vk_shader::StorageBlocks::default(), |a, s| a.union(s.robust.pooled_images));
    // (The arrays of sampled textures whose elements are the layers of one texture array: see `pool_textures_from`.)
    let pool_from = stages.iter().map(|s| s.robust.pool_textures_from).filter(|&n| n > 0).min().unwrap_or(0);
    let sampler_less = stages.iter().any(|s| s.robust.sampler_less_ints);
    // A combined image sampler descriptor can be accessed through a variable for its image and another for its sampler
    // (or just one of them): the binding is then one combined entry whose texture and sampler the variables share.
    let on_combined = |set: u32, binding: u32| -> bool {
        layout.sets.get(set as usize).and_then(|l| l.find(binding)).is_some_and(|(_, lb)| lb.ty == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
    };
    let image_facts_at = |set: u32, binding: u32| -> Option<ImageFacts> {
        stages.iter().flat_map(|s| s.info.resources.iter()).find_map(|r| match &r.kind {
            ResourceKind::SampledImage(f) | ResourceKind::CombinedImageSampler(f) if r.set == set && r.binding == binding => Some(f.clone()),
            _ => None,
        })
    };
    for st in stages {
        for r in &st.info.resources {
            let combined_kind;
            let r = if on_combined(r.set, r.binding) {
                let kind = match &r.kind {
                    ResourceKind::SampledImage(f) => Some(f.clone()),
                    // (A sampler on its own: the texture of the entry has the shape the sampler's use suggests.)
                    ResourceKind::Sampler { comparison } => Some(image_facts_at(r.set, r.binding).unwrap_or(ImageFacts {
                        sample_type: if *comparison { SampleKind::Depth } else { SampleKind::Float },
                        dim: ImageDim::D2,
                        arrayed: false,
                        multisampled: false,
                        format: None,
                    })),
                    _ => None,
                };
                match kind {
                    Some(f) => {
                        combined_kind = Resource { kind: ResourceKind::CombinedImageSampler(f), ..r.clone() };
                        &combined_kind
                    }
                    None => r,
                }
            } else {
                r
            };
            // A storage image the stages bind as a buffer (see `spilled_images`) is the buffered kind in every stage.
            let spilled_kind;
            let r = if spilled.contains(r.set, r.binding) {
                match &r.kind {
                    ResourceKind::StorageImage(f, _) => {
                        spilled_kind = Resource { kind: ResourceKind::BufferedStorageImage(f.clone()), ..r.clone() };
                        &spilled_kind
                    }
                    ResourceKind::StorageTexelBuffer(f, _) => {
                        spilled_kind = Resource { kind: ResourceKind::BufferedTexelBuffer(f.clone()), ..r.clone() };
                        &spilled_kind
                    }
                    _ => r,
                }
            } else {
                r
            };
            match merged.iter_mut().find(|m| m.set == r.set && m.binding == r.binding) {
                Some(m) => {
                    m.vis |= st.visibility();
                    m.sparse |= r.sparse;
                    if std::mem::discriminant(&m.kind) != std::mem::discriminant(&r.kind) {
                        diag(&format!("set {} binding {} is declared with different types by two stages", r.set, r.binding));
                        return Err(VK_ERROR_INITIALIZATION_FAILED);
                    }
                    if let (ResourceKind::StorageBuffer { writable: a, .. }, ResourceKind::StorageBuffer { writable: b, .. }) = (&mut m.kind, &r.kind) {
                        *a |= *b;
                    }
                    if let (ResourceKind::Tensor { writable: a }, ResourceKind::Tensor { writable: b }) = (&mut m.kind, &r.kind) {
                        *a |= *b;
                    }
                    // (Stages that use a storage image differently get a layout that both fit: read and write.)
                    if let (ResourceKind::StorageImage(_, a) | ResourceKind::StorageTexelBuffer(_, a), ResourceKind::StorageImage(_, b) | ResourceKind::StorageTexelBuffer(_, b)) = (&mut m.kind, &r.kind) {
                        if *a != *b {
                            *a = StorageAccess::ReadWrite;
                        }
                    }
                }
                None => merged.push(Merged { set: r.set, binding: r.binding, count: r.count, kind: r.kind.clone(), vis: st.visibility(), sparse: r.sparse }),
            }
        }
    }
    merged.sort_by_key(|m| (m.set, m.binding));
    let mut all_vis = stages.iter().fold(0, |v, s| v | s.visibility());
    // A vertex stage that runs as a compute pass, and a geometry stage, are drawn by a vertex stage that reads the state.
    if stages.iter().any(|s| s.pulled || s.stage == Stage::Geometry) {
        all_vis |= shader_stage::VERTEX;
    }

    let max_set = merged.last().map_or(0, |m| m.set) as usize;
    // Sets are groups while the pipeline's own passes (vertex pulling, tessellation, geometry, transform feedback) have a
    // group left to bind their buffers in. A pipeline with as many sets as the device has groups, or more, shares groups:
    // the last groups hold several sets, the bindings of each after those of the one before.
    let limit = (dev.adapter.limits().max_bind_groups as usize).max(2);
    let used_sets: Vec<u32> = {
        let mut v: Vec<u32> = merged.iter().map(|m| m.set).collect();
        v.dedup();
        v
    };
    let shared = used_sets.len() >= limit || max_set >= limit;
    let n_groups = if shared { limit - 1 } else { (max_set + 1).max(1) };
    let group_of = |set: u32| -> usize {
        if shared {
            used_sets.iter().position(|&u| u == set).unwrap_or(0).min(n_groups - 1)
        } else {
            set as usize
        }
    };
    let state_group = merged.first().map_or(0, |m| group_of(m.set) as u32);
    // The tensors of a pipeline that pools them (see `pooled_tensors`) are the entries of one binding of the state group, whichever sets they
    // are in: it is read-write if any tensor is written, and seen by the stages that use any.
    let pool_tensors = stages.iter().any(|s| s.robust.pooled_tensors);
    let tensors_written = merged.iter().any(|m| matches!(m.kind, ResourceKind::Tensor { writable: true }));
    let tensors_vis = merged.iter().filter(|m| matches!(m.kind, ResourceKind::Tensor { .. })).fold(0, |v, m| v | m.vis);
    if pool_tensors && tensors_written && tensors_vis & shader_stage::VERTEX != 0 {
        diag("a pipeline that pools its tensors writes one of them in a stage, and another stage that is a vertex shader reads one: not supported");
        return Err(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    let mut tensor_slot: Option<u32> = None;

    // A robust pipeline checks every buffer access against the range of its descriptor, which its state record holds.
    let robust_buffers = stages.iter().any(|s| s.robust.buffers);
    // (One that checks the sparse buffers also asks where their memory is bound: see `vk_shader::Robust::sparse_buffers`.)
    let sparse_buffers = robust_buffers && stages.iter().any(|s| s.robust.sparse_buffers);
    // (Its buffers may have no binding at all: see `arena_buffers`.)
    let arena_buffers = stages.iter().any(|s| s.robust.arena_buffers);
    // (And its storage buffers may be spread over windows: see `use_windows`.)
    let window_count = stages.iter().map(|s| s.robust.window_count).max().unwrap_or(0);
    // (And the uniform blocks past a stage's uniform buffer budget: see `uniform_storage_cutoff`.)
    let converted = stages.iter().fold(vk_shader::StorageBlocks::default(), |a, s| a.union(s.robust.uniform_storage));
    let uniform_as_storage = |set: u32, binding: u32| robust_buffers || converted.contains(set, binding);
    // (And every access of a storage image against the image its record says is bound, or null.)
    let robust_images = stages.iter().any(|s| s.robust.images);
    // A sampler of such a pipeline may reduce, which a cube map does by hand from the 2D array of its faces.
    let cube_faces = stages.iter().any(|s| s.robust.filter_minmax);
    let mut entries: Vec<Vec<GroupEntry>> = (0..n_groups).map(|_| Vec::new()).collect();
    let mut bgl_entries: Vec<Vec<BindGroupLayoutEntry>> = (0..n_groups).map(|_| Vec::new()).collect();
    let mut next_slot = vec![0u32; n_groups];
    // The `(set, binding)` of the arrays of textures that are pooled.
    let mut pooled_textures: Vec<(u32, u32)> = Vec::new();
    let mut bindless_tables: Vec<vk_shader::BindlessTable> = Vec::new();
    let pool_excluded_all = stages.iter().fold(vk_shader::StorageBlocks::default(), |a, s| a.union(s.robust.pool_excluded));
    // (The samplers only integer textures are looked up with: see `int_only_sampler`.)
    let unbound_samplers = if sampler_less { int_only_samplers(stages) } else { Vec::new() };

    let storage_table = stages.iter().any(|s| s.robust.storage_table);
    for m in &merged {
        // (The very long arrays of storage buffers and storage images are in the arena: their descriptors are in the table of the draw.)
        if in_arena_table(&m.kind, m.count, storage_table) {
            bindless_tables.push(vk_shader::BindlessTable { set: m.set, binding: m.binding, kind: if matches!(m.kind, ResourceKind::StorageBuffer { .. }) { 'B' } else { 'I' } });
            continue;
        }
        if arena_buffers && matches!(m.kind, ResourceKind::UniformBuffer { .. } | ResourceKind::StorageBuffer { .. }) {
            continue;
        }
        if matches!(m.kind, ResourceKind::Sampler { .. }) && unbound_samplers.contains(&(m.set, m.binding)) {
            continue;
        }
        let set_layout = layout.sets.get(m.set as usize).ok_or_else(|| {
            diag(&format!("the pipeline layout has no set {} (the shader uses its binding {})", m.set, m.binding));
            VK_ERROR_INITIALIZATION_FAILED
        })?;
        let (_, lb) = set_layout.find(m.binding).ok_or_else(|| {
            diag(&format!("the layout of set {} has no binding {}", m.set, m.binding));
            VK_ERROR_INITIALIZATION_FAILED
        })?;
        if !compatible(&m.kind, lb) {
            diag(&format!("set {} binding {}: the shader's {:?} does not match descriptor type {}", m.set, m.binding, m.kind, lb.ty));
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let dynamic = matches!(lb.ty, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
        let tensor_pool = pool_tensors && matches!(m.kind, ResourceKind::Tensor { .. });
        let g = if tensor_pool { state_group as usize } else { group_of(m.set) };
        let is_pooled = m.count > 1 && matches!(m.kind, ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_)) && pooled.contains(m.set, m.binding);
        // (The shaders pool the arrays of the same lengths: see `vk_shader::Robust::pool_textures_from`.)
        // (An array read by hand binds nothing: its descriptors are in the table of the draw.)
        if by_hand(&m.kind, m.count, pool_from, pool_excluded_all, m.set, m.binding) {
            let texture = !matches!(m.kind, ResourceKind::Sampler { .. });
            if texture {
                bindless_tables.push(vk_shader::BindlessTable { set: m.set, binding: m.binding, kind: 'T' });
            }
            if matches!(m.kind, ResourceKind::Sampler { .. } | ResourceKind::CombinedImageSampler(_)) {
                bindless_tables.push(vk_shader::BindlessTable { set: m.set, binding: m.binding, kind: 'S' });
            }
            pooled_textures.push((m.set, m.binding));
            continue;
        }
        let pooled_texture = false;
        let mut pool_first: Option<GroupEntry> = None;
        for element in 0..m.count {
            // The elements of a pooled array share the slot (and the buffer) of the first.
            if let Some(first) = pool_first.as_ref().filter(|_| element > 0) {
                entries[g].push(GroupEntry { element, ..first.clone() });
                continue;
            }
            // (The tensors of a pooled pipeline have the slot of the first, which binds the pool.)
            let first_of_pool = tensor_pool && tensor_slot.is_none();
            let slot = if tensor_pool { *tensor_slot.get_or_insert(next_slot[g]) } else { next_slot[g] };
            // A combined image sampler whose immutable sampler has a Y'CbCr conversion reads the planes of the image through
            // textures of their own, next to the sampler's.
            let conversion = match &m.kind {
                ResourceKind::CombinedImageSampler(_) => lb.immutable_samplers.get(element as usize).and_then(|s| s.ycbcr.clone()),
                _ => None,
            };
            let (kind, ty, sampler): (EntryKind, BindingType, Option<SamplerBindingType>) = match &m.kind {
                ResourceKind::UniformBuffer { .. } => (
                    EntryKind::UniformBuffer,
                    // (A robust pipeline binds it as storage: the buffer may be smaller than the block.)
                    BindingType::Buffer { ty: if uniform_as_storage(m.set, m.binding) { BufferBindingType::ReadOnlyStorage } else { BufferBindingType::Uniform }, has_dynamic_offset: dynamic, min_binding_size: 0 },
                    None,
                ),
                ResourceKind::StorageBuffer { writable, .. } => (
                    EntryKind::StorageBuffer,
                    BindingType::Buffer {
                        ty: if *writable { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage },
                        has_dynamic_offset: dynamic,
                        min_binding_size: 0,
                    },
                    None,
                ),
                // A tensor is a storage block (its shape is in its state record).
                ResourceKind::Tensor { writable } => (
                    EntryKind::Tensor,
                    BindingType::Buffer { ty: if *writable { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage }, has_dynamic_offset: false, min_binding_size: 0 },
                    None,
                ),
                ResourceKind::SampledImage(f) => (
                    EntryKind::SampledImage,
                    BindingType::Texture { sample_type: facts_sample_type(f), view_dimension: view_dimension(f), multisampled: false },
                    None,
                ),
                // (One that picks the sample reads the array of the samples of the layer.)
                ResourceKind::InputAttachment { facts: f, .. } => (
                    EntryKind::InputAttachment,
                    BindingType::Texture { sample_type: facts_sample_type(f), view_dimension: view_dimension(f), multisampled: false },
                    None,
                ),
                // (The planes are read with `textureLoad`, whatever the format filters.)
                ResourceKind::CombinedImageSampler(f) if conversion.is_some() => (
                    EntryKind::CombinedImageSampler,
                    BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: view_dimension(f), multisampled: false },
                    Some(SamplerBindingType::Filtering),
                ),
                ResourceKind::CombinedImageSampler(f) => (
                    EntryKind::CombinedImageSampler,
                    BindingType::Texture { sample_type: facts_sample_type(f), view_dimension: view_dimension(f), multisampled: false },
                    // Integer textures cannot be filtered: WebGPU wants a non-filtering sampler next to them.
                    Some(match f.sample_type {
                        SampleKind::Depth => SamplerBindingType::Comparison,
                        SampleKind::Sint | SampleKind::Uint => SamplerBindingType::NonFiltering,
                        SampleKind::Float => SamplerBindingType::Filtering,
                    })
                    // (A pooled array of integer textures has none, nor has any when the stages have too many samplers: see
                    // `vk_shader::pooled_sampler` and `PoolPlan`.)
                    .filter(|_| !matches!(f.sample_type, SampleKind::Sint | SampleKind::Uint) || !(pooled_texture || sampler_less)),
                ),
                ResourceKind::Sampler { comparison } => (
                    EntryKind::Sampler,
                    BindingType::Sampler(if *comparison { SamplerBindingType::Comparison } else { SamplerBindingType::Filtering }),
                    None,
                ),
                ResourceKind::StorageImage(f, access) => {
                    let format = storage_format(f).ok_or_else(|| {
                        diag("storage image without a WebGPU-compatible format");
                        VK_ERROR_FEATURE_NOT_PRESENT
                    })?;
                    (
                        EntryKind::StorageImage,
                        BindingType::StorageTexture {
                            access: match access {
                                StorageAccess::ReadOnly => StorageTextureAccess::ReadOnly,
                                StorageAccess::WriteOnly => StorageTextureAccess::WriteOnly,
                                StorageAccess::ReadWrite => StorageTextureAccess::ReadWrite,
                            },
                            format,
                            view_dimension: storage_view_dimension(f),
                        },
                        None,
                    )
                }
                // The texels of an image used with atomics are bound as a buffer (the engine copies them there and back).
                ResourceKind::BufferedStorageImage(_) => (
                    EntryKind::BufferedStorageImage,
                    BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
                    None,
                ),
                ResourceKind::BufferedTexelBuffer(_) => (
                    EntryKind::BufferedTexelBuffer,
                    BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
                    None,
                ),
                // A texel buffer is read through its 2D mirror, never filtered.
                ResourceKind::UniformTexelBuffer(f) => (
                    EntryKind::UniformTexelBuffer,
                    BindingType::Texture {
                        sample_type: if f.sample_type == SampleKind::Float { SampleType::UnfilterableFloat } else { sample_type(f.sample_type) },
                        view_dimension: ViewDimension::D2,
                        multisampled: false,
                    },
                    None,
                ),
                ResourceKind::StorageTexelBuffer(f, access) => {
                    let format = storage_format(f).ok_or_else(|| {
                        diag("storage texel buffer without a WebGPU-compatible format");
                        VK_ERROR_FEATURE_NOT_PRESENT
                    })?;
                    (
                        EntryKind::StorageTexelBuffer,
                        BindingType::StorageTexture {
                            access: match access {
                                StorageAccess::ReadOnly => StorageTextureAccess::ReadOnly,
                                StorageAccess::WriteOnly => StorageTextureAccess::WriteOnly,
                                StorageAccess::ReadWrite => StorageTextureAccess::ReadWrite,
                            },
                            format,
                            view_dimension: ViewDimension::D2,
                        },
                        None,
                    )
                }
            };
            let ty = if tensor_pool {
                BindingType::Buffer { ty: if tensors_written { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage }, has_dynamic_offset: false, min_binding_size: 0 }
            } else {
                ty
            };
            let mut vis = if tensor_pool { tensors_vis } else { m.vis };
            if matches!(ty, BindingType::Buffer { ty: BufferBindingType::Storage, .. } | BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly | StorageTextureAccess::ReadWrite, .. }) {
                vis &= !shader_stage::VERTEX;
            }
            // (A pooled array of textures is bound as the texture array of its elements.)
            let ty = match ty {
                BindingType::Texture { sample_type, multisampled, .. } if pooled_texture => BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled },
                ty => ty,
            };
            if !tensor_pool || first_of_pool {
                bgl_entries[g].push(BindGroupLayoutEntry { binding: slot, visibility: vis, ty });
            }
            let sampler_slot = sampler.map(|s| {
                bgl_entries[g].push(BindGroupLayoutEntry { binding: slot + 1, visibility: m.vis, ty: BindingType::Sampler(s) });
                slot + 1
            });
            let writable = matches!(
                m.kind,
                ResourceKind::StorageBuffer { writable: true, .. } | ResourceKind::Tensor { writable: true } | ResourceKind::StorageTexelBuffer(_, StorageAccess::WriteOnly | StorageAccess::ReadWrite)
            );
            let plane_slots: Vec<u32> = conversion.as_ref().map_or(Vec::new(), |c| (0..c.planes.extra() as u32).map(|k| slot + 2 + k).collect());
            for &plane_slot in &plane_slots {
                let view_dimension = if let ResourceKind::CombinedImageSampler(f) = &m.kind { view_dimension(f) } else { ViewDimension::D2 };
                bgl_entries[g].push(BindGroupLayoutEntry {
                    binding: plane_slot,
                    visibility: m.vis,
                    ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension, multisampled: false },
                });
            }
            // The faces of a float cube map, next to the planes: textures of their own, read with `textureLoad`.
            let faces_slot = match &m.kind {
                ResourceKind::SampledImage(f) | ResourceKind::CombinedImageSampler(f)
                    if cube_faces && f.dim == ImageDim::Cube && matches!(f.sample_type, SampleKind::Float | SampleKind::Depth) && !f.multisampled && conversion.is_none() =>
                {
                    let faces_slot = slot + if sampler_slot.is_some() { 2 } else { 1 } + plane_slots.len() as u32;
                    // (The faces of a depth cube are compared by hand, as the depth texture the shader declares.)
                    let sample_type = if f.sample_type == SampleKind::Depth { SampleType::Depth } else { SampleType::UnfilterableFloat };
                    bgl_entries[g].push(BindGroupLayoutEntry {
                        binding: faces_slot,
                        visibility: m.vis,
                        ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled: false },
                    });
                    Some(faces_slot)
                }
                _ => None,
            };
            // The residency record of a view the shader asks about, after the faces: a buffer of the pages that are bound. (And of
            // a writable storage block of a pipeline that checks its sparse buffers: the ranges of the descriptor with memory bound.)
            let residency_slot = ((m.sparse
                && matches!(m.kind, ResourceKind::SampledImage(_) | ResourceKind::CombinedImageSampler(_) | ResourceKind::BufferedStorageImage(_) | ResourceKind::StorageImage(..) | ResourceKind::UniformTexelBuffer(_) | ResourceKind::StorageTexelBuffer(..)))
                || (sparse_buffers && matches!(m.kind, ResourceKind::StorageBuffer { writable: true, .. })))
            .then(|| {
                let at = slot + if sampler_slot.is_some() { 2 } else { 1 } + plane_slots.len() as u32 + u32::from(faces_slot.is_some());
                bgl_entries[g].push(BindGroupLayoutEntry {
                    binding: at,
                    visibility: m.vis,
                    ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 0 },
                });
                at
            });
            // The windows of a storage buffer of a pipeline with 64-bit indexing (see `use_windows`): its own slot and the ones after it, of the
            // same type. (A dynamic one keeps one binding: its offset moves at bind time.)
            let windows = if window_count > 1 && matches!(m.kind, ResourceKind::StorageBuffer { .. }) && !dynamic && !tensor_pool { window_count } else { 0 };
            for w in 1..windows {
                bgl_entries[g].push(BindGroupLayoutEntry { binding: slot + w, visibility: vis, ty });
            }
            let float_sampled = matches!(ty, BindingType::Texture { sample_type: SampleType::Float, .. });
            let nonfiltering = sampler == Some(SamplerBindingType::NonFiltering);
            let min_size = match m.kind {
                ResourceKind::StorageBuffer { size, .. } => u64::from(size).next_multiple_of(16),
                // (A robust pipeline binds uniform blocks as storage, which has no such minimum.)
                ResourceKind::UniformBuffer { size } if !uniform_as_storage(m.set, m.binding) => u64::from(size).next_multiple_of(16),
                ResourceKind::Tensor { .. } => 16,
                _ => 0,
            };
            let faces = match &m.kind {
                ResourceKind::SampledImage(f) | ResourceKind::CombinedImageSampler(f) => integer_cube(f),
                _ => false,
            };
            let ycbcr = conversion.map(|c| (c, plane_slots.clone()));
            let sample_array = matches!(&m.kind, ResourceKind::InputAttachment { facts, .. } if facts.multisampled);
            let entry = GroupEntry { set: m.set, binding: m.binding, element, slot, sampler_slot, kind, dynamic, writable, float_sampled, nonfiltering, faces, min_size, ycbcr, cube_faces: faces_slot, residency: residency_slot, sample_array, pooled: is_pooled || pooled_texture || tensor_pool, windows };
            if is_pooled || pooled_texture {
                pool_first = Some(entry.clone());
            }
            entries[g].push(entry);
            if tensor_pool && !first_of_pool {
                continue;
            }
            next_slot[g] += if sampler_slot.is_some() { 2 } else { 1 } + plane_slots.len() as u32 + u32::from(faces_slot.is_some()) + u32::from(residency_slot.is_some()) + windows.saturating_sub(1);
            if next_slot[g] >= VK_ARENA_BINDING {
                return Err(VK_ERROR_TOO_MANY_OBJECTS);
            }
        }
    }

    // Sampled and combined images have a sampler state record after the state header, and so do the input attachments (the views of
    // formats whose texture has another channel order read through its swizzle).
    let mut state_records: Vec<(u32, u32, u32)> = Vec::new();
    let record_limit = if arena_buffers || !pooled.is_empty() || pool_tensors {
        // (An array of images in one buffer: every element has a record, and an array is as long as the set. So has every tensor of a
        // pool, two of them: an array of tensors updated after binding is as long as the set too, see `tensor::MAX_DESCRIPTORS`.)
        MAX_ARENA_STATE_RECORDS
    } else if robust_buffers || !converted.is_empty() || robust_images || pool_from > 0 {
        // (The elements of a pooled array each have a record: the layer an element is in picks it.)
        MAX_ROBUST_STATE_RECORDS
    } else {
        MAX_STATE_RECORDS
    };
    for m in &merged {
        // A pooled tensor has its shape's record and, after it, the record of the word of the pool its bytes start at (the same key twice).
        if pool_tensors && matches!(m.kind, ResourceKind::Tensor { .. }) {
            if state_records.len() + 2 * m.count as usize > record_limit {
                diag(&format!("set {} binding {}: the pipeline's tensors need more state records than it has", m.set, m.binding));
                return Err(VK_ERROR_TOO_MANY_OBJECTS);
            }
            state_records.extend((0..m.count).flat_map(|element| [(m.set, m.binding, element); 2]));
            continue;
        }
        if matches!(
            m.kind,
            ResourceKind::SampledImage(_)
                | ResourceKind::CombinedImageSampler(_)
                | ResourceKind::Tensor { .. }
                | ResourceKind::UniformTexelBuffer(_)
                | ResourceKind::StorageTexelBuffer(..)
                | ResourceKind::BufferedStorageImage(_)
                | ResourceKind::BufferedTexelBuffer(_)
                | ResourceKind::InputAttachment { .. }
        ) || (robust_buffers && matches!(m.kind, ResourceKind::UniformBuffer { .. } | ResourceKind::StorageBuffer { .. }))
            || (matches!(m.kind, ResourceKind::UniformBuffer { .. }) && uniform_as_storage(m.set, m.binding))
            || (robust_images && matches!(m.kind, ResourceKind::StorageImage(..)))
            || matches!(&m.kind, ResourceKind::StorageImage(f, _) if f.multisampled)
        {
            // (Those in the table of the draw have no records.)
            if m.count < BINDLESS_ALWAYS_FROM && !in_arena_table(&m.kind, m.count, storage_table) {
                state_records.extend((0..m.count).map(|element| (m.set, m.binding, element)).take(record_limit - state_records.len().min(record_limit)));
            }
        }
    }
    // A texture sampled with several samplers (separate images and samplers, or a sampler array paired with one image)
    // has a record for each pair: the record of the texture alone holds the first sampler's state.
    let mut sampler_pairs: Vec<vk_shader::SamplerPair> = Vec::new();
    for p in stages.iter().flat_map(|s| s.info.sampler_pairs.iter()) {
        if !sampler_pairs.contains(p) {
            sampler_pairs.push(*p);
        }
    }
    let count_of = |(set, binding): (u32, u32)| merged.iter().find(|m| m.set == set && m.binding == binding).map_or(1, |m| m.count);
    // The pairs by array element, as the shaders pair them.
    let mut element_pairs: Vec<vk_shader::ElementPair> = Vec::new();
    for e in stages.iter().flat_map(|s| s.info.element_pairs.iter()) {
        if !element_pairs.contains(e) {
            element_pairs.push(*e);
        }
    }
    let mut pair_records: Vec<vk_shader::PairState> = Vec::new();
    // The elements of a pooled array of textures are the layers of one texture array, and the lookup of an element reads the record that
    // many after the one the pair names (see `smp_record`): a texture array sampled with the elements of a sampler array (a sampler picked
    // at run time among several, a heap's) has a run of records for each sampler element, one for each texture element, that element's
    // view with that sampler.
    // (A sampler bound for other lookups that an image read by hand is looked up with has a table too.)
    let bound_samplers = sampler_pairs.iter().filter(|p| pooled_textures.contains(&p.texture)).map(|p| p.sampler).chain(stages.iter().flat_map(|s| s.info.bindless_samplers.iter().copied()));
    for (set, binding) in bound_samplers.collect::<Vec<_>>() {
        let table = vk_shader::BindlessTable { set, binding, kind: 'S' };
        if !bindless_tables.contains(&table) {
            bindless_tables.push(table);
        }
    }
    for p in sampler_pairs.iter().filter(|p| !pooled_textures.contains(&p.texture)) {
        let (textures, samplers) = (count_of(p.texture), count_of(p.sampler));
        if samplers <= textures && sampler_pairs.iter().filter(|q| q.texture == p.texture).count() < 2 {
            continue;
        }
        for element in 0..textures.max(samplers) {
            if state_records.len() + pair_records.len() >= record_limit {
                break;
            }
            pair_records.push(vk_shader::PairState {
                texture: (p.texture.0, p.texture.1, if textures > 1 { element } else { 0 }),
                sampler: (p.sampler.0, p.sampler.1, if samplers > 1 { element } else { 0 }),
                state: (state_records.len() + pair_records.len()) as u32,
            });
        }
    }
    // The pairs by array element. The first sampler a texture element is sampled with gives the state of the texture's own record
    // (`Exec::sampler_record`), whichever element of its sampler binding that is (three images with two samplers, the sampler of
    // the image `i` being the sampler `i % 2`); the others have a record each (the pooled arrays' runs are above).
    for (i, e) in element_pairs.iter().enumerate() {
        let first = !element_pairs[..i].iter().any(|q| q.texture == e.texture && (q.sampler.0, q.sampler.1) == (e.sampler.0, e.sampler.1));
        let recorded = pair_records.iter().any(|r| r.texture == e.texture && r.sampler == e.sampler);
        if first || recorded || pooled_textures.contains(&(e.texture.0, e.texture.1)) || state_records.len() + pair_records.len() >= record_limit {
            continue;
        }
        pair_records.push(vk_shader::PairState { texture: e.texture, sampler: e.sampler, state: (state_records.len() + pair_records.len()) as u32 });
    }
    let records = state_records.len() + pair_records.len();
    let push_banks = stages.iter().map(|s| s.info.push_banks).max().unwrap_or(0);
    let reads_clock = stages.iter().any(|s| s.info.clock);
    let state_bytes = state_buffer_bytes(records, push_banks);

    // The state buffer: read-only storage with a dynamic offset, after every other binding of its group.
    bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
        binding: VK_STATE_BINDING,
        visibility: all_vis,
        ty: BindingType::Buffer {
            ty: BufferBindingType::ReadOnlyStorage,
            has_dynamic_offset: true,
            // (The banks after the first follow the records: a shader that reads one needs the buffer to reach it.)
            min_binding_size: if push_banks == 0 {
                STATE_BYTES as u64 + SAMPLER_STATE_BYTES as u64 * records as u64
            } else {
                vk_shader::push_bank_offset(records as u32, push_banks) as u64 + vk_shader::PUSH_CONSTANT_BYTES as u64
            },
        },
    });

    // The textures of the destination reads of the fragment shader, after the descriptors' (within the stage's budget of sampled
    // textures: the depth first, then the colors by location).
    let mut dst_reads = vk_shader::DstReads::default();
    let mut dst_entries: Vec<DstEntry> = Vec::new();
    if !frag.dst.is_empty() {
        let used = bgl_entries.iter().flatten().filter(|e| matches!(e.ty, BindingType::Texture { .. }) && e.visibility & shader_stage::FRAGMENT != 0).count();
        let mut room = (dev.adapter.limits().max_sampled_textures_per_shader_stage as usize).saturating_sub(used);
        let mut binding = next_slot[state_group as usize];
        // (The targets of a subpass with more attachments than a pass has targets are drawn group by group: the copy of the target
        // at a place of the group is bound for the draw of that group, so the attachments of different groups share a texture.)
        let width = target_width(dev) as u32;
        let wanted: Vec<(SampleType, Option<u32>)> = frag
            .dst
            .depth
            .iter()
            .map(|_| (SampleType::Depth, None))
            .chain(frag.dst.stencil.iter().map(|_| (SampleType::Uint, None)))
            .chain(frag.dst.colors.iter().map(|c| {
                let sample_type = match c.kind {
                    vk_shader::SampleKind::Uint => SampleType::Uint,
                    vk_shader::SampleKind::Sint => SampleType::Sint,
                    _ => SampleType::UnfilterableFloat,
                };
                (sample_type, Some(c.location % width))
            }))
            .collect();
        // The binding of each wanted texture (none: the stage has no room for it).
        let mut placed: Vec<(SampleType, Option<u32>, u32)> = Vec::new();
        for (sample_type, location) in wanted {
            if placed.iter().any(|&(t, l, _)| t == sample_type && l == location) || room == 0 {
                continue;
            }
            room -= 1;
            bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
                binding,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2, multisampled: false },
            });
            // (The stencil is the one texture of unsigned integers that no color output owns.)
            let stencil = location.is_none() && sample_type == SampleType::Uint;
            dst_entries.push(DstEntry { slot: binding, location, tile: None, stencil });
            placed.push((sample_type, location, binding));
            binding += 1;
        }
        let find = |sample_type: SampleType, location: Option<u32>| placed.iter().find(|&&(t, l, _)| t == sample_type && l == location).map(|&(_, _, b)| (state_group, b));
        dst_reads.depth = frag.dst.depth.and(find(SampleType::Depth, None));
        dst_reads.stencil = frag.dst.stencil.and(find(SampleType::Uint, None));
        // (A module without the textures it tests against has no test to make.)
        dst_reads.early = frag.dst.early && (dst_reads.depth.is_some() || dst_reads.stencil.is_some());
        for c in &frag.dst.colors {
            let sample_type = match c.kind {
                vk_shader::SampleKind::Uint => SampleType::Uint,
                vk_shader::SampleKind::Sint => SampleType::Sint,
                _ => SampleType::UnfilterableFloat,
            };
            if let Some(texture) = find(sample_type, Some(c.location % width)) {
                dst_reads.colors.push(vk_shader::DstColor { texture, ..c.clone() });
            }
        }
    }

    // The copies of the attachments the fragment shader reads as tile images (`VK_EXT_shader_tile_image`), after the destination
    // reads' textures: a 2D array of the layers of the samples of an attachment each. A read with no room for its texture reads the
    // null texture.
    // (And, for the coverage after the depth and stencil tests, the depth and the stencil the draw tests: see `DstReads::post_depth`.)
    let mut tile_reads: Vec<vk_shader::TileReadFact> = stages.iter().find(|s| s.stage == Stage::Fragment).map(|s| s.info.tile.reads.clone()).unwrap_or_default();
    for t in frag.dst.tile.iter().filter(|_| frag.dst.post_depth) {
        if !tile_reads.iter().any(|r| r.target == t.target) {
            tile_reads.push(vk_shader::TileReadFact { target: t.target, kind: t.kind });
        }
    }
    dst_reads.post_depth = frag.dst.post_depth;
    if !tile_reads.is_empty() {
        let used = bgl_entries.iter().flatten().filter(|e| matches!(e.ty, BindingType::Texture { .. }) && e.visibility & shader_stage::FRAGMENT != 0).count();
        let mut room = (dev.adapter.limits().max_sampled_textures_per_shader_stage as usize).saturating_sub(used);
        let mut binding = next_slot[state_group as usize] + dst_entries.len() as u32;
        for r in &tile_reads {
            if room == 0 {
                break;
            }
            room -= 1;
            let sample_type = match r.target {
                vk_shader::TileTarget::Depth => SampleType::Depth,
                vk_shader::TileTarget::Stencil => SampleType::Uint,
                vk_shader::TileTarget::Color(_) => match r.kind {
                    vk_shader::SampleKind::Uint => SampleType::Uint,
                    vk_shader::SampleKind::Sint => SampleType::Sint,
                    _ => SampleType::UnfilterableFloat,
                },
            };
            bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
                binding,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled: false },
            });
            dst_entries.push(DstEntry { slot: binding, location: None, tile: Some(r.target), stencil: false });
            dst_reads.tile.push(vk_shader::TileTexture { target: r.target, texture: (state_group, binding), kind: r.kind });
            binding += 1;
        }
    }

    // The texture of the shading rate attachment (the fragment shader's), after the destination reads' (a null texture is bound
    // when the draw has no attachment). It needs a sampled texture of the stage's budget.
    let mut rate_slot = None;
    if frag.fragment_rate && stages.iter().any(|s| s.stage == Stage::Fragment) {
        let used = bgl_entries.iter().flatten().filter(|e| matches!(e.ty, BindingType::Texture { .. }) && e.visibility & shader_stage::FRAGMENT != 0).count();
        if (dev.adapter.limits().max_sampled_textures_per_shader_stage as usize) > used {
            let binding = next_slot[state_group as usize] + dst_entries.len() as u32;
            bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
                binding,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture { sample_type: SampleType::Uint, view_dimension: ViewDimension::D2, multisampled: false },
            });
            rate_slot = Some(binding);
        }
    }
    // ... and the one of the fragment density map (a float texture: its density is read as a float).
    let mut density_slot = None;
    if frag.fragment_density && stages.iter().any(|s| s.stage == Stage::Fragment) {
        let used = bgl_entries.iter().flatten().filter(|e| matches!(e.ty, BindingType::Texture { .. }) && e.visibility & shader_stage::FRAGMENT != 0).count();
        if (dev.adapter.limits().max_sampled_textures_per_shader_stage as usize) > used {
            let binding = next_slot[state_group as usize] + dst_entries.len() as u32 + u32::from(rate_slot.is_some());
            bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
                binding,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2, multisampled: false },
            });
            density_slot = Some(binding);
        }
    }

    // The device address arena (shaders that dereference addresses): writable storage, so not for the vertex stage (a
    // vertex stage that uses it runs as a compute pass).
    let with_arena = arena_buffers || stages.iter().any(|s| s.info.bda);
    let arena_windows = stages.iter().map(|s| s.arena_windows).max().unwrap_or(0).max(1);
    // (The storage images of the table of the draw are written through it.)
    let arena_writable = stages.iter().any(|s| s.info.bda_writes)
        || (arena_buffers && merged.iter().any(|m| matches!(m.kind, ResourceKind::StorageBuffer { writable: true, .. })))
        || merged.iter().any(|m| in_arena_table(&m.kind, m.count, storage_table));
    if with_arena {
        // Writable only when a stage stores through an address (then not for the vertex stage, which such a stage
        // runs as a compute pass instead): else read-only, which every stage sees.
        let used = stages.iter().filter(|s| arena_buffers || s.info.bda).fold(0, |v, s| v | s.visibility());
        for n in 0..arena_windows {
            bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
                binding: if n == 0 { VK_ARENA_BINDING } else { vk_shader::VK_ARENA_MORE_BINDING + n - 1 },
                visibility: if arena_writable { used & !shader_stage::VERTEX } else { used },
                ty: BindingType::Buffer {
                    ty: if arena_writable { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage },
                    has_dynamic_offset: false,
                    min_binding_size: 0,
                },
            });
        }
    }

    // The fault buffer of the device (shaders that can abort): writable storage, so not for the vertex stage (which runs as a
    // compute pass when it stores).
    let with_abort = stages.iter().any(|s| s.info.abort);
    if with_abort {
        let used = stages.iter().filter(|s| s.info.abort).fold(0, |v, s| v | s.visibility());
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding: VK_ABORT_BINDING,
            visibility: used & !shader_stage::VERTEX,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        });
    }

    // The lock of the 64-bit atomic operations: writable storage, like the fault buffer.
    let with_locks = stages.iter().any(|s| s.info.locks);
    let lock_by_address = vk_shader::lock_by_address(stages.iter().map(|s| &s.info));
    if with_locks {
        let used = stages.iter().filter(|s| s.info.locks).fold(0, |v, s| v | s.visibility());
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding: VK_LOCKS_BINDING,
            visibility: used & !shader_stage::VERTEX,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        });
    }

    // (The workgroup memory of a compute shader with more of it than a workgroup of the adapter has.)
    let with_workgroup = stages.iter().any(|s| s.stage == Stage::Compute && s.robust.shared_in_buffer);
    if with_workgroup {
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding: vk_shader::VK_WORKGROUP_BINDING,
            visibility: shader_stage::COMPUTE,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        });
    }

    // The constant pools of the stages (the words of their long constant arrays): read-only storage, a binding for each stage.
    let mut consts: Vec<(u32, BufferId)> = Vec::new();
    for s in stages.iter().filter(|s| !s.info.const_pool.is_empty()) {
        let binding = vk_shader::consts_binding(s.stage);
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding,
            visibility: s.visibility(),
            ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 0 },
        });
        consts.push((binding, dev.const_buffer(&s.info.const_pool)));
    }

    // The records of the fragments of multisampled draws (the fragment shader's): writable storage, if the stage has a binding to spare.
    let mut with_ms = frag.ms_once && stages.iter().any(|s| s.stage == Stage::Fragment && s.info.ms_once);
    if with_ms {
        let used = bgl_entries.iter().flatten().filter(|e| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage | BufferBindingType::ReadOnlyStorage, .. }) && e.visibility & shader_stage::FRAGMENT != 0).count();
        with_ms = used + 2 <= dev.adapter.limits().max_storage_buffers_per_shader_stage as usize;
    }
    if with_ms {
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding: VK_MS_BINDING,
            visibility: shader_stage::FRAGMENT,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        });
    }

    // The draw block: the push constants of bank 0 and the draw parameters, which change from draw to draw, in a binding of their own
    // (read-only storage with a dynamic offset, in the state buffer) so that a draw writes them alone and the rest of its state record
    // is the one before (see `Exec::place_state`). A pipeline whose stages have no storage buffer or dynamic buffer to spare for it
    // (beside the buffers of a stage that runs over a draw's vertices) keeps them in the record.
    let draw_bytes = if crate::descriptor::draw_block_on() {
        let push = stages.iter().map(|s| s.info.push_constant_bytes).chain(layout.push_ranges.iter().map(|r| r.offset + r.size)).max().unwrap_or(0);
        let bytes = u64::from(vk_shader::DRAW_HEADER_BYTES + push.min(vk_shader::PUSH_CONSTANT_BYTES).next_multiple_of(16));
        let limits = dev.adapter.limits();
        let storage = |e: &&BindGroupLayoutEntry| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage | BufferBindingType::ReadOnlyStorage, .. });
        let dynamic = bgl_entries.iter().flatten().filter(storage).filter(|e| matches!(e.ty, BindingType::Buffer { has_dynamic_offset: true, .. })).count() as u64;
        let per_stage = stages.iter().map(|s| bgl_entries.iter().flatten().filter(storage).filter(|e| e.visibility & s.visibility() != 0).count() as u64).max().unwrap_or(0);
        // (The buffers of the passes the stages run in: the most a stage of each kind binds of its own. A vertex stage that runs as a
        // compute pass, alone or before a tessellation or geometry pass, binds its parameters, the index buffer, the records it writes,
        // the arena and as many vertex buffers as `tessellation::pull_slots` leaves room for: all the stage has, so a pass that pulls
        // its vertices has no room for the draw block on a device with few storage buffers.)
        let pulls = stages.iter().any(|s| matches!(s.stage, Stage::TessControl | Stage::TessEval | Stage::Geometry) || (s.stage == Stage::Vertex && (stores(&s.info) || s.info.subgroups)));
        let own_buffers = if stages.iter().any(|s| matches!(s.stage, Stage::Mesh | Stage::Task)) {
            PASS_STAGE_BUFFERS as u64
        } else if pulls {
            4 + crate::tessellation::pull_slots(limits) as u64
        } else {
            u64::from(crate::instance::CAPTURE_STORAGE)
        };
        let room = dynamic < limits.max_dynamic_storage_buffers_per_pipeline_layout
            // (The tables of the arrays read by hand are added below.)
            && per_stage + 1 + own_buffers + 2 * u64::from(!bindless_tables.is_empty()) <= limits.max_storage_buffers_per_shader_stage;
        if room { bytes } else { 0 }
    } else {
        0
    };
    if draw_bytes > 0 {
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding: vk_shader::VK_DRAW_BINDING,
            visibility: all_vis,
            ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: true, min_binding_size: draw_bytes },
        });
    }

    if !bindless_tables.is_empty() {
        for (binding, number) in [(vk_shader::VK_BINDLESS_TABLE_BINDING, 0), (vk_shader::VK_BINDLESS_TEXEL_BINDING, 1)] {
            bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
                binding,
                visibility: all_vis,
                ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 },
            });
            entries[state_group as usize].push(GroupEntry {
                set: crate::bindless::BINDLESS_SET,
                binding: number,
                element: 0,
                slot: binding,
                sampler_slot: None,
                kind: EntryKind::Bindless,
                dynamic: false,
                writable: false,
                float_sampled: false,
                nonfiltering: false,
                faces: false,
                min_size: 0,
                ycbcr: None,
                cube_faces: None,
                residency: None,
                sample_array: false,
                windows: 0,
                pooled: false,
            });
        }
    }

    // The invocation counter of the pipeline statistics queries (see `crate::exact_count`): writable storage for the fragment stage, on
    // every pipeline with a fragment shader, if the stage has a storage buffer to spare (else the invocations of the pipeline's draws
    // are not counted, and a query says so).
    let with_count = stages.iter().any(|s| s.stage == Stage::Fragment) && {
        let used = bgl_entries.iter().flatten().filter(|e| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage | BufferBindingType::ReadOnlyStorage, .. }) && e.visibility & shader_stage::FRAGMENT != 0).count();
        used < dev.adapter.limits().max_storage_buffers_per_shader_stage as usize
    };
    if with_count {
        bgl_entries[state_group as usize].push(BindGroupLayoutEntry {
            binding: vk_shader::VK_COUNT_BINDING,
            visibility: shader_stage::FRAGMENT,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        });
    }

    // The draws of a pipeline run no compute stage: the stages ahead of the rasterizer that run as compute passes bind groups of
    // their own (see `descriptor::stage_groups`), and WebGPU counts every entry visible to the compute stage against its limits.
    // (A dynamic buffer that no stage of the draw sees stays visible to the compute stage: on Dawn over lavapipe, the offsets of
    // a group with such a binding are not those of its other dynamic buffers.)
    if !stages.iter().any(|s| s.stage == Stage::Compute) {
        for e in bgl_entries.iter_mut().flatten() {
            let dynamic = matches!(e.ty, BindingType::Buffer { has_dynamic_offset: true, .. });
            if !dynamic || e.visibility & !shader_stage::COMPUTE != 0 {
                e.visibility &= !shader_stage::COMPUTE;
            }
        }
    }

    let mut specs = Vec::new();
    for g in 0..n_groups {
        bgl_entries[g].sort_by_key(|e| e.binding);
        let desc = BindGroupLayoutDesc { entries: std::mem::take(&mut bgl_entries[g]) };
        let entries = std::mem::take(&mut entries[g]);
        let layout_id = dev.intern_group(&desc, &entries);
        let bgl: BindGroupLayoutRef = dev.cache.bind_group_layout(&dev.adapter, &desc);
        specs.push(GroupSpec { arena_windows, with_workgroup: with_workgroup && g as u32 == state_group, group: g as u32, bgl, desc, layout_id, entries, with_state: g as u32 == state_group, with_arena: with_arena && g as u32 == state_group, arena_writable, with_abort: with_abort && g as u32 == state_group, with_locks: with_locks && g as u32 == state_group, consts: if g as u32 == state_group { consts.clone() } else { Vec::new() }, with_ms: with_ms && g as u32 == state_group, with_count: with_count && g as u32 == state_group, state_bytes, draw_bytes: if g as u32 == state_group { draw_bytes } else { 0 }, dst: if g as u32 == state_group { dst_entries.clone() } else { Vec::new() }, rate: rate_slot.filter(|_| g as u32 == state_group), density: density_slot.filter(|_| g as u32 == state_group) });
    }

    // Binding maps for the generator.
    let mut maps = Vec::new();
    // Vulkan takes a fragment input's interpolation from the fragment shader alone.
    // (A fragment shader that runs once per sample takes them at the sample: see `vk_shader::sample_rate_interpolation`.)
    let fragment_stage = stages.iter().find(|s| s.stage == Stage::Fragment);
    let sample_rate = frag.per_sample || fragment_stage.is_some_and(|f| f.info.builtins_in.iter().any(|b| b == "gl_SampleID" || b == "gl_SamplePosition"));
    let frag_interpolation: Vec<(u32, String)> = fragment_stage
        .map(|s| s.info.input_interpolation.iter().map(|(l, a)| (*l, if sample_rate { vk_shader::sample_rate_interpolation(a) } else { a.clone() })).collect())
        .unwrap_or_default();
    // (A fragment input may have fewer components than the output of the stage before the rasterizer: see `vk_shader::wider_outputs`.)
    let wider_inputs: Vec<(u32, u32)> =
        fragment_stage.zip(flip_y_stage.and_then(|i| stages.get(i))).map(|(f, last)| vk_shader::wider_outputs(&f.info, &last.info)).unwrap_or_default();
    // The fragment shader reads clip and cull distances through varyings after the highest location the stages use.
    let fragment = stages.iter().find(|s| s.stage == Stage::Fragment);
    let past_io = stages.iter().flat_map(|s| s.info.inputs.iter().chain(&s.info.outputs)).map(|v| v.location + 1).max().unwrap_or(0);
    let reads = |name: &str| fragment.is_some_and(|f| f.info.builtins_in.iter().any(|b| b == name));
    // The builtins a fragment shader takes as inputs count with the locations against the limit of inter-stage variables: the sample
    // mask (the shading rate and the helper invocations read it), the facing and the sample index. The varyings of the emulation find
    // room after them.
    let room = (dev.adapter.limits().max_inter_stage_shader_variables as u32)
        .saturating_sub(u32::from(frag.fragment_rate || reads("gl_HelperInvocation")) + u32::from(reads("gl_FrontFacing")) + u32::from(reads("gl_SampleID")));
    // What a fragment shader reads of its primitive's vertices (see below).
    let bary_needs = BaryNeeds {
        records: fragment.is_some_and(|f| !f.info.per_vertex_inputs.is_empty()) || reads("gl_BaryCoordEXT") || reads("gl_BaryCoordNoPerspEXT"),
        perspective: reads("gl_BaryCoordEXT"),
        linear: reads("gl_BaryCoordNoPerspEXT"),
        centroid: reads("_w_bary_centroid"),
    };
    // A mesh shader writes up to `maxMeshOutputComponents / 4` locations, which can be more than the device has inter-stage variables:
    // the fragment inputs from the first location that does not fit on are read from the vertex records (`vk_shader::Barycentric::spilled`),
    // and only the locations the fragment shader reads come before the emulation's varyings (the other outputs are in the records only).
    let mut mesh_spill = None;
    let mut past_io = past_io;
    // (An adapter without clip distances: the fragment stage tests them.)
    let clip_by_discard = !dev.physical.has(gpu::Feature::ClipDistances) && flip_y_stage.and_then(|i| stages.get(i)).is_some_and(|s| s.info.writes_clip_distance);
    // (So can the outputs of any other last stage with what the emulation adds to them: such a stage runs as a pass, see `varyings_overflow`.)
    if let Some(f) = fragment.filter(|_| flip_y_stage.and_then(|i| stages.get(i)).is_some_and(|s| s.stage == Stage::Mesh || ((s.pulled || s.stage == Stage::Geometry) && varyings_overflow(dev, stages)))) {
        let inputs: Vec<(u32, String)> = frag_interpolation.iter().filter(|(l, _)| !f.info.per_vertex_inputs.contains(l)).cloned().collect();
        let fixed = 2 * u32::from(reads("gl_ClipDistance") || clip_by_discard) + 2 * u32::from(reads("gl_CullDistance")) + u32::from(reads("gl_PrimitiveID")) + u32::from(reads("gl_PointCoord")) + u32::from(frag.line_state) + u32::from(frag.fragment_rate) + 4 * u32::from(frag.conservative || frag.mask_in) + u32::from(with_ms) + 2 * u32::from(frag.soft_depth);
        past_io = inputs.iter().map(|(l, _)| l + 1).max().unwrap_or(0);
        mesh_spill = if crate::mesh::spill_all() && !inputs.is_empty() { Some(spill_from(&inputs, 0, bary_needs)) } else { spill_plan(&inputs, past_io, room, fixed, bary_needs) };
        if let Some(p) = &mesh_spill {
            past_io = p.from;
        }
    }
    let clip_varying = (reads("gl_ClipDistance") || clip_by_discard).then_some(past_io);
    let cull_varying = reads("gl_CullDistance").then_some(past_io + 2 * u32::from(clip_varying.is_some()));
    let after_distances = past_io + 2 * u32::from(clip_varying.is_some()) + 2 * u32::from(cull_varying.is_some());
    let primitive_varying = reads("gl_PrimitiveID").then_some(after_distances);
    let point_coord_varying = reads("gl_PointCoord").then_some(after_distances + u32::from(primitive_varying.is_some()));
    // The line coordinates, when the interface has a location left for them.
    let line_varying = (frag.line_state && fragment.is_some())
        .then_some(after_distances + u32::from(primitive_varying.is_some()) + u32::from(point_coord_varying.is_some()))
        .filter(|&l| l < room);
    // A fragment shader that reads its primitive's vertices (`pervertexEXT` inputs, barycentric coordinates) finds their
    // records through three more varyings: where they are, and the weights of the fragment among them.
    let needs = mesh_spill.as_ref().map_or(bary_needs, |p| p.needs);
    let barycentric = match fragment {
        Some(f) if needs.records => {
            let records = after_distances + u32::from(primitive_varying.is_some()) + u32::from(point_coord_varying.is_some()) + u32::from(line_varying.is_some());
            let perspective = needs.perspective.then_some(records + 1);
            let linear = needs.linear.then_some(records + 1 + u32::from(perspective.is_some()));
            let centroid = needs.centroid.then_some(linear.or(perspective).unwrap_or(records) + 1);
            let past = centroid.or(linear).or(perspective).unwrap_or(records) + 1;
            if past > room {
                diag("the barycentric coordinates need more inter-stage variables than the device has");
                return Err(VK_ERROR_FEATURE_NOT_PRESENT);
            }
            Some(vk_shader::Barycentric {
                records,
                perspective,
                linear,
                centroid,
                sampling: {
                    let at = |s: &'static str| if sample_rate && s.is_empty() { "sample" } else { s };
                    let (p, l) = f.info.barycentric_sampling;
                    let (sp, sl) = mesh_spill.as_ref().map_or(("", ""), |m| m.sampling);
                    (at(finer_sampling(p, sp)), at(finer_sampling(l, sl)))
                },
                buffer: (crate::descriptor::extra_group_index(&specs), vk_shader::extra::CACHE_OUT),
                locations: f.info.per_vertex_inputs.clone(),
                spilled: mesh_spill.as_ref().map_or_else(Vec::new, |m| m.locations.clone()),
                words: Vec::new(),
            })
        }
        _ => None,
    };
    // The primitive's shading rate (written by the last stage before the rasterizer) goes to the fragment shader through a flat
    // varying after the others.
    let after_barycentric = barycentric.as_ref().map_or(after_distances + u32::from(primitive_varying.is_some()) + u32::from(point_coord_varying.is_some()) + u32::from(line_varying.is_some()), |b| b.centroid.or(b.linear).or(b.perspective).unwrap_or(b.records) + 1);
    let rate_varying = (frag.fragment_rate && fragment.is_some())
        .then_some(after_barycentric)
        .filter(|&l| l < room)
        .filter(|_| flip_y_stage.and_then(|i| stages.get(i)).is_some_and(|s| matches!(s.stage, Stage::Vertex | Stage::TessEval | Stage::Geometry | Stage::Mesh) && s.info.builtins_out.iter().any(|b| b == "gl_PrimitiveShadingRateEXT")));
    // The offsets to the vertices of a triangle that a conservatively rasterized pixel is tested against (two locations, and two
    // more for the vertices themselves, which the pixel of every pass of a multisampled draw is tested against alike) after the
    // others (a pipeline with tessellation passes none: its evaluation shader is the vertex stage of the draws).
    let conservative_varying = ((frag.conservative || frag.mask_in) && fragment.is_some() && !stages.iter().any(|s| s.stage == Stage::TessEval))
        .then_some(after_barycentric + u32::from(rate_varying.is_some()))
        .filter(|&l| l + 4 <= room);
    // The tag of the primitive that tells the fragments of the samples of a pixel apart: a flat location after the others.
    let ms_tag_varying = with_ms
        .then_some(after_barycentric + u32::from(rate_varying.is_some()) + 4 * u32::from(conservative_varying.is_some()))
        .filter(|&l| l < room);
    // The depth of a draw that is not clipped on a device whose hardware has no such thing: two more locations.
    let soft_depth_varying = frag
        .soft_depth
        .then_some(after_barycentric + u32::from(rate_varying.is_some()) + 4 * u32::from(conservative_varying.is_some()) + u32::from(ms_tag_varying.is_some()))
        .filter(|&l| l + 2 <= room);
    for (si, st) in stages.iter().enumerate() {
        let mut map = BindingMap {
            entries: Vec::new(),
            vk_state: Some((state_group, VK_STATE_BINDING)),
            vk_draw: (draw_bytes > 0).then_some((state_group, vk_shader::VK_DRAW_BINDING)),
            flip_y: flip_y_stage == Some(si),
            viewport_nv: frag.viewport_nv && flip_y_stage == Some(si),
            state_records: records as u32,
            pairs: pair_records.clone(),
            output_interpolation: if matches!(st.stage, Stage::Vertex | Stage::TessEval | Stage::Geometry | Stage::Mesh) { frag_interpolation.clone() } else { Vec::new() },
            input_components: if st.stage == Stage::Fragment { wider_inputs.clone() } else { Vec::new() },
            clip_distance_varying: clip_varying,
            clip_by_discard,
            cull_distance_varying: cull_varying,
            primitive_id_varying: primitive_varying,
            barycentric: barycentric.clone(),
            point_coord_varying,
            line_varying,
            conservative: conservative_varying,
            ms_cache: (st.stage == Stage::Fragment && st.info.ms_once).then_some((state_group, VK_MS_BINDING)).filter(|_| ms_tag_varying.is_some()),
            ms_tag_varying,
            soft_depth_varying: soft_depth_varying.filter(|_| flip_y_stage == Some(si) || st.stage == Stage::Fragment),
            bindless: (!bindless_tables.is_empty()).then(|| vk_shader::BindlessMap { group: state_group, tables: bindless_tables.clone() }),
            per_sample: frag.per_sample && st.stage == Stage::Fragment,
            alpha_to_coverage: frag.alpha_to_coverage && st.stage == Stage::Fragment,
            alpha_to_one: frag.alpha_to_one && st.stage == Stage::Fragment,
            coverage_to_color: frag.coverage_to_color && st.stage == Stage::Fragment,
            coverage_in_shader: frag.coverage_in_shader && st.stage == Stage::Fragment,
            target_components: if st.stage == Stage::Fragment { frag.target_components.clone() } else { Vec::new() },
            scaled_targets: if st.stage == Stage::Fragment { frag.scaled_targets.clone() } else { Vec::new() },
            int_targets: if st.stage == Stage::Fragment { frag.int_targets.clone() } else { Vec::new() },
            alpha_targets: if st.stage == Stage::Fragment { frag.alpha_targets.clone() } else { Vec::new() },
            output_slots: None,
            dropped_outputs: Vec::new(),
            drop_frag_depth: frag.drop_frag_depth && st.stage == Stage::Fragment,
            depth_map: false,
            robust: st.robust,
            bda: (arena_buffers || st.info.bda).then_some((state_group, VK_ARENA_BINDING)),
            bda_writable: arena_writable,
            bda_windows: if arena_windows > 1 { (arena_windows, (dev.bda_arena_limit() / 4) as u32) } else { (0, 0) },
            abort: st.info.abort.then_some((state_group, VK_ABORT_BINDING)),
            locks: st.info.locks.then_some((state_group, VK_LOCKS_BINDING)),
            workgroup_memory: (st.stage == Stage::Compute && st.robust.shared_in_buffer).then_some((state_group, vk_shader::VK_WORKGROUP_BINDING)),
            consts: (!st.info.const_pool.is_empty()).then(|| (state_group, vk_shader::consts_binding(st.stage))),
            lock_by_address,
            dst: if st.stage == Stage::Fragment { dst_reads.clone() } else { Default::default() },
            dst_advanced: frag.dst_advanced && st.stage == Stage::Fragment,
            dst_logic: frag.dst_logic && st.stage == Stage::Fragment,
            dual_in_shader: frag.dual_in_shader && st.stage == Stage::Fragment,
            depth_round: frag.depth_round.filter(|_| st.stage == Stage::Fragment),
            discard_rects: frag.discard_rects && st.stage == Stage::Fragment,
            fsr: match st.stage {
                Stage::Fragment if frag.fragment_rate => Some(vk_shader::FragmentRate { primitive_varying: rate_varying, attachment: rate_slot.map(|b| (state_group, b)), density: density_slot.map(|b| (state_group, b)) }),
                _ if flip_y_stage == Some(si) && rate_varying.is_some() => Some(vk_shader::FragmentRate { primitive_varying: rate_varying, attachment: None, density: None }),
                _ => None,
            },
            count_output: None,
            count_invocations: None,
        };
        for r in &st.info.resources {
            let merged_writable = merged.iter().find(|m| m.set == r.set && m.binding == r.binding).is_some_and(|m| matches!(m.kind, ResourceKind::StorageBuffer { writable: true, .. } | ResourceKind::Tensor { writable: true }));
            let merged_access = merged.iter().find(|m| m.set == r.set && m.binding == r.binding).and_then(|m| stage_access(&m.kind));
            if arena_buffers && matches!(r.kind, ResourceKind::UniformBuffer { .. } | ResourceKind::StorageBuffer { .. }) {
                // (No binding: the record of each element says where its words are in the arena.)
                for element in 0..r.count.max(1) {
                    map.entries.push(BindingEntry {
                        set: r.set,
                        binding: r.binding,
                        element,
                        group: state_group,
                        resource: 0,
                        sampler: None,
                        read_only: !merged_writable,
                        access: None,
                        state: state_records.iter().position(|&s| s == (r.set, r.binding, element)).map(|i| i as u32),
                        ycbcr: None,
                        faces: None,
                        residency: None,
                        windows: 0,
                    });
                }
                continue;
            }
            let pooled_tensor = pool_tensors && matches!(r.kind, ResourceKind::Tensor { .. });
            let group = if pooled_tensor { state_group as usize } else { group_of(r.set) };
            for e in specs[group].entries.iter().filter(|e| e.set == r.set && e.binding == r.binding) {
                // (The image and the sampler variable of a combined image sampler binding share its entry.)
                if map.entries.iter().any(|x| x.set == r.set && x.binding == r.binding && x.element == e.element) {
                    continue;
                }
                map.entries.push(BindingEntry {
                    set: r.set,
                    binding: r.binding,
                    element: e.element,
                    group: group as u32,
                    resource: e.slot,
                    sampler: e.sampler_slot,
                    // (The pool is read-only or not for all its tensors.)
                    read_only: if pooled_tensor { !tensors_written } else { !merged_writable },
                    access: merged_access.filter(|a| Some(*a) != stage_access(&r.kind)),
                    state: state_records.iter().position(|&s| s == (r.set, r.binding, e.element)).map(|i| i as u32),
                    ycbcr: e.ycbcr.clone(),
                    faces: e.cube_faces,
                    residency: e.residency,
                    windows: e.windows,
                });
            }
        }
        maps.push(map);
    }
    let bindless = (!bindless_tables.is_empty()).then_some(bindless_tables);
    Ok(Groups { bindless, specs, state_group, arena_buffers, state_records, push_banks, reads_clock, pair_records, maps, sampler_pairs, element_pairs })
}

fn module_for(dev: &Device, st: &StageSetup, map: &BindingMap, label: &str) -> Result<ModuleRef, VkResult> {
    let m = vk_shader::generate(&st.words, &st.entry, st.stage, &st.spec, map).map_err(|e| {
        diag(&format!("generate failed for {label}: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    debug_assert_eq!(m.entry_point, ENTRY_POINT);
    crate::pipeline_ext::note_wgsl(st.stage, label, &m.wgsl);
    // (The hash names the module among those of one label: every compute module is "vk compute".)
    let hash = m.wgsl.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
        eprintln!("vk-core: ---- WGSL of {label} {hash:016x}\n{}\nvk-core: ---- end", m.wgsl);
    }
    // (A file `<dir>/<label with underscores>_<hash>.wgsl`, or else `<dir>/<label with underscores>.wgsl`, in the directory
    // VK_TWILIGHT_WGSL_OVERRIDE names stands in for the module: the generated text, edited by hand, to find what a back end's
    // compiler does to it.)
    let wgsl = std::env::var_os("VK_TWILIGHT_WGSL_OVERRIDE")
        .and_then(|dir| {
            let name = label.replace(' ', "_");
            let dir = std::path::Path::new(&dir);
            std::fs::read_to_string(dir.join(format!("{name}_{hash:016x}.wgsl"))).or_else(|_| std::fs::read_to_string(dir.join(format!("{name}.wgsl")))).ok()
        })
        .unwrap_or(m.wgsl);
    Ok(dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: label.to_string(), wgsl }))
}

/// Whether the pipeline a create info describes finds its descriptors in the heaps (`VK_EXT_descriptor_heap`).
///
/// # Safety
/// `chain` must be a valid `pNext` chain.
unsafe fn for_heap(chain: *const std::ffi::c_void, flags: VkPipelineCreateFlags) -> bool {
    // SAFETY: a valid chain.
    let flags = unsafe { crate::pipeline_ext::flags_of(flags, chain) };
    flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT != 0
}

// ---- compute ----

impl Pipeline {
    /// # Safety
    /// `ci` must be a valid create info whose handles are live.
    pub unsafe fn new_compute(dev: &Arc<Device>, ci: &VkComputePipelineCreateInfo) -> Result<Arc<Pipeline>, VkResult> {
        // SAFETY: valid create info.
        let (layout, mut stage) = if unsafe { for_heap(ci.pNext, ci.flags) } {
            let mut alloc = crate::heap::Allocation::default();
            let stage = unsafe { read_stage(dev, &ci.stage, None, Some(&mut alloc), false)? };
            (alloc.finish(dev, &[&stage.info]), stage)
        } else {
            let layout = unsafe { PipelineLayout::arc_from_vk(ci.layout) };
            let stage = unsafe { read_stage(dev, &ci.stage, Some(&layout), None, false)? };
            (layout, stage)
        };
        // SAFETY: valid chains.
        stage.robust = unsafe { robustness(dev, &[ci.stage.pNext, ci.pNext]) };
        // SAFETY: a valid chain.
        stage.wide = unsafe { crate::pipeline_ext::flags_of(ci.flags, ci.pNext) } & VK_PIPELINE_CREATE_2_64_BIT_INDEXING_BIT_EXT != 0;
        Self::build_compute(dev, layout, stage)
    }

    /// The compute pipeline of `stage` in `layout`.
    pub(crate) fn build_compute(dev: &Arc<Device>, layout: Arc<PipelineLayout>, mut stage: StageSetup) -> Result<Arc<Pipeline>, VkResult> {
        let wide_source = (needs_wide_source(dev, std::slice::from_ref(&stage))).then(|| WideSource::Compute(layout.clone(), stage.clone()));
        let arena_source = (wide_source.is_none() && keeps_arena_source(std::slice::from_ref(&stage))).then(|| stage.clone());
        if stage.stage != Stage::Compute {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let sparse = sparse_check(dev, std::slice::from_ref(&stage), None);
        let aliased = alias_check(std::slice::from_ref(&stage), None);
        let formats = format_variants(std::slice::from_ref(&stage), None);
        let arrays = heap_arrays(&layout, std::slice::from_ref(&stage), None);
        // (The length of a storage block's runtime array is exact only for a stage that reads the descriptor's range from its record.)
        stage.robust.buffers |= vk_shader::needs_buffer_range(&stage.words);
        stage.robust.uniform_storage = uniform_storage_blocks(dev, std::slice::from_ref(&stage));
        stage.robust.buffered_images = spilled_images(dev, std::slice::from_ref(&stage));
        stage.robust.pooled_images = pooled_images(dev, std::slice::from_ref(&stage));
        stage.robust.pooled_tensors = pooled_tensors(dev, std::slice::from_ref(&stage));
        stage.robust.pool_excluded = pool_excluded(&layout);
        let plan = pool_plan(dev, std::slice::from_ref(&stage));
        (stage.robust.pool_textures_from, stage.robust.sampler_less_ints) = (plan.from, plan.sampler_less);
        use_storage_table(dev, &layout, std::slice::from_mut(&mut stage));
        // (A shader with more workgroup memory than a workgroup of the adapter has keeps it in a buffer; emulated subgroups take some of
        // the workgroup's memory too.)
        let emulated = if stage.info.subgroups && !dev.physical.has(gpu::Feature::Subgroups) {
            vk_shader::emulated_subgroup_workgroup_bytes(stage.info.workgroup_size.iter().map(|&n| u64::from(n.max(1))).product())
        } else {
            0
        };
        let workgroup_over = u64::from(stage.info.workgroup_bytes) + emulated > dev.adapter.limits().max_compute_workgroup_storage_size as u64;
        stage.robust.shared_in_buffer = workgroup_over;
        if stage.robust.arena_buffers || arena_buffers(dev, &layout, std::slice::from_ref(&stage)) {
            use_arena_buffers(std::slice::from_mut(&mut stage));
        }
        use_windows(dev, &layout, std::slice::from_mut(&mut stage));
        let stages = [stage];
        let local = stages[0].info.workgroup_size.iter().map(|&n| u64::from(n.max(1))).product();
        let groups = build_groups(dev, &layout, &stages, None, FragmentKnobs::default())?;
        let module = module_for(dev, &stages[0], &groups.maps[0], "vk compute")?;
        let workgroup_memory = if workgroup_over { stages[0].info.workgroup_bytes } else { 0 };
        let bgls: Vec<BindGroupLayoutRef> = groups.specs.iter().map(|g| g.bgl.clone()).collect();
        let pl = dev.cache.pipeline_layout(&dev.adapter, &bgls);
        let desc = ComputePipelineDesc {
            label: "vk compute pipeline".into(),
            layout: PipelineLayoutId(0),
            compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() },
        };
        let p = dev.cache.compute_pipeline(&dev.adapter, &desc, &pl, &module);
        let arena_source = arena_source.filter(|_| groups.arena_buffers).map(|s| WideSource::Compute(layout.clone(), s));
        Ok(Arc::new(Pipeline {
            wide_source,
            wide_made: Default::default(),
            arena_source,
            arena_made: Default::default(),
            dev: dev.clone(),
            id: dev.next_id(),
            layout,
            bind_point: VK_PIPELINE_BIND_POINT_COMPUTE,
            groups: groups.specs,
            state_group: groups.state_group,
            arena_buffers: groups.arena_buffers,
            reads_addresses: stages[0].info.bda,
            state_records: groups.state_records,
            push_banks: groups.push_banks,
            reads_clock: groups.reads_clock,
            pair_records: groups.pair_records,
            bindless: groups.bindless.map(|tables| BindlessPlan { tables }),
            sampler_pairs: groups.sampler_pairs,
            element_pairs: groups.element_pairs,
            kind: Kind::Compute(p, local),
            plain_lookups: has_plain_lookups(&module),
            compute_module: Some(module),
            alt: Mutex::new(HashMap::new()),
            plain_made: Default::default(),
            sparse,
            aliased: aliased.filter(|_| !groups.arena_buffers),
            formats,
            heap_arrays: arrays,
            workgroup_memory,
        }))
    }
}

impl Pipeline {
    /// The pipeline of the data graph `graph` in `layout`: it has no WebGPU objects, a dispatch runs the graph on the host.
    pub(crate) fn data_graph(dev: &Arc<Device>, layout: Arc<PipelineLayout>, graph: Arc<crate::datagraph::DataGraph>) -> Arc<Pipeline> {
        Arc::new(Pipeline {
            wide_source: None,
            wide_made: Default::default(),
            arena_source: None,
            arena_made: Default::default(),
            dev: dev.clone(),
            id: dev.next_id(),
            layout,
            bind_point: VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM,
            groups: Vec::new(),
            state_group: 0,
            arena_buffers: false,
            reads_addresses: false,
            state_records: Vec::new(),
            push_banks: 0,
            reads_clock: false,
            pair_records: Vec::new(),
            bindless: None,
            sampler_pairs: Vec::new(),
            element_pairs: Vec::new(),
            kind: Kind::DataGraph(graph),
            compute_module: None,
            alt: Mutex::new(HashMap::new()),
            plain_lookups: false,
            plain_made: Default::default(),
            sparse: None,
            aliased: None,
            formats: None,
            heap_arrays: None,
            workgroup_memory: 0,
        })
    }
}

// ---- graphics state translation ----

/// How a shader accesses the storage image or texel buffer of `kind`.
fn stage_access(kind: &ResourceKind) -> Option<StorageAccess> {
    match kind {
        ResourceKind::StorageImage(_, a) | ResourceKind::StorageTexelBuffer(_, a) => Some(*a),
        _ => None,
    }
}

/// Whether a shader writes buffers or images (not allowed in WebGPU's vertex stage).
fn stores(info: &ShaderInfo) -> bool {
    // (A device address may be written through: the stage reaches the arena as a writable storage buffer.)
    info.bda_writes
        || info.abort
        || info.locks
        || info.resources.iter().any(|r| match &r.kind {
        // (A very long array of storage buffers is in the arena, which is writable when any stage writes it.)
        ResourceKind::StorageBuffer { writable, .. } => *writable || r.count >= BINDLESS_ALWAYS_FROM,
        // (An array of storage images is always bound as a writable buffer: see `spilled_images`.)
        ResourceKind::StorageImage(_, a) | ResourceKind::StorageTexelBuffer(_, a) => *a != StorageAccess::ReadOnly || r.count > 1,
        ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_) => true,
        _ => false,
    })
}

fn blend_factor(f: VkBlendFactor) -> BlendFactor {
    match f {
        VK_BLEND_FACTOR_ZERO => BlendFactor::Zero,
        VK_BLEND_FACTOR_ONE => BlendFactor::One,
        VK_BLEND_FACTOR_SRC_COLOR => BlendFactor::Src,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR => BlendFactor::OneMinusSrc,
        VK_BLEND_FACTOR_DST_COLOR => BlendFactor::Dst,
        VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR => BlendFactor::OneMinusDst,
        VK_BLEND_FACTOR_SRC_ALPHA => BlendFactor::SrcAlpha,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA => BlendFactor::OneMinusSrcAlpha,
        VK_BLEND_FACTOR_DST_ALPHA => BlendFactor::DstAlpha,
        VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA => BlendFactor::OneMinusDstAlpha,
        // WebGPU has one blend constant (all four channels); CONSTANT_ALPHA is approximated by it.
        VK_BLEND_FACTOR_CONSTANT_COLOR | VK_BLEND_FACTOR_CONSTANT_ALPHA => BlendFactor::Constant,
        VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR | VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA => BlendFactor::OneMinusConstant,
        VK_BLEND_FACTOR_SRC_ALPHA_SATURATE => BlendFactor::SrcAlphaSaturated,
        VK_BLEND_FACTOR_SRC1_COLOR => BlendFactor::Src1,
        VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR => BlendFactor::OneMinusSrc1,
        VK_BLEND_FACTOR_SRC1_ALPHA => BlendFactor::Src1Alpha,
        VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA => BlendFactor::OneMinusSrc1Alpha,
        _ => BlendFactor::One,
    }
}

pub(crate) fn blend_component(op: VkBlendOp, src: VkBlendFactor, dst: VkBlendFactor) -> BlendComponent {
    let operation = match op {
        VK_BLEND_OP_ADD => BlendOperation::Add,
        VK_BLEND_OP_SUBTRACT => BlendOperation::Subtract,
        VK_BLEND_OP_REVERSE_SUBTRACT => BlendOperation::ReverseSubtract,
        VK_BLEND_OP_MIN => BlendOperation::Min,
        VK_BLEND_OP_MAX => BlendOperation::Max,
        _ => BlendOperation::Add,
    };
    // Vulkan ignores the factors of min and max; WebGPU requires them to be One.
    if matches!(operation, BlendOperation::Min | BlendOperation::Max) {
        return BlendComponent { operation, src_factor: BlendFactor::One, dst_factor: BlendFactor::One };
    }
    BlendComponent { operation, src_factor: blend_factor(src), dst_factor: blend_factor(dst) }
}

fn stencil_op(op: VkStencilOp) -> StencilOperation {
    match op {
        VK_STENCIL_OP_ZERO => StencilOperation::Zero,
        VK_STENCIL_OP_REPLACE => StencilOperation::Replace,
        VK_STENCIL_OP_INCREMENT_AND_CLAMP => StencilOperation::IncrementClamp,
        VK_STENCIL_OP_DECREMENT_AND_CLAMP => StencilOperation::DecrementClamp,
        VK_STENCIL_OP_INVERT => StencilOperation::Invert,
        VK_STENCIL_OP_INCREMENT_AND_WRAP => StencilOperation::IncrementWrap,
        VK_STENCIL_OP_DECREMENT_AND_WRAP => StencilOperation::DecrementWrap,
        _ => StencilOperation::Keep,
    }
}

fn stencil_face(s: &VkStencilOpState) -> StencilFaceState {
    StencilFaceState {
        compare: compare_function(s.compareOp),
        fail_op: stencil_op(s.failOp),
        depth_fail_op: stencil_op(s.depthFailOp),
        pass_op: stencil_op(s.passOp),
    }
}

/// The stencil face state of a `vkCmdSetStencilOp`.
pub fn stencil_state(fail: VkStencilOp, pass: VkStencilOp, depth_fail: VkStencilOp, compare: VkCompareOp) -> StencilFaceState {
    stencil_face(&VkStencilOpState { failOp: fail, passOp: pass, depthFailOp: depth_fail, compareOp: compare, compareMask: 0, writeMask: 0, reference: 0 })
}

/// The WebGPU cull mode of `flags`. Both faces culled is `None` here, as WebGPU cannot express it: triangles are
/// not drawn then (see [`Graphics::static_cull_both`]), other primitives are not culled.
pub fn cull_mode_of(flags: VkCullModeFlags) -> CullMode {
    match flags {
        VK_CULL_MODE_FRONT_BIT => CullMode::Front,
        VK_CULL_MODE_BACK_BIT => CullMode::Back,
        _ => CullMode::None,
    }
}

/// The WebGPU topology of a dynamic primitive topology (triangle fans are only supported in pipelines).
pub fn dynamic_topology(t: VkPrimitiveTopology) -> Option<PrimitiveTopology> {
    topology(t).ok().filter(|(_, fan)| !fan).map(|(t, _)| t)
}

/// The WebGPU compare function of a Vulkan one.
pub fn compare_op(op: VkCompareOp) -> gpu::CompareFunction {
    compare_function(op)
}

fn topology(t: VkPrimitiveTopology) -> Result<(PrimitiveTopology, bool), VkResult> {
    Ok(match t {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => (PrimitiveTopology::PointList, false),
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST => (PrimitiveTopology::LineList, false),
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => (PrimitiveTopology::LineStrip, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => (PrimitiveTopology::TriangleList, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => (PrimitiveTopology::TriangleStrip, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => (PrimitiveTopology::TriangleList, true),
        // Adjacency without a geometry shader: the draw is pulled and made of the vertices that are not adjacent.
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => (PrimitiveTopology::LineList, false),
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => (PrimitiveTopology::LineStrip, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => (PrimitiveTopology::TriangleList, false),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => (PrimitiveTopology::TriangleStrip, false),
        _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
    })
}

/// The attachments a graphics pipeline renders to.
#[derive(Clone, Debug)]
pub struct Targets {
    pub colors: Vec<Option<FormatInfo>>,
    pub depth: Option<FormatInfo>,
    pub samples: u32,
    /// Without attachments, `colors` is the one that WebGPU wants a pass to have (see [`dummy_format`]); nothing writes it.
    pub dummy: bool,
    /// The fragment output location of each color attachment (`VkRenderingAttachmentLocationInfo`; `VK_ATTACHMENT_UNUSED`:
    /// none). Empty is the identity mapping. WebGPU's target `n` is the output at location `n`, so a pipeline's targets
    /// and the pass's attachments are laid out by location.
    pub locations: Vec<u32>,
    /// The attachments are the ones a custom resolve writes (`VK_EXT_custom_resolve`): the pipeline draws once for each pixel
    /// of single-sampled attachments, whatever samples its multisample state names.
    pub custom_resolve: bool,
    /// The aspects of `depth` that are not attached (`VK_FORMAT_UNDEFINED` for the depth or the stencil format of a pipeline, or an
    /// aspect a dynamic rendering does not attach): their tests and writes do nothing, whatever the image holds.
    pub unused_aspects: VkImageAspectFlags,
}

/// The color targets of one WebGPU pass. A subpass with more color attachments is drawn in groups of them: every draw is
/// made once for each group (in a pass of its own, the draws of the groups after the first leave depth and stencil as
/// they found them), with the fragment outputs of the group's attachments.
pub fn target_width(dev: &Device) -> usize {
    // (Whatever the formats are: the largest takes 16 bytes of a sample.)
    let limits = dev.adapter.limits();
    (limits.max_color_attachments as usize).min(limits.max_color_attachment_bytes_per_sample as usize / 16).max(1)
}

/// The format of the attachment a render pass without attachments gets (WebGPU passes need one).
pub fn dummy_format() -> FormatInfo {
    formats::format_info(VK_FORMAT_R8_UNORM).expect("R8_UNORM is in the format table")
}

impl Targets {
    pub(crate) fn new(colors: Vec<Option<FormatInfo>>, depth: Option<FormatInfo>, samples: u32) -> Targets {
        if colors.iter().all(Option::is_none) && depth.is_none() {
            // (The dummy attachment has the sample count the pipeline rasterizes with.)
            return Targets { colors: vec![Some(dummy_format())], depth: None, samples, dummy: true, locations: Vec::new(), custom_resolve: false, unused_aspects: 0 };
        }
        Targets { colors, depth, samples, dummy: false, locations: Vec::new(), custom_resolve: false, unused_aspects: 0 }
    }

    /// These targets with the aspects `unused` of the depth/stencil attachment not attached (see [`Targets::unused_aspects`]).
    pub(crate) fn with_unused_aspects(mut self, unused: VkImageAspectFlags) -> Targets {
        self.unused_aspects = unused;
        self
    }

    /// Whether the depth/stencil attachment has a depth aspect to test and write.
    pub(crate) fn has_depth(&self) -> bool {
        self.depth.is_some_and(|d| d.gpu.has_depth()) && self.unused_aspects & VK_IMAGE_ASPECT_DEPTH_BIT == 0
    }

    /// Whether the depth/stencil attachment has a stencil aspect to test and write.
    pub(crate) fn has_stencil(&self) -> bool {
        self.depth.is_some_and(|d| d.gpu.has_stencil()) && self.unused_aspects & VK_IMAGE_ASPECT_STENCIL_BIT == 0
    }

    /// These targets as the ones of a custom resolve (see [`Targets::custom_resolve`]).
    pub(crate) fn for_custom_resolve(mut self) -> Targets {
        self.custom_resolve = true;
        self.samples = 1;
        self
    }

    /// These targets with the attachments at `locations` (see [`Targets::locations`]); the identity is stored as empty.
    pub(crate) fn with_locations(mut self, locations: &[u32]) -> Targets {
        let identity = locations.iter().enumerate().all(|(i, &l)| l == i as u32);
        if !self.dummy && !identity {
            self.locations = locations.to_vec();
        }
        self
    }

    /// The format of the color attachment at each target slot, and the depth / stencil one.
    pub(crate) fn by_slot(&self) -> (Vec<Option<TextureFormat>>, Option<TextureFormat>) {
        let slots = (0..self.colors.len()).filter_map(|i| self.slot(i)).map(|s| s + 1).max().unwrap_or(0);
        let mut colors = vec![None; slots];
        for (i, f) in self.colors.iter().enumerate() {
            if let (Some(f), Some(slot)) = (f, self.slot(i)) {
                colors[slot] = Some(f.gpu);
            }
        }
        (colors, self.depth.map(|d| d.gpu))
    }

    /// The target slot (fragment output location) color attachment `i` is written through; `None`: it is not written.
    pub(crate) fn slot(&self, i: usize) -> Option<usize> {
        Targets::slot_in(&self.locations, i)
    }

    /// [`Targets::slot`] for the attachment locations `locations` (empty: the identity).
    pub(crate) fn slot_in(locations: &[u32], i: usize) -> Option<usize> {
        match locations.get(i) {
            Some(&l) if l == VK_ATTACHMENT_UNUSED => None,
            Some(&l) => Some(l as usize),
            None => Some(i),
        }
    }
}

/// The attachments a create info renders to (`None`: it states none, as a library without the output interface).
///
/// # Safety
/// `ci` must be a valid create info.
pub(crate) unsafe fn targets_of(ci: &VkGraphicsPipelineCreateInfo) -> Result<Option<Targets>, VkResult> {
    if !ci.renderPass.is_null() {
        // SAFETY: a live render pass handle.
        let rp = unsafe { crate::renderpass::RenderPass::from_vk(ci.renderPass) };
        let s = ci.subpass as usize;
        if s >= rp.subpasses.len() {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        // SAFETY: an optional valid state structure.
        let rasterized = unsafe { ci.pMultisampleState.as_ref() }.map_or(1, |m| m.rasterizationSamples as u32);
        let (colors, depth) = (rp.color_formats(s), rp.depth_format(s));
        // A subpass without attachments rasterizes with the samples the pipeline says.
        let samples = if colors.iter().all(Option::is_none) && depth.is_none() { rasterized } else { rp.samples(s) };
        let targets = Targets::new(colors, depth, samples);
        return Ok(Some(if rp.subpasses[s].custom_resolve { targets.for_custom_resolve() } else { targets }));
    }
    // Dynamic rendering: the formats come from the pNext chain.
    // SAFETY: a valid chain.
    let Some(r) = (unsafe { crate::util::find::<VkPipelineRenderingCreateInfo>(ci.pNext) }) else {
        // Neither a render pass nor a rendering info: no attachments (a pipeline that discards the primitives needs none).
        // SAFETY: an optional valid state structure.
        let samples = unsafe { ci.pMultisampleState.as_ref() }.map_or(1, |m| m.rasterizationSamples as u32);
        return Ok(Some(Targets::new(Vec::new(), None, samples)));
    };
    // A pipeline of the custom resolve of a rendering states the formats of the resolve attachments it writes.
    // SAFETY: a valid chain.
    let resolving = unsafe { crate::util::find::<VkCustomResolveCreateInfoEXT>(ci.pNext) }.filter(|c| c.customResolve != 0);
    let (color_formats, depth_format, stencil_format) = match resolving {
        // SAFETY: valid counts.
        Some(c) => (unsafe { slice(c.pColorAttachmentFormats, c.colorAttachmentCount) }, c.depthAttachmentFormat, c.stencilAttachmentFormat),
        // SAFETY: valid counts.
        None => (unsafe { slice(r.pColorAttachmentFormats, r.colorAttachmentCount) }, r.depthAttachmentFormat, r.stencilAttachmentFormat),
    };
    let colors = color_formats.iter().map(|&f| if f == VK_FORMAT_UNDEFINED { None } else { formats::format_info(f) }).collect();
    let depth = [depth_format, stencil_format].into_iter().find(|&f| f != VK_FORMAT_UNDEFINED).and_then(formats::format_info);
    // SAFETY: an optional valid state structure.
    let samples = unsafe { ci.pMultisampleState.as_ref() }.map_or(1, |m| m.rasterizationSamples as u32);
    let unused = [(depth_format, VK_IMAGE_ASPECT_DEPTH_BIT), (stencil_format, VK_IMAGE_ASPECT_STENCIL_BIT)].into_iter().filter(|&(f, _)| f == VK_FORMAT_UNDEFINED).fold(0, |m, (_, aspect)| m | aspect);
    let targets = Targets::new(colors, depth, samples).with_unused_aspects(unused);
    let targets = if resolving.is_some() { targets.for_custom_resolve() } else { targets };
    // SAFETY: a valid chain; valid count.
    let locations = unsafe { crate::util::find::<VkRenderingAttachmentLocationInfo>(ci.pNext) }.map(|l| unsafe { slice(l.pColorAttachmentLocations, l.colorAttachmentCount) });
    Ok(Some(match locations {
        Some(l) => targets.with_locations(l),
        None => targets,
    }))
}

/// Leaves out of `ci` the states past the rasterizer when it discards the primitives (and not through a dynamic state): the
/// application may pass any pointer for them.
///
/// # Safety
/// `ci.pRasterizationState` must be null or valid.
pub(crate) unsafe fn without_discarded_states(ci: &mut VkGraphicsPipelineCreateInfo, dynamic: &DynamicFlags) {
    // SAFETY: an optional valid state structure.
    if !dynamic.rasterizer_discard_enable && unsafe { ci.pRasterizationState.as_ref() }.is_some_and(|r| r.rasterizerDiscardEnable != 0) {
        ci.pViewportState = std::ptr::null();
        ci.pMultisampleState = std::ptr::null();
        ci.pDepthStencilState = std::ptr::null();
        ci.pColorBlendState = std::ptr::null();
    }
}

/// `ci` without the states it does not state: those of the library parts `own` leaves out (whatever pointers it carries), and those
/// past the rasterizer when it discards the primitives (see [`without_discarded_states`]).
///
/// # Safety
/// `ci.pRasterizationState` must be null or valid, when `own` includes the pre-rasterization shaders.
pub(crate) unsafe fn stated_info(ci: &VkGraphicsPipelineCreateInfo, own: VkGraphicsPipelineLibraryFlagsEXT, dynamic: &DynamicFlags) -> VkGraphicsPipelineCreateInfo {
    let mut masked = *ci;
    if own & VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT == 0 {
        masked.pVertexInputState = std::ptr::null();
        masked.pInputAssemblyState = std::ptr::null();
    }
    if own & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT == 0 {
        masked.pViewportState = std::ptr::null();
        masked.pRasterizationState = std::ptr::null();
        masked.pTessellationState = std::ptr::null();
    }
    if own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT == 0 {
        masked.pDepthStencilState = std::ptr::null();
    }
    if own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT == 0 {
        masked.pColorBlendState = std::ptr::null();
    }
    if own & (VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT | VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) == 0 {
        masked.pMultisampleState = std::ptr::null();
    }
    // SAFETY: an optional valid state structure (left out above when this create info does not state it).
    unsafe { without_discarded_states(&mut masked, dynamic) };
    masked
}

/// The dynamic states a create info lists.
///
/// # Safety
/// `d` must be null or a valid dynamic state info.
pub(crate) unsafe fn read_dynamic(d: *const VkPipelineDynamicStateCreateInfo) -> DynamicFlags {
    let mut dynamic = DynamicFlags::default();
    // SAFETY: optional valid state structure.
    if let Some(d) = unsafe { d.as_ref() } {
        // SAFETY: valid count.
        for &s in unsafe { slice(d.pDynamicStates, d.dynamicStateCount) } {
            dynamic.set(s);
        }
    }
    dynamic
}

impl Pipeline {
    /// The same pipeline for the draws that bind a view across the textures of an image of several: its arrays of images are read by hand, from the
    /// texels of all of them. `None`: the pipeline has none, or the variant cannot be made.
    pub(crate) fn wide_variant(&self) -> Option<Arc<Pipeline>> {
        self.wide_made
            .get_or_init(|| {
                let made = match self.wide_source.as_ref()? {
                    WideSource::Compute(layout, stage) => {
                        let mut stage = stage.clone();
                        stage.wide_views = true;
                        Pipeline::build_compute(&self.dev, layout.clone(), stage)
                    }
                    WideSource::Graphics(layout, stages, st) => {
                        let mut stages = stages.clone();
                        stages.iter_mut().for_each(|s| s.wide_views = true);
                        Pipeline::build_graphics(&self.dev, layout.clone(), stages, st)
                    }
                };
                made.map_err(|e| diag(&format!("the pipeline for views across textures cannot be made ({e})"))).ok()
            })
            .clone()
    }

    /// The same pipeline for the draws of a device whose addresses pass what one binding of its arena holds, or whose buffers read from
    /// the arena do: the arena is in `windows` windows (built on first use for each number).
    pub(crate) fn arena_variant(&self, windows: u32) -> Option<Arc<Pipeline>> {
        lock(&self.arena_made)
            .entry(windows)
            .or_insert_with(|| {
                let made = match self.wide_source.as_ref().or(self.arena_source.as_ref())? {
                    WideSource::Compute(layout, stage) => {
                        let mut stage = stage.clone();
                        stage.arena_windows = windows;
                        Pipeline::build_compute(&self.dev, layout.clone(), stage)
                    }
                    WideSource::Graphics(layout, stages, st) => {
                        let mut stages = stages.clone();
                        stages.iter_mut().for_each(|s| s.arena_windows = windows);
                        Pipeline::build_graphics(&self.dev, layout.clone(), stages, st)
                    }
                };
                made.map_err(|e| diag(&format!("the pipeline for a large device address arena cannot be made ({e})"))).ok()
            })
            .clone()
    }

    /// # Safety
    /// `ci` must be a valid create info whose handles are live.
    pub unsafe fn new_graphics(dev: &Arc<Device>, ci: &VkGraphicsPipelineCreateInfo) -> Result<Arc<Pipeline>, VkResult> {
        // SAFETY: valid create info.
        let heap = unsafe { for_heap(ci.pNext, ci.flags) };
        let mut alloc = crate::heap::Allocation::default();
        let mut layout = if ci.layout.is_null() {
            Arc::new(PipelineLayout { id: dev.next_id(), sets: Vec::new(), push_ranges: Vec::new(), heap: None })
        } else {
            unsafe { PipelineLayout::arc_from_vk(ci.layout) }
        };
        // The parts this create info states: all of them, unless it is a piece of a pipeline made of libraries.
        // SAFETY: valid chains.
        let (flags, own, linked) = unsafe {
            let flags = crate::pipeline_ext::flags_of(ci.flags, ci.pNext);
            let linked: Vec<Arc<Pipeline>> =
                find::<VkPipelineLibraryCreateInfoKHR>(ci.pNext).map_or(Vec::new(), |l| slice(l.pLibraries, l.libraryCount).iter().map(|&p| Pipeline::arc_from_vk(p)).collect());
            (flags, own_parts(ci), linked)
        };
        let view_from_device = flags & VK_PIPELINE_CREATE_2_VIEW_INDEX_FROM_DEVICE_INDEX_BIT_KHR != 0;
        let mut stages = Vec::new();
        // SAFETY: valid create info.
        for s in unsafe { slice(ci.pStages, ci.stageCount) } {
            let in_fragment = s.stage == VK_SHADER_STAGE_FRAGMENT_BIT;
            let stated = if in_fragment { own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT != 0 } else { own & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT != 0 };
            if stated {
                let mut stage = unsafe { if heap { read_stage(dev, s, None, Some(&mut alloc), view_from_device)? } else { read_stage(dev, s, Some(&layout), None, view_from_device)? } };
                // SAFETY: valid chains.
                stage.robust = unsafe { robustness(dev, &[s.pNext, ci.pNext]) };
                stages.push(stage);
            }
        }
        if heap {
            layout = alloc.finish(dev, &stages.iter().map(|s| &s.info).collect::<Vec<_>>());
        }
        // SAFETY: valid create info.
        let dynamic = unsafe { read_dynamic(ci.pDynamicState) };
        // SAFETY: valid create info.
        let masked = unsafe { stated_info(ci, own, &dynamic) };
        // The attachments are the fragment output interface's.
        // SAFETY: valid create info.
        let targets = if own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT != 0 { unsafe { targets_of(&masked)? } } else { None };
        // SAFETY: valid create info.
        let mut state = unsafe { crate::gfxstate::read(&masked, dynamic, targets) };
        let mut parts = own;
        for lib in &linked {
            let Kind::Library(l) = &lib.kind else { return Err(VK_ERROR_INITIALIZATION_FAILED) };
            parts |= l.parts;
            stages.extend(l.stages.iter().cloned());
            state.fill_from(&l.state);
        }
        // (The libraries each numbered the bindings of their own stages: the pipeline makes one plan of all of them.)
        if heap && !linked.is_empty() {
            layout = bind_to_heap(dev, &mut stages)?;
        }
        if flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR != 0 {
            let id = dev.next_id();
            return Ok(Arc::new(Pipeline {
                wide_source: None,
                wide_made: Default::default(),
                arena_source: None,
                arena_made: Default::default(),
                dev: dev.clone(),
                id,
                layout,
                bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS,
                groups: Vec::new(),
                state_group: 0,
                arena_buffers: false,
                reads_addresses: false,
                state_records: Vec::new(),
                push_banks: 0,
                reads_clock: false,
                pair_records: Vec::new(),
                bindless: None,
                kind: Kind::Library(Box::new(Library { parts, stages, state })),
                sampler_pairs: Vec::new(),
                element_pairs: Vec::new(),
                compute_module: None,
                alt: Mutex::new(HashMap::new()),
                plain_lookups: false,
                plain_made: Default::default(),
                sparse: None,
                aliased: None,
                formats: None,
                heap_arrays: None,
            workgroup_memory: 0,
            }));
        }
        // (A pipeline with a mesh shader takes no vertex input.)
        let needed = if stages.iter().any(|s| s.stage == Stage::Mesh) { ALL_PARTS & !VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT } else { ALL_PARTS };
        if parts & needed != needed {
            diag("a graphics pipeline that is not a library states or links all four parts");
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        // A pipeline of a custom resolve draws once for each pixel of single-sampled attachments: the samples its multisample state
        // names are those of the attachments it reads.
        if state.targets.as_ref().is_some_and(|t| t.custom_resolve) {
            state.dynamic.rasterization_samples = false;
            state.dynamic.sample_locations_enable = false;
            if let Some(m) = state.multisample.as_mut() {
                (m.samples, m.sample_shading, m.locations_enable, m.sample_mask) = (1, false, false, 1);
            }
        }
        // (The stages of the libraries a pipeline links are of the pipeline: its flag asks for all of them.)
        if flags & VK_PIPELINE_CREATE_2_64_BIT_INDEXING_BIT_EXT != 0 {
            stages.iter_mut().for_each(|s| s.wide = true);
        }
        Self::build_graphics(dev, layout, stages, &state)
    }

    /// The pipeline of `stages` (pre-rasterization and fragment ones) in `layout` stating `st`.
    pub(crate) fn build_graphics(dev: &Arc<Device>, layout: Arc<PipelineLayout>, mut stages: Vec<StageSetup>, st: &GraphicsState) -> Result<Arc<Pipeline>, VkResult> {
        let wide_source = needs_wide_source(dev, &stages).then(|| WideSource::Graphics(layout.clone(), stages.clone(), st.clone()));
        let arena_source = (wide_source.is_none() && keeps_arena_source(&stages)).then(|| stages.clone());
        unify_robustness(&mut stages);
        let sparse = sparse_check(dev, &stages, Some(st));
        let aliased = alias_check(&stages, Some(st));
        let formats = format_variants(&stages, Some(st));
        let arrays = heap_arrays(&layout, &stages, Some(st));
        // A pipeline that can draw a multisampled image and whose primitives reach the rasterizer from a pulled vertex stage (not
        // a tessellated pipeline without a geometry shader, whose evaluation shader is the vertex stage) makes the effects of its
        // fragment shader on memory once for each fragment.
        // (A shader that runs once for each sample, by sample shading or by reading the sample, has effects of its own for each.)
        let sample_rate = st.multisample.as_ref().is_some_and(|m| m.sample_shading)
            || stages.iter().any(|s| {
                s.stage == Stage::Fragment
                    && (s.info.builtins_in.iter().any(|b| b == "gl_SampleID" || b == "gl_SamplePosition") || s.info.input_interpolation.iter().any(|(_, a)| a.contains("sample")))
            });
        let may_multisample = st.dynamic.rasterization_samples || st.multisample.as_ref().is_some_and(|m| m.samples > 1);
        // The fragment's coverage replaces a color output (it is the mask of the samples a triangle covers, as `gl_SampleMaskIn` has it).
        let coverage_to_color = dev.enabled.has_extension("VK_NV_fragment_coverage_to_color") && (st.dynamic.coverage_to_color || st.multisample.as_ref().is_some_and(|m| m.coverage_to_color));
        let ms_once = may_multisample
            && !sample_rate
            && (stages.iter().any(|s| s.stage == Stage::Geometry) || !stages.iter().any(|s| s.stage == Stage::TessEval));
        stages.iter_mut().for_each(|s| s.robust.ms_once = ms_once);
        let converted = uniform_storage_blocks(dev, &stages);
        stages.iter_mut().for_each(|s| s.robust.uniform_storage = converted);
        let spilled = spilled_images(dev, &stages);
        stages.iter_mut().for_each(|s| s.robust.buffered_images = spilled);
        let pooled = pooled_images(dev, &stages);
        stages.iter_mut().for_each(|s| s.robust.pooled_images = pooled);
        let tensor_pool = pooled_tensors(dev, &stages);
        stages.iter_mut().for_each(|s| s.robust.pooled_tensors = tensor_pool);
        let excluded = pool_excluded(&layout);
        stages.iter_mut().for_each(|s| s.robust.pool_excluded = excluded);
        let plan = pool_plan(dev, &stages);
        stages.iter_mut().for_each(|s| (s.robust.pool_textures_from, s.robust.sampler_less_ints) = (plan.from, plan.sampler_less));
        use_storage_table(dev, &layout, &mut stages);
        if stages.iter().any(|s| s.robust.arena_buffers) || arena_buffers(dev, &layout, &stages) {
            use_arena_buffers(&mut stages);
        }
        use_windows(dev, &layout, &mut stages);
        // (A mesh shader takes the place of the vertex shader: the stage the draw reads, which runs as a compute pass.)
        let mesh_index = stages.iter().position(|s| s.stage == Stage::Mesh);
        let task_index = stages.iter().position(|s| s.stage == Stage::Task);
        let meshy = mesh_index.is_some();
        let vs_index = mesh_index.or_else(|| stages.iter().position(|s| s.stage == Stage::Vertex)).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
        if meshy && stages.iter().any(|s| matches!(s.stage, Stage::Vertex | Stage::TessControl | Stage::TessEval | Stage::Geometry)) || task_index.is_some() && !meshy {
            diag("a pipeline with a mesh shader has no vertex, tessellation or geometry shader, and a task shader needs a mesh shader");
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        // (A depth-only pipeline has no fragment shader to test the depth bounds in, nor to map its depth into a viewport's range that the
        // attachment cannot hold, where the device has such ranges.)
        if !stages.iter().any(|s| s.stage == Stage::Fragment)
            && ((dev.enabled.has_feature("depthBounds") && (st.dynamic.depth_bounds_test_enable || st.depth_stencil.as_ref().is_some_and(|d| d.bounds_test)))
                || dev.enabled.has_extension("VK_EXT_depth_range_unrestricted"))
            && st.targets.as_ref().is_some_and(|t| t.has_depth() && t.colors.iter().all(Option::is_none))
        {
            stages.push(empty_fragment()?);
        }
        let fs_index = stages.iter().position(|s| s.stage == Stage::Fragment);
        let tcs_index = stages.iter().position(|s| s.stage == Stage::TessControl);
        let tes_index = stages.iter().position(|s| s.stage == Stage::TessEval);
        // Both tessellation stages or neither.
        if tcs_index.is_some() != tes_index.is_some() {
            diag("a pipeline with a tessellation control shader also needs an evaluation shader, and the other way round");
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let tessellated = tes_index.is_some();
        let gs_index = stages.iter().position(|s| s.stage == Stage::Geometry);
        let geometric = gs_index.is_some();
        // A vertex shader that stores to buffers or images cannot be WebGPU's vertex stage: it runs ahead of the draw
        // as a compute pass and the draw reads the records it wrote.
        // (Subgroup operations are WebGPU's compute and fragment stages' only.)
        // (The same goes for one whose fragment shader reads the values of each vertex of a primitive, or its barycentric
        // coordinates: the draw reads the records of the vertices.)
        // (And one whose outputs do not fit the inter-stage variables with what the emulation adds to them: the fragment shader reads the rest from
        // the records.)
        let barycentric = fs_index.is_some_and(|i| {
            let info = &stages[i].info;
            !info.per_vertex_inputs.is_empty() || info.builtins_in.iter().any(|b| b == "gl_BaryCoordEXT" || b == "gl_BaryCoordNoPerspEXT")
        }) || varyings_overflow(dev, &stages);
        // (A fragment shader that reads `gl_PrimitiveID` gets it from the pulled stage, which numbers the primitives it lists.)
        let reads_primitive_id = stages.iter().any(|s| s.stage == Stage::Fragment && s.info.builtins_in.iter().any(|b| b == "gl_PrimitiveID"));
        // (The arena is one binding: writable, and so not for a vertex stage, when any stage of the pipeline writes through it.)
        let table_images = |s: &StageSetup| s.robust.storage_table && s.info.resources.iter().any(|r| matches!(r.kind, ResourceKind::StorageImage(..) | ResourceKind::StorageTexelBuffer(..) | ResourceKind::BufferedStorageImage(_) | ResourceKind::BufferedTexelBuffer(_)));
        let arena_written = stages.iter().any(|s| table_images(s) || s.info.bda_writes || (s.robust.arena_buffers && s.info.resources.iter().any(|r| matches!(r.kind, ResourceKind::StorageBuffer { writable: true, .. }))));
        let reads_arena = |s: &StageSetup| table_images(s) || s.info.bda || (s.robust.arena_buffers && s.info.resources.iter().any(|r| matches!(r.kind, ResourceKind::StorageBuffer { .. } | ResourceKind::UniformBuffer { .. })));
        let capture = !tessellated && !geometric && !meshy && (stores(&stages[vs_index].info) || stages[vs_index].info.subgroups || barycentric || reads_primitive_id || (arena_written && reads_arena(&stages[vs_index])));
        if tessellated || capture || geometric || meshy {
            stages[vs_index].pulled = true;
            if let Some(t) = task_index {
                stages[t].pulled = true;
            }
        } else if stages[vs_index].info.xfb.is_some() {
            stages[vs_index].compute_too = true;
        }
        // An evaluation shader that stores runs as a compute pass the same way (a pulled stage draws its records).
        let tes_stores = tes_index.is_some_and(|i| stores(&stages[i].info) || stages[i].info.subgroups || barycentric || (arena_written && reads_arena(&stages[i])));
        if let Some(i) = tes_index.filter(|_| tes_stores) {
            stages[i].pulled = true;
        }
        let targets = st.targets.clone().ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
        let may_cover = st.dynamic.alpha_to_coverage || st.multisample.as_ref().is_some_and(|m| m.alpha_to_coverage);
        // (A multisampled image is drawn one sample at a time, in single-sampled passes: the coverage is always the shader's.)
        let coverage_in_shader = may_cover;

        // What the fragment shader reads of the attachments before the draw: the stored depth for the depth bounds test and the
        // destination colors for logical and advanced blend operations (the draw says which it uses).
        let frag_outputs: Vec<u32> = fs_index.map(|i| stages[i].info.outputs.iter().map(|o| o.location).collect()).unwrap_or_default();
        let blend_state = st.blend.as_ref();
        let bounds_possible = dev.enabled.has_feature("depthBounds")
            && targets.has_depth()
            && (st.dynamic.depth_bounds_test_enable || st.depth_stencil.as_ref().is_some_and(|d| d.bounds_test));
        let logic_possible = dev.enabled.has_feature("logicOp") && (st.dynamic.logic_op_enable || blend_state.is_some_and(|b| b.logic_op_enable));
        let advanced_possible = dev.enabled.has_extension("VK_EXT_blend_operation_advanced")
            && (st.dynamic.color_blend_equation
                || st.dynamic.color_blend_advanced
                || blend_state.is_some_and(|b| b.attachments.iter().any(|a| a.blendEnable != 0 && is_advanced_op(a.colorBlendOp))));
        // (A shader with a second source on an adapter without `dual-source-blending`: its module blends with a copy of the attachment.)
        let dual_in_shader = !dev.physical.has(gpu::Feature::DualSourceBlending) && fs_index.is_some_and(|i| stages[i].info.outputs.iter().any(|o| o.index != 0));
        // (A format whose clears are rounded, in a texture of other bits: a fragment that may be compared for equality with one is rounded too.)
        let round_max = targets.depth.as_ref().and_then(|d| crate::formats::rounded_depth_max(d.vk)).map(|max| max as u32).filter(|_| {
            st.dynamic.depth_compare_op || st.depth_stencil.as_ref().is_some_and(|d| d.depth_test && matches!(d.compare_op, VK_COMPARE_OP_EQUAL | VK_COMPARE_OP_LESS_OR_EQUAL | VK_COMPARE_OP_GREATER_OR_EQUAL))
        });
        let mut dst = vk_shader::DstReads::default();
        if bounds_possible && fs_index.is_some() {
            dst.depth = Some((0, 0));
        }
        // The early fragment tests, where the shader has effects they decide: its module makes them against the copies of the depth and
        // stencil attachments (the draw is made a primitive at a time).
        let early_mode = fs_index.and_then(|i| early_mode(&stages[i].info)).filter(|_| targets.has_depth() || targets.has_stencil());
        if early_mode.is_some() {
            dst.early = true;
            if targets.has_depth() {
                dst.depth = Some((0, 0));
            }
            if targets.has_stencil() {
                dst.stencil = Some((0, 0));
            }
        }
        // The coverage the fragment shader reads after the depth and stencil tests (`PostDepthCoverage`), of a draw that shades a
        // multisampled image one sample at a time: the module tests the other samples of the pixel against the depth and the stencil
        // of each (the draw is made a primitive at a time, so that the copies are the ones the primitive finds).
        let reads_post_depth = may_multisample
            && !sample_rate
            && !tessellated
            && fs_index.is_some_and(|i| stages[i].info.post_depth_coverage && stages[i].info.builtins_in.iter().any(|b| b == "gl_SampleMaskIn"));
        if reads_post_depth {
            let depth_stencil = st.depth_stencil.as_ref();
            let depth_test = targets.has_depth() && (bounds_possible || st.dynamic.depth_test_enable || depth_stencil.is_some_and(|d| d.depth_test));
            let stencil_test = targets.has_stencil() && (st.dynamic.stencil_test_enable || depth_stencil.is_some_and(|d| d.stencil_test));
            dst.post_depth = depth_test || stencil_test;
            for (wanted, target) in [(depth_test, vk_shader::TileTarget::Depth), (stencil_test, vk_shader::TileTarget::Stencil)] {
                if wanted {
                    dst.tile.push(vk_shader::TileTexture { target, texture: (0, 0), kind: vk_shader::SampleKind::Depth });
                }
            }
        }
        if fs_index.is_some() && !targets.dummy {
            for (i, f) in targets.colors.iter().enumerate() {
                let (Some(f), Some(slot)) = (f, targets.slot(i)) else { continue };
                let Some((class, kind, bits)) = f.dst_class() else { continue };
                let wanted = (logic_possible && class != vk_shader::DstClass::Float) || (advanced_possible && class != vk_shader::DstClass::Int) || (dual_in_shader && class != vk_shader::DstClass::Int);
                if wanted && frag_outputs.contains(&(slot as u32)) {
                    dst.colors.push(vk_shader::DstColor { location: slot as u32, texture: (0, 0), kind, class, bits });
                }
            }
        }
        let dst_logic = logic_possible && dst.colors.iter().any(|c| c.class != vk_shader::DstClass::Float);
        let dst_advanced = advanced_possible && dst.colors.iter().any(|c| c.class != vk_shader::DstClass::Int);

        // The stage that flips Y: the one before the rasterizer.
        let last_index = gs_index.or(tes_index).unwrap_or(vs_index);
        let mut groups = build_groups(
            dev,
            &layout,
            &stages,
            Some(last_index),
            FragmentKnobs {
                per_sample: st.multisample.as_ref().is_some_and(|m| m.sample_shading && m.samples > 1),
                alpha_to_coverage: st.dynamic.alpha_to_coverage || st.multisample.as_ref().is_some_and(|m| m.alpha_to_coverage),
                alpha_to_one: st.dynamic.alpha_to_one || st.multisample.as_ref().is_some_and(|m| m.alpha_to_one),
                coverage_to_color,
                coverage_in_shader,
                drop_frag_depth: !targets.has_depth(),
                target_components: targets
                    .colors
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| Some((targets.slot(i)? as u32, container_components(f.as_ref()?.gpu))))
                    .collect(),
                scaled_targets: targets.colors.iter().enumerate().filter(|(_, f)| f.as_ref().is_some_and(|f| f.is_scaled())).filter_map(|(i, _)| Some(targets.slot(i)? as u32)).collect(),
                int_targets: targets.colors.iter().enumerate().filter_map(|(i, f)| Some((targets.slot(i)? as u32, f.as_ref()?.integer_class()?))).collect(),
                alpha_targets: targets.colors.iter().enumerate().filter(|(_, f)| f.as_ref().is_some_and(|f| f.is_alpha_only())).filter_map(|(i, _)| Some(targets.slot(i)? as u32)).collect(),
                // (Stippled and smooth lines, and Bresenham's lines of a multisampled target, read the coordinates of their quads.)
                line_state: st.raster.as_ref().is_some_and(|r| {
                    r.stipple_enable
                        || r.line_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH
                        || (r.line_mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM && (st.dynamic.rasterization_samples || st.multisample.as_ref().is_some_and(|m| m.samples > 1)))
                }) || st.dynamic.line_mode
                    || st.dynamic.line_stipple_enable,
                dst,
                dst_advanced,
                dual_in_shader,
                // (Rounded only by the modules of the draws that need it: see `Graphics::round_depth`.)
                depth_round: None,
                dst_logic,
                discard_rects: dev.enabled.has_extension("VK_EXT_discard_rectangles") || dev.enabled.has_extension("VK_NV_scissor_exclusive"),
                viewport_nv: dev.enabled.has_extension("VK_NV_viewport_swizzle") || dev.enabled.has_extension("VK_NV_clip_space_w_scaling"),
                soft_depth: !dev.physical.has(gpu::Feature::DepthClipControl)
                    && (st.dynamic.depth_clamp_enable || st.dynamic.depth_clip_enable || st.raster.as_ref().is_some_and(|r| !r.clip.unwrap_or(!r.depth_clamp))),
                fragment_rate: fragment_rate_enabled(dev),
                fragment_density: fragment_density_enabled(dev),
                conservative: st.dynamic.conservative_mode || st.raster.as_ref().is_some_and(|r| r.conservative != VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT),
                ms_once: stages.iter().any(|s| s.robust.ms_once),
                mask_in: may_multisample && !sample_rate && (coverage_to_color || stages.iter().any(|s| s.stage == Stage::Fragment && s.info.builtins_in.iter().any(|b| b == "gl_SampleMaskIn"))),
            },
        )?;
        let vs_plain = if tessellated || capture || geometric || meshy { None } else { Some(module_for(dev, &stages[vs_index], &groups.maps[vs_index], "vk vertex")?) };
        // The draws of the stage the rasterizer reads from records read it through a pulled vertex stage (of a
        // tessellated pipeline, the evaluation shader: only for the draws that need its records).
        let pull_source = Some(crate::pulled::PullSource::new(&stages[last_index], groups.maps[last_index].clone(), crate::descriptor::extra_group_index(&groups.specs)));
        // The fragment shader finds the values it reads per vertex in the records of the last stage.
        if let Some(i) = fs_index.filter(|&i| groups.maps[i].barycentric.is_some()) {
            let words = pull_source.as_ref().map(|s| s.record_words()).transpose().map_err(|e| {
                diag(&format!("vertex records: {e}"));
                VK_ERROR_INITIALIZATION_FAILED
            })?;
            if let Some(b) = groups.maps[i].barycentric.as_mut() {
                b.words = words.unwrap_or_default();
            }
        }
        let writes_cull = stages[last_index].info.builtins_out.iter().any(|b| b == "gl_CullDistance");
        let writes_out = |name: &str| stages[last_index].info.builtins_out.iter().any(|b| b == name);
        let (routes_layer, routes_viewport) = (writes_out("gl_Layer"), writes_out("gl_ViewportIndex"));
        let exports_stencil = fs_index.is_some_and(|i| stages[i].info.builtins_out.iter().any(|b| b == "gl_FragStencilRefARB"));
        let exports_depth = fs_index.is_some_and(|i| stages[i].info.builtins_out.iter().any(|b| b == "gl_FragDepth") && !stages[i].info.early_fragment_tests);
        let writes_sample_mask = fs_index.is_some_and(|i| stages[i].info.builtins_out.iter().any(|b| b == "gl_SampleMask")) || coverage_in_shader;
        let writes_point_size = stages[last_index].info.builtins_out.iter().any(|b| b == "gl_PointSize") && !stages[last_index].info.point_size_one;
        let reads_point_coord = stages.iter().any(|s| s.stage == Stage::Fragment && s.info.builtins_in.iter().any(|b| b == "gl_PointCoord"));
        // The color targets are drawn in groups of the pass's width, each with the fragment module of its own outputs.
        let width = target_width(dev);
        let group_count = (0..targets.colors.len()).filter_map(|i| targets.slot(i)).map(|s| s + 1).max().unwrap_or(0).div_ceil(width).max(1);
        let mut group_fs = Vec::new();
        let mut fs_map = None;
        let fs = match fs_index {
            Some(i) => {
                let plain = groups.maps[i].clone();
                groups.maps[i].output_slots = Some((0, width as u32));
                for n in 1..group_count {
                    let mut map = groups.maps[i].clone();
                    map.output_slots = Some(((n * width) as u32, width as u32));
                    group_fs.push(module_for(dev, &stages[i], &map, "vk fragment")?);
                }
                Some(module_for(dev, &stages[i], &groups.maps[i], "vk fragment")?).inspect(|_| fs_map = Some(plain))
            }
            None => None,
        };
        // (Only a device that lets a pipeline be used in a pass of other attachments, or has depth ranges that its attachments cannot
        // hold, needs the modules of those draws.)
        // (And every pipeline may draw under an exact query: see `crate::exact_count`.)
        let count_binding = groups.specs.iter().find(|g| g.with_count).map(|g| (g.group, vk_shader::VK_COUNT_BINDING));
        let fs_source = fs_index
            .zip(fs_map)
            .map(|(i, map)| FragmentSource { stage: stages[i].clone(), map, width, own_groups: group_count, count_binding, round_max, modules: Mutex::new(HashMap::new()) });

        let dynamic = st.dynamic;

        // Vertex input: only the bindings that carry an attribute the vertex shader reads get a slot. (A tessellated
        // pipeline pulls its vertices in the vertex pass: nothing is bound as a WebGPU vertex buffer.)
        let vs_inputs: Vec<u32> = stages[vs_index].info.inputs.iter().map(|i| i.location).collect();
        let vs_input_kinds: Vec<(u32, vk_shader::SampleKind)> = stages[vs_index].info.inputs.iter().map(|i| (i.location, i.scalar)).collect();
        let vertex = match st.vertex_input.as_ref().filter(|_| !tessellated && !capture && !geometric && !dynamic.vertex_input) {
            Some(vi) => VertexLayout::with_defaults(&vs_inputs, &vs_input_kinds, &vi.bindings, &vi.attributes, dynamic.vertex_stride)?,
            None => VertexLayout::with_defaults(&vs_inputs, &vs_input_kinds, &[], &[], dynamic.vertex_stride)?,
        };
        let vertex = Arc::new(vertex);

        // Rasterization, input assembly, multisample.
        let (ia, rs, ms, ds, cb) = (st.input_assembly.as_ref(), st.raster.as_ref(), st.multisample.as_ref(), st.depth_stencil.as_ref(), st.blend.as_ref());
        // A tessellated pipeline draws patches, rasterized as what the evaluation shader generates.
        let mut geom: Option<crate::geometry::Geometry> = None;
        let mut mesh: Option<crate::mesh::Mesh> = None;
        let (tess, vs, pl) = match vs_plain {
            Some(vs) => {
                let bgls: Vec<BindGroupLayoutRef> = groups.specs.iter().map(|g| g.bgl.clone()).collect();
                (None, vs, dev.cache.pipeline_layout(&dev.adapter, &bgls))
            }
            None if meshy => {
                // Every draw reads the records its mesh pass wrote through the list of the primitives: the pipeline's own vertex
                // stage is the one that does that for the primitives the shader makes.
                let stage_maps = crate::mesh::MeshStages { mesh: (&stages[vs_index], &groups.maps[vs_index]), task: task_index.map(|t| (&stages[t], &groups.maps[t])) };
                let me = crate::mesh::build(dev, &stage_maps, crate::descriptor::extra_group_index(&groups.specs))?;
                let source = pull_source.as_ref().expect("a mesh pipeline is not tessellated");
                let prim = match me.facts.prim {
                    vk_shader::MeshPrim::Points => vk_shader::PullPrim::Points,
                    vk_shader::MeshPrim::Lines => vk_shader::PullPrim::Lines,
                    vk_shader::MeshPrim::Triangles => vk_shader::PullPrim::Triangles,
                };
                let cfg = vk_shader::PulledConfig {
                    prim,
                    polygon: vk_shader::PullPolygon::Fill,
                    index: vk_shader::IndexKind::U32,
                    provoking_last: false,
                    unrotate_list: false,
                    face: None,
                    attribs: Vec::new(),
                    slots: 0,
                    cache: true,
                    cull: writes_cull,
                    large_points: false,
                    wide_lines: false,
                    line_style: Default::default(),
                    stipple: false,
                    adjacency: false,
                    conservative: false,
                };
                let m = source.module(dev, &cfg).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
                let layout = m.layout(dev, 0, source.extra_group, &groups.specs);
                mesh = Some(me);
                (None, m.module.clone(), layout)
            }
            None if geometric => {
                let gi = gs_index.expect("checked above");
                // With tessellation, the tessellation's passes run first and the geometry shader reads the evaluated vertices.
                let mut tessellation = None;
                let ge = match (tcs_index, tes_index) {
                    (Some(tc), Some(te)) => {
                        if ia.is_some_and(|i| i.topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
                            diag("a tessellated pipeline draws patch lists");
                            return Err(VK_ERROR_INITIALIZATION_FAILED);
                        }
                        let tess_maps = crate::tessellation::TessStages {
                            vs: (&stages[vs_index], &groups.maps[vs_index]),
                            tcs: (&stages[tc], &groups.maps[tc]),
                            tes: (&stages[te], &groups.maps[te]),
                        };
                        tessellation = Some(crate::tessellation::build(dev, st, &tess_maps, crate::descriptor::extra_group_index(&groups.specs), dynamic.vertex_stride, dynamic.patch_control_points, dynamic.tess_domain_origin)?);
                        let stage_maps = crate::geometry::TessGeometryStages {
                            vs: (&stages[vs_index], &groups.maps[vs_index]),
                            tcs: (&stages[tc], &groups.maps[tc]),
                            tes: (&stages[te], &groups.maps[te]),
                            gs: (&stages[gi], &groups.maps[gi]),
                        };
                        crate::geometry::build_tess(dev, &stage_maps, crate::descriptor::extra_group_index(&groups.specs))?
                    }
                    _ => {
                        let stage_maps = crate::geometry::GeometryStages { vs: (&stages[vs_index], &groups.maps[vs_index]), gs: (&stages[gi], &groups.maps[gi]) };
                        crate::geometry::build(dev, st, &stage_maps, crate::descriptor::extra_group_index(&groups.specs))?
                    }
                };
                // Every draw reads the records its geometry pass wrote through the list of the primitives: the pipeline's
                // own vertex stage is the one that does that for the primitives the shader makes.
                let source = pull_source.as_ref().expect("a geometry pipeline is not tessellated");
                let prim = match ge.layout.facts.output {
                    vk_shader::GeometryOut::Points => vk_shader::PullPrim::Points,
                    vk_shader::GeometryOut::LineStrip => vk_shader::PullPrim::Lines,
                    vk_shader::GeometryOut::TriangleStrip => vk_shader::PullPrim::Triangles,
                };
                let cfg = vk_shader::PulledConfig {
                    prim,
                    polygon: vk_shader::PullPolygon::Fill,
                    index: vk_shader::IndexKind::U32,
                    provoking_last: false,
                    unrotate_list: false,
                    face: None,
                    attribs: Vec::new(),
                    slots: 0,
                    cache: true,
                    cull: writes_cull,
                    large_points: false,
                    wide_lines: false,
                    line_style: Default::default(),
                    stipple: false,
                    adjacency: false,
                    conservative: false,
                };
                let m = source.module(dev, &cfg).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
                let layout = m.layout(dev, 0, source.extra_group, &groups.specs);
                geom = Some(ge);
                (tessellation, m.module.clone(), layout)
            }
            None if capture => {
                // Every draw reads the records its capture pass wrote: the pipeline's own vertex stage is the one that
                // does that for its (static) topology.
                let source = pull_source.as_ref().expect("a capture pipeline is not tessellated");
                let (prim, adjacency) = match ia.map_or(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, |i| i.topology) {
                    VK_PRIMITIVE_TOPOLOGY_POINT_LIST => (vk_shader::PullPrim::Points, false),
                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST => (vk_shader::PullPrim::Lines, false),
                    VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => (vk_shader::PullPrim::LineStrip, false),
                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => (vk_shader::PullPrim::TriangleStrip, false),
                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => (vk_shader::PullPrim::TriangleFan, false),
                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => (vk_shader::PullPrim::Lines, true),
                    VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => (vk_shader::PullPrim::LineStrip, true),
                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => (vk_shader::PullPrim::Triangles, true),
                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => (vk_shader::PullPrim::TriangleStrip, true),
                    _ => (vk_shader::PullPrim::Triangles, false),
                };
                let cfg = vk_shader::PulledConfig {
                    prim,
                    polygon: vk_shader::PullPolygon::Fill,
                    index: vk_shader::IndexKind::None,
                    provoking_last: false,
                    unrotate_list: false,
                    face: None,
                    attribs: Vec::new(),
                    slots: 0,
                    cache: true,
                    cull: writes_cull,
                    large_points: false,
                    wide_lines: false,
                    line_style: Default::default(),
                    stipple: false,
                    adjacency,
                    conservative: false,
                };
                let m = source.module(dev, &cfg).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
                let layout = m.layout(dev, 0, source.extra_group, &groups.specs);
                (None, m.module.clone(), layout)
            }
            None => {
                if ia.is_some_and(|i| i.topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
                    diag("a tessellated pipeline draws patch lists");
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                }
                let (tc, te) = (tcs_index.expect("checked above"), tes_index.expect("checked above"));
                let stage_maps = crate::tessellation::TessStages {
                    vs: (&stages[vs_index], &groups.maps[vs_index]),
                    tcs: (&stages[tc], &groups.maps[tc]),
                    tes: (&stages[te], &groups.maps[te]),
                };
                let t = crate::tessellation::build(dev, st, &stage_maps, crate::descriptor::extra_group_index(&groups.specs), dynamic.vertex_stride, dynamic.patch_control_points, dynamic.tess_domain_origin)?;
                if tes_stores {
                    // Every draw reads the records the evaluation pass wrote, through the pipeline's own pulled stage.
                    let source = pull_source.as_ref().expect("a pipeline has a pull source");
                    let prim = match t.layout.prim {
                        vk_shader::TessPrim::Points => vk_shader::PullPrim::Points,
                        vk_shader::TessPrim::Lines => vk_shader::PullPrim::Lines,
                        vk_shader::TessPrim::Triangles => vk_shader::PullPrim::Triangles,
                    };
                    let cfg = vk_shader::PulledConfig {
                        prim,
                        polygon: vk_shader::PullPolygon::Fill,
                        index: vk_shader::IndexKind::None,
                        provoking_last: false,
                        unrotate_list: false,
                        face: None,
                        attribs: Vec::new(),
                        slots: 0,
                        cache: true,
                        cull: writes_cull,
                        large_points: false,
                        wide_lines: false,
                        line_style: Default::default(),
                        stipple: false,
                        adjacency: false,
                        conservative: false,
                    };
                    let m = source.module(dev, &cfg).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
                    let layout = m.layout(dev, 0, source.extra_group, &groups.specs);
                    (Some(t), m.module.clone(), layout)
                } else {
                    let module = crate::tessellation::eval_module(dev, &t);
                    let layout = t.variant(dev, 0, &groups.specs).eval_layout.clone();
                    (Some(t), module, layout)
                }
            }
        };
        let (topo, fan) = match (&tess, &geom) {
            _ if mesh.is_some() => (
                match mesh.as_ref().map(|m| m.facts.prim) {
                    Some(vk_shader::MeshPrim::Points) => PrimitiveTopology::PointList,
                    Some(vk_shader::MeshPrim::Lines) => PrimitiveTopology::LineList,
                    _ => PrimitiveTopology::TriangleList,
                },
                false,
            ),
            (_, Some(ge)) => (
                match ge.layout.facts.output {
                    vk_shader::GeometryOut::Points => PrimitiveTopology::PointList,
                    vk_shader::GeometryOut::LineStrip => PrimitiveTopology::LineList,
                    vk_shader::GeometryOut::TriangleStrip => PrimitiveTopology::TriangleList,
                },
                false,
            ),
            (Some(t), None) => (
                match t.layout.prim {
                    vk_shader::TessPrim::Triangles => PrimitiveTopology::TriangleList,
                    vk_shader::TessPrim::Lines => PrimitiveTopology::LineList,
                    vk_shader::TessPrim::Points => PrimitiveTopology::PointList,
                },
                false,
            ),
            (None, None) => topology(ia.map_or(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, |i| i.topology))?,
        };
        let cull = rs.map_or(0, |r| r.cull);
        let clip_state = rs.and_then(|r| r.clip);
        let static_clamp = rs.is_some_and(|r| r.depth_clamp);
        let static_clip = clip_state.unwrap_or(!static_clamp);
        let primitive = PrimitiveState {
            topology: topo,
            strip_index_format: None,
            front_ccw: rs.is_none_or(|r| r.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE),
            cull_mode: match cull {
                VK_CULL_MODE_FRONT_BIT => CullMode::Front,
                VK_CULL_MODE_BACK_BIT => CullMode::Back,
                _ => CullMode::None,
            },
            // Depth is clipped unless clamped: VK_EXT_depth_clip_enable states it apart from the clamp.
            // (Without `depth-clip-control` the depth stays inside the volume, and the fragment stage has the rest: `vk_shader::DEPTH_SOFT`.)
            unclipped_depth: !static_clip && dev.physical.has(gpu::Feature::DepthClipControl),
        };
        let samples = targets.samples;
        // (A multisampled image is drawn one sample at a time: the pipelines are single-sampled, the coverage is the shader's.)
        let multisample = MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        // Depth / stencil.
        let bias_on = rs.is_some_and(|r| r.bias_enable || dynamic.depth_bias_enable);
        let (bias_c, bias_s, bias_clamp, bias_shader) = match rs {
            Some(r) if bias_on => match crate::formats::bias_plan_of(targets.depth, r.bias_representation, r.bias_constant) {
                Ok(shader) => (0.0, r.bias_slope, r.bias_clamp, shader),
                Err(count) => (count, r.bias_slope, r.bias_clamp, crate::formats::ShaderBias::default()),
            },
            _ => (0.0, 0.0, 0.0, crate::formats::ShaderBias::default()),
        };
        let static_stencil = ds.map_or([StencilValues { read: 0xFF, write: 0xFF, reference: 0 }; 2], |d| {
            let v = |s: &VkStencilOpState| StencilValues { read: s.compareMask, write: s.writeMask, reference: s.reference };
            [v(&d.front), v(&d.back)]
        });
        // Without a stencil aspect in the attachment the stencil test and its operations do nothing (nor does the depth test without a
        // depth aspect).
        let (has_depth, has_stencil) = (targets.has_depth(), targets.has_stencil());
        let stencil_test = ds.is_some_and(|d| d.stencil_test) && has_stencil;
        let static_stencil_ops = ds.map_or([StencilFaceState::default(); 2], |d| [stencil_face(&d.front), stencil_face(&d.back)]);
        let static_depth = ds.map_or((false, false, VK_COMPARE_OP_ALWAYS), |d| (d.depth_test, d.depth_write, d.compare_op));
        let static_bias_enable = rs.is_some_and(|r| r.bias_enable);
        let depth_stencil = targets.depth.map(|f| {
            let (test, write, cmp) = ds.map_or((false, false, VK_COMPARE_OP_ALWAYS), |d| (d.depth_test, d.depth_write, d.compare_op));
            let stencil_on = stencil_test;
            let (front, back) = match ds {
                Some(d) if stencil_on => (stencil_face(&d.front), stencil_face(&d.back)),
                _ => (StencilFaceState::default(), StencilFaceState::default()),
            };
            // A stencil-only format has no depth to test or write.
            let test = test && has_depth;
            DepthStencilState {
                format: f.gpu,
                depth_write_enabled: test && write,
                depth_compare: if test { compare_function(cmp) } else { gpu::CompareFunction::Always },
                stencil_front: front,
                stencil_back: back,
                stencil_read_mask: if stencil_on { static_stencil[0].read } else { 0xFF },
                stencil_write_mask: if stencil_on { static_stencil[0].write } else { 0xFF },
                depth_bias: bias_c.round() as i32,
                depth_bias_slope_scale: bias_s,
                depth_bias_clamp: bias_clamp,
            }
        });

        // Color targets.
        let fs_outputs: Vec<u32> = fs_index.map(|i| stages[i].info.outputs.iter().map(|o| o.location).collect()).unwrap_or_default();
        let blend_attachments = cb.map_or(&[][..], |c| &c.attachments[..]);
        let static_logic = (dev.enabled.has_feature("logicOp") && cb.is_some_and(|c| c.logic_op_enable)).then(|| cb.map_or(VK_LOGIC_OP_COPY, |c| c.logic_op));
        let static_logic_op = cb.map_or(VK_LOGIC_OP_COPY, |c| c.logic_op);
        let (static_swizzles, static_w_scaling_enable, static_w_scalings) = st.viewport_nv();
        let static_bounds_range = st.depth_stencil.as_ref().map_or((0.0, 1.0), |d| (d.min_bounds, d.max_bounds));
        let static_bounds = (bounds_possible && st.depth_stencil.as_ref().is_some_and(|d| d.bounds_test)).then_some(static_bounds_range);
        // VK_EXT_color_write_enable: a static per-attachment enable.
        let write_enables = cb.map_or(&[][..], |c| &c.write_enables[..]);
        // The targets are laid out by fragment output location: attachment `i` is the one at `targets.slot(i)`.
        let nslots = (0..targets.colors.len()).filter_map(|i| targets.slot(i)).map(|s| s + 1).max().unwrap_or(0);
        let mut ctargets: Vec<Option<ColorTargetState>> = vec![None; nslots];
        let mut static_targets: Vec<Option<StaticTarget>> = vec![None; nslots];
        let mut slot_attachment: Vec<usize> = (0..nslots).collect();
        for (i, f) in targets.colors.iter().enumerate() {
            let Some(slot) = targets.slot(i) else { continue };
            slot_attachment[slot] = i;
            let t = f.map(|f| {
                let a = blend_attachments.get(i).or(blend_attachments.first());
                let dst = f.dst_class().map(|c| c.0);
                // (An enabled logical operation replaces blending, also on the targets it does not apply to.)
                let logic = static_logic.is_some();
                let t = StaticTarget {
                    format: f.gpu,
                    enable: a.is_some_and(|a| a.blendEnable != 0) && !logic,
                    equation: a.map_or(
                        VkColorBlendEquationEXT {
                            srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
                            dstColorBlendFactor: VK_BLEND_FACTOR_ZERO,
                            colorBlendOp: VK_BLEND_OP_ADD,
                            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
                            dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
                            alphaBlendOp: VK_BLEND_OP_ADD,
                        },
                        |a| VkColorBlendEquationEXT {
                            srcColorBlendFactor: a.srcColorBlendFactor,
                            dstColorBlendFactor: a.dstColorBlendFactor,
                            colorBlendOp: a.colorBlendOp,
                            srcAlphaBlendFactor: a.srcAlphaBlendFactor,
                            dstAlphaBlendFactor: a.dstAlphaBlendFactor,
                            alphaBlendOp: a.alphaBlendOp,
                        },
                    ),
                    write_mask: a.map_or(0xF, |a| a.colorWriteMask),
                    write_enable: dynamic.color_write_enable || write_enables.get(i).copied().unwrap_or(true),
                    has_output: !targets.dummy && fs_outputs.contains(&(slot as u32)),
                    dual_in_shader,
                    no_alpha: matches!(f.conv, formats::Conv::Packed(p) if !p.has_alpha()),
                    alpha_only: f.is_alpha_only(),
                    dst,
                };
                t
            });
            ctargets[slot] = t.map(|t| t.state(t.enable, &t.equation, if t.write_enable { t.write_mask } else { 0 }));
            static_targets[slot] = t;
        }

        let uses_const_alpha = dynamic.targets()
            || static_targets.iter().flatten().any(|t| {
                !matches!(TargetBlend { target: *t, enable: t.enable, equation: t.equation, mask: t.write_mask }.role(), ConstRole::None | ConstRole::Color)
            });

        // WebGPU wants an attachment: a pipeline with neither a fragment shader nor a depth / stencil one (it only runs its
        // vertex stages for their stores) gets a fragment stage that does nothing, and the dummy color target. One that
        // renders into color attachments needs the stage too, for its targets to match the pass (they write nothing).
        // (A pipeline whose depth may not be clipped writes its depth in the fragment stage, see `vk_shader::DEPTH_SOFT`.)
        let soft_location = groups.maps.iter().find_map(|m| m.soft_depth_varying);
        let clip_location = groups.maps.iter().find(|m| m.clip_by_discard).and_then(|m| m.clip_distance_varying);
        let soft_written = soft_location.filter(|_| targets.has_depth());
        let round_fs = round_max.filter(|_| fs.is_none()).map(|max| {
            dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk rounded depth".to_string(), wgsl: vk_shader::round_depth_module(soft_written, clip_location, Some(max), ENTRY_POINT) })
        });
        let fs = match (fs, soft_written.or(clip_location)) {
            (None, Some(_)) => Some(dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk unclipped depth".to_string(), wgsl: vk_shader::round_depth_module(soft_written, clip_location, None, ENTRY_POINT) })),
            (fs, _) => fs,
        };
        let fs = match fs {
            None if depth_stencil.is_none() || ctargets.iter().any(Option::is_some) => {
                Some(dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk empty fragment".to_string(), wgsl: format!("@fragment fn {ENTRY_POINT}() {{}}") }))
            }
            fs => fs,
        };

        let base = RenderPipelineDesc {
            label: "vk graphics pipeline".into(),
            layout: PipelineLayoutId(0),
            vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() },
            vertex_buffers: vertex.buffers.clone(),
            fragment: fs.as_ref().map(|_| ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() }),
            targets: ctargets,
            primitive,
            depth_stencil,
            multisample,
        };
        let sample_mask_offsets = !sample_rate && fs_index.is_some_and(|i| groups.maps[i].conservative.is_some()) && (coverage_to_color || stages.iter().any(|s| s.stage == Stage::Fragment && s.info.builtins_in.iter().any(|b| b == "gl_SampleMaskIn")));
        let post_depth = sample_mask_offsets && fs_index.is_some_and(|i| groups.maps[i].dst.post_depth && !groups.maps[i].dst.tile.is_empty());
        let g = Graphics {
            vs,
            fs,
            group_fs,
            fs_source,
            target_width: width,
            layout: pl,
            base,
            dynamic,
            static_viewports: st.viewports(),
            static_scissors: st.scissors(),
            static_blend_constants: cb.map_or([0.0; 4], |c| c.constants),
            uses_const_alpha,
            static_stencil,
            stencil_test,
            static_bias: (bias_c, bias_s, bias_clamp),
            static_bias_shader: bias_shader,
            static_bias_enable,
            static_bias_constant: rs.map_or(0.0, |r| r.bias_constant),
            static_bias_repr: rs.and_then(|r| r.bias_representation),
            static_depth,
            static_stencil_ops,
            has_depth,
            has_stencil,
            rasterizer_discard: rs.is_some_and(|r| r.discard),
            raster_stream: rs.map_or(0, |r| r.stream),
            static_cull_both: cull == VK_CULL_MODE_FRONT_AND_BACK,
            fan,
            uses_draw_id: stages[vs_index].info.builtins_in.iter().any(|b| b == "gl_DrawID"),
            reads_base: stages[vs_index].info.builtins_in.iter().any(|b| b == "gl_BaseVertex" || b == "gl_BaseInstance"),
            uses_view_index: stages.iter().filter(|s| s.stage != Stage::Fragment).any(|s| s.info.builtins_in.iter().any(|b| b == "gl_ViewIndex")),
            vertex,
            vs_inputs,
            vs_input_kinds,
            robust_vertex: stages[vs_index].robust.vertex,
            static_targets,
            slot_attachment,
            static_logic,
            static_logic_op,
            static_bounds,
            static_bounds_range,
            static_advanced: cb.and_then(|c| c.advanced).unwrap_or((true, true, 0)),
            soft_depth: soft_location.is_some(),
            static_clamp,
            static_clip: clip_state,
            static_neg_one: st.depth_neg_one(),
            static_clamp_range: st.depth_clamp_range(),
            static_discard: st.discard.clone(),
            static_swizzles,
            static_w_scaling_enable,
            static_w_scalings,
            static_exclusive_count: st.viewport.as_ref().map_or(0, |v| v.exclusive_count),
            static_exclusive: st.viewport.as_ref().map_or_else(Vec::new, |v| v.exclusive_scissors.clone()),
            static_fragment_rate: st.fragment_rate.unwrap_or_default(),
            samples,
            static_sample_mask: ms.map_or(!0, |m| m.sample_mask),
            static_sample_locations: ms.and_then(|m| m.locations.clone()),
            static_sample_locations_enable: ms.is_some_and(|m| m.locations_enable),
            sample_shading: ms.is_some_and(|m| m.sample_shading),
            min_sample_shading: ms.map_or(0.0, |m| m.min_sample_shading),
            writes_sample_mask,
            fs_sample_free: fs_index.is_none_or(|i| crate::native_ms::fragment_sample_free(&stages[i].info, &stages[i].words)),
            static_alpha_to_coverage: ms.is_some_and(|m| m.alpha_to_coverage),
            static_alpha_to_one: ms.is_some_and(|m| m.alpha_to_one),
            static_coverage_to_color: ms.is_some_and(|m| m.coverage_to_color),
            static_coverage_location: ms.map_or(0, |m| m.coverage_location),
            pull: pull_source,
            vs_capture: capture,
            tes_stores,
            writes_cull,
            routes_layer,
            routes_viewport,
            exports_stencil,
            exports_depth,
            round_depth: round_max.is_some(),
            round_fs,
            reads_primitive_id,
            ms_once: fs_index.is_some_and(|i| groups.maps[i].ms_cache.is_some()),
            sample_mask_offsets,
            post_depth,
            early: match (early_mode, fs_index.is_some_and(|i| groups.maps[i].dst.early)) {
                (Some(update_first), true) => Some(Early {
                    update_first,
                    // (A fragment outside the clip distances of an adapter without them updates nothing either; one whose depth is not
                    // clipped updates the depth the vertices sent, see `vk_shader::DEPTH_SOFT`.)
                    empty_fs: match (update_first, soft_written.or(clip_location)) {
                        (true, Some(_)) => Some(dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk early updates".to_string(), wgsl: vk_shader::soft_depth_module(soft_written, clip_location, ENTRY_POINT) })),
                        (true, None) => Some(module_for(dev, &empty_fragment()?, &BindingMap::default(), "vk early updates")?),
                        _ => None,
                    },
                }),
                _ => None,
            },
            serial_prims: dual_in_shader || early_mode.is_some() && fs_index.is_some_and(|i| groups.maps[i].dst.early)
                || post_depth
                || stages.iter().any(|s| {
                s.stage == Stage::Fragment
                    && (s.info.tile.coherent()
                        || s.info.interlock
                        || (cb.is_some_and(|c| c.ordered) || ds.is_some_and(|d| d.ordered != 0))
                            && s.info.resources.iter().any(|r| matches!(r.kind, vk_shader::ResourceKind::InputAttachment { .. })))
            }),
            writes_point_size,
            reads_point_coord,
            static_line_width: rs.map_or(1.0, |r| r.line_width),
            static_line_mode: rs.map_or(VK_LINE_RASTERIZATION_MODE_DEFAULT, |r| r.line_mode),
            static_stipple_enable: rs.is_some_and(|r| r.stipple_enable),
            static_stipple: rs.map_or((1, 0xffff), |r| (r.stipple_factor, r.stipple_pattern)),
            line_coord: groups.maps.iter().any(|m| m.line_varying.is_some()),
            geom,
            mesh,
            static_polygon: rs.map_or(VK_POLYGON_MODE_FILL, |r| r.polygon_mode),
            static_topology: ia.map_or(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, |i| i.topology),
            static_restart: ia.is_some_and(|i| i.restart),
            static_provoking_last: rs.is_some_and(|r| r.provoking_last),
            conservative: groups.maps.iter().any(|m| m.conservative.is_some()),
            static_conservative: rs.map_or(VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, |r| r.conservative),
            static_overestimation: rs.map_or(0.0, |r| r.extra_overestimation),
            static_input: st.vertex_input.clone(),
            xfb: stages[last_index].info.xfb.clone(),
            tess,
            variants: Mutex::new(Default::default()),
        };
        // Create the default variant now so that errors show up at pipeline creation. (Not for a vertex input no WebGPU vertex
        // stage takes, a 64-bit attribute or more buffers or attributes than it has: the draws of such a pipeline are pulled,
        // and a pipeline with a vertex state of its own would not be valid. The locations are the shader's, also when the vertex
        // input is dynamic.)
        let limits = dev.adapter.limits();
        let (max_buffers, max_attributes) = (limits.max_vertex_buffers as usize, limits.max_vertex_attributes as usize);
        let pulled_only = (g.tess.is_none() && crate::gfxstate::locations_exceed(&g.vs_inputs, max_attributes))
            || (!g.dynamic.vertex_input
                && g.static_input.as_ref().is_some_and(|vi| vi.needs_pull(&g.vs_inputs) || vi.exceeds_vertex_limits(&g.vs_inputs, max_buffers, max_attributes, g.dynamic.vertex_stride)));
        if !pulled_only {
            g.variant(dev, &VariantKey::default_for(&g), &g.layout);
        }
        let arena_source = arena_source.filter(|_| groups.arena_buffers).map(|s| WideSource::Graphics(layout.clone(), s, st.clone()));
        let plain_lookups = has_plain_lookups(&g.vs) || g.fs.iter().chain(&g.group_fs).any(has_plain_lookups);
        Ok(Arc::new(Pipeline {
            wide_source,
            wide_made: Default::default(),
            arena_source,
            arena_made: Default::default(),
            bindless: groups.bindless.clone().map(|tables| BindlessPlan { tables }),
            dev: dev.clone(),
            id: dev.next_id(),
            layout,
            bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS,
            groups: groups.specs,
            state_group: groups.state_group,
            arena_buffers: groups.arena_buffers,
            reads_addresses: stages.iter().any(|s| s.info.bda),
            state_records: groups.state_records,
            push_banks: groups.push_banks,
            reads_clock: groups.reads_clock,
            pair_records: groups.pair_records,
            sampler_pairs: groups.sampler_pairs,
            element_pairs: groups.element_pairs,
            plain_lookups,
            kind: Kind::Graphics(Box::new(g)),
            compute_module: None,
            alt: Mutex::new(HashMap::new()),
            plain_made: Default::default(),
            sparse,
            aliased: aliased.filter(|_| !groups.arena_buffers),
            formats,
            heap_arrays: arrays,
            workgroup_memory: 0,
        }))
    }
}

impl VariantKey {
    /// The key of a draw that has no dynamic state of its own and no index buffer.
    pub fn default_for(g: &Graphics) -> VariantKey {
        VariantKey {
            strip_index: None,
            bias: (0, 0, 0),
            bias_ranged: false,
            stencil_masks: g.base.depth_stencil.as_ref().map_or((0, 0), |d| (d.stencil_read_mask, d.stencil_write_mask)),
            cull: 0,
            unfilt: 0,
            pulled: 0,
            group: 0,
            fit: None,
            ds_only: false,
            depth_map: false,
            round_depth: false,
            native_ms: 0,
            count: None,
            plain: 0,
            dynamic: DynamicDraw::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_blocks_kept_as_uniform_buffers_are_the_best_fit() {
        // Two inline blocks, an array of eleven blocks and three more blocks, against twelve uniform buffers: the array and one
        // block stay, the four others are bound as storage (converting the array would take eleven storage buffers).
        let blocks = [(1, 4, 1), (1, 5, 1), (6, 0, 11), (8, 0, 1), (12, 3, 1), (14, 1, 1)];
        let kept = super::keep_best(&blocks, 12);
        assert_eq!(kept, 0b101);
        assert_eq!(super::keep_best(&blocks, 16), 0b111111);
        // An array larger than the limit is never kept; nothing fits a limit of zero.
        assert_eq!(super::keep_best(&[(0, 0, 20), (0, 1, 2)], 12), 0b10);
        assert_eq!(super::keep_best(&blocks, 0), 0);
    }

    use super::*;

    #[test]
    fn the_storage_images_past_a_stages_storage_textures_are_bound_as_buffers() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let stage = |resources: Vec<(u32, u32, u32, ResourceKind)>| {
            let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
            info.resources = resources.into_iter().map(|(set, binding, count, kind)| Resource { set, binding, count, kind, sparse: false }).collect();
            StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), info)
        };
        let limit = dev.adapter.limits().max_storage_textures_per_shader_stage as u32;
        let facts = || vk_shader::ImageFacts { sample_type: SampleKind::Float, dim: ImageDim::D2, arrayed: false, multisampled: false, format: Some("rgba8unorm".into()) };
        let image = || ResourceKind::StorageImage(facts(), StorageAccess::WriteOnly);
        // As many single images as the stage may have stay.
        let fits = stage((0..limit).map(|b| (0, b, 1, image())).collect());
        assert!(spilled_images(&dev, &[fits]).is_empty());
        // One more does not: a storage texel buffer counts as one too.
        let mut over: Vec<_> = (0..limit).map(|b| (0, b, 1, image())).collect();
        over.push((1, 0, 1, ResourceKind::StorageTexelBuffer(facts(), StorageAccess::ReadOnly)));
        let spilled = spilled_images(&dev, &[stage(over)]);
        assert_eq!((0..limit).filter(|b| spilled.contains(0, *b)).count() + usize::from(spilled.contains(1, 0)), 1);
        // An array may hold one image in several elements, which WebGPU does not bind for writing twice: it is always a buffer.
        let array = spilled_images(&dev, &[stage(vec![(0, 0, 2, image()), (0, 1, 1, image())])]);
        assert!(array.contains(0, 0) && !array.contains(0, 1));
    }

    #[test]
    fn the_arrays_of_images_bound_as_buffers_always_share_a_buffer() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let stage = |resources: Vec<(u32, u32, u32, ResourceKind)>| {
            let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
            info.resources = resources.into_iter().map(|(set, binding, count, kind)| Resource { set, binding, count, kind, sparse: false }).collect();
            StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), info)
        };
        let facts = || vk_shader::ImageFacts { sample_type: SampleKind::Uint, dim: ImageDim::D2, arrayed: false, multisampled: false, format: Some("r32uint".into()) };
        let image = || ResourceKind::BufferedStorageImage(facts());
        // An array of any length shares one buffer (its elements may be one image); a single image has its own.
        let pooled = pooled_images(&dev, &[stage(vec![(0, 0, 1, image()), (0, 1, 2, image())])]);
        assert!(pooled.contains(0, 1) && !pooled.contains(0, 0));
        // A binding pooled for one stage is pooled for all of them.
        let both = pooled_images(&dev, &[stage(vec![(0, 0, 3, image())]), stage(vec![(0, 0, 3, image()), (0, 1, 2, image())])]);
        assert!(both.contains(0, 0) && both.contains(0, 1));
        // The storage texel buffers bound as buffers are arrays of the same kind.
        let pooled = pooled_images(&dev, &[stage(vec![(0, 0, 4, ResourceKind::BufferedTexelBuffer(facts()))])]);
        assert!(pooled.contains(0, 0));
    }

    #[test]
    fn the_elements_of_a_pooled_array_of_texel_buffers_have_one_slot_too() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let facts = vk_shader::ImageFacts { sample_type: SampleKind::Float, dim: ImageDim::D1, arrayed: false, multisampled: false, format: Some("r8unorm".into()) };
        let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
        info.resources = vec![Resource { set: 0, binding: 0, count: 16, kind: ResourceKind::BufferedTexelBuffer(facts), sparse: false }];
        let mut stage = StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), info);
        stage.robust.pooled_images.insert(0, 0);
        let binding = crate::descriptor::LayoutBinding { binding: 0, ty: VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, count: 16, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: vec![binding] });
        let layout = PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, &[stage], None, FragmentKnobs::default()).ok().expect("builds");
        let entries: Vec<&GroupEntry> = groups.specs.iter().flat_map(|g| g.entries.iter()).collect();
        // Every element has its entry and the slot of the first, so that the group binds one buffer for all sixteen.
        assert_eq!(entries.len(), 16);
        assert!(entries.iter().all(|e| e.slot == entries[0].slot && e.pooled && e.kind == EntryKind::BufferedTexelBuffer));
        let storage = |e: &&BindGroupLayoutEntry| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage, .. });
        assert_eq!(groups.specs.iter().flat_map(|g| g.desc.entries.iter()).filter(storage).count(), 1);
        assert_eq!(groups.state_records.iter().filter(|r| r.1 == 0).count(), 16);
    }

    #[test]
    fn the_elements_of_a_pooled_array_have_one_slot_and_the_entries_of_one_buffer() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let facts = vk_shader::ImageFacts { sample_type: SampleKind::Uint, dim: ImageDim::D2, arrayed: false, multisampled: false, format: Some("r32uint".into()) };
        let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
        info.resources = vec![
            Resource { set: 0, binding: 0, count: 5, kind: ResourceKind::BufferedStorageImage(facts.clone()), sparse: false },
            Resource { set: 0, binding: 1, count: 3, kind: ResourceKind::BufferedStorageImage(facts), sparse: false },
        ];
        let mut stage = StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), info);
        stage.robust.pooled_images.insert(0, 0);
        let binding = |binding, count| crate::descriptor::LayoutBinding { binding, ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, count, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: vec![binding(0, 5), binding(1, 3)] });
        let layout = PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, &[stage], None, FragmentKnobs::default()).ok().expect("builds");
        let entries: Vec<&GroupEntry> = groups.specs.iter().flat_map(|g| g.entries.iter()).collect();
        let of = |binding| entries.iter().filter(|e| e.binding == binding).collect::<Vec<_>>();
        // Every element has its entry (the elements of the pooled array the slot of the first), and the array that is not pooled has a slot each.
        assert_eq!((of(0).len(), of(1).len()), (5, 3));
        assert!(of(0).iter().all(|e| e.slot == of(0)[0].slot && e.pooled));
        assert!(of(1).iter().enumerate().all(|(i, e)| e.slot == of(1)[0].slot + i as u32 && !e.pooled));
        let storage = |e: &&BindGroupLayoutEntry| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage, .. });
        assert_eq!(groups.specs.iter().flat_map(|g| g.desc.entries.iter()).filter(storage).count(), 1 + 3);
        // The records are the elements', all of them.
        assert_eq!(groups.state_records.iter().filter(|r| r.1 == 0).count(), 5);
    }

    /// A compute stage whose analysis has the resources `resources` (set, binding, count, kind), over the fixture module (not a module that uses them).
    fn stage_of(resources: Vec<(u32, u32, u32, ResourceKind)>) -> StageSetup {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
        info.resources = resources.into_iter().map(|(set, binding, count, kind)| Resource { set, binding, count, kind, sparse: false }).collect();
        StageSetup::new(Stage::Compute, words, "main".into(), HashMap::new(), info)
    }

    #[test]
    fn the_tensors_past_a_stages_storage_buffers_are_pooled() {
        let dev = crate::testutil::test_device();
        // (The state buffer and the buffers the capture takes are the stage's own.)
        let room = dev.adapter.limits().max_storage_buffers_per_shader_stage as u32 - 1 - crate::instance::CAPTURE_STORAGE as u32;
        let tensor = |written: bool| ResourceKind::Tensor { writable: written };
        let tensors = |n: u32| (0..n).map(|i| (0, i, 1, tensor(i % 4 == 0))).collect::<Vec<_>>();
        // As many tensors as the stage has storage buffers left fit, one more does not.
        assert!(!pooled_tensors(&dev, &[stage_of(tensors(room))]));
        assert!(pooled_tensors(&dev, &[stage_of(tensors(room + 1))]));
        // The storage buffers beside them count, and the elements of an array of tensors are one each.
        let mut mixed = tensors(room - 1);
        mixed.push((1, 0, 2, ResourceKind::StorageBuffer { size: 16, writable: false }));
        assert!(pooled_tensors(&dev, &[stage_of(mixed)]));
        assert!(!pooled_tensors(&dev, &[stage_of(vec![(0, 0, 1, tensor(false)), (0, 1, 1, ResourceKind::StorageBuffer { size: 16, writable: true })])]));
        assert!(pooled_tensors(&dev, &[stage_of(vec![(0, 0, room + 1, tensor(true))])]));
        // A stage with no tensors pools nothing, and the other stage's tensors are pooled for the pipeline.
        assert!(!pooled_tensors(&dev, &[stage_of(vec![(0, 0, 1, ResourceKind::StorageBuffer { size: 16, writable: true })])]));
        assert!(pooled_tensors(&dev, &[stage_of(tensors(room + 1)), stage_of(Vec::new())]));
        // The sixteen tensors of a stage that the CTS requires (and the most a stage reports) are pooled.
        assert!(room < 16);
        assert!(pooled_tensors(&dev, &[stage_of(tensors(16))]));
        assert!(pooled_tensors(&dev, &[stage_of(tensors(crate::tensor::MAX_STAGE_TENSORS))]));
        // (Each takes two state records, of the pipeline's: the limit leaves half of them to other descriptors.)
        assert!(crate::tensor::MAX_STAGE_TENSORS >= 16 && 2 * crate::tensor::MAX_STAGE_TENSORS as usize <= MAX_STATE_RECORDS / 2);
    }

    #[test]
    fn a_long_array_of_tensors_updated_after_binding_is_pooled_with_records_for_every_element() {
        let dev = crate::testutil::test_device();
        // An array of as many tensors as a shader declares (the frontend's most elements of an array), far past the few bound one by one.
        let n = 4096u32;
        let mut stage = stage_of(vec![(0, 0, n, ResourceKind::Tensor { writable: true })]);
        stage.robust.pooled_tensors = pooled_tensors(&dev, std::slice::from_ref(&stage));
        assert!(stage.robust.pooled_tensors);
        let binding = crate::descriptor::LayoutBinding { binding: 0, ty: VK_DESCRIPTOR_TYPE_TENSOR_ARM, count: n, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT };
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, bindings: vec![binding] });
        let layout = PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, std::slice::from_ref(&stage), None, FragmentKnobs::default()).ok().expect("builds");
        // Every element has its entry in the pool and its two records.
        assert_eq!(groups.specs.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::Tensor && e.pooled).count(), n as usize);
        assert_eq!(groups.state_records.len(), 2 * n as usize);
        assert!(2 * n as usize <= MAX_ARENA_STATE_RECORDS);
    }

    #[test]
    fn the_tensors_of_a_pooled_pipeline_are_entries_of_one_binding_with_two_state_records_each() {
        let dev = crate::testutil::test_device();
        let limits = dev.adapter.limits();
        // Sixteen tensors in two sets, four of them written, in one stage.
        let tensor = |i: u32| ResourceKind::Tensor { writable: i % 4 == 0 };
        let resources: Vec<_> = (0..16u32).map(|i| (i / 8, i % 8, 1, tensor(i))).collect();
        let mut stage = stage_of(resources);
        stage.robust.pooled_tensors = pooled_tensors(&dev, std::slice::from_ref(&stage));
        assert!(stage.robust.pooled_tensors);
        let binding = |binding| crate::descriptor::LayoutBinding { binding, ty: VK_DESCRIPTOR_TYPE_TENSOR_ARM, count: 1, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let sets: Vec<_> = (0..2).map(|_| Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: (0..8).map(binding).collect() })).collect();
        let layout = PipelineLayout { id: dev.next_id(), sets, push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, std::slice::from_ref(&stage), None, FragmentKnobs::default()).ok().expect("builds");
        let entries: Vec<&GroupEntry> = groups.specs.iter().flat_map(|g| g.entries.iter()).collect();
        // Every tensor has its entry, in the state group, with the slot of the first; the group binds one buffer for all sixteen.
        assert_eq!(entries.len(), 16);
        assert!(entries.iter().all(|e| e.kind == EntryKind::Tensor && e.pooled && e.slot == entries[0].slot));
        assert_eq!(entries.iter().filter(|e| e.writable).count(), 4);
        assert!(groups.specs.iter().enumerate().all(|(g, spec)| spec.entries.is_empty() || g as u32 == groups.state_group));
        let storage = |e: &&BindGroupLayoutEntry| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage | BufferBindingType::ReadOnlyStorage, .. });
        let bound: Vec<&BindGroupLayoutEntry> = groups.specs.iter().flat_map(|g| g.desc.entries.iter()).filter(storage).collect();
        // (The pool, and the state buffer, and the draw block when the pipeline has one.)
        assert_eq!(bound.len(), 2 + usize::from(groups.specs.iter().any(|g| g.draw_bytes > 0)));
        assert!(bound.len() <= limits.max_storage_buffers_per_shader_stage as usize);
        let pool = bound.iter().find(|e| e.binding == entries[0].slot).expect("the pool");
        assert!(matches!(pool.ty, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, .. }), "{:?}", pool.ty);
        // Two records for each: the key twice, the shape's first.
        assert_eq!(groups.state_records.len(), 32);
        for (i, r) in groups.state_records.chunks(2).enumerate() {
            assert_eq!((r[0], r[1]), ((i as u32 / 8, i as u32 % 8, 0), (i as u32 / 8, i as u32 % 8, 0)));
        }
        let map = &groups.maps[0];
        assert_eq!(map.state_records, 32);
        assert!(map.robust.pooled_tensors);
        assert_eq!(map.entries.len(), 16);
        for (i, e) in map.entries.iter().enumerate() {
            assert_eq!((e.set, e.binding, e.element, e.group, e.resource, e.state), (i as u32 / 8, i as u32 % 8, 0, groups.state_group, entries[0].slot, Some(2 * i as u32)));
            // (The pool is writable for all of them.)
            assert!(!e.read_only, "{e:?}");
        }
        // Without a tensor that is written the pool is read-only.
        let mut stage = stage_of((0..16u32).map(|i| (i / 8, i % 8, 1, ResourceKind::Tensor { writable: false })).collect());
        stage.robust.pooled_tensors = true;
        let groups = build_groups(&dev, &layout, std::slice::from_ref(&stage), None, FragmentKnobs::default()).ok().expect("builds");
        let pool = groups.specs.iter().flat_map(|g| g.desc.entries.iter()).find(|e| e.binding == groups.specs.iter().flat_map(|g| g.entries.iter()).next().unwrap().slot).expect("the pool");
        assert!(matches!(pool.ty, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, .. }), "{:?}", pool.ty);
        assert!(groups.maps[0].entries.iter().all(|e| e.read_only));
        // A pipeline that does not pool binds a buffer for each tensor.
        let mut stage = stage_of((0..16u32).map(|i| (i / 8, i % 8, 1, ResourceKind::Tensor { writable: false })).collect());
        stage.robust.pooled_tensors = false;
        let groups = build_groups(&dev, &layout, std::slice::from_ref(&stage), None, FragmentKnobs::default()).ok().expect("builds");
        assert!(groups.specs.iter().flat_map(|g| g.entries.iter()).all(|e| !e.pooled));
        assert_eq!(groups.specs.iter().flat_map(|g| g.desc.entries.iter()).filter(storage).count(), 16 + 1);
        assert_eq!(groups.state_records.len(), 16);
    }

    #[test]
    fn the_elements_of_a_pooled_array_of_tensors_have_the_slot_of_the_first_tensor_and_records_of_their_own() {
        let dev = crate::testutil::test_device();
        let mut stage = stage_of(vec![(0, 0, 1, ResourceKind::Tensor { writable: false }), (0, 1, 5, ResourceKind::Tensor { writable: true }), (0, 2, 1, ResourceKind::StorageBuffer { size: 16, writable: true })]);
        stage.robust.pooled_tensors = true;
        let binding = |binding, ty, count| crate::descriptor::LayoutBinding { binding, ty, count, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let bindings = vec![binding(0, VK_DESCRIPTOR_TYPE_TENSOR_ARM, 1), binding(1, VK_DESCRIPTOR_TYPE_TENSOR_ARM, 5), binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1)];
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings });
        let layout = PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, std::slice::from_ref(&stage), None, FragmentKnobs::default()).ok().expect("builds");
        let entries: Vec<&GroupEntry> = groups.specs.iter().flat_map(|g| g.entries.iter()).collect();
        let tensors: Vec<&&GroupEntry> = entries.iter().filter(|e| e.kind == EntryKind::Tensor).collect();
        assert_eq!(tensors.len(), 6);
        assert!(tensors.iter().all(|e| e.pooled && e.slot == tensors[0].slot));
        // The storage buffer next to them is a binding of its own.
        let buffer = entries.iter().find(|e| e.kind == EntryKind::StorageBuffer).expect("the buffer");
        assert!(!buffer.pooled && buffer.slot != tensors[0].slot);
        // Their records: the key of each element twice, in the order of the elements.
        assert_eq!(groups.state_records.len(), 12);
        assert_eq!(groups.state_records[2..12].iter().map(|r| r.2).collect::<Vec<_>>(), vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
        let map = &groups.maps[0];
        assert_eq!(map.entries.iter().filter(|e| e.binding == 1).map(|e| e.state).collect::<Vec<_>>(), (0..5).map(|i| Some(2 + 2 * i)).collect::<Vec<_>>());
        // (The tensor that is read only is in the writable pool, and the buffer is not.)
        assert!(map.entries.iter().filter(|e| e.binding < 2).all(|e| !e.read_only));
        assert!(map.entries.iter().find(|e| e.binding == 2).is_some_and(|e| !e.read_only && e.state.is_none()));
    }

    #[test]
    fn the_longest_arrays_of_textures_are_pooled_until_a_stage_fits() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let sampled = dev.adapter.limits().max_sampled_textures_per_shader_stage as u32;
        let room = if sampled <= 16 { sampled } else { sampled - crate::instance::RESERVED_SAMPLED };
        let facts_of = |sample_type| vk_shader::ImageFacts { sample_type, dim: ImageDim::D2, arrayed: false, multisampled: false, format: None };
        let facts = |multisampled| vk_shader::ImageFacts { multisampled, ..facts_of(SampleKind::Sint) };
        let stage = |resources: Vec<(u32, u32, u32, ResourceKind)>| {
            let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
            info.resources = resources.into_iter().map(|(set, binding, count, kind)| Resource { set, binding, count, kind, sparse: false }).collect();
            StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), info)
        };
        let image = || ResourceKind::SampledImage(facts(false));
        // A stage that fits pools nothing, whatever its arrays.
        let fits = stage(vec![(0, 0, room, image())]);
        assert_eq!(pool_plan(&dev, std::slice::from_ref(&fits)).from, 0);
        assert_eq!(exceeds_stage_limits(&dev, std::slice::from_ref(&fits)), None);
        // One that does not pools the longest array: one texture of the stage, so the others fit next to it.
        let over = stage(vec![(0, 0, room, image()), (0, 1, 3, image()), (0, 2, 5, image())]);
        assert!(exceeds_stage_limits(&dev, std::slice::from_ref(&over)).is_none(), "the pooled arrays are one texture each");
        assert_eq!(pool_plan(&dev, std::slice::from_ref(&over)).from, room);
        // Several arrays are pooled while the stage still does not fit, the longest first, and the arrays as long as the shortest one pooled
        // are pooled too.
        let two = stage(vec![(0, 0, room, image()), (0, 1, room, image()), (0, 2, 2, image())]);
        assert_eq!(pool_plan(&dev, std::slice::from_ref(&two)).from, room);
        // The threshold of the stages is the lowest of theirs.
        let low = stage(vec![(0, 0, room - 1, image()), (0, 1, room - 1, image()), (0, 2, 4, image())]);
        assert_eq!(pool_plan(&dev, &[low, over.clone()]).from, room - 1);
        // Integer textures lose their samplers when a stage has more than WebGPU has, whatever the length of their arrays; the float ones keep theirs.
        let samplers = dev.adapter.limits().max_samplers_per_shader_stage as u32;
        let int = |binding| (0, binding, 1, ResourceKind::CombinedImageSampler(facts_of(SampleKind::Sint)));
        let many = stage((0..=samplers).map(int).collect());
        let plan = pool_plan(&dev, std::slice::from_ref(&many));
        assert!(plan.sampler_less);
        assert_eq!(plan.cost(&many.info).1, 0);
        let float = stage((0..=samplers).map(|b| (0, b, 1, ResourceKind::CombinedImageSampler(facts_of(SampleKind::Float)))).collect());
        let plan = pool_plan(&dev, std::slice::from_ref(&float));
        assert!(!plan.sampler_less);
        assert_eq!(plan.cost(&float.info).1, 0);
        // An array of multisampled textures is read by hand like the others.
        let ms = stage(vec![(0, 0, 2 * room, ResourceKind::SampledImage(facts(true)))]);
        assert_eq!(pool_plan(&dev, std::slice::from_ref(&ms)).from, 2 * room);
        assert_eq!(exceeds_stage_limits(&dev, std::slice::from_ref(&ms)), None);
        // An array too long to bind is, whatever the stage binds; and its samplers with it.
        let long = stage(vec![(0, 0, BINDLESS_ALWAYS_FROM, ResourceKind::Sampler { comparison: false })]);
        assert_eq!(pool_plan(&dev, std::slice::from_ref(&long)).from, 1);
    }

    #[test]
    fn the_arrays_of_textures_read_by_hand_bind_nothing_and_have_a_table() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let facts = |sample_type| vk_shader::ImageFacts { sample_type, dim: ImageDim::D2, arrayed: false, multisampled: false, format: None };
        let mut info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
        info.resources = vec![
            Resource { set: 0, binding: 0, count: 5, kind: ResourceKind::CombinedImageSampler(facts(SampleKind::Float)), sparse: false },
            Resource { set: 0, binding: 1, count: 3, kind: ResourceKind::SampledImage(facts(SampleKind::Float)), sparse: false },
        ];
        let mut stage = StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), info);
        stage.robust.pool_textures_from = 4;
        let binding = |binding, ty, count| crate::descriptor::LayoutBinding { binding, ty, count, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let bindings = vec![binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5), binding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3)];
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings });
        let layout = PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, &[stage], None, FragmentKnobs::default()).ok().expect("builds");
        // The textures bound are the three of the shorter array; the table and the texels are the two storage buffers of the stage.
        let textures = groups.specs.iter().flat_map(|g| g.desc.entries.iter()).filter(|e| matches!(e.ty, BindingType::Texture { .. })).count();
        assert_eq!(textures, 3);
        assert!(groups.pair_records.is_empty());
    }

    #[test]
    fn the_draw_of_a_pipeline_whose_stage_runs_as_a_pass_sees_no_compute_bindings_but_dynamic_buffers() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let info = vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes");
        // (The vertex stage pulls its vertices: it runs as a compute pass, binding the groups of its own.)
        let mut stage = StageSetup::new(Stage::Vertex, words.clone(), "main".into(), HashMap::new(), info);
        stage.pulled = true;
        let binding = |binding, ty| crate::descriptor::LayoutBinding { binding, ty, count: 1, stages: VK_SHADER_STAGE_VERTEX_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let bindings = vec![
            binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC),
            binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            binding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC),
        ];
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings });
        let layout = PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None };
        let groups = build_groups(&dev, &layout, &[stage], None, FragmentKnobs::default()).ok().expect("builds");
        let entries: Vec<&BindGroupLayoutEntry> = groups.specs.iter().flat_map(|g| g.desc.entries.iter()).collect();
        let dynamic = |e: &BindGroupLayoutEntry| matches!(e.ty, BindingType::Buffer { has_dynamic_offset: true, .. });
        // No binding is visible to the compute stage the draw does not have, so none counts against its limits ...
        assert!(entries.iter().all(|&e| e.visibility & shader_stage::COMPUTE == 0 || dynamic(e)));
        // ... and none is visible to no stage at all, if it is a dynamic buffer (the offsets of the others would be wrong).
        assert!(entries.iter().filter(|&&e| dynamic(e)).count() >= 2 && entries.iter().filter(|&&e| dynamic(e)).all(|e| e.visibility != 0));
        assert!(entries.iter().any(|&e| !dynamic(e) && e.visibility == 0));
    }

    #[test]
    fn a_pipeline_names_the_aspects_of_its_depth_stencil_format_it_leaves_out_by_undefined_formats() {
        let unused = |depth: VkFormat, stencil: VkFormat| {
            // SAFETY: plain data; the fields that matter are set below.
            let mut rendering: VkPipelineRenderingCreateInfo = unsafe { core::mem::zeroed() };
            rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
            rendering.depthAttachmentFormat = depth;
            rendering.stencilAttachmentFormat = stencil;
            let mut ci: VkGraphicsPipelineCreateInfo = unsafe { core::mem::zeroed() };
            ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            ci.pNext = &rendering as *const _ as *const core::ffi::c_void;
            // SAFETY: a valid create info.
            let t = unsafe { targets_of(&ci) }.unwrap().expect("the info states attachments");
            (t.unused_aspects, t.has_depth(), t.has_stencil())
        };
        let both = VK_FORMAT_D24_UNORM_S8_UINT;
        assert_eq!(unused(both, both), (0, true, true));
        assert_eq!(unused(both, VK_FORMAT_UNDEFINED), (VK_IMAGE_ASPECT_STENCIL_BIT, true, false));
        assert_eq!(unused(VK_FORMAT_UNDEFINED, both), (VK_IMAGE_ASPECT_DEPTH_BIT, false, true));
        // (A format of one aspect has no other to leave out.)
        assert_eq!(unused(VK_FORMAT_D32_SFLOAT, VK_FORMAT_UNDEFINED), (VK_IMAGE_ASPECT_STENCIL_BIT, true, false));
        assert_eq!(unused(VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED), (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, false, false));
    }

    #[test]
    fn early_tests_are_the_modules_where_a_shader_has_effects_they_decide() {
        let words = |name: &str| -> Vec<u32> {
            let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures").join(name)).expect("fixture");
            bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let info = |name: &str| vk_shader::analyze(&words(name), "main", Stage::Fragment).expect("analyzes");
        // The updates of depth and stencil come ahead of a shader that declares the mode; the late tests' stay with one that declares both.
        assert_eq!(early_mode(&info("early.frag.spv")), Some(true));
        // (The early and late shader discards, as the fixture does: the early tests' updates are ahead of it.)
        let mut counts = info("early_late.frag.spv");
        assert_eq!(early_mode(&counts), Some(true));
        counts.discards = false;
        assert_eq!(early_mode(&counts), Some(false));
        // Nothing for a shader whose effects the tests do not decide, or one that replaces the depth the early tests of both are made of.
        assert_eq!(early_mode(&empty_fragment().expect("the module analyzes").info), None);
        assert_eq!(early_mode(&info("tile_image.frag.spv")), None);
        let mut exports = info("early_late.frag.spv");
        exports.builtins_out.push("gl_FragDepth".to_string());
        assert_eq!(early_mode(&exports), None);
        let mut replaces = info("early_late.frag.spv");
        replaces.depth_replacing = true;
        assert_eq!(early_mode(&replaces), None);
        let mut stencil = info("early.frag.spv");
        stencil.builtins_out.push("gl_FragStencilRefARB".to_string());
        assert_eq!(early_mode(&stencil), None);
        // A discard alone is enough for the mode with the updates ahead (the update is the observable part), not for the late one.
        let mut discards = info("early.frag.spv");
        discards.effects = false;
        assert_eq!(early_mode(&discards), Some(true));
        let mut late = info("early_late.frag.spv");
        late.effects = false;
        assert_eq!(early_mode(&late), None);
        // A sample mask stops fragments as a discard does.
        let mut masks = counts;
        masks.builtins_out.push("gl_SampleMask".to_string());
        assert_eq!(early_mode(&masks), Some(true));
    }

    #[test]
    fn the_empty_fragment_shader_has_an_entry_point_and_no_outputs() {
        let stage = empty_fragment().expect("the module analyzes");
        assert_eq!(stage.entry, "main");
        assert!(stage.info.outputs.is_empty() && stage.info.resources.is_empty());
    }

    #[test]
    fn a_color_target_has_the_components_of_its_texture() {
        use TextureFormat as T;
        let formats = [T::R8Unorm, T::Rg8Unorm, T::Rgba8Unorm, T::Bgra8Unorm, T::Rgb10a2Unorm, T::Rg11b10Ufloat, T::Rgba32Float, T::R32Uint, T::Rg16Float];
        assert_eq!(formats.map(container_components), [1, 2, 4, 4, 4, 3, 4, 1, 2]);
    }

    #[test]
    fn attachment_locations_choose_the_target_slot() {
        let rgba = formats::format_info(VK_FORMAT_R8G8B8A8_UNORM);
        let targets = Targets::new(vec![rgba, rgba, rgba], None, 1);
        assert_eq!((targets.slot(0), targets.slot(2)), (Some(0), Some(2)), "no mapping is the identity");
        // Attachment 0 is written through location 2, 1 through 0, 2 is not written.
        let t = targets.clone().with_locations(&[2, 0, VK_ATTACHMENT_UNUSED]);
        assert_eq!((t.slot(0), t.slot(1), t.slot(2)), (Some(2), Some(0), None));
        // The identity mapping is stored as none, so that it keys the same pipelines.
        assert!(targets.clone().with_locations(&[0, 1, 2]).locations.is_empty());
        // Attachments past the mapping keep their own location.
        assert_eq!(Targets::slot_in(&[1, 0], 5), Some(5));
    }

    #[test]
    fn a_pipeline_is_fitted_to_the_attachments_of_the_pass() {
        use TextureFormat as T;
        let uint = formats::format_info(VK_FORMAT_R8G8B8A8_UINT);
        let target = |format| Some(ColorTargetState { format, blend: None, write_mask: 0xF });
        let depth = |format| DepthStencilState {
            format,
            depth_write_enabled: true,
            depth_compare: gpu::CompareFunction::Less,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        };
        // The same attachments: no fit.
        let same = Targets::new(vec![uint, uint], None, 1);
        let pipeline = vec![target(T::Rgba8Uint), target(T::Rgba8Uint)];
        assert!(PassFit::of(&same, &pipeline, None).is_none());
        // The pipeline states a format for the first attachment only; the pass has both, and no depth: the second attachment is
        // written with a mask of none, the pipeline's depth is left out.
        let ds = Some(depth(T::Depth32Float));
        let fit = PassFit::of(&same, &pipeline[..1], ds.as_ref()).expect("the second attachment is not the pipeline's");
        assert_eq!(fit.dropped, vec![1]);
        let (mut targets, mut stencil) = (pipeline[..1].to_vec(), ds);
        PassFit { depth: None, no_depth: true, ..(*fit).clone() }.apply(&mut targets, &mut stencil);
        assert_eq!((targets[1].map(|t| (t.format, t.write_mask)), stencil), (Some((T::Rgba8Uint, 0)), None));
        // The pass has a hole where the pipeline states a format: no target, and the output is left out.
        let hole = Targets::new(vec![uint, None], None, 1);
        let fit = PassFit::of(&hole, &pipeline, None).expect("the second target has no attachment");
        assert_eq!(fit.dropped, vec![1]);
        let mut targets = pipeline.clone();
        fit.apply(&mut targets, &mut None);
        assert_eq!(targets.len(), 1, "trailing holes go");
        // A pass with a depth the pipeline has no state for: depth is neither tested nor written.
        let with_depth = Targets::new(vec![uint], formats::format_info(VK_FORMAT_D32_SFLOAT), 1);
        let fit = PassFit::of(&with_depth, &pipeline[..1], None).expect("the pass has a depth attachment");
        assert!(fit.dropped.is_empty());
        let mut stencil = None;
        fit.apply(&mut pipeline[..1].to_vec(), &mut stencil);
        let d = stencil.expect("the depth attachment has a state");
        assert_eq!((d.format, d.depth_write_enabled, d.depth_compare), (T::Depth32Float, false, gpu::CompareFunction::Always));
        // A pass that does not attach an aspect of the depth/stencil image the pipeline has the format of: the pipeline's tests and
        // writes of that aspect are left out, and the other aspect's stay.
        let both = formats::format_info(VK_FORMAT_D24_UNORM_S8_UINT);
        let face = StencilFaceState { compare: gpu::CompareFunction::Equal, fail_op: gpu::StencilOperation::Zero, ..StencilFaceState::default() };
        let tested = || DepthStencilState { stencil_front: face, stencil_back: face, ..depth(T::Depth24PlusStencil8) };
        let attached = |unused| {
            let pass = Targets::new(vec![uint], both, 1).with_unused_aspects(unused);
            let fit = PassFit::of(&pass, &pipeline[..1], Some(&tested()));
            (fit.as_ref().map(|f| f.no_depth), fit.map(|f| {
                let mut ds = tested();
                f.leave_out_unused(&mut ds);
                (ds.depth_write_enabled, ds.depth_compare, ds.stencil_front == face, ds.stencil_write_mask)
            }))
        };
        assert_eq!(attached(0), (None, None));
        assert_eq!(attached(VK_IMAGE_ASPECT_STENCIL_BIT), (Some(false), Some((true, gpu::CompareFunction::Less, false, 0))));
        assert_eq!(attached(VK_IMAGE_ASPECT_DEPTH_BIT), (Some(true), Some((false, gpu::CompareFunction::Always, true, 0xFF))));
    }

    #[test]
    fn blend_translation() {
        let c = blend_component(VK_BLEND_OP_ADD, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
        assert_eq!((c.operation, c.src_factor, c.dst_factor), (BlendOperation::Add, BlendFactor::SrcAlpha, BlendFactor::OneMinusSrcAlpha));
        // min and max ignore their factors
        let m = blend_component(VK_BLEND_OP_MIN, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO);
        assert_eq!((m.operation, m.src_factor, m.dst_factor), (BlendOperation::Min, BlendFactor::One, BlendFactor::One));
        assert_eq!(blend_factor(VK_BLEND_FACTOR_CONSTANT_ALPHA), BlendFactor::Constant);
        assert_eq!(blend_factor(VK_BLEND_FACTOR_SRC1_ALPHA), BlendFactor::Src1Alpha);
    }

    #[test]
    fn stencil_translation() {
        let s = VkStencilOpState {
            failOp: VK_STENCIL_OP_KEEP,
            passOp: VK_STENCIL_OP_REPLACE,
            depthFailOp: VK_STENCIL_OP_INCREMENT_AND_WRAP,
            compareOp: VK_COMPARE_OP_EQUAL,
            compareMask: 0xF,
            writeMask: 0xF0,
            reference: 3,
        };
        let f = stencil_face(&s);
        assert_eq!((f.compare, f.fail_op, f.pass_op, f.depth_fail_op), (gpu::CompareFunction::Equal, StencilOperation::Keep, StencilOperation::Replace, StencilOperation::IncrementWrap));
    }

    #[test]
    fn emulated_vertex_attributes_share_a_decoded_slot_per_binding() {
        let binding = |binding, stride| VkVertexInputBindingDescription { binding, stride, inputRate: VK_VERTEX_INPUT_RATE_VERTEX };
        let attr = |location, binding, format, offset| VkVertexInputAttributeDescription { location, binding, format, offset };
        let l = VertexLayout::new(
            &[0, 1, 2, 3],
            &[binding(0, 24), binding(1, 8)],
            &[
                attr(0, 0, VK_FORMAT_R32G32_SFLOAT, 0),
                attr(1, 0, VK_FORMAT_R8G8B8_USCALED, 8),
                attr(2, 0, VK_FORMAT_R16G16_SSCALED, 12),
                attr(3, 1, VK_FORMAT_R16G16B16_UINT, 0),
            ],
            false,
        )
        .unwrap();
        // The native attribute keeps the binding; the decoded ones follow, 32 bits a component.
        assert_eq!(l.bindings, vec![0, 0, 1]);
        assert!(l.convert[0].is_none() && l.convert[1].is_some() && l.convert[2].is_some());
        let c = l.convert[1].as_ref().unwrap();
        assert_eq!((c.stride, c.attrs.len()), (24, 2));
        assert_eq!((c.attrs[0].src_offset, c.attrs[0].dst_offset), (8, 0));
        assert_eq!((c.attrs[1].src_offset, c.attrs[1].dst_offset), (12, 12));
        assert_eq!(l.buffers[1].array_stride, 20);
        assert_eq!(l.buffers[1].attributes.iter().map(|a| (a.format, a.offset, a.shader_location)).collect::<Vec<_>>(), vec![
            (gpu::VertexFormat::Float32x3, 0, 1),
            (gpu::VertexFormat::Float32x2, 12, 2),
        ]);
        assert_eq!(l.buffers[2].attributes[0].format, gpu::VertexFormat::Uint32x3);
        assert_eq!(l.repack, vec![0, 0, 0]);
    }

    #[test]
    fn counting_the_slots_of_a_layout_agrees_with_making_it() {
        let binding = |binding, stride, rate| VkVertexInputBindingDescription { binding, stride, inputRate: rate };
        let attr = |location, binding, format, offset| VkVertexInputAttributeDescription { location, binding, format, offset };
        let (v, i) = (VK_VERTEX_INPUT_RATE_VERTEX, VK_VERTEX_INPUT_RATE_INSTANCE);
        let formats = [VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R16G16_SSCALED, VK_FORMAT_R64_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM];
        let bindings = [binding(0, 24, v), binding(1, 8, i), binding(2, 0, v), binding(3, 16, v)];
        let mut cases = 0;
        for (k, &f1) in formats.iter().enumerate() {
            for (j, &f2) in formats.iter().enumerate() {
                for offset in [0, 4, 6, 20] {
                    for inputs in [&[0u32][..], &[0, 1], &[0, 1, 2, 3]] {
                        let attrs = [attr(0, k as u32 % 4, f1, offset), attr(1, j as u32 % 4, f2, 8), attr(2, 0, f1, 16), attr(3, 3, f2, offset)];
                        for dynamic in [false, true] {
                            let made = VertexLayout::new(inputs, &bindings, &attrs, dynamic).map(|l| l.len());
                            for max in 0..6 {
                                let counted = VertexLayout::exceeds_slots(inputs, &bindings, &attrs, dynamic, max);
                                assert_eq!(counted.as_ref().ok().copied(), made.as_ref().ok().map(|&n| n > max), "{inputs:?} {attrs:?} dynamic {dynamic} max {max}");
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 1000);
        // A binding no attribute names, and a format WebGPU cannot fetch and nothing decodes, make no layout.
        assert!(VertexLayout::exceeds_slots(&[0], &[], &[attr(0, 5, VK_FORMAT_R32_SFLOAT, 0)], false, 4).is_err());
    }

    #[test]
    fn a_decoded_binding_without_stride_reads_one_vertex() {
        let b = VkVertexInputBindingDescription { binding: 0, stride: 0, inputRate: VK_VERTEX_INPUT_RATE_INSTANCE };
        let a = VkVertexInputAttributeDescription { location: 0, binding: 0, format: VK_FORMAT_B8G8R8A8_SRGB, offset: 0 };
        let l = VertexLayout::new(&[0], &[b], &[a], false).unwrap();
        assert_eq!(l.buffers[0].array_stride, 0);
        assert!(l.buffers[0].step_instance);
        let l = VertexLayout::new(&[0], &[b], &[a], true).unwrap();
        assert_eq!(l.buffers[0].array_stride, 16);
    }

    #[test]
    fn blends_into_a_container_with_alpha_see_the_alpha_of_the_format() {
        let eq = VkColorBlendEquationEXT {
            srcColorBlendFactor: VK_BLEND_FACTOR_DST_ALPHA,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
            alphaBlendOp: VK_BLEND_OP_ADD,
        };
        let t = |no_alpha| StaticTarget { format: TextureFormat::Rgba8Unorm, enable: true, equation: eq, write_mask: 0xF, write_enable: true, dual_in_shader: false, has_output: true, no_alpha, alpha_only: false, dst: None };
        let b = t(false).state(true, &eq, 0xF).blend.unwrap();
        assert_eq!((b.color.src_factor, b.color.dst_factor), (BlendFactor::DstAlpha, BlendFactor::OneMinusDstAlpha));
        let b = t(true).state(true, &eq, 0xF).blend.unwrap();
        assert_eq!((b.color.src_factor, b.color.dst_factor), (BlendFactor::One, BlendFactor::Zero));
    }

    #[test]
    fn a_target_that_keeps_alpha_alone_blends_by_the_alpha_equation_into_red() {
        let eq = VkColorBlendEquationEXT {
            srcColorBlendFactor: VK_BLEND_FACTOR_ZERO,
            dstColorBlendFactor: VK_BLEND_FACTOR_ZERO,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
            alphaBlendOp: VK_BLEND_OP_REVERSE_SUBTRACT,
        };
        let t = StaticTarget { format: TextureFormat::R8Unorm, enable: true, equation: eq, write_mask: 0xF, write_enable: true, dual_in_shader: false, has_output: true, no_alpha: false, alpha_only: true, dst: None };
        // (The destination's alpha is the texture's red; the equation of alpha is the one of the color.)
        let s = t.state(true, &eq, 0xF);
        let b = s.blend.unwrap();
        assert_eq!((b.color.operation, b.color.src_factor, b.color.dst_factor), (BlendOperation::ReverseSubtract, BlendFactor::SrcAlpha, BlendFactor::OneMinusDst));
        assert_eq!(b.alpha, b.color);
        // The write bit of alpha is red's; the others write nothing.
        assert_eq!([0xF, 0x8, 0x7, 0x0].map(|m| t.state(true, &eq, m).write_mask), [1, 1, 0, 0]);
        // Saturation is 1 in alpha; the factors of the constant's color and of the second source's read their alpha.
        let by = |src, dst| {
            let e = VkColorBlendEquationEXT { srcAlphaBlendFactor: src, dstAlphaBlendFactor: dst, ..eq };
            let b = t.state(true, &e, 0xF).blend.unwrap();
            (b.color.src_factor, b.color.dst_factor, TargetBlend { target: t, enable: true, equation: e, mask: 0xF }.role())
        };
        assert_eq!(by(VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, VK_BLEND_FACTOR_DST_ALPHA), (BlendFactor::One, BlendFactor::Dst, ConstRole::None));
        assert_eq!(by(VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA).2, ConstRole::Alpha);
        assert_eq!(by(VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR).0, BlendFactor::Src1Alpha);
        // (Only the bits of color are written then: a mask without alpha has no constant to read.)
        let none = TargetBlend { target: t, enable: true, equation: VkColorBlendEquationEXT { srcAlphaBlendFactor: VK_BLEND_FACTOR_CONSTANT_COLOR, ..eq }, mask: 0x7 };
        assert_eq!(none.role(), ConstRole::None);
    }

    #[test]
    fn topologies() {
        assert_eq!(topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN), Ok((PrimitiveTopology::TriangleList, true)));
        assert_eq!(topology(VK_PRIMITIVE_TOPOLOGY_LINE_STRIP), Ok((PrimitiveTopology::LineStrip, false)));
        assert!(topology(VK_PRIMITIVE_TOPOLOGY_PATCH_LIST).is_err());
    }

    #[test]
    fn view_dimensions_and_storage_formats() {
        let f = |dim, arrayed| ImageFacts { sample_type: SampleKind::Float, dim, arrayed, multisampled: false, format: None };
        assert_eq!(view_dimension(&f(ImageDim::D2, true)), ViewDimension::D2Array);
        assert_eq!(view_dimension(&f(ImageDim::Cube, false)), ViewDimension::Cube);
        assert_eq!(view_dimension(&f(ImageDim::Cube, true)), ViewDimension::CubeArray);
        assert_eq!(view_dimension(&f(ImageDim::D3, false)), ViewDimension::D3);
        assert_eq!(storage_view_dimension(&f(ImageDim::Cube, false)), ViewDimension::D2Array);
        assert_eq!(storage_view_dimension(&f(ImageDim::Cube, true)), ViewDimension::D2Array);
        assert_eq!(storage_view_dimension(&f(ImageDim::D2, false)), ViewDimension::D2);
        let mut s = f(ImageDim::D2, false);
        s.format = Some("rgba8unorm".into());
        assert_eq!(storage_format(&s), Some(TextureFormat::Rgba8Unorm));
        s.format = Some("nonsense".into());
        assert_eq!(storage_format(&s), None);
    }

    #[test]
    fn resource_and_descriptor_types_must_agree() {
        assert!(compatible_type(&ResourceKind::UniformBuffer { size: 16 }, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC));
        assert!(!compatible_type(&ResourceKind::UniformBuffer { size: 16 }, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        assert!(compatible_type(&ResourceKind::Sampler { comparison: false }, VK_DESCRIPTOR_TYPE_SAMPLER));
    }

    /// Short names of the blend factors.
    pub(super) mod f {
        use vk_types::*;
        pub const ZERO: VkBlendFactor = VK_BLEND_FACTOR_ZERO;
        pub const ONE: VkBlendFactor = VK_BLEND_FACTOR_ONE;
        pub const CONSTANT_COLOR: VkBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        pub const CONSTANT_ALPHA: VkBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
    }

    fn blend(src: VkBlendFactor, dst: VkBlendFactor, op: VkBlendOp) -> Option<TargetBlend> {
        let equation = VkColorBlendEquationEXT {
            srcColorBlendFactor: src,
            dstColorBlendFactor: dst,
            colorBlendOp: op,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
            alphaBlendOp: VK_BLEND_OP_ADD,
        };
        let target = StaticTarget { format: TextureFormat::Rgba8Unorm, enable: true, equation, write_mask: 0xF, write_enable: true, dual_in_shader: false, has_output: true, no_alpha: false, alpha_only: false, dst: None };
        Some(TargetBlend { target, enable: true, equation, mask: 0xF })
    }

    #[test]
    fn constant_roles() {
        let role = |s, d, op| blend(s, d, op).unwrap().role();
        assert_eq!(role(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD), ConstRole::None);
        assert_eq!(role(VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD), ConstRole::Color);
        assert_eq!(role(VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA, VK_BLEND_OP_ADD), ConstRole::Alpha);
        assert_eq!(
            role(VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_OP_SUBTRACT),
            ConstRole::Both { src: ConstUse::Color, dst: ConstUse::Alpha }
        );
        // min and max ignore their factors
        assert_eq!(role(VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_OP_MIN), ConstRole::None);
    }

    #[test]
    fn constants_split_by_kind() {
        use crate::pipeline::tests::f::*;
        // One kind: one draw; the alpha kind draws with the constant's alpha.
        let one = split_constants(&[blend(CONSTANT_COLOR, ZERO, VK_BLEND_OP_ADD), None]);
        assert_eq!((one.len(), one[0].alpha_constant, one[0].targets.is_none()), (1, false, true));
        let one = split_constants(&[blend(CONSTANT_ALPHA, ONE, VK_BLEND_OP_ADD), blend(ONE, ZERO, VK_BLEND_OP_ADD)]);
        assert_eq!((one.len(), one[0].alpha_constant, one[0].targets.is_none()), (1, true, true));
        // Targets of both kinds: a draw each, writing only its own targets.
        let two = split_constants(&[blend(CONSTANT_COLOR, ZERO, VK_BLEND_OP_ADD), blend(ZERO, CONSTANT_ALPHA, VK_BLEND_OP_ADD)]);
        assert_eq!(two.len(), 2);
        let masks = |p: &ConstPass| p.targets.as_ref().unwrap().iter().map(|t| t.as_ref().unwrap().write_mask).collect::<Vec<_>>();
        assert_eq!((two[0].alpha_constant, masks(&two[0])), (false, vec![0xF, 0]));
        assert_eq!((two[1].alpha_constant, masks(&two[1])), (true, vec![0, 0xF]));
    }

    #[test]
    fn target_reading_both_kinds_blends_in_two_steps() {
        use crate::pipeline::tests::f::*;
        // C_s * constant color - C_d * constant alpha
        let p = split_constants(&[blend(CONSTANT_COLOR, CONSTANT_ALPHA, VK_BLEND_OP_SUBTRACT)]);
        assert_eq!(p.len(), 2);
        let t = |n: usize| p[n].targets.as_ref().unwrap()[0].unwrap();
        // First the destination term with the alpha constant (alpha untouched), then the source term subtracting it.
        assert!(p[0].alpha_constant && !p[1].alpha_constant);
        let (c0, c1) = (t(0).blend.unwrap().color, t(1).blend.unwrap().color);
        assert_eq!((c0.operation, c0.src_factor, c0.dst_factor), (BlendOperation::Add, BlendFactor::Zero, BlendFactor::Constant));
        assert_eq!((c1.operation, c1.src_factor, c1.dst_factor), (BlendOperation::Subtract, BlendFactor::Constant, BlendFactor::One));
        assert_eq!((t(0).write_mask, t(1).write_mask), (0x7, 0xF));
    }

    #[test]
    fn a_pipeline_without_a_render_pass_or_a_rendering_info_has_no_attachments() {
        let mut ci: VkGraphicsPipelineCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        let t = unsafe { targets_of(&ci) }.unwrap().unwrap();
        // (WebGPU wants a pass to have an attachment: the dummy one.)
        assert_eq!((t.dummy, t.depth.is_none(), t.samples), (true, true, 1));
    }

    #[test]
    fn a_pipeline_of_a_custom_resolve_renders_to_the_formats_it_states_with_one_sample() {
        let rendering = VkPipelineRenderingCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            colorAttachmentCount: 1,
            pColorAttachmentFormats: &VK_FORMAT_R8G8B8A8_UNORM,
            ..unsafe { core::mem::zeroed() }
        };
        let formats = [VK_FORMAT_R16G16B16A16_SFLOAT];
        let mut custom = VkCustomResolveCreateInfoEXT {
            sType: VK_STRUCTURE_TYPE_CUSTOM_RESOLVE_CREATE_INFO_EXT,
            pNext: &rendering as *const _ as *const _,
            customResolve: 1,
            colorAttachmentCount: 1,
            pColorAttachmentFormats: formats.as_ptr(),
            ..unsafe { core::mem::zeroed() }
        };
        let mut ms: VkPipelineMultisampleStateCreateInfo = unsafe { core::mem::zeroed() };
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_4_BIT;
        let mut ci: VkGraphicsPipelineCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pMultisampleState = &ms;
        ci.pNext = &custom as *const _ as *const _;
        // The pipeline of the resolve: the formats of the resolve attachments, drawn once for each pixel.
        let t = unsafe { targets_of(&ci) }.unwrap().unwrap();
        assert_eq!((t.colors[0].unwrap().vk, t.samples, t.custom_resolve), (VK_FORMAT_R16G16B16A16_SFLOAT, 1, true));
        // The pipeline that draws the multisampled attachments keeps theirs, in the samples of its state.
        custom.customResolve = 0;
        let t = unsafe { targets_of(&ci) }.unwrap().unwrap();
        assert_eq!((t.colors[0].unwrap().vk, t.samples, t.custom_resolve), (VK_FORMAT_R8G8B8A8_UNORM, 4, false));
    }

    #[test]
    fn a_pipeline_that_discards_the_primitives_does_not_read_the_states_past_the_rasterizer() {
        let garbage = usize::MAX as *const u8;
        let mut raster: VkPipelineRasterizationStateCreateInfo = unsafe { core::mem::zeroed() };
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.rasterizerDiscardEnable = 1;
        let mut ci: VkGraphicsPipelineCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pRasterizationState = &raster;
        (ci.pViewportState, ci.pMultisampleState, ci.pDepthStencilState, ci.pColorBlendState) =
            (garbage.cast(), garbage.cast(), garbage.cast(), garbage.cast());
        // A state it can change at the draw is kept: the value in the structure is not the one that counts.
        let mut dynamic = DynamicFlags::default();
        dynamic.set(VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE);
        let mut kept = ci;
        unsafe { without_discarded_states(&mut kept, &dynamic) };
        assert!(!kept.pViewportState.is_null() && !kept.pColorBlendState.is_null());
        unsafe { without_discarded_states(&mut ci, &DynamicFlags::default()) };
        assert!(ci.pViewportState.is_null() && ci.pMultisampleState.is_null() && ci.pDepthStencilState.is_null() && ci.pColorBlendState.is_null());
        assert!(!ci.pRasterizationState.is_null());
        // Without them the attachments are read as for a pipeline with no multisample state.
        assert_eq!(unsafe { targets_of(&ci) }.unwrap().unwrap().samples, 1);
    }

    #[test]
    fn a_library_part_does_not_read_the_states_of_the_parts_it_leaves_out() {
        let garbage = usize::MAX as *const u8;
        let mut ci: VkGraphicsPipelineCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        (ci.pVertexInputState, ci.pInputAssemblyState, ci.pViewportState, ci.pRasterizationState, ci.pTessellationState) =
            (garbage.cast(), garbage.cast(), garbage.cast(), garbage.cast(), garbage.cast());
        (ci.pMultisampleState, ci.pDepthStencilState, ci.pColorBlendState) = (garbage.cast(), garbage.cast(), garbage.cast());
        let dynamic = DynamicFlags::default();
        // The fragment output interface states the blend and the multisample states, and nothing else.
        let output = unsafe { stated_info(&ci, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, &dynamic) };
        assert!(!output.pColorBlendState.is_null() && !output.pMultisampleState.is_null());
        assert!(output.pVertexInputState.is_null() && output.pInputAssemblyState.is_null() && output.pViewportState.is_null());
        assert!(output.pRasterizationState.is_null() && output.pTessellationState.is_null() && output.pDepthStencilState.is_null());
        // The fragment shader states the depth and stencil and the multisample states; the vertex input interface, the input assembly.
        let shader = unsafe { stated_info(&ci, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, &dynamic) };
        assert!(!shader.pDepthStencilState.is_null() && !shader.pMultisampleState.is_null() && shader.pColorBlendState.is_null());
        let input = unsafe { stated_info(&ci, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, &dynamic) };
        assert!(!input.pVertexInputState.is_null() && !input.pInputAssemblyState.is_null() && input.pMultisampleState.is_null());
        // All the parts keep every state (the pointers here are not read, a real create info has valid ones).
        let mut raster: VkPipelineRasterizationStateCreateInfo = unsafe { core::mem::zeroed() };
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        ci.pRasterizationState = &raster;
        let all = unsafe { stated_info(&ci, ALL_PARTS, &dynamic) };
        assert!(!all.pVertexInputState.is_null() && !all.pViewportState.is_null() && !all.pColorBlendState.is_null());
    }

    #[test]
    fn a_create_info_states_the_parts_of_its_library_flags_or_all_of_them_or_none_when_it_links() {
        let mut ci: VkGraphicsPipelineCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        assert_eq!(unsafe { own_parts(&ci) }, ALL_PARTS);
        let library = VkPipelineLibraryCreateInfoKHR {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
            libraryCount: 1,
            ..unsafe { core::mem::zeroed() }
        };
        ci.pNext = &library as *const _ as *const _;
        assert_eq!(unsafe { own_parts(&ci) }, 0);
        let part = VkGraphicsPipelineLibraryCreateInfoEXT {
            sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            pNext: &library as *const _ as *const _,
            flags: VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
        };
        ci.pNext = &part as *const _ as *const _;
        assert_eq!(unsafe { own_parts(&ci) }, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT);
    }

    #[test]
    fn a_pipeline_that_writes_storage_buffers_is_made_again_checking_its_sparse_buffers() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let stage = || StageSetup {
            stage: Stage::Compute,
            info: vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes"),
            words: words.clone(),
            heap_source: None,
            entry: "main".into(),
            spec: HashMap::new(),
            pulled: false,
            compute_too: false,
            robust: Default::default(),
            wide: false,
            wide_views: false,
            arena_windows: 0,
            spread: false,
        };
        let layout = |dev: &Arc<Device>| {
            let binding = |binding, ty| crate::descriptor::LayoutBinding { binding, ty, count: 1, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
            let bindings = vec![
                binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                binding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
            ];
            let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings });
            Arc::new(PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None })
        };
        let (dev, _null) = crate::testutil::test_device_with(&["sparseResidencyBuffer"]);
        let pipe = Pipeline::build_compute(&dev, layout(&dev), stage()).expect("builds");
        let records = |p: &Pipeline| p.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.residency.is_some()).map(|e| e.binding).collect::<Vec<_>>();
        // The pipeline itself has no record of where memory is bound; the one made again has one for the block it writes (not the
        // block it only reads, nor the uniform block), and keeps nothing to make another from.
        assert!(pipe.keeps_sparse_check() && records(&pipe).is_empty());
        let checked = pipe.sparse_checked().expect("made again");
        assert_eq!(records(&checked), vec![0]);
        assert!(!checked.keeps_sparse_check() && checked.sparse_checked().is_none());
        assert!(Arc::ptr_eq(&checked, &pipe.sparse_checked().expect("kept")), "built once");
        // A device without sparse buffers keeps nothing.
        let plain = crate::testutil::test_device();
        let pipe = Pipeline::build_compute(&plain, layout(&plain), stage()).expect("builds");
        assert!(!pipe.keeps_sparse_check() && pipe.sparse_checked().is_none());
    }

    #[test]
    fn a_pipeline_with_two_writable_storage_blocks_is_made_again_reading_its_buffers_from_the_arena() {
        let fixture = |name: &str| {
            let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures").join(name)).expect("fixture");
            Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>())
        };
        let stage = |words: &Arc<Vec<u32>>| StageSetup {
            stage: Stage::Compute,
            info: vk_shader::analyze(words, "main", Stage::Compute).expect("analyzes"),
            words: words.clone(),
            heap_source: None,
            entry: "main".into(),
            spec: HashMap::new(),
            pulled: false,
            compute_too: false,
            robust: Default::default(),
            wide: false,
            wide_views: false,
            arena_windows: 0,
            spread: false,
        };
        // (`scalar.comp` writes one block and reads another; `coopvec.comp` writes two and reads two.)
        let one = stage(&fixture("scalar.comp.spv"));
        let two = stage(&fixture("coopvec.comp.spv"));
        // (One block is kept too: it may be bound at an offset only the arena reaches, see `instance::STORAGE_OFFSET_ALIGNMENT`.)
        assert!(alias_check(std::slice::from_ref(&one), None).is_some());
        assert!(alias_check(std::slice::from_ref(&two), None).is_some());
        // A pipeline that reads its buffers from the arena already has nothing to change.
        let mut arena = two.clone();
        arena.robust.arena_buffers = true;
        assert!(alias_check(std::slice::from_ref(&arena), None).is_none());
        // The variant reads every buffer from the arena: no storage block has a binding of its own.
        let (dev, _null) = crate::testutil::test_device_with(&["cooperativeVector"]);
        let binding = |binding| crate::descriptor::LayoutBinding { binding, ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count: 1, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: (0..4).map(binding).collect() });
        let layout = Arc::new(PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None });
        let pipe = Pipeline::build_compute(&dev, layout, two).expect("builds");
        let buffers = |p: &Pipeline| p.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::StorageBuffer).count();
        assert!(pipe.keeps_alias_variant() && !pipe.arena_buffers && buffers(&pipe) == 4);
        let safe = pipe.alias_safe().expect("made again");
        assert!(safe.arena_buffers && !safe.keeps_alias_variant() && safe.alias_safe().is_none());
        assert!(Arc::ptr_eq(&safe, &pipe.alias_safe().expect("kept")), "built once");
    }

    #[test]
    fn a_pipeline_is_made_again_for_a_storage_range_larger_than_a_binding() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/scalar.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let stage = StageSetup::new(Stage::Compute, words.clone(), "main".into(), HashMap::new(), vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes"));
        let dev = crate::testutil::test_device();
        let binding = |binding, ty| crate::descriptor::LayoutBinding { binding, ty, count: 1, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let bindings = vec![binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), binding(2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)];
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings });
        let layout = Arc::new(PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: None });
        let windows = |p: &Pipeline| p.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::StorageBuffer).map(|e| e.windows).collect::<Vec<_>>();
        // A pipeline that does not ask for 64-bit indexing binds each storage buffer as one binding; the one made again spreads each
        // over windows (its stages index in 64 bits), once.
        let pipe = Pipeline::build_compute(&dev, layout.clone(), stage.clone()).expect("builds");
        assert!(!pipe.arena_buffers && windows(&pipe).iter().all(|&w| w == 0), "{:?}", windows(&pipe));
        let spread = pipe.windowed().expect("made again");
        assert!(windows(&spread).len() == 2 && windows(&spread).iter().all(|&w| w > 1), "{:?}", windows(&spread));
        assert!(Arc::ptr_eq(&spread, &pipe.windowed().expect("kept")), "built once");
        // A pipeline reading its buffers from the arena has no windows of its own: the variants of it have the arena in as many
        // windows as asked, each built once.
        let mut arena = stage;
        arena.robust.arena_buffers = true;
        let pipe = Pipeline::build_compute(&dev, layout, arena).expect("builds");
        assert!(pipe.arena_buffers && pipe.windowed().is_none() && pipe.arena_source.is_some());
        let arena_windows = |p: &Pipeline| p.groups.iter().filter(|g| g.with_arena).map(|g| g.arena_windows).max();
        assert_eq!(arena_windows(&pipe), Some(1));
        let three = pipe.arena_variant(3).expect("made again");
        assert_eq!(arena_windows(&three), Some(3));
        assert!(three.arena_source.is_none(), "a variant keeps nothing to make another from");
        assert!(Arc::ptr_eq(&three, &pipe.arena_variant(3).expect("kept")), "built once");
        assert_eq!(arena_windows(&pipe.arena_variant(2).expect("made again")), Some(2));
    }

    #[test]
    fn a_pipeline_with_a_storage_image_is_made_again_declaring_it_in_the_format_of_its_view() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/storage.comp.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let stage = StageSetup {
            stage: Stage::Compute,
            info: vk_shader::analyze(&words, "main", Stage::Compute).expect("analyzes"),
            words,
            heap_source: None,
            entry: "main".into(),
            spec: HashMap::new(),
            pulled: false,
            compute_too: false,
            robust: Default::default(),
            wide: false,
            wide_views: false,
            arena_windows: 0,
            spread: false,
        };
        let dev = crate::testutil::test_device();
        let binding = |binding, ty| crate::descriptor::LayoutBinding { binding, ty, count: 1, stages: VK_SHADER_STAGE_COMPUTE_BIT, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 };
        let bindings = vec![
            binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            binding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        ];
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings });
        let push = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: 8 };
        let layout = Arc::new(PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: vec![push], heap: None });
        let pipe = Pipeline::build_compute(&dev, layout, stage).expect("builds");
        let declared = |p: &Pipeline| {
            p.groups.iter().flat_map(|g| g.desc.entries.iter()).find_map(|e| match e.ty {
                gpu::BindingType::StorageTexture { format, .. } => Some(format.as_str().to_string()),
                _ => None,
            })
        };
        assert!(pipe.keeps_format_variants());
        assert_eq!(declared(&pipe).as_deref(), Some("rgba8unorm"));
        let wanted = vec![(0, 2, vk_shader::spirv_image_format("rgba16float").expect("a storage format"))];
        let variant = pipe.format_variant(&wanted).expect("made again");
        assert_eq!(declared(&variant).as_deref(), Some("rgba16float"));
        assert!(!variant.keeps_format_variants(), "the variant keeps nothing to make another from");
        assert!(Arc::ptr_eq(&variant, &pipe.format_variant(&wanted).expect("kept")), "built once for each assignment");
    }

    #[test]
    fn a_shader_with_post_depth_coverage_tests_the_samples_of_its_pixel_against_the_depth_and_stencil_of_each() {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures/post_depth_coverage.frag.spv")).expect("fixture");
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let dev = crate::testutil::test_device();
        let info = vk_shader::analyze(&words, "main", Stage::Fragment).expect("analyzes");
        assert!(info.post_depth_coverage && info.builtins_in.iter().any(|b| b == "gl_SampleMaskIn"));
        // (The early tests of such a shader are WebGPU's own: it has no effects they decide.)
        assert_eq!(early_mode(&info), None);
        let stage = StageSetup::new(Stage::Fragment, words.clone(), "main".into(), HashMap::new(), info);
        let layout = PipelineLayout { id: dev.next_id(), sets: Vec::new(), push_ranges: Vec::new(), heap: None };
        let texture = |target| vk_shader::TileTexture { target, texture: (0, 0), kind: SampleKind::Depth };
        let wanted = vk_shader::DstReads { post_depth: true, tile: vec![texture(vk_shader::TileTarget::Depth), texture(vk_shader::TileTarget::Stencil)], ..Default::default() };
        let build = |dst: vk_shader::DstReads| build_groups(&dev, &layout, std::slice::from_ref(&stage), None, FragmentKnobs { mask_in: true, dst, ..Default::default() }).ok().expect("builds");
        let groups = build(wanted);
        let map = &groups.maps[0];
        // The mask of the samples the triangle covers is worked out (the vertex stage passes the offsets to its vertices) ...
        assert!(map.conservative.is_some());
        // ... and each sample's depth and stencil are the layers of 2D array textures that a copy of the attachments is bound to.
        assert!(map.dst.post_depth);
        let found: Vec<_> = map.dst.tile.iter().map(|t| t.target).collect();
        assert_eq!(found, [vk_shader::TileTarget::Depth, vk_shader::TileTarget::Stencil]);
        let spec = &groups.specs[groups.state_group as usize];
        assert_eq!(spec.dst.iter().map(|e| e.tile).collect::<Vec<_>>(), [Some(vk_shader::TileTarget::Depth), Some(vk_shader::TileTarget::Stencil)]);
        for (entry, sample_type) in spec.dst.iter().zip([SampleType::Depth, SampleType::Uint]) {
            let layout_entry = spec.desc.entries.iter().find(|b| b.binding == entry.slot).expect("bound");
            assert!(matches!(layout_entry.ty, BindingType::Texture { sample_type: t, view_dimension: ViewDimension::D2Array, .. } if t == sample_type), "{layout_entry:?}");
        }
        // A pipeline that tests neither has no copies to take.
        let none = build(vk_shader::DstReads::default());
        assert!(!none.maps[0].dst.post_depth && none.maps[0].dst.tile.is_empty() && none.specs[none.state_group as usize].dst.is_empty());
        assert!(none.maps[0].conservative.is_some());
    }

    fn flat() -> String {
        " @interpolate(flat)".to_string()
    }

    #[test]
    fn the_inputs_of_a_mesh_pipeline_that_fit_the_inter_stage_variables_stay_varyings() {
        let inputs: Vec<(u32, String)> = (0..20).map(|l| (l, flat())).collect();
        assert!(super::spill_plan(&inputs, 20, 30, 0, super::BaryNeeds::default()).is_none());
        // (The records and the weights are varyings too.)
        assert!(super::spill_plan(&inputs, 20, 30, 2, super::BaryNeeds { records: true, perspective: true, ..Default::default() }).is_none());
    }

    #[test]
    fn the_flat_inputs_past_the_inter_stage_variables_are_read_from_the_records_with_one_varying() {
        // 31 flat locations, 30 inter-stage variables: the last two go (the records take a variable).
        let inputs: Vec<(u32, String)> = (0..31).map(|l| (l, flat())).collect();
        let p = super::spill_plan(&inputs, 31, 30, 0, super::BaryNeeds::default()).unwrap();
        assert_eq!((p.from, p.locations.clone()), (29, vec![29, 30]));
        assert!(p.needs.records && !p.needs.perspective && !p.needs.linear && !p.needs.centroid);
        assert_eq!(p.sampling, ("", ""));
        // A shader that needs the records anyway loses nothing more; the emulation's other varyings take their places.
        let p = super::spill_plan(&inputs, 31, 30, 3, super::BaryNeeds { records: true, ..Default::default() }).unwrap();
        assert_eq!(p.from, 26);
    }

    #[test]
    fn interpolated_inputs_that_are_read_from_the_records_ask_for_the_weights_and_their_sampling() {
        let mut inputs: Vec<(u32, String)> = (0..28).map(|l| (l, flat())).collect();
        inputs.push((28, String::new()));
        inputs.push((29, " @interpolate(linear, centroid)".to_string()));
        inputs.push((30, " @interpolate(perspective, sample)".to_string()));
        let p = super::spill_plan(&inputs, 31, 30, 0, super::BaryNeeds::default()).unwrap();
        // The three interpolated ones go with the last flat one: the records and the two kinds of weights take three variables
        // beside the 27 left.
        assert_eq!((p.from, p.locations.clone()), (27, vec![27, 28, 29, 30]));
        assert!(p.needs.records && p.needs.perspective && p.needs.linear);
        assert_eq!(p.sampling, ("sample", "centroid"));
        // (An interface too small for the records and the weights has no plan.)
        assert!(super::spill_plan(&inputs, 31, 2, 0, super::BaryNeeds::default()).is_none());
    }
}
