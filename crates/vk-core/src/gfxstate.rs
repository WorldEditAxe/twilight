//! The state a graphics pipeline states, owned: a `VkGraphicsPipelineCreateInfo` without its pointers.
//!
//! Pipelines are built from this, so the same builder serves pipelines created from a create info, pipelines linked
//! from libraries (each library states a part) and the pipelines standing in for bound shader objects (all state
//! dynamic, the attachments those of the render pass).

use vk_types::*;

use crate::pipeline::{DynamicFlags, Targets, VertexLayout};
use crate::util::{find, slice};

#[derive(Clone, Default, Debug)]
pub struct VertexInput {
    pub bindings: Vec<VkVertexInputBindingDescription>,
    pub attributes: Vec<VkVertexInputAttributeDescription>,
    pub divisors: Vec<VkVertexInputBindingDivisorDescription>,
}

impl VertexInput {
    /// Whether a vertex shader reading the attributes at `inputs` needs a vertex stage that fetches them itself:
    /// WebGPU's instance step mode has a divisor of 1, Vulkan's can be any (0 repeats the first instance's vertex).
    pub fn needs_pull(&self, inputs: &[u32]) -> bool {
        // (A 64-bit attribute is no WebGPU vertex format: the vertex shader fetches it.)
        if self.attributes.iter().any(|a| inputs.contains(&a.location) && crate::formats::vertex_64bit_components(a.format).is_some()) {
            return true;
        }
        self.attributes.iter().filter(|a| inputs.contains(&a.location)).any(|a| {
            self.bindings.iter().any(|b| {
                b.binding == a.binding
                    && b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE
                    && self.divisors.iter().any(|d| d.binding == b.binding && d.divisor != 1)
            })
        })
    }

    /// Whether an attribute is read as a scalar type other than its format's class (VK_EXT_legacy_vertex_attributes
    /// reinterprets the decoded bits, which WebGPU's vertex fetch does not) or does not sit where WebGPU's vertex fetch
    /// needs it (VK_EXT_legacy_vertex_attributes drops the alignment rules): the vertex shader fetches it.
    pub fn needs_reinterpret(&self, kinds: &[(u32, vk_shader::SampleKind)]) -> bool {
        self.attributes.iter().any(|a| {
            let Some(&(_, kind)) = kinds.iter().find(|(l, _)| *l == a.location) else { return false };
            if crate::formats::vertex_class(a.format).is_some_and(|c| c != kind) {
                return true;
            }
            // (A format WebGPU cannot fetch is decoded into a copy that is placed as it needs.)
            let align = crate::formats::vertex_format_bytes(a.format).min(4).max(1);
            crate::formats::vertex_emulation(a.format).is_none() && a.offset % align != 0
        })
    }

    /// Whether the attributes at `inputs` come from more buffer slots (a binding takes one slot for each part of its
    /// buffer the attributes are fetched from, see [`VertexLayout`]) or are more than a WebGPU vertex stage takes
    /// (`max_buffers` buffers, `max_attributes` attributes, whose locations are below that number): the pulled vertex stage fetches them
    /// from storage buffers.
    pub fn exceeds_vertex_limits(&self, inputs: &[u32], max_buffers: usize, max_attributes: usize, dynamic_stride: bool) -> bool {
        if locations_exceed(inputs, max_attributes) {
            return true;
        }
        VertexLayout::exceeds_slots(inputs, &self.bindings, &self.attributes, dynamic_stride, max_buffers).unwrap_or(false)
    }
}

/// Whether a vertex shader that reads `inputs` has one at a location WebGPU's vertex stage does not have (its locations are below
/// `maxVertexAttributes`, so more inputs than that have one too). It counts without a description as well: an input no attribute
/// describes is given a default value at its location.
pub fn locations_exceed(inputs: &[u32], max_attributes: usize) -> bool {
    inputs.iter().any(|&l| l as usize >= max_attributes)
}

/// `VK_EXT_discard_rectangles`: the mode and the rectangles (all of them when the pipeline states them) of the pipeline, and how
/// many it has.
#[derive(Clone, Debug)]
pub struct DiscardState {
    pub mode: VkDiscardRectangleModeEXT,
    pub count: u32,
    pub rects: Vec<VkRect2D>,
}

#[derive(Clone, Copy, Debug)]
pub struct InputAssembly {
    pub topology: VkPrimitiveTopology,
    pub restart: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TessState {
    pub patch_points: u32,
    pub upper_left: bool,
}

#[derive(Clone, Default, Debug)]
pub struct ViewportState {
    pub viewports: Vec<VkViewport>,
    pub scissors: Vec<VkRect2D>,
    pub viewport_count: u32,
    pub scissor_count: u32,
    /// `VK_EXT_depth_clip_control`: the clip volume's depth runs from -w to w instead of 0 to w.
    pub depth_neg_one: bool,
    /// `VK_EXT_depth_clamp_control`: the range depth is clamped to when the mode is a user-defined one.
    pub clamp_range: Option<(f32, f32)>,
    /// `VK_NV_viewport_swizzle`: the swizzle of each viewport, as [`swizzle_word`] packs it.
    pub swizzles: Vec<u32>,
    /// `VK_NV_clip_space_w_scaling`: whether the W scaling is on, and the coefficients of each viewport.
    pub w_scaling_enable: bool,
    pub w_scalings: Vec<(f32, f32)>,
    /// `VK_NV_scissor_exclusive`: how many exclusive scissors the pipeline states (none: the test is off) and the rectangles.
    pub exclusive_count: u32,
    pub exclusive_scissors: Vec<VkRect2D>,
}

/// The word of the state buffer's `nv` block (see `vk_shader::NV_OFFSET`) for the swizzle `s`; 0 for the identity.
pub fn swizzle_word(s: &VkViewportSwizzleNV) -> u32 {
    const IDENTITY: u32 = (VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_Y_NV as u32) << 3 | (VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_Z_NV as u32) << 6 | (VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_W_NV as u32) << 9;
    let word = (s.x as u32 & 7) | (s.y as u32 & 7) << 3 | (s.z as u32 & 7) << 6 | (s.w as u32 & 7) << 9;
    if word == IDENTITY { 0 } else { vk_shader::NV_SWIZZLE_ON | word }
}

#[derive(Clone, Copy, Debug)]
pub struct Raster {
    pub discard: bool,
    pub polygon_mode: VkPolygonMode,
    pub cull: VkCullModeFlags,
    pub front_face: VkFrontFace,
    pub depth_clamp: bool,
    pub bias_enable: bool,
    /// `VkDepthBiasRepresentationInfoEXT`: what the constant is a count of (none: the format's step as the pipeline has it).
    pub bias_representation: Option<crate::formats::BiasRepr>,
    pub bias_constant: f32,
    pub bias_clamp: f32,
    pub bias_slope: f32,
    pub line_width: f32,
    /// `VK_EXT_depth_clip_enable`'s state, when stated.
    pub clip: Option<bool>,
    /// `VK_EXT_provoking_vertex`: the last vertex provokes flat attributes.
    pub provoking_last: bool,
    /// `VK_EXT_transform_feedback`: the vertex stream of a geometry shader that is rasterized.
    pub stream: u32,
    /// `VkPipelineRasterizationLineStateCreateInfo`: the line rasterization mode, whether the lines are stippled, and the
    /// stipple's factor and pattern.
    pub line_mode: VkLineRasterizationMode,
    pub stipple_enable: bool,
    pub stipple_factor: u32,
    pub stipple_pattern: u16,
    /// `VK_EXT_conservative_rasterization`: the mode and the size the primitive is overestimated by besides the device's own.
    pub conservative: VkConservativeRasterizationModeEXT,
    pub extra_overestimation: f32,
}

impl Default for Raster {
    fn default() -> Raster {
        Raster {
            discard: false,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_clamp: false,
            bias_enable: false,
            bias_representation: None,
            bias_constant: 0.0,
            bias_clamp: 0.0,
            bias_slope: 0.0,
            line_width: 1.0,
            clip: None,
            provoking_last: false,
            stream: 0,
            line_mode: VK_LINE_RASTERIZATION_MODE_DEFAULT,
            stipple_enable: false,
            stipple_factor: 1,
            stipple_pattern: 0xffff,
            conservative: VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
            extra_overestimation: 0.0,
        }
    }
}

/// The sample locations of `VK_EXT_sample_locations`: the position of each of `count` samples within the pixel (from its upper
/// left corner). The grid of locations is one pixel (`maxSampleLocationGridSize` is 1 by 1).
#[derive(Clone, PartialEq, Debug)]
pub struct SampleLocations {
    pub count: u32,
    pub positions: Vec<(f32, f32)>,
}

impl SampleLocations {
    /// The locations of a `VkSampleLocationsInfoEXT`.
    ///
    /// # Safety
    /// `info` has `sampleLocationsCount` locations.
    pub unsafe fn of(info: &VkSampleLocationsInfoEXT) -> SampleLocations {
        // SAFETY: per the contract above.
        let all = unsafe { slice(info.pSampleLocations, info.sampleLocationsCount) };
        let count = info.sampleLocationsPerPixel as u32;
        SampleLocations { count, positions: all.iter().take(count as usize).map(|l| (l.x, l.y)).collect() }
    }

    /// The position of sample `sample` of a pixel of `count` samples when these locations are on (they are for one count).
    pub fn position(&self, count: u32, sample: u32) -> Option<(f32, f32)> {
        if self.count == count { self.positions.get(sample as usize).copied() } else { None }
    }
}

#[derive(Clone, Debug)]
pub struct Multisample {
    pub samples: u32,
    /// Whether the pipeline draws at the locations of `locations` (a `VkPipelineSampleLocationsStateCreateInfoEXT`).
    pub locations_enable: bool,
    pub locations: Option<SampleLocations>,
    /// The coverage mask: the bit of each sample (the words of `pSampleMask`, 64 samples at most).
    pub sample_mask: u64,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    /// `VK_NV_fragment_coverage_to_color`: the coverage of the fragment replaces the color output at `coverage_location`.
    pub coverage_to_color: bool,
    pub coverage_location: u32,
    pub sample_shading: bool,
    pub min_sample_shading: f32,
}

impl Default for Multisample {
    fn default() -> Multisample {
        Multisample {
            samples: 1,
            locations_enable: false,
            locations: None,
            sample_mask: !0,
            alpha_to_coverage: false,
            alpha_to_one: false,
            coverage_to_color: false,
            coverage_location: 0,
            sample_shading: false,
            min_sample_shading: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DepthStencil {
    pub depth_test: bool,
    pub depth_write: bool,
    pub compare_op: VkCompareOp,
    pub bounds_test: bool,
    pub stencil_test: bool,
    pub front: VkStencilOpState,
    pub back: VkStencilOpState,
    pub min_bounds: f32,
    pub max_bounds: f32,
    /// `VK_EXT_rasterization_order_attachment_access`: the fragment shader reads the depth (bit 0) or the stencil (bit 1) it writes,
    /// as the primitives before it in the draw left it.
    pub ordered: u32,
}

#[derive(Clone, Debug)]
pub struct Blend {
    pub attachments: Vec<VkPipelineColorBlendAttachmentState>,
    pub constants: [f32; 4],
    /// `VK_EXT_color_write_enable`'s static per-attachment enables (empty: all on).
    pub write_enables: Vec<bool>,
    pub logic_op_enable: bool,
    pub logic_op: VkLogicOp,
    /// `VK_EXT_blend_operation_advanced`: whether the source and destination colors are premultiplied, and how the coverage of
    /// the source and the destination overlap (`VkBlendOverlapEXT`), for the advanced blend operations of the attachments.
    pub advanced: Option<(bool, bool, u32)>,
    /// `VK_EXT_rasterization_order_attachment_access`: the fragment shader reads the color attachments it writes, as the primitives
    /// before it in the draw left them.
    pub ordered: bool,
}

/// Everything a pipeline creation states. A part a library does not state is `None`.
#[derive(Clone, Default, Debug)]
pub struct GraphicsState {
    pub dynamic: DynamicFlags,
    pub vertex_input: Option<VertexInput>,
    pub input_assembly: Option<InputAssembly>,
    pub tessellation: Option<TessState>,
    pub viewport: Option<ViewportState>,
    pub raster: Option<Raster>,
    pub multisample: Option<Multisample>,
    pub depth_stencil: Option<DepthStencil>,
    pub blend: Option<Blend>,
    pub targets: Option<Targets>,
    pub discard: Option<DiscardState>,
    /// `VK_KHR_fragment_shading_rate`: the fragment size and the combiner operations the pipeline states.
    pub fragment_rate: Option<crate::fsr::Rate>,
}

impl GraphicsState {
    /// The state of the pipeline that stands in for bound shader objects: everything dynamic, rendering to `targets`.
    pub fn for_shader_objects(targets: Targets) -> GraphicsState {
        GraphicsState { dynamic: DynamicFlags::all(), targets: Some(targets), ..GraphicsState::default() }
    }

    /// Fills the parts `self` does not state from `other` (a library linked into the pipeline).
    pub fn fill_from(&mut self, other: &GraphicsState) {
        fn take<T: Clone>(a: &mut Option<T>, b: &Option<T>) {
            if a.is_none() {
                *a = b.clone();
            }
        }
        take(&mut self.vertex_input, &other.vertex_input);
        take(&mut self.input_assembly, &other.input_assembly);
        take(&mut self.tessellation, &other.tessellation);
        take(&mut self.viewport, &other.viewport);
        take(&mut self.raster, &other.raster);
        take(&mut self.multisample, &other.multisample);
        take(&mut self.depth_stencil, &other.depth_stencil);
        take(&mut self.blend, &other.blend);
        take(&mut self.targets, &other.targets);
        take(&mut self.discard, &other.discard);
        take(&mut self.fragment_rate, &other.fragment_rate);
        self.dynamic.merge(&other.dynamic);
    }

    /// The pipeline's viewport and scissor (the first of each).
    pub fn first_viewport(&self) -> Option<VkViewport> {
        self.viewport.as_ref().and_then(|v| v.viewports.first().copied())
    }

    pub fn first_scissor(&self) -> Option<VkRect2D> {
        self.viewport.as_ref().and_then(|v| v.scissors.first().copied())
    }

    /// The pipeline's viewports and scissors.
    pub fn viewports(&self) -> Vec<VkViewport> {
        self.viewport.as_ref().map(|v| v.viewports.clone()).unwrap_or_default()
    }

    pub fn scissors(&self) -> Vec<VkRect2D> {
        self.viewport.as_ref().map(|v| v.scissors.clone()).unwrap_or_default()
    }

    /// The depth range the pipeline clamps to instead of the viewport's (`VK_EXT_depth_clamp_control`).
    pub fn depth_clamp_range(&self) -> Option<(f32, f32)> {
        self.viewport.as_ref().and_then(|v| v.clamp_range)
    }

    /// The swizzle of each viewport, the W scaling's enable and its coefficients per viewport that the pipeline states
    /// (`VK_NV_viewport_swizzle`, `VK_NV_clip_space_w_scaling`; a dynamic state replaces each).
    pub fn viewport_nv(&self) -> (Vec<u32>, bool, Vec<(f32, f32)>) {
        self.viewport.as_ref().map_or_else(Default::default, |v| (v.swizzles.clone(), v.w_scaling_enable, v.w_scalings.clone()))
    }

    /// Whether the pipeline's clip volume has depths from -w to w (`VK_EXT_depth_clip_control`).
    pub fn depth_neg_one(&self) -> bool {
        self.viewport.as_ref().is_some_and(|v| v.depth_neg_one)
    }
}

/// The coverage mask of `samples` samples from the words of a `pSampleMask` (every sample is covered without one).
///
/// # Safety
/// `words` is null or has `ceil(samples / 32)` words.
pub unsafe fn sample_mask_of(words: *const VkSampleMask, samples: u32) -> u64 {
    if words.is_null() {
        return !0;
    }
    let n = (samples as usize).div_ceil(32).clamp(1, 2);
    // SAFETY: the words of the mask, as the caller promises.
    let mut mask = (0..n).fold(0u64, |m, i| m | u64::from(unsafe { *words.add(i) }) << (32 * i));
    if n < 2 {
        mask |= !0u64 << 32;
    }
    mask
}

/// The state a create info states.
///
/// # Safety
/// `ci` must be a valid create info whose state structures are valid when non-null. `targets` are the attachments
/// (from the render pass or the rendering info), when the pipeline states them.
pub unsafe fn read(ci: &VkGraphicsPipelineCreateInfo, dynamic: DynamicFlags, targets: Option<Targets>) -> GraphicsState {
    // SAFETY: per the contract above.
    unsafe {
        let vertex_input = ci.pVertexInputState.as_ref().map(|vi| VertexInput {
            bindings: slice(vi.pVertexBindingDescriptions, vi.vertexBindingDescriptionCount).to_vec(),
            attributes: slice(vi.pVertexAttributeDescriptions, vi.vertexAttributeDescriptionCount).to_vec(),
            divisors: find::<VkPipelineVertexInputDivisorStateCreateInfo>(vi.pNext)
                .map(|d| slice(d.pVertexBindingDivisors, d.vertexBindingDivisorCount).to_vec())
                .unwrap_or_default(),
        });
        let input_assembly = ci.pInputAssemblyState.as_ref().map(|i| InputAssembly { topology: i.topology, restart: i.primitiveRestartEnable != 0 });
        let tessellation = ci.pTessellationState.as_ref().map(|t| TessState {
            patch_points: t.patchControlPoints,
            upper_left: find::<VkPipelineTessellationDomainOriginStateCreateInfo>(t.pNext).is_none_or(|o| o.domainOrigin == VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT),
        });
        let viewport = ci.pViewportState.as_ref().map(|v| ViewportState {
            viewports: slice(v.pViewports, v.viewportCount).to_vec(),
            scissors: slice(v.pScissors, v.scissorCount).to_vec(),
            viewport_count: v.viewportCount,
            scissor_count: v.scissorCount,
            depth_neg_one: find::<VkPipelineViewportDepthClipControlCreateInfoEXT>(v.pNext).is_some_and(|c| c.negativeOneToOne != 0),
            clamp_range: find::<VkPipelineViewportDepthClampControlCreateInfoEXT>(v.pNext)
                .filter(|c| c.depthClampMode == VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT && !c.pDepthClampRange.is_null())
                // (A user-defined mode names a valid range.)
                .map(|c| ((*c.pDepthClampRange).minDepthClamp, (*c.pDepthClampRange).maxDepthClamp)),
            swizzles: find::<VkPipelineViewportSwizzleStateCreateInfoNV>(v.pNext).filter(|_| !dynamic.viewport_swizzle).map_or_else(Vec::new, |s| slice(s.pViewportSwizzles, s.viewportCount).iter().map(swizzle_word).collect()),
            exclusive_count: find::<VkPipelineViewportExclusiveScissorStateCreateInfoNV>(v.pNext).map_or(0, |e| e.exclusiveScissorCount),
            exclusive_scissors: find::<VkPipelineViewportExclusiveScissorStateCreateInfoNV>(v.pNext)
                .filter(|_| !dynamic.exclusive_scissor)
                .map_or_else(Vec::new, |e| slice(e.pExclusiveScissors, e.exclusiveScissorCount).to_vec()),
            w_scaling_enable: find::<VkPipelineViewportWScalingStateCreateInfoNV>(v.pNext).is_some_and(|w| w.viewportWScalingEnable != 0),
            w_scalings: find::<VkPipelineViewportWScalingStateCreateInfoNV>(v.pNext)
                .filter(|_| !dynamic.viewport_w_scaling)
                .map_or_else(Vec::new, |w| slice(w.pViewportWScalings, w.viewportCount).iter().map(|c| (c.xcoeff, c.ycoeff)).collect()),
        });
        let raster = ci.pRasterizationState.as_ref().map(|r| Raster {
            discard: r.rasterizerDiscardEnable != 0,
            polygon_mode: r.polygonMode,
            cull: r.cullMode,
            front_face: r.frontFace,
            depth_clamp: r.depthClampEnable != 0,
            bias_enable: r.depthBiasEnable != 0,
            bias_representation: find::<VkDepthBiasRepresentationInfoEXT>(r.pNext).map(crate::formats::BiasRepr::of),
            bias_constant: r.depthBiasConstantFactor,
            bias_clamp: r.depthBiasClamp,
            bias_slope: r.depthBiasSlopeFactor,
            line_width: r.lineWidth,
            clip: find::<VkPipelineRasterizationDepthClipStateCreateInfoEXT>(r.pNext).map(|c| c.depthClipEnable != 0),
            provoking_last: find::<VkPipelineRasterizationProvokingVertexStateCreateInfoEXT>(r.pNext)
                .is_some_and(|p| p.provokingVertexMode == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT),
            stream: find::<VkPipelineRasterizationStateStreamCreateInfoEXT>(r.pNext).map_or(0, |p| p.rasterizationStream),
            line_mode: find::<VkPipelineRasterizationLineStateCreateInfo>(r.pNext).map_or(VK_LINE_RASTERIZATION_MODE_DEFAULT, |l| l.lineRasterizationMode),
            stipple_enable: find::<VkPipelineRasterizationLineStateCreateInfo>(r.pNext).is_some_and(|l| l.stippledLineEnable != 0),
            stipple_factor: find::<VkPipelineRasterizationLineStateCreateInfo>(r.pNext).map_or(1, |l| l.lineStippleFactor),
            stipple_pattern: find::<VkPipelineRasterizationLineStateCreateInfo>(r.pNext).map_or(0xffff, |l| l.lineStipplePattern),
            conservative: find::<VkPipelineRasterizationConservativeStateCreateInfoEXT>(r.pNext)
                .map_or(VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, |c| c.conservativeRasterizationMode),
            extra_overestimation: find::<VkPipelineRasterizationConservativeStateCreateInfoEXT>(r.pNext).map_or(0.0, |c| c.extraPrimitiveOverestimationSize),
        });
        let multisample = ci.pMultisampleState.as_ref().map(|m| {
            let locations = find::<VkPipelineSampleLocationsStateCreateInfoEXT>(m.pNext);
            Multisample {
                samples: m.rasterizationSamples as u32,
                locations_enable: locations.is_some_and(|l| l.sampleLocationsEnable != 0),
                locations: locations.map(|l| SampleLocations::of(&l.sampleLocationsInfo)),
                sample_mask: sample_mask_of(m.pSampleMask, m.rasterizationSamples as u32),
                alpha_to_coverage: m.alphaToCoverageEnable != 0,
                alpha_to_one: m.alphaToOneEnable != 0,
                coverage_to_color: find::<VkPipelineCoverageToColorStateCreateInfoNV>(m.pNext).is_some_and(|c| c.coverageToColorEnable != 0),
                coverage_location: find::<VkPipelineCoverageToColorStateCreateInfoNV>(m.pNext).map_or(0, |c| c.coverageToColorLocation),
                sample_shading: m.sampleShadingEnable != 0,
                min_sample_shading: m.minSampleShading,
            }
        });
        let depth_stencil = ci.pDepthStencilState.as_ref().map(|d| DepthStencil {
            depth_test: d.depthTestEnable != 0,
            depth_write: d.depthWriteEnable != 0,
            compare_op: d.depthCompareOp,
            bounds_test: d.depthBoundsTestEnable != 0,
            stencil_test: d.stencilTestEnable != 0,
            front: d.front,
            back: d.back,
            min_bounds: d.minDepthBounds,
            max_bounds: d.maxDepthBounds,
            ordered: d.flags & (VK_PIPELINE_DEPTH_STENCIL_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_DEPTH_ACCESS_BIT_EXT | VK_PIPELINE_DEPTH_STENCIL_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_STENCIL_ACCESS_BIT_EXT),
        });
        let blend = ci.pColorBlendState.as_ref().map(|c| Blend {
            attachments: slice(c.pAttachments, c.attachmentCount).to_vec(),
            constants: c.blendConstants,
            write_enables: find::<VkPipelineColorWriteCreateInfoEXT>(c.pNext)
                .map(|w| slice(w.pColorWriteEnables, w.attachmentCount).iter().map(|&e| e != 0).collect())
                .unwrap_or_default(),
            logic_op_enable: c.logicOpEnable != 0,
            logic_op: c.logicOp,
            advanced: find::<VkPipelineColorBlendAdvancedStateCreateInfoEXT>(c.pNext).map(|a| (a.srcPremultiplied != 0, a.dstPremultiplied != 0, a.blendOverlap as u32)),
            ordered: c.flags & VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT != 0,
        });
        let discard = find::<VkPipelineDiscardRectangleStateCreateInfoEXT>(ci.pNext).map(|d| DiscardState {
            mode: d.discardRectangleMode,
            count: d.discardRectangleCount,
            rects: if dynamic.discard_rectangles { Vec::new() } else { slice(d.pDiscardRectangles, d.discardRectangleCount).to_vec() },
        });
        let fragment_rate = find::<VkPipelineFragmentShadingRateStateCreateInfoKHR>(ci.pNext)
            .map(|r| crate::fsr::Rate::new(r.fragmentSize, r.combinerOps))
            // (`VK_NV_fragment_shading_rate_enums`: the rate is an enumerant.)
            .or_else(|| find::<VkPipelineFragmentShadingRateEnumStateCreateInfoNV>(ci.pNext).map(|r| crate::fsr::Rate::of_enum(r.shadingRate, r.combinerOps)));
        GraphicsState { dynamic, vertex_input, input_assembly, tessellation, viewport, raster, multisample, depth_stencil, blend, targets, discard, fragment_rate }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_shader::SampleKind;

    fn input(format: VkFormat, offset: u32) -> VertexInput {
        VertexInput {
            bindings: vec![VkVertexInputBindingDescription { binding: 0, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_VERTEX }],
            attributes: vec![VkVertexInputAttributeDescription { location: 0, binding: 0, format, offset }],
            divisors: Vec::new(),
        }
    }

    #[test]
    fn the_viewport_swizzle_is_packed_three_bits_a_component_and_the_identity_is_none() {
        let sw = |x, y, z, w| swizzle_word(&VkViewportSwizzleNV { x, y, z, w });
        assert_eq!(
            sw(VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_X_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_Y_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_Z_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_W_NV),
            0
        );
        // x' = -y, y' = x, z' = -z, w' = w
        let word = sw(VK_VIEWPORT_COORDINATE_SWIZZLE_NEGATIVE_Y_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_X_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_NEGATIVE_Z_NV, VK_VIEWPORT_COORDINATE_SWIZZLE_POSITIVE_W_NV);
        assert_eq!(word, vk_shader::NV_SWIZZLE_ON | 3 | 0 << 3 | 5 << 6 | 6 << 9);
    }

    #[test]
    fn a_format_read_as_its_own_class_at_an_aligned_offset_is_fetched_natively() {
        assert!(!input(VK_FORMAT_R32_SFLOAT, 4).needs_reinterpret(&[(0, SampleKind::Float)]));
        assert!(!input(VK_FORMAT_R32_SINT, 0).needs_reinterpret(&[(0, SampleKind::Sint)]));
        assert!(!input(VK_FORMAT_R16_UNORM, 2).needs_reinterpret(&[(0, SampleKind::Float)]));
    }

    #[test]
    fn another_scalar_class_or_a_misplaced_attribute_is_pulled() {
        assert!(input(VK_FORMAT_R32_SFLOAT, 0).needs_reinterpret(&[(0, SampleKind::Uint)]));
        assert!(input(VK_FORMAT_R8_UNORM, 0).needs_reinterpret(&[(0, SampleKind::Sint)]));
        // R32 at an offset that is not a multiple of 4, R16 at an odd one.
        assert!(input(VK_FORMAT_R32_UINT, 2).needs_reinterpret(&[(0, SampleKind::Uint)]));
        assert!(input(VK_FORMAT_R16_SINT, 1).needs_reinterpret(&[(0, SampleKind::Sint)]));
        // (An attribute the shader does not read does not count.)
        assert!(!input(VK_FORMAT_R32_UINT, 2).needs_reinterpret(&[(1, SampleKind::Uint)]));
    }

    /// `n` attributes from `n` bindings, the first at location `first`.
    fn many(first: u32, n: u32) -> VertexInput {
        VertexInput {
            bindings: (0..n).map(|binding| VkVertexInputBindingDescription { binding, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_VERTEX }).collect(),
            attributes: (0..n).map(|i| VkVertexInputAttributeDescription { location: first + i, binding: i, format: VK_FORMAT_R32G32B32A32_SFLOAT, offset: 0 }).collect(),
            divisors: Vec::new(),
        }
    }

    #[test]
    fn locations_past_the_vertex_stage_are_pulled() {
        let all: Vec<u32> = (0..32).collect();
        assert!(!many(0, 16).exceeds_vertex_limits(&all[..16], 32, 16, false));
        assert!(many(0, 17).exceeds_vertex_limits(&all[..17], 32, 16, false));
        assert!(many(0, 32).exceeds_vertex_limits(&all, 32, 16, false));
        // One attribute is within the count, its location is not.
        assert!(!many(15, 1).exceeds_vertex_limits(&[15], 8, 16, false));
        assert!(many(16, 1).exceeds_vertex_limits(&[16], 8, 16, false));
        // An input nothing describes takes a location too, an attribute the shader does not read takes none.
        assert!(many(0, 1).exceeds_vertex_limits(&[0, 20], 8, 16, false));
        assert!(!many(0, 32).exceeds_vertex_limits(&[0], 8, 16, false));
        // (A device with more attributes fetches them itself.)
        assert!(!many(0, 32).exceeds_vertex_limits(&all, 32, 32, false));
    }

    #[test]
    fn vertex_formats_are_classed_by_what_the_fetch_produces() {
        use crate::formats::vertex_class;
        assert_eq!(vertex_class(VK_FORMAT_R8G8B8A8_UNORM), Some(SampleKind::Float));
        assert_eq!(vertex_class(VK_FORMAT_R8G8B8A8_SSCALED), Some(SampleKind::Float));
        assert_eq!(vertex_class(VK_FORMAT_R16_SINT), Some(SampleKind::Sint));
        assert_eq!(vertex_class(VK_FORMAT_A2B10G10R10_UINT_PACK32), Some(SampleKind::Uint));
        assert_eq!(vertex_class(VK_FORMAT_A2B10G10R10_SINT_PACK32), Some(SampleKind::Sint));
        assert_eq!(vertex_class(VK_FORMAT_R64_SFLOAT), None);
    }
}
