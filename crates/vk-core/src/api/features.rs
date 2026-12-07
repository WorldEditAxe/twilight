//! `VkPhysicalDeviceFeatures2` / `VkPhysicalDeviceProperties2` pNext chains.
//!
//! The application passes structures with unspecified contents: every structure of the chain that the emulator knows is
//! overwritten completely. Structures it does not know are left alone, as the specification allows.

use std::mem::size_of;

use vk_types::*;

use crate::device::Enabled;
use crate::instance::PhysicalDevice;
use crate::util::fixed_cstr;

/// Zeroes the structure behind `p` (of type `T`), keeping `sType` and `pNext`.
///
/// The update-after-bind limits of the descriptor indexing properties (`VkPhysicalDeviceDescriptorIndexingProperties`, and
/// the same members of `VkPhysicalDeviceVulkan12Properties`): a binding updated after bind is a binding like any other,
/// so they are at least the limits of the others; the arrays no WebGPU binding holds are read by hand (`crate::bindless`) or through the
/// arena and the pooled images, which take the 500000 elements the specification asks for. Nothing is native to non-uniform indexing.
macro_rules! indexing_limits {
    ($v:ident, $l:expr) => {{
        let l = &$l;
        $v.maxUpdateAfterBindDescriptorsInAllPools = 500_000;
        $v.maxPerStageDescriptorUpdateAfterBindSamplers = 500_000;
        $v.maxPerStageDescriptorUpdateAfterBindUniformBuffers = l.maxPerStageDescriptorUniformBuffers;
        $v.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500_000;
        $v.maxPerStageDescriptorUpdateAfterBindSampledImages = 500_000;
        $v.maxPerStageDescriptorUpdateAfterBindStorageImages = 500_000;
        $v.maxPerStageDescriptorUpdateAfterBindInputAttachments = l.maxPerStageDescriptorInputAttachments;
        $v.maxPerStageUpdateAfterBindResources = 500_000;
        $v.maxDescriptorSetUpdateAfterBindSamplers = 500_000;
        $v.maxDescriptorSetUpdateAfterBindUniformBuffers = l.maxDescriptorSetUniformBuffers;
        $v.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = l.maxDescriptorSetUniformBuffersDynamic;
        $v.maxDescriptorSetUpdateAfterBindStorageBuffers = 500_000;
        $v.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = l.maxDescriptorSetStorageBuffersDynamic;
        $v.maxDescriptorSetUpdateAfterBindSampledImages = 500_000;
        $v.maxDescriptorSetUpdateAfterBindStorageImages = 500_000;
        $v.maxDescriptorSetUpdateAfterBindInputAttachments = l.maxDescriptorSetInputAttachments;
    }};
}

/// # Safety
/// `p` must start a structure of type `T` that is valid for writes.
pub(super) unsafe fn reset<'a, T>(p: *mut VkBaseOutStructure) -> &'a mut T {
    // SAFETY: per the contract above; every structure starts with sType and pNext.
    unsafe {
        let (t, n) = ((*p).sType, (*p).pNext);
        std::ptr::write_bytes(p as *mut u8, 0, size_of::<T>());
        (*p).sType = t;
        (*p).pNext = n;
        &mut *(p as *mut T)
    }
}

/// Fills `vkGetPhysicalDeviceFeatures2`'s output: every feature structure of the chain that the emulator knows.
///
/// # Safety
/// `p` must be a valid `VkPhysicalDeviceFeatures2` with a valid output chain.
pub unsafe fn fill_features2(pd: &PhysicalDevice, p: *mut VkPhysicalDeviceFeatures2) {
    // SAFETY: per the contract above.
    unsafe {
        (*p).features = pd.features();
        let mut n = (*p).pNext as *mut VkBaseOutStructure;
        while !n.is_null() {
            crate::features::fill(pd, n);
            n = (*n).pNext;
        }
    }
}

/// What `vkCreateDevice` enabled, from the extension list and the feature structures of the create info.
///
/// # Safety
/// `ci` must be a valid `VkDeviceCreateInfo`.
pub unsafe fn enabled_from(ci: &VkDeviceCreateInfo, extensions: Vec<String>) -> Enabled {
    let mut e = Enabled { extensions, ..Enabled::default() };
    // SAFETY: a valid input chain.
    e.features = unsafe { crate::features::enabled_in(ci.pNext) };
    // The core features the engine reads at draw time (the others are not told apart: they are on as far as the device has them).
    // SAFETY: a valid create info.
    unsafe {
        let core = match crate::util::find::<VkPhysicalDeviceFeatures2>(ci.pNext) {
            Some(f2) => Some(f2.features),
            None => ci.pEnabledFeatures.as_ref().copied(),
        };
        if let Some(c) = core {
            for (name, on) in [("depthBounds", c.depthBounds), ("logicOp", c.logicOp), ("sparseResidencyBuffer", c.sparseResidencyBuffer)] {
                if on != 0 {
                    e.features.insert(name);
                }
            }
        }
    }
    e.timeline_semaphore = e.has_feature("timelineSemaphore");
    e.host_query_reset = e.has_feature("hostQueryReset");
    e.imageless_framebuffer = e.has_feature("imagelessFramebuffer");
    e.dynamic_rendering = e.has_feature("dynamicRendering");
    // The extensions imply their features.
    e.timeline_semaphore |= e.has_extension("VK_KHR_timeline_semaphore");
    e.host_query_reset |= e.has_extension("VK_EXT_host_query_reset");
    e.imageless_framebuffer |= e.has_extension("VK_KHR_imageless_framebuffer");
    e
}

/// Whether every feature the create info enables is supported: the core features (`pEnabledFeatures` or a
/// `VkPhysicalDeviceFeatures2` in the chain) and the named ones of the feature structures.
///
/// # Safety
/// `ci` must be a valid `VkDeviceCreateInfo`.
pub unsafe fn features_available(pd: &PhysicalDevice, ci: &VkDeviceCreateInfo, enabled: &Enabled) -> bool {
    // SAFETY: valid input; a features structure is `VkBool32`s only.
    unsafe {
        let core = match crate::util::find::<VkPhysicalDeviceFeatures2>(ci.pNext) {
            Some(f2) => Some(&f2.features),
            None => ci.pEnabledFeatures.as_ref(),
        };
        if let Some(requested) = core {
            let words = size_of::<VkPhysicalDeviceFeatures>() / size_of::<VkBool32>();
            let want = std::slice::from_raw_parts(requested as *const _ as *const VkBool32, words);
            let have_features = pd.features();
            let have = std::slice::from_raw_parts(&have_features as *const _ as *const VkBool32, words);
            if want.iter().zip(have).any(|(w, h)| *w != 0 && *h == 0) {
                return false;
            }
        }
    }
    enabled.features.iter().all(|f| crate::features::supported(pd, f))
}

const DEVICE_UUID: [u8; 16] = *b"TwilightVkDevice";
const DRIVER_UUID: [u8; 16] = *b"TwilightVkDriver";
/// The image layouts a host image copy accepts: every layout, as the emulator has none.
const HOST_COPY_LAYOUTS: &[VkImageLayout] = &[
    VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR,
    VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
    VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
    VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT,
];

/// Reports the host copy layouts the way the "count, then array" queries do.
///
/// # Safety
/// `out` must be null or have room for `*count` layouts.
unsafe fn layouts(count: &mut u32, out: *mut VkImageLayout) {
    let n = if out.is_null() { HOST_COPY_LAYOUTS.len() } else { HOST_COPY_LAYOUTS.len().min(*count as usize) };
    if !out.is_null() {
        // SAFETY: per the contract above.
        unsafe { std::ptr::copy_nonoverlapping(HOST_COPY_LAYOUTS.as_ptr(), out, n) };
    }
    *count = n as u32;
}

/// Maintenance5 limits, shared by `VkPhysicalDeviceMaintenance5Properties` and the Vulkan 1.4 structure.
const POLYGON_MODE_POINT_SIZE: VkBool32 = 1;
/// The largest instance divisor a vertex binding takes (the pulled vertex stage divides with 32-bit integers).
const MAX_VERTEX_ATTRIB_DIVISOR: u32 = 0x0FFF_FFFF;

/// The multiview limits (reported with the feature off: the values the specification requires of an implementation).
const MAX_MULTIVIEW_VIEWS: u32 = 6;
const MAX_MULTIVIEW_INSTANCE_INDEX: u32 = 134217727;

/// The inline uniform block limits: bytes of one block and blocks per stage / set (the required minimum is 4 of 256).
pub(super) const INLINE_BLOCK_SIZE: u32 = 4096;
use crate::instance::INLINE_BLOCKS;

/// `VkPhysicalDevicePushDescriptorProperties::maxPushDescriptors`.
pub const MAX_PUSH_DESCRIPTORS: u32 = 32;

/// The id of this driver. The registry has none for it, so the reserved value stands for it: no application takes the driver for a
/// vendor's and applies that vendor's workarounds (an id Khronos assigns replaces it).
const DRIVER_ID: VkDriverId = VK_DRIVER_ID_RESERVED_31;
/// The release of the CTS the driver was run against (`cts/patches/README.md` lists the corrections that suite needed). A claim of this
/// project, not a Khronos submission.
const CONFORMANCE_VERSION: VkConformanceVersion = VkConformanceVersion { major: 1, minor: 4, subminor: 7, patch: 0 };
const DRIVER_NAME: &str = "Twilight Vulkan";
const DRIVER_INFO: &str = "Vulkan on WebGPU (Twilight)";

/// `VkPhysicalDeviceFloatControlsProperties` / the same members of `VkPhysicalDeviceVulkan12Properties`: WGSL's
/// arithmetic keeps signed zeros, infinities and NaNs of 32-bit floats in practice (the backends do not enable fast
/// math). The denormal flushing is done by the translation per width (16 and 32 bits are independent; WGSL has no
/// 64-bit floats, they are emulated), and the rounding mode is round to nearest even for all of them.
const FLOAT_CONTROLS: (VkShaderFloatControlsIndependence, VkShaderFloatControlsIndependence, VkBool32) = (VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL, VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL, 1);

/// `VkPhysicalDeviceDepthStencilResolveProperties` / the same members of `VkPhysicalDeviceVulkan12Properties`: the depth and
/// the stencil of a subpass resolve by draws (`resolve.rs`), each aspect with a reduction of its own. The stencil has no
/// average (the specification leaves it out). A resolve of the shaders' own (`VK_EXT_custom_resolve`) is one of them for both.
const DEPTH_STENCIL_RESOLVE: (VkResolveModeFlags, VkResolveModeFlags, VkBool32, VkBool32) = (
    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT | VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
    1,
    1,
);

/// What the shaders' subgroups are: WGSL's (`subgroup_size` is in the adapter's range) with the `subgroups` feature, emulated ones
/// of four invocations without it (`gl_shader::subgroup_emu`).
struct Subgroups {
    min: u32,
    max: u32,
    stages: VkShaderStageFlags,
    operations: VkSubgroupFeatureFlags,
    quad: bool,
}

impl Subgroups {
    fn of(pd: &PhysicalDevice) -> Subgroups {
        let info = pd.adapter.info();
        // Without WGSL's subgroups a subgroup is four invocations, emulated, in every stage.
        let emulated = !pd.has(gpu::Feature::Subgroups);
        // Vertex shaders that use subgroups run as compute passes, tessellation, geometry, task and mesh shaders always do.
        let stages = VK_SHADER_STAGE_VERTEX_BIT
            | VK_SHADER_STAGE_TASK_BIT_EXT
            | VK_SHADER_STAGE_MESH_BIT_EXT
            | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
            | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
            | VK_SHADER_STAGE_GEOMETRY_BIT
            | VK_SHADER_STAGE_FRAGMENT_BIT
            | VK_SHADER_STAGE_COMPUTE_BIT;
        let operations = VK_SUBGROUP_FEATURE_BASIC_BIT
            | VK_SUBGROUP_FEATURE_VOTE_BIT
            | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            | VK_SUBGROUP_FEATURE_BALLOT_BIT
            | VK_SUBGROUP_FEATURE_SHUFFLE_BIT
            | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT
            | VK_SUBGROUP_FEATURE_CLUSTERED_BIT
            | VK_SUBGROUP_FEATURE_QUAD_BIT
            | VK_SUBGROUP_FEATURE_ROTATE_BIT
            | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT
            // (The partition is a ballot the invocations of one value compare; the scans run over it.)
            | VK_SUBGROUP_FEATURE_PARTITIONED_BIT_EXT;
        if emulated {
            let n = vk_shader::EMULATED_SUBGROUP_SIZE;
            return Subgroups { min: n, max: n, stages, operations, quad: true };
        }
        // (A browser that does not state the sizes has them in the range WebGPU allows.)
        let (min, max) = if info.subgroup_max_size == 0 { (4, 128) } else { (info.subgroup_min_size.max(1), info.subgroup_max_size) };
        Subgroups { min, max, stages, operations, quad: true }
    }

    fn size(&self) -> u32 {
        self.max
    }

    fn quad_in_all_stages(&self) -> VkBool32 {
        self.quad as VkBool32
    }
}

/// The offset a view of a storage texel buffer starts at, in bytes: a shader that names no format for the buffer reads it through a
/// WebGPU storage binding at the view's offset, which WebGPU wants at the alignment of its storage bindings (it is not relaxed to
/// the size of a texel). The uniform texel buffers are copied into a mirror, which takes any offset a texel can have.
fn storage_texel_alignment(pd: &PhysicalDevice) -> u64 {
    u64::from(pd.adapter.limits().min_storage_buffer_offset_alignment).max(16)
}

/// Fills `vkGetPhysicalDeviceProperties2`'s output.
///
/// # Safety
/// `p` must be a valid `VkPhysicalDeviceProperties2` with a valid output chain.
pub unsafe fn fill_properties2(pd: &PhysicalDevice, p: *mut VkPhysicalDeviceProperties2) {
    // SAFETY: per the contract above.
    unsafe {
        (*p).properties = pd.properties();
        let mut n = (*p).pNext as *mut VkBaseOutStructure;
        while !n.is_null() {
            match (*n).sType {
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceVulkan11Properties>(n);
                    v.deviceUUID = DEVICE_UUID;
                    v.driverUUID = DRIVER_UUID;
                    let g = Subgroups::of(pd);
                    (v.subgroupSize, v.subgroupSupportedStages, v.subgroupSupportedOperations, v.subgroupQuadOperationsInAllStages) =
                        (g.size(), g.stages, g.operations, g.quad_in_all_stages());
                    v.pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY;
                    v.maxPerSetDescriptors = 1024;
                    v.maxMemoryAllocationSize = crate::instance::max_buffer_bytes(&pd.adapter);
                    (v.maxMultiviewViewCount, v.maxMultiviewInstanceIndex) = (MAX_MULTIVIEW_VIEWS, MAX_MULTIVIEW_INSTANCE_INDEX);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceVulkan12Properties>(n);
                    v.driverID = DRIVER_ID;
                    v.driverName = fixed_cstr(DRIVER_NAME);
                    v.driverInfo = fixed_cstr(DRIVER_INFO);
                    v.conformanceVersion = CONFORMANCE_VERSION;
                    v.maxTimelineSemaphoreValueDifference = u64::MAX >> 1;
                    (v.filterMinmaxSingleComponentFormats, v.filterMinmaxImageComponentMapping) = (1, 1);
                    indexing_limits!(v, pd.limits);
                    v.framebufferIntegerColorSampleCounts = crate::instance::SAMPLE_COUNTS;
                    (v.denormBehaviorIndependence, v.roundingModeIndependence, v.shaderSignedZeroInfNanPreserveFloat32) = FLOAT_CONTROLS;
                    // 16-bit floats keep them the way 32-bit ones do (WGSL's `f16`), whether or not the device offers the type.
                    v.shaderSignedZeroInfNanPreserveFloat16 = 1;
                    // Arithmetic rounds to nearest even, the one mode there is (an execution mode asking for it changes nothing).
                    (v.shaderRoundingModeRTEFloat16, v.shaderRoundingModeRTEFloat32) = (1, 1);
                    // A half float is an `f32` that is rounded after every instruction, so its denormals are kept, and the
                    // translation flushes them (and those of a single) where an entry point asks for it.
                    (v.shaderDenormPreserveFloat16, v.shaderDenormFlushToZeroFloat16, v.shaderDenormFlushToZeroFloat32) = (1, 1, 1);
                    (v.shaderSignedZeroInfNanPreserveFloat64, v.shaderRoundingModeRTEFloat64, v.shaderDenormPreserveFloat64) = (1, 1, 1);
                    (v.supportedDepthResolveModes, v.supportedStencilResolveModes, v.independentResolveNone, v.independentResolve) = DEPTH_STENCIL_RESOLVE;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceDriverProperties>(n);
                    v.driverID = DRIVER_ID;
                    v.driverName = fixed_cstr(DRIVER_NAME);
                    v.driverInfo = fixed_cstr(DRIVER_INFO);
                    v.conformanceVersion = CONFORMANCE_VERSION;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceIDProperties>(n);
                    v.deviceUUID = DEVICE_UUID;
                    v.driverUUID = DRIVER_UUID;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                    let g = Subgroups::of(pd);
                    let v = reset::<VkPhysicalDeviceSubgroupProperties>(n);
                    (v.subgroupSize, v.supportedStages, v.supportedOperations, v.quadOperationsInAllStages) =
                        (g.size(), g.stages, g.operations, g.quad_in_all_stages());
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceExternalMemoryHostPropertiesEXT>(n).minImportedHostPointerAlignment = crate::memory::HOST_POINTER_ALIGNMENT;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_PROPERTIES_KHR => {
                    // The results of a query cannot be copied by a command: they are the host's.
                    reset::<VkPhysicalDevicePerformanceQueryPropertiesKHR>(n).allowCommandBufferQueryCopies = 0;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceMapMemoryPlacedPropertiesEXT>(n).minPlacedMemoryMapAlignment = crate::memory::PLACED_ALIGNMENT;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceMaintenance3Properties>(n);
                    v.maxPerSetDescriptors = 1024;
                    v.maxMemoryAllocationSize = crate::instance::max_buffer_bytes(&pd.adapter);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES => {
                    reset::<VkPhysicalDeviceTimelineSemaphoreProperties>(n).maxTimelineSemaphoreValueDifference = u64::MAX >> 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES => {
                    reset::<VkPhysicalDevicePointClippingProperties>(n).pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceMultiviewProperties>(n);
                    (v.maxMultiviewViewCount, v.maxMultiviewInstanceIndex) = (MAX_MULTIVIEW_VIEWS, MAX_MULTIVIEW_INSTANCE_INDEX);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceSamplerFilterMinmaxProperties>(n);
                    // (The reduction is made on the texels as they are read, before the view's swizzle.)
                    (v.filterMinmaxSingleComponentFormats, v.filterMinmaxImageComponentMapping) = (1, 1);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES => {
                    reset::<VkPhysicalDeviceProtectedMemoryProperties>(n);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_12_PROPERTIES_KHR => {
                    reset::<VkPhysicalDeviceMaintenance12PropertiesKHR>(n).maxInputAttachmentIndex = pd.limits.maxPerStageDescriptorInputAttachments;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceDescriptorIndexingProperties>(n);
                    indexing_limits!(v, pd.limits);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceDepthStencilResolveProperties>(n);
                    (v.supportedDepthResolveModes, v.supportedStencilResolveModes, v.independentResolveNone, v.independentResolve) = DEPTH_STENCIL_RESOLVE;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceFloatControlsProperties>(n);
                    (v.denormBehaviorIndependence, v.roundingModeIndependence, v.shaderSignedZeroInfNanPreserveFloat32) = FLOAT_CONTROLS;
                    // 16-bit floats keep them the way 32-bit ones do (WGSL's `f16`), whether or not the device offers the type.
                    v.shaderSignedZeroInfNanPreserveFloat16 = 1;
                    // Arithmetic rounds to nearest even, the one mode there is (an execution mode asking for it changes nothing).
                    (v.shaderRoundingModeRTEFloat16, v.shaderRoundingModeRTEFloat32) = (1, 1);
                    // A half float is an `f32` that is rounded after every instruction, so its denormals are kept, and the
                    // translation flushes them (and those of a single) where an entry point asks for it.
                    (v.shaderDenormPreserveFloat16, v.shaderDenormFlushToZeroFloat16, v.shaderDenormFlushToZeroFloat32) = (1, 1, 1);
                    (v.shaderSignedZeroInfNanPreserveFloat64, v.shaderRoundingModeRTEFloat64, v.shaderDenormPreserveFloat64) = (1, 1, 1);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceVulkan13Properties>(n);
                    let g = Subgroups::of(pd);
                    (v.minSubgroupSize, v.maxSubgroupSize) = (g.min, g.max);
                    v.maxComputeWorkgroupSubgroups = pd.limits.maxComputeWorkGroupInvocations;
                    // (Task and mesh shaders are compute passes: the size of the subgroups is the same for them.)
                    v.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
                    (v.maxInlineUniformBlockSize, v.maxPerStageDescriptorInlineUniformBlocks, v.maxDescriptorSetInlineUniformBlocks) =
                        (INLINE_BLOCK_SIZE, INLINE_BLOCKS, INLINE_BLOCKS);
                    (v.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks, v.maxDescriptorSetUpdateAfterBindInlineUniformBlocks) =
                        (INLINE_BLOCKS, INLINE_BLOCKS);
                    v.maxInlineUniformTotalSize = INLINE_BLOCK_SIZE * INLINE_BLOCKS;
                    v.storageTexelBufferOffsetAlignmentBytes = storage_texel_alignment(pd);
                    v.storageTexelBufferOffsetSingleTexelAlignment = 0;
                    v.uniformTexelBufferOffsetAlignmentBytes = 16;
                    v.uniformTexelBufferOffsetSingleTexelAlignment = 1;
                    v.maxBufferSize = crate::instance::max_buffer_bytes(&pd.adapter);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => {
                    reset::<VkPhysicalDeviceMaintenance4Properties>(n).maxBufferSize = crate::instance::max_buffer_bytes(&pd.adapter);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceSubgroupSizeControlProperties>(n);
                    let g = Subgroups::of(pd);
                    (v.minSubgroupSize, v.maxSubgroupSize) = (g.min, g.max);
                    v.maxComputeWorkgroupSubgroups = pd.limits.maxComputeWorkGroupInvocations;
                    // (Task and mesh shaders are compute passes: the size of the subgroups is the same for them.)
                    v.requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR => {
                    reset::<VkPhysicalDeviceCooperativeMatrixPropertiesKHR>(n).cooperativeMatrixSupportedStages = crate::coopmat::SUPPORTED_STAGES;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_NV => {
                    reset::<VkPhysicalDeviceCooperativeMatrixPropertiesNV>(n).cooperativeMatrixSupportedStages = crate::coopmat::SUPPORTED_STAGES;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV => {
                    let v = reset::<VkPhysicalDeviceCooperativeVectorPropertiesNV>(n);
                    v.cooperativeVectorSupportedStages = crate::coopvec::SUPPORTED_STAGES;
                    (v.cooperativeVectorTrainingFloat16Accumulation, v.cooperativeVectorTrainingFloat32Accumulation) = (1, 1);
                    v.maxCooperativeVectorComponents = crate::coopvec::MAX_COMPONENTS;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_TENSOR_PROPERTIES_ARM => {
                    // (The capture data of tensors is not offered: the sizes of it stay 0.)
                    reset::<VkPhysicalDeviceDescriptorBufferTensorPropertiesARM>(n).tensorDescriptorSize = crate::descbuf::TENSOR_DESCRIPTOR_SIZE as usize;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_PROPERTIES_ARM => {
                    let v = reset::<VkPhysicalDeviceTensorPropertiesARM>(n);
                    // (The bytes of a tensor are addressed with 32-bit arithmetic: see `tensor::max_size`.)
                    let size = crate::tensor::max_size(u64::from(pd.limits.maxStorageBufferRange));
                    v.maxTensorDimensionCount = crate::tensor::MAX_RANK as u32;
                    (v.maxTensorElements, v.maxPerDimensionTensorElements, v.maxTensorSize, v.maxTensorStride) = (size, size, size, size as i64);
                    v.maxTensorShaderAccessArrayLength = crate::tensor::MAX_ACCESS_ELEMENTS;
                    v.maxTensorShaderAccessSize = crate::tensor::MAX_ACCESS_BYTES;
                    // A tensor is bound as a storage buffer, but a stage with more of them than WebGPU has storage buffers pools them in one.
                    let stage = crate::tensor::MAX_STAGE_TENSORS;
                    (v.maxPerStageDescriptorSetStorageTensors, v.maxDescriptorSetStorageTensors) = (stage, stage);
                    // (A set of tensors updated after binding holds as many as the other kinds of descriptors that are: a pipeline pools a
                    // stage's tensors past the few bound one by one, each element with its records, see `tensor::MAX_DESCRIPTORS`.)
                    let uab = crate::tensor::MAX_DESCRIPTORS;
                    (v.maxPerStageDescriptorUpdateAfterBindStorageTensors, v.maxDescriptorSetUpdateAfterBindStorageTensors) = (uab, uab);
                    v.shaderStorageTensorArrayNonUniformIndexingNative = 0;
                    v.shaderTensorSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_PROPERTIES_QCOM => {
                    let v = reset::<VkPhysicalDeviceImageProcessingPropertiesQCOM>(n);
                    let square = |n: u32| VkExtent2D { width: n, height: n };
                    v.maxWeightFilterPhases = crate::image_processing::MAX_WEIGHT_FILTER_PHASES;
                    v.maxWeightFilterDimension = square(crate::image_processing::MAX_WEIGHT_FILTER_DIMENSION);
                    v.maxBlockMatchRegion = square(crate::image_processing::MAX_BLOCK_MATCH_REGION);
                    v.maxBoxFilterBlockSize = square(crate::image_processing::MAX_BOX_FILTER_BLOCK_SIZE);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_2_PROPERTIES_QCOM => {
                    let window = crate::image_processing::MAX_BLOCK_MATCH_WINDOW;
                    reset::<VkPhysicalDeviceImageProcessing2PropertiesQCOM>(n).maxBlockMatchWindow = VkExtent2D { width: window, height: window };
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_CONSTANT_BANK_PROPERTIES_NV => {
                    let v = reset::<VkPhysicalDevicePushConstantBankPropertiesNV>(n);
                    let banks = vk_shader::MAX_PUSH_BANKS;
                    (v.maxGraphicsPushConstantBanks, v.maxComputePushConstantBanks, v.maxGraphicsPushDataBanks, v.maxComputePushDataBanks) = (banks, banks, banks, banks);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_PROPERTIES_KHR => {
                    // (The order of a strip triangle's vertices follows the provoking vertex mode.)
                    reset::<VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR>(n).triStripVertexOrderIndependentOfProvokingVertex = 0;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR => {
                    // (Task and mesh shaders run as compute passes, which exchange the values of a derivative group alike.)
                    reset::<VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR>(n).meshAndTaskShaderDerivatives = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceInlineUniformBlockProperties>(n);
                    (v.maxInlineUniformBlockSize, v.maxPerStageDescriptorInlineUniformBlocks, v.maxDescriptorSetInlineUniformBlocks) =
                        (INLINE_BLOCK_SIZE, INLINE_BLOCKS, INLINE_BLOCKS);
                    (v.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks, v.maxDescriptorSetUpdateAfterBindInlineUniformBlocks) =
                        (INLINE_BLOCKS, INLINE_BLOCKS);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES => {
                    // Nothing is hardware accelerated (the operations are emulated with 4-element dot products).
                    reset::<VkPhysicalDeviceShaderIntegerDotProductProperties>(n);
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT => {
                    // The identifier is a digest of the code (see `pipeline_ext::module_identifier`).
                    reset::<VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT>(n).shaderModuleIdentifierAlgorithmUUID = *b"TwilightVkModId1";
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES => {
                    // Without a robustness feature a pipeline gets WebGPU's own checks: a buffer access out of bounds is clamped
                    // or dropped, an image access reads and writes a texel of the image or none.
                    let v = reset::<VkPhysicalDevicePipelineRobustnessProperties>(n);
                    v.defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                    v.defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                    v.defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                    v.defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceTexelBufferAlignmentProperties>(n);
                    v.storageTexelBufferOffsetAlignmentBytes = storage_texel_alignment(pd);
                    v.storageTexelBufferOffsetSingleTexelAlignment = 0;
                    v.uniformTexelBufferOffsetAlignmentBytes = 16;
                    v.uniformTexelBufferOffsetSingleTexelAlignment = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT => {
                    let v = reset::<VkPhysicalDeviceShaderObjectPropertiesEXT>(n);
                    v.shaderBinaryUUID = crate::shader_object::BINARY_UUID;
                    v.shaderBinaryVersion = crate::shader_object::BINARY_VERSION;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT => {
                    let v = reset::<VkPhysicalDeviceTransformFeedbackPropertiesEXT>(n);
                    v.maxTransformFeedbackStreams = 4;
                    v.maxTransformFeedbackBuffers = 4;
                    // (A capture writes one storage binding: its range is in one WebGPU buffer.)
                    v.maxTransformFeedbackBufferSize = (1u64 << 28).min(crate::windows::Geometry::from_env(&pd.adapter.limits()).segment).max(1 << 27);
                    v.maxTransformFeedbackStreamDataSize = 2048;
                    v.maxTransformFeedbackBufferDataSize = 2048;
                    v.maxTransformFeedbackBufferDataStride = 2048;
                    v.transformFeedbackQueries = 1;
                    v.transformFeedbackStreamsLinesTriangles = 1;
                    v.transformFeedbackRasterizationStreamSelect = 1;
                    v.transformFeedbackDraw = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT => {
                    // (The topology a draw uses is the one set, whatever the class of the pipeline's.)
                    reset::<VkPhysicalDeviceExtendedDynamicState3PropertiesEXT>(n).dynamicPrimitiveTopologyUnrestricted = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT => {
                    // (Unaligned attributes are fetched by the vertex shader, not by the vertex stage.)
                    reset::<VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT>(n).nativeUnalignedPerformance = 0;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT>(n).maxVertexAttribDivisor = MAX_VERTEX_ATTRIB_DIVISOR;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceVertexAttributeDivisorProperties>(n);
                    v.maxVertexAttribDivisor = MAX_VERTEX_ATTRIB_DIVISOR;
                    v.supportsNonZeroFirstInstance = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT => {
                    // The fragment stage tests each pixel against the triangle, line (a rectangle of the line's width) or point (a square)
                    // exactly (see `vk_shader::CONSERVATIVE_OFFSET`), for any overestimation size up to the maximum and for the
                    // underestimation. Degenerate triangles and lines (no area, endpoints within a subpixel) are culled.
                    let v = reset::<VkPhysicalDeviceConservativeRasterizationPropertiesEXT>(n);
                    v.primitiveOverestimationSize = crate::instance::PRIMITIVE_OVERESTIMATION_SIZE;
                    v.maxExtraPrimitiveOverestimationSize = crate::instance::MAX_EXTRA_OVERESTIMATION;
                    v.extraPrimitiveOverestimationSizeGranularity = 0.0;
                    v.primitiveUnderestimation = 1;
                    v.conservativePointAndLineRasterization = 1;
                    // (A shader that reads `gl_SampleMaskIn` after the depth test sees the bit of the sample it shades: the samples of a
                    // multisampled image are drawn one pass each, so a sample whose depth test fails has no color to write anyway.)
                    v.conservativeRasterizationPostDepthCoverage = 1;
                    // (`FullyCoveredEXT` is the same test with the box the pixel is, against the original triangle.)
                    v.fullyCoveredFragmentShaderInputVariable = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT => {
                    // The provoking vertex is a state of the pipeline (or of the command buffer); a triangle fan's
                    // is the first vertex of the fan either way, which transform feedback preserves.
                    let v = reset::<VkPhysicalDeviceProvokingVertexPropertiesEXT>(n);
                    v.provokingVertexModePerPipeline = 1;
                    v.transformFeedbackPreservesTriangleFanProvokingVertex = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT => {
                    // Pipelines are made when the libraries are linked: linking costs a pipeline creation, and the
                    // interpolation decorations of the stages are matched then.
                    let v = reset::<VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>(n);
                    v.graphicsPipelineLibraryFastLinking = 1;
                    v.graphicsPipelineLibraryIndependentInterpolationDecoration = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT => {
                    // A draw's samples are drawn one at a time, wherever the locations put them: any of the sample counts, with the
                    // locations of a pixel (the grid is one pixel) set for each draw.
                    let v = reset::<VkPhysicalDeviceSampleLocationsPropertiesEXT>(n);
                    v.sampleLocationSampleCounts = crate::instance::SAMPLE_COUNTS;
                    v.maxSampleLocationGridSize = crate::instance::SAMPLE_LOCATION_GRID;
                    v.sampleLocationCoordinateRange = [0.0, crate::instance::SAMPLE_LOCATION_RANGE_MAX];
                    v.sampleLocationSubPixelBits = 4;
                    v.variableSampleLocations = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT => {
                    // The operations are made by the fragment shader on a copy of the attachment taken before the draw (not coherent: the
                    // draw's own fragments do not see each other's), of every attachment, for any colors and overlaps.
                    let v = reset::<VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT>(n);
                    v.advancedBlendMaxColorAttachments = crate::instance::COLOR_ATTACHMENTS;
                    v.advancedBlendIndependentBlend = 1;
                    v.advancedBlendNonPremultipliedSrcColor = 1;
                    v.advancedBlendNonPremultipliedDstColor = 1;
                    v.advancedBlendCorrelatedOverlap = 1;
                    v.advancedBlendAllOperations = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES => {
                    reset::<VkPhysicalDeviceLineRasterizationProperties>(n).lineSubPixelPrecisionBits = 4;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT => crate::mesh::properties(pd, reset::<VkPhysicalDeviceMeshShaderPropertiesEXT>(n), MAX_MULTIVIEW_VIEWS),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_NV => crate::mesh::properties_nv(pd, reset::<VkPhysicalDeviceMeshShaderPropertiesNV>(n), MAX_MULTIVIEW_VIEWS),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR => crate::fsr::properties(reset::<VkPhysicalDeviceFragmentShadingRatePropertiesKHR>(n)),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_PROPERTIES_EXT => {
                    let v = reset::<VkPhysicalDeviceFragmentDensityMapPropertiesEXT>(n);
                    v.minFragmentDensityTexelSize = VkExtent2D { width: crate::fsr::DENSITY_TEXEL_MIN, height: crate::fsr::DENSITY_TEXEL_MIN };
                    v.maxFragmentDensityTexelSize = VkExtent2D { width: crate::fsr::DENSITY_TEXEL_MAX, height: crate::fsr::DENSITY_TEXEL_MAX };
                    // (A fragment is shaded once, whatever its area: the invocations are never more than the density asks for.)
                    v.fragmentDensityInvocations = 0;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_2_PROPERTIES_EXT => {
                    // A subsampled image is an image like any other here: it can be loaded from, and no coarse reconstruction is made.
                    let v = reset::<VkPhysicalDeviceFragmentDensityMap2PropertiesEXT>(n);
                    v.subsampledLoads = 1;
                    v.subsampledCoarseReconstructionEarlyAccess = 0;
                    v.maxSubsampledArrayLayers = 32;
                    v.maxDescriptorSetSubsampledSamplers = 32;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_OFFSET_PROPERTIES_EXT => {
                    // (An offset keeps the pixels of a quad in one region.)
                    reset::<VkPhysicalDeviceFragmentDensityMapOffsetPropertiesEXT>(n).fragmentDensityOffsetGranularity =
                        VkExtent2D { width: crate::fsr::DENSITY_TEXEL_MIN, height: crate::fsr::DENSITY_TEXEL_MIN };
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_LAYERED_PROPERTIES_VALVE => {
                    // (A layer of the map is a layer of an array texture: as many as a framebuffer has.)
                    reset::<VkPhysicalDeviceFragmentDensityMapLayeredPropertiesVALVE>(n).maxFragmentDensityMapLayers = pd.limits.maxFramebufferLayers;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceDiscardRectanglePropertiesEXT>(n).maxDiscardRectangles = vk_shader::MAX_DISCARD_RECTANGLES;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceMultiDrawPropertiesEXT>(n).maxMultiDrawCount = 2048;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT => {
                    let v = reset::<VkPhysicalDeviceRobustness2PropertiesEXT>(n);
                    // The checks are exact (to the word): the sizes are rounded to 4 bytes.
                    v.robustStorageBufferAccessSizeAlignment = 4;
                    v.robustUniformBufferAccessSizeAlignment = 4;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_PROPERTIES_EXT => {
                    // (A secondary command buffer is a list of commands that the replay runs: the nesting has no depth limit.)
                    reset::<VkPhysicalDeviceNestedCommandBufferPropertiesEXT>(n).maxCommandBufferNestingLevel = u32::MAX;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceCustomBorderColorPropertiesEXT>(n).maxCustomBorderColorSamplers = 4000;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT => crate::descbuf::properties(reset::<VkPhysicalDeviceDescriptorBufferPropertiesEXT>(n)),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT => crate::heap::properties(reset::<VkPhysicalDeviceDescriptorHeapPropertiesEXT>(n)),
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_DENSITY_MAP_PROPERTIES_EXT => {
                    reset::<VkPhysicalDeviceDescriptorBufferDensityMapPropertiesEXT>(n).combinedImageSamplerDensityMapDescriptorSize = crate::descbuf::DESCRIPTOR_SIZE as usize;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES => {
                    reset::<VkPhysicalDevicePushDescriptorProperties>(n).maxPushDescriptors = MAX_PUSH_DESCRIPTORS;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceMaintenance5Properties>(n);
                    v.polygonModePointSize = POLYGON_MODE_POINT_SIZE;
                    // A depth or stencil view's swizzle of ONE is applied when the texel is read (as for every format).
                    v.depthStencilSwizzleOneSupport = 1;
                    // Wide lines are drawn as rectangles; a pixel wide ones are what the underlying rasterizer makes.
                    v.nonStrictSinglePixelWideLinesUseParallelogram = 1;
                    v.nonStrictWideLinesUseParallelogram = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_DECOMPRESSION_PROPERTIES_EXT => {
                    let v = reset::<VkPhysicalDeviceMemoryDecompressionPropertiesEXT>(n);
                    v.decompressionMethods = VK_MEMORY_DECOMPRESSION_METHOD_GDEFLATE_1_0_BIT_EXT;
                    v.maxDecompressionIndirectCount = crate::decompress::MAX_INDIRECT_COUNT;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_PROPERTIES_KHR => {
                    reset::<VkPhysicalDeviceCopyMemoryIndirectPropertiesKHR>(n).supportedQueues = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES => {
                    let v = reset::<VkPhysicalDeviceMaintenance6Properties>(n);
                    v.blockTexelViewCompatibleMultipleLayers = 1;
                    // (The three planes of a multi-planar format: what `combinedImageSamplerDescriptorCount` says of those.)
                    v.maxCombinedImageSamplerDescriptorCount = 3;
                    // (The rates are clamped to the supported ones: see `crate::fsr`.)
                    v.fragmentShadingRateClampCombinerInputs = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES => {
                    // The application's arrays survive the reset.
                    let (src, src_count, dst, dst_count) = {
                        let v = &*(n as *const VkPhysicalDeviceHostImageCopyProperties);
                        (v.pCopySrcLayouts, v.copySrcLayoutCount, v.pCopyDstLayouts, v.copyDstLayoutCount)
                    };
                    let v = reset::<VkPhysicalDeviceHostImageCopyProperties>(n);
                    (v.pCopySrcLayouts, v.copySrcLayoutCount, v.pCopyDstLayouts, v.copyDstLayoutCount) = (src, src_count, dst, dst_count);
                    layouts(&mut v.copySrcLayoutCount, v.pCopySrcLayouts);
                    layouts(&mut v.copyDstLayoutCount, v.pCopyDstLayouts);
                    v.optimalTilingLayoutUUID = *b"TwilightVulkanLy";
                    v.identicalMemoryTypeRequirements = 1;
                }
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES => {
                    let (src, src_count, dst, dst_count) = {
                        let v = &*(n as *const VkPhysicalDeviceVulkan14Properties);
                        (v.pCopySrcLayouts, v.copySrcLayoutCount, v.pCopyDstLayouts, v.copyDstLayoutCount)
                    };
                    let v = reset::<VkPhysicalDeviceVulkan14Properties>(n);
                    (v.pCopySrcLayouts, v.copySrcLayoutCount, v.pCopyDstLayouts, v.copyDstLayoutCount) = (src, src_count, dst, dst_count);
                    v.lineSubPixelPrecisionBits = 4;
                    v.maxVertexAttribDivisor = MAX_VERTEX_ATTRIB_DIVISOR;
                    v.supportsNonZeroFirstInstance = 1;
                    v.maxPushDescriptors = MAX_PUSH_DESCRIPTORS;
                    // A depth / stencil attachment is read through a copy of it, as a color one is (`Exec::plan_image_feedback`).
                    v.dynamicRenderingLocalReadDepthStencilAttachments = 1;
                    // A multisampled one is read per sample, through the layer of the sample being drawn (`Exec::snapshot_ms_inputs`).
                    v.dynamicRenderingLocalReadMultisampledAttachments = 1;
                    // (As `VkPhysicalDevicePipelineRobustnessProperties` says.)
                    v.defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                    v.defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                    v.defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                    v.defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS;
                    v.polygonModePointSize = POLYGON_MODE_POINT_SIZE;
                    v.depthStencilSwizzleOneSupport = 1;
                    v.nonStrictSinglePixelWideLinesUseParallelogram = 1;
                    v.nonStrictWideLinesUseParallelogram = 1;
                    v.blockTexelViewCompatibleMultipleLayers = 1;
                    v.maxCombinedImageSamplerDescriptorCount = 3;
                    v.fragmentShadingRateClampCombinerInputs = 1;
                    layouts(&mut v.copySrcLayoutCount, v.pCopySrcLayouts);
                    layouts(&mut v.copyDstLayoutCount, v.pCopyDstLayouts);
                    v.optimalTilingLayoutUUID = *b"TwilightVulkanLy";
                    v.identicalMemoryTypeRequirements = 1;
                }
                _ => {
                    if !super::maintenance_ext::fill_properties(pd, n) {
                        super::misc_ext::fill_extension_properties(n)
                    }
                }
            }
            n = (*n).pNext;
        }
    }
}
