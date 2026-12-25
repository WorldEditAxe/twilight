//! `VkInstance` and `VkPhysicalDevice`: what the emulated device reports, derived from the WebGPU adapter's
//! limits and features.

use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use gpu::{Feature, Features, SharedAdapter};
use vk_types::*;

use crate::formats;
use crate::handle::Dispatchable;
use crate::memory::MEMORY_TYPES;
use crate::util::fixed_cstr;

/// Inline uniform blocks a stage can have, the minimum the specification allows: the blocks past a stage's uniform buffer budget
/// are bound as storage buffers, which are taken from the stage's storage buffer limit (see `uniform_storage_cutoff`).
pub(crate) const INLINE_BLOCKS: u32 = 4;

/// The uniform buffers a stage has at least, the minimum of Vulkan 1.4 (WebGPU's own limit is lower): the uniform blocks past
/// WebGPU's are bound as storage buffers, which the stage's storage buffer limit pays for (see `INLINE_BLOCKS`).
pub(crate) const UNIFORM_BUFFERS: u32 = 15;

/// The resources a stage has at least, and the storage buffers and storage images a descriptor set has at least: the minimums of
/// Vulkan 1.4. They cap sums (what a set holds, and what the six stages of a set can bind between them), so a limit above what
/// the per-stage limits add up to is never reached, and costs nothing.
const PER_STAGE_RESOURCES: u32 = 200;
const SET_STORAGE_BUFFERS: u32 = 96;
const SET_STORAGE_IMAGES: u32 = 144;

/// Storage buffers a stage that runs as a compute pass over a draw's vertices has beyond the application's: the buffer of the
/// records it writes, and the uniform block that makes room for the draw's parameters.
pub(crate) const CAPTURE_STORAGE: u32 = 2;

/// The largest `minStorageBufferOffsetAlignment` the device reports, whatever the adapter's (WebGPU's default is 256): a storage
/// descriptor at an offset the adapter cannot bind at is read and written through the arena (see `Exec::with_alias_safety`).
pub(crate) const STORAGE_OFFSET_ALIGNMENT: u64 = 16;
/// The sampled textures of a stage the descriptors leave to the emulation (see `maxPerStageDescriptorSampledImages`).
pub(crate) const RESERVED_SAMPLED: u32 = 1;

/// The color attachments a subpass has at most. A WebGPU pass has a few color targets (eight, at least); a subpass with
/// more attachments is drawn in groups of them (see `pipeline::target_width`).
pub(crate) const COLOR_ATTACHMENTS: u32 = 16;

/// The Vulkan version the emulator reports.
pub const API_VERSION: u32 = VK_API_VERSION_1_4;
pub const DRIVER_VERSION: u32 = VK_MAKE_VERSION(1, 0, 0);
/// Twilight's version as `GL_RENDERER` shows it (the same string names the device: `deviceName` is the renderer string of the GL driver).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const VENDOR_ID: u32 = 0x1D1E;
pub const DEVICE_ID: u32 = 0x0001;
/// What `VkPhysicalDeviceProperties::pipelineCacheUUID` says (and the header of a pipeline cache's data repeats).
/// The sample counts of multisampled images and attachments (the standard sample positions are those of
/// `vk_shader::sample_position`): every format has them all, whatever WebGPU multisamples (see `Image::sample_layer`).
pub const SAMPLE_COUNTS: VkSampleCountFlags =
    VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT | VK_SAMPLE_COUNT_16_BIT | VK_SAMPLE_COUNT_32_BIT | VK_SAMPLE_COUNT_64_BIT;
/// The grid of pixels `VK_EXT_sample_locations` programs the locations of (one pixel), and the largest coordinate of a location.
pub const SAMPLE_LOCATION_GRID: VkExtent2D = VkExtent2D { width: 1, height: 1 };
pub const SAMPLE_LOCATION_RANGE_MAX: f32 = 15.0 / 16.0;
pub const PIPELINE_CACHE_UUID: [u8; 16] = *b"TwilightVulkan01";

/// Instance extensions the emulator implements.
pub const INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_surface", 25),
    ("VK_KHR_xcb_surface", 6),
    ("VK_KHR_xlib_surface", 6),
    ("VK_KHR_wayland_surface", 6),
    ("VK_EXT_headless_surface", 1),
    ("VK_KHR_get_physical_device_properties2", 2),
    ("VK_EXT_debug_utils", 2),
    ("VK_EXT_debug_report", 10),
    // The structures of these are accepted and ignored: no layer is there to read them.
    ("VK_EXT_layer_settings", 2),
    ("VK_EXT_validation_features", 6),
    ("VK_EXT_validation_flags", 3),
    ("VK_KHR_portability_enumeration", 1),
    ("VK_KHR_get_surface_capabilities2", 1),
    ("VK_KHR_surface_protected_capabilities", 1),
    ("VK_EXT_swapchain_colorspace", 5),
    // The window is any size and the surface can be asked about without one (`VK_GOOGLE_surfaceless_query`).
    ("VK_KHR_surface_maintenance1", 1),
    ("VK_EXT_surface_maintenance1", 1),
    ("VK_GOOGLE_surfaceless_query", 2),
    // The Vulkan 1.1 capability queries (no external handle type is supported; one device per group).
    ("VK_KHR_device_group_creation", 1),
    ("VK_KHR_external_memory_capabilities", 1),
    ("VK_KHR_external_semaphore_capabilities", 1),
    ("VK_KHR_external_fence_capabilities", 1),
];

/// Device extensions the emulator implements.
pub const DEVICE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_swapchain", 70),
    // The presentation (`wsi`): a headless swapchain whose frames go to the registered presenter.
    ("VK_KHR_swapchain_mutable_format", 1),
    ("VK_KHR_swapchain_maintenance1", 1),
    ("VK_EXT_swapchain_maintenance1", 1),
    ("VK_KHR_incremental_present", 2),
    ("VK_KHR_shared_presentable_image", 1),
    ("VK_KHR_present_mode_fifo_latest_ready", 1),
    ("VK_EXT_present_mode_fifo_latest_ready", 1),
    ("VK_KHR_present_id", 1),
    ("VK_KHR_present_id2", 1),
    ("VK_KHR_present_wait", 1),
    ("VK_KHR_present_wait2", 1),
    ("VK_EXT_present_timing", 3),
    ("VK_GOOGLE_display_timing", 1),
    ("VK_EXT_hdr_metadata", 3),
    ("VK_KHR_extended_flags", 1),
    ("VK_KHR_maintenance1", 2),
    ("VK_KHR_sampler_ycbcr_conversion", 14),
    ("VK_EXT_ycbcr_2plane_444_formats", 1),
    ("VK_EXT_ycbcr_image_arrays", 1),
    ("VK_EXT_rgba10x6_formats", 1),
    ("VK_KHR_maintenance2", 1),
    ("VK_KHR_maintenance3", 1),
    ("VK_EXT_descriptor_indexing", 2),
    ("VK_KHR_get_memory_requirements2", 1),
    ("VK_KHR_dedicated_allocation", 3),
    ("VK_KHR_bind_memory2", 1),
    ("VK_KHR_create_renderpass2", 1),
    ("VK_KHR_multiview", 1),
    ("VK_KHR_timeline_semaphore", 2),
    ("VK_KHR_storage_buffer_storage_class", 1),
    ("VK_KHR_variable_pointers", 1),
    ("VK_KHR_shader_untyped_pointers", 1),
    ("VK_KHR_shader_constant_data", 1),
    ("VK_KHR_shader_abort", 1),
    ("VK_KHR_shader_atomic_int64", 1),
    ("VK_EXT_shader_image_atomic_int64", 1),
    ("VK_EXT_descriptor_buffer", 1),
    ("VK_EXT_descriptor_heap", 1),
    ("VK_EXT_shader_tile_image", 1),
    ("VK_EXT_device_generated_commands", 1),
    ("VK_NV_device_generated_commands", 3),
    ("VK_NV_device_generated_commands_compute", 2),
    ("VK_EXT_rasterization_order_attachment_access", 1),
    ("VK_EXT_fragment_shader_interlock", 1),
    ("VK_ARM_rasterization_order_attachment_access", 1),
    ("VK_EXT_shader_64bit_indexing", 1),
    ("VK_KHR_buffer_device_address", 1),
    ("VK_KHR_device_address_commands", 1),
    ("VK_KHR_copy_memory_indirect", 1),
    ("VK_EXT_depth_bias_control", 1),
    ("VK_KHR_workgroup_memory_explicit_layout", 1),
    ("VK_EXT_buffer_device_address", 2),
    ("VK_KHR_descriptor_update_template", 1),
    ("VK_KHR_depth_stencil_resolve", 1),
    ("VK_KHR_separate_depth_stencil_layouts", 1),
    ("VK_KHR_relaxed_block_layout", 1),
    ("VK_KHR_spirv_1_4", 1),
    ("VK_KHR_shader_float_controls", 4),
    ("VK_KHR_16bit_storage", 1),
    ("VK_KHR_8bit_storage", 1),
    ("VK_KHR_shader_float16_int8", 1),
    ("VK_KHR_shader_bfloat16", 1),
    ("VK_EXT_shader_float8", 1),
    ("VK_EXT_shader_ocp_microscaling_types", 1),
    ("VK_KHR_vulkan_memory_model", 3),
    ("VK_KHR_shader_subgroup_extended_types", 1),
    ("VK_EXT_mutable_descriptor_type", 1),
    ("VK_VALVE_mutable_descriptor_type", 1),
    ("VK_EXT_shader_atomic_float", 1),
    ("VK_EXT_shader_atomic_float2", 1),
    ("VK_EXT_shader_long_vector", 1),
    ("VK_EXT_separate_stencil_usage", 1),
    ("VK_KHR_device_group", 4),
    ("VK_KHR_external_memory", 1),
    ("VK_KHR_external_semaphore", 1),
    ("VK_KHR_external_fence", 1),
    ("VK_KHR_shader_draw_parameters", 1),
    ("VK_KHR_driver_properties", 1),
    ("VK_KHR_imageless_framebuffer", 1),
    ("VK_KHR_image_format_list", 1),
    ("VK_KHR_sampler_mirror_clamp_to_edge", 3),
    ("VK_EXT_host_query_reset", 1),
    ("VK_EXT_scalar_block_layout", 1),
    // Vulkan 1.3 and 1.4
    ("VK_KHR_dynamic_rendering", 1),
    ("VK_KHR_dynamic_rendering_local_read", 1),
    ("VK_KHR_synchronization2", 1),
    ("VK_KHR_copy_commands2", 1),
    ("VK_KHR_format_feature_flags2", 2),
    ("VK_KHR_maintenance4", 2),
    ("VK_KHR_maintenance5", 1),
    ("VK_KHR_maintenance6", 1),
    ("VK_KHR_maintenance7", 1),
    ("VK_KHR_maintenance8", 1),
    ("VK_KHR_maintenance9", 1),
    ("VK_KHR_maintenance10", 1),
    ("VK_KHR_maintenance11", 1),
    ("VK_KHR_maintenance12", 1),
    // A load or store op of NONE leaves the attachment alone: a load keeps it, and every attachment is stored anyway (`store_op`).
    ("VK_KHR_load_store_op_none", 1),
    ("VK_EXT_load_store_op_none", 1),
    ("VK_EXT_pipeline_robustness", 1),
    ("VK_EXT_subpass_merge_feedback", 2),
    ("VK_EXT_depth_clip_control", 1),
    ("VK_EXT_depth_clamp_control", 1),
    ("VK_EXT_image_2d_view_of_3d", 1),
    ("VK_EXT_image_sliced_view_of_3d", 1),
    ("VK_EXT_discard_rectangles", 2),
    ("VK_KHR_fragment_shading_rate", 2),
    // (Task and mesh shaders are compute passes ahead of the draw: see `mesh`.)
    ("VK_EXT_mesh_shader", 1),
    ("VK_NV_mesh_shader", 1),
    ("VK_EXT_custom_resolve", 1),
    // (Revision 3 is the equation of the size of a region a texel of the map covers that `fsr::density_region` takes.)
    ("VK_EXT_fragment_density_map", 3),
    ("VK_EXT_fragment_density_map2", 1),
    ("VK_EXT_fragment_density_map_offset", 1),
    ("VK_VALVE_fragment_density_map_layered", 1),
    ("VK_KHR_shader_clock", 1),
    ("VK_EXT_astc_decode_mode", 1),
    ("VK_KHR_shader_maximal_reconvergence", 1),
    ("VK_EXT_shader_replicated_composites", 1),
    ("VK_KHR_shader_fma", 1),
    ("VK_KHR_shader_quad_control", 1),
    ("VK_EXT_shader_split_barrier", 1),
    ("VK_EXT_shader_module_identifier", 1),
    ("VK_EXT_device_address_binding_report", 1),
    ("VK_EXT_image_tiling_control", 1),
    ("VK_KHR_shader_relaxed_extended_instruction", 1),
    ("VK_KHR_shader_subgroup_uniform_control_flow", 1),
    ("VK_EXT_image_compression_control", 1),
    ("VK_EXT_image_compression_control_swapchain", 1),
    ("VK_EXT_dynamic_rendering_unused_attachments", 1),
    ("VK_EXT_texel_buffer_alignment", 1),
    ("VK_EXT_4444_formats", 1),
    ("VK_KHR_uniform_buffer_standard_layout", 1),
    ("VK_EXT_vertex_attribute_robustness", 1),
    ("VK_EXT_legacy_dithering", 2),
    ("VK_KHR_depth_clamp_zero_one", 1),
    ("VK_EXT_depth_clamp_zero_one", 1),
    ("VK_EXT_depth_range_unrestricted", 1),
    ("VK_EXT_external_memory_host", 1),
    ("VK_EXT_map_memory_placed", 1),
    ("VK_EXT_memory_decompression", 1),
    ("VK_KHR_performance_query", 1),
    // (Queue family ownership is not tracked: a transfer to or from a foreign queue changes nothing.)
    ("VK_EXT_queue_family_foreign", 1),
    ("VK_EXT_external_memory_acquire_unmodified", 1),
    ("VK_EXT_nested_command_buffer", 1),
    ("VK_KHR_line_rasterization", 1),
    ("VK_EXT_line_rasterization", 1),
    ("VK_EXT_sample_locations", 1),
    ("VK_EXT_blend_operation_advanced", 2),
    ("VK_EXT_shader_viewport_index_layer", 1),
    ("VK_EXT_shader_stencil_export", 1),
    ("VK_KHR_map_memory2", 1),
    ("VK_KHR_push_descriptor", 2),
    ("VK_EXT_extended_dynamic_state", 1),
    ("VK_EXT_extended_dynamic_state2", 1),
    ("VK_EXT_extended_dynamic_state3", 2),
    ("VK_EXT_vertex_input_dynamic_state", 2),
    ("VK_EXT_legacy_vertex_attributes", 1),
    ("VK_EXT_color_write_enable", 1),
    ("VK_EXT_depth_clip_enable", 1),
    ("VK_EXT_sampler_filter_minmax", 2),
    ("VK_EXT_image_view_min_lod", 1),
    ("VK_EXT_multisampled_render_to_single_sampled", 1),
    ("VK_EXT_multisampled_render_to_swapchain", 1),
    ("VK_EXT_non_seamless_cube_map", 1),
    ("VK_EXT_filter_cubic", 3),
    ("VK_IMG_filter_cubic", 1),
    ("VK_EXT_private_data", 1),
    ("VK_EXT_host_image_copy", 1),
    ("VK_EXT_tooling_info", 1),
    ("VK_EXT_pipeline_creation_cache_control", 3),
    ("VK_EXT_image_robustness", 1),
    ("VK_EXT_robustness2", 1),
    ("VK_KHR_robustness2", 1),
    ("VK_KHR_zero_initialize_workgroup_memory", 1),
    ("VK_EXT_shader_demote_to_helper_invocation", 1),
    ("VK_KHR_shader_terminate_invocation", 1),
    ("VK_EXT_subgroup_size_control", 2),
    ("VK_KHR_shader_integer_dot_product", 1),
    ("VK_KHR_cooperative_matrix", 2),
    ("VK_KHR_fragment_shader_barycentric", 1),
    ("VK_KHR_compute_shader_derivatives", 1),
    ("VK_EXT_shader_uniform_buffer_unsized_array", 1),
    ("VK_EXT_cooperative_matrix_maintenance1", 1),
    ("VK_EXT_pipeline_creation_feedback", 1),
    ("VK_KHR_shader_non_semantic_info", 1),
    ("VK_EXT_inline_uniform_block", 1),
    ("VK_EXT_custom_border_color", 12),
    ("VK_EXT_border_color_swizzle", 1),
    ("VK_EXT_shader_object", 1),
    ("VK_EXT_multi_draw", 1),
    ("VK_KHR_draw_indirect_count", 1),
    ("VK_KHR_pipeline_library", 1),
    ("VK_EXT_graphics_pipeline_library", 1),
    ("VK_EXT_vertex_attribute_divisor", 3),
    ("VK_KHR_vertex_attribute_divisor", 1),
    ("VK_EXT_provoking_vertex", 1),
    ("VK_EXT_conservative_rasterization", 1),
    ("VK_EXT_post_depth_coverage", 1),
    ("VK_EXT_primitive_topology_list_restart", 1),
    ("VK_EXT_index_type_uint8", 1),
    ("VK_KHR_index_type_uint8", 1),
    ("VK_EXT_pipeline_protected_access", 1),
    ("VK_EXT_primitive_restart_index", 1),
    ("VK_EXT_conditional_rendering", 2),
    ("VK_EXT_transform_feedback", 1),
    ("VK_EXT_primitives_generated_query", 1),
    ("VK_EXT_attachment_feedback_loop_layout", 2),
    ("VK_EXT_attachment_feedback_loop_dynamic_state", 1),
    ("VK_KHR_unified_image_layouts", 1),
    ("VK_KHR_global_priority", 1),
    ("VK_EXT_global_priority", 2),
    ("VK_EXT_global_priority_query", 1),
    ("VK_KHR_shader_subgroup_rotate", 2),
    ("VK_EXT_shader_subgroup_partitioned", 1),
    // SPV_KHR_shader_ballot and SPV_KHR_subgroup_vote: the translator maps their operations to the subgroup ones.
    ("VK_EXT_shader_subgroup_ballot", 1),
    ("VK_EXT_shader_subgroup_vote", 1),
    ("VK_NV_shader_subgroup_partitioned", 1),
    ("VK_KHR_shader_expect_assume", 1),
    ("VK_KHR_shader_float_controls2", 1),
    ("VK_EXT_texture_compression_astc_hdr", 1),
    ("VK_EXT_texture_compression_astc_3d", 1),
    // Debugging, introspection and memory extensions
    ("VK_EXT_debug_marker", 4),
    ("VK_KHR_calibrated_timestamps", 1),
    ("VK_EXT_calibrated_timestamps", 2),
    ("VK_EXT_validation_cache", 1),
    ("VK_EXT_pipeline_properties", 1),
    ("VK_KHR_pipeline_executable_properties", 1),
    ("VK_KHR_pipeline_binary", 1),
    ("VK_KHR_deferred_host_operations", 4),
    ("VK_EXT_device_fault", 2),
    ("VK_KHR_device_fault", 1),
    ("VK_EXT_memory_budget", 1),
    ("VK_EXT_memory_priority", 1),
    ("VK_EXT_pageable_device_local_memory", 1),
    ("VK_EXT_pci_bus_info", 2),
    ("VK_EXT_zero_initialize_device_memory", 1),
    ("VK_KHR_internally_synchronized_queues", 1),
    ("VK_EXT_frame_boundary", 1),
    ("VK_EXT_device_memory_report", 2),
    // Vendor extensions whose behavior the emulator has already (an alias of a core or KHR/EXT feature, a hint it may ignore, or
    // SPIR-V the translator reads) or which are small: see the README.
    ("VK_GOOGLE_decorate_string", 1),
    ("VK_GOOGLE_hlsl_functionality1", 1),
    ("VK_GOOGLE_user_type", 1),
    ("VK_AMD_shader_trinary_minmax", 1),
    ("VK_AMD_gcn_shader", 1),
    ("VK_AMD_shader_ballot", 1),
    ("VK_AMD_shader_fragment_mask", 1),
    ("VK_AMD_shader_early_and_late_fragment_tests", 1),
    ("VK_AMD_texture_gather_bias_lod", 1),
    ("VK_AMD_shader_explicit_vertex_parameter", 1),
    ("VK_AMD_gpu_shader_half_float", 2),
    ("VK_AMD_gpu_shader_int16", 2),
    ("VK_AMD_negative_viewport_height", 1),
    // (Relaxed rasterization order is permitted, not required.)
    ("VK_AMD_rasterization_order", 1),
    ("VK_AMD_memory_overallocation_behavior", 1),
    ("VK_AMD_pipeline_compiler_control", 1),
    ("VK_AMD_draw_indirect_count", 2),
    ("VK_AMD_shader_core_properties", 2),
    ("VK_AMD_shader_core_properties2", 1),
    ("VK_ARM_shader_core_properties", 1),
    ("VK_MESA_image_alignment_control", 1),
    ("VK_NV_linear_color_attachment", 1),
    ("VK_NV_low_latency2", 2),
    ("VK_NV_shader_atomic_float16_vector", 1),
    ("VK_NV_raw_access_chains", 1),
    ("VK_ARM_tensors", 2),
    // Data graphs: TOSA operators on tensors, run by the host interpreter (`datagraph`, `tosa`).
    ("VK_ARM_data_graph", 1),
    ("VK_ARM_data_graph_instruction_set_tosa", 1),
    ("VK_NV_dedicated_allocation", 1),
    ("VK_NV_dedicated_allocation_image_aliasing", 1),
    ("VK_QCOM_render_pass_store_ops", 2),
    // Weight image sampling, box filter sampling and block matching: loops over the texels in the translated shader
    // (`image_processing`); the window and gather block matching of the second extension.
    ("VK_QCOM_image_processing", 1),
    ("VK_QCOM_image_processing2", 1),
    ("VK_NV_compute_shader_derivatives", 1),
    ("VK_NV_fragment_shader_barycentric", 1),
    ("VK_NV_representative_fragment_test", 2),
    ("VK_IMG_relaxed_line_rasterization", 1),
    ("VK_NV_shader_sm_builtins", 1),
    // Vendor commands over the same work: a marker is an in-order buffer write, the NV spellings are those of the KHR/EXT copy and
    // decompression, the enumerants are fragment sizes.
    ("VK_AMD_buffer_marker", 1),
    ("VK_AMD_anti_lag", 1),
    ("VK_AMD_device_coherent_memory", 1),
    ("VK_NV_descriptor_pool_overallocation", 1),
    ("VK_NV_device_diagnostic_checkpoints", 2),
    ("VK_NV_fragment_shading_rate_enums", 1),
    ("VK_NV_copy_memory_indirect", 1),
    ("VK_NV_memory_decompression", 1),
    // The swizzle and the W scaling of a viewport are applied to the clip position by the last pre-rasterization stage.
    ("VK_NV_viewport_swizzle", 1),
    ("VK_NV_fragment_coverage_to_color", 1),
    ("VK_NV_cooperative_matrix", 1),
    ("VK_NV_cooperative_vector", 4),
    ("VK_NV_push_constant_bank", 1),
    ("VK_NV_clip_space_w_scaling", 1),
    // The exclusive scissor of a viewport is tested in the fragment shader with the discard rectangles.
    ("VK_NV_scissor_exclusive", 2),
    // A secondary command buffer runs inline in the state of its primary: the viewport, scissor and every other state a primary
    // leaves are the ones it inherits. The diagnostics configuration (shader debug info, crash dumps) is accepted and does nothing.
    ("VK_NV_inherited_viewport_scissor", 1),
    ("VK_NV_command_buffer_inheritance", 1),
    ("VK_NV_device_diagnostics_config", 2),
    // (The structures are those of `VK_EXT_fragment_density_map_offset`.)
    ("VK_QCOM_fragment_density_map_offset", 3),
    // A view without a viewport index in the shader uses the viewport and the scissor of its number; the areas of the views are
    // those of `VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM`.
    ("VK_QCOM_multiview_per_view_viewports", 1),
    ("VK_QCOM_multiview_per_view_render_areas", 1),
];

/// How many physical devices the device group has: `VK_TWILIGHT_DEVICE_GROUP_SIZE` (2 to 4), else one. The machine has one GPU, so
/// the devices of a group are the same adapter listed more than once: they share their memory (a heap is not
/// `VK_MEMORY_HEAP_MULTI_INSTANCE_BIT`, as an integrated GPU's), and a command runs once however many devices its mask names.
pub fn device_group_size() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| parse_group_size(std::env::var("VK_TWILIGHT_DEVICE_GROUP_SIZE").ok().as_deref()))
}

fn parse_group_size(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).map_or(1, |n| n.clamp(1, 4))
}

pub struct Instance {
    pub app_name: String,
    pub api_version: u32,
    pub extensions: Vec<String>,
    adapter: OnceLock<Option<SharedAdapter>>,
    physical: OnceLock<Vec<usize>>,
    /// How many physical devices there are, all the one adapter, in the one group when more than one.
    group_size: usize,
    pub messengers: Mutex<Vec<u64>>,
    /// The `VK_EXT_debug_report` callbacks.
    pub debug: crate::debug_ext::Reports,
    /// The `VK_EXT_debug_utils` messengers.
    pub utils: crate::debug_ext::UtilsMessengers,
}

impl Instance {
    /// `adapter` is the adapter to use, or `None` to ask the platform's provider when the physical devices are first
    /// listed: the Vulkan loader holds its lock while `vkCreateInstance` runs, and a provider that opens another
    /// Vulkan instance (Dawn's Vulkan backend) would wait on that lock forever if it ran there.
    pub fn new(app_name: String, api_version: u32, extensions: Vec<String>, adapter: Option<SharedAdapter>) -> Instance {
        let cell = OnceLock::new();
        if adapter.is_some() {
            let _ = cell.set(adapter);
        }
        Instance { app_name, api_version, extensions, adapter: cell, physical: OnceLock::new(), group_size: device_group_size(), messengers: Mutex::new(Vec::new()), debug: Default::default(), utils: Default::default() }
    }

    /// The physical device handles (one when an adapter is available, else none; `device_group_size` of them forming one group
    /// when the environment asks for it).
    pub fn physical_devices(self: &Arc<Self>) -> Vec<VkPhysicalDevice> {
        let list = self.physical.get_or_init(|| match self.adapter.get_or_init(crate::adapter::acquire) {
            Some(a) => (0..self.group_size)
                .map(|_| {
                    let pd = PhysicalDevice::new(self.clone(), a.clone());
                    Dispatchable::<Arc<PhysicalDevice>>::alloc(Arc::new(pd)) as usize
                })
                .collect(),
            None => Vec::new(),
        });
        list.iter().map(|&p| VkPhysicalDevice(p as *mut c_void)).collect()
    }

    /// The physical devices are one device group when there are several.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    #[cfg(test)]
    pub fn with_group_size(mut self, n: usize) -> Instance {
        self.group_size = n;
        self
    }

    pub fn free_physical_devices(&self) {
        if let Some(list) = self.physical.get() {
            for &p in list {
                // SAFETY: handles allocated by `physical_devices`, freed once with the instance.
                unsafe { Dispatchable::<Arc<PhysicalDevice>>::free(p as *mut c_void) };
            }
        }
    }
}

/// What the emulated device supports, from the adapter.
pub struct PhysicalDevice {
    pub instance: Arc<Instance>,
    /// The adapter the physical device was listed from: what it reports comes from it.
    pub adapter: SharedAdapter,
    pub features: Features,
    pub limits: VkPhysicalDeviceLimits,
    /// The WebGPU device that new logical devices run on once `adapter`'s was lost (see [`PhysicalDevice::device_adapter`]).
    replacement: Mutex<Option<SharedAdapter>>,
}

/// The sizes of points and the widths of lines a draw can have (a pulled vertex stage draws them as quads).
pub const POINT_SIZE_RANGE: [f32; 2] = [1.0, 2048.0];
pub const LINE_WIDTH_RANGE: [f32; 2] = [1.0, 128.0];
/// `VK_EXT_conservative_rasterization`: a pixel is covered by the exact overlap of its box with the primitive (the device adds
/// no size of its own), and the fragment stage's test takes any size on top up to a pixel (`maxExtraPrimitiveOverestimationSize`:
/// the CTS expects `FullyCoveredEXT` to be false within `ceil(extra)` of an edge, which a primitive whose edges are against the
/// attachment's can only satisfy for an extra size of at most one pixel).
pub const PRIMITIVE_OVERESTIMATION_SIZE: f32 = 0.0;
pub const MAX_EXTRA_OVERESTIMATION: f32 = 1.0;

fn bool32(b: bool) -> VkBool32 {
    b as VkBool32
}

impl PhysicalDevice {
    pub fn new(instance: Arc<Instance>, adapter: SharedAdapter) -> PhysicalDevice {
        let features = adapter.features();
        let limits = compute_limits(&adapter, features);
        vk_shader::set_storage_tiers(features.has(Feature::TextureFormatsTier1), features.has(Feature::TextureFormatsTier2));
        if !cfg!(test) {
            vk_shader::set_subgroups(features.has(Feature::Subgroups));
        }
        // (Without the tier 1 textures the 16-bit normalized formats are held in float textures, see `formats::format_info`;
        // `VK_TWILIGHT_NORM16_IN_FLOATS=1` does it on an adapter that has them too, to test that path. The unit tests, which run
        // side by side and build devices of adapters with any features, leave the formats as the adapter-independent table has
        // them, and check the held ones through `formats::format_info_with`.)
        if !cfg!(test) {
            formats::set_norm16_in_floats(!features.has(Feature::TextureFormatsTier1) || std::env::var_os("VK_TWILIGHT_NORM16_IN_FLOATS").is_some_and(|v| v != "0"));
            // (And `B10G11R11_UFLOAT_PACK32` in half floats without `rg11b10ufloat-renderable`, see `formats::set_ufloat_in_halves`.)
            formats::set_ufloat_in_halves(!features.has(Feature::Rg11b10UfloatRenderable) || std::env::var_os("VK_TWILIGHT_UFLOAT_IN_HALVES").is_some_and(|v| v != "0"));
        }
        PhysicalDevice { instance, adapter, features, limits, replacement: Mutex::new(None) }
    }

    /// The adapter a new logical device runs on. The logical devices share the one WebGPU device, and a loss of it (a shader
    /// that hangs the GPU, which the host's watchdog ends) loses every logical device on it; but the physical device is not
    /// lost, and a logical device created after the loss must not be (the specification's "Lost Device"): it gets a new
    /// WebGPU device from the platform's provider, which the logical devices created after it share in turn. When no new one
    /// can be had, the lost one (and the creation fails with `VK_ERROR_DEVICE_LOST`).
    pub fn device_adapter(&self) -> SharedAdapter {
        let current = crate::util::lock(&self.replacement).clone().unwrap_or_else(|| self.adapter.clone());
        if current.device_lost().is_none() {
            return current;
        }
        // (The lock is not held while the provider runs: creating an adapter may take a while, see `adapter::acquire`.)
        match crate::adapter::acquire() {
            Some(fresh) if fresh.device_lost().is_none() => {
                let mut r = crate::util::lock(&self.replacement);
                // (Another thread may have replaced it meanwhile: the devices keep sharing one.)
                match &*r {
                    Some(other) if other.device_lost().is_none() => other.clone(),
                    _ => {
                        *r = Some(fresh.clone());
                        fresh
                    }
                }
            }
            _ => current,
        }
    }

    pub fn has(&self, f: Feature) -> bool {
        self.features.has(f)
    }

    pub fn properties(&self) -> VkPhysicalDeviceProperties {
        let mut p: VkPhysicalDeviceProperties = unsafe { core::mem::zeroed() };
        p.apiVersion = API_VERSION;
        p.driverVersion = DRIVER_VERSION;
        p.vendorID = VENDOR_ID;
        p.deviceID = DEVICE_ID;
        p.deviceType = VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
        p.deviceName = fixed_cstr(&self.adapter.info().renderer(VERSION));
        p.pipelineCacheUUID = PIPELINE_CACHE_UUID;
        p.limits = self.limits;
        // Standard block shapes, mip levels of any size (the partial blocks at the edges are whole blocks), and non-resident
        // blocks that read zero and discard what is written to them (see `sparse`).
        p.sparseProperties = VkPhysicalDeviceSparseProperties {
            residencyStandard2DBlockShape: 1,
            residencyStandard2DMultisampleBlockShape: 1,
            residencyStandard3DBlockShape: 1,
            residencyAlignedMipSize: 0,
            residencyNonResidentStrict: 1,
        };
        p
    }

    pub fn features(&self) -> VkPhysicalDeviceFeatures {
        let mut f: VkPhysicalDeviceFeatures = unsafe { core::mem::zeroed() };
        f.robustBufferAccess = 1;
        f.fullDrawIndexUint32 = 1;
        f.imageCubeArray = 1;
        f.independentBlend = 1;
        // (An adapter without it: the fragment module blends, see `vk_shader::BindingMap::dual_in_shader`.)
        f.dualSrcBlend = 1;
        f.multiDrawIndirect = 1;
        // (Without `indirect-first-instance` the draw parameters are read on the host: see `Exec::indirect_on_host`.)
        f.drawIndirectFirstInstance = 1;
        // (Without `depth-clip-control` the fragment stage clamps: see `vk_shader::DEPTH_SOFT`.)
        f.depthClamp = 1;
        f.depthBiasClamp = 1;
        // The depth bounds test and logical operations read a copy of the attachment taken before the draw (see `vk_shader::dst`).
        f.depthBounds = 1;
        f.logicOp = 1;
        // Gathers with offsets that WGSL cannot take (computed ones, a different one for each texel) are done by the manual
        // gather of the translator, which reads the texels itself.
        f.shaderImageGatherExtended = 1;
        // Polygon mode LINE and POINT draw the edges and corners of triangles in a pulled vertex stage (see `pulled`).
        f.fillModeNonSolid = 1;
        f.samplerAnisotropy = 1;
        // Block-compressed images are decoded on the CPU into plain textures, whatever WebGPU's compressed textures are
        // (see `blocks`).
        f.textureCompressionETC2 = 1;
        f.textureCompressionASTC_LDR = 1;
        f.textureCompressionBC = 1;
        f.occlusionQueryPrecise = 1;
        f.pipelineStatisticsQuery = 1;
        f.inheritedQueries = 1;
        // A pipeline with sample shading runs its fragment shader for every sample (WebGPU's sample index builtin).
        f.sampleRateShading = 1;
        // A subpass without attachments rasterizes with the samples its pipeline says (see `Targets::new`), so the pipelines of two
        // such subpasses may differ in them.
        f.variableMultisampleRate = 1;
        // The `MinLod` image operand clamps the level of a lookup (the `texture...ClampARB` builtins of the translator).
        f.shaderResourceMinLod = 1;
        // (WebGPU has no alpha-to-one: the fragment shader replaces the alpha, see `vk_shader::FRAGMENT_ALPHA_TO_ONE`.)
        f.alphaToOne = 1;
        f.fragmentStoresAndAtomics = 1;
        // A vertex shader that stores runs as a compute pass ahead of the draw (see `Graphics::vs_capture`).
        f.vertexPipelineStoresAndAtomics = 1;
        // Tessellation runs as compute passes and an indirect draw (see `tessellation`).
        f.tessellationShader = 1;
        // Geometry shaders run as compute passes ahead of the draw (see `geometry`).
        f.geometryShader = 1;
        // Points and lines wider than a pixel are drawn as quads by the pulled vertex stage.
        f.largePoints = 1;
        f.wideLines = 1;
        // Viewports beyond the first are reached through a geometry shader's gl_ViewportIndex: a draw per viewport.
        f.multiViewport = 1;
        // Point sizes written by the tessellation stages are dropped like the vertex stage's: points are one pixel.
        f.shaderTessellationAndGeometryPointSize = 1;
        // (An adapter without them: the fragment stage tests them, see `vk_shader::BindingMap::clip_by_discard`.)
        f.shaderClipDistance = 1;
        // A stage that writes cull distances draws through the pulled vertex stage, which evaluates every vertex of a
        // primitive and drops the primitive when one distance is negative at all of them.
        f.shaderCullDistance = 1;
        // The 8 and 16-bit, packed and 16-bit normalized formats are WebGPU's tier 1 storage textures.
        // (A format WebGPU has no storage texture of works through a buffer copy of its texels: see `formats::native_storage`.)
        f.shaderStorageImageExtendedFormats = 1;
        // A storage image without a format is copied into a buffer around the draw or dispatch and decoded by the format of
        // the view bound to it (see `vk_shader::STORAGE_CODECS`), for the formats WebGPU can bind as storage textures.
        f.shaderStorageImageReadWithoutFormat = 1;
        f.shaderStorageImageWriteWithoutFormat = 1;
        // The samples of a multisampled image are the layers of its texture: a storage image of one is the array of them, and
        // the shader gets its size and sample count from the descriptor's record.
        f.shaderStorageImageMultisample = 1;
        // Descriptor arrays bind one WebGPU binding per element; a dynamic index selects among them in the shader.
        f.shaderUniformBufferArrayDynamicIndexing = 1;
        f.shaderSampledImageArrayDynamicIndexing = 1;
        f.shaderStorageBufferArrayDynamicIndexing = 1;
        f.shaderStorageImageArrayDynamicIndexing = 1;
        // 64-bit integers and binary64 doubles are emulated exactly on pairs of 32-bit words (gl-shader's int64 / fp64
        // libraries); their buffers keep the 64-bit memory image.
        f.shaderInt64 = 1;
        f.shaderFloat64 = 1;
        f.shaderInt16 = 1;
        // Sparse resources: the memory bound to a block or page decides which are resident (see `sparse`).
        f.sparseBinding = 1;
        f.sparseResidencyBuffer = 1;
        f.sparseResidencyImage2D = 1;
        f.sparseResidencyImage3D = 1;
        f.sparseResidency2Samples = 1;
        f.sparseResidency4Samples = 1;
        f.sparseResidency8Samples = 1;
        f.sparseResidency16Samples = 1;
        f.sparseResidencyAliased = 1;
        // Shaders ask whether a texel is resident: the views are bound with the pages of their levels that are (see
        // `ImageView::residency_words`).
        f.shaderResourceResidency = 1;
        if crate::conformance::drops_feature("sparseBinding") {
            f.sparseBinding = 0;
            f.sparseResidencyBuffer = 0;
            f.sparseResidencyImage2D = 0;
            f.sparseResidencyImage3D = 0;
            f.sparseResidency2Samples = 0;
            f.sparseResidency4Samples = 0;
            f.sparseResidency8Samples = 0;
            f.sparseResidency16Samples = 0;
            f.sparseResidencyAliased = 0;
            f.shaderResourceResidency = 0;
        }
        f
    }

    pub fn memory_properties(&self) -> VkPhysicalDeviceMemoryProperties {
        let mut m: VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
        m.memoryTypeCount = MEMORY_TYPES.len() as u32;
        for (i, flags) in MEMORY_TYPES.iter().enumerate() {
            m.memoryTypes[i] = VkMemoryType { propertyFlags: *flags, heapIndex: if *flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0 { 0 } else { 1 } };
        }
        m.memoryHeapCount = 2;
        m.memoryHeaps[0] = VkMemoryHeap { size: device_heap_bytes(&self.adapter), flags: VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
        m.memoryHeaps[1] = VkMemoryHeap { size: host_heap_bytes(&self.adapter), flags: 0 };
        m
    }

    /// The queue families: one of everything, then one for compute and transfer and one for transfers alone. They
    /// all run on the one WebGPU queue; a family is what the application sees and sorts its work by.
    pub fn queue_families(&self) -> [VkQueueFamilyProperties; 3] {
        let family = |flags, count| VkQueueFamilyProperties {
            queueFlags: flags,
            queueCount: count,
            // (Timestamps are the host clock when the command executes, see `query::timestamp_now`: no WebGPU feature needed.)
            timestampValidBits: 64,
            minImageTransferGranularity: VkExtent3D { width: 1, height: 1, depth: 1 },
        };
        // (The conformance level `fast` reports neither sparse binding nor data graphs: see `conformance`.)
        let sparse = if crate::conformance::drops_feature("sparseBinding") { 0 } else { VK_QUEUE_SPARSE_BINDING_BIT };
        let graph = if crate::conformance::drops_extension("VK_ARM_data_graph") { 0 } else { VK_QUEUE_DATA_GRAPH_BIT_ARM };
        [
            family(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sparse | VK_QUEUE_PROTECTED_BIT | graph, 4),
            family(VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | sparse | graph, 2),
            family(VK_QUEUE_TRANSFER_BIT | sparse, 2),
        ]
    }

    pub fn format_properties(&self, format: VkFormat) -> VkFormatProperties {
        let optimal = formats::format_info(format).map_or(0, |i| formats::optimal_features(&i, self.features));
        VkFormatProperties {
            linearTilingFeatures: formats::format_info(format).map_or(0, |i| formats::linear_features(&i, self.features)),
            optimalTilingFeatures: optimal,
            bufferFeatures: formats::buffer_features(format, self.features),
        }
    }

    /// The 64-bit format features (`VkFormatProperties3`): the 32-bit ones plus host image transfers and indirect copies
    /// into the image, which every format with transfer support takes part in.
    pub fn format_properties3(&self, format: VkFormat, p: &VkFormatProperties) -> (VkFormatFeatureFlags2, VkFormatFeatureFlags2, VkFormatFeatureFlags2) {
        let mut optimal = p.optimalTilingFeatures as VkFormatFeatureFlags2;
        if p.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT != 0 && formats::format_info(format).is_some() {
            optimal |= VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT | VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR;
        }
        // A linear image lives in the memory the host maps: the host copies it takes are the copies of an optimal one.
        let mut linear = p.linearTilingFeatures as VkFormatFeatureFlags2;
        if p.linearTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT != 0 {
            linear |= VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT;
        }
        // (`VK_NV_linear_color_attachment`: a linear image is a color attachment where its optimal one is: see `Exec::linear_in`.)
        if p.linearTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT != 0 {
            linear |= VK_FORMAT_FEATURE_2_LINEAR_COLOR_ATTACHMENT_BIT_NV;
        }
        // `VK_KHR_maintenance10`: the depth and stencil aspects can be copied on the families without graphics (and
        // without compute): every family records into the same WebGPU queue, and a copy is the same one on each.
        if let Some(info) = formats::format_info(format).filter(|i| i.is_depth_stencil()) {
            if p.optimalTilingFeatures & (VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0 {
                if info.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT != 0 {
                    optimal |= VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_COMPUTE_QUEUE_BIT_KHR | VK_FORMAT_FEATURE_2_DEPTH_COPY_ON_TRANSFER_QUEUE_BIT_KHR;
                }
                if info.aspects() & VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
                    optimal |= VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_COMPUTE_QUEUE_BIT_KHR | VK_FORMAT_FEATURE_2_STENCIL_COPY_ON_TRANSFER_QUEUE_BIT_KHR;
                }
            }
        }
        // A sampled depth format compares (a comparison sampler: WebGPU's `textureSampleCompare`).
        if optimal & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT != 0 && formats::format_info(format).is_some_and(|i| i.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT != 0) {
            optimal |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
        }
        // Storage images and texel buffers of the formats the shaders decode (see `vk_shader::STORAGE_CODECS`) can be used by a
        // shader that declares no format.
        let mut buffer = p.bufferFeatures as VkFormatFeatureFlags2;
        if formats::format_info(format).is_some_and(|i| vk_shader::storage_codec_index(i.gpu.as_str()).is_some()) {
            let both = VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT | VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
            if optimal & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT != 0 {
                optimal |= both;
            }
            if linear & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT != 0 {
                linear |= both;
            }
            if buffer & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT != 0 {
                buffer |= both;
            }
        }
        // `VK_QCOM_image_processing`: the formats the weight image sampling, block matching and box filter operations read.
        if let Some(info) = formats::format_info(format) {
            optimal |= crate::image_processing::format_features(&info, p.optimalTilingFeatures);
            linear |= crate::image_processing::format_features(&info, p.linearTilingFeatures);
        }
        (linear, optimal, buffer)
    }

    /// `vkGetPhysicalDeviceSparseImageFormatProperties`: empty when no sparse image has the format, type, samples, usage and
    /// tiling.
    pub fn sparse_image_format_properties(&self, format: VkFormat, ty: VkImageType, samples: VkSampleCountFlagBits, usage: VkImageUsageFlags, tiling: VkImageTiling) -> Vec<VkSparseImageFormatProperties> {
        let flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        let Some(info) = formats::format_info(format) else { return Vec::new() };
        let supported = (samples as u32).is_power_of_two()
            && samples as u32 <= 16
            && self.image_format_properties(format, ty, tiling, usage, flags).is_ok_and(|p| p.sampleCounts & samples as u32 != 0);
        if !supported {
            return Vec::new();
        }
        crate::sparse::format_properties(&info, ty, samples as u32)
    }

    /// `vkGetPhysicalDeviceImageFormatProperties`.
    pub fn image_format_properties(
        &self,
        format: VkFormat,
        ty: VkImageType,
        tiling: VkImageTiling,
        usage: VkImageUsageFlags,
        flags: VkImageCreateFlags,
    ) -> Result<VkImageFormatProperties, VkResult> {
        let own = self.format_properties_of(format, ty, tiling, usage, flags);
        if own.is_ok() || flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT == 0 {
            return own;
        }
        // An image of extended usage takes the usages of any format of the compatibility class of its format, which views of
        // the image may use (a view of another format reads the image through an alias of that format: `Image::alias`).
        let plain = flags & !(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT);
        let Some(info) = formats::format_info(format) else { return own };
        // (The views of a block-compressed image that may read its blocks as texels are of the formats of the block's size.)
        let block_bytes = info.block.filter(|_| flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT != 0).map(|b| b.block_bytes() as u64);
        let texel_view = |other: &formats::FormatInfo| {
            block_bytes.is_some_and(|n| other.block.is_none() && other.planar.is_none() && !other.is_depth_stencil() && u64::from(other.texel_bytes) == n)
        };
        (VK_FORMAT_UNDEFINED + 1..=VK_FORMAT_ASTC_12x12_SRGB_BLOCK)
            .filter(|&f| f != format && formats::format_info(f).is_some_and(|other| formats::same_class(&info, &other) || texel_view(&other)))
            .find_map(|f| self.format_properties_of(f, ty, tiling, usage, plain).ok())
            .map_or(own, Ok)
    }

    fn format_properties_of(
        &self,
        format: VkFormat,
        ty: VkImageType,
        tiling: VkImageTiling,
        usage: VkImageUsageFlags,
        flags: VkImageCreateFlags,
    ) -> Result<VkImageFormatProperties, VkResult> {
        let l = self.adapter.limits();
        let info = formats::format_info(format).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?;
        let linear = tiling == VK_IMAGE_TILING_LINEAR;
        if (tiling != VK_IMAGE_TILING_OPTIMAL && !linear) || !formats::supported(&info, self.features) {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        let feats = if linear { formats::linear_features(&info, self.features) } else { formats::optimal_features(&info, self.features) };
        // WebGPU depth/stencil textures are 2D.
        if info.is_depth_stencil() && ty != VK_IMAGE_TYPE_2D {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // Linear images: one single-sampled color image of one level and layer (1D, 2D or 3D: the memory holds its texels one row
        // after the other, one slice after the other).
        let mut views = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        // (A linear 3D image has a texture of its own like any other: its slices are viewed as 2D images as an optimal one's are.)
        if ty == VK_IMAGE_TYPE_3D {
            views |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT | VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
        }
        if linear && (flags & !(VK_IMAGE_CREATE_DISJOINT_BIT | VK_IMAGE_CREATE_ALIAS_BIT | views) != 0 || feats == 0 || info.planar.is_some() && ty != VK_IMAGE_TYPE_2D) {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // (A disjoint image has a memory for each plane of a multi-planar format; the flag means nothing to an image of one plane.)
        // Multi-planar images are 2D, in whole texels of the chroma planes (a 4:2:2 or 4:2:0 image is not odd sized).
        if info.planar.is_some() && ty != VK_IMAGE_TYPE_2D {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // Only block-compressed images take views of uncompressed formats that read the blocks as texels.
        if !info.is_compressed() && flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT != 0 {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // A single-sampled image that can be rendered with several samples is a 2D image of a format that can be rendered to
        // (the samples are those of the multisampled images it stands in for).
        if flags & VK_IMAGE_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT != 0
            && (ty != VK_IMAGE_TYPE_2D || linear || feats & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0 || info.planar.is_some())
        {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // An image of extended usage may be used as a plane's format: a multi-planar image takes the usages all its planes' formats
        // (the formats of its plane views) can be used for.
        let mut feats = feats;
        if let (Some(p), true) = (info.planar, flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT != 0 && !linear) {
            feats |= (0..p.plane_count())
                .map(|i| formats::format_info(p.plane_format(i)).map_or(0, |f| formats::optimal_features(&f, self.features)))
                .fold(!0, |all, f| all & f);
        }
        let need = |usage_bit: VkImageUsageFlags, feat: VkFormatFeatureFlags| usage & usage_bit == 0 || feats & feat != 0;
        // Everything usage-wise a format can be used for must be a format feature: transfers are features too.
        if usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT != 0 && feats & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT == 0
            || usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT != 0 && feats & VK_FORMAT_FEATURE_TRANSFER_DST_BIT == 0
        {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        let ok = need(VK_IMAGE_USAGE_SAMPLED_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
            && need(VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
            && need(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)
            && need(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            && need(VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            && need(VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
            && need(VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT, VK_FORMAT_FEATURE_FRAGMENT_DENSITY_MAP_BIT_EXT)
            // (`VK_QCOM_image_processing`: the weights of a filter and the images that are matched have formats of their own.)
            && crate::image_processing::usage_supported(&info, feats, usage);
        // A density map and a subsampled image are 2D images of optimal tiling. A
        // subsampled image holds its texels as any image does here: the fragments are written to all their pixels.
        if usage & VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT != 0 && (ty != VK_IMAGE_TYPE_2D || linear)
            || flags & VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT != 0 && (ty != VK_IMAGE_TYPE_2D || linear || info.is_compressed() || info.planar.is_some())
        {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        if !ok || !crate::sparse::image_flags_supported(&info, ty, linear, flags) {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        let (w, h, d, layers) = match ty {
            VK_IMAGE_TYPE_1D => (l.max_texture_dimension_1d as u32, 1, 1, (l.max_texture_array_layers as u32).max(2048)),
            // (An image of more layers than a texture can have is several: see `Image::parts`.)
            VK_IMAGE_TYPE_2D => (l.max_texture_dimension_2d as u32, l.max_texture_dimension_2d as u32, 1, (l.max_texture_array_layers as u32).max(2048)),
            VK_IMAGE_TYPE_3D => (
                l.max_texture_dimension_3d as u32,
                l.max_texture_dimension_3d as u32,
                l.max_texture_dimension_3d as u32,
                1,
            ),
            _ => return Err(VK_ERROR_FORMAT_NOT_SUPPORTED),
        };
        let mips = if linear { 1 } else { 32 - w.max(h).max(d).leading_zeros() };
        let layers = if linear { 1 } else { layers };
        // Multisampling is for 2D images the format can render to (a storage usage of such an image stores to its samples), and
        // cube-compatible ones are single-sampled, unless they are rendered to with several samples (multisampled render to
        // single-sampled: the counts are those of the rendering, as for any 2D image of that flag). Any format has it, in any of the counts: the samples are layers of a
        // single-sampled texture (`Image::sample_layer`). (A format that can only be stored to is single-sampled: the
        // conformance tests expect that of every format without an attachment feature.)
        let multisampled = ty == VK_IMAGE_TYPE_2D
            && feats & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0
            && (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT == 0 || flags & VK_IMAGE_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT != 0)
            && usage & VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT == 0;
        Ok(VkImageFormatProperties {
            maxExtent: VkExtent3D { width: w, height: h, depth: d },
            maxMipLevels: mips,
            maxArrayLayers: layers,
            sampleCounts: if multisampled && !linear { SAMPLE_COUNTS } else { VK_SAMPLE_COUNT_1_BIT },
            // (What Vulkan asks for at least.)
            maxResourceSize: l.max_buffer_size.max(1 << 31),
        })
    }
}

/// The device-local heap where the adapter does not tell its memory: what a GPU WebGPU runs on has at least (its buffers of
/// the largest size WebGPU guarantees, and more).
pub const FALLBACK_DEVICE_HEAP: u64 = 4 << 30;

/// The device-local heap: the GPU's largest device-local memory where the adapter tells it, else [`FALLBACK_DEVICE_HEAP`].
pub fn device_heap_bytes(adapter: &SharedAdapter) -> u64 {
    match adapter.info().device_memory {
        0 => FALLBACK_DEVICE_HEAP,
        known => known.max(1 << 30),
    }
}

/// The host-visible heap: its memory is the process's (the shadow the application maps, see [`crate::host_budget`]) and the GPU's
/// (where the device reads it), so it is the less of the two.
pub fn host_heap_bytes(adapter: &SharedAdapter) -> u64 {
    crate::host_budget::capacity().min(device_heap_bytes(adapter)).max(1 << 30)
}

/// The largest `VkBuffer` and `VkDeviceMemory` (`maxBufferSize`, `maxMemoryAllocationSize`): what the adapter makes in one buffer,
/// or what Vulkan asks for at least (1 GiB) in several WebGPU buffers (see [`crate::resource::Buffer::pieces`]), and no more than
/// the device-local heap holds.
pub fn max_buffer_bytes(adapter: &SharedAdapter) -> u64 {
    adapter.limits().max_buffer_size.min(device_heap_bytes(adapter)).max(1 << 30)
}

fn compute_limits(adapter: &SharedAdapter, features: Features) -> VkPhysicalDeviceLimits {
    let l = adapter.limits();
    let mut o: VkPhysicalDeviceLimits = unsafe { core::mem::zeroed() };
    o.maxImageDimension1D = l.max_texture_dimension_1d as u32;
    o.maxImageDimension2D = l.max_texture_dimension_2d as u32;
    o.maxImageDimension3D = l.max_texture_dimension_3d as u32;
    o.maxImageDimensionCube = l.max_texture_dimension_2d as u32;
    o.maxImageArrayLayers = (l.max_texture_array_layers as u32).max(2048);
    // (A view is a 2D texture of rows of `MIRROR_WIDTH` texels.)
    o.maxTexelBufferElements = crate::bufview::max_texels(l.max_texture_dimension_2d);
    o.maxUniformBufferRange = l.max_uniform_buffer_binding_size.min(u32::MAX as u64) as u32;
    o.maxStorageBufferRange = l.max_storage_buffer_binding_size.min(u32::MAX as u64) as u32;
    o.maxPushConstantsSize = vk_shader::PUSH_CONSTANT_BYTES;
    o.maxMemoryAllocationCount = 4096;
    o.maxSamplerAllocationCount = 4000;
    o.bufferImageGranularity = 1;
    o.sparseAddressSpaceSize = crate::sparse::ADDRESS_SPACE;
    // The state buffer takes one of the storage buffers of every stage, and so do the uniform blocks beyond the stage's uniform
    // buffers (up to as many as the stage has inline blocks, which take a binding of their own). A vertex shader that stores
    // runs as a compute pass over the draw's vertices: it has the buffer of the records it writes, and the uniform buffer of
    // the draw's parameters (one more uniform block of the stage is a storage buffer then).
    // (The uniform buffers of a stage past WebGPU's are the ones converted: see `UNIFORM_BUFFERS`.)
    let uniform = (l.max_uniform_buffers_per_shader_stage as u32).max(UNIFORM_BUFFERS);
    let converted = uniform + INLINE_BLOCKS - l.max_uniform_buffers_per_shader_stage as u32;
    // (The buffers a stage that runs over a draw's vertices has beyond the application's, `CAPTURE_STORAGE`, are not taken from what is
    // advertised: with them the limit of an adapter with 16 storage buffers is 6, and an application on WebGPU's default limits,
    // which ask for 8 (every wgpu program, Veloren among them), is refused its device. Such a stage with more than the adapter
    // has room for fails to build instead.)
    let storage = (l.max_storage_buffers_per_shader_stage as u32).saturating_sub(1 + converted).max(4);
    // (The block of the draws' parameters gives way when a layout has as many as WebGPU allows: see `draw_bytes`.)
    let dyn_storage = l.max_dynamic_storage_buffers_per_pipeline_layout as u32;
    // (A pipeline with more sets than the device has groups shares groups: see `pipeline::build_groups`.)
    o.maxBoundDescriptorSets = 32;
    o.maxPerStageDescriptorSamplers = l.max_samplers_per_shader_stage as u32;
    o.maxPerStageDescriptorUniformBuffers = uniform;
    o.maxPerStageDescriptorStorageBuffers = storage;
    // (One sampled texture of every stage is left to the emulation: the shading rate attachment of a draw is read as one.)
    // (An adapter with the 16 of every WebGPU device has them all for the 16 that Vulkan requires: a pipeline that then has no room for the
    // shading rate attachment pools its textures.)
    let sampled = l.max_sampled_textures_per_shader_stage as u32;
    o.maxPerStageDescriptorSampledImages = if sampled <= 16 { sampled } else { sampled - RESERVED_SAMPLED };
    o.maxPerStageDescriptorStorageImages = l.max_storage_textures_per_shader_stage as u32;
    // An input attachment is read as a sampled texture: it takes one of the stage's sampled texture bindings.
    o.maxPerStageDescriptorInputAttachments = (l.max_sampled_textures_per_shader_stage as u32).clamp(4, 32);
    o.maxPerStageResources = o.maxPerStageDescriptorSamplers
        + o.maxPerStageDescriptorUniformBuffers
        + o.maxPerStageDescriptorStorageBuffers
        + o.maxPerStageDescriptorSampledImages
        + o.maxPerStageDescriptorStorageImages
        + o.maxPerStageDescriptorInputAttachments;
    // (A limit on the sum, which the per-kind limits need not reach.)
    o.maxPerStageResources = o.maxPerStageResources.max(PER_STAGE_RESOURCES);
    // A set is visible to six stages (vertex, both tessellation stages, geometry, fragment, compute), each with its own limits.
    o.maxDescriptorSetSamplers = o.maxPerStageDescriptorSamplers * 6;
    o.maxDescriptorSetUniformBuffers = o.maxPerStageDescriptorUniformBuffers * 6;
    o.maxDescriptorSetUniformBuffersDynamic = l.max_dynamic_uniform_buffers_per_pipeline_layout as u32;
    o.maxDescriptorSetStorageBuffers = (storage * 6).max(SET_STORAGE_BUFFERS);
    o.maxDescriptorSetStorageBuffersDynamic = dyn_storage;
    o.maxDescriptorSetSampledImages = o.maxPerStageDescriptorSampledImages * 6;
    o.maxDescriptorSetStorageImages = (o.maxPerStageDescriptorStorageImages * 6).max(SET_STORAGE_IMAGES);
    o.maxDescriptorSetInputAttachments = o.maxPerStageDescriptorInputAttachments;
    // (A draw with more attributes, a higher location or more bindings than WebGPU takes is pulled: the vertex stage fetches the
    // attributes itself, see `VertexInput::exceeds_vertex_limits`. 32 of each is what Direct3D 11 has.)
    o.maxVertexInputAttributes = vk_shader::MAX_VERTEX_ATTRIBS;
    o.maxVertexInputBindings = vk_shader::MAX_VERTEX_ATTRIBS;
    o.maxVertexInputAttributeOffset = (l.max_vertex_buffer_array_stride as u32).saturating_sub(1);
    o.maxVertexInputBindingStride = l.max_vertex_buffer_array_stride as u32;
    // (Vulkan's 64 components are the 16 variables of every WebGPU device. Past 16 one variable stays for the emulation's varyings.)
    let inter_stage = l.max_inter_stage_shader_variables as u32;
    o.maxVertexOutputComponents = if inter_stage <= 16 { inter_stage * 4 } else { (inter_stage - 1) * 4 };
    o.maxFragmentInputComponents = o.maxVertexOutputComponents;
    // Tessellation (emulated): the evaluation shader is the vertex stage of the draw.
    o.maxTessellationGenerationLevel = 64;
    o.maxTessellationPatchSize = vk_shader::MAX_PATCH_POINTS as u32;
    o.maxTessellationControlPerVertexInputComponents = o.maxVertexOutputComponents;
    o.maxTessellationControlPerVertexOutputComponents = o.maxVertexOutputComponents;
    o.maxTessellationControlPerPatchOutputComponents = 120;
    o.maxTessellationControlTotalOutputComponents = 2048;
    o.maxTessellationEvaluationInputComponents = o.maxVertexOutputComponents;
    o.maxTessellationEvaluationOutputComponents = o.maxVertexOutputComponents;
    o.maxGeometryShaderInvocations = 127;
    o.maxGeometryInputComponents = 128;
    o.maxGeometryOutputComponents = 128;
    o.maxGeometryOutputVertices = 256;
    o.maxGeometryTotalOutputComponents = 1024;
    o.maxFragmentOutputAttachments = (l.max_color_attachments as u32).max(COLOR_ATTACHMENTS);
    o.maxFragmentDualSrcAttachments = 1;
    o.maxFragmentCombinedOutputResources = o.maxFragmentOutputAttachments + storage + o.maxPerStageDescriptorStorageImages;
    o.maxComputeSharedMemorySize = l.max_compute_workgroup_storage_size as u32;
    // (A dispatch of more workgroups than WebGPU runs in one is made of several, see `Exec::dispatch`.)
    o.maxComputeWorkGroupCount = [1 << 24; 3];
    o.maxComputeWorkGroupInvocations = l.max_compute_invocations_per_workgroup as u32;
    o.maxComputeWorkGroupSize =
        [l.max_compute_workgroup_size_x as u32, l.max_compute_workgroup_size_y as u32, l.max_compute_workgroup_size_z as u32];
    o.subPixelPrecisionBits = 8;
    o.subTexelPrecisionBits = 8;
    o.mipmapPrecisionBits = 8;
    o.maxDrawIndexedIndexValue = u32::MAX;
    o.maxDrawIndirectCount = u32::MAX;
    // The bias is added to the level of detail in the shader (and the sum clamped to this range): no WebGPU limit applies.
    o.maxSamplerLodBias = vk_shader::MAX_SAMPLER_LOD_BIAS;
    o.maxSamplerAnisotropy = 16.0;
    o.maxViewports = 16;
    o.maxViewportDimensions = [l.max_texture_dimension_2d as u32; 2];
    o.viewportBoundsRange = [-(l.max_texture_dimension_2d as f32) * 2.0, l.max_texture_dimension_2d as f32 * 2.0 - 1.0];
    o.viewportSubPixelBits = 0;
    o.minMemoryMapAlignment = 64;
    o.minTexelBufferOffsetAlignment = 256;
    o.minUniformBufferOffsetAlignment = l.min_uniform_buffer_offset_alignment.max(1) as u64;
    o.minStorageBufferOffsetAlignment = (l.min_storage_buffer_offset_alignment.max(1) as u64).min(STORAGE_OFFSET_ALIGNMENT);
    o.minTexelOffset = -8;
    o.maxTexelOffset = 7;
    // Gather offsets outside WebGPU's [-8, 7], and every non-constant or per-texel one, are gathered with textureLoad.
    o.minTexelGatherOffset = -32;
    o.maxTexelGatherOffset = 31;
    // interpolateAtOffset evaluates the input from its derivatives, at any offset of the pixel.
    o.minInterpolationOffset = -0.5;
    o.maxInterpolationOffset = 0.4375;
    o.subPixelInterpolationOffsetBits = 4;
    o.maxFramebufferWidth = l.max_texture_dimension_2d as u32;
    o.maxFramebufferHeight = l.max_texture_dimension_2d as u32;
    o.maxFramebufferLayers = l.max_texture_array_layers.min(256) as u32;
    let samples = SAMPLE_COUNTS;
    o.framebufferColorSampleCounts = samples;
    o.framebufferDepthSampleCounts = samples;
    o.framebufferStencilSampleCounts = samples;
    o.framebufferNoAttachmentsSampleCounts = samples;
    o.maxColorAttachments = (l.max_color_attachments as u32).max(COLOR_ATTACHMENTS);
    o.sampledImageColorSampleCounts = samples;
    o.sampledImageIntegerSampleCounts = samples;
    o.sampledImageDepthSampleCounts = samples;
    o.sampledImageStencilSampleCounts = samples;
    o.storageImageSampleCounts = samples;
    o.maxSampleMaskWords = vk_shader::SAMPLE_MASK_WORDS;
    o.timestampComputeAndGraphics = 1;
    o.timestampPeriod = 1.0;
    o.maxClipDistances = 8;
    o.maxCullDistances = 8;
    o.maxCombinedClipAndCullDistances = 8;
    o.discreteQueuePriorities = 2;
    o.pointSizeRange = POINT_SIZE_RANGE;
    o.lineWidthRange = LINE_WIDTH_RANGE;
    o.pointSizeGranularity = 0.125;
    o.lineWidthGranularity = 0.125;
    o.strictLines = 0;
    o.standardSampleLocations = 1;
    o.optimalBufferCopyOffsetAlignment = 4;
    o.optimalBufferCopyRowPitchAlignment = 256;
    o.nonCoherentAtomSize = 64;
    o
}

/// The device extensions the driver lists (less those the conformance level `fast` leaves out, see `conformance`).
pub fn device_extensions() -> Vec<(&'static str, u32)> {
    let mut table: Vec<_> = DEVICE_EXTENSIONS
        .iter()
        .filter(|(n, _)| !crate::conformance::drops_extension(n))
        .copied()
        .collect();
    if crate::display::available() {
        table.extend_from_slice(DISPLAY_DEVICE_EXTENSIONS);
    }
    table
}

/// The device extensions of `pd`: [`device_extensions`] (the shading rates of a device without subgroups exchange the quad's values
/// through the fine derivatives: see `vk_shader::fsr`).
pub fn device_extensions_of(_pd: &PhysicalDevice) -> Vec<(&'static str, u32)> {
    device_extensions()
}

/// Instance extensions of the displays: offered when the platform layer has a screen (see `display`).
pub const DISPLAY_INSTANCE_EXTENSIONS: &[(&str, u32)] = &[
    ("VK_KHR_display", VK_KHR_DISPLAY_SPEC_VERSION),
    ("VK_KHR_get_display_properties2", VK_KHR_GET_DISPLAY_PROPERTIES_2_SPEC_VERSION),
    ("VK_EXT_direct_mode_display", VK_EXT_DIRECT_MODE_DISPLAY_SPEC_VERSION),
    ("VK_EXT_display_surface_counter", VK_EXT_DISPLAY_SURFACE_COUNTER_SPEC_VERSION),
];

/// Device extensions of the displays, offered with the instance ones.
pub const DISPLAY_DEVICE_EXTENSIONS: &[(&str, u32)] = &[("VK_EXT_display_control", VK_EXT_DISPLAY_CONTROL_SPEC_VERSION)];

/// The instance extensions the emulator offers: its table, and the display ones when there is a screen.
pub fn instance_extensions() -> Vec<(&'static str, u32)> {
    let mut table = INSTANCE_EXTENSIONS.to_vec();
    if crate::display::available() {
        table.extend_from_slice(DISPLAY_INSTANCE_EXTENSIONS);
    }
    table
}

/// Looks up the version of an extension in a table.
pub fn extension_version(table: &[(&str, u32)], name: &str) -> Option<u32> {
    table.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

/// The `VkExtensionProperties` of a table.
pub fn extension_properties(table: &[(&str, u32)]) -> Vec<VkExtensionProperties> {
    table.iter().map(|(n, v)| VkExtensionProperties { extensionName: fixed_cstr(n), specVersion: *v }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu::testing::NullAdapter;

    fn physical() -> PhysicalDevice {
        let a: SharedAdapter = Arc::new(NullAdapter::default());
        let inst = Arc::new(Instance::new("t".into(), API_VERSION, vec![], Some(a.clone())));
        PhysicalDevice::new(inst, a)
    }

    #[test]
    fn a_logical_device_created_after_the_loss_of_the_webgpu_device_is_not_lost() {
        use crate::device::{Device, Enabled};
        let first = Arc::new(NullAdapter::default());
        let inst = Arc::new(Instance::new("t".into(), API_VERSION, vec![], Some(first.clone() as SharedAdapter)));
        let pd = Arc::new(PhysicalDevice::new(inst, first.clone()));
        let before = Device::new(pd.clone(), Enabled::default());
        assert_eq!(before.wait_idle(), VK_SUCCESS);
        first.lose();
        // The devices on the lost WebGPU device stay lost, and say so every time.
        assert!(before.lost());
        assert_eq!(before.wait_idle(), VK_ERROR_DEVICE_LOST);
        assert_eq!(before.wait_idle(), VK_ERROR_DEVICE_LOST);
        // Without another adapter to be had, a new device is on the lost one (`vkCreateDevice` fails with `VK_ERROR_DEVICE_LOST`).
        let fresh = Arc::new(NullAdapter::default());
        crate::adapter::set_thread_adapter(Some(first.clone() as SharedAdapter));
        assert!(Device::new(pd.clone(), Enabled::default()).lost());
        // With one, the new devices share it.
        crate::adapter::set_thread_adapter(Some(fresh.clone() as SharedAdapter));
        let after = Device::new(pd.clone(), Enabled::default());
        let again = Device::new(pd.clone(), Enabled::default());
        crate::adapter::set_thread_adapter(None);
        assert!(!after.lost());
        assert_eq!(after.wait_idle(), VK_SUCCESS);
        let fresh: SharedAdapter = fresh;
        assert!(Arc::ptr_eq(&after.adapter, &fresh) && Arc::ptr_eq(&again.adapter, &fresh));
        assert!(before.lost());
    }

    #[test]
    fn the_device_group_size_is_one_unless_the_environment_asks_for_more() {
        assert_eq!(parse_group_size(None), 1);
        assert_eq!(parse_group_size(Some("2")), 2);
        assert_eq!(parse_group_size(Some(" 3 ")), 3);
        assert_eq!(parse_group_size(Some("9")), 4);
        assert_eq!(parse_group_size(Some("0")), 1);
        assert_eq!(parse_group_size(Some("two")), 1);
    }

    #[test]
    fn a_group_of_several_lists_the_one_adapter_that_many_times() {
        let a: SharedAdapter = Arc::new(NullAdapter::default());
        let inst = Arc::new(Instance::new("t".into(), API_VERSION, vec![], Some(a)).with_group_size(2));
        let devices = inst.physical_devices();
        assert_eq!(devices.len(), 2);
        assert_ne!(devices[0].0, devices[1].0);
        inst.free_physical_devices();
    }

    #[test]
    fn limits_follow_the_adapter() {
        let p = physical();
        let l = p.limits;
        assert_eq!(l.maxImageDimension2D, 8192);
        assert_eq!(l.maxBoundDescriptorSets, 32);
        // more than the adapter's 16 vertex attributes: the vertex stage fetches the rest
        assert_eq!((l.maxVertexInputAttributes, l.maxVertexInputBindings), (32, 32));
        assert_eq!(l.maxPushConstantsSize, 256);
        assert_eq!(l.minUniformBufferOffsetAlignment, 256);
        // the state buffer and the uniform blocks past the uniform buffers cost storage buffers per stage (4 is the minimum)
        assert_eq!(l.maxPerStageDescriptorStorageBuffers, 4);
        assert_eq!(l.maxComputeWorkGroupSize, [256, 256, 64]);
        assert_eq!(l.framebufferColorSampleCounts, SAMPLE_COUNTS);
        assert!(l.minMemoryMapAlignment >= 64);
    }

    #[test]
    fn sampled_depth_formats_compare() {
        let p = physical();
        for format in [VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT] {
            let props = p.format_properties(format);
            let (_, optimal, _) = p.format_properties3(format, &props);
            assert_ne!(optimal & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT, 0, "{format}");
        }
        let props = p.format_properties(VK_FORMAT_R8G8B8A8_UNORM);
        let (_, optimal, _) = p.format_properties3(VK_FORMAT_R8G8B8A8_UNORM, &props);
        assert_eq!(optimal & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT, 0);
    }

    #[test]
    fn features_follow_the_adapter_features() {
        let p = physical();
        let f = p.features();
        // The compressed formats are decoded on the CPU: the adapter's compressed texture features do not matter.
        assert_eq!((f.robustBufferAccess, f.textureCompressionBC, f.dualSrcBlend), (1, 1, 1));
        let a: SharedAdapter = Arc::new(NullAdapter::with_features(
            [Feature::TextureCompressionBc, Feature::DualSourceBlending].into_iter().collect(),
        ));
        let inst = Arc::new(Instance::new("t".into(), API_VERSION, vec![], Some(a.clone())));
        let f = PhysicalDevice::new(inst, a).features();
        assert_eq!((f.textureCompressionBC, f.dualSrcBlend, f.textureCompressionETC2), (1, 1, 1));
    }

    #[test]
    fn properties_name_the_device() {
        let phys = physical();
        let p = phys.properties();
        assert_eq!(p.apiVersion, API_VERSION);
        assert_eq!(p.deviceType, VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);
        let name: Vec<u8> = p.deviceName.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
        let name = String::from_utf8(name).unwrap();
        assert_eq!(name, phys.adapter.info().renderer(VERSION));
        assert!(name.starts_with("Twilight [") && name.contains("] <-> "), "{name}");
    }

    #[test]
    fn memory_types_and_heaps() {
        let m = physical().memory_properties();
        // Device local, host visible coherent, host cached, the protected one (device local, protected), the device coherent one and
        // the lazily allocated one.
        assert_eq!(m.memoryTypeCount, 6);
        assert_eq!(m.memoryTypes[0].propertyFlags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        assert_ne!(m.memoryTypes[1].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        assert_ne!(m.memoryHeaps[0].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT, 0);
        assert_eq!(m.memoryTypes[2].heapIndex, 1);
        assert_ne!(m.memoryTypes[3].propertyFlags & VK_MEMORY_PROPERTY_PROTECTED_BIT, 0);
        assert_eq!(m.memoryTypes[3].heapIndex, 0);
        assert_ne!(m.memoryTypes[4].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD, 0);
        assert_eq!(m.memoryTypes[4].heapIndex, 0);
        assert_eq!(m.memoryTypes[5].propertyFlags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT);
        assert_eq!(m.memoryTypes[5].heapIndex, 0);
    }

    #[test]
    fn image_format_support() {
        let p = physical();
        let ok = p.image_format_properties(
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            0,
        );
        let ok = ok.unwrap();
        assert_eq!(ok.maxExtent.width, 8192);
        assert_ne!(ok.sampleCounts & VK_SAMPLE_COUNT_4_BIT, 0);
        assert_eq!(
            p.image_format_properties(VK_FORMAT_UNDEFINED, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0)
                .unwrap_err(),
            VK_ERROR_FORMAT_NOT_SUPPORTED
        );
        // A linear image is sampled, stored into and rendered to through its texture (see `Exec::linear_in`); depth and
        // stencil formats and block-compressed ones are not linear; the dimensions are.
        for usage in [VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT] {
            for ty in [VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D] {
                let props = p.image_format_properties(VK_FORMAT_R8G8B8A8_UNORM, ty, VK_IMAGE_TILING_LINEAR, usage, 0).unwrap_or_else(|e| panic!("{usage} {ty}: {e}"));
                assert_eq!((props.maxMipLevels, props.maxArrayLayers, props.sampleCounts), (1, 1, VK_SAMPLE_COUNT_1_BIT));
            }
        }
        // (A linear image may alias other resources of its memory; it is not sparse.)
        let linear = |flags| p.image_format_properties(VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, flags);
        assert!(linear(VK_IMAGE_CREATE_ALIAS_BIT).is_ok());
        assert_eq!(linear(VK_IMAGE_CREATE_SPARSE_BINDING_BIT).unwrap_err(), VK_ERROR_FORMAT_NOT_SUPPORTED);
        for (f, ty) in [(VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D), (VK_FORMAT_BC7_UNORM_BLOCK, VK_IMAGE_TYPE_2D)] {
            assert_eq!(
                p.image_format_properties(f, ty, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, 0).unwrap_err(),
                VK_ERROR_FORMAT_NOT_SUPPORTED
            );
        }
        // Block-compressed images are sampled and copied, in every dimension; they are not rendered to, stored into
        // or linearly tiled (their texel views, of the block's size, are: see `Image::raw_level`).
        let sampled = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for f in [VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_FORMAT_ASTC_3x3x3_UNORM_BLOCK_EXT] {
            for ty in [VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D] {
                assert!(p.image_format_properties(f, ty, VK_IMAGE_TILING_OPTIMAL, sampled, 0).is_ok(), "{f} {ty}");
            }
            let refused = |tiling, usage, flags| p.image_format_properties(f, VK_IMAGE_TYPE_2D, tiling, usage, flags).is_err();
            assert!(refused(VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0), "{f}");
            assert!(refused(VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_STORAGE_BIT, 0), "{f}");
            assert!(refused(VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, 0), "{f}");
            assert!(!refused(VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT), "{f}");
            // Not multisampled.
            let ok = p.image_format_properties(f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, sampled, 0).unwrap();
            assert_eq!(ok.sampleCounts, VK_SAMPLE_COUNT_1_BIT, "{f}");
        }
        // The 32-bit integer formats multisample too, as sample layers.
        for f in [VK_FORMAT_R32_UINT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32_SINT] {
            let ms = p.image_format_properties(f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0).unwrap();
            assert_eq!(ms.sampleCounts, SAMPLE_COUNTS, "{f}");
        }
        // A cube-compatible image is single-sampled, unless it is rendered to with several samples (the counts are the rendering's).
        let color = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        let cube = |f, usage, flags| p.image_format_properties(f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT | flags).unwrap().sampleCounts;
        assert_eq!(cube(VK_FORMAT_R8G8B8A8_UNORM, color, 0), VK_SAMPLE_COUNT_1_BIT);
        assert_eq!(cube(VK_FORMAT_R8G8B8A8_UNORM, color, VK_IMAGE_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT), SAMPLE_COUNTS);
        assert_eq!(cube(VK_FORMAT_D16_UNORM, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT), SAMPLE_COUNTS);
        // An image of extended usage takes the usages of the formats it may be viewed as: the texel size's class (an sRGB color has no
        // storage, `R32_UINT` does), the sRGB flavour of a block-compressed format and no other.
        let extended = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        let storage = |f, flags| p.image_format_properties(f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_STORAGE_BIT, flags);
        assert!(storage(VK_FORMAT_R8G8B8A8_SRGB, 0).is_err());
        assert!(storage(VK_FORMAT_R8G8B8A8_SRGB, extended).is_ok());
        assert!(storage(VK_FORMAT_BC7_SRGB_BLOCK, extended).is_err());
        assert!(storage(VK_FORMAT_D32_SFLOAT, extended).is_err());
        // A linear image takes views of other formats too.
        let linear = |f, usage, flags| p.image_format_properties(f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, usage, flags);
        assert!(linear(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, extended).is_ok());
        assert!(linear(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT).is_err());
        // ... and a linear 3D image its slices as 2D images, as an optimal one does (a 2D image has no slices).
        let linear_3d = |flags| p.image_format_properties(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, flags);
        assert!(linear_3d(VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT).is_ok());
        assert!(linear_3d(VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT).is_ok());
        assert!(linear(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT).is_err());
        // storage on a depth format is refused
        assert!(p
            .image_format_properties(VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_STORAGE_BIT, 0)
            .is_err());
    }

    #[test]
    fn extension_tables() {
        assert_eq!(extension_version(DEVICE_EXTENSIONS, "VK_KHR_swapchain"), Some(70));
        assert_eq!(extension_version(DEVICE_EXTENSIONS, "VK_KHR_ray_tracing"), None);
        assert_eq!(extension_version(DEVICE_EXTENSIONS, "VK_EXT_fragment_density_map"), Some(VK_EXT_FRAGMENT_DENSITY_MAP_SPEC_VERSION));
        assert_eq!(extension_version(DEVICE_EXTENSIONS, "VK_VALVE_fragment_density_map_layered"), Some(VK_VALVE_FRAGMENT_DENSITY_MAP_LAYERED_SPEC_VERSION));
        assert_eq!(extension_properties(INSTANCE_EXTENSIONS).len(), INSTANCE_EXTENSIONS.len());
    }

    #[test]
    fn the_display_extensions_are_offered_with_a_screen() {
        use crate::display::tests::{screen, Fixed, GUARD};
        let _g = crate::util::lock(&GUARD);
        crate::display::set_display_provider(None);
        assert_eq!(extension_version(&instance_extensions(), "VK_KHR_display"), None);
        assert_eq!(extension_version(&device_extensions(), "VK_EXT_display_control"), None);
        crate::display::set_display_provider(Some(Arc::new(Fixed(vec![screen("fb0", 640, 480)]))));
        assert_eq!(extension_version(&instance_extensions(), "VK_KHR_display"), Some(VK_KHR_DISPLAY_SPEC_VERSION));
        for (name, _) in DISPLAY_INSTANCE_EXTENSIONS {
            assert!(extension_version(&instance_extensions(), name).is_some(), "{name}");
        }
        assert_eq!(extension_version(&device_extensions(), "VK_EXT_display_control"), Some(VK_EXT_DISPLAY_CONTROL_SPEC_VERSION));
        crate::display::set_display_provider(None);
    }

    #[test]
    fn no_extension_is_listed_twice_and_the_vendor_ones_are() {
        for table in [INSTANCE_EXTENSIONS, DEVICE_EXTENSIONS] {
            let mut names: Vec<_> = table.iter().map(|(n, _)| *n).collect();
            names.sort_unstable();
            assert!(names.windows(2).all(|w| w[0] != w[1]), "{:?}", names.windows(2).find(|w| w[0] == w[1]));
        }
        for name in ["VK_AMD_buffer_marker", "VK_NV_shader_sm_builtins", "VK_NV_copy_memory_indirect", "VK_NV_mesh_shader", "VK_QCOM_fragment_density_map_offset", "VK_QCOM_image_processing", "VK_QCOM_image_processing2"] {
            assert!(extension_version(DEVICE_EXTENSIONS, name).is_some(), "{name}");
        }
        // The parts of the vendor families that need the hardware are not claimed.
        for name in ["VK_NV_ray_tracing", "VK_AMD_display_native_hdr", "VK_NVX_binary_import"] {
            assert_eq!(extension_version(DEVICE_EXTENSIONS, name), None, "{name}");
        }
    }
}
