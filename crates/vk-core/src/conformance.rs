//! What the conformance level `fast` (and `unsafe`, which includes it) leaves out of what the driver reports; see
//! `gpu::Conformance`. The extensions listed here are the ones that Twilight emulates with extra passes, rewritten draws or
//! per-draw state, and the features of those extensions and of the sparse-resource, shader-type and tensor families. At
//! `fast` none of them is listed by `vkEnumerateDeviceExtensionProperties` (so `vkCreateDevice` refuses them with
//! `VK_ERROR_EXTENSION_NOT_PRESENT`) and none of their features is reported by `vkGetPhysicalDeviceFeatures2`.
//!
//! Only things that are not part of the core version the driver reports are dropped: the line rasterization of 1.4, the
//! geometry and tessellation shaders and the YCbCr conversion stay.

use gpu::Conformance;

/// Whether the robust vertex fetches of VK_EXT_robustness2 and VK_EXT_vertex_attribute_robustness are left to what WebGPU
/// guarantees: at `unsafe` a draw whose fetches the host cannot prove in range is drawn with WebGPU's own vertex fetch, not
/// pulled (see `pipeline::robustness`). The exact checks of blocks and image lookups are made at every level.
pub fn webgpu_robustness() -> bool {
    Conformance::get().shortcuts()
}

/// The device extensions `fast` does not report.
pub const FAST_DROPPED_EXTENSIONS: &[&str] = &[
    // Fragment shading rate and density maps: a fragment of several pixels is shaded by one quad invocation (`fsr`).
    "VK_KHR_fragment_shading_rate",
    "VK_NV_fragment_shading_rate_enums",
    "VK_EXT_fragment_density_map",
    "VK_EXT_fragment_density_map2",
    "VK_EXT_fragment_density_map_offset",
    "VK_VALVE_fragment_density_map_layered",
    "VK_QCOM_fragment_density_map_offset",
    // Rasterization the hardware (WebGPU) has no control over.
    "VK_EXT_conservative_rasterization",
    "VK_EXT_post_depth_coverage",
    "VK_INTEL_conservative_rasterization",
    "VK_EXT_sample_locations",
    "VK_EXT_discard_rectangles",
    "VK_NV_viewport_swizzle",
    "VK_NV_clip_space_w_scaling",
    "VK_NV_scissor_exclusive",
    "VK_NV_fragment_coverage_to_color",
    "VK_NV_representative_fragment_test",
    "VK_EXT_blend_operation_advanced",
    "VK_EXT_custom_resolve",
    "VK_EXT_multisampled_render_to_single_sampled",
    "VK_EXT_multisampled_render_to_swapchain",
    "VK_EXT_subpass_merge_feedback",
    // Ordering inside a pixel / tile memory.
    "VK_EXT_fragment_shader_interlock",
    "VK_EXT_rasterization_order_attachment_access",
    "VK_ARM_rasterization_order_attachment_access",
    "VK_EXT_shader_tile_image",
    // Mesh and task shaders, device generated commands.
    "VK_EXT_mesh_shader",
    "VK_NV_mesh_shader",
    "VK_EXT_device_generated_commands",
    "VK_NV_device_generated_commands",
    "VK_NV_device_generated_commands_compute",
    // Vertex capture.
    "VK_EXT_transform_feedback",
    // Shader types and operations without a WGSL equivalent.
    "VK_KHR_cooperative_matrix",
    "VK_NV_cooperative_matrix",
    "VK_NV_cooperative_vector",
    "VK_EXT_cooperative_matrix_maintenance1",
    "VK_KHR_shader_bfloat16",
    "VK_EXT_shader_float8",
    "VK_EXT_shader_ocp_microscaling_types",
    "VK_EXT_shader_long_vector",
    "VK_EXT_shader_subgroup_partitioned",
    "VK_NV_shader_subgroup_partitioned",
    "VK_EXT_shader_image_atomic_int64",
    "VK_ARM_tensors",
    "VK_ARM_data_graph",
    "VK_ARM_data_graph_instruction_set_tosa",
    // Counters, decompression, placed mappings.
    "VK_KHR_performance_query",
    "VK_EXT_memory_decompression",
    "VK_NV_memory_decompression",
    "VK_EXT_map_memory_placed",
];

/// The feature members `fast` reports as false: the features of the extensions above, and the sparse resources.
const FAST_DROPPED_FEATURES: &[&str] = &[
    "sparseBinding",
    "sparseResidencyBuffer",
    "sparseResidencyImage2D",
    "sparseResidencyImage3D",
    "sparseResidency2Samples",
    "sparseResidency4Samples",
    "sparseResidency8Samples",
    "sparseResidency16Samples",
    "sparseResidencyAliased",
    "shaderResourceResidency",
    "sparseImageInt64Atomics",
    "sparseImageFloat32Atomics",
    "sparseImageFloat32AtomicAdd",
    "sparseImageFloat32AtomicMinMax",
    "pipelineFragmentShadingRate",
    "primitiveFragmentShadingRate",
    "attachmentFragmentShadingRate",
    "primitiveFragmentShadingRateMeshShader",
    "fragmentShadingRateEnums",
    "supersampleFragmentShadingRates",
    "noInvocationFragmentShadingRates",
    "fragmentDensityMap",
    "fragmentDensityMapDynamic",
    "fragmentDensityMapNonSubsampledImages",
    "fragmentDensityMapDeferred",
    "fragmentDensityMapOffset",
    "fragmentDensityMapLayered",
    "fragmentShaderSampleInterlock",
    "fragmentShaderPixelInterlock",
    "fragmentShaderShadingRateInterlock",
    "rasterizationOrderColorAttachmentAccess",
    "rasterizationOrderDepthAttachmentAccess",
    "rasterizationOrderStencilAttachmentAccess",
    "shaderTileImageColorReadAccess",
    "shaderTileImageDepthReadAccess",
    "shaderTileImageStencilReadAccess",
    "taskShader",
    "meshShader",
    "multiviewMeshShader",
    "meshShaderQueries",
    "deviceGeneratedCommands",
    "dynamicGeneratedPipelineLayout",
    "deviceGeneratedCompute",
    "deviceGeneratedComputePipelines",
    "deviceGeneratedComputeCaptureReplay",
    "transformFeedback",
    "geometryStreams",
    "cooperativeMatrix",
    "cooperativeMatrixRobustBufferAccess",
    "cooperativeMatrixProperties2",
    "cooperativeMatrixReductions",
    "cooperativeMatrixConversions",
    "cooperativeMatrixPerElementOperations",
    "cooperativeMatrixGetCoordinate",
    "cooperativeVector",
    "cooperativeVectorTraining",
    "shaderBFloat16Type",
    "shaderBFloat16DotProduct",
    "shaderBFloat16CooperativeMatrix",
    "shaderFloat8",
    "shaderFloat8CooperativeMatrix",
    "shaderFloat8UnsignedE8M0",
    "longVector",
    "shaderSubgroupPartitioned",
    "tensors",
    "tensorNonPacked",
    "shaderTensorAccess",
    "shaderStorageTensorArrayDynamicIndexing",
    "shaderStorageTensorArrayNonUniformIndexing",
    "descriptorBufferTensorDescriptors",
    "dataGraph",
    "dataGraphUpdateAfterBind",
    "dataGraphSpecializationConstants",
    "dataGraphDescriptorBuffer",
    "dataGraphShaderModule",
    "memoryDecompression",
    "memoryMapPlaced",
    "memoryMapRangePlaced",
    "memoryUnmapReserve",
    "customResolve",
    "multisampledRenderToSingleSampled",
    "subpassMergeFeedback",
    "performanceCounterQueryPools",
    "performanceCounterMultipleQueryPools",
    "representativeFragmentTest",
    "advancedBlendCoherentOperations",
    "extendedDynamicState3SampleLocationsEnable",
    "extendedDynamicState3ConservativeRasterizationMode",
    "extendedDynamicState3ExtraPrimitiveOverestimationSize",
    "extendedDynamicState3ViewportSwizzle",
    "extendedDynamicState3CoverageToColorEnable",
    "extendedDynamicState3CoverageToColorLocation",
    "extendedDynamicState3RepresentativeFragmentTestEnable",
    "extendedDynamicState3ViewportWScalingEnable",
];

/// Whether the extension is left out at the current level.
pub fn drops_extension(name: &str) -> bool {
    Conformance::get().drops_hard_extensions() && FAST_DROPPED_EXTENSIONS.contains(&name)
}

/// Whether the feature member is reported false at the current level.
pub fn drops_feature(name: &str) -> bool {
    Conformance::get().drops_hard_extensions() && FAST_DROPPED_FEATURES.contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance::DEVICE_EXTENSIONS;

    #[test]
    fn dropped_extensions_are_in_the_table_or_known_absent() {
        // A typo in the list would silently keep an extension; every name must be one the driver can list, except the few
        // that are listed by no table (kept for the day they are added).
        let absent = ["VK_INTEL_conservative_rasterization"];
        for n in FAST_DROPPED_EXTENSIONS {
            assert!(absent.contains(n) || DEVICE_EXTENSIONS.iter().any(|(e, _)| e == n), "{n}");
        }
        let mut sorted = FAST_DROPPED_EXTENSIONS.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), FAST_DROPPED_EXTENSIONS.len(), "duplicates");
    }

    #[test]
    fn full_drops_nothing() {
        // The default level of the test process.
        if Conformance::get() == Conformance::Full {
            assert!(!drops_extension("VK_EXT_mesh_shader") && !drops_feature("meshShader"));
        }
    }
}
