//! The features the device supports, by the names of the `VkPhysicalDevice*Features*` members, and the structures
//! that report and enable them (`vk_types::features` lists every feature structure with its members' offsets, so
//! one list of names serves `VkPhysicalDeviceVulkan13Features` and `VkPhysicalDeviceDynamicRenderingFeatures` alike).

use std::ffi::c_void;

use vk_types::features::{FeatureStruct, FEATURE_STRUCTS};
use vk_types::*;

use gpu::Feature;

use crate::instance::PhysicalDevice;

/// Features the emulator implements on any adapter.
const IMPLEMENTED: &[&str] = &[
    // The presentation (`wsi`): a swapchain is images the presenter takes the frames of, which the present call has read back
    // when it returns, so an id, a fence, or a wait is done by then.
    "swapchainMaintenance1",
    "presentModeFifoLatestReady",
    "presentId",
    "presentWait",
    "presentId2",
    "presentWait2",
    // The virtual display of a swapchain times the stages of a present and can hold a present for a target time
    // (`present_timing`).
    "presentTiming",
    "presentAtAbsoluteTime",
    "presentAtRelativeTime",
    // The 64-bit flag structures of the extension give the same bits as the members they replace; no further bit exists.
    "extendedFlags",
    // `VK_AMD_anti_lag` (the extension requires the feature): vkAntiLagUpdateAMD paces against a display frame, which the device has none
    // of, so it delays nothing (`api::vendor_ext`).
    "antiLag",
    // Vulkan 1.2
    "samplerMirrorClampToEdge",
    // A sampler reduction mode other than the weighted average filters by hand in the shader (min and max of the texels).
    "samplerFilterMinmax",
    // A view's minimum level of detail raises the sampler's: the lookups of such views are made by hand.
    "minLod",
    // A subpass renders its single-sampled attachments with several samples, in multisampled images of the emulation's own.
    "multisampledRenderToSingleSampled",
    // (The images of a swapchain created for it are such images.)
    "multisampledRenderToSwapchain",
    // A cube map is filtered face by face for the samplers that ask for it (the lookups of those samplers are made by hand).
    "nonSeamlessCubeMap",
    "timelineSemaphore",
    "hostQueryReset",
    "imagelessFramebuffer",
    "scalarBlockLayout",
    "uniformBufferStandardLayout",
    "separateDepthStencilLayouts",
    "shaderInputAttachmentArrayDynamicIndexing",
    "shaderUniformTexelBufferArrayDynamicIndexing",
    "shaderStorageTexelBufferArrayDynamicIndexing",
    // Vulkan 1.3
    "robustImageAccess",
    "pipelineCreationCacheControl",
    "privateData",
    "synchronization2",
    "shaderZeroInitializeWorkgroupMemory",
    "dynamicRendering",
    // Vulkan 1.4: attachments are read as input attachments within a rendering (a snapshot of them, see `Exec::plan_image_feedback`)
    // and the color attachments are written through remapped fragment output locations.
    "dynamicRenderingLocalRead",
    "maintenance4",
    // WGSL `discard` demotes the invocation to a helper; there is one invocation per subgroup, which is always full.
    "shaderDemoteToHelperInvocation",
    "shaderTerminateInvocation",
    "subgroupSizeControl",
    "computeFullSubgroups",
    "shaderIntegerDotProduct",
    // Inline uniform blocks are bytes in the descriptor set, staged into a uniform buffer for each use.
    "inlineUniformBlock",
    "descriptorBindingInlineUniformBlockUpdateAfterBind",
    // Planes are images of their own and the shader converts what it samples (see `ycbcr`).
    "samplerYcbcrConversion",
    "ycbcr2plane444Formats",
    "ycbcrImageArrays",
    "formatRgba10x6WithoutYCbCrSampler",
    // (`api::objects::subpass_merge_feedback`.)
    "subpassMergeFeedback",
    // Compression can be turned off, and is (`api::v14::uncompressed`); the swapchain's images are no different.
    "imageCompressionControl",
    "imageCompressionControlSwapchain",
    // (Provisional until the CTS says so.)
    "dynamicRenderingUnusedAttachments",
    // The offsets of a texel buffer view are 16 bytes for a uniform one (any texel the mirror copies) and the alignment of a WebGPU storage binding for a storage one (`VkPhysicalDeviceTexelBufferAlignmentProperties`).
    "texelBufferAlignment",
    // The 4444 formats are packed formats unpacked by the same code as the others (`formats`).
    "formatA4R4G4B4",
    "formatA4B4G4R4",
    // Dithering is left out, which the extension allows; WebGPU clamps the depth to [0, 1] with or without a float depth buffer.
    "legacyDithering",
    "depthClampZeroOne",
    // A vertex attribute outside its buffer is read through the pulled path with bounds checks (`robust_vertex`).
    "vertexAttributeRobustness",
    // Vulkan 1.4
    "pushDescriptor",
    "hostImageCopy",
    "pipelineRobustness",
    // Extensions of Vulkan 1.3 and 1.4 with their own feature structure
    "extendedDynamicState",
    "extendedDynamicState2",
    "shaderObject",
    "extendedDynamicState3TessellationDomainOrigin",
    // WGSL's subgroups reconverge as the GPU's compiler pleases: a module with `MaximallyReconvergesKHR` is emitted predicated (the
    // control flow the same for the whole subgroup, the inactive invocations left out of the operations: gl_shader's
    // `spirv::frontend::predicated`), as it is on emulated subgroups.
    "shaderMaximalReconvergence",
    // The parser expands the replicated composite instructions into the plain ones.
    "shaderReplicatedComposites",
    // OpFmaKHR is translated as the Fma of GLSL.std.450 (WGSL `fma`, the emulated double one for 64 bits).
    // OpGroupNonUniformQuadAllKHR/AnyKHR read the quad's bits of the subgroup ballots; the execution modes are accepted.
    "shaderQuadControl",
    // The split barrier is a control barrier where it is waited for (the arrive is dropped by the parser).
    "shaderSplitBarrier",
    "shaderModuleIdentifier",
    "reportAddressBinding",
    "imageTilingControl",
    // (Every image asks for 256 bytes whatever the request: `supportedImageAlignmentMask` names that one alignment.)
    "imageAlignmentControl",
    "linearColorAttachment",
    "shaderFmaFloat16",
    "shaderFmaFloat32",
    "shaderFmaFloat64",
    // The extended instruction sets the translator reads are all accepted with or without the relaxed rules.
    "shaderRelaxedExtendedInstruction",
    "shaderSubgroupUniformControlFlow",
    // The vertex stage maps a depth from -w..w to 0..w (`vk_biased_z`).
    "depthClipControl",
    "depthClampControl",
    "image2DViewOf3D",
    "sampler2DViewOf3D",
    "imageSlicedViewOf3D",
    "shaderSubgroupClock",
    "shaderDeviceClock",
    "decodeModeSharedExponent",
    "extendedDynamicState3DepthClipNegativeOneToOne",
    "extendedDynamicState3RasterizationSamples",
    "extendedDynamicState3SampleMask",
    "extendedDynamicState3AlphaToCoverageEnable",
    "extendedDynamicState3AlphaToOneEnable",
    "extendedDynamicState3CoverageToColorEnable",
    "extendedDynamicState3CoverageToColorLocation",
    "extendedDynamicState3ColorBlendEnable",
    "extendedDynamicState3ColorBlendEquation",
    "extendedDynamicState3ColorWriteMask",
    "vertexInputDynamicState",
    // A vertex input of another scalar type than its format's, and attributes WebGPU's fetch cannot place, are pulled.
    "legacyVertexAttributes",
    // Device addresses are offsets into one storage buffer the buffers with an address are copied into around each draw
    // and dispatch that uses them (see `bda_gpu`).
    "bufferDeviceAddress",
    "bufferDeviceAddressCaptureReplay",
    // A device group is one WebGPU device: an address means the same memory on all of its physical devices.
    "bufferDeviceAddressMultiDevice",
    "deviceAddressCommands",
    // The constant is counted in the step of the format (WebGPU's own), of 24-bit unorm or one, rescaled to the texture's
    // step; an exact bias, and the float representation, are added to the depth by the vertex stage (`formats::bias_plan`),
    // a float depth buffer's step being found there from the depth.
    "depthBiasControl",
    "leastRepresentableValueForceUnormRepresentation",
    "floatRepresentation",
    "depthBiasExact",
    // Workgroup variables of explicit layout are views of one raw word array (the 8 and 16-bit accesses are masks of its words).
    "workgroupMemoryExplicitLayout",
    "workgroupMemoryExplicitLayoutScalarBlockLayout",
    "workgroupMemoryExplicitLayout8BitAccess",
    "workgroupMemoryExplicitLayout16BitAccess",
    "indirectMemoryCopy",
    "indirectMemoryToImageCopy",
    "colorWriteEnable",
    "maintenance5",
    "maintenance6",
    "maintenance7",
    "maintenance8",
    "maintenance9",
    "maintenance10",
    "maintenance11",
    // Non-uniform indexes into push constants are the shader's own arrays; a blit or resolve of one aspect moves that aspect's plane; the
    // queues have one priority whether or not it is given; the input attachment limit is what `maxInputAttachmentIndex` says.
    "maintenance12",
    // A secondary command buffer is a list the replay runs: it may execute others, inside a render pass too.
    "nestedCommandBuffer",
    "nestedCommandBufferRendering",
    "nestedCommandBufferSimultaneousUse",
    // Custom border colors fill the border color of the sampler state record; the view's swizzle applies to it.
    "customBorderColors",
    "customBorderColorWithoutFormat",
    "borderColorSwizzle",
    "borderColorSwizzleFromImage",
    "multiDraw",
    // Polygon mode LINE and POINT draw the edges and corners of triangles in a pulled vertex stage.
    "fillModeNonSolid",
    "extendedDynamicState3PolygonMode",
    // Instance divisors and a last provoking vertex are drawn by a pulled vertex stage.
    "vertexAttributeInstanceRateDivisor",
    "vertexAttributeInstanceRateZeroDivisor",
    "provokingVertexLast",
    "transformFeedbackPreservesProvokingVertex",
    "extendedDynamicState3ProvokingVertexMode",
    // The depth bounds test discards the fragments whose stored depth is out of bounds, from a copy of the depth attachment taken
    // before the draw; logical operations and the advanced blend operations of VK_EXT_blend_operation_advanced replace the
    // fragment's color by the operation on it and a copy of the color attachment (see `vk_shader::dst`).
    "depthBounds",
    "logicOp",
    // A pipeline that writes storage buffers of a device with sparse buffers is made again to test every access against the memory
    // bound to the buffer (see `pipeline::Variant`).
    "sparseResidencyBuffer",
    "extendedDynamicState2LogicOp",
    "extendedDynamicState3LogicOpEnable",
    "extendedDynamicState3ColorBlendAdvanced",
    // The state those dynamic commands set is read by the draws (`exec/pulled.rs`, `exec/geometry.rs`, the tessellation build).
    "extendedDynamicState2PatchControlPoints",
    "extendedDynamicState3SampleLocationsEnable",
    "extendedDynamicState3LineRasterizationMode",
    "extendedDynamicState3LineStippleEnable",
    "extendedDynamicState3RasterizationStream",
    // A pulled vertex stage encloses the triangles of a conservatively rasterized draw, the fragment stage tests its pixel against them.
    "extendedDynamicState3ConservativeRasterizationMode",
    "extendedDynamicState3ExtraPrimitiveOverestimationSize",
    "extendedDynamicState3ViewportSwizzle",
    "extendedDynamicState3ViewportWScalingEnable",
    // (The representative fragment test only allows the hardware to drop fragments: the draw keeps them all.)
    "extendedDynamicState3RepresentativeFragmentTestEnable",
    // BaseVertex, BaseInstance and DrawIndex are read from the state buffer's header.
    "shaderDrawParameters",
    // A count in a buffer written by the GPU clamps the draws in a compute pass; a host-written one is read at submit.
    "drawIndirectCount",
    // Primitive restart of lists, fans and strips with adjacency rewrites the indices on the host; bytes are widened there.
    "primitiveTopologyListRestart",
    "indexTypeUint8",
    "primitiveTopologyPatchListRestart",
    "primitiveRestartIndex",
    "conditionalRendering",
    // The vertex shader (or the evaluation shader) runs again as a compute pass over the primitives of a draw to capture
    // its outputs; the primitives are counted on the host.
    "transformFeedback",
    "primitivesGeneratedQuery",
    "primitivesGeneratedQueryWithRasterizerDiscard",
    // A geometry shader's primitives of streams 1 to 3 are index lists beside the one it rasterizes; a prefix pass counts them.
    "geometryStreams",
    "primitivesGeneratedQueryWithNonZeroStreams",
    // A draw that samples an attachment of its own subpass reads a copy of it (see `Exec::plan_image_feedback`).
    "attachmentFeedbackLoopLayout",
    "attachmentFeedbackLoopDynamicState",
    // Image layouts change nothing here: every layout reads and writes the same texture.
    "unifiedImageLayouts",
    // Each view of a multiview subpass is a draw to the layer of its number; a draw whose geometry or tessellation
    // shaders read the view index runs them once per view too.
    "multiview",
    "multiviewGeometryShader",
    "multiviewTessellationShader",
    "inheritedConditionalRendering",
    // Protected resources bind to a memory type of their own and a family flags its queues protected; nothing else
    // changes (the memory is as readable as any other, which the properties' protectedNoFault = false permits).
    "protectedMemory",
    "pipelineProtectedAccess",
    // SPV_KHR_expect_assume: the expected value is a hint, the assumption is dropped. FloatControls2 only adds
    // fast-math permissions and a default for the flags (WGSL's arithmetic follows neither more than it must).
    "shaderExpectAssume",
    // `VK_AMD_shader_early_and_late_fragment_tests`: the early test of the shader's invocation is made in its module (see `pipeline::Early`).
    "shaderEarlyAndLateFragmentTests",
    // Bresenham lines are quads (parallelograms the width along the minor axis, ends by the diamond-exit rule) that the
    // pulled vertex stage makes of the segments, rectangular lines the rectangles of the width around them; the default
    // mode is the underlying rasterizer's own lines. The stipple of both is a counter the quad carries to the fragment stage.
    "bresenhamLines",
    "rectangularLines",
    "stippledBresenhamLines",
    "stippledRectangularLines",
    // Smooth lines are rectangles 0.75 pixel larger on every side, with the pixel's coverage by the line's rectangle
    // multiplying the fragment's alpha (a stipple is box filtered along the line).
    "smoothLines",
    "stippledSmoothLines",
    "globalPriorityQuery",
    "shaderFloatControls2",
    // Libraries keep their parts; the pipeline that links them is made from the parts together.
    "graphicsPipelineLibrary",
    // The ASTC HDR and 3D block formats are decoded on the CPU like the other compressed ones (see `blocks`).
    "textureCompressionASTC_HDR",
    "textureCompressionASTC_3D",
    // A cooperative matrix is held whole by each invocation of a subgroup (gl-shader `coopmat`); a load or a store out of
    // the bounds of a buffer is as robust as any other access.
    "cooperativeMatrix",
    "fragmentShaderBarycentric",
    // The invocations of a quad (2x2 in local x / y, or 4 consecutive local indices) exchange their values through workgroup memory
    // (gl-shader `compute_derivative_of`): derivatives, implicit levels of detail and quad operations of compute shaders.
    "computeDerivativeGroupQuads",
    "computeDerivativeGroupLinear",
    "shaderUniformBufferUnsizedArray",
    "cooperativeMatrixRobustBufferAccess",
    // Reductions, conversions between uses, functions applied per component and coordinates of a component are loops over
    // the whole matrix each invocation holds; the flexible sizes are any multiple the properties give.
    "cooperativeMatrixProperties2",
    "cooperativeMatrixReductions",
    "cooperativeMatrixConversions",
    "cooperativeMatrixPerElementOperations",
    "cooperativeMatrixGetCoordinate",
    // 8/16-bit integers and half floats are 32-bit values wrapped or rounded after every instruction (gl-shader
    // `narrow`); blocks holding them are raw word arrays (`raw`).
    "shaderInt8",
    // Memory-model decorations (NonPrivatePointer, Make*Visible, scopes) are accepted; accesses are as ordered as WGSL atomics.
    "vulkanMemoryModel",
    "vulkanMemoryModelDeviceScope",
    // Availability and visibility operations of the shaders are ordered accesses and fences (`orders_memory` of the frontend), which do
    // not stop at what one instruction names: a chain of them makes a write visible as the first makes it available.
    "vulkanMemoryModelAvailabilityVisibilityChains",
    // Pointers selected at run time into storage buffers or workgroup variables are encoded slot + byte offset (gl-shader `varptr`).
    "variablePointersStorageBuffer",
    "variablePointers",
    // An untyped pointer is a raw byte offset like a variable pointer; the accesses say what they transfer (gl-shader `untyped`).
    "shaderUntypedPointers",
    // An array of constant data (`OpConstantDataKHR`) is a constant composite, a specialization replaces all of its bytes (gl-shader `constant data`).
    "shaderConstantData",
    // An abort stores its message in the fault buffer of the device and stops the invocation; the device is then lost (`abort_gpu`).
    "shaderAbort",
    // The commands of a sequence a buffer holds are read when the submission reaches them and run as the ordinary commands they stand for
    // (`dgc`); the pipeline layout of a layout is not needed to run them.
    "deviceGeneratedCommands",
    "dynamicGeneratedPipelineLayout",
    // The compute pipelines the sequences bind are named by addresses, which an application may capture and replay (`dgc_nv`).
    "deviceGeneratedCompute",
    "deviceGeneratedComputePipelines",
    "deviceGeneratedComputeCaptureReplay",
    // A fragment shader reads the attachments at its own pixel from copies the draw takes before it (`Exec::snapshot_tiles`).
    "shaderTileImageColorReadAccess",
    "shaderTileImageDepthReadAccess",
    "shaderTileImageStencilReadAccess",
    // A fragment shader that reads (as input attachments) the attachments it writes sees the writes of the primitives before it in
    // the draw: the draw is made one primitive at a time (`Exec::serial_cut`).
    "rasterizationOrderColorAttachmentAccess",
    "rasterizationOrderDepthAttachmentAccess",
    "rasterizationOrderStencilAttachmentAccess",
    // A critical section (`OpBeginInvocationInterlockEXT` .. `OpEndInvocationInterlockEXT`) is exclusive and, for the ordered modes, in
    // primitive order because the draw is made one primitive at a time (`Exec::serial_cut`); the samples of a pixel are drawn one pass
    // each.
    // (Not `fragmentShaderShadingRateInterlock`: a coarse fragment of a primitive the clipper splits, as the near plane splits the
    // quad of the CTS, is shaded by the two pieces at once, and the sections of the two race.)
    "fragmentShaderSampleInterlock",
    "fragmentShaderPixelInterlock",
    // A pipeline that asks for 64-bit indexing (the pipeline or shader flag, or the module's execution mode) indexes its storage
    // buffers in 64 bits, and each storage binding is spread over windows of WebGPU bindings (see `windows`), so a range may be larger
    // than a WebGPU binding. (Modules with variable or untyped pointers, cooperative vectors or raw access chains, the pipelines of
    // descriptor buffers and heaps, dynamic storage buffers, and the device addresses keep 32-bit offsets.)
    "shader64BitIndexing",
    // Subgroup operations on 8/16/64-bit integers and half and double floats.
    "shaderSubgroupExtendedTypes",
    "shaderFloat16",
    // The stage before the rasterizer writes the layer and the viewport index of its primitives: the draw is repeated for each,
    // and the primitives that went to the others are moved out of the clip volume.
    "shaderOutputLayer",
    "shaderOutputViewportIndex",
    // bfloat16 and the two float8 formats are `f32`s rounded to the format (gl-shader `narrow`).
    "shaderBFloat16Type",
    "shaderBFloat16DotProduct",
    "shaderBFloat16CooperativeMatrix",
    "shaderFloat8",
    "shaderFloat8CooperativeMatrix",
    // The microscaling formats are kept as the integers that hold their bits (gl-shader `mx`).
    "shaderFloat4",
    "shaderFloat6",
    "shaderFloat8UnsignedE8M0",
    "shaderMXInt8",
    "storageBuffer16BitAccess",
    "uniformAndStorageBuffer16BitAccess",
    "storagePushConstant16",
    "storageInputOutput16",
    "storageBuffer8BitAccess",
    "uniformAndStorageBuffer8BitAccess",
    "storagePushConstant8",
    // Descriptor indexing: a set is data read when the commands run (so a binding may be updated after it is bound or while
    // pending), an array element is a binding of its own that a switch selects, an unbounded array is as long as the
    // layout's binding (sized by `vk_shader::size_runtime_descriptor_arrays`), and a descriptor never written is a null
    // one. `descriptorIndexing` itself is not claimed: it asks for the 500000-descriptor limits of hardware that binds
    // resources by address, which WebGPU's binding counts cannot reach.
    "shaderUniformBufferArrayNonUniformIndexing",
    "shaderSampledImageArrayNonUniformIndexing",
    "shaderStorageBufferArrayNonUniformIndexing",
    "shaderStorageImageArrayNonUniformIndexing",
    "shaderInputAttachmentArrayNonUniformIndexing",
    "shaderUniformTexelBufferArrayNonUniformIndexing",
    "shaderStorageTexelBufferArrayNonUniformIndexing",
    "descriptorBindingUniformBufferUpdateAfterBind",
    "descriptorBindingSampledImageUpdateAfterBind",
    "descriptorBindingStorageImageUpdateAfterBind",
    "descriptorBindingStorageBufferUpdateAfterBind",
    "descriptorBindingUniformTexelBufferUpdateAfterBind",
    "descriptorBindingStorageTexelBufferUpdateAfterBind",
    "descriptorBindingUpdateUnusedWhilePending",
    "descriptorBindingPartiallyBound",
    "descriptorBindingVariableDescriptorCount",
    "runtimeDescriptorArray",
    // A MinLod image operand clamps the level of detail (gl-shader's `textureClampARB` lookups).
    "shaderResourceMinLod",
    // A mutable binding holds whatever descriptor is written to it (the sets are plain data; the pipeline's groups follow the shaders).
    "mutableDescriptorType",
    // 32-bit float atomics on buffers, shared memory and images are compare-exchange loops on the bits of the word (gl-shader
    // `emit_float_atomic`; the images' are the buffer mirrors of the integer ones). No WGSL atomic is wider than 32 bits, and a
    // half float sits in a word of two.
    "shaderBufferFloat32Atomics",
    "shaderBufferFloat32AtomicAdd",
    "shaderBufferFloat32AtomicMinMax",
    "shaderSharedFloat32Atomics",
    "shaderSharedFloat32AtomicAdd",
    "shaderSharedFloat32AtomicMinMax",
    "shaderImageFloat32Atomics",
    "shaderImageFloat32AtomicAdd",
    "shaderImageFloat32AtomicMinMax",
    // 64-bit atomics on buffers and shared memory (integers, and doubles through the software double): WebGPU has none, so the
    // two atomic words of the value are read and written by the invocation that holds a lock (gl-shader `emit_atomic64`, the
    // lock is `lock_gpu`).
    "shaderBufferInt64Atomics",
    "shaderSharedInt64Atomics",
    "shaderBufferFloat64Atomics",
    "shaderBufferFloat64AtomicAdd",
    "shaderBufferFloat64AtomicMinMax",
    "shaderSharedFloat64Atomics",
    "shaderSharedFloat64AtomicAdd",
    "shaderSharedFloat64AtomicMinMax",
    // The same on the images of 64-bit integers (`R64_UINT`, `R64_SINT`, which are two 32-bit channels of a texture; the
    // atomic operations run on a copy of the texels, as those of the 32-bit images do). The copy is of the whole image, so a
    // sparse one needs nothing more: its atomic operations run the same way (and the reads of a texel with no memory are told apart
    // by the residency code the sparse read gives).
    "shaderImageInt64Atomics",
    "sparseImageInt64Atomics",
    "sparseImageFloat32Atomics",
    "sparseImageFloat32AtomicAdd",
    "sparseImageFloat32AtomicMinMax",
    // 16-bit float atomics on buffers and shared memory (VK_EXT_shader_atomic_float2): compare-exchange loops on the 16 bits
    // of the word that holds the half.
    "shaderBufferFloat16Atomics",
    "shaderBufferFloat16AtomicAdd",
    "shaderBufferFloat16AtomicMinMax",
    "shaderSharedFloat16Atomics",
    "shaderSharedFloat16AtomicAdd",
    "shaderSharedFloat16AtomicMinMax",
    // Vectors of one component and of more than four (SPV_EXT_long_vector): arrays of the component in the shader, up to
    // the 1024 components `maxVectorComponents` reports, the least the specification allows.
    "longVector",
    // Cooperative vectors (VK_NV_cooperative_vector): arrays of the components in the shader, the matrix read from the bytes of
    // its buffer; the training operations add to the matrix with compare-exchange loops.
    "cooperativeVector",
    "shaderRawAccessChains",
    "shaderFloat16VectorAtomics",
    "cooperativeVectorTraining",
    // Tensors (VK_ARM_tensors): a tensor is a buffer of its own with a shape in the state record of its descriptor; the shaders address
    // the elements as bytes, so a tensor can be packed or have any strides.
    "tensors",
    "tensorNonPacked",
    "shaderTensorAccess",
    "shaderStorageTensorArrayDynamicIndexing",
    "shaderStorageTensorArrayNonUniformIndexing",
    // Data graphs (VK_ARM_data_graph): TOSA graphs run on tensors by the host (`datagraph`).
    "dataGraph",
    "dataGraphUpdateAfterBind",
    "dataGraphSpecializationConstants",
    "dataGraphDescriptorBuffer",
    "dataGraphShaderModule",
    // Tensor descriptors written to a descriptor buffer (`descbuf`; 64 bytes).
    "descriptorBufferTensorDescriptors",
    // Image processing (VK_QCOM_image_processing, _2): weight image sampling, box filter sampling and block matching (the window and the
    // gather ones too), the loops over the texels of the shader (see `image_processing`).
    "textureSampleWeighted",
    "textureBoxFilter",
    "textureBlockMatch",
    "textureBlockMatch2",
    // Push constant banks (VK_NV_push_constant_bank): the banks after the first are regions of the state buffer after its sampler
    // state records, `vkCmdPushConstants2` and `vkCmdPushDataEXT` write the bank `VkPushConstantBankInfoNV` names.
    "pushConstantBank",
    // Multiview with a viewport and a render area for each view (VK_QCOM_multiview_per_view_viewports, _render_areas): the draw
    // takes the viewport and the scissor numbered like the view, the pass loads, clears, stores and resolves the area of each view.
    "multiviewPerViewViewports",
    "multiviewPerViewRenderAreas",
    // Vendor extensions (see the extension table): the representative fragment test is a hint every fragment may ignore, the
    // line rasterization is the exact one, and dedicated allocations may be aliased as any other memory.
    "representativeFragmentTest",
    // The exclusive scissor of a viewport is a rectangle the fragment shader discards the fragments inside of.
    "exclusiveScissor",
    // Secondary command buffers are replayed in the execution state of their primary (see the extension table).
    "inheritedViewportScissor2D",
    "commandBufferInheritance",
    "diagnosticsConfig",
    "relaxedLineRasterization",
    "dedicatedAllocationImageAliasing",
    "shaderSMBuiltins",
    "indirectCopy",
    "deviceCoherentMemory",
    // A pool that may be overallocated never runs out (`DescriptorPool::allocate`).
    "descriptorPoolOverallocation",
    // Out-of-range accesses of buffers, images and vertex attributes read zeros and write nothing; null descriptors are
    // empty resources (the shaders check the range of every binding in the state buffer).
    "robustBufferAccess2",
    "robustImageAccess2",
    "nullDescriptor",
    // Pipelines keep a record of their stages (`pipeline_ext`): the identifier, the executables and the binaries read it.
    "pipelinePropertiesIdentifier",
    "pipelineExecutableInfo",
    "pipelineBinaries",
    // A lost device reports its loss (`deviceFault`) and a vendor binary that is the header of the device
    // (`misc_ext::fault_vendor_binary`); WebGPU gives no addresses or vendor codes, and nothing the device does is masked,
    // so the masked-fault reports of the KHR extension are not offered.
    "deviceFault",
    "deviceFaultVendorBinary",
    // The priority is kept and used by `vkSetDeviceMemoryPriorityEXT`; no memory is ever paged out, so it changes nothing.
    "memoryPriority",
    "pageableDeviceLocalMemory",
    "deviceMemoryReport",
    // Device memory is fresh when it is allocated: resources are made at bind and the host shadow starts zeroed.
    "zeroInitializeDeviceMemory",
    // The descriptors of a set can be written to a buffer and the set read from it when a draw or a dispatch runs (`descbuf`); the
    // objects' numbers are what their capture data holds, and the layouts of the images are not looked at.
    "descriptorBuffer",
    "descriptorBufferCaptureReplay",
    "descriptorBufferImageLayoutIgnored",
    "descriptorBufferPushDescriptors",
    "descriptorHeap",
    "descriptorHeapCaptureReplay",
    // The counters are the driver's own (`perf_query`), all counted in one pass; several pools can count at once.
    "memoryDecompression",
    "shaderStorageImageMultisample",
    "customResolve",
    // Task and mesh shaders (`mesh`; the NV structure has the first two), with a view for each
    // draw of the multiview, and queries of the primitives they make and the invocations of the stages.
    "taskShader",
    "meshShader",
    "multiviewMeshShader",
    "meshShaderQueries",
    "performanceCounterQueryPools",
    "performanceCounterMultipleQueryPools",
    // The frame boundary structure is a hint for capture tools; nothing reads it.
    "frameBoundary",
    // A queue keeps nothing of its own: submissions go through the device's stream under its lock.
    "internallySynchronizedQueues",
];

/// Whether the device supports the feature `name` (a member of a `VkPhysicalDevice*Features*` structure).
pub fn supported(pd: &PhysicalDevice, name: &str) -> bool {
    if crate::conformance::drops_feature(name) {
        return false;
    }
    match name {
        // Unclipped depth is WebGPU's `depth-clip-control`.
        "depthClipEnable" | "extendedDynamicState3DepthClampEnable" | "extendedDynamicState3DepthClipEnable" => true,
        // The subgroup operations are WGSL's. A dynamic broadcast index is a shuffle, a rotation a shuffle by a computed lane.
        // (Without WGSL's subgroups a subgroup is one invocation, and they are its value.)
        "subgroupBroadcastDynamicId" | "shaderSubgroupRotate" | "shaderSubgroupRotateClustered" => true,
        // A fragment of several pixels is shaded by one invocation of its quad, which takes the quad operations of WGSL, or the fine
        // derivatives where the device has no subgroups (`fsr`).
        "pipelineFragmentShadingRate" | "primitiveFragmentShadingRate" | "primitiveFragmentShadingRateMeshShader" | "attachmentFragmentShadingRate" | "fragmentShadingRateEnums" => true,
        // ... and so is a fragment of the area a density map states (read from the map, a texture of the draw: `fsr::density_words`).
        "fragmentDensityMap" | "fragmentDensityMapDynamic" | "fragmentDensityMapNonSubsampledImages" | "fragmentDensityMapDeferred" | "fragmentDensityMapOffset" | "fragmentDensityMapLayered" => true,
        // The memory's pages are put at the address the application reserved (`memory::placed`); a range of an allocation cannot be
        // (`memoryMapRangePlaced` stays off).
        "memoryMapPlaced" | "memoryUnmapReserve" => crate::memory::PLACED_MAPPING,
        // The partition is the ballot of the invocations whose value is equal, built from the subgroup's own operations.
        "shaderSubgroupPartitioned" => true,
        // (The arrays no WebGPU binding holds are read by hand: `crate::bindless`, the arena and the pooled images and tensors.)
        "descriptorIndexing" | "descriptorBindingStorageTensorUpdateAfterBind" => true,
        _ => IMPLEMENTED.contains(&name),
    }
}

fn find_struct(stype: VkStructureType) -> Option<&'static FeatureStruct> {
    FEATURE_STRUCTS.iter().find(|s| s.stype == stype)
}

/// Overwrites the feature structure `p` with the device's support (all `VkBool32` members). `false` when `p` is not
/// a feature structure the emulator knows.
///
/// # Safety
/// `p` must start a structure of the type its `sType` names, valid for writes.
pub unsafe fn fill(pd: &PhysicalDevice, p: *mut VkBaseOutStructure) -> bool {
    // SAFETY: per the contract above.
    unsafe {
        let Some(s) = find_struct((*p).sType) else { return false };
        // (The NVIDIA cooperative matrix 2 structure shares member names with the KHR and EXT ones but belongs to an extension that
        // is not offered: nothing in it is supported.)
        let vendor = s.stype == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
        for &(name, offset) in s.fields {
            ((p as *mut u8).add(offset) as *mut VkBool32).write((!vendor && supported(pd, name)) as VkBool32);
        }
        true
    }
}

/// The names of the features a `vkCreateDevice` chain enables.
///
/// # Safety
/// `chain` must be a valid `pNext` chain.
pub unsafe fn enabled_in(chain: *const c_void) -> gpu::FxHashSet<&'static str> {
    let mut out = gpu::FxHashSet::default();
    // SAFETY: per the contract above.
    unsafe {
        for n in crate::util::chain(chain) {
            let Some(s) = find_struct(n.sType) else { continue };
            for &(name, offset) in s.fields {
                if ((n as *const VkBaseInStructure as *const u8).add(offset) as *const VkBool32).read() != 0 {
                    out.insert(name);
                }
            }
        }
    }
    out
}
