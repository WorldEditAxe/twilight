//! Vulkan-environment SPIR-V to WGSL, over `gl-shader`'s SPIR-V frontend.
//!
//! [`analyze`] reports what an entry point uses (so the engine can build WebGPU bind group layouts and the vertex
//! and fragment interfaces); [`generate`] produces the complete WGSL module for a stage, with every descriptor
//! placed at the WebGPU `@group/@binding` the engine chose ([`BindingMap`]), push constants and the Y-flip state read
//! from the state buffer, and the entry point renamed to `vk_main`.

use std::fmt;

mod analyze;
mod device_index;
mod dst;
mod fsr;
mod geometry;
mod link;
mod heap_bindings;
mod memo;
mod mesh;
mod mutable_bindings;
mod prerast;
mod pulled;
mod runtime_arrays;
mod storage_formats;
mod spirv;
pub mod ycbcr;
pub mod restart_list;

pub use analyze::{analyze, analyze_heap, analyze_specialized};
pub use device_index::view_index_as_device_index;
pub use dst::*;
pub use gl_shader::translator::{tile_var, TileTarget};
/// The size of the subgroups a device without WGSL's emulates (`gl_shader::subgroup_emu`).
pub use gl_shader::subgroup_emu::SIZE as EMULATED_SUBGROUP_SIZE;
/// The workgroup memory the emulated subgroups take in a workgroup of so many invocations.
pub use gl_shader::subgroup_emu::workgroup_bytes as emulated_subgroup_workgroup_bytes;
/// The graph modules of `VK_ARM_data_graph` (SPV_ARM_graph with the TOSA instruction set), read into plain data.
pub use gl_shader::spirv::frontend::calls_atomics::RAW_SPACE;
pub use gl_shader::spirv::frontend::graph as spirv_graph;
/// The bindings (in set 0) of the images and samplers a module reaches at constant offsets of the descriptor heaps, plus the offset.
pub use gl_shader::spirv::frontend::heap::{NATIVE_OFFSET_MASK, NATIVE_RESOURCE_BINDING, NATIVE_SAMPLER_BINDING};
pub use geometry::*;
pub use mesh::*;
pub use link::{generate, plain_variant, round_depth_module, soft_depth_module};
pub use prerast::*;
pub use pulled::*;
pub use heap_bindings::{
    collapse_descriptor_arrays, heap_variables, retarget_bindings, HeapVariable, RESOURCE_COMBINED_SAMPLED_IMAGE, RESOURCE_READ_ONLY_IMAGE, RESOURCE_READ_ONLY_STORAGE_BUFFER, RESOURCE_READ_WRITE_IMAGE,
    RESOURCE_READ_WRITE_STORAGE_BUFFER, RESOURCE_SAMPLED_IMAGE, RESOURCE_SAMPLER, RESOURCE_UNIFORM_BUFFER,
};
pub use mutable_bindings::{real_binding, tag_mutable_bindings, TAG_SHIFT};
pub use storage_formats::{retype_storage_images, spirv_image_format};
pub use runtime_arrays::{indexes_64bit, needs_buffer_range, size_runtime_descriptor_arrays, uses_raw_access_chains, wide_compatible};
pub use spirv::{set_storage_tiers, set_subgroups, set_uniformity_opt_out};

/// Binding number of the push constant / state buffer in the group the engine picks.
pub const VK_STATE_BINDING: u32 = 999;
/// `maxSamplerLodBias`.
pub const MAX_SAMPLER_LOD_BIAS: f32 = gl_shader::builtins::VK_MAX_SAMPLER_LOD_BIAS;
/// The binding of the device address arena (`PhysicalStorageBuffer` pointers), in the same group as the state buffer.
pub const VK_ARENA_BINDING: u32 = 998;
/// The bindings of the windows of the arena after the first (see [`BindingMap::bda_windows`]).
pub const VK_ARENA_MORE_BINDING: u32 = 980;
/// The binding of the fault buffer of the device (`OpAbortKHR` messages), in the same group as the state buffer.
pub const VK_ABORT_BINDING: u32 = 997;
/// The binding of the locks of the 64-bit atomic operations (`VK_LOCK_SLOTS` words of `atomic<u32>`, each zero while free: WebGPU has no
/// 64-bit atomics), in the same group as the state buffer.
pub const VK_LOCKS_BINDING: u32 = 995;
/// The binding of the workgroup memory of a compute shader with more of it than the adapter gives a workgroup.
pub const VK_WORKGROUP_BINDING: u32 = 993;
/// The number of locks (a power of two) the 64-bit atomic operations choose from by the address of their location.
pub const VK_LOCK_SLOTS: u32 = 1024;
/// The binding of the constant pool of a stage (the words of its long constant arrays: `vk_kc`, read-only storage), in the same group as
/// the state buffer: `VK_CONSTS_BINDING` and the stage's number (each stage has a pool of its own).
pub const VK_CONSTS_BINDING: u32 = 960;
/// The binding of the constant pool of the stage (see [`VK_CONSTS_BINDING`]).
pub fn consts_binding(stage: Stage) -> u32 {
    VK_CONSTS_BINDING + stage as u32
}
/// The binding of the draw block (in the state buffer's group, read-only storage with a dynamic offset of its own): the words of the
/// state that change from one draw to the next, apart from the rest of the state buffer so that a draw writes them alone (see
/// [`BindingMap::vk_draw`]). `struct VkDraw { base_vertex: i32, base_instance: u32, draw_id: u32, pad: u32, pc: <push constants> }`:
/// the draw parameters ([`DRAW_HEADER_BYTES`]), then the push constants of bank 0 (as many bytes as the pipeline's stages read).
pub const VK_DRAW_BINDING: u32 = 994;
/// Bytes of the draw block ahead of its push constants.
pub const DRAW_HEADER_BYTES: u32 = 16;
/// Bytes of push constants at the start of the state buffer.
pub const PUSH_CONSTANT_BYTES: u32 = 256;
/// Byte offset of `y_flip: f32` in the state buffer.
pub const Y_FLIP_OFFSET: u32 = PUSH_CONSTANT_BYTES;
/// Byte offset of `vp_scale: vec2<f32>` and `vp_bias: vec2<f32>`: the transform from the Vulkan viewport to the part of
/// it that lies inside the attachment (WebGPU keeps its viewport inside the attachment).
pub const VIEWPORT_XFORM_OFFSET: u32 = PUSH_CONSTANT_BYTES + 16;
/// Byte offset of `layer: i32` and `viewport: i32` in the state buffer: the layer of the attachments and the viewport
/// the draw renders to (what a fragment shader reads as `gl_Layer` and `gl_ViewportIndex`; a geometry shader's
/// primitives of other layers and viewports are dropped from the draw).
pub const TARGET_OFFSET: u32 = PUSH_CONSTANT_BYTES + 32;
/// Byte offset of `line_width: f32` (the rasterization state's width of the lines the draw makes).
pub const LINE_WIDTH_OFFSET: u32 = PUSH_CONSTANT_BYTES + 40;
/// Byte offset of `frag: u32` (the fragment flags below).
pub const FRAGMENT_FLAGS_OFFSET: u32 = PUSH_CONSTANT_BYTES + 44;
/// Fragment flags: the draw has alpha-to-coverage on (a shader that writes `gl_SampleMask` applies it itself: WebGPU
/// rejects the pipeline state next to a sample mask output).
pub const FRAGMENT_ALPHA_TO_COVERAGE: u32 = 1;
/// Fragment flags: the draw has alpha-to-one on (WebGPU has no such state: the shader replaces the alpha).
pub const FRAGMENT_ALPHA_TO_ONE: u32 = 2;
/// Fragment flags: the depth attachment is a ranged float depth (`VK_EXT_depth_range_unrestricted`): the shader stores the depth it
/// exports in the range of the attachment (see [`DEPTH_STORE_OFFSET`]).
pub const FRAGMENT_DEPTH_RANGED: u32 = 4;
/// Fragment flags: the draw has coverage-to-color on (`VK_NV_fragment_coverage_to_color`): the shader replaces the color output at
/// the location held in the four bits from [`FRAGMENT_COVERAGE_LOCATION_SHIFT`] with the mask of the samples the fragment covers.
pub const FRAGMENT_COVERAGE_TO_COLOR: u32 = 8;
/// Fragment flags: the location of the color output coverage-to-color replaces is held in the four bits from here.
pub const FRAGMENT_COVERAGE_LOCATION_SHIFT: u32 = 4;
/// Fragment flags: the draw's sample count is held in the bits from here.
pub const FRAGMENT_SAMPLES_SHIFT: u32 = 8;
/// Fragment flags: the sample the draw is made for (a multisampled image is drawn one sample at a time) is held in the
/// bits from here.
pub const FRAGMENT_SAMPLE_INDEX_SHIFT: u32 = 16;
/// Fragment flags: the draw is a step of a stencil update by the stencil reference the fragment shader exports (WebGPU has a
/// reference for the draw only): the fragments whose reference has the value of bit `FRAGMENT_STENCIL_VALUE` at the bit
/// number held in the three bits from `FRAGMENT_STENCIL_BIT_SHIFT` are kept, the others discarded.
pub const FRAGMENT_STENCIL_STEP: u32 = 1 << 28;
pub const FRAGMENT_STENCIL_BIT_SHIFT: u32 = 24;
pub const FRAGMENT_STENCIL_VALUE: u32 = 1 << 27;
/// Fragment flags: the draw is a step of a stencil update by the exported reference that takes it whole (a test that compares the stored
/// value with it): the fragments are kept whose reference has the value in the low byte of word [`DST_STENCIL_STEP_WORD`] of the
/// attachment block in the bits the mask in its next byte has set, the others discarded.
pub const FRAGMENT_STENCIL_EXACT: u32 = 1 << 30;
/// Fragment flags: the draw is made in a multiview pass (a view mask that is not 0), where the state buffer's layer is the view
/// the shaders read as `gl_ViewIndex`; outside one the view index is 0 whatever layer a geometry shader sends the draw to.
pub const FRAGMENT_MULTIVIEW: u32 = 1 << 29;
/// Fragment flags: the last vertex of a primitive provokes its flat inputs (the first one otherwise): the fragment shader that reads
/// a spilled flat input ([`Barycentric::spilled`]) takes the record of that vertex.
pub const FRAGMENT_PROVOKING_LAST: u32 = 1 << 31;
/// The value of `gl_ViewIndex` for the stages that read the state buffer (see [`FRAGMENT_MULTIVIEW`]).
pub(crate) const VIEW_INDEX: &str = "select(0i, vk_state.layer, (vk_state.frag & 536870912u) != 0u)";
/// Byte offset of `vp_size: vec2<f32>`: the size in pixels of the viewport the draw renders to (what the size of a point and
/// the width of a line are measured against).
pub const VIEWPORT_SIZE_OFFSET: u32 = PUSH_CONSTANT_BYTES + 48;
/// Byte offset of `line_stipple: vec2<u32>`: the factor of the line stipple the draw's lines have (0: they have none) with
/// bit 16 set when the stipple counter counts along the line (rectangular and smooth lines) and not along its major axis,
/// bit 17 set when the lines are smooth (their fragments' coverage multiplies the alpha), bit 18 set when the lines are
/// Bresenham's in a multisampled target (a fragment is kept when its center is in the line's parallelogram), and the 16-bit
/// pattern.
pub const LINE_STIPPLE_OFFSET: u32 = PUSH_CONSTANT_BYTES + 56;
/// Byte offset of `depth_bias: f32, depth_bias_clamp: f32, depth_bias_mode: u32, depth_scale: f32`: the constant depth bias
/// the vertex stage adds to the depth itself (WebGPU's is a count of steps of its own: a float depth buffer has no fixed step,
/// and an exact bias is the specification's step). Mode 0: none, 1: add `depth_bias`, 2: add `depth_bias` times the step of
/// a float depth at the depth of the vertex (`2^(e-23)`); the sum is limited by the clamp (0: none) and scaled by
/// `depth_scale`, the reciprocal of the depth range of the viewport. Bit 2 of the mode ([`DEPTH_NEG_ONE`]) says the depth the
/// shader wrote is in a clip volume from -w to w (`VK_EXT_depth_clip_control`): it is mapped to WebGPU's 0 to w first.
pub const DEPTH_BIAS_OFFSET: u32 = PUSH_CONSTANT_BYTES + 64;
/// The bit of the depth bias mode that maps a depth from -w..w to 0..w.
pub const DEPTH_NEG_ONE: u32 = 4;
/// The bit of the depth bias mode that maps a depth from 0..w into the depth range of the viewport, which is not limited to 0..1
/// by the hardware (depth that is neither clipped nor clamped): `depth_min` is the range's first depth and `depth_scale` its
/// size; the bias, in that range already, is not scaled.
pub const DEPTH_REMAP: u32 = 8;
/// The bit of the depth bias mode that leaves the mapping of the depth into the viewport's range, which the attachment cannot hold
/// (a range beyond 0 to 1 for a depth that is clipped and kept in a fixed-point buffer), to the fragment stage: the vertex stage keeps
/// the depth the shader wrote (the hardware clips by it), the fragment module of the draw (`BindingMap::depth_map`) takes the depth
/// the rasterizer interpolated to `depth_min + z * depth_scale` for each fragment (the depth it reads as `gl_FragCoord.z`, and the one
/// it exports, which the hardware limits to 0..1 as the attachment does). The bias is in the depth of the viewport: it is scaled by
/// `bias_scale`.
pub const DEPTH_MAPPED: u32 = 16;
/// The bit of the depth bias mode of a draw whose depth is not clipped on a device without `depth-clip-control`: the vertex stage
/// keeps the primitive inside the clip volume's depth (`z = w / 2`) and hands the depth to the fragment stage through two varyings
/// ([`BindingMap::soft_depth_varying`], the depth in the viewport's range already: [`DEPTH_REMAP`]), which biases and clamps it and exports it.
pub const DEPTH_SOFT: u32 = 32;
/// Byte offset of `depth_min: f32` (see [`DEPTH_REMAP`], [`DEPTH_MAPPED`]).
pub const DEPTH_MIN_OFFSET: u32 = PUSH_CONSTANT_BYTES + 92;
/// Byte offset of `bias_scale: f32`: the factor from the depth of the viewport to the one the hardware stores, by which a bias is
/// scaled when the depth is remapped (see [`DEPTH_REMAP`], [`DEPTH_MAPPED`]).
pub const BIAS_SCALE_OFFSET: u32 = PUSH_CONSTANT_BYTES + 124;
/// Byte offset of `clock: vec2<u32>`: the 64-bit time (low word first) the shader clock starts from, as of the submission.
pub const CLOCK_OFFSET: u32 = PUSH_CONSTANT_BYTES + 128;
/// Byte offset of `depth_store: vec2<f32>`: the lowest depth and the inverse of the width of the range a ranged depth attachment stores
/// its depths in (see [`FRAGMENT_DEPTH_RANGED`]), which the fragment's depth is mapped by.
pub const DEPTH_STORE_OFFSET: u32 = PUSH_CONSTANT_BYTES + 136;
/// Byte offset of `sample_pos: vec2<f32>`: the position within the pixel (from its upper left corner) of the sample the draw
/// is made for (`gl_SamplePosition`; the draw's geometry is moved so that the pixel center of the sample's layer is there).
pub const SAMPLE_POSITION_OFFSET: u32 = PUSH_CONSTANT_BYTES + 80;
/// Byte offset of `dispatch_base: vec3<u32>`: the first workgroup of a compute dispatch (`vkCmdDispatchBase`, and the pieces of
/// a dispatch of more workgroups than WebGPU runs in one: the shader adds it to `gl_WorkGroupID` and `gl_GlobalInvocationID`).
pub const DISPATCH_BASE_OFFSET: u32 = PUSH_CONSTANT_BYTES + 96;
/// Byte offset of `dispatch_groups: vec3<u32>`: the workgroups of the whole dispatch (`gl_NumWorkGroups`) when it was shifted
/// or split (all zero: the dispatch is what WebGPU ran, and its `num_workgroups` is the answer).
pub const DISPATCH_GROUPS_OFFSET: u32 = PUSH_CONSTANT_BYTES + 112;
/// Byte offset of `dst: array<u32, DST_WORDS>`: what the draw does with the attachments it reads (the depth bounds test, the
/// logical and the advanced blend operations: see [`DstReads`]).
pub const DST_OFFSET: u32 = PUSH_CONSTANT_BYTES + 144;
/// Words of that block: the flags and bounds of the depth bounds test, the early fragment tests, then the word of each color output
/// location.
pub const DST_WORDS: u32 = 36;
/// Word 3 of the block: the early fragment tests the fragment module makes ahead of its body ([`DstReads::early`]): [`DST_EARLY_DEPTH`]
/// when the depth test is on, its compare operation (`VkCompareOp`) in the three bits from [`DST_EARLY_OP_SHIFT`], [`DST_EARLY_STENCIL`]
/// when the stencil test is, and the bits of a normalized depth in the five bits from [`DST_EARLY_BITS_SHIFT`] (0: a float depth).
/// Words 4 and 5 hold the stencil test of the front and of the back face: the compare operation in the three low bits, the reference
/// from bit 8 and the compare mask from bit 16.
pub const DST_EARLY_WORD: u32 = 3;
pub const DST_EARLY_DEPTH: u32 = 1;
pub const DST_EARLY_OP_SHIFT: u32 = 1;
pub const DST_EARLY_STENCIL: u32 = 1 << 4;
pub const DST_EARLY_BITS_SHIFT: u32 = 8;
pub const DST_STENCIL_WORD: u32 = 4;
/// The word of the block that holds the reference of a step of an exported stencil reference ([`FRAGMENT_STENCIL_EXACT`]).
pub const DST_STENCIL_STEP_WORD: u32 = 6;
/// The word of the block that holds the word of fragment output location 0.
pub const DST_COLOR_WORD: u32 = 8;
/// The word of the block with the blend factors and operations of a blend the fragment module makes with a second source: the source color,
/// destination color, source alpha and destination alpha factors from bit 0 (5 bits each), the color and the alpha operation from bit 20 (3 bits
/// each). The word of location 0 has bit 28 set then, bit 29 for a target that clamps to 0 and 1, bit 30 for one that clamps to -1 and 1 and bit 31 for one without alpha (reads as 1), apart from what an advanced or logical operation keeps there; the words
/// of locations 1 to 4 (there are no such targets) are the blend constants.
pub const DST_DUAL_WORD: u32 = 7;
/// The color outputs the block has a word for.
pub const DST_COLORS: u32 = DST_WORDS - DST_COLOR_WORD;
/// Byte offset of `drects: array<u32, DISCARD_WORDS>`: the discard rectangle test of the draw (`VK_EXT_discard_rectangles`).
/// Word 0 has bit 0 set when the test is on and bit 1 when the mode is exclusive, word 1 is the number of rectangles, and four
/// words a rectangle follow: `x0`, `y0`, `x1`, `y1` (`i32`s, the end exclusive). After the rectangles come the four words of the
/// exclusive scissor of the draw's viewport (`VK_NV_scissor_exclusive`, same layout), tested when bit 2 of word 0
/// ([`DISCARD_EXCLUSIVE_SCISSOR`]) is set: a fragment inside it is discarded.
pub const DISCARD_OFFSET: u32 = DST_OFFSET + 4 * DST_WORDS;
/// The rectangles the test has room for (`maxDiscardRectangles`).
pub const MAX_DISCARD_RECTANGLES: u32 = 16;
pub const EXCLUSIVE_SCISSOR_WORD: u32 = 2 + 4 * MAX_DISCARD_RECTANGLES;
/// (A multiple of four words: the `vec4` block after it is 16-byte aligned in the state buffer's struct.)
pub const DISCARD_WORDS: u32 = (EXCLUSIVE_SCISSOR_WORD + 4 + 3) & !3;
pub const DISCARD_EXCLUSIVE_SCISSOR: u32 = 4;
/// Byte offset of `fsr: vec4<u32>`: what the draw does about the fragment shading rate (`VK_KHR_fragment_shading_rate`, see
/// [`FragmentRate`]). Word 0: [`FSR_ON`], the pipeline's rate enum from [`FSR_PIPELINE_SHIFT`] (four bits), the two combiner
/// operations from [`FSR_COMBINER0_SHIFT`] and [`FSR_COMBINER1_SHIFT`] (three bits each), [`FSR_ATTACHMENT`], [`FSR_NO_2X2`]
/// and the base-2 logarithms of the largest fragment width and height from [`FSR_MAX_SHIFT`] (two bits each); word 1: the size in
/// pixels of a texel of the shading rate attachment (width, then height from bit 16).
pub const FSR_OFFSET: u32 = DISCARD_OFFSET + 4 * DISCARD_WORDS;
pub const FSR_WORDS: u32 = 4;
/// Word 0 of the block: the draw may shade fragments of several pixels (else every fragment is one pixel).
pub const FSR_ON: u32 = 1;
pub const FSR_PIPELINE_SHIFT: u32 = 4;
pub const FSR_COMBINER0_SHIFT: u32 = 8;
pub const FSR_COMBINER1_SHIFT: u32 = 11;
/// The draw has a shading rate attachment.
pub const FSR_ATTACHMENT: u32 = 1 << 14;
/// The samples of the image are too many for a fragment of 2x2 pixels (its mask would not fit a word of `gl_SampleMaskIn`): it is shaded
/// as one of 2x1.
pub const FSR_NO_2X2: u32 = 1 << 15;
pub const FSR_MAX_SHIFT: u32 = 16;
/// The words (of 32 samples) of `gl_SampleMaskIn` and `gl_SampleMask` in a shader (`maxSampleMaskWords`).
pub const SAMPLE_MASK_WORDS: u32 = gl_shader::spirv::frontend::globals::SAMPLE_MASK_WORDS as u32;
/// Byte offset of `fdm: vec4<u32>`: the fragment density map of the draw (`VK_EXT_fragment_density_map`). Word 0: [`FDM_ON`] when the
/// draw has a density map, and the base-2 logarithms of the width and the height in pixels of a region of the framebuffer that
/// one texel of the map covers, from [`FDM_SHIFT`] (four bits each); words 1 and 2: the offset of the map in pixels (`i32`s,
/// `VK_EXT_fragment_density_map_offset`); word 3: the number of invocations a fragment may have (`FragInvocationCountEXT`; 0: one).
pub const FDM_OFFSET: u32 = FSR_OFFSET + 4 * FSR_WORDS;
pub const FDM_WORDS: u32 = 4;
pub const FDM_ON: u32 = 1;
pub const FDM_SHIFT: u32 = 4;
/// Byte offset of `heap: vec4<u32>`: where the descriptor heaps a shader indexes itself (`SPV_EXT_descriptor_heap`) are in
/// the arena of the device address space. Word 0: the offset of the resource heap, word 1: that of the sampler heap.
pub const HEAP_OFFSET: u32 = FDM_OFFSET + 4 * FDM_WORDS;
pub const HEAP_WORDS: u32 = 4;
/// Byte offset of `cons: vec4<f32>`: what the draw does about conservative rasterization (`VK_EXT_conservative_rasterization`).
/// `x` is the mode ([`CONSERVATIVE_OVER`], [`CONSERVATIVE_UNDER`], 0: off); `y` the reach of the box around a pixel center
/// the primitive is tested against: 0.5 plus the overestimation (the pixel's half width, grown by the size the primitive is
/// overestimated by) when over, 0.5 when under; `z` the kind of primitive (0 triangles, 1 lines, 2 points); `w` the reach of
/// the box `FullyCoveredEXT` is tested with. `cons2: vec4<f32>` follows: `xy` is the center of the viewport the draw renders to
/// (in window coordinates, before the viewport transform: where the vertices the vertex stage hands the fragment stage are
/// measured from).
pub const CONSERVATIVE_OFFSET: u32 = HEAP_OFFSET + 4 * HEAP_WORDS;
pub const CONSERVATIVE_WORDS: u32 = 8;
/// Byte offset of `ms: vec4<u32>`: a fragment shader with effects on memory that draws a multisampled image one sample at a time
/// shades a fragment once (see [`MS_RECORD_WORDS`]). `x` is the epoch of the draw (the records of an earlier draw, or of another
/// layer or viewport of this one, are not this draw's: 0 means the draw shades every sample), `y` the width of the target in
/// pixels, `z` the mask of the slot of a primitive among the slots of a pixel (their number less one). `sm: vec4<u32>` follows: `x`
/// is one more than the samples of the draw when the mask of the samples a triangle covers (`gl_SampleMaskIn`) is worked out from the
/// offsets to its vertices (0: only the sample being shaded is in it), `y` and `z` the sample mask of the draw (the samples 0 to 31, then 32 to 63). Then `sp: array<vec4<u32>, 2>`:
/// the positions of the samples, 16 bits for each (x in the high byte, y in the low: 128ths of a pixel, which the 64-sample
/// pattern needs).
pub const MS_OFFSET: u32 = CONSERVATIVE_OFFSET + 4 * CONSERVATIVE_WORDS;
pub const MS_WORDS: u32 = 16;
/// Byte offset of `nv: vec4<u32>`: what the draw does to the clip position of its last pre-rasterization stage for
/// `VK_NV_viewport_swizzle` and `VK_NV_clip_space_w_scaling`. Word 0: [`NV_SWIZZLE_ON`] when the viewport has a swizzle, and the
/// four `VkViewportCoordinateSwizzleNV` values of x, y, z, w (three bits each, from bit 0; the enum's own numbering: positive
/// then negative x, y, z, w); words 1 and 2: the coefficients of the W scaling (`f32` bits); word 3: [`NV_W_SCALING_ON`].
pub const NV_OFFSET: u32 = MS_OFFSET + 4 * MS_WORDS;
pub const NV_WORDS: u32 = 4;
/// Byte offset of `soft: array<vec4<f32>, 2>` ([`DEPTH_SOFT`]): `[0]` the lowest and highest depth the draw's are clamped to; `[1]` the
/// depth bias: the slope factor, the constant (in depth units, or in steps of a float depth when `w` is 1) and the clamp.
pub const SOFT_OFFSET: u32 = NV_OFFSET + 4 * NV_WORDS;
pub const SOFT_WORDS: u32 = 8;
pub const NV_SWIZZLE_ON: u32 = 1 << 31;
pub const NV_W_SCALING_ON: u32 = 1;
/// The binding (in the state's group) of the records of the fragments a multisampled draw shades: for each pixel and slot, the
/// epoch and the tag of the primitive that shaded the fragment last there, then the results of the atomic operations it made
/// ([`MS_RESULTS`] of them, in the order they ran), which the invocations of the other samples of the fragment take.
pub const VK_MS_BINDING: u32 = 996;
pub const MS_RECORD_WORDS: u32 = 8;
pub const MS_RESULTS: u32 = MS_RECORD_WORDS - 2;
/// Mode words of the block: a pixel is covered when the primitive overlaps the box around its center, or when it covers it.
pub const CONSERVATIVE_OVER: f32 = 1.0;
pub const CONSERVATIVE_UNDER: f32 = 2.0;
/// Size of the state buffer's header (push constants, `y_flip`, draw parameters, the viewport transform, the target
/// layer and viewport, the line width, the viewport size, the line stipple, the depth bias, the sample position, the
/// dispatch's base and size, the block of the attachment reads, the discard rectangles, the shading rate, the heaps, the
/// conservative rasterization, the shading of multisampled fragments and the NV viewport block, padded to the alignment of the records); the sampler state records follow.
pub const STATE_BYTES: u32 = SOFT_OFFSET + 4 * SOFT_WORDS;
// (The `vec4` blocks sit at their 16-byte alignment in the WGSL struct, so each offset above must too, else the struct is larger than this.)
const _: () = assert!(
    DST_OFFSET % 16 == 0
        && DISCARD_OFFSET % 16 == 0
        && FSR_OFFSET % 16 == 0
        && FDM_OFFSET % 16 == 0
        && HEAP_OFFSET % 16 == 0
        && CONSERVATIVE_OFFSET % 16 == 0
        && MS_OFFSET % 16 == 0
        && NV_OFFSET % 16 == 0
        && STATE_BYTES % 16 == 0
);
/// The position within the pixel (from its upper left corner, in pixels) of sample `index` of a pixel of `count` samples: the
/// standard sample locations of the specification for 1, 2, 4, 8 and 16 samples (those the draws of a multisampled
/// image are made at), and for 32 and 64 a multi-jittered pattern ([`stratified_position`]).
pub fn sample_position(count: u32, index: u32) -> (f32, f32) {
    if count >= 32 {
        return stratified_position(count, index);
    }
    // (The pattern of GL puts two of the 16 on the half sixteenth of a pixel; the standard one of Vulkan has them on the edges of the pixel.)
    match (count, index) {
        (16, 12) => return (0.0, 0.5),
        (16, 15) => return (0.0625, 0.0),
        _ => {}
    }
    let (x, y) = gl_shader::linker::gl_support::sample_position(i64::from(count), i64::from(index));
    (x as f32, y as f32)
}
/// Sample `index` of the pattern of 32 or 64 samples, which the specification gives no locations for: one sample in each cell of a grid
/// of 8 rows and `count / 8` columns (so every quarter of the pixel has a quarter of the samples), no two samples sharing an x or a y (an
/// edge across the pixel can have any number of them on its one side: a test of interpolation at the samples tells 33 values apart in 32
/// samples only if it can), and the cells that samples `2k` and `2k + 1` are in side by side (every other sample, as a sample mask of
/// alternate bits keeps, then is half of the samples of every half and quarter, so a primitive that covers a whole number of those
/// has half of its samples kept, whatever its size). The cells are taken in the bit-reversed order of their pairs, so the first samples
/// are spread over the pixel as well. `SUBSTRATA_*` give the place, within its column, of the x of the sample of each cell and, within
/// its row, of its y.
fn stratified_position(count: u32, index: u32) -> (f32, f32) {
    const SUBSTRATA_32: ([[u8; 8]; 4], [[u8; 4]; 8]) = (
        [[6, 7, 3, 0, 2, 5, 1, 4], [4, 3, 2, 7, 1, 5, 0, 6], [2, 6, 0, 4, 7, 3, 5, 1], [1, 5, 0, 2, 3, 4, 6, 7]],
        [[3, 1, 0, 2], [3, 2, 1, 0], [0, 3, 1, 2], [3, 1, 0, 2], [0, 3, 2, 1], [1, 2, 3, 0], [0, 1, 2, 3], [2, 3, 1, 0]],
    );
    const SUBSTRATA_64: ([[u8; 8]; 8], [[u8; 8]; 8]) = (
        [[1, 6, 4, 7, 2, 3, 5, 0], [2, 5, 6, 7, 1, 3, 0, 4], [3, 7, 0, 6, 5, 1, 4, 2], [0, 6, 3, 2, 4, 1, 5, 7], [5, 6, 3, 1, 2, 7, 4, 0], [4, 3, 7, 2, 1, 6, 0, 5], [0, 2, 3, 7, 5, 4, 6, 1], [0, 3, 6, 7, 5, 2, 1, 4]],
        [[1, 6, 3, 4, 0, 7, 2, 5], [7, 0, 6, 2, 4, 3, 1, 5], [3, 6, 4, 2, 1, 0, 7, 5], [0, 5, 3, 1, 7, 4, 6, 2], [1, 2, 3, 7, 6, 5, 0, 4], [7, 1, 3, 0, 2, 5, 6, 4], [2, 6, 7, 0, 3, 4, 1, 5], [0, 2, 7, 1, 3, 4, 6, 5]],
    );
    let index = index & (count - 1);
    let pair = (index / 2).reverse_bits() >> (32 - (count / 2).trailing_zeros());
    let (row, column) = ((pair & 7) as usize, (((pair >> 3) << 1) | (index & 1)) as usize);
    let (x, y) = if count == 32 {
        (SUBSTRATA_32.0[column][row], SUBSTRATA_32.1[row][column])
    } else {
        (SUBSTRATA_64.0[column][row], SUBSTRATA_64.1[row][column])
    };
    // (On the 1/128 grid: the centers of the strata of the cells.)
    let columns = (count / 8) as usize;
    (((column * 8 + usize::from(x)) as f32 + 0.5) / count as f32, ((row * columns + usize::from(y)) as f32 + 0.5) / count as f32)
}
/// WGSL function `_w_sofs(i, n)`: the offset from the pixel center of sample `i` of `n` (`interpolateAtSample`), by the locations
/// of [`sample_position`].
pub fn sample_offset_function_wgsl() -> String {
    let mut s = String::from("fn _w_sofs(i: u32, n: f32) -> vec2<f32> {\n  switch (u32(n)) {\n");
    for n in [2u32, 4, 8, 16, 32, 64] {
        let items: Vec<String> = (0..n)
            .map(|i| {
                let (x, y) = sample_position(n, i);
                format!("vec2<f32>({:?}f, {:?}f)", x - 0.5, y - 0.5)
            })
            .collect();
        s.push_str(&format!("    case {n}u: {{ return array<vec2<f32>, {n}>({})[i & {}u]; }}\n", items.join(", "), n - 1));
    }
    s.push_str("    default: { return vec2<f32>(0.0f); }\n  }\n}");
    s
}
/// Bytes of one sampler state record (`_WSmpState`: border color, swizzle / flags / bias / wrap word, LODs).
pub const SAMPLER_STATE_BYTES: u32 = 48;
/// The push constant banks (`VK_NV_push_constant_bank`) a shader can use: bank 0 is the push constants at the start of the state
/// buffer, the others follow its sampler state records.
pub const MAX_PUSH_BANKS: u32 = 8;
/// Byte offset of push constant bank `bank` (1 or more) in the state buffer of a pipeline whose draws have `records` sampler state
/// records ([`PUSH_CONSTANT_BYTES`] each; the offset is the same for every stage, whether it declares the records or not).
pub fn push_bank_offset(records: u32, bank: u32) -> u32 {
    STATE_BYTES + SAMPLER_STATE_BYTES * records.max(1) + (bank - 1) * PUSH_CONSTANT_BYTES
}
/// Texels per row of the 2D texture that mirrors a texel buffer (the translator's `BUFFER_TEXTURE_WIDTH`).
pub const TEXEL_BUFFER_WIDTH: u32 = gl_shader::builtins::BUFFER_TEXTURE_WIDTH as u32;
/// The texel formats a storage image declared without a format (`shaderStorageImageRead/WriteWithoutFormat`) is read and
/// written in: the WebGPU spellings the `gl-shader` image codecs know. The shader decodes by the position of the bound
/// view's format in this list, which the engine puts in the image's state record (see [`IMAGE_CODEC_OFFSET`]).
pub const STORAGE_CODECS: &[&str] = &[
    "r8unorm", "r8snorm", "rg8unorm", "rg8snorm", "rgba8unorm", "rgba8snorm", "bgra8unorm", "r16unorm", "r16snorm", "rg16unorm", "rg16snorm",
    "rgba16unorm", "rgba16snorm", "rgb10a2unorm", "r8uint", "rg8uint", "rgba8uint", "r16uint", "rg16uint", "rgba16uint", "r32uint", "rg32uint",
    "rgba32uint", "rgb10a2uint", "r8sint", "rg8sint", "rgba8sint", "r16sint", "rg16sint", "rgba16sint", "r32sint", "rg32sint", "rgba32sint",
    "r16float", "rg16float", "rgba16float", "r32float", "rg32float", "rgba32float", "rg11b10ufloat",
];
/// Byte offset in a buffered storage image's state record of the position in [`STORAGE_CODECS`] of the bound view's format.
pub const IMAGE_CODEC_OFFSET: usize = 40;
/// Byte offset in a buffered storage image's state record of the word of the pool buffer its texels start at, for an element of
/// an array of images that share a buffer ([`Robust::pooled_images`]): `border.x`, which the record of an image has no other use for.
pub const IMAGE_POOL_OFFSET: usize = 0;
/// Byte offset, in the state record that follows a pooled tensor's own, of the word of the pool the tensor's bytes start at
/// ([`Robust::pooled_tensors`]): `border.x`, as for the images.
pub const TENSOR_POOL_OFFSET: usize = 0;
/// The name of the pool buffer of a pipeline with [`Robust::pooled_tensors`] in the generated shaders.
pub const TENSOR_POOL_VAR: &str = "vk_tp";

/// The position of the WebGPU format `name` in [`STORAGE_CODECS`].
pub fn storage_codec_index(name: &str) -> Option<u32> {
    STORAGE_CODECS.iter().position(|c| *c == name).map(|i| i as u32)
}
/// The entry point name of every generated module.
pub const ENTRY_POINT: &str = "vk_main";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
    TessControl,
    TessEval,
    Geometry,
    /// `VK_EXT_mesh_shader`: both stages run as compute passes (see [`mesh`]).
    Task,
    Mesh,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SampleKind {
    Float,
    Sint,
    Uint,
    Depth,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ImageFacts {
    pub sample_type: SampleKind,
    pub dim: ImageDim,
    pub arrayed: bool,
    pub multisampled: bool,
    /// Storage images: the WebGPU spelling of the SPIR-V image format (`"rgba8unorm"`).
    pub format: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StorageAccess {
    ReadOnly,
    WriteOnly,
    ReadWrite,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ResourceKind {
    UniformBuffer { size: u32 },
    StorageBuffer { size: u32, writable: bool },
    SampledImage(ImageFacts),
    CombinedImageSampler(ImageFacts),
    Sampler { comparison: bool },
    StorageImage(ImageFacts, StorageAccess),
    /// A storage image the shader uses with atomics (WebGPU has none on storage textures): the engine copies the texels
    /// into a storage buffer of 32-bit words around the draw or dispatch, rows 256-byte aligned, and gives the shader
    /// the size and row pitch in the descriptor's state record (`vec4<u32>(width, height, layers, pitch)` in `p`).
    BufferedStorageImage(ImageFacts),
    /// An `imageBuffer` the shader uses with atomics: the buffer itself is bound as words (texel `i` at word `i`), with
    /// the texel count and the mirror's row width in the state record.
    BufferedTexelBuffer(ImageFacts),
    InputAttachment { index: u32, facts: ImageFacts },
    /// A `samplerBuffer`: the texels are mirrored in a 2D texture (`dim` is `D2`) whose rows are whole; the texel
    /// count is in the descriptor's sampler state record (`p.w`).
    UniformTexelBuffer(ImageFacts),
    /// An `imageBuffer`, mirrored the same way.
    StorageTexelBuffer(ImageFacts, StorageAccess),
    /// A tensor (`VK_ARM_tensors`): its elements are a storage buffer of words, its sizes and byte strides the twelve words of the
    /// descriptor's state record (the sizes of the six dimensions, then the six strides, in the words of `border`, `p` and `l`).
    Tensor { writable: bool },
}

/// Whether an array of descriptors of the kind `kind` can be read by hand (see [`Robust::pool_textures_from`]): sampled images, combined
/// image samplers and uniform texel buffers of any shape. Its elements have nothing in common but their kind: size, format, dimension,
/// levels, layers and samples are each element's.
pub fn poolable_texture(kind: &ResourceKind) -> bool {
    matches!(kind, ResourceKind::SampledImage(_) | ResourceKind::CombinedImageSampler(_) | ResourceKind::UniformTexelBuffer(_))
}

/// The binding (in the state's group) of the table of the descriptors a pipeline reads by hand, and of their texels ([`BindlessMap`]).
pub const VK_BINDLESS_TABLE_BINDING: u32 = 980;
pub const VK_BINDLESS_TEXEL_BINDING: u32 = 981;
/// The length from which an array is read by hand whatever a pipeline binds.
pub const BINDLESS_ALWAYS_FROM: u32 = gl_shader::translator::stage_types::BINDLESS_ALWAYS_FROM as u32;

/// A table of descriptors read by hand: of the textures, or of the samplers, of a binding.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BindlessTable {
    pub set: u32,
    pub binding: u32,
    /// `T` textures, `S` samplers, `B` storage buffers, `I` storage images and storage texel buffers.
    pub kind: char,
}

/// Where the shaders of a pipeline find the descriptors they read by hand (see `gl_shader::spirv::frontend::bindless`).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct BindlessMap {
    pub group: u32,
    pub tables: Vec<BindlessTable>,
}

/// A descriptor the entry point statically uses.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Resource {
    pub set: u32,
    pub binding: u32,
    /// Array length (1 for a single descriptor).
    pub count: u32,
    pub kind: ResourceKind,
    /// The shader asks whether texels of the image are resident (`OpImageSparse*`): the descriptor is bound with the
    /// residency record of its view next to it.
    pub sparse: bool,
}

/// A separate sampled image and the sampler the shader samples it with, by `(set, binding)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SamplerPair {
    pub texture: (u32, u32),
    pub sampler: (u32, u32),
}

/// An element of a separate sampled image and the element of the sampler the shader samples it with, by
/// `(set, binding, element)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ElementPair {
    pub texture: (u32, u32, u32),
    pub sampler: (u32, u32, u32),
}

/// A stage input or output variable.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IoVar {
    pub location: u32,
    pub index: u32,
    pub scalar: SampleKind,
    pub components: u32,
    /// A per-patch variable of a tessellation stage.
    pub patch: bool,
}

/// The primitives the fixed-function tessellator generates for a tessellation evaluation shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TessPrim {
    Triangles,
    Lines,
    Points,
}

/// What a tessellation shader declares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TessFacts {
    /// Control shader: the vertices of the output patch.
    pub out_vertices: u32,
    /// Evaluation shader: what the tessellator emits.
    pub prim: TessPrim,
}

/// The interpolation attribute of a fragment input that a shader running once per sample (sample shading) takes at the
/// sample: WebGPU evaluates an input without a sampling at the pixel's center whatever the rate of the shader.
pub fn sample_rate_interpolation(attr: &str) -> String {
    match attr {
        "" => " @interpolate(perspective, sample)".to_string(),
        " @interpolate(linear)" => " @interpolate(linear, sample)".to_string(),
        other => other.to_string(),
    }
}

/// The locations where an output of `last`, the stage before the rasterizer, has another number of components than the input of
/// `fragment` there, and how many it has. Vulkan lets the consumer declare fewer components than the producer writes (the rest are
/// dropped) and WebGPU does not: the fragment module declares the input with the output's components and takes its own (see
/// [`BindingMap::input_components`]). An input of a location group is the padded vector of its location (a vec2 beside a
/// component of the same block is a vec4): it takes the output's components and the others are 0.
pub fn wider_outputs(fragment: &ShaderInfo, last: &ShaderInfo) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for input in fragment.inputs.iter().filter(|i| !i.patch) {
        let mut writers = last.outputs.iter().filter(|o| !o.patch && o.location == input.location && o.index == 0);
        let Some(first) = writers.next() else { continue };
        // (The outputs of several streams of a geometry shader can share a location: ones that disagree are not taken.)
        let agree = writers.all(|o| o.scalar == first.scalar && o.components == first.components);
        if agree && first.scalar == input.scalar && first.components != input.components {
            out.push((input.location, first.components));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ShaderInfo {
    pub stage: Stage,
    pub entry_point: String,
    pub resources: Vec<Resource>,
    /// The separate images and samplers the shader samples together.
    pub sampler_pairs: Vec<SamplerPair>,
    /// The same pairs by array element (a sampler array indexed otherwise than the image array is).
    pub element_pairs: Vec<ElementPair>,
    pub push_constant_bytes: u32,
    /// The highest push constant bank the shader reads (`VK_NV_push_constant_bank`; 0: only the first).
    pub push_banks: u32,
    pub inputs: Vec<IoVar>,
    pub outputs: Vec<IoVar>,
    /// The interpolation attribute (` @interpolate(flat)`, empty for perspective) of each input location. Vulkan takes
    /// a fragment input's interpolation from the fragment shader alone: WebGPU wants the previous stage's output to
    /// say the same.
    pub input_interpolation: Vec<(u32, String)>,
    /// The declared `LocalSize` (specialization constants are not applied).
    pub workgroup_size: [u32; 3],
    pub builtins_in: Vec<String>,
    pub builtins_out: Vec<String>,
    /// The shader stores to `gl_ClipDistance`.
    pub writes_clip_distance: bool,
    /// Tessellation control and evaluation shaders.
    pub tess: Option<TessFacts>,
    /// The stage writes no `gl_PointSize` but the constant 1 (its points need no larger size than WebGPU draws).
    pub point_size_one: bool,
    /// What the stage captures to transform feedback buffers (its `Xfb` execution mode).
    pub xfb: Option<XfbLayout>,
    /// The stage uses subgroup operations (WebGPU has them in compute and fragment shaders only).
    pub subgroups: bool,
    /// The samplers bound for other lookups that images read by hand are looked up with.
    pub bindless_samplers: Vec<(u32, u32)>,
    /// Every image and sampler of the stage is read by hand, whatever the device binds (see `analyze`).
    pub needs_bindless: bool,
    /// Fragment shader: the locations of the inputs decorated `PerVertexKHR` (the values of each vertex of the primitive,
    /// not interpolated ones).
    pub per_vertex_inputs: Vec<u32>,
    /// Fragment shader: the sampling (`centroid`, `sample`, or empty for the pixel's center) of the barycentric weights it
    /// reads, `(gl_BaryCoordEXT, gl_BaryCoordNoPerspEXT)`.
    pub barycentric_sampling: (&'static str, &'static str),
    /// The stage dereferences device addresses (`PhysicalStorageBuffer` pointers): it needs the arena binding
    /// ([`BindingMap::bda`]).
    pub bda: bool,
    /// The stage stores through device addresses (or does atomic read-modify-writes on them).
    pub bda_writes: bool,
    /// The stage can abort (`OpAbortKHR`): it needs the fault buffer binding ([`BindingMap::abort`]).
    pub abort: bool,
    /// The stage reads the shader clock (`OpReadClockKHR`): the state buffer holds the time of the submission at [`CLOCK_OFFSET`].
    pub clock: bool,
    /// The stage does atomic operations on 64-bit integers or doubles of memory the dispatch shares: it needs the lock binding
    /// ([`BindingMap::locks`]).
    pub locks: bool,
    /// The bytes of the workgroup variables.
    pub workgroup_bytes: u32,
    /// ... and every one of them has the address of its location in this address space (`raw:` and a block variable, or `bda`), so that it can take
    /// the lock that address hashes to ([`BindingMap::lock_by_address`]); `None` when one has no address (or there are none).
    pub lock_space: Option<String>,
    /// Fragment shader: it has effects on memory (stores, atomic operations) that a multisampled draw must make once for each
    /// fragment, though it runs for every sample ([`BindingMap::ms_cache`]).
    pub ms_once: bool,
    /// The words of the constant arrays too long for a WGSL value (`TranslatedStage::const_pool`): the stage reads them from a
    /// read-only storage buffer the pipeline binds ([`BindingMap::consts`]); empty: it has none.
    pub const_pool: std::sync::Arc<[u32]>,
    /// The bindings (`NATIVE_RESOURCE_BINDING` or `NATIVE_SAMPLER_BINDING` plus the byte offset) of the run-time sized arrays of
    /// images and samplers the stage reaches through the descriptor heaps by itself: [`Robust::heap_lengths`] says how long they
    /// are, they are a window of their first elements otherwise.
    pub open_heap: Vec<u32>,
    /// Fragment shader: it has a critical section (`SPV_EXT_fragment_shader_interlock`), which the engine makes exclusive and ordered
    /// by drawing the primitives one at a time.
    pub interlock: bool,
    /// Fragment shader: `PostDepthCoverage`, `gl_SampleMaskIn` holds the samples that passed the depth test only.
    pub post_depth_coverage: bool,
    /// Fragment shader: `EarlyFragmentTests`, the depth and stencil tests (and their updates) come before the shader runs.
    pub early_fragment_tests: bool,
    /// Fragment shader: `EarlyAndLateFragmentTestsAMD`, the tests come before the shader runs and again after it.
    pub early_and_late: bool,
    /// Fragment shader: `DepthReplacing`, the depth of its fragment is the one it says (the rasterized one is no more than a start).
    pub depth_replacing: bool,
    /// Fragment shader: it stores to buffers or images, or does atomic operations (so which fragments it runs for is visible).
    pub effects: bool,
    /// Fragment shader: it can discard its fragment (`OpKill`, `OpTerminateInvocation`, `OpDemoteToHelperInvocation`).
    pub discards: bool,
    /// Fragment shader: the attachments it reads at its own pixel (`VK_EXT_shader_tile_image`).
    pub tile: TileInfo,
}

/// The attachments a fragment shader reads as tile images, and which of them it reads without seeing the writes of the
/// primitives before it in the draw (`NonCoherent*AttachmentReadEXT`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TileInfo {
    pub reads: Vec<TileReadFact>,
    /// Bit 0: the color reads are not coherent, bit 1: the depth reads, bit 2: the stencil reads.
    pub non_coherent: u8,
}

impl TileInfo {
    /// Whether a read the draw must see the writes of the primitives before it for is among them.
    pub fn coherent(&self) -> bool {
        self.reads.iter().any(|r| {
            let bit = match r.target {
                TileTarget::Color(_) => 1,
                TileTarget::Depth => 2,
                TileTarget::Stencil => 4,
            };
            self.non_coherent & bit == 0
        })
    }
}

/// An attachment read as a tile image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileReadFact {
    pub target: TileTarget,
    pub kind: SampleKind,
}

/// The transform feedback buffers a stage captures to.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct XfbLayout {
    /// Per buffer, the bytes between the data of two vertices (0: the stage captures nothing to the buffer).
    pub strides: Vec<u32>,
    /// Per buffer, the vertex stream it captures.
    pub streams: Vec<u32>,
}

impl XfbLayout {
    /// Whether the stage captures anything of the vertex stream `stream`.
    pub fn has_stream(&self, stream: u32) -> bool {
        self.strides.iter().zip(&self.streams).any(|(&s, &st)| s > 0 && st == stream)
    }
}

/// Where the engine put one descriptor (one array element) in the WebGPU bind groups.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BindingEntry {
    pub set: u32,
    pub binding: u32,
    pub element: u32,
    pub group: u32,
    pub resource: u32,
    /// The paired sampler of a combined image sampler.
    pub sampler: Option<u32>,
    /// A storage buffer declared `var<storage, read>`.
    pub read_only: bool,
    /// A storage image or texel buffer that the stages of the pipeline use with different accesses: the access it is
    /// declared with in every stage (WebGPU wants the layout's).
    pub access: Option<StorageAccess>,
    /// The index of the descriptor's sampler state record (`vk_state.smp[i]`), for sampled and combined images.
    pub state: Option<u32>,
    /// The descriptor's sampler has a Y'CbCr conversion: the conversion and the slots (in `group`) of the textures of the
    /// planes after the first.
    pub ycbcr: Option<(ycbcr::Conversion, Vec<u32>)>,
    /// A float cube map of a pipeline whose samplers may reduce (`Robust::filter_minmax`): the slot (in `group`) of the
    /// 2D array of its faces, which the module declares as `<texture>_f` and reads the texels of by hand.
    pub faces: Option<u32>,
    /// A sparse image read for residency (`Resource::sparse`): the slot (in `group`) of the read-only storage buffer that holds
    /// the residency record of the view, in 32-bit words: `[levels, 0, page x, page y, page z, 0, 0, 0]` (0 levels: every
    /// texel is resident), for each level `[first bit, pages x, pages y, pages z]`, then the bitmap of the pages (a set bit: a
    /// bound page). The pages of a level are in layers (one page deep) for a view that is not 3D.
    ///
    /// For a writable storage block of a pipeline with [`Robust::sparse_buffers`] it is the record of the words of the descriptor's
    /// range that memory is bound to: `[n, start 0, end 0, start 1, end 1, ...]`, `n` ranges of word indices, in order and apart.
    pub residency: Option<u32>,
    /// A storage buffer of a pipeline with [`Robust::window_words`]: the number of WebGPU bindings (windows) that hold its range, in the
    /// slots `resource` to `resource + windows - 1` of `group` (0: it is not windowed). The words of the range are spread over them
    /// `window_words` at a time, from the word of the first window the descriptor's state record gives in `p.y` (`p.x` counts the
    /// words of the range).
    pub windows: u32,
}

/// The accesses a pipeline makes exactly (VK_EXT_robustness2, VK_EXT_pipeline_robustness): out-of-range reads return
/// zeros and out-of-range writes and atomics do nothing, instead of whatever WebGPU's clamping gives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Robust {
    /// Uniform and storage buffers (`robustBufferAccess2`): every block is a raw word array bound as storage, whose
    /// accessors check the range in the descriptor's state record.
    pub buffers: bool,
    /// Images, texel buffers (`robustImageAccess2`).
    pub images: bool,
    /// Vertex attributes (`robustBufferAccess2` for vertex input): the vertex stage reads its attributes from the
    /// buffers itself, with a range check.
    pub vertex: bool,
    /// Samplers with a min or max reduction mode (`VK_EXT_sampler_filter_minmax`), used with a view that has a minimum level
    /// of detail (`VK_EXT_image_view_min_lod`) or filtering cube maps face by face (`VK_EXT_non_seamless_cube_map`): their
    /// lookups are made by hand.
    /// (Not a robustness; it travels with them since both are what the device enabled that changes the translation.)
    pub filter_minmax: bool,
    /// Samplers with a cubic filter (`VK_EXT_filter_cubic`): their lookups are made by hand.
    pub filter_cubic: bool,
    /// The device has `VK_EXT_depth_range_unrestricted`: its float depth attachments may store depths in a range of their own
    /// (see [`FRAGMENT_DEPTH_RANGED`]), so a fragment shader that reads `gl_FragCoord` maps the depth back from it.
    pub depth_range: bool,
    /// The device has `VK_KHR_fragment_shading_rate`: the fragment shader is translated to run a fragment of several pixels on
    /// one invocation of its quad (`TranslateFeatures::fragment_rate`).
    pub fragment_rate: bool,
    /// The uniform blocks (by `(set, binding)`) a stage binds as storage buffers because it has more of them than WebGPU has
    /// uniform buffers: raw word arrays with checked accessors, the way every block of a robust pipeline is.
    pub uniform_storage: StorageBlocks,
    /// The storage images and storage texel buffers (by `(set, binding)`) a stage binds as buffers because it has more of them
    /// than WebGPU has storage textures: the engine copies their texels into a storage buffer around the draw or dispatch, as it
    /// does for the images used with atomics (`TranslateFeatures::buffered_images`).
    pub buffered_images: StorageBlocks,
    /// The arrays of buffered storage images (by `(set, binding)`) whose elements share one storage buffer, a pool: the engine
    /// copies the texels of each element into its own part of the pool, from the word its state record gives in `border.x`
    /// ([`IMAGE_POOL_OFFSET`]), so that an array needs one storage buffer however many elements it has. (A stage with arrays of
    /// more images than WebGPU has storage buffers could not bind them one by one.)
    pub pooled_images: StorageBlocks,
    /// Every tensor of the pipeline shares one storage buffer, a pool, because a stage has more tensors than WebGPU has storage buffers
    /// left for them: the engine copies the bytes of each bound tensor into a part of the pool around the draw or dispatch, and the
    /// accessors of a tensor read and write the words of the pool from the word that the state record after the tensor's own gives in
    /// `border.x` ([`TENSOR_POOL_OFFSET`]). All the tensors' entries of the binding map have the pool's group and slot (and whether it is
    /// read-only), and the record of their shape in `state`; the record of the base is the next one.
    pub pooled_tensors: bool,
    /// The arrays of sampled images, combined image samplers and uniform texel buffers with at least this many elements (0: none, 1: all of
    /// them, and the samplers) that bind nothing, because a stage has more of them than WebGPU has sampled textures and samplers: the
    /// engine copies the texels of their views into a storage buffer, and the shaders read them by hand (see [`BindlessMap`]).
    pub pool_textures_from: u32,
    /// The arrays of storage images and storage texel buffers are read through the arena, whatever their length (see `crate::bindless`).
    pub storage_table: bool,
    /// The workgroup memory of a task or mesh shader is in a storage buffer (see `gl_shader::translator::stage_types::TranslateFeatures`).
    pub shared_in_buffer: bool,
    /// The bindings that are not read by hand whatever their length (the Y'CbCr samplers, whose planes have textures of their own).
    pub pool_excluded: StorageBlocks,
    /// Vulkan: the combined image samplers of integer textures have no sampler (a stage has more samplers than WebGPU has): their
    /// lookups are made by hand, from the texels and the sampler state record, as those of the pooled arrays of them always are
    /// (`TranslateFeatures::sampler_less_ints`; see [`pooled_sampler`]).
    pub sampler_less_ints: bool,
    /// Every uniform and storage buffer is read through the device address arena, with no binding of its own (a pipeline
    /// for descriptor heaps whose stages have more of them than WebGPU has bindings for): the accessors are those of a
    /// robust pipeline, whose `buffers` this goes with, over the arena from the word the descriptor's state record gives in
    /// `p.y` (and the words in `p.x`).
    pub arena_buffers: bool,
    /// The fragment shader may draw a multisampled image: it is translated to make its effects on memory once for each fragment
    /// (`TranslateFeatures::ms_once`).
    pub ms_once: bool,
    /// The writable storage blocks check each access against the memory bound to the sparse buffer behind them
    /// (`residencyNonResidentStrict`): a word no memory is bound to reads zero and is not written, in the draw or dispatch that
    /// writes it too. It goes with `buffers`; a block's `BindingEntry::residency` is the record of the bound ranges.
    pub sparse_buffers: bool,
    /// The items of the constant arrays too long for a WGSL value are words of a buffer the pipeline binds ([`BindingMap::consts`]),
    /// not constants of the shader (`TranslateFeatures::const_pool`).
    pub const_pool: bool,
    /// The lengths of the run-time sized arrays of images and samplers the stage reaches through the descriptor heaps by itself
    /// (`TranslateFeatures::heap_lengths`; `ShaderInfo::open_heap` names them): as many descriptors as the heaps hold for them.
    pub heap_lengths: HeapLengths,
    /// The stages index with 64 bits (`VK_EXT_shader_64bit_indexing`) and a binding may hold more than a WebGPU binding can: every
    /// storage buffer's range is spread over [`BindingEntry::windows`] bindings of this many 32-bit words each (0: not so). It goes
    /// with `buffers` (the accessors check the range the descriptor's record gives) and is `TranslateFeatures::wide_indexing`.
    pub window_words: u32,
    /// With [`Robust::window_words`]: the windows (WebGPU bindings) each windowed storage buffer has, [`BindingEntry::windows`].
    pub window_count: u32,
}

/// The lengths of the arrays of descriptors a stage reaches through the heaps by itself (see [`Robust::heap_lengths`]).
pub type HeapLengths = gl_shader::translator::BindingLengths;

/// The uniform blocks of a stage bound as storage buffers (see [`Robust::uniform_storage`]).
pub type StorageBlocks = gl_shader::translator::BindingSet;

impl Robust {
    pub fn any(&self) -> bool {
        self.buffers || self.images || self.vertex || self.arena_buffers || self.window_words != 0
    }

    /// Whether the uniform block at `(set, binding)` is bound as a storage buffer.
    pub fn uniform_as_storage(&self, set: u32, binding: u32) -> bool {
        self.buffers || self.uniform_storage.contains(set, binding)
    }
}

/// How the fragment shader of a pipeline gets what it reads of its primitive's vertices (`pervertexEXT` inputs, the
/// barycentric coordinates): the last pre-rasterization stage's vertex records are bound to the fragment stage too, and
/// the draw's vertices carry where the records of their primitive are and the weights of the vertex among them.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Barycentric {
    /// A flat `vec4<u32>` location: the first word of the records of the primitive's three vertices (in the order the
    /// `pervertexEXT` arrays list them).
    pub records: u32,
    /// `vec2<f32>` locations of the weights of the second and third vertex, interpolated perspective-correctly
    /// (`gl_BaryCoordEXT`) and linearly (`gl_BaryCoordNoPerspEXT`), when the fragment shader reads them.
    pub perspective: Option<u32>,
    pub linear: Option<u32>,
    /// A `vec2<f32>` location of the screen-linear weights sampled at the centroid (`centroid` interpolation), when the
    /// fragment shader reads the weights at the centroid (`interpolateAtCentroid`).
    pub centroid: Option<u32>,
    /// The sampling the fragment shader evaluates the two weights with (see [`ShaderInfo::barycentric_sampling`], and the
    /// finest of it and of the `spilled` inputs' of the same kind): the vertex stage's outputs are interpolated the same way.
    pub sampling: (&'static str, &'static str),
    /// The `(group, binding)` of the records.
    pub buffer: (u32, u32),
    /// The locations of the `pervertexEXT` inputs: the vertex stages keep these outputs in their records only.
    pub locations: Vec<u32>,
    /// The locations of the plain inputs that did not fit the device's inter-stage variables (a mesh shader writes up to
    /// `maxMeshOutputComponents / 4` of them): the vertex stages keep these outputs in their records only too, and the fragment
    /// shader interpolates them itself from the records of the primitive's vertices (the provoking vertex's for a flat input, the
    /// weights at `perspective` or `linear` for the others; those take the sampling of the weights, see [`Barycentric::sampling`]).
    pub spilled: Vec<u32>,
    /// Fragment shader: the word of a record where the value at a location starts (see [`record_words`]).
    pub words: Vec<(u32, u32)>,
}

/// The sampler state record of a texture sampled with one particular sampler (a texture sampled with several samplers has
/// a record for each, whose index the lookups of the pair read; `BindingEntry::state` is the record of the first).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PairState {
    /// `(set, binding, element)` of the texture and of the sampler.
    pub texture: (u32, u32, u32),
    pub sampler: (u32, u32, u32),
    pub state: u32,
}

/// Whether the 64-bit atomic operations of a pipeline (of the shaders of its stages) take the lock their location's address hashes to
/// ([`BindingMap::lock_by_address`]): every stage that does them has an address for each, in one address space. An address means
/// something in one space only, and a stage that chose otherwise would not exclude the others. The words of a block are counted from
/// where its descriptor binds, so the stages of a pipeline only share that space when there is one of them.
pub fn lock_by_address<'a>(stages: impl IntoIterator<Item = &'a ShaderInfo>) -> bool {
    let spaces: Vec<Option<&str>> = stages.into_iter().filter(|s| s.locks).map(|s| s.lock_space.as_deref()).collect();
    match spaces.first().copied().flatten() {
        Some(space) => spaces.iter().all(|s| *s == Some(space)) && (spaces.len() == 1 || !space.starts_with(RAW_SPACE)),
        None => false,
    }
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct BindingMap {
    pub entries: Vec<BindingEntry>,
    /// The records of the (texture, sampler) pairs of textures that several samplers sample.
    pub pairs: Vec<PairState>,
    /// The `(group, binding)` of the push constant / state buffer.
    pub vk_state: Option<(u32, u32)>,
    /// The `(group, binding)` of the draw block ([`VK_DRAW_BINDING`]): the push constants of bank 0 and the draw parameters
    /// (`vk_state.pc`, `base_vertex`, `base_instance`, `draw_id`) are read from it, not from the state buffer, whose bytes of them the
    /// draws leave as they were. `None`: they are read from the state buffer.
    pub vk_draw: Option<(u32, u32)>,
    /// Vertex stage: multiply `position.y` by the state buffer's `y_flip`.
    pub flip_y: bool,
    /// ... and the device has `VK_NV_viewport_swizzle` or `VK_NV_clip_space_w_scaling`: the position is swizzled and its W
    /// scaled first, as the state buffer's `nv` block says (see [`NV_OFFSET`]).
    pub viewport_nv: bool,
    /// Sampler state records in the state buffer after the header, [`SAMPLER_STATE_BYTES`] each.
    pub state_records: u32,
    /// Vertex processing stages: the interpolation of the outputs that the fragment shader reads, by location (the
    /// fragment shader's [`ShaderInfo::input_interpolation`]); other outputs keep their own.
    pub output_interpolation: Vec<(u32, String)>,
    /// Fragment shader: the components the output of the stage before the rasterizer has at a location, where that is not the
    /// shader's input there (see [`wider_outputs`]). WebGPU wants the two as wide as each other: the input is declared as
    /// wide as the output, and the shader takes the first components of it, the ones Vulkan lets it declare (an input of a
    /// location group, which is a vec4, takes them and the rest are 0).
    pub input_components: Vec<(u32, u32)>,
    /// Two consecutive `vec4<f32>` locations that carry `gl_ClipDistance[0..8]` (and, after them, `gl_CullDistance`)
    /// from the vertex processing stage to the fragment shader, which reads the interpolated values; WebGPU has no
    /// builtin for that. Set on the vertex processing stages and the fragment shader of a pipeline whose fragment
    /// shader reads them.
    pub clip_distance_varying: Option<u32>,
    /// The adapter has no `clip-distances`: the varyings are always there, and the fragment stage drops the fragments with a negative distance.
    pub clip_by_discard: bool,
    /// The depth of a fragment is rounded to this many steps of 1: the texture has other bits than the format, whose clears are rounded.
    pub depth_round: Option<u32>,
    pub cull_distance_varying: Option<u32>,
    /// A flat `u32` location that carries `gl_PrimitiveID` from the last pre-rasterization stage to the fragment
    /// shader (WebGPU's `primitive_index` is not available): the pulled vertex stages and the fragment shader of a
    /// pipeline whose fragment shader reads it.
    pub primitive_id_varying: Option<u32>,
    /// The per-vertex inputs and barycentric coordinates of the fragment shader (see [`Barycentric`]); set on the stages
    /// and the fragment shader of a pipeline whose fragment shader reads them.
    pub barycentric: Option<Barycentric>,
    /// A `vec2<f32>` location that carries `gl_PointCoord` from the last pre-rasterization stage (the corners of the quad a
    /// large point is drawn as) to the fragment shader that reads it.
    pub point_coord_varying: Option<u32>,
    /// A `vec4<f32>` location, interpolated linearly, that carries the line coordinates (the stipple counter, the distance
    /// from the line's axis, the half width and the position along the line) of the quad a line is drawn as from the last
    /// pre-rasterization stage to the fragment shader: set on the stages and the fragment shader of a pipeline that can
    /// draw stippled or smooth lines.
    pub line_varying: Option<u32>,
    /// Two consecutive locations, interpolated linearly (a `vec4<f32>` and a `vec2<f32>`), that carry the offsets from the
    /// fragment to the three vertices of the triangle (in pixels, the primitive the conservative rasterization of
    /// `VK_EXT_conservative_rasterization` tests the fragment's pixel against) from the last pre-rasterization stage to the
    /// fragment shader: set on the stages and the fragment shader of a pipeline that can rasterize conservatively.
    pub conservative: Option<u32>,
    /// The `(group, binding)` of the records of the fragments a multisampled draw shades (see [`VK_MS_BINDING`]), and the flat
    /// `u32` location that carries the tag of the primitive (its index and its instance) from the pulled vertex stage to the
    /// fragment shader: set on the fragment shader of a pipeline whose effects on memory are made once for each fragment, and on
    /// the stage before it.
    pub ms_cache: Option<(u32, u32)>,
    pub ms_tag_varying: Option<u32>,
    /// Fragment shader: run once per sample (`sampleShadingEnable`; WebGPU does that for a shader that reads the sample index).
    pub per_sample: bool,
    /// Fragment shader: the pipeline may turn alpha-to-coverage on (it then applies it to the sample mask it writes) or
    /// alpha-to-one (it then replaces the alpha of its first color output), as the state buffer's fragment flags say.
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    /// Fragment shader: the pipeline may turn coverage-to-color on, as the state buffer's fragment flags say (the stage before the
    /// fragment shader then passes the offsets to the vertices of a triangle, as it does for `gl_SampleMaskIn`).
    pub coverage_to_color: bool,
    /// Alpha-to-coverage, when the flags turn it on, is applied by the shader to the sample mask it outputs (the
    /// hardware cannot: the pipeline also has alpha-to-one, or has no color target 0 to take the alpha from).
    pub coverage_in_shader: bool,
    /// Fragment shader: the components the color target at a location has, where that is more than the shader's output
    /// there (WebGPU wants an output at least as wide as its target's format; Vulkan leaves the rest undefined, so the
    /// output is padded with 0, 0, 0, 1).
    pub target_components: Vec<(u32, u32)>,
    /// Fragment shader: the locations of color targets that hold whole numbers as floats (scaled formats): an integer
    /// output there is converted to the float it counts (Vulkan leaves the value of an output of the wrong type undefined,
    /// and the callers that treat the scaled formats as integer ones write them so).
    pub scaled_targets: Vec<u32>,
    /// Fragment shader: the locations of the color targets whose format is an integer one, and whether it is signed. A float
    /// output there is converted to the integer it counts (Vulkan leaves the value of an output of the wrong type undefined, and
    /// the hardware the tests ran on converts it).
    pub int_targets: Vec<(u32, bool)>,
    /// Fragment shader: the locations of the color targets whose format keeps alpha alone (a red texture): the output's alpha is
    /// moved to red, which the target takes.
    pub alpha_targets: Vec<u32>,
    /// Fragment shader: the outputs the module has, as the first location and the number of locations (a WebGPU pass has a
    /// few color targets; the draws of more attachments are made in groups of them, each with a module of its own that has
    /// the outputs of its group, at the locations counted from the group's first). `None`: every output.
    pub output_slots: Option<(u32, u32)>,
    /// Fragment shader: the locations of outputs the module leaves out (the pass has no attachment there that the pipeline
    /// writes: see `VK_EXT_dynamic_rendering_unused_attachments`).
    pub dropped_outputs: Vec<u32>,
    /// Fragment shader: the draw has no depth attachment with a depth aspect (none, or stencil only): WebGPU rejects the
    /// pipeline of a shader that outputs `frag_depth` there, and the write has no effect in Vulkan.
    pub drop_frag_depth: bool,
    /// Where the descriptors the shader reads by hand are.
    pub bindless: Option<BindlessMap>,
    /// The first of the two locations through which the last stage before the rasterizer hands the fragment stage the depth (see
    /// [`DEPTH_SOFT`]), on a device without `depth-clip-control` for a pipeline that may leave depth unclipped.
    pub soft_depth_varying: Option<u32>,
    /// Fragment shader: the draw's depth is mapped into the viewport's range here, for each fragment ([`DEPTH_MAPPED`]): the module
    /// reads the position's depth as `depth_min + z * depth_scale` and, unless the shader exports a depth of its own, exports that.
    pub depth_map: bool,
    pub robust: Robust,
    /// The `(group, binding)` of the device address arena (see [`ShaderInfo::bda`]): one storage buffer that holds the
    /// memory of every buffer with a device address, at the offset the low word of the address says.
    pub bda: Option<(u32, u32)>,
    /// The arena is writable (some stage of the pipeline stores through addresses); else it is read-only storage, which
    /// every stage can see.
    pub bda_writable: bool,
    /// The arena is in several storage bindings, of the words each (0: one binding, of all of it): how many, and the words of a window.
    pub bda_windows: (u32, u32),
    /// The `(group, binding)` of the fault buffer of the device (see [`ShaderInfo::abort`]): a writable storage buffer that
    /// holds the words taken, then the frames of the messages the aborting invocations gave.
    pub abort: Option<(u32, u32)>,
    /// The `(group, binding)` of the lock of the 64-bit atomic operations (see [`ShaderInfo::locks`]).
    pub locks: Option<(u32, u32)>,
    /// Where the workgroup memory of a compute shader is, when it is in a buffer (see [`Robust::shared_in_buffer`]).
    pub workgroup_memory: Option<(u32, u32)>,
    /// The 64-bit atomic operations take the lock their location's address hashes to: every stage of the pipeline that does them has an
    /// address for each, in the same address space ([`ShaderInfo::lock_space`]). Else they all take the first lock, so that two stages
    /// never choose differently for one location.
    pub lock_by_address: bool,
    /// The `(group, binding)` of the stage's constant pool (see [`ShaderInfo::const_pool`]); `None`: the stage keeps its long constant
    /// arrays in the shader.
    pub consts: Option<(u32, u32)>,
    /// Fragment shader: the attachments the module reads the destination of (the depth bounds test, logical operations and
    /// advanced blend operations).
    pub dst: DstReads,
    /// ... and the module applies the advanced blend operations, the logical operations.
    pub dst_advanced: bool,
    pub dst_logic: bool,
    /// The fragment module blends with its second source itself, reading the attachment (the adapter has no `dual-source-blending`).
    pub dual_in_shader: bool,
    /// The fragment shader tests the discard rectangles and the exclusive scissor of the draw (see [`DISCARD_OFFSET`]).
    pub discard_rects: bool,
    /// The fragment shading rate (`VK_KHR_fragment_shading_rate`): on the fragment shader of a pipeline whose device has it, and
    /// (with the primitive's varying) on the stages before it.
    pub fsr: Option<FragmentRate>,
    /// Fragment shader: the color target (counted from the module's first location) of the sample count attachment of an exact
    /// occlusion query: the module outputs `vec4(1.0)` there after everything that can discard the fragment, and the target (r16float,
    /// additive blending) counts the samples that pass the depth and stencil tests. `None`: no such output.
    pub count_output: Option<u32>,
    /// Fragment shader: the `(group, binding)` ([`VK_COUNT_BINDING`]) of the counter of the fragment shader invocations of a pipeline
    /// statistics query: the module adds 1 to its first word as the shader begins (after the fragments the emulation drops before the
    /// shader would run; a helper invocation's atomic operations have no effect). `None`: not counted.
    pub count_invocations: Option<(u32, u32)>,
}

/// The binding (in the state's group) of the counter of fragment shader invocations (`array<atomic<u32>>`, a buffer of the device):
/// see [`BindingMap::count_invocations`].
pub const VK_COUNT_BINDING: u32 = 992;

/// What a module does about the fragment shading rate (see [`FSR_OFFSET`]).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct FragmentRate {
    /// A flat `u32` location that carries the rate the last pre-rasterization stage wrote for the primitive
    /// (`PrimitiveShadingRateKHR`, taken from its provoking vertex) to the fragment shader; none: no stage writes it.
    pub primitive_varying: Option<u32>,
    /// Fragment shader: the `(group, binding)` of the `texture_2d<u32>` that holds the shading rate attachment (a null
    /// texture when the draw has none).
    pub attachment: Option<(u32, u32)>,
    /// Fragment shader: the `(group, binding)` of the `texture_2d<f32>` that holds the fragment density map (a null texture when the
    /// draw has none).
    pub density: Option<(u32, u32)>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WgslModule {
    pub wgsl: String,
    pub entry_point: String,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ShaderError(pub String);

impl ShaderError {
    pub fn new(msg: impl Into<String>) -> ShaderError {
        ShaderError(msg.into())
    }
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ShaderError {}
