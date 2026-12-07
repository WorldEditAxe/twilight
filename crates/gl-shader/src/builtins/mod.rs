//! GLSL builtin functions -> WGSL. Port of `src/glsl/builtins.ts` (the facade).
//!
//! This module is the public interface; the implementation lives in the submodules:
//!   signatures      overload tables, extension gating, legacy texture names, overload matching.
//!   calls           emit_builtin_call and its arithmetic / atomic helpers.
//!   special         atomics, barriers, texture-call parsing, legacy shadow results, sampler default state.
//!   texture_helpers WGSL helper generators for wrap, cube, border texel, manual gather / sample and LOD queries.
//!   texture         emit_texture and emulated sampler state (split: texture_lookup, texture_sample).
//!   image           storage texture types and image load / store / atomic calls.
//!   sparse          ARB_sparse_texture2 / clamp lookups and residency codes.

pub mod calls;
pub mod image;
pub mod signatures;
pub mod sparse;
pub mod special;
pub mod texture;
pub mod texture_helpers;
mod calls_wide;
mod texture_lookup;
pub(crate) mod texture_dyn;
#[cfg(test)]
mod helper_tests;
mod texture_sample;

pub use calls::{emit_builtin_call, mul_extended_helper};
pub use image::image_wgsl_type;
pub use signatures::{is_builtin_function, is_gpu_shader4_texture, legacy_texture_function, BUFFER_TEXTURE_WIDTH};

/// Vulkan's `maxSamplerLodBias`: a sampled bias (the instruction's plus the sampler's) is clamped to its range. (It reaches the
/// last level of the largest image from the first: a bias of the limit takes any lookup there.)
pub const VK_MAX_SAMPLER_LOD_BIAS: f32 = 16.0;

/// `sum` (WGSL, f32: the sampler's LOD bias, plus the shader's) clamped to [-MAX_TEXTURE_LOD_BIAS, MAX_TEXTURE_LOD_BIAS]
/// (GL 4.6 equation 8.9; the GL limit is 16, as Vulkan's above), before it is added to an explicit or computed level.
pub(crate) fn clamp_lod_bias(sum: &str) -> String {
    format!("clamp({sum}, {m:?}f, {p:?}f)", m = -VK_MAX_SAMPLER_LOD_BIAS, p = VK_MAX_SAMPLER_LOD_BIAS)
}

#[cfg(test)]
#[test]
fn lod_bias_sums_clamp_to_the_limit() {
    assert_eq!(clamp_lod_bias("b + s"), "clamp(b + s, -16.0f, 16.0f)");
}
pub use sparse::sparse_lookup_parts;
pub use special::SAMPLER_DEFAULT_STATE;
pub use texture_helpers::{border_texel_helpers, border_texel_helpers_ext, ns_cube_helpers};

pub use crate::translator::util::float_literal;
