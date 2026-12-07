//! Fixed-function shader generation: GLSL text for the compatibility profile's fixed-function pipeline.
//!
//! Ports `src/gl/ff/shadergen.ts` (generators in `shadergen.rs`, key types in `keys.rs`, the GL enumerants
//! the generators use in `gl.rs`). Pure: no GL state; the GL side derives the keys.

pub mod gl;
pub mod keys;
pub mod shadergen;

pub use keys::*;
pub use shadergen::{combine_uniform_names, combine_uniform_values, ff_fragment_shader, ff_pixel_function, ff_vertex_shader, uniform_combine_key};
