//! Shader translation: GLSL, ESSL, SPIR-V, ARB assembly programs and fixed-function state to WGSL.
//!
//! Pure (no GPU types). A port of the TypeScript translator (`src/glsl`, `src/spirv/frontend`,
//! `src/gl/arbprogram`, `src/gl/ff`); module boundaries follow the TS modules (see each file's header) so
//! that the two can be reviewed side by side, and the output is meant to be byte-identical WGSL (checked by
//! the differential harness in `crates/gl-shader-golden` against a capture of the TS translator).

pub mod arbprogram;
pub mod ast;
pub mod builtins;
pub mod compat;
pub mod consteval;
pub mod consteval_builtins;
pub mod error;
pub mod ff;
pub mod fp64;
pub mod fx;
pub mod fp64lib;
pub mod image_codec;
pub mod int64;
pub mod jsmath;
pub mod jsnum;
pub mod layout;
pub mod linker;
pub mod lexer;
pub mod names;
pub mod parser;
pub mod preprocessor;
pub mod provenance;
pub mod pulling;
pub mod spirv;
pub mod subgroup;
pub mod subgroup_emu;
pub mod tessellation;
pub mod translator;
pub mod types;
pub mod types_layout;
pub mod wgsl_reach;

pub use error::{CompileError, Result};
