//! ARB assembly programs (ARB_vertex_program / ARB_fragment_program / NV_*_program) and ATI_fragment_shader
//! recordings, turned into compatibility GLSL source. Ports `src/gl/arbprogram/` (the facade of `parse.ts` and
//! `glsl.ts` re-exports).

pub mod ati;
pub mod glsl;
pub mod parse;
mod parse_bindings;
mod parse_instr;
pub mod parse_tables;
pub mod parse_types;

pub use ati::{
    ati_shader_to_glsl, AtiAlu, AtiArg, AtiError, AtiGLSLOptions, AtiPass, AtiRecorder, AtiShader, AtiSlot, AtiTarget, AtiTexOp,
};
pub use glsl::{arb_program_to_glsl, ArbGLSL, ArbGLSLOptions};
pub use parse::{parse_arb_program, ParseOptions};
pub use parse_tables::{NvLimits, NV_LIMITS};
pub use parse_types::*;
