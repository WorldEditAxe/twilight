//! Fixed-function state and math of the compatibility profile: the GL-side halves of `src/gl/ff/{state,math,uniforms}.ts`
//! (the shader generator half is `gl_shader::ff`). The commands that change this state are in `compat/`.

pub mod math;
pub mod state;
pub mod uniforms;

pub use math::Mat4;
pub use state::*;
pub use uniforms::{tex_format_class, BuiltinExtras, BuiltinUniforms};

/// Slots of the conventional vertex attributes (`FF_ATTRIB` of `src/gl/objects.ts`, after the 32 generic ones).
pub mod attrib {
    pub const COLOR: usize = 32;
    pub const SECONDARY_COLOR: usize = 33;
    pub const NORMAL: usize = 34;
    pub const FOG_COORD: usize = 35;
    pub const TEXCOORD0: usize = 36;
    pub const EDGE_FLAG: usize = 44;
    pub const COLOR_INDEX: usize = 45;
    pub const TANGENT: usize = 46;
    pub const BINORMAL: usize = 47;
    pub const WEIGHT: usize = 48;
    pub const MATRIX_INDEX: usize = 49;
}
