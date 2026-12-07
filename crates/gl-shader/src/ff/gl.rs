//! The GL enumerants used by the fixed-function shader generator (values from `src/gl/constants*.ts`).

pub const GL_ADD: i64 = 0x0104;
pub const GL_ADD_SIGNED: i64 = 0x8574;
pub const GL_AMBIENT: i64 = 0x1200;
pub const GL_AMBIENT_AND_DIFFUSE: i64 = 0x1602;
pub const GL_BLEND: i64 = 0x0BE2;
pub const GL_COMBINE: i64 = 0x8570;
pub const GL_CONSTANT: i64 = 0x8576;
pub const GL_DECAL: i64 = 0x2101;
pub const GL_DIFFUSE: i64 = 0x1201;
pub const GL_DOT3_RGB: i64 = 0x86AE;
pub const GL_DOT3_RGBA: i64 = 0x86AF;
pub const GL_EMISSION: i64 = 0x1600;
pub const GL_EXP: i64 = 0x0800;
pub const GL_EYE_LINEAR: i64 = 0x2400;
pub const GL_FRONT: i64 = 0x0404;
pub const GL_FRONT_AND_BACK: i64 = 0x0408;
pub const GL_INTERPOLATE: i64 = 0x8575;
pub const GL_LINEAR: i64 = 0x2601;
pub const GL_MODULATE: i64 = 0x2100;
pub const GL_NORMAL_MAP: i64 = 0x8511;
pub const GL_OBJECT_LINEAR: i64 = 0x2401;
pub const GL_ONE: i64 = 1;
pub const GL_ONE_MINUS_SRC_ALPHA: i64 = 0x0303;
pub const GL_ONE_MINUS_SRC_COLOR: i64 = 0x0301;
pub const GL_PREVIOUS: i64 = 0x8578;
pub const GL_PRIMARY_COLOR: i64 = 0x8577;
pub const GL_REFLECTION_MAP: i64 = 0x8512;
pub const GL_REPLACE: i64 = 0x1E01;
pub const GL_SPECULAR: i64 = 0x1202;
pub const GL_SPHERE_MAP: i64 = 0x2402;
pub const GL_SRC_ALPHA: i64 = 0x0302;
pub const GL_SUBTRACT: i64 = 0x84E7;
pub const GL_TEXTURE: i64 = 0x1702;
pub const GL_TEXTURE0: i64 = 0x84C0;
pub const GL_ZERO: i64 = 0;

/// COMBINE4_NV (NV_texture_env_combine4).
pub const GL_COMBINE4_NV: i64 = 0x8503;
/// GL_DOT3_RGB_EXT / GL_DOT3_RGBA_EXT (EXT_texture_env_dot3).
pub const GL_DOT3_RGB_EXT: i64 = 0x8740;
pub const GL_DOT3_RGBA_EXT: i64 = 0x8741;
/// ATI_envmap_bumpmap: the combine function of a bump unit.
pub const GL_BUMP_ENVMAP_ATI: i64 = 0x877b;
/// NV_fog_distance.
pub const GL_EYE_RADIAL_NV: i64 = 0x855b;
pub const GL_EYE_PLANE: i64 = 0x2502;
