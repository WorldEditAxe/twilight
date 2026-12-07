//! Texture and sampler parameters, and level parameters: `glTexParameter*`, `glTextureParameter*`,
//! `glGetTexParameter*`, `glGetTextureParameter*`, `glGetTexLevelParameter*`, `glGetTextureLevelParameter*`
//! (ports of `src/gl/textures/params.ts`).

use gpu::TextureFormat;

use super::object::{BorderKind, Texture, TextureParams, SRGB_DECODE, SRGB_SKIP_DECODE};
use super::{is_cube_face, cube_face_index, is_multisample_target, TexRef};
use crate::context::Profile;
use crate::enums::*;
use crate::formats::{ComponentKind, FormatInfo};
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// How a parameter command passes its value: the scalar commands (`glTexParameteri` / `f`) and the vector commands
/// (`iv`, `fv`, `Iiv`, `Iuiv`). It decides how `GL_TEXTURE_BORDER_COLOR` is converted and which parameters a command
/// accepts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamVariant {
    I,
    F,
    Iv,
    Fv,
    Iiv,
    Iuiv,
}

impl ParamVariant {
    fn scalar(self) -> bool {
        matches!(self, ParamVariant::I | ParamVariant::F)
    }
}

/// Number of values the vector parameter commands read for `pname` (4 for the border color and the swizzle
/// vector, else 1).
pub fn param_len(pname: GLenum) -> usize {
    if matches!(pname, GL_TEXTURE_BORDER_COLOR | GL_TEXTURE_SWIZZLE_RGBA) {
        4
    } else {
        1
    }
}

/// The parameters of sampler state (GL 4.6 table 23.18): not settable on multisample textures.
fn is_sampler_state(pname: GLenum) -> bool {
    matches!(
        pname,
        GL_TEXTURE_MIN_FILTER
            | GL_TEXTURE_MAG_FILTER
            | GL_TEXTURE_WRAP_S
            | GL_TEXTURE_WRAP_T
            | GL_TEXTURE_WRAP_R
            | GL_TEXTURE_MIN_LOD
            | GL_TEXTURE_MAX_LOD
            | GL_TEXTURE_LOD_BIAS
            | GL_TEXTURE_COMPARE_MODE
            | GL_TEXTURE_COMPARE_FUNC
            | GL_TEXTURE_BORDER_COLOR
            | GL_TEXTURE_MAX_ANISOTROPY
            | GL_TEXTURE_REDUCTION_MODE_ARB
    )
}

fn is_min_filter(f: GLenum) -> bool {
    matches!(f, GL_NEAREST | GL_LINEAR | GL_NEAREST_MIPMAP_NEAREST | GL_LINEAR_MIPMAP_NEAREST | GL_NEAREST_MIPMAP_LINEAR | GL_LINEAR_MIPMAP_LINEAR)
}

fn is_wrap_mode(w: GLenum) -> bool {
    matches!(w, GL_REPEAT | GL_MIRRORED_REPEAT | GL_CLAMP_TO_EDGE | GL_CLAMP_TO_BORDER | GL_MIRROR_CLAMP_TO_EDGE)
}

fn is_compare_func(f: GLenum) -> bool {
    (GL_NEVER..=GL_ALWAYS).contains(&f)
}

fn is_swizzle(v: GLenum) -> bool {
    matches!(v, GL_RED | GL_GREEN | GL_BLUE | GL_ALPHA | GL_ZERO | GL_ONE)
}

const GL_CLAMP_LEGACY: GLenum = 0x2900;
const GL_DEPTH_TEXTURE_MODE_: GLenum = 0x884B;
const GL_GENERATE_MIPMAP_: GLenum = 0x8191;
const GL_TEXTURE_PRIORITY_: GLenum = 0x8066;
const GL_TEXTURE_RESIDENT_: GLenum = 0x8067;
const GL_TEXTURE_SRGB_DECODE_: GLenum = 0x8A48;

/// Sets a texture or sampler parameter (port of `setTexParam`). `target` is the texture's target (0 for samplers):
/// it enables the target specific rules.
#[allow(clippy::too_many_arguments)]
fn set_param(
    p: &mut TextureParams,
    pname: GLenum,
    value: &[f64],
    cmd: &str,
    is_sampler: bool,
    variant: ParamVariant,
    target: GLenum,
    (compat, es): (bool, bool),
) -> GlResult<()> {
    let raw = value.first().copied().unwrap_or(0.0);
    // Integer-valued parameters set from a float are rounded to the nearest integer (GL 4.6 section 2.2.1).
    let float_param = matches!(pname, GL_TEXTURE_MIN_LOD | GL_TEXTURE_MAX_LOD | GL_TEXTURE_LOD_BIAS | GL_TEXTURE_MAX_ANISOTROPY);
    let v = if float_param { raw } else { raw.round() };
    // (A negative integer reads as the enum with the same bits: -1 is not GL_ZERO.)
    let e = v as i64 as u32;
    let i = v as i32;
    let scalar = variant.scalar();
    let ms = is_multisample_target(target);
    let rect = target == GL_TEXTURE_RECTANGLE;
    let bad = |c: GLenum, what: &str| -> GlError {
        GlError { code: c, message: format!("{cmd}: {what}").into() }
    };
    // GL 4.6 8.10: multisample textures have no sampler state.
    if ms && is_sampler_state(pname) {
        return Err(bad(GL_INVALID_ENUM, "sampler state is not allowed for multisample textures"));
    }
    match pname {
        GL_TEXTURE_MIN_FILTER => {
            if !is_min_filter(e) {
                return Err(bad(GL_INVALID_ENUM, "invalid min filter"));
            }
            if rect && e != GL_NEAREST && e != GL_LINEAR {
                return Err(bad(GL_INVALID_ENUM, "rectangle textures cannot be mipmapped"));
            }
            p.min_filter = e;
            return Ok(());
        }
        GL_TEXTURE_MAG_FILTER => {
            if e != GL_NEAREST && e != GL_LINEAR {
                return Err(bad(GL_INVALID_ENUM, "invalid mag filter"));
            }
            p.mag_filter = e;
            return Ok(());
        }
        GL_TEXTURE_WRAP_S | GL_TEXTURE_WRAP_T | GL_TEXTURE_WRAP_R => {
            // GL_CLAMP (compatibility profile): coordinates clamped to [0, 1].
            if !is_wrap_mode(e) && !(compat && e == GL_CLAMP_LEGACY) {
                return Err(bad(GL_INVALID_ENUM, "invalid wrap mode"));
            }
            if rect && e != GL_CLAMP_TO_EDGE && e != GL_CLAMP_TO_BORDER && e != GL_CLAMP_LEGACY {
                return Err(bad(GL_INVALID_ENUM, "invalid wrap mode for rectangle textures"));
            }
            match pname {
                GL_TEXTURE_WRAP_S => p.wrap_s = e,
                GL_TEXTURE_WRAP_T => p.wrap_t = e,
                _ => p.wrap_r = e,
            }
            return Ok(());
        }
        GL_DEPTH_TEXTURE_MODE_ | GL_GENERATE_MIPMAP_ | GL_TEXTURE_PRIORITY_ if compat && !is_sampler => {
            match pname {
                GL_DEPTH_TEXTURE_MODE_ => {
                    if !matches!(e, 0x1909 | 0x8049 | GL_ALPHA | GL_RED) {
                        return Err(bad(GL_INVALID_ENUM, "invalid depth texture mode"));
                    }
                    p.depth_texture_mode = Some(e);
                }
                GL_GENERATE_MIPMAP_ => p.generate_mipmap = v != 0.0,
                // glTexParameteri / iv: a signed normalized integer (GL 4.6 equation 2.2), then clamped to [0, 1]
                // (8.10).
                _ => {
                    let f = if matches!(variant, ParamVariant::I | ParamVariant::Iv) { (raw / 2_147_483_647.0).max(-1.0) } else { raw };
                    p.priority = Some(f.clamp(0.0, 1.0) as f32);
                }
            }
            return Ok(());
        }
        GL_TEXTURE_MIN_LOD => {
            p.min_lod = v as f32;
            return Ok(());
        }
        GL_TEXTURE_MAX_LOD => {
            p.max_lod = v as f32;
            return Ok(());
        }
        GL_TEXTURE_LOD_BIAS => {
            p.lod_bias = v as f32;
            return Ok(());
        }
        GL_TEXTURE_CUBE_MAP_SEAMLESS if !es => {
            p.cube_seamless = v != 0.0;
            return Ok(());
        }
        GL_TEXTURE_SRGB_DECODE_ => {
            if e != SRGB_DECODE && e != SRGB_SKIP_DECODE {
                return Err(bad(GL_INVALID_ENUM, "invalid sRGB decode mode"));
            }
            p.srgb_decode = e;
            return Ok(());
        }
        GL_TEXTURE_REDUCTION_MODE_ARB => {
            if !matches!(e, GL_WEIGHTED_AVERAGE_ARB | GL_MIN | GL_MAX) {
                return Err(bad(GL_INVALID_ENUM, "invalid reduction mode"));
            }
            p.reduction_mode = e;
            return Ok(());
        }
        GL_TEXTURE_COMPARE_MODE => {
            if e != GL_NONE && e != GL_COMPARE_REF_TO_TEXTURE {
                return Err(bad(GL_INVALID_ENUM, "invalid compare mode"));
            }
            p.compare_mode = e;
            return Ok(());
        }
        GL_TEXTURE_COMPARE_FUNC => {
            if !is_compare_func(e) {
                return Err(bad(GL_INVALID_ENUM, "invalid compare func"));
            }
            p.compare_func = e;
            return Ok(());
        }
        GL_TEXTURE_MAX_ANISOTROPY => {
            if v < 1.0 || v.is_nan() {
                return Err(bad(GL_INVALID_VALUE, "max anisotropy must be at least 1"));
            }
            p.max_anisotropy = v as f32;
            return Ok(());
        }
        GL_TEXTURE_BORDER_COLOR => {
            // GL 4.5+: INVALID_ENUM for the scalar variants. The compatibility profile's glTexParameter{if} accept it
            // as (param, 0, 0, 0) as GL 1.x did, while glTextureParameter{if} and the core profile reject it.
            let legacy_scalar = scalar && compat && (cmd == "glTexParameterf" || cmd == "glTexParameteri");
            if !legacy_scalar && (scalar || value.len() < 4) {
                return Err(bad(GL_INVALID_ENUM, "TEXTURE_BORDER_COLOR needs a vector variant"));
            }
            let c: [f64; 4] = std::array::from_fn(|k| if k == 0 { raw } else { value.get(k).copied().unwrap_or(0.0) });
            match variant {
                ParamVariant::Iv | ParamVariant::I => {
                    // Signed normalized conversion (GL 4.6 eq. 2.2).
                    p.border_color = c.map(|x| (x / 2_147_483_647.0).max(-1.0));
                    p.border_kind = BorderKind::Float;
                }
                _ => {
                    p.border_color = c;
                    p.border_kind = match variant {
                        ParamVariant::Iiv => BorderKind::Int,
                        ParamVariant::Iuiv => BorderKind::Uint,
                        _ => BorderKind::Float,
                    };
                }
            }
            return Ok(());
        }
        _ => {}
    }
    if is_sampler {
        return Err(bad(GL_INVALID_ENUM, &format!("invalid parameter 0x{pname:X}")));
    }
    match pname {
        GL_TEXTURE_BASE_LEVEL => {
            if i < 0 {
                return Err(bad(GL_INVALID_VALUE, "negative base level"));
            }
            if (rect || ms) && i != 0 {
                return Err(bad(GL_INVALID_OPERATION, "base level must be 0 for this target"));
            }
            p.base_level = i;
        }
        GL_TEXTURE_MAX_LEVEL => {
            if i < 0 {
                return Err(bad(GL_INVALID_VALUE, "negative max level"));
            }
            p.max_level = i;
        }
        GL_TEXTURE_SWIZZLE_R | GL_TEXTURE_SWIZZLE_G | GL_TEXTURE_SWIZZLE_B | GL_TEXTURE_SWIZZLE_A => {
            if !is_swizzle(e) {
                return Err(bad(GL_INVALID_ENUM, "invalid swizzle value"));
            }
            p.swizzle[(pname - GL_TEXTURE_SWIZZLE_R) as usize] = e;
        }
        GL_TEXTURE_SWIZZLE_RGBA => {
            if scalar || value.len() < 4 {
                return Err(bad(GL_INVALID_ENUM, "TEXTURE_SWIZZLE_RGBA needs a vector variant"));
            }
            let s: [GLenum; 4] = std::array::from_fn(|k| value[k].round() as i64 as u32);
            if !s.iter().all(|&x| is_swizzle(x)) {
                return Err(bad(GL_INVALID_ENUM, "invalid swizzle value"));
            }
            p.swizzle = s;
        }
        GL_DEPTH_STENCIL_TEXTURE_MODE => {
            if e != GL_DEPTH_COMPONENT && e != GL_STENCIL_INDEX {
                return Err(bad(GL_INVALID_ENUM, "invalid depth stencil texture mode"));
            }
            p.depth_stencil_mode = e;
        }
        _ => return Err(bad(GL_INVALID_ENUM, &format!("invalid parameter 0x{pname:X}"))),
    }
    Ok(())
}

/// Sets a sampler object's parameter (`glSamplerParameter*`).
pub(crate) fn set_sampler_state(p: &mut TextureParams, pname: GLenum, value: &[f64], cmd: &str, variant: ParamVariant, compat_es: (bool, bool)) -> GlResult<()> {
    set_param(p, pname, value, cmd, true, variant, 0, compat_es)
}

pub(super) fn ints(v: &[i64]) -> Values {
    Values::new(&v.iter().map(|&x| Value::Int(x)).collect::<Vec<_>>())
}

/// A border color as the query `variant` returns it.
fn border_color_out(p: &TextureParams, variant: ParamVariant, clamp: bool) -> Values {
    match (variant, p.border_kind) {
        (ParamVariant::Iv, BorderKind::Float) => {
            ints(&p.border_color.map(|f| (f.clamp(-1.0, 1.0) * 2_147_483_647.0).round() as i64))
        }
        (ParamVariant::Iiv | ParamVariant::Iuiv | ParamVariant::Iv, _) => ints(&p.border_color.map(|f| f as i64)),
        // ARB_color_buffer_float (compatibility): float queries are clamped while fragment color clamping applies.
        (ParamVariant::Fv, BorderKind::Float) if clamp => Values::new(&p.border_color.map(|x| Value::Float(f64::from(x.clamp(0.0, 1.0))))),
        _ => Values::new(&p.border_color.map(Value::Float)),
    }
}

/// The value of a sampler-state parameter (`None`: `pname` is not one).
pub(crate) fn sampler_state_value(p: &TextureParams, pname: GLenum, variant: ParamVariant, es: bool, clamp_border: bool) -> Option<Values> {
    let one = |v: Value| Some(Values::new(&[v]));
    match pname {
        GL_TEXTURE_MIN_FILTER => one(Value::Int(i64::from(p.min_filter))),
        GL_TEXTURE_MAG_FILTER => one(Value::Int(i64::from(p.mag_filter))),
        GL_TEXTURE_WRAP_S => one(Value::Int(i64::from(p.wrap_s))),
        GL_TEXTURE_WRAP_T => one(Value::Int(i64::from(p.wrap_t))),
        GL_TEXTURE_WRAP_R => one(Value::Int(i64::from(p.wrap_r))),
        GL_TEXTURE_MIN_LOD => one(Value::Float(f64::from(p.min_lod))),
        GL_TEXTURE_MAX_LOD => one(Value::Float(f64::from(p.max_lod))),
        GL_TEXTURE_LOD_BIAS => one(Value::Float(f64::from(p.lod_bias))),
        GL_TEXTURE_REDUCTION_MODE_ARB => one(Value::Int(i64::from(p.reduction_mode))),
        GL_TEXTURE_CUBE_MAP_SEAMLESS if !es => one(Value::Int(i64::from(p.cube_seamless))),
        GL_TEXTURE_SRGB_DECODE_ => one(Value::Int(i64::from(p.srgb_decode))),
        GL_TEXTURE_COMPARE_MODE => one(Value::Int(i64::from(p.compare_mode))),
        GL_TEXTURE_COMPARE_FUNC => one(Value::Int(i64::from(p.compare_func))),
        GL_TEXTURE_MAX_ANISOTROPY => one(Value::Float(f64::from(p.max_anisotropy))),
        GL_TEXTURE_BORDER_COLOR => Some(border_color_out(p, variant, clamp_border)),
        _ => None,
    }
}

fn texture_param_value(tex: &Texture, pname: GLenum, variant: ParamVariant, cmd: &str, compat: bool, es: bool, clamp_border: bool) -> GlResult<Values> {
    let p = &tex.params;
    if let Some(v) = sampler_state_value(p, pname, variant, es, clamp_border) {
        return Ok(v);
    }
    let i = |x: i64| Ok(ints(&[x]));
    match pname {
        GL_TEXTURE_BASE_LEVEL => return i(i64::from(p.base_level)),
        GL_TEXTURE_MAX_LEVEL => return i(i64::from(p.max_level)),
        GL_TEXTURE_SWIZZLE_R | GL_TEXTURE_SWIZZLE_G | GL_TEXTURE_SWIZZLE_B | GL_TEXTURE_SWIZZLE_A => {
            return i(i64::from(p.swizzle[(pname - GL_TEXTURE_SWIZZLE_R) as usize]))
        }
        GL_TEXTURE_SWIZZLE_RGBA => return Ok(ints(&p.swizzle.map(i64::from))),
        GL_DEPTH_STENCIL_TEXTURE_MODE => return i(i64::from(p.depth_stencil_mode)),
        GL_DEPTH_TEXTURE_MODE_ if compat => return i(i64::from(p.depth_texture_mode.unwrap_or(0x1909))),
        GL_GENERATE_MIPMAP_ if compat => return i(i64::from(p.generate_mipmap)),
        GL_TEXTURE_PRIORITY_ if compat => return Ok(Values::new(&[Value::Float(f64::from(p.priority.unwrap_or(1.0)))])),
        GL_TEXTURE_RESIDENT_ if compat => return i(1),
        GL_TEXTURE_IMMUTABLE_FORMAT => return i(i64::from(tex.immutable)),
        // EXT_texture_storage_compression: the storage is never compressed.
        GL_SURFACE_COMPRESSION_EXT => return i(i64::from(GL_SURFACE_COMPRESSION_FIXED_RATE_NONE_EXT)),
        GL_TEXTURE_IMMUTABLE_LEVELS => return i(i64::from(tex.immutable_levels)),
        GL_TEXTURE_SPARSE_ARB | GL_VIRTUAL_PAGE_SIZE_INDEX_ARB | GL_NUM_SPARSE_LEVELS_ARB => return i(tex.sparse_param_get(pname).unwrap_or(0)),
        // GL 4.6 8.26: image unit formats are matched by texel size for textures the GL allocates.
        GL_IMAGE_FORMAT_COMPATIBILITY_TYPE => return i(i64::from(GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE)),
        GL_TEXTURE_TARGET => return i(i64::from(tex.target)),
        GL_TEXTURE_VIEW_MIN_LEVEL => return i(tex.view_of.map_or(0, |v| i64::from(v.min_level))),
        // GL 4.6 8.18: TexStorage* sets NUM_LEVELS / NUM_LAYERS of the whole texture (mutable textures report 0).
        GL_TEXTURE_VIEW_NUM_LEVELS => {
            return i(tex.view_of.map_or(if tex.immutable { i64::from(tex.immutable_levels) } else { 0 }, |v| i64::from(v.num_levels)))
        }
        GL_TEXTURE_VIEW_MIN_LAYER => return i(tex.view_of.map_or(0, |v| i64::from(v.min_layer))),
        GL_TEXTURE_VIEW_NUM_LAYERS => {
            if let Some(v) = tex.view_of {
                return i(i64::from(v.num_layers));
            }
            if !tex.immutable {
                return i(0);
            }
            return i(match tex.target {
                GL_TEXTURE_CUBE_MAP => 6,
                GL_TEXTURE_3D => 1,
                _ => i64::from(tex.depth.max(1)),
            });
        }
        _ => {}
    }
    Err(GlError::invalid_enum(format!("{cmd}: invalid parameter 0x{pname:X}")))
}

fn gpu_components(f: TextureFormat) -> i64 {
    use TextureFormat as T;
    match f {
        T::R8Unorm | T::R8Snorm | T::R8Uint | T::R8Sint | T::R16Unorm | T::R16Snorm | T::R16Uint | T::R16Sint | T::R16Float | T::R32Float
        | T::R32Uint | T::R32Sint => 1,
        T::Rg8Unorm | T::Rg8Snorm | T::Rg8Uint | T::Rg8Sint | T::Rg16Unorm | T::Rg16Snorm | T::Rg16Uint | T::Rg16Sint | T::Rg16Float
        | T::Rg32Float | T::Rg32Uint | T::Rg32Sint => 2,
        T::Rg11b10Ufloat | T::Rgb9e5Ufloat => 3,
        _ => 4,
    }
}

/// GL component sizes (red, green, blue, alpha) of a format: the storage precision, except for packed and
/// 10 / 12-bit formats.
pub(crate) fn component_sizes(info: &FormatInfo) -> [i64; 4] {
    if info.depth || info.stencil {
        return [0; 4];
    }
    let n = i64::from(info.components);
    let fill = |b: i64| -> [i64; 4] { std::array::from_fn(|k| if (k as i64) < n { b } else { 0 }) };
    match info.internal {
        GL_RGB10_A2 | GL_RGB10_A2UI => return [10, 10, 10, 2],
        GL_R11F_G11F_B10F => return [11, 11, 10, 0],
        GL_RGB9_E5 => return [9, 9, 9, 0],
        GL_RGB10 => return fill(10),
        GL_RGB12 | GL_RGBA12 => return fill(12),
        // (What the storage holds them in does not change what they are.)
        GL_R16 | GL_R16_SNORM | GL_RG16 | GL_RG16_SNORM | GL_RGB16 | GL_RGB16_SNORM | GL_RGBA16 | GL_RGBA16_SNORM => return fill(16),
        GL_R8_SNORM | GL_RG8_SNORM | GL_RGB8_SNORM | GL_RGBA8_SNORM => return fill(8),
        _ => {}
    }
    // (S3TC: 4 bits, as Mesa reports their approximate component precision; DXT3's explicit alpha is 4 bits.)
    if info.compressed.is_some() {
        // (The block format, also of a texture holding decoded texels on a device without it.)
        let block = crate::formats::base_format_info(info.internal).filter(|b| b.compressed.is_some()).map_or(info.gpu, |b| b.gpu);
        let name = block.as_str();
        return fill(if name.starts_with("bc1-") || name.starts_with("bc2-") || name.starts_with("bc3-") {
            4
        } else if info.kind == ComponentKind::Float {
            16
        } else {
            8
        });
    }
    fill((i64::from(info.bytes_per_texel) * 8 + gpu_components(info.gpu) / 2) / gpu_components(info.gpu))
}

fn component_type(kind: ComponentKind) -> GLenum {
    match kind {
        ComponentKind::Unorm => GL_UNSIGNED_NORMALIZED,
        ComponentKind::Snorm => GL_SIGNED_NORMALIZED,
        ComponentKind::Float => GL_FLOAT,
        ComponentKind::Uint => GL_UNSIGNED_INT,
        ComponentKind::Sint => GL_INT,
    }
}

/// Sizes and types of an image's components (`GL_TEXTURE_RED_SIZE` .. `GL_TEXTURE_SHARED_SIZE`, `GL_TEXTURE_*_TYPE`;
/// compatibility profile: the luminance / intensity ones), as `glGetTexLevelParameter` and `glGetInternalformativ`
/// report them; `None` for other pnames.
pub(crate) fn image_component_param(info: Option<&FormatInfo>, pname: GLenum, compat: bool) -> Option<i64> {
    const LUM_SIZE: GLenum = 0x8060;
    const INT_SIZE: GLenum = 0x8061;
    const LUM_TYPE: GLenum = 0x8C14;
    const INT_TYPE: GLenum = 0x8C15;
    if compat {
        if let Some(i) = info.filter(|i| i.legacy.is_some()) {
            // (Compressed LATC / 3DC: the 8 bits of their RGTC channels.)
            let bits = if i.compressed.is_some() { 8 } else { (i64::from(i.bytes_per_texel) * 8) / i64::from(i.components.max(1)) };
            let base = i.legacy.expect("filtered").base;
            let lum = base == 0x1909 || base == 0x190A;
            let alpha = base == GL_ALPHA || base == 0x190A;
            let inten = base == 0x8049;
            let ty = i64::from(component_type(i.kind));
            match pname {
                GL_TEXTURE_RED_SIZE | GL_TEXTURE_GREEN_SIZE | GL_TEXTURE_BLUE_SIZE => return Some(0),
                GL_TEXTURE_ALPHA_SIZE => return Some(if alpha { bits } else { 0 }),
                LUM_SIZE => return Some(if lum { bits } else { 0 }),
                INT_SIZE => return Some(if inten { bits } else { 0 }),
                GL_TEXTURE_RED_TYPE | GL_TEXTURE_GREEN_TYPE | GL_TEXTURE_BLUE_TYPE => return Some(i64::from(GL_NONE)),
                GL_TEXTURE_ALPHA_TYPE => return Some(if alpha { ty } else { i64::from(GL_NONE) }),
                LUM_TYPE => return Some(if lum { ty } else { i64::from(GL_NONE) }),
                INT_TYPE => return Some(if inten { ty } else { i64::from(GL_NONE) }),
                _ => {}
            }
        }
        match pname {
            LUM_SIZE | INT_SIZE => return Some(0),
            LUM_TYPE | INT_TYPE => return Some(i64::from(GL_NONE)),
            _ => {}
        }
    }
    match pname {
        GL_TEXTURE_RED_TYPE | GL_TEXTURE_GREEN_TYPE | GL_TEXTURE_BLUE_TYPE | GL_TEXTURE_ALPHA_TYPE | GL_TEXTURE_DEPTH_TYPE => {
            let none = i64::from(GL_NONE);
            let Some(info) = info else { return Some(none) };
            if pname == GL_TEXTURE_DEPTH_TYPE {
                if !info.depth {
                    return Some(none);
                }
                return Some(i64::from(if info.internal == GL_DEPTH_COMPONENT32F || info.internal == GL_DEPTH32F_STENCIL8 {
                    GL_FLOAT
                } else {
                    GL_UNSIGNED_NORMALIZED
                }));
            }
            let which = [GL_TEXTURE_RED_TYPE, GL_TEXTURE_GREEN_TYPE, GL_TEXTURE_BLUE_TYPE, GL_TEXTURE_ALPHA_TYPE].iter().position(|&p| p == pname);
            if component_sizes(info)[which.unwrap_or(0)] == 0 {
                return Some(none);
            }
            Some(i64::from(component_type(info.kind)))
        }
        GL_TEXTURE_RED_SIZE | GL_TEXTURE_GREEN_SIZE | GL_TEXTURE_BLUE_SIZE | GL_TEXTURE_ALPHA_SIZE => {
            let Some(info) = info else { return Some(0) };
            let k = [GL_TEXTURE_RED_SIZE, GL_TEXTURE_GREEN_SIZE, GL_TEXTURE_BLUE_SIZE, GL_TEXTURE_ALPHA_SIZE].iter().position(|&p| p == pname).unwrap_or(0);
            Some(component_sizes(info)[k])
        }
        GL_TEXTURE_DEPTH_SIZE => Some(match info {
            Some(i) if i.depth => match i.gpu {
                TextureFormat::Depth16Unorm => 16,
                TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8 => 24,
                _ => 32,
            },
            _ => 0,
        }),
        GL_TEXTURE_STENCIL_SIZE => Some(if info.is_some_and(|i| i.stencil) { 8 } else { 0 }),
        GL_TEXTURE_SHARED_SIZE => Some(if info.is_some_and(|i| i.gpu == TextureFormat::Rgb9e5Ufloat) { 5 } else { 0 }),
        _ => None,
    }
}

/// The values of texture parameters `p` as words (floats by their bits): what [`Context::texture_params_changed`] numbers.
fn params_words(p: &TextureParams) -> [u32; 35] {
    let f = |v: f32| v.to_bits();
    let d = |v: f64| [v.to_bits() as u32, (v.to_bits() >> 32) as u32];
    let o = |v: Option<u32>| [u32::from(v.is_some()), v.unwrap_or(0)];
    let b = p.border_color.map(d);
    let kind = match p.border_kind {
        BorderKind::Float => 0,
        BorderKind::Int => 1,
        BorderKind::Uint => 2,
    };
    let dtm = o(p.depth_texture_mode);
    let pri = o(p.priority.map(f));
    [
        p.min_filter, p.mag_filter, p.wrap_s, p.wrap_t, p.wrap_r, f(p.min_lod), f(p.max_lod), f(p.lod_bias), p.base_level as u32, p.max_level as u32,
        p.compare_mode, p.compare_func, f(p.max_anisotropy), p.reduction_mode, u32::from(p.cube_seamless), p.srgb_decode, b[0][0], b[0][1], b[1][0], b[1][1],
        b[2][0], b[2][1], b[3][0], b[3][1], kind, p.swizzle[0], p.swizzle[1], p.swizzle[2], p.swizzle[3], p.depth_stencil_mode,
        dtm[0], dtm[1], u32::from(p.generate_mipmap), pri[0], pri[1],
    ]
}

/// The most parameter values a context numbers (see [`Context::texture_params_changed`]); past them, changes move the
/// state generation of the draw templates.
const PARAM_IDS_MAX: usize = 4096;

impl Context {
    /// After `glTexParameter*` changed the parameters of `tex` (from `before`). The draw templates key the textures
    /// they sample with their parameters' number (`Texture::params_id`: values numbered by this context, the same
    /// values the same number), so a change of the sampler state of a texture leaves the templates of the other
    /// textures, and the templates of this texture's earlier values, valid. The state generation moves instead (all
    /// templates are invalid) when the texture's number was not that of its values (a new texture, or parameters set
    /// by other commands, which move the generation themselves), when the base or max level changed (they also decide
    /// what a framebuffer attachment of the texture is), when other contexts share the texture, or when the numbers run
    /// out.
    pub(crate) fn texture_params_changed(&mut self, tex: &mut Texture, before: &TextureParams) {
        let known = tex.params_id != 0 && self.draw.param_ids.get(&params_words(before)) == Some(&tex.params_id);
        let id = self.texture_params_id(&tex.params);
        tex.params_id = id;
        let keyed = known && id != 0 && before.base_level == tex.params.base_level && before.max_level == tex.params.max_level && !self.share.has_shared_contexts();
        if !keyed {
            crate::planlog::internal_move("texture parameter change");
            self.move_template_gen();
        }
    }

    /// The number of parameter values `p` (see [`Context::texture_params_changed`]); 0 when the numbers ran out.
    fn texture_params_id(&mut self, p: &TextureParams) -> u32 {
        let w = params_words(p);
        if let Some(&id) = self.draw.param_ids.get(&w) {
            return id;
        }
        if self.draw.param_ids.len() >= PARAM_IDS_MAX {
            return 0;
        }
        let id = self.draw.param_ids.len() as u32 + 1;
        self.draw.param_ids.insert(w, id);
        id
    }

    fn compat_es(&self) -> (bool, bool) {
        (self.attribs.profile == Profile::Compatibility, self.attribs.profile == Profile::Es)
    }

    /// `glTexParameter*` and `glTextureParameter*`. `values` holds [`param_len`] values (at least one).
    pub fn tex_parameter(&mut self, r: TexRef, pname: GLenum, values: &[f64], variant: ParamVariant) -> GlResult<()> {
        // APPLE_texture_range: the storage hint is kept by `legacy_arrays.rs`.
        if let (TexRef::Bound(target), GL_TEXTURE_STORAGE_HINT_APPLE) = (r, pname) {
            return self.texture_storage_hint(target, values[0] as i32);
        }
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = param_cmd(dsa, variant, false);
        let compat_es = self.compat_es();
        if let TexRef::Bound(target) = r {
            if !tex_param_target(target) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
            }
        }
        self.with_texture(r, cmd, |ctx, tex| {
            if ctx.texture_bindless_locked(tex.name) {
                return Err(GlError::invalid_operation(format!("{cmd}: a bindless handle references the texture")));
            }
            if dsa {
                // glTextureParameter* report target restrictions as INVALID_OPERATION (glTexParameter*: INVALID_ENUM).
                if tex.target == GL_TEXTURE_BUFFER {
                    return Err(GlError::invalid_operation(format!("{cmd}: buffer textures have no parameters")));
                }
                if is_multisample_target(tex.target) && is_sampler_state(pname) {
                    return Err(GlError::invalid_operation(format!("{cmd}: multisample textures have no sampler state")));
                }
            }
            if let Some(r) = tex.sparse_param_set(pname, values, cmd) {
                crate::planlog::internal_move("sparse parameter");
                ctx.move_template_gen();
                return r;
            }
            let target = tex.target;
            let before = tex.params.clone();
            set_param(&mut tex.params, pname, values, cmd, false, variant, target, compat_es)?;
            clamp_immutable_levels(tex, pname);
            // (The command leaves the draw templates valid unless it changed the texture: see the dispatcher's
            // `TEMPLATE_SAFE_PREFIXES`.)
            if tex.params != before {
                ctx.texture_params_changed(tex, &before);
            }
            Ok(())
        })
    }

    /// `glGetTexParameter*` and `glGetTextureParameter*` (`variant`: `Iv`, `Fv`, `Iiv` or `Iuiv`).
    pub fn get_tex_parameter(&mut self, r: TexRef, pname: GLenum, variant: ParamVariant) -> GlResult<Values> {
        if let (TexRef::Bound(target), GL_TEXTURE_STORAGE_HINT_APPLE) = (r, pname) {
            return Ok(Values::new(&[Value::Enum(self.texture_storage_hint_value(target)?)]));
        }
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = param_cmd(dsa, variant, true);
        let (compat, es) = self.compat_es();
        if let TexRef::Bound(target) = r {
            if !tex_param_target(target) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
            }
        }
        let clamp_border = self.border_query_clamped();
        self.with_texture(r, cmd, |_, tex| {
            if dsa && tex.target == GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_operation(format!("{cmd}: buffer textures have no parameters")));
            }
            texture_param_value(tex, pname, variant, cmd, compat, es, clamp_border)
        })
    }

    /// `glGetTexLevelParameter*` / `glGetTextureLevelParameter*`. For the bound form `target` is the image target
    /// (cube faces, not `GL_TEXTURE_CUBE_MAP`); for the named form pass the texture's own via `TexRef::Named`.
    pub fn get_tex_level_parameter(&mut self, r: TexRef, level: i32, pname: GLenum) -> GlResult<Values> {
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = if dsa { "glGetTextureLevelParameteriv" } else { "glGetTexLevelParameteriv" };
        let (compat, _) = self.compat_es();
        let image_target = if let TexRef::Bound(t) = r { t } else { 0 };
        if self.is_proxy_target(image_target) {
            return self.proxy_level_parameter(image_target, level, pname);
        }
        // GL_TEXTURE_CUBE_MAP itself is not accepted (its faces are).
        if image_target == GL_TEXTURE_CUBE_MAP {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        // Buffer textures size themselves from their buffer: read it outside the texture lock.
        let buffer = self.with_texture(r, cmd, |_, t| Ok(if t.target == GL_TEXTURE_BUFFER { t.buffer } else { None }))?;
        let buffer_size = buffer.and_then(|b| self.buffer_gpu(b.buffer)).map(|g| g.2);
        let limits = self.tex_limits();
        self.with_texture(r, cmd, |ctx, tex| {
            let target = if dsa { tex.target } else { image_target };
            if level < 0 || (level as u32) > ctx.max_level_index(target) {
                return Err(GlError::invalid_value(format!("{cmd}: invalid level {level}")));
            }
            let level = level as u32;
            let is_buffer = tex.target == GL_TEXTURE_BUFFER;
            let face = if is_cube_face(target) { tex.cube_faces.get(&(level * 6 + cube_face_index(target))).copied() } else { None };
            // Mutable cube faces are specified independently. An absent face must
            // not inherit another face's level dimensions or format.
            let mut li = if is_cube_face(target) && !tex.immutable {
                face
            } else {
                face.or_else(|| tex.level_info(level).copied()).or_else(|| tex.orphan_levels.get(&level).copied())
            };
            if is_buffer {
                li = None;
                if let Some(bt) = buffer.filter(|b| b.buffer != 0) {
                    let texel = buffer_texel_size(bt.internal_format);
                    let total = bt.size.or(buffer_size).unwrap_or(0);
                    let count = total.checked_div(texel).map_or(0, |n| n.min(limits.buffer_texels));
                    li = Some(super::LevelInfo::new(count as u32, 1, 1, bt.internal_format));
                }
            }
            let info = li.and_then(|l| ctx.format_of(l.internal_format));
            if let Some(v) = image_component_param(info.as_ref(), pname, compat) {
                return Ok(ints(&[v]));
            }
            // Images specified with a border report the sizes with it (compatibility profile, see `border.rs`).
            let border = li.map_or(0, |l| i64::from(l.border));
            if compat && pname == 0x1005 {
                return Ok(ints(&[border]));
            }
            let b2 = border * 2;
            let is_1d = matches!(tex.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY);
            let v = match pname {
                GL_TEXTURE_WIDTH => li.map_or(0, |l| i64::from(l.width) + b2),
                GL_TEXTURE_HEIGHT => li.map_or(0, |l| i64::from(l.height) + if is_1d { 0 } else { b2 }),
                GL_TEXTURE_DEPTH => li.map_or(0, |l| i64::from(l.depth) + if tex.target == GL_TEXTURE_3D { b2 } else { 0 }),
                GL_TEXTURE_INTERNAL_FORMAT => match li {
                    Some(l) => i64::from(l.generic_compressed.and_then(super::image::generic_compressed_base).unwrap_or(l.internal_format)),
                    None => i64::from(if is_buffer { GL_R8 } else { GL_RGBA }),
                },
                GL_TEXTURE_SAMPLES => {
                    if tex.samples > 1 {
                        i64::from(tex.samples)
                    } else {
                        0
                    }
                }
                // NV_texture_multisample: the coverage samples of a multisample texture, and its color samples.
                GL_TEXTURE_COVERAGE_SAMPLES_NV if !ctx.is_es() => {
                    if tex.samples > 1 { i64::from(tex.coverage_samples.max(tex.samples)) } else { 0 }
                }
                GL_TEXTURE_COLOR_SAMPLES_NV if !ctx.is_es() => {
                    if tex.samples > 1 { i64::from(tex.samples) } else { 0 }
                }
                GL_TEXTURE_FIXED_SAMPLE_LOCATIONS => i64::from(tex.fixed_sample_locations),
                GL_TEXTURE_COMPRESSED => i64::from(info.is_some_and(|i| i.compressed.is_some())),
                GL_TEXTURE_COMPRESSED_IMAGE_SIZE => match (info, li) {
                    (Some(i), Some(l)) if i.compressed.is_some() => crate::formats::compressed_image_size(&i, l.width, l.height, l.depth) as i64,
                    _ => return Err(GlError::invalid_operation(format!("{cmd}: the image is not compressed"))),
                },
                GL_TEXTURE_BUFFER_OFFSET => tex.buffer.map_or(0, |b| b.offset as i64),
                GL_TEXTURE_BUFFER_SIZE => buffer.map_or(0, |b| b.size.or(buffer_size).unwrap_or(0) as i64),
                GL_TEXTURE_BUFFER_DATA_STORE_BINDING => i64::from(tex.buffer_name()),
                _ => return Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
            };
            Ok(ints(&[v]))
        })
    }
}

/// Bytes per texel of a buffer texture format (GL 4.6 table 8.16); 0 if invalid.
pub(crate) fn buffer_texel_size(f: GLenum) -> u64 {
    match f {
        GL_R8 | GL_R8I | GL_R8UI => 1,
        GL_R16 | GL_R16F | GL_R16I | GL_R16UI | GL_RG8 | GL_RG8I | GL_RG8UI => 2,
        GL_R32F | GL_R32I | GL_R32UI | GL_RG16 | GL_RG16F | GL_RG16I | GL_RG16UI | GL_RGBA8 | GL_RGBA8I | GL_RGBA8UI => 4,
        GL_RG32F | GL_RG32I | GL_RG32UI | GL_RGBA16 | GL_RGBA16F | GL_RGBA16I | GL_RGBA16UI => 8,
        GL_RGB32F | GL_RGB32I | GL_RGB32UI => 12,
        GL_RGBA32F | GL_RGBA32I | GL_RGBA32UI => 16,
        _ => 0,
    }
}

/// Targets accepted by `glTexParameter*` / `glGetTexParameter*` (no cube faces, no buffer textures).
fn tex_param_target(t: GLenum) -> bool {
    matches!(
        t,
        GL_TEXTURE_1D
            | GL_TEXTURE_2D
            | GL_TEXTURE_3D
            | GL_TEXTURE_1D_ARRAY
            | GL_TEXTURE_2D_ARRAY
            | GL_TEXTURE_RECTANGLE
            | GL_TEXTURE_CUBE_MAP
            | GL_TEXTURE_CUBE_MAP_ARRAY
            | GL_TEXTURE_2D_MULTISAMPLE
            | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
    )
}

/// ARB_texture_storage: the base level of an immutable-format texture is clamped to `[0, levels - 1]` and the max
/// level to `[base, levels - 1]` (stored clamped, as drivers do: queries return the clamped values).
fn clamp_immutable_levels(tex: &mut Texture, pname: GLenum) {
    if !tex.immutable || (pname != GL_TEXTURE_BASE_LEVEL && pname != GL_TEXTURE_MAX_LEVEL) {
        return;
    }
    let n = tex.view_of.map_or(tex.immutable_levels, |v| v.num_levels) as i32;
    if n == 0 {
        return;
    }
    let p = &mut tex.params;
    p.base_level = p.base_level.clamp(0, n - 1);
    p.max_level = p.max_level.clamp(p.base_level, n - 1);
}

fn param_cmd(dsa: bool, variant: ParamVariant, get: bool) -> &'static str {
    use ParamVariant::*;
    match (get, dsa, variant) {
        (false, false, I) => "glTexParameteri",
        (false, false, F) => "glTexParameterf",
        (false, false, Iv) => "glTexParameteriv",
        (false, false, Fv) => "glTexParameterfv",
        (false, false, Iiv) => "glTexParameterIiv",
        (false, false, Iuiv) => "glTexParameterIuiv",
        (false, true, I) => "glTextureParameteri",
        (false, true, F) => "glTextureParameterf",
        (false, true, Iv) => "glTextureParameteriv",
        (false, true, Fv) => "glTextureParameterfv",
        (false, true, Iiv) => "glTextureParameterIiv",
        (false, true, Iuiv) => "glTextureParameterIuiv",
        (true, false, Fv) => "glGetTexParameterfv",
        (true, false, Iiv) => "glGetTexParameterIiv",
        (true, false, Iuiv) => "glGetTexParameterIuiv",
        (true, false, _) => "glGetTexParameteriv",
        (true, true, Fv) => "glGetTextureParameterfv",
        (true, true, Iiv) => "glGetTextureParameterIiv",
        (true, true, Iuiv) => "glGetTextureParameterIuiv",
        (true, true, _) => "glGetTextureParameteriv",
    }
}
