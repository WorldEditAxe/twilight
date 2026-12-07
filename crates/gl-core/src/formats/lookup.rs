//! Internal format lookup: feature-aware format info, renderability and multisample queries,
//! `resolve_internal_format` (unsized internal formats).

use gpu::{Feature, Features, TextureFormat};

use super::client::client_pixel_size;
use super::table::{entry, unsized_snorm, FormatInfo, INTEGER_FORMATS};
use crate::enums::*;
use crate::types::GLenum;

/// The format info of a sized internal format for a device with `features`.
///
/// When the preferred GPU format needs an absent optional feature and the table has a fallback, the fallback
/// is returned (16-bit normalized formats -> 32-bit float, which holds every value exactly, `DEPTH32F_STENCIL8` -> `depth24plus-stencil8`).
/// Present features upgrade capabilities: `rg11b10ufloat-renderable` makes `R11F_G11F_B10F` renderable,
/// `texture-formats-tier1` the snorm8 formats, `float32-blendable` / `float32-filterable` the 32-bit float
/// color formats. `None` for an unknown internal format (including unsized ones: see
/// [`resolve_internal_format`]).
pub fn format_info(internal: GLenum, features: Features) -> Option<FormatInfo> {
    let e = entry(internal)?;
    if e.info.compressed.is_some() {
        return Some(super::compressed::for_features(&e.info, features));
    }
    let mut info = match (e.fallback, e.info.required_feature) {
        (Some(fb), Some(req)) if !features.has(req) => fb,
        _ => e.info,
    };
    match info.gpu {
        TextureFormat::Rg11b10Ufloat if features.has(Feature::Rg11b10UfloatRenderable) => {
            info.renderable = true;
            info.blendable = true;
        }
        // (Sampled and copied as it is; drawn to through a stand-in.)
        TextureFormat::Rg11b10Ufloat => info.required_feature = None,
        TextureFormat::R8Snorm | TextureFormat::Rg8Snorm | TextureFormat::Rgba8Snorm if features.has(Feature::TextureFormatsTier1) => {
            info.renderable = true;
            info.blendable = true;
        }
        TextureFormat::R32Float | TextureFormat::Rg32Float | TextureFormat::Rgba32Float if !info.depth => {
            if features.has(Feature::Float32Blendable) && info.renderable {
                info.blendable = true;
            }
            if features.has(Feature::Float32Filterable) && info.sample_type == super::SampleType::UnfilterableFloat {
                info.sample_type = super::SampleType::Float;
            }
        }
        _ => {}
    }
    Some(info)
}

/// True if `internal` is in the table of sized formats.
pub fn has_format_info(internal: GLenum) -> bool {
    entry(internal).is_some()
}

/// Renderable for GL (framebuffer attachments, renderbuffers, copies into it): the WebGPU-renderable formats
/// and `GL_RGB9_E5` (EXT_texture_shared_exponent), rendered through rgba16float stand-ins packed back into
/// rgb9e5ufloat; single-sampled only.
pub fn gl_renderable(info: &FormatInfo) -> bool {
    info.renderable || packed_render_target(info)
}

/// A format GL can render to that the device cannot: its images are drawn to through an rgba16float stand-in, whose texels are packed back into them
/// by a pass (`Context::pack_stand_in`): `GL_RGB9_E5`, and without their features `GL_R11F_G11F_B10F` and the 8-bit signed normalized formats.
pub fn packed_render_target(info: &FormatInfo) -> bool {
    !info.renderable && matches!(info.gpu, TextureFormat::Rgb9e5Ufloat | TextureFormat::Rg11b10Ufloat | TextureFormat::R8Snorm | TextureFormat::Rg8Snorm | TextureFormat::Rgba8Snorm)
}

/// The components and sign of a 16-bit normalized format held in 32-bit floats (its bits are made by a pass where a copy needs them).
pub fn norm16_held(info: &FormatInfo) -> Option<crate::passes::HeldNorm> {
    let n = match info.gpu {
        TextureFormat::R32Float => 1,
        TextureFormat::Rg32Float => 2,
        TextureFormat::Rgba32Float => 4,
        _ => return None,
    };
    let signed = match info.kind {
        super::ComponentKind::Unorm => false,
        super::ComponentKind::Snorm => true,
        _ => return None,
    };
    // (The 8-bit snorm formats multisampled in floats are not: see `held_norm`.)
    if eight_bit_snorm(info.internal) {
        return None;
    }
    Some(crate::passes::HeldNorm { format: info.gpu, n, signed, bits: 16 })
}

fn eight_bit_snorm(internal: crate::types::GLenum) -> bool {
    use crate::enums::*;
    matches!(internal, GL_R8_SNORM | GL_RG8_SNORM | GL_RGB8_SNORM | GL_RGBA8_SNORM)
}

/// A normalized format held in 32-bit floats, of 16-bit components ([`norm16_held`]) or of 8-bit ones (the snorm formats WebGPU renders only
/// with a feature, multisampled in floats: [`multisampled_info`]).
pub fn held_norm(info: &FormatInfo) -> Option<crate::passes::HeldNorm> {
    if let Some(h) = norm16_held(info) {
        return Some(h);
    }
    let n = match info.gpu {
        TextureFormat::R32Float => 1,
        TextureFormat::Rg32Float => 2,
        TextureFormat::Rgba32Float => 4,
        _ => return None,
    };
    (eight_bit_snorm(info.internal) && info.kind == super::ComponentKind::Snorm).then_some(crate::passes::HeldNorm { format: info.gpu, n, signed: true, bits: 8 })
}

/// The format of a multisampled image of `info`: a stand-in cannot be packed sample by sample, so what would need one holds 32-bit floats, which images can also store.
pub fn multisampled_info(info: FormatInfo) -> FormatInfo {
    if packed_render_target(&info) && info.gpu != TextureFormat::Rgb9e5Ufloat {
        let gpu = match info.components {
            1 => TextureFormat::R32Float,
            2 => TextureFormat::Rg32Float,
            _ => TextureFormat::Rgba32Float,
        };
        FormatInfo { gpu, bytes_per_texel: gpu.bytes_per_texel(), renderable: true, blendable: false, sample_type: super::SampleType::UnfilterableFloat, storage_access: super::StorageAccess::ReadWrite, ..info }
    } else {
        info
    }
}

/// Sample counts above 1 of a format, descending (`GL_SAMPLES` of `glGetInternalformativ`): every renderable
/// format has 2, 4, 8, 16 and 32 samples. 4 samples of formats WebGPU can multisample (see
/// [`native_multisample`]) are native; every other count is emulated with one single-sample array layer per
/// sample.
pub fn multisample_counts(info: &FormatInfo) -> &'static [u32] {
    let held = multisampled_info(*info);
    if !held.renderable || info.compressed.is_some() {
        &[]
    } else {
        &[32, 16, 8, 4, 2]
    }
}

/// WebGPU can allocate the format with 4 samples (32-bit-per-channel integer, 64/128-bit and snorm formats
/// cannot).
pub fn native_multisample(info: &FormatInfo) -> bool {
    if !info.renderable || info.compressed.is_some() {
        return false;
    }
    let f = info.gpu.as_str();
    !(f.starts_with("r32uint") || f.starts_with("r32sint") || f.starts_with("rg32") || f.starts_with("rgba32") || f.contains("snorm"))
}

/// The default client `(format, type)` pair for a sized internal format; `(0, 0)` if unknown.
pub fn default_transfer_format(internal: GLenum) -> (GLenum, GLenum) {
    entry(internal).map_or((0, 0), |e| e.transfer)
}

/// Resolves an internal format given with texture data of client `format` / `type` to a sized internal format
/// (`glTexImage*` with an unsized internal format: `RGBA` + `UNSIGNED_BYTE` -> `RGBA8`; the ES 3.x rules).
/// Sized formats resolve to themselves. 0 if the combination is invalid.
pub fn resolve_internal_format(internal: GLenum, format: GLenum, type_: GLenum) -> GLenum {
    if entry(internal).is_some() {
        return internal;
    }
    let is_depth_fmt = format == GL_DEPTH_COMPONENT || format == GL_DEPTH_STENCIL;
    let is_stencil_fmt = format == GL_STENCIL_INDEX;
    let is_int = INTEGER_FORMATS.contains(&format);
    if let Some(snorm) = unsized_snorm(internal) {
        return if client_pixel_size(format, type_) != 0 && !is_int && !is_depth_fmt && !is_stencil_fmt { snorm } else { 0 };
    }
    if client_pixel_size(format, type_) == 0 {
        return 0;
    }
    let mut base = internal;
    let mut srgb = false;
    match internal {
        GL_COMPRESSED_RED => base = GL_RED,
        GL_COMPRESSED_RG => base = GL_RG,
        GL_COMPRESSED_RGB => base = GL_RGB,
        GL_COMPRESSED_RGBA => base = GL_RGBA,
        GL_SRGB | GL_COMPRESSED_SRGB => {
            base = GL_RGB;
            srgb = true;
        }
        GL_SRGB_ALPHA | GL_COMPRESSED_SRGB_ALPHA => {
            base = GL_RGBA;
            srgb = true;
        }
        _ => {}
    }
    match base {
        GL_DEPTH_COMPONENT => {
            if !is_depth_fmt {
                return 0;
            }
            return match type_ {
                GL_FLOAT | GL_FLOAT_32_UNSIGNED_INT_24_8_REV => GL_DEPTH_COMPONENT32F,
                GL_UNSIGNED_INT | GL_INT | GL_UNSIGNED_INT_24_8 => GL_DEPTH_COMPONENT24,
                _ => GL_DEPTH_COMPONENT16,
            };
        }
        GL_DEPTH_STENCIL => {
            if !is_depth_fmt {
                return 0;
            }
            return if type_ == GL_FLOAT || type_ == GL_FLOAT_32_UNSIGNED_INT_24_8_REV { GL_DEPTH32F_STENCIL8 } else { GL_DEPTH24_STENCIL8 };
        }
        GL_STENCIL_INDEX => return if is_stencil_fmt { GL_STENCIL_INDEX8 } else { 0 },
        GL_RED | GL_RG | GL_RGB | GL_RGBA => {}
        _ => return 0,
    }
    // unsized color: integer client data needs a sized integer internal format
    if is_depth_fmt || is_stencil_fmt || is_int {
        return 0;
    }
    if srgb {
        return if base == GL_RGB { GL_SRGB8 } else { GL_SRGB8_ALPHA8 };
    }
    let pick = |r: GLenum, rg: GLenum, rgb: GLenum, rgba: GLenum| match base {
        GL_RED => r,
        GL_RG => rg,
        GL_RGB => rgb,
        _ => rgba,
    };
    match type_ {
        GL_HALF_FLOAT => pick(GL_R16F, GL_RG16F, GL_RGB16F, GL_RGBA16F),
        GL_FLOAT => pick(GL_R32F, GL_RG32F, GL_RGB32F, GL_RGBA32F),
        GL_UNSIGNED_SHORT | GL_SHORT | GL_UNSIGNED_INT | GL_INT => pick(GL_R16, GL_RG16, GL_RGB16, GL_RGBA16),
        GL_UNSIGNED_SHORT_5_6_5 | GL_UNSIGNED_SHORT_5_6_5_REV => pick(GL_R8, GL_RG8, GL_RGB565, GL_RGBA8),
        GL_UNSIGNED_SHORT_4_4_4_4 | GL_UNSIGNED_SHORT_4_4_4_4_REV => pick(GL_R8, GL_RG8, GL_RGB8, GL_RGBA4),
        GL_UNSIGNED_SHORT_5_5_5_1 | GL_UNSIGNED_SHORT_1_5_5_5_REV => pick(GL_R8, GL_RG8, GL_RGB8, GL_RGB5_A1),
        GL_UNSIGNED_INT_10_10_10_2 | GL_UNSIGNED_INT_2_10_10_10_REV => pick(GL_R16, GL_RG16, GL_RGB10, GL_RGB10_A2),
        GL_UNSIGNED_INT_10F_11F_11F_REV => pick(GL_R16F, GL_RG16F, GL_R11F_G11F_B10F, GL_RGBA16F),
        GL_UNSIGNED_INT_5_9_9_9_REV => pick(GL_R16F, GL_RG16F, GL_RGB9_E5, GL_RGBA16F),
        // UNSIGNED_BYTE, BYTE, 3_3_2, 8_8_8_8 ...
        _ => pick(GL_R8, GL_RG8, GL_RGB8, GL_RGBA8),
    }
}
