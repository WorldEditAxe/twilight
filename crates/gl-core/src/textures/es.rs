//! OpenGL ES 3.2 texture image formats (ES 3.2 tables 8.2 - 8.4 and the extensions the TS engine advertises):
//! which `(internal format, format, type)` combinations `glTexImage*` / `glTexSubImage*` accept (port of
//! `src/gl/es.ts`).

use std::collections::HashMap;
use std::sync::LazyLock;

use crate::enums::*;
use crate::formats::FormatInfo;
use crate::framebuffers::component_sizes;
use crate::types::GLenum;

const LUMINANCE: GLenum = 0x1909;
const LUMINANCE_ALPHA: GLenum = 0x190A;
/// OES_texture_half_float's `HALF_FLOAT_OES` (the same data as `HALF_FLOAT`).
pub(crate) const HALF_FLOAT_OES: GLenum = 0x8D61;

/// EXT_texture_format_BGRA8888: `BGRA_EXT` is both an unsized internal format and a client format (with
/// `UNSIGNED_BYTE` data); `BGRA8_EXT` is the sized one. Both are stored as RGBA8 (the upload swizzles).
pub(crate) fn bgra_storage(internal: GLenum) -> Option<GLenum> {
    matches!(internal, GL_BGRA_EXT | GL_BGRA8_EXT).then_some(GL_RGBA8)
}

const LEGACY_FORMATS: [GLenum; 3] = [GL_ALPHA, LUMINANCE, LUMINANCE_ALPHA];

/// The unsized format a sized legacy storage format of an ES texture stands for.
pub(crate) fn legacy_sized(f: GLenum) -> GLenum {
    match f {
        0x8040 => LUMINANCE,
        0x803C => GL_ALPHA,
        0x8045 => LUMINANCE_ALPHA,
        f => f,
    }
}

/// Client pixel formats of OpenGL ES 3.2 (texture uploads).
pub(crate) fn client_format_ok(f: GLenum) -> bool {
    matches!(
        f,
        GL_RED
            | GL_RED_INTEGER
            | GL_RG
            | GL_RG_INTEGER
            | GL_RGB
            | GL_RGB_INTEGER
            | GL_RGBA
            | GL_RGBA_INTEGER
            | GL_DEPTH_COMPONENT
            | GL_DEPTH_STENCIL
            | GL_STENCIL_INDEX
            | GL_ALPHA
            | LUMINANCE
            | LUMINANCE_ALPHA
            | GL_BGRA_EXT
    )
}

/// `glReadPixels` formats of OpenGL ES 3.2 (color formats only; BGRA_EXT is an upload format of
/// EXT_texture_format_BGRA8888, not a read format: EXT_read_format_bgra is not advertised).
pub(crate) fn es_read_format_ok(f: GLenum) -> bool {
    client_format_ok(f) && !matches!(f, GL_DEPTH_COMPONENT | GL_DEPTH_STENCIL | GL_STENCIL_INDEX | GL_BGRA_EXT)
}

/// Client pixel types of OpenGL ES 3.2.
pub(crate) fn client_type_ok(t: GLenum) -> bool {
    matches!(
        t,
        GL_UNSIGNED_BYTE
            | GL_BYTE
            | GL_UNSIGNED_SHORT
            | GL_SHORT
            | GL_UNSIGNED_INT
            | GL_INT
            | GL_HALF_FLOAT
            | GL_FLOAT
            | GL_UNSIGNED_SHORT_5_6_5
            | GL_UNSIGNED_SHORT_4_4_4_4
            | GL_UNSIGNED_SHORT_5_5_5_1
            | GL_UNSIGNED_INT_2_10_10_10_REV
            | GL_UNSIGNED_INT_10F_11F_11F_REV
            | GL_UNSIGNED_INT_5_9_9_9_REV
            | GL_UNSIGNED_INT_24_8
            | GL_FLOAT_32_UNSIGNED_INT_24_8_REV
            | HALF_FLOAT_OES
    )
}

type Combos = HashMap<GLenum, Vec<(GLenum, GLenum)>>;

/// Valid `internalformat -> [(format, type)]` combinations.
static COMBOS: LazyLock<Combos> = LazyLock::new(build);

fn build() -> Combos {
    let mut m: Combos = HashMap::new();
    let mut add = |internal: GLenum, format: GLenum, types: &[GLenum]| {
        let e = m.entry(internal).or_default();
        for &t in types {
            e.push((format, t));
        }
    };
    let (ub, b, us, s, ui, i, hf, f) =
        (GL_UNSIGNED_BYTE, GL_BYTE, GL_UNSIGNED_SHORT, GL_SHORT, GL_UNSIGNED_INT, GL_INT, GL_HALF_FLOAT, GL_FLOAT);
    // Unsized (table 8.3).
    add(GL_RGBA, GL_RGBA, &[ub, GL_UNSIGNED_SHORT_4_4_4_4, GL_UNSIGNED_SHORT_5_5_5_1]);
    add(GL_RGB, GL_RGB, &[ub, GL_UNSIGNED_SHORT_5_6_5]);
    for l in LEGACY_FORMATS {
        add(l, l, &[ub]);
    }
    // OES_texture_float / OES_texture_half_float: unsized floating-point images.
    for fm in [GL_RGBA, GL_RGB, GL_RG, GL_RED, GL_ALPHA, LUMINANCE, LUMINANCE_ALPHA] {
        add(fm, fm, &[HALF_FLOAT_OES, f]);
    }
    // EXT_texture_type_2_10_10_10_REV: RGB / RGBA images from packed 10-bit data.
    add(GL_RGBA, GL_RGBA, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_RGB, GL_RGB, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    // OES_required_internalformat: the sized legacy formats (ALPHA8, LUMINANCE8, LUMINANCE8_ALPHA8, LUMINANCE4_ALPHA4),
    // RGB10_EXT / RGB10_A2 (with EXT_texture_type_2_10_10_10_REV) and the 24 / 32-bit depth formats of OES_depth24 / 32.
    add(0x803C, GL_ALPHA, &[ub]);
    add(0x8040, LUMINANCE, &[ub]);
    add(0x8045, LUMINANCE_ALPHA, &[ub]);
    add(0x8043, LUMINANCE_ALPHA, &[ub]);
    add(GL_RGB10, GL_RGB, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_RGB8, GL_RGB, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_RGB565, GL_RGB, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_DEPTH_COMPONENT32, GL_DEPTH_COMPONENT, &[ui]);
    // OES_depth_texture / OES_packed_depth_stencil.
    add(GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, &[us, ui]);
    add(GL_DEPTH_STENCIL, GL_DEPTH_STENCIL, &[GL_UNSIGNED_INT_24_8]);
    // EXT_texture_rg and EXT_texture_sRGB_R8 / RG8.
    add(GL_RED, GL_RED, &[ub]);
    add(GL_RG, GL_RG, &[ub]);
    add(0x8FBD, GL_RED, &[ub]);
    add(0x8FBE, GL_RG, &[ub]);
    // Sized (table 8.2).
    add(GL_R8, GL_RED, &[ub]);
    add(GL_R8_SNORM, GL_RED, &[b]);
    add(GL_R16F, GL_RED, &[hf, f]);
    add(GL_R32F, GL_RED, &[f]);
    add(GL_R8UI, GL_RED_INTEGER, &[ub]);
    add(GL_R8I, GL_RED_INTEGER, &[b]);
    add(GL_R16UI, GL_RED_INTEGER, &[us]);
    add(GL_R16I, GL_RED_INTEGER, &[s]);
    add(GL_R32UI, GL_RED_INTEGER, &[ui]);
    add(GL_R32I, GL_RED_INTEGER, &[i]);
    add(GL_RG8, GL_RG, &[ub]);
    add(GL_RG8_SNORM, GL_RG, &[b]);
    add(GL_RG16F, GL_RG, &[hf, f]);
    add(GL_RG32F, GL_RG, &[f]);
    add(GL_RG8UI, GL_RG_INTEGER, &[ub]);
    add(GL_RG8I, GL_RG_INTEGER, &[b]);
    add(GL_RG16UI, GL_RG_INTEGER, &[us]);
    add(GL_RG16I, GL_RG_INTEGER, &[s]);
    add(GL_RG32UI, GL_RG_INTEGER, &[ui]);
    add(GL_RG32I, GL_RG_INTEGER, &[i]);
    add(GL_RGB8, GL_RGB, &[ub]);
    add(GL_SRGB8, GL_RGB, &[ub]);
    add(GL_RGB565, GL_RGB, &[ub, GL_UNSIGNED_SHORT_5_6_5]);
    add(GL_RGB8_SNORM, GL_RGB, &[b]);
    add(GL_R11F_G11F_B10F, GL_RGB, &[GL_UNSIGNED_INT_10F_11F_11F_REV, hf, f]);
    add(GL_RGB9_E5, GL_RGB, &[GL_UNSIGNED_INT_5_9_9_9_REV, hf, f]);
    add(GL_RGB16F, GL_RGB, &[hf, f]);
    add(GL_RGB32F, GL_RGB, &[f]);
    add(GL_RGB8UI, GL_RGB_INTEGER, &[ub]);
    add(GL_RGB8I, GL_RGB_INTEGER, &[b]);
    add(GL_RGB16UI, GL_RGB_INTEGER, &[us]);
    add(GL_RGB16I, GL_RGB_INTEGER, &[s]);
    add(GL_RGB32UI, GL_RGB_INTEGER, &[ui]);
    add(GL_RGB32I, GL_RGB_INTEGER, &[i]);
    add(GL_RGBA8, GL_RGBA, &[ub]);
    add(GL_SRGB8_ALPHA8, GL_RGBA, &[ub]);
    add(GL_RGBA8_SNORM, GL_RGBA, &[b]);
    add(GL_RGB5_A1, GL_RGBA, &[ub, GL_UNSIGNED_SHORT_5_5_5_1, GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_RGBA4, GL_RGBA, &[ub, GL_UNSIGNED_SHORT_4_4_4_4]);
    add(GL_RGB10_A2, GL_RGBA, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_RGBA16F, GL_RGBA, &[hf, f]);
    add(GL_RGBA32F, GL_RGBA, &[f]);
    add(GL_RGBA8UI, GL_RGBA_INTEGER, &[ub]);
    add(GL_RGBA8I, GL_RGBA_INTEGER, &[b]);
    add(GL_RGB10_A2UI, GL_RGBA_INTEGER, &[GL_UNSIGNED_INT_2_10_10_10_REV]);
    add(GL_RGBA16UI, GL_RGBA_INTEGER, &[us]);
    add(GL_RGBA16I, GL_RGBA_INTEGER, &[s]);
    add(GL_RGBA32I, GL_RGBA_INTEGER, &[i]);
    add(GL_RGBA32UI, GL_RGBA_INTEGER, &[ui]);
    add(GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT, &[us, ui]);
    add(GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, &[ui]);
    add(GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, &[f]);
    add(GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, &[GL_UNSIGNED_INT_24_8]);
    add(GL_DEPTH32F_STENCIL8, GL_DEPTH_STENCIL, &[GL_FLOAT_32_UNSIGNED_INT_24_8_REV]);
    // OES_texture_stencil8 (ES 3.2 core) and EXT_texture_norm16.
    add(GL_STENCIL_INDEX8, GL_STENCIL_INDEX, &[ub]);
    add(GL_R16, GL_RED, &[us]);
    add(GL_RG16, GL_RG, &[us]);
    add(GL_RGB16, GL_RGB, &[us]);
    add(GL_RGBA16, GL_RGBA, &[us]);
    add(GL_R16_SNORM, GL_RED, &[s]);
    add(GL_RG16_SNORM, GL_RG, &[s]);
    add(GL_RGB16_SNORM, GL_RGB, &[s]);
    add(GL_RGBA16_SNORM, GL_RGBA, &[s]);
    // EXT_texture_compression_rgtc and EXT_texture_compression_bptc extend table 8.2.
    add(GL_COMPRESSED_RED_RGTC1, GL_RED, &[ub]);
    add(GL_COMPRESSED_SIGNED_RED_RGTC1, GL_RED, &[b]);
    add(GL_COMPRESSED_RG_RGTC2, GL_RG, &[ub]);
    add(GL_COMPRESSED_SIGNED_RG_RGTC2, GL_RG, &[b]);
    add(GL_COMPRESSED_RGBA_BPTC_UNORM, GL_RGBA, &[ub]);
    add(GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, GL_RGBA, &[ub]);
    add(GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT, GL_RGB, &[f]);
    add(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, GL_RGB, &[f]);
    m
}

fn s3tc(internal: GLenum) -> bool {
    matches!(internal, GL_COMPRESSED_RGB_S3TC_DXT1_EXT | GL_COMPRESSED_RGBA_S3TC_DXT1_EXT
        | GL_COMPRESSED_RGBA_S3TC_DXT3_EXT | GL_COMPRESSED_RGBA_S3TC_DXT5_EXT)
}

/// `glTexImage*` argument check (ES 3.2 section 8.4.2): `GL_INVALID_ENUM` for formats / types ES does not have,
/// `GL_INVALID_VALUE` for an unknown internal format, `GL_INVALID_OPERATION` for a combination outside tables
/// 8.2 / 8.3. 0 when valid.
pub(crate) fn tex_image_error(internal: GLenum, format: GLenum, type_: GLenum) -> GLenum {
    if !client_format_ok(format) || !client_type_ok(type_) {
        return GL_INVALID_ENUM;
    }
    // EXT_texture_format_BGRA8888: the internal format must be the format, with unsigned bytes.
    if bgra_storage(internal).is_some() {
        return if format == GL_BGRA_EXT && type_ == GL_UNSIGNED_BYTE { 0 } else { GL_INVALID_OPERATION };
    }
    // EXT_texture_compression_s3tc exempts these formats from the core combination tables;
    // RGB / RGBA client data is compressed online. The upload path checks format/type compatibility.
    if s3tc(internal) {
        return if matches!(format, GL_RGB | GL_RGBA) { 0 } else { GL_INVALID_OPERATION };
    }
    match COMBOS.get(&internal) {
        None => GL_INVALID_VALUE,
        Some(c) if c.contains(&(format, type_)) => 0,
        Some(_) => GL_INVALID_OPERATION,
    }
}

/// Whether `(format, type)` is valid for uploads to a level of `internal` (`None`: unknown internal format).
pub(crate) fn tex_sub_image_ok(internal: GLenum, format: GLenum, type_: GLenum) -> Option<bool> {
    if s3tc(internal) {
        return Some(matches!(format, GL_RGB | GL_RGBA) && client_type_ok(type_));
    }
    COMBOS.get(&internal).map(|c| c.contains(&(format, type_)))
}

/// Color-renderable internal formats of OpenGL ES 3.2 (table 8.10) and the advertised color buffer extensions
/// (port of `ES_COLOR_RENDERABLE` of `src/gl/es.ts`).
pub(crate) fn es_color_renderable(f: GLenum) -> bool {
    matches!(
        f,
        GL_BGRA_EXT
            | GL_BGRA8_EXT
            | GL_R8
            | GL_RG8
            | GL_RGB8
            | GL_RGB565
            | GL_RGBA4
            | GL_RGB5_A1
            | GL_RGBA8
            | GL_RGB10_A2
            | GL_RGB10_A2UI
            | GL_SRGB8_ALPHA8
            | GL_R8I
            | GL_R8UI
            | GL_R16I
            | GL_R16UI
            | GL_R32I
            | GL_R32UI
            | GL_RG8I
            | GL_RG8UI
            | GL_RG16I
            | GL_RG16UI
            | GL_RG32I
            | GL_RG32UI
            | GL_RGBA8I
            | GL_RGBA8UI
            | GL_RGBA16I
            | GL_RGBA16UI
            | GL_RGBA32I
            | GL_RGBA32UI
            | GL_R16F
            | GL_RG16F
            | GL_RGBA16F
            | GL_R32F
            | GL_RG32F
            | GL_RGBA32F
            | GL_R11F_G11F_B10F
            | GL_RGB16F
            | GL_R16
            | GL_RG16
            | GL_RGBA16
            | GL_R8_SNORM
            | GL_RG8_SNORM
            | GL_RGBA8_SNORM
            | GL_R16_SNORM
            | GL_RG16_SNORM
            | GL_RGBA16_SNORM
    )
}

/// OpenGL ES 2.0 contexts: the 10-bit formats of EXT_texture_type_2_10_10_10_REV / OES_required_internalformat
/// exist as texture images only (the extensions make them explicitly unrenderable); ES 3.0 made RGB10_A2 renderable.
pub(crate) fn es2_unrenderable(f: GLenum) -> bool {
    matches!(f, GL_RGB10 | GL_RGB10_A2)
}

/// Depth- / stencil-renderable internal formats of OpenGL ES 3.2.
pub(crate) fn es_depth_stencil_renderable(f: GLenum) -> bool {
    matches!(
        f,
        GL_DEPTH_COMPONENT16
            | GL_DEPTH_COMPONENT24
            | GL_DEPTH_COMPONENT32
            | GL_DEPTH_COMPONENT32F
            | GL_DEPTH24_STENCIL8
            | GL_DEPTH32F_STENCIL8
            | GL_STENCIL_INDEX8
    )
}

/// Whether OpenGL ES 3.2 can render to `f` at all (a color-, depth- or stencil-renderable format).
pub(crate) fn es_renderable(f: GLenum) -> bool {
    es_color_renderable(f) || es_depth_stencil_renderable(f)
}

/// Why OpenGL ES 3.2 section 8.6 (table 8.17) forbids copying a read buffer of format `src` into the texture format
/// `dst` (`sized_request`: the application asked for a sized internal format; `unsized_base`: the unsized one
/// otherwise); `None` when the copy is allowed. Port of `esCopyTexImageError`.
pub(crate) fn copy_tex_image_error(src: &FormatInfo, dst: &FormatInfo, sized_request: bool, unsized_base: Option<GLenum>) -> Option<&'static str> {
    use crate::formats::ComponentKind;
    if src.depth || src.stencil || dst.depth || dst.stencil {
        return Some("depth and stencil images are not copied");
    }
    if dst.internal == GL_RGB9_E5 {
        return Some("RGB9_E5 is not a copy destination");
    }
    // Unsized internal formats (table 8.17's base formats) take normalized fixed-point buffers only, not RGB10_A2
    // nor sRGB ones.
    if (!sized_request || dst.legacy.is_some()) && (src.kind != ComponentKind::Unorm || src.srgb || src.internal == GL_RGB10_A2) {
        return Some("unsized internal formats need a fixed-point read buffer");
    }
    if src.srgb != dst.srgb {
        return Some("the sRGB encodings of the read buffer and the internal format differ");
    }
    if src.kind != dst.kind {
        return Some("the read buffer's component type does not match the internal format");
    }
    let ss = component_sizes(src, true);
    let mut ds = component_sizes(dst, true);
    // An unsized request (RGBA, RGB, RG, RED) needs the components of its base format.
    let base_comps = match unsized_base {
        Some(GL_RGBA) => 4,
        Some(GL_RGB) => 3,
        Some(GL_RG) => 2,
        Some(GL_RED) => 1,
        _ => 0,
    };
    if base_comps > 0 {
        ds = std::array::from_fn(|k| if k < base_comps { 8 } else { 0 });
    }
    if let Some(l) = dst.legacy {
        // LUMINANCE reads red, ALPHA alpha (ES 3.2 table 8.17).
        let bits = if ds[0] != 0 { ds[0] } else { 8 };
        let (lum, alpha) = (l.base == LUMINANCE || l.base == LUMINANCE_ALPHA, l.base == GL_ALPHA || l.base == LUMINANCE_ALPHA);
        ds = [if lum { bits } else { 0 }, 0, 0, if alpha { bits } else { 0 }];
    }
    for i in 0..4 {
        if ds[i] != 0 && ss[i] == 0 {
            return Some("the internal format has components the read buffer lacks");
        }
        if sized_request && dst.legacy.is_none() && ds[i] != 0 && ss[i] != 0 && ds[i] != ss[i] {
            return Some("the component sizes of the internal format and the read buffer differ");
        }
    }
    None
}
