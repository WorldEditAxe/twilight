//! Client pixel formats and types: per (format, type) layout descriptions and validity.

use super::table::{entry, unsized_snorm, INTEGER_FORMATS};
use crate::enums::*;
use crate::types::GLenum;

/// What a client format carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ClientKind {
    /// Color components.
    Color,
    /// Depth.
    Depth,
    /// Stencil indices.
    Stencil,
    /// Depth and stencil.
    Ds,
}

/// Packed client types that need special decoding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PackedSpecial {
    /// A plain bit-field type (`UNSIGNED_SHORT_5_6_5`, ...: see [`ClientDesc::shifts`]) or an unpacked type.
    None,
    /// `UNSIGNED_INT_10F_11F_11F_REV`.
    R11G11B10,
    /// `UNSIGNED_INT_5_9_9_9_REV`.
    Rgb9E5,
    /// `UNSIGNED_INT_24_8`.
    D24S8,
    /// `FLOAT_32_UNSIGNED_INT_24_8_REV`.
    F32S8,
}

/// The layout of one client (format, type) pair.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ClientDesc {
    /// The client format enum.
    pub format: GLenum,
    /// The client type enum.
    pub type_: GLenum,
    /// What the format carries.
    pub kind: ClientKind,
    /// An `*_INTEGER` format (values are not normalized).
    pub integer: bool,
    /// Number of components in a client group.
    pub n: usize,
    /// Destination slot (0 = R / depth, 1 = G / stencil, 2 = B, 3 = A) of each client component.
    pub slots: [u8; 4],
    /// Bytes per pixel.
    pub pixel_size: u32,
    /// Bytes of the swappable element (a component, or a whole packed word).
    pub elem_size: u32,
    /// A packed type (one word per pixel, except `F32S8`).
    pub packed: bool,
    /// Special packed layouts.
    pub special: PackedSpecial,
    /// Bit shift of each component in a packed word.
    pub shifts: [u32; 4],
    /// Bit mask of each component in a packed word.
    pub masks: [u32; 4],
    /// Per-type normalization: value * scale (packed: per component).
    pub scales: [f64; 4],
    /// Signed type.
    pub signed: bool,
    /// Compatibility profile LUMINANCE / LUMINANCE_ALPHA: L is replicated into R, G and B on unpack.
    pub lum: bool,
}

struct FormatDesc {
    n: usize,
    slots: [u8; 4],
    kind: ClientKind,
    integer: bool,
    legacy: bool,
    lum: bool,
    index: bool,
}

const fn fd(n: usize, slots: [u8; 4], kind: ClientKind, integer: bool) -> FormatDesc {
    FormatDesc { n, slots, kind, integer, legacy: false, lum: false, index: false }
}

fn format_desc(format: GLenum) -> Option<FormatDesc> {
    use ClientKind::*;
    let legacy = |n, slots, integer| FormatDesc { legacy: true, ..fd(n, slots, Color, integer) };
    Some(match format {
        GL_RED => fd(1, [0, 0, 0, 0], Color, false),
        GL_GREEN => fd(1, [1, 0, 0, 0], Color, false),
        GL_BLUE => fd(1, [2, 0, 0, 0], Color, false),
        GL_RG => fd(2, [0, 1, 0, 0], Color, false),
        GL_RGB => fd(3, [0, 1, 2, 0], Color, false),
        GL_BGR => fd(3, [2, 1, 0, 0], Color, false),
        GL_RGBA => fd(4, [0, 1, 2, 3], Color, false),
        GL_BGRA => fd(4, [2, 1, 0, 3], Color, false),
        GL_RED_INTEGER => fd(1, [0, 0, 0, 0], Color, true),
        GL_GREEN_INTEGER => fd(1, [1, 0, 0, 0], Color, true),
        GL_BLUE_INTEGER => fd(1, [2, 0, 0, 0], Color, true),
        GL_RG_INTEGER => fd(2, [0, 1, 0, 0], Color, true),
        GL_RGB_INTEGER => fd(3, [0, 1, 2, 0], Color, true),
        GL_BGR_INTEGER => fd(3, [2, 1, 0, 0], Color, true),
        GL_RGBA_INTEGER => fd(4, [0, 1, 2, 3], Color, true),
        GL_BGRA_INTEGER => fd(4, [2, 1, 0, 3], Color, true),
        GL_DEPTH_COMPONENT => fd(1, [0, 0, 0, 0], Depth, false),
        GL_STENCIL_INDEX => fd(1, [1, 0, 0, 0], Stencil, true),
        GL_DEPTH_STENCIL => fd(2, [0, 1, 0, 0], Ds, false),
        // Compatibility profile only (format_type_error rejects them unless `legacy`).
        GL_ALPHA => legacy(1, [3, 0, 0, 0], false),
        GL_LUMINANCE => FormatDesc { lum: true, ..legacy(1, [0, 0, 0, 0], false) },
        GL_LUMINANCE_ALPHA => FormatDesc { lum: true, ..legacy(2, [0, 3, 0, 0], false) },
        GL_COLOR_INDEX => FormatDesc { index: true, ..legacy(1, [0, 0, 0, 0], true) },
        // EXT_abgr: ABGR_EXT, the components in reverse RGBA order.
        GL_ABGR_EXT => legacy(4, [3, 2, 1, 0], false),
        // EXT_texture_integer: ALPHA_INTEGER, LUMINANCE_INTEGER_EXT, LUMINANCE_ALPHA_INTEGER_EXT.
        0x8D97 => legacy(1, [3, 0, 0, 0], true),
        0x8D9C => FormatDesc { lum: true, ..legacy(1, [0, 0, 0, 0], true) },
        0x8D9D => FormatDesc { lum: true, ..legacy(2, [0, 3, 0, 0], true) },
        _ => return None,
    })
}

/// `(size, scale = 1/max, signed)` of the basic (non-packed) types.
fn basic_type(t: GLenum) -> Option<(u32, f64, bool)> {
    Some(match t {
        GL_UNSIGNED_BYTE => (1, 1.0 / 255.0, false),
        GL_BYTE => (1, 1.0 / 127.0, true),
        GL_UNSIGNED_SHORT => (2, 1.0 / 65535.0, false),
        GL_SHORT => (2, 1.0 / 32767.0, true),
        GL_UNSIGNED_INT => (4, 1.0 / 4294967295.0, false),
        GL_INT => (4, 1.0 / 2147483647.0, true),
        GL_HALF_FLOAT => (2, 1.0, true),
        GL_FLOAT => (4, 1.0, true),
        _ => return None,
    })
}

/// Packed types: `(size, components, [(shift, bits); components])` (GL 4.6 tables 8.6-8.8).
/// `(size in bytes, component count, [(shift, bits)])` of a packed type.
type PackedLayout = (u32, usize, [(u32, u32); 4]);

fn packed_type(t: GLenum) -> Option<PackedLayout> {
    Some(match t {
        GL_UNSIGNED_BYTE_3_3_2 => (1, 3, [(5, 3), (2, 3), (0, 2), (0, 0)]),
        GL_UNSIGNED_BYTE_2_3_3_REV => (1, 3, [(0, 3), (3, 3), (6, 2), (0, 0)]),
        GL_UNSIGNED_SHORT_5_6_5 => (2, 3, [(11, 5), (5, 6), (0, 5), (0, 0)]),
        GL_UNSIGNED_SHORT_5_6_5_REV => (2, 3, [(0, 5), (5, 6), (11, 5), (0, 0)]),
        GL_UNSIGNED_SHORT_4_4_4_4 => (2, 4, [(12, 4), (8, 4), (4, 4), (0, 4)]),
        GL_UNSIGNED_SHORT_4_4_4_4_REV => (2, 4, [(0, 4), (4, 4), (8, 4), (12, 4)]),
        GL_UNSIGNED_SHORT_5_5_5_1 => (2, 4, [(11, 5), (6, 5), (1, 5), (0, 1)]),
        GL_UNSIGNED_SHORT_1_5_5_5_REV => (2, 4, [(0, 5), (5, 5), (10, 5), (15, 1)]),
        GL_UNSIGNED_INT_8_8_8_8 => (4, 4, [(24, 8), (16, 8), (8, 8), (0, 8)]),
        GL_UNSIGNED_INT_8_8_8_8_REV => (4, 4, [(0, 8), (8, 8), (16, 8), (24, 8)]),
        GL_UNSIGNED_INT_10_10_10_2 => (4, 4, [(22, 10), (12, 10), (2, 10), (0, 2)]),
        GL_UNSIGNED_INT_2_10_10_10_REV => (4, 4, [(0, 10), (10, 10), (20, 10), (30, 2)]),
        _ => return None,
    })
}

fn special_type(t: GLenum) -> bool {
    matches!(
        t,
        GL_UNSIGNED_INT_10F_11F_11F_REV | GL_UNSIGNED_INT_5_9_9_9_REV | GL_UNSIGNED_INT_24_8 | GL_FLOAT_32_UNSIGNED_INT_24_8_REV
    )
}

/// The layout of a client `(format, type)` pair; `None` if the combination is invalid.
pub fn client_desc(format: GLenum, type_: GLenum) -> Option<ClientDesc> {
    let f = format_desc(format)?;
    let mut d = ClientDesc {
        format,
        type_,
        kind: f.kind,
        integer: f.integer,
        n: f.n,
        slots: f.slots,
        pixel_size: 0,
        elem_size: 0,
        packed: false,
        special: PackedSpecial::None,
        shifts: [0; 4],
        masks: [0; 4],
        scales: [1.0; 4],
        signed: false,
        lum: f.lum,
    };
    if let Some((size, scale, signed)) = basic_type(type_) {
        if f.kind == ClientKind::Ds {
            return None;
        }
        // *_INTEGER color formats take no float types (STENCIL_INDEX does: values are converted).
        if f.integer && f.kind == ClientKind::Color && !f.index && (type_ == GL_HALF_FLOAT || type_ == GL_FLOAT) {
            return None;
        }
        d.scales = [scale; 4];
        d.pixel_size = size * f.n as u32;
        d.elem_size = size;
        d.signed = signed;
        return Some(d);
    }
    // EXT_texture_type_2_10_10_10_REV: RGB data in the 10-bit fields of the packed word (the 2-bit field is ignored).
    let packed = if format == GL_RGB && type_ == GL_UNSIGNED_INT_2_10_10_10_REV {
        Some((4, 3, [(0, 10), (10, 10), (20, 10), (0, 0)]))
    } else {
        packed_type(type_)
    };
    if let Some((size, n, comps)) = packed {
        if f.kind != ClientKind::Color || n != f.n {
            return None;
        }
        // GL 4.6 table 8.5: 3-component packed types take RGB / RGB_INTEGER only (no BGR); 4-component ones
        // RGBA, BGRA and their *_INTEGER forms.
        if f.n == 3 && format != GL_RGB && format != GL_RGB_INTEGER {
            return None;
        }
        for (i, (sh, bits)) in comps.iter().take(n).enumerate() {
            d.shifts[i] = *sh;
            d.masks[i] = (1u32 << bits) - 1;
            d.scales[i] = 1.0 / ((1u32 << bits) - 1) as f64;
        }
        d.pixel_size = size;
        d.elem_size = size;
        d.packed = true;
        return Some(d);
    }
    let (special, size, elem, only) = match type_ {
        GL_UNSIGNED_INT_10F_11F_11F_REV => (PackedSpecial::R11G11B10, 4, 4, GL_RGB),
        GL_UNSIGNED_INT_5_9_9_9_REV => (PackedSpecial::Rgb9E5, 4, 4, GL_RGB),
        GL_UNSIGNED_INT_24_8 => (PackedSpecial::D24S8, 4, 4, GL_DEPTH_STENCIL),
        GL_FLOAT_32_UNSIGNED_INT_24_8_REV => (PackedSpecial::F32S8, 8, 4, GL_DEPTH_STENCIL),
        _ => return None,
    };
    if format != only {
        return None;
    }
    d.special = special;
    d.pixel_size = size;
    d.elem_size = elem;
    d.packed = true;
    Some(d)
}

/// GL error for a client `(format, type)` pair: 0 if valid, `GL_INVALID_ENUM` for unknown enums,
/// `GL_INVALID_OPERATION` for a packed type whose component count does not match the format (or a depth /
/// stencil type with a color format). `legacy` allows the compatibility profile formats and `GL_BITMAP`;
/// `desktop` selects desktop GL's `INVALID_ENUM` for integer formats with floating-point types (ES 3.x:
/// `INVALID_OPERATION`).
pub fn format_type_error(format: GLenum, type_: GLenum, legacy: bool, desktop: bool) -> GLenum {
    let known = basic_type(type_).is_some() || packed_type(type_).is_some() || special_type(type_) || (legacy && type_ == GL_BITMAP);
    let Some(f) = format_desc(format) else { return GL_INVALID_ENUM };
    if (f.legacy && !legacy) || !known {
        return GL_INVALID_ENUM;
    }
    if desktop
        && f.integer
        && f.kind == ClientKind::Color
        && !f.index
        && matches!(type_, GL_FLOAT | GL_HALF_FLOAT | GL_UNSIGNED_INT_10F_11F_11F_REV | GL_UNSIGNED_INT_5_9_9_9_REV)
    {
        return GL_INVALID_ENUM;
    }
    // EXT_packed_depth_stencil (compatibility profile, as Mesa): DEPTH_STENCIL data of a type other than the
    // packed depth / stencil ones is an invalid enum.
    if legacy && desktop && format == GL_DEPTH_STENCIL && type_ != GL_UNSIGNED_INT_24_8 && type_ != GL_FLOAT_32_UNSIGNED_INT_24_8_REV {
        return GL_INVALID_ENUM;
    }
    // EXT_texture_type_2_10_10_10_REV (OpenGL ES only): RGB images from packed 10-bit data.
    if format == GL_RGB && type_ == GL_UNSIGNED_INT_2_10_10_10_REV && !(legacy && !desktop) {
        return GL_INVALID_OPERATION;
    }
    // GL_BITMAP: color index and stencil index data only (compatibility profile 8.4.4).
    if type_ == GL_BITMAP {
        return if format == GL_COLOR_INDEX || format == GL_STENCIL_INDEX { 0 } else { GL_INVALID_ENUM };
    }
    if client_desc(format, type_).is_some() {
        0
    } else {
        GL_INVALID_OPERATION
    }
}

/// True for the compatibility profile client formats (`COLOR_INDEX`, `LUMINANCE`, `LUMINANCE_ALPHA`, `ALPHA`, ...).
pub fn is_legacy_client_format(format: GLenum) -> bool {
    format_desc(format).is_some_and(|f| f.legacy)
}

/// True for the `*_INTEGER` client formats.
pub fn is_integer_client_format(format: GLenum) -> bool {
    INTEGER_FORMATS.contains(&format)
}

/// True if `f` is an internal format the GL accepts for texture images (sized, base or generic compressed).
pub fn is_known_internal_format(f: GLenum) -> bool {
    entry(f).is_some()
        || matches!(
            f,
            GL_RED
                | GL_RG
                | GL_RGB
                | GL_RGBA
                | GL_DEPTH_COMPONENT
                | GL_DEPTH_STENCIL
                | GL_STENCIL_INDEX
                | GL_SRGB
                | GL_SRGB_ALPHA
                | GL_COMPRESSED_RED
                | GL_COMPRESSED_RG
                | GL_COMPRESSED_RGB
                | GL_COMPRESSED_RGBA
                | GL_COMPRESSED_SRGB
                | GL_COMPRESSED_SRGB_ALPHA
        )
        || unsized_snorm(f).is_some()
}

/// Bytes of one datum of a client pixel type (a component, or a whole packed pixel); 0 if unknown.
pub fn client_datum_size(type_: GLenum) -> u32 {
    match type_ {
        GL_BYTE | GL_UNSIGNED_BYTE | GL_UNSIGNED_BYTE_3_3_2 | GL_UNSIGNED_BYTE_2_3_3_REV => 1,
        GL_SHORT
        | GL_UNSIGNED_SHORT
        | GL_HALF_FLOAT
        | GL_UNSIGNED_SHORT_5_6_5
        | GL_UNSIGNED_SHORT_5_6_5_REV
        | GL_UNSIGNED_SHORT_4_4_4_4
        | GL_UNSIGNED_SHORT_4_4_4_4_REV
        | GL_UNSIGNED_SHORT_5_5_5_1
        | GL_UNSIGNED_SHORT_1_5_5_5_REV => 2,
        GL_INT
        | GL_UNSIGNED_INT
        | GL_FLOAT
        | GL_UNSIGNED_INT_8_8_8_8
        | GL_UNSIGNED_INT_8_8_8_8_REV
        | GL_UNSIGNED_INT_10_10_10_2
        | GL_UNSIGNED_INT_2_10_10_10_REV
        | GL_UNSIGNED_INT_24_8
        | GL_UNSIGNED_INT_10F_11F_11F_REV
        | GL_UNSIGNED_INT_5_9_9_9_REV => 4,
        GL_FLOAT_32_UNSIGNED_INT_24_8_REV => 8,
        _ => 0,
    }
}

/// Bytes per pixel of a client `(format, type)` pair; 0 if the combination is invalid (and for `GL_BITMAP`).
pub fn client_pixel_size(format: GLenum, type_: GLenum) -> u32 {
    if type_ == GL_BITMAP {
        return 0;
    }
    // OES_texture_half_float (OpenGL ES 2.0): HALF_FLOAT_OES has HALF_FLOAT's layout.
    let type_ = if type_ == 0x8D61 { GL_HALF_FLOAT } else { type_ };
    client_desc(format, type_).map_or(0, |d| d.pixel_size)
}
