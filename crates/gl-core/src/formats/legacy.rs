//! Compatibility profile legacy internal formats (`ALPHA`, `LUMINANCE`, `INTENSITY`, ...), stored in plain
//! formats with a channel remapping (see [`super::Legacy`]).

use std::sync::LazyLock;

use gpu::Features;

use super::lookup::format_info;
use super::table::{FormatInfo, Legacy};
use crate::enums::*;
use crate::types::GLenum;

const GL_INTENSITY_: GLenum = 0x8049;

/// `(legacy enum, base, storage internal format)`.
static LEGACY_FORMATS: LazyLock<Vec<(GLenum, GLenum, GLenum)>> = LazyLock::new(build);

/// The `R<bits>[U]I` internal format.
fn int_r(signed: bool, bits: u32) -> GLenum {
    match (signed, bits) {
        (false, 32) => GL_R32UI,
        (false, 16) => GL_R16UI,
        (false, _) => GL_R8UI,
        (true, 32) => GL_R32I,
        (true, 16) => GL_R16I,
        (true, _) => GL_R8I,
    }
}

/// The `RG<bits>[U]I` internal format.
fn int_rg(signed: bool, bits: u32) -> GLenum {
    match (signed, bits) {
        (false, 32) => GL_RG32UI,
        (false, 16) => GL_RG16UI,
        (false, _) => GL_RG8UI,
        (true, 32) => GL_RG32I,
        (true, 16) => GL_RG16I,
        (true, _) => GL_RG8I,
    }
}

fn build() -> Vec<(GLenum, GLenum, GLenum)> {
    let (a, l, la, i) = (GL_ALPHA, GL_LUMINANCE, GL_LUMINANCE_ALPHA, GL_INTENSITY_);
    let mut v: Vec<(GLenum, GLenum, GLenum)> = vec![
        // ALPHA formats are stored as RGBA (alpha in its own channel): they are color-renderable (GL 3.0 required
        // ALPHA8 framebuffer attachments), so fragment alpha, blending and alpha reads work unchanged.
        (a, a, GL_RGBA8),
        (0x803B, a, GL_RGBA8),
        (0x803C, a, GL_RGBA8),
        (0x803D, a, GL_RGBA16),
        (0x803E, a, GL_RGBA16),
        (l, l, GL_R8),
        (0x803F, l, GL_R8),
        (0x8040, l, GL_R8),
        (0x8041, l, GL_R16),
        (0x8042, l, GL_R16),
        (la, la, GL_RG8),
        (0x8043, la, GL_RG8),
        (0x8044, la, GL_RG8),
        (0x8045, la, GL_RG8),
        (0x8046, la, GL_RG16),
        (0x8047, la, GL_RG16),
        (0x8048, la, GL_RG16),
        (i, i, GL_R8),
        (0x804A, i, GL_R8),
        (0x804B, i, GL_R8),
        (0x804C, i, GL_R16),
        (0x804D, i, GL_R16),
    ];
    // EXT_texture_integer: ALPHA / INTENSITY / LUMINANCE / LUMINANCE_ALPHA 8, 16, 32 (U)I.
    for (b32, b16, b8, signed) in [(0x8D72u32, 0x8D78u32, 0x8D7Eu32, false), (0x8D84, 0x8D8A, 0x8D90, true)] {
        for (b, bits) in [(b32, 32), (b16, 16), (b8, 8)] {
            v.push((b, a, int_r(signed, bits)));
            v.push((b + 1, i, int_r(signed, bits)));
            v.push((b + 2, l, int_r(signed, bits)));
            v.push((b + 3, la, int_rg(signed, bits)));
        }
    }
    v.extend([
        // ARB_texture_float: ALPHA / INTENSITY / LUMINANCE / LUMINANCE_ALPHA 16F and 32F (ALPHA stored as RGBA).
        (0x8816, a, GL_RGBA32F),
        (0x8817, i, GL_R32F),
        (0x8818, l, GL_R32F),
        (0x8819, la, GL_RG32F),
        (0x881C, a, GL_RGBA16F),
        (0x881D, i, GL_R16F),
        (0x881E, l, GL_R16F),
        (0x881F, la, GL_RG16F),
        // SLUMINANCE / SLUMINANCE8 and SLUMINANCE_ALPHA / SLUMINANCE8_ALPHA8: sRGB storage (RGBA).
        (0x8C46, l, GL_SRGB8_ALPHA8),
        (0x8C47, l, GL_SRGB8_ALPHA8),
        (0x8C44, la, GL_SRGB8_ALPHA8),
        (0x8C45, la, GL_SRGB8_ALPHA8),
        // EXT_texture_snorm: ALPHA / LUMINANCE / LUMINANCE_ALPHA / INTENSITY _SNORM, 8 and 16 bits.
        (0x9010, a, GL_RGBA8_SNORM),
        (0x9011, l, GL_R8_SNORM),
        (0x9012, la, GL_RG8_SNORM),
        (0x9013, i, GL_R8_SNORM),
        (0x9014, a, GL_RGBA8_SNORM),
        (0x9015, l, GL_R8_SNORM),
        (0x9016, la, GL_RG8_SNORM),
        (0x9017, i, GL_R8_SNORM),
        (0x9018, a, GL_RGBA16_SNORM),
        (0x9019, l, GL_R16_SNORM),
        (0x901A, la, GL_RG16_SNORM),
        (0x901B, i, GL_R16_SNORM),
        // EXT_texture_compression_latc / ATI_texture_compression_3dc: RGTC blocks. Block compression is not
        // implemented yet, so legacy_format_info returns None for them.
        (0x8C70, l, 0x8DBB),
        (0x8C71, l, 0x8DBC),
        (0x8C72, la, 0x8DBD),
        (0x8C73, la, 0x8DBE),
        (0x8837, la, 0x8DBD),
    ]);
    v
}

fn find(f: GLenum) -> Option<(GLenum, GLenum, GLenum)> {
    LEGACY_FORMATS.iter().find(|e| e.0 == f).copied()
}

/// True for the compatibility profile `ALPHA` / `LUMINANCE` / `LUMINANCE_ALPHA` / `INTENSITY` internal
/// formats (sized and unsized).
pub fn is_legacy_internal_format(f: GLenum) -> bool {
    find(f).is_some()
}

/// One-channel storage of the ALPHA formats kept as RGBA (buffer textures hold the alpha channel alone).
fn narrow_alpha(storage: GLenum) -> GLenum {
    match storage {
        GL_RGBA8 => GL_R8,
        GL_RGBA16 => GL_R16,
        GL_RGBA16F => GL_R16F,
        GL_RGBA32F => GL_R32F,
        s => s,
    }
}

/// Format of a legacy internal format used for a buffer texture (ARB_texture_buffer_object, compatibility
/// profile): the buffer holds the format's channels only (ALPHA8 one byte per texel), so ALPHA formats use
/// one-channel storage.
pub fn legacy_buffer_format_info(internal: GLenum, features: Features) -> Option<FormatInfo> {
    let e = find(internal)?;
    if e.2 == GL_SRGB8_ALPHA8 {
        return None;
    }
    legacy_format_info(internal, features, Some(narrow_alpha(e.2)))
}

/// Format info of a (sized) legacy internal format; unsized legacy formats resolve to a sized one first (see
/// [`resolve_legacy_internal_format`]). `storage` overrides the plain storage format. `None` when the format
/// is not legacy or its storage is unavailable (block-compressed LATC storage).
pub fn legacy_format_info(internal: GLenum, features: Features, storage: Option<GLenum>) -> Option<FormatInfo> {
    let e = find(internal)?;
    let store = format_info(storage.unwrap_or(e.2), features)?;
    let base = e.1;
    let four = store.components == 4;
    let (source, swizzle): (&'static [u8], &'static [u8]) = match (base, four) {
        (GL_ALPHA, true) => (&[4, 4, 4, 3], &[4, 4, 4, 3]),
        (GL_ALPHA, false) => (&[3], &[4, 4, 4, 0]),
        (GL_LUMINANCE_ALPHA, true) => (&[0, 0, 0, 3], &[0, 0, 0, 3]),
        (GL_LUMINANCE_ALPHA, false) => (&[0, 3], &[0, 0, 0, 1]),
        (GL_LUMINANCE, true) => (&[0, 0, 0, 5], &[0, 0, 0, 5]),
        (GL_LUMINANCE, false) => (&[0], &[0, 0, 0, 5]),
        (_, true) => (&[0, 0, 0, 5], &[0, 0, 0, 0]),
        (_, false) => (&[0], &[0, 0, 0, 0]),
    };
    Some(FormatInfo { internal, base, legacy: Some(Legacy { base, source, swizzle }), ..store })
}

/// Compatibility profile internal formats: unsized `ALPHA` / `LUMINANCE` / `LUMINANCE_ALPHA` / `INTENSITY` /
/// `SLUMINANCE(_ALPHA)`, the unsized snorm legacy formats and the component counts 1-4 resolve to sized
/// formats (`type_` selects 8 or 16 bit storage); others are returned as is.
pub fn resolve_legacy_internal_format(internal: GLenum, type_: GLenum) -> GLenum {
    let wide = matches!(type_, GL_UNSIGNED_SHORT | GL_SHORT | GL_UNSIGNED_INT | GL_INT | GL_FLOAT | GL_HALF_FLOAT);
    let pick = |w: GLenum, n: GLenum| if wide { w } else { n };
    match internal {
        1 | GL_LUMINANCE => pick(0x8042, 0x8040),
        2 | GL_LUMINANCE_ALPHA => pick(0x8048, 0x8045),
        GL_ALPHA => pick(0x803E, 0x803C),
        GL_INTENSITY_ => pick(0x804D, 0x804B),
        0x8C46 | 0x8C4A => 0x8C47,
        0x8C44 | 0x8C4B => 0x8C45,
        // Generic compressed legacy formats (ARB_texture_compression), stored uncompressed.
        0x84E9 => pick(0x803E, 0x803C),
        0x84EA => pick(0x8042, 0x8040),
        0x84EB => pick(0x8048, 0x8045),
        0x84EC => pick(0x804D, 0x804B),
        // Unsized EXT_texture_snorm legacy formats.
        0x9010 => pick(0x9018, 0x9014),
        0x9011 => pick(0x9019, 0x9015),
        0x9012 => pick(0x901A, 0x9016),
        0x9013 => pick(0x901B, 0x9017),
        3 => GL_RGB,
        4 => GL_RGBA,
        f => f,
    }
}
