//! Texture view classes (GL 4.6 table 8.22) and `glCopyImageSubData` compatibility.

use super::table::FormatInfo;
use crate::enums::*;
use crate::types::GLenum;

/// `(class, formats)`. The compressed formats are listed by value so the classes are complete before block
/// compression is implemented.
const VIEW_CLASSES: &[(&str, &[GLenum])] = &[
    ("128", &[GL_RGBA32F, GL_RGBA32UI, GL_RGBA32I]),
    ("96", &[GL_RGB32F, GL_RGB32UI, GL_RGB32I]),
    ("64", &[GL_RGBA16F, GL_RG32F, GL_RGBA16UI, GL_RG32UI, GL_RGBA16I, GL_RG32I, GL_RGBA16, GL_RGBA16_SNORM]),
    ("48", &[GL_RGB16, GL_RGB16_SNORM, GL_RGB16F, GL_RGB16UI, GL_RGB16I]),
    (
        "32",
        &[
            GL_RG16F,
            GL_R11F_G11F_B10F,
            GL_R32F,
            GL_RGB10_A2UI,
            GL_RGBA8UI,
            GL_RG16UI,
            GL_R32UI,
            GL_RGBA8I,
            GL_RG16I,
            GL_R32I,
            GL_RGB10_A2,
            GL_RGBA8,
            GL_RG16,
            GL_RGBA8_SNORM,
            GL_RG16_SNORM,
            GL_SRGB8_ALPHA8,
            GL_RGB9_E5,
        ],
    ),
    ("24", &[GL_RGB8, GL_RGB8_SNORM, GL_SRGB8, GL_RGB8UI, GL_RGB8I]),
    ("16", &[GL_R16F, GL_RG8UI, GL_R16UI, GL_RG8I, GL_R16I, GL_RG8, GL_R16, GL_RG8_SNORM, GL_R16_SNORM]),
    ("8", &[GL_R8UI, GL_R8I, GL_R8, GL_R8_SNORM]),
    ("rgtc1", &[0x8DBB, 0x8DBC]),
    ("rgtc2", &[0x8DBD, 0x8DBE]),
    ("bptc-unorm", &[0x8E8C, 0x8E8D]),
    ("bptc-float", &[0x8E8E, 0x8E8F]),
    ("dxt1-rgb", &[0x83F0, 0x8C4C]),
    ("dxt1-rgba", &[0x83F1, 0x8C4D]),
    ("dxt3", &[0x83F2, 0x8C4E]),
    ("dxt5", &[0x83F3, 0x8C4F]),
    ("eac-r11", &[0x9270, 0x9271]),
    ("eac-rg11", &[0x9272, 0x9273]),
    ("etc2-rgb", &[0x9274, 0x9275]),
    ("etc2-rgba", &[0x9276, 0x9277]),
    ("etc2-eac-rgba", &[0x9278, 0x9279]),
];

/// ASTC (KHR_texture_compression_astc_ldr) view classes in enum order, for both the linear
/// (`0x93B0 + i`) and sRGB (`0x93D0 + i`) formats.
const ASTC_CLASSES: [&str; 14] = [
    "astc-4x4", "astc-5x4", "astc-5x5", "astc-6x5", "astc-6x6", "astc-8x5", "astc-8x6", "astc-8x8", "astc-10x5", "astc-10x6",
    "astc-10x8", "astc-10x10", "astc-12x10", "astc-12x12",
];

/// The view class of an internal format (GL 4.6 table 8.22), or `None` if it has none. Classes are the
/// bits-per-texel for plain formats (`"32"`) and a name for compressed ones (`"dxt1-rgba"`).
pub fn view_class(internal: GLenum) -> Option<&'static str> {
    for (class, formats) in VIEW_CLASSES {
        if formats.contains(&internal) {
            return Some(class);
        }
    }
    for base in [0x93B0u32, 0x93D0] {
        if (base..base + 14).contains(&internal) {
            return Some(ASTC_CLASSES[(internal - base) as usize]);
        }
    }
    None
}

/// `glCopyImageSubData` format compatibility (GL 4.6 18.3.3): identical formats, formats of the same view
/// class, or an uncompressed format whose texel size equals a compressed format's block size.
pub fn copy_image_compatible(a: &FormatInfo, b: &FormatInfo) -> bool {
    if a.internal == b.internal {
        return true;
    }
    let (Some(ca), Some(cb)) = (view_class(a.internal), view_class(b.internal)) else { return false };
    if a.compressed.is_some() == b.compressed.is_some() {
        return ca == cb;
    }
    let (c, u) = if a.compressed.is_some() { (a, cb) } else { (b, ca) };
    u.parse::<u32>().is_ok_and(|bits| Some(bits) == c.compressed.map(|k| k.block_bytes * 8))
}
