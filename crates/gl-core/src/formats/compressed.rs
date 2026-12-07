//! Block-compressed internal formats: the table entries (S3TC, RGTC, BPTC, ETC2 / EAC, ETC1, ASTC LDR / HDR, FXT1),
//! image sizes and the CPU-decoded variants a device without the matching WebGPU feature uses.
//!
//! GPU storage of a natively compressed format holds the blocks (padded to whole blocks at level 0). Without
//! `texture-compression-etc2` / `-astc` the format stays compressed for GL (block sizes, queries, kept blocks for
//! `glGetCompressedTexImage`) but the GPU texture holds decoded texels ([`emulated_info`]); FXT1 is always decoded.

use gpu::{Feature, Features, TextureFormat as T};

use super::table::{CompressedInfo, ComponentKind, Entry, FormatInfo};
use super::gpu_desc::{SampleType, StorageAccess};
use crate::enums::*;
use crate::types::GLenum;

/// ASTC block footprints in enum order (`GL_COMPRESSED_RGBA_ASTC_4x4_KHR` + index).
pub const ASTC_BLOCK_SIZES: [(u32, u32); 14] =
    [(4, 4), (5, 4), (5, 5), (6, 5), (6, 6), (8, 5), (8, 6), (8, 8), (10, 5), (10, 6), (10, 8), (10, 10), (12, 10), (12, 12)];

/// The WebGPU `(unorm, unorm-srgb)` formats of each entry of [`ASTC_BLOCK_SIZES`].
const ASTC_FORMATS: [(T, T); 14] = [
    (T::Astc4x4Unorm, T::Astc4x4UnormSrgb),
    (T::Astc5x4Unorm, T::Astc5x4UnormSrgb),
    (T::Astc5x5Unorm, T::Astc5x5UnormSrgb),
    (T::Astc6x5Unorm, T::Astc6x5UnormSrgb),
    (T::Astc6x6Unorm, T::Astc6x6UnormSrgb),
    (T::Astc8x5Unorm, T::Astc8x5UnormSrgb),
    (T::Astc8x6Unorm, T::Astc8x6UnormSrgb),
    (T::Astc8x8Unorm, T::Astc8x8UnormSrgb),
    (T::Astc10x5Unorm, T::Astc10x5UnormSrgb),
    (T::Astc10x6Unorm, T::Astc10x6UnormSrgb),
    (T::Astc10x8Unorm, T::Astc10x8UnormSrgb),
    (T::Astc10x10Unorm, T::Astc10x10UnormSrgb),
    (T::Astc12x10Unorm, T::Astc12x10UnormSrgb),
    (T::Astc12x12Unorm, T::Astc12x12UnormSrgb),
];

fn feature_of(gpu: T) -> Feature {
    let n = gpu.as_str();
    if n.starts_with("bc") {
        Feature::TextureCompressionBc
    } else if n.starts_with("etc2") || n.starts_with("eac") {
        Feature::TextureCompressionEtc2
    } else {
        Feature::TextureCompressionAstc
    }
}

fn entry(internal: GLenum, gpu: T, base: GLenum, components: u8, kind: ComponentKind, srgb: bool) -> Entry {
    let (block_width, block_height) = gpu.block_dim();
    let feature = feature_of(gpu);
    let ty = match kind {
        ComponentKind::Snorm => GL_BYTE,
        ComponentKind::Float => GL_FLOAT,
        _ => GL_UNSIGNED_BYTE,
    };
    Entry {
        info: FormatInfo {
            internal,
            gpu,
            base,
            components,
            kind,
            srgb,
            depth: false,
            stencil: false,
            bytes_per_texel: 0,
            required_feature: Some(feature),
            sample_type: SampleType::Float,
            renderable: false,
            blendable: false,
            storage_access: StorageAccess::None,
            copy_dst: true,
            copy_src: true,
            legacy: None,
            compressed: Some(CompressedInfo { block_width, block_height, block_bytes: gpu.bytes_per_texel(), emulated: false, feature: Some(feature) }),
        },
        transfer: (base, ty),
        fallback: None,
    }
}

/// The compressed entries of the format table.
pub(crate) fn entries() -> Vec<Entry> {
    use ComponentKind::{Float, Snorm, Unorm};
    let (r, rg, rgb, rgba) = (GL_RED, GL_RG, GL_RGB, GL_RGBA);
    let mut v = Vec::with_capacity(80);
    let mut add = |internal, gpu, base, n, kind, srgb| v.push(entry(internal, gpu, base, n, kind, srgb));
    // RGTC
    add(GL_COMPRESSED_RED_RGTC1, T::Bc4RUnorm, r, 1, Unorm, false);
    add(GL_COMPRESSED_SIGNED_RED_RGTC1, T::Bc4RSnorm, r, 1, Snorm, false);
    add(GL_COMPRESSED_RG_RGTC2, T::Bc5RgUnorm, rg, 2, Unorm, false);
    add(GL_COMPRESSED_SIGNED_RG_RGTC2, T::Bc5RgSnorm, rg, 2, Snorm, false);
    // BPTC
    add(GL_COMPRESSED_RGBA_BPTC_UNORM, T::Bc7RgbaUnorm, rgba, 4, Unorm, false);
    add(GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, T::Bc7RgbaUnormSrgb, rgba, 4, Unorm, true);
    add(GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT, T::Bc6hRgbFloat, rgb, 3, Float, false);
    add(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, T::Bc6hRgbUfloat, rgb, 3, Float, false);
    // S3TC. Note: BC1 "RGB" blocks may decode to alpha 0 in punch-through mode; GL's RGB DXT1 would report 1.
    add(GL_COMPRESSED_RGB_S3TC_DXT1_EXT, T::Bc1RgbaUnorm, rgb, 3, Unorm, false);
    add(GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, T::Bc1RgbaUnorm, rgba, 4, Unorm, false);
    add(GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, T::Bc2RgbaUnorm, rgba, 4, Unorm, false);
    add(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, T::Bc3RgbaUnorm, rgba, 4, Unorm, false);
    add(GL_COMPRESSED_SRGB_S3TC_DXT1_EXT, T::Bc1RgbaUnormSrgb, rgb, 3, Unorm, true);
    add(GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT, T::Bc1RgbaUnormSrgb, rgba, 4, Unorm, true);
    add(GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT, T::Bc2RgbaUnormSrgb, rgba, 4, Unorm, true);
    add(GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT, T::Bc3RgbaUnormSrgb, rgba, 4, Unorm, true);
    // ETC2 / EAC
    add(GL_COMPRESSED_RGB8_ETC2, T::Etc2Rgb8Unorm, rgb, 3, Unorm, false);
    add(GL_COMPRESSED_SRGB8_ETC2, T::Etc2Rgb8UnormSrgb, rgb, 3, Unorm, true);
    add(GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2, T::Etc2Rgb8a1Unorm, rgba, 4, Unorm, false);
    add(GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2, T::Etc2Rgb8a1UnormSrgb, rgba, 4, Unorm, true);
    add(GL_COMPRESSED_RGBA8_ETC2_EAC, T::Etc2Rgba8Unorm, rgba, 4, Unorm, false);
    add(GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC, T::Etc2Rgba8UnormSrgb, rgba, 4, Unorm, true);
    add(GL_COMPRESSED_R11_EAC, T::EacR11Unorm, r, 1, Unorm, false);
    add(GL_COMPRESSED_SIGNED_R11_EAC, T::EacR11Snorm, r, 1, Snorm, false);
    add(GL_COMPRESSED_RG11_EAC, T::EacRg11Unorm, rg, 2, Unorm, false);
    add(GL_COMPRESSED_SIGNED_RG11_EAC, T::EacRg11Snorm, rg, 2, Snorm, false);
    // OES_compressed_ETC1_RGB8_texture: ETC1 blocks are ETC2 RGB8 blocks (ETC2 decoders read them unchanged).
    add(GL_ETC1_RGB8_OES, T::Etc2Rgb8Unorm, rgb, 3, Unorm, false);
    // ASTC LDR (and HDR on the same enums)
    for (i, (unorm, srgb)) in ASTC_FORMATS.iter().enumerate() {
        add(GL_COMPRESSED_RGBA_ASTC_4x4_KHR + i as u32, *unorm, rgba, 4, Unorm, false);
        add(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR + i as u32, *srgb, rgba, 4, Unorm, true);
    }
    // 3DFX_texture_compression_FXT1: 8x4 blocks, always decoded on the CPU: RGBA8 texels on the GPU.
    for (internal, base, n) in [(GL_COMPRESSED_RGB_FXT1_3DFX, rgb, 3u8), (GL_COMPRESSED_RGBA_FXT1_3DFX, rgba, 4)] {
        let mut e = entry(internal, T::Rgba8Unorm, base, n, Unorm, false);
        e.info.bytes_per_texel = 4;
        e.info.required_feature = None;
        e.info.compressed = Some(CompressedInfo { block_width: 8, block_height: 4, block_bytes: 16, emulated: true, feature: None });
        e.transfer = (base, GL_UNSIGNED_BYTE);
        v.push(e);
    }
    v
}

/// Bytes of a compressed image of the given size (`0` for formats that are not compressed).
pub fn compressed_image_size(info: &FormatInfo, width: u32, height: u32, depth: u32) -> u64 {
    let Some(c) = info.compressed else { return 0 };
    u64::from(width.div_ceil(c.block_width)) * u64::from(height.div_ceil(c.block_height)) * u64::from(depth) * u64::from(c.block_bytes)
}

/// ETC2 / EAC (and ETC1) format.
pub fn is_etc(info: &FormatInfo) -> bool {
    info.compressed.is_some_and(|c| c.feature == Some(Feature::TextureCompressionEtc2))
}

/// ASTC format.
pub fn is_astc(info: &FormatInfo) -> bool {
    info.compressed.is_some_and(|c| c.feature == Some(Feature::TextureCompressionAstc))
}

/// 3DFX FXT1 (always decoded on the CPU).
pub fn is_fxt1(info: &FormatInfo) -> bool {
    matches!(info.internal, GL_COMPRESSED_RGB_FXT1_3DFX | GL_COMPRESSED_RGBA_FXT1_3DFX)
}

/// The info of a compressed format on a device with `features`: ETC2 / EAC and ASTC formats without their
/// WebGPU feature stay compressed for GL but their GPU texture holds decoded texels (RGBA8 / RGBA8 sRGB, `R16F` /
/// `RG16F` for the 11-bit EAC formats, RGBA16F or RGBA8 sRGB for ASTC); so do the S3TC, RGTC and BPTC formats (RGBA8 / RGBA8 sRGB,
/// `R16F` / `RG16F` for RGTC, RGBA16F for the floating-point BPTC formats).
pub(crate) fn for_features(info: &FormatInfo, features: Features) -> FormatInfo {
    let Some(c) = info.compressed else { return *info };
    let gpu = match c.feature {
        Some(Feature::TextureCompressionEtc2) if !features.has(Feature::TextureCompressionEtc2) => {
            if info.gpu.as_str().starts_with("eac") {
                if info.components == 1 {
                    T::R16Float
                } else {
                    T::Rg16Float
                }
            } else if info.srgb {
                T::Rgba8UnormSrgb
            } else {
                T::Rgba8Unorm
            }
        }
        Some(Feature::TextureCompressionAstc) if !features.has(Feature::TextureCompressionAstc) => {
            if info.srgb {
                T::Rgba8UnormSrgb
            } else {
                T::Rgba16Float
            }
        }
        Some(Feature::TextureCompressionBc) if !features.has(Feature::TextureCompressionBc) => match info.gpu {
            T::Bc4RUnorm | T::Bc4RSnorm => T::R16Float,
            T::Bc5RgUnorm | T::Bc5RgSnorm => T::Rg16Float,
            T::Bc6hRgbFloat | T::Bc6hRgbUfloat => T::Rgba16Float,
            _ if info.srgb => T::Rgba8UnormSrgb,
            _ => T::Rgba8Unorm,
        },
        _ => return *info,
    };
    FormatInfo {
        gpu,
        bytes_per_texel: gpu.bytes_per_texel(),
        sample_type: SampleType::Float,
        required_feature: None,
        compressed: Some(CompressedInfo { emulated: true, ..c }),
        copy_dst: true,
        copy_src: true,
        ..*info
    }
}

/// Whether the device can store the format: natively with its feature, or decoded on the CPU.
pub fn is_supported(info: &FormatInfo, features: Features) -> bool {
    info.compressed.is_some_and(|c| c.emulated || c.feature.is_none_or(|f| features.has(f)))
}

/// Whether the format is one of the ASTC HDR-capable enums (all of them decode in the HDR profile when emulated).
pub fn astc_block_index(internal: GLenum) -> Option<usize> {
    let a = internal.wrapping_sub(GL_COMPRESSED_RGBA_ASTC_4x4_KHR) as usize;
    let b = internal.wrapping_sub(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR) as usize;
    [a, b].into_iter().find(|i| *i < ASTC_BLOCK_SIZES.len())
}
