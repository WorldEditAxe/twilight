//! CPU decoding and encoding of compressed blocks: online compression of uncompressed uploads (float32 texels in,
//! blocks out), decoding for `glGetTexImage` and the mipmap generation, and the decoded storage of the formats a
//! device lacks (ETC2 / EAC, ASTC, FXT1).

use gpu::TextureFormat as T;

use super::bc::{decode_bc1_block, decode_bc4_block, encode_bc4_block, encode_bc_rgba_block, BcRgba};
use super::bptc::{decode_bc6h_block, decode_bc7_block};
use super::compressed::{is_astc, is_fxt1};
use super::etc::decode_etc_blocks;
use super::fxt1::{decode_fxt1_blocks, encode_fxt1};
use super::{base_format_info, ComponentKind, FormatInfo};
use crate::enums::*;
use crate::types::GLenum;

/// BC1-3 / BC6H / BC7 (encoded from RGBA texels).
pub fn is_bc_rgba(info: &FormatInfo) -> bool {
    !is_fxt1(info) && bc_rgba_kind(block_format(info)).is_some()
}

/// The format of the blocks of `info`: on a device without the format the texture holds decoded texels, whose format `info.gpu` is then.
fn block_format(info: &FormatInfo) -> T {
    base_format_info(rgtc_equivalent(info.internal)).filter(|b| b.compressed.is_some()).map_or(info.gpu, |b| b.gpu)
}

/// The RGTC format whose blocks the luminance (alpha) formats of EXT_texture_compression_latc and ATI_texture_compression_3dc hold.
fn rgtc_equivalent(internal: GLenum) -> GLenum {
    match internal {
        0x8C70 => GL_COMPRESSED_RED_RGTC1,
        0x8C71 => GL_COMPRESSED_SIGNED_RED_RGTC1,
        0x8C72 | 0x8837 => GL_COMPRESSED_RG_RGTC2,
        0x8C73 => GL_COMPRESSED_SIGNED_RG_RGTC2,
        f => f,
    }
}

fn bc_rgba_kind(gpu: T) -> Option<BcRgba> {
    Some(match gpu {
        T::Bc1RgbaUnorm | T::Bc1RgbaUnormSrgb => BcRgba::Bc1,
        T::Bc2RgbaUnorm | T::Bc2RgbaUnormSrgb => BcRgba::Bc2,
        T::Bc3RgbaUnorm | T::Bc3RgbaUnormSrgb => BcRgba::Bc3,
        T::Bc6hRgbUfloat => BcRgba::Bc6h(false),
        T::Bc6hRgbFloat => BcRgba::Bc6h(true),
        T::Bc7RgbaUnorm | T::Bc7RgbaUnormSrgb => BcRgba::Bc7,
        _ => return None,
    })
}

/// RGTC (BC4 / BC5).
pub fn is_rgtc(info: &FormatInfo) -> bool {
    matches!(block_format(info), T::Bc4RUnorm | T::Bc4RSnorm | T::Bc5RgUnorm | T::Bc5RgSnorm)
}

/// The uncompressed format (float32 per component) that compressed texels of `info` are decoded to
/// (`glGetTexImage`) and that client data is converted to before compression (`glTexImage` with a compressed
/// internal format). `None` when the format cannot be encoded / decoded on the CPU (ETC2 / EAC, ASTC).
pub fn decoded_format_info(info: &FormatInfo) -> Option<FormatInfo> {
    info.compressed?;
    if is_bc_rgba(info) || is_fxt1(info) {
        // BC1-3 / BC6H / BC7 / FXT1: RGBA float texels (normalized formats clamp uploads to [0, 1]).
        let base = *base_format_info(GL_RGBA32F)?;
        let kind = if matches!(block_format(info), T::Bc6hRgbFloat | T::Bc6hRgbUfloat) { ComponentKind::Float } else { info.kind };
        return Some(FormatInfo { kind, ..base });
    }
    if !is_rgtc(info) {
        return None;
    }
    let base = *base_format_info(if info.components == 1 { GL_R32F } else { GL_RG32F })?;
    // Keep the normalized kind so that uploads are clamped to the compressed format's range.
    Some(FormatInfo { kind: info.kind, ..base })
}

/// Decodes `bw` x `bh` x 1 tightly packed blocks of an RGTC format into float32 texels of
/// `decoded_format_info(info)`, `bw * 4` texels per row.
pub fn decode_rgtc(info: &FormatInfo, src: &[u8], src_bytes_per_row: usize, bw: usize, bh: usize) -> Vec<f32> {
    let c = info.compressed.expect("compressed format");
    let n = usize::from(info.components);
    let row_texels = bw * 4;
    let mut out = vec![0f32; row_texels * bh * 4 * n];
    let signed = info.kind == ComponentKind::Snorm;
    for by in 0..bh {
        for bx in 0..bw {
            let o = by * src_bytes_per_row + bx * c.block_bytes as usize;
            for k in 0..n {
                decode_bc4_block(src, o + k * 8, signed, &mut out, n, k, row_texels, bx * 4, by * 4);
            }
        }
    }
    out
}

/// Decodes `bw` x `bh` tightly packed blocks of a BC1-3 (S3TC), RGTC, BPTC or FXT1 format on the CPU into float32
/// texels of `decoded_format_info(info)` (RGBA for the others; RGB DXT1 / FXT1 read alpha 1), `bw * 4` (FXT1:
/// `bw * 8`) texels per row. `None` for other formats.
pub fn decode_compressed_cpu(info: &FormatInfo, src: &[u8], bw: usize, bh: usize) -> Option<Vec<f32>> {
    let c = info.compressed?;
    if is_fxt1(info) {
        return Some(decode_fxt1_blocks(src, bw, bh, 1, info.components == 3).iter().map(|v| f32::from(*v) / 255.0).collect());
    }
    if is_rgtc(info) {
        return Some(decode_rgtc(info, src, bw * c.block_bytes as usize, bw, bh));
    }
    let kind = bc_rgba_kind(block_format(info))?;
    let row_texels = bw * 4;
    let mut out = vec![0f32; row_texels * bh * 4 * 4];
    let bytes = c.block_bytes as usize;
    for by in 0..bh {
        for bx in 0..bw {
            let o = (by * bw + bx) * bytes;
            match kind {
                BcRgba::Bc7 => decode_bc7_block(src, o, &mut out, row_texels, bx * 4, by * 4),
                BcRgba::Bc6h(signed) => decode_bc6h_block(src, o, signed, &mut out, row_texels, bx * 4, by * 4),
                BcRgba::Bc1 => decode_bc1_block(src, o, false, &mut out, row_texels, bx * 4, by * 4, info.components == 3),
                BcRgba::Bc2 | BcRgba::Bc3 => {
                    decode_bc1_block(src, o + 8, true, &mut out, row_texels, bx * 4, by * 4, true);
                    if kind == BcRgba::Bc2 {
                        for i in 0..16 {
                            let a = (src[o + (i >> 1)] >> ((i & 1) * 4)) & 15;
                            out[((by * 4 + (i >> 2)) * row_texels + bx * 4 + (i & 3)) * 4 + 3] = f32::from(a) / 15.0;
                        }
                    } else {
                        decode_bc4_block(src, o, false, &mut out, 4, 3, row_texels, bx * 4, by * 4);
                    }
                }
            }
        }
    }
    Some(out)
}

/// Compresses `width` x `height` x `depth` float32 texels of `decoded_format_info(info)` (tightly packed) into
/// blocks of `info`, image after image (rows of `ceil(width / block width)` blocks). Edge blocks repeat the last
/// row / column.
pub fn encode_compressed(info: &FormatInfo, texels: &[f32], width: usize, height: usize, depth: usize) -> Vec<u8> {
    let c = info.compressed.expect("compressed format");
    let n = usize::from(info.components);
    if is_fxt1(info) {
        return encode_fxt1(texels, width, height, depth, info.components == 4);
    }
    let (bw, bh) = (width.div_ceil(4), height.div_ceil(4));
    let bytes = c.block_bytes as usize;
    let mut out = vec![0u8; bw * bh * depth * bytes];
    if let Some(kind) = bc_rgba_kind(block_format(info)) {
        let mut px = [[0.0f64, 0.0, 0.0, 1.0]; 16];
        for z in 0..depth {
            for by in 0..bh {
                for bx in 0..bw {
                    for (i, p) in px.iter_mut().enumerate() {
                        let x = (width - 1).min(bx * 4 + (i & 3));
                        let y = (height - 1).min(by * 4 + (i >> 2));
                        let t = ((z * height + y) * width + x) * 4;
                        *p = [f64::from(texels[t]), f64::from(texels[t + 1]), f64::from(texels[t + 2]), f64::from(texels[t + 3])];
                    }
                    encode_bc_rgba_block(kind, info.components == 4, &px, &mut out, ((z * bh + by) * bw + bx) * bytes);
                }
            }
        }
        return out;
    }
    let signed = info.kind == ComponentKind::Snorm;
    let mut vals = [0.0f64; 16];
    for z in 0..depth {
        for by in 0..bh {
            for bx in 0..bw {
                let o = ((z * bh + by) * bw + bx) * bytes;
                for k in 0..n {
                    for (i, v) in vals.iter_mut().enumerate() {
                        let x = (width - 1).min(bx * 4 + (i & 3));
                        let y = (height - 1).min(by * 4 + (i >> 2));
                        *v = f64::from(texels[((z * height + y) * width + x) * n + k]);
                    }
                    encode_bc4_block(&vals, signed, &mut out, o + k * 8);
                }
            }
        }
    }
    out
}

/// Decodes `bw` x `bh` x `depth` blocks (tightly packed, image after image) of an emulated compressed format into
/// texels of its GPU format (`bw * block width` texels per row).
pub fn decode_emulated_blocks(info: &FormatInfo, src: &[u8], bw: usize, bh: usize, depth: usize) -> Vec<u8> {
    let c = info.compressed.expect("compressed format");
    if is_fxt1(info) {
        return decode_fxt1_blocks(src, bw, bh, depth, info.components == 3);
    }
    if is_astc(info) {
        // Linear formats decode in the HDR profile (KHR_texture_compression_astc_hdr; LDR blocks decode as in the
        // LDR profile).
        return super::astc::decode_astc_blocks(src, bw, bh, depth, c.block_width as usize, c.block_height as usize, info.srgb, true);
    }
    if let Some(vk) = bc_vk_format(rgtc_equivalent(info.internal)) {
        return decode_bc_blocks(info, vk, src, bw, bh, depth);
    }
    decode_etc_blocks(info, src, bw, bh, depth)
}

/// The Vulkan format number of an S3TC, RGTC or BPTC format, which is how the decoders name it.
fn bc_vk_format(internal: GLenum) -> Option<i32> {
    Some(match internal {
        GL_COMPRESSED_RGB_S3TC_DXT1_EXT => 131,
        GL_COMPRESSED_SRGB_S3TC_DXT1_EXT => 132,
        GL_COMPRESSED_RGBA_S3TC_DXT1_EXT => 133,
        GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT => 134,
        GL_COMPRESSED_RGBA_S3TC_DXT3_EXT => 135,
        GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT => 136,
        GL_COMPRESSED_RGBA_S3TC_DXT5_EXT => 137,
        GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT => 138,
        GL_COMPRESSED_RED_RGTC1 => 139,
        GL_COMPRESSED_SIGNED_RED_RGTC1 => 140,
        GL_COMPRESSED_RG_RGTC2 => 141,
        GL_COMPRESSED_SIGNED_RG_RGTC2 => 142,
        GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT => 143,
        GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT => 144,
        GL_COMPRESSED_RGBA_BPTC_UNORM => 145,
        GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM => 146,
        _ => return None,
    })
}

/// The texels of `bw` x `bh` x `depth` blocks in the format that holds them on a device without the BC formats (see
/// `for_features`): rows of texels, each slice after the other.
fn decode_bc_blocks(info: &FormatInfo, vk: i32, src: &[u8], bw: usize, bh: usize, depth: usize) -> Vec<u8> {
    let format = vk_decode::Format::from_vk_format(vk).expect("a block format");
    let block_bytes = format.block_bytes();
    let (w, h) = (bw * 4, bh * 4);
    let texel = info.gpu.bytes_per_texel() as usize;
    let mut out = vec![0u8; w * h * depth * texel];
    for (i, block) in src.chunks(block_bytes).take(bw * bh * depth).enumerate() {
        let (z, y, x) = (i / (bw * bh), (i / bw) % bh, i % bw);
        let at = |tx: usize, ty: usize| ((z * h + y * 4 + ty) * w + x * 4 + tx) * texel;
        match info.gpu {
            T::Rgba8Unorm | T::Rgba8UnormSrgb => {
                let mut texels = [[0u8; 4]; 16];
                vk_decode::decode_block_rgba8(&format, block, &mut texels);
                for (k, t) in texels.iter().enumerate() {
                    let o = at(k % 4, k / 4);
                    out[o..o + 4].copy_from_slice(t);
                }
            }
            _ => {
                let mut texels = [[0f32; 4]; 16];
                vk_decode::decode_block(&format, block, &mut texels);
                for (k, t) in texels.iter().enumerate() {
                    let o = at(k % 4, k / 4);
                    for (c, v) in t.iter().take(texel / 2).enumerate() {
                        out[o + c * 2..o + c * 2 + 2].copy_from_slice(&super::packed::f32_to_f16(*v).to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

/// The uncompressed format of the decoded texels of an emulated compressed format (what `glGetTexImage` converts
/// from).
pub fn emulated_plain_info(info: &FormatInfo) -> FormatInfo {
    let internal = match info.gpu {
        T::R16Float => GL_R16F,
        T::Rg16Float => GL_RG16F,
        T::Rgba16Float => GL_RGBA16F,
        _ if info.srgb => GL_SRGB8_ALPHA8,
        _ => GL_RGBA8,
    };
    let plain = *base_format_info(internal).expect("plain format");
    FormatInfo { kind: info.kind, components: info.components, ..plain }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::{base_format_info, format_info};

    fn info(f: u32) -> FormatInfo {
        *base_format_info(f).unwrap()
    }

    #[test]
    fn decoded_formats() {
        let d = decoded_format_info(&info(GL_COMPRESSED_RED_RGTC1)).unwrap();
        assert_eq!((d.gpu, d.components, d.kind), (T::R32Float, 1, ComponentKind::Unorm));
        let d = decoded_format_info(&info(GL_COMPRESSED_SIGNED_RG_RGTC2)).unwrap();
        assert_eq!((d.gpu, d.components, d.kind), (T::Rg32Float, 2, ComponentKind::Snorm));
        let d = decoded_format_info(&info(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT)).unwrap();
        assert_eq!((d.gpu, d.components, d.kind), (T::Rgba32Float, 4, ComponentKind::Float));
        assert!(decoded_format_info(&info(GL_COMPRESSED_RGBA8_ETC2_EAC)).is_none());
        assert!(decoded_format_info(&info(GL_COMPRESSED_RGBA_ASTC_4x4_KHR)).is_none());
        assert!(decoded_format_info(&info(GL_COMPRESSED_RGBA_FXT1_3DFX)).is_some());
        assert!(decoded_format_info(&info(GL_RGBA8)).is_none());
    }

    #[test]
    fn rgtc_encode_decode_round_trip() {
        let i = info(GL_COMPRESSED_RG_RGTC2);
        let (w, h) = (5usize, 6usize);
        let texels: Vec<f32> = (0..w * h * 2).map(|k| (k % 7) as f32 / 7.0).collect();
        let blocks = encode_compressed(&i, &texels, w, h, 1);
        assert_eq!(blocks.len(), 2 * 2 * 16);
        let out = decode_compressed_cpu(&i, &blocks, 2, 2).unwrap();
        assert_eq!(out.len(), 8 * 8 * 2);
        for y in 0..h {
            for x in 0..w {
                for k in 0..2 {
                    let want = texels[(y * w + x) * 2 + k];
                    let got = out[(y * 8 + x) * 2 + k];
                    assert!((got - want).abs() < 0.08, "({x},{y},{k}): {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn s3tc_encode_decode_solid() {
        for f in [GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, GL_COMPRESSED_RGBA_BPTC_UNORM] {
            let i = info(f);
            let texels: Vec<f32> = (0..16).flat_map(|_| [0.25f32, 0.5, 0.75, 1.0]).collect();
            let blocks = encode_compressed(&i, &texels, 4, 4, 1);
            assert_eq!(blocks.len(), i.compressed.unwrap().block_bytes as usize);
            let out = decode_compressed_cpu(&i, &blocks, 1, 1).unwrap();
            for t in out.chunks(4) {
                for (k, want) in [0.25f32, 0.5, 0.75, 1.0].iter().enumerate() {
                    assert!((t[k] - want).abs() < 0.03, "{f:#x}: {t:?}");
                }
            }
        }
    }

    #[test]
    fn rgb_dxt1_reads_alpha_one() {
        let i = info(GL_COMPRESSED_RGB_S3TC_DXT1_EXT);
        // c0 <= c1: 3-color mode; all indices 3 = transparent black in RGBA DXT1
        let blocks = [0u8, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];
        let out = decode_compressed_cpu(&i, &blocks, 1, 1).unwrap();
        assert!(out.chunks(4).all(|t| t == [0.0, 0.0, 0.0, 1.0]));
        let out = decode_compressed_cpu(&info(GL_COMPRESSED_RGBA_S3TC_DXT1_EXT), &blocks, 1, 1).unwrap();
        assert!(out.chunks(4).all(|t| t == [0.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn emulated_plain_formats() {
        let e = format_info(GL_COMPRESSED_RG11_EAC, gpu::Features::empty()).unwrap();
        let p = emulated_plain_info(&e);
        assert_eq!((p.gpu, p.components), (T::Rg16Float, 2));
        let e = format_info(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR, gpu::Features::empty()).unwrap();
        assert!(e.compressed.unwrap().emulated);
        assert_eq!(emulated_plain_info(&e).gpu, T::Rgba8UnormSrgb);
        let e = format_info(GL_COMPRESSED_RGBA_ASTC_6x6_KHR, gpu::Features::empty()).unwrap();
        assert_eq!(emulated_plain_info(&e).gpu, T::Rgba16Float);
    }
}
