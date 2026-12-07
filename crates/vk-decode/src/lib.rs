//! CPU decoders for the block-compressed texture formats of Vulkan: BC1 to BC7, ETC2 and EAC, and ASTC (LDR, HDR,
//! and the 3D footprints of `VK_EXT_texture_compression_astc_3d`).
//!
//! The emulator uploads decoded texels to an uncompressed texture, so everything here turns blocks into texels.
//! The functions are pure, keep no state and never panic, whatever the block bytes are. Texels come out x
//! fastest, then y, then z, like the layout of an uncompressed image.
//!
//! Colour channels of UNORM and SNORM formats decode to `f32` in [0, 1] and [-1, 1]. The SRGB formats decode to
//! linear values for the colour channels (the alpha channel is always linear) with [`decode_block`] and
//! [`decode_image`], and to the encoded 8-bit values, with no round trip, with [`decode_image_rgba8`]. Formats
//! with fewer than four channels fill the rest like an uncompressed texture does: `(r, 0, 0, 1)` and
//! `(r, g, 0, 1)`; BC6H and BC1 without alpha give an alpha of 1.
//!
//! The decoders follow the format specifications and match the Vulkan CTS reference decoders (`tcuCompressedTexture`
//! and `tcuAstcUtil`) on valid blocks, with the three deliberate differences listed below.
//!
//! # Differences from the CTS reference decoders
//!
//! - BC1 blocks whose two endpoints are equal use the three-colour mode, as the BC1 specification says (the test is
//!   `color0 > color1` for four colours). The CTS decoder takes the four-colour path and gives the endpoint colour
//!   for index 3, where this crate gives black (transparent black for the alpha flavour).
//! - BC4 and BC5 SNORM values are `v / 127`, clamped to -1, as the Vulkan specification defines SNORM. The CTS
//!   decoder divides by 128, so its +127 comes out as 0.992.
//! - The ASTC LDR profile converts a 16-bit endpoint result `c` to `c / 65535`, the Vulkan UNORM16 conversion; the CTS
//!   decoder uses `c / 65536` (and 1.0 for 65535). The two differ by less than 1.6e-5, and the 8-bit sRGB results
//!   are identical.
//!
//! Everything else was compared texel for texel against the CTS code, built as a differential oracle, on random and
//! forced-mode blocks of every format: BC1 to BC7 (all 8 BC7 modes and all 32 BC6H mode codes, signed and unsigned),
//! ETC2 and EAC (every colour mode and both signs), and ASTC (LDR, sRGB and HDR with every colour endpoint mode,
//! one to four partitions, dual plane, the 2D footprints, the 3D footprints and real encoder output).

mod astc;
mod bc;
mod common;
mod etc2;

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;

use common::{unorm8, SRGB_TO_LINEAR};

/// The compression scheme of a format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Codec {
    /// BC1 (DXT1) without alpha.
    Bc1Rgb,
    /// BC1 with one-bit alpha.
    Bc1Rgba,
    /// BC2 (DXT3), explicit 4-bit alpha.
    Bc2,
    /// BC3 (DXT5), interpolated alpha.
    Bc3,
    /// BC4, one channel.
    Bc4,
    /// BC5, two channels.
    Bc5,
    /// BC6H, HDR RGB.
    Bc6h,
    /// BC7.
    Bc7,
    /// ETC2 RGB8.
    Etc2Rgb,
    /// ETC2 RGB8 with one-bit alpha.
    Etc2Rgba1,
    /// ETC2 RGB8 with EAC alpha.
    Etc2Rgba8,
    /// EAC, one 11-bit channel.
    EacR11,
    /// EAC, two 11-bit channels.
    EacRg11,
    /// ASTC with the given block footprint; `z` is 1 for the 2D footprints.
    Astc { x: u8, y: u8, z: u8 },
}

/// A compressed texture format: a codec plus the flags that tell the Vulkan variants apart.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Format {
    pub codec: Codec,
    /// The colour channels are sRGB encoded (the `_SRGB_BLOCK` formats).
    pub srgb: bool,
    /// Signed values: SNORM for BC4, BC5 and EAC, SFLOAT for BC6H.
    pub signed: bool,
    /// ASTC HDR (the `_SFLOAT_BLOCK` formats). It takes precedence over `srgb`.
    pub hdr: bool,
}

/// The ASTC 2D footprints in the order of the Vulkan format numbers.
const ASTC_2D: [(u8, u8); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

/// The ASTC 3D footprints in the order of the Vulkan format numbers.
const ASTC_3D: [(u8, u8, u8); 10] =
    [(3, 3, 3), (4, 3, 3), (4, 4, 3), (4, 4, 4), (5, 4, 4), (5, 5, 4), (5, 5, 5), (6, 5, 5), (6, 6, 5), (6, 6, 6)];

/// First Vulkan format number of the BC, ETC2 and EAC block formats (`VK_FORMAT_BC1_RGB_UNORM_BLOCK`).
const VK_FIRST: i32 = 131;
/// `VK_FORMAT_ASTC_4x4_UNORM_BLOCK`.
const VK_ASTC_2D: i32 = 157;
/// `VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK`.
const VK_ASTC_HDR: i32 = 1000066000;
/// `VK_FORMAT_ASTC_3x3x3_UNORM_BLOCK_EXT`.
const VK_ASTC_3D: i32 = 1000288000;

impl Format {
    /// A format from its parts.
    pub const fn new(codec: Codec, srgb: bool, signed: bool, hdr: bool) -> Format {
        Format { codec, srgb, signed, hdr }
    }

    /// The format of a Vulkan `VkFormat` value, or `None` if it is not a block-compressed format handled here.
    ///
    /// The BC, ETC2, EAC and ASTC formats, including the ASTC HDR formats and the 3D ASTC formats of
    /// `VK_EXT_texture_compression_astc_3d`.
    pub fn from_vk_format(vk: i32) -> Option<Format> {
        use Codec::*;
        // Block formats in Vulkan numbering order (BC1 RGB UNORM is 131): codec and the signed flag, with the
        // UNORM and SRGB variants alternating where there are both.
        const TABLE: [(Codec, bool, bool); 26] = [
            (Bc1Rgb, true, false),
            (Bc1Rgb, true, false),
            (Bc1Rgba, true, false),
            (Bc1Rgba, true, false),
            (Bc2, true, false),
            (Bc2, true, false),
            (Bc3, true, false),
            (Bc3, true, false),
            (Bc4, false, false),
            (Bc4, false, true),
            (Bc5, false, false),
            (Bc5, false, true),
            (Bc6h, false, false),
            (Bc6h, false, true),
            (Bc7, true, false),
            (Bc7, true, false),
            (Etc2Rgb, true, false),
            (Etc2Rgb, true, false),
            (Etc2Rgba1, true, false),
            (Etc2Rgba1, true, false),
            (Etc2Rgba8, true, false),
            (Etc2Rgba8, true, false),
            (EacR11, false, false),
            (EacR11, false, true),
            (EacRg11, false, false),
            (EacRg11, false, true),
        ];
        let n = vk.checked_sub(VK_FIRST)?;
        if let Some(&(codec, has_srgb, signed)) = usize::try_from(n).ok().and_then(|n| TABLE.get(n)) {
            // The flag pairs alternate UNORM, SRGB (or UNORM, SNORM) from the first entry of each pair.
            return Some(Format::new(codec, has_srgb && n % 2 == 1, signed, false));
        }
        if let Some(i) = vk.checked_sub(VK_ASTC_2D).filter(|&i| (0..28).contains(&i)) {
            let (x, y) = ASTC_2D[i as usize / 2];
            return Some(Format::new(Astc { x, y, z: 1 }, i % 2 == 1, false, false));
        }
        if let Some(i) = vk.checked_sub(VK_ASTC_HDR).filter(|&i| (0..14).contains(&i)) {
            let (x, y) = ASTC_2D[i as usize];
            return Some(Format::new(Astc { x, y, z: 1 }, false, false, true));
        }
        if let Some(i) = vk.checked_sub(VK_ASTC_3D).filter(|&i| (0..30).contains(&i)) {
            let (x, y, z) = ASTC_3D[i as usize / 3];
            return Some(Format::new(Astc { x, y, z }, i % 3 == 1, false, i % 3 == 2));
        }
        None
    }

    /// The Vulkan `VkFormat` value of this format, or `None` for a combination that has none (an ASTC footprint
    /// Vulkan does not define, or flags the codec does not have).
    pub fn vk_format(&self) -> Option<i32> {
        // Round-trips through the decoder of the numbers; the ranges are small enough to search.
        (VK_FIRST..VK_FIRST + 26)
            .chain(VK_ASTC_2D..VK_ASTC_2D + 28)
            .chain(VK_ASTC_HDR..VK_ASTC_HDR + 14)
            .chain(VK_ASTC_3D..VK_ASTC_3D + 30)
            .find(|&vk| Format::from_vk_format(vk) == Some(*self))
    }

    /// Whether the decoder supports the format. Every codec does; an ASTC footprint must be one of the 14 2D or
    /// 10 3D footprints. Blocks of an unsupported format decode to the ASTC error colour, magenta `(1, 0, 1, 1)`.
    pub fn is_supported(&self) -> bool {
        match self.codec {
            Codec::Astc { x, y, z } => {
                if z == 1 {
                    ASTC_2D.contains(&(x, y))
                } else {
                    ASTC_3D.contains(&(x, y, z))
                }
            }
            _ => true,
        }
    }

    /// Width, height and depth of a block in texels.
    pub fn block_dim(&self) -> (u32, u32, u32) {
        match self.codec {
            Codec::Astc { x, y, z } => (x as u32, y as u32, z as u32),
            _ => (4, 4, 1),
        }
    }

    /// Size of a block in bytes.
    pub fn block_bytes(&self) -> usize {
        match self.codec {
            Codec::Bc1Rgb | Codec::Bc1Rgba | Codec::Bc4 | Codec::Etc2Rgb | Codec::Etc2Rgba1 | Codec::EacR11 => 8,
            _ => 16,
        }
    }

    /// Number of texels in a block.
    pub fn texels_per_block(&self) -> usize {
        let (x, y, z) = self.block_dim();
        (x * y * z) as usize
    }

    /// Whether the colour channels are sRGB encoded in the stored domain of this format.
    fn is_srgb(&self) -> bool {
        self.srgb
            && !self.hdr
            && matches!(
                self.codec,
                Codec::Bc1Rgb
                    | Codec::Bc1Rgba
                    | Codec::Bc2
                    | Codec::Bc3
                    | Codec::Bc7
                    | Codec::Etc2Rgb
                    | Codec::Etc2Rgba1
                    | Codec::Etc2Rgba8
                    | Codec::Astc { .. }
            )
    }
}

/// The error colour of an undecodable ASTC block, also used for unsupported formats.
const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// The block bytes as a 16-byte block, zero-padded when `block` is shorter.
fn padded(block: &[u8]) -> [u8; 16] {
    let mut b = [0u8; 16];
    let n = block.len().min(16);
    b[..n].copy_from_slice(&block[..n]);
    b
}

/// Decodes a block into `out`, which must hold exactly `format.texels_per_block()` texels. Colour values are in
/// the stored domain: for sRGB formats the encoded values divided by 255, otherwise the final values.
fn decode_stored(f: &Format, b: &[u8; 16], out: &mut [[f32; 4]]) {
    let mut bytes = [[0u8; 4]; 16];
    let eight_bit = match f.codec {
        Codec::Bc1Rgb => {
            bc::bc1(&b[..8], false, &mut bytes);
            true
        }
        Codec::Bc1Rgba => {
            bc::bc1(&b[..8], true, &mut bytes);
            true
        }
        Codec::Bc2 => {
            bc::bc2(b, &mut bytes);
            true
        }
        Codec::Bc3 => {
            bc::bc3(b, &mut bytes);
            true
        }
        Codec::Bc7 => {
            bc::bc7(b, &mut bytes);
            true
        }
        Codec::Etc2Rgb => {
            etc2::rgb8(&b[..8], &mut bytes);
            true
        }
        Codec::Etc2Rgba1 => {
            etc2::rgb8_a1(&b[..8], &mut bytes);
            true
        }
        Codec::Etc2Rgba8 => {
            etc2::rgba8(b, &mut bytes);
            true
        }
        _ => false,
    };
    if eight_bit {
        for (o, t) in out.iter_mut().zip(bytes) {
            *o = t.map(|v| v as f32 / 255.0);
        }
        return;
    }
    match f.codec {
        Codec::Bc4 => {
            let mut r = [0.0f32; 16];
            bc::bc4(&b[..8], f.signed, &mut r);
            for (o, v) in out.iter_mut().zip(r) {
                *o = [v, 0.0, 0.0, 1.0];
            }
        }
        Codec::Bc5 => {
            let mut rg = [[0.0f32; 2]; 16];
            bc::bc5(b, f.signed, &mut rg);
            for (o, v) in out.iter_mut().zip(rg) {
                *o = [v[0], v[1], 0.0, 1.0];
            }
        }
        Codec::Bc6h => {
            let mut rgb = [[0.0f32; 3]; 16];
            bc::bc6h(b, f.signed, &mut rgb);
            for (o, v) in out.iter_mut().zip(rgb) {
                *o = [v[0], v[1], v[2], 1.0];
            }
        }
        Codec::EacR11 => {
            let mut r = [0.0f32; 16];
            etc2::eac_r11(&b[..8], f.signed, &mut r);
            for (o, v) in out.iter_mut().zip(r) {
                *o = [v, 0.0, 0.0, 1.0];
            }
        }
        Codec::EacRg11 => {
            let mut rg = [[0.0f32; 2]; 16];
            etc2::eac_rg11(b, f.signed, &mut rg);
            for (o, v) in out.iter_mut().zip(rg) {
                *o = [v[0], v[1], 0.0, 1.0];
            }
        }
        Codec::Astc { x, y, z } => {
            let mode = if f.hdr {
                astc::Mode::Hdr
            } else if f.srgb {
                astc::Mode::Srgb
            } else {
                astc::Mode::Unorm
            };
            astc::decode(b, (x as usize, y as usize, z as usize), mode, out);
        }
        _ => {}
    }
}

/// Linear value of an sRGB-encoded channel stored as `encoded / 255`.
fn linearize(v: f32) -> f32 {
    SRGB_TO_LINEAR[(v.clamp(0.0, 1.0) * 255.0 + 0.5) as usize]
}

/// Converts a texel from the stored domain to linear values.
fn to_linear(f: &Format, t: [f32; 4]) -> [f32; 4] {
    if f.is_srgb() {
        [linearize(t[0]), linearize(t[1]), linearize(t[2]), t[3]]
    } else {
        t
    }
}

/// Converts a texel from the stored domain to 8-bit values, sRGB encoded for the sRGB formats.
fn to_rgba8(t: [f32; 4]) -> [u8; 4] {
    t.map(unorm8)
}

/// The sRGB encoding of a linear value in [0, 1], as an 8-bit value.
fn srgb_encode8(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let e = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    unorm8(e)
}

/// Decodes one block into linear `f32` texels.
///
/// `block` holds the `block_bytes()` bytes of the block (missing bytes read as zero) and `out` receives
/// `texels_per_block()` texels in x-fastest order; a shorter `out` receives the first texels only. An
/// unsupported format fills `out` with magenta.
pub fn decode_block(f: &Format, block: &[u8], out: &mut [[f32; 4]]) {
    if !f.is_supported() {
        out.fill(MAGENTA);
        return;
    }
    let b = padded(block);
    let n = f.texels_per_block();
    if out.len() >= n {
        decode_stored(f, &b, &mut out[..n]);
        for t in &mut out[..n] {
            *t = to_linear(f, *t);
        }
    } else {
        let mut tmp = [[0.0f32; 4]; 216];
        decode_stored(f, &b, &mut tmp[..n]);
        for (o, t) in out.iter_mut().zip(tmp) {
            *o = to_linear(f, t);
        }
    }
}

/// Decodes one block into 8-bit texels, like [`decode_image_rgba8`] does for a whole image.
///
/// The sRGB formats give the encoded values, the others `round(value * 255)` with the value clamped to [0, 1], so
/// negative SNORM values and HDR values above 1 saturate.
pub fn decode_block_rgba8(f: &Format, block: &[u8], out: &mut [[u8; 4]]) {
    if !f.is_supported() {
        out.fill(MAGENTA.map(unorm8));
        return;
    }
    let b = padded(block);
    let n = f.texels_per_block();
    let mut tmp = [[0.0f32; 4]; 216];
    decode_stored(f, &b, &mut tmp[..n]);
    for (o, t) in out.iter_mut().zip(tmp) {
        *o = to_rgba8(t);
    }
}

/// The size of the decoded image, or `None` if it is empty or too large to address.
fn image_len(width: u32, height: u32, depth: u32) -> Option<usize> {
    let n = (width as usize).checked_mul(height as usize)?.checked_mul(depth as usize)?;
    // Keep the byte size of the largest texel (16 bytes) within `isize`.
    (n > 0 && n.checked_mul(16).is_some_and(|b| b <= isize::MAX as usize)).then_some(n)
}

/// Decodes a whole image, converting each stored-domain texel with `map`. Blocks are laid out x fastest, then y,
/// then z, with `ceil(width / block width)` blocks per row; texels of partial blocks beyond the image are dropped.
/// Missing data reads as zero blocks.
fn decode_image_with<T: Copy>(
    f: &Format,
    data: &[u8],
    width: u32,
    height: u32,
    depth: u32,
    fill: T,
    map: impl Fn(&Format, [f32; 4]) -> T,
) -> Vec<T> {
    let Some(len) = image_len(width, height, depth) else {
        return Vec::new();
    };
    if !f.is_supported() {
        return vec![fill; len];
    }
    let (bx, by, bz) = f.block_dim();
    let (nx, ny, nz) = (width.div_ceil(bx), height.div_ceil(by), depth.div_ceil(bz));
    let bytes = f.block_bytes();
    let (w, h) = (width as usize, height as usize);
    let (bxu, byu) = (bx as usize, by as usize);
    let mut out = vec![fill; len];
    let mut texels = vec![[0.0f32; 4]; f.texels_per_block()];
    for kz in 0..nz as usize {
        for ky in 0..ny as usize {
            for kx in 0..nx as usize {
                let index = (kz * ny as usize + ky) * nx as usize + kx;
                let block = data.get(index * bytes..).map_or(&[][..], |rest| &rest[..bytes.min(rest.len())]);
                decode_stored(f, &padded(block), &mut texels);
                let x_end = (bxu).min(w - kx * bxu);
                let y_end = (byu).min(h - ky * byu);
                let z_end = (bz as usize).min(depth as usize - kz * bz as usize);
                for z in 0..z_end {
                    for y in 0..y_end {
                        let src = &texels[(z * byu + y) * bxu..][..x_end];
                        let row = ((kz * bz as usize + z) * h + ky * byu + y) * w + kx * bxu;
                        for (o, t) in out[row..row + x_end].iter_mut().zip(src) {
                            *o = map(f, *t);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Decodes an image of `width` x `height` x `depth` texels into linear `f32` texels, x fastest, then y, then z.
///
/// `data` holds the blocks in row-major order, x fastest, then y, then z (for the 2D formats `depth` counts
/// independent slices of blocks). Partial blocks at the right, bottom and back edges are cropped; bytes missing
/// from the end of `data` read as zero blocks. An image with no texels, or too large to address, gives an empty
/// vector. An unsupported format gives magenta.
pub fn decode_image(f: &Format, data: &[u8], width: u32, height: u32, depth: u32) -> Vec<[f32; 4]> {
    decode_image_with(f, data, width, height, depth, MAGENTA, to_linear)
}

/// Decodes an image into 8-bit texels: `round(value * 255)` with the value clamped to [0, 1] for the linear
/// formats, and the encoded 8-bit values for the sRGB formats (they are what the decoder produces, so there is no
/// loss from a linear round trip). The block layout and edge handling are those of [`decode_image`].
///
/// Signed and HDR formats clamp: negative SNORM values become 0 and HDR values above 1 become 255.
pub fn decode_image_rgba8(f: &Format, data: &[u8], width: u32, height: u32, depth: u32) -> Vec<[u8; 4]> {
    decode_image_with(f, data, width, height, depth, MAGENTA.map(unorm8), |_, t| to_rgba8(t))
}

/// Decodes an image into sRGB-encoded 8-bit texels, for upload to an `*_SRGB` texture.
///
/// For the sRGB formats these are the values straight from the decoder, the same bytes as
/// [`decode_image_rgba8`]. For the other formats the colour channels are the linear values encoded with the sRGB
/// transfer function; the alpha channel is never encoded.
pub fn decode_image_srgb8(f: &Format, data: &[u8], width: u32, height: u32, depth: u32) -> Vec<[u8; 4]> {
    if f.is_srgb() {
        return decode_image_rgba8(f, data, width, height, depth);
    }
    decode_image_with(f, data, width, height, depth, MAGENTA.map(unorm8), |_, t| {
        [srgb_encode8(t[0]), srgb_encode8(t[1]), srgb_encode8(t[2]), unorm8(t[3])]
    })
}
