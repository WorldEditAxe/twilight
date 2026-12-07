//! Vulkan formats over WebGPU's: the table, the CPU conversion of packed formats WebGPU lacks, vertex formats and
//! the format feature flags the physical device reports.

use std::sync::atomic::{AtomicBool, Ordering};

use gpu::{Feature, Features, FormatKind, TextureAspect, TextureFormat, VertexFormat};
use vk_types::*;

/// How the Vulkan texel layout maps to the WebGPU one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Conv {
    /// Same bytes.
    Direct,
    /// A format whose bytes differ from the texture holding it (WebGPU has no such format): the texture has four
    /// logical channels (R, G, B, A of the Vulkan format; those the format lacks read zero, and alpha one) in a
    /// container of the format's numeric class, and every transfer between the texture and a buffer converts through
    /// [`PackedLayout`] on the GPU (see [`crate::packedwrite`] and [`crate::transfer`]). 8-bit unorm packed formats
    /// (`R5G6B5`...) also have the CPU conversion [`unpack`] / [`pack`].
    Packed(PackedLayout),
}

/// How the fields of a packed texel convert to the channels of the texture holding them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Num {
    /// Field / (2^bits - 1).
    Unorm,
    /// Two's complement field / (2^(bits-1) - 1), at least -1.
    Snorm,
    /// The field.
    Uint,
    /// The field, sign-extended.
    Sint,
    /// 16 or 32 bits of IEEE float.
    Float,
    /// The field as a float (`USCALED`): the texture holds the channels as floats, whole numbers.
    Uscaled,
    /// The sign-extended field as a float (`SSCALED`).
    Sscaled,
    /// 8-bit sRGB: the texture is an sRGB one and its bytes are moved through a view of the linear sibling.
    Srgb,
    /// An unsigned float of 5 exponent bits and the rest mantissa (the 11 and 10-bit fields of `B10G11R11_UFLOAT_PACK32`) in a half
    /// float texture: the field shifted up to the half float's mantissa is the half float of the same value (see [`set_ufloat_in_halves`]).
    Ufloat,
}

impl Num {
    /// The class of the texture channels: floats, signed or unsigned integers.
    pub fn kind(self) -> FormatKind {
        match self {
            Num::Uint => FormatKind::Uint,
            Num::Sint => FormatKind::Sint,
            _ => FormatKind::Float,
        }
    }
}

/// Bit positions of the channels of a packed format: `(shift, bits)` per channel, `bits == 0` when the format lacks
/// the channel. A shift counts bits from the first byte of the texel (little endian); a channel lies within one
/// 32-bit word of the texel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PackedLayout {
    /// Bytes per texel in the Vulkan layout.
    pub bytes: u32,
    pub r: (u32, u32),
    pub g: (u32, u32),
    pub b: (u32, u32),
    pub a: (u32, u32),
    pub num: Num,
}

impl PackedLayout {
    /// The channels as `[r, g, b, a]`.
    pub fn channels(&self) -> [(u32, u32); 4] {
        [self.r, self.g, self.b, self.a]
    }

    /// The format has an alpha channel.
    pub fn has_alpha(&self) -> bool {
        self.a.1 != 0
    }
}

const fn pl(bytes: u32, r: (u32, u32), g: (u32, u32), b: (u32, u32), a: (u32, u32)) -> PackedLayout {
    PackedLayout { bytes, r, g, b, a, num: Num::Unorm }
}

const fn plw(bytes: u32, num: Num, r: (u32, u32), g: (u32, u32), b: (u32, u32), a: (u32, u32)) -> PackedLayout {
    PackedLayout { bytes, r, g, b, a, num }
}

/// What the engine knows about a Vulkan format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FormatInfo {
    pub vk: VkFormat,
    /// The WebGPU format of the texture holding it.
    pub gpu: TextureFormat,
    /// Bytes of a texel (a block for compressed formats) in the Vulkan layout, as buffer copies see it.
    pub texel_bytes: u32,
    pub conv: Conv,
    /// The WebGPU feature the format needs, if any.
    pub feature: Option<Feature>,
    /// A block-compressed format: its codec. The texture holds the decoded texels (`gpu`), the image keeps the blocks
    /// themselves in a shadow (see [`crate::blocks`]); `texel_bytes` is the size of a block.
    pub block: Option<vk_decode::Format>,
    /// A multi-planar or packed 4:2:2 format (see [`crate::ycbcr`]): `gpu` and `texel_bytes` are those of its first plane
    /// (of its one plane, for a packed format, whose texel is two pixels); the image is made of one image per plane.
    pub planar: Option<crate::ycbcr::Planar>,
}

impl FormatInfo {
    /// An integer color format: whether it is signed. (Scaled formats are held in float textures.)
    pub fn integer_class(&self) -> Option<bool> {
        let name = format!("{:?}", self.gpu);
        if name.ends_with("Uint") {
            Some(false)
        } else if name.ends_with("Sint") {
            Some(true)
        } else {
            None
        }
    }

    /// A scaled format (`USCALED`, `SSCALED`): whole numbers that shaders see as floats.
    pub fn is_scaled(&self) -> bool {
        matches!(self.conv, Conv::Packed(p) if matches!(p.num, Num::Uscaled | Num::Sscaled))
    }

    /// A format with an alpha channel and nothing else (`A8_UNORM`): its texture is a red one (see [`texel_swizzle`]), so a color
    /// attachment of it has the alpha of the fragment's color written to red.
    pub fn is_alpha_only(&self) -> bool {
        self.vk == VK_FORMAT_A8_UNORM
    }

    /// A signed normalized format held in a float texture, which keeps the minimum of its fields (-128 of 8 bits) one step
    /// below -1 so that copies bring the bits back: what is read from it is clamped to -1.
    pub fn snorm_in_float(&self) -> bool {
        matches!(self.conv, Conv::Packed(p) if p.num == Num::Snorm) && matches!(self.gpu, TextureFormat::Rgba16Float | TextureFormat::Rgba32Float)
    }

    /// A 16-bit normalized format held in a float texture (see [`set_norm16_in_floats`]): the texture keeps what a blend makes of the
    /// colors unrounded, where the format's own texture rounds it to 16 bits after each draw (the CTS compares them to a step).
    pub fn norm16_in_float(&self) -> bool {
        self.gpu == TextureFormat::Rgba32Float && matches!(self.conv, Conv::Packed(p) if matches!(p.num, Num::Unorm | Num::Snorm) && p.channels().iter().any(|c| c.1 == 16))
    }

    /// `B10G11R11_UFLOAT_PACK32` held in a half float texture (see [`set_ufloat_in_halves`]).
    pub fn ufloat_in_half(&self) -> bool {
        matches!(self.conv, Conv::Packed(p) if p.num == Num::Ufloat)
    }
}

/// The depth `depth` as the unorm depth format `vk` holds it: the nearest multiple of its step (a float depth format holds it as
/// it is). `Depth24Plus` is a 32-bit float on most adapters and the 16-bit depth of a combined format has no texture of its own, so a
/// clear value they keep unrounded would read back differently from what a copy to the format's bytes gives. A plain `D16_UNORM`
/// is a `Depth16Unorm` texture, which rounds the clear itself and is left alone: rounded here to 0.5 + half a step, the clear of 0.5
/// would sit above a fragment of depth 0.5, which the host compares unrounded and passes where a device that rounds the fragment
/// to 16 bits finds them equal (the 16-sample `conservative_with_full_coverage` cases).
pub fn quantize_depth(vk: VkFormat, depth: f32) -> f32 {
    let max = match vk {
        VK_FORMAT_D16_UNORM_S8_UINT => 65535.0,
        VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D24_UNORM_S8_UINT => 16777215.0,
        _ => return depth,
    };
    (depth.clamp(0.0, 1.0) * max).round() * unorm_step(max)
}

/// The largest unorm value of the depth of `vk` when [`quantize_depth`] rounds its clears, for a fragment that is to be compared with them.
pub fn rounded_depth_max(vk: VkFormat) -> Option<f32> {
    match vk {
        VK_FORMAT_D16_UNORM_S8_UINT => Some(65535.0),
        VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D24_UNORM_S8_UINT => Some(16777215.0),
        _ => None,
    }
}

/// The float of the unorm depth value 1 of `max` (65535.0 or 16777215.0) in the depth passes: a value `v` stands for the float
/// `v * unorm_step(max)`, made the same on the host and in the shaders (a multiplication is correctly rounded everywhere, a
/// division is not), so a depth copied through its bytes comes back as the very float it was.
pub fn unorm_step(max: f32) -> f32 {
    1.0 / max
}

/// `unorm_step(max)` as a WGSL literal (which reads back as the same f32).
pub fn unorm_step_wgsl(max: f32) -> String {
    format!("{:e}", unorm_step(max))
}

/// What `VkDepthBiasRepresentationInfoEXT` makes of a depth bias constant for the WebGPU depth bias of a depth format
/// (whole multiples of the format's smallest step): the Vulkan constant is a count of `r`, the least representable value
/// of the Vulkan format, of the unorm 24-bit format, or one.
///
/// A float depth buffer has a different step at every depth; the one of depths in [0.5, 1) stands for all of them.
pub fn depth_bias_factor(vk: VkFormat, gpu: TextureFormat, representation: VkDepthBiasRepresentationEXT) -> f32 {
    // The log2 of the step of the Vulkan format (its unorm bits, or the 24 of a float's mantissa) and of the texture's.
    let steps = |f: VkFormat, t: Option<TextureFormat>| -> i32 {
        match (f, t) {
            (VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT, None) => 16,
            (VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D24_UNORM_S8_UINT, None) => 24,
            (_, None) => 24,
            (_, Some(TextureFormat::Depth16Unorm)) => 16,
            (_, Some(_)) => 24,
        }
    };
    let vk_bits = steps(vk, None);
    let texture_bits = steps(vk, Some(gpu));
    let r_bits = match representation {
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT => 24,
        VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT => 0,
        _ => vk_bits,
    };
    // A unorm format forced to unorm is the format's own step.
    let r_bits = if representation == VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT && vk_bits != 24 && matches!(vk, VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT) {
        vk_bits
    } else {
        r_bits
    };
    2f32.powi(texture_bits - r_bits)
}

/// `VkDepthBiasRepresentationInfoEXT`: what the constant of a depth bias is a count of, and whether it must be exactly that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiasRepr {
    pub representation: VkDepthBiasRepresentationEXT,
    pub exact: bool,
}

impl BiasRepr {
    pub fn of(info: &VkDepthBiasRepresentationInfoEXT) -> BiasRepr {
        BiasRepr { representation: info.depthBiasRepresentation, exact: info.depthBiasExact != 0 }
    }
}

/// A constant depth bias the vertex stage adds to the depth (see [`vk_shader::DEPTH_BIAS_OFFSET`]): WebGPU's bias is a count
/// of the steps of its own, which a float depth buffer does not have, and which the CTS needs exactly for an exact bias.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShaderBias {
    /// The bias added to the depth, before the clamp: the constant times the least representable value `r` of the
    /// representation (the constant itself for a float representation).
    pub value: f32,
    /// `r` is the step of a float depth at the depth of the vertex, `2^(e-23)` (and `value` the constant): the stage scales.
    pub float_step: bool,
}

/// How the constant depth bias `constant` of a draw to depth format (`vk`, `gpu`) is applied: `Err(count)`, the WebGPU bias
/// (a count of the texture's steps), or `Ok` the bias the vertex stage adds.
///
/// Exact biases and the float representation are the stage's: the hardware's step is not the specification's. An inexact bias
/// of the format's or of unorm steps stays the hardware's (it may be off by up to the factor of two the specification allows).
pub fn bias_plan(vk: VkFormat, gpu: TextureFormat, repr: Option<BiasRepr>, constant: f32) -> Result<ShaderBias, f32> {
    // The step of the unorm format, or of the unorm value a float depth is forced to (24 bits).
    let bits = match vk {
        VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT => 16,
        _ => 24,
    };
    let unorm_step = 2f32.powi(-bits);
    let Some(BiasRepr { representation, exact }) = repr else {
        // `Depth24Plus` has the bits the adapter gives it (a 32-bit float on most, whose step changes with the depth), so a
        // bias of the Vulkan unorm format it stands for is the vertex stage's, in the steps of that format.
        return if constant != 0.0 && matches!(gpu, TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8) {
            Ok(ShaderBias { value: constant * unorm_step, float_step: false })
        } else {
            Err(constant)
        };
    };
    let float_depth = matches!(gpu, TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8);
    match representation {
        VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT => Ok(ShaderBias { value: constant, float_step: false }),
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT if exact => Ok(ShaderBias { value: constant * unorm_step, float_step: false }),
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT if exact => {
            Ok(if float_depth { ShaderBias { value: constant, float_step: true } } else { ShaderBias { value: constant * unorm_step, float_step: false } })
        }
        _ => Err(constant * depth_bias_factor(vk, gpu, representation)),
    }
}

/// [`bias_plan`] for the depth attachment of a subpass (none: no depth to bias, the constant as it is).
pub fn bias_plan_of(depth: Option<FormatInfo>, repr: Option<BiasRepr>, constant: f32) -> Result<ShaderBias, f32> {
    match depth {
        Some(f) => bias_plan(f.vk, f.gpu, repr, constant),
        None => Err(constant),
    }
}

impl FormatInfo {
    pub fn is_depth_stencil(&self) -> bool {
        matches!(self.gpu.kind(), FormatKind::Depth | FormatKind::Stencil)
    }

    pub fn is_compressed(&self) -> bool {
        self.block.is_some()
    }

    pub fn block_dim(&self) -> (u32, u32) {
        let (w, h, _) = self.block_dim3();
        (w, h)
    }

    /// The width, height and depth of a texel block (1 x 1 x 1 for the formats that are not block-compressed).
    pub fn block_dim3(&self) -> (u32, u32, u32) {
        self.block.map_or((1, 1, 1), |b| b.block_dim())
    }

    /// The aspects a full view of the format has.
    pub fn aspects(&self) -> VkImageAspectFlags {
        if self.gpu.has_depth() && self.gpu.has_stencil() {
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
        } else if self.gpu.has_depth() {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else if self.gpu.has_stencil() {
            VK_IMAGE_ASPECT_STENCIL_BIT
        } else {
            VK_IMAGE_ASPECT_COLOR_BIT
        }
    }

    /// How the destination of a color attachment of the format reads for the logical and the advanced blend operations: the
    /// class of its values, the sample type of the texture that holds them and the bits of each channel (`None` for the formats
    /// those operations do not apply to: scaled, planar, compressed and depth-stencil ones).
    pub fn dst_class(&self) -> Option<(vk_shader::DstClass, vk_shader::SampleKind, [u8; 4])> {
        use vk_shader::{DstClass, SampleKind};
        if self.is_scaled() || self.planar.is_some() || self.block.is_some() || self.is_depth_stencil() {
            return None;
        }
        let sample = match self.gpu.kind() {
            FormatKind::Float => SampleKind::Float,
            FormatKind::Uint => SampleKind::Uint,
            FormatKind::Sint => SampleKind::Sint,
            _ => return None,
        };
        if let Conv::Packed(p) = self.conv {
            let class = match p.num {
                Num::Unorm => DstClass::Unorm,
                Num::Snorm => DstClass::Snorm,
                Num::Uint | Num::Sint => DstClass::Int,
                _ => DstClass::Float,
            };
            let [r, g, b, a] = p.channels().map(|(_, bits)| bits as u8);
            return Some((class, sample, [r, g, b, a]));
        }
        // (A format WebGPU has: its name says the channels, their bits and the numeric type.)
        let name = self.gpu.as_str();
        let class = match () {
            _ if name.contains("srgb") => DstClass::Float,
            _ if name.ends_with("unorm") => DstClass::Unorm,
            _ if name.ends_with("snorm") => DstClass::Snorm,
            _ if name.ends_with("uint") || name.ends_with("sint") => DstClass::Int,
            _ => DstClass::Float,
        };
        let mut bits = [0u8; 4];
        let (mut letters, mut digits): (Vec<usize>, String) = (Vec::new(), String::new());
        let flush = |letters: &mut Vec<usize>, digits: &mut String, bits: &mut [u8; 4]| {
            if let Ok(n) = digits.parse::<u8>() {
                for &c in letters.iter() {
                    bits[c] = n;
                }
            }
            letters.clear();
            digits.clear();
        };
        for ch in name.chars() {
            match ch {
                'r' | 'g' | 'b' | 'a' if digits.is_empty() => letters.push("rgba".find(ch).unwrap_or(0)),
                'r' | 'g' | 'b' | 'a' => {
                    flush(&mut letters, &mut digits, &mut bits);
                    letters.push("rgba".find(ch).unwrap_or(0));
                }
                '0'..='9' => digits.push(ch),
                _ => break,
            }
        }
        flush(&mut letters, &mut digits, &mut bits);
        // (The packed floats "rg11b10ufloat" and the shared exponent format are not named by channel bits: floats ignore them.)
        Some((class, sample, bits))
    }

    /// Whether the format is sRGB-encoded.
    pub fn is_srgb(&self) -> bool {
        self.gpu.as_str().contains("srgb")
    }

    /// Bytes per row of blocks covering `width` texels, in the Vulkan layout.
    pub fn row_bytes(&self, width: u32) -> u64 {
        width.div_ceil(self.block_dim().0) as u64 * self.texel_bytes as u64
    }

    /// Bytes of a (texel) block of `aspect` in the Vulkan layout (depth-stencil formats copy one aspect at a time).
    pub fn aspect_bytes(&self, aspect: VkImageAspectFlags) -> u32 {
        match (self.gpu, aspect) {
            (_, VK_IMAGE_ASPECT_STENCIL_BIT) => 1,
            (_, VK_IMAGE_ASPECT_DEPTH_BIT) if self.vk == VK_FORMAT_D16_UNORM_S8_UINT => 2,
            (TextureFormat::Depth24PlusStencil8, VK_IMAGE_ASPECT_DEPTH_BIT) => 4,
            (TextureFormat::Depth32FloatStencil8, VK_IMAGE_ASPECT_DEPTH_BIT) => 4,
            _ => self.texel_bytes,
        }
    }
}

/// For a format whose texture has the bytes of another channel order: where each of the format's R, G, B and A comes
/// from in the texture's R, G, B, A (0..=3), or reads as zero (4) or one (5).
pub fn texel_swizzle(f: VkFormat) -> Option<[u32; 4]> {
    match f {
        VK_FORMAT_A8_UNORM => Some([4, 4, 4, 0]),
        VK_FORMAT_B8G8R8A8_SNORM => Some([2, 1, 0, 3]),
        _ => None,
    }
}

/// A color in the channel order of the texture of `info`'s format (see [`texel_swizzle`]): each channel where the texture keeps it.
pub fn texture_order(info: &FormatInfo, v: [f64; 4]) -> [f64; 4] {
    let Some(from) = texel_swizzle(info.vk) else { return v };
    let mut stored = [0.0; 4];
    for (k, &t) in from.iter().enumerate().filter(|(_, t)| **t < 4) {
        stored[t as usize] = v[k];
    }
    stored
}

/// The least common multiple (the row pitch of a copy through a buffer is a multiple of 256 bytes and of the texel).
pub fn lcm(a: u64, b: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    a / gcd(a, b) * b
}

/// The clear color as an image of the format keeps it: a signed normalized packed format holds its channels at the
/// precision of its bits (the texture holding it has more).
pub fn clear_value(info: &FormatInfo, v: [f64; 4]) -> [f64; 4] {
    let Conv::Packed(p) = info.conv else { return v };
    if matches!(p.num, Num::Uscaled | Num::Sscaled) {
        // A scaled format holds whole numbers, within the range of its bits.
        let mut out = v;
        for (k, (_, bits)) in p.channels().into_iter().enumerate() {
            if bits != 0 {
                let (lo, hi) = if p.num == Num::Uscaled { (0.0, ((1u64 << bits) - 1) as f64) } else { (-((1u64 << (bits - 1)) as f64), ((1u64 << (bits - 1)) - 1) as f64) };
                out[k] = v[k].round().clamp(lo, hi);
            }
        }
        return out;
    }
    if p.num == Num::Ufloat {
        // An unsigned float holds the nearest of its values (the half float texture would keep more bits, and negative values).
        let mut out = v;
        for (k, (_, bits)) in p.channels().into_iter().enumerate() {
            if bits != 0 {
                out[k] = ufloat_value(ufloat_code(v[k], bits - 5), bits - 5);
            }
        }
        return out;
    }
    if p.num != Num::Snorm {
        return v;
    }
    let mut out = v;
    for (k, (_, bits)) in p.channels().into_iter().enumerate() {
        if bits != 0 {
            let max = ((1u64 << (bits - 1)) - 1) as f64;
            out[k] = (v[k].clamp(-1.0, 1.0) * max).round() / max;
        }
    }
    out
}

/// The bytes of a texel of an 8-bit signed normalized format holding the clear value `v`.
pub fn snorm8_texel(gpu: TextureFormat, v: [f64; 4]) -> Option<Vec<u8>> {
    let channels = match gpu {
        TextureFormat::R8Snorm => 1,
        TextureFormat::Rg8Snorm => 2,
        TextureFormat::Rgba8Snorm => 4,
        _ => return None,
    };
    Some(v[..channels].iter().map(|c| (c.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8).collect())
}

/// The field of an unsigned float with 5 exponent bits and `mbits` mantissa bits holding `v`: negative and NaN values are zero, the
/// large ones the largest finite value (infinity stays), the others are rounded to nearest.
pub fn ufloat_code(v: f64, mbits: u32) -> u32 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    let (inf, max) = (31 << mbits, (30 << mbits) | ((1 << mbits) - 1));
    if v.is_infinite() {
        return inf;
    }
    let e = v.log2().floor().max(-14.0);
    let step = (e - f64::from(mbits)).exp2();
    let units = (v / step).round();
    // (A rounded-up mantissa carries into the exponent: the sum of the two fields is the same.)
    let code = if e == -14.0 { units as u32 } else { (((e as i32 + 15) as u32) << mbits) + (units as u32 - (1 << mbits)) };
    code.min(max)
}

/// The value of the field `code` of an unsigned float with 5 exponent bits and `mbits` mantissa bits.
pub fn ufloat_value(code: u32, mbits: u32) -> f64 {
    let (e, m) = (code >> mbits, code & ((1 << mbits) - 1));
    let frac = f64::from(m) / f64::from(1u32 << mbits);
    match e {
        0 => frac * (-14f64).exp2(),
        31 if m == 0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + frac) * f64::from(e as i32 - 15).exp2(),
    }
}

/// The texel word of the unsigned float formats `E5B9G9R9_UFLOAT_PACK32` and `B10G11R11_UFLOAT_PACK32` holding the color
/// `v`, for the clear of an image whose texture cannot be a render target (none other of the formats has such a texture).
pub fn ufloat_texel(gpu: TextureFormat, v: [f64; 4]) -> Option<u32> {
    let small = ufloat_code;
    match gpu {
        TextureFormat::Rg11b10Ufloat => Some(small(v[0], 6) | small(v[1], 6) << 11 | small(v[2], 5) << 22),
        TextureFormat::Rgb9e5Ufloat => {
            const MAX: f64 = 65408.0; // (2^9 - 1) / 2^9 * 2^(31 - 15)
            let [r, g, b] = [v[0], v[1], v[2]].map(|c| if c.is_nan() { 0.0 } else { c.clamp(0.0, MAX) });
            let largest = r.max(g).max(b);
            let mut exponent = (largest.log2().floor().max(-16.0) as i32) + 16;
            let mut denominator = f64::from(exponent - 24).exp2();
            if (largest / denominator + 0.5).floor() == 512.0 {
                exponent += 1;
                denominator *= 2.0;
            }
            let m = |c: f64| (c / denominator + 0.5).floor() as u32;
            Some(m(r) | m(g) << 9 | m(b) << 18 | (exponent as u32) << 27)
        }
        _ => None,
    }
}

/// A 64-bit integer color format (`R64_UINT`, `R64_SINT`): a texture of two 32-bit channels that only shaders' storage images
/// (reads, writes and, with `shaderImageInt64Atomics`, atomic operations) and transfers use.
pub fn is_int64(f: VkFormat) -> bool {
    matches!(f, VK_FORMAT_R64_UINT | VK_FORMAT_R64_SINT)
}

/// Whether two formats are in one compatibility class, the formats an image may be viewed as: uncompressed color formats of
/// the same texel size, and the block-compressed formats that differ in the transfer function only.
pub fn same_class(a: &FormatInfo, b: &FormatInfo) -> bool {
    match (a.block, b.block) {
        (Some(x), Some(y)) => vk_decode::Format { srgb: false, ..x } == vk_decode::Format { srgb: false, ..y },
        (None, None) => !a.is_depth_stencil() && !b.is_depth_stencil() && a.planar.is_none() && b.planar.is_none() && a.texel_bytes == b.texel_bytes,
        _ => false,
    }
}

/// Whether the 16-bit normalized formats (`R16_UNORM` ... `R16G16B16A16_SNORM`) are held in float textures. WebGPU has
/// textures of these formats only with `texture-formats-tier1`, which browsers do not all offer (headless Chrome on
/// SwiftShader does not): `PhysicalDevice::new` sets this when the adapter lacks the feature (as it sets the storage tiers of
/// the shader translator), and the formats are then emulated like those WebGPU never had (see [`Conv::Packed`]).
static NORM16_IN_FLOATS: AtomicBool = AtomicBool::new(false);

/// Sets whether the 16-bit normalized formats are held in float textures (see [`NORM16_IN_FLOATS`]).
pub fn set_norm16_in_floats(on: bool) {
    NORM16_IN_FLOATS.store(on, Ordering::Relaxed);
}

/// Whether `B10G11R11_UFLOAT_PACK32` is held in a half float texture. WebGPU renders to `rg11b10ufloat` only with
/// `rg11b10ufloat-renderable`: `PhysicalDevice::new` sets this when the adapter lacks it, and the format is then a packed one (see
/// [`Conv::Packed`], [`Num::Ufloat`]) whose texture is a color attachment, blends and filters. A half float holds every value of the
/// 11 and 10-bit unsigned floats exactly (the same exponent, more mantissa), so transfers keep the bits; what a draw renders is
/// rounded to the format when it is copied out.
static UFLOAT_IN_HALVES: AtomicBool = AtomicBool::new(false);

/// Sets whether `B10G11R11_UFLOAT_PACK32` is held in a half float texture (see [`UFLOAT_IN_HALVES`]).
pub fn set_ufloat_in_halves(on: bool) {
    UFLOAT_IN_HALVES.store(on, Ordering::Relaxed);
}

/// `B10G11R11_UFLOAT_PACK32` held in a half float texture (see [`UFLOAT_IN_HALVES`]).
pub fn ufloat_in_halves_info() -> FormatInfo {
    let direct = format_info_with(VK_FORMAT_B10G11R11_UFLOAT_PACK32, false).expect("B10G11R11_UFLOAT_PACK32 is in the table");
    FormatInfo { gpu: TextureFormat::Rgba16Float, conv: Conv::Packed(plw(4, Num::Ufloat, (0, 11), (11, 11), (22, 10), (0, 0))), feature: None, ..direct }
}

/// The format of the texels of a buffer view of `f`: `format_info`'s, but `B10G11R11_UFLOAT_PACK32` keeps its own texture, which is
/// sampled and copied into without `rg11b10ufloat-renderable` (only an image of it is rendered to through half floats).
pub fn texel_buffer_info(f: VkFormat) -> Option<FormatInfo> {
    if f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 {
        return format_info_with(f, false);
    }
    format_info(f)
}

/// The table: `None` for formats the emulator cannot back with a WebGPU texture.
pub fn format_info(f: VkFormat) -> Option<FormatInfo> {
    if f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && UFLOAT_IN_HALVES.load(Ordering::Relaxed) {
        return Some(ufloat_in_halves_info());
    }
    format_info_with(f, NORM16_IN_FLOATS.load(Ordering::Relaxed))
}

/// [`format_info`] for an adapter that has the 16-bit normalized textures (`norm16_in_floats` false) or has not.
pub fn format_info_with(f: VkFormat, norm16_in_floats: bool) -> Option<FormatInfo> {
    use TextureFormat as T;
    if let Some(b) = vk_decode::Format::from_vk_format(f).filter(|b| b.is_supported()) {
        // Block-compressed: WebGPU's compressed textures are optional and could not return the exact blocks anyway.
        return Some(FormatInfo { vk: f, gpu: decoded_format(&b), texel_bytes: b.block_bytes() as u32, conv: Conv::Direct, feature: None, block: Some(b), planar: None });
    }
    let d = Conv::Direct;
    if let Some(p) = crate::ycbcr::planar(f) {
        // The first plane's texture holds the plane (a packed format's texel is two pixels).
        // (A plane is a texture of its own: the 16-bit ones need the real formats, not the emulation.)
        let plane = format_info_with(p.plane_format(0), false).expect("a plane format");
        return Some(FormatInfo { vk: f, planar: Some(p), block: None, ..plane });
    }
    let (gpu, bytes, conv): (TextureFormat, u32, Conv) = match f {
        // Without `texture-formats-tier1` the 16-bit normalized formats are held as the floats of a four channel 32-bit float
        // texture (a 16-bit value is exact in one, and filters and blends as the format would where the adapter does), and every
        // transfer converts through the layout, as for `R16_USCALED` and its kind.
        VK_FORMAT_R16_UNORM if norm16_in_floats => (T::Rgba32Float, 2, Conv::Packed(plw(2, Num::Unorm, (0, 16), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R16_SNORM if norm16_in_floats => (T::Rgba32Float, 2, Conv::Packed(plw(2, Num::Snorm, (0, 16), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R16G16_UNORM if norm16_in_floats => (T::Rgba32Float, 4, Conv::Packed(plw(4, Num::Unorm, (0, 16), (16, 16), (0, 0), (0, 0)))),
        VK_FORMAT_R16G16_SNORM if norm16_in_floats => (T::Rgba32Float, 4, Conv::Packed(plw(4, Num::Snorm, (0, 16), (16, 16), (0, 0), (0, 0)))),
        VK_FORMAT_R16G16B16_UNORM if norm16_in_floats => (T::Rgba32Float, 6, Conv::Packed(plw(6, Num::Unorm, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16A16_UNORM if norm16_in_floats => (T::Rgba32Float, 8, Conv::Packed(plw(8, Num::Unorm, (0, 16), (16, 16), (32, 16), (48, 16)))),
        VK_FORMAT_R16G16B16A16_SNORM if norm16_in_floats => (T::Rgba32Float, 8, Conv::Packed(plw(8, Num::Snorm, (0, 16), (16, 16), (32, 16), (48, 16)))),
        // 10 and 12 significant bits in the high bits of 16: the 16-bit normalized textures hold the bytes.
        VK_FORMAT_R10X6_UNORM_PACK16 | VK_FORMAT_R12X4_UNORM_PACK16 => (T::R16Unorm, 2, d),
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 | VK_FORMAT_R12X4G12X4_UNORM_2PACK16 => (T::Rg16Unorm, 4, d),
        VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16 | VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16 => (T::Rgba16Unorm, 8, d),
        VK_FORMAT_R8_UNORM => (T::R8Unorm, 1, d),
        VK_FORMAT_R8_SNORM => (T::R8Snorm, 1, d),
        VK_FORMAT_R8_UINT => (T::R8Uint, 1, d),
        VK_FORMAT_R8_SINT => (T::R8Sint, 1, d),
        VK_FORMAT_R8G8_UNORM => (T::Rg8Unorm, 2, d),
        VK_FORMAT_R8G8_SNORM => (T::Rg8Snorm, 2, d),
        VK_FORMAT_R8G8_UINT => (T::Rg8Uint, 2, d),
        VK_FORMAT_R8G8_SINT => (T::Rg8Sint, 2, d),
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => (T::Rgba8Unorm, 4, d),
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => (T::Rgba8UnormSrgb, 4, d),
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => (T::Rgba8Snorm, 4, d),
        VK_FORMAT_R8G8B8A8_UINT | VK_FORMAT_A8B8G8R8_UINT_PACK32 => (T::Rgba8Uint, 4, d),
        VK_FORMAT_R8G8B8A8_SINT | VK_FORMAT_A8B8G8R8_SINT_PACK32 => (T::Rgba8Sint, 4, d),
        VK_FORMAT_B8G8R8A8_UNORM => (T::Bgra8Unorm, 4, d),
        VK_FORMAT_B8G8R8A8_SRGB => (T::Bgra8UnormSrgb, 4, d),
        // A format with the bytes of a WebGPU format and another channel order: sampling swizzles it (`texel_swizzle`).
        VK_FORMAT_A8_UNORM => (T::R8Unorm, 1, d),
        // The WebGPU formats with a blue first lack these numeric types: the texture holds the channels in the order of RGBA.
        // (A snorm texture holds the bytes: a minimum of -128 comes out as it went in, which a conversion through the other
        // channel order would not give. It is not a render target for that reason.)
        VK_FORMAT_B8G8R8A8_SNORM => (T::Rgba8Snorm, 4, d),
        VK_FORMAT_B8G8R8A8_UINT => (T::Rgba8Uint, 4, Conv::Packed(plw(4, Num::Uint, (16, 8), (8, 8), (0, 8), (24, 8)))),
        VK_FORMAT_B8G8R8A8_SINT => (T::Rgba8Sint, 4, Conv::Packed(plw(4, Num::Sint, (16, 8), (8, 8), (0, 8), (24, 8)))),
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => (T::Rgb10a2Unorm, 4, Conv::Packed(plw(4, Num::Unorm, (20, 10), (10, 10), (0, 10), (30, 2)))),
        // (Dawn clamps the clear values of a 10-bit unsigned integer texture to 8 bits: the 16-bit texture holds them.)
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => (T::Rgba16Uint, 4, Conv::Packed(plw(4, Num::Uint, (20, 10), (10, 10), (0, 10), (30, 2)))),
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => (T::Rgb10a2Unorm, 4, d),
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => (T::Rgba16Uint, 4, Conv::Packed(plw(4, Num::Uint, (0, 10), (10, 10), (20, 10), (30, 2)))),
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => (T::Rg11b10Ufloat, 4, d),
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => (T::Rgb9e5Ufloat, 4, d),
        VK_FORMAT_R16_UNORM => (T::R16Unorm, 2, d),
        VK_FORMAT_R16_SNORM => (T::R16Snorm, 2, d),
        VK_FORMAT_R16_UINT => (T::R16Uint, 2, d),
        VK_FORMAT_R16_SINT => (T::R16Sint, 2, d),
        VK_FORMAT_R16_SFLOAT => (T::R16Float, 2, d),
        VK_FORMAT_R16G16_UNORM => (T::Rg16Unorm, 4, d),
        VK_FORMAT_R16G16_SNORM => (T::Rg16Snorm, 4, d),
        VK_FORMAT_R16G16_UINT => (T::Rg16Uint, 4, d),
        VK_FORMAT_R16G16_SINT => (T::Rg16Sint, 4, d),
        VK_FORMAT_R16G16_SFLOAT => (T::Rg16Float, 4, d),
        VK_FORMAT_R16G16B16A16_UNORM => (T::Rgba16Unorm, 8, d),
        VK_FORMAT_R16G16B16A16_SNORM => (T::Rgba16Snorm, 8, d),
        VK_FORMAT_R16G16B16A16_UINT => (T::Rgba16Uint, 8, d),
        VK_FORMAT_R16G16B16A16_SINT => (T::Rgba16Sint, 8, d),
        VK_FORMAT_R16G16B16A16_SFLOAT => (T::Rgba16Float, 8, d),
        VK_FORMAT_R32_UINT => (T::R32Uint, 4, d),
        VK_FORMAT_R32_SINT => (T::R32Sint, 4, d),
        VK_FORMAT_R32_SFLOAT => (T::R32Float, 4, d),
        VK_FORMAT_R32G32_UINT => (T::Rg32Uint, 8, d),
        VK_FORMAT_R32G32_SINT => (T::Rg32Sint, 8, d),
        VK_FORMAT_R32G32_SFLOAT => (T::Rg32Float, 8, d),
        // 64-bit integers: the two words of the value are the two channels of a 32-bit texture, the low word first as in memory
        // (shaders read, write and do atomic operations on them as 64-bit values, see `is_int64`).
        VK_FORMAT_R64_UINT => (T::Rg32Uint, 8, d),
        VK_FORMAT_R64_SINT => (T::Rg32Sint, 8, d),
        VK_FORMAT_R32G32B32A32_UINT => (T::Rgba32Uint, 16, d),
        VK_FORMAT_R32G32B32A32_SINT => (T::Rgba32Sint, 16, d),
        VK_FORMAT_R32G32B32A32_SFLOAT => (T::Rgba32Float, 16, d),
        VK_FORMAT_D16_UNORM => (T::Depth16Unorm, 2, d),
        VK_FORMAT_D32_SFLOAT => (T::Depth32Float, 4, d),
        VK_FORMAT_X8_D24_UNORM_PACK32 => (T::Depth24Plus, 4, d),
        VK_FORMAT_D24_UNORM_S8_UINT => (T::Depth24PlusStencil8, 4, d),
        // WebGPU has no 16-bit depth with stencil: the depth is held at 24 bits (a copy to a buffer rounds it back to 16).
        VK_FORMAT_D16_UNORM_S8_UINT => (T::Depth24PlusStencil8, 4, d),
        VK_FORMAT_D32_SFLOAT_S8_UINT => (T::Depth32FloatStencil8, 8, d),
        VK_FORMAT_S8_UINT => (T::Stencil8, 1, d),
        // Packed formats WebGPU lacks: backed by RGBA8, converted on the CPU.
        VK_FORMAT_R5G6B5_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (11, 5), (5, 6), (0, 5), (0, 0)))),
        VK_FORMAT_B5G6R5_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (0, 5), (5, 6), (11, 5), (0, 0)))),
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (12, 4), (8, 4), (4, 4), (0, 4)))),
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (4, 4), (8, 4), (12, 4), (0, 4)))),
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (8, 4), (4, 4), (0, 4), (12, 4)))),
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (0, 4), (4, 4), (8, 4), (12, 4)))),
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (11, 5), (6, 5), (1, 5), (0, 1)))),
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (1, 5), (6, 5), (11, 5), (0, 1)))),
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (10, 5), (5, 5), (0, 5), (15, 1)))),
        VK_FORMAT_R4G4_UNORM_PACK8 => (T::Rg8Unorm, 1, Conv::Packed(pl(1, (4, 4), (0, 4), (0, 0), (0, 0)))),
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => (T::Rgba8Unorm, 2, Conv::Packed(pl(2, (0, 5), (5, 5), (10, 5), (15, 1)))),
        // Formats with fewer channels than any WebGPU one, or another byte layout: four logical channels in a texture
        // of the numeric class (8-bit sRGB in an sRGB texture, whose bytes are moved through the linear sibling).
        VK_FORMAT_R8_SRGB => (T::Rgba8UnormSrgb, 1, Conv::Packed(plw(1, Num::Srgb, (0, 8), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R8G8_SRGB => (T::Rgba8UnormSrgb, 2, Conv::Packed(plw(2, Num::Srgb, (0, 8), (8, 8), (0, 0), (0, 0)))),
        VK_FORMAT_R8G8B8_UNORM => (T::Rgba8Unorm, 3, Conv::Packed(plw(3, Num::Unorm, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_UNORM => (T::Rgba8Unorm, 3, Conv::Packed(plw(3, Num::Unorm, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_R8G8B8_SRGB => (T::Rgba8UnormSrgb, 3, Conv::Packed(plw(3, Num::Srgb, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_SRGB => (T::Rgba8UnormSrgb, 3, Conv::Packed(plw(3, Num::Srgb, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_R8G8B8_SNORM => (T::Rgba16Float, 3, Conv::Packed(plw(3, Num::Snorm, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_SNORM => (T::Rgba16Float, 3, Conv::Packed(plw(3, Num::Snorm, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_R8G8B8_UINT => (T::Rgba8Uint, 3, Conv::Packed(plw(3, Num::Uint, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_UINT => (T::Rgba8Uint, 3, Conv::Packed(plw(3, Num::Uint, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_R8G8B8_SINT => (T::Rgba8Sint, 3, Conv::Packed(plw(3, Num::Sint, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_SINT => (T::Rgba8Sint, 3, Conv::Packed(plw(3, Num::Sint, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_R16G16B16_UNORM => (T::Rgba16Unorm, 6, Conv::Packed(plw(6, Num::Unorm, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16_SNORM => (T::Rgba32Float, 6, Conv::Packed(plw(6, Num::Snorm, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16_UINT => (T::Rgba16Uint, 6, Conv::Packed(plw(6, Num::Uint, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16_SINT => (T::Rgba16Sint, 6, Conv::Packed(plw(6, Num::Sint, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16_SFLOAT => (T::Rgba16Float, 6, Conv::Packed(plw(6, Num::Float, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R32G32B32_UINT => (T::Rgba32Uint, 12, Conv::Packed(plw(12, Num::Uint, (0, 32), (32, 32), (64, 32), (0, 0)))),
        VK_FORMAT_R32G32B32_SINT => (T::Rgba32Sint, 12, Conv::Packed(plw(12, Num::Sint, (0, 32), (32, 32), (64, 32), (0, 0)))),
        VK_FORMAT_R32G32B32_SFLOAT => (T::Rgba32Float, 12, Conv::Packed(plw(12, Num::Float, (0, 32), (32, 32), (64, 32), (0, 0)))),
        // 10-bit signed channels: WebGPU has no signed 10-bit texture. Normalized ones are held as half floats (10 bits
        // convert exactly), integer ones as 16-bit integers.
        VK_FORMAT_A2B10G10R10_SNORM_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Snorm, (0, 10), (10, 10), (20, 10), (30, 2)))),
        VK_FORMAT_A2R10G10B10_SNORM_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Snorm, (20, 10), (10, 10), (0, 10), (30, 2)))),
        VK_FORMAT_A2B10G10R10_SINT_PACK32 => (T::Rgba16Sint, 4, Conv::Packed(plw(4, Num::Sint, (0, 10), (10, 10), (20, 10), (30, 2)))),
        VK_FORMAT_A2R10G10B10_SINT_PACK32 => (T::Rgba16Sint, 4, Conv::Packed(plw(4, Num::Sint, (20, 10), (10, 10), (0, 10), (30, 2)))),
        // The scaled formats hold their whole numbers as floats: half floats are exact up to 11 bits, the 16-bit ones need 32.
        VK_FORMAT_R8_USCALED => (T::Rgba16Float, 1, Conv::Packed(plw(1, Num::Uscaled, (0, 8), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R8_SSCALED => (T::Rgba16Float, 1, Conv::Packed(plw(1, Num::Sscaled, (0, 8), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R8G8_USCALED => (T::Rgba16Float, 2, Conv::Packed(plw(2, Num::Uscaled, (0, 8), (8, 8), (0, 0), (0, 0)))),
        VK_FORMAT_R8G8_SSCALED => (T::Rgba16Float, 2, Conv::Packed(plw(2, Num::Sscaled, (0, 8), (8, 8), (0, 0), (0, 0)))),
        VK_FORMAT_R8G8B8_USCALED => (T::Rgba16Float, 3, Conv::Packed(plw(3, Num::Uscaled, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_R8G8B8_SSCALED => (T::Rgba16Float, 3, Conv::Packed(plw(3, Num::Sscaled, (0, 8), (8, 8), (16, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_USCALED => (T::Rgba16Float, 3, Conv::Packed(plw(3, Num::Uscaled, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_B8G8R8_SSCALED => (T::Rgba16Float, 3, Conv::Packed(plw(3, Num::Sscaled, (16, 8), (8, 8), (0, 8), (0, 0)))),
        VK_FORMAT_R8G8B8A8_USCALED => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Uscaled, (0, 8), (8, 8), (16, 8), (24, 8)))),
        VK_FORMAT_R8G8B8A8_SSCALED => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Sscaled, (0, 8), (8, 8), (16, 8), (24, 8)))),
        VK_FORMAT_B8G8R8A8_USCALED => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Uscaled, (16, 8), (8, 8), (0, 8), (24, 8)))),
        VK_FORMAT_B8G8R8A8_SSCALED => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Sscaled, (16, 8), (8, 8), (0, 8), (24, 8)))),
        VK_FORMAT_A8B8G8R8_USCALED_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Uscaled, (0, 8), (8, 8), (16, 8), (24, 8)))),
        VK_FORMAT_A8B8G8R8_SSCALED_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Sscaled, (0, 8), (8, 8), (16, 8), (24, 8)))),
        VK_FORMAT_R16_USCALED => (T::Rgba32Float, 2, Conv::Packed(plw(2, Num::Uscaled, (0, 16), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R16_SSCALED => (T::Rgba32Float, 2, Conv::Packed(plw(2, Num::Sscaled, (0, 16), (0, 0), (0, 0), (0, 0)))),
        VK_FORMAT_R16G16_USCALED => (T::Rgba32Float, 4, Conv::Packed(plw(4, Num::Uscaled, (0, 16), (16, 16), (0, 0), (0, 0)))),
        VK_FORMAT_R16G16_SSCALED => (T::Rgba32Float, 4, Conv::Packed(plw(4, Num::Sscaled, (0, 16), (16, 16), (0, 0), (0, 0)))),
        VK_FORMAT_R16G16B16_USCALED => (T::Rgba32Float, 6, Conv::Packed(plw(6, Num::Uscaled, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16_SSCALED => (T::Rgba32Float, 6, Conv::Packed(plw(6, Num::Sscaled, (0, 16), (16, 16), (32, 16), (0, 0)))),
        VK_FORMAT_R16G16B16A16_USCALED => (T::Rgba32Float, 8, Conv::Packed(plw(8, Num::Uscaled, (0, 16), (16, 16), (32, 16), (48, 16)))),
        VK_FORMAT_R16G16B16A16_SSCALED => (T::Rgba32Float, 8, Conv::Packed(plw(8, Num::Sscaled, (0, 16), (16, 16), (32, 16), (48, 16)))),
        VK_FORMAT_A2B10G10R10_USCALED_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Uscaled, (0, 10), (10, 10), (20, 10), (30, 2)))),
        VK_FORMAT_A2B10G10R10_SSCALED_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Sscaled, (0, 10), (10, 10), (20, 10), (30, 2)))),
        VK_FORMAT_A2R10G10B10_USCALED_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Uscaled, (20, 10), (10, 10), (0, 10), (30, 2)))),
        VK_FORMAT_A2R10G10B10_SSCALED_PACK32 => (T::Rgba16Float, 4, Conv::Packed(plw(4, Num::Sscaled, (20, 10), (10, 10), (0, 10), (30, 2)))),
        _ => return None,
    };
    // A packed format is filled by draws, which the signed 8-bit normalized textures only allow with the tier 1 feature.
    let feature = feature_of(gpu).or_else(|| {
        (conv != Conv::Direct && matches!(gpu, TextureFormat::R8Snorm | TextureFormat::Rg8Snorm | TextureFormat::Rgba8Snorm))
            .then_some(Feature::TextureFormatsTier1)
    });
    Some(FormatInfo { vk: f, gpu, texel_bytes: bytes, conv, feature, block: None, planar: None })
}

/// The WebGPU format of the texture that holds the decoded texels of a block-compressed format: what the sampler
/// returns, to the precision the CTS compares at. The 8-bit codecs keep their 8 bits (the sRGB ones as encoded values in
/// an sRGB texture, so a view of the other flavour reads the same bytes); the one- and two-channel 11 to 16-bit ones, the
/// signed ones and the HDR ones, and the ASTC LDR ones (which decode to 16 bits) are half floats.
pub fn decoded_format(b: &vk_decode::Format) -> TextureFormat {
    use vk_decode::Codec as C;
    match b.codec {
        C::Bc4 | C::EacR11 => TextureFormat::R16Float,
        C::Bc5 | C::EacRg11 => TextureFormat::Rg16Float,
        C::Bc6h => TextureFormat::Rgba16Float,
        C::Astc { .. } if b.hdr || !b.srgb => TextureFormat::Rgba16Float,
        _ if b.srgb => TextureFormat::Rgba8UnormSrgb,
        _ => TextureFormat::Rgba8Unorm,
    }
}

/// The WebGPU feature a texture format needs.
pub fn feature_of(f: TextureFormat) -> Option<Feature> {
    use TextureFormat as T;
    match f {
        T::R16Unorm | T::R16Snorm | T::Rg16Unorm | T::Rg16Snorm | T::Rgba16Unorm | T::Rgba16Snorm => {
            Some(Feature::TextureFormatsTier1)
        }
        T::Depth32FloatStencil8 => Some(Feature::Depth32FloatStencil8),
        _ => None,
    }
}

/// Whether the device can create textures of the format.
pub fn supported(info: &FormatInfo, features: Features) -> bool {
    info.feature.is_none_or(|f| features.has(f))
}

/// WebGPU's aspect for a Vulkan aspect mask (one bit; `COLOR` and both bits mean the whole texture).
pub fn aspect(mask: VkImageAspectFlags) -> TextureAspect {
    if mask == VK_IMAGE_ASPECT_DEPTH_BIT {
        TextureAspect::DepthOnly
    } else if mask == VK_IMAGE_ASPECT_STENCIL_BIT {
        TextureAspect::StencilOnly
    } else {
        TextureAspect::All
    }
}

fn expand(v: u32, bits: u32) -> u8 {
    match bits {
        0 => 255,
        1 => (v * 255) as u8,
        4 => (v * 17) as u8,
        5 => ((v << 3) | (v >> 2)) as u8,
        6 => ((v << 2) | (v >> 4)) as u8,
        _ => ((v * 255) / ((1 << bits) - 1)) as u8,
    }
}

fn squeeze(v: u8, bits: u32) -> u32 {
    if bits == 0 {
        return 0;
    }
    let max = (1u32 << bits) - 1;
    (v as u32 * max + 127) / 255
}

/// Vulkan-layout packed texels to the WebGPU texels backing the format (RGBA8, or RG8 for R4G4).
pub fn unpack(layout: PackedLayout, src: &[u8]) -> Vec<u8> {
    let n = layout.bytes as usize;
    let rg = layout.b.1 == 0 && layout.a.1 == 0;
    let mut out = Vec::with_capacity(src.len() / n * if rg { 2 } else { 4 });
    for t in src.chunks_exact(n) {
        let v = if n == 1 { t[0] as u32 } else { u16::from_le_bytes([t[0], t[1]]) as u32 };
        let ch = |(shift, bits): (u32, u32)| expand((v >> shift) & ((1u32 << bits.max(1)) - 1), bits);
        if rg {
            out.push(ch(layout.r));
            out.push(ch(layout.g));
        } else {
            out.extend_from_slice(&[ch(layout.r), ch(layout.g), ch(layout.b), ch(layout.a)]);
        }
    }
    out
}

/// The inverse of [`unpack`].
pub fn pack(layout: PackedLayout, src: &[u8]) -> Vec<u8> {
    let rg = layout.b.1 == 0 && layout.a.1 == 0;
    let step = if rg { 2 } else { 4 };
    let mut out = Vec::with_capacity(src.len() / step * layout.bytes as usize);
    for t in src.chunks_exact(step) {
        let mut v = squeeze(t[0], layout.r.1) << layout.r.0 | squeeze(t[1], layout.g.1) << layout.g.0;
        if !rg {
            v |= squeeze(t[2], layout.b.1) << layout.b.0 | squeeze(t[3], layout.a.1) << layout.a.0;
        }
        if layout.bytes == 1 {
            out.push(v as u8);
        } else {
            out.extend_from_slice(&(v as u16).to_le_bytes());
        }
    }
    out
}

/// The component count of a 64-bit vertex format (`R64_*`, `R64G64_*`, ...): WebGPU cannot fetch them, the vertex
/// shader does (as the raw words of the 64-bit values).
pub fn vertex_64bit_components(f: VkFormat) -> Option<u32> {
    match f {
        VK_FORMAT_R64_UINT | VK_FORMAT_R64_SINT | VK_FORMAT_R64_SFLOAT => Some(1),
        VK_FORMAT_R64G64_UINT | VK_FORMAT_R64G64_SINT | VK_FORMAT_R64G64_SFLOAT => Some(2),
        VK_FORMAT_R64G64B64_UINT | VK_FORMAT_R64G64B64_SINT | VK_FORMAT_R64G64B64_SFLOAT => Some(3),
        VK_FORMAT_R64G64B64A64_UINT | VK_FORMAT_R64G64B64A64_SINT | VK_FORMAT_R64G64B64A64_SFLOAT => Some(4),
        _ => None,
    }
}

/// The WebGPU vertex format for a Vulkan one (`None`: WebGPU cannot fetch it).
pub fn vertex_format(f: VkFormat) -> Option<VertexFormat> {
    use VertexFormat as V;
    Some(match f {
        VK_FORMAT_R8_UINT => V::Uint8,
        VK_FORMAT_R8G8_UINT => V::Uint8x2,
        VK_FORMAT_R8G8B8A8_UINT | VK_FORMAT_A8B8G8R8_UINT_PACK32 => V::Uint8x4,
        VK_FORMAT_R8_SINT => V::Sint8,
        VK_FORMAT_R8G8_SINT => V::Sint8x2,
        VK_FORMAT_R8G8B8A8_SINT | VK_FORMAT_A8B8G8R8_SINT_PACK32 => V::Sint8x4,
        VK_FORMAT_R8_UNORM => V::Unorm8,
        VK_FORMAT_R8G8_UNORM => V::Unorm8x2,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => V::Unorm8x4,
        VK_FORMAT_B8G8R8A8_UNORM => V::Unorm8x4Bgra,
        VK_FORMAT_R8_SNORM => V::Snorm8,
        VK_FORMAT_R8G8_SNORM => V::Snorm8x2,
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => V::Snorm8x4,
        VK_FORMAT_R16_UINT => V::Uint16,
        VK_FORMAT_R16G16_UINT => V::Uint16x2,
        VK_FORMAT_R16G16B16A16_UINT => V::Uint16x4,
        VK_FORMAT_R16_SINT => V::Sint16,
        VK_FORMAT_R16G16_SINT => V::Sint16x2,
        VK_FORMAT_R16G16B16A16_SINT => V::Sint16x4,
        VK_FORMAT_R16_UNORM => V::Unorm16,
        VK_FORMAT_R16G16_UNORM => V::Unorm16x2,
        VK_FORMAT_R16G16B16A16_UNORM => V::Unorm16x4,
        VK_FORMAT_R16_SNORM => V::Snorm16,
        VK_FORMAT_R16G16_SNORM => V::Snorm16x2,
        VK_FORMAT_R16G16B16A16_SNORM => V::Snorm16x4,
        VK_FORMAT_R16_SFLOAT => V::Float16,
        VK_FORMAT_R16G16_SFLOAT => V::Float16x2,
        VK_FORMAT_R16G16B16A16_SFLOAT => V::Float16x4,
        VK_FORMAT_R32_SFLOAT => V::Float32,
        VK_FORMAT_R32G32_SFLOAT => V::Float32x2,
        VK_FORMAT_R32G32B32_SFLOAT => V::Float32x3,
        VK_FORMAT_R32G32B32A32_SFLOAT => V::Float32x4,
        VK_FORMAT_R32_UINT => V::Uint32,
        VK_FORMAT_R32G32_UINT => V::Uint32x2,
        VK_FORMAT_R32G32B32_UINT => V::Uint32x3,
        VK_FORMAT_R32G32B32A32_UINT => V::Uint32x4,
        VK_FORMAT_R32_SINT => V::Sint32,
        VK_FORMAT_R32G32_SINT => V::Sint32x2,
        VK_FORMAT_R32G32B32_SINT => V::Sint32x3,
        VK_FORMAT_R32G32B32A32_SINT => V::Sint32x4,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => V::Unorm10_10_10_2,
        _ => return None,
    })
}

/// How vertex pulling decodes an attribute of format `f`: the formats WebGPU's own vertex fetch cannot do are fetched
/// by the vertex shader (`None`: not a vertex format). The sRGB formats are fetched as normalized values, with the color
/// components converted to linear when `linear_srgb` (see [`vertex_emulation`]).
pub fn pull_format(f: VkFormat, linear_srgb: bool) -> Option<vk_shader::AttribFormat> {
    use vk_shader::gl::*;
    use vk_shader::AttribFormat;
    #[derive(Clone, Copy)]
    enum Num {
        Unorm,
        Snorm,
        Uscaled,
        Sscaled,
        Uint,
        Sint,
    }
    let attr = |num: Num, bits: u32, size: u32| {
        let (gl_type, normalized, integer) = match (bits, num) {
            (8, Num::Unorm) => (GL_UNSIGNED_BYTE, true, false),
            (8, Num::Snorm) => (GL_BYTE, true, false),
            (8, Num::Uscaled) => (GL_UNSIGNED_BYTE, false, false),
            (8, Num::Sscaled) => (GL_BYTE, false, false),
            (8, Num::Uint) => (GL_UNSIGNED_BYTE, false, true),
            (8, Num::Sint) => (GL_BYTE, false, true),
            (16, Num::Unorm) => (GL_UNSIGNED_SHORT, true, false),
            (16, Num::Snorm) => (GL_SHORT, true, false),
            (16, Num::Uscaled) => (GL_UNSIGNED_SHORT, false, false),
            (16, Num::Sscaled) => (GL_SHORT, false, false),
            (16, Num::Uint) => (GL_UNSIGNED_SHORT, false, true),
            (16, Num::Sint) => (GL_SHORT, false, true),
            (32, Num::Uint) => (GL_UNSIGNED_INT, false, true),
            (32, Num::Sint) => (GL_INT, false, true),
            // Packed 2:10:10:10 (bits = 10).
            (10, Num::Unorm) => (GL_UNSIGNED_INT_2_10_10_10_REV, true, false),
            (10, Num::Snorm) => (GL_INT_2_10_10_10_REV, true, false),
            (10, Num::Uscaled) => (GL_UNSIGNED_INT_2_10_10_10_REV, false, false),
            (10, Num::Sscaled) => (GL_INT_2_10_10_10_REV, false, false),
            (10, Num::Uint) => (GL_UNSIGNED_INT_2_10_10_10_REV, false, true),
            _ => (GL_INT_2_10_10_10_REV, false, true),
        };
        AttribFormat { gl_type, size, normalized, integer }
    };
    let float = |gl_type, size| AttribFormat { gl_type, size, normalized: false, integer: false };
    let srgb = |size| AttribFormat { gl_type: if linear_srgb { PULL_SRGB8 } else { GL_UNSIGNED_BYTE }, size, normalized: true, integer: false };
    macro_rules! numeric {
        ($f:expr, $bits:expr, $size:expr, [$unorm:ident, $snorm:ident, $uscaled:ident, $sscaled:ident, $uint:ident, $sint:ident]) => {
            match $f {
                $unorm => return Some(attr(Num::Unorm, $bits, $size)),
                $snorm => return Some(attr(Num::Snorm, $bits, $size)),
                $uscaled => return Some(attr(Num::Uscaled, $bits, $size)),
                $sscaled => return Some(attr(Num::Sscaled, $bits, $size)),
                $uint => return Some(attr(Num::Uint, $bits, $size)),
                $sint => return Some(attr(Num::Sint, $bits, $size)),
                _ => {}
            }
        };
    }
    numeric!(f, 8, 1, [VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_USCALED, VK_FORMAT_R8_SSCALED, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT]);
    numeric!(f, 8, 2, [VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_USCALED, VK_FORMAT_R8G8_SSCALED, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT]);
    numeric!(f, 8, 3, [VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8_SSCALED, VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8_SINT]);
    numeric!(f, 8, 4, [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_USCALED, VK_FORMAT_R8G8B8A8_SSCALED, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT]);
    numeric!(f, 8, GL_BGR, [VK_FORMAT_B8G8R8_UNORM, VK_FORMAT_B8G8R8_SNORM, VK_FORMAT_B8G8R8_USCALED, VK_FORMAT_B8G8R8_SSCALED, VK_FORMAT_B8G8R8_UINT, VK_FORMAT_B8G8R8_SINT]);
    numeric!(f, 8, GL_BGRA, [VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SNORM, VK_FORMAT_B8G8R8A8_USCALED, VK_FORMAT_B8G8R8A8_SSCALED, VK_FORMAT_B8G8R8A8_UINT, VK_FORMAT_B8G8R8A8_SINT]);
    numeric!(f, 8, 4, [
        VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_FORMAT_A8B8G8R8_SNORM_PACK32, VK_FORMAT_A8B8G8R8_USCALED_PACK32,
        VK_FORMAT_A8B8G8R8_SSCALED_PACK32, VK_FORMAT_A8B8G8R8_UINT_PACK32, VK_FORMAT_A8B8G8R8_SINT_PACK32
    ]);
    numeric!(f, 16, 1, [VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_USCALED, VK_FORMAT_R16_SSCALED, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT]);
    numeric!(f, 16, 2, [VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_USCALED, VK_FORMAT_R16G16_SSCALED, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT]);
    numeric!(f, 16, 3, [
        VK_FORMAT_R16G16B16_UNORM, VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16_USCALED, VK_FORMAT_R16G16B16_SSCALED,
        VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16_SINT
    ]);
    numeric!(f, 16, 4, [
        VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_USCALED,
        VK_FORMAT_R16G16B16A16_SSCALED, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT
    ]);
    numeric!(f, 10, 4, [
        VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_SNORM_PACK32, VK_FORMAT_A2B10G10R10_USCALED_PACK32,
        VK_FORMAT_A2B10G10R10_SSCALED_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_A2B10G10R10_SINT_PACK32
    ]);
    numeric!(f, 10, GL_BGRA, [
        VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_SNORM_PACK32, VK_FORMAT_A2R10G10B10_USCALED_PACK32,
        VK_FORMAT_A2R10G10B10_SSCALED_PACK32, VK_FORMAT_A2R10G10B10_UINT_PACK32, VK_FORMAT_A2R10G10B10_SINT_PACK32
    ]);
    if let Some(n) = vertex_64bit_components(f) {
        // The raw words of the 64-bit values (an integer or a float one: the shader reads the same bits).
        return Some(float(vk_shader::gl::GL_DOUBLE, n));
    }
    Some(match f {
        VK_FORMAT_R8_SRGB => srgb(1),
        VK_FORMAT_R8G8_SRGB => srgb(2),
        VK_FORMAT_R8G8B8_SRGB => srgb(3),
        VK_FORMAT_B8G8R8_SRGB => srgb(GL_BGR),
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => srgb(4),
        VK_FORMAT_B8G8R8A8_SRGB => srgb(GL_BGRA),
        VK_FORMAT_R16_SFLOAT => float(GL_HALF_FLOAT, 1),
        VK_FORMAT_R16G16_SFLOAT => float(GL_HALF_FLOAT, 2),
        VK_FORMAT_R16G16B16_SFLOAT => float(GL_HALF_FLOAT, 3),
        VK_FORMAT_R16G16B16A16_SFLOAT => float(GL_HALF_FLOAT, 4),
        VK_FORMAT_R32_SFLOAT => float(GL_FLOAT, 1),
        VK_FORMAT_R32G32_SFLOAT => float(GL_FLOAT, 2),
        VK_FORMAT_R32G32B32_SFLOAT => float(GL_FLOAT, 3),
        VK_FORMAT_R32G32B32A32_SFLOAT => float(GL_FLOAT, 4),
        VK_FORMAT_R32_UINT => attr(Num::Uint, 32, 1),
        VK_FORMAT_R32G32_UINT => attr(Num::Uint, 32, 2),
        VK_FORMAT_R32G32B32_UINT => attr(Num::Uint, 32, 3),
        VK_FORMAT_R32G32B32A32_UINT => attr(Num::Uint, 32, 4),
        VK_FORMAT_R32_SINT => attr(Num::Sint, 32, 1),
        VK_FORMAT_R32G32_SINT => attr(Num::Sint, 32, 2),
        VK_FORMAT_R32G32B32_SINT => attr(Num::Sint, 32, 3),
        VK_FORMAT_R32G32B32A32_SINT => attr(Num::Sint, 32, 4),
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => AttribFormat { gl_type: GL_UNSIGNED_INT_10F_11F_11F_REV, size: 3, normalized: false, integer: false },
        _ => return None,
    })
}

/// The scalar class a vertex fetch of format `f` produces for the shader: float (floating point, normalized and scaled
/// formats), signed or unsigned integer (`None`: not a vertex format, or a 64-bit one).
pub fn vertex_class(f: VkFormat) -> Option<vk_shader::SampleKind> {
    use vk_shader::gl::{GL_BYTE, GL_INT, GL_INT_2_10_10_10_REV, GL_SHORT};
    use vk_shader::SampleKind;
    if vertex_64bit_components(f).is_some() {
        return None;
    }
    let a = pull_format(f, false)?;
    Some(match (a.integer, a.gl_type) {
        (false, _) => SampleKind::Float,
        (true, GL_BYTE | GL_SHORT | GL_INT | GL_INT_2_10_10_10_REV) => SampleKind::Sint,
        (true, _) => SampleKind::Uint,
    })
}

/// Bytes of one attribute of a vertex format (to validate offsets against strides).
pub fn vertex_format_bytes(f: VkFormat) -> u32 {
    use VertexFormat as V;
    if let Some(n) = vertex_64bit_components(f) {
        return 8 * n;
    }
    match vertex_format(f) {
        None => 0,
        Some(v) => match v {
            V::Uint8 | V::Sint8 | V::Unorm8 | V::Snorm8 => 1,
            V::Uint8x2 | V::Sint8x2 | V::Unorm8x2 | V::Snorm8x2 | V::Uint16 | V::Sint16 | V::Unorm16 | V::Snorm16 | V::Float16 => 2,
            V::Uint8x4 | V::Sint8x4 | V::Unorm8x4 | V::Snorm8x4 | V::Unorm8x4Bgra | V::Unorm10_10_10_2 => 4,
            V::Uint16x2 | V::Sint16x2 | V::Unorm16x2 | V::Snorm16x2 | V::Float16x2 => 4,
            V::Uint16x4 | V::Sint16x4 | V::Unorm16x4 | V::Snorm16x4 | V::Float16x4 => 8,
            V::Float32 | V::Uint32 | V::Sint32 => 4,
            V::Float32x2 | V::Uint32x2 | V::Sint32x2 => 8,
            V::Float32x3 | V::Uint32x3 | V::Sint32x3 => 12,
            V::Float32x4 | V::Uint32x4 | V::Sint32x4 => 16,
        },
    }
}

/// How the components of a vertex attribute whose fetch WebGPU cannot do are decoded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VNum {
    Unorm = 0,
    Snorm = 1,
    Uscaled = 2,
    Sscaled = 3,
    Uint = 4,
    Sint = 5,
    /// 16-bit IEEE half floats.
    Sfloat = 6,
    /// The unsigned 10 and 11 bit floats of `B10G11R11_UFLOAT_PACK32`.
    Ufloat = 7,
    /// The sRGB formats: normalized values, whose color components are converted to linear when the device enables
    /// `VK_KHR_maintenance10`.
    Srgb = 8,
}

/// A vertex format WebGPU cannot fetch (scaled and sRGB components, three 8 or 16-bit components, `A2R10G10B10`, signed
/// 10-bit components...), emulated: a compute pass decodes the attribute's bytes into 32-bit components of a native
/// vertex format (see [`VertexEmu::native`]) in a buffer the draw binds instead.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VertexEmu {
    pub num: VNum,
    /// The components the attribute has (1 to 4: the leading ones of R, G, B, A).
    pub comps: u32,
    /// Bytes of the attribute in the Vulkan buffer.
    pub bytes: u32,
    /// Bit offset from the attribute's first byte and width of the fields of R, G, B and A (width 0: none).
    pub fields: [(u32, u32); 4],
}

impl VertexEmu {
    /// Bytes of the decoded attribute: 32 bits a component.
    pub fn out_bytes(&self) -> u32 {
        4 * self.comps
    }

    /// The WebGPU vertex format of the decoded attribute: floats for the normalized, scaled, sRGB and float formats,
    /// 32-bit integers for the integer ones (the shader input is of the numeric class of the Vulkan format).
    pub fn native(&self) -> VertexFormat {
        use VertexFormat as V;
        match (self.num, self.comps) {
            (VNum::Uint, 1) => V::Uint32,
            (VNum::Uint, 2) => V::Uint32x2,
            (VNum::Uint, 3) => V::Uint32x3,
            (VNum::Uint, _) => V::Uint32x4,
            (VNum::Sint, 1) => V::Sint32,
            (VNum::Sint, 2) => V::Sint32x2,
            (VNum::Sint, 3) => V::Sint32x3,
            (VNum::Sint, _) => V::Sint32x4,
            (_, 1) => V::Float32,
            (_, 2) => V::Float32x2,
            (_, 3) => V::Float32x3,
            (_, _) => V::Float32x4,
        }
    }

    /// The shader code of the field `c`: its bit offset in the low byte and its width above it.
    pub fn field_word(&self, c: usize) -> u32 {
        self.fields[c].0 | self.fields[c].1 << 8
    }
}

/// The emulation of the vertex fetch of `f` (`None`: WebGPU fetches it itself, or it is no vertex format, or needs
/// 64-bit floats). The sRGB formats fetch their raw normalized values, converted to linear (alpha excepted) when the
/// device enables `VK_KHR_maintenance10`'s feature: that conversion is only required then.
pub fn vertex_emulation(f: VkFormat) -> Option<VertexEmu> {
    if vertex_format(f).is_some() {
        return None;
    }
    // Channel fields, R first, from the byte layout (bits from the first byte).
    const RGBA8: [(u32, u32); 4] = [(0, 8), (8, 8), (16, 8), (24, 8)];
    const BGRA8: [(u32, u32); 4] = [(16, 8), (8, 8), (0, 8), (24, 8)];
    const RGBA16: [(u32, u32); 4] = [(0, 16), (16, 16), (32, 16), (48, 16)];
    const ABGR10: [(u32, u32); 4] = [(0, 10), (10, 10), (20, 10), (30, 2)];
    const ARGB10: [(u32, u32); 4] = [(20, 10), (10, 10), (0, 10), (30, 2)];
    let make = |num: VNum, comps: u32, bytes: u32, all: [(u32, u32); 4]| {
        let mut fields = [(0, 0); 4];
        fields[..comps as usize].copy_from_slice(&all[..comps as usize]);
        VertexEmu { num, comps, bytes, fields }
    };
    macro_rules! group {
        ($comps:expr, $bytes:expr, $layout:expr, [$(($vk:ident, $num:ident)),* $(,)?]) => {
            match f {
                $($vk => return Some(make(VNum::$num, $comps, $bytes, $layout)),)*
                _ => {}
            }
        };
    }
    group!(1, 1, RGBA8, [(VK_FORMAT_R8_USCALED, Uscaled), (VK_FORMAT_R8_SSCALED, Sscaled), (VK_FORMAT_R8_SRGB, Srgb)]);
    group!(2, 2, RGBA8, [(VK_FORMAT_R8G8_USCALED, Uscaled), (VK_FORMAT_R8G8_SSCALED, Sscaled), (VK_FORMAT_R8G8_SRGB, Srgb)]);
    group!(3, 3, RGBA8, [
        (VK_FORMAT_R8G8B8_UNORM, Unorm), (VK_FORMAT_R8G8B8_SNORM, Snorm), (VK_FORMAT_R8G8B8_USCALED, Uscaled),
        (VK_FORMAT_R8G8B8_SSCALED, Sscaled), (VK_FORMAT_R8G8B8_UINT, Uint), (VK_FORMAT_R8G8B8_SINT, Sint),
        (VK_FORMAT_R8G8B8_SRGB, Srgb)
    ]);
    group!(3, 3, BGRA8, [
        (VK_FORMAT_B8G8R8_UNORM, Unorm), (VK_FORMAT_B8G8R8_SNORM, Snorm), (VK_FORMAT_B8G8R8_USCALED, Uscaled),
        (VK_FORMAT_B8G8R8_SSCALED, Sscaled), (VK_FORMAT_B8G8R8_UINT, Uint), (VK_FORMAT_B8G8R8_SINT, Sint),
        (VK_FORMAT_B8G8R8_SRGB, Srgb)
    ]);
    group!(4, 4, RGBA8, [
        (VK_FORMAT_R8G8B8A8_USCALED, Uscaled), (VK_FORMAT_R8G8B8A8_SSCALED, Sscaled), (VK_FORMAT_R8G8B8A8_SRGB, Srgb),
        (VK_FORMAT_A8B8G8R8_USCALED_PACK32, Uscaled), (VK_FORMAT_A8B8G8R8_SSCALED_PACK32, Sscaled),
        (VK_FORMAT_A8B8G8R8_SRGB_PACK32, Srgb)
    ]);
    group!(4, 4, BGRA8, [
        (VK_FORMAT_B8G8R8A8_SNORM, Snorm), (VK_FORMAT_B8G8R8A8_USCALED, Uscaled), (VK_FORMAT_B8G8R8A8_SSCALED, Sscaled),
        (VK_FORMAT_B8G8R8A8_UINT, Uint), (VK_FORMAT_B8G8R8A8_SINT, Sint), (VK_FORMAT_B8G8R8A8_SRGB, Srgb)
    ]);
    group!(1, 2, RGBA16, [(VK_FORMAT_R16_USCALED, Uscaled), (VK_FORMAT_R16_SSCALED, Sscaled)]);
    group!(2, 4, RGBA16, [(VK_FORMAT_R16G16_USCALED, Uscaled), (VK_FORMAT_R16G16_SSCALED, Sscaled)]);
    group!(3, 6, RGBA16, [
        (VK_FORMAT_R16G16B16_UNORM, Unorm), (VK_FORMAT_R16G16B16_SNORM, Snorm), (VK_FORMAT_R16G16B16_USCALED, Uscaled),
        (VK_FORMAT_R16G16B16_SSCALED, Sscaled), (VK_FORMAT_R16G16B16_UINT, Uint), (VK_FORMAT_R16G16B16_SINT, Sint),
        (VK_FORMAT_R16G16B16_SFLOAT, Sfloat)
    ]);
    group!(4, 8, RGBA16, [(VK_FORMAT_R16G16B16A16_USCALED, Uscaled), (VK_FORMAT_R16G16B16A16_SSCALED, Sscaled)]);
    group!(4, 4, ABGR10, [
        (VK_FORMAT_A2B10G10R10_SNORM_PACK32, Snorm), (VK_FORMAT_A2B10G10R10_USCALED_PACK32, Uscaled),
        (VK_FORMAT_A2B10G10R10_SSCALED_PACK32, Sscaled), (VK_FORMAT_A2B10G10R10_UINT_PACK32, Uint),
        (VK_FORMAT_A2B10G10R10_SINT_PACK32, Sint)
    ]);
    group!(4, 4, ARGB10, [
        (VK_FORMAT_A2R10G10B10_UNORM_PACK32, Unorm), (VK_FORMAT_A2R10G10B10_SNORM_PACK32, Snorm),
        (VK_FORMAT_A2R10G10B10_USCALED_PACK32, Uscaled), (VK_FORMAT_A2R10G10B10_SSCALED_PACK32, Sscaled),
        (VK_FORMAT_A2R10G10B10_UINT_PACK32, Uint), (VK_FORMAT_A2R10G10B10_SINT_PACK32, Sint)
    ]);
    group!(3, 4, [(0, 11), (11, 11), (22, 10), (0, 0)], [(VK_FORMAT_B10G11R11_UFLOAT_PACK32, Ufloat)]);
    None
}

/// The format features of `info` for optimal tiling on a device with `features` (linear tiling gets the same
/// minus the render and storage bits, as textures are always WebGPU-optimal).
/// Float formats WebGPU only lets shaders read unfiltered: the 32-bit floats (without `float32-filterable`) and the
/// 16-bit normalized formats, and depth when a shader samples it as a color (the depth comes out in red). Their
/// bindings are `unfilterable-float` with a non-filtering sampler.
pub fn unfilterable_float(g: TextureFormat, features: Features) -> bool {
    use TextureFormat as T;
    match g {
        _ if g.kind() == FormatKind::Depth => true,
        T::R32Float | T::Rg32Float | T::Rgba32Float => !features.has(Feature::Float32Filterable),
        T::R16Unorm | T::R16Snorm | T::Rg16Unorm | T::Rg16Snorm | T::Rgba16Unorm | T::Rgba16Snorm => true,
        _ => false,
    }
}

pub fn optimal_features(info: &FormatInfo, features: Features) -> VkFormatFeatureFlags {
    if let Some(p) = info.planar {
        return planar_features(&p, features);
    }
    let mut f = texture_features(info, features);
    // A shading rate attachment is an unsigned integer image whose first component holds the rate (see `fsr`: the shader loads the
    // texel as `u32`s and takes the first); the formats WebGPU has (no three-component and no 64-bit ones) all work.
    if matches!(
        info.vk,
        VK_FORMAT_R8_UINT
            | VK_FORMAT_R8G8_UINT
            | VK_FORMAT_R8G8B8A8_UINT
            | VK_FORMAT_R16_UINT
            | VK_FORMAT_R16G16_UINT
            | VK_FORMAT_R16G16B16A16_UINT
            | VK_FORMAT_R32_UINT
            | VK_FORMAT_R32G32_UINT
            | VK_FORMAT_R32G32B32A32_UINT
    ) && f != 0
    {
        f |= VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    }
    // A fragment density map is read as a float (its first two components are the density along each axis).
    if matches!(info.vk, VK_FORMAT_R8G8_UNORM | VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R16G16_UNORM | VK_FORMAT_R16G16_SFLOAT) && f != 0 {
        f |= VK_FORMAT_FEATURE_FRAGMENT_DENSITY_MAP_BIT_EXT;
    }
    // 10 and 12 bit components in the high bits of 16: sampled and copied; rendering to the texture would not leave the
    // low bits zero.
    if crate::ycbcr::high_bits(info.vk).is_some() {
        // (A plane of a multi-planar image is written through such a format's storage image view.)
        // (The one with four 12-bit components is sampled only through a conversion, which no storage image is.)
        let storage = if info.vk == VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16 { 0 } else { VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT };
        let sampled = f & (VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | storage);
        // (Their sampling goes through a conversion, which has no chroma to reconstruct.)
        return if sampled & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT != 0 { sampled | ycbcr_conversion_features() } else { sampled };
    }
    // A 64-bit integer format is not sampled, filtered or rendered to; its storage image does atomic operations on the two words.
    if is_int64(info.vk) {
        let storage = f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        return f & (VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT) | storage | if storage != 0 { VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT } else { 0 };
    }
    // A format whose texture has another channel order only reads through the swizzle (sampling, blits from it, transfers); one with an
    // alpha channel alone is also rendered to and blitted to, its alpha moved to the texture's red by the fragment shader.
    if texel_swizzle(info.vk).is_some() {
        let read = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
        let render = if info.is_alpha_only() {
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT
        } else {
            0
        };
        return f & (VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | read | render);
    }
    f
}

/// What the WebGPU texture of the format can do, whatever the channel order of the Vulkan format (the usages its
/// image textures are created with).
pub fn texture_features(info: &FormatInfo, features: Features) -> VkFormatFeatureFlags {
    use TextureFormat as T;
    if !supported(info, features) {
        return 0;
    }
    let g = info.gpu;
    let mut f = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    // Sampling.
    f |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    // (A scaled format holds whole numbers in a float texture: the values are not filtered, or blended.)
    let scaled = info.is_scaled();
    let filterable = match g.kind() {
        FormatKind::Float => !unfilterable_float(g, features) && !scaled,
        FormatKind::Depth => true,
        _ => false,
    };
    if filterable {
        f |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    }
    // A sampler may take the minimum or maximum of the texels it filters (made by hand in the shader, so any format filters
    // that way): the formats that filter, and the single component ones `filterMinmaxSingleComponentFormats` promises.
    if filterable
        || matches!(
            info.vk,
            VK_FORMAT_R8_UNORM | VK_FORMAT_R8_SNORM | VK_FORMAT_R16_UNORM | VK_FORMAT_R16_SNORM | VK_FORMAT_R16_SFLOAT | VK_FORMAT_R32_SFLOAT
        )
    {
        f |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    }
    // Cubic filtering (made by hand in the shader, with Catmull-Rom weights) of the colors that filter linearly.
    if filterable && g.kind() == FormatKind::Float {
        f |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT;
    }
    // Block-compressed images are sampled, copied and blitted from; nothing renders to or stores into them.
    if info.is_compressed() {
        return f;
    }
    if matches!(g.kind(), FormatKind::Depth | FormatKind::Stencil) {
        return f | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
    // Color attachment (packed formats render as RGBA8 but lose the exact precision: still allowed).
    let renderable = match g {
        T::Rg11b10Ufloat => features.has(Feature::Rg11b10UfloatRenderable),
        T::Rgb9e5Ufloat => false,
        T::R16Unorm | T::R16Snorm | T::Rg16Unorm | T::Rg16Snorm | T::Rgba16Unorm | T::Rgba16Snorm => {
            features.has(Feature::TextureFormatsTier1)
        }
        T::R8Snorm | T::Rg8Snorm | T::Rgba8Snorm => features.has(Feature::TextureFormatsTier1),
        _ => true,
    };
    if renderable {
        f |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        let blendable = match g.kind() {
            // (A float texture does not clamp what a blend makes of the colors, as a signed normalized format does.)
            FormatKind::Float => (!matches!(g, T::R32Float | T::Rg32Float | T::Rgba32Float) || features.has(Feature::Float32Blendable)) && !scaled && !info.snorm_in_float() && !info.norm16_in_float(),
            _ => false,
        };
        if blendable {
            f |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
        }
    }
    // Storage images: the formats WebGPU allows as storage textures, and every other the shaders have a codec for: its texels are copied
    // into a storage buffer around the draw or dispatch (see `ImageView::mirror`), which is how the formats that
    // `shaderStorageImageExtendedFormats` requires work on an adapter without `texture-formats-tier1`.
    if native_storage(info, features) || mirrored_storage(info) {
        f |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        // Atomics on a storage image run on a buffer copy of its texels (see `ImageView::mirror`); the halves of a pair or
        // quadruple of half floats are `VK_NV_shader_atomic_float16_vector`'s.
        if matches!(g, T::R32Uint | T::R32Sint | T::R32Float | T::Rg16Float | T::Rgba16Float) && !info.ufloat_in_half() {
            f |= VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
        }
    }
    if f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT != 0 {
        f |= VK_FORMAT_FEATURE_BLIT_DST_BIT;
    }
    f
}

/// Whether the texture of the format `info` can be a WebGPU storage texture (its usage then has the storage binding).
pub fn native_storage(info: &FormatInfo, features: Features) -> bool {
    use TextureFormat as T;
    // (A format held in a texture of other texels is not what a storage texture of that texture would read.)
    if info.conv != Conv::Direct {
        return false;
    }
    match info.gpu {
        T::Rgba8Unorm | T::Rgba8Snorm | T::Rgba8Uint | T::Rgba8Sint | T::Rgba16Uint | T::Rgba16Sint
        | T::Rgba16Float | T::R32Uint | T::R32Sint | T::R32Float | T::Rg32Uint | T::Rg32Sint | T::Rg32Float
        | T::Rgba32Uint | T::Rgba32Sint | T::Rgba32Float => info.conv == Conv::Direct,
        T::Bgra8Unorm => features.has(Feature::Bgra8UnormStorage),
        // `texture-formats-tier1` adds the 8 and 16-bit formats, the packed ones and the 16-bit normalized ones.
        T::R8Unorm | T::R8Snorm | T::R8Uint | T::R8Sint | T::Rg8Unorm | T::Rg8Snorm | T::Rg8Uint | T::Rg8Sint
        | T::R16Uint | T::R16Sint | T::R16Float | T::Rg16Uint | T::Rg16Sint | T::Rg16Float | T::Rgb10a2Uint
        | T::Rgb10a2Unorm | T::Rg11b10Ufloat | T::R16Unorm | T::R16Snorm | T::Rg16Unorm | T::Rg16Snorm
        | T::Rgba16Unorm | T::Rgba16Snorm => features.has(Feature::TextureFormatsTier1) && info.conv == Conv::Direct,
        _ => false,
    }
}

/// Whether a storage image of the format `info` works through a buffer copy of its texels when its texture is no storage texture.
fn mirrored_storage(info: &FormatInfo) -> bool {
    use TextureFormat as T;
    match info.gpu {
        T::Bgra8Unorm | T::R8Unorm | T::R8Snorm | T::R8Uint | T::R8Sint | T::Rg8Unorm | T::Rg8Snorm | T::Rg8Uint | T::Rg8Sint
        | T::R16Uint | T::R16Sint | T::R16Float | T::Rg16Uint | T::Rg16Sint | T::Rg16Float | T::Rgb10a2Uint
        | T::Rgb10a2Unorm | T::Rg11b10Ufloat | T::R16Unorm | T::R16Snorm | T::Rg16Unorm | T::Rg16Snorm
        | T::Rgba16Unorm | T::Rgba16Snorm => info.conv == Conv::Direct,
        // (The 16-bit normalized formats held in float textures, and `A2B10G10R10_UINT` in a 16-bit integer one, which a clear of a 10-bit
        // channel reaches: their mirror holds the format's own texels, see `ImageView::mirror_in`. A texel of six bytes has no row pitch of
        // a multiple of 256 bytes.)
        // (And `B10G11R11_UFLOAT_PACK32` held in half floats: its mirror holds the packed texels.)
        _ => (info.norm16_in_float() && info.texel_bytes != 6) || info.vk == VK_FORMAT_A2B10G10R10_UINT_PACK32 || info.ufloat_in_half(),
    }
}

/// The name of the codec of `STORAGE_CODECS` a buffer copy of the texels of the format `info` is read and written with.
pub fn storage_codec_name(info: &FormatInfo) -> &'static str {
    if info.vk == VK_FORMAT_A2B10G10R10_UINT_PACK32 {
        return "rgb10a2uint";
    }
    if info.ufloat_in_half() {
        return "rg11b10ufloat";
    }
    if info.norm16_in_float() {
        return match info.vk {
            VK_FORMAT_R16_UNORM => "r16unorm",
            VK_FORMAT_R16_SNORM => "r16snorm",
            VK_FORMAT_R16G16_UNORM => "rg16unorm",
            VK_FORMAT_R16G16_SNORM => "rg16snorm",
            VK_FORMAT_R16G16B16A16_UNORM => "rgba16unorm",
            VK_FORMAT_R16G16B16A16_SNORM => "rgba16snorm",
            _ => info.gpu.as_str(),
        };
    }
    info.gpu.as_str()
}

/// The features of a multi-planar or packed 4:2:2 format: the images are copied and sampled through a sampler Y'CbCr
/// conversion, with any chroma location, filter and reconstruction (the sampling code does all of them); a multi-planar
/// image may have a memory for each plane. Nothing renders to them or stores into them (but see the extended usage).
pub fn planar_features(p: &crate::ycbcr::Planar, features: Features) -> VkFormatFeatureFlags {
    // (Every plane's texture must exist.)
    // (A plane is a texture of its own, in the format itself: not one the 16-bit normalized formats are emulated in.)
    let planes_exist = (0..p.plane_count()).all(|i| format_info_with(p.plane_format(i), false).is_some_and(|f| supported(&f, features)));
    if !planes_exist {
        return 0;
    }
    let mut f = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if p.plane_count() > 1 {
        f |= VK_FORMAT_FEATURE_DISJOINT_BIT;
    }
    // (A linear multi-planar image is sampled as an optimal one is: its planes are linear images that are brought up to date from
    // memory before a command reads them.)
    // (The planes are written through storage image views of their formats, an image of extended usage that names the planes'
    // formats; the format itself is not a storage format, as for every format that needs a conversion to be sampled.)
    f | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | ycbcr_conversion_features()
}

/// What a sampler Y'CbCr conversion over the format may do. Reconstruction is implicit unless the conversion forces it to be
/// explicit.
fn ycbcr_conversion_features() -> VkFormatFeatureFlags {
    VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT
        | VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_FORCEABLE_BIT
}

/// The format features for linear tiling: the transfers and blits of the color formats (linear images are 2D images
/// the application reads and writes through mapped memory and moves to and from optimal images).
pub fn linear_features(info: &FormatInfo, features: Features) -> VkFormatFeatureFlags {
    if let Some(p) = info.planar {
        return planar_features(&p, features);
    }
    if !supported(info, features) || info.is_compressed() || info.is_depth_stencil() {
        return 0;
    }
    // A linear image keeps its texels in the memory the application maps; the texture the shaders and passes use is brought up to
    // date from it before a command reads it and written back to it after one writes it (see `Exec::linear_in`), so it takes
    // part in everything an optimal image does with a color format.
    let optimal = optimal_features(info, features);
    optimal
        & (VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | VK_FORMAT_FEATURE_TRANSFER_DST_BIT
            | VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | VK_FORMAT_FEATURE_BLIT_DST_BIT
            | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT
            | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT
            | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
            | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT)
}

/// The layout of a packed integer format whose texel buffer views are unpacked into their mirror: a texel of one 32-bit word,
/// whose fields the texture (16 bits a channel) holds apart, so the buffer's bytes cannot be copied into it as they are.
pub fn texel_unpack(info: &FormatInfo) -> Option<PackedLayout> {
    match info.conv {
        Conv::Packed(p) if p.bytes == 4 && matches!(p.num, Num::Uint | Num::Sint) && matches!(info.gpu, TextureFormat::Rgba16Uint | TextureFormat::Rgba16Sint) => Some(p),
        _ => None,
    }
}

/// The format features for use as vertex buffer data and texel buffers.
pub fn buffer_features(f: VkFormat, features: Features) -> VkFormatFeatureFlags {
    let mut out = 0;
    if vertex_format(f).is_some() || vertex_emulation(f).is_some() || vertex_64bit_components(f).is_some() {
        out |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    }
    if let Some(info) = texel_buffer_info(f) {
        // (A format only a Y'CbCr conversion samples, multi-planar or packed or with four 12-bit components, has no buffer features.)
        let conversion_only = info.planar.is_some() || info.vk == VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16;
        let unpacked = texel_unpack(&info).is_some();
        if (info.conv == Conv::Direct || unpacked) && !conversion_only && !info.is_compressed() && !info.is_depth_stencil() && supported(&info, features) {
            // (A 64-bit integer is no sampled texel: only its storage texel buffer exists.)
            if !is_int64(f) {
                out |= VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
            }
            // (A shader cannot write the unpacked texels back into the buffer: only a uniform texel buffer.)
            let storage = !unpacked && optimal_features(&info, features) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT != 0;
            if storage {
                out |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
                // (Atomics bind the buffer itself, as words.)
                if is_int64(f) || matches!(info.gpu, gpu::TextureFormat::R32Uint | gpu::TextureFormat::R32Sint | gpu::TextureFormat::R32Float) {
                    out |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_clear_depth_is_the_nearest_value_of_the_unorm_format() {
        assert_eq!(quantize_depth(VK_FORMAT_D16_UNORM_S8_UINT, 0.1), 6554.0 * unorm_step(65535.0));
        assert_eq!(quantize_depth(VK_FORMAT_D24_UNORM_S8_UINT, 0.1), 1677722.0 * unorm_step(16777215.0));
        assert_eq!(unorm_step_wgsl(16777215.0).parse::<f32>().unwrap(), unorm_step(16777215.0));
        assert_eq!(unorm_step_wgsl(65535.0).parse::<f32>().unwrap(), unorm_step(65535.0));
        assert_eq!(quantize_depth(VK_FORMAT_D16_UNORM, 0.5), 0.5);
        assert_eq!(quantize_depth(VK_FORMAT_D16_UNORM, 1.0), 1.0);
        assert_eq!(quantize_depth(VK_FORMAT_D32_SFLOAT, 0.1), 0.1);
    }

    use super::*;

    #[test]
    fn the_destination_of_a_format_has_a_class_a_sample_type_and_channel_bits() {
        use vk_shader::{DstClass, SampleKind};
        let dst = |f| format_info(f).unwrap().dst_class();
        assert_eq!(dst(VK_FORMAT_R8G8B8A8_UNORM), Some((DstClass::Unorm, SampleKind::Float, [8, 8, 8, 8])));
        assert_eq!(dst(VK_FORMAT_R8G8B8A8_SNORM).map(|d| d.0), Some(DstClass::Snorm));
        assert_eq!(dst(VK_FORMAT_R16G16_UINT), Some((DstClass::Int, SampleKind::Uint, [16, 16, 0, 0])));
        assert_eq!(dst(VK_FORMAT_R32G32B32A32_SINT), Some((DstClass::Int, SampleKind::Sint, [32, 32, 32, 32])));
        assert_eq!(dst(VK_FORMAT_R16G16B16A16_SFLOAT).map(|d| d.0), Some(DstClass::Float));
        // (sRGB is blended in linear space and no logical operation applies to it.)
        assert_eq!(dst(VK_FORMAT_R8G8B8A8_SRGB).map(|d| d.0), Some(DstClass::Float));
        // The channels of a packed format are those of its layout, and a format of three channels has no alpha.
        assert_eq!(dst(VK_FORMAT_A2B10G10R10_UNORM_PACK32), Some((DstClass::Unorm, SampleKind::Float, [10, 10, 10, 2])));
        assert_eq!(dst(VK_FORMAT_R8G8B8_UINT).map(|d| d.2), Some([8, 8, 8, 0]));
        // Scaled and depth formats are left out.
        assert_eq!(dst(VK_FORMAT_R8G8B8A8_USCALED), None);
        assert_eq!(dst(VK_FORMAT_D32_SFLOAT), None);
    }

    #[test]
    fn unsigned_float_texels() {
        let t = |g, v| ufloat_texel(g, v).unwrap();
        // 1.0 of the shared exponent format: 256 * 2^-8 at exponent 16.
        assert_eq!(t(TextureFormat::Rgb9e5Ufloat, [1.0, 1.0, 1.0, 1.0]), 256 | 256 << 9 | 256 << 18 | 16 << 27);
        assert_eq!(t(TextureFormat::Rgb9e5Ufloat, [0.0, 0.0, 0.0, 1.0]), 0);
        // The largest value, and a value past it.
        assert_eq!(t(TextureFormat::Rgb9e5Ufloat, [1e9, 0.0, -3.0, 0.0]), 511 | 31 << 27);
        // A smaller channel keeps the exponent of the largest: 0.25 beside 1.0 is 64 of 256.
        assert_eq!(t(TextureFormat::Rgb9e5Ufloat, [1.0, 0.25, 0.0, 0.0]) >> 9 & 511, 64);
        // 1.0 of the 11 and 10 bit floats: exponent 15, no mantissa.
        assert_eq!(t(TextureFormat::Rg11b10Ufloat, [1.0, 1.0, 1.0, 0.0]), 15 << 6 | (15 << 6) << 11 | (15 << 5) << 22);
        // 1.5 has the top mantissa bit, the smallest normal value is exponent 1, the denormals have exponent 0.
        assert_eq!(t(TextureFormat::Rg11b10Ufloat, [1.5, 0.0, 0.0, 0.0]), 15 << 6 | 32);
        assert_eq!(t(TextureFormat::Rg11b10Ufloat, [2f64.powi(-14), 0.0, 0.0, 0.0]), 1 << 6);
        assert_eq!(t(TextureFormat::Rg11b10Ufloat, [2f64.powi(-15), 0.0, 0.0, 0.0]), 32);
        // Negative values are zero, the large ones the largest finite value, infinity stays.
        assert_eq!(t(TextureFormat::Rg11b10Ufloat, [-1.0, 1e9, f64::INFINITY, 0.0]), (30 << 6 | 63) << 11 | (31 << 5) << 22);
        assert_eq!(ufloat_texel(TextureFormat::Rgba8Unorm, [0.0; 4]), None);
    }

    #[test]
    fn ufloat_in_halves() {
        // Every finite field of 11 and 10 bits is a value its code brings back, and the field shifted up to a half float's mantissa (a
        // half float is the unsigned float of 10 mantissa bits, with a sign bit above) is the half float of that value.
        for mbits in [6, 5] {
            for code in 0..(31u32 << mbits) {
                let v = ufloat_value(code, mbits);
                assert_eq!(ufloat_code(v, mbits), code, "{mbits} {code}");
                assert_eq!(ufloat_value(code << (10 - mbits), 10), v, "{mbits} {code}");
            }
        }
        // The held format: half floats, the packed fields of the Vulkan format, no alpha; the clear is rounded to the format.
        let held = ufloat_in_halves_info();
        assert!(held.ufloat_in_half() && held.gpu == TextureFormat::Rgba16Float && held.texel_bytes == 4);
        let Conv::Packed(p) = held.conv else { panic!("direct") };
        assert!(!p.has_alpha());
        assert_eq!(clear_value(&held, [0.3, -1.0, 1e9, 1.0]), [ufloat_value(ufloat_code(0.3, 6), 6), 0.0, 64512.0, 1.0]);
    }

    #[test]
    fn table_basics() {
        let i = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        assert_eq!((i.gpu, i.texel_bytes, i.conv), (TextureFormat::Rgba8Unorm, 4, Conv::Direct));
        assert_eq!(i.aspects(), VK_IMAGE_ASPECT_COLOR_BIT);
        let d = format_info(VK_FORMAT_D32_SFLOAT_S8_UINT).unwrap();
        assert_eq!(d.aspects(), VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        assert_eq!(d.feature, Some(Feature::Depth32FloatStencil8));
        assert!(format_info(VK_FORMAT_UNDEFINED).is_none());
        assert!(format_info(VK_FORMAT_R8G8B8_USCALED).is_some_and(|f| f.is_scaled()));
        assert!(format_info(VK_FORMAT_R8G8B8A8_SRGB).unwrap().is_srgb());
        assert!(!i.is_srgb());
    }

    #[test]
    fn emulated_vertex_formats_decode_to_native_ones() {
        let e = vertex_emulation(VK_FORMAT_R8G8B8_USCALED).unwrap();
        assert_eq!((e.num, e.comps, e.bytes, e.out_bytes()), (VNum::Uscaled, 3, 3, 12));
        assert_eq!(e.native(), VertexFormat::Float32x3);
        assert_eq!(vertex_emulation(VK_FORMAT_R16G16B16_SINT).unwrap().native(), VertexFormat::Sint32x3);
        assert_eq!(vertex_emulation(VK_FORMAT_A2R10G10B10_UINT_PACK32).unwrap().native(), VertexFormat::Uint32x4);
        assert_eq!(vertex_emulation(VK_FORMAT_B10G11R11_UFLOAT_PACK32).unwrap().native(), VertexFormat::Float32x3);
        // WebGPU fetches these itself.
        for f in [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R32G32B32_SFLOAT] {
            assert!(vertex_emulation(f).is_none() && vertex_format(f).is_some(), "{f}");
        }
        // No decoded vertex formats: 64-bit values (the vertex shader fetches them), depth, compressed.
        for f in [VK_FORMAT_R64_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_UNDEFINED] {
            assert!(vertex_emulation(f).is_none(), "{f}");
        }
        assert_eq!(vertex_64bit_components(VK_FORMAT_R64G64B64_SINT), Some(3));
        assert_eq!(pull_format(VK_FORMAT_R64G64_SFLOAT, false).map(|a| (a.gl_type, a.size)), Some((vk_shader::gl::GL_DOUBLE, 2)));
        assert_eq!(vertex_format_bytes(VK_FORMAT_R64G64B64A64_UINT), 32);
        assert!(pull_format(VK_FORMAT_D32_SFLOAT, false).is_none());
        // The A2R10G10B10 fields run from the blue bits up.
        let argb = vertex_emulation(VK_FORMAT_A2R10G10B10_SNORM_PACK32).unwrap();
        assert_eq!(argb.fields, [(20, 10), (10, 10), (0, 10), (30, 2)]);
        let bgra = vertex_emulation(VK_FORMAT_B8G8R8A8_SINT).unwrap();
        assert_eq!(bgra.fields, [(16, 8), (8, 8), (0, 8), (24, 8)]);
        assert_eq!(bgra.field_word(0), 16 | 8 << 8);
    }

    #[test]
    fn every_emulated_vertex_format_has_consistent_fields() {
        let mut n = 0;
        for f in 0..=2_000 as VkFormat {
            let Some(e) = vertex_emulation(f) else { continue };
            n += 1;
            assert!(vertex_format(f).is_none());
            assert!((1..=4).contains(&e.comps), "{f}");
            for (c, &(shift, bits)) in e.fields.iter().enumerate() {
                if (c as u32) < e.comps {
                    assert!(bits > 0 && shift + bits <= e.bytes * 8 && bits <= 32, "{f} component {c}");
                    // A field is read from at most four bytes.
                    assert!((shift & 7) + bits <= 32, "{f} component {c}");
                } else {
                    assert_eq!((shift, bits), (0, 0), "{f}");
                }
            }
            assert_eq!(buffer_features(f, Features::default()) & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT, VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT, "{f}");
        }
        assert_eq!(n, 57);
    }

    #[test]
    fn every_vertex_format_can_be_pulled() {
        use vk_shader::gl::*;
        let mut n = 0;
        for f in 0..=2_000 as VkFormat {
            if buffer_features(f, Features::default()) & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT == 0 {
                continue;
            }
            n += 1;
            // (A vertex format that is not pulled drops the draws whose vertex stage fetches its attributes itself.)
            assert!(pull_format(f, false).is_some() && pull_format(f, true).is_some(), "{f}");
        }
        assert!(n > 100, "{n}");
        // The blue-first formats of three components are swapped on the way in.
        let bgr = pull_format(VK_FORMAT_B8G8R8_USCALED, false).unwrap();
        assert_eq!((bgr.gl_type, bgr.size, bgr.normalized, bgr.integer), (GL_UNSIGNED_BYTE, GL_BGR, false, false));
        let sint = pull_format(VK_FORMAT_B8G8R8_SINT, false).unwrap();
        assert_eq!((sint.gl_type, sint.size, sint.normalized, sint.integer), (GL_BYTE, GL_BGR, false, true));
        // The sRGB ones are raw normalized bytes, or linearized ones for a device that must read them so.
        for (f, size) in [(VK_FORMAT_R8_SRGB, 1), (VK_FORMAT_R8G8_SRGB, 2), (VK_FORMAT_R8G8B8_SRGB, 3), (VK_FORMAT_B8G8R8_SRGB, GL_BGR), (VK_FORMAT_R8G8B8A8_SRGB, 4), (VK_FORMAT_B8G8R8A8_SRGB, GL_BGRA), (VK_FORMAT_A8B8G8R8_SRGB_PACK32, 4)] {
            let raw = pull_format(f, false).unwrap();
            assert_eq!((raw.gl_type, raw.size, raw.normalized, raw.integer), (GL_UNSIGNED_BYTE, size, true, false), "{f}");
            let linear = pull_format(f, true).unwrap();
            assert_eq!((linear.gl_type, linear.size, linear.normalized, linear.integer), (PULL_SRGB8, size, true, false), "{f}");
        }
        // The formats that are not sRGB are the same for both.
        assert_eq!(pull_format(VK_FORMAT_R8G8B8A8_UNORM, true), pull_format(VK_FORMAT_R8G8B8A8_UNORM, false));
    }

    #[test]
    fn compressed_rows() {
        let b = format_info(VK_FORMAT_BC1_RGB_UNORM_BLOCK).unwrap();
        assert!(b.is_compressed());
        assert_eq!(b.block_dim(), (4, 4));
        assert_eq!(b.row_bytes(9), 24);
        let a = format_info(VK_FORMAT_ASTC_10x6_UNORM_BLOCK).unwrap();
        assert_eq!((a.block_dim(), a.row_bytes(11)), ((10, 6), 32));
        // Block-compressed formats need no WebGPU feature: their texels are decoded on the CPU.
        assert_eq!(a.feature, None);
        assert_eq!(b.feature, None);
        // The 3D footprints have a block depth.
        let a3 = format_info(VK_FORMAT_ASTC_4x3x3_UNORM_BLOCK_EXT).unwrap();
        assert_eq!((a3.block_dim3(), a3.texel_bytes), ((4, 3, 3), 16));
        assert_eq!(format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap().block_dim3(), (1, 1, 1));
    }

    #[test]
    fn compressed_formats_decode_to_these_textures() {
        for (f, gpu, bytes) in [
            (VK_FORMAT_BC1_RGB_UNORM_BLOCK, TextureFormat::Rgba8Unorm, 8),
            (VK_FORMAT_BC1_RGBA_SRGB_BLOCK, TextureFormat::Rgba8UnormSrgb, 8),
            (VK_FORMAT_BC2_UNORM_BLOCK, TextureFormat::Rgba8Unorm, 16),
            (VK_FORMAT_BC3_SRGB_BLOCK, TextureFormat::Rgba8UnormSrgb, 16),
            (VK_FORMAT_BC4_UNORM_BLOCK, TextureFormat::R16Float, 8),
            (VK_FORMAT_BC4_SNORM_BLOCK, TextureFormat::R16Float, 8),
            (VK_FORMAT_BC5_SNORM_BLOCK, TextureFormat::Rg16Float, 16),
            (VK_FORMAT_BC6H_SFLOAT_BLOCK, TextureFormat::Rgba16Float, 16),
            (VK_FORMAT_BC7_SRGB_BLOCK, TextureFormat::Rgba8UnormSrgb, 16),
            (VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, TextureFormat::Rgba8Unorm, 8),
            (VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK, TextureFormat::Rgba8UnormSrgb, 16),
            (VK_FORMAT_EAC_R11_SNORM_BLOCK, TextureFormat::R16Float, 8),
            (VK_FORMAT_EAC_R11G11_UNORM_BLOCK, TextureFormat::Rg16Float, 16),
            (VK_FORMAT_ASTC_8x8_UNORM_BLOCK, TextureFormat::Rgba16Float, 16),
            (VK_FORMAT_ASTC_8x8_SRGB_BLOCK, TextureFormat::Rgba8UnormSrgb, 16),
            (VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK, TextureFormat::Rgba16Float, 16),
            (VK_FORMAT_ASTC_3x3x3_SRGB_BLOCK_EXT, TextureFormat::Rgba8UnormSrgb, 16),
            (VK_FORMAT_ASTC_3x3x3_UNORM_BLOCK_EXT, TextureFormat::Rgba16Float, 16),
        ] {
            let i = format_info(f).unwrap_or_else(|| panic!("{f}"));
            assert_eq!((i.gpu, i.texel_bytes, i.conv, i.is_compressed()), (gpu, bytes, Conv::Direct, true), "{f}");
            let feats = optimal_features(&i, Features::empty());
            // Sampled and filtered, copied from and to, blitted from; never rendered to or stored into.
            for bit in [
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                VK_FORMAT_FEATURE_TRANSFER_SRC_BIT,
                VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
                VK_FORMAT_FEATURE_BLIT_SRC_BIT,
            ] {
                assert_ne!(feats & bit, 0, "{f} {bit:#x}");
            }
            for bit in [VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, VK_FORMAT_FEATURE_BLIT_DST_BIT] {
                assert_eq!(feats & bit, 0, "{f} {bit:#x}");
            }
            assert_eq!(linear_features(&i, Features::empty()), 0, "{f}");
            assert_eq!(buffer_features(f, Features::empty()), 0, "{f}");
        }
    }

    #[test]
    fn rgb565_round_trips() {
        let l = match format_info(VK_FORMAT_R5G6B5_UNORM_PACK16).unwrap().conv {
            Conv::Packed(l) => l,
            _ => panic!("packed"),
        };
        // pure red, pure green, pure blue, white
        let texels: [u16; 4] = [0xF800, 0x07E0, 0x001F, 0xFFFF];
        let bytes: Vec<u8> = texels.iter().flat_map(|t| t.to_le_bytes()).collect();
        let rgba = unpack(l, &bytes);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4..8], &[0, 255, 0, 255]);
        assert_eq!(&rgba[8..12], &[0, 0, 255, 255]);
        assert_eq!(&rgba[12..16], &[255, 255, 255, 255]);
        assert_eq!(pack(l, &rgba), bytes);
    }

    #[test]
    fn rgba4_and_1555_channels() {
        let l = match format_info(VK_FORMAT_R4G4B4A4_UNORM_PACK16).unwrap().conv {
            Conv::Packed(l) => l,
            _ => panic!("packed"),
        };
        let v = 0x1234u16.to_le_bytes();
        assert_eq!(unpack(l, &v), vec![17, 2 * 17, 3 * 17, 4 * 17]);
        let l = match format_info(VK_FORMAT_A1R5G5B5_UNORM_PACK16).unwrap().conv {
            Conv::Packed(l) => l,
            _ => panic!("packed"),
        };
        let v = 0x8000u16.to_le_bytes();
        assert_eq!(unpack(l, &v), vec![0, 0, 0, 255]);
        assert_eq!(pack(l, &[0, 0, 0, 255]), v.to_vec());
        assert_eq!(pack(l, &[0, 0, 0, 0]), 0u16.to_le_bytes().to_vec());
    }

    #[test]
    fn vertex_formats() {
        assert_eq!(vertex_format(VK_FORMAT_R32G32B32_SFLOAT), Some(VertexFormat::Float32x3));
        assert_eq!(vertex_format(VK_FORMAT_B8G8R8A8_UNORM), Some(VertexFormat::Unorm8x4Bgra));
        assert_eq!(vertex_format(VK_FORMAT_R8G8B8_UNORM), None);
        assert_eq!(vertex_format_bytes(VK_FORMAT_R32G32B32_SFLOAT), 12);
        assert_eq!(vertex_format_bytes(VK_FORMAT_R8G8B8A8_UNORM), 4);
        assert_eq!(vertex_format_bytes(VK_FORMAT_R16G16_SFLOAT), 4);
        assert_eq!(vertex_format_bytes(VK_FORMAT_A2B10G10R10_UNORM_PACK32), 4);
        assert_eq!(vertex_format_bytes(VK_FORMAT_R8_UINT), 1);
    }

    #[test]
    fn the_64_bit_integer_formats_are_two_channels_that_only_storage_images_and_transfers_use() {
        let none = Features::empty();
        for (f, gpu) in [(VK_FORMAT_R64_UINT, TextureFormat::Rg32Uint), (VK_FORMAT_R64_SINT, TextureFormat::Rg32Sint)] {
            let info = format_info(f).unwrap();
            assert_eq!((info.gpu, info.texel_bytes, info.conv), (gpu, 8, Conv::Direct), "{f}");
            // Atomic operations on the storage image (shaderImageInt64Atomics) and the copies; nothing samples or renders to it.
            assert_eq!(
                optimal_features(&info, none),
                VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT,
                "{f}"
            );
            // The texel buffer is a storage one with atomics, not a sampled one.
            assert_eq!(buffer_features(f, none) & !VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT, VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT | VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT, "{f}");
        }
        // The format is of the class of the other 64-bit texels: views as them are views of the same bytes.
        assert!(same_class(&format_info(VK_FORMAT_R64_UINT).unwrap(), &format_info(VK_FORMAT_R32G32_UINT).unwrap()));
    }

    #[test]
    fn features_follow_the_device() {
        let none = Features::empty();
        // The compressed formats do not depend on the device (they are decoded on the CPU).
        let bc = format_info(VK_FORMAT_BC7_UNORM_BLOCK).unwrap();
        assert_ne!(optimal_features(&bc, none) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, 0);
        let rgba = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        let f = optimal_features(&rgba, none);
        for bit in [
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT,
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
            VK_FORMAT_FEATURE_BLIT_SRC_BIT,
        ] {
            assert_ne!(f & bit, 0, "{bit:#x}");
        }
        let r32 = format_info(VK_FORMAT_R32_SFLOAT).unwrap();
        assert_eq!(optimal_features(&r32, none) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, 0);
        assert_eq!(optimal_features(&r32, none) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT, 0);
        let d = format_info(VK_FORMAT_D32_SFLOAT).unwrap();
        assert_ne!(optimal_features(&d, none) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT, 0);
        assert_eq!(optimal_features(&d, none) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, 0);
        assert_ne!(buffer_features(VK_FORMAT_R32_SFLOAT, none) & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT, 0);
        assert_ne!(buffer_features(VK_FORMAT_R32_UINT, none) & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT, 0);
    }

    #[test]
    fn linear_color_images_take_part_in_what_optimal_ones_do() {
        let features: Features = [Feature::TextureFormatsTier1].into_iter().collect();
        let linear = |f| linear_features(&format_info(f).unwrap(), features);
        for bit in [
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT,
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT,
        ] {
            assert_ne!(linear(VK_FORMAT_R8G8B8A8_UNORM) & bit, 0, "{bit:#x}");
        }
        // Only what the format has when optimal: no storage for sRGB, nothing for depth or compressed formats.
        assert_eq!(linear(VK_FORMAT_R8G8B8A8_SRGB) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, 0);
        assert_eq!(linear(VK_FORMAT_D32_SFLOAT), 0);
        assert_eq!(linear(VK_FORMAT_BC7_UNORM_BLOCK), 0);
        // Whatever it adds is a subset of the optimal features.
        let rgba = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        assert_eq!(linear(VK_FORMAT_R8G8B8A8_UNORM) & !optimal_features(&rgba, features), 0);
    }

    #[test]
    fn emulated_formats_are_held_in_four_channel_textures() {
        let layout = |f| match format_info(f).unwrap().conv {
            Conv::Packed(l) => l,
            Conv::Direct => panic!("{f} is direct"),
        };
        let features: Features = [Feature::TextureFormatsTier1].into_iter().collect();
        for (f, gpu, bytes, num) in [
            (VK_FORMAT_R8_SRGB, TextureFormat::Rgba8UnormSrgb, 1, Num::Srgb),
            (VK_FORMAT_R8G8B8_UNORM, TextureFormat::Rgba8Unorm, 3, Num::Unorm),
            (VK_FORMAT_B8G8R8_SNORM, TextureFormat::Rgba16Float, 3, Num::Snorm),
            (VK_FORMAT_R16G16B16_SFLOAT, TextureFormat::Rgba16Float, 6, Num::Float),
            (VK_FORMAT_R32G32B32_UINT, TextureFormat::Rgba32Uint, 12, Num::Uint),
            (VK_FORMAT_A2R10G10B10_SINT_PACK32, TextureFormat::Rgba16Sint, 4, Num::Sint),
        ] {
            let i = format_info(f).unwrap();
            assert_eq!((i.gpu, i.texel_bytes, layout(f).num, layout(f).bytes), (gpu, bytes, num, bytes), "{f}");
            // Every field lies within one 32-bit word.
            for (shift, bits) in layout(f).channels().into_iter().filter(|c| c.1 != 0) {
                assert_eq!(shift / 32, (shift + bits - 1) / 32, "{f}");
            }
            let feats = optimal_features(&i, features);
            assert_ne!(feats & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, 0, "{f}");
            assert_ne!(feats & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, 0, "{f}");
            assert_eq!(feats & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, 0, "{f}: no SPIR-V storage format");
            // (A packed integer format of one word is unpacked into the mirror of a uniform texel buffer.)
            let texel = buffer_features(f, features) & (VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT | VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
            let unpacked = texel_unpack(&i).is_some();
            assert_eq!(texel, if unpacked { VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT } else { 0 }, "{f}");
        }
        assert!(texel_unpack(&format_info(VK_FORMAT_A2B10G10R10_UINT_PACK32).unwrap()).is_some());
        assert!(texel_unpack(&format_info(VK_FORMAT_A2B10G10R10_UNORM_PACK32).unwrap()).is_none());
        // Signed normalized formats are held in float textures (the minimum of a field survives a copy there), which need no
        // tier 1; they clamp what they read.
        assert!(supported(&format_info(VK_FORMAT_R8G8B8_SNORM).unwrap(), Features::empty()));
        assert!(format_info(VK_FORMAT_R16G16B16_SNORM).unwrap().snorm_in_float());
        assert!(!format_info(VK_FORMAT_R8G8B8_UNORM).unwrap().snorm_in_float());
        assert!(supported(&format_info(VK_FORMAT_R8G8B8_UNORM).unwrap(), Features::empty()));
        // BGR keeps the logical channel order in the texture: the byte layout carries the swap.
        assert_eq!((layout(VK_FORMAT_B8G8R8_UNORM).r, layout(VK_FORMAT_B8G8R8_UNORM).b), ((16, 8), (0, 8)));
        // Integer textures cannot blend.
        let uint = format_info(VK_FORMAT_R8G8B8_UINT).unwrap();
        assert_eq!(optimal_features(&uint, features) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT, 0);
    }

    #[test]
    fn scaled_formats_hold_whole_numbers_as_floats_that_are_not_filtered_or_blended() {
        let features: Features = [Feature::TextureFormatsTier1].into_iter().collect();
        for (f, gpu, bytes, bits) in [
            (VK_FORMAT_R8_USCALED, TextureFormat::Rgba16Float, 1, 8),
            (VK_FORMAT_B8G8R8A8_SSCALED, TextureFormat::Rgba16Float, 4, 8),
            (VK_FORMAT_A2B10G10R10_SSCALED_PACK32, TextureFormat::Rgba16Float, 4, 10),
            (VK_FORMAT_R16G16B16_USCALED, TextureFormat::Rgba32Float, 6, 16),
            (VK_FORMAT_R16G16B16A16_SSCALED, TextureFormat::Rgba32Float, 8, 16),
        ] {
            let i = format_info(f).unwrap();
            assert_eq!((i.gpu, i.texel_bytes), (gpu, bytes), "{f}");
            let Conv::Packed(p) = i.conv else { panic!("{f} is direct") };
            assert!(matches!(p.num, Num::Uscaled | Num::Sscaled) && p.channels()[0].1 == bits, "{f}");
            let feats = optimal_features(&i, features);
            assert_ne!(feats & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, 0, "{f}");
            assert_ne!(feats & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, 0, "{f}");
            assert_eq!(feats & (VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT), 0, "{f}");
        }
        // The values are rounded and kept within the range of the bits.
        let u = format_info(VK_FORMAT_R8G8_USCALED).unwrap();
        assert_eq!(clear_value(&u, [1.4, 300.0, 0.0, 1.0]), [1.0, 255.0, 0.0, 1.0]);
        let s = format_info(VK_FORMAT_A2B10G10R10_SSCALED_PACK32).unwrap();
        assert_eq!(clear_value(&s, [-1000.0, 511.6, 0.4, -3.0]), [-512.0, 511.0, 0.0, -2.0]);
    }

    #[test]
    fn the_16_bit_normalized_formats_are_held_in_float_textures_without_tier_1() {
        let none = Features::empty();
        let tier1: Features = [Feature::TextureFormatsTier1].into_iter().collect();
        let filterable: Features = [Feature::Float32Filterable].into_iter().collect();
        let blendable: Features = [Feature::Float32Filterable, Feature::Float32Blendable].into_iter().collect();
        for (f, gpu, bytes, num, channels) in [
            (VK_FORMAT_R16_UNORM, TextureFormat::R16Unorm, 2, Num::Unorm, [16, 0, 0, 0]),
            (VK_FORMAT_R16_SNORM, TextureFormat::R16Snorm, 2, Num::Snorm, [16, 0, 0, 0]),
            (VK_FORMAT_R16G16_UNORM, TextureFormat::Rg16Unorm, 4, Num::Unorm, [16, 16, 0, 0]),
            (VK_FORMAT_R16G16_SNORM, TextureFormat::Rg16Snorm, 4, Num::Snorm, [16, 16, 0, 0]),
            (VK_FORMAT_R16G16B16_UNORM, TextureFormat::Rgba16Unorm, 6, Num::Unorm, [16, 16, 16, 0]),
            (VK_FORMAT_R16G16B16A16_UNORM, TextureFormat::Rgba16Unorm, 8, Num::Unorm, [16, 16, 16, 16]),
            (VK_FORMAT_R16G16B16A16_SNORM, TextureFormat::Rgba16Snorm, 8, Num::Snorm, [16, 16, 16, 16]),
        ] {
            // Where the adapter has the textures they are the format's (the three component one is always converted).
            let direct = format_info_with(f, false).unwrap();
            assert_eq!((direct.gpu, direct.texel_bytes), (gpu, bytes), "{f}");
            assert!(!supported(&direct, none) && supported(&direct, tier1), "{f}");
            // Where it has not, the texels are floats of a four channel 32-bit texture, which exists everywhere: sampled, copied
            // to and from, rendered to (without blending); filtered where the adapter filters 32-bit floats.
            let held = format_info_with(f, true).unwrap();
            assert_eq!((held.gpu, held.texel_bytes), (TextureFormat::Rgba32Float, bytes), "{f}");
            assert!(supported(&held, none), "{f}");
            let Conv::Packed(l) = held.conv else { panic!("{f} is direct") };
            assert_eq!((l.num, l.bytes), (num, bytes), "{f}");
            assert_eq!(l.channels().map(|c| c.1), channels, "{f}");
            // (Every field lies within one 32-bit word, and where it starts is the layout of the format's bytes.)
            for (shift, bits) in l.channels().into_iter().filter(|c| c.1 != 0) {
                assert_eq!(shift / 32, (shift + bits - 1) / 32, "{f}");
            }
            let feats = |features| optimal_features(&held, features);
            for bit in [
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
                VK_FORMAT_FEATURE_TRANSFER_SRC_BIT,
                VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
                VK_FORMAT_FEATURE_BLIT_SRC_BIT,
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
            ] {
                assert_ne!(feats(none) & bit, 0, "{f} {bit:#x}");
            }
            assert_eq!(feats(none) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, 0, "{f}");
            // (Storage through a mirror that holds the format's own texels, which three components of two bytes have no row pitch for.)
            assert_eq!(feats(none) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT != 0, bytes != 6, "{f}");
            assert_ne!(feats(filterable) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT, 0, "{f}");
            // (A signed normalized format clamps what it reads, and neither rounds what a blend makes to 16 bits: they do not blend.)
            assert_eq!(feats(blendable) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT, 0, "{f}");
            assert!(held.norm16_in_float() && !direct.norm16_in_float(), "{f}");
            // A texel buffer of the format needs the texture itself.
            assert_eq!(buffer_features(f, none) & (VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT | VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT), 0, "{f}");
            // The formats of the vertex fetch are the same either way.
            assert!(vertex_format(f).is_some() || f == VK_FORMAT_R16G16B16_UNORM, "{f}");
        }
        // The other formats do not change.
        for f in [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16B16A16_USCALED, VK_FORMAT_R16G16B16_SNORM] {
            assert_eq!(format_info_with(f, true).map(|i| (i.gpu, i.conv)), format_info_with(f, false).map(|i| (i.gpu, i.conv)), "{f}");
        }
    }

    #[test]
    fn an_alpha_only_format_is_rendered_to_and_keeps_its_alpha_in_red() {
        let a8 = format_info(VK_FORMAT_A8_UNORM).unwrap();
        assert!(a8.is_alpha_only() && !format_info(VK_FORMAT_R8_UNORM).unwrap().is_alpha_only());
        let f = optimal_features(&a8, Features::empty());
        let rendered = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
        let blitted = VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | VK_FORMAT_FEATURE_BLIT_DST_BIT
            | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT;
        assert_eq!(f & (rendered | blitted), rendered | blitted, "{f:#x}");
        // (It is not a storage image: writing red there would not be its alpha.)
        assert_eq!(f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, 0);
        // A color of it is the texture's red: the alpha, and nothing else.
        assert_eq!(texture_order(&a8, [0.1, 0.2, 0.3, 0.4]), [0.4, 0.0, 0.0, 0.0]);
        // The formats with a texture of their own order are as they were, and so is the other swizzled format (channels exchanged).
        let rgba = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        assert_eq!(texture_order(&rgba, [0.1, 0.2, 0.3, 0.4]), [0.1, 0.2, 0.3, 0.4]);
        let bgra = format_info(VK_FORMAT_B8G8R8A8_SNORM).unwrap();
        assert_eq!(texture_order(&bgra, [0.1, 0.2, 0.3, 0.4]), [0.3, 0.2, 0.1, 0.4]);
        // (It is read, filtered and blitted from, not rendered or blitted to.)
        let g = optimal_features(&bgra, Features::empty());
        assert_eq!(g & (rendered | VK_FORMAT_FEATURE_BLIT_DST_BIT), 0);
        assert_eq!(g & blitted & !VK_FORMAT_FEATURE_BLIT_DST_BIT, blitted & !VK_FORMAT_FEATURE_BLIT_DST_BIT, "{g:#x}");
    }

    #[test]
    fn signed_normalized_clear_values_keep_the_precision_of_the_format() {
        let i = format_info(VK_FORMAT_A2B10G10R10_SNORM_PACK32).unwrap();
        let v = clear_value(&i, [2.0, -2.0, 0.3, -0.7]);
        assert_eq!(v[0], 1.0);
        assert_eq!(v[1], -1.0);
        assert_eq!(v[2], (0.3f64 * 511.0).round() / 511.0);
        // 2 bits of alpha: -1, 0 or 1.
        assert_eq!(v[3], -1.0);
        let u = format_info(VK_FORMAT_R8G8B8_UNORM).unwrap();
        assert_eq!(clear_value(&u, [0.3, 0.3, 0.3, 0.3]), [0.3; 4]);
        assert_eq!(lcm(256, 3), 768);
        assert_eq!(lcm(256, 12), 768);
        assert_eq!(lcm(256, 4), 256);
    }

    #[test]
    fn aspect_mapping() {
        assert_eq!(aspect(VK_IMAGE_ASPECT_DEPTH_BIT), TextureAspect::DepthOnly);
        assert_eq!(aspect(VK_IMAGE_ASPECT_STENCIL_BIT), TextureAspect::StencilOnly);
        assert_eq!(aspect(VK_IMAGE_ASPECT_COLOR_BIT), TextureAspect::All);
        assert_eq!(aspect(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT), TextureAspect::All);
    }
}

#[cfg(test)]
mod depth_bias_tests {
    use super::*;

    fn repr(representation: VkDepthBiasRepresentationEXT, exact: bool) -> Option<BiasRepr> {
        Some(BiasRepr { representation, exact })
    }

    #[test]
    fn a_float_constant_is_added_by_the_vertex_stage_on_every_depth_format() {
        let float = repr(VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT, false);
        for (vk, gpu) in [(VK_FORMAT_D32_SFLOAT, TextureFormat::Depth32Float), (VK_FORMAT_D16_UNORM, TextureFormat::Depth16Unorm)] {
            assert_eq!(bias_plan(vk, gpu, float, 0.25), Ok(ShaderBias { value: 0.25, float_step: false }));
        }
    }

    #[test]
    fn an_exact_bias_is_the_stages_and_an_inexact_one_the_hardwares() {
        let format = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
        let force = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
        // 4096 steps of 2^-16.
        assert_eq!(bias_plan(VK_FORMAT_D16_UNORM, TextureFormat::Depth16Unorm, repr(format, true), 4096.0), Ok(ShaderBias { value: 0.0625, float_step: false }));
        // A float depth buffer's step is the stage's to find; forced to unorm it is 2^-24.
        assert_eq!(bias_plan(VK_FORMAT_D32_SFLOAT, TextureFormat::Depth32Float, repr(format, true), 3.0), Ok(ShaderBias { value: 3.0, float_step: true }));
        assert_eq!(bias_plan(VK_FORMAT_D32_SFLOAT, TextureFormat::Depth32Float, repr(force, true), 4.0), Ok(ShaderBias { value: 4.0 / 16_777_216.0, float_step: false }));
        // Inexact (or without the structure): the hardware's count.
        assert_eq!(bias_plan(VK_FORMAT_D16_UNORM, TextureFormat::Depth16Unorm, repr(format, false), 4096.0), Err(4096.0));
        assert_eq!(bias_plan(VK_FORMAT_D16_UNORM, TextureFormat::Depth16Unorm, None, 7.0), Err(7.0));
    }

    #[test]
    fn a_plain_bias_of_a_depth_24_plus_texture_is_the_stages_in_the_vulkan_steps() {
        let d24s8 = (VK_FORMAT_D24_UNORM_S8_UINT, TextureFormat::Depth24PlusStencil8);
        assert_eq!(bias_plan(d24s8.0, d24s8.1, None, 4_194_304.0), Ok(ShaderBias { value: 0.25, float_step: false }));
        assert_eq!(bias_plan(VK_FORMAT_D16_UNORM_S8_UINT, d24s8.1, None, 4096.0), Ok(ShaderBias { value: 0.0625, float_step: false }));
        // Without a constant the slope is the hardware's alone, and a float depth buffer's own steps are the right ones.
        assert_eq!(bias_plan(d24s8.0, d24s8.1, None, 0.0), Err(0.0));
        assert_eq!(bias_plan(VK_FORMAT_D32_SFLOAT_S8_UINT, TextureFormat::Depth32FloatStencil8, None, 5.0), Err(5.0));
    }

    #[test]
    fn a_constant_is_rescaled_from_the_vulkan_step_to_the_textures() {
        // The texture of a 16-bit depth format is 24 bits deep, so the constant counts 256 of its steps.
        let d16s8 = (VK_FORMAT_D16_UNORM_S8_UINT, TextureFormat::Depth24PlusStencil8);
        assert_eq!(depth_bias_factor(d16s8.0, d16s8.1, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT), 256.0);
        assert_eq!(depth_bias_factor(d16s8.0, d16s8.1, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT), 16_777_216.0);
        let d16 = (VK_FORMAT_D16_UNORM, TextureFormat::Depth16Unorm);
        assert_eq!(depth_bias_factor(d16.0, d16.1, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT), 1.0);
        assert_eq!(depth_bias_factor(d16.0, d16.1, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT), 65_536.0);
        let d24 = (VK_FORMAT_X8_D24_UNORM_PACK32, TextureFormat::Depth24Plus);
        assert_eq!(depth_bias_factor(d24.0, d24.1, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT), 16_777_216.0);
        // A float format forced to unorm counts steps of 2^-24, which is the float step at the top of the depth range.
        assert_eq!(depth_bias_factor(VK_FORMAT_D32_SFLOAT, TextureFormat::Depth32Float, VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT), 1.0);
    }
}
