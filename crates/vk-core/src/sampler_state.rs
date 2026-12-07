//! The sampler state records of the state buffer.
//!
//! WebGPU samplers have no border colors, no mirror-clamp addressing and cannot sample integer textures, and WebGPU
//! views have no component swizzle. The translated sampling code (shared with the OpenGL translator) emulates them
//! from a 48-byte record per sampled image (`_WSmpState`), which this module fills from the `VkSampler` and the
//! `VkImageView` bound to the descriptor:
//!
//! ```text
//!   0  border color (4 x f32)          32  min LOD (f32)
//!  16  swizzle (3 bits per channel)    36  max LOD (f32)
//!  20  flags                           40  image processing word (see `image_processing`)
//!  24  LOD bias (f32)                  44  minimum LOD of the view (f32)
//!  28  wrap / filter / compare word
//! ```
//!
//! Flags: 1, 2, 4 clamp to border on S, T, R; 8 the swizzle applies; 128, 256, 512 mirror clamp to edge on S, T, R;
//! 65536 the border color holds the bits of integers (a view of an integer format), else floats.
//! 1 << 20 and 1 << 21: the sampler reduces the filtered texels to their minimum or maximum (`VkSamplerReductionMode`).
//! 1 << 22 and 1 << 23: the magnification and the minification filter are cubic (`VK_FILTER_CUBIC_EXT`); the word's
//! linear bits are set for them too.
//! 1 << 24: the sampler blends a border color into mipmapped lookups and its magnification and minification filters
//! differ: a WebGPU lookup at an explicit level takes the magnification filter at level 0 whatever the level of detail of the
//! footprint was, so the per-level border blend of the translated code cannot use the hardware lookup; the lookup is made by hand.
//! 1 << 25: the sampler filters cube maps face by face (`VK_EXT_non_seamless_cube_map`): a texel past the edge of a face is
//! the address mode's, as in a 2D image, and no texel of another face.
//! The word: wrap modes (2 bits each, 0 repeat, 1 clamp to edge, 2 mirrored repeat, 3 border), 64 magnification
//! linear, 128 minification linear, bits 8-9 mipmap mode (1 nearest, 2 linear), bits 10-12 the compare operator.

use vk_shader::SAMPLER_STATE_BYTES;
use vk_types::*;

use crate::formats::{Conv, FormatInfo};
use crate::resource::{ImageView, Sampler};

/// What the emulation needs of a `VkSamplerCreateInfo`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub wrap: [VkSamplerAddressMode; 3],
    pub border: VkBorderColor,
    /// The words of a custom border color (`VK_EXT_custom_border_color`): floats or integers by `border`.
    pub custom: [u32; 4],
    pub mag_linear: bool,
    pub min_linear: bool,
    /// The filters are `VK_FILTER_CUBIC_EXT` (they are linear in the word of the record as well).
    pub mag_cubic: bool,
    pub min_cubic: bool,
    pub mipmap_linear: bool,
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub compare: Option<VkCompareOp>,
    pub unnormalized: bool,
    /// `VkSamplerReductionModeCreateInfo`: how the texels of a filter are combined (the weighted average, or min or max).
    pub reduction: VkSamplerReductionMode,
    /// `VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT`: a cube map is filtered face by face.
    pub non_seamless: bool,
    /// `VkSamplerBlockMatchWindowCreateInfoQCOM`: the record word of the search window (0 without one), see
    /// [`crate::image_processing::window_word`].
    pub window_word: u32,
    /// `maxAnisotropy` of a sampler with anisotropic filtering, else 1.
    pub max_anisotropy: f32,
}

impl SamplerParams {
    pub fn from_create_info(ci: &VkSamplerCreateInfo) -> SamplerParams {
        SamplerParams {
            wrap: [ci.addressModeU, ci.addressModeV, ci.addressModeW],
            border: ci.borderColor,
            // SAFETY: a valid chain; the union's words are all initialized (it is 16 bytes of four 32-bit values).
            custom: unsafe { crate::util::find::<VkSamplerCustomBorderColorCreateInfoEXT>(ci.pNext) }.map_or([0; 4], |c| unsafe { c.customBorderColor.uint32 }),
            mag_linear: ci.magFilter == VK_FILTER_LINEAR || ci.magFilter == VK_FILTER_CUBIC_EXT,
            min_linear: ci.minFilter == VK_FILTER_LINEAR || ci.minFilter == VK_FILTER_CUBIC_EXT,
            mag_cubic: ci.magFilter == VK_FILTER_CUBIC_EXT,
            min_cubic: ci.minFilter == VK_FILTER_CUBIC_EXT,
            mipmap_linear: ci.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR,
            lod_bias: ci.mipLodBias,
            min_lod: ci.minLod,
            max_lod: ci.maxLod,
            compare: (ci.compareEnable != 0).then_some(ci.compareOp),
            unnormalized: ci.unnormalizedCoordinates != 0,
            // SAFETY: a valid chain.
            reduction: unsafe { crate::util::find::<VkSamplerReductionModeCreateInfo>(ci.pNext) }.map_or(VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE, |r| r.reductionMode),
            non_seamless: ci.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT != 0,
            // SAFETY: a valid chain.
            window_word: unsafe { crate::util::find::<VkSamplerBlockMatchWindowCreateInfoQCOM>(ci.pNext) }
                .map_or(0, |w| crate::image_processing::window_word(w.windowExtent, w.windowCompareMode)),
            max_anisotropy: if ci.anisotropyEnable != 0 { ci.maxAnisotropy } else { 1.0 },
        }
    }
}

impl Default for SamplerParams {
    /// The state of a descriptor without a sampler (sampled images used with a separate sampler).
    fn default() -> SamplerParams {
        SamplerParams {
            wrap: [VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; 3],
            border: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            custom: [0; 4],
            mag_linear: false,
            min_linear: false,
            mag_cubic: false,
            min_cubic: false,
            mipmap_linear: false,
            lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            compare: None,
            unnormalized: false,
            reduction: VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
            non_seamless: false,
            window_word: 0,
            max_anisotropy: 1.0,
        }
    }
}

/// The border color of the predefined `c` as floats (the integer ones are 0 or 1 in each channel).
fn border_rgba(c: VkBorderColor) -> [f32; 4] {
    match c {
        VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK | VK_BORDER_COLOR_INT_OPAQUE_BLACK => [0.0, 0.0, 0.0, 1.0],
        VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE | VK_BORDER_COLOR_INT_OPAQUE_WHITE => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0; 4],
    }
}

/// How many channels the format has (those missing read 0, and alpha 1).
pub fn channels(f: &FormatInfo) -> u32 {
    // A block-compressed format has the channels of its codec; its texture holds the decoded texels in 1, 2 or 4.
    if let Some(b) = f.block {
        use vk_decode::Codec as C;
        return match b.codec {
            C::Bc4 | C::EacR11 => 1,
            C::Bc5 | C::EacRg11 => 2,
            C::Bc1Rgb | C::Bc6h | C::Etc2Rgb => 3,
            _ => 4,
        };
    }
    if let Conv::Packed(p) = f.conv {
        return [p.r, p.g, p.b, p.a].iter().filter(|c| c.1 != 0).count() as u32;
    }
    named_channels(f.gpu)
}

/// The channels of the format by its name (a table of the formats' answers: the name is searched for prefixes, and every draw asks
/// for the formats of each image it samples).
fn named_channels(g: gpu::TextureFormat) -> u32 {
    use std::sync::atomic::{AtomicU8, Ordering};
    static KNOWN: [AtomicU8; 1024] = [const { AtomicU8::new(0) }; 1024];
    let slot = KNOWN.get(g as usize);
    if let Some(v) = slot.map(|a| a.load(Ordering::Relaxed)).filter(|&v| v != 0) {
        return u32::from(v);
    }
    let n = g.as_str();
    let found = if n.starts_with("depth") || n.starts_with("stencil") || n.starts_with("bc4") {
        1
    } else if n.starts_with("rg11b10") || n.starts_with("rgb9e5") || n.starts_with("bc6h") || n.starts_with("etc2-rgb8unorm") || n.starts_with("etc2-rgb8unorm-srgb") {
        3
    } else if n.starts_with("rgba") || n.starts_with("bgra") || n.starts_with("rgb10a2") || n.contains("rgba") || n.starts_with("astc") || n.starts_with("etc2") {
        4
    } else if n.starts_with("rg") || n.starts_with("bc5") || n.starts_with("eac-rg") {
        2
    } else {
        1
    };
    if let Some(a) = slot {
        a.store(found as u8, Ordering::Relaxed);
    }
    found
}

fn swizzle_code(c: VkComponentSwizzle, own: u32) -> u32 {
    match c {
        VK_COMPONENT_SWIZZLE_ZERO => 4,
        VK_COMPONENT_SWIZZLE_ONE => 5,
        VK_COMPONENT_SWIZZLE_R => 0,
        VK_COMPONENT_SWIZZLE_G => 1,
        VK_COMPONENT_SWIZZLE_B => 2,
        VK_COMPONENT_SWIZZLE_A => 3,
        _ => own,
    }
}

/// The record of a texel buffer descriptor: its texel count, where the translated code of a buffer image reads it
/// (the word that holds the wrapping word of other images).
pub fn texel_buffer_record(view: Option<&crate::bufview::BufferView>) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let mut r = [0u8; SAMPLER_STATE_BYTES as usize];
    // (A null view has no texels.)
    r[28..32].copy_from_slice(&(view.map_or(0, |v| v.texels) as i32).to_le_bytes());
    if let Some(v) = view {
        let mut flags = no_alpha_flag(&v.info);
        // The mirror texture has the bytes of the format in another channel order (`texel_swizzle`): the fetch swizzles it,
        // as the sampling of an image does.
        if let Some(fs) = crate::formats::texel_swizzle(v.info.vk) {
            r[16..20].copy_from_slice(&((fs[0] | fs[1] << 3 | fs[2] << 6 | fs[3] << 9) as i32).to_le_bytes());
            flags |= 8;
        }
        r[20..24].copy_from_slice(&flags.to_le_bytes());
    }
    r
}

/// The record flag of a view whose format has no alpha channel: a texel outside the view reads one there (robustImageAccess2).
const NO_ALPHA: i32 = 262144;

/// The record flags of a sampler that takes the minimum or the maximum of the texels it filters.
const REDUCE_MIN: i32 = 1 << 20;
const REDUCE_MAX: i32 = 1 << 21;
/// The record flags of a sampler whose magnification or minification filter is cubic.
/// The record flag of a border sampler with different filters and linear mipmaps (see the module comment).
const EXACT_LEVELS: i32 = 1 << 24;
const CUBIC_MAG: i32 = 1 << 22;
const CUBIC_MIN: i32 = 1 << 23;
/// The record flag of a sampler that filters a cube map face by face (its texels past a face's edge follow the address modes).
const NON_SEAMLESS: i32 = 1 << 25;

/// The bit of the swizzle word that clamps what a view reads to -1: a signed normalized format held in a float texture (`FormatInfo::snorm_in_float`) keeps its
/// minimum (-128 of 8 bits, -512 of 10) one step below -1, so that copies bring the bits back.
const CLAMP_SNORM: i32 = 1 << 12;
/// The bit of the swizzle word that clamps what a view reads to zero from below: the shared exponent decode mode of an ASTC view.
const CLAMP_ZERO: i32 = 1 << 13;

/// The record flag of a null storage image (its stand-in image is neither read nor written by robust shaders).
const NULL_VIEW: i32 = 524288;

/// The record of a storage image: null when no view is bound.
pub fn storage_view_record(view: Option<&ImageView>) -> [u8; SAMPLER_STATE_BYTES as usize] {
    // A multisampled image is stored to as the layers of its samples: the shader needs its size, layers and sample count.
    if let Some(v) = view.filter(|v| v.target().samples > 1) {
        let img = v.target();
        // (The shader of a folded image addresses its samples from the first layer of the texture: a view of a later layer is read as the first.)
        if img.fold.is_folded() && v.base_layer != 0 {
            crate::util::diag("a storage image view of a folded multisampled image that starts past its first layer reads from the first");
        }
        let (w, h, _) = img.mip_extent(v.base_mip);
        return storage_image_record(w, h, v.layer_count, img.samples);
    }
    let mut r = [0u8; SAMPLER_STATE_BYTES as usize];
    let flags = if view.is_none() { NULL_VIEW } else { 0 };
    r[20..24].copy_from_slice(&flags.to_le_bytes());
    r
}

fn no_alpha_flag(f: &FormatInfo) -> i32 {
    if channels(f) < 4 { NO_ALPHA } else { 0 }
}

/// The record of a storage image the shader uses with atomics: its size, array layers (or depth) and the row pitch of
/// the buffer that holds its texels, where the translated code reads them (`p`).
pub fn storage_image_record(width: u32, height: u32, layers: u32, pitch: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let mut r = [0u8; SAMPLER_STATE_BYTES as usize];
    for (i, w) in [width, height, layers, pitch].into_iter().enumerate() {
        r[16 + 4 * i..20 + 4 * i].copy_from_slice(&w.to_le_bytes());
    }
    r
}

/// `record` for a storage image whose texels are in the WebGPU format `format`: the shader of an image without a format
/// decodes them by the format code the record holds ([`vk_shader::STORAGE_CODECS`]).
pub fn with_storage_codec(mut record: [u8; SAMPLER_STATE_BYTES as usize], format: &str) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let at = vk_shader::IMAGE_CODEC_OFFSET;
    record[at..at + 4].copy_from_slice(&vk_shader::storage_codec_index(format).unwrap_or(u32::MAX).to_le_bytes());
    record
}

/// `record` for a storage image whose texels are in the pool buffer shared by the elements of its array (see
/// [`vk_shader::Robust::pooled_images`]), from the word `base` of it.
pub fn with_pool_base(mut record: [u8; SAMPLER_STATE_BYTES as usize], base: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let at = vk_shader::IMAGE_POOL_OFFSET;
    record[at..at + 4].copy_from_slice(&base.to_le_bytes());
    record
}

/// The record that follows a pooled tensor's own (see [`vk_shader::Robust::pooled_tensors`]): the word of the pool buffer its bytes start at.
pub fn tensor_pool_record(base: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let mut r = [0u8; SAMPLER_STATE_BYTES as usize];
    let at = vk_shader::TENSOR_POOL_OFFSET;
    r[at..at + 4].copy_from_slice(&base.to_le_bytes());
    r
}

/// The record of a sampled image: the view's swizzle and format, the sampler's addressing and filtering.
pub fn record(view: Option<&ImageView>, sampler: Option<&Sampler>) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let mut r = record_of(view, sampler.map(|s| s.params).unwrap_or_default());
    // A sampler with a Y'CbCr conversion filters by hand in the converter (`vk_shader::ycbcr`): the lookup by hand of the
    // plane texture (a 16-bit normalized plane is `unfilterable_float`) would read its luma texels and nothing else.
    if sampler.is_some_and(|s| s.ycbcr.is_some()) {
        let flags = i32::from_le_bytes(r[20..24].try_into().unwrap()) & !EXACT_LEVELS;
        r[20..24].copy_from_slice(&flags.to_le_bytes());
    }
    r
}

/// [`record`] of a sampler with the parameters `p`.
fn record_of(view: Option<&ImageView>, p: SamplerParams) -> [u8; SAMPLER_STATE_BYTES as usize] {
    let mut flags = 0i32;
    let mut wrap_word = 0i32;
    for (axis, &mode) in p.wrap.iter().enumerate() {
        let code = match mode {
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE => 1,
            VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT => 2,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER => {
                flags |= 1 << axis;
                3
            }
            VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE => {
                flags |= 128 << axis;
                1
            }
            _ => 0,
        };
        wrap_word |= code << (2 * axis);
    }
    if flags & 7 != 0 && p.mag_linear != p.min_linear && p.mipmap_linear {
        flags |= EXACT_LEVELS;
    }
    // The minimum level of detail of a view (`VK_EXT_image_view_min_lod`, a level of the image) raises the level a lookup
    // reads, in levels of the view; the hardware sampler has no such clamp, so the lookup is made by hand.
    let view_min_lod = view.map_or(0.0, |v| (v.min_lod - v.base_mip as f32).max(0.0));
    if view_min_lod > 0.0 {
        flags |= EXACT_LEVELS;
    }
    // A texture WebGPU only lets shaders read unfiltered (depth, see `formats::unfilterable_float`) is bound with a sampler that
    // does not filter or blend levels: the lookup that does is made by hand.
    if (p.mag_linear || p.min_linear || p.mipmap_linear)
        && view.is_some_and(|v| crate::formats::unfilterable_float(v.info.gpu, v.image.dev.physical.features))
    {
        flags |= EXACT_LEVELS;
    }
    wrap_word |= if p.mag_linear { 64 } else { 0 } | if p.min_linear { 128 } else { 0 };
    wrap_word |= (if p.mipmap_linear { 2 } else { 1 }) << 8;
    if let Some(op) = p.compare {
        wrap_word |= ((op as i32) & 7) << 10;
    }

    let mut swz = [0u32, 1, 2, 3];
    // The record holds the words of the border color: the bits of floats, or of integers for a view of an integer format
    // (a float would round the integers that need more than 24 bits).
    let integer = view.is_some_and(|v| matches!(v.info.gpu.kind(), gpu::FormatKind::Uint | gpu::FormatKind::Sint));
    if integer {
        flags |= 65536;
    }
    let one = if integer { 1 } else { 1.0f32.to_bits() };
    let mut border: [u32; 4] = match p.border {
        VK_BORDER_COLOR_FLOAT_CUSTOM_EXT => p.custom,
        // An integer color is read as signed or unsigned by the format of the view it is used with.
        VK_BORDER_COLOR_INT_CUSTOM_EXT if integer => p.custom,
        VK_BORDER_COLOR_INT_CUSTOM_EXT => {
            let signed = view.is_none_or(|v| v.info.gpu.kind() != gpu::FormatKind::Uint);
            p.custom.map(|w| if signed { w as i32 as f32 } else { w as f32 }.to_bits())
        }
        c if integer => border_rgba(c).map(|f| f as u32),
        c => border_rgba(c).map(f32::to_bits),
    };
    if let Some(v) = view {
        let c = v.components;
        swz = [swizzle_code(c.r, 0), swizzle_code(c.g, 1), swizzle_code(c.b, 2), swizzle_code(c.a, 3)];
        let n = channels(&v.info);
        if let Some(fs) = crate::formats::texel_swizzle(v.info.vk) {
            // The view's swizzle picks among the format's channels, which come from the texture's by the format's.
            for s in swz.iter_mut().filter(|s| **s < 4) {
                *s = fs[*s as usize];
            }
            // The border color is the format's: convert it (missing channels), then put it in the texture's order.
            let missing = |k: usize| fs[k] >= 4;
            let mut stored = [0u32; 4];
            for k in 0..4 {
                let value = if missing(k) { if k == 3 { one } else { 0 } } else { border[k] };
                if fs[k] < 4 {
                    stored[fs[k] as usize] = value;
                }
            }
            border = stored;
        }
        // A packed format reads zero for the channels it lacks, and one for alpha, whatever the texture holds.
        if let Conv::Packed(_) = v.info.conv {
            for s in swz.iter_mut().filter(|s| **s >= n && **s < 4) {
                *s = if *s == 3 { 5 } else { 4 };
            }
        }
        // The shared exponent format has no alpha and no negative values.
        if v.shared_exponent {
            for s in swz.iter_mut().filter(|s| **s == 3) {
                *s = 5;
            }
        }
        // A format with no alpha reads 1 even when the texture backing it has the channel.
        if n == 3 && v.info.is_compressed() {
            for s in swz.iter_mut().filter(|s| **s == 3) {
                *s = 5;
            }
        }
        // The border color is converted to the format: missing channels are 0, a missing alpha 1.
        for (k, b) in border.iter_mut().enumerate().skip(if crate::formats::texel_swizzle(v.info.vk).is_some() { 4 } else { n as usize }) {
            *b = if k == 3 { one } else { 0 };
        }
    }
    // A multisampled image is only fetched from, so its record has no border: a folded one keeps there where its samples are (the
    // layers of the view, the width of a block, the first sample layer of the view; the shader reads them as floats).
    if let Some(v) = view.filter(|v| v.image.samples > 1) {
        let f = v.image.fold;
        border = if f.is_folded() { [v.layer_count, v.image.extent.width, v.base_layer * v.image.samples, 0].map(|w| (w as f32).to_bits()) } else { [0; 4] };
    }
    if p.unnormalized {
        flags |= 1024;
    }
    flags |= if p.mag_cubic { CUBIC_MAG } else { 0 } | if p.min_cubic { CUBIC_MIN } else { 0 };
    if p.non_seamless {
        flags |= NON_SEAMLESS;
    }
    flags |= match p.reduction {
        VK_SAMPLER_REDUCTION_MODE_MIN => REDUCE_MIN,
        VK_SAMPLER_REDUCTION_MODE_MAX => REDUCE_MAX,
        _ => 0,
    };
    if let Some(v) = view {
        flags |= no_alpha_flag(&v.info);
    }
    // A null descriptor (it is bound to a stand-in image) reads zeros whatever the shader fetches or samples.
    if view.is_none() {
        swz = [4; 4];
        flags |= NULL_VIEW;
    }
    let mut swz_word = (swz[0] | swz[1] << 3 | swz[2] << 6 | swz[3] << 9) as i32;
    let clamps = view.is_some_and(|v| v.info.snorm_in_float());
    if clamps {
        swz_word |= CLAMP_SNORM;
    }
    let clamps_zero = view.is_some_and(|v| v.shared_exponent);
    if clamps_zero {
        swz_word |= CLAMP_ZERO;
    }
    if swz != [0, 1, 2, 3] || clamps || clamps_zero {
        flags |= 8;
    }

    let mut out = [0u8; SAMPLER_STATE_BYTES as usize];
    for (k, b) in border.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&b.to_le_bytes());
    }
    out[16..20].copy_from_slice(&swz_word.to_le_bytes());
    out[20..24].copy_from_slice(&flags.to_le_bytes());
    out[24..28].copy_from_slice(&p.lod_bias.to_le_bytes());
    // (A multisampled image is only fetched from: its wrapping word holds the sample count, the layers of its samples follow.)
    let wrap_word = view.filter(|v| v.image.samples > 1).map_or(wrap_word, |v| v.image.samples as i32);
    out[28..32].copy_from_slice(&wrap_word.to_le_bytes());
    out[32..36].copy_from_slice(&p.min_lod.to_le_bytes());
    out[36..40].copy_from_slice(&p.max_lod.to_le_bytes());
    // (The filter of a sample weight view, else the search window of a block matching sampler: no descriptor has both.)
    let image_processing = view.map_or(0, |v| v.weight_word);
    out[40..44].copy_from_slice(&(if image_processing != 0 { image_processing } else { p.window_word }).to_le_bytes());
    out[44..48].copy_from_slice(&view_min_lod.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(r: &[u8], at: usize) -> i32 {
        i32::from_le_bytes(r[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn default_record_is_identity() {
        let r = record(None, None);
        // (No view is a null descriptor: it reads zeros.)
        assert_eq!(word(&r, 16), 4 | 4 << 3 | 4 << 6 | 4 << 9);
        assert_eq!(word(&r, 20), 8 | NULL_VIEW);
        // clamp to edge on all axes, nearest filters, nearest mipmaps.
        assert_eq!(word(&r, 28), 0b01_01_01 | 1 << 8);
    }

    #[test]
    fn border_and_mirror_clamp_set_flags() {
        let mut ci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        ci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        ci.addressModeV = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        ci.magFilter = VK_FILTER_LINEAR;
        ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        ci.maxLod = 1000.0;
        let p = SamplerParams::from_create_info(&ci);
        assert_eq!(p.border, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE);
        assert!(p.mag_linear && !p.min_linear);
        // Differing filters and linear mipmaps with a border: the lookups of the levels are made by hand.
        assert_eq!(word(&record_of(None, p), 20) & EXACT_LEVELS, EXACT_LEVELS);
        let same = SamplerParams { min_linear: true, ..p };
        assert_eq!(word(&record_of(None, same), 20) & EXACT_LEVELS, 0);
    }

    #[test]
    fn reduction_modes_and_cubic_filters_set_flags() {
        let mut ci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        ci.magFilter = VK_FILTER_CUBIC_EXT;
        ci.minFilter = VK_FILTER_LINEAR;
        ci.maxLod = 1000.0;
        let reduction = VkSamplerReductionModeCreateInfo { sType: VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO, pNext: std::ptr::null(), reductionMode: VK_SAMPLER_REDUCTION_MODE_MAX };
        ci.pNext = &reduction as *const _ as *const _;
        let p = SamplerParams::from_create_info(&ci);
        // A cubic filter is a linear one in the word, and says it is cubic in the flags.
        assert!(p.mag_linear && p.min_linear && p.mag_cubic && !p.min_cubic);
        let r = record_of(None, p);
        assert_eq!(word(&r, 20) & (REDUCE_MIN | REDUCE_MAX | CUBIC_MAG | CUBIC_MIN), REDUCE_MAX | CUBIC_MAG);
        assert_eq!(word(&r, 28) & (64 | 128), 64 | 128);
    }

    #[test]
    fn non_seamless_cube_samplers_flag_it() {
        let mut ci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        ci.maxLod = 1000.0;
        let seamless = SamplerParams::from_create_info(&ci);
        assert!(!seamless.non_seamless);
        assert_eq!(word(&record_of(None, seamless), 20) & NON_SEAMLESS, 0);
        ci.flags = VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
        let p = SamplerParams::from_create_info(&ci);
        assert!(p.non_seamless);
        assert_eq!(word(&record_of(None, p), 20) & NON_SEAMLESS, NON_SEAMLESS);
    }

    #[test]
    fn block_match_samplers_carry_their_window_in_the_image_processing_word() {
        let mut ci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        ci.maxLod = 1000.0;
        // (Nothing in the word without the structure.)
        assert_eq!(word(&record_of(None, SamplerParams::from_create_info(&ci)), 40), 0);
        let window = VkSamplerBlockMatchWindowCreateInfoQCOM {
            sType: VK_STRUCTURE_TYPE_SAMPLER_BLOCK_MATCH_WINDOW_CREATE_INFO_QCOM,
            pNext: std::ptr::null(),
            windowExtent: VkExtent2D { width: 9, height: 4 },
            windowCompareMode: VK_BLOCK_MATCH_WINDOW_COMPARE_MODE_MAX_QCOM,
        };
        ci.pNext = &window as *const _ as *const _;
        let p = SamplerParams::from_create_info(&ci);
        let w = word(&record_of(None, p), 40) as u32;
        assert_eq!(w, crate::image_processing::window_word(window.windowExtent, window.windowCompareMode));
        assert_eq!(crate::image_processing::window_fields(w), ([9, 4], true));
    }

    #[test]
    fn views_without_alpha_flag_it() {
        let f = |vk| no_alpha_flag(&crate::formats::format_info(vk).unwrap());
        assert_eq!(f(VK_FORMAT_R32_SFLOAT), NO_ALPHA);
        assert_eq!(f(VK_FORMAT_R32G32_UINT), NO_ALPHA);
        assert_eq!(f(VK_FORMAT_B10G11R11_UFLOAT_PACK32), NO_ALPHA);
        assert_eq!(f(VK_FORMAT_R32G32B32A32_SINT), 0);
        assert_eq!(f(VK_FORMAT_A2B10G10R10_UNORM_PACK32), 0);
        // (A texel buffer record keeps the count of texels in `p.w` and the flag in `p.y`.)
        let r = texel_buffer_record(None);
        assert_eq!((word(&r, 20), word(&r, 28)), (0, 0));
    }

    #[test]
    fn channel_counts() {
        let f = |vk| crate::formats::format_info(vk).unwrap();
        assert_eq!(channels(&f(VK_FORMAT_R8_UNORM)), 1);
        assert_eq!(channels(&f(VK_FORMAT_R8G8_UNORM)), 2);
        assert_eq!(channels(&f(VK_FORMAT_R5G6B5_UNORM_PACK16)), 3);
        assert_eq!(channels(&f(VK_FORMAT_R8G8B8A8_UNORM)), 4);
        assert_eq!(channels(&f(VK_FORMAT_B10G11R11_UFLOAT_PACK32)), 3);
        assert_eq!(channels(&f(VK_FORMAT_BC1_RGB_UNORM_BLOCK)), 3);
        // The compressed formats have their codec's channels, not their decoded texture's.
        for (format, n) in [
            (VK_FORMAT_BC1_RGB_SRGB_BLOCK, 3),
            (VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 4),
            (VK_FORMAT_BC2_UNORM_BLOCK, 4),
            (VK_FORMAT_BC4_SNORM_BLOCK, 1),
            (VK_FORMAT_BC5_UNORM_BLOCK, 2),
            (VK_FORMAT_BC6H_UFLOAT_BLOCK, 3),
            (VK_FORMAT_BC7_SRGB_BLOCK, 4),
            (VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, 3),
            (VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK, 4),
            (VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK, 4),
            (VK_FORMAT_EAC_R11_UNORM_BLOCK, 1),
            (VK_FORMAT_EAC_R11G11_SNORM_BLOCK, 2),
            (VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 4),
            (VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK, 4),
            (VK_FORMAT_ASTC_4x4x4_UNORM_BLOCK_EXT, 4),
        ] {
            assert_eq!(channels(&f(format)), n, "{format}");
        }
    }
}
