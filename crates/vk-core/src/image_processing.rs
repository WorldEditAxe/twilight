//! Image processing (`VK_QCOM_image_processing`, `VK_QCOM_image_processing2`): weight image sampling, box filter sampling and
//! block matching.
//!
//! The shader operations (`OpImageSampleWeightedQCOM`, `OpImageBoxFilterQCOM`, `OpImageBlockMatch{SSD,SAD}QCOM` and the window
//! and gather ones of the second extension) are loops over the texels of the images in the translated shader
//! (`gl_shader::spirv::frontend::qcom_image`): the address modes, the reduction mode, the unnormalized coordinates and the view's
//! swizzle come from the sampler state record of the descriptor like any sampling operation's. What the record does not hold is
//! what the two structures chained to the creation of an object say, and they are carried in the word at byte 40 of the record
//! (a free word, see [`crate::sampler_state`]):
//!
//! * `VkImageViewSampleWeightCreateInfoQCOM` of a sample weight image view (the center and the size of the filter, the number of
//!   phases): [`weight_word`];
//! * `VkSamplerBlockMatchWindowCreateInfoQCOM` of a block matching sampler (the extent of the search window and whether it looks
//!   for the least or the greatest metric): [`window_word`].
//!
//! The shader reads the word as a float (the record's field is one) and takes it back to bits, so that the word is always a normal
//! float: bit 23 is set, bit 30 and 31 are clear, and the 29 bits of data are the others (a float with the bits of a NaN or a
//! denormal might not come back unchanged).
//!
//! The descriptor types (`VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM`, `VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM`) are sampled
//! images that only these operations read; the image usages (`VK_IMAGE_USAGE_SAMPLE_WEIGHT_BIT_QCOM`,
//! `VK_IMAGE_USAGE_SAMPLE_BLOCK_MATCH_BIT_QCOM`) are texture bindings, which every texture has.

use vk_types::*;

use crate::formats::{self, FormatInfo};

/// `VkPhysicalDeviceImageProcessingPropertiesQCOM::maxWeightFilterPhases`: the phases of a filter (the square of the phases along
/// an axis, a power of two).
pub const MAX_WEIGHT_FILTER_PHASES: u32 = 1024;
/// `maxWeightFilterDimension`, `maxBlockMatchRegion`, `maxBoxFilterBlockSize` and `VkPhysicalDeviceImageProcessing2PropertiesQCOM::
/// maxBlockMatchWindow`, along each axis. The words of the record hold a size in six bits, and the shader's loops are as long.
pub const MAX_WEIGHT_FILTER_DIMENSION: u32 = 64;
pub const MAX_BLOCK_MATCH_REGION: u32 = 64;
pub const MAX_BOX_FILTER_BLOCK_SIZE: u32 = 64;
pub const MAX_BLOCK_MATCH_WINDOW: u32 = 64;

/// The record word that holds the 29 bits `payload` (see the module comment); 0 is no data at all.
fn encode(payload: u32) -> u32 {
    (payload & 0x7F_FFFF) | 1 << 23 | ((payload >> 23) & 0x3F) << 24
}

/// The 29 bits of data of a record word (what the translated shader computes: `encode`'s inverse).
pub fn decode(word: u32) -> u32 {
    (word & 0x7F_FFFF) | ((word >> 24) & 0x3F) << 23
}

/// The record word of the sample weight view `ci` makes: the filter center (6 bits each), the filter size less one (6 bits each) and
/// the logarithm of the phases along an axis (3 bits).
pub fn weight_word(ci: &VkImageViewSampleWeightCreateInfoQCOM) -> u32 {
    let coordinate = |v: i32| (v.max(0) as u32).min(MAX_WEIGHT_FILTER_DIMENSION - 1);
    let size = |v: u32| v.clamp(1, MAX_WEIGHT_FILTER_DIMENSION) - 1;
    // (The phases along an axis are the square root of the number of phases, a power of two.)
    let per_axis = f64::from(ci.numPhases.max(1)).sqrt() as u32;
    let log2 = (31 - per_axis.max(1).leading_zeros()).min(7);
    encode(coordinate(ci.filterCenter.x) | coordinate(ci.filterCenter.y) << 6 | size(ci.filterSize.width) << 12 | size(ci.filterSize.height) << 18 | log2 << 24)
}

/// What [`weight_word`] holds: the filter center, the filter size, and the phases along each axis.
pub fn weight_fields(word: u32) -> ([u32; 2], [u32; 2], u32) {
    let p = decode(word);
    ([p & 63, p >> 6 & 63], [(p >> 12 & 63) + 1, (p >> 18 & 63) + 1], 1 << (p >> 24 & 7))
}

/// The record word of a sampler with the search window `extent` and the compare mode `mode`: the window size less one (6 bits each)
/// and one bit that is set for the greatest metric.
pub fn window_word(extent: VkExtent2D, mode: VkBlockMatchWindowCompareModeQCOM) -> u32 {
    let size = |v: u32| v.clamp(1, MAX_BLOCK_MATCH_WINDOW) - 1;
    encode(size(extent.width) | size(extent.height) << 6 | u32::from(mode == VK_BLOCK_MATCH_WINDOW_COMPARE_MODE_MAX_QCOM) << 12)
}

/// What [`window_word`] holds: the window size, and whether it is the greatest metric the window looks for.
pub fn window_fields(word: u32) -> ([u32; 2], bool) {
    let p = decode(word);
    ([(p & 63) + 1, (p >> 6 & 63) + 1], p >> 12 & 1 != 0)
}

/// The formats a color value of is read as floats by the operations: the normalized and the floating point ones of a texture
/// WebGPU reads in the channel order of the format (not the compressed, the multi-planar, the depth and stencil, the integer, the
/// scaled and the sRGB ones, which the operations do not take).
fn float_texels(info: &FormatInfo) -> bool {
    if info.block.is_some() || info.planar.is_some() || info.is_depth_stencil() || info.is_scaled() || info.integer_class().is_some() {
        return false;
    }
    // (A format whose texture has another channel order is swizzled where the shader reads it: the operations leave the order alone.)
    if formats::texel_swizzle(info.vk).is_some() {
        return false;
    }
    let name = info.gpu.as_str();
    !name.contains("srgb") && !name.contains("ufloat") && (name.contains("unorm") || name.contains("snorm") || name.contains("float"))
}

/// The format features of `VK_QCOM_image_processing` of a format in a tiling whose features are `tiling`.
///
/// Weight sampling and box filtering read the texels of any format that is sampled as floats; block matching takes the unsigned
/// normalized ones; a weight image (the filter weights) is a one-channel format.
pub fn format_features(info: &FormatInfo, tiling: VkFormatFeatureFlags) -> VkFormatFeatureFlags2 {
    if tiling & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT == 0 || !float_texels(info) {
        return 0;
    }
    let mut features = VK_FORMAT_FEATURE_2_WEIGHT_SAMPLED_IMAGE_BIT_QCOM | VK_FORMAT_FEATURE_2_BOX_FILTER_SAMPLED_BIT_QCOM;
    let name = info.gpu.as_str();
    if name.ends_with("unorm") {
        features |= VK_FORMAT_FEATURE_2_BLOCK_MATCHING_BIT_QCOM | VK_FORMAT_FEATURE_2_BLOCK_MATCHING_SXD_BIT_QCOM;
    }
    if matches!(info.vk, VK_FORMAT_R8_UNORM | VK_FORMAT_R8_SNORM | VK_FORMAT_R16_SFLOAT | VK_FORMAT_R32_SFLOAT) {
        features |= VK_FORMAT_FEATURE_2_WEIGHT_IMAGE_BIT_QCOM;
    }
    features
}

/// Whether images of `info` in a tiling with the features `tiling` can have the usages `usage`: the usages of this extension need
/// the format features of the same name.
pub fn usage_supported(info: &FormatInfo, tiling: VkFormatFeatureFlags, usage: VkImageUsageFlags) -> bool {
    let features = format_features(info, tiling);
    (usage & VK_IMAGE_USAGE_SAMPLE_WEIGHT_BIT_QCOM == 0 || features & VK_FORMAT_FEATURE_2_WEIGHT_IMAGE_BIT_QCOM != 0)
        && (usage & VK_IMAGE_USAGE_SAMPLE_BLOCK_MATCH_BIT_QCOM == 0 || features & VK_FORMAT_FEATURE_2_BLOCK_MATCHING_BIT_QCOM != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(f: VkFormat) -> FormatInfo {
        formats::format_info(f).unwrap()
    }

    #[test]
    fn weight_word_round_trips() {
        let ci = VkImageViewSampleWeightCreateInfoQCOM {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_SAMPLE_WEIGHT_CREATE_INFO_QCOM,
            pNext: core::ptr::null(),
            filterCenter: VkOffset2D { x: 5, y: 63 },
            filterSize: VkExtent2D { width: 64, height: 7 },
            numPhases: 1024,
        };
        let w = weight_word(&ci);
        assert_eq!(weight_fields(w), ([5, 63], [64, 7], 32));
        // A normal float whatever the data: bit 23 set, the top two bits clear.
        assert_eq!((w >> 23) & 1, 1);
        assert_eq!(w >> 30, 0);
        assert!(f32::from_bits(w).is_normal());
        for phases in [1, 4, 16, 64, 256, 1024] {
            let one = VkImageViewSampleWeightCreateInfoQCOM { numPhases: phases, ..ci };
            assert_eq!(weight_fields(weight_word(&one)).2 * weight_fields(weight_word(&one)).2, phases);
        }
    }

    #[test]
    fn every_weight_word_is_a_normal_float() {
        for (cx, cy, w, h, p) in [(0, 0, 1, 1, 1), (63, 63, 64, 64, 1024), (1, 2, 3, 4, 16)] {
            let ci = VkImageViewSampleWeightCreateInfoQCOM {
                sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_SAMPLE_WEIGHT_CREATE_INFO_QCOM,
                pNext: core::ptr::null(),
                filterCenter: VkOffset2D { x: cx, y: cy },
                filterSize: VkExtent2D { width: w, height: h },
                numPhases: p,
            };
            let word = weight_word(&ci);
            assert!(f32::from_bits(word).is_normal(), "{word:#x}");
            assert_eq!(weight_fields(word), ([cx as u32, cy as u32], [w, h], (p as f64).sqrt() as u32));
        }
    }

    #[test]
    fn window_word_round_trips() {
        let word = window_word(VkExtent2D { width: 12, height: 64 }, VK_BLOCK_MATCH_WINDOW_COMPARE_MODE_MAX_QCOM);
        assert_eq!(window_fields(word), ([12, 64], true));
        assert!(f32::from_bits(word).is_normal());
        let word = window_word(VkExtent2D { width: 1, height: 3 }, VK_BLOCK_MATCH_WINDOW_COMPARE_MODE_MIN_QCOM);
        assert_eq!(window_fields(word), ([1, 3], false));
    }

    #[test]
    fn record_words_decode_like_the_shader() {
        // The shader's decoding: `(u & 0x7FFFFF) | (((u >> 24) & 0x3F) << 23)`.
        for payload in [0u32, 1, 0x7F_FFFF, 0x80_0000, 0x1FFF_FFFF, 0x1234_5678 & 0x1FFF_FFFF] {
            assert_eq!(decode(encode(payload)), payload);
        }
    }

    #[test]
    fn the_formats_of_the_tests_have_the_features() {
        let sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        let block_match = [VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32];
        for f in block_match {
            assert_ne!(format_features(&info(f), sampled) & VK_FORMAT_FEATURE_2_BLOCK_MATCHING_BIT_QCOM, 0, "{f}");
        }
        let filtered = [VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM];
        for f in filtered {
            let features = format_features(&info(f), sampled);
            assert_ne!(features & VK_FORMAT_FEATURE_2_BOX_FILTER_SAMPLED_BIT_QCOM, 0, "{f}");
            assert_ne!(features & VK_FORMAT_FEATURE_2_WEIGHT_SAMPLED_IMAGE_BIT_QCOM, 0, "{f}");
        }
        for f in [VK_FORMAT_R8_UNORM, VK_FORMAT_R16_SFLOAT] {
            assert_ne!(format_features(&info(f), sampled) & VK_FORMAT_FEATURE_2_WEIGHT_IMAGE_BIT_QCOM, 0, "{f}");
        }
    }

    #[test]
    fn other_formats_and_tilings_have_none() {
        let sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        // Not sampled in the tiling, integer, signed (no block matching), sRGB, compressed, depth.
        assert_eq!(format_features(&info(VK_FORMAT_R8G8B8A8_UNORM), 0), 0);
        for f in [VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_D32_SFLOAT] {
            assert_eq!(format_features(&info(f), sampled), 0, "{f}");
        }
        assert_eq!(format_features(&info(VK_FORMAT_R8G8B8A8_SNORM), sampled) & VK_FORMAT_FEATURE_2_BLOCK_MATCHING_BIT_QCOM, 0);
        assert_eq!(format_features(&info(VK_FORMAT_R8G8B8A8_UNORM), sampled) & VK_FORMAT_FEATURE_2_WEIGHT_IMAGE_BIT_QCOM, 0);
    }

    #[test]
    fn the_usages_need_their_features() {
        let sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        assert!(usage_supported(&info(VK_FORMAT_R8_UNORM), sampled, VK_IMAGE_USAGE_SAMPLE_WEIGHT_BIT_QCOM | VK_IMAGE_USAGE_SAMPLE_BLOCK_MATCH_BIT_QCOM));
        assert!(!usage_supported(&info(VK_FORMAT_R8G8B8A8_UNORM), sampled, VK_IMAGE_USAGE_SAMPLE_WEIGHT_BIT_QCOM));
        assert!(usage_supported(&info(VK_FORMAT_R8G8B8A8_UNORM), sampled, VK_IMAGE_USAGE_SAMPLE_BLOCK_MATCH_BIT_QCOM));
        assert!(!usage_supported(&info(VK_FORMAT_R8G8B8A8_SNORM), sampled, VK_IMAGE_USAGE_SAMPLE_BLOCK_MATCH_BIT_QCOM));
        assert!(usage_supported(&info(VK_FORMAT_R8G8B8A8_SNORM), 0, VK_IMAGE_USAGE_SAMPLED_BIT));
    }
}
