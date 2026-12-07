//! `VK_KHR_fragment_shading_rate`: what the device reports, the rate a pipeline or a command states, and the words of the
//! state buffer that tell the fragment shader the rate of a draw (the shader combines them with the primitive's and the
//! attachment's rate: see `vk_shader::fsr`).
//!
//! The device shades fragments of 2x2, 2x1 and 1x2 pixels. A multisampled image is drawn sample layer by sample layer, each pass
//! shading the same fragments (the invocation of a fragment is the same in all of them: see `vk_shader::fsr`), so a fragment's
//! outputs reach the covered samples of all its pixels; the rates are listed with the sample counts they are shaded for.

use vk_types::*;

use crate::instance::PhysicalDevice;

/// A fragment size and the two combiner operations: the pipeline's state, or `vkCmdSetFragmentShadingRateKHR`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rate {
    pub width: u32,
    pub height: u32,
    pub ops: [VkFragmentShadingRateCombinerOpKHR; 2],
}

impl Default for Rate {
    /// A pipeline that does not state a rate shades single pixels and keeps the other rates.
    fn default() -> Rate {
        Rate { width: 1, height: 1, ops: [VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR; 2] }
    }
}

impl Rate {
    pub fn new(size: VkExtent2D, ops: [VkFragmentShadingRateCombinerOpKHR; 2]) -> Rate {
        Rate { width: size.width.max(1), height: size.height.max(1), ops }
    }

    /// The rate of an enumerant of `VK_NV_fragment_shading_rate_enums`: the fragment sizes are the same as the sizes' (the device
    /// clamps them as it does those). The device does not shade a pixel more than once for a rate (`supersampleFragmentShadingRates`)
    /// nor leaves one unshaded (`noInvocationFragmentShadingRates`), which are the rates of the enumerants left: they are 1x1.
    pub fn of_enum(rate: VkFragmentShadingRateNV, ops: [VkFragmentShadingRateCombinerOpKHR; 2]) -> Rate {
        let (width, height) = match rate {
            VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_1X2_PIXELS_NV => (1, 2),
            VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_2X1_PIXELS_NV => (2, 1),
            VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_2X2_PIXELS_NV => (2, 2),
            VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_2X4_PIXELS_NV => (2, 4),
            VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_4X2_PIXELS_NV => (4, 2),
            VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_4X4_PIXELS_NV => (4, 4),
            _ => (1, 1),
        };
        Rate { width, height, ops }
    }
}

/// A fragment size on the device: a power of two a side, and no more than twice the other (so it has a log2 each).
const MAX_LOG2: u32 = 1;

/// The most samples of a fragment (its pixels times the samples of an image) that the device shades at a rate beyond 1x1
/// (`maxFragmentShadingRateCoverageSamples`): the 32 bits of the one word of `gl_SampleMaskIn` that shaders of an application read
/// (the mask of a fragment of 2x2 pixels at 16 samples has 64 bits, and the words of `vk_shader::SAMPLE_MASK_WORDS` that the shaders
/// have serve the images of 32 and 64 samples, which are shaded per pixel).
pub const COVERAGE_SAMPLES: u32 = 32;

/// The largest sample count of an image whose fragments the device shades at a rate beyond 1x1
/// (`maxFragmentShadingRateRasterizationSamples`): the one at which the mask of a fragment of 2x1 pixels fills the word.
pub const RASTERIZATION_SAMPLES: u32 = 16;

const _: () = assert!(COVERAGE_SAMPLES >= 2 * RASTERIZATION_SAMPLES);
const _: () = assert!(COVERAGE_SAMPLES <= 32 * vk_shader::SAMPLE_MASK_WORDS);

/// The sample counts (flags) of a fragment of `width` by `height` pixels that the device shades: those of the framebuffer that
/// the mask of the fragment's samples (a bit each) fits in a shader's words for.
fn coarse_counts(width: u32, height: u32, framebuffer: VkSampleCountFlags) -> VkSampleCountFlags {
    (0..=RASTERIZATION_SAMPLES.ilog2()).map(|log| 1u32 << log).filter(|&count| width * height * count <= COVERAGE_SAMPLES).fold(0, |flags, count| flags | count) & framebuffer
}

/// The rates the device offers for `vkGetPhysicalDeviceFragmentShadingRatesKHR`, widest first (then tallest first). A
/// device without subgroups offers none beyond 1x1, which every sample count has (the specification wants all the bits).
pub fn rates(pd: &PhysicalDevice) -> Vec<VkPhysicalDeviceFragmentShadingRateKHR> {
    let one = |size: VkExtent2D, counts: VkSampleCountFlags| VkPhysicalDeviceFragmentShadingRateKHR {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR,
        pNext: std::ptr::null_mut(),
        sampleCounts: counts,
        fragmentSize: size,
    };
    let size = |width, height| VkExtent2D { width, height };
    let all = pd.limits.framebufferColorSampleCounts & pd.limits.framebufferDepthSampleCounts & pd.limits.framebufferStencilSampleCounts;
    vec![
        one(size(2, 2), coarse_counts(2, 2, all)),
        one(size(2, 1), coarse_counts(2, 1, all)),
        one(size(1, 2), coarse_counts(1, 2, all)),
        one(size(1, 1), !0),
    ]
}

/// `VkPhysicalDeviceFragmentShadingRatePropertiesKHR`.
pub fn properties(v: &mut VkPhysicalDeviceFragmentShadingRatePropertiesKHR) {
    v.minFragmentShadingRateAttachmentTexelSize = VkExtent2D { width: 8, height: 8 };
    v.maxFragmentShadingRateAttachmentTexelSize = VkExtent2D { width: 32, height: 32 };
    v.maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 4;
    // (The primitive rate travels with the primitive to the viewport the draw is repeated for, and the shading rate attachment is read
    // at the layer the draw renders to: `Exec::bind_rate_attachment`.)
    v.primitiveFragmentShadingRateWithMultipleViewports = 1;
    v.layeredShadingRateAttachments = 1;
    v.fragmentShadingRateNonTrivialCombinerOps = 1;
    v.maxFragmentSize = VkExtent2D { width: 2, height: 2 };
    v.maxFragmentSizeAspectRatio = 2;
    // (The rates beyond 1x1 are listed for the sample counts whose fragments have a mask the words of a shader hold: `coarse_counts`.)
    v.maxFragmentShadingRateCoverageSamples = COVERAGE_SAMPLES;
    v.maxFragmentShadingRateRasterizationSamples = RASTERIZATION_SAMPLES;
    // A shader that writes the depth or the stencil, or runs per sample, is shaded per pixel (the rate is 1x1). The pipeline's sample mask
    // leaves the passes of the samples it clears undrawn, whatever the fragments are; the sample mask a shader reads or writes is that of
    // the samples of the pixels of its fragment.
    v.fragmentShadingRateWithShaderDepthStencilWrites = 0;
    v.fragmentShadingRateWithSampleMask = 1;
    v.fragmentShadingRateWithShaderSampleMask = 1;
    v.fragmentShadingRateWithConservativeRasterization = 1;
    // (A shader with a critical section is drawn one primitive at a time, whatever the rate.)
    v.fragmentShadingRateWithFragmentShaderInterlock = 1;
    v.fragmentShadingRateWithCustomSampleLocations = 0;
    v.fragmentShadingRateStrictMultiplyCombiner = 1;
}

/// The smallest and the largest region of the framebuffer (a side, in pixels) a texel of a fragment density map may cover
/// (`minFragmentDensityTexelSize`, `maxFragmentDensityTexelSize`). A quad of 2x2 pixels is never cut by a region, so the pixels
/// of a fragment are of one.
pub const DENSITY_TEXEL_MIN: u32 = 2;
pub const DENSITY_TEXEL_MAX: u32 = 128;

/// The base-2 logarithms of the width and the height of the regions of a `framebuffer`-sized target that a fragment density map of
/// `map` texels covers a texel of: the framebuffer's size over the map's, rounded down and then up to a power of two, and
/// clamped to what the device reports.
pub fn density_region(framebuffer: (u32, u32), map: (u32, u32)) -> (u32, u32) {
    let side = |fb: u32, m: u32| (fb / m.max(1)).max(1).next_power_of_two().clamp(DENSITY_TEXEL_MIN, DENSITY_TEXEL_MAX).ilog2();
    (side(framebuffer.0, map.0), side(framebuffer.1, map.1))
}

/// The four words of the state buffer's block `vk_shader::FDM_OFFSET` for a draw with a fragment density map (`region`: see
/// [`density_region`]; `offset`: where the map is shifted to, in pixels) whose fragments may have `invocations` invocations.
pub fn density_words(region: (u32, u32), offset: (i32, i32), invocations: u32) -> [u32; 4] {
    [vk_shader::FDM_ON | (region.0 << vk_shader::FDM_SHIFT) | (region.1 << (vk_shader::FDM_SHIFT + 4)), offset.0 as u32, offset.1 as u32, invocations]
}

/// The four words of the state buffer's block `vk_shader::FSR_OFFSET` for a draw with the pipeline rate `rate`, the shading
/// rate attachment of the texel size `attachment` (if any), into an image of `samples` samples; `density`: the draw has a
/// fragment density map (of a single-sampled image only: a multisampled one is shaded per pixel). All zero: the draw is shaded
/// per pixel (the rate cannot be coarse).
pub fn words(rate: Rate, attachment: Option<(u32, u32)>, samples: u32, density: bool) -> [u32; 4] {
    let log2 = |v: u32| v.max(1).ilog2().min(MAX_LOG2);
    // Combiner operations that can raise a rate above the pipeline's rate pass the other rates through.
    let passes = |op: VkFragmentShadingRateCombinerOpKHR| op != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR && op != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR;
    let coarse = (density && samples <= 1) || rate.width > 1 || rate.height > 1 || passes(rate.ops[0]) || (attachment.is_some() && passes(rate.ops[1]));
    if samples > RASTERIZATION_SAMPLES || !coarse {
        return [0; 4];
    }
    let (w, h) = (log2(rate.width), log2(rate.height));
    let mut word = vk_shader::FSR_ON
        | (((w << 2) | h) << vk_shader::FSR_PIPELINE_SHIFT)
        | ((rate.ops[0] as u32 & 7) << vk_shader::FSR_COMBINER0_SHIFT)
        | ((rate.ops[1] as u32 & 7) << vk_shader::FSR_COMBINER1_SHIFT)
        | (MAX_LOG2 << vk_shader::FSR_MAX_SHIFT)
        | (MAX_LOG2 << (vk_shader::FSR_MAX_SHIFT + 2));
    // (The rate of 2x2 pixels is listed for the sample counts whose fragments fit the word: a fragment of a rate that is not listed for
    // the samples is shaded at the largest one that is, of the area it has left.)
    if (1 << MAX_LOG2) * (1 << MAX_LOG2) * samples > COVERAGE_SAMPLES {
        word |= vk_shader::FSR_NO_2X2;
    }
    let mut texel = 0;
    if let Some((tw, th)) = attachment {
        word |= vk_shader::FSR_ATTACHMENT;
        texel = tw.max(1) | (th.max(1) << 16);
    }
    [word, texel, 0, 0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rate(w: u32, h: u32, a: VkFragmentShadingRateCombinerOpKHR, b: VkFragmentShadingRateCombinerOpKHR) -> Rate {
        Rate::new(VkExtent2D { width: w, height: h }, [a, b])
    }

    #[test]
    fn the_enumerants_of_the_nv_extension_are_fragment_sizes() {
        let size = |r| {
            let r = Rate::of_enum(r, [VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR; 2]);
            (r.width, r.height)
        };
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_PIXEL_NV), (1, 1));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_1X2_PIXELS_NV), (1, 2));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_2X1_PIXELS_NV), (2, 1));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_2X2_PIXELS_NV), (2, 2));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_4X2_PIXELS_NV), (4, 2));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_2X4_PIXELS_NV), (2, 4));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_1_INVOCATION_PER_4X4_PIXELS_NV), (4, 4));
        // The rates of several invocations a pixel and of none are not the device's (its features say so): a pixel is shaded once.
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_4_INVOCATIONS_PER_PIXEL_NV), (1, 1));
        assert_eq!(size(VK_FRAGMENT_SHADING_RATE_NO_INVOCATIONS_NV), (1, 1));
    }

    const KEEP: VkFragmentShadingRateCombinerOpKHR = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    const REPLACE: VkFragmentShadingRateCombinerOpKHR = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR;
    const MIN: VkFragmentShadingRateCombinerOpKHR = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR;

    #[test]
    fn a_draw_that_cannot_be_coarse_is_shaded_per_pixel() {
        assert_eq!(words(Rate::default(), None, 1, false), [0; 4]);
        assert_eq!(words(rate(1, 1, MIN, MIN), Some((8, 8)), 1, false), [0; 4]);
        // (An attachment only matters to a pipeline that combines with it.)
        assert_eq!(words(rate(1, 1, KEEP, REPLACE), None, 1, false), [0; 4]);
        assert_ne!(words(rate(1, 1, KEEP, REPLACE), Some((8, 8)), 1, false)[0] & vk_shader::FSR_ON, 0);
    }

    #[test]
    fn a_primitive_rate_can_make_a_pipeline_coarse() {
        assert_eq!(words(rate(1, 1, REPLACE, KEEP), None, 1, false)[0] & vk_shader::FSR_ON, 1);
    }

    #[test]
    fn a_multisampled_image_is_shaded_in_fragments_of_several_pixels() {
        let w = words(rate(2, 2, KEEP, KEEP), None, 4, false);
        assert_eq!(w[0] & vk_shader::FSR_ON, 1);
        assert_eq!((w[0] >> vk_shader::FSR_PIPELINE_SHIFT) & 15, (1 << 2) | 1);
        // (Up to the samples whose fragment of four pixels has a mask of the word a shader reads; more of them make the rate 2x1.)
        for samples in [8, 16] {
            assert_eq!(words(rate(2, 2, KEEP, KEEP), None, samples, false)[0] & vk_shader::FSR_ON, 1);
        }
        assert_eq!(words(rate(2, 2, KEEP, KEEP), None, 8, false)[0] & vk_shader::FSR_NO_2X2, 0);
        assert_eq!(words(rate(2, 2, KEEP, KEEP), None, 16, false)[0] & vk_shader::FSR_NO_2X2, vk_shader::FSR_NO_2X2);
        assert_eq!(words(rate(2, 1, KEEP, KEEP), None, 16, false)[0] & vk_shader::FSR_ON, 1);
        // (An image of more samples than the device lists any rate beyond 1x1 for is shaded per pixel.)
        for samples in [32, 64] {
            assert_eq!(words(rate(2, 2, KEEP, KEEP), None, samples, false), [0; 4]);
        }
    }

    #[test]
    fn the_samples_a_rate_is_listed_for_are_those_whose_fragment_mask_fits_the_word() {
        let all = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT | VK_SAMPLE_COUNT_16_BIT | VK_SAMPLE_COUNT_32_BIT | VK_SAMPLE_COUNT_64_BIT;
        let upto = |count: VkSampleCountFlags| (count << 1) - 1;
        assert_eq!(coarse_counts(2, 2, all), upto(VK_SAMPLE_COUNT_8_BIT));
        assert_eq!(coarse_counts(2, 1, all), upto(VK_SAMPLE_COUNT_16_BIT));
        assert_eq!(coarse_counts(1, 2, all), upto(VK_SAMPLE_COUNT_16_BIT));
        // (Only the counts of the framebuffer.)
        assert_eq!(coarse_counts(2, 2, VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT), VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT);
        assert_eq!(coarse_counts(2, 2, VK_SAMPLE_COUNT_16_BIT), 0);
        assert_eq!(coarse_counts(2, 1, VK_SAMPLE_COUNT_16_BIT), VK_SAMPLE_COUNT_16_BIT);
        assert_eq!(coarse_counts(2, 2, 0), 0);
    }

    #[test]
    fn the_words_tell_the_rate_the_combiners_and_the_attachment() {
        let w = words(rate(2, 1, KEEP, REPLACE), Some((16, 8)), 1, false);
        assert_eq!(w[0] & vk_shader::FSR_ON, 1);
        assert_eq!((w[0] >> vk_shader::FSR_PIPELINE_SHIFT) & 15, (1 << 2) | 0);
        assert_eq!((w[0] >> vk_shader::FSR_COMBINER0_SHIFT) & 7, 0);
        assert_eq!((w[0] >> vk_shader::FSR_COMBINER1_SHIFT) & 7, 1);
        assert_ne!(w[0] & vk_shader::FSR_ATTACHMENT, 0);
        assert_eq!((w[0] >> vk_shader::FSR_MAX_SHIFT) & 15, 5);
        assert_eq!(w[1], 16 | (8 << 16));
    }

    #[test]
    fn a_density_map_makes_a_draw_coarse_whatever_the_pipeline_states() {
        assert_eq!(words(Rate::default(), None, 1, false), [0; 4]);
        assert_eq!(words(Rate::default(), None, 1, true)[0] & vk_shader::FSR_ON, 1);
        // (A multisampled image is shaded per pixel, whatever the map says.)
        assert_eq!(words(Rate::default(), None, 4, true), [0; 4]);
    }

    #[test]
    fn the_regions_of_a_density_map_are_the_framebuffer_over_the_map_rounded_up_to_a_power_of_two() {
        // 1024 over 64 texels: 16 pixels. 1000 over 64: 15 rounds to 16. 100 over 64: 1 is raised to the smallest, 2.
        assert_eq!(density_region((1024, 1024), (64, 64)), (4, 4));
        assert_eq!(density_region((1000, 1000), (64, 64)), (4, 4));
        assert_eq!(density_region((100, 600), (64, 3)), (1, 7));
        // (More texels than pixels, a map of one texel, a region past the largest.)
        assert_eq!(density_region((8, 8), (64, 64)), (1, 1));
        assert_eq!(density_region((4096, 4096), (1, 1)), (7, 7));
    }

    #[test]
    fn the_density_words_carry_the_region_the_offset_and_the_invocations() {
        let w = density_words((4, 3), (-2, 6), 4);
        assert_eq!(w[0] & vk_shader::FDM_ON, 1);
        assert_eq!((w[0] >> vk_shader::FDM_SHIFT) & 15, 4);
        assert_eq!((w[0] >> (vk_shader::FDM_SHIFT + 4)) & 15, 3);
        assert_eq!((w[1] as i32, w[2] as i32, w[3]), (-2, 6, 4));
    }

    #[test]
    fn a_size_beyond_the_largest_is_clamped() {
        let w = words(rate(4, 4, KEEP, KEEP), None, 1, false);
        assert_eq!((w[0] >> vk_shader::FSR_PIPELINE_SHIFT) & 15, (1 << 2) | 1);
    }
}
