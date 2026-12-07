//! Y'CbCr formats: the multi-planar formats and the packed 4:2:2 ones (`VK_KHR_sampler_ycbcr_conversion`).
//!
//! WebGPU has no such formats, so an image of one is a parent [`Image`](crate::resource::Image) that owns one image per
//! plane, each of a single-plane color format of the plane's texel size (the format Vulkan calls plane-compatible): a
//! 3-plane 4:2:0 image of 8 bits is an `R8` image of the full size and two `R8` images of half the width and height; a
//! packed 4:2:2 image is one `R8G8B8A8` image of half the width, a texel of which holds two pixels (G0 B G1 R). The
//! commands that name a plane in their aspect mask run on the plane image; sampling reads the planes through the
//! conversion of the sampler (see [`Conversion`]).

use vk_types::*;

/// How the planes of a format hold the components.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Layout {
    /// `G`, `B` and `R` each in a plane of one component.
    Planes3,
    /// `G` in the first plane, `B` and `R` interleaved in the second.
    Planes2,
    /// One plane of texels `G0 B G1 R` (two pixels each).
    Gbgr,
    /// One plane of texels `B G0 R G1` (two pixels each).
    Bgrg,
}

/// A multi-planar or packed 4:2:2 format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Planar {
    pub vk: VkFormat,
    /// Significant bits of a component (8, 10, 12, 16); the 10 and 12 bit formats keep them in the high bits of 16.
    pub bits: u32,
    pub layout: Layout,
    /// log2 of the horizontal and vertical subsampling of the chroma planes.
    pub sx: u32,
    pub sy: u32,
}

const fn p(vk: VkFormat, bits: u32, layout: Layout, sx: u32, sy: u32) -> Planar {
    Planar { vk, bits, layout, sx, sy }
}

/// The planar description of `f`, if it is a multi-planar or packed 4:2:2 format.
pub fn planar(f: VkFormat) -> Option<Planar> {
    use Layout::*;
    Some(match f {
        VK_FORMAT_G8B8G8R8_422_UNORM => p(f, 8, Gbgr, 1, 0),
        VK_FORMAT_B8G8R8G8_422_UNORM => p(f, 8, Bgrg, 1, 0),
        VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM => p(f, 8, Planes3, 1, 1),
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM => p(f, 8, Planes2, 1, 1),
        VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM => p(f, 8, Planes3, 1, 0),
        VK_FORMAT_G8_B8R8_2PLANE_422_UNORM => p(f, 8, Planes2, 1, 0),
        VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM => p(f, 8, Planes3, 0, 0),
        VK_FORMAT_G8_B8R8_2PLANE_444_UNORM => p(f, 8, Planes2, 0, 0),
        VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16 => p(f, 10, Gbgr, 1, 0),
        VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16 => p(f, 10, Bgrg, 1, 0),
        VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16 => p(f, 10, Planes3, 1, 1),
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 => p(f, 10, Planes2, 1, 1),
        VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16 => p(f, 10, Planes3, 1, 0),
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16 => p(f, 10, Planes2, 1, 0),
        VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16 => p(f, 10, Planes3, 0, 0),
        VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16 => p(f, 10, Planes2, 0, 0),
        VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16 => p(f, 12, Gbgr, 1, 0),
        VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16 => p(f, 12, Bgrg, 1, 0),
        VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16 => p(f, 12, Planes3, 1, 1),
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16 => p(f, 12, Planes2, 1, 1),
        VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16 => p(f, 12, Planes3, 1, 0),
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16 => p(f, 12, Planes2, 1, 0),
        VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16 => p(f, 12, Planes3, 0, 0),
        VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16 => p(f, 12, Planes2, 0, 0),
        VK_FORMAT_G16B16G16R16_422_UNORM => p(f, 16, Gbgr, 1, 0),
        VK_FORMAT_B16G16R16G16_422_UNORM => p(f, 16, Bgrg, 1, 0),
        VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM => p(f, 16, Planes3, 1, 1),
        VK_FORMAT_G16_B16R16_2PLANE_420_UNORM => p(f, 16, Planes2, 1, 1),
        VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM => p(f, 16, Planes3, 1, 0),
        VK_FORMAT_G16_B16R16_2PLANE_422_UNORM => p(f, 16, Planes2, 1, 0),
        VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM => p(f, 16, Planes3, 0, 0),
        VK_FORMAT_G16_B16R16_2PLANE_444_UNORM => p(f, 16, Planes2, 0, 0),
        _ => return None,
    })
}

/// Every planar format, for the tests and for the listing of the formats an image can have.
pub const ALL: [VkFormat; 32] = [
    VK_FORMAT_G8B8G8R8_422_UNORM,
    VK_FORMAT_B8G8R8G8_422_UNORM,
    VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
    VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
    VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM,
    VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
    VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM,
    VK_FORMAT_G8_B8R8_2PLANE_444_UNORM,
    VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16,
    VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16,
    VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16,
    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
    VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16,
    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16,
    VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16,
    VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
    VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16,
    VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16,
    VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16,
    VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16,
    VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16,
    VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16,
    VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16,
    VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
    VK_FORMAT_G16B16G16R16_422_UNORM,
    VK_FORMAT_B16G16R16G16_422_UNORM,
    VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM,
    VK_FORMAT_G16_B16R16_2PLANE_420_UNORM,
    VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM,
    VK_FORMAT_G16_B16R16_2PLANE_422_UNORM,
    VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM,
    VK_FORMAT_G16_B16R16_2PLANE_444_UNORM,
];

/// The single-plane formats with 10 or 12 significant bits in the high bits of 16 (and the 16-bit ones, which they
/// share their textures with): `(format, bits, components)`.
pub fn high_bits(f: VkFormat) -> Option<(u32, u32)> {
    Some(match f {
        VK_FORMAT_R10X6_UNORM_PACK16 => (10, 1),
        VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => (10, 2),
        VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16 => (10, 4),
        VK_FORMAT_R12X4_UNORM_PACK16 => (12, 1),
        VK_FORMAT_R12X4G12X4_UNORM_2PACK16 => (12, 2),
        VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16 => (12, 4),
        _ => return None,
    })
}

impl Planar {
    /// The number of planes of the image (a packed format has one).
    pub fn plane_count(&self) -> u32 {
        match self.layout {
            Layout::Planes3 => 3,
            Layout::Planes2 => 2,
            Layout::Gbgr | Layout::Bgrg => 1,
        }
    }

    /// Whether the format is a packed 4:2:2 one (a texel of its single plane is two pixels).
    pub fn is_packed(&self) -> bool {
        matches!(self.layout, Layout::Gbgr | Layout::Bgrg)
    }

    /// The single-plane format of plane `i`: the one a view of the plane has, and the one the plane image is created with.
    pub fn plane_format(&self, i: u32) -> VkFormat {
        let comps = match (self.layout, i) {
            (Layout::Planes3, _) | (Layout::Planes2, 0) => 1,
            (Layout::Planes2, _) => 2,
            (Layout::Gbgr | Layout::Bgrg, _) => 4,
        };
        match (self.bits, comps) {
            (8, 1) => VK_FORMAT_R8_UNORM,
            (8, 2) => VK_FORMAT_R8G8_UNORM,
            (8, _) => VK_FORMAT_R8G8B8A8_UNORM,
            (10, 1) => VK_FORMAT_R10X6_UNORM_PACK16,
            (10, 2) => VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
            (10, _) => VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16,
            (12, 1) => VK_FORMAT_R12X4_UNORM_PACK16,
            (12, 2) => VK_FORMAT_R12X4G12X4_UNORM_2PACK16,
            (12, _) => VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16,
            (_, 1) => VK_FORMAT_R16_UNORM,
            (_, 2) => VK_FORMAT_R16G16_UNORM,
            (_, _) => VK_FORMAT_R16G16B16A16_UNORM,
        }
    }

    /// log2 of the horizontal and vertical divisor of the size of plane `i` against the size of the image (a packed
    /// format's plane is half the width: its texel is two pixels).
    pub fn plane_shift(&self, i: u32) -> (u32, u32) {
        if i == 0 && !self.is_packed() {
            (0, 0)
        } else {
            (self.sx, self.sy)
        }
    }

    /// The size of plane `i` of an image of `w` x `h` (the sizes round up).
    pub fn plane_extent(&self, i: u32, w: u32, h: u32) -> (u32, u32) {
        let (sx, sy) = self.plane_shift(i);
        (w.div_ceil(1 << sx), h.div_ceil(1 << sy))
    }

    /// The aspect bit of plane `i`.
    pub fn plane_aspect(i: u32) -> VkImageAspectFlags {
        VK_IMAGE_ASPECT_PLANE_0_BIT << i
    }

    /// The plane an aspect mask names (`None` for a mask that is not exactly one plane bit).
    pub fn plane_of_aspect(&self, mask: VkImageAspectFlags) -> Option<u32> {
        (0..self.plane_count()).find(|&i| mask == Self::plane_aspect(i))
    }

    /// The aspects of an image of the format that name its planes.
    pub fn plane_aspects(&self) -> VkImageAspectFlags {
        (0..self.plane_count()).fold(0, |m, i| m | Self::plane_aspect(i))
    }

    /// Where the texel of component `G`, `B`, `R` is: `(plane, channel of the plane's texel)`. A packed format's `G`
    /// has two places (the even and the odd pixel), `[even, odd]`.
    pub fn components(&self) -> [(u32, u32); 3] {
        match self.layout {
            Layout::Planes3 => [(0, 0), (1, 0), (2, 0)],
            Layout::Planes2 => [(0, 0), (1, 0), (1, 1)],
            Layout::Gbgr => [(0, 0), (0, 1), (0, 3)],
            Layout::Bgrg => [(0, 1), (0, 0), (0, 2)],
        }
    }

    /// The channel of the packed texel that holds the `G` of the odd pixel.
    pub fn odd_green(&self) -> u32 {
        match self.layout {
            Layout::Gbgr => 2,
            _ => 3,
        }
    }

    /// The bytes of the whole texel of plane `i` (what a copy moves per texel of the plane).
    pub fn plane_texel_bytes(&self, i: u32) -> u32 {
        let comps = match (self.layout, i) {
            (Layout::Planes3, _) | (Layout::Planes2, 0) => 1,
            (Layout::Planes2, _) => 2,
            _ => 4,
        };
        comps * if self.bits == 8 { 1 } else { 2 }
    }

    /// The multiplier that turns a plane texture's normalized value into the value of the format's own bits: a 10 or 12
    /// bit component sits in the high bits of 16, so the texture's `raw / 65535` is `v10 * 64 / 65535`, not `v10 / 1023`.
    pub fn unorm_scale(&self) -> f32 {
        unorm_scale(self.bits)
    }
}

/// See [`Planar::unorm_scale`].
pub fn unorm_scale(bits: u32) -> f32 {
    match bits {
        10 => 65535.0 / 65472.0,
        12 => 65535.0 / 65520.0,
        _ => 1.0,
    }
}

/// A `VkSamplerYcbcrConversion`: how the samples of a Y'CbCr image become RGB (applied by the shader, see the sampling
/// translation).
#[derive(Clone, Debug)]
pub struct Conversion {
    pub format: VkFormat,
    pub model: VkSamplerYcbcrModelConversion,
    pub range: VkSamplerYcbcrRange,
    pub components: VkComponentMapping,
    pub x_chroma: VkChromaLocation,
    pub y_chroma: VkChromaLocation,
    pub chroma_filter: VkFilter,
    pub explicit_reconstruction: bool,
}

crate::handle::np_handle!(Conversion, VkSamplerYcbcrConversion);

impl Conversion {
    pub fn new(ci: &VkSamplerYcbcrConversionCreateInfo) -> std::sync::Arc<Conversion> {
        std::sync::Arc::new(Conversion {
            format: ci.format,
            model: ci.ycbcrModel,
            range: ci.ycbcrRange,
            components: ci.components,
            x_chroma: ci.xChromaOffset,
            y_chroma: ci.yChromaOffset,
            chroma_filter: ci.chromaFilter,
            explicit_reconstruction: ci.forceExplicitReconstruction != 0,
        })
    }
}

impl Conversion {
    /// The conversion a shader applies to the samples of an image: this one, for a sampler with linear (`linear`) or
    /// nearest filters.
    pub fn shader(&self, linear: bool) -> vk_shader::ycbcr::Conversion {
        use vk_shader::ycbcr as sh;
        let p = planar(self.format);
        let planes = match p.map(|p| p.layout) {
            Some(Layout::Planes3) => sh::Planes::Three,
            Some(Layout::Planes2) => sh::Planes::Two,
            Some(Layout::Gbgr) => sh::Planes::Yuyv,
            Some(Layout::Bgrg) => sh::Planes::Uyvy,
            None => sh::Planes::Single,
        };
        let info = crate::formats::format_info(self.format);
        let (bits, high_bits) = match (p, high_bits(self.format)) {
            (Some(p), _) => (p.bits, matches!(p.bits, 10 | 12)),
            (None, Some((bits, _))) => (bits, true),
            (None, None) => {
                // (The bits of one component of a plain color format.)
                let bytes = info.map_or(1, |i| i.texel_bytes / crate::sampler_state::channels(&i).max(1));
                (8 * bytes.clamp(1, 4), false)
            }
        };
        let model = match self.model {
            VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY => sh::Model::YcbcrIdentity,
            VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709 => sh::Model::Bt709,
            VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601 => sh::Model::Bt601,
            VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020 => sh::Model::Bt2020,
            _ => sh::Model::RgbIdentity,
        };
        let source = |swizzle: VkComponentSwizzle, own: u8| match swizzle {
            VK_COMPONENT_SWIZZLE_ZERO => sh::Source::Zero,
            VK_COMPONENT_SWIZZLE_ONE => sh::Source::One,
            VK_COMPONENT_SWIZZLE_R => sh::Source::Channel(0),
            VK_COMPONENT_SWIZZLE_G => sh::Source::Channel(1),
            VK_COMPONENT_SWIZZLE_B => sh::Source::Channel(2),
            VK_COMPONENT_SWIZZLE_A => sh::Source::Channel(3),
            _ => sh::Source::Channel(own),
        };
        let c = self.components;
        sh::Conversion {
            planes,
            subsampled: p.map_or((false, false), |p| (p.sx > 0, p.sy > 0)),
            model,
            narrow: self.range == VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            bits,
            high_bits,
            // (The formats with 10 or 12 bits that lack an alpha channel: R10X6, R10X6G10X6 and the 12-bit ones.)
            alpha: !matches!(self::high_bits(self.format), Some((_, n)) if n < 4),
            cosited: (self.x_chroma == VK_CHROMA_LOCATION_COSITED_EVEN, self.y_chroma == VK_CHROMA_LOCATION_COSITED_EVEN),
            chroma_linear: self.chroma_filter == VK_FILTER_LINEAR,
            explicit: self.explicit_reconstruction,
            linear,
            components: [source(c.r, 0), source(c.g, 1), source(c.b, 2), source(c.a, 3)],
            arrayed: false,
        }
    }
}

/// The region of a buffer copy that names a plane of a multi-planar image, as a copy of the plane's own image: the extents
/// of a packed 4:2:2 format are in pixels, the plane image's texels are `block` pixels.
pub fn plane_buffer_region(r: &VkBufferImageCopy, block: (u32, u32)) -> VkBufferImageCopy {
    VkBufferImageCopy {
        bufferOffset: r.bufferOffset,
        bufferRowLength: r.bufferRowLength.div_ceil(block.0),
        bufferImageHeight: r.bufferImageHeight.div_ceil(block.1),
        imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, ..r.imageSubresource },
        imageOffset: VkOffset3D { x: r.imageOffset.x / block.0 as i32, y: r.imageOffset.y / block.1 as i32, z: r.imageOffset.z },
        imageExtent: VkExtent3D { width: r.imageExtent.width.div_ceil(block.0), height: r.imageExtent.height.div_ceil(block.1), depth: r.imageExtent.depth },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_planar_format_is_in_the_table_with_a_plane_format() {
        for f in ALL {
            let p = planar(f).unwrap_or_else(|| panic!("{f}"));
            assert_eq!(p.vk, f);
            for i in 0..p.plane_count() {
                assert!(crate::formats::format_info(p.plane_format(i)).is_some(), "{f} plane {i}");
                let bytes = crate::formats::format_info(p.plane_format(i)).unwrap().texel_bytes;
                assert_eq!(bytes, p.plane_texel_bytes(i), "{f} plane {i}");
            }
        }
        assert!(planar(VK_FORMAT_R8G8B8A8_UNORM).is_none());
    }

    #[test]
    fn the_planes_of_a_420_image_are_half_the_size_rounded_up() {
        let p = planar(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM).unwrap();
        assert_eq!((p.plane_count(), p.plane_format(0), p.plane_format(1)), (2, VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM));
        assert_eq!((p.plane_extent(0, 5, 3), p.plane_extent(1, 5, 3)), ((5, 3), (3, 2)));
        let q = planar(VK_FORMAT_G8B8G8R8_422_UNORM).unwrap();
        assert_eq!((q.plane_count(), q.plane_format(0), q.plane_extent(0, 6, 4)), (1, VK_FORMAT_R8G8B8A8_UNORM, (3, 4)));
        let r = planar(VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16).unwrap();
        assert_eq!((r.plane_format(2), r.plane_extent(2, 7, 7)), (VK_FORMAT_R10X6_UNORM_PACK16, (7, 7)));
    }

    #[test]
    fn the_components_of_a_packed_texel_are_where_the_layout_puts_them() {
        assert_eq!(planar(VK_FORMAT_G8B8G8R8_422_UNORM).unwrap().components(), [(0, 0), (0, 1), (0, 3)]);
        let b = planar(VK_FORMAT_B8G8R8G8_422_UNORM).unwrap();
        assert_eq!((b.components(), b.odd_green()), ([(0, 1), (0, 0), (0, 2)], 3));
        assert_eq!(planar(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM).unwrap().components(), [(0, 0), (1, 0), (1, 1)]);
    }

    #[test]
    fn the_high_bits_of_a_16_bit_texture_scale_to_their_own_range() {
        // 1023 << 6 is the largest 10-bit value: it samples as 65472 / 65535 and must read 1.
        assert!((65472.0 / 65535.0 * unorm_scale(10) - 1.0).abs() < 1e-6);
        assert!((65520.0 / 65535.0 * unorm_scale(12) - 1.0).abs() < 1e-6);
        assert_eq!(unorm_scale(8), 1.0);
        assert_eq!(high_bits(VK_FORMAT_R12X4G12X4_UNORM_2PACK16), Some((12, 2)));
    }

    #[test]
    fn a_packed_422_region_is_counted_in_plane_texels() {
        let r = VkBufferImageCopy {
            bufferOffset: 64,
            bufferRowLength: 8,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 1, baseArrayLayer: 2, layerCount: 1 },
            imageOffset: VkOffset3D { x: 2, y: 3, z: 0 },
            imageExtent: VkExtent3D { width: 6, height: 4, depth: 1 },
        };
        let p = plane_buffer_region(&r, (2, 1));
        assert_eq!((p.bufferOffset, p.bufferRowLength, p.bufferImageHeight), (64, 4, 0));
        assert_eq!((p.imageOffset.x, p.imageOffset.y), (1, 3));
        assert_eq!((p.imageExtent.width, p.imageExtent.height), (3, 4));
        assert_eq!((p.imageSubresource.mipLevel, p.imageSubresource.baseArrayLayer), (1, 2));
        // The planes of the other formats are copied in their own texels.
        let q = plane_buffer_region(&r, (1, 1));
        assert_eq!((q.imageOffset.x, q.imageExtent.width, q.bufferRowLength), (2, 6, 8));
    }

    #[test]
    fn multi_planar_formats_can_be_disjoint_and_all_planar_formats_are_copied() {
        let features: gpu::Features = [gpu::Feature::TextureFormatsTier1].into_iter().collect();
        for f in ALL {
            let p = planar(f).unwrap();
            let info = crate::formats::format_info(f).unwrap();
            let optimal = crate::formats::optimal_features(&info, features);
            let linear = crate::formats::linear_features(&info, features);
            for (tiling, feats) in [("optimal", optimal), ("linear", linear)] {
                assert_ne!(feats & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT, 0, "{f} {tiling}");
                assert_eq!(feats & VK_FORMAT_FEATURE_DISJOINT_BIT != 0, p.plane_count() > 1, "{f} {tiling}");
            }
        }
    }

    fn conversion(format: VkFormat) -> Conversion {
        let identity = VkComponentMapping { r: VK_COMPONENT_SWIZZLE_IDENTITY, g: VK_COMPONENT_SWIZZLE_IDENTITY, b: VK_COMPONENT_SWIZZLE_IDENTITY, a: VK_COMPONENT_SWIZZLE_IDENTITY };
        Conversion {
            format,
            model: VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
            range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            components: identity,
            x_chroma: VK_CHROMA_LOCATION_COSITED_EVEN,
            y_chroma: VK_CHROMA_LOCATION_MIDPOINT,
            chroma_filter: VK_FILTER_LINEAR,
            explicit_reconstruction: false,
        }
    }

    #[test]
    fn a_conversion_becomes_the_shaders_conversion() {
        use vk_shader::ycbcr as sh;
        let c = conversion(VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16).shader(false);
        assert_eq!((c.planes, c.subsampled, c.bits, c.high_bits), (sh::Planes::Two, (true, true), 10, true));
        assert_eq!((c.model, c.narrow, c.cosited, c.chroma_linear, c.linear), (sh::Model::Bt709, true, (true, false), true, false));
        assert_eq!(c.components, [sh::Source::Channel(0), sh::Source::Channel(1), sh::Source::Channel(2), sh::Source::Channel(3)]);
        // The packed formats are one texture; the planes of the others are three.
        assert_eq!(conversion(VK_FORMAT_G8B8G8R8_422_UNORM).shader(true).planes, sh::Planes::Yuyv);
        assert_eq!(conversion(VK_FORMAT_B8G8R8G8_422_UNORM).shader(true).planes, sh::Planes::Uyvy);
        let c3 = conversion(VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM).shader(true);
        assert_eq!((c3.planes, c3.subsampled, c3.bits, c3.high_bits, c3.linear), (sh::Planes::Three, (true, false), 8, false, true));
    }

    #[test]
    fn a_plain_color_format_converts_as_one_plane() {
        use vk_shader::ycbcr as sh;
        let mut c = conversion(VK_FORMAT_R8G8B8A8_UNORM);
        c.model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
        let s = c.shader(false);
        assert_eq!((s.planes, s.subsampled, s.bits, s.high_bits, s.model), (sh::Planes::Single, (false, false), 8, false, sh::Model::RgbIdentity));
        assert_eq!(conversion(VK_FORMAT_R16G16B16A16_UNORM).shader(false).bits, 16);
        let high = conversion(VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16).shader(false);
        assert_eq!((high.planes, high.bits, high.high_bits, high.alpha), (sh::Planes::Single, 12, true, true));
        // A format without an alpha channel samples an alpha of 1, which the scale of its bits must not change.
        assert!(!conversion(VK_FORMAT_R10X6_UNORM_PACK16).shader(false).alpha);
        assert!(!conversion(VK_FORMAT_R12X4G12X4_UNORM_2PACK16).shader(false).alpha);
    }

    #[test]
    fn the_components_of_a_conversion_pick_the_sampled_channels() {
        use vk_shader::ycbcr::Source;
        let mut c = conversion(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM);
        c.components = VkComponentMapping { r: VK_COMPONENT_SWIZZLE_B, g: VK_COMPONENT_SWIZZLE_ZERO, b: VK_COMPONENT_SWIZZLE_ONE, a: VK_COMPONENT_SWIZZLE_G };
        assert_eq!(c.shader(false).components, [Source::Channel(2), Source::Zero, Source::One, Source::Channel(1)]);
    }
}
