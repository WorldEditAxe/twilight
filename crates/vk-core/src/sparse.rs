//! Sparse resources (`sparseBinding`, `sparseResidencyBuffer`, `sparseResidencyImage2D`/`3D`, `sparseResidency*Samples`).
//!
//! A sparse buffer or image has its WebGPU buffer or texture from the time it is created: the memory `vkQueueBindSparse`
//! binds to its pages and blocks decides which of them are resident, and holds none of the contents (see
//! [`crate::resource`]). What this module answers is the shape of the resource: the standard block shapes, the blocks of
//! every mip level above the mip tail, the mip tail, and so the size of the opaque range the memory is bound in.
//!
//! The device reports `residencyNonResidentStrict`: what is not bound reads as zero and what is written to it is discarded.
//! A part that is unbound is cleared when the bind removes it; what the GPU writes to a part that is not bound is cleared
//! where the executor already follows the writes (the synchronization points for buffers; the copy, blit, resolve and clear
//! commands for images, and the end of the pass or dispatch that stores to one), so a read that follows a barrier sees zeros.
//! A multisampled sparse image is not cleared (its samples cannot be written by a copy).

use vk_types::*;

use crate::formats::FormatInfo;

/// The bytes of a sparse block, of a page of a sparse buffer, and of the mip tail of a layer: every standard block shape is
/// this many bytes, and it is the granularity memory is bound in.
pub const BLOCK_BYTES: u64 = 65536;

/// `sparseAddressSpaceSize`: the virtual range of all the sparse resources of a device.
pub const ADDRESS_SPACE: u64 = 1 << 40;

/// The standard sparse image block shape (in texels, or blocks of texels for a compressed format) of a texel of `bits`
/// bits for a 3D image, or a 2D one of `samples` samples; `None` for a texel size the standard shapes do not cover.
pub fn standard_block(bits: u32, three_d: bool, samples: u32) -> Option<(u32, u32, u32)> {
    let k = match bits {
        8 => 0,
        16 => 1,
        32 => 2,
        64 => 3,
        128 => 4,
        _ => return None,
    };
    if three_d {
        return (samples == 1).then(|| [(64, 32, 32), (32, 32, 32), (32, 32, 16), (32, 16, 16), (16, 16, 16)][k]);
    }
    let (w, h) = match samples {
        1 => [(256, 256), (256, 128), (128, 128), (128, 64), (64, 64)][k],
        2 => [(128, 256), (128, 128), (64, 128), (64, 64), (32, 64)][k],
        4 => [(128, 128), (128, 64), (64, 64), (64, 32), (32, 32)][k],
        8 => [(64, 128), (64, 64), (32, 64), (32, 32), (16, 32)][k],
        16 => [(64, 64), (64, 32), (32, 32), (32, 16), (16, 16)][k],
        _ => return None,
    };
    Some((w, h, 1))
}

/// The sparse layout of one aspect of an image.
#[derive(Clone, Copy, Debug)]
pub struct AspectLayout {
    pub aspect: VkImageAspectFlags,
    /// The block shape in texels.
    pub granularity: VkExtent3D,
    /// The first mip level in the mip tail (the level count when no level is).
    pub mip_tail_first_lod: u32,
    /// Bytes of the mip tail of a layer, and where the first layer's is in the opaque range (the next layer's follows at
    /// `mip_tail_size`).
    pub mip_tail_size: u64,
    pub mip_tail_offset: u64,
    /// Where the aspect starts in the opaque range, and the bytes of one layer's blocks above the tail.
    pub offset: u64,
    pub layer_bytes: u64,
}

impl AspectLayout {
    pub fn format_properties(&self) -> VkSparseImageFormatProperties {
        VkSparseImageFormatProperties { aspectMask: self.aspect, imageGranularity: self.granularity, flags: 0 }
    }

    pub fn requirements(&self) -> VkSparseImageMemoryRequirements {
        VkSparseImageMemoryRequirements {
            formatProperties: self.format_properties(),
            imageMipTailFirstLod: self.mip_tail_first_lod,
            imageMipTailSize: self.mip_tail_size,
            imageMipTailOffset: if self.mip_tail_size == 0 { 0 } else { self.mip_tail_offset },
            // (Every layer has a mip tail of its own, one after the other.)
            imageMipTailStride: self.mip_tail_size,
        }
    }
}

/// The sparse layout of an image: its aspects in the opaque range, one after the other.
#[derive(Clone, Debug)]
pub struct Layout {
    pub aspects: Vec<AspectLayout>,
    /// Bytes of the opaque range (what `vkGetImageMemoryRequirements` reports).
    pub size: u64,
}

/// The aspects a sparse image of `info` is made of, each with its own block shape.
fn aspects_of(info: &FormatInfo) -> Vec<VkImageAspectFlags> {
    let all = info.aspects();
    [VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT].into_iter().filter(|a| all & a != 0).collect()
}

/// `vkGetPhysicalDeviceSparseImageFormatProperties`: the block shape of each aspect of images of the format, type and
/// sample count (empty: no such sparse image).
pub fn format_properties(info: &FormatInfo, image_type: VkImageType, samples: u32) -> Vec<VkSparseImageFormatProperties> {
    if let Some(p) = info.planar {
        // (Each plane is an image of its own, with the block shape of its format.)
        return if image_type != VK_IMAGE_TYPE_2D || samples != 1 || p.is_packed() {
            Vec::new()
        } else {
            plane_layouts(info, VkExtent3D { width: 1, height: 1, depth: 1 }, 1, 1).map_or_else(Vec::new, |planes| planes.iter().map(|l| l.requirements().formatProperties).collect())
        };
    }
    aspects_of(info)
        .into_iter()
        .filter_map(|aspect| granularity(info, aspect, image_type, samples).map(|g| VkSparseImageFormatProperties { aspectMask: aspect, imageGranularity: g, flags: 0 }))
        .collect()
}

/// The block shape of `aspect` of a format in an image of `image_type` and `samples`.
pub fn granularity(info: &FormatInfo, aspect: VkImageAspectFlags, image_type: VkImageType, samples: u32) -> Option<VkExtent3D> {
    // (Multi-planar formats are not sparse here: their planes are images of their own.)
    if info.planar.is_some() || image_type == VK_IMAGE_TYPE_1D {
        return None;
    }
    let bits = info.aspect_bytes(aspect) * 8;
    let (w, h, d) = standard_block(bits, image_type == VK_IMAGE_TYPE_3D, samples)?;
    let (bw, bh, bd) = info.block_dim3();
    Some(VkExtent3D { width: w * bw, height: h * bh, depth: d * bd })
}

/// Whether an image of `info` and `ty` can be created with the sparse bits of `flags`.
pub fn image_flags_supported(info: &FormatInfo, ty: VkImageType, linear: bool, flags: VkImageCreateFlags) -> bool {
    let sparse = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    if flags & sparse == 0 {
        return true;
    }
    // (Residency and aliasing build on binding; no block of a linear image is bound on its own.)
    if flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT == 0 || linear {
        return false;
    }
    if let Some(p) = info.planar {
        // (A plane is an image of its own, bound in blocks like any other. The packed 4:2:2 formats count their texels in pixels and in
        // pairs of them, so they are only bound as a whole.)
        return ty == VK_IMAGE_TYPE_2D && !(p.is_packed() && flags & (VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT) != 0);
    }
    flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT == 0 || aspects_of(info).into_iter().all(|a| granularity(info, a, ty, 1).is_some())
}

/// The sparse layout of an image. `None` when the format has no sparse block shape (the image can still be sparse bound as
/// a whole, see [`crate::resource::Image::requirements`]).
pub fn layout(info: &FormatInfo, image_type: VkImageType, extent: VkExtent3D, mip_levels: u32, layers: u32, samples: u32) -> Option<Layout> {
    let mut aspects = Vec::new();
    let mut offset = 0u64;
    for aspect in aspects_of(info) {
        let g = granularity(info, aspect, image_type, samples)?;
        let level = |l: u32| ((extent.width >> l).max(1), (extent.height >> l).max(1), if image_type == VK_IMAGE_TYPE_3D { (extent.depth >> l).max(1) } else { 1 });
        // The levels with a dimension smaller than the block are in the mip tail.
        let first_tail = (0..mip_levels).find(|&l| {
            let (w, h, d) = level(l);
            w < g.width || h < g.height || d < g.depth
        });
        let tail_from = first_tail.unwrap_or(mip_levels);
        let blocks: u64 = (0..tail_from)
            .map(|l| {
                let (w, h, d) = level(l);
                u64::from(w.div_ceil(g.width)) * u64::from(h.div_ceil(g.height)) * u64::from(d.div_ceil(g.depth))
            })
            .sum();
        let layer_bytes = blocks * BLOCK_BYTES;
        let layers = if image_type == VK_IMAGE_TYPE_3D { 1 } else { u64::from(layers) };
        // The tail holds the rest of the levels of a layer, and is at least one block.
        let tail_bytes: u64 = (tail_from..mip_levels)
            .map(|l| {
                let (w, h, d) = level(l);
                let (bw, bh, bd) = info.block_dim3();
                u64::from(w.div_ceil(bw)) * u64::from(h.div_ceil(bh)) * u64::from(d.div_ceil(bd)) * u64::from(info.aspect_bytes(aspect))
            })
            .sum();
        let tail = if first_tail.is_some() { tail_bytes.next_multiple_of(BLOCK_BYTES).max(BLOCK_BYTES) } else { 0 };
        aspects.push(AspectLayout {
            aspect,
            granularity: g,
            mip_tail_first_lod: tail_from,
            mip_tail_size: tail,
            mip_tail_offset: offset + layers * layer_bytes,
            offset,
            layer_bytes,
        });
        offset += layers * (layer_bytes + tail);
    }
    Some(Layout { aspects, size: offset.max(BLOCK_BYTES) })
}

/// The sparse layout of one plane of a multi-planar image, and where the plane starts in the opaque range of the image.
#[derive(Clone, Debug)]
pub struct PlaneLayout {
    /// The aspect the plane's requirements are listed under (the plane bit; the color bit for the one plane of a packed 4:2:2 format).
    pub aspect: VkImageAspectFlags,
    pub layout: Layout,
    pub offset: u64,
}

impl PlaneLayout {
    /// The requirements of the plane: its block shape and mip tail, the tail's offset counted from the start of the image's range.
    pub fn requirements(&self) -> VkSparseImageMemoryRequirements {
        let r = self.layout.aspects[0].requirements();
        VkSparseImageMemoryRequirements {
            formatProperties: VkSparseImageFormatProperties { aspectMask: self.aspect, ..r.formatProperties },
            imageMipTailOffset: if r.imageMipTailSize == 0 { 0 } else { r.imageMipTailOffset + self.offset },
            ..r
        }
    }
}

/// The sparse layouts of the planes of an image of a multi-planar format (`None` for any other format, or one whose plane has no block
/// shape). A plane is an image of its own: a 2D image of the plane's format and extent. The planes follow one another in the opaque range.
pub fn plane_layouts(info: &FormatInfo, extent: VkExtent3D, mip_levels: u32, layers: u32) -> Option<Vec<PlaneLayout>> {
    let p = info.planar?;
    let mut out = Vec::new();
    let mut offset = 0;
    for i in 0..p.plane_count() {
        let plane = crate::formats::format_info(p.plane_format(i))?;
        let (width, height) = p.plane_extent(i, extent.width, extent.height);
        let layout = layout(&plane, VK_IMAGE_TYPE_2D, VkExtent3D { width, height, depth: 1 }, mip_levels, layers, 1)?;
        let size = layout.size;
        out.push(PlaneLayout { aspect: if p.is_packed() { VK_IMAGE_ASPECT_COLOR_BIT } else { crate::ycbcr::Planar::plane_aspect(i) }, layout, offset });
        offset += size;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::format_info;

    fn extent(w: u32, h: u32, d: u32) -> VkExtent3D {
        VkExtent3D { width: w, height: h, depth: d }
    }

    #[test]
    fn standard_shapes_are_one_block_of_bytes() {
        for bits in [8, 16, 32, 64, 128] {
            for samples in [1, 2, 4, 8, 16] {
                let (w, h, d) = standard_block(bits, false, samples).unwrap();
                assert_eq!(u64::from(w * h * d) * u64::from(bits / 8) * u64::from(samples), BLOCK_BYTES, "{bits} bits, {samples} samples");
            }
            let (w, h, d) = standard_block(bits, true, 1).unwrap();
            assert_eq!(u64::from(w * h * d) * u64::from(bits / 8), BLOCK_BYTES);
        }
        assert!(standard_block(24, false, 1).is_none());
        assert!(standard_block(32, true, 4).is_none());
    }

    #[test]
    fn levels_below_the_block_are_the_mip_tail() {
        // 512x256, 8 bits: 256x256 blocks. Level 0 is 2 blocks, level 1 (256x128) is smaller than a block.
        let info = format_info(VK_FORMAT_R8_UNORM).unwrap();
        let l = layout(&info, VK_IMAGE_TYPE_2D, extent(512, 256, 1), 4, 3, 1).unwrap();
        let a = l.aspects[0];
        assert_eq!((a.granularity.width, a.granularity.height, a.granularity.depth), (256, 256, 1));
        assert_eq!(a.mip_tail_first_lod, 1);
        assert_eq!(a.layer_bytes, 2 * BLOCK_BYTES);
        // Three layers of two blocks, then a tail of one block for each layer.
        assert_eq!(a.mip_tail_offset, 3 * 2 * BLOCK_BYTES);
        assert_eq!(l.size, 3 * (2 + 1) * BLOCK_BYTES);
    }

    #[test]
    fn an_image_that_stays_above_the_block_has_no_tail() {
        let info = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        let l = layout(&info, VK_IMAGE_TYPE_2D, extent(256, 256, 1), 1, 1, 1).unwrap();
        // 128x128 blocks: 2x2 of level 0.
        assert_eq!(l.aspects[0].mip_tail_first_lod, 1);
        assert_eq!(l.aspects[0].mip_tail_size, 0);
        assert_eq!(l.size, 4 * BLOCK_BYTES);
        assert_eq!(l.aspects[0].requirements().imageMipTailOffset, 0);
    }

    #[test]
    fn an_edge_block_counts_whole() {
        let info = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        let l = layout(&info, VK_IMAGE_TYPE_2D, extent(129, 128, 1), 1, 1, 1).unwrap();
        assert_eq!(l.aspects[0].layer_bytes, 2 * BLOCK_BYTES);
    }

    #[test]
    fn depth_and_stencil_have_a_shape_of_their_own() {
        let info = format_info(VK_FORMAT_D32_SFLOAT_S8_UINT).unwrap();
        let l = layout(&info, VK_IMAGE_TYPE_2D, extent(256, 256, 1), 1, 1, 1).unwrap();
        assert_eq!(l.aspects.len(), 2);
        assert_eq!((l.aspects[0].aspect, l.aspects[1].aspect), (VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT));
        assert_eq!(l.aspects[0].granularity.width, 128);
        assert_eq!(l.aspects[1].granularity.width, 256);
        assert_eq!(l.aspects[1].offset, l.aspects[0].layer_bytes);
    }

    #[test]
    fn a_compressed_shape_counts_blocks_of_texels() {
        // BC1: 64 bits a 4x4 block, so 128x64 blocks of 4x4 texels.
        let info = format_info(VK_FORMAT_BC1_RGB_UNORM_BLOCK).unwrap();
        let g = granularity(&info, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_TYPE_2D, 1).unwrap();
        assert_eq!((g.width, g.height, g.depth), (512, 256, 1));
    }

    #[test]
    fn the_planes_of_a_multi_planar_format_have_a_block_shape_each() {
        let info = format_info(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM).unwrap();
        let shapes: Vec<_> = format_properties(&info, VK_IMAGE_TYPE_2D, 1).iter().map(|p| (p.aspectMask, p.imageGranularity.width, p.imageGranularity.height)).collect();
        // (A byte per texel in the first plane, two in the second.)
        assert_eq!(shapes, vec![(VK_IMAGE_ASPECT_PLANE_0_BIT, 256, 256), (VK_IMAGE_ASPECT_PLANE_1_BIT, 256, 128)]);
        assert!(format_properties(&info, VK_IMAGE_TYPE_2D, 4).is_empty());
        assert!(format_properties(&info, VK_IMAGE_TYPE_3D, 1).is_empty());
        let both = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
        assert!(image_flags_supported(&info, VK_IMAGE_TYPE_2D, false, both));
        assert!(!image_flags_supported(&info, VK_IMAGE_TYPE_3D, false, both));
        // The packed 4:2:2 formats are bound as a whole.
        let packed = format_info(VK_FORMAT_G8B8G8R8_422_UNORM).unwrap();
        assert!(format_properties(&packed, VK_IMAGE_TYPE_2D, 1).is_empty());
        assert!(image_flags_supported(&packed, VK_IMAGE_TYPE_2D, false, VK_IMAGE_CREATE_SPARSE_BINDING_BIT));
        assert!(!image_flags_supported(&packed, VK_IMAGE_TYPE_2D, false, both));
    }

    #[test]
    fn the_planes_follow_one_another_in_the_opaque_range() {
        let info = format_info(VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM).unwrap();
        let planes = plane_layouts(&info, extent(512, 512, 1), 3, 1).unwrap();
        let sizes: Vec<u64> = planes.iter().map(|p| p.layout.size).collect();
        assert_eq!(planes.iter().map(|p| p.aspect).collect::<Vec<_>>(), vec![VK_IMAGE_ASPECT_PLANE_0_BIT, VK_IMAGE_ASPECT_PLANE_1_BIT, VK_IMAGE_ASPECT_PLANE_2_BIT]);
        assert_eq!(planes.iter().map(|p| p.offset).collect::<Vec<_>>(), vec![0, sizes[0], sizes[0] + sizes[1]]);
        // The mip tail of a plane is counted from the start of the image.
        let r = planes[1].requirements();
        assert_eq!(r.formatProperties.aspectMask, VK_IMAGE_ASPECT_PLANE_1_BIT);
        assert_eq!(r.imageMipTailOffset, planes[1].layout.aspects[0].mip_tail_offset + sizes[0]);
        // A packed format is one plane under the color aspect.
        let packed = format_info(VK_FORMAT_G8B8G8R8_422_UNORM).unwrap();
        let one = plane_layouts(&packed, extent(256, 256, 1), 1, 1).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].aspect, VK_IMAGE_ASPECT_COLOR_BIT);
        assert!(plane_layouts(&format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap(), extent(8, 8, 1), 1, 1).is_none());
    }

    #[test]
    fn a_volume_has_blocks_in_depth() {
        let info = format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap();
        let l = layout(&info, VK_IMAGE_TYPE_3D, extent(64, 64, 32), 1, 1, 1).unwrap();
        // 32x32x16: 2x2x2 blocks.
        assert_eq!(l.aspects[0].layer_bytes, 8 * BLOCK_BYTES);
    }
}
