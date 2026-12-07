//! Tests of the copies between depth/stencil images that WebGPU's own copies cannot make: a part of a subresource (a copy of
//! a depth/stencil texture covers whole subresources), and one aspect of a multisampled image (a layer for each sample).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use gpu::testing::NullAdapter;

    fn image(dev: &Arc<Device>, format: VkFormat, samples: VkSampleCountFlagBits) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 2;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 16, 0), 0), VK_SUCCESS);
        img
    }

    fn copy(offset: i32, size: u32, layers: u32) -> VkImageCopy {
        let sub = VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: layers };
        VkImageCopy {
            srcSubresource: sub,
            srcOffset: VkOffset3D { x: offset, y: 0, z: 0 },
            dstSubresource: sub,
            dstOffset: VkOffset3D { x: offset, y: 0, z: 0 },
            extent: VkExtent3D { width: size, height: size, depth: 1 },
        }
    }

    fn run(dev: &Arc<Device>, src: &Arc<Image>, dst: &Arc<Image>, region: VkImageCopy) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(&[Cmd::CopyImage { src: src.clone(), dst: dst.clone(), regions: vec![region] }]);
        ex.finish();
        stream.flush();
    }

    fn commands(null: &NullAdapter) -> Vec<gpu::Command> {
        null.submitted().iter().flat_map(|l| l.commands.iter().cloned()).collect()
    }

    /// The sizes of the copies from texture to texture.
    fn texture_copies(null: &NullAdapter) -> Vec<(u32, u32, u32)> {
        commands(null)
            .iter()
            .filter_map(|c| match c {
                gpu::Command::CopyTextureToTexture { size, .. } => Some((size.width, size.height, size.depth_or_array_layers)),
                _ => None,
            })
            .collect()
    }

    fn passes(null: &NullAdapter) -> usize {
        commands(null).iter().filter(|c| matches!(c, gpu::Command::BeginRenderPass(_))).count()
    }

    #[test]
    fn a_whole_subresource_of_a_depth_image_is_copied_texture_to_texture() {
        let (dev, null) = crate::testutil::test_device_null();
        let (src, dst) = (image(&dev, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT), image(&dev, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT));
        run(&dev, &src, &dst, copy(0, 4, 2));
        assert_eq!(texture_copies(&null), vec![(4, 4, 2)]);
    }

    #[test]
    fn a_part_of_a_depth_subresource_goes_through_a_buffer_and_is_drawn() {
        let (dev, null) = crate::testutil::test_device_null();
        let (src, dst) = (image(&dev, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT), image(&dev, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT));
        run(&dev, &src, &dst, copy(2, 2, 1));
        assert!(texture_copies(&null).is_empty());
        assert_eq!(passes(&null), 1);
    }

    #[test]
    fn a_part_of_both_aspects_is_copied_an_aspect_at_a_time() {
        let (dev, null) = crate::testutil::test_device_null();
        let (src, dst) = (image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT), image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT));
        let both = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        let mut region = copy(2, 2, 1);
        region.srcSubresource.aspectMask = both;
        region.dstSubresource.aspectMask = both;
        run(&dev, &src, &dst, region);
        assert!(texture_copies(&null).is_empty());
        // (The depth is drawn; the stencil, which no draw writes, is put over a scratch copy of the subresource.)
        assert_eq!(passes(&null), 1);
        assert!(commands(&null).iter().any(|c| matches!(c, gpu::Command::CopyBufferToTexture { .. })));
    }

    #[test]
    fn the_depth_of_a_multisampled_image_is_moved_for_every_sample_of_every_layer() {
        let (dev, null) = crate::testutil::test_device_null();
        let (src, dst) = (image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT), image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT));
        run(&dev, &src, &dst, copy(0, 4, 2));
        // (Two layers of four samples: a pass for each of the eight layers of the texture, written from eight read.)
        assert!(texture_copies(&null).is_empty());
        assert_eq!(passes(&null), 8);
        assert!(commands(&null).iter().any(|c| matches!(c, gpu::Command::Dispatch { z: 8, .. })));
    }
}
