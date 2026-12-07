//! Tests of the float depth images that copies bring out-of-range depths into (`VK_EXT_depth_range_unrestricted`): the image is
//! ranged for the depths the data holds, or for the reach of data whose depths are not known (see [`Exec::range_copied_depths`]).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;

    const EXTENSION: &str = "VK_EXT_depth_range_unrestricted";

    fn image(dev: &Arc<Device>, format: VkFormat) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: 2, height: 2, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 16, 0), 0), VK_SUCCESS);
        img
    }

    /// A host-visible buffer holding the floats `depths`.
    fn buffer(dev: &Arc<Device>, depths: &[f32]) -> Arc<Buffer> {
        let b = Buffer::new(dev, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        let memory = DeviceMemory::new(4096, 1);
        memory.write_shadow(0, &depths.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(b.bind(memory, 0), VK_SUCCESS);
        b
    }

    fn whole(aspect: VkImageAspectFlags) -> VkBufferImageCopy {
        VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: aspect, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: 2, height: 2, depth: 1 },
        }
    }

    fn run(dev: &Arc<Device>, cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    fn upload(dev: &Arc<Device>, depths: &[f32]) -> Arc<Image> {
        let depth = image(dev, VK_FORMAT_D32_SFLOAT);
        let regions = vec![whole(VK_IMAGE_ASPECT_DEPTH_BIT)];
        run(dev, &[Cmd::CopyBufferToImage { src: buffer(dev, depths), dst: depth.clone(), regions }]);
        depth
    }

    /// A view of the depth of `img`, as a 2D image.
    fn depth_view(img: &Arc<Image>) -> Arc<ImageView> {
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = img.info.vk;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        ImageView::new(img, &vi).unwrap()
    }

    #[test]
    fn a_shader_reads_the_depths_of_a_ranged_image_from_a_copy_and_those_of_a_plain_one_as_they_are() {
        let (dev, _) = crate::testutil::test_device_extended(&[], &[EXTENSION]);
        let ranged = upload(&dev, &[0.5, 2.0, 10.0, 0.0]);
        let plain = upload(&dev, &[0.5, 1.0, 0.0, 0.25]);
        assert!(depth_view(&ranged).has_depths());
        assert!(!depth_view(&plain).has_depths());
        let mut stream = lock(&dev.stream);
        assert!(depth_view(&ranged).depths(&mut stream).is_some());
        assert!(depth_view(&plain).depths(&mut stream).is_none());
    }

    #[test]
    fn a_buffer_of_depths_beyond_one_ranges_the_image_for_what_it_holds() {
        let (dev, _) = crate::testutil::test_device_extended(&[], &[EXTENSION]);
        let depth = upload(&dev, &[0.5, 2.0, 10.0, 0.0]);
        let range = depth.range().expect("ranged");
        assert!(range.covers(0.0, 10.0) && range.lo() == 0.0 && range.width() == 16.0);
    }

    #[test]
    fn a_buffer_of_depths_within_zero_to_one_leaves_the_image_plain() {
        let (dev, _) = crate::testutil::test_device_extended(&[], &[EXTENSION]);
        assert_eq!(upload(&dev, &[0.5, 1.0, 0.0, 0.25]).range(), None);
        // (Nor does a memory that was never written, nor a NaN.)
        assert_eq!(upload(&dev, &[f32::NAN, 0.5, 0.5, 0.5]).range(), None);
    }

    #[test]
    fn without_the_extension_a_depth_is_limited_to_zero_to_one() {
        let (dev, _) = crate::testutil::test_device_extended(&[], &[]);
        assert_eq!(upload(&dev, &[0.5, 2.0, 10.0, 0.0]).range(), None);
    }

    #[test]
    fn the_texels_of_a_color_image_may_reach_as_far_as_a_range_goes() {
        let (dev, _) = crate::testutil::test_device_extended(&[], &[EXTENSION]);
        let color = image(&dev, VK_FORMAT_R32_SFLOAT);
        let depth = image(&dev, VK_FORMAT_D32_SFLOAT);
        let sub = |aspect| VkImageSubresourceLayers { aspectMask: aspect, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 };
        let copy = VkImageCopy {
            srcSubresource: sub(VK_IMAGE_ASPECT_COLOR_BIT),
            srcOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: sub(VK_IMAGE_ASPECT_DEPTH_BIT),
            dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D { width: 2, height: 2, depth: 1 },
        };
        run(&dev, &[Cmd::CopyImage { src: color, dst: depth.clone(), regions: vec![copy] }]);
        assert!(depth.range().expect("ranged").covers(0.0, crate::depthrange::UNKNOWN_REACH));
    }
}
