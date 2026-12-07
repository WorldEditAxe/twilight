//! Tests of the peer images (aliases of an image and images over the same memory): the texels the last writer left reach
//! a peer before a command uses it (see [`Exec::peer_in`]).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use gpu::testing::NullAdapter;

    fn image(dev: &Arc<Device>, format: VkFormat, memory: &Arc<DeviceMemory>) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(memory.clone(), 0), VK_SUCCESS);
        img
    }

    fn buffer(dev: &Arc<Device>) -> Arc<Buffer> {
        let b = Buffer::new(dev, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        assert_eq!(b.bind(DeviceMemory::new(4096, 1), 0), VK_SUCCESS);
        b
    }

    fn whole() -> VkBufferImageCopy {
        VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: 4, height: 4, depth: 1 },
        }
    }

    fn run(dev: &Arc<Device>, cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    /// The texture-to-buffer copies of the submissions, by source texture.
    fn reads_of(null: &NullAdapter, tex: gpu::TextureId) -> usize {
        null.submitted().iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, Command::CopyTextureToBuffer { src, .. } if src.texture == tex)).count()
    }

    fn writes_to(null: &NullAdapter, tex: gpu::TextureId) -> usize {
        null.submitted().iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == tex)).count()
    }

    #[test]
    fn a_peer_reads_what_the_other_wrote() {
        let (dev, null) = crate::testutil::test_device_null();
        let memory = DeviceMemory::new(1 << 20, 0);
        // Two images of one shape over the same bytes, in formats that WebGPU cannot view as one another.
        let a = image(&dev, VK_FORMAT_R8G8B8A8_UNORM, &memory);
        let b = image(&dev, VK_FORMAT_R32_UINT, &memory);
        let (at, bt) = (a.tex().unwrap(), b.tex().unwrap());
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev), dst: a.clone(), regions: vec![whole()] }]);
        null.clear_submitted();
        // Reading `b` brings the texels of `a` over, through the bytes of a buffer.
        run(&dev, &[Cmd::CopyImageToBuffer { src: b.clone(), dst: buffer(&dev), regions: vec![whole()] }]);
        assert_eq!((reads_of(&null, at), writes_to(&null, bt)), (1, 1));
        // Once the two agree nothing is copied.
        null.clear_submitted();
        run(&dev, &[Cmd::CopyImageToBuffer { src: b.clone(), dst: buffer(&dev), regions: vec![whole()] }]);
        assert_eq!((reads_of(&null, at), writes_to(&null, bt)), (0, 0));
        // `b` writes: `a` gets the texels when it is read next, and `b` not again.
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev), dst: b.clone(), regions: vec![whole()] }]);
        null.clear_submitted();
        run(&dev, &[Cmd::CopyImageToBuffer { src: a.clone(), dst: buffer(&dev), regions: vec![whole()] }]);
        assert_eq!((reads_of(&null, bt), writes_to(&null, at)), (1, 1));
        assert_eq!(writes_to(&null, bt), 0);
    }

    #[test]
    fn images_over_other_bytes_do_not_see_each_other() {
        let (dev, null) = crate::testutil::test_device_null();
        let a = image(&dev, VK_FORMAT_R8G8B8A8_UNORM, &DeviceMemory::new(1 << 20, 0));
        let b = image(&dev, VK_FORMAT_R32_UINT, &DeviceMemory::new(1 << 20, 0));
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev), dst: a.clone(), regions: vec![whole()] }]);
        null.clear_submitted();
        run(&dev, &[Cmd::CopyImageToBuffer { src: b.clone(), dst: buffer(&dev), regions: vec![whole()] }]);
        assert_eq!(reads_of(&null, a.tex().unwrap()), 0);
    }
}
