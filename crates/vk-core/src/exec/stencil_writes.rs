//! Tests of how a stencil aspect is written: `vkCmdClearDepthStencilImage` on an image that has a stencil and no depth copies the
//! value into every layer of the texture (a layer for each sample of a multisampled image) instead of clearing it by a pass of its
//! own, a render pass whose stencil-only attachment clears does the same and loads the value in its passes, a buffer the GPU
//! holds is copied in whole, not a row at a time (WebGPU copies into a stencil must cover the subresource), and a new stencil-only
//! image takes zeros in copies before the first command that runs after it is bound.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::renderpass::{AttRef, AttachmentDesc, SubpassDesc};
    use gpu::testing::NullAdapter;

    /// A new image of two layers of 4 x 4 texels, bound to memory of its own: its zero copies have yet to run.
    fn fresh_image(dev: &Arc<Device>, format: VkFormat, samples: VkSampleCountFlagBits) -> Arc<Image> {
        sized_image(dev, format, samples, (4, 4), 2, DeviceMemory::new(1 << 16, 0))
    }

    fn sized_image(dev: &Arc<Device>, format: VkFormat, samples: VkSampleCountFlagBits, (width, height): (u32, u32), layers: u32, memory: Arc<DeviceMemory>) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width, height, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = layers;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(memory, 0), VK_SUCCESS);
        img
    }

    /// [`fresh_image`] without the zero copies the first command would begin with (the tests below look at the copies and passes of
    /// the commands they run; the zero copies have tests of their own).
    fn image(dev: &Arc<Device>, format: VkFormat, samples: VkSampleCountFlagBits) -> Arc<Image> {
        let img = fresh_image(dev, format, samples);
        dev.take_fresh_stencil();
        img
    }

    fn run_cmds(dev: &Arc<Device>, cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    fn clear(dev: &Arc<Device>, img: &Arc<Image>, aspects: VkImageAspectFlags) {
        let range = VkImageSubresourceRange { aspectMask: aspects, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 2 };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(&[Cmd::ClearDepthStencilImage { image: img.clone(), value: VkClearDepthStencilValue { depth: 0.5, stencil: 6 }, ranges: vec![range] }]);
        ex.finish();
        stream.flush();
    }

    /// What the submissions copied into `tex`: `(first layer, size, buffer offset, the bytes of the first texel row)`.
    fn copies(null: &NullAdapter, tex: gpu::TextureId) -> Vec<(u32, gpu::Extent3d, u64, Vec<u8>)> {
        let mut out = Vec::new();
        for list in null.submitted() {
            let arena = list.writes.first().map(|w| w.data.clone()).unwrap_or_default();
            for c in &list.commands {
                if let gpu::Command::CopyBufferToTexture { src, dst, size } = c {
                    if dst.texture == tex {
                        let at = src.offset as usize;
                        out.push((dst.origin.z, *size, src.offset, arena[at..at + size.width as usize].to_vec()));
                    }
                }
            }
        }
        out
    }

    fn passes(null: &NullAdapter) -> usize {
        null.submitted().iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, gpu::Command::BeginRenderPass(_))).count()
    }

    #[test]
    fn a_stencil_image_is_written_from_a_buffer_the_gpu_holds_in_a_copy_of_the_whole_subresource() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
        let memory = DeviceMemory::new(4096, 1);
        let src = Buffer::new(&dev, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT).unwrap();
        assert_eq!(src.bind(memory, 0), VK_SUCCESS);
        src.mark_gpu_written();
        // (Rows of four bytes: no copy reads them in a pitch of its own, the rows are put in a scratch of the subresource.)
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_STENCIL_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 2 },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: 4, height: 4, depth: 1 },
        };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&[Cmd::CopyBufferToImage { src, dst: img.clone(), regions: vec![region] }]);
        ex.finish();
        stream.flush();
        drop(stream);
        let done = copies(&null, img.tex().unwrap());
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].1, gpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 2 });
    }

    #[test]
    fn a_stencil_image_is_cleared_by_copying_the_value_into_each_layer() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
        clear(&dev, &img, VK_IMAGE_ASPECT_STENCIL_BIT);
        let done = copies(&null, img.tex().unwrap());
        assert_eq!(done.iter().map(|c| c.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!(done.iter().all(|c| c.1 == gpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 } && c.3 == vec![6; 4]));
        assert_eq!(passes(&null), 0);
    }

    #[test]
    fn a_multisampled_stencil_image_is_cleared_in_a_layer_for_each_sample_from_one_staged_value() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_S8_UINT, VK_SAMPLE_COUNT_4_BIT);
        clear(&dev, &img, VK_IMAGE_ASPECT_STENCIL_BIT);
        let done = copies(&null, img.tex().unwrap());
        assert_eq!(done.iter().map(|c| c.0).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        assert!(done.iter().all(|c| c.2 == done[0].2 && c.3 == vec![6; 4]));
        assert_eq!(passes(&null), 0);
    }

    #[test]
    fn an_image_with_a_depth_is_still_cleared_by_a_pass_for_each_layer() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
        clear(&dev, &img, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        assert!(copies(&null, img.tex().unwrap()).is_empty());
        assert_eq!(passes(&null), 2);
    }

    /// What a submission did to the stencil of the attachment, in order.
    #[derive(Debug, PartialEq)]
    enum Step {
        /// A copy of `value` into `layer` of the texture.
        Copy { layer: u32, value: u8 },
        /// A pass whose stencil load op clears (else loads).
        Pass { clears: bool },
    }

    /// Runs a render pass over a 4 x 4 image of two layers (rendered whole, a pass for each layer) whose attachment has the stencil load
    /// op `stencil_load_op` and the clear value 6, and returns what the submissions did.
    fn render(format: VkFormat, aspects: VkImageAspectFlags, stencil_load_op: VkAttachmentLoadOp) -> Vec<Step> {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, format, VK_SAMPLE_COUNT_1_BIT);
        // SAFETY: plain data; the fields that matter are set below.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = format;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: aspects, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 2 };
        let view = ImageView::new(&img, &vi).unwrap();
        let att = AttachmentDesc {
            info: formats::format_info(format).unwrap(),
            samples: 1,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_STORE,
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            final_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            skip_transfer: false,
        };
        let depth = AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let rp = RenderPass::new(&dev, vec![att], vec![SubpassDesc { depth: Some(depth), ..Default::default() }]).unwrap();
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 2, views: vec![view], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let mut clear = zero_clear();
        clear.depthStencil = VkClearDepthStencilValue { depth: 0.5, stencil: 6 };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&[Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![clear], area, view_areas: Vec::new() }, Cmd::EndRenderPass]);
        ex.finish();
        stream.flush();
        drop(stream);
        let tex = img.tex().unwrap();
        let mut steps = Vec::new();
        for list in null.submitted() {
            let arena = list.writes.first().map(|w| w.data.clone()).unwrap_or_default();
            for c in &list.commands {
                match c {
                    gpu::Command::CopyBufferToTexture { src, dst, .. } if dst.texture == tex => steps.push(Step::Copy { layer: dst.origin.z, value: arena[src.offset as usize] }),
                    gpu::Command::BeginRenderPass(d) => steps.push(Step::Pass { clears: d.depth_stencil.as_ref().is_some_and(|d| matches!(d.stencil, Some((LoadOp::Clear(_), _)))) }),
                    _ => {}
                }
            }
        }
        steps
    }

    #[test]
    fn a_stencil_only_attachment_is_cleared_by_copying_the_value_in_before_each_pass_that_loads_it() {
        let steps = render(VK_FORMAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR);
        // (The passes of the layers after the first come before the first layer's.)
        // (The passes draw nothing and load and store the attachment: they are left out, the copies stay.)
        assert_eq!(steps, vec![Step::Copy { layer: 1, value: 6 }, Step::Copy { layer: 0, value: 6 }]);
    }

    #[test]
    fn a_stencil_only_attachment_that_loads_is_not_copied_into() {
        // (Its pass draws nothing: left out.)
        assert_eq!(render(VK_FORMAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT, VK_ATTACHMENT_LOAD_OP_LOAD), vec![]);
    }

    #[test]
    fn an_attachment_with_a_depth_still_clears_the_stencil_with_its_passes() {
        let steps = render(VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR);
        assert_eq!(steps, vec![Step::Pass { clears: true }, Step::Pass { clears: true }]);
    }

    /// The copies into `tex` as `(layer, first row, rows)`, and the buffers they copy from.
    fn zero_copies(null: &NullAdapter, tex: gpu::TextureId) -> (Vec<(u32, u32, u32)>, Vec<gpu::BufferId>) {
        let (mut out, mut sources) = (Vec::new(), Vec::new());
        for list in null.submitted() {
            for c in &list.commands {
                if let gpu::Command::CopyBufferToTexture { src, dst, size } = c {
                    if dst.texture == tex {
                        sources.push(src.buffer);
                        out.push((dst.origin.z, dst.origin.y, size.height));
                    }
                }
            }
        }
        (out, sources)
    }

    #[test]
    fn a_new_stencil_image_takes_zeros_in_every_layer_before_the_first_command_and_only_then() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = fresh_image(&dev, VK_FORMAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
        run_cmds(&dev, &[]);
        let tex = img.tex().unwrap();
        let (done, sources) = zero_copies(&null, tex);
        assert_eq!(done, vec![(0, 0, 4), (1, 0, 4)]);
        // (From the device's buffer of zeros.)
        let zeros = dev.zero_source(4).and_then(|b| b.gpu());
        assert!(sources.iter().all(|&b| Some(b) == zeros), "{sources:?}");
        assert_eq!(passes(&null), 0);
        run_cmds(&dev, &[]);
        assert_eq!(zero_copies(&null, tex).0.len(), 2, "the image is zeroed once");
    }

    #[test]
    fn a_new_multisampled_stencil_image_takes_zeros_in_a_layer_for_each_sample() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = fresh_image(&dev, VK_FORMAT_S8_UINT, VK_SAMPLE_COUNT_4_BIT);
        run_cmds(&dev, &[]);
        let (done, _) = zero_copies(&null, img.tex().unwrap());
        assert_eq!(done.iter().map(|c| c.0).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn a_large_stencil_image_takes_zeros_in_one_copy_of_the_whole_level() {
        // WebGPU takes a copy into a depth/stencil texture only when it covers the whole subresource: a band of rows invalidates the
        // command buffer (CTS `pipeline.*.render_to_image.core.cube.huge.*_s8_uint`, 2048x2048 in six layers).
        let (dev, null) = crate::testutil::test_device_null();
        let img = sized_image(&dev, VK_FORMAT_S8_UINT, VK_SAMPLE_COUNT_1_BIT, (2048, 1300), 1, DeviceMemory::new(1 << 22, 0));
        run_cmds(&dev, &[]);
        let (done, sources) = zero_copies(&null, img.tex().unwrap());
        assert_eq!(done, vec![(0, 0, 1300)]);
        // (The device keeps the zeros: one buffer of at least the level's rows.)
        assert!(dev.zero_source(2048 * 1300).and_then(|b| b.gpu()).is_some_and(|z| sources == vec![z]));
    }

    #[test]
    fn an_image_with_a_depth_is_not_zeroed() {
        let (dev, null) = crate::testutil::test_device_null();
        let depth = fresh_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
        run_cmds(&dev, &[]);
        assert!(zero_copies(&null, depth.tex().unwrap()).0.is_empty());
    }
}
