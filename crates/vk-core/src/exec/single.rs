//! Tests of the subpasses that render single-sampled attachments with several samples
//! (`VkMultisampledRenderToSingleSampledInfoEXT`, see [`Exec::enter_single`]).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::renderpass::{AttachmentDesc, SingleModes, SubpassDesc};
    use gpu::testing::NullAdapter;

    fn color_image(dev: &Arc<Device>) -> Arc<ImageView> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 2;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        // SAFETY: as above.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 2 };
        ImageView::new(&img, &vi).unwrap()
    }

    fn pass(load: VkAttachmentLoadOp, samples: u32) -> Arc<RenderPass> {
        let dev = crate::testutil::test_device();
        let att = AttachmentDesc {
            info: formats::format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap(),
            samples: 1,
            load_op: load,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            final_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            skip_transfer: false,
        };
        let color = crate::renderpass::AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let sp = SubpassDesc { colors: vec![color], single_samples: samples, single_modes: SingleModes { colors: vec![VK_RESOLVE_MODE_AVERAGE_BIT], ..Default::default() }, ..Default::default() };
        RenderPass::new(&dev, vec![att], vec![sp]).unwrap()
    }

    fn run_pass(dev: &Arc<Device>, rp: Arc<RenderPass>, view: &Arc<ImageView>) {
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 2, views: vec![view.clone()], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let cmds = [Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: Vec::new(), area, view_areas: Vec::new() }, Cmd::EndRenderPass];
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(&cmds);
        ex.finish();
        stream.flush();
    }

    /// The copies from `tex` into other textures, with the layer each one goes to.
    fn copies_from(null: &NullAdapter, tex: gpu::TextureId) -> Vec<(gpu::TextureId, u32)> {
        null.submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::CopyTextureToTexture { src, dst, .. } if src.texture == tex => Some((dst.texture, dst.origin.z)),
                _ => None,
            })
            .collect()
    }

    fn passes(null: &NullAdapter) -> usize {
        null.submitted().iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, Command::BeginRenderPass(_))).count()
    }

    #[test]
    fn a_loaded_attachment_fills_every_sample_of_the_stand_in() {
        let (dev, null) = crate::testutil::test_device_null();
        let view = color_image(&dev);
        run_pass(&dev, pass(VK_ATTACHMENT_LOAD_OP_LOAD, 4), &view);
        let copies = copies_from(&null, view.image.tex().unwrap());
        // Two layers of four samples each, into one texture of eight layers (a layer of every sample of every layer).
        assert_eq!(copies.len(), 8);
        assert!(copies.iter().all(|(t, _)| *t == copies[0].0 && *t != view.image.tex().unwrap()));
        let mut layers: Vec<u32> = copies.iter().map(|c| c.1).collect();
        layers.sort_unstable();
        assert_eq!(layers, (0..8).collect::<Vec<u32>>());
        // The resolve of the stand-in into the attachment (the subpass draws nothing: its passes, which load and store, are left out).
        assert!(passes(&null) >= 1);
    }

    #[test]
    fn a_cleared_attachment_is_not_copied() {
        let (dev, null) = crate::testutil::test_device_null();
        let view = color_image(&dev);
        run_pass(&dev, pass(VK_ATTACHMENT_LOAD_OP_CLEAR, 4), &view);
        assert!(copies_from(&null, view.image.tex().unwrap()).is_empty());
        assert!(passes(&null) >= 3);
    }

    #[test]
    fn a_subpass_without_the_extension_renders_the_attachment_itself() {
        let (dev, null) = crate::testutil::test_device_null();
        let view = color_image(&dev);
        run_pass(&dev, pass(VK_ATTACHMENT_LOAD_OP_LOAD, 0), &view);
        assert!(copies_from(&null, view.image.tex().unwrap()).is_empty());
        // (The subpass draws nothing and loads and stores the attachment: its pass is left out.)
        assert_eq!(passes(&null), 0);
    }
}
