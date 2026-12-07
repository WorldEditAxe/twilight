//! Tests of the subpasses that render to attachments of several sizes (see [`Exec::enter_fit`]).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::renderpass::{AttRef, AttachmentDesc, SubpassDesc};
    use gpu::testing::NullAdapter;

    fn color_image(dev: &Arc<Device>, width: u32, layers: u32) -> Arc<ImageView> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = layers;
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
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: layers };
        ImageView::new(&img, &vi).unwrap()
    }

    /// A pass of one subpass that renders to two color attachments.
    fn pass() -> Arc<RenderPass> {
        let dev = crate::testutil::test_device();
        let att = AttachmentDesc {
            info: formats::format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap(),
            samples: 1,
            load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            final_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            skip_transfer: false,
        };
        let color = |attachment| AttRef { attachment, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let sp = SubpassDesc { colors: vec![color(0), color(1)], ..Default::default() };
        RenderPass::new(&dev, vec![att.clone(), att], vec![sp]).unwrap()
    }

    fn run_pass(dev: &Arc<Device>, views: Vec<Arc<ImageView>>, layers: u32) {
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers, views, imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let cmds = [Cmd::BeginRenderPass { rp: pass(), fb, views: Vec::new(), clears: Vec::new(), area, view_areas: Vec::new() }, Cmd::EndRenderPass];
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(&cmds);
        ex.finish();
        stream.flush();
    }

    /// The copies of `tex` into other textures (from) and of other textures into `tex` (to), as the size each one covers.
    fn copies(null: &NullAdapter, tex: gpu::TextureId) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
        let (mut from, mut to) = (Vec::new(), Vec::new());
        for c in null.submitted().iter().flat_map(|l| l.commands.iter()) {
            if let Command::CopyTextureToTexture { src, dst, size } = c {
                if src.texture == tex {
                    from.push((size.width, size.height));
                }
                if dst.texture == tex {
                    to.push((size.width, size.height));
                }
            }
        }
        (from, to)
    }

    #[test]
    fn an_attachment_larger_than_the_others_is_rendered_through_a_stand_in_of_their_size() {
        let (dev, null) = crate::testutil::test_device_null();
        let (small, large) = (color_image(&dev, 4, 1), color_image(&dev, 10, 1));
        run_pass(&dev, vec![small.clone(), large.clone()], 1);
        // The large one is copied into the stand-in (the part the stand-in covers) before the pass, and back after it.
        assert_eq!(copies(&null, large.image.tex().unwrap()), (vec![(4, 4)], vec![(4, 4)]));
        // The small one is rendered itself.
        assert_eq!(copies(&null, small.image.tex().unwrap()), (Vec::new(), Vec::new()));
    }

    #[test]
    fn the_copy_into_the_stand_in_is_before_the_pass_and_the_copy_back_after_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let (small, large) = (color_image(&dev, 4, 1), color_image(&dev, 10, 1));
        let tex = large.image.tex().unwrap();
        run_pass(&dev, vec![small, large], 1);
        let order: Vec<&str> = null
            .submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::CopyTextureToTexture { src, .. } if src.texture == tex => Some("in"),
                Command::CopyTextureToTexture { dst, .. } if dst.texture == tex => Some("back"),
                Command::BeginRenderPass(_) => Some("pass"),
                _ => None,
            })
            .collect();
        // (The subpass draws nothing: its pass, which loads and stores the stand-in, is left out; the copies stay.)
        assert_eq!(order, ["in", "back"]);
    }

    #[test]
    fn every_layer_of_the_attachment_is_copied() {
        let (dev, null) = crate::testutil::test_device_null();
        let (small, large) = (color_image(&dev, 4, 3), color_image(&dev, 6, 3));
        run_pass(&dev, vec![small, large.clone()], 3);
        let (from, to) = copies(&null, large.image.tex().unwrap());
        assert_eq!((from.len(), to.len()), (3, 3));
    }

    #[test]
    fn attachments_of_one_size_are_rendered_themselves() {
        let (dev, null) = crate::testutil::test_device_null();
        let (a, b) = (color_image(&dev, 8, 1), color_image(&dev, 8, 1));
        run_pass(&dev, vec![a.clone(), b.clone()], 1);
        assert_eq!(copies(&null, a.image.tex().unwrap()), (Vec::new(), Vec::new()));
        assert_eq!(copies(&null, b.image.tex().unwrap()), (Vec::new(), Vec::new()));
    }
}
