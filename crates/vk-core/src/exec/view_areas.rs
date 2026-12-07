//! Tests of the render area of each view of a multiview pass (`VK_QCOM_multiview_per_view_render_areas`).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::renderpass::{AttachmentDesc, SubpassDesc};
    use gpu::testing::NullAdapter;

    fn color_image(dev: &Arc<Device>) -> Arc<ImageView> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 2;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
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

    /// A render pass of one subpass that clears a color attachment and renders it with the views `view_mask`.
    fn pass(dev: &Arc<Device>, view_mask: u32) -> Arc<RenderPass> {
        let att = AttachmentDesc {
            info: formats::format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap(),
            samples: 1,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            final_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            skip_transfer: false,
        };
        let color = crate::renderpass::AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        RenderPass::new(dev, vec![att], vec![SubpassDesc { colors: vec![color], view_mask, ..Default::default() }]).unwrap()
    }

    fn rect(x: i32, y: i32, w: u32, h: u32) -> VkRect2D {
        VkRect2D { offset: VkOffset2D { x, y }, extent: VkExtent2D { width: w, height: h } }
    }

    /// Runs a pass over the whole 4 x 4 image that clears it, with the render area of each view `view_areas`; returns the load
    /// operations of the color attachments of the passes it made and the rectangles its clears covered.
    fn run(features: &[&'static str], view_areas: Vec<VkRect2D>) -> (Vec<bool>, Vec<(u32, u32, u32, u32)>) {
        let (dev, null) = crate::testutil::test_device_with(features);
        let view = color_image(&dev);
        let rp = pass(&dev, 3);
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 2, views: vec![view], imageless: false });
        let cmds = [Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![zero_clear()], area: rect(0, 0, 4, 4), view_areas }, Cmd::EndRenderPass];
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&cmds);
        ex.finish();
        stream.flush();
        let mut clears = Vec::new();
        let mut rects = Vec::new();
        for c in null.submitted().iter().flat_map(|l| l.commands.iter()) {
            match c {
                Command::BeginRenderPass(d) => clears.extend(d.color.iter().flatten().map(|c| matches!(c.load, LoadOp::Clear(_)))),
                Command::SetScissorRect { x, y, width, height } => rects.push((*x, *y, *width, *height)),
                _ => {}
            }
        }
        let _: &NullAdapter = &null;
        (clears, rects)
    }

    #[test]
    fn a_view_clears_only_its_own_render_area() {
        let (clears, mut rects) = run(&["multiviewPerViewRenderAreas"], vec![rect(0, 0, 2, 2), rect(2, 2, 2, 2)]);
        // The areas leave out part of the image: the passes load it, and a draw clears each view's area.
        assert!(clears.iter().all(|c| !c));
        rects.sort_unstable();
        assert_eq!(rects, vec![(0, 0, 2, 2), (2, 2, 2, 2)]);
    }

    #[test]
    fn a_view_whose_area_is_the_whole_image_clears_with_the_pass() {
        let (clears, rects) = run(&["multiviewPerViewRenderAreas"], vec![rect(0, 0, 4, 4), rect(0, 0, 4, 4)]);
        assert!(clears.iter().all(|c| *c));
        assert!(rects.is_empty());
    }

    #[test]
    fn the_areas_of_the_views_are_ignored_without_the_feature() {
        let (clears, rects) = run(&[], vec![rect(0, 0, 2, 2), rect(2, 2, 2, 2)]);
        assert!(clears.iter().all(|c| *c));
        assert!(rects.is_empty());
    }

    #[test]
    fn a_pass_without_view_areas_uses_the_render_area_for_every_view() {
        let (clears, rects) = run(&["multiviewPerViewRenderAreas"], Vec::new());
        assert!(clears.iter().all(|c| *c));
        assert!(rects.is_empty());
    }

    #[test]
    fn the_part_of_an_attachment_a_render_area_covers() {
        assert_eq!(clip_to_area(None, 8, 6), ((0, 0), (8, 6)));
        assert_eq!(clip_to_area(Some(rect(2, 1, 4, 4)), 8, 6), ((2, 1), (4, 4)));
        assert_eq!(clip_to_area(Some(rect(6, 4, 8, 8)), 8, 6), ((6, 4), (2, 2)));
    }
}
