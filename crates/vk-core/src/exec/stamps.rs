//! Tests of the GPU timestamps `vkCmdWriteTimestamp` writes (a device with `timestamp-query`): between passes, in a pass (when
//! it ends, without ending it there), and one written value for timestamps with nothing between them.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::renderpass::{AttRef, AttachmentDesc, SubpassDesc};
    use gpu::testing::NullAdapter;

    fn device() -> (Arc<Device>, Arc<NullAdapter>) {
        crate::testutil::test_device_on(NullAdapter::with_features([gpu::Feature::TimestampQuery].into_iter().collect()), &[], &[])
    }

    /// A render pass with a 4 x 4 color attachment it loads.
    fn begin(dev: &Arc<Device>) -> Cmd {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        let image = Image::new(dev, &ci).unwrap();
        assert_eq!(image.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        // SAFETY: as above.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        let view = ImageView::new(&image, &vi).unwrap();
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
        let color = AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        let rp = RenderPass::new(dev, vec![att], vec![SubpassDesc { colors: vec![color], ..Default::default() }]).unwrap();
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 1, views: vec![view], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![zero_clear()], area, view_areas: Vec::new() }
    }

    fn run(dev: &Arc<Device>, cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    /// The submitted commands that matter here: 'P' a render pass begins, 'p' it ends, 'W' a timestamp written (its query),
    /// 'R' a resolve (the query resolved, the query whose place it fills).
    fn events(null: &NullAdapter) -> Vec<(char, u32, u32)> {
        null.submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::BeginRenderPass(_) => Some(('P', 0, 0)),
                Command::EndRenderPass => Some(('p', 0, 0)),
                Command::WriteTimestamp { index, .. } => Some(('W', *index, 0)),
                Command::ResolveQuerySet { first, dst_offset, .. } => Some(('R', *first, (*dst_offset / RESOLVE_STRIDE) as u32)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn timestamps_in_a_pass_are_written_when_it_ends_and_do_not_split_it() {
        let (dev, null) = device();
        let pool = QueryPool::new(&dev, VK_QUERY_TYPE_TIMESTAMP, 4).unwrap();
        assert!(pool.writes_gpu_timestamps());
        null.clear_submitted();
        let stamp = |query| Cmd::WriteTimestamp { pool: pool.clone(), query };
        run(&dev, &[stamp(0), begin(&dev), stamp(1), stamp(2), Cmd::EndRenderPass, stamp(3)]);
        // One pass (left out: it draws nothing); the two timestamps in it share the value written at its end, and so does the one
        // right after it (nothing between); the one before it is written between passes.
        assert_eq!(events(&null), vec![('W', 0, 0), ('R', 0, 0), ('W', 1, 0), ('R', 1, 1), ('R', 1, 2), ('R', 1, 3)]);
    }

    #[test]
    fn timestamps_with_nothing_between_share_one_written_value() {
        let (dev, null) = device();
        let pool = QueryPool::new(&dev, VK_QUERY_TYPE_TIMESTAMP, 3).unwrap();
        null.clear_submitted();
        let stamp = |query| Cmd::WriteTimestamp { pool: pool.clone(), query };
        run(&dev, &[stamp(0), stamp(1), begin(&dev), Cmd::EndRenderPass, stamp(2)]);
        // (The pass draws nothing and is left out: the timestamp after it is the one before it.)
        assert_eq!(events(&null), vec![('W', 0, 0), ('R', 0, 0), ('R', 0, 1), ('R', 0, 2)]);
    }
}
