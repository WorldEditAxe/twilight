//! Tests of the slabs (the 2D images that stand in for slices of a 3D image) that a render pass attaches.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::renderpass::{AttRef, AttachmentDesc, SubpassDesc};
    use gpu::testing::NullAdapter;

    /// A volume of two 4 x 4 slices that has no array flag, and a 2D view of its second slice: a view of a slab.
    fn slice_view(dev: &Arc<Device>) -> (Arc<Image>, Arc<ImageView>) {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
        ci.imageType = VK_IMAGE_TYPE_3D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 2 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let volume = Image::new(dev, &ci).unwrap();
        assert_eq!(volume.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        // SAFETY: as above.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 1, layerCount: 1 };
        (volume.clone(), ImageView::new(&volume, &vi).unwrap())
    }

    fn pass(dev: &Arc<Device>) -> Arc<RenderPass> {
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
        let color = AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        RenderPass::new(dev, vec![att], vec![SubpassDesc { colors: vec![color], ..Default::default() }]).unwrap()
    }

    /// What the stream did between the volume and its slab, and the render passes: `(volume, slab)` copies as the
    /// `(source, destination)` texture and the slice of the volume, and `None` for a pass.
    fn events(null: &NullAdapter, volume: gpu::TextureId, slab: gpu::TextureId) -> Vec<Option<(gpu::TextureId, gpu::TextureId, u32)>> {
        null.submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::BeginRenderPass(_) => Some(None),
                Command::CopyTextureToTexture { src, dst, .. } if src.texture == volume && dst.texture == slab => Some(Some((volume, slab, src.origin.z))),
                Command::CopyTextureToTexture { src, dst, .. } if src.texture == slab && dst.texture == volume => Some(Some((slab, volume, dst.origin.z))),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_pass_takes_the_slice_into_the_slab_and_gives_it_back() {
        let (dev, null) = crate::testutil::test_device_null();
        let (volume, view) = slice_view(&dev);
        let slab = view.image.clone();
        assert!(!Arc::ptr_eq(&slab, &volume));
        let (rp, area) = (pass(&dev), VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } });
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 1, views: vec![view], imageless: false });
        let cmds = [Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![zero_clear()], area, view_areas: Vec::new() }, Cmd::EndRenderPass];
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&cmds);
        ex.finish();
        stream.flush();
        let (v, s) = (volume.tex().unwrap(), slab.tex().unwrap());
        // The slice of the volume goes into the slab, the pass renders to the slab, and the slab goes back into the slice.
        assert_eq!(events(&null, v, s), vec![Some((v, s, 1)), None, Some((s, v, 1))]);
    }

    #[test]
    fn a_use_inside_the_pass_leaves_the_slab_as_the_pass_rendered_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let (volume, view) = slice_view(&dev);
        let slab = view.image.clone();
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        // (The slab is one of the attachments of the open pass.)
        ex.alias_rp = vec![slab.clone()];
        ex.slab_in(&slab);
        ex.alias_rp.clear();
        ex.slab_in(&slab);
        ex.finish();
        stream.flush();
        let (v, s) = (volume.tex().unwrap(), slab.tex().unwrap());
        assert_eq!(events(&null, v, s), vec![Some((v, s, 1))]);
    }
}
