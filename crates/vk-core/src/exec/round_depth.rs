//! Tests of the rounding of fragment depths to the steps of a 24-bit depth format (held in a texture of other bits): a draw
//! rounds them only into an image that holds depths rounded so (a clear between the steps, texels copied in), and otherwise leaves
//! the depth to the rasterizer, which keeps the early depth test (see `pipeline::Graphics::round_depth`).

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::pipeline::Targets;
    use crate::renderpass::{AttRef, AttachmentDesc, SubpassDesc};
    use crate::shader_object::{graphics_pipeline, ShaderObject};

    /// The WGSL of a module that rounds the depth of its fragments to 24 bits.
    const ROUNDING: &str = "* 16777215.0f) *";

    fn shader(dev: &Arc<Device>, stage: VkShaderStageFlagBits, name: &str) -> Arc<ShaderObject> {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures").join(name)).expect("fixture");
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkShaderCreateInfoEXT = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
        ci.stage = stage;
        ci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        ci.codeSize = bytes.len();
        ci.pCode = bytes.as_ptr().cast();
        ci.pName = b"main\0".as_ptr().cast();
        // SAFETY: the code and the name outlive the call.
        unsafe { ShaderObject::create(dev, &ci) }.expect("the shader is made")
    }

    fn image(dev: &Arc<Device>, format: VkFormat, usage: VkImageUsageFlags) -> Arc<Image> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        img
    }

    fn view(img: &Arc<Image>, aspect: VkImageAspectFlags) -> Arc<ImageView> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = img.info.vk;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: aspect, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        ImageView::new(img, &vi).unwrap()
    }

    fn depth_image(dev: &Arc<Device>, format: VkFormat) -> Arc<Image> {
        image(dev, format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
    }

    /// Runs `before`, then a render pass on an RGBA8 image and `depth` (its depth loaded, or cleared to `clear`) with one draw
    /// that tests the depth with `LESS_OR_EQUAL`; returns the WGSL of every shader module made, the pipeline's included.
    fn draw(dev: &Arc<Device>, null: &gpu::testing::NullAdapter, depth: &Arc<Image>, clear: Option<f32>, before: Vec<Cmd>) -> Vec<String> {
        let targets = Targets::new(vec![formats::format_info(VK_FORMAT_R8G8B8A8_UNORM)], formats::format_info(depth.info.vk), 1);
        let bound = [Some(shader(dev, VK_SHADER_STAGE_VERTEX_BIT, "tri.vert.spv")), None, None, None, Some(shader(dev, VK_SHADER_STAGE_FRAGMENT_BIT, "samplemask.frag.spv")), None, None, None];
        let pipe = graphics_pipeline(dev, &bound, &targets).expect("the pipeline is made");
        let color = view(&image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT), VK_IMAGE_ASPECT_COLOR_BIT);
        let aspects = depth.info.aspects();
        let at = |info: formats::FormatInfo, load: VkAttachmentLoadOp, layout: VkImageLayout| AttachmentDesc {
            info,
            samples: 1,
            load_op: load,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: layout,
            final_layout: layout,
            skip_transfer: false,
        };
        let ds_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let load = if clear.is_some() { VK_ATTACHMENT_LOAD_OP_CLEAR } else { VK_ATTACHMENT_LOAD_OP_LOAD };
        let rp = RenderPass::new(
            dev,
            vec![at(color.info, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL), at(depth.info, load, ds_layout)],
            vec![SubpassDesc {
                colors: vec![AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }],
                depth: Some(AttRef { attachment: 1, layout: ds_layout }),
                ..Default::default()
            }],
        )
        .unwrap();
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 1, views: vec![color, view(depth, aspects)], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let viewport = VkViewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, minDepth: 0.0, maxDepth: 1.0 };
        let mut depth_clear = zero_clear();
        depth_clear.depthStencil = VkClearDepthStencilValue { depth: clear.unwrap_or(1.0), stencil: 0 };
        let mut cmds = before;
        cmds.extend([
            Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![zero_clear(), depth_clear], area, view_areas: Vec::new() },
            Cmd::BindPipeline(pipe.into()),
            Cmd::SetViewport { first: 0, viewports: vec![viewport], with_count: false },
            Cmd::SetScissor { first: 0, scissors: vec![area], with_count: false },
            Cmd::SetDepthTestEnable(true),
            Cmd::SetDepthCompareOp(VK_COMPARE_OP_LESS_OR_EQUAL),
            Cmd::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Cmd::EndRenderPass,
        ]);
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(&cmds);
        ex.finish();
        stream.flush();
        null.shaders()
    }

    fn rounds(shaders: &[String]) -> bool {
        shaders.iter().any(|s| s.contains(ROUNDING) && s.contains("frag_depth"))
    }

    /// A device whose adapter has `depth-clip-control` (without it, a pipeline whose depth clamp is dynamic writes its depth in the
    /// fragment stage anyway: see `vk_shader::DEPTH_SOFT`).
    fn device() -> (Arc<Device>, Arc<gpu::testing::NullAdapter>) {
        crate::testutil::test_device_on(gpu::testing::NullAdapter::with_features([gpu::Feature::DepthClipControl].into_iter().collect()), &[], &[])
    }

    #[test]
    fn a_draw_into_a_depth_cleared_to_one_leaves_the_depth_to_the_rasterizer() {
        let (dev, null) = device();
        let depth = depth_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT);
        let shaders = draw(&dev, &null, &depth, Some(1.0), Vec::new());
        assert!(!depth.holds_rounded_depth());
        assert!(!rounds(&shaders), "no module rounds the depth");
        assert!(!shaders.iter().any(|s| s.contains("frag_depth")), "no module writes the depth");
    }

    #[test]
    fn a_draw_into_a_depth_cleared_between_the_steps_rounds_its_depth() {
        let (dev, null) = device();
        let depth = depth_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT);
        // (0.5 is half a step above the 24-bit step nearest to it: an unrounded fragment at 0.5 would not be equal to the clear.)
        let shaders = draw(&dev, &null, &depth, Some(0.5), Vec::new());
        assert!(depth.holds_rounded_depth());
        assert!(rounds(&shaders), "the draw's module rounds the depth");
    }

    #[test]
    fn a_draw_after_a_clear_of_the_image_between_the_steps_rounds_its_depth() {
        let (dev, null) = device();
        let depth = depth_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT);
        let range = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        let clear = Cmd::ClearDepthStencilImage { image: depth.clone(), value: VkClearDepthStencilValue { depth: 0.3, stencil: 0 }, ranges: vec![range] };
        let shaders = draw(&dev, &null, &depth, None, vec![clear]);
        assert!(rounds(&shaders));
    }

    #[test]
    fn a_draw_after_depths_were_copied_in_rounds_its_depth() {
        let (dev, null) = device();
        let depth = depth_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT);
        let src = Buffer::new(&dev, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT).unwrap();
        assert_eq!(src.bind(DeviceMemory::new(4096, 1), 0), VK_SUCCESS);
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: 4, height: 4, depth: 1 },
        };
        let shaders = draw(&dev, &null, &depth, None, vec![Cmd::CopyBufferToImage { src, dst: depth.clone(), regions: vec![region] }]);
        assert!(depth.holds_rounded_depth());
        assert!(rounds(&shaders));
    }

    #[test]
    fn a_stencil_copy_or_a_float_depth_rounds_nothing() {
        let (dev, _null) = device();
        let float = depth_image(&dev, VK_FORMAT_D32_SFLOAT);
        float.note_rounded_depth(false);
        assert!(!float.holds_rounded_depth(), "a float depth is not rounded");
        let d24 = depth_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT);
        Exec::note_copied_depth(&d24, [VK_IMAGE_ASPECT_STENCIL_BIT].into_iter());
        assert!(!d24.holds_rounded_depth(), "a copy of the stencil leaves the depth as it is");
        d24.note_rounded_depth(true);
        assert!(!d24.holds_rounded_depth(), "a depth fragments hit unrounded (0, 1) needs no rounding");
    }
}
