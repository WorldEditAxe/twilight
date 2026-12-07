//! Tests of the state a draw of shader objects takes from the command buffer (the blend operation of an attachment) and of the
//! copies it makes of the images it reads while it renders to them.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::descriptor::{Descriptor, DescriptorSet, DescriptorSetLayout};
    use crate::memory::DeviceMemory;
    use crate::pipeline::{Kind, Targets};
    use crate::renderpass::{AttRef, AttachmentDesc, SubpassDesc};
    use crate::shader_object::{graphics_pipeline, ShaderObject};
    use gpu::Resource;

    /// The shader object of the fixture `name` of the shader tests (entry point `main`), with the set layouts `sets`.
    fn shader(dev: &Arc<Device>, stage: VkShaderStageFlagBits, name: &str, sets: &[Arc<DescriptorSetLayout>]) -> Arc<ShaderObject> {
        let bytes = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../vk-shader/tests/fixtures").join(name)).expect("fixture");
        let handles: Vec<VkDescriptorSetLayout> = sets.iter().map(|l| l.clone().into_vk()).collect();
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkShaderCreateInfoEXT = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
        ci.stage = stage;
        ci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        ci.codeSize = bytes.len();
        ci.pCode = bytes.as_ptr().cast();
        ci.pName = b"main\0".as_ptr().cast();
        ci.setLayoutCount = handles.len() as u32;
        ci.pSetLayouts = handles.as_ptr();
        // SAFETY: the code, the name and the layouts (live handles) outlive the call.
        unsafe { ShaderObject::create(dev, &ci) }.expect("the shader is made")
    }

    fn color_image(dev: &Arc<Device>) -> Arc<ImageView> {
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
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        // SAFETY: as above.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        ImageView::new(&img, &vi).unwrap()
    }

    /// The pipeline of a vertex shader and a fragment shader (the fixture `fragment`, with the set layouts `sets`) that draw to one
    /// color attachment.
    fn pipeline(dev: &Arc<Device>, fragment: &str, sets: &[Arc<DescriptorSetLayout>]) -> Arc<Pipeline> {
        pipeline_for(dev, fragment, sets, &Targets::new(vec![formats::format_info(VK_FORMAT_R8G8B8A8_UNORM)], None, 1))
    }

    /// [`pipeline`] drawing to `targets`.
    fn pipeline_for(dev: &Arc<Device>, fragment: &str, sets: &[Arc<DescriptorSetLayout>], targets: &Targets) -> Arc<Pipeline> {
        let bound = [
            Some(shader(dev, VK_SHADER_STAGE_VERTEX_BIT, "tri.vert.spv", &[])),
            None,
            None,
            None,
            Some(shader(dev, VK_SHADER_STAGE_FRAGMENT_BIT, fragment, sets)),
            None,
            None,
            None,
        ];
        graphics_pipeline(dev, &bound, targets).expect("the pipeline is made")
    }

    /// The pipeline of a mesh shader (fixture `mesh`, with the task shader `task` before it when there is one) and a fragment shader
    /// (fixture `fragment`) that draw to one color attachment.
    fn mesh_pipeline(dev: &Arc<Device>, task: Option<&str>, mesh: &str, fragment: &str) -> Arc<Pipeline> {
        let bound = [
            None,
            None,
            None,
            None,
            Some(shader(dev, VK_SHADER_STAGE_FRAGMENT_BIT, fragment, &[])),
            None,
            task.map(|t| shader(dev, VK_SHADER_STAGE_TASK_BIT_EXT, t, &[])),
            Some(shader(dev, VK_SHADER_STAGE_MESH_BIT_EXT, mesh, &[])),
        ];
        let targets = Targets::new(vec![formats::format_info(VK_FORMAT_R8G8B8A8_UNORM)], None, 1);
        graphics_pipeline(dev, &bound, &targets).expect("the pipeline is made")
    }

    /// The commands the null adapter was given when `pipe` drew the launch `groups` (a render pass of one 4x4 attachment around the draw).
    fn mesh_draw_commands(dev: &Arc<Device>, null: &gpu::testing::NullAdapter, pipe: Arc<Pipeline>, groups: [u32; 3]) -> Vec<gpu::Command> {
        let view = color_image(dev);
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
        let rp = RenderPass::new(dev, vec![att], vec![SubpassDesc { colors: vec![color], ..Default::default() }]).unwrap();
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 1, views: vec![view], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let viewport = VkViewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, minDepth: 0.0, maxDepth: 1.0 };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(&[
            Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![zero_clear()], area, view_areas: Vec::new() },
            Cmd::BindPipeline(pipe.into()),
            Cmd::SetViewport { first: 0, viewports: vec![viewport], with_count: false },
            Cmd::SetScissor { first: 0, scissors: vec![area], with_count: false },
            Cmd::DrawMeshTasks { groups, first: 0 },
            Cmd::EndRenderPass,
        ]);
        ex.finish();
        stream.flush();
        null.submitted().into_iter().flat_map(|l| l.commands).collect()
    }

    #[test]
    fn a_mesh_draw_runs_the_mesh_shader_over_its_workgroups_and_draws_what_it_listed() {
        let (dev, null) = crate::testutil::test_device_with(&[]);
        let pipe = mesh_pipeline(&dev, None, "tri.mesh.spv", "mesh_tri.frag.spv");
        let commands = mesh_draw_commands(&dev, &null, pipe, [3, 1, 1]);
        // The mesh pass is a compute pass of the launch's workgroups ahead of the draw of the list: a record for every corner of the 3
        // primitives (they output data per primitive).
        let dispatch = commands.iter().position(|c| matches!(c, gpu::Command::Dispatch { x: 3, y: 1, z: 1 })).expect("the mesh pass is dispatched");
        let draw = commands.iter().position(|c| matches!(c, gpu::Command::Draw { vertex_count: 9, instance_count: 1, .. })).expect("the list is drawn");
        assert!(dispatch < draw);
    }

    #[test]
    fn an_empty_mesh_launch_draws_nothing() {
        let (dev, null) = crate::testutil::test_device_with(&[]);
        let pipe = mesh_pipeline(&dev, None, "tri.mesh.spv", "mesh_tri.frag.spv");
        let commands = mesh_draw_commands(&dev, &null, pipe, [0, 1, 1]);
        assert!(!commands.iter().any(|c| matches!(c, gpu::Command::Dispatch { .. } | gpu::Command::Draw { .. })));
    }

    #[test]
    fn a_task_shader_runs_ahead_of_the_mesh_shader_and_a_launch_of_nothing_draws_nothing() {
        // (The null adapter reads back zeros: the task workgroups launched no mesh workgroup.)
        let (dev, null) = crate::testutil::test_device_with(&[]);
        let pipe = mesh_pipeline(&dev, Some("tri.task.spv"), "tri.mesh.spv", "mesh_tri.frag.spv");
        let commands = mesh_draw_commands(&dev, &null, pipe, [2, 1, 1]);
        let dispatches: Vec<(u32, u32, u32)> = commands.iter().filter_map(|c| if let gpu::Command::Dispatch { x, y, z } = c { Some((*x, *y, *z)) } else { None }).collect();
        assert_eq!(dispatches.first(), Some(&(2, 1, 1)), "the task pass runs a workgroup per task workgroup: {dispatches:?}");
        assert!(!commands.iter().any(|c| matches!(c, gpu::Command::Draw { .. })));
    }

    fn blend_equation() -> VkColorBlendEquationEXT {
        VkColorBlendEquationEXT {
            srcColorBlendFactor: VK_BLEND_FACTOR_ONE,
            dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            colorBlendOp: VK_BLEND_OP_ADD,
            srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
            dstAlphaBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alphaBlendOp: VK_BLEND_OP_ADD,
        }
    }

    fn advanced(op: VkBlendOp) -> VkColorBlendAdvancedEXT {
        VkColorBlendAdvancedEXT { advancedBlendOp: op, srcPremultiplied: 1, dstPremultiplied: 0, blendOverlap: VK_BLEND_OVERLAP_UNCORRELATED_EXT, clampResults: 0 }
    }

    /// Whether the blending of the one target of a draw is enabled, and its operation, after `commands` set the blend state.
    fn blend_after(commands: &[Cmd]) -> (bool, VkBlendOp) {
        let (dev, _null) = crate::testutil::test_device_with(&[]);
        let pipe = pipeline(&dev, "samplemask.frag.spv", &[]);
        let Kind::Graphics(g) = &pipe.kind else { panic!("a graphics pipeline") };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(commands);
        let blends = ex.effective_blends(g);
        let b = blends[0].as_ref().expect("the attachment has a target");
        let blend = (b.enable, b.equation.colorBlendOp);
        ex.finish();
        blend
    }

    /// Whether the depth test and the stencil test of a pipeline of shader objects can do anything in a rendering to a depth/stencil
    /// image of D24_UNORM_S8_UINT of which the aspects `unused` are not attached.
    fn depth_stencil_tests(unused: VkImageAspectFlags) -> (bool, bool) {
        let (dev, _null) = crate::testutil::test_device_with(&[]);
        let targets = Targets::new(vec![formats::format_info(VK_FORMAT_R8G8B8A8_UNORM)], formats::format_info(VK_FORMAT_D24_UNORM_S8_UINT), 1).with_unused_aspects(unused);
        let pipe = pipeline_for(&dev, "samplemask.frag.spv", &[], &targets);
        let Kind::Graphics(g) = &pipe.kind else { panic!("a graphics pipeline") };
        (g.has_depth, g.has_stencil)
    }

    #[test]
    fn the_tests_of_an_aspect_a_rendering_does_not_attach_do_nothing() {
        assert_eq!(depth_stencil_tests(0), (true, true));
        assert_eq!(depth_stencil_tests(VK_IMAGE_ASPECT_STENCIL_BIT), (true, false));
        assert_eq!(depth_stencil_tests(VK_IMAGE_ASPECT_DEPTH_BIT), (false, true));
    }

    #[test]
    fn an_equation_set_after_the_advanced_operation_of_the_default_state_blends_as_it_says() {
        // (The default dynamic state of a shader object test names an advanced operation; the test then sets its own equation.)
        let blend = blend_after(&[
            Cmd::Dyn(DynCmd::ColorBlendAdvanced { first: 0, values: vec![advanced(VK_BLEND_OP_SRC_EXT)] }),
            Cmd::Dyn(DynCmd::ColorBlendEnable { first: 0, values: vec![true] }),
            Cmd::Dyn(DynCmd::ColorBlendEquation { first: 0, values: vec![blend_equation()] }),
        ]);
        assert_eq!(blend, (true, VK_BLEND_OP_ADD));
    }

    #[test]
    fn an_advanced_operation_set_after_the_equation_is_the_operation_of_the_target() {
        let blend = blend_after(&[
            Cmd::Dyn(DynCmd::ColorBlendEnable { first: 0, values: vec![true] }),
            Cmd::Dyn(DynCmd::ColorBlendEquation { first: 0, values: vec![blend_equation()] }),
            Cmd::Dyn(DynCmd::ColorBlendAdvanced { first: 0, values: vec![advanced(VK_BLEND_OP_SRC_EXT)] }),
        ]);
        assert_eq!(blend, (true, VK_BLEND_OP_SRC_EXT));
    }

    #[test]
    fn an_equation_replaces_the_advanced_operation_of_the_attachments_it_sets_only() {
        let (dev, _null) = crate::testutil::test_device_with(&[]);
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&[
            Cmd::Dyn(DynCmd::ColorBlendAdvanced { first: 0, values: vec![advanced(VK_BLEND_OP_SRC_EXT), advanced(VK_BLEND_OP_SRC_EXT)] }),
            Cmd::Dyn(DynCmd::ColorBlendEquation { first: 1, values: vec![blend_equation()] }),
        ]);
        let ops: Vec<VkBlendOp> = ex.dynamic.blend_advanced.iter().flatten().map(|a| a.advancedBlendOp).collect();
        assert_eq!(ops, vec![VK_BLEND_OP_SRC_EXT, VK_BLEND_OP_ADD]);
        // (What else the command set stays: the pipeline reads the premultiplication of an operation it is given later.)
        assert!(ex.dynamic.blend_advanced.iter().flatten().all(|a| a.srcPremultiplied == 1));
        ex.finish();
    }

    /// A view of the depth of a D32_SFLOAT image a shader can sample, with its image.
    fn depth_view(dev: &Arc<Device>) -> Arc<ImageView> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_D32_SFLOAT;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        // SAFETY: as above.
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_D32_SFLOAT;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_DEPTH_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        ImageView::new(&img, &vi).unwrap()
    }

    /// Plans the draw of a fragment shader that fetches a float texel from a depth image whose range is `range` (none: a plain image):
    /// the executor, the image, and whether the draw reads a copy of the depths, which the image keeps its range for.
    fn depth_fetch_plan(range: Option<(f32, f32)>) -> (bool, bool) {
        let (dev, _null) = crate::testutil::test_device_extended(&[], &["VK_EXT_depth_range_unrestricted"]);
        let binding = VkDescriptorSetLayoutBinding { binding: 0, descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptorCount: 1, stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT, pImmutableSamplers: core::ptr::null() };
        // SAFETY: plain data; the fields that matter are set below.
        let mut lci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = 1;
        lci.pBindings = &binding;
        // SAFETY: `binding` outlives the call.
        let layout = unsafe { DescriptorSetLayout::from_create_info(&dev, &lci).unwrap() };
        let pipe = pipeline(&dev, "depth_fetch.frag.spv", std::slice::from_ref(&layout));
        let view = depth_view(&dev);
        // SAFETY: as above.
        let mut sci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        let set = DescriptorSet::new(&dev, &layout);
        lock(&set.data).slots[0][0] = Descriptor::Image { view: Some(view.clone()), sampler: Some(Sampler::new(&dev, &sci)) };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        if let Some((low, high)) = range {
            ex.cover_depth(view.target(), low, high);
        }
        ex.run(&[Cmd::BindDescriptorSets { bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS, first: 0, sets: vec![Some(set)].into(), dynamic_offsets: Default::default() }]);
        ex.plan_depth_decodes(&pipe, 0);
        let copied = ex.view_snapshots.contains_key(&(0, 0, 0));
        assert_eq!(ex.decoded_depths.contains(&view.target().id), copied);
        // What the draw does with the peers of its images next leaves the image as the plan says.
        ex.sync_peers(&pipe, 0);
        let ranged = view.target().is_ranged();
        ex.finish();
        (copied, ranged)
    }

    #[test]
    fn a_draw_reads_the_depths_of_a_ranged_image_from_a_copy_and_the_image_keeps_its_range() {
        assert_eq!(depth_fetch_plan(Some((0.0, 4.0))), (true, true));
    }

    #[test]
    fn a_plain_depth_image_is_read_as_it_is() {
        assert_eq!(depth_fetch_plan(None), (false, false));
    }

    #[test]
    fn the_copies_of_an_image_a_draw_reads_and_renders_to_are_taken_again_after_a_submission() {
        let (dev, null) = crate::testutil::test_device_with(&[]);
        // A fragment shader that reads the attachment as an input attachment, drawn to that attachment.
        let binding = VkDescriptorSetLayoutBinding { binding: 0, descriptorType: VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, descriptorCount: 1, stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT, pImmutableSamplers: core::ptr::null() };
        // SAFETY: plain data; the fields that matter are set below.
        let mut lci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = 1;
        lci.pBindings = &binding;
        // SAFETY: `binding` outlives the call.
        let layout = unsafe { DescriptorSetLayout::from_create_info(&dev, &lci).unwrap() };
        let pipe = pipeline(&dev, "subpass.frag.spv", std::slice::from_ref(&layout));
        let view = color_image(&dev);
        let set = DescriptorSet::new(&dev, &layout);
        lock(&set.data).slots[0][0] = Descriptor::Image { view: Some(view.clone()), sampler: None };
        let att = AttachmentDesc {
            info: formats::format_info(VK_FORMAT_R8G8B8A8_UNORM).unwrap(),
            samples: 1,
            load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_GENERAL,
            final_layout: VK_IMAGE_LAYOUT_GENERAL,
            skip_transfer: false,
        };
        let color = AttRef { attachment: 0, layout: VK_IMAGE_LAYOUT_GENERAL };
        let rp = RenderPass::new(&dev, vec![att], vec![SubpassDesc { colors: vec![color], ..Default::default() }]).unwrap();
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 1, views: vec![view], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&[
            Cmd::BeginRenderPass { rp, fb, views: Vec::new(), clears: vec![zero_clear()], area, view_areas: Vec::new() },
            Cmd::BindDescriptorSets { bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS, first: 0, sets: vec![Some(set)].into(), dynamic_offsets: Default::default() },
        ]);
        let planned = ex.stream.submissions();
        ex.plan_image_feedback(&pipe, 0);
        let key = (0, 0, 0);
        let first = *ex.view_snapshots.get(&key).expect("the draw reads a copy of the attachment");
        // Nothing was submitted: the copy stays.
        ex.retake_view_copies(&pipe, planned);
        assert_eq!(ex.view_snapshots.get(&key), Some(&first));
        // The passes ahead of the draw submitted the commands so far: the submission, in the middle of the draw, keeps the copy (the
        // draw may bind it still), and the copy is taken again for what the submitted passes did to the image.
        ex.flush_stream();
        assert!(!null.released().contains(&Resource::TextureView(first)));
        ex.retake_view_copies(&pipe, planned);
        let second = *ex.view_snapshots.get(&key).expect("the copy is taken again");
        assert_ne!(first, second);
        assert!(!null.released().contains(&Resource::TextureView(second)));
        ex.finish();
    }

    #[test]
    fn a_command_buffer_of_many_passes_is_submitted_in_parts() {
        let (dev, null) = crate::testutil::test_device_with(&[]);
        let view = color_image(&dev);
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
        let rp = RenderPass::new(&dev, vec![att], vec![SubpassDesc { colors: vec![color], ..Default::default() }]).unwrap();
        let fb = Arc::new(Framebuffer { width: 4, height: 4, layers: 1, views: vec![view], imageless: false });
        let area = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 4, height: 4 } };
        let count = gpu::ENCODED_PASS_LIMIT as usize + 100;
        let mut cmds = Vec::new();
        for _ in 0..count {
            cmds.push(Cmd::BeginRenderPass { rp: rp.clone(), fb: fb.clone(), views: Vec::new(), clears: vec![zero_clear()], area, view_areas: Vec::new() });
            cmds.push(Cmd::EndRenderPass);
        }
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.run(&cmds);
        // The stream asked to be submitted when it held the limit of passes, and the executor did, with no command buffer end in sight.
        assert!(ex.stream.submissions() >= 1);
        ex.finish();
        stream.flush();
        let lists = null.submitted();
        assert!(lists.len() >= 2);
        let passes = lists.iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, gpu::Command::BeginRenderPass(_))).count();
        // (The pass that was open at the cut goes on in a pass of the next submission.)
        assert!((count..=count + lists.len() - 1).contains(&passes), "{passes} passes for {count} in {} submissions", lists.len());
    }

    #[test]
    fn the_bias_clamp_of_a_ranged_depth_image_is_in_its_range() {
        let (dev, _null) = crate::testutil::test_device_with(&[]);
        let targets = Targets::new(vec![formats::format_info(VK_FORMAT_R8G8B8A8_UNORM)], formats::format_info(VK_FORMAT_D32_SFLOAT), 1);
        let pipe = pipeline_for(&dev, "samplemask.frag.spv", &[], &targets);
        let Kind::Graphics(g) = &pipe.kind else { panic!("a graphics pipeline") };
        let mut key = VariantKey::default_for(g);
        key.bias = (7, 1.0f32.to_bits(), 0.5f32.to_bits());
        let mut specs = vec![(key, 0, false)];
        Exec::range_bias_clamp(g, &mut specs, 0.5, 4.0);
        // (The count and the slope stay: the steps and the slope's part scale with the stored depth.)
        assert_eq!(specs[0].0.bias, (7, 1.0f32.to_bits(), 0.125f32.to_bits()));
        assert!(specs[0].0.bias_ranged);
    }
}
