//! The subpasses drawn into natively multisampled stand-ins (see [`crate::native_ms`]): which subpasses may be, entering and leaving
//! them, and bringing the texels of the images up to date where something else uses them.

use super::*;
use crate::native_ms::{self as nms, Fresh};

/// An attachment of a natively multisampled subpass: the subpass renders to `stand`, a view of the stand-in of `orig`'s image.
pub(super) struct NativeAtt {
    pub(super) idx: usize,
    pub(super) orig: Arc<ImageView>,
}

impl Exec<'_> {
    /// Whether the active subpass renders into stand-ins (its draws are made once, with the pipelines' 4-sample variants).
    pub(super) fn native_active(&self) -> bool {
        self.rp.as_ref().is_some_and(|a| !a.native.is_empty())
    }

    /// The `VariantKey::native_ms` of a draw of `g` (0 outside a native subpass).
    pub(super) fn native_key(&self, g: &crate::pipeline::Graphics) -> u32 {
        if !self.native_active() {
            return 0;
        }
        0x100 | (self.effective_sample_mask(g) as u32 & 0xF)
    }

    /// Whether the draws of `pipe` may be made into stand-ins: what they draw to each sample is what WebGPU's multisampled rasterization
    /// draws (see [`crate::native_ms`]), and nothing they do reads or writes the attachments sample by sample.
    fn pipe_native_ok(&self, pipe: &Pipeline) -> Result<(), &'static str> {
        use crate::descriptor::EntryKind::*;
        let Kind::Graphics(g) = &pipe.kind else { return Err("not a graphics pipeline") };
        let d = &g.dynamic;
        let reads_only = pipe.groups.iter().all(|gs| {
            !gs.arena_writable
                && gs.entries.iter().all(|e| match e.kind {
                    UniformBuffer | SampledImage | CombinedImageSampler | Sampler | UniformTexelBuffer => true,
                    StorageBuffer => !e.writable,
                    _ => false,
                })
        });
        if !reads_only || pipe.arena_buffers {
            return Err("pipeline: stores or descriptors other than reads");
        }
        if !g.fs_sample_free {
            return Err("pipeline: fragment shader reads samples (builtins, input attachments, interpolateAt)");
        }
        if g.samples != nms::SAMPLES || d.rasterization_samples {
            return Err("pipeline: rasterization samples");
        }
        if g.sample_shading || g.writes_sample_mask || g.static_alpha_to_coverage || d.alpha_to_coverage || g.static_alpha_to_one || d.alpha_to_one {
            return Err("pipeline: sample shading, sample mask output, alpha to coverage or one");
        }
        if g.static_coverage_to_color || d.coverage_to_color || g.static_sample_locations_enable || d.sample_locations_enable {
            return Err("pipeline: coverage to color or sample locations");
        }
        if g.line_coord || g.conservative || d.conservative_mode || g.early.is_some() || g.post_depth || g.serial_prims || g.ms_once || g.sample_mask_offsets {
            return Err("pipeline: line styles, conservative rasterization, early tests, ordered primitives or effects once");
        }
        if g.geom.is_some() || g.tess.is_some() || g.mesh.is_some() || g.xfb.is_some() || g.vs_capture || g.exports_stencil || g.routes_layer || g.routes_viewport {
            return Err("pipeline: geometry, tessellation, mesh, transform feedback, captures, stencil export or routing");
        }
        let triangles = matches!(g.static_topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);
        if !triangles || d.primitive_topology || g.static_polygon != VK_POLYGON_MODE_FILL || d.polygon_mode {
            return Err("pipeline: not filled triangles");
        }
        let advanced = g.static_targets.iter().flatten().any(|t| t.enable && crate::pipeline::is_advanced_op(t.equation.colorBlendOp));
        if g.static_logic.is_some() || d.logic_op_enable || g.static_bounds.is_some() || d.depth_bounds_test_enable || advanced || d.color_blend_equation || d.color_blend_advanced {
            return Err("pipeline: logic op, depth bounds, advanced blending or shading rate");
        }
        // (A pipeline rate of one pixel whose combiners keep it shades single pixels, whatever the primitives ask: see `crate::fsr::words`.)
        if d.fragment_shading_rate || crate::fsr::words(g.static_fragment_rate, None, nms::SAMPLES, false)[0] != 0 {
            return Err("pipeline: coarse shading rate");
        }
        Ok(())
    }

    /// Whether the commands of the subpass from `cmds` on (to its end, or to the end of a secondary command buffer: `None`) draw with
    /// pipelines that may draw into stand-ins only, and do nothing else that works on the samples one by one (attachment clears, queries,
    /// shader objects, generated commands, transform feedback, mesh draws). `cur`: the bound graphics pipeline.
    fn scan_native(&self, cmds: &[Cmd], cur: &mut Option<Arc<Pipeline>>) -> Option<bool> {
        for c in cmds {
            match c {
                Cmd::NextSubpass | Cmd::EndRenderPass => return Some(true),
                Cmd::BindPipeline(p) if p.bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS => *cur = Some(p.arc()),
                Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DrawIndirect { .. } | Cmd::DrawIndexedIndirect { .. } | Cmd::DrawIndirectCount { .. } => {
                    if let Err(why) = cur.as_ref().map_or(Err("draw without a pipeline"), |p| self.pipe_native_ok(p)) {
                        SCAN_REASON.with(|r| r.set(why));
                        return Some(false);
                    }
                }
                Cmd::ExecuteCommands(list) => {
                    for r in list {
                        if self.scan_native(&r.cmds, cur) == Some(false) {
                            return Some(false);
                        }
                    }
                }
                Cmd::BindShaders(_)
                | Cmd::ClearAttachments { .. }
                | Cmd::BeginQuery { .. }
                | Cmd::BeginQueryIndexed { .. }
                | Cmd::BeginXfb { .. }
                | Cmd::DrawByteCount { .. }
                | Cmd::DrawMeshTasks { .. }
                | Cmd::DrawMeshTasksIndirect { .. }
                | Cmd::DrawMeshTasksIndirectCount { .. }
                | Cmd::ExecuteGenerated(_)
                | Cmd::ExecuteGeneratedNv(_)
                | Cmd::SetAttachmentLocations(_) => {
                    SCAN_REASON.with(|r| r.set("clears, queries, shader objects, mesh draws, generated commands or locations in the subpass"));
                    return Some(false);
                }
                _ => {}
            }
        }
        None
    }

    /// The attachments of the active subpass that it renders to (color and depth/stencil), if the subpass may be drawn into their
    /// stand-ins: every one a view of all of an image that may have one ([`nms::image_ok`]), the subpass one of a single view, layer and
    /// group of targets whose render area is the whole framebuffer, without input attachments, without queries or transform feedback
    /// counting in it, and every draw of it one [`Exec::pipe_native_ok`] allows (`rest`: the commands after its start).
    pub(super) fn native_plan(&self, rest: &[Cmd]) -> Option<Vec<usize>> {
        if !nms::enabled() || self.subpass_samples() <= 1 {
            return None;
        }
        let plan = self.plan_why(rest);
        if times::on() {
            note(plan.as_ref().err().copied().unwrap_or("native"));
        }
        diag(&match &plan {
            Ok(_) => "native multisampled subpass".to_string(),
            Err(why) => format!("multisampled subpass drawn by sample: {why}"),
        });
        plan.ok()
    }

    fn plan_why(&self, rest: &[Cmd]) -> Result<Vec<usize>, &'static str> {
        if self.gfx_shaders {
            return Err("shader objects");
        }
        let a = self.rp.as_ref().ok_or("no pass")?;
        let sp = a.rp.subpasses.get(a.subpass).ok_or("no subpass")?;
        if !a.rp.renders_to_attachments(a.subpass) {
            return Err("subpass without attachments");
        }
        if sp.view_mask != 0 || a.fb.layers > 1 {
            return Err("views or layers");
        }
        if sp.custom_resolve || sp.rate.is_some() || sp.unused_aspects != 0 || a.rp.density.is_some() {
            return Err("custom resolve, rate or density map, unused aspects");
        }
        if !a.single.is_empty() || !a.fits.is_empty() || sp.single_samples > 1 {
            return Err("multisampled render to single-sampled, or attachment fits");
        }
        if sp.inputs.iter().any(|r| r.used().is_some()) {
            return Err("input attachments");
        }
        if self.subpass_groups().len() != 1 {
            return Err("groups of color targets");
        }
        if a.area_is_partial(0, a.fb.width, a.fb.height) {
            return Err("partial render area");
        }
        if self.open_query.is_some() || self.stats_fragments.is_some() || self.xfb.is_some() || self.statistics_queries_active() || Self::query_set_in(rest).is_some() {
            return Err("queries or transform feedback");
        }
        let e = &self.dev.enabled;
        let mut used: Vec<usize> = sp.colors.iter().chain(sp.depth.iter()).filter_map(|r| r.used()).collect();
        let n = used.len();
        used.sort_unstable();
        used.dedup();
        if used.is_empty() || used.len() != n {
            return Err("no attachment, or one twice");
        }
        for &idx in &used {
            let v = a.views.get(idx).ok_or("unbound attachment")?;
            let img = &v.image;
            // (Attachments of one size, the framebuffer's: no stand-ins of their own for a size, see `Exec::enter_fit`.)
            let sized = (img.extent.width, img.extent.height) == (a.fb.width, a.fb.height);
            let whole = sized && v.alias.is_none() && v.planes.is_empty() && v.whole.is_none() && !v.shared_exponent && v.base_layer == 0 && v.layer_count == 1 && v.base_mip == 0 && v.info.gpu == img.info.gpu;
            // (A float depth that may hold depths beyond 0 to 1 is stored in a range of its own: the layered images do that.)
            let ranged = img.info.gpu.has_depth() && e.has_extension("VK_EXT_depth_range_unrestricted") && crate::depthrange::can_range(img);
            if !whole || ranged {
                return Err("attachment view of part of its image, another size or format, or a ranged depth");
            }
            if a.rp.attachments[idx].samples != nms::SAMPLES {
                return Err("attachment samples");
            }
            nms::image_ok(img)?;
        }
        let mut cur = self.gfx.clone();
        if self.scan_native(rest, &mut cur) == Some(false) {
            return Err(SCAN_REASON.with(|r| r.get()));
        }
        Ok(used)
    }

    /// Begins the active subpass in the stand-ins of the attachments `used` ([`Exec::native_plan`]). Before the subpass's first pass.
    pub(super) fn enter_native(&mut self, used: Vec<usize>) {
        let Some(a) = self.rp.as_ref() else { return };
        let mut plan: Vec<(usize, Arc<ImageView>, Arc<ImageView>, bool)> = Vec::new();
        for idx in used {
            let orig = a.views[idx].clone();
            let Some(stand) = nms::stand_in(&orig.image) else {
                self.layers_for_subpass();
                return;
            };
            // SAFETY: plain data; the fields that matter are set below (the identity mapping is all zeros).
            let mut vi: VkImageViewCreateInfo = unsafe { std::mem::zeroed() };
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = orig.info.vk;
            vi.subresourceRange = VkImageSubresourceRange { aspectMask: orig.aspect_mask, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
            let Ok(view) = ImageView::new(&stand, &vi) else {
                self.layers_for_subpass();
                return;
            };
            // The stand-in starts with the image's texels when the subpass's first pass loads them.
            let att = &a.rp.attachments[idx];
            let first = !a.started && a.rp.first_use[idx] as usize == a.subpass;
            let defined = att.initial_layout != VK_IMAGE_LAYOUT_UNDEFINED;
            let loads = |op| matches!(load_op(op, (), first, defined), LoadOp::Load);
            let g = att.info.gpu;
            let keeps = if g.has_depth() || g.has_stencil() { (g.has_depth() && loads(att.load_op)) || (g.has_stencil() && loads(att.stencil_load_op)) } else { loads(att.load_op) };
            plan.push((idx, orig, view, keeps));
        }
        let mut native = Vec::new();
        for (idx, orig, view, keeps) in plan {
            if keeps && nms::upload(self.dev, self.stream, &orig.image) && times::on() {
                note("uploads");
            }
            // (The subpass writes the stand-in from here on: its texels are the newer ones.)
            nms::set_fresh(&orig.image, Fresh::StandIn);
            if let Some(a) = self.rp.as_mut() {
                a.views[idx] = view;
            }
            native.push(NativeAtt { idx, orig });
        }
        if let Some(a) = self.rp.as_mut() {
            a.native = native;
        }
    }

    /// Ends the stand-ins of a native subpass: the attachments are the images again, and those the subpass resolves have their sample
    /// layers brought up to date for the resolves to read.
    pub(super) fn leave_native(&mut self) {
        let Some(native) = self.rp.as_mut().map(|a| std::mem::take(&mut a.native)).filter(|n| !n.is_empty()) else { return };
        let mut resolved: Vec<usize> = Vec::new();
        if let Some(a) = self.rp.as_mut() {
            for n in &native {
                a.views[n.idx] = n.orig.clone();
            }
            if let Some(sp) = a.rp.subpasses.get(a.subpass) {
                for (i, r) in sp.resolves.iter().enumerate() {
                    if let (Some(_), Some(ci)) = (r.used(), sp.colors.get(i).and_then(|c| c.used())) {
                        resolved.push(ci);
                    }
                }
                if let (Some(_), Some(d)) = (sp.depth_resolve.as_ref().and_then(|dr| dr.attachment.used()), sp.depth.and_then(|d| d.used())) {
                    resolved.push(d);
                }
            }
        }
        for n in &native {
            if resolved.contains(&n.idx) && nms::download(self.dev, self.stream, &n.orig.image) && times::on() {
                note("downloads for subpass resolves");
            }
        }
    }

    /// A subpass drawn sample by sample: the images of its attachments whose stand-ins hold newer texels have them copied to their
    /// sample layers, and the layers of those it renders to (or resolves into) are the newer from here on.
    pub(super) fn layers_for_subpass(&mut self) {
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let written: Vec<usize> = sp.colors.iter().chain(sp.depth.iter()).chain(sp.resolves.iter()).chain(sp.depth_resolve.iter().map(|d| &d.attachment)).filter_map(|r| r.used()).collect();
        let read: Vec<usize> = sp.inputs.iter().filter_map(|r| r.used()).collect();
        let images: Vec<(Arc<Image>, bool)> = written
            .iter()
            .map(|&i| (i, true))
            .chain(read.iter().map(|&i| (i, false)))
            .filter_map(|(i, w)| a.views.get(i).map(|v| (v.image.clone(), w)))
            .filter(|(img, _)| img.samples == nms::SAMPLES)
            .collect();
        for (img, writes) in images {
            if nms::download(self.dev, self.stream, &img) && times::on() {
                note("downloads for subpasses drawn by sample");
            }
            if writes {
                nms::set_fresh(&img, Fresh::Layers);
            }
        }
    }

    /// Before a command outside render passes that reads or writes images: the images it reads have their sample layers brought up
    /// to date, and those it writes have them made the newer texels.
    pub(super) fn native_before(&mut self, c: &Cmd) {
        let (reads, writes): (Vec<&Arc<Image>>, Vec<&Arc<Image>>) = match c {
            Cmd::CopyImage { src, dst, .. } | Cmd::BlitImage { src, dst, .. } => (vec![src], vec![dst]),
            Cmd::CopyImageToBuffer { src, .. } => (vec![src], vec![]),
            Cmd::CopyBufferToImage { dst, .. } | Cmd::CopyMemoryToImageIndirect { dst, .. } => (vec![], vec![dst]),
            Cmd::ClearColorImage { image, .. } | Cmd::ClearDepthStencilImage { image, .. } => (vec![], vec![image]),
            // (A resolve reads the stand-in itself where it can: see `Cmd::ResolveImage`.)
            _ => return,
        };
        for img in reads.into_iter().chain(writes.iter().copied()) {
            if img.samples == nms::SAMPLES {
                // (A write of part of the image keeps the rest: the layers have all of it first.)
                if nms::download(self.dev, self.stream, img) && times::on() {
                    note("downloads for transfers");
                }
            }
        }
        for img in writes {
            if img.samples == nms::SAMPLES {
                nms::set_fresh(img, Fresh::Layers);
            }
        }
    }

    /// `vkCmdResolveImage` of the region `r` of `src`: from its stand-in when that holds its texels and the resolve is one a WebGPU pass
    /// makes ([`nms::resolve`]), else from its sample layers (brought up to date first).
    pub(super) fn resolve_image_native(&mut self, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageResolve, mode: &crate::command::ResolveMode) {
        if src.samples == nms::SAMPLES {
            if nms::resolve(self.dev, self.stream, src, dst, r, mode) {
                if times::on() {
                    note("native image resolves");
                }
                return;
            }
            if nms::download(self.dev, self.stream, src) && times::on() {
                note("downloads for image resolves");
            }
        }
        self.resolve_image(src, dst, r, mode);
    }
}

thread_local! {
    /// Why the last scan refused its subpass.
    static SCAN_REASON: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

/// What became of the multisampled subpasses (`VK_TWILIGHT_EXEC_TIMES`): native, or why not, and the copies.
static NOTES: std::sync::Mutex<Vec<(&'static str, u64)>> = std::sync::Mutex::new(Vec::new());

pub(super) fn note(what: &'static str) {
    let mut n = lock(&NOTES);
    match n.iter_mut().find(|(w, _)| *w == what) {
        Some((_, c)) => *c += 1,
        None => n.push((what, 1)),
    }
}

/// The line `times` prints.
pub(super) fn stats_line() -> String {
    let mut line = String::from("Twilight: multisampled subpasses:");
    let mut n = lock(&NOTES);
    n.sort_by(|a, b| b.1.cmp(&a.1));
    for (w, c) in n.drain(..) {
        line.push_str(&format!(" {w} {c};"));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::native_ms::{self as nms, Fresh};
    use gpu::testing::NullAdapter;

    fn image(dev: &Arc<Device>, format: VkFormat, samples: VkSampleCountFlagBits, usage: VkImageUsageFlags) -> Arc<Image> {
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: 4, height: 4, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 16, 0), 0), VK_SUCCESS);
        img
    }

    const COLOR: VkImageUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const DEPTH: VkImageUsageFlags = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    fn run(dev: &Arc<Device>, cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    fn commands(null: &NullAdapter) -> Vec<gpu::Command> {
        null.submitted().iter().flat_map(|l| l.commands.iter().cloned()).collect()
    }

    fn count(null: &NullAdapter, f: impl Fn(&gpu::Command) -> bool) -> usize {
        commands(null).iter().filter(|c| f(c)).count()
    }

    fn whole_copy(aspect: VkImageAspectFlags) -> VkImageCopy {
        let sub = VkImageSubresourceLayers { aspectMask: aspect, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 };
        VkImageCopy { srcSubresource: sub, srcOffset: VkOffset3D { x: 0, y: 0, z: 0 }, dstSubresource: sub, dstOffset: VkOffset3D { x: 0, y: 0, z: 0 }, extent: VkExtent3D { width: 4, height: 4, depth: 1 } }
    }

    #[test]
    fn only_images_that_attachments_and_transfers_use_have_stand_ins() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert!(nms::image_ok(&image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, COLOR)).is_ok());
        assert!(nms::image_ok(&image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT, DEPTH)).is_ok());
        assert!(nms::image_ok(&image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, COLOR | VK_IMAGE_USAGE_SAMPLED_BIT)).is_err());
        assert!(nms::image_ok(&image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT, COLOR)).is_err());
        assert!(nms::image_ok(&image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, COLOR)).is_err());
    }

    #[test]
    fn a_copy_of_an_image_whose_stand_in_is_newer_reads_the_samples_out_of_it_first() {
        let (dev, null) = crate::testutil::test_device_null();
        let (src, dst) = (image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, COLOR), image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, COLOR));
        let stand = nms::stand_in(&src).expect("a stand-in");
        assert_eq!(stand.samples, 1);
        assert_eq!(nms::fresh(&src), Fresh::Layers, "a new stand-in holds nothing yet");
        nms::set_fresh(&src, Fresh::StandIn);
        let copy = || Cmd::CopyImage { src: src.clone(), dst: dst.clone(), regions: vec![whole_copy(VK_IMAGE_ASPECT_COLOR_BIT)] };
        run(&dev, &[copy(), copy()]);
        // (A pass for each sample layer, once: the layers are up to date after the first copy.)
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::BeginRenderPass(_))), 4);
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::Draw { .. })), 4);
        assert_eq!(nms::fresh(&src), Fresh::Same);
        // (The stand-in's texture has the 4 samples.)
        assert!(null.created_textures().iter().any(|(_, d)| d.sample_count == 4 && d.label.contains("stand-in")));
        assert!(null.shaders().iter().any(|w| w.contains("texture_multisampled_2d<f32>")));
    }

    #[test]
    fn the_depth_and_stencil_of_a_stand_in_are_drawn_out_sample_by_sample_and_bit_by_bit() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT, DEPTH);
        nms::stand_in(&img).expect("a stand-in");
        nms::set_fresh(&img, Fresh::StandIn);
        {
            let mut stream = lock(&dev.stream);
            assert!(nms::download(&dev, &mut stream, &img));
            assert!(!nms::download(&dev, &mut stream, &img));
            stream.flush();
        }
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::BeginRenderPass(_))), 4);
        // (The depth, then a draw for each of the stencil's eight bits, in each sample's pass.)
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::Draw { .. })), 4 * 9);
    }

    #[test]
    fn a_stand_in_is_filled_from_the_layers_by_one_pass_shaded_per_sample() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, COLOR);
        nms::stand_in(&img).expect("a stand-in");
        // (Something wrote the layers.)
        run(&dev, &[Cmd::ClearColorImage { image: img.clone(), color: unsafe { core::mem::zeroed() }, ranges: vec![VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 }] }]);
        assert_eq!(nms::fresh(&img), Fresh::Layers);
        let before = count(&null, |c| matches!(c, gpu::Command::BeginRenderPass(_)));
        {
            let mut stream = lock(&dev.stream);
            assert!(nms::upload(&dev, &mut stream, &img));
            stream.flush();
        }
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::BeginRenderPass(_))) - before, 1);
        assert!(null.shaders().iter().any(|w| w.contains("@builtin(sample_index)")));
        assert_eq!(nms::fresh(&img), Fresh::Same);
    }

    #[test]
    fn a_whole_resolve_of_a_newer_stand_in_is_a_pass_that_resolves_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let src = image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, COLOR);
        let dst = image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, COLOR);
        nms::stand_in(&src).expect("a stand-in");
        nms::set_fresh(&src, Fresh::StandIn);
        let sub = VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 };
        let whole = VkImageResolve { srcSubresource: sub, srcOffset: VkOffset3D { x: 0, y: 0, z: 0 }, dstSubresource: sub, dstOffset: VkOffset3D { x: 0, y: 0, z: 0 }, extent: VkExtent3D { width: 4, height: 4, depth: 1 } };
        let mode = || crate::command::ResolveMode { color: VK_RESOLVE_MODE_AVERAGE_BIT, depth: VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, stencil: VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, flags: 0 };
        run(&dev, &[Cmd::ResolveImage { src: src.clone(), dst: dst.clone(), regions: vec![whole], mode: mode() }]);
        let resolves = commands(&null)
            .iter()
            .filter(|c| matches!(c, gpu::Command::BeginRenderPass(d) if d.color.iter().flatten().any(|a| a.resolve_target.is_some())))
            .count();
        assert_eq!(resolves, 1);
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::Draw { .. })), 0);
        // (The stand-in stays the newer: nothing was read out of it.)
        assert_eq!(nms::fresh(&src), Fresh::StandIn);
        // A part of it is resolved from the layers, brought up to date first.
        let mut part = whole;
        part.extent = VkExtent3D { width: 2, height: 2, depth: 1 };
        run(&dev, &[Cmd::ResolveImage { src: src.clone(), dst, regions: vec![part], mode: mode() }]);
        assert_eq!(nms::fresh(&src), Fresh::Same);
        assert_eq!(count(&null, |c| matches!(c, gpu::Command::Draw { .. })), 4 + 1);
    }

    #[test]
    fn a_depth_or_stencil_aspect_resolves_into_an_image_of_another_format_that_has_it() {
        // (`VK_KHR_maintenance10`: D16 into D16S8 and back, S8 into D24S8: one draw for a depth, two for each stencil bit.)
        let (dev, null) = crate::testutil::test_device_null();
        let mode = crate::command::ResolveMode { color: VK_RESOLVE_MODE_NONE, depth: VK_RESOLVE_MODE_MAX_BIT, stencil: VK_RESOLVE_MODE_MIN_BIT, flags: 0 };
        let resolve = |src: VkFormat, dst: VkFormat, aspect: VkImageAspectFlags| {
            let (src, dst) = (image(&dev, src, VK_SAMPLE_COUNT_4_BIT, DEPTH), image(&dev, dst, VK_SAMPLE_COUNT_1_BIT, DEPTH));
            let sub = VkImageSubresourceLayers { aspectMask: aspect, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 };
            let r = VkImageResolve { srcSubresource: sub, srcOffset: VkOffset3D { x: 0, y: 0, z: 0 }, dstSubresource: sub, dstOffset: VkOffset3D { x: 0, y: 0, z: 0 }, extent: VkExtent3D { width: 4, height: 4, depth: 1 } };
            let before = count(&null, |c| matches!(c, gpu::Command::Draw { .. }));
            run(&dev, &[Cmd::ResolveImage { src, dst, regions: vec![r], mode }]);
            count(&null, |c| matches!(c, gpu::Command::Draw { .. })) - before
        };
        assert_eq!(resolve(VK_FORMAT_D16_UNORM, VK_FORMAT_D16_UNORM_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT), 1);
        assert_eq!(resolve(VK_FORMAT_D16_UNORM_S8_UINT, VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT), 1);
        assert_eq!(resolve(VK_FORMAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT), 16);
        // (An aspect the target lacks resolves nothing.)
        assert_eq!(resolve(VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_STENCIL_BIT), 0);
    }
}
