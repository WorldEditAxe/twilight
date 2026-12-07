//! The draw framebuffer as render targets for a draw: stand-ins for framebuffers without attachments and for
//! attachments larger than the framebuffer. Port of the draw-side parts of `src/gl/framebuffers/targets.ts`
//! (`fbTargets`, `syncProxies`); the attachment views themselves are `framebuffers/targets.rs`.

use gpu::{texture_usage, Command, Extent3d, Origin3d, TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureViewDesc};

use crate::passes::{BlitSource, BlitTarget, SampleKind};

use crate::draw::ColorKind;
use crate::enums::*;
use crate::framebuffers::{AttachmentProxy, ColorTarget, DrawTargets};
use crate::{Context, GlResult};

impl Context {
    /// The render targets of the draw framebuffer for a draw (TS `fbTargets(drawFramebuffer)`):
    /// `GL_INVALID_FRAMEBUFFER_OPERATION` when it is incomplete. Substituted targets of logic-op / early-test
    /// redirects are returned as they are.
    pub(crate) fn draw_render_targets(&mut self) -> GlResult<DrawTargets> {
        if let Some(r) = &self.draw.logic_op_redirect {
            return Ok(r.clone());
        }
        if let Some(r) = &self.draw.early_tests_redirect {
            return Ok(r.clone());
        }
        if let Some(r) = &self.draw.tile_redirect {
            return Ok(r.clone());
        }
        let fb = self.framebuffers.draw;
        if let (0, Some(k)) = (fb, self.draw.default_split) {
            return self.fb_targets_split(0, self.draw.layer_override, self.draw.ms_sample.unwrap_or(0), k);
        }
        let mut t = self.fb_targets_sample(fb, self.draw.layer_override, self.draw.ms_sample.unwrap_or(0))?;
        // Emulated multisample attachments (phase 2 sets `ms_emu`; per-sample targets: `fb_targets_sample`, used by
        // `ms_emulation.rs`).
        // ARB_framebuffer_no_attachments: WebGPU passes need an attachment; a write-masked stand-in of the default
        // size (and sample count: single-sample for the emulated multisample counts) rasterizes the draw.
        if t.colors.iter().all(Option::is_none) && t.depth.is_none() && t.width > 0 && t.height > 0 {
            let samples1 = if t.ms_emu == 0 && self.fb_sample_info(fb).0 == 4 { 4 } else { 1 };
            let key = format!("{}x{}x{samples1}", t.width, t.height);
            let (tex, view) = match self.draw.no_attachment_targets.get(&key) {
                Some(x) => *x,
                None => {
                    let tex = self.adapter.create_texture(&TextureDesc {
                        label: "no-attachment framebuffer",
                        size: Extent3d::d2(t.width, t.height),
                        mip_level_count: 1,
                        sample_count: samples1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::R8Unorm,
                        usage: texture_usage::RENDER_ATTACHMENT,
                        view_formats: Vec::new(),
                    });
                    let view = self.adapter.create_texture_view(tex, &TextureViewDesc::default());
                    self.draw.no_attachment_targets.insert(key.clone(), (tex, view));
                    (tex, view)
                }
            };
            if let Some(info) = self.format_of(GL_R8) {
                t.colors = vec![Some(ColorTarget {
                    view,
                    depth_slice: None,
                    format: TextureFormat::R8Unorm,
                    texture: tex,
                    info,
                    level: 0,
                    layer: 0,
                    resolve: None,
                    no_alpha: false,
                    width: t.width,
                    height: t.height,
                    kind: ColorKind::Float,
                    blendable: true,
                    norm: None,
                    no_write: true,
                })];
                t.samples = samples1;
                t.key = format!("{}|none{key}", t.key);
            }
            return Ok(t);
        }
        if t.ms_emu > 0 {
            return Ok(t);
        }
        // Differently sized attachments (GL 4.6 9.4.2: the framebuffer is their intersection): rendered through
        // stand-ins of the framebuffer size.
        let packed = t.colors.iter().flatten().any(|c| crate::formats::packed_render_target(&c.info));
        if t.samples == 1 && (packed || !t.uniform_size) {
            self.attach_proxies(&mut t)?;
        }
        Ok(t)
    }

    /// The targets of `fb` for a clear: like [`Context::fb_targets_sample`], but GL_RGB9_E5 attachments (not renderable)
    /// go through their rgba16float stand-ins (the other stand-ins are not needed: clears work per attachment size).
    pub(crate) fn fb_targets_for_clear(&mut self, fb: u32, layer: Option<u32>, sample: u32) -> GlResult<DrawTargets> {
        let mut t = self.fb_targets_sample(fb, layer, sample)?;
        if t.ms_emu == 0 && t.samples == 1 && t.proxies.is_empty() && t.colors.iter().flatten().any(|c| crate::formats::packed_render_target(&c.info)) {
            self.attach_proxies(&mut t)?;
        }
        Ok(t)
    }

    /// Replaces the attachments that are not of the framebuffer's size by stand-ins of that size (TS `fbTargets`,
    /// the `proxies` part). The contents are copied in before each pass and out after it ([`Context::begin_pass`]).
    /// GL_RGB9_E5 color attachments (not renderable in WebGPU) are rendered through rgba16float stand-ins.
    pub(crate) fn attach_proxies(&mut self, t: &mut DrawTargets) -> GlResult<()> {
        let (w, h) = (t.width, t.height);
        let mut proxies: Vec<AttachmentProxy> = Vec::new();
        for i in 0..t.colors.len() {
            let Some(c) = t.colors[i] else { continue };
            let pack = crate::formats::packed_render_target(&c.info);
            if !pack && (c.width, c.height) == (w, h) {
                continue;
            }
            let z = c.depth_slice.unwrap_or(c.layer);
            let stand_format = if pack { TextureFormat::Rgba16Float } else { c.info.gpu };
            let (proxy, view) = self.attachment_proxy(c.texture, c.level, z, w, h, c.format, stand_format, pack, false);
            proxies.push(AttachmentProxy {
                proxy,
                real: c.texture,
                format: c.format,
                level: c.level,
                z,
                real_width: c.width,
                real_height: c.height,
                depth: false,
                pack,
                is_3d: c.depth_slice.is_some(),
                split: None,
                combined: stand_format,
            });
            t.colors[i] = Some(if pack {
                ColorTarget { texture: proxy, view, format: TextureFormat::Rgba16Float, kind: ColorKind::Float, blendable: true, no_alpha: c.info.components < 4, norm: if c.info.kind == crate::formats::ComponentKind::Snorm { Some(crate::framebuffers::NormKind::Snorm) } else { c.norm }, depth_slice: None, level: 0, layer: 0, width: w, height: h, ..c }
            } else {
                ColorTarget { texture: proxy, view, depth_slice: None, level: 0, layer: 0, width: w, height: h, ..c }
            });
        }
        if let Some(d) = t.depth.filter(|d| (d.width, d.height) != (w, h)) {
            let (proxy, view) = self.attachment_proxy(d.texture, d.level, d.layer, w, h, d.format, d.format, false, true);
            proxies.push(AttachmentProxy { proxy, real: d.texture, format: d.format, level: d.level, z: d.layer, real_width: d.width, real_height: d.height, depth: true, pack: false, is_3d: false, split: None, combined: d.format });
            t.depth = Some(crate::framebuffers::DepthTarget { texture: proxy, view, level: 0, layer: 0, width: w, height: h, ..d });
        }
        t.key = format!("{}|proxy{w}x{h}", t.key);
        for c in t.colors.iter().flatten() {
            t.key.push_str(&format!("|{}", c.view.0));
        }
        if let Some(d) = t.depth {
            t.key.push_str(&format!("|{}", d.view.0));
        }
        // (The split depth / stencil pairs of the targets are kept: `fb_targets_sample` made them.)
        t.proxies.extend(proxies);
        Ok(())
    }

    /// The stand-in texture and view of an attachment (`stand` of the TS): cached by attachment and size.
    #[allow(clippy::too_many_arguments)]
    fn attachment_proxy(&mut self, real: gpu::TextureId, level: u32, z: u32, w: u32, h: u32, format: TextureFormat, real_format: TextureFormat, pack: bool, depth: bool) -> (gpu::TextureId, gpu::TextureViewId) {
        let key = format!("{}:{}:{z}:{w}x{h}:{}", real.0, level, format.as_str());
        if let Some(x) = self.draw.attachment_proxies.get(&key) {
            return *x;
        }
        let proxy = self.adapter.create_texture(&TextureDesc {
            label: "attachment stand-in",
            size: Extent3d::d2(w, h),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: real_format,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST | if pack { texture_usage::STORAGE_BINDING } else { 0 },
            view_formats: if format != real_format && !pack { vec![format] } else { Vec::new() },
        });
        let view = self.adapter.create_texture_view(proxy, &TextureViewDesc { format: (!depth && !pack).then_some(format), ..TextureViewDesc::default() });
        self.draw.attachment_proxies.insert(key, (proxy, view));
        (proxy, view)
    }

    /// Records the copies between attachments and their stand-ins in the stream (`out`: stand-in -> attachment)
    /// (TS `syncProxies`): plain copies, shader blits for depth / stencil (copies must cover whole subresources),
    /// pack / unpack passes for GL_RGB9_E5.
    fn record_proxy_sync(&mut self, proxies: &[AttachmentProxy], w: u32, h: u32, out: bool) {
        use gpu::{TextureAspect, ViewDimension};
        for p in proxies {
            if let Some(part) = p.split {
                self.record_split_sync(p, part, w, h, out);
                continue;
            }
            if p.pack {
                if out {
                    self.pack_stand_in(p.format, p.proxy, 0, 0, w, h, p.real, p.level, Origin3d { x: 0, y: 0, z: p.z });
                } else {
                    self.unpack_rgb9e5(p.real, p.is_3d, p.level, p.z, p.proxy, w, h);
                }
                continue;
            }
            if !p.depth {
                let real = TextureCopy { texture: p.real, mip_level: p.level, origin: Origin3d { x: 0, y: 0, z: p.z }, aspect: TextureAspect::All };
                let stand = TextureCopy { texture: p.proxy, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
                let size = Extent3d::d2(w.min(p.real_width), h.min(p.real_height));
                let (src, dst) = if out { (stand, real) } else { (real, stand) };
                self.stream.command(Command::CopyTextureToTexture { src, dst, size });
                continue;
            }
            let (stencil, depth) = (p.format.has_stencil(), p.format.has_depth());
            let mut temps = Vec::new();
            let mut view = |ctx: &mut Context, real: bool, aspect: TextureAspect| {
                let desc = if real {
                    TextureViewDesc { dimension: Some(ViewDimension::D2), base_mip_level: p.level, mip_level_count: Some(1), base_array_layer: p.z, array_layer_count: Some(1), aspect, ..TextureViewDesc::default() }
                } else {
                    TextureViewDesc { dimension: Some(ViewDimension::D2), aspect, ..TextureViewDesc::default() }
                };
                let v = ctx.adapter.create_texture_view(if real { p.real } else { p.proxy }, &desc);
                temps.push(v);
                v
            };
            // (source side, destination side): out copies the stand-in into the attachment.
            let (src_real, dst_real) = (!out, out);
            let ((sw, sh), (dw, dh)) = if out { ((w, h), (p.real_width, p.real_height)) } else { ((p.real_width, p.real_height), (w, h)) };
            let rect = [0.0, 0.0, w as f32, h as f32];
            if depth {
                let sv = view(self, src_real, if stencil { TextureAspect::DepthOnly } else { TextureAspect::All });
                let dv = view(self, dst_real, TextureAspect::All);
                self.blit(&BlitSource::new(sv, SampleKind::Depth, sw, sh), &BlitTarget::depth(dv, p.format, dw, dh), rect, rect, false, None);
            }
            if stencil {
                let sv = view(self, src_real, TextureAspect::StencilOnly);
                let dv = view(self, dst_real, TextureAspect::All);
                self.blit_stencil(&BlitSource::new(sv, SampleKind::Uint, sw, sh), &BlitTarget::depth(dv, p.format, dw, dh), rect, rect, None);
            }
            for v in temps {
                self.stream.release_after_submit(gpu::Resource::TextureView(v));
            }
        }
    }

    /// Copies one aspect of a split depth / stencil pair (see `framebuffers/merge.rs`): the depth of the depth image or the
    /// stencil of the stencil image into the combined stand-in (`out` false), or back (`out` true). The depth copy is a
    /// depth-only pass (its stencil test and writes are off, so the stand-in's stencil is kept) and the stencil copy keeps
    /// depth, as [`Context::blit_stencil`] does.
    fn record_split_sync(&mut self, p: &AttachmentProxy, part: crate::framebuffers::SplitPart, w: u32, h: u32, out: bool) {
        use gpu::{TextureAspect, ViewDimension};
        let mut temps = Vec::new();
        let mut view = |ctx: &mut Context, real: bool, aspect: TextureAspect| {
            let desc = if real {
                TextureViewDesc { dimension: Some(ViewDimension::D2), base_mip_level: p.level, mip_level_count: Some(1), base_array_layer: p.z, array_layer_count: Some(1), aspect, ..TextureViewDesc::default() }
            } else {
                TextureViewDesc { dimension: Some(ViewDimension::D2), aspect, ..TextureViewDesc::default() }
            };
            let v = ctx.adapter.create_texture_view(if real { p.real } else { p.proxy }, &desc);
            temps.push(v);
            v
        };
        let (rw, rh) = (p.real_width, p.real_height);
        let rect = [0.0, 0.0, w as f32, h as f32];
        match part {
            crate::framebuffers::SplitPart::Depth => {
                // The depth of a depth-stencil image is its DepthOnly aspect (the stand-in always has stencil).
                if out {
                    let sv = view(self, false, TextureAspect::DepthOnly);
                    let dv = view(self, true, TextureAspect::All);
                    self.blit(&BlitSource::new(sv, SampleKind::Depth, w, h), &BlitTarget::depth(dv, p.format, rw, rh), rect, rect, false, None);
                } else {
                    let sv = view(self, true, if p.format.has_stencil() { TextureAspect::DepthOnly } else { TextureAspect::All });
                    let dv = view(self, false, TextureAspect::All);
                    self.blit(&BlitSource::new(sv, SampleKind::Depth, rw, rh), &BlitTarget::depth(dv, p.combined, w, h), rect, rect, false, None);
                }
            }
            crate::framebuffers::SplitPart::Stencil => {
                if out {
                    let sv = view(self, false, TextureAspect::StencilOnly);
                    let dv = view(self, true, TextureAspect::All);
                    self.blit_stencil(&BlitSource::new(sv, SampleKind::Uint, w, h), &BlitTarget::depth(dv, p.format, rw, rh), rect, rect, None);
                } else {
                    let sv = view(self, true, TextureAspect::StencilOnly);
                    let dv = view(self, false, TextureAspect::All);
                    self.blit_stencil(&BlitSource::new(sv, SampleKind::Uint, rw, rh), &BlitTarget::depth(dv, p.combined, w, h), rect, rect, None);
                }
            }
        }
        for v in temps {
            self.stream.release_after_submit(gpu::Resource::TextureView(v));
        }
    }

    /// The commands copying the stand-ins out to their attachments (the epilogue of the pass that renders into
    /// them): recorded now, replayed when the pass ends.
    pub(crate) fn proxy_copies(&mut self, proxies: &[AttachmentProxy], w: u32, h: u32, out: bool) -> Vec<Command> {
        self.stream.end_pass();
        let mark = self.stream.command_mark();
        self.record_proxy_sync(proxies, w, h, out);
        self.stream.take_commands_from(mark)
    }

    /// Copies the framebuffer region of the attachments into their stand-ins (before a pass).
    pub(crate) fn sync_proxies_in(&mut self, proxies: &[AttachmentProxy], w: u32, h: u32) {
        self.record_proxy_sync(proxies, w, h, false);
    }

    pub(crate) fn sync_proxies_out(&mut self, proxies: &[AttachmentProxy], w: u32, h: u32) {
        self.stream.end_pass();
        self.record_proxy_sync(proxies, w, h, true);
    }
}
