//! Separate depth and stencil renderbuffers in one framebuffer (port of `mergeDepthStencil`,
//! `src/gl/framebuffers/renderbuffers.ts`).
//!
//! WebGPU render passes take one depth-stencil attachment, so the two renderbuffers share one combined
//! depth-stencil texture. Both keep their GL format for queries (`Renderbuffer::gl_info`). The merge happens when
//! the framebuffer's completeness is checked; contents written before are copied aspect by aspect (multisample
//! storage, native or emulated, is not copied: its contents start over at depth 1 / stencil 0). Emulated
//! multisample renderbuffers merge into emulated storage (a native multisample partner is converted first).
//!
//! Depth and stencil images that cannot share storage (other textures, other levels or layers, renderbuffers of
//! other sizes or formats) are not merged: [`Context::split_depth_stencil`] gives the framebuffer one combined
//! depth-stencil stand-in instead, whose depth and stencil are copied in from and out to the two images around
//! each pass (see `draw/targets.rs`).

use gpu::{
    texture_usage, DepthStencilAttachment, Extent3d, LoadOp, RenderPassDesc, Resource, TextureAspect, TextureDesc,
    TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId,
};

use super::targets::{AttachmentProxy, DepthTarget, Image, SplitPart};
use crate::enums::*;
use crate::passes::{BlitSource, BlitTarget, SampleKind};
use crate::share::ShareTables;
use crate::{Context, GlError, GlResult};

/// Whether renderbuffers `d` (depth) and `s` (stencil) can share one storage: both have storage of the same size and
/// sample count, `d` has a depth and `s` a stencil format (as GL sees them). Pure: no GPU work.
pub(super) fn mergeable(t: &ShareTables, d: u32, s: u32) -> bool {
    let (Some(d), Some(s)) = (t.attached_renderbuffer(d), t.attached_renderbuffer(s)) else { return false };
    let (Some(dg), Some(sg)) = (d.gpu, s.gpu) else { return false };
    if dg == sg {
        return true;
    }
    if (d.width, d.height, d.samples, d.gpu_samples, d.ms_emu.is_some()) != (s.width, s.height, s.samples, s.gpu_samples, s.ms_emu.is_some()) {
        return false;
    }
    d.gl_format().is_some_and(|i| i.depth) && s.gl_format().is_some_and(|i| i.stencil)
}

impl Context {
    /// Gives depth renderbuffer `dn` and stencil renderbuffer `sn` one combined storage (a no-op when they already
    /// share it). `false`: they cannot be merged (see [`mergeable`]).
    pub(super) fn merge_depth_stencil(&mut self, dn: u32, sn: u32) -> bool {
        let share = self.share_ref();
        // One emulated and one native multisample side: both must be emulated to share storage.
        let native_ms = {
            let t = share.lock();
            let side = |n: u32| t.attached_renderbuffer(n).map(|r| (r.ms_emu.is_some(), r.gpu_samples > 1));
            match (side(dn), side(sn)) {
                (Some((true, _)), Some((false, true))) => Some(sn),
                (Some((false, true)), Some((true, _))) => Some(dn),
                _ => None,
            }
        };
        if let Some(n) = native_ms {
            self.convert_to_emulated(crate::textures::MsObj::Renderbuffer(n));
        }
        let mut t = share.lock();
        if !mergeable(&t, dn, sn) {
            return false;
        }
        let (Some(d), Some(s)) = (t.attached_renderbuffer(dn), t.attached_renderbuffer(sn)) else { return false };
        let (Some(dg), Some(sg), Some(dinfo)) = (d.gpu, s.gpu, d.info) else { return false };
        if dg == sg {
            return true;
        }
        let (w, h, gpu_samples, emu) = (d.width, d.height, d.gpu_samples, d.ms_emu);
        // 32-bit float depth keeps its range when the device has the combined format (else `format_of` falls back).
        let wide = matches!(dinfo.gpu, TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8);
        let Some(info) = self.format_of(if wide { GL_DEPTH32F_STENCIL8 } else { GL_DEPTH24_STENCIL8 }) else { return false };
        let d_has_stencil = dinfo.stencil;
        let layers = emu.map_or(1, |e| e.samples);
        let tmp = self.adapter.create_texture(&TextureDesc {
            label: "Twilight merged depth-stencil renderbuffer",
            size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: gpu_samples,
            dimension: TextureDimension::D2,
            format: info.gpu,
            usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::RENDER_ATTACHMENT,
            view_formats: Vec::new(),
        });
        let adapter = self.adapter.clone();
        let view = |ctx: &mut Context, texture: TextureId, aspect| -> TextureViewId {
            let v = adapter.create_texture_view(texture, &TextureViewDesc { aspect, ..TextureViewDesc::default() });
            ctx.stream.release_after_submit(Resource::TextureView(v));
            v
        };
        // Like a fresh renderbuffer: depth 1, stencil 0 (every sample layer of emulated storage).
        if emu.is_some() {
            self.init_emulated_ms(tmp, &info, layers);
        } else {
            let dst_view = view(self, tmp, TextureAspect::All);
            self.stream.begin_render_pass(RenderPassDesc {
                color: Vec::new(),
                depth_stencil: Some(DepthStencilAttachment::new(dst_view, info.gpu, Some(LoadOp::Clear(1.0)), Some(LoadOp::Clear(0)))),
                occlusion_query_set: None,
            });
            self.stream.end_pass();
        }
        if gpu_samples <= 1 && emu.is_none() {
            let dst_view = view(self, tmp, TextureAspect::All);
            let dst = BlitTarget::depth(dst_view, info.gpu, w, h);
            let rect = [0.0, 0.0, w as f32, h as f32];
            let dv = view(self, dg, if d_has_stencil { TextureAspect::DepthOnly } else { TextureAspect::All });
            self.blit(&BlitSource::new(dv, SampleKind::Depth, w, h), &dst, rect, rect, false, None);
            let sv = view(self, sg, TextureAspect::StencilOnly);
            self.blit_stencil(&BlitSource::new(sv, SampleKind::Uint, w, h), &dst, rect, rect, None);
        }
        for name in [dn, sn] {
            let old = t.attached_renderbuffer(name).and_then(|r| r.gpu);
            let shared = super::renderbuffers::gpu_shared(&t, &[dn, sn], old);
            let Some(rb) = t.attached_renderbuffer_mut(name) else { continue };
            for (_, v) in rb.views.drain() {
                self.stream.release_after_submit(Resource::TextureView(v));
            }
            if let (Some(old), false) = (old, shared) {
                self.stream.release_after_submit(Resource::Texture(old));
            }
            rb.gl_info = rb.gl_info.or(rb.info);
            rb.gpu = Some(tmp);
            rb.ms_emu = emu;
            rb.info = Some(info);
            rb.generation += 1;
        }
        true
    }

    /// The combined stand-in of a framebuffer whose depth image `d` and stencil image `s` are different images (single
    /// sample, not emulated): a depth-stencil texture of the framebuffer size `(w, h)`, shared by all such framebuffers
    /// (passes sync it in and out, so it holds no state between them). The two [`AttachmentProxy`] entries (one per
    /// image, `split` set) are appended to `proxies`; the returned target is the stand-in's.
    ///
    /// Format: 32-bit float depth keeps its range (`GL_DEPTH32F_STENCIL8`), else `GL_DEPTH24_STENCIL8`.
    pub(super) fn split_depth_stencil(&mut self, d: &Image, s: &Image, (w, h): (u32, u32), proxies: &mut Vec<AttachmentProxy>) -> GlResult<DepthTarget> {
        let wide = matches!(d.info.gpu, TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8);
        let info = self
            .format_of(if wide { GL_DEPTH32F_STENCIL8 } else { GL_DEPTH24_STENCIL8 })
            .ok_or_else(|| GlError::invalid_framebuffer_operation("no combined depth-stencil format"))?;
        let key = format!("split-ds:{w}x{h}:{}", info.gpu.as_str());
        let (texture, view) = match self.draw.attachment_proxies.get(&key) {
            Some(&x) => x,
            None => {
                let texture = self.adapter.create_texture(&TextureDesc {
                    label: "split depth-stencil stand-in",
                    size: Extent3d::d2(w, h),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: info.gpu,
                    usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::RENDER_ATTACHMENT,
                    view_formats: Vec::new(),
                });
                let view = self.adapter.create_texture_view(texture, &TextureViewDesc::default());
                self.draw.attachment_proxies.insert(key, (texture, view));
                (texture, view)
            }
        };
        for (img, part) in [(d, SplitPart::Depth), (s, SplitPart::Stencil)] {
            proxies.push(AttachmentProxy {
                proxy: texture,
                real: img.texture,
                format: img.format,
                level: img.level,
                z: img.layer,
                real_width: img.width,
                real_height: img.height,
                depth: true,
                pack: false,
                is_3d: false,
                split: Some(part),
                combined: info.gpu,
            });
        }
        Ok(DepthTarget { view, format: info.gpu, texture, info, level: 0, layer: 0, depth: true, stencil: true, width: w, height: h })
    }
}
