//! `glBlitFramebuffer`, `glBlitNamedFramebuffer` (port of `src/gl/framebuffers/blit.ts`).
//!
//! Color goes to every draw buffer, depth and stencil to the depth / stencil attachment. Identical rectangles of
//! equal formats are plain texture copies; everything else (scaling, flipping, filtering, format conversion,
//! write masks of hidden alpha) is a pass of the internal blit pipelines. Sources WebGPU cannot sample in the
//! pass that renders to them (the same subresource, a 3D slice) are copied to a temporary first. 4-sample
//! color sources are resolved by a render pass into a temporary, then blitted or copied like any other.
//!
//! Multisample images (`blit_ms.rs`): resolves of native and emulated sources (float color is averaged, integer,
//! depth and stencil images read sample 0, as the TS engine does: WebGPU cannot resolve them), `GL_SCALED_RESOLVE_*`
//! blits, multisample-to-multisample blits (sample i to sample i), single-sample sources replicated into every
//! sample of a multisample destination, and emulated multisample destinations (one array layer per sample)
//! blitted sample by sample.
//!
//! Native OpenGL ES (`is_native_es`): the ES 3.2 section 16.2.1 restrictions (`check_es_blit`); any ES context needs
//! identical rectangles for multisample blits.

use gpu::{
    texture_usage, ColorAttachment, Command, Extent3d, LoadOp, Origin3d, RenderPassDesc, Resource, TextureAspect,
    TextureCopy, TextureDesc, TextureDimension, TextureId, TextureViewDesc, TextureViewId, ViewDimension,
};

use super::renderbuffers::srgb_pair;
use super::blit_ms::ms_blit;
use super::targets::{ColorTarget, DepthTarget, Image};
use crate::enums::*;
use crate::formats::ComponentKind;
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, Swizzle};
use crate::types::{GLbitfield, GLenum, GLint};
use crate::{Context, GlError, GlResult};

/// `GL_SCALED_RESOLVE_FASTEST_EXT`, `GL_SCALED_RESOLVE_NICEST_EXT`.
const SCALED_RESOLVE: [GLenum; 2] = [0x90BA, 0x90BB];

/// GPU objects of one operation, released once its commands are recorded (after the next submit).
#[derive(Default)]
pub(crate) struct Temps(Vec<Resource>);

impl Temps {
    pub(crate) fn release(self, ctx: &mut Context) {
        for r in self.0 {
            ctx.stream.release_after_submit(r);
        }
    }
}

/// A blit rectangle pair and how it is sampled.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rects {
    pub(super) src: [i32; 4],
    pub(super) dst: [i32; 4],
    /// Filter the source linearly.
    pub(super) linear: bool,
    /// `GL_SCALED_RESOLVE_*_EXT`: resolve and scale a multisample source in one pass.
    pub(super) scaled: bool,
    pub(super) scissor: Option<[u32; 4]>,
}

impl Rects {
    pub(super) fn srcf(&self) -> [f32; 4] {
        self.src.map(|v| v as f32)
    }

    pub(super) fn dstf(&self) -> [f32; 4] {
        self.dst.map(|v| v as f32)
    }

    /// Both rectangles are unflipped and of the same size.
    pub(super) fn one_to_one(&self) -> Option<(u32, u32)> {
        // (Widened: the arguments are application input, `INT_MAX - INT_MIN` overflows i32.)
        let (sw, sh) = (i64::from(self.src[2]) - i64::from(self.src[0]), i64::from(self.src[3]) - i64::from(self.src[1]));
        let (dw, dh) = (i64::from(self.dst[2]) - i64::from(self.dst[0]), i64::from(self.dst[3]) - i64::from(self.dst[1]));
        (sw == dw && sh == dh && sw > 0 && sh > 0).then_some((sw as u32, sh as u32))
    }
}

/// The depth component class of a depth(-stencil) internal format (blits compare the components they copy).
fn depth_class(f: GLenum) -> GLenum {
    match f {
        GL_DEPTH_COMPONENT24 | GL_DEPTH24_STENCIL8 | GL_DEPTH_COMPONENT | GL_DEPTH_STENCIL => GL_DEPTH_COMPONENT24,
        GL_DEPTH_COMPONENT32F | GL_DEPTH32F_STENCIL8 => GL_DEPTH_COMPONENT32F,
        f => f,
    }
}

fn kind_class(k: ComponentKind) -> u8 {
    match k {
        ComponentKind::Sint => 1,
        ComponentKind::Uint => 2,
        _ => 0,
    }
}

impl Context {
    pub(crate) fn temp_texture(&mut self, temps: &mut Temps, desc: &TextureDesc) -> TextureId {
        let t = self.adapter.create_texture(desc);
        temps.0.push(Resource::Texture(t));
        t
    }

    pub(crate) fn temp_view_of(&mut self, temps: &mut Temps, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        let v = self.adapter.create_texture_view(texture, desc);
        temps.0.push(Resource::TextureView(v));
        v
    }

    /// A 2D view of one level / layer of an image with the given aspect (a 3D image has none).
    /// (An emulated multisample image: the array view of all its sample layers.)
    pub(super) fn aspect_view(&mut self, temps: &mut Temps, img: &Image, aspect: TextureAspect) -> TextureViewId {
        let (dimension, count) = img.emu.map_or((ViewDimension::D2, 1), |e| (ViewDimension::D2Array, e.samples));
        self.temp_view_of(
            temps,
            img.texture,
            &TextureViewDesc {
                format: None,
                dimension: Some(dimension),
                aspect,
                base_mip_level: img.level,
                mip_level_count: Some(1),
                base_array_layer: img.layer,
                array_layer_count: Some(count),
            },
        )
    }

    /// Copies the whole subresource of `img` to a temporary 2D texture and returns the image of the copy: the
    /// source of a blit that may not sample what it renders to (and the 2D stand-in of a 3D slice).
    pub(super) fn snapshot_image(&mut self, temps: &mut Temps, img: &Image) -> Image {
        // (An emulated multisample image copies every sample layer.)
        let layers = img.emu.map_or(1, |e| e.samples);
        // (Pooled: the copy below writes every texel of it.)
        let tmp = self.stream.pooled_texture(
            &TextureDesc {
                label: "Twilight blit source copy",
                size: Extent3d { width: img.width, height: img.height, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: img.samples.max(1),
                dimension: TextureDimension::D2,
                format: img.info.gpu,
                usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST | texture_usage::COPY_SRC,
                view_formats: srgb_pair(img.info.gpu).into_iter().collect(),
            },
        );
        self.stream.command(Command::CopyTextureToTexture {
            src: TextureCopy { texture: img.texture, mip_level: img.level, origin: Origin3d { x: 0, y: 0, z: img.layer }, aspect: TextureAspect::All },
            dst: TextureCopy { texture: tmp, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
            size: Extent3d { width: img.width, height: img.height, depth_or_array_layers: layers },
        });
        let (dimension, count) = img.emu.map_or((ViewDimension::D2, None), |e| (ViewDimension::D2Array, Some(e.samples)));
        let view = self.temp_view_of(
            temps,
            tmp,
            &TextureViewDesc {
                format: (img.format != img.info.gpu).then_some(img.format),
                dimension: Some(dimension),
                array_layer_count: count,
                ..TextureViewDesc::default()
            },
        );
        Image { texture: tmp, view, level: 0, layer: 0, is_3d: false, layers: 1, layered: false, ..*img }
    }

    /// A copy of a depth / stencil image for a blit within one texture (WebGPU cannot sample and render the same
    /// texture in one pass): drawn into a temporary, as multisampled textures cannot be copied by commands (TS
    /// `blitSourceCopy`). Every sample of a native multisample image, every sample layer of emulated storage.
    pub(super) fn snapshot_depth_stencil(&mut self, temps: &mut Temps, img: &Image, depth: bool, stencil: bool) -> Image {
        let both = img.info.depth && img.info.stencil;
        let count = img.emu.map_or(1, |e| e.samples);
        let samples = if img.emu.is_some() { 1 } else { img.samples.max(1) };
        let tmp = self.temp_texture(
            temps,
            &TextureDesc {
                label: "Twilight blit source copy",
                size: Extent3d { width: img.width, height: img.height, depth_or_array_layers: count },
                mip_level_count: 1,
                sample_count: samples,
                dimension: TextureDimension::D2,
                format: img.info.gpu,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
                view_formats: Vec::new(),
            },
        );
        let all = [0.0, 0.0, img.width as f32, img.height as f32];
        for l in 0..count {
            let sv = |c: &mut Context, temps: &mut Temps, aspect: TextureAspect| {
                c.temp_view_of(
                    temps,
                    img.texture,
                    &TextureViewDesc {
                        format: None,
                        dimension: Some(ViewDimension::D2),
                        aspect,
                        base_mip_level: img.level,
                        mip_level_count: Some(1),
                        base_array_layer: img.layer + l,
                        array_layer_count: Some(1),
                    },
                )
            };
            let target_view = self.temp_view_of(
                temps,
                tmp,
                &TextureViewDesc { format: None, dimension: Some(ViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..TextureViewDesc::default() },
            );
            let target = BlitTarget::depth(target_view, img.info.gpu, img.width, img.height);
            let ms = if img.emu.is_some() {
                MsBlit { src: crate::passes::SrcMs::Single, sel: crate::passes::SampleSel::Resolve, sample: 0, samples: 1, dst_samples: 1 }
            } else {
                ms_blit(img, samples, None)
            };
            if depth {
                let view = sv(self, temps, if both { TextureAspect::DepthOnly } else { TextureAspect::All });
                let source = BlitSource { view, kind: SampleKind::Depth, width: img.width, height: img.height, clip_to_source: true };
                self.blit_ms(&source, ms, &target, all, all, false, None);
            }
            if stencil {
                let view = sv(self, temps, if both { TextureAspect::StencilOnly } else { TextureAspect::All });
                let source = BlitSource { view, kind: SampleKind::Uint, width: img.width, height: img.height, clip_to_source: true };
                self.blit_stencil_ms(&source, ms, &target, all, all, None);
            }
        }
        let (dimension, n) = img.emu.map_or((ViewDimension::D2, None), |e| (ViewDimension::D2Array, Some(e.samples)));
        let view = self.temp_view_of(temps, tmp, &TextureViewDesc { format: None, dimension: Some(dimension), array_layer_count: n, ..TextureViewDesc::default() });
        Image { texture: tmp, view, level: 0, layer: 0, is_3d: false, layers: 1, layered: false, ..*img }
    }

    /// Resolves a natively multisampled color image of a resolvable format into a temporary single-sample texture.
    pub(super) fn resolve_msaa(&mut self, temps: &mut Temps, src: &Image, cmd: &str) -> GlResult<Image> {
        if !matches!(src.info.kind, ComponentKind::Unorm | ComponentKind::Float | ComponentKind::Snorm) || src.info.depth || src.info.stencil {
            return Err(GlError::invalid_operation(format!("{cmd}: resolving {} is not implemented", src.info.gpu.as_str())));
        }
        // (Pooled: the resolve below writes every texel of it, the source being of the same size.)
        let tmp = self.stream.pooled_texture(
            &TextureDesc {
                label: "Twilight resolve",
                size: Extent3d::d2(src.width, src.height),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: src.format,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC,
                view_formats: Vec::new(),
            },
        );
        let view = self.temp_view_of(temps, tmp, &TextureViewDesc::default());
        self.stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment { view: src.view, resolve_target: Some(view), depth_slice: None, load: LoadOp::Load, store: true })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        self.stream.end_pass();
        Ok(Image {
            texture: tmp,
            view,
            info: crate::formats::FormatInfo { gpu: src.format, ..src.info },
            level: 0,
            layer: 0,
            samples: 1,
            gl_samples: 0,
            emu: None,
            is_3d: false,
            layers: 1,
            layered: false,
            ..*src
        })
    }

    /// `glBlitFramebuffer`: `src` and `dst` are `[x0, y0, x1, y1]`.
    pub fn blit_framebuffer(&mut self, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum) -> GlResult<()> {
        // INTEL_blackhole_render: blits do nothing (not even validation).
        if self.blackhole() {
            return Ok(());
        }
        let (read, draw) = (self.framebuffers.read, self.framebuffers.draw);
        self.blit_fbs(read, draw, src, dst, mask, filter, "glBlitFramebuffer")
    }

    /// `glResolveMultisampleFramebufferAPPLE`: the whole read framebuffer (its read color buffer's extent) resolved into the
    /// draw framebuffer, with every buffer both have.
    pub fn resolve_multisample_framebuffer_apple(&mut self) -> GlResult<()> {
        let (read, draw) = (self.framebuffers.read, self.framebuffers.draw);
        let read_buf = self.framebuffers.get(read).map_or(GL_NONE, |f| f.read_buffer);
        let info = self
            .fb_image_info(read, if read_buf == GL_NONE { GL_COLOR_ATTACHMENT0 } else { read_buf })
            .or_else(|| self.fb_image_info(read, GL_DEPTH_ATTACHMENT))
            .ok_or_else(|| GlError::invalid_operation("glResolveMultisampleFramebufferAPPLE: the read framebuffer has no attachment"))?;
        let r = [0, 0, info.width as i32, info.height as i32];
        if self.blackhole() {
            return Ok(());
        }
        self.blit_fbs(read, draw, r, r, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST, "glResolveMultisampleFramebufferAPPLE")
    }

    /// `glBlitFramebufferLayerEXT`: layer `src_layer` of the read framebuffer blitted to layer `dst_layer` of the draw one.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_framebuffer_layer(&mut self, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum, src_layer: GLint, dst_layer: GLint) -> GlResult<()> {
        const CMD: &str = "glBlitFramebufferLayerEXT";
        if self.blackhole() {
            return Ok(());
        }
        let (read, draw) = (self.framebuffers.read, self.framebuffers.draw);
        let sl = self.blit_layer(read, mask, true, src_layer, CMD)?;
        let dl = self.blit_layer(draw, mask, false, dst_layer, CMD)?;
        self.blit_fbs_layers(read, draw, src, dst, mask, filter, (Some(sl), Some(dl)), CMD)
    }

    /// `glBlitFramebufferLayersEXT`: every layer of the read framebuffer blitted to the same layer of the draw one.
    pub fn blit_framebuffer_layers(&mut self, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum) -> GlResult<()> {
        const CMD: &str = "glBlitFramebufferLayersEXT";
        if self.blackhole() {
            return Ok(());
        }
        let (read, draw) = (self.framebuffers.read, self.framebuffers.draw);
        let (rn, dn) = (self.blit_layer_count(read, mask, true), self.blit_layer_count(draw, mask, false));
        if rn != dn {
            return Err(GlError::invalid_operation(format!("{CMD}: the read and draw framebuffers have different layer counts")));
        }
        for l in 0..rn.unwrap_or(1) {
            self.blit_fbs_layers(read, draw, src, dst, mask, filter, (Some(l), Some(l)), CMD)?;
        }
        Ok(())
    }

    /// The layer count of the images a blit of `mask` reads (`read`) or writes on framebuffer `fb`: that of the first
    /// attached one. `None` when no selected attachment exists.
    fn blit_layer_count(&self, fb: u32, mask: GLbitfield, read: bool) -> Option<u32> {
        if fb == 0 {
            return Some(1);
        }
        let f = self.framebuffers.get(fb)?;
        let mut points = Vec::new();
        if mask & GL_COLOR_BUFFER_BIT != 0 {
            if read {
                points.push(f.read_buffer);
            } else {
                points.extend(f.draw_buffers.iter().copied().filter(|&b| b != GL_NONE));
            }
        }
        if mask & GL_DEPTH_BUFFER_BIT != 0 {
            points.push(GL_DEPTH_ATTACHMENT);
        }
        if mask & GL_STENCIL_BUFFER_BIT != 0 {
            points.push(GL_STENCIL_ATTACHMENT);
        }
        points.into_iter().filter(|&p| p != GL_NONE).find_map(|p| self.fb_image_info(fb, p).map(|i| i.layers))
    }

    /// A layer argument of a layer blit: `INVALID_VALUE` outside the attachments' layers and the texture layer limit.
    fn blit_layer(&self, fb: u32, mask: GLbitfield, read: bool, layer: GLint, cmd: &str) -> GlResult<u32> {
        let count = self.blit_layer_count(fb, mask, read).unwrap_or(1);
        if layer < 0 || i64::from(layer) >= i64::from(count) || i64::from(layer) >= i64::from(self.tex_limits().layers) {
            return Err(GlError::invalid_value(format!("{cmd}: layer {layer} is outside the layers of the attachments")));
        }
        Ok(layer as u32)
    }

    /// `glBlitNamedFramebuffer`.
    pub fn blit_named_framebuffer(&mut self, read: u32, draw: u32, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum) -> GlResult<()> {
        let cmd = "glBlitNamedFramebuffer";
        let r = self.fb_of_name(read, cmd)?;
        let d = self.fb_of_name(draw, cmd)?;
        if self.blackhole() {
            return Ok(());
        }
        self.blit_fbs(r, d, src, dst, mask, filter, cmd)
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_fbs(&mut self, read: u32, draw: u32, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum, cmd: &str) -> GlResult<()> {
        self.blit_fbs_layers(read, draw, src, dst, mask, filter, (None, None), cmd)
    }

    /// [`Self::blit_fbs`] of the layers `(src, dst)` of layered attachments (`None`: layer 0).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn blit_fbs_layers(&mut self, read: u32, draw: u32, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum, layers: (Option<u32>, Option<u32>), cmd: &str) -> GlResult<()> {
        // (A blit predicated by conditional rendering arms the stream's gate: disarmed when it is done. It then blits by
        // draws: a copy cannot be predicated.)
        self.with_gate_scope(|c| c.blit_fbs_layers_scoped(read, draw, src, dst, mask, filter, layers, cmd))
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_fbs_layers_scoped(&mut self, read: u32, draw: u32, src: [i32; 4], dst: [i32; 4], mask: GLbitfield, filter: GLenum, layers: (Option<u32>, Option<u32>), cmd: &str) -> GlResult<()> {
        const ALL: GLbitfield = GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
        self.scrub_sparse();
        if mask & !ALL != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: invalid mask")));
        }
        let scaled = !self.is_es() && SCALED_RESOLVE.contains(&filter);
        if filter != GL_NEAREST && filter != GL_LINEAR && !scaled {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid filter")));
        }
        if mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT) != 0 && filter != GL_NEAREST {
            return Err(GlError::invalid_operation(format!("{cmd}: depth/stencil blits require GL_NEAREST")));
        }
        if self.framebuffer_status_mut(read) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: read framebuffer incomplete")));
        }
        if self.fb_view_count(read) > 1 {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: the read framebuffer has more than one view")));
        }
        // RGB9_E5 needs the same renderable stand-in used for clears, with its contents
        // copied in and packed back after the blit.
        let dt = self.fb_targets_for_clear(draw, layers.1, 0).map_err(|_| GlError::invalid_framebuffer_operation(format!("{cmd}: draw framebuffer incomplete")))?;
        let (read_samples, read_ms) = self.fb_sample_info(read);
        let (draw_samples, draw_ms) = self.fb_sample_info(draw);
        let (read_ms, draw_ms) = (read_ms || read_samples > 1, draw_ms || draw_samples > 1);
        // Multisample blits need source and destination rectangles of identical dimensions (GL 4.6 section 18.3.1).
        let span = |r: [i32; 4], a: usize, b: usize| (i64::from(r[a]) - i64::from(r[b])).abs();
        // ES 3.2 section 16.2.1 (and WebGL): identical bounds, not only identical sizes.
        let rects_bad = if self.is_es() { src != dst } else { span(src, 2, 0) != span(dst, 2, 0) || span(src, 3, 1) != span(dst, 3, 1) };
        let read_buf = self.framebuffers.get(read).map_or(GL_NONE, |f| f.read_buffer);
        if scaled {
            if !read_ms || draw_ms {
                return Err(GlError::invalid_operation(format!("{cmd}: scaled resolves need a multisampled source and a single-sampled destination")));
            }
            let k = if read_buf == GL_NONE { None } else { self.fb_image_info(read, read_buf).and_then(|i| i.info).map(|i| i.kind) };
            if mask & GL_COLOR_BUFFER_BIT != 0 && matches!(k, Some(ComponentKind::Sint | ComponentKind::Uint)) {
                return Err(GlError::invalid_operation(format!("{cmd}: scaled resolves of integer color buffers")));
            }
        } else if (read_ms || draw_ms) && rects_bad {
            return Err(GlError::invalid_operation(format!("{cmd}: multisample blits require identical rectangles")));
        }
        if read_ms && draw_ms && read_samples != draw_samples {
            return Err(GlError::invalid_operation(format!("{cmd}: sample counts differ")));
        }
        let draw_buffers: Vec<GLenum> = self.framebuffers.get(draw).map(|f| f.draw_buffers.to_vec()).unwrap_or_default();
        if mask & GL_COLOR_BUFFER_BIT != 0 && read_buf != GL_NONE {
            if let Some(si) = self.fb_image_info(read, read_buf).and_then(|i| i.info) {
                if filter == GL_LINEAR && kind_class(si.kind) != 0 {
                    return Err(GlError::invalid_operation(format!("{cmd}: GL_LINEAR blit of an integer color buffer")));
                }
                for &db in draw_buffers.iter().filter(|&&b| b != GL_NONE) {
                    if let Some(di) = self.fb_image_info(draw, db).and_then(|i| i.info) {
                        if kind_class(di.kind) != kind_class(si.kind) {
                            return Err(GlError::invalid_operation(format!("{cmd}: incompatible color buffer types")));
                        }
                    }
                }
            }
        }
        for (bit, att) in [(GL_DEPTH_BUFFER_BIT, GL_DEPTH_ATTACHMENT), (GL_STENCIL_BUFFER_BIT, GL_STENCIL_ATTACHMENT)] {
            if mask & bit == 0 {
                continue;
            }
            if let (Some(s), Some(d)) = (self.fb_image_info(read, att), self.fb_image_info(draw, att)) {
                // The formats of the blitted component must match; OpenGL ES requires the whole formats to match.
                let es = self.is_es();
                let comp = |f: GLenum| if es { f } else if bit == GL_STENCIL_BUFFER_BIT { GL_STENCIL_INDEX8 } else { depth_class(f) };
                if comp(s.internal) != comp(d.internal) {
                    return Err(GlError::invalid_operation(format!("{cmd}: depth/stencil formats differ")));
                }
            }
        }
        if self.is_native_es() {
            self.check_es_blit(read, draw, mask, read_ms, draw_samples > 1, cmd)?;
        }
        // An empty source or destination rectangle selects no pixels.
        if src[0] == src[2] || src[1] == src[3] || dst[0] == dst[2] || dst[1] == dst[3] {
            return Ok(());
        }
        // A rendering command that conditional rendering discards (GL 4.6 section 10.9).
        if self.conditional_render_discards() {
            return Ok(());
        }
        let scissor = self.scissor_rect_u32();
        if scissor == Some(None) {
            return Ok(());
        }
        let rects = Rects { src, dst, linear: filter == GL_LINEAR || scaled, scaled, scissor: scissor.flatten() };
        let srgb = self.framebuffer_srgb();
        let mut temps = Temps::default();
        let mut result = Ok(());
        // An emulated multisample destination (one array layer per sample) is blitted sample by sample.
        for s in 0..dt.ms_emu.max(1) {
            let sample = (dt.ms_emu > 0).then_some(s);
            let targets = if s == 0 {
                dt.clone()
            } else {
                match self.fb_targets_sample(draw, layers.1, s) {
                    Ok(t) => t,
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            };
            self.sync_proxies_in(&targets.proxies, targets.width, targets.height);
            result = self.blit_color_depth(read, &targets, &rects, mask, srgb, sample, layers.0, &mut temps, cmd);
            if !targets.proxies.is_empty() {
                self.sync_proxies_out(&targets.proxies, targets.width, targets.height);
            }
            if result.is_err() {
                break;
            }
        }
        temps.release(self);
        result
    }

    /// The scissor box as `[x, y, w, h]` clipped to non-negative coordinates: `None` scissor test off,
    /// `Some(None)` an empty box.
    fn scissor_rect_u32(&self) -> Option<Option<[u32; 4]>> {
        if self.state.enabled(GL_SCISSOR_TEST) != Some(true) {
            return None;
        }
        let [sx, sy, sw, sh] = self.state.scissor.map(i64::from);
        let (x0, y0, x1, y1) = (sx.max(0), sy.max(0), sx + sw, sy + sh);
        Some((x1 > x0 && y1 > y0).then(|| [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32]))
    }

    /// Blits to the targets `dt` (the layers of `sample` of an emulated multisample destination, else `None`).
    #[allow(clippy::too_many_arguments)]
    fn blit_color_depth(&mut self, read: u32, dt: &super::DrawTargets, rects: &Rects, mask: GLbitfield, srgb: bool, sample: Option<u32>, src_layer: Option<u32>, temps: &mut Temps, cmd: &str) -> GlResult<()> {
        if mask & GL_COLOR_BUFFER_BIT != 0 {
            // Buffers missing from the read framebuffer are silently skipped (GL 4.6 section 18.3.1).
            if let Some(src) = self.read_color_image_at(read, srgb, src_layer) {
                for ct in dt.colors.iter().flatten() {
                    self.blit_color(&src, ct, dt.samples, rects, sample, temps, cmd)?;
                    // A multisampled default framebuffer buffer: resolve what the blit wrote.
                    if let Some(resolve) = ct.resolve {
                        self.stream.begin_render_pass(RenderPassDesc {
                            color: vec![Some(ColorAttachment { view: ct.view, resolve_target: Some(resolve), depth_slice: None, load: LoadOp::Load, store: true })],
                            depth_stencil: None,
                            occlusion_query_set: None,
                        });
                    }
                }
            }
        }
        if mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT) != 0 {
            if let Some(dd) = dt.depth {
                self.blit_depth_stencil(read, &dd, dt.samples, rects, mask, sample, src_layer, temps, cmd)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_color(&mut self, src: &Image, dst: &ColorTarget, dst_samples: u32, r: &Rects, sample: Option<u32>, temps: &mut Temps, cmd: &str) -> GlResult<()> {
        if src.emu.is_some() || src.samples > 1 {
            return self.blit_color_ms(src, dst, dst_samples, r, sample, temps, cmd);
        }
        self.blit_color_plain(*src, dst, dst_samples, r, temps)
    }

    /// A single-sample source into a color target: a plain copy or a blit pass (into every sample of a natively
    /// multisampled target).
    pub(super) fn blit_color_plain(&mut self, src: Image, dst: &ColorTarget, dst_samples: u32, r: &Rects, temps: &mut Temps) -> GlResult<()> {
        let mut s = src;
        // WebGPU cannot sample a subresource a pass renders to, nor a 3D slice through a 2D view.
        let same = s.texture == dst.texture && s.level == dst.level && s.layer == dst.layer;
        if s.is_3d || same {
            s = self.snapshot_image(temps, &s);
        }
        let in_bounds = r.src[0] >= 0 && r.src[1] >= 0 && r.src[2] <= s.width as i32 && r.src[3] <= s.height as i32 && r.dst[0] >= 0 && r.dst[1] >= 0 && r.dst[2] <= dst.width as i32 && r.dst[3] <= dst.height as i32;
        let alpha_only = s.info.legacy.is_some_and(|l| l.base == GL_ALPHA) && s.info.components == 4;
        if let Some((w, h)) = r.one_to_one() {
            if !alpha_only && r.scissor.is_none() && in_bounds && !dst.no_alpha && s.info.gpu == dst.info.gpu && dst_samples <= 1 && self.stream.gate_armed().is_none() {
                self.copy_color(&s, dst, (w, h), [r.src[0] as u32, r.src[1] as u32], [r.dst[0] as u32, r.dst[1] as u32]);
                return Ok(());
            }
        }
        let kind = SampleKind::of_format(s.format);
        let linear = r.linear && matches!(kind, SampleKind::Float | SampleKind::Unfilterable);
        let source = BlitSource { view: s.view, kind, width: s.width, height: s.height, clip_to_source: true };
        let target = BlitTarget {
            view: dst.view,
            format: dst.format,
            width: dst.width,
            height: dst.height,
            depth: false,
            depth_slice: dst.depth_slice,
            color_mask: if dst.no_alpha { 7 } else { 15 },
            swizzle: if alpha_only { Swizzle(*b"000w") } else { Swizzle::IDENTITY },
        };
        self.blit_ms(&source, MsBlit { dst_samples, ..MsBlit::default() }, &target, r.srcf(), r.dstf(), linear, r.scissor);
        Ok(())
    }

    /// A plain copy of a `size` region of an image into a color target (equal formats).
    pub(super) fn copy_color(&mut self, src: &Image, dst: &ColorTarget, size: (u32, u32), from: [u32; 2], to: [u32; 2]) {
        self.stream.command(Command::CopyTextureToTexture {
            src: TextureCopy { texture: src.texture, mip_level: src.level, origin: Origin3d { x: from[0], y: from[1], z: src.layer }, aspect: TextureAspect::All },
            dst: TextureCopy { texture: dst.texture, mip_level: dst.level, origin: Origin3d { x: to[0], y: to[1], z: dst.layer }, aspect: TextureAspect::All },
            size: Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_depth_stencil(&mut self, read: u32, dd: &DepthTarget, dst_samples: u32, r: &Rects, mask: GLbitfield, sample: Option<u32>, src_layer: Option<u32>, temps: &mut Temps, _cmd: &str) -> GlResult<()> {
        let src_d = if mask & GL_DEPTH_BUFFER_BIT != 0 && dd.info.depth { self.read_depth_image_at(read, false, src_layer) } else { None };
        let src_s = if mask & GL_STENCIL_BUFFER_BIT != 0 && dd.info.stencil { self.read_depth_image_at(read, true, src_layer) } else { None };
        let Some(first) = src_d.or(src_s) else { return Ok(()) };
        let (want_depth, want_stencil) = (src_d.is_some(), src_s.is_some());
        // The source samples the destination's storage: emulated images share one texture for all samples.
        let same_storage = |s: &Image| s.texture == dd.texture && (s.emu.is_some() || (s.level == dd.level && s.layer == dd.layer));
        // Whole-subresource copy of identical formats and sample counts (natively stored images only: an
        // emulated image keeps one array layer per sample).
        let sameness = first.info.gpu == dd.format && first.samples == dst_samples && first.emu.is_none() && sample.is_none();
        let whole = r.one_to_one() == Some((first.width, first.height))
            && r.src[..2] == [0, 0]
            && r.dst[..2] == [0, 0]
            && (dd.width, dd.height) == (first.width, first.height);
        if sameness && whole && r.scissor.is_none() && want_depth == dd.info.depth && want_stencil == dd.info.stencil && !same_storage(&first) && self.stream.gate_armed().is_none() {
            self.stream.command(Command::CopyTextureToTexture {
                src: TextureCopy { texture: first.texture, mip_level: first.level, origin: Origin3d { x: 0, y: 0, z: first.layer }, aspect: TextureAspect::All },
                dst: TextureCopy { texture: dd.texture, mip_level: dd.level, origin: Origin3d { x: 0, y: 0, z: dd.layer }, aspect: TextureAspect::All },
                size: Extent3d::d2(first.width, first.height),
            });
            return Ok(());
        }
        let target = BlitTarget::depth(dd.view, dd.format, dd.width, dd.height);
        for (img, stencil) in [(src_d, false), (src_s, true)] {
            let Some(mut s) = img else { continue };
            // Blit within one image: sample a copy of it.
            if same_storage(&s) {
                s = self.snapshot_depth_stencil(temps, &s, !stencil, stencil);
            }
            let ms = ms_blit(&s, dst_samples, sample);
            let aspect = if stencil {
                TextureAspect::StencilOnly
            } else if s.info.stencil {
                TextureAspect::DepthOnly
            } else {
                TextureAspect::All
            };
            let view = self.aspect_view(temps, &s, aspect);
            if stencil {
                let source = BlitSource { view, kind: SampleKind::Uint, width: s.width, height: s.height, clip_to_source: true };
                self.blit_stencil_ms(&source, ms, &target, r.srcf(), r.dstf(), r.scissor);
            } else {
                let source = BlitSource { view, kind: SampleKind::Depth, width: s.width, height: s.height, clip_to_source: true };
                self.blit_ms(&source, ms, &target, r.srcf(), r.dstf(), false, r.scissor);
            }
        }
        Ok(())
    }
}
