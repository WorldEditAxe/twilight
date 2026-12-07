//! The default framebuffer (port of `src/gl/framebuffers/default.ts`: `createDefaultFramebuffer`): its
//! configuration ([`SurfaceConfig`]), color / depth-stencil buffers ([`DefaultFramebuffer`]) and their creation, initial
//! clear, swap and release. Surfaces (shared drawables) are in `surface.rs`.
//!
//! # Buffers
//!
//! A configuration has up to four color buffers ([`Buf`]): back left (always), front left (`double_buffered`), back
//! right and front right (`stereo`). Each is a texture of the configuration's color format with `samples` samples; a
//! multisampled buffer has a single-sample resolve texture next to it (what reads, blits and presentation use; every
//! render pass writing the buffer must list it as `resolve_target`, see [`ColorTarget::resolve`]). Buffers a
//! configuration lacks alias the ones it has: without a front buffer `GL_FRONT` is the back buffer (as in the TS engine,
//! where one color texture serves every name of a single-buffered context), without stereo the right buffers are the left
//! ones. WebGPU only has 1 and 4 samples. A 4-sample configuration is native; every other sample count above 1 (2, 8,
//! 16, 32) is *emulated* like the multisample renderbuffers (`textures/ms_emulated.rs`): the color and depth/stencil
//! buffers are single-sample 2D array textures with one layer per sample. Draws run once per sample
//! (`Context::fb_targets_sample`), clears per sample layer, and reads, blits, copies and presentation load a resolved
//! single-sample image of the color buffer (`Context::resolve_default`, the average of the samples; depth and stencil
//! read sample 0).
//!
//! sRGB formats are stored as sRGB; render passes write through the sRGB views (writes are encoded whatever
//! `GL_FRAMEBUFFER_SRGB` says, as in the TS engine, whose default framebuffer views have the sRGB format), reads and
//! presentation use the linear twin views (stored values are returned as they are);
//! `GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING` reports `GL_SRGB`.
//! Formats WebGPU has no storage for (`GL_RGB565`, `GL_RGBA4`, `GL_RGB5_A1`) are stored with 8-bit components and report
//! their nominal sizes.
//!
//! # The draw path (phase 4)
//!
//! `Context::fb_targets(0, ..)` (`targets.rs`) resolves the draw buffers of the default framebuffer to render targets.
//! A draw buffer naming several buffers (`glDrawBuffer(GL_FRONT_AND_BACK / GL_LEFT / GL_RIGHT / GL_FRONT / GL_BACK`
//! of a stereo context) makes `DrawTargets::split` > 1: draws and clears run once per `k` in `0..split` with
//! `Context::fb_targets_split(0, layer, sample, k)` (the TS `eachDefaultBuffer`); the splits after the first have no
//! depth/stencil target. Passes must set `resolve_target` of the colour attachments from `ColorTarget::resolve`.

use std::sync::Arc;

use gpu::{
    texture_usage, ColorAttachment, CommandStream, Command, DepthStencilAttachment, Extent3d, GraphicsAdapter, LoadOp,
    RenderPassDesc, Resource, TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc,
    TextureViewId, TextureAspect, Origin3d, ViewDimension,
};

use crate::context::ContextAttribs;
use crate::enums::*;
use crate::formats::format_info;
use crate::types::GLenum;

/// Format of the default framebuffer's depth/stencil buffer (the depth buffer, the stencil buffer or both).
pub(crate) const DEPTH_STENCIL_FORMAT: TextureFormat = TextureFormat::Depth24PlusStencil8;

/// The configuration of a default framebuffer (an EGL / GLX config, or the TS `SurfaceConfig`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SurfaceConfig {
    /// GL sized internal format of the color buffers (`GL_RGBA8`, `GL_RGB8`, `GL_RGB565`, `GL_RGBA4`, `GL_RGB5_A1`,
    /// `GL_RGB10_A2`, `GL_RGBA16F`, `GL_SRGB8_ALPHA8`, ...); never 0.
    pub color_format: GLenum,
    pub depth: bool,
    pub stencil: bool,
    /// 1, or the sample count (2, 4, 8, 16 or 32; see [`SurfaceConfig::sample_count`]).
    pub samples: u32,
    /// Separate front and back color buffers.
    pub double_buffered: bool,
    /// Left and right color buffers.
    pub stereo: bool,
}

/// Nominal R, G, B, A sizes of a default framebuffer color format (TS `DEFAULT_COLOR_SIZES`).
pub fn color_sizes(format: GLenum) -> [u32; 4] {
    match format {
        GL_RGB8 | GL_SRGB8 => [8, 8, 8, 0],
        GL_RGB565 => [5, 6, 5, 0],
        GL_RGBA4 => [4, 4, 4, 4],
        GL_RGB5_A1 => [5, 5, 5, 1],
        GL_RGB10_A2 => [10, 10, 10, 2],
        GL_RGBA16F => [16, 16, 16, 16],
        GL_RGB16F => [16, 16, 16, 0],
        _ => [8, 8, 8, 8],
    }
}

impl SurfaceConfig {
    /// The sample count of a configuration asking for `n` samples: 1, or the power of two at least `n` (at most 32).
    /// Counts other than 1 and 4 are emulated.
    pub fn sample_count(n: u32) -> u32 {
        if n <= 1 {
            1
        } else {
            n.next_power_of_two().min(32)
        }
    }

    /// The sample count of emulated multisampling: `Some(n)` for the counts WebGPU lacks (2, 8, 16, 32), `None` for
    /// single-sample and native 4-sample configurations.
    pub fn emulated_samples(&self) -> Option<u32> {
        (self.samples > 1 && self.samples != 4).then_some(self.samples)
    }

    /// The configuration a context is created with.
    pub fn of(a: &ContextAttribs) -> SurfaceConfig {
        let color_format = if a.color_format != 0 { a.color_format } else if a.alpha { GL_RGBA8 } else { GL_RGB8 };
        SurfaceConfig {
            color_format,
            depth: a.depth,
            stencil: a.stencil,
            samples: SurfaceConfig::sample_count(a.samples),
            double_buffered: a.double_buffered,
            stereo: a.stereo,
        }
    }

    /// Nominal R, G, B, A sizes of the color buffers.
    pub fn sizes(&self) -> [u32; 4] {
        color_sizes(self.color_format)
    }

    /// The color buffers have no alpha channel (alpha reads as 1, writes are masked).
    pub fn no_alpha(&self) -> bool {
        self.sizes()[3] == 0
    }

    /// The color buffer clear value of a new / invalidated buffer.
    fn clear_value(&self) -> [f64; 4] {
        [0.0, 0.0, 0.0, if self.no_alpha() { 1.0 } else { 0.0 }]
    }
}

/// A color buffer of the default framebuffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Buf {
    BackLeft = 0,
    FrontLeft = 1,
    BackRight = 2,
    FrontRight = 3,
}

/// The distinct buffers a draw buffer name selects (at most four: no allocation).
#[derive(Clone, Copy)]
pub struct BufSet {
    len: u8,
    bufs: [Buf; 4],
}

impl std::ops::Deref for BufSet {
    type Target = [Buf];
    fn deref(&self) -> &[Buf] {
        &self.bufs[..self.len as usize]
    }
}

impl Buf {
    const ALL: [Buf; 4] = [Buf::BackLeft, Buf::FrontLeft, Buf::BackRight, Buf::FrontRight];
}

/// One color buffer: its texture (multisampled when the configuration is) and the resolve texture.
#[derive(Clone, Debug)]
pub(crate) struct ColorBuf {
    /// The buffer's texture: multisampled, or with one array layer per sample when emulated (then `view` is the array
    /// view, linear).
    pub texture: TextureId,
    pub view: TextureViewId,
    /// The single-sample texture and view a multisampled buffer resolves to (for an emulated buffer: the image reads
    /// and presentation load, refreshed by [`Context::resolve_default`]).
    pub resolve: Option<(TextureId, TextureViewId)>,
    /// sRGB storage only: views of the buffer (and its resolve texture) in the sRGB format, which render passes write
    /// through (writes are encoded, as in the TS engine; reads and presentation use the linear views above).
    pub srgb: Option<(TextureViewId, Option<TextureViewId>)>,
    /// Emulated storage: the 2D view of each sample's layer (what the render passes of that sample write).
    pub emu: Option<Arc<[TextureViewId]>>,
}

impl ColorBuf {
    /// The views a render pass writes: the buffer's and its resolve target's (sRGB ones for sRGB storage).
    pub fn render_views(&self) -> (TextureViewId, Option<TextureViewId>) {
        self.srgb.unwrap_or((self.view, self.resolve.map(|r| r.1)))
    }

    /// The single-sample image of the buffer (the resolve texture when multisampled): what is read and presented.
    pub fn image(&self) -> (TextureId, TextureViewId) {
        self.resolve.unwrap_or((self.texture, self.view))
    }
}

/// The textures of a default framebuffer.
#[derive(Clone, Debug)]
pub(crate) struct DefaultFramebuffer {
    pub width: u32,
    pub height: u32,
    pub config: SurfaceConfig,
    /// The GPU format the color views use (the linear twin of an sRGB storage format).
    pub view_format: TextureFormat,
    /// The format render passes write (the sRGB storage format itself: writes are encoded).
    pub render_format: TextureFormat,
    /// The color buffers by [`Buf`]; the ones the configuration lacks are `None`.
    pub bufs: [Option<ColorBuf>; 4],
    /// The depth/stencil texture and its view (`None`: the configuration has neither buffer; an array view when
    /// emulated).
    pub depth_stencil: Option<(TextureId, TextureViewId)>,
    /// Emulated storage: the 2D view of each sample's layer of the depth/stencil texture.
    pub depth_emu: Option<Arc<[TextureViewId]>>,
}

/// The 2D views of the layers `0..n` of a texture (one per sample of an emulated image).
fn sample_views(adapter: &dyn GraphicsAdapter, texture: TextureId, n: u32) -> Arc<[TextureViewId]> {
    (0..n)
        .map(|s| {
            adapter.create_texture_view(
                texture,
                &TextureViewDesc { dimension: Some(ViewDimension::D2), base_array_layer: s, array_layer_count: Some(1), ..TextureViewDesc::default() },
            )
        })
        .collect()
}

/// The linear twin of an sRGB format.
fn linear_of(f: TextureFormat) -> TextureFormat {
    match f {
        TextureFormat::Rgba8UnormSrgb => TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8UnormSrgb => TextureFormat::Bgra8Unorm,
        f => f,
    }
}

const COLOR_USAGE: u32 = texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING;

impl DefaultFramebuffer {
    /// Creates the textures (sizes below 1 become 1: WebGPU has no empty textures).
    pub fn new(adapter: &dyn GraphicsAdapter, width: u32, height: u32, config: SurfaceConfig) -> Self {
        let size = Extent3d::d2(width.max(1), height.max(1));
        // A color format without a table entry (or storage) is RGBA8, as in the TS engine.
        let mut config = config;
        let info = format_info(config.color_format, adapter.features()).or_else(|| {
            config.color_format = GL_RGBA8;
            format_info(GL_RGBA8, adapter.features())
        });
        let storage_format = info.map_or(TextureFormat::Rgba8Unorm, |i| i.gpu);
        let view_format = linear_of(storage_format);
        // Emulated sample counts: one array layer per sample, single-sample textures (see the module documentation).
        let emu = config.emulated_samples();
        let layers = emu.unwrap_or(1);
        let sized = Extent3d { width: size.width, height: size.height, depth_or_array_layers: layers };
        // The view of a color texture: linear for an sRGB storage format (the `view_format` twin), arrayed when emulated.
        let color_view = |t: TextureId, array: bool| {
            let desc = TextureViewDesc {
                format: (view_format != storage_format).then_some(view_format),
                dimension: array.then_some(ViewDimension::D2Array),
                ..TextureViewDesc::default()
            };
            adapter.create_texture_view(t, &desc)
        };
        let twin = if view_format != storage_format { vec![view_format] } else { Vec::new() };
        let mut bufs: [Option<ColorBuf>; 4] = [None, None, None, None];
        for b in Buf::ALL {
            let wanted = match b {
                Buf::BackLeft => true,
                Buf::FrontLeft => config.double_buffered,
                Buf::BackRight => config.stereo,
                Buf::FrontRight => config.stereo && config.double_buffered,
            };
            if !wanted {
                continue;
            }
            let t = adapter.create_texture(&TextureDesc {
                label: "default framebuffer color",
                size: sized,
                mip_level_count: 1,
                sample_count: if emu.is_some() { 1 } else { config.samples },
                dimension: TextureDimension::D2,
                format: storage_format,
                usage: COLOR_USAGE,
                view_formats: twin.clone(),
            });
            let v = color_view(t, emu.is_some());
            let resolve = (config.samples > 1).then(|| {
                let r = adapter.create_texture(&TextureDesc {
                    label: "default framebuffer resolve",
                    size: Extent3d::d2(size.width, size.height),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: storage_format,
                    usage: COLOR_USAGE,
                    view_formats: twin.clone(),
                });
                (r, color_view(r, false))
            });
            let srgb = (emu.is_none() && view_format != storage_format).then(|| {
                let sv = |t| adapter.create_texture_view(t, &TextureViewDesc::default());
                (sv(t), resolve.map(|r| sv(r.0)))
            });
            let emu_views = emu.map(|n| sample_views(adapter, t, n));
            bufs[b as usize] = Some(ColorBuf { texture: t, view: v, resolve, srgb, emu: emu_views });
        }
        let (depth_stencil, depth_emu) = if config.depth || config.stencil {
            let t = adapter.create_texture(&TextureDesc {
                label: "default framebuffer depth/stencil",
                size: sized,
                mip_level_count: 1,
                sample_count: if emu.is_some() { 1 } else { config.samples },
                dimension: TextureDimension::D2,
                format: DEPTH_STENCIL_FORMAT,
                usage: COLOR_USAGE,
                view_formats: Vec::new(),
            });
            let v = adapter.create_texture_view(t, &TextureViewDesc { dimension: emu.map(|_| ViewDimension::D2Array), ..TextureViewDesc::default() });
            (Some((t, v)), emu.map(|n| sample_views(adapter, t, n)))
        } else {
            (None, None)
        };
        DefaultFramebuffer { width: size.width, height: size.height, config, view_format, render_format: storage_format, bufs, depth_stencil, depth_emu }
    }

    /// The depth/stencil view of sample `s` (the buffer's view when it is not emulated).
    pub fn depth_view(&self, s: u32) -> Option<TextureViewId> {
        let (_, v) = self.depth_stencil?;
        Some(self.depth_emu.as_ref().map_or(v, |p| p[s as usize]))
    }

    /// The color buffer `b`, aliased to the buffer standing in for it when the configuration lacks it (front: the back
    /// buffer, right: the left buffer).
    pub fn buf(&self, b: Buf) -> &ColorBuf {
        let c = |b: Buf| self.bufs[b as usize].as_ref();
        let found = match b {
            Buf::BackLeft => c(b),
            Buf::FrontLeft => c(b).or_else(|| c(Buf::BackLeft)),
            Buf::BackRight => c(b).or_else(|| c(Buf::BackLeft)),
            Buf::FrontRight => c(b).or_else(|| c(Buf::BackRight)).or_else(|| c(Buf::FrontLeft)).or_else(|| c(Buf::BackLeft)),
        };
        // (The back left buffer always exists.)
        found.or_else(|| self.bufs[0].as_ref()).expect("default framebuffer without a back buffer")
    }

    /// The back left buffer (what `glDrawBuffer(GL_BACK)` of a mono context draws to).
    pub fn color_buf(&self) -> &ColorBuf {
        self.buf(Buf::BackLeft)
    }

    /// The view of the back left color buffer.
    #[cfg(test)]
    pub fn color_view(&self) -> TextureViewId {
        self.color_buf().view
    }

    /// The buffers a draw buffer name selects (GL 4.6 table 17.4), aliased by the configuration and without
    /// duplicates; the back buffers come before the front ones (the TS clears the back buffer first). Names that
    /// are not default buffers select the back left buffer.
    pub fn draw_set(&self, name: GLenum) -> BufSet {
        use Buf::*;
        let stereo = self.config.stereo;
        let set: &[Buf] = match (name, stereo) {
            (GL_FRONT_LEFT, _) => &[FrontLeft],
            (GL_FRONT_RIGHT, true) => &[FrontRight],
            (GL_BACK_RIGHT, true) => &[BackRight],
            (GL_FRONT, false) => &[FrontLeft],
            (GL_FRONT, true) => &[FrontLeft, FrontRight],
            (GL_BACK, true) => &[BackLeft, BackRight],
            (GL_LEFT, _) | (GL_FRONT_AND_BACK, false) => &[BackLeft, FrontLeft],
            (GL_RIGHT, true) => &[BackRight, FrontRight],
            (GL_FRONT_AND_BACK, true) => &[BackLeft, BackRight, FrontLeft, FrontRight],
            _ => &[BackLeft],
        };
        let mut out = BufSet { len: 0, bufs: [Buf::BackLeft; 4] };
        let mut seen = [None::<TextureId>; 4];
        for &b in set {
            let t = self.buf(b).texture;
            if !seen[..out.len as usize].contains(&Some(t)) {
                seen[out.len as usize] = Some(t);
                out.bufs[out.len as usize] = b;
                out.len += 1;
            }
        }
        out
    }

    /// The buffer a read buffer name selects (table 17.5).
    pub fn read_buf(&self, name: GLenum) -> Buf {
        match name {
            GL_FRONT | GL_FRONT_LEFT | GL_LEFT | GL_FRONT_AND_BACK => Buf::FrontLeft,
            GL_RIGHT | GL_FRONT_RIGHT if self.config.stereo => Buf::FrontRight,
            GL_BACK_RIGHT if self.config.stereo => Buf::BackRight,
            _ => Buf::BackLeft,
        }
    }

    /// Records the clear of buffer `b` (and, with `depth_stencil`, of the depth / stencil buffer) as a pass of its own.
    /// Emulated storage: one pass per sample layer (each clearing that layer's depth / stencil too).
    pub fn record_clear(&self, stream: &mut CommandStream, b: Buf, depth_stencil: bool) {
        self.record_clear_depth(stream, b, depth_stencil, 1.0);
    }

    /// [`DefaultFramebuffer::record_clear`] with the depth buffer cleared to `depth`.
    fn record_clear_depth(&self, stream: &mut CommandStream, b: Buf, depth_stencil: bool, depth: f32) {
        let c = self.buf(b);
        let ds_for = |s: u32| {
            if !depth_stencil {
                return None;
            }
            self.depth_view(s).map(|view| {
                DepthStencilAttachment::new(
                    view,
                    DEPTH_STENCIL_FORMAT,
                    self.config.depth.then_some(LoadOp::Clear(depth)),
                    self.config.stencil.then_some(LoadOp::Clear(0)),
                )
            })
        };
        let pass = |stream: &mut CommandStream, view: TextureViewId, resolve: Option<TextureViewId>, ds: Option<DepthStencilAttachment>| {
            stream.begin_render_pass(RenderPassDesc {
                color: vec![Some(ColorAttachment { view, resolve_target: resolve, depth_slice: None, load: LoadOp::Clear(self.config.clear_value()), store: true })],
                depth_stencil: ds,
                occlusion_query_set: None,
            });
        };
        match &c.emu {
            None => pass(stream, c.view, c.resolve.map(|r| r.1), ds_for(0)),
            Some(views) => {
                for (s, &v) in views.iter().enumerate() {
                    pass(stream, v, None, ds_for(s as u32));
                }
            }
        }
    }

    /// Records the initial clear of a new default framebuffer (WebGPU zero-initialises, GL wants depth 1): every
    /// color buffer to (0, 0, 0, 0) (alpha 1 without an alpha channel), depth to 1 when the configuration has a depth
    /// buffer, stencil to 0 when it has a stencil buffer. A pass per buffer (nothing is submitted).
    pub fn record_initial_clear(&self, stream: &mut CommandStream) {
        self.record_initial_clear_depth(stream, 1.0);
    }

    /// The initial clear of a window-system drawable ([`super::Surface`]: an EGL / GLX window, pbuffer or pixmap):
    /// the same, with the depth buffer at 0. GL leaves the initial contents undefined, and the desktop drivers start
    /// it at 0 (NVIDIA 610 and Mesa radeonsi read back 0.0 from a new EGL pbuffer); programs depend on that: Ogre-Next
    /// with reverse depth (clears to 0) draws its HUD into a window depth buffer it never clears (Stunt Rally 3's
    /// minimap: depth 0.5, GL_GEQUAL), which a depth of 1 rejects.
    pub fn record_initial_surface_clear(&self, stream: &mut CommandStream) {
        self.record_initial_clear_depth(stream, 0.0);
    }

    fn record_initial_clear_depth(&self, stream: &mut CommandStream, depth: f32) {
        let mut done: Vec<TextureId> = Vec::new();
        let mut first = true;
        for b in Buf::ALL {
            let Some(c) = self.bufs[b as usize].as_ref() else { continue };
            if done.contains(&c.texture) {
                continue;
            }
            done.push(c.texture);
            self.record_clear_depth(stream, b, first, depth);
            first = false;
        }
    }

    /// Records the buffer exchange / copy of `eglSwapBuffers` / `glXSwapBuffers` for a double-buffered configuration:
    /// the back buffers become visible in the front buffers and stay (copy), or the two trade places (`exchange`,
    /// `GLX_SWAP_EXCHANGE_OML`: the back buffer then holds the previous front buffer). Single-buffered: nothing.
    /// Emulated buffers copy every sample layer (their resolve images are refreshed when they are read).
    pub fn record_swap(&mut self, stream: &mut CommandStream, exchange: bool) {
        if !self.config.double_buffered {
            return;
        }
        for (back, front) in [(Buf::BackLeft, Buf::FrontLeft), (Buf::BackRight, Buf::FrontRight)] {
            let (Some(b), Some(f)) = (self.bufs[back as usize].clone(), self.bufs[front as usize].clone()) else { continue };
            if exchange {
                self.bufs[back as usize] = Some(f);
                self.bufs[front as usize] = Some(b);
                continue;
            }
            let layers = self.config.emulated_samples().unwrap_or(1);
            let size = Extent3d { width: self.width, height: self.height, depth_or_array_layers: layers };
            let copy = |t: TextureId| TextureCopy { texture: t, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
            stream.command(Command::CopyTextureToTexture { src: copy(b.texture), dst: copy(f.texture), size });
            if let (Some(br), Some(fr), None) = (b.resolve, f.resolve, self.config.emulated_samples()) {
                let size = Extent3d::d2(self.width, self.height);
                stream.command(Command::CopyTextureToTexture { src: copy(br.0), dst: copy(fr.0), size });
            }
        }
    }

    /// Releases the GPU objects.
    pub fn release(&self, adapter: &dyn GraphicsAdapter) {
        for b in self.bufs.iter().flatten() {
            for (t, v) in [Some((b.texture, b.view)), b.resolve].into_iter().flatten() {
                adapter.release(Resource::TextureView(v));
                adapter.release(Resource::Texture(t));
            }
            if let Some((v, r)) = b.srgb {
                adapter.release(Resource::TextureView(v));
                if let Some(r) = r {
                    adapter.release(Resource::TextureView(r));
                }
            }
            for &v in b.emu.iter().flat_map(|p| p.iter()) {
                adapter.release(Resource::TextureView(v));
            }
        }
        if let Some((t, v)) = self.depth_stencil {
            adapter.release(Resource::TextureView(v));
            adapter.release(Resource::Texture(t));
        }
        for &v in self.depth_emu.iter().flat_map(|p| p.iter()) {
            adapter.release(Resource::TextureView(v));
        }
    }
}
