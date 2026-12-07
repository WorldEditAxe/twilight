//! Surfaces: default framebuffers shared by the contexts of a process (GLX / EGL drawables), the swap, and reading /
//! writing a surface's pixels (port of the surface half of `src/gl/framebuffers/default.ts`:
//! `createSurface`, `resizeSurface`, `bindSurface`, `surfaceSize`, `initViewport`, `readSurfacePixels`,
//! `writeSurfacePixels`, `swapBuffers`).
//!
//! A [`Surface`] is an `Arc` of one default framebuffer's buffers behind a mutex. Contexts bound to it (`bind_surface`)
//! hold an `Arc` each, so a destroyed surface (dropped by its registry) lives until the last context unbinds it, and
//! releases its GPU textures then. The adapter (the device) is shared by every context of the process; a context's
//! recorded work only reaches the GPU when it submits, so a context that draws to a surface another context reads
//! must flush (`bind_surface`, `swap_buffers` and the surface reads of the context itself submit).

use std::sync::{Arc, Mutex, MutexGuard};

use gpu::{
    texture_usage, CommandStream, Extent3d, Origin3d, ReadSource, Resource, SharedAdapter, TextureAspect, TextureCopy, TextureDesc,
    TextureDimension, TextureFormat, TextureViewDesc, ViewDimension,
};

use super::default::{Buf, DefaultFramebuffer, SurfaceConfig};
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, SampleSel};
use crate::{Context, GlError, GlResult};

/// A shared default framebuffer.
pub struct Surface {
    adapter: SharedAdapter,
    inner: Mutex<DefaultFramebuffer>,
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = self.lock();
        write!(f, "Surface({}x{}, {:?})", d.width, d.height, d.config)
    }
}

impl Surface {
    pub(crate) fn lock(&self) -> MutexGuard<'_, DefaultFramebuffer> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A new cleared surface. The clear is submitted at once (a command stream of its own: surfaces belong to no
    /// context), so that every context may use the surface.
    pub fn new(adapter: SharedAdapter, width: u32, height: u32, config: SurfaceConfig) -> Arc<Surface> {
        let d = DefaultFramebuffer::new(adapter.as_ref(), width, height, config);
        let mut stream = CommandStream::new(adapter.clone());
        d.record_initial_surface_clear(&mut stream);
        stream.flush();
        Arc::new(Surface { adapter, inner: Mutex::new(d) })
    }

    /// Recreates the buffers at a new size (the contents are cleared and submitted). The old textures are released at
    /// once: contexts that drew to the surface must have flushed.
    pub fn resize(&self, width: u32, height: u32) {
        let mut d = self.lock();
        let new = DefaultFramebuffer::new(self.adapter.as_ref(), width, height, d.config);
        let mut stream = CommandStream::new(self.adapter.clone());
        new.record_initial_surface_clear(&mut stream);
        stream.flush();
        std::mem::replace(&mut *d, new).release(self.adapter.as_ref());
    }

    /// The size of the surface.
    pub fn size(&self) -> (u32, u32) {
        let d = self.lock();
        (d.width, d.height)
    }

    /// The configuration of the surface.
    pub fn config(&self) -> SurfaceConfig {
        self.lock().config
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        self.lock().release(self.adapter.as_ref());
    }
}

/// The BGRA rows (top to bottom) of a surface.
#[derive(Debug)]
pub struct SurfacePixels {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Context {
    /// A copy of the buffers of the framebuffer the context draws to: the bound draw surface or its own.
    pub(crate) fn default_draw(&self) -> DefaultFramebuffer {
        match &self.framebuffers.draw_surface {
            Some(s) => s.lock().clone(),
            None => self.framebuffers.default.clone(),
        }
    }

    /// Runs `f` on the buffers the context draws to, without copying them ([`Context::default_draw`]). `f` must not
    /// lock the bound draw surface itself.
    pub(crate) fn with_default_draw<R>(&self, f: impl FnOnce(&DefaultFramebuffer) -> R) -> R {
        match &self.framebuffers.draw_surface {
            Some(s) => f(&s.lock()),
            None => f(&self.framebuffers.default),
        }
    }

    /// The same for the read framebuffer.
    pub(crate) fn default_read(&self) -> DefaultFramebuffer {
        match &self.framebuffers.read_surface {
            Some(s) => s.lock().clone(),
            None => self.framebuffers.default.clone(),
        }
    }

    /// The configuration of the context's own default framebuffer (what it was created with).
    pub fn own_surface_config(&self) -> SurfaceConfig {
        self.framebuffers.default.config
    }

    /// The configuration of the framebuffer the context draws to.
    pub fn surface_config(&self) -> SurfaceConfig {
        match &self.framebuffers.draw_surface {
            Some(s) => s.config(),
            None => self.framebuffers.default.config,
        }
    }

    /// A new surface of `width` x `height` (the context's configuration unless `config` is given), cleared and
    /// submitted so that any context may use it.
    pub fn create_surface(&mut self, width: u32, height: u32, config: Option<SurfaceConfig>) -> Arc<Surface> {
        self.submit();
        Surface::new(self.adapter.clone(), width, height, config.unwrap_or_else(|| self.own_surface_config()))
    }

    /// Makes `draw` and `read` the default framebuffer of the context (`None`: the context's own buffers).
    /// (glXMakeContextCurrent / eglMakeCurrent with a draw and a read drawable.) Submits the recorded work.
    pub fn bind_surface(&mut self, draw: Option<Arc<Surface>>, read: Option<Arc<Surface>>) {
        self.submit();
        self.framebuffers.draw_surface = draw;
        self.framebuffers.read_surface = read;
    }

    /// The size of a surface (`None`: the draw framebuffer).
    pub fn surface_size(&self, s: Option<&Arc<Surface>>) -> (u32, u32) {
        match s {
            Some(s) => s.size(),
            None => {
                let d = self.default_draw();
                (d.width, d.height)
            }
        }
    }

    /// Viewport and scissor rectangles = the drawable size (the first time a GLX / EGL context is made current).
    pub fn init_viewport(&mut self, width: u32, height: u32) {
        let (w, h) = (width.min(i32::MAX as u32) as i32, height.min(i32::MAX as u32) as i32);
        // (TS initViewport: viewport, scissor box and every indexed viewport / scissor.)
        self.state.viewport = [0.0, 0.0, w as f32, h as f32];
        self.state.scissor = [0, 0, w, h];
        self.state.vp.viewports.fill([0.0, 0.0, w as f32, h as f32]);
        self.state.vp.scissors.fill([0, 0, w, h]);
    }

    /// `eglSwapBuffers` / `glXSwapBuffers` of the draw framebuffer: a double-buffered one shows the back buffers in
    /// the front buffers (they stay: `EGL_BUFFER_PRESERVED`) or, with `exchange` (`GLX_SWAP_EXCHANGE_OML`), trades
    /// them; without `preserve_drawing_buffer` the back buffers are then cleared (undefined contents after a swap).
    /// Submits all the work.
    pub fn swap_buffers(&mut self, exchange: bool) {
        self.stream.end_pass();
        let preserve = self.attribs.preserve_drawing_buffer;
        let stream = &mut self.stream;
        let mut clear = |d: &mut DefaultFramebuffer| {
            d.record_swap(stream, exchange);
            if !preserve {
                d.record_clear(stream, Buf::BackLeft, true);
                if d.config.stereo {
                    d.record_clear(stream, Buf::BackRight, false);
                }
            }
        };
        match &self.framebuffers.draw_surface {
            Some(s) => clear(&mut s.lock()),
            None => clear(&mut self.framebuffers.default),
        }
        self.stream.end_pass();
        self.submit();
    }

    /// Reads a color buffer of a surface (`None`: the draw framebuffer; `front`: the front buffer of a double-buffered
    /// one, after `swap_buffers`: what a window shows) as 8-bit BGRA rows from top to bottom, the layout of a 24 / 32-bit
    /// X11 TrueColor image or a Wayland ARGB8888 / XRGB8888 buffer. Submits the pending work and waits.
    pub fn read_surface_pixels(&mut self, s: Option<&Arc<Surface>>, front: bool) -> GlResult<SurfacePixels> {
        let cmd = "readSurfacePixels";
        let d = match s {
            Some(s) => s.lock().clone(),
            None => self.default_draw(),
        };
        let b = if front && d.config.double_buffered { Buf::FrontLeft } else { Buf::BackLeft };
        self.resolve_default(&d, b);
        let (_, view) = d.buf(b).image();
        let (w, h) = (d.width, d.height);
        let adapter = self.adapter.clone();
        let tmp = adapter.create_texture(&TextureDesc {
            label: "Twilight present",
            size: Extent3d::d2(w, h),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Bgra8Unorm,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
            view_formats: Vec::new(),
        });
        let tview = adapter.create_texture_view(tmp, &TextureViewDesc::default());
        // The texture's row 0 is the bottom row of the framebuffer: the blit flips it.
        let source = BlitSource::new(view, SampleKind::of_format(d.view_format), w, h);
        let target = BlitTarget::color(tview, TextureFormat::Bgra8Unorm, w, h);
        self.blit_ms(&source, MsBlit::default(), &target, [0.0, 0.0, w as f32, h as f32], [0.0, h as f32, w as f32, 0.0], false, None);
        let src = ReadSource::Texture { texture: tmp, mip_level: 0, origin: Origin3d::default(), size: Extent3d::d2(w, h), aspect: TextureAspect::All, bytes_per_texel: 4 };
        let r = self.read_now(&src, cmd);
        self.stream.release_after_submit(Resource::TextureView(tview));
        self.stream.release_after_submit(Resource::Texture(tmp));
        let (rb, padded) = r?;
        let row = (w * 4) as usize;
        let stride = rb.bytes_per_row as usize;
        let mut data = Vec::with_capacity(row * h as usize);
        for y in 0..h as usize {
            let start = y * stride;
            data.extend_from_slice(padded.get(start..start + row).ok_or_else(|| GlError::out_of_memory("readSurfacePixels: short readback"))?);
        }
        Ok(SurfacePixels { width: w, height: h, data })
    }

    /// Writes 8-bit BGRA rows (top to bottom, `width` x `height`) into a color buffer of a surface (`None`: the draw
    /// framebuffer): the contents of an X11 pixmap a GLX pixmap drawable starts with. A multisampled surface gets the
    /// image in every sample and its resolve texture.
    pub fn write_surface_pixels(&mut self, s: Option<&Arc<Surface>>, front: bool, width: u32, height: u32, data: &[u8]) -> GlResult<()> {
        let d = match s {
            Some(s) => s.lock().clone(),
            None => self.default_draw(),
        };
        let (w, h) = (width.min(d.width), height.min(d.height));
        if w == 0 || h == 0 {
            return Ok(());
        }
        if data.len() < width as usize * height as usize * 4 {
            return Err(GlError::invalid_value("writeSurfacePixels: not enough pixel data"));
        }
        let no_alpha = d.config.no_alpha();
        // GL orientation (row 0 = bottom), RGBA, rows padded to 256 bytes.
        let bpr = ((w * 4) as usize).next_multiple_of(256);
        let mut rgba = vec![0u8; bpr * h as usize];
        for y in 0..h as usize {
            let srow = (height as usize - 1 - y) * width as usize * 4;
            let drow = y * bpr;
            for x in 0..w as usize {
                let (sp, dp) = (srow + x * 4, drow + x * 4);
                rgba[dp] = data[sp + 2];
                rgba[dp + 1] = data[sp + 1];
                rgba[dp + 2] = data[sp];
                rgba[dp + 3] = if no_alpha { 255 } else { data[sp + 3] };
            }
        }
        let adapter = self.adapter.clone();
        let tmp = adapter.create_texture(&TextureDesc {
            label: "Twilight surface write",
            size: Extent3d::d2(w, h),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
            view_formats: Vec::new(),
        });
        let tview = adapter.create_texture_view(tmp, &TextureViewDesc::default());
        self.stream.upload_texture(&rgba, bpr as u32, h, TextureCopy { texture: tmp, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All }, Extent3d::d2(w, h));
        let b = if front && d.config.double_buffered { Buf::FrontLeft } else { Buf::BackLeft };
        let cb = d.buf(b).clone();
        let source = BlitSource::new(tview, SampleKind::Float, w, h);
        let rect = [0.0, 0.0, w as f32, h as f32];
        let target = |view| BlitTarget::color(view, d.view_format, d.width, d.height);
        if let Some(samples) = d.config.emulated_samples() {
            // Every sample layer gets the image (linear views: the stored values are written as they are); the
            // resolve image is refreshed when it is read.
            for s in 0..samples {
                let v = self.adapter.create_texture_view(
                    cb.texture,
                    &TextureViewDesc { format: Some(d.view_format), dimension: Some(ViewDimension::D2), base_array_layer: s, array_layer_count: Some(1), ..TextureViewDesc::default() },
                );
                self.blit_ms(&source, MsBlit::default(), &target(v), rect, rect, false, None);
                self.stream.release_after_submit(Resource::TextureView(v));
            }
        } else if let Some((_, rview)) = cb.resolve {
            self.blit_ms(&source, MsBlit::default(), &target(rview), rect, rect, false, None);
            let ms = MsBlit { sel: SampleSel::PerSample, dst_samples: d.config.samples, ..MsBlit::default() };
            self.blit_ms(&source, ms, &target(cb.view), rect, rect, false, None);
        } else {
            self.blit_ms(&source, MsBlit::default(), &target(cb.view), rect, rect, false, None);
        }
        self.stream.release_after_submit(Resource::TextureView(tview));
        self.stream.release_after_submit(Resource::Texture(tmp));
        Ok(())
    }
}
