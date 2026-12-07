//! `glDrawPixels`, `glBitmap` and `glCopyPixels` (port of `src/gl/compat/pixel-rectangles.ts`): the groups are
//! unpacked on the CPU into an internal RGBA32F texture and drawn as a rectangle with the internal pixel program
//! (`internal_draw.rs`), so every per-fragment operation applies. In `GL_FEEDBACK` mode the commands produce tokens;
//! in `GL_SELECT` mode they draw nothing.

use gpu::{TextureAspect, TextureViewDesc, ViewDimension};

use super::internal_draw::PixelKind;
use super::pixel_transfer::TransferKind;
use crate::pixel_legacy::WindowImage;
use crate::enums::*;
use crate::formats::{client_image_size, decode_client_pixels, format_type_error, unpack_bitmap};
use crate::framebuffers::read_pixels::Buffer;
use crate::framebuffers::DrawTargets;
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, SrcMs};
use crate::state::PixelStore;
use crate::textures::{PixelDst, PixelSrc};
use crate::types::{GLenum, GLint, GLsizei};
use crate::{Context, GlError, GlResult};

/// `GL_DEPTH_STENCIL_TO_RGBA_NV` / `GL_DEPTH_STENCIL_TO_BGRA_NV` (NV_copy_depth_to_color).
const DEPTH_STENCIL_TO_RGBA_NV: GLenum = 0x886E;
const DEPTH_STENCIL_TO_BGRA_NV: GLenum = 0x886F;

/// The integer client formats (`GL_RED_INTEGER` ... `GL_BGRA_INTEGER`; the NV 0x8d97 / 0x8d9c / 0x8d9d members).
fn is_int_format(format: GLenum) -> bool {
    matches!(
        format,
        GL_RED_INTEGER | GL_GREEN_INTEGER | GL_BLUE_INTEGER | GL_RG_INTEGER | GL_RGB_INTEGER | GL_RGBA_INTEGER | GL_BGR_INTEGER | GL_BGRA_INTEGER | 0x8d97 | 0x8d9c | 0x8d9d
    )
}

/// A depth buffer is attached to the targets (TS `hasDepthBuffer`).
fn has_depth_buffer(t: &DrawTargets) -> bool {
    t.depth.is_some_and(|d| d.depth)
}

/// A stencil buffer is attached to the targets (TS `hasStencilBuffer`).
fn has_stencil_buffer(t: &DrawTargets) -> bool {
    t.depth.is_some_and(|d| d.stencil)
}

impl Context {
    /// Runs `f` with the color pixel transfer state at its identity (groups already transferred on the CPU) (TS
    /// `withIdentityColorTransfer`).
    pub(crate) fn with_identity_color_transfer<R>(&mut self, f: impl FnOnce(&mut Context) -> R) -> R {
        let saved = self.compat.pixel.transfer.clone();
        let t = &mut self.compat.pixel.transfer;
        t.map_color = false;
        t.scale = [1.0; 4];
        t.bias = [0.0; 4];
        let r = f(self);
        self.compat.pixel.transfer = saved;
        r
    }

    /// `with_identity_color_transfer` for depth too: the transfers already ran on the CPU.
    pub(crate) fn with_identity_transfer<R>(&mut self, f: impl FnOnce(&mut Context) -> R) -> R {
        let saved = self.compat.pixel.transfer.clone();
        let t = &mut self.compat.pixel.transfer;
        t.map_color = false;
        t.scale = [1.0; 4];
        t.bias = [0.0; 4];
        t.depth_scale = 1.0;
        t.depth_bias = 0.0;
        let r = f(self);
        self.compat.pixel.transfer = saved;
        r
    }

    /// Draws a window-mapped pixel rectangle (the EXT pixel transform of a rotated or sheared matrix): one quad per run
    /// of covered pixels, at the raster position plus the window origin, the texels of the transferred image. Pixels
    /// outside the image get no fragment (the runs), so no fragment is written for them.
    pub(crate) fn draw_window_image(&mut self, func: &str, kind: PixelKind, win: &WindowImage, rx: f64, ry: f64) -> GlResult<()> {
        if win.runs.is_empty() {
            return Ok(());
        }
        let (w, h) = (win.width, win.height);
        let img = self.float_texture(&win.data, w, h)?;
        let (ox, oy) = (rx + win.origin[0] as f64, ry + win.origin[1] as f64);
        let r = self.with_identity_transfer(|c| {
            for &(row, x0, x1) in &win.runs {
                let cy = oy + f64::from(row);
                let clip = [ox + f64::from(x0), cy, ox + f64::from(x1), cy + 1.0];
                c.draw_pixel_rect_clip(func, img, w, h, ox, oy, 1.0, 1.0, kind, None, Some(clip))?;
            }
            Ok(())
        });
        self.release_internal_texture(img);
        r
    }

    /// Draws a float image on the CPU transferred groups as an RGBA pixel rectangle through the identity transfer, then
    /// releases the texture.
    #[allow(clippy::too_many_arguments)]
    fn draw_transferred(&mut self, func: &str, data: &[f32], w: u32, h: u32, x: f64, y: f64, zx: f64, zy: f64) -> GlResult<()> {
        let img = self.float_texture(data, w, h)?;
        let r = self.with_identity_color_transfer(|c| c.draw_pixel_rect(func, img, w, h, x, y, zx, zy, PixelKind::Rgba, None));
        self.release_internal_texture(img);
        r
    }

    /// `glDrawPixels`.
    pub fn draw_pixels(&mut self, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, pixels: PixelSrc<'_>) -> GlResult<()> {
        let func = "glDrawPixels";
        self.compat_only(func)?;
        if let Some(e) = self.ff_integer_error(func) {
            return Err(e);
        }
        if width < 0 || height < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative size")));
        }
        let int_format = is_int_format(format);
        // GL 3.0: integer formats are INVALID_OPERATION for glDrawPixels, whatever the type (api-drawpixels).
        let ft = format_type_error(format, type_, true, !int_format);
        if ft != 0 {
            return Err(GlError { code: ft, message: format!("{func}: invalid format/type 0x{format:x}/0x{type_:x}").into() });
        }
        // Integer formats need integer color buffers (EXT_texture_integer: undefined otherwise; INVALID_OPERATION).
        if int_format {
            return Err(GlError::invalid_operation(format!("{func}: integer formats are not supported for pixel rectangles")));
        }
        if format == GL_DEPTH_STENCIL && type_ != GL_UNSIGNED_INT_24_8 && type_ != GL_FLOAT_32_UNSIGNED_INT_24_8_REV {
            return Err(GlError::invalid_enum(format!("{func}: GL_DEPTH_STENCIL needs a packed depth-stencil type")));
        }
        let fb = self.framebuffers.draw;
        let t = self.fb_targets(fb, None).map_err(|_| GlError::invalid_framebuffer_operation(format!("{func}: framebuffer incomplete")))?;
        if (format == GL_STENCIL_INDEX || format == GL_DEPTH_STENCIL) && !has_stencil_buffer(&t) {
            return Err(GlError::invalid_operation(format!("{func}: no stencil buffer")));
        }
        if format == GL_DEPTH_STENCIL && !has_depth_buffer(&t) {
            return Err(GlError::invalid_operation(format!("{func}: no depth buffer")));
        }
        let store = PixelStore { image_height: 0, skip_images: 0, ..self.state.unpack };
        let need = client_image_size(width as u32, height as u32, 1, format, type_, &store).map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX));
        let need = if width != 0 && height != 0 { need } else { 0 };
        let src = self.unpack_bytes(pixels, need, type_, func)?;
        let Some(src) = src else { return Ok(()) };
        if self.compat.select.mode == GL_FEEDBACK {
            if self.compat.raster.valid {
                let v = self.feedback_raster_vertex();
                self.feedback_token(GL_DRAW_PIXEL_TOKEN, v);
            }
            return Ok(());
        }
        if self.compat.select.mode == GL_SELECT || !self.compat.raster.valid || width == 0 || height == 0 {
            return Ok(());
        }
        let (w, h) = (width as u32, height as u32);
        let mut vals = decode_client_pixels(&src, w, h, format, type_, &store)
            .map_err(|e| GlError::invalid_operation(format!("{func}: {e:?}")))?;
        if (format == GL_STENCIL_INDEX || format == GL_DEPTH_STENCIL) && self.compat.pixel.transfer.index_shift >= 0 {
            // Stencil indices only matter modulo 2^8 (the buffer's bits) when shifted left: reduce them before the
            // float32 image, which cannot hold 32-bit indices exactly.
            let k = usize::from(format != GL_STENCIL_INDEX);
            let mut i = k;
            while i < vals.len() {
                vals[i] = ((vals[i] % 256.0) + 256.0) % 256.0;
                i += 4;
            }
        }
        let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let ([zx, zy], [ox, oy]) = self.pixel_zoom_factors();
        let (rx, ry) = (self.compat.raster.pos[0] + ox, self.compat.raster.pos[1] + oy);
        let kind = match format {
            GL_COLOR_INDEX => PixelKind::Index,
            GL_DEPTH_COMPONENT => PixelKind::Depth,
            GL_STENCIL_INDEX => PixelKind::Stencil,
            GL_DEPTH_STENCIL => PixelKind::DepthStencil,
            _ => PixelKind::Rgba,
        };
        if matches!(kind, PixelKind::Rgba | PixelKind::Index) && (self.imaging_active(2) || self.pixel_transform_active()) {
            // Imaging subset and the window mapping of the EXT pixel transform: every color pixel transfer operation
            // runs on the CPU.
            let Some(r) = self.cpu_pixel_pipeline(f32s, w, h, 2, kind == PixelKind::Index) else { return Ok(()) };
            if r.width == 0 || r.height == 0 {
                return Ok(());
            }
            if self.pixel_transform_active() {
                let win = self.pixel_transform_window(&r.data, r.width, r.height);
                return self.draw_window_image(func, PixelKind::Rgba, &win, rx, ry);
            }
            return self.draw_transferred(func, &r.data, r.width, r.height, rx, ry, zx, zy);
        }
        let mut f32s = f32s;
        if kind == PixelKind::Depth {
            self.depth_pixel_pipeline(&mut f32s, w, h, 2);
            if self.pixel_transform_active() {
                let win = self.pixel_transform_window(&f32s, w, h);
                return self.draw_window_image(func, PixelKind::Depth, &win, rx, ry);
            }
        }
        let stencil_tex = if kind == PixelKind::DepthStencil {
            // Slot 0 depth, slot 1 stencil: a second texture holds the stencil indices in R.
            let mut st = vec![0f32; w as usize * h as usize * 4];
            for i in 0..w as usize * h as usize {
                st[i * 4] = f32s[i * 4 + 1];
            }
            Some(self.float_texture(&st, w, h)?)
        } else {
            None
        };
        let img = match self.float_texture(&f32s, w, h) {
            Ok(i) => i,
            Err(e) => {
                if let Some(s) = stencil_tex {
                    self.release_internal_texture(s);
                }
                return Err(e);
            }
        };
        let r = self.draw_pixel_rect(func, img, w, h, rx, ry, zx, zy, kind, stencil_tex);
        self.release_internal_texture(img);
        if let Some(s) = stencil_tex {
            self.release_internal_texture(s);
        }
        r
    }

    /// `glBitmap`.
    pub fn bitmap(&mut self, width: GLsizei, height: GLsizei, xorig: f32, yorig: f32, xmove: f32, ymove: f32, bitmap: PixelSrc<'_>) -> GlResult<()> {
        let func = "glBitmap";
        self.compat_only(func)?;
        if width < 0 || height < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative size")));
        }
        // GL 4.6 compatibility 14.8: an incomplete draw framebuffer is an error also for an empty bitmap or an invalid
        // raster position.
        let fb = self.framebuffers.draw;
        if self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{func}: framebuffer incomplete")));
        }
        if !self.compat.raster.valid {
            return Ok(());
        }
        let store = PixelStore { image_height: 0, skip_images: 0, ..self.state.unpack };
        let bytes = if width != 0 && height != 0 {
            let need = client_image_size(width as u32, height as u32, 1, GL_COLOR_INDEX, GL_BITMAP, &store).map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX));
            match self.unpack_bytes(bitmap, need, GL_BITMAP, func)? {
                Some(b) => b.into_owned(),
                None => return Ok(()),
            }
        } else {
            Vec::new()
        };
        let [rx, ry, rz, rw] = self.compat.raster.pos;
        let mode = self.compat.select.mode;
        if mode == GL_FEEDBACK {
            let v = self.feedback_raster_vertex();
            self.feedback_token(GL_BITMAP_TOKEN, v);
        } else if mode == GL_RENDER && width != 0 && height != 0 {
            self.fb_targets(fb, None).map_err(|_| GlError::invalid_framebuffer_operation(format!("{func}: framebuffer incomplete")))?;
            let (w, h) = (width as u32, height as u32);
            let bits = unpack_bitmap(&bytes, w, h, &store);
            let mut f32s = vec![0f32; w as usize * h as usize * 4];
            for (i, b) in bits.iter().enumerate() {
                f32s[i * 4] = f32::from(*b);
            }
            let img = self.float_texture(&f32s, w, h)?;
            // GL 4.6 compatibility 14.8: the lower left corner is at (floor(xr - xo), floor(yr - yo)); no zoom.
            let r = self.draw_pixel_rect(func, img, w, h, (rx - f64::from(xorig)).floor(), (ry - f64::from(yorig)).floor(), 1.0, 1.0, PixelKind::Bitmap, None);
            self.release_internal_texture(img);
            r?;
        }
        self.compat.raster.pos = [rx + f64::from(xmove), ry + f64::from(ymove), rz, rw];
        Ok(())
    }

    /// A region of the read framebuffer as an internal RGBA32F texture: color (read buffer, converted to float
    /// RGBA), depth (R) or stencil indices (R). Pixels outside the framebuffer read as 0 (TS `readRegionTexture`).
    /// Returns the texture's name.
    pub(crate) fn read_region_texture(&mut self, func: &str, what: Buffer, x: GLint, y: GLint, w: u32, h: u32) -> GlResult<u32> {
        let fb = self.framebuffers.read;
        let (img, _) = self.read_source_images(fb, what, func)?;
        let int_kind = matches!(img.info.kind, crate::formats::ComponentKind::Sint | crate::formats::ComponentKind::Uint);
        if what == Buffer::Color && int_kind {
            return Err(GlError::invalid_operation(format!("{func}: integer color buffers cannot be copied as pixel rectangles")));
        }
        let tex = self.internal_texture_object(w, h)?;
        let Some(gpu_tex) = tex.gpu else { return Err(GlError::out_of_memory(format!("{func}: no storage"))) };
        let mut temps: Vec<gpu::TextureViewId> = Vec::new();
        let dst_view = self.adapter.create_texture_view(
            gpu_tex,
            &TextureViewDesc { format: None, dimension: Some(ViewDimension::D2), aspect: TextureAspect::All, base_mip_level: 0, mip_level_count: Some(1), base_array_layer: 0, array_layer_count: Some(1) },
        );
        temps.push(dst_view);
        let (view, kind) = match what {
            Buffer::Color => (img.view, SampleKind::of_format(img.format)),
            Buffer::Depth | Buffer::DepthStencil => {
                let aspect = if img.info.stencil { TextureAspect::DepthOnly } else { TextureAspect::All };
                (self.aspect_view_of(&img, aspect, &mut temps), SampleKind::Depth)
            }
            Buffer::Stencil => {
                let v = if img.info.depth { self.aspect_view_of(&img, TextureAspect::StencilOnly, &mut temps) } else { img.view };
                (v, SampleKind::Uint)
            }
        };
        let ms = if img.samples > 1 { MsBlit { src: SrcMs::Native, samples: img.samples, ..MsBlit::default() } } else { MsBlit::default() };
        let (xf, yf) = (x as f32, y as f32);
        self.blit_ms(
            &BlitSource { view, kind, width: img.width, height: img.height, clip_to_source: true },
            ms,
            &BlitTarget::color(dst_view, gpu::TextureFormat::Rgba32Float, w, h),
            [xf, yf, xf + w as f32, yf + h as f32],
            [0.0, 0.0, w as f32, h as f32],
            false,
            None,
        );
        for v in temps {
            self.stream.release_after_submit(gpu::Resource::TextureView(v));
        }
        Ok(self.internal_texture_register(tex))
    }

    /// A 2D view of one aspect of an image (released with the temporaries).
    fn aspect_view_of(&mut self, img: &crate::framebuffers::targets::Image, aspect: TextureAspect, temps: &mut Vec<gpu::TextureViewId>) -> gpu::TextureViewId {
        let v = self.adapter.create_texture_view(
            img.texture,
            &TextureViewDesc { format: None, dimension: Some(ViewDimension::D2), aspect, base_mip_level: img.level, mip_level_count: Some(1), base_array_layer: img.layer, array_layer_count: Some(1) },
        );
        temps.push(v);
        v
    }

    /// `glCopyPixels`.
    pub fn copy_pixels(&mut self, x: GLint, y: GLint, width: GLsizei, height: GLsizei, type_: GLenum) -> GlResult<()> {
        let func = "glCopyPixels";
        self.compat_only(func)?;
        if type_ == GL_COLOR {
            if let Some(e) = self.ff_integer_error(func) {
                return Err(e);
            }
        }
        // GL_DEPTH_STENCIL: ARB_framebuffer_object / EXT_packed_depth_stencil (GL 3.0+). NV_copy_depth_to_color:
        // DEPTH_STENCIL_TO_RGBA_NV / _BGRA_NV copy packed 24/8 depth-stencil values as colors.
        let to_color = type_ == DEPTH_STENCIL_TO_RGBA_NV || type_ == DEPTH_STENCIL_TO_BGRA_NV;
        if ![GL_COLOR, GL_DEPTH, GL_STENCIL, GL_DEPTH_STENCIL].contains(&type_) && !to_color {
            return Err(GlError::invalid_enum(format!("{func}: invalid type 0x{type_:x}")));
        }
        if width < 0 || height < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative size")));
        }
        let dfb = self.framebuffers.draw;
        let dt = self.fb_targets(dfb, None).map_err(|_| GlError::invalid_framebuffer_operation(format!("{func}: draw framebuffer incomplete")))?;
        let rfb = self.framebuffers.read;
        if rfb != 0 {
            if self.framebuffer_status_mut(rfb) != GL_FRAMEBUFFER_COMPLETE {
                return Err(GlError::invalid_framebuffer_operation(format!("{func}: read framebuffer incomplete")));
            }
            if self.fb_sample_info(rfb).0 > 1 {
                return Err(GlError::invalid_operation(format!("{func}: the read framebuffer is multisampled")));
            }
        }
        let want_depth = type_ == GL_DEPTH || type_ == GL_DEPTH_STENCIL || to_color;
        let want_stencil = type_ == GL_STENCIL || type_ == GL_DEPTH_STENCIL || to_color;
        if want_depth && (self.read_depth_image(rfb, false).is_none() || !has_depth_buffer(&dt)) {
            return Err(GlError::invalid_operation(format!("{func}: no depth buffer")));
        }
        if want_stencil && (self.read_depth_image(rfb, true).is_none() || !has_stencil_buffer(&dt)) {
            return Err(GlError::invalid_operation(format!("{func}: no stencil buffer")));
        }
        let read_none = self.framebuffers.get(rfb).is_some_and(|f| f.read_buffer == GL_NONE);
        if type_ == GL_COLOR && read_none {
            return Err(GlError::invalid_operation(format!("{func}: read buffer is GL_NONE")));
        }
        if self.compat.select.mode == GL_FEEDBACK {
            if self.compat.raster.valid {
                let v = self.feedback_raster_vertex();
                self.feedback_token(GL_COPY_PIXEL_TOKEN, v);
            }
            return Ok(());
        }
        if self.compat.select.mode == GL_SELECT || !self.compat.raster.valid || width == 0 || height == 0 {
            return Ok(());
        }
        if self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
            return Ok(());
        }
        let (w, h) = (width as u32, height as u32);
        let ([zx, zy], [ox, oy]) = self.pixel_zoom_factors();
        let (rx, ry) = (self.compat.raster.pos[0] + ox, self.compat.raster.pos[1] + oy);
        if to_color {
            // The region's UNSIGNED_INT_24_8 values (read back), their bytes from the most significant as R, G, B (B,
            // G, R) and A, drawn as colors.
            let mut bytes = vec![0u8; w as usize * h as usize * 4];
            let saved_pack = self.state.pack;
            let saved_buf = self.bound_buffer_name(GL_PIXEL_PACK_BUFFER);
            let saved_transfer = std::mem::take(&mut self.compat.pixel.transfer);
            let _ = self.bind_buffer(GL_PIXEL_PACK_BUFFER, 0);
            self.state.pack = PixelStore { alignment: 4, row_length: 0, skip_pixels: 0, skip_rows: 0, skip_images: 0, image_height: 0, swap_bytes: false, lsb_first: false, ..saved_pack };
            let r = self.read_pixels(x, y, width, height, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, PixelDst::Client(&mut bytes));
            self.state.pack = saved_pack;
            self.compat.pixel.transfer = saved_transfer;
            let _ = self.bind_buffer(GL_PIXEL_PACK_BUFFER, saved_buf);
            r?;
            let mut data = vec![0f32; w as usize * h as usize * 4];
            for (i, c) in bytes.chunks_exact(4).enumerate() {
                let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let (r, g, b) = ((v >> 24) as f32 / 255.0, ((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0);
                let a = (v & 255) as f32 / 255.0;
                let px = if type_ == DEPTH_STENCIL_TO_RGBA_NV { [r, g, b, a] } else { [b, g, r, a] };
                data[i * 4..i * 4 + 4].copy_from_slice(&px);
            }
            return self.draw_transferred(func, &data, w, h, rx, ry, zx, zy);
        }
        if type_ == GL_COLOR && (self.imaging_active(2) || self.pixel_transform_active()) {
            // Imaging subset and the EXT pixel transform: the region is read back and transferred on the CPU.
            let Some(px) = self.read_color_groups(x, y, width, height, func)? else { return Ok(()) };
            let Some(r) = self.cpu_pixel_pipeline(px, w, h, 2, false) else { return Ok(()) };
            if r.width == 0 || r.height == 0 {
                return Ok(());
            }
            if self.pixel_transform_active() {
                let win = self.pixel_transform_window(&r.data, r.width, r.height);
                return self.draw_window_image(func, PixelKind::Rgba, &win, rx, ry);
            }
            return self.draw_transferred(func, &r.data, r.width, r.height, rx, ry, zx, zy);
        }
        if type_ == GL_COLOR {
            let img = self.read_region_texture(func, Buffer::Color, x, y, w, h)?;
            let r = self.draw_pixel_rect(func, img, w, h, rx, ry, zx, zy, PixelKind::Rgba, None);
            self.release_internal_texture(img);
            return r;
        }
        if type_ == GL_DEPTH && (self.depth_transform_active() || self.pixel_transform_active() || self.pixel_transfer_active(TransferKind::Depth)) {
            // Depth pixel transfer (DEPTH_SCALE / DEPTH_BIAS, the image transforms): the region is read back as depth
            // floats (without the transfer, which is applied once below), transferred on the CPU and drawn.
            let mut bytes = vec![0u8; w as usize * h as usize * 4];
            let saved_pack = self.state.pack;
            let saved_buf = self.bound_buffer_name(GL_PIXEL_PACK_BUFFER);
            let saved_transfer = std::mem::take(&mut self.compat.pixel.transfer);
            let _ = self.bind_buffer(GL_PIXEL_PACK_BUFFER, 0);
            self.state.pack = PixelStore { alignment: 4, row_length: 0, skip_pixels: 0, skip_rows: 0, skip_images: 0, image_height: 0, swap_bytes: false, lsb_first: false, ..saved_pack };
            let r = self.read_pixels(x, y, width, height, GL_DEPTH_COMPONENT, GL_FLOAT, PixelDst::Client(&mut bytes));
            self.state.pack = saved_pack;
            self.compat.pixel.transfer = saved_transfer;
            let _ = self.bind_buffer(GL_PIXEL_PACK_BUFFER, saved_buf);
            r?;
            let mut px = vec![0f32; w as usize * h as usize * 4];
            for (i, c) in bytes.chunks_exact(4).enumerate() {
                px[i * 4] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            self.depth_pixel_pipeline(&mut px, w, h, 2);
            if self.pixel_transform_active() {
                let win = self.pixel_transform_window(&px, w, h);
                return self.draw_window_image(func, PixelKind::Depth, &win, rx, ry);
            }
            let img = self.float_texture(&px, w, h)?;
            let r = self.draw_pixel_rect(func, img, w, h, rx, ry, zx, zy, PixelKind::Depth, None);
            self.release_internal_texture(img);
            return r;
        }
        let dimg = if want_depth { Some(self.read_region_texture(func, Buffer::Depth, x, y, w, h)?) } else { None };
        let simg = if want_stencil {
            match self.read_region_texture(func, Buffer::Stencil, x, y, w, h) {
                Ok(s) => Some(s),
                Err(e) => {
                    if let Some(d) = dimg {
                        self.release_internal_texture(d);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        let r = match (dimg, simg) {
            (Some(d), Some(s)) => self.draw_pixel_rect(func, d, w, h, rx, ry, zx, zy, PixelKind::DepthStencil, Some(s)),
            (Some(d), None) => self.draw_pixel_rect(func, d, w, h, rx, ry, zx, zy, PixelKind::Depth, None),
            (None, Some(s)) => self.draw_pixel_rect(func, s, w, h, rx, ry, zx, zy, PixelKind::Stencil, None),
            (None, None) => Ok(()),
        };
        for t in [dimg, simg].into_iter().flatten() {
            self.release_internal_texture(t);
        }
        r
    }
}
