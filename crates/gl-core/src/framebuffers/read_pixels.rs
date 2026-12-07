//! `glReadPixels` / `glReadnPixels` from the read framebuffer (port of `src/gl/framebuffers/read-pixels.ts`).
//!
//! The region is clipped to the image; pixels outside leave the client memory untouched. Color of any format,
//! depth, stencil and depth-stencil are read; depth and stencil go through the passes' staging (copies of those
//! aspects must cover whole subresources). With a `GL_PIXEL_PACK_BUFFER` bound the data is an offset: when the
//! texel layout is the client layout the copy is recorded on the GPU (no waiting), else the texels are read
//! back, converted and written to the buffer.
//!
//! Compatibility pixel transfer and legacy formats: `compat/read_pixels.rs`. Multisample reads are an error, as GL.

use crate::passes::StagedTexels;
use gpu::{BufferCopy, Command, Extent3d, Origin3d, ReadSource, TextureAspect, TextureCopy};

use crate::readback::{ClientMem, OutMem, ReadStep, StepFn};

use super::targets::Image;
use crate::buffers::PackTarget;
use crate::enums::*;
use crate::formats::{
    client_datum_size, client_desc, client_image_segments, client_image_size, client_pixel_size, compute_layout,
    convert_readback, format_type_error, gpu_desc, is_integer_client_format, Chan, ClientKind, ComponentKind,
    FormatInfo, TexelLayout,
};
use crate::state::PixelStore;
use crate::textures::PixelDst;
use crate::types::{GLenum, GLint, GLsizei};
use crate::{Context, GlError, GlResult};

/// Which buffer of the read framebuffer a read takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Buffer {
    Color,
    Depth,
    Stencil,
    DepthStencil,
}

impl Buffer {
    pub(crate) fn of_format(format: GLenum) -> Buffer {
        match format {
            GL_DEPTH_COMPONENT => Buffer::Depth,
            GL_STENCIL_INDEX => Buffer::Stencil,
            GL_DEPTH_STENCIL => Buffer::DepthStencil,
            _ => Buffer::Color,
        }
    }
}

/// Whether the client `(format, type)` layout equals the texel layout of the format, so that texel rows can be
/// copied as they are.
fn layouts_identical(info: &FormatInfo, format: GLenum, type_: GLenum, store: &PixelStore) -> bool {
    if store.swap_bytes || store.invert || !cfg!(target_endian = "little") || info.legacy.is_some() || info.depth || info.stencil {
        return false;
    }
    let Some(d) = client_desc(format, type_) else { return false };
    let g = gpu_desc(info.gpu);
    let TexelLayout::Chan(c) = g.layout else { return false };
    if d.kind != ClientKind::Color || d.packed || d.n != usize::from(g.n) || info.components != g.n || d.slots[..d.n] != g.order[..d.n] {
        return false;
    }
    let int = d.integer;
    let ok = match c {
        Chan::U8N => type_ == GL_UNSIGNED_BYTE && !int,
        Chan::U8 => type_ == GL_UNSIGNED_BYTE && int,
        Chan::S8N => type_ == GL_BYTE && !int,
        Chan::S8 => type_ == GL_BYTE && int,
        Chan::U16N => type_ == GL_UNSIGNED_SHORT && !int,
        Chan::U16 => type_ == GL_UNSIGNED_SHORT && int,
        Chan::S16N => type_ == GL_SHORT && !int,
        Chan::S16 => type_ == GL_SHORT && int,
        Chan::F16 => type_ == GL_HALF_FLOAT,
        Chan::F32 => type_ == GL_FLOAT,
        Chan::U32 => type_ == GL_UNSIGNED_INT && int,
        Chan::S32 => type_ == GL_INT && int,
        Chan::St8 => false,
    };
    ok && matches!(info.kind, ComponentKind::Uint | ComponentKind::Sint) == int
}

/// The destination start is a multiple of the texel size and of 4 (WebGPU buffer copies).
fn start_aligned(bpt: u64, start: u64) -> bool {
    start.is_multiple_of(4) && start.is_multiple_of(bpt)
}

/// Whether a GPU copy of `r.w` x `r.h` texels of `bpt` bytes can fill the pack buffer at `off` with `layout`: the
/// rows and offsets obey the 4-byte copy rules and stay inside the buffer.
fn pack_copy_fits(bpt: u64, r: &Region, off: u64, layout: &crate::formats::Layout, t: &PackTarget) -> bool {
    let row_bytes = u64::from(r.w) * bpt;
    let start = off + layout.start;
    let stride = layout.row_stride;
    start.is_multiple_of(4) && stride.is_multiple_of(4) && row_bytes.is_multiple_of(4) && start + u64::from(r.h - 1) * stride + row_bytes <= t.gpu_size
}

/// The region of an image a read covers, with the client placement of its first pixel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    /// Pixels / rows of the client rectangle clipped away on the left / bottom.
    pub skip_x: u32,
    pub skip_y: u32,
}

fn convert_error(cmd: &str, e: crate::formats::FormatError) -> GlError {
    GlError::invalid_operation(format!("{cmd}: {e}"))
}

impl Context {
    /// The `(format, type)` `GL_IMPLEMENTATION_COLOR_READ_*` report for the read framebuffer.
    pub(crate) fn color_read_format_type(&self) -> (GLenum, GLenum) {
        self.color_read_format_type_of(self.framebuffers.read)
    }

    /// The same for framebuffer `fb`.
    pub(crate) fn color_read_format_type_of(&self, fb: u32) -> (GLenum, GLenum) {
        let rb = self.framebuffers.get(fb).map_or(GL_NONE, |f| f.read_buffer);
        let info = if rb == GL_NONE { None } else { self.fb_image_info(fb, rb) };
        let Some(ai) = info else { return (GL_RGBA, GL_UNSIGNED_BYTE) };
        let Some(info) = ai.info else { return (GL_RGBA, GL_UNSIGNED_BYTE) };
        // Integer buffers prefer the type of their channel width (8 and 16 bit ones read as BYTE / SHORT, as drivers
        // report), which is also a valid read with INT / UNSIGNED_INT.
        let int_type = |signed: bool| match (super::renderbuffers::component_sizes(&info, false)[0], signed) {
            (8, true) => GL_BYTE,
            (8, false) => GL_UNSIGNED_BYTE,
            (16, true) => GL_SHORT,
            (16, false) => GL_UNSIGNED_SHORT,
            (_, true) => GL_INT,
            (_, false) => GL_UNSIGNED_INT,
        };
        let (f, t) = match info.kind {
            ComponentKind::Sint => (GL_RGBA_INTEGER, int_type(true)),
            ComponentKind::Uint if ai.internal == GL_RGB10_A2UI => (GL_RGBA_INTEGER, GL_UNSIGNED_INT),
            ComponentKind::Uint => (GL_RGBA_INTEGER, int_type(false)),
            _ if ai.internal == GL_RGB10_A2 => (GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV),
            ComponentKind::Float => (GL_RGBA, GL_FLOAT),
            _ if info.gpu.as_str().ends_with("16unorm") => (GL_RGBA, GL_UNSIGNED_SHORT),
            _ if info.gpu.as_str().ends_with("16snorm") => (GL_RGBA, GL_SHORT),
            ComponentKind::Snorm => (GL_RGBA, GL_BYTE),
            _ => (GL_RGBA, GL_UNSIGNED_BYTE),
        };
        // Native ES: the format with the read buffer's components (RED for R8, as ES drivers report).
        if self.is_native_es() && info.legacy.is_none() && (f == GL_RGBA || f == GL_RGBA_INTEGER) {
            let int = f == GL_RGBA_INTEGER;
            if info.components == 1 && info.base == GL_RED {
                return (if int { GL_RED_INTEGER } else { GL_RED }, t);
            }
            if info.components == 2 && info.base == GL_RG {
                return (if int { GL_RG_INTEGER } else { GL_RG }, t);
            }
        }
        (f, t)
    }

    /// The pack store as `glReadPixels` uses it (no 3D image state).
    pub(crate) fn read_store(&self) -> PixelStore {
        PixelStore { image_height: 0, skip_images: 0, ..self.state.pack }
    }

    /// ES 3.2 section 16.1.2: a color read takes RGBA (RGBA_INTEGER) with the type of the read buffer's component
    /// kind, or the implementation-chosen `IMPLEMENTATION_COLOR_READ_FORMAT` / `_TYPE`.
    fn check_es_read_format(&self, img: &Image, format: GLenum, ty: GLenum, cmd: &str) -> GlResult<()> {
        let (impl_f, impl_t) = self.color_read_format_type();
        let k = img.info.kind;
        let mut base = match k {
            ComponentKind::Sint => (GL_RGBA_INTEGER, GL_INT),
            ComponentKind::Uint => (GL_RGBA_INTEGER, GL_UNSIGNED_INT),
            ComponentKind::Float => (GL_RGBA, GL_FLOAT),
            ComponentKind::Snorm => (GL_RGBA, GL_BYTE),
            _ => (GL_RGBA, GL_UNSIGNED_BYTE),
        };
        // EXT_texture_norm16 / EXT_render_snorm: 16-bit normalized buffers read as (UNSIGNED_)SHORT.
        // (Also where 32-bit floats hold them, on a device without the formats.)
        let gpu = img.info.gpu.as_str();
        if gpu.ends_with("16unorm") || gpu.ends_with("16snorm") || crate::formats::norm16_held(&img.info).is_some() {
            base.1 = if k == ComponentKind::Snorm { GL_SHORT } else { GL_UNSIGNED_SHORT };
        }
        let ok = (format == base.0 && ty == base.1)
            || (format == impl_f && ty == impl_t)
            || (img.internal == GL_RGB10_A2 && format == GL_RGBA && ty == GL_UNSIGNED_INT_2_10_10_10_REV);
        if ok {
            Ok(())
        } else {
            Err(GlError::invalid_operation(format!("{cmd}: format/type not allowed for this read buffer")))
        }
    }

    /// Validates a read's arguments that do not depend on the framebuffer; returns the client bytes it needs and, on a
    /// native ES context, a format/type `INVALID_OPERATION` that is reported after the read buffer rule (ES 3.2
    /// section 16.1.2; 0 when none).
    fn check_read_args(&self, w: GLsizei, h: GLsizei, format: GLenum, ty: GLenum, cmd: &str) -> GlResult<(usize, GLenum)> {
        if w < 0 || h < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative size")));
        }
        // GL 4.6 section 18.2.2: DEPTH_STENCIL takes only the packed depth-stencil types.
        if format == GL_DEPTH_STENCIL && ty != GL_UNSIGNED_INT_24_8 && ty != GL_FLOAT_32_UNSIGNED_INT_24_8_REV {
            return Err(GlError::invalid_enum(format!("{cmd}: GL_DEPTH_STENCIL needs a packed depth-stencil type")));
        }
        let native_es = self.is_native_es();
        // OpenGL ES 3.2 section 16.1.2: the ES formats and types only; color formats.
        if native_es && (!crate::textures::es_read_format_ok(format) || !crate::textures::es_client_type_ok(ty) || ty == GL_UNSIGNED_INT_24_8 || ty == GL_FLOAT_32_UNSIGNED_INT_24_8_REV) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid format/type 0x{format:X}/0x{ty:X}")));
        }
        let code = format_type_error(format, ty, self.legacy_formats(), !self.is_es());
        if code != 0 {
            if native_es && code == GL_INVALID_OPERATION {
                return Ok((0, code));
            }
            return Err(GlError { code, message: format!("{cmd}: invalid format/type 0x{format:X}/0x{ty:X}").into() });
        }
        let need = client_image_size(w as u32, h as u32, 1, format, ty, &self.read_store())
            .ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid format/type combination")))?;
        Ok((usize::try_from(need).map_err(|_| GlError::invalid_value(format!("{cmd}: size overflow")))?, 0))
    }

    /// The client bytes `glReadPixels` of a `w` x `h` region writes under the current pack state.
    pub fn read_pixels_size(&self, w: GLsizei, h: GLsizei, format: GLenum, ty: GLenum) -> GlResult<usize> {
        self.check_read_args(w, h, format, ty, "glReadPixels").map(|(n, _)| n)
    }

    /// `glReadPixels` of the read framebuffer. Waits for the GPU unless the data goes to a pack buffer by a GPU
    /// copy; with a [`PixelDst::Deferred`] destination in try-sync mode the wait is deferred (see `readback.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn read_pixels(&mut self, x: GLint, y: GLint, w: GLsizei, h: GLsizei, format: GLenum, ty: GLenum, dst: PixelDst<'_>) -> GlResult<()> {
        let cmd = "glReadPixels";
        // Compatibility profile: legacy formats and pixel transfer operations (`compat/read_pixels.rs`).
        if self.compat_read_wanted(format, ty) {
            return self.compat_read_pixels(x, y, w, h, format, ty, dst);
        }
        self.scrub_sparse();
        let (need, deferred) = self.check_read_args(w, h, format, ty, cmd)?;
        let fb = self.framebuffers.read;
        let buffer = Buffer::of_format(format);
        if fb != 0 && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: read framebuffer incomplete")));
        }
        // OVR_multiview: commands that read the framebuffer fail when it has more than one view.
        if self.fb_view_count(fb) > 1 {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: the read framebuffer has more than one view")));
        }
        let (img, stencil_img) = self.read_source_images(fb, buffer, cmd)?;
        if fb != 0 && (img.samples > 1 || img.gl_samples > 0) {
            return Err(GlError::invalid_operation(format!("{cmd}: the read framebuffer is multisampled")));
        }
        if self.is_native_es() && buffer == Buffer::Color {
            self.check_es_read_format(&img, format, ty, cmd)?;
        }
        if deferred != 0 {
            return Err(GlError { code: deferred, message: format!("{cmd}: invalid format/type 0x{format:X}/0x{ty:X}").into() });
        }
        let color = buffer == Buffer::Color;
        let int_format = is_integer_client_format(format);
        if color && int_format != matches!(img.info.kind, ComponentKind::Sint | ComponentKind::Uint) {
            return Err(GlError::invalid_operation(format!("{cmd}: integer read buffers require an *_INTEGER format and vice versa")));
        }
        if w == 0 || h == 0 {
            return Ok(());
        }
        // The destination is checked even when the region lies outside the framebuffer.
        let target: Option<PackTarget> = match &dst {
            PixelDst::Offset(off) => {
                if off % u64::from(client_datum_size(ty).clamp(1, 4)) != 0 {
                    return Err(GlError::invalid_operation(format!("{cmd}: pack buffer offset is not a multiple of the type size")));
                }
                match self.pixel_pack_target(*off, need as u64, cmd)? {
                    Some(t) => Some(t),
                    None => return Err(GlError::invalid_operation(format!("{cmd}: no destination"))),
                }
            }
            PixelDst::Client(out) => {
                if out.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: the destination is smaller than the pixel data")));
                }
                None
            }
            PixelDst::Deferred(m) => {
                if m.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: the destination is smaller than the pixel data")));
                }
                None
            }
            // (A zero-sized read returned above: without a pack buffer a null pointer has nowhere to write.)
            PixelDst::None => return Err(GlError::invalid_operation(format!("{cmd}: no destination"))),
        };
        // Clip to the image.
        let (iw, ih) = (i64::from(img.width), i64::from(img.height));
        let (x0, y0) = (i64::from(x).max(0), i64::from(y).max(0));
        let (x1, y1) = ((i64::from(x) + i64::from(w)).min(iw), (i64::from(y) + i64::from(h)).min(ih));
        if x1 <= x0 || y1 <= y0 {
            return Ok(());
        }
        let region = Region { x0: x0 as u32, y0: y0 as u32, w: (x1 - x0) as u32, h: (y1 - y0) as u32, skip_x: (x0 - i64::from(x)) as u32, skip_y: (y0 - i64::from(y)) as u32 };
        // GL 4.6 section 18.2.8: CLAMP_READ_COLOR clamps colors of fixed-point (FIXED_ONLY) or all buffers. Into
        // the types other than FLOAT, HALF_FLOAT and the packed float ones, a floating-point (or unsigned normalized)
        // buffer is clamped to [0, 1] whatever the read clamping: the signed integer types would keep [-1, 1] (only a
        // signed normalized buffer does, without read clamping); the unsigned ones clamp to [0, 1] on packing.
        let kind = img.info.kind;
        let clamp = self.clamp_read_color();
        let clamp_color = !self.is_es()
            && color
            && !int_format
            && (((clamp == GL_TRUE || (clamp == GL_FIXED_ONLY && kind != ComponentKind::Float)) && matches!(kind, ComponentKind::Snorm | ComponentKind::Float))
                || (kind == ComponentKind::Float && matches!(ty, GL_BYTE | GL_SHORT | GL_INT)));
        let mut store = self.read_store();
        let row_length = if store.row_length > 0 { store.row_length } else { w };
        store.skip_pixels += region.skip_x as i32;
        // MESA_pack_invert stores the rows in reverse order: the clipped region keeps its place in the whole image.
        store.skip_rows += if store.invert { h - region.skip_y as i32 - region.h as i32 } else { region.skip_y as i32 };
        store.row_length = row_length;
        let psize = u64::from(client_pixel_size(format, ty));
        let layout = compute_layout(region.w, region.h, psize as u32, &store).ok_or_else(|| GlError::invalid_value(format!("{cmd}: size overflow")))?;

        let (out, defer) = match dst {
            PixelDst::None => return Ok(()),
            PixelDst::Client(out) => (OutMem::Client(ClientMem::from_slice(&mut out[..need])), false),
            PixelDst::Deferred(m) => (OutMem::Client(m), true),
            PixelDst::Offset(off) => {
                let t = target.expect("checked above");
                if color && !clamp_color && self.try_read_into_pack_buffer(&img, &region, format, ty, &store, off, &layout, &t) {
                    self.buffer_written_by_gpu(t.name);
                    return Ok(());
                }
                // GL_FLOAT depth goes to the buffer on the GPU as well (staged depth is float32 whatever the
                // depth format; depth16unorm stays raw and takes the conversion path).
                let depth_float = buffer == Buffer::Depth && format == GL_DEPTH_COMPONENT && ty == GL_FLOAT && img.info.gpu != gpu::TextureFormat::Depth16Unorm;
                if depth_float && !store.swap_bytes && cfg!(target_endian = "little") && pack_copy_fits(4, &region, off, &layout, &t) {
                    let staged = self.read_depth_ms(img.texture, img.info.gpu, img.level, img.layer, (region.x0, region.y0, region.w, region.h), (img.width, img.height), img.samples);
                    if let ReadSource::Texture { texture, mip_level, origin, aspect, .. } = staged.source {
                        self.record_pack_copy(TextureCopy { texture, mip_level, origin, aspect }, 4, &region, off, &layout, &t);
                        // (The staging texture, if any, goes once the submission that copies from it is done.)
                        self.release_staged_read(&staged);
                        self.buffer_written_by_gpu(t.name);
                        return Ok(());
                    }
                }
                // Bytes skipped by the pack layout keep their contents.
                let gaps = client_image_segments(w as u32, h as u32, 1, format, ty, &self.read_store()).is_some();
                let buf = if gaps { self.read_buffer_range(t.name, off, need as u64, cmd)? } else { vec![0u8; need] };
                let out = OutMem::shared(buf);
                let step = self.plan_region_read(cmd, &img, stencil_img.as_ref(), buffer, &region, format, ty, &store, clamp_color, out.clone(), need);
                let name = t.name;
                let write = ReadStep {
                    srcs: Vec::new(),
                    staged: Vec::new(),
                    apply: Box::new(move |ctx, _| {
                        ctx.write_buffer_bytes(name, off, &out.take_shared());
                        Ok(())
                    }),
                };
                return self.run_read_steps(vec![step, write], cmd, true);
            }
        };
        let step = self.plan_region_read(cmd, &img, stencil_img.as_ref(), buffer, &region, format, ty, &store, clamp_color, out, need);
        self.run_read_steps(vec![step], cmd, defer)
    }

    /// The image(s) a read of `buffer` takes from framebuffer `fb`: the color / depth image, and for
    /// `DepthStencil` the stencil one.
    pub(crate) fn read_source_images(&mut self, fb: u32, buffer: Buffer, cmd: &str) -> GlResult<(Image, Option<Image>)> {
        match buffer {
            Buffer::Color => {
                let f = self.framebuffers.get(fb).ok_or_else(|| GlError::invalid_operation("invalid framebuffer"))?;
                if f.read_buffer == GL_NONE {
                    return Err(GlError::invalid_operation(format!("{cmd}: read buffer is GL_NONE")));
                }
                // Reads copy stored values: an sRGB image is viewed linear.
                let img = self.read_color_image(fb, false).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no attachment to read from")))?;
                Ok((img, None))
            }
            Buffer::Depth | Buffer::Stencil => {
                let img = self
                    .read_depth_image(fb, buffer == Buffer::Stencil)
                    .ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no depth/stencil buffer to read")))?;
                Ok((img, None))
            }
            Buffer::DepthStencil => {
                let d = self.read_depth_image(fb, false);
                let s = self.read_depth_image(fb, true);
                match (d, s) {
                    (Some(d), Some(s)) => Ok((d, Some(s))),
                    _ => Err(GlError::invalid_operation(format!("{cmd}: GL_DEPTH_STENCIL needs both depth and stencil attachments"))),
                }
            }
        }
    }

    /// Records the copy of a color region straight into the pack buffer. False: the layout or the copy alignment
    /// rules do not allow it.
    #[allow(clippy::too_many_arguments)]
    fn try_read_into_pack_buffer(&mut self, img: &Image, r: &Region, format: GLenum, ty: GLenum, store: &PixelStore, off: u64, layout: &crate::formats::Layout, t: &PackTarget) -> bool {
        let info = &img.info;
        if !info.copy_src || !layouts_identical(info, format, ty, store) {
            return false;
        }
        let bpt = u64::from(info.bytes_per_texel);
        if !start_aligned(bpt, off + layout.start) || !pack_copy_fits(bpt, r, off, layout, t) {
            return false;
        }
        let src = TextureCopy { texture: img.texture, mip_level: img.level, origin: Origin3d { x: r.x0, y: r.y0, z: img.layer }, aspect: TextureAspect::All };
        self.record_pack_copy(src, bpt, r, off, layout, t);
        true
    }

    /// Records the copy of the `r` region of `src` (texels of `bpt` bytes) into the pack buffer: directly when the
    /// layout rows are 256-byte aligned, else row by row through a temporary buffer. Needs [`pack_copy_fits`].
    fn record_pack_copy(&mut self, src: TextureCopy, bpt: u64, r: &Region, off: u64, layout: &crate::formats::Layout, t: &PackTarget) {
        let row_bytes = u64::from(r.w) * bpt;
        let start = off + layout.start;
        let stride = layout.row_stride;
        let size = Extent3d { width: r.w, height: r.h, depth_or_array_layers: 1 };
        if stride.is_multiple_of(256) {
            self.stream.command(Command::CopyTextureToBuffer {
                src,
                dst: BufferCopy { buffer: t.gpu, offset: start, bytes_per_row: stride as u32, rows_per_image: r.h },
                size,
            });
        } else {
            // Through a temporary buffer with 256-byte rows, then row by row into place.
            let pitch = row_bytes.next_multiple_of(256);
            let tmp = self.stream.temp_buffer("Twilight read pixels", pitch * u64::from(r.h), gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST);
            self.stream.command(Command::CopyTextureToBuffer {
                src,
                dst: BufferCopy { buffer: tmp, offset: 0, bytes_per_row: pitch as u32, rows_per_image: r.h },
                size,
            });
            for row in 0..u64::from(r.h) {
                self.stream.command(Command::CopyBufferToBuffer { src: tmp, src_offset: row * pitch, dst: t.gpu, dst_offset: start + row * stride, size: row_bytes });
            }
        }
    }

    /// Records the staging of a region read and returns the step that reads it back, converts it and packs it
    /// into `out` (`need` bytes: the client memory of the whole transfer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_region_read(
        &mut self,
        cmd: &'static str,
        img: &Image,
        stencil_img: Option<&Image>,
        buffer: Buffer,
        r: &Region,
        format: GLenum,
        ty: GLenum,
        store: &PixelStore,
        clamp_color: bool,
        out: OutMem,
        need: usize,
    ) -> ReadStep {
        let info = img.info;
        let level_size = (img.width, img.height);
        let rect = (r.x0, r.y0, r.w, r.h);
        let mut srcs = Vec::new();
        let mut staged = Vec::new();
        let combined = info.depth && info.stencil;
        // The sources, in order: the main data (color, depth, or stencil of a stencil-only format), then the
        // stencil bytes of a combined format.
        let (mut has_main, mut has_stencil) = (true, false);
        match buffer {
            Buffer::Color => srcs.push(ReadSource::Texture {
                texture: img.texture,
                mip_level: img.level,
                origin: Origin3d { x: r.x0, y: r.y0, z: img.layer },
                size: Extent3d { width: r.w, height: r.h, depth_or_array_layers: 1 },
                aspect: TextureAspect::All,
                bytes_per_texel: info.bytes_per_texel,
            }),
            Buffer::Depth | Buffer::DepthStencil => {
                let s = self.read_depth_ms(img.texture, info.gpu, img.level, img.layer, rect, level_size, img.samples);
                srcs.push(s.source);
                staged.push(s);
                if buffer == Buffer::DepthStencil {
                    let simg = stencil_img.unwrap_or(img);
                    let s = self.read_stencil_ms(simg.texture, simg.info.gpu, simg.level, simg.layer, rect, (simg.width, simg.height), simg.samples);
                    srcs.push(s.source);
                    staged.push(s);
                    has_stencil = true;
                }
            }
            Buffer::Stencil if combined => {
                has_main = false;
                has_stencil = true;
                let s = self.read_stencil_ms(img.texture, info.gpu, img.level, img.layer, rect, level_size, img.samples);
                srcs.push(s.source);
                staged.push(s);
            }
            Buffer::Stencil => {
                let s = self.read_stencil_ms(img.texture, info.gpu, img.level, img.layer, rect, level_size, img.samples);
                srcs.push(s.source);
                staged.push(s);
            }
        }
        let (w, h) = (r.w, r.h);
        let store = *store;
        // A depth16unorm region staged through the shader holds float depth: back to 16-bit texels.
        let fix_depth16 = has_main && matches!(buffer, Buffer::Depth | Buffer::DepthStencil) && info.gpu == gpu::TextureFormat::Depth16Unorm && staged.first().is_some_and(|s| s.texels == StagedTexels::F32);
        let apply: StepFn = Box::new(move |_, data| {
            let mut it = data.into_iter();
            let (mut main, mut bpr) = (Vec::new(), 0usize);
            if has_main {
                let (rb, d) = it.next().ok_or_else(|| GlError::out_of_memory(format!("{cmd}: missing readback data")))?;
                bpr = rb.bytes_per_row as usize;
                main = d;
                if fix_depth16 {
                    (main, bpr) = crate::textures::get::depth16_from_floats(&main, bpr, w as usize, h as usize);
                }
            }
            let stencil = if has_stencil {
                let (rb, d) = it.next().ok_or_else(|| GlError::out_of_memory(format!("{cmd}: missing readback data")))?;
                Some(tight_rows(&d, rb.bytes_per_row as usize, w as usize, h as usize))
            } else {
                None
            };
            out.with(need, |o| convert_readback(&main, bpr, w, h, 1, &info, format, ty, &store, o, stencil.as_deref(), clamp_color))
                .map_err(|e| convert_error(cmd, e))
        });
        ReadStep { srcs, staged, apply }
    }
}

/// `h` rows of `w` bytes from rows `pitch` bytes apart.
fn tight_rows(d: &[u8], pitch: usize, w: usize, h: usize) -> Vec<u8> {
    let mut tight = Vec::with_capacity(w * h);
    for row in 0..h {
        tight.extend_from_slice(&d[row * pitch..row * pitch + w]);
    }
    tight
}
