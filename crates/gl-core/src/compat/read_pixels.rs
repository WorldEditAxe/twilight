//! `glReadPixels` in the compatibility profile: legacy formats (`GL_LUMINANCE`, `GL_LUMINANCE_ALPHA`, `GL_ALPHA`,
//! `GL_STENCIL_INDEX` with `GL_BITMAP`, ...) and the pixel transfer operations. Port of `src/gl/compat/read-pixels.ts`.
//!
//! The read takes the pixel groups of the region as float values (a read step of the phase-2 readback model, see
//! `readback.rs`), then a second step without sources applies the transfer operations and packs the groups into the
//! client memory / pack buffer: it runs when the readbacks arrived (deferred in the browser, like every other read).

use super::pixel_transfer::{clamp01, js_round, TransferKind};
use crate::buffers::PackTarget;
use crate::enums::*;
use crate::formats::{
    client_image_segments, client_image_size, convert_readback, format_type_error, is_legacy_client_format, pack_bitmap,
    ComponentKind,
};
use crate::framebuffers::read_pixels::{Buffer, Region};
use crate::framebuffers::targets::Image;
use crate::readback::{ClientMem, OutMem, ReadStep, StepFn};
use crate::state::PixelStore;
use crate::textures::PixelDst;
use crate::types::{GLenum, GLint, GLsizei};
use crate::{Context, GlError, GlResult};

use super::cpu_pixel_transfer::js_i32;

/// How the groups a compatibility read gathered become client data.
#[derive(Clone, Copy, Debug)]
struct Conv {
    format: GLenum,
    type_: GLenum,
    depth: bool,
    stencil: bool,
    ds: bool,
    /// The read color clamp applies to the transferred groups.
    clamp_color: bool,
    /// The region the read covers and the client width the groups are laid out with.
    region: Region,
    width: u32,
    /// The client height of the rectangle.
    height: u32,
    /// The pack store of the command (without the clipping offsets).
    store: PixelStore,
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// The pack store of the inner float read: tight rows of the full client width, the region at its client place.
fn inner_store(width: u32, r: &Region) -> PixelStore {
    PixelStore { alignment: 4, row_length: width as i32, skip_pixels: r.skip_x as i32, skip_rows: r.skip_y as i32, ..PixelStore::default() }
}

fn clip_region(x: GLint, y: GLint, w: GLsizei, h: GLsizei, iw: u32, ih: u32) -> Option<Region> {
    let (x0, y0) = (i64::from(x).max(0), i64::from(y).max(0));
    let (x1, y1) = ((i64::from(x) + i64::from(w)).min(i64::from(iw)), (i64::from(y) + i64::from(h)).min(i64::from(ih)));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Region { x0: x0 as u32, y0: y0 as u32, w: (x1 - x0) as u32, h: (y1 - y0) as u32, skip_x: (x0 - i64::from(x)) as u32, skip_y: (y0 - i64::from(y)) as u32 })
}

impl Context {
    /// Whether `glReadPixels` of this format / type takes the compatibility path (TS `compatReadPixels`).
    pub(crate) fn compat_read_wanted(&self, format: GLenum, type_: GLenum) -> bool {
        if !self.is_compat() {
            return false;
        }
        let legacy = is_legacy_client_format(format) || type_ == GL_BITMAP;
        let kind = match format {
            GL_DEPTH_COMPONENT => Some(TransferKind::Depth),
            GL_STENCIL_INDEX => Some(TransferKind::Index),
            GL_DEPTH_STENCIL => None,
            _ => Some(TransferKind::Color),
        };
        let int_format = matches!(format, GL_RED_INTEGER | GL_GREEN_INTEGER | GL_BLUE_INTEGER | GL_RG_INTEGER | GL_RGB_INTEGER | GL_RGBA_INTEGER | GL_BGR_INTEGER | GL_BGRA_INTEGER);
        // DEPTH_STENCIL: the depth scale / bias and the stencil index transfer (shift, offset, S_TO_S map) apply too.
        let ds_transfer = format == GL_DEPTH_STENCIL && (self.pixel_transfer_active(TransferKind::Depth) || self.pixel_transfer_active(TransferKind::Index));
        if legacy || ds_transfer {
            return true;
        }
        match kind {
            Some(k) if !int_format => {
                self.pixel_transfer_active(k) || (k == TransferKind::Color && self.imaging_active(2)) || (k == TransferKind::Depth && self.depth_transform_active())
            }
            _ => false,
        }
    }

    /// The read color clamp of an inner float read (the clamp rule of the core read).
    fn inner_clamp(&self, img: &Image, color: bool) -> bool {
        let clamp = self.clamp_read_color();
        !self.is_es() && color && (clamp == GL_TRUE || (clamp == GL_FIXED_ONLY && img.info.kind != ComponentKind::Float)) && matches!(img.info.kind, ComponentKind::Snorm | ComponentKind::Float)
    }

    /// The step that reads `r` of `img` as float groups (`RGBA` / `DEPTH_COMPONENT` / `STENCIL_INDEX` of type
    /// `GL_FLOAT`) into `out`, laid out as [`inner_store`] says.
    fn float_read_step(&mut self, cmd: &'static str, img: &Image, buffer: Buffer, width: u32, r: &Region, out: OutMem, need: usize) -> ReadStep {
        let (format, clamp) = match buffer {
            Buffer::Color => (GL_RGBA, self.inner_clamp(img, true)),
            Buffer::Stencil => (GL_STENCIL_INDEX, false),
            _ => (GL_DEPTH_COMPONENT, false),
        };
        self.plan_region_read(cmd, img, None, buffer, r, format, GL_FLOAT, &inner_store(width, r), clamp, out, need)
    }

    /// RGBA float groups of a `w` x `h` region of the read framebuffer, without pixel transfer (pixels outside the
    /// framebuffer read as 0). Waits for the GPU (TS `readColorGroups`).
    pub(crate) fn read_color_groups(&mut self, x: GLint, y: GLint, w: GLsizei, h: GLsizei, cmd: &str) -> GlResult<Option<Vec<f32>>> {
        let n = (w.max(0) as usize).saturating_mul(h.max(0) as usize).saturating_mul(4);
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        let fb = self.framebuffers.read;
        let (img, _) = self.read_source_images(fb, Buffer::Color, cmd)?;
        let Some(region) = clip_region(x, y, w, h, img.width, img.height) else { return Ok(Some(vec![0.0; n])) };
        let out = OutMem::shared(vec![0u8; n * 4]);
        let step = self.float_read_step("glCopyTexImage", &img, Buffer::Color, w as u32, &region, out.clone(), n * 4);
        self.run_read_steps(vec![step], "glCopyTexImage", false)?;
        Ok(Some(f32s(&out.take_shared())))
    }

    /// The depth values of a `w` x `h` region of the read framebuffer (one float per pixel, row-major).
    pub(crate) fn read_depth_values(&mut self, x: GLint, y: GLint, w: GLsizei, h: GLsizei, cmd: &str) -> GlResult<Option<Vec<f32>>> {
        let n = (w.max(0) as usize).saturating_mul(h.max(0) as usize);
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        let fb = self.framebuffers.read;
        let (img, _) = self.read_source_images(fb, Buffer::Depth, cmd)?;
        let Some(region) = clip_region(x, y, w, h, img.width, img.height) else { return Ok(Some(vec![0.0; n])) };
        let out = OutMem::shared(vec![0u8; n * 4]);
        let step = self.float_read_step("glCopyTexImage", &img, Buffer::Depth, w as u32, &region, out.clone(), n * 4);
        self.run_read_steps(vec![step], "glCopyTexImage", false)?;
        Ok(Some(f32s(&out.take_shared())))
    }

    /// `glReadPixels` of a format / type [`Context::compat_read_wanted`] accepted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compat_read_pixels(&mut self, x: GLint, y: GLint, w: GLsizei, h: GLsizei, format: GLenum, ty: GLenum, dst: PixelDst<'_>) -> GlResult<()> {
        let cmd = "glReadPixels";
        if w < 0 || h < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative size")));
        }
        let ft = format_type_error(format, ty, true, true);
        if ft != 0 {
            return Err(GlError { code: ft, message: format!("{cmd}: invalid format/type 0x{format:X}/0x{ty:X}").into() });
        }
        // Color index reads need a color index framebuffer (RGBA contexts have none).
        if format == GL_COLOR_INDEX {
            return Err(GlError::invalid_operation(format!("{cmd}: no color index buffer")));
        }
        let store = self.read_store();
        let need = client_image_size(w as u32, h as u32, 1, format, ty, &store)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| GlError::invalid_value(format!("{cmd}: size overflow")))?;
        let target: Option<PackTarget> = match &dst {
            PixelDst::Offset(off) => match self.pixel_pack_target(*off, need as u64, cmd)? {
                Some(t) => Some(t),
                None => return Err(GlError::invalid_operation(format!("{cmd}: no destination"))),
            },
            PixelDst::Client(o) if o.len() < need => return Err(GlError::invalid_operation(format!("{cmd}: destination too small"))),
            PixelDst::Deferred(m) if m.len() < need => return Err(GlError::invalid_operation(format!("{cmd}: destination too small"))),
            PixelDst::None => return Err(GlError::invalid_operation(format!("{cmd}: no destination"))),
            _ => None,
        };
        if w == 0 || h == 0 {
            return Ok(());
        }
        let ds = format == GL_DEPTH_STENCIL;
        let depth = format == GL_DEPTH_COMPONENT || ds;
        let stencil = format == GL_STENCIL_INDEX;
        let fb = self.framebuffers.read;
        let main_buffer = if depth {
            Buffer::Depth
        } else if stencil {
            Buffer::Stencil
        } else {
            Buffer::Color
        };
        if fb != 0 && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: read framebuffer incomplete")));
        }
        let (img, _) = self.read_source_images(fb, main_buffer, cmd)?;
        let stencil_img = if ds { Some(self.read_source_images(fb, Buffer::Stencil, cmd)?.0) } else { None };
        if fb != 0 && (img.samples > 1 || img.gl_samples > 0) {
            return Err(GlError::invalid_operation(format!("{cmd}: the read framebuffer is multisampled")));
        }
        let color = !depth && !stencil;
        if color && matches!(img.info.kind, ComponentKind::Sint | ComponentKind::Uint) {
            return Err(GlError::invalid_operation(format!("{cmd}: integer read buffers require an *_INTEGER format and vice versa")));
        }
        let Some(region) = clip_region(x, y, w, h, img.width, img.height) else { return Ok(()) };
        // Read color clamping (GL 4.6 18.2.8): GL_TRUE, or GL_FIXED_ONLY with a fixed-point read buffer.
        let clamp = self.clamp_read_color();
        let clamp_color = color && (clamp == GL_TRUE || (clamp == GL_FIXED_ONLY && matches!(img.info.kind, ComponentKind::Unorm | ComponentKind::Snorm)));
        let conv = Conv { format, type_: ty, depth, stencil, ds, clamp_color, region, width: w as u32, height: h as u32, store };

        // The groups: color RGBA floats, or one float per pixel (depth; the stencil indices of DEPTH_STENCIL come
        // after the depth values).
        let px = (w as usize) * (h as usize);
        let main_len = px * if color { 16 } else { 4 };
        let tmp = OutMem::shared(vec![0u8; main_len]);
        let tmp_s = ds.then(|| OutMem::shared(vec![0u8; px * 4]));
        let mut steps = vec![self.float_read_step("glReadPixels", &img, main_buffer, w as u32, &region, tmp.clone(), main_len)];
        if let (Some(ts), Some(simg)) = (&tmp_s, &stencil_img) {
            steps.push(self.float_read_step("glReadPixels", simg, Buffer::Stencil, w as u32, &region, ts.clone(), px * 4));
        }

        let (out, defer, pack) = match dst {
            PixelDst::None => return Ok(()),
            PixelDst::Client(o) => (OutMem::Client(ClientMem::from_slice(&mut o[..need])), false, None),
            PixelDst::Deferred(m) => (OutMem::Client(m), true, None),
            PixelDst::Offset(off) => {
                let t = target.expect("checked above");
                // Bytes skipped by the pack layout keep their contents.
                let gaps = client_image_segments(w as u32, h as u32, 1, format, ty, &self.read_store()).is_some() || ty == GL_BITMAP;
                let buf = if gaps { self.read_buffer_range(t.name, off, need as u64, cmd)? } else { vec![0u8; need] };
                (OutMem::shared(buf), true, Some((t.name, off)))
            }
        };
        let dst_out = out.clone();
        let apply: StepFn = Box::new(move |ctx, _| {
            let main = tmp.take_shared();
            let sten = tmp_s.map(|s| s.take_shared());
            dst_out.with(need, |o| ctx.compat_finish_read(&conv, &main, sten.as_deref(), o))
        });
        steps.push(ReadStep { srcs: Vec::new(), staged: Vec::new(), apply });
        if let Some((name, off)) = pack {
            steps.push(ReadStep {
                srcs: Vec::new(),
                staged: Vec::new(),
                apply: Box::new(move |ctx, _| {
                    ctx.write_buffer_bytes(name, off, &out.take_shared());
                    Ok(())
                }),
            });
        }
        self.run_read_steps(steps, "glReadPixels", defer || pack.is_some())
    }

    /// The stencil index transfer: shift, offset and the `GL_PIXEL_MAP_S_TO_S` map.
    fn transfer_stencil(&self, s: f32) -> f32 {
        let t = &self.compat.pixel.transfer;
        let mut v = (f64::from(s) * 2f64.powi(t.index_shift)).floor() + f64::from(t.index_offset);
        if t.map_stencil {
            let m = &self.compat.pixel.maps[1];
            v = f64::from(m.get((js_i32(v) & (m.len() as i32 - 1)) as usize).copied().unwrap_or(0.0));
        }
        v as f32
    }

    /// Pixel transfer of the gathered groups and packing into `out` (the conversion half of the TS
    /// `compatReadPixelsAsync`). `main` holds the RGBA floats (color) or depth / stencil floats of the whole `width`
    /// x height client rectangle, `sten` the stencil floats of DEPTH_STENCIL.
    fn compat_finish_read(&mut self, c: &Conv, main: &[u8], sten: Option<&[u8]>, out: &mut [u8]) -> GlResult<()> {
        let cmd = "glReadPixels";
        let tmp = f32s(main);
        let tmp_s = sten.map(f32s);
        let r = &c.region;
        let (dx, dy, mut cw, mut ch) = (r.skip_x as usize, r.skip_y as usize, r.w as usize, r.h as usize);
        let width = c.width as usize;
        let t = self.compat.pixel.transfer.clone();
        let mut vals = vec![0f32; cw * ch * 4];
        for row in 0..ch {
            for col in 0..cw {
                let si = (row + dy) * width + (col + dx);
                let o = (row * cw + col) * 4;
                if c.depth {
                    vals[o] = clamp01(f64::from(tmp[si]) * t.depth_scale + t.depth_bias) as f32;
                    if let Some(ts) = &tmp_s {
                        vals[o + 1] = self.transfer_stencil(ts[si]);
                    }
                } else if c.stencil {
                    vals[o] = self.transfer_stencil(tmp[si]);
                } else {
                    for k in 0..4 {
                        let mut v = f64::from(tmp[si * 4 + k]) * t.scale[k] + t.bias[k];
                        if t.map_color {
                            let m = &self.compat.pixel.maps[6 + k];
                            v = f64::from(m.get(js_round(clamp01(v) * (m.len() - 1) as f64) as usize).copied().unwrap_or(0.0));
                        }
                        vals[o + k] = v as f32;
                    }
                }
            }
        }
        if c.depth && self.depth_transform_active() {
            // The depth values of the region are one image channel (HP_image_transform / EXT_pixel_transform).
            let d: Vec<f32> = (0..cw * ch).map(|i| vals[i * 4]).collect();
            for (i, v) in self.depth_transform_values(&d, cw as u32, ch as u32).into_iter().enumerate() {
                vals[i * 4] = v;
            }
        }
        if !c.depth && !c.stencil {
            if self.imaging_active(2) {
                // Imaging subset: color tables, convolution (which may shrink the image), color matrix, histogram, minmax.
                let Some(g) = self.apply_imaging(vals, cw as u32, ch as u32, 2) else { return Ok(()) };
                vals = g.data;
                (cw, ch) = (g.width as usize, g.height as usize);
                if cw == 0 || ch == 0 {
                    return Ok(());
                }
            }
            // GL 4.6 compatibility 18.2.8: LUMINANCE is R + G + B (clamped with the other components).
            if c.format == GL_LUMINANCE || c.format == GL_LUMINANCE_ALPHA {
                for g in vals.chunks_exact_mut(4) {
                    g[0] = (f64::from(g[0]) + f64::from(g[1]) + f64::from(g[2])) as f32;
                }
            }
            if c.clamp_color {
                for v in vals.iter_mut() {
                    *v = clamp01(f64::from(*v)) as f32;
                }
            }
        }
        // The destination store: skip the clipped-away pixels / rows (MESA_pack_invert keeps the clipped region in
        // its place of the whole image).
        let st = &c.store;
        let skip_rows = st.skip_rows + if st.invert { c.height as i32 - dy as i32 - r.h as i32 } else { dy as i32 };
        let dst_store = PixelStore { skip_pixels: st.skip_pixels + dx as i32, skip_rows, row_length: if st.row_length > 0 { st.row_length } else { width as i32 }, ..*st };
        let conv_err = |e: crate::formats::FormatError| GlError::invalid_operation(format!("{cmd}: {e}"));
        if c.stencil {
            // Indices: through the stencil8 description (one byte per pixel).
            let s8: Vec<u8> = (0..cw * ch).map(|i| (js_i32(f64::from(vals[i * 4])) & 0xff) as u8).collect();
            if c.type_ == GL_BITMAP {
                let bits: Vec<u8> = (0..cw * ch).map(|i| (js_i32(f64::from(vals[i * 4])) & 1) as u8).collect();
                pack_bitmap(&bits, cw as u32, ch as u32, &dst_store, out);
                return Ok(());
            }
            let info = self.format_of(GL_STENCIL_INDEX8).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no stencil format")))?;
            return convert_readback(&s8, cw, cw as u32, ch as u32, 1, &info, c.format, c.type_, &dst_store, out, None, false).map_err(conv_err);
        }
        if c.depth {
            let d32: Vec<f32> = (0..cw * ch).map(|i| vals[i * 4]).collect();
            let bytes = f32_bytes(&d32);
            if c.ds {
                let s8: Vec<u8> = (0..cw * ch).map(|i| (js_i32(f64::from(vals[i * 4 + 1])) & 0xff) as u8).collect();
                let info = self.format_of(GL_DEPTH32F_STENCIL8).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no depth-stencil format")))?;
                return convert_readback(&bytes, cw * 4, cw as u32, ch as u32, 1, &info, c.format, c.type_, &dst_store, out, Some(&s8), false).map_err(conv_err);
            }
            let info = self.format_of(GL_DEPTH_COMPONENT32F).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no depth format")))?;
            return convert_readback(&bytes, cw * 4, cw as u32, ch as u32, 1, &info, c.format, c.type_, &dst_store, out, None, false).map_err(conv_err);
        }
        let info = self.format_of(GL_RGBA32F).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no float format")))?;
        convert_readback(&f32_bytes(&vals), cw * 16, cw as u32, ch as u32, 1, &info, c.format, c.type_, &dst_store, out, None, false).map_err(conv_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::test_context_with;
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    fn conv(format: GLenum, type_: GLenum, w: u32, h: u32) -> Conv {
        Conv {
            format,
            type_,
            depth: format == GL_DEPTH_COMPONENT || format == GL_DEPTH_STENCIL,
            stencil: format == GL_STENCIL_INDEX,
            ds: format == GL_DEPTH_STENCIL,
            clamp_color: false,
            region: Region { x0: 0, y0: 0, w, h, skip_x: 0, skip_y: 0 },
            width: w,
            height: h,
            store: PixelStore::default(),
        }
    }

    #[test]
    fn wanted_rules() {
        let mut c = compat();
        assert!(!c.compat_read_wanted(GL_RGBA, GL_UNSIGNED_BYTE));
        assert!(c.compat_read_wanted(GL_LUMINANCE, GL_UNSIGNED_BYTE));
        assert!(c.compat_read_wanted(GL_ALPHA, GL_FLOAT));
        assert!(c.compat_read_wanted(GL_STENCIL_INDEX, GL_BITMAP));
        assert!(!c.compat_read_wanted(GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8));
        c.pixel_transfer(GL_RED_SCALE, 2.0).unwrap();
        assert!(c.compat_read_wanted(GL_RGBA, GL_UNSIGNED_BYTE));
        assert!(!c.compat_read_wanted(GL_RGBA_INTEGER, GL_UNSIGNED_INT));
        assert!(!c.compat_read_wanted(GL_DEPTH_COMPONENT, GL_FLOAT));
        c.pixel_transfer(GL_DEPTH_BIAS, 0.5).unwrap();
        assert!(c.compat_read_wanted(GL_DEPTH_COMPONENT, GL_FLOAT));
        assert!(c.compat_read_wanted(GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8));
        let (core, _) = crate::context::test_context();
        assert!(!core.compat_read_wanted(GL_LUMINANCE, GL_UNSIGNED_BYTE));
    }

    #[test]
    fn luminance_is_the_sum_of_rgb() {
        let mut c = compat();
        let groups = f32_bytes(&[0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 1.0]);
        let mut out = [0u8; 2];
        c.compat_finish_read(&conv(GL_LUMINANCE, GL_UNSIGNED_BYTE, 2, 1), &groups, None, &mut out).unwrap();
        // 0.75 and 1.5 (clamped by the fixed-point packing).
        assert_eq!(out, [191, 255]);
        let mut out = [0u8; 4];
        c.compat_finish_read(&conv(GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, 2, 1), &groups, None, &mut out).unwrap();
        assert_eq!(out, [191, 128, 255, 255]);
    }

    #[test]
    fn alpha_and_scale_bias() {
        let mut c = compat();
        c.pixel_transfer(GL_ALPHA_SCALE, 0.5).unwrap();
        c.pixel_transfer(GL_RED_BIAS, 0.5).unwrap();
        let groups = f32_bytes(&[0.0, 0.0, 0.0, 1.0]);
        let mut out = [0u8; 1];
        c.compat_finish_read(&conv(GL_ALPHA, GL_UNSIGNED_BYTE, 1, 1), &groups, None, &mut out).unwrap();
        assert_eq!(out, [128]);
        let mut out = [0u8; 4];
        c.compat_finish_read(&conv(GL_RGBA, GL_UNSIGNED_BYTE, 1, 1), &groups, None, &mut out).unwrap();
        assert_eq!(out, [128, 0, 0, 128]);
    }

    #[test]
    fn clipped_region_lands_at_its_client_place() {
        let mut c = compat();
        // A 3x2 client rectangle whose region covers the right column, upper row only (skip_x 2, skip_y 1).
        let mut cv = conv(GL_ALPHA, GL_UNSIGNED_BYTE, 3, 2);
        cv.region = Region { x0: 0, y0: 0, w: 1, h: 1, skip_x: 2, skip_y: 1 };
        let mut groups = vec![0f32; 3 * 2 * 4];
        let si = (3 + 2) * 4;
        groups[si + 3] = 1.0;
        let mut out = [7u8; 8];
        c.pixel_transfer(GL_MAP_COLOR, 0.0).unwrap();
        cv.store.alignment = 1;
        c.compat_finish_read(&cv, &f32_bytes(&groups), None, &mut out).unwrap();
        // Row 1 (client), column 2: byte 3 + 2 = 5; everything else keeps its contents.
        assert_eq!(out, [7, 7, 7, 7, 7, 255, 7, 7]);
    }

    #[test]
    fn stencil_with_transfer_and_bitmap() {
        let mut c = compat();
        c.pixel_transfer(GL_INDEX_OFFSET, 1.0).unwrap();
        let groups = f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let mut out = [0u8; 8];
        let mut cv = conv(GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, 8, 1);
        cv.store.alignment = 1;
        c.compat_finish_read(&cv, &groups, None, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
        // Bits (the lowest bit of the index), most significant first.
        let mut bits = [0u8; 1];
        let mut cv = conv(GL_STENCIL_INDEX, GL_BITMAP, 8, 1);
        cv.store.alignment = 1;
        c.compat_finish_read(&cv, &groups, None, &mut bits).unwrap();
        assert_eq!(bits, [0b1010_1010]);
        // The S_TO_S map.
        c.pixel_transfer(GL_INDEX_OFFSET, 0.0).unwrap();
        c.pixel_transfer(GL_MAP_STENCIL, 1.0).unwrap();
        let m: Vec<u8> = [9.0f32, 8.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_S_TO_S, 2, crate::compat::pixel_transfer::MapKind::F, crate::compat::pixel_transfer::PixelMapSrc::Bytes(&m)).unwrap();
        let mut out = [0u8; 8];
        let mut cv = conv(GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, 8, 1);
        cv.store.alignment = 1;
        c.compat_finish_read(&cv, &groups, None, &mut out).unwrap();
        assert_eq!(out, [9, 8, 9, 8, 9, 8, 9, 8]);
    }

    #[test]
    fn depth_and_depth_stencil() {
        let mut c = compat();
        c.pixel_transfer(GL_DEPTH_SCALE, 0.5).unwrap();
        let depth = f32_bytes(&[1.0, 0.5]);
        let mut out = [0u8; 8];
        c.compat_finish_read(&conv(GL_DEPTH_COMPONENT, GL_FLOAT, 2, 1), &depth, None, &mut out).unwrap();
        assert_eq!(f32s(&out), [0.5, 0.25]);
        // DEPTH_STENCIL packs both (24 bit depth, 8 bit stencil).
        let st = f32_bytes(&[3.0, 4.0]);
        let mut out = [0u8; 8];
        c.compat_finish_read(&conv(GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, 2, 1), &depth, Some(&st), &mut out).unwrap();
        let w0 = u32::from_le_bytes([out[0], out[1], out[2], out[3]]);
        let w1 = u32::from_le_bytes([out[4], out[5], out[6], out[7]]);
        assert_eq!(w0 & 0xff, 3);
        assert_eq!(w1 & 0xff, 4);
        assert!((0x7fffff..=0x800000).contains(&(w0 >> 8)));
    }

    #[test]
    fn read_without_framebuffer_errors() {
        let mut c = compat();
        let mut out = [0u8; 4];
        // A color index read has no buffer.
        let r = c.read_pixels(0, 0, 1, 1, GL_COLOR_INDEX, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out));
        assert_eq!(r.unwrap_err().code, GL_INVALID_OPERATION);
        let r = c.read_pixels(0, 0, -1, 1, GL_LUMINANCE, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out));
        assert_eq!(r.unwrap_err().code, GL_INVALID_VALUE);
        let r = c.read_pixels(0, 0, 4, 4, GL_LUMINANCE, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out));
        assert_eq!(r.unwrap_err().code, GL_INVALID_OPERATION);
    }
}
