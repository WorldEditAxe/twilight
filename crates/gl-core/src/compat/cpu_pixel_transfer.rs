//! Pixel transfer on the CPU: texture image uploads and copies, and every pixel path while the imaging subset is
//! active. Port of `src/gl/compat/cpu-pixel-transfer.ts` and of the upload overrides of `src/gl/context-legacy.ts`
//! (`uploadTransferWanted`, `transferredImageSize`, `uploadTransfer`).

use super::imaging_hooks::Groups;
use super::pixel_transfer::{clamp01, js_round, TransferKind};
use crate::enums::*;
use crate::formats::{decode_client_image, is_integer_client_format, ComponentKind, FormatInfo};
use crate::state::PixelStore;
use crate::textures::{is_cube_face, Region, TexRef};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The result of [`Context::upload_transfer`].
pub(crate) enum Transferred {
    /// The groups as tightly packed RGBA (or depth) floats, possibly of another size.
    Done { data: Vec<u8>, format: GLenum, width: u32, height: u32, depth: u32 },
    /// A histogram / minmax sink consumed the image.
    Discard,
}

/// JS `ToInt32`.
pub(crate) fn js_i32(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    (v.trunc().rem_euclid(4_294_967_296.0) as u64 as u32) as i32
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// The unpack store of tightly packed float data this module produces.
pub(crate) fn tight_store(base: &PixelStore) -> PixelStore {
    PixelStore {
        alignment: 4,
        row_length: 0,
        skip_pixels: 0,
        skip_rows: 0,
        skip_images: 0,
        image_height: 0,
        swap_bytes: false,
        lsb_first: false,
        ..*base
    }
}

impl Context {
    /// Scale / bias and the RGBA to RGBA maps of RGBA groups, in place (GL 4.6 compatibility 8.4.4.x).
    pub(crate) fn cpu_color_transfer(&self, px: &mut [f32]) {
        let p = &self.compat.pixel;
        let t = &p.transfer;
        for g in px.chunks_exact_mut(4) {
            for k in 0..4 {
                let mut v = f64::from(g[k]) * t.scale[k] + t.bias[k];
                if t.map_color {
                    let m = &p.maps[6 + k];
                    let i = js_round(clamp01(v) * (m.len() - 1) as f64) as usize;
                    v = f64::from(m.get(i).copied().unwrap_or(0.0));
                }
                g[k] = v as f32;
            }
        }
    }

    /// Color indices (in R) to RGBA: index shift and offset, then the I_TO_R/G/B/A maps (in place). The shifted index
    /// is rounded to the nearest integer before it is masked into each table (GL 4.6 8.4.5.3).
    pub(crate) fn cpu_index_to_rgba(&self, px: &mut [f32]) {
        let p = &self.compat.pixel;
        let t = &p.transfer;
        let scale = 2f64.powi(t.index_shift);
        for g in px.chunks_exact_mut(4) {
            let idx = js_i32((f64::from(g[0]) * scale + f64::from(t.index_offset)).round());
            let mut out = [0f32; 4];
            for (k, o) in out.iter_mut().enumerate() {
                let m = &p.maps[2 + k];
                *o = m.get((idx & (m.len() as i32 - 1)) as usize).copied().unwrap_or(0.0);
            }
            g.copy_from_slice(&out);
        }
    }

    /// The color pixel transfer operations of one image; `None` when a sink discards it.
    pub(crate) fn cpu_pixel_pipeline(&mut self, mut px: Vec<f32>, w: u32, h: u32, dims: u32, index: bool) -> Option<Groups> {
        if index {
            self.cpu_index_to_rgba(&mut px);
        } else {
            self.cpu_color_transfer(&mut px);
        }
        if dims == 3 {
            // Three-dimensional images: no convolution; the per-pixel stages run on the whole image.
            let r = self.apply_imaging(px, w.saturating_mul(h), 1, 3)?;
            return Some(Groups { data: r.data, width: w, height: h });
        }
        self.apply_imaging(px, w, h, dims)
    }

    /// The depth pixel transfer of `px` (RGBA-strided groups, depth in R) of a `w` x `h` image of `dims` dimensions:
    /// DEPTH_SCALE and DEPTH_BIAS (clamped to [0, 1]), then the image transforms (2D images).
    pub(crate) fn depth_pixel_pipeline(&self, px: &mut [f32], w: u32, h: u32, dims: u32) {
        if self.pixel_transfer_active(TransferKind::Depth) {
            let t = &self.compat.pixel.transfer;
            for g in px.chunks_exact_mut(4) {
                g[0] = clamp01(f64::from(g[0]) * t.depth_scale + t.depth_bias) as f32;
            }
        }
        if dims == 2 && self.depth_transform_active() {
            let d: Vec<f32> = px.chunks_exact(4).map(|g| g[0]).collect();
            for (g, v) in px.chunks_exact_mut(4).zip(self.depth_transform_values(&d, w, h)) {
                g[0] = v;
            }
        }
    }

    /// Whether a texture upload of this client format goes through the pixel transfer operations on the CPU.
    pub(crate) fn upload_transfer_wanted(&self, format: GLenum, _type: GLenum, dims: u32, info: &FormatInfo) -> bool {
        if !self.is_compat() || self.compat.upload_bypass > 0 || info.compressed.is_some() {
            return false;
        }
        if info.depth || info.stencil {
            return format == GL_DEPTH_COMPONENT && info.depth && (self.pixel_transfer_active(TransferKind::Depth) || (dims == 2 && self.depth_transform_active()));
        }
        if matches!(info.kind, ComponentKind::Sint | ComponentKind::Uint) || is_integer_client_format(format) {
            return false;
        }
        format == GL_COLOR_INDEX || self.pixel_transfer_active(TransferKind::Color) || self.imaging_active(dims)
    }

    /// Size of a texture image after the pixel transfer operations (a REDUCE convolution shrinks it).
    pub(crate) fn transferred_image_size(&self, format: GLenum, type_: GLenum, dims: u32, width: u32, height: u32, info: &FormatInfo) -> (u32, u32) {
        if !self.upload_transfer_wanted(format, type_, dims, info) || info.depth {
            return (width, height);
        }
        self.convolved_size(dims, width, height)
    }

    /// The client image after the pixel transfer operations (scale / bias, maps, color index lookup, the imaging
    /// subset), as tightly packed RGBA (or depth) floats, possibly of a different size.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_transfer(
        &mut self,
        cmd: &str,
        src: &[u8],
        (width, height, depth): (u32, u32, u32),
        format: GLenum,
        type_: GLenum,
        store: &PixelStore,
        dims: u32,
        info: &FormatInfo,
    ) -> GlResult<Transferred> {
        let vals = decode_client_image(src, width, height, depth, format, type_, store).map_err(|e| GlError::invalid_operation(format!("{cmd}: {e}")))?;
        if info.depth {
            let n = width as usize * height as usize * depth as usize;
            let mut px = vec![0f32; n * 4];
            for i in 0..n {
                px[4 * i] = vals[i * 4] as f32;
            }
            self.depth_pixel_pipeline(&mut px, width, height, dims);
            let d: Vec<f32> = px.chunks_exact(4).map(|g| g[0]).collect();
            return Ok(Transferred::Done { data: f32_bytes(&d), format: GL_DEPTH_COMPONENT, width, height, depth });
        }
        // 3D images: the slices are one image for the per-group stages (there is no 3D convolution).
        let px: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let rows = if dims == 3 { height.saturating_mul(depth) } else { height };
        let Some(r) = self.cpu_pixel_pipeline(px, width, rows, dims, format == GL_COLOR_INDEX) else {
            return Ok(Transferred::Discard);
        };
        Ok(Transferred::Done { data: f32_bytes(&r.data), format: GL_RGBA, width: r.width, height: if dims == 3 { height } else { r.height }, depth })
    }

    /// Whether framebuffer to texture copies of `dims`-dimensional images go through
    /// [`Context::copy_with_transfer`].
    pub(crate) fn copy_transfer_active(&self, dims: u32) -> bool {
        self.is_compat() && (self.pixel_transfer_active(TransferKind::Color) || self.imaging_active(dims))
    }

    /// `glCopyTex[Sub]Image*` with pixel transfer (compatibility profile): the framebuffer region is read back,
    /// transferred on the CPU and uploaded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_with_transfer(
        &mut self,
        r: TexRef,
        target: GLenum,
        level: i32,
        (xoff, yoff, layer): (i32, i32, i32),
        (x, y, w, h): (i32, i32, i32, i32),
        dims: u32,
        depth: bool,
        cmd: &str,
    ) -> GlResult<()> {
        // The transferred groups and their upload format: RGBA floats, or the depth floats of a depth copy.
        let (data, g_width, g_height) = if depth {
            let Some(d) = self.read_depth_values(x, y, w, h, cmd)? else { return Ok(()) };
            let mut px = vec![0f32; d.len() * 4];
            for (i, v) in d.iter().enumerate() {
                px[4 * i] = *v;
            }
            self.depth_pixel_pipeline(&mut px, w as u32, h as u32, dims);
            let bytes: Vec<f32> = px.chunks_exact(4).map(|g| g[0]).collect();
            (f32_bytes(&bytes), w as u32, h as u32)
        } else {
            let Some(px) = self.read_color_groups(x, y, w, h, cmd)? else { return Ok(()) };
            let Some(g) = self.cpu_pixel_pipeline(px, w as u32, h as u32, dims, false) else { return Ok(()) };
            (f32_bytes(&g.data), g.width, g.height)
        };
        if g_width == 0 || g_height == 0 {
            return Ok(());
        }
        let (fmt, ty) = if depth { (GL_DEPTH_COMPONENT, GL_FLOAT) } else { (GL_RGBA, GL_FLOAT) };
        self.compat.upload_bypass += 1;
        let saved = self.state.unpack;
        self.state.unpack = tight_store(&saved);
        let res = self.with_texture(r, cmd, |ctx, t| {
            let one_d_array = t.target == GL_TEXTURE_1D_ARRAY;
            let udims = match t.target {
                GL_TEXTURE_1D => 1,
                GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => 3,
                _ => 2,
            };
            let z = if is_cube_face(target) { 0 } else { layer.max(0) as u32 };
            let region = if one_d_array {
                Region { target, level: level as u32, x: xoff as u32, y: z, z: 0, w: g_width, h: 1, d: 1, dims: 2 }
            } else {
                Region { target, level: level as u32, x: xoff as u32, y: yoff as u32, z, w: g_width, h: if udims == 1 { 1 } else { g_height }, d: 1, dims: udims }
            };
            ctx.upload_texels(t, &region, fmt, ty, &data, cmd)
        });
        self.state.unpack = saved;
        self.compat.upload_bypass -= 1;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compat::pixel_transfer::{MapKind, PixelMapSrc};
    use crate::context::test_context_with;
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    fn f32b(v: &[f32]) -> Vec<u8> {
        f32_bytes(v)
    }

    #[test]
    fn scale_and_bias() {
        let mut c = compat();
        c.pixel_transfer(GL_RED_SCALE, 0.5).unwrap();
        c.pixel_transfer(GL_BLUE_BIAS, 0.25).unwrap();
        let mut px = [1.0f32, 1.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5];
        c.cpu_color_transfer(&mut px);
        assert_eq!(px, [0.5, 1.0, 0.25, 1.0, 0.25, 0.5, 0.75, 0.5]);
    }

    #[test]
    fn color_maps() {
        let mut c = compat();
        c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_R_TO_R, 2, MapKind::F, PixelMapSrc::Bytes(&f32b(&[1.0, 0.0]))).unwrap();
        c.pixel_transfer(GL_MAP_COLOR, 1.0).unwrap();
        // Other channels keep their size-1 map (all zero).
        let mut px = [0.0f32, 0.3, 0.6, 1.0, 1.0, 0.0, 0.0, 0.0];
        c.cpu_color_transfer(&mut px);
        assert_eq!(px, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn index_to_rgba() {
        let mut c = compat();
        let m = |v: &[f32]| f32b(v);
        for (map, vals) in [
            (GL_PIXEL_MAP_I_TO_R, [1.0, 0.0, 0.0, 0.5]),
            (GL_PIXEL_MAP_I_TO_G, [0.0, 1.0, 0.0, 0.5]),
            (GL_PIXEL_MAP_I_TO_B, [0.0, 0.0, 1.0, 0.5]),
            (GL_PIXEL_MAP_I_TO_A, [1.0, 1.0, 1.0, 0.0]),
        ] {
            c.pixel_map("glPixelMapfv", map, 4, MapKind::F, PixelMapSrc::Bytes(&m(&vals))).unwrap();
        }
        let mut px = [0.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0];
        c.cpu_index_to_rgba(&mut px);
        assert_eq!(px[..4], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(px[4..8], [0.0, 0.0, 1.0, 1.0]);
        // Indices wrap to the table size: 7 & 3 = 3.
        assert_eq!(px[8..], [0.5, 0.5, 0.5, 0.0]);
        // Offset and shift apply first.
        c.pixel_transfer(GL_INDEX_OFFSET, 1.0).unwrap();
        c.pixel_transfer(GL_INDEX_SHIFT, 1.0).unwrap();
        let mut px = [1.0f32, 0.0, 0.0, 0.0];
        c.cpu_index_to_rgba(&mut px);
        // 1 * 2 + 1 = 3.
        assert_eq!(px, [0.5, 0.5, 0.5, 0.0]);
        // The shifted index is rounded to the nearest integer (GL 4.6 8.4.5.3): 3 / 2 = 1.5 -> 2.
        c.pixel_transfer(GL_INDEX_OFFSET, 0.0).unwrap();
        c.pixel_transfer(GL_INDEX_SHIFT, -1.0).unwrap();
        let mut px = [3.0f32, 0.0, 0.0, 0.0];
        c.cpu_index_to_rgba(&mut px);
        assert_eq!(px, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn upload_transfer_wanted_rules() {
        let mut c = compat();
        let info = c.format_of(GL_RGBA8).unwrap();
        assert!(!c.upload_transfer_wanted(GL_RGBA, GL_UNSIGNED_BYTE, 2, &info));
        assert!(c.upload_transfer_wanted(GL_COLOR_INDEX, GL_UNSIGNED_BYTE, 2, &info));
        c.pixel_transfer(GL_RED_SCALE, 2.0).unwrap();
        assert!(c.upload_transfer_wanted(GL_RGBA, GL_UNSIGNED_BYTE, 2, &info));
        assert!(!c.upload_transfer_wanted(GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, 2, &info));
        c.compat.upload_bypass = 1;
        assert!(!c.upload_transfer_wanted(GL_RGBA, GL_UNSIGNED_BYTE, 2, &info));
        c.compat.upload_bypass = 0;
        let depth = c.format_of(GL_DEPTH_COMPONENT24).unwrap();
        assert!(!c.upload_transfer_wanted(GL_DEPTH_COMPONENT, GL_FLOAT, 2, &depth));
        c.pixel_transfer(GL_DEPTH_SCALE, 0.5).unwrap();
        assert!(c.upload_transfer_wanted(GL_DEPTH_COMPONENT, GL_FLOAT, 2, &depth));
        assert_eq!(c.transferred_image_size(GL_RGBA, GL_FLOAT, 2, 4, 3, &info), (4, 3));
    }

    #[test]
    fn upload_transfer_values() {
        let mut c = compat();
        c.pixel_transfer(GL_RED_SCALE, 0.5).unwrap();
        c.pixel_transfer(GL_ALPHA_BIAS, -0.5).unwrap();
        let info = c.format_of(GL_RGBA8).unwrap();
        let src = [255u8, 255, 0, 255];
        let store = PixelStore::default();
        let t = c.upload_transfer("t", &src, (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, &store, 2, &info).unwrap();
        let Transferred::Done { data, format, width, height, depth } = t else { panic!("discarded") };
        assert_eq!((format, width, height, depth), (GL_RGBA, 1, 1, 1));
        let f: Vec<f32> = data.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        assert_eq!(f, [0.5, 1.0, 0.0, 0.5]);
        // Too little client data is an error.
        assert!(c.upload_transfer("t", &src[..2], (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, &store, 2, &info).is_err());
    }

    #[test]
    fn depth_upload_goes_through_the_transforms() {
        let mut c = compat();
        let depth = c.format_of(GL_DEPTH_COMPONENT24).unwrap();
        let store = PixelStore::default();
        let src: Vec<u8> = [0.1f32, 0.2, 0.3, 0.4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let depths = |t: Transferred| -> Vec<f32> {
            let Transferred::Done { data, format, .. } = t else { panic!("discarded") };
            assert_eq!(format, GL_DEPTH_COMPONENT);
            data.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        };
        // DEPTH_SCALE, then (with the image transform on) the single-channel resampling.
        c.pixel_transfer(GL_DEPTH_SCALE, 0.5).unwrap();
        let d = depths(c.upload_transfer("t", &src, (4, 1, 1), GL_DEPTH_COMPONENT, GL_FLOAT, &store, 2, &depth).unwrap());
        assert!((d[0] - 0.05).abs() < 1e-6 && (d[3] - 0.2).abs() < 1e-6, "{d:?}");
        c.pixel_transfer(GL_DEPTH_SCALE, 1.0).unwrap();
        c.image_transform_parameter(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_TRANSLATE_X_HP, 1.0).unwrap();
        c.pixel_legacy_set_cap(GL_IMAGE_TRANSFORM_2D_HP, true).unwrap().unwrap();
        assert!(c.upload_transfer_wanted(GL_DEPTH_COMPONENT, GL_FLOAT, 2, &depth));
        let d = depths(c.upload_transfer("t", &src, (4, 1, 1), GL_DEPTH_COMPONENT, GL_FLOAT, &store, 2, &depth).unwrap());
        assert_eq!(d.len(), 4);
        assert_eq!(d[0], 0.0, "outside the image");
        assert!((d[1] - 0.1).abs() < 1e-6 && (d[2] - 0.2).abs() < 1e-6 && (d[3] - 0.3).abs() < 1e-6, "{d:?}");
        // Depth pixel draws use the same stage.
        let mut px = vec![0.1f32, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 1.0, 0.3, 0.0, 0.0, 1.0, 0.4, 0.0, 0.0, 1.0];
        c.depth_pixel_pipeline(&mut px, 4, 1, 2);
        let r: Vec<f32> = px.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r, vec![0.0, 0.1, 0.2, 0.3].iter().map(|v| *v as f32).collect::<Vec<_>>());
    }

    #[test]
    fn js_i32_wraps() {
        assert_eq!(js_i32(-1.0), -1);
        assert_eq!(js_i32(4_294_967_296.0 + 5.0), 5);
        assert_eq!(js_i32(f64::NAN), 0);
        assert_eq!(js_i32(2_147_483_648.0), i32::MIN);
    }
}
