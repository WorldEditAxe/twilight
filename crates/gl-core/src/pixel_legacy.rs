//! Image and pixel transforms of the compatibility profile: GL_HP_image_transform (`glImageTransformParameter*HP`)
//! and GL_EXT_pixel_transform (`glPixelTransformParameter*EXT`). The transform resamples the RGBA groups of the
//! pixel paths: the imaging stages of `compat/imaging_hooks.rs` call [`Context::image_transform_stage`] after the
//! post-convolution color table (HP) and the window mapping of the EXT pixel transform (`pixel_transform_window`) is applied by the pixel rectangle draws.
//!
//! A transform maps group positions by an affine map (scale about the rotate origin, rotation, translation). The
//! resampling runs on the destination grid: each destination pixel center is mapped back through the inverse map and
//! the source is sampled there with the filter of the transform (minification or magnification by the size of the
//! inverse map). Destination pixels that map outside the source are zero.

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The sampling filters of both extensions (the tokens differ per extension, the sampling does not).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Filter {
    Nearest,
    Linear,
    Cubic,
    Average,
}

/// The filter a token selects (HP and EXT tokens), `None` for other tokens.
pub(crate) fn filter_of(token: GLenum) -> Option<Filter> {
    Some(match token {
        GL_NEAREST => Filter::Nearest,
        GL_LINEAR => Filter::Linear,
        GL_CUBIC_HP | GL_CUBIC_EXT => Filter::Cubic,
        GL_AVERAGE_HP | GL_AVERAGE_EXT => Filter::Average,
        _ => return None,
    })
}

/// The HP image transform (TS-free state): `glImageTransformParameter*HP`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ImageTransform {
    pub enabled: bool,
    pub scale: [f64; 2],
    pub translate: [f64; 2],
    /// Degrees, counterclockwise.
    pub rotate_angle: f64,
    pub rotate_origin: [f64; 2],
    /// `GL_IMAGE_MAG_FILTER_HP` (`GL_NEAREST`, `GL_LINEAR`, `GL_CUBIC_HP`).
    pub mag: GLenum,
    /// `GL_IMAGE_MIN_FILTER_HP` (`GL_NEAREST`, `GL_LINEAR`, `GL_CUBIC_HP`, `GL_AVERAGE_HP`).
    pub min: GLenum,
    pub cubic_weight: f64,
}

impl Default for ImageTransform {
    fn default() -> Self {
        ImageTransform {
            enabled: false,
            scale: [1.0; 2],
            translate: [0.0; 2],
            rotate_angle: 0.0,
            rotate_origin: [0.0; 2],
            mag: GL_NEAREST,
            min: GL_NEAREST,
            cubic_weight: -1.0,
        }
    }
}

/// The EXT pixel transform (`glPixelTransformParameter*EXT`). Its matrix is the identity: the matrix stack of
/// `GL_PIXEL_TRANSFORM_2D_MATRIX_EXT` is not reachable through `glMatrixMode` yet.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PixelTransform {
    pub mag: GLenum,
    pub min: GLenum,
    pub cubic_weight: f64,
}

impl Default for PixelTransform {
    fn default() -> Self {
        PixelTransform { mag: GL_NEAREST, min: GL_NEAREST, cubic_weight: -1.0 }
    }
}

/// A pixel rectangle mapped window-wise by the EXT pixel transform: `data` (RGBA groups, `width` x `height`) drawn at
/// `origin` (relative to the raster position); `runs` are the covered pixels as (row, first column, end column).
pub(crate) struct WindowImage {
    pub data: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub origin: [i64; 2],
    pub runs: Vec<(u32, u32, u32)>,
}

/// The depth of the `GL_PIXEL_TRANSFORM_2D_MATRIX_EXT` stack (`GL_MAX_PIXEL_TRANSFORM_2D_STACK_DEPTH_EXT`).
pub(crate) const MAX_PIXEL_TRANSFORM_STACK_DEPTH: usize = 32;

/// The state of the transforms of this module.
#[derive(Clone, Debug)]
pub(crate) struct PixelLegacyState {
    pub image: ImageTransform,
    pub pixel: PixelTransform,
    /// The `GL_PIXEL_TRANSFORM_2D_MATRIX_EXT` stack (`glMatrixMode` selects it, `matrices.rs`).
    pub matrix: crate::ff::MatrixStack,
}

impl Default for PixelLegacyState {
    fn default() -> Self {
        PixelLegacyState { image: ImageTransform::default(), pixel: PixelTransform::default(), matrix: crate::ff::MatrixStack::new(MAX_PIXEL_TRANSFORM_STACK_DEPTH) }
    }
}

/// Inverse affine map `[a, b, c, d, e, f]`: a source position is `(a x + b y + e, c x + d y + f)` for the destination
/// position (x, y).
type Inverse = [f64; 6];

/// Inverse of the map `p -> A p + t` (A = [`lin`] row-major 2x2), `None` when A is singular.
fn invert_affine(lin: [f64; 4], t: [f64; 2]) -> Option<Inverse> {
    let [m00, m01, m10, m11] = lin;
    let det = m00 * m11 - m01 * m10;
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let (a, b, c, d) = (m11 / det, -m01 / det, -m10 / det, m00 / det);
    // q = A p + t  =>  p = inv (q - t)
    Some([a, b, c, d, -(a * t[0] + b * t[1]), -(c * t[0] + d * t[1])])
}

impl ImageTransform {
    /// The inverse of the transform: scale about the origin, rotate, translate (HP section 3.5 order).
    fn inverse(&self) -> Option<Inverse> {
        let th = self.rotate_angle.to_radians();
        let (s, c) = th.sin_cos();
        let [sx, sy] = self.scale;
        // Forward linear part: R * S (rotation after scale).
        let lin = [c * sx, -s * sy, s * sx, c * sy];
        let o = self.rotate_origin;
        // p' = R S (p - o) + o + t
        let t = [o[0] + self.translate[0] - (lin[0] * o[0] + lin[1] * o[1]), o[1] + self.translate[1] - (lin[2] * o[0] + lin[3] * o[1])];
        invert_affine(lin, t)
    }

    fn is_identity(&self) -> bool {
        self.scale == [1.0, 1.0] && self.translate == [0.0, 0.0] && self.rotate_angle == 0.0
    }
}

/// The Catmull-Rom style cubic convolution weight of distance `x` with parameter `a` (the cubic weight).
fn cubic_weight(x: f64, a: f64) -> f64 {
    let x = x.abs();
    if x <= 1.0 {
        (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
    } else if x < 2.0 {
        a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}

/// Resamples RGBA groups of `w` x `h` through the inverse map `inv`; `minify` picks the minification filter.
fn resample(data: &[f32], w: usize, h: usize, inv: Inverse, mag: Filter, min: Filter, weight: f64) -> Vec<f32> {
    resample_sized(data, w, h, inv, w, h, mag, min, weight)
}

/// [`resample`] onto a destination grid of `ow` x `oh` pixels: destination pixel (x, y) has its centre at
/// (x + 0.5, y + 0.5) of the inverse map's space.
#[allow(clippy::too_many_arguments)]
fn resample_sized(data: &[f32], w: usize, h: usize, inv: Inverse, ow: usize, oh: usize, mag: Filter, min: Filter, weight: f64) -> Vec<f32> {
    let [a, b, c, d, e, f] = inv;
    let minify = (a * d - b * c).abs() > 1.0;
    let filter = if minify { min } else { mag };
    let (wf, hf) = (w as f64, h as f64);
    let texel = |x: i64, y: i64, out: &mut [f64; 4]| {
        let x = x.clamp(0, w as i64 - 1) as usize;
        let y = y.clamp(0, h as i64 - 1) as usize;
        let i = (y * w + x) * 4;
        for k in 0..4 {
            out[k] = f64::from(data[i + k]);
        }
    };
    let mut out = vec![0f32; ow * oh * 4];
    for y in 0..oh {
        for x in 0..ow {
            let (qx, qy) = (x as f64 + 0.5, y as f64 + 0.5);
            let sx = a * qx + b * qy + e;
            let sy = c * qx + d * qy + f;
            let mut acc = [0f64; 4];
            let inside = sx >= 0.0 && sy >= 0.0 && sx <= wf && sy <= hf;
            if inside {
                match filter {
                    Filter::Nearest => texel(sx.floor() as i64, sy.floor() as i64, &mut acc),
                    Filter::Linear => {
                        let (ux, uy) = (sx - 0.5, sy - 0.5);
                        let (x0, y0) = (ux.floor(), uy.floor());
                        let (fx, fy) = (ux - x0, uy - y0);
                        let mut t = [0f64; 4];
                        for (dy, wy) in [(0i64, 1.0 - fy), (1, fy)] {
                            for (dx, wx) in [(0i64, 1.0 - fx), (1, fx)] {
                                texel(x0 as i64 + dx, y0 as i64 + dy, &mut t);
                                for k in 0..4 {
                                    acc[k] += t[k] * wx * wy;
                                }
                            }
                        }
                    }
                    Filter::Cubic => {
                        let (ux, uy) = (sx - 0.5, sy - 0.5);
                        let (x0, y0) = (ux.floor(), uy.floor());
                        let mut t = [0f64; 4];
                        for dy in -1i64..=2 {
                            let wy = cubic_weight(uy - (y0 + dy as f64), weight);
                            for dx in -1i64..=2 {
                                let wx = cubic_weight(ux - (x0 + dx as f64), weight);
                                texel(x0 as i64 + dx, y0 as i64 + dy, &mut t);
                                for k in 0..4 {
                                    acc[k] += t[k] * wx * wy;
                                }
                            }
                        }
                    }
                    Filter::Average => {
                        // The footprint of the destination pixel in the source: the bounding box of its corners.
                        let corner = |px: f64, py: f64| (a * px + b * py + e, c * px + d * py + f);
                        let cs = [corner(x as f64, y as f64), corner(x as f64 + 1.0, y as f64), corner(x as f64, y as f64 + 1.0), corner(x as f64 + 1.0, y as f64 + 1.0)];
                        let x0 = cs.iter().map(|p| p.0).fold(f64::INFINITY, f64::min).floor().max(0.0) as i64;
                        let x1 = cs.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max).ceil().min(wf) as i64;
                        let y0 = cs.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as i64;
                        let y1 = cs.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil().min(hf) as i64;
                        let mut n = 0.0;
                        let mut t = [0f64; 4];
                        for j in y0..y1.max(y0 + 1) {
                            for i in x0..x1.max(x0 + 1) {
                                texel(i, j, &mut t);
                                for k in 0..4 {
                                    acc[k] += t[k];
                                }
                                n += 1.0;
                            }
                        }
                        for v in acc.iter_mut() {
                            *v /= n;
                        }
                    }
                }
                let i = (y * ow + x) * 4;
                for k in 0..4 {
                    out[i + k] = acc[k] as f32;
                }
            }
        }
    }
    out
}

impl Context {
    /// Whether the HP image transform changes 2D images now.
    pub(crate) fn image_transform_active(&self) -> bool {
        let st = &self.compat.pixel_legacy.image;
        self.is_compat() && st.enabled && !st.is_identity()
    }

    /// Whether the EXT pixel transform is a window mapping of the pixel rectangles: a matrix with a rotation or shear part.
    /// (EXT_pixel_transform: "The pixel transformation operation is always enabled"; the text defines it for pixel
    /// rectangles, DrawPixels and CopyPixels, and not for texture images or readbacks.) A diagonal matrix is the zoom and
    /// offset of the draws instead ([`Context::pixel_zoom_factors`]).
    pub(crate) fn pixel_transform_active(&self) -> bool {
        self.is_compat() && {
            let m = self.compat.pixel_legacy.matrix.top();
            m[1] != 0.0 || m[4] != 0.0
        }
    }

    /// The zoom and the raster position offset of the pixel draws from the pixel matrix. A diagonal matrix (m1 = m4 = 0)
    /// is the zoom (m0, m5) and the offset of the group positions (m12, m13) added to the raster position; any other
    /// matrix maps the groups window-wise ([`Context::pixel_transform_window`]) and draws unzoomed.
    pub(crate) fn pixel_zoom_factors(&self) -> ([f64; 2], [f64; 2]) {
        if !self.is_compat() {
            return ([1.0; 2], [0.0; 2]);
        }
        let m = self.compat.pixel_legacy.matrix.top();
        if m[1] == 0.0 && m[4] == 0.0 {
            ([m[0], m[5]], [m[12], m[13]])
        } else {
            ([1.0; 2], [0.0; 2])
        }
    }

    /// The depth pixel transfer of a `w` x `h` image of single depth values (`d`) for texture images and readbacks: the
    /// image transform (HP, 2D only) with the depth as the single channel of the image. Returns the transformed depth
    /// values, clamped to [0, 1].
    pub(crate) fn depth_transform_values(&self, d: &[f32], w: u32, h: u32) -> Vec<f32> {
        let mut px = vec![0f32; d.len() * 4];
        for (i, &v) in d.iter().enumerate() {
            px[4 * i] = v;
            px[4 * i + 3] = 1.0;
        }
        if self.image_transform_active() {
            px = self.image_transform_stage(&px, w, h);
        }
        px.chunks_exact(4).map(|g| crate::compat::pixel_transfer::clamp01(f64::from(g[0])) as f32).collect()
    }

    /// Whether the depth values of texture images and readbacks go through [`Context::depth_transform_values`].
    pub(crate) fn depth_transform_active(&self) -> bool {
        self.image_transform_active()
    }

    /// The EXT pixel transform of a rotated or sheared pixel rectangle of `w` x `h` RGBA groups (`data`, stride 4).
    ///
    /// Each group's window location is the transformed image: the bounding box of the four transformed corners of the
    /// image (cells [0, w) x [0, h)), with its origin at the integer floor of the box's minimum (the raster position is
    /// added by the caller). Destination pixels take the value of the filter applied at the inverse-mapped centre; the
    /// destination pixels whose centre maps outside the source get no fragment (`runs`).
    pub(crate) fn pixel_transform_window(&self, data: &[f32], w: u32, h: u32) -> WindowImage {
        let st = &self.compat.pixel_legacy.pixel;
        let m = *self.compat.pixel_legacy.matrix.top();
        // Column-major m: the row-major linear part is [m0, m4, m1, m5], the translation (m12, m13).
        let lin = [m[0], m[4], m[1], m[5]];
        let t = [m[12], m[13]];
        let empty = WindowImage { data: Vec::new(), width: 0, height: 0, origin: [0, 0], runs: Vec::new() };
        let map = |x: f64, y: f64| (lin[0] * x + lin[1] * y + t[0], lin[2] * x + lin[3] * y + t[1]);
        let corners = [map(0.0, 0.0), map(w as f64, 0.0), map(0.0, h as f64), map(w as f64, h as f64)];
        let minx = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
        let maxx = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
        let miny = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
        let maxy = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
        if !(minx.is_finite() && maxx.is_finite() && miny.is_finite() && maxy.is_finite()) {
            return empty;
        }
        let (ox, oy) = (minx.floor(), miny.floor());
        let (ow, oh) = ((maxx.ceil() - ox) as u32, (maxy.ceil() - oy) as u32);
        if ow == 0 || oh == 0 {
            return empty;
        }
        // Destination pixel centre q (in the destination grid, origin o) maps back to F^-1(q + o) = inv(q - (t - o)).
        let Some(inv) = invert_affine(lin, [t[0] - ox, t[1] - oy]) else { return empty };
        let (Some(mag), Some(min)) = (filter_of(st.mag), filter_of(st.min)) else { return empty };
        let [a, b, c, d, e, f] = inv;
        let (ow_u, oh_u) = (ow as usize, oh as usize);
        // Minification (a destination pixel covers more than one source cell) with AVERAGE_EXT: every input pixel that
        // forward maps into a destination pixel is averaged into it (EXT_pixel_transform: "All pixels in the input that
        // forward map into the same location in the output pixel rectangle will be added together").
        let minify = (a * d - b * c).abs() > 1.0;
        let (out, covered) = if minify && min == Filter::Average {
            let mut sum = vec![0f64; ow_u * oh_u * 4];
            let mut count = vec![0u32; ow_u * oh_u];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
                    let fx = lin[0] * cx + lin[1] * cy + t[0] - ox;
                    let fy = lin[2] * cx + lin[3] * cy + t[1] - oy;
                    let (i, j) = (fx.floor(), fy.floor());
                    if i < 0.0 || j < 0.0 || i >= f64::from(ow) || j >= f64::from(oh) {
                        continue;
                    }
                    let di = j as usize * ow_u + i as usize;
                    count[di] += 1;
                    for k in 0..4 {
                        sum[di * 4 + k] += f64::from(data[(y * w as usize + x) * 4 + k]);
                    }
                }
            }
            let mut out = vec![0f32; ow_u * oh_u * 4];
            let mut covered = vec![false; ow_u * oh_u];
            for di in 0..ow_u * oh_u {
                if count[di] > 0 {
                    covered[di] = true;
                    for k in 0..4 {
                        out[di * 4 + k] = (sum[di * 4 + k] / f64::from(count[di])) as f32;
                    }
                }
            }
            (out, covered)
        } else {
            let mut out = resample_sized(data, w as usize, h as usize, inv, ow_u, oh_u, mag, min, st.cubic_weight);
            // The destination pixels whose centre maps inside the source are covered.
            let mut covered = vec![false; ow_u * oh_u];
            for y in 0..oh_u {
                for x in 0..ow_u {
                    let (qx, qy) = (x as f64 + 0.5, y as f64 + 0.5);
                    let (sx, sy) = (a * qx + b * qy + e, c * qx + d * qy + f);
                    covered[y * ow_u + x] = sx >= 0.0 && sy >= 0.0 && sx < f64::from(w) && sy < f64::from(h);
                }
            }
            for (di, &cov) in covered.iter().enumerate() {
                if !cov {
                    out[di * 4..di * 4 + 4].fill(0.0);
                }
            }
            (out, covered)
        };
        let mut runs = Vec::new();
        for y in 0..oh {
            let mut start: Option<u32> = None;
            for x in 0..=ow {
                let cov = x < ow && covered[y as usize * ow_u + x as usize];
                match (cov, start) {
                    (true, None) => start = Some(x),
                    (false, Some(s)) => {
                        runs.push((y, s, x));
                        start = None;
                    }
                    _ => {}
                }
            }
        }
        WindowImage { data: out, width: ow, height: oh, origin: [ox as i64, oy as i64], runs }
    }

    /// `glGetFloatv(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT)` and the stack depth queries (`None`: not one of them).
    pub(crate) fn pixel_transform_get(&self, pname: GLenum) -> Option<crate::GlResult<crate::query::Values>> {
        use crate::query::{Value, Values};
        if !self.is_compat() {
            return None;
        }
        let st = &self.compat.pixel_legacy.matrix;
        Some(Ok(match pname {
            GL_PIXEL_TRANSFORM_2D_MATRIX_EXT => Values::new(&st.top().map(Value::Float)),
            GL_PIXEL_TRANSFORM_2D_STACK_DEPTH_EXT => Values::new(&[Value::Int(st.stack.len() as i64)]),
            GL_MAX_PIXEL_TRANSFORM_2D_STACK_DEPTH_EXT => Values::new(&[Value::Int(st.max_depth as i64)]),
            _ => return None,
        }))
    }

    /// The HP image transform stage of a `w` x `h` RGBA image (the image size does not change).
    pub(crate) fn image_transform_stage(&self, data: &[f32], w: u32, h: u32) -> Vec<f32> {
        let st = &self.compat.pixel_legacy.image;
        let Some(inv) = st.inverse() else { return vec![0f32; data.len()] };
        let (Some(mag), Some(min)) = (filter_of(st.mag), filter_of(st.min)) else { return data.to_vec() };
        resample(data, w as usize, h as usize, inv, mag, min, st.cubic_weight)
    }

    /// `glEnable` / `glDisable` of the transform capabilities (`None`: not one, or not a compatibility context).
    pub(crate) fn pixel_legacy_set_cap(&mut self, cap: GLenum, on: bool) -> Option<GlResult<()>> {
        if !self.is_compat() {
            return None;
        }
        match cap {
            GL_IMAGE_TRANSFORM_2D_HP => self.compat.pixel_legacy.image.enabled = on,
            _ => return None,
        }
        Some(Ok(()))
    }

    /// `glIsEnabled` of the transform capabilities.
    pub(crate) fn pixel_legacy_is_enabled(&self, cap: GLenum) -> Option<bool> {
        if !self.is_compat() {
            return None;
        }
        match cap {
            GL_IMAGE_TRANSFORM_2D_HP => Some(self.compat.pixel_legacy.image.enabled),
            _ => None,
        }
    }

    /// `glImageTransformParameter{i,f}HP` (`value` is the converted parameter; enum parameters are truncated).
    pub fn image_transform_parameter(&mut self, target: GLenum, pname: GLenum, value: f64) -> GlResult<()> {
        const CMD: &str = "glImageTransformParameterHP";
        self.compat_only(CMD)?;
        if target != GL_IMAGE_TRANSFORM_2D_HP {
            return Err(GlError::invalid_enum(format!("{CMD}: target is not IMAGE_TRANSFORM_2D_HP")));
        }
        let st = &mut self.compat.pixel_legacy.image;
        match pname {
            GL_IMAGE_SCALE_X_HP => st.scale[0] = value,
            GL_IMAGE_SCALE_Y_HP => st.scale[1] = value,
            GL_IMAGE_TRANSLATE_X_HP => st.translate[0] = value,
            GL_IMAGE_TRANSLATE_Y_HP => st.translate[1] = value,
            GL_IMAGE_ROTATE_ANGLE_HP => st.rotate_angle = value,
            GL_IMAGE_ROTATE_ORIGIN_X_HP => st.rotate_origin[0] = value,
            GL_IMAGE_ROTATE_ORIGIN_Y_HP => st.rotate_origin[1] = value,
            GL_IMAGE_MAG_FILTER_HP => {
                let t = value as GLenum;
                if ![GL_NEAREST, GL_LINEAR, GL_CUBIC_HP].contains(&t) || value < 0.0 || value.fract() != 0.0 {
                    return Err(GlError::invalid_enum(format!("{CMD}: invalid magnification filter")));
                }
                st.mag = t;
            }
            GL_IMAGE_MIN_FILTER_HP => {
                let t = value as GLenum;
                if ![GL_NEAREST, GL_LINEAR, GL_CUBIC_HP, GL_AVERAGE_HP].contains(&t) || value < 0.0 || value.fract() != 0.0 {
                    return Err(GlError::invalid_enum(format!("{CMD}: invalid minification filter")));
                }
                st.min = t;
            }
            GL_IMAGE_CUBIC_WEIGHT_HP => {
                if !(0.0..=1.0).contains(&value) {
                    return Err(GlError::invalid_value(format!("{CMD}: cubic weight outside [0,1]")));
                }
                st.cubic_weight = value;
            }
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
        Ok(())
    }

    /// `glPixelTransformParameter{i,f}EXT` (`value` is the converted parameter).
    pub fn pixel_transform_parameter(&mut self, target: GLenum, pname: GLenum, value: f64) -> GlResult<()> {
        const CMD: &str = "glPixelTransformParameterEXT";
        self.compat_only(CMD)?;
        if target != GL_PIXEL_TRANSFORM_2D_EXT {
            return Err(GlError::invalid_enum(format!("{CMD}: target is not PIXEL_TRANSFORM_2D_EXT")));
        }
        let st = &mut self.compat.pixel_legacy.pixel;
        match pname {
            GL_PIXEL_MAG_FILTER_EXT => {
                let t = value as GLenum;
                if ![GL_NEAREST, GL_LINEAR, GL_CUBIC_EXT].contains(&t) || value < 0.0 || value.fract() != 0.0 {
                    return Err(GlError::invalid_enum(format!("{CMD}: invalid magnification filter")));
                }
                st.mag = t;
            }
            GL_PIXEL_MIN_FILTER_EXT => {
                let t = value as GLenum;
                if ![GL_NEAREST, GL_LINEAR, GL_CUBIC_EXT, GL_AVERAGE_EXT].contains(&t) || value < 0.0 || value.fract() != 0.0 {
                    return Err(GlError::invalid_enum(format!("{CMD}: invalid minification filter")));
                }
                st.min = t;
            }
            GL_PIXEL_CUBIC_WEIGHT_EXT => {
                if !(-1.0..=0.0).contains(&value) {
                    return Err(GlError::invalid_value(format!("{CMD}: cubic weight outside [-1,0]")));
                }
                st.cubic_weight = value;
            }
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
        Ok(())
    }

    /// `glGetPixelTransformParameter{i,f}vEXT`.
    pub fn get_pixel_transform_parameter(&self, target: GLenum, pname: GLenum) -> GlResult<f64> {
        const CMD: &str = "glGetPixelTransformParameterEXT";
        self.compat_only(CMD)?;
        if target != GL_PIXEL_TRANSFORM_2D_EXT {
            return Err(GlError::invalid_enum(format!("{CMD}: target is not PIXEL_TRANSFORM_2D_EXT")));
        }
        let st = &self.compat.pixel_legacy.pixel;
        Ok(match pname {
            GL_PIXEL_MAG_FILTER_EXT => f64::from(st.mag),
            GL_PIXEL_MIN_FILTER_EXT => f64::from(st.min),
            GL_PIXEL_CUBIC_WEIGHT_EXT => st.cubic_weight,
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        })
    }

    /// `glGetImageTransformParameter{i,f}vHP`.
    pub fn get_image_transform_parameter(&self, target: GLenum, pname: GLenum) -> GlResult<f64> {
        const CMD: &str = "glGetImageTransformParameterHP";
        self.compat_only(CMD)?;
        if target != GL_IMAGE_TRANSFORM_2D_HP {
            return Err(GlError::invalid_enum(format!("{CMD}: target is not IMAGE_TRANSFORM_2D_HP")));
        }
        let st = &self.compat.pixel_legacy.image;
        Ok(match pname {
            GL_IMAGE_SCALE_X_HP => st.scale[0],
            GL_IMAGE_SCALE_Y_HP => st.scale[1],
            GL_IMAGE_TRANSLATE_X_HP => st.translate[0],
            GL_IMAGE_TRANSLATE_Y_HP => st.translate[1],
            GL_IMAGE_ROTATE_ANGLE_HP => st.rotate_angle,
            GL_IMAGE_ROTATE_ORIGIN_X_HP => st.rotate_origin[0],
            GL_IMAGE_ROTATE_ORIGIN_Y_HP => st.rotate_origin[1],
            GL_IMAGE_MAG_FILTER_HP => f64::from(st.mag),
            GL_IMAGE_MIN_FILTER_HP => f64::from(st.min),
            GL_IMAGE_CUBIC_WEIGHT_HP => st.cubic_weight,
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                v.extend_from_slice(&[f(x, y), 0.0, 0.0, 1.0]);
            }
        }
        v
    }

    #[test]
    fn identity_nearest_copies_the_image() {
        let src = rgba(3, 2, |x, y| (x + 3 * y) as f32);
        let inv = ImageTransform { enabled: true, ..Default::default() }.inverse().unwrap();
        assert_eq!(resample(&src, 3, 2, inv, Filter::Nearest, Filter::Nearest, -1.0), src);
    }

    #[test]
    fn translate_moves_the_content_and_leaves_zeros() {
        let src = rgba(4, 1, |x, _| x as f32 + 1.0);
        let st = ImageTransform { translate: [1.0, 0.0], ..Default::default() };
        let out = resample(&src, 4, 1, st.inverse().unwrap(), Filter::Nearest, Filter::Nearest, -1.0);
        let r: Vec<f32> = out.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r, vec![0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn scale_two_nearest_duplicates_each_texel() {
        let src = rgba(2, 1, |x, _| x as f32 + 1.0);
        let st = ImageTransform { scale: [0.5, 1.0], ..Default::default() };
        let out = resample(&src, 2, 1, st.inverse().unwrap(), Filter::Nearest, Filter::Nearest, -1.0);
        let r: Vec<f32> = out.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r, vec![2.0, 0.0]);
        let st = ImageTransform { scale: [2.0, 1.0], ..Default::default() };
        let out = resample(&src, 2, 1, st.inverse().unwrap(), Filter::Nearest, Filter::Nearest, -1.0);
        let r: Vec<f32> = out.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r, vec![1.0, 1.0]);
    }

    #[test]
    fn bilinear_averages_neighbours() {
        let src = rgba(2, 1, |x, _| if x == 0 { 0.0 } else { 1.0 });
        let inv = ImageTransform { scale: [2.0, 1.0], ..Default::default() }.inverse().unwrap();
        let out = resample(&src, 2, 1, inv, Filter::Linear, Filter::Linear, -1.0);
        let r: Vec<f32> = out.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r.len(), 2);
        assert!((r[0] - 0.0).abs() < 1e-6 && (r[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn rotation_by_ninety_degrees_about_the_origin() {
        let src = rgba(2, 2, |x, y| (x + 2 * y) as f32);
        let st = ImageTransform { rotate_angle: 90.0, ..Default::default() };
        let out = resample(&src, 2, 2, st.inverse().unwrap(), Filter::Nearest, Filter::Nearest, -1.0);
        let r: Vec<f32> = out.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r.len(), 4);
        assert_ne!(r, vec![0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn filters_and_weights() {
        assert_eq!(filter_of(GL_CUBIC_HP), Some(Filter::Cubic));
        assert_eq!(filter_of(GL_CUBIC_EXT), Some(Filter::Cubic));
        assert_eq!(filter_of(GL_AVERAGE_EXT), Some(Filter::Average));
        assert_eq!(filter_of(GL_NEAREST_MIPMAP_NEAREST), None);
        assert!((cubic_weight(0.0, -1.0) - 1.0).abs() < 1e-12);
        assert!(cubic_weight(2.0, -1.0).abs() < 1e-12);
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;
    use crate::context::test_context_with;
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn image_transform_is_a_pipeline_stage_once_enabled() {
        let mut c = compat();
        assert!(!c.image_transform_active());
        c.pixel_legacy_set_cap(GL_IMAGE_TRANSFORM_2D_HP, true).unwrap().unwrap();
        assert!(!c.image_transform_active(), "the identity transform changes nothing");
        assert!(!c.imaging_active(2));
        c.image_transform_parameter(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_TRANSLATE_X_HP, 1.0).unwrap();
        assert!(c.image_transform_active());
        assert!(c.imaging_active(2));
        assert!(!c.imaging_active(1), "the transform is for two-dimensional images");
        let src: Vec<f32> = (0..4).flat_map(|x| [x as f32, 0.0, 0.0, 1.0]).collect();
        let out = c.apply_imaging(src, 4, 1, 2).unwrap();
        let r: Vec<f32> = out.data.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r, vec![0.0, 0.0, 1.0, 2.0]);
        c.pixel_legacy_set_cap(GL_IMAGE_TRANSFORM_2D_HP, false).unwrap().unwrap();
        assert!(!c.image_transform_active());
    }

    #[test]
    fn diagonal_pixel_matrix_is_the_zoom_and_offset_of_the_draws() {
        let mut c = compat();
        c.matrix_mode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT).unwrap();
        c.load_identity().unwrap();
        c.translate("glTranslated", 1.0, 2.0, 0.0).unwrap();
        c.matrix_mode(GL_MODELVIEW).unwrap();
        // A diagonal matrix is applied by the draws (offset), not by the resampling stage.
        assert!(!c.pixel_transform_active());
        assert_eq!(c.pixel_zoom_factors(), ([1.0, 1.0], [1.0, 2.0]));
        let src: Vec<f32> = (0..4).flat_map(|x| [x as f32 + 1.0, 0.0, 0.0, 1.0]).collect();
        let r: Vec<f32> = c.apply_imaging(src, 4, 1, 2).unwrap().data.chunks(4).map(|g| g[0]).collect();
        assert_eq!(r, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn pixel_zoom_is_the_scale_of_the_pixel_matrix() {
        let mut c = compat();
        c.pixel_zoom(2.0, 3.0).unwrap();
        c.matrix_mode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT).unwrap();
        // The top of the stack is the scale matrix (glGet would return it).
        assert_eq!(c.compat.pixel_legacy.matrix.top()[0], 2.0);
        assert_eq!(c.compat.pixel_legacy.matrix.top()[5], 3.0);
        assert_eq!(c.pixel_zoom_factors(), ([2.0, 3.0], [0.0, 0.0]));
        assert!(!c.pixel_transform_active(), "the zoom is not applied twice");
        // GL_ZOOM_X / GL_ZOOM_Y keep the factors PixelZoom set.
        assert_eq!(c.compat.pixel.zoom, [2.0, 3.0]);
        // The identity matrix: no zoom.
        c.pixel_zoom(1.0, 1.0).unwrap();
        assert_eq!(c.pixel_zoom_factors(), ([1.0, 1.0], [0.0, 0.0]));
    }

    #[test]
    fn post_image_transform_color_table_is_a_table_and_a_stage() {
        let mut c = compat();
        c.color_table_parameter("t", GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP, GL_COLOR_TABLE_SCALE, &[2.0, 2.0, 2.0, 2.0]).unwrap();
        assert_eq!(c.compat.imaging.tables[3].scale, [2.0; 4]);
        assert!(c.color_table_parameter("t", GL_PROXY_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP, GL_COLOR_TABLE_SCALE, &[3.0; 4]).is_err());
        assert_eq!(c.compat.imaging.tables[3].scale, [2.0; 4]);
        assert_eq!(c.is_enabled(GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP), Ok(false));
        c.enable(GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP).unwrap();
        assert_eq!(c.is_enabled(GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP), Ok(true));
        assert!(c.imaging_active(2));
    }

    fn groups(w: usize, h: usize, v: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * 4);
        for r in 0..h {
            for c in 0..w {
                out.extend_from_slice(&[v(c, r), 0.0, 0.0, 1.0]);
            }
        }
        out
    }

    fn red(out: &[f32]) -> Vec<f32> {
        out.chunks(4).map(|g| g[0]).collect()
    }

    #[test]
    fn window_of_a_ninety_degree_rotation_swaps_the_size() {
        let mut c = compat();
        c.matrix_mode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT).unwrap();
        // (x, y) -> (-y, x): column-major [0 1 0 0 | -1 0 0 0 | 0 0 1 0 | 0 0 0 1].
        c.load_matrix("glLoadMatrixd", &[0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], false).unwrap();
        c.matrix_mode(GL_MODELVIEW).unwrap();
        assert!(c.pixel_transform_active());
        // A 3 x 2 image (3 columns, 2 rows): value = row * 3 + column + 1.
        let src = groups(3, 2, |col, row| (row * 3 + col + 1) as f32);
        let win = c.pixel_transform_window(&src, 3, 2);
        assert_eq!((win.width, win.height, win.origin), (2, 3, [-2, 0]));
        assert_eq!(red(&win.data), vec![4.0, 1.0, 5.0, 2.0, 6.0, 3.0]);
        assert_eq!(win.runs, vec![(0, 0, 2), (1, 0, 2), (2, 0, 2)]);
        // The imaging stages (texture images, readbacks) keep the size: the window is for the pixel rectangles only.
        assert!(!c.imaging_active(2));
    }

    #[test]
    fn window_of_a_forty_five_degree_rotation_grows_and_covers_a_parallelogram() {
        let mut c = compat();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        c.matrix_mode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT).unwrap();
        c.load_matrix("glLoadMatrixd", &[s, s, 0.0, 0.0, -s, s, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], false).unwrap();
        c.matrix_mode(GL_MODELVIEW).unwrap();
        // A 2 x 2 image: value = row * 2 + column + 1, rotated 45 degrees: the corners span [-1.41, 1.41] x [0, 2.83].
        let src = groups(2, 2, |col, row| (row * 2 + col + 1) as f32);
        let win = c.pixel_transform_window(&src, 2, 2);
        assert_eq!((win.width, win.height, win.origin), (4, 3, [-2, 0]));
        assert_eq!(red(&win.data), vec![0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        // The four covered pixels (a rotated 2 x 2 square has area 4), no fragments elsewhere.
        assert_eq!(win.runs, vec![(0, 1, 3), (1, 1, 3)]);
    }

    #[test]
    fn window_of_a_shear_keeps_the_covered_pixels_only() {
        let mut c = compat();
        c.matrix_mode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT).unwrap();
        // (x, y) -> (x + y, y): column-major m4 = 1.
        c.load_matrix("glLoadMatrixd", &[1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], false).unwrap();
        c.matrix_mode(GL_MODELVIEW).unwrap();
        let src = groups(2, 2, |col, row| (row * 2 + col + 1) as f32);
        let win = c.pixel_transform_window(&src, 2, 2);
        assert_eq!((win.width, win.height, win.origin), (4, 2, [0, 0]));
        assert_eq!(red(&win.data), vec![1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0]);
        assert_eq!(win.runs, vec![(0, 0, 2), (1, 1, 3)]);
    }

    #[test]
    fn diagonal_matrix_takes_the_zoom_path_not_the_window() {
        let mut c = compat();
        c.pixel_zoom(2.0, 1.0).unwrap();
        assert!(!c.pixel_transform_active());
    }


    #[test]
    fn minification_with_average_adds_the_pixels_that_map_into_each_output_pixel() {
        let mut c = compat();
        c.pixel_transform_parameter(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MIN_FILTER_EXT, f64::from(GL_AVERAGE_EXT)).unwrap();
        c.matrix_mode(GL_PIXEL_TRANSFORM_2D_MATRIX_EXT).unwrap();
        // (x, y) -> (-y / 2, x / 2): a half-size 90 degree rotation; the 2 x 2 image maps into one output pixel.
        c.load_matrix("glLoadMatrixd", &[0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], false).unwrap();
        c.matrix_mode(GL_MODELVIEW).unwrap();
        let src = groups(2, 2, |col, row| (row * 2 + col + 1) as f32);
        let win = c.pixel_transform_window(&src, 2, 2);
        assert_eq!((win.width, win.height, win.origin), (1, 1, [-1, 0]));
        assert_eq!(red(&win.data), vec![2.5]);
        assert_eq!(win.runs, vec![(0, 0, 1)]);
    }
}
