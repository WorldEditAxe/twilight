//! The imaging subset's CPU operations and state types (GL 4.6 compatibility 8.4.3 / 8.6 and the pixel transfer
//! operations of 8.4.4.x): table lookup, convolution, color matrix, histogram and minmax on RGBA float groups. Port of
//! `src/gl/imaging.ts`. All arithmetic is done in `f64` and stored as `f32`, as the TS does (`Float32Array`).

use super::pixel_transfer::{clamp01, js_round};
use crate::types::GLenum;

pub(crate) const GL_ALPHA_: GLenum = 0x1906;
pub(crate) const GL_RGB_: GLenum = 0x1907;
pub(crate) const GL_RGBA_: GLenum = 0x1908;
pub(crate) const GL_LUMINANCE_: GLenum = 0x1909;
pub(crate) const GL_LUMINANCE_ALPHA_: GLenum = 0x190a;
pub(crate) const GL_INTENSITY_: GLenum = 0x8049;
pub(crate) const REDUCE: GLenum = 0x8016;
pub(crate) const CONSTANT_BORDER: GLenum = 0x8151;
#[allow(dead_code)]
pub(crate) const REPLICATE_BORDER: GLenum = 0x8153;

/// Implementation limits of the imaging subset.
pub const MAX_COLOR_TABLE_WIDTH: u32 = 256;
pub const MAX_HISTOGRAM_WIDTH: u32 = 256;
pub const MAX_CONVOLUTION_WIDTH: u32 = 11;
pub const MAX_CONVOLUTION_HEIGHT: u32 = 11;

/// Base internal formats of tables / filters (TS `ImagingBase`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Base {
    Alpha,
    Luminance,
    LuminanceAlpha,
    Intensity,
    Rgb,
    Rgba,
}

/// Base format and component size of a table / filter internal format (`None`: invalid; TS `imagingFormat`).
pub(crate) fn imaging_format(internalformat: GLenum, allow_intensity: bool) -> Option<(Base, u32)> {
    use Base::*;
    let f = match internalformat {
        GL_ALPHA_ => (Alpha, 8),
        0x803b => (Alpha, 4),
        0x803c => (Alpha, 8),
        0x803d => (Alpha, 12),
        0x803e => (Alpha, 16),
        GL_LUMINANCE_ => (Luminance, 8),
        0x803f => (Luminance, 4),
        0x8040 => (Luminance, 8),
        0x8041 => (Luminance, 12),
        0x8042 => (Luminance, 16),
        GL_LUMINANCE_ALPHA_ => (LuminanceAlpha, 8),
        0x8043 => (LuminanceAlpha, 4),
        0x8044 => (LuminanceAlpha, 6),
        0x8045 => (LuminanceAlpha, 8),
        0x8046 | 0x8047 => (LuminanceAlpha, 12),
        0x8048 => (LuminanceAlpha, 16),
        GL_INTENSITY_ => (Intensity, 8),
        0x804a => (Intensity, 4),
        0x804b => (Intensity, 8),
        0x804c => (Intensity, 12),
        0x804d => (Intensity, 16),
        GL_RGB_ => (Rgb, 8),
        0x2a10 => (Rgb, 3),
        0x804f => (Rgb, 4),
        0x8050 => (Rgb, 5),
        0x8051 => (Rgb, 8),
        0x8052 => (Rgb, 10),
        0x8053 => (Rgb, 12),
        0x8054 => (Rgb, 16),
        GL_RGBA_ => (Rgba, 8),
        0x8055 => (Rgba, 2),
        0x8056 => (Rgba, 4),
        0x8057 => (Rgba, 5),
        0x8058 => (Rgba, 8),
        0x8059 => (Rgba, 10),
        0x805a => (Rgba, 12),
        0x805b => (Rgba, 16),
        _ => return None,
    };
    if !allow_intensity && f.0 == Intensity {
        return None;
    }
    Some(f)
}

/// Component sizes (R, G, B, A, L, I) of a table of the given format (TS `componentSizes`).
pub(crate) fn component_sizes(internalformat: GLenum) -> [u32; 6] {
    let Some((base, b)) = imaging_format(internalformat, true) else { return [0; 6] };
    // R3_G3_B2 / RGB5_A1 / RGB10_A2 / LUMINANCE6_ALPHA2 / LUMINANCE12_ALPHA4 have uneven components.
    match internalformat {
        0x2a10 => return [3, 3, 2, 0, 0, 0],
        0x8057 => return [5, 5, 5, 1, 0, 0],
        0x8059 => return [10, 10, 10, 2, 0, 0],
        0x8044 => return [0, 0, 0, 2, 6, 0],
        0x8046 => return [0, 0, 0, 4, 12, 0],
        _ => {}
    }
    match base {
        Base::Alpha => [0, 0, 0, b, 0, 0],
        Base::Luminance => [0, 0, 0, 0, b, 0],
        Base::LuminanceAlpha => [0, 0, 0, b, b, 0],
        Base::Intensity => [0, 0, 0, 0, 0, b],
        Base::Rgb => [b, b, b, 0, 0, 0],
        Base::Rgba => [b, b, b, b, 0, 0],
    }
}

/// Table / filter contents as stored for a base format: the components the base format has, with L and I in slot 0
/// (TS `rebase`). `rgba` holds RGBA groups.
pub(crate) fn rebase(rgba: &[f32], base: Base) -> Vec<f32> {
    let mut out = vec![0f32; rgba.len()];
    for (o, g) in out.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
        let (r, gg, b, a) = (g[0], g[1], g[2], g[3]);
        match base {
            Base::Alpha => o[3] = a,
            Base::Luminance | Base::Intensity => o[0] = r,
            Base::LuminanceAlpha => {
                o[0] = r;
                o[3] = a;
            }
            Base::Rgb => {
                o[0] = r;
                o[1] = gg;
                o[2] = b;
            }
            Base::Rgba => o.copy_from_slice(&[r, gg, b, a]),
        }
    }
    out
}

/// Stored table / filter entries as returned by the getters: L and I are returned in R, missing color components are
/// 0 and a missing alpha is 1 (TS `returnGroups`).
pub(crate) fn return_groups(stored: &[f32], base: Base) -> Vec<f32> {
    let mut out = vec![0f32; stored.len()];
    let color = matches!(base, Base::Rgb | Base::Rgba);
    let alpha = matches!(base, Base::Alpha | Base::LuminanceAlpha | Base::Rgba);
    for (o, g) in out.chunks_exact_mut(4).zip(stored.chunks_exact(4)) {
        o[0] = if base == Base::Alpha { 0.0 } else { g[0] };
        o[1] = if color { g[1] } else { 0.0 };
        o[2] = if color { g[2] } else { 0.0 };
        o[3] = if alpha { g[3] } else { 1.0 };
    }
    out
}

// -- state

/// A color table or its proxy (TS `ColorTable`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ColorTable {
    pub width: u32,
    pub internalformat: GLenum,
    pub base: Base,
    /// `width` RGBA groups as stored for the base format ([`rebase`]).
    pub data: Vec<f32>,
    pub scale: [f64; 4],
    pub bias: [f64; 4],
}

impl Default for ColorTable {
    fn default() -> Self {
        ColorTable { width: 0, internalformat: GL_RGBA_, base: Base::Rgba, data: Vec::new(), scale: [1.0; 4], bias: [0.0; 4] }
    }
}

/// A convolution filter (TS `ConvolutionFilter`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConvolutionFilter {
    pub width: u32,
    pub height: u32,
    pub internalformat: GLenum,
    pub base: Base,
    /// 2D / 1D: width x height RGBA groups; separable: the row (width groups).
    pub data: Vec<f32>,
    /// Separable: the column (height groups).
    pub column: Option<Vec<f32>>,
    pub border_mode: GLenum,
    pub border_color: [f64; 4],
    pub scale: [f64; 4],
    pub bias: [f64; 4],
}

impl Default for ConvolutionFilter {
    fn default() -> Self {
        ConvolutionFilter {
            width: 0,
            height: 0,
            internalformat: GL_RGBA_,
            base: Base::Rgba,
            data: Vec::new(),
            column: None,
            border_mode: REDUCE,
            border_color: [0.0; 4],
            scale: [1.0; 4],
            bias: [0.0; 4],
        }
    }
}

/// The histogram (or its proxy; TS `Histogram`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Histogram {
    pub width: u32,
    pub internalformat: GLenum,
    pub base: Base,
    pub sink: bool,
    pub counts: Vec<f64>,
}

impl Default for Histogram {
    fn default() -> Self {
        Histogram { width: 0, internalformat: GL_RGBA_, base: Base::Rgba, sink: false, counts: Vec::new() }
    }
}

/// The minmax state (TS `Minmax`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Minmax {
    pub internalformat: GLenum,
    pub base: Base,
    pub sink: bool,
    pub min: [f64; 4],
    pub max: [f64; 4],
}

impl Default for Minmax {
    fn default() -> Self {
        Minmax { internalformat: GL_RGBA_, base: Base::Rgba, sink: false, min: [f64::INFINITY; 4], max: [f64::NEG_INFINITY; 4] }
    }
}

impl Minmax {
    pub fn reset(&mut self) {
        self.min = [f64::INFINITY; 4];
        self.max = [f64::NEG_INFINITY; 4];
    }
}

// -- pipeline stages (RGBA float groups)

/// Color table lookup (TS `colorTableLookup`).
pub(crate) fn color_table_lookup(px: &mut [f32], t: &ColorTable) {
    if t.width == 0 {
        return;
    }
    let n = f64::from(t.width - 1);
    let d = &t.data;
    let idx = |v: f32| js_round(clamp01(f64::from(v)) * n) as usize * 4;
    let at = |i: usize| d.get(i).copied().unwrap_or(0.0);
    for g in px.chunks_exact_mut(4) {
        match t.base {
            Base::Alpha => g[3] = at(idx(g[3]) + 3),
            Base::Luminance => {
                for c in 0..3 {
                    g[c] = at(idx(g[c]));
                }
            }
            Base::LuminanceAlpha => {
                for c in 0..3 {
                    g[c] = at(idx(g[c]));
                }
                g[3] = at(idx(g[3]) + 3);
            }
            Base::Intensity => {
                for c in 0..4 {
                    g[c] = at(idx(g[c]));
                }
            }
            Base::Rgb => {
                for c in 0..3 {
                    g[c] = at(idx(g[c]) + c);
                }
            }
            Base::Rgba => {
                for c in 0..4 {
                    g[c] = at(idx(g[c]) + c);
                }
            }
        }
    }
}

/// The filter slot used for each RGBA component of a filter base format (`None`: passed through).
fn filter_slots(base: Base) -> [Option<usize>; 4] {
    match base {
        Base::Alpha => [None, None, None, Some(3)],
        Base::Luminance => [Some(0), Some(0), Some(0), None],
        Base::LuminanceAlpha => [Some(0), Some(0), Some(0), Some(3)],
        Base::Intensity => [Some(0); 4],
        Base::Rgb => [Some(0), Some(1), Some(2), None],
        Base::Rgba => [Some(0), Some(1), Some(2), Some(3)],
    }
}

/// Convolution (TS `convolve`): `px` is a `w` x `h` image. Returns the filtered image and its size (REDUCE shrinks it
/// by the filter size - 1). Components the filter's base format does not have pass through from the corresponding
/// source pixel.
pub(crate) fn convolve(px: &[f32], w: u32, h: u32, f: &ConvolutionFilter, one_d: bool) -> (Vec<f32>, u32, u32) {
    let fw = i64::from(f.width);
    let fh = if one_d { 1 } else { i64::from(f.height) };
    let (wi, hi) = (i64::from(w), i64::from(h));
    let reduce = f.border_mode == REDUCE;
    let ow = if reduce { (wi - fw + 1).max(0) } else { wi };
    let oh = if reduce { (hi - fh + 1).max(0) } else { hi };
    let mut out = vec![0f32; (ow as usize).saturating_mul(oh as usize).saturating_mul(4)];
    let (cw, ch) = if reduce { (0, 0) } else { (fw / 2, fh / 2) };
    // The center tap of the filter (pass-through components).
    let (pw, ph) = if reduce { (fw / 2, fh / 2) } else { (0, 0) };
    let slots = filter_slots(f.base);
    let get = |v: &[f32], i: usize| f64::from(v.get(i).copied().unwrap_or(0.0));
    let tap = |m: i64, n: i64, k: usize| -> f64 {
        match &f.column {
            Some(col) => get(&f.data, m as usize * 4 + k) * get(col, n as usize * 4 + k),
            None => get(&f.data, (n * fw + m) as usize * 4 + k),
        }
    };
    let src = |mut x: i64, mut y: i64, c: usize| -> f64 {
        if x < 0 || y < 0 || x >= wi || y >= hi {
            if f.border_mode == CONSTANT_BORDER {
                return f.border_color[c];
            }
            x = x.clamp(0, wi - 1);
            y = y.clamp(0, hi - 1);
        }
        get(px, (y * wi + x) as usize * 4 + c)
    };
    for j in 0..oh {
        for i in 0..ow {
            let o = (j * ow + i) as usize * 4;
            for c in 0..4 {
                let Some(k) = slots[c] else {
                    out[o + c] = src(i + pw, j + ph, c) as f32;
                    continue;
                };
                let mut s = 0f64;
                for n in 0..fh {
                    for m in 0..fw {
                        s += src(i + m - cw, j + n - ch, c) * tap(m, n, k);
                    }
                }
                out[o + c] = s as f32;
            }
        }
    }
    (out, ow as u32, oh as u32)
}

/// Column-major 4x4 color matrix applied to every group (TS `colorMatrix`).
pub(crate) fn color_matrix(px: &mut [f32], m: &[f64; 16]) {
    for g in px.chunks_exact_mut(4) {
        let (r, gg, b, a) = (f64::from(g[0]), f64::from(g[1]), f64::from(g[2]), f64::from(g[3]));
        for c in 0..4 {
            g[c] = (m[c] * r + m[4 + c] * gg + m[8 + c] * b + m[12 + c] * a) as f32;
        }
    }
}

/// Scale and bias of every component (TS `scaleBias`).
pub(crate) fn scale_bias(px: &mut [f32], scale: &[f64; 4], bias: &[f64; 4]) {
    for g in px.chunks_exact_mut(4) {
        for c in 0..4 {
            g[c] = (f64::from(g[c]) * scale[c] + bias[c]) as f32;
        }
    }
}

/// RGBA slots a histogram / minmax of this base format tracks (4: luminance, kept in slot 0).
fn base_components(base: Base) -> &'static [usize] {
    match base {
        Base::Alpha => &[3],
        Base::Luminance => &[4],
        Base::LuminanceAlpha => &[4, 3],
        Base::Intensity => &[4],
        Base::Rgb => &[0, 1, 2],
        Base::Rgba => &[0, 1, 2, 3],
    }
}

/// Histogram counting (TS `histogram`).
pub(crate) fn histogram(px: &[f32], hg: &mut Histogram) {
    if hg.width == 0 {
        return;
    }
    let n = f64::from(hg.width - 1);
    let comps = base_components(hg.base);
    for g in px.chunks_exact(4) {
        for &c in comps {
            // Luminance counts the red component.
            let slot = if c == 4 { 0 } else { c };
            let bin = js_round(clamp01(f64::from(g[slot])) * n) as usize * 4 + slot;
            if let Some(v) = hg.counts.get_mut(bin) {
                *v += 1.0;
            }
        }
    }
}

/// Minmax (TS `minmax`).
pub(crate) fn minmax(px: &[f32], mm: &mut Minmax) {
    let comps = base_components(mm.base);
    for g in px.chunks_exact(4) {
        for &c in comps {
            let slot = if c == 4 { 0 } else { c };
            let v = f64::from(g[slot]);
            if v < mm.min[slot] {
                mm.min[slot] = v;
            }
            if v > mm.max[slot] {
                mm.max[slot] = v;
            }
        }
    }
}

fn tracked(base: Base) -> [bool; 4] {
    let mut t = [false; 4];
    for &c in base_components(base) {
        t[if c == 4 { 0 } else { c }] = true;
    }
    t
}

/// Histogram values as returned groups: counts, 0 for components the format lacks (TS `histogramGroups`).
pub(crate) fn histogram_groups(hg: &Histogram) -> Vec<f64> {
    let comps = tracked(hg.base);
    let mut out = vec![0f64; hg.counts.len()];
    for i in 0..hg.width as usize {
        for c in 0..4 {
            if comps[c] {
                out[i * 4 + c] = hg.counts.get(i * 4 + c).copied().unwrap_or(0.0);
            }
        }
    }
    out
}

/// Minmax values as returned groups: the minimum group, then the maximum group (TS `minmaxGroups`).
pub(crate) fn minmax_groups(mm: &Minmax) -> [f32; 8] {
    let comps = tracked(mm.base);
    let mut out = [0f32; 8];
    for c in 0..4 {
        let missing = if c == 3 { 1.0 } else { 0.0 };
        out[c] = if comps[c] { mm.min[c] as f32 } else { missing };
        out[4 + c] = if comps[c] { mm.max[c] as f32 } else { missing };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter(w: u32, h: u32, taps: &[f32], mode: GLenum) -> ConvolutionFilter {
        // Intensity filter: the tap is slot 0 of each group.
        let mut data = Vec::new();
        for &t in taps {
            data.extend_from_slice(&[t, 0.0, 0.0, 0.0]);
        }
        ConvolutionFilter { width: w, height: h, base: Base::Intensity, internalformat: GL_INTENSITY_, data, border_mode: mode, ..Default::default() }
    }

    fn image(vals: &[f32]) -> Vec<f32> {
        vals.iter().flat_map(|&v| [v, v, v, 1.0]).collect()
    }

    fn reds(px: &[f32]) -> Vec<f32> {
        px.chunks(4).map(|g| g[0]).collect()
    }

    #[test]
    fn formats_and_sizes() {
        assert_eq!(imaging_format(GL_RGBA_, true), Some((Base::Rgba, 8)));
        assert_eq!(imaging_format(GL_INTENSITY_, false), None);
        assert_eq!(imaging_format(0x1234, true), None);
        assert_eq!(component_sizes(0x8057), [5, 5, 5, 1, 0, 0]);
        assert_eq!(component_sizes(0x8044), [0, 0, 0, 2, 6, 0]);
        assert_eq!(component_sizes(0x804c), [0, 0, 0, 0, 0, 12]);
        assert_eq!(component_sizes(0), [0; 6]);
    }

    #[test]
    fn rebase_and_return() {
        let g = [0.1f32, 0.2, 0.3, 0.4];
        assert_eq!(rebase(&g, Base::Alpha), [0.0, 0.0, 0.0, 0.4]);
        assert_eq!(rebase(&g, Base::Luminance), [0.1, 0.0, 0.0, 0.0]);
        assert_eq!(rebase(&g, Base::LuminanceAlpha), [0.1, 0.0, 0.0, 0.4]);
        assert_eq!(rebase(&g, Base::Rgb), [0.1, 0.2, 0.3, 0.0]);
        assert_eq!(return_groups(&rebase(&g, Base::Rgb), Base::Rgb), [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(return_groups(&rebase(&g, Base::Alpha), Base::Alpha), [0.0, 0.0, 0.0, 0.4]);
        assert_eq!(return_groups(&rebase(&g, Base::Luminance), Base::Luminance), [0.1, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn table_lookup_rounds_to_nearest_entry() {
        let t = ColorTable {
            width: 4,
            base: Base::Rgba,
            data: vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.0, 1.0, 0.0],
            ..Default::default()
        };
        // 1/3 * 3 = 1: entry 1 (component 0); 0.5 * 3 = 1.5 rounds up to entry 2 (component 1); out-of-range clamps.
        let mut px = [1.0f32 / 3.0, 0.5, -1.0, 2.0];
        color_table_lookup(&mut px, &t);
        assert_eq!(px, [0.25, 0.5, 0.0, 0.0]);
        // Alpha table touches alpha only.
        let ta = ColorTable { width: 2, base: Base::Alpha, data: vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.9], ..Default::default() };
        let mut px = [0.3f32, 0.3, 0.3, 1.0];
        color_table_lookup(&mut px, &ta);
        assert_eq!(px, [0.3, 0.3, 0.3, 0.9]);
        // Luminance: RGB look up the L slot, alpha is unchanged.
        let tl = ColorTable { width: 2, base: Base::Luminance, data: vec![0.2, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0], ..Default::default() };
        let mut px = [0.0f32, 1.0, 0.0, 0.7];
        color_table_lookup(&mut px, &tl);
        assert_eq!(px, [0.2, 0.8, 0.2, 0.7]);
    }

    #[test]
    fn convolve_reduce() {
        // 1D filter [1 2 1] over [0 1 2 3 4], REDUCE: 3 outputs.
        let f = filter(3, 1, &[1.0, 2.0, 1.0], REDUCE);
        let (out, w, h) = convolve(&image(&[0.0, 1.0, 2.0, 3.0, 4.0]), 5, 1, &f, true);
        assert_eq!((w, h), (3, 1));
        assert_eq!(reds(&out), [4.0, 8.0, 12.0]);
        // Intensity filters all four components: alpha 1 * 4.
        assert_eq!(out[3], 4.0);
        // Filter larger than the image: empty.
        let (out, w, _) = convolve(&image(&[1.0, 2.0]), 2, 1, &f, true);
        assert_eq!((w, out.len()), (0, 0));
    }

    #[test]
    fn convolve_border_modes() {
        let f = filter(3, 1, &[1.0, 1.0, 1.0], REPLICATE_BORDER);
        let px = image(&[1.0, 2.0, 3.0]);
        let (out, w, _) = convolve(&px, 3, 1, &f, true);
        assert_eq!(w, 3);
        assert_eq!(reds(&out), [1.0 + 1.0 + 2.0, 6.0, 2.0 + 3.0 + 3.0]);
        let mut fc = filter(3, 1, &[1.0, 1.0, 1.0], CONSTANT_BORDER);
        fc.border_color = [10.0, 0.0, 0.0, 0.0];
        let (out, _, _) = convolve(&px, 3, 1, &fc, true);
        assert_eq!(reds(&out), [10.0 + 1.0 + 2.0, 6.0, 2.0 + 3.0 + 10.0]);
    }

    #[test]
    fn convolve_2d_and_separable() {
        // 2x2 image of 1..4, 2x2 filter of ones, REDUCE: one pixel, 10.
        let f = filter(2, 2, &[1.0; 4], REDUCE);
        let (out, w, h) = convolve(&image(&[1.0, 2.0, 3.0, 4.0]), 2, 2, &f, false);
        assert_eq!((w, h, reds(&out)), (1, 1, vec![10.0]));
        // Separable: row [1 2] x column [3 4] = taps [[3 6],[4 8]]: 1*3+2*6+3*4+4*8 = 59.
        let mut s = filter(2, 2, &[1.0, 2.0], REDUCE);
        s.column = Some(vec![3.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0]);
        let (out, _, _) = convolve(&image(&[1.0, 2.0, 3.0, 4.0]), 2, 2, &s, false);
        assert_eq!(reds(&out), [59.0]);
        // An RGB filter passes alpha through (reduce: the centre tap's source pixel).
        let mut rgb = filter(1, 1, &[2.0], REDUCE);
        rgb.base = Base::Rgb;
        let (out, _, _) = convolve(&[1.0, 2.0, 3.0, 0.25], 1, 1, &rgb, false);
        assert_eq!(out, [2.0, 0.0, 0.0, 0.25]);
    }

    #[test]
    fn color_matrix_and_scale_bias() {
        // Swap R and G (column-major).
        let m = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let mut px = [0.1f32, 0.9, 0.5, 1.0];
        color_matrix(&mut px, &m);
        assert_eq!(px, [0.9, 0.1, 0.5, 1.0]);
        scale_bias(&mut px, &[2.0, 1.0, 1.0, 1.0], &[0.0, 0.5, 0.0, 0.0]);
        assert_eq!(px, [1.8, 0.6, 0.5, 1.0]);
    }

    #[test]
    fn histogram_and_minmax() {
        let mut h = Histogram { width: 4, internalformat: GL_RGBA_, base: Base::Rgba, sink: false, counts: vec![0.0; 16] };
        histogram(&[0.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.5, 0.0], &mut h);
        // Bins: x * 3 rounded: 0 -> 0, 1 -> 3, 0.5 -> 2 (1.5 rounds up).
        assert_eq!(&h.counts[0..4], &[1.0, 0.0, 0.0, 2.0]);
        assert_eq!(&h.counts[12..16], &[1.0, 2.0, 0.0, 0.0]);
        assert_eq!(&h.counts[8..12], &[0.0, 0.0, 2.0, 0.0]);
        // Luminance counts R into slot 0.
        let mut hl = Histogram { width: 2, internalformat: 0x8040, base: Base::Luminance, sink: false, counts: vec![0.0; 8] };
        histogram(&[1.0, 0.0, 0.0, 0.0], &mut hl);
        assert_eq!(histogram_groups(&hl)[4..8], [1.0, 0.0, 0.0, 0.0]);
        let mut mm = Minmax::default();
        minmax(&[0.5, -1.0, 2.0, 0.25, 0.1, 0.0, 3.0, 1.0], &mut mm);
        assert_eq!(minmax_groups(&mm), [0.1, -1.0, 2.0, 0.25, 0.5, 0.0, 3.0, 1.0]);
        let mut rgb = Minmax { base: Base::Rgb, ..Default::default() };
        minmax(&[0.5, 0.5, 0.5, 0.0], &mut rgb);
        // Alpha is not tracked: reads as 1.
        assert_eq!(minmax_groups(&rgb)[3], 1.0);
        assert_eq!(minmax_groups(&rgb)[7], 1.0);
    }
}
