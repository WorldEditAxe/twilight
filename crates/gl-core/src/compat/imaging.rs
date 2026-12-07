//! The imaging subset (GL_ARB_imaging) of the compatibility profile: its state, capabilities, the post-convolution /
//! post-color-matrix scale and bias of `glPixelTransfer`, the `glGet` pnames and the `GL_PIXEL_MODE_BIT` attribute
//! group. Port of the state half of `src/gl/context-imaging.ts`; the commands live in `imaging_tables.rs`,
//! `imaging_filters.rs` and `imaging_hist.rs`, the CPU operations in `imaging_ops.rs`, the pixel path hooks in
//! `imaging_hooks.rs`. The color matrix is the `GL_COLOR` stack of the fixed-function state.

use super::imaging_ops::{ColorTable, ConvolutionFilter, Histogram, Minmax};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlResult};

/// `glEnable` capabilities of the imaging subset (TS `IMAGING_CAPS`), in the order of [`ImagingState::caps`].
pub(crate) const IMAGING_CAPS: [GLenum; 9] = [
    GL_COLOR_TABLE,
    GL_POST_CONVOLUTION_COLOR_TABLE,
    GL_POST_COLOR_MATRIX_COLOR_TABLE,
    GL_CONVOLUTION_1D,
    GL_CONVOLUTION_2D,
    GL_SEPARABLE_2D,
    GL_HISTOGRAM,
    GL_MINMAX,
    GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP,
];

/// Index into [`IMAGING_CAPS`] / [`ImagingState::caps`] of the capabilities the pixel paths test.
pub(crate) mod cap {
    pub const COLOR_TABLE: usize = 0;
    pub const POST_CONVOLUTION_COLOR_TABLE: usize = 1;
    pub const POST_COLOR_MATRIX_COLOR_TABLE: usize = 2;
    pub const CONVOLUTION_1D: usize = 3;
    pub const CONVOLUTION_2D: usize = 4;
    pub const SEPARABLE_2D: usize = 5;
    pub const HISTOGRAM: usize = 6;
    pub const MINMAX: usize = 7;
    pub const POST_IMAGE_TRANSFORM_COLOR_TABLE: usize = 8;
}

/// Indices of [`ImagingState::tables`]: the three tables, then their proxies.
pub(crate) const TABLES: [GLenum; 4] = [GL_COLOR_TABLE, GL_POST_CONVOLUTION_COLOR_TABLE, GL_POST_COLOR_MATRIX_COLOR_TABLE, GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP];
pub(crate) const PROXY_TABLES: [GLenum; 4] = [
    GL_PROXY_COLOR_TABLE,
    GL_PROXY_POST_CONVOLUTION_COLOR_TABLE,
    GL_PROXY_POST_COLOR_MATRIX_COLOR_TABLE,
    GL_PROXY_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP,
];

/// Post-convolution / post-color-matrix scale and bias (TS `postConvolution`, `postColorMatrix`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScaleBias {
    pub scale: [f64; 4],
    pub bias: [f64; 4],
}

impl Default for ScaleBias {
    fn default() -> Self {
        ScaleBias { scale: [1.0; 4], bias: [0.0; 4] }
    }
}

/// The imaging subset's state.
#[derive(Clone, Debug, Default)]
pub(crate) struct ImagingState {
    /// [`IMAGING_CAPS`] enables.
    pub caps: [bool; 9],
    /// `GL_COLOR_TABLE`, `GL_POST_CONVOLUTION_COLOR_TABLE`, `GL_POST_COLOR_MATRIX_COLOR_TABLE`, `GL_POST_IMAGE_TRANSFORM_COLOR_TABLE_HP` and their proxies.
    pub tables: [ColorTable; 8],
    /// `GL_CONVOLUTION_1D`, `GL_CONVOLUTION_2D`, `GL_SEPARABLE_2D`.
    pub filters: [ConvolutionFilter; 3],
    pub histogram: Histogram,
    pub proxy_histogram: Histogram,
    pub minmax: Minmax,
    pub post_convolution: ScaleBias,
    pub post_color_matrix: ScaleBias,
}

fn cap_index(cap: GLenum) -> Option<usize> {
    IMAGING_CAPS.iter().position(|&c| c == cap)
}

/// `glEnable` / `glDisable` of an imaging capability (`None`: not one, or not a compatibility context).
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    let i = cap_index(cap).filter(|_| ctx.is_compat())?;
    ctx.compat.imaging.caps[i] = on;
    Some(Ok(()))
}

/// `glIsEnabled` of an imaging capability.
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    let i = cap_index(cap).filter(|_| ctx.is_compat())?;
    Some(Ok(ctx.compat.imaging.caps[i]))
}

/// The post scale / bias pname (`GL_POST_CONVOLUTION_RED_SCALE..` / `GL_POST_COLOR_MATRIX_RED_SCALE..`): which group,
/// whether it is a bias, and the component.
fn post_pname(pname: GLenum) -> Option<(bool, bool, usize)> {
    for (conv, base) in [(true, GL_POST_CONVOLUTION_RED_SCALE), (false, GL_POST_COLOR_MATRIX_RED_SCALE)] {
        if (base..base + 8).contains(&pname) {
            let i = (pname - base) as usize;
            return Some((conv, i >= 4, i & 3));
        }
    }
    None
}

/// `glGet*` of the imaging subset's state (`None`: not one of its pnames or not a compatibility context).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    if let Some(i) = cap_index(pname) {
        return Some(Ok(Values::new(&[Value::Bool(ctx.compat.imaging.caps[i])])));
    }
    let (conv, bias, c) = post_pname(pname)?;
    let g = if conv { &ctx.compat.imaging.post_convolution } else { &ctx.compat.imaging.post_color_matrix };
    Some(Ok(Values::new(&[Value::Float(if bias { g.bias[c] } else { g.scale[c] })])))
}

impl Context {
    /// The post-convolution / post-color-matrix pnames of `glPixelTransferf` / `glPixelTransferi` (TS `glPixelTransferf`
    /// override of `GLContextImaging`). `false`: not one of them.
    pub(crate) fn imaging_pixel_transfer(&mut self, pname: GLenum, param: f64) -> bool {
        let Some((conv, bias, c)) = post_pname(pname) else { return false };
        let st = &mut self.compat.imaging;
        let g = if conv { &mut st.post_convolution } else { &mut st.post_color_matrix };
        if bias {
            g.bias[c] = param;
        } else {
            g.scale[c] = param;
        }
        true
    }

    /// Whether imaging capability `i` (an index of [`cap`]) is enabled.
    pub(crate) fn imaging_cap(&self, i: usize) -> bool {
        self.compat.imaging.caps[i]
    }
}

/// `GL_PIXEL_MODE_BIT`.
const PIXEL_MODE_BIT: u32 = 0x20;

/// The imaging subset's `glPushAttrib` group (TS `legacyAttribGroups` of `GLContextImaging`, `GL_PIXEL_MODE_BIT`):
/// the capabilities, the table / filter parameters and the post scale and bias.
#[derive(Clone, Debug, Default)]
pub struct ImagingAttribSnapshot {
    saved: Option<Saved>,
}

#[derive(Clone, Debug)]
struct Saved {
    caps: [bool; 9],
    tables: [([f64; 4], [f64; 4]); 8],
    filters: [(GLenum, [f64; 4], [f64; 4], [f64; 4]); 3],
    post_convolution: ScaleBias,
    post_color_matrix: ScaleBias,
}

impl Context {
    /// Saves the imaging group when `mask` includes `GL_PIXEL_MODE_BIT`.
    pub fn save_imaging_attrib(&self, mask: u32) -> ImagingAttribSnapshot {
        if mask & PIXEL_MODE_BIT == 0 {
            return ImagingAttribSnapshot::default();
        }
        let st = &self.compat.imaging;
        ImagingAttribSnapshot {
            saved: Some(Saved {
                caps: st.caps,
                tables: std::array::from_fn(|i| (st.tables[i].scale, st.tables[i].bias)),
                filters: std::array::from_fn(|i| (st.filters[i].border_mode, st.filters[i].border_color, st.filters[i].scale, st.filters[i].bias)),
                post_convolution: st.post_convolution.clone(),
                post_color_matrix: st.post_color_matrix.clone(),
            }),
        }
    }

    /// Restores a snapshot of [`Context::save_imaging_attrib`] (`glPopAttrib`).
    pub fn restore_imaging_attrib(&mut self, snap: ImagingAttribSnapshot) {
        let Some(s) = snap.saved else { return };
        let st = &mut self.compat.imaging;
        st.caps = s.caps;
        for (t, (scale, bias)) in st.tables.iter_mut().zip(s.tables) {
            t.scale = scale;
            t.bias = bias;
        }
        for (f, (mode, color, scale, bias)) in st.filters.iter_mut().zip(s.filters) {
            f.border_mode = mode;
            f.border_color = color;
            f.scale = scale;
            f.bias = bias;
        }
        st.post_convolution = s.post_convolution;
        st.post_color_matrix = s.post_color_matrix;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn caps_are_compat_only() {
        let (mut core, _) = test_context();
        assert_eq!(core.enable(GL_HISTOGRAM).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(core.is_enabled(GL_COLOR_TABLE).unwrap_err().code, GL_INVALID_ENUM);
        let mut c = compat();
        for cap in IMAGING_CAPS {
            assert_eq!(c.is_enabled(cap), Ok(false));
            c.enable(cap).unwrap();
            assert_eq!(c.is_enabled(cap), Ok(true));
            assert_eq!(c.get(cap).unwrap().as_slice(), &[Value::Bool(true)]);
            c.disable(cap).unwrap();
            assert_eq!(c.is_enabled(cap), Ok(false));
        }
    }

    #[test]
    fn post_scale_and_bias() {
        let mut c = compat();
        assert_eq!(c.get(GL_POST_CONVOLUTION_RED_SCALE).unwrap().as_slice(), &[Value::Float(1.0)]);
        assert_eq!(c.get(GL_POST_COLOR_MATRIX_ALPHA_BIAS).unwrap().as_slice(), &[Value::Float(0.0)]);
        c.pixel_transfer(GL_POST_CONVOLUTION_GREEN_SCALE, 2.5).unwrap();
        c.pixel_transfer(GL_POST_CONVOLUTION_ALPHA_BIAS, -0.5).unwrap();
        c.pixel_transfer(GL_POST_COLOR_MATRIX_BLUE_SCALE, 3.0).unwrap();
        c.pixel_transfer(GL_POST_COLOR_MATRIX_RED_BIAS, 0.25).unwrap();
        assert_eq!(c.compat.imaging.post_convolution.scale, [1.0, 2.5, 1.0, 1.0]);
        assert_eq!(c.compat.imaging.post_convolution.bias, [0.0, 0.0, 0.0, -0.5]);
        assert_eq!(c.compat.imaging.post_color_matrix.scale, [1.0, 1.0, 3.0, 1.0]);
        assert_eq!(c.compat.imaging.post_color_matrix.bias, [0.25, 0.0, 0.0, 0.0]);
        assert_eq!(c.get(GL_POST_COLOR_MATRIX_BLUE_SCALE).unwrap().as_slice(), &[Value::Float(3.0)]);
        // Other pnames still go to the pixel transfer state, unknown ones error.
        assert_eq!(c.pixel_transfer(0x1234, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        let (mut core, _) = test_context();
        assert_eq!(core.pixel_transfer(GL_POST_CONVOLUTION_RED_SCALE, 1.0).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(core.get(GL_POST_CONVOLUTION_RED_SCALE).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn attrib_snapshot_restores_pixel_mode_group() {
        let mut c = compat();
        let none = c.save_imaging_attrib(0x2);
        let snap = c.save_imaging_attrib(PIXEL_MODE_BIT);
        c.enable(GL_CONVOLUTION_2D).unwrap();
        c.pixel_transfer(GL_POST_CONVOLUTION_RED_SCALE, 5.0).unwrap();
        c.color_table_parameter("t", GL_COLOR_TABLE, GL_COLOR_TABLE_SCALE, &[2.0, 2.0, 2.0, 2.0]).unwrap();
        c.convolution_parameter("t", GL_CONVOLUTION_2D, GL_CONVOLUTION_BORDER_MODE, &[f64::from(GL_REPLICATE_BORDER)], false, false).unwrap();
        // A snapshot without the bit restores nothing.
        c.restore_imaging_attrib(none);
        assert_eq!(c.is_enabled(GL_CONVOLUTION_2D), Ok(true));
        c.restore_imaging_attrib(snap);
        assert_eq!(c.is_enabled(GL_CONVOLUTION_2D), Ok(false));
        assert_eq!(c.compat.imaging.post_convolution, ScaleBias::default());
        assert_eq!(c.compat.imaging.tables[0].scale, [1.0; 4]);
        assert_eq!(c.compat.imaging.filters[1].border_mode, GL_REDUCE);
    }
}
