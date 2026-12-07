//! The imaging subset's hooks into the pixel paths (TS `imagingActive`, `applyImaging`, `convolvedSize` of
//! `src/gl/compat/cpu-pixel-transfer.ts`, overridden by `GLContextImaging`): the pipeline stages of
//! `src/gl/context-imaging.ts` run on RGBA float groups after the pixel transfer scale / bias / maps.

use super::imaging::cap;
use super::imaging_ops::*;
use crate::Context;

/// RGBA float groups of an image of `width` x `height` (TS `{ data, width, height }`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Groups {
    pub data: Vec<f32>,
    pub width: u32,
    pub height: u32,
}

const IDENTITY: [f64; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

impl Context {
    /// The convolution filter enabled for images of `dims` dimensions, when it has contents (TS
    /// `convolutionFilterFor`; index into `ImagingState::filters`).
    fn convolution_filter_for(&self, dims: u32) -> Option<usize> {
        let i = match dims {
            1 if self.imaging_cap(cap::CONVOLUTION_1D) => 0,
            2 if self.imaging_cap(cap::CONVOLUTION_2D) => 1,
            2 if self.imaging_cap(cap::SEPARABLE_2D) => 2,
            _ => return None,
        };
        let f = &self.compat.imaging.filters[i];
        (f.width > 0 && (dims == 1 || f.height > 0)).then_some(i)
    }

    /// The top of the `GL_COLOR` matrix stack (column-major).
    fn color_matrix_top(&self) -> &[f64; 16] {
        self.compat.ff.color_matrix.top()
    }

    /// The color matrix stage changes groups: a matrix other than the identity, or a post-color-matrix scale / bias.
    fn color_matrix_active(&self) -> bool {
        let st = &self.compat.imaging;
        *self.color_matrix_top() != IDENTITY || st.post_color_matrix.scale.iter().any(|&v| v != 1.0) || st.post_color_matrix.bias.iter().any(|&v| v != 0.0)
    }

    /// Whether the imaging subset changes RGBA groups of images of `dims` dimensions.
    pub(crate) fn imaging_active(&self, dims: u32) -> bool {
        if !self.is_compat() {
            return false;
        }
        if [cap::COLOR_TABLE, cap::POST_CONVOLUTION_COLOR_TABLE, cap::POST_COLOR_MATRIX_COLOR_TABLE, cap::HISTOGRAM, cap::MINMAX].iter().any(|&c| self.imaging_cap(c)) || (dims == 2 && self.imaging_cap(cap::POST_IMAGE_TRANSFORM_COLOR_TABLE)) {
            return true;
        }
        self.convolution_filter_for(dims).is_some() || self.color_matrix_active() || (dims == 2 && self.image_transform_active())
    }

    /// Imaging subset stages (color tables, convolution, color matrix, histogram, minmax) of a `w` x `h` RGBA image;
    /// `None` when a histogram / minmax sink discards it.
    pub(crate) fn apply_imaging(&mut self, px: Vec<f32>, w: u32, h: u32, dims: u32) -> Option<Groups> {
        if !self.is_compat() {
            return Some(Groups { data: px, width: w, height: h });
        }
        let (mut data, mut width, mut height) = (px, w, h);
        if self.imaging_cap(cap::COLOR_TABLE) {
            color_table_lookup(&mut data, &self.compat.imaging.tables[0]);
        }
        if let Some(i) = self.convolution_filter_for(dims) {
            let (d, ow, oh) = convolve(&data, width, height, &self.compat.imaging.filters[i], dims == 1);
            (data, width, height) = (d, ow, oh);
            let pc = &self.compat.imaging.post_convolution;
            scale_bias(&mut data, &pc.scale, &pc.bias);
        }
        if self.imaging_cap(cap::POST_CONVOLUTION_COLOR_TABLE) {
            color_table_lookup(&mut data, &self.compat.imaging.tables[1]);
        }
        if dims == 2 && self.image_transform_active() {
            data = self.image_transform_stage(&data, width, height);
        }
        if dims == 2 && self.imaging_cap(cap::POST_IMAGE_TRANSFORM_COLOR_TABLE) {
            color_table_lookup(&mut data, &self.compat.imaging.tables[3]);
        }
        if self.color_matrix_active() {
            color_matrix(&mut data, self.color_matrix_top());
            let pm = &self.compat.imaging.post_color_matrix;
            scale_bias(&mut data, &pm.scale, &pm.bias);
        }
        if self.imaging_cap(cap::POST_COLOR_MATRIX_COLOR_TABLE) {
            color_table_lookup(&mut data, &self.compat.imaging.tables[2]);
        }
        let st = &mut self.compat.imaging;
        if st.caps[cap::HISTOGRAM] && st.histogram.width > 0 {
            histogram(&data, &mut st.histogram);
            if st.histogram.sink {
                return None;
            }
        }
        if st.caps[cap::MINMAX] {
            minmax(&data, &mut st.minmax);
            if st.minmax.sink {
                return None;
            }
        }
        Some(Groups { data, width, height })
    }

    /// Size of a `width` x `height` image after convolution (REDUCE border mode).
    pub(crate) fn convolved_size(&self, dims: u32, width: u32, height: u32) -> (u32, u32) {
        let Some(i) = self.convolution_filter_for(dims).filter(|_| self.is_compat()) else { return (width, height) };
        let f = &self.compat.imaging.filters[i];
        if f.border_mode != REDUCE {
            return (width, height);
        }
        (width.saturating_sub(f.width.saturating_sub(1)), if dims == 1 { height } else { height.saturating_sub(f.height.saturating_sub(1)) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::test_context_with;
    use crate::enums::*;
    use crate::textures::PixelSrc;
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    #[test]
    fn inactive_by_default_and_with_each_feature() {
        let mut c = compat();
        assert!(!c.imaging_active(2));
        assert_eq!(c.apply_imaging(vec![0.5; 4], 1, 1, 2), Some(Groups { data: vec![0.5; 4], width: 1, height: 1 }));
        c.enable(GL_HISTOGRAM).unwrap();
        assert!(c.imaging_active(2));
        c.disable(GL_HISTOGRAM).unwrap();
        // A convolution filter needs contents.
        c.enable(GL_CONVOLUTION_2D).unwrap();
        assert!(!c.imaging_active(2));
        c.convolution_filter_2d(GL_CONVOLUTION_2D, GL_LUMINANCE, 2, 2, GL_LUMINANCE, GL_FLOAT, PixelSrc::Client(&f32b(&[1.0; 4]))).unwrap();
        assert!(c.imaging_active(2));
        assert!(!c.imaging_active(1));
        c.disable(GL_CONVOLUTION_2D).unwrap();
        // The color matrix (GL_COLOR stack) or post scale / bias.
        assert!(!c.imaging_active(2));
        c.pixel_transfer(GL_POST_COLOR_MATRIX_RED_SCALE, 2.0).unwrap();
        assert!(c.imaging_active(2));
        c.pixel_transfer(GL_POST_COLOR_MATRIX_RED_SCALE, 1.0).unwrap();
        assert!(!c.imaging_active(2));
        c.matrix_mode(GL_COLOR).unwrap();
        c.load_identity().unwrap();
        c.scale("glScalef", 2.0, 1.0, 1.0).unwrap();
        assert!(c.imaging_active(2));
    }

    #[test]
    fn pipeline_order() {
        let mut c = compat();
        // Color table doubling (2 entries: 0 -> 0, 1 -> 0.5): lookup first, then post-convolution scale, then matrix.
        c.color_table(GL_COLOR_TABLE, GL_RGBA, 2, GL_RGBA, GL_FLOAT, PixelSrc::Client(&f32b(&[0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5]))).unwrap();
        c.enable(GL_COLOR_TABLE).unwrap();
        c.pixel_transfer(GL_POST_COLOR_MATRIX_BLUE_BIAS, 0.25).unwrap();
        let g = c.apply_imaging(vec![1.0, 0.0, 0.2, 1.0], 1, 1, 2).unwrap();
        // 0.2 rounds to entry 0 -> 0; then the post color matrix bias on blue.
        assert_eq!(g.data, [0.5, 0.0, 0.25, 0.5]);
        // A sink histogram discards the image after counting.
        c.histogram(GL_HISTOGRAM, 2, GL_RGBA, true).unwrap();
        c.enable(GL_HISTOGRAM).unwrap();
        assert_eq!(c.apply_imaging(vec![1.0; 4], 1, 1, 2), None);
        assert_eq!(c.compat.imaging.histogram.counts[4], 1.0);
        // Non-compat contexts pass through.
        let (mut core, _) = crate::context::test_context();
        assert_eq!(core.apply_imaging(vec![1.0; 4], 1, 1, 2), Some(Groups { data: vec![1.0; 4], width: 1, height: 1 }));
        assert!(!core.imaging_active(2));
    }

    #[test]
    fn convolved_sizes() {
        let mut c = compat();
        assert_eq!(c.convolved_size(2, 8, 6), (8, 6));
        c.convolution_filter_2d(GL_CONVOLUTION_2D, GL_LUMINANCE, 3, 2, GL_LUMINANCE, GL_FLOAT, PixelSrc::Client(&f32b(&[1.0; 6]))).unwrap();
        c.enable(GL_CONVOLUTION_2D).unwrap();
        assert_eq!(c.convolved_size(2, 8, 6), (6, 5));
        assert_eq!(c.convolved_size(3, 8, 6), (8, 6));
        c.convolution_parameter("t", GL_CONVOLUTION_2D, GL_CONVOLUTION_BORDER_MODE, &[f64::from(GL_REPLICATE_BORDER)], false, false).unwrap();
        assert_eq!(c.convolved_size(2, 8, 6), (8, 6));
        // Smaller than the filter: 0.
        c.convolution_parameter("t", GL_CONVOLUTION_2D, GL_CONVOLUTION_BORDER_MODE, &[f64::from(GL_REDUCE)], false, false).unwrap();
        assert_eq!(c.convolved_size(2, 2, 1), (0, 0));
    }
}
