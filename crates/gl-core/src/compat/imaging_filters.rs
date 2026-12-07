//! Convolution filters (`GL_CONVOLUTION_1D`, `GL_CONVOLUTION_2D`, `GL_SEPARABLE_2D`): the definition commands, the
//! copies from the framebuffer, the parameters and the getters. Port of the convolution section of
//! `src/gl/context-imaging.ts`.

use super::imaging_ops::*;
use super::pixel_transfer::js_round;
use crate::enums::*;
use crate::formats::client_image_size;
use crate::textures::{PixelDst, PixelSrc};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

const FILTERS: [GLenum; 3] = [GL_CONVOLUTION_1D, GL_CONVOLUTION_2D, GL_SEPARABLE_2D];

/// Signed integer parameter to color component (GL 4.6 table 2.2 conversion; TS `intToColor`).
fn int_to_color(v: f64) -> f64 {
    ((2.0 * v + 1.0) / 4_294_967_295.0).max(-1.0)
}

/// Color component to signed integer (TS `colorToInt`).
fn color_to_int(v: f64) -> f64 {
    js_round((4_294_967_295.0 * v.clamp(-1.0, 1.0) - 1.0) / 2.0)
}

/// Index into `ImagingState::filters` of an allowed target.
fn filter_index(cmd: &str, target: GLenum, allowed: &[GLenum]) -> GlResult<usize> {
    if allowed.contains(&target) {
        if let Some(i) = FILTERS.iter().position(|&t| t == target) {
            return Ok(i);
        }
    }
    Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:x}")))
}

impl Context {
    /// Filter entries: scaled and biased by the filter's scale / bias (not clamped), reduced to the base format (TS
    /// `filterEntries`).
    fn filter_entries(&self, i: usize, mut groups: Vec<f32>, base: Base) -> Vec<f32> {
        let f = &self.compat.imaging.filters[i];
        scale_bias(&mut groups, &f.scale, &f.bias);
        rebase(&groups, base)
    }

    /// TS `checkFilter`: the filter index and the base format.
    fn check_filter(&self, cmd: &str, target: GLenum, allowed: &[GLenum], internalformat: GLenum, width: i32, height: i32) -> GlResult<(usize, Base)> {
        let i = filter_index(cmd, target, allowed)?;
        let Some((base, _)) = imaging_format(internalformat, true) else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        };
        if width < 0 || width as u32 > MAX_CONVOLUTION_WIDTH || height < 0 || height as u32 > MAX_CONVOLUTION_HEIGHT {
            return Err(GlError::invalid_value(format!("{cmd}: invalid filter size")));
        }
        Ok((i, base))
    }

    fn define_filter(&mut self, i: usize, internalformat: GLenum, base: Base, (width, height): (i32, i32), data: Vec<f32>, column: Option<Vec<f32>>) {
        let f = &mut self.compat.imaging.filters[i];
        f.width = width as u32;
        f.height = height as u32;
        f.internalformat = internalformat;
        f.base = base;
        f.data = data;
        f.column = column;
    }

    /// `glConvolutionFilter1D`.
    pub fn convolution_filter_1d(&mut self, target: GLenum, internalformat: GLenum, width: i32, format: GLenum, type_: GLenum, image: PixelSrc<'_>) -> GlResult<()> {
        let cmd = "glConvolutionFilter1D";
        self.compat_only(cmd)?;
        let (i, base) = self.check_filter(cmd, target, &[GL_CONVOLUTION_1D], internalformat, width, 1)?;
        self.imaging_check_format(cmd, format, type_)?;
        let groups = self.imaging_unpack(cmd, width, 1, format, type_, image)?;
        let data = self.filter_entries(i, groups, base);
        self.define_filter(i, internalformat, base, (width, 1), data, None);
        Ok(())
    }

    /// `glConvolutionFilter2D`.
    #[allow(clippy::too_many_arguments)]
    pub fn convolution_filter_2d(&mut self, target: GLenum, internalformat: GLenum, width: i32, height: i32, format: GLenum, type_: GLenum, image: PixelSrc<'_>) -> GlResult<()> {
        let cmd = "glConvolutionFilter2D";
        self.compat_only(cmd)?;
        let (i, base) = self.check_filter(cmd, target, &[GL_CONVOLUTION_2D], internalformat, width, height)?;
        self.imaging_check_format(cmd, format, type_)?;
        let groups = self.imaging_unpack(cmd, width, height, format, type_, image)?;
        let data = self.filter_entries(i, groups, base);
        self.define_filter(i, internalformat, base, (width, height), data, None);
        Ok(())
    }

    /// `glSeparableFilter2D`.
    #[allow(clippy::too_many_arguments)]
    pub fn separable_filter_2d(&mut self, target: GLenum, internalformat: GLenum, width: i32, height: i32, format: GLenum, type_: GLenum, row: PixelSrc<'_>, column: PixelSrc<'_>) -> GlResult<()> {
        let cmd = "glSeparableFilter2D";
        self.compat_only(cmd)?;
        let (i, base) = self.check_filter(cmd, target, &[GL_SEPARABLE_2D], internalformat, width, height)?;
        self.imaging_check_format(cmd, format, type_)?;
        let r = self.imaging_unpack(cmd, width, 1, format, type_, row)?;
        let c = self.imaging_unpack(cmd, height, 1, format, type_, column)?;
        let (rd, cd) = (self.filter_entries(i, r, base), self.filter_entries(i, c, base));
        self.define_filter(i, internalformat, base, (width, height), rd, Some(cd));
        Ok(())
    }

    /// `glCopyConvolutionFilter1D`: reads the framebuffer (a blocking command).
    pub fn copy_convolution_filter_1d(&mut self, target: GLenum, internalformat: GLenum, x: i32, y: i32, width: i32) -> GlResult<()> {
        let cmd = "glCopyConvolutionFilter1D";
        self.compat_only(cmd)?;
        let (i, base) = self.check_filter(cmd, target, &[GL_CONVOLUTION_1D], internalformat, width, 1)?;
        let Some(groups) = self.read_color_groups(x, y, width, 1, cmd)? else { return Ok(()) };
        let data = self.filter_entries(i, groups, base);
        self.define_filter(i, internalformat, base, (width, 1), data, None);
        Ok(())
    }

    /// `glCopyConvolutionFilter2D`: reads the framebuffer (a blocking command).
    pub fn copy_convolution_filter_2d(&mut self, target: GLenum, internalformat: GLenum, x: i32, y: i32, width: i32, height: i32) -> GlResult<()> {
        let cmd = "glCopyConvolutionFilter2D";
        self.compat_only(cmd)?;
        let (i, base) = self.check_filter(cmd, target, &[GL_CONVOLUTION_2D], internalformat, width, height)?;
        let Some(groups) = self.read_color_groups(x, y, width, height, cmd)? else { return Ok(()) };
        let data = self.filter_entries(i, groups, base);
        self.define_filter(i, internalformat, base, (width, height), data, None);
        Ok(())
    }

    /// Number of values `glConvolutionParameter{fv,iv}` reads for `pname`.
    pub fn convolution_parameter_count(pname: GLenum) -> usize {
        match pname {
            GL_CONVOLUTION_BORDER_COLOR | GL_CONVOLUTION_FILTER_SCALE | GL_CONVOLUTION_FILTER_BIAS => 4,
            _ => 1,
        }
    }

    /// `glConvolutionParameter{f,i,fv,iv}` (`vector`: the `v` forms; `int`: the integer forms).
    pub fn convolution_parameter(&mut self, cmd: &str, target: GLenum, pname: GLenum, params: &[f64], vector: bool, int: bool) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = filter_index(cmd, target, &FILTERS)?;
        let v = |k: usize| params.get(k).copied().unwrap_or(f64::NAN);
        let f = &mut self.compat.imaging.filters[i];
        match pname {
            GL_CONVOLUTION_BORDER_MODE => {
                let m = v(0);
                if ![f64::from(GL_REDUCE), f64::from(GL_CONSTANT_BORDER), f64::from(GL_REPLICATE_BORDER)].contains(&m) {
                    return Err(GlError::invalid_enum(format!("{cmd}: invalid border mode")));
                }
                f.border_mode = m as GLenum;
                return Ok(());
            }
            GL_CONVOLUTION_BORDER_COLOR if vector => {
                f.border_color = std::array::from_fn(|k| if int { int_to_color(v(k)) } else { v(k) });
                return Ok(());
            }
            GL_CONVOLUTION_FILTER_SCALE if vector => {
                f.scale = std::array::from_fn(v);
                return Ok(());
            }
            GL_CONVOLUTION_FILTER_BIAS if vector => {
                f.bias = std::array::from_fn(v);
                return Ok(());
            }
            _ => {}
        }
        Err(GlError::invalid_enum(format!("{cmd}: invalid pname")))
    }

    /// `glGetConvolutionParameter{fv,iv}`.
    pub fn get_convolution_parameter(&mut self, cmd: &str, target: GLenum, pname: GLenum, int: bool) -> GlResult<Vec<f64>> {
        self.compat_only(cmd)?;
        let i = filter_index(cmd, target, &FILTERS)?;
        let f = &self.compat.imaging.filters[i];
        let round = |v: [f64; 4]| -> Vec<f64> { v.iter().map(|&x| if int { js_round(x) } else { x }).collect() };
        Ok(match pname {
            GL_CONVOLUTION_BORDER_MODE => vec![f64::from(f.border_mode)],
            GL_CONVOLUTION_BORDER_COLOR => {
                if int {
                    f.border_color.iter().map(|&x| color_to_int(x)).collect()
                } else {
                    f.border_color.to_vec()
                }
            }
            GL_CONVOLUTION_FILTER_SCALE => round(f.scale),
            GL_CONVOLUTION_FILTER_BIAS => round(f.bias),
            GL_CONVOLUTION_FORMAT => vec![f64::from(f.internalformat)],
            GL_CONVOLUTION_WIDTH => vec![f64::from(f.width)],
            GL_CONVOLUTION_HEIGHT => vec![if target == GL_CONVOLUTION_1D { 1.0 } else { f64::from(f.height) }],
            GL_MAX_CONVOLUTION_WIDTH => vec![f64::from(MAX_CONVOLUTION_WIDTH)],
            GL_MAX_CONVOLUTION_HEIGHT => vec![if target == GL_CONVOLUTION_1D { 1.0 } else { f64::from(MAX_CONVOLUTION_HEIGHT) }],
            _ => return Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
        })
    }

    /// Bytes `glGetConvolutionFilter` writes to client memory (0 for an invalid target / format).
    pub fn convolution_filter_pack_bytes(&self, target: GLenum, format: GLenum, type_: GLenum) -> usize {
        match filter_index("", target, &[GL_CONVOLUTION_1D, GL_CONVOLUTION_2D]) {
            Ok(i) => {
                let f = &self.compat.imaging.filters[i];
                self.imaging_pack_bytes(f.width, if target == GL_CONVOLUTION_1D { 1 } else { f.height }, format, type_)
            }
            Err(_) => 0,
        }
    }

    /// `glGetConvolutionFilter` and, with `buf_size`, `glGetnConvolutionFilter`.
    pub fn get_convolution_filter(&mut self, cmd: &str, target: GLenum, format: GLenum, type_: GLenum, buf_size: Option<i32>, image: PixelDst<'_>) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = filter_index(cmd, target, &[GL_CONVOLUTION_1D, GL_CONVOLUTION_2D])?;
        self.imaging_check_format(cmd, format, type_)?;
        let f = &self.compat.imaging.filters[i];
        let h = if target == GL_CONVOLUTION_1D { 1 } else { f.height };
        let groups = return_groups(&f.data, f.base);
        let w = f.width;
        self.imaging_pack(cmd, &groups, w, if w > 0 { h } else { 0 }, format, type_, image, buf_size)
    }

    /// Bytes `glGetSeparableFilter` writes to the row and column memory (0 for an invalid target / format).
    pub fn separable_filter_pack_bytes(&self, target: GLenum, format: GLenum, type_: GLenum) -> (usize, usize) {
        match filter_index("", target, &[GL_SEPARABLE_2D]) {
            Ok(i) => {
                let f = &self.compat.imaging.filters[i];
                (self.imaging_pack_bytes(f.width, 1, format, type_), self.imaging_pack_bytes(f.height, 1, format, type_))
            }
            Err(_) => (0, 0),
        }
    }

    /// `glGetSeparableFilter` and, with the buffer sizes, `glGetnSeparableFilter` (the span argument is unused).
    #[allow(clippy::too_many_arguments)]
    pub fn get_separable_filter(
        &mut self,
        cmd: &str,
        target: GLenum,
        format: GLenum,
        type_: GLenum,
        sizes: Option<(i32, i32)>,
        row: PixelDst<'_>,
        column: PixelDst<'_>,
    ) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = filter_index(cmd, target, &[GL_SEPARABLE_2D])?;
        self.imaging_check_format(cmd, format, type_)?;
        let f = &self.compat.imaging.filters[i];
        let (w, h, base) = (f.width, f.height, f.base);
        let (rg, cg) = (return_groups(&f.data, base), return_groups(f.column.as_deref().unwrap_or(&[]), base));
        // Both images must fit before either is written.
        if let Some((rb, cb)) = sizes {
            if !self.has_pack_buffer() {
                let store = self.read_store();
                let need = |n: u32| client_image_size(n, 1, 1, format, type_, &store).unwrap_or(u64::MAX);
                if need(w) > rb.max(0) as u64 || need(h) > cb.max(0) as u64 {
                    return Err(GlError::invalid_operation(format!("{cmd}: bufSize too small")));
                }
            }
        }
        self.imaging_pack(cmd, &rg, w, u32::from(w > 0), format, type_, row, None)?;
        self.imaging_pack(cmd, &cg, h, u32::from(h > 0), format, type_, column, None)
    }
}
