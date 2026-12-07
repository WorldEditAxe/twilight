//! Histogram and minmax: `glHistogram`, `glMinmax`, the resets, the getters and the parameters. Port of the
//! histogram / minmax section of `src/gl/context-imaging.ts`.

use super::imaging_ops::*;
use crate::enums::*;
use crate::textures::PixelDst;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The largest value of integer `type_`, as a divisor that makes the normalized packing of a histogram count store the
/// count itself (`glGetHistogram` returns counts, not color values; TS `countScale`).
fn count_scale(type_: GLenum) -> f64 {
    match type_ {
        GL_UNSIGNED_BYTE => 255.0,
        GL_BYTE => 127.0,
        GL_UNSIGNED_SHORT => 65535.0,
        GL_SHORT => 32767.0,
        GL_UNSIGNED_INT => 4_294_967_295.0,
        GL_INT => 2_147_483_647.0,
        _ => 1.0,
    }
}

impl Context {
    /// `glHistogram`.
    pub fn histogram(&mut self, target: GLenum, width: i32, internalformat: GLenum, sink: bool) -> GlResult<()> {
        let cmd = "glHistogram";
        self.compat_only(cmd)?;
        if target != GL_HISTOGRAM && target != GL_PROXY_HISTOGRAM {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if width < 0 || (width != 0 && width & (width - 1) != 0) {
            return Err(GlError::invalid_value(format!("{cmd}: width must be 0 or a power of two")));
        }
        let Some((base, _)) = imaging_format(internalformat, false) else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        };
        let st = &mut self.compat.imaging;
        let h = if target == GL_HISTOGRAM { &mut st.histogram } else { &mut st.proxy_histogram };
        if width as u32 > MAX_HISTOGRAM_WIDTH {
            if target == GL_PROXY_HISTOGRAM {
                *h = Histogram { internalformat: 0, ..Histogram::default() };
                return Ok(());
            }
            return Err(GlError { code: GL_TABLE_TOO_LARGE, message: format!("{cmd}: histogram too large").into() });
        }
        *h = Histogram { width: width as u32, internalformat, base, sink, counts: vec![0.0; width as usize * 4] };
        Ok(())
    }

    /// `glResetHistogram`.
    pub fn reset_histogram(&mut self, target: GLenum) -> GlResult<()> {
        self.compat_only("glResetHistogram")?;
        if target != GL_HISTOGRAM {
            return Err(GlError::invalid_enum("glResetHistogram: invalid target"));
        }
        self.compat.imaging.histogram.counts.fill(0.0);
        Ok(())
    }

    /// Bytes `glGetHistogram` writes to client memory (0 for an invalid target / format).
    pub fn histogram_pack_bytes(&self, target: GLenum, format: GLenum, type_: GLenum) -> usize {
        if target != GL_HISTOGRAM {
            return 0;
        }
        self.imaging_pack_bytes(self.compat.imaging.histogram.width, 1, format, type_)
    }

    /// `glGetHistogram` and, with `buf_size`, `glGetnHistogram`.
    pub fn get_histogram(&mut self, cmd: &str, target: GLenum, reset: bool, format: GLenum, type_: GLenum, buf_size: Option<i32>, values: PixelDst<'_>) -> GlResult<()> {
        self.compat_only(cmd)?;
        if target != GL_HISTOGRAM {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        self.imaging_check_format(cmd, format, type_)?;
        let h = &self.compat.imaging.histogram;
        // Counts are returned as they are: integer types store the count (the packing normalizes by their maximum).
        let norm = count_scale(type_);
        let groups: Vec<f32> = histogram_groups(h).iter().map(|&c| (c / norm) as f32).collect();
        let w = h.width;
        self.imaging_pack(cmd, &groups, w, u32::from(w > 0), format, type_, values, buf_size)?;
        if reset {
            self.compat.imaging.histogram.counts.fill(0.0);
        }
        Ok(())
    }

    /// `glGetHistogramParameter{fv,iv}`.
    pub fn get_histogram_parameter(&mut self, cmd: &str, target: GLenum, pname: GLenum) -> GlResult<i64> {
        self.compat_only(cmd)?;
        if target != GL_HISTOGRAM && target != GL_PROXY_HISTOGRAM {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let st = &self.compat.imaging;
        let h = if target == GL_HISTOGRAM { &st.histogram } else { &st.proxy_histogram };
        let sizes = component_sizes(h.internalformat);
        match pname {
            GL_HISTOGRAM_WIDTH => Ok(i64::from(h.width)),
            GL_HISTOGRAM_FORMAT => Ok(i64::from(h.internalformat)),
            GL_HISTOGRAM_RED_SIZE | GL_HISTOGRAM_GREEN_SIZE | GL_HISTOGRAM_BLUE_SIZE | GL_HISTOGRAM_ALPHA_SIZE | GL_HISTOGRAM_LUMINANCE_SIZE => {
                Ok(if h.width > 0 { i64::from(sizes[(pname - GL_HISTOGRAM_RED_SIZE) as usize]) } else { 0 })
            }
            GL_HISTOGRAM_SINK => Ok(i64::from(h.sink)),
            _ => Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
        }
    }

    /// `glMinmax`.
    pub fn minmax(&mut self, target: GLenum, internalformat: GLenum, sink: bool) -> GlResult<()> {
        let cmd = "glMinmax";
        self.compat_only(cmd)?;
        if target != GL_MINMAX {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let Some((base, _)) = imaging_format(internalformat, false) else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        };
        let m = &mut self.compat.imaging.minmax;
        m.internalformat = internalformat;
        m.base = base;
        m.sink = sink;
        m.reset();
        Ok(())
    }

    /// `glResetMinmax`.
    pub fn reset_minmax(&mut self, target: GLenum) -> GlResult<()> {
        self.compat_only("glResetMinmax")?;
        if target != GL_MINMAX {
            return Err(GlError::invalid_enum("glResetMinmax: invalid target"));
        }
        self.compat.imaging.minmax.reset();
        Ok(())
    }

    /// Bytes `glGetMinmax` writes to client memory (two groups; 0 for an invalid target / format).
    pub fn minmax_pack_bytes(&self, target: GLenum, format: GLenum, type_: GLenum) -> usize {
        if target != GL_MINMAX {
            return 0;
        }
        self.imaging_pack_bytes(2, 1, format, type_)
    }

    /// `glGetMinmax` and, with `buf_size`, `glGetnMinmax`.
    pub fn get_minmax(&mut self, cmd: &str, target: GLenum, reset: bool, format: GLenum, type_: GLenum, buf_size: Option<i32>, values: PixelDst<'_>) -> GlResult<()> {
        self.compat_only(cmd)?;
        if target != GL_MINMAX {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        self.imaging_check_format(cmd, format, type_)?;
        // Never-updated values read as the extreme representable values.
        let g: Vec<f32> = minmax_groups(&self.compat.imaging.minmax)
            .iter()
            .map(|&v| if v == f32::INFINITY { f32::MAX } else if v == f32::NEG_INFINITY { f32::MIN } else { v })
            .collect();
        self.imaging_pack(cmd, &g, 2, 1, format, type_, values, buf_size)?;
        if reset {
            self.compat.imaging.minmax.reset();
        }
        Ok(())
    }

    /// `glGetMinmaxParameter{fv,iv}`.
    pub fn get_minmax_parameter(&mut self, cmd: &str, target: GLenum, pname: GLenum) -> GlResult<i64> {
        self.compat_only(cmd)?;
        if target != GL_MINMAX {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let m = &self.compat.imaging.minmax;
        match pname {
            GL_MINMAX_FORMAT => Ok(i64::from(m.internalformat)),
            GL_MINMAX_SINK => Ok(i64::from(m.sink)),
            _ => Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
        }
    }
}
