//! Programmable sample locations (ARB_sample_locations, NV_sample_locations).
//!
//! Every framebuffer, the default one included, has a table of sample locations
//! ([`TABLE_SIZE`] entries, initially the pixel center) and two switches: programmable locations and the
//! per-pixel grid. The grid is one pixel (`GL_SAMPLE_LOCATION_PIXEL_GRID_WIDTH / HEIGHT` are 1), so the second
//! switch is stored and has no further effect. A multisample framebuffer object with programmable locations is
//! rendered as an emulated one (`draw/ms_emulation.rs`): each sample's pass moves its viewport to the table's
//! location, which WebGPU's native 4x pattern cannot do. The default framebuffer keeps the switches and the table,
//! but the window system's samples are rasterized at the standard pattern.

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_SAMPLE_LOCATION_SUBPIXEL_BITS_ARB`: locations are rounded to 1/16 pixel.
pub const SUBPIXEL_BITS: u32 = 4;
/// `GL_SAMPLE_LOCATION_PIXEL_GRID_WIDTH_ARB` and `_HEIGHT_ARB`.
pub const PIXEL_GRID: u32 = 1;
/// `GL_PROGRAMMABLE_SAMPLE_LOCATION_TABLE_SIZE_ARB`: one entry for each sample of the largest sample count.
pub const TABLE_SIZE: u32 = 32;
/// `GL_PIXELS_PER_SAMPLE_PATTERN_X_AMD` and `_Y_AMD`: the locations are one table for every pixel, so the pattern is one
/// pixel (AMD_framebuffer_sample_positions); `GL_ALL_PIXELS_AMD` is then the only other `pixelindex`.
pub const PATTERN_PIXELS: u32 = 1;
/// `GL_SUBSAMPLE_DISTANCE_AMD`: the step the locations are rounded to.
pub const SUBSAMPLE_DISTANCE: f32 = 1.0 / 16.0;

/// The sample location state of a framebuffer.
#[derive(Clone, Debug, Default)]
pub struct SampleLocations {
    /// `GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB`.
    pub(crate) programmable: bool,
    /// `GL_FRAMEBUFFER_SAMPLE_LOCATION_PIXEL_GRID_ARB`.
    pub(crate) grid: bool,
    /// Set through the AMD commands: `glGetMultisamplefv(GL_SAMPLE_POSITION)` then reports the table.
    pub(crate) amd: bool,
    /// The locations written so far (the rest of the table is the pixel center).
    table: Vec<[f32; 2]>,
}

impl SampleLocations {
    /// The location of table entry `index`.
    pub(crate) fn location(&self, index: u32) -> [f32; 2] {
        self.table.get(index as usize).copied().unwrap_or([0.5, 0.5])
    }

    /// Every entry back to the pixel center.
    pub(crate) fn reset(&mut self) {
        self.table.clear();
    }

    /// Writes `values` (x, y pairs) from entry `start`, rounded to the subpixel precision.
    pub(crate) fn write(&mut self, start: u32, values: &[f32]) {
        let end = start as usize + values.len() / 2;
        if self.table.len() < end {
            self.table.resize(end, [0.5, 0.5]);
        }
        let round = |v: f32| (v.clamp(0.0, 1.0) * 16.0).round() / 16.0;
        for (slot, p) in self.table[start as usize..end].iter_mut().zip(values.chunks_exact(2)) {
            *slot = [round(p[0]), round(p[1])];
        }
    }
}

impl Context {
    fn sample_locations_of(&mut self, fb: u32, start: u32, count: i32, values: Option<&[f32]>, cmd: &str) -> GlResult<()> {
        if count < 0 || u64::from(start) + count as u64 > u64::from(TABLE_SIZE) {
            return Err(GlError::invalid_value(format!("{cmd}: start + count exceeds GL_PROGRAMMABLE_SAMPLE_LOCATION_TABLE_SIZE")));
        }
        let Some(values) = values else { return Ok(()) };
        let f = self.framebuffers.get_mut(fb).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))?;
        f.sample_locations.write(start, &values[..(count as usize * 2).min(values.len())]);
        Ok(())
    }

    /// `glFramebufferSampleLocationsfvARB` (`values`: `2 * count` floats, `None` for a null pointer).
    pub fn framebuffer_sample_locations(&mut self, target: GLenum, start: u32, count: i32, values: Option<&[f32]>) -> GlResult<()> {
        let cmd = "glFramebufferSampleLocationsfvARB";
        let fb = self.fb_of_target(target, cmd)?;
        self.sample_locations_of(fb, start, count, values, cmd)
    }

    /// `glFramebufferSamplePositionsfvAMD` (`values`: `2 * numsamples` floats, `None`: the default locations).
    pub fn framebuffer_sample_positions_amd(&mut self, target: GLenum, numsamples: u32, pixelindex: u32, values: Option<&[f32]>) -> GlResult<()> {
        let fb = self.fb_of_target(target, "glFramebufferSamplePositionsfvAMD")?;
        self.sample_positions_amd_set(fb, numsamples, pixelindex, values, "glFramebufferSamplePositionsfvAMD")
    }

    /// `glNamedFramebufferSamplePositionsfvAMD`.
    pub fn named_framebuffer_sample_positions_amd(&mut self, framebuffer: u32, numsamples: u32, pixelindex: u32, values: Option<&[f32]>) -> GlResult<()> {
        let fb = self.fb_of_name(framebuffer, "glNamedFramebufferSamplePositionsfvAMD")?;
        self.sample_positions_amd_set(fb, numsamples, pixelindex, values, "glNamedFramebufferSamplePositionsfvAMD")
    }

    /// `glGetFramebufferParameterfvAMD` / `glGetNamedFramebufferParameterfvAMD`: the `2 * numsamples` locations of pixel
    /// `pixelindex` (the pattern is one pixel: every index selects them).
    pub fn framebuffer_sample_positions_amd_get(&mut self, fb: u32, pname: GLenum, numsamples: u32, pixelindex: u32, cmd: &str) -> GlResult<Vec<f32>> {
        if pname != GL_SAMPLE_POSITION {
            return Err(GlError::invalid_enum(format!("{cmd}: pname must be GL_SAMPLE_POSITION")));
        }
        self.sample_positions_amd_check(fb, numsamples, pixelindex, cmd)?;
        let s = self.framebuffers.get(fb).map(|f| f.sample_locations.clone()).unwrap_or_default();
        Ok((0..numsamples).flat_map(|i| s.location(i)).collect())
    }

    /// `glGetFramebufferParameterfvAMD`: the locations of `target`'s framebuffer.
    pub fn framebuffer_sample_positions_amd_of_target(&mut self, target: GLenum, pname: GLenum, numsamples: u32, pixelindex: u32) -> GlResult<Vec<f32>> {
        let fb = self.fb_of_target(target, "glGetFramebufferParameterfvAMD")?;
        self.framebuffer_sample_positions_amd_get(fb, pname, numsamples, pixelindex, "glGetFramebufferParameterfvAMD")
    }

    /// `glGetNamedFramebufferParameterfvAMD`.
    pub fn framebuffer_sample_positions_amd_of_name(&mut self, framebuffer: u32, pname: GLenum, numsamples: u32, pixelindex: u32) -> GlResult<Vec<f32>> {
        let fb = self.fb_of_name(framebuffer, "glGetNamedFramebufferParameterfvAMD")?;
        self.framebuffer_sample_positions_amd_get(fb, pname, numsamples, pixelindex, "glGetNamedFramebufferParameterfvAMD")
    }

    /// `GL_SAMPLES` of framebuffer `fb`: 0 for a single-sample one.
    fn gl_samples_of(&self, fb: u32) -> u32 {
        match self.fb_sample_info(fb) {
            (n, true) => n,
            _ => 0,
        }
    }

    /// The checks shared by the AMD sample position commands: the sample count and the pattern pixel.
    fn sample_positions_amd_check(&self, fb: u32, numsamples: u32, pixelindex: u32, cmd: &str) -> GlResult<()> {
        if numsamples > self.gl_samples_of(fb) {
            return Err(GlError::invalid_value(format!("{cmd}: numsamples is greater than SAMPLES")));
        }
        if pixelindex != GL_ALL_PIXELS_AMD && pixelindex >= PATTERN_PIXELS {
            return Err(GlError::invalid_value(format!("{cmd}: pixelindex is not inside the sample pattern")));
        }
        Ok(())
    }

    fn sample_positions_amd_set(&mut self, fb: u32, numsamples: u32, pixelindex: u32, values: Option<&[f32]>, cmd: &str) -> GlResult<()> {
        if fb == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: the default framebuffer")));
        }
        if self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_operation(format!("{cmd}: the framebuffer is incomplete")));
        }
        self.sample_positions_amd_check(fb, numsamples, pixelindex, cmd)?;
        let f = self.framebuffers.get_mut(fb).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))?;
        f.sample_locations.programmable = true;
        f.sample_locations.amd = true;
        match values {
            Some(v) => f.sample_locations.write(0, &v[..(numsamples as usize * 2).min(v.len())]),
            None => f.sample_locations.reset(),
        }
        Ok(())
    }

    /// `glSetMultisamplefvAMD` (AMD_sample_positions): the location of sample `index` of the bound draw framebuffer
    /// (`val` `None`: every location back to the default).
    pub fn set_multisample_amd(&mut self, pname: GLenum, index: u32, val: Option<[f32; 2]>) -> GlResult<()> {
        let cmd = "glSetMultisamplefvAMD";
        if pname != GL_SAMPLE_POSITION {
            return Err(GlError::invalid_enum(format!("{cmd}: pname must be GL_SAMPLE_POSITION")));
        }
        let fb = self.framebuffers.draw;
        if fb == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: the default framebuffer")));
        }
        if self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_operation(format!("{cmd}: the framebuffer is incomplete")));
        }
        if index >= self.gl_samples_of(fb) {
            return Err(GlError::invalid_value(format!("{cmd}: index is not less than SAMPLES")));
        }
        let f = self.framebuffers.get_mut(fb).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))?;
        f.sample_locations.amd = true;
        match val {
            Some(v) => {
                f.sample_locations.programmable = true;
                f.sample_locations.write(index, &v);
            }
            None => f.sample_locations.reset(),
        }
        Ok(())
    }

    /// `glNamedFramebufferSampleLocationsfvARB`.
    pub fn named_framebuffer_sample_locations(&mut self, framebuffer: u32, start: u32, count: i32, values: Option<&[f32]>) -> GlResult<()> {
        let cmd = "glNamedFramebufferSampleLocationsfvARB";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.sample_locations_of(fb, start, count, values, cmd)
    }

    /// `GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB` of `glGetMultisamplefv`: entry `index` of the draw framebuffer's table.
    pub(crate) fn programmable_sample_location(&self, index: u32) -> GlResult<[f32; 2]> {
        if index >= TABLE_SIZE {
            return Err(GlError::invalid_value("glGetMultisamplefv: index must be less than GL_PROGRAMMABLE_SAMPLE_LOCATION_TABLE_SIZE"));
        }
        Ok(self.framebuffers.get(self.framebuffers.draw).map_or([0.5, 0.5], |f| f.sample_locations.location(index)))
    }

    /// Where sample `index` of an emulated draw into framebuffer `fb` is taken: its table entry when the
    /// framebuffer object has programmable locations.
    pub(crate) fn emulated_sample_location(&self, fb: u32, index: u32) -> Option<[f32; 2]> {
        if fb == 0 {
            return None;
        }
        let s = &self.framebuffers.get(fb)?.sample_locations;
        s.programmable.then(|| s.location(index))
    }

    /// Whether a framebuffer object has programmable sample locations (it is then rendered per sample).
    pub(crate) fn has_programmable_locations(&self, fb: u32) -> bool {
        fb != 0 && self.framebuffers.get(fb).is_some_and(|f| f.sample_locations.programmable)
    }

    /// The values of `GL_SAMPLE_LOCATION_SUBPIXEL_BITS_ARB`, `GL_SAMPLE_LOCATION_PIXEL_GRID_WIDTH_ARB` and
    /// `_HEIGHT_ARB` for the draw framebuffer: zero while it is incomplete.
    pub(crate) fn sample_location_limit(&self, pname: GLenum) -> u32 {
        if self.framebuffer_status(self.framebuffers.draw) != GL_FRAMEBUFFER_COMPLETE {
            return 0;
        }
        if pname == GL_SAMPLE_LOCATION_SUBPIXEL_BITS_ARB {
            SUBPIXEL_BITS
        } else {
            PIXEL_GRID
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locations_round_to_sixteenths_and_default_to_the_center() {
        let mut s = SampleLocations::default();
        assert_eq!(s.location(7), [0.5, 0.5]);
        s.write(2, &[0.26, 0.74, 1.5, -1.0]);
        assert_eq!(s.location(2), [0.25, 0.75]);
        assert_eq!(s.location(3), [1.0, 0.0]);
        assert_eq!(s.location(1), [0.5, 0.5], "entries below start keep the center");
    }

    #[test]
    fn programmable_flag_splits_a_multisample_fbo_into_per_sample_passes() {
        let (mut c, _) = crate::context::test_context();
        let rb = c.gen_renderbuffers(1).unwrap()[0];
        c.bind_renderbuffer(GL_RENDERBUFFER, rb).unwrap();
        c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4, "t").unwrap();
        let f = c.gen_framebuffers(1).unwrap()[0];
        c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
        c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb).unwrap();
        assert_eq!(c.fb_ms_emu(f), 0);
        c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB, 1).unwrap();
        assert_eq!(c.fb_ms_emu(f), 4);
        c.framebuffer_sample_locations(GL_FRAMEBUFFER, 2, 1, Some(&[0.25, 0.75])).unwrap();
        assert_eq!(c.emulated_sample_location(f, 2), Some([0.25, 0.75]));
        assert_eq!(c.emulated_sample_location(f, 1), Some([0.5, 0.5]));
    }
}
