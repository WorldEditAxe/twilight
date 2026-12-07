//! Viewports, scissor rectangles, depth ranges, NV_viewport_swizzle, window rectangles and depth bounds. Port of
//! `src/gl/state/viewport.ts`.

use super::MAX_VIEWPORTS;
use crate::enums::*;
use crate::types::*;
use crate::{Context, GlError, GlResult};

/// GL_MAX_WINDOW_RECTANGLES_EXT.
pub(crate) const MAX_WINDOW_RECTANGLES: usize = 8;

const IDENTITY_SWIZZLE: [GLenum; 4] =
    [GL_VIEWPORT_SWIZZLE_POSITIVE_X_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Y_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Z_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_W_NV];

/// The indexed viewport state (ARB_viewport_array). Index 0 is mirrored in `State::viewport` / `State::scissor` and
/// `depth_range` (the state draws use).
#[derive(Clone, Debug)]
pub(crate) struct Viewports {
    /// x, y, width, height (single precision, as specified).
    pub viewports: [[f32; 4]; MAX_VIEWPORTS],
    pub scissors: [[i32; 4]; MAX_VIEWPORTS],
    /// near, far (single precision, clamped to [0, 1]).
    pub depth_ranges: [[f32; 2]; MAX_VIEWPORTS],
    /// GL_SCISSOR_TEST per viewport (glEnablei); the GL_SCISSOR_TEST capability holds viewport 0's.
    pub scissor_tests: [bool; MAX_VIEWPORTS],
    /// NV_viewport_swizzle: GL_VIEWPORT_SWIZZLE_*_NV of x, y, z, w per viewport.
    pub swizzles: [[GLenum; 4]; MAX_VIEWPORTS],
    /// The depth range draws use (mirror of `depth_ranges[0]`, or of the selected viewport).
    pub depth_range: [f32; 2],
    /// The viewport index being rendered by a multi-viewport draw (its scissor test applies).
    #[allow(dead_code)] // (the draw path)
    pub scissor_viewport: Option<usize>,
    /// EXT_window_rectangles: GL_WINDOW_RECTANGLE_MODE_EXT and the rectangles (x, y, width, height).
    pub window_rect_mode: GLenum,
    pub window_rects: Vec<[i32; 4]>,
    /// EXT_depth_bounds_test: GL_DEPTH_BOUNDS_EXT (zmin, zmax).
    pub depth_bounds: [f64; 2],
}

impl Viewports {
    /// Every viewport and scissor rectangle starts as the window size (GL 4.6 sections 13.6.1, 14.9.2).
    pub fn new(w: i32, h: i32) -> Self {
        Viewports {
            viewports: [[0.0, 0.0, w as f32, h as f32]; MAX_VIEWPORTS],
            scissors: [[0, 0, w, h]; MAX_VIEWPORTS],
            depth_ranges: [[0.0, 1.0]; MAX_VIEWPORTS],
            scissor_tests: [false; MAX_VIEWPORTS],
            swizzles: [IDENTITY_SWIZZLE; MAX_VIEWPORTS],
            depth_range: [0.0, 1.0],
            scissor_viewport: None,
            window_rect_mode: GL_EXCLUSIVE_EXT,
            window_rects: Vec::new(),
            depth_bounds: [0.0, 1.0],
        }
    }
}

fn check_index(index: GLuint, cmd: &str) -> GlResult<usize> {
    let i = index as usize;
    if i >= MAX_VIEWPORTS {
        return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
    }
    Ok(i)
}

fn check_range(first: GLuint, count: GLsizei, cmd: &str) -> GlResult<(usize, usize)> {
    if count < 0 || first as usize + count as usize > MAX_VIEWPORTS {
        return Err(GlError::invalid_value(format!("{cmd}: invalid range")));
    }
    Ok((first as usize, count as usize))
}

impl Context {
    /// Viewport / scissor / depth range state of viewport `index` becomes the state used by draws (gl_ViewportIndex
    /// emulation) (TS `selectViewport`).
    #[allow(dead_code)] // (the draw path)
    pub(crate) fn select_viewport(&mut self, index: usize) {
        let s = &mut self.state;
        s.viewport = s.vp.viewports[index];
        s.scissor = s.vp.scissors[index];
        s.vp.depth_range = s.vp.depth_ranges[index];
        let on = s.vp.scissor_tests[index];
        s.set_cap(GL_SCISSOR_TEST, on);
    }

    /// `glViewport`: every viewport (ARB_viewport_array).
    pub fn viewport(&mut self, x: f32, y: f32, w: f32, h: f32) -> GlResult<()> {
        // Every viewport receives the same clamped value; validate and consult provider limits once.
        self.viewport_indexed(0, x, y, w, h)?;
        self.state.vp.viewports.fill(self.state.viewport);
        Ok(())
    }

    /// `glViewportIndexedf`.
    pub fn viewport_indexed(&mut self, index: GLuint, x: f32, y: f32, w: f32, h: f32) -> GlResult<()> {
        let i = check_index(index, "glViewportIndexed")?;
        if w < 0.0 || h < 0.0 {
            return Err(GlError::invalid_value("glViewport: negative size"));
        }
        // Floating-point viewports, the origin clamped to GL_VIEWPORT_BOUNDS_RANGE (GL 4.6 section 13.6.1); sizes clamp
        // to GL_MAX_VIEWPORT_DIMS. Values are stored as specified (queries return them unchanged).
        let max = self.adapter.limits().max_texture_dimension_2d as f32;
        // (Native ES contexts advertise OES_viewport_array, which clamps like GL.)
        // ES 3.x (WebGL-style) has no VIEWPORT_BOUNDS_RANGE: the origin is stored as given; native ES advertises
        // OES_viewport_array, which clamps it like GL.
        let unclamped = self.is_es() && !self.is_native_es();
        let clamp_b = |a: f32| if unclamped { a } else { a.max(-2.0 * max).min(2.0 * max - 1.0) };
        let v = [clamp_b(x), clamp_b(y), w.min(max), h.min(max)];
        self.state.vp.viewports[i] = v;
        if i == 0 {
            self.state.viewport = v;
        }
        Ok(())
    }

    /// `glViewportArrayv` (`v`: 4 floats per viewport).
    pub fn viewport_array(&mut self, first: GLuint, count: GLsizei, v: &[f32]) -> GlResult<()> {
        let (first, count) = check_range(first, count, "glViewportArrayv")?;
        if v.len() < count * 4 {
            return Ok(()); // (a null pointer: nothing to read)
        }
        for k in 0..count {
            let r = &v[k * 4..k * 4 + 4];
            self.viewport_indexed((first + k) as GLuint, r[0], r[1], r[2], r[3])?;
        }
        Ok(())
    }

    /// `glViewportSwizzleNV`.
    pub fn viewport_swizzle(&mut self, index: GLuint, x: GLenum, y: GLenum, z: GLenum, w: GLenum) -> GlResult<()> {
        let i = check_index(index, "glViewportSwizzleNV")?;
        if ![x, y, z, w].iter().all(|s| (GL_VIEWPORT_SWIZZLE_POSITIVE_X_NV..=GL_VIEWPORT_SWIZZLE_NEGATIVE_W_NV).contains(s)) {
            return Err(GlError::invalid_enum("glViewportSwizzleNV: invalid swizzle"));
        }
        self.state.vp.swizzles[i] = [x, y, z, w];
        Ok(())
    }

    /// Header word of the swizzle of viewport `v` (3 bits per component: source * 2 + negate; 0: identity)
    /// (TS `viewportSwizzleBits`).
    #[allow(dead_code)] // (the draw path)
    pub(crate) fn viewport_swizzle_bits(&self, v: usize) -> u32 {
        let Some(s) = self.state.vp.swizzles.get(v) else { return 0 };
        if *s == IDENTITY_SWIZZLE {
            return 0;
        }
        s.iter().enumerate().fold(0, |acc, (k, e)| acc | ((e - GL_VIEWPORT_SWIZZLE_POSITIVE_X_NV) << (3 * k))) | (1 << 12)
    }

    /// `glScissor`: every scissor rectangle.
    pub fn scissor(&mut self, x: GLint, y: GLint, w: GLsizei, h: GLsizei) -> GlResult<()> {
        if w < 0 || h < 0 {
            return Err(GlError::invalid_value("glScissor: negative size"));
        }
        self.state.scissor = [x, y, w, h];
        self.state.vp.scissors.fill(self.state.scissor);
        Ok(())
    }

    /// `glScissorIndexed`.
    pub fn scissor_indexed(&mut self, index: GLuint, x: GLint, y: GLint, w: GLsizei, h: GLsizei) -> GlResult<()> {
        let i = check_index(index, "glScissorIndexed")?;
        if w < 0 || h < 0 {
            return Err(GlError::invalid_value("glScissor: negative size"));
        }
        self.state.vp.scissors[i] = [x, y, w, h];
        if i == 0 {
            self.state.scissor = [x, y, w, h];
        }
        Ok(())
    }

    /// `glScissorArrayv` (`v`: 4 ints per rectangle).
    pub fn scissor_array(&mut self, first: GLuint, count: GLsizei, v: &[i32]) -> GlResult<()> {
        let (first, count) = check_range(first, count, "glScissorArrayv")?;
        if v.len() < count * 4 {
            return Ok(()); // (a null pointer: nothing to read)
        }
        for k in 0..count {
            let r = &v[k * 4..k * 4 + 4];
            self.scissor_indexed((first + k) as GLuint, r[0], r[1], r[2], r[3])?;
        }
        Ok(())
    }

    /// `glDepthRange` / `glDepthRangef`: every viewport.
    pub fn depth_range(&mut self, n: f64, f: f64) {
        for i in 0..MAX_VIEWPORTS {
            self.set_depth_range(i, n, f);
        }
    }

    fn set_depth_range(&mut self, i: usize, n: f64, f: f64) {
        // Stored with single precision, as Mesa does (glGetDoublei_v returns the float value).
        let c = |v: f64| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) as f32 };
        let v = [c(n), c(f)];
        self.state.vp.depth_ranges[i] = v;
        if i == 0 {
            self.state.vp.depth_range = v;
        }
    }

    /// `glDepthRangeIndexed` (+ glDepthRangeIndexedfOES).
    pub fn depth_range_indexed(&mut self, index: GLuint, n: f64, f: f64) -> GlResult<()> {
        let i = check_index(index, "glDepthRangeIndexed")?;
        self.set_depth_range(i, n, f);
        Ok(())
    }

    /// `glDepthRangeArrayv` (+ glDepthRangeArrayfvOES) (`v`: 2 values per viewport).
    pub fn depth_range_array(&mut self, first: GLuint, count: GLsizei, v: &[f64]) -> GlResult<()> {
        let (first, count) = check_range(first, count, "glDepthRangeArrayv")?;
        if v.len() < count * 2 {
            return Ok(()); // (a null pointer: nothing to read)
        }
        for k in 0..count {
            self.set_depth_range(first + k, v[k * 2], v[k * 2 + 1]);
        }
        Ok(())
    }

    /// `glWindowRectanglesEXT` (`b`: 4 ints per rectangle).
    pub fn window_rectangles(&mut self, mode: GLenum, count: GLsizei, b: &[i32]) -> GlResult<()> {
        let cmd = "glWindowRectanglesEXT";
        if mode != GL_INCLUSIVE_EXT && mode != GL_EXCLUSIVE_EXT {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid mode")));
        }
        if count < 0 || count as usize > MAX_WINDOW_RECTANGLES {
            return Err(GlError::invalid_value(format!("{cmd}: invalid count")));
        }
        let mut rects = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let r = [0, 1, 2, 3].map(|k| b.get(i * 4 + k).copied().unwrap_or(0));
            if r[2] < 0 || r[3] < 0 {
                return Err(GlError::invalid_value(format!("{cmd}: negative rectangle size")));
            }
            rects.push(r);
        }
        self.state.vp.window_rect_mode = mode;
        self.state.vp.window_rects = rects;
        Ok(())
    }

    /// `glDepthBoundsEXT`.
    pub fn depth_bounds(&mut self, zmin: f64, zmax: f64) -> GlResult<()> {
        if zmin > zmax {
            return Err(GlError::invalid_value("glDepthBoundsEXT: zmin > zmax"));
        }
        self.state.vp.depth_bounds = [zmin.clamp(0.0, 1.0), zmax.clamp(0.0, 1.0)];
        Ok(())
    }

}
