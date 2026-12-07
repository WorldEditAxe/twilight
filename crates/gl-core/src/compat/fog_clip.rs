//! Fog, alpha test and clip planes (port of `src/gl/compat/fog-clip.ts`).

use super::ff_math::snorm;
use super::lighting::at;
use crate::enums::*;
use crate::ff::math::{invert, row_times_mat};
use crate::ff::FF_MAX_CLIP_PLANES;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_FOG_DISTANCE_MODE_NV`.
pub const FOG_DISTANCE_MODE_NV: u32 = 0x855a;

/// The number of values `glFog*v(pname)` reads.
pub fn fog_param_count(pname: GLenum) -> usize {
    if pname == GL_FOG_COLOR {
        4
    } else {
        1
    }
}

/// `GL_MAX_FOG_FUNC_POINTS_SGIS`: the most points of `glFogFuncSGIS`.
pub const MAX_FOG_FUNC_POINTS: usize = 32;

impl Context {
    /// `glFogFuncSGIS`: the piecewise linear fog factor function of `GL_FOG_FUNC_SGIS` (`points` holds the pairs
    /// (eye distance, fog factor), so `points.len()` is twice the number of points).
    pub fn fog_func_sgis(&mut self, points: &[f32]) -> GlResult<()> {
        self.compat_only("glFogFuncSGIS")?;
        const CMD: &str = "glFogFuncSGIS";
        let n = points.len() / 2;
        if n == 0 || n > MAX_FOG_FUNC_POINTS {
            return Err(GlError::invalid_value(format!("{CMD}: the point count is outside [1, {MAX_FOG_FUNC_POINTS}]")));
        }
        let pts: Vec<[f64; 2]> = points.chunks_exact(2).map(|p| [f64::from(p[0]), f64::from(p[1])]).collect();
        if pts[0][0] < 0.0 {
            return Err(GlError::invalid_value(format!("{CMD}: a distance is negative")));
        }
        if pts.windows(2).any(|w| w[1][0] < w[0][0] || w[1][1] > w[0][1]) {
            return Err(GlError::invalid_value(format!("{CMD}: the points are not ordered")));
        }
        self.compat.ff.fog.func = pts;
        self.compat.ff.touch();
        Ok(())
    }

    /// `glGetFogFuncSGIS`: the points as (distance, factor) pairs.
    pub fn get_fog_func_sgis(&self) -> GlResult<Vec<f32>> {
        self.compat_only("glGetFogFuncSGIS")?;
        Ok(self.compat.ff.fog.func.iter().flat_map(|p| [p[0] as f32, p[1] as f32]).collect())
    }

    /// `glFog{f,i}v` (float values).
    pub fn fog_fv(&mut self, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only("glFog")?;
        let fog = &mut self.compat.ff.fog;
        let p0 = at(params, 0);
        let is = |e: u32| p0 == f64::from(e);
        match pname {
            GL_FOG_MODE => {
                if !is(GL_LINEAR) && !is(GL_EXP) && !is(GL_EXP2) && !is(GL_FOG_FUNC_SGIS) {
                    return Err(GlError::invalid_enum("glFog: invalid mode"));
                }
                fog.mode = p0 as u32;
            }
            GL_FOG_DENSITY => {
                if p0 < 0.0 {
                    return Err(GlError::invalid_value("glFog: negative density"));
                }
                fog.density = p0;
            }
            GL_FOG_START => fog.start = p0,
            GL_FOG_END => fog.end = p0,
            GL_FOG_INDEX => fog.index = p0,
            GL_FOG_COLOR => fog.color = [at(params, 0), at(params, 1), at(params, 2), at(params, 3)],
            GL_FOG_COORD_SRC => {
                if !is(GL_FOG_COORD) && !is(GL_FRAGMENT_DEPTH) {
                    return Err(GlError::invalid_enum("glFog: invalid fog coordinate source"));
                }
                fog.coord_src = p0 as u32;
            }
            FOG_DISTANCE_MODE_NV => {
                if !is(0x855b) && !is(0x2502) && !is(0x855c) {
                    return Err(GlError::invalid_enum("glFog: invalid fog distance mode"));
                }
                fog.distance = p0 as u32;
            }
            _ => return Err(GlError::invalid_enum("glFog: invalid pname")),
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glFogf` / `glFogi`.
    pub fn fog_f(&mut self, pname: GLenum, param: f64) -> GlResult<()> {
        if pname == GL_FOG_COLOR {
            self.compat_only("glFogf")?;
            return Err(GlError::invalid_enum("glFogf: GL_FOG_COLOR needs a vector"));
        }
        self.fog_fv(pname, &[param])
    }

    /// `glFogiv`.
    pub fn fog_iv(&mut self, pname: GLenum, params: &[i32]) -> GlResult<()> {
        let p: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
        if pname == GL_FOG_COLOR {
            let c: Vec<f64> = (0..4).map(|k| snorm(at(&p, k), 32)).collect();
            self.fog_fv(pname, &c)
        } else {
            self.fog_fv(pname, &p)
        }
    }

    /// `glAlphaFunc`.
    pub fn alpha_func(&mut self, func: GLenum, reference: f64) -> GlResult<()> {
        self.compat_only("glAlphaFunc")?;
        if !(GL_NEVER..=GL_ALWAYS).contains(&func) {
            return Err(GlError::invalid_enum("glAlphaFunc: invalid function"));
        }
        self.compat.ff.alpha_func = func;
        self.compat.ff.alpha_ref = reference;
        Ok(())
    }

    /// `glClipPlane`: the equation is transformed by the inverse model-view matrix.
    pub fn clip_plane(&mut self, plane: GLenum, equation: &[f64]) -> GlResult<()> {
        self.compat_only("glClipPlane")?;
        let i = plane.wrapping_sub(GL_CLIP_PLANE0) as usize;
        if plane < GL_CLIP_PLANE0 || i >= FF_MAX_CLIP_PLANES {
            return Err(GlError::invalid_enum("glClipPlane: invalid plane"));
        }
        let inv = invert(self.compat.ff.modelview.top());
        self.compat.ff.clip_planes[i] = row_times_mat([at(equation, 0), at(equation, 1), at(equation, 2), at(equation, 3)], &inv);
        self.compat.ff.touch();
        Ok(())
    }

    /// `glGetClipPlane`.
    pub fn get_clip_plane(&mut self, plane: GLenum) -> GlResult<[f64; 4]> {
        self.compat_only("glGetClipPlane")?;
        let i = plane.wrapping_sub(GL_CLIP_PLANE0) as usize;
        if plane < GL_CLIP_PLANE0 || i >= FF_MAX_CLIP_PLANES {
            return Err(GlError::invalid_enum("glGetClipPlane: invalid plane"));
        }
        Ok(self.compat.ff.clip_planes[i])
    }

    /// Eye-space plane equations of the enabled user clip planes (`ffClipPlanes`, for the raster position).
    pub fn ff_clip_planes(&self) -> Vec<[f64; 4]> {
        (0..FF_MAX_CLIP_PLANES)
            .filter(|&i| self.state.enabled(GL_CLIP_DISTANCE0 + i as u32) == Some(true))
            .map(|i| self.compat.ff.clip_planes[i])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::ff::math::translate;
    use crate::{Profile, Value};

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn fog_defaults_and_validation() {
        let mut c = compat();
        assert_eq!(c.get(GL_FOG_MODE).unwrap().as_slice(), &[Value::Enum(GL_EXP)]);
        assert_eq!(c.get(GL_FOG_DENSITY).unwrap().as_slice(), &[Value::Float(1.0)]);
        assert_eq!(c.get(GL_FOG_END).unwrap().as_slice(), &[Value::Float(1.0)]);
        assert_eq!(c.get(GL_FOG_COORD_SRC).unwrap().as_slice(), &[Value::Enum(GL_FRAGMENT_DEPTH)]);
        c.fog_f(GL_FOG_MODE, f64::from(GL_LINEAR)).unwrap();
        assert_eq!(c.fog_f(GL_FOG_MODE, f64::from(GL_NEAREST)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.fog_f(GL_FOG_DENSITY, -1.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.fog_f(GL_FOG_COLOR, 0.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.fog_f(0x1234, 0.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.fog_f(GL_FOG_COORD_SRC, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        c.fog_f(FOG_DISTANCE_MODE_NV, f64::from(0x855bu32)).unwrap();
        assert_eq!(c.compat.ff.fog.distance, 0x855b);
        c.fog_iv(GL_FOG_COLOR, &[i32::MAX, 0, i32::MIN, 0]).unwrap();
        assert_eq!(c.compat.ff.fog.color, [1.0, 0.0, -1.0, 0.0]);
        // Queries clamp for fixed-point framebuffers.
        let mut o = [0f32; 4];
        c.get(GL_FOG_COLOR).unwrap().write_f32(&mut o);
        assert_eq!(o, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn alpha_func_and_clip_planes() {
        let mut c = compat();
        assert_eq!(c.get(GL_ALPHA_TEST_FUNC).unwrap().as_slice(), &[Value::Enum(GL_ALWAYS)]);
        c.alpha_func(GL_GREATER, 0.5).unwrap();
        assert_eq!(c.get(GL_ALPHA_TEST_REF).unwrap().as_slice(), &[Value::Float(0.5)]);
        assert_eq!(c.alpha_func(0x1FF, 0.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.alpha_func(0x208, 0.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_clip_plane(GL_CLIP_PLANE0).unwrap(), [0.0; 4]);
        c.compat.ff.modelview.set_top(translate(0.0, 0.0, -2.0));
        c.clip_plane(GL_CLIP_PLANE0 + 1, &[0.0, 0.0, 1.0, 0.0]).unwrap();
        assert_eq!(c.get_clip_plane(GL_CLIP_PLANE0 + 1).unwrap(), [0.0, 0.0, 1.0, 2.0]);
        assert_eq!(c.clip_plane(GL_CLIP_PLANE0 + 8, &[0.0; 4]).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_clip_plane(GL_CLIP_PLANE0 - 1).unwrap_err().code, GL_INVALID_ENUM);
        assert!(c.ff_clip_planes().is_empty());
        c.enable(GL_CLIP_DISTANCE0 + 1).unwrap();
        assert_eq!(c.ff_clip_planes(), vec![[0.0, 0.0, 1.0, 2.0]]);
        let (mut core, _) = test_context();
        assert_eq!(core.alpha_func(GL_ALWAYS, 0.0).unwrap_err().code, GL_INVALID_OPERATION);
    }
}
