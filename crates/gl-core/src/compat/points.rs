//! The compatibility overrides of `glPointParameter*` and their state (`src/gl/context-compat.ts`): point size
//! range and distance attenuation. The core pnames (fade threshold, sprite origin) are `state/raster.rs`.

use super::lighting::at;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The number of values `glPointParameter*v(pname)` reads in a context of this kind.
pub fn point_param_count(compat: bool, pname: GLenum) -> usize {
    if compat && pname == GL_POINT_DISTANCE_ATTENUATION {
        3
    } else {
        1
    }
}

impl Context {
    /// Compatibility `glPointParameterf` / `i` (`None`: not a compatibility pname, the core handling applies).
    pub(crate) fn compat_point_parameter(&mut self, pname: GLenum, param: f64) -> Option<GlResult<()>> {
        if !self.is_compat() {
            return None;
        }
        let p = &mut self.compat.ff.point;
        if pname == GL_POINT_SIZE_MIN || pname == GL_POINT_SIZE_MAX {
            if param < 0.0 {
                return Some(Err(GlError::invalid_value("glPointParameter: negative size")));
            }
            if pname == GL_POINT_SIZE_MIN {
                p.size_min = param;
            } else {
                p.size_max = param;
            }
            self.compat.ff.touch();
            return Some(Ok(()));
        }
        if pname == GL_POINT_DISTANCE_ATTENUATION {
            return Some(Err(GlError::invalid_enum("glPointParameterf: GL_POINT_DISTANCE_ATTENUATION needs a vector")));
        }
        None
    }

    /// Compatibility `glPointParameterfv` / `iv` of `GL_POINT_DISTANCE_ATTENUATION` (3 values).
    pub fn point_distance_attenuation(&mut self, params: &[f64]) {
        self.compat.ff.point.distance_attenuation = [at(params, 0), at(params, 1), at(params, 2)];
        self.compat.ff.touch();
    }

    /// Whether this is a compatibility profile context (the API layer sizes `glPointParameterfv` by it).
    pub fn is_compat_profile(&self) -> bool {
        self.is_compat()
    }

    /// `glGet*` of the compatibility point state (`None`: not one).
    pub(crate) fn get_point_state(&self, pname: GLenum) -> Option<GlResult<Values>> {
        if !self.is_compat() {
            return None;
        }
        let p = &self.compat.ff.point;
        match pname {
            GL_POINT_SIZE_MIN => Some(Ok(Values::new(&[Value::Float(p.size_min)]))),
            GL_POINT_SIZE_MAX => Some(Ok(Values::new(&[Value::Float(p.size_max)]))),
            GL_POINT_DISTANCE_ATTENUATION => Some(Ok(Values::new(&p.distance_attenuation.map(Value::Float)))),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::Profile;

    #[test]
    fn compat_point_state() {
        let mut c = test_context_with(|a| a.profile = Profile::Compatibility).0;
        assert_eq!(c.get(GL_POINT_SIZE_MIN).unwrap().as_slice(), &[Value::Float(0.0)]);
        assert_eq!(c.get(GL_POINT_SIZE_MAX).unwrap().as_slice(), &[Value::Float(2048.0)]);
        assert_eq!(c.get(GL_POINT_DISTANCE_ATTENUATION).unwrap().as_slice(), &[Value::Float(1.0), Value::Float(0.0), Value::Float(0.0)]);
        c.point_parameter(GL_POINT_SIZE_MIN, 2.0).unwrap();
        c.point_distance_attenuation(&[0.0, 1.0, 2.0]);
        assert_eq!(c.compat.ff.point.distance_attenuation, [0.0, 1.0, 2.0]);
        assert_eq!(c.compat.ff.point.size_min, 2.0);
        assert_eq!(c.point_parameter(GL_POINT_SIZE_MAX, -1.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.point_parameter(GL_POINT_DISTANCE_ATTENUATION, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        // The core pnames keep working.
        c.point_parameter(GL_POINT_FADE_THRESHOLD_SIZE, 3.0).unwrap();
        assert_eq!(point_param_count(true, GL_POINT_DISTANCE_ATTENUATION), 3);
    }

    #[test]
    fn core_has_no_compat_point_state() {
        let (mut c, _) = test_context();
        assert_eq!(c.point_parameter(GL_POINT_SIZE_MIN, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get(GL_POINT_SIZE_MIN).unwrap_err().code, GL_INVALID_ENUM);
    }
}
