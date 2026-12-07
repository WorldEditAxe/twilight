//! Texture environment and texture coordinate generation (port of `src/gl/compat/texenv.ts`; GL 4.6 compatibility
//! 16.1, 12.1.3), plus the ATI_envmap_bumpmap parameters.

use super::ff_math::{color_to_int, round_i32, snorm};
use super::lighting::at;
use crate::enums::*;
use crate::ff::math::{invert, row_times_mat};
use crate::ff::{TexUnitFF, FF_MAX_TEXTURE_UNITS};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_BUMP_ENVMAP_ATI` (a `GL_COMBINE_RGB` function).
const BUMP_ENVMAP_ATI: u32 = 0x877b;
/// `GL_BUMP_TARGET_ATI`, `GL_BUMP_ROT_MATRIX_ATI` and friends.
const BUMP_TARGET_ATI: u32 = 0x877c;
const BUMP_ROT_MATRIX_ATI: u32 = 0x8775;
const BUMP_ROT_MATRIX_SIZE_ATI: u32 = 0x8776;
const BUMP_NUM_TEX_UNITS_ATI: u32 = 0x8777;
const BUMP_TEX_UNITS_ATI: u32 = 0x8778;

/// The number of values `glTexEnv*v(target, pname)` reads.
pub fn tex_env_param_count(target: GLenum, pname: GLenum) -> usize {
    if target == GL_TEXTURE_ENV && pname == GL_TEXTURE_ENV_COLOR {
        4
    } else {
        1
    }
}

/// The number of values `glTexGen*v(pname)` reads.
pub fn tex_gen_param_count(pname: GLenum) -> usize {
    if matches!(pname, GL_OBJECT_PLANE | GL_EYE_PLANE) {
        4
    } else {
        1
    }
}

const RGB_FUNCS: [u32; 10] =
    [GL_REPLACE, GL_MODULATE, GL_ADD, GL_ADD_SIGNED, GL_INTERPOLATE, GL_SUBTRACT, GL_DOT3_RGB, GL_DOT3_RGBA, 0x8740, 0x8741];
const OPERANDS_RGB: [u32; 4] = [GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA];
const OPERANDS_ALPHA: [u32; 2] = [GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA];

fn is_source(v: u32) -> bool {
    // (GL_ZERO / GL_ONE: NV_texture_env_combine4 sources.)
    matches!(v, GL_TEXTURE | GL_CONSTANT | GL_PRIMARY_COLOR | GL_PREVIOUS | GL_ZERO | GL_ONE) || (GL_TEXTURE0..GL_TEXTURE0 + FF_MAX_TEXTURE_UNITS as u32).contains(&v)
}

fn one_of(v: f64, list: &[u32], what: &str) -> GlResult<u32> {
    // (Enumerants arrive as numbers: compare exactly.)
    list.iter().copied().find(|&e| f64::from(e) == v).ok_or_else(|| GlError::invalid_enum(format!("glTexEnv: invalid {what}")))
}

impl Context {
    /// `ffUnit`: the fixed-function state of the active texture unit.
    fn ff_unit(&mut self, cmd: &str) -> GlResult<&mut TexUnitFF> {
        let unit = self.textures.active;
        self.compat.ff.tex_units.get_mut(unit).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: the active texture unit has no texture environment")))
    }

    fn ff_unit_ref(&self, cmd: &str) -> GlResult<&TexUnitFF> {
        self.compat.ff.tex_units.get(self.textures.active).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: the active texture unit has no texture environment")))
    }

    /// `glTexEnv{f,i}v` (float values).
    pub fn tex_env_fv(&mut self, target: GLenum, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only("glTexEnv")?;
        let p0 = at(params, 0);
        let unit = self.textures.active;
        if target == GL_POINT_SPRITE {
            if pname != GL_COORD_REPLACE {
                return Err(GlError::invalid_enum("glTexEnv: invalid pname for GL_POINT_SPRITE"));
            }
            if p0 != 0.0 && p0 != 1.0 {
                return Err(GlError::invalid_value("glTexEnv: GL_COORD_REPLACE must be GL_TRUE or GL_FALSE"));
            }
            let Some(u) = self.compat.ff.tex_units.get_mut(unit) else {
                return Err(GlError::invalid_operation("glTexEnv: the active texture unit has no texture coordinates"));
            };
            u.coord_replace = p0 == 1.0;
            self.compat.ff.touch();
            return Ok(());
        }
        if target == GL_TEXTURE_FILTER_CONTROL {
            if pname != GL_TEXTURE_LOD_BIAS {
                return Err(GlError::invalid_enum("glTexEnv: invalid pname for GL_TEXTURE_FILTER_CONTROL"));
            }
            if let Some(u) = self.compat.ff.tex_units.get_mut(unit) {
                u.lod_bias = p0;
            }
            self.compat.ff.touch();
            return Ok(());
        }
        if target != GL_TEXTURE_ENV {
            return Err(GlError::invalid_enum("glTexEnv: invalid target"));
        }
        let u = self.ff_unit("glTexEnv")?;
        let e = &mut u.env;
        match pname {
            GL_TEXTURE_ENV_MODE => {
                e.mode = one_of(p0, &[GL_MODULATE, GL_DECAL, GL_BLEND, GL_REPLACE, GL_ADD, GL_COMBINE, 0x8503], "texture environment mode")?;
            }
            // ARB_color_buffer_float: kept unclamped; clamped where fragment color clamping applies.
            GL_TEXTURE_ENV_COLOR => e.color = [at(params, 0), at(params, 1), at(params, 2), at(params, 3)],
            GL_COMBINE_RGB => {
                let mut l = RGB_FUNCS.to_vec();
                l.push(BUMP_ENVMAP_ATI);
                e.combine_rgb = one_of(p0, &l, "GL_COMBINE_RGB")?;
            }
            BUMP_TARGET_ATI => {
                if !(f64::from(GL_TEXTURE0)..f64::from(GL_TEXTURE0 + FF_MAX_TEXTURE_UNITS as u32)).contains(&p0) {
                    return Err(GlError::invalid_enum("glTexEnv: invalid bump target"));
                }
                e.bump_target = p0 as u32;
            }
            GL_COMBINE_ALPHA => e.combine_alpha = one_of(p0, &RGB_FUNCS[..6], "GL_COMBINE_ALPHA")?,
            GL_SRC0_RGB | GL_SRC1_RGB | GL_SRC2_RGB => e.src_rgb[(pname - GL_SRC0_RGB) as usize] = source(p0)?,
            GL_SRC0_ALPHA | GL_SRC1_ALPHA | GL_SRC2_ALPHA => e.src_alpha[(pname - GL_SRC0_ALPHA) as usize] = source(p0)?,
            GL_OPERAND0_RGB | GL_OPERAND1_RGB | GL_OPERAND2_RGB => {
                e.operand_rgb[(pname - GL_OPERAND0_RGB) as usize] = one_of(p0, &OPERANDS_RGB, "combiner operand")?;
            }
            GL_OPERAND0_ALPHA | GL_OPERAND1_ALPHA | GL_OPERAND2_ALPHA => {
                e.operand_alpha[(pname - GL_OPERAND0_ALPHA) as usize] = one_of(p0, &OPERANDS_ALPHA, "combiner operand")?;
            }
            // NV_texture_env_combine4: the fourth argument.
            0x8583 => e.src_rgb[3] = source(p0)?,
            0x858b => e.src_alpha[3] = source(p0)?,
            0x8593 => e.operand_rgb[3] = one_of(p0, &OPERANDS_RGB, "combiner operand")?,
            0x859b => e.operand_alpha[3] = one_of(p0, &OPERANDS_ALPHA, "combiner operand")?,
            GL_RGB_SCALE | GL_ALPHA_SCALE => {
                if p0 != 1.0 && p0 != 2.0 && p0 != 4.0 {
                    return Err(GlError::invalid_value("glTexEnv: scale must be 1, 2 or 4"));
                }
                if pname == GL_RGB_SCALE {
                    e.rgb_scale = p0;
                } else {
                    e.alpha_scale = p0;
                }
            }
            _ => return Err(GlError::invalid_enum("glTexEnv: invalid pname")),
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glTexEnvf` / `glTexEnvi`.
    pub fn tex_env_f(&mut self, target: GLenum, pname: GLenum, param: f64) -> GlResult<()> {
        if pname == GL_TEXTURE_ENV_COLOR {
            self.compat_only("glTexEnvf")?;
            return Err(GlError::invalid_enum("glTexEnvf: GL_TEXTURE_ENV_COLOR needs a vector"));
        }
        self.tex_env_fv(target, pname, &[param])
    }

    /// `glTexEnviv`.
    pub fn tex_env_iv(&mut self, target: GLenum, pname: GLenum, params: &[i32]) -> GlResult<()> {
        let p: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
        if pname == GL_TEXTURE_ENV_COLOR {
            let c: Vec<f64> = (0..4).map(|k| snorm(at(&p, k), 32)).collect();
            self.tex_env_fv(target, pname, &c)
        } else {
            self.tex_env_fv(target, pname, &p)
        }
    }

    /// `glGetTexEnvfv`.
    pub fn get_tex_env_fv(&mut self, target: GLenum, pname: GLenum) -> GlResult<Vec<f64>> {
        self.compat_only("glGetTexEnv")?;
        let unit = self.compat.ff.tex_units.get(self.textures.active);
        if target == GL_POINT_SPRITE && pname == GL_COORD_REPLACE {
            return Ok(vec![if unit.is_some_and(|u| u.coord_replace) { 1.0 } else { 0.0 }]);
        }
        if target == GL_TEXTURE_FILTER_CONTROL && pname == GL_TEXTURE_LOD_BIAS {
            return Ok(vec![unit.map_or(0.0, |u| u.lod_bias)]);
        }
        if target != GL_TEXTURE_ENV {
            return Err(GlError::invalid_enum("glGetTexEnv: invalid target"));
        }
        let e = self.ff_unit_ref("glGetTexEnv")?.env.clone();
        let f = |v: u32| vec![f64::from(v)];
        Ok(match pname {
            GL_TEXTURE_ENV_MODE => f(e.mode),
            GL_TEXTURE_ENV_COLOR => self.clamp_queried(e.color.to_vec()),
            GL_COMBINE_RGB => f(e.combine_rgb),
            GL_COMBINE_ALPHA => f(e.combine_alpha),
            GL_SRC0_RGB | GL_SRC1_RGB | GL_SRC2_RGB => f(e.src_rgb[(pname - GL_SRC0_RGB) as usize]),
            GL_SRC0_ALPHA | GL_SRC1_ALPHA | GL_SRC2_ALPHA => f(e.src_alpha[(pname - GL_SRC0_ALPHA) as usize]),
            GL_OPERAND0_RGB | GL_OPERAND1_RGB | GL_OPERAND2_RGB => f(e.operand_rgb[(pname - GL_OPERAND0_RGB) as usize]),
            GL_OPERAND0_ALPHA | GL_OPERAND1_ALPHA | GL_OPERAND2_ALPHA => f(e.operand_alpha[(pname - GL_OPERAND0_ALPHA) as usize]),
            BUMP_TARGET_ATI => f(e.bump_target),
            0x8583 => f(e.src_rgb[3]),
            0x858b => f(e.src_alpha[3]),
            0x8593 => f(e.operand_rgb[3]),
            0x859b => f(e.operand_alpha[3]),
            GL_RGB_SCALE => vec![e.rgb_scale],
            GL_ALPHA_SCALE => vec![e.alpha_scale],
            _ => return Err(GlError::invalid_enum("glGetTexEnv: invalid pname")),
        })
    }

    /// `glGetTexEnviv`.
    pub fn get_tex_env_iv(&mut self, target: GLenum, pname: GLenum) -> GlResult<Vec<i32>> {
        let v = self.get_tex_env_fv(target, pname)?;
        Ok(if pname == GL_TEXTURE_ENV_COLOR { v.into_iter().map(color_to_int).collect() } else { v.into_iter().map(round_i32).collect() })
    }

    fn tex_gen_coord(coord: GLenum, cmd: &str) -> GlResult<usize> {
        [GL_S, GL_T, GL_R, GL_Q].iter().position(|&c| c == coord).ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid coordinate")))
    }

    /// `glTexGen{d,f,i}v` (every form passes its values as numbers).
    pub fn tex_gen_dv(&mut self, coord: GLenum, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only("glTexGen")?;
        let c = Self::tex_gen_coord(coord, "glTexGen")?;
        let mv = *self.compat.ff.modelview.top();
        let g = &mut self.ff_unit("glTexGen")?.gen[c];
        match pname {
            GL_TEXTURE_GEN_MODE => {
                let m = at(params, 0);
                let mode = [GL_OBJECT_LINEAR, GL_EYE_LINEAR, GL_REFLECTION_MAP, GL_NORMAL_MAP, GL_SPHERE_MAP]
                    .into_iter()
                    .find(|&e| f64::from(e) == m)
                    .ok_or_else(|| GlError::invalid_enum("glTexGen: invalid mode"))?;
                if mode == GL_SPHERE_MAP && c >= 2 {
                    return Err(GlError::invalid_enum("glTexGen: GL_SPHERE_MAP is only valid for S and T"));
                }
                if matches!(mode, GL_REFLECTION_MAP | GL_NORMAL_MAP) && c == 3 {
                    return Err(GlError::invalid_enum("glTexGen: invalid mode for Q"));
                }
                g.mode = mode;
            }
            GL_OBJECT_PLANE => g.object_plane = [at(params, 0), at(params, 1), at(params, 2), at(params, 3)],
            GL_EYE_PLANE => g.eye_plane = row_times_mat([at(params, 0), at(params, 1), at(params, 2), at(params, 3)], &invert(&mv)),
            _ => return Err(GlError::invalid_enum("glTexGen: invalid pname")),
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glTexGen{d,f,i}` (the scalar forms pass (param, 0, 0, 0) to the vector form).
    pub fn tex_gen_d(&mut self, coord: GLenum, pname: GLenum, param: f64) -> GlResult<()> {
        self.tex_gen_dv(coord, pname, &[param, 0.0, 0.0, 0.0])
    }

    /// `glGetTexGendv`.
    pub fn get_tex_gen_dv(&mut self, coord: GLenum, pname: GLenum) -> GlResult<Vec<f64>> {
        self.compat_only("glGetTexGen")?;
        let c = Self::tex_gen_coord(coord, "glGetTexGen")?;
        let g = &self.ff_unit_ref("glGetTexGen")?.gen[c];
        Ok(match pname {
            GL_TEXTURE_GEN_MODE => vec![f64::from(g.mode)],
            GL_OBJECT_PLANE => g.object_plane.to_vec(),
            GL_EYE_PLANE => g.eye_plane.to_vec(),
            _ => return Err(GlError::invalid_enum("glGetTexGen: invalid pname")),
        })
    }

    /// `glGetTexGeniv`.
    pub fn get_tex_gen_iv(&mut self, coord: GLenum, pname: GLenum) -> GlResult<Vec<i32>> {
        Ok(self.get_tex_gen_dv(coord, pname)?.into_iter().map(round_i32).collect())
    }

    /// `glTexBumpParameter{f,i}vATI`: the rotation matrix of the du / dv offsets.
    pub fn tex_bump_parameter_fv(&mut self, pname: GLenum, param: &[f64]) -> GlResult<()> {
        self.compat_only("glTexBumpParameterATI")?;
        if pname != BUMP_ROT_MATRIX_ATI {
            return Err(GlError::invalid_enum("glTexBumpParameterATI: invalid pname"));
        }
        self.compat.ff.bump_matrix = [at(param, 0), at(param, 1), at(param, 2), at(param, 3)];
        self.compat.ff.touch();
        Ok(())
    }

    /// `glGetTexBumpParameter{f,i}vATI`.
    pub fn get_tex_bump_parameter_fv(&mut self, pname: GLenum) -> GlResult<Vec<f64>> {
        self.compat_only("glGetTexBumpParameterATI")?;
        Ok(match pname {
            BUMP_ROT_MATRIX_ATI => self.compat.ff.bump_matrix.to_vec(),
            BUMP_ROT_MATRIX_SIZE_ATI => vec![4.0],
            BUMP_NUM_TEX_UNITS_ATI => vec![FF_MAX_TEXTURE_UNITS as f64],
            BUMP_TEX_UNITS_ATI => (0..FF_MAX_TEXTURE_UNITS as u32).map(|i| f64::from(GL_TEXTURE0 + i)).collect(),
            _ => return Err(GlError::invalid_enum("glGetTexBumpParameterATI: invalid pname")),
        })
    }
}

fn source(v: f64) -> GlResult<u32> {
    if v >= 0.0 && v <= f64::from(u32::MAX) && v.fract() == 0.0 && is_source(v as u32) {
        Ok(v as u32)
    } else {
        Err(GlError::invalid_enum("glTexEnv: invalid combiner source"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::ff::math::translate;
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn initial_environment() {
        let mut c = compat();
        let g = |c: &mut Context, p| c.get_tex_env_fv(GL_TEXTURE_ENV, p).unwrap();
        assert_eq!(g(&mut c, GL_TEXTURE_ENV_MODE), vec![f64::from(GL_MODULATE)]);
        assert_eq!(g(&mut c, GL_TEXTURE_ENV_COLOR), vec![0.0; 4]);
        assert_eq!(g(&mut c, GL_COMBINE_RGB), vec![f64::from(GL_MODULATE)]);
        assert_eq!(g(&mut c, GL_SRC0_RGB), vec![f64::from(GL_TEXTURE)]);
        assert_eq!(g(&mut c, GL_SRC1_RGB), vec![f64::from(GL_PREVIOUS)]);
        assert_eq!(g(&mut c, GL_SRC2_RGB), vec![f64::from(GL_CONSTANT)]);
        assert_eq!(g(&mut c, GL_OPERAND2_RGB), vec![f64::from(GL_SRC_ALPHA)]);
        assert_eq!(g(&mut c, GL_RGB_SCALE), vec![1.0]);
        assert_eq!(c.get_tex_env_fv(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS).unwrap(), vec![0.0]);
        assert_eq!(c.get_tex_env_fv(GL_POINT_SPRITE, GL_COORD_REPLACE).unwrap(), vec![0.0]);
    }

    #[test]
    fn setters_and_errors() {
        let mut c = compat();
        c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, f64::from(GL_COMBINE)).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_SRC1_ALPHA, f64::from(GL_TEXTURE0 + 3)).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_RGB_SCALE, 4.0).unwrap();
        assert_eq!(c.tex_env_f(GL_TEXTURE_ENV, GL_RGB_SCALE, 3.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, f64::from(GL_LINEAR)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, 0.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_env_f(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, f64::from(GL_DOT3_RGB)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_env_f(0x1234, GL_TEXTURE_ENV_MODE, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_env_f(GL_TEXTURE_ENV, GL_SRC0_RGB, f64::from(GL_TEXTURE0 + 8)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_tex_env_fv(GL_TEXTURE_ENV, GL_SRC1_ALPHA).unwrap(), vec![f64::from(GL_TEXTURE0 + 3)]);
        c.tex_env_f(GL_POINT_SPRITE, GL_COORD_REPLACE, 1.0).unwrap();
        assert_eq!(c.tex_env_f(GL_POINT_SPRITE, GL_COORD_REPLACE, 2.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.get_tex_env_fv(GL_POINT_SPRITE, GL_COORD_REPLACE).unwrap(), vec![1.0]);
        c.tex_env_f(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS, 0.5).unwrap();
        assert_eq!(c.get_tex_env_iv(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS).unwrap(), vec![1]);
        let (mut core, _) = test_context();
        assert_eq!(core.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, 1.0).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn per_unit_state_and_color() {
        let mut c = compat();
        c.active_texture(GL_TEXTURE2).unwrap();
        c.tex_env_fv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, &[2.0, 0.5, 0.25, 1.0]).unwrap();
        // The default framebuffer holds fixed-point colors: queries clamp (ARB_color_buffer_float).
        assert_eq!(c.get_tex_env_fv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR).unwrap(), vec![1.0, 0.5, 0.25, 1.0]);
        c.active_texture(GL_TEXTURE0).unwrap();
        assert_eq!(c.get_tex_env_fv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR).unwrap(), vec![0.0; 4]);
        c.active_texture(GL_TEXTURE0 + 8).unwrap();
        assert_eq!(c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, f64::from(GL_REPLACE)).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.get_tex_env_fv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE).unwrap_err().code, GL_INVALID_OPERATION);
        c.tex_env_iv(GL_TEXTURE_ENV, GL_TEXTURE_FILTER_CONTROL, &[]).unwrap_err();
    }

    #[test]
    fn tex_gen() {
        let mut c = compat();
        assert_eq!(c.get_tex_gen_dv(GL_S, GL_TEXTURE_GEN_MODE).unwrap(), vec![f64::from(GL_EYE_LINEAR)]);
        assert_eq!(c.get_tex_gen_dv(GL_S, GL_OBJECT_PLANE).unwrap(), vec![1.0, 0.0, 0.0, 0.0]);
        assert_eq!(c.get_tex_gen_dv(GL_T, GL_EYE_PLANE).unwrap(), vec![0.0, 1.0, 0.0, 0.0]);
        assert_eq!(c.get_tex_gen_dv(GL_R, GL_OBJECT_PLANE).unwrap(), vec![0.0; 4]);
        c.tex_gen_d(GL_S, GL_TEXTURE_GEN_MODE, f64::from(GL_SPHERE_MAP)).unwrap();
        assert_eq!(c.tex_gen_d(GL_R, GL_TEXTURE_GEN_MODE, f64::from(GL_SPHERE_MAP)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_gen_d(GL_Q, GL_TEXTURE_GEN_MODE, f64::from(GL_NORMAL_MAP)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_gen_d(GL_S, GL_TEXTURE_GEN_MODE, f64::from(GL_LINEAR)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_gen_d(0x1234, GL_TEXTURE_GEN_MODE, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.tex_gen_d(GL_S, 0x1234, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        // Eye planes are transformed by the inverse model-view matrix.
        c.compat.ff.modelview.set_top(translate(1.0, 0.0, 0.0));
        c.tex_gen_dv(GL_S, GL_EYE_PLANE, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(c.get_tex_gen_dv(GL_S, GL_EYE_PLANE).unwrap(), vec![1.0, 0.0, 0.0, -1.0]);
        c.tex_gen_dv(GL_S, GL_OBJECT_PLANE, &[1.5, 2.5, 3.5, 4.5]).unwrap();
        assert_eq!(c.get_tex_gen_iv(GL_S, GL_OBJECT_PLANE).unwrap(), vec![2, 3, 4, 5]);
    }

    #[test]
    fn bump_parameters() {
        let mut c = compat();
        assert_eq!(c.get_tex_bump_parameter_fv(BUMP_ROT_MATRIX_ATI).unwrap(), vec![1.0, 0.0, 0.0, 1.0]);
        c.tex_bump_parameter_fv(BUMP_ROT_MATRIX_ATI, &[0.0, 1.0, -1.0, 0.0]).unwrap();
        assert_eq!(c.get_tex_bump_parameter_fv(BUMP_ROT_MATRIX_ATI).unwrap(), vec![0.0, 1.0, -1.0, 0.0]);
        assert_eq!(c.get_tex_bump_parameter_fv(BUMP_NUM_TEX_UNITS_ATI).unwrap(), vec![8.0]);
        assert_eq!(c.get_tex_bump_parameter_fv(BUMP_TEX_UNITS_ATI).unwrap().len(), 8);
        assert_eq!(c.tex_bump_parameter_fv(0x1234, &[0.0]).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(tex_env_param_count(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR), 4);
        assert_eq!(tex_gen_param_count(GL_EYE_PLANE), 4);
    }
}
