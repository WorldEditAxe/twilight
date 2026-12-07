//! Lighting, materials and shade model (port of `src/gl/compat/lighting.ts`; GL 4.6 compatibility 12.2).
//!
//! Parameters arrive as `f64` slices (the API layer widens `GLfloat` / `GLint` values; the integer color forms map
//! to [-1, 1] before calling the `*_fv` functions, as the TS `glLightiv` does).

use super::ff_math::{color_to_int, round_i32, snorm};
use crate::enums::*;
use crate::ff::math::{transform_dir, transform_vec4};
use crate::ff::{attrib, FF_MAX_LIGHTS};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `params[i]`, 0 past the end (the API layer passes exactly the values the parameter needs).
pub(crate) fn at(p: &[f64], i: usize) -> f64 {
    p.get(i).copied().unwrap_or(0.0)
}

fn v4(p: &[f64]) -> [f64; 4] {
    [at(p, 0), at(p, 1), at(p, 2), at(p, 3)]
}

/// The number of values `glLight*v(pname)` reads.
pub fn light_param_count(pname: GLenum) -> usize {
    match pname {
        GL_AMBIENT | GL_DIFFUSE | GL_SPECULAR | GL_POSITION => 4,
        GL_SPOT_DIRECTION => 3,
        _ => 1,
    }
}

/// The number of values `glLightModel*v(pname)` reads.
pub fn light_model_param_count(pname: GLenum) -> usize {
    if pname == GL_LIGHT_MODEL_AMBIENT {
        4
    } else {
        1
    }
}

/// The number of values `glMaterial*v(pname)` reads.
pub fn material_param_count(pname: GLenum) -> usize {
    match pname {
        GL_SHININESS => 1,
        GL_COLOR_INDEXES => 3,
        _ => 4,
    }
}

impl Context {
    fn light_index(&self, light: GLenum, cmd: &str) -> GlResult<usize> {
        let i = light.wrapping_sub(GL_LIGHT0) as usize;
        if light >= GL_LIGHT0 && i < FF_MAX_LIGHTS {
            Ok(i)
        } else {
            Err(GlError::invalid_enum(format!("{cmd}: invalid light")))
        }
    }

    /// `glLight{f,i}v` of the float forms.
    pub fn light_fv(&mut self, light: GLenum, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only("glLightfv")?;
        let i = self.light_index(light, "glLightfv")?;
        let mv = *self.compat.ff.modelview.top();
        let l = &mut self.compat.ff.lights[i];
        match pname {
            GL_AMBIENT => l.ambient = v4(params),
            GL_DIFFUSE => l.diffuse = v4(params),
            GL_SPECULAR => l.specular = v4(params),
            GL_POSITION => l.position = transform_vec4(&mv, v4(params)),
            GL_SPOT_DIRECTION => l.spot_direction = transform_dir(&mv, [at(params, 0), at(params, 1), at(params, 2)]),
            GL_SPOT_EXPONENT => {
                let p = at(params, 0);
                if !(0.0..=128.0).contains(&p) && !p.is_nan() {
                    return Err(GlError::invalid_value("glLight: GL_SPOT_EXPONENT out of [0, 128]"));
                }
                l.spot_exponent = p;
            }
            GL_SPOT_CUTOFF => {
                let p = at(params, 0);
                if (p < 0.0 || p > 90.0) && p != 180.0 {
                    return Err(GlError::invalid_value("glLight: GL_SPOT_CUTOFF out of [0, 90] and not 180"));
                }
                l.spot_cutoff = p;
            }
            GL_CONSTANT_ATTENUATION | GL_LINEAR_ATTENUATION | GL_QUADRATIC_ATTENUATION => {
                let p = at(params, 0);
                if p < 0.0 {
                    return Err(GlError::invalid_value("glLight: negative attenuation"));
                }
                match pname {
                    GL_CONSTANT_ATTENUATION => l.constant_attenuation = p,
                    GL_LINEAR_ATTENUATION => l.linear_attenuation = p,
                    _ => l.quadratic_attenuation = p,
                }
            }
            _ => return Err(GlError::invalid_enum("glLight: invalid pname")),
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glLightf` / `glLighti`.
    pub fn light_f(&mut self, light: GLenum, pname: GLenum, param: f64) -> GlResult<()> {
        if !matches!(pname, GL_SPOT_EXPONENT | GL_SPOT_CUTOFF | GL_CONSTANT_ATTENUATION | GL_LINEAR_ATTENUATION | GL_QUADRATIC_ATTENUATION) {
            self.compat_only("glLightf")?;
            return Err(GlError::invalid_enum("glLightf: invalid pname"));
        }
        self.light_fv(light, pname, &[param])
    }

    /// `glLightiv`: integer colors are mapped to [-1, 1] (GL 4.6 compatibility 12.2.2); positions and directions are not.
    pub fn light_iv(&mut self, light: GLenum, pname: GLenum, params: &[i32]) -> GlResult<()> {
        let p: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
        if matches!(pname, GL_AMBIENT | GL_DIFFUSE | GL_SPECULAR) {
            let c: Vec<f64> = (0..4).map(|k| snorm(at(&p, k), 32)).collect();
            self.light_fv(light, pname, &c)
        } else {
            self.light_fv(light, pname, &p)
        }
    }

    /// `glGetLightfv`.
    pub fn get_light_fv(&mut self, light: GLenum, pname: GLenum) -> GlResult<Vec<f64>> {
        self.compat_only("glGetLightfv")?;
        let i = self.light_index(light, "glGetLightfv")?;
        let l = &self.compat.ff.lights[i];
        Ok(match pname {
            GL_AMBIENT => l.ambient.to_vec(),
            GL_DIFFUSE => l.diffuse.to_vec(),
            GL_SPECULAR => l.specular.to_vec(),
            GL_POSITION => l.position.to_vec(),
            GL_SPOT_DIRECTION => l.spot_direction.to_vec(),
            GL_SPOT_EXPONENT => vec![l.spot_exponent],
            GL_SPOT_CUTOFF => vec![l.spot_cutoff],
            GL_CONSTANT_ATTENUATION => vec![l.constant_attenuation],
            GL_LINEAR_ATTENUATION => vec![l.linear_attenuation],
            GL_QUADRATIC_ATTENUATION => vec![l.quadratic_attenuation],
            _ => return Err(GlError::invalid_enum("glGetLightfv: invalid pname")),
        })
    }

    /// `glGetLightiv`.
    pub fn get_light_iv(&mut self, light: GLenum, pname: GLenum) -> GlResult<Vec<i32>> {
        let v = self.get_light_fv(light, pname)?;
        Ok(if matches!(pname, GL_AMBIENT | GL_DIFFUSE | GL_SPECULAR) { v.into_iter().map(color_to_int).collect() } else { v.into_iter().map(round_i32).collect() })
    }

    /// `glLightModel{f,i}v` (float values).
    pub fn light_model_fv(&mut self, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only("glLightModelfv")?;
        let lm = &mut self.compat.ff.light_model;
        match pname {
            GL_LIGHT_MODEL_AMBIENT => lm.ambient = v4(params),
            GL_LIGHT_MODEL_LOCAL_VIEWER => lm.local_viewer = at(params, 0) != 0.0,
            GL_LIGHT_MODEL_TWO_SIDE => lm.two_side = at(params, 0) != 0.0,
            GL_LIGHT_MODEL_COLOR_CONTROL => {
                let p = at(params, 0);
                if p != f64::from(GL_SINGLE_COLOR) && p != f64::from(GL_SEPARATE_SPECULAR_COLOR) {
                    return Err(GlError::invalid_enum("glLightModel: invalid color control"));
                }
                lm.color_control = p as u32;
            }
            _ => return Err(GlError::invalid_enum("glLightModel: invalid pname")),
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glLightModelf` / `glLightModeli`: the scalar forms pass (param, 0, 0, 0) on to the vector forms, vector
    /// parameters included, as Mesa does (piglit gl-1.0-beginend-coverage expects no error for
    /// e.g. `glLightModelf(GL_LIGHT_MODEL_AMBIENT, 0)`).
    pub fn light_model_f(&mut self, pname: GLenum, param: f64) -> GlResult<()> {
        self.light_model_fv(pname, &[param, 0.0, 0.0, 0.0])
    }

    /// `glLightModeliv`.
    pub fn light_model_iv(&mut self, pname: GLenum, params: &[i32]) -> GlResult<()> {
        let p: Vec<f64> = params.iter().map(|&v| f64::from(v)).collect();
        if pname == GL_LIGHT_MODEL_AMBIENT {
            let c: Vec<f64> = (0..4).map(|k| snorm(at(&p, k), 32)).collect();
            self.light_model_fv(pname, &c)
        } else {
            self.light_model_fv(pname, &p)
        }
    }

    fn material_faces(face: GLenum, cmd: &str) -> GlResult<Vec<usize>> {
        match face {
            GL_FRONT => Ok(vec![0]),
            GL_BACK => Ok(vec![1]),
            GL_FRONT_AND_BACK => Ok(vec![0, 1]),
            _ => Err(GlError::invalid_enum(format!("{cmd}: invalid face"))),
        }
    }

    /// The current materials as a per-vertex record (`FFVertexKey.vertexMaterials` layout).
    pub fn material_record(&self) -> [f32; 40] {
        let mut r = [0f32; 40];
        for (f, m) in self.compat.ff.materials.iter().enumerate() {
            for (k, v) in [m.ambient, m.diffuse, m.specular, m.emission].iter().enumerate() {
                for c in 0..4 {
                    r[f * 20 + k * 4 + c] = v[c] as f32;
                }
            }
            r[f * 20 + 16] = m.shininess as f32;
        }
        r
    }

    /// `glMaterial{f,i}v` (float values).
    pub fn material_fv(&mut self, face: GLenum, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only("glMaterialfv")?;
        if self.compat.ff.in_begin_end {
            self.material_in_begin_end(face, pname, params);
            return Ok(());
        }
        let faces = Self::material_faces(face, "glMaterialfv")?;
        let color = v4(params);
        // While GL_COLOR_MATERIAL is enabled the current color owns the tracked properties: glMaterial does not
        // change them (as Mesa; Piglit dlist-color-material).
        let ff = &mut self.compat.ff;
        let cm_on = ff.enabled(GL_COLOR_MATERIAL);
        let (cm_face, cm_mode) = (ff.color_material_face, ff.color_material_mode);
        let tracked = |f: usize, prop: GLenum| -> bool {
            if !cm_on {
                return false;
            }
            if !(cm_face == GL_FRONT_AND_BACK || (cm_face == GL_FRONT) == (f == 0)) {
                return false;
            }
            cm_mode == prop || (cm_mode == GL_AMBIENT_AND_DIFFUSE && (prop == GL_AMBIENT || prop == GL_DIFFUSE))
        };
        for f in faces {
            let m = &mut ff.materials[f];
            if pname == GL_AMBIENT_AND_DIFFUSE {
                if !tracked(f, GL_AMBIENT) {
                    m.ambient = color;
                }
                if !tracked(f, GL_DIFFUSE) {
                    m.diffuse = color;
                }
                continue;
            }
            if tracked(f, pname) {
                continue;
            }
            match pname {
                GL_AMBIENT => m.ambient = color,
                GL_DIFFUSE => m.diffuse = color,
                GL_SPECULAR => m.specular = color,
                GL_EMISSION => m.emission = color,
                GL_SHININESS => {
                    let p = at(params, 0);
                    if !(0.0..=128.0).contains(&p) && !p.is_nan() {
                        return Err(GlError::invalid_value("glMaterial: GL_SHININESS out of [0, 128]"));
                    }
                    m.shininess = p;
                }
                GL_COLOR_INDEXES => m.indexes = [at(params, 0), at(params, 1), at(params, 2)],
                _ => return Err(GlError::invalid_enum("glMaterial: invalid pname")),
            }
        }
        ff.touch();
        Ok(())
    }

    /// `glMaterial` between `glBegin` and `glEnd`: the change applies at `glEnd` (see [`Context::ff_end`]) and
    /// the following vertices use their own material record.
    fn material_in_begin_end(&mut self, face: GLenum, pname: GLenum, params: &[f64]) {
        let n = self.imm_vertex_count();
        let base = self.material_record();
        let ff = &mut self.compat.ff;
        ff.pending_materials.push((face, pname, params.to_vec()));
        let faces: &[usize] = match face {
            GL_FRONT => &[0],
            GL_BACK => &[1],
            GL_FRONT_AND_BACK => &[0, 1],
            _ => &[],
        };
        let mut rec = ff.imm_materials.last().map_or(base, |m| m.rec);
        let offs: &[usize] = match pname {
            GL_AMBIENT => &[0],
            GL_DIFFUSE => &[4],
            GL_SPECULAR => &[8],
            GL_EMISSION => &[12],
            GL_AMBIENT_AND_DIFFUSE => &[0, 4],
            GL_SHININESS => &[16],
            _ => &[],
        };
        for &f in faces {
            for &o in offs {
                if o == 16 {
                    rec[f * 20 + 16] = at(params, 0) as f32;
                } else {
                    for c in 0..4 {
                        rec[f * 20 + o + c] = at(params, c) as f32;
                    }
                }
            }
        }
        match ff.imm_materials.last_mut() {
            Some(top) if top.from == n => top.rec = rec,
            _ => ff.imm_materials.push(crate::ff::ImmMaterial { from: n, rec }),
        }
    }

    /// `glGetMaterialfv`.
    pub fn get_material_fv(&mut self, face: GLenum, pname: GLenum) -> GlResult<Vec<f64>> {
        self.compat_only("glGetMaterialfv")?;
        if face != GL_FRONT && face != GL_BACK {
            return Err(GlError::invalid_enum("glGetMaterialfv: invalid face"));
        }
        let m = &self.compat.ff.materials[usize::from(face == GL_BACK)];
        Ok(match pname {
            GL_AMBIENT => m.ambient.to_vec(),
            GL_DIFFUSE => m.diffuse.to_vec(),
            GL_SPECULAR => m.specular.to_vec(),
            GL_EMISSION => m.emission.to_vec(),
            GL_SHININESS => vec![m.shininess],
            GL_COLOR_INDEXES => m.indexes.to_vec(),
            _ => return Err(GlError::invalid_enum("glGetMaterialfv: invalid pname")),
        })
    }

    /// `glGetMaterialiv`.
    pub fn get_material_iv(&mut self, face: GLenum, pname: GLenum) -> GlResult<Vec<i32>> {
        let v = self.get_material_fv(face, pname)?;
        Ok(if matches!(pname, GL_SHININESS | GL_COLOR_INDEXES) { v.into_iter().map(round_i32).collect() } else { v.into_iter().map(color_to_int).collect() })
    }

    /// `glColorMaterial`.
    pub fn color_material(&mut self, face: GLenum, mode: GLenum) -> GlResult<()> {
        self.compat_only("glColorMaterial")?;
        if !matches!(face, GL_FRONT | GL_BACK | GL_FRONT_AND_BACK) {
            return Err(GlError::invalid_enum("glColorMaterial: invalid face"));
        }
        if !matches!(mode, GL_EMISSION | GL_AMBIENT | GL_DIFFUSE | GL_SPECULAR | GL_AMBIENT_AND_DIFFUSE) {
            return Err(GlError::invalid_enum("glColorMaterial: invalid mode"));
        }
        self.compat.ff.color_material_face = face;
        self.compat.ff.color_material_mode = mode;
        if self.compat.ff.enabled(GL_COLOR_MATERIAL) {
            self.apply_color_material();
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `GL_COLOR_MATERIAL`: the tracked material properties take the current color (GL 4.6 compatibility 12.2.3).
    /// The current-color commands call it after changing the color while the capability is enabled.
    pub fn apply_color_material(&mut self) {
        let c = self.ff_current(attrib::COLOR).map(f64::from);
        let ff = &mut self.compat.ff;
        let faces: &[usize] = match ff.color_material_face {
            GL_FRONT => &[0],
            GL_BACK => &[1],
            _ => &[0, 1],
        };
        let mode = ff.color_material_mode;
        for &f in faces {
            let m = &mut ff.materials[f];
            match mode {
                GL_EMISSION => m.emission = c,
                GL_AMBIENT => m.ambient = c,
                GL_DIFFUSE => m.diffuse = c,
                GL_SPECULAR => m.specular = c,
                GL_AMBIENT_AND_DIFFUSE => {
                    m.ambient = c;
                    m.diffuse = c;
                }
                _ => {}
            }
        }
        ff.touch();
    }

    /// `glShadeModel`.
    pub fn shade_model(&mut self, mode: GLenum) -> GlResult<()> {
        self.compat_only("glShadeModel")?;
        if mode != GL_FLAT && mode != GL_SMOOTH {
            return Err(GlError::invalid_enum("glShadeModel: invalid mode"));
        }
        self.compat.ff.shade_model = mode;
        Ok(())
    }

    /// Immediate mode: `glBegin` of a primitive (`in_imm`: the begin is an immediate-mode one).
    /// (Called by `immediate.rs`.)
    pub fn ff_begin(&mut self, in_imm: bool) {
        self.compat.ff.in_begin_end = in_imm;
    }

    /// Immediate mode, first step of `glEnd`: the per-vertex material records of the primitive.
    pub fn ff_take_imm_materials(&mut self) -> Vec<crate::ff::ImmMaterial> {
        std::mem::take(&mut self.compat.ff.imm_materials)
    }

    /// Immediate mode, last step of `glEnd`: leaves begin / end and applies the `glMaterial` calls made inside
    /// (the last values become current); errors they raise are recorded.
    pub fn ff_end(&mut self) {
        self.compat.ff.in_begin_end = false;
        let pending = std::mem::take(&mut self.compat.ff.pending_materials);
        for (face, pname, params) in pending {
            let r = self.material_fv(face, pname, &params);
            self.record(r);
        }
    }

    /// The vertices the current `glBegin` / `glEnd` has collected (`imm.n` of the TS).
    pub(crate) fn imm_vertex_count(&self) -> usize {
        self.compat.imm.imm.as_ref().map_or(0, |i| i.n)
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
    fn initial_lights_and_materials() {
        let mut c = compat();
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_DIFFUSE).unwrap(), vec![1.0; 4]);
        assert_eq!(c.get_light_fv(GL_LIGHT0 + 1, GL_DIFFUSE).unwrap(), vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_POSITION).unwrap(), vec![0.0, 0.0, 1.0, 0.0]);
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_SPOT_DIRECTION).unwrap(), vec![0.0, 0.0, -1.0]);
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_SPOT_CUTOFF).unwrap(), vec![180.0]);
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_CONSTANT_ATTENUATION).unwrap(), vec![1.0]);
        assert_eq!(c.get_material_fv(GL_FRONT, GL_AMBIENT).unwrap(), vec![0.2, 0.2, 0.2, 1.0]);
        assert_eq!(c.get_material_fv(GL_BACK, GL_DIFFUSE).unwrap(), vec![0.8, 0.8, 0.8, 1.0]);
        assert_eq!(c.get_material_fv(GL_FRONT, GL_COLOR_INDEXES).unwrap(), vec![0.0, 1.0, 1.0]);
        assert_eq!(c.get_light_fv(GL_LIGHT0 + 8, GL_AMBIENT).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_light_fv(GL_LIGHT0, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_material_fv(GL_FRONT_AND_BACK, GL_AMBIENT).unwrap_err().code, GL_INVALID_ENUM);
        let (mut core, _) = test_context();
        assert_eq!(core.get_light_fv(GL_LIGHT0, GL_AMBIENT).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn light_position_is_transformed_by_the_modelview() {
        let mut c = compat();
        c.compat.ff.modelview.set_top(translate(1.0, 2.0, 3.0));
        c.light_fv(GL_LIGHT0, GL_POSITION, &[0.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_POSITION).unwrap(), vec![1.0, 2.0, 3.0, 1.0]);
        // Directions use the upper 3x3 only.
        c.light_fv(GL_LIGHT0, GL_SPOT_DIRECTION, &[1.0, 0.0, 0.0]).unwrap();
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_SPOT_DIRECTION).unwrap(), vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn light_validation() {
        let mut c = compat();
        assert_eq!(c.light_f(GL_LIGHT0, GL_SPOT_EXPONENT, 129.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.light_f(GL_LIGHT0, GL_SPOT_CUTOFF, 91.0).unwrap_err().code, GL_INVALID_VALUE);
        c.light_f(GL_LIGHT0, GL_SPOT_CUTOFF, 45.0).unwrap();
        c.light_f(GL_LIGHT0, GL_SPOT_CUTOFF, 180.0).unwrap();
        assert_eq!(c.light_f(GL_LIGHT0, GL_LINEAR_ATTENUATION, -1.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.light_f(GL_LIGHT0, GL_AMBIENT, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.light_fv(GL_LIGHT0, 0x1234, &[0.0]).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.light_f(GL_LIGHT0 + 8, GL_SPOT_EXPONENT, 1.0).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn integer_forms() {
        let mut c = compat();
        c.light_iv(GL_LIGHT0, GL_AMBIENT, &[i32::MAX, 0, i32::MIN, 0]).unwrap();
        assert_eq!(c.get_light_fv(GL_LIGHT0, GL_AMBIENT).unwrap(), vec![1.0, 0.0, -1.0, 0.0]);
        assert_eq!(c.get_light_iv(GL_LIGHT0, GL_AMBIENT).unwrap(), vec![i32::MAX, 0, -i32::MAX, 0]);
        c.light_iv(GL_LIGHT0, GL_SPOT_EXPONENT, &[5]).unwrap();
        assert_eq!(c.get_light_iv(GL_LIGHT0, GL_SPOT_EXPONENT).unwrap(), vec![5]);
        c.light_model_iv(GL_LIGHT_MODEL_AMBIENT, &[i32::MAX, 0, 0, i32::MAX]).unwrap();
        assert_eq!(c.compat.ff.light_model.ambient, [1.0, 0.0, 0.0, 1.0]);
        c.material_fv(GL_FRONT, GL_SHININESS, &[10.0]).unwrap();
        assert_eq!(c.get_material_iv(GL_FRONT, GL_SHININESS).unwrap(), vec![10]);
        assert_eq!(c.get_material_iv(GL_FRONT, GL_AMBIENT).unwrap()[0], color_to_int(0.2));
    }

    #[test]
    fn light_model() {
        let mut c = compat();
        c.light_model_fv(GL_LIGHT_MODEL_TWO_SIDE, &[1.0]).unwrap();
        assert!(c.compat.ff.light_model.two_side);
        c.light_model_f(GL_LIGHT_MODEL_COLOR_CONTROL, f64::from(GL_SEPARATE_SPECULAR_COLOR)).unwrap();
        assert_eq!(c.compat.ff.light_model.color_control, GL_SEPARATE_SPECULAR_COLOR);
        assert_eq!(c.light_model_f(GL_LIGHT_MODEL_COLOR_CONTROL, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.light_model_f(0x1234, 1.0).unwrap_err().code, GL_INVALID_ENUM);
        // The scalar form of the vector parameter is accepted (Mesa).
        c.light_model_f(GL_LIGHT_MODEL_AMBIENT, 0.5).unwrap();
        assert_eq!(c.compat.ff.light_model.ambient, [0.5, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn materials_faces_and_color_material() {
        let mut c = compat();
        c.material_fv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, &[0.1, 0.2, 0.3, 0.4]).unwrap();
        assert_eq!(c.get_material_fv(GL_BACK, GL_AMBIENT).unwrap(), vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(c.get_material_fv(GL_FRONT, GL_DIFFUSE).unwrap(), vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(c.material_fv(GL_FRONT, GL_SHININESS, &[200.0]).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.material_fv(GL_FRONT, 0x1234, &[0.0]).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.material_fv(0x1234, GL_AMBIENT, &[0.0]).unwrap_err().code, GL_INVALID_ENUM);
        // With GL_COLOR_MATERIAL tracking the diffuse color, glMaterial leaves it alone.
        c.color_material(GL_FRONT_AND_BACK, GL_DIFFUSE).unwrap();
        c.enable(GL_COLOR_MATERIAL).unwrap();
        assert_eq!(c.get_material_fv(GL_FRONT, GL_DIFFUSE).unwrap(), vec![1.0; 4]);
        c.material_fv(GL_FRONT, GL_DIFFUSE, &[0.0; 4]).unwrap();
        assert_eq!(c.get_material_fv(GL_FRONT, GL_DIFFUSE).unwrap(), vec![1.0; 4]);
        c.material_fv(GL_FRONT, GL_SPECULAR, &[0.5; 4]).unwrap();
        assert_eq!(c.get_material_fv(GL_FRONT, GL_SPECULAR).unwrap(), vec![0.5; 4]);
        assert_eq!(c.color_material(GL_FRONT, GL_SHININESS).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.color_material(0x1234, GL_AMBIENT).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn material_between_begin_and_end_is_deferred() {
        let mut c = compat();
        c.ff_begin(true);
        c.material_fv(GL_FRONT, GL_SHININESS, &[7.0]).unwrap();
        assert_eq!(c.get_material_fv(GL_FRONT, GL_SHININESS).unwrap(), vec![0.0]);
        let recs = c.ff_take_imm_materials();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].rec[16], 7.0);
        c.ff_end();
        assert_eq!(c.get_material_fv(GL_FRONT, GL_SHININESS).unwrap(), vec![7.0]);
    }

    #[test]
    fn shade_model_and_record() {
        let mut c = compat();
        c.shade_model(GL_FLAT).unwrap();
        assert_eq!(c.compat.ff.shade_model, GL_FLAT);
        assert_eq!(c.shade_model(0x1234).unwrap_err().code, GL_INVALID_ENUM);
        let r = c.material_record();
        assert_eq!(r[0], 0.2);
        assert_eq!(r[4], 0.8);
        assert_eq!(r[20], 0.2);
        assert_eq!(light_param_count(GL_POSITION), 4);
        assert_eq!(light_param_count(GL_SPOT_DIRECTION), 3);
        assert_eq!(material_param_count(GL_COLOR_INDEXES), 3);
    }
}
