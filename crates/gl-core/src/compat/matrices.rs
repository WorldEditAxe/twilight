//! Matrix stacks and matrix commands (port of `src/gl/compat/matrices.ts`; GL 4.6 compatibility 12.1).

use crate::enums::*;
use crate::ff::math::{frustum, from_slice, identity, multiply, ortho, rotate, scale, translate, transpose, Mat4};
use crate::ff::MatrixStack;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MATRIX0_ARB`.
pub const MATRIX0_ARB: u32 = 0x88c0;

impl Context {
    /// `currentStack`: the stack the matrix mode selects (`None` for a mode without one).
    fn current_stack(&mut self, cmd: &str) -> GlResult<Option<&mut MatrixStack>> {
        self.compat_only(cmd)?;
        if self.compat.ff.matrix_mode == GL_PIXEL_TRANSFORM_2D_MATRIX_EXT {
            return Ok(Some(&mut self.compat.pixel_legacy.matrix));
        }
        let unit = self.textures.active;
        let ff = &mut self.compat.ff;
        Ok(match ff.matrix_mode {
            GL_MODELVIEW => Some(&mut ff.modelview),
            GL_PROJECTION => Some(&mut ff.projection),
            GL_COLOR => Some(&mut ff.color_matrix),
            GL_TEXTURE => match ff.tex_units.get_mut(unit) {
                Some(u) => Some(&mut u.matrix),
                None => return Err(GlError::invalid_operation(format!("{cmd}: the active texture unit has no texture matrix"))),
            },
            // GL_EXT_vertex_weighting, GL_ARB_vertex_blend and GL_ARB_matrix_palette stacks.
            mode if crate::legacy_ff::is_blend_mode(mode) => crate::legacy_ff::blend_stack_mut(&mut self.legacy_ff, mode),
            // ARB_vertex_program program matrices (GL_MATRIX0_ARB ..).
            mode => {
                let pm = mode.wrapping_sub(MATRIX0_ARB) as usize;
                ff.program_matrices.get_mut(pm)
            }
        })
    }

    fn load_top(&mut self, cmd: &str, m: Mat4) -> GlResult<()> {
        if let Some(s) = self.current_stack(cmd)? {
            s.set_top(m);
            self.compat.ff.touch();
        }
        Ok(())
    }

    fn mult_top(&mut self, cmd: &str, m: Mat4) -> GlResult<()> {
        if let Some(s) = self.current_stack(cmd)? {
            let top = multiply(s.top(), &m);
            s.set_top(top);
            self.compat.ff.touch();
        }
        Ok(())
    }

    /// `glMatrixMode`.
    pub fn matrix_mode(&mut self, mode: GLenum) -> GlResult<()> {
        self.compat_only("glMatrixMode")?;
        let program_matrix = self.arb_programs_supported()
            && mode >= MATRIX0_ARB
            && ((mode - MATRIX0_ARB) as usize) < self.compat.ff.program_matrices.len();
        if !matches!(mode, GL_MODELVIEW | GL_PROJECTION | GL_TEXTURE | GL_COLOR | GL_PIXEL_TRANSFORM_2D_MATRIX_EXT) && !program_matrix && !crate::legacy_ff::is_blend_mode(mode) {
            return Err(GlError::invalid_enum("glMatrixMode: invalid mode"));
        }
        self.compat.ff.matrix_mode = mode;
        Ok(())
    }

    /// `glLoadIdentity`.
    pub fn load_identity(&mut self) -> GlResult<()> {
        self.load_top("glLoadIdentity", identity())
    }

    /// `glLoadMatrix{f,d}` and `glLoadTransposeMatrix{f,d}` (`m` holds 16 numbers, column-major unless `transposed`).
    pub fn load_matrix(&mut self, cmd: &str, m: &[f64], transposed: bool) -> GlResult<()> {
        let m = from_slice(m);
        self.load_top(cmd, if transposed { transpose(&m) } else { m })
    }

    /// `glMultMatrix{f,d}` and `glMultTransposeMatrix{f,d}`.
    pub fn mult_matrix(&mut self, cmd: &str, m: &[f64], transposed: bool) -> GlResult<()> {
        let m = from_slice(m);
        self.mult_top(cmd, if transposed { transpose(&m) } else { m })
    }

    /// `glRotate{f,d}`.
    pub fn rotate(&mut self, cmd: &str, a: f64, x: f64, y: f64, z: f64) -> GlResult<()> {
        self.mult_top(cmd, rotate(a, x, y, z))
    }

    /// `glTranslate{f,d}`.
    pub fn translate(&mut self, cmd: &str, x: f64, y: f64, z: f64) -> GlResult<()> {
        self.mult_top(cmd, translate(x, y, z))
    }

    /// `glScale{f,d}`.
    pub fn scale(&mut self, cmd: &str, x: f64, y: f64, z: f64) -> GlResult<()> {
        self.mult_top(cmd, scale(x, y, z))
    }

    /// `glOrtho`.
    pub fn ortho(&mut self, l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) -> GlResult<()> {
        self.compat_only("glOrtho")?;
        if l == r || b == t || n == f {
            return Err(GlError::invalid_value("glOrtho: l == r, b == t or n == f"));
        }
        self.mult_top("glOrtho", ortho(l, r, b, t, n, f))
    }

    /// `glFrustum`.
    pub fn frustum(&mut self, l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) -> GlResult<()> {
        self.compat_only("glFrustum")?;
        if n <= 0.0 || f <= 0.0 || l == r || b == t || n == f {
            return Err(GlError::invalid_value("glFrustum: invalid planes"));
        }
        self.mult_top("glFrustum", frustum(l, r, b, t, n, f))
    }

    /// `glPushMatrix`.
    pub fn push_matrix(&mut self) -> GlResult<()> {
        let Some(s) = self.current_stack("glPushMatrix")? else { return Ok(()) };
        if s.stack.len() >= s.max_depth {
            return Err(GlError { code: GL_STACK_OVERFLOW, message: "glPushMatrix: matrix stack overflow".into() });
        }
        let top = *s.top();
        s.stack.push(top);
        Ok(())
    }

    /// `glPopMatrix`.
    pub fn pop_matrix(&mut self) -> GlResult<()> {
        let Some(s) = self.current_stack("glPopMatrix")? else { return Ok(()) };
        if s.stack.len() <= 1 {
            return Err(GlError { code: GL_STACK_UNDERFLOW, message: "glPopMatrix: matrix stack underflow".into() });
        }
        s.stack.pop();
        self.compat.ff.touch();
        Ok(())
    }

    /// `withMatrix` of `context-ext.ts`: runs `f` with `mode` as the matrix mode (`GL_TEXTURE0 + i`: the texture
    /// matrix of unit i), for the `glMatrix*EXT` commands.
    pub fn with_matrix(&mut self, cmd: &str, mode: GLenum, f: impl FnOnce(&mut Context) -> GlResult<()>) -> GlResult<()> {
        self.compat_only(cmd)?;
        if (GL_TEXTURE0..GL_TEXTURE0 + 32).contains(&mode) {
            return self.with_active_unit(cmd, mode, |c| c.with_matrix(cmd, GL_TEXTURE, f));
        }
        if !matches!(mode, GL_MODELVIEW | GL_PROJECTION | GL_TEXTURE | GL_COLOR) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid matrix mode")));
        }
        let prev = self.compat.ff.matrix_mode;
        self.compat.ff.matrix_mode = mode;
        let r = f(self);
        self.compat.ff.matrix_mode = prev;
        r
    }

    /// `withUnit` of `context-ext.ts`: runs `f` with `GL_TEXTURE0 + i` (`texunit`) as the active texture unit.
    pub fn with_active_unit<T>(&mut self, cmd: &str, texunit: GLenum, f: impl FnOnce(&mut Context) -> GlResult<T>) -> GlResult<T> {
        let u = texunit.wrapping_sub(GL_TEXTURE0) as usize;
        if texunit < GL_TEXTURE0 || u >= crate::textures::MAX_TEXTURE_UNITS {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid texture unit 0x{texunit:x}")));
        }
        let prev = self.textures.active;
        self.textures.active = u;
        let r = f(self);
        self.textures.active = prev;
        r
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

    fn top(c: &mut Context, pname: u32) -> Vec<f64> {
        let mut o = vec![0.0; 16];
        c.get(pname).unwrap().write_f64(&mut o);
        o
    }

    #[test]
    fn core_profile_rejects() {
        let (mut c, _) = test_context();
        assert_eq!(c.matrix_mode(GL_PROJECTION).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.push_matrix().unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn initial_state_and_modes() {
        let mut c = compat();
        assert_eq!(c.get(GL_MATRIX_MODE).unwrap().as_slice(), &[crate::Value::Enum(GL_MODELVIEW)]);
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX), identity().to_vec());
        assert_eq!(c.matrix_mode(0x1234).unwrap_err().code, GL_INVALID_ENUM);
        c.matrix_mode(GL_PROJECTION).unwrap();
        c.translate("glTranslatef", 1.0, 2.0, 3.0).unwrap();
        assert_eq!(top(&mut c, GL_PROJECTION_MATRIX)[12..15], [1.0, 2.0, 3.0]);
        let t = top(&mut c, GL_TRANSPOSE_PROJECTION_MATRIX);
        assert_eq!([t[3], t[7], t[11]], [1.0, 2.0, 3.0]);
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX), identity().to_vec());
    }

    #[test]
    fn stack_overflow_and_underflow() {
        let mut c = compat();
        assert_eq!(c.pop_matrix().unwrap_err().code, GL_STACK_UNDERFLOW);
        for _ in 0..31 {
            c.push_matrix().unwrap();
        }
        assert_eq!(c.get(GL_MODELVIEW_STACK_DEPTH).unwrap().as_slice(), &[crate::Value::Int(32)]);
        assert_eq!(c.push_matrix().unwrap_err().code, GL_STACK_OVERFLOW);
        c.matrix_mode(GL_TEXTURE).unwrap();
        for _ in 0..9 {
            c.push_matrix().unwrap();
        }
        assert_eq!(c.push_matrix().unwrap_err().code, GL_STACK_OVERFLOW);
        assert_eq!(c.get(GL_MAX_TEXTURE_STACK_DEPTH).unwrap().as_slice(), &[crate::Value::Int(10)]);
    }

    #[test]
    fn push_pop_restores() {
        let mut c = compat();
        c.push_matrix().unwrap();
        c.scale("glScalef", 2.0, 2.0, 2.0).unwrap();
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX)[0], 2.0);
        c.pop_matrix().unwrap();
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX)[0], 1.0);
    }

    #[test]
    fn load_mult_transpose_and_planes() {
        let mut c = compat();
        let m: Vec<f64> = (0..16).map(f64::from).collect();
        c.load_matrix("glLoadMatrixd", &m, false).unwrap();
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX), m);
        c.load_matrix("glLoadTransposeMatrixd", &m, true).unwrap();
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX)[1], 4.0);
        c.load_identity().unwrap();
        c.mult_matrix("glMultMatrixd", &m, false).unwrap();
        assert_eq!(top(&mut c, GL_MODELVIEW_MATRIX), m);
        assert_eq!(c.ortho(1.0, 1.0, 0.0, 1.0, 0.0, 1.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.frustum(-1.0, 1.0, -1.0, 1.0, 0.0, 1.0).unwrap_err().code, GL_INVALID_VALUE);
        c.load_identity().unwrap();
        c.rotate("glRotatef", 90.0, 0.0, 0.0, 1.0).unwrap();
        assert!((top(&mut c, GL_MODELVIEW_MATRIX)[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn color_matrix_and_texture_units() {
        let mut c = compat();
        c.matrix_mode(GL_COLOR).unwrap();
        c.scale("glScalef", 3.0, 1.0, 1.0).unwrap();
        assert_eq!(top(&mut c, GL_COLOR_MATRIX)[0], 3.0);
        c.matrix_mode(GL_TEXTURE).unwrap();
        c.active_texture(GL_TEXTURE1).unwrap();
        c.translate("glTranslatef", 1.0, 0.0, 0.0).unwrap();
        assert_eq!(top(&mut c, GL_TEXTURE_MATRIX)[12], 1.0);
        c.active_texture(GL_TEXTURE0).unwrap();
        assert_eq!(top(&mut c, GL_TEXTURE_MATRIX)[12], 0.0);
        // A unit beyond the conventional ones has no matrix.
        c.active_texture(GL_TEXTURE0 + 9).unwrap();
        assert_eq!(c.push_matrix().unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.get(GL_TEXTURE_MATRIX).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn matrix_ext_modes() {
        let mut c = compat();
        c.with_matrix("glMatrixTranslatefEXT", GL_TEXTURE0 + 2, |c| c.translate("glTranslatef", 5.0, 0.0, 0.0)).unwrap();
        // The matrix mode and the active unit are untouched.
        assert_eq!(c.get(GL_MATRIX_MODE).unwrap().as_slice(), &[crate::Value::Enum(GL_MODELVIEW)]);
        assert_eq!(c.textures.active, 0);
        assert_eq!(c.compat.ff.tex_units[2].matrix.top()[12], 5.0);
        assert_eq!(c.with_matrix("x", 0x1234, |_| Ok(())).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.with_matrix("x", GL_TEXTURE0 + 200, |_| Ok(())).unwrap_err().code, GL_INVALID_ENUM);
    }
}
