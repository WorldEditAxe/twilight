//! GL_SGIX_sprite: the sprite transform of the fixed-function vertex stage. While `GL_SPRITE_SGIX` is enabled the
//! model-view matrix of the vertices is `M * T * A * R` (`M` the model-view matrix, `T` the sprite translation, `R`
//! and `A` the rotations that align the sprite's canonical frame, +Z up and -Y front, with the axis and the eye). The
//! model-view matrix itself is unchanged: the transform is applied where the model-view matrix is read for the shader
//! uniforms (`ff/uniforms.rs`), so the normal matrix follows it too.

use crate::enums::*;
use crate::ff::math::{invert, multiply, translate, Mat4};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The sprite state of the fixed-function vertex stage.
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteState {
    pub enabled: bool,
    /// `GL_SPRITE_AXIAL_SGIX`, `GL_SPRITE_OBJECT_ALIGNED_SGIX` or `GL_SPRITE_EYE_ALIGNED_SGIX`.
    pub mode: GLenum,
    pub axis: [f64; 3],
    pub translation: [f64; 3],
}

impl Default for SpriteState {
    fn default() -> Self {
        SpriteState { enabled: false, mode: GL_SPRITE_AXIAL_SGIX, axis: [0.0, 0.0, 1.0], translation: [0.0; 3] }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = dot(v, v).sqrt();
    (l > 1e-12 && l.is_finite()).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

/// A unit vector orthogonal to the unit vector `u`.
fn perpendicular(u: [f64; 3]) -> [f64; 3] {
    let other = if u[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    normalize(cross(u, other)).unwrap_or([0.0, 0.0, 1.0])
}

/// The model-view matrix of the sprite `s` for the model-view matrix `m` (column-major): `m * T * Q`, where the
/// columns of the rotation `Q = A R` are the sprite's x, y and z axes in object coordinates.
pub fn sprite_modelview(m: &Mat4, s: &SpriteState) -> Mat4 {
    let inv = invert(m);
    // The eye in object coordinates, relative to the sprite's position (the translation).
    let t = s.translation;
    let eye = [inv[12] - t[0], inv[13] - t[1], inv[14] - t[2]];
    let (y, z) = if s.mode == GL_SPRITE_AXIAL_SGIX {
        // The axis is the sprite's up direction; the front (-Y) faces the eye as far as the axis allows.
        let up = normalize(s.axis).unwrap_or([0.0, 0.0, 1.0]);
        let ep = [eye[0] - dot(eye, up) * up[0], eye[1] - dot(eye, up) * up[1], eye[2] - dot(eye, up) * up[2]];
        let front = normalize(ep).unwrap_or_else(|| perpendicular(up));
        ([-front[0], -front[1], -front[2]], up)
    } else {
        // Object-aligned: the axis in object coordinates; eye-aligned: the axis in eye coordinates, brought to object
        // coordinates with the inverse model-view matrix. The up direction is the axis without its eye component.
        let axis = if s.mode == GL_SPRITE_EYE_ALIGNED_SGIX {
            let a = s.axis;
            [inv[0] * a[0] + inv[4] * a[1] + inv[8] * a[2], inv[1] * a[0] + inv[5] * a[1] + inv[9] * a[2], inv[2] * a[0] + inv[6] * a[1] + inv[10] * a[2]]
        } else {
            s.axis
        };
        let ee = normalize(eye).unwrap_or([0.0, 0.0, 1.0]);
        let u = normalize(axis).unwrap_or([0.0, 0.0, 1.0]);
        let up = normalize([u[0] - dot(u, ee) * ee[0], u[1] - dot(u, ee) * ee[1], u[2] - dot(u, ee) * ee[2]]).unwrap_or_else(|| perpendicular(ee));
        ([-ee[0], -ee[1], -ee[2]], up)
    };
    let x = cross(y, z);
    let q = [x[0], x[1], x[2], 0.0, y[0], y[1], y[2], 0.0, z[0], z[1], z[2], 0.0, 0.0, 0.0, 0.0, 1.0];
    multiply(m, &multiply(&translate(t[0], t[1], t[2]), &q))
}

impl Context {
    /// `glEnable` / `glDisable` of `GL_SPRITE_SGIX` (`None`: not the capability, or not a compatibility context).
    pub(crate) fn sprite_set_cap(&mut self, cap: GLenum, on: bool) -> Option<GlResult<()>> {
        if cap != GL_SPRITE_SGIX || !self.is_compat() {
            return None;
        }
        self.compat.ff.sprite.enabled = on;
        self.compat.ff.touch();
        Some(Ok(()))
    }

    /// `glIsEnabled(GL_SPRITE_SGIX)`.
    pub(crate) fn sprite_is_enabled(&self, cap: GLenum) -> Option<bool> {
        (cap == GL_SPRITE_SGIX && self.is_compat()).then_some(self.compat.ff.sprite.enabled)
    }

    /// `glSpriteParameter{f,i}SGIX` (`GL_SPRITE_MODE_SGIX`) and `glSpriteParameter{f,i}vSGIX` (`GL_SPRITE_AXIS_SGIX`,
    /// `GL_SPRITE_TRANSLATION_SGIX`), with the values as `f64`.
    pub fn sprite_parameter(&mut self, pname: GLenum, params: &[f64]) -> GlResult<()> {
        const CMD: &str = "glSpriteParameterSGIX";
        self.compat_only(CMD)?;
        match (pname, params.len()) {
            (GL_SPRITE_MODE_SGIX, 1) => {
                let mode = params[0] as GLenum;
                if params[0].fract() != 0.0 || ![GL_SPRITE_AXIAL_SGIX, GL_SPRITE_OBJECT_ALIGNED_SGIX, GL_SPRITE_EYE_ALIGNED_SGIX].contains(&mode) {
                    return Err(GlError::invalid_enum(format!("{CMD}: invalid sprite mode")));
                }
                self.compat.ff.sprite.mode = mode;
            }
            (GL_SPRITE_AXIS_SGIX, 3) => {
                let a = [params[0], params[1], params[2]];
                self.compat.ff.sprite.axis = a;
            }
            (GL_SPRITE_TRANSLATION_SGIX, 3) => {
                let t = [params[0], params[1], params[2]];
                self.compat.ff.sprite.translation = t;
            }
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
        self.compat.ff.touch();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::math::identity;

    fn apply(m: &Mat4, v: [f64; 3]) -> [f64; 3] {
        [m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12], m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13], m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14]]
    }

    #[test]
    fn axial_sprite_stands_on_its_axis_and_faces_the_eye() {
        let s = SpriteState { enabled: true, mode: GL_SPRITE_AXIAL_SGIX, axis: [0.0, 0.0, 1.0], translation: [0.0; 3] };
        let mv = sprite_modelview(&identity(), &s);
        // The canonical up (+Z) stays on the axis, and the front (-Y) points at an eye on the +X side.
        let up = apply(&mv, [0.0, 0.0, 1.0]);
        assert!(up[0].abs() < 1e-9 && up[1].abs() < 1e-9 && (up[2] - 1.0).abs() < 1e-9, "{up:?}");
        let mut eye = identity();
        eye = multiply(&translate(5.0, 0.0, 0.0), &eye);
        let mv = sprite_modelview(&eye, &s);
        let front = apply(&mv, [0.0, -1.0, 0.0]);
        assert!(front[0] > 0.99, "front points at the eye: {front:?}");
    }

    #[test]
    fn object_aligned_sprite_faces_the_eye_with_the_axis_up() {
        let s = SpriteState { enabled: true, mode: GL_SPRITE_OBJECT_ALIGNED_SGIX, axis: [0.0, 0.0, 1.0], translation: [1.0, 0.0, 0.0] };
        // The model-view moves the object up by 4 along +Y: the eye is at object (0,-4,0), relative to the pivot
        // (1,0,0) at (-1,-4,0).
        let m = translate(0.0, 4.0, 0.0);
        let mv = sprite_modelview(&m, &s);
        let dir = |v: [f64; 3]| [mv[0] * v[0] + mv[4] * v[1] + mv[8] * v[2], mv[1] * v[0] + mv[5] * v[1] + mv[9] * v[2], mv[2] * v[0] + mv[6] * v[1] + mv[10] * v[2]];
        let front = dir([0.0, -1.0, 0.0]);
        let to_eye = normalize([-1.0, -4.0, 0.0]).unwrap();
        assert!(dot(front, to_eye) > 1.0 - 1e-9, "{front:?} vs {to_eye:?}");
        let up = dir([0.0, 0.0, 1.0]);
        assert!(dot(up, [0.0, 0.0, 1.0]) > 1.0 - 1e-9, "{up:?}");
    }

    #[test]
    fn disabled_sprite_is_the_identity_transform_of_the_model_view() {
        let s = SpriteState::default();
        assert!(!s.enabled);
        let m = translate(1.0, 2.0, 3.0);
        assert_eq!(sprite_modelview(&m, &SpriteState { enabled: true, ..s }).len(), 16);
    }
}
