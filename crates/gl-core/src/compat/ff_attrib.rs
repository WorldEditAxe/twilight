//! Compatibility capabilities (`ffCap`, with the `glEnable` / `glDisable` / `glIsEnabled` overrides of
//! `src/gl/context-compat.ts`) and the fixed-function part of `glPushAttrib` (`ffSaveAttrib`), port of
//! `src/gl/compat/ff-attrib.ts`.

use super::matrices::MATRIX0_ARB;
use crate::enums::*;
use crate::ff::{TexEnv, TexGenCoord, TexUnitFF, FF_MAX_LIGHTS, TEXGEN_CAPS, TEX_TARGET_CAPS};
use crate::ff::{Fog, LightModel, Material, Vec4};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Capabilities of the compatibility profile handled here (global ones).
pub fn is_ff_cap(cap: GLenum) -> bool {
    matches!(
        cap,
        GL_LIGHTING | GL_COLOR_MATERIAL | GL_NORMALIZE | GL_RESCALE_NORMAL | GL_FOG | GL_ALPHA_TEST | GL_COLOR_SUM | GL_VERTEX_PROGRAM_TWO_SIDE
            | GL_POINT_SPRITE
            // ARB_vertex_program, ARB_fragment_program, ATI_fragment_shader.
            | 0x8620 | 0x8804 | 0x8920
    ) || (GL_LIGHT0..GL_LIGHT0 + FF_MAX_LIGHTS as u32).contains(&cap)
}

/// Every global compatibility capability (`FF_CAPS`).
pub fn ff_caps() -> Vec<GLenum> {
    let mut v = vec![
        GL_LIGHTING, GL_COLOR_MATERIAL, GL_NORMALIZE, GL_RESCALE_NORMAL, GL_FOG, GL_ALPHA_TEST, GL_COLOR_SUM, GL_VERTEX_PROGRAM_TWO_SIDE,
        GL_POINT_SPRITE, 0x8620, 0x8804, 0x8920,
    ];
    v.extend((0..FF_MAX_LIGHTS as u32).map(|i| GL_LIGHT0 + i));
    v
}

/// What kind of compatibility capability a `glEnable` argument is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CapKind {
    /// A global one (`FFState::enables`).
    Global,
    /// A texture target enable of the active unit (bit of `TexUnitFF::enabled`).
    Unit(u8),
    /// A texture coordinate generation enable of the active unit (bit of `TexUnitFF::gen_enabled`).
    Gen(u8),
}

fn is_tex_cap(cap: GLenum) -> bool {
    TEX_TARGET_CAPS.contains(&cap) || TEXGEN_CAPS.contains(&cap)
}

/// `CLIENT_ARRAY_CAPS`: client array capabilities, which `glEnable` acts on as `glEnableClientState` in
/// compatibility contexts (as Mesa does).
pub(crate) fn is_client_array_cap(cap: GLenum) -> bool {
    matches!(
        cap,
        GL_VERTEX_ARRAY | GL_NORMAL_ARRAY | GL_COLOR_ARRAY | GL_INDEX_ARRAY | GL_TEXTURE_COORD_ARRAY | GL_EDGE_FLAG_ARRAY | GL_FOG_COORD_ARRAY
            | GL_SECONDARY_COLOR_ARRAY
    )
}

/// `glEnable` / `glDisable` of a compatibility capability (`None`: not one).
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    if !ctx.is_compat() {
        return None;
    }
    if is_client_array_cap(cap) {
        // (Handled earlier in the chain: `client_arrays::set_cap`, as glEnableClientState.)
        return None;
    }
    let cmd = if on { "glEnable" } else { "glDisable" };
    let kind = match ctx.ff_cap(cap, cmd) {
        Err(e) => return Some(Err(e)),
        // (Texture target / generation enables that name no unit state are no-ops.)
        Ok(None) => return if is_tex_cap(cap) { Some(Ok(())) } else { None },
        Ok(Some(k)) => k,
    };
    let unit = ctx.textures.active;
    match kind {
        CapKind::Global => {
            if on {
                ctx.compat.ff.enables.insert(cap);
                if cap == GL_COLOR_MATERIAL {
                    ctx.apply_color_material();
                }
            } else {
                ctx.compat.ff.enables.remove(&cap);
            }
        }
        CapKind::Unit(bit) => {
            if let Some(u) = ctx.compat.ff.tex_units.get_mut(unit) {
                if on {
                    u.enabled |= 1 << bit;
                } else {
                    u.enabled &= !(1 << bit);
                }
            }
        }
        CapKind::Gen(bit) => {
            if let Some(u) = ctx.compat.ff.tex_units.get_mut(unit) {
                if on {
                    u.gen_enabled |= 1 << bit;
                } else {
                    u.gen_enabled &= !(1 << bit);
                }
            }
        }
    }
    Some(Ok(()))
}

/// `glIsEnabled` of a compatibility capability (`None`: not one).
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    if !ctx.is_compat() {
        return None;
    }
    Some(match ctx.ff_cap(cap, "glIsEnabled") {
        Err(e) => {
            // Texture target enables of a unit without state read false without an error.
            if TEX_TARGET_CAPS.contains(&cap) {
                Ok(false)
            } else {
                Err(e)
            }
        }
        Ok(None) => return if is_tex_cap(cap) { Some(Ok(false)) } else { None },
        Ok(Some(CapKind::Global)) => Ok(ctx.compat.ff.enabled(cap)),
        Ok(Some(CapKind::Unit(bit))) => Ok(ctx.compat.ff.tex_units.get(ctx.textures.active).is_some_and(|u| u.enabled & (1 << bit) != 0)),
        Ok(Some(CapKind::Gen(bit))) => Ok(ctx.compat.ff.tex_units.get(ctx.textures.active).is_some_and(|u| u.gen_enabled & (1 << bit) != 0)),
    })
}

impl Context {
    /// `ffCap`: the kind of compatibility capability `cap` is (`Ok(None)`: not one). A texture enable on an
    /// active unit past `GL_MAX_TEXTURE_UNITS` is `GL_INVALID_OPERATION`: such a unit has no fixed-function texturing
    /// state (Piglit gl-2.0-texture-units); `glIsEnabled` of a texture target reads false without an error (as Mesa;
    /// EXT_direct_state_access's indexed queries reach every image unit).
    pub(crate) fn ff_cap(&self, cap: GLenum, cmd: &str) -> GlResult<Option<CapKind>> {
        if !self.is_compat() {
            return Ok(None);
        }
        if is_ff_cap(cap) {
            return Ok(Some(CapKind::Global));
        }
        if is_tex_cap(cap) {
            if self.compat.ff.tex_units.get(self.textures.active).is_none() {
                if cmd != "glIsEnabled" || !TEX_TARGET_CAPS.contains(&cap) {
                    return Err(GlError::invalid_operation(format!("{cmd}: the active texture unit has no fixed-function texturing state")));
                }
                return Ok(None);
            }
            if let Some(i) = TEX_TARGET_CAPS.iter().position(|&c| c == cap) {
                return Ok(Some(CapKind::Unit(i as u8)));
            }
            let i = TEXGEN_CAPS.iter().position(|&c| c == cap).unwrap_or(0);
            return Ok(Some(CapKind::Gen(i as u8)));
        }
        Ok(None)
    }

    /// The current value of a conventional vertex attribute slot (`attrib::*`) as 4 floats.
    /// (Answered by the current attribute state, `vertex.current`.)
    pub(crate) fn ff_current(&self, slot: usize) -> [f32; 4] {
        use crate::vertex::CurrentAttrib as C;
        match self.current_attrib(slot) {
            C::Float(v) => v,
            C::Int(v) => v.map(|x| x as f32),
            C::Uint(v) => v.map(|x| x as f32),
            C::Double(v) => v.map(|x| x as f32),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// glPushAttrib / glPopAttrib of the fixed-function state

/// The texture-unit state the TEXTURE_BIT / ENABLE_BIT groups save.
#[derive(Clone, Debug)]
struct UnitSave {
    enabled: u8,
    env: TexEnv,
    lod_bias: f64,
    coord_replace: bool,
    gen_enabled: u8,
    gen: [TexGenCoord; 4],
}

impl UnitSave {
    fn of(u: &TexUnitFF) -> Self {
        UnitSave { enabled: u.enabled, env: u.env.clone(), lod_bias: u.lod_bias, coord_replace: u.coord_replace, gen_enabled: u.gen_enabled, gen: u.gen.clone() }
    }
}

#[derive(Clone, Debug)]
enum Step {
    /// The enable state of these capabilities (`saveEnables`).
    Enables(Vec<(GLenum, bool)>),
    Lighting { lights: Vec<crate::ff::Light>, model: LightModel, materials: [Material; 2], cm_face: u32, cm_mode: u32, shade: u32 },
    Fog(Fog),
    /// TEXTURE_BIT (`all`) or ENABLE_BIT (the enables only).
    Units { saved: Vec<UnitSave>, all: bool },
    Transform { mode: u32, planes: [Vec4; crate::ff::FF_MAX_CLIP_PLANES] },
    ColorBuffer { func: u32, reference: f64, clamp_fragment: u32 },
    Point { point: crate::ff::PointState, replace: Vec<bool> },
    /// `GL_TEXTURE_BIT`: the ATI_envmap_bumpmap rotation matrix (`GL_BUMP_ROT_MATRIX_ATI`, a texture environment parameter).
    Bump([f64; 4]),
}

/// A saved fixed-function attribute group (the result of [`Context::ff_save_attrib`]): restore it with
/// [`Context::ff_restore_attrib`]. The attribute stack of `glPushAttrib` keeps one per saved group.
#[derive(Clone, Debug)]
pub struct FfAttribSnapshot {
    steps: Vec<Step>,
}

impl Context {
    /// `ffSaveAttrib`: saves the fixed-function parts of the `glPushAttrib` groups in `mask` (GL 4.6 compatibility
    /// table 21.x). Covers LIGHTING, FOG, TEXTURE (texture environments, texgen, per-unit enables), TRANSFORM
    /// (matrix mode, clip planes, normalize / rescale), ENABLE (the fixed-function enables), COLOR_BUFFER (alpha test,
    /// fragment color clamp) and POINT (point parameters, sprites).
    pub fn ff_save_attrib(&self, mask: u32) -> FfAttribSnapshot {
        let ff = &self.compat.ff;
        let mut steps = Vec::new();
        let enables = |caps: &[GLenum]| Step::Enables(caps.iter().map(|&c| (c, ff.enabled(c))).collect());
        if mask & GL_LIGHTING_BIT != 0 {
            let mut caps = vec![GL_LIGHTING, GL_COLOR_MATERIAL];
            caps.extend((0..FF_MAX_LIGHTS as u32).map(|i| GL_LIGHT0 + i));
            steps.push(enables(&caps));
            steps.push(Step::Lighting {
                lights: ff.lights.clone(),
                model: ff.light_model.clone(),
                materials: ff.materials.clone(),
                cm_face: ff.color_material_face,
                cm_mode: ff.color_material_mode,
                shade: ff.shade_model,
            });
        }
        if mask & GL_FOG_BIT != 0 {
            steps.push(enables(&[GL_FOG]));
            steps.push(Step::Fog(ff.fog.clone()));
        }
        if mask & GL_TEXTURE_BIT != 0 {
            steps.push(Step::Units { saved: ff.tex_units.iter().map(UnitSave::of).collect(), all: true });
            steps.push(Step::Bump(ff.bump_matrix));
        }
        if mask & GL_TRANSFORM_BIT != 0 {
            steps.push(enables(&[GL_NORMALIZE, GL_RESCALE_NORMAL]));
            steps.push(Step::Transform { mode: ff.matrix_mode, planes: ff.clip_planes });
        }
        if mask & GL_ENABLE_BIT != 0 {
            steps.push(enables(&ff_caps()));
            steps.push(Step::Units { saved: ff.tex_units.iter().map(UnitSave::of).collect(), all: false });
        }
        if mask & GL_COLOR_BUFFER_BIT != 0 {
            steps.push(enables(&[GL_ALPHA_TEST]));
            steps.push(Step::ColorBuffer { func: ff.alpha_func, reference: ff.alpha_ref, clamp_fragment: self.state.fbops.clamp_fragment });
        }
        if mask & GL_POINT_BIT != 0 {
            steps.push(enables(&[GL_POINT_SPRITE]));
            steps.push(Step::Point { point: ff.point.clone(), replace: ff.tex_units.iter().map(|u| u.coord_replace).collect() });
        }
        FfAttribSnapshot { steps }
    }

    /// The restore function of [`Context::ff_save_attrib`] (`glPopAttrib`).
    pub fn ff_restore_attrib(&mut self, snap: &FfAttribSnapshot) {
        for step in &snap.steps {
            match step {
                Step::Enables(list) => {
                    for &(cap, on) in list {
                        if on {
                            self.compat.ff.enables.insert(cap);
                        } else {
                            self.compat.ff.enables.remove(&cap);
                        }
                    }
                }
                Step::Lighting { lights, model, materials, cm_face, cm_mode, shade } => {
                    let ff = &mut self.compat.ff;
                    ff.lights = lights.clone();
                    ff.light_model = model.clone();
                    ff.materials = materials.clone();
                    ff.color_material_face = *cm_face;
                    ff.color_material_mode = *cm_mode;
                    ff.shade_model = *shade;
                }
                Step::Fog(f) => self.compat.ff.fog = f.clone(),
                Step::Units { saved, all } => {
                    for (u, s) in self.compat.ff.tex_units.iter_mut().zip(saved) {
                        u.enabled = s.enabled;
                        u.gen_enabled = s.gen_enabled;
                        if *all {
                            u.env = s.env.clone();
                            u.lod_bias = s.lod_bias;
                            u.coord_replace = s.coord_replace;
                            u.gen = s.gen.clone();
                        }
                    }
                }
                Step::Transform { mode, planes } => {
                    self.compat.ff.matrix_mode = *mode;
                    self.compat.ff.clip_planes = *planes;
                }
                Step::ColorBuffer { func, reference, clamp_fragment } => {
                    self.compat.ff.alpha_func = *func;
                    self.compat.ff.alpha_ref = *reference;
                    self.state.fbops.clamp_fragment = *clamp_fragment;
                }
                Step::Point { point, replace } => {
                    self.compat.ff.point = point.clone();
                    for (u, r) in self.compat.ff.tex_units.iter_mut().zip(replace) {
                        u.coord_replace = *r;
                    }
                }
                Step::Bump(m) => self.compat.ff.bump_matrix = *m,
            }
        }
        self.compat.ff.touch();
    }
}

/// Whether `mode` selects a program matrix (`GL_MATRIX0_ARB ..`).
#[allow(dead_code)]
pub(crate) fn is_program_matrix_mode(mode: GLenum, count: usize) -> bool {
    mode >= MATRIX0_ARB && ((mode - MATRIX0_ARB) as usize) < count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn global_caps() {
        let mut c = compat();
        assert!(!c.is_enabled(GL_LIGHTING).unwrap());
        c.enable(GL_LIGHTING).unwrap();
        c.enable(GL_LIGHT0 + 3).unwrap();
        assert!(c.is_enabled(GL_LIGHTING).unwrap() && c.is_enabled(GL_LIGHT0 + 3).unwrap());
        c.disable(GL_LIGHT0 + 3).unwrap();
        assert!(!c.is_enabled(GL_LIGHT0 + 3).unwrap());
        assert!(c.get(GL_LIGHTING).unwrap().as_slice() == [crate::Value::Bool(true)]);
        for cap in [GL_FOG, GL_ALPHA_TEST, GL_NORMALIZE, GL_RESCALE_NORMAL, GL_COLOR_SUM, GL_POINT_SPRITE, GL_VERTEX_PROGRAM_TWO_SIDE, 0x8620] {
            c.enable(cap).unwrap();
            assert!(c.is_enabled(cap).unwrap(), "{cap:#x}");
        }
        let (mut core, _) = test_context();
        assert_eq!(core.enable(GL_LIGHTING).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn per_unit_texture_enables() {
        let mut c = compat();
        c.enable(GL_TEXTURE_2D).unwrap();
        c.enable(GL_TEXTURE_GEN_T).unwrap();
        assert!(c.is_enabled(GL_TEXTURE_2D).unwrap());
        assert!(c.is_enabled(GL_TEXTURE_GEN_T).unwrap());
        assert!(!c.is_enabled(GL_TEXTURE_GEN_S).unwrap());
        c.active_texture(GL_TEXTURE1).unwrap();
        assert!(!c.is_enabled(GL_TEXTURE_2D).unwrap());
        c.enable(GL_TEXTURE_CUBE_MAP).unwrap();
        c.active_texture(GL_TEXTURE0).unwrap();
        assert!(!c.is_enabled(GL_TEXTURE_CUBE_MAP).unwrap());
        c.disable(GL_TEXTURE_2D).unwrap();
        assert!(!c.is_enabled(GL_TEXTURE_2D).unwrap());
        // A unit past GL_MAX_TEXTURE_UNITS: reads false, changes are errors.
        c.active_texture(GL_TEXTURE0 + 9).unwrap();
        assert!(!c.is_enabled(GL_TEXTURE_2D).unwrap());
        assert_eq!(c.enable(GL_TEXTURE_2D).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.disable(GL_TEXTURE_GEN_S).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.is_enabled(GL_TEXTURE_GEN_S).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn save_and_restore_groups() {
        let mut c = compat();
        c.enable(GL_FOG).unwrap();
        c.fog_f(GL_FOG_DENSITY, 0.5).unwrap();
        c.enable(GL_TEXTURE_2D).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, f64::from(GL_REPLACE)).unwrap();
        c.light_f(GL_LIGHT0, GL_SPOT_EXPONENT, 4.0).unwrap();
        c.matrix_mode(GL_PROJECTION).unwrap();
        let snap = c.ff_save_attrib(GL_FOG_BIT | GL_TEXTURE_BIT | GL_LIGHTING_BIT | GL_TRANSFORM_BIT | GL_ENABLE_BIT);
        c.disable(GL_FOG).unwrap();
        c.disable(GL_TEXTURE_2D).unwrap();
        c.fog_f(GL_FOG_DENSITY, 2.0).unwrap();
        c.tex_env_f(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, f64::from(GL_ADD)).unwrap();
        c.light_f(GL_LIGHT0, GL_SPOT_EXPONENT, 8.0).unwrap();
        c.matrix_mode(GL_TEXTURE).unwrap();
        c.ff_restore_attrib(&snap);
        assert!(c.is_enabled(GL_FOG).unwrap() && c.is_enabled(GL_TEXTURE_2D).unwrap());
        assert_eq!(c.compat.ff.fog.density, 0.5);
        assert_eq!(c.compat.ff.tex_units[0].env.mode, GL_REPLACE);
        assert_eq!(c.compat.ff.lights[0].spot_exponent, 4.0);
        assert_eq!(c.compat.ff.matrix_mode, GL_PROJECTION);
    }

    #[test]
    fn save_restore_color_buffer_and_points() {
        let mut c = compat();
        c.alpha_func(GL_GREATER, 0.25).unwrap();
        c.enable(GL_ALPHA_TEST).unwrap();
        c.clamp_color(GL_CLAMP_FRAGMENT_COLOR, GL_FALSE).unwrap();
        c.point_parameter(GL_POINT_SIZE_MIN, 3.0).unwrap();
        let snap = c.ff_save_attrib(GL_COLOR_BUFFER_BIT | GL_POINT_BIT);
        c.alpha_func(GL_LESS, 0.75).unwrap();
        c.disable(GL_ALPHA_TEST).unwrap();
        c.clamp_color(GL_CLAMP_FRAGMENT_COLOR, GL_TRUE).unwrap();
        c.point_parameter(GL_POINT_SIZE_MIN, 5.0).unwrap();
        c.ff_restore_attrib(&snap);
        assert_eq!((c.compat.ff.alpha_func, c.compat.ff.alpha_ref), (GL_GREATER, 0.25));
        assert!(c.is_enabled(GL_ALPHA_TEST).unwrap());
        assert_eq!(c.state.fbops.clamp_fragment, GL_FALSE);
        assert_eq!(c.compat.ff.point.size_min, 3.0);
    }
}
