//! `glGet*` of fixed-function state (the compatibility branch of `getParameter` in `src/gl/context-compat.ts`):
//! matrices (with transposes and stack depths), lighting, fog, alpha test, clip plane limits, color clamping,
//! texture coordinate set queries and the capabilities as booleans.
//!
//! The current vertex attributes (`GL_CURRENT_COLOR`, ...) are answered by their own module
//! (`current_attribs.rs`).

use super::ff_attrib::is_ff_cap;
use crate::enums::*;
use crate::ff::math::{identity, transpose, Mat4};
use crate::ff::{FF_MAX_CLIP_PLANES, FF_MAX_LIGHTS, FF_MAX_TEXTURE_COORDS, FF_MAX_TEXTURE_UNITS, TEXGEN_CAPS, TEX_TARGET_CAPS};
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_COLOR_MATRIX`, `GL_COLOR_MATRIX_STACK_DEPTH`, `GL_MAX_COLOR_MATRIX_STACK_DEPTH`.
const COLOR_MATRIX: u32 = 0x80b1;
const COLOR_MATRIX_STACK_DEPTH: u32 = 0x80b2;
const MAX_COLOR_MATRIX_STACK_DEPTH: u32 = 0x80b3;
/// `GL_CURRENT_RASTER_TEXTURE_COORDS`.
const CURRENT_RASTER_TEXTURE_COORDS: u32 = 0x0B06;

fn mat(m: &Mat4) -> Values {
    Values::new(&m.map(Value::Float))
}

fn floats(v: &[f64]) -> Values {
    let vals: Vec<Value> = v.iter().map(|&x| Value::Float(x)).collect();
    Values::new(&vals)
}

/// RGBA colours: glGetIntegerv converts them as normalized values (GL 4.6 section 2.2.2).
fn norms(v: &[f64]) -> Values {
    let vals: Vec<Value> = v.iter().map(|&x| Value::Normalized(x)).collect();
    Values::new(&vals)
}

/// `glGet*` of compatibility state (`None`: not a compatibility pname).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if let Some(r) = ctx.get_point_state(pname) {
        return Some(r);
    }
    if !ctx.is_compat() {
        return None;
    }
    let active = ctx.textures.active;
    // Texture coordinate set state of an active texture unit at or beyond GL_MAX_TEXTURE_COORDS: INVALID_OPERATION
    // (GL 4.6 compatibility profile; piglit texunits).
    if active >= FF_MAX_TEXTURE_COORDS
        && matches!(pname, GL_TEXTURE_MATRIX | GL_TRANSPOSE_TEXTURE_MATRIX | GL_TEXTURE_STACK_DEPTH | GL_CURRENT_TEXTURE_COORDS | CURRENT_RASTER_TEXTURE_COORDS)
    {
        return Some(Err(GlError::invalid_operation(format!("glGet: the active texture unit {active} has no texture coordinate set"))));
    }
    let ff = &ctx.compat.ff;
    let unit = ff.tex_units.get(active);
    let int = |i: usize| Value::Int(i as i64);
    let one = |v: Value| Some(Ok(Values::new(&[v])));
    match pname {
        GL_MATRIX_MODE => one(Value::Enum(ff.matrix_mode)),
        GL_MODELVIEW_MATRIX => Some(Ok(mat(ff.modelview.top()))),
        GL_PROJECTION_MATRIX => Some(Ok(mat(ff.projection.top()))),
        GL_TEXTURE_MATRIX => Some(Ok(mat(unit.map_or(&identity(), |u| u.matrix.top())))),
        COLOR_MATRIX => Some(Ok(mat(ff.color_matrix.top()))),
        GL_TRANSPOSE_MODELVIEW_MATRIX => Some(Ok(mat(&transpose(ff.modelview.top())))),
        GL_TRANSPOSE_PROJECTION_MATRIX => Some(Ok(mat(&transpose(ff.projection.top())))),
        GL_TRANSPOSE_TEXTURE_MATRIX => Some(Ok(mat(&transpose(unit.map_or(&identity(), |u| u.matrix.top()))))),
        GL_TRANSPOSE_COLOR_MATRIX => Some(Ok(mat(&transpose(ff.color_matrix.top())))),
        GL_MODELVIEW_STACK_DEPTH => one(int(ff.modelview.stack.len())),
        GL_PROJECTION_STACK_DEPTH => one(int(ff.projection.stack.len())),
        GL_TEXTURE_STACK_DEPTH => one(int(unit.map_or(1, |u| u.matrix.stack.len()))),
        COLOR_MATRIX_STACK_DEPTH => one(int(ff.color_matrix.stack.len())),
        GL_MAX_MODELVIEW_STACK_DEPTH => one(int(ff.modelview.max_depth)),
        GL_MAX_PROJECTION_STACK_DEPTH => one(int(ff.projection.max_depth)),
        GL_MAX_TEXTURE_STACK_DEPTH => one(int(ff.tex_units[0].matrix.max_depth)),
        MAX_COLOR_MATRIX_STACK_DEPTH => one(int(ff.color_matrix.max_depth)),
        GL_MAX_LIGHTS => one(int(FF_MAX_LIGHTS)),
        GL_MAX_CLIP_PLANES => one(int(FF_MAX_CLIP_PLANES)),
        GL_MAX_TEXTURE_UNITS => one(int(FF_MAX_TEXTURE_UNITS)),
        GL_MAX_TEXTURE_COORDS => one(int(FF_MAX_TEXTURE_COORDS)),
        GL_SHADE_MODEL => one(Value::Enum(ff.shade_model)),
        GL_LIGHT_MODEL_AMBIENT => Some(Ok(norms(&ff.light_model.ambient))),
        GL_LIGHT_MODEL_LOCAL_VIEWER => one(Value::Bool(ff.light_model.local_viewer)),
        GL_LIGHT_MODEL_TWO_SIDE => one(Value::Bool(ff.light_model.two_side)),
        GL_LIGHT_MODEL_COLOR_CONTROL => one(Value::Enum(ff.light_model.color_control)),
        GL_COLOR_MATERIAL_FACE => one(Value::Enum(ff.color_material_face)),
        GL_COLOR_MATERIAL_PARAMETER => one(Value::Enum(ff.color_material_mode)),
        GL_FOG_MODE => one(Value::Enum(ff.fog.mode)),
        GL_FOG_FUNC_POINTS_SGIS => one(Value::Int(ff.fog.func.len() as i64)),
        GL_DEFORMATIONS_MASK_SGIX => one(Value::Int(i64::from(ff.ffd.mask))),
        GL_NUM_GENERAL_COMBINERS_NV => one(Value::Int(i64::from(ff.combiners.num_general))),
        GL_COLOR_SUM_CLAMP_NV => one(Value::Bool(ff.combiners.clamp)),
        GL_MAX_GENERAL_COMBINERS_NV => one(Value::Int(i64::from(crate::register_combiners::MAX_GENERAL_COMBINERS_NV))),
        // NV_register_combiners: the global constant colors (`glCombinerParameter*NV`).
        GL_CONSTANT_COLOR0_NV | GL_CONSTANT_COLOR1_NV => {
            let i = (pname - GL_CONSTANT_COLOR0_NV) as usize;
            let c: Vec<f64> = ff.combiners.consts[i].iter().map(|&x| f64::from(x)).collect();
            Some(Ok(norms(&c)))
        }
        // NV_register_combiners2 / SGIX_sprite: the sprite state (`glSpriteParameter*SGIX`).
        GL_SPRITE_MODE_SGIX => one(Value::Enum(ff.sprite.mode)),
        GL_SPRITE_AXIS_SGIX => Some(Ok(floats(&ff.sprite.axis))),
        GL_SPRITE_TRANSLATION_SGIX => Some(Ok(floats(&ff.sprite.translation))),
        GL_MAX_DEFORMATION_ORDER_SGIX => one(Value::Int(crate::sgix_ffd::MAX_DEFORMATION_ORDER as i64)),
        GL_MAX_FOG_FUNC_POINTS_SGIS => one(Value::Int(super::fog_clip::MAX_FOG_FUNC_POINTS as i64)),
        GL_FOG_DENSITY => one(Value::Float(ff.fog.density)),
        GL_FOG_START => one(Value::Float(ff.fog.start)),
        GL_FOG_END => one(Value::Float(ff.fog.end)),
        GL_FOG_INDEX => one(Value::Float(ff.fog.index)),
        GL_FOG_COLOR => {
            let c = ctx.clamp_queried(ff.fog.color.to_vec());
            Some(Ok(norms(&c)))
        }
        GL_FOG_COORD_SRC => one(Value::Enum(ff.fog.coord_src)),
        super::fog_clip::FOG_DISTANCE_MODE_NV => one(Value::Enum(ff.fog.distance)),
        GL_ALPHA_TEST_FUNC => one(Value::Enum(ff.alpha_func)),
        GL_ALPHA_TEST_REF => {
            let r = ctx.clamp_queried(vec![ff.alpha_ref]);
            one(Value::Float(r[0]))
        }
        GL_RGBA_MODE => one(Value::Bool(true)),
        GL_INDEX_MODE => one(Value::Bool(false)),
        _ if is_ff_cap(pname) || TEX_TARGET_CAPS.contains(&pname) || TEXGEN_CAPS.contains(&pname) => {
            Some(super::is_enabled(ctx, pname).unwrap_or(Ok(false)).map(|b| Values::new(&[Value::Bool(b)])))
        }
        _ => None,
    }
}

/// Texture unit state `glGet*i_v` / `glGet*Indexed*EXT` read for the unit the index names (EXT_direct_state_access;
/// TS `TEXTURE_UNIT_PNAMES`). The texture bindings are not here: they are GL 4.6 indexed state in every profile.
const TEXTURE_UNIT_PNAMES: [GLenum; 14] = [
    0x0DE0, 0x0DE1, 0x806F, 0x8513, 0x84F5, // TEXTURE_1D, _2D, _3D, _CUBE_MAP, _RECTANGLE
    0x0C60, 0x0C61, 0x0C62, 0x0C63, // TEXTURE_GEN_S/T/R/Q
    0x0BA8, 0x84E5, 0x0BA5, // TEXTURE_MATRIX, TRANSPOSE_TEXTURE_MATRIX, TEXTURE_STACK_DEPTH
    0x0B03, 0x0B06, // CURRENT_TEXTURE_COORDS, CURRENT_RASTER_TEXTURE_COORDS
];

/// Texture coordinate array state: the index selects the client active texture (TS `CLIENT_UNIT_PNAMES`).
const CLIENT_UNIT_PNAMES: [GLenum; 6] = [
    GL_TEXTURE_COORD_ARRAY,
    GL_TEXTURE_COORD_ARRAY_SIZE,
    GL_TEXTURE_COORD_ARRAY_TYPE,
    GL_TEXTURE_COORD_ARRAY_STRIDE,
    GL_TEXTURE_COORD_ARRAY_POINTER,
    GL_TEXTURE_COORD_ARRAY_BUFFER_BINDING,
];

/// `glGet*i_v` of compatibility state (TS `unitIndexed`): texture unit state (the index selects the unit) and
/// texture coordinate array state (the index selects the client active texture).
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let unit = TEXTURE_UNIT_PNAMES.contains(&pname);
    if !unit && !CLIENT_UNIT_PNAMES.contains(&pname) {
        return None;
    }
    const CMD: &str = "glGet*i_v";
    let limit = if unit { crate::textures::MAX_TEXTURE_UNITS } else { FF_MAX_TEXTURE_COORDS };
    if index as usize >= limit {
        return Some(Err(GlError::invalid_value(format!("{CMD}: index {index} out of range"))));
    }
    Some(if unit {
        ctx.with_active_unit(CMD, GL_TEXTURE0 + index, |c| c.get(pname))
    } else {
        ctx.with_client_unit(CMD, index, |c| c.get(pname))
    })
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
    fn limits_and_defaults() {
        let mut c = compat();
        let ints = |c: &mut Context, p| {
            let mut o = [0i32; 4];
            c.get(p).unwrap().write_i32(&mut o);
            o[0]
        };
        assert_eq!(ints(&mut c, GL_MAX_LIGHTS), 8);
        assert_eq!(ints(&mut c, GL_MAX_CLIP_PLANES), 8);
        assert_eq!(ints(&mut c, GL_MAX_TEXTURE_UNITS), 8);
        assert_eq!(ints(&mut c, GL_MAX_TEXTURE_COORDS), 8);
        assert_eq!(ints(&mut c, GL_MAX_MODELVIEW_STACK_DEPTH), 32);
        assert_eq!(ints(&mut c, GL_MAX_PROJECTION_STACK_DEPTH), 32);
        assert_eq!(ints(&mut c, MAX_COLOR_MATRIX_STACK_DEPTH), 10);
        assert_eq!(ints(&mut c, GL_MODELVIEW_STACK_DEPTH), 1);
        assert_eq!(ints(&mut c, GL_SHADE_MODEL), GL_SMOOTH as i32);
        assert_eq!(ints(&mut c, GL_COLOR_MATERIAL_FACE), GL_FRONT_AND_BACK as i32);
        assert_eq!(ints(&mut c, GL_COLOR_MATERIAL_PARAMETER), GL_AMBIENT_AND_DIFFUSE as i32);
        assert_eq!(ints(&mut c, GL_LIGHT_MODEL_COLOR_CONTROL), GL_SINGLE_COLOR as i32);
        let mut amb = [0f32; 4];
        c.get(GL_LIGHT_MODEL_AMBIENT).unwrap().write_f32(&mut amb);
        assert_eq!(amb, [0.2, 0.2, 0.2, 1.0]);
        assert_eq!(c.get(GL_LIGHT_MODEL_TWO_SIDE).unwrap().as_slice(), &[Value::Bool(false)]);
        assert_eq!(c.get(GL_RGBA_MODE).unwrap().as_slice(), &[Value::Bool(true)]);
        assert_eq!(c.get(GL_FOG).unwrap().as_slice(), &[Value::Bool(false)]);
        assert_eq!(c.get(GL_TEXTURE_2D).unwrap().as_slice(), &[Value::Bool(false)]);
        assert_eq!(c.get(GL_ALPHA_TEST_REF).unwrap().as_slice(), &[Value::Float(0.0)]);
        assert_eq!(c.get(GL_COLOR_MATRIX).unwrap().len(), 16);
    }

    /// GL 4.6 section 2.2.2: glGetIntegerv converts RGBA colours, normals and depth ranges as normalized values.
    #[test]
    fn colours_and_normals_query_as_normalized_integers() {
        let mut c = compat();
        let ints = |c: &mut Context, p| {
            let mut o = [0i32; 4];
            c.get(p).unwrap().write_i32(&mut o);
            o
        };
        assert_eq!(ints(&mut c, GL_CURRENT_COLOR), [i32::MAX; 4]);
        assert_eq!(c.get(GL_CURRENT_SECONDARY_COLOR).unwrap().as_slice()[0], Value::Normalized(0.0));
        assert_eq!(ints(&mut c, GL_CURRENT_NORMAL)[2], i32::MAX);
        assert_eq!(c.get(GL_LIGHT_MODEL_AMBIENT).unwrap().as_slice()[3], Value::Normalized(1.0));
        assert_eq!(ints(&mut c, GL_LIGHT_MODEL_AMBIENT)[3], i32::MAX);
        assert_eq!(c.get(GL_FOG_COLOR).unwrap().as_slice()[0], Value::Normalized(0.0));
        assert_eq!(c.get(GL_ACCUM_CLEAR_VALUE).unwrap().as_slice()[0], Value::Normalized(0.0));
        let mut o = [0i32; 2];
        // (The indexed depth range converts as a plain float, as piglit arb_viewport_array-queries expects.)
        c.get_indexed(GL_DEPTH_RANGE, 0).unwrap().write_i32(&mut o);
        assert_eq!(o, [0, 1]);
    }

    #[test]
    fn matrix_queries_and_units() {
        let mut c = compat();
        c.matrix_mode(GL_TEXTURE).unwrap();
        c.active_texture(GL_TEXTURE3).unwrap();
        c.push_matrix().unwrap();
        assert_eq!(c.get(GL_TEXTURE_STACK_DEPTH).unwrap().as_slice(), &[Value::Int(2)]);
        c.active_texture(GL_TEXTURE0).unwrap();
        assert_eq!(c.get(GL_TEXTURE_STACK_DEPTH).unwrap().as_slice(), &[Value::Int(1)]);
        // Units past the coordinate sets: errors.
        c.active_texture(GL_TEXTURE0 + 8).unwrap();
        assert_eq!(c.get(GL_TEXTURE_STACK_DEPTH).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.get(GL_TRANSPOSE_TEXTURE_MATRIX).unwrap_err().code, GL_INVALID_OPERATION);
        // The modelview matrix is still available.
        assert_eq!(c.get(GL_MODELVIEW_MATRIX).unwrap().len(), 16);
        let (mut core, _) = test_context();
        assert_eq!(core.get(GL_MODELVIEW_MATRIX).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(core.get(GL_MAX_LIGHTS).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn indexed_ext_texture_unit_state() {
        let mut c = compat();
        c.active_texture(GL_TEXTURE0 + 7).unwrap();
        let plain = c.get(GL_TEXTURE_1D).unwrap();
        assert_eq!(plain.as_slice(), &[Value::Bool(false)]);
        c.active_texture(GL_TEXTURE0 + 3).unwrap();
        assert_eq!(c.get_indexed(GL_TEXTURE_1D, 7).unwrap().as_slice(), &[Value::Bool(false)]);
        let m = c.get_indexed(GL_TEXTURE_MATRIX, 4).unwrap();
        assert_eq!(m.len(), 16);
        c.active_texture(GL_TEXTURE0 + 4).unwrap();
        let p = c.get(GL_TEXTURE_MATRIX).unwrap();
        assert_eq!(m.as_slice(), p.as_slice());
    }
}
