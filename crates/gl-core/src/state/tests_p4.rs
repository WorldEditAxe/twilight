//! Tests of the phase-4 state (enables, viewports, fragment operations, rasterization, queries).

use crate::context::{test_context, test_context_with};
use crate::enums::*;
use crate::query::Value;
use crate::Profile;

fn ints(c: &mut crate::Context, pname: u32) -> Vec<i32> {
    let v = c.get(pname).unwrap();
    let mut o = vec![0; v.len()];
    v.write_i32(&mut o);
    o
}

#[test]
fn initial_values() {
    let (mut c, _) = test_context();
    assert_eq!(ints(&mut c, GL_DEPTH_FUNC), vec![GL_LESS as i32]);
    assert_eq!(ints(&mut c, GL_BLEND_SRC_RGB), vec![GL_ONE as i32]);
    assert_eq!(ints(&mut c, GL_BLEND_DST_ALPHA), vec![GL_ZERO as i32]);
    assert_eq!(ints(&mut c, GL_BLEND_EQUATION_RGB), vec![GL_FUNC_ADD as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_VALUE_MASK), vec![-1]);
    assert_eq!(ints(&mut c, GL_STENCIL_BACK_WRITEMASK), vec![-1]);
    assert_eq!(ints(&mut c, GL_CULL_FACE_MODE), vec![GL_BACK as i32]);
    assert_eq!(ints(&mut c, GL_FRONT_FACE), vec![GL_CCW as i32]);
    assert_eq!(ints(&mut c, GL_POLYGON_MODE), vec![GL_FILL as i32; 2]);
    assert_eq!(ints(&mut c, GL_PROVOKING_VERTEX), vec![GL_LAST_VERTEX_CONVENTION as i32]);
    assert_eq!(ints(&mut c, GL_PATCH_VERTICES), vec![3]);
    assert_eq!(ints(&mut c, GL_LOGIC_OP_MODE), vec![GL_COPY as i32]);
    assert_eq!(ints(&mut c, GL_SAMPLE_MASK_VALUE), vec![-1]);
    assert_eq!(ints(&mut c, GL_DEPTH_RANGE), vec![0, i32::MAX]);
    assert_eq!(c.is_enabled(GL_BLEND_ADVANCED_COHERENT_KHR), Ok(true));
    assert_eq!(c.get(GL_BLEND).unwrap().as_slice(), &[Value::Bool(false)]);
}

#[test]
fn blend_and_masks_indexed() {
    let (mut c, _) = test_context();
    c.blend_func_indexed(2, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA).unwrap();
    assert_eq!(c.state.frag.blend[2].src_rgb, GL_SRC_ALPHA);
    assert_eq!(c.state.frag.blend[1].src_rgb, GL_ONE);
    c.blend_func(GL_DST_COLOR, GL_ZERO).unwrap();
    assert!(c.state.frag.blend.iter().all(|b| b.src_rgb == GL_DST_COLOR));
    assert_eq!(c.blend_func(GL_DST_COLOR, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.blend_func_indexed(8, GL_ONE, GL_ONE).unwrap_err().code, GL_INVALID_VALUE);
    c.enable_indexed(GL_BLEND, 3, true).unwrap();
    assert_eq!(c.is_enabled_indexed(GL_BLEND, 3), Ok(true));
    assert_eq!(c.is_enabled(GL_BLEND), Ok(false));
    c.enable(GL_BLEND).unwrap();
    assert!(c.state.frag.blend.iter().all(|b| b.enabled));
    c.color_mask_indexed(1, false, true, false, true).unwrap();
    let v = c.get_indexed(GL_COLOR_WRITEMASK, 1).unwrap();
    assert_eq!(v.as_slice(), &[Value::Bool(false), Value::Bool(true), Value::Bool(false), Value::Bool(true)]);
    c.blend_equation(GL_MULTIPLY_KHR).unwrap();
    assert_eq!(c.state.frag.blend[0].eq_alpha, GL_MULTIPLY_KHR);
    assert_eq!(c.blend_equation_separate(GL_MULTIPLY_KHR, GL_FUNC_ADD).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn stencil_faces() {
    let (mut c, _) = test_context();
    c.stencil_func_separate(GL_BACK, GL_EQUAL, 3, 0xF).unwrap();
    assert_eq!(ints(&mut c, GL_STENCIL_BACK_FUNC), vec![GL_EQUAL as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_FUNC), vec![GL_ALWAYS as i32]);
    assert_eq!(c.stencil_op_separate(GL_LEFT, GL_KEEP, GL_KEEP, GL_KEEP).unwrap_err().code, GL_INVALID_ENUM);
    c.stencil_mask_separate(GL_FRONT, 0xF0).unwrap();
    assert_eq!(ints(&mut c, GL_STENCIL_WRITEMASK), vec![0xF0]);
}

#[test]
fn ext_stencil_two_side_sets_the_active_face() {
    let (mut c, _) = test_context();
    // Disabled: the plain commands set both faces, the active face is only recorded.
    c.active_stencil_face(GL_BACK).unwrap();
    assert_eq!(ints(&mut c, GL_ACTIVE_STENCIL_FACE_EXT), vec![GL_BACK as i32]);
    c.stencil_func(GL_LESS, 1, 0xF).unwrap();
    assert_eq!((ints(&mut c, GL_STENCIL_FUNC), ints(&mut c, GL_STENCIL_BACK_FUNC)), (vec![GL_LESS as i32], vec![GL_LESS as i32]));
    // Enabled: they set the active face only.
    c.enable(GL_STENCIL_TEST_TWO_SIDE_EXT).unwrap();
    assert!(c.is_enabled(GL_STENCIL_TEST_TWO_SIDE_EXT).unwrap());
    c.stencil_func(GL_GREATER, 2, 0xFF).unwrap();
    c.stencil_op(GL_INCR, GL_DECR, GL_REPLACE).unwrap();
    c.stencil_mask(0x0F);
    assert_eq!(ints(&mut c, GL_STENCIL_BACK_FUNC), vec![GL_GREATER as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_BACK_PASS_DEPTH_PASS), vec![GL_REPLACE as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_BACK_WRITEMASK), vec![0x0F]);
    // The plain queries follow the active face (the back face here); the front face is untouched.
    assert_eq!(ints(&mut c, GL_STENCIL_FUNC), vec![GL_GREATER as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_PASS_DEPTH_PASS), vec![GL_REPLACE as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_WRITEMASK), vec![0x0F]);
    c.active_stencil_face(GL_FRONT).unwrap();
    assert_eq!(ints(&mut c, GL_STENCIL_FUNC), vec![GL_LESS as i32]);
    assert_eq!(ints(&mut c, GL_STENCIL_WRITEMASK), vec![-1]);
    c.stencil_func(GL_NEVER, 0, 0xFF).unwrap();
    assert_eq!((ints(&mut c, GL_STENCIL_FUNC), ints(&mut c, GL_STENCIL_BACK_FUNC)), (vec![GL_NEVER as i32], vec![GL_GREATER as i32]));
    assert_eq!(c.active_stencil_face(GL_FRONT_AND_BACK).unwrap_err().code, GL_INVALID_ENUM);
    // ES contexts have neither the capability nor the query.
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(es.enable(GL_STENCIL_TEST_TWO_SIDE_EXT).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(es.get(GL_ACTIVE_STENCIL_FACE_EXT).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn viewports_and_scissors() {
    let (mut c, _) = test_context();
    c.viewport_indexed(3, 1.5, 2.0, 10.0, 20.0).unwrap();
    let mut f = [0f32; 4];
    c.get_indexed(GL_VIEWPORT, 3).unwrap().write_f32(&mut f);
    assert_eq!(f, [1.5, 2.0, 10.0, 20.0]);
    assert_eq!(ints(&mut c, GL_VIEWPORT), vec![0, 0, 64, 64]);
    assert_eq!(c.viewport_indexed(16, 0.0, 0.0, 1.0, 1.0).unwrap_err().code, GL_INVALID_VALUE);
    c.enable_indexed(GL_SCISSOR_TEST, 2, true).unwrap();
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(false));
    c.enable(GL_SCISSOR_TEST).unwrap();
    assert!(c.state.vp.scissor_tests.iter().all(|&t| t));
    c.depth_range_indexed(1, -1.0, 0.25).unwrap();
    assert_eq!(c.state.vp.depth_ranges[1], [0.0, 0.25]);
    c.viewport_swizzle(
        0,
        GL_VIEWPORT_SWIZZLE_NEGATIVE_X_NV,
        GL_VIEWPORT_SWIZZLE_POSITIVE_Y_NV,
        GL_VIEWPORT_SWIZZLE_POSITIVE_Z_NV,
        GL_VIEWPORT_SWIZZLE_POSITIVE_W_NV,
    )
    .unwrap();
    assert_eq!(c.viewport_swizzle_bits(0), 1 | (2 << 3) | (4 << 6) | (6 << 9) | (1 << 12));
    assert_eq!(c.viewport_swizzle_bits(1), 0);
}

#[test]
fn raster_validation() {
    let (mut c, _) = test_context();
    assert_eq!(c.line_width(0.0).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.polygon_mode(GL_FRONT, GL_LINE).unwrap_err().code, GL_INVALID_ENUM);
    c.polygon_mode(GL_FRONT_AND_BACK, GL_FILL_RECTANGLE_NV).unwrap();
    assert_eq!(c.patch_parameteri(GL_PATCH_VERTICES, 33).unwrap_err().code, GL_INVALID_VALUE);
    c.patch_parameterfv(GL_PATCH_DEFAULT_INNER_LEVEL, &[2.0, 3.0]).unwrap();
    assert_eq!(ints(&mut c, GL_PATCH_DEFAULT_INNER_LEVEL), vec![2, 3]);
    assert_eq!(c.point_parameter(GL_POINT_SPRITE_COORD_ORIGIN, 1.0).unwrap_err().code, GL_INVALID_ENUM);
    c.point_parameter(GL_POINT_SPRITE_COORD_ORIGIN, GL_LOWER_LEFT as f32).unwrap();
    assert_eq!(c.shading_rate(0).unwrap_err().code, GL_INVALID_ENUM);
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(es.polygon_mode(GL_FRONT_AND_BACK, GL_FILL_RECTANGLE_NV).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(es.enable(GL_DEPTH_BOUNDS_TEST_EXT).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(es.enable(GL_PROGRAM_POINT_SIZE).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn depth_clamp_separate() {
    let (mut c, _) = test_context();
    c.enable(GL_DEPTH_CLAMP).unwrap();
    assert_eq!(c.is_enabled(GL_DEPTH_CLAMP_FAR_AMD), Ok(true));
    c.disable(GL_DEPTH_CLAMP_NEAR_AMD).unwrap();
    assert_eq!(c.is_enabled(GL_DEPTH_CLAMP), Ok(true));
    c.disable(GL_DEPTH_CLAMP_FAR_AMD).unwrap();
    assert_eq!(c.is_enabled(GL_DEPTH_CLAMP), Ok(false));
}
