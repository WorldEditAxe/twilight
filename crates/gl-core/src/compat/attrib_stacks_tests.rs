//! Unit tests of the attribute stacks (`attrib_stacks.rs`, `attrib_core.rs`).

use crate::context::{test_context, test_context_with};
use crate::enums::*;
use crate::query::Value;
use crate::textures::{ParamVariant, TexRef};
use crate::{Context, Profile};

fn compat() -> Context {
    test_context_with(|a| a.profile = Profile::Compatibility).0
}

fn int(c: &mut Context, p: u32) -> i64 {
    match c.get(p).unwrap().as_slice()[0] {
        Value::Int(i) => i,
        Value::Enum(e) => i64::from(e),
        Value::Bool(b) => i64::from(b),
        Value::Float(f) => f as i64,
        ref v => panic!("{v:?}"),
    }
}

fn floats(c: &mut Context, p: u32) -> Vec<f64> {
    c.get(p).unwrap().as_slice().iter().map(|v| match v { Value::Float(f) | Value::Normalized(f) => *f, _ => f64::NAN }).collect()
}

#[test]
fn depth_and_overflow_underflow() {
    let mut c = compat();
    assert_eq!(int(&mut c, GL_MAX_ATTRIB_STACK_DEPTH), 16);
    assert_eq!(int(&mut c, GL_MAX_CLIENT_ATTRIB_STACK_DEPTH), 16);
    assert_eq!(c.pop_attrib().unwrap_err().code, GL_STACK_UNDERFLOW);
    assert_eq!(c.pop_client_attrib().unwrap_err().code, GL_STACK_UNDERFLOW);
    for i in 0..16 {
        c.push_attrib(GL_ALL_ATTRIB_BITS).unwrap();
        assert_eq!(int(&mut c, GL_ATTRIB_STACK_DEPTH), i + 1);
    }
    assert_eq!(c.push_attrib(GL_ALL_ATTRIB_BITS).unwrap_err().code, GL_STACK_OVERFLOW);
    assert_eq!(int(&mut c, GL_ATTRIB_STACK_DEPTH), 16);
    for _ in 0..16 {
        c.pop_attrib().unwrap();
    }
    assert_eq!(c.pop_attrib().unwrap_err().code, GL_STACK_UNDERFLOW);
    for _ in 0..16 {
        c.push_client_attrib(GL_CLIENT_ALL_ATTRIB_BITS).unwrap();
    }
    assert_eq!(int(&mut c, GL_CLIENT_ATTRIB_STACK_DEPTH), 16);
    assert_eq!(c.push_client_attrib(1).unwrap_err().code, GL_STACK_OVERFLOW);
    for _ in 0..16 {
        c.pop_client_attrib().unwrap();
    }
    assert_eq!(int(&mut c, GL_CLIENT_ATTRIB_STACK_DEPTH), 0);
}

#[test]
fn core_profile_rejects_the_commands() {
    let (mut c, _) = test_context();
    assert_eq!(c.push_attrib(1).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.pop_attrib().unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.push_client_attrib(1).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.pop_client_attrib().unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.client_attrib_default_ext(1).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get(GL_ATTRIB_STACK_DEPTH).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn enable_bit_and_group_caps() {
    let mut c = compat();
    c.push_attrib(GL_ENABLE_BIT).unwrap();
    c.enable(GL_BLEND).unwrap();
    c.enable(GL_DEPTH_TEST).unwrap();
    c.enable(GL_LIGHTING).unwrap();
    c.enable(GL_LINE_STIPPLE).unwrap();
    c.disable(GL_DITHER).unwrap();
    c.pop_attrib().unwrap();
    for cap in [GL_BLEND, GL_DEPTH_TEST, GL_LIGHTING, GL_LINE_STIPPLE] {
        assert_eq!(c.is_enabled(cap), Ok(false), "{cap:x}");
    }
    assert_eq!(c.is_enabled(GL_DITHER), Ok(true));
    // Only the group's own capabilities: GL_DEPTH_BUFFER_BIT saves GL_DEPTH_TEST but not GL_BLEND.
    c.push_attrib(GL_DEPTH_BUFFER_BIT).unwrap();
    c.enable(GL_DEPTH_TEST).unwrap();
    c.enable(GL_BLEND).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.is_enabled(GL_DEPTH_TEST), Ok(false));
    assert_eq!(c.is_enabled(GL_BLEND), Ok(true));
}

#[test]
fn depth_stencil_color_viewport_scissor() {
    let mut c = compat();
    c.push_attrib(GL_ALL_ATTRIB_BITS).unwrap();
    c.depth_func(GL_GEQUAL).unwrap();
    c.clear_depth(0.25);
    c.depth_mask(false);
    c.stencil_func(GL_NEVER, 3, 0x7).unwrap();
    c.stencil_op(GL_ZERO, GL_ZERO, GL_ZERO).unwrap();
    c.clear_stencil(9);
    c.clear_color(0.1, 0.2, 0.3, 0.4);
    c.color_mask(false, true, false, true);
    c.blend_func(GL_SRC_ALPHA, GL_ONE).unwrap();
    c.logic_op(GL_XOR).unwrap();
    c.viewport(1.0, 2.0, 3.0, 4.0).unwrap();
    c.scissor(5, 6, 7, 8).unwrap();
    c.hint(GL_LINE_SMOOTH_HINT, GL_NICEST).unwrap();
    c.cull_face(GL_FRONT).unwrap();
    c.front_face(GL_CW).unwrap();
    c.polygon_offset(2.0, 3.0, 0.0);
    c.line_width(2.0).unwrap();
    c.point_size(5.0).unwrap();
    c.sample_coverage(0.5, true);
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(int(&mut c, GL_DEPTH_FUNC), GL_LESS as i64);
    assert_eq!(floats(&mut c, GL_DEPTH_CLEAR_VALUE), vec![1.0]);
    assert_eq!(int(&mut c, GL_DEPTH_WRITEMASK), 1);
    assert_eq!(int(&mut c, GL_STENCIL_FUNC), GL_ALWAYS as i64);
    assert_eq!(int(&mut c, GL_STENCIL_FAIL), GL_KEEP as i64);
    assert_eq!(int(&mut c, GL_STENCIL_CLEAR_VALUE), 0);
    assert_eq!(floats(&mut c, GL_COLOR_CLEAR_VALUE), vec![0.0; 4]);
    assert_eq!(c.state.frag.blend[0].color_mask, [true; 4]);
    assert_eq!(int(&mut c, GL_BLEND_SRC_RGB), GL_ONE as i64);
    assert_eq!(int(&mut c, GL_LOGIC_OP_MODE), GL_COPY as i64);
    assert_eq!(floats(&mut c, GL_VIEWPORT), vec![0.0, 0.0, 64.0, 64.0]);
    assert_eq!(c.state.scissor, [0, 0, 64, 64]);
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(false));
    assert_eq!(int(&mut c, GL_LINE_SMOOTH_HINT), GL_DONT_CARE as i64);
    assert_eq!(int(&mut c, GL_CULL_FACE_MODE), GL_BACK as i64);
    assert_eq!(int(&mut c, GL_FRONT_FACE), GL_CCW as i64);
    assert_eq!(floats(&mut c, GL_POLYGON_OFFSET_FACTOR), vec![0.0]);
    assert_eq!(floats(&mut c, GL_LINE_WIDTH), vec![1.0]);
    assert_eq!(floats(&mut c, GL_POINT_SIZE), vec![1.0]);
    assert_eq!(floats(&mut c, GL_SAMPLE_COVERAGE_VALUE), vec![1.0]);
}

#[test]
fn groups_only_restore_their_own_state() {
    let mut c = compat();
    c.push_attrib(GL_VIEWPORT_BIT).unwrap();
    c.viewport(1.0, 2.0, 3.0, 4.0).unwrap();
    c.clear_color(1.0, 1.0, 1.0, 1.0);
    c.pop_attrib().unwrap();
    assert_eq!(floats(&mut c, GL_VIEWPORT), vec![0.0, 0.0, 64.0, 64.0]);
    assert_eq!(floats(&mut c, GL_COLOR_CLEAR_VALUE), vec![1.0; 4]);
    // Nested: the inner pop restores the inner values.
    c.push_attrib(GL_COLOR_BUFFER_BIT).unwrap();
    c.clear_color(0.5, 0.5, 0.5, 0.5);
    c.push_attrib(GL_COLOR_BUFFER_BIT).unwrap();
    c.clear_color(0.25, 0.25, 0.25, 0.25);
    c.pop_attrib().unwrap();
    assert_eq!(floats(&mut c, GL_COLOR_CLEAR_VALUE), vec![0.5; 4]);
    c.pop_attrib().unwrap();
    assert_eq!(floats(&mut c, GL_COLOR_CLEAR_VALUE), vec![1.0; 4]);
}

#[test]
fn fixed_function_legacy_and_list_groups() {
    let mut c = compat();
    c.push_attrib(GL_ALL_ATTRIB_BITS).unwrap();
    c.enable(GL_LIGHTING).unwrap();
    c.enable(GL_FOG).unwrap();
    c.enable(GL_POLYGON_STIPPLE).unwrap();
    c.polygon_mode(GL_FRONT, GL_LINE).unwrap();
    c.clear_index(4.0).unwrap();
    c.list_base(77).unwrap();
    c.matrix_mode(GL_PROJECTION).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.is_enabled(GL_LIGHTING), Ok(false));
    assert_eq!(c.is_enabled(GL_FOG), Ok(false));
    assert_eq!(c.is_enabled(GL_POLYGON_STIPPLE), Ok(false));
    assert_eq!(c.polygon_modes(), [GL_FILL, GL_FILL]);
    assert_eq!(floats(&mut c, GL_INDEX_CLEAR_VALUE), vec![0.0]);
    assert_eq!(int(&mut c, GL_LIST_BASE), 0);
    assert_eq!(int(&mut c, GL_MATRIX_MODE), GL_MODELVIEW as i64);
}

#[test]
fn current_attributes() {
    let mut c = compat();
    c.push_attrib(GL_CURRENT_BIT).unwrap();
    c.vertex.current[crate::vertex::ff_attrib::COLOR] = crate::vertex::CurrentAttrib::Float([0.5, 0.0, 0.0, 1.0]);
    c.pop_attrib().unwrap();
    assert_eq!(c.vertex.current[crate::vertex::ff_attrib::COLOR], crate::vertex::CurrentAttrib::Float([1.0; 4]));
}

#[test]
fn texture_bindings_and_parameters() {
    let mut c = compat();
    let names = c.gen_textures(2).unwrap();
    c.bind_texture(GL_TEXTURE_2D, names[0]).unwrap();
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_NEAREST as f64], ParamVariant::I).unwrap();
    c.push_attrib(GL_TEXTURE_BIT).unwrap();
    c.active_texture(GL_TEXTURE0 + 3).unwrap();
    c.bind_texture(GL_TEXTURE_2D, names[1]).unwrap();
    c.active_texture(GL_TEXTURE0).unwrap();
    c.bind_texture(GL_TEXTURE_2D, names[1]).unwrap();
    c.tex_parameter(TexRef::Named(names[1]), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I).unwrap();
    c.tex_parameter(TexRef::Named(names[0]), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I).unwrap();
    c.active_texture(GL_TEXTURE0 + 5).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.textures.active, 0);
    assert_eq!(c.textures.bound_name(0, GL_TEXTURE_2D), names[0]);
    assert_eq!(c.textures.bound_name(3, GL_TEXTURE_2D), 0);
    let v = c.get_tex_parameter(TexRef::Named(names[0]), GL_TEXTURE_MIN_FILTER, ParamVariant::Iv).unwrap();
    assert_eq!(v.as_slice(), &[Value::Int(i64::from(GL_NEAREST))]);
    // A texture deleted in the meantime reads as unbound after the pop.
    c.push_attrib(GL_TEXTURE_BIT).unwrap();
    c.delete_textures(&[names[0]]);
    c.pop_attrib().unwrap();
    assert_eq!(c.textures.bound_name(0, GL_TEXTURE_2D), 0);
}

#[test]
fn client_pixel_store_and_vertex_arrays() {
    let mut c = compat();
    let bufs = c.gen_buffers(2).unwrap();
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, bufs[0]).unwrap();
    c.pixel_store(GL_UNPACK_ALIGNMENT, 1).unwrap();
    c.push_client_attrib(GL_CLIENT_PIXEL_STORE_BIT).unwrap();
    c.pixel_store(GL_UNPACK_ALIGNMENT, 8).unwrap();
    c.pixel_store(GL_PACK_ROW_LENGTH, 9).unwrap();
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, bufs[1]).unwrap();
    c.pop_client_attrib().unwrap();
    assert_eq!(int(&mut c, GL_UNPACK_ALIGNMENT), 1);
    assert_eq!(int(&mut c, GL_PACK_ROW_LENGTH), 0);
    assert_eq!(c.bound_buffer_name(GL_PIXEL_UNPACK_BUFFER), bufs[0]);
    // Vertex arrays: the VAO state, the element and array buffer bindings, primitive restart.
    c.bind_buffer(GL_ARRAY_BUFFER, bufs[0]).unwrap();
    c.push_client_attrib(GL_CLIENT_VERTEX_ARRAY_BIT).unwrap();
    c.enable_vertex_attrib_array(2, true).unwrap();
    c.bind_buffer(GL_ARRAY_BUFFER, bufs[1]).unwrap();
    c.enable(GL_PRIMITIVE_RESTART).unwrap();
    c.primitive_restart_index(5);
    c.pop_client_attrib().unwrap();
    assert!(!c.vertex.current_vao().attribs[2].enabled);
    assert_eq!(c.bound_buffer_name(GL_ARRAY_BUFFER), bufs[0]);
    assert_eq!(c.is_enabled(GL_PRIMITIVE_RESTART), Ok(false));
    assert_eq!(int(&mut c, GL_PRIMITIVE_RESTART_INDEX), 0);
    // The mask selects the group.
    c.push_client_attrib(GL_CLIENT_PIXEL_STORE_BIT).unwrap();
    c.enable_vertex_attrib_array(2, true).unwrap();
    c.pop_client_attrib().unwrap();
    assert!(c.vertex.current_vao().attribs[2].enabled);
}

#[test]
fn client_attrib_defaults() {
    let mut c = compat();
    let bufs = c.gen_buffers(1).unwrap();
    c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, bufs[0]).unwrap();
    c.bind_buffer(GL_ARRAY_BUFFER, bufs[0]).unwrap();
    c.enable_vertex_attrib_array(1, true).unwrap();
    c.push_client_attrib_default_ext(GL_CLIENT_ALL_ATTRIB_BITS).unwrap();
    assert_eq!(int(&mut c, GL_PACK_ALIGNMENT), 4);
    assert_eq!(c.bound_buffer_name(GL_PIXEL_PACK_BUFFER), 0);
    assert_eq!(c.bound_buffer_name(GL_ARRAY_BUFFER), 0);
    assert!(!c.vertex.current_vao().attribs[1].enabled);
    assert_eq!(int(&mut c, GL_CLIENT_ATTRIB_STACK_DEPTH), 1);
    c.pop_client_attrib().unwrap();
    assert_eq!(int(&mut c, GL_PACK_ALIGNMENT), 1);
    assert_eq!(c.bound_buffer_name(GL_PIXEL_PACK_BUFFER), bufs[0]);
    assert!(c.vertex.current_vao().attribs[1].enabled);
    c.client_attrib_default_ext(GL_CLIENT_PIXEL_STORE_BIT).unwrap();
    assert_eq!(int(&mut c, GL_PACK_ALIGNMENT), 4);
    assert!(c.vertex.current_vao().attribs[1].enabled);
}

#[test]
fn multisample_group_state() {
    let mut c = compat();
    c.push_attrib(GL_MULTISAMPLE_BIT).unwrap();
    c.disable(GL_MULTISAMPLE).unwrap();
    c.enable(GL_SAMPLE_ALPHA_TO_COVERAGE).unwrap();
    c.enable(GL_SAMPLE_ALPHA_TO_ONE).unwrap();
    c.enable(GL_SAMPLE_COVERAGE).unwrap();
    c.enable(GL_SAMPLE_SHADING).unwrap();
    c.enable(GL_SAMPLE_MASK).unwrap();
    c.sample_coverage(0.25, true);
    c.min_sample_shading(0.5);
    c.sample_mask_indexed(0, 0x3).unwrap();
    c.alpha_to_coverage_dither_control(GL_ALPHA_TO_COVERAGE_DITHER_DISABLE_NV).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.is_enabled(GL_MULTISAMPLE), Ok(true));
    for cap in [GL_SAMPLE_ALPHA_TO_COVERAGE, GL_SAMPLE_ALPHA_TO_ONE, GL_SAMPLE_COVERAGE, GL_SAMPLE_SHADING, GL_SAMPLE_MASK] {
        assert_eq!(c.is_enabled(cap), Ok(false), "{cap:#x}");
    }
    assert_eq!(floats(&mut c, GL_SAMPLE_COVERAGE_VALUE), vec![1.0]);
    assert_eq!(c.state.frag.sample_coverage, (1.0, false));
    assert_eq!(floats(&mut c, GL_MIN_SAMPLE_SHADING_VALUE), vec![0.0]);
    assert_eq!(int(&mut c, GL_SAMPLE_MASK_VALUE), -1);
    assert_eq!(c.state.frag.a2c_dither_mode, GL_ALPHA_TO_COVERAGE_DITHER_DEFAULT_NV);
}

#[test]
fn depth_bounds_and_two_sided_stencil() {
    let mut c = compat();
    c.push_attrib(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT).unwrap();
    c.depth_bounds(0.25, 0.5).unwrap();
    c.enable(GL_DEPTH_BOUNDS_TEST_EXT).unwrap();
    c.enable(GL_STENCIL_TEST_TWO_SIDE_EXT).unwrap();
    c.active_stencil_face(GL_BACK).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.state.vp.depth_bounds, [0.0, 1.0]);
    assert_eq!(c.is_enabled(GL_DEPTH_BOUNDS_TEST_EXT), Ok(false));
    assert_eq!(c.is_enabled(GL_STENCIL_TEST_TWO_SIDE_EXT), Ok(false));
    assert_eq!(int(&mut c, GL_ACTIVE_STENCIL_FACE_EXT), GL_FRONT as i64);
}

#[test]
fn color_buffer_draw_buffer_and_vertex_clamp() {
    let mut c = compat();
    c.push_attrib(GL_COLOR_BUFFER_BIT).unwrap();
    c.draw_buffer(GL_FRONT).unwrap();
    c.clamp_color(GL_CLAMP_VERTEX_COLOR, GL_FALSE).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(int(&mut c, GL_DRAW_BUFFER), GL_BACK as i64);
    assert_eq!(int(&mut c, GL_CLAMP_VERTEX_COLOR), GL_TRUE as i64);
}

#[test]
fn pixel_mode_read_buffer_and_provoking_vertex() {
    let mut c = compat();
    c.push_attrib(GL_PIXEL_MODE_BIT).unwrap();
    c.read_buffer(GL_FRONT).unwrap();
    c.push_attrib(GL_LIGHTING_BIT).unwrap();
    c.provoking_vertex(GL_FIRST_VERTEX_CONVENTION).unwrap();
    c.pop_attrib().unwrap();
    // The lighting entry has no read buffer: the pixel one is still pushed underneath.
    assert_eq!(int(&mut c, GL_PROVOKING_VERTEX), GL_LAST_VERTEX_CONVENTION as i64);
    assert_eq!(int(&mut c, GL_READ_BUFFER), GL_FRONT as i64);
    c.pop_attrib().unwrap();
    assert_eq!(int(&mut c, GL_READ_BUFFER), GL_BACK as i64);
    assert_eq!(int(&mut c, GL_PROVOKING_VERTEX), GL_LAST_VERTEX_CONVENTION as i64);
}

#[test]
fn viewport_group_swizzles() {
    let mut c = compat();
    c.push_attrib(GL_VIEWPORT_BIT).unwrap();
    c.viewport_swizzle(1, GL_VIEWPORT_SWIZZLE_NEGATIVE_X_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Y_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Z_NV, GL_VIEWPORT_SWIZZLE_NEGATIVE_W_NV).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(
        c.state.vp.swizzles[1],
        [GL_VIEWPORT_SWIZZLE_POSITIVE_X_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Y_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Z_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_W_NV]
    );
}

#[test]
fn texture_group_bump_matrix() {
    let mut c = compat();
    c.push_attrib(GL_TEXTURE_BIT).unwrap();
    c.tex_bump_parameter_fv(GL_BUMP_ROT_MATRIX_ATI, &[0.5, 0.25, -0.25, 0.5]).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.compat.ff.bump_matrix, [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn polygon_stipple_bit_saves_its_enable() {
    let mut c = compat();
    c.push_attrib(GL_POLYGON_STIPPLE_BIT).unwrap();
    c.enable(GL_POLYGON_STIPPLE).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.is_enabled(GL_POLYGON_STIPPLE), Ok(false));
}

#[test]
fn enable_and_scissor_groups_keep_the_scissor_mirror() {
    let mut c = compat();
    c.push_attrib(GL_ENABLE_BIT).unwrap();
    c.enable(GL_SCISSOR_TEST).unwrap();
    assert!(c.state.vp.scissor_tests[0]);
    c.pop_attrib().unwrap();
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(false));
    assert!(!c.state.vp.scissor_tests[0]);
    c.push_attrib(GL_SCISSOR_BIT).unwrap();
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.pop_attrib().unwrap();
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(false));
    assert!(!c.state.vp.scissor_tests[0]);
}

#[test]
fn new_groups_restore_only_their_own_state() {
    let mut c = compat();
    c.push_attrib(GL_PIXEL_MODE_BIT).unwrap();
    c.read_buffer(GL_FRONT).unwrap();
    c.draw_buffer(GL_FRONT).unwrap();
    c.pop_attrib().unwrap();
    // The draw buffer is in GL_COLOR_BUFFER_BIT, which was not pushed.
    assert_eq!(int(&mut c, GL_READ_BUFFER), GL_BACK as i64);
    assert_eq!(int(&mut c, GL_DRAW_BUFFER), GL_FRONT as i64);
}
