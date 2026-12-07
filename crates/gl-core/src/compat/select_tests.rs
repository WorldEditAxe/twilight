//! Tests of the raster position, selection / feedback and accumulation state.

use super::select_feedback::{FbVertex, RenderModeOutput};
use crate::context::test_context_with;
use crate::enums::*;
use crate::readback::ClientMem;
use crate::{Context, Profile};

fn compat() -> Context {
    test_context_with(|a| a.profile = Profile::Compatibility).0
}

fn mem(v: &mut [u32]) -> ClientMem {
    // SAFETY: `v` outlives every use in the tests.
    unsafe { ClientMem::from_raw(v.as_mut_ptr().cast(), v.len() * 4) }
}

#[test]
fn raster_position_transform_and_validity() {
    let mut c = compat();
    c.raster_pos(0.0, 0.0, 0.0, 1.0).unwrap();
    let r = &c.compat.raster;
    assert!(r.valid);
    let vp = c.state.viewport;
    assert_eq!(r.pos, [f64::from(vp[0] + vp[2] / 2.0), f64::from(vp[1] + vp[3] / 2.0), 0.5, 1.0]);
    c.raster_pos(2.0, 0.0, 0.0, 1.0).unwrap();
    assert!(!c.compat.raster.valid);
    c.window_pos(5.0, 6.0, 2.0).unwrap();
    assert!(c.compat.raster.valid);
    assert_eq!(c.compat.raster.pos, [5.0, 6.0, 1.0, 1.0]);
    let (mut core, _) = crate::context::test_context();
    assert_eq!(core.raster_pos(0.0, 0.0, 0.0, 1.0).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn name_stack_errors_only_in_select_mode() {
    let mut c = compat();
    c.load_name(1).unwrap();
    let mut buf = [0u32; 16];
    c.select_buffer(16, Some(mem(&mut buf))).unwrap();
    c.render_mode(GL_SELECT).unwrap();
    assert_eq!(c.load_name(1).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.pop_name().unwrap_err().code, GL_STACK_UNDERFLOW);
    c.push_name(3).unwrap();
    assert_eq!(c.get(GL_NAME_STACK_DEPTH).unwrap().as_slice(), &[crate::Value::Int(1)]);
    assert_eq!(c.select_buffer(4, None).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn selection_hit_from_raster_position() {
    let mut c = compat();
    let mut buf = [0u32; 16];
    assert_eq!(c.render_mode(GL_SELECT).unwrap_err().code, GL_INVALID_OPERATION);
    c.select_buffer(16, Some(mem(&mut buf))).unwrap();
    assert_eq!(c.render_mode(GL_SELECT).unwrap(), 0);
    c.init_names().unwrap();
    c.push_name(7).unwrap();
    c.raster_pos(0.0, 0.0, 0.0, 1.0).unwrap();
    assert_eq!(c.render_mode(GL_RENDER).unwrap(), 1);
    let z = (0.5f64 * 4_294_967_295.0 + 0.5).floor() as u32;
    assert_eq!(&buf[..4], &[1, z, z, 7]);
}

#[test]
fn feedback_tokens_and_overflow() {
    let mut c = compat();
    let mut buf = [0u32; 32];
    c.feedback_buffer(32, GL_3D, Some(mem(&mut buf))).unwrap();
    c.render_mode(GL_FEEDBACK).unwrap();
    c.pass_through(1.0).unwrap();
    let st = c.primitive_state();
    let v = |x: f64, y: f64| FbVertex::new([x, y, 0.0, 1.0], [1.0; 4], [0.0, 0.0, 0.0, 1.0]);
    c.render_mode_draw(GL_TRIANGLES, vec![v(-0.5, -0.5), v(0.5, -0.5), v(0.0, 0.5)], st.clone());
    assert_eq!(c.render_mode(GL_RENDER).unwrap(), 13);
    let Some(RenderModeOutput::Feedback(out)) = c.last_render_mode_output() else { panic!("no output") };
    assert_eq!(&out[..4], &[f64::from(GL_PASS_THROUGH_TOKEN), 1.0, f64::from(GL_POLYGON_TOKEN), 3.0]);
    // Overflow: the buffer holds 2 values.
    c.feedback_buffer(2, GL_2D, None).unwrap();
    c.render_mode(GL_FEEDBACK).unwrap();
    c.render_mode_draw(GL_POINTS, vec![v(0.0, 0.0)], st);
    assert_eq!(c.render_mode(GL_RENDER).unwrap(), -1);
}

#[test]
fn accum_validation_and_clear_value() {
    let mut c = compat();
    assert_eq!(c.accum(GL_ADD, 1.0).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.accum(GL_ZERO, 1.0).unwrap_err().code, GL_INVALID_ENUM);
    c.clear_accum(2.0, -3.0, 0.5, 0.0).unwrap();
    assert_eq!(c.compat.accum.clear, [1.0, -1.0, 0.5, 0.0]);
    assert_eq!(c.get(GL_ACCUM_RED_BITS).unwrap().as_slice(), &[crate::Value::Int(0)]);
}

#[test]
fn accum_needs_the_same_draw_and_read_framebuffer_for_every_operation() {
    // GL 4.6 compatibility 17.4.5: INVALID_OPERATION when the draw and read framebuffer bindings differ (not only for
    // ACCUM / LOAD, which read it).
    let mut c = test_context_with(|a| {
        a.profile = Profile::Compatibility;
        a.accum_bits = 16;
    })
    .0;
    let fb = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fb).unwrap();
    for op in [GL_ACCUM, GL_LOAD, GL_ADD, GL_MULT, GL_RETURN] {
        assert_eq!(c.accum(op, 1.0).unwrap_err().code, GL_INVALID_OPERATION, "{op:#x}");
    }
}

#[test]
fn raster_colors_query_as_normalized_values() {
    // RGBA colours convert to integers as normalized values (GL 4.6 section 2.2.2), like GL_CURRENT_COLOR.
    let mut c = compat();
    for pname in [GL_CURRENT_RASTER_COLOR, GL_CURRENT_RASTER_SECONDARY_COLOR] {
        let v = c.get(pname).unwrap();
        assert!(v.as_slice().iter().all(|x| matches!(x, crate::Value::Normalized(_))), "{pname:#x}");
    }
}
