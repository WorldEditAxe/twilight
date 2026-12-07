//! GL_SGIS_fog_function through the C ABI.

use std::sync::Arc;

use gl_core::enums::*;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_ctx(profile: Profile) -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile, ..ContextAttribs::default() }, 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn done(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

fn err() -> u32 {
    // SAFETY: plain call.
    unsafe { glGetError() }
}

#[test]
fn fog_function_points_are_stored_queried_and_validated() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context; the point arrays hold 2 * n floats.
    unsafe {
        let mut n = 0i32;
        glGetIntegerv(GL_FOG_FUNC_POINTS_SGIS, &mut n);
        assert_eq!((n, err()), (1, GL_NO_ERROR));
        glGetIntegerv(GL_MAX_FOG_FUNC_POINTS_SGIS, &mut n);
        assert_eq!(n, 32);

        let pts = [0.0f32, 1.0, 2.0, 0.5, 4.0, 0.0];
        glFogFuncSGIS(3, pts.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glGetIntegerv(GL_FOG_FUNC_POINTS_SGIS, &mut n);
        assert_eq!(n, 3);
        let mut out = [0f32; 6];
        glGetFogFuncSGIS(out.as_mut_ptr());
        assert_eq!((out, err()), (pts, GL_NO_ERROR));

        let bad = [-1.0f32, 1.0];
        glFogFuncSGIS(1, bad.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        let unordered = [2.0f32, 1.0, 1.0, 0.0];
        glFogFuncSGIS(2, unordered.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        let rising = [0.0f32, 0.0, 1.0, 1.0];
        glFogFuncSGIS(2, rising.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glFogFuncSGIS(-1, pts.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        let many = [0.0f32; 66];
        glFogFuncSGIS(33, many.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);

        glFogi(GL_FOG_MODE, GL_FOG_FUNC_SGIS as i32);
        assert_eq!(err(), GL_NO_ERROR);
        let mut mode = 0i32;
        glGetIntegerv(GL_FOG_MODE, &mut mode);
        assert_eq!(mode as u32, GL_FOG_FUNC_SGIS);
    }
    done(h);
}
