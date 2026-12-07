//! GL_SGIX_sprite parameters through the C ABI.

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
fn sprite_parameters_and_enable_validate() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context; the arrays hold the values the pnames take.
    unsafe {
        glEnable(GL_SPRITE_SGIX);
        assert_eq!((glIsEnabled(GL_SPRITE_SGIX), err()), (1, GL_NO_ERROR));
        glDisable(GL_SPRITE_SGIX);
        assert_eq!(glIsEnabled(GL_SPRITE_SGIX), 0);

        glSpriteParameteriSGIX(GL_SPRITE_MODE_SGIX, GL_SPRITE_EYE_ALIGNED_SGIX as i32);
        assert_eq!(err(), GL_NO_ERROR);
        glSpriteParameteriSGIX(GL_SPRITE_MODE_SGIX, 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        glSpriteParameterfSGIX(GL_SPRITE_AXIS_SGIX, 1.0);
        assert_eq!(err(), GL_INVALID_ENUM);
        let axis = [1.0f32, 0.0, 0.0];
        glSpriteParameterfvSGIX(GL_SPRITE_AXIS_SGIX, axis.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let t = [0i32, 1, 2];
        glSpriteParameterivSGIX(GL_SPRITE_TRANSLATION_SGIX, t.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glSpriteParameterivSGIX(0x1234, t.as_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}
