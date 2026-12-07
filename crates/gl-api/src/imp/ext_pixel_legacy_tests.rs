//! GL_HP_image_transform and GL_EXT_pixel_transform parameters through the C ABI.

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
fn image_transform_parameters_set_get_and_validate() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let mut f = 0f32;
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, &mut f);
        assert_eq!((f, err()), (1.0, GL_NO_ERROR));
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, 2.5);
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, &mut f);
        assert_eq!((f, err()), (2.5, GL_NO_ERROR));
        let v = [-30i32];
        glImageTransformParameterivHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_ROTATE_ANGLE_HP, v.as_ptr());
        let mut i = 0i32;
        glGetImageTransformParameterivHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_ROTATE_ANGLE_HP, &mut i);
        assert_eq!((i, err()), (-30, GL_NO_ERROR));
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_MAG_FILTER_HP, GL_CUBIC_HP as f32);
        glGetImageTransformParameterivHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_MAG_FILTER_HP, &mut i);
        assert_eq!((i as u32, err()), (GL_CUBIC_HP, GL_NO_ERROR));
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_MAG_FILTER_HP, GL_AVERAGE_HP as f32);
        assert_eq!(err(), GL_INVALID_ENUM);
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_MIN_FILTER_HP, GL_AVERAGE_HP as f32);
        assert_eq!(err(), GL_NO_ERROR);
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_CUBIC_WEIGHT_HP, 2.0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_CUBIC_WEIGHT_HP, 0.5);
        assert_eq!(err(), GL_NO_ERROR);
        glImageTransformParameterfHP(0x1234, GL_IMAGE_SCALE_X_HP, 1.0);
        assert_eq!(err(), GL_INVALID_ENUM);
        glImageTransformParameterfHP(GL_IMAGE_TRANSFORM_2D_HP, 0x1234, 1.0);
        assert_eq!(err(), GL_INVALID_ENUM);
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, 0x1234, &mut f);
        assert_eq!(err(), GL_INVALID_ENUM);

        glEnable(GL_IMAGE_TRANSFORM_2D_HP);
        assert_eq!((glIsEnabled(GL_IMAGE_TRANSFORM_2D_HP), err()), (1, GL_NO_ERROR));
        glDisable(GL_IMAGE_TRANSFORM_2D_HP);
        assert_eq!(glIsEnabled(GL_IMAGE_TRANSFORM_2D_HP), 0);
    }
    done(h);
}

#[test]
fn pixel_transform_parameters_set_get_and_validate() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let mut i = 0i32;
        glGetPixelTransformParameterivEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MAG_FILTER_EXT, &mut i);
        assert_eq!((i as u32, err()), (GL_NEAREST, GL_NO_ERROR));
        glPixelTransformParameteriEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MIN_FILTER_EXT, GL_AVERAGE_EXT as i32);
        glGetPixelTransformParameterivEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MIN_FILTER_EXT, &mut i);
        assert_eq!((i as u32, err()), (GL_AVERAGE_EXT, GL_NO_ERROR));
        glPixelTransformParameteriEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MAG_FILTER_EXT, GL_AVERAGE_EXT as i32);
        assert_eq!(err(), GL_INVALID_ENUM);
        glPixelTransformParameterfEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_MAG_FILTER_EXT, GL_CUBIC_EXT as f32);
        assert_eq!(err(), GL_NO_ERROR);
        let w = [0.5f32];
        glPixelTransformParameterfvEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_CUBIC_WEIGHT_EXT, w.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        let w = [-0.5f32];
        glPixelTransformParameterfvEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_CUBIC_WEIGHT_EXT, w.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut f = 0f32;
        glGetPixelTransformParameterfvEXT(GL_PIXEL_TRANSFORM_2D_EXT, GL_PIXEL_CUBIC_WEIGHT_EXT, &mut f);
        assert_eq!((f, err()), (-0.5, GL_NO_ERROR));
        glGetPixelTransformParameterfvEXT(0x1234, GL_PIXEL_CUBIC_WEIGHT_EXT, &mut f);
        assert_eq!(err(), GL_INVALID_ENUM);
        glPixelTransformParameteriEXT(GL_PIXEL_TRANSFORM_2D_EXT, 0x1234, 1);
        assert_eq!(err(), GL_INVALID_ENUM);

        // The EXT pixel transform has no enable token.
        glEnable(GL_PIXEL_TRANSFORM_2D_EXT);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn transform_parameters_are_compatibility_only() {
    let h = new_ctx(Profile::Core);
    // SAFETY: plain calls on the current context.
    unsafe {
        glImageTransformParameteriHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, 2);
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

#[test]
fn pixel_transform_matrix_mode_and_stack() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let mode = 0x8338u32;
        glMatrixMode(mode);
        assert_eq!(err(), GL_NO_ERROR);
        glLoadIdentity();
        glTranslatef(1.0, 2.0, 3.0);
        let mut m = [0f32; 16];
        glGetFloatv(mode, m.as_mut_ptr());
        assert_eq!((m[12], m[13], m[14], m[15]), (1.0, 2.0, 3.0, 1.0));
        let mut depth = 0i32;
        glGetIntegerv(0x8336, &mut depth);
        assert_eq!(depth, 1);
        glGetIntegerv(0x8337, &mut depth);
        assert_eq!(depth, 32);
        glPushMatrix();
        glPopMatrix();
        glPopMatrix();
        assert_eq!(err(), GL_STACK_UNDERFLOW);
        glMatrixMode(GL_MODELVIEW);
        let mut mv = [0f32; 16];
        glGetFloatv(GL_MODELVIEW_MATRIX, mv.as_mut_ptr());
        assert_eq!(mv[12], 0.0, "the modelview matrix is unchanged");
        // The EXT pixel transform has no enable token.
        glEnable(GL_PIXEL_TRANSFORM_2D_EXT);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn pixel_zoom_overwrites_the_pixel_matrix_top() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        glPixelZoom(2.0, 3.0);
        assert_eq!(err(), GL_NO_ERROR);
        let mut m = [0f32; 16];
        glGetFloatv(0x8338, m.as_mut_ptr());
        assert_eq!((m[0], m[5], m[12], m[15]), (2.0, 3.0, 0.0, 1.0));
        let mut z = [0f32; 2];
        glGetFloatv(GL_ZOOM_X, z.as_mut_ptr());
        assert_eq!(z[0], 2.0);
        glGetFloatv(GL_ZOOM_Y, z.as_mut_ptr());
        assert_eq!(z[0], 3.0);
        // A matrix operation on the pixel matrix composes with the zoom.
        glMatrixMode(0x8338);
        glTranslatef(1.0, 0.0, 0.0);
        glGetFloatv(0x8338, m.as_mut_ptr());
        // (scale * translate): the translation is scaled by the zoom.
        assert_eq!((m[0], m[12]), (2.0, 2.0));
        glPixelZoom(1.0, 1.0);
        glGetFloatv(0x8338, m.as_mut_ptr());
        assert_eq!((m[0], m[5], m[12]), (1.0, 1.0, 0.0), "PixelZoom overwrites the top");
        glMatrixMode(GL_MODELVIEW);
    }
    done(h);
}
