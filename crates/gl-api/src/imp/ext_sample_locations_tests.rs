//! ARB_sample_locations / NV_sample_locations through the C ABI.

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

fn int(pname: u32) -> i32 {
    let mut v = [-1i32];
    // SAFETY: room for one value.
    unsafe { glGetIntegerv(pname, v.as_mut_ptr()) };
    v[0]
}

/// A framebuffer with a 4-sample renderbuffer at the color attachment, left bound to `GL_FRAMEBUFFER`.
fn ms_fbo() -> u32 {
    // SAFETY: plain calls on fresh names.
    unsafe {
        let (mut rb, mut fb) = ([0u32], [0u32]);
        glGenRenderbuffers(1, rb.as_mut_ptr());
        glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4);
        glGenFramebuffers(1, fb.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
        fb[0]
    }
}

#[test]
fn queries_report_the_limits_and_the_table_size() {
    let h = new_ctx(Profile::Compatibility);
    assert_eq!(int(GL_SAMPLE_LOCATION_SUBPIXEL_BITS_ARB), 4);
    assert_eq!(int(GL_SAMPLE_LOCATION_PIXEL_GRID_WIDTH_ARB), 1);
    assert_eq!(int(GL_SAMPLE_LOCATION_PIXEL_GRID_HEIGHT_ARB), 1);
    assert_eq!(int(GL_PROGRAMMABLE_SAMPLE_LOCATION_TABLE_SIZE_ARB), 32);
    assert_eq!(err(), GL_NO_ERROR);
    // Incomplete (no attachment) framebuffer: the pixel grid reports 0.
    unsafe {
        let mut fb = [0u32];
        glGenFramebuffers(1, fb.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
    }
    assert_eq!(int(GL_SAMPLE_LOCATION_PIXEL_GRID_WIDTH_ARB), 0);
    assert_eq!(int(GL_SAMPLE_LOCATION_PIXEL_GRID_HEIGHT_ARB), 0);
    done(h);
}

#[test]
fn locations_default_to_the_center_and_round_to_sixteenths() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        ms_fbo();
        let mut p = [0i32];
        glGetFramebufferParameteriv(GL_FRAMEBUFFER, GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB, p.as_mut_ptr());
        assert_eq!(p[0], 0);
        let mut v = [0.0f32; 2];
        glGetMultisamplefv(GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB, 3, v.as_mut_ptr());
        assert_eq!(v, [0.5, 0.5]);
        glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB, 1);
        let values = [0.26f32, 0.74];
        glFramebufferSampleLocationsfvARB(GL_FRAMEBUFFER, 1, 1, values.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glGetMultisamplefv(GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB, 1, v.as_mut_ptr());
        assert_eq!(v, [0.25, 0.75]);
        glGetMultisamplefv(GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB, 0, v.as_mut_ptr());
        assert_eq!(v, [0.5, 0.5], "entries outside the set keep the center");
    }
    done(h);
}

#[test]
fn named_and_nv_spellings_set_the_same_table_and_errors_are_reported() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let fb = ms_fbo();
        glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB, 1);
        let values = [0.75f32, 0.25];
        glNamedFramebufferSampleLocationsfvARB(fb, 2, 1, values.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut v = [0.0f32; 2];
        glGetMultisamplefv(GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB, 2, v.as_mut_ptr());
        assert_eq!(v, [0.75, 0.25]);
        glFramebufferSampleLocationsfvNV(GL_FRAMEBUFFER, 0, 1, values.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);

        glFramebufferSampleLocationsfvARB(GL_TEXTURE_2D, 0, 1, values.as_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        glFramebufferSampleLocationsfvARB(GL_FRAMEBUFFER, 30, 3, values.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glNamedFramebufferSampleLocationsfvARB(987654, 0, 1, values.as_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        glGetMultisamplefv(GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB, 32, v.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glEvaluateDepthValuesARB();
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}
