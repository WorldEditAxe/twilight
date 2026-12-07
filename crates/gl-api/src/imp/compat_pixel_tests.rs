//! Compatibility pixel commands through the C ABI (pixel maps, stipple, display lists of them, errors).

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
fn pixel_maps_round_trip_and_errors() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let v = [0.0f32, 0.25, 0.5, 1.0];
        glPixelMapfv(GL_PIXEL_MAP_R_TO_R, 4, v.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut f = [9.0f32; 4];
        glGetPixelMapfv(GL_PIXEL_MAP_R_TO_R, f.as_mut_ptr());
        assert_eq!(f, v);
        let mut us = [0u16; 4];
        glGetPixelMapusv(GL_PIXEL_MAP_R_TO_R, us.as_mut_ptr());
        assert_eq!(us, [0, 16384, 32768, 65535]);
        let mut ui = [0u32; 4];
        glGetnPixelMapuiv(GL_PIXEL_MAP_R_TO_R, 16, ui.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(ui[3], u32::MAX);
        // bufSize too small: error, nothing written.
        let mut small = [7u32; 4];
        glGetnPixelMapuiv(GL_PIXEL_MAP_R_TO_R, 12, small.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        assert_eq!(small, [7; 4]);
        let mut n = [0i32];
        glGetIntegerv(GL_PIXEL_MAP_R_TO_R_SIZE, n.as_mut_ptr());
        assert_eq!(n[0], 4);
        glGetIntegerv(GL_MAX_PIXEL_MAP_TABLE, n.as_mut_ptr());
        assert_eq!(n[0], 256);
        // Errors.
        glPixelMapfv(0x1234, 1, v.as_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        glPixelMapfv(GL_PIXEL_MAP_I_TO_I, 3, v.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glPixelMapfv(GL_PIXEL_MAP_R_TO_R, 100000, v.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glPixelMapfv(GL_PIXEL_MAP_R_TO_R, 4, std::ptr::null());
        assert_eq!(err(), GL_INVALID_OPERATION);
        glGetPixelMapfv(0x1234, f.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn polygon_stipple_and_state() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let mut pat = [0u8; 128];
        for (i, b) in pat.iter_mut().enumerate() {
            *b = (i * 3 + 1) as u8;
        }
        glPolygonStipple(pat.as_ptr());
        let mut out = [0u8; 128];
        glGetPolygonStipple(out.as_mut_ptr());
        assert_eq!(out, pat);
        let mut n = [0u8; 127];
        glGetnPolygonStipple(127, n.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        assert_eq!(n, [0; 127]);
        glLineStipple(0, 0xaaaa);
        let mut v = [0i32];
        glGetIntegerv(GL_LINE_STIPPLE_REPEAT, v.as_mut_ptr());
        assert_eq!(v[0], 1);
        glGetIntegerv(GL_LINE_STIPPLE_PATTERN, v.as_mut_ptr());
        assert_eq!(v[0], 0xaaaa);
        glEnable(GL_POLYGON_STIPPLE);
        assert_eq!(glIsEnabled(GL_POLYGON_STIPPLE), 1);
        glClearIndex(3.0);
        glIndexMask(0xff);
        glGetIntegerv(GL_INDEX_WRITEMASK, v.as_mut_ptr());
        assert_eq!(v[0], 0xff);
        assert_eq!(err(), GL_NO_ERROR);
        // Polygon mode per face.
        glPolygonMode(GL_FRONT, GL_LINE);
        let mut m = [0i32; 2];
        glGetIntegerv(GL_POLYGON_MODE, m.as_mut_ptr());
        assert_eq!(m, [GL_LINE as i32, GL_FILL as i32]);
    }
    done(h);
}

#[test]
fn texture_priorities_and_residency() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let mut t = [0u32; 2];
        glGenTextures(2, t.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D, t[0]);
        glBindTexture(GL_TEXTURE_2D, t[1]);
        let mut res = [9u8; 2];
        assert_eq!(glAreTexturesResident(2, t.as_ptr(), res.as_mut_ptr()), 1);
        assert_eq!(res, [9, 9]);
        let p = [2.0f32, 0.5];
        glPrioritizeTextures(2, t.as_ptr(), p.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut f = [0.0f32];
        glBindTexture(GL_TEXTURE_2D, t[0]);
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_PRIORITY, f.as_mut_ptr());
        assert_eq!(f[0], 1.0);
        glBindTexture(GL_TEXTURE_2D, t[1]);
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_PRIORITY, f.as_mut_ptr());
        assert_eq!(f[0], 0.5);
        glAreTexturesResident(1, [12345u32].as_ptr(), res.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glPrioritizeTextures(-1, t.as_ptr(), p.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn compiled_into_display_lists() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let v = [1.0f32, 0.0];
        let mut pat = [0u8; 128];
        pat[0] = 0x81;
        glNewList(1, GL_COMPILE);
        glPixelMapfv(GL_PIXEL_MAP_R_TO_R, 2, v.as_ptr());
        glPolygonStipple(pat.as_ptr());
        glPixelTransferf(GL_RED_SCALE, 4.0);
        glLineStipple(3, 0x0f0f);
        glEndList();
        assert_eq!(err(), GL_NO_ERROR);
        // The list captured the arrays: changing them afterwards does not matter, and nothing ran yet.
        pat[0] = 0;
        let mut n = [0i32];
        glGetIntegerv(GL_PIXEL_MAP_R_TO_R_SIZE, n.as_mut_ptr());
        assert_eq!(n[0], 1);
        glCallList(1);
        assert_eq!(err(), GL_NO_ERROR);
        glGetIntegerv(GL_PIXEL_MAP_R_TO_R_SIZE, n.as_mut_ptr());
        assert_eq!(n[0], 2);
        let mut out = [0u8; 128];
        glGetPolygonStipple(out.as_mut_ptr());
        assert_eq!(out[0], 0x81);
        let mut f = [0.0f32];
        glGetFloatv(GL_RED_SCALE, f.as_mut_ptr());
        assert_eq!(f[0], 4.0);
        glGetIntegerv(GL_LINE_STIPPLE_REPEAT, n.as_mut_ptr());
        assert_eq!(n[0], 3);
    }
    done(h);
}

#[test]
fn core_profile_rejects_the_commands() {
    let h = new_ctx(Profile::Core);
    unsafe {
        let v = [0.0f32];
        glPixelMapfv(GL_PIXEL_MAP_R_TO_R, 1, v.as_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        glPixelTransferf(GL_RED_SCALE, 2.0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glLineStipple(1, 1);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glClearIndex(1.0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glEnable(GL_LINE_STIPPLE);
        assert_eq!(err(), GL_INVALID_ENUM);
        let mut n = [0i32];
        glGetIntegerv(GL_MAX_PIXEL_MAP_TABLE, n.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}
