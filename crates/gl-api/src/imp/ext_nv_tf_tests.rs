//! NV_transform_feedback's location-based varying commands through the C ABI.

use std::ffi::{c_char, CStr};
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::types::GLenum;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

const VS: &[u8] = b"#version 450\nlayout(location = 0) in vec4 p;\nout vec4 vA;\nout float vB;\nout vec2 vC[2];\nvoid main() { vA = p; vB = p.x; vC[0] = p.xy; vC[1] = p.zw; gl_Position = p; }\n\0";
const FS: &[u8] = b"#version 450\nin vec4 vA;\nin float vB;\nin vec2 vC[2];\nlayout(location = 0) out vec4 c;\nvoid main() { c = vA + vB + vec4(vC[0], vC[1]); }\n\0";

fn new_ctx() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let attribs = ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() };
    let h = runtime::create_context(adapter, &attribs, 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn done(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

/// Compiles and links the test program (not linked when `link` is false).
///
/// # Safety
/// A context is current.
unsafe fn program(link: bool) -> u32 {
    // SAFETY: the sources are NUL terminated.
    unsafe {
        let vs = glCreateShader(GL_VERTEX_SHADER);
        let src: *const c_char = VS.as_ptr().cast();
        glShaderSource(vs, 1, &src, std::ptr::null());
        glCompileShader(vs);
        let fs = glCreateShader(GL_FRAGMENT_SHADER);
        let src: *const c_char = FS.as_ptr().cast();
        glShaderSource(fs, 1, &src, std::ptr::null());
        glCompileShader(fs);
        let p = glCreateProgram();
        glAttachShader(p, vs);
        glAttachShader(p, fs);
        if link {
            glLinkProgram(p);
        }
        p
    }
}

/// # Safety
/// A context is current.
unsafe fn err() -> u32 {
    // SAFETY: plain call.
    unsafe { glGetError() }
}

/// # Safety
/// A context is current.
unsafe fn location(p: u32, name: &[u8]) -> i32 {
    // SAFETY: the name is NUL terminated.
    unsafe { glGetVaryingLocationNV(p, name.as_ptr().cast()) }
}

#[test]
fn locations_and_active_varyings_of_a_linked_program() {
    let h = new_ctx();
    // SAFETY: plain calls on the current context.
    unsafe {
        let p = program(true);
        let mut ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &mut ok);
        assert_eq!(ok, 1);
        let mut n = 0;
        glGetProgramiv(p, GL_ACTIVE_VARYINGS_NV, &mut n);
        assert!(n >= 3);
        let la = location(p, b"vA\0");
        let lb = location(p, b"vB\0");
        let lc = location(p, b"vC\0");
        assert!(la >= 0 && lb >= 0 && lc >= 0);
        assert_eq!(location(p, b"nope\0"), -1);
        assert_eq!(err(), GL_NO_ERROR);

        let mut len = 0;
        glGetProgramiv(p, GL_ACTIVE_VARYING_MAX_LENGTH_NV, &mut len);
        assert_eq!(len, "gl_Position".len() as i32 + 1);
        assert_eq!(location(p, b"gl_Position\0") >= 0, true);

        // glGetActiveVaryingNV: name, size and type of each varying by index.
        let mut buf = [0 as c_char; 32];
        let (mut length, mut size, mut ty) = (0, 0, 0 as GLenum);
        let mut found = Vec::new();
        for i in 0..n as u32 {
            glGetActiveVaryingNV(p, i, buf.len() as i32, &mut length, &mut size, &mut ty, buf.as_mut_ptr());
            let name = CStr::from_ptr(buf.as_ptr()).to_str().unwrap().to_string();
            if name == "vC" {
                assert_eq!((size, ty), (2, GL_FLOAT_VEC2));
            }
            if name == "vB" {
                assert_eq!((size, ty), (1, GL_FLOAT));
            }
            found.push(name);
        }
        assert!(found.iter().any(|s| s == "vA") && found.iter().any(|s| s == "vC"));
        glGetActiveVaryingNV(p, n as u32, 32, &mut length, &mut size, &mut ty, buf.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        done(h);
    }
}

#[test]
fn unlinked_program_has_no_locations() {
    let h = new_ctx();
    // SAFETY: plain calls on the current context.
    unsafe {
        let p = program(false);
        assert_eq!(location(p, b"vA\0"), -1);
        assert_eq!(err(), GL_INVALID_OPERATION);
        let mut loc = 0;
        glGetTransformFeedbackVaryingNV(p, 0, &mut loc);
        assert_eq!(err(), GL_INVALID_VALUE);
        let locs = [0i32];
        glTransformFeedbackVaryingsNV(p, 1, locs.as_ptr(), GL_INTERLEAVED_ATTRIBS);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glActiveVaryingNV(p, b"vA\0".as_ptr().cast());
        assert_eq!(err(), GL_NO_ERROR);
        glActiveVaryingNV(0x7777, b"vA\0".as_ptr().cast());
        assert_eq!(err(), GL_INVALID_OPERATION);
        done(h);
    }
}

#[test]
fn transform_feedback_varyings_select_by_location() {
    let h = new_ctx();
    // SAFETY: plain calls on the current context.
    unsafe {
        let p = program(true);
        let mut ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &mut ok);
        assert_eq!(ok, 1);
        let (la, lc) = (location(p, b"vA\0"), location(p, b"vC\0"));
        let locs = [la, lc];
        glTransformFeedbackVaryingsNV(p, 2, locs.as_ptr(), GL_INTERLEAVED_ATTRIBS);
        assert_eq!(err(), GL_NO_ERROR);
        let mut loc = -2;
        glGetTransformFeedbackVaryingNV(p, 0, &mut loc);
        assert_eq!((loc, err()), (la, GL_NO_ERROR));
        glGetTransformFeedbackVaryingNV(p, 1, &mut loc);
        assert_eq!(loc, lc);
        glGetTransformFeedbackVaryingNV(p, 2, &mut loc);
        assert_eq!(err(), GL_INVALID_VALUE);

        // The same program captures in the new order by name too (glGetTransformFeedbackVarying).
        let mut name = [0 as c_char; 16];
        let (mut length, mut size, mut ty) = (0, 0, 0 as GLenum);
        glGetTransformFeedbackVarying(p, 1, 16, &mut length, &mut size, &mut ty, name.as_mut_ptr());
        assert_eq!(CStr::from_ptr(name.as_ptr()).to_str().unwrap(), "vC");

        // Errors: a repeated location, a location that names no varying, an unknown buffer mode, too many separate
        // attribs.
        let dup = [la, la];
        glTransformFeedbackVaryingsNV(p, 2, dup.as_ptr(), GL_INTERLEAVED_ATTRIBS);
        assert_eq!(err(), GL_INVALID_OPERATION);
        let bad = [99];
        glTransformFeedbackVaryingsNV(p, 1, bad.as_ptr(), GL_INTERLEAVED_ATTRIBS);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glTransformFeedbackVaryingsNV(p, 1, locs.as_ptr(), 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        let five = [0i32, 0, 0, 0, 0];
        glTransformFeedbackVaryingsNV(p, 5, five.as_ptr(), GL_SEPARATE_ATTRIBS);
        assert_eq!(err(), GL_INVALID_VALUE);
        glTransformFeedbackVaryingsNV(p, -1, locs.as_ptr(), GL_INTERLEAVED_ATTRIBS);
        assert_eq!(err(), GL_INVALID_VALUE);

        // Separate attribs: one buffer per varying; the selection is unchanged by the failed calls.
        glTransformFeedbackVaryingsNV(p, 2, locs.as_ptr(), GL_SEPARATE_ATTRIBS);
        assert_eq!(err(), GL_NO_ERROR);
        let mut mode = 0;
        glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_BUFFER_MODE_NV, &mut mode);
        assert_eq!(mode as GLenum, GL_SEPARATE_ATTRIBS);
        let mut count = 0;
        glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_VARYINGS_NV, &mut count);
        assert_eq!(count, 2);
        done(h);
    }
}

#[test]
fn capture_begins_with_the_selected_varyings() {
    let h = new_ctx();
    // SAFETY: plain calls on the current context.
    unsafe {
        let p = program(true);
        let la = location(p, b"vA\0");
        glUseProgram(p);
        let locs = [la];
        glTransformFeedbackVaryingsNV(p, 1, locs.as_ptr(), GL_INTERLEAVED_ATTRIBS);
        let mut buf = 0;
        glGenBuffers(1, &mut buf);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);
        glBeginTransformFeedback(GL_POINTS);
        assert_eq!(err(), GL_NO_ERROR);
        glEndTransformFeedback();
        assert_eq!(err(), GL_NO_ERROR);
        done(h);
    }
}
