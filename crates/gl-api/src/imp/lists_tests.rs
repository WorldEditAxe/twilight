//! Display list tests through the C ABI (compat dispatch, compilation, replay).

use std::ffi::c_void;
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

fn compat() -> u32 {
    new_ctx(Profile::Compatibility)
}

fn done(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

fn err() -> u32 {
    // SAFETY: plain call.
    unsafe { glGetError() }
}

fn clear_color() -> [f32; 4] {
    let mut v = [0.0f32; 4];
    // SAFETY: room for four values.
    unsafe { glGetFloatv(GL_COLOR_CLEAR_VALUE, v.as_mut_ptr()) };
    v
}

fn geti(p: u32) -> i32 {
    let mut v = [0i32; 4];
    // SAFETY: room for the values.
    unsafe { glGetIntegerv(p, v.as_mut_ptr()) };
    v[0]
}

#[test]
fn compile_does_not_execute_call_does() {
    let h = compat();
    unsafe {
        glNewList(1, GL_COMPILE);
        glClearColor(0.1, 0.2, 0.3, 0.4);
        glEndList();
        assert_eq!(clear_color(), [0.0; 4]);
        glCallList(1);
        assert_eq!(clear_color(), [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsList(1), 1);
        assert_eq!(glIsList(2), 0);
    }
    done(h);
}

#[test]
fn compile_and_execute_runs_at_once() {
    let h = compat();
    unsafe {
        glNewList(3, GL_COMPILE_AND_EXECUTE);
        glClearColor(1.0, 0.5, 0.25, 0.0);
        assert_eq!(clear_color(), [1.0, 0.5, 0.25, 0.0]);
        glEndList();
        glClearColor(0.0, 0.0, 0.0, 0.0);
        glCallList(3);
        assert_eq!(clear_color(), [1.0, 0.5, 0.25, 0.0]);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn state_commands_and_nested_lists() {
    let h = compat();
    unsafe {
        glNewList(1, GL_COMPILE);
        glEnable(GL_SCISSOR_TEST);
        glViewport(1, 2, 3, 4);
        glEndList();
        glNewList(2, GL_COMPILE);
        glCallList(1);
        glClearColor(0.5, 0.5, 0.5, 0.5);
        glEndList();
        glCallList(2);
        assert_eq!(glIsEnabled(GL_SCISSOR_TEST), 1);
        let mut vp = [0i32; 4];
        glGetIntegerv(GL_VIEWPORT, vp.as_mut_ptr());
        assert_eq!(vp, [1, 2, 3, 4]);
        assert_eq!(clear_color(), [0.5; 4]);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn list_state_queries() {
    let h = compat();
    unsafe {
        assert_eq!(geti(GL_LIST_INDEX), 0);
        assert_eq!(geti(GL_LIST_MODE), 0);
        assert_eq!(geti(GL_MAX_LIST_NESTING), 64);
        glListBase(77);
        assert_eq!(geti(GL_LIST_BASE), 77);
        glNewList(5, GL_COMPILE_AND_EXECUTE);
        assert_eq!(geti(GL_LIST_INDEX), 5);
        assert_eq!(geti(GL_LIST_MODE) as u32, GL_COMPILE_AND_EXECUTE);
        glEndList();
        assert_eq!(geti(GL_LIST_INDEX), 0);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

fn mk_clear_list(list: u32, v: f32) {
    // SAFETY: plain calls.
    unsafe {
        glNewList(list, GL_COMPILE);
        glClearColor(v, v, v, v);
        glEndList();
    }
}

#[test]
fn call_lists_every_type_and_base() {
    let h = compat();
    for i in 1..=4u32 {
        mk_clear_list(10 + i, i as f32 / 10.0);
    }
    let check = |type_: u32, data: &[u8], want: f32| {
        unsafe {
            glClearColor(0.0, 0.0, 0.0, 0.0);
            glCallLists((data.len() / list_size(type_)) as i32, type_, data.as_ptr().cast::<c_void>());
            assert_eq!(glGetError(), GL_NO_ERROR, "type {type_:#x}");
        }
        assert!((clear_color()[0] - want).abs() < 1e-6, "type {type_:#x}: {:?}", clear_color());
    };
    fn list_size(t: u32) -> usize {
        match t {
            GL_BYTE | GL_UNSIGNED_BYTE => 1,
            GL_SHORT | GL_UNSIGNED_SHORT | GL_2_BYTES => 2,
            GL_3_BYTES => 3,
            _ => 4,
        }
    }
    check(GL_UNSIGNED_BYTE, &[11], 0.1);
    check(GL_BYTE, &[12], 0.2);
    check(GL_UNSIGNED_SHORT, &13u16.to_le_bytes(), 0.3);
    check(GL_SHORT, &14i16.to_le_bytes(), 0.4);
    check(GL_UNSIGNED_INT, &12u32.to_le_bytes(), 0.2);
    check(GL_INT, &13i32.to_le_bytes(), 0.3);
    check(GL_FLOAT, &14.7f32.to_le_bytes(), 0.4);
    check(GL_2_BYTES, &[0, 11], 0.1);
    check(GL_3_BYTES, &[0, 0, 12], 0.2);
    check(GL_4_BYTES, &[0, 0, 0, 13], 0.3);
    // The list base is added to every name.
    unsafe {
        glListBase(10);
        glClearColor(0.0, 0.0, 0.0, 0.0);
        glCallLists(2, GL_UNSIGNED_BYTE, [2u8, 4].as_ptr().cast());
    }
    assert!((clear_color()[0] - 0.4).abs() < 1e-6);
    unsafe {
        // Errors: invalid type, negative n.
        glCallLists(1, GL_DOUBLE, [0u8; 8].as_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glCallLists(-1, GL_BYTE, [0u8; 8].as_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glCallLists(1, GL_BYTE, std::ptr::null());
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn call_lists_inside_a_list_copies_the_names() {
    let h = compat();
    mk_clear_list(1, 0.7);
    let mut names = [1u8];
    unsafe {
        glNewList(9, GL_COMPILE);
        glCallLists(1, GL_UNSIGNED_BYTE, names.as_ptr().cast());
        glEndList();
        names[0] = 2;
        let _ = names[0];
        glCallList(9);
    }
    assert!((clear_color()[0] - 0.7).abs() < 1e-6);
    done(h);
}

#[test]
fn nesting_limit_is_64() {
    let h = compat();
    // A chain of lists 1 -> 2 -> ... -> n, the last one sets the clear color.
    let chain = |n: u32| unsafe {
        for l in 1..n {
            glNewList(l, GL_COMPILE);
            glCallList(l + 1);
            glEndList();
        }
        mk_clear_list(n, 0.9);
        glClearColor(0.0, 0.0, 0.0, 0.0);
        glCallList(1);
    };
    chain(64);
    assert!((clear_color()[0] - 0.9).abs() < 1e-6, "64 levels are executed");
    chain(70);
    assert_eq!(clear_color()[0], 0.0, "deeper calls are ignored");
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn self_recursive_list_terminates() {
    let h = compat();
    unsafe {
        glNewList(1, GL_COMPILE);
        glClearColor(0.3, 0.3, 0.3, 0.3);
        glCallList(1);
        glEndList();
        glCallList(1);
    }
    assert!((clear_color()[0] - 0.3).abs() < 1e-6);
    done(h);
}

#[test]
fn errors() {
    let h = compat();
    unsafe {
        glNewList(0, GL_COMPILE);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glNewList(1, 0x1234);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glEndList();
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glNewList(1, GL_COMPILE);
        glNewList(2, GL_COMPILE);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glEndList();
        assert_eq!(glGenLists(-1), 0);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glDeleteLists(1, -1);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        assert_eq!(glGenLists(0), 0);
        assert_eq!(glGetError(), GL_NO_ERROR);
        // Calling an undefined list does nothing.
        glCallList(999);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn gen_and_delete_lists() {
    let h = compat();
    unsafe {
        let a = glGenLists(3);
        assert_eq!(a, 1);
        assert_eq!(glIsList(1) + glIsList(2) + glIsList(3), 3);
        glNewList(5, GL_COMPILE);
        glEndList();
        assert_eq!(glGenLists(2), 6);
        glDeleteLists(2, 2);
        assert_eq!(glIsList(1), 1);
        assert_eq!(glIsList(2), 0);
        assert_eq!(glIsList(3), 0);
        assert_eq!(glGenLists(2), 2);
        assert_eq!(glGenLists(1), 4);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn pointer_arguments_are_copied_at_compile_time() {
    let h = compat();
    let mut color = [0.1f32, 0.2, 0.3, 0.4];
    let mut tex = 0u32;
    unsafe {
        glGenTextures(1, &mut tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glNewList(1, GL_COMPILE);
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, color.as_ptr());
        glEndList();
        color = [0.9; 4];
        let _ = color;
        glCallList(1);
        let mut out = [0.0f32; 4];
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, out.as_mut_ptr());
        assert_eq!(out, [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn proxy_textures_execute_immediately() {
    let h = compat();
    unsafe {
        glNewList(1, GL_COMPILE);
        glTexImage2D(GL_PROXY_TEXTURE_2D, 0, GL_RGBA8 as i32, 8, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
        glEndList();
        let mut w = 0;
        glGetTexLevelParameteriv(GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &mut w);
        assert_eq!(w, 8, "executed at compile time");
        // A real target is compiled: its (empty) texture is not created during compilation.
        glNewList(2, GL_COMPILE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, [7u8; 16].as_ptr().cast());
        glEndList();
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &mut w);
        assert_eq!(w, 0);
        let _ = glGetError();
    }
    done(h);
}

#[test]
fn begin_end_gating() {
    let h = compat();
    unsafe {
        runtime::with_context(h, |c| c.set_in_begin_end(true)).unwrap();
        glEnable(GL_SCISSOR_TEST);
        // (glGetError is itself not allowed between glBegin and glEnd.)
        runtime::with_context(h, |c| c.set_in_begin_end(false)).unwrap();
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        assert_eq!(glIsEnabled(GL_SCISSOR_TEST), 0);
        // Lists: a command not allowed between glBegin and glEnd is skipped with an error, others run.
        glNewList(1, GL_COMPILE);
        glEnable(GL_SCISSOR_TEST);
        glEndList();
        mk_clear_list(2, 0.5);
        glNewList(3, GL_COMPILE);
        glCallList(1);
        glEndList();
        runtime::with_context(h, |c| c.set_in_begin_end(true)).unwrap();
        glCallList(1);
        glCallList(2);
        runtime::with_context(h, |c| c.set_in_begin_end(false)).unwrap();
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(clear_color(), [0.0; 4]);
        assert_eq!(glIsEnabled(GL_SCISSOR_TEST), 0);
        glCallList(1);
        assert_eq!(glIsEnabled(GL_SCISSOR_TEST), 1);
    }
    done(h);
}

#[test]
fn core_profile_lists_are_invalid() {
    let h = new_ctx(Profile::Core);
    unsafe {
        glNewList(1, GL_COMPILE);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        assert_eq!(glGenLists(1), 0);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glCallList(1);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glEndList();
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        assert_eq!(glIsList(1), 0);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    done(h);
}
