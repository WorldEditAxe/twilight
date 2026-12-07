//! GL_SGIX_list_priority, GL_SGIX_async and GL_SGIX_instruments through the C ABI.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::types::GLboolean;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_ctx() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, 0)
        .expect("context");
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
    let mut v = 0i32;
    // SAFETY: room for one value.
    unsafe { glGetIntegerv(pname, &mut v) };
    v
}

#[test]
fn list_priority_is_clamped_stored_and_queried() {
    let h = new_ctx();
    unsafe {
        let list = glGenLists(1);
        assert_eq!(glIsList(list), GL_TRUE as GLboolean, "a generated list is a display list");
        glNewList(list, GL_COMPILE);
        glEndList();
        let mut p = 0.0f32;
        glGetListParameterfvSGIX(list, GL_LIST_PRIORITY_SGIX, &mut p);
        assert_eq!(p, 1.0, "the initial priority");
        glListParameterfSGIX(list, GL_LIST_PRIORITY_SGIX, 0.25);
        glGetListParameterfvSGIX(list, GL_LIST_PRIORITY_SGIX, &mut p);
        assert_eq!(p, 0.25);
        glListParameterfSGIX(list, GL_LIST_PRIORITY_SGIX, 7.0);
        let mut i = 0i32;
        glGetListParameterivSGIX(list, GL_LIST_PRIORITY_SGIX, &mut i);
        assert_eq!(i, 1, "clamped to 1");
        let v = -3i32;
        glListParameterivSGIX(list, GL_LIST_PRIORITY_SGIX, &v);
        glGetListParameterfvSGIX(list, GL_LIST_PRIORITY_SGIX, &mut p);
        assert_eq!(p, 0.0, "clamped to 0");
        assert_eq!(err(), GL_NO_ERROR);
        glDeleteLists(list, 1);
    }
    done(h);
}

#[test]
fn list_priority_errors_and_undefined_lists() {
    let h = new_ctx();
    unsafe {
        glListParameterfSGIX(0, GL_LIST_PRIORITY_SGIX, 0.5);
        assert_eq!(err(), GL_INVALID_VALUE);
        glListParameterfSGIX(5, GL_LIST_PRIORITY_SGIX + 1, 0.5);
        assert_eq!(err(), GL_INVALID_ENUM);
        let mut p = 0.0f32;
        glGetListParameterfvSGIX(5, GL_LIST_PRIORITY_SGIX, &mut p);
        assert_eq!(err(), GL_NO_ERROR);
        // A priority set on a list that does not exist is not kept.
        glListParameterfSGIX(5, GL_LIST_PRIORITY_SGIX, 0.5);
        glGetListParameterfvSGIX(5, GL_LIST_PRIORITY_SGIX, &mut p);
        assert_eq!(p, 1.0);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn async_markers_complete_in_order_and_reserve_names() {
    let h = new_ctx();
    unsafe {
        let first = glGenAsyncMarkersSGIX(3);
        assert_ne!(first, 0);
        assert_eq!(glIsAsyncMarkerSGIX(first + 2), GL_TRUE as GLboolean);
        assert_eq!(glIsAsyncMarkerSGIX(first + 3), GL_FALSE as GLboolean);
        let second = glGenAsyncMarkersSGIX(1);
        assert_eq!(second, first + 3, "the next free run follows the reserved one");
        glDeleteAsyncMarkersSGIX(first, 3);
        assert_eq!(glIsAsyncMarkerSGIX(first), GL_FALSE as GLboolean);
        assert_eq!(glGenAsyncMarkersSGIX(0), 0);

        glAsyncMarkerSGIX(second);
        assert_eq!(int(GL_ASYNC_MARKER_SGIX), second as i32);
        assert_eq!(glIsAsyncMarkerSGIX(second), GL_TRUE as GLboolean, "in use until reported");
        let mut m = 0u32;
        assert_eq!(glPollAsyncSGIX(&mut m), 1);
        assert_eq!(m, second);
        assert_eq!(glPollAsyncSGIX(&mut m), 0, "nothing else is pending");
        assert_eq!(glFinishAsyncSGIX(&mut m), 0);
        assert_eq!(glIsAsyncMarkerSGIX(second), GL_TRUE as GLboolean, "still reserved");
        glDeleteAsyncMarkersSGIX(second, 1);
        assert_eq!(glIsAsyncMarkerSGIX(second), GL_FALSE as GLboolean);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn instruments_follow_their_state_machine_and_measure_nothing() {
    let h = new_ctx();
    let mut buf = [0i32; 4];
    unsafe {
        glStartInstrumentsSGIX();
        assert_eq!(err(), GL_INVALID_OPERATION, "no buffer");
        glInstrumentsBufferSGIX(-1, buf.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glInstrumentsBufferSGIX(4, buf.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut p: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_INSTRUMENT_BUFFER_POINTER_SGIX, &mut p);
        assert_eq!(p as usize, buf.as_mut_ptr() as usize);
        glStopInstrumentsSGIX(0);
        assert_eq!(err(), GL_INVALID_OPERATION, "stop without start");
        glStartInstrumentsSGIX();
        glStartInstrumentsSGIX();
        assert_eq!(err(), GL_INVALID_OPERATION, "start twice");
        glReadInstrumentsSGIX(0);
        assert_eq!(err(), GL_INVALID_OPERATION, "read while running");
        glStopInstrumentsSGIX(0);
        glReadInstrumentsSGIX(0);
        assert_eq!(err(), GL_NO_ERROR);
        let mut marker = 9i32;
        assert_eq!(glPollInstrumentsSGIX(&mut marker), 0);
        assert_eq!(marker, 9, "no measurement is written");
        assert_eq!(glGetInstrumentsSGIX(), 0);
        assert_eq!(int(GL_INSTRUMENT_MEASUREMENTS_SGIX), 0);
        assert_eq!(buf, [0; 4]);
    }
    done(h);
}
