//! Tests of the vertex array, transform feedback, query and performance monitor commands through the generated C
//! ABI: pointer handling, output sizes and the alias dispatch.

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

use crate::gen::entry::*;
use crate::runtime;

fn current() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs::default(), 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn release(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn vertex_arrays_and_attribute_queries() {
    let h = current();
    let (mut vao, mut buf) = (0u32, 0u32);
    // SAFETY: every pointer is valid for the call.
    unsafe {
        glGenVertexArrays(1, &mut vao);
        glGenBuffers(1, &mut buf);
        // The core profile needs a bound vertex array.
        glVertexAttribPointer(1, 3, GL_FLOAT, 0, 0, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glBindVertexArray(vao);
        assert_eq!(glIsVertexArray(vao), 1);
        glBindBuffer(GL_ARRAY_BUFFER, buf);
        glBufferData(GL_ARRAY_BUFFER, 64, std::ptr::null(), GL_STATIC_DRAW);
        glVertexAttribPointer(1, 3, GL_UNSIGNED_BYTE, 1, 20, 8usize as *const c_void);
        glEnableVertexAttribArray(1);
        assert_eq!(glGetError(), GL_NO_ERROR);
        let mut v = [0i32; 4];
        glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_SIZE, v.as_mut_ptr());
        glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_STRIDE, v[1..].as_mut_ptr());
        glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_ENABLED, v[2..].as_mut_ptr());
        glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, v[3..].as_mut_ptr());
        assert_eq!(v, [3, 20, 1, buf as i32]);
        let mut p: *mut c_void = std::ptr::null_mut();
        glGetVertexAttribPointerv(1, GL_VERTEX_ATTRIB_ARRAY_POINTER, &mut p);
        assert_eq!(p as usize, 8);
        // The element buffer is part of the vertex array.
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buf);
        let mut e = 0;
        glGetVertexArrayiv(vao, GL_ELEMENT_ARRAY_BUFFER_BINDING, &mut e);
        assert_eq!(e, buf as i32);
        glBindVertexArray(0);
        glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &mut e);
        assert_eq!(e, 0);
        // Current values: float, integer (bits kept) and the alias with the same signature.
        glVertexAttrib4f(2, 1.0, 2.0, 3.0, 4.0);
        let mut f = [0f32; 4];
        glGetVertexAttribfv(2, GL_CURRENT_VERTEX_ATTRIB, f.as_mut_ptr());
        assert_eq!(f, [1.0, 2.0, 3.0, 4.0]);
        glVertexAttribI4ui(3, u32::MAX, 0, 1, 2);
        let mut u = [0u32; 4];
        glGetVertexAttribIuiv(3, GL_CURRENT_VERTEX_ATTRIB, u.as_mut_ptr());
        assert_eq!(u, [u32::MAX, 0, 1, 2]);
        let mut i = [0i32; 4];
        glGetVertexAttribIiv(3, GL_CURRENT_VERTEX_ATTRIB, i.as_mut_ptr());
        assert_eq!(i, [-1, 0, 1, 2]);
        glVertexAttrib2fvARB(4, [5.0f32, 6.0].as_ptr());
        glGetVertexAttribfv(4, GL_CURRENT_VERTEX_ATTRIB, f.as_mut_ptr());
        assert_eq!(f, [5.0, 6.0, 0.0, 1.0]);
        glVertexAttrib4Nub(4, 255, 0, 255, 0);
        glGetVertexAttribfv(4, GL_CURRENT_VERTEX_ATTRIB, f.as_mut_ptr());
        assert_eq!(f, [1.0, 0.0, 1.0, 0.0]);
        glVertexAttribL2d(5, 0.5, 0.25);
        let mut d = [0f64; 4];
        glGetVertexAttribLdv(5, GL_CURRENT_VERTEX_ATTRIB, d.as_mut_ptr());
        assert_eq!(d, [0.5, 0.25, 0.0, 1.0]);
        glVertexAttribP4ui(6, GL_UNSIGNED_INT_2_10_10_10_REV, 1, 1023 | (3 << 30));
        glGetVertexAttribfv(6, GL_CURRENT_VERTEX_ATTRIB, f.as_mut_ptr());
        assert_eq!(f, [1.0, 0.0, 0.0, 1.0]);
        // A null vector is ignored; an invalid index is an error.
        glVertexAttrib4fv(2, std::ptr::null());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glVertexAttrib4f(99, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glDeleteVertexArrays(1, &vao);
        assert_eq!(glIsVertexArray(vao), 0);
    }
    release(h);
}

#[test]
fn transform_feedback_commands() {
    let h = current();
    let mut x = 0u32;
    // SAFETY: every pointer is valid for the call.
    unsafe {
        glGenTransformFeedbacks(1, &mut x);
        glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, x);
        assert_eq!(glIsTransformFeedback(x), 1);
        let mut v = -1;
        glGetIntegerv(GL_TRANSFORM_FEEDBACK_BINDING, &mut v);
        assert_eq!(v, x as i32);
        glGetTransformFeedbackiv(x, GL_TRANSFORM_FEEDBACK_ACTIVE, &mut v);
        assert_eq!(v, 0);
        let mut b = 0u32;
        glGenBuffers(1, &mut b);
        glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 1, b, 16, 32);
        let mut r = [0i32; 1];
        glGetTransformFeedbacki_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, 1, r.as_mut_ptr());
        assert_eq!(r[0], b as i32);
        let mut r64 = 0i64;
        glGetTransformFeedbacki64_v(x, GL_TRANSFORM_FEEDBACK_BUFFER_SIZE, 1, &mut r64);
        assert_eq!(r64, 32);
        glGetInteger64i_v(GL_TRANSFORM_FEEDBACK_BUFFER_START, 1, &mut r64);
        assert_eq!(r64, 16);
        // No program with varyings yet.
        glBeginTransformFeedback(GL_POINTS);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glEndTransformFeedback();
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glDrawTransformFeedback(GL_POINTS, x);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        // Not a program yet (the programs wave is not merged): INVALID_VALUE.
        glTransformFeedbackVaryings(7, 0, std::ptr::null(), GL_INTERLEAVED_ATTRIBS);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        let mut name = [0 as std::ffi::c_char; 8];
        glGetTransformFeedbackVarying(7, 0, 8, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), name.as_mut_ptr());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glDeleteTransformFeedbacks(1, &x);
        assert_eq!(glIsTransformFeedback(x), 0);
    }
    release(h);
}

#[test]
fn query_commands() {
    let h = current();
    let mut q = 0u32;
    // SAFETY: every pointer is valid for the call.
    unsafe {
        glGenQueries(1, &mut q);
        assert_eq!(glIsQuery(q), 0);
        glBeginQuery(GL_PRIMITIVES_GENERATED, q);
        let mut v = -1;
        glGetQueryiv(GL_PRIMITIVES_GENERATED, GL_CURRENT_QUERY, &mut v);
        assert_eq!(v, q as i32);
        glGetQueryObjectiv(q, GL_QUERY_RESULT, &mut v);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glEndQuery(GL_PRIMITIVES_GENERATED);
        assert_eq!(glIsQuery(q), 1);
        let mut r = 99u64;
        glGetQueryObjectui64v(q, GL_QUERY_RESULT, &mut r);
        assert_eq!(r, 0);
        let mut a = 0u32;
        glGetQueryObjectuivEXT(q, GL_QUERY_RESULT_AVAILABLE, &mut a);
        assert_eq!(a, 1);
        glGetQueryiv(GL_TIME_ELAPSED, GL_QUERY_COUNTER_BITS, &mut v);
        assert_eq!(v, 64);
        // glQueryCounter, then the timestamp reads as a plausible clock.
        let mut t = 0u32;
        glGenQueries(1, &mut t);
        glQueryCounter(t, GL_TIMESTAMP);
        let mut ts = 0i64;
        glGetQueryObjecti64v(t, GL_QUERY_RESULT, &mut ts);
        assert!(ts > 1_600_000_000_000_000_000, "{ts}");
        glBeginConditionalRender(q, GL_QUERY_WAIT);
        glEndConditionalRender();
        assert_eq!(glGetError(), GL_NO_ERROR);
        glDeleteQueries(1, &q);
        assert_eq!(glIsQuery(q), 0);
    }
    release(h);
}

#[test]
fn performance_monitor_commands() {
    let h = current();
    // SAFETY: every pointer is valid for the call.
    unsafe {
        let mut n = 0;
        let mut groups = [0u32; 4];
        glGetPerfMonitorGroupsAMD(&mut n, 4, groups.as_mut_ptr());
        assert_eq!((n, groups[0]), (1, 1));
        let mut buf = [0 as std::ffi::c_char; 32];
        let mut len = 0;
        glGetPerfMonitorGroupStringAMD(1, 32, &mut len, buf.as_mut_ptr());
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "Twilight");
        assert_eq!(len, 8);
        // A short buffer truncates and terminates.
        glGetPerfMonitorCounterStringAMD(1, 1, 5, &mut len, buf.as_mut_ptr());
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "draw");
        assert_eq!(len, 4);
        let (mut nc, mut max) = (0, 0);
        let mut counters = [0u32; 8];
        glGetPerfMonitorCountersAMD(1, &mut nc, &mut max, 8, counters.as_mut_ptr());
        assert_eq!((nc, max, &counters[..3]), (3, 3, &[0u32, 1, 2][..]));
        let mut m = 0u32;
        glGenPerfMonitorsAMD(1, &mut m);
        glSelectPerfMonitorCountersAMD(m, 1, 1, 2, [1u32, 2].as_mut_ptr());
        glBeginPerfMonitorAMD(m);
        glEndPerfMonitorAMD(m);
        let mut size = 0u32;
        glGetPerfMonitorCounterDataAMD(m, GL_PERFMON_RESULT_SIZE_AMD, 4, &mut size, std::ptr::null_mut());
        assert_eq!(size, 24);
        let mut data = [0u32; 6];
        let mut written = 0;
        glGetPerfMonitorCounterDataAMD(m, GL_PERFMON_RESULT_AMD, 24, data.as_mut_ptr(), &mut written);
        assert_eq!((written, data[0], data[1]), (24, 1, 1));
        assert_eq!(glGetError(), GL_NO_ERROR);
        // INTEL.
        let mut id = 0u32;
        glGetFirstPerfQueryIdINTEL(&mut id);
        assert_eq!(id, 1);
        let mut handle = 0u32;
        glCreatePerfQueryINTEL(1, &mut handle);
        glBeginPerfQueryINTEL(handle);
        glEndPerfQueryINTEL(handle);
        let mut d = [0u8; 16];
        let mut w = 0u32;
        glGetPerfQueryDataINTEL(handle, 0, 16, d.as_mut_ptr().cast(), &mut w);
        assert_eq!(w, 16);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    release(h);
}

#[test]
fn query_object_commands_are_blocking() {
    for name in ["glGetQueryObjectiv", "glGetQueryObjectuiv", "glGetQueryObjecti64v", "glGetQueryObjectui64v", "glGetQueryBufferObjectuiv"] {
        assert!(crate::gen::commands::BLOCKING.contains(&name), "{name} must be a blocking command");
    }
}
