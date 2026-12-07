//! NV/APPLE vertex and pixel range hints and the APPLE/ATI element arrays through the C ABI.

use std::ffi::c_void;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_ctx() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, 0).expect("context");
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
fn vertex_array_range_state_and_release() {
    let h = new_ctx();
    let mem = [0u8; 64];
    unsafe {
        assert_eq!(glIsEnabled(GL_VERTEX_ARRAY_RANGE_NV) as u32, GL_FALSE);
        glEnableClientState(GL_VERTEX_ARRAY_RANGE_NV);
        assert_eq!(glIsEnabled(GL_VERTEX_ARRAY_RANGE_NV) as u32, GL_TRUE);
        glVertexArrayRangeNV(64, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!((int(GL_VERTEX_ARRAY_RANGE_LENGTH_NV), int(GL_VERTEX_ARRAY_RANGE_VALID_NV)), (64, 1));
        let mut p: *mut c_void = std::ptr::null_mut();
        glGetPointerv(GL_VERTEX_ARRAY_RANGE_POINTER_NV, &mut p);
        assert_eq!(p as usize, mem.as_ptr() as usize);
        glVertexArrayRangeNV(0, std::ptr::null());
        assert_eq!((int(GL_VERTEX_ARRAY_RANGE_LENGTH_NV), int(GL_VERTEX_ARRAY_RANGE_VALID_NV)), (0, 0));
        glVertexArrayRangeNV(-1, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_INVALID_VALUE);
        glFlushVertexArrayRangeNV();
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn pixel_data_range_targets_and_lengths() {
    let h = new_ctx();
    let mem = [0u8; 16];
    unsafe {
        glPixelDataRangeNV(GL_READ_PIXEL_DATA_RANGE_NV, 16, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(int(GL_READ_PIXEL_DATA_RANGE_LENGTH_NV), 16);
        glPixelDataRangeNV(GL_TEXTURE_2D, 16, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_INVALID_ENUM);
        glPixelDataRangeNV(GL_WRITE_PIXEL_DATA_RANGE_NV, -4, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_INVALID_VALUE);
        glFlushPixelDataRangeNV(GL_WRITE_PIXEL_DATA_RANGE_NV);
        assert_eq!(err(), GL_NO_ERROR);
        glFlushPixelDataRangeNV(GL_TEXTURE_2D);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn apple_vertex_array_parameter_validates() {
    let h = new_ctx();
    unsafe {
        glVertexArrayParameteriAPPLE(GL_VERTEX_ARRAY_STORAGE_HINT_APPLE, GL_STORAGE_CACHED_APPLE as i32);
        assert_eq!(err(), GL_NO_ERROR);
        glVertexArrayParameteriAPPLE(GL_VERTEX_ARRAY_STORAGE_HINT_APPLE, 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        glVertexArrayParameteriAPPLE(GL_VERTEX_ARRAY_RANGE_LENGTH_APPLE, GL_STORAGE_SHARED_APPLE as i32);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn element_arrays_need_enabling_and_a_pointer() {
    let h = new_ctx();
    let idx = [0u16, 1, 2, 2, 1, 3];
    unsafe {
        glElementPointerAPPLE(GL_UNSIGNED_SHORT, idx.as_ptr() as *const c_void);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(int(GL_ELEMENT_ARRAY_TYPE_APPLE), GL_UNSIGNED_SHORT as i32);
        let mut p: *mut c_void = std::ptr::null_mut();
        glGetPointerv(GL_ELEMENT_ARRAY_POINTER_APPLE, &mut p);
        assert_eq!(p as usize, idx.as_ptr() as usize);
        glDrawElementArrayAPPLE(GL_TRIANGLES, 0, 3);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glElementPointerAPPLE(GL_FLOAT, idx.as_ptr() as *const c_void);
        assert_eq!(err(), GL_INVALID_ENUM);
        glElementPointerAPPLE(GL_UNSIGNED_SHORT, idx.as_ptr() as *const c_void);
        glEnableClientState(GL_ELEMENT_ARRAY_APPLE);
        assert_eq!(glIsEnabled(GL_ELEMENT_ARRAY_APPLE) as u32, GL_TRUE);
        glDrawElementArrayAPPLE(GL_TRIANGLES, -1, 3);
        assert_eq!(err(), GL_INVALID_VALUE);
        glDrawElementArrayAPPLE(GL_TRIANGLES, 0, 3);
        assert_eq!(err(), GL_NO_ERROR);
        glDrawRangeElementArrayAPPLE(GL_TRIANGLES, 0, 3, 3, 3);
        assert_eq!(err(), GL_NO_ERROR);
        let first = [0i32, -1];
        let count = [3i32, 3];
        glMultiDrawElementArrayAPPLE(GL_TRIANGLES, first.as_ptr(), count.as_ptr(), 2);
        assert_eq!(err(), GL_NO_ERROR);
        glDisableClientState(GL_ELEMENT_ARRAY_APPLE);
    }
    done(h);
}

#[test]
fn ati_element_arrays_are_separate_from_apple() {
    let h = new_ctx();
    let idx = [0u8, 1, 2];
    unsafe {
        glElementPointerATI(GL_UNSIGNED_BYTE, idx.as_ptr() as *const c_void);
        assert_eq!(int(GL_ELEMENT_ARRAY_TYPE_ATI), GL_UNSIGNED_BYTE as i32);
        glDrawElementArrayATI(GL_TRIANGLES, 3);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glEnableClientState(GL_ELEMENT_ARRAY_ATI);
        assert_eq!(glIsEnabled(GL_ELEMENT_ARRAY_ATI) as u32, GL_TRUE);
        assert_eq!(glIsEnabled(GL_ELEMENT_ARRAY_APPLE) as u32, GL_FALSE);
        glDrawElementArrayATI(GL_TRIANGLES, 3);
        assert_eq!(err(), GL_NO_ERROR);
        glDrawRangeElementArrayATI(GL_TRIANGLES, 2, 1, 3);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn object_buffers_are_gl_buffers_with_a_usage() {
    let h = new_ctx();
    let data = [7u8; 64];
    unsafe {
        let b = glNewObjectBufferATI(64, data.as_ptr() as *const c_void, GL_STATIC_ATI);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glIsObjectBufferATI(b) as u32, GL_TRUE);
        let mut size = 0i32;
        let mut usage = 0i32;
        glGetObjectBufferivATI(b, GL_OBJECT_BUFFER_SIZE_ATI, &mut size);
        glGetObjectBufferivATI(b, GL_OBJECT_BUFFER_USAGE_ATI, &mut usage);
        assert_eq!((size, usage, err()), (64, GL_STATIC_ATI as i32, GL_NO_ERROR));
        let p = glMapObjectBufferATI(b);
        assert!(!p.is_null());
        assert_eq!(err(), GL_NO_ERROR);
        glUnmapObjectBufferATI(b);
        assert_eq!(err(), GL_NO_ERROR);
        glUpdateObjectBufferATI(b, 0, 4, data.as_ptr() as *const c_void, GL_PRESERVE_ATI);
        assert_eq!(err(), GL_NO_ERROR);
        glUpdateObjectBufferATI(b, 0, 4, data.as_ptr() as *const c_void, 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        glFreeObjectBufferATI(b);
        assert_eq!((glIsObjectBufferATI(b) as u32, err()), (GL_FALSE, GL_NO_ERROR));
        assert!(glMapObjectBufferATI(b).is_null());
        assert_eq!(err(), GL_INVALID_VALUE);
        assert_eq!(glNewObjectBufferATI(8, std::ptr::null(), GL_DYNAMIC_DRAW), 0);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn array_objects_take_their_pointer_from_an_object_buffer() {
    let h = new_ctx();
    unsafe {
        let b = glNewObjectBufferATI(64, std::ptr::null(), GL_DYNAMIC_ATI);
        glArrayObjectATI(GL_VERTEX_ARRAY, 3, GL_FLOAT, 0, b, 16);
        assert_eq!(err(), GL_NO_ERROR);
        let mut buf = 0i32;
        let mut off = 0i32;
        glGetArrayObjectivATI(GL_VERTEX_ARRAY, GL_ARRAY_OBJECT_BUFFER_ATI, &mut buf);
        glGetArrayObjectivATI(GL_VERTEX_ARRAY, GL_ARRAY_OBJECT_OFFSET_ATI, &mut off);
        assert_eq!((buf as u32, off, err()), (b, 16, GL_NO_ERROR));
        glArrayObjectATI(GL_VERTEX_ARRAY, 3, GL_FLOAT, 0, 12345, 0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glArrayObjectATI(GL_ELEMENT_ARRAY_ATI, 1, GL_FLOAT, 0, b, 0);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn texture_ranges_and_storage_hints_belong_to_the_bound_texture() {
    let h = new_ctx();
    let mem = [0u8; 32];
    unsafe {
        let mut t = 0u32;
        glGenTextures(1, &mut t);
        glTextureRangeAPPLE(GL_TEXTURE_2D, 32, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glBindTexture(GL_TEXTURE_2D, t);
        glTextureRangeAPPLE(GL_TEXTURE_2D, 32, mem.as_ptr() as *const c_void);
        assert_eq!(err(), GL_NO_ERROR);
        let mut p: *mut c_void = std::ptr::null_mut();
        glGetTexParameterPointervAPPLE(GL_TEXTURE_2D, GL_TEXTURE_RANGE_POINTER_APPLE, &mut p);
        assert_eq!(p as usize, mem.as_ptr() as usize);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_STORAGE_HINT_APPLE, GL_STORAGE_CACHED_APPLE as i32);
        let mut hint = 0i32;
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_STORAGE_HINT_APPLE, &mut hint);
        assert_eq!((err(), hint as u32), (GL_NO_ERROR, GL_STORAGE_CACHED_APPLE));
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_STORAGE_HINT_APPLE, 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        glTextureRangeAPPLE(GL_TEXTURE_2D, 0, std::ptr::null());
        glGetTexParameterPointervAPPLE(GL_TEXTURE_2D, GL_TEXTURE_RANGE_POINTER_APPLE, &mut p);
        assert_eq!((p as usize, err()), (0, GL_NO_ERROR));
    }
    done(h);
}

#[test]
fn vertex_attrib_array_objects_report_their_buffer_and_offset() {
    let h = new_ctx();
    unsafe {
        let b = glNewObjectBufferATI(64, std::ptr::null(), GL_DYNAMIC_ATI);
        glVertexAttribArrayObjectATI(0, 3, GL_FLOAT, 0, 0, b, 8);
        assert_eq!(err(), GL_NO_ERROR);
        let mut buf = 0i32;
        let mut off = 0i32;
        glGetVertexAttribArrayObjectivATI(0, GL_ARRAY_OBJECT_BUFFER_ATI, &mut buf);
        glGetVertexAttribArrayObjectivATI(0, GL_ARRAY_OBJECT_OFFSET_ATI, &mut off);
        assert_eq!((buf as u32, off, err()), (b, 8, GL_NO_ERROR));
        glVertexAttribArrayObjectATI(0, 3, GL_FLOAT, 0, 0, 999, 0);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}
