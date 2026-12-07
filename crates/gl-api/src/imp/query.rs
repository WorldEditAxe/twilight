//! Errors, strings and the `glGet*v` state queries.

use std::slice;

use gl_core::types::*;
use gl_core::Context;

/// `glGetError`.
pub fn glGetError(ctx: &mut Context) -> GLenum {
    ctx.get_error()
}

/// `glGetString`: the pointer of a NUL-terminated string that lives as long as the context (null on error).
pub fn glGetString(ctx: &mut Context, name: GLenum) -> *const GLubyte {
    let r = ctx.get_string(name).map(intern);
    match r {
        Ok(p) => p.cast::<GLubyte>(),
        Err(e) => {
            ctx.error(e);
            std::ptr::null()
        }
    }
}

/// The process-wide copy of a string a `glGetString*` returns: applications keep the pointers (Piglit caches the
/// extension pointers of `glGetStringi`) past the end of the context, and GL strings are static in drivers.
fn intern(s: &std::ffi::CStr) -> *const std::ffi::c_char {
    use std::collections::HashSet;
    use std::ffi::CStr;
    use std::sync::{Mutex, OnceLock};
    static STRINGS: OnceLock<Mutex<HashSet<&'static CStr>>> = OnceLock::new();
    let mut set = STRINGS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&c) = set.get(s) {
        return c.as_ptr();
    }
    let c: &'static CStr = Box::leak(s.to_owned().into_boxed_c_str());
    set.insert(c);
    c.as_ptr()
}

/// `glGetStringi`.
pub fn glGetStringi(ctx: &mut Context, name: GLenum, index: GLuint) -> *const GLubyte {
    let r = ctx.get_string_i(name, index).map(intern);
    match r {
        Ok(p) => p.cast::<GLubyte>(),
        Err(e) => {
            ctx.error(e);
            std::ptr::null()
        }
    }
}

/// The number of values `glGet*v(pname)` writes, without recording an error (-1 when `pname` is invalid or
/// unsupported). The browser facade uses it to size the output.
pub fn value_count(ctx: &mut Context, pname: GLenum) -> i32 {
    ctx.get(pname).map_or(-1, |v| v.len() as i32)
}

/// Runs a `glGet*v`: `write` converts the values into an out slice of the right size.
///
/// # Safety
/// `data` is null or points to writable memory for as many `T` as `pname` has values.
unsafe fn get_values<T>(
    ctx: &mut Context,
    pname: GLenum,
    data: *mut T,
    write: impl FnOnce(&gl_core::Values, &mut [T]),
) {
    match ctx.get(pname) {
        Ok(v) => {
            if data.is_null() {
                return;
            }
            // SAFETY: the caller guarantees room for `v.len()` values (the GL contract of the query).
            write(&v, unsafe { slice::from_raw_parts_mut(data, v.len()) });
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetIntegerv`.
///
/// # Safety
/// `data` is null or points to room for the values of `pname`.
pub unsafe fn glGetIntegerv(ctx: &mut Context, pname: GLenum, data: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { get_values(ctx, pname, data, |v, out| v.write_i32(out)) }
}

/// `glGetInteger64v`.
///
/// # Safety
/// `data` is null or points to room for the values of `pname`.
pub unsafe fn glGetInteger64v(ctx: &mut Context, pname: GLenum, data: *mut GLint64) {
    // SAFETY: forwarded contract.
    unsafe { get_values(ctx, pname, data, |v, out| v.write_i64(out)) }
}

/// `glGetFloatv`.
///
/// # Safety
/// `data` is null or points to room for the values of `pname`.
pub unsafe fn glGetFloatv(ctx: &mut Context, pname: GLenum, data: *mut GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { get_values(ctx, pname, data, |v, out| v.write_f32(out)) }
}

/// `glGetDoublev`.
///
/// # Safety
/// `data` is null or points to room for the values of `pname`.
pub unsafe fn glGetDoublev(ctx: &mut Context, pname: GLenum, data: *mut GLdouble) {
    // SAFETY: forwarded contract.
    unsafe { get_values(ctx, pname, data, |v, out| v.write_f64(out)) }
}

/// `glGetBooleanv`.
///
/// # Safety
/// `data` is null or points to room for the values of `pname`.
pub unsafe fn glGetBooleanv(ctx: &mut Context, pname: GLenum, data: *mut GLboolean) {
    // SAFETY: forwarded contract.
    unsafe { get_values(ctx, pname, data, |v, out| v.write_bool(out)) }
}

/// Runs a `glGet*i_v` (see [`get_values`]).
///
/// # Safety
/// `data` is null or points to writable memory for as many `T` as the indexed `pname` has values.
unsafe fn get_indexed_values<T>(
    ctx: &mut Context,
    pname: GLenum,
    index: GLuint,
    data: *mut T,
    write: impl FnOnce(&gl_core::Values, &mut [T]),
) {
    match ctx.get_indexed(pname, index) {
        Ok(v) => {
            if data.is_null() {
                return;
            }
            // SAFETY: the caller guarantees room for `v.len()` values (the GL contract of the query).
            write(&v, unsafe { slice::from_raw_parts_mut(data, v.len()) });
        }
        Err(e) => ctx.error(e),
    }
}

/// The number of values `glGet*i_v(pname, index)` writes (-1: invalid), for the browser facade.
pub fn value_count_indexed(ctx: &mut Context, pname: GLenum, index: GLuint) -> i32 {
    ctx.get_indexed(pname, index).map_or(-1, |v| v.len() as i32)
}

/// `glGetIntegeri_v`.
///
/// # Safety
/// `data` is null or points to room for the values of `target`.
pub unsafe fn glGetIntegeri_v(ctx: &mut Context, target: GLenum, index: GLuint, data: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { get_indexed_values(ctx, target, index, data, |v, out| v.write_i32(out)) }
}

/// `glGetInteger64i_v`.
///
/// # Safety
/// `data` is null or points to room for the values of `target`.
pub unsafe fn glGetInteger64i_v(ctx: &mut Context, target: GLenum, index: GLuint, data: *mut GLint64) {
    // SAFETY: forwarded contract.
    unsafe { get_indexed_values(ctx, target, index, data, |v, out| v.write_i64(out)) }
}

/// `glGetFloati_v`.
///
/// # Safety
/// `data` is null or points to room for the values of `target`.
pub unsafe fn glGetFloati_v(ctx: &mut Context, target: GLenum, index: GLuint, data: *mut GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { get_indexed_values(ctx, target, index, data, |v, out| v.write_f32(out)) }
}

/// `glGetDoublei_v`.
///
/// # Safety
/// `data` is null or points to room for the values of `target`.
pub unsafe fn glGetDoublei_v(ctx: &mut Context, target: GLenum, index: GLuint, data: *mut GLdouble) {
    // SAFETY: forwarded contract.
    unsafe { get_indexed_values(ctx, target, index, data, |v, out| v.write_f64(out)) }
}

/// `glGetBooleani_v`.
///
/// # Safety
/// `data` is null or points to room for the values of `target`.
pub unsafe fn glGetBooleani_v(ctx: &mut Context, target: GLenum, index: GLuint, data: *mut GLboolean) {
    // SAFETY: forwarded contract.
    unsafe { get_indexed_values(ctx, target, index, data, |v, out| v.write_bool(out)) }
}

