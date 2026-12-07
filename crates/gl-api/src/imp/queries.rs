//! Query objects (GL 4.6 section 4.2) and conditional rendering. `glGetQueryObject*` and `glGetQueryBufferObject*`
//! are blocking commands (`GL_QUERY_RESULT` waits for the GPU).

use std::slice;

use gl_core::types::*;
use gl_core::queries::QueryBufferResultType;
use gl_core::{Context, GlError};

/// Writes generated names.
///
/// # Safety
/// `out` is null or points to room for `names.len()` names.
unsafe fn write_names(out: *mut GLuint, names: &[u32]) {
    if !out.is_null() {
        // SAFETY: the caller guarantees room for the names.
        unsafe { slice::from_raw_parts_mut(out, names.len()) }.copy_from_slice(names);
    }
}

/// `glGenQueries`.
///
/// # Safety
/// `ids` is null or points to room for `n` names.
pub unsafe fn glGenQueries(ctx: &mut Context, n: GLsizei, ids: *mut GLuint) {
    match ctx.gen_queries(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(ids, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateQueries`.
///
/// # Safety
/// `ids` is null or points to room for `n` names.
pub unsafe fn glCreateQueries(ctx: &mut Context, target: GLenum, n: GLsizei, ids: *mut GLuint) {
    match ctx.create_queries(target, n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(ids, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteQueries`.
///
/// # Safety
/// `ids` is null or points to `n` names.
pub unsafe fn glDeleteQueries(ctx: &mut Context, n: GLsizei, ids: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteQueries: n < 0"));
    }
    if ids.is_null() {
        return;
    }
    // SAFETY: the caller guarantees `n` names.
    ctx.delete_queries(unsafe { slice::from_raw_parts(ids, n as usize) });
}

/// `glIsQuery`.
pub fn glIsQuery(ctx: &mut Context, id: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_query(id))
}

/// `glBeginQuery`.
pub fn glBeginQuery(ctx: &mut Context, target: GLenum, id: GLuint) {
    let r = ctx.begin_query(target, 0, id, "glBeginQuery");
    ctx.record(r);
}

/// `glBeginQueryIndexed`.
pub fn glBeginQueryIndexed(ctx: &mut Context, target: GLenum, index: GLuint, id: GLuint) {
    let r = ctx.begin_query(target, index, id, "glBeginQueryIndexed");
    ctx.record(r);
}

/// `glEndQuery`.
pub fn glEndQuery(ctx: &mut Context, target: GLenum) {
    let r = ctx.end_query(target, 0, "glEndQuery");
    ctx.record(r);
}

/// `glEndQueryIndexed`.
pub fn glEndQueryIndexed(ctx: &mut Context, target: GLenum, index: GLuint) {
    let r = ctx.end_query(target, index, "glEndQueryIndexed");
    ctx.record(r);
}

/// `glQueryCounter`.
pub fn glQueryCounter(ctx: &mut Context, id: GLuint, target: GLenum) {
    let r = ctx.query_counter(id, target);
    ctx.record(r);
}

/// `glGetQueryiv`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetQueryiv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_query(target, 0, pname, "glGetQueryiv") {
        Ok(v) => {
            if !params.is_null() {
                let mut o = [0i32; 1];
                v.write_i32(&mut o);
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(o[0]) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetQueryIndexediv`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetQueryIndexediv(ctx: &mut Context, target: GLenum, index: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_query(target, index, pname, "glGetQueryIndexediv") {
        Ok(v) => {
            if !params.is_null() {
                let mut o = [0i32; 1];
                v.write_i32(&mut o);
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(o[0]) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// With a buffer bound to `GL_QUERY_BUFFER` (ARB_query_buffer_object) `glGetQueryObject*` writes the result into
/// that buffer at the byte offset given by `params` instead of client memory. True when it did.
fn query_buffer_result(
    ctx: &mut Context,
    id: GLuint,
    pname: GLenum,
    offset: usize,
    result_type: QueryBufferResultType,
    cmd: &str,
) -> bool {
    let buffer = ctx.bound_buffer_name(gl_core::enums::GL_QUERY_BUFFER);
    if buffer == 0 {
        return false;
    }
    if let Err(e) = ctx.get_query_buffer_object(id, buffer, pname, offset as i64, result_type, cmd) {
        ctx.error(e);
    }
    true
}

/// `glGetQueryObjectiv` (blocking: `GL_QUERY_RESULT` waits). Results beyond the type's range are clamped.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetQueryObjectiv(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLint) {
    if query_buffer_result(ctx, id, pname, params as usize, QueryBufferResultType::Signed32, "glGetQueryObjectiv") {
        return;
    }
    match ctx.get_query_object_written(id, pname, "glGetQueryObjectiv") {
        // (GL_QUERY_RESULT_NO_WAIT of a result not available yet writes nothing.)
        Ok(None) => {}
        Ok(Some(v)) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(v.min(i32::MAX as u64) as i32) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetQueryObjectuiv` (blocking).
///
/// # Safety
/// `params` is null or points to one `GLuint`.
pub unsafe fn glGetQueryObjectuiv(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLuint) {
    if query_buffer_result(ctx, id, pname, params as usize, QueryBufferResultType::Unsigned32, "glGetQueryObjectuiv") {
        return;
    }
    match ctx.get_query_object_written(id, pname, "glGetQueryObjectuiv") {
        // (GL_QUERY_RESULT_NO_WAIT of a result not available yet writes nothing.)
        Ok(None) => {}
        Ok(Some(v)) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(v.min(u64::from(u32::MAX)) as u32) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetQueryObjecti64v` (blocking).
///
/// # Safety
/// `params` is null or points to one `GLint64`.
pub unsafe fn glGetQueryObjecti64v(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLint64) {
    if query_buffer_result(ctx, id, pname, params as usize, QueryBufferResultType::Signed64, "glGetQueryObjecti64v") {
        return;
    }
    match ctx.get_query_object_written(id, pname, "glGetQueryObjecti64v") {
        // (GL_QUERY_RESULT_NO_WAIT of a result not available yet writes nothing.)
        Ok(None) => {}
        Ok(Some(v)) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(v.min(i64::MAX as u64) as i64) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetQueryObjectui64v` (blocking).
///
/// # Safety
/// `params` is null or points to one `GLuint64`.
pub unsafe fn glGetQueryObjectui64v(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLuint64) {
    if query_buffer_result(ctx, id, pname, params as usize, QueryBufferResultType::Unsigned64, "glGetQueryObjectui64v") {
        return;
    }
    match ctx.get_query_object_written(id, pname, "glGetQueryObjectui64v") {
        // (GL_QUERY_RESULT_NO_WAIT of a result not available yet writes nothing.)
        Ok(None) => {}
        Ok(Some(v)) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(v) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetQueryBufferObjectiv` (blocking).
pub fn glGetQueryBufferObjectiv(ctx: &mut Context, id: GLuint, buffer: GLuint, pname: GLenum, offset: GLintptr) {
    let r = ctx.get_query_buffer_object(id, buffer, pname, offset as i64, QueryBufferResultType::Signed32, "glGetQueryBufferObjectiv");
    ctx.record(r);
}

/// `glGetQueryBufferObjectuiv` (blocking).
pub fn glGetQueryBufferObjectuiv(ctx: &mut Context, id: GLuint, buffer: GLuint, pname: GLenum, offset: GLintptr) {
    let r = ctx.get_query_buffer_object(id, buffer, pname, offset as i64, QueryBufferResultType::Unsigned32, "glGetQueryBufferObjectuiv");
    ctx.record(r);
}

/// `glGetQueryBufferObjecti64v` (blocking).
pub fn glGetQueryBufferObjecti64v(ctx: &mut Context, id: GLuint, buffer: GLuint, pname: GLenum, offset: GLintptr) {
    let r = ctx.get_query_buffer_object(id, buffer, pname, offset as i64, QueryBufferResultType::Signed64, "glGetQueryBufferObjecti64v");
    ctx.record(r);
}

/// `glGetQueryBufferObjectui64v` (blocking).
pub fn glGetQueryBufferObjectui64v(ctx: &mut Context, id: GLuint, buffer: GLuint, pname: GLenum, offset: GLintptr) {
    let r = ctx.get_query_buffer_object(id, buffer, pname, offset as i64, QueryBufferResultType::Unsigned64, "glGetQueryBufferObjectui64v");
    ctx.record(r);
}

/// `glBeginConditionalRender`.
pub fn glBeginConditionalRender(ctx: &mut Context, id: GLuint, mode: GLenum) {
    let r = ctx.begin_conditional_render(id, mode);
    ctx.record(r);
}

/// `glEndConditionalRender`.
pub fn glEndConditionalRender(ctx: &mut Context) {
    let r = ctx.end_conditional_render();
    ctx.record(r);
}
