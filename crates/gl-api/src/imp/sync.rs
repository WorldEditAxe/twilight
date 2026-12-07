//! `glFlush`, `glFinish` and the sync objects (GL 4.6 section 4.1).
//!
//! `GLsync` is a pointer to the C client: the value is the sync's name (name 0, the null pointer, is never used).

use std::ffi::c_void;

use gl_core::enums::GL_WAIT_FAILED;
use gl_core::types::*;
use gl_core::{Context, GlError};

/// The sync name behind a `GLsync` (a pointer that is no name of ours maps to a name no sync has).
fn name(sync: GLsync) -> u32 {
    u32::try_from(sync as usize).unwrap_or(u32::MAX)
}

/// `glFlush`: submits the recorded work.
pub fn glFlush(ctx: &mut Context) {
    ctx.flush();
    crate::runtime::request_flush_hook(false);
}

/// `glFinish`: submits and waits for the GPU (a blocking command).
pub fn glFinish(ctx: &mut Context) {
    let r = ctx.finish();
    ctx.record(r);
    crate::runtime::request_flush_hook(true);
}

/// `glFenceSync`.
pub fn glFenceSync(ctx: &mut Context, condition: GLenum, flags: GLbitfield) -> GLsync {
    match ctx.fence_sync(condition, flags) {
        Ok(n) => n as usize as *const c_void,
        Err(e) => {
            ctx.error(e);
            std::ptr::null()
        }
    }
}

/// `glDeleteSync`.
pub fn glDeleteSync(ctx: &mut Context, sync: GLsync) {
    let r = ctx.delete_sync(name(sync));
    ctx.record(r);
}

/// `glIsSync`.
pub fn glIsSync(ctx: &mut Context, sync: GLsync) -> GLboolean {
    GLboolean::from(ctx.is_sync(name(sync)))
}

/// `glClientWaitSync` (a blocking command).
pub fn glClientWaitSync(ctx: &mut Context, sync: GLsync, flags: GLbitfield, timeout: GLuint64) -> GLenum {
    match ctx.client_wait_sync(name(sync), flags, timeout) {
        Ok(r) => r,
        Err(e) => {
            ctx.error(e);
            GL_WAIT_FAILED
        }
    }
}

/// `glWaitSync`.
pub fn glWaitSync(ctx: &mut Context, sync: GLsync, flags: GLbitfield, timeout: GLuint64) {
    let r = ctx.wait_sync(name(sync), flags, timeout);
    ctx.record(r);
}

/// `glGetSynciv`: writes at most `count` values (every pname has one) and their number to `length`.
///
/// # Safety
/// `length` is null or points to one `GLsizei`; `values` is null or points to room for `count` values.
pub unsafe fn glGetSynciv(ctx: &mut Context, sync: GLsync, pname: GLenum, count: GLsizei, length: *mut GLsizei, values: *mut GLint) {
    let v = match ctx.get_sync_iv(name(sync), pname) {
        Ok(v) => v,
        Err(e) => return ctx.error(e),
    };
    if count < 0 {
        return ctx.error(GlError::invalid_value("glGetSynciv: bufSize < 0"));
    }
    let n = count.min(1);
    if n == 1 && !values.is_null() {
        // SAFETY: the caller guarantees room for `count` >= 1 values.
        unsafe { values.write(v) };
    }
    if !length.is_null() {
        // SAFETY: the caller guarantees `length` points to one `GLsizei`.
        unsafe { length.write(n) };
    }
}
