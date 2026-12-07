//! SGI state commands: GL_SGIX_list_priority (`glListParameter*SGIX`, `glGetListParameter*SGIX`), GL_SGIX_async
//! (the asynchronous markers) and GL_SGIX_instruments (the instruments, none of which the engine has). State and logic:
//! `gl_core::legacy_sgi`.

use gl_core::enums::*;
use gl_core::types::*;
use gl_core::Context;

fn done(ctx: &mut Context, r: gl_core::GlResult<()>) {
    ctx.record(r);
}

// -- list priority

/// `glListParameterfSGIX`.
pub fn glListParameterfSGIX(ctx: &mut Context, list: GLuint, pname: GLenum, param: GLfloat) {
    let r = ctx.set_list_priority("glListParameterfSGIX", list, pname, param);
    done(ctx, r);
}

/// `glListParameterfvSGIX`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glListParameterfvSGIX(ctx: &mut Context, list: GLuint, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return;
    }
    // SAFETY: one value by the contract.
    let param = unsafe { params.read() };
    let r = ctx.set_list_priority("glListParameterfvSGIX", list, pname, param);
    done(ctx, r);
}

/// `glListParameteriSGIX`.
pub fn glListParameteriSGIX(ctx: &mut Context, list: GLuint, pname: GLenum, param: GLint) {
    let r = ctx.set_list_priority("glListParameteriSGIX", list, pname, param as GLfloat);
    done(ctx, r);
}

/// `glListParameterivSGIX`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glListParameterivSGIX(ctx: &mut Context, list: GLuint, pname: GLenum, params: *const GLint) {
    if params.is_null() {
        return;
    }
    // SAFETY: one value by the contract.
    let param = unsafe { params.read() };
    let r = ctx.set_list_priority("glListParameterivSGIX", list, pname, param as GLfloat);
    done(ctx, r);
}

/// `glGetListParameterfvSGIX`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetListParameterfvSGIX(ctx: &mut Context, list: GLuint, pname: GLenum, params: *mut GLfloat) {
    match ctx.list_priority("glGetListParameterfvSGIX", list, pname) {
        Ok(v) if !params.is_null() => {
            // SAFETY: one value by the contract.
            unsafe { params.write(v) };
        }
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// `glGetListParameterivSGIX`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetListParameterivSGIX(ctx: &mut Context, list: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.list_priority("glGetListParameterivSGIX", list, pname) {
        Ok(v) if !params.is_null() => {
            // SAFETY: one value by the contract.
            unsafe { params.write(v.round() as GLint) };
        }
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

// -- asynchronous markers

/// `glAsyncMarkerSGIX`.
pub fn glAsyncMarkerSGIX(ctx: &mut Context, marker: GLuint) {
    let r = ctx.async_marker(marker);
    done(ctx, r);
}

/// Writes the oldest completed marker of `glFinishAsyncSGIX` / `glPollAsyncSGIX` and returns 1, or returns 0.
///
/// # Safety
/// `markerp` is null or points to one value.
unsafe fn take_async(ctx: &mut Context, cmd: &str, markerp: *mut GLuint) -> GLint {
    match ctx.take_async_marker(cmd) {
        Ok(Some(m)) => {
            if !markerp.is_null() {
                // SAFETY: one value by the contract.
                unsafe { markerp.write(m) };
            }
            1
        }
        Ok(None) => 0,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glFinishAsyncSGIX`.
///
/// # Safety
/// As [`take_async`].
pub unsafe fn glFinishAsyncSGIX(ctx: &mut Context, markerp: *mut GLuint) -> GLint {
    // SAFETY: forwarded contract.
    unsafe { take_async(ctx, "glFinishAsyncSGIX", markerp) }
}

/// `glPollAsyncSGIX`.
///
/// # Safety
/// As [`take_async`].
pub unsafe fn glPollAsyncSGIX(ctx: &mut Context, markerp: *mut GLuint) -> GLint {
    // SAFETY: forwarded contract.
    unsafe { take_async(ctx, "glPollAsyncSGIX", markerp) }
}

/// `glGenAsyncMarkersSGIX`.
pub fn glGenAsyncMarkersSGIX(ctx: &mut Context, range: GLsizei) -> GLuint {
    match ctx.gen_async_markers(range) {
        Ok(m) => m,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glDeleteAsyncMarkersSGIX`.
pub fn glDeleteAsyncMarkersSGIX(ctx: &mut Context, marker: GLuint, range: GLsizei) {
    let r = ctx.delete_async_markers(marker, range);
    done(ctx, r);
}

/// `glIsAsyncMarkerSGIX`.
pub fn glIsAsyncMarkerSGIX(ctx: &mut Context, marker: GLuint) -> GLboolean {
    match ctx.is_async_marker(marker) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

// -- instruments (the engine has none: no measurement is written)

/// `glInstrumentsBufferSGIX`.
///
/// # Safety
/// `buffer` is the start of the measurement buffer; it is not dereferenced by the engine.
pub unsafe fn glInstrumentsBufferSGIX(ctx: &mut Context, size: GLsizei, buffer: *mut GLint) {
    let r = ctx.instruments_buffer(size, buffer as usize);
    done(ctx, r);
}

/// `glStartInstrumentsSGIX`.
pub fn glStartInstrumentsSGIX(ctx: &mut Context) {
    let r = ctx.start_instruments();
    done(ctx, r);
}

/// `glStopInstrumentsSGIX`.
pub fn glStopInstrumentsSGIX(ctx: &mut Context, _marker: GLint) {
    let r = ctx.stop_instruments();
    done(ctx, r);
}

/// `glReadInstrumentsSGIX`.
pub fn glReadInstrumentsSGIX(ctx: &mut Context, _marker: GLint) {
    let r = ctx.read_instruments();
    done(ctx, r);
}

/// `glPollInstrumentsSGIX`: no measurement is complete.
///
/// # Safety
/// `marker_p` is null or points to one value; it is not written.
pub unsafe fn glPollInstrumentsSGIX(ctx: &mut Context, _marker_p: *mut GLint) -> GLint {
    match ctx.poll_instruments("glPollInstrumentsSGIX") {
        Ok(v) => v,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glGetInstrumentsSGIX`: the number of measurement words written, 0.
pub fn glGetInstrumentsSGIX(ctx: &mut Context) -> GLint {
    match ctx.poll_instruments("glGetInstrumentsSGIX") {
        Ok(v) => v,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}
