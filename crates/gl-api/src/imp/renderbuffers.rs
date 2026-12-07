//! Renderbuffer objects.

use std::slice;

use gl_core::types::*;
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

/// `glGenRenderbuffers`.
///
/// # Safety
/// `renderbuffers` is null or points to room for `n` names.
pub unsafe fn glGenRenderbuffers(ctx: &mut Context, n: GLsizei, renderbuffers: *mut GLuint) {
    match ctx.gen_renderbuffers(n) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_names(renderbuffers, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateRenderbuffers`.
///
/// # Safety
/// `renderbuffers` is null or points to room for `n` names.
pub unsafe fn glCreateRenderbuffers(ctx: &mut Context, n: GLsizei, renderbuffers: *mut GLuint) {
    match ctx.create_renderbuffers(n) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_names(renderbuffers, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteRenderbuffers`.
///
/// # Safety
/// `renderbuffers` is null or points to `n` names.
pub unsafe fn glDeleteRenderbuffers(ctx: &mut Context, n: GLsizei, renderbuffers: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteRenderbuffers: n < 0"));
    }
    if !renderbuffers.is_null() {
        // SAFETY: non-null, and the caller guarantees `n` names.
        ctx.delete_renderbuffers(unsafe { slice::from_raw_parts(renderbuffers, n as usize) });
    }
}

/// `glIsRenderbuffer`.
pub fn glIsRenderbuffer(ctx: &mut Context, renderbuffer: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_renderbuffer(renderbuffer))
}

/// `glBindRenderbuffer`.
pub fn glBindRenderbuffer(ctx: &mut Context, target: GLenum, renderbuffer: GLuint) {
    let r = ctx.bind_renderbuffer(target, renderbuffer);
    ctx.record(r);
}

/// `glBindRenderbufferEXT` (EXT_framebuffer_object): the ARB command's semantics.
pub fn glBindRenderbufferEXT(ctx: &mut Context, target: GLenum, renderbuffer: GLuint) {
    glBindRenderbuffer(ctx, target, renderbuffer);
}

/// `glRenderbufferStorage`.
pub fn glRenderbufferStorage(ctx: &mut Context, target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.renderbuffer_storage(target, 0, internalformat, width, height, "glRenderbufferStorage");
    ctx.record(r);
}

/// `glRenderbufferStorageMultisample`.
pub fn glRenderbufferStorageMultisample(ctx: &mut Context, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.renderbuffer_storage(target, samples, internalformat, width, height, "glRenderbufferStorageMultisample");
    ctx.record(r);
}

/// `glNamedRenderbufferStorage`.
pub fn glNamedRenderbufferStorage(ctx: &mut Context, renderbuffer: GLuint, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.named_renderbuffer_storage(renderbuffer, 0, internalformat, width, height, "glNamedRenderbufferStorage");
    ctx.record(r);
}

/// `glNamedRenderbufferStorageMultisample`.
pub fn glNamedRenderbufferStorageMultisample(ctx: &mut Context, renderbuffer: GLuint, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.named_renderbuffer_storage(renderbuffer, samples, internalformat, width, height, "glNamedRenderbufferStorageMultisample");
    ctx.record(r);
}

/// `glGetRenderbufferParameteriv`.
///
/// # Safety
/// `params` is null or points to a `GLint`.
pub unsafe fn glGetRenderbufferParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_renderbuffer_parameter(target, pname) {
        // SAFETY: the caller guarantees room for one value.
        Ok(v) if !params.is_null() => unsafe { *params = v },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// `glGetNamedRenderbufferParameteriv`.
///
/// # Safety
/// `params` is null or points to a `GLint`.
pub unsafe fn glGetNamedRenderbufferParameteriv(ctx: &mut Context, renderbuffer: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_named_renderbuffer_parameter(renderbuffer, pname) {
        // SAFETY: the caller guarantees room for one value.
        Ok(v) if !params.is_null() => unsafe { *params = v },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// `glRenderbufferStorageMultisampleAdvancedAMD` (AMD_framebuffer_multisample_advanced).
pub fn glRenderbufferStorageMultisampleAdvancedAMD(ctx: &mut Context, target: GLenum, samples: GLsizei, storage_samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.renderbuffer_storage_advanced(target, samples, storage_samples, internalformat, width, height);
    ctx.record(r);
}

/// `glNamedRenderbufferStorageMultisampleAdvancedAMD`.
pub fn glNamedRenderbufferStorageMultisampleAdvancedAMD(ctx: &mut Context, renderbuffer: GLuint, samples: GLsizei, storage_samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.named_renderbuffer_storage_advanced(renderbuffer, samples, storage_samples, internalformat, width, height);
    ctx.record(r);
}
