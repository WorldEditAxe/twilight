//! Transform feedback (GL 4.6 section 13.2): objects, varyings, begin / end / pause / resume, the DSA buffer
//! bindings, the queries and `glDrawTransformFeedback*`.

use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

use super::cstr::{read_cstr, write_cstr};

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

/// `glGenTransformFeedbacks`.
///
/// # Safety
/// `ids` is null or points to room for `n` names.
pub unsafe fn glGenTransformFeedbacks(ctx: &mut Context, n: GLsizei, ids: *mut GLuint) {
    match ctx.gen_transform_feedbacks(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(ids, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateTransformFeedbacks`.
///
/// # Safety
/// `ids` is null or points to room for `n` names.
pub unsafe fn glCreateTransformFeedbacks(ctx: &mut Context, n: GLsizei, ids: *mut GLuint) {
    match ctx.create_transform_feedbacks(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(ids, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteTransformFeedbacks`.
///
/// # Safety
/// `ids` is null or points to `n` names.
pub unsafe fn glDeleteTransformFeedbacks(ctx: &mut Context, n: GLsizei, ids: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteTransformFeedbacks: n < 0"));
    }
    if ids.is_null() {
        return;
    }
    // SAFETY: the caller guarantees `n` names.
    let r = ctx.delete_transform_feedbacks(unsafe { slice::from_raw_parts(ids, n as usize) });
    ctx.record(r);
}

/// `glIsTransformFeedback`.
pub fn glIsTransformFeedback(ctx: &mut Context, id: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_transform_feedback(id))
}

/// `glBindTransformFeedback`.
pub fn glBindTransformFeedback(ctx: &mut Context, target: GLenum, id: GLuint) {
    let r = ctx.bind_transform_feedback(target, id);
    ctx.record(r);
}

/// `glBeginTransformFeedback`.
pub fn glBeginTransformFeedback(ctx: &mut Context, primitive_mode: GLenum) {
    let r = ctx.begin_transform_feedback(primitive_mode);
    ctx.record(r);
}

/// `glEndTransformFeedback`.
pub fn glEndTransformFeedback(ctx: &mut Context) {
    let r = ctx.end_transform_feedback();
    ctx.record(r);
}

/// `glPauseTransformFeedback`.
pub fn glPauseTransformFeedback(ctx: &mut Context) {
    let r = ctx.pause_transform_feedback();
    ctx.record(r);
}

/// `glResumeTransformFeedback`.
pub fn glResumeTransformFeedback(ctx: &mut Context) {
    let r = ctx.resume_transform_feedback();
    ctx.record(r);
}

/// `glTransformFeedbackVaryings`.
///
/// # Safety
/// `varyings` is null or points to `count` NUL-terminated strings.
pub unsafe fn glTransformFeedbackVaryings(ctx: &mut Context, program: GLuint, count: GLsizei, varyings: *const *const GLchar, buffer_mode: GLenum) {
    let names: Vec<String> = if varyings.is_null() || count <= 0 || ctx.xfb_varyings_count_invalid(count, buffer_mode) {
        Vec::new()
    } else {
        // SAFETY: the caller guarantees `count` NUL-terminated strings.
        unsafe { slice::from_raw_parts(varyings, count as usize) }.iter().map(|&p| if p.is_null() { String::new() } else { unsafe { read_cstr(p) } }).collect()
    };
    let r = ctx.transform_feedback_varyings(program, count, &names, buffer_mode);
    ctx.record(r);
}

/// `glGetTransformFeedbackVarying`.
///
/// # Safety
/// `length`, `size` and `type_` are null or point to one value; `name` is null or points to `buf_size` bytes.
pub unsafe fn glGetTransformFeedbackVarying(
    ctx: &mut Context,
    program: GLuint,
    index: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    size: *mut GLsizei,
    type_: *mut GLenum,
    name: *mut GLchar,
) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetTransformFeedbackVarying: bufSize < 0"));
    }
    match ctx.get_transform_feedback_varying(program, index) {
        Ok(v) => {
            // SAFETY: forwarded contract.
            unsafe {
                write_cstr(&v.name, buf_size, length, name);
                if !size.is_null() {
                    size.write(v.size);
                }
                if !type_.is_null() {
                    type_.write(v.ty);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glTransformFeedbackBufferBase`.
pub fn glTransformFeedbackBufferBase(ctx: &mut Context, xfb: GLuint, index: GLuint, buffer: GLuint) {
    let r = ctx.transform_feedback_buffer_base(xfb, index, buffer);
    ctx.record(r);
}

/// `glTransformFeedbackBufferRange`.
pub fn glTransformFeedbackBufferRange(ctx: &mut Context, xfb: GLuint, index: GLuint, buffer: GLuint, offset: GLintptr, size: GLsizeiptr) {
    let r = ctx.transform_feedback_buffer_range(xfb, index, buffer, offset as i64, size as i64);
    ctx.record(r);
}

/// `glGetTransformFeedbackiv`.
///
/// # Safety
/// `param` is null or points to one `GLint`.
pub unsafe fn glGetTransformFeedbackiv(ctx: &mut Context, xfb: GLuint, pname: GLenum, param: *mut GLint) {
    match ctx.get_transform_feedback_iv(xfb, pname) {
        Ok(v) => {
            if !param.is_null() {
                let mut o = [0i32; 1];
                v.write_i32(&mut o);
                // SAFETY: the caller guarantees room for one value.
                unsafe { param.write(o[0]) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetTransformFeedbacki_v`.
///
/// # Safety
/// `param` is null or points to one `GLint`.
pub unsafe fn glGetTransformFeedbacki_v(ctx: &mut Context, xfb: GLuint, pname: GLenum, index: GLuint, param: *mut GLint) {
    match ctx.get_transform_feedback_i_v(xfb, pname, index) {
        Ok(v) => {
            if !param.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { param.write(v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetTransformFeedbacki64_v`.
///
/// # Safety
/// `param` is null or points to one `GLint64`.
pub unsafe fn glGetTransformFeedbacki64_v(ctx: &mut Context, xfb: GLuint, pname: GLenum, index: GLuint, param: *mut GLint64) {
    match ctx.get_transform_feedback_i64_v(xfb, pname, index) {
        Ok(v) => {
            if !param.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { param.write(v) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glDrawTransformFeedback`.
pub fn glDrawTransformFeedback(ctx: &mut Context, mode: GLenum, id: GLuint) {
    let r = ctx.draw_transform_feedback(mode, id, 0, 1, "glDrawTransformFeedback").map(|_| ());
    ctx.record(r);
}

/// `glDrawTransformFeedbackInstanced`.
pub fn glDrawTransformFeedbackInstanced(ctx: &mut Context, mode: GLenum, id: GLuint, instancecount: GLsizei) {
    let r = ctx.draw_transform_feedback(mode, id, 0, instancecount, "glDrawTransformFeedbackInstanced").map(|_| ());
    ctx.record(r);
}

/// `glDrawTransformFeedbackStream`.
pub fn glDrawTransformFeedbackStream(ctx: &mut Context, mode: GLenum, id: GLuint, stream: GLuint) {
    let r = ctx.draw_transform_feedback(mode, id, stream, 1, "glDrawTransformFeedbackStream").map(|_| ());
    ctx.record(r);
}

/// `glDrawTransformFeedbackStreamInstanced`.
pub fn glDrawTransformFeedbackStreamInstanced(ctx: &mut Context, mode: GLenum, id: GLuint, stream: GLuint, instancecount: GLsizei) {
    let r = ctx.draw_transform_feedback(mode, id, stream, instancecount, "glDrawTransformFeedbackStreamInstanced").map(|_| ());
    ctx.record(r);
}
