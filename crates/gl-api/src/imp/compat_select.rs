//! Selection, feedback and accumulation commands (state and logic in `gl_core::compat::{select_feedback, accum}`).
//!
//! `glSelectBuffer` / `glFeedbackBuffer` keep the client pointer in the context; `glRenderMode` writes through it.
//! In the wasm build the pointer is a block of wasm memory the facade owns (`facade-special.mjs` copies the written
//! values back into the caller's array).

use gl_core::types::*;
use gl_core::{ClientMem, Context};

/// The client memory of `size` 4-byte values at `p` (`None` for a null pointer or a negative size).
fn client_values(p: *mut u8, size: GLsizei) -> Option<ClientMem> {
    if p.is_null() || size < 0 {
        return None;
    }
    // SAFETY: the application promises `size` values at `p` until it passes another buffer (the GL contract of
    // `glSelectBuffer` / `glFeedbackBuffer`); the engine only writes inside `glRenderMode`.
    Some(unsafe { ClientMem::from_raw(p, (size as usize).saturating_mul(4)) })
}

/// `glRenderMode`.
pub fn glRenderMode(ctx: &mut Context, mode: GLenum) -> GLint {
    match ctx.render_mode(mode) {
        Ok(n) => n,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glSelectBuffer`.
///
/// # Safety
/// `buffer` is null or points to room for `size` values that stays valid while it is the selection buffer.
pub unsafe fn glSelectBuffer(ctx: &mut Context, size: GLsizei, buffer: *mut GLuint) {
    let r = ctx.select_buffer(size, client_values(buffer.cast(), size));
    ctx.record(r);
}

/// `glFeedbackBuffer`.
///
/// # Safety
/// `buffer` is null or points to room for `size` values that stays valid while it is the feedback buffer.
pub unsafe fn glFeedbackBuffer(ctx: &mut Context, size: GLsizei, type_: GLenum, buffer: *mut GLfloat) {
    let r = ctx.feedback_buffer(size, type_, client_values(buffer.cast(), size));
    ctx.record(r);
}

/// `glInitNames`.
pub fn glInitNames(ctx: &mut Context) {
    let r = ctx.init_names();
    ctx.record(r);
}

/// `glLoadName`.
pub fn glLoadName(ctx: &mut Context, name: GLuint) {
    let r = ctx.load_name(name);
    ctx.record(r);
}

/// `glPushName`.
pub fn glPushName(ctx: &mut Context, name: GLuint) {
    let r = ctx.push_name(name);
    ctx.record(r);
}

/// `glPopName`.
pub fn glPopName(ctx: &mut Context) {
    let r = ctx.pop_name();
    ctx.record(r);
}

/// `glPassThrough`.
pub fn glPassThrough(ctx: &mut Context, token: GLfloat) {
    let r = ctx.pass_through(token);
    ctx.record(r);
}

/// `glAccum`.
pub fn glAccum(ctx: &mut Context, op: GLenum, value: GLfloat) {
    let r = ctx.accum(op, value);
    ctx.record(r);
}

/// `glClearAccum`.
pub fn glClearAccum(ctx: &mut Context, red: GLfloat, green: GLfloat, blue: GLfloat, alpha: GLfloat) {
    let r = ctx.clear_accum(red, green, blue, alpha);
    ctx.record(r);
}
