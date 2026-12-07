//! ARB_sample_locations (and its NV spelling, NV_sample_locations): the programmable sample locations of a framebuffer.
//! The state and rules are in `gl_core::sample_locations`.

use std::slice;

use gl_core::types::*;
use gl_core::Context;

/// The values of `count` locations at `v` (`2 * count` floats), `None` for a null pointer. A count outside
/// `0..=TABLE_SIZE` is passed on as is (the core method rejects it).
///
/// # Safety
/// `v` is null or points to `2 * count` floats when `count` is in `0..=TABLE_SIZE`.
unsafe fn locations<'a>(count: GLsizei, v: *const GLfloat) -> Option<&'a [f32]> {
    if v.is_null() || !(0..=gl_core::sample_locations::TABLE_SIZE as GLsizei).contains(&count) {
        return None;
    }
    // SAFETY: `2 * count` floats by the contract.
    Some(unsafe { slice::from_raw_parts(v, 2 * count as usize) })
}

/// `glFramebufferSampleLocationsfvARB`.
///
/// # Safety
/// `v` is null or points to `2 * count` floats.
pub unsafe fn glFramebufferSampleLocationsfvARB(ctx: &mut Context, target: GLenum, start: GLuint, count: GLsizei, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    let values = unsafe { locations(count, v) };
    let r = ctx.framebuffer_sample_locations(target, start, count, values);
    ctx.record(r);
}

/// `glNamedFramebufferSampleLocationsfvARB`.
///
/// # Safety
/// `v` is null or points to `2 * count` floats.
pub unsafe fn glNamedFramebufferSampleLocationsfvARB(ctx: &mut Context, framebuffer: GLuint, start: GLuint, count: GLsizei, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    let values = unsafe { locations(count, v) };
    let r = ctx.named_framebuffer_sample_locations(framebuffer, start, count, values);
    ctx.record(r);
}

/// `glEvaluateDepthValuesARB` (and `glResolveDepthValuesNV`): a no-op. The engine stores the depth of each sample
/// at the location it was rasterized with, so there is nothing to re-evaluate at the current locations.
pub fn glEvaluateDepthValuesARB(_ctx: &mut Context) {}
