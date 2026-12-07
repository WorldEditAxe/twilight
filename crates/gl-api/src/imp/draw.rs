//! Draw and dispatch commands (GL 4.6 chapters 10 and 19): `glDraw*`, `glMultiDraw*`, the indirect forms,
//! `glDispatchCompute*` and the barriers.
//!
//! `indices` of the element draws is a byte offset into the element array buffer when the bound vertex array has
//! one, else a client pointer (compatibility / ES): its `count * size` bytes are copied. The commands of the
//! indirect draws are read the same way (an offset into `GL_DRAW_INDIRECT_BUFFER`, else client memory).

use std::ffi::c_void;
use std::slice;
use std::sync::Arc;

use gl_core::draw::commands::IndirectSrc;
use gl_core::draw::Indices;
use gl_core::enums::*;
use gl_core::types::*;
use gl_core::{Context, GlError};

fn done(ctx: &mut Context, r: Result<(), GlError>) {
    ctx.record(r);
}

/// The index data a `indices` argument stands for.
///
/// # Safety
/// With no element array buffer, `p` is null or points to `count` indices of `ty`.
unsafe fn indices_arg(ctx: &Context, p: *const c_void, count: GLsizei, ty: GLenum, mode: GLenum, instances: GLsizei) -> Indices {
    if ctx.has_element_buffer() {
        return Indices::Offset(p as usize as u64);
    }
    // A draw that fails its argument checks reads no client memory (the pointer may be an offset meant for a buffer
    // that is not bound): the draw reports the error.
    if instances < 0 || !ctx.element_draw_args_valid(mode, ty) {
        return Indices::None;
    }
    let size = match ty {
        GL_UNSIGNED_BYTE => 1usize,
        GL_UNSIGNED_SHORT => 2,
        GL_UNSIGNED_INT => 4,
        _ => 0,
    };
    if p.is_null() || size == 0 || count <= 0 {
        return Indices::None;
    }
    if ctx.has_read_client_memory() {
        return ctx.read_registered_client_memory(p as usize, count as usize * size)
            .map(|bytes| Indices::Client(Arc::from(bytes)))
            .unwrap_or(Indices::None);
    }
    // SAFETY: the caller guarantees `count` indices at `p` when no element buffer is bound.
    Indices::Client(Arc::from(unsafe { slice::from_raw_parts(p.cast::<u8>(), count as usize * size) }))
}

/// The commands of an indirect draw: a buffer offset, or `n` command words copied from client memory.
///
/// # Safety
/// With no `GL_DRAW_INDIRECT_BUFFER` bound, `p` is null or points to `bytes` readable bytes.
unsafe fn indirect_arg(ctx: &Context, p: *const c_void, bytes: usize) -> IndirectSrc {
    if ctx.bound_buffer_name(GL_DRAW_INDIRECT_BUFFER) != 0 || ctx.has_read_client_memory() || p.is_null() {
        return IndirectSrc::Offset(p as usize as u64);
    }
    // SAFETY: forwarded contract.
    IndirectSrc::Client(Arc::from(unsafe { slice::from_raw_parts(p.cast::<u8>(), bytes) }))
}

/// `glDrawArrays`.
pub fn glDrawArrays(ctx: &mut Context, mode: GLenum, first: GLint, count: GLsizei) {
    let r = ctx.draw_arrays(mode, first, count);
    done(ctx, r);
}

/// `glDrawArraysInstanced`.
pub fn glDrawArraysInstanced(ctx: &mut Context, mode: GLenum, first: GLint, count: GLsizei, instancecount: GLsizei) {
    let r = ctx.draw_arrays_instanced("glDrawArraysInstanced", mode, first, count, instancecount, 0);
    done(ctx, r);
}

/// `glDrawArraysInstancedBaseInstance`.
pub fn glDrawArraysInstancedBaseInstance(ctx: &mut Context, mode: GLenum, first: GLint, count: GLsizei, instancecount: GLsizei, baseinstance: GLuint) {
    let r = ctx.draw_arrays_instanced("glDrawArraysInstancedBaseInstance", mode, first, count, instancecount, baseinstance);
    done(ctx, r);
}

/// `glDrawElements`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawElements(ctx: &mut Context, mode: GLenum, count: GLsizei, ty: GLenum, indices: *const c_void) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, 1) };
    let r = ctx.draw_elements(mode, count, ty, ind);
    done(ctx, r);
}

// (Spelled out: gen.mjs only sees literal `pub unsafe fn glXxx` definitions, not macro-generated ones.)

/// `glDrawElementsBaseVertex`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawElementsBaseVertex(ctx: &mut Context, mode: GLenum, count: GLsizei, ty: GLenum, indices: *const c_void, basevertex: GLint) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, 1) };
    let r = ctx.draw_elements_instanced("glDrawElementsBaseVertex", mode, count, ty, ind, 1, basevertex, 0);
    done(ctx, r);
}

/// `glDrawElementsInstanced`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawElementsInstanced(ctx: &mut Context, mode: GLenum, count: GLsizei, ty: GLenum, indices: *const c_void, instancecount: GLsizei) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, instancecount) };
    let r = ctx.draw_elements_instanced("glDrawElementsInstanced", mode, count, ty, ind, instancecount, 0, 0);
    done(ctx, r);
}

/// `glDrawElementsInstancedBaseVertex`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawElementsInstancedBaseVertex(ctx: &mut Context, mode: GLenum, count: GLsizei, ty: GLenum, indices: *const c_void, instancecount: GLsizei, basevertex: GLint) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, instancecount) };
    let r = ctx.draw_elements_instanced("glDrawElementsInstancedBaseVertex", mode, count, ty, ind, instancecount, basevertex, 0);
    done(ctx, r);
}

/// `glDrawElementsInstancedBaseInstance`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawElementsInstancedBaseInstance(ctx: &mut Context, mode: GLenum, count: GLsizei, ty: GLenum, indices: *const c_void, instancecount: GLsizei, baseinstance: GLuint) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, instancecount) };
    let r = ctx.draw_elements_instanced("glDrawElementsInstancedBaseInstance", mode, count, ty, ind, instancecount, 0, baseinstance);
    done(ctx, r);
}

/// `glDrawElementsInstancedBaseVertexBaseInstance`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawElementsInstancedBaseVertexBaseInstance(ctx: &mut Context, mode: GLenum, count: GLsizei, ty: GLenum, indices: *const c_void, instancecount: GLsizei, basevertex: GLint, baseinstance: GLuint) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, instancecount) };
    let r = ctx.draw_elements_instanced("glDrawElementsInstancedBaseVertexBaseInstance", mode, count, ty, ind, instancecount, basevertex, baseinstance);
    done(ctx, r);
}

/// `glDrawRangeElements`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawRangeElements(ctx: &mut Context, mode: GLenum, start: GLuint, end: GLuint, count: GLsizei, ty: GLenum, indices: *const c_void) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, if end < start { -1 } else { 1 }) };
    let r = ctx.draw_range_elements("glDrawRangeElements", mode, start, end, count, ty, ind, 0);
    done(ctx, r);
}

/// `glDrawRangeElementsBaseVertex`.
///
/// # Safety
/// `indices`: see [`indices_arg`].
pub unsafe fn glDrawRangeElementsBaseVertex(ctx: &mut Context, mode: GLenum, start: GLuint, end: GLuint, count: GLsizei, ty: GLenum, indices: *const c_void, basevertex: GLint) {
    // SAFETY: forwarded contract.
    let ind = unsafe { indices_arg(ctx, indices, count, ty, mode, if end < start { -1 } else { 1 }) };
    let r = ctx.draw_range_elements("glDrawRangeElementsBaseVertex", mode, start, end, count, ty, ind, basevertex);
    done(ctx, r);
}

/// `glMultiDrawArrays`.
///
/// # Safety
/// `first` and `count` are null or point to `drawcount` values.
pub unsafe fn glMultiDrawArrays(ctx: &mut Context, mode: GLenum, first: *const GLint, count: *const GLsizei, drawcount: GLsizei) {
    let n = drawcount.max(0) as usize;
    // SAFETY: the caller guarantees `drawcount` values at each non-null pointer.
    let first = (!first.is_null()).then(|| unsafe { slice::from_raw_parts(first, n) });
    // SAFETY: as above.
    let count = if count.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(count, n) } };
    let r = ctx.multi_draw_arrays(mode, first, count, drawcount);
    done(ctx, r);
}

/// `glMultiDrawElements` and `glMultiDrawElementsBaseVertex`.
///
/// # Safety
/// `count`, `indices` and `basevertex` are null or point to `drawcount` values; each index pointer follows
/// [`indices_arg`].
unsafe fn multi_elements(ctx: &mut Context, cmd: &str, mode: GLenum, count: *const GLsizei, ty: GLenum, indices: *const *const c_void, drawcount: GLsizei, basevertex: *const GLint) {
    let n = drawcount.max(0) as usize;
    // SAFETY: the caller guarantees `drawcount` values at each non-null pointer.
    let counts = if count.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(count, n) } };
    let ptrs = if indices.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(indices, n) } };
    let bv = (!basevertex.is_null()).then(|| unsafe { slice::from_raw_parts(basevertex, n) });
    let ind: Vec<Indices> = (0..n)
        .map(|i| {
            let c = counts.get(i).copied().unwrap_or(0);
            // SAFETY: forwarded contract.
            unsafe { indices_arg(ctx, ptrs.get(i).copied().unwrap_or(std::ptr::null()), c, ty, mode, 1) }
        })
        .collect();
    let r = ctx.multi_draw_elements(cmd, mode, counts, ty, &ind, drawcount, bv);
    done(ctx, r);
}

/// `glMultiDrawElements`.
///
/// # Safety
/// See `multi_elements`.
pub unsafe fn glMultiDrawElements(ctx: &mut Context, mode: GLenum, count: *const GLsizei, ty: GLenum, indices: *const *const c_void, drawcount: GLsizei) {
    // SAFETY: forwarded contract.
    unsafe { multi_elements(ctx, "glMultiDrawElements", mode, count, ty, indices, drawcount, std::ptr::null()) }
}

/// `glMultiDrawElementsBaseVertex`.
///
/// # Safety
/// See `multi_elements`.
pub unsafe fn glMultiDrawElementsBaseVertex(ctx: &mut Context, mode: GLenum, count: *const GLsizei, ty: GLenum, indices: *const *const c_void, drawcount: GLsizei, basevertex: *const GLint) {
    // SAFETY: forwarded contract.
    unsafe { multi_elements(ctx, "glMultiDrawElementsBaseVertex", mode, count, ty, indices, drawcount, basevertex) }
}

/// `glDrawArraysIndirect`.
///
/// # Safety
/// See [`indirect_arg`] (4 words).
pub unsafe fn glDrawArraysIndirect(ctx: &mut Context, mode: GLenum, indirect: *const c_void) {
    // SAFETY: forwarded contract.
    let src = unsafe { indirect_arg(ctx, indirect, 16) };
    let r = ctx.draw_arrays_indirect(mode, src);
    done(ctx, r);
}

/// `glDrawElementsIndirect`.
///
/// # Safety
/// See [`indirect_arg`] (5 words).
pub unsafe fn glDrawElementsIndirect(ctx: &mut Context, mode: GLenum, ty: GLenum, indirect: *const c_void) {
    // SAFETY: forwarded contract.
    let src = unsafe { indirect_arg(ctx, indirect, 20) };
    let r = ctx.draw_elements_indirect(mode, ty, src);
    done(ctx, r);
}

/// `glMultiDrawArraysIndirect`.
///
/// # Safety
/// See [`indirect_arg`] (`drawcount` commands of `stride` bytes).
pub unsafe fn glMultiDrawArraysIndirect(ctx: &mut Context, mode: GLenum, indirect: *const c_void, drawcount: GLsizei, stride: GLsizei) {
    let s = if stride == 0 { 16 } else { stride.max(0) as usize };
    // SAFETY: forwarded contract.
    let src = unsafe { indirect_arg(ctx, indirect, drawcount.max(0) as usize * s) };
    let r = ctx.multi_draw_arrays_indirect(mode, src, drawcount, stride);
    done(ctx, r);
}

/// `glMultiDrawElementsIndirect`.
///
/// # Safety
/// See [`indirect_arg`] (`drawcount` commands of `stride` bytes).
pub unsafe fn glMultiDrawElementsIndirect(ctx: &mut Context, mode: GLenum, ty: GLenum, indirect: *const c_void, drawcount: GLsizei, stride: GLsizei) {
    let s = if stride == 0 { 20 } else { stride.max(0) as usize };
    // SAFETY: forwarded contract.
    let src = unsafe { indirect_arg(ctx, indirect, drawcount.max(0) as usize * s) };
    let r = ctx.multi_draw_elements_indirect(mode, ty, src, drawcount, stride);
    done(ctx, r);
}

/// `glMultiDrawArraysIndirectCount` (the commands are in `GL_DRAW_INDIRECT_BUFFER`; `indirect` is an offset).
pub fn glMultiDrawArraysIndirectCount(ctx: &mut Context, mode: GLenum, indirect: *const c_void, drawcount: GLintptr, maxdrawcount: GLsizei, stride: GLsizei) {
    let r = ctx.multi_draw_arrays_indirect_count(mode, indirect as usize as u64, drawcount as u64, maxdrawcount, stride);
    done(ctx, r);
}

/// `glMultiDrawElementsIndirectCount`.
pub fn glMultiDrawElementsIndirectCount(ctx: &mut Context, mode: GLenum, ty: GLenum, indirect: *const c_void, drawcount: GLintptr, maxdrawcount: GLsizei, stride: GLsizei) {
    let r = ctx.multi_draw_elements_indirect_count(mode, ty, indirect as usize as u64, drawcount as u64, maxdrawcount, stride);
    done(ctx, r);
}

/// `glDispatchCompute`.
pub fn glDispatchCompute(ctx: &mut Context, x: GLuint, y: GLuint, z: GLuint) {
    let r = ctx.dispatch_compute(x, y, z);
    done(ctx, r);
}

/// `glDispatchComputeIndirect`.
pub fn glDispatchComputeIndirect(ctx: &mut Context, indirect: GLintptr) {
    let r = ctx.dispatch_compute_indirect(indirect as i64);
    done(ctx, r);
}

/// `glDispatchComputeGroupSizeARB`.
pub fn glDispatchComputeGroupSizeARB(ctx: &mut Context, x: GLuint, y: GLuint, z: GLuint, sx: GLuint, sy: GLuint, sz: GLuint) {
    let r = ctx.dispatch_compute_group_size(x, y, z, sx, sy, sz);
    done(ctx, r);
}

/// `glMemoryBarrier`.
pub fn glMemoryBarrier(ctx: &mut Context, barriers: GLbitfield) {
    ctx.memory_barrier(barriers);
}

/// `glMemoryBarrierByRegion`.
pub fn glMemoryBarrierByRegion(ctx: &mut Context, barriers: GLbitfield) {
    ctx.memory_barrier(barriers);
}

/// `glTextureBarrier`.
pub fn glTextureBarrier(ctx: &mut Context) {
    ctx.texture_barrier();
}
