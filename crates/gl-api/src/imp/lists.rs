//! Display lists (TS `src/gl/compat/display-lists.ts`): the C entry implementations. The commands are recorded and
//! replayed by the dispatcher (`runtime::dispatch_listed`) and `gl_core::compat::display_lists`.

use std::ffi::c_void;
use std::slice;

use gl_core::compat::display_lists::list_name_size;
use gl_core::types::*;
use gl_core::Context;

/// `glGenLists`.
pub fn glGenLists(ctx: &mut Context, range: GLsizei) -> GLuint {
    match ctx.gen_lists(range) {
        Ok(n) => n,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glNewList`.
pub fn glNewList(ctx: &mut Context, list: GLuint, mode: GLenum) {
    let r = ctx.new_list(list, mode);
    ctx.record(r);
}

/// `glEndList`.
pub fn glEndList(ctx: &mut Context) {
    let r = ctx.end_list();
    ctx.record(r);
}

/// `glCallList`.
pub fn glCallList(ctx: &mut Context, list: GLuint) {
    let r = ctx.call_list(list);
    ctx.record(r);
}

/// `glCallLists`.
///
/// # Safety
/// `lists` is null or points to `n` names of `type_`.
pub unsafe fn glCallLists(ctx: &mut Context, n: GLsizei, type_: GLenum, lists: *const c_void) {
    let size = list_name_size(type_);
    let bytes = if lists.is_null() || n < 0 || size == 0 {
        None
    } else {
        // SAFETY: non-null, and the caller guarantees `n` names.
        Some(unsafe { slice::from_raw_parts(lists.cast::<u8>(), (n as usize).saturating_mul(size)) })
    };
    let r = ctx.call_lists(n, type_, bytes);
    ctx.record(r);
}

/// `glListBase`.
pub fn glListBase(ctx: &mut Context, base: GLuint) {
    let r = ctx.list_base(base);
    ctx.record(r);
}

/// `glDeleteLists`.
pub fn glDeleteLists(ctx: &mut Context, list: GLuint, range: GLsizei) {
    let r = ctx.delete_lists(list, range);
    ctx.record(r);
}

/// `glIsList`.
pub fn glIsList(ctx: &mut Context, list: GLuint) -> GLboolean {
    match ctx.is_list(list) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}
