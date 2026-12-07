//! Extension spellings of the query and vertex array commands that gl.xml gives no `<alias>` (so the generator
//! cannot dispatch them): EXT_disjoint_timer_query / EXT_occlusion_query_boolean (ES) and APPLE_vertex_array_object.
//! They behave as the core commands.

use gl_core::types::*;
use gl_core::Context;

/// `glGenQueriesEXT`.
///
/// # Safety
/// `ids` is null or points to room for `n` names.
pub unsafe fn glGenQueriesEXT(ctx: &mut Context, n: GLsizei, ids: *mut GLuint) {
    // SAFETY: forwarded contract.
    unsafe { super::glGenQueries(ctx, n, ids) }
}

/// `glDeleteQueriesEXT`.
///
/// # Safety
/// `ids` is null or points to `n` names.
pub unsafe fn glDeleteQueriesEXT(ctx: &mut Context, n: GLsizei, ids: *const GLuint) {
    // SAFETY: forwarded contract.
    unsafe { super::glDeleteQueries(ctx, n, ids) }
}

/// `glIsQueryEXT`.
pub fn glIsQueryEXT(ctx: &mut Context, id: GLuint) -> GLboolean {
    super::glIsQuery(ctx, id)
}

/// `glBeginQueryEXT`.
pub fn glBeginQueryEXT(ctx: &mut Context, target: GLenum, id: GLuint) {
    super::glBeginQuery(ctx, target, id)
}

/// `glEndQueryEXT`.
pub fn glEndQueryEXT(ctx: &mut Context, target: GLenum) {
    super::glEndQuery(ctx, target)
}

/// `glGetQueryivEXT`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetQueryivEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { super::glGetQueryiv(ctx, target, pname, params) }
}

/// `glGetQueryObjectuivEXT` (blocking).
///
/// # Safety
/// `params` is null or points to one `GLuint`.
pub unsafe fn glGetQueryObjectuivEXT(ctx: &mut Context, id: GLuint, pname: GLenum, params: *mut GLuint) {
    // SAFETY: forwarded contract.
    unsafe { super::glGetQueryObjectuiv(ctx, id, pname, params) }
}

// (`glBindVertexArrayAPPLE` is in compat_vertex.rs: it creates the object of any name and allows client arrays.)
