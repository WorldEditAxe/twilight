//! EXT_mesh_shader draw commands (the mesh and task shader types are handled by `glCreateShader` & co, the limits by
//! `glGet*`).

use gl_core::types::*;
use gl_core::Context;

/// `glDrawMeshTasksEXT`.
pub fn glDrawMeshTasksEXT(ctx: &mut Context, num_groups_x: GLuint, num_groups_y: GLuint, num_groups_z: GLuint) {
    let r = ctx.draw_mesh_tasks(num_groups_x, num_groups_y, num_groups_z);
    ctx.record(r);
}

/// `glDrawMeshTasksIndirectEXT` (the command is in `GL_DRAW_INDIRECT_BUFFER`; `indirect` is an offset).
pub fn glDrawMeshTasksIndirectEXT(ctx: &mut Context, indirect: GLintptr) {
    let r = ctx.draw_mesh_tasks_indirect(indirect as i64);
    ctx.record(r);
}

/// `glMultiDrawMeshTasksIndirectEXT`.
pub fn glMultiDrawMeshTasksIndirectEXT(ctx: &mut Context, indirect: GLintptr, drawcount: GLsizei, stride: GLsizei) {
    let r = ctx.multi_draw_mesh_tasks_indirect(indirect as i64, drawcount, stride);
    ctx.record(r);
}

/// `glMultiDrawMeshTasksIndirectCountEXT` (`drawcount` is an offset into `GL_PARAMETER_BUFFER`).
pub fn glMultiDrawMeshTasksIndirectCountEXT(ctx: &mut Context, indirect: GLintptr, drawcount: GLintptr, maxdrawcount: GLsizei, stride: GLsizei) {
    let r = ctx.multi_draw_mesh_tasks_indirect_count(indirect as i64, drawcount as i64, maxdrawcount, stride);
    ctx.record(r);
}
