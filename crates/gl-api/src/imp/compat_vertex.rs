//! Immediate mode, client-side vertex arrays and the conventional array commands of the compatibility profile
//! (`glBegin` / `glEnd`, `gl*Pointer`, client state, `glInterleavedArrays`, `glArrayElement`, `glGetPointerv`, the
//! EXT_direct_state_access vertex array commands). State and logic: `gl_core::compat::{immediate, client_arrays}`.
//! The attribute commands (`glVertex*`, `glColor*`, ...) are in `compat_vertex_cmds.rs`.

use std::ffi::c_void;

use gl_core::compat::client_arrays::OffsetArray;
use gl_core::enums::GL_UNSIGNED_BYTE;
use gl_core::types::*;
use gl_core::Context;

/// `glBegin`.
pub fn glBegin(ctx: &mut Context, mode: GLenum) {
    let r = ctx.begin_cmd(mode);
    ctx.record(r);
}

/// `glEnd`.
pub fn glEnd(ctx: &mut Context) {
    let r = ctx.end_cmd();
    ctx.record(r);
}

/// `glPrimitiveRestartNV`.
pub fn glPrimitiveRestartNV(ctx: &mut Context) {
    let r = ctx.primitive_restart_nv_cmd();
    ctx.record(r);
}

/// `glPrimitiveRestartIndexNV`.
pub fn glPrimitiveRestartIndexNV(ctx: &mut Context, index: GLuint) {
    let r = ctx.primitive_restart_index_nv_cmd(index);
    ctx.record(r);
}

// -- pointers (the pointer is a buffer offset with a buffer bound to GL_ARRAY_BUFFER, else a client address)

/// `glVertexPointer`.
pub fn glVertexPointer(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.vertex_pointer(size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glNormalPointer`.
pub fn glNormalPointer(ctx: &mut Context, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.normal_pointer(type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glColorPointer`.
pub fn glColorPointer(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.color_pointer(size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glSecondaryColorPointer`.
pub fn glSecondaryColorPointer(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.secondary_color_pointer(size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glFogCoordPointer`.
pub fn glFogCoordPointer(ctx: &mut Context, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.fog_coord_pointer(type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glTexCoordPointer`.
pub fn glTexCoordPointer(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.tex_coord_pointer(size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glEdgeFlagPointer`.
pub fn glEdgeFlagPointer(ctx: &mut Context, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.edge_flag_pointer(stride, pointer as usize);
    ctx.record(r);
}

/// `glIndexPointer`.
pub fn glIndexPointer(ctx: &mut Context, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.index_pointer(type_, stride, pointer as usize);
    ctx.record(r);
}

/// EXT_vertex_array `glVertexPointerEXT`.
pub fn glVertexPointerEXT(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, count: GLsizei, pointer: *const c_void) {
    let r = ctx.ext_pointer_count("glVertexPointerEXT", count).and_then(|()| ctx.vertex_pointer(size, type_, stride, pointer as usize));
    ctx.record(r);
}

/// EXT_vertex_array `glNormalPointerEXT`.
pub fn glNormalPointerEXT(ctx: &mut Context, type_: GLenum, stride: GLsizei, count: GLsizei, pointer: *const c_void) {
    let r = ctx.ext_pointer_count("glNormalPointerEXT", count).and_then(|()| ctx.normal_pointer(type_, stride, pointer as usize));
    ctx.record(r);
}

/// EXT_vertex_array `glColorPointerEXT`.
pub fn glColorPointerEXT(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, count: GLsizei, pointer: *const c_void) {
    let r = ctx.ext_pointer_count("glColorPointerEXT", count).and_then(|()| ctx.color_pointer(size, type_, stride, pointer as usize));
    ctx.record(r);
}

/// EXT_vertex_array `glIndexPointerEXT`.
pub fn glIndexPointerEXT(ctx: &mut Context, type_: GLenum, stride: GLsizei, count: GLsizei, pointer: *const c_void) {
    let r = ctx.ext_pointer_count("glIndexPointerEXT", count).and_then(|()| ctx.index_pointer(type_, stride, pointer as usize));
    ctx.record(r);
}

/// EXT_vertex_array `glTexCoordPointerEXT`.
pub fn glTexCoordPointerEXT(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, count: GLsizei, pointer: *const c_void) {
    let r = ctx.ext_pointer_count("glTexCoordPointerEXT", count).and_then(|()| ctx.tex_coord_pointer(size, type_, stride, pointer as usize));
    ctx.record(r);
}

/// EXT_vertex_array `glEdgeFlagPointerEXT`.
pub fn glEdgeFlagPointerEXT(ctx: &mut Context, stride: GLsizei, count: GLsizei, pointer: *const GLboolean) {
    let r = ctx.ext_pointer_count("glEdgeFlagPointerEXT", count).and_then(|()| ctx.edge_flag_pointer(stride, pointer as usize));
    ctx.record(r);
}

/// EXT_direct_state_access `glMultiTexCoordPointerEXT`.
pub fn glMultiTexCoordPointerEXT(ctx: &mut Context, texunit: GLenum, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.multi_tex_coord_pointer(texunit, size, type_, stride, pointer as usize);
    ctx.record(r);
}

// -- client state

/// `glEnableClientState`.
pub fn glEnableClientState(ctx: &mut Context, array: GLenum) {
    let r = ctx.enable_client_state(array, true);
    ctx.record(r);
}

/// `glDisableClientState`.
pub fn glDisableClientState(ctx: &mut Context, array: GLenum) {
    let r = ctx.enable_client_state(array, false);
    ctx.record(r);
}

/// `glEnableClientStateiEXT`.
pub fn glEnableClientStateiEXT(ctx: &mut Context, array: GLenum, index: GLuint) {
    let r = ctx.enable_client_state_indexed(array, index, true);
    ctx.record(r);
}

/// `glDisableClientStateiEXT`.
pub fn glDisableClientStateiEXT(ctx: &mut Context, array: GLenum, index: GLuint) {
    let r = ctx.enable_client_state_indexed(array, index, false);
    ctx.record(r);
}

/// `glEnableClientStateIndexedEXT`.
pub fn glEnableClientStateIndexedEXT(ctx: &mut Context, array: GLenum, index: GLuint) {
    let r = ctx.enable_client_state_indexed(array, index, true);
    ctx.record(r);
}

/// `glDisableClientStateIndexedEXT`.
pub fn glDisableClientStateIndexedEXT(ctx: &mut Context, array: GLenum, index: GLuint) {
    let r = ctx.enable_client_state_indexed(array, index, false);
    ctx.record(r);
}

/// `glClientActiveTexture`.
pub fn glClientActiveTexture(ctx: &mut Context, texture: GLenum) {
    let r = ctx.client_active_texture(texture);
    ctx.record(r);
}

/// `glInterleavedArrays`.
pub fn glInterleavedArrays(ctx: &mut Context, format: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.interleaved_arrays(format, stride, pointer as usize);
    ctx.record(r);
}

/// `glArrayElement`.
pub fn glArrayElement(ctx: &mut Context, i: GLint) {
    let r = ctx.array_element(i);
    ctx.record(r);
}

// -- queries

/// `glGetPointerv`.
///
/// # Safety
/// `params` is null or points to room for one pointer.
pub unsafe fn glGetPointerv(ctx: &mut Context, pname: GLenum, params: *mut *mut c_void) {
    match ctx.get_pointer(pname) {
        // SAFETY: non-null, and the caller guarantees room for one pointer.
        Ok(p) => {
            if !params.is_null() {
                unsafe { *params = p as *mut c_void };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetPointerIndexedvEXT`.
///
/// # Safety
/// `data` is null or points to room for one pointer.
pub unsafe fn glGetPointerIndexedvEXT(ctx: &mut Context, target: GLenum, index: GLuint, data: *mut *mut c_void) {
    match ctx.get_pointer_indexed(target, index) {
        // SAFETY: non-null, and the caller guarantees room for one pointer.
        Ok(p) => {
            if !data.is_null() {
                unsafe { *data = p as *mut c_void };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetPointeri_vEXT`.
///
/// # Safety
/// `params` is null or points to room for one pointer.
pub unsafe fn glGetPointeri_vEXT(ctx: &mut Context, pname: GLenum, index: GLuint, params: *mut *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetPointerIndexedvEXT(ctx, pname, index, params) }
}

// -- EXT_direct_state_access

/// `glVertexArrayVertexOffsetEXT`.
pub fn glVertexArrayVertexOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayVertexOffsetEXT", vaobj, buffer, OffsetArray::Vertex, size, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayColorOffsetEXT`.
pub fn glVertexArrayColorOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayColorOffsetEXT", vaobj, buffer, OffsetArray::Color, size, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayEdgeFlagOffsetEXT`.
pub fn glVertexArrayEdgeFlagOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayEdgeFlagOffsetEXT", vaobj, buffer, OffsetArray::EdgeFlag, 1, GL_UNSIGNED_BYTE, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayIndexOffsetEXT`.
pub fn glVertexArrayIndexOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayIndexOffsetEXT", vaobj, buffer, OffsetArray::Index, 1, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayNormalOffsetEXT`.
pub fn glVertexArrayNormalOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayNormalOffsetEXT", vaobj, buffer, OffsetArray::Normal, 3, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayTexCoordOffsetEXT`.
pub fn glVertexArrayTexCoordOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayTexCoordOffsetEXT", vaobj, buffer, OffsetArray::TexCoord, size, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayMultiTexCoordOffsetEXT`.
pub fn glVertexArrayMultiTexCoordOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, texunit: GLenum, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_multi_tex_coord_offset(vaobj, buffer, texunit, size, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArrayVertexAttribOffsetEXT`.
pub fn glVertexArrayVertexAttribOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, index: GLuint, size: GLint, type_: GLenum, normalized: GLboolean, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_attrib_offset("glVertexArrayVertexAttribOffsetEXT", vaobj, buffer, index, size, type_, normalized != 0, stride, offset as usize, false, false);
    ctx.record(r);
}

/// `glVertexArrayVertexAttribIOffsetEXT`.
pub fn glVertexArrayVertexAttribIOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, index: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_attrib_offset("glVertexArrayVertexAttribIOffsetEXT", vaobj, buffer, index, size, type_, false, stride, offset as usize, true, false);
    ctx.record(r);
}

/// `glVertexArrayVertexAttribLOffsetEXT`.
pub fn glVertexArrayVertexAttribLOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, index: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_attrib_offset("glVertexArrayVertexAttribLOffsetEXT", vaobj, buffer, index, size, type_, false, stride, offset as usize, false, true);
    ctx.record(r);
}

/// `glVertexArrayFogCoordOffsetEXT`.
pub fn glVertexArrayFogCoordOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArrayFogCoordOffsetEXT", vaobj, buffer, OffsetArray::FogCoord, 1, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glVertexArraySecondaryColorOffsetEXT`.
pub fn glVertexArraySecondaryColorOffsetEXT(ctx: &mut Context, vaobj: GLuint, buffer: GLuint, size: GLint, type_: GLenum, stride: GLsizei, offset: GLintptr) {
    let r = ctx.vertex_array_offset("glVertexArraySecondaryColorOffsetEXT", vaobj, buffer, OffsetArray::SecondaryColor, size, type_, stride, offset as usize);
    ctx.record(r);
}

/// `glEnableVertexArrayEXT`.
pub fn glEnableVertexArrayEXT(ctx: &mut Context, vaobj: GLuint, array: GLenum) {
    let r = ctx.enable_vertex_array_ext(vaobj, array, true);
    ctx.record(r);
}

/// `glDisableVertexArrayEXT`.
pub fn glDisableVertexArrayEXT(ctx: &mut Context, vaobj: GLuint, array: GLenum) {
    let r = ctx.enable_vertex_array_ext(vaobj, array, false);
    ctx.record(r);
}

/// `glBindVertexArrayAPPLE`.
pub fn glBindVertexArrayAPPLE(ctx: &mut Context, array: GLuint) {
    let r = ctx.bind_vertex_array_apple(array);
    ctx.record(r);
}
