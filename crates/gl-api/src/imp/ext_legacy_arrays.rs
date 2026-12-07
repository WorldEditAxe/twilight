//! Memory-range hints and client element arrays: NV_vertex_array_range, APPLE_vertex_array_range, NV_pixel_data_range,
//! APPLE_element_array and ATI_element_array. The element draws go through the engine's `glDrawElements` /
//! `glDrawRangeElements` on the element array's index memory. State and logic: `gl_core::legacy_arrays`.

use std::ffi::c_void;
use std::slice;

use gl_core::enums::*;
use gl_core::legacy_arrays::{index_size, ElementExt};
use gl_core::types::*;
use gl_core::Context;

use super::buffers::glBindBuffer;
use super::compat_vertex::{glColorPointer, glEdgeFlagPointer, glIndexPointer, glNormalPointer, glTexCoordPointer, glVertexPointer};
use super::draw::{glDrawElements, glDrawRangeElements};
use super::vertex::glVertexAttribPointer;

fn done(ctx: &mut Context, r: gl_core::GlResult<()>) {
    ctx.record(r);
}

// -- vertex array range (NV and APPLE)

/// `glVertexArrayRangeNV`.
///
/// # Safety
/// `pointer` is the start of the range; it is not dereferenced by the engine.
pub unsafe fn glVertexArrayRangeNV(ctx: &mut Context, length: GLsizei, pointer: *const c_void) {
    let r = ctx.vertex_array_range("glVertexArrayRangeNV", length, pointer as usize);
    done(ctx, r);
}

/// `glVertexArrayRangeAPPLE`.
///
/// # Safety
/// As [`glVertexArrayRangeNV`].
pub unsafe fn glVertexArrayRangeAPPLE(ctx: &mut Context, length: GLsizei, pointer: *mut c_void) {
    let r = ctx.vertex_array_range("glVertexArrayRangeAPPLE", length, pointer as usize);
    done(ctx, r);
}

/// `glFlushVertexArrayRangeNV`.
pub fn glFlushVertexArrayRangeNV(ctx: &mut Context) {
    let r = ctx.flush_vertex_array_range("glFlushVertexArrayRangeNV");
    done(ctx, r);
}

/// `glFlushVertexArrayRangeAPPLE`.
///
/// # Safety
/// As [`glVertexArrayRangeAPPLE`].
pub unsafe fn glFlushVertexArrayRangeAPPLE(ctx: &mut Context, _length: GLsizei, _pointer: *mut c_void) {
    let r = ctx.flush_vertex_array_range("glFlushVertexArrayRangeAPPLE");
    done(ctx, r);
}

/// `glVertexArrayParameteriAPPLE`.
pub fn glVertexArrayParameteriAPPLE(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.vertex_array_parameter(pname, param);
    done(ctx, r);
}

// -- pixel data range (NV)

/// `glPixelDataRangeNV`.
///
/// # Safety
/// As [`glVertexArrayRangeNV`].
pub unsafe fn glPixelDataRangeNV(ctx: &mut Context, target: GLenum, length: GLsizei, pointer: *const c_void) {
    let r = ctx.pixel_data_range(target, length, pointer as usize);
    done(ctx, r);
}

/// `glFlushPixelDataRangeNV`.
pub fn glFlushPixelDataRangeNV(ctx: &mut Context, target: GLenum) {
    let r = ctx.flush_pixel_data_range(target);
    done(ctx, r);
}

// -- element arrays

/// `glElementPointerAPPLE`.
///
/// # Safety
/// `pointer` is the index memory of the element arrays drawn by `glDrawElementArrayAPPLE` and the others.
pub unsafe fn glElementPointerAPPLE(ctx: &mut Context, type_: GLenum, pointer: *const c_void) {
    let r = ctx.element_pointer(ElementExt::Apple, "glElementPointerAPPLE", type_, pointer as usize);
    done(ctx, r);
}

/// `glElementPointerATI`.
///
/// # Safety
/// As [`glElementPointerAPPLE`].
pub unsafe fn glElementPointerATI(ctx: &mut Context, type_: GLenum, pointer: *const c_void) {
    let r = ctx.element_pointer(ElementExt::Ati, "glElementPointerATI", type_, pointer as usize);
    done(ctx, r);
}

/// `glDrawElementArrayAPPLE`: the `count` indices from index `first` of the element array.
///
/// # Safety
/// The element array holds the indices (see [`glElementPointerAPPLE`]).
pub unsafe fn glDrawElementArrayAPPLE(ctx: &mut Context, mode: GLenum, first: GLint, count: GLsizei) {
    match ctx.element_draw_source("glDrawElementArrayAPPLE", ElementExt::Apple, i64::from(first)) {
        // SAFETY: forwarded contract.
        Ok((ty, p)) => unsafe { glDrawElements(ctx, mode, count, ty, p as *const c_void) },
        Err(e) => ctx.error(e),
    }
}

/// `glDrawRangeElementArrayAPPLE`.
///
/// # Safety
/// As [`glDrawElementArrayAPPLE`].
pub unsafe fn glDrawRangeElementArrayAPPLE(ctx: &mut Context, mode: GLenum, start: GLuint, end: GLuint, first: GLint, count: GLsizei) {
    match ctx.element_draw_source("glDrawRangeElementArrayAPPLE", ElementExt::Apple, i64::from(first)) {
        // SAFETY: forwarded contract.
        Ok((ty, p)) => unsafe { glDrawRangeElements(ctx, mode, start, end, count, ty, p as *const c_void) },
        Err(e) => ctx.error(e),
    }
}

/// `glMultiDrawElementArrayAPPLE`: the draws with a `first` >= 0 and a `count` > 0 are made, the others skipped.
///
/// # Safety
/// `first` and `count` are null or point to `primcount` values; the element array as [`glDrawElementArrayAPPLE`].
pub unsafe fn glMultiDrawElementArrayAPPLE(ctx: &mut Context, mode: GLenum, first: *const GLint, count: *const GLsizei, primcount: GLsizei) {
    if primcount < 0 {
        return ctx.error(gl_core::GlError::invalid_value("glMultiDrawElementArrayAPPLE: negative primcount"));
    }
    let (ty, base) = match ctx.element_draw_source("glMultiDrawElementArrayAPPLE", ElementExt::Apple, 0) {
        Ok(s) => s,
        Err(e) => return ctx.error(e),
    };
    if first.is_null() || count.is_null() {
        return;
    }
    let n = primcount as usize;
    // SAFETY: the caller guarantees `primcount` values at each pointer.
    let (firsts, counts) = unsafe { (slice::from_raw_parts(first, n), slice::from_raw_parts(count, n)) };
    for (&f, &c) in firsts.iter().zip(counts) {
        if f < 0 || c <= 0 {
            continue;
        }
        let p = base + f as usize * index_size(ty);
        // SAFETY: forwarded contract.
        unsafe { glDrawElements(ctx, mode, c, ty, p as *const c_void) };
    }
}

/// `glMultiDrawRangeElementArrayAPPLE`.
///
/// # Safety
/// As [`glMultiDrawElementArrayAPPLE`].
pub unsafe fn glMultiDrawRangeElementArrayAPPLE(ctx: &mut Context, mode: GLenum, start: GLuint, end: GLuint, first: *const GLint, count: *const GLsizei, primcount: GLsizei) {
    if primcount < 0 {
        return ctx.error(gl_core::GlError::invalid_value("glMultiDrawRangeElementArrayAPPLE: negative primcount"));
    }
    if end < start {
        return ctx.error(gl_core::GlError::invalid_value("glMultiDrawRangeElementArrayAPPLE: end < start"));
    }
    let (ty, base) = match ctx.element_draw_source("glMultiDrawRangeElementArrayAPPLE", ElementExt::Apple, 0) {
        Ok(s) => s,
        Err(e) => return ctx.error(e),
    };
    if first.is_null() || count.is_null() {
        return;
    }
    let n = primcount as usize;
    // SAFETY: the caller guarantees `primcount` values at each pointer.
    let (firsts, counts) = unsafe { (slice::from_raw_parts(first, n), slice::from_raw_parts(count, n)) };
    for (&f, &c) in firsts.iter().zip(counts) {
        if f < 0 || c <= 0 {
            continue;
        }
        let p = base + f as usize * index_size(ty);
        // SAFETY: forwarded contract.
        unsafe { glDrawRangeElements(ctx, mode, start, end, c, ty, p as *const c_void) };
    }
}

/// `glDrawElementArrayATI`: `count` indices of the element array.
///
/// # Safety
/// The element array holds the indices (see [`glElementPointerATI`]).
pub unsafe fn glDrawElementArrayATI(ctx: &mut Context, mode: GLenum, count: GLsizei) {
    match ctx.element_draw_source("glDrawElementArrayATI", ElementExt::Ati, 0) {
        // SAFETY: forwarded contract.
        Ok((ty, p)) => unsafe { glDrawElements(ctx, mode, count, ty, p as *const c_void) },
        Err(e) => ctx.error(e),
    }
}

/// `glDrawRangeElementArrayATI`.
///
/// # Safety
/// As [`glDrawElementArrayATI`].
pub unsafe fn glDrawRangeElementArrayATI(ctx: &mut Context, mode: GLenum, start: GLuint, end: GLuint, count: GLsizei) {
    match ctx.element_draw_source("glDrawRangeElementArrayATI", ElementExt::Ati, 0) {
        // SAFETY: forwarded contract.
        Ok((ty, p)) => unsafe { glDrawRangeElements(ctx, mode, start, end, count, ty, p as *const c_void) },
        Err(e) => ctx.error(e),
    }
}

// -- ATI_vertex_array_object and ATI_map_object_buffer (object buffers are GL buffer objects)

/// `glNewObjectBufferATI`.
///
/// # Safety
/// `pointer` is null or points to `size` bytes.
pub unsafe fn glNewObjectBufferATI(ctx: &mut Context, size: GLsizei, pointer: *const c_void, usage: GLenum) -> GLuint {
    let data = (!pointer.is_null() && size > 0).then(|| unsafe { slice::from_raw_parts(pointer.cast::<u8>(), size as usize) });
    match ctx.new_object_buffer(size, data, usage) {
        Ok(name) => name,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glIsObjectBufferATI`.
pub fn glIsObjectBufferATI(ctx: &mut Context, buffer: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_object_buffer(buffer))
}

/// `glUpdateObjectBufferATI`.
///
/// # Safety
/// `pointer` is null or points to `size` bytes.
pub unsafe fn glUpdateObjectBufferATI(ctx: &mut Context, buffer: GLuint, offset: GLuint, size: GLsizei, pointer: *const c_void, preserve: GLenum) {
    let data = (!pointer.is_null() && size > 0).then(|| unsafe { slice::from_raw_parts(pointer.cast::<u8>(), size as usize) });
    let r = ctx.update_object_buffer(buffer, offset, size, data, preserve);
    done(ctx, r);
}

/// `glFreeObjectBufferATI`.
pub fn glFreeObjectBufferATI(ctx: &mut Context, buffer: GLuint) {
    let r = ctx.free_object_buffer(buffer);
    done(ctx, r);
}

/// `glGetObjectBufferfvATI`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetObjectBufferfvATI(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut GLfloat) {
    match ctx.object_buffer_param(buffer, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v as GLfloat) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetObjectBufferivATI`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetObjectBufferivATI(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.object_buffer_param(buffer, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v as GLint) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glMapObjectBufferATI`: the pointer is null for a name that is not an object buffer.
pub fn glMapObjectBufferATI(ctx: &mut Context, buffer: GLuint) -> *mut c_void {
    match ctx.map_object_buffer(buffer) {
        Ok(p) => p.cast(),
        Err(e) => {
            ctx.error(e);
            std::ptr::null_mut()
        }
    }
}

/// `glUnmapObjectBufferATI`.
pub fn glUnmapObjectBufferATI(ctx: &mut Context, buffer: GLuint) {
    let r = ctx.unmap_object_buffer(buffer);
    done(ctx, r);
}

/// `glArrayObjectATI`: the conventional array `array` takes its pointer from `buffer` at `offset`, as its pointer
/// command does with `buffer` bound to `GL_ARRAY_BUFFER`.
pub fn glArrayObjectATI(ctx: &mut Context, array: GLenum, size: GLint, type_: GLenum, stride: GLsizei, buffer: GLuint, offset: GLuint) {
    if !ctx.is_object_buffer(buffer) {
        return ctx.error(gl_core::GlError::invalid_value("glArrayObjectATI: not an object buffer"));
    }
    match ctx.object_buffer_param(buffer, GL_OBJECT_BUFFER_SIZE_ATI) {
        Ok(size) if i64::from(offset) > size => return ctx.error(gl_core::GlError::invalid_value("glArrayObjectATI: offset is larger than the object buffer")),
        Err(e) => return ctx.error(e),
        Ok(_) => {}
    }
    let p = offset as usize as *const c_void;
    let prev = ctx.bound_buffer_name(GL_ARRAY_BUFFER);
    glBindBuffer(ctx, GL_ARRAY_BUFFER, buffer);
    match array {
        GL_VERTEX_ARRAY => glVertexPointer(ctx, size, type_, stride, p),
        GL_NORMAL_ARRAY => glNormalPointer(ctx, type_, stride, p),
        GL_COLOR_ARRAY => glColorPointer(ctx, size, type_, stride, p),
        GL_INDEX_ARRAY => glIndexPointer(ctx, type_, stride, p),
        GL_TEXTURE_COORD_ARRAY => glTexCoordPointer(ctx, size, type_, stride, p),
        GL_EDGE_FLAG_ARRAY => glEdgeFlagPointer(ctx, stride, p),
        _ => ctx.error(gl_core::GlError::invalid_enum("glArrayObjectATI: invalid array")),
    }
    glBindBuffer(ctx, GL_ARRAY_BUFFER, prev);
}

/// `glGetArrayObjectivATI`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetArrayObjectivATI(ctx: &mut Context, array: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.array_object_param(array, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v as GLint) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetArrayObjectfvATI`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetArrayObjectfvATI(ctx: &mut Context, array: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.array_object_param(array, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v as GLfloat) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glVertexAttribArrayObjectATI`: the generic attribute `index` takes its pointer from `buffer` at `offset`.
pub fn glVertexAttribArrayObjectATI(ctx: &mut Context, index: GLuint, size: GLint, type_: GLenum, normalized: GLboolean, stride: GLsizei, buffer: GLuint, offset: GLuint) {
    if !ctx.is_object_buffer(buffer) {
        return ctx.error(gl_core::GlError::invalid_value("glVertexAttribArrayObjectATI: not an object buffer"));
    }
    let prev = ctx.bound_buffer_name(GL_ARRAY_BUFFER);
    glBindBuffer(ctx, GL_ARRAY_BUFFER, buffer);
    glVertexAttribPointer(ctx, index, size, type_, normalized, stride, offset as usize as *const c_void);
    glBindBuffer(ctx, GL_ARRAY_BUFFER, prev);
}

// -- APPLE_texture_range

/// `glTextureRangeAPPLE`.
///
/// # Safety
/// `pointer` is the start of the range; it is not dereferenced by the engine.
pub unsafe fn glTextureRangeAPPLE(ctx: &mut Context, target: GLenum, length: GLsizei, pointer: *const c_void) {
    let r = ctx.texture_range(target, length, pointer as usize);
    done(ctx, r);
}

/// `glGetTexParameterPointervAPPLE`.
///
/// # Safety
/// `params` is null or points to room for one pointer.
pub unsafe fn glGetTexParameterPointervAPPLE(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut *mut c_void) {
    if pname != GL_TEXTURE_RANGE_POINTER_APPLE {
        return ctx.error(gl_core::GlError::invalid_enum("glGetTexParameterPointervAPPLE: invalid pname"));
    }
    match ctx.texture_range_pointer(target) {
        Ok(p) => {
            if !params.is_null() {
                // SAFETY: room for one pointer by the contract.
                unsafe { *params = p as *mut c_void };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetVertexAttribArrayObjectfvATI`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetVertexAttribArrayObjectfvATI(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLfloat) {
    match ctx.vertex_attrib_array_object_param(index, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v as GLfloat) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetVertexAttribArrayObjectivATI`.
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glGetVertexAttribArrayObjectivATI(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.vertex_attrib_array_object_param(index, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: one value by the contract.
                unsafe { params.write(v as GLint) };
            }
        }
        Err(e) => ctx.error(e),
    }
}
