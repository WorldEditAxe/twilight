//! Vertex arrays (GL 4.6 chapter 10): vertex array objects, attribute enables, formats, pointers, bindings, divisors,
//! the element buffer and the vertex attribute queries. The current attribute value commands
//! (`glVertexAttrib*`) are in `vertex_attribs.rs`.
//!
//! `glVertexAttrib*Pointer`'s pointer argument is an offset into the bound `GL_ARRAY_BUFFER`, or (compatibility
//! profile / OpenGL ES, vertex array object 0, no buffer bound) a client address the engine stores as given.

use std::ffi::c_void;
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

/// `glGenVertexArrays`.
///
/// # Safety
/// `arrays` is null or points to room for `n` names.
pub unsafe fn glGenVertexArrays(ctx: &mut Context, n: GLsizei, arrays: *mut GLuint) {
    match ctx.gen_vertex_arrays(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(arrays, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateVertexArrays`.
///
/// # Safety
/// `arrays` is null or points to room for `n` names.
pub unsafe fn glCreateVertexArrays(ctx: &mut Context, n: GLsizei, arrays: *mut GLuint) {
    match ctx.create_vertex_arrays(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(arrays, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteVertexArrays`.
///
/// # Safety
/// `arrays` is null or points to `n` names.
pub unsafe fn glDeleteVertexArrays(ctx: &mut Context, n: GLsizei, arrays: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteVertexArrays: n < 0"));
    }
    if arrays.is_null() {
        return;
    }
    // SAFETY: the caller guarantees `n` names.
    ctx.delete_vertex_arrays(unsafe { slice::from_raw_parts(arrays, n as usize) });
}

/// `glIsVertexArray`.
pub fn glIsVertexArray(ctx: &mut Context, array: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_vertex_array(array))
}

/// `glBindVertexArray`.
pub fn glBindVertexArray(ctx: &mut Context, array: GLuint) {
    let r = ctx.bind_vertex_array(array);
    ctx.record(r);
}

/// `glEnableVertexAttribArray`.
pub fn glEnableVertexAttribArray(ctx: &mut Context, index: GLuint) {
    let r = ctx.enable_vertex_attrib_array(index, true);
    ctx.record(r);
}

/// `glDisableVertexAttribArray`.
pub fn glDisableVertexAttribArray(ctx: &mut Context, index: GLuint) {
    let r = ctx.enable_vertex_attrib_array(index, false);
    ctx.record(r);
}

/// `glEnableVertexArrayAttrib`.
pub fn glEnableVertexArrayAttrib(ctx: &mut Context, vaobj: GLuint, index: GLuint) {
    let r = ctx.enable_vertex_array_attrib(vaobj, index, true);
    ctx.record(r);
}

/// `glDisableVertexArrayAttrib`.
pub fn glDisableVertexArrayAttrib(ctx: &mut Context, vaobj: GLuint, index: GLuint) {
    let r = ctx.enable_vertex_array_attrib(vaobj, index, false);
    ctx.record(r);
}

/// `glVertexAttribPointer`.
pub fn glVertexAttribPointer(ctx: &mut Context, index: GLuint, size: GLint, type_: GLenum, normalized: GLboolean, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.vertex_attrib_pointer(index, size, type_, normalized != 0, stride, pointer as usize, false, false);
    ctx.record(r);
}

/// `glVertexAttribIPointer`.
pub fn glVertexAttribIPointer(ctx: &mut Context, index: GLuint, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.vertex_attrib_pointer(index, size, type_, false, stride, pointer as usize, true, false);
    ctx.record(r);
}

/// `glVertexAttribLPointer`.
pub fn glVertexAttribLPointer(ctx: &mut Context, index: GLuint, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.vertex_attrib_pointer(index, size, type_, false, stride, pointer as usize, false, true);
    ctx.record(r);
}

/// `glVertexAttribFormat`.
pub fn glVertexAttribFormat(ctx: &mut Context, attribindex: GLuint, size: GLint, type_: GLenum, normalized: GLboolean, relativeoffset: GLuint) {
    let r = ctx.vertex_attrib_format(attribindex, size, type_, normalized != 0, relativeoffset, false, false);
    ctx.record(r);
}

/// `glVertexAttribIFormat`.
pub fn glVertexAttribIFormat(ctx: &mut Context, attribindex: GLuint, size: GLint, type_: GLenum, relativeoffset: GLuint) {
    let r = ctx.vertex_attrib_format(attribindex, size, type_, false, relativeoffset, true, false);
    ctx.record(r);
}

/// `glVertexAttribLFormat`.
pub fn glVertexAttribLFormat(ctx: &mut Context, attribindex: GLuint, size: GLint, type_: GLenum, relativeoffset: GLuint) {
    let r = ctx.vertex_attrib_format(attribindex, size, type_, false, relativeoffset, false, true);
    ctx.record(r);
}

/// `glVertexArrayAttribFormat`.
pub fn glVertexArrayAttribFormat(ctx: &mut Context, vaobj: GLuint, attribindex: GLuint, size: GLint, type_: GLenum, normalized: GLboolean, relativeoffset: GLuint) {
    let r = ctx.vertex_array_attrib_format(vaobj, attribindex, size, type_, normalized != 0, relativeoffset, false, false);
    ctx.record(r);
}

/// `glVertexArrayAttribIFormat`.
pub fn glVertexArrayAttribIFormat(ctx: &mut Context, vaobj: GLuint, attribindex: GLuint, size: GLint, type_: GLenum, relativeoffset: GLuint) {
    let r = ctx.vertex_array_attrib_format(vaobj, attribindex, size, type_, false, relativeoffset, true, false);
    ctx.record(r);
}

/// `glVertexArrayAttribLFormat`.
pub fn glVertexArrayAttribLFormat(ctx: &mut Context, vaobj: GLuint, attribindex: GLuint, size: GLint, type_: GLenum, relativeoffset: GLuint) {
    let r = ctx.vertex_array_attrib_format(vaobj, attribindex, size, type_, false, relativeoffset, false, true);
    ctx.record(r);
}

/// `glVertexAttribBinding`.
pub fn glVertexAttribBinding(ctx: &mut Context, attribindex: GLuint, bindingindex: GLuint) {
    let r = ctx.vertex_attrib_binding(attribindex, bindingindex);
    ctx.record(r);
}

/// `glVertexArrayAttribBinding`.
pub fn glVertexArrayAttribBinding(ctx: &mut Context, vaobj: GLuint, attribindex: GLuint, bindingindex: GLuint) {
    let r = ctx.vertex_array_attrib_binding(vaobj, attribindex, bindingindex);
    ctx.record(r);
}

/// `glBindVertexBuffer`.
pub fn glBindVertexBuffer(ctx: &mut Context, bindingindex: GLuint, buffer: GLuint, offset: GLintptr, stride: GLsizei) {
    let r = ctx.bind_vertex_buffer(bindingindex, buffer, offset as i64, stride);
    ctx.record(r);
}

/// `glVertexArrayVertexBuffer`.
pub fn glVertexArrayVertexBuffer(ctx: &mut Context, vaobj: GLuint, bindingindex: GLuint, buffer: GLuint, offset: GLintptr, stride: GLsizei) {
    let r = ctx.vertex_array_vertex_buffer(vaobj, bindingindex, buffer, offset as i64, stride);
    ctx.record(r);
}

/// The `count` entries at `p` (`None`: null pointer or non-positive count).
///
/// # Safety
/// `p` is null or points to `count` readable values.
unsafe fn entries<'a, T>(p: *const T, count: GLsizei) -> Option<&'a [T]> {
    if p.is_null() || count <= 0 {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `count` readable values.
    Some(unsafe { slice::from_raw_parts(p, count as usize) })
}

/// `glBindVertexBuffers`.
///
/// # Safety
/// Each pointer is null or points to `count` values.
pub unsafe fn glBindVertexBuffers(ctx: &mut Context, first: GLuint, count: GLsizei, buffers: *const GLuint, offsets: *const GLintptr, strides: *const GLsizei) {
    // SAFETY: forwarded contract.
    let (b, o, s) = unsafe { (entries(buffers, count), entries(offsets, count), entries(strides, count)) };
    let o: Option<Vec<i64>> = o.map(|o| o.iter().map(|&v| v as i64).collect());
    let r = ctx.bind_vertex_buffers(first, count, b, o.as_deref(), s);
    ctx.record(r);
}

/// `glVertexArrayVertexBuffers`.
///
/// # Safety
/// Each pointer is null or points to `count` values.
pub unsafe fn glVertexArrayVertexBuffers(ctx: &mut Context, vaobj: GLuint, first: GLuint, count: GLsizei, buffers: *const GLuint, offsets: *const GLintptr, strides: *const GLsizei) {
    // SAFETY: forwarded contract.
    let (b, o, s) = unsafe { (entries(buffers, count), entries(offsets, count), entries(strides, count)) };
    let o: Option<Vec<i64>> = o.map(|o| o.iter().map(|&v| v as i64).collect());
    let r = ctx.vertex_array_vertex_buffers(vaobj, first, count, b, o.as_deref(), s);
    ctx.record(r);
}

/// `glVertexBindingDivisor`.
pub fn glVertexBindingDivisor(ctx: &mut Context, bindingindex: GLuint, divisor: GLuint) {
    let r = ctx.vertex_binding_divisor(bindingindex, divisor);
    ctx.record(r);
}

/// `glVertexArrayBindingDivisor`.
pub fn glVertexArrayBindingDivisor(ctx: &mut Context, vaobj: GLuint, bindingindex: GLuint, divisor: GLuint) {
    let r = ctx.vertex_array_binding_divisor(vaobj, bindingindex, divisor);
    ctx.record(r);
}

/// `glVertexAttribDivisor`.
pub fn glVertexAttribDivisor(ctx: &mut Context, index: GLuint, divisor: GLuint) {
    let r = ctx.vertex_attrib_divisor(index, divisor);
    ctx.record(r);
}

/// `glVertexArrayElementBuffer`.
pub fn glVertexArrayElementBuffer(ctx: &mut Context, vaobj: GLuint, buffer: GLuint) {
    let r = ctx.vertex_array_element_buffer(vaobj, buffer);
    ctx.record(r);
}

// -- queries

/// Runs a query returning values and hands them to `write` with the out slice (null `out`: nothing is written).
///
/// # Safety
/// `out` is null or points to room for the values of the query.
unsafe fn query_values<T>(ctx: &mut Context, r: Result<gl_core::Values, GlError>, out: *mut T, write: impl FnOnce(&gl_core::Values, &mut [T])) {
    match r {
        Ok(v) => {
            if !out.is_null() {
                // SAFETY: the caller guarantees room for `v.len()` values.
                write(&v, unsafe { slice::from_raw_parts_mut(out, v.len()) });
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetVertexAttribiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (at most four).
pub unsafe fn glGetVertexAttribiv(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_vertex_attrib(index, pname, "glGetVertexAttribiv");
    // SAFETY: forwarded contract.
    unsafe { query_values(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetVertexAttribfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (at most four).
pub unsafe fn glGetVertexAttribfv(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_vertex_attrib(index, pname, "glGetVertexAttribfv");
    // SAFETY: forwarded contract.
    unsafe { query_values(ctx, r, params, |v, o| v.write_f32(o)) }
}

/// `glGetVertexAttribdv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (at most four).
pub unsafe fn glGetVertexAttribdv(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLdouble) {
    let r = ctx.get_vertex_attrib(index, pname, "glGetVertexAttribdv");
    // SAFETY: forwarded contract.
    unsafe { query_values(ctx, r, params, |v, o| v.write_f64(o)) }
}

/// `glGetVertexAttribLdv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (at most four).
pub unsafe fn glGetVertexAttribLdv(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLdouble) {
    let r = ctx.get_vertex_attrib(index, pname, "glGetVertexAttribLdv");
    // SAFETY: forwarded contract.
    unsafe { query_values(ctx, r, params, |v, o| v.write_f64(o)) }
}

/// `glGetVertexAttribIiv`: integer values keep their bits (the current value of an integer attribute).
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (at most four).
pub unsafe fn glGetVertexAttribIiv(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_vertex_attrib(index, pname, "glGetVertexAttribIiv");
    // SAFETY: forwarded contract.
    unsafe {
        query_values(ctx, r, params, |v, o| {
            let mut w = [0i64; 4];
            v.write_i64(&mut w[..o.len()]);
            for (d, s) in o.iter_mut().zip(w) {
                *d = s as i32;
            }
        })
    }
}

/// `glGetVertexAttribIuiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname` (at most four).
pub unsafe fn glGetVertexAttribIuiv(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLuint) {
    let r = ctx.get_vertex_attrib(index, pname, "glGetVertexAttribIuiv");
    // SAFETY: forwarded contract.
    unsafe {
        query_values(ctx, r, params, |v, o| {
            let mut w = [0i64; 4];
            v.write_i64(&mut w[..o.len()]);
            for (d, s) in o.iter_mut().zip(w) {
                *d = s as u32;
            }
        })
    }
}

/// `glGetVertexAttribPointerv`.
///
/// # Safety
/// `pointer` is null or points to one pointer.
pub unsafe fn glGetVertexAttribPointerv(ctx: &mut Context, index: GLuint, pname: GLenum, pointer: *mut *mut c_void) {
    match ctx.get_vertex_attrib_pointer(index, pname) {
        Ok(p) => {
            if !pointer.is_null() {
                // SAFETY: the caller guarantees room for one pointer.
                unsafe { pointer.write(p as *mut c_void) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetVertexArrayiv`.
///
/// # Safety
/// `param` is null or points to one `GLint`.
pub unsafe fn glGetVertexArrayiv(ctx: &mut Context, vaobj: GLuint, pname: GLenum, param: *mut GLint) {
    let r = ctx.get_vertex_array_iv(vaobj, pname);
    // SAFETY: forwarded contract.
    unsafe { query_values(ctx, r, param, |v, o| v.write_i32(o)) }
}

/// `glGetVertexArrayIndexediv`.
///
/// # Safety
/// `param` is null or points to one `GLint`.
pub unsafe fn glGetVertexArrayIndexediv(ctx: &mut Context, vaobj: GLuint, index: GLuint, pname: GLenum, param: *mut GLint) {
    let r = ctx.get_vertex_array_indexed_iv(vaobj, index, pname);
    // SAFETY: forwarded contract.
    unsafe { query_values(ctx, r, param, |v, o| v.write_i32(o)) }
}

/// `glGetVertexArrayIndexed64iv`.
///
/// # Safety
/// `param` is null or points to one `GLint64`.
pub unsafe fn glGetVertexArrayIndexed64iv(ctx: &mut Context, vaobj: GLuint, index: GLuint, pname: GLenum, param: *mut GLint64) {
    match ctx.get_vertex_array_indexed_64iv(vaobj, index, pname) {
        Ok(v) => {
            if !param.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { param.write(v) };
            }
        }
        Err(e) => ctx.error(e),
    }
}
