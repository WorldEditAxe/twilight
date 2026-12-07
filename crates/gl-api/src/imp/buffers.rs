//! Buffer objects: names, binding, data, copies, clears, mappings and parameter queries (GL 4.6 chapter 6).
//!
//! Client pointers become slices here, with sizes computed from the arguments (null: nothing). The EXT
//! `Named*` commands whose registry entry is no alias of the core command have their own functions.

use std::ffi::c_void;
use std::slice;

use gl_core::buffers::BufRef;
use gl_core::types::*;
use gl_core::{ClientMem, Context, GlError};

/// `size` bytes at `p` as a slice (`None`: null pointer or negative size).
///
/// # Safety
/// `p` is null or points to `size` readable bytes that stay valid for `'a`.
unsafe fn bytes<'a>(p: *const c_void, size: i64) -> Option<&'a [u8]> {
    if p.is_null() || size < 0 {
        return None;
    }
    // SAFETY: non-null, and the caller guarantees `size` readable bytes.
    Some(unsafe { slice::from_raw_parts(p.cast::<u8>(), size as usize) })
}

/// The destination of a data-returning command: `size` writable bytes at `p` (`None`: null or negative size). The
/// memory may be written after the command returned (deferred completion, see `gl_core::ClientMem`).
///
/// # Safety
/// `p` is null or points to `size` writable bytes that stay valid until the command completes.
unsafe fn client_mem(p: *mut c_void, size: i64) -> Option<ClientMem> {
    if p.is_null() || size < 0 {
        return None;
    }
    // SAFETY: forwarded contract.
    Some(unsafe { ClientMem::from_raw(p.cast::<u8>(), size as usize) })
}

/// Records the error of a command without a result.
fn done(ctx: &mut Context, r: Result<(), GlError>) {
    ctx.record(r);
}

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

/// `glGenBuffers`.
///
/// # Safety
/// `buffers` is null or points to room for `n` names.
pub unsafe fn glGenBuffers(ctx: &mut Context, n: GLsizei, buffers: *mut GLuint) {
    match ctx.gen_buffers(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(buffers, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateBuffers`.
///
/// # Safety
/// `buffers` is null or points to room for `n` names.
pub unsafe fn glCreateBuffers(ctx: &mut Context, n: GLsizei, buffers: *mut GLuint) {
    match ctx.create_buffers(n) {
        // SAFETY: forwarded contract.
        Ok(names) => unsafe { write_names(buffers, &names) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteBuffers`.
///
/// # Safety
/// `buffers` is null or points to `n` names.
pub unsafe fn glDeleteBuffers(ctx: &mut Context, n: GLsizei, buffers: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteBuffers: n < 0"));
    }
    if buffers.is_null() {
        return;
    }
    // SAFETY: the caller guarantees `n` names.
    let names = unsafe { slice::from_raw_parts(buffers, n as usize) };
    ctx.delete_buffers(names);
}

/// `glIsBuffer`.
pub fn glIsBuffer(ctx: &mut Context, buffer: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_buffer(buffer))
}

/// `glBindBuffer`.
pub fn glBindBuffer(ctx: &mut Context, target: GLenum, buffer: GLuint) {
    let r = ctx.bind_buffer(target, buffer);
    done(ctx, r);
}

/// `glBindBufferBase`.
pub fn glBindBufferBase(ctx: &mut Context, target: GLenum, index: GLuint, buffer: GLuint) {
    let r = ctx.bind_buffer_base(target, index, buffer);
    done(ctx, r);
}

/// `glBindBufferRange`.
pub fn glBindBufferRange(ctx: &mut Context, target: GLenum, index: GLuint, buffer: GLuint, offset: GLintptr, size: GLsizeiptr) {
    let r = ctx.bind_buffer_range(target, index, buffer, offset as i64, size as i64);
    done(ctx, r);
}

/// `glBindBufferOffsetEXT`.
pub fn glBindBufferOffsetEXT(ctx: &mut Context, target: GLenum, index: GLuint, buffer: GLuint, offset: GLintptr) {
    let r = ctx.bind_buffer_offset_ext(target, index, buffer, offset as i64);
    done(ctx, r);
}

/// `glBindBuffersBase`.
///
/// # Safety
/// `buffers` is null or points to `count` names.
pub unsafe fn glBindBuffersBase(ctx: &mut Context, target: GLenum, first: GLuint, count: GLsizei, buffers: *const GLuint) {
    let n = count.max(0) as usize;
    // SAFETY: the caller guarantees `count` names when `buffers` is not null.
    let names = (!buffers.is_null()).then(|| unsafe { slice::from_raw_parts(buffers, n) });
    let r = ctx.bind_buffers(target, first, count, names, None);
    done(ctx, r);
}

/// `glBindBuffersRange`.
///
/// # Safety
/// `buffers` is null or points to `count` names; `offsets` and `sizes` point to `count` values when `buffers` is
/// not null.
pub unsafe fn glBindBuffersRange(
    ctx: &mut Context,
    target: GLenum,
    first: GLuint,
    count: GLsizei,
    buffers: *const GLuint,
    offsets: *const GLintptr,
    sizes: *const GLsizeiptr,
) {
    let n = count.max(0) as usize;
    if buffers.is_null() || offsets.is_null() || sizes.is_null() {
        // SAFETY: as above; without ranges this is glBindBuffersBase.
        let names = (!buffers.is_null()).then(|| unsafe { slice::from_raw_parts(buffers, n) });
        let r = ctx.bind_buffers(target, first, count, names, None);
        return done(ctx, r);
    }
    // SAFETY: the caller guarantees `count` values in each array.
    let (names, offs, szs) = unsafe {
        (slice::from_raw_parts(buffers, n), slice::from_raw_parts(offsets, n), slice::from_raw_parts(sizes, n))
    };
    let offs: Vec<i64> = offs.iter().map(|&o| o as i64).collect();
    let szs: Vec<i64> = szs.iter().map(|&s| s as i64).collect();
    let r = ctx.bind_buffers(target, first, count, Some(names), Some((&offs, &szs)));
    done(ctx, r);
}

/// `glBufferData`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glBufferData(ctx: &mut Context, target: GLenum, size: GLsizeiptr, data: *const c_void, usage: GLenum) {
    // SAFETY: forwarded contract.
    let mut r = ctx.buffer_data(BufRef::Target(target), size as i64, unsafe { bytes(data, size as i64) }, usage);
    if r.is_ok() && target == gl_core::enums::GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD && !data.is_null() && size > 0 {
        // AMD_pinned_memory: the buffer's data store is the application's memory.
        r = ctx.pin_buffer_memory(target, data as usize, size as u64);
    }
    done(ctx, r);
}

/// `glNamedBufferData`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glNamedBufferData(ctx: &mut Context, buffer: GLuint, size: GLsizeiptr, data: *const c_void, usage: GLenum) {
    // SAFETY: forwarded contract.
    let r = ctx.buffer_data(BufRef::Named(buffer), size as i64, unsafe { bytes(data, size as i64) }, usage);
    done(ctx, r);
}

/// `glNamedBufferDataEXT`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glNamedBufferDataEXT(ctx: &mut Context, buffer: GLuint, size: GLsizeiptr, data: *const c_void, usage: GLenum) {
    ctx.ext_buffer(buffer);
    // SAFETY: forwarded contract.
    unsafe { glNamedBufferData(ctx, buffer, size, data, usage) }
}

/// `glBufferStorage`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glBufferStorage(ctx: &mut Context, target: GLenum, size: GLsizeiptr, data: *const c_void, flags: GLbitfield) {
    // SAFETY: forwarded contract.
    let r = ctx.buffer_storage(BufRef::Target(target), size as i64, unsafe { bytes(data, size as i64) }, flags);
    done(ctx, r);
}

/// `glNamedBufferStorage`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glNamedBufferStorage(ctx: &mut Context, buffer: GLuint, size: GLsizeiptr, data: *const c_void, flags: GLbitfield) {
    // SAFETY: forwarded contract.
    let r = ctx.buffer_storage(BufRef::Named(buffer), size as i64, unsafe { bytes(data, size as i64) }, flags);
    done(ctx, r);
}

/// `glBufferSubData`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glBufferSubData(ctx: &mut Context, target: GLenum, offset: GLintptr, size: GLsizeiptr, data: *const c_void) {
    // SAFETY: forwarded contract.
    let r = ctx.buffer_sub_data(BufRef::Target(target), offset as i64, size as i64, unsafe { bytes(data, size as i64) });
    done(ctx, r);
}

/// `glNamedBufferSubData`.
///
/// # Safety
/// `data` is null or points to `size` bytes.
pub unsafe fn glNamedBufferSubData(ctx: &mut Context, buffer: GLuint, offset: GLintptr, size: GLsizeiptr, data: *const c_void) {
    // SAFETY: forwarded contract.
    let r = ctx.buffer_sub_data(BufRef::Named(buffer), offset as i64, size as i64, unsafe { bytes(data, size as i64) });
    done(ctx, r);
}

/// `glCopyBufferSubData`.
pub fn glCopyBufferSubData(
    ctx: &mut Context,
    read_target: GLenum,
    write_target: GLenum,
    read_offset: GLintptr,
    write_offset: GLintptr,
    size: GLsizeiptr,
) {
    let r = ctx.copy_buffer_sub_data(
        BufRef::Target(read_target),
        BufRef::Target(write_target),
        read_offset as i64,
        write_offset as i64,
        size as i64,
    );
    done(ctx, r);
}

/// `glCopyNamedBufferSubData`.
pub fn glCopyNamedBufferSubData(
    ctx: &mut Context,
    read_buffer: GLuint,
    write_buffer: GLuint,
    read_offset: GLintptr,
    write_offset: GLintptr,
    size: GLsizeiptr,
) {
    let r = ctx.copy_buffer_sub_data(
        BufRef::Named(read_buffer),
        BufRef::Named(write_buffer),
        read_offset as i64,
        write_offset as i64,
        size as i64,
    );
    done(ctx, r);
}

/// `glNamedCopyBufferSubDataEXT`.
pub fn glNamedCopyBufferSubDataEXT(
    ctx: &mut Context,
    read_buffer: GLuint,
    write_buffer: GLuint,
    read_offset: GLintptr,
    write_offset: GLintptr,
    size: GLsizeiptr,
) {
    ctx.ext_buffer(read_buffer);
    ctx.ext_buffer(write_buffer);
    glCopyNamedBufferSubData(ctx, read_buffer, write_buffer, read_offset, write_offset, size);
}

/// `glGetBufferSubData` (blocking).
///
/// # Safety
/// `data` is null or points to room for `size` bytes.
pub unsafe fn glGetBufferSubData(ctx: &mut Context, target: GLenum, offset: GLintptr, size: GLsizeiptr, data: *mut c_void) {
    // SAFETY: forwarded contract.
    let r = ctx.get_buffer_sub_data_deferred(BufRef::Target(target), offset as i64, size as i64, unsafe { client_mem(data, size as i64) });
    done(ctx, r);
}

/// `glGetNamedBufferSubData` (blocking).
///
/// # Safety
/// `data` is null or points to room for `size` bytes.
pub unsafe fn glGetNamedBufferSubData(ctx: &mut Context, buffer: GLuint, offset: GLintptr, size: GLsizeiptr, data: *mut c_void) {
    // SAFETY: forwarded contract.
    let r = ctx.get_buffer_sub_data_deferred(BufRef::Named(buffer), offset as i64, size as i64, unsafe { client_mem(data, size as i64) });
    done(ctx, r);
}

/// `glGetNamedBufferSubDataEXT` (blocking).
///
/// # Safety
/// `data` is null or points to room for `size` bytes.
pub unsafe fn glGetNamedBufferSubDataEXT(ctx: &mut Context, buffer: GLuint, offset: GLintptr, size: GLsizeiptr, data: *mut c_void) {
    ctx.ext_buffer(buffer);
    // SAFETY: forwarded contract.
    unsafe { glGetNamedBufferSubData(ctx, buffer, offset, size, data) }
}

/// The element a clear reads: `data` as one element of (`format`, `ty`) (`None` for null).
///
/// # Safety
/// `data` is null or points to one element of the format and type.
unsafe fn clear_element<'a>(data: *const c_void, format: GLenum, ty: GLenum) -> Option<&'a [u8]> {
    // SAFETY: forwarded contract (the length is that of one element; 0 for invalid pairs, which fail before use).
    unsafe { bytes(data, Context::clear_data_len(format, ty) as i64) }
}

/// `glClearBufferData`.
///
/// # Safety
/// `data` is null or points to one element of (`format`, `type_`).
pub unsafe fn glClearBufferData(ctx: &mut Context, target: GLenum, internalformat: GLenum, format: GLenum, type_: GLenum, data: *const c_void) {
    // SAFETY: forwarded contract.
    let d = unsafe { clear_element(data, format, type_) };
    let r = ctx.clear_buffer_data(BufRef::Target(target), internalformat, format, type_, d);
    done(ctx, r);
}

/// `glClearNamedBufferData`.
///
/// # Safety
/// `data` is null or points to one element of (`format`, `type_`).
pub unsafe fn glClearNamedBufferData(ctx: &mut Context, buffer: GLuint, internalformat: GLenum, format: GLenum, type_: GLenum, data: *const c_void) {
    // SAFETY: forwarded contract.
    let d = unsafe { clear_element(data, format, type_) };
    let r = ctx.clear_buffer_data(BufRef::Named(buffer), internalformat, format, type_, d);
    done(ctx, r);
}

/// `glClearNamedBufferDataEXT`.
///
/// # Safety
/// `data` is null or points to one element of (`format`, `type_`).
pub unsafe fn glClearNamedBufferDataEXT(ctx: &mut Context, buffer: GLuint, internalformat: GLenum, format: GLenum, type_: GLenum, data: *const c_void) {
    ctx.ext_buffer(buffer);
    // SAFETY: forwarded contract.
    unsafe { glClearNamedBufferData(ctx, buffer, internalformat, format, type_, data) }
}

/// `glClearBufferSubData`.
///
/// # Safety
/// `data` is null or points to one element of (`format`, `type_`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glClearBufferSubData(
    ctx: &mut Context,
    target: GLenum,
    internalformat: GLenum,
    offset: GLintptr,
    size: GLsizeiptr,
    format: GLenum,
    type_: GLenum,
    data: *const c_void,
) {
    // SAFETY: forwarded contract.
    let d = unsafe { clear_element(data, format, type_) };
    let r = ctx.clear_buffer_sub_data(BufRef::Target(target), internalformat, offset as i64, size as i64, format, type_, d);
    done(ctx, r);
}

/// `glClearNamedBufferSubData`.
///
/// # Safety
/// `data` is null or points to one element of (`format`, `type_`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glClearNamedBufferSubData(
    ctx: &mut Context,
    buffer: GLuint,
    internalformat: GLenum,
    offset: GLintptr,
    size: GLsizeiptr,
    format: GLenum,
    type_: GLenum,
    data: *const c_void,
) {
    // SAFETY: forwarded contract.
    let d = unsafe { clear_element(data, format, type_) };
    let r = ctx.clear_buffer_sub_data(BufRef::Named(buffer), internalformat, offset as i64, size as i64, format, type_, d);
    done(ctx, r);
}

/// `glClearNamedBufferSubDataEXT`.
///
/// # Safety
/// `data` is null or points to one element of (`format`, `type_`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glClearNamedBufferSubDataEXT(
    ctx: &mut Context,
    buffer: GLuint,
    internalformat: GLenum,
    offset: GLsizeiptr,
    size: GLsizeiptr,
    format: GLenum,
    type_: GLenum,
    data: *const c_void,
) {
    ctx.ext_buffer(buffer);
    // SAFETY: forwarded contract.
    unsafe { glClearNamedBufferSubData(ctx, buffer, internalformat, offset, size, format, type_, data) }
}

/// `glInvalidateBufferData`.
pub fn glInvalidateBufferData(ctx: &mut Context, buffer: GLuint) {
    let r = ctx.invalidate_buffer(buffer, 0, None);
    done(ctx, r);
}

/// `glInvalidateBufferSubData`.
pub fn glInvalidateBufferSubData(ctx: &mut Context, buffer: GLuint, offset: GLintptr, length: GLsizeiptr) {
    let r = ctx.invalidate_buffer(buffer, offset as i64, Some(length as i64));
    done(ctx, r);
}

/// Writes one buffer parameter.
///
/// # Safety
/// `params` is null or points to one `T`.
unsafe fn write_param<T>(ctx: &mut Context, r: BufRef, pname: GLenum, params: *mut T, conv: fn(i64) -> T) {
    match ctx.buffer_parameter(r, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(conv(v)) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

fn to_i32(v: i64) -> i32 {
    i32::try_from(v).unwrap_or(if v < 0 { i32::MIN } else { i32::MAX })
}

/// `glGetBufferParameteriv`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetBufferParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, BufRef::Target(target), pname, params, to_i32) }
}

/// `glGetBufferParameteri64v`.
///
/// # Safety
/// `params` is null or points to one `GLint64`.
pub unsafe fn glGetBufferParameteri64v(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint64) {
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, BufRef::Target(target), pname, params, |v| v) }
}

/// `glGetNamedBufferParameteriv`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetNamedBufferParameteriv(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, BufRef::Named(buffer), pname, params, to_i32) }
}

/// `glGetNamedBufferParameterivEXT`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetNamedBufferParameterivEXT(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut GLint) {
    ctx.ext_buffer(buffer);
    // SAFETY: forwarded contract.
    unsafe { glGetNamedBufferParameteriv(ctx, buffer, pname, params) }
}

/// `glGetNamedBufferParameteri64v`.
///
/// # Safety
/// `params` is null or points to one `GLint64`.
pub unsafe fn glGetNamedBufferParameteri64v(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut GLint64) {
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, BufRef::Named(buffer), pname, params, |v| v) }
}

/// Writes a mapping pointer.
///
/// # Safety
/// `params` is null or points to one pointer.
unsafe fn write_pointer(ctx: &mut Context, r: BufRef, pname: GLenum, params: *mut *mut c_void) {
    match ctx.buffer_pointer(r, pname) {
        Ok(p) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees room for one pointer.
                unsafe { params.write(p.cast()) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetBufferPointerv`.
///
/// # Safety
/// `params` is null or points to one pointer.
pub unsafe fn glGetBufferPointerv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { write_pointer(ctx, BufRef::Target(target), pname, params) }
}

/// `glGetNamedBufferPointerv`.
///
/// # Safety
/// `params` is null or points to one pointer.
pub unsafe fn glGetNamedBufferPointerv(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { write_pointer(ctx, BufRef::Named(buffer), pname, params) }
}

/// `glGetNamedBufferPointervEXT`.
///
/// # Safety
/// `params` is null or points to one pointer.
pub unsafe fn glGetNamedBufferPointervEXT(ctx: &mut Context, buffer: GLuint, pname: GLenum, params: *mut *mut c_void) {
    ctx.ext_buffer(buffer);
    // SAFETY: forwarded contract.
    unsafe { glGetNamedBufferPointerv(ctx, buffer, pname, params) }
}

/// The pointer of a map command (null on error).
fn mapped(ctx: &mut Context, r: Result<*mut u8, GlError>) -> *mut c_void {
    match r {
        Ok(p) => p.cast(),
        Err(e) => {
            ctx.error(e);
            std::ptr::null_mut()
        }
    }
}

/// `glMapBuffer` (blocking).
pub fn glMapBuffer(ctx: &mut Context, target: GLenum, access: GLenum) -> *mut c_void {
    let r = ctx.map_buffer(BufRef::Target(target), access);
    mapped(ctx, r)
}

/// `glMapNamedBuffer` (blocking).
pub fn glMapNamedBuffer(ctx: &mut Context, buffer: GLuint, access: GLenum) -> *mut c_void {
    let r = ctx.map_buffer(BufRef::Named(buffer), access);
    mapped(ctx, r)
}

/// `glMapNamedBufferEXT` (blocking).
pub fn glMapNamedBufferEXT(ctx: &mut Context, buffer: GLuint, access: GLenum) -> *mut c_void {
    ctx.ext_buffer(buffer);
    glMapNamedBuffer(ctx, buffer, access)
}

/// `glMapBufferRange` (blocking).
pub fn glMapBufferRange(ctx: &mut Context, target: GLenum, offset: GLintptr, length: GLsizeiptr, access: GLbitfield) -> *mut c_void {
    let r = ctx.map_buffer_range(BufRef::Target(target), offset as i64, length as i64, access);
    mapped(ctx, r)
}

/// `glMapNamedBufferRange` (blocking).
pub fn glMapNamedBufferRange(ctx: &mut Context, buffer: GLuint, offset: GLintptr, length: GLsizeiptr, access: GLbitfield) -> *mut c_void {
    let r = ctx.map_buffer_range(BufRef::Named(buffer), offset as i64, length as i64, access);
    mapped(ctx, r)
}

/// `glMapNamedBufferRangeEXT` (blocking).
pub fn glMapNamedBufferRangeEXT(ctx: &mut Context, buffer: GLuint, offset: GLintptr, length: GLsizeiptr, access: GLbitfield) -> *mut c_void {
    ctx.ext_buffer(buffer);
    glMapNamedBufferRange(ctx, buffer, offset, length, access)
}

fn unmapped(ctx: &mut Context, r: Result<bool, GlError>) -> GLboolean {
    match r {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glUnmapBuffer`.
pub fn glUnmapBuffer(ctx: &mut Context, target: GLenum) -> GLboolean {
    let r = ctx.unmap_buffer(BufRef::Target(target));
    unmapped(ctx, r)
}

/// `glUnmapNamedBuffer`.
pub fn glUnmapNamedBuffer(ctx: &mut Context, buffer: GLuint) -> GLboolean {
    let r = ctx.unmap_buffer(BufRef::Named(buffer));
    unmapped(ctx, r)
}

/// `glUnmapNamedBufferEXT`.
pub fn glUnmapNamedBufferEXT(ctx: &mut Context, buffer: GLuint) -> GLboolean {
    ctx.ext_buffer(buffer);
    glUnmapNamedBuffer(ctx, buffer)
}

/// `glFlushMappedBufferRange`.
pub fn glFlushMappedBufferRange(ctx: &mut Context, target: GLenum, offset: GLintptr, length: GLsizeiptr) {
    let r = ctx.flush_mapped_buffer_range(BufRef::Target(target), offset as i64, length as i64);
    done(ctx, r);
}

/// `glFlushMappedNamedBufferRange`.
pub fn glFlushMappedNamedBufferRange(ctx: &mut Context, buffer: GLuint, offset: GLintptr, length: GLsizeiptr) {
    let r = ctx.flush_mapped_buffer_range(BufRef::Named(buffer), offset as i64, length as i64);
    done(ctx, r);
}

/// `glFlushMappedNamedBufferRangeEXT`.
pub fn glFlushMappedNamedBufferRangeEXT(ctx: &mut Context, buffer: GLuint, offset: GLintptr, length: GLsizeiptr) {
    ctx.ext_buffer(buffer);
    glFlushMappedNamedBufferRange(ctx, buffer, offset, length);
}

/// `glBufferPageCommitmentARB`.
pub fn glBufferPageCommitmentARB(ctx: &mut Context, target: GLenum, offset: GLintptr, size: GLsizeiptr, commit: GLboolean) {
    let r = ctx.buffer_page_commitment(BufRef::Target(target), offset as i64, size as i64, commit != 0);
    done(ctx, r);
}

/// `glNamedBufferPageCommitmentARB`.
pub fn glNamedBufferPageCommitmentARB(ctx: &mut Context, buffer: GLuint, offset: GLintptr, size: GLsizeiptr, commit: GLboolean) {
    let r = ctx.buffer_page_commitment(BufRef::Named(buffer), offset as i64, size as i64, commit != 0);
    done(ctx, r);
}

/// `glNamedBufferPageCommitmentEXT`.
pub fn glNamedBufferPageCommitmentEXT(ctx: &mut Context, buffer: GLuint, offset: GLintptr, size: GLsizeiptr, commit: GLboolean) {
    ctx.ext_buffer(buffer);
    glNamedBufferPageCommitmentARB(ctx, buffer, offset, size, commit);
}
