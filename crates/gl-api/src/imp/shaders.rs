//! Shader objects (GL 4.6 section 7.1-7.2), SPIR-V shaders (ARB_gl_spirv), named strings and `#include`
//! (ARB_shading_language_include) and KHR_parallel_shader_compile.

use std::ffi::c_void;
use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

use super::textures::write_result;

/// A NUL-terminated C string as text (invalid UTF-8 is replaced); `None` for a null pointer.
///
/// # Safety
/// `p` is null or points to a NUL-terminated string.
pub(super) unsafe fn c_string(p: *const GLchar) -> Option<String> {
    if p.is_null() {
        return None;
    }
    // SAFETY: the caller guarantees a NUL-terminated string.
    Some(unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

/// A string argument with a length (`length >= 0`: that many bytes; negative: NUL terminated); `None` for a null
/// pointer.
///
/// # Safety
/// `p` is null, or points to `len` readable bytes (`len >= 0`) or to a NUL-terminated string (`len < 0`).
pub(super) unsafe fn sized_string(p: *const GLchar, len: GLint) -> Option<String> {
    if p.is_null() {
        return None;
    }
    if len < 0 {
        // SAFETY: forwarded contract.
        return unsafe { c_string(p) };
    }
    // SAFETY: the caller guarantees `len` readable bytes.
    Some(String::from_utf8_lossy(unsafe { slice::from_raw_parts(p.cast::<u8>(), len as usize) }).into_owned())
}

/// Writes a string the way the `glGet*InfoLog` / `glGetShaderSource` family does: at most `buf_size - 1` bytes and a
/// NUL terminator, the number of bytes written (without the terminator) to `length`. A negative `buf_size` is
/// INVALID_VALUE.
///
/// # Safety
/// `buf` is null or points to `buf_size` writable bytes; `length` is null or writable.
pub(super) unsafe fn write_string(ctx: &mut Context, s: &str, buf_size: GLsizei, length: *mut GLsizei, buf: *mut GLchar) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("bufSize < 0"));
    }
    let n = if buf_size == 0 { 0 } else { s.len().min(buf_size as usize - 1) };
    if !buf.is_null() && buf_size > 0 {
        // SAFETY: the caller guarantees `buf_size` writable bytes, and `n + 1 <= buf_size`.
        let out = unsafe { slice::from_raw_parts_mut(buf.cast::<u8>(), n + 1) };
        out[..n].copy_from_slice(&s.as_bytes()[..n]);
        out[n] = 0;
    }
    if !length.is_null() {
        // SAFETY: the caller guarantees `length` is writable when not null.
        unsafe { *length = n as GLsizei };
    }
}

/// The strings of `glShaderSource` / `glCompileShaderIncludeARB`: `count` pointers with optional lengths.
///
/// # Safety
/// `strings` is null or points to `count` string pointers, each as [`sized_string`] requires; `lengths` is null or
/// points to `count` lengths.
pub(super) unsafe fn string_array(strings: *const *const GLchar, lengths: *const GLint, count: GLsizei) -> Vec<Option<String>> {
    if count <= 0 || strings.is_null() {
        return vec![None; count.max(0) as usize];
    }
    // SAFETY: the caller guarantees `count` pointers.
    let ptrs = unsafe { slice::from_raw_parts(strings, count as usize) };
    // SAFETY: the caller guarantees `count` lengths when not null.
    let lens = (!lengths.is_null()).then(|| unsafe { slice::from_raw_parts(lengths, count as usize) });
    ptrs.iter()
        .enumerate()
        // SAFETY: each pointer is valid as `sized_string` requires.
        .map(|(i, p)| unsafe { sized_string(*p, lens.map_or(-1, |l| l[i])) })
        .collect()
}

/// `glCreateShader`.
pub fn glCreateShader(ctx: &mut Context, ty: GLenum) -> GLuint {
    match ctx.create_shader(ty) {
        Ok(n) => n,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glDeleteShader`.
pub fn glDeleteShader(ctx: &mut Context, shader: GLuint) {
    let r = ctx.delete_shader(shader);
    ctx.record(r);
}

/// `glIsShader`.
pub fn glIsShader(ctx: &mut Context, shader: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_shader(shader))
}

/// `glShaderSource`.
///
/// # Safety
/// `string` points to `count` pointers to strings (NUL terminated, or `length[i]` bytes long); `length` is null or
/// points to `count` lengths.
pub unsafe fn glShaderSource(ctx: &mut Context, shader: GLuint, count: GLsizei, string: *const *const GLchar, length: *const GLint) {
    if let Err(e) = ctx.shader_source_check(shader, count) {
        return ctx.error(e);
    }
    // SAFETY: forwarded contract.
    let parts: Vec<String> = unsafe { string_array(string, length, count) }.into_iter().map(Option::unwrap_or_default).collect();
    let r = ctx.shader_source(shader, count, &parts);
    ctx.record(r);
}

/// `glShaderSourceARB` (the same with a mutable pointer array).
///
/// # Safety
/// As [`glShaderSource`].
pub unsafe fn glShaderSourceARB(ctx: &mut Context, shader: GLuint, count: GLsizei, string: *mut *const GLchar, length: *const GLint) {
    // SAFETY: forwarded contract.
    unsafe { glShaderSource(ctx, shader, count, string.cast_const(), length) }
}

/// `glGetShaderSource`.
///
/// # Safety
/// `source` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetShaderSource(ctx: &mut Context, shader: GLuint, buf_size: GLsizei, length: *mut GLsizei, source: *mut GLchar) {
    match ctx.get_shader_source(shader) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, source) },
        Err(e) => ctx.error(e),
    }
}

/// `glCompileShader`.
pub fn glCompileShader(ctx: &mut Context, shader: GLuint) {
    let r = ctx.compile_shader(shader);
    ctx.record(r);
}

/// `glGetShaderiv`.
///
/// # Safety
/// `params` is null or writable.
pub unsafe fn glGetShaderiv(ctx: &mut Context, shader: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_shader_iv(shader, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees `params` is writable.
                unsafe { *params = v };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetShaderInfoLog`.
///
/// # Safety
/// `info_log` is null or points to `bufSize` writable bytes; `length` is null or writable.
pub unsafe fn glGetShaderInfoLog(ctx: &mut Context, shader: GLuint, buf_size: GLsizei, length: *mut GLsizei, info_log: *mut GLchar) {
    match ctx.get_shader_info_log(shader) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, length, info_log) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetShaderPrecisionFormat`.
///
/// # Safety
/// `range` is null or points to two writable `GLint`s; `precision` is null or writable.
pub unsafe fn glGetShaderPrecisionFormat(ctx: &mut Context, shadertype: GLenum, precisiontype: GLenum, range: *mut GLint, precision: *mut GLint) {
    match ctx.get_shader_precision_format(shadertype, precisiontype) {
        Ok((r, p)) => {
            if !range.is_null() {
                // SAFETY: the caller guarantees two writable values.
                unsafe { slice::from_raw_parts_mut(range, 2) }.copy_from_slice(&r);
            }
            if !precision.is_null() {
                // SAFETY: the caller guarantees `precision` is writable.
                unsafe { *precision = p };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glReleaseShaderCompiler`: the compiler keeps no resources.
pub fn glReleaseShaderCompiler(_ctx: &mut Context) {}

/// `glShaderBinary`.
///
/// # Safety
/// `shaders` points to `count` names; `binary` is null or points to `length` bytes.
pub unsafe fn glShaderBinary(ctx: &mut Context, count: GLsizei, shaders: *const GLuint, binary_format: GLenum, binary: *const c_void, length: GLsizei) {
    // SAFETY: the caller guarantees `count` names when the pointer is not null.
    let names = if shaders.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(shaders, count.max(0) as usize) } };
    // SAFETY: the caller guarantees `length` readable bytes when the pointer is not null.
    let bin = if binary.is_null() || length < 0 { &[][..] } else { unsafe { slice::from_raw_parts(binary.cast::<u8>(), length as usize) } };
    let r = ctx.shader_binary(count, names, binary_format, bin, length);
    ctx.record(r);
}

/// `glSpecializeShader`.
///
/// # Safety
/// `entry` is a NUL-terminated string; the index and value arrays are null or have `numSpecializationConstants`
/// entries.
pub unsafe fn glSpecializeShader(ctx: &mut Context, shader: GLuint, entry: *const GLchar, num: GLuint, index: *const GLuint, value: *const GLuint) {
    // SAFETY: the caller guarantees a NUL-terminated entry point name.
    let entry = unsafe { c_string(entry) }.unwrap_or_default();
    let n = if index.is_null() || value.is_null() { 0 } else { num as usize };
    // SAFETY: the caller guarantees `num` entries in both arrays when they are not null.
    let (idx, val) = unsafe { (slice::from_raw_parts(index, n), slice::from_raw_parts(value, n)) };
    let r = ctx.specialize_shader(shader, &entry, idx, val, n as u32);
    ctx.record(r);
}

/// `glMaxShaderCompilerThreadsKHR`.
pub fn glMaxShaderCompilerThreadsKHR(ctx: &mut Context, count: GLuint) {
    ctx.max_shader_compiler_threads(count);
}

// -- GL_ARB_shading_language_include -------------------------------------------------------------------------------

/// `glNamedStringARB`.
///
/// # Safety
/// `name` is null or valid as [`sized_string`] requires for `namelen`, `string` likewise for `stringlen`.
pub unsafe fn glNamedStringARB(ctx: &mut Context, ty: GLenum, namelen: GLint, name: *const GLchar, stringlen: GLint, string: *const GLchar) {
    // SAFETY: forwarded contract.
    let (n, s) = unsafe { (sized_string(name, namelen), sized_string(string, stringlen)) };
    let r = ctx.named_string(ty, n.as_deref(), s.as_deref());
    ctx.record(r);
}

/// `glDeleteNamedStringARB`.
///
/// # Safety
/// `name` is null or valid as [`sized_string`] requires.
pub unsafe fn glDeleteNamedStringARB(ctx: &mut Context, namelen: GLint, name: *const GLchar) {
    // SAFETY: forwarded contract.
    let n = unsafe { sized_string(name, namelen) };
    let r = ctx.delete_named_string(n.as_deref());
    ctx.record(r);
}

/// `glIsNamedStringARB`.
///
/// # Safety
/// `name` is null or valid as [`sized_string`] requires.
pub unsafe fn glIsNamedStringARB(ctx: &mut Context, namelen: GLint, name: *const GLchar) -> GLboolean {
    // SAFETY: forwarded contract.
    let n = unsafe { sized_string(name, namelen) };
    GLboolean::from(ctx.is_named_string(n.as_deref()))
}

/// `glGetNamedStringARB`.
///
/// # Safety
/// `name` as [`sized_string`] requires; `string` is null or points to `bufSize` writable bytes; `stringlen` is null
/// or writable.
pub unsafe fn glGetNamedStringARB(ctx: &mut Context, namelen: GLint, name: *const GLchar, buf_size: GLsizei, stringlen: *mut GLint, string: *mut GLchar) {
    // SAFETY: forwarded contract.
    let n = unsafe { sized_string(name, namelen) };
    match ctx.get_named_string(n.as_deref()) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_string(ctx, &s, buf_size, stringlen, string) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetNamedStringivARB`.
///
/// # Safety
/// `name` as [`sized_string`] requires; `params` is null or writable.
pub unsafe fn glGetNamedStringivARB(ctx: &mut Context, namelen: GLint, name: *const GLchar, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    let n = unsafe { sized_string(name, namelen) };
    match ctx.get_named_string_iv(n.as_deref(), pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees `params` is writable.
                unsafe { *params = v };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glCompileShaderIncludeARB`.
///
/// # Safety
/// `path` is null or points to `count` pointers valid as [`sized_string`] requires; `length` is null or points to
/// `count` lengths.
pub unsafe fn glCompileShaderIncludeARB(ctx: &mut Context, shader: GLuint, count: GLsizei, path: *const *const GLchar, length: *const GLint) {
    // SAFETY: forwarded contract.
    let paths = unsafe { string_array(path, length, count) };
    let r = ctx.compile_shader_include(shader, &paths);
    ctx.record(r);
}

/// Writes a [`gl_core::Values`] result to an `i32` pointer (kept for the ARB object queries).
///
/// # Safety
/// `params` is null or points to room for the values.
pub(super) unsafe fn write_iv(ctx: &mut Context, r: Result<gl_core::Values, GlError>, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}
