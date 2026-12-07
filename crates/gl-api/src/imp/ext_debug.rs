//! KHR_debug, EXT_debug_label, EXT_debug_marker, AMD_debug_output, APPLE_object_purgeable and the graphics reset
//! status (port of `src/gl/debug/*.ts`; the state and logic are in `gl_core::debug_api`).

use std::ffi::{c_void, CStr};

use gl_core::debug_api::DebugSink;
use gl_core::enums::*;
use gl_core::types::*;
use gl_core::Context;

use super::cstr::write_cstr;
use crate::{GLDEBUGPROC, GLDEBUGPROCAMD};

/// The bytes of a message / label argument: `length` bytes at `p` (at most `cap`, the engine's limit: longer ones are
/// errors that never look at the text), or the NUL-terminated string when `length` is negative. Null: `None`.
///
/// # Safety
/// `p` is null or points to `length` readable bytes, or to a NUL-terminated string when `length` < 0.
unsafe fn text_arg<'a>(p: *const GLchar, length: GLsizei, cap: usize) -> Option<&'a [u8]> {
    if p.is_null() {
        return None;
    }
    // SAFETY: per the contract.
    unsafe {
        if length < 0 {
            Some(CStr::from_ptr(p).to_bytes())
        } else {
            Some(std::slice::from_raw_parts(p.cast::<u8>(), (length as usize).min(cap)))
        }
    }
}

/// The sink calling a desktop application's `GLDEBUGPROC` (wasm: none, the facade delivers).
#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
fn sink_of(f: unsafe extern "system" fn(GLenum, GLenum, GLuint, GLenum, GLsizei, *const GLchar, *const c_void), user: usize) -> DebugSink {
    Box::new(move |m| {
        let mut text = m.text.clone().into_bytes();
        let len = text.len() as GLsizei;
        text.push(0);
        // SAFETY: the application's callback, called with a NUL-terminated message that outlives the call.
        unsafe { f(m.source, m.ty, m.id, m.severity, len, text.as_ptr().cast::<GLchar>(), user as *const c_void) }
    })
}

/// `glDebugMessageCallback`.
///
/// # Safety
/// `callback` is null or a valid `GLDEBUGPROC` for as long as it is installed.
pub unsafe fn glDebugMessageCallback(ctx: &mut Context, callback: GLDEBUGPROC, user_param: *const c_void) {
    let raw = callback.map_or(0, |f| f as usize);
    #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
    let sink = callback.map(|f| sink_of(f, user_param as usize));
    #[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
    let sink = None;
    ctx.set_debug_callback(raw, user_param as usize, sink);
}

/// `glDebugMessageControl`.
///
/// # Safety
/// `ids` is null or points to `count` ids.
pub unsafe fn glDebugMessageControl(ctx: &mut Context, source: GLenum, type_: GLenum, severity: GLenum, count: GLsizei, ids: *const GLuint, enabled: GLboolean) {
    let list: &[GLuint] = if count > 0 && !ids.is_null() {
        // SAFETY: the caller guarantees `count` ids.
        unsafe { std::slice::from_raw_parts(ids, count as usize) }
    } else {
        &[]
    };
    let r = ctx.debug_message_control(source, type_, severity, count, list, enabled != 0);
    ctx.record(r);
}

/// `glDebugMessageInsert`.
///
/// # Safety
/// `buf` is valid as for a GL string argument of `length`.
pub unsafe fn glDebugMessageInsert(ctx: &mut Context, source: GLenum, type_: GLenum, id: GLuint, severity: GLenum, length: GLsizei, buf: *const GLchar) {
    // SAFETY: forwarded contract.
    let text = unsafe { text_arg(buf, length, 1024) }.unwrap_or(&[]);
    let r = ctx.debug_message_insert(source, type_, id, severity, length, text);
    ctx.record(r);
}

/// `glGetDebugMessageLog`.
///
/// # Safety
/// The arrays are null or hold `count` elements; `message_log` is null or holds `buf_size` bytes.
pub unsafe fn glGetDebugMessageLog(
    ctx: &mut Context,
    count: GLuint,
    buf_size: GLsizei,
    sources: *mut GLenum,
    types: *mut GLenum,
    ids: *mut GLuint,
    severities: *mut GLenum,
    lengths: *mut GLsizei,
    message_log: *mut GLchar,
) -> GLuint {
    let msgs = match ctx.get_debug_message_log(count, if message_log.is_null() { None } else { Some(buf_size) }) {
        Ok(m) => m,
        Err(e) => {
            ctx.error(e);
            return 0;
        }
    };
    let mut off = 0usize;
    for (i, m) in msgs.iter().enumerate() {
        // SAFETY: at most `count` messages came back; the caller guarantees `count` elements per array.
        unsafe {
            if !sources.is_null() {
                sources.add(i).write(m.source);
            }
            if !types.is_null() {
                types.add(i).write(m.ty);
            }
            if !ids.is_null() {
                ids.add(i).write(m.id);
            }
            if !severities.is_null() {
                severities.add(i).write(m.severity);
            }
            if !lengths.is_null() {
                lengths.add(i).write((m.text.len() + 1) as GLsizei);
            }
            if !message_log.is_null() {
                // The messages fit `buf_size` (they were chosen by it).
                std::ptr::copy_nonoverlapping(m.text.as_ptr(), message_log.cast::<u8>().add(off), m.text.len());
                message_log.cast::<u8>().add(off + m.text.len()).write(0);
            }
        }
        off += m.text.len() + 1;
    }
    msgs.len() as GLuint
}

/// `glPushDebugGroup`.
///
/// # Safety
/// `message` is valid as for a GL string argument of `length`.
pub unsafe fn glPushDebugGroup(ctx: &mut Context, source: GLenum, id: GLuint, length: GLsizei, message: *const GLchar) {
    // SAFETY: forwarded contract.
    let text = unsafe { text_arg(message, length, 1024) }.unwrap_or(&[]);
    let r = ctx.push_debug_group(source, id, length, text);
    ctx.record(r);
}

/// `glPopDebugGroup`.
pub fn glPopDebugGroup(ctx: &mut Context) {
    let r = ctx.pop_debug_group();
    ctx.record(r);
}

// -- labels

/// `glObjectLabel`.
///
/// # Safety
/// `label` is valid as for a GL string argument of `length`.
pub unsafe fn glObjectLabel(ctx: &mut Context, identifier: GLenum, name: GLuint, length: GLsizei, label: *const GLchar) {
    // SAFETY: forwarded contract.
    let l = unsafe { text_arg(label, length, 256) };
    let r = ctx.object_label(identifier, name, length, l);
    ctx.record(r);
}

/// `glGetObjectLabel`.
///
/// # Safety
/// `label` is null or holds `buf_size` bytes; `length` is null or writable.
pub unsafe fn glGetObjectLabel(ctx: &mut Context, identifier: GLenum, name: GLuint, buf_size: GLsizei, length: *mut GLsizei, label: *mut GLchar) {
    match ctx.get_object_label(identifier, name, buf_size) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_label(&s, buf_size, length, label) },
        Err(e) => ctx.error(e),
    }
}

/// `write_cstr` for object labels: with a null `label` the label length is returned (KHR_debug: `length` is the
/// length of the whole label when `label` is NULL).
///
/// # Safety
/// As `write_cstr`.
unsafe fn write_label(s: &str, buf_size: GLsizei, length: *mut GLsizei, label: *mut GLchar) {
    if label.is_null() {
        if !length.is_null() {
            // SAFETY: `length` is writable by contract.
            unsafe { length.write(s.len() as GLsizei) };
        }
        return;
    }
    // SAFETY: forwarded contract.
    unsafe { write_cstr(s, buf_size, length, label) }
}

/// The name behind the `void *` of the `*ObjectPtrLabel` commands (a sync handle).
fn sync_name(ptr: *const c_void) -> u32 {
    u32::try_from(ptr as usize).unwrap_or(u32::MAX)
}

/// `glObjectPtrLabel`.
///
/// # Safety
/// `label` is valid as for a GL string argument of `length`.
pub unsafe fn glObjectPtrLabel(ctx: &mut Context, ptr: *const c_void, length: GLsizei, label: *const GLchar) {
    // SAFETY: forwarded contract.
    let l = unsafe { text_arg(label, length, 256) };
    let r = ctx.object_ptr_label(sync_name(ptr), length, l);
    ctx.record(r);
}

/// `glGetObjectPtrLabel`.
///
/// # Safety
/// `label` is null or holds `buf_size` bytes; `length` is null or writable.
pub unsafe fn glGetObjectPtrLabel(ctx: &mut Context, ptr: *const c_void, buf_size: GLsizei, length: *mut GLsizei, label: *mut GLchar) {
    match ctx.get_object_ptr_label(sync_name(ptr), buf_size) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_label(&s, buf_size, length, label) },
        Err(e) => ctx.error(e),
    }
}

/// `glLabelObjectEXT`.
///
/// # Safety
/// `label` is valid as for a GL string argument of `length`.
pub unsafe fn glLabelObjectEXT(ctx: &mut Context, type_: GLenum, object: GLuint, length: GLsizei, label: *const GLchar) {
    // EXT_debug_label: a length of 0 means a NUL-terminated string.
    // SAFETY: forwarded contract.
    let l = unsafe { text_arg(label, if length == 0 { -1 } else { length }, 256) };
    let r = ctx.label_object_ext(type_, object, length, l);
    ctx.record(r);
}

/// `glGetObjectLabelEXT`.
///
/// # Safety
/// `label` is null or holds `buf_size` bytes; `length` is null or writable.
pub unsafe fn glGetObjectLabelEXT(ctx: &mut Context, type_: GLenum, object: GLuint, buf_size: GLsizei, length: *mut GLsizei, label: *mut GLchar) {
    match ctx.get_object_label_ext(type_, object, buf_size) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_label(&s, buf_size, length, label) },
        Err(e) => ctx.error(e),
    }
}

// -- EXT_debug_marker and GREMEDY_string_marker: annotations for tools Twilight has none to forward to

/// `glInsertEventMarkerEXT`.
///
/// # Safety
/// `marker` is not read.
pub unsafe fn glInsertEventMarkerEXT(_ctx: &mut Context, _length: GLsizei, _marker: *const GLchar) {}

/// `glPushGroupMarkerEXT`.
///
/// # Safety
/// `marker` is not read.
pub unsafe fn glPushGroupMarkerEXT(_ctx: &mut Context, _length: GLsizei, _marker: *const GLchar) {}

/// `glPopGroupMarkerEXT`.
pub fn glPopGroupMarkerEXT(_ctx: &mut Context) {}

/// `glStringMarkerGREMEDY`.
///
/// # Safety
/// `string` is not read.
pub unsafe fn glStringMarkerGREMEDY(_ctx: &mut Context, _len: GLsizei, _string: *const c_void) {}

// -- APPLE_object_purgeable, robustness

/// `glObjectPurgeableAPPLE`.
pub fn glObjectPurgeableAPPLE(ctx: &mut Context, object_type: GLenum, name: GLuint, option: GLenum) -> GLenum {
    match ctx.object_purgeable_apple(object_type, name, option) {
        Ok(v) => v,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glObjectUnpurgeableAPPLE`.
pub fn glObjectUnpurgeableAPPLE(ctx: &mut Context, object_type: GLenum, name: GLuint, option: GLenum) -> GLenum {
    match ctx.object_unpurgeable_apple(object_type, name, option) {
        Ok(v) => v,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glGetObjectParameterivAPPLE`.
///
/// # Safety
/// `params` is null or points to one `GLint`.
pub unsafe fn glGetObjectParameterivAPPLE(ctx: &mut Context, object_type: GLenum, name: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.get_object_parameter_apple(object_type, name, pname) {
        Ok(v) => {
            if !params.is_null() {
                // SAFETY: the caller guarantees one writable value.
                unsafe { params.write(v) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetGraphicsResetStatus`.
pub fn glGetGraphicsResetStatus(ctx: &mut Context) -> GLenum {
    ctx.graphics_reset_status()
}

// -- AMD_debug_output (categories map to a source and type as Mesa does)

/// The (source, type) of an AMD category (`None`: not a category; category 0 is "all": both `GL_DONT_CARE`).
fn amd_category(category: GLenum) -> Option<(GLenum, GLenum)> {
    Some(match category {
        0 => (GL_DONT_CARE, GL_DONT_CARE),
        0x9149 => (GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_ERROR),
        0x914a => (GL_DEBUG_SOURCE_WINDOW_SYSTEM, GL_DEBUG_TYPE_ERROR),
        0x914b => (GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_DEPRECATED_BEHAVIOR),
        0x914c => (GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR),
        0x914d => (GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_PERFORMANCE),
        0x914e => (GL_DEBUG_SOURCE_SHADER_COMPILER, GL_DEBUG_TYPE_ERROR),
        0x914f => (GL_DEBUG_SOURCE_APPLICATION, GL_DEBUG_TYPE_OTHER),
        0x9150 => (GL_DEBUG_SOURCE_OTHER, GL_DEBUG_TYPE_OTHER),
        _ => return None,
    })
}

/// The AMD category of a (source, type).
fn amd_of(source: GLenum, ty: GLenum) -> GLenum {
    match (source, ty) {
        (GL_DEBUG_SOURCE_WINDOW_SYSTEM, _) => 0x914a,
        (GL_DEBUG_SOURCE_SHADER_COMPILER, _) => 0x914e,
        (GL_DEBUG_SOURCE_APPLICATION | GL_DEBUG_SOURCE_THIRD_PARTY, _) => 0x914f,
        (GL_DEBUG_SOURCE_OTHER, _) => 0x9150,
        (_, GL_DEBUG_TYPE_ERROR) => 0x9149,
        (_, GL_DEBUG_TYPE_DEPRECATED_BEHAVIOR) => 0x914b,
        (_, GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR) => 0x914c,
        (_, GL_DEBUG_TYPE_PERFORMANCE) => 0x914d,
        _ => 0x9150,
    }
}

/// `glDebugMessageEnableAMD`.
///
/// # Safety
/// `ids` is null or points to `count` ids.
pub unsafe fn glDebugMessageEnableAMD(ctx: &mut Context, category: GLenum, severity: GLenum, count: GLsizei, ids: *const GLuint, enabled: GLboolean) {
    let Some((source, ty)) = amd_category(category) else {
        ctx.error(gl_core::GlError::invalid_enum("glDebugMessageEnableAMD: invalid category"));
        return;
    };
    // SAFETY: forwarded contract.
    unsafe { glDebugMessageControl(ctx, source, ty, severity, count, ids, enabled) }
}

/// `glDebugMessageInsertAMD`.
///
/// # Safety
/// `buf` is valid as for a GL string argument of `length`.
pub unsafe fn glDebugMessageInsertAMD(ctx: &mut Context, category: GLenum, severity: GLenum, id: GLuint, length: GLsizei, buf: *const GLchar) {
    let Some((source, ty)) = amd_category(category).filter(|c| c.0 != GL_DONT_CARE) else {
        ctx.error(gl_core::GlError::invalid_enum("glDebugMessageInsertAMD: invalid category"));
        return;
    };
    // The application categories insert as application messages; the others as the matching source.
    let source = if source == GL_DEBUG_SOURCE_APPLICATION { source } else { GL_DEBUG_SOURCE_APPLICATION };
    // SAFETY: forwarded contract.
    unsafe { glDebugMessageInsert(ctx, source, ty, id, severity, length, buf) }
}

/// `glDebugMessageCallbackAMD`.
///
/// # Safety
/// `callback` is null or a valid `GLDEBUGPROCAMD` for as long as it is installed.
pub unsafe fn glDebugMessageCallbackAMD(ctx: &mut Context, callback: GLDEBUGPROCAMD, user_param: *mut c_void) {
    let raw = callback.map_or(0, |f| f as usize);
    #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
    let sink: Option<DebugSink> = callback.map(|f| {
        let user = user_param as usize;
        Box::new(move |m: &gl_core::DebugMessage| {
            let mut text = m.text.clone().into_bytes();
            let len = text.len() as GLsizei;
            text.push(0);
            // SAFETY: the application's callback, called with a NUL-terminated message that outlives the call.
            unsafe { f(m.id, amd_of(m.source, m.ty), m.severity, len, text.as_ptr().cast::<GLchar>(), user as *mut c_void) }
        }) as DebugSink
    });
    #[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
    let sink: Option<DebugSink> = None;
    ctx.set_debug_callback(raw, user_param as usize, sink);
}

/// `glGetDebugMessageLogAMD`.
///
/// # Safety
/// The arrays are null or hold `count` elements; `message` is null or holds `buf_size` bytes.
pub unsafe fn glGetDebugMessageLogAMD(
    ctx: &mut Context,
    count: GLuint,
    buf_size: GLsizei,
    categories: *mut GLenum,
    severities: *mut GLenum,
    ids: *mut GLuint,
    lengths: *mut GLsizei,
    message: *mut GLchar,
) -> GLuint {
    let n = count as usize;
    let mut sources = vec![0; n.min(1024)];
    let mut types = vec![0; n.min(1024)];
    let take = count.min(1024);
    // SAFETY: the temporary arrays hold `take` elements; the others are the caller's.
    let got = unsafe { glGetDebugMessageLog(ctx, take, buf_size, sources.as_mut_ptr(), types.as_mut_ptr(), ids, severities, lengths, message) };
    if !categories.is_null() {
        for i in 0..got as usize {
            // SAFETY: the caller guarantees `count` elements.
            unsafe { categories.add(i).write(amd_of(sources[i], types[i])) };
        }
    }
    got
}
