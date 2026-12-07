//! Framebuffer objects, draw / read buffers, clears, pixel readback, blits and copies into textures.
//!
//! Client pointers become slices here with sizes computed from the arguments; with a `GL_PIXEL_PACK_BUFFER`
//! bound the `pixels` pointer of a read is a byte offset into it.

use std::ffi::c_void;
use std::slice;

use gl_core::framebuffers::TexAttach;
use gl_core::textures::PixelDst;
use gl_core::types::*;
use gl_core::{Context, GlError, GlResult};

/// `n` values at `p` as a slice (`None`: null pointer or invalid `n`, with the error recorded for the latter).
///
/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn values<'a, T>(ctx: &mut Context, p: *const T, n: GLsizei, cmd: &str) -> Option<&'a [T]> {
    if !(0..=1 << 20).contains(&n) {
        ctx.error(GlError::invalid_value(format!("{cmd}: invalid count")));
        return None;
    }
    if n == 0 {
        // Zero values: a null pointer is as good as any other (`glDrawBuffers(0, NULL)` disables every buffer).
        return Some(&[]);
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    (!p.is_null()).then(|| unsafe { slice::from_raw_parts(p, n as usize) })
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

fn done(ctx: &mut Context, r: GlResult<()>) {
    ctx.record(r);
}

/// Writes the one value of a parameter query.
///
/// # Safety
/// `out` is null or points to a `GLint`.
unsafe fn write_param(ctx: &mut Context, r: GlResult<i32>, out: *mut GLint) {
    match r {
        // SAFETY: the caller guarantees room for one value.
        Ok(v) if !out.is_null() => unsafe { *out = v },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

// -- framebuffer objects

/// `glGenFramebuffers`.
///
/// # Safety
/// `framebuffers` is null or points to room for `n` names.
pub unsafe fn glGenFramebuffers(ctx: &mut Context, n: GLsizei, framebuffers: *mut GLuint) {
    match ctx.gen_framebuffers(n) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_names(framebuffers, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateFramebuffers`.
///
/// # Safety
/// `framebuffers` is null or points to room for `n` names.
pub unsafe fn glCreateFramebuffers(ctx: &mut Context, n: GLsizei, framebuffers: *mut GLuint) {
    match ctx.create_framebuffers(n) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_names(framebuffers, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteFramebuffers`.
///
/// # Safety
/// `framebuffers` is null or points to `n` names.
pub unsafe fn glDeleteFramebuffers(ctx: &mut Context, n: GLsizei, framebuffers: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(v) = unsafe { values(ctx, framebuffers, n, "glDeleteFramebuffers") } {
        ctx.delete_framebuffers(v);
    }
}

/// `glIsFramebuffer`.
pub fn glIsFramebuffer(ctx: &mut Context, framebuffer: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_framebuffer(framebuffer))
}

/// `glBindFramebuffer`.
pub fn glBindFramebuffer(ctx: &mut Context, target: GLenum, framebuffer: GLuint) {
    let r = ctx.bind_framebuffer(target, framebuffer);
    done(ctx, r);
}

/// `glBindFramebufferEXT` (EXT_framebuffer_object): the ARB command's semantics.
pub fn glBindFramebufferEXT(ctx: &mut Context, target: GLenum, framebuffer: GLuint) {
    glBindFramebuffer(ctx, target, framebuffer);
}

/// `glFramebufferTextureFaceARB` (ARB_geometry_shader4).
pub fn glFramebufferTextureFaceARB(ctx: &mut Context, target: GLenum, attachment: GLenum, texture: GLuint, level: GLint, face: GLenum) {
    let r = ctx.framebuffer_texture_face(target, attachment, texture, level, face);
    done(ctx, r);
}

/// `glFramebufferTexture`.
pub fn glFramebufferTexture(ctx: &mut Context, target: GLenum, attachment: GLenum, texture: GLuint, level: GLint) {
    let r = ctx.framebuffer_texture_target(target, attachment, 0, texture, level, None, TexAttach::Texture, "glFramebufferTexture");
    done(ctx, r);
}

/// `glFramebufferTexture1D`.
pub fn glFramebufferTexture1D(ctx: &mut Context, target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint) {
    let r = ctx.framebuffer_texture_target(target, attachment, textarget, texture, level, Some(0), TexAttach::Tex1D, "glFramebufferTexture1D");
    done(ctx, r);
}

/// `glFramebufferTexture2D`.
pub fn glFramebufferTexture2D(ctx: &mut Context, target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint) {
    let r = ctx.framebuffer_texture_target(target, attachment, textarget, texture, level, Some(0), TexAttach::Tex2D, "glFramebufferTexture2D");
    done(ctx, r);
}

/// `glFramebufferTexture2DMultisampleEXT` (EXT_multisampled_render_to_texture; `...IMG` is linked to it).
pub fn glFramebufferTexture2DMultisampleEXT(ctx: &mut Context, target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint, samples: GLsizei) {
    let r = ctx.framebuffer_texture_2d_multisample(target, attachment, textarget, texture, level, samples);
    done(ctx, r);
}

/// `glFramebufferTexture3D`.
pub fn glFramebufferTexture3D(ctx: &mut Context, target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint, zoffset: GLint) {
    let r = ctx.framebuffer_texture_target(target, attachment, textarget, texture, level, Some(zoffset), TexAttach::Tex3D, "glFramebufferTexture3D");
    done(ctx, r);
}

/// `glFramebufferTextureLayer`.
pub fn glFramebufferTextureLayer(ctx: &mut Context, target: GLenum, attachment: GLenum, texture: GLuint, level: GLint, layer: GLint) {
    let r = ctx.framebuffer_texture_target(target, attachment, 0, texture, level, Some(layer), TexAttach::Layer, "glFramebufferTextureLayer");
    done(ctx, r);
}

/// `glNamedFramebufferTexture`.
pub fn glNamedFramebufferTexture(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, texture: GLuint, level: GLint) {
    let r = ctx.named_framebuffer_texture(framebuffer, attachment, texture, level, None, TexAttach::Texture, "glNamedFramebufferTexture");
    done(ctx, r);
}

/// `glNamedFramebufferTextureLayer`.
pub fn glNamedFramebufferTextureLayer(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, texture: GLuint, level: GLint, layer: GLint) {
    let r = ctx.named_framebuffer_texture(framebuffer, attachment, texture, level, Some(layer), TexAttach::Layer, "glNamedFramebufferTextureLayer");
    done(ctx, r);
}

/// `glFramebufferRenderbuffer`.
pub fn glFramebufferRenderbuffer(ctx: &mut Context, target: GLenum, attachment: GLenum, renderbuffertarget: GLenum, renderbuffer: GLuint) {
    let r = ctx.framebuffer_renderbuffer_target(target, attachment, renderbuffertarget, renderbuffer);
    done(ctx, r);
}

/// `glNamedFramebufferRenderbuffer`.
pub fn glNamedFramebufferRenderbuffer(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, renderbuffertarget: GLenum, renderbuffer: GLuint) {
    let r = ctx.named_framebuffer_renderbuffer(framebuffer, attachment, renderbuffertarget, renderbuffer);
    done(ctx, r);
}

/// `glCheckFramebufferStatus`.
pub fn glCheckFramebufferStatus(ctx: &mut Context, target: GLenum) -> GLenum {
    match ctx.check_framebuffer_status(target) {
        Ok(s) => s,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glCheckNamedFramebufferStatus`.
pub fn glCheckNamedFramebufferStatus(ctx: &mut Context, framebuffer: GLuint, target: GLenum) -> GLenum {
    match ctx.check_named_framebuffer_status(framebuffer, target) {
        Ok(s) => s,
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glGetFramebufferAttachmentParameteriv`.
///
/// # Safety
/// `params` is null or points to a `GLint`.
pub unsafe fn glGetFramebufferAttachmentParameteriv(ctx: &mut Context, target: GLenum, attachment: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_framebuffer_attachment_parameter(target, attachment, pname);
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, r, params) }
}

/// `glGetNamedFramebufferAttachmentParameteriv`.
///
/// # Safety
/// `params` is null or points to a `GLint`.
pub unsafe fn glGetNamedFramebufferAttachmentParameteriv(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_named_framebuffer_attachment_parameter(framebuffer, attachment, pname);
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, r, params) }
}

/// `glFramebufferParameteri`.
pub fn glFramebufferParameteri(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLint) {
    let r = ctx.framebuffer_parameteri(target, pname, param);
    done(ctx, r);
}

/// `glNamedFramebufferParameteri`.
pub fn glNamedFramebufferParameteri(ctx: &mut Context, framebuffer: GLuint, pname: GLenum, param: GLint) {
    let r = ctx.named_framebuffer_parameteri(framebuffer, pname, param);
    done(ctx, r);
}

/// `glGetFramebufferParameteriv`.
///
/// # Safety
/// `params` is null or points to a `GLint`.
pub unsafe fn glGetFramebufferParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_framebuffer_parameter(target, pname);
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, r, params) }
}

/// `glGetNamedFramebufferParameteriv`.
///
/// # Safety
/// `param` is null or points to a `GLint`.
pub unsafe fn glGetNamedFramebufferParameteriv(ctx: &mut Context, framebuffer: GLuint, pname: GLenum, param: *mut GLint) {
    let r = ctx.get_named_framebuffer_parameter(framebuffer, pname);
    // SAFETY: forwarded contract.
    unsafe { write_param(ctx, r, param) }
}

// -- draw and read buffers

/// `glDrawBuffer`.
pub fn glDrawBuffer(ctx: &mut Context, buf: GLenum) {
    let r = ctx.draw_buffer(buf);
    done(ctx, r);
}

/// `glDrawBuffers`.
///
/// # Safety
/// `bufs` is null or points to `n` values.
pub unsafe fn glDrawBuffers(ctx: &mut Context, n: GLsizei, bufs: *const GLenum) {
    // SAFETY: forwarded contract.
    if let Some(b) = unsafe { values(ctx, bufs, n, "glDrawBuffers") } {
        let r = ctx.draw_buffers(b);
        done(ctx, r);
    }
}

/// `glNamedFramebufferDrawBuffer`.
pub fn glNamedFramebufferDrawBuffer(ctx: &mut Context, framebuffer: GLuint, buf: GLenum) {
    let r = ctx.named_framebuffer_draw_buffer(framebuffer, buf);
    done(ctx, r);
}

/// `glNamedFramebufferDrawBuffers`.
///
/// # Safety
/// `bufs` is null or points to `n` values.
pub unsafe fn glNamedFramebufferDrawBuffers(ctx: &mut Context, framebuffer: GLuint, n: GLsizei, bufs: *const GLenum) {
    // SAFETY: forwarded contract.
    if let Some(b) = unsafe { values(ctx, bufs, n, "glNamedFramebufferDrawBuffers") } {
        let r = ctx.named_framebuffer_draw_buffers(framebuffer, b);
        done(ctx, r);
    }
}

/// `glFramebufferDrawBufferEXT` (EXT_direct_state_access).
pub fn glFramebufferDrawBufferEXT(ctx: &mut Context, framebuffer: GLuint, mode: GLenum) {
    glNamedFramebufferDrawBuffer(ctx, framebuffer, mode);
}

/// `glFramebufferDrawBuffersEXT` (EXT_direct_state_access).
///
/// # Safety
/// `bufs` is null or points to `n` values.
pub unsafe fn glFramebufferDrawBuffersEXT(ctx: &mut Context, framebuffer: GLuint, n: GLsizei, bufs: *const GLenum) {
    // SAFETY: forwarded contract.
    unsafe { glNamedFramebufferDrawBuffers(ctx, framebuffer, n, bufs) }
}

/// `glFramebufferReadBufferEXT` (EXT_direct_state_access).
pub fn glFramebufferReadBufferEXT(ctx: &mut Context, framebuffer: GLuint, mode: GLenum) {
    glNamedFramebufferReadBuffer(ctx, framebuffer, mode);
}

/// `glReadBuffer`.
pub fn glReadBuffer(ctx: &mut Context, src: GLenum) {
    let r = ctx.read_buffer(src);
    done(ctx, r);
}

/// `glNamedFramebufferReadBuffer`.
pub fn glNamedFramebufferReadBuffer(ctx: &mut Context, framebuffer: GLuint, src: GLenum) {
    let r = ctx.named_framebuffer_read_buffer(framebuffer, src);
    done(ctx, r);
}

// -- clears

/// `glClear`.
pub fn glClear(ctx: &mut Context, mask: GLbitfield) {
    let r = ctx.clear(mask);
    ctx.record(r);
}

/// The number of values `glClearBuffer*v` reads for `buffer`.
fn clear_len(buffer: GLenum) -> usize {
    match buffer {
        gl_core::enums::GL_COLOR => 4,
        gl_core::enums::GL_DEPTH | gl_core::enums::GL_STENCIL => 1,
        _ => 0,
    }
}

/// `glClearBufferfv`.
///
/// # Safety
/// `value` is null or points to 4 values for `GL_COLOR`, else 1.
pub unsafe fn glClearBufferfv(ctx: &mut Context, buffer: GLenum, drawbuffer: GLint, value: *const GLfloat) {
    // SAFETY: the caller guarantees the values GL reads for `buffer`.
    let v = if value.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(value, clear_len(buffer)) } };
    let r = ctx.clear_bufferfv(buffer, drawbuffer, v);
    done(ctx, r);
}

/// `glClearBufferiv`.
///
/// # Safety
/// `value` is null or points to 4 values for `GL_COLOR`, else 1.
pub unsafe fn glClearBufferiv(ctx: &mut Context, buffer: GLenum, drawbuffer: GLint, value: *const GLint) {
    // SAFETY: the caller guarantees the values GL reads for `buffer`.
    let v = if value.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(value, clear_len(buffer)) } };
    let r = ctx.clear_bufferiv(buffer, drawbuffer, v);
    done(ctx, r);
}

/// `glClearBufferuiv`.
///
/// # Safety
/// `value` is null or points to 4 values for `GL_COLOR`, else 1.
pub unsafe fn glClearBufferuiv(ctx: &mut Context, buffer: GLenum, drawbuffer: GLint, value: *const GLuint) {
    // SAFETY: the caller guarantees the values GL reads for `buffer`.
    let v = if value.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(value, clear_len(buffer)) } };
    let r = ctx.clear_bufferuiv(buffer, drawbuffer, v);
    done(ctx, r);
}

/// `glClearBufferfi`.
pub fn glClearBufferfi(ctx: &mut Context, buffer: GLenum, drawbuffer: GLint, depth: GLfloat, stencil: GLint) {
    let r = ctx.clear_bufferfi(buffer, drawbuffer, depth, stencil);
    done(ctx, r);
}

/// `glClearNamedFramebufferfv`.
///
/// # Safety
/// `value` is null or points to 4 values for `GL_COLOR`, else 1.
pub unsafe fn glClearNamedFramebufferfv(ctx: &mut Context, framebuffer: GLuint, buffer: GLenum, drawbuffer: GLint, value: *const GLfloat) {
    // SAFETY: the caller guarantees the values GL reads for `buffer`.
    let v = if value.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(value, clear_len(buffer)) } };
    let r = ctx.clear_named_framebufferfv(framebuffer, buffer, drawbuffer, v);
    done(ctx, r);
}

/// `glClearNamedFramebufferiv`.
///
/// # Safety
/// `value` is null or points to 4 values for `GL_COLOR`, else 1.
pub unsafe fn glClearNamedFramebufferiv(ctx: &mut Context, framebuffer: GLuint, buffer: GLenum, drawbuffer: GLint, value: *const GLint) {
    // SAFETY: the caller guarantees the values GL reads for `buffer`.
    let v = if value.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(value, clear_len(buffer)) } };
    let r = ctx.clear_named_framebufferiv(framebuffer, buffer, drawbuffer, v);
    done(ctx, r);
}

/// `glClearNamedFramebufferuiv`.
///
/// # Safety
/// `value` is null or points to 4 values for `GL_COLOR`, else 1.
pub unsafe fn glClearNamedFramebufferuiv(ctx: &mut Context, framebuffer: GLuint, buffer: GLenum, drawbuffer: GLint, value: *const GLuint) {
    // SAFETY: the caller guarantees the values GL reads for `buffer`.
    let v = if value.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(value, clear_len(buffer)) } };
    let r = ctx.clear_named_framebufferuiv(framebuffer, buffer, drawbuffer, v);
    done(ctx, r);
}

/// `glClearNamedFramebufferfi`.
pub fn glClearNamedFramebufferfi(ctx: &mut Context, framebuffer: GLuint, buffer: GLenum, drawbuffer: GLint, depth: GLfloat, stencil: GLint) {
    let r = ctx.clear_named_framebufferfi(framebuffer, buffer, drawbuffer, depth, stencil);
    done(ctx, r);
}

// -- reads

/// Reads pixels into `data`: an offset into the pack buffer when one is bound, else client memory of
/// `read_pixels_size` bytes (a null pointer reads nothing).
///
/// # Safety
/// `data` is null or (without a bound pack buffer) points to writable memory for `size` bytes, `size` being what
/// `read_pixels_size` returns.
unsafe fn read_into(
    ctx: &mut Context,
    (x, y, width, height): (GLint, GLint, GLsizei, GLsizei),
    format: GLenum,
    ty: GLenum,
    buf_size: Option<GLsizei>,
    data: *mut c_void,
) {
    let size = match ctx.read_pixels_size(width, height, format, ty) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // GL 4.6 section 18.2.6: bufSize bounds client memory only (not a pack buffer), and only when something is read.
    if buf_size.is_some_and(|b| !ctx.has_pack_buffer() && width > 0 && height > 0 && usize::try_from(b).map_or(true, |b| b < size)) {
        return ctx.error(GlError::invalid_operation("the bufSize of glReadnPixels is too small for the pixels"));
    }
    let dst = if ctx.has_pack_buffer() {
        PixelDst::Offset(data as usize as u64)
    } else if data.is_null() {
        PixelDst::None
    } else {
        // SAFETY: `data` is non-null and the caller guarantees `size` writable bytes (GL contract of
        // glReadPixels, or bufSize >= size for glReadnPixels, checked above) that stay valid until the command
        // completes (the facade keeps its scratch block alive while a read is deferred).
        PixelDst::Deferred(unsafe { gl_core::ClientMem::from_raw(data.cast::<u8>(), size) })
    };
    let r = ctx.read_pixels(x, y, width, height, format, ty, dst);
    ctx.record(r);
}

/// `glReadPixels`.
///
/// # Safety
/// `pixels` is null, an offset into the bound pack buffer, or points to room for the pixels (GL 4.6 section
/// 18.2).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glReadPixels(
    ctx: &mut Context,
    x: GLint,
    y: GLint,
    width: GLsizei,
    height: GLsizei,
    format: GLenum,
    type_: GLenum,
    pixels: *mut c_void,
) {
    // SAFETY: forwarded contract.
    unsafe { read_into(ctx, (x, y, width, height), format, type_, None, pixels) }
}

/// `glReadnPixels`: `glReadPixels` that fails with `GL_INVALID_OPERATION` when `bufSize` is too small.
///
/// # Safety
/// `data` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glReadnPixels(
    ctx: &mut Context,
    x: GLint,
    y: GLint,
    width: GLsizei,
    height: GLsizei,
    format: GLenum,
    type_: GLenum,
    buf_size: GLsizei,
    data: *mut c_void,
) {
    // SAFETY: forwarded contract.
    unsafe { read_into(ctx, (x, y, width, height), format, type_, Some(buf_size), data) }
}

/// `glClampColor`.
pub fn glClampColor(ctx: &mut Context, target: GLenum, clamp: GLenum) {
    let r = ctx.clamp_color(target, clamp);
    done(ctx, r);
}

// -- blits

/// `glBlitFramebuffer`.
#[allow(clippy::too_many_arguments)]
pub fn glBlitFramebuffer(
    ctx: &mut Context,
    src_x0: GLint,
    src_y0: GLint,
    src_x1: GLint,
    src_y1: GLint,
    dst_x0: GLint,
    dst_y0: GLint,
    dst_x1: GLint,
    dst_y1: GLint,
    mask: GLbitfield,
    filter: GLenum,
) {
    let r = ctx.blit_framebuffer([src_x0, src_y0, src_x1, src_y1], [dst_x0, dst_y0, dst_x1, dst_y1], mask, filter);
    done(ctx, r);
}

/// `glBlitNamedFramebuffer`.
#[allow(clippy::too_many_arguments)]
pub fn glBlitNamedFramebuffer(
    ctx: &mut Context,
    read_framebuffer: GLuint,
    draw_framebuffer: GLuint,
    src_x0: GLint,
    src_y0: GLint,
    src_x1: GLint,
    src_y1: GLint,
    dst_x0: GLint,
    dst_y0: GLint,
    dst_x1: GLint,
    dst_y1: GLint,
    mask: GLbitfield,
    filter: GLenum,
) {
    let r = ctx.blit_named_framebuffer(read_framebuffer, draw_framebuffer, [src_x0, src_y0, src_x1, src_y1], [dst_x0, dst_y0, dst_x1, dst_y1], mask, filter);
    done(ctx, r);
}

// -- copies into textures

/// `glCopyTexImage1D`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTexImage1D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, border: GLint) {
    let r = ctx.copy_tex_image(1, target, level, internalformat, x, y, width, 1, border);
    done(ctx, r);
}

/// `glCopyTexImage2D`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTexImage2D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, height: GLsizei, border: GLint) {
    let r = ctx.copy_tex_image(2, target, level, internalformat, x, y, width, height, border);
    done(ctx, r);
}

/// `glCopyTexSubImage1D`.
pub fn glCopyTexSubImage1D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, x: GLint, y: GLint, width: GLsizei) {
    let r = ctx.copy_tex_sub_image(1, target, level, xoffset, 0, 0, x, y, width, 1);
    done(ctx, r);
}

/// `glCopyTexSubImage2D`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTexSubImage2D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.copy_tex_sub_image(2, target, level, xoffset, yoffset, 0, x, y, width, height);
    done(ctx, r);
}

/// `glCopyTexSubImage3D`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTexSubImage3D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.copy_tex_sub_image(3, target, level, xoffset, yoffset, zoffset, x, y, width, height);
    done(ctx, r);
}

/// `glCopyTextureSubImage1D`.
pub fn glCopyTextureSubImage1D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, x: GLint, y: GLint, width: GLsizei) {
    let r = ctx.copy_texture_sub_image(1, texture, level, xoffset, 0, 0, x, y, width, 1);
    done(ctx, r);
}

/// `glCopyTextureSubImage2D`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureSubImage2D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.copy_texture_sub_image(2, texture, level, xoffset, yoffset, 0, x, y, width, height);
    done(ctx, r);
}

/// `glCopyTextureSubImage3D`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureSubImage3D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.copy_texture_sub_image(3, texture, level, xoffset, yoffset, zoffset, x, y, width, height);
    done(ctx, r);
}

// -- invalidation

/// `glInvalidateFramebuffer`.
///
/// # Safety
/// `attachments` is null or points to `num_attachments` values.
pub unsafe fn glInvalidateFramebuffer(ctx: &mut Context, target: GLenum, num_attachments: GLsizei, attachments: *const GLenum) {
    // SAFETY: forwarded contract.
    let a = unsafe { values(ctx, attachments, num_attachments, "glInvalidateFramebuffer") };
    if num_attachments >= 0 {
        let r = ctx.invalidate_framebuffer_target(target, a.unwrap_or(&[]), (0, 0), "glInvalidateFramebuffer");
        done(ctx, r);
    }
}

/// `glInvalidateSubFramebuffer`.
///
/// # Safety
/// `attachments` is null or points to `num_attachments` values.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glInvalidateSubFramebuffer(ctx: &mut Context, target: GLenum, num_attachments: GLsizei, attachments: *const GLenum, _x: GLint, _y: GLint, width: GLsizei, height: GLsizei) {
    // SAFETY: forwarded contract.
    let a = unsafe { values(ctx, attachments, num_attachments, "glInvalidateSubFramebuffer") };
    if num_attachments >= 0 {
        let r = ctx.invalidate_framebuffer_target(target, a.unwrap_or(&[]), (width, height), "glInvalidateSubFramebuffer");
        done(ctx, r);
    }
}

/// `glInvalidateNamedFramebufferData`.
///
/// # Safety
/// `attachments` is null or points to `num_attachments` values.
pub unsafe fn glInvalidateNamedFramebufferData(ctx: &mut Context, framebuffer: GLuint, num_attachments: GLsizei, attachments: *const GLenum) {
    // SAFETY: forwarded contract.
    let a = unsafe { values(ctx, attachments, num_attachments, "glInvalidateNamedFramebufferData") };
    if num_attachments >= 0 {
        let r = ctx.invalidate_named_framebuffer(framebuffer, a.unwrap_or(&[]), (0, 0), "glInvalidateNamedFramebufferData");
        done(ctx, r);
    }
}

/// `glInvalidateNamedFramebufferSubData`.
///
/// # Safety
/// `attachments` is null or points to `num_attachments` values.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glInvalidateNamedFramebufferSubData(ctx: &mut Context, framebuffer: GLuint, num_attachments: GLsizei, attachments: *const GLenum, _x: GLint, _y: GLint, width: GLsizei, height: GLsizei) {
    // SAFETY: forwarded contract.
    let a = unsafe { values(ctx, attachments, num_attachments, "glInvalidateNamedFramebufferSubData") };
    if num_attachments >= 0 {
        let r = ctx.invalidate_named_framebuffer(framebuffer, a.unwrap_or(&[]), (width, height), "glInvalidateNamedFramebufferSubData");
        done(ctx, r);
    }
}

#[cfg(test)]
#[path = "framebuffer_tests.rs"]
mod tests;

/// `glFramebufferTextureMultiviewOVR` (OVR_multiview).
pub fn glFramebufferTextureMultiviewOVR(ctx: &mut Context, target: GLenum, attachment: GLenum, texture: GLuint, level: GLint, base_view_index: GLint, num_views: GLsizei) {
    let r = ctx.framebuffer_texture_multiview(target, attachment, texture, level, base_view_index, num_views);
    done(ctx, r);
}

/// `glNamedFramebufferTextureMultiviewOVR`.
pub fn glNamedFramebufferTextureMultiviewOVR(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, texture: GLuint, level: GLint, base_view_index: GLint, num_views: GLsizei) {
    let r = ctx.named_framebuffer_texture_multiview(framebuffer, attachment, texture, level, base_view_index, num_views);
    done(ctx, r);
}

/// `glFramebufferShadingRateEXT` (EXT_fragment_shading_rate_attachment).
pub fn glFramebufferShadingRateEXT(ctx: &mut Context, target: GLenum, attachment: GLenum, texture: GLuint, base_layer: GLint, num_layers: GLsizei, texel_width: GLsizei, texel_height: GLsizei) {
    let r = ctx.framebuffer_shading_rate(target, attachment, texture, base_layer, num_layers, texel_width, texel_height);
    done(ctx, r);
}
