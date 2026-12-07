//! Texture objects: names, units, storage, uploads, downloads, parameters, clears and views (GL 4.6 chapter 8).
//!
//! Client pointers become slices here, with sizes computed from the GL state (the pixel store and the arguments);
//! when a buffer is bound to `GL_PIXEL_UNPACK_BUFFER` / `GL_PIXEL_PACK_BUFFER` the pointer is a byte offset into
//! it. The `EXT` direct state access variants whose signature differs from the core command are in `ext_dsa.rs`.

use std::ffi::c_void;
use std::slice;

use gl_core::formats::client_pixel_size;
use gl_core::samplers::texture_param_len;
use gl_core::textures::{ParamVariant, PixelDst, PixelSrc, TexRef};
use gl_core::types::*;
use gl_core::{Context, GlError, Values};

/// `n` names at `p` as a slice (`None`: null pointer).
///
/// # Safety
/// `p` is null or points to `n` readable names.
unsafe fn names<'a>(p: *const GLuint, n: usize) -> Option<&'a [GLuint]> {
    // SAFETY: non-null, and the caller guarantees `n` names.
    (!p.is_null()).then(|| unsafe { slice::from_raw_parts(p, n) })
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

/// The source of pixel data: an offset into the unpack buffer when one is bound, else client memory of `size` bytes.
///
/// # Safety
/// `p` is null or (without a bound unpack buffer) points to `size` readable bytes that stay valid for `'a`.
unsafe fn pixel_src<'a>(ctx: &Context, p: *const c_void, size: usize) -> PixelSrc<'a> {
    if ctx.has_unpack_buffer() {
        PixelSrc::Offset(p as usize as u64)
    } else if p.is_null() {
        PixelSrc::None
    } else {
        // SAFETY: non-null, and the caller guarantees `size` readable bytes.
        PixelSrc::Client(unsafe { slice::from_raw_parts(p.cast::<u8>(), size) })
    }
}

/// The destination of a readback: an offset into the pack buffer when one is bound, else client memory of `size`
/// bytes.
///
/// # Safety
/// `p` is null or (without a bound pack buffer) points to `size` writable bytes that stay valid for `'a`.
unsafe fn pixel_dst<'a>(ctx: &Context, p: *mut c_void, size: usize) -> PixelDst<'a> {
    if ctx.has_pack_buffer() {
        PixelDst::Offset(p as usize as u64)
    } else if p.is_null() {
        PixelDst::None
    } else {
        // SAFETY: non-null, and the caller guarantees `size` writable bytes that stay valid until the command
        // completes (the facade keeps its scratch block alive while a read is deferred).
        PixelDst::Deferred(unsafe { gl_core::ClientMem::from_raw(p.cast::<u8>(), size) })
    }
}

fn done(ctx: &mut Context, r: Result<(), GlError>) {
    ctx.record(r);
}

// -- names, units, bindings

/// `glActiveTexture`.
pub fn glActiveTexture(ctx: &mut Context, texture: GLenum) {
    let r = ctx.active_texture(texture);
    done(ctx, r);
}

/// `glGenTextures`.
///
/// # Safety
/// `textures` is null or points to room for `n` names.
pub unsafe fn glGenTextures(ctx: &mut Context, n: GLsizei, textures: *mut GLuint) {
    match ctx.gen_textures(n) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_names(textures, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glCreateTextures`.
///
/// # Safety
/// `textures` is null or points to room for `n` names.
pub unsafe fn glCreateTextures(ctx: &mut Context, target: GLenum, n: GLsizei, textures: *mut GLuint) {
    match ctx.create_textures(target, n) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_names(textures, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteTextures`.
///
/// # Safety
/// `textures` is null or points to `n` names.
pub unsafe fn glDeleteTextures(ctx: &mut Context, n: GLsizei, textures: *const GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeleteTextures: n < 0"));
    }
    // SAFETY: forwarded contract.
    if let Some(v) = unsafe { names(textures, n as usize) } {
        ctx.delete_textures(v);
    }
}

/// `glIsTexture`.
pub fn glIsTexture(ctx: &mut Context, texture: GLuint) -> GLboolean {
    GLboolean::from(ctx.is_texture(texture))
}

/// `glBindTexture`.
pub fn glBindTexture(ctx: &mut Context, target: GLenum, texture: GLuint) {
    let r = ctx.bind_texture(target, texture);
    done(ctx, r);
}

/// `glBindTextureUnit`.
pub fn glBindTextureUnit(ctx: &mut Context, unit: GLuint, texture: GLuint) {
    let r = ctx.bind_texture_unit(unit, texture);
    done(ctx, r);
}

/// `glBindTextures`.
///
/// # Safety
/// `textures` is null or points to `count` names.
pub unsafe fn glBindTextures(ctx: &mut Context, first: GLuint, count: GLsizei, textures: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { names(textures, count.max(0) as usize) };
    let r = ctx.bind_textures(first, count, v);
    done(ctx, r);
}

/// `glBindImageTexture`.
#[allow(clippy::too_many_arguments)]
pub fn glBindImageTexture(ctx: &mut Context, unit: GLuint, texture: GLuint, level: GLint, layered: GLboolean, layer: GLint, access: GLenum, format: GLenum) {
    let r = ctx.bind_image_texture(unit, texture, level, layered != 0, layer, access, format);
    done(ctx, r);
}

/// `glBindImageTextures`.
///
/// # Safety
/// `textures` is null or points to `count` names.
pub unsafe fn glBindImageTextures(ctx: &mut Context, first: GLuint, count: GLsizei, textures: *const GLuint) {
    // SAFETY: forwarded contract.
    let v = unsafe { names(textures, count.max(0) as usize) };
    let r = ctx.bind_image_textures(first, count, v);
    done(ctx, r);
}

// -- storage

/// `glTexImage1D`.
///
/// # Safety
/// `pixels` is null, an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexImage1D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, 1, 1, format, type_, 1);
    // SAFETY: forwarded contract (`size` bytes of client data).
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_image(1, target, level, internalformat as u32, width, 1, 1, border, format, type_, src);
    done(ctx, r);
}

/// `glTexImage2D`.
///
/// # Safety
/// `pixels` is null, an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexImage2D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, 1, format, type_, 2);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_image(2, target, level, internalformat as u32, width, height, 1, border, format, type_, src);
    done(ctx, r);
}

/// `glTexImage3D`.
///
/// # Safety
/// `pixels` is null, an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexImage3D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, depth, format, type_, 3);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_image(3, target, level, internalformat as u32, width, height, depth, border, format, type_, src);
    done(ctx, r);
}

/// `glTexStorage1D`.
pub fn glTexStorage1D(ctx: &mut Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei) {
    let r = ctx.tex_storage(1, TexRef::Bound(target), levels, internalformat, width, 1, 1);
    done(ctx, r);
}

/// `glTexStorage2D`.
pub fn glTexStorage2D(ctx: &mut Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.tex_storage(2, TexRef::Bound(target), levels, internalformat, width, height, 1);
    done(ctx, r);
}

/// `glTexStorage3D`.
pub fn glTexStorage3D(ctx: &mut Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei) {
    let r = ctx.tex_storage(3, TexRef::Bound(target), levels, internalformat, width, height, depth);
    done(ctx, r);
}

/// `glTextureStorage1D`.
pub fn glTextureStorage1D(ctx: &mut Context, texture: GLuint, levels: GLsizei, internalformat: GLenum, width: GLsizei) {
    let r = ctx.tex_storage(1, TexRef::Named(texture), levels, internalformat, width, 1, 1);
    done(ctx, r);
}

/// `glTextureStorage2D`.
pub fn glTextureStorage2D(ctx: &mut Context, texture: GLuint, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    let r = ctx.tex_storage(2, TexRef::Named(texture), levels, internalformat, width, height, 1);
    done(ctx, r);
}

/// `glTextureStorage3D`.
pub fn glTextureStorage3D(ctx: &mut Context, texture: GLuint, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei) {
    let r = ctx.tex_storage(3, TexRef::Named(texture), levels, internalformat, width, height, depth);
    done(ctx, r);
}

/// `glTexStorage2DMultisample`.
pub fn glTexStorage2DMultisample(ctx: &mut Context, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, fixedsamplelocations: GLboolean) {
    let r = ctx.tex_storage_multisample(2, TexRef::Bound(target), samples, internalformat, width, height, 1, fixedsamplelocations != 0);
    done(ctx, r);
}

/// `glTexStorage3DMultisample`.
#[allow(clippy::too_many_arguments)]
pub fn glTexStorage3DMultisample(ctx: &mut Context, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, fixedsamplelocations: GLboolean) {
    let r = ctx.tex_storage_multisample(3, TexRef::Bound(target), samples, internalformat, width, height, depth, fixedsamplelocations != 0);
    done(ctx, r);
}

/// `glTextureStorage2DMultisample`.
pub fn glTextureStorage2DMultisample(ctx: &mut Context, texture: GLuint, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, fixedsamplelocations: GLboolean) {
    let r = ctx.tex_storage_multisample(2, TexRef::Named(texture), samples, internalformat, width, height, 1, fixedsamplelocations != 0);
    done(ctx, r);
}

/// `glTextureStorage3DMultisample`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorage3DMultisample(ctx: &mut Context, texture: GLuint, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, fixedsamplelocations: GLboolean) {
    let r = ctx.tex_storage_multisample(3, TexRef::Named(texture), samples, internalformat, width, height, depth, fixedsamplelocations != 0);
    done(ctx, r);
}

/// `glTexImage2DMultisample`.
pub fn glTexImage2DMultisample(ctx: &mut Context, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, fixedsamplelocations: GLboolean) {
    let r = ctx.tex_image_multisample(2, target, samples, internalformat, width, height, 1, fixedsamplelocations != 0);
    done(ctx, r);
}

/// `glTexImage3DMultisample`.
#[allow(clippy::too_many_arguments)]
pub fn glTexImage3DMultisample(ctx: &mut Context, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, fixedsamplelocations: GLboolean) {
    let r = ctx.tex_image_multisample(3, target, samples, internalformat, width, height, depth, fixedsamplelocations != 0);
    done(ctx, r);
}

/// `glTextureView`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureView(ctx: &mut Context, texture: GLuint, target: GLenum, origtexture: GLuint, internalformat: GLenum, minlevel: GLuint, numlevels: GLuint, minlayer: GLuint, numlayers: GLuint) {
    let r = ctx.texture_view(texture, target, origtexture, internalformat, minlevel, numlevels, minlayer, numlayers);
    done(ctx, r);
}

/// `glTexBuffer`.
pub fn glTexBuffer(ctx: &mut Context, target: GLenum, internalformat: GLenum, buffer: GLuint) {
    let r = ctx.tex_buffer(TexRef::Bound(target), internalformat, buffer, None);
    done(ctx, r);
}

/// `glTexBufferRange`.
pub fn glTexBufferRange(ctx: &mut Context, target: GLenum, internalformat: GLenum, buffer: GLuint, offset: GLintptr, size: GLsizeiptr) {
    let r = ctx.tex_buffer(TexRef::Bound(target), internalformat, buffer, Some((offset as i64, size as i64)));
    done(ctx, r);
}

/// `glTextureBuffer`.
pub fn glTextureBuffer(ctx: &mut Context, texture: GLuint, internalformat: GLenum, buffer: GLuint) {
    let r = ctx.tex_buffer(TexRef::Named(texture), internalformat, buffer, None);
    done(ctx, r);
}

/// `glTextureBufferRange`.
pub fn glTextureBufferRange(ctx: &mut Context, texture: GLuint, internalformat: GLenum, buffer: GLuint, offset: GLintptr, size: GLsizeiptr) {
    let r = ctx.tex_buffer(TexRef::Named(texture), internalformat, buffer, Some((offset as i64, size as i64)));
    done(ctx, r);
}

// -- sub images

/// `glTexSubImage1D`.
///
/// # Safety
/// `pixels` is an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexSubImage1D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, 1, 1, format, type_, 1);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_sub_image(1, TexRef::Bound(target), level, (xoffset, 0, 0), (width, 1, 1), format, type_, src);
    done(ctx, r);
}

/// `glTexSubImage2D`.
///
/// # Safety
/// `pixels` is an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexSubImage2D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, 1, format, type_, 2);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_sub_image(2, TexRef::Bound(target), level, (xoffset, yoffset, 0), (width, height, 1), format, type_, src);
    done(ctx, r);
}

/// `glTexSubImage3D`.
///
/// # Safety
/// `pixels` is an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexSubImage3D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, depth, format, type_, 3);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_sub_image(3, TexRef::Bound(target), level, (xoffset, yoffset, zoffset), (width, height, depth), format, type_, src);
    done(ctx, r);
}

/// `glTextureSubImage1D`.
///
/// # Safety
/// `pixels` is an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureSubImage1D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, 1, 1, format, type_, 1);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_sub_image(1, TexRef::Named(texture), level, (xoffset, 0, 0), (width, 1, 1), format, type_, src);
    done(ctx, r);
}

/// `glTextureSubImage2D`.
///
/// # Safety
/// `pixels` is an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureSubImage2D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, 1, format, type_, 2);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_sub_image(2, TexRef::Named(texture), level, (xoffset, yoffset, 0), (width, height, 1), format, type_, src);
    done(ctx, r);
}

/// `glTextureSubImage3D`.
///
/// # Safety
/// `pixels` is an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureSubImage3D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, depth, format, type_, 3);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.tex_sub_image(3, TexRef::Named(texture), level, (xoffset, yoffset, zoffset), (width, height, depth), format, type_, src);
    done(ctx, r);
}

// -- downloads (blocking commands)

/// `glGetTexImage`.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to room for the image.
pub unsafe fn glGetTexImage(ctx: &mut Context, target: GLenum, level: GLint, format: GLenum, type_: GLenum, pixels: *mut c_void) {
    let size = match ctx.get_tex_image_size(target, level, format, type_) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // SAFETY: forwarded contract (`size` bytes of room).
    let dst = unsafe { pixel_dst(ctx, pixels, size) };
    let r = ctx.get_tex_image(target, level, format, type_, dst);
    done(ctx, r);
}

/// `glGetnTexImage`: `glGetTexImage` that fails with `GL_INVALID_OPERATION` when `bufSize` is too small.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnTexImage(ctx: &mut Context, target: GLenum, level: GLint, format: GLenum, type_: GLenum, buf_size: GLsizei, pixels: *mut c_void) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetnTexImage: bufSize < 0"));
    }
    // SAFETY: forwarded contract.
    let dst = unsafe { pixel_dst(ctx, pixels, buf_size as usize) };
    let r = ctx.get_tex_image(target, level, format, type_, dst);
    done(ctx, r);
}

/// `glGetTextureImage`.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetTextureImage(ctx: &mut Context, texture: GLuint, level: GLint, format: GLenum, type_: GLenum, buf_size: GLsizei, pixels: *mut c_void) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetTextureImage: bufSize < 0"));
    }
    // SAFETY: forwarded contract.
    let dst = unsafe { pixel_dst(ctx, pixels, buf_size as usize) };
    let r = ctx.get_texture_image(texture, level, format, type_, dst);
    done(ctx, r);
}

/// `glGetTextureSubImage`.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to `bufSize` writable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glGetTextureSubImage(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, buf_size: GLsizei, pixels: *mut c_void) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetTextureSubImage: bufSize < 0"));
    }
    // SAFETY: forwarded contract.
    let dst = unsafe { pixel_dst(ctx, pixels, buf_size as usize) };
    let r = ctx.get_texture_sub_image(texture, level, (xoffset, yoffset, zoffset), (width, height, depth), format, type_, dst);
    done(ctx, r);
}

// -- clears and invalidation

/// One client texel at `data` (`None`: null pointer or an invalid format / type, which the core command reports).
///
/// # Safety
/// `data` is null or points to one texel of `(format, type)`.
unsafe fn texel<'a>(data: *const c_void, format: GLenum, type_: GLenum) -> Option<&'a [u8]> {
    let n = client_pixel_size(format, type_) as usize;
    // SAFETY: non-null, and the caller guarantees one texel.
    (!data.is_null() && n > 0).then(|| unsafe { slice::from_raw_parts(data.cast::<u8>(), n) })
}

/// `glClearTexImage`.
///
/// # Safety
/// `data` is null or points to one texel of `(format, type)`.
pub unsafe fn glClearTexImage(ctx: &mut Context, texture: GLuint, level: GLint, format: GLenum, type_: GLenum, data: *const c_void) {
    // SAFETY: forwarded contract.
    let t = unsafe { texel(data, format, type_) };
    let r = ctx.clear_tex_image(texture, level, format, type_, t);
    done(ctx, r);
}

/// `glClearTexSubImage`.
///
/// # Safety
/// `data` is null or points to one texel of `(format, type)`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glClearTexSubImage(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, data: *const c_void) {
    // SAFETY: forwarded contract.
    let t = unsafe { texel(data, format, type_) };
    let r = ctx.clear_tex_sub_image(texture, level, (xoffset, yoffset, zoffset), (width, height, depth), format, type_, t);
    done(ctx, r);
}

/// `glInvalidateTexImage`.
pub fn glInvalidateTexImage(ctx: &mut Context, texture: GLuint, level: GLint) {
    let r = ctx.invalidate_tex_image(texture, level);
    done(ctx, r);
}

/// `glInvalidateTexSubImage`.
#[allow(clippy::too_many_arguments)]
pub fn glInvalidateTexSubImage(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei) {
    let r = ctx.invalidate_tex_sub_image(texture, level, (xoffset, yoffset, zoffset), (width, height, depth));
    done(ctx, r);
}

// -- parameters

/// The values of a vector parameter command as `f64` (`None`: null pointer). A `pname` that is no texture
/// parameter reads nothing: a placeholder goes to the core, which reports `GL_INVALID_ENUM` (after its target and
/// texture checks).
///
/// # Safety
/// `p` is null or points to the values of `pname` ([`texture_param_len`]).
unsafe fn read_params<T: Copy + Into<f64>>(p: *const T, pname: GLenum) -> Option<Vec<f64>> {
    if p.is_null() {
        return None;
    }
    let Some(n) = texture_param_len(pname) else { return Some(vec![0.0]) };
    // SAFETY: non-null, and the caller guarantees `n` values.
    Some(unsafe { slice::from_raw_parts(p, n) }.iter().map(|&v| v.into()).collect())
}

fn set(ctx: &mut Context, r: TexRef, pname: GLenum, values: Option<Vec<f64>>, variant: ParamVariant) {
    if let Some(v) = values {
        let res = ctx.tex_parameter(r, pname, &v, variant);
        done(ctx, res);
    }
}

/// `glTexParameteri`.
pub fn glTexParameteri(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLint) {
    set(ctx, TexRef::Bound(target), pname, Some(vec![f64::from(param)]), ParamVariant::I);
}

/// `glTexParameterf`.
pub fn glTexParameterf(ctx: &mut Context, target: GLenum, pname: GLenum, param: GLfloat) {
    set(ctx, TexRef::Bound(target), pname, Some(vec![f64::from(param)]), ParamVariant::F);
}

/// `glTexParameteriv`.
///
/// # Safety
/// `params` points to the values of `pname`.
pub unsafe fn glTexParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Bound(target), pname, unsafe { read_params(params, pname) }, ParamVariant::Iv);
}

/// `glTexParameterfv`.
///
/// # Safety
/// `params` points to the values of `pname`.
pub unsafe fn glTexParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Bound(target), pname, unsafe { read_params(params, pname) }, ParamVariant::Fv);
}

/// `glTexParameterIiv`.
///
/// # Safety
/// `params` points to the values of `pname`.
pub unsafe fn glTexParameterIiv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Bound(target), pname, unsafe { read_params(params, pname) }, ParamVariant::Iiv);
}

/// `glTexParameterIuiv`.
///
/// # Safety
/// `params` points to the values of `pname`.
pub unsafe fn glTexParameterIuiv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLuint) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Bound(target), pname, unsafe { read_params(params, pname) }, ParamVariant::Iuiv);
}

/// `glTextureParameteri`.
pub fn glTextureParameteri(ctx: &mut Context, texture: GLuint, pname: GLenum, param: GLint) {
    set(ctx, TexRef::Named(texture), pname, Some(vec![f64::from(param)]), ParamVariant::I);
}

/// `glTextureParameterf`.
pub fn glTextureParameterf(ctx: &mut Context, texture: GLuint, pname: GLenum, param: GLfloat) {
    set(ctx, TexRef::Named(texture), pname, Some(vec![f64::from(param)]), ParamVariant::F);
}

/// `glTextureParameteriv`.
///
/// # Safety
/// `param` points to the values of `pname`.
pub unsafe fn glTextureParameteriv(ctx: &mut Context, texture: GLuint, pname: GLenum, param: *const GLint) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Named(texture), pname, unsafe { read_params(param, pname) }, ParamVariant::Iv);
}

/// `glTextureParameterfv`.
///
/// # Safety
/// `param` points to the values of `pname`.
pub unsafe fn glTextureParameterfv(ctx: &mut Context, texture: GLuint, pname: GLenum, param: *const GLfloat) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Named(texture), pname, unsafe { read_params(param, pname) }, ParamVariant::Fv);
}

/// `glTextureParameterIiv`.
///
/// # Safety
/// `params` points to the values of `pname`.
pub unsafe fn glTextureParameterIiv(ctx: &mut Context, texture: GLuint, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Named(texture), pname, unsafe { read_params(params, pname) }, ParamVariant::Iiv);
}

/// `glTextureParameterIuiv`.
///
/// # Safety
/// `params` points to the values of `pname`.
pub unsafe fn glTextureParameterIuiv(ctx: &mut Context, texture: GLuint, pname: GLenum, params: *const GLuint) {
    // SAFETY: forwarded contract.
    set(ctx, TexRef::Named(texture), pname, unsafe { read_params(params, pname) }, ParamVariant::Iuiv);
}

/// Writes query results into `out` (null: nothing).
///
/// # Safety
/// `out` is null or points to room for the values of the queried parameter.
pub(super) unsafe fn write_result<T>(ctx: &mut Context, r: Result<Values, GlError>, out: *mut T, write: impl FnOnce(&Values, &mut [T])) {
    match r {
        Ok(v) => {
            if !out.is_null() {
                // SAFETY: the caller guarantees room for `v.len()` values (the GL contract of the query).
                write(&v, unsafe { slice::from_raw_parts_mut(out, v.len()) });
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// Writes unsigned integers (the `Iuiv` queries).
fn write_u32(v: &Values, out: &mut [u32]) {
    let mut tmp = vec![0i64; out.len()];
    v.write_i64(&mut tmp);
    for (o, t) in out.iter_mut().zip(tmp) {
        *o = t as u32;
    }
}

/// `glGetTexParameteriv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_parameter(TexRef::Bound(target), pname, ParamVariant::Iv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetTexParameterfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_tex_parameter(TexRef::Bound(target), pname, ParamVariant::Fv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_f32(o)) }
}

/// `glGetTexParameterIiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexParameterIiv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_parameter(TexRef::Bound(target), pname, ParamVariant::Iiv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetTexParameterIuiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTexParameterIuiv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLuint) {
    let r = ctx.get_tex_parameter(TexRef::Bound(target), pname, ParamVariant::Iuiv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, write_u32) }
}

/// `glGetTextureParameteriv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTextureParameteriv(ctx: &mut Context, texture: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_parameter(TexRef::Named(texture), pname, ParamVariant::Iv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetTextureParameterfv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTextureParameterfv(ctx: &mut Context, texture: GLuint, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_tex_parameter(TexRef::Named(texture), pname, ParamVariant::Fv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_f32(o)) }
}

/// `glGetTextureParameterIiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTextureParameterIiv(ctx: &mut Context, texture: GLuint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_parameter(TexRef::Named(texture), pname, ParamVariant::Iiv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetTextureParameterIuiv`.
///
/// # Safety
/// `params` is null or points to room for the values of `pname`.
pub unsafe fn glGetTextureParameterIuiv(ctx: &mut Context, texture: GLuint, pname: GLenum, params: *mut GLuint) {
    let r = ctx.get_tex_parameter(TexRef::Named(texture), pname, ParamVariant::Iuiv);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, write_u32) }
}

/// `glGetTexLevelParameteriv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetTexLevelParameteriv(ctx: &mut Context, target: GLenum, level: GLint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_level_parameter(TexRef::Bound(target), level, pname);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetTexLevelParameterfv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetTexLevelParameterfv(ctx: &mut Context, target: GLenum, level: GLint, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_tex_level_parameter(TexRef::Bound(target), level, pname);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_f32(o)) }
}

/// `glGetTextureLevelParameteriv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetTextureLevelParameteriv(ctx: &mut Context, texture: GLuint, level: GLint, pname: GLenum, params: *mut GLint) {
    let r = ctx.get_tex_level_parameter(TexRef::Named(texture), level, pname);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_i32(o)) }
}

/// `glGetTextureLevelParameterfv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetTextureLevelParameterfv(ctx: &mut Context, texture: GLuint, level: GLint, pname: GLenum, params: *mut GLfloat) {
    let r = ctx.get_tex_level_parameter(TexRef::Named(texture), level, pname);
    // SAFETY: forwarded contract.
    unsafe { write_result(ctx, r, params, |v, o| v.write_f32(o)) }
}

// -- mipmaps

/// `glGenerateMipmap`.
pub fn glGenerateMipmap(ctx: &mut Context, target: GLenum) {
    let r = ctx.generate_mipmap(TexRef::Bound(target));
    done(ctx, r);
}

/// `glGenerateTextureMipmap`.
pub fn glGenerateTextureMipmap(ctx: &mut Context, texture: GLuint) {
    let r = ctx.generate_mipmap(TexRef::Named(texture));
    done(ctx, r);
}

// -- image copies

/// `glCopyImageSubData`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyImageSubData(
    ctx: &mut Context,
    src_name: GLuint,
    src_target: GLenum,
    src_level: GLint,
    src_x: GLint,
    src_y: GLint,
    src_z: GLint,
    dst_name: GLuint,
    dst_target: GLenum,
    dst_level: GLint,
    dst_x: GLint,
    dst_y: GLint,
    dst_z: GLint,
    src_width: GLsizei,
    src_height: GLsizei,
    src_depth: GLsizei,
) {
    let r = ctx.copy_image_sub_data(
        (src_name, src_target, src_level, (src_x, src_y, src_z)),
        (dst_name, dst_target, dst_level, (dst_x, dst_y, dst_z)),
        (src_width, src_height, src_depth),
    );
    done(ctx, r);
}

// -- internal format queries

/// Writes at most `buf_size` of the values of an internal format query.
///
/// # Safety
/// `params` is null or points to room for `buf_size` values.
unsafe fn internalformat<T>(ctx: &mut Context, target: GLenum, format: GLenum, pname: GLenum, buf_size: GLsizei, params: *mut T, write: impl FnOnce(&Values, &mut [T])) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetInternalformativ: bufSize < 0"));
    }
    let r = ctx.get_internalformat(target, format, pname);
    // SAFETY: the caller guarantees room for `buf_size` values.
    let out = (!params.is_null()).then(|| unsafe { slice::from_raw_parts_mut(params, buf_size as usize) });
    match r {
        Ok(v) => {
            if let Some(o) = out {
                let n = o.len().min(v.len());
                write(&v, &mut o[..n]);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetInternalformativ`.
///
/// # Safety
/// `params` is null or points to room for `bufSize` values.
pub unsafe fn glGetInternalformativ(ctx: &mut Context, target: GLenum, internalformat_: GLenum, pname: GLenum, buf_size: GLsizei, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { internalformat(ctx, target, internalformat_, pname, buf_size, params, |v, o| v.write_i32(o)) }
}

/// `glGetInternalformati64v`.
///
/// # Safety
/// `params` is null or points to room for `bufSize` values.
pub unsafe fn glGetInternalformati64v(ctx: &mut Context, target: GLenum, internalformat_: GLenum, pname: GLenum, buf_size: GLsizei, params: *mut GLint64) {
    // SAFETY: forwarded contract.
    unsafe { internalformat(ctx, target, internalformat_, pname, buf_size, params, |v, o| v.write_i64(o)) }
}
