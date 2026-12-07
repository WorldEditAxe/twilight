//! Compressed texture images (GL 4.6 section 8.7): `glCompressedTex(ture)(Sub)Image*` and the readback commands
//! `glGetCompressedTex(ture)(Sub)Image`, `glGetnCompressedTexImage`.
//!
//! Client pointers become slices here: uploads read `imageSize` bytes (more when `UNPACK_COMPRESSED_BLOCK_*` select
//! blocks of a larger client image, see `Context::compressed_unpack_size`), readbacks write the bytes the pack
//! state selects. With a buffer bound to `GL_PIXEL_UNPACK_BUFFER` / `GL_PIXEL_PACK_BUFFER` the pointer is a byte
//! offset into it.

use std::ffi::c_void;
use std::slice;

use gl_core::textures::{PixelDst, PixelSrc, TexRef};
use gl_core::types::*;
use gl_core::{Context, GlError};

/// The source of compressed data: an offset into the unpack buffer when one is bound, else `size` bytes of client
/// memory.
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

/// The destination of a compressed readback: an offset into the pack buffer when one is bound, else `size` bytes
/// of client memory.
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

// -- uploads

/// `glCompressedTexImage1D`.
///
/// # Safety
/// `data` is null, an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTexImage1D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLenum, width: GLsizei, border: GLint, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(internalformat, width, 1, 1, 1, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_image(1, target, level, internalformat, (width, 1, 1), border, image_size, src);
    done(ctx, r);
}

/// `glCompressedTexImage2D`.
///
/// # Safety
/// `data` is null, an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTexImage2D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLenum, width: GLsizei, height: GLsizei, border: GLint, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(internalformat, width, height, 1, 2, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_image(2, target, level, internalformat, (width, height, 1), border, image_size, src);
    done(ctx, r);
}

/// `glCompressedTexImage3D`.
///
/// # Safety
/// `data` is null, an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTexImage3D(ctx: &mut Context, target: GLenum, level: GLint, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, border: GLint, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(internalformat, width, height, depth, 3, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_image(3, target, level, internalformat, (width, height, depth), border, image_size, src);
    done(ctx, r);
}

/// `glCompressedTexSubImage1D`.
///
/// # Safety
/// `data` is an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTexSubImage1D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, width: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(format, width, 1, 1, 1, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_sub_image(1, TexRef::Bound(target), level, (xoffset, 0, 0), (width, 1, 1), format, image_size, src);
    done(ctx, r);
}

/// `glCompressedTexSubImage2D`.
///
/// # Safety
/// `data` is an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTexSubImage2D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(format, width, height, 1, 2, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_sub_image(2, TexRef::Bound(target), level, (xoffset, yoffset, 0), (width, height, 1), format, image_size, src);
    done(ctx, r);
}

/// `glCompressedTexSubImage3D`.
///
/// # Safety
/// `data` is an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTexSubImage3D(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(format, width, height, depth, 3, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_sub_image(3, TexRef::Bound(target), level, (xoffset, yoffset, zoffset), (width, height, depth), format, image_size, src);
    done(ctx, r);
}

/// `glCompressedTextureSubImage1D`.
///
/// # Safety
/// `data` is an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTextureSubImage1D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, width: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(format, width, 1, 1, 1, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_sub_image(1, TexRef::Named(texture), level, (xoffset, 0, 0), (width, 1, 1), format, image_size, src);
    done(ctx, r);
}

/// `glCompressedTextureSubImage2D`.
///
/// # Safety
/// `data` is an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTextureSubImage2D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(format, width, height, 1, 2, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_sub_image(2, TexRef::Named(texture), level, (xoffset, yoffset, 0), (width, height, 1), format, image_size, src);
    done(ctx, r);
}

/// `glCompressedTextureSubImage3D`.
///
/// # Safety
/// `data` is an offset into the bound unpack buffer, or points to `imageSize` readable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glCompressedTextureSubImage3D(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, image_size: GLsizei, data: *const c_void) {
    let size = ctx.compressed_unpack_size(format, width, height, depth, 3, image_size);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, data, size) };
    let r = ctx.compressed_tex_sub_image(3, TexRef::Named(texture), level, (xoffset, yoffset, zoffset), (width, height, depth), format, image_size, src);
    done(ctx, r);
}

// -- readback

/// `glGetCompressedTexImage`.
///
/// # Safety
/// `img` is an offset into the bound pack buffer, or points to room for the image.
pub unsafe fn glGetCompressedTexImage(ctx: &mut Context, target: GLenum, level: GLint, img: *mut c_void) {
    let size = match ctx.get_compressed_tex_image(target, level, None, None) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // SAFETY: forwarded contract (`size` bytes of room).
    let dst = unsafe { pixel_dst(ctx, img, size) };
    let r = ctx.get_compressed_tex_image(target, level, None, Some(dst)).map(|_| ());
    done(ctx, r);
}

/// `glGetnCompressedTexImage`: `glGetCompressedTexImage` that fails with `GL_INVALID_OPERATION` when `bufSize` is
/// too small.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnCompressedTexImage(ctx: &mut Context, target: GLenum, level: GLint, buf_size: GLsizei, pixels: *mut c_void) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetnCompressedTexImage: bufSize < 0"));
    }
    let size = match ctx.get_compressed_tex_image(target, level, Some(buf_size), None) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // SAFETY: forwarded contract (`size <= bufSize` bytes of room).
    let dst = unsafe { pixel_dst(ctx, pixels, size) };
    let r = ctx.get_compressed_tex_image(target, level, Some(buf_size), Some(dst)).map(|_| ());
    done(ctx, r);
}

/// `glGetCompressedTextureImage`.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetCompressedTextureImage(ctx: &mut Context, texture: GLuint, level: GLint, buf_size: GLsizei, pixels: *mut c_void) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetCompressedTextureImage: bufSize < 0"));
    }
    let size = match ctx.get_compressed_texture_image(texture, level, Some(buf_size), None) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // SAFETY: forwarded contract (`size <= bufSize` bytes of room).
    let dst = unsafe { pixel_dst(ctx, pixels, size) };
    let r = ctx.get_compressed_texture_image(texture, level, Some(buf_size), Some(dst)).map(|_| ());
    done(ctx, r);
}

/// `glGetCompressedTextureSubImage`.
///
/// # Safety
/// `pixels` is an offset into the bound pack buffer, or points to `bufSize` writable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glGetCompressedTextureSubImage(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, buf_size: GLsizei, pixels: *mut c_void) {
    if buf_size < 0 {
        return ctx.error(GlError::invalid_value("glGetCompressedTextureSubImage: bufSize < 0"));
    }
    let (off, ext) = ((xoffset, yoffset, zoffset), (width, height, depth));
    let size = match ctx.get_compressed_texture_sub_image(texture, level, off, ext, Some(buf_size), None) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // SAFETY: forwarded contract (`size <= bufSize` bytes of room).
    let dst = unsafe { pixel_dst(ctx, pixels, size) };
    let r = ctx.get_compressed_texture_sub_image(texture, level, off, ext, Some(buf_size), Some(dst)).map(|_| ());
    done(ctx, r);
}
