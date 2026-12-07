//! Pixel rectangles: `glDrawPixels`, `glBitmap`, `glCopyPixels`. gl-core: `compat/pixel_rectangles.rs`.

use std::ffi::c_void;
use std::slice;

use gl_core::enums::*;
use gl_core::textures::PixelSrc;
use gl_core::types::*;
use gl_core::Context;

/// The pixels argument: an offset into the unpack buffer when one is bound, else `size` bytes of client memory.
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

/// `glDrawPixels`.
///
/// # Safety
/// `pixels` is null, an offset into the bound unpack buffer, or points to the image under the unpack state.
pub unsafe fn glDrawPixels(ctx: &mut Context, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    let size = ctx.unpack_image_size(width, height, 1, format, type_, 2);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, pixels, size) };
    let r = ctx.draw_pixels(width, height, format, type_, src);
    ctx.record(r);
}

/// `glBitmap`.
///
/// # Safety
/// `bitmap` is null, an offset into the bound unpack buffer, or points to the bitmap under the unpack state.
pub unsafe fn glBitmap(ctx: &mut Context, width: GLsizei, height: GLsizei, xorig: GLfloat, yorig: GLfloat, xmove: GLfloat, ymove: GLfloat, bitmap: *const GLubyte) {
    let size = ctx.unpack_image_size(width, height, 1, GL_COLOR_INDEX, GL_BITMAP, 2);
    // SAFETY: forwarded contract.
    let src = unsafe { pixel_src(ctx, bitmap.cast(), size) };
    let r = ctx.bitmap(width, height, xorig, yorig, xmove, ymove, src);
    ctx.record(r);
}

/// `glCopyPixels`.
pub fn glCopyPixels(ctx: &mut Context, x: GLint, y: GLint, width: GLsizei, height: GLsizei, type_: GLenum) {
    let r = ctx.copy_pixels(x, y, width, height, type_);
    ctx.record(r);
}
