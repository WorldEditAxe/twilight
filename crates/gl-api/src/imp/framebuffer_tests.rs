//! Tests of the framebuffer, renderbuffer and write mask entry points through the generated C ABI.

use std::ffi::c_void;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

use crate::gen::entry::*;
use crate::runtime;

fn current() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs::default(), 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn release(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

/// A bound framebuffer with a 4 x 4 RGBA8 texture as color attachment 0.
///
/// # Safety
/// A context is current.
unsafe fn framebuffer_with_texture() -> (u32, u32) {
    let (mut f, mut t) = (0u32, 0u32);
    // SAFETY: pointers to locals; a context is current.
    unsafe {
        glGenFramebuffers(1, &mut f);
        glBindFramebuffer(GL_FRAMEBUFFER, f);
        glGenTextures(1, &mut t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null::<c_void>());
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    (f, t)
}

#[test]
fn draw_buffers_with_a_zero_count_disable_every_buffer() {
    let h = current();
    // SAFETY: pointers to locals; the null pointers come with a zero count.
    unsafe {
        let (f, _) = framebuffer_with_texture();
        let mut b = 0i32;
        glGetIntegerv(GL_DRAW_BUFFER0, &mut b);
        assert_eq!(b as u32, GL_COLOR_ATTACHMENT0);
        glDrawBuffers(0, std::ptr::null());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetIntegerv(GL_DRAW_BUFFER0, &mut b);
        assert_eq!(b as u32, GL_NONE);
        // The named form.
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        glGetIntegerv(GL_DRAW_BUFFER0, &mut b);
        assert_eq!(b as u32, GL_COLOR_ATTACHMENT0);
        glNamedFramebufferDrawBuffers(f, 0, std::ptr::null());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetIntegerv(GL_DRAW_BUFFER0, &mut b);
        assert_eq!(b as u32, GL_NONE);
        // A nonzero count with a null pointer reads nothing.
        glDrawBuffer(GL_COLOR_ATTACHMENT0);
        glDrawBuffers(2, std::ptr::null());
        glGetIntegerv(GL_DRAW_BUFFER0, &mut b);
        assert_eq!(b as u32, GL_COLOR_ATTACHMENT0);
        // A negative count is an error.
        glDrawBuffers(-1, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
    }
    release(h);
}

#[test]
fn ext_binds_and_the_texture_face_command() {
    let h = current();
    let (mut f, mut r, mut cube) = (0u32, 0u32, 0u32);
    // SAFETY: pointers to locals; a context is current.
    unsafe {
        glGenFramebuffers(1, &mut f);
        glBindFramebufferEXT(GL_FRAMEBUFFER, f);
        assert_eq!(glIsFramebuffer(f), 1);
        let mut bound = 0i32;
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &mut bound);
        assert_eq!(bound as u32, f);
        glGenRenderbuffers(1, &mut r);
        glBindRenderbufferEXT(GL_RENDERBUFFER, r);
        assert_eq!(glIsRenderbuffer(r), 1);
        glBindRenderbufferEXT(GL_FRAMEBUFFER, r);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glBindFramebufferEXT(GL_FRAMEBUFFER, 0);
        // glFramebufferTextureFaceARB.
        glBindFramebuffer(GL_FRAMEBUFFER, f);
        glGenTextures(1, &mut cube);
        glBindTexture(GL_TEXTURE_CUBE_MAP, cube);
        for face in 0..6 {
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL_RGBA8 as i32, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null::<c_void>());
        }
        glFramebufferTextureFaceARB(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, cube, 0, GL_TEXTURE_2D);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glFramebufferTextureFaceARB(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, cube, 0, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y);
        assert_eq!(glGetError(), GL_NO_ERROR);
        let mut face = 0i32;
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE, &mut face);
        assert_eq!(face as u32, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y);
        assert_eq!(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    }
    release(h);
}

#[test]
fn readn_pixels_checks_buf_size_for_client_memory_only() {
    let h = current();
    let mut out = [0u8; 16];
    // SAFETY: pointers to locals sized for the reads; a context is current.
    unsafe {
        framebuffer_with_texture();
        // 2 x 2 RGBA bytes need 16: 8 is too small.
        glReadnPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, 8, out.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glReadnPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, 16, out.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_NO_ERROR);
        // Nothing to read: bufSize does not matter.
        glReadnPixels(0, 0, 0, 2, GL_RGBA, GL_UNSIGNED_BYTE, 0, out.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glReadnPixels(0, 0, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, -1, out.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_NO_ERROR);
        // A pack buffer: the pointer is an offset and bufSize is not checked.
        let mut b = 0u32;
        glGenBuffers(1, &mut b);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, b);
        glBufferData(GL_PIXEL_PACK_BUFFER, 64, std::ptr::null(), GL_STREAM_READ);
        glReadnPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, 0, std::ptr::null_mut());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        // A null pointer without a pack buffer has nowhere to write.
        glReadPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null_mut());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glReadPixels(0, 0, 0, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null_mut());
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    release(h);
}

#[test]
fn indexed_write_masks_enables_and_scissors() {
    let h = current();
    let mut mask = [9u8; 4];
    let mut v = [0i32; 4];
    // SAFETY: pointers to locals sized for the queries; a context is current.
    unsafe {
        glColorMaski(1, 1, 0, 1, 0);
        glGetBooleani_v(GL_COLOR_WRITEMASK, 1, mask.as_mut_ptr());
        assert_eq!(mask, [1, 0, 1, 0]);
        glGetBooleani_v(GL_COLOR_WRITEMASK, 0, mask.as_mut_ptr());
        assert_eq!(mask, [1, 1, 1, 1]);
        // The EXT alias.
        glColorMaskIndexedEXT(2, 0, 0, 0, 1);
        glGetBooleani_v(GL_COLOR_WRITEMASK, 2, mask.as_mut_ptr());
        assert_eq!(mask, [0, 0, 0, 1]);
        glColorMaski(8, 1, 1, 1, 1);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glGetBooleani_v(GL_COLOR_WRITEMASK, 8, mask.as_mut_ptr());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        // Stencil.
        glStencilMaskSeparate(GL_BACK, 0x0F);
        let mut m = 0i32;
        glGetIntegerv(GL_STENCIL_BACK_WRITEMASK, &mut m);
        assert_eq!(m, 0x0F);
        glGetIntegerv(GL_STENCIL_WRITEMASK, &mut m);
        assert_eq!(m, -1);
        glStencilMaskSeparate(GL_NONE, 0);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        // Indexed enables.
        glEnablei(GL_BLEND, 3);
        assert_eq!(glIsEnabledi(GL_BLEND, 3), 1);
        assert_eq!(glIsEnabledi(GL_BLEND, 2), 0);
        glDisablei(GL_BLEND, 3);
        assert_eq!(glIsEnabledi(GL_BLEND, 3), 0);
        glEnablei(GL_DEPTH_TEST, 0);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        assert_eq!(glIsEnabledi(GL_BLEND, 8), 0);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glEnableIndexedEXT(GL_SCISSOR_TEST, 4);
        assert_eq!(glIsEnabledIndexedEXT(GL_SCISSOR_TEST, 4), 1);
        // Scissors.
        glScissorIndexed(5, 1, 2, 3, 4);
        glGetIntegeri_v(GL_SCISSOR_BOX, 5, v.as_mut_ptr());
        assert_eq!(v, [1, 2, 3, 4]);
        glScissorIndexedv(6, [5, 6, 7, 8].as_ptr());
        glGetIntegeri_v(GL_SCISSOR_BOX, 6, v.as_mut_ptr());
        assert_eq!(v, [5, 6, 7, 8]);
        let rects = [10, 11, 12, 13, 20, 21, 22, 23];
        glScissorArrayv(14, 2, rects.as_ptr());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetIntegeri_v(GL_SCISSOR_BOX, 15, v.as_mut_ptr());
        assert_eq!(v, [20, 21, 22, 23]);
        glScissorArrayv(15, 2, rects.as_ptr());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glScissorArrayv(0, 1000, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glScissorIndexed(16, 0, 0, 1, 1);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glClearColorIiEXT(-1, 2, 3, 4);
        glClearColorIuiEXT(1, 2, 3, 4);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    release(h);
}
