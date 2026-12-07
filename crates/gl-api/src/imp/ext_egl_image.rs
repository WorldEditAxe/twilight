//! GL_OES_EGL_image (port of `src/gl/framebuffers/egl-image.ts`); the storage sharing is in
//! `gl_core::external::egl_image`.

use std::ffi::c_void;

use gl_core::types::*;
use gl_core::Context;

/// `glEGLImageTargetTexture2DOES`.
pub fn glEGLImageTargetTexture2DOES(ctx: &mut Context, target: GLenum, image: *mut c_void) {
    let r = ctx.egl_image_target_texture_2d(target, image as usize as u64);
    ctx.record(r);
}

/// `glEGLImageTargetRenderbufferStorageOES`.
pub fn glEGLImageTargetRenderbufferStorageOES(ctx: &mut Context, target: GLenum, image: *mut c_void) {
    let r = ctx.egl_image_target_renderbuffer_storage(target, image as usize as u64);
    ctx.record(r);
}

/// `glEGLImageTargetTexStorageEXT` (EGL_image_storage).
pub fn glEGLImageTargetTexStorageEXT(ctx: &mut Context, target: GLenum, image: *mut c_void, _attrib_list: *const GLint) {
    let r = ctx.egl_image_target_tex_storage(target, image as usize as u64);
    ctx.record(r);
}

/// `glEGLImageTargetTextureStorageEXT` (EGL_image_storage).
pub fn glEGLImageTargetTextureStorageEXT(ctx: &mut Context, texture: GLuint, image: *mut c_void, _attrib_list: *const GLint) {
    let r = ctx.egl_image_target_texture_storage(texture, image as usize as u64);
    ctx.record(r);
}
