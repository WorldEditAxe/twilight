//! EXT_direct_state_access: the texture commands that name their texture (or texture unit) directly (port of
//! `src/gl/context-ext.ts`). Each runs the selector-based command with the named texture made the bound one
//! ([`Context::ext_with_texture`]); a name no texture has names a new texture, in every profile.
//! The renderbuffer and framebuffer commands are at the end. The Compressed*, matrix, vertex array, client state and
//! program commands of the extension belong to the subsystems that own them (compressed formats, compatibility
//! profile, vertex arrays, programs).

use std::ffi::c_void;

use gl_core::enums::*;
use gl_core::types::*;
use gl_core::{Context, GlError};

use super::framebuffer::*;
use super::renderbuffers::*;
use super::textures::*;

// -- textures named by their name (the target selects among the texture's kinds)

/// `glTextureParameteriEXT`.
pub fn glTextureParameteriEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, param: GLint) {
    ctx.ext_with_texture("glTextureParameteriEXT", texture, target, |ctx, _| {
        glTexParameteri(ctx, target, pname, param)
    });
}

/// `glTextureParameterfEXT`.
pub fn glTextureParameterfEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, param: GLfloat) {
    ctx.ext_with_texture("glTextureParameterfEXT", texture, target, |ctx, _| {
        glTexParameterf(ctx, target, pname, param)
    });
}

/// `glTextureParameterivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameteriv`.
pub unsafe fn glTextureParameterivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *const GLint) {
    ctx.ext_with_texture("glTextureParameterivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameteriv(ctx, target, pname, params) }
    });
}

/// `glTextureParameterfvEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameterfv`.
pub unsafe fn glTextureParameterfvEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *const GLfloat) {
    ctx.ext_with_texture("glTextureParameterfvEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameterfv(ctx, target, pname, params) }
    });
}

/// `glTextureParameterIivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameterIiv`.
pub unsafe fn glTextureParameterIivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *const GLint) {
    ctx.ext_with_texture("glTextureParameterIivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameterIiv(ctx, target, pname, params) }
    });
}

/// `glTextureParameterIuivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameterIuiv`.
pub unsafe fn glTextureParameterIuivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *const GLuint) {
    ctx.ext_with_texture("glTextureParameterIuivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameterIuiv(ctx, target, pname, params) }
    });
}

/// `glGetTextureParameterivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameteriv`.
pub unsafe fn glGetTextureParameterivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *mut GLint) {
    ctx.ext_with_texture("glGetTextureParameterivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameteriv(ctx, target, pname, params) }
    });
}

/// `glGetTextureParameterfvEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameterfv`.
pub unsafe fn glGetTextureParameterfvEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    ctx.ext_with_texture("glGetTextureParameterfvEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameterfv(ctx, target, pname, params) }
    });
}

/// `glGetTextureParameterIivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameterIiv`.
pub unsafe fn glGetTextureParameterIivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *mut GLint) {
    ctx.ext_with_texture("glGetTextureParameterIivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameterIiv(ctx, target, pname, params) }
    });
}

/// `glGetTextureParameterIuivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameterIuiv`.
pub unsafe fn glGetTextureParameterIuivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, pname: GLenum, params: *mut GLuint) {
    ctx.ext_with_texture("glGetTextureParameterIuivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameterIuiv(ctx, target, pname, params) }
    });
}

/// `glGetTextureLevelParameterivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexLevelParameteriv`.
pub unsafe fn glGetTextureLevelParameterivEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, pname: GLenum, params: *mut GLint) {
    ctx.ext_with_texture("glGetTextureLevelParameterivEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexLevelParameteriv(ctx, target, level, pname, params) }
    });
}

/// `glGetTextureLevelParameterfvEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexLevelParameterfv`.
pub unsafe fn glGetTextureLevelParameterfvEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, pname: GLenum, params: *mut GLfloat) {
    ctx.ext_with_texture("glGetTextureLevelParameterfvEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexLevelParameterfv(ctx, target, level, pname, params) }
    });
}

/// `glTextureImage1DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexImage1D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureImage1DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_texture("glTextureImage1DEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexImage1D(ctx, target, level, internalformat, width, border, format, type_, pixels) }
    });
}

/// `glTextureImage2DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexImage2D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureImage2DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_texture("glTextureImage2DEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexImage2D(ctx, target, level, internalformat, width, height, border, format, type_, pixels) }
    });
}

/// `glTextureImage3DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexImage3D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureImage3DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_texture("glTextureImage3DEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexImage3D(ctx, target, level, internalformat, width, height, depth, border, format, type_, pixels) }
    });
}

/// `glTextureSubImage1DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexSubImage1D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureSubImage1DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_texture("glTextureSubImage1DEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexSubImage1D(ctx, target, level, xoffset, width, format, type_, pixels) }
    });
}

/// `glTextureSubImage2DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexSubImage2D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureSubImage2DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_texture("glTextureSubImage2DEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexSubImage2D(ctx, target, level, xoffset, yoffset, width, height, format, type_, pixels) }
    });
}

/// `glTextureSubImage3DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexSubImage3D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTextureSubImage3DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_texture("glTextureSubImage3DEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glTexSubImage3D(ctx, target, level, xoffset, yoffset, zoffset, width, height, depth, format, type_, pixels) }
    });
}

/// `glCopyTextureImage1DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureImage1DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, border: GLint) {
    ctx.ext_with_texture("glCopyTextureImage1DEXT", texture, target, |ctx, _| {
        glCopyTexImage1D(ctx, target, level, internalformat, x, y, width, border)
    });
}

/// `glCopyTextureImage2DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureImage2DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, height: GLsizei, border: GLint) {
    ctx.ext_with_texture("glCopyTextureImage2DEXT", texture, target, |ctx, _| {
        glCopyTexImage2D(ctx, target, level, internalformat, x, y, width, height, border)
    });
}

/// `glCopyTextureSubImage1DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureSubImage1DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, xoffset: GLint, x: GLint, y: GLint, width: GLsizei) {
    ctx.ext_with_texture("glCopyTextureSubImage1DEXT", texture, target, |ctx, _| {
        glCopyTexSubImage1D(ctx, target, level, xoffset, x, y, width)
    });
}

/// `glCopyTextureSubImage2DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureSubImage2DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    ctx.ext_with_texture("glCopyTextureSubImage2DEXT", texture, target, |ctx, _| {
        glCopyTexSubImage2D(ctx, target, level, xoffset, yoffset, x, y, width, height)
    });
}

/// `glCopyTextureSubImage3DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyTextureSubImage3DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    ctx.ext_with_texture("glCopyTextureSubImage3DEXT", texture, target, |ctx, _| {
        glCopyTexSubImage3D(ctx, target, level, xoffset, yoffset, zoffset, x, y, width, height)
    });
}

/// `glGetTextureImageEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexImage`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glGetTextureImageEXT(ctx: &mut Context, texture: GLuint, target: GLenum, level: GLint, format: GLenum, type_: GLenum, pixels: *mut c_void) {
    ctx.ext_with_texture("glGetTextureImageEXT", texture, target, |ctx, _| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexImage(ctx, target, level, format, type_, pixels) }
    });
}

/// `glTextureBufferEXT`.
pub fn glTextureBufferEXT(ctx: &mut Context, texture: GLuint, target: GLenum, internalformat: GLenum, buffer: GLuint) {
    ctx.ext_with_texture("glTextureBufferEXT", texture, target, |ctx, _| {
        glTexBuffer(ctx, target, internalformat, buffer)
    });
}

/// `glGenerateTextureMipmapEXT`.
pub fn glGenerateTextureMipmapEXT(ctx: &mut Context, texture: GLuint, target: GLenum) {
    ctx.ext_with_texture("glGenerateTextureMipmapEXT", texture, target, |ctx, _| {
        glGenerateMipmap(ctx, target)
    });
}

/// `glTextureStorage1DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorage1DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei) {
    ctx.ext_with_texture("glTextureStorage1DEXT", texture, target, |ctx, _| {
        glTexStorage1D(ctx, target, levels, internalformat, width)
    });
}

/// `glTextureStorage2DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorage2DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    ctx.ext_with_texture("glTextureStorage2DEXT", texture, target, |ctx, _| {
        glTexStorage2D(ctx, target, levels, internalformat, width, height)
    });
}

/// `glTextureStorage3DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorage3DEXT(ctx: &mut Context, texture: GLuint, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei) {
    ctx.ext_with_texture("glTextureStorage3DEXT", texture, target, |ctx, _| {
        glTexStorage3D(ctx, target, levels, internalformat, width, height, depth)
    });
}

/// `glTextureStorage2DMultisampleEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorage2DMultisampleEXT(ctx: &mut Context, texture: GLuint, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, fixedsamplelocations: GLboolean) {
    ctx.ext_with_texture("glTextureStorage2DMultisampleEXT", texture, target, |ctx, _| {
        glTexStorage2DMultisample(ctx, target, samples, internalformat, width, height, fixedsamplelocations)
    });
}

/// `glTextureStorage3DMultisampleEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorage3DMultisampleEXT(ctx: &mut Context, texture: GLuint, target: GLenum, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, fixedsamplelocations: GLboolean) {
    ctx.ext_with_texture("glTextureStorage3DMultisampleEXT", texture, target, |ctx, _| {
        glTexStorage3DMultisample(ctx, target, samples, internalformat, width, height, depth, fixedsamplelocations)
    });
}

// -- textures named by their unit (glBindMultiTextureEXT and the Multi* forms)

/// `glBindMultiTextureEXT`.
pub fn glBindMultiTextureEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, texture: GLuint) {
    ctx.ext_with_unit("glBindMultiTextureEXT", texunit, |ctx| glBindTexture(ctx, target, texture));
}

/// `glMultiTexParameteriEXT`.
pub fn glMultiTexParameteriEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, param: GLint) {
    ctx.ext_with_unit("glMultiTexParameteriEXT", texunit, |ctx| {
        glTexParameteri(ctx, target, pname, param)
    });
}

/// `glMultiTexParameterfEXT`.
pub fn glMultiTexParameterfEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, param: GLfloat) {
    ctx.ext_with_unit("glMultiTexParameterfEXT", texunit, |ctx| {
        glTexParameterf(ctx, target, pname, param)
    });
}

/// `glMultiTexParameterivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameteriv`.
pub unsafe fn glMultiTexParameterivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *const GLint) {
    ctx.ext_with_unit("glMultiTexParameterivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameteriv(ctx, target, pname, params) }
    });
}

/// `glMultiTexParameterfvEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameterfv`.
pub unsafe fn glMultiTexParameterfvEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *const GLfloat) {
    ctx.ext_with_unit("glMultiTexParameterfvEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameterfv(ctx, target, pname, params) }
    });
}

/// `glMultiTexParameterIivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameterIiv`.
pub unsafe fn glMultiTexParameterIivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *const GLint) {
    ctx.ext_with_unit("glMultiTexParameterIivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameterIiv(ctx, target, pname, params) }
    });
}

/// `glMultiTexParameterIuivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexParameterIuiv`.
pub unsafe fn glMultiTexParameterIuivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *const GLuint) {
    ctx.ext_with_unit("glMultiTexParameterIuivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexParameterIuiv(ctx, target, pname, params) }
    });
}

/// `glGetMultiTexParameterivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameteriv`.
pub unsafe fn glGetMultiTexParameterivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *mut GLint) {
    ctx.ext_with_unit("glGetMultiTexParameterivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameteriv(ctx, target, pname, params) }
    });
}

/// `glGetMultiTexParameterfvEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameterfv`.
pub unsafe fn glGetMultiTexParameterfvEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    ctx.ext_with_unit("glGetMultiTexParameterfvEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameterfv(ctx, target, pname, params) }
    });
}

/// `glGetMultiTexParameterIivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameterIiv`.
pub unsafe fn glGetMultiTexParameterIivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *mut GLint) {
    ctx.ext_with_unit("glGetMultiTexParameterIivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameterIiv(ctx, target, pname, params) }
    });
}

/// `glGetMultiTexParameterIuivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexParameterIuiv`.
pub unsafe fn glGetMultiTexParameterIuivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, pname: GLenum, params: *mut GLuint) {
    ctx.ext_with_unit("glGetMultiTexParameterIuivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexParameterIuiv(ctx, target, pname, params) }
    });
}

/// `glGetMultiTexLevelParameterivEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexLevelParameteriv`.
pub unsafe fn glGetMultiTexLevelParameterivEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, pname: GLenum, params: *mut GLint) {
    ctx.ext_with_unit("glGetMultiTexLevelParameterivEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexLevelParameteriv(ctx, target, level, pname, params) }
    });
}

/// `glGetMultiTexLevelParameterfvEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexLevelParameterfv`.
pub unsafe fn glGetMultiTexLevelParameterfvEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, pname: GLenum, params: *mut GLfloat) {
    ctx.ext_with_unit("glGetMultiTexLevelParameterfvEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexLevelParameterfv(ctx, target, level, pname, params) }
    });
}

/// `glMultiTexImage1DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexImage1D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glMultiTexImage1DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_unit("glMultiTexImage1DEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexImage1D(ctx, target, level, internalformat, width, border, format, type_, pixels) }
    });
}

/// `glMultiTexImage2DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexImage2D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glMultiTexImage2DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_unit("glMultiTexImage2DEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexImage2D(ctx, target, level, internalformat, width, height, border, format, type_, pixels) }
    });
}

/// `glMultiTexImage3DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexImage3D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glMultiTexImage3DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, border: GLint, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_unit("glMultiTexImage3DEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexImage3D(ctx, target, level, internalformat, width, height, depth, border, format, type_, pixels) }
    });
}

/// `glMultiTexSubImage1DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexSubImage1D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glMultiTexSubImage1DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_unit("glMultiTexSubImage1DEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexSubImage1D(ctx, target, level, xoffset, width, format, type_, pixels) }
    });
}

/// `glMultiTexSubImage2DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexSubImage2D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glMultiTexSubImage2DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_unit("glMultiTexSubImage2DEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexSubImage2D(ctx, target, level, xoffset, yoffset, width, height, format, type_, pixels) }
    });
}

/// `glMultiTexSubImage3DEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glTexSubImage3D`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glMultiTexSubImage3DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, pixels: *const c_void) {
    ctx.ext_with_unit("glMultiTexSubImage3DEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glTexSubImage3D(ctx, target, level, xoffset, yoffset, zoffset, width, height, depth, format, type_, pixels) }
    });
}

/// `glCopyMultiTexImage1DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyMultiTexImage1DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, border: GLint) {
    ctx.ext_with_unit("glCopyMultiTexImage1DEXT", texunit, |ctx| {
        glCopyTexImage1D(ctx, target, level, internalformat, x, y, width, border)
    });
}

/// `glCopyMultiTexImage2DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyMultiTexImage2DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, height: GLsizei, border: GLint) {
    ctx.ext_with_unit("glCopyMultiTexImage2DEXT", texunit, |ctx| {
        glCopyTexImage2D(ctx, target, level, internalformat, x, y, width, height, border)
    });
}

/// `glCopyMultiTexSubImage1DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyMultiTexSubImage1DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, xoffset: GLint, x: GLint, y: GLint, width: GLsizei) {
    ctx.ext_with_unit("glCopyMultiTexSubImage1DEXT", texunit, |ctx| {
        glCopyTexSubImage1D(ctx, target, level, xoffset, x, y, width)
    });
}

/// `glCopyMultiTexSubImage2DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyMultiTexSubImage2DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    ctx.ext_with_unit("glCopyMultiTexSubImage2DEXT", texunit, |ctx| {
        glCopyTexSubImage2D(ctx, target, level, xoffset, yoffset, x, y, width, height)
    });
}

/// `glCopyMultiTexSubImage3DEXT`.
#[allow(clippy::too_many_arguments)]
pub fn glCopyMultiTexSubImage3DEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    ctx.ext_with_unit("glCopyMultiTexSubImage3DEXT", texunit, |ctx| {
        glCopyTexSubImage3D(ctx, target, level, xoffset, yoffset, zoffset, x, y, width, height)
    });
}

/// `glGetMultiTexImageEXT`.
///
/// # Safety
/// The pointer argument is valid as for `glGetTexImage`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glGetMultiTexImageEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, level: GLint, format: GLenum, type_: GLenum, pixels: *mut c_void) {
    ctx.ext_with_unit("glGetMultiTexImageEXT", texunit, |ctx| {
        // SAFETY: forwarded contract.
        unsafe { glGetTexImage(ctx, target, level, format, type_, pixels) }
    });
}

/// `glMultiTexBufferEXT`.
pub fn glMultiTexBufferEXT(ctx: &mut Context, texunit: GLenum, target: GLenum, internalformat: GLenum, buffer: GLuint) {
    ctx.ext_with_unit("glMultiTexBufferEXT", texunit, |ctx| {
        glTexBuffer(ctx, target, internalformat, buffer)
    });
}

/// `glGenerateMultiTexMipmapEXT`.
pub fn glGenerateMultiTexMipmapEXT(ctx: &mut Context, texunit: GLenum, target: GLenum) {
    ctx.ext_with_unit("glGenerateMultiTexMipmapEXT", texunit, |ctx| {
        glGenerateMipmap(ctx, target)
    });
}

// -- renderbuffers and framebuffers

/// The renderbuffer a `*EXT` command names (a new one for an unused name); false after raising the error.
fn rb(ctx: &mut Context, cmd: &str, renderbuffer: GLuint) -> bool {
    let ok = ctx.ext_renderbuffer(renderbuffer);
    if !ok {
        ctx.error(GlError::invalid_operation(format!("{cmd}: {renderbuffer} is not a renderbuffer name")));
    }
    ok
}

/// `glNamedRenderbufferStorageEXT`.
pub fn glNamedRenderbufferStorageEXT(ctx: &mut Context, renderbuffer: GLuint, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    if rb(ctx, "glNamedRenderbufferStorageEXT", renderbuffer) {
        glNamedRenderbufferStorage(ctx, renderbuffer, internalformat, width, height);
    }
}

/// `glNamedRenderbufferStorageMultisampleEXT`.
pub fn glNamedRenderbufferStorageMultisampleEXT(ctx: &mut Context, renderbuffer: GLuint, samples: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei) {
    if rb(ctx, "glNamedRenderbufferStorageMultisampleEXT", renderbuffer) {
        glNamedRenderbufferStorageMultisample(ctx, renderbuffer, samples, internalformat, width, height);
    }
}

/// `glGetNamedRenderbufferParameterivEXT`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetNamedRenderbufferParameterivEXT(ctx: &mut Context, renderbuffer: GLuint, pname: GLenum, params: *mut GLint) {
    if rb(ctx, "glGetNamedRenderbufferParameterivEXT", renderbuffer) {
        // SAFETY: forwarded contract.
        unsafe { glGetNamedRenderbufferParameteriv(ctx, renderbuffer, pname, params) }
    }
}

/// `glCheckNamedFramebufferStatusEXT`.
pub fn glCheckNamedFramebufferStatusEXT(ctx: &mut Context, framebuffer: GLuint, target: GLenum) -> GLenum {
    ctx.ext_framebuffer(framebuffer);
    glCheckNamedFramebufferStatus(ctx, framebuffer, target)
}

/// `glNamedFramebufferTexture1DEXT`.
pub fn glNamedFramebufferTexture1DEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint) {
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferTexture1D(ctx, GL_DRAW_FRAMEBUFFER, attachment, textarget, texture, level));
}

/// `glNamedFramebufferTexture2DEXT`.
pub fn glNamedFramebufferTexture2DEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint) {
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferTexture2D(ctx, GL_DRAW_FRAMEBUFFER, attachment, textarget, texture, level));
}

/// `glNamedFramebufferTexture3DEXT`.
pub fn glNamedFramebufferTexture3DEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint, zoffset: GLint) {
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferTexture3D(ctx, GL_DRAW_FRAMEBUFFER, attachment, textarget, texture, level, zoffset));
}

/// `glNamedFramebufferTextureEXT`.
pub fn glNamedFramebufferTextureEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, texture: GLuint, level: GLint) {
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferTexture(ctx, GL_DRAW_FRAMEBUFFER, attachment, texture, level));
}

/// `glNamedFramebufferTextureLayerEXT`.
pub fn glNamedFramebufferTextureLayerEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, texture: GLuint, level: GLint, layer: GLint) {
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferTextureLayer(ctx, GL_DRAW_FRAMEBUFFER, attachment, texture, level, layer));
}

/// `glNamedFramebufferTextureFaceEXT` (ARB_geometry_shader4): a cube map face attached like `glFramebufferTexture2D`.
pub fn glNamedFramebufferTextureFaceEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, texture: GLuint, level: GLint, face: GLenum) {
    if !(GL_TEXTURE_CUBE_MAP_POSITIVE_X..=GL_TEXTURE_CUBE_MAP_NEGATIVE_Z).contains(&face) {
        return ctx.error(GlError::invalid_enum("glNamedFramebufferTextureFaceEXT: invalid face"));
    }
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferTexture2D(ctx, GL_DRAW_FRAMEBUFFER, attachment, face, texture, level));
}

/// `glNamedFramebufferRenderbufferEXT`.
pub fn glNamedFramebufferRenderbufferEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, renderbuffertarget: GLenum, renderbuffer: GLuint) {
    ctx.ext_with_framebuffer(framebuffer, |ctx| glFramebufferRenderbuffer(ctx, GL_DRAW_FRAMEBUFFER, attachment, renderbuffertarget, renderbuffer));
}

/// `glGetNamedFramebufferAttachmentParameterivEXT`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetNamedFramebufferAttachmentParameterivEXT(ctx: &mut Context, framebuffer: GLuint, attachment: GLenum, pname: GLenum, params: *mut GLint) {
    ctx.ext_framebuffer(framebuffer);
    // SAFETY: forwarded contract.
    unsafe { glGetNamedFramebufferAttachmentParameteriv(ctx, framebuffer, attachment, pname, params) }
}

/// `glGetFramebufferParameterivEXT`: framebuffer state queried like `glGetIntegerv` (`GL_DRAW_BUFFERi`,
/// `GL_READ_BUFFER`, ...) with `framebuffer` bound.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetFramebufferParameterivEXT(ctx: &mut Context, framebuffer: GLuint, pname: GLenum, params: *mut GLint) {
    match ctx.ext_with_framebuffer(framebuffer, |ctx| ctx.get(pname)) {
        Ok(v) => {
            if !params.is_null() {
                let mut out = [0i32; 1];
                v.write_i32(&mut out);
                // SAFETY: the caller guarantees room for one value.
                unsafe { params.write(out[0]) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// A framebuffer name no `glGenFramebuffers` returned is `GL_INVALID_VALUE` for the parameter commands.
fn fb_known(ctx: &mut Context, cmd: &str, framebuffer: GLuint) -> bool {
    let known = framebuffer == 0 || ctx.framebuffer_object_exists(framebuffer);
    if !known {
        ctx.error(GlError::invalid_value(format!("{cmd}: {framebuffer} is not a framebuffer name")));
    }
    known
}

/// `glNamedFramebufferParameteriEXT`.
pub fn glNamedFramebufferParameteriEXT(ctx: &mut Context, framebuffer: GLuint, pname: GLenum, param: GLint) {
    if fb_known(ctx, "glNamedFramebufferParameteriEXT", framebuffer) {
        ctx.ext_framebuffer(framebuffer);
        glNamedFramebufferParameteri(ctx, framebuffer, pname, param);
    }
}

/// `glGetNamedFramebufferParameterivEXT`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetNamedFramebufferParameterivEXT(ctx: &mut Context, framebuffer: GLuint, pname: GLenum, params: *mut GLint) {
    if fb_known(ctx, "glGetNamedFramebufferParameterivEXT", framebuffer) {
        ctx.ext_framebuffer(framebuffer);
        // SAFETY: forwarded contract.
        unsafe { glGetNamedFramebufferParameteriv(ctx, framebuffer, pname, params) }
    }
}
