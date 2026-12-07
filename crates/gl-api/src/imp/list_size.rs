//! Extents of the pointer arguments of commands compiled into display lists whose gl.xml `len` is `COMPSIZE(..)`
//! (or missing). `gen.mjs` calls `list_size::<glName>(ctx, <all arguments>, idx)` for every such pointer parameter
//! (`idx` = the parameter's position) of an implemented listable command; a command without such a function here
//! is not compiled into lists (`LIST_UNSIZED` in `gen/commands.rs`) and executes immediately during compilation.
//!
//! The functions run at compile time under the state of that moment (the unpack state, the bound buffers).
//! Functions in this file are not GL commands: `gen.mjs` does not treat them as implementations. Add a function
//! here for every newly implemented listable command with a `COMPSIZE` pointer (see the summary `gen.mjs` prints).
#![allow(non_snake_case, unused_variables, clippy::too_many_arguments)]

use std::ffi::c_void;

use gl_core::compat::display_lists::{list_name_size, texel_client_size};
use gl_core::enums::*;
use gl_core::types::*;
use gl_core::Context;

/// How much client memory a pointer argument covers.
pub enum ListSize {
    /// This many elements of the pointee type (bytes for `void`).
    Elems(usize),
    /// The pointer is a buffer offset (a pixel unpack / element array buffer is bound): kept as an integer.
    Keep,
}

/// An element array buffer is bound (draw indices are an offset).
pub fn element_bound(ctx: &Context) -> bool {
    ctx.bound_buffer_name(GL_ELEMENT_ARRAY_BUFFER) != 0
}

/// Bytes per index of a draw call (`GL_UNSIGNED_BYTE/SHORT/INT`), 0 for others.
pub fn index_size(type_: GLenum) -> usize {
    match type_ {
        GL_UNSIGNED_BYTE => 1,
        GL_UNSIGNED_SHORT => 2,
        GL_UNSIGNED_INT => 4,
        _ => 0,
    }
}

/// `count` as a length (negative: 0).
pub fn cnt(count: i32) -> usize {
    usize::try_from(count).unwrap_or(0)
}

/// Number of values of a texture / sampler parameter vector (`glTexParameter*v`, `glSamplerParameter*v`...).
pub fn tex_param_count(pname: GLenum) -> usize {
    match pname {
        GL_TEXTURE_BORDER_COLOR | GL_TEXTURE_SWIZZLE_RGBA => 4,
        _ => 1,
    }
}

/// `glDrawPixels`: the image under the unpack state of the moment (or the unpack buffer offset).
pub fn glDrawPixels(ctx: &Context, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

/// `glBitmap`: the bitmap under the unpack state of the moment (or the unpack buffer offset).
pub fn glBitmap(ctx: &Context, width: GLsizei, height: GLsizei, _xorig: GLfloat, _yorig: GLfloat, _xmove: GLfloat, _ymove: GLfloat, _bitmap: *const GLubyte, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, GL_COLOR_INDEX, GL_BITMAP, 2)
}

/// Image data of a client pixel upload (unpack state at compile time).
fn image(ctx: &Context, w: i32, h: i32, d: i32, format: GLenum, type_: GLenum, dims: u32) -> ListSize {
    if ctx.has_unpack_buffer() {
        ListSize::Keep
    } else {
        ListSize::Elems(ctx.unpack_image_size(w, h, d, format, type_, dims))
    }
}


pub fn glScissorArrayv(ctx: &Context, _first: GLuint, count: GLsizei, _v: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(cnt(count).saturating_mul(4))
}

pub fn glTexImage1D(ctx: &Context, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glTexImage2D(ctx: &Context, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, height: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glTexImage3D(ctx: &Context, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glTexSubImage1D(ctx: &Context, _target: GLenum, _level: GLint, _xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glTexSubImage2D(ctx: &Context, _target: GLenum, _level: GLint, _xoffset: GLint, _yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glTexSubImage3D(ctx: &Context, _target: GLenum, _level: GLint, _xoffset: GLint, _yoffset: GLint, _zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glTextureSubImage1D(ctx: &Context, _texture: GLuint, _level: GLint, _xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glTextureSubImage2D(ctx: &Context, _texture: GLuint, _level: GLint, _xoffset: GLint, _yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glTextureSubImage3D(ctx: &Context, _texture: GLuint, _level: GLint, _xoffset: GLint, _yoffset: GLint, _zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glClearTexImage(ctx: &Context, _texture: GLuint, _level: GLint, format: GLenum, type_: GLenum, _data: *const c_void, _idx: usize) -> ListSize {
    ListSize::Elems(texel_client_size(format, type_))
}

pub fn glClearTexSubImage(ctx: &Context, _texture: GLuint, _level: GLint, _xoffset: GLint, _yoffset: GLint, _zoffset: GLint, _width: GLsizei, _height: GLsizei, _depth: GLsizei, format: GLenum, type_: GLenum, _data: *const c_void, _idx: usize) -> ListSize {
    ListSize::Elems(texel_client_size(format, type_))
}

pub fn glTexParameteriv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTexParameterfv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTexParameterIiv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTexParameterIuiv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameteriv(ctx: &Context, _texture: GLuint, pname: GLenum, _param: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameterfv(ctx: &Context, _texture: GLuint, pname: GLenum, _param: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameterIiv(ctx: &Context, _texture: GLuint, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameterIuiv(ctx: &Context, _texture: GLuint, pname: GLenum, _params: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glSamplerParameteriv(ctx: &Context, _sampler: GLuint, pname: GLenum, _param: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glSamplerParameterfv(ctx: &Context, _sampler: GLuint, pname: GLenum, _param: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glSamplerParameterIiv(ctx: &Context, _sampler: GLuint, pname: GLenum, _param: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glSamplerParameterIuiv(ctx: &Context, _sampler: GLuint, pname: GLenum, _param: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glClearBufferfv(ctx: &Context, buffer: GLenum, _drawbuffer: GLint, _value: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(clear_value_count(buffer))
}

pub fn glClearBufferiv(ctx: &Context, buffer: GLenum, _drawbuffer: GLint, _value: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(clear_value_count(buffer))
}

pub fn glClearBufferuiv(ctx: &Context, buffer: GLenum, _drawbuffer: GLint, _value: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(clear_value_count(buffer))
}

pub fn glClearNamedFramebufferfv(ctx: &Context, _framebuffer: GLuint, buffer: GLenum, _drawbuffer: GLint, _value: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(clear_value_count(buffer))
}

pub fn glClearNamedFramebufferiv(ctx: &Context, _framebuffer: GLuint, buffer: GLenum, _drawbuffer: GLint, _value: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(clear_value_count(buffer))
}

pub fn glClearNamedFramebufferuiv(ctx: &Context, _framebuffer: GLuint, buffer: GLenum, _drawbuffer: GLint, _value: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(clear_value_count(buffer))
}

pub fn glTextureParameterivEXT(ctx: &Context, _texture: GLuint, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameterfvEXT(ctx: &Context, _texture: GLuint, _target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameterIivEXT(ctx: &Context, _texture: GLuint, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureParameterIuivEXT(ctx: &Context, _texture: GLuint, _target: GLenum, pname: GLenum, _params: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glTextureImage1DEXT(ctx: &Context, _texture: GLuint, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glTextureImage2DEXT(ctx: &Context, _texture: GLuint, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, height: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glTextureImage3DEXT(ctx: &Context, _texture: GLuint, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glTextureSubImage1DEXT(ctx: &Context, _texture: GLuint, _target: GLenum, _level: GLint, _xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glTextureSubImage2DEXT(ctx: &Context, _texture: GLuint, _target: GLenum, _level: GLint, _xoffset: GLint, _yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glTextureSubImage3DEXT(ctx: &Context, _texture: GLuint, _target: GLenum, _level: GLint, _xoffset: GLint, _yoffset: GLint, _zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glMultiTexParameterivEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glMultiTexParameterfvEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glMultiTexParameterIivEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glMultiTexParameterIuivEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, pname: GLenum, _params: *const GLuint, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glMultiTexImage1DEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glMultiTexImage2DEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, height: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glMultiTexImage3DEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, _level: GLint, _internalformat: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, _border: GLint, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glMultiTexSubImage1DEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, _level: GLint, _xoffset: GLint, width: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, 1, 1, format, type_, 1)
}

pub fn glMultiTexSubImage2DEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, _level: GLint, _xoffset: GLint, _yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, format, type_, 2)
}

pub fn glMultiTexSubImage3DEXT(ctx: &Context, _texunit: GLenum, _target: GLenum, _level: GLint, _xoffset: GLint, _yoffset: GLint, _zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, _pixels: *const c_void, _idx: usize) -> ListSize {
    image(ctx, width, height, depth, format, type_, 3)
}

pub fn glCallLists(ctx: &Context, n: GLsizei, type_: GLenum, _lists: *const c_void, _idx: usize) -> ListSize {
    ListSize::Elems(cnt(n).saturating_mul(list_name_size(type_)))
}

/// Number of values of a glClearBuffer*v / glClearNamedFramebuffer*v array.
fn clear_value_count(buffer: GLenum) -> usize {
    if buffer == GL_COLOR { 4 } else { 1 }
}

// -- phase-4 state commands (viewport / depth range arrays, window rectangles, point and patch parameters)

pub fn glViewportArrayv(ctx: &Context, _first: GLuint, count: GLsizei, _v: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(cnt(count).saturating_mul(4))
}

pub fn glDepthRangeArrayv(ctx: &Context, _first: GLuint, count: GLsizei, _v: *const GLdouble, _idx: usize) -> ListSize {
    ListSize::Elems(cnt(count).saturating_mul(2))
}

pub fn glDepthRangeArrayfvOES(ctx: &Context, _first: GLuint, count: GLsizei, _v: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(cnt(count).saturating_mul(2))
}

pub fn glWindowRectanglesEXT(ctx: &Context, _mode: GLenum, count: GLsizei, _b: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(cnt(count).saturating_mul(4))
}

/// Values of a `glPointParameter*v` pname (the distance attenuation has 3).
fn point_param_count(pname: GLenum) -> usize {
    if pname == GL_POINT_DISTANCE_ATTENUATION {
        3
    } else {
        1
    }
}

pub fn glPointParameterfv(ctx: &Context, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::point_param_count(ctx.is_compat_profile(), pname))
}

pub fn glPointParameteriv(ctx: &Context, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::point_param_count(ctx.is_compat_profile(), pname))
}

pub fn glPatchParameterfv(ctx: &Context, pname: GLenum, _values: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(if pname == GL_PATCH_DEFAULT_INNER_LEVEL { 2 } else { 4 })
}

/// `glPolygonStipple`: the 32x32 bitmap under the unpack state of the moment (or the unpack buffer offset).
pub fn glPolygonStipple(ctx: &Context, _mask: *const GLubyte, _idx: usize) -> ListSize {
    if ctx.has_unpack_buffer() {
        ListSize::Keep
    } else {
        ListSize::Elems(ctx.polygon_stipple_bytes(false))
    }
}

/// Values of a `glPixelMap*` call: kept as an offset when a pixel unpack buffer is bound.
fn pixel_map(ctx: &Context, mapsize: GLsizei) -> ListSize {
    if ctx.has_unpack_buffer() {
        ListSize::Keep
    } else {
        ListSize::Elems(cnt(mapsize).min(gl_core::compat::pixel_transfer::MAX_PIXEL_MAP_TABLE))
    }
}

pub fn glPixelMapfv(ctx: &Context, _map: GLenum, mapsize: GLsizei, _values: *const GLfloat, _idx: usize) -> ListSize {
    pixel_map(ctx, mapsize)
}

pub fn glPixelMapuiv(ctx: &Context, _map: GLenum, mapsize: GLsizei, _values: *const GLuint, _idx: usize) -> ListSize {
    pixel_map(ctx, mapsize)
}

pub fn glPixelMapusv(ctx: &Context, _map: GLenum, mapsize: GLsizei, _values: *const GLushort, _idx: usize) -> ListSize {
    pixel_map(ctx, mapsize)
}

// -- fixed-function state (compat_ff.rs)

pub fn glLightfv(ctx: &Context, _light: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::light_param_count(pname))
}

pub fn glLightiv(ctx: &Context, _light: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::light_param_count(pname))
}

pub fn glLightModelfv(ctx: &Context, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::light_model_param_count(pname))
}

pub fn glLightModeliv(ctx: &Context, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::light_model_param_count(pname))
}

pub fn glMaterialfv(ctx: &Context, _face: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::material_param_count(pname))
}

pub fn glMaterialiv(ctx: &Context, _face: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::material_param_count(pname))
}

pub fn glTexEnvfv(ctx: &Context, target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_env_param_count(target, pname))
}

pub fn glTexEnviv(ctx: &Context, target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_env_param_count(target, pname))
}

pub fn glTexGendv(ctx: &Context, _coord: GLenum, pname: GLenum, _params: *const GLdouble, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glTexGenfv(ctx: &Context, _coord: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glTexGeniv(ctx: &Context, _coord: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glFogfv(ctx: &Context, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::fog_param_count(pname))
}

pub fn glFogiv(ctx: &Context, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::fog_param_count(pname))
}

pub fn glMultiTexEnvfvEXT(ctx: &Context, _texunit: GLenum, target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_env_param_count(target, pname))
}

pub fn glMultiTexEnvivEXT(ctx: &Context, _texunit: GLenum, target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_env_param_count(target, pname))
}

pub fn glMultiTexGendvEXT(ctx: &Context, _texunit: GLenum, _coord: GLenum, pname: GLenum, _params: *const GLdouble, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glMultiTexGenfvEXT(ctx: &Context, _texunit: GLenum, _coord: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glMultiTexGenivEXT(ctx: &Context, _texunit: GLenum, _coord: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glTexBumpParameterfvATI(ctx: &Context, _pname: GLenum, _param: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(4)
}

pub fn glTexBumpParameterivATI(ctx: &Context, _pname: GLenum, _param: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(4)
}

// -- the imaging subset (GL_ARB_imaging): images of the tables and filters, parameter vectors.

/// Image data of an imaging image (unpack state at compile time).
fn imaging_image(ctx: &Context, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum) -> ListSize {
    if ctx.has_unpack_buffer() {
        ListSize::Keep
    } else {
        ListSize::Elems(ctx.imaging_unpack_bytes(width, height, format, type_))
    }
}

pub fn glColorTable(ctx: &Context, _target: GLenum, _internalformat: GLenum, width: GLsizei, format: GLenum, type_: GLenum, _table: *const c_void, _idx: usize) -> ListSize {
    imaging_image(ctx, width, 1, format, type_)
}

pub fn glColorSubTable(ctx: &Context, _target: GLenum, _start: GLsizei, count: GLsizei, format: GLenum, type_: GLenum, _data: *const c_void, _idx: usize) -> ListSize {
    imaging_image(ctx, count, 1, format, type_)
}

pub fn glConvolutionFilter1D(ctx: &Context, _target: GLenum, _internalformat: GLenum, width: GLsizei, format: GLenum, type_: GLenum, _image: *const c_void, _idx: usize) -> ListSize {
    imaging_image(ctx, width, 1, format, type_)
}

pub fn glConvolutionFilter2D(ctx: &Context, _target: GLenum, _internalformat: GLenum, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _image: *const c_void, _idx: usize) -> ListSize {
    imaging_image(ctx, width, height, format, type_)
}

/// The row (parameter 6) and the column (parameter 7) of `glSeparableFilter2D`.
pub fn glSeparableFilter2D(ctx: &Context, _target: GLenum, _internalformat: GLenum, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, _row: *const c_void, _column: *const c_void, idx: usize) -> ListSize {
    imaging_image(ctx, if idx == 6 { width } else { height }, 1, format, type_)
}

pub fn glColorTableParameterfv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(Context::color_table_parameter_count(pname))
}

pub fn glColorTableParameteriv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(Context::color_table_parameter_count(pname))
}

pub fn glConvolutionParameterfv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(Context::convolution_parameter_count(pname))
}

pub fn glConvolutionParameteriv(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLint, _idx: usize) -> ListSize {
    ListSize::Elems(Context::convolution_parameter_count(pname))
}

// -- phase-4 draws with client indices (an element array buffer bound: the pointer is an offset)

fn draw_indices(ctx: &Context, count: GLsizei, ty: GLenum) -> ListSize {
    if element_bound(ctx) {
        ListSize::Keep
    } else {
        ListSize::Elems(cnt(count).saturating_mul(index_size(ty)))
    }
}

pub fn glDrawElements(ctx: &Context, _mode: GLenum, count: GLsizei, ty: GLenum, _indices: *const c_void, _idx: usize) -> ListSize {
    draw_indices(ctx, count, ty)
}

pub fn glDrawRangeElements(ctx: &Context, _mode: GLenum, _start: GLuint, _end: GLuint, count: GLsizei, ty: GLenum, _indices: *const c_void, _idx: usize) -> ListSize {
    draw_indices(ctx, count, ty)
}

pub fn glDrawRangeElementsBaseVertex(ctx: &Context, _mode: GLenum, _start: GLuint, _end: GLuint, count: GLsizei, ty: GLenum, _indices: *const c_void, _basevertex: GLint, _idx: usize) -> ListSize {
    draw_indices(ctx, count, ty)
}

// -- Evaluators (compat_eval.rs): the control points of a map are read from `stride`-spaced groups.

pub fn glMap1f(ctx: &Context, target: GLenum, _u1: GLfloat, _u2: GLfloat, stride: GLint, order: GLint, _points: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(ctx.map1_read_len(target, stride, order))
}

pub fn glMap1d(ctx: &Context, target: GLenum, _u1: GLdouble, _u2: GLdouble, stride: GLint, order: GLint, _points: *const GLdouble, _idx: usize) -> ListSize {
    ListSize::Elems(ctx.map1_read_len(target, stride, order))
}

pub fn glMap2f(ctx: &Context, target: GLenum, _u1: GLfloat, _u2: GLfloat, ustride: GLint, uorder: GLint, _v1: GLfloat, _v2: GLfloat, vstride: GLint, vorder: GLint, _points: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(ctx.map2_read_len(target, ustride, uorder, vstride, vorder))
}

pub fn glMap2d(ctx: &Context, target: GLenum, _u1: GLdouble, _u2: GLdouble, ustride: GLint, uorder: GLint, _v1: GLdouble, _v2: GLdouble, vstride: GLint, vorder: GLint, _points: *const GLdouble, _idx: usize) -> ListSize {
    ListSize::Elems(ctx.map2_read_len(target, ustride, uorder, vstride, vorder))
}

pub fn glMap1xOES(ctx: &Context, target: GLenum, _u1: GLfixed, _u2: GLfixed, stride: GLint, order: GLint, _points: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(ctx.map1_read_len(target, stride, order))
}

pub fn glFramebufferSampleLocationsfvARB(_ctx: &Context, _target: GLenum, _start: GLuint, count: GLsizei, _v: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(2 * count.clamp(0, 32) as usize)
}

pub fn glNamedFramebufferSampleLocationsfvARB(_ctx: &Context, _framebuffer: GLuint, _start: GLuint, count: GLsizei, _v: *const GLfloat, _idx: usize) -> ListSize {
    ListSize::Elems(2 * count.clamp(0, 32) as usize)
}

pub fn glMap2xOES(ctx: &Context, target: GLenum, _u1: GLfixed, _u2: GLfixed, ustride: GLint, uorder: GLint, _v1: GLfixed, _v2: GLfixed, vstride: GLint, vorder: GLint, _points: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(ctx.map2_read_len(target, ustride, uorder, vstride, vorder))
}

// -- instanced / base-vertex element draws (phase 4) and bindless 64-bit attributes

pub fn glDrawElementsBaseVertex(ctx: &Context, _mode: GLenum, count: GLsizei, ty: GLenum, _indices: *const c_void, _basevertex: GLint, _idx: usize) -> ListSize {
    draw_indices(ctx, count, ty)
}

pub fn glDrawElementsInstanced(ctx: &Context, _mode: GLenum, count: GLsizei, ty: GLenum, _indices: *const c_void, _instancecount: GLsizei, _idx: usize) -> ListSize {
    draw_indices(ctx, count, ty)
}

pub fn glDrawElementsInstancedBaseVertex(ctx: &Context, _mode: GLenum, count: GLsizei, ty: GLenum, _indices: *const c_void, _instancecount: GLsizei, _basevertex: GLint, _idx: usize) -> ListSize {
    draw_indices(ctx, count, ty)
}

pub fn glVertexAttribL1ui64vARB(ctx: &Context, _index: GLuint, _v: *const GLuint64, _idx: usize) -> ListSize {
    ListSize::Elems(1)
}


// -- glMultiDrawElements in display lists: the index arrays of the pointer array are copied

/// The index data of a captured `glMultiDrawElements*` call: copies of the client index arrays, or (an element
/// array buffer bound) the offsets the pointers hold.
pub struct MultiIdx {
    chunks: Vec<Vec<u8>>,
    offsets: Vec<usize>,
    buffer: bool,
}

impl MultiIdx {
    /// # Safety
    /// `count` points to `drawcount` sizes and `indices` to `drawcount` pointers, each to `count[i]` indices of
    /// `ty` unless an element array buffer is bound.
    pub unsafe fn capture(ctx: &Context, count: *const GLsizei, ty: GLenum, indices: *const *const c_void, drawcount: GLsizei) -> Option<MultiIdx> {
        let n = cnt(drawcount);
        let mut m = MultiIdx { chunks: Vec::new(), offsets: Vec::new(), buffer: element_bound(ctx) };
        if n == 0 {
            return Some(m);
        }
        if count.is_null() || indices.is_null() {
            return None;
        }
        for i in 0..n {
            // SAFETY: the caller guarantees `drawcount` entries.
            let (c, p) = unsafe { (*count.add(i), *indices.add(i)) };
            if m.buffer {
                m.offsets.push(p as usize);
            } else {
                let len = cnt(c).saturating_mul(index_size(ty));
                // SAFETY: the caller guarantees `count[i]` indices at `indices[i]`.
                let bytes = if p.is_null() || len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) }.to_vec() };
                m.chunks.push(bytes);
            }
        }
        Some(m)
    }

    /// The pointer array to replay the call with (valid while `self` lives).
    pub fn pointers(&self) -> Vec<*const c_void> {
        if self.buffer {
            self.offsets.iter().map(|&o| o as *const c_void).collect()
        } else {
            self.chunks.iter().map(|c| if c.is_empty() { std::ptr::null() } else { c.as_ptr().cast::<c_void>() }).collect()
        }
    }
}

// -- OES_fixed_point: the fixed-point vector forms are sized like the float ones

pub fn glFogxvOES(ctx: &Context, pname: GLenum, _param: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(if pname == GL_FOG_MODE { 1 } else { gl_core::compat::fog_param_count(pname) })
}

pub fn glLightModelxvOES(ctx: &Context, pname: GLenum, _param: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::light_model_param_count(pname))
}

pub fn glLightxvOES(ctx: &Context, _light: GLenum, pname: GLenum, _params: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::light_param_count(pname))
}

pub fn glMaterialxvOES(ctx: &Context, _face: GLenum, pname: GLenum, _param: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::material_param_count(pname))
}

pub fn glPointParameterxvOES(ctx: &Context, pname: GLenum, _params: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::point_param_count(ctx.is_compat_profile(), pname))
}

pub fn glTexEnvxvOES(ctx: &Context, target: GLenum, pname: GLenum, _params: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_env_param_count(target, pname))
}

pub fn glTexGenxvOES(ctx: &Context, _coord: GLenum, pname: GLenum, _params: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(gl_core::compat::tex_gen_param_count(pname))
}

pub fn glTexParameterxvOES(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(tex_param_count(pname))
}

pub fn glConvolutionParameterxvOES(ctx: &Context, _target: GLenum, pname: GLenum, _params: *const GLfixed, _idx: usize) -> ListSize {
    ListSize::Elems(Context::convolution_parameter_count(pname))
}

/// `glBitmapxOES`: the bitmap under the unpack state of the moment (or the unpack buffer offset).
pub fn glBitmapxOES(ctx: &Context, width: GLsizei, height: GLsizei, _xorig: GLfixed, _yorig: GLfixed, _xmove: GLfixed, _ymove: GLfixed, _bitmap: *const GLubyte, _idx: usize) -> ListSize {
    image(ctx, width, height, 1, GL_COLOR_INDEX, GL_BITMAP, 2)
}

/// `glCombinerParameterfvNV` / `glCombinerParameterivNV`: `pname` is `CONSTANT_COLOR0_NV` or `CONSTANT_COLOR1_NV`,
/// and `params` is a group of four values (NV_register_combiners2.txt, the `params` description).
pub fn glCombinerParameterfvNV(ctx: &Context, pname: GLenum, params: *const GLfloat, idx: usize) -> ListSize {
    ListSize::Elems(4)
}

/// See `glCombinerParameterfvNV`.
pub fn glCombinerParameterivNV(ctx: &Context, pname: GLenum, params: *const GLint, idx: usize) -> ListSize {
    ListSize::Elems(4)
}

/// `glCombinerStageParameterfvNV`: four values (NV_register_combiners2.txt, the `params` description).
pub fn glCombinerStageParameterfvNV(ctx: &Context, stage: GLenum, pname: GLenum, params: *const GLfloat, idx: usize) -> ListSize {
    ListSize::Elems(4)
}

/// `glDeformationMap3dSGIX`: the control points the orders and strides address (`imp::ext_sgix_ffd`).
pub fn glDeformationMap3dSGIX(ctx: &Context, target: GLenum, u1: GLdouble, u2: GLdouble, ustride: GLint, uorder: GLint, v1: GLdouble, v2: GLdouble, vstride: GLint, vorder: GLint, w1: GLdouble, w2: GLdouble, wstride: GLint, worder: GLint, points: *const GLdouble, idx: usize) -> ListSize {
    ListSize::Elems(super::ext_sgix_ffd::points_needed([ustride, vstride, wstride], [uorder, vorder, worder]).unwrap_or(0))
}

/// `glDeformationMap3fSGIX`: see `glDeformationMap3dSGIX`.
pub fn glDeformationMap3fSGIX(ctx: &Context, target: GLenum, u1: GLfloat, u2: GLfloat, ustride: GLint, uorder: GLint, v1: GLfloat, v2: GLfloat, vstride: GLint, vorder: GLint, w1: GLfloat, w2: GLfloat, wstride: GLint, worder: GLint, points: *const GLfloat, idx: usize) -> ListSize {
    ListSize::Elems(super::ext_sgix_ffd::points_needed([ustride, vstride, wstride], [uorder, vorder, worder]).unwrap_or(0))
}

/// `glImageTransformParameterfvHP` / `glImageTransformParameterivHP`: one value for every `pname`.
pub fn glImageTransformParameterfvHP(ctx: &Context, target: GLenum, pname: GLenum, params: *const GLfloat, idx: usize) -> ListSize {
    ListSize::Elems(1)
}

/// See `glImageTransformParameterfvHP`.
pub fn glImageTransformParameterivHP(ctx: &Context, target: GLenum, pname: GLenum, params: *const GLint, idx: usize) -> ListSize {
    ListSize::Elems(1)
}

/// The `mode` array of `glMultiModeDrawArraysIBM` / `glMultiModeDrawElementsIBM`: `primcount` values, `modestride`
/// bytes apart (IBM_multimode_draw_arrays.txt:66-68: a stride of 0 is one mode for all primitives, so one value). The
/// last value starts at `(primcount - 1) * modestride` and takes one `GLenum`; the extent is that many bytes in
/// `GLenum` units, as `imp::ext_legacy_objects::mode_at` reads them.
fn mode_extent(primcount: GLsizei, modestride: GLint) -> ListSize {
    let n = cnt(primcount);
    if n == 0 {
        return ListSize::Elems(0);
    }
    let size = std::mem::size_of::<GLenum>();
    let step = usize::try_from(modestride).unwrap_or(0);
    ListSize::Elems(((n - 1) * step + size).div_ceil(size))
}

/// `glMultiModeDrawArraysIBM`: `mode` is strided, `first` and `count` hold `primcount` values.
pub fn glMultiModeDrawArraysIBM(ctx: &Context, mode: *const GLenum, first: *const GLint, count: *const GLsizei, primcount: GLsizei, modestride: GLint, idx: usize) -> ListSize {
    match idx {
        0 => mode_extent(primcount, modestride),
        _ => ListSize::Elems(cnt(primcount)),
    }
}

/// `glMultiModeDrawElementsIBM`: `mode` is strided, `count` holds `primcount` values (`indices` is copied by the
/// multi-draw path of `gen.mjs`, not through this function).
pub fn glMultiModeDrawElementsIBM(ctx: &Context, mode: *const GLenum, count: *const GLsizei, ty: GLenum, indices: *const *const c_void, primcount: GLsizei, modestride: GLint, idx: usize) -> ListSize {
    match idx {
        0 => mode_extent(primcount, modestride),
        _ => ListSize::Elems(cnt(primcount)),
    }
}

/// `glReplacementCodeubvSUN` / `glReplacementCodeusvSUN` / `glReplacementCodeuivSUN`: one code (gl.xml `COMPSIZE()`).
pub fn glReplacementCodeubvSUN(ctx: &Context, code: *const GLubyte, idx: usize) -> ListSize {
    ListSize::Elems(1)
}

/// See `glReplacementCodeubvSUN`.
pub fn glReplacementCodeusvSUN(ctx: &Context, code: *const GLushort, idx: usize) -> ListSize {
    ListSize::Elems(1)
}

/// See `glReplacementCodeubvSUN`.
pub fn glReplacementCodeuivSUN(ctx: &Context, code: *const GLuint, idx: usize) -> ListSize {
    ListSize::Elems(1)
}

/// `glSpriteParameterfvSGIX` / `glSpriteParameterivSGIX`: one value for `GL_SPRITE_MODE_SGIX`, three otherwise
/// (`imp::ext_sgix_sprite`).
pub fn glSpriteParameterfvSGIX(ctx: &Context, pname: GLenum, params: *const GLfloat, idx: usize) -> ListSize {
    ListSize::Elems(if pname == GL_SPRITE_MODE_SGIX { 1 } else { 3 })
}

/// See `glSpriteParameterfvSGIX`.
pub fn glSpriteParameterivSGIX(ctx: &Context, pname: GLenum, params: *const GLint, idx: usize) -> ListSize {
    ListSize::Elems(if pname == GL_SPRITE_MODE_SGIX { 1 } else { 3 })
}

/// The number of values of a `GL_SURFACE_COMPRESSION_EXT` attribute list: key/value pairs up to the `GL_NONE` key
/// (included), 0 for a null list.
///
/// # Safety
/// `list` is null or a list terminated by `GL_NONE` (as `glTexStorageAttribs*DEXT` requires).
unsafe fn attrib_list_len(list: *const GLint) -> usize {
    if list.is_null() {
        return 0;
    }
    let mut i = 0;
    // SAFETY: the list is terminated by GL_NONE by the contract, and each pair is read whole.
    while unsafe { *list.add(i) } != 0 {
        i += 2;
    }
    i + 1
}

/// `glTexStorageAttribs2DEXT`: the compression attribute list.
pub fn glTexStorageAttribs2DEXT(ctx: &Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, attrib_list: *const GLint, idx: usize) -> ListSize {
    // SAFETY: forwarded contract of the command.
    ListSize::Elems(unsafe { attrib_list_len(attrib_list) })
}

/// `glTexStorageAttribs3DEXT`: the compression attribute list.
pub fn glTexStorageAttribs3DEXT(ctx: &Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, attrib_list: *const GLint, idx: usize) -> ListSize {
    // SAFETY: forwarded contract of the command.
    ListSize::Elems(unsafe { attrib_list_len(attrib_list) })
}
