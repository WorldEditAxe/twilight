//! Framebuffer, draw and ES vendor extensions that are thin entry points over the engine: EXT_framebuffer_blit_layers.

use std::ffi::c_void;

use gl_core::types::*;
use gl_core::Context;

fn done(ctx: &mut Context, r: gl_core::GlResult<()>) {
    ctx.record(r);
}

/// The `numsamples` locations at `values` (`2 * numsamples` floats), `None` for a null pointer.
///
/// # Safety
/// `values` is null or points to `2 * numsamples` floats.
unsafe fn sample_values<'a>(numsamples: GLuint, values: *const GLfloat) -> Option<&'a [f32]> {
    if values.is_null() {
        return None;
    }
    // SAFETY: `2 * numsamples` floats by the contract.
    Some(unsafe { std::slice::from_raw_parts(values, 2 * numsamples as usize) })
}

/// `glFramebufferSamplePositionsfvAMD` (AMD_framebuffer_sample_positions).
///
/// # Safety
/// `values` is null or points to `2 * numsamples` floats.
pub unsafe fn glFramebufferSamplePositionsfvAMD(ctx: &mut Context, target: GLenum, numsamples: GLuint, pixelindex: GLuint, values: *const GLfloat) {
    if numsamples > gl_core::sample_locations::TABLE_SIZE {
        return ctx.error(gl_core::GlError::invalid_value("glFramebufferSamplePositionsfvAMD: numsamples is greater than SAMPLES"));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { sample_values(numsamples, values) };
    let r = ctx.framebuffer_sample_positions_amd(target, numsamples, pixelindex, v);
    done(ctx, r);
}

/// `glNamedFramebufferSamplePositionsfvAMD` (AMD_framebuffer_sample_positions).
///
/// # Safety
/// `values` is null or points to `2 * numsamples` floats.
pub unsafe fn glNamedFramebufferSamplePositionsfvAMD(ctx: &mut Context, framebuffer: GLuint, numsamples: GLuint, pixelindex: GLuint, values: *const GLfloat) {
    if numsamples > gl_core::sample_locations::TABLE_SIZE {
        return ctx.error(gl_core::GlError::invalid_value("glNamedFramebufferSamplePositionsfvAMD: numsamples is greater than SAMPLES"));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { sample_values(numsamples, values) };
    let r = ctx.named_framebuffer_sample_positions_amd(framebuffer, numsamples, pixelindex, v);
    done(ctx, r);
}

/// Writes the first `size` bytes' worth of `values` to `out`.
///
/// # Safety
/// `out` is null or points to `size` bytes.
unsafe fn write_floats(ctx: &mut Context, r: gl_core::GlResult<Vec<f32>>, size: GLsizei, out: *mut GLfloat) {
    if size < 0 {
        return ctx.error(gl_core::GlError::invalid_value("size is negative"));
    }
    match r {
        Ok(v) if !out.is_null() => {
            let n = v.len().min(size as usize / 4);
            // SAFETY: room for `size` bytes by the contract.
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, n) };
        }
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// `glGetFramebufferParameterfvAMD` (AMD_framebuffer_sample_positions).
///
/// # Safety
/// `values` is null or points to `size` bytes.
pub unsafe fn glGetFramebufferParameterfvAMD(ctx: &mut Context, target: GLenum, pname: GLenum, numsamples: GLuint, pixelindex: GLuint, size: GLsizei, values: *mut GLfloat) {
    let r = ctx.framebuffer_sample_positions_amd_of_target(target, pname, numsamples, pixelindex);
    // SAFETY: forwarded contract.
    unsafe { write_floats(ctx, r, size, values) };
}

/// `glGetNamedFramebufferParameterfvAMD` (AMD_framebuffer_sample_positions).
///
/// # Safety
/// `values` is null or points to `size` bytes.
pub unsafe fn glGetNamedFramebufferParameterfvAMD(ctx: &mut Context, framebuffer: GLuint, pname: GLenum, numsamples: GLuint, pixelindex: GLuint, size: GLsizei, values: *mut GLfloat) {
    let r = ctx.framebuffer_sample_positions_amd_of_name(framebuffer, pname, numsamples, pixelindex);
    // SAFETY: forwarded contract.
    unsafe { write_floats(ctx, r, size, values) };
}

/// `glSetMultisamplefvAMD` (AMD_sample_positions).
///
/// # Safety
/// `val` is null or points to two floats.
pub unsafe fn glSetMultisamplefvAMD(ctx: &mut Context, pname: GLenum, index: GLuint, val: *const GLfloat) {
    // SAFETY: two floats by the contract.
    let v = (!val.is_null()).then(|| unsafe { [val.read(), val.add(1).read()] });
    let r = ctx.set_multisample_amd(pname, index, v);
    done(ctx, r);
}

/// `glBlitFramebufferLayerEXT` (EXT_framebuffer_blit_layers).
#[allow(clippy::too_many_arguments)]
pub fn glBlitFramebufferLayerEXT(
    ctx: &mut Context,
    src_x0: GLint,
    src_y0: GLint,
    src_x1: GLint,
    src_y1: GLint,
    src_layer: GLint,
    dst_x0: GLint,
    dst_y0: GLint,
    dst_x1: GLint,
    dst_y1: GLint,
    dst_layer: GLint,
    mask: GLbitfield,
    filter: GLenum,
) {
    let r = ctx.blit_framebuffer_layer([src_x0, src_y0, src_x1, src_y1], [dst_x0, dst_y0, dst_x1, dst_y1], mask, filter, src_layer, dst_layer);
    done(ctx, r);
}

/// `glBlitFramebufferLayersEXT` (EXT_framebuffer_blit_layers).
#[allow(clippy::too_many_arguments)]
pub fn glBlitFramebufferLayersEXT(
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
    let r = ctx.blit_framebuffer_layers([src_x0, src_y0, src_x1, src_y1], [dst_x0, dst_y0, dst_x1, dst_y1], mask, filter);
    done(ctx, r);
}

/// `glDrawTextureNV` (NV_draw_texture).
#[allow(clippy::too_many_arguments)]
pub fn glDrawTextureNV(ctx: &mut Context, texture: GLuint, sampler: GLuint, x0: GLfloat, y0: GLfloat, x1: GLfloat, y1: GLfloat, z: GLfloat, s0: GLfloat, t0: GLfloat, s1: GLfloat, t1: GLfloat) {
    let r = ctx.draw_texture_nv(texture, sampler, x0, y0, x1, y1, z, s0, t0, s1, t1);
    done(ctx, r);
}

/// `glBlendParameteriNV` (NV_blend_equation_advanced).
pub fn glBlendParameteriNV(ctx: &mut Context, pname: GLenum, value: GLint) {
    let r = ctx.blend_parameteri(pname, value);
    done(ctx, r);
}

/// Writes the first `max` of `names` to `out` and their count to `num` (each only when non-null).
///
/// # Safety
/// `out` is null or points to `max` values; `num` is null or points to one value.
unsafe fn write_names(names: Vec<u32>, max: GLint, out: *mut GLuint, num: *mut GLint) {
    let n = names.len().min(max.max(0) as usize);
    if !out.is_null() {
        // SAFETY: room for `max` values by the contract.
        unsafe { std::ptr::copy_nonoverlapping(names.as_ptr(), out, n) };
    }
    if !num.is_null() {
        // SAFETY: one value by the contract.
        unsafe { num.write(n as GLint) };
    }
}

/// `glExtGetTexturesQCOM` (QCOM_extended_get).
///
/// # Safety
/// `textures` is null or points to `max_textures` values; `num_textures` is null or points to one value.
pub unsafe fn glExtGetTexturesQCOM(ctx: &mut Context, textures: *mut GLuint, max_textures: GLint, num_textures: *mut GLint) {
    let names = ctx.ext_texture_names();
    // SAFETY: forwarded contract.
    unsafe { write_names(names, max_textures, textures, num_textures) };
}

/// `glExtGetBuffersQCOM` (QCOM_extended_get).
///
/// # Safety
/// `buffers` is null or points to `max_buffers` values; `num_buffers` is null or points to one value.
pub unsafe fn glExtGetBuffersQCOM(ctx: &mut Context, buffers: *mut GLuint, max_buffers: GLint, num_buffers: *mut GLint) {
    let names = ctx.ext_buffer_names();
    // SAFETY: forwarded contract.
    unsafe { write_names(names, max_buffers, buffers, num_buffers) };
}

/// `glExtGetRenderbuffersQCOM` (QCOM_extended_get).
///
/// # Safety
/// `renderbuffers` is null or points to `max_renderbuffers` values; `num_renderbuffers` is null or points to one value.
pub unsafe fn glExtGetRenderbuffersQCOM(ctx: &mut Context, renderbuffers: *mut GLuint, max_renderbuffers: GLint, num_renderbuffers: *mut GLint) {
    let names = ctx.ext_renderbuffer_names();
    // SAFETY: forwarded contract.
    unsafe { write_names(names, max_renderbuffers, renderbuffers, num_renderbuffers) };
}

/// `glExtGetFramebuffersQCOM` (QCOM_extended_get).
///
/// # Safety
/// `framebuffers` is null or points to `max_framebuffers` values; `num_framebuffers` is null or points to one value.
pub unsafe fn glExtGetFramebuffersQCOM(ctx: &mut Context, framebuffers: *mut GLuint, max_framebuffers: GLint, num_framebuffers: *mut GLint) {
    let names = ctx.ext_framebuffer_names();
    // SAFETY: forwarded contract.
    unsafe { write_names(names, max_framebuffers, framebuffers, num_framebuffers) };
}

/// `glExtGetShadersQCOM` (QCOM_extended_get2).
///
/// # Safety
/// `shaders` is null or points to `max_shaders` values; `num_shaders` is null or points to one value.
pub unsafe fn glExtGetShadersQCOM(ctx: &mut Context, shaders: *mut GLuint, max_shaders: GLint, num_shaders: *mut GLint) {
    let names = ctx.ext_object_names(false);
    // SAFETY: forwarded contract.
    unsafe { write_names(names, max_shaders, shaders, num_shaders) };
}

/// `glExtGetProgramsQCOM` (QCOM_extended_get2).
///
/// # Safety
/// `programs` is null or points to `max_programs` values; `num_programs` is null or points to one value.
pub unsafe fn glExtGetProgramsQCOM(ctx: &mut Context, programs: *mut GLuint, max_programs: GLint, num_programs: *mut GLint) {
    let names = ctx.ext_object_names(true);
    // SAFETY: forwarded contract.
    unsafe { write_names(names, max_programs, programs, num_programs) };
}

/// `glExtIsProgramBinaryQCOM` (QCOM_extended_get2).
pub fn glExtIsProgramBinaryQCOM(ctx: &mut Context, program: GLuint) -> GLboolean {
    match ctx.ext_is_program_binary(program) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// `glExtGetProgramBinarySourceQCOM` (QCOM_extended_get2). The spec gives no size for `source`: the source and its
/// terminating NUL are written to it, and `length` gets the source length (both only when non-null).
///
/// # Safety
/// `source` is null or room for the source and a NUL; `length` is null or points to one value.
pub unsafe fn glExtGetProgramBinarySourceQCOM(ctx: &mut Context, program: GLuint, shadertype: GLenum, source: *mut GLchar, length: *mut GLint) {
    match ctx.ext_program_binary_source(program, shadertype) {
        Ok(s) => {
            if !length.is_null() {
                // SAFETY: one value by the contract.
                unsafe { length.write(s.len() as GLint) };
            }
            if !source.is_null() {
                // SAFETY: room for the source and its NUL by the contract.
                unsafe {
                    std::ptr::copy_nonoverlapping(s.as_ptr(), source as *mut u8, s.len());
                    source.add(s.len()).write(0);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glExtGetTexLevelParameterivQCOM` (QCOM_extended_get).
///
/// # Safety
/// `params` is null or points to one value.
pub unsafe fn glExtGetTexLevelParameterivQCOM(ctx: &mut Context, texture: GLuint, face: GLenum, level: GLint, pname: GLenum, params: *mut GLint) {
    match ctx.ext_tex_level_parameter(texture, face, level, pname) {
        // SAFETY: one value by the contract.
        Ok(v) if !params.is_null() => unsafe { params.write(v) },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// `glExtGetBufferPointervQCOM` (QCOM_extended_get).
///
/// # Safety
/// `params` is null or points to one pointer.
pub unsafe fn glExtGetBufferPointervQCOM(ctx: &mut Context, target: GLenum, params: *mut *mut c_void) {
    match ctx.ext_buffer_pointer(target) {
        // SAFETY: one pointer by the contract.
        Ok(p) if !params.is_null() => unsafe { params.write(p as *mut c_void) },
        Ok(_) => {}
        Err(e) => ctx.error(e),
    }
}

/// The destination of a readback (as `glGetTextureSubImage` takes it): the pack buffer offset when one is bound.
///
/// # Safety
/// `p` is null or (without a bound pack buffer) points to `size` writable bytes that stay valid for `'a`.
unsafe fn readback_dst<'a>(ctx: &Context, p: *mut c_void, size: usize) -> gl_core::textures::PixelDst<'a> {
    if ctx.has_pack_buffer() {
        gl_core::textures::PixelDst::Offset(p as usize as u64)
    } else if p.is_null() {
        gl_core::textures::PixelDst::None
    } else {
        // SAFETY: non-null, and the caller guarantees `size` writable bytes for the command.
        gl_core::textures::PixelDst::Deferred(unsafe { gl_core::ClientMem::from_raw(p.cast::<u8>(), size) })
    }
}

/// `glExtGetTexSubImageQCOM` (QCOM_extended_get): the sub-image of the texture bound to `target`.
///
/// # Safety
/// `texels` is null or points to room for the sub-image (or is a pack buffer offset).
#[allow(clippy::too_many_arguments)]
pub unsafe fn glExtGetTexSubImageQCOM(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, format: GLenum, type_: GLenum, texels: *mut c_void) {
    let name = match ctx.ext_bound_texture(target) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    let offset = (xoffset, yoffset, zoffset);
    let size_of = (width, height, depth);
    let size = match ctx.get_texture_sub_image_size(name, level, offset, size_of, format, type_) {
        Ok(n) => n,
        Err(e) => return ctx.error(e),
    };
    // SAFETY: forwarded contract.
    let dst = unsafe { readback_dst(ctx, texels, size) };
    let r = ctx.get_texture_sub_image(name, level, offset, size_of, format, type_, dst);
    done(ctx, r);
}
