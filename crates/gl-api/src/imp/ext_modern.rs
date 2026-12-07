//! Modern ES / desktop extensions that are thin layers over the engine's framebuffer and texture code (the logic is
//! in `gl_core::modern_ext`, `framebuffers/multiview.rs`, ...): OVR_multiview_multisampled_render_to_texture,
//! APPLE_copy_texture_levels.

use gl_core::enums::*;
use gl_core::types::*;
use gl_core::Context;

fn done(ctx: &mut Context, r: gl_core::GlResult<()>) {
    ctx.record(r);
}

/// `glFramebufferTextureMultisampleMultiviewOVR` (OVR_multiview_multisampled_render_to_texture).
pub fn glFramebufferTextureMultisampleMultiviewOVR(
    ctx: &mut Context,
    target: GLenum,
    attachment: GLenum,
    texture: GLuint,
    level: GLint,
    samples: GLsizei,
    base_view_index: GLint,
    num_views: GLsizei,
) {
    let r = ctx.framebuffer_texture_multisample_multiview(target, attachment, texture, level, samples, base_view_index, num_views);
    done(ctx, r);
}

/// `glCopyTextureLevelsAPPLE` (APPLE_copy_texture_levels).
pub fn glCopyTextureLevelsAPPLE(ctx: &mut Context, destination_texture: GLuint, source_texture: GLuint, source_base_level: GLint, source_level_count: GLsizei) {
    let r = ctx.copy_texture_levels(destination_texture, source_texture, source_base_level, source_level_count);
    done(ctx, r);
}

/// `glGenNamesAMD` (AMD_name_gen_delete).
///
/// # Safety
/// `names` points to room for `num` names.
pub unsafe fn glGenNamesAMD(ctx: &mut Context, identifier: GLenum, num: GLuint, names: *mut GLuint) {
    if names.is_null() {
        return ctx.error(gl_core::GlError::invalid_value("glGenNamesAMD: names is null"));
    }
    match ctx.gen_names_amd(identifier, num) {
        // SAFETY: room for `num` names by the contract.
        Ok(v) => unsafe { std::slice::from_raw_parts_mut(names, v.len()) }.copy_from_slice(&v),
        Err(e) => ctx.error(e),
    }
}

/// `glDeleteNamesAMD` (AMD_name_gen_delete).
///
/// # Safety
/// `names` points to `num` names.
pub unsafe fn glDeleteNamesAMD(ctx: &mut Context, identifier: GLenum, num: GLuint, names: *const GLuint) {
    if names.is_null() || num == 0 {
        return ctx.error(gl_core::GlError::invalid_value("glDeleteNamesAMD: names is null or num is 0"));
    }
    // SAFETY: `num` names by the contract.
    let names = unsafe { std::slice::from_raw_parts(names, num as usize) }.to_vec();
    let r = ctx.delete_names_amd(identifier, &names);
    done(ctx, r);
}

/// `glIsNameAMD` (AMD_name_gen_delete).
pub fn glIsNameAMD(ctx: &mut Context, identifier: GLenum, name: GLuint) -> GLboolean {
    match ctx.is_name_amd(identifier, name) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}

/// The `GL_SURFACE_COMPRESSION_EXT` pairs of an attribute list, up to its `GL_NONE` terminator; `None` for a null list.
///
/// # Safety
/// `list` is null or points to a list of pairs terminated by `GL_NONE`.
unsafe fn compression_attribs(list: *const GLint) -> Option<Vec<GLint>> {
    if list.is_null() {
        return None;
    }
    let mut out = Vec::new();
    let mut i = 0;
    loop {
        // SAFETY: the list is terminated by GL_NONE by the contract, and each pair is read whole.
        let key = unsafe { *list.add(i) };
        if key == 0 {
            break;
        }
        out.push(key);
        out.push(unsafe { *list.add(i + 1) });
        i += 2;
    }
    Some(out)
}

/// `glTexStorageAttribs2DEXT` (EXT_texture_storage_compression).
///
/// # Safety
/// `attrib_list` is null or a list of `GL_SURFACE_COMPRESSION_EXT` pairs terminated by `GL_NONE`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexStorageAttribs2DEXT(ctx: &mut Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, attrib_list: *const GLint) {
    // SAFETY: forwarded contract.
    let attribs = unsafe { compression_attribs(attrib_list) };
    let r = ctx.tex_storage_attribs(2, target, levels, internalformat, width, height, 1, attribs.as_deref());
    done(ctx, r);
}

/// `glTexStorageAttribs3DEXT` (EXT_texture_storage_compression).
///
/// # Safety
/// `attrib_list` is null or a list of `GL_SURFACE_COMPRESSION_EXT` pairs terminated by `GL_NONE`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glTexStorageAttribs3DEXT(ctx: &mut Context, target: GLenum, levels: GLsizei, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, attrib_list: *const GLint) {
    // SAFETY: forwarded contract.
    let attribs = unsafe { compression_attribs(attrib_list) };
    let r = ctx.tex_storage_attribs(3, target, levels, internalformat, width, height, depth, attribs.as_deref());
    done(ctx, r);
}

/// `glVertexAttribL1i64NV` (NV_vertex_attrib_integer_64bit).
pub fn glVertexAttribL1i64NV(ctx: &mut Context, index: GLuint, x: GLint64) {
    let r = ctx.vertex_attrib_l_64(index, &[x as u64]);
    done(ctx, r);
}

/// `glVertexAttribL2i64NV` (NV_vertex_attrib_integer_64bit).
pub fn glVertexAttribL2i64NV(ctx: &mut Context, index: GLuint, x: GLint64, y: GLint64) {
    let r = ctx.vertex_attrib_l_64(index, &[x as u64, y as u64]);
    done(ctx, r);
}

/// `glVertexAttribL1i64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to one value.
pub unsafe fn glVertexAttribL1i64vNV(ctx: &mut Context, index: GLuint, v: *const GLint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: one value by the contract.
    let x = unsafe { v.read() };
    glVertexAttribL1i64NV(ctx, index, x);
}

/// `glVertexAttribL2i64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to two values.
pub unsafe fn glVertexAttribL2i64vNV(ctx: &mut Context, index: GLuint, v: *const GLint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: two values by the contract.
    let (x, y) = unsafe { (v.read(), v.add(1).read()) };
    glVertexAttribL2i64NV(ctx, index, x, y);
}

/// `glVertexAttribL2ui64NV` (NV_vertex_attrib_integer_64bit).
pub fn glVertexAttribL2ui64NV(ctx: &mut Context, index: GLuint, x: GLuint64, y: GLuint64) {
    let r = ctx.vertex_attrib_l_64(index, &[x, y]);
    done(ctx, r);
}

/// `glVertexAttribL2ui64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to two values.
pub unsafe fn glVertexAttribL2ui64vNV(ctx: &mut Context, index: GLuint, v: *const GLuint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: two values by the contract.
    let (x, y) = unsafe { (v.read(), v.add(1).read()) };
    glVertexAttribL2ui64NV(ctx, index, x, y);
}

/// `glVertexAttribL3i64NV` and `glVertexAttribL4i64NV` (NV_vertex_attrib_integer_64bit): the value's bit patterns.
#[allow(clippy::too_many_arguments)]
pub fn glVertexAttribL3i64NV(ctx: &mut Context, index: GLuint, x: GLint64, y: GLint64, z: GLint64) {
    let r = ctx.vertex_attrib_l_64_wide(index, &[x as u64, y as u64, z as u64]);
    done(ctx, r);
}

/// `glVertexAttribL4i64NV` (NV_vertex_attrib_integer_64bit).
#[allow(clippy::too_many_arguments)]
pub fn glVertexAttribL4i64NV(ctx: &mut Context, index: GLuint, x: GLint64, y: GLint64, z: GLint64, w: GLint64) {
    let r = ctx.vertex_attrib_l_64_wide(index, &[x as u64, y as u64, z as u64, w as u64]);
    done(ctx, r);
}

/// `glVertexAttribL3ui64NV` (NV_vertex_attrib_integer_64bit).
pub fn glVertexAttribL3ui64NV(ctx: &mut Context, index: GLuint, x: GLuint64, y: GLuint64, z: GLuint64) {
    let r = ctx.vertex_attrib_l_64_wide(index, &[x, y, z]);
    done(ctx, r);
}

/// `glVertexAttribL4ui64NV` (NV_vertex_attrib_integer_64bit).
pub fn glVertexAttribL4ui64NV(ctx: &mut Context, index: GLuint, x: GLuint64, y: GLuint64, z: GLuint64, w: GLuint64) {
    let r = ctx.vertex_attrib_l_64_wide(index, &[x, y, z, w]);
    done(ctx, r);
}

/// The `n` 64-bit values at `v`.
///
/// # Safety
/// `v` points to `n` values.
unsafe fn read_64(v: *const u64, n: usize) -> Vec<u64> {
    // SAFETY: `n` values by the contract.
    (0..n).map(|i| unsafe { v.add(i).read() }).collect()
}

/// `glVertexAttribL3i64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to three values.
pub unsafe fn glVertexAttribL3i64vNV(ctx: &mut Context, index: GLuint, v: *const GLint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: three values by the contract.
    let w = unsafe { read_64(v as *const u64, 3) };
    let r = ctx.vertex_attrib_l_64_wide(index, &w);
    done(ctx, r);
}

/// `glVertexAttribL4i64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to four values.
pub unsafe fn glVertexAttribL4i64vNV(ctx: &mut Context, index: GLuint, v: *const GLint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: four values by the contract.
    let w = unsafe { read_64(v as *const u64, 4) };
    let r = ctx.vertex_attrib_l_64_wide(index, &w);
    done(ctx, r);
}

/// `glVertexAttribL3ui64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to three values.
pub unsafe fn glVertexAttribL3ui64vNV(ctx: &mut Context, index: GLuint, v: *const GLuint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: three values by the contract.
    let w = unsafe { read_64(v, 3) };
    let r = ctx.vertex_attrib_l_64_wide(index, &w);
    done(ctx, r);
}

/// `glVertexAttribL4ui64vNV` (NV_vertex_attrib_integer_64bit).
///
/// # Safety
/// `v` is null or points to four values.
pub unsafe fn glVertexAttribL4ui64vNV(ctx: &mut Context, index: GLuint, v: *const GLuint64) {
    if v.is_null() {
        return;
    }
    // SAFETY: four values by the contract.
    let w = unsafe { read_64(v, 4) };
    let r = ctx.vertex_attrib_l_64_wide(index, &w);
    done(ctx, r);
}

/// `glGetVertexAttribLi64vNV` (NV_vertex_attrib_integer_64bit): the signed view of the current value.
///
/// # Safety
/// `params` is null or points to two values.
pub unsafe fn glGetVertexAttribLi64vNV(ctx: &mut Context, index: GLuint, pname: GLenum, params: *mut GLint64) {
    if params.is_null() {
        return;
    }
    match ctx.get_vertex_attrib_li64(index, pname) {
        // SAFETY: two values by the contract.
        Ok(v) => unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const GLint64, params, 2) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetTranslatedShaderSourceANGLE` (ANGLE_translated_shader_source): the translated source, written as
/// `glGetShaderSource` writes its text.
///
/// # Safety
/// `length` is null or points to one value, `source` is null or points to `buf_size` bytes.
pub unsafe fn glGetTranslatedShaderSourceANGLE(ctx: &mut Context, shader: GLuint, buf_size: GLsizei, length: *mut GLsizei, source: *mut GLchar) {
    match ctx.get_translated_shader_source(shader) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { super::shaders::write_string(ctx, &s, buf_size, length, source) },
        Err(e) => ctx.error(e),
    }
}

/// The dimensions of a texture target of the storage commands.
fn storage_dims(target: GLenum) -> u32 {
    match target {
        GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY => 1,
        GL_TEXTURE_3D => 3,
        _ => 2,
    }
}

/// `glTexStorageSparseAMD` (AMD_sparse_texture).
#[allow(clippy::too_many_arguments)]
pub fn glTexStorageSparseAMD(ctx: &mut Context, target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, layers: GLsizei, flags: GLbitfield) {
    let r = ctx.tex_storage_sparse_amd(
        gl_core::textures::TexRef::Bound(target),
        storage_dims(target),
        target,
        internalformat,
        width,
        height,
        depth,
        layers,
        flags,
        "glTexStorageSparseAMD",
    );
    done(ctx, r);
}

/// `glTextureStorageSparseAMD` (AMD_sparse_texture).
#[allow(clippy::too_many_arguments)]
pub fn glTextureStorageSparseAMD(ctx: &mut Context, texture: GLuint, target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei, depth: GLsizei, layers: GLsizei, flags: GLbitfield) {
    let r = ctx.tex_storage_sparse_amd(
        gl_core::textures::TexRef::Named(texture),
        storage_dims(target),
        target,
        internalformat,
        width,
        height,
        depth,
        layers,
        flags,
        "glTextureStorageSparseAMD",
    );
    done(ctx, r);
}
