//! Sparse texture commands (ARB_sparse_texture, EXT_sparse_texture). The buffer commands
//! (`glBufferPageCommitmentARB`, `glNamedBufferPageCommitmentARB/EXT`) are in `buffers.rs`.

use gl_core::textures::TexRef;
use gl_core::types::*;
use gl_core::Context;

/// `glTexPageCommitmentARB`.
#[allow(clippy::too_many_arguments)]
pub fn glTexPageCommitmentARB(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, commit: GLboolean) {
    let r = ctx.tex_page_commitment(TexRef::Bound(target), level, (xoffset, yoffset, zoffset), (width, height, depth), commit != 0);
    ctx.record(r);
}

/// `glTexPageCommitmentEXT` (EXT_sparse_texture: the same command).
#[allow(clippy::too_many_arguments)]
pub fn glTexPageCommitmentEXT(ctx: &mut Context, target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, commit: GLboolean) {
    glTexPageCommitmentARB(ctx, target, level, xoffset, yoffset, zoffset, width, height, depth, commit);
}

/// `glTexturePageCommitmentEXT` (the DSA form of ARB_sparse_texture).
#[allow(clippy::too_many_arguments)]
pub fn glTexturePageCommitmentEXT(ctx: &mut Context, texture: GLuint, level: GLint, xoffset: GLint, yoffset: GLint, zoffset: GLint, width: GLsizei, height: GLsizei, depth: GLsizei, commit: GLboolean) {
    let r = ctx.tex_page_commitment(TexRef::Named(texture), level, (xoffset, yoffset, zoffset), (width, height, depth), commit != 0);
    ctx.record(r);
}
