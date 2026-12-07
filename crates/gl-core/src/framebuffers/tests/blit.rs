//! `glBlitFramebuffer` and the copies into textures.

use gpu::{Origin3d, TextureAspect};

use super::*;
use crate::framebuffers::TexAttach;

fn e(r: crate::GlResult<()>) -> GLenum {
    r.unwrap_err().code
}

fn attach(c: &mut Context, target: GLenum, point: GLenum, t: u32) {
    c.framebuffer_texture_target(target, point, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
}

/// A read framebuffer with a `sfmt` texture and a draw framebuffer with a `dfmt` texture.
fn pair(c: &mut Context, sfmt: GLenum, dfmt: GLenum, (sw, sh): (i32, i32), (dw, dh): (i32, i32)) -> (u32, u32) {
    let st = tex2d(c, sfmt, sw, sh);
    let dt = tex2d(c, dfmt, dw, dh);
    let fs = c.gen_framebuffers(1).unwrap()[0];
    let fd = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    attach(c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, st);
    attach(c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, dt);
    (st, dt)
}

fn blit(c: &mut Context, s: [i32; 4], d: [i32; 4], mask: u32, filter: GLenum) -> crate::GlResult<()> {
    c.blit_framebuffer(s, d, mask, filter)
}

fn draws(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::Draw { .. })).count()
}

#[test]
fn argument_validation() {
    let (mut c, _) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    let b = |c: &mut Context, mask, filter| blit(c, [0, 0, 8, 8], [0, 0, 8, 8], mask, filter);
    assert_eq!(e(b(&mut c, 0x8000_0000, GL_NEAREST)), GL_INVALID_VALUE);
    assert_eq!(e(b(&mut c, GL_COLOR_BUFFER_BIT, GL_REPEAT)), GL_INVALID_ENUM);
    assert_eq!(e(b(&mut c, GL_DEPTH_BUFFER_BIT, GL_LINEAR)), GL_INVALID_OPERATION);
    assert_eq!(e(b(&mut c, GL_STENCIL_BUFFER_BIT, GL_LINEAR)), GL_INVALID_OPERATION);
    b(&mut c, GL_COLOR_BUFFER_BIT, GL_LINEAR).unwrap();
    // Incomplete read / draw framebuffers.
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    assert_eq!(e(b(&mut c, GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_FRAMEBUFFER_OPERATION);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, 0).unwrap();
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, f).unwrap();
    assert_eq!(e(b(&mut c, GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_FRAMEBUFFER_OPERATION);
    assert_eq!(e(c.blit_named_framebuffer(77, 0, [0; 4], [0; 4], 0, GL_NEAREST)), GL_INVALID_OPERATION);
}

#[test]
fn color_type_and_filter_compatibility() {
    let (mut c, _) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8UI, (8, 8), (8, 8));
    assert_eq!(e(blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_OPERATION);
    let (mut c, _) = ctx();
    pair(&mut c, GL_R32I, GL_R32I, (8, 8), (8, 8));
    assert_eq!(e(blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_LINEAR)), GL_INVALID_OPERATION);
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    // Signed and unsigned integers do not mix.
    let (mut c, _) = ctx();
    pair(&mut c, GL_R32I, GL_R32UI, (8, 8), (8, 8));
    assert_eq!(e(blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_OPERATION);
}

#[test]
fn depth_stencil_formats_must_match() {
    let (mut c, _) = ctx();
    let s = rbo(&mut c, GL_DEPTH_COMPONENT16, 8, 8);
    let d = rbo(&mut c, GL_DEPTH_COMPONENT24, 8, 8);
    let (fs, fd) = (c.gen_framebuffers(1).unwrap()[0], c.gen_framebuffers(1).unwrap()[0]);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    c.framebuffer_renderbuffer_target(GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, s).unwrap();
    c.framebuffer_renderbuffer_target(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, d).unwrap();
    assert_eq!(e(blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_DEPTH_BUFFER_BIT, GL_NEAREST)), GL_INVALID_OPERATION);
    // D24 and D24S8 share their depth.
    let ds = rbo(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    c.framebuffer_renderbuffer_target(GL_READ_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, ds).unwrap();
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_DEPTH_BUFFER_BIT, GL_NEAREST).unwrap();
}

#[test]
fn multisample_rules() {
    let (mut c, _) = ctx();
    let ms = rbo(&mut c, GL_RGBA8, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8, "t").unwrap();
    let dt = tex2d(&mut c, GL_RGBA8, 8, 8);
    let (fs, fd) = (c.gen_framebuffers(1).unwrap()[0], c.gen_framebuffers(1).unwrap()[0]);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    c.framebuffer_renderbuffer_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, ms).unwrap();
    attach(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, dt);
    // Resolves need identical rectangles.
    assert_eq!(e(blit(&mut c, [0, 0, 8, 8], [0, 0, 4, 4], GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_OPERATION);
    // (Flipped is fine: same dimensions.)
    blit(&mut c, [0, 0, 8, 8], [8, 8, 0, 0], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    // Scaled resolves of integer buffers are errors; of float buffers they scale.
    blit(&mut c, [0, 0, 8, 8], [0, 0, 4, 4], GL_COLOR_BUFFER_BIT, 0x90BA).unwrap();
    // A single-sample source cannot be "scaled-resolved".
    let (mut c, _) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    assert_eq!(e(blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, 0x90BA)), GL_INVALID_OPERATION);
}

#[test]
fn identical_rectangles_of_equal_formats_are_texture_copies() {
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    blit(&mut c, [1, 2, 5, 6], [3, 0, 7, 4], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    let Some(Command::CopyTextureToTexture { src, dst, size }) = cmds.iter().find(|m| matches!(m, Command::CopyTextureToTexture { .. })) else { panic!("{cmds:?}") };
    assert_eq!((src.origin, dst.origin), (Origin3d { x: 1, y: 2, z: 0 }, Origin3d { x: 3, y: 0, z: 0 }));
    assert_eq!((size.width, size.height, size.depth_or_array_layers), (4, 4, 1));
    assert_eq!(draws(&cmds), 0);
}

#[test]
fn scaling_flipping_filtering_and_scissor_use_the_blit_pass() {
    // Scaled.
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (16, 16));
    blit(&mut c, [0, 0, 8, 8], [0, 0, 16, 16], GL_COLOR_BUFFER_BIT, GL_LINEAR).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1);
    assert!(!cmds.iter().any(|m| matches!(m, Command::CopyTextureToTexture { .. })));
    // Flipped.
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    blit(&mut c, [0, 0, 8, 8], [0, 8, 8, 0], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    assert_eq!(draws(&submitted(&mut c, &a)), 1);
    // Scissor.
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(2, 2, 3, 3).unwrap();
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1);
    assert!(cmds.contains(&Command::SetScissorRect { x: 2, y: 2, width: 3, height: 3 }));
    // A scissor that selects nothing records nothing.
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(2, 2, 0, 3).unwrap();
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
    // Empty rectangles select nothing.
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    blit(&mut c, [0, 0, 0, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
}

#[test]
fn different_formats_blit_through_a_pass_and_hidden_alpha_is_masked() {
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA16F, (8, 8), (8, 8));
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1);
    // RGB destinations are stored as RGBA: no plain copy even for the same stored format.
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGB8, (8, 8), (8, 8));
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1);
    assert!(!cmds.iter().any(|m| matches!(m, Command::CopyTextureToTexture { .. })));
}

#[test]
fn blits_to_every_draw_buffer() {
    let (mut c, a) = ctx();
    pair(&mut c, GL_RGBA8, GL_RGBA8, (8, 8), (8, 8));
    let t2 = tex2d(&mut c, GL_RGBA8, 8, 8);
    attach(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, t2);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count(), 2);
}

#[test]
fn blitting_within_one_image_samples_a_copy() {
    // A same-size copy within one image goes through a temporary (WebGPU forbids a copy within a subresource).
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    attach(&mut c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t);
    blit(&mut c, [0, 0, 4, 4], [4, 4, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count(), 2, "{cmds:?}");
    // A scaled one samples the temporary in a pass.
    blit(&mut c, [0, 0, 4, 4], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    let copy = cmds.iter().rposition(|m| matches!(m, Command::CopyTextureToTexture { .. })).expect("snapshot copy");
    let pass = cmds.iter().rposition(|m| matches!(m, Command::BeginRenderPass(_))).expect("blit pass");
    assert!(copy < pass);
    assert_eq!(draws(&cmds), 1);
}

#[test]
fn depth_and_stencil_blits() {
    let (mut c, a) = ctx();
    let (fs, fd) = (c.gen_framebuffers(1).unwrap()[0], c.gen_framebuffers(1).unwrap()[0]);
    let s = tex2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    let d = tex2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    for (t, tex) in [(GL_READ_FRAMEBUFFER, s), (GL_DRAW_FRAMEBUFFER, d)] {
        c.framebuffer_texture_target(t, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    }
    // Whole identical depth and stencil: one copy of the subresource.
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count(), 1);
    assert_eq!(draws(&cmds), 0);
    let Some(Command::CopyTextureToTexture { src, .. }) = cmds.iter().find(|m| matches!(m, Command::CopyTextureToTexture { .. })) else { unreachable!() };
    assert_eq!(src.aspect, TextureAspect::All);
    // Depth only of the whole image: a depth pass (the stencil must not be copied along).
    let (mut c, a) = ctx();
    let (fs, fd) = (c.gen_framebuffers(1).unwrap()[0], c.gen_framebuffers(1).unwrap()[0]);
    let s = tex2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    let d = tex2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    for (t, tex) in [(GL_READ_FRAMEBUFFER, s), (GL_DRAW_FRAMEBUFFER, d)] {
        c.framebuffer_texture_target(t, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    }
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_DEPTH_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count(), 0);
    assert_eq!(draws(&cmds), 1);
    // Stencil: eight bit draws plus the clear draw.
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_STENCIL_BUFFER_BIT, GL_NEAREST).unwrap();
    assert_eq!(draws(&submitted(&mut c, &a)), 1 + 9);
}

#[test]
fn depth_blit_within_the_same_attachment_snapshots_first() {
    let (mut c, a) = ctx();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    let d = tex2d(&mut c, GL_DEPTH_COMPONENT32F, 8, 8);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, d, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    blit(&mut c, [0, 0, 4, 4], [4, 4, 8, 8], GL_DEPTH_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    // The source is drawn into a temporary first (a pass of its own), then blitted by a second pass.
    let passes = cmds.iter().filter(|m| matches!(m, Command::BeginRenderPass(_))).count();
    assert!(passes >= 2, "{cmds:?}");
}

#[test]
fn the_default_framebuffer_blits() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 64, 64);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    attach(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t);
    blit(&mut c, [0, 0, 64, 64], [0, 0, 64, 64], GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    let Some(Command::CopyTextureToTexture { dst, .. }) = cmds.iter().find(|m| matches!(m, Command::CopyTextureToTexture { .. })) else { panic!("{cmds:?}") };
    assert_eq!(dst.texture, c.default_color_texture());
}

#[test]
fn resolving_a_multisample_renderbuffer() {
    let (mut c, a) = ctx();
    let ms = rbo(&mut c, GL_RGBA8, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8, "t").unwrap();
    let (fs, fd) = (c.gen_framebuffers(1).unwrap()[0], c.gen_framebuffers(1).unwrap()[0]);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.framebuffer_renderbuffer_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, ms).unwrap();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    attach(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t);
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    // A render pass resolves into a temporary, which is copied into the destination.
    let resolves = cmds.iter().filter(|m| matches!(m, Command::BeginRenderPass(p) if p.color.first().is_some_and(|c| c.is_some_and(|c| c.resolve_target.is_some())))).count();
    assert_eq!(resolves, 1, "{cmds:?}");
    assert!(cmds.iter().any(|m| matches!(m, Command::CopyTextureToTexture { .. })));
    // Integer multisample sources are not resolvable by WebGPU: sample 0 is loaded by a pass.
    let (mut c, a) = ctx();
    let ms = rbo(&mut c, GL_RGBA8UI, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8UI, 8, 8, "t").unwrap();
    let fs = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, fs).unwrap();
    c.framebuffer_renderbuffer_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, ms).unwrap();
    let t = tex2d(&mut c, GL_RGBA8UI, 8, 8);
    let fd = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    attach(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t);
    blit(&mut c, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1, "{cmds:?}");
    assert!(!cmds.iter().any(|m| matches!(m, Command::BeginRenderPass(p) if p.color.iter().flatten().any(|c| c.resolve_target.is_some()))));
}

// -- copies into textures

fn level0(c: &Context, t: u32) -> Option<crate::textures::LevelInfo> {
    c.share.lock().textures.get(t).and_then(|t| t.level_info(0).copied())
}

fn read_fbo(c: &mut Context, fmt: GLenum, w: i32, h: i32) -> u32 {
    let t = tex2d(c, fmt, w, h);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    attach(c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t);
    t
}

#[test]
fn copy_tex_sub_image_of_equal_formats_copies_textures() {
    let (mut c, a) = ctx();
    let src = read_fbo(&mut c, GL_RGBA8, 8, 8);
    let dst = tex2d(&mut c, GL_RGBA8, 16, 16);
    let _ = src;
    c.copy_tex_sub_image(2, GL_TEXTURE_2D, 0, 4, 5, 0, 1, 2, 3, 3).unwrap();
    let cmds = submitted(&mut c, &a);
    let Some(Command::CopyTextureToTexture { src, dst: d, size }) = cmds.iter().find(|m| matches!(m, Command::CopyTextureToTexture { .. })) else { panic!("{cmds:?}") };
    assert_eq!((src.origin, d.origin), (Origin3d { x: 1, y: 2, z: 0 }, Origin3d { x: 4, y: 5, z: 0 }));
    assert_eq!((size.width, size.height), (3, 3));
    let _ = dst;
}

#[test]
fn copy_tex_sub_image_converts_formats_with_a_pass_and_clips() {
    let (mut c, a) = ctx();
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    tex2d(&mut c, GL_RGBA16F, 16, 16);
    // 4x4 at (-2, 6) of an 8x8 buffer: 2 columns and 2 rows are inside.
    c.copy_tex_sub_image(2, GL_TEXTURE_2D, 0, 0, 0, 0, -2, 6, 4, 4).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1);
    assert!(cmds.contains(&Command::SetScissorRect { x: 2, y: 0, width: 2, height: 2 }), "{cmds:?}");
}

#[test]
fn copy_tex_sub_image_validation() {
    let (mut c, _) = ctx();
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    let dst = tex2d(&mut c, GL_RGBA8, 16, 16);
    let sub = |c: &mut Context, level, x, y, w, h| c.copy_tex_sub_image(2, GL_TEXTURE_2D, level, x, y, 0, 0, 0, w, h);
    assert_eq!(e(sub(&mut c, -1, 0, 0, 1, 1)), GL_INVALID_VALUE);
    assert_eq!(e(sub(&mut c, 99, 0, 0, 1, 1)), GL_INVALID_VALUE);
    assert_eq!(e(sub(&mut c, 0, -1, 0, 1, 1)), GL_INVALID_VALUE);
    assert_eq!(e(sub(&mut c, 0, 0, 0, -1, 1)), GL_INVALID_VALUE);
    assert_eq!(e(sub(&mut c, 3, 0, 0, 1, 1)), GL_INVALID_OPERATION);
    assert_eq!(e(sub(&mut c, 0, 15, 0, 2, 1)), GL_INVALID_VALUE);
    sub(&mut c, 0, 0, 0, 0, 5).unwrap();
    assert_eq!(e(c.copy_tex_sub_image(2, GL_TEXTURE_3D, 0, 0, 0, 0, 0, 0, 1, 1)), GL_INVALID_OPERATION);
    assert_eq!(e(c.copy_tex_sub_image(2, 0x1234, 0, 0, 0, 0, 0, 0, 1, 1)), GL_INVALID_ENUM);
    // Integer textures need integer read buffers.
    let it = tex2d(&mut c, GL_RGBA8I, 4, 4);
    let _ = it;
    assert_eq!(e(sub(&mut c, 0, 0, 0, 1, 1)), GL_INVALID_OPERATION);
    // Incomplete read framebuffers.
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    c.bind_texture(GL_TEXTURE_2D, dst).unwrap();
    assert_eq!(e(sub(&mut c, 0, 0, 0, 1, 1)), GL_INVALID_FRAMEBUFFER_OPERATION);
}

#[test]
fn copy_texture_sub_image_names_the_texture() {
    let (mut c, a) = ctx();
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    let dst = tex2d(&mut c, GL_RGBA8, 8, 8);
    c.bind_texture(GL_TEXTURE_2D, 0).unwrap();
    c.copy_texture_sub_image(2, dst, 0, 0, 0, 0, 0, 0, 8, 8).unwrap();
    assert!(submitted(&mut c, &a).iter().any(|m| matches!(m, Command::CopyTextureToTexture { .. })));
    assert_eq!(e(c.copy_texture_sub_image(1, dst, 0, 0, 0, 0, 0, 0, 1, 1)), GL_INVALID_OPERATION);
    assert_eq!(e(c.copy_texture_sub_image(3, dst, 0, 0, 0, 0, 0, 0, 1, 1)), GL_INVALID_OPERATION);
    assert_eq!(e(c.copy_texture_sub_image(2, 999, 0, 0, 0, 0, 0, 0, 1, 1)), GL_INVALID_OPERATION);
    // Cube maps take the face as z.
    let cube = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_CUBE_MAP, cube).unwrap();
    for f in 0..6 {
        c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGBA8, 8, 8, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    }
    c.copy_texture_sub_image(3, cube, 0, 0, 0, 3, 0, 0, 2, 2).unwrap();
    let cmds = submitted(&mut c, &a);
    let Some(Command::CopyTextureToTexture { dst, .. }) = cmds.iter().rev().find(|m| matches!(m, Command::CopyTextureToTexture { .. })) else { panic!() };
    assert_eq!(dst.origin.z, 3);
    assert_eq!(e(c.copy_texture_sub_image(3, cube, 0, 0, 0, 6, 0, 0, 2, 2)), GL_INVALID_VALUE);
}

#[test]
fn copy_tex_image_specifies_the_level() {
    let (mut c, a) = ctx();
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 0).unwrap();
    assert_eq!(level0(&c, t).map(|l| (l.width, l.height)), Some((4, 4)));
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|m| matches!(m, Command::CopyTextureToTexture { size, .. } if size.width == 4 && size.height == 4)));
    // Sized / unsized formats, errors.
    let e2 = |c: &mut Context, f, w, h, b| c.copy_tex_image(2, GL_TEXTURE_2D, 0, f, 0, 0, w, h, b).unwrap_err().code;
    assert_eq!(e2(&mut c, 0x1234, 4, 4, 0), GL_INVALID_ENUM);
    assert_eq!(e2(&mut c, 3, 4, 4, 0), GL_INVALID_ENUM);
    assert_eq!(e2(&mut c, GL_RGBA8, 4, 4, 1), GL_INVALID_VALUE);
    assert_eq!(e2(&mut c, GL_RGBA8, -1, 4, 0), GL_INVALID_VALUE);
    assert_eq!(c.copy_tex_image(2, GL_TEXTURE_3D, 0, GL_RGBA8, 0, 0, 4, 4, 0).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.copy_tex_image(1, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 1, 0).unwrap_err().code, GL_INVALID_ENUM);
    // Unsized RGBA takes the read buffer's format; immutable textures refuse.
    let (mut c, _) = ctx();
    read_fbo(&mut c, GL_RGBA16F, 8, 8);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA, 0, 0, 4, 4, 0).unwrap();
    assert_eq!(level0(&c, t).map(|l| l.internal_format), Some(GL_RGBA16F));
    let (mut c, _) = ctx();
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    // Immutable textures refuse (glTexStorage2D).
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.tex_storage(2, crate::textures::TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 4, 1).unwrap();
    assert_eq!(c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 0).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn copy_tex_image_zero_fills_outside_the_read_framebuffer() {
    let (mut c, a) = ctx();
    read_fbo(&mut c, GL_RGBA8, 4, 4);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 4, 4, 0).unwrap();
    let cmds = submitted(&mut c, &a);
    // Zeros first (a buffer-to-texture upload of the whole level), then the 2x2 inside.
    let up = cmds.iter().position(|m| matches!(m, Command::CopyBufferToTexture { .. })).expect("zero upload");
    let cp = cmds.iter().position(|m| matches!(m, Command::CopyTextureToTexture { size, .. } if size.width == 2 && size.height == 2)).expect("copy");
    assert!(up < cp);
}

#[test]
fn copy_tex_image_from_the_same_texture_snapshots_the_source() {
    let (mut c, a) = ctx();
    let t = read_fbo(&mut c, GL_RGBA8, 8, 8);
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    // Respecifying level 0 smaller from the level-0 attachment of the same texture.
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 0).unwrap();
    let cmds = submitted(&mut c, &a);
    let n = cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count();
    assert!(n >= 2, "snapshot and final copy: {cmds:?}");
}

#[test]
fn copy_tex_image_of_depth() {
    let (mut c, a) = ctx();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    let d = tex2d(&mut c, GL_DEPTH_COMPONENT24, 8, 8);
    c.framebuffer_texture_target(GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, d, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 0, 0, 8, 8, 0).unwrap();
    // Depth copies are shader blits.
    let cmds = submitted(&mut c, &a);
    assert!(draws(&cmds) >= 1);
    // Without a depth attachment: INVALID_OPERATION.
    let (mut c, _) = ctx();
    read_fbo(&mut c, GL_RGBA8, 4, 4);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    assert_eq!(c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 0, 0, 4, 4, 0).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn one_d_array_rows_are_layers() {
    let (mut c, a) = ctx();
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_1D_ARRAY, t).unwrap();
    c.tex_image(2, GL_TEXTURE_1D_ARRAY, 0, GL_RGBA8, 8, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    c.copy_tex_sub_image(2, GL_TEXTURE_1D_ARRAY, 0, 0, 1, 0, 0, 2, 8, 3).unwrap();
    let cmds = submitted(&mut c, &a);
    let zs: Vec<u32> = cmds.iter().filter_map(|m| if let Command::CopyTextureToTexture { dst, size, .. } = m { assert_eq!(size.height, 1); Some(dst.origin.z) } else { None }).collect();
    assert_eq!(zs, vec![1, 2, 3]);
}

#[test]
fn es_copy_tex_image_follows_the_format_table() {
    use crate::context::test_context_with;
    let (mut c, _) = test_context_with(|a| {
        a.profile = crate::Profile::Es;
        a.api_gles = true;
    });
    read_fbo(&mut c, GL_RGBA8, 8, 8);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    let copy = |c: &mut Context, f| c.copy_tex_image(2, GL_TEXTURE_2D, 0, f, 0, 0, 4, 4, 0);
    // No signed normalized destinations, no RGB9_E5; sized formats need the read buffer's component sizes.
    assert_eq!(copy(&mut c, GL_RGBA8_SNORM).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(copy(&mut c, GL_RGB9_E5).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(copy(&mut c, GL_RGBA4).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(copy(&mut c, GL_RGBA32F).unwrap_err().code, GL_INVALID_OPERATION);
    // Unsized formats with fewer components, and the same sized format, are fine.
    copy(&mut c, GL_RGB).unwrap();
    copy(&mut c, GL_RGBA8).unwrap();
    copy(&mut c, GL_RG8).unwrap();
    // The desktop profiles do not check.
    let (mut core, _) = ctx();
    read_fbo(&mut core, GL_RGBA8, 8, 8);
    let t = core.gen_textures(1).unwrap()[0];
    core.bind_texture(GL_TEXTURE_2D, t).unwrap();
    core.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA4, 0, 0, 4, 4, 0).unwrap();
}

#[test]
fn copy_tex_image_into_a_level_that_reallocates_the_storage_it_reads() {
    use crate::textures::TexRef;
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 64, 64);
    c.generate_mipmap(TexRef::Bound(GL_TEXTURE_2D)).unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    let attach = |c: &mut Context, level| c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, level, Some(0), TexAttach::Tex2D, "t");
    attach(&mut c, 1).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    let before = a.created_textures().len();
    // Level 2 as 64x64 is inconsistent with the 32x32 level 1 being read: the storage is rebuilt around level 2. The
    // texture is no longer mipmap complete, so a level other than the base is no complete attachment (GL 4.6 9.4.1).
    c.copy_tex_image(2, GL_TEXTURE_2D, 2, GL_RGBA8, 0, 0, 64, 64, 0).unwrap();
    assert!(a.created_textures().len() > before);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    attach(&mut c, 2).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    assert_eq!(c.get_tex_level_parameter(TexRef::Bound(GL_TEXTURE_2D), 1, GL_TEXTURE_WIDTH).map(|v| v.len()), Ok(1));
    // The copy out of the 3D slice into another slice of the same level goes through a snapshot, not a texture
    // copy onto itself.
    let t3 = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_3D, t3).unwrap();
    c.tex_image(3, GL_TEXTURE_3D, 0, GL_RGBA8, 2, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, crate::textures::PixelSrc::None).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t3, 0, Some(0), TexAttach::Layer, "t").unwrap();
    let before = submitted(&mut c, &a).len();
    c.copy_tex_sub_image(3, GL_TEXTURE_3D, 0, 0, 0, 1, 0, 0, 2, 2).unwrap();
    let cmds = submitted(&mut c, &a);
    let onto_itself = cmds[before..].iter().any(|m| matches!(m, Command::CopyTextureToTexture { src, dst, .. } if src.texture == dst.texture && src.mip_level == dst.mip_level));
    assert!(!onto_itself);
}
