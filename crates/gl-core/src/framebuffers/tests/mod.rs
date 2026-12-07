//! Unit tests of the framebuffer module over the recording `NullAdapter`.

mod blit;
mod clears;
mod default_cfg;
mod default_fb;
mod fixes;
mod ms;
mod msmv;
mod objects;
mod reads;
mod split;
mod status;

use std::sync::Arc;

use gpu::testing::NullAdapter;
use gpu::Command;

use crate::context::test_context;
use crate::enums::*;
use crate::formats::default_transfer_format;
use crate::textures::PixelSrc;
use crate::types::GLenum;
use crate::Context;

pub(super) type Ctx = (Context, Arc<NullAdapter>);

pub(super) fn ctx() -> Ctx {
    test_context()
}

/// A 2D texture of `fmt` and `w` x `h` (level 0), left bound.
pub(super) fn tex2d(c: &mut Context, fmt: GLenum, w: i32, h: i32) -> u32 {
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    let (f, ty) = default_transfer_format(fmt);
    c.tex_image(2, GL_TEXTURE_2D, 0, fmt, w, h, 1, 0, f, ty, PixelSrc::None).unwrap();
    t
}

/// A framebuffer with the texture attached as `GL_COLOR_ATTACHMENT0`, bound to `GL_FRAMEBUFFER`.
pub(super) fn fbo_with(c: &mut Context, texture: u32) -> u32 {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0, Some(0), crate::framebuffers::TexAttach::Tex2D, "t").unwrap();
    f
}

/// A bound renderbuffer with storage.
pub(super) fn rbo(c: &mut Context, fmt: GLenum, w: i32, h: i32) -> u32 {
    let r = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, fmt, w, h, "t").unwrap();
    r
}

/// Flushes and returns every command submitted so far.
pub(super) fn submitted(c: &mut Context, a: &NullAdapter) -> Vec<Command> {
    c.flush();
    a.submitted().into_iter().flat_map(|l| l.commands).collect()
}
