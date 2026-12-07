//! Unit tests of textures and samplers over the recording test adapters (shared helpers here, the tests in
//! the submodules).

use std::sync::Arc;

use gpu::testing::NullAdapter;
use gpu::{texture_usage, Command, CommandList, TextureDimension, TextureFormat};

use super::*;
use crate::buffers::spy::{spy_context, Spy};
use crate::buffers::BufRef;
use crate::context::{test_context, test_context_with};
use crate::enums::*;
use crate::query::Value;
use crate::samplers::{sampler_desc, sampler_desc_for};
use crate::{Context, ContextAttribs, Profile};

pub(super) type Adapter = Arc<NullAdapter>;

pub(super) fn ints(v: &Values) -> Vec<i64> {
    let mut o = vec![0i64; v.len()];
    v.write_i64(&mut o);
    o
}

pub(super) fn bound(c: &mut Context, target: GLenum) -> u32 {
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(target, t).unwrap();
    t
}

pub(super) fn rgba_image(c: &mut Context, w: i32, h: i32, level: i32, fill: u8) -> GlResult<()> {
    let data = vec![fill; (w * h * 4) as usize];
    c.tex_image(2, GL_TEXTURE_2D, level, GL_RGBA8, w, h, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data))
}

/// Submits and returns every command submitted so far, flattened.
pub(super) fn commands(c: &mut Context, a: &Adapter) -> Vec<Command> {
    c.submit();
    a.submitted().into_iter().flat_map(|l: CommandList| l.commands).collect()
}

pub(super) fn upload_copies(cmds: &[Command]) -> Vec<Command> {
    cmds.iter().filter(|c| matches!(c, Command::CopyBufferToTexture { .. })).cloned().collect()
}

pub(super) fn texture_copies(cmds: &[Command]) -> Vec<Command> {
    cmds.iter().filter(|c| matches!(c, Command::CopyTextureToTexture { .. })).cloned().collect()
}

/// The textures the test created (the context's default framebuffer creates two before).
pub(super) fn textures_of(a: &Adapter) -> Vec<(gpu::TextureId, gpu::TextureDesc)> {
    a.created_textures().into_iter().skip(2).collect()
}

pub(super) fn err_code<T: std::fmt::Debug>(r: GlResult<T>) -> GLenum {
    r.unwrap_err().code
}

pub(super) fn level_param(c: &mut Context, target: GLenum, level: i32, p: GLenum) -> i64 {
    ints(&c.get_tex_level_parameter(TexRef::Bound(target), level, p).unwrap())[0]
}

mod units;
mod storage;
mod params;
mod io;
mod round2;
mod proxy;
mod compressed;
mod pack_paths;
mod fix6;
mod alias_hooks;
mod ms;
mod msmv;
mod sparse;
