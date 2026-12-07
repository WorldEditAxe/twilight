//! Tests: the alias-group sync points of readbacks and framebuffer attachments, and `GL_GENERATE_MIPMAP` after
//! `glCopyTexSubImage*`.

use super::*;
use crate::framebuffers::TexAttach;

fn root_and_view(c: &mut Context) -> (u32, u32) {
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 4, 4, 1).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8UI, 0, 1, 0, 1).unwrap();
    (t, v)
}

fn to_texture(cmds: &[Command], id: gpu::TextureId) -> Option<usize> {
    cmds.iter().position(|c| matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == id))
}

#[test]
fn readbacks_refresh_the_copy_of_the_texture_first() {
    let (mut c, a) = test_context();
    let (t, v) = root_and_view(&mut c);
    let root = textures_of(&a)[0].0;
    // A write through the view makes the view's copy the latest.
    c.tex_sub_image(2, TexRef::Named(v), 0, (0, 0, 0), (4, 4, 1), GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, PixelSrc::Client(&[1u8; 64])).unwrap();
    let before = commands(&mut c, &a).len();
    let mut out = [0u8; 64];
    c.get_texture_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    let cmds = commands(&mut c, &a)[before..].to_vec();
    // (The readback itself is a stream read, not a command: the refresh is recorded before it is submitted.)
    assert!(to_texture(&cmds, root).is_some(), "the root's copy is refreshed: {cmds:?}");
}

#[test]
fn rendering_into_an_attached_view_makes_it_the_latest_copy() {
    let (mut c, a) = test_context();
    let (t, v) = root_and_view(&mut c);
    let root = textures_of(&a)[0].0;
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, v, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    c.clear_bufferuiv(GL_COLOR, 0, &[1, 2, 3, 4]).unwrap();
    let before = commands(&mut c, &a).len();
    let mut out = [0u8; 64];
    c.get_texture_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    let cmds = commands(&mut c, &a)[before..].to_vec();
    assert!(to_texture(&cmds, root).is_some(), "the root is refreshed from the cleared view: {cmds:?}");
    // Rendering into the view again needs no refresh of the root.
    let before = commands(&mut c, &a).len();
    c.clear_bufferuiv(GL_COLOR, 0, &[5, 6, 7, 8]).unwrap();
    let cmds = commands(&mut c, &a)[before..].to_vec();
    assert!(to_texture(&cmds, root).is_none());
}

#[test]
fn copy_tex_sub_image_regenerates_the_mipmap_of_the_base_level() {
    let (mut c, a) = test_context_with(|a| a.profile = Profile::Compatibility);
    let src = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(src), 1, GL_RGBA8, 8, 8, 1).unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_GENERATE_MIPMAP, &[1.0], ParamVariant::I).unwrap();
    rgba_image(&mut c, 8, 8, 0, 3).unwrap();
    let passes = |cmds: &[Command]| cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count();
    let before = commands(&mut c, &a).len();
    c.copy_tex_sub_image(2, GL_TEXTURE_2D, 0, 0, 0, 0, 0, 0, 4, 4).unwrap();
    assert_eq!(passes(&commands(&mut c, &a)[before..]), 3, "levels 1..3 regenerate");
    // A copy into another level does not.
    let before = commands(&mut c, &a).len();
    c.copy_tex_sub_image(2, GL_TEXTURE_2D, 1, 0, 0, 0, 0, 0, 2, 2).unwrap();
    assert_eq!(passes(&commands(&mut c, &a)[before..]), 0);
}
