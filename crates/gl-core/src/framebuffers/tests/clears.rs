//! Clears of framebuffer objects: several targets, integer formats, masks, layers, sizes, validation.

use gpu::LoadOp;

use super::*;
use crate::framebuffers::TexAttach;

fn pass(cmds: &[Command], n: usize) -> gpu::RenderPassDesc {
    cmds.iter()
        .filter_map(|c| if let Command::BeginRenderPass(p) = c { Some(p.clone()) } else { None })
        .nth(n)
        .unwrap_or_else(|| panic!("no pass {n}: {cmds:?}"))
}

fn draws(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::Draw { .. })).count()
}

fn attach(c: &mut Context, point: GLenum, t: u32) {
    c.framebuffer_texture_target(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
}

#[test]
fn disabled_draw_buffers_preserve_attachment_dimensions() {
    let (mut c, _) = ctx();
    let texture = tex2d(&mut c, GL_RGBA8, 8, 4);
    fbo_with(&mut c, texture);
    c.draw_buffer(GL_NONE).unwrap();
    let targets = c.draw_targets().unwrap();
    assert_eq!((targets.width, targets.height), (8, 4));
    assert!(targets.colors.is_empty());
    let render = c.draw_render_targets().unwrap();
    assert_eq!((render.width, render.height), (8, 4));
    assert!(render.colors[0].as_ref().unwrap().no_write);
}

#[test]
fn clearing_a_framebuffer_object_is_a_load_op_of_its_view() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t);
    c.clear_color(0.5, 0.25, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.len(), 2);
    let p = pass(&cmds, 0);
    let att = p.color[0].unwrap();
    assert_eq!(att.load, LoadOp::Clear([0.5, 0.25, 0.0, 1.0]));
    assert!(p.depth_stencil.is_none());
    // The view is of this texture's level 0.
    let views = a.created_views();
    let (_, tex, desc) = views.iter().find(|(v, _, _)| *v == att.view).unwrap();
    assert_eq!((desc.base_mip_level, desc.mip_level_count), (0, Some(1)));
    assert!(a.created_textures().iter().any(|(id, _)| id == tex));
}

#[test]
fn several_draw_buffers_clear_in_one_pass() {
    let (mut c, a) = ctx();
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t0);
    let t1 = tex2d(&mut c, GL_RGBA16F, 8, 8);
    attach(&mut c, GL_COLOR_ATTACHMENT1, t1);
    let t2 = tex2d(&mut c, GL_RGBA8, 8, 8);
    attach(&mut c, GL_COLOR_ATTACHMENT2, t2);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_NONE, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT1]).unwrap();
    c.clear_color(1.0, 0.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let p = pass(&cmds, 0);
    assert_eq!(p.color.len(), 4);
    assert!(p.color[1].is_none());
    for i in [0, 2, 3] {
        assert_eq!(p.color[i].unwrap().load, LoadOp::Clear([1.0, 0.0, 0.0, 1.0]), "slot {i}");
    }
    assert_eq!(draws(&cmds), 0);
    // glClearBufferfv of draw buffer 3 only: the other targets stay loaded.
    let (mut c, a) = ctx();
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t0);
    let t1 = t1_of(&mut c);
    attach(&mut c, GL_COLOR_ATTACHMENT1, t1);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    c.clear_bufferfv(GL_COLOR, 1, &[0.0, 1.0, 0.0, 1.0]).unwrap();
    let p = pass(&submitted(&mut c, &a), 0);
    assert_eq!(p.color[0].unwrap().load, LoadOp::Load);
    assert_eq!(p.color[1].unwrap().load, LoadOp::Clear([0.0, 1.0, 0.0, 1.0]));
}

fn t1_of(c: &mut Context) -> u32 {
    tex2d(c, GL_RGBA8, 8, 8)
}

#[test]
fn integer_buffers_clear_with_integer_values() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA32I, 4, 4);
    fbo_with(&mut c, t);
    let u = tex2d(&mut c, GL_R8UI, 4, 4);
    attach(&mut c, GL_COLOR_ATTACHMENT1, u);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    c.clear_bufferiv(GL_COLOR, 0, &[-5, 7, i32::MIN, 3]).unwrap();
    c.clear_bufferuiv(GL_COLOR, 1, &[200, 0, 0, 1]).unwrap();
    let cmds = submitted(&mut c, &a);
    let p = pass(&cmds, 0);
    assert_eq!(p.color[0].unwrap().load, LoadOp::Clear([-5.0, 7.0, f64::from(i32::MIN), 3.0]));
    assert_eq!(p.color[1].unwrap().load, LoadOp::Clear([200.0, 0.0, 0.0, 1.0]));
    assert_eq!(draws(&cmds), 0);
    // glClear converts the clear color to the buffer's type: the normalized fixed-point value of the channel.
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_R16I, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color(-2.7, 0.0, 0.0, 0.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&submitted(&mut c, &a), 0).color[0].unwrap().load, LoadOp::Clear([-32767.0, 0.0, 0.0, 0.0]));
}

#[test]
fn partial_integer_clears_draw_a_quad_with_integer_slots() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RG32UI, 8, 8);
    fbo_with(&mut c, t);
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(1, 2, 3, 4).unwrap();
    c.clear_bufferuiv(GL_COLOR, 0, &[9, 8, 7, 6]).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(pass(&cmds, 0).color[0].unwrap().load, LoadOp::Load);
    assert!(cmds.contains(&Command::SetScissorRect { x: 1, y: 2, width: 3, height: 4 }));
    assert_eq!(draws(&cmds), 1);
    assert!(a.shaders().iter().any(|s| s.contains("u32")), "{:?}", a.shaders());
}

#[test]
fn differently_colored_partial_clears_draw_one_quad_per_value() {
    let (mut c, a) = ctx();
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t0);
    let t1 = tex2d(&mut c, GL_RGBA8, 8, 8);
    attach(&mut c, GL_COLOR_ATTACHMENT1, t1);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    c.color_mask(true, true, false, true);
    c.clear_bufferfv(GL_COLOR, 0, &[1.0, 0.0, 0.0, 1.0]).unwrap();
    c.clear_bufferfv(GL_COLOR, 1, &[0.0, 1.0, 0.0, 1.0]).unwrap();
    let cmds = submitted(&mut c, &a);
    // Both clears are quads in the one pass.
    assert_eq!(draws(&cmds), 2);
    assert_eq!(cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count(), 1);
}

#[test]
fn depth_and_stencil_clears_of_a_framebuffer_object() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t);
    let r = rbo(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, r).unwrap();
    c.clear_depth(0.25);
    c.clear_stencil(7);
    c.clear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let ds = pass(&cmds, 1).depth_stencil.unwrap();
    assert_eq!(ds.depth, Some((LoadOp::Clear(0.25), true)));
    assert_eq!(ds.stencil, Some((LoadOp::Clear(7), true)));
    // glClearBufferfi.
    c.clear_bufferfi(GL_DEPTH_STENCIL, 0, 0.5, 9).unwrap();
    let cmds = submitted(&mut c, &a);
    let ds = pass(&cmds, 2).depth_stencil.unwrap();
    assert_eq!((ds.depth, ds.stencil), (Some((LoadOp::Clear(0.5), true)), Some((LoadOp::Clear(9), true))));
    // glClearBufferfv(GL_DEPTH) leaves the stencil loaded; glClearBufferiv(GL_STENCIL) the depth.
    c.clear_bufferfv(GL_DEPTH, 0, &[0.75]).unwrap();
    c.clear_bufferiv(GL_STENCIL, 0, &[0x1FF]).unwrap();
    let cmds = submitted(&mut c, &a);
    let ds = pass(&cmds, 3).depth_stencil.unwrap();
    assert_eq!((ds.depth, ds.stencil), (Some((LoadOp::Clear(0.75), true)), Some((LoadOp::Clear(0xFF), true))));
    // Named variants clear a framebuffer that is not bound.
    let f = c.draw_framebuffer_name();
    c.bind_framebuffer(GL_FRAMEBUFFER, 0).unwrap();
    c.clear_named_framebufferfi(f, GL_DEPTH_STENCIL, 0, 1.0, 0).unwrap();
    c.clear_named_framebufferfv(f, GL_COLOR, 0, &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let cmds = submitted(&mut c, &a);
    let ds = pass(&cmds, 4).depth_stencil.unwrap();
    assert_eq!(ds.depth, Some((LoadOp::Clear(1.0), true)));
    assert_eq!(pass(&cmds, 4).color[0].unwrap().load, LoadOp::Clear([1.0, 1.0, 1.0, 1.0]));
}

#[test]
fn clear_buffer_validation() {
    let (mut c, a) = ctx();
    let e = |r: crate::GlResult<()>| r.unwrap_err().code;
    assert_eq!(e(c.clear_bufferfv(GL_STENCIL, 0, &[0.0])), GL_INVALID_ENUM);
    assert_eq!(e(c.clear_bufferiv(GL_DEPTH, 0, &[0])), GL_INVALID_ENUM);
    assert_eq!(e(c.clear_bufferuiv(GL_DEPTH, 0, &[0])), GL_INVALID_ENUM);
    assert_eq!(e(c.clear_bufferfv(GL_COLOR, 8, &[0.0; 4])), GL_INVALID_VALUE);
    assert_eq!(e(c.clear_bufferfv(GL_COLOR, -1, &[0.0; 4])), GL_INVALID_VALUE);
    assert_eq!(e(c.clear_bufferfv(GL_DEPTH, 1, &[0.0])), GL_INVALID_VALUE);
    assert_eq!(e(c.clear_bufferfi(GL_DEPTH, 0, 0.0, 0)), GL_INVALID_ENUM);
    assert_eq!(e(c.clear_bufferfi(GL_DEPTH_STENCIL, 1, 0.0, 0)), GL_INVALID_VALUE);
    assert_eq!(e(c.clear_named_framebufferfv(77, GL_COLOR, 0, &[0.0; 4])), GL_INVALID_OPERATION);
    // An incomplete framebuffer.
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    assert_eq!(e(c.clear(GL_COLOR_BUFFER_BIT)), GL_INVALID_FRAMEBUFFER_OPERATION);
    assert_eq!(e(c.clear_bufferfv(GL_COLOR, 0, &[0.0; 4])), GL_INVALID_FRAMEBUFFER_OPERATION);
    // Rasterizer discard skips the clear but not the validation.
    c.enable(GL_RASTERIZER_DISCARD).unwrap();
    c.clear_bufferfv(GL_COLOR, 0, &[0.0; 4]).unwrap();
    assert_eq!(e(c.clear_bufferfv(GL_COLOR, 9, &[0.0; 4])), GL_INVALID_VALUE);
    assert!(submitted(&mut c, &a).is_empty());
}

#[test]
fn clearing_a_draw_buffer_without_an_attachment_does_nothing() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    c.clear_bufferfv(GL_COLOR, 3, &[1.0; 4]).unwrap();
    c.clear_bufferfv(GL_DEPTH, 0, &[1.0]).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
    c.draw_buffer(GL_NONE).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
}

#[test]
fn hidden_alpha_is_never_cleared() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGB8, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color(0.1, 0.2, 0.3, 0.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    // The clear value has alpha 1.
    let cmds = submitted(&mut c, &a);
    let last = cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count() - 1;
    assert_eq!(pass(&cmds, last).color[0].unwrap().load, LoadOp::Clear([0.1f32 as f64, 0.2f32 as f64, 0.3f32 as f64, 1.0]));
    // With the red write mask off the RGB format's full mask is incomplete: a quad draws.
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGB8, 4, 4);
    fbo_with(&mut c, t);
    c.color_mask(false, true, true, false);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(draws(&submitted(&mut c, &a)), 1);
    // Alpha masked off does not matter for an RGB format.
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGB8, 4, 4);
    fbo_with(&mut c, t);
    c.color_mask(true, true, true, false);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(draws(&submitted(&mut c, &a)), 0);
}

#[test]
fn layered_attachments_clear_every_layer() {
    let (mut c, a) = ctx();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D_ARRAY, t).unwrap();
    c.tex_image(3, GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 4, 4, 3, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, None, TexAttach::Texture, "t").unwrap();
    c.clear_color(1.0, 1.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let passes: Vec<_> = cmds.iter().filter_map(|c| if let Command::BeginRenderPass(p) = c { Some(p.clone()) } else { None }).collect();
    assert_eq!(passes.len(), 3, "{cmds:?}");
    let views = a.created_views();
    let layers: Vec<u32> = passes.iter().map(|p| views.iter().find(|(v, _, _)| *v == p.color[0].unwrap().view).unwrap().2.base_array_layer).collect();
    assert_eq!(layers, vec![0, 1, 2]);
    // A 3D texture: one 3D view, the slice picks the layer.
    let (mut c, a) = ctx();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_3D, t).unwrap();
    c.tex_image(3, GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 5, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, None, TexAttach::Texture, "t").unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let slices: Vec<Option<u32>> = cmds.iter().filter_map(|c| if let Command::BeginRenderPass(p) = c { Some(p.color[0].unwrap().depth_slice) } else { None }).collect();
    assert_eq!(slices, vec![Some(0), Some(1), Some(2), Some(3), Some(4)]);
    // A single slice attached with glFramebufferTexture3D.
    let (mut c, a) = ctx();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_3D, t).unwrap();
    c.tex_image(3, GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 5, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, t, 0, Some(3), TexAttach::Tex3D, "t").unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(pass(&cmds, 0).color[0].unwrap().depth_slice, Some(3));
    assert_eq!(cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count(), 1);
}

#[test]
fn attachments_of_different_sizes_clear_in_passes_of_their_own() {
    let (mut c, a) = ctx();
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t0);
    let t1 = tex2d(&mut c, GL_RGBA8, 4, 4);
    attach(&mut c, GL_COLOR_ATTACHMENT1, t1);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    c.clear_color(1.0, 0.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    // The framebuffer is the 4x4 intersection: the 8x8 target is cleared in the part inside (a quad).
    let n = cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count();
    assert_eq!(n, 2, "{cmds:?}");
    assert_eq!(draws(&cmds), 1);
    assert!(cmds.contains(&Command::SetScissorRect { x: 0, y: 0, width: 4, height: 4 }));
}

#[test]
fn multisample_attachments_clear_with_their_sample_count() {
    let (mut c, a) = ctx();
    let r = rbo(&mut c, GL_RGBA8, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8, "t").unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r).unwrap();
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(0, 0, 2, 2).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(draws(&submitted(&mut c, &a)), 1);
    assert_eq!(c.draw_targets().unwrap().samples, 4);
}
