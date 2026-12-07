//! Phase-2 review fixes: separate depth / stencil renderbuffers, per-buffer write masks and indexed state,
//! integer clear colors, INTEL_blackhole_render, compatibility color clamps, hidden alpha of copies, read
//! destinations, depth reads into pack buffers and the argument overflow cases.

use gpu::{LoadOp, Resource, TextureAspect, TextureFormat};

use super::*;
use crate::buffers::BufRef;
use crate::context::test_context_with;
use crate::framebuffers::TexAttach;
use crate::query::Value;
use crate::textures::PixelDst;
use crate::{GlResult, Profile};

fn code<T: std::fmt::Debug>(r: GlResult<T>) -> GLenum {
    r.unwrap_err().code
}

fn new_fbo(c: &mut Context) -> u32 {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    f
}

fn attach_rb(c: &mut Context, point: GLenum, rb: u32) {
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, point, GL_RENDERBUFFER, rb).unwrap();
}

fn attach_tex(c: &mut Context, point: GLenum, t: u32) {
    c.framebuffer_texture_target(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
}

fn status(c: &mut Context) -> GLenum {
    c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap()
}

fn pass(cmds: &[Command], n: usize) -> gpu::RenderPassDesc {
    cmds.iter()
        .filter_map(|c| if let Command::BeginRenderPass(p) = c { Some(p.clone()) } else { None })
        .nth(n)
        .unwrap_or_else(|| panic!("no pass {n}: {cmds:?}"))
}

fn draws(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::Draw { .. })).count()
}

/// The commands submitted since the last call (`mark` counts the command lists seen).
fn since(c: &mut Context, a: &gpu::testing::NullAdapter, mark: &mut usize) -> Vec<Command> {
    c.flush();
    let lists = a.submitted();
    let new = lists[*mark..].iter().flat_map(|l| l.commands.clone()).collect();
    *mark = lists.len();
    new
}

fn value(c: &mut Context, pname: GLenum) -> Vec<Value> {
    c.get(pname).unwrap().as_slice().to_vec()
}

// -- F1: EXT aliases and glFramebufferTextureFaceARB, F17 bind order

#[test]
fn bind_framebuffer_reports_the_name_before_the_target() {
    let (mut c, _) = ctx();
    assert_eq!(code(c.bind_framebuffer(0x1234, 0xDEAD)), GL_INVALID_OPERATION);
    let f = c.gen_framebuffers(1).unwrap()[0];
    assert!(!c.is_framebuffer(f));
    assert_eq!(code(c.bind_framebuffer(0x1234, f)), GL_INVALID_ENUM);
    // The name counts as bound even though the command failed.
    assert!(c.is_framebuffer(f));
    assert_eq!(c.draw_framebuffer_name(), 0);
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    assert_eq!((c.draw_framebuffer_name(), c.read_framebuffer_name()), (0, f));
}

#[test]
fn texture_face_attaches_one_cube_face() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let cube = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_CUBE_MAP, cube).unwrap();
    for face in 0..6 {
        let (f, ty) = default_transfer_format(GL_RGBA8);
        c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL_RGBA8, 4, 4, 1, 0, f, ty, PixelSrc::None).unwrap();
    }
    assert_eq!(code(c.framebuffer_texture_face(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, cube, 0, GL_TEXTURE_2D)), GL_INVALID_ENUM);
    c.framebuffer_texture_face(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, cube, 0, GL_TEXTURE_CUBE_MAP_POSITIVE_Z).unwrap();
    let face = c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE).unwrap();
    assert_eq!(face as u32, GL_TEXTURE_CUBE_MAP_POSITIVE_Z);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // A texture that is not a cube map.
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    assert_eq!(code(c.framebuffer_texture_face(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, GL_TEXTURE_CUBE_MAP_POSITIVE_X)), GL_INVALID_OPERATION);
    // Detaching.
    c.framebuffer_texture_face(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, 0, GL_TEXTURE_CUBE_MAP_POSITIVE_X).unwrap();
}

// -- F5: separate depth and stencil renderbuffers

#[test]
fn separate_depth_and_stencil_renderbuffers_are_complete() {
    let (mut c, a) = ctx();
    let mut m = 0;
    new_fbo(&mut c);
    let color = rbo(&mut c, GL_RGBA8, 4, 4);
    let d = rbo(&mut c, GL_DEPTH_COMPONENT24, 4, 4);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, color);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, s);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // One combined storage was created and the old contents copied into it (depth by a blit, stencil by a blit).
    assert!(a.created_textures().iter().any(|(_, d)| d.format == TextureFormat::Depth24PlusStencil8 && (d.size.width, d.size.height) == (4, 4)));
    let cmds = since(&mut c, &a, &mut m);
    assert!(draws(&cmds) >= 2, "{cmds:?}");
    // Queries still report the formats the application chose.
    assert_eq!(c.get_named_renderbuffer_parameter(d, GL_RENDERBUFFER_DEPTH_SIZE).unwrap(), 24);
    assert_eq!(c.get_named_renderbuffer_parameter(d, GL_RENDERBUFFER_STENCIL_SIZE).unwrap(), 0);
    assert_eq!(c.get_named_renderbuffer_parameter(d, GL_RENDERBUFFER_INTERNAL_FORMAT).unwrap() as u32, GL_DEPTH_COMPONENT24);
    assert_eq!(c.get_named_renderbuffer_parameter(s, GL_RENDERBUFFER_DEPTH_SIZE).unwrap(), 0);
    assert_eq!(c.get_named_renderbuffer_parameter(s, GL_RENDERBUFFER_STENCIL_SIZE).unwrap(), 8);
    let size = |c: &mut Context, point, pname| c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, point, pname).unwrap();
    assert_eq!(size(&mut c, GL_DEPTH_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE), 24);
    assert_eq!(size(&mut c, GL_DEPTH_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE), 0);
    assert_eq!(size(&mut c, GL_STENCIL_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE), 8);
    assert_eq!(size(&mut c, GL_STENCIL_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE), 0);
    // One pass clears both aspects of the shared texture.
    c.clear_depth(0.5);
    c.clear_stencil(7);
    c.clear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    let ds = pass(&cmds, 0).depth_stencil.unwrap();
    assert_eq!((ds.depth, ds.stencil), (Some((LoadOp::Clear(0.5), true)), Some((LoadOp::Clear(7), true))));
    // Status checks after the merge are plain.
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    assert!(since(&mut c, &a, &mut m).is_empty());
}

#[test]
fn merged_storage_lives_until_both_renderbuffers_are_gone() {
    let (mut c, a) = ctx();
    let mut m = 0;
    new_fbo(&mut c);
    let d = rbo(&mut c, GL_DEPTH_COMPONENT24, 4, 4);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, s);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    let merged = a.created_textures().into_iter().rev().find(|(_, d)| d.format == TextureFormat::Depth24PlusStencil8).unwrap().0;
    let _ = since(&mut c, &a, &mut m);
    let released = |a: &gpu::testing::NullAdapter| a.released().contains(&Resource::Texture(merged));
    // Detach and delete one: the shared texture stays.
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0).unwrap();
    c.delete_renderbuffers(&[d]);
    let _ = since(&mut c, &a, &mut m);
    assert!(!released(&a));
    // New storage for the other one gives it a storage of its own, and the shared texture goes.
    c.bind_renderbuffer(GL_RENDERBUFFER, s).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_STENCIL_INDEX8, 8, 8, "t").unwrap();
    let _ = since(&mut c, &a, &mut m);
    assert!(released(&a));
    assert_eq!(c.get_named_renderbuffer_parameter(s, GL_RENDERBUFFER_STENCIL_SIZE).unwrap(), 8);
}

#[test]
fn separate_renderbuffers_of_different_sizes_are_complete_and_render_through_a_stand_in() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let d = rbo(&mut c, GL_DEPTH_COMPONENT24, 4, 4);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 8, 8);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, s);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    let t = c.draw_targets().unwrap();
    assert_eq!((t.width, t.height), (4, 4));
    assert_eq!(t.proxies.len(), 2);
    // A depth texture with a stencil renderbuffer is not merged either: complete as well.
    let t = tex2d(&mut c, GL_DEPTH_COMPONENT24, 4, 4);
    let s4 = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    attach_tex(&mut c, GL_DEPTH_ATTACHMENT, t);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, s4);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
}

#[test]
fn a_depth_stencil_renderbuffer_with_a_stencil_one_merges_too() {
    let (mut c, a) = ctx();
    new_fbo(&mut c);
    let d = rbo(&mut c, GL_DEPTH24_STENCIL8, 4, 4);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, s);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // The depth is copied from the depth aspect of the first one.
    let views = a.created_views();
    assert!(views.iter().any(|(_, _, v)| v.aspect == gpu::TextureAspect::DepthOnly));
    assert!(views.iter().any(|(_, _, v)| v.aspect == gpu::TextureAspect::StencilOnly));
}

// -- F12 is in gl-api (a null pointer with a zero count)

// -- F7: per-buffer color masks, separate stencil masks, indexed enables and scissors

#[test]
fn color_masks_are_per_draw_buffer() {
    let (mut c, a) = ctx();
    let mut m = 0;
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t0);
    let t1 = tex2d(&mut c, GL_RGBA8, 8, 8);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT1, t1);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    assert_eq!(code(c.color_mask_indexed(8, true, true, true, true)), GL_INVALID_VALUE);
    c.color_mask_indexed(1, false, false, false, false).unwrap();
    c.clear_color(0.25, 0.5, 0.75, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    // Draw buffer 0 clears by its load op; buffer 1 is fully masked: untouched.
    let p = pass(&cmds, 0);
    assert_eq!(p.color[0].unwrap().load, LoadOp::Clear([0.25, 0.5, 0.75, 1.0]));
    assert_eq!(p.color[1].unwrap().load, LoadOp::Load);
    assert_eq!(draws(&cmds), 0);
    // A partial mask on buffer 1 draws a quad for it only.
    c.color_mask_indexed(1, true, false, true, false).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    assert_eq!(pass(&cmds, 0).color[1].unwrap().load, LoadOp::Load);
    assert_eq!(draws(&cmds), 1);
    // glColorMask sets every buffer; the queries read them back.
    c.color_mask(true, true, true, false);
    assert_eq!(c.get_indexed(GL_COLOR_WRITEMASK, 1).unwrap().as_slice(), &[Value::Bool(true), Value::Bool(true), Value::Bool(true), Value::Bool(false)]);
    assert_eq!(c.get_indexed(GL_COLOR_WRITEMASK, 7).unwrap().len(), 4);
    assert_eq!(code(c.get_indexed(GL_COLOR_WRITEMASK, 8)), GL_INVALID_VALUE);
    c.color_mask_indexed(0, false, true, false, true).unwrap();
    assert_eq!(value(&mut c, GL_COLOR_WRITEMASK), vec![Value::Bool(false), Value::Bool(true), Value::Bool(false), Value::Bool(true)]);
}

#[test]
fn stencil_clears_use_the_front_write_mask() {
    let (mut c, a) = ctx();
    let mut m = 0;
    new_fbo(&mut c);
    let ds = rbo(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    attach_rb(&mut c, GL_DEPTH_STENCIL_ATTACHMENT, ds);
    let _ = since(&mut c, &a, &mut m);
    assert_eq!(code(c.stencil_mask_separate(GL_NONE, 0)), GL_INVALID_ENUM);
    c.stencil_mask_separate(GL_BACK, 0).unwrap();
    assert_eq!(value(&mut c, GL_STENCIL_BACK_WRITEMASK), vec![Value::Mask(0)]);
    assert_eq!(value(&mut c, GL_STENCIL_WRITEMASK), vec![Value::Mask(u32::MAX)]);
    c.clear_stencil(5);
    c.clear(GL_STENCIL_BUFFER_BIT).unwrap();
    // The back mask does not matter: a plain load-op clear.
    let cmds = since(&mut c, &a, &mut m);
    assert_eq!(pass(&cmds, 0).depth_stencil.unwrap().stencil, Some((LoadOp::Clear(5), true)));
    assert_eq!(draws(&cmds), 0);
    // The front mask: all zero clears nothing, partial draws.
    c.stencil_mask_separate(GL_FRONT, 0).unwrap();
    c.clear(GL_STENCIL_BUFFER_BIT).unwrap();
    assert!(since(&mut c, &a, &mut m).is_empty());
    c.stencil_mask_separate(GL_FRONT, 0x0F).unwrap();
    c.clear(GL_STENCIL_BUFFER_BIT).unwrap();
    assert_eq!(draws(&since(&mut c, &a, &mut m)), 1);
    // glStencilMask sets both.
    c.stencil_mask(0x3);
    assert_eq!(value(&mut c, GL_STENCIL_BACK_WRITEMASK), vec![Value::Mask(3)]);
    c.stencil_mask_separate(GL_FRONT_AND_BACK, u32::MAX).unwrap();
    assert_eq!(value(&mut c, GL_STENCIL_BACK_WRITEMASK), vec![Value::Mask(u32::MAX)]);
}

#[test]
fn indexed_enables() {
    let (mut c, _) = ctx();
    assert_eq!(c.is_enabled_indexed(GL_BLEND, 3), Ok(false));
    c.enable_indexed(GL_BLEND, 3, true).unwrap();
    assert_eq!(c.is_enabled_indexed(GL_BLEND, 3), Ok(true));
    assert_eq!(c.is_enabled_indexed(GL_BLEND, 2), Ok(false));
    // Index 0 is the plain capability.
    assert_eq!(c.is_enabled(GL_BLEND), Ok(false));
    c.enable_indexed(GL_BLEND, 0, true).unwrap();
    assert_eq!(c.is_enabled(GL_BLEND), Ok(true));
    // Disabling the plain capability disables every index; enabling enables all.
    c.disable(GL_BLEND).unwrap();
    assert_eq!(c.is_enabled_indexed(GL_BLEND, 3), Ok(false));
    c.enable(GL_BLEND).unwrap();
    assert_eq!(c.is_enabled_indexed(GL_BLEND, 7), Ok(true));
    assert_eq!(c.get_indexed(GL_BLEND, 7).unwrap().as_slice(), &[Value::Bool(true)]);
    c.enable_indexed(GL_BLEND, 7, false).unwrap();
    assert_eq!(c.get_indexed(GL_BLEND, 7).unwrap().as_slice(), &[Value::Bool(false)]);
    assert_eq!(code(c.enable_indexed(GL_BLEND, 8, true)), GL_INVALID_VALUE);
    assert_eq!(code(c.is_enabled_indexed(GL_BLEND, 8)), GL_INVALID_VALUE);
    assert_eq!(code(c.enable_indexed(GL_DEPTH_TEST, 0, true)), GL_INVALID_ENUM);
    assert_eq!(code(c.is_enabled_indexed(GL_DEPTH_TEST, 0)), GL_INVALID_ENUM);
    assert_eq!(code(c.enable_indexed(GL_SCISSOR_TEST, 16, true)), GL_INVALID_VALUE);
    // Scissor tests: 16 indices.
    c.enable_indexed(GL_SCISSOR_TEST, 15, true).unwrap();
    assert_eq!(c.is_enabled_indexed(GL_SCISSOR_TEST, 15), Ok(true));
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(false));
    c.enable_indexed(GL_SCISSOR_TEST, 0, true).unwrap();
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(true));
    c.enable_indexed(GL_SCISSOR_TEST, 0, false).unwrap();
    assert_eq!(c.is_enabled(GL_SCISSOR_TEST), Ok(false));
    assert_eq!(c.get_indexed(GL_SCISSOR_TEST, 15).unwrap().as_slice(), &[Value::Bool(true)]);
    assert_eq!(code(c.get_indexed(GL_SCISSOR_TEST, 16)), GL_INVALID_VALUE);
}

#[test]
fn scissor_boxes_are_indexed_and_index_0_clips_clears() {
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t);
    let boxes = |c: &mut Context, i| c.get_indexed(GL_SCISSOR_BOX, i).unwrap().as_slice().iter().map(|v| if let Value::Int(i) = v { *i } else { -1 }).collect::<Vec<_>>();
    // glScissor sets every index.
    c.scissor(1, 2, 3, 4).unwrap();
    assert_eq!(boxes(&mut c, 9), vec![1, 2, 3, 4]);
    c.scissor_indexed(9, 5, 6, 7, 8).unwrap();
    assert_eq!(boxes(&mut c, 9), vec![5, 6, 7, 8]);
    assert_eq!(boxes(&mut c, 0), vec![1, 2, 3, 4]);
    assert_eq!(value(&mut c, GL_SCISSOR_BOX), vec![Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)]);
    assert_eq!(code(c.scissor_indexed(16, 0, 0, 1, 1)), GL_INVALID_VALUE);
    assert_eq!(code(c.scissor_indexed(0, 0, 0, -1, 1)), GL_INVALID_VALUE);
    assert_eq!(code(c.get_indexed(GL_SCISSOR_BOX, 16)), GL_INVALID_VALUE);
    // The array form.
    c.scissor_array(2, 2, &[10, 11, 12, 13, 20, 21, 22, 23]).unwrap();
    assert_eq!(boxes(&mut c, 3), vec![20, 21, 22, 23]);
    assert_eq!(code(c.scissor_array(15, 2, &[0; 8])), GL_INVALID_VALUE);
    assert_eq!(code(c.scissor_array(0, -1, &[])), GL_INVALID_VALUE);
    assert_eq!(code(c.scissor_array(0, 1, &[0, 0, 1, -1])), GL_INVALID_VALUE);
    // Index 0 clips the clear when the scissor test of index 0 is on; other indices do not.
    c.scissor_indexed(0, 2, 2, 3, 3).unwrap();
    c.enable_indexed(GL_SCISSOR_TEST, 1, true).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(draws(&since(&mut c, &a, &mut m)), 0);
    c.enable_indexed(GL_SCISSOR_TEST, 0, true).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    assert!(cmds.contains(&Command::SetScissorRect { x: 2, y: 2, width: 3, height: 3 }), "{cmds:?}");
}

// -- F6: integer clear colors

#[test]
fn integer_clear_colors_feed_glclear_of_integer_buffers() {
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA16I, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color(1.5, 0.0, 0.0, 0.0);
    c.clear_color_ii(-3, 70000, 5, i32::MIN);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([-3.0, 70000.0, 5.0, i32::MIN as f64]));
    // Unsigned: the same patterns.
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA32UI, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color_iui(u32::MAX, 2, 3, 4);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([u32::MAX as f64, 2.0, 3.0, 4.0]));
    // glClearColor returns to the floating-point value, which an integer buffer takes as its normalized fixed-point
    // value (clamped to the channel's range).
    c.clear_color(7.0, 0.0, 0.0, 0.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([u32::MAX as f64, 0.0, 0.0, 0.0]));
    // Float buffers take the values as floats.
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color_ii(1, 0, 0, 1);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(value(&mut c, GL_COLOR_CLEAR_VALUE).len(), 4);
}

#[test]
fn float_clear_color_of_integer_buffers_is_the_normalized_value() {
    // 8-bit signed: 1.0 clears to 127 (what Piglit's ext_shader_framebuffer_fetch integer tests expect, as Mesa does).
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA8I, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color(0.0, 0.0, 1.0, 0.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([0.0, 0.0, 127.0, 0.0]));
    // Unsigned 8-bit: 255; out-of-range values clamp.
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA8UI, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color(0.0, 0.5, 2.0, -1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([0.0, 128.0, 255.0, 0.0]));
    // 16-bit signed: negative values scale too.
    let (mut c, a) = ctx();
    let mut m = 0;
    let t = tex2d(&mut c, GL_RGBA16I, 4, 4);
    fbo_with(&mut c, t);
    c.clear_color(-1.0, 0.5, 1.0, 0.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert_eq!(pass(&since(&mut c, &a, &mut m), 0).color[0].unwrap().load, LoadOp::Clear([-32767.0, 16384.0, 32767.0, 0.0]));
}

// -- F8: INTEL_blackhole_render

#[test]
fn blackhole_render_skips_clears_and_blits() {
    let (mut c, a) = ctx();
    let mut m = 0;
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    let f0 = fbo_with(&mut c, t0);
    let t1 = tex2d(&mut c, GL_RGBA8, 8, 8);
    let f1 = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f1).unwrap();
    c.framebuffer_texture_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t1, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    assert_eq!(c.is_enabled(GL_BLACKHOLE_RENDER_INTEL), Ok(false));
    c.enable(GL_BLACKHOLE_RENDER_INTEL).unwrap();
    assert_eq!(c.is_enabled(GL_BLACKHOLE_RENDER_INTEL), Ok(true));
    assert_eq!(value(&mut c, GL_BLACKHOLE_RENDER_INTEL), vec![Value::Bool(true)]);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    c.clear_bufferfv(GL_COLOR, 0, &[1.0; 4]).unwrap();
    c.clear_bufferiv(GL_COLOR, 0, &[1; 4]).unwrap();
    // (Not even the argument check runs.)
    c.clear_bufferfv(0x1234, 0, &[1.0; 4]).unwrap();
    c.clear_bufferfi(GL_DEPTH_STENCIL, 0, 1.0, 0).unwrap();
    c.clear_named_framebufferfv(f0, GL_COLOR, 0, &[1.0; 4]).unwrap();
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    c.blit_named_framebuffer(f1, f0, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    assert!(since(&mut c, &a, &mut m).is_empty());
    // A named blit still validates the names.
    assert_eq!(code(c.blit_named_framebuffer(999, f0, [0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_OPERATION);
    c.disable(GL_BLACKHOLE_RENDER_INTEL).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    assert!(!since(&mut c, &a, &mut m).is_empty());
    // Core and compatibility only.
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(code(es.enable(GL_BLACKHOLE_RENDER_INTEL)), GL_INVALID_ENUM);
    assert_eq!(code(es.is_enabled(GL_BLACKHOLE_RENDER_INTEL)), GL_INVALID_ENUM);
    assert_eq!(code(es.get(GL_BLACKHOLE_RENDER_INTEL)), GL_INVALID_ENUM);
}

// -- FClamp

#[test]
fn compatibility_color_clamps_are_stored() {
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    assert_eq!(value(&mut c, GL_CLAMP_VERTEX_COLOR), vec![Value::Enum(GL_TRUE)]);
    assert_eq!(value(&mut c, GL_CLAMP_FRAGMENT_COLOR), vec![Value::Enum(GL_FIXED_ONLY)]);
    c.clamp_color(GL_CLAMP_VERTEX_COLOR, GL_FALSE).unwrap();
    c.clamp_color(GL_CLAMP_FRAGMENT_COLOR, GL_TRUE).unwrap();
    assert_eq!(value(&mut c, GL_CLAMP_VERTEX_COLOR), vec![Value::Enum(GL_FALSE)]);
    assert_eq!(value(&mut c, GL_CLAMP_FRAGMENT_COLOR), vec![Value::Enum(GL_TRUE)]);
    assert_eq!(code(c.clamp_color(GL_CLAMP_VERTEX_COLOR, 0x1234)), GL_INVALID_ENUM);
    // GL_CLAMP_READ_COLOR is its own state.
    assert_eq!(value(&mut c, GL_CLAMP_READ_COLOR), vec![Value::Enum(GL_FIXED_ONLY)]);
    // The core profile has neither.
    let (mut core, _) = ctx();
    assert_eq!(code(core.clamp_color(GL_CLAMP_VERTEX_COLOR, GL_TRUE)), GL_INVALID_ENUM);
    assert_eq!(code(core.get(GL_CLAMP_VERTEX_COLOR)), GL_INVALID_ENUM);
}

// -- F23: hidden alpha of copies

#[test]
fn copy_tex_image_of_rgb_formats_restores_alpha_over_the_whole_region() {
    let (mut c, a) = ctx();
    let mut m = 0;
    let src = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, src);
    let dst = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, dst).unwrap();
    let _ = since(&mut c, &a, &mut m);
    // 8 x 8 from (-2, -2): mostly outside the 4 x 4 framebuffer.
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGB8, -2, -2, 8, 8, 0).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    // The last pass is the alpha-only quad over the full 8 x 8 region.
    let n = cmds.iter().filter(|m| matches!(m, Command::BeginRenderPass(_))).count();
    assert!(n >= 2, "{cmds:?}");
    let last = cmds.iter().rposition(|m| matches!(m, Command::BeginRenderPass(_))).unwrap();
    assert_eq!(pass(&cmds, n - 1).color[0].unwrap().load, LoadOp::Load);
    assert!(cmds[last..].contains(&Command::SetScissorRect { x: 0, y: 0, width: 8, height: 8 }), "{cmds:?}");
    assert_eq!(draws(&cmds[last..]), 1);
    // An RGBA destination needs no such pass.
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, -2, -2, 8, 8, 0).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    assert!(!cmds.iter().any(|m| matches!(m, Command::SetScissorRect { x: 0, y: 0, width: 8, height: 8 })));
    // Entirely outside the framebuffer: only zeros and alpha 1.
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGB8, 100, 100, 4, 4, 0).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    assert!(cmds.contains(&Command::SetScissorRect { x: 0, y: 0, width: 4, height: 4 }), "{cmds:?}");
}

// -- FNULL, FOVF

#[test]
fn reading_into_a_null_pointer_without_a_pack_buffer_fails() {
    let (mut c, _) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    assert_eq!(code(c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::None)), GL_INVALID_OPERATION);
    // Nothing to read: no error.
    c.read_pixels(0, 0, 0, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::None).unwrap();
    c.read_pixels(0, 0, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::None).unwrap();
    // Argument errors come first.
    assert_eq!(code(c.read_pixels(0, 0, 2, 2, GL_RGBA, 0x1234, PixelDst::None)), GL_INVALID_ENUM);
    // With a pack buffer a null pointer is the offset 0.
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 64, None, GL_STREAM_READ).unwrap();
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
}

#[test]
fn argument_overflow_does_not_panic() {
    let (mut c, _) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    let t2 = tex2d(&mut c, GL_RGBA8, 4, 4);
    let f2 = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, f2).unwrap();
    c.framebuffer_texture_target(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t2, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    let r = c.blit_framebuffer([0, i32::MIN, 4, i32::MAX], [0, 0, 4, 4], GL_COLOR_BUFFER_BIT, GL_NEAREST);
    assert!(r.is_ok() || r.is_err());
    let r = c.blit_framebuffer([i32::MIN, i32::MIN, i32::MAX, i32::MAX], [i32::MAX, i32::MAX, i32::MIN, i32::MIN], GL_COLOR_BUFFER_BIT, GL_LINEAR);
    assert!(r.is_ok() || r.is_err());
    // Copies from far outside the framebuffer.
    let dst = tex2d(&mut c, GL_RGBA8, 4, 4);
    let _ = dst;
    c.copy_tex_sub_image(2, GL_TEXTURE_2D, 0, 0, 0, 0, i32::MIN, i32::MIN, 4, 4).unwrap();
    c.copy_tex_sub_image(2, GL_TEXTURE_2D, 0, 0, 0, 0, i32::MAX, i32::MAX, 4, 4).unwrap();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGB8, i32::MIN, i32::MIN, 4, 4, 0).unwrap();
}

// -- FPBO: depth into a pack buffer stays on the GPU

#[test]
fn float_depth_reads_into_a_pack_buffer_are_gpu_copies() {
    let (mut c, a) = ctx();
    let mut m = 0;
    new_fbo(&mut c);
    let d = rbo(&mut c, GL_DEPTH_COMPONENT32F, 64, 4);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 4096, None, GL_STREAM_READ).unwrap();
    let _ = since(&mut c, &a, &mut m);
    // 64 floats per row: 256-byte rows, a whole-image depth32float copy straight into the buffer.
    c.read_pixels(0, 0, 64, 4, GL_DEPTH_COMPONENT, GL_FLOAT, PixelDst::Offset(0)).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    let copy = cmds.iter().find_map(|m| if let Command::CopyTextureToBuffer { src, dst, size } = m { Some((*src, *dst, *size)) } else { None }).expect("a texture to buffer copy");
    assert_eq!(copy.0.aspect, TextureAspect::All);
    assert_eq!((copy.1.bytes_per_row, copy.1.rows_per_image, copy.1.offset), (256, 4, 0));
    assert_eq!((copy.2.width, copy.2.height), (64, 4));
    assert!(!cmds.iter().any(|m| matches!(m, Command::CopyBufferToBuffer { .. })));
    // A partial region of a depth24 buffer goes through the staging shader, then the same copy.
    let (mut c, a) = ctx();
    let mut m = 0;
    new_fbo(&mut c);
    let d = rbo(&mut c, GL_DEPTH_COMPONENT24, 8, 8);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 4096, None, GL_STREAM_READ).unwrap();
    let _ = since(&mut c, &a, &mut m);
    c.read_pixels(1, 1, 4, 4, GL_DEPTH_COMPONENT, GL_FLOAT, PixelDst::Offset(16)).unwrap();
    let cmds = since(&mut c, &a, &mut m);
    assert!(draws(&cmds) >= 1, "{cmds:?}");
    assert!(cmds.iter().any(|m| matches!(m, Command::CopyTextureToBuffer { .. })));
    assert!(cmds.iter().any(|m| matches!(m, Command::CopyBufferToBuffer { dst_offset, size: 16, .. } if *dst_offset >= 16)), "{cmds:?}");
}

// -- F18: the immutable levels of attachments in ES

#[test]
fn es_attachments_of_immutable_levels() {
    let attach = |c: &mut Context, kind: TexAttach, t: u32, level: i32| match kind {
        TexAttach::Texture => c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, level, None, kind, "t"),
        _ => c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, level, Some(0), kind, "t"),
    };
    let make = |profile: Profile| {
        let (mut c, _) = test_context_with(|a| {
            a.profile = profile;
            a.api_gles = profile == Profile::Es;
        });
        new_fbo(&mut c);
        let t = c.gen_textures(1).unwrap()[0];
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        c.tex_storage(2, crate::textures::TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 4, 1).unwrap();
        (c, t)
    };
    // Desktop: a level beyond the immutable ones is an error for every command.
    let (mut c, t) = make(Profile::Core);
    assert_eq!(code(attach(&mut c, TexAttach::Tex2D, t, 1)), GL_INVALID_VALUE);
    assert_eq!(code(attach(&mut c, TexAttach::Texture, t, 1)), GL_INVALID_VALUE);
    // ES: glFramebufferTexture2D accepts it (the attachment is incomplete), glFramebufferTexture does not.
    let (mut es, t) = make(Profile::Es);
    attach(&mut es, TexAttach::Tex2D, t, 1).unwrap();
    assert_eq!(status(&mut es), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    assert_eq!(code(attach(&mut es, TexAttach::Texture, t, 1)), GL_INVALID_VALUE);
}
