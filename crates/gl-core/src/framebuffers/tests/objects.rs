//! Names, binding, attachment validation, renderbuffers, draw / read buffers, queries.

use super::*;
use crate::framebuffers::TexAttach;
use crate::query::Value;

fn code<T: std::fmt::Debug>(r: crate::GlResult<T>) -> GLenum {
    r.unwrap_err().code
}

#[test]
fn names_binding_and_deletion() {
    let (mut c, _) = ctx();
    let n = c.gen_framebuffers(2).unwrap();
    assert_eq!(n, vec![1, 2]);
    assert!(!c.is_framebuffer(1));
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, 1).unwrap();
    assert!(c.is_framebuffer(1));
    assert_eq!((c.draw_framebuffer_name(), c.read_framebuffer_name()), (1, 0));
    c.bind_framebuffer(GL_FRAMEBUFFER, 2).unwrap();
    assert_eq!((c.draw_framebuffer_name(), c.read_framebuffer_name()), (2, 2));
    assert_eq!(code(c.bind_framebuffer(GL_FRAMEBUFFER, 99)), GL_INVALID_OPERATION);
    assert_eq!(code(c.bind_framebuffer(GL_TEXTURE_2D, 1)), GL_INVALID_ENUM);
    assert_eq!(c.get(GL_DRAW_FRAMEBUFFER_BINDING).unwrap().as_slice(), &[Value::Int(2)]);
    assert_eq!(c.get(GL_READ_FRAMEBUFFER_BINDING).unwrap().as_slice(), &[Value::Int(2)]);
    c.delete_framebuffers(&[2, 0, 77]);
    assert_eq!((c.draw_framebuffer_name(), c.read_framebuffer_name()), (0, 0));
    assert!(!c.is_framebuffer(2));
    assert_eq!(c.create_framebuffers(1).unwrap(), vec![3]);
    assert!(c.is_framebuffer(3));
    assert_eq!(code(c.gen_framebuffers(-1)), GL_INVALID_VALUE);
}

#[test]
fn renderbuffer_names_storage_and_queries() {
    let (mut c, _) = ctx();
    let r = c.gen_renderbuffers(1).unwrap()[0];
    assert!(!c.is_renderbuffer(r));
    assert_eq!(code(c.bind_renderbuffer(GL_FRAMEBUFFER, r)), GL_INVALID_ENUM);
    assert_eq!(code(c.bind_renderbuffer(GL_RENDERBUFFER, 40)), GL_INVALID_OPERATION);
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    assert!(c.is_renderbuffer(r));
    assert_eq!(c.get(GL_RENDERBUFFER_BINDING).unwrap().as_slice(), &[Value::Int(i64::from(r))]);
    // Storage errors.
    assert_eq!(code(c.renderbuffer_storage(GL_RENDERBUFFER, 0, 0x1234, 4, 4, "t")), GL_INVALID_ENUM);
    assert_eq!(code(c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA8, -1, 4, "t")), GL_INVALID_VALUE);
    assert_eq!(code(c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA8, 100_000, 4, "t")), GL_INVALID_VALUE);
    assert_eq!(code(c.renderbuffer_storage(GL_RENDERBUFFER, -1, GL_RGBA8, 4, 4, "t")), GL_INVALID_VALUE);
    assert_eq!(code(c.renderbuffer_storage(GL_RENDERBUFFER, 64, GL_RGBA8, 4, 4, "t")), GL_INVALID_OPERATION);
    assert_eq!(code(c.renderbuffer_storage(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, "t")), GL_INVALID_ENUM);
    c.bind_renderbuffer(GL_RENDERBUFFER, 0).unwrap();
    assert_eq!(code(c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA8, 4, 4, "t")), GL_INVALID_OPERATION);
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGB565, 6, 3, "t").unwrap();
    let q = |c: &mut Context, p| c.get_renderbuffer_parameter(GL_RENDERBUFFER, p).unwrap();
    assert_eq!((q(&mut c, GL_RENDERBUFFER_WIDTH), q(&mut c, GL_RENDERBUFFER_HEIGHT)), (6, 3));
    assert_eq!(q(&mut c, GL_RENDERBUFFER_INTERNAL_FORMAT), GL_RGB565 as i32);
    assert_eq!(q(&mut c, GL_RENDERBUFFER_SAMPLES), 0);
    assert_eq!((q(&mut c, GL_RENDERBUFFER_RED_SIZE), q(&mut c, GL_RENDERBUFFER_GREEN_SIZE), q(&mut c, GL_RENDERBUFFER_BLUE_SIZE)), (5, 6, 5));
    assert_eq!(q(&mut c, GL_RENDERBUFFER_DEPTH_SIZE), 0);
    assert_eq!(code(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_TEXTURE_2D)), GL_INVALID_ENUM);
    // Depth and stencil sizes; named variants.
    c.named_renderbuffer_storage(r, 0, GL_DEPTH24_STENCIL8, 4, 4, "t").unwrap();
    assert_eq!(c.get_named_renderbuffer_parameter(r, GL_RENDERBUFFER_DEPTH_SIZE).unwrap(), 24);
    assert_eq!(c.get_named_renderbuffer_parameter(r, GL_RENDERBUFFER_STENCIL_SIZE).unwrap(), 8);
    assert_eq!(c.get_named_renderbuffer_parameter(r, GL_RENDERBUFFER_RED_SIZE).unwrap(), 0);
    assert_eq!(code(c.get_named_renderbuffer_parameter(55, GL_RENDERBUFFER_WIDTH)), GL_INVALID_OPERATION);
    // Samples: 1 stays 1 on desktop, 3 rounds up to 4 and is stored as 4 native samples.
    c.renderbuffer_storage(GL_RENDERBUFFER, 1, GL_RGBA8, 4, 4, "t").unwrap();
    assert_eq!(q(&mut c, GL_RENDERBUFFER_SAMPLES), 1);
    c.renderbuffer_storage(GL_RENDERBUFFER, 3, GL_RGBA8, 4, 4, "t").unwrap();
    assert_eq!(q(&mut c, GL_RENDERBUFFER_SAMPLES), 4);
    // Unsized base formats are renderable.
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_DEPTH_COMPONENT, 4, 4, "t").unwrap();
    assert_eq!(q(&mut c, GL_RENDERBUFFER_INTERNAL_FORMAT), GL_DEPTH_COMPONENT24 as i32);
    // Deleting the bound renderbuffer unbinds it.
    c.delete_renderbuffers(&[r]);
    assert_eq!(c.bound_renderbuffer_name(), 0);
    assert!(!c.is_renderbuffer(r));
}

#[test]
fn renderbuffer_storage_allocates_and_initializes() {
    let (mut c, a) = ctx();
    let before = a.created_textures().len();
    rbo(&mut c, GL_DEPTH24_STENCIL8, 8, 4);
    let t = a.created_textures();
    let (_, d) = t.last().unwrap();
    assert_eq!(t.len(), before + 1);
    assert_eq!((d.size.width, d.size.height, d.sample_count), (8, 4, 1));
    // The depth starts at 1.0 and the stencil at 0.
    let cmds = submitted(&mut c, &a);
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!("{cmds:?}") };
    let ds = p.depth_stencil.unwrap();
    assert_eq!(ds.depth, Some((gpu::LoadOp::Clear(1.0), true)));
    assert_eq!(ds.stencil, Some((gpu::LoadOp::Clear(0), true)));
    // RGB formats stored as RGBA start with alpha 1.
    let (mut c, a) = ctx();
    rbo(&mut c, GL_RGB8, 4, 4);
    let cmds = submitted(&mut c, &a);
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!("{cmds:?}") };
    assert_eq!(p.color[0].unwrap().load, gpu::LoadOp::Clear([0.0, 0.0, 0.0, 1.0]));
    // 4-sample storage is native.
    let (mut c, a) = ctx();
    c.gen_renderbuffers(1).unwrap();
    c.bind_renderbuffer(GL_RENDERBUFFER, 1).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4, "t").unwrap();
    assert_eq!(a.created_textures().last().unwrap().1.sample_count, 4);
    // Formats WebGPU cannot multisample (and other counts) are emulated: one single-sample array layer per sample.
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA32F, 4, 4, "t").unwrap();
    let d = a.created_textures().last().unwrap().1.clone();
    assert_eq!((d.sample_count, d.size.depth_or_array_layers), (1, 4));
    assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES).unwrap(), 4);
    c.renderbuffer_storage(GL_RENDERBUFFER, 5, GL_RGBA8, 4, 4, "t").unwrap();
    let d = a.created_textures().last().unwrap().1.clone();
    assert_eq!((d.sample_count, d.size.depth_or_array_layers), (1, 8));
    assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES).unwrap(), 8);
    // Back to single-sample storage.
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA8, 4, 4, "t").unwrap();
    assert_eq!(a.created_textures().last().unwrap().1.size.depth_or_array_layers, 1);
}

#[test]
fn attachment_validation() {
    let (mut c, _) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    let at = |c: &mut Context, att, tt, tex, lvl, kind| c.framebuffer_texture_target(GL_FRAMEBUFFER, att, tt, tex, lvl, Some(0), kind, "glFramebufferTexture2D");
    // The default framebuffer cannot be modified.
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, TexAttach::Tex2D)), GL_INVALID_OPERATION);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    assert_eq!(code(at(&mut c, 0x1234, GL_TEXTURE_2D, t, 0, TexAttach::Tex2D)), GL_INVALID_ENUM);
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0 + 8, GL_TEXTURE_2D, t, 0, TexAttach::Tex2D)), GL_INVALID_OPERATION);
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, t, 0, TexAttach::Tex2D)), GL_INVALID_ENUM);
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_1D, t, 0, TexAttach::Tex2D)), GL_INVALID_ENUM);
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 999, 0, TexAttach::Tex2D)), GL_INVALID_OPERATION);
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, -1, TexAttach::Tex2D)), GL_INVALID_VALUE);
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 99, TexAttach::Tex2D)), GL_INVALID_VALUE);
    // Rectangle textures have level 0 only; target mismatch.
    assert_eq!(code(at(&mut c, GL_COLOR_ATTACHMENT0, GL_TEXTURE_RECTANGLE, t, 0, TexAttach::Tex2D)), GL_INVALID_OPERATION);
    // glFramebufferTexture: a missing texture is INVALID_VALUE.
    assert_eq!(code(c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, 999, 0, None, TexAttach::Texture, "glFramebufferTexture")), GL_INVALID_VALUE);
    // Layer commands need layered targets and valid layers.
    assert_eq!(code(c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, Some(0), TexAttach::Layer, "glFramebufferTextureLayer")), GL_INVALID_OPERATION);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "x").unwrap();
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), t as i32);
    // Detach with texture 0.
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0, Some(0), TexAttach::Tex2D, "x").unwrap();
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_NONE as i32);
    // Renderbuffers: target, never-bound names.
    let r = c.gen_renderbuffers(1).unwrap()[0];
    assert_eq!(code(c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r)), GL_INVALID_OPERATION);
    assert_eq!(code(c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r)), GL_INVALID_ENUM);
    assert_eq!(code(c.framebuffer_renderbuffer_target(GL_TEXTURE_2D, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r)), GL_INVALID_ENUM);
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, r).unwrap();
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), r as i32);
    // Named variants.
    assert_eq!(code(c.named_framebuffer_renderbuffer(55, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r)), GL_INVALID_OPERATION);
    c.named_framebuffer_renderbuffer(f, GL_COLOR_ATTACHMENT1, GL_RENDERBUFFER, r).unwrap();
    c.named_framebuffer_texture(f, GL_COLOR_ATTACHMENT2, t, 0, None, TexAttach::Texture, "glNamedFramebufferTexture").unwrap();
    assert_eq!(c.get_named_framebuffer_attachment_parameter(f, GL_COLOR_ATTACHMENT2, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), t as i32);
}

#[test]
fn layered_and_layer_attachments() {
    let (mut c, _) = ctx();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D_ARRAY, t).unwrap();
    c.tex_image(3, GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 4, 4, 3, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, None, TexAttach::Texture, "glFramebufferTexture").unwrap();
    let p = |c: &mut Context, pn| c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, pn).unwrap();
    assert_eq!(p(&mut c, GL_FRAMEBUFFER_ATTACHMENT_LAYERED), 1);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, Some(2), TexAttach::Layer, "glFramebufferTextureLayer").unwrap();
    assert_eq!((p(&mut c, GL_FRAMEBUFFER_ATTACHMENT_LAYERED), p(&mut c, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER)), (0, 2));
    assert_eq!(p(&mut c, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL), 0);
    // Layer 3 does not exist: incomplete.
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, Some(3), TexAttach::Layer, "x").unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    // Texture-only queries of a renderbuffer attachment.
    assert_eq!(code(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL)), GL_INVALID_OPERATION);
}

#[test]
fn deleting_a_texture_detaches_it_from_the_bound_framebuffer() {
    let (mut c, _) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    let f = fbo_with(&mut c, t);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    c.delete_textures(&[t]);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_NONE as i32);
    // A framebuffer that is not bound keeps the deleted texture attached and alive (GL 4.6 section 5.1.2) until it
    // is detached.
    let t2 = tex2d(&mut c, GL_RGBA8, 4, 4);
    let f2 = fbo_with(&mut c, t2);
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.delete_textures(&[t2]);
    assert!(!c.is_texture(t2));
    assert_eq!(c.check_named_framebuffer_status(f2, GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    c.bind_framebuffer(GL_FRAMEBUFFER, f2).unwrap();
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), t2 as i32);
    assert!(c.draw_targets().unwrap().colors[0].is_some());
    // Detaching it releases it: the framebuffer is empty again.
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    assert!(c.share.lock().zombie_textures.is_empty());
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    // Deleting a renderbuffer detaches it too.
    let r = rbo(&mut c, GL_RGBA8, 4, 4);
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    c.delete_renderbuffers(&[r]);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
    // An unbound framebuffer keeps it, until the framebuffer is deleted.
    let r2 = rbo(&mut c, GL_RGBA8, 4, 4);
    let f3 = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f3).unwrap();
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r2).unwrap();
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.delete_renderbuffers(&[r2]);
    assert_eq!(c.check_named_framebuffer_status(f3, GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    assert!(c.share.lock().zombie_origin.values().any(|&n| n == r2));
    assert_eq!(c.share.lock().zombie_renderbuffers.len(), 1);
    c.delete_framebuffers(&[f3]);
    assert!(c.share.lock().zombie_renderbuffers.is_empty());
}

#[test]
fn draw_and_read_buffers() {
    let (mut c, _) = ctx();
    // Default framebuffer: BACK initially, color attachments invalid.
    assert_eq!(c.get(GL_DRAW_BUFFER).unwrap().as_slice(), &[Value::Enum(GL_BACK)]);
    assert_eq!(c.get(GL_READ_BUFFER).unwrap().as_slice(), &[Value::Enum(GL_BACK)]);
    assert_eq!(code(c.draw_buffer(GL_COLOR_ATTACHMENT0)), GL_INVALID_OPERATION);
    assert_eq!(code(c.draw_buffers(&[GL_BACK, GL_NONE])), GL_INVALID_OPERATION);
    assert_eq!(code(c.draw_buffers(&[GL_FRONT])), GL_INVALID_ENUM);
    c.draw_buffer(GL_FRONT).unwrap();
    assert_eq!(c.get(GL_DRAW_BUFFER).unwrap().as_slice(), &[Value::Enum(GL_FRONT)]);
    c.draw_buffer(GL_NONE).unwrap();
    assert_eq!(code(c.read_buffer(GL_COLOR_ATTACHMENT0)), GL_INVALID_OPERATION);
    assert_eq!(code(c.read_buffer(GL_FRONT_RIGHT)), GL_INVALID_OPERATION);
    assert_eq!(code(c.read_buffer(GL_FRONT_AND_BACK)), GL_INVALID_OPERATION);
    assert_eq!(code(c.read_buffer(0x1234)), GL_INVALID_ENUM);
    c.read_buffer(GL_FRONT).unwrap();
    // The compatibility profile accepts GL_FRONT_AND_BACK for reads.
    let (mut cc, _) = crate::context::test_context_with(|a| a.profile = crate::Profile::Compatibility);
    cc.read_buffer(GL_FRONT_AND_BACK).unwrap();
    // Framebuffer objects.
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    assert_eq!(c.get(GL_DRAW_BUFFER).unwrap().as_slice(), &[Value::Enum(GL_COLOR_ATTACHMENT0)]);
    assert_eq!(c.get(GL_DRAW_BUFFER0 + 1).unwrap().as_slice(), &[Value::Enum(GL_NONE)]);
    assert_eq!(code(c.draw_buffer(GL_BACK)), GL_INVALID_OPERATION);
    assert_eq!(code(c.draw_buffers(&[GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT1])), GL_INVALID_OPERATION);
    assert_eq!(code(c.draw_buffers(&[GL_COLOR_ATTACHMENT0 + 8])), GL_INVALID_OPERATION);
    assert_eq!(code(c.draw_buffers(&[GL_NONE; 9])), GL_INVALID_VALUE);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT1, GL_NONE, GL_COLOR_ATTACHMENT0]).unwrap();
    assert_eq!(c.get(GL_DRAW_BUFFER0).unwrap().as_slice(), &[Value::Enum(GL_COLOR_ATTACHMENT1)]);
    assert_eq!(c.get(GL_DRAW_BUFFER0 + 2).unwrap().as_slice(), &[Value::Enum(GL_COLOR_ATTACHMENT0)]);
    assert_eq!(c.get(GL_DRAW_BUFFER0 + 3).unwrap().as_slice(), &[Value::Enum(GL_NONE)]);
    assert_eq!(code(c.read_buffer(GL_BACK)), GL_INVALID_OPERATION);
    assert_eq!(code(c.read_buffer(GL_COLOR_ATTACHMENT0 + 9)), GL_INVALID_OPERATION);
    c.read_buffer(GL_COLOR_ATTACHMENT3).unwrap();
    c.read_buffer(GL_NONE).unwrap();
    // Named variants.
    let f = c.draw_framebuffer_name();
    c.named_framebuffer_draw_buffer(f, GL_NONE).unwrap();
    c.named_framebuffer_draw_buffers(f, &[GL_COLOR_ATTACHMENT2]).unwrap();
    c.named_framebuffer_read_buffer(f, GL_COLOR_ATTACHMENT2).unwrap();
    assert_eq!(code(c.named_framebuffer_read_buffer(77, GL_NONE)), GL_INVALID_OPERATION);
    assert_eq!(c.get(GL_READ_BUFFER).unwrap().as_slice(), &[Value::Enum(GL_COLOR_ATTACHMENT2)]);
}

#[test]
fn framebuffer_parameters() {
    let (mut c, _) = ctx();
    let f = c.gen_framebuffers(1).unwrap()[0];
    assert_eq!(code(c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 4)), GL_INVALID_OPERATION);
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    assert_eq!(code(c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, -1)), GL_INVALID_VALUE);
    assert_eq!(code(c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 1 << 20)), GL_INVALID_VALUE);
    assert_eq!(code(c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_SAMPLES, 33)), GL_INVALID_VALUE);
    assert_eq!(code(c.framebuffer_parameteri(GL_FRAMEBUFFER, 0x1234, 1)), GL_INVALID_ENUM);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
    c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 16).unwrap();
    c.named_framebuffer_parameteri(f, GL_FRAMEBUFFER_DEFAULT_HEIGHT, 8).unwrap();
    c.framebuffer_parameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS, 1).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    assert_eq!(c.get_framebuffer_parameter(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH).unwrap(), 16);
    assert_eq!(c.get_named_framebuffer_parameter(f, GL_FRAMEBUFFER_DEFAULT_HEIGHT).unwrap(), 8);
    assert_eq!(c.get_framebuffer_parameter(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS).unwrap(), 1);
    assert_eq!(c.get_framebuffer_parameter(GL_FRAMEBUFFER, GL_DOUBLEBUFFER).unwrap(), 1);
    assert_eq!(code(c.get_framebuffer_parameter(GL_FRAMEBUFFER, 0x1234)), GL_INVALID_ENUM);
    // The default framebuffer has no default dimensions.
    assert_eq!(code(c.get_named_framebuffer_parameter(0, GL_FRAMEBUFFER_DEFAULT_WIDTH)), GL_INVALID_OPERATION);
    // No attachments: the draw targets are the default size.
    let t = c.draw_targets().unwrap();
    assert_eq!((t.width, t.height, t.colors.len()), (16, 8, 0));
}

#[test]
fn get_state_limits_and_bits() {
    let (mut c, _) = ctx();
    let int = |c: &mut Context, p| {
        let mut o = [0i32];
        c.get(p).unwrap().write_i32(&mut o);
        o[0]
    };
    assert_eq!(int(&mut c, GL_MAX_DRAW_BUFFERS), 8);
    assert_eq!(int(&mut c, GL_MAX_COLOR_ATTACHMENTS), 8);
    assert_eq!(int(&mut c, GL_MAX_FRAMEBUFFER_WIDTH), 8192);
    assert_eq!(int(&mut c, GL_MAX_SAMPLES), 32);
    assert_eq!(int(&mut c, GL_MAX_FRAMEBUFFER_LAYERS), 256);
    assert_eq!(int(&mut c, GL_SAMPLES), 0);
    assert_eq!(int(&mut c, GL_SAMPLE_BUFFERS), 0);
    assert_eq!(int(&mut c, GL_MAX_RENDERBUFFER_SIZE), 8192);
    // Bits exist in the compatibility profile and ES only.
    assert_eq!(c.get(GL_RED_BITS).unwrap_err().code, GL_INVALID_ENUM);
    let (mut cc, _) = crate::context::test_context_with(|a| a.profile = crate::Profile::Compatibility);
    assert_eq!((int(&mut cc, GL_RED_BITS), int(&mut cc, GL_ALPHA_BITS), int(&mut cc, GL_DEPTH_BITS), int(&mut cc, GL_STENCIL_BITS)), (8, 8, 24, 8));
    let t = tex2d(&mut cc, GL_RGB565, 4, 4);
    fbo_with(&mut cc, t);
    assert_eq!((int(&mut cc, GL_RED_BITS), int(&mut cc, GL_GREEN_BITS), int(&mut cc, GL_ALPHA_BITS), int(&mut cc, GL_DEPTH_BITS)), (5, 6, 0, 0));
    // A multisample framebuffer reports its samples (once complete).
    let r = rbo(&mut cc, GL_RGBA8, 4, 4);
    cc.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4, "t").unwrap();
    cc.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r).unwrap();
    assert_eq!((int(&mut cc, GL_SAMPLES), int(&mut cc, GL_SAMPLE_BUFFERS)), (4, 1));
}

#[test]
fn es_integer_reads_take_int_types_or_the_implementation_chosen_pair() {
    // OpenGL ES 3.2 section 16.1.2: an integer buffer reads as (RGBA_INTEGER, INT / UNSIGNED_INT) or as the pair
    // IMPLEMENTATION_COLOR_READ_FORMAT / _TYPE reports (the channel width's type); other pairs are INVALID_OPERATION.
    use crate::textures::PixelDst;
    let (mut c, _) = crate::context::test_context_with(|a| {
        a.profile = crate::Profile::Es;
        a.api_gles = true;
        a.major = 3;
        a.minor = 2;
    });
    let t = tex2d(&mut c, GL_RGBA8UI, 2, 2);
    fbo_with(&mut c, t);
    let mut out = vec![0u8; 64];
    let mut read = |c: &mut Context, format, ty| c.read_pixels(0, 0, 2, 2, format, ty, PixelDst::Client(&mut out));
    assert!(read(&mut c, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE).is_ok());
    assert!(read(&mut c, GL_RGBA_INTEGER, GL_UNSIGNED_INT).is_ok());
    assert_eq!(read(&mut c, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(read(&mut c, GL_RGBA_INTEGER, GL_INT).unwrap_err().code, GL_INVALID_OPERATION);
    let t = tex2d(&mut c, GL_RGBA16I, 2, 2);
    fbo_with(&mut c, t);
    assert!(read(&mut c, GL_RGBA_INTEGER, GL_SHORT).is_ok());
    assert!(read(&mut c, GL_RGBA_INTEGER, GL_INT).is_ok());
    assert_eq!(read(&mut c, GL_RGBA_INTEGER, GL_BYTE).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn implementation_color_read_format() {
    let (mut c, _) = ctx();
    let pair = |c: &mut Context| {
        let mut f = [0i32];
        let mut t = [0i32];
        c.get(GL_IMPLEMENTATION_COLOR_READ_FORMAT).unwrap().write_i32(&mut f);
        c.get(GL_IMPLEMENTATION_COLOR_READ_TYPE).unwrap().write_i32(&mut t);
        (f[0] as GLenum, t[0] as GLenum)
    };
    assert_eq!(pair(&mut c), (GL_RGBA, GL_UNSIGNED_BYTE));
    let t = tex2d(&mut c, GL_RGBA32F, 2, 2);
    fbo_with(&mut c, t);
    assert_eq!(pair(&mut c), (GL_RGBA, GL_FLOAT));
    // Integer buffers prefer the type of their channel width.
    let t = tex2d(&mut c, GL_R16I, 2, 2);
    fbo_with(&mut c, t);
    assert_eq!(pair(&mut c), (GL_RGBA_INTEGER, GL_SHORT));
    let t = tex2d(&mut c, GL_RGBA8UI, 2, 2);
    fbo_with(&mut c, t);
    assert_eq!(pair(&mut c), (GL_RGBA_INTEGER, GL_UNSIGNED_BYTE));
    let t = tex2d(&mut c, GL_RGBA32I, 2, 2);
    fbo_with(&mut c, t);
    assert_eq!(pair(&mut c), (GL_RGBA_INTEGER, GL_INT));
    let t = tex2d(&mut c, GL_RGB10_A2, 2, 2);
    fbo_with(&mut c, t);
    assert_eq!(pair(&mut c), (GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV));
    assert_eq!(c.get_framebuffer_parameter(GL_FRAMEBUFFER, GL_IMPLEMENTATION_COLOR_READ_TYPE).unwrap() as GLenum, GL_UNSIGNED_INT_2_10_10_10_REV);
}

#[test]
fn invalidate_validation() {
    let (mut c, _) = ctx();
    c.invalidate_framebuffer_target(GL_FRAMEBUFFER, &[GL_COLOR, GL_DEPTH, GL_STENCIL], (0, 0), "glInvalidateFramebuffer").unwrap();
    assert_eq!(code(c.invalidate_framebuffer_target(GL_FRAMEBUFFER, &[GL_COLOR_ATTACHMENT0], (0, 0), "x")), GL_INVALID_ENUM);
    assert_eq!(code(c.invalidate_framebuffer_target(GL_FRAMEBUFFER, &[GL_COLOR], (-1, 0), "x")), GL_INVALID_VALUE);
    assert_eq!(code(c.invalidate_framebuffer_target(GL_TEXTURE_2D, &[GL_COLOR], (0, 0), "x")), GL_INVALID_ENUM);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.invalidate_framebuffer_target(GL_FRAMEBUFFER, &[GL_COLOR_ATTACHMENT0, GL_DEPTH_STENCIL_ATTACHMENT], (0, 0), "x").unwrap();
    assert_eq!(code(c.invalidate_framebuffer_target(GL_FRAMEBUFFER, &[GL_COLOR_ATTACHMENT0 + 8], (0, 0), "x")), GL_INVALID_OPERATION);
    assert_eq!(code(c.invalidate_framebuffer_target(GL_FRAMEBUFFER, &[GL_COLOR], (0, 0), "x")), GL_INVALID_ENUM);
    c.invalidate_named_framebuffer(f, &[GL_DEPTH_ATTACHMENT], (4, 4), "glInvalidateNamedFramebufferSubData").unwrap();
    assert_eq!(code(c.invalidate_named_framebuffer(99, &[], (0, 0), "x")), GL_INVALID_OPERATION);
}

#[test]
fn clamp_color_state() {
    let (mut c, _) = ctx();
    assert_eq!(c.get(GL_CLAMP_READ_COLOR).unwrap().as_slice(), &[Value::Enum(GL_FIXED_ONLY)]);
    c.clamp_color(GL_CLAMP_READ_COLOR, GL_TRUE).unwrap();
    assert_eq!(c.get(GL_CLAMP_READ_COLOR).unwrap().as_slice(), &[Value::Enum(GL_TRUE)]);
    assert_eq!(code(c.clamp_color(GL_CLAMP_READ_COLOR, 7)), GL_INVALID_ENUM);
    assert_eq!(code(c.clamp_color(GL_TEXTURE_2D, GL_TRUE)), GL_INVALID_ENUM);
}

#[test]
fn integer_and_signed_component_state() {
    let (mut c, _) = ctx();
    let get = |c: &mut Context, p| {
        let v = c.get(p).unwrap();
        let mut o = vec![0i32; v.len()];
        v.write_i32(&mut o);
        o
    };
    // The default framebuffer: no integer buffers, no signed components, no sRGB-capable buffer.
    assert_eq!(get(&mut c, GL_RGBA_INTEGER_MODE_EXT), vec![0]);
    assert_eq!(get(&mut c, GL_RGBA_SIGNED_COMPONENTS_EXT), vec![0; 4]);
    assert_eq!(get(&mut c, GL_FRAMEBUFFER_SRGB_CAPABLE_EXT), vec![0]);
    let t = tex2d(&mut c, GL_RGBA8I, 4, 4);
    fbo_with(&mut c, t);
    assert_eq!(get(&mut c, GL_RGBA_INTEGER_MODE_EXT), vec![1]);
    assert_eq!(get(&mut c, GL_RGBA_SIGNED_COMPONENTS_EXT), vec![1; 4]);
    assert_eq!(get(&mut c, GL_FRAMEBUFFER_SRGB_CAPABLE_EXT), vec![1]);
    let u = tex2d(&mut c, GL_RG16F, 4, 4);
    fbo_with(&mut c, u);
    assert_eq!(get(&mut c, GL_RGBA_INTEGER_MODE_EXT), vec![0]);
    assert_eq!(get(&mut c, GL_RGBA_SIGNED_COMPONENTS_EXT), vec![1, 1, 0, 0]);
}

#[test]
fn rgba_float_mode_follows_the_draw_buffers() {
    let (mut c, _) = ctx();
    let float_mode = |c: &mut Context| {
        let v = c.get(GL_RGBA_FLOAT_MODE_ARB).unwrap();
        let mut o = vec![0i32; v.len()];
        v.write_i32(&mut o);
        o
    };
    // The default framebuffer is fixed point.
    assert_eq!(float_mode(&mut c), vec![0]);
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    assert_eq!(float_mode(&mut c), vec![0]);
    // Integer buffers are not floating point either.
    let i = tex2d(&mut c, GL_RGBA8I, 4, 4);
    fbo_with(&mut c, i);
    assert_eq!(float_mode(&mut c), vec![0]);
    let f = tex2d(&mut c, GL_RGBA16F, 4, 4);
    fbo_with(&mut c, f);
    assert_eq!(float_mode(&mut c), vec![1]);
}
