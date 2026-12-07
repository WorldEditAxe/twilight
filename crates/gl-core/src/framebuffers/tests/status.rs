//! Completeness (cases of test/gl-completeness.test.ts and gl-fb-check-status.test.ts) and attachment queries.

use super::*;
use crate::framebuffers::TexAttach;

fn status(c: &mut Context) -> GLenum {
    c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap()
}

fn attach_tex(c: &mut Context, point: GLenum, t: u32) {
    c.framebuffer_texture_target(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
}

fn attach_rb(c: &mut Context, point: GLenum, r: u32) {
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, point, GL_RENDERBUFFER, r).unwrap();
}

fn new_fbo(c: &mut Context) -> u32 {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    f
}

#[test]
fn default_and_empty() {
    let (mut c, _) = ctx();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    new_fbo(&mut c);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
    assert_eq!(c.check_framebuffer_status(GL_TEXTURE_2D).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.check_named_framebuffer_status(0, GL_TEXTURE_2D).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.check_named_framebuffer_status(0, GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
}

#[test]
fn texture_and_renderbuffer_attachments() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, t);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // A texture without storage.
    let empty = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, empty).unwrap();
    attach_tex(&mut c, GL_COLOR_ATTACHMENT1, empty);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT1, 0);
    // Different sizes are complete.
    let small = tex2d(&mut c, GL_RGBA8, 4, 2);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT1, small);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    let t = c.draw_targets().unwrap();
    assert_eq!((t.width, t.height, t.uniform_size), (4, 2, false));
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0]).unwrap();
    // Renderbuffer attachments.
    let r = rbo(&mut c, GL_RGBA8, 8, 8);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT2, r);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // A renderbuffer without storage.
    let e = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, e).unwrap();
    attach_rb(&mut c, GL_COLOR_ATTACHMENT3, e);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
}

#[test]
fn wrong_format_for_the_attachment_point() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let depth = rbo(&mut c, GL_DEPTH_COMPONENT24, 4, 4);
    let color = rbo(&mut c, GL_RGBA8, 4, 4);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, depth);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, color);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, color);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, depth);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, depth);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
}

#[test]
fn depth_and_stencil_must_be_one_image() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let ds = rbo(&mut c, GL_DEPTH24_STENCIL8, 4, 4);
    attach_rb(&mut c, GL_DEPTH_STENCIL_ATTACHMENT, ds);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), ds as i32);
    // Separate renderbuffers share one merged storage.
    let d = rbo(&mut c, GL_DEPTH_COMPONENT24, 4, 4);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    attach_rb(&mut c, GL_DEPTH_ATTACHMENT, d);
    attach_rb(&mut c, GL_STENCIL_ATTACHMENT, s);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap_err().code, GL_INVALID_OPERATION);
    // Depth and stencil textures of one texture are fine.
    let t = tex2d(&mut c, GL_DEPTH24_STENCIL8, 4, 4);
    attach_tex(&mut c, GL_DEPTH_ATTACHMENT, t);
    attach_tex(&mut c, GL_STENCIL_ATTACHMENT, t);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
}

#[test]
fn multisample_rules() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let ms = rbo(&mut c, GL_RGBA8, 4, 4);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4, "t").unwrap();
    let single = rbo(&mut c, GL_RGBA8, 4, 4);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, ms);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT1, single);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);
    // One sample is a multisample buffer too, distinct from 0 and 2.
    let one = rbo(&mut c, GL_RGBA8, 4, 4);
    c.renderbuffer_storage(GL_RENDERBUFFER, 1, GL_RGBA8, 4, 4, "t").unwrap();
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, one);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT1, 0);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // Different sizes with real multisampling are unsupported.
    let big = rbo(&mut c, GL_RGBA8, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8, "t").unwrap();
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, ms);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT1, big);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_UNSUPPORTED);
    // One-sample buffers are stored single-sampled: any size mix is complete.
    let one_big = rbo(&mut c, GL_RGBA8, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 1, GL_RGBA8, 8, 8, "t").unwrap();
    attach_rb(&mut c, GL_COLOR_ATTACHMENT0, one);
    attach_rb(&mut c, GL_COLOR_ATTACHMENT1, one_big);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
}

#[test]
fn layered_attachments() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let arr = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D_ARRAY, arr).unwrap();
    c.tex_image(3, GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 4, 4, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let flat = tex2d(&mut c, GL_RGBA8, 4, 4);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, arr, 0, None, TexAttach::Texture, "t").unwrap();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // Layered and not layered attachments do not mix.
    attach_tex(&mut c, GL_COLOR_ATTACHMENT1, flat);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS);
    // A 3D slice next to a 2D texture.
    let vol = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_3D, vol).unwrap();
    c.tex_image(3, GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, vol, 0, Some(1), TexAttach::Tex3D, "t").unwrap();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT1, 0);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER).unwrap(), 1);
}

#[test]
fn attachment_queries() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = tex2d(&mut c, GL_SRGB8_ALPHA8, 4, 4);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, t);
    let q = |c: &mut Context, p| c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, p);
    assert_eq!(q(&mut c, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_TEXTURE as i32);
    assert_eq!(q(&mut c, GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING).unwrap(), GL_SRGB as i32);
    assert_eq!(q(&mut c, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE).unwrap(), GL_UNSIGNED_NORMALIZED as i32);
    assert_eq!(q(&mut c, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE).unwrap(), 8);
    assert_eq!(q(&mut c, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE).unwrap(), 0);
    assert_eq!(q(&mut c, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    // No attachment: only the object type and name.
    let none = |c: &mut Context, p| c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT5, p);
    assert_eq!(none(&mut c, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_NONE as i32);
    assert_eq!(none(&mut c, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), 0);
    assert_eq!(none(&mut c, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, 0x1234, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + 8, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap_err().code, GL_INVALID_OPERATION);
    // Cube map faces.
    let cube = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_CUBE_MAP, cube).unwrap();
    for f in 0..6 {
        c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    }
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y, cube, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    let face = c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE).unwrap();
    assert_eq!(face as GLenum, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
}

#[test]
fn default_framebuffer_attachment_queries() {
    let (mut c, _) = ctx();
    let q = |c: &mut Context, a, p| c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, a, p);
    assert_eq!(q(&mut c, GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_FRAMEBUFFER_DEFAULT as i32);
    assert_eq!(q(&mut c, GL_BACK_LEFT, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE).unwrap(), 8);
    assert_eq!(q(&mut c, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE).unwrap(), 24);
    assert_eq!(q(&mut c, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE).unwrap(), 8);
    assert_eq!(q(&mut c, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(q(&mut c, GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap_err().code, GL_INVALID_ENUM);
    let (mut c, _) = crate::context::test_context_with(|a| a.stencil = false);
    assert_eq!(q(&mut c, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_NONE as i32);
    assert_eq!(q(&mut c, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn draw_targets_of_a_complete_framebuffer() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = tex2d(&mut c, GL_RGB8, 8, 4);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, t);
    let r = rbo(&mut c, GL_DEPTH24_STENCIL8, 8, 4);
    attach_rb(&mut c, GL_DEPTH_STENCIL_ATTACHMENT, r);
    c.draw_buffers(&[GL_NONE, GL_COLOR_ATTACHMENT0]).unwrap();
    let d = c.draw_targets().unwrap();
    assert_eq!((d.width, d.height, d.samples, d.uniform_size), (8, 4, 1, true));
    assert_eq!(d.colors.len(), 2);
    assert!(d.colors[0].is_none());
    let ct = d.colors[1].unwrap();
    assert!(ct.no_alpha, "RGB8 is stored as RGBA8 with a hidden alpha");
    assert_eq!(ct.format, gpu::TextureFormat::Rgba8Unorm);
    let dt = d.depth.unwrap();
    assert!(dt.depth && dt.stencil);
    // The default framebuffer: its color and depth / stencil.
    c.bind_framebuffer(GL_FRAMEBUFFER, 0).unwrap();
    let d = c.draw_targets().unwrap();
    assert_eq!((d.width, d.height, d.colors.len()), (64, 64, 1));
    assert_eq!(d.colors[0].unwrap().view, c.framebuffers.default.color_view());
    assert!(d.depth.unwrap().stencil);
    c.draw_buffer(GL_NONE).unwrap();
    assert!(c.draw_targets().unwrap().colors.is_empty());
}

#[test]
fn a_status_cached_in_safe_commands_is_dropped_by_any_other_command() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, t);
    let safe_status = |c: &mut Context| {
        c.begin_gl_command_with(false, true);
        let s = status(c);
        c.end_gl_command();
        s
    };
    assert_eq!(safe_status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // (Detached outside a command scope: the cached status is reused, as nothing told the cache.)
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, 0);
    assert_eq!(safe_status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // The same change in an unsafe command scope invalidates it.
    c.begin_gl_command(false);
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, 0);
    c.end_gl_command();
    assert_eq!(safe_status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
    // And so does a call from outside the dispatcher.
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, t);
    c.after_external_call();
    assert_eq!(safe_status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // Statuses outside a safe scope are never cached.
    attach_tex(&mut c, GL_COLOR_ATTACHMENT0, 0);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);
}
