//! Separate depth and stencil images that do not share storage (other textures, other levels of one texture,
//! renderbuffers of other sizes): complete, rendered through one combined stand-in whose two aspects are synced with
//! the two images (`merge.rs` `split_depth_stencil`, `draw/targets.rs` `record_split_sync`).

use gpu::{TextureAspect, TextureFormat};

use super::*;
use crate::framebuffers::{SplitPart, TexAttach};
use crate::textures::PixelSrc;

fn status(c: &mut Context) -> GLenum {
    c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap()
}

fn new_fbo(c: &mut Context) {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
}

/// A 2D texture of `fmt` with one level per entry of `sizes` (square), left bound.
fn tex_levels(c: &mut Context, fmt: GLenum, sizes: &[i32]) -> u32 {
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    let (f, ty) = crate::formats::default_transfer_format(fmt);
    for (level, &n) in sizes.iter().enumerate() {
        c.tex_image(2, GL_TEXTURE_2D, level as i32, fmt, n, n, 1, 0, f, ty, PixelSrc::None).unwrap();
    }
    t
}

fn attach_tex(c: &mut Context, point: GLenum, t: u32, level: i32) {
    c.framebuffer_texture_target(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, t, level, Some(0), TexAttach::Tex2D, "t").unwrap();
}

#[test]
fn separate_depth_and_stencil_textures_are_complete() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let d = tex_levels(&mut c, GL_DEPTH32F_STENCIL8, &[8]);
    let s = tex_levels(&mut c, GL_DEPTH24_STENCIL8, &[8]);
    attach_tex(&mut c, GL_DEPTH_ATTACHMENT, d, 0);
    attach_tex(&mut c, GL_STENCIL_ATTACHMENT, s, 0);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    // A depth texture with a stencil renderbuffer of another size: complete too (the intersection is the size).
    let r = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, r).unwrap();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
}

#[test]
fn separate_images_render_through_one_combined_stand_in() {
    let (mut c, a) = ctx();
    new_fbo(&mut c);
    let d = tex_levels(&mut c, GL_DEPTH32F_STENCIL8, &[8]);
    let s = tex_levels(&mut c, GL_DEPTH24_STENCIL8, &[8]);
    attach_tex(&mut c, GL_DEPTH_ATTACHMENT, d, 0);
    attach_tex(&mut c, GL_STENCIL_ATTACHMENT, s, 0);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    let t = c.draw_targets().unwrap();
    let depth = t.depth.clone().unwrap();
    // (`format_of` falls back when the device lacks the float combined format: the stand-in follows that.)
    let wide = c.format_of(GL_DEPTH32F_STENCIL8).unwrap().gpu;
    assert_eq!((depth.format, depth.width, depth.height), (wide, 8, 8));
    assert!(depth.depth && depth.stencil);
    assert_eq!(t.proxies.len(), 2);
    assert_eq!((t.proxies[0].split, t.proxies[1].split), (Some(SplitPart::Depth), Some(SplitPart::Stencil)));
    assert!(t.proxies.iter().all(|p| p.proxy == depth.texture && p.combined == wide));
    assert_ne!(t.proxies[0].real, t.proxies[1].real);
    // The depth and the stencil of the two images are copied in before a pass ...
    c.sync_proxies_in(&t.proxies, t.width, t.height);
    c.flush();
    let views = a.created_views();
    assert!(views.iter().any(|(_, tex, v)| *tex == t.proxies[0].real && v.aspect == TextureAspect::DepthOnly));
    assert!(views.iter().any(|(_, tex, v)| *tex == t.proxies[1].real && v.aspect == TextureAspect::StencilOnly));
    // ... and out again after it.
    let before = a.created_views().len();
    c.sync_proxies_out(&t.proxies, t.width, t.height);
    c.flush();
    assert!(a.created_views().len() > before);
}

#[test]
fn stand_in_is_depth_24_stencil_8_without_float_depth() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let d = tex_levels(&mut c, GL_DEPTH24_STENCIL8, &[8]);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 8, 8);
    attach_tex(&mut c, GL_DEPTH_ATTACHMENT, d, 0);
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s).unwrap();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    let t = c.draw_targets().unwrap();
    assert_eq!(t.depth.unwrap().format, TextureFormat::Depth24PlusStencil8);
}

#[test]
fn levels_of_one_texture_are_separate_images() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = tex_levels(&mut c, GL_DEPTH24_STENCIL8, &[8, 4]);
    // (Levels 0 and 1 make the texture mipmap complete, as an attached level other than the base needs: GL 4.6 9.4.1.)
    c.tex_parameter(crate::textures::TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MAX_LEVEL, &[1.0], crate::textures::ParamVariant::I).unwrap();
    attach_tex(&mut c, GL_DEPTH_ATTACHMENT, t, 0);
    attach_tex(&mut c, GL_STENCIL_ATTACHMENT, t, 1);
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    let targets = c.draw_targets().unwrap();
    // The framebuffer is the intersection of the two levels.
    assert_eq!((targets.width, targets.height), (4, 4));
    assert_eq!(targets.proxies.len(), 2);
    assert_eq!((targets.proxies[0].real, targets.proxies[0].level), (targets.proxies[1].real, 0));
    assert_eq!((targets.proxies[1].split, targets.proxies[1].level), (Some(SplitPart::Stencil), 1));
}

#[test]
fn mergeable_renderbuffers_still_share_storage_without_a_stand_in() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let d = rbo(&mut c, GL_DEPTH24_STENCIL8, 4, 4);
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 4, 4);
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, d).unwrap();
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s).unwrap();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    let t = c.draw_targets().unwrap();
    assert!(t.proxies.is_empty());
}

#[test]
fn multisample_separate_images_stay_unsupported() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let d = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, d).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_DEPTH_COMPONENT24, 4, 4, "t").unwrap();
    let s = rbo(&mut c, GL_STENCIL_INDEX8, 8, 8);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_STENCIL_INDEX8, 8, 8, "t").unwrap();
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, d).unwrap();
    c.framebuffer_renderbuffer_target(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s).unwrap();
    assert_eq!(status(&mut c), GL_FRAMEBUFFER_UNSUPPORTED);
}
