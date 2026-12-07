//! OVR_multiview (attachments, queries, completeness, per-view clears and targets) and
//! AMD_framebuffer_multisample_advanced (storage samples, limits).

use gpu::LoadOp;

use super::*;
use crate::framebuffers::TexAttach;
use crate::textures::TexRef;

const A2D: GLenum = GL_TEXTURE_2D_ARRAY;

fn array_tex(c: &mut Context, fmt: GLenum, w: i32, h: i32, layers: i32) -> u32 {
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(A2D, t).unwrap();
    c.tex_storage(3, TexRef::Bound(A2D), 1, fmt, w, h, layers).unwrap();
    t
}

fn new_fbo(c: &mut Context) -> u32 {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    f
}

fn mv(c: &mut Context, point: GLenum, t: u32, base: i32, views: i32) -> crate::GlResult<()> {
    c.framebuffer_texture_multiview(GL_FRAMEBUFFER, point, t, 0, base, views)
}

fn param(c: &mut Context, point: GLenum, pname: GLenum) -> i32 {
    c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, point, pname).unwrap()
}

#[test]
fn multiview_attachments_are_queried_and_validated() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = array_tex(&mut c, GL_RGBA8, 4, 4, 4);
    mv(&mut c, GL_COLOR_ATTACHMENT0, t, 1, 2).unwrap();
    assert_eq!(param(&mut c, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR), 2);
    assert_eq!(param(&mut c, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR), 1);
    assert_eq!(param(&mut c, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_LAYERED), 0);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    assert_eq!(c.fb_view_count(c.draw_framebuffer_name()), 2);
    // Other attachments report no views.
    let t2 = array_tex(&mut c, GL_RGBA8, 4, 4, 4);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, 0, t2, 0, Some(3), TexAttach::Layer, "t").unwrap();
    assert_eq!(param(&mut c, GL_COLOR_ATTACHMENT1, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR), 0);
    assert_eq!(param(&mut c, GL_COLOR_ATTACHMENT1, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR), 0);
    // GL_MAX_VIEWS_OVR.
    assert_eq!(c.get(GL_MAX_VIEWS_OVR).unwrap().as_slice(), &[crate::query::Value::Int(6)]);
    // Errors: view counts, layers beyond the limit, non-array textures, the default framebuffer.
    assert_eq!(mv(&mut c, GL_COLOR_ATTACHMENT0, t, 0, 0).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(mv(&mut c, GL_COLOR_ATTACHMENT0, t, 0, 7).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(mv(&mut c, GL_COLOR_ATTACHMENT0, t, -1, 2).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(mv(&mut c, GL_COLOR_ATTACHMENT0, t, 255, 2).unwrap_err().code, GL_INVALID_VALUE);
    let plain = tex2d(&mut c, GL_RGBA8, 4, 4);
    assert_eq!(mv(&mut c, GL_COLOR_ATTACHMENT0, plain, 0, 2).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.framebuffer_texture_multiview(GL_TEXTURE_2D, GL_COLOR_ATTACHMENT0, t, 0, 0, 2).unwrap_err().code, GL_INVALID_ENUM);
    // Detaching needs no view count.
    mv(&mut c, GL_COLOR_ATTACHMENT0, 0, 0, 0).unwrap();
    assert_eq!(c.fb_view_count(c.draw_framebuffer_name()), 0);
    // The named variant.
    let f = c.draw_framebuffer_name();
    c.named_framebuffer_texture_multiview(f, GL_COLOR_ATTACHMENT2, t, 0, 0, 3).unwrap();
    assert_eq!(c.fb_view_count(f), 3);
    c.bind_framebuffer(GL_FRAMEBUFFER, 0).unwrap();
    assert_eq!(mv(&mut c, GL_COLOR_ATTACHMENT0, t, 0, 2).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn multiview_completeness() {
    let (mut c, _) = ctx();
    new_fbo(&mut c);
    let t = array_tex(&mut c, GL_RGBA8, 4, 4, 2);
    // Layers 1 .. 3 do not exist in a two-layer texture.
    mv(&mut c, GL_COLOR_ATTACHMENT0, t, 1, 2).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
    mv(&mut c, GL_COLOR_ATTACHMENT0, t, 0, 2).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    // Every attachment has the same number of views.
    let t2 = array_tex(&mut c, GL_RGBA8, 4, 4, 4);
    mv(&mut c, GL_COLOR_ATTACHMENT1, t2, 0, 1).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR);
    mv(&mut c, GL_COLOR_ATTACHMENT1, t2, 2, 2).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    // A single-layer attachment next to a multiview one.
    let plain = tex2d(&mut c, GL_RGBA8, 4, 4);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, plain, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR);
}

fn clear_views(cmds: &[Command], a: &gpu::testing::NullAdapter) -> Vec<u32> {
    let views = a.created_views();
    cmds.iter()
        .filter_map(|m| match m {
            Command::BeginRenderPass(p) => p.color.first().copied().flatten().and_then(|c| match c.load {
                LoadOp::Clear(_) => views.iter().find(|x| x.0 == c.view).map(|x| x.2.base_array_layer),
                _ => None,
            }),
            _ => None,
        })
        .collect()
}

#[test]
fn clearing_a_multiview_framebuffer_clears_every_view() {
    let (mut c, a) = ctx();
    new_fbo(&mut c);
    let t = array_tex(&mut c, GL_RGBA8, 4, 4, 4);
    mv(&mut c, GL_COLOR_ATTACHMENT0, t, 1, 2).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert!(c.mv_view().is_none());
    let cmds = submitted(&mut c, &a);
    let layers: Vec<u32> = clear_views(&cmds, &a);
    assert_eq!(layers, vec![1, 2]);
    // Reads (and a plain target resolve) see view 0.
    let t = c.fb_targets(c.draw_framebuffer_name(), None).unwrap();
    assert_eq!(t.colors[0].as_ref().unwrap().layer, 1);
    // The per-view helper selects the view's layer; views beyond the count clamp to the last one.
    let l = c.with_mv_view(1, |c| c.fb_targets(c.draw_framebuffer_name(), None).unwrap().colors[0].as_ref().unwrap().layer);
    assert_eq!(l, 2);
    let l = c.with_mv_view(5, |c| c.fb_targets(c.draw_framebuffer_name(), None).unwrap().colors[0].as_ref().unwrap().layer);
    assert_eq!(l, 2);
    assert!(c.mv_view().is_none());
}

#[test]
fn clear_buffer_of_a_multiview_framebuffer_runs_per_view() {
    let (mut c, a) = ctx();
    new_fbo(&mut c);
    let t = array_tex(&mut c, GL_RGBA8, 4, 4, 3);
    mv(&mut c, GL_COLOR_ATTACHMENT0, t, 0, 3).unwrap();
    c.clear_bufferfv(GL_COLOR, 0, &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let cmds = submitted(&mut c, &a);
    let layers: Vec<u32> = clear_views(&cmds, &a);
    assert_eq!(layers, vec![0, 1, 2]);
}

#[test]
fn advanced_multisample_renderbuffers_report_storage_samples() {
    let (mut c, _) = ctx();
    let r = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    let samples = |c: &mut Context, p| c.get_renderbuffer_parameter(GL_RENDERBUFFER, p).unwrap();
    // Color: fewer storage samples than coverage samples.
    c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 8, 4, GL_RGBA8, 8, 8).unwrap();
    assert_eq!(samples(&mut c, GL_RENDERBUFFER_SAMPLES), 8);
    assert_eq!(samples(&mut c, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD), 4);
    // Equal counts, and a plain storage call, report the sample count again.
    c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 4, 4, GL_RGBA8, 8, 8).unwrap();
    assert_eq!(samples(&mut c, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD), 4);
    c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 8, 2, GL_RGBA8, 8, 8).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 2, GL_RGBA8, 8, 8, "t").unwrap();
    assert_eq!(samples(&mut c, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD), 2);
    // Errors: storage above coverage, negative, too many, depth / stencil with different counts.
    let bad = |c: &mut Context, s, ss, f| c.renderbuffer_storage_advanced(GL_RENDERBUFFER, s, ss, f, 8, 8).unwrap_err().code;
    assert_eq!(bad(&mut c, 4, 8, GL_RGBA8), GL_INVALID_OPERATION);
    assert_eq!(bad(&mut c, 64, 4, GL_RGBA8), GL_INVALID_OPERATION);
    assert_eq!(bad(&mut c, 8, 4, GL_DEPTH24_STENCIL8), GL_INVALID_OPERATION);
    assert_eq!(bad(&mut c, -1, 0, GL_RGBA8), GL_INVALID_VALUE);
    c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 4, 4, GL_DEPTH24_STENCIL8, 8, 8).unwrap();
    assert_eq!(c.renderbuffer_storage_advanced(GL_TEXTURE_2D, 4, 4, GL_RGBA8, 8, 8).unwrap_err().code, GL_INVALID_ENUM);
    // The named variant; an unknown name and no bound renderbuffer.
    c.named_renderbuffer_storage_advanced(r, 8, 2, GL_RGBA8, 4, 4).unwrap();
    assert_eq!(c.get_named_renderbuffer_parameter(r, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD).unwrap(), 2);
    assert_eq!(c.named_renderbuffer_storage_advanced(999, 4, 4, GL_RGBA8, 4, 4).unwrap_err().code, GL_INVALID_OPERATION);
    c.bind_renderbuffer(GL_RENDERBUFFER, 0).unwrap();
    assert_eq!(c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 4, 4, GL_RGBA8, 4, 4).unwrap_err().code, GL_INVALID_OPERATION);
    // The limits and the mode list.
    for p in [GL_MAX_COLOR_FRAMEBUFFER_SAMPLES_AMD, GL_MAX_COLOR_FRAMEBUFFER_STORAGE_SAMPLES_AMD, GL_MAX_DEPTH_STENCIL_FRAMEBUFFER_SAMPLES_AMD] {
        assert_eq!(c.get(p).unwrap().as_slice(), &[crate::query::Value::Int(32)]);
    }
    assert_eq!(c.get(GL_NUM_SUPPORTED_MULTISAMPLE_MODES_AMD).unwrap().as_slice(), &[crate::query::Value::Int(5)]);
    assert_eq!(c.get(GL_SUPPORTED_MULTISAMPLE_MODES_AMD).unwrap().len(), 15);
}

#[test]
fn advanced_multisample_queries_in_native_es() {
    // The ES_MORE string list offers AMD_framebuffer_multisample_advanced to native ES contexts: the limits and the
    // mode list answer there too, and the storage calls behave as on desktop.
    let (mut c, _) = crate::context::test_context_with(|a| {
        a.profile = crate::context::Profile::Es;
        a.api_gles = true;
    });
    for p in [GL_MAX_COLOR_FRAMEBUFFER_SAMPLES_AMD, GL_MAX_COLOR_FRAMEBUFFER_STORAGE_SAMPLES_AMD, GL_MAX_DEPTH_STENCIL_FRAMEBUFFER_SAMPLES_AMD] {
        assert_eq!(c.get(p).unwrap().as_slice(), &[crate::query::Value::Int(32)]);
    }
    assert_eq!(c.get(GL_NUM_SUPPORTED_MULTISAMPLE_MODES_AMD).unwrap().as_slice(), &[crate::query::Value::Int(5)]);
    assert_eq!(c.get(GL_SUPPORTED_MULTISAMPLE_MODES_AMD).unwrap().len(), 15);
    let r = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 8, 4, GL_RGBA8, 8, 8).unwrap();
    assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_STORAGE_SAMPLES_AMD).unwrap(), 4);
    assert_eq!(c.renderbuffer_storage_advanced(GL_RENDERBUFFER, 2, 3, GL_RGBA8, 8, 8).unwrap_err().code, GL_INVALID_OPERATION);
}
