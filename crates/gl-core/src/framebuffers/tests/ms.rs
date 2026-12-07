//! Emulated multisample images: renderbuffers, clears, resolves, multisample blits, mixed framebuffers.

use gpu::LoadOp;

use super::*;
use crate::framebuffers::TexAttach;

fn e(r: crate::GlResult<()>) -> GLenum {
    r.unwrap_err().code
}

/// A multisample renderbuffer of `n` samples (left bound).
fn ms_rbo(c: &mut Context, fmt: GLenum, n: i32, w: i32, h: i32) -> u32 {
    let r = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, r).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, n, fmt, w, h, "t").unwrap();
    r
}

fn attach_rb(c: &mut Context, target: GLenum, point: GLenum, rb: u32) {
    c.framebuffer_renderbuffer_target(target, point, GL_RENDERBUFFER, rb).unwrap();
}

/// A framebuffer bound to `target` with the renderbuffer at `point`.
fn fbo_rb(c: &mut Context, target: GLenum, point: GLenum, rb: u32) -> u32 {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(target, f).unwrap();
    attach_rb(c, target, point, rb);
    f
}

fn fbo_tex(c: &mut Context, target: GLenum, t: u32) -> u32 {
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(target, f).unwrap();
    c.framebuffer_texture_target(target, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    f
}

fn draws(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::Draw { .. })).count()
}

fn shader_with(a: &gpu::testing::NullAdapter, needle: &str) -> Vec<String> {
    a.shaders().into_iter().filter(|s| s.contains(needle)).collect()
}

#[test]
fn emulated_renderbuffers_keep_their_gl_sample_count() {
    let (mut c, a) = ctx();
    ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES).unwrap(), 8);
    let d = a.created_textures().last().unwrap().1.clone();
    assert_eq!((d.sample_count, d.size.depth_or_array_layers), (1, 8));
    // A count between two supported ones rounds up.
    ms_rbo(&mut c, GL_RGBA8, 3, 8, 8);
    assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES).unwrap(), 4);
    assert_eq!(a.created_textures().last().unwrap().1.sample_count, 4);
    // The 32-bit float format cannot be multisampled by WebGPU.
    ms_rbo(&mut c, GL_RGBA32F, 4, 8, 8);
    let d = a.created_textures().last().unwrap().1.clone();
    assert_eq!((d.sample_count, d.size.depth_or_array_layers), (1, 4));
    // Depth starts at 1 in every sample layer, RGB formats read alpha 1.
    let (mut c, a) = ctx();
    ms_rbo(&mut c, GL_DEPTH_COMPONENT24, 8, 4, 4);
    let cmds = submitted(&mut c, &a);
    let depth_clears = cmds.iter().filter(|m| matches!(m, Command::BeginRenderPass(p) if p.depth_stencil.is_some_and(|d| d.depth.is_some_and(|(l, _)| l == LoadOp::Clear(1.0))))).count();
    assert_eq!(depth_clears, 8);
}

#[test]
fn clearing_an_emulated_framebuffer_clears_every_sample_layer() {
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_RGBA32F, 4, 8, 8);
    fbo_rb(&mut c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, r);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let clears: Vec<_> = cmds
        .iter()
        .filter_map(|m| match m {
            Command::BeginRenderPass(p) => p.color.first().copied().flatten().filter(|c| matches!(c.load, LoadOp::Clear(_))),
            _ => None,
        })
        .collect();
    assert_eq!(clears.len(), 4, "{cmds:?}");
    let mut views: Vec<_> = clears.iter().map(|c| c.view).collect();
    views.dedup();
    assert_eq!(views.len(), 4);
    // Each pass renders to a 2D view of one array layer.
    let layers: Vec<u32> = a.created_views().into_iter().filter(|v| views.contains(&v.0)).map(|v| v.2.base_array_layer).collect();
    assert_eq!(layers, vec![0, 1, 2, 3]);
}

#[test]
fn resolving_an_emulated_float_image_averages_the_sample_layers() {
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, r);
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_tex(&mut c, GL_DRAW_FRAMEBUFFER, t);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1, "{cmds:?}");
    let avg = shader_with(&a, "texture_2d_array<f32>");
    assert_eq!(avg.len(), 1);
    assert!(avg[0].contains("for (var s = 0; s < n; s++)") && avg[0].contains("textureLoad(t, ic, s, 0)"));
}

#[test]
fn resolving_integer_and_depth_images_loads_sample_zero() {
    // Integer color of an emulated image.
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_RGBA32UI, 4, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, r);
    let t = tex2d(&mut c, GL_RGBA32UI, 8, 8);
    fbo_tex(&mut c, GL_DRAW_FRAMEBUFFER, t);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1);
    let s = shader_with(&a, "texture_2d_array<u32>");
    assert_eq!(s.len(), 1);
    assert!(s[0].contains("textureLoad(t, ic, 0, 0)") && !s[0].contains("for (var"));
    // Native 4-sample depth: loaded from the multisampled depth texture.
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_DEPTH_COMPONENT24, 4, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, r);
    let rd = rbo(&mut c, GL_DEPTH_COMPONENT24, 8, 8);
    let fd = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    attach_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, rd);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_DEPTH_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1, "{cmds:?}");
    assert_eq!(shader_with(&a, "texture_depth_multisampled_2d").len(), 1);
    // ... and a stencil buffer likewise.
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_DEPTH24_STENCIL8, 4, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_READ_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, r);
    let rd = rbo(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    let fd = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, fd).unwrap();
    attach_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, rd);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_STENCIL_BUFFER_BIT, GL_NEAREST).unwrap();
    submitted(&mut c, &a);
    assert!(!shader_with(&a, "texture_multisampled_2d<u32>").is_empty());
}

#[test]
fn multisample_to_multisample_blits() {
    // Emulated to emulated of one format: the sample layers are copied in one go.
    let (mut c, a) = ctx();
    let s = ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, s);
    let d = ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, d);
    c.blit_framebuffer([0, 0, 4, 4], [2, 2, 6, 6], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    let copies: Vec<_> = cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).collect();
    assert_eq!(copies.len(), 1, "{cmds:?}");
    let Command::CopyTextureToTexture { size, dst, .. } = copies[0] else { unreachable!() };
    assert_eq!((size.width, size.height, size.depth_or_array_layers, dst.origin.x, dst.origin.y), (4, 4, 8, 2, 2));
    // Native 4-sample images: a partial blit shades per destination sample.
    let (mut c, a) = ctx();
    let s = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, s);
    let d = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, d);
    c.blit_framebuffer([0, 0, 4, 4], [2, 2, 6, 6], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1, "{cmds:?}");
    assert_eq!(shader_with(&a, "@builtin(sample_index)").len(), 1);
    // A whole same-format blit of native images is a plain copy.
    let (mut c, a) = ctx();
    let s = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, s);
    let d = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, d);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!((draws(&cmds), cmds.iter().filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count()), (0, 1));
    // Depth, emulated: one pass per destination sample.
    let (mut c, a) = ctx();
    let s = ms_rbo(&mut c, GL_DEPTH_COMPONENT32F, 8, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, s);
    let d = ms_rbo(&mut c, GL_DEPTH_COMPONENT32F, 8, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_DRAW_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, d);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_DEPTH_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 8, "{cmds:?}");
    assert!(!shader_with(&a, "texture_depth_2d_array").is_empty());
    // Differing sample counts stay an error.
    let (mut c, _) = ctx();
    let s = ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, s);
    let d = ms_rbo(&mut c, GL_RGBA8, 16, 8, 8);
    fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, d);
    assert_eq!(e(c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST)), GL_INVALID_OPERATION);
}

#[test]
fn single_sample_sources_replicate_into_multisample_destinations() {
    // Emulated destination: one blit pass per sample layer.
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_tex(&mut c, GL_READ_FRAMEBUFFER, t);
    let d = ms_rbo(&mut c, GL_RGBA32F, 4, 8, 8);
    fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, d);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 4, "{cmds:?}");
    // Native destination: one pass into the multisample texture.
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_tex(&mut c, GL_READ_FRAMEBUFFER, t);
    let d = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, d);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 8, 8], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
    assert_eq!(draws(&submitted(&mut c, &a)), 1);
}

#[test]
fn scaled_resolves_run_their_own_pass() {
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, r);
    let t = tex2d(&mut c, GL_RGBA8, 16, 16);
    fbo_tex(&mut c, GL_DRAW_FRAMEBUFFER, t);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 16, 16], GL_COLOR_BUFFER_BIT, 0x90BA).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(draws(&cmds), 1, "{cmds:?}");
    let s = shader_with(&a, "fn fetch");
    assert_eq!(s.len(), 1);
    assert!(s[0].contains("texture_multisampled_2d<f32>"));
    // Emulated sources load the sample layers.
    let (mut c, a) = ctx();
    let r = ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    fbo_rb(&mut c, GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, r);
    let t = tex2d(&mut c, GL_RGBA8, 16, 16);
    fbo_tex(&mut c, GL_DRAW_FRAMEBUFFER, t);
    c.blit_framebuffer([0, 0, 8, 8], [0, 0, 16, 16], GL_COLOR_BUFFER_BIT, 0x90BB).unwrap();
    submitted(&mut c, &a);
    assert!(shader_with(&a, "fn fetch").iter().any(|s| s.contains("texture_2d_array<f32>") && s.contains("M[i32(2.0 * f.x + 8.0 * f.y)]")));
    // Integer sources and single-sample sources are errors.
    let (mut c, _) = ctx();
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_tex(&mut c, GL_READ_FRAMEBUFFER, t0);
    let t = tex2d(&mut c, GL_RGBA8, 16, 16);
    fbo_tex(&mut c, GL_DRAW_FRAMEBUFFER, t);
    assert_eq!(e(c.blit_framebuffer([0, 0, 8, 8], [0, 0, 16, 16], GL_COLOR_BUFFER_BIT, 0x90BA)), GL_INVALID_OPERATION);
}

#[test]
fn native_and_emulated_attachments_share_a_framebuffer() {
    let (mut c, a) = ctx();
    // 4 samples: RGBA8 is native, RGBA32F emulated.
    let native = ms_rbo(&mut c, GL_RGBA8, 4, 8, 8);
    let emulated = ms_rbo(&mut c, GL_RGBA32F, 4, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, native);
    attach_rb(&mut c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, emulated);
    c.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1]).unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    let t = c.draw_targets().unwrap();
    // The native attachment was converted: every attachment is rendered per sample.
    assert_eq!((t.ms_emu, t.samples), (4, 1));
    assert!(c.share.lock().renderbuffers.get(native).unwrap().ms_emu.is_some());
    // Converting copies each sample into its layer (one pass per sample) and keeps the GL count.
    let cmds = submitted(&mut c, &a);
    assert!(draws(&cmds) >= 4, "{cmds:?}");
    assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES).unwrap(), 4);
    // Per-sample targets are different layers.
    let t1 = c.fb_targets_sample(f, None, 1).unwrap();
    assert_ne!(t.colors[0].unwrap().view, t1.colors[0].unwrap().view);
    assert_ne!(t.colors[1].unwrap().view, t1.colors[1].unwrap().view);
}

#[test]
fn emulated_attachments_of_different_sizes_are_unsupported() {
    let (mut c, _) = ctx();
    let a = ms_rbo(&mut c, GL_RGBA8, 8, 8, 8);
    let b = ms_rbo(&mut c, GL_RGBA8, 8, 4, 4);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, a);
    attach_rb(&mut c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, b);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_UNSUPPORTED);
}

#[test]
fn merging_depth_and_stencil_renderbuffers_keeps_emulation() {
    let (mut c, a) = ctx();
    let d = ms_rbo(&mut c, GL_DEPTH_COMPONENT24, 8, 8, 8);
    let s = ms_rbo(&mut c, GL_STENCIL_INDEX8, 8, 8, 8);
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    attach_rb(&mut c, GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, d);
    attach_rb(&mut c, GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, s);
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_COMPLETE);
    let g = a.created_textures().last().unwrap().1.clone();
    assert_eq!((g.sample_count, g.size.depth_or_array_layers), (1, 8));
    assert!(c.share.lock().renderbuffers.get(d).unwrap().ms_emu.is_some());
}

#[test]
fn sample_positions_of_the_draw_framebuffer() {
    let (mut c, _) = ctx();
    assert_eq!(c.multisample_position(GL_SAMPLES, 0).unwrap_err().code, GL_INVALID_ENUM);
    // The default framebuffer is single-sampled.
    assert_eq!(c.multisample_position(GL_SAMPLE_POSITION, 0).unwrap_err().code, GL_INVALID_VALUE);
    for (n, p0) in [(4, [0.5 - 2.0 / 16.0, 0.5 - 6.0 / 16.0]), (2, [0.75, 0.75]), (8, [0.5 + 1.0 / 16.0, 0.5 - 3.0 / 16.0])] {
        let rb = ms_rbo(&mut c, GL_RGBA8, n, 4, 4);
        fbo_rb(&mut c, GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, rb);
        assert_eq!(c.multisample_position(GL_SAMPLE_POSITION, 0).unwrap(), p0, "{n} samples");
        assert!(c.multisample_position(GL_SAMPLE_POSITION, n as u32 - 1).is_ok());
        assert_eq!(c.multisample_position(GL_SAMPLE_POSITION, n as u32).unwrap_err().code, GL_INVALID_VALUE);
    }
}
