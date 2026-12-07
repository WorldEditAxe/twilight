//! Default framebuffer configurations (formats, multisampling, double buffering, stereo), buffer selection, swaps and
//! surfaces (port of the behaviour of `src/gl/framebuffers/default.ts`, plus real stereo buffers).

use gpu::{LoadOp, RenderPassDesc, TextureFormat};

use super::*;
use crate::framebuffers::{Buf, SurfaceConfig};
use crate::textures::PixelDst;
use crate::{ContextAttribs, Value};

/// A context whose initial clear is still recorded (`ctx()` drops it).
fn new_ctx(f: impl FnOnce(&mut ContextAttribs)) -> (Context, Arc<NullAdapter>) {
    let a = Arc::new(NullAdapter::default());
    let mut at = ContextAttribs::default();
    f(&mut at);
    (Context::new(a.clone(), &at, None), a)
}

/// A context with the clear dropped.
fn cfg_ctx(f: impl FnOnce(&mut ContextAttribs)) -> Ctx {
    crate::context::test_context_with(f)
}

fn passes(a: &NullAdapter) -> Vec<RenderPassDesc> {
    a.submitted()
        .into_iter()
        .flat_map(|l| l.commands)
        .filter_map(|c| if let Command::BeginRenderPass(d) = c { Some(d) } else { None })
        .collect()
}

fn int(c: &mut Context, p: GLenum) -> i64 {
    match c.get(p).unwrap().as_slice() {
        [Value::Int(i)] => *i,
        [Value::Bool(b)] => i64::from(*b),
        [Value::Enum(e)] => i64::from(*e),
        v => panic!("{v:?}"),
    }
}

/// A window-system surface starts with depth 0 (what NVIDIA and Mesa give a new EGL pbuffer; programs that never clear
/// the window's depth with reverse depth depend on it). (The context's own buffers keep depth 1: see
/// `single_buffered_new_context_clears_once`.)
#[test]
fn a_new_surface_starts_with_depth_zero() {
    let (mut c, a) = cfg_ctx(|_| {});
    c.submit();
    let n = passes(&a).len();
    let s = c.create_surface(8, 8, None);
    let p = passes(&a);
    let ds = p[n].depth_stencil.unwrap();
    assert_eq!((ds.depth.unwrap().0, ds.stencil.unwrap().0), (LoadOp::Clear(0.0), LoadOp::Clear(0)));
    s.resize(4, 4);
    let p = passes(&a);
    assert_eq!(p.last().unwrap().depth_stencil.unwrap().depth.unwrap().0, LoadOp::Clear(0.0));
}

fn param(c: &mut Context, att: GLenum, p: GLenum) -> i32 {
    c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, att, p).unwrap()
}

fn view_of(c: &Context, b: Buf) -> gpu::TextureViewId {
    c.framebuffers.default.buf(b).view
}

#[test]
fn single_buffered_new_context_clears_once() {
    let (mut c, a) = new_ctx(|_| {});
    c.submit();
    let p = passes(&a);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].color[0].unwrap().load, LoadOp::Clear([0.0; 4]));
    assert!(p[0].color[0].unwrap().resolve_target.is_none());
    let ds = p[0].depth_stencil.unwrap();
    assert_eq!((ds.depth.unwrap().0, ds.stencil.unwrap().0), (LoadOp::Clear(1.0), LoadOp::Clear(0)));
}

#[test]
fn without_alpha_the_clear_alpha_is_one() {
    let (mut c, a) = new_ctx(|at| at.alpha = false);
    c.submit();
    assert_eq!(passes(&a)[0].color[0].unwrap().load, LoadOp::Clear([0.0, 0.0, 0.0, 1.0]));
    assert_eq!(c.framebuffer_bits(GL_ALPHA_BITS), 0);
    assert!(c.draw_targets().unwrap().colors[0].unwrap().no_alpha);
}

#[test]
fn only_the_depth_and_stencil_buffers_the_context_has_are_cleared() {
    let (mut c, a) = new_ctx(|at| at.stencil = false);
    c.submit();
    let ds = passes(&a)[0].depth_stencil.unwrap();
    assert_eq!(ds.depth, Some((LoadOp::Clear(1.0), true)));
    assert_eq!(ds.stencil, Some((LoadOp::Load, true)));
    let (mut c, a) = new_ctx(|at| (at.depth, at.stencil) = (false, false));
    c.submit();
    assert!(passes(&a)[0].depth_stencil.is_none());
}

#[test]
fn double_buffering_adds_a_cleared_front_buffer() {
    let (mut c, a) = new_ctx(|at| at.double_buffered = true);
    c.submit();
    let p = passes(&a);
    assert_eq!(p.len(), 2);
    assert_eq!(p[0].color[0].unwrap().view, view_of(&c, Buf::BackLeft));
    assert!(p[0].depth_stencil.is_some());
    assert_eq!(p[1].color[0].unwrap().view, view_of(&c, Buf::FrontLeft));
    assert!(p[1].depth_stencil.is_none());
    assert_ne!(view_of(&c, Buf::BackLeft), view_of(&c, Buf::FrontLeft));
}

#[test]
fn draw_buffer_selection_double_buffered() {
    let (mut c, _) = cfg_ctx(|at| at.double_buffered = true);
    let (back, front) = (view_of(&c, Buf::BackLeft), view_of(&c, Buf::FrontLeft));
    let t = c.draw_targets().unwrap();
    assert_eq!((t.colors[0].unwrap().view, t.split), (back, 1));
    c.draw_buffer(GL_FRONT).unwrap();
    let t = c.draw_targets().unwrap();
    assert_eq!((t.colors[0].unwrap().view, t.split), (front, 1));
    c.draw_buffer(GL_FRONT_LEFT).unwrap();
    assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().view, front);
    // GL_FRONT_AND_BACK / GL_LEFT: back then front, one set each.
    for b in [GL_FRONT_AND_BACK, GL_LEFT] {
        c.draw_buffer(b).unwrap();
        let t = c.draw_targets().unwrap();
        assert_eq!((t.colors[0].unwrap().view, t.split, t.depth.is_some()), (back, 2, true));
        let t1 = c.fb_targets_split(0, None, 0, 1).unwrap();
        assert_eq!((t1.colors[0].unwrap().view, t1.depth.is_none()), (front, true));
    }
    // A mono context's right buffers draw to the back buffer (the TS behaviour).
    c.draw_buffer(GL_RIGHT).unwrap();
    assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().view, back);
}

#[test]
fn single_buffered_names_alias_one_texture() {
    let (mut c, _) = cfg_ctx(|_| {});
    let back = view_of(&c, Buf::BackLeft);
    for b in [GL_FRONT, GL_FRONT_LEFT, GL_BACK, GL_FRONT_AND_BACK, GL_LEFT] {
        c.draw_buffer(b).unwrap();
        let t = c.draw_targets().unwrap();
        assert_eq!((t.colors[0].unwrap().view, t.split), (back, 1), "{b:#x}");
    }
    c.read_buffer(GL_FRONT).unwrap();
    assert_eq!(c.read_color_image(0, false).unwrap().view, back);
    assert_eq!(int(&mut c, GL_STEREO), 0);
}

#[test]
fn reads_use_the_selected_buffer() {
    let (mut c, _) = cfg_ctx(|at| at.double_buffered = true);
    let (back, front) = (view_of(&c, Buf::BackLeft), view_of(&c, Buf::FrontLeft));
    assert_eq!(c.read_color_image(0, false).unwrap().view, back);
    for (b, want) in [(GL_FRONT, front), (GL_FRONT_LEFT, front), (GL_LEFT, front), (GL_BACK, back), (GL_BACK_LEFT, back)] {
        c.read_buffer(b).unwrap();
        assert_eq!(c.read_color_image(0, false).unwrap().view, want, "{b:#x}");
    }
    assert_eq!(c.read_buffer(GL_RIGHT).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.read_buffer(GL_BACK_RIGHT).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn stereo_buffers() {
    let (mut c, _) = cfg_ctx(|at| (at.stereo, at.double_buffered) = (true, true));
    let v = |b| view_of(&c, b);
    let views = [v(Buf::BackLeft), v(Buf::FrontLeft), v(Buf::BackRight), v(Buf::FrontRight)];
    for i in 0..4 {
        for j in 0..i {
            assert_ne!(views[i], views[j]);
        }
    }
    assert_eq!(int(&mut c, GL_STEREO), 1);
    // The default draw buffer GL_BACK is both back buffers.
    let t = c.draw_targets().unwrap();
    assert_eq!((t.colors[0].unwrap().view, t.split), (views[0], 2));
    assert_eq!(c.fb_targets_split(0, None, 0, 1).unwrap().colors[0].unwrap().view, views[2]);
    // Table 17.4: name -> buffers (back before front).
    let sets = [
        (GL_FRONT, vec![views[1], views[3]]),
        (GL_BACK, vec![views[0], views[2]]),
        (GL_LEFT, vec![views[0], views[1]]),
        (GL_RIGHT, vec![views[2], views[3]]),
        (GL_FRONT_AND_BACK, vec![views[0], views[2], views[1], views[3]]),
        (GL_FRONT_RIGHT, vec![views[3]]),
        (GL_BACK_RIGHT, vec![views[2]]),
    ];
    for (name, want) in sets {
        c.draw_buffer(name).unwrap();
        let n = c.draw_targets().unwrap().split;
        let got: Vec<_> = (0..n).map(|k| c.fb_targets_split(0, None, 0, k).unwrap().colors[0].unwrap().view).collect();
        assert_eq!(got, want, "{name:#x}");
    }
    // glDrawBuffers: separate buffers in separate slots.
    c.draw_buffers(&[GL_FRONT_LEFT, GL_BACK_RIGHT]).unwrap();
    let t = c.draw_targets().unwrap();
    assert_eq!((t.colors[0].unwrap().view, t.colors[1].unwrap().view, t.split), (views[1], views[2], 1));
    // Read buffers (table 17.5).
    for (name, want) in [(GL_FRONT_RIGHT, views[3]), (GL_BACK_RIGHT, views[2]), (GL_RIGHT, views[3]), (GL_LEFT, views[1]), (GL_BACK, views[0])] {
        c.read_buffer(name).unwrap();
        assert_eq!(c.read_color_image(0, false).unwrap().view, want, "{name:#x}");
    }
    assert_eq!(param(&mut c, GL_BACK_RIGHT, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) as u32, GL_FRAMEBUFFER_DEFAULT);
}

#[test]
fn clears_run_once_per_buffer_of_a_set() {
    let (mut c, a) = cfg_ctx(|at| at.double_buffered = true);
    let (back, front) = (view_of(&c, Buf::BackLeft), view_of(&c, Buf::FrontLeft));
    c.draw_buffer(GL_FRONT_AND_BACK).unwrap();
    c.clear_color(1.0, 0.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT).unwrap();
    c.flush();
    let p = passes(&a);
    assert_eq!(p.len(), 2);
    assert_eq!((p[0].color[0].unwrap().view, p[1].color[0].unwrap().view), (back, front));
    assert_eq!(p[0].color[0].unwrap().load, LoadOp::Clear([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(p[1].color[0].unwrap().load, LoadOp::Clear([1.0, 0.0, 0.0, 1.0]));
    assert!(p[0].depth_stencil.unwrap().depth.unwrap().0 == LoadOp::Clear(1.0));
    assert!(p[1].depth_stencil.is_none());
}

#[test]
fn multisampled_default_framebuffer_resolves() {
    let (mut c, a) = cfg_ctx(|at| at.samples = 4);
    let tex = a.created_textures();
    let ms: Vec<_> = tex.iter().filter(|(_, d)| d.sample_count == 4).collect();
    // The colour and the depth/stencil texture are multisampled; the colour has a single-sample twin.
    assert_eq!(ms.len(), 2);
    assert_eq!(tex.iter().filter(|(_, d)| d.sample_count == 1 && d.format == TextureFormat::Rgba8Unorm).count(), 1);
    let t = c.draw_targets().unwrap();
    assert_eq!(t.samples, 4);
    let ct = t.colors[0].unwrap();
    let resolve = ct.resolve.expect("a resolve view");
    // Clears resolve at the end of the pass.
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    c.flush();
    let p = passes(&a);
    assert_eq!(p.last().unwrap().color[0].unwrap().resolve_target, Some(resolve));
    // Reads see the resolved image.
    let img = c.read_color_image(0, false).unwrap();
    assert_eq!((img.view, img.samples), (resolve, 1));
    assert_eq!((int(&mut c, GL_SAMPLES), int(&mut c, GL_SAMPLE_BUFFERS)), (4, 1));
    // Counts WebGPU lacks are emulated (see `emulated_default_buffers_hold_one_layer_per_sample`).
    let (mut c, _) = cfg_ctx(|at| at.samples = 8);
    assert_eq!(int(&mut c, GL_SAMPLES), 8);
    let (mut c, _) = cfg_ctx(|_| {});
    assert_eq!((int(&mut c, GL_SAMPLES), int(&mut c, GL_SAMPLE_BUFFERS)), (0, 0));
}

#[test]
fn color_format_queries() {
    let sizes = |c: &mut Context| {
        [GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE, GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE, GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE]
            .map(|p| param(c, GL_BACK, p))
    };
    for (fmt, want, float, srgb, gpu_fmt) in [
        (GL_RGBA8, [8, 8, 8, 8], false, false, TextureFormat::Rgba8Unorm),
        (GL_RGB8, [8, 8, 8, 0], false, false, TextureFormat::Rgba8Unorm),
        (GL_RGB565, [5, 6, 5, 0], false, false, TextureFormat::Rgba8Unorm),
        (GL_RGBA4, [4, 4, 4, 4], false, false, TextureFormat::Rgba8Unorm),
        (GL_RGB5_A1, [5, 5, 5, 1], false, false, TextureFormat::Rgba8Unorm),
        (GL_RGB10_A2, [10, 10, 10, 2], false, false, TextureFormat::Rgb10a2Unorm),
        (GL_RGBA16F, [16, 16, 16, 16], true, false, TextureFormat::Rgba16Float),
        (GL_SRGB8_ALPHA8, [8, 8, 8, 8], false, true, TextureFormat::Rgba8UnormSrgb),
    ] {
        let (mut c, a) = cfg_ctx(|at| at.color_format = fmt);
        assert_eq!(sizes(&mut c), want, "{fmt:#x}");
        let comp = param(&mut c, GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE) as u32;
        assert_eq!(comp, if float { GL_FLOAT } else { GL_UNSIGNED_NORMALIZED }, "{fmt:#x}");
        let enc = param(&mut c, GL_BACK, GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING) as u32;
        assert_eq!(enc, if srgb { GL_SRGB } else { GL_LINEAR }, "{fmt:#x}");
        assert!(a.created_textures().iter().any(|(_, d)| d.format == gpu_fmt), "{fmt:#x}");
        // The bit sizes follow the format (compatibility `GL_RED_BITS` ...).
        let bits = [GL_RED_BITS, GL_GREEN_BITS, GL_BLUE_BITS, GL_ALPHA_BITS].map(|p| c.framebuffer_bits(p));
        assert_eq!(bits.map(|b| b as i32), want, "{fmt:#x}");
        // RGB formats have no alpha: it is never written.
        assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().no_alpha, want[3] == 0, "{fmt:#x}");
    }
    // Writes to sRGB buffers are encoded (the render views are sRGB, as in the TS engine), the 10-bit format reads back packed.
    let (mut c, _) = cfg_ctx(|at| at.color_format = GL_SRGB8_ALPHA8);
    assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().format, TextureFormat::Rgba8UnormSrgb);
    let (c, _) = cfg_ctx(|at| at.color_format = GL_RGB10_A2);
    assert_eq!(c.color_read_format_type(), (GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV));
    let (c, _) = cfg_ctx(|at| at.color_format = GL_RGBA16F);
    assert_eq!(c.color_read_format_type(), (GL_RGBA, GL_FLOAT));
}

#[test]
fn swap_copies_back_to_front_and_keeps_the_back_buffer() {
    let (mut c, a) = cfg_ctx(|at| at.double_buffered = true);
    let (back, front) = (c.framebuffers.default.color_buf().texture, c.framebuffers.default.buf(Buf::FrontLeft).texture);
    c.swap_buffers(false);
    let cmds: Vec<_> = a.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(
        cmds.iter().any(|m| matches!(m, Command::CopyTextureToTexture { src, dst, size } if src.texture == back && dst.texture == front && (size.width, size.height) == (64, 64))),
        "{cmds:?}"
    );
    assert_eq!(c.framebuffers.default.color_buf().texture, back);
    // The preserved back buffer is not cleared.
    assert!(!cmds.iter().any(|m| matches!(m, Command::BeginRenderPass(_))));
}

#[test]
fn swap_exchange_trades_the_buffers() {
    let (mut c, a) = cfg_ctx(|at| at.double_buffered = true);
    let (back, front) = (view_of(&c, Buf::BackLeft), view_of(&c, Buf::FrontLeft));
    c.swap_buffers(true);
    assert_eq!((view_of(&c, Buf::BackLeft), view_of(&c, Buf::FrontLeft)), (front, back));
    assert!(!a.submitted().iter().flat_map(|l| &l.commands).any(|m| matches!(m, Command::CopyTextureToTexture { .. })));
    // The draw buffer GL_BACK now draws to the old front buffer.
    assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().view, front);
}

#[test]
fn swap_without_preserve_clears_the_back_buffers() {
    let (mut c, a) = cfg_ctx(|at| (at.double_buffered, at.preserve_drawing_buffer, at.stereo) = (true, false, true));
    c.swap_buffers(false);
    let p = passes(&a);
    assert_eq!(p.len(), 2);
    assert_eq!(p[0].color[0].unwrap().view, view_of(&c, Buf::BackLeft));
    assert_eq!(p[1].color[0].unwrap().view, view_of(&c, Buf::BackRight));
    assert!(p[0].depth_stencil.is_some() && p[1].depth_stencil.is_none());
}

#[test]
fn multisampled_swap_copies_the_resolve_texture_too() {
    let (mut c, a) = cfg_ctx(|at| (at.double_buffered, at.samples) = (true, 4));
    c.swap_buffers(false);
    let copies = a.submitted().into_iter().flat_map(|l| l.commands).filter(|m| matches!(m, Command::CopyTextureToTexture { .. })).count();
    assert_eq!(copies, 2);
}

#[test]
fn single_buffered_swap_is_only_a_submit() {
    let (mut c, a) = cfg_ctx(|_| {});
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    c.swap_buffers(false);
    assert_eq!(a.submitted().len(), 1);
    assert!(!a.submitted()[0].commands.iter().any(|m| matches!(m, Command::CopyTextureToTexture { .. })));
}

#[test]
fn resize_keeps_the_configuration() {
    let (mut c, a) = cfg_ctx(|at| (at.double_buffered, at.samples, at.color_format) = (true, 4, GL_RGB10_A2));
    c.resize(32, 16);
    c.submit();
    assert_eq!((c.framebuffers.default.width, c.framebuffers.default.height), (32, 16));
    let p = passes(&a);
    assert_eq!(p.len(), 2);
    assert!(p[0].color[0].unwrap().resolve_target.is_some());
    assert_eq!(c.own_surface_config().color_format, GL_RGB10_A2);
}

#[test]
fn surfaces_are_default_framebuffers_shared_by_contexts() {
    let (mut c, a) = cfg_ctx(|_| {});
    let s = c.create_surface(40, 30, Some(SurfaceConfig { double_buffered: true, ..c.own_surface_config() }));
    assert_eq!(s.size(), (40, 30));
    // The creation is submitted: any context may use the surface.
    assert_eq!(passes(&a).len(), 2);
    let own = view_of(&c, Buf::BackLeft);
    c.bind_surface(Some(s.clone()), Some(s.clone()));
    let t = c.draw_targets().unwrap();
    assert_eq!((t.width, t.height), (40, 30));
    assert_ne!(t.colors[0].unwrap().view, own);
    assert_eq!(c.surface_size(None), (40, 30));
    assert_eq!(c.surface_size(Some(&s)), (40, 30));
    // The surface's configuration governs the queries.
    assert!(c.surface_config().double_buffered && !c.own_surface_config().double_buffered);
    c.draw_buffer(GL_FRONT).unwrap();
    assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().view, s.lock().buf(Buf::FrontLeft).view);
    assert_eq!(c.read_color_image(0, false).unwrap().width, 40);
    // A second context sees the same buffers.
    let mut d = Context::new(a.clone(), &ContextAttribs::default(), None);
    d.bind_surface(Some(s.clone()), None);
    c.draw_buffer(GL_BACK).unwrap();
    assert_eq!(d.draw_targets().unwrap().colors[0].unwrap().texture, c.draw_targets().unwrap().colors[0].unwrap().texture);
    // Binding nothing returns to the context's own buffers.
    c.bind_surface(None, None);
    assert_eq!(c.draw_targets().unwrap().colors[0].unwrap().view, own);
}

#[test]
fn a_destroyed_surface_lives_until_unbound() {
    let (mut c, a) = cfg_ctx(|_| {});
    let s = c.create_surface(8, 8, None);
    c.bind_surface(Some(s.clone()), Some(s.clone()));
    drop(s);
    let textures = |a: &NullAdapter| a.released().iter().filter(|r| matches!(r, gpu::Resource::Texture(_))).count();
    let before = textures(&a);
    assert_eq!(c.draw_targets().unwrap().width, 8);
    c.bind_surface(None, None);
    // Dropped with the last binding: its textures (color, depth/stencil) are released.
    assert_eq!(textures(&a), before + 2);
}

#[test]
fn resizing_a_surface_clears_it() {
    let (mut c, a) = cfg_ctx(|_| {});
    let s = c.create_surface(8, 8, None);
    let before = s.lock().color_buf().texture;
    a.clear_submitted();
    s.resize(16, 4);
    assert_eq!(s.size(), (16, 4));
    assert_ne!(s.lock().color_buf().texture, before);
    assert_eq!(passes(&a).len(), 1);
}

#[test]
fn init_viewport_sets_viewport_and_scissor() {
    let (mut c, _) = cfg_ctx(|_| {});
    c.viewport(1.0, 2.0, 3.0, 4.0).unwrap();
    c.scissor(1, 2, 3, 4).unwrap();
    c.init_viewport(100, 50);
    assert_eq!(c.state.viewport, [0.0, 0.0, 100.0, 50.0]);
    assert_eq!(c.state.scissor, [0, 0, 100, 50]);
}

#[test]
fn surface_pixels_are_bgra_rows() {
    let (mut c, a) = cfg_ctx(|at| at.double_buffered = true);
    let px = c.read_surface_pixels(None, true).unwrap();
    assert_eq!((px.width, px.height, px.data.len()), (64, 64, 64 * 64 * 4));
    // (The NullAdapter's readbacks are zeros: the pass flips and converts to bgra8unorm on the GPU.)
    let cmds: Vec<_> = a.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(cmds.iter().any(|m| matches!(m, Command::BeginRenderPass(p) if p.color.len() == 1)));
    assert!(a.created_textures().iter().any(|(_, d)| d.format == TextureFormat::Bgra8Unorm));
    let s = c.create_surface(5, 3, None);
    let px = c.read_surface_pixels(Some(&s), false).unwrap();
    assert_eq!((px.width, px.height, px.data.len()), (5, 3, 60));
}

#[test]
fn write_surface_pixels_uploads_flipped_rgba() {
    let (mut c, a) = cfg_ctx(|at| (at.samples, at.alpha) = (4, false));
    let s = c.create_surface(2, 2, None);
    a.clear_submitted();
    // Two rows of two pixels, top to bottom: (b, g, r, a).
    let data = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    c.write_surface_pixels(Some(&s), false, 2, 2, &data).unwrap();
    c.submit();
    let cmds: Vec<_> = a.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(cmds.iter().any(|m| matches!(m, Command::CopyBufferToTexture { .. })));
    // The multisampled surface is written through its resolve texture and into every sample (two blit passes).
    assert_eq!(cmds.iter().filter(|m| matches!(m, Command::BeginRenderPass(_))).count(), 2);
    assert_eq!(c.write_surface_pixels(Some(&s), false, 2, 2, &data[..4]).unwrap_err().code, GL_INVALID_VALUE);
}

/// Reads and copies of the depth / stencil of a multisampled default framebuffer (the TS engine loads sample 0
/// through the blit shader: WebGPU cannot copy a multisampled texture; there is no INVALID_OPERATION as for
/// multisampled framebuffer objects).
#[test]
fn multisampled_default_depth_and_stencil_are_read_through_the_shader() {
    let (mut c, a) = cfg_ctx(|at| at.samples = 4);
    let ms_depth = c.framebuffers.default.depth_stencil.unwrap().0;
    let direct_copies = |a: &NullAdapter| {
        a.submitted().into_iter().flat_map(|l| l.commands).filter(|m| matches!(m, Command::CopyTextureToBuffer { src, .. } if src.texture == ms_depth)).count()
    };
    c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
    for (format, ty, size) in [(GL_DEPTH_COMPONENT, GL_FLOAT, 4 * 64 * 64), (GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, 64 * 64), (GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, 4 * 64 * 64)] {
        a.clear_submitted();
        let mut out = vec![0u8; size];
        c.read_pixels(0, 0, 64, 64, format, ty, PixelDst::Client(&mut out)).unwrap();
        assert_eq!(direct_copies(&a), 0, "format {format:#x} copied the multisampled texture");
        assert!(passes(&a).iter().any(|p| p.color.len() == 1), "format {format:#x} was not staged through a pass");
    }
    // glCopyTexImage2D of the depth.
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    a.clear_submitted();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 0, 0, 8, 8, 0).unwrap();
    c.submit();
    let cmds: Vec<_> = a.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(!cmds.iter().any(|m| matches!(m, Command::CopyTextureToTexture { src, .. } if src.texture == ms_depth)));
    assert!(cmds.iter().any(|m| matches!(m, Command::BeginRenderPass(_))));
}

#[test]
fn sample_counts_are_reported_as_configured() {
    for n in [2, 4, 8, 16, 32] {
        let (mut c, _) = cfg_ctx(|at| at.samples = n);
        assert_eq!((int(&mut c, GL_SAMPLES), int(&mut c, GL_SAMPLE_BUFFERS)), (i64::from(n), 1), "{n} samples");
    }
    // A count between two supported ones rounds up, as the renderbuffers do.
    let (mut c, _) = cfg_ctx(|at| at.samples = 3);
    assert_eq!(int(&mut c, GL_SAMPLES), 4);
}

#[test]
fn emulated_default_buffers_hold_one_layer_per_sample() {
    let (mut c, a) = cfg_ctx(|at| (at.samples, at.depth) = (8, true));
    let tex = a.created_textures();
    // Colour and depth/stencil are single-sample arrays of 8 layers; the resolve image is a single-sample 2D texture.
    let arrays: Vec<_> = tex.iter().filter(|(_, d)| d.size.depth_or_array_layers == 8).collect();
    assert_eq!(arrays.len(), 2, "{tex:?}");
    assert!(tex.iter().all(|(_, d)| d.sample_count == 1), "{tex:?}");
    let t = c.draw_targets().unwrap();
    assert_eq!((t.samples, t.ms_emu), (1, 8));
    assert!(t.colors[0].unwrap().resolve.is_none());
    // Each sample's pass renders to its own layer of the colour and of the depth buffer.
    let mut views = Vec::new();
    for s in 0..8 {
        let ts = c.fb_targets_sample(0, None, s).unwrap();
        views.push((ts.colors[0].unwrap().view, ts.depth.unwrap().view));
    }
    let created = a.created_views();
    let layer = |v: gpu::TextureViewId| created.iter().find(|x| x.0 == v).unwrap().2.base_array_layer;
    assert_eq!(views.iter().map(|v| layer(v.0)).collect::<Vec<_>>(), (0..8).collect::<Vec<u32>>());
    assert_eq!(views.iter().map(|v| layer(v.1)).collect::<Vec<_>>(), (0..8).collect::<Vec<u32>>());
}

#[test]
fn emulated_clears_run_per_sample_and_reads_resolve() {
    let (mut c, a) = cfg_ctx(|at| at.samples = 16);
    c.clear_color(0.5, 0.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let clears: Vec<_> = cmds
        .iter()
        .filter_map(|m| match m {
            Command::BeginRenderPass(p) => p.color[0],
            _ => None,
        })
        .collect();
    assert_eq!(clears.len(), 16, "{cmds:?}");
    assert!(clears.iter().all(|c| c.resolve_target.is_none() && matches!(c.load, LoadOp::Clear(_))));
    let mut views: Vec<_> = clears.iter().map(|c| c.view).collect();
    views.dedup();
    assert_eq!(views.len(), 16);
    // A read takes the resolved single-sample image, which a pass of its own refreshes from the 16 layers.
    let resolved = c.framebuffers.default.buf(Buf::BackLeft).resolve.unwrap().1;
    let img = c.read_color_image(0, false).unwrap();
    assert_eq!((img.view, img.samples, img.gl_samples), (resolved, 1, 0));
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|m| matches!(m, Command::Draw { .. })).count(), 1, "{cmds:?}");
    assert!(a.shaders().iter().any(|s| s.contains("texture_2d_array<f32>")));
}

#[test]
fn emulated_swaps_copy_every_sample_layer() {
    let (mut c, a) = cfg_ctx(|at| (at.double_buffered, at.samples) = (true, 8));
    c.swap_buffers(false);
    let cmds = submitted(&mut c, &a);
    let layers: Vec<u32> = cmds
        .iter()
        .filter_map(|m| match m {
            Command::CopyTextureToTexture { size, .. } => Some(size.depth_or_array_layers),
            _ => None,
        })
        .collect();
    assert_eq!(layers, vec![8], "{cmds:?}");
}
