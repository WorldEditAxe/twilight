//! The phase-1 tests (default framebuffer clears and reads), adapted to the framebuffer module.

use gpu::LoadOp;

use super::*;
use crate::textures::PixelDst;

#[test]
fn full_clear_is_a_load_op() {
    let (mut c, a) = ctx();
    c.clear_color(0.25, 0.5, 0.75, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.len(), 2);
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!("{cmds:?}") };
    let att = p.color[0].unwrap();
    assert_eq!(att.view, c.framebuffers.default.color_view());
    assert_eq!(att.load, LoadOp::Clear([0.25, 0.5, 0.75, 1.0]));
    // The pass lists the depth / stencil buffer too (loaded), so that draws continue it.
    let ds = p.depth_stencil.unwrap();
    assert_eq!((ds.depth.unwrap().0, ds.stencil.unwrap().0), (LoadOp::Load, LoadOp::Load));
    assert_eq!(cmds[1], Command::EndRenderPass);
}

#[test]
fn all_buffers_in_one_pass() {
    let (mut c, a) = ctx();
    c.clear_depth(0.5);
    c.clear_stencil(0x1FF);
    c.clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!() };
    let ds = p.depth_stencil.unwrap();
    assert_eq!(ds.depth, Some((LoadOp::Clear(0.5), true)));
    assert_eq!(ds.stencil, Some((LoadOp::Clear(0xFF), true)));
    assert_eq!(cmds.len(), 2);
}

#[test]
fn clears_merge_into_one_pass_and_a_later_clear_replaces_the_values() {
    let (mut c, a) = ctx();
    c.clear_color(1.0, 0.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    c.clear_color(0.0, 1.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.len(), 2, "{cmds:?}");
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!() };
    assert_eq!(p.color[0].unwrap().load, LoadOp::Clear([0.0, 1.0, 0.0, 1.0]));
    assert_eq!(p.depth_stencil.unwrap().depth, Some((LoadOp::Clear(1.0), true)));
}

#[test]
fn scissored_clear_draws_a_quad() {
    let (mut c, a) = ctx();
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(8, 4, 100, 10).unwrap();
    c.clear_color(1.0, 0.0, 0.0, 1.0);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!("{cmds:?}") };
    assert_eq!(p.color[0].unwrap().load, LoadOp::Load);
    assert!(cmds.contains(&Command::SetScissorRect { x: 8, y: 4, width: 56, height: 10 }));
    assert!(cmds.iter().any(|m| matches!(m, Command::SetViewport { width, height, .. } if *width == 64.0 && *height == 64.0)));
    assert!(cmds.iter().any(|m| matches!(m, Command::Draw { vertex_count: 3, .. })));
    assert_eq!(cmds.last(), Some(&Command::EndRenderPass));
    assert_eq!(a.shaders().len(), 1);
}

#[test]
fn color_mask_off_records_nothing_and_partial_mask_draws() {
    let (mut c, a) = ctx();
    c.color_mask(false, false, false, false);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
    c.color_mask(true, false, true, false);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|m| matches!(m, Command::Draw { .. })));
    // Same key: one shader module.
    assert_eq!(a.shaders().len(), 1);
}

#[test]
fn depth_and_stencil_quads() {
    let (mut c, a) = ctx();
    c.depth_mask(false);
    c.stencil_mask(0x0F);
    c.clear_stencil(0xAB);
    c.clear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(cmds.contains(&Command::SetStencilReference(0xAB)));
    let Command::BeginRenderPass(p) = &cmds[0] else { panic!() };
    let ds = p.depth_stencil.unwrap();
    // Depth is write-masked: nothing clears it; the stencil quad loads.
    assert_eq!(ds.depth, Some((LoadOp::Load, true)));
    assert_eq!(ds.stencil, Some((LoadOp::Load, true)));
    assert!(!ds.depth_read_only && !ds.stencil_read_only);
}

#[test]
fn errors_and_discard() {
    let (mut c, a) = ctx();
    assert_eq!(c.clear(0x8000_0000).unwrap_err().code, GL_INVALID_VALUE);
    c.enable(GL_RASTERIZER_DISCARD).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
    c.disable(GL_RASTERIZER_DISCARD).unwrap();
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(100, 100, 5, 5).unwrap();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
}

#[test]
fn missing_buffers_are_skipped() {
    let (mut c, a) = crate::context::test_context_with(|at| {
        at.depth = false;
        at.stencil = false;
    });
    c.clear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
    assert!(c.framebuffers.default.depth_stencil.is_none());
    // A depth-only context does not clear a stencil buffer it does not have.
    let (mut c, a) = crate::context::test_context_with(|at| at.stencil = false);
    c.clear(GL_STENCIL_BUFFER_BIT).unwrap();
    assert!(submitted(&mut c, &a).is_empty());
    c.clear(GL_DEPTH_BUFFER_BIT).unwrap();
    assert!(!submitted(&mut c, &a).is_empty());
}

#[test]
fn read_pixels_sizes_follow_the_pack_state() {
    let (mut c, _) = ctx();
    // Alignment 4: rows of 3 RGB bytes pad to 12 bytes; 3 wide: 9 -> 12.
    assert_eq!(c.read_pixels_size(3, 2, GL_RGB, GL_UNSIGNED_BYTE), Ok(12 + 9));
    assert_eq!(c.read_pixels_size(0, 5, GL_RGB, GL_UNSIGNED_BYTE), Ok(0));
    assert_eq!(c.read_pixels_size(2, 2, GL_RGBA, GL_FLOAT), Ok(32 + 32));
    c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
    assert_eq!(c.read_pixels_size(3, 2, GL_RGB, GL_UNSIGNED_BYTE), Ok(9 + 9));
    c.pixel_store(GL_PACK_ROW_LENGTH, 10).unwrap();
    c.pixel_store(GL_PACK_SKIP_ROWS, 1).unwrap();
    c.pixel_store(GL_PACK_SKIP_PIXELS, 2).unwrap();
    assert_eq!(c.read_pixels_size(3, 2, GL_RGB, GL_UNSIGNED_BYTE), Ok(30 + 6 + 30 + 9));
    assert_eq!(c.read_pixels_size(-1, 2, GL_RGB, GL_UNSIGNED_BYTE).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.read_pixels_size(1, 1, 0, GL_UNSIGNED_BYTE).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.read_pixels_size(1, 1, GL_RGBA, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    // Packed types and the depth formats have sizes too.
    assert_eq!(c.read_pixels_size(2, 1, GL_RGB, GL_UNSIGNED_SHORT_5_6_5), Ok(20 + 4 + 4));
    assert_eq!(c.read_pixels_size(1, 1, GL_DEPTH_COMPONENT, GL_FLOAT).unwrap(), 40 + 8 + 4);
    // A packed type with the wrong format.
    assert_eq!(c.read_pixels_size(1, 1, GL_RGBA, GL_UNSIGNED_SHORT_5_6_5).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.read_pixels_size(1, 1, GL_DEPTH_STENCIL, GL_FLOAT).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn read_pixels_clips_and_leaves_outside_untouched() {
    let (mut c, _) = ctx();
    c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
    // 4x4 region at (-2, 62) of a 64x64 framebuffer: only 2x2 texels are inside.
    let size = c.read_pixels_size(4, 4, GL_RGBA, GL_UNSIGNED_BYTE).unwrap();
    assert_eq!(size, 64);
    let mut out = vec![0xABu8; size];
    c.read_pixels(-2, 62, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    for row in 0..4 {
        for px in 0..4 {
            let inside = row < 2 && px >= 2;
            let expect = if inside { 0x00 } else { 0xAB };
            assert!(out[row * 16 + px * 4..][..4].iter().all(|&b| b == expect), "row {row} px {px}");
        }
    }
    // Entirely outside: nothing written.
    let mut out = vec![0x11u8; 16];
    c.read_pixels(100, 100, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert!(out.iter().all(|&b| b == 0x11));
}

#[test]
fn read_pixels_errors_and_formats() {
    let (mut c, _) = ctx();
    let mut out = [0u8; 4];
    assert_eq!(c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.read_pixels(0, 0, 1, -1, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap_err().code, GL_INVALID_VALUE);
    // BGRA and the other formats now read; integer formats do not read a normalized buffer.
    c.read_pixels(0, 0, 1, 1, GL_BGRA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    c.read_pixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(c.read_pixels(0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap_err().code, GL_INVALID_OPERATION);
    // GL_NONE read buffer.
    c.read_buffer(GL_NONE).unwrap();
    assert_eq!(c.read_pixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn read_pixels_flushes_pending_work() {
    let (mut c, a) = ctx();
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    let mut out = [0u8; 4];
    c.read_pixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(a.submitted().len(), 1);
}

#[test]
fn resize_recreates_the_default_framebuffer() {
    let (mut c, _) = ctx();
    let old = c.default_color_texture();
    c.resize(32, 16);
    assert_ne!(c.default_color_texture(), old);
    assert_eq!((c.framebuffers.default.width, c.framebuffers.default.height), (32, 16));
    let t = c.draw_targets().unwrap();
    assert_eq!((t.width, t.height), (32, 16));
}
