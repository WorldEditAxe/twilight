//! `glReadPixels` from framebuffer objects: sources, errors, pack buffers.

use gpu::{BufferCopy, Origin3d, TextureAspect};

use super::*;
use crate::buffers::BufRef;
use crate::framebuffers::TexAttach;
use crate::textures::PixelDst;

#[allow(clippy::too_many_arguments)]
fn read(c: &mut Context, x: i32, y: i32, w: i32, h: i32, f: GLenum, t: GLenum, out: &mut [u8]) -> crate::GlResult<()> {
    c.read_pixels(x, y, w, h, f, t, PixelDst::Client(out))
}

fn pack_buffer(c: &mut Context, size: i64) -> u32 {
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), size, None, GL_STREAM_READ).unwrap();
    b
}

#[test]
fn reads_come_from_the_read_buffer_attachment() {
    let (mut c, a) = ctx();
    let t0 = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t0);
    let t1 = tex2d(&mut c, GL_RGBA8, 8, 8);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, t1, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    c.read_buffer(GL_COLOR_ATTACHMENT1).unwrap();
    let mut out = [0u8; 16];
    read(&mut c, 2, 3, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, &mut out[..16]).unwrap();
    let _ = submitted(&mut c, &a);
    // No readback command is recorded by the Null adapter; the read waited for the stream (nothing pending).
    c.read_buffer(GL_COLOR_ATTACHMENT2).unwrap();
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
    c.read_buffer(GL_NONE).unwrap();
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn incomplete_and_multisample_read_framebuffers_fail() {
    let (mut c, _) = ctx();
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
    let mut out = [0u8; 4];
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &mut out).unwrap_err().code, GL_INVALID_FRAMEBUFFER_OPERATION);
    let r = rbo(&mut c, GL_RGBA8, 4, 4);
    c.renderbuffer_storage(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4, "t").unwrap();
    c.framebuffer_renderbuffer_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r).unwrap();
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn formats_must_match_the_buffer_kind() {
    let (mut c, _) = ctx();
    let t = tex2d(&mut c, GL_RGBA16I, 4, 4);
    fbo_with(&mut c, t);
    let mut out = [0u8; 64];
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
    read(&mut c, 0, 0, 2, 2, GL_RGBA_INTEGER, GL_INT, &mut out).unwrap();
    // Depth reads need a depth attachment.
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(read(&mut c, 0, 0, 1, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &mut out).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn depth_and_stencil_reads() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t);
    let d = tex2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8);
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, d, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
    let mut out = [0xFFu8; 32];
    // The zeros the Null adapter returns convert to depth 0 and stencil 0.
    read(&mut c, 0, 0, 2, 2, GL_DEPTH_COMPONENT, GL_FLOAT, &mut out).unwrap();
    assert!(out[..16].iter().all(|&b| b == 0));
    assert!(out[16..].iter().all(|&b| b == 0xFF));
    let mut st = [0xFFu8; 4];
    c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
    read(&mut c, 1, 1, 2, 2, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &mut st).unwrap();
    assert_eq!(st, [0; 4]);
    let mut ds = [0xFFu8; 16];
    read(&mut c, 0, 0, 2, 2, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &mut ds).unwrap();
    assert_eq!(ds, [0; 16]);
    // Partial regions of depth-stencil go through the shader staging passes (a render pass is recorded).
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|m| matches!(m, Command::BeginRenderPass(_))));
}

#[test]
fn pack_buffer_reads_copy_on_the_gpu_when_the_layout_is_identical() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 8, 8);
    fbo_with(&mut c, t);
    let buf = pack_buffer(&mut c, 4096);
    c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
    // Rows of 8 RGBA texels: 32 bytes (not a multiple of 256): through a temporary buffer.
    c.read_pixels(0, 0, 8, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(16)).unwrap();
    let cmds = submitted(&mut c, &a);
    let n_tex = cmds.iter().filter(|m| matches!(m, Command::CopyTextureToBuffer { .. })).count();
    let n_buf = cmds.iter().filter(|m| matches!(m, Command::CopyBufferToBuffer { dst_offset, size: 32, .. } if *dst_offset == 16 || *dst_offset == 48)).count();
    assert_eq!((n_tex, n_buf), (1, 2), "{cmds:?}");
    let _ = buf;
    // Rows of 64 texels: 256 bytes: one direct copy into the buffer.
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 64, 4);
    fbo_with(&mut c, t);
    pack_buffer(&mut c, 4096);
    c.read_pixels(0, 0, 64, 4, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    let cmds = submitted(&mut c, &a);
    let copy = cmds.iter().find_map(|m| if let Command::CopyTextureToBuffer { src, dst, size } = m { Some((*src, *dst, *size)) } else { None }).unwrap();
    assert_eq!(copy.0.origin, Origin3d { x: 0, y: 0, z: 0 });
    assert_eq!(copy.0.aspect, TextureAspect::All);
    assert_eq!((copy.1.bytes_per_row, copy.1.rows_per_image, copy.1.offset), (256, 4, 0));
    assert_eq!((copy.2.width, copy.2.height), (64, 4));
    let _: BufferCopy = copy.1;
}

#[test]
fn pack_buffer_reads_with_conversion_write_the_buffer() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    pack_buffer(&mut c, 256);
    // Float output of an 8-bit buffer: converted on the CPU, then written to the buffer in stream order.
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_FLOAT, PixelDst::Offset(0)).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|m| matches!(m, Command::CopyBufferToBuffer { dst_offset: 0, .. })));
    assert!(!cmds.iter().any(|m| matches!(m, Command::CopyTextureToBuffer { .. })));
}

#[test]
fn pack_buffer_validation() {
    let (mut c, _) = ctx();
    let t = tex2d(&mut c, GL_RGBA8, 4, 4);
    fbo_with(&mut c, t);
    pack_buffer(&mut c, 32);
    let e = |r: crate::GlResult<()>| r.unwrap_err().code;
    // Too small for 2x2 RGBA bytes at offset 20.
    assert_eq!(e(c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(20))), GL_INVALID_OPERATION);
    // The offset must be a multiple of the type size.
    assert_eq!(e(c.read_pixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, PixelDst::Offset(2))), GL_INVALID_OPERATION);
    // Even a region outside the framebuffer checks the destination.
    assert_eq!(e(c.read_pixels(100, 100, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(30))), GL_INVALID_OPERATION);
    c.read_pixels(100, 100, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
}

#[test]
fn clamp_read_color_state_reaches_reads() {
    let (mut c, a) = ctx();
    let t = tex2d(&mut c, GL_RGBA32F, 2, 2);
    fbo_with(&mut c, t);
    let mut out = [0u8; 16];
    // FIXED_ONLY (default) leaves floats; TRUE clamps: both are conversions that succeed.
    read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_FLOAT, &mut out).unwrap();
    c.clamp_color(GL_CLAMP_READ_COLOR, GL_TRUE).unwrap();
    read(&mut c, 0, 0, 1, 1, GL_RGBA, GL_FLOAT, &mut out).unwrap();
    // Clamping also forces the CPU path for a pack buffer.
    pack_buffer(&mut c, 64);
    c.read_pixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, PixelDst::Offset(0)).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(!cmds.iter().any(|m| matches!(m, Command::CopyTextureToBuffer { .. })));
}
