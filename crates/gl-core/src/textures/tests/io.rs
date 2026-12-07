//! Tests: io.

use super::*;

// -- downloads

fn set_readback(spy: &Spy, bytes: Vec<u8>) {
    *spy.readback_bytes.lock().unwrap() = Some(bytes);
}

#[test]
fn get_tex_image_converts_readback_rows() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 2, 0, 0).unwrap();
    // The readback is two rows of 256 bytes.
    let mut gpu = vec![0u8; 512];
    gpu[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    gpu[256..264].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
    set_readback(&spy, gpu);
    let size = c.get_tex_image_size(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE).unwrap();
    assert_eq!(size, 16);
    let mut out = vec![0u8; size];
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(out, (1..=16).collect::<Vec<u8>>());
    let rbs = spy.readbacks.lock().unwrap().clone();
    assert_eq!(rbs.len(), 1);
    let gpu::ReadSource::Texture { mip_level, size, bytes_per_texel, .. } = rbs[0] else { panic!("not a texture readback") };
    assert_eq!((mip_level, size.width, size.height, bytes_per_texel), (0, 2, 2, 4));
    // Pack alignment pads rows: GL_RED / UNSIGNED_BYTE of 2x2 with alignment 4 is 2 rows of 4 bytes.
    c.state.pack.alignment = 4;
    let mut out = vec![0xEEu8; 8];
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(out[..2], [1, 5]);
    assert_eq!(out[4..6], [9, 13]);
    assert_eq!(out[6..], [0xEE, 0xEE]);
}

#[test]
fn get_tex_image_errors() {
    let (mut c, _) = test_context();
    let mut out = vec![0u8; 64];
    let get = |c: &mut Context, target, level, fmt, ty, o: &mut Vec<u8>| c.get_tex_image(target, level, fmt, ty, PixelDst::Client(o));
    // Invalid targets and levels.
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_CUBE_MAP, 0, GL_RGBA, GL_UNSIGNED_BYTE, &mut out)), GL_INVALID_ENUM);
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_2D_MULTISAMPLE, 0, GL_RGBA, GL_UNSIGNED_BYTE, &mut out)), GL_INVALID_ENUM);
    bound(&mut c, GL_TEXTURE_2D);
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, &mut out)), GL_INVALID_VALUE);
    rgba_image(&mut c, 2, 2, 0, 0).unwrap();
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_2D, 0, 0x1234, GL_UNSIGNED_BYTE, &mut out)), GL_INVALID_ENUM);
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, &mut out)), GL_INVALID_OPERATION);
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, &mut out)), GL_INVALID_OPERATION);
    // Destination too small (what glGetnTexImage reports with bufSize).
    let mut small = vec![0u8; 8];
    assert_eq!(err_code(get(&mut c, GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, &mut small)), GL_INVALID_OPERATION);
    // DSA.
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    assert_eq!(err_code(c.get_texture_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.get_texture_image(99, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::None)), GL_INVALID_OPERATION);
    let ms = c.create_textures(GL_TEXTURE_2D_MULTISAMPLE, 1).unwrap()[0];
    assert_eq!(err_code(c.get_texture_image(ms, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::None)), GL_INVALID_OPERATION);
}

#[test]
fn get_texture_sub_image_regions() {
    let (mut c, spy) = spy_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_R8, 4, 4, 1).unwrap();
    let mut gpu = vec![0u8; 256 * 2];
    gpu[0] = 42;
    gpu[256] = 43;
    set_readback(&spy, gpu);
    // Alignment 4: a 1x2 image takes two rows of 4 bytes (the last of them partially).
    let mut out = vec![0u8; 8];
    c.get_texture_sub_image(t, 0, (1, 2, 0), (1, 2, 1), GL_RED, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(out[0], 42);
    assert_eq!(out[4], 43);
    let rb = spy.readbacks.lock().unwrap().last().copied().unwrap();
    let gpu::ReadSource::Texture { origin, size, .. } = rb else { panic!("not a texture readback") };
    assert_eq!((origin.x, origin.y, size.width, size.height), (1, 2, 1, 2));
    let sub = |c: &mut Context, o: (i32, i32, i32), s: (i32, i32, i32)| c.get_texture_sub_image_size(t, 0, o, s, GL_RED, GL_UNSIGNED_BYTE);
    assert_eq!(err_code(sub(&mut c, (3, 0, 0), (2, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(sub(&mut c, (-1, 0, 0), (1, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(sub(&mut c, (0, 0, 1), (1, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(sub(&mut c, (0, 0, 0), (4, 4, 1)).unwrap(), 4 * 4);
    let (mut c2, _) = test_context();
    let t = c2.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    assert_eq!(err_code(c2.get_texture_sub_image_size(t, 0, (0, 0, 0), (1, 1, 1), GL_RED, GL_UNSIGNED_BYTE)), GL_INVALID_VALUE);
}

#[test]
fn pack_buffer_reads_copy_on_the_gpu_when_layouts_match() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    // 64x2 RGBA8: 256-byte rows, identical layout: a direct texture-to-buffer copy, no wait.
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 64, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 1024, None, GL_STREAM_READ).unwrap();
    let before = commands(&mut c, &a).len();
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(cmds.len(), before + 1);
    let Some(Command::CopyTextureToBuffer { dst, size, .. }) = cmds.last() else { panic!("{:?}", cmds.last()) };
    assert_eq!((dst.bytes_per_row, dst.offset, size.width, size.height), (256, 0, 64, 2));
    // Too small a buffer is an error before anything is recorded.
    assert_eq!(err_code(c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(900))), GL_INVALID_OPERATION);
    // An offset that is not a multiple of the type size.
    assert_eq!(err_code(c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_SHORT, PixelDst::Offset(1))), GL_INVALID_OPERATION);
}

#[test]
fn pack_buffer_reads_with_conversion_go_through_the_cpu() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 1, 0, 0).unwrap();
    let mut row = vec![0u8; 256];
    row[..8].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
    set_readback(&spy, row);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 64, None, GL_STREAM_READ).unwrap();
    // GL_RED reads convert: the readback goes through the CPU and into the buffer.
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, PixelDst::Offset(4)).unwrap();
    c.submit();
    let found = spy.inner.submitted().iter().flat_map(|l| l.writes.clone()).any(|w| w.data.windows(2).any(|p| p == [10, 50]));
    assert!(found);
}

// -- unpack buffers

#[test]
fn unpack_buffer_uploads_read_the_buffer() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, b).unwrap();
    let data: Vec<u8> = (0..64).collect();
    c.buffer_data(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), 64, Some(&data), GL_STATIC_DRAW).unwrap();
    assert!(c.has_unpack_buffer());
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(16)).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(upload_copies(&cmds).len(), 1);
    let found = a.submitted().iter().flat_map(|l| l.writes.clone()).any(|w| w.data.windows(8).any(|x| x == [16, 17, 18, 19, 20, 21, 22, 23]));
    assert!(found);
    // Range and alignment errors.
    assert_eq!(err_code(c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(60))), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, PixelSrc::Offset(1))), GL_INVALID_OPERATION);
}

// -- clears, invalidation

#[test]
fn clear_tex_image_uploads_a_replicated_texel() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 2, 2, 1).unwrap();
    c.clear_tex_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, Some(&[1, 2, 3, 4])).unwrap();
    c.submit();
    let l = &a.submitted()[0];
    let Some(Command::CopyBufferToTexture { src, size, .. }) = l.commands.iter().find(|c| matches!(c, Command::CopyBufferToTexture { .. })) else {
        panic!("no upload")
    };
    assert_eq!((size.width, size.height), (2, 2));
    let o = src.offset as usize;
    assert_eq!(&l.writes[0].data[o..o + 8], &[1, 2, 3, 4, 1, 2, 3, 4]);
    // Sub region, NULL data clears to zero.
    c.clear_tex_sub_image(t, 0, (1, 1, 0), (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, None).unwrap();
    // Errors.
    assert_eq!(err_code(c.clear_tex_image(t, 1, GL_RGBA, GL_UNSIGNED_BYTE, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.clear_tex_image(t, -1, GL_RGBA, GL_UNSIGNED_BYTE, None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.clear_tex_image(t, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.clear_tex_image(t, 0, GL_DEPTH_COMPONENT, GL_FLOAT, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.clear_tex_image(t, 0, 0x1234, GL_UNSIGNED_BYTE, None)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.clear_tex_sub_image(t, 0, (1, 1, 0), (2, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.clear_tex_sub_image(t, 0, (0, 0, 0), (-1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.clear_tex_image(99, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)), GL_INVALID_OPERATION);
}

#[test]
fn clear_tex_depth_uses_the_depth_path() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_DEPTH_COMPONENT16, 2, 2, 1).unwrap();
    c.clear_tex_image(t, 0, GL_DEPTH_COMPONENT, GL_FLOAT, Some(&1.0f32.to_le_bytes())).unwrap();
    c.submit();
    let l = &a.submitted()[0];
    let Some(Command::CopyBufferToTexture { src, dst, .. }) = l.commands.iter().find(|c| matches!(c, Command::CopyBufferToTexture { .. })) else {
        panic!("no upload")
    };
    assert_eq!(dst.aspect, gpu::TextureAspect::All);
    let o = src.offset as usize;
    assert_eq!(&l.writes[0].data[o..o + 4], &[0xFF; 4]);
    // A partial region is staged in an r32float texture and blitted with depth writes.
    c.clear_tex_sub_image(t, 0, (1, 0, 0), (1, 1, 1), GL_DEPTH_COMPONENT, GL_FLOAT, Some(&0.0f32.to_le_bytes())).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(cmds.iter().any(|c| matches!(c, Command::BeginRenderPass(_))));
    // Depth24 formats work through the passes too.
    let t2 = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t2), 1, GL_DEPTH_COMPONENT24, 2, 2, 1).unwrap();
    c.clear_tex_image(t2, 0, GL_DEPTH_COMPONENT, GL_FLOAT, None).unwrap();
}

#[test]
fn invalidate_commands_only_validate() {
    let (mut c, _) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 2, GL_RGBA8, 4, 4, 1).unwrap();
    c.invalidate_tex_image(t, 0).unwrap();
    c.invalidate_tex_sub_image(t, 1, (0, 0, 0), (2, 2, 1)).unwrap();
    // (Texture zero and a region outside the image are INVALID_OPERATION: GL 4.6 section 8.20.)
    assert_eq!(err_code(c.invalidate_tex_image(0, 0)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.invalidate_tex_image(t, -1)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.invalidate_tex_image(t, 40)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.invalidate_tex_sub_image(t, 0, (0, 0, 0), (5, 1, 1))), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.invalidate_tex_sub_image(t, 0, (0, 0, 0), (1, 1, -1))), GL_INVALID_VALUE);
}

