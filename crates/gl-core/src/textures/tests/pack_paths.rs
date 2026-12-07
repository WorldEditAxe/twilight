//! Tests: pixel pack buffer copies on the GPU (unaligned rows, skips, 1D arrays), `GL_PACK_INVERT_MESA`.

use super::*;

/// A pack buffer of `size` bytes bound to `GL_PIXEL_PACK_BUFFER`.
fn pack_buffer(c: &mut Context, size: i64) {
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), size, None, GL_STREAM_READ).unwrap();
}

/// `(dst_offset, src_offset, size)` of every buffer-to-buffer copy in `cmds`.
fn buffer_copies(cmds: &[Command]) -> Vec<(u64, u64, u64)> {
    cmds.iter()
        .filter_map(|c| match c {
            Command::CopyBufferToBuffer { src_offset, dst_offset, size, .. } => Some((*dst_offset, *src_offset, *size)),
            _ => None,
        })
        .collect()
}

fn texture_copies(cmds: &[Command]) -> Vec<&Command> {
    cmds.iter().filter(|c| matches!(c, Command::CopyTextureToBuffer { .. })).collect()
}

#[test]
fn unaligned_rows_go_through_a_scratch_buffer_without_a_readback() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 3, 0, 0).unwrap();
    pack_buffer(&mut c, 256);
    c.submit();
    spy.inner.submitted();
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(4)).unwrap();
    c.submit();
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "no readback");
    let tc = texture_copies(&cmds);
    assert_eq!(tc.len(), 1);
    let Command::CopyTextureToBuffer { dst, size, .. } = tc[0] else { unreachable!() };
    assert_eq!((dst.bytes_per_row, dst.rows_per_image, size.height), (256, 3, 3));
    assert_eq!(buffer_copies(&cmds), vec![(4, 0, 8), (12, 256, 8), (20, 512, 8)]);
}

#[test]
fn skipped_pixels_and_rows_are_copied_on_the_gpu() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 3, 0, 0).unwrap();
    pack_buffer(&mut c, 256);
    c.state.pack.row_length = 4;
    c.state.pack.skip_pixels = 1;
    c.state.pack.skip_rows = 1;
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    c.submit();
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(spy.readbacks.lock().unwrap().is_empty());
    // start = 1 pixel + 1 row of 16 bytes = 20
    assert_eq!(buffer_copies(&cmds), vec![(20, 0, 8), (36, 256, 8), (52, 512, 8)]);
}

#[test]
fn one_d_array_layers_are_copied_as_rows() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_1D_ARRAY);
    c.tex_image(2, GL_TEXTURE_1D_ARRAY, 0, GL_RGBA8, 4, 3, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    pack_buffer(&mut c, 256);
    c.submit();
    spy.inner.submitted();
    c.get_tex_image(GL_TEXTURE_1D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    c.submit();
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(spy.readbacks.lock().unwrap().is_empty());
    let tc = texture_copies(&cmds);
    assert_eq!(tc.len(), 3, "one copy per layer");
    for (l, cmd) in tc.iter().enumerate() {
        let Command::CopyTextureToBuffer { src, dst, .. } = cmd else { unreachable!() };
        assert_eq!((src.origin.z, dst.offset), (l as u32, 16 * l as u64));
    }
}

#[test]
fn pack_invert_reverses_the_rows_of_gpu_copies() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 3, 0, 0).unwrap();
    pack_buffer(&mut c, 256);
    c.state.pack.invert = true;
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    c.submit();
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(spy.readbacks.lock().unwrap().is_empty());
    assert_eq!(buffer_copies(&cmds), vec![(16, 0, 8), (8, 256, 8), (0, 512, 8)]);
}

#[test]
fn pack_invert_reverses_rows_converted_on_the_cpu() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 3, 0, 0).unwrap();
    let rows: Vec<u8> = (0..3u8).flat_map(|r| (0..256).map(move |i| if i < 8 { r * 10 + i as u8 } else { 0 })).collect();
    *spy.readback_bytes.lock().unwrap() = Some(rows);
    c.state.pack.invert = true;
    let mut out = vec![0u8; 24];
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    let want: Vec<u8> = [20u8, 10, 0].iter().flat_map(|r| (0..8).map(move |i| r + i)).collect();
    assert_eq!(out, want);
}

#[test]
fn read_pixels_honours_pack_invert() {
    let (mut c, spy) = spy_context();
    let rows: Vec<u8> = (0..2u8).flat_map(|r| (0..256).map(move |i| if i < 8 { r * 10 + i as u8 } else { 0 })).collect();
    *spy.readback_bytes.lock().unwrap() = Some(rows);
    let mut out = vec![0u8; 16];
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(&out[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
    c.state.pack.invert = true;
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(&out[..8], &[10, 11, 12, 13, 14, 15, 16, 17]);
}

#[test]
fn read_pixels_into_a_pack_buffer_with_invert_converts_on_the_cpu() {
    let (mut c, spy) = spy_context();
    pack_buffer(&mut c, 64);
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "plain reads copy on the GPU");
    c.state.pack.invert = true;
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Offset(0)).unwrap();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1, "inverted rows need the conversion");
}
