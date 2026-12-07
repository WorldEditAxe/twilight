//! Regression for interleaved image uploads followed by an image-buffer copy.

use gpu::*;
use gpu_dawn::{DawnAdapter, DawnOptions};

#[test]
fn interleaved_uploads_preserve_both_images() {
    let a = DawnAdapter::new(&DawnOptions::default()).expect("Dawn adapter required for GPU regression");
    let n = 1536u32;
    let bytes = u64::from(n) * 4;
    let texture = |label| a.create_texture(&TextureDesc {
        label,
        size: Extent3d::d2(n, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::R32Uint,
        usage: texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::STORAGE_BINDING,
        view_formats: vec![],
    });
    let images = [texture("first"), texture("second")];
    let arena = a.create_buffer(&BufferDesc {
        label: "upload arena",
        size: 36992,
        usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::UNIFORM | buffer_usage::STORAGE,
    });
    let buffers = [0, 1].map(|_| a.create_buffer(&BufferDesc {
        label: "image mirror",
        size: bytes,
        usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE,
    }));
    let offsets = [24576usize, 30720];
    let mut data = vec![0u8; 36992];
    for i in 0..n as usize {
        for (k, value) in [i as u32 * 1398101, 2147483648 - i as u32 * 1398101].into_iter().enumerate() {
            let offset = offsets[k] + i * 4;
            data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let tc = |texture| TextureCopy { texture, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
    let bc = |buffer, offset| BufferCopy { buffer, offset, bytes_per_row: n * 4, rows_per_image: 1 };
    let size = Extent3d::d2(n, 1);
    a.submit(CommandList {
        writes: vec![BufferWrite { buffer: arena, offset: 0, data }],
        commands: vec![
            Command::CopyBufferToTexture { src: bc(arena, offsets[0] as u64), dst: tc(images[0]), size },
            Command::CopyBufferToTexture { src: bc(arena, offsets[1] as u64), dst: tc(images[1]), size },
            Command::CopyTextureToBuffer { src: tc(images[0]), dst: bc(buffers[0], 0), size },
            Command::CopyTextureToBuffer { src: tc(images[1]), dst: bc(buffers[1], 0), size },
        ],
    });
    for (k, buffer) in buffers.into_iter().enumerate() {
        let r = a.readback(&ReadSource::Buffer { buffer, offset: 0, size: bytes });
        assert_eq!(a.wait(r.future, u64::MAX), WaitResult::Completed);
        let data = a.take_readback(r.id).expect("readback data");
        for (i, word) in data.chunks_exact(4).enumerate() {
            let initial = i as u32 * 1398101;
            let expected = if k == 0 { initial } else { 2147483648 - initial };
            assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), expected, "image {k}, pixel {i}");
        }
    }
    assert!(a.take_errors().is_empty());
}

/// What a texture-to-buffer copy wrote reaches the texture a later buffer-to-texture copy fills, although other images are
/// uploaded in between (the copy of one row of a linear image through an intermediate buffer).
#[test]
fn buffer_written_by_a_texture_copy_survives_later_uploads() {
    let a = DawnAdapter::new(&DawnOptions::default()).expect("Dawn adapter required for GPU regression");
    let (w, h) = (24u32, 16u32);
    let texture = |label| a.create_texture(&TextureDesc {
        label,
        size: Extent3d::d2(w, h),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::R8Unorm,
        usage: texture_usage::COPY_SRC | texture_usage::COPY_DST,
        view_formats: vec![],
    });
    let buffer = |label, size| a.create_buffer(&BufferDesc { label, size, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
    let [src, other_src, dst, other_dst] = [texture("src"), texture("other src"), texture("dst"), texture("other dst")];
    let arena = buffer("upload arena", 16384);
    let row = buffer("one row", 384);
    let out = buffer("result", 4096);
    // Four images of 256-byte rows, each filled with its own non-zero pattern.
    let image = |k: u32| (0..256 * h).map(|i| ((i * 7 + k * 61) % 251 + 1) as u8).collect::<Vec<u8>>();
    let data: Vec<u8> = (0..4).flat_map(image).collect();
    let tc = |texture, x, y| TextureCopy { texture, mip_level: 0, origin: Origin3d { x, y, z: 0 }, aspect: TextureAspect::All };
    let bc = |buffer, offset, rows| BufferCopy { buffer, offset, bytes_per_row: 256, rows_per_image: rows };
    let whole = Extent3d::d2(w, h);
    let line = Extent3d::d2(16, 1);
    a.submit(CommandList {
        writes: vec![BufferWrite { buffer: arena, offset: 0, data: data.clone() }],
        commands: vec![
            Command::CopyBufferToTexture { src: bc(arena, 0, h), dst: tc(src, 0, 0), size: whole },
            Command::CopyBufferToTexture { src: bc(arena, 4096, h), dst: tc(other_src, 0, 0), size: whole },
            Command::CopyTextureToBuffer { src: tc(src, 1, 11), dst: bc(row, 0, 1), size: line },
            Command::CopyBufferToTexture { src: bc(arena, 8192, h), dst: tc(dst, 0, 0), size: whole },
            Command::CopyBufferToTexture { src: bc(arena, 12288, h), dst: tc(other_dst, 0, 0), size: whole },
            Command::CopyBufferToTexture { src: bc(row, 0, 1), dst: tc(dst, 2, 14), size: line },
            Command::CopyTextureToBuffer { src: tc(dst, 0, 0), dst: bc(out, 0, h), size: whole },
        ],
    });
    let r = a.readback(&ReadSource::Buffer { buffer: out, offset: 0, size: 4096 });
    assert_eq!(a.wait(r.future, u64::MAX), WaitResult::Completed);
    let result = a.take_readback(r.id).expect("readback data");
    for y in 0..h as usize {
        for x in 0..w as usize {
            let copied = y == 14 && (2..18).contains(&x);
            let expected = if copied { data[11 * 256 + x - 1] } else { data[8192 + y * 256 + x] };
            assert_eq!(result[y * 256 + x], expected, "texel ({x}, {y})");
        }
    }
    assert!(a.take_errors().is_empty());
}
