//! Tests: compressed texture uploads, readbacks, mipmaps and copies.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize};
use std::sync::Mutex;

use gpu::{Feature, Features, ReadSource};

use super::*;
use crate::buffers::spy::WAIT_COMPLETES;

const BC: Feature = Feature::TextureCompressionBc;
const BC3D: Feature = Feature::TextureCompressionBcSliced3d;

/// A context over a spy adapter reporting `features`.
fn spy_with(features: &[Feature]) -> (Context, Arc<Spy>) {
    let spy = Arc::new(Spy {
        inner: NullAdapter::with_features(features.iter().copied().collect::<Features>()),
        writes: Mutex::default(),
        readbacks: Mutex::default(),
        released_readbacks: AtomicUsize::new(0),
        done: AtomicBool::new(true),
        wait_mode: AtomicU8::new(WAIT_COMPLETES),
        wait_ms: std::sync::atomic::AtomicU64::new(0),
        readback_bytes: Mutex::default(),
        per_future: AtomicBool::new(false),
        waited: Mutex::default(),
    });
    (Context::new(spy.clone(), &ContextAttribs::default(), None), spy)
}

fn commands_of(c: &mut Context, spy: &Spy) -> Vec<Command> {
    c.submit();
    spy.inner.submitted().into_iter().flat_map(|l: CommandList| l.commands).collect()
}

/// `n` blocks of `bytes` bytes, block `i` filled with `i + 1`.
fn blocks(n: usize, bytes: usize) -> Vec<u8> {
    (0..n).flat_map(|i| std::iter::repeat_n((i + 1) as u8, bytes)).collect()
}

fn comp_image(c: &mut Context, target: GLenum, level: i32, fmt: GLenum, w: i32, h: i32, data: &[u8]) -> GlResult<()> {
    c.compressed_tex_image(2, target, level, fmt, (w, h, 1), 0, data.len() as i32, PixelSrc::Client(data))
}

fn the_texture(spy: &Spy) -> (gpu::TextureId, gpu::TextureDesc) {
    spy.inner.created_textures().into_iter().skip(2).last().unwrap()
}

// -- uploads

#[test]
fn native_es_compresses_extension_client_uploads() {
    let adapter = Arc::new(NullAdapter::with_features([BC].into_iter().collect()));
    let mut c = Context::new(adapter.clone(), &ContextAttribs {
        profile: Profile::Es, api_gles: true, ..ContextAttribs::default()
    }, None);
    let t = bound(&mut c, GL_TEXTURE_2D);
    let cases = [
        (GL_COMPRESSED_RED_RGTC1, GL_RED, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_SIGNED_RED_RGTC1, GL_RED, GL_BYTE),
        (GL_COMPRESSED_RG_RGTC2, GL_RG, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_SIGNED_RG_RGTC2, GL_RG, GL_BYTE),
        (GL_COMPRESSED_RGBA_BPTC_UNORM, GL_RGBA, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, GL_RGBA, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT, GL_RGB, GL_FLOAT),
        (GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, GL_RGB, GL_FLOAT),
        (GL_COMPRESSED_RGB_S3TC_DXT1_EXT, GL_RGBA, GL_FLOAT),
        (GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_RGB, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, GL_RGBA, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, GL_RGBA, GL_FLOAT),
    ];
    let pixels = vec![0u8; 4 * 4 * 4 * 4];
    for (internal, format, type_) in cases {
        c.tex_image(2, GL_TEXTURE_2D, 0, internal, 4, 4, 1, 0, format, type_, PixelSrc::Client(&pixels)).unwrap();
        c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (4, 4, 1), format, type_, PixelSrc::Client(&pixels)).unwrap();
        assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED), 1);
    }
    assert_eq!(upload_copies(&commands(&mut c, &adapter)).len(), 2 * cases.len());
    for (internal, format, type_) in [
        (GL_COMPRESSED_RED_RGTC1, GL_RED, GL_FLOAT),
        (GL_COMPRESSED_SIGNED_RG_RGTC2, GL_RG, GL_UNSIGNED_BYTE),
        (GL_COMPRESSED_RGBA_BPTC_UNORM, GL_RGBA, GL_FLOAT),
        (GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, GL_RGBA, GL_FLOAT),
        (GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, GL_RED, GL_UNSIGNED_BYTE),
    ] {
        assert_eq!(err_code(c.tex_image(2, GL_TEXTURE_2D, 0, internal, 4, 4, 1, 0, format, type_, PixelSrc::Client(&pixels))), GL_INVALID_OPERATION);
    }
}

#[test]
fn compressed_image_pads_the_gpu_texture_and_uploads_block_rows() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    // 5x5: 2x2 blocks of 8 bytes.
    let data = blocks(4, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 5, 5, &data).unwrap();
    let (id, desc) = the_texture(&spy);
    assert_eq!(desc.format, TextureFormat::Bc1RgbaUnorm);
    assert_eq!((desc.size.width, desc.size.height), (8, 8), "padded to whole blocks");
    assert_eq!(desc.mip_level_count, 3);
    assert_eq!(desc.usage & texture_usage::RENDER_ATTACHMENT, 0);
    let cmds = commands_of(&mut c, &spy);
    let copies = upload_copies(&cmds);
    assert_eq!(copies.len(), 1);
    let Command::CopyBufferToTexture { src, dst, size } = &copies[0] else { unreachable!() };
    assert_eq!((src.bytes_per_row, src.rows_per_image, dst.texture, dst.mip_level), (256, 2, id, 0));
    assert_eq!((size.width, size.height, size.depth_or_array_layers), (8, 8, 1));
    let arena = &spy.inner.submitted()[0].writes[0];
    let off = src.offset as usize;
    assert_eq!(&arena.data[off..off + 16], &data[..16]);
    assert_eq!(&arena.data[off + 256..off + 272], &data[16..]);
    // level queries report the GL size, the compressed flag and size
    let t = GL_TEXTURE_2D;
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_WIDTH), 5);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_COMPRESSED), 1);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE), 32);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_COMPRESSED_RGBA_S3TC_DXT1_EXT as i64);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_RED_SIZE), 4);
}

#[test]
fn levels_past_the_gl_size_repeat_the_last_blocks() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    // 9x9 base: the GPU texture is 12x12, its level 1 is 6x6 -> 8x8 physical (2x2 blocks) for GL's 4x4 (1 block).
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 9, 9, &blocks(9, 8)).unwrap();
    let one = blocks(1, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 1, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, &one).unwrap();
    let cmds = commands_of(&mut c, &spy);
    let copies = upload_copies(&cmds);
    let Command::CopyBufferToTexture { src, dst, size } = &copies[1] else { unreachable!() };
    assert_eq!(dst.mip_level, 1);
    assert_eq!((size.width, size.height), (8, 8));
    assert_eq!(src.rows_per_image, 2);
    let arena = &spy.inner.submitted()[0].writes[0];
    let off = src.offset as usize;
    for row in 0..2 {
        for col in 0..2 {
            let o = off + row * 256 + col * 8;
            assert_eq!(&arena.data[o..o + 8], &one[..], "block ({col}, {row})");
        }
    }
}

#[test]
fn compressed_image_errors() {
    let (mut c, _) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let data = blocks(4, 8);
    let ci = |c: &mut Context, fmt, border, size: i32, data: &[u8]| {
        c.compressed_tex_image(2, GL_TEXTURE_2D, 0, fmt, (8, 8, 1), border, size, PixelSrc::Client(data))
    };
    // imageSize must match (8x8 DXT1 = 4 blocks of 8 bytes)
    assert_eq!(err_code(ci(&mut c, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 0, 16, &data)), GL_INVALID_VALUE);
    assert_eq!(err_code(ci(&mut c, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 1, 32, &data)), GL_INVALID_VALUE);
    assert_eq!(err_code(ci(&mut c, GL_RGBA8, 0, 32, &data)), GL_INVALID_ENUM);
    assert_eq!(err_code(ci(&mut c, GL_COMPRESSED_RGBA, 0, 32, &data)), GL_INVALID_ENUM);
    assert_eq!(err_code(ci(&mut c, 0x1234, 0, 32, &data)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.compressed_tex_image(2, GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, (8, 8, 1), 0, 32, PixelSrc::None)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.compressed_tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, (-1, 8, 1), 0, 32, PixelSrc::None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.compressed_tex_image(2, GL_TEXTURE_2D, 20, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, (8, 8, 1), 0, 32, PixelSrc::None)), GL_INVALID_VALUE);
    // a zero size image has size 0
    assert_eq!(err_code(c.compressed_tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, (0, 8, 1), 0, 8, PixelSrc::None)), GL_INVALID_VALUE);
    c.compressed_tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, (0, 8, 1), 0, 0, PixelSrc::None).unwrap();
    // no data: storage only
    c.compressed_tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, (8, 8, 1), 0, 32, PixelSrc::None).unwrap();
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE), 32);
    // immutable storage
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 8, 1).unwrap();
    assert_eq!(err_code(ci(&mut c, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 0, 32, &data)), GL_INVALID_OPERATION);
}

#[test]
fn es_sub_image_after_rejected_astc_compressed_image_reports_invalid_value() {
    let (mut c, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    bound(&mut c, GL_TEXTURE_2D);
    // ASTC compressed storage is valid; uncompressed writes to that level are not.
    c.compressed_tex_image(
        2,
        GL_TEXTURE_2D,
        0,
        GL_COMPRESSED_RGBA_ASTC_4x4_KHR,
        (4, 4, 1),
        0,
        16,
        PixelSrc::Client(&[0; 16]),
    )
    .unwrap();
    assert_eq!(
        err_code(c.tex_sub_image(
            2,
            TexRef::Bound(GL_TEXTURE_2D),
            0,
            (0, 0, 0),
            (4, 4, 1),
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            PixelSrc::Client(&[0; 64]),
        )),
        GL_INVALID_VALUE
    );
}

#[test]
fn formats_need_their_webgpu_feature_or_are_decoded() {
    // no features: S3TC, RGTC, ETC2 and ASTC are decoded on the CPU
    let (mut c, _) = spy_with(&[]);
    bound(&mut c, GL_TEXTURE_2D);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, &blocks(1, 8)).unwrap();
    bound(&mut c, GL_TEXTURE_2D);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 4, 4, &blocks(1, 8)).unwrap();
    bound(&mut c, GL_TEXTURE_2D);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_ASTC_4x4_KHR, 4, 4, &blocks(1, 16)).unwrap();
    bound(&mut c, GL_TEXTURE_2D);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_FXT1_3DFX, 8, 4, &blocks(1, 16)).unwrap();
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_COMPRESSED_RG_RGTC2, 4, 4, 1).unwrap();
    // ES: 3D textures take only ASTC
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    bound(&mut es, GL_TEXTURE_3D);
    assert_eq!(
        err_code(es.compressed_tex_image(3, GL_TEXTURE_3D, 0, GL_COMPRESSED_RGB8_ETC2, (4, 4, 4), 0, 32, PixelSrc::None)),
        GL_INVALID_OPERATION
    );
}

#[test]
fn emulated_formats_upload_decoded_texels_and_keep_the_blocks() {
    let (mut c, spy) = spy_with(&[]);
    bound(&mut c, GL_TEXTURE_2D);
    // ETC2 RGB individual mode, flat color: base (15, 0, 7) x 17, modifier +2 of table 0 on index 0.
    let hi: u32 = (15 << 28) | (15 << 24) | (7 << 12) | (7 << 8);
    let mut blk = hi.to_be_bytes().to_vec();
    blk.extend_from_slice(&0u32.to_be_bytes());
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 4, 4, &blk).unwrap();
    let (_, desc) = the_texture(&spy);
    assert_eq!(desc.format, TextureFormat::Rgba8Unorm);
    assert_eq!((desc.size.width, desc.size.height), (4, 4));
    let cmds = commands_of(&mut c, &spy);
    let copies = upload_copies(&cmds);
    let Command::CopyBufferToTexture { src, size, .. } = &copies[0] else { unreachable!() };
    assert_eq!((size.width, size.height, src.bytes_per_row), (4, 4, 256));
    let arena = &spy.inner.submitted()[0].writes[0];
    let off = src.offset as usize;
    assert_eq!(&arena.data[off..off + 4], &[255, 2, 7 * 17 + 2, 255]);
    // glGetCompressedTexImage returns the original blocks
    let mut out = vec![0u8; 8];
    let n = c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Client(&mut out))).unwrap();
    assert_eq!((n, out), (8, blk.clone()));
    // partial updates keep the other blocks
    let mut wide = vec![0u8; 16];
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 8, 4, &wide).unwrap();
    c.compressed_tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (4, 0, 0), (4, 4, 1), GL_COMPRESSED_RGB8_ETC2, 8, PixelSrc::Client(&blk)).unwrap();
    c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Client(&mut wide))).unwrap();
    assert_eq!(&wide[..8], &[0u8; 8]);
    assert_eq!(&wide[8..], &blk[..]);
}

#[test]
fn compressed_sub_image_validation() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let fmt = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
    comp_image(&mut c, GL_TEXTURE_2D, 0, fmt, 10, 6, &blocks(3 * 2, 16)).unwrap();
    let sub = |c: &mut Context, level, (x, y): (i32, i32), (w, h): (i32, i32), f, size: i32| {
        let data = vec![7u8; size.max(0) as usize];
        c.compressed_tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), level, (x, y, 0), (w, h, 1), f, size, PixelSrc::Client(&data))
    };
    sub(&mut c, 0, (4, 4), (4, 2), fmt, 16).unwrap();
    sub(&mut c, 0, (8, 0), (2, 6), fmt, 32).unwrap(); // partial blocks ending at the edge
    assert_eq!(err_code(sub(&mut c, 0, (0, 0), (4, 4), GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, 16)), GL_INVALID_OPERATION, "other format");
    assert_eq!(err_code(sub(&mut c, 0, (2, 0), (4, 4), fmt, 16)), GL_INVALID_OPERATION, "unaligned offset");
    assert_eq!(err_code(sub(&mut c, 0, (0, 0), (2, 4), fmt, 16)), GL_INVALID_OPERATION, "partial block inside the image");
    assert_eq!(err_code(sub(&mut c, 0, (8, 0), (4, 4), fmt, 16)), GL_INVALID_VALUE, "exceeds the image");
    assert_eq!(err_code(sub(&mut c, 0, (-4, 0), (4, 4), fmt, 16)), GL_INVALID_VALUE);
    assert_eq!(err_code(sub(&mut c, 1, (0, 0), (4, 4), fmt, 16)), GL_INVALID_OPERATION, "level not defined");
    assert_eq!(err_code(sub(&mut c, 99, (0, 0), (4, 4), fmt, 16)), GL_INVALID_VALUE);
    // imageSize is checked against the data (GL) and the region (ES)
    assert_eq!(err_code(sub(&mut c, 0, (0, 0), (4, 4), fmt, 8)), GL_INVALID_VALUE);
    // DSA with a texture that is not compressed
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    assert_eq!(
        err_code(c.compressed_tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (4, 4, 1), fmt, 16, PixelSrc::Client(&[0u8; 16]))),
        GL_INVALID_OPERATION
    );
    // the three valid uploads recorded writes at their origins
    let cmds = commands_of(&mut c, &spy);
    let origins: Vec<(u32, u32)> = upload_copies(&cmds)
        .iter()
        .map(|cmd| match cmd {
            Command::CopyBufferToTexture { dst, .. } => (dst.origin.x, dst.origin.y),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(&origins[..3], &[(0, 0), (4, 4), (8, 0)]);
}

#[test]
fn unpack_block_parameters_select_blocks_of_a_larger_image() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let fmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
    comp_image(&mut c, GL_TEXTURE_2D, 0, fmt, 8, 4, &blocks(2, 8)).unwrap();
    // a client image 4 blocks wide (row length 16 texels): take the blocks 1 and 2 (skip 4 texels)
    c.state.unpack.compressed_block = [4, 4, 1, 8];
    c.state.unpack.row_length = 16;
    c.state.unpack.skip_pixels = 4;
    let client = blocks(4, 8);
    let need = c.compressed_unpack_size(fmt, 8, 4, 1, 2, 16);
    assert_eq!(need, 8 + 16, "start 8, two blocks");
    c.compressed_tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (8, 4, 1), fmt, 16, PixelSrc::Client(&client[..need])).unwrap();
    let cmds = commands_of(&mut c, &spy);
    let copies = upload_copies(&cmds);
    let Command::CopyBufferToTexture { src, .. } = &copies[1] else { unreachable!() };
    let arena = &spy.inner.submitted()[0].writes[0];
    let off = src.offset as usize;
    assert_eq!(&arena.data[off..off + 16], &client[8..24]);
    // a client buffer that is too short
    assert_eq!(
        err_code(c.compressed_tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (8, 4, 1), fmt, 16, PixelSrc::Client(&client[..16]))),
        GL_INVALID_OPERATION
    );
    // the state does not apply when the block size does not match the format
    c.state.unpack.compressed_block = [4, 4, 1, 16];
    assert_eq!(c.compressed_unpack_size(fmt, 8, 4, 1, 2, 16), 16);
}

// -- online compression

#[test]
fn uncompressed_data_is_compressed_into_compressed_formats() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let px: Vec<u8> = (0..16).flat_map(|_| [64u8, 128, 192, 255]).collect();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px)).unwrap();
    let (_, desc) = the_texture(&spy);
    assert_eq!(desc.format, TextureFormat::Bc3RgbaUnorm);
    let cmds = commands_of(&mut c, &spy);
    let copies = upload_copies(&cmds);
    assert_eq!(copies.len(), 1);
    let Command::CopyBufferToTexture { size, .. } = &copies[0] else { unreachable!() };
    assert_eq!((size.width, size.height), (4, 4));
    // sub images must be block aligned
    let sub = |c: &mut Context, x, w| c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (x, 0, 0), (w, 2, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px));
    assert_eq!(err_code(sub(&mut c, 1, 2)), GL_INVALID_OPERATION);
    assert_eq!(err_code(sub(&mut c, 0, 2)), GL_INVALID_OPERATION);
    // integer client data does not match
    assert_eq!(
        err_code(c.tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 1, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, PixelSrc::Client(&px))),
        GL_INVALID_OPERATION
    );
    // formats without a CPU codec (ETC2 / ASTC) are INVALID_OPERATION on desktop GL, targets 3D / 1D too
    assert_eq!(
        err_code(c.tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px))),
        GL_INVALID_OPERATION
    );
    // 3D: BPTC only (GL 4.6 8.5); not the RGTC / S3TC formats
    bound(&mut c, GL_TEXTURE_3D);
    c.tex_image(3, GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_BPTC_UNORM, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px)).unwrap();
    assert_eq!(
        err_code(c.tex_image(3, GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px))),
        GL_INVALID_OPERATION
    );
    // RGTC: one channel from RGBA data
    bound(&mut c, GL_TEXTURE_2D);
    let red: Vec<u8> = (0..16).map(|i| (i * 16) as u8).collect();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 1, 0, GL_RED, GL_UNSIGNED_BYTE, PixelSrc::Client(&red)).unwrap();
    // FXT1 without any WebGPU feature
    let (mut c, _) = spy_with(&[]);
    bound(&mut c, GL_TEXTURE_2D);
    let px8: Vec<u8> = (0..32).flat_map(|_| [10u8, 20, 30, 255]).collect();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_FXT1_3DFX, 8, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px8)).unwrap();
}

// -- readback

fn padded(rows: &[&[u8]]) -> Vec<u8> {
    rows.iter().flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0, 256 - r.len()))).collect()
}

#[test]
fn get_compressed_reads_blocks_through_a_buffer() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let data = blocks(6, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 12, 8, &data).unwrap();
    // the readback holds 2 block rows of 3 blocks (24 bytes), rows padded to 256
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&data[..24], &data[24..]]));
    let size = c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, None).unwrap();
    assert_eq!(size, 48);
    let mut out = vec![0u8; size];
    c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Client(&mut out))).unwrap();
    assert_eq!(out, data);
    let cmds = commands_of(&mut c, &spy);
    let Some(Command::CopyTextureToBuffer { src, dst, size }) = cmds.iter().find(|c| matches!(c, Command::CopyTextureToBuffer { .. })) else { panic!("no copy") };
    assert_eq!((src.mip_level, dst.bytes_per_row, dst.rows_per_image), (0, 256, 2));
    assert_eq!((size.width, size.height, size.depth_or_array_layers), (12, 8, 1));
    let rbs = spy.readbacks.lock().unwrap().clone();
    assert!(matches!(rbs[0], ReadSource::Buffer { size: 512, .. }));
    // the Getn variant checks the size, a pack buffer's offset form needs a buffer
    assert_eq!(err_code(c.get_compressed_tex_image(GL_TEXTURE_2D, 0, Some(47), None)), GL_INVALID_OPERATION);
    assert_eq!(c.get_compressed_tex_image(GL_TEXTURE_2D, 0, Some(48), None).unwrap(), 48);
    // errors
    assert_eq!(err_code(c.get_compressed_tex_image(GL_TEXTURE_2D, 3, None, None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.get_compressed_tex_image(GL_TEXTURE_3D, 0, None, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.get_compressed_tex_image(0x1234, 0, None, None)), GL_INVALID_ENUM);
    let t = bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    assert_eq!(err_code(c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.get_compressed_texture_image(t, 0, Some(64), None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.get_compressed_texture_image(9999, 0, Some(64), None)), GL_INVALID_OPERATION);
}

#[test]
fn get_compressed_texture_sub_image_and_pack_layout() {
    let (mut c, spy) = spy_with(&[BC]);
    let t = bound(&mut c, GL_TEXTURE_2D);
    let data = blocks(6, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 12, 8, &data).unwrap();
    // the second block row, blocks 1 and 2 (x = 4, w = 8)
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&data[32..48]]));
    let mut out = vec![0u8; 16];
    let n = c.get_compressed_texture_sub_image(t, 0, (4, 4, 0), (8, 4, 1), Some(16), Some(PixelDst::Client(&mut out))).unwrap();
    assert_eq!(n, 16);
    assert_eq!(out, &data[32..48]);
    let cmds = commands_of(&mut c, &spy);
    let Some(Command::CopyTextureToBuffer { src, size, .. }) = cmds.iter().find(|c| matches!(c, Command::CopyTextureToBuffer { .. })) else { panic!() };
    assert_eq!((src.origin.x, src.origin.y, size.width, size.height), (4, 4, 8, 4));
    // errors
    let sub = |c: &mut Context, o: (i32, i32, i32), s: (i32, i32, i32)| c.get_compressed_texture_sub_image(t, 0, o, s, Some(64), None);
    assert_eq!(err_code(sub(&mut c, (2, 0, 0), (8, 4, 1))), GL_INVALID_OPERATION, "unaligned");
    assert_eq!(err_code(sub(&mut c, (0, 0, 0), (6, 4, 1))), GL_INVALID_OPERATION, "partial block inside the image");
    assert_eq!(err_code(sub(&mut c, (8, 0, 0), (8, 4, 1))), GL_INVALID_VALUE, "exceeds");
    assert_eq!(err_code(sub(&mut c, (0, 0, 1), (4, 4, 1))), GL_INVALID_VALUE, "z of a 2D texture");
    assert_eq!(err_code(sub(&mut c, (0, 0, 0), (-4, 4, 1))), GL_INVALID_VALUE);
    // pack parameters: row length of 5 blocks (20 texels), skip 1 block (4 texels) and 1 block row (4 rows)
    c.state.pack.compressed_block = [4, 4, 1, 8];
    c.state.pack.row_length = 20;
    c.state.pack.skip_pixels = 4;
    c.state.pack.skip_rows = 4;
    let cfg = gpu_info_for(GL_COMPRESSED_RGBA_S3TC_DXT1_EXT);
    let layout = c.compressed_pack_layout(&cfg, 12, 8, 1, 2);
    // start = 4 * 8 / 4 + (4 * 40) / 4 = 8 + 40
    assert_eq!(layout.rows, vec![(48, 24), (88, 24)]);
    assert_eq!(layout.end, 112);
    assert_eq!(c.get_compressed_texture_sub_image(t, 0, (0, 0, 0), (12, 8, 1), Some(112), None).unwrap(), 112);
    assert_eq!(err_code(c.get_compressed_texture_sub_image(t, 0, (0, 0, 0), (12, 8, 1), Some(111), None)), GL_INVALID_OPERATION);
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&data[..24], &data[24..]]));
    let mut out = vec![0xEEu8; 112];
    c.get_compressed_texture_sub_image(t, 0, (0, 0, 0), (12, 8, 1), Some(112), Some(PixelDst::Client(&mut out))).unwrap();
    assert_eq!(&out[48..72], &data[..24]);
    assert_eq!(&out[88..112], &data[24..]);
    assert!(out[..48].iter().all(|b| *b == 0xEE) && out[72..88].iter().all(|b| *b == 0xEE));
}

fn gpu_info_for(f: GLenum) -> crate::formats::CompressedInfo {
    crate::formats::base_format_info(f).unwrap().compressed.unwrap()
}

#[test]
fn compressed_texels_decode_for_get_tex_image() {
    let (mut c, spy) = spy_with(&[BC]);
    let t = bound(&mut c, GL_TEXTURE_2D);
    let fmt = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
    // one solid red block: c0 = 0xF800 (red), c1 = 0, 4-color mode, all indices 0
    let blk = [0x00u8, 0xF8, 0x00, 0x00, 0, 0, 0, 0];
    comp_image(&mut c, GL_TEXTURE_2D, 0, fmt, 4, 4, &blk).unwrap();
    let (gpu, info) = c.with_texture(TexRef::Named(t), "test", |_, tex| Ok((tex.gpu().unwrap(), *tex.format().unwrap()))).unwrap();
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&blk]));
    let (src, region) = c.plan_compressed_region("test", gpu, &info, 0, 0, (1, 1, 2, 2), (4, 4)).unwrap();
    // the readback covers the one block of the 4x4 image
    assert!(matches!(src, ReadSource::Buffer { size: 256, .. }));
    let rows = region.decode("test", &padded(&[&blk])).unwrap();
    assert_eq!((rows.info.gpu, rows.info.components), (TextureFormat::Rgba32Float, 4));
    assert_eq!(rows.bytes_per_row, 4 * 16);
    assert_eq!(rows.skip, 64 + 16);
    let f: Vec<f32> = rows.data.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!(&f[(rows.skip / 4)..(rows.skip / 4) + 4], &[1.0, 0.0, 0.0, 1.0]);
    let plain = crate::textures::get_compressed::readback_info(&info);
    assert!(plain.compressed.is_some(), "native formats read as blocks");
    let emu = crate::formats::format_info(GL_COMPRESSED_RGB8_ETC2, Features::empty()).unwrap();
    assert_eq!(crate::textures::get_compressed::readback_info(&emu).gpu, TextureFormat::Rgba8Unorm);
}

// -- mipmaps

#[test]
fn glgenerate_mipmap_builds_compressed_levels_on_the_cpu() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    // 16x16 DXT1: a left red half and a right blue half, solid blocks
    let (red, blue) = ([0x00u8, 0xF8, 0, 0, 0, 0, 0, 0], [0x1Fu8, 0x00, 0, 0, 0, 0, 0, 0]);
    let img: Vec<u8> = (0..16).flat_map(|i| if i % 4 < 2 { red } else { blue }).collect();
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 16, 16, &img).unwrap();
    c.generate_mipmap(TexRef::Bound(GL_TEXTURE_2D)).unwrap();
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 2, GL_TEXTURE_WIDTH), 4);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 2, GL_TEXTURE_COMPRESSED_IMAGE_SIZE), 8);
    let cmds = commands_of(&mut c, &spy);
    let dsts: Vec<u32> = upload_copies(&cmds)
        .iter()
        .map(|c| match c {
            Command::CopyBufferToTexture { dst, .. } => dst.mip_level,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(dsts, vec![0, 1, 2, 3, 4]);
    // the 4x4 level is one block: red, blue, so a mix; decoded from the stored copy it is not black
    let arena = &spy.inner.submitted()[0].writes[0];
    let Command::CopyBufferToTexture { src, size, .. } = upload_copies(&cmds)[2].clone() else { unreachable!() };
    assert_eq!((size.width, size.height), (4, 4));
    assert!(arena.data[src.offset as usize..src.offset as usize + 8].iter().any(|b| *b != 0));
    // ETC2 textures cannot be mipmapped, nor can ES ones
    let (mut e, _) = spy_with(&[]);
    bound(&mut e, GL_TEXTURE_2D);
    comp_image(&mut e, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 8, 8, &blocks(4, 8)).unwrap();
    assert_eq!(err_code(e.generate_mipmap(TexRef::Bound(GL_TEXTURE_2D))), GL_INVALID_OPERATION);
    // OpenGL ES requires color-renderable formats: S3TC levels are not built on the CPU there
    let adapter = Arc::new(NullAdapter::with_features([BC].into_iter().collect()));
    let mut es = Context::new(adapter, &ContextAttribs { profile: Profile::Es, api_gles: true, ..ContextAttribs::default() }, None);
    bound(&mut es, GL_TEXTURE_2D);
    comp_image(&mut es, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 8, &blocks(4, 8)).unwrap();
    assert_eq!(err_code(es.generate_mipmap(TexRef::Bound(GL_TEXTURE_2D))), GL_INVALID_OPERATION);
}

// -- storage and queries

#[test]
fn tex_storage_with_compressed_formats() {
    let (mut c, spy) = spy_with(&[BC, BC3D]);
    let t = bound(&mut c, GL_TEXTURE_2D);
    c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 3, GL_COMPRESSED_RGBA_BPTC_UNORM, 10, 10, 1).unwrap();
    let (_, desc) = the_texture(&spy);
    assert_eq!((desc.format, desc.size.width, desc.size.height, desc.mip_level_count), (TextureFormat::Bc7RgbaUnorm, 12, 12, 3));
    c.compressed_tex_sub_image(2, TexRef::Named(t), 0, (8, 8, 0), (2, 2, 1), GL_COMPRESSED_RGBA_BPTC_UNORM, 16, PixelSrc::Client(&[1u8; 16])).unwrap();
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 2, GL_TEXTURE_COMPRESSED_IMAGE_SIZE), 16);
    // 3D: only BPTC / ASTC; 1D never
    let t3 = bound(&mut c, GL_TEXTURE_3D);
    assert_eq!(err_code(c.tex_storage(3, TexRef::Bound(GL_TEXTURE_3D), 1, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, 4)), GL_INVALID_OPERATION);
    c.tex_storage(3, TexRef::Bound(GL_TEXTURE_3D), 1, GL_COMPRESSED_RGBA_BPTC_UNORM, 4, 4, 4).unwrap();
    let _ = t3;
    bound(&mut c, GL_TEXTURE_1D);
    assert_eq!(err_code(c.tex_storage(1, TexRef::Bound(GL_TEXTURE_1D), 1, GL_COMPRESSED_RGBA_BPTC_UNORM, 4, 1, 1)), GL_INVALID_OPERATION);
}

#[test]
fn compressed_3d_uploads_write_every_slice() {
    let (mut c, spy) = spy_with(&[BC, BC3D]);
    bound(&mut c, GL_TEXTURE_3D);
    let data = blocks(2, 16);
    c.compressed_tex_image(3, GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_BPTC_UNORM, (4, 4, 2), 0, 32, PixelSrc::Client(&data)).unwrap();
    let cmds = commands_of(&mut c, &spy);
    let copies = upload_copies(&cmds);
    let Command::CopyBufferToTexture { src, size, .. } = &copies[0] else { unreachable!() };
    assert_eq!((size.width, size.height, size.depth_or_array_layers, src.rows_per_image), (4, 4, 2, 1));
    let arena = &spy.inner.submitted()[0].writes[0];
    let off = src.offset as usize;
    assert_eq!(&arena.data[off..off + 16], &data[..16]);
    assert_eq!(&arena.data[off + 256..off + 272], &data[16..]);
}

#[test]
fn compressed_3d_textures_without_the_sliced_feature_are_decoded() {
    // GL 4.6 8.7: 3D BPTC images are required. Natively compressed with `texture-compression-bc-sliced-3d` (WebGPU),
    // else decoded on the CPU (as ASTC without `-astc-sliced-3d`): no optional feature is needed.
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_3D);
    let bptc = (GL_COMPRESSED_RGBA_BPTC_UNORM, 32);
    c.compressed_tex_image(3, GL_TEXTURE_3D, 0, bptc.0, (4, 4, 2), 0, bptc.1, PixelSrc::Client(&blocks(2, 16))).unwrap();
    assert_eq!(the_texture(&spy).1.format, TextureFormat::Rgba8Unorm);
    bound(&mut c, GL_TEXTURE_3D);
    c.tex_storage(3, TexRef::Bound(GL_TEXTURE_3D), 1, bptc.0, 4, 4, 2).unwrap();
    assert_eq!(the_texture(&spy).1.format, TextureFormat::Rgba8Unorm);
    // glTexImage3D with uncompressed data (compressed on the CPU) too
    bound(&mut c, GL_TEXTURE_3D);
    let px: Vec<u8> = (0..32).flat_map(|_| [64u8, 128, 192, 255]).collect();
    c.tex_image(3, GL_TEXTURE_3D, 0, bptc.0, 4, 4, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&px)).unwrap();
    // RGTC / S3TC stay 2D-only
    assert_eq!(
        err_code(c.tex_image(3, GL_TEXTURE_3D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 2, 0, GL_RED, GL_UNSIGNED_BYTE, PixelSrc::Client(&px))),
        GL_INVALID_OPERATION
    );
    // ASTC without the feature is decoded: allowed
    bound(&mut c, GL_TEXTURE_3D);
    c.compressed_tex_image(3, GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_ASTC_4x4_KHR, (4, 4, 2), 0, 32, PixelSrc::None).unwrap();
    // and the format query follows
    let q = |c: &mut Context, fmt| ints(&c.get_internalformat(GL_TEXTURE_3D, fmt, GL_INTERNALFORMAT_SUPPORTED).unwrap())[0];
    assert_eq!(q(&mut c, bptc.0), GL_TRUE as i64);
    let (mut d, spy) = spy_with(&[BC, BC3D]);
    assert_eq!(q(&mut d, bptc.0), GL_TRUE as i64);
    bound(&mut d, GL_TEXTURE_3D);
    d.tex_storage(3, TexRef::Bound(GL_TEXTURE_3D), 1, bptc.0, 4, 4, 2).unwrap();
    assert_eq!(the_texture(&spy).1.format, TextureFormat::Bc7RgbaUnorm);
}

#[test]
fn cube_map_faces_take_compressed_images() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_CUBE_MAP);
    for face in 0..6u32 {
        c.compressed_tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL_COMPRESSED_RED_RGTC1, (4, 4, 1), 0, 8, PixelSrc::Client(&[face as u8 + 1; 8])).unwrap();
    }
    let cmds = commands_of(&mut c, &spy);
    let layers: Vec<u32> = upload_copies(&cmds)
        .iter()
        .map(|cmd| match cmd {
            Command::CopyBufferToTexture { dst, .. } => dst.origin.z,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(layers, vec![0, 1, 2, 3, 4, 5]);
    let (_, desc) = the_texture(&spy);
    assert_eq!(desc.size.depth_or_array_layers, 6);
    // DSA sub image of the faces as layers
    let t = c.bound_texture_name(0, GL_TEXTURE_CUBE_MAP);
    c.compressed_tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 2), (4, 4, 2), GL_COMPRESSED_RED_RGTC1, 16, PixelSrc::Client(&[9u8; 16])).unwrap();
    assert_eq!(
        err_code(c.compressed_tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 5), (4, 4, 2), GL_COMPRESSED_RED_RGTC1, 16, PixelSrc::Client(&[9u8; 16]))),
        GL_INVALID_VALUE
    );
}

#[test]
fn growing_a_compressed_texture_copies_the_levels_in_whole_blocks() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    // a 5x5 base, then redefine level 0 as 9x9: the storage is rebuilt (12x12) and old levels that fit are copied
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 5, 5, &blocks(4, 8)).unwrap();
    comp_image(&mut c, GL_TEXTURE_2D, 1, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 2, 2, &blocks(1, 8)).unwrap();
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 9, 9, &blocks(9, 8)).unwrap();
    let cmds = commands_of(&mut c, &spy);
    for cmd in &cmds {
        if let Command::CopyTextureToTexture { size, .. } = cmd {
            assert!(size.width % 4 == 0 && size.height % 4 == 0, "whole blocks: {size:?}");
        }
    }
    // (the levels that do not fit the rebuilt storage wait in loose textures of their own)
    assert!(spy.inner.created_textures().iter().any(|(_, d)| (d.size.width, d.size.height, d.format) == (12, 12, TextureFormat::Bc1RgbaUnorm)));
}

/// A named texture with one level of immutable storage.
fn storage_texture(c: &mut Context, fmt: GLenum, w: i32, h: i32) -> u32 {
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, fmt, w, h, 1).unwrap();
    t
}

fn side(name: u32, xy: (i32, i32)) -> (u32, GLenum, i32, (i32, i32, i32)) {
    (name, GL_TEXTURE_2D, 0, (xy.0, xy.1, 0))
}

#[test]
fn sub_image_alignment_of_table_8_22_formats() {
    // GL 4.6 8.6: a size that is not a multiple of 4 is an error only away from the image edge and with a non-zero
    // offset (RGTC / BPTC); S3TC keeps the edge rule
    let (mut c, _) = spy_with(&[BC]);
    let t = storage_texture(&mut c, GL_COMPRESSED_RED_RGTC1, 8, 8);
    let px = [0u8; 64];
    let sub = |c: &mut Context, t: u32, (x, y): (i32, i32), (w, h): (i32, i32)| {
        c.tex_sub_image(2, TexRef::Named(t), 0, (x, y, 0), (w, h, 1), GL_RED, GL_UNSIGNED_BYTE, PixelSrc::Client(&px))
    };
    sub(&mut c, t, (0, 0), (3, 3)).unwrap();
    sub(&mut c, t, (4, 4), (4, 4)).unwrap();
    sub(&mut c, t, (4, 0), (4, 3)).unwrap_err();
    assert_eq!(err_code(sub(&mut c, t, (4, 0), (3, 4))), GL_INVALID_OPERATION);
    assert_eq!(err_code(sub(&mut c, t, (2, 0), (4, 4))), GL_INVALID_OPERATION);
    sub(&mut c, t, (4, 4), (4, 4)).unwrap();
    let s = storage_texture(&mut c, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 8, 8);
    let rgba = [0u8; 256];
    let r = c.tex_sub_image(2, TexRef::Named(s), 0, (0, 0, 0), (3, 3, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&rgba));
    assert_eq!(err_code(r), GL_INVALID_OPERATION);
}

#[test]
fn copies_into_compressed_formats() {
    // GL 4.6 table 8.22: ETC2 / EAC are not copyable; RGTC / BPTC are, on 4x4 block boundaries
    let (mut c, _) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    assert_eq!(err_code(c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 0, 0, 4, 4, 0)), GL_INVALID_OPERATION);
    let t = storage_texture(&mut c, GL_COMPRESSED_RED_RGTC1, 8, 8);
    assert_eq!(err_code(c.copy_texture_sub_image(2, t, 0, 2, 0, 0, 0, 0, 4, 4)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.copy_texture_sub_image(2, t, 0, 4, 0, 0, 0, 0, 3, 4)), GL_INVALID_OPERATION);
    let e = storage_texture(&mut c, GL_COMPRESSED_RGB8_ETC2, 8, 8);
    assert_eq!(err_code(c.copy_texture_sub_image(2, e, 0, 0, 0, 0, 0, 0, 4, 4)), GL_INVALID_OPERATION);
}

#[test]
fn copy_tex_image_srgb_encoding_must_match_the_read_buffer() {
    // GL 4.6 8.6: the default framebuffer is linear RGBA8 here: sRGB internal formats are INVALID_OPERATION
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    assert_eq!(err_code(c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, 0, 0, 4, 4, 0)), GL_INVALID_OPERATION);
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 0).unwrap();
    c.copy_tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA, 0, 0, 4, 4, 0).unwrap();
}

#[test]
fn copy_image_sub_data_between_compressed_formats() {
    let (mut c, spy) = spy_with(&[BC]);
    let fmt = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
    let a = storage_texture(&mut c, fmt, 8, 8);
    let b = storage_texture(&mut c, fmt, 8, 8);
    c.copy_image_sub_data(side(a, (4, 0)), side(b, (0, 4)), (4, 4, 1)).unwrap();
    let cmds = commands_of(&mut c, &spy);
    let copies = texture_copies(&cmds);
    let Command::CopyTextureToTexture { src, dst, size } = &copies[0] else { panic!() };
    assert_eq!((src.origin.x, src.origin.y, dst.origin.x, dst.origin.y, size.width, size.height), (4, 0, 0, 4, 4, 4));
    // errors: unaligned compressed regions
    assert_eq!(err_code(c.copy_image_sub_data(side(a, (2, 0)), side(b, (0, 0)), (4, 4, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(c.copy_image_sub_data(side(a, (0, 0)), side(b, (0, 0)), (3, 4, 1))), GL_INVALID_VALUE);
    // 128-bit blocks copy to / from RGBA32UI texels (the region is in texels of the compressed side)
    let u = storage_texture(&mut c, GL_RGBA32UI, 2, 2);
    c.copy_image_sub_data(side(a, (0, 0)), side(u, (0, 0)), (8, 8, 1)).unwrap();
    let cmds = commands_of(&mut c, &spy);
    assert!(cmds.iter().any(|cmd| matches!(cmd, Command::CopyTextureToBuffer { dst, .. } if dst.rows_per_image == 2 && dst.bytes_per_row == 256)));
    assert!(cmds.iter().any(|cmd| matches!(cmd, Command::CopyBufferToTexture { size, .. } if size.width == 2 && size.height == 2)));
    // RGBA16UI is a 64-bit texel: not compatible with a 128-bit block
    let v = storage_texture(&mut c, GL_RGBA16UI, 2, 2);
    assert_eq!(err_code(c.copy_image_sub_data(side(a, (0, 0)), side(v, (0, 0)), (8, 8, 1))), GL_INVALID_OPERATION);
    // the destination is the compressed side: the uncompressed region is in blocks (2x2 texels = 8x8)
    c.copy_image_sub_data(side(u, (0, 0)), side(b, (0, 0)), (2, 2, 1)).unwrap();
    // (a destination region ending past the compressed image is clamped to it, as the TS engine does)
    c.copy_image_sub_data(side(u, (0, 0)), side(b, (4, 4)), (1, 1, 1)).unwrap();
}

#[test]
fn copy_image_sub_data_with_decoded_formats_moves_the_blocks() {
    // no features: ETC2 (64-bit blocks) is decoded on the CPU; RG32UI texels are 64 bits
    let (mut c, spy) = spy_with(&[]);
    let a = storage_texture(&mut c, GL_COMPRESSED_RGB8_ETC2, 8, 4);
    let blk = blocks(2, 8);
    c.compressed_tex_sub_image(2, TexRef::Named(a), 0, (0, 0, 0), (8, 4, 1), GL_COMPRESSED_RGB8_ETC2, 16, PixelSrc::Client(&blk)).unwrap();
    let b = storage_texture(&mut c, GL_COMPRESSED_RGB8_ETC2, 8, 4);
    c.copy_image_sub_data(side(a, (4, 0)), side(b, (0, 0)), (4, 4, 1)).unwrap();
    let mut out = vec![0u8; 16];
    c.get_compressed_texture_image(b, 0, Some(16), Some(PixelDst::Client(&mut out))).unwrap();
    assert_eq!(&out[..8], &blk[8..]);
    assert_eq!(&out[8..], &[0u8; 8]);
    // an uncompressed 64-bit image reads back from the GPU into the decoded destination
    let u = storage_texture(&mut c, GL_RG32UI, 1, 1);
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&[5u8; 8]]));
    c.copy_image_sub_data(side(u, (0, 0)), side(b, (4, 0)), (1, 1, 1)).unwrap();
    c.get_compressed_texture_image(b, 0, Some(16), Some(PixelDst::Client(&mut out))).unwrap();
    assert_eq!(&out[8..], &[5u8; 8]);
    assert!(!spy.readbacks.lock().unwrap().is_empty());
    // a block size mismatch
    let w = storage_texture(&mut c, GL_RGBA32UI, 1, 1);
    assert_eq!(err_code(c.copy_image_sub_data(side(w, (0, 0)), side(b, (0, 0)), (1, 1, 1))), GL_INVALID_OPERATION);
}

#[test]
fn generic_queries_of_compressed_formats() {
    let (mut c, _) = spy_with(&[BC]);
    let q = |c: &mut Context, target, fmt, pname| ints(&c.get_internalformat(target, fmt, pname).unwrap())[0];
    let fmt = GL_COMPRESSED_RGBA_ASTC_10x6_KHR;
    assert_eq!(q(&mut c, GL_TEXTURE_2D, fmt, GL_TEXTURE_COMPRESSED), 1);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, fmt, GL_TEXTURE_COMPRESSED_BLOCK_WIDTH), 10);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, fmt, GL_TEXTURE_COMPRESSED_BLOCK_HEIGHT), 6);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, fmt, GL_TEXTURE_COMPRESSED_BLOCK_SIZE), 16);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_INTERNALFORMAT_SUPPORTED), GL_TRUE as i64);
    // 1D textures do not take compressed formats
    assert_eq!(q(&mut c, GL_TEXTURE_1D, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_INTERNALFORMAT_SUPPORTED), GL_FALSE as i64);
    // the mipmap queries: S3TC yes, BPTC no
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_MANUAL_GENERATE_MIPMAP), GL_FULL_SUPPORT as i64);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_COMPRESSED_RGBA_BPTC_UNORM, GL_MANUAL_GENERATE_MIPMAP), GL_NONE as i64);
    // the pixel store parameters round-trip
    c.pixel_store(GL_UNPACK_COMPRESSED_BLOCK_SIZE, 16).unwrap();
    c.pixel_store(GL_PACK_COMPRESSED_BLOCK_WIDTH, 4).unwrap();
    assert_eq!(c.state.unpack.compressed_block, [0, 0, 0, 16]);
    assert_eq!(c.state.pack.compressed_block, [4, 0, 0, 0]);
    assert_eq!(c.pixel_store(GL_UNPACK_COMPRESSED_BLOCK_WIDTH, -1).unwrap_err().code, GL_INVALID_VALUE);
}

/// `glGetTexImage` of compressed textures decodes them.
#[test]
fn get_tex_image_decodes_compressed_textures() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    // BC1: red, blue, 2/3 red + 1/3 blue, 1/3 red + 2/3 blue along the first row
    let blk = [0x00u8, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4];
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, &blk).unwrap();
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&blk]));
    let mut out = vec![0u8; 4 * 4 * 4];
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(&out[..4], &[255, 0, 0, 255]);
    assert_eq!(&out[4..8], &[0, 0, 255, 255]);
    assert!((i32::from(out[8]) - 170).abs() <= 1 && (i32::from(out[10]) - 85).abs() <= 1);
    // a decoded ETC2 texture reads its plain texels
    let (mut e, es) = spy_with(&[]);
    bound(&mut e, GL_TEXTURE_2D);
    comp_image(&mut e, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 4, 4, &[0u8; 8]).unwrap();
    *es.readback_bytes.lock().unwrap() = Some(padded(&[&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], &[0u8; 16], &[0u8; 16], &[0u8; 16]]));
    let mut px = vec![0u8; 4 * 4 * 4];
    e.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut px)).unwrap();
    assert_eq!(&px[..4], &[1, 2, 3, 255], "RGB formats read alpha 1");
    assert_eq!(&px[4..8], &[5, 6, 7, 255]);
}

// -- readbacks in the step model

/// A pack buffer of `size` bytes bound to `GL_PIXEL_PACK_BUFFER`.
fn pack_buffer(c: &mut Context, size: i64) {
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), size, None, GL_STREAM_READ).unwrap();
}

fn submitted(c: &mut Context, spy: &Spy) -> Vec<Command> {
    c.submit();
    spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect()
}

#[test]
fn get_compressed_into_a_pack_buffer_copies_on_the_gpu() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    // 128x8 BC1: 32 blocks per row = 256 bytes, two rows
    let data = blocks(64, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 128, 8, &data).unwrap();
    pack_buffer(&mut c, 1024);
    submitted(&mut c, &spy);
    c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Offset(8))).unwrap();
    let cmds = submitted(&mut c, &spy);
    assert!(spy.readbacks.lock().unwrap().is_empty(), "no readback");
    assert_eq!(cmds.iter().filter(|c| matches!(c, Command::CopyTextureToBuffer { .. })).count(), 1);
    let Some(Command::CopyTextureToBuffer { dst, size, .. }) = cmds.last() else { panic!("{:?}", cmds.last()) };
    assert_eq!((dst.offset, dst.bytes_per_row, dst.rows_per_image, size.width, size.height), (8, 256, 2, 128, 8));
}

#[test]
fn get_compressed_into_a_pack_buffer_with_unaligned_rows_uses_row_copies() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let data = blocks(6, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 12, 8, &data).unwrap();
    pack_buffer(&mut c, 256);
    submitted(&mut c, &spy);
    c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Offset(4))).unwrap();
    let cmds = submitted(&mut c, &spy);
    assert!(spy.readbacks.lock().unwrap().is_empty(), "no readback");
    let rows: Vec<(u64, u64, u64)> = cmds
        .iter()
        .filter_map(|c| match c {
            Command::CopyBufferToBuffer { src_offset, dst_offset, size, .. } => Some((*dst_offset, *src_offset, *size)),
            _ => None,
        })
        .collect();
    assert_eq!(rows, vec![(4, 0, 24), (28, 256, 24)]);
    // An offset that buffer copies cannot address reads the blocks back and writes them.
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&data[..24], &data[24..]]));
    c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Offset(2))).unwrap();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
    c.submit();
    let found = spy.inner.submitted().iter().flat_map(|l| l.writes.clone()).any(|w| w.data.windows(24).any(|x| x == &data[..24]));
    assert!(found, "rows written to the buffer");
}

#[test]
fn emulated_formats_fill_a_pack_buffer_from_the_cpu_blocks() {
    let (mut c, spy) = spy_with(&[]);
    bound(&mut c, GL_TEXTURE_2D);
    let blk = [7u8; 8];
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB8_ETC2, 4, 4, &blk).unwrap();
    pack_buffer(&mut c, 64);
    submitted(&mut c, &spy);
    c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Offset(3))).unwrap();
    let cmds = submitted(&mut c, &spy);
    assert!(spy.readbacks.lock().unwrap().is_empty());
    assert!(!cmds.iter().any(|c| matches!(c, Command::CopyTextureToBuffer { .. })), "no GPU read");
    let found = spy.inner.submitted().iter().flat_map(|l| l.writes.clone()).any(|w| w.data.windows(8).any(|x| x == blk));
    assert!(found || cmds.iter().any(|c| matches!(c, Command::CopyBufferToBuffer { size: 8, .. })), "blocks written in stream order");
}

#[test]
fn get_compressed_defers_its_readback_and_releases_the_scratch_buffer_once() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let data = blocks(6, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 12, 8, &data).unwrap();
    spy.done.store(false, std::sync::atomic::Ordering::SeqCst);
    *spy.readback_bytes.lock().unwrap() = Some(padded(&[&data[..24], &data[24..]]));
    let mut out = vec![0u8; 48];
    // SAFETY: `out` outlives the deferred completion below and is not touched meanwhile.
    let mem = unsafe { crate::readback::ClientMem::from_raw(out.as_mut_ptr(), out.len()) };
    {
        let _t = gpu::try_sync();
        c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Deferred(mem))).unwrap();
    }
    let id = c.take_started_deferred();
    assert!(id != 0);
    assert!(out.iter().all(|b| *b == 0), "nothing written before completion");
    let ReadSource::Buffer { buffer, .. } = spy.readbacks.lock().unwrap()[0] else { panic!() };
    spy.done.store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(c.complete_deferred(id).unwrap().is_ok());
    assert_eq!(out, data);
    c.submit();
    let n = spy.inner.released().iter().filter(|r| **r == gpu::Resource::Buffer(buffer)).count();
    assert_eq!(n, 1, "the scratch buffer is released once");
}

#[test]
fn a_failed_wait_still_releases_the_scratch_buffer() {
    let (mut c, spy) = spy_with(&[BC]);
    bound(&mut c, GL_TEXTURE_2D);
    let data = blocks(6, 8);
    comp_image(&mut c, GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 12, 8, &data).unwrap();
    spy.wait_mode.store(crate::buffers::spy::WAIT_LOST, std::sync::atomic::Ordering::SeqCst);
    let mut out = vec![0u8; 48];
    assert!(c.get_compressed_tex_image(GL_TEXTURE_2D, 0, None, Some(PixelDst::Client(&mut out))).is_err());
    c.submit();
    let ReadSource::Buffer { buffer, .. } = spy.readbacks.lock().unwrap()[0] else { panic!() };
    assert_eq!(spy.inner.released().iter().filter(|r| **r == gpu::Resource::Buffer(buffer)).count(), 1);
}
