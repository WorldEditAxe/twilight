//! Tests: storage.

use super::*;

// -- storage and uploads

#[test]
fn tex_image_creates_storage_and_uploads_padded_rows() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let data: Vec<u8> = (0..24).collect();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 3, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    let textures = textures_of(&a);
    let (id, desc) = textures.last().unwrap().clone();
    assert_eq!((desc.size.width, desc.size.height, desc.size.depth_or_array_layers), (3, 2, 1));
    // A level 0 of 3x2 implies two mip levels.
    assert_eq!(desc.mip_level_count, 2);
    assert_eq!(desc.format, TextureFormat::Rgba8Unorm);
    assert_eq!(desc.dimension, TextureDimension::D2);
    assert_eq!(desc.sample_count, 1);
    let want = texture_usage::TEXTURE_BINDING
        | texture_usage::COPY_SRC
        | texture_usage::COPY_DST
        | texture_usage::RENDER_ATTACHMENT
        | texture_usage::STORAGE_BINDING;
    assert_eq!(desc.usage, want);
    assert_eq!(desc.view_formats, vec![TextureFormat::Rgba8UnormSrgb]);
    let cmds = commands(&mut c, &a);
    let copies = upload_copies(&cmds);
    assert_eq!(copies.len(), 1);
    let Command::CopyBufferToTexture { src, dst, size } = &copies[0] else { unreachable!() };
    assert_eq!((src.bytes_per_row, src.rows_per_image), (256, 2));
    assert_eq!((dst.texture, dst.mip_level), (id, 0));
    assert_eq!((size.width, size.height, size.depth_or_array_layers), (3, 2, 1));
    let arena = &a.submitted()[0].writes[0];
    let off = src.offset as usize;
    assert_eq!(&arena.data[off..off + 12], &data[..12]);
    assert_eq!(&arena.data[off + 256..off + 268], &data[12..]);
}

#[test]
fn level_info_and_level_queries() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 8, 4, 0, 1).unwrap();
    rgba_image(&mut c, 4, 2, 1, 2).unwrap();
    let t = GL_TEXTURE_2D;
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_WIDTH), 8);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_HEIGHT), 4);
    assert_eq!(level_param(&mut c, t, 1, GL_TEXTURE_WIDTH), 4);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA8 as i64);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_RED_SIZE), 8);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_ALPHA_SIZE), 8);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_DEPTH_SIZE), 0);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_RED_TYPE), GL_UNSIGNED_NORMALIZED as i64);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_COMPRESSED), 0);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_SAMPLES), 0);
    // An unspecified level reads as empty with the default format.
    assert_eq!(level_param(&mut c, t, 5, GL_TEXTURE_WIDTH), 0);
    assert_eq!(level_param(&mut c, t, 5, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA as i64);
    assert_eq!(err_code(c.get_tex_level_parameter(TexRef::Bound(t), 0, 0x1234)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.get_tex_level_parameter(TexRef::Bound(t), -1, GL_TEXTURE_WIDTH)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.get_tex_level_parameter(TexRef::Bound(GL_TEXTURE_CUBE_MAP), 0, GL_TEXTURE_WIDTH)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.get_tex_level_parameter(TexRef::Bound(t), 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE)), GL_INVALID_OPERATION);
}

#[test]
fn cube_level_queries_keep_unspecified_faces_empty() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_CUBE_MAP);
    c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_TEXTURE_WIDTH), 4);
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, 0, GL_TEXTURE_WIDTH), 0);
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA as i64);
    c.tex_image(2, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, 0, GL_RGB8, 2, 2, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_TEXTURE_WIDTH), 4);
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, 0, GL_TEXTURE_WIDTH), 2);
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGB8 as i64);
}

#[test]
fn inconsistent_level_reallocates_and_keeps_the_specification() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 16, 16, 0, 1).unwrap();
    rgba_image(&mut c, 8, 8, 1, 2).unwrap();
    rgba_image(&mut c, 4, 4, 2, 3).unwrap();
    assert_eq!(textures_of(&a).len(), 1);
    let first = textures_of(&a)[0].0;
    // Level 1 re-specified at another size: new storage sized from it (a 20x20 base chain).
    rgba_image(&mut c, 10, 10, 1, 4).unwrap();
    let created = textures_of(&a);
    assert_eq!(created.len(), 4);
    assert_eq!(created[1].1.size.width, 20);
    let cmds = commands(&mut c, &a);
    // Neither level 0 (16 vs 20) nor level 2 (4 vs 5) fits the new chain: both move to loose textures.
    assert_eq!(texture_copies(&cmds).len(), 2);
    assert!(a.released().contains(&gpu::Resource::Texture(first)));
    // The dropped levels keep their specification.
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 1, GL_TEXTURE_WIDTH), 10);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 16);
}

#[test]
fn reallocation_copies_levels_that_still_fit() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    // A 3x3 base has two levels (3, 1); re-specifying level 0 as 2x2 gives a chain (2, 1) whose level 1 fits.
    rgba_image(&mut c, 3, 3, 0, 1).unwrap();
    rgba_image(&mut c, 1, 1, 1, 2).unwrap();
    assert_eq!(textures_of(&a).len(), 1);
    let old = textures_of(&a)[0].0;
    rgba_image(&mut c, 2, 2, 0, 3).unwrap();
    let created = textures_of(&a);
    assert_eq!(created.len(), 2);
    let new = created[1].0;
    let cmds = commands(&mut c, &a);
    let copies = texture_copies(&cmds);
    assert_eq!(copies.len(), 1);
    let Command::CopyTextureToTexture { src, dst, size } = &copies[0] else { unreachable!() };
    assert_eq!((src.texture, src.mip_level, dst.texture, dst.mip_level), (old, 1, new, 1));
    assert_eq!((size.width, size.height, size.depth_or_array_layers), (1, 1, 1));
    // The copy is recorded before the old storage is released.
    assert!(a.released().contains(&gpu::Resource::Texture(old)));
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 1, GL_TEXTURE_WIDTH), 1);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 2);
}

#[test]
fn levels_past_the_mip_chain_are_only_specified() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 4, 4, 0, 1).unwrap();
    // Level 3 of a 4x4 base is past its 3-level chain: no storage change.
    rgba_image(&mut c, 1, 1, 3, 1).unwrap();
    assert_eq!(textures_of(&a).len(), 1);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 3, GL_TEXTURE_WIDTH), 1);
}

#[test]
fn tex_image_validation_errors() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let data = [0u8; 64];
    let img = |c: &mut Context, target, level, ifmt, w, h, border, fmt, ty, src| {
        c.tex_image(2, target, level, ifmt, w, h, 1, border, fmt, ty, src)
    };
    let ok = PixelSrc::Client(&data);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_3D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_ENUM);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_VALUE);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, 0x1234, GL_UNSIGNED_BYTE, ok)), GL_INVALID_ENUM);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, 0x1234, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_VALUE);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, -1, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_VALUE);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, -2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_VALUE);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, 1 << 20, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_VALUE);
    // Packed type with a mismatching format.
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_SHORT_5_6_5, ok)), GL_INVALID_OPERATION);
    // Integer internal formats need *_INTEGER client formats and vice versa.
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8UI, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_OPERATION);
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, ok)), GL_INVALID_OPERATION);
    // Depth internal format with color data.
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_OPERATION);
    // Not enough client data.
    assert_eq!(err_code(img(&mut c, GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_OPERATION);
    // Cube maps need square faces.
    let (mut c2, _) = test_context();
    bound(&mut c2, GL_TEXTURE_CUBE_MAP);
    assert_eq!(err_code(img(&mut c2, GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_RGBA8, 4, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, ok)), GL_INVALID_VALUE);
    // 3D depth formats.
    let (mut c3, _) = test_context();
    bound(&mut c3, GL_TEXTURE_3D);
    let r = c3.tex_image(3, GL_TEXTURE_3D, 0, GL_DEPTH_COMPONENT24, 2, 2, 2, 0, GL_DEPTH_COMPONENT, GL_FLOAT, PixelSrc::None);
    assert_eq!(err_code(r), GL_INVALID_OPERATION);
}

#[test]
fn unsized_internal_formats_resolve_from_data() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let data = [0u8; 16];
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    let t = GL_TEXTURE_2D;
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA8 as i64);
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGB, 2, 2, 1, 0, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, PixelSrc::Client(&data)).unwrap();
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGB565 as i64);
    // Desktop GL: unsized formats with float data are normalized.
    let f = [0u8; 64];
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 1, 0, GL_RGBA, GL_FLOAT, PixelSrc::Client(&f)).unwrap();
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA8 as i64);
}

#[test]
fn rgb_storage_clears_the_hidden_alpha() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGB8, 2, 2, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let cmds = commands(&mut c, &a);
    // Two levels (2x2, 1x1), one slice each.
    let passes = cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count();
    assert_eq!(passes, 2);
    let Some(Command::BeginRenderPass(p)) = cmds.iter().find(|c| matches!(c, Command::BeginRenderPass(_))) else { unreachable!() };
    assert_eq!(p.color[0].unwrap().load, gpu::LoadOp::Clear([0.0, 0.0, 0.0, 1.0]));
}

#[test]
fn uploads_to_rgb_formats_write_alpha_one() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let data = [10u8, 20, 30, 40, 50, 60];
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGB8, 2, 1, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    c.submit();
    let l = &a.submitted()[0];
    let Some(Command::CopyBufferToTexture { src, .. }) = l.commands.iter().find(|c| matches!(c, Command::CopyBufferToTexture { .. })) else {
        panic!("no upload")
    };
    let o = src.offset as usize;
    assert_eq!(&l.writes[0].data[o..o + 8], &[10, 20, 30, 255, 40, 50, 60, 255]);
}

#[test]
fn unpack_alignment_and_row_length_are_honoured() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    c.state.unpack.alignment = 1;
    c.state.unpack.row_length = 4;
    c.state.unpack.skip_pixels = 1;
    // 2x2 R8 pixels read from rows of 4 starting at pixel 1.
    let data: Vec<u8> = (0..8).collect();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_R8, 2, 2, 1, 0, GL_RED, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    c.submit();
    let l = &a.submitted()[0];
    let Some(Command::CopyBufferToTexture { src, .. }) = l.commands.iter().find(|c| matches!(c, Command::CopyBufferToTexture { .. })) else {
        panic!("no upload")
    };
    let o = src.offset as usize;
    assert_eq!(&l.writes[0].data[o..o + 2], &[1, 2]);
    assert_eq!(&l.writes[0].data[o + 256..o + 258], &[5, 6]);
}

#[test]
fn tex_sub_image_errors_and_upload() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let data = vec![7u8; 16 * 4];
    let sub = |c: &mut Context, level, x, y, w, h, fmt, ty, d: &[u8]| {
        c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), level, (x, y, 0), (w, h, 1), fmt, ty, PixelSrc::Client(d))
    };
    // No storage yet.
    assert_eq!(err_code(sub(&mut c, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, &data)), GL_INVALID_OPERATION);
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    assert_eq!(err_code(sub(&mut c, 1, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &data)), GL_INVALID_OPERATION);
    assert_eq!(err_code(sub(&mut c, -1, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &data)), GL_INVALID_VALUE);
    assert_eq!(err_code(sub(&mut c, 0, 3, 0, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &data)), GL_INVALID_VALUE);
    assert_eq!(err_code(sub(&mut c, 0, -1, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &data)), GL_INVALID_VALUE);
    assert_eq!(err_code(sub(&mut c, 0, 0, 0, 1, 1, 0x1234, GL_UNSIGNED_BYTE, &data)), GL_INVALID_ENUM);
    assert_eq!(err_code(sub(&mut c, 0, 0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, &data)), GL_INVALID_OPERATION);
    assert_eq!(err_code(sub(&mut c, 0, 0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &data)), GL_INVALID_OPERATION);
    assert_eq!(err_code(sub(&mut c, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, &data[..8])), GL_INVALID_OPERATION);
    // Valid, empty and non-empty.
    sub(&mut c, 0, 0, 0, 0, 0, GL_RGBA, GL_UNSIGNED_BYTE, &[]).unwrap();
    let before = commands(&mut c, &a).len();
    sub(&mut c, 0, 1, 2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &data).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(cmds.len(), before + 1);
    let Some(Command::CopyBufferToTexture { dst, size, .. }) = cmds.last() else { panic!("no upload") };
    assert_eq!((dst.origin.x, dst.origin.y, dst.origin.z), (1, 2, 0));
    assert_eq!((size.width, size.height), (2, 1));
}

#[test]
fn array_and_cube_uploads_address_layers() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D_ARRAY);
    c.tex_storage(3, TexRef::Bound(GL_TEXTURE_2D_ARRAY), 1, GL_RGBA8, 4, 4, 3).unwrap();
    let data = vec![1u8; 4 * 4 * 4 * 2];
    let up = |c: &mut Context, z| {
        c.tex_sub_image(3, TexRef::Bound(GL_TEXTURE_2D_ARRAY), 0, (0, 0, z), (4, 4, 2), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data))
    };
    up(&mut c, 1).unwrap();
    let cmds = commands(&mut c, &a);
    let Some(Command::CopyBufferToTexture { dst, size, .. }) = upload_copies(&cmds).last().cloned() else { panic!("no upload") };
    assert_eq!(dst.origin.z, 1);
    assert_eq!(size.depth_or_array_layers, 2);
    assert_eq!(err_code(up(&mut c, 2)), GL_INVALID_VALUE);

    // A cube map: faces are layers of a 6-layer GPU texture.
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_CUBE_MAP);
    let face = vec![9u8; 2 * 2 * 4];
    for f in 0..6 {
        c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&face)).unwrap();
    }
    assert_eq!(textures_of(&a).len(), 1);
    assert_eq!(textures_of(&a)[0].1.size.depth_or_array_layers, 6);
    let cmds = commands(&mut c, &a);
    let zs: Vec<u32> = upload_copies(&cmds)
        .iter()
        .map(|c| if let Command::CopyBufferToTexture { dst, .. } = c { dst.origin.z } else { 99 })
        .collect();
    assert_eq!(zs, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(level_param(&mut c, GL_TEXTURE_CUBE_MAP_POSITIVE_X + 3, 0, GL_TEXTURE_WIDTH), 2);
}

#[test]
fn dsa_cube_uploads_address_faces_as_layers() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_CUBE_MAP, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 2, 2, 1).unwrap();
    let data: Vec<u8> = (0..32).collect();
    c.tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 2), (2, 2, 2), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    let cmds = commands(&mut c, &a);
    let copies = upload_copies(&cmds);
    assert_eq!(copies.len(), 2);
    let Command::CopyBufferToTexture { dst, src, .. } = &copies[1] else { unreachable!() };
    assert_eq!(dst.origin.z, 3);
    // The second image starts 16 bytes into the client data.
    let o = src.offset as usize;
    assert_eq!(a.submitted()[0].writes[0].data[o], 16);
    assert_eq!(err_code(c.tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 5), (2, 2, 2), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data))), GL_INVALID_VALUE);
    // 2D commands on a cube map texture are errors.
    assert_eq!(err_code(c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (2, 2, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data))), GL_INVALID_OPERATION);
}

#[test]
fn one_d_textures_are_two_d_with_height_one() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_1D);
    let d = vec![5u8; 8 * 4];
    c.tex_image(1, GL_TEXTURE_1D, 0, GL_RGBA8, 8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&d)).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!((desc.size.width, desc.size.height, desc.size.depth_or_array_layers), (8, 1, 1));
    assert_eq!(desc.dimension, TextureDimension::D2);
    assert_eq!(desc.mip_level_count, 4);

    bound(&mut c, GL_TEXTURE_1D_ARRAY);
    let d = vec![5u8; 8 * 3 * 4];
    c.tex_image(2, GL_TEXTURE_1D_ARRAY, 0, GL_RGBA8, 8, 3, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&d)).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!((desc.size.width, desc.size.height, desc.size.depth_or_array_layers), (8, 1, 3));
    let cmds = commands(&mut c, &a);
    let Some(Command::CopyBufferToTexture { size, dst, .. }) = upload_copies(&cmds).last().cloned() else { panic!("no upload") };
    assert_eq!((size.height, size.depth_or_array_layers, dst.origin.z), (1, 3, 0));
    assert_eq!(level_param(&mut c, GL_TEXTURE_1D_ARRAY, 0, GL_TEXTURE_HEIGHT), 3);
}

#[test]
fn three_d_textures_use_the_3d_dimension() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_3D);
    c.tex_image(3, GL_TEXTURE_3D, 0, GL_R8, 4, 4, 4, 0, GL_RED, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!(desc.dimension, TextureDimension::D3);
    assert_eq!(desc.size.depth_or_array_layers, 4);
    assert_eq!(desc.mip_level_count, 3);
}

#[test]
fn tex_image_without_data_zeroes_a_redefined_level() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert!(upload_copies(&commands(&mut c, &a)).is_empty());
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert_eq!(upload_copies(&commands(&mut c, &a)).len(), 1);
}

#[test]
fn zero_sized_images_only_record_the_specification() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert!(textures_of(&a).is_empty());
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 0);
    // Sub images of an empty level: empty regions are fine, others exceed it.
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (0, 0, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let r = c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None);
    assert_eq!(err_code(r), GL_INVALID_VALUE);
}

// -- immutable storage

#[test]
fn tex_storage_creates_immutable_storage() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 4, GL_RGBA32F, 8, 8, 1).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!((desc.size.width, desc.mip_level_count, desc.format), (8, 4, TextureFormat::Rgba32Float));
    let r = TexRef::Bound(GL_TEXTURE_2D);
    let q = |c: &mut Context, p| ints(&c.get_tex_parameter(r, p, ParamVariant::Iv).unwrap())[0];
    assert_eq!(q(&mut c, GL_TEXTURE_IMMUTABLE_FORMAT), 1);
    assert_eq!(q(&mut c, GL_TEXTURE_IMMUTABLE_LEVELS), 4);
    assert_eq!((level_param(&mut c, GL_TEXTURE_2D, 2, GL_TEXTURE_WIDTH), level_param(&mut c, GL_TEXTURE_2D, 3, GL_TEXTURE_HEIGHT)), (2, 1));
    // Immutable: no re-specification, no second storage.
    assert_eq!(err_code(rgba_image(&mut c, 8, 8, 0, 0)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.tex_storage(2, r, 1, GL_RGBA8, 2, 2, 1)), GL_INVALID_OPERATION);
    // The base and max level are clamped to the levels of the storage.
    c.tex_parameter(r, GL_TEXTURE_BASE_LEVEL, &[10.0], ParamVariant::I).unwrap();
    assert_eq!(q(&mut c, GL_TEXTURE_BASE_LEVEL), 3);
    c.tex_parameter(r, GL_TEXTURE_MAX_LEVEL, &[100.0], ParamVariant::I).unwrap();
    assert_eq!(q(&mut c, GL_TEXTURE_MAX_LEVEL), 3);
}

#[test]
fn tex_storage_validation() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let st = |c: &mut Context, levels, fmt, w, h| c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), levels, fmt, w, h, 1);
    assert_eq!(err_code(st(&mut c, 1, GL_RGBA, 4, 4)), GL_INVALID_ENUM);
    assert_eq!(err_code(st(&mut c, 1, 0x1234, 4, 4)), GL_INVALID_ENUM);
    assert_eq!(err_code(st(&mut c, 0, GL_RGBA8, 4, 4)), GL_INVALID_VALUE);
    assert_eq!(err_code(st(&mut c, 1, GL_RGBA8, 0, 4)), GL_INVALID_VALUE);
    assert_eq!(err_code(st(&mut c, 1, GL_RGBA8, 1 << 20, 4)), GL_INVALID_VALUE);
    assert_eq!(err_code(st(&mut c, 4, GL_RGBA8, 4, 4)), GL_INVALID_OPERATION);
    // OUT_OF_MEMORY up front for huge storage: 8192 x 8192 x 16 bytes with its mip chain exceeds 1 GiB.
    assert_eq!(err_code(st(&mut c, 14, GL_RGBA32F, 8192, 8192)), GL_OUT_OF_MEMORY);
    assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_TEXTURE_3D), 1, GL_RGBA8, 4, 4, 1)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_storage(1, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 1, 1)), GL_INVALID_ENUM);
    // Cube maps need square faces.
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_CUBE_MAP);
    assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_TEXTURE_CUBE_MAP), 1, GL_RGBA8, 4, 2, 1)), GL_INVALID_VALUE);
    // 3D depth.
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_3D);
    assert_eq!(err_code(c.tex_storage(3, TexRef::Bound(GL_TEXTURE_3D), 1, GL_DEPTH_COMPONENT24, 4, 4, 4)), GL_INVALID_OPERATION);
}

#[test]
fn dsa_storage_and_effective_target() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 2, GL_RGBA8, 4, 4, 5).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!((desc.size.depth_or_array_layers, desc.mip_level_count), (5, 2));
    // A 2D storage call on an array texture is an effective-target error; an unbound name is an invalid operation.
    let t2 = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    assert_eq!(err_code(c.tex_storage(2, TexRef::Named(t2), 1, GL_RGBA8, 4, 4, 1)), GL_INVALID_OPERATION);
    let fresh = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.tex_storage(2, TexRef::Named(fresh), 1, GL_RGBA8, 4, 4, 1)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.tex_storage(2, TexRef::Named(1234), 1, GL_RGBA8, 4, 4, 1)), GL_INVALID_OPERATION);
}

#[test]
fn array_texture_limits() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D_ARRAY);
    assert_eq!(err_code(c.tex_storage(3, TexRef::Bound(GL_TEXTURE_2D_ARRAY), 1, GL_RGBA8, 4, 4, 257)), GL_INVALID_VALUE);
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_CUBE_MAP_ARRAY);
    assert_eq!(err_code(c.tex_storage(3, TexRef::Bound(GL_TEXTURE_CUBE_MAP_ARRAY), 1, GL_RGBA8, 4, 4, 5)), GL_INVALID_VALUE);
    c.tex_storage(3, TexRef::Bound(GL_TEXTURE_CUBE_MAP_ARRAY), 1, GL_RGBA8, 4, 4, 12).unwrap();
}

#[test]
fn multisample_storage_is_native_4x_only() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D_MULTISAMPLE);
    let ms = TexRef::Bound(GL_TEXTURE_2D_MULTISAMPLE);
    c.tex_storage_multisample(2, ms, 4, GL_RGBA8, 8, 8, 1, true).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!(desc.sample_count, 4);
    assert_eq!(desc.usage & texture_usage::STORAGE_BINDING, 0);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES), 4);
    // Other counts are emulated: one single-sample array layer per sample.
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D_MULTISAMPLE);
    c.tex_storage_multisample(2, ms, 8, GL_RGBA8, 8, 8, 1, true).unwrap();
    let (_, desc) = textures_of(&a).last().unwrap().clone();
    assert_eq!((desc.sample_count, desc.size.depth_or_array_layers), (1, 8));
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES), 8);
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D_MULTISAMPLE);
    assert_eq!(err_code(c.tex_storage_multisample(2, ms, 0, GL_RGBA8, 8, 8, 1, true)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.tex_storage_multisample(2, TexRef::Bound(GL_TEXTURE_2D), 4, GL_RGBA8, 8, 8, 1, true)), GL_INVALID_ENUM);
    // Multisample textures have no sampler state.
    assert_eq!(err_code(c.tex_parameter(ms, GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I)), GL_INVALID_ENUM);
    // glTexImage2DMultisample.
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D_MULTISAMPLE);
    c.tex_image_multisample(2, GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 4, 4, 1, false).unwrap();
    assert_eq!(textures_of(&a).last().unwrap().1.sample_count, 4);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_FIXED_SAMPLE_LOCATIONS), 0);
    c.tex_image_multisample(2, GL_PROXY_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 4, 4, 1, false).unwrap();
    assert_eq!(err_code(c.tex_image_multisample(2, GL_TEXTURE_2D, 4, GL_RGBA8, 4, 4, 1, false)), GL_INVALID_ENUM);
}


#[test]
fn levels_that_do_not_fit_are_parked_and_restored() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 16, 16, 0, 1).unwrap();
    rgba_image(&mut c, 8, 8, 1, 2).unwrap();
    rgba_image(&mut c, 4, 4, 2, 3).unwrap();
    assert_eq!(textures_of(&a).len(), 1);
    // Level 1 at 10x10 rebuilds the storage (20x20 base): levels 0 and 2 move to loose textures.
    rgba_image(&mut c, 10, 10, 1, 4).unwrap();
    assert_eq!(textures_of(&a).len(), 4);
    let cmds = commands(&mut c, &a);
    assert_eq!(texture_copies(&cmds).len(), 2);
    // Sub-image updates of a loose level land in its loose texture.
    let loose = textures_of(&a)[3].0;
    let sub = vec![9u8; 4 * 4 * 4];
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 2, (0, 0, 0), (4, 4, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&sub)).unwrap();
    let cmds = commands(&mut c, &a);
    let Some(Command::CopyBufferToTexture { dst, .. }) = upload_copies(&cmds).last().cloned() else { panic!("no upload") };
    assert_eq!(dst.texture, loose);
    // Reading level 0 rebuilds the storage around it and moves its contents back.
    let before = texture_copies(&commands(&mut c, &a)).len();
    let size = c.get_tex_image_size(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE).unwrap();
    assert_eq!(size, 16 * 16 * 4);
    let mut out = vec![0u8; size];
    c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    let after = texture_copies(&commands(&mut c, &a));
    assert!(after.len() > before);
    assert!(after.iter().any(|c| matches!(c, Command::CopyTextureToTexture { src, .. } if src.texture == loose)));
}

// -- EXT_texture_storage on ES: the legacy sized formats of the extension are valid storage formats

#[test]
fn es_ext_texture_storage_accepts_the_legacy_sized_formats() {
    let (mut c, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
        a.major = 3;
        a.minor = 2;
    });
    let sized = [GL_ALPHA8, GL_LUMINANCE8, GL_LUMINANCE8_ALPHA8, 0x8816, 0x8818, 0x8819, 0x881C, 0x881E, 0x881F];
    let codes: Vec<GLenum> = sized
        .iter()
        .map(|&f| {
            bound(&mut c, GL_TEXTURE_2D);
            match c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, f, 4, 4, 1) {
                Ok(()) => GL_NO_ERROR,
                Err(e) => e.code,
            }
        })
        .collect();
    assert_eq!(codes, vec![GL_NO_ERROR; sized.len()]);
    // Unsized and integer legacy formats are not sized storage formats.
    for f in [GL_LUMINANCE, GL_ALPHA, 0x8D7E] {
        bound(&mut c, GL_TEXTURE_2D);
        assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, f, 4, 4, 1)), GL_INVALID_ENUM);
    }
}
