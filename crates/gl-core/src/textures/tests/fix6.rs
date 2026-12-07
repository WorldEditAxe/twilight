//! Tests: review fixes of the textures round (ES half-float type, unpack buffer order, cube face GPU unpacks,
//! GL_GENERATE_MIPMAP, mipmap warnings, texture views of other formats and their alias groups, realignment).

use gpu::Resource;

use super::*;

fn es_context() -> (Context, Adapter) {
    test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
        a.major = 3;
        a.minor = 2;
    })
}

/// The commands submitted since the previous call (`commands` returns everything so far).
fn fresh(c: &mut Context, a: &Adapter, seen: &mut usize) -> Vec<Command> {
    let all = commands(c, a);
    let new = all[*seen..].to_vec();
    *seen = all.len();
    new
}

fn render_passes(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count()
}

// -- item 1: GL_HALF_FLOAT_OES is validated as such, then stored as HALF_FLOAT

#[test]
fn es_half_float_oes_is_checked_before_it_is_mapped() {
    let (mut c, _) = es_context();
    bound(&mut c, GL_TEXTURE_2D);
    let data = vec![0u8; 2 * 2 * 8];
    // OES_texture_half_float: unsized formats take HALF_FLOAT_OES.
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 1, 0, GL_RGBA, es::HALF_FLOAT_OES, PixelSrc::Client(&data)).unwrap();
    // The sized RGBA16F only takes GL_HALF_FLOAT (table 8.2), so the OES type is a combination error there.
    assert_eq!(
        err_code(c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA16F, 2, 2, 1, 0, GL_RGBA, es::HALF_FLOAT_OES, PixelSrc::Client(&data))),
        GL_INVALID_OPERATION
    );
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA16F, 2, 2, 1, 0, GL_RGBA, GL_HALF_FLOAT, PixelSrc::Client(&data)).unwrap();
    // Sub-image uploads accept the OES type for a half-float level.
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (2, 2, 1), GL_RGBA, es::HALF_FLOAT_OES, PixelSrc::Client(&data)).unwrap();
}

// -- item 6: a mapped unpack buffer is reported before the level is re-specified

#[test]
fn a_mapped_unpack_buffer_leaves_the_level_untouched() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 4, 4, 0, 1).unwrap();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), 256, None, GL_STATIC_DRAW).unwrap();
    c.map_buffer(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), GL_READ_WRITE).unwrap();
    let r = c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(0));
    assert_eq!(err_code(r), GL_INVALID_OPERATION);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 4, "the level was not re-specified");
    // An empty image does not read the buffer: no error.
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(0)).unwrap();
}

// -- item 8: DSA cube face uploads from a GPU-written unpack buffer do not read it back

#[test]
fn cube_face_uploads_use_the_gpu_unpack_path() {
    let (mut c, spy) = spy_context();
    let t = c.create_textures(GL_TEXTURE_CUBE_MAP, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 2, 2, 1).unwrap();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), 64, None, GL_STATIC_DRAW).unwrap();
    c.buffer_written_by_gpu(b);
    c.tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 0), (2, 2, 2), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(0)).unwrap();
    c.submit();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "no readback of the unpack buffer");
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    let faces: Vec<u32> = upload_copies(&cmds).iter().filter_map(|c| if let Command::CopyBufferToTexture { dst, .. } = c { Some(dst.origin.z) } else { None }).collect();
    assert_eq!(faces, vec![0, 1]);
    // Face 1 reads the second image (16 bytes on).
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyBufferToBuffer { src_offset: 16, .. })));
    // Faces beyond the sixth are out of range.
    assert_eq!(err_code(c.tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 5), (2, 2, 2), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(0))), GL_INVALID_VALUE);
}

// -- item 4: GL_GENERATE_MIPMAP

#[test]
fn generate_mipmap_parameter_regenerates_after_base_level_writes() {
    let (mut c, a) = test_context_with(|a| a.profile = Profile::Compatibility);
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_GENERATE_MIPMAP, &[1.0], ParamVariant::I).unwrap();
    let mut seen = 0;
    rgba_image(&mut c, 8, 8, 0, 3).unwrap();
    assert_eq!(render_passes(&fresh(&mut c, &a, &mut seen)), 3, "levels 1..3 of an 8x8 base");
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 3, GL_TEXTURE_WIDTH), 1);
    // A sub-image of the base level regenerates again; one of another level does not.
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (2, 2, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[9u8; 16])).unwrap();
    assert_eq!(render_passes(&fresh(&mut c, &a, &mut seen)), 3);
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 1, (0, 0, 0), (2, 2, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[9u8; 16])).unwrap();
    assert_eq!(render_passes(&fresh(&mut c, &a, &mut seen)), 0);
    // Errors of the regeneration are ignored: a format that cannot be mipmapped leaves the error flag alone.
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_GENERATE_MIPMAP, &[1.0], ParamVariant::I).unwrap();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8UI, 4, 4, 1, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, PixelSrc::Client(&[0u8; 64])).unwrap();
    assert_eq!(c.get_error(), 0);
}

#[test]
fn generate_mipmap_parameter_is_ignored_without_the_flag_and_outside_compatibility() {
    let (mut c, a) = test_context_with(|a| a.profile = Profile::Compatibility);
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 8, 8, 0, 3).unwrap();
    assert_eq!(render_passes(&commands(&mut c, &a)), 0);
    let (mut core, a) = test_context();
    bound(&mut core, GL_TEXTURE_2D);
    rgba_image(&mut core, 8, 8, 0, 3).unwrap();
    assert_eq!(render_passes(&commands(&mut core, &a)), 0);
}

// -- item 7: glGenerateMipmap of a format the device cannot render to goes through a stand-in, without a warning

#[test]
fn generate_mipmap_of_a_format_with_a_stand_in_makes_no_message() {
    let (mut c, _) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 3, GL_RGBA8_SNORM, 4, 4, 1).unwrap();
    c.take_debug_messages();
    c.generate_mipmap(TexRef::Named(t)).unwrap();
    let m = c.take_debug_messages();
    assert!(m.is_empty(), "{m:?}");
    assert_eq!(c.get_error(), 0);
}

// -- item 11: views of other formats of the view class

fn rgba8_with_view(c: &mut Context, view_format: GLenum) -> (u32, u32) {
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 2, GL_RGBA8, 4, 4, 1).unwrap();
    c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (4, 4, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[7u8; 64])).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D, t, view_format, 0, 2, 0, 1).unwrap();
    (t, v)
}

/// The index of the first command after `from` satisfying `f`.
fn find_after(cmds: &[Command], from: usize, f: impl Fn(&Command) -> bool) -> Option<usize> {
    cmds.iter().enumerate().skip(from).find(|(_, c)| f(c)).map(|(i, _)| i)
}

/// An image unit of a linear format on an sRGB storage (Ogre binds the RGBA8 view of an SRGB8_ALPHA8 texture as an image) cannot
/// use the storage's own GPU texture: sRGB formats have no storage usage, so the unit gets a linear copy of its own.
#[test]
fn an_image_unit_on_srgb_storage_uses_a_storage_capable_linear_copy() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_SRGB8_ALPHA8, 4, 4, 1).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 1).unwrap();
    let root = textures_of(&a)[0].0;
    let share = c.share.clone();
    let mut tables = share.lock();
    for name in [t, v] {
        let id = c.image_alias(&mut tables, name, GL_RGBA8, TextureFormat::Rgba8Unorm, true, true).expect("a copy for the image unit");
        assert_ne!(id, root, "the sRGB texture cannot be bound as a storage texture");
        let desc = textures_of(&a).into_iter().find(|(i, _)| *i == id).expect("the copy exists").1;
        assert_eq!(desc.format, TextureFormat::Rgba8Unorm);
        assert_ne!(desc.usage & gpu::texture_usage::STORAGE_BINDING, 0);
    }
    // (One copy serves the root and its view.)
    assert_eq!(textures_of(&a).len(), 2);
}

#[test]
fn a_view_of_another_format_gets_its_own_synchronized_storage() {
    let (mut c, a) = test_context();
    let (t, v) = rgba8_with_view(&mut c, GL_RGBA8UI);
    let tex = textures_of(&a);
    assert_eq!(tex.len(), 2, "the root and the RGBA8UI copy");
    let (root, alias) = (tex[0].0, tex[1].0);
    assert_eq!((tex[1].1.format, tex[1].1.mip_level_count, tex[1].1.size.width), (TextureFormat::Rgba8Uint, 2, 4));
    // At creation the view sees the parent's data: every level goes through a staging buffer.
    let mut seen = 0;
    let cmds = fresh(&mut c, &a, &mut seen);
    let to_alias: Vec<_> = cmds.iter().filter(|c| matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == alias)).collect();
    assert_eq!(to_alias.len(), 2);
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyTextureToBuffer { src, size, .. } if src.texture == root && src.mip_level == 1 && size.width == 2)));
    // The view reads as what the parent holds, its own sync is current: a copy of the view needs no refresh.
    let u = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(u), 1, GL_RGBA8UI, 4, 4, 1).unwrap();
    let side = |n, l| (n, GL_TEXTURE_2D, l, (0, 0, 0));
    c.copy_image_sub_data(side(v, 0), side(u, 0), (4, 4, 1)).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    assert!(cmds.iter().all(|c| !matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == alias)), "{cmds:?}");
    // A write through the view makes its copy the latest ...
    c.tex_sub_image(2, TexRef::Named(v), 0, (0, 0, 0), (2, 2, 1), GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, PixelSrc::Client(&[1u8; 16])).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    let up = upload_copies(&cmds);
    assert!(matches!(up.last(), Some(Command::CopyBufferToTexture { dst, .. }) if dst.texture == alias));
    // ... and the next read of the parent refreshes the parent's copy first.
    let w = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(w), 1, GL_RGBA8, 4, 4, 1).unwrap();
    c.copy_image_sub_data(side(t, 0), side(w, 0), (4, 4, 1)).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    let refresh = find_after(&cmds, 0, |c| matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == root)).expect("parent refreshed");
    let read = find_after(&cmds, 0, |c| matches!(c, Command::CopyTextureToTexture { src, .. } if src.texture == root)).expect("copy");
    assert!(refresh < read);
    assert!(find_after(&cmds, 0, |c| matches!(c, Command::CopyTextureToBuffer { src, .. } if src.texture == alias)).unwrap() < refresh);
    // Reading the parent again needs no second refresh.
    c.copy_image_sub_data(side(t, 0), side(w, 0), (4, 4, 1)).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    assert!(cmds.iter().all(|c| !matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == root)));
    // A write to the parent (then a read through the view) goes the other way.
    c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[5u8; 4])).unwrap();
    c.copy_image_sub_data(side(v, 0), side(u, 0), (4, 4, 1)).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.texture == alias)));
}

#[test]
fn views_of_a_view_class_and_the_alias_group_follow_the_texture_lifetimes() {
    let (mut c, a) = test_context();
    let (t, v) = rgba8_with_view(&mut c, GL_RGBA8UI);
    // A second view of another class member reuses the copy of its format; a view in the root's own format shares
    // the root's GPU texture.
    let v2 = c.gen_textures(1).unwrap()[0];
    c.texture_view(v2, GL_TEXTURE_2D, t, GL_RGBA8UI, 0, 1, 0, 1).unwrap();
    let v3 = c.gen_textures(1).unwrap()[0];
    c.texture_view(v3, GL_TEXTURE_2D, v, GL_RGBA8, 1, 1, 0, 1).unwrap();
    assert_eq!(textures_of(&a).len(), 2, "one copy per format");
    let share = c.share.clone();
    {
        let tables = share.lock();
        let (rt, vt, v3t) = (tables.textures.get(t).unwrap(), tables.textures.get(v).unwrap(), tables.textures.get(v3).unwrap());
        assert_eq!(v3t.gpu, rt.gpu, "the RGBA8 view of the RGBA8UI view shares the root's texture");
        assert_ne!(vt.gpu, rt.gpu);
        assert_eq!(vt.alias.as_ref().unwrap().copies(), 2);
        assert_eq!(tables.texture_refs.users(rt.gpu.unwrap()), 4, "the root and three views");
    }
    // The storage lives until the last texture goes; then both copies are released.
    let ids: Vec<_> = textures_of(&a).iter().map(|(id, _)| *id).collect();
    c.delete_textures(&[t, v, v2]);
    c.submit();
    assert!(!a.released().iter().any(|r| matches!(r, Resource::Texture(_))));
    c.delete_textures(&[v3]);
    c.submit();
    let released: Vec<_> = a.released().iter().filter_map(|r| if let Resource::Texture(t) = r { Some(*t) } else { None }).collect();
    for id in ids {
        assert_eq!(released.iter().filter(|&&r| r == id).count(), 1, "{id:?} released once");
    }
}

#[test]
fn views_of_other_formats_validate_the_view_class() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_R32F, 4, 4, 1).unwrap();
    // R32F and RGBA8UI are both 32-bit texels (GL 4.6 table 8.21).
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8UI, 0, 1, 0, 1).unwrap();
    assert_eq!(textures_of(&a).len(), 2);
    let v2 = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.texture_view(v2, GL_TEXTURE_2D, t, GL_RGBA16UI, 0, 1, 0, 1)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.texture_view(v2, GL_TEXTURE_2D, t, GL_RG32F, 0, 1, 0, 1)), GL_INVALID_OPERATION);
    // A depth view of a color texture of the same texel size is not a view class member either.
    assert_eq!(err_code(c.texture_view(v2, GL_TEXTURE_2D, t, GL_DEPTH_COMPONENT32F, 0, 1, 0, 1)), GL_INVALID_OPERATION);
    assert_eq!(textures_of(&a).len(), 2, "failed views create no copy");
    // sRGB views stay plain WebGPU views: no copy.
    let (_, _) = rgba8_with_view(&mut c, GL_SRGB8_ALPHA8);
    assert_eq!(textures_of(&a).len(), 3);
}

#[test]
fn array_and_3d_views_copy_every_layer_of_the_storage() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 1, GL_R32F, 4, 4, 3).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D_ARRAY, t, GL_R32UI, 0, 1, 1, 2).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyTextureToBuffer { size, .. } if size.depth_or_array_layers == 3)));
    // Uploads through the view land in the copy, shifted by the view's first layer.
    c.tex_sub_image(3, TexRef::Named(v), 0, (0, 0, 0), (4, 4, 1), GL_RED_INTEGER, GL_UNSIGNED_INT, PixelSrc::Client(&[0u8; 64])).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(matches!(upload_copies(&cmds).last(), Some(Command::CopyBufferToTexture { dst, .. }) if dst.origin.z == 1 && dst.texture == textures_of(&a)[1].0));
}

// -- items 5 / 23: realign_base_level

#[test]
fn realigning_the_base_level_restores_a_parked_level() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 8, 8, 0, 1).unwrap();
    rgba_image(&mut c, 4, 4, 1, 2).unwrap();
    // Re-specifying level 0 smaller leaves level 1 inconsistent: it is parked in a loose texture.
    rgba_image(&mut c, 4, 4, 0, 3).unwrap();
    let parked = c.with_texture(TexRef::Bound(GL_TEXTURE_2D), "t", |_, t| Ok(t.loose_levels.keys().copied().collect::<Vec<_>>())).unwrap();
    assert_eq!(parked, vec![1]);
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_BASE_LEVEL, &[1.0], ParamVariant::I).unwrap();
    let left = c
        .with_texture(TexRef::Bound(GL_TEXTURE_2D), "t", |ctx, t| {
            ctx.realign_base_level(t);
            Ok(t.loose_levels.keys().copied().collect::<Vec<_>>())
        })
        .unwrap();
    // The storage was rebuilt around the base level: now level 0 does not fit and is the one kept apart.
    assert_eq!(left, vec![0]);
}

#[test]
fn texture_view_layer_checks_use_the_clamped_counts() {
    // GL 4.6 8.18: the cube map (array) layer counts are checked after clamping; empty ranges are INVALID_OPERATION.
    let (mut c, _) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 1, GL_RGBA8, 4, 4, 6).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_2D_ARRAY, t, GL_RGBA8, 0, 0, 0, 1)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_2D_ARRAY, t, GL_RGBA8, 0, 1, 0, 0)), GL_INVALID_OPERATION);
    c.texture_view(v, GL_TEXTURE_CUBE_MAP, t, GL_RGBA8, 0, 1, 0, 100).unwrap();
    let w = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.texture_view(w, GL_TEXTURE_CUBE_MAP, t, GL_RGBA8, 0, 1, 1, 6)), GL_INVALID_VALUE);
}
