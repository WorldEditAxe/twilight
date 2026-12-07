//! Tests: units.

use super::*;

// -- names and units

#[test]
fn names_objects_and_binding() {
    let (mut c, _) = test_context();
    let names = c.gen_textures(3).unwrap();
    assert_eq!(names, vec![1, 2, 3]);
    // Generated names are not textures until bound.
    assert!(!c.is_texture(1));
    c.bind_texture(GL_TEXTURE_2D, 1).unwrap();
    assert!(c.is_texture(1));
    assert_eq!(ints(&c.get(GL_TEXTURE_BINDING_2D).unwrap()), vec![1]);
    // A bound texture keeps its target.
    assert_eq!(err_code(c.bind_texture(GL_TEXTURE_3D, 1)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.bind_texture(GL_TEXTURE_2D, 99)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.bind_texture(GL_TEXTURE_CUBE_MAP_POSITIVE_X, 1)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.gen_textures(-1)), GL_INVALID_VALUE);
    c.bind_texture(GL_TEXTURE_2D, 0).unwrap();
    assert_eq!(ints(&c.get(GL_TEXTURE_BINDING_2D).unwrap()), vec![0]);
    c.bind_texture(GL_TEXTURE_2D, 1).unwrap();
    c.delete_textures(&[1, 0, 77]);
    assert!(!c.is_texture(1));
    assert_eq!(ints(&c.get(GL_TEXTURE_BINDING_2D).unwrap()), vec![0]);
}

#[test]
fn compatibility_profile_creates_unreserved_names() {
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    c.bind_texture(GL_TEXTURE_2D, 42).unwrap();
    assert!(c.is_texture(42));
    let (mut core, _) = test_context();
    assert_eq!(err_code(core.bind_texture(GL_TEXTURE_2D, 42)), GL_INVALID_OPERATION);
}

#[test]
fn active_texture_and_units() {
    let (mut c, _) = test_context();
    assert_eq!(ints(&c.get(GL_ACTIVE_TEXTURE).unwrap()), vec![GL_TEXTURE0 as i64]);
    c.active_texture(GL_TEXTURE0 + 5).unwrap();
    assert_eq!(ints(&c.get(GL_ACTIVE_TEXTURE).unwrap()), vec![GL_TEXTURE0 as i64 + 5]);
    assert_eq!(err_code(c.active_texture(GL_TEXTURE0 + 96)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.active_texture(GL_TEXTURE0 - 1)), GL_INVALID_ENUM);
    let t = bound(&mut c, GL_TEXTURE_2D);
    assert_eq!(c.bound_texture_name(5, GL_TEXTURE_2D), t);
    assert_eq!(c.bound_texture_name(0, GL_TEXTURE_2D), 0);
    assert_eq!(c.active_texture_unit(), 5);
    // DSA binding uses the texture's own target.
    c.bind_texture_unit(2, t).unwrap();
    assert_eq!(c.bound_texture_name(2, GL_TEXTURE_2D), t);
    c.bind_texture_unit(2, 0).unwrap();
    assert_eq!(c.bound_texture_name(2, GL_TEXTURE_2D), 0);
    assert_eq!(err_code(c.bind_texture_unit(96, t)), GL_INVALID_VALUE);
    let fresh = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.bind_texture_unit(0, fresh)), GL_INVALID_OPERATION);
}

#[test]
fn bind_textures_skips_invalid_entries_with_errors() {
    let (mut c, _) = test_context();
    let a = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    let b = c.create_textures(GL_TEXTURE_3D, 1).unwrap()[0];
    c.bind_textures(1, 4, Some(&[a, b, 0, 999])).unwrap();
    assert_eq!(c.bound_texture_name(1, GL_TEXTURE_2D), a);
    assert_eq!(c.bound_texture_name(2, GL_TEXTURE_3D), b);
    assert_eq!(c.get_error(), GL_INVALID_OPERATION);
    assert_eq!(c.get_error(), GL_NO_ERROR);
    assert_eq!(err_code(c.bind_textures(90, 10, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.bind_textures(0, -1, None)), GL_INVALID_VALUE);
    c.bind_textures(1, 2, None).unwrap();
    assert_eq!(c.bound_texture_name(1, GL_TEXTURE_2D), 0);
}

#[test]
fn create_textures_validates_the_target() {
    let (mut c, _) = test_context();
    assert_eq!(err_code(c.create_textures(GL_TEXTURE_CUBE_MAP_POSITIVE_X, 1)), GL_INVALID_ENUM);
    let t = c.create_textures(GL_TEXTURE_CUBE_MAP, 2).unwrap();
    assert!(c.is_texture(t[0]) && c.is_texture(t[1]));
}

#[test]
fn texture_limits_are_answered() {
    let (mut c, _) = test_context();
    assert_eq!(ints(&c.get(GL_MAX_3D_TEXTURE_SIZE).unwrap()), vec![2048]);
    assert_eq!(ints(&c.get(GL_MAX_ARRAY_TEXTURE_LAYERS).unwrap()), vec![256]);
    assert_eq!(ints(&c.get(GL_MAX_CUBE_MAP_TEXTURE_SIZE).unwrap()), vec![8192]);
    assert_eq!(ints(&c.get(GL_MAX_TEXTURE_IMAGE_UNITS).unwrap()), vec![16]);
    assert_eq!(ints(&c.get(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS).unwrap()), vec![96]);
    assert_eq!(ints(&c.get(GL_MAX_RECTANGLE_TEXTURE_SIZE).unwrap()), vec![8192]);
    // (Texels of 16 bytes in a buffer of the device's 256 MiB, with the 16 bytes past each store: the power of two below 2^24.)
    assert_eq!(ints(&c.get(GL_MAX_TEXTURE_BUFFER_SIZE).unwrap()), vec![1 << 23]);
    assert_eq!(c.get(GL_MAX_TEXTURE_MAX_ANISOTROPY).unwrap().as_slice(), &[Value::Float(16.0)]);
    assert_eq!(ints(&c.get(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT).unwrap()), vec![256]);
    assert_eq!(ints(&c.get(GL_MAX_IMAGE_UNITS).unwrap()), vec![8]);
    assert_eq!(ints(&c.get(GL_SAMPLER_BINDING).unwrap()), vec![0]);
}

// -- views, buffer textures, image units

#[test]
fn texture_views_share_storage() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 3, GL_RGBA8, 8, 8, 4).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 1, 1, 2, 1).unwrap();
    assert_eq!(textures_of(&a).len(), 1);
    let q = |c: &mut Context, p| ints(&c.get_tex_parameter(TexRef::Named(v), p, ParamVariant::Iv).unwrap())[0];
    assert_eq!(q(&mut c, GL_TEXTURE_VIEW_MIN_LEVEL), 1);
    assert_eq!(q(&mut c, GL_TEXTURE_VIEW_MIN_LAYER), 2);
    assert_eq!(q(&mut c, GL_TEXTURE_VIEW_NUM_LAYERS), 1);
    assert_eq!(q(&mut c, GL_TEXTURE_TARGET), GL_TEXTURE_2D as i64);
    let w = ints(&c.get_tex_level_parameter(TexRef::Named(v), 0, GL_TEXTURE_WIDTH).unwrap())[0];
    assert_eq!(w, 4);
    // Uploads through the view land in the parent's level / layer.
    c.tex_sub_image(2, TexRef::Named(v), 0, (0, 0, 0), (4, 4, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[0u8; 64])).unwrap();
    let cmds = commands(&mut c, &a);
    let Some(Command::CopyBufferToTexture { dst, .. }) = upload_copies(&cmds).last().cloned() else { panic!("no upload") };
    assert_eq!((dst.mip_level, dst.origin.z), (1, 2));
    // Deleting the parent keeps the storage until the view goes.
    c.delete_textures(&[t]);
    c.submit();
    assert!(!a.released().iter().any(|r| matches!(r, gpu::Resource::Texture(_))));
    c.delete_textures(&[v]);
    c.submit();
    assert!(a.released().iter().any(|r| matches!(r, gpu::Resource::Texture(_))));
    // Errors.
    let (mut c, _) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    let v = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 1)), GL_INVALID_OPERATION);
    c.tex_storage(2, TexRef::Named(t), 2, GL_RGBA8, 8, 8, 1).unwrap();
    assert_eq!(err_code(c.texture_view(0, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 1)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 5, 1, 0, 1)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_3D, t, GL_RGBA8, 0, 1, 0, 1)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA32F, 0, 1, 0, 1)), GL_INVALID_OPERATION);
    c.texture_view(v, GL_TEXTURE_2D, t, GL_SRGB8_ALPHA8, 0, 2, 0, 1).unwrap();
    assert_eq!(err_code(c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 1)), GL_INVALID_OPERATION);
}

#[test]
fn buffer_textures_record_their_buffer() {
    let (mut c, _) = test_context();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_ARRAY_BUFFER), 4096, None, GL_STATIC_DRAW).unwrap();
    bound(&mut c, GL_TEXTURE_BUFFER);
    let bt = TexRef::Bound(GL_TEXTURE_BUFFER);
    c.tex_buffer(bt, GL_RGBA8, b, None).unwrap();
    let q = |c: &mut Context, p| level_param(c, GL_TEXTURE_BUFFER, 0, p);
    assert_eq!(q(&mut c, GL_TEXTURE_WIDTH), 1024);
    assert_eq!(q(&mut c, GL_TEXTURE_BUFFER_DATA_STORE_BINDING), b as i64);
    assert_eq!(q(&mut c, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA8 as i64);
    c.tex_buffer(bt, GL_R8, b, Some((256, 512))).unwrap();
    assert_eq!((q(&mut c, GL_TEXTURE_WIDTH), q(&mut c, GL_TEXTURE_BUFFER_OFFSET), q(&mut c, GL_TEXTURE_BUFFER_SIZE)), (512, 256, 512));
    assert_eq!(err_code(c.tex_buffer(bt, GL_R8, b, Some((100, 512)))), GL_INVALID_VALUE);
    assert_eq!(err_code(c.tex_buffer(bt, GL_R8, b, Some((0, 8192)))), GL_INVALID_VALUE);
    assert_eq!(err_code(c.tex_buffer(bt, GL_RGB8, b, None)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_buffer(bt, GL_R8, 99, None)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.tex_buffer(TexRef::Bound(GL_TEXTURE_2D), GL_R8, b, None)), GL_INVALID_ENUM);
    c.tex_buffer(bt, GL_R8, 0, None).unwrap();
    assert_eq!(q(&mut c, GL_TEXTURE_WIDTH), 0);
    let t2 = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    assert_eq!(err_code(c.tex_buffer(TexRef::Named(t2), GL_R8, b, None)), GL_INVALID_OPERATION);
}

#[test]
fn image_units_store_their_state() {
    let (mut c, _) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 4, 4, 1).unwrap();
    c.bind_image_texture(1, t, 0, false, 2, GL_READ_WRITE, GL_RGBA8).unwrap();
    let get = |c: &mut Context, p| ints(&c.get_indexed(p, 1).unwrap())[0];
    assert_eq!(get(&mut c, GL_IMAGE_BINDING_NAME), t as i64);
    assert_eq!(get(&mut c, GL_IMAGE_BINDING_LAYER), 2);
    assert_eq!(get(&mut c, GL_IMAGE_BINDING_ACCESS), GL_READ_WRITE as i64);
    assert_eq!(get(&mut c, GL_IMAGE_BINDING_FORMAT), GL_RGBA8 as i64);
    assert_eq!(err_code(c.bind_image_texture(8, t, 0, false, 0, GL_READ_ONLY, GL_RGBA8)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.bind_image_texture(0, t, 0, false, 0, 0x1234, GL_RGBA8)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.bind_image_texture(0, t, 0, false, 0, GL_READ_ONLY, GL_RGB8)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.bind_image_texture(0, 99, 0, false, 0, GL_READ_ONLY, GL_RGBA8)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.get_indexed(GL_IMAGE_BINDING_NAME, 8)), GL_INVALID_VALUE);
    c.bind_image_textures(2, 2, Some(&[t, 0])).unwrap();
    assert_eq!(ints(&c.get_indexed(GL_IMAGE_BINDING_NAME, 2).unwrap()), vec![t as i64]);
    // Deleting the texture resets its image units.
    c.delete_textures(&[t]);
    assert_eq!(get(&mut c, GL_IMAGE_BINDING_NAME), 0);
}

// -- helpers for other subsystems

#[test]
fn attachment_views_and_extents() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 3, GL_RGBA8, 8, 4, 3).unwrap();
    let adapter = c.adapter().clone();
    let (extent, v1, v2, layered) = c
        .with_texture(TexRef::Named(t), "test", |_, tex| {
            let e = tex.level_extent(1);
            let (v1, f, w, h) = tex.attachment_view(adapter.as_ref(), 1, Some(2)).unwrap();
            assert_eq!((f, w, h), (TextureFormat::Rgba8Unorm, 4, 2));
            // Views are cached.
            let (v1b, ..) = tex.attachment_view(adapter.as_ref(), 1, Some(2)).unwrap();
            assert_eq!(v1, v1b);
            let (v2, ..) = tex.attachment_view(adapter.as_ref(), 0, Some(0)).unwrap();
            let (l, ..) = tex.attachment_view(adapter.as_ref(), 0, None).unwrap();
            assert!(tex.level_extent(3).is_none());
            assert_eq!((tex.gpu_level(1), tex.gpu_layer(2)), (1, 2));
            let before = tex.version();
            tex.touch();
            assert_eq!(tex.version(), before + 1);
            Ok((e, v1, v2, l))
        })
        .unwrap();
    assert_eq!(extent, Some((4, 2, 3)));
    assert_ne!(v1, v2);
    let views = a.created_views();
    let d = &views.iter().find(|(id, ..)| *id == layered).unwrap().2;
    assert_eq!((d.dimension, d.array_layer_count), (Some(gpu::ViewDimension::D2Array), Some(3)));
    let d1 = &views.iter().find(|(id, ..)| *id == v1).unwrap().2;
    assert_eq!((d1.dimension, d1.base_mip_level, d1.base_array_layer), (Some(gpu::ViewDimension::D2), 1, 2));
}

#[test]
fn deleting_and_dropping_release_gpu_objects_after_submit() {
    let (mut c, a) = test_context();
    let t = bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    let id = textures_of(&a)[0].0;
    c.delete_textures(&[t]);
    c.submit();
    assert!(a.released().contains(&gpu::Resource::Texture(id)));
    // The last context of a share group releases its textures when dropped.
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    let id = textures_of(&a)[0].0;
    drop(c);
    assert!(a.released().contains(&gpu::Resource::Texture(id)));
}

#[test]
fn deleting_a_texture_releases_its_image_mirrors() {
    // Texture names are not reused: a buffer-backed image mirror of a deleted texture would otherwise live as long as the
    // context (a GPU memory leak that ran a KHR-GL46 group out of device memory).
    let (mut c, a) = test_context();
    let t = bound(&mut c, GL_TEXTURE_2D);
    let u = bound(&mut c, GL_TEXTURE_2D);
    let mirror = |b| crate::draw::images::ImageMirror { buffer: gpu::BufferId(b), uid: 0, generation: 0, more: [None; 7], chunk: 0 };
    c.draw.image_mirrors.insert((t, "0".into()), mirror(9001));
    c.draw.image_mirrors.insert((u, "0".into()), mirror(9002));
    c.delete_textures(&[t]);
    c.submit();
    assert!(a.released().contains(&gpu::Resource::Buffer(gpu::BufferId(9001))));
    assert!(!a.released().contains(&gpu::Resource::Buffer(gpu::BufferId(9002))));
    assert_eq!(c.draw.image_mirrors.keys().map(|k| k.0).collect::<Vec<_>>(), vec![u]);
}

#[test]
fn an_image_mirror_is_served_only_for_the_texture_object_it_was_made_for() {
    // A compatibility context binds a deleted name again: another texture object under the same name. The mirror another
    // context of the share group made for the old object must not be served for it (its texels are the old object's).
    let (mut c, a) = test_context_with(|a| a.profile = Profile::Compatibility);
    let mut d = Context::new(a.clone(), &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, Some(c.share_group().clone()));
    c.bind_texture(GL_TEXTURE_2D, 42).unwrap();
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    let key = (42, "0:0".to_string());
    let (uid, generation) = {
        let share = d.share_ref();
        let t = share.lock();
        let x = t.textures.get(42).unwrap();
        (x.uid, x.generation)
    };
    d.draw.image_mirrors.insert(key.clone(), crate::draw::images::ImageMirror { buffer: gpu::BufferId(9101), uid, generation, more: [None; 7], chunk: 0 });
    {
        let share = d.share_ref();
        assert_eq!(d.served_mirror(&share.lock(), &key).map(|m| m.buffer), Some(gpu::BufferId(9101)));
    }
    c.delete_textures(&[42]);
    c.bind_texture(GL_TEXTURE_2D, 42).unwrap();
    rgba_image(&mut c, 4, 4, 0, 0).unwrap();
    let share = d.share_ref();
    let t = share.lock();
    assert_eq!(t.textures.get(42).unwrap().generation, generation, "the same generation count: only the identity tells them apart");
    assert!(d.served_mirror(&t, &key).is_none());
}

#[test]
fn an_image_pool_is_served_only_for_the_program_object_it_was_made_for() {
    let (mut c, _) = test_context();
    let p = c.create_program();
    let uid = c.share_ref().lock().program_opt(p).unwrap().uid;
    c.draw.image_pools.insert((p, 0), crate::draw::images::ImagePool { buffer: gpu::BufferId(9201), size: 256, uid });
    c.draw.image_pools.insert((p, 1), crate::draw::images::ImagePool { buffer: gpu::BufferId(9202), size: 256, uid: uid + 1 });
    let share = c.share_ref();
    let t = share.lock();
    assert_eq!(c.served_pool(&t, p, 0).map(|x| x.buffer), Some(gpu::BufferId(9201)));
    assert!(c.served_pool(&t, p, 1).is_none());
}

#[test]
fn shared_textures_are_visible_to_other_contexts() {
    let (mut c, a) = test_context();
    let t = bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 2, 0, 0).unwrap();
    let id = textures_of(&a)[0].0;
    let mut d = Context::new(a.clone(), &ContextAttribs::default(), Some(c.share_group().clone()));
    assert!(d.is_texture(t));
    d.bind_texture(GL_TEXTURE_2D, t).unwrap();
    assert_eq!(level_param(&mut d, GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 2);
    // Dropping one context keeps the shared texture alive.
    drop(c);
    assert!(d.is_texture(t));
    assert!(!a.released().contains(&gpu::Resource::Texture(id)));
}

#[test]
fn es_texture_image_combinations() {
    let (mut c, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    bound(&mut c, GL_TEXTURE_2D);
    let d = [0u8; 64];
    let ok = |c: &mut Context, ifmt, fmt, ty| c.tex_image(2, GL_TEXTURE_2D, 0, ifmt, 2, 2, 1, 0, fmt, ty, PixelSrc::Client(&d));
    ok(&mut c, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE).unwrap();
    ok(&mut c, GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE).unwrap();
    assert_eq!(err_code(ok(&mut c, GL_RGBA8, GL_RGBA, GL_FLOAT)), GL_INVALID_OPERATION);
    assert_eq!(err_code(ok(&mut c, 0x1234, GL_RGBA, GL_UNSIGNED_BYTE)), GL_INVALID_VALUE);
    assert_eq!(err_code(ok(&mut c, GL_RGBA8, 0x1234, GL_UNSIGNED_BYTE)), GL_INVALID_ENUM);
    let (mut c, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(err_code(c.tex_image(1, GL_TEXTURE_1D, 0, GL_RGBA8, 2, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_ENUM);
    // The default texture cannot get immutable storage in ES.
    assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 2, 2, 1)), GL_INVALID_OPERATION);
}

#[test]
fn component_size_queries() {
    let t = GL_TEXTURE_2D;
    let (mut c, _) = test_context();
    bound(&mut c, t);
    c.tex_storage(2, TexRef::Bound(t), 1, GL_RGB10_A2, 2, 2, 1).unwrap();
    let sizes = [GL_TEXTURE_RED_SIZE, GL_TEXTURE_GREEN_SIZE, GL_TEXTURE_BLUE_SIZE, GL_TEXTURE_ALPHA_SIZE].map(|p| level_param(&mut c, t, 0, p));
    assert_eq!(sizes, [10, 10, 10, 2]);
    let (mut c, _) = test_context();
    bound(&mut c, t);
    c.tex_storage(2, TexRef::Bound(t), 1, GL_DEPTH24_STENCIL8, 2, 2, 1).unwrap();
    let sizes = [GL_TEXTURE_DEPTH_SIZE, GL_TEXTURE_STENCIL_SIZE, GL_TEXTURE_RED_SIZE].map(|p| level_param(&mut c, t, 0, p));
    assert_eq!(sizes, [24, 8, 0]);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_DEPTH_TYPE), GL_UNSIGNED_NORMALIZED as i64);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_RED_TYPE), GL_NONE as i64);
    let (mut c, _) = test_context();
    bound(&mut c, t);
    c.tex_storage(2, TexRef::Bound(t), 1, GL_R32I, 2, 2, 1).unwrap();
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_RED_SIZE), 32);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_RED_TYPE), GL_INT as i64);
    assert_eq!(level_param(&mut c, t, 0, GL_TEXTURE_GREEN_TYPE), GL_NONE as i64);
}

#[test]
fn texture_and_sampler_bindings_are_indexed_by_unit() {
    let (mut c, _) = test_context();
    let t = bound(&mut c, GL_TEXTURE_2D);
    c.active_texture(GL_TEXTURE0 + 3).unwrap();
    let u = bound(&mut c, GL_TEXTURE_3D);
    let get = |c: &mut Context, p, i| ints(&c.get_indexed(p, i).unwrap())[0];
    assert_eq!(get(&mut c, GL_TEXTURE_BINDING_2D, 0), t as i64);
    assert_eq!(get(&mut c, GL_TEXTURE_BINDING_2D, 3), 0);
    assert_eq!(get(&mut c, GL_TEXTURE_BINDING_3D, 3), u as i64);
    assert_eq!(get(&mut c, GL_SAMPLER_BINDING, 3), 0);
    assert_eq!(err_code(c.get_indexed(GL_TEXTURE_BINDING_2D, MAX_TEXTURE_UNITS as u32)), GL_INVALID_VALUE);
}

#[test]
fn image_units_start_with_r8_on_desktop_and_r32ui_on_es() {
    let (mut c, _) = test_context();
    assert_eq!(ints(&c.get_indexed(GL_IMAGE_BINDING_FORMAT, 0).unwrap()), vec![GL_R8 as i64]);
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 4, 4, 1).unwrap();
    c.bind_image_texture(1, t, 0, false, 0, GL_READ_WRITE, GL_RGBA8UI).unwrap();
    c.delete_textures(&[t]);
    // Deleting the texture resets the unit to its initial state.
    assert_eq!(ints(&c.get_indexed(GL_IMAGE_BINDING_FORMAT, 1).unwrap()), vec![GL_R8 as i64]);
    assert_eq!(ints(&c.get_indexed(GL_IMAGE_BINDING_NAME, 1).unwrap()), vec![0]);
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(ints(&es.get_indexed(GL_IMAGE_BINDING_FORMAT, 0).unwrap()), vec![GL_R32UI as i64]);
}

#[test]
fn shared_storage_is_counted_not_scanned() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_ARRAY, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 3, GL_RGBA8, 8, 8, 4).unwrap();
    let vs = c.gen_textures(2).unwrap();
    for &v in &vs {
        c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 1).unwrap();
    }
    let gpu_id = textures_of(&a)[0].0;
    let users = |c: &Context| c.share.lock().texture_refs.users(gpu_id);
    assert_eq!(users(&c), 3, "the owner and two views");
    let released = |a: &gpu::testing::NullAdapter| a.released().iter().any(|r| *r == gpu::Resource::Texture(gpu_id));
    // A view first, then the owner: the storage lives until the last user goes.
    c.delete_textures(&[vs[0]]);
    c.delete_textures(&[t]);
    c.submit();
    assert!(!released(&a));
    assert_eq!(users(&c), 1);
    c.delete_textures(&[vs[1]]);
    c.submit();
    assert!(released(&a));
    // Deleting an unrelated texture does not touch the counts.
    let (mut c, a) = test_context();
    let u = bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 2, 2, 0, 0).unwrap();
    let id = textures_of(&a)[0].0;
    c.delete_textures(&[u]);
    c.submit();
    assert!(a.released().contains(&gpu::Resource::Texture(id)));
    assert_eq!(c.share.lock().texture_refs.users(id), 1);
}
