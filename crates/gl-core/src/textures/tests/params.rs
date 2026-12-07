//! Tests: params.

use super::*;

// -- parameters

#[test]
fn parameter_round_trips_and_errors() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let r = TexRef::Bound(GL_TEXTURE_2D);
    let set = |c: &mut Context, p, v: f64| c.tex_parameter(r, p, &[v], ParamVariant::I);
    let get = |c: &mut Context, p| ints(&c.get_tex_parameter(r, p, ParamVariant::Iv).unwrap());
    // Defaults.
    assert_eq!(get(&mut c, GL_TEXTURE_MIN_FILTER), vec![GL_NEAREST_MIPMAP_LINEAR as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_MAG_FILTER), vec![GL_LINEAR as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_WRAP_S), vec![GL_REPEAT as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_MAX_LEVEL), vec![1000]);
    assert_eq!(get(&mut c, GL_TEXTURE_COMPARE_FUNC), vec![GL_LEQUAL as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_SWIZZLE_RGBA), vec![GL_RED as i64, GL_GREEN as i64, GL_BLUE as i64, GL_ALPHA as i64]);
    assert_eq!(get(&mut c, GL_DEPTH_STENCIL_TEXTURE_MODE), vec![GL_DEPTH_COMPONENT as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_TARGET), vec![GL_TEXTURE_2D as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_IMMUTABLE_FORMAT), vec![0]);
    assert_eq!(get(&mut c, GL_IMAGE_FORMAT_COMPATIBILITY_TYPE), vec![GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE as i64]);
    // Set and read back.
    set(&mut c, GL_TEXTURE_MIN_FILTER, GL_LINEAR as f64).unwrap();
    set(&mut c, GL_TEXTURE_WRAP_T, GL_MIRRORED_REPEAT as f64).unwrap();
    set(&mut c, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE as f64).unwrap();
    set(&mut c, GL_TEXTURE_BASE_LEVEL, 2.0).unwrap();
    set(&mut c, GL_TEXTURE_SWIZZLE_G, GL_ONE as f64).unwrap();
    assert_eq!(get(&mut c, GL_TEXTURE_MIN_FILTER), vec![GL_LINEAR as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_WRAP_T), vec![GL_MIRRORED_REPEAT as i64]);
    assert_eq!(get(&mut c, GL_TEXTURE_BASE_LEVEL), vec![2]);
    assert_eq!(get(&mut c, GL_TEXTURE_SWIZZLE_G), vec![GL_ONE as i64]);
    // Float parameters read back as floats.
    c.tex_parameter(r, GL_TEXTURE_MIN_LOD, &[-2.5], ParamVariant::F).unwrap();
    c.tex_parameter(r, GL_TEXTURE_LOD_BIAS, &[0.5], ParamVariant::F).unwrap();
    assert_eq!(c.get_tex_parameter(r, GL_TEXTURE_MIN_LOD, ParamVariant::Fv).unwrap().as_slice(), &[Value::Float(-2.5)]);
    assert_eq!(c.get_tex_parameter(r, GL_TEXTURE_LOD_BIAS, ParamVariant::Fv).unwrap().as_slice(), &[Value::Float(0.5)]);
    // Integer parameters set from floats are rounded.
    c.tex_parameter(r, GL_TEXTURE_BASE_LEVEL, &[1.6], ParamVariant::F).unwrap();
    assert_eq!(get(&mut c, GL_TEXTURE_BASE_LEVEL), vec![2]);
    // Errors.
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_MIN_FILTER, 0.0)), GL_INVALID_ENUM);
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_MAG_FILTER, GL_LINEAR_MIPMAP_LINEAR as f64)), GL_INVALID_ENUM);
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_WRAP_S, 5.0)), GL_INVALID_ENUM);
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_BASE_LEVEL, -1.0)), GL_INVALID_VALUE);
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_MAX_ANISOTROPY, 0.0)), GL_INVALID_VALUE);
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_SWIZZLE_R, GL_RG as f64)), GL_INVALID_ENUM);
    assert_eq!(err_code(set(&mut c, GL_TEXTURE_COMPARE_FUNC, 0.0)), GL_INVALID_ENUM);
    assert_eq!(err_code(set(&mut c, 0x1234, 0.0)), GL_INVALID_ENUM);
    assert_eq!(err_code(set(&mut c, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_RED as f64)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.get_tex_parameter(r, 0x1234, ParamVariant::Iv)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_parameter(TexRef::Bound(GL_TEXTURE_BUFFER), GL_TEXTURE_MIN_FILTER, &[1.0], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_parameter(TexRef::Bound(GL_TEXTURE_CUBE_MAP_POSITIVE_X), GL_TEXTURE_MIN_FILTER, &[1.0], ParamVariant::I)), GL_INVALID_ENUM);
}

#[test]
fn rectangle_texture_parameter_rules() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_RECTANGLE);
    let r = TexRef::Bound(GL_TEXTURE_RECTANGLE);
    assert_eq!(ints(&c.get_tex_parameter(r, GL_TEXTURE_MIN_FILTER, ParamVariant::Iv).unwrap()), vec![GL_LINEAR as i64]);
    assert_eq!(ints(&c.get_tex_parameter(r, GL_TEXTURE_WRAP_S, ParamVariant::Iv).unwrap()), vec![GL_CLAMP_TO_EDGE as i64]);
    assert_eq!(err_code(c.tex_parameter(r, GL_TEXTURE_MIN_FILTER, &[GL_LINEAR_MIPMAP_LINEAR as f64], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_parameter(r, GL_TEXTURE_WRAP_S, &[GL_REPEAT as f64], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_parameter(r, GL_TEXTURE_BASE_LEVEL, &[1.0], ParamVariant::I)), GL_INVALID_OPERATION);
}

#[test]
fn border_color_variants() {
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    let r = TexRef::Bound(GL_TEXTURE_2D);
    // Scalar variants are rejected in the core profile.
    assert_eq!(err_code(c.tex_parameter(r, GL_TEXTURE_BORDER_COLOR, &[1.0], ParamVariant::F)), GL_INVALID_ENUM);
    c.tex_parameter(r, GL_TEXTURE_BORDER_COLOR, &[0.25, 0.5, 0.75, 1.0], ParamVariant::Fv).unwrap();
    let f = c.get_tex_parameter(r, GL_TEXTURE_BORDER_COLOR, ParamVariant::Fv).unwrap();
    assert_eq!(f.as_slice(), &[Value::Float(0.25), Value::Float(0.5), Value::Float(0.75), Value::Float(1.0)]);
    // The integer query of a float color scales to the full signed range.
    assert_eq!(
        ints(&c.get_tex_parameter(r, GL_TEXTURE_BORDER_COLOR, ParamVariant::Iv).unwrap()),
        vec![536870912, 1073741824, 1610612735, 2147483647]
    );
    // Integer colors keep their values for the I* queries.
    c.tex_parameter(r, GL_TEXTURE_BORDER_COLOR, &[-5.0, 7.0, 1.0, 0.0], ParamVariant::Iiv).unwrap();
    assert_eq!(ints(&c.get_tex_parameter(r, GL_TEXTURE_BORDER_COLOR, ParamVariant::Iiv).unwrap()), vec![-5, 7, 1, 0]);
    c.tex_parameter(r, GL_TEXTURE_BORDER_COLOR, &[4294967295.0, 0.0, 0.0, 1.0], ParamVariant::Iuiv).unwrap();
    assert_eq!(ints(&c.get_tex_parameter(r, GL_TEXTURE_BORDER_COLOR, ParamVariant::Iuiv).unwrap())[0], 4294967295);
    // The compatibility profile accepts the scalar glTexParameteri form.
    let (mut cc, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    bound(&mut cc, GL_TEXTURE_2D);
    cc.tex_parameter(r, GL_TEXTURE_BORDER_COLOR, &[0.0], ParamVariant::I).unwrap();
    // The DSA scalar forms stay rejected there.
    let t = cc.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    assert_eq!(err_code(cc.tex_parameter(TexRef::Named(t), GL_TEXTURE_BORDER_COLOR, &[0.0], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(param_len(GL_TEXTURE_BORDER_COLOR), 4);
    assert_eq!(param_len(GL_TEXTURE_MIN_FILTER), 1);
}

#[test]
fn dsa_parameter_rules() {
    let (mut c, _) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_parameter(TexRef::Named(t), GL_TEXTURE_WRAP_S, &[GL_CLAMP_TO_EDGE as f64], ParamVariant::I).unwrap();
    assert_eq!(ints(&c.get_tex_parameter(TexRef::Named(t), GL_TEXTURE_WRAP_S, ParamVariant::Iv).unwrap()), vec![GL_CLAMP_TO_EDGE as i64]);
    let ms = c.create_textures(GL_TEXTURE_2D_MULTISAMPLE, 1).unwrap()[0];
    assert_eq!(err_code(c.tex_parameter(TexRef::Named(ms), GL_TEXTURE_MIN_FILTER, &[GL_NEAREST as f64], ParamVariant::I)), GL_INVALID_OPERATION);
    let buf = c.create_textures(GL_TEXTURE_BUFFER, 1).unwrap()[0];
    assert_eq!(err_code(c.tex_parameter(TexRef::Named(buf), GL_TEXTURE_MIN_FILTER, &[GL_NEAREST as f64], ParamVariant::I)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.get_tex_parameter(TexRef::Named(buf), GL_TEXTURE_MIN_FILTER, ParamVariant::Iv)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.tex_parameter(TexRef::Named(999), GL_TEXTURE_WRAP_S, &[1.0], ParamVariant::I)), GL_INVALID_OPERATION);
}

#[test]
fn default_textures_hold_state_per_target() {
    let (mut c, _) = test_context();
    // No texture bound: the default texture of the target answers and stores.
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_WRAP_S, &[GL_CLAMP_TO_EDGE as f64], ParamVariant::I).unwrap();
    assert_eq!(ints(&c.get_tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_WRAP_S, ParamVariant::Iv).unwrap()), vec![GL_CLAMP_TO_EDGE as i64]);
    assert_eq!(ints(&c.get_tex_parameter(TexRef::Bound(GL_TEXTURE_3D), GL_TEXTURE_WRAP_S, ParamVariant::Iv).unwrap()), vec![GL_REPEAT as i64]);
    // The default texture can get storage (and is released with the context).
    rgba_image(&mut c, 2, 2, 0, 0).unwrap();
    assert!(c.textures.defaults[&GL_TEXTURE_2D].gpu().is_some());
}

#[test]
fn legacy_parameters_in_the_compatibility_profile() {
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    bound(&mut c, GL_TEXTURE_2D);
    let r = TexRef::Bound(GL_TEXTURE_2D);
    c.tex_parameter(r, 0x8191, &[1.0], ParamVariant::I).unwrap();
    assert_eq!(ints(&c.get_tex_parameter(r, 0x8191, ParamVariant::Iv).unwrap()), vec![1]);
    assert_eq!(ints(&c.get_tex_parameter(r, 0x884B, ParamVariant::Iv).unwrap()), vec![0x1909]);
    c.tex_parameter(r, GL_TEXTURE_WRAP_S, &[0x2900 as f64], ParamVariant::I).unwrap();
    let (mut core, _) = test_context();
    bound(&mut core, GL_TEXTURE_2D);
    assert_eq!(err_code(core.tex_parameter(r, 0x8191, &[1.0], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(err_code(core.tex_parameter(r, GL_TEXTURE_WRAP_S, &[0x2900 as f64], ParamVariant::I)), GL_INVALID_ENUM);
}

// -- samplers

#[test]
fn sampler_objects() {
    let (mut c, _) = test_context();
    let s = c.gen_samplers(2).unwrap();
    assert!(c.is_sampler(s[0]) && c.is_sampler(s[1]) && !c.is_sampler(99));
    c.bind_sampler(3, s[0]).unwrap();
    assert_eq!(c.bound_sampler_name(3), s[0]);
    c.active_texture(GL_TEXTURE0 + 3).unwrap();
    assert_eq!(ints(&c.get(GL_SAMPLER_BINDING).unwrap()), vec![s[0] as i64]);
    assert_eq!(err_code(c.bind_sampler(96, s[0])), GL_INVALID_VALUE);
    assert_eq!(err_code(c.bind_sampler(0, 99)), GL_INVALID_OPERATION);
    c.sampler_parameter(s[0], GL_TEXTURE_WRAP_S, &[GL_MIRRORED_REPEAT as f64], ParamVariant::I).unwrap();
    c.sampler_parameter(s[0], GL_TEXTURE_BORDER_COLOR, &[1.0, 0.5, 0.25, 0.0], ParamVariant::Fv).unwrap();
    assert_eq!(ints(&c.get_sampler_parameter(s[0], GL_TEXTURE_WRAP_S, ParamVariant::Iv).unwrap()), vec![GL_MIRRORED_REPEAT as i64]);
    assert_eq!(c.get_sampler_parameter(s[0], GL_TEXTURE_BORDER_COLOR, ParamVariant::Fv).unwrap().len(), 4);
    assert_eq!(ints(&c.get_sampler_parameter(s[1], GL_TEXTURE_WRAP_S, ParamVariant::Iv).unwrap()), vec![GL_REPEAT as i64]);
    // Texture-only parameters are errors for samplers.
    assert_eq!(err_code(c.sampler_parameter(s[0], GL_TEXTURE_BASE_LEVEL, &[0.0], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.get_sampler_parameter(s[0], GL_TEXTURE_BASE_LEVEL, ParamVariant::Iv)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.sampler_parameter(99, GL_TEXTURE_WRAP_S, &[1.0], ParamVariant::I)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.sampler_parameter(s[0], GL_TEXTURE_MIN_FILTER, &[0.0], ParamVariant::I)), GL_INVALID_ENUM);
    assert_eq!(c.sampler_params(s[0]).unwrap().wrap_s, GL_MIRRORED_REPEAT);
    // glBindSamplers: invalid entries error individually.
    c.bind_samplers(0, 3, Some(&[s[1], 99, 0])).unwrap();
    assert_eq!(c.bound_sampler_name(0), s[1]);
    assert_eq!(c.get_error(), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.bind_samplers(95, 2, None)), GL_INVALID_OPERATION);
    // Deleting unbinds.
    c.delete_samplers(&[s[0]]).unwrap();
    assert_eq!(c.bound_sampler_name(3), 0);
    assert!(!c.is_sampler(s[0]));
}

#[test]
fn sampler_desc_maps_gl_state() {
    let mut p = TextureParams::new(GL_TEXTURE_2D);
    // GL's default min filter is mipmapped, mag linear.
    let d = sampler_desc_for(&p, true, false);
    assert_eq!((d.min_filter, d.mag_filter, d.mipmap_filter), (gpu::FilterMode::Nearest, gpu::FilterMode::Linear, gpu::FilterMode::Linear));
    assert_eq!((d.address_mode_u, d.compare, d.max_anisotropy), (gpu::AddressMode::Repeat, None, 1));
    assert_eq!((d.lod_min_clamp, d.lod_max_clamp), (0.0, 32.0));
    p.min_filter = GL_LINEAR_MIPMAP_LINEAR;
    p.max_anisotropy = 8.7;
    p.wrap_t = GL_MIRRORED_REPEAT;
    p.wrap_r = GL_CLAMP_TO_BORDER;
    let d = sampler_desc_for(&p, true, false);
    assert_eq!(d.max_anisotropy, 8);
    assert_eq!((d.address_mode_v, d.address_mode_w), (gpu::AddressMode::MirrorRepeat, gpu::AddressMode::ClampToEdge));
    // Unfilterable formats sample with nearest filters and no anisotropy.
    let d = sampler_desc_for(&p, false, false);
    assert_eq!(
        (d.min_filter, d.mag_filter, d.mipmap_filter, d.max_anisotropy),
        (gpu::FilterMode::Nearest, gpu::FilterMode::Nearest, gpu::FilterMode::Nearest, 1)
    );
    // Without mipmapping the LOD is clamped to the base level.
    p.min_filter = GL_LINEAR;
    let d = sampler_desc_for(&p, true, false);
    assert_eq!((d.lod_min_clamp, d.lod_max_clamp), (0.0, 0.25));
    // LOD range and comparison.
    p.min_filter = GL_NEAREST_MIPMAP_NEAREST;
    p.min_lod = 2.0;
    p.max_lod = 1.0;
    p.compare_mode = GL_COMPARE_REF_TO_TEXTURE;
    p.compare_func = GL_GREATER;
    let d = sampler_desc_for(&p, true, true);
    assert_eq!((d.lod_min_clamp, d.lod_max_clamp, d.compare), (2.0, 2.0, Some(gpu::CompareFunction::Greater)));
    // A shadow sampler without comparison mode compares `always`.
    p.compare_mode = GL_NONE;
    assert_eq!(sampler_desc_for(&p, true, true).compare, Some(gpu::CompareFunction::Always));
    // From a format: depth + REF_TO_TEXTURE gives a comparison sampler.
    let depth = crate::formats::format_info(GL_DEPTH_COMPONENT24, gpu::Features::empty()).unwrap();
    p.compare_mode = GL_COMPARE_REF_TO_TEXTURE;
    assert!(sampler_desc(&p, &depth).compare.is_some());
    let color = crate::formats::format_info(GL_RGBA8, gpu::Features::empty()).unwrap();
    assert!(sampler_desc(&p, &color).compare.is_none());
}


// -- completeness with sampler objects (GL 4.6 8.2, 8.17)

#[test]
fn sampler_completeness_uses_the_texture_levels() {
    let (mut c, _) = test_context();
    let t = bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 4, 4, 0, 1).unwrap();
    let r = TexRef::Bound(GL_TEXTURE_2D);
    c.tex_parameter(r, GL_TEXTURE_MAX_LEVEL, &[0.0], ParamVariant::I).unwrap();
    c.tex_parameter(r, GL_TEXTURE_SWIZZLE_R, &[f64::from(GL_GREEN)], ParamVariant::I).unwrap();
    let share = c.share.clone();
    let tables = share.lock();
    let tex = tables.textures.get(t).unwrap();
    // A sampler requiring mipmaps: the texture's max level 0 makes level 0 the whole chain.
    let smp = TextureParams::new(0);
    assert!(tex.is_complete_with_sampler(Some(&smp)));
    // The texture's own state (swizzle, levels) stays in force.
    let p = tex.sampling_params(Some(&smp));
    assert_eq!((p.max_level, p.swizzle[0], p.min_filter), (0, GL_GREEN, GL_NEAREST_MIPMAP_LINEAR));
}

#[test]
fn rectangle_textures_are_incomplete_with_illegal_sampler_state() {
    let (mut c, _) = test_context();
    let t = bound(&mut c, GL_TEXTURE_RECTANGLE);
    let data = [0u8; 64];
    c.tex_image(2, GL_TEXTURE_RECTANGLE, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    let share = c.share.clone();
    let tables = share.lock();
    let tex = tables.textures.get(t).unwrap();
    assert!(tex.is_complete_with_sampler(None));
    // Initial sampler state: REPEAT wrap, a mipmap min filter.
    let mut smp = TextureParams::new(0);
    assert!(!tex.is_complete_with_sampler(Some(&smp)));
    smp.wrap_s = GL_CLAMP_TO_EDGE;
    smp.wrap_t = GL_CLAMP_TO_BORDER;
    assert!(!tex.is_complete_with_sampler(Some(&smp)));
    smp.min_filter = GL_LINEAR;
    // (wrap R does not affect rectangle textures)
    assert!(tex.is_complete_with_sampler(Some(&smp)));
    smp.wrap_t = GL_MIRRORED_REPEAT;
    assert!(!tex.is_complete_with_sampler(Some(&smp)));
}

#[test]
fn integer_textures_need_nearest_filters_and_base_not_above_max() {
    let (mut c, _) = test_context();
    let t = bound(&mut c, GL_TEXTURE_2D);
    let data = [0u8; 64];
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8UI, 4, 4, 1, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    {
        let share = c.share.clone();
        let tables = share.lock();
        let tex = tables.textures.get(t).unwrap();
        let mut smp = TextureParams::new(0);
        smp.min_filter = GL_NEAREST;
        // mag LINEAR (initial): incomplete
        assert!(!tex.is_complete_with_sampler(Some(&smp)));
        smp.mag_filter = GL_NEAREST;
        assert!(tex.is_complete_with_sampler(Some(&smp)));
    }
    // A float texture whose base level is above its max level is not mipmap complete.
    let f = bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 1, 1, 0, 1).unwrap();
    let r = TexRef::Bound(GL_TEXTURE_2D);
    c.tex_parameter(r, GL_TEXTURE_MAX_LEVEL, &[0.0], ParamVariant::I).unwrap();
    c.tex_parameter(r, GL_TEXTURE_MIN_FILTER, &[f64::from(GL_NEAREST_MIPMAP_NEAREST)], ParamVariant::I).unwrap();
    let share = c.share.clone();
    let tables = share.lock();
    let tex = tables.textures.get(f).unwrap();
    assert!(tex.is_complete(&tex.params));
    let mut p = tex.params.clone();
    p.base_level = 1;
    p.max_level = 0;
    assert!(!tex.is_complete(&p));
}

#[test]
fn texture_sub_image_3d_needs_a_cube_complete_cube_map() {
    let (mut c, _) = test_context();
    let t = bound(&mut c, GL_TEXTURE_CUBE_MAP);
    let data = [0u8; 64];
    c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    let sub = |c: &mut Context| c.tex_sub_image(3, TexRef::Named(t), 0, (0, 0, 0), (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data));
    assert_eq!(err_code(sub(&mut c)), GL_INVALID_OPERATION);
    for face in 1..6 {
        c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    }
    sub(&mut c).unwrap();
}

#[test]
fn texture_priority_from_integers_is_signed_normalized() {
    // GL 4.6 8.10: glTexParameteri(v) TEXTURE_PRIORITY converts with equation 2.2, then clamps to [0, 1].
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    let t = bound(&mut c, GL_TEXTURE_2D);
    let r = TexRef::Bound(GL_TEXTURE_2D);
    let priority = |c: &Context| c.share.lock().textures.get(t).unwrap().params.priority;
    c.tex_parameter(r, 0x8066, &[1_073_741_824.0], ParamVariant::I).unwrap();
    assert!((priority(&c).unwrap() - 0.5).abs() < 1e-6);
    c.tex_parameter(r, 0x8066, &[1.0], ParamVariant::Iv).unwrap();
    assert!(priority(&c).unwrap() < 1e-6);
    c.tex_parameter(r, 0x8066, &[-5.0], ParamVariant::I).unwrap();
    assert_eq!(priority(&c), Some(0.0));
    c.tex_parameter(r, 0x8066, &[0.25], ParamVariant::F).unwrap();
    assert_eq!(priority(&c), Some(0.25));
}
