//! Internal format table, lookups and `resolve_internal_format`.

use super::*;

const SIZED: &[GLenum] = &[
    GL_R8,
    GL_R8_SNORM,
    GL_R16,
    GL_R16_SNORM,
    GL_RG8,
    GL_RG8_SNORM,
    GL_RG16,
    GL_RG16_SNORM,
    GL_R3_G3_B2,
    GL_RGB4,
    GL_RGB5,
    GL_RGB565,
    GL_RGB8,
    GL_RGB8_SNORM,
    GL_RGB10,
    GL_RGB12,
    GL_RGB16,
    GL_RGB16_SNORM,
    GL_RGBA2,
    GL_RGBA4,
    GL_RGB5_A1,
    GL_RGBA8,
    GL_RGBA8_SNORM,
    GL_RGB10_A2,
    GL_RGB10_A2UI,
    GL_RGBA12,
    GL_RGBA16,
    GL_RGBA16_SNORM,
    GL_SRGB8,
    GL_SRGB8_ALPHA8,
    GL_R16F,
    GL_RG16F,
    GL_RGB16F,
    GL_RGBA16F,
    GL_R32F,
    GL_RG32F,
    GL_RGB32F,
    GL_RGBA32F,
    GL_R11F_G11F_B10F,
    GL_RGB9_E5,
    GL_R8I,
    GL_R8UI,
    GL_R16I,
    GL_R16UI,
    GL_R32I,
    GL_R32UI,
    GL_RG8I,
    GL_RG8UI,
    GL_RG16I,
    GL_RG16UI,
    GL_RG32I,
    GL_RG32UI,
    GL_RGB8I,
    GL_RGB8UI,
    GL_RGB16I,
    GL_RGB16UI,
    GL_RGB32I,
    GL_RGB32UI,
    GL_RGBA8I,
    GL_RGBA8UI,
    GL_RGBA16I,
    GL_RGBA16UI,
    GL_RGBA32I,
    GL_RGBA32UI,
    GL_DEPTH_COMPONENT16,
    GL_DEPTH_COMPONENT24,
    GL_DEPTH_COMPONENT32,
    GL_DEPTH_COMPONENT32F,
    GL_DEPTH24_STENCIL8,
    GL_DEPTH32F_STENCIL8,
    GL_STENCIL_INDEX1,
    GL_STENCIL_INDEX4,
    GL_STENCIL_INDEX8,
    GL_STENCIL_INDEX16,
];
// table

#[test]
fn table_covers_every_sized_format() {
    for &f in SIZED {
        let i = info(f);
        assert_eq!(i.internal, f);
        assert!(i.bytes_per_texel > 0, "{f:#x}");
        assert_eq!(i.bytes_per_texel, T::bytes_per_texel(i.gpu), "{f:#x}");
        assert!((1..=4).contains(&i.components));
        assert_eq!(known_internal_formats().iter().filter(|k| **k == f).count(), 1);
    }
    assert!(known_internal_formats().len() >= SIZED.len());
    // the table also holds the block-compressed formats (see `compressed.rs` tests)
    assert!(known_internal_formats().iter().any(|f| info(*f).compressed.is_some()));
}

#[test]
fn every_format_has_a_default_transfer_and_round_trips_zeros() {
    for f in known_internal_formats() {
        let i = info(f);
        let (fmt, ty) = default_transfer_format(f);
        assert!(client_pixel_size(fmt, ty) > 0, "{f:#x}");
        if i.compressed.is_some() {
            continue; // pixel conversion goes through the CPU codecs (compressed_cpu)
        }
        let n = size(3, 2, 1, fmt, ty, &PixelStore::default()) as usize;
        let src = vec![0u8; n];
        let out = up(&src, 3, 2, 1, fmt, ty, &PixelStore::default(), &i);
        assert_eq!(out.len(), 3 * 2 * i.bytes_per_texel as usize, "{f:#x}");
        // and back
        let mut dst = vec![0u8; n];
        let src_bytes = if i.depth && i.stencil { 0 } else { out.len() };
        let stencil = vec![0u8; 6];
        if i.depth && i.stencil {
            convert_readback(&out, 3 * 4, 3, 2, 1, &i, fmt, ty, &PixelStore::default(), &mut dst, Some(&stencil), false).unwrap();
        } else {
            let _ = src_bytes;
            rb(&out, 3 * i.bytes_per_texel as usize, 3, 2, 1, &i, fmt, ty, &PixelStore::default(), &mut dst);
        }
    }
}

#[test]
fn specific_mappings_and_capabilities() {
    assert_eq!(info(GL_RGB8).gpu, T::Rgba8Unorm);
    assert_eq!(info(GL_RGB8).components, 3);
    assert_eq!(info(GL_RGB32F).gpu, T::Rgba32Float);
    assert_eq!(info(GL_RGB32F).sample_type, SampleType::UnfilterableFloat);
    assert_eq!(info(GL_RGB16UI).gpu, T::Rgba16Uint);
    assert_eq!(info(GL_RGB16UI).sample_type, SampleType::Uint);
    assert_eq!(info(GL_R8I).sample_type, SampleType::Sint);
    assert_eq!(info(GL_RGB10_A2UI).gpu, T::Rgb10a2Uint);
    assert_eq!(info(GL_SRGB8).gpu, T::Rgba8UnormSrgb);
    assert!(info(GL_SRGB8).srgb);
    assert!(!info(GL_RGB9_E5).renderable);
    assert!(!info(GL_R11F_G11F_B10F).renderable);
    assert!(!info(GL_RGBA8_SNORM).renderable);
    assert_eq!(info(GL_RGBA8).storage_access, StorageAccess::WriteOnly);
    assert_eq!(info(GL_SRGB8_ALPHA8).storage_access, StorageAccess::None);
    assert_eq!(info(GL_R32F).storage_access, StorageAccess::ReadWrite);
    assert_eq!(info(GL_R32UI).storage_access, StorageAccess::ReadWrite);
    assert_eq!(info(GL_RG32F).storage_access, StorageAccess::WriteOnly);
    assert_eq!(info(GL_R8).storage_access, StorageAccess::None);
    assert!(!info(GL_R32F).blendable);
    assert!(info(GL_RGBA16F).blendable);
    assert!(!info(GL_RGBA8UI).blendable);
    assert_eq!(info(GL_R16).required_feature, Some(Feature::TextureFormatsTier1));
    assert_eq!(info(GL_DEPTH_COMPONENT16).gpu, T::Depth16Unorm);
    assert!(info(GL_DEPTH_COMPONENT16).copy_dst);
    assert_eq!(info(GL_DEPTH_COMPONENT24).gpu, T::Depth24Plus);
    assert!(!info(GL_DEPTH_COMPONENT24).copy_dst);
    assert!(!info(GL_DEPTH_COMPONENT24).copy_src);
    assert!(info(GL_DEPTH_COMPONENT32F).copy_src);
    assert!(!info(GL_DEPTH_COMPONENT32F).copy_dst);
    assert_eq!(info(GL_DEPTH_COMPONENT32F).sample_type, SampleType::Depth);
    let ds = info(GL_DEPTH24_STENCIL8);
    assert!(ds.depth && ds.stencil);
    assert_eq!((ds.components, ds.gpu), (2, T::Depth24PlusStencil8));
    assert_eq!(info(GL_DEPTH32F_STENCIL8).required_feature, Some(Feature::Depth32FloatStencil8));
    let st = info(GL_STENCIL_INDEX8);
    assert_eq!((st.gpu, st.stencil, st.depth, st.sample_type), (T::Stencil8, true, false, SampleType::Uint));
    assert!(base_format_info(0x1234).is_none());
    assert_eq!(info(0x8FBD).gpu, T::Rgba8UnormSrgb); // SR8_EXT
}

#[test]
fn feature_fallbacks_and_upgrades() {
    let none = Features::empty();
    assert_eq!(format_info(GL_RGBA16, none).unwrap().gpu, T::Rgba32Float);
    assert_eq!(format_info(GL_R16_SNORM, none).unwrap().gpu, T::R32Float);
    assert_eq!(format_info(GL_RGBA16, features(&[Feature::TextureFormatsTier1])).unwrap().gpu, T::Rgba16Unorm);
    assert_eq!(format_info(GL_DEPTH32F_STENCIL8, none).unwrap().gpu, T::Depth24PlusStencil8);
    assert_eq!(format_info(GL_DEPTH32F_STENCIL8, features(&[Feature::Depth32FloatStencil8])).unwrap().gpu, T::Depth32FloatStencil8);
    assert_eq!(format_info(GL_RGBA8, none).unwrap().gpu, T::Rgba8Unorm);
    assert!(format_info(0x1234, none).is_none());
    // upgrades
    let r = format_info(GL_R11F_G11F_B10F, none).unwrap();
    assert!(!r.renderable && gl_renderable(&r));
    assert_eq!(r.gpu, T::Rg11b10Ufloat);
    let r = format_info(GL_R11F_G11F_B10F, features(&[Feature::Rg11b10UfloatRenderable])).unwrap();
    assert!(r.renderable && r.blendable);
    assert_eq!(r.gpu, T::Rg11b10Ufloat);
    assert!(!format_info(GL_RGBA8_SNORM, none).unwrap().renderable);
    assert!(format_info(GL_RGBA8_SNORM, features(&[Feature::TextureFormatsTier1])).unwrap().renderable);
    let f = format_info(GL_RGBA32F, features(&[Feature::Float32Blendable, Feature::Float32Filterable])).unwrap();
    assert!(f.blendable);
    assert_eq!(f.sample_type, SampleType::Float);
    let f = format_info(GL_RGBA32F, none).unwrap();
    assert!(!f.blendable);
    assert_eq!(f.sample_type, SampleType::UnfilterableFloat);
    // depth float formats are untouched by the float32 features
    let d = format_info(GL_DEPTH_COMPONENT32F, features(&[Feature::Float32Blendable])).unwrap();
    assert!(!d.blendable);
}

#[test]
fn transfer_formats() {
    assert_eq!(default_transfer_format(GL_RGBA8), (GL_RGBA, GL_UNSIGNED_BYTE));
    assert_eq!(default_transfer_format(GL_R32UI), (GL_RED_INTEGER, GL_UNSIGNED_INT));
    assert_eq!(default_transfer_format(GL_RGB16I), (GL_RGB_INTEGER, GL_SHORT));
    assert_eq!(default_transfer_format(GL_DEPTH24_STENCIL8), (GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8));
    assert_eq!(default_transfer_format(GL_R11F_G11F_B10F), (GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV));
    assert_eq!(default_transfer_format(0x1234), (0, 0));
}

#[test]
fn renderability_and_multisampling() {
    assert!(gl_renderable(&info(GL_RGB9_E5)));
    assert!(gl_renderable(&info(GL_RGBA8_SNORM)) && !info(GL_RGBA8_SNORM).renderable); // through a stand-in
    assert!(gl_renderable(&info(GL_RGBA8)));
    assert_eq!(multisample_counts(&info(GL_RGBA8)), &[32, 16, 8, 4, 2]);
    assert!(multisample_counts(&info(GL_RGB9_E5)).is_empty());
    assert!(native_multisample(&info(GL_RGBA8)));
    assert!(native_multisample(&info(GL_R32F)));
    assert!(!native_multisample(&info(GL_RGBA32F)));
    assert!(!native_multisample(&info(GL_R32UI)));
    assert!(!native_multisample(&info(GL_RGBA8_SNORM)));
}

#[test]
fn integer_and_snorm_sets() {
    assert!(is_integer_client_format(GL_RGBA_INTEGER));
    assert!(!is_integer_client_format(GL_RGBA));
    assert_eq!(unsized_snorm(GL_RED_SNORM), Some(GL_R8_SNORM));
    assert_eq!(unsized_snorm(GL_RGBA), None);
    assert!(is_known_internal_format(GL_RGBA8));
    assert!(is_known_internal_format(GL_RGBA));
    assert!(is_known_internal_format(GL_COMPRESSED_SRGB_ALPHA));
    assert!(is_known_internal_format(GL_RG_SNORM));
    assert!(!is_known_internal_format(0x1234));
}

// resolve_internal_format

#[test]
fn resolve_internal_format_cases() {
    let cases: &[(GLenum, GLenum, GLenum, GLenum)] = &[
        (GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE, GL_RGBA8),
        (GL_RGBA, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_RGBA8),
        (GL_RGBA, GL_RGBA, GL_FLOAT, GL_RGBA32F),
        (GL_RGB, GL_RGB, GL_HALF_FLOAT, GL_RGB16F),
        (GL_RGB, GL_RGB, GL_UNSIGNED_BYTE, GL_RGB8),
        (GL_RED, GL_RED, GL_UNSIGNED_BYTE, GL_R8),
        (GL_RG, GL_RG, GL_FLOAT, GL_RG32F),
        (GL_RGB, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, GL_RGB565),
        (GL_SRGB_ALPHA, GL_RGBA, GL_UNSIGNED_BYTE, GL_SRGB8_ALPHA8),
        (GL_SRGB, GL_RGB, GL_UNSIGNED_BYTE, GL_SRGB8),
        (GL_COMPRESSED_RGBA, GL_RGBA, GL_UNSIGNED_BYTE, GL_RGBA8),
        (GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, GL_FLOAT, GL_DEPTH_COMPONENT32F),
        (GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, GL_DEPTH_COMPONENT16),
        (GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, GL_DEPTH_COMPONENT24),
        (GL_DEPTH_STENCIL, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, GL_DEPTH24_STENCIL8),
        (GL_DEPTH_STENCIL, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, GL_DEPTH32F_STENCIL8),
        (GL_STENCIL_INDEX, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, GL_STENCIL_INDEX8),
        (GL_RGBA8, GL_RGBA, GL_FLOAT, GL_RGBA8),
        (GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, GL_R32UI),
        (GL_RGBA, GL_RGBA, GL_UNSIGNED_INT_10F_11F_11F_REV, 0),
        (GL_RGB, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, GL_RGB9_E5),
        (GL_RED_SNORM, GL_RED, GL_BYTE, GL_R8_SNORM),
        (GL_RGBA_SNORM, GL_RGBA, GL_UNSIGNED_BYTE, GL_RGBA8_SNORM),
        // invalid
        (GL_RED_SNORM, GL_RED_INTEGER, GL_INT, 0),
        (GL_RGBA, GL_RGBA_INTEGER, GL_INT, 0),
        (GL_RGBA, GL_DEPTH_COMPONENT, GL_FLOAT, 0),
        (GL_DEPTH_COMPONENT, GL_RGBA, GL_FLOAT, 0),
        (GL_RGBA, GL_RGBA, 0x1234, 0),
        (0x1234, GL_RGBA, GL_UNSIGNED_BYTE, 0),
    ];
    for &(i, f, t, r) in cases {
        assert_eq!(resolve_internal_format(i, f, t), r, "({i:#x}, {f:#x}, {t:#x})");
    }
}

