//! Legacy formats and view classes.

use super::*;

// legacy formats

#[test]
fn legacy_formats_map_to_plain_storage() {
    let none = Features::empty();
    let a8 = legacy_format_info(GL_ALPHA8, none, None).unwrap();
    assert_eq!((a8.internal, a8.gpu, a8.base, a8.components), (GL_ALPHA8, T::Rgba8Unorm, GL_ALPHA, 4));
    assert_eq!(a8.legacy.unwrap().source, &[4, 4, 4, 3]);
    let l8 = legacy_format_info(GL_LUMINANCE8, none, None).unwrap();
    assert_eq!((l8.gpu, l8.components), (T::R8Unorm, 1));
    let la16 = legacy_format_info(GL_LUMINANCE16_ALPHA16, none, None).unwrap();
    assert_eq!(la16.gpu, T::Rg32Float); // R16 fallback without tier1
    assert!(legacy_format_info(GL_RGBA8, none, None).is_none());
    assert!(is_legacy_internal_format(GL_INTENSITY8));
    assert!(!is_legacy_internal_format(GL_RGBA8));
    // LATC storage is block-compressed RGTC, or decoded without its feature
    let latc = legacy_format_info(0x8C70, features(&[Feature::TextureCompressionBc]), None).unwrap();
    assert_eq!((latc.gpu, latc.base, latc.components), (T::Bc4RUnorm, GL_LUMINANCE, 1));
    assert!(latc.compressed.is_some());
    assert!(legacy_format_info(0x8C70, none, None).unwrap().compressed.unwrap().emulated);
    // buffer textures use narrow alpha storage
    assert_eq!(legacy_buffer_format_info(GL_ALPHA8, none).unwrap().gpu, T::R8Unorm);
    assert!(legacy_buffer_format_info(0x8C47, none).is_none());
    // EXT_texture_integer
    let li = legacy_format_info(0x8D7E /* ALPHA8UI_EXT */, none, None).unwrap();
    assert_eq!(li.gpu, T::R8Uint);
    assert_eq!(li.legacy.unwrap().source, &[3]);
}

#[test]
fn legacy_upload_and_readback() {
    let none = Features::empty();
    let t = tight();
    // ALPHA8: alpha in channel A of RGBA8
    let a8 = legacy_format_info(GL_ALPHA8, none, None).unwrap();
    assert_eq!(up(&[77], 1, 1, 1, GL_ALPHA, GL_UNSIGNED_BYTE, &t, &a8), [0, 0, 0, 77]);
    let mut dst = [0u8; 1];
    rb(&[1, 2, 3, 77], 4, 1, 1, 1, &a8, GL_ALPHA, GL_UNSIGNED_BYTE, &t, &mut dst);
    assert_eq!(dst, [77]);
    // LUMINANCE8 uploads R (the client L), reads back as L, 0, 0, 1
    let l8 = legacy_format_info(GL_LUMINANCE8, none, None).unwrap();
    assert_eq!(up(&[9], 1, 1, 1, GL_LUMINANCE, GL_UNSIGNED_BYTE, &t, &l8), [9]);
    let mut rgba = [0u8; 4];
    rb(&[9], 1, 1, 1, 1, &l8, GL_RGBA, GL_UNSIGNED_BYTE, &t, &mut rgba);
    assert_eq!(rgba, [9, 0, 0, 255]);
    // LUMINANCE_ALPHA8: (L, A) in RG8
    let la8 = legacy_format_info(GL_LUMINANCE8_ALPHA8, none, None).unwrap();
    assert_eq!(up(&[9, 5], 1, 1, 1, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, &t, &la8), [9, 5]);
    rb(&[9, 5], 2, 1, 1, 1, &la8, GL_RGBA, GL_UNSIGNED_BYTE, &t, &mut rgba);
    assert_eq!(rgba, [9, 0, 0, 5]);
    // RGBA client data into INTENSITY8 stores R
    let i8 = legacy_format_info(GL_INTENSITY8, none, None).unwrap();
    assert_eq!(up(&[1, 2, 3, 4], 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &t, &i8), [1]);
    rb(&[6], 1, 1, 1, 1, &i8, GL_RGBA, GL_UNSIGNED_BYTE, &t, &mut rgba);
    assert_eq!(rgba, [6, 0, 0, 255]);
}

#[test]
fn legacy_internal_format_resolution() {
    assert_eq!(resolve_legacy_internal_format(GL_LUMINANCE, GL_UNSIGNED_BYTE), GL_LUMINANCE8);
    assert_eq!(resolve_legacy_internal_format(GL_LUMINANCE, GL_FLOAT), GL_LUMINANCE16);
    assert_eq!(resolve_legacy_internal_format(1, GL_UNSIGNED_BYTE), GL_LUMINANCE8);
    assert_eq!(resolve_legacy_internal_format(GL_ALPHA, GL_UNSIGNED_BYTE), GL_ALPHA8);
    assert_eq!(resolve_legacy_internal_format(2, GL_UNSIGNED_SHORT), GL_LUMINANCE16_ALPHA16);
    assert_eq!(resolve_legacy_internal_format(3, GL_UNSIGNED_BYTE), GL_RGB);
    assert_eq!(resolve_legacy_internal_format(4, GL_UNSIGNED_BYTE), GL_RGBA);
    assert_eq!(resolve_legacy_internal_format(GL_RGBA8, GL_UNSIGNED_BYTE), GL_RGBA8);
}

// view classes

#[test]
fn view_classes() {
    assert_eq!(view_class(GL_RGBA8), Some("32"));
    assert_eq!(view_class(GL_R32F), Some("32"));
    assert_eq!(view_class(GL_RGB8), Some("24"));
    assert_eq!(view_class(GL_R8), Some("8"));
    assert_eq!(view_class(GL_DEPTH_COMPONENT16), None);
    assert_eq!(view_class(GL_COMPRESSED_RED_RGTC1), Some("rgtc1"));
    assert_eq!(view_class(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT), Some("dxt5"));
    assert_eq!(view_class(GL_COMPRESSED_RGBA_ASTC_4x4_KHR + 13), Some("astc-12x12"));
    assert_eq!(view_class(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR), Some("astc-4x4"));
    assert_eq!(view_class(GL_COMPRESSED_SIGNED_RG11_EAC), Some("eac-rg11"));
    assert_eq!(view_class(GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2), Some("etc2-rgba"));
    assert_eq!(view_class(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT), Some("bptc-float"));
    assert_eq!(view_class(GL_COMPRESSED_SRGB_S3TC_DXT1_EXT), Some("dxt1-rgb"));
    assert_eq!(view_class(GL_COMPRESSED_RG_RGTC2), Some("rgtc2"));
    assert_eq!(view_class(GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM), Some("bptc-unorm"));
    assert_eq!(view_class(GL_COMPRESSED_RGBA8_ETC2_EAC), Some("etc2-eac-rgba"));
}

#[test]
fn copy_image_compatibility() {
    assert!(copy_image_compatible(&info(GL_RGBA8), &info(GL_R32UI)));
    assert!(copy_image_compatible(&info(GL_RGBA8), &info(GL_SRGB8_ALPHA8)));
    assert!(copy_image_compatible(&info(GL_RGBA8), &info(GL_RGBA8)));
    assert!(!copy_image_compatible(&info(GL_RGBA8), &info(GL_RGBA16F)));
    assert!(!copy_image_compatible(&info(GL_RGBA8), &info(GL_DEPTH_COMPONENT16)));
    assert!(copy_image_compatible(&info(GL_RGBA16F), &info(GL_RG32F)));
    assert!(copy_image_compatible(&info(GL_DEPTH_COMPONENT16), &info(GL_DEPTH_COMPONENT16)));
}
