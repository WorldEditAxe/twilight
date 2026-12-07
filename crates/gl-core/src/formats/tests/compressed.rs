//! Compressed format table, image sizes, emulated variants (ports of the compressed parts of `formats.test.ts`).

use super::*;

fn compressed_formats() -> Vec<GLenum> {
    known_internal_formats().into_iter().filter(|f| info(*f).compressed.is_some()).collect()
}

#[test]
fn table_has_every_compressed_format() {
    let all = compressed_formats();
    // RGTC 4, BPTC 4, S3TC 8, ETC2 / EAC 10, ETC1 1, ASTC 28, FXT1 2
    assert_eq!(all.len(), 4 + 4 + 8 + 10 + 1 + 28 + 2);
    for f in all {
        let i = info(f);
        let c = i.compressed.unwrap();
        assert!((1..=4).contains(&i.components), "{f:#x}");
        if is_fxt1(&i) {
            assert!(c.emulated);
            assert_eq!((i.gpu, i.bytes_per_texel, c.feature), (T::Rgba8Unorm, 4, None));
            assert_eq!((c.block_width, c.block_height, c.block_bytes), (8, 4, 16));
            continue;
        }
        assert!(i.gpu.is_compressed(), "{f:#x}");
        assert_eq!(i.bytes_per_texel, 0);
        assert_eq!(i.required_feature, c.feature);
        assert_eq!((c.block_width, c.block_height), i.gpu.block_dim());
        assert_eq!(c.block_bytes, T::bytes_per_texel(i.gpu));
        assert!(!c.emulated && !i.renderable && !i.depth && !i.stencil);
        assert_eq!(i.srgb, i.gpu.as_str().ends_with("-srgb"));
        let (fmt, ty) = default_transfer_format(f);
        assert_eq!(fmt, i.base);
        assert!(client_pixel_size(fmt, ty) > 0, "{f:#x}");
    }
}

#[test]
fn specific_gpu_formats_and_features() {
    assert_eq!(info(GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT).gpu, T::Bc6hRgbFloat);
    assert_eq!(info(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT).gpu, T::Bc6hRgbUfloat);
    assert_eq!(info(GL_COMPRESSED_SIGNED_R11_EAC).gpu, T::EacR11Snorm);
    assert_eq!(info(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT).gpu, T::Bc3RgbaUnorm);
    assert_eq!(info(GL_COMPRESSED_SRGB_S3TC_DXT1_EXT).gpu, T::Bc1RgbaUnormSrgb);
    assert_eq!(info(GL_COMPRESSED_RGBA_ASTC_4x4_KHR + 13).gpu, T::Astc12x12Unorm);
    assert_eq!(info(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR + 3).gpu, T::Astc6x5UnormSrgb);
    assert_eq!(info(GL_ETC1_RGB8_OES).gpu, T::Etc2Rgb8Unorm);
    assert_eq!(info(GL_COMPRESSED_RGB_S3TC_DXT1_EXT).base, GL_RGB);
    assert_eq!(info(GL_COMPRESSED_RGB_S3TC_DXT1_EXT).components, 3);
    assert_eq!(info(GL_COMPRESSED_SIGNED_RG_RGTC2).kind, ComponentKind::Snorm);
    assert_eq!(info(GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT).kind, ComponentKind::Float);
    assert_eq!(info(GL_COMPRESSED_RGBA_BPTC_UNORM).required_feature, Some(Feature::TextureCompressionBc));
    assert_eq!(info(GL_COMPRESSED_RGB8_ETC2).required_feature, Some(Feature::TextureCompressionEtc2));
    assert_eq!(info(GL_COMPRESSED_RGBA_ASTC_8x8_KHR).required_feature, Some(Feature::TextureCompressionAstc));
    assert_eq!(default_transfer_format(GL_COMPRESSED_SIGNED_RED_RGTC1), (GL_RED, GL_BYTE));
    assert_eq!(default_transfer_format(GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT), (GL_RGB, GL_FLOAT));
}

#[test]
fn compressed_image_sizes() {
    assert_eq!(compressed_image_size(&info(GL_COMPRESSED_RGBA_BPTC_UNORM), 5, 5, 1), 4 * 16);
    assert_eq!(compressed_image_size(&info(GL_COMPRESSED_RED_RGTC1), 4, 4, 2), 16);
    assert_eq!(compressed_image_size(&info(GL_COMPRESSED_RGBA_ASTC_4x4_KHR + 13), 13, 12, 1), 2 * 16);
    assert_eq!(compressed_image_size(&info(GL_COMPRESSED_RGBA_FXT1_3DFX), 9, 5, 1), 2 * 2 * 16);
    assert_eq!(compressed_image_size(&info(GL_COMPRESSED_RGB8_ETC2), 1, 1, 1), 8);
    // zero sizes are empty images
    assert_eq!(compressed_image_size(&info(GL_COMPRESSED_RGB8_ETC2), 0, 7, 1), 0);
    // not compressed: 0 (the TS helper throws)
    assert_eq!(compressed_image_size(&info(GL_RGBA8), 4, 4, 1), 0);
}

#[test]
fn emulated_variants_follow_the_features() {
    let none = Features::empty();
    let etc = features(&[Feature::TextureCompressionEtc2]);
    let astc = features(&[Feature::TextureCompressionAstc]);
    let native = format_info(GL_COMPRESSED_RGB8_ETC2, etc).unwrap();
    assert!(!native.compressed.unwrap().emulated);
    assert_eq!(native.gpu, T::Etc2Rgb8Unorm);
    let e = format_info(GL_COMPRESSED_RGB8_ETC2, none).unwrap();
    assert!(e.compressed.unwrap().emulated);
    assert_eq!((e.gpu, e.bytes_per_texel, e.required_feature, e.srgb), (T::Rgba8Unorm, 4, None, false));
    assert_eq!(e.compressed.unwrap().block_bytes, 8);
    assert_eq!(format_info(GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC, none).unwrap().gpu, T::Rgba8UnormSrgb);
    assert_eq!(format_info(GL_COMPRESSED_R11_EAC, none).unwrap().gpu, T::R16Float);
    assert_eq!(format_info(GL_COMPRESSED_SIGNED_RG11_EAC, none).unwrap().gpu, T::Rg16Float);
    assert_eq!(format_info(GL_COMPRESSED_RGBA_ASTC_5x5_KHR, none).unwrap().gpu, T::Rgba16Float);
    assert_eq!(format_info(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR, none).unwrap().gpu, T::Rgba8UnormSrgb);
    assert!(!format_info(GL_COMPRESSED_RGBA_ASTC_5x5_KHR, astc).unwrap().compressed.unwrap().emulated);
    // each feature only affects its own formats; BC without its feature is decoded
    assert!(!format_info(GL_COMPRESSED_RGBA_ASTC_5x5_KHR, etc).unwrap().compressed.is_none());
    let bc = format_info(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, none).unwrap();
    assert!(bc.compressed.unwrap().emulated && is_supported(&bc, none));
    assert!(is_supported(&bc, features(&[Feature::TextureCompressionBc])));
    assert!(is_supported(&format_info(GL_COMPRESSED_RGBA_FXT1_3DFX, none).unwrap(), none));
    assert!(is_supported(&e, none));
    // multisampling never applies
    assert!(multisample_counts(&bc).is_empty() && !native_multisample(&bc));
}

#[test]
fn compressed_resolve_and_known() {
    assert!(is_known_internal_format(GL_COMPRESSED_RGBA_ASTC_12x12_KHR));
    assert!(is_known_internal_format(GL_COMPRESSED_RGB_FXT1_3DFX));
    assert_eq!(resolve_internal_format(GL_COMPRESSED_RGB8_ETC2, GL_RGB, GL_UNSIGNED_BYTE), GL_COMPRESSED_RGB8_ETC2);
    assert_eq!(view_class(GL_COMPRESSED_RGBA_ASTC_6x6_KHR), Some("astc-6x6"));
    assert!(copy_image_compatible(&info(GL_COMPRESSED_RGBA_ASTC_6x6_KHR), &info(GL_COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR)));
    // a 128-bit block copies to / from 128-bit uncompressed texels
    assert!(copy_image_compatible(&info(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT), &info(GL_RGBA32UI)));
    assert!(!copy_image_compatible(&info(GL_COMPRESSED_RGBA_S3TC_DXT5_EXT), &info(GL_RGBA16UI)));
}
