//! Client formats, pixel store layout, bitmaps and float helpers.

use super::*;

// client formats and layout

#[test]
fn client_pixel_sizes() {
    assert_eq!(client_pixel_size(GL_RGB, GL_UNSIGNED_BYTE), 3);
    assert_eq!(client_pixel_size(GL_RGBA, GL_UNSIGNED_INT_8_8_8_8_REV), 4);
    assert_eq!(client_pixel_size(GL_RGBA, GL_FLOAT), 16);
    assert_eq!(client_pixel_size(GL_RG, GL_HALF_FLOAT), 4);
    assert_eq!(client_pixel_size(GL_RGB, GL_UNSIGNED_SHORT_5_6_5), 2);
    assert_eq!(client_pixel_size(GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV), 8);
    assert_eq!(client_pixel_size(GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8), 4);
    assert_eq!(client_pixel_size(GL_RGB, 0x8D61), 6); // HALF_FLOAT_OES
    // invalid
    assert_eq!(client_pixel_size(GL_RGBA, GL_UNSIGNED_SHORT_5_6_5), 0);
    assert_eq!(client_pixel_size(GL_RGBA_INTEGER, GL_FLOAT), 0);
    assert_eq!(client_pixel_size(GL_DEPTH_STENCIL, GL_FLOAT), 0);
    assert_eq!(client_pixel_size(GL_RGBA, GL_UNSIGNED_INT_10F_11F_11F_REV), 0);
    assert_eq!(client_pixel_size(GL_BGR, GL_UNSIGNED_SHORT_5_6_5), 0);
    assert_eq!(client_pixel_size(GL_RGBA, GL_BITMAP), 0);
    assert_eq!(client_datum_size(GL_UNSIGNED_SHORT_4_4_4_4), 2);
    assert_eq!(client_datum_size(GL_FLOAT_32_UNSIGNED_INT_24_8_REV), 8);
    assert_eq!(client_datum_size(0x1234), 0);
}

#[test]
fn format_type_errors() {
    assert_eq!(format_type_error(GL_RGBA, GL_UNSIGNED_BYTE, false, true), 0);
    assert_eq!(format_type_error(0x1234, GL_UNSIGNED_BYTE, false, true), GL_INVALID_ENUM);
    assert_eq!(format_type_error(GL_RGBA, 0x1234, false, true), GL_INVALID_ENUM);
    assert_eq!(format_type_error(GL_RGBA, GL_UNSIGNED_SHORT_5_6_5, false, true), GL_INVALID_OPERATION);
    assert_eq!(format_type_error(GL_DEPTH_STENCIL, GL_FLOAT, false, true), GL_INVALID_OPERATION);
    assert_eq!(format_type_error(GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, false, true), 0);
    // integer formats with float types: desktop INVALID_ENUM, ES INVALID_OPERATION
    assert_eq!(format_type_error(GL_RGBA_INTEGER, GL_FLOAT, false, true), GL_INVALID_ENUM);
    assert_eq!(format_type_error(GL_RGBA_INTEGER, GL_FLOAT, false, false), GL_INVALID_OPERATION);
    // legacy formats
    assert_eq!(format_type_error(GL_LUMINANCE, GL_UNSIGNED_BYTE, false, true), GL_INVALID_ENUM);
    assert_eq!(format_type_error(GL_LUMINANCE, GL_UNSIGNED_BYTE, true, true), 0);
    assert_eq!(format_type_error(GL_COLOR_INDEX, GL_BITMAP, true, true), 0);
    assert_eq!(format_type_error(GL_STENCIL_INDEX, GL_BITMAP, true, true), 0);
    assert_eq!(format_type_error(GL_RGBA, GL_BITMAP, true, true), GL_INVALID_ENUM);
    assert_eq!(format_type_error(GL_RGBA, GL_BITMAP, false, true), GL_INVALID_ENUM);
    assert_eq!(format_type_error(GL_DEPTH_STENCIL, GL_UNSIGNED_BYTE, true, true), GL_INVALID_ENUM);
    // EXT_texture_type_2_10_10_10_REV: RGB from packed 10-bit data on native ES only (legacy formats, not desktop)
    assert_eq!(format_type_error(GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV, true, false), 0);
    assert_eq!(format_type_error(GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV, false, false), GL_INVALID_OPERATION);
    assert_eq!(format_type_error(GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV, true, true), GL_INVALID_OPERATION);
    assert_eq!(format_type_error(GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV, false, true), GL_INVALID_OPERATION);
    assert_eq!(client_desc(GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV).map(|d| (d.pixel_size, d.n)), Some((4, 3)));
    assert!(is_legacy_client_format(GL_ALPHA));
    assert!(!is_legacy_client_format(GL_RGBA));
}

#[test]
fn client_image_size_honours_the_pixel_store() {
    let d = PixelStore::default();
    // 3 px RGB8 = 9 bytes -> rows padded to 12, last row unpadded
    assert_eq!(size(3, 2, 1, GL_RGB, GL_UNSIGNED_BYTE, &d), 12 + 9);
    assert_eq!(size(3, 2, 1, GL_RGB, GL_UNSIGNED_BYTE, &store(|s| s.alignment = 1)), 18);
    assert_eq!(size(3, 2, 1, GL_RGB, GL_UNSIGNED_BYTE, &store(|s| s.alignment = 8)), 16 + 9);
    assert_eq!(size(3, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &store(|s| s.row_length = 10)), 40 + 12);
    assert_eq!(
        size(2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &store(|s| {
            s.row_length = 4;
            s.skip_pixels = 1;
            s.skip_rows = 1;
        })),
        4 + 16 + 16 + 8
    );
    assert_eq!(
        size(2, 2, 2, GL_RED, GL_UNSIGNED_BYTE, &store(|s| {
            s.alignment = 1;
            s.image_height = 3;
            s.skip_images = 1;
        })),
        6 + 6 + 2 + 2
    );
    assert_eq!(size(0, 2, 1, GL_RED, GL_UNSIGNED_BYTE, &d), 0);
    assert_eq!(size(1, 1, 1, GL_RED, 0x9999, &d), 0);
    // overflow is reported, not wrapped
    let huge = store(|s| {
        s.row_length = i32::MAX;
        s.image_height = i32::MAX;
        s.skip_images = i32::MAX;
    });
    assert_eq!(client_image_size(1, 1, 1, GL_RGBA, GL_FLOAT, &huge), None);
}

#[test]
fn client_image_segments_cover_only_written_bytes() {
    let d = PixelStore::default();
    // tight: contiguous
    assert_eq!(client_image_segments(4, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &d), None);
    // alignment padding between rows
    let segs = client_image_segments(3, 2, 1, GL_RGB, GL_UNSIGNED_BYTE, &d).unwrap();
    assert_eq!(segs, vec![(0, 9), (12, 9)]);
    // skips and row length
    let s = store(|s| {
        s.alignment = 1;
        s.row_length = 3;
        s.skip_pixels = 1;
        s.skip_rows = 1;
    });
    assert_eq!(client_image_segments(2, 2, 1, GL_RED, GL_UNSIGNED_BYTE, &s).unwrap(), vec![(4, 2), (7, 2)]);
    // rows adjacent in memory merge, images apart do not
    let s = store(|s| {
        s.alignment = 1;
        s.image_height = 3;
    });
    assert_eq!(client_image_segments(2, 2, 2, GL_RED, GL_UNSIGNED_BYTE, &s).unwrap(), vec![(0, 4), (6, 4)]);
    assert_eq!(client_image_segments(2, 2, 1, GL_RED, GL_BITMAP, &d), None);
}

#[test]
fn bitmaps() {
    let s = tight();
    // 10 pixels wide: 2 bytes per row, MSB first
    assert_eq!(bitmap_image_size(10, 2, &s), Some(4));
    let src = [0b1010_0000, 0b0100_0000, 0b0000_0000, 0b1100_0000];
    let bits = unpack_bitmap(&src, 10, 2, &s);
    assert_eq!(&bits[..10], &[1, 0, 1, 0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(&bits[10..], &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1]);
    // LSB first
    let l = store(|s| {
        s.alignment = 1;
        s.lsb_first = true;
    });
    assert_eq!(&unpack_bitmap(&[0b0000_0101], 8, 1, &l), &[1, 0, 1, 0, 0, 0, 0, 0]);
    // skip pixels counted in bits
    let k = store(|s| {
        s.alignment = 1;
        s.skip_pixels = 9;
    });
    assert_eq!(bitmap_image_size(4, 1, &k), Some(1 + 1));
    assert_eq!(&unpack_bitmap(&[0xff, 0b0110_0000], 4, 1, &k), &[1, 1, 0, 0]);
    // pack round trip leaves other bits alone
    let mut dst = [0xffu8; 2];
    pack_bitmap(&bits[..10], 10, 1, &s, &mut dst);
    assert_eq!(dst, [0b1010_0000, 0b0100_0000 | 0b0011_1111]);
    assert_eq!(unpack_bitmap(&dst, 10, 1, &s)[..10], bits[..10]);
    // reading beyond the data gives zeros
    assert_eq!(unpack_bitmap(&[], 3, 1, &s), vec![0, 0, 0]);
}

// float helpers

#[test]
fn half_float_conversion() {
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
    assert_eq!(f32_to_f16(65504.0), 0x7bff);
    assert_eq!(f32_to_f16(1e6), 0x7c00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
    assert_eq!(f32_to_f16(f32::NAN) & 0x7c00, 0x7c00);
    assert_ne!(f32_to_f16(f32::NAN) & 0x3ff, 0);
    assert_eq!(f32_to_f16(2f32.powi(-24)), 1);
    assert_eq!(f32_to_f16(2f32.powi(-14)), 0x0400);
    assert_eq!(f32_to_f16(0.1), 0x2e66);
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00); // ties to even
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    let mut h = 0u16;
    while h < 0x7c00 {
        assert_eq!(f32_to_f16(f16_to_f32(h)), h);
        h += 37;
    }
}

#[test]
fn r11g11b10_encode_decode() {
    let w = pack_r11g11b10f(1.0, 0.5, 2.0);
    assert_eq!(w & 0x7ff, 15 << 6);
    assert_eq!((w >> 11) & 0x7ff, 14 << 6);
    assert_eq!(w >> 22, 16 << 5);
    let [r, g, b] = unpack_r11g11b10f(pack_r11g11b10f(0.3, 123.4, 0.001));
    assert!((r - 0.3).abs() < 0.01);
    assert!((g / 123.4 - 1.0).abs() < 0.05);
    assert!((b / 0.001 - 1.0).abs() < 0.05);
    assert_eq!(unpack_r11g11b10f(pack_r11g11b10f(-5.0, 1e9, 0.0)), [0.0, 65024.0, 0.0]);
    assert!(unpack_r11g11b10f(pack_r11g11b10f(f64::NAN, 0.0, 0.0))[0].is_nan());
}

#[test]
fn rgb9e5_encode_decode() {
    assert_eq!(unpack_rgb9e5(pack_rgb9e5(1.0, 0.5, 0.25)), [1.0, 0.5, 0.25]);
    let v = unpack_rgb9e5(pack_rgb9e5(100.0, 3.3, 0.0));
    assert!((v[0] - 100.0).abs() < 0.5);
    assert!((v[1] - 3.3).abs() < 0.25);
    assert_eq!(v[2], 0.0);
    assert_eq!(pack_rgb9e5(0.0, 0.0, 0.0), 0);
    assert_eq!(unpack_rgb9e5(pack_rgb9e5(1e9, -1.0, 0.0))[0], 65408.0);
    // tiny values keep a valid exponent
    let tiny = pack_rgb9e5(1e-6, 0.0, 0.0);
    assert_eq!(tiny >> 27, 0);
    assert!((unpack_rgb9e5(tiny)[0] - 1e-6).abs() < 1e-7);
}

