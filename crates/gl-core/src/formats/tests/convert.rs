//! Upload and readback conversions.

use super::*;

// convert_upload

#[test]
fn rgb5_a1_upload_quantizes_alpha_from_rgba8() {
    let src = [12, 34, 56, 127, 78, 90, 123, 128];
    let out = up(&src, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGB5_A1));
    assert_eq!(out, [12, 34, 56, 0, 78, 90, 123, 255]);
    let desktop = convert_upload(&src, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGB5_A1), false).unwrap();
    assert_eq!(&*desktop, &src);
    assert_eq!(up(&src, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGBA8)), src);
}

#[test]
fn rgba8_fast_path_borrows() {
    let src: Vec<u8> = (0..16).collect();
    let out = convert_upload(&src, 2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &PixelStore::default(), &info(GL_RGBA8), false).unwrap();
    assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
    assert_eq!(&*out, &src[..]);
}

#[test]
fn fast_path_with_row_length_and_skips_copies_rows() {
    // 4x3 image, take 2x2 at (1,1)
    let src: Vec<u8> = (0..4 * 3 * 4).map(|i| i as u8).collect();
    let s = store(|s| {
        s.row_length = 4;
        s.skip_pixels = 1;
        s.skip_rows = 1;
    });
    let out = up(&src, 2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &s, &info(GL_RGBA8));
    let mut exp = Vec::new();
    for y in [1usize, 2] {
        for b in 4..12 {
            exp.push((y * 16 + b) as u8);
        }
    }
    assert_eq!(out, exp);
}

#[test]
fn rgb8_fills_alpha_and_honours_alignment_padding() {
    let src = [1, 2, 3, 99, 4, 5, 6];
    let out = up(&src, 1, 2, 1, GL_RGB, GL_UNSIGNED_BYTE, &PixelStore::default(), &info(GL_RGB8));
    assert_eq!(out, [1, 2, 3, 255, 4, 5, 6, 255]);
    // RGBA data into RGB8 forces alpha to 1
    assert_eq!(up(&[1, 2, 3, 4], 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGB8)), [1, 2, 3, 255]);
}

#[test]
fn bgra_swizzle_and_missing_components() {
    assert_eq!(up(&[10, 20, 30, 40], 1, 1, 1, GL_BGRA, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGBA8)), [30, 20, 10, 40]);
    assert_eq!(up(&[10, 20, 30], 1, 1, 1, GL_BGR, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGBA8)), [30, 20, 10, 255]);
    assert_eq!(up(&[7], 1, 1, 1, GL_GREEN, GL_UNSIGNED_BYTE, &tight(), &info(GL_RGBA8)), [0, 7, 0, 255]);
    let o = up(&u32b(&[9]), 1, 1, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, &tight(), &info(GL_RGBA32UI));
    assert_eq!(as_u32(&o), [9, 0, 0, 1]);
}

#[test]
fn packed_types_bit_order() {
    let rgba8 = info(GL_RGBA8);
    let t = tight();
    let v565 = 31u16 << 11;
    assert_eq!(up(&u16b(&[v565]), 1, 1, 1, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &t, &rgba8), [255, 0, 0, 255]);
    assert_eq!(up(&u16b(&[v565]), 1, 1, 1, GL_RGB, GL_UNSIGNED_SHORT_5_6_5_REV, &t, &rgba8), [0, 0, 255, 255]);
    assert_eq!(up(&u16b(&[32 << 5]), 1, 1, 1, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &t, &rgba8), [0, 130, 0, 255]);
    assert_eq!(up(&u16b(&[0xf840]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, &t, &rgba8), [255, 136, 68, 0]);
    assert_eq!(up(&u16b(&[0xf840]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4_REV, &t, &rgba8), [0, 68, 136, 255]);
    assert_eq!(up(&u16b(&[0x0001]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, &t, &rgba8), [0, 0, 0, 255]);
    assert_eq!(up(&u16b(&[0x8000 | 31]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_SHORT_1_5_5_5_REV, &t, &rgba8), [255, 0, 0, 255]);
    assert_eq!(up(&u16b(&[0x8000 | 31]), 1, 1, 1, GL_BGRA, GL_UNSIGNED_SHORT_1_5_5_5_REV, &t, &rgba8), [0, 0, 255, 255]);
    assert_eq!(up(&[0b1110_0011], 1, 1, 1, GL_RGB, GL_UNSIGNED_BYTE_3_3_2, &t, &rgba8), [255, 0, 255, 255]);
    assert_eq!(up(&[0b1100_0111], 1, 1, 1, GL_RGB, GL_UNSIGNED_BYTE_2_3_3_REV, &t, &rgba8), [255, 0, 255, 255]);
    assert_eq!(up(&u32b(&[0x11223344]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8, &t, &rgba8), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(up(&u32b(&[0x11223344]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8_REV, &t, &rgba8), [0x44, 0x33, 0x22, 0x11]);
    // 10_10_10_2 into rgb10a2unorm: R=1023, A=0 -> R in low bits of the GPU word
    let r10 = info(GL_RGB10_A2);
    assert_eq!(as_u32(&up(&u32b(&[1023 << 22]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_INT_10_10_10_2, &t, &r10)), [1023]);
    assert_eq!(as_u32(&up(&u32b(&[3]), 1, 1, 1, GL_RGBA, GL_UNSIGNED_INT_10_10_10_2, &t, &r10)), [3 << 30]);
    // integer packed
    let v = (2u32 << 30) | (5 << 20) | (6 << 10) | 7;
    let o = up(&u32b(&[v]), 1, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV, &t, &info(GL_RGBA16UI));
    assert_eq!(as_u16(&o), [7, 6, 5, 2]);
}

#[test]
fn signed_normalized_edge_cases() {
    let r8s = info(GL_R8_SNORM);
    let out = up(&[0x80, 0x81, 0, 0x7f], 4, 1, 1, GL_RED, GL_BYTE, &tight(), &r8s);
    // byte -128 and -127 both map to -1
    let mut dst = vec![0u8; 16];
    rb(&out, 4, 4, 1, 1, &r8s, GL_RED, GL_FLOAT, &tight(), &mut dst);
    assert_eq!(as_f32(&dst), [-1.0, -1.0, 0.0, 1.0]);
    // float -> snorm8 clamps
    let o2 = up(&f32b(&[-2.0, 2.0, -0.5]), 3, 1, 1, GL_RED, GL_FLOAT, &tight(), &r8s);
    assert_eq!(o2.iter().map(|b| *b as i8).collect::<Vec<_>>(), [-127, 127, -64]);
    // SHORT -32768 -> -1 into RGB8_SNORM via the general path
    let o3 = up(&i16b(&[-32768, 32767, 0]), 1, 1, 1, GL_RGB, GL_SHORT, &tight(), &info(GL_RGB8_SNORM));
    assert_eq!(o3.iter().map(|b| *b as i8).collect::<Vec<_>>(), [-127, 127, 0, 127]);
    // unsigned byte into snorm: 255 -> 1
    assert_eq!(up(&[255], 1, 1, 1, GL_RED, GL_UNSIGNED_BYTE, &tight(), &r8s), [127]);
}

#[test]
fn float_to_unorm_clamps_and_rounds() {
    let out = up(&f32b(&[-1.0, 0.5, 2.0, 1.0 / 255.0]), 1, 1, 1, GL_RGBA, GL_FLOAT, &tight(), &info(GL_RGBA8));
    assert_eq!(out, [0, 128, 255, 1]);
}

#[test]
fn half_float_storage() {
    let out = up(&f32b(&[1.0, -2.0, 0.5]), 1, 1, 1, GL_RGB, GL_FLOAT, &tight(), &info(GL_RGB16F));
    assert_eq!(as_u16(&out), [0x3c00, 0xc000, 0x3800, 0x3c00]);
    let fast = up(&u16b(&[1, 2, 3, 4]), 1, 1, 1, GL_RGBA, GL_HALF_FLOAT, &tight(), &info(GL_RGBA16F));
    assert_eq!(as_u16(&fast), [1, 2, 3, 4]);
    // RGB10 (rgb10a2unorm storage) clamps to [0, 1]: 10 bits of red, green and blue, alpha 3
    let out = up(&f32b(&[2.0, -1.0, 0.25]), 1, 1, 1, GL_RGB, GL_FLOAT, &tight(), &info(GL_RGB10));
    let w = u32::from_le_bytes([out[0], out[1], out[2], out[3]]);
    assert_eq!((w & 1023, (w >> 10) & 1023, (w >> 20) & 1023, w >> 30), (1023, 0, 256, 3));
    // 16-bit normalized formats without their feature: held in 32-bit floats, every value exactly
    let fb = format_info(GL_R16, Features::empty()).unwrap();
    let out = up(&u16b(&[65535, 0, 32768]), 3, 1, 1, GL_RED, GL_UNSIGNED_SHORT, &tight(), &fb);
    let f: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!((f[0], f[1]), (1.0, 0.0));
    assert_eq!((f[2] * 65535.0).round(), 32768.0);
}

#[test]
fn integer_uploads_clamp_and_convert() {
    let src: Vec<u8> = [-5i32, 300, 7].iter().flat_map(|v| v.to_ne_bytes()).collect();
    let out = up(&src, 1, 1, 1, GL_RGB_INTEGER, GL_INT, &tight(), &info(GL_RGB8UI));
    assert_eq!(out, [0, 255, 7, 1]);
    let o2 = up(&[0xff], 1, 1, 1, GL_RED_INTEGER, GL_BYTE, &tight(), &info(GL_R32I));
    assert_eq!(o2, (-1i32).to_ne_bytes());
}

#[test]
fn incompatible_combinations_are_rejected() {
    let t = tight();
    let e = |src: &[u8], fmt, ty, i: FormatInfo| convert_upload(src, 1, 1, 1, fmt, ty, &t, &i, false).unwrap_err();
    assert!(matches!(e(&[1, 2, 3, 4], GL_RGBA, GL_UNSIGNED_BYTE, info(GL_RGBA8UI)), FormatError::Incompatible { .. }));
    assert!(e(&[1, 2, 3, 4], GL_RGBA, GL_UNSIGNED_BYTE, info(GL_RGBA8UI)).to_string().contains("INTEGER"));
    assert!(matches!(e(&[1, 2, 3, 4], GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, info(GL_RGBA8)), FormatError::Incompatible { .. }));
    assert!(matches!(e(&f32b(&[1.0]), GL_DEPTH_COMPONENT, GL_FLOAT, info(GL_RGBA8)), FormatError::Incompatible { .. }));
    assert!(matches!(e(&[1, 2, 3, 4], GL_RGBA, GL_UNSIGNED_BYTE, info(GL_DEPTH_COMPONENT16)), FormatError::Incompatible { .. }));
    assert!(matches!(e(&[1, 2, 3], GL_RGBA, GL_UNSIGNED_BYTE, info(GL_RGBA8)), FormatError::ClientDataTooSmall { needed: 4, have: 3 }));
    assert!(matches!(
        e(&[1, 2, 3, 4], GL_RGBA, GL_UNSIGNED_SHORT_5_6_5, info(GL_RGBA8)),
        FormatError::InvalidCombination { .. }
    ));
    // a stencil-only upload into a depth-stencil format is not a depth upload
    assert!(matches!(e(&[1], GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, info(GL_DEPTH24_STENCIL8)), FormatError::Incompatible { .. }));
}

#[test]
fn swap_bytes() {
    let sw = store(|s| s.swap_bytes = true);
    let out = up(&[0x3c, 0x00, 0xc0, 0x00], 2, 1, 1, GL_RED, GL_HALF_FLOAT, &sw, &info(GL_R16F));
    let be: Vec<u16> = out.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(be, if cfg!(target_endian = "little") { [0x3c00, 0xc000] } else { [0x003c, 0x00c0] });
    // word read big-endian = 0x11223344, R = low byte
    let sw1 = store(|s| {
        s.alignment = 1;
        s.swap_bytes = true;
    });
    let o2 = up(&[0x11, 0x22, 0x33, 0x44], 1, 1, 1, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8_REV, &sw1, &info(GL_RGBA8));
    assert_eq!(o2, [0x44, 0x33, 0x22, 0x11]);
    // bytes are unaffected
    assert_eq!(up(&[1, 2, 3, 4], 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &sw1, &info(GL_RGBA8)), [1, 2, 3, 4]);
}

#[test]
fn images_with_image_height_and_skip_images() {
    // 1x1x2 RED, imageHeight 2 (one unused row per image), skip 1 image
    let s = store(|s| {
        s.alignment = 1;
        s.image_height = 2;
        s.skip_images = 1;
    });
    let src = [0, 0, 10, 0, 20, 0];
    assert_eq!(up(&src, 1, 1, 2, GL_RED, GL_UNSIGNED_BYTE, &s, &info(GL_R8)), [10, 20]);
    assert_eq!(up(&src, 1, 1, 2, GL_RED, GL_UNSIGNED_BYTE, &s, &info(GL_RGB8)), [10, 0, 0, 255, 20, 0, 0, 255]);
}

#[test]
fn shared_exponent_and_small_float_uploads() {
    let o = up(&f32b(&[1.0, 0.5, 2.0]), 1, 1, 1, GL_RGB, GL_FLOAT, &tight(), &info(GL_R11F_G11F_B10F));
    assert_eq!(as_u32(&o), [pack_r11g11b10f(1.0, 0.5, 2.0)]);
    let o2 = up(&f32b(&[1.0, 0.5, 0.25]), 1, 1, 1, GL_RGB, GL_FLOAT, &tight(), &info(GL_RGB9_E5));
    assert_eq!(unpack_rgb9e5(as_u32(&o2)[0]), [1.0, 0.5, 0.25]);
    // packed client 5_9_9_9 decoded and re-encoded via half floats
    let o3 = up(&u32b(&[pack_rgb9e5(3.0, 0.0, 1.0)]), 1, 1, 1, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, &tight(), &info(GL_RGB16F));
    assert_eq!(as_u16(&o3).into_iter().map(f16_to_f32).collect::<Vec<_>>(), [3.0, 0.0, 1.0, 1.0]);
}

#[test]
fn depth_uploads() {
    let t = tight();
    let d16 = up(&u32b(&[0xffffffff, 0]), 2, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, &t, &info(GL_DEPTH_COMPONENT16));
    assert_eq!(as_u16(&d16), [65535, 0]);
    let d16f = up(&f32b(&[0.5, 2.0]), 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &t, &info(GL_DEPTH_COMPONENT16));
    assert_eq!(as_u16(&d16f), [32768, 65535]);
    // fixed point depth formats clamp, DEPTH_COMPONENT32F does not
    let src = f32b(&[-1.0, 0.25, 3.0]);
    assert_eq!(as_f32(&up(&src, 3, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &t, &info(GL_DEPTH_COMPONENT24))), [0.0, 0.25, 1.0]);
    assert_eq!(as_f32(&up(&src, 3, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &t, &info(GL_DEPTH_COMPONENT32F))), [-1.0, 0.25, 3.0]);
    // DEPTH_STENCIL 24_8
    let ds = u32b(&[(0xffffff << 8) | 7, (0x800000 << 8) | 3]);
    let d = up(&ds, 2, 1, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &t, &info(GL_DEPTH24_STENCIL8));
    let df = as_f32(&d);
    assert_eq!(df[0], 1.0);
    assert!((df[1] - 0.5).abs() < 1e-6);
    let st = extract_stencil_upload(&ds, 2, 1, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &t).unwrap();
    assert_eq!(&*st, &[7, 3]);
    // FLOAT_32_UNSIGNED_INT_24_8_REV
    let mut src2 = f32b(&[0.75]);
    src2.extend(u32b(&[0x1234]));
    let d = up(&src2, 1, 1, 1, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, &t, &info(GL_DEPTH32F_STENCIL8));
    assert_eq!(as_f32(&d), [0.75]);
    let st = extract_stencil_upload(&src2, 1, 1, 1, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, &t).unwrap();
    assert_eq!(&*st, &[0x34]);
    // stencil
    let s8 = info(GL_STENCIL_INDEX8);
    assert_eq!(up(&[5, 6], 2, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &t, &s8), [5, 6]);
    assert_eq!(up(&u16b(&[0x105, 6]), 2, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_SHORT, &t, &s8), [5, 6]);
    assert!(matches!(
        extract_stencil_upload(&f32b(&[1.0]), 1, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &t),
        Err(FormatError::NoStencil { .. })
    ));
}

// convert_readback

#[test]
fn readback_handles_padded_source_rows_and_pack_alignment() {
    let i = info(GL_RGB8);
    // GPU rows are 256-byte aligned
    let mut src = vec![0u8; 256 + 8];
    src[..8].copy_from_slice(&[1, 2, 3, 0, 4, 5, 6, 0]);
    src[256..264].copy_from_slice(&[7, 8, 9, 0, 10, 11, 12, 0]);
    let s = PixelStore::default();
    let mut dst = vec![0xeeu8; size(2, 2, 1, GL_RGB, GL_UNSIGNED_BYTE, &s) as usize];
    rb(&src, 256, 2, 2, 1, &i, GL_RGB, GL_UNSIGNED_BYTE, &s, &mut dst);
    assert_eq!(dst, [1, 2, 3, 4, 5, 6, 0xee, 0xee, 7, 8, 9, 10, 11, 12]);
}

#[test]
fn readback_forces_alpha_and_fills_r_formats() {
    let mut dst = [0u8; 4];
    rb(&[1, 2, 3, 77], 4, 1, 1, 1, &info(GL_RGB8), GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &mut dst);
    assert_eq!(dst, [1, 2, 3, 255]);
    rb(&[9], 1, 1, 1, 1, &info(GL_R8), GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &mut dst);
    assert_eq!(dst, [9, 0, 0, 255]);
    rb(&[9, 8, 7, 6], 4, 1, 1, 1, &info(GL_RGBA8), GL_BGRA, GL_UNSIGNED_BYTE, &tight(), &mut dst);
    assert_eq!(dst, [7, 8, 9, 6]);
}

#[test]
fn readback_pack_store_row_length_and_skips() {
    let s = store(|s| {
        s.alignment = 1;
        s.row_length = 3;
        s.skip_pixels = 1;
        s.skip_rows = 1;
    });
    let mut dst = vec![0u8; size(2, 2, 1, GL_RED, GL_UNSIGNED_BYTE, &s) as usize];
    rb(&[1, 2, 3, 4], 2, 2, 2, 1, &info(GL_R8), GL_RED, GL_UNSIGNED_BYTE, &s, &mut dst);
    assert_eq!(dst, [0, 0, 0, 0, 1, 2, 0, 3, 4]);
}

#[test]
fn packed_type_readback() {
    let rgba8 = info(GL_RGBA8);
    let red = [255, 0, 0, 255];
    let mut d2 = [0u8; 2];
    rb(&red, 4, 1, 1, 1, &rgba8, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &tight(), &mut d2);
    assert_eq!(as_u16(&d2), [0xf800]);
    let mut d4 = [0u8; 4];
    rb(&[0x11, 0x22, 0x33, 0x44], 4, 1, 1, 1, &rgba8, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8, &tight(), &mut d4);
    assert_eq!(as_u32(&d4), [0x11223344]);
    rb(&red, 4, 1, 1, 1, &rgba8, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, &tight(), &mut d4);
    assert_eq!(as_u32(&d4), [(3 << 30) | 1023]);
    let sw = store(|s| {
        s.alignment = 1;
        s.swap_bytes = true;
    });
    rb(&red, 4, 1, 1, 1, &rgba8, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8, &sw, &mut d4);
    assert_eq!(d4, [255, 0, 0, 255]);
}

#[test]
fn depth_and_stencil_readback() {
    let t = tight();
    let mut d = [0u8; 8];
    rb(&u16b(&[65535, 0]), 4, 2, 1, 1, &info(GL_DEPTH_COMPONENT16), GL_DEPTH_COMPONENT, GL_FLOAT, &t, &mut d);
    assert_eq!(as_f32(&d), [1.0, 0.0]);
    let ds = info(GL_DEPTH24_STENCIL8);
    let mut out = [0u8; 4];
    convert_readback(&f32b(&[1.0]), 4, 1, 1, 1, &ds, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &t, &mut out, Some(&[0x5a]), false).unwrap();
    assert_eq!(as_u32(&out), [(0xffffff << 8) | 0x5a]);
    let mut st = [0u8; 1];
    convert_readback(&[], 4, 1, 1, 1, &ds, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &t, &mut st, Some(&[9]), false).unwrap();
    assert_eq!(st, [9]);
    let err = convert_readback(&f32b(&[1.0]), 4, 1, 1, 1, &ds, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &t, &mut out, None, false);
    assert_eq!(err, Err(FormatError::StencilRequired));
    rb(&[42], 1, 1, 1, 1, &info(GL_STENCIL_INDEX8), GL_STENCIL_INDEX, GL_UNSIGNED_INT, &t, &mut d);
    assert_eq!(as_u32(&d[..4]), [42]);
}

#[test]
fn readback_rejects_small_destinations_and_sources() {
    let r = convert_readback(&[1, 2, 3, 4], 4, 1, 1, 1, &info(GL_RGBA8), GL_RGBA, GL_FLOAT, &tight(), &mut [0u8; 8], None, false);
    assert!(matches!(r, Err(FormatError::ClientBufferTooSmall { needed: 16, have: 8 })));
    let r = convert_readback(&[1, 2], 4, 1, 1, 1, &info(GL_RGBA8), GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &mut [0u8; 4], None, false);
    assert_eq!(r, Err(FormatError::TexelDataTooSmall));
}

#[test]
fn clamp_read_color() {
    let src = f32b(&[-2.0, 0.5, 3.0, 1.0]);
    let i = info(GL_RGBA32F);
    let mut dst = vec![0u8; 16];
    convert_readback(&src, 16, 1, 1, 1, &i, GL_RGBA, GL_FLOAT, &tight(), &mut dst, None, true).unwrap();
    assert_eq!(as_f32(&dst), [0.0, 0.5, 1.0, 1.0]);
    convert_readback(&src, 16, 1, 1, 1, &i, GL_RGBA, GL_FLOAT, &tight(), &mut dst, None, false).unwrap();
    assert_eq!(as_f32(&dst), [-2.0, 0.5, 3.0, 1.0]);
}

#[test]
fn float_formats_read_as_unsigned_byte_clamp() {
    let i = info(GL_RGBA32F);
    let src = f32b(&[-1.0, 0.5, 2.0, 1.0]);
    let mut dst = [0u8; 4];
    rb(&src, 16, 1, 1, 1, &i, GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &mut dst);
    assert_eq!(dst, [0, 128, 255, 255]);
}

// round trips

#[test]
fn round_trips_upload_then_readback() {
    let cases: &[(&str, GLenum, GLenum, GLenum)] = &[
        ("RGBA8 RGBA/UBYTE", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE),
        ("RGBA8 BGRA/UBYTE", GL_RGBA8, GL_BGRA, GL_UNSIGNED_BYTE),
        ("RGBA8 RGBA/8888", GL_RGBA8, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8),
        ("RGBA8 BGRA/8888_REV", GL_RGBA8, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV),
        ("RGB8 RGB/UBYTE", GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE),
        ("RGB8 BGR/UBYTE", GL_RGB8, GL_BGR, GL_UNSIGNED_BYTE),
        ("SRGB8_ALPHA8", GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE),
        ("R8 RED/UBYTE", GL_R8, GL_RED, GL_UNSIGNED_BYTE),
        ("RG8 RG/UBYTE", GL_RG8, GL_RG, GL_UNSIGNED_BYTE),
        ("RGB565", GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5),
        ("RGBA4", GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4),
        ("RGB5_A1", GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1),
        ("RGB5_A1 rev", GL_RGB5_A1, GL_BGRA, GL_UNSIGNED_SHORT_1_5_5_5_REV),
        ("R3_G3_B2", GL_R3_G3_B2, GL_RGB, GL_UNSIGNED_BYTE_3_3_2),
        ("R3_G3_B2 rev", GL_R3_G3_B2, GL_RGB, GL_UNSIGNED_BYTE_2_3_3_REV),
        ("RGBA8_SNORM", GL_RGBA8_SNORM, GL_RGBA, GL_BYTE),
        ("RGB8_SNORM", GL_RGB8_SNORM, GL_RGB, GL_BYTE),
        ("RGBA16", GL_RGBA16, GL_RGBA, GL_UNSIGNED_SHORT),
        ("RGB16", GL_RGB16, GL_RGB, GL_UNSIGNED_SHORT),
        ("R16_SNORM", GL_R16_SNORM, GL_RED, GL_SHORT),
        ("RGB10_A2", GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV),
        ("RGB10_A2 10_10_10_2", GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_10_10_10_2),
        ("RGB10_A2UI", GL_RGB10_A2UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV),
        ("RGBA16F half", GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT),
        ("RGB16F half", GL_RGB16F, GL_RGB, GL_HALF_FLOAT),
        ("R16F half", GL_R16F, GL_RED, GL_HALF_FLOAT),
        ("R32F", GL_R32F, GL_RED, GL_FLOAT),
        ("RGB32F", GL_RGB32F, GL_RGB, GL_FLOAT),
        ("RGBA32F BGRA", GL_RGBA32F, GL_BGRA, GL_FLOAT),
        ("R11F_G11F_B10F", GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV),
        ("RGB9_E5", GL_RGB9_E5, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV),
        ("R8UI", GL_R8UI, GL_RED_INTEGER, GL_UNSIGNED_BYTE),
        ("RGB8I", GL_RGB8I, GL_RGB_INTEGER, GL_BYTE),
        ("RGBA16UI BGRA", GL_RGBA16UI, GL_BGRA_INTEGER, GL_UNSIGNED_SHORT),
        ("RG16I", GL_RG16I, GL_RG_INTEGER, GL_SHORT),
        ("RGB32UI", GL_RGB32UI, GL_RGB_INTEGER, GL_UNSIGNED_INT),
        ("RGBA32I", GL_RGBA32I, GL_RGBA_INTEGER, GL_INT),
        ("DEPTH16", GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT),
        ("DEPTH32F", GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT),
        ("STENCIL8", GL_STENCIL_INDEX8, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE),
    ];
    let stores = [PixelStore::default(), store(|s| {
        s.alignment = 8;
        s.row_length = 7;
        s.skip_pixels = 1;
        s.skip_rows = 1;
    })];
    let (w, h) = (5u32, 3u32);
    for &(name, ifmt, fmt, ty) in cases {
        let i = info(ifmt);
        let bpr = w as usize * i.bytes_per_texel as usize;
        for s in &stores {
            let n = size(w, h, 1, fmt, ty, s) as usize;
            let mut seed = (ifmt as u64).wrapping_mul(7).wrapping_add(ty as u64) as u32;
            let src: Vec<u8> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                    (seed >> 8) as u8
                })
                .collect();
            // canonicalize: up -> down
            let up1 = up(&src, w, h, 1, fmt, ty, s, &i);
            let mut canon = vec![0u8; n];
            rb(&up1, bpr, w, h, 1, &i, fmt, ty, s, &mut canon);
            // the second round trip must be exact
            let up2 = up(&canon, w, h, 1, fmt, ty, s, &i);
            let mut back = vec![0u8; n];
            rb(&up2, bpr, w, h, 1, &i, fmt, ty, s, &mut back);
            let float = ty == GL_FLOAT || ty == GL_HALF_FLOAT;
            if !float {
                assert_eq!(back, canon, "{name}");
                assert_eq!(up2, up1, "{name}");
            } else if back != canon {
                // NaN payloads aside
                let has_nan = if ty == GL_FLOAT {
                    as_f32(&canon[..n & !3]).iter().any(|v| v.is_nan())
                } else {
                    as_u16(&canon[..n & !1]).iter().any(|v| (v & 0x7c00) == 0x7c00 && (v & 0x3ff) != 0)
                };
                assert!(has_nan, "{name}");
            }
        }
    }
}

#[test]
fn first_round_trip_is_exact_when_precision_matches() {
    let src: Vec<u8> = (0..4 * 4 * 4).map(|k| ((k * 37) & 0xff) as u8).collect();
    for (ifmt, fmt) in [(GL_RGBA8, GL_RGBA), (GL_RGBA8, GL_BGRA), (GL_RGBA8_SNORM, GL_RGBA)] {
        let i = info(ifmt);
        let ty = if i.kind == ComponentKind::Snorm { GL_BYTE } else { GL_UNSIGNED_BYTE };
        let s = tight();
        let u = up(&src, 4, 4, 1, fmt, ty, &s, &i);
        let mut back = vec![0u8; src.len()];
        rb(&u, 16, 4, 4, 1, &i, fmt, ty, &s, &mut back);
        if i.kind == ComponentKind::Snorm {
            // -128 reads back as -127 (both are -1.0)
            let exp: Vec<u8> = src.iter().map(|v| if *v == 0x80 { 0x81 } else { *v }).collect();
            assert_eq!(back, exp);
        } else {
            assert_eq!(back, src);
        }
    }
}

#[test]
fn cross_type_conversion() {
    let i = info(GL_RGBA16);
    let u = up(&[0, 51, 255, 128], 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &tight(), &i);
    assert_eq!(as_u16(&u), [0, 13107, 65535, 32896]);
    let mut d = [0u8; 16];
    rb(&u, 8, 1, 1, 1, &i, GL_RGBA, GL_FLOAT, &tight(), &mut d);
    assert_eq!(as_f32(&d).iter().map(|v| (v * 255.0).round() as i32).collect::<Vec<_>>(), [0, 51, 255, 128]);
}

#[test]
fn every_exact_default_transfer_round_trips() {
    // upload then readback through the default transfer of every format that stores it exactly
    for f in known_internal_formats() {
        let i = info(f);
        let (fmt, ty) = default_transfer_format(f);
        if (i.depth && i.stencil) || i.compressed.is_some() {
            continue;
        }
        let s = tight();
        let n = size(4, 3, 1, fmt, ty, &s) as usize;
        let mut seed = f;
        let src: Vec<u8> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                (seed >> 16) as u8
            })
            .collect();
        let u1 = up(&src, 4, 3, 1, fmt, ty, &s, &i);
        let mut canon = vec![0u8; n];
        rb(&u1, 4 * i.bytes_per_texel as usize, 4, 3, 1, &i, fmt, ty, &s, &mut canon);
        let u2 = up(&canon, 4, 3, 1, fmt, ty, &s, &i);
        if ty != GL_FLOAT && ty != GL_HALF_FLOAT {
            assert_eq!(u1, u2, "{f:#x}");
        }
    }
}

// decode (glDrawPixels path)

#[test]
fn decode_client_pixels_normalizes() {
    let t = tight();
    let v = decode_client_pixels(&[255, 0, 51, 128], 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &t).unwrap();
    assert_eq!(v, [1.0, 0.0, 51.0 / 255.0, 128.0 / 255.0]);
    // luminance replicates
    let v = decode_client_pixels(&[255, 128], 1, 1, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, &t).unwrap();
    assert_eq!(v, [1.0, 1.0, 1.0, 128.0 / 255.0]);
    // stencil indices land in slot 0, unnormalized
    let v = decode_client_pixels(&[7], 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &t).unwrap();
    assert_eq!(v, [7.0, 7.0, 0.0, 1.0]);
    // bitmap
    let v = decode_client_pixels(&[0b1010_0000], 3, 1, GL_COLOR_INDEX, GL_BITMAP, &t).unwrap();
    assert_eq!(v, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(decode_client_pixels(&[1], 2, 1, GL_RED, GL_UNSIGNED_BYTE, &t).is_err());
    // 3D slices
    let s = store(|s| {
        s.alignment = 1;
        s.image_height = 2;
        s.skip_images = 1;
    });
    let v = decode_client_image(&[0, 0, 255, 0, 51, 0], 1, 1, 2, GL_RED, GL_UNSIGNED_BYTE, &s).unwrap();
    assert_eq!(v, [1.0, 0.0, 0.0, 1.0, 51.0 / 255.0, 0.0, 0.0, 1.0]);
}


#[test]
fn pack_invert_reverses_the_rows_of_each_image() {
    let src: Vec<u8> = (0..32).collect(); // 2x2 RGBA8 per image, two images
    let s = store(|s| s.invert = true);
    // Identity path.
    let mut dst = vec![0u8; 32];
    convert_readback(&src, 8, 2, 2, 2, &info(GL_RGBA8), GL_RGBA, GL_UNSIGNED_BYTE, &s, &mut dst, None, false).unwrap();
    let want: Vec<u8> = (8..16).chain(0..8).chain(24..32).chain(16..24).collect();
    assert_eq!(dst, want);
    // Converting path (float): rows reversed too.
    let mut f = vec![0u8; 32];
    convert_readback(&src[..8], 4, 1, 2, 1, &info(GL_RGBA8), GL_RGBA, GL_FLOAT, &s, &mut f, None, false).unwrap();
    assert_eq!(as_f32(&f)[0], 4.0 / 255.0);
    assert_eq!(as_f32(&f)[4], 0.0);
}
