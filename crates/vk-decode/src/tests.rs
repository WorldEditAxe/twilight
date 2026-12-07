//! Tests of the public API: hand-built blocks with values worked out from the format specifications, reference
//! vectors from the Vulkan CTS decoders, image assembly, and a no-panic fuzz over every format.

use super::*;
use crate::golden::{ASTC_CASES, CASES};

// ---------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------

/// Packs bit fields into a 128-bit block, bit 0 being the least significant bit of byte 0.
struct BlockWriter(u128);

impl BlockWriter {
    fn new() -> Self {
        BlockWriter(0)
    }

    /// Stores the low `n` bits of `value` at bit `lo`.
    fn put(&mut self, lo: u32, n: u32, value: u128) -> &mut Self {
        let mask = ((1u128 << n) - 1) << lo;
        self.0 = (self.0 & !mask) | ((value << lo) & mask);
        self
    }

    fn bytes(&self) -> [u8; 16] {
        self.0.to_le_bytes()
    }
}

/// Small deterministic generator for the fuzz tests (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn block(&mut self) -> [u8; 16] {
        let mut b = [0u8; 16];
        for c in b.chunks_mut(8) {
            c.copy_from_slice(&self.next().to_le_bytes());
        }
        b
    }
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex digits")).collect()
}

fn fmt(codec: Codec) -> Format {
    Format::new(codec, false, false, false)
}

fn srgb(codec: Codec) -> Format {
    Format::new(codec, true, false, false)
}

fn signed(codec: Codec) -> Format {
    Format::new(codec, false, true, false)
}

fn astc(x: u8, y: u8, z: u8) -> Codec {
    Codec::Astc { x, y, z }
}

fn rgba8(f: &Format, block: &[u8]) -> Vec<[u8; 4]> {
    let mut out = vec![[0u8; 4]; f.texels_per_block()];
    decode_block_rgba8(f, block, &mut out);
    out
}

fn floats(f: &Format, block: &[u8]) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; f.texels_per_block()];
    decode_block(f, block, &mut out);
    out
}

fn assert_close(a: f32, b: f32, tolerance: f32) {
    assert!((a - b).abs() <= tolerance, "{a} differs from {b} by more than {tolerance}");
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

// ---------------------------------------------------------------------------------------------------------
// Format description
// ---------------------------------------------------------------------------------------------------------

#[test]
fn block_geometry() {
    let cases = [
        (Codec::Bc1Rgb, (4, 4, 1), 8),
        (Codec::Bc1Rgba, (4, 4, 1), 8),
        (Codec::Bc2, (4, 4, 1), 16),
        (Codec::Bc3, (4, 4, 1), 16),
        (Codec::Bc4, (4, 4, 1), 8),
        (Codec::Bc5, (4, 4, 1), 16),
        (Codec::Bc6h, (4, 4, 1), 16),
        (Codec::Bc7, (4, 4, 1), 16),
        (Codec::Etc2Rgb, (4, 4, 1), 8),
        (Codec::Etc2Rgba1, (4, 4, 1), 8),
        (Codec::Etc2Rgba8, (4, 4, 1), 16),
        (Codec::EacR11, (4, 4, 1), 8),
        (Codec::EacRg11, (4, 4, 1), 16),
        (astc(12, 10, 1), (12, 10, 1), 16),
        (astc(6, 6, 6), (6, 6, 6), 16),
    ];
    for (codec, dim, bytes) in cases {
        let f = fmt(codec);
        assert_eq!(f.block_dim(), dim, "{codec:?}");
        assert_eq!(f.block_bytes(), bytes, "{codec:?}");
        assert_eq!(f.texels_per_block(), (dim.0 * dim.1 * dim.2) as usize, "{codec:?}");
    }
}

#[test]
fn vulkan_format_numbers() {
    use Codec::*;
    let expect = |vk: i32, codec: Codec, srgb: bool, signed: bool, hdr: bool| {
        let f = Format::from_vk_format(vk).unwrap_or_else(|| panic!("format {vk} is known"));
        assert_eq!(f, Format::new(codec, srgb, signed, hdr), "format {vk}");
        assert_eq!(f.vk_format(), Some(vk));
    };
    expect(131, Bc1Rgb, false, false, false);
    expect(134, Bc1Rgba, true, false, false);
    expect(139, Bc4, false, false, false);
    expect(140, Bc4, false, true, false);
    expect(143, Bc6h, false, false, false);
    expect(144, Bc6h, false, true, false);
    expect(146, Bc7, true, false, false);
    expect(147, Etc2Rgb, false, false, false);
    expect(150, Etc2Rgba1, true, false, false);
    expect(152, Etc2Rgba8, true, false, false);
    expect(154, EacR11, false, true, false);
    expect(155, EacRg11, false, false, false);
    expect(157, astc(4, 4, 1), false, false, false);
    expect(166, astc(6, 6, 1), true, false, false);
    expect(184, astc(12, 12, 1), true, false, false);
    expect(1000066000, astc(4, 4, 1), false, false, true);
    expect(1000066007, astc(8, 8, 1), false, false, true);
    expect(1000288000, astc(3, 3, 3), false, false, false);
    expect(1000288001, astc(3, 3, 3), true, false, false);
    expect(1000288002, astc(3, 3, 3), false, false, true);
    expect(1000288029, astc(6, 6, 6), false, false, true);

    // Every known number maps back to itself, and nothing else is known.
    let mut known = 0;
    for vk in (0..300).chain(1000066000 - 5..1000066020).chain(1000288000 - 5..1000288040) {
        if let Some(f) = Format::from_vk_format(vk) {
            assert_eq!(f.vk_format(), Some(vk));
            assert!(f.is_supported());
            known += 1;
        }
    }
    assert_eq!(known, 26 + 28 + 14 + 30);
    for vk in [i32::MIN, -1, 0, 130, 185, 1000065999, 1000066014, 1000287999, 1000288030, i32::MAX] {
        assert_eq!(Format::from_vk_format(vk), None, "{vk}");
    }
}

#[test]
fn unsupported_formats_decode_to_magenta() {
    let bad = [astc(7, 7, 1), astc(0, 0, 0), astc(255, 255, 255), astc(4, 4, 2), astc(1, 1, 1)];
    for codec in bad {
        let f = fmt(codec);
        assert!(!f.is_supported(), "{codec:?}");
        let mut out = [[0.0f32; 4]; 8];
        decode_block(&f, &[0u8; 16], &mut out);
        assert!(out.iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]));
        let image = decode_image(&f, &[0u8; 64], 5, 3, 2);
        assert_eq!(image.len(), 30);
        assert!(image.iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]));
        assert!(decode_image_rgba8(&f, &[], 2, 2, 1).iter().all(|t| *t == [255, 0, 255, 255]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// BC1 to BC5
// ---------------------------------------------------------------------------------------------------------

#[test]
fn bc1_solid_colour() {
    // Both endpoints red (RGB565 0xf800) and every index 0.
    let block = [0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0];
    for codec in [Codec::Bc1Rgb, Codec::Bc1Rgba] {
        assert!(rgba8(&fmt(codec), &block).iter().all(|t| *t == [255, 0, 0, 255]), "{codec:?}");
    }
    let linear = floats(&fmt(Codec::Bc1Rgb), &block);
    assert!(linear.iter().all(|t| *t == [1.0, 0.0, 0.0, 1.0]));
}

#[test]
fn bc1_four_colour_mode() {
    // color0 = white > color1 = black: the palette is white, black, 2/3 white, 1/3 white.
    let block = [0xff, 0xff, 0x00, 0x00, 0xe4, 0xe4, 0xe4, 0xe4];
    let out = rgba8(&fmt(Codec::Bc1Rgb), &block);
    for row in out.chunks(4) {
        assert_eq!(row, [[255, 255, 255, 255], [0, 0, 0, 255], [170, 170, 170, 255], [85, 85, 85, 255]]);
    }
    // Four-colour mode has no transparency, with or without the alpha flavour.
    assert_eq!(rgba8(&fmt(Codec::Bc1Rgba), &block), out);
}

#[test]
fn bc1_three_colour_mode() {
    // color0 = black < color1 = white: palette black, white, the average, and a transparent/black entry.
    let block = [0x00, 0x00, 0xff, 0xff, 0xe4, 0xe4, 0xe4, 0xe4];
    let rgb = rgba8(&fmt(Codec::Bc1Rgb), &block);
    assert_eq!(&rgb[..4], [[0, 0, 0, 255], [255, 255, 255, 255], [127, 127, 127, 255], [0, 0, 0, 255]]);
    let rgba = rgba8(&fmt(Codec::Bc1Rgba), &block);
    assert_eq!(&rgba[..4], [[0, 0, 0, 255], [255, 255, 255, 255], [127, 127, 127, 255], [0, 0, 0, 0]]);
}

#[test]
fn bc1_equal_endpoints_use_three_colour_mode() {
    // The format specifications put equal endpoints in three-colour mode, so index 3 is black. (The CTS reference
    // decoder takes the four-colour path here and returns the endpoint colour.)
    let block = [0xe0, 0x07, 0xe0, 0x07, 0xff, 0xff, 0xff, 0xff];
    assert!(rgba8(&fmt(Codec::Bc1Rgb), &block).iter().all(|t| *t == [0, 0, 0, 255]));
    assert!(rgba8(&fmt(Codec::Bc1Rgba), &block).iter().all(|t| *t == [0, 0, 0, 0]));
    // Index 0 is the endpoint colour (pure green).
    let block = [0xe0, 0x07, 0xe0, 0x07, 0, 0, 0, 0];
    assert!(rgba8(&fmt(Codec::Bc1Rgb), &block).iter().all(|t| *t == [0, 255, 0, 255]));
}

#[test]
fn srgb_formats_linearize_colour_and_keep_alpha_linear() {
    let block = [0xff, 0xff, 0x00, 0x00, 0xe4, 0xe4, 0xe4, 0xe4];
    let f = srgb(Codec::Bc1Rgb);
    let linear = floats(&f, &block);
    for (texel, encoded) in linear[..4].iter().zip([255u8, 0, 170, 85]) {
        for c in 0..3 {
            assert_close(texel[c], srgb_to_linear(encoded), 1e-6);
        }
        assert_eq!(texel[3], 1.0);
    }
    // The 8-bit path hands out the encoded values untouched.
    let bytes = rgba8(&f, &block);
    assert_eq!(&bytes[..4], [[255, 255, 255, 255], [0, 0, 0, 255], [170, 170, 170, 255], [85, 85, 85, 255]]);
    // Alpha stays linear: a BC2 block with alpha nibble 8 gives 8 / 15 whatever the flavour.
    let mut bc2 = [0u8; 16];
    bc2[..8].fill(0x88);
    let f = srgb(Codec::Bc2);
    assert_close(floats(&f, &bc2)[0][3], 8.0 * 17.0 / 255.0, 1e-6);
}

#[test]
fn bc2_explicit_alpha() {
    // Alpha nibbles 0, 15, 8, 3 for the first four texels; a solid blue colour block.
    let block = [0xf0, 0x38, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x1f, 0x00, 0x1f, 0x00, 0, 0, 0, 0];
    let out = rgba8(&fmt(Codec::Bc2), &block);
    assert_eq!(&out[..4], [[0, 0, 255, 0], [0, 0, 255, 255], [0, 0, 255, 136], [0, 0, 255, 51]]);
    assert!(out[4..].iter().all(|t| *t == [0, 0, 255, 255]));
}

/// A BC3/BC4-style channel block: two endpoints and the index of each texel being its number modulo 8.
fn ramp_block(e0: u8, e1: u8) -> [u8; 8] {
    let mut indices = 0u64;
    for i in 0..16 {
        indices |= ((i % 8) as u64) << (3 * i);
    }
    let mut b = [0u8; 8];
    b[0] = e0;
    b[1] = e1;
    b[2..].copy_from_slice(&indices.to_le_bytes()[..6]);
    b
}

#[test]
fn bc3_alpha_ramps() {
    let color = [0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0];
    let mut block = [0u8; 16];
    block[8..].copy_from_slice(&color);

    // a0 > a1: eight values.
    block[..8].copy_from_slice(&ramp_block(255, 0));
    let alpha: Vec<u8> = rgba8(&fmt(Codec::Bc3), &block).iter().map(|t| t[3]).collect();
    assert_eq!(&alpha[..8], [255, 0, 218, 182, 145, 109, 72, 36]);
    assert_eq!(&alpha[8..], &alpha[..8]);

    // a0 <= a1: six values, then transparent and opaque.
    block[..8].copy_from_slice(&ramp_block(0, 255));
    let out = rgba8(&fmt(Codec::Bc3), &block);
    let alpha: Vec<u8> = out.iter().map(|t| t[3]).collect();
    assert_eq!(&alpha[..8], [0, 255, 51, 102, 153, 204, 0, 255]);
    assert!(out.iter().all(|t| t[..3] == [255, 0, 0]));
}

#[test]
fn bc4_unorm_ramps() {
    let v = floats(&fmt(Codec::Bc4), &ramp_block(255, 0));
    let expect_8 = [1.0, 0.0, 6.0 / 7.0, 5.0 / 7.0, 4.0 / 7.0, 3.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0];
    for (i, t) in v.iter().enumerate() {
        assert_close(t[0], expect_8[i % 8], 1e-6);
        assert_eq!(t[1..], [0.0, 0.0, 1.0]);
    }
    let v = floats(&fmt(Codec::Bc4), &ramp_block(0, 255));
    let expect_6 = [0.0, 1.0, 0.2, 0.4, 0.6, 0.8, 0.0, 1.0];
    for (i, t) in v.iter().enumerate() {
        assert_close(t[0], expect_6[i % 8], 1e-6);
    }
}

#[test]
fn bc4_snorm_ramps() {
    let f = signed(Codec::Bc4);
    // 127 > -127: eight values between +1 and -1.
    let v = floats(&f, &ramp_block(0x7f, 0x81));
    let expect_8 = [1.0, -1.0, 5.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0, -1.0 / 7.0, -3.0 / 7.0, -5.0 / 7.0];
    for (i, t) in v.iter().enumerate() {
        assert_close(t[0], expect_8[i % 8], 1e-6);
    }
    // -127 < 127: six values, then -1 and +1.
    let v = floats(&f, &ramp_block(0x81, 0x7f));
    let expect_6 = [-1.0, 1.0, -0.6, -0.2, 0.2, 0.6, -1.0, 1.0];
    for (i, t) in v.iter().enumerate() {
        assert_close(t[0], expect_6[i % 8], 1e-6);
    }
    // -128 is the same as -127; the endpoints compare as signed integers (here -128 < 0: six values).
    let v = floats(&f, &ramp_block(0x80, 0x00));
    assert_close(v[0][0], -1.0, 0.0);
    assert_close(v[2][0], -0.8, 1e-6);
    assert_close(v[6][0], -1.0, 0.0);
    assert_close(v[7][0], 1.0, 0.0);
}

#[test]
fn bc5_two_channels() {
    let mut block = [0u8; 16];
    block[0] = 255;
    block[8] = 128;
    let out = floats(&fmt(Codec::Bc5), &block);
    for t in &out {
        assert_eq!(*t, [1.0, 128.0 / 255.0, 0.0, 1.0]);
    }
    // The signed flavour reads the endpoints as signed bytes: 127 and -128 (= -1).
    block[0] = 127;
    block[8] = 0x80;
    let out = floats(&signed(Codec::Bc5), &block);
    for t in &out {
        assert_eq!(*t, [1.0, -1.0, 0.0, 1.0]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// BC6H and BC7
// ---------------------------------------------------------------------------------------------------------

/// A BC6H block in the 10-bit single-region mode (mode code 3): endpoint 0 and 1 for red, green and blue, then the
/// 4-bit indices (3 bits for the anchor texel 0), here texel 0 to 4 getting 0, 15, 8, 4, 1.
fn bc6h_mode_10_block(e0: [u32; 3], e1: [u32; 3]) -> [u8; 16] {
    let mut w = BlockWriter::new();
    w.put(0, 5, 3);
    for c in 0..3 {
        w.put(5 + 10 * c as u32, 10, e0[c] as u128);
        w.put(35 + 10 * c as u32, 10, e1[c] as u128);
    }
    w.put(65, 3, 0).put(68, 4, 15).put(72, 4, 8).put(76, 4, 4).put(80, 4, 1);
    w.bytes()
}

#[test]
fn bc6h_unsigned_single_region() {
    let block = bc6h_mode_10_block([0, 0, 0], [0x3ff, 0x3ff, 0x3ff]);
    let out = floats(&fmt(Codec::Bc6h), &block);
    // Texel 0: index 0 -> endpoint 0 -> 0. Texel 1: index 15 -> endpoint 1 = 0xffff -> half 0x7bff = 65504.
    assert_eq!(out[0], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(out[1], [65504.0, 65504.0, 65504.0, 1.0]);
    // Index 8 has weight 34/64: 34815 -> 16863 = 0x41df = 2 * (1 + 479 / 1024).
    assert_eq!(out[2][0], 2.0 * (1.0 + 479.0 / 1024.0));
    // Index 4 has weight 17/64: 17408 -> 8432 = 0x20f0 = 2^-7 * (1 + 240 / 1024).
    assert_eq!(out[3][1], (1.0 + 240.0 / 1024.0) / 128.0);
    assert!(out.iter().all(|t| t[3] == 1.0));
}

#[test]
fn bc6h_signed_single_region() {
    // Green runs from -max (0x200 is -512 in 10 bits) to +max (0x1ff); red from 0 to +max; blue is 0.
    let block = bc6h_mode_10_block([0, 0x200, 0], [0x1ff, 0x1ff, 0]);
    let out = floats(&signed(Codec::Bc6h), &block);
    assert_eq!(out[1], [65504.0, 65504.0, 0.0, 1.0]);
    assert_eq!(out[0][1], -65504.0);
    // Index 4 (weight 17): green is (47 * -32767 + 17 * 32767 + 32) >> 6 = -15360, which maps to half 0x3a20 with
    // the sign set: -(1 + 544 / 1024) / 2.
    assert_eq!(out[3][1], -(1.0 + 544.0 / 1024.0) / 2.0);
}

#[test]
fn bc6h_reserved_modes_are_black() {
    for code in [0x13u8, 0x17, 0x1b, 0x1f] {
        let mut block = [0xffu8; 16];
        block[0] = 0xe0 | code;
        for signed in [false, true] {
            let out = floats(&Format::new(Codec::Bc6h, false, signed, false), &block);
            assert!(out.iter().all(|t| *t == [0.0, 0.0, 0.0, 1.0]), "{code:#x}");
        }
    }
}

#[test]
fn bc7_mode_6() {
    // Mode 6: one subset, 7-bit endpoints with one shared p-bit each, 4-bit indices, anchor texel 0 with 3 bits.
    let mut w = BlockWriter::new();
    w.put(0, 7, 0b100_0000);
    let ep0 = [0x40u128, 0x10, 0x7f, 0x55];
    let ep1 = [0x20u128, 0x70, 0x00, 0x2a];
    for c in 0..4 {
        w.put(7 + 14 * c as u32, 7, ep0[c]);
        w.put(14 + 14 * c as u32, 7, ep1[c]);
    }
    w.put(63, 1, 1).put(64, 1, 0);
    w.put(65, 3, 0).put(68, 4, 15).put(72, 4, 8);
    let out = rgba8(&fmt(Codec::Bc7), &w.bytes());
    // Endpoint 0 carries p-bit 1, endpoint 1 p-bit 0.
    assert_eq!(out[0], [0x81, 0x21, 0xff, 0xab]);
    assert_eq!(out[1], [0x40, 0xe0, 0x00, 0x54]);
    // Index 8, weight 34: (30 * e0 + 34 * e1 + 32) >> 6 per channel.
    assert_eq!(out[2], [94, 134, 120, 125]);
}

#[test]
fn bc7_reserved_mode_is_transparent_black() {
    let mut block = [0xffu8; 16];
    block[0] = 0;
    assert!(rgba8(&fmt(Codec::Bc7), &block).iter().all(|t| *t == [0, 0, 0, 0]));
}

// ---------------------------------------------------------------------------------------------------------
// ETC2 and EAC
// ---------------------------------------------------------------------------------------------------------

#[test]
fn etc2_individual_mode() {
    // Individual mode (diff bit clear), no flip: the left half uses colour (15, 0, 0) * 17 = (255, 0, 0), the right
    // half (0, 15, 0) * 17 = (0, 255, 0); both use table 0, whose modifiers are +2, +8, -2, -8.
    let mut w: u64 = 0xf00f_0000_0000_0000;
    // Pixel (0, 0): index 1 (lsb 1, msb 0). Pixel (0, 1): index 3 (both bits).
    w |= 1 << 0;
    w |= 1 << 1;
    w |= 1 << 17;
    let out = rgba8(&fmt(Codec::Etc2Rgb), &w.to_be_bytes());
    assert_eq!(out[0], [255, 8, 8, 255]);
    assert_eq!(out[4], [247, 0, 0, 255]); // (x = 0, y = 1)
    assert_eq!(out[1], [255, 2, 2, 255]);
    assert_eq!(out[2], [2, 255, 2, 255]);
    assert_eq!(out[3], [2, 255, 2, 255]);
    assert_eq!(out[15], [2, 255, 2, 255]);
}

#[test]
fn etc2_differential_mode() {
    // Differential mode: base colour 5 bits each (8, 16, 24) and deltas (+1, -1, 0): sub-block 1 at (66, 132, 198)
    // after bit replication, sub-block 2 at (74, 123, 198). Table 1 and 2 both 0, flip set so the top and bottom
    // halves differ.
    let mut w: u64 = 0;
    w |= 8 << 59 | 1 << 56 | 16 << 51 | 7 << 48 | 24 << 43;
    w |= 1 << 33 | 1 << 32;
    let out = rgba8(&fmt(Codec::Etc2Rgb), &w.to_be_bytes());
    let ext5 = |v: u32| ((v << 3) | (v >> 2)) as i32;
    let top = [ext5(8), ext5(16), ext5(24)].map(|c| (c + 2).clamp(0, 255) as u8);
    let bottom = [ext5(9), ext5(15), ext5(24)].map(|c| (c + 2).clamp(0, 255) as u8);
    for y in 0..4 {
        for x in 0..4 {
            let expect = if y < 2 { top } else { bottom };
            assert_eq!(out[y * 4 + x], [expect[0], expect[1], expect[2], 255], "({x}, {y})");
        }
    }
}

#[test]
fn etc2_punch_through_alpha() {
    // Opaque bit clear: pixels with index 2 are transparent black. An all-zero block is opaque black (the
    // modifier of index 0 is dropped).
    let mut w = 1u64 << 16; // pixel 0: msb set, lsb clear -> index 2
    let out = rgba8(&fmt(Codec::Etc2Rgba1), &w.to_be_bytes());
    assert_eq!(out[0], [0, 0, 0, 0]);
    assert_eq!(out[1], [0, 0, 0, 255]);
    // Opaque bit set: the same index is the ordinary -2 modifier clamped to 0.
    w |= 1 << 33;
    let out = rgba8(&fmt(Codec::Etc2Rgba1), &w.to_be_bytes());
    assert_eq!(out[0], [0, 0, 0, 255]);
}

#[test]
fn etc2_rgba8_alpha_block() {
    // EAC alpha: base 128, multiplier 1, table 0 (modifier -3 for index 0) gives 125; the colour part is the
    // individual-mode block of the RGB test.
    let alpha: u64 = (128 << 56) | (1 << 52);
    let color: u64 = 0xf00f_0000_0000_0000;
    let mut block = [0u8; 16];
    block[..8].copy_from_slice(&alpha.to_be_bytes());
    block[8..].copy_from_slice(&color.to_be_bytes());
    let out = rgba8(&fmt(Codec::Etc2Rgba8), &block);
    assert!(out.iter().all(|t| t[3] == 125));
    assert_eq!(out[0][..3], [255, 2, 2]);
    assert_eq!(out[2][..3], [2, 255, 2]);
}

#[test]
fn eac_r11() {
    // Base 128, multiplier 1, table 0 whose index-0 modifier is -3: 128 * 8 + 4 - 3 * 8 = 1004 of 2047.
    let word: u64 = (128 << 56) | (1 << 52);
    let out = floats(&fmt(Codec::EacR11), &word.to_be_bytes());
    for t in &out {
        assert_close(t[0], 1004.0 / 2047.0, 1e-6);
        assert_eq!(t[1..], [0.0, 0.0, 1.0][..]);
    }
    // A zero multiplier uses the bare modifier: 1024 + 4 - 3 = 1025.
    let word: u64 = 128 << 56;
    assert_close(floats(&fmt(Codec::EacR11), &word.to_be_bytes())[5][0], 1025.0 / 2047.0, 1e-6);
    // Index 7 of table 0 is +14, selected for pixel 0 by setting bits 47..45 (pixel 0 is the topmost field).
    let word: u64 = (128 << 56) | (1 << 52) | (7 << 45);
    assert_close(floats(&fmt(Codec::EacR11), &word.to_be_bytes())[0][0], (1028.0 + 112.0) / 2047.0, 1e-6);
}

#[test]
fn eac_signed_and_clamping() {
    // Signed base -127 (0x81), multiplier 1: -1016 - 24 = -1040 clamps to -1023, which is exactly -1.
    let word: u64 = (0x81 << 56) | (1 << 52);
    let out = floats(&signed(Codec::EacR11), &word.to_be_bytes());
    assert!(out.iter().all(|t| t[0] == -1.0));
    // -128 reads as -127.
    let word: u64 = (0x80 << 56) | (1 << 52);
    assert!(floats(&signed(Codec::EacR11), &word.to_be_bytes()).iter().all(|t| t[0] == -1.0));
    // Positive base 16, index 4 (modifier +2) for pixel 0: 128 + 2 * 8 = 144 of 1023.
    let word: u64 = (16 << 56) | (1 << 52) | (4 << 45);
    assert_close(floats(&signed(Codec::EacR11), &word.to_be_bytes())[0][0], 144.0 / 1023.0, 1e-6);
}

#[test]
fn eac_rg11_two_channels() {
    let red: u64 = (128 << 56) | (1 << 52);
    let green: u64 = 128 << 56;
    let mut block = [0u8; 16];
    block[..8].copy_from_slice(&red.to_be_bytes());
    block[8..].copy_from_slice(&green.to_be_bytes());
    let out = floats(&fmt(Codec::EacRg11), &block);
    for t in &out {
        assert_close(t[0], 1004.0 / 2047.0, 1e-6);
        assert_close(t[1], 1025.0 / 2047.0, 1e-6);
        assert_eq!(t[2..], [0.0, 1.0]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// ASTC
// ---------------------------------------------------------------------------------------------------------

/// A void-extent block with the given extent fields and 16-bit colour.
fn void_extent(extent: [u32; 4], rgba: [u32; 4], hdr: bool) -> [u8; 16] {
    let mut w = BlockWriter::new();
    w.put(0, 9, 0x1fc).put(9, 1, hdr as u128).put(10, 2, 3);
    for (i, e) in extent.iter().enumerate() {
        w.put(12 + 13 * i as u32, 13, *e as u128);
    }
    for (i, c) in rgba.iter().enumerate() {
        w.put(64 + 16 * i as u32, 16, *c as u128);
    }
    w.bytes()
}

#[test]
fn astc_void_extent() {
    let block = void_extent([0x1fff; 4], [0xffff, 0x8000, 0x0000, 0xffff], false);
    let f = fmt(astc(5, 5, 1));
    for t in floats(&f, &block) {
        assert_eq!(t, [1.0, 0x8000 as f32 / 65535.0, 0.0, 1.0]);
    }
    // sRGB takes the top byte of every channel.
    for t in rgba8(&srgb(astc(5, 5, 1)), &block) {
        assert_eq!(t, [255, 128, 0, 255]);
    }
    // Real extents are ignored but must be ordered.
    let block = void_extent([10, 20, 30, 40], [0x1234, 0, 0, 0xffff], false);
    assert_close(floats(&f, &block)[0][0], 0x1234 as f32 / 65535.0, 1e-7);
    let block = void_extent([20, 10, 30, 40], [0x1234, 0, 0, 0xffff], false);
    assert!(floats(&f, &block).iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]));
}

#[test]
fn astc_void_extent_hdr() {
    // Half-float colour (1.0, 2.0, 0.5, 4.0). Not allowed in the LDR profile.
    let rgba = [0x3c00, 0x4000, 0x3800, 0x4400];
    let block = void_extent([0x1fff; 4], rgba, true);
    let hdr = Format::new(astc(4, 4, 1), false, false, true);
    assert!(floats(&hdr, &block).iter().all(|t| *t == [1.0, 2.0, 0.5, 4.0]));
    assert!(floats(&fmt(astc(4, 4, 1)), &block).iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]));
    // Infinity and NaN are replaced by the largest finite half.
    let block = void_extent([0x1fff; 4], [0x7c00, 0x7e00, 0xfc00, 0x3c00], true);
    assert!(floats(&hdr, &block).iter().all(|t| t[..3] == [65504.0; 3] && t[3] == 1.0));
}

/// A 4x4, single-partition block in CEM 8 (RGB direct) with a 4x4 grid of 3-bit weights: block mode 83. Endpoint
/// values are stored as plain bytes (the widest range fits). `weights` fills bits 80 to 127 from the top: the first
/// weight is stored in bits 127 down to 125.
fn astc_4x4_plain(endpoints: [u8; 6], weights: &[u8; 16]) -> [u8; 16] {
    let mut w = BlockWriter::new();
    w.put(0, 11, 83).put(11, 2, 0).put(13, 4, 8);
    for (i, e) in endpoints.iter().enumerate() {
        w.put(17 + 8 * i as u32, 8, *e as u128);
    }
    for (i, weight) in weights.iter().enumerate() {
        // The weight's bits are stored reversed, starting at bit 127.
        for bit in 0..3 {
            w.put(127 - (3 * i as u32 + bit), 1, ((weight >> bit) & 1) as u128);
        }
    }
    w.bytes()
}

#[test]
fn astc_constant_colour_4x4() {
    // Endpoints (10, 20, 30) and (200, 100, 50): e1 has the larger channel sum, so no blue contraction.
    let endpoints = [10, 200, 20, 100, 30, 50];
    let f = fmt(astc(4, 4, 1));
    // Weight 0 everywhere gives the first endpoint; UNORM16 value 257 * 10 maps to exactly 10 / 255.
    let out = floats(&f, &astc_4x4_plain(endpoints, &[0; 16]));
    assert_eq!(out.len(), 16);
    for t in &out {
        for (c, v) in [10.0, 20.0, 30.0, 255.0].into_iter().enumerate() {
            assert_close(t[c], v / 255.0, 1e-6);
        }
    }
    // Weight 7 (stored as 3 bits, 63 after replication, 64 after the +1 step) gives the second endpoint.
    let out = floats(&f, &astc_4x4_plain(endpoints, &[7; 16]));
    for t in &out {
        for (c, v) in [200.0, 100.0, 50.0, 255.0].into_iter().enumerate() {
            assert_close(t[c], v / 255.0, 1e-6);
        }
    }
    // sRGB takes the top byte of the interpolated value built from (e << 8) | 0x80.
    let out = rgba8(&srgb(astc(4, 4, 1)), &astc_4x4_plain(endpoints, &[0; 16]));
    assert!(out.iter().all(|t| *t == [10, 20, 30, 255]));
}

#[test]
fn astc_weight_bits_are_stored_from_the_top_reversed() {
    // Only the first weight is non-zero; it is stored in bits 127, 126, 125 with its least significant bit first.
    // The value 1 gives the unquantized weight 0b001001 = 9, which the 4x4-to-4x4 grid maps to texel 0 alone.
    let endpoints = [10, 200, 20, 100, 30, 50];
    let mut weights = [0u8; 16];
    weights[0] = 1;
    let block = astc_4x4_plain(endpoints, &weights);
    assert_eq!(block[15] >> 5, 0b100, "bit 127 holds the first bit of the weight");
    let out = floats(&fmt(astc(4, 4, 1)), &block);
    // (c0 * 55 + c1 * 9 + 32) / 64 with c0 = 257 * e0, c1 = 257 * e1.
    let expect = |e0: u32, e1: u32| ((257 * e0 * 55 + 257 * e1 * 9 + 32) / 64) as f32 / 65535.0;
    assert_close(out[0][0], expect(10, 200), 1e-7);
    assert_close(out[0][1], expect(20, 100), 1e-7);
    assert_close(out[0][2], expect(30, 50), 1e-7);
    assert_close(out[1][0], 10.0 / 255.0, 1e-6);
}

#[test]
fn astc_blue_contraction() {
    // Here the endpoint 1 channel sum (1 + 3 + 5 values) is smaller than the endpoint 0 sum, so both endpoints are
    // blue-contracted and swapped: e0 = ((r1 + b1) / 2, (g1 + b1) / 2, b1) and e1 likewise from the e0 values.
    let endpoints = [200, 10, 100, 20, 50, 30]; // r0 r1 g0 g1 b0 b1
    let out = floats(&fmt(astc(4, 4, 1)), &astc_4x4_plain(endpoints, &[0; 16]));
    for t in &out {
        assert_close(t[0], ((10 + 30) / 2) as f32 / 255.0, 1e-6);
        assert_close(t[1], ((20 + 30) / 2) as f32 / 255.0, 1e-6);
        assert_close(t[2], 30.0 / 255.0, 1e-6);
    }
}

#[test]
fn astc_ldr_profile_rejects_hdr_endpoints() {
    // CEM 11 is an HDR mode: every texel is magenta in the LDR profiles, but decodes in the HDR profile.
    let mut w = BlockWriter::new();
    w.put(0, 11, 83).put(11, 2, 0).put(13, 4, 11).put(17, 48, 0x5555_5555_5555);
    let block = w.bytes();
    assert!(floats(&fmt(astc(4, 4, 1)), &block).iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]));
    assert!(rgba8(&srgb(astc(4, 4, 1)), &block).iter().all(|t| *t == [255, 0, 255, 255]));
    let hdr = Format::new(astc(4, 4, 1), false, false, true);
    assert!(floats(&hdr, &block).iter().any(|t| *t != [1.0, 0.0, 1.0, 1.0]));
}

#[test]
fn astc_reserved_block_modes_are_magenta() {
    // Block mode with bits 0..3 clear is reserved; so is a grid wider than the block.
    for mode in [0u128, 0x100, 0x1f0 & !0xf] {
        let mut w = BlockWriter::new();
        w.put(0, 11, mode);
        let out = floats(&fmt(astc(4, 4, 1)), &w.bytes());
        assert!(out.iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]), "mode {mode:#x}");
    }
    // A 12-wide weight grid (block mode with bits 7..8 = 0 and bits 0..1 = 0, r = 2) in a 4x4 block.
    let mut w = BlockWriter::new();
    w.put(0, 11, 0b000_0000_0100);
    assert!(floats(&fmt(astc(4, 4, 1)), &w.bytes()).iter().all(|t| *t == [1.0, 0.0, 1.0, 1.0]));
}

#[test]
fn astc_trit_and_quint_blocks_decode_like_the_reference() {
    // The code tables are checked against the specification's algorithm in the astc module tests; this decodes a
    // 6x6 block with trit weights and trit endpoints and one with quint weights and quint endpoints end to end.
    let cases: Vec<_> =
        ASTC_CASES.iter().filter(|c| c.name.contains("trit weights") || c.name.contains("quint weights")).collect();
    assert_eq!(cases.len(), 2);
    for case in cases {
        check_astc_case(case);
    }
}

/// Whether `value` is what the CTS reference decoder gives for an LDR-endpoint channel that this crate decodes
/// with the UNORM16 scale 1 / 65535 where the reference uses 1 / 65536 (and 1.0 for 65535).
fn unorm16_equal(value: f32, reference: f32) -> bool {
    let c = (value as f64 * 65535.0).round();
    if c == 65535.0 {
        return value == 1.0 && reference == 1.0;
    }
    (value as f64 - c / 65535.0).abs() < 1e-7 && reference == (c / 65536.0) as f32
}

fn check_astc_case(case: &crate::golden::AstcCase) {
    let (x, y, z) = case.dim;
    let block = unhex(case.block);
    let n = x as usize * y as usize * z as usize;
    let name = case.name;
    if !case.unorm16.is_empty() {
        let expected = unhex(case.unorm16);
        let out = floats(&fmt(astc(x, y, z)), &block);
        for t in 0..n {
            for c in 0..4 {
                let e = u16::from_be_bytes([expected[(t * 4 + c) * 2], expected[(t * 4 + c) * 2 + 1]]);
                assert_eq!((out[t][c] as f64 * 65535.0).round() as u16, e, "{name}: texel {t} channel {c}");
            }
        }
    }
    if !case.srgb8.is_empty() {
        let expected = unhex(case.srgb8);
        let out = rgba8(&srgb(astc(x, y, z)), &block);
        for t in 0..n {
            assert_eq!(out[t], expected[t * 4..t * 4 + 4], "{name}: sRGB texel {t}");
        }
    }
    if !case.hdr.is_empty() {
        let expected = unhex(case.hdr);
        let out = floats(&Format::new(astc(x, y, z), false, false, true), &block);
        for t in 0..n {
            for c in 0..4 {
                let k = (t * 4 + c) * 4;
                let e = f32::from_bits(u32::from_be_bytes([
                    expected[k],
                    expected[k + 1],
                    expected[k + 2],
                    expected[k + 3],
                ]));
                let v = out[t][c];
                assert!(v == e || unorm16_equal(v, e), "{name}: HDR texel {t} channel {c}: {v} vs reference {e}");
            }
        }
    }
}

#[test]
fn astc_reference_vectors() {
    assert!(ASTC_CASES.len() >= 15);
    for case in ASTC_CASES {
        check_astc_case(case);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Reference vectors for the other formats
// ---------------------------------------------------------------------------------------------------------

fn family_format(family: &str) -> Format {
    use Codec::*;
    match family {
        "bc1" => fmt(Bc1Rgb),
        "bc1a" => fmt(Bc1Rgba),
        "bc2" => fmt(Bc2),
        "bc3" => fmt(Bc3),
        "bc4" => fmt(Bc4),
        "bc5" => fmt(Bc5),
        "bc6h" => fmt(Bc6h),
        "bc6hs" => signed(Bc6h),
        "bc7" => fmt(Bc7),
        "etc2rgb" => fmt(Etc2Rgb),
        "etc2a1" => fmt(Etc2Rgba1),
        "etc2a8" => fmt(Etc2Rgba8),
        "r11" => fmt(EacR11),
        "r11s" => signed(EacR11),
        "rg11" => fmt(EacRg11),
        "rg11s" => signed(EacRg11),
        other => panic!("unknown family {other}"),
    }
}

#[test]
fn cts_reference_vectors() {
    use Codec::*;
    let mut seen = std::collections::BTreeSet::new();
    for case in CASES {
        seen.insert(case.family);
        let f = family_format(case.family);
        let block = unhex(case.block);
        let expected = unhex(case.expected);
        let what = format!("{} {}", case.family, case.name);
        match f.codec {
            Bc1Rgb | Bc1Rgba | Bc2 | Bc3 | Bc7 | Etc2Rgb | Etc2Rgba1 | Etc2Rgba8 => {
                let out = rgba8(&f, &block);
                for (t, texel) in out.iter().enumerate() {
                    assert_eq!(texel[..], expected[t * 4..t * 4 + 4], "{what}: texel {t}");
                }
                // The float path agrees with the byte path.
                for (t, texel) in floats(&f, &block).iter().enumerate() {
                    for c in 0..4 {
                        assert_close(texel[c], expected[t * 4 + c] as f32 / 255.0, 1e-6);
                    }
                }
            }
            Bc4 | Bc5 | Bc6h => {
                let channels = match f.codec {
                    Bc4 => 1,
                    Bc5 => 2,
                    _ => 3,
                };
                let out = floats(&f, &block);
                for (t, texel) in out.iter().enumerate() {
                    for c in 0..channels {
                        let k = (t * channels + c) * 4;
                        let e = f32::from_bits(u32::from_be_bytes([
                            expected[k],
                            expected[k + 1],
                            expected[k + 2],
                            expected[k + 3],
                        ]));
                        assert_eq!(texel[c], e, "{what}: texel {t} channel {c}");
                    }
                    if channels < 3 {
                        assert_eq!(texel[2], 0.0);
                    }
                    assert_eq!(texel[3], 1.0);
                }
            }
            EacR11 | EacRg11 => {
                let channels = if f.codec == EacR11 { 1 } else { 2 };
                let scale = if f.signed { 1023.0 } else { 2047.0 };
                let out = floats(&f, &block);
                for (t, texel) in out.iter().enumerate() {
                    for c in 0..channels {
                        let k = (t * channels + c) * 2;
                        let e = i16::from_be_bytes([expected[k], expected[k + 1]]);
                        assert_eq!((texel[c] * scale).round() as i16, e, "{what}: texel {t} channel {c}");
                    }
                }
            }
            Astc { .. } => unreachable!(),
        }
    }
    assert_eq!(seen.len(), 16, "every family has vectors: {seen:?}");
}

// ---------------------------------------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------------------------------------

/// A BC1 block of a single colour: both endpoints equal, every index 0.
fn bc1_solid(rgb565: u16) -> [u8; 8] {
    let e = rgb565.to_le_bytes();
    [e[0], e[1], e[0], e[1], 0, 0, 0, 0]
}

#[test]
fn image_crops_partial_blocks() {
    // A 5x5 image takes 2x2 blocks; the visible part of each is cut out.
    let colors = [0xf800u16, 0x07e0, 0x001f, 0xffff];
    let data: Vec<u8> = colors.iter().flat_map(|c| bc1_solid(*c)).collect();
    let f = fmt(Codec::Bc1Rgb);
    let expect = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]];

    let bytes = decode_image_rgba8(&f, &data, 5, 5, 1);
    assert_eq!(bytes.len(), 25);
    for y in 0..5 {
        for x in 0..5 {
            assert_eq!(bytes[y * 5 + x], expect[(y / 4) * 2 + x / 4], "({x}, {y})");
        }
    }
    let floats = decode_image(&f, &data, 5, 5, 1);
    assert_eq!(floats.len(), 25);
    assert_eq!(floats[4 * 5 + 4], [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(floats[3], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(floats[4], [0.0, 1.0, 0.0, 1.0]);

    // A one-texel image still takes a whole block.
    assert_eq!(decode_image_rgba8(&f, &data, 1, 1, 1), [expect[0]]);
    // A width that is a multiple of the block width has no partial blocks.
    assert_eq!(decode_image_rgba8(&f, &data, 8, 4, 1).len(), 32);
}

#[test]
fn image_depth_of_2d_formats_is_independent_slices() {
    let data: Vec<u8> = [0xf800u16, 0x001f].iter().flat_map(|c| bc1_solid(*c)).collect();
    let out = decode_image_rgba8(&fmt(Codec::Bc1Rgb), &data, 4, 4, 2);
    assert_eq!(out.len(), 32);
    assert!(out[..16].iter().all(|t| *t == [255, 0, 0, 255]));
    assert!(out[16..].iter().all(|t| *t == [0, 0, 255, 255]));
}

#[test]
fn image_crops_3d_blocks() {
    // 4x4x4 texels in 3x3x3 blocks: 2x2x2 blocks, each a void extent whose colour encodes its block coordinates.
    let mut data = Vec::new();
    for bz in 0..2u32 {
        for by in 0..2u32 {
            for bx in 0..2u32 {
                data.extend_from_slice(&void_extent(
                    [0x1fff; 4],
                    [bx * 0xffff, by * 0xffff, bz * 0xffff, 0xffff],
                    false,
                ));
            }
        }
    }
    let f = fmt(astc(3, 3, 3));
    let out = decode_image(&f, &data, 4, 4, 4);
    assert_eq!(out.len(), 64);
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                let expect = [(x / 3) as f32, (y / 3) as f32, (z / 3) as f32, 1.0];
                assert_eq!(out[(z * 4 + y) * 4 + x], expect, "({x}, {y}, {z})");
            }
        }
    }
}

#[test]
fn image_with_missing_data_reads_zero_blocks() {
    // The second block is missing. A zero BC1 block is black (equal endpoints, index 0).
    let data = bc1_solid(0xf800);
    let out = decode_image_rgba8(&fmt(Codec::Bc1Rgb), &data, 8, 4, 1);
    assert_eq!(out[0], [255, 0, 0, 255]);
    assert_eq!(out[4], [0, 0, 0, 255]);
    // A partially present block is zero-padded.
    let out = decode_image_rgba8(&fmt(Codec::Bc1Rgb), &data[..3], 4, 4, 1);
    assert_eq!(out.len(), 16);
    // No data at all.
    assert_eq!(decode_image_rgba8(&fmt(Codec::Bc7), &[], 4, 4, 1).len(), 16);
}

#[test]
fn image_sizes_without_texels_are_empty() {
    let f = fmt(Codec::Bc1Rgb);
    assert!(decode_image(&f, &[0; 8], 0, 4, 1).is_empty());
    assert!(decode_image(&f, &[0; 8], 4, 0, 1).is_empty());
    assert!(decode_image(&f, &[0; 8], 4, 4, 0).is_empty());
    assert!(decode_image_rgba8(&f, &[0; 8], u32::MAX, u32::MAX, u32::MAX).is_empty());
    assert!(decode_image_srgb8(&f, &[0; 8], u32::MAX, u32::MAX, u32::MAX).is_empty());
}

#[test]
fn image_8_bit_conversions() {
    let data = [0xff, 0xff, 0x00, 0x00, 0xe4, 0xe4, 0xe4, 0xe4];
    // UNORM: round(value * 255); sRGB format: the encoded bytes; decode_image_srgb8 on an sRGB format is the same.
    let unorm = decode_image_rgba8(&fmt(Codec::Bc1Rgb), &data, 4, 4, 1);
    assert_eq!(unorm[2], [170, 170, 170, 255]);
    let encoded = decode_image_rgba8(&srgb(Codec::Bc1Rgb), &data, 4, 4, 1);
    assert_eq!(encoded, unorm);
    assert_eq!(decode_image_srgb8(&srgb(Codec::Bc1Rgb), &data, 4, 4, 1), encoded);
    // For a linear format decode_image_srgb8 applies the sRGB transfer function to the colour channels only.
    let converted = decode_image_srgb8(&fmt(Codec::Bc1Rgb), &data, 4, 4, 1);
    assert_eq!(converted[0], [255, 255, 255, 255]);
    assert_eq!(converted[1], [0, 0, 0, 255]);
    // 170 / 255 = 0.667 linear is 0.836 encoded, 213 of 255.
    assert_eq!(converted[2], [213, 213, 213, 255]);
    // Signed values clamp to zero in 8 bits.
    let snorm = decode_image_rgba8(&signed(Codec::Bc4), &ramp_block(0x7f, 0x81), 4, 4, 1);
    assert_eq!(snorm[0], [255, 0, 0, 255]);
    assert_eq!(snorm[1], [0, 0, 0, 255]);
}

#[test]
fn single_block_apis_accept_short_buffers() {
    let f = fmt(Codec::Bc1Rgb);
    let block = bc1_solid(0xf800);
    let mut few = [[0.0f32; 4]; 3];
    decode_block(&f, &block, &mut few);
    assert!(few.iter().all(|t| *t == [1.0, 0.0, 0.0, 1.0]));
    let mut few = [[9u8; 4]; 3];
    decode_block_rgba8(&f, &block, &mut few);
    assert!(few.iter().all(|t| *t == [255, 0, 0, 255]));
    // A shorter block reads as zero-padded (here color1 and the indices are zero, color0 is still red), and an
    // oversized output keeps its extra texels untouched.
    let mut many = [[7.0f32; 4]; 20];
    decode_block(&f, &block[..2], &mut many);
    assert_eq!(many[15], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(many[16], [7.0; 4]);
    decode_block(&f, &[], &mut many);
    assert_eq!(many[0], [0.0, 0.0, 0.0, 1.0]);
    decode_block(&fmt(astc(12, 12, 1)), &[0u8; 16], &mut []);
}

// ---------------------------------------------------------------------------------------------------------
// Fuzz
// ---------------------------------------------------------------------------------------------------------

/// Every format, with the flag variants that exist.
fn all_formats() -> Vec<Format> {
    let mut formats = Vec::new();
    for vk in (131..185).chain(1000066000..1000066014).chain(1000288000..1000288030) {
        formats.extend(Format::from_vk_format(vk));
    }
    // Flag combinations the Vulkan numbers do not cover must not panic either.
    for codec in [Codec::Bc1Rgb, Codec::Bc4, Codec::Bc6h, Codec::EacRg11, astc(6, 6, 1), astc(4, 4, 4)] {
        for flags in 0..8u8 {
            formats.push(Format::new(codec, flags & 1 != 0, flags & 2 != 0, flags & 4 != 0));
        }
    }
    formats
}

#[test]
fn fuzz_random_blocks_never_panic() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for f in all_formats() {
        let n = f.texels_per_block();
        let mut out = vec![[0.0f32; 4]; n];
        let mut bytes = vec![[0u8; 4]; n];
        for i in 0..3000 {
            let mut block = rng.block();
            match i % 4 {
                // Bias towards blocks that get past the first checks: few partitions and valid-looking modes.
                1 => block[1] &= 0xe7,
                2 => block[0] &= 0xfe,
                3 => {
                    block[0] = block[0] & 0xe0 | (i % 32) as u8;
                }
                _ => {}
            }
            decode_block(&f, &block[..f.block_bytes()], &mut out);
            decode_block_rgba8(&f, &block[..f.block_bytes()], &mut bytes);
            for t in &out {
                assert!(t.iter().all(|v| !v.is_nan()), "{f:?} {block:02x?}");
                if f.hdr || matches!(f.codec, Codec::Bc6h) {
                    assert!(t.iter().all(|v| v.is_finite()), "{f:?} {block:02x?}");
                } else if f.signed {
                    assert!(t.iter().all(|v| (-1.0..=1.0).contains(v)), "{f:?} {block:02x?}");
                } else {
                    assert!(t.iter().all(|v| (0.0..=1.0).contains(v)), "{f:?} {block:02x?}");
                }
            }
        }
        for fill in [0x00u8, 0xff, 0x55, 0xaa] {
            let block = [fill; 16];
            decode_block(&f, &block, &mut out);
            decode_block_rgba8(&f, &block, &mut bytes);
        }
    }
}

#[test]
fn fuzz_images_never_panic() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for f in all_formats() {
        let (bx, by, bz) = f.block_dim();
        for (w, h, d) in [(1, 1, 1), (bx + 1, by + 1, bz + 1), (2 * bx, by, 1), (7, 5, 2)] {
            let blocks = w.div_ceil(bx) * h.div_ceil(by) * d.div_ceil(bz);
            let data: Vec<u8> = (0..blocks as usize * f.block_bytes()).map(|_| rng.next() as u8).collect();
            let image = decode_image(&f, &data, w, h, d);
            assert_eq!(image.len(), (w * h * d) as usize);
            assert_eq!(decode_image_rgba8(&f, &data, w, h, d).len(), image.len());
            assert_eq!(decode_image_srgb8(&f, &data, w, h, d).len(), image.len());
        }
    }
}

#[test]
fn deterministic_and_stateless() {
    let mut rng = Rng(42);
    for f in all_formats().into_iter().step_by(3) {
        let block = rng.block();
        assert_eq!(floats(&f, &block[..f.block_bytes()]), floats(&f, &block[..f.block_bytes()]));
    }
}
