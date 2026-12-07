//! ETC1 / ETC2 / EAC decoding for devices without `texture-compression-etc2`: blocks are decoded on upload into
//! RGBA8 (the 11-bit EAC formats: half floats), the original blocks are kept for `glGetCompressedTexImage`.

use gpu::TextureFormat;

use super::packed::f32_to_f16;
use super::FormatInfo;
use crate::enums::*;

const ETC_MODIFIERS: [[i32; 2]; 8] = [[2, 8], [5, 17], [9, 29], [13, 42], [18, 60], [24, 80], [33, 106], [47, 183]];
const ETC_DISTANCES: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];
const EAC_MODIFIERS: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

fn clamp255(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}
fn ext4(v: u32) -> i32 {
    (v * 17) as i32
}
fn ext5(v: u32) -> i32 {
    ((v << 3) | (v >> 2)) as i32
}
fn ext6(v: u32) -> i32 {
    ((v << 2) | (v >> 4)) as i32
}
fn ext7(v: u32) -> i32 {
    ((v << 1) | (v >> 6)) as i32
}

/// A 4x4 block of RGBA8 texels, row-major.
type Block = [u8; 64];

fn put(out: &mut Block, x: usize, y: usize, r: i32, g: i32, b: i32, a: u8) {
    let p = (y * 4 + x) * 4;
    out[p] = clamp255(r);
    out[p + 1] = clamp255(g);
    out[p + 2] = clamp255(b);
    out[p + 3] = a;
}

fn put_transparent(out: &mut Block, x: usize, y: usize) {
    let p = (y * 4 + x) * 4;
    out[p..p + 4].fill(0);
}

/// Decodes one ETC2 RGB block (8 bytes at `o`) into 16 RGBA8 texels. `punchthrough`:
/// `COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2` rules (bit 33 is the opaque flag).
fn decode_etc2_rgb(b: &[u8], o: usize, out: &mut Block, punchthrough: bool) {
    let hi = u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let lo = u32::from_be_bytes([b[o + 4], b[o + 5], b[o + 6], b[o + 7]]);
    let diff = punchthrough || (hi >> 1) & 1 == 1;
    let opaque = !punchthrough || (hi >> 1) & 1 == 1;
    let flip = hi & 1 == 1;
    let index = |x: usize, y: usize| -> usize {
        let i = x * 4 + y;
        ((((lo >> (i + 16)) & 1) << 1) | ((lo >> i) & 1)) as usize
    };
    if diff {
        let (r1, g1, b1) = ((hi >> 27) & 31, (hi >> 19) & 31, (hi >> 11) & 31);
        let sx = |v: u32| -> i32 {
            if v & 4 != 0 {
                v as i32 - 8
            } else {
                v as i32
            }
        };
        let r2 = r1 as i32 + sx((hi >> 24) & 7);
        let g2 = g1 as i32 + sx((hi >> 16) & 7);
        let b2 = b1 as i32 + sx((hi >> 8) & 7);
        if !(0..=31).contains(&r2) {
            // T mode
            let c1 = [ext4((((hi >> 27) & 3) << 2) | ((hi >> 24) & 3)), ext4((hi >> 20) & 15), ext4((hi >> 16) & 15)];
            let c2 = [ext4((hi >> 12) & 15), ext4((hi >> 8) & 15), ext4((hi >> 4) & 15)];
            let d = ETC_DISTANCES[((((hi >> 2) & 3) << 1) | (hi & 1)) as usize];
            let paint = [c1, c2.map(|v| v + d), c2, c2.map(|v| v - d)];
            for y in 0..4 {
                for x in 0..4 {
                    let k = index(x, y);
                    if !opaque && k == 2 {
                        put_transparent(out, x, y);
                    } else {
                        put(out, x, y, paint[k][0], paint[k][1], paint[k][2], 255);
                    }
                }
            }
            return;
        }
        if !(0..=31).contains(&g2) {
            // H mode
            let c1 = [ext4((hi >> 27) & 15), ext4((((hi >> 24) & 7) << 1) | ((hi >> 20) & 1)), ext4((((hi >> 19) & 1) << 3) | ((hi >> 15) & 7))];
            let c2 = [ext4((hi >> 11) & 15), ext4((hi >> 7) & 15), ext4((hi >> 3) & 15)];
            let v1 = (c1[0] << 16) | (c1[1] << 8) | c1[2];
            let v2 = (c2[0] << 16) | (c2[1] << 8) | c2[2];
            let d = ETC_DISTANCES[((((hi >> 2) & 1) << 2) | ((hi & 1) << 1)) as usize | usize::from(v1 >= v2)];
            let paint = [c1.map(|v| v + d), c1.map(|v| v - d), c2.map(|v| v + d), c2.map(|v| v - d)];
            for y in 0..4 {
                for x in 0..4 {
                    let k = index(x, y);
                    if !opaque && k == 2 {
                        put_transparent(out, x, y);
                    } else {
                        put(out, x, y, paint[k][0], paint[k][1], paint[k][2], 255);
                    }
                }
            }
            return;
        }
        if !(0..=31).contains(&b2) {
            // Planar mode
            let ro = ext6((hi >> 25) & 63);
            let go = ext7((((hi >> 24) & 1) << 6) | ((hi >> 17) & 63));
            let bo = ext6((((hi >> 16) & 1) << 5) | (((hi >> 11) & 3) << 3) | ((hi >> 7) & 7));
            let rh = ext6((((hi >> 2) & 31) << 1) | (hi & 1));
            let gh = ext7((lo >> 25) & 127);
            let bh = ext6((lo >> 19) & 63);
            let rv = ext6((lo >> 13) & 63);
            let gv = ext7((lo >> 6) & 127);
            let bv = ext6(lo & 63);
            for y in 0..4 {
                for x in 0..4 {
                    let (xi, yi) = (x as i32, y as i32);
                    put(
                        out,
                        x,
                        y,
                        (xi * (rh - ro) + yi * (rv - ro) + 4 * ro + 2) >> 2,
                        (xi * (gh - go) + yi * (gv - go) + 4 * go + 2) >> 2,
                        (xi * (bh - bo) + yi * (bv - bo) + 4 * bo + 2) >> 2,
                        255,
                    );
                }
            }
            return;
        }
        etc1_subblocks([ext5(r1), ext5(g1), ext5(b1)], [ext5(r2 as u32), ext5(g2 as u32), ext5(b2 as u32)], hi, flip, &index, out, opaque);
        return;
    }
    let base1 = [ext4((hi >> 28) & 15), ext4((hi >> 20) & 15), ext4((hi >> 12) & 15)];
    let base2 = [ext4((hi >> 24) & 15), ext4((hi >> 16) & 15), ext4((hi >> 8) & 15)];
    etc1_subblocks(base1, base2, hi, flip, &index, out, true);
}

fn etc1_subblocks(base1: [i32; 3], base2: [i32; 3], hi: u32, flip: bool, index: &dyn Fn(usize, usize) -> usize, out: &mut Block, opaque: bool) {
    let t1 = ETC_MODIFIERS[((hi >> 5) & 7) as usize];
    let t2 = ETC_MODIFIERS[((hi >> 2) & 7) as usize];
    for y in 0..4 {
        for x in 0..4 {
            let second = if flip { y >= 2 } else { x >= 2 };
            let base = if second { base2 } else { base1 };
            let t = if second { t2 } else { t1 };
            let k = index(x, y);
            if !opaque && k == 2 {
                put_transparent(out, x, y);
                continue;
            }
            // Index 0: +a, 1: +b, 2: -a, 3: -b; without the opaque bit, index 0 has no modifier.
            let m = match k {
                0 => {
                    if opaque {
                        t[0]
                    } else {
                        0
                    }
                }
                1 => t[1],
                2 => -t[0],
                _ => -t[1],
            };
            put(out, x, y, base[0] + m, base[1] + m, base[2] + m, 255);
        }
    }
}

/// How an EAC block's values are interpreted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EacMode {
    Alpha,
    Unsigned,
    Signed,
}

/// Decodes one EAC block (8 bytes) into 16 values (row-major, `stride` apart from `comp`): 8-bit alpha, or 11-bit
/// R / G normalized to [0, 1] / [-1, 1] as floats.
fn decode_eac(b: &[u8], o: usize, mode: EacMode) -> [f32; 16] {
    let mult = i32::from(b[o + 1] >> 4);
    let table = &EAC_MODIFIERS[usize::from(b[o + 1] & 15)];
    // 48 index bits, pixel i = x * 4 + y from the most significant bits.
    let mut bits = 0u64;
    for k in 2..8 {
        bits = (bits << 8) | u64::from(b[o + k]);
    }
    let mut out = [0f32; 16];
    for i in 0..16 {
        let idx = ((bits >> (45 - 3 * i)) & 7) as usize;
        let m = table[idx];
        let (x, y) = (i >> 2, i & 3);
        let p = y * 4 + x;
        out[p] = match mode {
            EacMode::Alpha => f32::from(clamp255(i32::from(b[o]) + m * mult)),
            EacMode::Unsigned => {
                let v = (i32::from(b[o]) * 8 + 4 + if mult != 0 { m * mult * 8 } else { m }).clamp(0, 2047);
                (f64::from(v) / 2047.0) as f32
            }
            EacMode::Signed => {
                let mut base = i32::from(b[o] as i8);
                if base == -128 {
                    base = -127;
                }
                let v = (base * 8 + if mult != 0 { m * mult * 8 } else { m }).clamp(-1023, 1023);
                (f64::from(v) / 1023.0) as f32
            }
        };
    }
    out
}

/// Decodes `bw` x `bh` x `depth` ETC2 / EAC blocks (tightly packed, image after image) of an emulated format into
/// texels of its GPU format (`bw * 4` texels per row): RGBA8 (`Rgba8Unorm(Srgb)`) or, for the 11-bit EAC formats,
/// `R16Float` / `Rg16Float`.
pub fn decode_etc_blocks(info: &FormatInfo, src: &[u8], bw: usize, bh: usize, depth: usize) -> Vec<u8> {
    let c = info.compressed.expect("compressed format");
    let row_texels = bw * 4;
    let internal = info.internal;
    let eac11 = matches!(info.gpu, TextureFormat::R16Float | TextureFormat::Rg16Float);
    let n = match info.gpu {
        TextureFormat::R16Float => 1,
        TextureFormat::Rg16Float => 2,
        _ => 4,
    };
    let texels = row_texels * bh * 4 * depth;
    let mut out = vec![0u8; texels * if eac11 { 2 * n } else { 4 }];
    let signed = internal == GL_COMPRESSED_SIGNED_R11_EAC || internal == GL_COMPRESSED_SIGNED_RG11_EAC;
    let with_alpha = internal == GL_COMPRESSED_RGBA8_ETC2_EAC || internal == GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC;
    let punch = internal == GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2 || internal == GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2;
    let mut block = [0u8; 64];
    for z in 0..depth {
        for by in 0..bh {
            for bx in 0..bw {
                let o = ((z * bh + by) * bw + bx) * c.block_bytes as usize;
                let t0 = (z * bh * 4 + by * 4) * row_texels + bx * 4;
                if eac11 {
                    let vals: Vec<[f32; 16]> = (0..n).map(|k| decode_eac(src, o + k * 8, if signed { EacMode::Signed } else { EacMode::Unsigned })).collect();
                    for y in 0..4 {
                        for x in 0..4 {
                            for (k, v) in vals.iter().enumerate() {
                                let h = f32_to_f16(v[y * 4 + x]);
                                let p = ((t0 + y * row_texels + x) * n + k) * 2;
                                out[p..p + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                    continue;
                }
                decode_etc2_rgb(src, if with_alpha { o + 8 } else { o }, &mut block, punch);
                if with_alpha {
                    let a = decode_eac(src, o, EacMode::Alpha);
                    for (i, v) in a.iter().enumerate() {
                        block[i * 4 + 3] = *v as u8;
                    }
                }
                for y in 0..4 {
                    let d = (t0 + y * row_texels) * 4;
                    out[d..d + 16].copy_from_slice(&block[y * 16..y * 16 + 16]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb_block(hi: u32, lo: u32) -> Vec<u8> {
        let mut v = hi.to_be_bytes().to_vec();
        v.extend_from_slice(&lo.to_be_bytes());
        v
    }

    #[test]
    fn individual_mode_flat_color() {
        // diff = 0, flip = 0: both sub-blocks base 4-bit (r=15,g=0,b=7) / (r=15,g=0,b=7), table 0, all indices 0.
        let hi = (15 << 28) | (15 << 24) | (7 << 12) | (7 << 8);
        let mut b = [0u8; 64];
        decode_etc2_rgb(&rgb_block(hi, 0), 0, &mut b, false);
        // index 0 adds the first modifier of table 0 (+2)
        assert_eq!(&b[0..4], &[255, 2, 7 * 17 + 2, 255]);
        assert_eq!(&b[60..64], &[255, 2, 7 * 17 + 2, 255]);
    }

    #[test]
    fn differential_mode_modifiers() {
        // diff = 1: base 5-bit (r=16,g=8,b=0), delta 0, table 0; index 3 = lsb 1 msb 1 for texel (0, 0) = -b.
        let hi = (16 << 27) | (8 << 19) | 2;
        let lo = (1 << 16) | 1;
        let mut b = [0u8; 64];
        decode_etc2_rgb(&rgb_block(hi, lo), 0, &mut b, false);
        let (r, g) = (ext5(16), ext5(8));
        assert_eq!(&b[0..4], &[clamp255(r - 8), clamp255(g - 8), 0, 255]);
        // other texels index 0: +2
        assert_eq!(&b[4..8], &[clamp255(r + 2), clamp255(g + 2), 2, 255]);
    }

    #[test]
    fn punchthrough_transparent_texels() {
        // opaque bit (bit 33) clear: index 2 (msb 1, lsb 0) is transparent black.
        let hi = (16 << 27) | (8 << 19);
        let lo = 1 << 16;
        let mut b = [0u8; 64];
        decode_etc2_rgb(&rgb_block(hi, lo), 0, &mut b, true);
        assert_eq!(&b[0..4], &[0, 0, 0, 0]);
        assert_eq!(b[7], 255);
    }

    #[test]
    fn eac_alpha_and_r11() {
        // base 128, multiplier 1, table 13 (-1, -2, -3, -10, 0, 1, 2, 9); all indices 4 (modifier 0).
        let mut blk = vec![128u8, (1 << 4) | 13];
        let idx4: u64 = (0..16).fold(0u64, |a, _| (a << 3) | 4);
        blk.extend_from_slice(&idx4.to_be_bytes()[2..]);
        let a = decode_eac(&blk, 0, EacMode::Alpha);
        assert!(a.iter().all(|v| *v == 128.0));
        let r = decode_eac(&blk, 0, EacMode::Unsigned);
        // (128 * 8 + 4 + 0) / 2047
        assert!((r[0] - 1028.0 / 2047.0).abs() < 1e-6);
        let s = decode_eac(&blk, 0, EacMode::Signed);
        assert!(s[5] < 0.0, "base 128 is -128 -> -127 as signed");
    }

    #[test]
    fn decode_blocks_into_rgba8() {
        let info = crate::formats::format_info(GL_COMPRESSED_RGB8_ETC2, gpu::Features::empty()).unwrap();
        assert!(info.compressed.unwrap().emulated);
        let hi = (15 << 28) | (15 << 24) | (7 << 12) | (7 << 8);
        let blk = rgb_block(hi, 0);
        let src: Vec<u8> = blk.iter().chain(blk.iter()).copied().collect();
        let out = decode_etc_blocks(&info, &src, 2, 1, 1);
        assert_eq!(out.len(), 8 * 4 * 4);
        assert_eq!(&out[0..4], &[255, 2, 7 * 17 + 2, 255]);
        assert_eq!(&out[16..20], &[255, 2, 7 * 17 + 2, 255]);
    }
}
