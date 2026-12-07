//! CPU decoders of the BPTC formats (BC6H, BC7), every mode (ported from the dEQP reference decoders,
//! tcuCompressedTexture.cpp, Apache-2.0). Used where the GPU cannot help synchronously: mipmap generation from
//! the kept blocks and `glGetTexImage` of compressed textures.

use std::sync::LazyLock;

const PARTITIONS2_STR: [&str; 64] = [
    "0011001100110011", "0001000100010001", "0111011101110111", "0001001100110111", "0000000100010011", "0011011101111111",
    "0001001101111111", "0000000100110111", "0000000000010011", "0011011111111111", "0000000101111111", "0000000000010111",
    "0001011111111111", "0000000011111111", "0000111111111111", "0000000000001111", "0000100011101111", "0111000100000000",
    "0000000010001110", "0111001100010000", "0011000100000000", "0000100011001110", "0000000010001100", "0111001100110001",
    "0011000100010000", "0000100010001100", "0110011001100110", "0011011001101100", "0001011111101000", "0000111111110000",
    "0111000110001110", "0011100110011100", "0101010101010101", "0000111100001111", "0101101001011010", "0011001111001100",
    "0011110000111100", "0101010110101010", "0110100101101001", "0101101010100101", "0111001111001110", "0001001111001000",
    "0011001001001100", "0011101111011100", "0110100110010110", "0011110011000011", "0110011010011001", "0000011001100000",
    "0100111001000000", "0010011100100000", "0000001001110010", "0000010011100100", "0110110010010011", "0011011011001001",
    "0110001110011100", "0011100111000110", "0110110011001001", "0110001100111001", "0111111010000001", "0001100011100111",
    "0000111100110011", "0011001111110000", "0010001011101110", "0100010001110111",
];

const PARTITIONS3_STR: [&str; 64] = [
    "0011001102212222", "0001001122112221", "0000200122112211", "0222002200110111", "0000000011221122", "0011001100220022",
    "0022002211111111", "0011001122112211", "0000000011112222", "0000111111112222", "0000111122222222", "0012001200120012",
    "0112011201120112", "0122012201220122", "0011011211221222", "0011200122002220", "0001001101121122", "0111001120012200",
    "0000112211221122", "0022002200221111", "0111011102220222", "0001000122212221", "0000001101220122", "0000110022102210",
    "0122012200110000", "0012001211222222", "0110122112210110", "0000011012211221", "0022110211020022", "0110011020022222",
    "0011012201220011", "0000200022112221", "0000000211221222", "0222002200120011", "0011001200220222", "0120012001200120",
    "0000111122220000", "0120120120120120", "0120201212010120", "0011220011220011", "0011112222000011", "0101010122222222",
    "0000000021212121", "0022112200221122", "0022001100220011", "0220122102201221", "0101222222220101", "0000212121212121",
    "0101010101012222", "0222011102220111", "0002111200021112", "0000211221122112", "0222011101110222", "0002111211120002",
    "0110011001102222", "0000000021122112", "0110011022222222", "0022001100110022", "0022112211220022", "0000000000002112",
    "0002000100020001", "0222122202221222", "0101222222222222", "0111201122012220",
];

fn parse_partitions(src: &[&str; 64]) -> [[u8; 16]; 64] {
    std::array::from_fn(|i| {
        let b = src[i].as_bytes();
        std::array::from_fn(|k| b[k] - b'0')
    })
}

static PARTITIONS2: LazyLock<[[u8; 16]; 64]> = LazyLock::new(|| parse_partitions(&PARTITIONS2_STR));
static PARTITIONS3: LazyLock<[[u8; 16]; 64]> = LazyLock::new(|| parse_partitions(&PARTITIONS3_STR));

const ANCHOR2: [usize; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8,
    15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3_2: [usize; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15,
    3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3_3: [usize; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8, 15, 3, 15, 10, 10,
    8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

fn weights(prec: u32) -> &'static [i32] {
    match prec {
        2 => &[0, 21, 43, 64],
        3 => &[0, 9, 18, 27, 37, 46, 55, 64],
        _ => &[0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64],
    }
}

/// Bits `first..=last` of a 128-bit little-endian block (`first > last`: reversed bit order).
fn bits(b: &[u8], o: usize, first: usize, last: usize) -> u32 {
    let rev = first > last;
    let (lo, hi) = if rev { (last, first) } else { (first, last) };
    let mut v = 0u32;
    for i in (lo..=hi).rev() {
        v = v * 2 + u32::from((b[o + (i >> 3)] >> (i & 7)) & 1);
    }
    if !rev {
        return v;
    }
    let n = hi - lo + 1;
    let mut r = 0u32;
    for i in 0..n {
        r |= ((v >> (n - 1 - i)) & 1) << i;
    }
    r
}

fn interp(a: i32, b: i32, i: u32, prec: u32) -> i32 {
    let w = weights(prec)[i as usize];
    ((64 - w) * a + w * b + 32) >> 6
}

fn sign_extend(v: i32, n: u32) -> i32 {
    if v & (1 << (n - 1)) != 0 {
        v | (-1i32 << n)
    } else {
        v
    }
}

const EP_BITS: [u32; 14] = [10, 7, 11, 11, 11, 9, 8, 8, 8, 6, 10, 11, 12, 16];

fn bc6_mode(b0: u8) -> i32 {
    if matches!(b0 & 0x1f, 0x13 | 0x17 | 0x1b | 0x1f) {
        return -1;
    }
    match b0 & 3 {
        0 => 0,
        1 => 1,
        2 => 2 + i32::from((b0 >> 2) & 7),
        _ => 10 + i32::from((b0 >> 2) & 7),
    }
}

/// `[component (0 r, 1 g, 2 b), endpoint, shift, first bit, last bit]`.
type Field = (usize, usize, u32, usize, usize);

/// The bit fields of each BC6H mode (spec table 'BC6H mode fields'; entry `r0 0 5 14` is component r, endpoint 0, shift 0,
/// bits 5 to 14).
static BC6_FIELDS: LazyLock<Vec<Vec<Field>>> = LazyLock::new(|| {
    let m = |s: &str| -> Vec<Field> {
        s.split(',')
            .map(|f| {
                let t: Vec<&str> = f.split_whitespace().collect();
                let comp = "rgb".find(&t[0][..1]).expect("component");
                let ep: usize = t[0][1..2].parse().expect("endpoint");
                let sh: u32 = t[1].parse().expect("shift");
                let a: usize = t[2].parse().expect("first bit");
                let z: usize = t.get(3).map_or(a, |x| x.parse().expect("last bit"));
                (comp, ep, sh, a, z)
            })
            .collect()
    };
    vec![
        m("g2 4 2, b2 4 3, b3 4 4, r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 39, g3 4 40, g2 0 41 44, g1 0 45 49, b3 0 50, g3 0 51 54, b1 0 55 59, b3 1 60, b2 0 61 64, r2 0 65 69, b3 2 70, r3 0 71 75, b3 3 76"),
        m("g2 5 2, g3 4 3, g3 5 4, r0 0 5 11, b3 0 12, b3 1 13, b2 4 14, g0 0 15 21, b2 5 22, b3 2 23, g2 4 24, b0 0 25 31, b3 3 32, b3 5 33, b3 4 34, r1 0 35 40, g2 0 41 44, g1 0 45 50, g3 0 51 54, b1 0 55 60, b2 0 61 64, r2 0 65 70, r3 0 71 76"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 39, r0 10 40, g2 0 41 44, g1 0 45 48, g0 10 49, b3 0 50, g3 0 51 54, b1 0 55 58, b0 10 59, b3 1 60, b2 0 61 64, r2 0 65 69, b3 2 70, r3 0 71 75, b3 3 76"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 38, r0 10 39, g3 4 40, g2 0 41 44, g1 0 45 49, g0 10 50, g3 0 51 54, b1 0 55 58, b0 10 59, b3 1 60, b2 0 61 64, r2 0 65 68, b3 0 69, b3 2 70, r3 0 71 74, g2 4 75, b3 3 76"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 38, r0 10 39, b2 4 40, g2 0 41 44, g1 0 45 48, g0 10 49, b3 0 50, g3 0 51 54, b1 0 55 59, b0 10 60, b2 0 61 64, r2 0 65 68, b3 1 69, b3 2 70, r3 0 71 74, b3 4 75, b3 3 76"),
        m("r0 0 5 13, b2 4 14, g0 0 15 23, g2 4 24, b0 0 25 33, b3 4 34, r1 0 35 39, g3 4 40, g2 0 41 44, g1 0 45 49, b3 0 50, g3 0 51 54, b1 0 55 59, b3 1 60, b2 0 61 64, r2 0 65 69, b3 2 70, r3 0 71 75, b3 3 76"),
        m("r0 0 5 12, g3 4 13, b2 4 14, g0 0 15 22, b3 2 23, g2 4 24, b0 0 25 32, b3 3 33, b3 4 34, r1 0 35 40, g2 0 41 44, g1 0 45 49, b3 0 50, g3 0 51 54, b1 0 55 59, b3 1 60, b2 0 61 64, r2 0 65 70, r3 0 71 76"),
        m("r0 0 5 12, b3 0 13, b2 4 14, g0 0 15 22, g2 5 23, g2 4 24, b0 0 25 32, g3 5 33, b3 4 34, r1 0 35 39, g3 4 40, g2 0 41 44, g1 0 45 50, g3 0 51 54, b1 0 55 59, b3 1 60, b2 0 61 64, r2 0 65 69, b3 2 70, r3 0 71 75, b3 3 76"),
        m("r0 0 5 12, b3 1 13, b2 4 14, g0 0 15 22, b2 5 23, g2 4 24, b0 0 25 32, b3 5 33, b3 4 34, r1 0 35 39, g3 4 40, g2 0 41 44, g1 0 45 49, b3 0 50, g3 0 51 54, b1 0 55 60, b2 0 61 64, r2 0 65 69, b3 2 70, r3 0 71 75, b3 3 76"),
        m("r0 0 5 10, g3 4 11, b3 0 12 13, b2 4 14, g0 0 15 20, g2 5 21, b2 5 22, b3 2 23, g2 4 24, b0 0 25 30, g3 5 31, b3 3 32, b3 5 33, b3 4 34, r1 0 35 40, g2 0 41 44, g1 0 45 50, g3 0 51 54, b1 0 55 60, b2 0 61 64, r2 0 65 70, r3 0 71 76"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 44, g1 0 45 54, b1 0 55 64"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 43, r0 10 44, g1 0 45 53, g0 10 54, b1 0 55 63, b0 10 64"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 42, r0 10 44 43, g1 0 45 52, g0 10 54 53, b1 0 55 62, b0 10 64 63"),
        m("r0 0 5 14, g0 0 15 24, b0 0 25 34, r1 0 35 38, r0 10 44 39, g1 0 45 48, g0 10 54 49, b1 0 55 58, b0 10 64 59"),
    ]
});

const BC6_DELTA: [[u32; 3]; 14] =
    [[5, 5, 5], [6, 6, 6], [5, 4, 4], [4, 5, 4], [4, 4, 5], [5, 5, 5], [6, 5, 5], [5, 6, 5], [5, 5, 6], [6, 6, 6], [10, 10, 10], [9, 9, 9], [8, 8, 8], [4, 4, 4]];

fn bc6_unquantize(x: i32, mode: usize, signed: bool) -> i32 {
    let eb = EP_BITS[mode];
    if signed {
        if eb >= 16 {
            return x;
        }
        let s = x < 0;
        let mut x = x.abs();
        x = if x == 0 {
            0
        } else if x >= (1 << (eb - 1)) - 1 {
            0x7fff
        } else {
            ((x << 15) + 0x4000) >> (eb - 1)
        };
        return if s { -x } else { x };
    }
    if eb >= 15 {
        return x;
    }
    if x == 0 {
        return 0;
    }
    if x == (1 << eb) - 1 {
        return 0xffff;
    }
    ((x << 15) + 0x4000) >> (eb - 1)
}

fn bc6_finish(x: i32, signed: bool) -> i32 {
    if signed {
        let x = if x < 0 { -(((-x) * 31) >> 5) } else { (x * 31) >> 5 };
        return if x < 0 { (-x) | 0x8000 } else { x };
    }
    (x * 31) / 64
}

/// The float value of a half-float bit pattern (an exponent of 31 reads as infinity / NaN).
pub(crate) fn half_to_f32(h: u32) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = ((h >> 10) & 31, h & 1023);
    if e == 0 {
        return s * m as f32 * 2f32.powi(-24);
    }
    if e == 31 {
        return if m != 0 { f32::NAN } else { s * f32::INFINITY };
    }
    s * (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
}

/// Decodes one BC6H block at `o` into 16 RGBA float texels (alpha 1) at `out[(y * stride + x) * 4]`.
pub fn decode_bc6h_block(b: &[u8], o: usize, signed: bool, out: &mut [f32], stride: usize, ox: usize, oy: usize) {
    let mode = bc6_mode(b[o]);
    let mut put = |i: usize, v: [f32; 3]| {
        let p = ((oy + (i >> 2)) * stride + ox + (i & 3)) * 4;
        out[p..p + 4].copy_from_slice(&[v[0], v[1], v[2], 1.0]);
    };
    if mode < 0 {
        for i in 0..16 {
            put(i, [0.0; 3]);
        }
        return;
    }
    let mode = mode as usize;
    let mut e = [[0i32; 4]; 3];
    for &(c, ep, sh, a, z) in &BC6_FIELDS[mode] {
        e[c][ep] |= (bits(b, o, a, z) << sh) as i32;
    }
    let eb = EP_BITS[mode];
    let regions = if mode > 9 { 1 } else { 2 };
    let nep = regions * 2;
    let transformed = mode != 9 && mode != 10;
    let d = if mode < 10 { bits(b, o, 77, 81) as usize } else { 0 };
    for c in 0..3 {
        let v = &mut e[c];
        if signed {
            v[0] = sign_extend(v[0], eb);
        }
        if transformed {
            for i in 1..nep {
                v[i] = (v[0] + sign_extend(v[i], BC6_DELTA[mode][c])) & ((1 << eb) - 1);
            }
        }
        if signed {
            for x in v.iter_mut().skip(1) {
                *x = sign_extend(*x, eb);
            }
        }
        for x in v.iter_mut().take(nep) {
            *x = bc6_unquantize(*x, mode, signed);
        }
    }
    let prec = if mode < 10 { 3 } else { 4 };
    let mut pos = if mode < 10 { 82 } else { 65 };
    let anchor = [0usize, ANCHOR2[d]];
    for i in 0..16 {
        let s = if regions == 1 { 0 } else { PARTITIONS2[d][i] as usize };
        let n = (if i == anchor[s] { prec - 1 } else { prec }) as usize;
        let idx = bits(b, o, pos, pos + n - 1);
        pos += n;
        let v: [f32; 3] =
            std::array::from_fn(|c| half_to_f32((bc6_finish(interp(e[c][2 * s], e[c][2 * s + 1], idx, prec), signed) & 0xffff) as u32));
        put(i, v);
    }
}

const BC7_SUBSETS: [usize; 8] = [3, 2, 3, 2, 1, 1, 1, 2];
const BC7_PART_BITS: [usize; 8] = [4, 6, 6, 6, 0, 0, 0, 6];
const BC7_EP_BITS: [[u32; 5]; 8] =
    [[4, 4, 4, 0, 1], [6, 6, 6, 0, 1], [5, 5, 5, 0, 0], [7, 7, 7, 0, 1], [5, 5, 5, 6, 0], [7, 7, 7, 8, 0], [7, 7, 7, 7, 1], [5, 5, 5, 5, 1]];
const BC7_INDEX_BITS: [u32; 8] = [3, 3, 2, 2, 2, 2, 4, 2];

#[allow(clippy::needless_range_loop)] // endpoint / component indices run over parallel tables
/// Decodes one BC7 block at `o` into 16 RGBA float texels (0..1) at `out[(y * stride + x) * 4]`.
pub fn decode_bc7_block(b: &[u8], o: usize, out: &mut [f32], stride: usize, ox: usize, oy: usize) {
    let mode = (0..8).find(|i| b[o] & (1 << i) != 0);
    let mut put = |i: usize, v: [i32; 4]| {
        let p = ((oy + (i >> 2)) * stride + ox + (i & 3)) * 4;
        for k in 0..4 {
            out[p + k] = v[k] as f32 / 255.0;
        }
    };
    let Some(mode) = mode else {
        for i in 0..16 {
            put(i, [0; 4]);
        }
        return;
    };
    let (mut subsets, mut off, mut rotation, mut idx_mode, mut part) = (1usize, mode + 1, 0u32, 0u32, 0usize);
    if BC7_PART_BITS[mode] != 0 {
        subsets = BC7_SUBSETS[mode];
        part = bits(b, o, off, off + BC7_PART_BITS[mode] - 1) as usize;
        off += BC7_PART_BITS[mode];
    }
    if mode == 4 || mode == 5 {
        rotation = bits(b, o, off, off + 1);
        off += 2;
        if mode == 4 {
            idx_mode = bits(b, o, off, off);
            off += 1;
        }
    }
    let nep = subsets * 2;
    let eb = BC7_EP_BITS[mode];
    let mut ep = vec![[0i32; 5]; nep];
    for c in 0..5 {
        for k in 0..nep {
            if mode == 1 && c == 4 && k > 1 {
                continue; // shared p-bits
            }
            let n = eb[c] as usize;
            if n > 0 {
                ep[k][c] = bits(b, o, off, off + n - 1) as i32;
            }
            off += n;
        }
    }
    if eb[4] != 0 {
        for k in 0..nep {
            let p = if mode == 1 { ep[k >> 1][4] } else { ep[k][4] };
            for c in 0..4 {
                ep[k][c] = (ep[k][c] << 1) | p;
            }
        }
    }
    for v in ep.iter_mut() {
        for c in 0..4 {
            let n = eb[c] + eb[4];
            if eb[c] == 0 {
                continue;
            }
            v[c] = (v[c] << (8 - n)) | ((v[c] << (8 - n)) >> n);
        }
        if mode < 4 {
            v[3] = 255;
        }
    }
    let mut ci = off + if mode == 4 && idx_mode != 0 { 31 } else { 0 };
    let mut ai = off + if mode == 5 || (mode == 4 && idx_mode == 0) { 31 } else { 0 };
    for i in 0..16 {
        let s = match subsets {
            2 => PARTITIONS2[part][i] as usize,
            3 => PARTITIONS3[part][i] as usize,
            _ => 0,
        };
        let anchor = if s == 0 {
            0
        } else if subsets == 2 {
            ANCHOR2[part]
        } else if s == 1 {
            ANCHOR3_2[part]
        } else {
            ANCHOR3_3[part]
        };
        let cprec = BC7_INDEX_BITS[mode] + idx_mode;
        let aprec = match mode {
            4 => 3 - idx_mode,
            5 => 2,
            _ => cprec,
        };
        let is_anchor = usize::from(anchor == i);
        let cn = cprec as usize - is_anchor;
        let an = aprec as usize - is_anchor;
        let cidx = bits(b, o, ci, ci + cn - 1);
        let aidx = if mode == 4 || mode == 5 { bits(b, o, ai, ai + an - 1) } else { cidx };
        ci += cn;
        ai += an;
        let (a0, a1) = (&ep[2 * s], &ep[2 * s + 1]);
        let r = interp(a0[0], a1[0], cidx, cprec);
        let g = interp(a0[1], a1[1], cidx, cprec);
        let bl = interp(a0[2], a1[2], cidx, cprec);
        let a = interp(a0[3], a1[3], aidx, aprec);
        let px = if (mode == 4 || mode == 5) && rotation != 0 {
            match rotation {
                1 => [a, g, bl, r],
                2 => [r, a, bl, g],
                _ => [r, g, a, bl],
            }
        } else {
            [r, g, bl, a]
        };
        put(i, px);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc7_mode6_solid_block() {
        // Mode 6 (bit 6 set): endpoints r,g,b,a 7 bits each (all 127), p-bits 1, indices 0: white, alpha 1.
        let mut b = [0u8; 16];
        let mut pos = 0;
        let mut put = |v: u32, n: usize, b: &mut [u8; 16]| {
            for i in 0..n {
                if (v >> i) & 1 != 0 {
                    b[(pos + i) >> 3] |= 1 << ((pos + i) & 7);
                }
            }
            pos += n;
        };
        put(1 << 6, 7, &mut b);
        for _ in 0..8 {
            put(127, 7, &mut b);
        }
        put(1, 1, &mut b);
        put(1, 1, &mut b);
        let mut out = [0.0f32; 64];
        decode_bc7_block(&b, 0, &mut out, 4, 0, 0);
        assert!(out.iter().all(|v| (*v - 1.0).abs() < 1e-6), "{out:?}");
    }

    #[test]
    fn bc7_zero_block_is_transparent_black() {
        let mut out = [1.0f32; 64];
        decode_bc7_block(&[0u8; 16], 0, &mut out, 4, 0, 0);
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn bc6h_mode11_gradient() {
        // Mode 11 (0b00011 in the low 5 bits): two 10-bit RGB endpoints, 4-bit indices (first one 3 bits).
        let mut b = [0u8; 16];
        let mut pos = 0;
        let mut put = |v: u32, n: usize, b: &mut [u8; 16]| {
            for i in 0..n {
                if (v >> i) & 1 != 0 {
                    b[(pos + i) >> 3] |= 1 << ((pos + i) & 7);
                }
            }
            pos += n;
        };
        put(0x03, 5, &mut b);
        for v in [0u32, 0, 0, 1023, 1023, 1023] {
            put(v, 10, &mut b);
        }
        // indices: pixel 0 -> 0, pixel 1 -> 15 (3 bits for the anchor, then 4 bits each)
        put(0, 3, &mut b);
        put(15, 4, &mut b);
        let mut out = [0.0f32; 64];
        decode_bc6h_block(&b, 0, false, &mut out, 4, 0, 0);
        assert_eq!(&out[0..4], &[0.0, 0.0, 0.0, 1.0]);
        // endpoint 1023 unquantizes to 0xFFFF, finished to 0x7BFF = 65504.
        assert_eq!(out[4], 65504.0);
        // invalid modes decode to black
        let mut z = [9.0f32; 64];
        decode_bc6h_block(&[0x13u8; 16], 0, false, &mut z, 4, 0, 0);
        assert_eq!(&z[0..4], &[0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn half_floats() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert!(half_to_f32(0x7e00).is_nan());
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
    }
}
