//! BC1 to BC7 block decoders (S3TC, RGTC, BPTC).
//!
//! The colour formats decode to 8-bit RGBA, the way the CTS reference decoder does, so the SRGB variants can hand
//! out the encoded values untouched. BC4 and BC5 decode to `f32` and BC6H to half-float bits.

use crate::common::{bits, block128, half_to_f32};

/// Expands an RGB565 colour to 8 bits per channel by bit replication.
fn rgb565(c: u16) -> [u8; 3] {
    let (r, g, b) = ((c >> 11) & 0x1f, (c >> 5) & 0x3f, c & 0x1f);
    [((r << 3) | (r >> 2)) as u8, ((g << 2) | (g >> 4)) as u8, ((b << 3) | (b >> 2)) as u8]
}

/// `(a + 2 b) / 3` per channel, rounded down.
fn third(a: [u8; 3], b: [u8; 3]) -> [u8; 3] {
    let f = |i: usize| ((a[i] as u32 + 2 * b[i] as u32) / 3) as u8;
    [f(0), f(1), f(2)]
}

/// The four-colour palette of a BC2 or BC3 colour block, or of a BC1 block with `c0 > c1`.
fn palette4(c0: u16, c1: u16) -> [[u8; 3]; 4] {
    let (a, b) = (rgb565(c0), rgb565(c1));
    [a, b, third(b, a), third(a, b)]
}

/// The 2-bit colour index of texel `i` (row-major) in the four bytes at `idx`.
#[inline]
fn index2(idx: &[u8], i: usize) -> usize {
    ((idx[i >> 2] >> ((i & 3) * 2)) & 3) as usize
}

/// BC1. With `has_alpha` the colour index 3 of a block in three-colour mode (`c0 <= c1`) is transparent black,
/// without it opaque black. A block with equal endpoints counts as three-colour mode, as the format
/// specifications have it (the CTS reference decoder takes the four-colour path there).
pub(crate) fn bc1(block: &[u8], has_alpha: bool, out: &mut [[u8; 4]; 16]) {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let (a, b) = (rgb565(c0), rgb565(c1));
    let pal: [[u8; 4]; 4] = if c0 > c1 {
        let p = palette4(c0, c1);
        [rgba(p[0], 255), rgba(p[1], 255), rgba(p[2], 255), rgba(p[3], 255)]
    } else {
        let avg = [0, 1, 2].map(|i| ((a[i] as u32 + b[i] as u32) >> 1) as u8);
        [rgba(a, 255), rgba(b, 255), rgba(avg, 255), if has_alpha { [0; 4] } else { [0, 0, 0, 255] }]
    };
    for (i, o) in out.iter_mut().enumerate() {
        *o = pal[index2(&block[4..8], i)];
    }
}

#[inline]
fn rgba(c: [u8; 3], a: u8) -> [u8; 4] {
    [c[0], c[1], c[2], a]
}

/// The BC2/BC3 colour block (always four colours) into the RGB of `out`.
fn bc23_color(block: &[u8], out: &mut [[u8; 4]; 16]) {
    let pal = palette4(u16::from_le_bytes([block[0], block[1]]), u16::from_le_bytes([block[2], block[3]]));
    for (i, o) in out.iter_mut().enumerate() {
        let c = pal[index2(&block[4..8], i)];
        *o = rgba(c, 0);
    }
}

/// BC2: 4 bits of explicit alpha per texel, then a four-colour block.
pub(crate) fn bc2(block: &[u8; 16], out: &mut [[u8; 4]; 16]) {
    bc23_color(&block[8..16], out);
    for (i, o) in out.iter_mut().enumerate() {
        let a = (block[i >> 1] >> ((i & 1) * 4)) & 0xf;
        o[3] = a * 17;
    }
}

/// The eight interpolated alpha values of a BC3 alpha block.
fn bc3_alpha_palette(a0: u8, a1: u8) -> [u8; 8] {
    let (x, y) = (a0 as u32, a1 as u32);
    let mut p = [a0, a1, 0, 0, 0, 0, 0, 0];
    if a0 > a1 {
        for i in 0..6u32 {
            p[2 + i as usize] = ((x * (6 - i) + y * (1 + i)) / 7) as u8;
        }
    } else {
        for i in 0..4u32 {
            p[2 + i as usize] = ((x * (4 - i) + y * (1 + i)) / 5) as u8;
        }
        p[6] = 0;
        p[7] = 255;
    }
    p
}

/// The 3-bit index of texel `i` in the 48 index bits of a BC3/BC4/BC5 alpha or channel block.
#[inline]
fn index3(block: &[u8], i: usize) -> usize {
    let v = u64::from_le_bytes([block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7]]);
    ((v >> (16 + 3 * i)) & 7) as usize
}

/// BC3: a BC4-style alpha block, then a four-colour block.
pub(crate) fn bc3(block: &[u8; 16], out: &mut [[u8; 4]; 16]) {
    bc23_color(&block[8..16], out);
    let pal = bc3_alpha_palette(block[0], block[1]);
    for (i, o) in out.iter_mut().enumerate() {
        o[3] = pal[index3(&block[0..8], i)];
    }
}

/// The eight values of a BC4/BC5 channel block. The endpoints compare as stored; the SNORM form maps -128 to -1
/// like -127 and the other values to `v / 127`.
fn bc4_palette(b: &[u8], signed: bool) -> [f32; 8] {
    let conv = |v: u8| {
        if signed {
            (v as i8 as f32 / 127.0).max(-1.0)
        } else {
            v as f32 / 255.0
        }
    };
    let (r0, r1) = (conv(b[0]), conv(b[1]));
    let wide = if signed { (b[0] as i8) > (b[1] as i8) } else { b[0] > b[1] };
    let mut p = [r0, r1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    if wide {
        for i in 0..6 {
            p[2 + i] = (r0 * (6 - i) as f32 + r1 * (1 + i) as f32) / 7.0;
        }
    } else {
        for i in 0..4 {
            p[2 + i] = (r0 * (4 - i) as f32 + r1 * (1 + i) as f32) / 5.0;
        }
        p[6] = if signed { -1.0 } else { 0.0 };
        p[7] = 1.0;
    }
    p
}

/// BC4: one channel.
pub(crate) fn bc4(block: &[u8], signed: bool, out: &mut [f32; 16]) {
    let pal = bc4_palette(block, signed);
    for (i, o) in out.iter_mut().enumerate() {
        *o = pal[index3(block, i)];
    }
}

/// BC5: two BC4 channel blocks.
pub(crate) fn bc5(block: &[u8; 16], signed: bool, out: &mut [[f32; 2]; 16]) {
    for c in 0..2 {
        let half = &block[c * 8..c * 8 + 8];
        let pal = bc4_palette(half, signed);
        for (i, o) in out.iter_mut().enumerate() {
            o[c] = pal[index3(half, i)];
        }
    }
}

/// Interpolation weights for 2, 3 and 4 index bits (out of 64).
const WEIGHTS2: [u32; 4] = [0, 21, 43, 64];
const WEIGHTS3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
#[rustfmt::skip]
const WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Weight for `index` out of `index_bits` (2 to 4) bits.
fn weight(index_bits: u32, index: u32) -> u32 {
    match index_bits {
        2 => WEIGHTS2[(index & 3) as usize],
        3 => WEIGHTS3[(index & 7) as usize],
        _ => WEIGHTS4[(index & 15) as usize],
    }
}

/// Subset of texel `i` in two-subset partition `p`.
#[inline]
fn subset2(p: usize, i: usize) -> usize {
    ((PARTITIONS2[p & 63] >> (2 * i)) & 3) as usize
}

/// Subset of texel `i` in three-subset partition `p`.
#[inline]
fn subset3(p: usize, i: usize) -> usize {
    ((PARTITIONS3[p & 63] >> (2 * i)) & 3) as usize
}

/// Bits `a..=b` of the block as one value; a first bit above the last one reads the range reversed.
fn field(v: u128, a: u32, b: u32) -> u32 {
    if a <= b {
        bits(v, a, b - a + 1)
    } else {
        let n = a - b + 1;
        bits(v, b, n).reverse_bits() >> (32 - n)
    }
}

/// Sign-extends the low `n` bits of `x`.
#[inline]
fn sign_extend(x: i32, n: u32) -> i32 {
    (x << (32 - n)) >> (32 - n)
}

/// BC6H mode in CTS numbering (see `BC6H_FIELDS`), or `None` for the four reserved codes.
fn bc6h_mode(b0: u8) -> Option<usize> {
    if matches!(b0 & 0x1f, 0x13 | 0x17 | 0x1b | 0x1f) {
        return None;
    }
    let sel = ((b0 >> 2) & 7) as usize;
    Some(match b0 & 3 {
        0 => 0,
        1 => 1,
        2 => 2 + sel,
        _ => 10 + sel,
    })
}

/// Scales a decoded endpoint to the 16-bit working range.
fn bc6h_unquantize(x: i32, ep_bits: u32, signed: bool) -> i32 {
    if signed {
        if ep_bits >= 16 {
            return x;
        }
        let (neg, m) = if x < 0 { (true, -x) } else { (false, x) };
        let m = if m == 0 {
            0
        } else if m >= (1 << (ep_bits - 1)) - 1 {
            0x7fff
        } else {
            ((m << 15) + 0x4000) >> (ep_bits - 1)
        };
        if neg {
            -m
        } else {
            m
        }
    } else if ep_bits >= 15 {
        x
    } else if x == 0 {
        0
    } else if x == (1 << ep_bits) - 1 {
        0xffff
    } else {
        ((x << 15) + 0x4000) >> (ep_bits - 1)
    }
}

/// Converts an interpolated 16-bit working value to half-float bits (sign and magnitude for SFLOAT).
fn bc6h_finish(x: i32, signed: bool) -> u16 {
    if signed {
        if x < 0 {
            // A magnitude that rounds to zero stays +0, like the reference decoder.
            match (-x * 31) >> 5 {
                0 => 0,
                m => m as u16 | 0x8000,
            }
        } else {
            ((x * 31) >> 5) as u16
        }
    } else {
        ((x * 31) / 64) as u16
    }
}

/// BC6H. The reserved mode codes decode to black.
pub(crate) fn bc6h(block: &[u8; 16], signed: bool, out: &mut [[f32; 3]; 16]) {
    let v = block128(block);
    let Some(mode) = bc6h_mode(block[0]) else {
        *out = [[0.0; 3]; 16];
        return;
    };
    let two_regions = mode < 10;
    let part = if two_regions { bits(v, 77, 5) as usize } else { 0 };
    // Raw endpoint values assembled from their scattered bit fields: ep[component][endpoint].
    let mut ep = [[0i32; 4]; 3];
    for &(c, e, a, b, shift) in BC6H_FIELDS[mode] {
        ep[c as usize][e as usize] |= (field(v, a as u32, b as u32) << shift) as i32;
    }
    let eb = BC6H_EP_BITS[mode] as u32;
    let n_ep = if two_regions { 4 } else { 2 };
    let delta = BC6H_DELTA_BITS[mode];
    let transformed = mode != 9 && mode != 10;
    let mask = (1i32 << eb) - 1;
    for c in 0..3 {
        if signed {
            ep[c][0] = sign_extend(ep[c][0], eb);
        }
        if transformed {
            for e in 1..n_ep {
                let d = sign_extend(ep[c][e], delta[c] as u32);
                ep[c][e] = ep[c][0].wrapping_add(d) & mask;
            }
        }
        if signed {
            for e in 1..4 {
                ep[c][e] = sign_extend(ep[c][e], eb);
            }
        }
        for e in 0..n_ep {
            ep[c][e] = bc6h_unquantize(ep[c][e], eb, signed);
        }
    }
    let index_bits = if two_regions { 3 } else { 4 };
    let mut off = if two_regions { 82 } else { 65 };
    for (i, o) in out.iter_mut().enumerate() {
        let subset = if two_regions { subset2(part, i) } else { 0 };
        let anchor = if subset == 0 { 0 } else { ANCHOR2[part] as usize };
        let n = if i == anchor { index_bits - 1 } else { index_bits };
        let w = weight(index_bits, bits(v, off, n)) as i32;
        off += n;
        let mut texel = [0.0f32; 3];
        for c in 0..3 {
            let (a, b) = (ep[c][2 * subset], ep[c][2 * subset + 1]);
            let x = ((64 - w) * a + w * b + 32) >> 6;
            texel[c] = half_to_f32(bc6h_finish(x, signed));
        }
        *o = texel;
    }
}

/// BC7. The reserved mode (first byte zero) decodes to transparent black.
pub(crate) fn bc7(block: &[u8; 16], out: &mut [[u8; 4]; 16]) {
    const SUBSETS: [usize; 8] = [3, 2, 3, 2, 1, 1, 1, 2];
    const PARTITION_BITS: [u32; 8] = [4, 6, 6, 6, 0, 0, 0, 6];
    // Endpoint bits of r, g, b, a and the p-bits per endpoint (mode 1: per subset).
    const EP_BITS: [[u32; 5]; 8] = [
        [4, 4, 4, 0, 1],
        [6, 6, 6, 0, 1],
        [5, 5, 5, 0, 0],
        [7, 7, 7, 0, 1],
        [5, 5, 5, 6, 0],
        [7, 7, 7, 8, 0],
        [7, 7, 7, 7, 1],
        [5, 5, 5, 5, 1],
    ];
    const INDEX_BITS: [u32; 8] = [3, 3, 2, 2, 2, 2, 4, 2];

    let v = block128(block);
    let mode = block[0].trailing_zeros() as usize;
    if mode >= 8 {
        *out = [[0; 4]; 16];
        return;
    }
    let subsets = SUBSETS[mode];
    let mut off = mode as u32 + 1;
    let part = bits(v, off, PARTITION_BITS[mode]) as usize;
    off += PARTITION_BITS[mode];
    let (mut rotation, mut idx_mode) = (0, 0);
    if mode == 4 || mode == 5 {
        rotation = bits(v, off, 2);
        off += 2;
        if mode == 4 {
            idx_mode = bits(v, off, 1);
            off += 1;
        }
    }
    // Raw endpoint fields: all red values first, then green, blue, alpha and the p-bits.
    let n_ep = subsets * 2;
    let mut ep = [[0u32; 5]; 6];
    for c in 0..5 {
        for e in 0..n_ep {
            if mode == 1 && c == 4 && e > 1 {
                continue;
            }
            let n = EP_BITS[mode][c];
            ep[e][c] = bits(v, off, n);
            off += n;
        }
    }
    let pbits = EP_BITS[mode][4];
    if pbits > 0 {
        for e in 0..n_ep {
            // Mode 1 shares one p-bit between the two endpoints of a subset.
            let p = if mode == 1 { ep[e >> 1][4] } else { ep[e][4] };
            for c in 0..4 {
                ep[e][c] = (ep[e][c] << 1) | p;
            }
        }
    }
    for e in 0..n_ep {
        for c in 0..4 {
            let total = EP_BITS[mode][c] + pbits;
            if mode < 4 && c == 3 {
                ep[e][3] = 255;
            } else if total > 0 {
                let x = ep[e][c] << (8 - total);
                ep[e][c] = x | (x >> total);
            }
        }
    }
    let color_idx_bits = INDEX_BITS[mode] + idx_mode;
    let alpha_idx_bits = match mode {
        4 => 3 - idx_mode,
        5 => 2,
        _ => color_idx_bits,
    };
    let mut color_off = off + if mode == 4 && idx_mode == 1 { 31 } else { 0 };
    let mut alpha_off = off + if mode == 5 || (mode == 4 && idx_mode == 0) { 31 } else { 0 };
    for (i, o) in out.iter_mut().enumerate() {
        let (subset, anchor) = match subsets {
            2 => {
                let s = subset2(part, i);
                (s, if s == 1 { ANCHOR2[part & 63] as usize } else { 0 })
            }
            3 => {
                let s = subset3(part, i);
                (
                    s,
                    match s {
                        1 => ANCHOR3_SECOND[part & 63] as usize,
                        2 => ANCHOR3_THIRD[part & 63] as usize,
                        _ => 0,
                    },
                )
            }
            _ => (0, 0),
        };
        let is_anchor = anchor == i;
        let cn = color_idx_bits - is_anchor as u32;
        let an = alpha_idx_bits - is_anchor as u32;
        let ci = bits(v, color_off, cn);
        let ai = if mode == 4 || mode == 5 { bits(v, alpha_off, an) } else { ci };
        color_off += cn;
        alpha_off += an;
        let (e0, e1) = (&ep[2 * subset], &ep[2 * subset + 1]);
        let lerp = |c: usize, idx: u32, ib: u32| {
            let w = weight(ib, idx);
            (((64 - w) * e0[c] + w * e1[c] + 32) >> 6) as u8
        };
        let (r, g, b) = (lerp(0, ci, color_idx_bits), lerp(1, ci, color_idx_bits), lerp(2, ci, color_idx_bits));
        let a = lerp(3, ai, alpha_idx_bits);
        *o = match rotation {
            1 => [a, g, b, r],
            2 => [r, a, b, g],
            3 => [r, g, a, b],
            _ => [r, g, b, a],
        };
    }
}

/// Two-subset partitions: 2 bits per texel (texel 0 lowest), the subset index of that texel.
#[rustfmt::skip]
const PARTITIONS2: [u32; 64] = [
    0x50505050, 0x40404040, 0x54545454, 0x54505040, 0x50404000, 0x55545450,
    0x55545040, 0x54504000, 0x50400000, 0x55555450, 0x55544000, 0x54400000,
    0x55555440, 0x55550000, 0x55555500, 0x55000000, 0x55150100, 0x00004054,
    0x15010000, 0x00405054, 0x00004050, 0x15050100, 0x05010000, 0x40505054,
    0x00404050, 0x05010100, 0x14141414, 0x05141450, 0x01155440, 0x00555500,
    0x15014054, 0x05414150, 0x44444444, 0x55005500, 0x11441144, 0x05055050,
    0x05500550, 0x11114444, 0x41144114, 0x44111144, 0x15055054, 0x01055040,
    0x05041050, 0x05455150, 0x14414114, 0x50050550, 0x41411414, 0x00141400,
    0x00041504, 0x00105410, 0x10541000, 0x04150400, 0x50410514, 0x41051450,
    0x05415014, 0x14054150, 0x41050514, 0x41505014, 0x40011554, 0x54150140,
    0x50505500, 0x00555050, 0x15151010, 0x54540404,
];

/// Three-subset partitions, same packing.
#[rustfmt::skip]
const PARTITIONS3: [u32; 64] = [
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050,
    0x5555a0a0, 0x5a5a5050, 0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090,
    0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250, 0xa5945040, 0x0a425054,
    0xa5a5a500, 0x55a0a0a0, 0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
    0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400, 0xa08585a0, 0xaa821414,
    0x50a4a450, 0x6a5a0200, 0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424,
    0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50, 0x500aa550, 0xaaaa4444,
    0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
    0xaa444444, 0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580,
    0xaa141414, 0x96960000, 0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000,
    0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254,
];

/// Anchor texel of the second subset of each two-subset partition.
#[rustfmt::skip]
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
    6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
];

/// Anchor texel of the second subset of each three-subset partition.
#[rustfmt::skip]
const ANCHOR3_SECOND: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3,
    3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
    8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15,
    3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
];

/// Anchor texel of the third subset of each three-subset partition.
#[rustfmt::skip]
const ANCHOR3_THIRD: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8,
    15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
    15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8,
    15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Layout of the endpoint fields of each BC6H mode in CTS numbering (spec modes 1 to 14 in the order of their
/// mode bits): (component 0..3 = r, g, b, endpoint 0..4, first bit, last bit, shift). A first bit above the last
/// bit means the range is stored in reverse order. `|` the extracted bits, shifted left by `shift`, into the value.
#[rustfmt::skip]
const BC6H_FIELDS: [&[(u8, u8, u8, u8, u8)]; 14] = [
    // mode 0
    &[
        (1, 2, 2, 2, 4), (2, 2, 3, 3, 4), (2, 3, 4, 4, 4), (0, 0, 5, 14, 0), (1, 0, 15, 24, 0),
        (2, 0, 25, 34, 0), (0, 1, 35, 39, 0), (1, 3, 40, 40, 4), (1, 2, 41, 44, 0), (1, 1, 45, 49, 0),
        (2, 3, 50, 50, 0), (1, 3, 51, 54, 0), (2, 1, 55, 59, 0), (2, 3, 60, 60, 1), (2, 2, 61, 64, 0),
        (0, 2, 65, 69, 0), (2, 3, 70, 70, 2), (0, 3, 71, 75, 0), (2, 3, 76, 76, 3),
    ],
    // mode 1
    &[
        (1, 2, 2, 2, 5), (1, 3, 3, 3, 4), (1, 3, 4, 4, 5), (0, 0, 5, 11, 0), (2, 3, 12, 12, 0),
        (2, 3, 13, 13, 1), (2, 2, 14, 14, 4), (1, 0, 15, 21, 0), (2, 2, 22, 22, 5), (2, 3, 23, 23, 2),
        (1, 2, 24, 24, 4), (2, 0, 25, 31, 0), (2, 3, 32, 32, 3), (2, 3, 33, 33, 5), (2, 3, 34, 34, 4),
        (0, 1, 35, 40, 0), (1, 2, 41, 44, 0), (1, 1, 45, 50, 0), (1, 3, 51, 54, 0), (2, 1, 55, 60, 0),
        (2, 2, 61, 64, 0), (0, 2, 65, 70, 0), (0, 3, 71, 76, 0),
    ],
    // mode 2
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 39, 0), (0, 0, 40, 40, 10),
        (1, 2, 41, 44, 0), (1, 1, 45, 48, 0), (1, 0, 49, 49, 10), (2, 3, 50, 50, 0), (1, 3, 51, 54, 0),
        (2, 1, 55, 58, 0), (2, 0, 59, 59, 10), (2, 3, 60, 60, 1), (2, 2, 61, 64, 0), (0, 2, 65, 69, 0),
        (2, 3, 70, 70, 2), (0, 3, 71, 75, 0), (2, 3, 76, 76, 3),
    ],
    // mode 3
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 38, 0), (0, 0, 39, 39, 10),
        (1, 3, 40, 40, 4), (1, 2, 41, 44, 0), (1, 1, 45, 49, 0), (1, 0, 50, 50, 10), (1, 3, 51, 54, 0),
        (2, 1, 55, 58, 0), (2, 0, 59, 59, 10), (2, 3, 60, 60, 1), (2, 2, 61, 64, 0), (0, 2, 65, 68, 0),
        (2, 3, 69, 69, 0), (2, 3, 70, 70, 2), (0, 3, 71, 74, 0), (1, 2, 75, 75, 4), (2, 3, 76, 76, 3),
    ],
    // mode 4
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 38, 0), (0, 0, 39, 39, 10),
        (2, 2, 40, 40, 4), (1, 2, 41, 44, 0), (1, 1, 45, 48, 0), (1, 0, 49, 49, 10), (2, 3, 50, 50, 0),
        (1, 3, 51, 54, 0), (2, 1, 55, 59, 0), (2, 0, 60, 60, 10), (2, 2, 61, 64, 0), (0, 2, 65, 68, 0),
        (2, 3, 69, 69, 1), (2, 3, 70, 70, 2), (0, 3, 71, 74, 0), (2, 3, 75, 75, 4), (2, 3, 76, 76, 3),
    ],
    // mode 5
    &[
        (0, 0, 5, 13, 0), (2, 2, 14, 14, 4), (1, 0, 15, 23, 0), (1, 2, 24, 24, 4), (2, 0, 25, 33, 0),
        (2, 3, 34, 34, 4), (0, 1, 35, 39, 0), (1, 3, 40, 40, 4), (1, 2, 41, 44, 0), (1, 1, 45, 49, 0),
        (2, 3, 50, 50, 0), (1, 3, 51, 54, 0), (2, 1, 55, 59, 0), (2, 3, 60, 60, 1), (2, 2, 61, 64, 0),
        (0, 2, 65, 69, 0), (2, 3, 70, 70, 2), (0, 3, 71, 75, 0), (2, 3, 76, 76, 3),
    ],
    // mode 6
    &[
        (0, 0, 5, 12, 0), (1, 3, 13, 13, 4), (2, 2, 14, 14, 4), (1, 0, 15, 22, 0), (2, 3, 23, 23, 2),
        (1, 2, 24, 24, 4), (2, 0, 25, 32, 0), (2, 3, 33, 33, 3), (2, 3, 34, 34, 4), (0, 1, 35, 40, 0),
        (1, 2, 41, 44, 0), (1, 1, 45, 49, 0), (2, 3, 50, 50, 0), (1, 3, 51, 54, 0), (2, 1, 55, 59, 0),
        (2, 3, 60, 60, 1), (2, 2, 61, 64, 0), (0, 2, 65, 70, 0), (0, 3, 71, 76, 0),
    ],
    // mode 7
    &[
        (0, 0, 5, 12, 0), (2, 3, 13, 13, 0), (2, 2, 14, 14, 4), (1, 0, 15, 22, 0), (1, 2, 23, 23, 5),
        (1, 2, 24, 24, 4), (2, 0, 25, 32, 0), (1, 3, 33, 33, 5), (2, 3, 34, 34, 4), (0, 1, 35, 39, 0),
        (1, 3, 40, 40, 4), (1, 2, 41, 44, 0), (1, 1, 45, 50, 0), (1, 3, 51, 54, 0), (2, 1, 55, 59, 0),
        (2, 3, 60, 60, 1), (2, 2, 61, 64, 0), (0, 2, 65, 69, 0), (2, 3, 70, 70, 2), (0, 3, 71, 75, 0),
        (2, 3, 76, 76, 3),
    ],
    // mode 8
    &[
        (0, 0, 5, 12, 0), (2, 3, 13, 13, 1), (2, 2, 14, 14, 4), (1, 0, 15, 22, 0), (2, 2, 23, 23, 5),
        (1, 2, 24, 24, 4), (2, 0, 25, 32, 0), (2, 3, 33, 33, 5), (2, 3, 34, 34, 4), (0, 1, 35, 39, 0),
        (1, 3, 40, 40, 4), (1, 2, 41, 44, 0), (1, 1, 45, 49, 0), (2, 3, 50, 50, 0), (1, 3, 51, 54, 0),
        (2, 1, 55, 60, 0), (2, 2, 61, 64, 0), (0, 2, 65, 69, 0), (2, 3, 70, 70, 2), (0, 3, 71, 75, 0),
        (2, 3, 76, 76, 3),
    ],
    // mode 9
    &[
        (0, 0, 5, 10, 0), (1, 3, 11, 11, 4), (2, 3, 12, 13, 0), (2, 2, 14, 14, 4), (1, 0, 15, 20, 0),
        (1, 2, 21, 21, 5), (2, 2, 22, 22, 5), (2, 3, 23, 23, 2), (1, 2, 24, 24, 4), (2, 0, 25, 30, 0),
        (1, 3, 31, 31, 5), (2, 3, 32, 32, 3), (2, 3, 33, 33, 5), (2, 3, 34, 34, 4), (0, 1, 35, 40, 0),
        (1, 2, 41, 44, 0), (1, 1, 45, 50, 0), (1, 3, 51, 54, 0), (2, 1, 55, 60, 0), (2, 2, 61, 64, 0),
        (0, 2, 65, 70, 0), (0, 3, 71, 76, 0),
    ],
    // mode 10
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 44, 0), (1, 1, 45, 54, 0),
        (2, 1, 55, 64, 0),
    ],
    // mode 11
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 43, 0), (0, 0, 44, 44, 10),
        (1, 1, 45, 53, 0), (1, 0, 54, 54, 10), (2, 1, 55, 63, 0), (2, 0, 64, 64, 10),
    ],
    // mode 12
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 42, 0), (0, 0, 44, 43, 10),
        (1, 1, 45, 52, 0), (1, 0, 54, 53, 10), (2, 1, 55, 62, 0), (2, 0, 64, 63, 10),
    ],
    // mode 13
    &[
        (0, 0, 5, 14, 0), (1, 0, 15, 24, 0), (2, 0, 25, 34, 0), (0, 1, 35, 38, 0), (0, 0, 44, 39, 10),
        (1, 1, 45, 48, 0), (1, 0, 54, 49, 10), (2, 1, 55, 58, 0), (2, 0, 64, 59, 10),
    ],
];

/// Endpoint precision of each BC6H mode in bits.
const BC6H_EP_BITS: [u8; 14] = [10, 7, 11, 11, 11, 9, 8, 8, 8, 6, 10, 11, 12, 16];

/// Bits of the signed delta of the r, g and b endpoints 1 to 3 in the delta-coded modes.
#[rustfmt::skip]
const BC6H_DELTA_BITS: [[u8; 3]; 14] = [
    [5, 5, 5],
    [6, 6, 6],
    [5, 4, 4],
    [4, 5, 4],
    [4, 4, 5],
    [5, 5, 5],
    [6, 5, 5],
    [5, 6, 5],
    [5, 5, 6],
    [6, 6, 6],
    [10, 10, 10],
    [9, 9, 9],
    [8, 8, 8],
    [4, 4, 4],
];
