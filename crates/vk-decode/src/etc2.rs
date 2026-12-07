//! ETC2 and EAC block decoders.
//!
//! ETC2 colour blocks decode to 8-bit RGBA (so the SRGB variants can hand out the encoded values untouched), EAC
//! blocks to `f32`. The 64-bit colour and EAC words are big-endian; the 16 texels are stored column by column,
//! which is why the pixel number `n` below is `x * 4 + y`.

/// ETC1/individual/differential intensity modifiers per table code, ordered by the pixel's (msb, lsb) bits.
#[rustfmt::skip]
const MODIFIERS: [[i32; 4]; 8] = [
    [2, 8, -2, -8], [5, 17, -5, -17], [9, 29, -9, -29], [13, 42, -13, -42],
    [18, 60, -18, -60], [24, 80, -24, -80], [33, 106, -33, -106], [47, 183, -47, -183],
];

/// Distances of the T and H modes.
const DISTANCES: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];

/// EAC modifier tables, ordered by the 3-bit pixel index.
#[rustfmt::skip]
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

#[inline]
fn ext4(x: u32) -> i32 {
    ((x << 4) | x) as i32
}

#[inline]
fn ext5(x: u32) -> i32 {
    ((x << 3) | (x >> 2)) as i32
}

#[inline]
fn ext6(x: u32) -> i32 {
    ((x << 2) | (x >> 4)) as i32
}

#[inline]
fn ext7(x: u32) -> i32 {
    ((x << 1) | (x >> 6)) as i32
}

/// Sign-extends a 3-bit two's complement value.
#[inline]
fn sext3(x: u32) -> i32 {
    ((x as i32) << 29) >> 29
}

#[inline]
fn clamp255(x: i32) -> i32 {
    x.clamp(0, 255)
}

/// Bits `lo..=hi` (at most 32) of a 64-bit word.
#[inline]
fn field(w: u64, lo: u32, hi: u32) -> u32 {
    ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32
}

#[inline]
fn bit(w: u64, n: u32) -> u32 {
    ((w >> n) & 1) as u32
}

/// Decodes one ETC2 colour word into `out`. With `punch` the block is of the RGB8A1 kind: the opaque bit then
/// replaces the individual/differential bit, a clear opaque bit makes pixels with index 2 transparent black, and
/// the colour modifier of indices 0 and 2 becomes zero.
fn color_block(w: u64, punch: bool, out: &mut [[u8; 4]; 16]) {
    let opaque_or_diff = bit(w, 33);
    let (br, bg, bb) = (field(w, 59, 63) as i32, field(w, 51, 55) as i32, field(w, 43, 47) as i32);
    let (dr, dg, db) = (sext3(field(w, 56, 58)), sext3(field(w, 48, 50)), sext3(field(w, 40, 42)));
    let in_range = |v: i32| (0..=31).contains(&v);
    let transparent = punch && opaque_or_diff == 0;

    if !punch && opaque_or_diff == 0 || (in_range(br + dr) && in_range(bg + dg) && in_range(bb + db)) {
        // Individual (two 4-bit colours) or differential (5-bit colour plus 3-bit delta) mode.
        let flip = bit(w, 32) != 0;
        let table = [field(w, 37, 39) as usize, field(w, 34, 36) as usize];
        let base: [[i32; 3]; 2] = if !punch && opaque_or_diff == 0 {
            [
                [ext4(field(w, 60, 63)), ext4(field(w, 52, 55)), ext4(field(w, 44, 47))],
                [ext4(field(w, 56, 59)), ext4(field(w, 48, 51)), ext4(field(w, 40, 43))],
            ]
        } else {
            [
                [ext5(br as u32), ext5(bg as u32), ext5(bb as u32)],
                [ext5((br + dr) as u32), ext5((bg + dg) as u32), ext5((bb + db) as u32)],
            ]
        };
        for n in 0..16u32 {
            let (x, y) = (n / 4, n % 4);
            let sub = ((if flip { y } else { x }) >= 2) as usize;
            let idx = ((bit(w, 16 + n) << 1) | bit(w, n)) as usize;
            let o = &mut out[(y * 4 + x) as usize];
            if transparent && idx == 2 {
                *o = [0; 4];
                continue;
            }
            let m = if transparent && idx == 0 { 0 } else { MODIFIERS[table[sub]][idx] };
            *o = [
                clamp255(base[sub][0] + m) as u8,
                clamp255(base[sub][1] + m) as u8,
                clamp255(base[sub][2] + m) as u8,
                255,
            ];
        }
    } else if !in_range(br + dr) || !in_range(bg + dg) {
        // T mode (red overflows) or H mode (green overflows): four paint colours.
        let paint: [[i32; 3]; 4] = if !in_range(br + dr) {
            let c0 = [ext4((field(w, 59, 60) << 2) | field(w, 56, 57)), ext4(field(w, 52, 55)), ext4(field(w, 48, 51))];
            let c2 = [ext4(field(w, 44, 47)), ext4(field(w, 40, 43)), ext4(field(w, 36, 39))];
            let dist = DISTANCES[((field(w, 34, 35) << 1) | bit(w, 32)) as usize];
            [c0, c2.map(|c| clamp255(c + dist)), c2, c2.map(|c| clamp255(c - dist))]
        } else {
            let c0 = [
                ext4(field(w, 59, 62)),
                ext4((field(w, 56, 58) << 1) | bit(w, 52)),
                ext4((bit(w, 51) << 3) | field(w, 47, 49)),
            ];
            let c1 = [ext4(field(w, 43, 46)), ext4(field(w, 39, 42)), ext4(field(w, 35, 38))];
            let key = |c: [i32; 3]| (c[0] << 16) | (c[1] << 8) | c[2];
            let dist = DISTANCES[((bit(w, 34) << 2) | (bit(w, 32) << 1) | (key(c0) >= key(c1)) as u32) as usize];
            [
                c0.map(|c| clamp255(c + dist)),
                c0.map(|c| clamp255(c - dist)),
                c1.map(|c| clamp255(c + dist)),
                c1.map(|c| clamp255(c - dist)),
            ]
        };
        for n in 0..16u32 {
            let (x, y) = (n / 4, n % 4);
            let idx = ((bit(w, 16 + n) << 1) | bit(w, n)) as usize;
            let o = &mut out[(y * 4 + x) as usize];
            *o = if transparent && idx == 2 {
                [0; 4]
            } else {
                [paint[idx][0] as u8, paint[idx][1] as u8, paint[idx][2] as u8, 255]
            };
        }
    } else {
        // Planar mode: bilinear blend of the origin, horizontal and vertical colours.
        let ro = ext6(field(w, 57, 62));
        let go = ext7((bit(w, 56) << 6) | field(w, 49, 54));
        let bo = ext6((bit(w, 48) << 5) | (field(w, 43, 44) << 3) | field(w, 39, 41));
        let rh = ext6((field(w, 34, 38) << 1) | bit(w, 32));
        let gh = ext7(field(w, 25, 31));
        let bh = ext6(field(w, 19, 24));
        let rv = ext6(field(w, 13, 18));
        let gv = ext7(field(w, 6, 12));
        let bv = ext6(field(w, 0, 5));
        for y in 0..4i32 {
            for x in 0..4i32 {
                let f = |o: i32, h: i32, v: i32| clamp255((x * (h - o) + y * (v - o) + 4 * o + 2) >> 2) as u8;
                out[(y * 4 + x) as usize] = [f(ro, rh, rv), f(go, gh, gv), f(bo, bh, bv), 255];
            }
        }
    }
}

/// ETC2 RGB8: opaque colour.
pub(crate) fn rgb8(block: &[u8], out: &mut [[u8; 4]; 16]) {
    color_block(be64(&block[0..8]), false, out);
}

/// ETC2 RGB8A1: colour with punch-through alpha.
pub(crate) fn rgb8_a1(block: &[u8], out: &mut [[u8; 4]; 16]) {
    color_block(be64(&block[0..8]), true, out);
}

/// ETC2 RGBA8: an EAC alpha block, then an ETC2 colour block.
pub(crate) fn rgba8(block: &[u8; 16], out: &mut [[u8; 4]; 16]) {
    color_block(be64(&block[8..16]), false, out);
    let w = be64(&block[0..8]);
    let (base, mult) = (field(w, 56, 63) as i32, field(w, 52, 55) as i32);
    let table = field(w, 48, 51) as usize;
    for n in 0..16u32 {
        let (x, y) = (n / 4, n % 4);
        let m = EAC_MODIFIERS[table][eac_index(w, n)];
        out[(y * 4 + x) as usize][3] = clamp255(base + mult * m) as u8;
    }
}

#[inline]
fn be64(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// The 3-bit modifier index of pixel number `n` (column-major) of an EAC word.
#[inline]
fn eac_index(w: u64, n: u32) -> usize {
    field(w, 45 - 3 * n, 47 - 3 * n) as usize
}

/// EAC R11: one 11-bit channel, as an UNORM value in [0, 1] or an SNORM value in [-1, 1].
pub(crate) fn eac_r11(block: &[u8], signed: bool, out: &mut [f32; 16]) {
    let w = be64(&block[0..8]);
    let mult = field(w, 52, 55) as i32;
    let table = field(w, 48, 51) as usize;
    let base = field(w, 56, 63) as i32;
    // A zero multiplier applies the modifier unscaled (one eighth of the step of multiplier one).
    let step = |m: i32| if mult != 0 { mult * m * 8 } else { m };
    for n in 0..16u32 {
        let (x, y) = (n / 4, n % 4);
        let m = EAC_MODIFIERS[table][eac_index(w, n)];
        out[(y * 4 + x) as usize] = if signed {
            let base = if base > 127 { base - 256 } else { base }.max(-127);
            ((base * 8 + step(m)).clamp(-1023, 1023)) as f32 / 1023.0
        } else {
            ((base * 8 + 4 + step(m)).clamp(0, 2047)) as f32 / 2047.0
        };
    }
}

/// EAC RG11: two EAC R11 blocks.
pub(crate) fn eac_rg11(block: &[u8; 16], signed: bool, out: &mut [[f32; 2]; 16]) {
    for c in 0..2 {
        let mut ch = [0.0f32; 16];
        eac_r11(&block[c * 8..c * 8 + 8], signed, &mut ch);
        for (o, v) in out.iter_mut().zip(ch) {
            o[c] = v;
        }
    }
}
