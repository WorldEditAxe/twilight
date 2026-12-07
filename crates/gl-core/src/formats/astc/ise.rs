//! ASTC integer sequence encoding (trits, quints, bits) and the unquantization of color endpoint values and
//! weights.

use std::sync::LazyLock;

/// Bits `[start, start + n)` of the 128-bit little-endian block (`n <= 32`); positions outside the block read 0.
pub(super) fn bits(b: &[u8], o: usize, start: i32, n: u32) -> u32 {
    let mut v = 0u32;
    for i in 0..n {
        let p = start + i as i32;
        if !(0..128).contains(&p) {
            continue;
        }
        v |= u32::from((b[o + (p as usize >> 3)] >> (p & 7)) & 1) << i;
    }
    v
}

/// A quantization range: `trits` / `quints` flag the base-3 / base-5 digit, `bits` the extra bits per value.
#[derive(Clone, Copy)]
pub(super) struct Range {
    pub(super) trits: bool,
    pub(super) quints: bool,
    pub(super) bits: u32,
}

pub(super) const fn rg(t: u32, q: u32, bits: u32) -> Range {
    Range { trits: t != 0, quints: q != 0, bits }
}

/// Quantization ranges in increasing order of levels (index = range number).
pub(super) const RANGES: [Range; 21] = [
    rg(0, 0, 1),
    rg(1, 0, 0),
    rg(0, 0, 2),
    rg(0, 1, 0),
    rg(1, 0, 1),
    rg(0, 0, 3),
    rg(0, 1, 1),
    rg(1, 0, 2),
    rg(0, 0, 4),
    rg(0, 1, 2),
    rg(1, 0, 3),
    rg(0, 0, 5),
    rg(0, 1, 3),
    rg(1, 0, 4),
    rg(0, 0, 6),
    rg(0, 1, 4),
    rg(1, 0, 5),
    rg(0, 0, 7),
    rg(0, 1, 5),
    rg(1, 0, 6),
    rg(0, 0, 8),
];

pub(super) fn ise_bit_count(n: u32, r: &Range) -> u32 {
    r.bits * n + if r.trits { (8 * n).div_ceil(5) } else { 0 } + if r.quints { (7 * n).div_ceil(3) } else { 0 }
}

pub(super) static TRITS: LazyLock<Vec<[u32; 5]>> = LazyLock::new(|| {
    let bit = |x: u32, i: u32| (x >> i) & 1;
    (0..256u32)
        .map(|t| {
            let (c, t3, t4);
            if (t >> 2) & 7 == 7 {
                c = (((t >> 5) & 7) << 2) | (t & 3);
                t4 = 2;
                t3 = 2;
            } else {
                c = t & 0x1f;
                if (t >> 5) & 3 == 3 {
                    t4 = 2;
                    t3 = bit(t, 7);
                } else {
                    t4 = bit(t, 7);
                    t3 = (t >> 5) & 3;
                }
            }
            let (t0, t1, t2);
            if c & 3 == 3 {
                t2 = 2;
                t1 = bit(c, 4);
                t0 = (bit(c, 3) << 1) | (bit(c, 2) & (1 - bit(c, 3)));
            } else if (c >> 2) & 3 == 3 {
                t2 = 2;
                t1 = 2;
                t0 = c & 3;
            } else {
                t2 = bit(c, 4);
                t1 = (c >> 2) & 3;
                t0 = (bit(c, 1) << 1) | (bit(c, 0) & (1 - bit(c, 1)));
            }
            [t0, t1, t2, t3, t4]
        })
        .collect()
});

pub(super) static QUINTS: LazyLock<Vec<[u32; 3]>> = LazyLock::new(|| {
    let bit = |x: u32, i: u32| (x >> i) & 1;
    (0..128u32)
        .map(|q| {
            let (q0, q1, q2);
            if (q >> 1) & 3 == 3 && (q >> 5) & 3 == 0 {
                q2 = (bit(q, 0) << 2) | ((bit(q, 4) & (1 - bit(q, 0))) << 1) | (bit(q, 3) & (1 - bit(q, 0)));
                q1 = 4;
                q0 = 4;
            } else {
                let c;
                if (q >> 1) & 3 == 3 {
                    q2 = 4;
                    c = (((q >> 3) & 3) << 3) | ((!(q >> 5) & 3) << 1) | bit(q, 0);
                } else {
                    q2 = (q >> 5) & 3;
                    c = q & 0x1f;
                }
                if c & 7 == 5 {
                    q1 = 4;
                    q0 = (c >> 3) & 3;
                } else {
                    q1 = (c >> 3) & 3;
                    q0 = c & 7;
                }
            }
            [q0, q1, q2]
        })
        .collect()
});

/// One integer-sequence-encoded value: the trit / quint digit and the plain bits.
#[derive(Clone, Copy)]
pub(super) struct Ise {
    pub(super) tq: u32,
    pub(super) m: u32,
}

/// Decodes `n` values of range `r` starting at bit `start`, reading bits through `get0(start, nbits)`.
pub(super) fn ise_decode(get0: &dyn Fn(i32, u32) -> u32, start: i32, n: u32, r: &Range) -> Vec<Ise> {
    let mut out: Vec<Ise> = Vec::with_capacity(n as usize);
    // Bits past the end of the sequence (the unused part of a partial trit / quint block) read as zero.
    let end = start + ise_bit_count(n, r) as i32;
    let get = |s: i32, k: u32| if s >= end { 0 } else { get0(s, k.min((end - s) as u32)) };
    let mut p = start;
    let nb = r.bits;
    if r.trits {
        // Blocks of 5 values: m0 T[1:0] m1 T[3:2] m2 T[4] m3 T[6:5] m4 T[7]
        while out.len() < n as usize {
            let mut m = [0u32; 5];
            let mut t = 0u32;
            let tb = [2u32, 2, 1, 2, 1];
            let mut tp = 0;
            for i in 0..5 {
                m[i] = get(p, nb);
                p += nb as i32;
                t |= get(p, tb[i]) << tp;
                p += tb[i] as i32;
                tp += tb[i];
            }
            let tr = TRITS[t as usize];
            for i in 0..5 {
                if out.len() < n as usize {
                    out.push(Ise { tq: tr[i], m: m[i] });
                }
            }
        }
    } else if r.quints {
        // Blocks of 3 values: m0 Q[2:0] m1 Q[4:3] m2 Q[6:5]
        while out.len() < n as usize {
            let mut m = [0u32; 3];
            let mut q = 0u32;
            let qb = [3u32, 2, 2];
            let mut qp = 0;
            for i in 0..3 {
                m[i] = get(p, nb);
                p += nb as i32;
                q |= get(p, qb[i]) << qp;
                p += qb[i] as i32;
                qp += qb[i];
            }
            let qt = QUINTS[q as usize];
            for i in 0..3 {
                if out.len() < n as usize {
                    out.push(Ise { tq: qt[i], m: m[i] });
                }
            }
        }
    } else {
        for _ in 0..n {
            out.push(Ise { tq: 0, m: get(p, nb) });
            p += nb as i32;
        }
    }
    out
}

/// Bit replication of an `n`-bit value to `to` bits.
pub(super) fn replicate(v: u32, n: u32, to: u32) -> u32 {
    if n == 0 {
        return 0;
    }
    let (mut r, mut have) = (0u32, 0u32);
    while have < to {
        r = (r << n) | v;
        have += n;
    }
    r >> (have - to)
}

/// Unquantizes a color endpoint value to 0..255.
pub(super) fn unquantize_color(v: Ise, r: &Range) -> i32 {
    if !r.trits && !r.quints {
        return replicate(v.m, r.bits, 8) as i32;
    }
    let a: u32 = if v.m & 1 != 0 { 0x1ff } else { 0 };
    let bit = |i: u32| (v.m >> i) & 1;
    let (mut bb, mut cc) = (0u32, 0u32);
    if r.trits {
        match r.bits {
            1 => cc = 204,
            2 => {
                let b = bit(1);
                bb = (b << 8) | (b << 4) | (b << 2) | (b << 1);
                cc = 93;
            }
            3 => {
                let (b, c) = (bit(1), bit(2));
                bb = (c << 8) | (b << 7) | (c << 3) | (b << 2) | (c << 1) | b;
                cc = 44;
            }
            4 => {
                let (b, c, d) = (bit(1), bit(2), bit(3));
                bb = (d << 8) | (c << 7) | (b << 6) | (d << 2) | (c << 1) | b;
                cc = 22;
            }
            5 => {
                let (b, c, d, e) = (bit(1), bit(2), bit(3), bit(4));
                bb = (e << 8) | (d << 7) | (c << 6) | (b << 5) | (e << 1) | d;
                cc = 11;
            }
            6 => {
                let (b, c, d, e, f) = (bit(1), bit(2), bit(3), bit(4), bit(5));
                bb = (f << 8) | (e << 7) | (d << 6) | (c << 5) | (b << 4) | f;
                cc = 5;
            }
            _ => {}
        }
    } else {
        match r.bits {
            1 => cc = 113,
            2 => {
                let b = bit(1);
                bb = (b << 8) | (b << 3) | (b << 2);
                cc = 54;
            }
            3 => {
                let (b, c) = (bit(1), bit(2));
                bb = (c << 8) | (b << 7) | (c << 2) | (b << 1) | c;
                cc = 26;
            }
            4 => {
                let (b, c, d) = (bit(1), bit(2), bit(3));
                bb = (d << 8) | (c << 7) | (b << 6) | (d << 1) | c;
                cc = 13;
            }
            5 => {
                let (b, c, d, e) = (bit(1), bit(2), bit(3), bit(4));
                bb = (e << 8) | (d << 7) | (c << 6) | (b << 5) | e;
                cc = 6;
            }
            _ => {}
        }
    }
    let mut t = v.tq * cc + bb;
    t ^= a;
    ((a & 0x80) | (t >> 2)) as i32
}

/// Unquantizes a weight to 0..64.
pub(super) fn unquantize_weight(v: Ise, r: &Range) -> i32 {
    let w: u32 = if !r.trits && !r.quints {
        replicate(v.m, r.bits, 6)
    } else if r.bits == 0 {
        if r.trits {
            [0, 32, 63][v.tq as usize]
        } else {
            [0, 16, 32, 47, 63][v.tq as usize]
        }
    } else {
        let a: u32 = if v.m & 1 != 0 { 0x7f } else { 0 };
        let bit = |i: u32| (v.m >> i) & 1;
        let (mut bb, mut cc) = (0u32, 0u32);
        if r.trits {
            match r.bits {
                1 => cc = 50,
                2 => {
                    let b = bit(1);
                    bb = (b << 6) | (b << 2) | b;
                    cc = 23;
                }
                3 => {
                    let (b, c) = (bit(1), bit(2));
                    bb = (c << 6) | (b << 5) | (c << 1) | b;
                    cc = 11;
                }
                _ => {}
            }
        } else {
            match r.bits {
                1 => cc = 28,
                2 => {
                    let b = bit(1);
                    bb = (b << 6) | (b << 1);
                    cc = 13;
                }
                _ => {}
            }
        }
        let mut t = v.tq * cc + bb;
        t ^= a;
        (a & 0x20) | (t >> 2)
    };
    if w > 32 {
        w as i32 + 1
    } else {
        w as i32
    }
}
