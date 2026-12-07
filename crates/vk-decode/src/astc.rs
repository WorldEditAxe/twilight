//! ASTC block decoder: LDR, sRGB and HDR profiles, 2D and 3D footprints.
//!
//! One block is 128 bits. The decoder follows the ASTC specification and matches the Vulkan CTS reference decoder
//! on valid blocks. A block it cannot decode becomes the error colour (magenta), either as a whole or, for an HDR
//! endpoint met in an LDR profile, texel by texel as the CTS decoder does.

use crate::common::half_to_f32;

/// Which profile a block is decoded for, and in which form the texels come out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// LDR, linear: UNORM16 results as `f32` in [0, 1].
    Unorm,
    /// LDR, sRGB: the encoded 8-bit values divided by 255 (the alpha channel is linear).
    Srgb,
    /// HDR: half-float results as `f32`.
    Hdr,
}

/// Most texels a block can hold (a 6x6x6 footprint); a 12x12 footprint has 144.
const MAX_TEXELS: usize = 216;

/// Colour of a block that cannot be decoded.
const ERROR_COLOR: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// Largest finite half-float, which replaces an infinity or NaN produced by an HDR interpolation.
const HALF_MAX_BITS: u16 = 0x7bff;

#[inline]
fn bit(v: u32, n: u32) -> u32 {
    (v >> n) & 1
}

/// Bits `lo..=hi` of a 32-bit value (fewer than 32 bits).
#[inline]
fn bits(v: u32, lo: u32, hi: u32) -> u32 {
    (v >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

/// Bits `lo..=hi` of the 128-bit block (at most 32 bits).
#[inline]
fn bits128(v: u128, lo: u32, hi: u32) -> u32 {
    ((v >> lo) & ((1u128 << (hi - lo + 1)) - 1)) as u32
}

/// Scales a `from`-bit value to `to` bits by repeating its bit pattern.
fn replicate(v: u32, from: u32, to: u32) -> u32 {
    if from == 0 {
        return 0;
    }
    let mut out = 0;
    let mut shift = to as i32 - from as i32;
    while shift > -(from as i32) {
        out |= if shift >= 0 { v << shift } else { v >> -shift };
        shift -= from as i32;
    }
    out
}

/// Sign-extends the low `n` bits of `v`.
#[inline]
fn sign_extend(v: i32, n: u32) -> i32 {
    (v << (32 - n)) >> (32 - n)
}

/// Sequential reader over a window of the block, zero beyond the end of the window. A backward window starts at
/// bit 127 and moves down, the way the weights are stored.
struct BitStream {
    bits: u128,
    pos: u32,
    len: u32,
}

impl BitStream {
    /// A window of `len` bits starting at bit `start`, read upwards.
    fn forward(block: u128, start: u32, len: u32) -> Self {
        BitStream { bits: block >> start, pos: 0, len }
    }

    /// A window of `len` bits ending at bit 127, read downwards; the first bit read is the least significant.
    fn backward(block: u128, len: u32) -> Self {
        BitStream { bits: block.reverse_bits(), pos: 0, len }
    }

    /// Takes the next `n` (at most 8) bits.
    fn take(&mut self, n: u32) -> u32 {
        let have = self.len.saturating_sub(self.pos).min(n);
        let value = if have == 0 { 0 } else { ((self.bits >> self.pos) & ((1u128 << have) - 1)) as u32 };
        self.pos += n;
        value
    }
}

/// Integer sequence encoding of a value list: plain bits, or trits or quints plus extra low bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ise {
    Trit(u32),
    Quint(u32),
    Plain(u32),
}

impl Ise {
    /// Bits taken by `n` values.
    fn total_bits(self, n: u32) -> u32 {
        match self {
            Ise::Trit(b) => (n * 8).div_ceil(5) + n * b,
            Ise::Quint(b) => (n * 7).div_ceil(3) + n * b,
            Ise::Plain(b) => n * b,
        }
    }
}

/// The ranges usable for colour endpoints, widest first.
const COLOR_ISE: [Ise; 17] = [
    Ise::Plain(8),
    Ise::Trit(6),
    Ise::Quint(5),
    Ise::Plain(7),
    Ise::Trit(5),
    Ise::Quint(4),
    Ise::Plain(6),
    Ise::Trit(4),
    Ise::Quint(3),
    Ise::Plain(5),
    Ise::Trit(3),
    Ise::Quint(2),
    Ise::Plain(4),
    Ise::Trit(2),
    Ise::Quint(1),
    Ise::Plain(3),
    Ise::Trit(1),
];

/// The widest range whose `n` values fit in `available` bits.
fn widest_ise(available: i32, n: u32) -> Ise {
    for ise in COLOR_ISE {
        if ise.total_bits(n) as i32 <= available {
            return ise;
        }
    }
    Ise::Trit(1)
}

/// One decoded sequence element: the low bits `m` and the trit or quint `tq` (zero for plain bits).
#[derive(Clone, Copy, Default)]
struct IseValue {
    m: u32,
    tq: u32,
}

/// Position and width of the five trit-code fields, in the order they are stored between the value bits.
const TRIT_FIELDS: [(u32, u32); 5] = [(0, 2), (2, 2), (4, 1), (5, 2), (7, 1)];
/// The same for the three quint-code fields.
const QUINT_FIELDS: [(u32, u32); 3] = [(0, 3), (3, 2), (5, 2)];

/// Reads `count` values of encoding `ise` from `s` into `dst`.
fn decode_ise(dst: &mut [IseValue], count: usize, s: &mut BitStream, ise: Ise) {
    let dst = &mut dst[..count];
    match ise {
        Ise::Plain(b) => {
            for d in dst {
                *d = IseValue { m: s.take(b), tq: 0 };
            }
        }
        Ise::Trit(b) => {
            for chunk in dst.chunks_mut(5) {
                let mut m = [0u32; 5];
                let mut code = 0;
                for (i, &(shift, width)) in TRIT_FIELDS.iter().enumerate().take(chunk.len()) {
                    m[i] = s.take(b);
                    code |= s.take(width) << shift;
                }
                let trits = TRITS[code as usize & 0xff];
                for (i, d) in chunk.iter_mut().enumerate() {
                    *d = IseValue { m: m[i], tq: trits[i] as u32 };
                }
            }
        }
        Ise::Quint(b) => {
            for chunk in dst.chunks_mut(3) {
                let mut m = [0u32; 3];
                let mut code = 0;
                for (i, &(shift, width)) in QUINT_FIELDS.iter().enumerate().take(chunk.len()) {
                    m[i] = s.take(b);
                    code |= s.take(width) << shift;
                }
                let quints = QUINTS[code as usize & 0x7f];
                for (i, d) in chunk.iter_mut().enumerate() {
                    *d = IseValue { m: m[i], tq: quints[i] as u32 };
                }
            }
        }
    }
}

/// How the first 11 bits of a block describe the weight grid.
enum BlockKind {
    /// Reserved block mode.
    Error,
    /// Constant colour block.
    VoidExtent,
    Normal(WeightGrid),
}

/// The weight grid of a normal block.
struct WeightGrid {
    /// Width, height and depth of the grid.
    size: [u32; 3],
    dual_plane: bool,
    ise: Ise,
}

impl WeightGrid {
    fn count(&self) -> u32 {
        self.size[0] * self.size[1] * self.size[2] * if self.dual_plane { 2 } else { 1 }
    }
}

/// The weight value encoding for the range code `r` (2 to 7) and high-precision flag `h`.
fn weight_ise(r: u32, h: bool) -> Ise {
    match (h, r) {
        (false, 2) => Ise::Plain(1),
        (false, 3) => Ise::Trit(0),
        (false, 4) => Ise::Plain(2),
        (false, 5) => Ise::Quint(0),
        (false, 6) => Ise::Trit(1),
        (false, _) => Ise::Plain(3),
        (true, 2) => Ise::Quint(1),
        (true, 3) => Ise::Trit(2),
        (true, 4) => Ise::Plain(4),
        (true, 5) => Ise::Quint(2),
        (true, 6) => Ise::Trit(3),
        (true, _) => Ise::Plain(5),
    }
}

/// Parses the block mode of a 2D block.
fn block_kind_2d(m: u32) -> BlockKind {
    if bits(m, 0, 8) == 0x1fc {
        return BlockKind::VoidExtent;
    }
    if (bits(m, 0, 1) == 0 && bits(m, 6, 8) == 7) || bits(m, 0, 3) == 0 {
        return BlockKind::Error;
    }
    let (r, w, h);
    if bits(m, 0, 1) == 0 {
        r = bit(m, 4) | (bit(m, 2) << 1) | (bit(m, 3) << 2);
        let a = bits(m, 5, 6);
        (w, h) = match bits(m, 7, 8) {
            0 => (12, a + 2),
            1 => (a + 2, 12),
            2 => (a + 6, bits(m, 9, 10) + 6),
            _ if bit(m, 5) != 0 => (10, 6),
            _ => (6, 10),
        };
    } else {
        r = bit(m, 4) | (bit(m, 0) << 1) | (bit(m, 1) << 2);
        let a = bits(m, 5, 6);
        let b = bits(m, 7, 8);
        (w, h) = match bits(m, 2, 3) {
            0 => (b + 4, a + 2),
            1 => (b + 8, a + 2),
            2 => (a + 2, b + 8),
            _ if bit(m, 8) != 0 => (bit(m, 7) + 2, a + 2),
            _ => (a + 2, bit(m, 7) + 6),
        };
    }
    let no_hd = bits(m, 0, 1) == 0 && bits(m, 7, 8) == 2;
    let high = !no_hd && bit(m, 9) != 0;
    let dual_plane = !no_hd && bit(m, 10) != 0;
    BlockKind::Normal(WeightGrid { size: [w, h, 1], dual_plane, ise: weight_ise(r, high) })
}

/// Parses the block mode of a 3D block.
fn block_kind_3d(m: u32) -> BlockKind {
    if bits(m, 0, 8) == 0x1fc {
        return BlockKind::VoidExtent;
    }
    if (bits(m, 0, 1) == 0 && bits(m, 5, 8) == 7) || bits(m, 0, 3) == 0 {
        return BlockKind::Error;
    }
    let (r, size);
    if bits(m, 0, 1) == 0 {
        r = bit(m, 4) | (bit(m, 2) << 1) | (bit(m, 3) << 2);
        let a = bits(m, 9, 10);
        let b = bits(m, 5, 6);
        size = match bits(m, 7, 8) {
            0 => [6, a + 2, b + 2],
            1 => [b + 2, 6, a + 2],
            2 => [b + 2, a + 2, 6],
            _ if bit(m, 5) != 0 => [2, 6, 2],
            _ if bit(m, 6) != 0 => [2, 2, 6],
            _ => [6, 2, 2],
        };
    } else {
        r = bit(m, 4) | (bit(m, 0) << 1) | (bit(m, 1) << 2);
        size = [bits(m, 5, 6) + 2, bits(m, 7, 8) + 2, bits(m, 2, 3) + 2];
    }
    let no_hd = bits(m, 0, 1) == 0 && bits(m, 7, 8) != 3;
    let high = !no_hd && bit(m, 9) != 0;
    let dual_plane = !no_hd && bit(m, 10) != 0;
    BlockKind::Normal(WeightGrid { size, dual_plane, ise: weight_ise(r, high) })
}

/// Writes the error colour to every texel.
fn fill_error(out: &mut [[f32; 4]]) {
    out.fill(ERROR_COLOR);
}

/// Converts a half-float bit pattern to `f32`, replacing infinities and NaNs by the largest finite half.
fn finite_half(h: u16) -> f32 {
    if (h >> 10) & 0x1f == 0x1f {
        half_to_f32(HALF_MAX_BITS)
    } else {
        half_to_f32(h)
    }
}

/// Constant colour block.
fn decode_void_extent(block: u128, mode: Mode, out: &mut [[f32; 4]]) {
    let extent = |lo: u32| bits128(block, lo, lo + 12);
    let (min_s, max_s, min_t, max_t) = (extent(12), extent(25), extent(38), extent(51));
    let unbounded = [min_s, max_s, min_t, max_t] == [0x1fff; 4];
    let is_hdr = bits128(block, 9, 9) != 0;
    if (mode != Mode::Hdr && is_hdr) || (!unbounded && (min_s >= max_s || min_t >= max_t)) {
        fill_error(out);
        return;
    }
    let channel = |c: u32| bits128(block, 64 + 16 * c, 79 + 16 * c);
    let color = match (mode, is_hdr) {
        (Mode::Srgb, _) => [0, 1, 2, 3].map(|c| (channel(c) >> 8) as f32 / 255.0),
        (_, true) => [0, 1, 2, 3].map(|c| finite_half(channel(c) as u16)),
        (_, false) => [0, 1, 2, 3].map(|c| channel(c) as f32 / 65535.0),
    };
    out.fill(color);
}

/// Colour endpoint modes of the partitions. `extra` is the position of the extra mode bits.
fn endpoint_modes(block: u128, partitions: usize, extra: u32) -> [u32; 4] {
    let mut modes = [0u32; 4];
    if partitions == 1 {
        modes[0] = bits128(block, 13, 16);
        return modes;
    }
    let selector = bits128(block, 23, 24);
    if selector == 0 {
        modes[..partitions].fill(bits128(block, 25, 28));
        return modes;
    }
    // Per-partition modes: a class bit each, then two low mode bits each, spilling below the weights.
    let at = |i: u32| {
        let pos = if i < 4 { 25 + i } else { extra + i - 4 };
        bits128(block, pos, pos)
    };
    for (p, mode) in modes.iter_mut().enumerate().take(partitions) {
        let p = p as u32;
        let class = selector - u32::from(at(p) == 0);
        let first = partitions as u32 + 2 * p;
        *mode = (class << 2) | (at(first + 1) << 1) | at(first);
    }
    modes
}

/// Number of integers a colour endpoint mode stores.
fn endpoint_value_count(mode: u32) -> usize {
    (mode as usize / 4 + 1) * 2
}

fn is_hdr_mode(mode: u32) -> bool {
    matches!(mode, 2 | 3 | 7 | 11 | 14 | 15)
}

/// Expands decoded colour endpoint values to 8 bits.
fn unquantize_endpoints(dst: &mut [i32], src: &[IseValue], ise: Ise) {
    match ise {
        Ise::Plain(b) => {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = replicate(s.m, b, 8) as i32;
            }
        }
        Ise::Trit(b) | Ise::Quint(b) => {
            let trit = matches!(ise, Ise::Trit(_));
            let case = (b * 2).saturating_sub(if trit { 2 } else { 1 }) as usize;
            const C: [u32; 11] = [204, 113, 93, 54, 44, 26, 22, 13, 11, 6, 5];
            for (d, s) in dst.iter_mut().zip(src) {
                let [a, b1, c, dd, e, f] = [0, 1, 2, 3, 4, 5].map(|i| bit(s.m, i));
                let spread = if a == 0 { 0 } else { 0x1ff };
                let extra = match case {
                    2 => (b1 << 8) | (b1 << 4) | (b1 << 2) | (b1 << 1),
                    3 => (b1 << 8) | (b1 << 3) | (b1 << 2),
                    4 => (c << 8) | (b1 << 7) | (c << 3) | (b1 << 2) | (c << 1) | b1,
                    5 => (c << 8) | (b1 << 7) | (c << 2) | (b1 << 1) | c,
                    6 => (dd << 8) | (c << 7) | (b1 << 6) | (dd << 2) | (c << 1) | b1,
                    7 => (dd << 8) | (c << 7) | (b1 << 6) | (dd << 1) | c,
                    8 => (e << 8) | (dd << 7) | (c << 6) | (b1 << 5) | (e << 1) | dd,
                    9 => (e << 8) | (dd << 7) | (c << 6) | (b1 << 5) | e,
                    10 => (f << 8) | (e << 7) | (dd << 6) | (c << 5) | (b1 << 4) | f,
                    _ => 0,
                };
                *d = ((((s.tq * C[case.min(10)] + extra) ^ spread) >> 2) | (spread & 0x80)) as i32;
            }
        }
    }
}

/// Moves one bit from `b` into the top of `a` (the signed "bit transfer" of the base-plus-offset modes).
fn transfer_signed(a: &mut i32, b: &mut i32) {
    *b >>= 1;
    *b |= *a & 0x80;
    *a >>= 1;
    *a &= 0x3f;
    if *a & 0x20 != 0 {
        *a -= 0x40;
    }
}

fn clamp_rgba(c: [i32; 4]) -> [i32; 4] {
    c.map(|x| x.clamp(0, 255))
}

/// The "blue contraction" of the direct modes.
fn blue_contract(r: i32, g: i32, b: i32, a: i32) -> [i32; 4] {
    [(r + b) >> 1, (g + b) >> 1, b, a]
}

/// HDR RGB with scale, endpoint mode 7. Returns the two endpoints in the 12-bit range.
fn hdr_mode7(v: [i32; 4]) -> ([i32; 4], [i32; 4]) {
    let v = v.map(|x| x as u32);
    let major_low = bit(v[1], 7) | (bit(v[2], 7) << 1);
    let major_high = bits(v[0], 6, 7);
    let major = if major_low != 3 {
        major_low
    } else if major_high != 3 {
        major_high
    } else {
        0
    };
    let mode = if major_low != 3 {
        major_high
    } else if major_high != 3 {
        4
    } else {
        5
    } as usize;

    // [red, green, blue, scale]
    let mut c = [bits(v[0], 0, 5), bits(v[1], 0, 4), bits(v[2], 0, 4), bits(v[3], 0, 4)];
    let x = [bit(v[1], 6), bit(v[1], 5), bit(v[2], 6), bit(v[2], 5), bit(v[3], 7), bit(v[3], 6), bit(v[3], 5)];
    // For each mode, the component (0 = r, 1 = g, 2 = b, 3 = scale) and bit position each extra bit goes to.
    const PLACE: [[(usize, u32); 7]; 6] = [
        [(0, 9), (0, 8), (0, 7), (0, 10), (0, 6), (3, 6), (3, 5)],
        [(0, 8), (1, 5), (0, 7), (2, 5), (0, 6), (0, 10), (0, 9)],
        [(0, 9), (0, 8), (0, 7), (0, 6), (3, 7), (3, 6), (3, 5)],
        [(0, 8), (1, 5), (0, 7), (2, 5), (0, 6), (3, 6), (3, 5)],
        [(1, 6), (1, 5), (2, 6), (2, 5), (0, 6), (0, 7), (3, 5)],
        [(1, 6), (1, 5), (2, 6), (2, 5), (0, 6), (3, 6), (3, 5)],
    ];
    for (bit_value, &(comp, shift)) in x.iter().zip(&PLACE[mode]) {
        c[comp] |= bit_value << shift;
    }
    const SHIFT: [u32; 6] = [1, 1, 2, 3, 4, 5];
    let [mut red, mut green, mut blue, scale] = c.map(|x| (x << SHIFT[mode]) as i32);
    if mode != 5 {
        green = red - green;
        blue = red - blue;
    }
    if major == 1 {
        std::mem::swap(&mut red, &mut green);
    } else if major == 2 {
        std::mem::swap(&mut red, &mut blue);
    }
    let clamp = |x: i32| x.clamp(0, 0xfff);
    (
        [clamp(red - scale), clamp(green - scale), clamp(blue - scale), 0x780],
        [clamp(red), clamp(green), clamp(blue), 0x780],
    )
}

/// HDR RGB, endpoint mode 11 (also the colour part of modes 14 and 15).
fn hdr_mode11(v: [i32; 6]) -> ([i32; 4], [i32; 4]) {
    let v = v.map(|x| x as u32);
    let major = (bit(v[5], 7) << 1) | bit(v[4], 7);
    if major == 3 {
        return (
            [(v[0] << 4) as i32, (v[2] << 4) as i32, (bits(v[4], 0, 6) << 5) as i32, 0x780],
            [(v[1] << 4) as i32, (v[3] << 4) as i32, (bits(v[5], 0, 6) << 5) as i32, 0x780],
        );
    }
    let mode = ((bit(v[3], 7) << 2) | (bit(v[2], 7) << 1) | bit(v[1], 7)) as usize;
    // [a, c, b0, b1, d0, d1]
    let mut f = [
        (bit(v[1], 6) << 8) | v[0],
        bits(v[1], 0, 5),
        bits(v[2], 0, 5),
        bits(v[3], 0, 5),
        bits(v[4], 0, 4),
        bits(v[5], 0, 4),
    ];
    let x = [bit(v[2], 6), bit(v[3], 6), bit(v[4], 6), bit(v[5], 6), bit(v[4], 5), bit(v[5], 5)];
    const A: usize = 0;
    const C: usize = 1;
    const B0: usize = 2;
    const B1: usize = 3;
    const D0: usize = 4;
    const D1: usize = 5;
    const PLACE: [[(usize, u32); 6]; 8] = [
        [(B0, 6), (B1, 6), (D0, 6), (D1, 6), (D0, 5), (D1, 5)],
        [(B0, 6), (B1, 6), (B0, 7), (B1, 7), (D0, 5), (D1, 5)],
        [(A, 9), (C, 6), (D0, 6), (D1, 6), (D0, 5), (D1, 5)],
        [(B0, 6), (B1, 6), (A, 9), (C, 6), (D0, 5), (D1, 5)],
        [(B0, 6), (B1, 6), (B0, 7), (B1, 7), (A, 9), (A, 10)],
        [(A, 9), (A, 10), (C, 7), (C, 6), (D0, 5), (D1, 5)],
        [(B0, 6), (B1, 6), (A, 11), (C, 6), (A, 9), (A, 10)],
        [(A, 9), (A, 10), (A, 11), (C, 6), (D0, 5), (D1, 5)],
    ];
    for (bit_value, &(field, shift)) in x.iter().zip(&PLACE[mode]) {
        f[field] |= bit_value << shift;
    }
    const D_BITS: [u32; 8] = [7, 6, 7, 6, 5, 6, 5, 6];
    let shift = (mode >> 1) as u32 ^ 3;
    let [a, c, b0, b1] = [f[A], f[C], f[B0], f[B1]].map(|x| (x << shift) as i32);
    let [d0, d1] = [f[D0], f[D1]].map(|x| sign_extend(x as i32, D_BITS[mode]) << shift);
    let clamp = |x: i32| x.clamp(0, 0xfff);
    let mut e0 = [clamp(a - c), clamp(a - b0 - c - d0), clamp(a - b1 - c - d1), 0x780];
    let mut e1 = [clamp(a), clamp(a - b0), clamp(a - b1), 0x780];
    if major == 1 {
        e0.swap(0, 1);
        e1.swap(0, 1);
    } else if major == 2 {
        e0.swap(0, 2);
        e1.swap(0, 2);
    }
    (e0, e1)
}

/// HDR RGB with HDR alpha, endpoint mode 15.
fn hdr_mode15(v: [i32; 8]) -> ([i32; 4], [i32; 4]) {
    let (mut e0, mut e1) = hdr_mode11([v[0], v[1], v[2], v[3], v[4], v[5]]);
    let mode = (((v[7] >> 7) & 1) << 1) | ((v[6] >> 7) & 1);
    let mut a0 = v[6] & 0x7f;
    let mut a1 = v[7] & 0x7f;
    if mode == 3 {
        e0[3] = a0 << 5;
        e1[3] = a1 << 5;
    } else {
        a0 |= (a1 << (mode + 1)) & 0x780;
        a1 &= 0x3f >> mode;
        a1 ^= 0x20 >> mode;
        a1 -= 0x20 >> mode;
        a0 <<= 4 - mode;
        a1 <<= 4 - mode;
        a1 = (a1 + a0).clamp(0, 0xfff);
        e0[3] = a0;
        e1[3] = a1;
    }
    (e0, e1)
}

/// Turns the unquantized integers of one partition into its two endpoint colours.
fn decode_endpoints(mode: u32, v: &[i32]) -> ([i32; 4], [i32; 4]) {
    let get = |i: usize| v.get(i).copied().unwrap_or(0);
    match mode {
        0 => ([get(0), get(0), get(0), 255], [get(1), get(1), get(1), 255]),
        1 => {
            let l0 = (get(0) >> 2) | (get(1) & 0xc0);
            let l1 = (l0 + (get(1) & 0x3f)).min(255);
            ([l0, l0, l0, 255], [l1, l1, l1, 255])
        }
        2 => {
            let ordered = get(1) >= get(0);
            let y0 = if ordered { get(0) << 4 } else { (get(1) << 4) + 8 };
            let y1 = if ordered { get(1) << 4 } else { (get(0) << 4) - 8 };
            ([y0, y0, y0, 0x780], [y1, y1, y1, 0x780])
        }
        3 => {
            let wide = get(0) & 0x80 != 0;
            let y0 = if wide {
                (((get(1) >> 5) & 7) << 9) | ((get(0) & 0x7f) << 2)
            } else {
                (((get(1) >> 4) & 15) << 8) | ((get(0) & 0x7f) << 1)
            };
            let d = if wide { (get(1) & 0x1f) << 2 } else { (get(1) & 0xf) << 1 };
            let y1 = (y0 + d).min(0xfff);
            ([y0, y0, y0, 0x780], [y1, y1, y1, 0x780])
        }
        4 => ([get(0), get(0), get(0), get(2)], [get(1), get(1), get(1), get(3)]),
        5 => {
            let (mut v0, mut v1, mut v2, mut v3) = (get(0), get(1), get(2), get(3));
            transfer_signed(&mut v1, &mut v0);
            transfer_signed(&mut v3, &mut v2);
            (clamp_rgba([v0, v0, v0, v2]), clamp_rgba([v0 + v1, v0 + v1, v0 + v1, v2 + v3]))
        }
        6 => (
            [(get(0) * get(3)) >> 8, (get(1) * get(3)) >> 8, (get(2) * get(3)) >> 8, 255],
            [get(0), get(1), get(2), 255],
        ),
        7 => hdr_mode7([get(0), get(1), get(2), get(3)]),
        8 => {
            if get(1) + get(3) + get(5) >= get(0) + get(2) + get(4) {
                ([get(0), get(2), get(4), 255], [get(1), get(3), get(5), 255])
            } else {
                (blue_contract(get(1), get(3), get(5), 255), blue_contract(get(0), get(2), get(4), 255))
            }
        }
        9 => {
            let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5) = (get(0), get(1), get(2), get(3), get(4), get(5));
            transfer_signed(&mut v1, &mut v0);
            transfer_signed(&mut v3, &mut v2);
            transfer_signed(&mut v5, &mut v4);
            if v1 + v3 + v5 >= 0 {
                (clamp_rgba([v0, v2, v4, 255]), clamp_rgba([v0 + v1, v2 + v3, v4 + v5, 255]))
            } else {
                (clamp_rgba(blue_contract(v0 + v1, v2 + v3, v4 + v5, 255)), clamp_rgba(blue_contract(v0, v2, v4, 255)))
            }
        }
        10 => (
            [(get(0) * get(3)) >> 8, (get(1) * get(3)) >> 8, (get(2) * get(3)) >> 8, get(4)],
            [get(0), get(1), get(2), get(5)],
        ),
        11 => hdr_mode11([get(0), get(1), get(2), get(3), get(4), get(5)]),
        12 => {
            if get(1) + get(3) + get(5) >= get(0) + get(2) + get(4) {
                ([get(0), get(2), get(4), get(6)], [get(1), get(3), get(5), get(7)])
            } else {
                (
                    clamp_rgba(blue_contract(get(1), get(3), get(5), get(7))),
                    clamp_rgba(blue_contract(get(0), get(2), get(4), get(6))),
                )
            }
        }
        13 => {
            let (mut v0, mut v1, mut v2, mut v3) = (get(0), get(1), get(2), get(3));
            let (mut v4, mut v5, mut v6, mut v7) = (get(4), get(5), get(6), get(7));
            transfer_signed(&mut v1, &mut v0);
            transfer_signed(&mut v3, &mut v2);
            transfer_signed(&mut v5, &mut v4);
            transfer_signed(&mut v7, &mut v6);
            if v1 + v3 + v5 >= 0 {
                (clamp_rgba([v0, v2, v4, v6]), clamp_rgba([v0 + v1, v2 + v3, v4 + v5, v6 + v7]))
            } else {
                (
                    clamp_rgba(blue_contract(v0 + v1, v2 + v3, v4 + v5, v6 + v7)),
                    clamp_rgba(blue_contract(v0, v2, v4, v6)),
                )
            }
        }
        14 => {
            let (mut e0, mut e1) = hdr_mode11([get(0), get(1), get(2), get(3), get(4), get(5)]);
            e0[3] = get(6);
            e1[3] = get(7);
            (e0, e1)
        }
        _ => hdr_mode15([get(0), get(1), get(2), get(3), get(4), get(5), get(6), get(7)]),
    }
}

/// Expands the decoded weight values to the range 0 to 64.
fn unquantize_weights(dst: &mut [u32; 64], src: &[IseValue], count: usize, ise: Ise) {
    let src = &src[..count];
    match ise {
        Ise::Plain(b) => {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = replicate(s.m, b, 6);
            }
        }
        Ise::Trit(b) | Ise::Quint(b) => {
            let case = (b * 2 + u32::from(matches!(ise, Ise::Quint(_)))) as usize;
            if case < 2 {
                const TRIT_MAP: [u32; 3] = [0, 32, 63];
                const QUINT_MAP: [u32; 5] = [0, 16, 32, 47, 63];
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = if case == 0 { TRIT_MAP[s.tq as usize % 3] } else { QUINT_MAP[s.tq as usize % 5] };
                }
            } else {
                const C: [u32; 5] = [50, 28, 23, 13, 11];
                for (d, s) in dst.iter_mut().zip(src) {
                    let [a, b1, c] = [0, 1, 2].map(|i| bit(s.m, i));
                    let spread = if a == 0 { 0 } else { 0x7f };
                    let extra = match case {
                        4 => (b1 << 6) | (b1 << 2) | b1,
                        5 => (b1 << 6) | (b1 << 1),
                        6 => (c << 6) | (b1 << 5) | (c << 1) | b1,
                        _ => 0,
                    };
                    *d = (((s.tq * C[(case - 2).min(4)] + extra) ^ spread) >> 2) | (spread & 0x20);
                }
            }
        }
    }
    for d in dst.iter_mut().take(count) {
        if *d > 32 {
            *d += 1;
        }
    }
}

/// The weight or weights of one texel: the colour plane weight and the second plane weight.
type TexelWeights = [u32; 2];

/// Spreads the weight grid over a 2D block by bilinear interpolation.
fn interpolate_2d(w: &[u32; 64], grid: &WeightGrid, dim: [u32; 3], out: &mut [TexelWeights]) {
    let planes = if grid.dual_plane { 2 } else { 1 };
    let (gw, gh) = (grid.size[0], grid.size[1]);
    let scale_x = (1024 + dim[0] / 2) / (dim[0] - 1);
    let scale_y = (1024 + dim[1] / 2) / (dim[1] - 1);
    for y in 0..dim[1] {
        for x in 0..dim[0] {
            let gx = (scale_x * x * (gw - 1) + 32) >> 6;
            let gy = (scale_y * y * (gh - 1) + 32) >> 6;
            let (jx, jy, fx, fy) = (gx >> 4, gy >> 4, gx & 15, gy & 15);
            let w11 = (fx * fy + 8) >> 4;
            let w10 = fy - w11;
            let w01 = fx - w11;
            let w00 = 16 + w11 - fx - fy;
            let i00 = jy * gw + jx;
            let idx = [i00, i00 + 1, i00 + gw, i00 + gw + 1];
            let texel = &mut out[(y * dim[0] + x) as usize];
            for plane in 0..planes {
                // Addresses past the grid carry a zero weight; the mask only keeps the lookup in range.
                let p = idx.map(|i| w[((i * planes + plane) & 63) as usize]);
                texel[plane as usize] = (p[0] * w00 + p[1] * w01 + p[2] * w10 + p[3] * w11 + 8) >> 4;
            }
        }
    }
}

/// Spreads the weight grid over a 3D block by simplex interpolation.
fn interpolate_3d(w: &[u32; 64], grid: &WeightGrid, dim: [u32; 3], out: &mut [TexelWeights]) {
    let planes = if grid.dual_plane { 2 } else { 1 };
    let [gw, gh, gd] = grid.size;
    let scale = dim.map(|d| (1024 + d / 2) / (d - 1));
    let n = gw;
    let nm = gw * gh;
    for z in 0..dim[2] {
        for y in 0..dim[1] {
            for x in 0..dim[0] {
                let gx = (scale[0] * x * (gw - 1) + 32) >> 6;
                let gy = (scale[1] * y * (gh - 1) + 32) >> 6;
                let gz = (scale[2] * z * (gd - 1) + 32) >> 6;
                let (jx, jy, jz) = (gx >> 4, gy >> 4, gz >> 4);
                let (fx, fy, fz) = (gx & 15, gy & 15, gz & 15);
                let base = (jz * gh + jy) * gw + jx;
                let last = ((jz + 1) * gh + (jy + 1)) * gw + (jx + 1);

                // The tetrahedron the sample lies in picks the two steps from the base to the far corner.
                let case = (u32::from(fx > fy) << 2) | (u32::from(fy > fz) << 1) | u32::from(fx > fz);
                let (s1, s2, w0, w1, w2, w3) = match case {
                    7 => (1, n, 16 - fx, fx - fy, fy - fz, fz),
                    3 => (n, 1, 16 - fy, fy - fx, fx - fz, fz),
                    5 => (1, nm, 16 - fx, fx - fz, fz - fy, fy),
                    4 => (nm, 1, 16 - fz, fz - fx, fx - fy, fy),
                    2 => (n, nm, 16 - fy, fy - fz, fz - fx, fx),
                    _ => (nm, n, 16 - fz, fz - fy, fy - fx, fx),
                };
                let idx = [base, base + s1, base + s1 + s2, last];
                let texel = &mut out[((z * dim[1] + y) * dim[0] + x) as usize];
                for plane in 0..planes {
                    let p = idx.map(|i| w[((i * planes + plane) & 63) as usize]);
                    texel[plane as usize] = (p[0] * w0 + p[1] * w1 + p[2] * w2 + p[3] * w3 + 8) >> 4;
                }
            }
        }
    }
}

/// The 32-bit integer hash that seeds the partition pattern.
fn hash52(v: u32) -> u32 {
    let mut p = v;
    p ^= p >> 15;
    p = p.wrapping_sub(p << 17);
    p = p.wrapping_add(p << 7);
    p = p.wrapping_add(p << 4);
    p ^= p >> 5;
    p = p.wrapping_add(p << 16);
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    p
}

/// The partition (0 to 3) a texel belongs to for a partition seed.
fn texel_partition(seed_in: u32, pos: [u32; 3], partitions: u32, small_block: bool) -> usize {
    let [x, y, z] = pos.map(|c| if small_block { c << 1 } else { c });
    let seed = seed_in + 1024 * (partitions - 1);
    let rnum = hash52(seed);
    let nibble = |shift: u32| (rnum >> shift) & 0xf;
    let mut s = [
        nibble(0),
        nibble(4),
        nibble(8),
        nibble(12),
        nibble(16),
        nibble(20),
        nibble(24),
        nibble(28),
        nibble(18),
        nibble(22),
        nibble(26),
        ((rnum >> 30) | (rnum << 2)) & 0xf,
    ]
    .map(|v| (v * v) & 0xff);

    let sh_a = if seed & 2 != 0 { 4 } else { 5 };
    let sh_b = if partitions == 3 { 6 } else { 5 };
    let sh1 = if seed & 1 != 0 { sh_a } else { sh_b };
    let sh2 = if seed & 1 != 0 { sh_b } else { sh_a };
    let sh3 = if seed & 0x10 != 0 { sh1 } else { sh2 };
    let shifts = [sh1, sh2, sh1, sh2, sh1, sh2, sh1, sh2, sh3, sh3, sh3, sh3];
    for (v, sh) in s.iter_mut().zip(shifts) {
        *v >>= sh;
    }

    let a = 0x3f & (s[0] * x + s[1] * y + s[10] * z + (rnum >> 14));
    let b = 0x3f & (s[2] * x + s[3] * y + s[11] * z + (rnum >> 10));
    let c = if partitions >= 3 { 0x3f & (s[4] * x + s[5] * y + s[8] * z + (rnum >> 6)) } else { 0 };
    let d = if partitions >= 4 { 0x3f & (s[6] * x + s[7] * y + s[9] * z + (rnum >> 2)) } else { 0 };
    if a >= b && a >= c && a >= d {
        0
    } else if b >= c && b >= d {
        1
    } else if c >= d {
        2
    } else {
        3
    }
}

/// Converts an interpolated 16-bit HDR value to `f32` through the half-float format.
fn hdr_channel(c: u32) -> f32 {
    let e = (c >> 11) & 0x1f;
    let m = c & 0x7ff;
    let mt = if m < 512 {
        3 * m
    } else if m >= 1536 {
        5 * m - 2048
    } else {
        4 * m - 512
    };
    finite_half(((e << 10) + (mt >> 3)) as u16)
}

/// An endpoint component as an unsigned value; the decoders never produce a negative one, this only rules out a
/// wrap in arithmetic.
#[inline]
fn non_negative(x: i32) -> u32 {
    x.clamp(0, 0xffff) as u32
}

/// Decodes one block of footprint `dim` into `out` (`dim` texels, x fastest, then y, then z).
pub(crate) fn decode(block: &[u8; 16], dim: (usize, usize, usize), mode: Mode, out: &mut [[f32; 4]]) {
    let texels = dim.0 * dim.1 * dim.2;
    let Some(out) = out.get_mut(..texels) else { return };
    if dim.0 < 2 || dim.1 < 2 || dim.2 < 1 || dim.0 > 12 || dim.1 > 12 || dim.2 > 6 || texels > MAX_TEXELS {
        fill_error(out);
        return;
    }
    let dims = [dim.0 as u32, dim.1 as u32, dim.2 as u32];
    let block = u128::from_le_bytes(*block);
    let mode_bits = bits128(block, 0, 10);
    let kind = if dims[2] > 1 { block_kind_3d(mode_bits) } else { block_kind_2d(mode_bits) };
    let grid = match kind {
        BlockKind::Error => return fill_error(out),
        BlockKind::VoidExtent => return decode_void_extent(block, mode, out),
        BlockKind::Normal(grid) => grid,
    };

    // The weight grid, partition and dual plane parameters decide how much room the colour data gets.
    let weight_count = grid.count();
    let weight_bits = grid.ise.total_bits(weight_count);
    let partitions = bits128(block, 11, 12) as usize + 1;
    if weight_count > 64
        || !(24..=96).contains(&weight_bits)
        || grid.size[0] > dims[0]
        || grid.size[1] > dims[1]
        || grid.size[2] > dims[2]
        || (partitions == 4 && grid.dual_plane)
    {
        return fill_error(out);
    }
    let single_mode = partitions == 1 || bits128(block, 23, 24) == 0;
    let config_bits = match (partitions, single_mode) {
        (1, _) => 17,
        (_, true) => 29,
        (n, false) => 25 + 3 * n as u32,
    } + if grid.dual_plane { 2 } else { 0 };
    let endpoint_bits = 128 - weight_bits as i32 - config_bits as i32;
    let extra_cem_start = 127
        - weight_bits as i32
        - match (single_mode, partitions) {
            (true, _) => -1,
            (false, 4) => 7,
            (false, 3) => 4,
            (false, 2) => 1,
            _ => 0,
        };
    let extra_cem_start = extra_cem_start.max(0) as u32;

    let modes = endpoint_modes(block, partitions, extra_cem_start);
    let value_count: usize = modes[..partitions].iter().map(|&m| endpoint_value_count(m)).sum();
    if value_count > 18 || endpoint_bits < (13 * value_count as i32 + 4) / 5 {
        return fill_error(out);
    }

    // Colour endpoints.
    let ise = widest_ise(endpoint_bits, value_count as u32);
    let mut raw = [IseValue::default(); 20];
    let start = if partitions == 1 { 17 } else { 29 };
    decode_ise(&mut raw, value_count, &mut BitStream::forward(block, start, endpoint_bits as u32), ise);
    let mut values = [0i32; 20];
    unquantize_endpoints(&mut values[..value_count], &raw[..value_count], ise);
    let mut endpoints = [([0i32; 4], [0i32; 4]); 4];
    let mut used = 0;
    for p in 0..partitions {
        let count = endpoint_value_count(modes[p]);
        endpoints[p] = decode_endpoints(modes[p], &values[used..used + count]);
        used += count;
    }

    // Weights.
    let mut raw_weights = [IseValue::default(); 64];
    decode_ise(&mut raw_weights, weight_count as usize, &mut BitStream::backward(block, weight_bits), grid.ise);
    let mut weights = [0u32; 64];
    unquantize_weights(&mut weights, &raw_weights, weight_count as usize, grid.ise);
    let mut texel_weights = [[0u32; 2]; MAX_TEXELS];
    if dims[2] > 1 {
        interpolate_3d(&weights, &grid, dims, &mut texel_weights);
    } else {
        interpolate_2d(&weights, &grid, dims, &mut texel_weights);
    }

    // Colours.
    let ccs = if grid.dual_plane {
        bits128(block, extra_cem_start.saturating_sub(2), extra_cem_start.saturating_sub(1)) as usize
    } else {
        4
    };
    let seed = if partitions > 1 { bits128(block, 13, 22) } else { 0 };
    let small_block = texels < 31;
    let ldr_mode = mode != Mode::Hdr;
    for (i, texel) in out.iter_mut().enumerate() {
        let pos = [(i % dim.0) as u32, ((i / dim.0) % dim.1) as u32, (i / (dim.0 * dim.1)) as u32];
        let part = if partitions == 1 { 0 } else { texel_partition(seed, pos, partitions as u32, small_block) };
        let (e0, e1) = &endpoints[part];
        let cem = modes[part];
        let hdr_endpoint = is_hdr_mode(cem);
        if ldr_mode && hdr_endpoint {
            *texel = ERROR_COLOR;
            continue;
        }
        for c in 0..4 {
            let w = texel_weights[i][usize::from(ccs == c)];
            if !hdr_endpoint || (c == 3 && cem == 14) {
                let (lo, hi) = (non_negative(e0[c]), non_negative(e1[c]));
                let (lo, hi) = if mode == Mode::Srgb {
                    ((lo << 8) | 0x80, (hi << 8) | 0x80)
                } else {
                    ((lo << 8) | lo, (hi << 8) | hi)
                };
                let v = (lo * (64 - w) + hi * w + 32) / 64;
                texel[c] = if mode == Mode::Srgb { ((v >> 8) & 0xff) as f32 / 255.0 } else { v as f32 / 65535.0 };
            } else {
                let (lo, hi) = (non_negative(e0[c]) << 4, non_negative(e1[c]) << 4);
                texel[c] = hdr_channel((lo * (64 - w) + hi * w + 32) / 64);
            }
        }
    }
}

/// The five trits packed in each 8-bit trit-block code `T`, first value first.
#[rustfmt::skip]
const TRITS: [[u8; 5]; 256] = [
    [0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [2, 0, 0, 0, 0], [0, 0, 2, 0, 0],
    [0, 1, 0, 0, 0], [1, 1, 0, 0, 0], [2, 1, 0, 0, 0], [1, 0, 2, 0, 0],
    [0, 2, 0, 0, 0], [1, 2, 0, 0, 0], [2, 2, 0, 0, 0], [2, 0, 2, 0, 0],
    [0, 2, 2, 0, 0], [1, 2, 2, 0, 0], [2, 2, 2, 0, 0], [2, 0, 2, 0, 0],
    [0, 0, 1, 0, 0], [1, 0, 1, 0, 0], [2, 0, 1, 0, 0], [0, 1, 2, 0, 0],
    [0, 1, 1, 0, 0], [1, 1, 1, 0, 0], [2, 1, 1, 0, 0], [1, 1, 2, 0, 0],
    [0, 2, 1, 0, 0], [1, 2, 1, 0, 0], [2, 2, 1, 0, 0], [2, 1, 2, 0, 0],
    [0, 0, 0, 2, 2], [1, 0, 0, 2, 2], [2, 0, 0, 2, 2], [0, 0, 2, 2, 2],
    [0, 0, 0, 1, 0], [1, 0, 0, 1, 0], [2, 0, 0, 1, 0], [0, 0, 2, 1, 0],
    [0, 1, 0, 1, 0], [1, 1, 0, 1, 0], [2, 1, 0, 1, 0], [1, 0, 2, 1, 0],
    [0, 2, 0, 1, 0], [1, 2, 0, 1, 0], [2, 2, 0, 1, 0], [2, 0, 2, 1, 0],
    [0, 2, 2, 1, 0], [1, 2, 2, 1, 0], [2, 2, 2, 1, 0], [2, 0, 2, 1, 0],
    [0, 0, 1, 1, 0], [1, 0, 1, 1, 0], [2, 0, 1, 1, 0], [0, 1, 2, 1, 0],
    [0, 1, 1, 1, 0], [1, 1, 1, 1, 0], [2, 1, 1, 1, 0], [1, 1, 2, 1, 0],
    [0, 2, 1, 1, 0], [1, 2, 1, 1, 0], [2, 2, 1, 1, 0], [2, 1, 2, 1, 0],
    [0, 1, 0, 2, 2], [1, 1, 0, 2, 2], [2, 1, 0, 2, 2], [1, 0, 2, 2, 2],
    [0, 0, 0, 2, 0], [1, 0, 0, 2, 0], [2, 0, 0, 2, 0], [0, 0, 2, 2, 0],
    [0, 1, 0, 2, 0], [1, 1, 0, 2, 0], [2, 1, 0, 2, 0], [1, 0, 2, 2, 0],
    [0, 2, 0, 2, 0], [1, 2, 0, 2, 0], [2, 2, 0, 2, 0], [2, 0, 2, 2, 0],
    [0, 2, 2, 2, 0], [1, 2, 2, 2, 0], [2, 2, 2, 2, 0], [2, 0, 2, 2, 0],
    [0, 0, 1, 2, 0], [1, 0, 1, 2, 0], [2, 0, 1, 2, 0], [0, 1, 2, 2, 0],
    [0, 1, 1, 2, 0], [1, 1, 1, 2, 0], [2, 1, 1, 2, 0], [1, 1, 2, 2, 0],
    [0, 2, 1, 2, 0], [1, 2, 1, 2, 0], [2, 2, 1, 2, 0], [2, 1, 2, 2, 0],
    [0, 2, 0, 2, 2], [1, 2, 0, 2, 2], [2, 2, 0, 2, 2], [2, 0, 2, 2, 2],
    [0, 0, 0, 0, 2], [1, 0, 0, 0, 2], [2, 0, 0, 0, 2], [0, 0, 2, 0, 2],
    [0, 1, 0, 0, 2], [1, 1, 0, 0, 2], [2, 1, 0, 0, 2], [1, 0, 2, 0, 2],
    [0, 2, 0, 0, 2], [1, 2, 0, 0, 2], [2, 2, 0, 0, 2], [2, 0, 2, 0, 2],
    [0, 2, 2, 0, 2], [1, 2, 2, 0, 2], [2, 2, 2, 0, 2], [2, 0, 2, 0, 2],
    [0, 0, 1, 0, 2], [1, 0, 1, 0, 2], [2, 0, 1, 0, 2], [0, 1, 2, 0, 2],
    [0, 1, 1, 0, 2], [1, 1, 1, 0, 2], [2, 1, 1, 0, 2], [1, 1, 2, 0, 2],
    [0, 2, 1, 0, 2], [1, 2, 1, 0, 2], [2, 2, 1, 0, 2], [2, 1, 2, 0, 2],
    [0, 2, 2, 2, 2], [1, 2, 2, 2, 2], [2, 2, 2, 2, 2], [2, 0, 2, 2, 2],
    [0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [2, 0, 0, 0, 1], [0, 0, 2, 0, 1],
    [0, 1, 0, 0, 1], [1, 1, 0, 0, 1], [2, 1, 0, 0, 1], [1, 0, 2, 0, 1],
    [0, 2, 0, 0, 1], [1, 2, 0, 0, 1], [2, 2, 0, 0, 1], [2, 0, 2, 0, 1],
    [0, 2, 2, 0, 1], [1, 2, 2, 0, 1], [2, 2, 2, 0, 1], [2, 0, 2, 0, 1],
    [0, 0, 1, 0, 1], [1, 0, 1, 0, 1], [2, 0, 1, 0, 1], [0, 1, 2, 0, 1],
    [0, 1, 1, 0, 1], [1, 1, 1, 0, 1], [2, 1, 1, 0, 1], [1, 1, 2, 0, 1],
    [0, 2, 1, 0, 1], [1, 2, 1, 0, 1], [2, 2, 1, 0, 1], [2, 1, 2, 0, 1],
    [0, 0, 1, 2, 2], [1, 0, 1, 2, 2], [2, 0, 1, 2, 2], [0, 1, 2, 2, 2],
    [0, 0, 0, 1, 1], [1, 0, 0, 1, 1], [2, 0, 0, 1, 1], [0, 0, 2, 1, 1],
    [0, 1, 0, 1, 1], [1, 1, 0, 1, 1], [2, 1, 0, 1, 1], [1, 0, 2, 1, 1],
    [0, 2, 0, 1, 1], [1, 2, 0, 1, 1], [2, 2, 0, 1, 1], [2, 0, 2, 1, 1],
    [0, 2, 2, 1, 1], [1, 2, 2, 1, 1], [2, 2, 2, 1, 1], [2, 0, 2, 1, 1],
    [0, 0, 1, 1, 1], [1, 0, 1, 1, 1], [2, 0, 1, 1, 1], [0, 1, 2, 1, 1],
    [0, 1, 1, 1, 1], [1, 1, 1, 1, 1], [2, 1, 1, 1, 1], [1, 1, 2, 1, 1],
    [0, 2, 1, 1, 1], [1, 2, 1, 1, 1], [2, 2, 1, 1, 1], [2, 1, 2, 1, 1],
    [0, 1, 1, 2, 2], [1, 1, 1, 2, 2], [2, 1, 1, 2, 2], [1, 1, 2, 2, 2],
    [0, 0, 0, 2, 1], [1, 0, 0, 2, 1], [2, 0, 0, 2, 1], [0, 0, 2, 2, 1],
    [0, 1, 0, 2, 1], [1, 1, 0, 2, 1], [2, 1, 0, 2, 1], [1, 0, 2, 2, 1],
    [0, 2, 0, 2, 1], [1, 2, 0, 2, 1], [2, 2, 0, 2, 1], [2, 0, 2, 2, 1],
    [0, 2, 2, 2, 1], [1, 2, 2, 2, 1], [2, 2, 2, 2, 1], [2, 0, 2, 2, 1],
    [0, 0, 1, 2, 1], [1, 0, 1, 2, 1], [2, 0, 1, 2, 1], [0, 1, 2, 2, 1],
    [0, 1, 1, 2, 1], [1, 1, 1, 2, 1], [2, 1, 1, 2, 1], [1, 1, 2, 2, 1],
    [0, 2, 1, 2, 1], [1, 2, 1, 2, 1], [2, 2, 1, 2, 1], [2, 1, 2, 2, 1],
    [0, 2, 1, 2, 2], [1, 2, 1, 2, 2], [2, 2, 1, 2, 2], [2, 1, 2, 2, 2],
    [0, 0, 0, 1, 2], [1, 0, 0, 1, 2], [2, 0, 0, 1, 2], [0, 0, 2, 1, 2],
    [0, 1, 0, 1, 2], [1, 1, 0, 1, 2], [2, 1, 0, 1, 2], [1, 0, 2, 1, 2],
    [0, 2, 0, 1, 2], [1, 2, 0, 1, 2], [2, 2, 0, 1, 2], [2, 0, 2, 1, 2],
    [0, 2, 2, 1, 2], [1, 2, 2, 1, 2], [2, 2, 2, 1, 2], [2, 0, 2, 1, 2],
    [0, 0, 1, 1, 2], [1, 0, 1, 1, 2], [2, 0, 1, 1, 2], [0, 1, 2, 1, 2],
    [0, 1, 1, 1, 2], [1, 1, 1, 1, 2], [2, 1, 1, 1, 2], [1, 1, 2, 1, 2],
    [0, 2, 1, 1, 2], [1, 2, 1, 1, 2], [2, 2, 1, 1, 2], [2, 1, 2, 1, 2],
    [0, 2, 2, 2, 2], [1, 2, 2, 2, 2], [2, 2, 2, 2, 2], [2, 1, 2, 2, 2],
];

/// The three quints packed in each 7-bit quint-block code `Q`, first value first.
#[rustfmt::skip]
const QUINTS: [[u8; 3]; 128] = [
    [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [0, 4, 0],
    [4, 4, 0], [4, 4, 4], [0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 1, 0],
    [4, 1, 0], [1, 4, 0], [4, 4, 1], [4, 4, 4], [0, 2, 0], [1, 2, 0],
    [2, 2, 0], [3, 2, 0], [4, 2, 0], [2, 4, 0], [4, 4, 2], [4, 4, 4],
    [0, 3, 0], [1, 3, 0], [2, 3, 0], [3, 3, 0], [4, 3, 0], [3, 4, 0],
    [4, 4, 3], [4, 4, 4], [0, 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1],
    [4, 0, 1], [0, 4, 1], [4, 0, 4], [0, 4, 4], [0, 1, 1], [1, 1, 1],
    [2, 1, 1], [3, 1, 1], [4, 1, 1], [1, 4, 1], [4, 1, 4], [1, 4, 4],
    [0, 2, 1], [1, 2, 1], [2, 2, 1], [3, 2, 1], [4, 2, 1], [2, 4, 1],
    [4, 2, 4], [2, 4, 4], [0, 3, 1], [1, 3, 1], [2, 3, 1], [3, 3, 1],
    [4, 3, 1], [3, 4, 1], [4, 3, 4], [3, 4, 4], [0, 0, 2], [1, 0, 2],
    [2, 0, 2], [3, 0, 2], [4, 0, 2], [0, 4, 2], [2, 0, 4], [3, 0, 4],
    [0, 1, 2], [1, 1, 2], [2, 1, 2], [3, 1, 2], [4, 1, 2], [1, 4, 2],
    [2, 1, 4], [3, 1, 4], [0, 2, 2], [1, 2, 2], [2, 2, 2], [3, 2, 2],
    [4, 2, 2], [2, 4, 2], [2, 2, 4], [3, 2, 4], [0, 3, 2], [1, 3, 2],
    [2, 3, 2], [3, 3, 2], [4, 3, 2], [3, 4, 2], [2, 3, 4], [3, 3, 4],
    [0, 0, 3], [1, 0, 3], [2, 0, 3], [3, 0, 3], [4, 0, 3], [0, 4, 3],
    [0, 0, 4], [1, 0, 4], [0, 1, 3], [1, 1, 3], [2, 1, 3], [3, 1, 3],
    [4, 1, 3], [1, 4, 3], [0, 1, 4], [1, 1, 4], [0, 2, 3], [1, 2, 3],
    [2, 2, 3], [3, 2, 3], [4, 2, 3], [2, 4, 3], [0, 2, 4], [1, 2, 4],
    [0, 3, 3], [1, 3, 3], [2, 3, 3], [3, 3, 3], [4, 3, 3], [3, 4, 3],
    [0, 3, 4], [1, 3, 4],
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits `lo..=hi` of `v`.
    fn field(v: u32, hi: u32, lo: u32) -> u32 {
        (v >> lo) & ((1 << (hi - lo + 1)) - 1)
    }

    /// The trits of code `t`, computed the way the specification's "Integer sequence encoding" section describes.
    fn spec_trits(t: u32) -> [u8; 5] {
        let bit = |v: u32, n: u32| field(v, n, n);
        let (c, t3, t4);
        if field(t, 4, 2) == 7 {
            c = (field(t, 7, 5) << 2) | field(t, 1, 0);
            t4 = 2;
            t3 = 2;
        } else {
            c = field(t, 4, 0);
            if field(t, 6, 5) == 3 {
                t4 = 2;
                t3 = bit(t, 7);
            } else {
                t4 = bit(t, 7);
                t3 = field(t, 6, 5);
            }
        }
        let (t2, t1, t0);
        if field(c, 1, 0) == 3 {
            t2 = 2;
            t1 = bit(c, 4);
            t0 = (bit(c, 3) << 1) | (bit(c, 2) & (1 - bit(c, 3)));
        } else if field(c, 3, 2) == 3 {
            t2 = 2;
            t1 = 2;
            t0 = field(c, 1, 0);
        } else {
            t2 = bit(c, 4);
            t1 = field(c, 3, 2);
            t0 = (bit(c, 1) << 1) | (bit(c, 0) & (1 - bit(c, 1)));
        }
        [t0 as u8, t1 as u8, t2 as u8, t3 as u8, t4 as u8]
    }

    /// The quints of code `q`, from the same section of the specification.
    fn spec_quints(q: u32) -> [u8; 3] {
        let bit = |v: u32, n: u32| field(v, n, n);
        if field(q, 2, 1) == 3 && field(q, 6, 5) == 0 {
            let q2 = (bit(q, 0) << 2) | ((bit(q, 4) & (1 - bit(q, 0))) << 1) | (bit(q, 3) & (1 - bit(q, 0)));
            return [4, 4, q2 as u8];
        }
        let (c, q2);
        if field(q, 2, 1) == 3 {
            q2 = 4;
            c = (field(q, 4, 3) << 3) | ((3 - field(q, 6, 5)) << 1) | bit(q, 0);
        } else {
            q2 = field(q, 6, 5);
            c = field(q, 4, 0);
        }
        if field(c, 2, 0) == 5 {
            [field(c, 4, 3) as u8, 4, q2 as u8]
        } else {
            [field(c, 2, 0) as u8, field(c, 4, 3) as u8, q2 as u8]
        }
    }

    #[test]
    fn trit_table_matches_the_specification_algorithm() {
        for t in 0..256u32 {
            assert_eq!(TRITS[t as usize], spec_trits(t), "trit code {t:#04x}");
            assert!(TRITS[t as usize].iter().all(|&v| v <= 2));
        }
    }

    #[test]
    fn quint_table_matches_the_specification_algorithm() {
        for q in 0..128u32 {
            assert_eq!(QUINTS[q as usize], spec_quints(q), "quint code {q:#04x}");
            assert!(QUINTS[q as usize].iter().all(|&v| v <= 4));
        }
    }

    #[test]
    fn every_trit_and_quint_combination_has_a_code() {
        // 3^5 trit and 5^3 quint combinations: the codes cover all of them (the rest of the codes repeat some).
        let mut trits = std::collections::BTreeSet::new();
        TRITS.iter().for_each(|t| {
            trits.insert(*t);
        });
        assert_eq!(trits.len(), 243);
        let mut quints = std::collections::BTreeSet::new();
        QUINTS.iter().for_each(|q| {
            quints.insert(*q);
        });
        assert_eq!(quints.len(), 125);
    }
}
