//! BC1-5 (S3TC / RGTC) block decoders and the online compressors of the BC formats: simple single-partition
//! encoders for BC1-3, BC6H and BC7 and the BC4 / BC5 encoder (GL compresses uncompressed uploads into specific
//! compressed formats; the quality is implementation-defined). Ported from `src/gl/formats/{compressed-cpu,
//! bc-encode}.ts`; all arithmetic is done in `f64` like the JS original.

/// `Math.round`.
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

/// Decodes one BC4 block (8 bytes at `o`) into `out[(y * row_texels + x) * stride + comp]`.
#[allow(clippy::too_many_arguments)]
pub fn decode_bc4_block(b: &[u8], o: usize, signed: bool, out: &mut [f32], stride: usize, comp: usize, row_texels: usize, ox: usize, oy: usize) {
    let (e0, e1) = if signed { (f64::from(b[o] as i8), f64::from(b[o + 1] as i8)) } else { (f64::from(b[o]), f64::from(b[o + 1])) };
    let mut pal = [0.0f64; 8];
    pal[0] = e0;
    pal[1] = e1;
    if e0 > e1 {
        for (k, p) in pal.iter_mut().enumerate().skip(2) {
            *p = ((8 - k) as f64 * e0 + (k - 1) as f64 * e1) / 7.0;
        }
    } else {
        for (k, p) in pal.iter_mut().enumerate().take(6).skip(2) {
            *p = ((6 - k) as f64 * e0 + (k - 1) as f64 * e1) / 5.0;
        }
        pal[6] = if signed { -127.0 } else { 0.0 };
        pal[7] = if signed { 127.0 } else { 255.0 };
    }
    let mut lo = u32::from(b[o + 2]) | (u32::from(b[o + 3]) << 8) | (u32::from(b[o + 4]) << 16);
    let mut hi = u32::from(b[o + 5]) | (u32::from(b[o + 6]) << 8) | (u32::from(b[o + 7]) << 16);
    for i in 0..16 {
        let idx = if i < 8 { lo & 7 } else { hi & 7 };
        if i < 8 {
            lo >>= 3;
        } else {
            hi >>= 3;
        }
        let v = pal[idx as usize];
        let (x, y) = (ox + (i & 3), oy + (i >> 2));
        out[(y * row_texels + x) * stride + comp] = if signed { (v / 127.0).max(-1.0) as f32 } else { (v / 255.0) as f32 };
    }
}

#[allow(clippy::too_many_arguments)]
/// Decodes a BC1 color block at `o` (`four_color`: BC2 / BC3 color blocks always use the 4-color mode) into RGBA
/// floats `out[((oy + y) * row_texels + ox + x) * 4]`; `opaque`: the 3-color mode's transparent color reads alpha 1.
pub fn decode_bc1_block(b: &[u8], o: usize, four_color: bool, out: &mut [f32], row_texels: usize, ox: usize, oy: usize, opaque: bool) {
    let c0 = u32::from(b[o]) | (u32::from(b[o + 1]) << 8);
    let c1 = u32::from(b[o + 2]) | (u32::from(b[o + 3]) << 8);
    let rgb = |c: u32| -> [f64; 3] { [f64::from((c >> 11) & 31) / 31.0, f64::from((c >> 5) & 63) / 63.0, f64::from(c & 31) / 31.0] };
    let (p0, p1) = (rgb(c0), rgb(c1));
    let mut pal = [[p0[0], p0[1], p0[2], 1.0], [p1[0], p1[1], p1[2], 1.0], [0.0; 4], [0.0; 4]];
    if four_color || c0 > c1 {
        for k in 0..3 {
            pal[2][k] = (2.0 * p0[k] + p1[k]) / 3.0;
            pal[3][k] = (p0[k] + 2.0 * p1[k]) / 3.0;
        }
        pal[2][3] = 1.0;
        pal[3][3] = 1.0;
    } else {
        for k in 0..3 {
            pal[2][k] = (p0[k] + p1[k]) / 2.0;
        }
        pal[2][3] = 1.0;
        pal[3] = [0.0, 0.0, 0.0, if opaque { 1.0 } else { 0.0 }];
    }
    let idx = u32::from_le_bytes([b[o + 4], b[o + 5], b[o + 6], b[o + 7]]);
    for i in 0..16 {
        let p = pal[((idx >> (2 * i)) & 3) as usize];
        let t = ((oy + (i >> 2)) * row_texels + ox + (i & 3)) * 4;
        for k in 0..4 {
            out[t + k] = p[k] as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// Encodes 16 values as a BC4 block (8 bytes) at `o`.
pub fn encode_bc4_block(vals: &[f64; 16], signed: bool, dst: &mut [u8], o: usize) {
    let scale = if signed { 127.0 } else { 255.0 };
    let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
    let q: Vec<f64> = vals
        .iter()
        .map(|&v| {
            let c = if signed { v.clamp(-1.0, 1.0) } else { clamp01(v) };
            let r = c * scale;
            mn = mn.min(r);
            mx = mx.max(r);
            r
        })
        .collect();
    let (mut e0, mut e1) = (js_round(mx) as i32, js_round(mn) as i32);
    let mut pal = [f64::INFINITY; 8];
    if e0 == e1 {
        // a single value: equal endpoints select the 6-value mode, whose index 0 is exact
        pal[0] = f64::from(e0);
        pal[1] = f64::from(e0);
    } else {
        pal[0] = f64::from(e0);
        pal[1] = f64::from(e1);
        for (k, p) in pal.iter_mut().enumerate().skip(2) {
            *p = ((8 - k) as f64 * f64::from(e0) + (k - 1) as f64 * f64::from(e1)) / 7.0;
        }
    }
    let (mut lo, mut hi) = (0u32, 0u32);
    for (i, qv) in q.iter().enumerate() {
        let (mut best, mut bd) = (0u32, f64::INFINITY);
        for (k, p) in pal.iter().enumerate() {
            let dd = (p - qv).abs();
            if dd < bd {
                bd = dd;
                best = k as u32;
            }
        }
        if i < 8 {
            lo |= best << (3 * i);
        } else {
            hi |= best << (3 * (i - 8));
        }
    }
    if signed {
        e0 &= 0xff;
        e1 &= 0xff;
    }
    dst[o] = e0 as u8;
    dst[o + 1] = e1 as u8;
    dst[o + 2] = lo as u8;
    dst[o + 3] = (lo >> 8) as u8;
    dst[o + 4] = (lo >> 16) as u8;
    dst[o + 5] = hi as u8;
    dst[o + 6] = (hi >> 8) as u8;
    dst[o + 7] = (hi >> 16) as u8;
}

/// Endpoints for a set of points: the bounding box corners oriented along the principal axis (power iteration on
/// the covariance): `(hi, lo)`.
fn line_fit(pts: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = pts[0].len();
    let mut mean = vec![0.0f64; n];
    for p in pts {
        for k in 0..n {
            mean[k] += p[k] / pts.len() as f64;
        }
    }
    let mut cov = vec![vec![0.0f64; n]; n];
    for p in pts {
        for a in 0..n {
            for b in 0..n {
                cov[a][b] += (p[a] - mean[a]) * (p[b] - mean[b]);
            }
        }
    }
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    // Start from the covariance column of largest norm (orthogonal starts would collapse to zero).
    let mut axis = cov.iter().fold(cov[0].clone(), |best, row| if norm(row) > norm(&best) { row.clone() } else { best });
    if norm(&axis) < 1e-12 {
        return (mean.clone(), mean);
    }
    for _ in 0..16 {
        let nx: Vec<f64> = cov.iter().map(|row| row.iter().zip(&axis).map(|(v, a)| v * a).sum()).collect();
        let len = norm(&nx);
        if len < 1e-12 {
            break;
        }
        axis = nx.iter().map(|v| v / len).collect();
    }
    // Corners of the bounding box along the axis' orientation (stays within the data's range).
    let mn: Vec<f64> = (0..n).map(|k| pts.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min)).collect();
    let mx: Vec<f64> = (0..n).map(|k| pts.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max)).collect();
    (
        axis.iter().enumerate().map(|(k, &a)| if a >= 0.0 { mx[k] } else { mn[k] }).collect(),
        axis.iter().enumerate().map(|(k, &a)| if a >= 0.0 { mn[k] } else { mx[k] }).collect(),
    )
}

type Rgba = [f64; 4];

fn to565(c: &[f64]) -> u32 {
    let q = |v: f64, m: f64| js_round(clamp01(v) * m) as u32;
    (q(c[0], 31.0) << 11) | (q(c[1], 63.0) << 5) | q(c[2], 31.0)
}

fn from565(v: u32) -> [f64; 3] {
    [f64::from((v >> 11) & 31) / 31.0, f64::from((v >> 5) & 63) / 63.0, f64::from(v & 31) / 31.0]
}

fn write_bc1(dst: &mut [u8], o: usize, c0: u32, c1: u32, bits: u32) {
    dst[o] = c0 as u8;
    dst[o + 1] = (c0 >> 8) as u8;
    dst[o + 2] = c1 as u8;
    dst[o + 3] = (c1 >> 8) as u8;
    dst[o + 4..o + 8].copy_from_slice(&bits.to_le_bytes());
}

/// A single-color BC1 block in the 4-color mode: per channel the endpoint pair whose 2/3 : 1/3 interpolation is
/// nearest to the color (much closer than the nearest 5:6:5 value, as encoders with single-color tables do).
fn encode_bc1_solid(p: &Rgba, dst: &mut [u8], o: usize) {
    let pair = |v: f64, m: u32| -> (u32, u32) {
        let t = clamp01(v) * f64::from(m);
        let r = js_round(t) as u32;
        let mut best = (r, r);
        let mut be = (f64::from(best.0) - t).abs();
        for a in 0..=m {
            for b in a.saturating_sub(1)..=(a + 1).min(m) {
                let e = ((2.0 * f64::from(a) + f64::from(b)) / 3.0 - t).abs();
                if e < be - 1e-9 {
                    be = e;
                    best = (a, b);
                }
            }
        }
        best
    };
    let ((r0, r1), (g0, g1), (b0, b1)) = (pair(p[0], 31), pair(p[1], 63), pair(p[2], 31));
    let (mut c0, mut c1) = ((r0 << 11) | (g0 << 5) | b0, (r1 << 11) | (g1 << 5) | b1);
    // Index 2 is 2/3 c0 + 1/3 c1 in the 4-color mode (c0 > c1); swapped endpoints use index 3. Equal: index 0.
    let mut index = 2u32;
    if c0 == c1 {
        index = 0;
    } else if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
        index = 3;
    }
    write_bc1(dst, o, c0, c1, index.wrapping_mul(0x5555_5555));
}

/// A BC1 color block (8 bytes). `four_color`: BC2 / BC3 color blocks (always 4-color); `alpha`: DXT1 RGBA
/// punch-through.
fn encode_bc1_block(px: &[Rgba; 16], dst: &mut [u8], o: usize, four_color: bool, alpha: bool) {
    let transparent = alpha && !four_color && px.iter().any(|p| p[3] < 0.5);
    let opaque: Vec<&Rgba> = px.iter().filter(|p| !transparent || p[3] >= 0.5).collect();
    if !transparent && px.iter().all(|p| (p[0] - px[0][0]).abs() + (p[1] - px[0][1]).abs() + (p[2] - px[0][2]).abs() < 1e-6) {
        return encode_bc1_solid(&px[0], dst, o);
    }
    let fit_set: Vec<Vec<f64>> = if opaque.is_empty() { px.iter().map(|p| p[..3].to_vec()).collect() } else { opaque.iter().map(|p| p[..3].to_vec()).collect() };
    let (hi, lo) = line_fit(&fit_set);
    let (mut c0, mut c1) = (to565(&hi), to565(&lo));
    let pal: [Option<[f64; 3]>; 4] = if transparent {
        if c0 > c1 {
            std::mem::swap(&mut c0, &mut c1);
        }
        let (a, b) = (from565(c0), from565(c1));
        [Some(a), Some(b), Some(std::array::from_fn(|k| (a[k] + b[k]) / 2.0)), None]
    } else {
        if c0 < c1 {
            std::mem::swap(&mut c0, &mut c1);
        }
        let (a, b) = (from565(c0), from565(c1));
        if c0 == c1 && !four_color {
            [Some(a), Some(b), Some(std::array::from_fn(|k| (a[k] + b[k]) / 2.0)), Some([0.0; 3])]
        } else {
            [Some(a), Some(b), Some(std::array::from_fn(|k| (2.0 * a[k] + b[k]) / 3.0)), Some(std::array::from_fn(|k| (a[k] + 2.0 * b[k]) / 3.0))]
        }
    };
    let mut bits = 0u32;
    for (i, p) in px.iter().enumerate() {
        let mut best = 0u32;
        if transparent && p[3] < 0.5 {
            best = 3;
        } else {
            let mut bd = f64::INFINITY;
            for (k, c) in pal.iter().enumerate() {
                let Some(c) = c else { continue };
                let d = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
                if d < bd {
                    bd = d;
                    best = k as u32;
                }
            }
        }
        bits |= best << (2 * i);
    }
    write_bc1(dst, o, c0, c1, bits);
}

/// Little-endian bit writer for 128-bit blocks.
struct BlockBits<'a> {
    dst: &'a mut [u8],
    o: usize,
    bit: usize,
}

impl<'a> BlockBits<'a> {
    fn new(dst: &'a mut [u8], o: usize) -> Self {
        dst[o..o + 16].fill(0);
        BlockBits { dst, o, bit: 0 }
    }

    fn put(&mut self, v: u32, n: usize) {
        for i in 0..n {
            if (v >> i) & 1 != 0 {
                self.dst[self.o + (self.bit >> 3)] |= 1 << (self.bit & 7);
            }
            self.bit += 1;
        }
    }
}

const BPTC_W4: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Indices (0..15) of the 4-bit weights nearest to the projection of each pixel on `e0 -> e1`.
fn project4(px: &[Vec<f64>], e0: &[f64], e1: &[f64]) -> Vec<u32> {
    let d: Vec<f64> = e1.iter().zip(e0).map(|(a, b)| a - b).collect();
    let dd: f64 = d.iter().map(|v| v * v).sum();
    px.iter()
        .map(|p| {
            if dd <= 0.0 {
                return 0;
            }
            let dot: f64 = p.iter().zip(e0).zip(&d).map(|((v, e), dk)| (v - e) * dk).sum();
            let t = clamp01(dot / dd) * 64.0;
            let (mut best, mut bd) = (0u32, f64::INFINITY);
            for (i, w) in BPTC_W4.iter().enumerate() {
                let dist = (f64::from(*w) - t).abs();
                if dist < bd {
                    bd = dist;
                    best = i as u32;
                }
            }
            best
        })
        .collect()
}

struct Quant {
    q: [u32; 4],
    p: u32,
    val: [f64; 4],
}

/// BC7 mode 6: one subset, RGBA 7+1-bit endpoints, 4-bit indices.
fn encode_bc7_block(px: &[Rgba; 16], dst: &mut [u8], o: usize) {
    let v: Vec<Vec<f64>> = px.iter().map(|p| p.iter().map(|c| clamp01(*c) * 255.0).collect()).collect();
    let (hi, lo) = line_fit(&v);
    let hi: Vec<f64> = hi.iter().map(|c| c.clamp(0.0, 255.0)).collect();
    let lo: Vec<f64> = lo.iter().map(|c| c.clamp(0.0, 255.0)).collect();
    // Endpoint e = (q << 1) | p: the p-bit follows the lsb of the rounded mean.
    let quant = |e: &[f64]| -> Quant {
        let mut best: Option<Quant> = None;
        let mut be = f64::INFINITY;
        for p in [0u32, 1] {
            let q: [u32; 4] = std::array::from_fn(|k| js_round((e[k] - f64::from(p)) / 2.0).clamp(0.0, 127.0) as u32);
            let val: [f64; 4] = std::array::from_fn(|k| f64::from((q[k] << 1) | p));
            let err: f64 = val.iter().zip(e).map(|(x, y)| (x - y).powi(2)).sum();
            if err < be {
                be = err;
                best = Some(Quant { q, p, val });
            }
        }
        best.expect("one candidate")
    };
    let (mut a, mut b) = (quant(&hi), quant(&lo));
    let mut idx = project4(&v, &a.val, &b.val);
    if idx[0] >= 8 {
        std::mem::swap(&mut a, &mut b);
        idx = idx.iter().map(|i| 15 - i).collect();
    }
    let mut w = BlockBits::new(dst, o);
    w.put(1 << 6, 7);
    for k in 0..4 {
        w.put(a.q[k], 7);
        w.put(b.q[k], 7);
    }
    w.put(a.p, 1);
    w.put(b.p, 1);
    for (n, i) in idx.iter().enumerate() {
        w.put(*i, if n == 0 { 3 } else { 4 });
    }
}

/// Half-float bits of a value (clamped below infinity).
fn half_bits(v: f64) -> u32 {
    let x = (v as f32).to_bits();
    let sign = (x >> 16) & 0x8000;
    let e = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let mut m = x & 0x7f_ffff;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        m |= 0x80_0000;
        return sign | js_round(f64::from(m) / f64::from(1u32 << (14 - e))) as u32;
    }
    let h = sign | ((e as u32) << 10) | js_round(f64::from(m) / 8192.0) as u32;
    if (h & 0x7fff) > 0x7bff {
        sign | 0x7bff
    } else {
        h
    }
}

fn half_to_float(h: u32) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10) & 31, h & 1023);
    if e == 0 {
        return s * f64::from(m) * 2f64.powi(-24);
    }
    if e == 31 {
        return s * 65504.0;
    }
    s * (1.0 + f64::from(m) / 1024.0) * 2f64.powi(e as i32 - 15)
}

/// BC6H mode 11: one region, untransformed 10-bit endpoints, 4-bit indices.
fn encode_bc6h_block(px: &[Rgba; 16], dst: &mut [u8], o: usize, signed: bool) {
    // Quantized endpoint q -> finished half bits: unsigned ~ q * 31 (q < 1024), signed ~ q * 62 (|q| < 512).
    let to_q = |v: f64| -> f64 {
        let c = if signed { v } else { v.max(0.0) };
        let h = half_bits(c);
        let mag = f64::from(h & 0x7fff);
        if !signed {
            return js_round(mag / 31.0).min(1023.0);
        }
        let q = js_round(mag / 62.0).min(511.0);
        if h & 0x8000 != 0 {
            -q
        } else {
            q
        }
    };
    let vals: Vec<Vec<f64>> = px.iter().map(|p| p[..3].iter().map(|&c| to_q(c)).collect()).collect();
    let lim = if signed { (-511.0, 511.0) } else { (0.0, 1023.0) };
    let (hi, lo) = line_fit(&vals);
    let fix = |e: Vec<f64>| -> [i32; 3] { std::array::from_fn(|k| js_round(e[k]).clamp(lim.0, lim.1) as i32) };
    let (mut a, mut b) = (fix(hi), fix(lo));
    // Indices minimizing the error of the decoded values (interpolation is linear in half-float bits).
    let unq = |q: i32| -> i32 {
        if !signed {
            return if q == 0 {
                0
            } else if q >= 1023 {
                0xffff
            } else {
                ((q << 16) + 0x8000) >> 10
            };
        }
        let m = q.abs();
        let u = if m == 0 {
            0
        } else if m >= 511 {
            0x7fff
        } else {
            ((m << 15) + 0x4000) >> 9
        };
        if q < 0 {
            -u
        } else {
            u
        }
    };
    let finish = |u: i32| -> f64 {
        if !signed {
            return half_to_float(((u * 31) >> 6) as u32);
        }
        let h = if u < 0 { (((-u) * 31) >> 5) as u32 | 0x8000 } else { ((u * 31) >> 5) as u32 };
        half_to_float(h)
    };
    let decode = |a: &[i32; 3], b: &[i32; 3], i: usize, k: usize| finish(((64 - BPTC_W4[i]) * unq(a[k]) + BPTC_W4[i] * unq(b[k]) + 32) >> 6);
    let mut idx: Vec<usize> = px
        .iter()
        .map(|p| {
            let (mut best, mut be) = (0usize, f64::INFINITY);
            for i in 0..16 {
                let e: f64 = (0..3).map(|k| (decode(&a, &b, i, k) - if signed { p[k] } else { p[k].max(0.0) }).powi(2)).sum();
                if e < be {
                    be = e;
                    best = i;
                }
            }
            best
        })
        .collect();
    if idx[0] >= 8 {
        std::mem::swap(&mut a, &mut b);
        idx = idx.iter().map(|i| 15 - i).collect();
    }
    let mut w = BlockBits::new(dst, o);
    w.put(0x03, 5);
    let e = |x: i32| (x & 0x3ff) as u32;
    for v in a.iter().chain(&b) {
        w.put(e(*v), 10);
    }
    for (n, i) in idx.iter().enumerate() {
        w.put(*i as u32, if n == 0 { 3 } else { 4 });
    }
}

/// The BC1-3 / BC6H / BC7 families of an RGBA-encoded format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BcRgba {
    /// BC1 (DXT1); `alpha`: the RGBA variant with punch-through alpha.
    Bc1,
    /// BC2 (DXT3).
    Bc2,
    /// BC3 (DXT5).
    Bc3,
    /// BC6H; the flag is signed.
    Bc6h(bool),
    /// BC7.
    Bc7,
}

/// Encodes one 4x4 block of RGBA texels (row-major) of a BC1-3 / BC6H / BC7 format.
pub fn encode_bc_rgba_block(kind: BcRgba, alpha_channel: bool, px: &[Rgba; 16], dst: &mut [u8], o: usize) {
    match kind {
        BcRgba::Bc1 => encode_bc1_block(px, dst, o, false, alpha_channel),
        BcRgba::Bc2 => {
            for i in (0..16).step_by(2) {
                let q = |v: f64| js_round(clamp01(v) * 15.0) as u8;
                dst[o + (i >> 1)] = q(px[i][3]) | (q(px[i + 1][3]) << 4);
            }
            encode_bc1_block(px, dst, o + 8, true, false);
        }
        BcRgba::Bc3 => {
            let a: [f64; 16] = std::array::from_fn(|i| px[i][3]);
            encode_bc4_block(&a, false, dst, o);
            encode_bc1_block(px, dst, o + 8, true, false);
        }
        BcRgba::Bc7 => encode_bc7_block(px, dst, o),
        BcRgba::Bc6h(signed) => encode_bc6h_block(px, dst, o, signed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(c: [f64; 4]) -> [Rgba; 16] {
        [c; 16]
    }

    #[test]
    fn bc4_round_trip_gradient() {
        let vals: [f64; 16] = std::array::from_fn(|i| i as f64 / 15.0);
        let mut blk = [0u8; 8];
        encode_bc4_block(&vals, false, &mut blk, 0);
        let mut out = [0f32; 16];
        decode_bc4_block(&blk, 0, false, &mut out, 1, 0, 4, 0, 0);
        for i in 0..16 {
            // 8 palette values over the range: at most half a step (0.071) of error
            assert!((f64::from(out[i]) - vals[i]).abs() < 0.075, "{i}: {} vs {}", out[i], vals[i]);
        }
    }

    #[test]
    fn bc4_signed_constant() {
        let mut blk = [0u8; 8];
        encode_bc4_block(&[-0.5; 16], true, &mut blk, 0);
        let mut out = [0f32; 16];
        decode_bc4_block(&blk, 0, true, &mut out, 1, 0, 4, 0, 0);
        assert!(out.iter().all(|v| (*v + 0.5).abs() < 0.01), "{out:?}");
    }

    #[test]
    fn bc1_solid_colors() {
        for c in [[1.0, 0.0, 0.0, 1.0], [0.25, 0.5, 0.75, 1.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]] {
            let mut blk = [0u8; 8];
            encode_bc_rgba_block(BcRgba::Bc1, false, &px(c), &mut blk, 0);
            let mut out = [0f32; 64];
            decode_bc1_block(&blk, 0, false, &mut out, 4, 0, 0, true);
            for t in out.chunks(4) {
                for k in 0..3 {
                    assert!((f64::from(t[k]) - c[k]).abs() < 0.02, "{c:?} -> {t:?}");
                }
                assert_eq!(t[3], 1.0);
            }
        }
    }

    #[test]
    fn bc1_punch_through() {
        let mut p = px([1.0, 0.0, 0.0, 1.0]);
        for (i, t) in p.iter_mut().enumerate() {
            if i % 2 == 1 {
                *t = [0.0, 0.0, 1.0, 0.0];
            }
        }
        let mut blk = [0u8; 8];
        encode_bc_rgba_block(BcRgba::Bc1, true, &p, &mut blk, 0);
        let mut out = [0f32; 64];
        decode_bc1_block(&blk, 0, false, &mut out, 4, 0, 0, false);
        for i in 0..16 {
            assert_eq!(out[i * 4 + 3] == 0.0, i % 2 == 1, "texel {i}");
        }
    }

    #[test]
    fn bc3_alpha_gradient() {
        let mut p = px([0.5, 0.5, 0.5, 1.0]);
        for (i, t) in p.iter_mut().enumerate() {
            t[3] = i as f64 / 15.0;
        }
        let mut blk = [0u8; 16];
        encode_bc_rgba_block(BcRgba::Bc3, true, &p, &mut blk, 0);
        let mut a = [0f32; 16];
        decode_bc4_block(&blk, 0, false, &mut a, 1, 0, 4, 0, 0);
        for (i, v) in a.iter().enumerate() {
            assert!((f64::from(*v) - i as f64 / 15.0).abs() < 0.075);
        }
    }

    #[test]
    fn bc7_and_bc6h_solid_blocks_decode_back() {
        let mut blk = [0u8; 16];
        encode_bc_rgba_block(BcRgba::Bc7, true, &px([0.2, 0.4, 0.6, 0.8]), &mut blk, 0);
        let mut out = [0f32; 64];
        crate::formats::bptc::decode_bc7_block(&blk, 0, &mut out, 4, 0, 0);
        for t in out.chunks(4) {
            for (k, want) in [0.2, 0.4, 0.6, 0.8].iter().enumerate() {
                assert!((f64::from(t[k]) - want).abs() < 0.02, "{t:?}");
            }
        }
        let mut blk = [0u8; 16];
        encode_bc_rgba_block(BcRgba::Bc6h(false), false, &px([0.5, 2.0, 100.0, 1.0]), &mut blk, 0);
        let mut out = [0f32; 64];
        crate::formats::bptc::decode_bc6h_block(&blk, 0, false, &mut out, 4, 0, 0);
        for (k, want) in [0.5f32, 2.0, 100.0].iter().enumerate() {
            assert!((out[k] - want).abs() / want < 0.05, "{:?}", &out[..4]);
        }
        let mut blk = [0u8; 16];
        encode_bc_rgba_block(BcRgba::Bc6h(true), false, &px([-0.5, 2.0, -100.0, 1.0]), &mut blk, 0);
        crate::formats::bptc::decode_bc6h_block(&blk, 0, true, &mut out, 4, 0, 0);
        for (k, want) in [-0.5f32, 2.0, -100.0].iter().enumerate() {
            assert!((out[k] - want).abs() / want.abs() < 0.05, "{:?}", &out[..4]);
        }
    }
}
