//! `3DFX_texture_compression_FXT1`: 128-bit blocks of 8x4 texels in four modes (CC_HI, CC_CHROMA, CC_MIXED,
//! CC_ALPHA, selected by bits 125-127). The decoder follows Mesa's `texcompress_fxt1.c` bit for bit; the encoder
//! writes CC_HI blocks (two RGB555 endpoints, 7 interpolated colors) for opaque blocks and non-interpolated
//! CC_ALPHA blocks (three RGBA5555 colors and transparent black) for the others. FXT1 has no WebGPU format:
//! textures hold the decoded texels (RGBA8).

use std::sync::LazyLock;

static UP5: LazyLock<[u32; 32]> = LazyLock::new(|| std::array::from_fn(|i| (i as u32 * 255 * 2 + 31) / 62));
static UP6: LazyLock<[u32; 64]> = LazyLock::new(|| std::array::from_fn(|i| (i as u32 * 255 * 2 + 63) / 126));

fn up5(c: u32) -> u32 {
    UP5[(c & 31) as usize]
}

fn up6(c: u32, b: u32) -> u32 {
    UP6[(((c & 31) << 1) | (b & 1)) as usize]
}

fn lerp(n: u32, t: u32, c0: u32, c1: u32) -> u32 {
    ((n - t) * c0 + t * c1 + n / 2) / n
}

/// The 32-bit little-endian word at byte `o` (bytes past the end read as zero).
fn word(b: &[u8], o: usize) -> u32 {
    let g = |i: usize| u32::from(b.get(o + i).copied().unwrap_or(0));
    g(0) | (g(1) << 8) | (g(2) << 16) | (g(3) << 24)
}

/// Bits `which`.. of the block: a 32-bit read at bit `which` (Mesa's `CC_SEL`).
fn sel(b: &[u8], o: usize, which: usize) -> u32 {
    word(b, o + 4 * (which >> 5)) >> (which & 31)
}

/// Decodes texel `t` (0-15: left 4x4 half, 16-31: right half, row-major) of the block at `o` into RGBA.
fn decode_texel(b: &[u8], o: usize, t: usize) -> [u32; 4] {
    let mode = sel(b, o, 125) & 7;
    if mode < 2 {
        // CC_HI
        let bit = t * 3;
        let i = (word(b, o + (bit >> 3)) >> (bit & 7)) & 7;
        if i == 7 {
            return [0; 4];
        }
        let c = |k: usize| up5(sel(b, o, 96 + k));
        let ch = |k0: usize, k1: usize| match i {
            0 => c(k0),
            6 => c(k1),
            _ => lerp(6, i, c(k0), c(k1)),
        };
        return [ch(10, 25), ch(5, 20), ch(0, 15), 255];
    }
    if mode == 2 {
        // CC_CHROMA: four RGB555 colors.
        let i = ((word(b, o + if t & 16 != 0 { 4 } else { 0 }) >> ((t & 15) * 2)) & 3) as usize;
        let bit = i * 15;
        let kk = word(b, o + 8 + (bit >> 3)) >> (bit & 7);
        return [up5(kk >> 10), up5(kk >> 5), up5(kk), 255];
    }
    if mode == 3 {
        // CC_ALPHA
        if sel(b, o, 124) & 1 != 0 {
            let (i, c0) = if t & 16 != 0 {
                (
                    (word(b, o + 4) >> ((t & 15) * 2)) & 3,
                    [word(b, o + 11) >> 6, sel(b, o, 99), sel(b, o, 104), sel(b, o, 119)],
                )
            } else {
                ((word(b, o) >> (t * 2)) & 3, [sel(b, o, 64), sel(b, o, 69), sel(b, o, 74), sel(b, o, 109)])
            };
            let c1 = [sel(b, o, 79), sel(b, o, 84), sel(b, o, 89), sel(b, o, 114)];
            let v = |k: usize| match i {
                0 => up5(c0[k]),
                3 => up5(c1[k]),
                _ => lerp(3, i, up5(c0[k]), up5(c1[k])),
            };
            return [v(2), v(1), v(0), v(3)];
        }
        let i = ((word(b, o + if t & 16 != 0 { 4 } else { 0 }) >> ((t & 15) * 2)) & 3) as usize;
        if i == 3 {
            return [0; 4];
        }
        let a = up5(word(b, o + 12) >> (i * 5 + 13));
        let bit = i * 15;
        let kk = word(b, o + 8 + (bit >> 3)) >> (bit & 7);
        return [up5(kk >> 10), up5(kk >> 5), up5(kk), a];
    }
    // CC_MIXED
    let (i, c0, c1, glsb, selb) = if t & 16 != 0 {
        (
            (word(b, o + 4) >> ((t & 15) * 2)) & 3,
            [word(b, o + 11) >> 6, sel(b, o, 99), sel(b, o, 104)],
            [sel(b, o, 109), sel(b, o, 114), sel(b, o, 119)],
            sel(b, o, 126),
            sel(b, o, 33),
        )
    } else {
        (
            (word(b, o) >> (t * 2)) & 3,
            [sel(b, o, 64), sel(b, o, 69), sel(b, o, 74)],
            [sel(b, o, 79), sel(b, o, 84), sel(b, o, 89)],
            sel(b, o, 125),
            sel(b, o, 1),
        )
    };
    if sel(b, o, 124) & 1 != 0 {
        if i == 3 {
            return [0; 4];
        }
        let e0 = [up5(c0[0]), up5(c0[1]), up5(c0[2])];
        let e1 = [up5(c1[0]), up6(c1[1], glsb), up5(c1[2])];
        let v = |k: usize| match i {
            0 => e0[k],
            2 => e1[k],
            _ => (e0[k] + e1[k]) / 2,
        };
        return [v(2), v(1), v(0), 255];
    }
    let e0 = [up5(c0[0]), up6(c0[1], glsb ^ selb), up5(c0[2])];
    let e1 = [up5(c1[0]), up6(c1[1], glsb), up5(c1[2])];
    let v = |k: usize| match i {
        0 => e0[k],
        3 => e1[k],
        _ => lerp(3, i, e0[k], e1[k]),
    };
    [v(2), v(1), v(0), 255]
}

/// Decodes `bw` x `bh` x `depth` FXT1 blocks (tightly packed, image after image) into RGBA8 texels, `bw * 8`
/// texels per row. `rgb` formats read alpha 1.
pub fn decode_fxt1_blocks(src: &[u8], bw: usize, bh: usize, depth: usize, rgb: bool) -> Vec<u8> {
    let row_texels = bw * 8;
    let mut out = vec![0u8; row_texels * bh * 4 * depth * 4];
    for z in 0..depth {
        for by in 0..bh {
            for bx in 0..bw {
                let o = ((z * bh + by) * bw + bx) * 16;
                for y in 0..4 {
                    for x in 0..8 {
                        let t = if x < 4 { x } else { 12 + x } + y * 4;
                        let c = decode_texel(src, o, t);
                        let p = (((z * bh + by) * 4 + y) * row_texels + bx * 8 + x) * 4;
                        out[p] = c[0] as u8;
                        out[p + 1] = c[1] as u8;
                        out[p + 2] = c[2] as u8;
                        out[p + 3] = if rgb { 255 } else { c[3] as u8 };
                    }
                }
            }
        }
    }
    out
}

/// Writes the low `n` bits of `v` at bit `pos` of the block at `o`.
fn put(b: &mut [u8], o: usize, pos: usize, n: usize, v: u32) {
    for k in 0..n {
        if (v >> k) & 1 != 0 {
            b[o + ((pos + k) >> 3)] |= 1 << ((pos + k) & 7);
        }
    }
}

/// `Math.round`.
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

fn q5(x: f64) -> u32 {
    js_round(x * 31.0).clamp(0.0, 31.0) as u32
}

/// Encodes float RGBA texels (`width` x `height` x `depth`, four floats each, in [0, 1]) as FXT1 blocks; `alpha`:
/// the RGBA format (blocks with transparency use CC_ALPHA).
pub fn encode_fxt1(f: &[f32], width: usize, height: usize, depth: usize, alpha: bool) -> Vec<u8> {
    let (bw, bh) = (width.div_ceil(8), height.div_ceil(4));
    let mut out = vec![0u8; bw * bh * depth * 16];
    let mut px = [[0.0f64, 0.0, 0.0, 1.0]; 32];
    for z in 0..depth {
        for by in 0..bh {
            for bx in 0..bw {
                for (t, p) in px.iter_mut().enumerate() {
                    let lx = (if t & 16 != 0 { 4 } else { 0 }) + (t & 3);
                    let ly = (t & 15) >> 2;
                    let x = (width - 1).min(bx * 8 + lx);
                    let y = (height - 1).min(by * 4 + ly);
                    let s = ((z * height + y) * width + x) * 4;
                    for k in 0..4 {
                        p[k] = f64::from(f[s + k]).clamp(0.0, 1.0);
                    }
                    if !alpha {
                        p[3] = 1.0;
                    }
                }
                let o = ((z * bh + by) * bw + bx) * 16;
                if px.iter().any(|p| p[3] < 0.99) {
                    encode_alpha(&px, &mut out, o);
                } else {
                    encode_hi(&px, &mut out, o);
                }
            }
        }
    }
    out
}

/// The two texels farthest apart (over the first `n` channels).
fn farthest(px: &[[f64; 4]], n: usize) -> (usize, usize) {
    let (mut best, mut a, mut b) = (-1.0f64, 0, 0);
    for i in 0..px.len() {
        for j in i + 1..px.len() {
            let d: f64 = (0..n).map(|k| (px[i][k] - px[j][k]).powi(2)).sum();
            if d > best {
                best = d;
                a = i;
                b = j;
            }
        }
    }
    (a, b)
}

fn encode_hi(px: &[[f64; 4]; 32], out: &mut [u8], o: usize) {
    let (a, b) = farthest(px, 3);
    let e0 = [q5(px[a][0]), q5(px[a][1]), q5(px[a][2])];
    let e1 = [q5(px[b][0]), q5(px[b][1]), q5(px[b][2])];
    let pal: Vec<[u32; 3]> = (0..7u32)
        .map(|i| {
            std::array::from_fn(|k| match i {
                0 => up5(e0[k]),
                6 => up5(e1[k]),
                _ => lerp(6, i, up5(e0[k]), up5(e1[k])),
            })
        })
        .collect();
    for (t, p) in px.iter().enumerate() {
        let (mut bi, mut bd) = (0u32, f64::INFINITY);
        for (i, c) in pal.iter().enumerate() {
            let d: f64 = (0..3).map(|k| (f64::from(c[k]) - p[k] * 255.0).powi(2)).sum();
            if d < bd {
                bd = d;
                bi = i as u32;
            }
        }
        put(out, o, t * 3, 3, bi);
    }
    // Endpoints B, G, R of color 0 at bit 96, color 1 at 111; mode bits 126-127 zero (bit 125: color 1's red msb).
    put(out, o, 96, 5, e0[2]);
    put(out, o, 101, 5, e0[1]);
    put(out, o, 106, 5, e0[0]);
    put(out, o, 111, 5, e1[2]);
    put(out, o, 116, 5, e1[1]);
    put(out, o, 121, 5, e1[0]);
}

fn encode_alpha(px: &[[f64; 4]; 32], out: &mut [u8], o: usize) {
    // Three RGBA5555 colors (the two farthest texels and the texel farthest from both), index 3: transparent black.
    let (a, b) = farthest(px, 4);
    let (mut c, mut cd) = (a, -1.0f64);
    for t in 0..32 {
        let d = |u: usize| -> f64 { (0..4).map(|k| (px[t][k] - px[u][k]).powi(2)).sum() };
        let m = d(a).min(d(b));
        if m > cd {
            cd = m;
            c = t;
        }
    }
    let cols: Vec<[u32; 4]> = [a, b, c].iter().map(|&t| std::array::from_fn(|k| q5(px[t][k]))).collect();
    for (t, p) in px.iter().enumerate() {
        let (mut bi, mut bd) = (0u32, f64::INFINITY);
        for i in 0..4usize {
            let v: [u32; 4] = cols.get(i).map_or([0; 4], |c| std::array::from_fn(|k| up5(c[k])));
            let d: f64 = (0..4).map(|k| (f64::from(v[k]) - p[k] * 255.0).powi(2)).sum();
            if d < bd {
                bd = d;
                bi = i as u32;
            }
        }
        put(out, o, (if t & 16 != 0 { 32 } else { 0 }) + (t & 15) * 2, 2, bi);
    }
    for (i, col) in cols.iter().enumerate() {
        put(out, o, 64 + i * 15, 5, col[2]);
        put(out, o, 69 + i * 15, 5, col[1]);
        put(out, o, 74 + i * 15, 5, col[0]);
        put(out, o, 109 + i * 5, 5, col[3]);
    }
    put(out, o, 125, 3, 3); // CC_ALPHA, lerp 0 (bit 124)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opaque RGBA floats of a gradient, encoded as CC_HI blocks and decoded back within the 5-bit precision of
    /// the endpoints and the 7-color palette.
    #[test]
    fn opaque_round_trip() {
        let (w, h) = (8usize, 4usize);
        let mut f = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let v = (x + y) as f32 / 10.0;
                f.extend_from_slice(&[v, 1.0 - v, 0.5, 1.0]);
            }
        }
        let blocks = encode_fxt1(&f, w, h, 1, true);
        assert_eq!(blocks.len(), 16);
        assert!(blocks[15] >> 5 < 2, "CC_HI");
        let px = decode_fxt1_blocks(&blocks, 1, 1, 1, false);
        for i in 0..w * h {
            for k in 0..3 {
                let want = f[i * 4 + k] * 255.0;
                assert!((f32::from(px[i * 4 + k]) - want).abs() < 40.0, "texel {i} channel {k}: {} vs {want}", px[i * 4 + k]);
            }
            assert_eq!(px[i * 4 + 3], 255);
        }
    }

    #[test]
    fn transparent_texels_use_cc_alpha() {
        let (w, h) = (8usize, 4usize);
        let mut f = vec![0.0f32; w * h * 4];
        for i in 0..w * h {
            f[i * 4] = 1.0;
            f[i * 4 + 3] = if i % 2 == 0 { 1.0 } else { 0.0 };
        }
        let blocks = encode_fxt1(&f, w, h, 1, true);
        assert_eq!(blocks[15] >> 5, 3);
        let px = decode_fxt1_blocks(&blocks, 1, 1, 1, false);
        for i in 0..w * h {
            let a = px[i * 4 + 3];
            assert_eq!(a == 0, i % 2 == 1, "texel {i}");
            if a != 0 {
                assert_eq!(px[i * 4], 255);
            }
        }
        // RGB textures read alpha 1.
        let rgb = decode_fxt1_blocks(&blocks, 1, 1, 1, true);
        assert!(rgb.chunks(4).all(|p| p[3] == 255));
    }

    #[test]
    fn zero_block_decodes_to_black() {
        let px = decode_fxt1_blocks(&[0u8; 16], 1, 1, 1, false);
        assert!(px.chunks(4).all(|p| p[..3] == [0, 0, 0]));
    }
}
