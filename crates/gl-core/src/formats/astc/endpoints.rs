//! ASTC color endpoint decoding: the LDR modes and the HDR modes (12-bit logarithmic values).

pub(super) type Rgba = [i32; 4];

pub(super) fn clamp255(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// `bit_transfer_signed(a, b)`: returns `(a, b)`.
pub(super) fn bit_transfer_signed(a: i32, b: i32) -> (i32, i32) {
    let mut b = b >> 1;
    b |= a & 0x80;
    let mut a = a >> 1;
    a &= 0x3f;
    if a & 0x20 != 0 {
        a -= 0x40;
    }
    (a, b)
}

pub(super) fn blue_contract(r: i32, g: i32, b: i32, a: i32) -> Rgba {
    [(r + b) >> 1, (g + b) >> 1, b, a]
}

/// Endpoints as 16-bit values with per-channel kinds: `lns[c]` is set for HDR (LNS) channels, else UNORM16.
pub(super) struct Endpoints16 {
    pub(super) e0: Rgba,
    pub(super) e1: Rgba,
    pub(super) lns: [bool; 4],
    /// HDR endpoints decoded in the LDR profile: the partition's texels are error texels.
    pub(super) error: bool,
}

pub(super) fn clamp12(v: i32) -> i32 {
    v.clamp(0, 0xfff)
}

/// CEM 2: HDR luminance, large range.
pub(super) fn hdr_lum_large(v0: i32, v1: i32) -> (i32, i32) {
    if v1 >= v0 {
        (v0 << 4, v1 << 4)
    } else {
        ((v1 << 4) + 8, (v0 << 4) - 8)
    }
}

/// CEM 3: HDR luminance, small range.
pub(super) fn hdr_lum_small(v0: i32, v1: i32) -> (i32, i32) {
    let (y0, y1);
    if v0 & 0x80 != 0 {
        y0 = ((v1 & 0xe0) << 4) | ((v0 & 0x7f) << 2);
        y1 = (v1 & 0x1f) << 2;
    } else {
        y0 = ((v1 & 0xf0) << 4) | ((v0 & 0x7f) << 1);
        y1 = (v1 & 0xf) << 1;
    }
    (y0, (y1 + y0).min(0xfff))
}

/// CEM 7: HDR RGB, base + scale. Returns 12-bit `[rgb0, rgb1]`.
pub(super) fn hdr_rgb_scale(v0: i32, v1: i32, v2: i32, v3: i32) -> ([i32; 3], [i32; 3]) {
    let modeval = ((v0 & 0xc0) >> 6) | (((v1 & 0x80) >> 7) << 2) | (((v2 & 0x80) >> 7) << 3);
    let (majcomp, mode) = if modeval & 0xc != 0xc {
        (modeval >> 2, modeval & 3)
    } else if modeval != 0xf {
        (modeval & 3, 4)
    } else {
        (0, 5)
    };
    let (mut red, mut green, mut blue, mut scale) = (v0 & 0x3f, v1 & 0x1f, v2 & 0x1f, v3 & 0x1f);
    let (bit0, bit1, bit2, bit3) = ((v1 >> 6) & 1, (v1 >> 5) & 1, (v2 >> 6) & 1, (v2 >> 5) & 1);
    let (bit4, bit5, bit6) = ((v3 >> 7) & 1, (v3 >> 6) & 1, (v3 >> 5) & 1);
    let oh = 1 << mode;
    if oh & 0x30 != 0 {
        green |= bit0 << 6;
    }
    if oh & 0x3a != 0 {
        green |= bit1 << 5;
    }
    if oh & 0x30 != 0 {
        blue |= bit2 << 6;
    }
    if oh & 0x3a != 0 {
        blue |= bit3 << 5;
    }
    if oh & 0x3d != 0 {
        scale |= bit6 << 5;
    }
    if oh & 0x2d != 0 {
        scale |= bit5 << 6;
    }
    if oh & 0x04 != 0 {
        scale |= bit4 << 7;
    }
    if oh & 0x3b != 0 {
        red |= bit4 << 6;
    }
    if oh & 0x04 != 0 {
        red |= bit3 << 6;
    }
    if oh & 0x10 != 0 {
        red |= bit5 << 7;
    }
    if oh & 0x0f != 0 {
        red |= bit2 << 7;
    }
    if oh & 0x05 != 0 {
        red |= bit1 << 8;
    }
    if oh & 0x0a != 0 {
        red |= bit0 << 8;
    }
    if oh & 0x05 != 0 {
        red |= bit0 << 9;
    }
    if oh & 0x02 != 0 {
        red |= bit6 << 9;
    }
    if oh & 0x01 != 0 {
        red |= bit3 << 10;
    }
    if oh & 0x02 != 0 {
        red |= bit5 << 10;
    }
    let sh = [1, 1, 2, 3, 4, 5][mode as usize];
    red <<= sh;
    green <<= sh;
    blue <<= sh;
    scale <<= sh;
    // Modes 0..4 store green and blue as differences from red.
    if mode != 5 {
        green = red - green;
        blue = red - blue;
    }
    if majcomp == 1 {
        std::mem::swap(&mut red, &mut green);
    } else if majcomp == 2 {
        std::mem::swap(&mut red, &mut blue);
    }
    ([clamp12(red - scale), clamp12(green - scale), clamp12(blue - scale)], [clamp12(red), clamp12(green), clamp12(blue)])
}

/// CEM 11 (and the RGB of 14 / 15): HDR RGB, direct. Returns 12-bit `[rgb0, rgb1]`.
pub(super) fn hdr_rgb(v: &[i32]) -> ([i32; 3], [i32; 3]) {
    let (v0, v1, v2, v3, v4, v5) = (v[0], v[1], v[2], v[3], v[4], v[5]);
    let modeval = ((v1 & 0x80) >> 7) | (((v2 & 0x80) >> 7) << 1) | (((v3 & 0x80) >> 7) << 2);
    let majcomp = ((v4 & 0x80) >> 7) | (((v5 & 0x80) >> 7) << 1);
    if majcomp == 3 {
        return ([v0 << 4, v2 << 4, (v4 & 0x7f) << 5], [v1 << 4, v3 << 4, (v5 & 0x7f) << 5]);
    }
    let mut a = v0 | ((v1 & 0x40) << 2);
    let (mut b0, mut b1, mut c, mut d0, mut d1) = (v2 & 0x3f, v3 & 0x3f, v1 & 0x3f, v4 & 0x7f, v5 & 0x7f);
    let dbits = [7, 6, 7, 6, 5, 6, 5, 6][modeval as usize];
    let (bit0, bit1, bit2, bit3) = ((v2 >> 6) & 1, (v3 >> 6) & 1, (v4 >> 6) & 1, (v5 >> 6) & 1);
    let (bit4, bit5) = ((v4 >> 5) & 1, (v5 >> 5) & 1);
    let oh = 1 << modeval;
    if oh & 0xa4 != 0 {
        a |= bit0 << 9;
    }
    if oh & 0x8 != 0 {
        a |= bit2 << 9;
    }
    if oh & 0x50 != 0 {
        a |= bit4 << 9;
    }
    if oh & 0x50 != 0 {
        a |= bit5 << 10;
    }
    if oh & 0xa0 != 0 {
        a |= bit1 << 10;
    }
    if oh & 0xc0 != 0 {
        a |= bit2 << 11;
    }
    if oh & 0x4 != 0 {
        c |= bit1 << 6;
    }
    if oh & 0xe8 != 0 {
        c |= bit3 << 6;
    }
    if oh & 0x20 != 0 {
        c |= bit2 << 7;
    }
    if oh & 0x5b != 0 {
        b0 |= bit0 << 6;
        b1 |= bit1 << 6;
    }
    if oh & 0x12 != 0 {
        b0 |= bit2 << 7;
        b1 |= bit3 << 7;
    }
    if oh & 0xaf != 0 {
        d0 |= bit4 << 5;
        d1 |= bit5 << 5;
    }
    if oh & 0x5 != 0 {
        d0 |= bit2 << 6;
        d1 |= bit3 << 6;
    }
    // Sign-extend the dbits-bit differences.
    let sx = 32 - dbits;
    d0 = (d0 << sx) >> sx;
    d1 = (d1 << sx) >> sx;
    let vs = (modeval >> 1) ^ 3;
    a <<= vs;
    b0 <<= vs;
    b1 <<= vs;
    c <<= vs;
    d0 *= 1 << vs;
    d1 *= 1 << vs;
    let mut rgb0 = [clamp12(a - c), clamp12(a - b0 - c - d0), clamp12(a - b1 - c - d1)];
    let mut rgb1 = [clamp12(a), clamp12(a - b0), clamp12(a - b1)];
    if majcomp == 1 {
        rgb0 = [rgb0[1], rgb0[0], rgb0[2]];
        rgb1 = [rgb1[1], rgb1[0], rgb1[2]];
    } else if majcomp == 2 {
        rgb0 = [rgb0[2], rgb0[1], rgb0[0]];
        rgb1 = [rgb1[2], rgb1[1], rgb1[0]];
    }
    (rgb0, rgb1)
}

/// The HDR alpha of CEM 15. Returns 12-bit `[a0, a1]`.
pub(super) fn hdr_alpha(v6: i32, v7: i32) -> (i32, i32) {
    let sel = ((v6 >> 7) & 1) | ((v7 >> 6) & 2);
    let mut v6 = v6 & 0x7f;
    let mut v7 = v7 & 0x7f;
    if sel == 3 {
        return (v6 << 5, v7 << 5);
    }
    v6 |= (v7 << (sel + 1)) & 0x780;
    v7 &= 0x3f >> sel;
    v7 ^= 32 >> sel;
    v7 -= 32 >> sel;
    v6 <<= 4 - sel;
    v7 *= 1 << (4 - sel);
    v7 += v6;
    (v6, clamp12(v7))
}

/// Endpoints of an HDR color endpoint mode (2, 3, 7, 11, 14, 15) as 16-bit values; `None` for other modes.
pub(super) fn decode_hdr_endpoints(mode: i32, v: &[i32]) -> Option<Endpoints16> {
    let all = [true; 4];
    match mode {
        2 | 3 => {
            let (y0, y1) = if mode == 2 { hdr_lum_large(v[0], v[1]) } else { hdr_lum_small(v[0], v[1]) };
            Some(Endpoints16 { e0: [y0 << 4, y0 << 4, y0 << 4, 0x7800], e1: [y1 << 4, y1 << 4, y1 << 4, 0x7800], lns: all, error: false })
        }
        7 => {
            let (c0, c1) = hdr_rgb_scale(v[0], v[1], v[2], v[3]);
            Some(Endpoints16 {
                e0: [c0[0] << 4, c0[1] << 4, c0[2] << 4, 0x7800],
                e1: [c1[0] << 4, c1[1] << 4, c1[2] << 4, 0x7800],
                lns: all,
                error: false,
            })
        }
        11 | 14 | 15 => {
            let (c0, c1) = hdr_rgb(v);
            let (mut a0, mut a1, mut alns) = (0x7800, 0x7800, true);
            if mode == 14 {
                // LDR alpha: UNORM16.
                a0 = v[6] * 257;
                a1 = v[7] * 257;
                alns = false;
            } else if mode == 15 {
                let (x0, x1) = hdr_alpha(v[6], v[7]);
                a0 = x0 << 4;
                a1 = x1 << 4;
            }
            Some(Endpoints16 {
                e0: [c0[0] << 4, c0[1] << 4, c0[2] << 4, a0],
                e1: [c1[0] << 4, c1[1] << 4, c1[2] << 4, a1],
                lns: [true, true, true, alns],
                error: false,
            })
        }
        _ => None,
    }
}

/// A 16-bit LNS value -> FP16 bits (ASTC HDR: piecewise linear mantissa, clamped below infinity).
pub fn lns_to_half(p: u32) -> u32 {
    let (mc, ec) = (p & 0x7ff, p >> 11);
    let mt = if mc < 512 {
        mc * 3
    } else if mc < 1536 {
        mc * 4 - 512
    } else {
        mc * 5 - 2048
    };
    ((ec << 10) | (mt >> 3)).min(0x7bff)
}

/// UNORM16 -> FP16 bits, as the decoders convert the UNORM16 results of LDR endpoints (0xFFFF is exactly 1.0; the
/// mantissa is truncated, as in the ARM reference decoder astcenc).
pub fn unorm16_to_half_hdr(p: u32) -> u32 {
    if p == 0xffff {
        return 0x3c00;
    }
    if p < 4 {
        return p << 8;
    }
    let lz = p.leading_zeros() - 16;
    let m = ((p << (lz + 1)) & 0xffff) >> 6;
    m | ((14 - lz) << 10)
}

/// Endpoints of an LDR color endpoint mode (`None`: an HDR mode, decoded as an error in the LDR profile).
pub(super) fn decode_endpoints(mode: i32, v: &[i32]) -> Option<(Rgba, Rgba)> {
    Some(match mode {
        0 => ([v[0], v[0], v[0], 255], [v[1], v[1], v[1], 255]),
        1 => {
            let l0 = (v[0] >> 2) | (v[1] & 0xc0);
            let l1 = (l0 + (v[1] & 0x3f)).min(255);
            ([l0, l0, l0, 255], [l1, l1, l1, 255])
        }
        4 => ([v[0], v[0], v[0], v[2]], [v[1], v[1], v[1], v[3]]),
        5 => {
            let (a1, a0) = bit_transfer_signed(v[1], v[0]);
            let (b3, b2) = bit_transfer_signed(v[3], v[2]);
            let l = clamp255(a0 + a1);
            ([a0, a0, a0, b2], [l, l, l, clamp255(b2 + b3)])
        }
        6 => ([(v[0] * v[3]) >> 8, (v[1] * v[3]) >> 8, (v[2] * v[3]) >> 8, 255], [v[0], v[1], v[2], 255]),
        8 | 12 => {
            let (a0, a1) = if mode == 12 { (v[6], v[7]) } else { (255, 255) };
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                ([v[0], v[2], v[4], a0], [v[1], v[3], v[5], a1])
            } else {
                (blue_contract(v[1], v[3], v[5], a1), blue_contract(v[0], v[2], v[4], a0))
            }
        }
        9 | 13 => {
            let (d1, c0) = bit_transfer_signed(v[1], v[0]);
            let (d3, c2) = bit_transfer_signed(v[3], v[2]);
            let (d5, c4) = bit_transfer_signed(v[5], v[4]);
            let (mut a0, mut a1) = (255, 255);
            if mode == 13 {
                let (d7, c6) = bit_transfer_signed(v[7], v[6]);
                a0 = c6;
                a1 = c6 + d7;
            }
            let (e0, e1) = if d1 + d3 + d5 >= 0 {
                ([c0, c2, c4, a0], [c0 + d1, c2 + d3, c4 + d5, a1])
            } else {
                (blue_contract(c0 + d1, c2 + d3, c4 + d5, a1), blue_contract(c0, c2, c4, a0))
            };
            (e0.map(clamp255), e1.map(clamp255))
        }
        10 => ([(v[0] * v[3]) >> 8, (v[1] * v[3]) >> 8, (v[2] * v[3]) >> 8, v[4]], [v[0], v[1], v[2], v[5]]),
        _ => return None,
    })
}
