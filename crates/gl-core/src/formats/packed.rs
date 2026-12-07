//! Float helpers: IEEE half floats, the unsigned small floats of R11F_G11F_B10F and shared-exponent RGB9_E5.
//!
//! All functions are bit-exact ports of the TypeScript engine's `packed-float.ts`.

/// JavaScript `Math.round`: halves round toward positive infinity.
pub(crate) fn js_round(v: f64) -> f64 {
    let f = v.floor();
    if v - f >= 0.5 {
        f + 1.0
    } else {
        f
    }
}

/// float32 -> IEEE half bits, round to nearest even. NaN maps to a quiet NaN, overflow to infinity.
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut e = ((x >> 23) & 0xff) as i32;
    let m = x & 0x7f_ffff;
    if e == 255 {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    e = e - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let mm = m | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = mm >> shift;
        let rem = mm & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// IEEE half bits -> float32 (exact; every NaN becomes the canonical NaN).
pub fn f16_to_f32(h: u16) -> f32 {
    let neg = h & 0x8000 != 0;
    let e = (h >> 10) & 31;
    let m = (h & 1023) as u32;
    let mag = match e {
        0 => m as f32 * f32::from_bits(0x3380_0000), // 2^-24
        31 => {
            if m != 0 {
                return f32::NAN;
            }
            f32::INFINITY
        }
        _ => f32::from_bits(((e as u32 + 112) << 23) | (m << 13)),
    };
    if neg {
        -mag
    } else {
        mag
    }
}

/// Encodes an unsigned small float (5-bit exponent, `mb` mantissa bits).
fn encode_ufloat(v: f64, mb: u32) -> u32 {
    if v.is_nan() {
        return (31 << mb) | 1;
    }
    if v <= 0.0 {
        return 0;
    }
    if v == f64::INFINITY {
        return 31 << mb;
    }
    let mmask = (1u32 << mb) - 1;
    let max_finite = (30 << mb) | mmask;
    let mut e = v.log2().floor() as i32;
    if 2f64.powi(e) > v {
        e -= 1;
    } else if 2f64.powi(e + 1) <= v {
        e += 1;
    }
    if e < -14 {
        // denormal (may round up into the first normal)
        return js_round(v * 2f64.powi(14 + mb as i32)) as u32;
    }
    let mut m = js_round((v * 2f64.powi(-e) - 1.0) * (1u32 << mb) as f64) as u32;
    if m == 1 << mb {
        m = 0;
        e += 1;
    }
    if e > 15 {
        return max_finite;
    }
    (((e + 15) as u32) << mb) | m
}

/// Decodes an unsigned small float with `mb` mantissa bits.
pub fn decode_ufloat(x: u32, mb: u32) -> f64 {
    let e = (x >> mb) as i32;
    let m = x & ((1 << mb) - 1);
    if e == 0 {
        return m as f64 * 2f64.powi(-14 - mb as i32);
    }
    if e == 31 {
        return if m != 0 { f64::NAN } else { f64::INFINITY };
    }
    2f64.powi(e - 15) * (1.0 + m as f64 / (1u32 << mb) as f64)
}

/// Packs RGB into `GL_UNSIGNED_INT_10F_11F_11F_REV` / `rg11b10ufloat` bits (negative values become 0).
pub fn pack_r11g11b10f(r: f64, g: f64, b: f64) -> u32 {
    encode_ufloat(r, 6) | (encode_ufloat(g, 6) << 11) | (encode_ufloat(b, 5) << 22)
}

/// Unpacks `rg11b10ufloat` bits into RGB.
pub fn unpack_r11g11b10f(w: u32) -> [f64; 3] {
    [decode_ufloat(w & 0x7ff, 6), decode_ufloat((w >> 11) & 0x7ff, 6), decode_ufloat((w >> 22) & 0x3ff, 5)]
}

const RGB9E5_MAX: f64 = (511.0 / 512.0) * 65536.0;

/// Packs RGB into `GL_UNSIGNED_INT_5_9_9_9_REV` / `rgb9e5ufloat` bits (EXT_texture_shared_exponent).
pub fn pack_rgb9e5(r: f64, g: f64, b: f64) -> u32 {
    // NaN and negatives -> 0
    let cl = |v: f64| if v > 0.0 { v.min(RGB9E5_MAX) } else { 0.0 };
    let (rc, gc, bc) = (cl(r), cl(g), cl(b));
    let maxc = rc.max(gc).max(bc);
    let mut ep = (if maxc > 0.0 { (maxc.log2().floor() as i32).max(-16) } else { -16 }) + 16;
    // log2 rounding guard (the TS port lacks the `ep > 0` check and produced a negative exponent for tiny values)
    if maxc > 0.0 && ep > 0 && 2f64.powi(ep - 16) > maxc {
        ep -= 1;
    }
    let mut denom = 2f64.powi(ep - 24);
    let maxm = js_round(maxc / denom);
    if maxm == 512.0 {
        denom *= 2.0;
        ep += 1;
    }
    let q = |c: f64| js_round(c / denom) as u32;
    q(rc) | (q(gc) << 9) | (q(bc) << 18) | ((ep as u32) << 27)
}

/// Unpacks `rgb9e5ufloat` bits into RGB.
pub fn unpack_rgb9e5(w: u32) -> [f64; 3] {
    let s = 2f64.powi((w >> 27) as i32 - 24);
    [(w & 0x1ff) as f64 * s, ((w >> 9) & 0x1ff) as f64 * s, ((w >> 18) & 0x1ff) as f64 * s]
}
