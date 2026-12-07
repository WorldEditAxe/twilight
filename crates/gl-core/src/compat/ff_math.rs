//! Small numeric helpers shared by the fixed-function state modules (port of `src/gl/compat/ff-math.ts`).

/// Signed normalized integer to float (GL 4.6 section 2.3.5.1).
pub fn snorm(v: f64, bits: i32) -> f64 {
    (v / (2f64.powi(bits - 1) - 1.0)).max(-1.0)
}

#[allow(dead_code)]
pub fn unorm(v: f64, bits: i32) -> f64 {
    v / (2f64.powi(bits) - 1.0)
}

/// JavaScript's `Math.round` (ties toward +infinity).
pub fn js_round(x: f64) -> f64 {
    let r = x.floor();
    if x - r >= 0.5 {
        r + 1.0
    } else {
        r
    }
}

/// `Math.round(x)` as the `GLint` a query writes (saturating; NaN is 0).
pub fn round_i32(x: f64) -> i32 {
    js_round(x) as i32
}

/// Float color component to integer (GL 4.6 section 2.3.5.2: [-1, 1] -> full integer range).
pub fn color_to_int(c: f64) -> i32 {
    let v = js_round(c * 2147483647.0);
    v.clamp(-2147483648.0, 2147483647.0) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        assert_eq!(snorm(i32::MAX as f64, 32), 1.0);
        assert_eq!(snorm(i32::MIN as f64, 32), -1.0);
        assert_eq!(color_to_int(1.0), i32::MAX);
        assert_eq!(color_to_int(-2.0), i32::MIN);
        assert_eq!(color_to_int(0.0), 0);
        assert_eq!(round_i32(2.5), 3);
        assert_eq!(round_i32(-2.5), -2);
        assert_eq!(round_i32(f64::NAN), 0);
    }
}
