//! 4x4 matrix helpers for the compatibility profile matrix stacks (port of `src/gl/ff/math.ts`). Matrices are
//! column-major `[f64; 16]` (GL order: element (row r, column c) is `m[c * 4 + r]`); the stacks keep double
//! precision like `glLoadMatrixd` allows, and are converted to float when they reach shaders.

use gl_shader::jsmath;

pub type Mat4 = [f64; 16];

pub fn identity() -> Mat4 {
    let mut m = [0.0; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m
}

pub fn is_identity(m: &Mat4) -> bool {
    m.iter().enumerate().all(|(i, &v)| v == if i % 5 == 0 { 1.0 } else { 0.0 })
}

/// `a * b`.
pub fn multiply(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut r = [0.0; 16];
    for c in 0..4 {
        for row in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + row] * b[c * 4 + k];
            }
            r[c * 4 + row] = s;
        }
    }
    r
}

pub fn transpose(m: &Mat4) -> Mat4 {
    let mut r = [0.0; 16];
    for c in 0..4 {
        for row in 0..4 {
            r[row * 4 + c] = m[c * 4 + row];
        }
    }
    r
}

/// General 4x4 inverse (the zero matrix when singular, which is what GL leaves undefined).
pub fn invert(m: &Mat4) -> Mat4 {
    let mut inv = [0.0; 16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if det == 0.0 || !det.is_finite() {
        return [0.0; 16];
    }
    for v in &mut inv {
        *v /= det;
    }
    inv
}

/// Column-major 3x3 inverse transpose of the upper-left 3x3 (the normal matrix), as 9 numbers.
pub fn normal_matrix(m: &Mat4) -> [f64; 9] {
    let (a, b, c) = (m[0], m[4], m[8]);
    let (d, e, f) = (m[1], m[5], m[9]);
    let (g, h, i) = (m[2], m[6], m[10]);
    let (ca, cb, cc) = (e * i - f * h, -(d * i - f * g), d * h - e * g);
    let (cd, ce, cf) = (-(b * i - c * h), a * i - c * g, -(a * h - b * g));
    let (cg, ch, ci) = (b * f - c * e, -(a * f - c * d), a * e - b * d);
    let det = a * ca + b * cb + c * cc;
    if det == 0.0 || !det.is_finite() {
        return [0.0; 9];
    }
    // inverse = adj / det with adj = cofactor^T; inverse transpose = cofactor / det.
    [ca / det, cd / det, cg / det, cb / det, ce / det, ch / det, cc / det, cf / det, ci / det]
}

pub fn translate(x: f64, y: f64, z: f64) -> Mat4 {
    let mut m = identity();
    m[12] = x;
    m[13] = y;
    m[14] = z;
    m
}

pub fn scale(x: f64, y: f64, z: f64) -> Mat4 {
    let mut m = identity();
    m[0] = x;
    m[5] = y;
    m[10] = z;
    m
}

/// JavaScript's `Math.hypot` (V8: scaling by the largest magnitude, Kahan summation), so that rotation axes
/// normalize bit-identically to the TypeScript engine.
pub fn js_hypot(v: &[f64]) -> f64 {
    let mut max = 0.0f64;
    let mut nan = false;
    for &x in v {
        if x.is_infinite() {
            return f64::INFINITY;
        }
        if x.is_nan() {
            nan = true;
        }
        let a = x.abs();
        if a > max {
            max = a;
        }
    }
    if nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for &x in v {
        let n = x.abs() / max;
        let summand = n * n - compensation;
        let preliminary = sum + summand;
        compensation = (preliminary - sum) - summand;
        sum = preliminary;
    }
    sum.sqrt() * max
}

/// `glRotate`: angle in degrees about (x, y, z) (normalized; a zero axis gives the identity).
pub fn rotate(angle: f64, x: f64, y: f64, z: f64) -> Mat4 {
    let len = js_hypot(&[x, y, z]);
    if len == 0.0 {
        return identity();
    }
    let (x, y, z) = (x / len, y / len, z / len);
    let a = (angle * std::f64::consts::PI) / 180.0;
    let c = jsmath::cos(a);
    let s = jsmath::sin(a);
    let t = 1.0 - c;
    let mut m = identity();
    m[0] = x * x * t + c;
    m[1] = y * x * t + z * s;
    m[2] = x * z * t - y * s;
    m[4] = x * y * t - z * s;
    m[5] = y * y * t + c;
    m[6] = y * z * t + x * s;
    m[8] = x * z * t + y * s;
    m[9] = y * z * t - x * s;
    m[10] = z * z * t + c;
    m
}

pub fn ortho(l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) -> Mat4 {
    let mut m = identity();
    m[0] = 2.0 / (r - l);
    m[5] = 2.0 / (t - b);
    m[10] = -2.0 / (f - n);
    m[12] = -(r + l) / (r - l);
    m[13] = -(t + b) / (t - b);
    m[14] = -(f + n) / (f - n);
    m
}

pub fn frustum(l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) -> Mat4 {
    let mut m = [0.0; 16];
    m[0] = (2.0 * n) / (r - l);
    m[5] = (2.0 * n) / (t - b);
    m[8] = (r + l) / (r - l);
    m[9] = (t + b) / (t - b);
    m[10] = -(f + n) / (f - n);
    m[11] = -1.0;
    m[14] = -(2.0 * f * n) / (f - n);
    m
}

/// `m * v` (column vector).
pub fn transform_vec4(m: &Mat4, v: [f64; 4]) -> [f64; 4] {
    let mut r = [0.0; 4];
    for (row, o) in r.iter_mut().enumerate() {
        *o = m[row] * v[0] + m[4 + row] * v[1] + m[8 + row] * v[2] + m[12 + row] * v[3];
    }
    r
}

/// `v * m` (row vector times matrix): planes are transformed by the inverse model-view this way.
pub fn row_times_mat(v: [f64; 4], m: &Mat4) -> [f64; 4] {
    let mut r = [0.0; 4];
    for (c, o) in r.iter_mut().enumerate() {
        *o = v[0] * m[c * 4] + v[1] * m[c * 4 + 1] + v[2] * m[c * 4 + 2] + v[3] * m[c * 4 + 3];
    }
    r
}

/// Upper-left 3x3 of `m` times (x, y, z).
pub fn transform_dir(m: &Mat4, v: [f64; 3]) -> [f64; 3] {
    let mut r = [0.0; 3];
    for (row, o) in r.iter_mut().enumerate() {
        *o = m[row] * v[0] + m[4 + row] * v[1] + m[8 + row] * v[2];
    }
    r
}

/// A column-major matrix from 16 numbers (missing entries read as NaN, like the TS engine's `m[i]` of a short array).
pub fn from_slice(m: &[f64]) -> Mat4 {
    let mut r = [f64::NAN; 16];
    for (o, v) in r.iter_mut().zip(m) {
        *o = *v;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &Mat4, b: &Mat4) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn multiply_and_invert() {
        let a = multiply(&translate(1.0, 2.0, 3.0), &scale(2.0, 3.0, 4.0));
        assert_eq!(a[12..15], [1.0, 2.0, 3.0]);
        assert_eq!([a[0], a[5], a[10]], [2.0, 3.0, 4.0]);
        assert!(close(&multiply(&a, &invert(&a)), &identity()));
        assert_eq!(invert(&[0.0; 16]), [0.0; 16]);
        assert!(is_identity(&identity()));
        assert!(!is_identity(&a));
    }

    #[test]
    fn rotate_quarter_turn_about_z() {
        let m = rotate(90.0, 0.0, 0.0, 1.0);
        let v = transform_vec4(&m, [1.0, 0.0, 0.0, 1.0]);
        assert!(v[0].abs() < 1e-15 && (v[1] - 1.0).abs() < 1e-15);
        assert_eq!(rotate(45.0, 0.0, 0.0, 0.0), identity());
        assert!(close(&rotate(30.0, 0.0, 0.0, 5.0), &rotate(30.0, 0.0, 0.0, 1.0)));
    }

    #[test]
    fn ortho_and_frustum() {
        let o = ortho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
        assert_eq!([o[0], o[5], o[10], o[14]], [1.0, 1.0, -1.0, 0.0]);
        let f = frustum(-1.0, 1.0, -1.0, 1.0, 1.0, 3.0);
        assert_eq!([f[0], f[5], f[10], f[11], f[14]], [1.0, 1.0, -2.0, -1.0, -3.0]);
    }

    #[test]
    fn transpose_normal_and_planes() {
        let mut m = identity();
        m[4] = 5.0;
        assert_eq!(transpose(&m)[1], 5.0);
        assert_eq!(normal_matrix(&scale(2.0, 4.0, 8.0)), [0.5, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.125]);
        assert_eq!(normal_matrix(&[0.0; 16]), [0.0; 9]);
        let inv = invert(&translate(1.0, 0.0, 0.0));
        assert_eq!(row_times_mat([1.0, 0.0, 0.0, 0.0], &inv), [1.0, 0.0, 0.0, -1.0]);
        assert_eq!(transform_dir(&translate(5.0, 5.0, 5.0), [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn hypot_matches_js() {
        assert_eq!(js_hypot(&[3.0, 4.0, 0.0]), 5.0);
        assert_eq!(js_hypot(&[0.0, 0.0, 0.0]), 0.0);
        assert!(js_hypot(&[f64::NAN, 1.0]).is_nan());
        assert_eq!(js_hypot(&[f64::NAN, f64::INFINITY]), f64::INFINITY);
    }
}
