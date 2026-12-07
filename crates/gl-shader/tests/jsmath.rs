//! `jsmath` against V8's `Math.*` (Node): `<GL_SHADER_MATHVEC>/<fn>.bin` hold records of little-endian f64
//! `[x, result]` (or `[x, y, result]`) produced by `tests/genmath.mjs` (`node genmath.mjs <dir> 200000`) (random + edge inputs, results as `Math.*`
//! returned them). Ignored; needs the vectors. The comparison is on the bit patterns (any NaN equals any NaN).

use gl_shader::jsmath;

fn dir() -> String {
    std::env::var("GL_SHADER_MATHVEC").unwrap_or_else(|_| "/home/agent/p3/corpus/mathvec".to_string())
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn load(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(format!("{}/{}.bin", dir(), name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn check1(name: &str, f: fn(f64) -> f64) -> (usize, usize) {
    let v = load(name);
    let (mut n, mut bad) = (0, 0);
    for r in v.chunks_exact(2) {
        n += 1;
        let got = f(r[0]);
        if !same(got, r[1]) {
            bad += 1;
            if bad <= 3 {
                eprintln!("{name}({:e} = {:016x}): rust {:e} ({:016x}) node {:e} ({:016x})", r[0], r[0].to_bits(), got, got.to_bits(), r[1], r[1].to_bits());
            }
        }
    }
    (n, bad)
}

fn check2(name: &str, f: fn(f64, f64) -> f64) -> (usize, usize) {
    let v = load(name);
    let (mut n, mut bad) = (0, 0);
    for r in v.chunks_exact(3) {
        n += 1;
        let got = f(r[0], r[1]);
        if !same(got, r[2]) {
            bad += 1;
            if bad <= 3 {
                eprintln!("{name}({:e}, {:e}): rust {:e} ({:016x}) node {:e} ({:016x})", r[0], r[1], got, got.to_bits(), r[2], r[2].to_bits());
            }
        }
    }
    (n, bad)
}

#[test]
#[ignore]
fn jsmath_matches_node() {
    let unary: [(&str, fn(f64) -> f64); 18] = [
        ("sin", jsmath::sin),
        ("cos", jsmath::cos),
        ("tan", jsmath::tan),
        ("asin", jsmath::asin),
        ("acos", jsmath::acos),
        ("atan", jsmath::atan),
        ("sinh", jsmath::sinh),
        ("cosh", jsmath::cosh),
        ("tanh", jsmath::tanh),
        ("asinh", jsmath::asinh),
        ("acosh", jsmath::acosh),
        ("atanh", jsmath::atanh),
        ("exp", jsmath::exp),
        ("log", jsmath::log),
        ("log2", jsmath::log2),
        ("exp2", jsmath::exp2),
        ("log1p", jsmath::log1p),
        ("expm1", jsmath::expm1),
    ];
    let (mut total, mut total_bad) = (0, 0);
    for (name, f) in unary {
        let (n, bad) = check1(name, f);
        println!("{name:6} {n} inputs, {bad} differences");
        total += n;
        total_bad += bad;
    }
    for (name, f) in [("atan2", jsmath::atan2 as fn(f64, f64) -> f64), ("pow", jsmath::pow)] {
        let (n, bad) = check2(name, f);
        println!("{name:6} {n} inputs, {bad} differences");
        total += n;
        total_bad += bad;
    }
    println!("jsmath: {total} inputs, {total_bad} differences");
    assert_eq!(total_bad, 0);
}
