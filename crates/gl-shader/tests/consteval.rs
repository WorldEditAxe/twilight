//! Expectations of `src/glsl/consteval.ts` (half conversions from test/glsl-half-float.test.ts, folds checked
//! against the TS implementation).

use gl_shader::consteval::ConstScalar::{Bool, Num};
use gl_shader::consteval::*;
use gl_shader::types::*;

fn cvf(t: GType, v: &[f64]) -> ConstVal {
    ConstVal { ty: t, v: v.iter().map(|x| Num(*x)).collect() }
}
fn nums(c: &Option<ConstVal>) -> Vec<f64> {
    c.as_ref().unwrap().v.iter().map(|x| if let Num(n) = x { *n } else { panic!("{x:?}") }).collect()
}

#[test]
fn half_bits_and_values() {
    assert_eq!(half_bits(1.0), 0x3c00);
    assert_eq!(half_bits(0.5), 0x3800);
    assert_eq!(half_bits(0.75), 0x3a00);
    assert_eq!(half_value(half_bits(65504.0)), 65504.0);
    assert_eq!(half_bits(70000.0), 0x7c00);
    assert_eq!(half_bits(f64::NAN) & 0x7c00, 0x7c00);
    assert_eq!(to_half(1.0 + 1.0 / 2048.0), 1.0); // ties to even
    assert_eq!(half_value(1), 2f64.powi(-24));
    assert_eq!(half_value(0x8000).to_bits(), (-0.0f64).to_bits());
}

#[test]
fn convert_scalar_wraps() {
    use ScalarKind::{Float, Int, Int64, Uint, Uint64};
    assert_eq!(convert_scalar(Num(3.9), Int), Num(3.0));
    assert_eq!(convert_scalar(Num(-3.9), Int), Num(-3.0));
    assert_eq!(convert_scalar(Num(4294967296.0 + 5.0), Uint), Num(5.0));
    assert_eq!(convert_scalar(Num(2147483648.0), Int), Num(-2147483648.0));
    assert_eq!(convert_scalar(Num(f64::NAN), Int), Num(0.0));
    assert_eq!(convert_scalar(Num(0.1), Float), Num(0.1f32 as f64));
    assert_eq!(convert_scalar(Bool(true), Float), Num(1.0));
    assert_eq!(convert_scalar(Num(2.0), ScalarKind::Bool), Bool(true));
    assert_eq!(convert_scalar(Num(-1.0), Uint64), ConstScalar::Big(u64::MAX as i128));
    assert_eq!(convert_scalar(ConstScalar::Big(1i128 << 63), Int64), ConstScalar::Big(i64::MIN as i128));
    assert_eq!(big_to_f32(16777217), 16777216.0);
    assert_eq!(big_to_f32(16777219), 16777220.0);
}

#[test]
fn fold_builtins() {
    let f = vec(ScalarKind::Float, 2);
    let r = fold_builtin_call("packHalf2x16", &[cvf(f, &[1.0, 0.5])], &UINT);
    assert_eq!(nums(&r), vec![939539456.0]);
    let r = fold_builtin_call("mix", &[cvf(FLOAT, &[0.0]), cvf(FLOAT, &[10.0]), cvf(FLOAT, &[0.25])], &FLOAT);
    assert_eq!(nums(&r), vec![2.5]);
    let r = fold_builtin_call("bitfieldExtract", &[cvf(INT, &[-1.0]), cvf(INT, &[4.0]), cvf(INT, &[8.0])], &INT);
    assert_eq!(nums(&r), vec![-1.0]);
    let m = mat(2, 2, false, false);
    let r = fold_builtin_call("inverse", &[cvf(m.clone(), &[1.0, 2.0, 3.0, 4.0])], &m);
    assert_eq!(nums(&r), vec![-2.0, 1.0, 1.5, -0.5]);
    assert_eq!(nums(&fold_builtin_call("roundEven", &[cvf(FLOAT, &[2.5])], &FLOAT)), vec![2.0]);
    assert_eq!(nums(&fold_builtin_call("roundEven", &[cvf(FLOAT, &[3.5])], &FLOAT)), vec![4.0]);
    assert_eq!(nums(&fold_builtin_call("findMSB", &[cvf(INT, &[-8.0])], &INT)), vec![2.0]);
    assert!(fold_builtin_call("texture", &[cvf(FLOAT, &[1.0])], &FLOAT).is_none());
    // NaN results for doubles are not folded
    assert!(fold_builtin_call("sqrt", &[cvf(DOUBLE, &[-1.0])], &DOUBLE).is_none());
    assert!(nums(&fold_builtin_call("sqrt", &[cvf(FLOAT, &[-1.0])], &FLOAT))[0].is_nan());
}

#[test]
fn fold_operators() {
    let a = cvf(INT, &[7.0]);
    assert_eq!(nums(&fold_binary("/", &a, &cvf(INT, &[-2.0]), &INT)), vec![-3.0]);
    assert!(fold_binary("/", &a, &cvf(INT, &[0.0]), &INT).is_none());
    assert_eq!(nums(&fold_binary("<<", &cvf(INT, &[1.0]), &cvf(INT, &[31.0]), &INT)), vec![-2147483648.0]);
    assert_eq!(nums(&fold_binary("*", &cvf(UINT, &[65536.0]), &cvf(UINT, &[65536.0]), &UINT)), vec![0.0]);
    let r = fold_binary("<", &cvf(FLOAT, &[1.0]), &cvf(FLOAT, &[2.0]), &BOOL).unwrap();
    assert_eq!(r.v, vec![Bool(true)]);
    let m = mat(2, 2, false, false);
    let v2 = vec(ScalarKind::Float, 2);
    let r = fold_binary("*", &cvf(m, &[1.0, 2.0, 3.0, 4.0]), &cvf(v2.clone(), &[1.0, 1.0]), &v2);
    assert_eq!(nums(&r), vec![4.0, 6.0]);
    assert_eq!(nums(&fold_unary("-", &cvf(INT, &[5.0]))), vec![-5.0]);
    assert_eq!(nums(&fold_unary("~", &cvf(UINT, &[0.0]))), vec![4294967295.0]);
    let r = construct_const(&vec(ScalarKind::Float, 3), &[cvf(INT, &[2.0])]);
    assert_eq!(nums(&r), vec![2.0, 2.0, 2.0]);
    let r = construct_const(&mat(3, 3, false, false), &[cvf(mat(2, 2, false, false), &[1.0, 2.0, 3.0, 4.0])]);
    assert_eq!(nums(&r), vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 1.0]);
}
