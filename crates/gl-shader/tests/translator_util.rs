//! Expectations of `translator/util.rs`, `fp64.rs` and `int64.rs` literals, taken from the TS implementation
//! (`floatLiteral`, `halfLiteral`, `intLiteral`, `parenthesize`, `sanitize`, `locationLeaves`, `dconst`, `lconst`).
use gl_shader::fp64::dconst;
use gl_shader::int64::lconst;
use gl_shader::translator::util::{
    float_literal, half_literal, int_literal, location_leaves, parenthesize, parse_swizzle, sanitize,
};
use gl_shader::types::{mat, vec, GType, ScalarKind};

#[test]
fn float_literals() {
    let cases: &[(f64, &str)] = &[
        (0.0, "0.0f"),
        (-0.0, "0.0f"),
        (1.0, "1.0f"),
        (-1.5, "(-1.5f)"),
        (3.14159, "3.141590118408203f"),
        (1e-31, "9.999999796611898e-32f"),
        (-2.5e-35, "(-2.500000116752755e-35f)"),
        (1e20, "100000002004087730000.0f"),
        (1e38, "9.999999680285692e+37f"),
        (4e38, "bitcast<f32>(_w_infbits)"),
        (-4e38, "bitcast<f32>(_w_infbits ^ 0x80000000u)"),
        (f64::NAN, "bitcast<f32>(_w_infbits | 0x400000u)"),
        (16777217.0, "16777216.0f"),
        (0.1, "0.10000000149011612f"),
        (123456789.0, "123456792.0f"),
    ];
    for (v, want) in cases {
        assert_eq!(float_literal(*v), *want, "{v}");
    }
}

#[test]
fn half_literals() {
    assert_eq!(half_literal(0.0), "0h");
    assert_eq!(half_literal(-0.0), "-0.0h");
    assert_eq!(half_literal(1.5), "1.5h");
    assert_eq!(half_literal(f64::INFINITY), "f16(bitcast<f32>(_w_infbits))");
    assert_eq!(half_literal(f64::NEG_INFINITY), "f16(bitcast<f32>(_w_infbits ^ 0x80000000u))");
    assert_eq!(half_literal(f64::NAN), "f16(bitcast<f32>(_w_infbits | 0x400000u))");
    assert_eq!(half_literal(65504.0), "65504h");
}

#[test]
fn int_literals() {
    assert_eq!(int_literal(0.0, ScalarKind::Int), "0i");
    assert_eq!(int_literal(-5.0, ScalarKind::Int), "(-5i)");
    assert_eq!(int_literal(-2147483648.0, ScalarKind::Int), "i32(-2147483648)");
    assert_eq!(int_literal(4294967295.0, ScalarKind::Uint), "4294967295u");
    assert_eq!(int_literal(-1.0, ScalarKind::Uint), "4294967295u");
    assert_eq!(int_literal(2147483648.0, ScalarKind::Int), "i32(-2147483648)");
}

#[test]
fn parenthesize_cases() {
    let cases: &[(&str, &str)] = &[
        ("a", "a"),
        ("a.b", "a.b"),
        ("(a + b)", "(a + b)"),
        ("(a) + (b)", "((a) + (b))"),
        ("a[1]", "a[1]"),
        ("-5", "(-5)"),
        ("5.0f", "5.0f"),
        ("f(x)", "f(x)"),
        ("f(x) + g(y)", "(f(x) + g(y))"),
        ("vec3<f32>(1.0f)", "vec3<f32>(1.0f)"),
        ("-a", "(-a)"),
        ("a.b[2].c", "a.b[2].c"),
        ("(a)(b)", "((a)(b))"),
    ];
    for (c, want) in cases {
        assert_eq!(parenthesize(c), *want, "{c}");
    }
}

#[test]
fn sanitize_cases() {
    for (s, want) in [("abc", "abc"), ("_a", "a"), ("__a__b", "a_b"), ("x.y[1]", "x_y_1_"), ("", "v"), ("___", "v")] {
        assert_eq!(sanitize(s), want, "{s}");
    }
}

#[test]
fn swizzles() {
    assert_eq!(parse_swizzle("xyz", 4), Some(vec![0, 1, 2]));
    assert_eq!(parse_swizzle("rgba", 3), None);
    assert_eq!(parse_swizzle("xr", 4), None);
    assert_eq!(parse_swizzle("", 4), None);
    assert_eq!(parse_swizzle("xyzwx", 4), None);
    assert_eq!(parse_swizzle("st", 2), Some(vec![0, 1]));
}

#[test]
fn location_leaves_of_doubles() {
    let leaves = location_leaves(&vec(ScalarKind::Double, 3), "v");
    let got: Vec<(String, i64, i64, i64)> = leaves.iter().map(|l| (l.acc.clone(), l.loc, l.comp, l.n)).collect();
    assert_eq!(got, vec![("v[0]".into(), 0, 0, 2), ("v[1]".into(), 0, 2, 2), ("v[2]".into(), 1, 0, 2)]);
    let arr = GType::array(mat(3, 3, true, false), 2);
    let leaves = location_leaves(&arr, "a");
    assert_eq!(leaves.len(), 18);
    assert_eq!((leaves[3].acc.as_str(), leaves[3].loc, leaves[3].comp), ("a[0][1][0]", 2, 0));
    assert_eq!((leaves[17].acc.as_str(), leaves[17].loc, leaves[17].comp), ("a[1][2][2]", 11, 0));
}

#[test]
fn double_and_int64_literals() {
    assert_eq!(dconst(1.5), "vec2<u32>(0u, 1073217536u)");
    assert_eq!(dconst(-0.0), "vec2<u32>(0u, 2147483648u)");
    assert_eq!(dconst(f64::NAN), "vec2<u32>(0u, 2146959360u)");
    assert_eq!(lconst(-1), "vec2<u32>(4294967295u, 4294967295u)");
    assert_eq!(lconst(1i128 << 63), "vec2<u32>(0u, 2147483648u)");
    assert_eq!(lconst(123456789012345), "vec2<u32>(2249056121u, 28744u)");
}
