//! Pure expectations of `src/glsl/types.ts` (the TS suite only exercises it through the translator; these values
//! were taken from the TS implementation).

use gl_shader::types::*;

#[test]
fn builtin_type_names_round_trip() {
    for n in [
        "vec3", "mat4x3", "dmat2", "f16mat2x3", "f16vec4", "i64vec3", "u64vec2", "int64_t", "sampler2DArrayShadow", "isampler2DMS", "uimageCube",
        "image2D", "imageBuffer", "image2DMSArray", "image2DRect", "atomic_uint", "bvec2", "mat2", "usamplerBuffer",
    ] {
        let t = builtin_type(n).unwrap_or_else(|| panic!("{n}"));
        assert_eq!(type_name(&t), n, "{n}");
    }
    for n in ["vec5", "mat5", "foo", "vec", "sampler3DShadow", "usampler2DShadow", "sampler2DRectArray", "f16vec1", "image"] {
        assert!(builtin_type(n).is_none(), "{n}");
        assert!(!is_builtin_type_name(n));
    }
}

#[test]
fn std140_std430_layouts() {
    let v3 = vec(ScalarKind::Float, 3);
    let arr = GType::array(v3, 2);
    let l = layout_of(&arr, BlockLayout::Std140).unwrap();
    assert_eq!((l.size, l.align, l.stride), (32, 16, Some(16)));
    let l = layout_of(&mat(3, 3, false, false), BlockLayout::Std430).unwrap();
    assert_eq!((l.size, l.align, l.matrix_stride), (48, 16, Some(16)));
    let l = layout_of(&mat(2, 2, false, false), BlockLayout::Std430).unwrap();
    assert_eq!((l.size, l.align, l.matrix_stride), (16, 8, Some(8)));
    let l = layout_of(&mat(2, 2, false, false), BlockLayout::Std140).unwrap();
    assert_eq!((l.size, l.align, l.matrix_stride), (32, 16, Some(16)));
    // a float array: 16-byte elements in std140, tight in std430
    let fa = GType::array(FLOAT, 3);
    assert_eq!(layout_of(&fa, BlockLayout::Std140).unwrap().size, 48);
    assert_eq!(layout_of(&fa, BlockLayout::Std430).unwrap().size, 12);
    // runtime-sized arrays have no size
    assert_eq!(layout_of(&GType::array(FLOAT, -1), BlockLayout::Std430).unwrap().size, 0);
    let e = layout_of(&VOID, BlockLayout::Std140).unwrap_err();
    assert!(e.internal);
    assert_eq!(e.message, "type void cannot be used in a block");
}

#[test]
fn wgsl_spellings() {
    assert_eq!(wgsl_type_default(&GType::array(vec(ScalarKind::Int, 2), 4)).unwrap(), "array<vec2<i32>, 4>");
    assert_eq!(wgsl_type_default(&mat(3, 2, false, true)).unwrap(), "mat3x2<f16>");
    assert_eq!(wgsl_type_default(&mat(2, 3, true, false)).unwrap(), "array<array<vec2<u32>, 3>, 2>");
    assert_eq!(wgsl_type_default(&vec(ScalarKind::Double, 3)).unwrap(), "array<vec2<u32>, 3>");
    assert_eq!(wgsl_type_default(&GType::array(FLOAT, -1)).unwrap(), "array<f32>");
    assert_eq!(wgsl_type_default(&GType::AtomicUint).unwrap(), "atomic<u32>");
    let e = wgsl_type_default(&builtin_type("sampler2D").unwrap()).unwrap_err();
    assert_eq!(e.message, "no WGSL value type for sampler2D");
}

#[test]
fn conversions() {
    set_implicit_conversions(true, true);
    assert!(can_implicitly_convert(&INT, &FLOAT));
    assert!(can_implicitly_convert(&INT, &UINT));
    assert!(!can_implicitly_convert(&UINT, &INT));
    assert_eq!(conversion_cost(&INT, &UINT), 1.0);
    assert_eq!(conversion_cost(&FLOAT, &DOUBLE), 1.0);
    assert_eq!(conversion_cost(&INT, &DOUBLE), 3.0);
    assert_eq!(conversion_cost(&INT, &FLOAT), 2.0);
    assert_eq!(conversion_cost(&FLOAT, &INT), f64::INFINITY);
    set_implicit_conversions(true, false);
    assert!(!can_implicitly_convert(&INT, &UINT));
    set_implicit_conversions(false, true);
    assert!(!can_implicitly_convert(&INT, &FLOAT));
    assert!(can_implicitly_convert(&INT, &INT));
    set_implicit_conversions(true, true);
}

#[test]
fn bindless_units() {
    let s = SamplerOrImage::from_gtype(&builtin_type("sampler2D").unwrap()).unwrap();
    assert_eq!(bindless_unit_base(&s), BINDLESS_UNIT_BASE + (((0 * 3 + 0) * 7 + 1) * 2) * 2 * BINDLESS_TYPE_UNITS);
    assert_eq!(bindless_stage_unit_base(&s, "fragment") - bindless_unit_base(&s), 4 * BINDLESS_STAGE_UNITS);
    assert_eq!(bindless_stage_unit_base(&s, "nope"), bindless_unit_base(&s));
}

#[test]
fn opaque_handling() {
    let s = builtin_type("sampler2D").unwrap();
    assert!(is_opaque(&s) && !is_handle_type(&s));
    let h = match s.clone() {
        GType::Sampler(x) => GType::Sampler(SamplerType { bh: true, ..x }),
        _ => unreachable!(),
    };
    assert!(is_handle_type(&h) && !is_opaque(&h) && has_handle(&h));
    assert_eq!(handle_storage(&h), BH_VALUE);
    assert_eq!(unhandle(&GType::array(h, 2)), GType::array(s.clone(), 2));
    assert!(strip_opaque(&s).is_none());
    assert_eq!(strip_opaque(&FLOAT), Some(FLOAT));
}
