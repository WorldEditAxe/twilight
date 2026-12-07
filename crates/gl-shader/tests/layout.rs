//! LayoutEmitter / MemRep expectations (values taken from the TS implementation).

use gl_shader::layout::emitter::{BlockMemberIn, LayoutEmitter};
use gl_shader::layout::rep::*;
use gl_shader::names::NameMapper;
use gl_shader::types::*;
use std::cell::RefCell;
use std::rc::Rc;

fn emitter() -> LayoutEmitter {
    LayoutEmitter::new(Box::new(|n| n.to_string()), Box::new(|n| n.to_string()))
}

#[test]
fn std140_float_array() {
    let mut e = emitter();
    let t = GType::array(FLOAT, 3);
    let r = e.rep(&t, BlockLayout::Std140, false).unwrap();
    assert_eq!(r.k(), "array");
    assert_eq!(e.type_of(&r).unwrap(), "array<vec4<f32>, 3>");
    assert_eq!(e.load("x", &r).unwrap(), "_w_ld_array_vec4_f32_3__array_f32_3(x)");
    assert_eq!(e.store_value("x", &r).unwrap(), "_w_st_array_vec4_f32_3__array_f32_3(x)");
    let defs = e.definitions();
    assert!(defs.starts_with("fn _w_ld_array_vec4_f32_3__array_f32_3(v: array<vec4<f32>, 3>) -> array<f32, 3> {\n  var r: array<f32, 3>;"));
    // std430 stores it naturally
    assert_eq!(e.rep(&t, BlockLayout::Std430, false).unwrap().k(), "nat");
}

#[test]
fn std140_matrix_and_bool() {
    let mut e = emitter();
    let r = e.rep(&mat(2, 2, false, false), BlockLayout::Std140, false).unwrap();
    assert_eq!(r.k(), "mat");
    assert_eq!(e.type_of(&r).unwrap(), "array<vec4<f32>, 2>");
    assert_eq!(e.load("m", &r).unwrap(), "mat2x2<f32>(m[0].xy, m[1].xy)");
    let r = e.rep(&vec(ScalarKind::Bool, 3), BlockLayout::Std430, false).unwrap();
    assert_eq!(r.k(), "bool");
    assert_eq!(e.load("b", &r).unwrap(), "vec3<bool>(b)");
    assert_eq!(e.store_value("b", &r).unwrap(), "vec3<u32>(b)");
}

#[test]
fn block_struct_std140() {
    let st = GType::Struct(Rc::new(StructType {
        name: "S".into(),
        fields: vec![
            StructField { name: "a".into(), ty: FLOAT, precision: None },
            StructField { name: "b".into(), ty: vec(ScalarKind::Float, 3), precision: None },
            StructField { name: "c".into(), ty: GType::array(FLOAT, 2), precision: None },
        ],
    }));
    let mut e = emitter();
    let members = [BlockMemberIn::new("a", FLOAT), BlockMemberIn::new("v", vec(ScalarKind::Float, 3)), BlockMemberIn::new("s", st)];
    let b = e.block_struct("Blk", &members, BlockLayout::Std140, 0).unwrap();
    assert_eq!(b.size, 96);
    assert_eq!(b.members.iter().map(|m| m.offset).collect::<Vec<_>>(), vec![0, 16, 32]);
    assert_eq!(b.members.iter().map(|m| m.rep.k()).collect::<Vec<_>>(), vec!["nat", "nat", "struct"]);
    assert_eq!(
        b.text,
        "struct Blk {\n  @align(4) @size(16) a: f32,\n  @align(16) @size(16) v: vec3<f32>,\n  @align(16) @size(64) s: S_std140,\n}"
    );
    assert!(e
        .definitions()
        .contains("struct S_std140 {\n  @align(4) @size(16) a: f32,\n  @align(16) @size(16) b: vec3<f32>,\n  @align(16) @size(32) c: array<vec4<f32>, 2>,\n}"));
}

#[test]
fn runtime_array_block_is_words_when_misaligned() {
    let mut e = emitter();
    let members = [BlockMemberIn::new("u", vec(ScalarKind::Uint, 2)), BlockMemberIn::new("tail", GType::array(FLOAT, -1))];
    let b = e.block_struct("Blk2", &members, BlockLayout::Std430, 0).unwrap();
    assert!(b.raw);
    assert_eq!(b.text, "struct Blk2 {\n  _w_raw: array<u32>,\n}");
    assert_eq!(b.size, 8);
}

#[test]
fn atomic_reps_and_errors() {
    assert!(atomic_capable(&INT) && atomic_capable(&GType::array(FLOAT, 2)) && !atomic_capable(&GType::array(GType::array(FLOAT, 2), 2)));
    assert_eq!(make_atomic_rep(&vec(ScalarKind::Uint, 3)).unwrap().k(), "avec");
    let e = make_atomic_rep(&BOOL).unwrap_err();
    assert_eq!(e.message, "atomic operations require an int or uint member, not bool");
    let mut em = emitter();
    let e = em.rep(&builtin_type("sampler2D").unwrap(), BlockLayout::Std140, false).unwrap_err();
    assert_eq!(e.message, "type sampler2D cannot be stored in a block");
}

#[test]
fn names_through_the_shared_mapper() {
    let names = Rc::new(RefCell::new(NameMapper::new(Vec::<String>::new())));
    let mut e = LayoutEmitter::with_names(names.clone());
    let st = GType::Struct(Rc::new(StructType {
        name: "main".into(),
        fields: vec![StructField { name: "x".into(), ty: GType::array(FLOAT, 2), precision: None }],
    }));
    let r = e.rep(&st, BlockLayout::Std140, false).unwrap();
    // `main` is a reserved word: the mapper renames it, the emitter's struct names follow
    assert_eq!(names.borrow_mut().ident("main"), "main_");
    assert_eq!(e.type_of(&r).unwrap(), "main__std140");
}

#[test]
fn raw_helpers() {
    assert_eq!(mangle("array<vec4<f32>, 2>"), "array_vec4_f32_2");
    assert_eq!(mangle("a__b!!"), "a_b");
    assert_eq!(atomic_load_of("X", Some(ScalarKind::Float)), "bitcast<f32>(atomicLoad(&X))");
    assert_eq!(atomic_bits("x", Some(ScalarKind::Bool)), "select(0u, 1u, x)");
}
