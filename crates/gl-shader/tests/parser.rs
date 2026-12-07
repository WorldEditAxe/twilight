//! Tests of the lexer and parser (ports of `src/glsl/lexer.ts`, `src/glsl/parser*`). The expectations of the small
//! tests were produced by running the TS parser. (The differential check against the TS parser on the preprocessed
//! sources of the translator corpus lives in the `gl-shader-golden` harness.)

use gl_shader::ast::*;
use gl_shader::parser::{parse, ParseOptions};

fn err(src: &str, opts: &ParseOptions) -> String {
    match parse(src, opts) {
        Ok(_) => "ok".to_string(),
        Err(e) => e.to_string(),
    }
}

fn desktop(v: u32) -> ParseOptions {
    ParseOptions { desktop_version: Some(v), ..Default::default() }
}
fn es(v: u32) -> ParseOptions {
    ParseOptions { es_version: Some(v), ..Default::default() }
}

#[test]
fn lexer_errors() {
    let o = ParseOptions::default();
    assert_eq!(err("int x = 0x;", &o), "1: invalid hexadecimal literal");
    assert_eq!(err("int x = 09;", &o), "1: invalid octal literal 09");
    assert_eq!(err("int x = 4294967296;", &o), "1: integer literal too large: 4294967296");
    assert_eq!(err("int x = 1ull;", &o), "1: invalid suffix on literal 1ull");
    assert_eq!(err("int x = 12abc;", &o), "1: invalid suffix on literal 12a");
    assert_eq!(err("int x = 1 @ 2;", &o), "1: unexpected character '@'");
    assert_eq!(err("int x = 1 \u{e9};", &o), "1: unexpected character '\u{e9}'");
}

#[test]
fn parser_errors() {
    assert_eq!(err("void main() { int a = 1 }", &ParseOptions::default()), "1: expected ';' but found '}'");
    assert_eq!(err("uniform smooth float x;", &desktop(330)), "1: qualifier 'smooth' is out of order");
    assert_eq!(err("float f = 1f;", &es(300)), "1: invalid floating-point literal '1f'");
    assert_eq!(
        err("void main(){ switch (1) { case 1: } }", &es(300)),
        "1: a label must be followed by a statement in a switch body"
    );
}

#[test]
fn accepted_inputs() {
    let o = ParseOptions::default();
    let src = "float f = 1.5lf; float g = 2.0hf; uint u = 0xFFu; int64_t i = 5l;";
    assert_eq!(parse(src, &o).unwrap().decls.len(), 4);
    assert_eq!(err("out float sample[32]; void main(){}", &desktop(130)), "ok");
    assert_eq!(err("const in float x; void f(const in float a) {}", &desktop(460)), "ok");
    assert_eq!(err("void main(){ precise x, y; for (int i = 0; i < 3; i++) {} }", &desktop(460)), "ok");
    assert_eq!(err("void main(){ int a[2] = int[2](1,2); a.length(); }", &desktop(460)), "ok");
    let gs4 = ParseOptions { desktop_version: Some(120), gpu_shader4: true, ..Default::default() };
    assert_eq!(err("unsigned int x;", &gs4), "ok");
}

#[test]
fn subroutine_call_indices() {
    let src = "subroutine vec4 F(vec3 n); subroutine uniform F fs[2][3]; void main(){ fs[1][2](vec3(0)); }";
    let tu = parse(src, &desktop(460)).unwrap();
    let ExternalDecl::Function(f) = &tu.decls[2] else { panic!() };
    let body = f.body.as_ref().unwrap();
    let StmtKind::Expr(e) = &body.stmts[0].kind else { panic!() };
    let ExprKind::Call { name, subroutine_index, subroutine_indices, .. } = &e.kind else { panic!() };
    assert_eq!(name, "fs");
    let first = subroutine_index.as_ref().unwrap();
    let all = subroutine_indices.as_ref().unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(first.id, all[0].id);
}

#[test]
fn expr_ids_unique() {
    let tu = parse("float a = 1.0 + 2.0;", &ParseOptions::default()).unwrap();
    let ExternalDecl::Var(v) = &tu.decls[0] else { panic!() };
    let init = v.declarators[0].init.as_ref().unwrap();
    let ExprKind::Binary { left, right, .. } = &init.kind else { panic!() };
    assert!(init.id != left.id && left.id != right.id && init.id != right.id);
}
