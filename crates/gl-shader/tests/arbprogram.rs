//! Tests of the ARB assembly program parser, GLSL emitter and ATI_fragment_shader recorder: the GPU-free
//! expectations of `test/gl-arb-program.test.ts` and `test/gl-arb-program-nv.test.ts`, plus emitter outputs of the
//! programs those tests run on the GPU (expected text produced by the TS emitter). The differential check against
//! the TS capture is in `arbprogram_corpus.rs`.

use gl_shader::arbprogram::*;
use std::cell::RefCell;
use std::rc::Rc;

const NV: ParseOptions = ParseOptions { shadow: true, nv: true };
const PLAIN: ParseOptions = ParseOptions { shadow: false, nv: false };

fn fails_with(src: &str, kind: ArbKind, opts: &ParseOptions) -> bool {
    parse_arb_program(src, kind, opts).is_err()
}
fn vp_fails(src: &str) -> bool {
    fails_with(src, ArbKind::Vp, &PLAIN)
}
fn fp_fails(src: &str) -> bool {
    fails_with(src, ArbKind::Fp, &PLAIN)
}
fn nv_fails(src: &str, kind: ArbKind) -> bool {
    fails_with(src, kind, &NV)
}

#[test]
fn accepts_valid_programs_and_rejects_the_invalid_ones_of_the_specification() {
    assert!(!vp_fails("!!ARBvp1.0\nTEMP R0, R1;\nRCP R0, R1.x;\nPARAM m[] = { state.matrix.mvp.row[0..3] };\nMOV R0, m[3];\nEND"));
    assert!(vp_fails("!!ARBvp1.0\nTEMP R0, R1;\nRCP R0, R1.xxxx;\nEND")); // scalar operand
    assert!(vp_fails("!!ARBvp1.0\nMOV result.position, vertex.normal;\nMOV result.texcoord[0], vertex.attrib[2];\nEND")); // aliasing
    assert!(vp_fails("!!ARBvp1.0\nTEMP vertex;\nEND")); // reserved word
    assert!(vp_fails(
        "!!ARBvp1.0\nPARAM a[2] = { program.env[0], program.env[0] };\nADDRESS A0;\nARL A0.x, vertex.position.w;\nMOV result.position, a[A0.x];\nEND"
    ));
    assert!(vp_fails("!!ARBfp1.0\nTEX result.color, fragment.texcoord[0], texture[0], SHADOW2D;\nEND")); // option missing
    assert!(fp_fails("!!ARBfp1.0\nOPTION ARB_fog_exp;\nOPTION ARB_fog_exp2;\nEND"));
    assert!(!fp_fails("!!ARBfp1.0\nTEMP R0;\nTEX R0, fragment.texcoord, texture[0], 2D;\nSWZ result.color, R0, 0, 1, -x, 1;\nEND"));
}

#[test]
fn reports_the_error_position_and_message() {
    let src = "!!ARBvp1.0\nMOV result.color, foo;\nEND";
    let e = parse_arb_program(src, ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!(e.pos, 29);
    assert_eq!(e.message, "undefined variable 'foo'");
    // The GL layer's "line N: message" string.
    assert_eq!(src[..e.pos].split('\n').count(), 2);
    let p = parse_arb_program("!!ARBvp1.0\nMOV result.position, vertex.position;\nEND", ArbKind::Vp, &PLAIN).unwrap();
    assert_eq!(p.counts.instructions, 1);
}

#[test]
fn header_and_lexer_errors() {
    let e = parse_arb_program("MOV", ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!((e.pos, e.message.as_str()), (0, "the program does not start with !!ARBvp1.0"));
    let e = parse_arb_program("!!ARBvp1.0\nEND", ArbKind::Fp, &PLAIN).unwrap_err();
    assert_eq!(e.message, "the program does not start with !!ARBfp1.0");
    // White space may precede the header.
    assert!(parse_arb_program("\n\n  !!ARBvp1.0\nEND", ArbKind::Vp, &PLAIN).is_ok());
    let e = parse_arb_program("!!ARBvp1.0\n~", ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!((e.pos, e.message.as_str()), (11, "unexpected character '~'"));
    // Positions are UTF-16 offsets (the JS string index): the astral character in the comment counts twice.
    let e = parse_arb_program("!!ARBvp1.0\n# \u{1f600}\n~", ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!(e.pos, 11 + 4 + 1);
    let e = parse_arb_program("!!ARBvp1.0\nTEMP R0", ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!(e.message, "expected ';' but found 'end of program'");
    let e = parse_arb_program("!!ARBvp1.0\n", ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!(e.message, "missing END");
}

#[test]
fn nv_syntax_is_accepted_only_under_its_option() {
    assert!(nv_fails("!!ARBvp1.0\nMOV result.color, |vertex.color|;\nEND", ArbKind::Vp));
    assert!(!nv_fails("!!ARBvp1.0\nOPTION NV_vertex_program2;\nMOV result.color, -|vertex.color|;\nEND", ArbKind::Vp));
    assert!(nv_fails("!!ARBfp1.0\nDDX result.color, fragment.texcoord[0];\nEND", ArbKind::Fp));
    assert!(!nv_fails(
        "!!ARBfp1.0\nOPTION NV_fragment_program;\nSHORT TEMP R0;\nDDXR R0, fragment.texcoord[0];\nMOVC_SAT result.color (NE.xyzw), R0;\nEND",
        ArbKind::Fp
    ));
    // Options of extensions that are not supported are unknown.
    let e = parse_arb_program("!!ARBvp1.0\nOPTION NV_vertex_program2;\nEND", ArbKind::Vp, &PLAIN).unwrap_err();
    assert_eq!(e.message, "unknown option 'NV_vertex_program2'");
}

#[test]
fn validates_labels_address_registers_and_the_address_stack() {
    let vp2 = |body: &str| nv_fails(&format!("!!ARBvp1.0\nOPTION NV_vertex_program2;\n{}\nEND", body), ArbKind::Vp);
    let vp3 = |body: &str| nv_fails(&format!("!!ARBvp1.0\nOPTION NV_vertex_program3;\n{}\nEND", body), ArbKind::Vp);
    assert!(!vp2("l1: MOVC result.position, vertex.position;\nBRA l1 (EQ.xyzw);"));
    assert!(vp2("l1: MOV result.position, vertex.position;\nl1:\nBRA l1;")); // duplicate label
    assert!(vp2("BRA nowhere;"));
    assert!(!vp2("ADDRESS A0;\nARA A0.xy, A0;"));
    assert!(vp2("ADDRESS A0;\nARA A0, A0.xyzw;")); // no swizzle on the ARA source
    assert!(vp2("COS result.position, vertex.position;")); // scalar operand
    assert!(vp2("MOV result.clip[99].x, vertex.texcoord[0];"));
    assert!(!vp3("ADDRESS a0;\nARL a0, vertex.color;\nPUSHA a0;\nPOPA a0 (EQ.wzyx);"));
    assert!(vp3("ADDRESS a0;\nPUSHA a0.wzyx;"));
    assert!(vp3("ADDRESS a0;\nPOPA a0.xyz;"));
    assert!(!vp3("TEX result.color, vertex.texcoord[0], texture[0], 2D;"));
    assert!(vp2("TEX result.color, vertex.texcoord[0], texture[0], 2D;"));
    assert!(vp3("TXQ result.color, vertex.texcoord[0], texture[0], 2D;"));
}

#[test]
fn parsed_program_summary() {
    let p = parse_arb_program(
        "!!ARBfp1.0\nOPTION ATI_draw_buffers;\nTEMP R0;\nPARAM p = program.env[3];\nTEX R0, fragment.texcoord[1], texture[2], CUBE;\nMUL result.color, R0, p;\nEND",
        ArbKind::Fp,
        &PLAIN,
    )
    .unwrap();
    assert!(p.options.contains("ARB_draw_buffers"));
    assert_eq!(p.env_size, 4);
    assert_eq!(p.tex_units.get(&2), Some(&TexTarget::Cube));
    assert_eq!((p.counts.instructions, p.counts.alu, p.counts.tex, p.counts.params, p.counts.attribs), (2, 1, 1, 1, 1));
    assert!(p.outputs.contains("gl_FragData[0]"));
    assert_eq!(ARB_LIMITS.max_instructions, 1024);
    assert_eq!(NV_LIMITS.stack_depth, 8);
}

#[test]
fn relative_addressing_marks_the_array() {
    let p = parse_arb_program(
        "!!ARBvp1.0\nPARAM a[2] = { program.env[0..1] };\nADDRESS A0;\nTEMP R0;\nARL A0.x, R0.x;\nMOV R0, a[A0.x + 1];\nMOV result.position, a[0];\nEND",
        ArbKind::Vp,
        &PLAIN,
    )
    .unwrap();
    assert!(p.arrays[0].borrow().relative);
    match &p.instrs[1].srcs[0].op {
        Operand::Rel { addr, comp, offset, .. } => assert_eq!((addr.as_str(), *comp, *offset), ("A0", 0, 1)),
        o => panic!("{:?}", o),
    }
}

// ---- ATI_fragment_shader (the recording of test/gl-arb-program.test.ts)

#[test]
fn ati_records_validates_and_translates_a_shader() {
    const CON_0: i64 = 0x8941;
    let shader = Rc::new(RefCell::new(AtiShader::new(1)));
    let mut r = AtiRecorder::new(shader.clone());
    r.set_constant(0, vec![0.0, 0.5, 0.0, 1.0]);
    // REG_0 = CON_0 + PRIMARY_COLOR, alpha from the constant.
    assert_eq!(r.alu_op(false, 0x8963, 0x8921, 0, 0, &[[CON_0, 0, 0], [0x8577, 0, 0]]), None);
    assert_eq!(r.alu_op(true, 0x8961, 0x8921, 0, 0, &[[CON_0, 0, 0]]), None);
    assert_eq!(r.end(), None);
    let sh = shader.borrow();
    assert!(sh.valid);
    assert_eq!(
        ati_shader_to_glsl(&sh, &AtiGLSLOptions::default()),
        "#version 460 compatibility\n// ATI_fragment_shader 1\nuniform vec4 _ati_const[8];\nvoid main() {\n  vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0), r4 = vec4(0.0), r5 = vec4(0.0);\n  vec4 _c1 = (_ati_const[0] + gl_Color);\n  vec4 _a2 = (vec4(_ati_const[0].a));\n  r0.rgb = _c1.rgb; r0.a = _a2.a;\n  vec4 col = r0;\n  gl_FragColor = col;\n}\n"
    );
}

#[test]
fn ati_an_empty_shader_is_invalid() {
    let shader = Rc::new(RefCell::new(AtiShader::new(2)));
    let mut r = AtiRecorder::new(shader.clone());
    assert_eq!(r.end(), Some("a pass without arithmetic instructions"));
    assert!(!shader.borrow().valid);
}

#[test]
fn ati_operation_errors() {
    let shader = Rc::new(RefCell::new(AtiShader::new(3)));
    let mut r = AtiRecorder::new(shader);
    assert_eq!(r.tex_op(true, 99, 0x84c0, 0x8976), Some((0x500, "invalid dst")));
    assert_eq!(r.tex_op(true, 0x8921, 5, 0x8976), Some((0x500, "invalid coord")));
    assert_eq!(r.tex_op(true, 0x8921, 0x8922, 0x8976), Some((0x502, "register coordinates in the first pass")));
    assert_eq!(r.alu_op(false, 0x8961, 0x8921, 0, 0, &[[0x8577, 0, 0], [0x8577, 0, 0]]), Some((0x502, "wrong number of arguments")));
    assert_eq!(r.alu_op(false, 0x8961, 0x8921, 0, 0x7, &[[0x8577, 0, 0]]), Some((0x500, "invalid dst modifier")));
    assert_eq!(r.alu_op(false, 0x8961, 0x8921, 0, 0, &[[0x8577, 0, 0x10]]), Some((0x500, "invalid argument modifier")));
}

/// Output of the TS emitter for this program (test/gl-arb-program*.test.ts programs).
#[test]
fn program_matrix_vertex_program() {
    let src = "!!ARBvp1.0\nPARAM m[4] = { state.matrix.program[0].row[0..3] };\nDP4 result.position.x, m[0], vertex.position;\nDP4 result.position.y, m[1], vertex.position;\nDP4 result.position.z, m[2], vertex.position;\nDP4 result.position.w, m[3], vertex.position;\nMOV result.color, vertex.color;\nEND";
    let p = parse_arb_program(src, ArbKind::Vp, &NV).unwrap();
    let g = arb_program_to_glsl(&p, &ArbGLSLOptions::default()).unwrap();
    assert_eq!(g.source, "#version 460 compatibility\n// ARB_vertex_program\nuniform mat4 _arb_progmat[32];\nvec4 o_gl_Position;\nvec4 o_gl_FrontColor;\n\nvoid main() {\n  o_gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n  o_gl_FrontColor = vec4(0.0, 0.0, 0.0, 1.0);\n  { vec4 _r = vec4(dot(vec4(_arb_progmat[0][0][0], _arb_progmat[0][1][0], _arb_progmat[0][2][0], _arb_progmat[0][3][0]), gl_Vertex)); o_gl_Position.x = _r.x; }\n  { vec4 _r = vec4(dot(vec4(_arb_progmat[0][0][1], _arb_progmat[0][1][1], _arb_progmat[0][2][1], _arb_progmat[0][3][1]), gl_Vertex)); o_gl_Position.y = _r.y; }\n  { vec4 _r = vec4(dot(vec4(_arb_progmat[0][0][2], _arb_progmat[0][1][2], _arb_progmat[0][2][2], _arb_progmat[0][3][2]), gl_Vertex)); o_gl_Position.z = _r.z; }\n  { vec4 _r = vec4(dot(vec4(_arb_progmat[0][0][3], _arb_progmat[0][1][3], _arb_progmat[0][2][3], _arb_progmat[0][3][3]), gl_Vertex)); o_gl_Position.w = _r.w; }\n  o_gl_FrontColor = gl_Color;\n  gl_Position = o_gl_Position;\n  gl_FrontColor = o_gl_FrontColor;\n  gl_ClipVertex = gl_ProjectionMatrixInverse * gl_Position;\n}\n");
    assert_eq!((g.env_size, g.local_size, g.prog_matrices), (0, 0, true));
}

/// Output of the TS emitter for this program (test/gl-arb-program*.test.ts programs).
#[test]
fn env_local_fragment_program() {
    let src = "!!ARBfp1.0\nTEMP t;\nMUL t, fragment.color, program.env[0];\nADD_SAT result.color, t, program.local[1];\nEND";
    let p = parse_arb_program(src, ArbKind::Fp, &NV).unwrap();
    let g = arb_program_to_glsl(&p, &ArbGLSLOptions::default()).unwrap();
    assert_eq!(g.source, "#version 460 compatibility\n// ARB_fragment_program\nuniform vec4 _arb_env[1];\nuniform vec4 _arb_local[2];\nvec4 t_t;\nvec4 o_gl_FragColor;\n\nvoid main() {\n  t_t = vec4(0.0);\n  o_gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);\n  t_t = gl_Color * _arb_env[0];\n  o_gl_FragColor = clamp(t_t + _arb_local[1], 0.0, 1.0);\n  gl_FragColor = o_gl_FragColor;\n}\n");
    assert_eq!((g.env_size, g.local_size, g.prog_matrices), (1, 2, false));
}

/// Output of the TS emitter for this program (test/gl-arb-program*.test.ts programs).
#[test]
fn nv_branches_and_calls() {
    let src = "!!ARBvp1.0\nOPTION NV_vertex_program2;\nPARAM colors[] = { program.env[0..3] };\nADDRESS A0;\nTEMP R0;\nMOV result.position, vertex.position;\nARL A0, vertex.attrib[1];\nARA A0.xy, A0;\nMOV R0, colors[A0.x];\nSGTC R0.w, R0.y, 0.5;\nBRA skip (GT.w);\nMOV R0, {1.0, 0.0, 1.0, 1.0};\nskip:\nCAL sub;\nMOV result.color, R0;\nBRA done;\nsub:\nMUL R0.z, R0.z, 0.5;\nRET;\ndone:\nEND";
    let p = parse_arb_program(src, ArbKind::Vp, &NV).unwrap();
    let g = arb_program_to_glsl(&p, &ArbGLSLOptions::default()).unwrap();
    assert_eq!(g.source, "#version 460 compatibility\n// ARB_vertex_program\nuniform vec4 _arb_env[4];\nlayout(location = 1) in vec4 _arb_attrib1;\nvec4 t_R0;\nivec4 a_A0;\nvec4 o_gl_Position;\nvec4 o_gl_FrontColor;\nvec4 _cc0;\nvec4 _cc1;\nint _cstk[8];\n\nvoid main() {\n  t_R0 = vec4(0.0);\n  a_A0 = ivec4(0);\n  _cc0 = vec4(0.0); _cc1 = vec4(0.0);\n  o_gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n  o_gl_FrontColor = vec4(0.0, 0.0, 0.0, 1.0);\n  int _pc = 0;\n  int _csp = 0;\n  for (int _it = 0; _it < 65536 && _pc >= 0; _it++) {\n    if (_pc == 0) {\n      o_gl_Position = gl_Vertex;\n      a_A0 = ivec4(floor(_arb_attrib1));\n      { ivec4 _r = ivec4(a_A0.x + a_A0.z, a_A0.y + a_A0.w, a_A0.x + a_A0.z, a_A0.y + a_A0.w); a_A0.xy = _r.xy; }\n      t_R0 = _arb_env[clamp(0 + (a_A0.x), 0, 3)];\n      { vec4 _r = vec4(greaterThan((t_R0).yyyy, vec4(0.5, 0.5, 0.5, 0.5))); t_R0.w = _r.w; _cc0.w = float(_r.w); }\n      if (any(greaterThan(_cc0.wwww, vec4(0.0)))) { _pc = 2; } else _pc = 1;\n    }\n    else if (_pc == 1) {\n      t_R0 = vec4(1.0, 0.0, 1.0, 1.0);\n      _pc = 2;\n    }\n    else if (_pc == 2) {\n      if (true) { if (_csp < 8) { _cstk[_csp] = 3; _csp++; _pc = 4; } else _pc = -1; } else _pc = 3;\n    }\n    else if (_pc == 3) {\n      o_gl_FrontColor = t_R0;\n      if (true) { _pc = -1; } else _pc = 4;\n    }\n    else if (_pc == 4) {\n      { vec4 _r = (t_R0).zzzz * vec4(0.5, 0.5, 0.5, 0.5); t_R0.z = _r.z; }\n      if (true) { if (_csp > 0) { _csp--; _pc = _cstk[_csp]; } else _pc = -1; } else _pc = -1;\n    }\n  }\n  gl_Position = o_gl_Position;\n  gl_FrontColor = o_gl_FrontColor;\n  gl_ClipVertex = gl_ProjectionMatrixInverse * gl_Position;\n}\n");
    assert_eq!((g.env_size, g.local_size, g.prog_matrices), (4, 0, false));
}

/// Output of the TS emitter for this program (test/gl-arb-program*.test.ts programs).
#[test]
fn nv_condition_codes_and_packing() {
    let src = "!!ARBfp1.0\nOPTION NV_fragment_program;\nOPTION ARB_fog_linear;\nTEMP R0, R1, R2;\nMADC R2, fragment.color.xyxy, 2.0, -1.0;\nMOV R0 (GT.xxyy), {0.9, 0.5, 0.7, 1.0};\nPK4UB R1, {0.25, 0.5, 0.75, 0.5};\nUP4UB R1, R1.x;\nMOV R0.z, R1.y;\nMOV result.color, R0;\nEND";
    let p = parse_arb_program(src, ArbKind::Fp, &NV).unwrap();
    let g = arb_program_to_glsl(&p, &ArbGLSLOptions::default()).unwrap();
    assert_eq!(g.source, "#version 460 compatibility\n// ARB_fragment_program\n\nvec4 t_R0;\nvec4 t_R1;\nvec4 t_R2;\nvec4 o_gl_FragColor;\nvec4 _cc0;\nvec4 _cc1;\n\nvoid main() {\n  t_R0 = vec4(0.0); t_R1 = vec4(0.0); t_R2 = vec4(0.0);\n  _cc0 = vec4(0.0); _cc1 = vec4(0.0);\n  o_gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);\n  { vec4 _r = (gl_Color).xyxy * vec4(2.0, 2.0, 2.0, 2.0) + (-vec4(1.0, 1.0, 1.0, 1.0)); t_R2.x = _r.x; _cc0.x = float(_r.x); t_R2.y = _r.y; _cc0.y = float(_r.y); t_R2.z = _r.z; _cc0.z = float(_r.z); t_R2.w = _r.w; _cc0.w = float(_r.w); }\n  { vec4 _r = vec4(0.8999999761581421, 0.5, 0.699999988079071, 1.0); bvec4 _c = greaterThan(_cc0.xxyy, vec4(0.0)); if (_c.x) { t_R0.x = _r.x; } if (_c.y) { t_R0.y = _r.y; } if (_c.z) { t_R0.z = _r.z; } if (_c.w) { t_R0.w = _r.w; } }\n  t_R1 = vec4(uintBitsToFloat(packUnorm4x8(vec4(0.25, 0.5, 0.75, 0.5))));\n  t_R1 = unpackUnorm4x8(floatBitsToUint((t_R1).x));\n  { vec4 _r = (t_R1).yyyy; t_R0.z = _r.z; }\n  o_gl_FragColor = t_R0;\n  gl_FragColor = o_gl_FragColor;\n  gl_FragColor.rgb = mix(gl_Fog.color.rgb, gl_FragColor.rgb, clamp((gl_Fog.end - abs(gl_FogFragCoord)) * gl_Fog.scale, 0.0, 1.0));\n}\n");
    assert_eq!((g.env_size, g.local_size, g.prog_matrices), (0, 0, false));
}
