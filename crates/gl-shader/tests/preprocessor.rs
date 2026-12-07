//! Port of `test/preprocessor.test.ts`.
use gl_shader::preprocessor::{preprocess, PreprocessOptions, PreprocessResult};

fn line_count(s: &str) -> usize {
    s.split('\n').count()
}

/// Preprocesses and checks the line count invariant.
fn pp(src: &str) -> PreprocessResult {
    pp_def(src, &[])
}

fn pp_def(src: &str, defines: &[(&str, &str)]) -> PreprocessResult {
    let mut o = PreprocessOptions::default();
    for (k, v) in defines {
        o.defines.insert(k.to_string(), v.to_string());
    }
    let r = preprocess(src, &o);
    assert_eq!(line_count(&r.code), line_count(src), "line count of {src:?}");
    r
}

/// Normalizes whitespace for content comparisons.
fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns output lines (trimmed).
fn lines(s: &str) -> Vec<String> {
    s.split('\n').map(|l| l.trim().to_string()).collect()
}

fn nospace(s: &str) -> String {
    s.replace(' ', "")
}

fn none() -> Vec<String> {
    Vec::new()
}

// ---- basics ----

#[test]
fn passes_plain_code_through_unchanged() {
    let src = "void main() {\n  gl_Position = vec4(1.0);\n}\n";
    let r = pp(src);
    assert_eq!(r.code, src);
    assert_eq!(r.errors, none());
    assert_eq!(r.version, 110);
    assert_eq!(r.profile, None);
}

#[test]
fn replaces_comments_with_spaces_and_keeps_block_comment_newlines() {
    let r = pp("a // comment\nb /* x\ny\nz */ c\nd");
    assert_eq!(lines(&r.code), ["a", "b", "", "c", "d"]);
}

#[test]
fn reports_unterminated_block_comment() {
    let r = pp("int a;\n/* never closed\n\n");
    assert_eq!(r.errors.len(), 1);
    assert!(r.errors[0].starts_with("ERROR: 0:2: "));
}

#[test]
fn removes_line_continuations_and_pads_lines() {
    let r = pp("int a = 1 + \\\n 2;\nint b;");
    assert_eq!(r.code, "int a = 1 +  2;\n\nint b;");
}

#[test]
fn continuation_inside_a_directive() {
    let r = pp("#define SUM(a, b) \\\n  ((a) + \\\n   (b))\nint x = SUM(1, 2);");
    let out = lines(&r.code);
    assert_eq!(&out[..3], ["", "", ""]);
    assert_eq!(norm(&out[3]), "int x = ((1) + (2));");
}

#[test]
fn continuation_splitting_an_identifier() {
    let r = pp("#define FOO 7\nint x = FO\\\nO;\n");
    assert_eq!(norm(&r.code), "int x = 7;");
    assert_eq!(line_count(&r.code), 4);
}

#[test]
fn handles_crlf_line_endings() {
    let r = pp("#define A 3\nint x = A;\n");
    let r2 = preprocess("#define A 3\r\nint x = A;\r\n", &PreprocessOptions::default());
    assert_eq!(r2.code, r.code);
}

// ---- object-like macros ----

#[test]
fn expands_simple_macros_on_token_boundaries_only() {
    let r = pp("#define X 1\nint a = X; int X1; int aX; float f = X.0;");
    assert_eq!(lines(&r.code)[1], "int a = 1; int X1; int aX; float f = 1 .0;");
}

#[test]
fn does_not_touch_pp_numbers_containing_macro_names() {
    let r = pp("#define e 5\n#define f 6\nfloat a = 1.0e-5f + 0x1Fu + 1. + e;");
    assert_eq!(lines(&r.code)[2], "float a = 1.0e-5f + 0x1Fu + 1. + 5;");
}

#[test]
fn expands_nested_macros() {
    let r = pp("#define A B + 1\n#define B C * 2\n#define C 3\nint x = A;");
    assert_eq!(norm(&lines(&r.code)[3]), "int x = 3 * 2 + 1;");
}

#[test]
fn late_binding() {
    let r = pp("#define A B\n#define B 42\nint x = A;\n#undef B\n#define B 7\nint y = A;");
    let out = lines(&r.code);
    assert_eq!(out[2], "int x = 42;");
    assert_eq!(out[5], "int y = 7;");
}

#[test]
fn self_referential_macro_does_not_recurse() {
    let r = pp("#define foo foo\nint foo = 1;");
    assert_eq!(lines(&r.code)[1], "int foo = 1;");
    assert_eq!(r.errors, none());
}

#[test]
fn self_reference_inside_an_expression() {
    let r = pp("#define x (4 + x)\nint y = x;");
    assert_eq!(norm(&lines(&r.code)[1]), "int y = (4 + x);");
}

#[test]
fn mutual_recursion_stops() {
    let r = pp("#define a b\n#define b a\nint a; int b;");
    assert_eq!(lines(&r.code)[2], "int a; int b;");
}

#[test]
fn prevents_token_merging_when_emitting_expansions() {
    let r = pp("#define NEG -1\n#define EMPTY\nint x = -NEG; int y = -EMPTY-z; int z = a/EMPTY/b;");
    let out = &lines(&r.code)[2];
    assert!(!out.contains("--"));
    assert!(!out.contains("//"));
    assert!(out.contains("- -1"));
}

#[test]
fn identical_redefinition_is_fine_different_is_an_error() {
    let ok = pp("#define A  1 + 2\n#define A 1   +   2\n");
    assert_eq!(ok.errors, none());
    let bad = pp("#define A 1\n#define A 2\n");
    assert_eq!(bad.errors.len(), 1);
    assert!(bad.errors[0].starts_with("ERROR: 0:2: ") && bad.errors[0].contains("redefined"));
}

#[test]
fn rejects_gl_and_double_underscore_names_accepts_from_defines() {
    let r = pp("#define GL_FOO 1\n#define MY__X 2\n#undef GL_core_profile\n#define __LINE__ 3");
    assert_eq!(r.errors.len(), 4);
    assert!(r.errors[0].starts_with("ERROR: 0:1: "));
    assert!(r.errors[1].starts_with("ERROR: 0:2: "));
    let r2 = pp_def("int x = GL_MY_DEF + A__B;", &[("GL_MY_DEF", "5"), ("A__B", "6")]);
    assert_eq!(r2.errors, none());
    assert_eq!(r2.code, "int x = 5 + 6;");
}

#[test]
fn rejects_hash_and_paste_in_macro_bodies() {
    let r = pp("#define S(x) #x\n#define P(a, b) a ## b\n");
    assert_eq!(r.errors.len(), 2);
}

#[test]
fn applies_options_defines() {
    let r = pp_def("#ifdef FOO\nint x = FOO;\n#endif", &[("FOO", "1 + 2")]);
    assert_eq!(lines(&r.code)[1], "int x = 1 + 2;");
}

#[test]
fn undef_removes_a_macro() {
    let r = pp("#define A 1\n#undef A\nint A;");
    assert_eq!(lines(&r.code)[2], "int A;");
}

// ---- function-like macros ----

#[test]
fn basic_invocation() {
    let r = pp("#define MAX(a, b) ((a) > (b) ? (a) : (b))\nfloat m = MAX(x, 1.0);");
    assert_eq!(norm(&lines(&r.code)[1]), "float m = ((x) > (1.0) ? (x) : (1.0));");
}

#[test]
fn zero_parameter_macro() {
    let r = pp("#define F() 42\nint a = F(); int b = F( );");
    assert_eq!(lines(&r.code)[1], "int a = 42; int b = 42;");
}

#[test]
fn name_not_followed_by_paren_is_not_an_invocation() {
    let r = pp("#define F(x) x\nint F; int y = F (3);");
    assert_eq!(lines(&r.code)[1], "int F; int y = 3;");
}

#[test]
fn nested_parentheses_and_commas_in_arguments() {
    let r = pp("#define FIRST(a, b) a\nint x = FIRST(f(1, 2), (3, 4));");
    assert_eq!(norm(&lines(&r.code)[1]), "int x = f(1, 2);");
}

#[test]
fn arguments_are_fully_expanded_before_substitution() {
    let r = pp("#define TWO 2\n#define SQ(x) ((x) * (x))\nint y = SQ(TWO);\nint z = SQ(SQ(TWO));");
    let out = lines(&r.code);
    assert_eq!(norm(&out[2]), "int y = ((2) * (2));");
    assert_eq!(nospace(&norm(&out[3])), "intz=((((2)*(2)))*(((2)*(2))));");
}

#[test]
fn macro_producing_a_function_like_macro_name() {
    let r = pp("#define ID(x) x\n#define F(y) [y]\n#define G F\nint a = ID(F)(1); int b = G(2);");
    assert_eq!(nospace(&norm(&lines(&r.code)[3])), "inta=[1];intb=[2];");
}

#[test]
fn recursive_function_like_macro_does_not_loop() {
    let r = pp("#define f(x) f(x + 1)\nint a = f(0);");
    assert_eq!(norm(&lines(&r.code)[1]), "int a = f(0 + 1);");
}

#[test]
fn wrong_argument_count_is_an_error() {
    let r = pp("#define F(a, b) a\nint x;\nint y = F(1);");
    assert_eq!(r.errors.len(), 1);
    assert!(r.errors[0].starts_with("ERROR: 0:3: "));
}

#[test]
fn multi_line_invocation_keeps_line_numbers() {
    let r = pp("#define ADD(a, b) (a + b)\nint x = ADD(1,\n  2);\nint y;");
    let out: Vec<&str> = r.code.split('\n').collect();
    assert_eq!(norm(out[1]), "int x = (1 + 2);");
    assert_eq!(out[2], "");
    assert_eq!(out[3], "int y;");
}

#[test]
fn macro_name_and_paren_on_different_lines() {
    let r = pp("#define F(x) <x>\nint a = F\n\n(9); int b;\nint c;");
    let out: Vec<&str> = r.code.split('\n').collect();
    assert_eq!(norm(out[1]), "int a = <9>; int b;");
    assert_eq!(out[4], "int c;");
}

#[test]
fn function_like_name_at_end_of_line_without_paren_stays() {
    let r = pp("#define F(x) x\nint F\n;");
    assert_eq!(r.code, "\nint F\n;");
}

#[test]
fn empty_argument_for_single_parameter_macro() {
    let r = pp("#define P(x) [x]\nP()");
    assert_eq!(lines(&r.code)[1], "[]");
}

// ---- conditionals ----

#[test]
fn ifdef_ifndef_else() {
    let r = pp("#define A\n#ifdef A\nyes1\n#else\nno1\n#endif\n#ifndef A\nno2\n#else\nyes2\n#endif");
    assert_eq!(norm(&r.code), "yes1 yes2");
}

#[test]
fn if_arithmetic_and_operators() {
    let cases: [(&str, bool); 12] = [
        ("1 + 2 * 3 == 7", true),
        ("(1 + 2) * 3 == 9", true),
        ("10 / 3 == 3 && 10 % 3 == 1", true),
        ("1 << 4 == 16 && 256 >> 4 == 16", true),
        ("0x10 == 16 && 010 == 8 && 16u == 16", true),
        ("-1 < 0 && ~0 == -1 && !0 && !5 == 0", true),
        ("(5 & 3) == 1 && (5 | 3) == 7 && (5 ^ 3) == 6", true),
        ("1 ? 2 : 0", true),
        ("0 ? 1 : 0", false),
        ("3 >= 3 && 3 <= 3 && 2 > 1 && !(2 < 1) && 2 != 3", true),
        ("0 || 0", false),
        ("+1", true),
    ];
    for (expr, expected) in cases {
        let r = pp(&format!("#if {expr}\nT\n#else\nF\n#endif"));
        assert_eq!(r.errors, none(), "{expr}");
        assert_eq!(norm(&r.code), if expected { "T" } else { "F" }, "{expr}");
    }
}

#[test]
fn defined_with_and_without_parentheses() {
    let r = pp("#define A 2\n#define B A + 1\n#if defined(A) && defined B && !defined C && B == 3\nok\n#endif");
    assert_eq!(r.errors, none());
    assert_eq!(norm(&r.code), "ok");
}

#[test]
fn elif_chains() {
    let src = |v: u32| {
        format!("#define V {v}\n#if V == 1\none\n#elif V == 2\ntwo\n#elif V == 3\nthree\n#else\nother\n#endif")
    };
    assert_eq!(norm(&pp(&src(1)).code), "one");
    assert_eq!(norm(&pp(&src(2)).code), "two");
    assert_eq!(norm(&pp(&src(3)).code), "three");
    assert_eq!(norm(&pp(&src(9)).code), "other");
}

#[test]
fn nested_skipped_groups() {
    let src = [
        "#if 0",
        "#if 1",
        "#error not reached",
        "#else",
        "#bogus directive",
        "#endif",
        "#define X 1",
        "#elif 1",
        "taken",
        "#endif",
        "#ifdef X",
        "bad",
        "#endif",
    ]
    .join("\n");
    let r = pp(&src);
    assert_eq!(r.errors, none());
    assert_eq!(norm(&r.code), "taken");
}

#[test]
fn only_the_first_true_elif_branch_is_taken() {
    let r = pp("#if 1\na\n#elif 1\nb\n#else\nc\n#endif");
    assert_eq!(norm(&r.code), "a");
}

#[test]
fn elif_is_not_evaluated_once_a_branch_was_taken() {
    let r = pp("#if 1\na\n#elif 1/0\nb\n#endif");
    assert_eq!(r.errors, none());
}

#[test]
fn errors_elif_after_else_unmatched_endif_unterminated_if() {
    let r = pp("#if 0\n#else\n#elif 1\n#endif\n#endif\n#ifdef Q\n");
    assert!(r.errors.iter().any(|e| e.starts_with("ERROR: 0:3:")));
    assert!(r.errors.iter().any(|e| e.starts_with("ERROR: 0:5:")));
    assert!(r.errors.iter().any(|e| e.starts_with("ERROR: 0:6:") && e.contains("endif")));
}

#[test]
fn undefined_identifier_and_division_by_zero_in_if() {
    let r = pp("#if FOO\n#endif\n#if 1 / 0\n#endif\n#if 0 && (1 / 0)\n#endif");
    assert_eq!(r.errors.len(), 2);
    assert!(r.errors[0].starts_with("ERROR: 0:1: ") && r.errors[0].contains("FOO"));
    assert!(r.errors[1].starts_with("ERROR: 0:3: ") && r.errors[1].contains("division by zero"));
}

#[test]
fn syntax_errors_in_if() {
    let r = pp("#if (1\n#endif\n#if\n#endif\n#if 1.5\n#endif");
    assert_eq!(r.errors.len(), 3);
}

#[test]
fn extra_tokens_after_endif_produce_a_warning() {
    let r = pp("#ifdef A\n#endif A");
    assert_eq!(r.errors, none());
    assert_eq!(r.warnings.len(), 1);
}

#[test]
fn comments_inside_directives() {
    let r = pp("#define A /* c */ 5 // trailing\n#if A /* multi\nline */ == 5\nyes\n#endif\nint a = A;");
    assert_eq!(r.errors, none());
    let out: Vec<&str> = r.code.split('\n').collect();
    assert_eq!(out[3], "yes");
    assert_eq!(out[5], "int a = 5;");
}

// ---- predefined macros and #line ----

#[test]
fn line_file_version_defaults() {
    let r = pp("int a = __LINE__;\n\nint b = __LINE__; int f = __FILE__; int v = __VERSION__;");
    let out = lines(&r.code);
    assert_eq!(out[0], "int a = 1;");
    assert_eq!(out[2], "int b = 3; int f = 0; int v = 110;");
}

#[test]
fn line_through_a_macro_reports_the_invocation_line() {
    let r = pp("#define L __LINE__\n\nint x = L;");
    assert_eq!(lines(&r.code)[2], "int x = 3;");
}

#[test]
fn line_sets_line_and_source_string_number() {
    let r = pp("#line 100\nint a = __LINE__;\n#line 20 3\nint b = __LINE__ + __FILE__;\n#error boom");
    let out = lines(&r.code);
    assert_eq!(out[1], "int a = 100;");
    assert_eq!(out[3], "int b = 20 + 3;");
    assert_eq!(r.errors, ["ERROR: 3:21: '#error' : boom"]);
}

#[test]
fn line_with_a_macro_argument() {
    let r = pp("#define N 50\n#line N\nint a = __LINE__;");
    assert_eq!(lines(&r.code)[2], "int a = 50;");
}

#[test]
fn gl_core_profile_defined_profile_macros_from_version() {
    let r = pp("#version 460 core\n#if GL_core_profile && !defined(GL_ES)\nok\n#endif");
    assert_eq!(norm(&r.code), "ok");
    let es = pp("#version 300 es\n#ifdef GL_ES\nint v = __VERSION__;\n#endif");
    assert_eq!(es.profile.as_deref(), Some("es"));
    assert_eq!(lines(&es.code)[2], "int v = 300;");
    let compat = pp("#version 150 compatibility\n#if GL_compatibility_profile\nok\n#endif");
    assert_eq!(norm(&compat.code), "ok");
}

#[test]
fn line_cannot_be_undefined() {
    let r = pp("#undef __LINE__");
    assert_eq!(r.errors.len(), 1);
}

// ---- #version, #extension, #pragma, #error ----

#[test]
fn parses_version_and_profile() {
    let r = pp("// leading comment\n/* block */\n#version 450 core\nvoid main(){}");
    assert_eq!(r.errors, none());
    assert_eq!(r.version, 450);
    assert_eq!(r.profile.as_deref(), Some("core"));
}

#[test]
fn version_without_profile() {
    let r = pp("#version 330\n");
    assert_eq!(r.version, 330);
    assert_eq!(r.profile, None);
}

#[test]
fn version_not_first_is_an_error() {
    let r = pp("int x;\n#version 460\n");
    assert_eq!(r.errors.len(), 1);
    assert!(r.errors[0].starts_with("ERROR: 0:2: "));
    let r2 = pp("#define A\n#version 460\n");
    assert_eq!(r2.errors.len(), 1);
}

#[test]
fn bad_profile_is_an_error() {
    assert_eq!(pp("#version 460 foo").errors.len(), 1);
}

#[test]
fn records_extensions() {
    let r = pp(
        "#version 460\n#extension GL_ARB_compute_shader : enable\n#extension GL_ARB_shader_subroutine: require\n#extension all : warn\n",
    );
    assert_eq!(r.errors, none());
    let got: Vec<(&str, &str)> = r.extensions.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(
        got,
        [("GL_ARB_compute_shader", "enable"), ("GL_ARB_shader_subroutine", "require"), ("all", "warn")]
    );
}

#[test]
fn unsupported_extensions() {
    let r = pp("#version 460\n#extension GL_ARB_foo : enable\n");
    assert_eq!(r.errors, none());
    assert!(r.warnings.join(",").contains("not supported"));
    assert!(r.extensions.is_empty());
    assert!(pp("#version 460\n#extension GL_EXT_bar : require\n").errors.join(",").contains("not supported"));
}

#[test]
fn bad_extension_directives() {
    let r = pp("#extension GL_X : maybe\n#extension all : enable\n#extension GL_Y\n");
    assert_eq!(r.errors.len(), 3);
}

#[test]
fn records_pragmas_in_order() {
    let r = pp("#pragma optimize(off)\n#pragma debug(on) // c\n");
    assert_eq!(r.pragmas, ["optimize(off)", "debug(on)"]);
}

#[test]
fn error_adds_an_error_message() {
    let r = pp("\n\n#error something bad happened\n");
    assert_eq!(r.errors, ["ERROR: 0:3: '#error' : something bad happened"]);
}

#[test]
fn unknown_directive_is_an_error_null_directive_is_fine() {
    let r = pp("#\n#foo bar\n# \n");
    assert_eq!(r.errors.len(), 1);
    assert!(r.errors[0].starts_with("ERROR: 0:2: ") && r.errors[0].contains("foo"));
}

// ---- realistic shader ----

#[test]
fn realistic_shader() {
    let src = "#version 460 core
#extension GL_ARB_separate_shader_objects : enable
// Lighting configuration
#define NUM_LIGHTS 4
#define USE_SPECULAR 1
#define SATURATE(x) clamp((x), 0.0, 1.0)
#define LIGHT_CONTRIB(n, l) \\
    SATURATE(dot(n, l))

layout(location = 0) in vec3 vNormal;
layout(location = 0) out vec4 fragColor;

uniform vec3 uLightDir[NUM_LIGHTS];

void main() {
    vec3 n = normalize(vNormal);
    float d = 0.0;
    for (int i = 0; i < NUM_LIGHTS; ++i) {
        d += LIGHT_CONTRIB(n,
                           uLightDir[i]);
    }
#if USE_SPECULAR && NUM_LIGHTS > 2
    d *= 1.5; /* boost */
#else
    d *= 1.0;
#endif
    fragColor = vec4(vec3(d), 1.0); // line 25
}
";
    let r = pp(src);
    assert_eq!(r.errors, none());
    assert_eq!(r.version, 460);
    assert_eq!(r.profile.as_deref(), Some("core"));
    assert_eq!(r.extensions.get("GL_ARB_separate_shader_objects").map(|s| s.as_str()), Some("enable"));
    let out: Vec<&str> = r.code.split('\n').collect();
    assert_eq!(out[12], "uniform vec3 uLightDir[4];");
    assert_eq!(out[17], "    for (int i = 0; i < 4; ++i) {");
    assert_eq!(nospace(&norm(out[18])), "d+=clamp((dot(n,uLightDir[i])),0.0,1.0);");
    assert_eq!(out[19], "");
    assert_eq!(out[22], "    d *= 1.5;  ");
    assert_eq!(out[24], "");
    assert_eq!(out[26], "    fragColor = vec4(vec3(d), 1.0);  ");
    assert_eq!(out[6], "");
    assert_eq!(out[7], "");
}

/// ESSL 3.00 section 3.3: '#version 300 es' must be on the first line, but only the WebGL layer (default_es without
/// es_only) enforces it; a native ES context (es_only) accepts comments before the #version, as Piglit's generated
/// tests do.
#[test]
fn version_300_es_first_line_only_enforced_by_webgl_options() {
    let src = "/* generated\n * test */\n#version 310 es\nvoid main() {}\n";
    let mut native = PreprocessOptions::default();
    native.default_es = true;
    native.es_only = true;
    let r = preprocess(src, &native);
    assert_eq!(r.errors, Vec::<String>::new());
    assert_eq!(r.version, 310);
    assert_eq!(r.profile.as_deref(), Some("es"));

    let mut webgl = PreprocessOptions::default();
    webgl.default_es = true;
    let r = preprocess(src, &webgl);
    assert_eq!(r.errors.len(), 1);
    assert!(r.errors[0].starts_with("ERROR: 0:3: ") && r.errors[0].contains("must be on the first line"), "{:?}", r.errors);

    let r = preprocess("// first\n#version 310 es\n", &native);
    assert_eq!(r.errors, Vec::<String>::new());
}
