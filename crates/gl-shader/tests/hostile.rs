//! Hostile / malformed shaders found by the fuzzer (crates/gl-shader-golden `--fuzz`): a compile error in the log,
//! never a panic, a hang or an exhausted memory.
use gl_shader::translator::{compile_glsl, ShaderStage, TranslateOptions};

fn compile(stage: ShaderStage, body: &str) -> (bool, String) {
    let r = compile_glsl(&format!("#version 450\n{body}"), stage, &TranslateOptions::default());
    (r.ok, r.log)
}

/// The stack the documentation promises hosts (8 MB). Debug builds have ~10x larger frames, so they get far more:
/// the deepest accepted input needs ~64 MB there.
fn stack() -> usize {
    if cfg!(debug_assertions) {
        256 << 20
    } else {
        8 << 20
    }
}

fn on_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(stack()).spawn(f).unwrap().join().unwrap()
}

fn rep(s: &str, n: usize) -> String {
    s.repeat(n)
}

fn shape(c: &str, n: usize) -> String {
    let h = "#version 450\nlayout(location=0) out vec4 o;\n";
    let structs = |n: usize| (0..n).map(|i| format!("struct S{i} {{ ")).collect::<String>();
    match c {
        "paren" => format!("{h}void main() {{ float x = {}1.0{}; o = vec4(x); }}", rep("(", n), rep(")", n)),
        "block" => format!("{h}void main() {}o = vec4(1.0);{}", rep("{", n), rep("}", n)),
        "if" => format!("{h}void main() {{ {}{{ o = vec4(1.0); }} }}", rep("if (o.x > 0.0) ", n)),
        "for" => format!("{h}void main() {{ {}{{ o += vec4(1.0); }} }}", rep("for (int i = 0; i < 2; i++) ", n)),
        "while" => format!("{h}void main() {{ {}{{ o += vec4(1.0); }} }}", rep("while (o.x < 2.0) ", n)),
        "dowhile" => format!("{h}void main() {{ {}o += vec4(1.0);{} }}", rep("do {", n), rep("} while (o.x < 2.0);", n)),
        "switch" => format!("{h}void main() {{ int k = int(o.x); {}o = vec4(1.0);{} }}", rep("switch (k) { case 0: ", n), rep(" }", n)),
        "plus" => format!("{h}void main() {{ float x = 1.0{}; o = vec4(x); }}", rep(" + 1.0", n)),
        "call" => format!("{h}float f(float a) {{ return a; }}\nvoid main() {{ float x = {}1.0{}; o = vec4(x); }}", rep("f(", n), rep(")", n)),
        "ctor" => format!("{h}void main() {{ float x = {}1.0{}; o = vec4(x); }}", rep("float(", n), rep(")", n)),
        "vec" => format!("{h}void main() {{ o = {}1.0{}; }}", rep("vec4(", n), rep(").xxxx", n)),
        "ternary" => format!("{h}void main() {{ float x = {}1.0; o = vec4(x); }}", rep("o.x > 0.0 ? 1.0 : ", n)),
        "ternary2" => format!("{h}void main() {{ float x = {}1.0{}; o = vec4(x); }}", rep("o.x > 0.0 ? (", n), rep(") : 1.0", n)),
        "assign" => format!("{h}void main() {{ float a; {} 1.0; o = vec4(a); }}", rep("a = ", n)),
        "unary" => format!("{h}void main() {{ float x = {}1.0; o = vec4(x); }}", rep("- ", n)),
        "not" => format!("{h}void main() {{ bool x = {}true; o = vec4(x); }}", rep("!", n)),
        "index" => format!("{h}void main() {{ int a[2] = int[2](0, 1); int x = {}0{}; o = vec4(x); }}", rep("a[", n), rep("]", n)),
        "swz" => format!("{h}void main() {{ o = o{}; }}", rep(".xyzw", n)),
        "andor" => format!("{h}void main() {{ bool x = true{}; o = vec4(x); }}", rep(" && o.x > 0.0 || false", n / 2)),
        "initlist" => format!("{h}void main() {{ float x[1] = {}1.0{}; o = vec4(1.0); }}", rep("{", n), rep("}", n)),
        "arrctor" => format!("{h}void main() {{ float x = {}1.0{}; o = vec4(x); }}", rep("float[1](", n), rep(")[0]", n)),
        "elseif" => format!("{h}void main() {{ {}o = vec4(1.0); }}", rep("if (o.x > 1.0) o = vec4(0.0); else ", n)),
        // Embedded struct definitions are legal in GLSL 1.10 and ESSL 1.00 only.
        "struct110" => format!("#version 110\n{}float f;{} void main() {{ gl_FragColor = vec4(1.0); }}", structs(n), rep(" } s;", n)),
        "struct100" => format!(
            "#version 100\nprecision mediump float;\n{}float f;{} void main() {{ gl_FragColor = vec4(1.0); }}",
            structs(n),
            rep(" } s;", n)
        ),
        "ppif" => format!("#version 450\n{}void main() {{}}\n{}", rep("#if 1\n", n), rep("#endif\n", n)),
        "ppifdef" => format!("#version 450\n{}void main() {{}}\n{}", rep("#ifdef GL_core_profile\n", n), rep("#endif\n", n)),
        "ppexpr" => format!("#version 450\n#if {}1{}\n#endif\nvoid main() {{}}", rep("(", n), rep(")", n)),
        "ppmacro" => format!("#version 450\n#define A(x) (x)\nint v = {}1{};\nvoid main() {{}}", rep("A(", n), rep(")", n)),
        _ => unreachable!(),
    }
}

const GLSL_SHAPES: &[&str] = &[
    "paren", "block", "if", "for", "while", "dowhile", "switch", "plus", "call", "ctor", "vec", "ternary", "ternary2", "assign",
    "unary", "not", "index", "swz", "andor", "initlist", "arrctor", "elseif", "struct110", "struct100",
];
/// Preprocessor shapes that recurse (and so are bounded). Nested `#if` groups are a flat stack, not recursion.
const PP_SHAPES: &[&str] = &["ppexpr", "ppmacro"];
const PP_FLAT: &[&str] = &["ppif", "ppifdef"];

fn compile_on_stack(src: String) -> (bool, String) {
    on_stack(move || {
        let r = compile_glsl(&src, ShaderStage::Fragment, &TranslateOptions::default());
        (r.ok, r.log)
    })
}

#[test]
fn deep_nesting_is_an_error() {
    for c in GLSL_SHAPES {
        let (ok, log) = compile_on_stack(shape(c, 5000));
        assert!(!ok, "{c}: accepted at n = 5000");
        assert!(log.contains("Maximum call stack size exceeded"), "{c}: {log}");
    }
    for c in PP_SHAPES {
        let (ok, log) = compile_on_stack(shape(c, 5000));
        assert!(!ok, "{c}: accepted at n = 5000");
        assert!(log.contains("nested too deeply") || log.contains("Maximum call stack size exceeded"), "{c}: {log}");
    }
    for c in PP_FLAT {
        let (ok, log) = compile_on_stack(shape(c, 5000));
        assert!(ok, "{c}: {log}");
    }
}

#[test]
fn moderate_nesting_compiles() {
    // Depths real shaders never exceed must stay accepted. (`initlist` is not valid GLSL at any depth > 1.)
    for c in GLSL_SHAPES.iter().chain(PP_SHAPES).chain(PP_FLAT) {
        if *c == "initlist" {
            continue;
        }
        let (ok, log) = compile_on_stack(shape(c, 100));
        assert!(ok, "{c}: {log}");
    }
}

#[test]
fn extended_nesting_compiles() {
    // Regression for captured shaders rejected by the former 768-frame guard.
    // Exercise both expression frames and the larger statement frames on the
    // same documented stack used by the hostile-input boundary checks.
    for (shape_name, depth) in [("paren", 1000), ("call", 1000), ("block", 500), ("for", 500)] {
        let (ok, log) = compile_on_stack(shape(shape_name, depth));
        assert!(ok, "{shape_name} at {depth}: {log}");
    }
}

/// The largest `n` accepted by the nesting guard (not "Maximum call stack size exceeded"), by bisection.
fn boundary(c: &'static str) -> usize {
    let rejected = |n: usize| compile_on_stack(shape(c, n)).1.contains("Maximum call stack size exceeded");
    let (mut lo, mut hi) = (1, 5000);
    assert!(!rejected(lo) && rejected(hi));
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if rejected(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

#[test]
fn deepest_accepted_input_fits_the_documented_stack() {
    // Whatever the guard accepts must not overflow the stack the documentation promises (a stack overflow aborts the
    // whole test process, so reaching the assertions is the test): `boundary` compiles at the boundary itself.
    for c in ["vec", "arrctor", "call", "ctor", "paren", "plus", "swz", "index", "if", "for", "while", "elseif", "block", "ternary", "ternary2", "assign", "unary", "not", "andor", "switch", "dowhile", "struct110", "struct100"] {
        let n = boundary(c);
        assert!(n >= 100, "{c}: guard too strict (boundary {n})");
        eprintln!("boundary {c}: {n}");
    }
}

#[test]
fn huge_resource_arrays_are_errors() {
    for body in [
        "layout(rgba8) uniform image2D im[2147483647]; void main() {}",
        "uniform B { vec4 v; } b[2147483647]; void main() {}",
        "struct S { sampler2D t; sampler2D u; }; uniform S s[1000000]; void main() {}",
    ] {
        let (ok, log) = compile(ShaderStage::Fragment, body);
        assert!(!ok && (log.contains("exceed") || log.contains("too many")), "{log}");
    }
    // A constant array whose size differs from its initializer does not expand the size.
    let _ = compile(ShaderStage::Vertex, "const vec4 C[2147483647] = vec4[1](vec4(1.0)); void main() { gl_Position = C[0]; }");
}

#[test]
fn huge_version_numbers_wrap_like_js() {
    let r = compile_glsl("#version 99999999999999999999\nvoid main() {}", ShaderStage::Fragment, &TranslateOptions::default());
    assert!(r.log.contains("version number 1661992960 not supported"), "{}", r.log);
    let r = compile_glsl("#version 9223372036854775807 core\nvoid main() {}", ShaderStage::Vertex, &TranslateOptions::default());
    assert!(r.log.contains("version number 0 not supported"), "{}", r.log);
}
