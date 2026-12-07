//! Expectations of the linker (first half): `linkProgram`, `matchVaryings`, `glTypeEnum`, `ioLeaves`, taken from the
//! GPU-free TS tests (test/glsl-es.test.ts, test/linker-sample-position.test.ts) and the TS behaviour.
use std::rc::Rc;

use gl_shader::linker::*;
use gl_shader::translator::{compile_glsl, ShaderStage, TranslateOptions, TranslatedStage};
use gl_shader::types::{mat, vec, GType, ScalarKind};

fn compile(src: &str, stage: ShaderStage, default_es: bool) -> Rc<TranslatedStage> {
    let opts = TranslateOptions { default_es, ..Default::default() };
    let r = compile_glsl(src, stage, &opts);
    assert!(r.ok, "compile failed: {}", r.log);
    Rc::new(r.stage.expect("stage"))
}

fn stages(vs: Rc<TranslatedStage>, fs: Rc<TranslatedStage>) -> StageMap {
    let mut m = StageMap::default();
    m.insert(ShaderStage::Vertex, vs);
    m.insert(ShaderStage::Fragment, fs);
    m
}

#[test]
fn shaders_of_different_essl_versions_do_not_link() {
    let vs1 = compile("attribute vec4 p;\nvoid main() { gl_Position = p; }", ShaderStage::Vertex, true);
    let fs3 = compile("#version 300 es\nprecision mediump float;\nout vec4 o;\nvoid main() { o = vec4(1.0); }", ShaderStage::Fragment, false);
    assert_eq!(vs1.es_version, 100);
    let e = link_program(&stages(vs1, fs3), &LinkOptions::default()).err().expect("link error");
    assert!(e.message.contains("version"), "{}", e.message);
    assert!(!e.is_buffered_image_mismatch());
}

#[test]
fn uniform_block_members_must_match_precision_across_stages() {
    let vs = compile("#version 300 es\nuniform B { mediump vec4 v; };\nvoid main() { gl_Position = v; }", ShaderStage::Vertex, false);
    let fs = compile("#version 300 es\nuniform B { highp vec4 v; };\nout highp vec4 o;\nvoid main() { o = v; }", ShaderStage::Fragment, false);
    let e = link_program(&stages(vs, fs), &LinkOptions::default()).err().expect("link error");
    assert_eq!(e.message, "block 'B' members are declared with different precisions in different stages");
}

#[test]
fn simple_program_reflection() {
    let vs = compile("#version 450\nlayout(location = 0) in vec4 p;\nlayout(location = 0) out vec4 c;\nvoid main() { c = p; gl_Position = p; }", ShaderStage::Vertex, false);
    let fs = compile("#version 450\nlayout(location = 0) in vec4 c;\nlayout(location = 0) out vec4 o;\nuniform float u;\nvoid main() { o = c * u; }", ShaderStage::Fragment, false);
    let l = link_program(&stages(vs, fs), &LinkOptions::default()).expect("links");
    assert_eq!(l.attributes.len(), 1);
    assert_eq!(l.attributes[0].name, "p");
    assert_eq!(l.attributes[0].gl_type, 0x8B52);
    assert_eq!(l.frag_outputs.len(), 1);
    assert_eq!(l.uniforms.len(), 1);
    assert_eq!(l.uniforms[0].name, "u");
    assert_eq!(l.uniforms[0].offset, 128);
    assert_eq!(l.uniforms[0].location, 0);
    assert_eq!(l.default_block_size, 144);
    assert_eq!(l.varyings.locations.get("c"), Some(&0));
    assert_eq!(l.varyings.producers.as_ref().unwrap().get("c").map(String::as_str), Some("c"));
}

#[test]
fn varying_type_mismatch() {
    let vs = compile("#version 450\nout vec4 c;\nvoid main() { c = vec4(1.0); gl_Position = vec4(0.0); }", ShaderStage::Vertex, false);
    let fs = compile("#version 450\nin vec3 c;\nout vec4 o;\nvoid main() { o = vec4(c, 1.0); }", ShaderStage::Fragment, false);
    let e = match_varyings(&vs, &fs, false, false).err().expect("mismatch");
    assert_eq!(e.message, "type mismatch for varying 'c': vec4 vs vec3");
}

#[test]
fn gl_type_enums() {
    assert_eq!(gl_type_enum(&vec(ScalarKind::Float, 4)), 0x8B52);
    assert_eq!(gl_type_enum(&mat(4, 3, false, false)), 0x8B6A);
    assert_eq!(gl_type_enum(&mat(3, 3, true, false)), 0x8F47);
    assert_eq!(gl_type_enum(&GType::Scalar(ScalarKind::Bool)), 0x8B56);
}

#[test]
fn io_leaves_of_doubles_share_locations() {
    let l = io_leaves(&vec(ScalarKind::Double, 3), "d");
    assert_eq!(l.len(), 3);
    assert_eq!((l[0].loc, l[0].comp), (0, Some(0)));
    assert_eq!((l[1].loc, l[1].comp), (0, Some(2)));
    assert_eq!((l[2].loc, l[2].comp), (1, Some(0)));
    assert_eq!(l[1].acc, "d[1]");
    assert_eq!(io_slots(&l).len(), 2);
}

#[test]
fn max_varying_locations_is_floored() {
    set_max_varying_locations(4);
    assert_eq!(max_varying_locations(), MAX_VARYING_LOCATIONS);
    set_max_varying_locations(30);
    assert_eq!(max_varying_locations(), 30);
    set_max_varying_locations(16);
}

#[test]
fn essl_blend_extension_secondary_builtins_link_at_index_one() {
    let opts = TranslateOptions {
        es_extensions: Some(vec!["GL_EXT_blend_func_extended".into()]),
        ..Default::default()
    };
    for (primary, secondary, access) in [
        ("gl_FragColor", "gl_SecondaryFragColorEXT", "gl_SecondaryFragColorEXT"),
        ("gl_FragData[0]", "gl_SecondaryFragDataEXT[0]", "gl_SecondaryFragDataEXT[0]"),
    ] {
        let source = format!("#version 100\n#extension GL_EXT_blend_func_extended : require\nvoid main() {{ {primary} = vec4(1.0); {secondary} = vec4(0.5); }}");
        let result = compile_glsl(&source, ShaderStage::Fragment, &opts);
        assert!(result.ok, "{}", result.log);
        let vs = compile("#version 100\nvoid main() { gl_Position = vec4(0.0); }", ShaderStage::Vertex, false);
        let linked = link_program(&stages(vs, Rc::new(result.stage.unwrap())), &LinkOptions::default()).unwrap();
        let output = linked.frag_outputs.iter().find(|o| o.accessor == access).unwrap();
        assert_eq!((output.location, output.index), (0, 1));
        let mixed = if primary == "gl_FragColor" {
            source.replace("gl_SecondaryFragColorEXT", "gl_SecondaryFragDataEXT[0]")
        } else {
            source.replace("gl_SecondaryFragDataEXT[0]", "gl_SecondaryFragColorEXT")
        };
        assert!(!compile_glsl(&mixed, ShaderStage::Fragment, &opts).ok);
        let disabled = source.replace(" : require", " : disable");
        assert!(!compile_glsl(&disabled, ShaderStage::Fragment, &opts).ok);
    }
}

#[test]
fn essl_blend_extension_accepts_api_bound_output_locations() {
    let opts = TranslateOptions {
        es_extensions: Some(vec!["GL_EXT_blend_func_extended".into()]),
        ..Default::default()
    };
    let source = "#version 300 es\n#extension GL_EXT_blend_func_extended : require\nout highp vec4 a; out highp vec4 b;\nvoid main() { a = vec4(1.0); b = vec4(0.5); }";
    let result = compile_glsl(source, ShaderStage::Fragment, &opts);
    assert!(result.ok, "{}", result.log);
    let vs = compile("#version 300 es\nvoid main() { gl_Position = vec4(0.0); }", ShaderStage::Vertex, false);
    let bindings = [("a".into(), (0, 0)), ("b".into(), (0, 1))].into_iter().collect();
    let linked = link_program(&stages(vs, Rc::new(result.stage.unwrap())), &LinkOptions { frag_data_locations: Some(bindings), ..Default::default() }).unwrap();
    assert_eq!(linked.frag_outputs.iter().map(|o| (o.location, o.index)).collect::<Vec<_>>(), [(0, 0), (0, 1)]);
    assert!(!compile_glsl(&source.replace(" : require", " : disable"), ShaderStage::Fragment, &opts).ok);
}
