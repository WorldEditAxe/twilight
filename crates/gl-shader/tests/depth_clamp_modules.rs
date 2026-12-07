//! The fragment stage of a GL_DEPTH_CLAMP draw on a device without depth-clip-control (`linker/depth_clamp.rs`): the
//! depth the vertex stage compressed is restored and clamped, the shader sees it, and it is stored as `frag_depth`.
use std::rc::Rc;

use gl_shader::linker::stage_module::build_stage_module;
use gl_shader::linker::{link_program, DepthClampEmu, LinkOptions, ModuleOptions, StageMap};
use gl_shader::translator::compile_glsl;
use gl_shader::translator::stage_types::{ShaderStage, TranslateOptions};

const RESTORE: &str = "_wi._wfc.z = 0.25f + 0.5f * clamp(((_wi._wfc.z - 0.25f) / 0.5f - 0.46875f) / 0.0625f, 0.0f, 1.0f);";
const FRAG_DEPTH_FIELD: &str = "@builtin(frag_depth) _wfd: f32";

fn fragment_module(fs_src: &str, opts: ModuleOptions) -> String {
    let t = TranslateOptions::default();
    let vs = compile_glsl("#version 450 core\nin vec4 p;\nvoid main() { gl_Position = p; }", ShaderStage::Vertex, &t).stage.expect("vs");
    let fs = compile_glsl(fs_src, ShaderStage::Fragment, &t).stage.expect("fs");
    let (vs, fs) = (Rc::new(vs), Rc::new(fs));
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Vertex, vs);
    stages.insert(ShaderStage::Fragment, fs.clone());
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    build_stage_module(&layout, &fs, &opts).expect("module").code
}

fn clamp(write: bool) -> ModuleOptions {
    ModuleOptions { group: 1, depth_clamp: Some(DepthClampEmu { lo: 0.25, hi: 0.75, write, clip: None }), ..Default::default() }
}

const PLAIN: &str = "#version 450 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }";
const EARLY: &str = "#version 450 core\nlayout(early_fragment_tests) in;\nout vec4 o;\nvoid main() { o = vec4(1.0); }";
const READS_Z: &str = "#version 450 core\nout vec4 o;\nvoid main() { o = vec4(gl_FragCoord.z); }";
const WRITES_Z: &str = "#version 450 core\nout vec4 o;\nvoid main() { o = vec4(1.0); gl_FragDepth = 0.5; }";
const EARLY_WRITES_Z: &str = "#version 450 core\nlayout(early_fragment_tests) in;\nout vec4 o;\nvoid main() { o = vec4(1.0); gl_FragDepth = 0.5; }";

#[test]
fn a_plain_shader_restores_the_depth_and_stores_it() {
    let code = fragment_module(PLAIN, clamp(true));
    assert!(code.contains(RESTORE), "{code}");
    assert!(code.contains("_wi0: _wFSIn") && code.contains("var _wi = _wi0;"), "{code}");
    assert!(code.contains(FRAG_DEPTH_FIELD) && code.contains("_wo._wfd = _wi._wfc.z;"), "{code}");
    // The restore comes first: everything else reads the restored copy.
    assert!(code.find("var _wi = _wi0;") < code.find(RESTORE), "{code}");
    assert!(code.find(RESTORE) < code.find("_wo._wfd = _wi._wfc.z;"), "{code}");
}

#[test]
fn without_the_emulation_nothing_changes() {
    let code = fragment_module(PLAIN, ModuleOptions { group: 1, ..Default::default() });
    assert!(!code.contains("_wi0") && !code.contains(FRAG_DEPTH_FIELD) && !code.contains("0.46875f"), "{code}");
}

#[test]
fn a_target_without_a_depth_aspect_writes_no_depth() {
    // (The restore stays for gl_FragCoord.z.)
    let code = fragment_module(READS_Z, clamp(false));
    assert!(code.contains(RESTORE), "{code}");
    assert!(!code.contains(FRAG_DEPTH_FIELD), "{code}");
    // A draw without any depth attachment: the output would be a WebGPU validation error.
    let mut o = clamp(true);
    o.no_depth_output = true;
    let code = fragment_module(PLAIN, o);
    assert!(!code.contains(FRAG_DEPTH_FIELD), "{code}");
}

#[test]
fn the_shader_reads_the_restored_depth() {
    let code = fragment_module(READS_Z, clamp(true));
    assert!(code.contains(RESTORE), "{code}");
    assert!(code.contains(FRAG_DEPTH_FIELD), "{code}");
}

#[test]
fn early_fragment_tests_still_store_the_restored_depth() {
    // The rasterized depth is what the early tests test and store: without the output the hardware would store the
    // compressed depth (the emulation of the early tests, when it runs, writes through its own depth pass).
    let code = fragment_module(EARLY, clamp(true));
    assert!(code.contains(FRAG_DEPTH_FIELD) && code.contains("_wo._wfd = _wi._wfc.z;"), "{code}");
}

#[test]
fn a_written_gl_frag_depth_is_stored_unless_early_tests_ignore_it() {
    let code = fragment_module(WRITES_Z, clamp(true));
    assert!(code.contains("_wo._wfd = gl_FragDepth;") && !code.contains("_wo._wfd = _wi._wfc.z;"), "{code}");
    assert!(code.contains(RESTORE), "{code}");
    // GL 4.6 14.9: with early fragment tests the writes have no effect; the rasterized (restored) depth is stored.
    let code = fragment_module(EARLY_WRITES_Z, clamp(true));
    assert!(code.contains(FRAG_DEPTH_FIELD) && code.contains("_wo._wfd = _wi._wfc.z;") && !code.contains("_wo._wfd = gl_FragDepth;"), "{code}");
    // Without the emulation an early-tests shader has no depth output at all.
    let code = fragment_module(EARLY_WRITES_Z, ModuleOptions { group: 1, ..Default::default() });
    assert!(!code.contains(FRAG_DEPTH_FIELD), "{code}");
}

#[test]
fn an_empty_depth_range_is_a_constant() {
    let o = ModuleOptions { group: 1, depth_clamp: Some(DepthClampEmu { lo: 0.4, hi: 0.4, write: true, clip: None }), ..Default::default() };
    let code = fragment_module(PLAIN, o);
    assert!(code.contains("_wi._wfc.z = 0.4f;") || code.contains("_wi._wfc.z = 0.4000000059604645f;"), "{code}");
}
