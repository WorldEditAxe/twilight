//! GPU-free expectations of `test/fp64-cse.test.ts` and `test/linker-sample-position.test.ts`.
use std::rc::Rc;

use gl_shader::linker::stage_module::{atomic_pack_layout, build_stage_module};
use gl_shader::linker::stage_module_helpers::hoist_fp64_calls;
use gl_shader::linker::{link_program, LinkOptions, ModuleOptions, StageMap};
use gl_shader::translator::stage_types::{ShaderStage, TranslateOptions};
use gl_shader::translator::compile_glsl;

const PRE: &str = "var<private> in_data: array<S, 3>;\nvar<private> out_v: vec2<u32>;\nvar<private> tmp: vec2<u32>;\n";

#[test]
fn fp64_cse_hoists_repeated_calls_reading_only_inputs_and_constants() {
    let body = "fn _wmain() {
  out_v = _d_add(in_data[0i].v, vec2<u32>(0u, 1074790400u));
  emit();
  out_v = _d_add(in_data[0i].v, vec2<u32>(0u, 1074790400u));
  emit();
  out_v = _d_add(tmp, vec2<u32>(0u, 1u));
  out_v = _d_add(tmp, vec2<u32>(0u, 1u));
}
fn x() { tmp = vec2<u32>(1u, 2u); }
";
    let r = hoist_fp64_calls(body, &format!("{PRE}{body}"));
    assert!(r.contains("let _wcse0 = _d_add(in_data[0i].v, vec2<u32>(0u, 1074790400u));"));
    assert_eq!(r.matches("_d_add(in_data").count(), 1);
    // tmp is written by a function of the stage: not hoisted.
    assert_eq!(r.matches("_d_add(tmp").count(), 2);
    // main as the last function of the body (no newline after its closing brace).
    let last = "fn _wmain() {\n  out_v = _d_mul(in_data[1i].v, in_data[2i].v);\n  out_v = _d_mul(in_data[1i].v, in_data[2i].v);\n}";
    let r2 = hoist_fp64_calls(last, &format!("{PRE}{last}"));
    assert_eq!(r2.matches("_d_mul(").count(), 1);
    assert!(r2.ends_with("_wcse0;\n}"));
}

#[test]
fn sample_position_module_declares_the_default_block() {
    let opts = TranslateOptions::default();
    let vs = compile_glsl("#version 400 core\nin vec4 p;\nvoid main() { gl_Position = p; }", ShaderStage::Vertex, &opts);
    let fs = compile_glsl("#version 400 core\nout vec4 o;\nvoid main() { o = vec4(gl_SamplePosition, 0.0, 1.0); }", ShaderStage::Fragment, &opts);
    let (vs, mut fs) = (vs.stage.expect("vs"), fs.stage.expect("fs"));
    fs.uses_default_block = false;
    let (vs, fs) = (Rc::new(vs), Rc::new(fs));
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Vertex, vs);
    stages.insert(ShaderStage::Fragment, fs.clone());
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    let m = build_stage_module(&layout, &fs, &ModuleOptions { group: 1, ..Default::default() }).expect("module");
    assert!(m.code.contains("@group(1) @binding(0) var<uniform> _u: _wDefaultBlock;"), "{}", m.code);
    assert_eq!(m.bindings.len(), 1);
}

#[test]
fn atomic_pack_layout_of_an_empty_program() {
    let opts = TranslateOptions::default();
    let cs = compile_glsl("#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}", ShaderStage::Compute, &opts).stage.expect("cs");
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Compute, Rc::new(cs));
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    let (regions, size) = atomic_pack_layout(&layout, ShaderStage::Compute);
    assert!(regions.is_empty());
    assert_eq!(size, 4);
}

#[test]
fn emulated_sample_position_reports_the_programmed_location() {
    use gl_shader::linker::gl_support::sample_offset_function_wgsl_for;
    use gl_shader::linker::MsEmuSample;
    let opts = TranslateOptions::default();
    let vs = compile_glsl("#version 400 core\nin vec4 p;\nvoid main() { gl_Position = p; }", ShaderStage::Vertex, &opts);
    let fs = compile_glsl("#version 400 core\nout vec4 o;\nvoid main() { o = vec4(gl_SamplePosition, 0.0, 1.0); }", ShaderStage::Fragment, &opts);
    let (vs, mut fs) = (vs.stage.expect("vs"), fs.stage.expect("fs"));
    fs.uses_default_block = false;
    let (vs, fs) = (Rc::new(vs), Rc::new(fs));
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Vertex, vs);
    stages.insert(ShaderStage::Fragment, fs.clone());
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    // Sample 0 at 1/16, 13/16 and sample 1 at 12/16, 4/16 (within the pixel, y up as GL).
    let mut table = [(0.5, 0.5); 32];
    table[0] = (1.0 / 16.0, 13.0 / 16.0);
    table[1] = (12.0 / 16.0, 4.0 / 16.0);
    let emu = MsEmuSample { index: 0, count: 2, per_sample: true, positions: Some(table) };
    let m = build_stage_module(&layout, &fs, &ModuleOptions { group: 1, ms_emu_sample: Some(emu), ..Default::default() }).expect("module");
    assert!(m.code.contains("gl_SamplePosition = vec2<f32>(0.0625f, 0.8125f);"), "{}", m.code);
    // The offsets of the other samples from the pixel center (interpolateAtSample) come from the same table.
    let sofs = sample_offset_function_wgsl_for(Some(emu));
    assert!(sofs.contains("vec2<f32>(0.25f, -0.25f)"), "{sofs}");
    // Without locations the standard 2x pattern is unchanged.
    let std = build_stage_module(&layout, &fs, &ModuleOptions { group: 1, ms_emu_sample: Some(MsEmuSample { positions: None, ..emu }), ..Default::default() }).expect("module");
    assert!(std.code.contains("gl_SamplePosition = vec2<f32>(0.75f, 0.75f);"), "{}", std.code);
}

/// Implicit-LOD shadow lookups: the comparison by hand (texel loads, LOD derivatives) is in the module only in the variant whose
/// sampler has a LOD bias (`ModuleOptions::shadow_bias`); the other variant compares in hardware only.
#[test]
fn shadow_lookups_compare_by_hand_only_in_the_lod_bias_variant() {
    let opts = TranslateOptions::default();
    let vs = compile_glsl("#version 330 core\nin vec4 p;\nout vec4 q;\nvoid main() { q = p; gl_Position = p; }", ShaderStage::Vertex, &opts);
    let fs = compile_glsl(
        "#version 330 core\nuniform sampler2DShadow s;\nin vec4 q;\nout vec4 o;\nfloat f(vec3 c) { return texture(s, c); }\nvoid main() { o = vec4(q.w > 0.5 ? f(q.xyz) : 1.0); }",
        ShaderStage::Fragment,
        &opts,
    );
    let (vs, fs) = (Rc::new(vs.stage.expect("vs")), Rc::new(fs.stage.expect("fs")));
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Vertex, vs);
    stages.insert(ShaderStage::Fragment, fs.clone());
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    let plain = build_stage_module(&layout, &fs, &ModuleOptions { group: 1, ..Default::default() }).expect("module");
    assert!(plain.code.contains("textureSampleCompare("), "{}", plain.code);
    assert!(!plain.code.contains("dpdx(") && !plain.code.contains("@wsb"), "{}", plain.code);
    let biased = build_stage_module(&layout, &fs, &ModuleOptions { group: 1, shadow_bias: Some(vec![0]), ..Default::default() }).expect("module");
    assert!(biased.code.contains("textureSampleCompare(") && biased.code.contains("dpdx("), "{}", biased.code);
    assert!(!biased.code.contains("@wsb"), "{}", biased.code);
}
