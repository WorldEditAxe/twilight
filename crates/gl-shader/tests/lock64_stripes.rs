//! The locks of the 64-bit storage atomics: one word of the lock buffer per element, so atomics on different elements do not wait
//! for each other and those on the same element always do.
use std::rc::Rc;

use gl_shader::linker::stage_module::build_stage_module;
use gl_shader::linker::{link_program, LinkOptions, ModuleOptions, StageMap};
use gl_shader::translator::compile_glsl;
use gl_shader::translator::stage_types::{ShaderStage, TranslateOptions};

fn module(body: &str) -> String {
    let src = format!(
        "#version 450\n#extension GL_ARB_gpu_shader_int64 : require\n#extension GL_NV_shader_atomic_int64 : require\n\
         layout(local_size_x = 64) in;\nlayout(std430, binding = 0) buffer B {{ uint64_t v[4096]; u64vec2 w[16]; }} b;\n\
         layout(std430, binding = 1) buffer C {{ uint64_t n; }} c;\nvoid main() {{ uint i = gl_GlobalInvocationID.x; {body} }}\n"
    );
    let cs = compile_glsl(&src, ShaderStage::Compute, &TranslateOptions::default());
    let cs = cs.stage.unwrap_or_else(|| panic!("compile failed: {}", cs.log));
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Compute, Rc::new(cs.clone()));
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    build_stage_module(&layout, &Rc::new(cs), &ModuleOptions { group: 0, ..Default::default() }).expect("module").code
}

#[test]
fn the_lock_of_an_element_is_picked_by_its_index() {
    let code = module("atomicAdd(b.v[i], 1ul);");
    assert!(code.contains("_w_lock64_stripe("), "{code}");
    assert!(code.contains("_w_lock64g[_wls"), "{code}");
}

#[test]
fn a_variable_without_an_index_has_a_fixed_lock() {
    let code = module("atomicAdd(c.n, 1ul);");
    assert!(!code.contains("_w_lock64_stripe("), "{code}");
    assert!(code.contains("_w_lock64g["), "{code}");
}

/// The `let` lines that pick the locks, with the names of the slots left out.
fn lock_lines(code: &str) -> Vec<String> {
    code.lines().filter(|l| l.contains("let _wls")).map(|l| l.trim().split_once(':').map_or(String::new(), |(_, rest)| rest.to_string())).collect()
}

#[test]
fn atomics_on_the_same_element_take_the_same_lock_and_other_elements_another() {
    let code = module("atomicAdd(b.v[i], 1ul); atomicMax(b.v[i], 2ul); atomicAdd(b.v[i + 1u], 3ul);");
    let lines = lock_lines(&code);
    assert_eq!(lines.len(), 3, "{code}");
    assert_eq!(lines[0], lines[1], "{code}");
    assert_ne!(lines[0], lines[2], "{code}");
}

#[test]
fn the_lock_is_picked_from_the_index_converted_to_u32() {
    let code = module("atomicAdd(b.v[i], 1ul); atomicAdd(b.v[i], 2ul);");
    let lines = lock_lines(&code);
    assert_eq!(lines.len(), 2, "{code}");
    assert!(lines[0].contains("_w_lock64_stripe(u32(") && lines[0].contains('i'), "{code}");
}
