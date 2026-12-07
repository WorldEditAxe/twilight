//! Atomic operations on a field of a struct in a shader storage block (a struct member, or an element of an array of
//! structs): the struct is stored with atomic words, the operation is a WGSL atomic on that field.
use std::rc::Rc;

use gl_shader::linker::stage_module::build_stage_module;
use gl_shader::linker::{link_program, LinkOptions, ModuleOptions, StageMap};
use gl_shader::translator::compile_glsl;
use gl_shader::translator::stage_types::{ShaderStage, TranslateOptions};

fn module(decls: &str, body: &str) -> String {
    let src = format!("#version 460 core\nlayout(local_size_x = 64) in;\n{decls}\nvoid main() {{ uint i = gl_GlobalInvocationID.x; {body} }}\n");
    let cs = compile_glsl(&src, ShaderStage::Compute, &TranslateOptions::default());
    let cs = cs.stage.unwrap_or_else(|| panic!("compile failed: {}", cs.log));
    let mut stages = StageMap::default();
    stages.insert(ShaderStage::Compute, Rc::new(cs.clone()));
    let layout = link_program(&stages, &LinkOptions::default()).expect("link");
    build_stage_module(&layout, &Rc::new(cs), &ModuleOptions { group: 0, ..Default::default() }).expect("module").code
}

const COMMANDS: &str = "struct DrawCommand { uint count; uint instanceCount; uint firstIndex; uint baseVertex; uint baseInstance; };\n\
    layout(std430, binding = 0) buffer Commands { DrawCommand commands[]; };\n\
    layout(std430, binding = 1) writeonly buffer Lists { uint lists[]; };";

#[test]
fn atomic_add_on_a_field_of_an_array_of_structs() {
    let code = module(COMMANDS, "uint c = i % 3u; uint slot = atomicAdd(commands[c].instanceCount, 1u); lists[commands[c].baseInstance + slot] = i;");
    assert!(code.contains("atomicAdd("), "{code}");
    assert!(code.contains("atomic<u32>"), "{code}");
}

#[test]
fn atomic_add_on_a_field_of_a_struct_member() {
    let decls = "struct Counters { uint hits; int balance; };\nlayout(std430, binding = 0) buffer B { Counters c; float other; };";
    let code = module(decls, "atomicAdd(c.hits, 1u); atomicMin(c.balance, -1); other = 1.0;");
    assert!(code.contains("atomicAdd(") && code.contains("atomicMin("), "{code}");
    assert!(code.contains("atomic<i32>"), "{code}");
}
