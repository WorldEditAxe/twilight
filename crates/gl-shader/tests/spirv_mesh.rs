//! The SPIR-V frontend's translation of task and mesh shaders (`VK_EXT_mesh_shader`): compute shaders that write the outputs of a
//! workgroup to `_wmo[_wm_g]` and the launch of a task workgroup to `_wt_dim`. The modules are built by glslang from the GLSL of
//! `crates/vk-shader/tests/fixtures/plain.mesh` and `plain.task` (and, by spirv-as, from `quads.mesh.spvasm`).

use std::collections::HashMap;

use gl_shader::spirv::compile_spirv;
use gl_shader::translator::{MeshPrimitive, MeshStage, ShaderStage, SpirvEnv, TranslateOptions, TranslatedStage};

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

fn translate(bytes: &[u8], stage: MeshStage) -> TranslatedStage {
    let opts = TranslateOptions { spirv_env: SpirvEnv::Vulkan, mesh: Some(stage), ..Default::default() };
    let r = compile_spirv(&words(bytes), ShaderStage::Compute, "main", &HashMap::new(), &opts);
    assert!(r.ok, "{}", r.log);
    r.stage.expect("a translated stage")
}

#[test]
fn a_mesh_shader_is_a_compute_shader_that_writes_its_outputs_to_the_buffer_of_the_workgroup() {
    let st = translate(include_bytes!("fixtures/mesh_plain.mesh.spv"), MeshStage::Mesh);
    let info = st.mesh.as_ref().expect("the mesh interface");
    assert_eq!((info.stage, info.max_vertices, info.max_primitives, info.primitive), (MeshStage::Mesh, 4, 2, MeshPrimitive::Triangles));
    assert_eq!(st.workgroup_size, [8, 1, 1]);
    // The payload of the task shader is read from the table the task pass fills.
    assert_eq!(info.payload.as_ref().map(|p| p.bytes), Some(32));
    assert!(st.body.contains("_wmo[_wm_g]"), "{}", st.body);
    assert!(st.body.contains("_wt_pay[_wt_t]"), "{}", st.body);
    // Only the first invocation of the workgroup sets the counts of the outputs (the others would write different values).
    assert!(st.body.contains("if (_wm_lead) { _wm_cnt ="), "{}", st.body);
    assert!(st.body.contains("var<private> _wm_lead: bool;"), "{}", st.body);
}

#[test]
fn a_task_shader_stores_the_launch_of_its_first_invocation_and_keeps_its_payload_in_workgroup_memory() {
    let st = translate(include_bytes!("fixtures/mesh_plain.task.spv"), MeshStage::Task);
    let info = st.mesh.as_ref().expect("the task interface");
    assert!(info.stage == MeshStage::Task && info.emits);
    assert_eq!(st.workgroup_size, [2, 1, 1]);
    assert!(info.payload.as_ref().is_some_and(|p| p.bytes == 32));
    assert!(st.body.contains("if (_wm_lead) { _wt_dim ="), "{}", st.body);
}

#[test]
fn a_payload_with_atomic_words_is_handed_over_to_the_table_word_by_word() {
    // (Built from `crates/vk-shader/tests/fixtures/payload_atomic.task`: a structure of atomics cannot be assigned as a whole.)
    let st = translate(include_bytes!("fixtures/mesh_payload_atomic.task.spv"), MeshStage::Task);
    let info = st.mesh.as_ref().expect("the task interface");
    assert_eq!(info.payload.as_ref().and_then(|p| p.hand_over.as_deref()), Some("_wt_hand"));
    assert!(st.body.contains("fn _wt_hand(vk_i: u32) {"), "{}", st.body);
    assert!(st.body.contains("_wt_pay[vk_i]"), "{}", st.body);
    assert!(st.body.contains("atomicStore(&_wt_pay[vk_i]"), "{}", st.body);
}

#[test]
fn a_payload_without_atomics_is_assigned_to_the_table() {
    let st = translate(include_bytes!("fixtures/mesh_plain.task.spv"), MeshStage::Task);
    let info = st.mesh.as_ref().expect("the task interface");
    assert!(info.payload.as_ref().is_some_and(|p| p.hand_over.is_none()));
    assert!(!st.body.contains("_wt_hand"), "{}", st.body);
}

#[test]
fn a_payload_of_16_bit_components_is_an_array_of_words_in_the_task_shader_and_in_the_mesh_shader() {
    // (Built from `payload_f16.task` and `payload_f16.mesh`: the words are reached by offset, as 16-bit workgroup memory is.)
    let task = translate(include_bytes!("fixtures/mesh_payload_f16.task.spv"), MeshStage::Task);
    let mesh = translate(include_bytes!("fixtures/mesh_payload_f16.mesh.spv"), MeshStage::Mesh);
    let (t, m) = (task.mesh.as_ref().and_then(|i| i.payload.clone()).expect("a payload"), mesh.mesh.as_ref().and_then(|i| i.payload.clone()).expect("a payload"));
    assert_eq!((t.bytes, t.wgsl.as_str()), (m.bytes, m.wgsl.as_str()));
    assert_eq!((t.bytes, t.wgsl.as_str()), (12, "array<u32, 3>"));
    assert_eq!(t.hand_over.as_deref(), Some("_wt_hand"));
    assert!(task.body.contains("array<atomic<u32>, 3>"), "{}", task.body);
    assert!(task.body.contains("_wt_pay[vk_i][vk_k] = atomicLoad("), "{}", task.body);
    assert!(m.hand_over.is_none());
    assert!(mesh.body.contains("return _wt_pay[_wt_t][min(i, 2u)];"), "{}", mesh.body);
}

#[test]
fn a_quads_derivative_group_of_a_mesh_shader_exchanges_the_values_through_workgroup_memory() {
    let st = translate(include_bytes!("fixtures/mesh_quads.mesh.spv"), MeshStage::Mesh);
    assert_eq!(st.workgroup_size, [4, 4, 1]);
    assert!(st.body.contains("var<workgroup> _w_dsh: array<vec4<f32>, 16>;"), "{}", st.body);
    assert!(st.body.contains("workgroupBarrier();"), "{}", st.body);
}

#[test]
fn an_nv_mesh_shader_counts_its_primitives_in_a_variable_and_indexes_them_in_one_array() {
    let st = translate(include_bytes!("fixtures/mesh_nv.mesh.spv"), MeshStage::Mesh);
    let info = st.mesh.as_ref().expect("the mesh interface");
    assert!(info.nv);
    assert_eq!((info.max_vertices, info.max_primitives, info.primitive), (4, 2, MeshPrimitive::Triangles));
    assert_eq!(info.payload.as_ref().map(|p| p.bytes), Some(32));
    // (`gl_PrimitiveCountNV` is the primitive count of the workgroup; the built-ins of the extensions that are not offered are no outputs.)
    assert!(st.body.contains("_wm_cnt.y = 2u;"), "{}", st.body);
    assert!(st.body.contains("_wt_pay[_wt_t]"), "{}", st.body);
    assert!(info.builtins.iter().any(|b| b.builtin == gl_shader::spirv::spirv::BuiltIn::PrimitiveIndicesNV));
    assert!(info.builtins.iter().all(|b| b.builtin != gl_shader::spirv::spirv::BuiltIn::ViewportMaskNV));
}

#[test]
fn an_nv_task_shader_stores_gl_task_count_to_the_row_of_workgroups_it_launches() {
    let st = translate(include_bytes!("fixtures/mesh_nv.task.spv"), MeshStage::Task);
    let info = st.mesh.as_ref().expect("the task interface");
    assert!(info.nv && info.emits);
    assert!(info.payload.as_ref().is_some_and(|p| p.bytes == 32));
    assert!(st.body.contains("_wt_dim.x = 2u;"), "{}", st.body);
}

#[test]
fn a_mesh_module_is_refused_without_its_stage() {
    // (The entry point is a mesh one: translating it as a plain compute shader is a compile error, not a panic.)
    let opts = TranslateOptions { spirv_env: SpirvEnv::Vulkan, ..Default::default() };
    let r = compile_spirv(&words(include_bytes!("fixtures/mesh_plain.mesh.spv")), ShaderStage::Compute, "main", &HashMap::new(), &opts);
    assert!(!r.ok);
}
