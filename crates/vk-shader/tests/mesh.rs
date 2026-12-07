//! The passes `mesh_pass`, `task_pass` and `prefix_pass` generate for the glslang-built mesh and task fixtures.

mod common;

use std::collections::HashMap;

use vk_shader::{mesh_facts, mesh_params, mesh_pass, prefix_pass, task_facts, task_params, task_pass, IndexKind, MeshPassOptions, MeshPrim, PullPolygon, PullPrim, PulledConfig, PulledInput, Stage};

use common::{words, MeshFixture};

fn opts(count: bool) -> MeshPassOptions {
    MeshPassOptions { count }
}

#[test]
fn a_mesh_shader_declares_its_outputs_and_the_size_of_its_records() {
    let spec = HashMap::new();
    let f = MeshFixture::new("tri.mesh", None);
    let m = mesh_facts(&f.input(&spec).mesh).unwrap();
    assert_eq!((m.max_vertices, m.max_primitives, m.prim, m.workgroup_size), (3, 1, MeshPrim::Triangles, [4, 1, 1]));
    // The cached-record header (21 words), the color, the primitive's color, the primitive id, layer, viewport and shading rate; a
    // record for every corner of the primitive, as the shader outputs data of its primitives.
    assert_eq!(m.record_stride, 21 + 4 + 4 + 4);
    assert_eq!((m.records_per_group, m.indices_per_group), (3, 3));
    // The vertices share their records when the shader outputs nothing per primitive.
    let f = MeshFixture::new("plain.mesh", Some("plain.task"));
    let m = mesh_facts(&f.input(&spec).mesh).unwrap();
    assert_eq!((m.max_vertices, m.max_primitives, m.records_per_group, m.indices_per_group), (4, 2, 4, 6));
    assert_eq!(m.payload_bytes, 32);
    let t = task_facts(&f.input(&spec).task.unwrap()).unwrap();
    assert_eq!((t.workgroup_size, t.payload_bytes), ([2, 1, 1], 32));
}

#[test]
fn the_mesh_pass_runs_the_shader_and_turns_its_outputs_into_records_and_indices() {
    let spec = HashMap::new();
    let f = MeshFixture::new("plain.mesh", None);
    let p = mesh_pass(&f.input(&spec), false, &opts(false)).unwrap();
    // (The workgroup is one-dimensional: the adapter's limit on its depth is lower than the specification's.)
    assert!(p.wgsl.contains("@compute @workgroup_size(8)"), "{}", p.wgsl);
    assert!(p.wgsl.contains("let vk_lid = vec3<u32>(vk_lix % 8u, (vk_lix / 8u) % 1u, vk_lix / 8u);"), "{}", p.wgsl);
    assert!(p.wgsl.contains("fn vk_main("), "{}", p.wgsl);
    assert!(p.wgsl.contains("_wmo") && p.wgsl.contains("_wmr") && p.wgsl.contains("_wmi_st"), "{}", p.wgsl);
    // (The index list is after the records, in their buffer: no binding of its own.)
    assert!(p.wgsl.contains("_wmr[(_wmp.dead + 1u) * ") && !p.wgsl.contains("var<storage, read_write> _wmi"), "{}", p.wgsl);
    assert!(p.wgsl.contains("enable chromium_disable_uniformity_analysis"), "{}", p.wgsl);
    assert!(!p.wgsl.contains("_u._w_"), "{}", p.wgsl);
    assert!(!p.wgsl.contains("_wmc"), "{}", p.wgsl);
    // A mesh shader launched by task shaders finds its task workgroup in the table.
    let t = MeshFixture::new("plain.mesh", Some("plain.task"));
    let p = mesh_pass(&t.input(&spec), true, &opts(true)).unwrap();
    assert!(p.wgsl.contains("_wmt") && p.wgsl.contains("_wt_pay") && p.wgsl.contains("_wmc"), "{}", p.wgsl);
    // The counting variant adds the primitives of the workgroup once, from its first invocation.
    assert!(p.wgsl.contains("if (vk_lix == 0u && vk_np > 0u) { atomicAdd(&_wmc[0], vk_np); }"), "{}", p.wgsl);
    assert_eq!(p.extras.len(), 6);
}

#[test]
fn the_list_keeps_the_order_of_the_vertices_of_a_primitive() {
    let spec = HashMap::new();
    let f = MeshFixture::new("plain.mesh", None);
    let p = mesh_pass(&f.input(&spec), false, &opts(false)).unwrap();
    for k in 0..3 {
        assert!(p.wgsl.contains(&format!("_wmi_st(vk_ib + {k}u, vk_slot * 4u + vk_i{k});")), "{}", p.wgsl);
    }
}

#[test]
fn the_invocations_of_a_quads_derivative_group_are_numbered_quad_by_quad() {
    let spec = HashMap::new();
    let f = MeshFixture::new("quads.mesh", None);
    let p = mesh_pass(&f.input(&spec), false, &opts(false)).unwrap();
    // (The hardware's invocations are numbered so that a quad is 4 consecutive ones, in the order x + 2 * y; the shader's local id and
    // index are those of the quad's place in the 4 by 4 workgroup.)
    assert!(p.wgsl.contains("let vk_quad = vk_slice / 4u;"), "{}", p.wgsl);
    assert!(p.wgsl.contains("let vk_lid = vec3<u32>((vk_quad % 2u) * 2u + (vk_slice & 1u), (vk_quad / 2u) * 2u + ((vk_slice >> 1u) & 1u), vk_lix / 16u);"), "{}", p.wgsl);
    assert!(p.wgsl.contains("gl_LocalInvocationIndex = (vk_lid.z * 4u + vk_lid.y) * 4u + vk_lid.x;"), "{}", p.wgsl);
    // The derivatives are the shader's, exchanged through workgroup memory.
    assert!(p.wgsl.contains("var<workgroup> _w_dsh: array<vec4<f32>, 16>;"), "{}", p.wgsl);
    // The other workgroups keep the hardware's order.
    let f = MeshFixture::new("plain.mesh", None);
    let p = mesh_pass(&f.input(&spec), false, &opts(false)).unwrap();
    assert!(!p.wgsl.contains("vk_quad"), "{}", p.wgsl);
}

#[test]
fn the_task_pass_stores_what_the_task_workgroup_launches_and_hands_over() {
    let spec = HashMap::new();
    let f = MeshFixture::new("plain.mesh", Some("plain.task"));
    let p = task_pass(&f.input(&spec)).unwrap();
    assert!(p.wgsl.contains("@compute @workgroup_size(2)"), "{}", p.wgsl);
    assert!(p.wgsl.contains("_wtt[4u * vk_lin] = _wt_dim.x;"), "{}", p.wgsl);
    assert!(p.wgsl.contains("_wt_pay[vk_lin] ="), "{}", p.wgsl);
    assert!(prefix_pass().wgsl.contains("@compute @workgroup_size(1)"));
}

#[test]
fn the_task_pass_hands_a_payload_of_atomics_or_16_bit_components_over_through_a_function() {
    let spec = HashMap::new();
    // (A structure of atomics cannot be assigned: the function copies the words.)
    let f = MeshFixture::new("plain.mesh", Some("payload_atomic.task"));
    let p = task_pass(&f.input(&spec)).unwrap();
    assert!(p.wgsl.contains("_wt_hand(vk_lin);") && !p.wgsl.contains("_wt_pay[vk_lin] ="), "{}", p.wgsl);
    // (16-bit components are words in the table, one array of them per payload in both shaders.)
    let f = MeshFixture::new("payload_f16.mesh", Some("payload_f16.task"));
    let (t, m) = (task_pass(&f.input(&spec)).unwrap(), mesh_pass(&f.input(&spec), true, &opts(false)).unwrap());
    assert!(t.wgsl.contains("_wt_pay: array<array<u32, 3>>;") && t.wgsl.contains("_wt_hand(vk_lin);"), "{}", t.wgsl);
    assert!(m.wgsl.contains("_wt_pay: array<array<u32, 3>>;"), "{}", m.wgsl);
}

#[test]
fn an_nv_mesh_shader_outputs_all_its_vertices_and_the_primitives_its_count_says() {
    let spec = HashMap::new();
    let f = MeshFixture::new("nv.mesh", Some("nv.task"));
    let m = mesh_facts(&f.input(&spec).mesh).unwrap();
    assert_eq!((m.max_vertices, m.max_primitives, m.prim, m.payload_bytes), (4, 2, MeshPrim::Triangles, 32));
    // (The primitive's layer and its `perprimitiveNV` output are data of the primitives: a record for each corner.)
    assert_eq!((m.records_per_group, m.indices_per_group, m.writes_layer), (6, 6, true));
    let p = mesh_pass(&f.input(&spec), true, &opts(false)).unwrap();
    // No `SetMeshOutputsEXT`: every vertex of the declared maximum is output, and `gl_PrimitiveCountNV` is a variable of the workgroup.
    assert!(p.wgsl.contains("if (vk_lix == 0u) { _wm_cnt.x = 4u; }"), "{}", p.wgsl);
    assert!(p.wgsl.contains("_wm_cnt.y = 2u;"), "{}", p.wgsl);
    assert!(p.wgsl.contains("let vk_np = min(_wm_cnt.y, 2u);"), "{}", p.wgsl);
    // The indices of the primitives are one array: the corners of a primitive are in a row.
    for c in 0..3 {
        assert!(p.wgsl.contains(&format!("(vk_p * 3u + {c}u)")), "{}", p.wgsl);
    }
    // A launch by task shaders numbers the workgroups from 0; one without them from `firstTask`.
    assert!(p.wgsl.contains("(vk_l % vk_d.x + 0u, "), "{}", p.wgsl);
    let alone = MeshFixture::new("nv.mesh", None);
    let p = mesh_pass(&alone.input(&spec), false, &opts(false)).unwrap();
    assert!(p.wgsl.contains("(vk_l % vk_d.x + _wmp.base, "), "{}", p.wgsl);
}

#[test]
fn an_nv_task_shader_launches_a_row_of_workgroups_from_its_first_task() {
    let spec = HashMap::new();
    let f = MeshFixture::new("nv.mesh", Some("nv.task"));
    let t = task_facts(&f.input(&spec).task.unwrap()).unwrap();
    assert_eq!((t.workgroup_size, t.payload_bytes), ([2, 1, 1], 32));
    let p = task_pass(&f.input(&spec)).unwrap();
    // (`gl_TaskCountNV` is the x dimension of what the workgroup launches.)
    assert!(p.wgsl.contains("_wt_dim.x = 2u;"), "{}", p.wgsl);
    assert!(p.wgsl.contains("_wtt[4u * vk_lin + 1u] = 1u;") && p.wgsl.contains("_wtt[4u * vk_lin + 2u] = 1u;"), "{}", p.wgsl);
    assert!(p.wgsl.contains("(vk_l % _wtp.dims.x + _wtp.base, "), "{}", p.wgsl);
    // The parameters of the passes carry the number of the first workgroup.
    let words = |b: Vec<u8>| b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>();
    assert_eq!(words(task_params([7, 1, 1], 3, 0, 7)), [7, 1, 1, 0, 7, 3, 0, 0]);
    assert_eq!(words(mesh_params([7, 1, 1], 3, 0, 7, 0, 21)), [7, 1, 1, 0, 7, 0, 21, 3]);
}

#[test]
fn the_pulled_stage_reads_the_records_of_a_mesh_shader_through_its_list() {
    let spec = HashMap::new();
    let f = MeshFixture::new("lines.mesh", None);
    let m = mesh_facts(&f.input(&spec).mesh).unwrap();
    assert_eq!(m.prim, MeshPrim::Lines);
    assert!(m.writes_layer);
    let cfg = PulledConfig {
        prim: PullPrim::Lines,
        polygon: PullPolygon::Fill,
        index: IndexKind::U32,
        provoking_last: false,
        unrotate_list: false,
        face: None,
        attribs: Vec::new(),
        slots: 0,
        cache: true,
        cull: false,
        large_points: false,
        wide_lines: false,
        line_style: Default::default(),
        stipple: false,
        adjacency: false,
        conservative: false,
    };
    let input = f.input(&spec);
    let p = vk_shader::pulled_module(&PulledInput { stage: Stage::Mesh, vs: input.mesh, map: &f.mesh_map, extra_group: 1 }, &cfg).unwrap();
    // The layer of the primitive moves the primitives of the other layers out of the clip volume.
    assert!(p.wgsl.contains("_wgl"), "{}", p.wgsl);
    let _ = words("lines.mesh");
}
