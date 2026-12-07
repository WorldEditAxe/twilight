//! Shared by the tests and the `dump` example: the fixtures, and the placement of descriptors the engine makes.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;

use vk_shader::{
    analyze, AttribFormat, BindingEntry, BindingMap, IndexKind, PassModule, PullPolygon, PullPrim, PulledConfig, PulledInput, ResourceKind, ShaderInfo, Stage,
    GeometryInput, GeometryModules, StageRef, TessGeometryInput, TessGeometryModules, TessInput, TessModules, VertexAttrib, VK_ARENA_BINDING, VK_STATE_BINDING,
};

pub fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

pub fn read_words(path: &std::path::Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The words of `tests/fixtures/<name>.spv`.
pub fn words(name: &str) -> Vec<u32> {
    read_words(&fixture_path(&format!("{name}.spv")))
}

pub fn stage_of(name: &str) -> Stage {
    match name.rsplit('.').next().unwrap_or("") {
        "vert" => Stage::Vertex,
        "frag" => Stage::Fragment,
        "tesc" => Stage::TessControl,
        "tese" => Stage::TessEval,
        "geom" => Stage::Geometry,
        "mesh" => Stage::Mesh,
        "task" => Stage::Task,
        _ => Stage::Compute,
    }
}

/// Places `info`'s descriptors like the engine's `build_groups`: a WebGPU group per set, one slot per descriptor (two
/// for a combined image sampler), the state buffer in the first set's group.
pub fn binding_map(info: &ShaderInfo) -> BindingMap {
    let mut next: HashMap<u32, u32> = HashMap::new();
    let state_group = info.resources.first().map_or(0, |r| r.set);
    let mut map = BindingMap { entries: Vec::new(), pairs: Vec::new(), vk_state: Some((state_group, VK_STATE_BINDING)), flip_y: info.stage == Stage::Vertex, state_records: 0, output_interpolation: Vec::new(), input_components: Vec::new(), clip_distance_varying: None, cull_distance_varying: None, primitive_id_varying: None, barycentric: None, point_coord_varying: None, line_varying: None, per_sample: false, alpha_to_coverage: false, alpha_to_one: false, coverage_in_shader: false, target_components: Vec::new(), scaled_targets: Vec::new(), output_slots: None, dropped_outputs: Vec::new(),
        drop_frag_depth: false, robust: Default::default(), bda: info.bda.then_some((state_group, VK_ARENA_BINDING)), bda_writable: info.bda_writes, abort: info.abort.then_some((state_group, vk_shader::VK_ABORT_BINDING)), locks: info.locks.then_some((state_group, vk_shader::VK_LOCKS_BINDING)), lock_by_address: info.lock_space.is_some(), ..Default::default() };
    for r in &info.resources {
        for element in 0..r.count {
            let slot = *next.entry(r.set).or_insert(0);
            let combined = matches!(r.kind, ResourceKind::CombinedImageSampler(_));
            let writable = matches!(r.kind, ResourceKind::StorageBuffer { writable: true, .. } | ResourceKind::Tensor { writable: true });
            let sampled = matches!(r.kind, ResourceKind::CombinedImageSampler(_) | ResourceKind::SampledImage(_));
            // (A multisampled storage image has a record too: its size and sample count.)
            let sampled = sampled || matches!(&r.kind, ResourceKind::StorageImage(f, _) if f.multisampled);
            // (A tensor's record holds its sizes and strides.)
            let sampled = sampled || matches!(r.kind, ResourceKind::Tensor { .. });
            let state = sampled.then(|| {
                map.state_records += 1;
                map.state_records - 1
            });
            map.entries.push(BindingEntry {
                set: r.set,
                binding: r.binding,
                element,
                group: r.set,
                resource: slot,
                sampler: combined.then_some(slot + 1),
                read_only: !writable,
                access: None,
                state,
                ycbcr: None,
                faces: None,
                residency: None,
                windows: 0,
            });
            next.insert(r.set, slot + if combined { 2 } else { 1 });
        }
    }
    // The copies of the attachments a fragment shader reads as tile images, after the descriptors' textures.
    let mut slot = next.get(&state_group).copied().unwrap_or(0);
    for r in &info.tile.reads {
        let kind = match r.target {
            vk_shader::TileTarget::Depth => vk_shader::SampleKind::Depth,
            vk_shader::TileTarget::Stencil => vk_shader::SampleKind::Uint,
            _ => r.kind,
        };
        map.dst.tile.push(vk_shader::TileTexture { target: r.target, texture: (state_group, slot), kind });
        slot += 1;
    }
    map
}

/// [`binding_map`] for a pipeline that pools its tensors (`Robust::pooled_tensors`): all the tensors have the slot of the first and the
/// pool is read-only unless one is written; each has two state records (its shape's, then the word of the pool its bytes start at).
pub fn pooled_tensor_binding_map(info: &ShaderInfo) -> BindingMap {
    let mut map = binding_map(info);
    let written = info.resources.iter().any(|r| matches!(r.kind, ResourceKind::Tensor { writable: true }));
    let (mut pool, mut records) = (None, 0);
    for e in map.entries.iter_mut() {
        if !info.resources.iter().any(|r| r.set == e.set && r.binding == e.binding && matches!(r.kind, ResourceKind::Tensor { .. })) {
            continue;
        }
        e.resource = *pool.get_or_insert(e.resource);
        e.read_only = !written;
        e.state = Some(records);
        records += 2;
    }
    map.state_records = records;
    map.robust.pooled_tensors = true;
    map
}

/// The words of a compute module with `tensors` rank-1 tensors of `uint` in set 0 (binding `t` for the tensor `t`), the last `written` of them
/// written, and a storage buffer of `uint` at binding `tensors`. The invocation `g` reads the element `g` of each tensor that is not written,
/// sums them weighted by their numbers plus one, writes the sum plus `w` to the element `g` of the `w`th tensor that is written, and the sum
/// to the element `g` of the buffer. (The entry point is `main`; the work group is 16 invocations.)
pub fn tensors_module(tensors: u32, written: u32) -> Vec<u32> {
    assert!(tensors > written && written <= tensors);
    let reads = tensors - written;
    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![((operands.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(operands);
        v
    }
    fn string(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    let mut next = 0u32;
    let mut id = || {
        next += 1;
        next
    };
    let (main, void, function, uint, v3, ptr_v3, ptr_in, array1, tensor_ty, ptr_tensor, runtime, block, ptr_block, ptr_word) =
        (id(), id(), id(), id(), id(), id(), id(), id(), id(), id(), id(), id(), id(), id());
    let (gid, buffer, label, gp, g, coord, bp) = (id(), id(), id(), id(), id(), id(), id());
    let numbers: Vec<u32> = (0..=tensors).map(|_| id()).collect();
    let vars: Vec<u32> = (0..tensors).map(|_| id()).collect();
    let mut code: Vec<u32> = Vec::new();
    let mut sum = 0;
    for t in 0..reads as usize {
        let (loaded, read, weighted) = (id(), id(), id());
        code.extend(inst(61, &[tensor_ty, loaded, vars[t]]));
        code.extend(inst(4164, &[uint, read, loaded, coord]));
        code.extend(inst(132, &[uint, weighted, read, numbers[t + 1]]));
        if sum == 0 {
            sum = weighted;
        } else {
            let added = id();
            code.extend(inst(128, &[uint, added, sum, weighted]));
            sum = added;
        }
    }
    for w in 0..written as usize {
        let (loaded, value) = (id(), id());
        code.extend(inst(61, &[tensor_ty, loaded, vars[reads as usize + w]]));
        code.extend(inst(128, &[uint, value, sum, numbers[w]]));
        code.extend(inst(4165, &[loaded, coord, value]));
    }
    let mut out: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, next + 1, 0];
    out.extend(inst(17, &[1]));
    out.extend(inst(17, &[0x104e]));
    out.extend(inst(10, &string("SPV_ARM_tensors")));
    out.extend(inst(14, &[0, 1]));
    let mut entry = vec![5, main];
    entry.extend(string("main"));
    entry.extend(&vars);
    entry.extend([gid, buffer]);
    out.extend(inst(15, &entry));
    out.extend(inst(16, &[main, 17, 16, 1, 1]));
    for (t, &v) in vars.iter().enumerate() {
        let mut name = vec![v];
        name.extend(string(&format!("t{t}")));
        out.extend(inst(5, &name));
    }
    let mut name = vec![buffer];
    name.extend(string("data"));
    out.extend(inst(5, &name));
    out.extend(inst(71, &[gid, 11, 28]));
    for (t, &v) in vars.iter().enumerate() {
        out.extend(inst(71, &[v, 34, 0]));
        out.extend(inst(71, &[v, 33, t as u32]));
    }
    out.extend(inst(71, &[buffer, 34, 0]));
    out.extend(inst(71, &[buffer, 33, tensors]));
    out.extend(inst(71, &[runtime, 6, 4]));
    out.extend(inst(71, &[block, 2]));
    out.extend(inst(72, &[block, 0, 35, 0]));
    out.extend(inst(19, &[void]));
    out.extend(inst(33, &[function, void]));
    out.extend(inst(21, &[uint, 32, 0]));
    for (value, &n) in numbers.iter().enumerate() {
        out.extend(inst(43, &[uint, n, value as u32]));
    }
    out.extend(inst(28, &[array1, uint, numbers[1]]));
    out.extend(inst(4163, &[tensor_ty, uint, numbers[1]]));
    out.extend(inst(32, &[ptr_tensor, 0, tensor_ty]));
    out.extend(inst(23, &[v3, uint, 3]));
    out.extend(inst(32, &[ptr_v3, 1, v3]));
    out.extend(inst(32, &[ptr_in, 1, uint]));
    out.extend(inst(29, &[runtime, uint]));
    out.extend(inst(30, &[block, runtime]));
    out.extend(inst(32, &[ptr_block, 12, block]));
    out.extend(inst(32, &[ptr_word, 12, uint]));
    for &v in &vars {
        out.extend(inst(59, &[ptr_tensor, v, 0]));
    }
    out.extend(inst(59, &[ptr_v3, gid, 1]));
    out.extend(inst(59, &[ptr_block, buffer, 12]));
    out.extend(inst(54, &[void, main, 0, function]));
    out.extend(inst(248, &[label]));
    out.extend(inst(65, &[ptr_in, gp, gid, numbers[0]]));
    out.extend(inst(61, &[uint, g, gp]));
    out.extend(inst(80, &[array1, coord, g]));
    out.extend(code);
    out.extend(inst(65, &[ptr_word, bp, buffer, numbers[0], g]));
    out.extend(inst(62, &[bp, sum]));
    out.extend(inst(253, &[]));
    out.extend(inst(56, &[]));
    out
}

/// The WGSL `vk_shader::generate` makes for a fixture, with the descriptors placed by [`binding_map`].
pub fn wgsl(name: &str) -> String {
    let (w, stage) = (words(name), stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap_or_else(|e| panic!("analyze {name}: {e}"));
    vk_shader::generate(&w, "main", stage, &HashMap::new(), &binding_map(&info)).unwrap_or_else(|e| panic!("generate {name}: {e}")).wgsl
}

pub const FIXTURES: &[&str] = &[
    "image_write_vec5.comp",
    "mx_unpack_fp4_scalar.comp",
    "mx_unpack_fp4_long.comp",
    "mx_unpack_fp6_vec4.comp",
    "mx_unpack_fp6_long.comp",
    "mx_extract_fp4_long.comp",
    "float8_saturate_long.comp",
    "float_to_int_range.comp",
    "empty_struct_copy.comp",
    "empty_struct_function.comp",
    "texture_proj_1d_compute.comp",
    "texture_mirror_offset.frag",
    "spec_uconvert_negative.comp",
    "quantize_f16.comp",
    "undef_opaque.comp",
    "inf_operand.comp",
    "const_eval_hidden.comp",
    "loop_without_exit.comp",
    "vector_dynamic_store.comp",
    "nested_loops_constant_bounds.comp",
    "mul_extended_long.comp",
    "spec_narrow_ops.comp",
    "barrier_branches.comp",
    "barrier_diverged.comp",
    "private_pointer_variable.comp",
    "nonsemantic_after_return.comp",
    "no_contraction.comp",
    "workgroup_bad_stride.comp",
    "dot_acc_sat_narrow.comp",
    "mul_extended_narrow.comp",
    "amd_trinary_f64.comp",
    "image_write_vec5_u64.comp",
    "tensor.comp",
    "tensor_ops.comp",
    "push_constant_banks.comp",
    "double_to_half_rtz.comp",
    "heap_buffer.comp",
    "heap_array.comp",
    "heap_texel_buffer.comp",
    "heap_texel_atomic.comp",
    "heap_sampler.comp",
    "heap_call_binding.comp",
    "heap_array_length.comp",
    "heap_call_buffer.comp",
    "sampler_array_int.comp",
    "heap_dynamic_image.comp",
    "heap_msaa_read.comp",
    "heap_msaa_glsl.comp",
    "msaa_storage.comp",
    "msaa_storage_buffered.comp",
    "msaa_storage_atomic.comp",
    "ocp_microscaling.comp",
    "raw_access_chain.comp",
    "atomic_f16_vector.comp",
    "atomic_f16_vector_image.comp",
    "atomic_f16_vector_image2.comp",
    "atomic_float_add_helper.frag",
    "helper_after_demote.frag",
    "atomic_minmax_order.comp",
    "image_read_u64_noformat.comp",
    "fragment_density.frag",
    "pair_arrays.comp",
    "constant_data.comp",
    "constant_data_i64.comp",
    "long_array.comp",
    "tile_image.frag",
    "sample_mask_in.frag",
    "post_depth_coverage.frag",
    "long_array_u32.comp",
    "long_array_i64.comp",
    "abort_const.comp",
    "abort_call.comp",
    "atomic_int64.comp",
    "atomic_int64_raw.comp",
    "atomic_int64_raw2.comp",
    "atomic_int64_bda.comp",
    "atomic_int64_mixed.comp",
    "atomic_int64_image.comp",
    "atomic_int64_image_array.comp",
    "image_array_param.comp",
    "image_atomic_array.comp",
    "image_atomic_array_u64.comp",
    "atomic_float16.comp",
    "vendor_amd_nv.comp",
    "amd_shader.comp",
    "amd_fragment_mask.frag",
    "ms_query.frag",
    "cube_shadow_grad.frag",
    "shadow_2d.frag",
    "shadow_lod0.frag",
    "early.frag",
    "early_late.frag",
    "depth_fetch.frag",
    "amd_gather_lod.frag",
    "long_vector.comp",
    "long_vector_ext.comp",
    "long_vector_uniform.comp",
    "long_vector_vote.frag",
    "narrow_const_wrap.comp",
    "reflect_scalar.comp",
    "interpolate_indexed.frag",
    "view_index.frag",
    "fragment_rate.vert",
    "fragment_rate.frag",
    "push_ubo.vert",
    "matrix.vert",
    "mixed_samplers.frag",
    "compare.frag",
    "lookups.frag",
    "subpass.frag",
    "dual.frag",
    "array.frag",
    "interp.frag",
    "legal_mismatch.vert",
    "legal_mismatch.frag",
    "component_block.frag",
    "storage.comp",
    "texel.comp",
    "texel_combined.frag",
    "scalar.comp",
    "narrow.comp",
    "vptr.comp",
    "wgptr.comp",
    "i64vec.comp",
    "bda.comp",
    "copy_struct.comp",
    "formatless.comp",
    "float_atomics.comp",
    "shared_atomic_struct.comp",
    "coopmat.comp",
    "coopmat_nv.comp",
    "coopvec.comp",
    "coopvec_int.comp",
    "float8.comp",
    "fences.comp",
    "fence_after_exit.comp",
    "qcom_box.frag",
    "qcom_weighted.frag",
    "qcom_weighted_separable.frag",
    "qcom_match.frag",
    "qcom_match2.frag",
    "qcom_exec.comp",
    "const_index_out_of_range.comp",
    "workgroup_null_init.comp",
];

const GL_FLOAT: u32 = 0x1406;

fn tess_map_of(name: &str, flip: bool) -> BindingMap {
    let info = analyze(&words(name), "main", stage_of(name)).unwrap();
    let mut m = binding_map(&info);
    m.flip_y = flip;
    m
}

/// The modules for `vs`, `tcs` and `tes` fixtures with a float vec4 attribute per input location.
pub fn modules(vs: &str, tcs: &str, tes: &str) -> TessModules {
    let (vw, cw, ew) = (words(vs), words(tcs), words(tes));
    let spec = HashMap::new();
    let info = analyze(&vw, "main", vk_shader::Stage::Vertex).unwrap();
    let attribs: Vec<VertexAttrib> = info
        .inputs
        .iter()
        .enumerate()
        .map(|(i, v)| VertexAttrib { location: v.location, slot: i as u32, format: AttribFormat { gl_type: GL_FLOAT, size: v.components, normalized: false, integer: false } })
        .collect();
    let (vm, cm, em) = (tess_map_of(vs, false), tess_map_of(tcs, false), tess_map_of(tes, true));
    vk_shader::tess_modules(&TessInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        tcs: StageRef { words: &cw, entry: "main", spec: &spec, robust: Default::default() },
        tes: StageRef { words: &ew, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        tcs_map: &cm,
        tes_map: &em,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    })
    .unwrap_or_else(|e| panic!("{vs} {tcs} {tes}: {e}"))
}


/// The configuration of a pulled draw of the vertex fixture `vs` with a float attribute per input location, one vertex
/// buffer slot each.
pub fn pulled_config(vs: &str, prim: PullPrim, polygon: PullPolygon, index: IndexKind) -> PulledConfig {
    let info = analyze(&words(vs), "main", Stage::Vertex).unwrap();
    let attribs: Vec<VertexAttrib> = info
        .inputs
        .iter()
        .enumerate()
        .map(|(i, v)| VertexAttrib { location: v.location, slot: i as u32, format: AttribFormat { gl_type: GL_FLOAT, size: v.components, normalized: false, integer: false } })
        .collect();
    let slots = attribs.len() as u32;
    PulledConfig { prim, polygon, index, provoking_last: false, unrotate_list: false, face: None, attribs, slots, cache: false, cull: false, large_points: false, wide_lines: false, line_style: Default::default(), stipple: false, adjacency: false, conservative: false }
}

/// The pulled vertex module of the vertex fixture `vs` for `cfg`.
pub fn pulled(vs: &str, cfg: &PulledConfig) -> PassModule {
    let (w, spec) = (words(vs), HashMap::new());
    let map = tess_map_of(vs, true);
    vk_shader::pulled_module(&PulledInput { stage: Stage::Vertex, vs: StageRef { words: &w, entry: "main", spec: &spec, robust: Default::default() }, map: &map, extra_group: 1 }, cfg)
        .unwrap_or_else(|e| panic!("{vs} {cfg:?}: {e}"))
}

/// [`pulled`] for a draw rasterized conservatively: the varyings that carry the offsets to the primitive's vertices are at location 6.
pub fn pulled_conservative(vs: &str, cfg: &PulledConfig) -> PassModule {
    let (w, spec) = (words(vs), HashMap::new());
    let mut map = tess_map_of(vs, true);
    map.conservative = Some(6);
    vk_shader::pulled_module(&PulledInput { stage: Stage::Vertex, vs: StageRef { words: &w, entry: "main", spec: &spec, robust: Default::default() }, map: &map, extra_group: 1 }, cfg)
        .unwrap_or_else(|e| panic!("{vs} {cfg:?}: {e}"))
}

/// The WGSL of the fragment fixture `name` in a pipeline whose draws can be rasterized conservatively.
pub fn wgsl_conservative(name: &str) -> String {
    let (w, stage) = (words(name), stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap_or_else(|e| panic!("analyze {name}: {e}"));
    let mut map = binding_map(&info);
    map.conservative = Some(6);
    vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap_or_else(|e| panic!("generate {name}: {e}")).wgsl
}

/// [`pulled`] with the vertex attributes read robustly.
pub fn pulled_robust(vs: &str, cfg: &PulledConfig) -> PassModule {
    let (w, spec) = (words(vs), HashMap::new());
    let mut map = tess_map_of(vs, true);
    map.robust.vertex = true;
    vk_shader::pulled_module(&PulledInput { stage: Stage::Vertex, vs: StageRef { words: &w, entry: "main", spec: &spec, robust: map.robust }, map: &map, extra_group: 1 }, cfg)
        .unwrap_or_else(|e| panic!("{vs} {cfg:?}: {e}"))
}

/// The words and descriptor placement of a mesh fixture and, if there is one, the task fixture of its pipeline.
pub struct MeshFixture {
    pub mesh: Vec<u32>,
    pub task: Option<Vec<u32>>,
    pub mesh_map: BindingMap,
    pub task_map: Option<BindingMap>,
}

impl MeshFixture {
    pub fn new(mesh: &str, task: Option<&str>) -> MeshFixture {
        MeshFixture { mesh: words(mesh), task: task.map(words), mesh_map: tess_map_of(mesh, true), task_map: task.map(|t| tess_map_of(t, false)) }
    }

    /// The input of the generators (`spec` must outlive it).
    pub fn input<'a>(&'a self, spec: &'a HashMap<u32, Vec<u8>>) -> vk_shader::MeshInput<'a> {
        vk_shader::MeshInput {
            mesh: StageRef { words: &self.mesh, entry: "main", spec, robust: Default::default() },
            task: self.task.as_ref().map(|w| StageRef { words: w, entry: "main", spec, robust: Default::default() }),
            mesh_map: &self.mesh_map,
            task_map: self.task_map.as_ref(),
            extra_group: 1,
        }
    }
}

/// Every pass of the draws of a `mesh` fixture (launched by `task` when there is one), by name.
pub fn mesh_passes(mesh: &str, task: Option<&str>) -> Vec<(String, PassModule)> {
    let (f, spec) = (MeshFixture::new(mesh, task), HashMap::new());
    let input = f.input(&spec);
    let mut passes = Vec::new();
    for count in [false, true] {
        let name = format!("mesh (count {count})");
        passes.push((name, vk_shader::mesh_pass(&input, task.is_some(), &vk_shader::MeshPassOptions { count }).unwrap_or_else(|e| panic!("{mesh}: {e}"))));
    }
    if task.is_some() {
        passes.push(("task".to_string(), vk_shader::task_pass(&input).unwrap_or_else(|e| panic!("{task:?}: {e}"))));
        passes.push(("prefix".to_string(), vk_shader::prefix_pass()));
    }
    passes
}

/// The vertex cache passes and sizes for the `vs` and `gs` fixtures with a float attribute per input location.
pub fn geometry(vs: &str, gs: &str) -> (GeometryModules, Vec<u32>, Vec<u32>, Vec<VertexAttrib>, BindingMap, BindingMap) {
    let (vw, gw) = (words(vs), words(gs));
    let spec = HashMap::new();
    let info = analyze(&vw, "main", Stage::Vertex).unwrap();
    let attribs: Vec<VertexAttrib> = info
        .inputs
        .iter()
        .enumerate()
        .map(|(i, v)| VertexAttrib { location: v.location, slot: i as u32, format: AttribFormat { gl_type: GL_FLOAT, size: v.components, normalized: false, integer: false } })
        .collect();
    let (vm, gm) = (tess_map_of(vs, false), tess_map_of(gs, true));
    let m = vk_shader::geometry_modules(&GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    })
    .unwrap_or_else(|e| panic!("{vs} {gs}: {e}"));
    (m, vw, gw, attribs, vm, gm)
}

/// The passes for the `tcs`, `tes` and `gs` fixtures of a pipeline with tessellation and a geometry shader (`gs` after the
/// evaluation shader; `pass` is `Some(provoking_first)` for the geometry pass too).
pub fn tess_geometry(tcs: &str, tes: &str, gs: &str) -> (TessGeometryModules, vk_shader::PassModule) {
    let (cw, ew, gw) = (words(tcs), words(tes), words(gs));
    let spec = HashMap::new();
    let (em, gm) = (tess_map_of(tes, false), tess_map_of(gs, true));
    let input = TessGeometryInput {
        tcs: StageRef { words: &cw, entry: "main", spec: &spec, robust: Default::default() },
        tes: StageRef { words: &ew, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        tes_map: &em,
        gs_map: &gm,
        extra_group: 1,
    };
    let m = vk_shader::tess_geometry_modules(&input).unwrap_or_else(|e| panic!("{tcs} {tes} {gs}: {e}"));
    let pass = vk_shader::tess_geometry_pass(&input, false, false).unwrap_or_else(|e| panic!("{tcs} {tes} {gs} pass: {e}"));
    (m, pass)
}
