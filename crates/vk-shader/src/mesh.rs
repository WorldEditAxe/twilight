//! Task and mesh shaders (`VK_EXT_mesh_shader`), built on the SPIR-V frontend of `gl-shader` (see
//! `gl_shader::spirv::frontend::mesh`) the way OpenGL's `GL_EXT_mesh_shader` emulation is.
//!
//! WebGPU has neither stage. A draw runs as passes that share buffers:
//!
//! 1. the *task pass* (with a task shader): the task shader as a compute pass, a workgroup for each task workgroup of the draw.
//!    It writes the number of mesh workgroups each one launched to the table of tasks, and the payload it handed over;
//! 2. the *prefix pass* ([`prefix_pass`]): one invocation that turns the counts into the first mesh workgroup of each task
//!    workgroup (prefix sums) and the total, which the host reads back to size the next pass;
//! 3. the *mesh pass*: the mesh shader as a compute pass, a workgroup for each mesh workgroup of a batch of them (task
//!    workgroups are found from the table, by the first mesh workgroup of each). The outputs of the shader are arrays in a
//!    storage buffer (`_wmo`); after the shader the workgroup turns them into vertex records (the layout of a vertex shader's
//!    cached record: position, point size, clip and cull distances, then the outputs, then the primitive id, the layer, the
//!    viewport index and the primitive shading rate) and an index list, after the records in their buffer (lists of triangles,
//!    lines or points; the slot of a primitive that is not there, or was culled, holds the index of a record with a NaN position,
//!    which draws nothing);
//! 4. the draw: a pulled vertex stage that reads the records through the index list (see [`crate::PulledConfig`]).
//!
//! When the shader outputs data of its primitives (outputs decorated `PerPrimitiveEXT`, the primitive id, the layer, the viewport
//! index or the shading rate) every corner of a primitive is a record of its own, with the data of its vertex and of its
//! primitive; otherwise the primitives share the records of the vertices they index.

use std::fmt::Write as _;

use gl_shader::linker::geometry::word_writes;
use gl_shader::linker::GsRecordLayout;
use gl_shader::spirv::spirv::BuiltIn;
use gl_shader::translator::base_types::DerivativeGroup;
use gl_shader::translator::stage_types::{MeshBuiltinOut, MeshInfo, MeshPrimitive, MeshStage};
use gl_shader::translator::TranslatedStage;
use gl_shader::types::GType;

use crate::geometry::record_layout;
use crate::memo::{module_hash, Memo, ModuleKey, SMALL_INPUTS};
use crate::prerast::{extra, finish, ExtraBinding, ExtraType, PassModule, StageRef};
use crate::{BindingMap, ShaderError, Stage, ENTRY_POINT};

/// The most workgroups a task or mesh shader launches in one dimension, and in all (`maxMeshWorkGroupCount`,
/// `maxMeshWorkGroupTotalCount`); what a task workgroup asks for beyond them is cut.
pub const MESH_GROUP_COUNT: u32 = 65535;
pub const MESH_GROUP_TOTAL: u32 = 4_194_304;

/// The primitives a mesh shader outputs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MeshPrim {
    Points,
    Lines,
    Triangles,
}

impl MeshPrim {
    /// Vertices of a primitive.
    pub fn vertices(self) -> u32 {
        match self {
            MeshPrim::Points => 1,
            MeshPrim::Lines => 2,
            MeshPrim::Triangles => 3,
        }
    }
}

/// What a mesh shader declares, and the sizes the engine needs to allocate and fill the buffers of its passes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MeshFacts {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub prim: MeshPrim,
    pub workgroup_size: [u32; 3],
    /// Bytes of the outputs of one workgroup (an element of `_wmo`).
    pub out_bytes: u32,
    /// Words of a record.
    pub record_stride: u32,
    /// Records, and index list entries, a workgroup has room for.
    pub records_per_group: u32,
    pub indices_per_group: u32,
    /// Bytes of an element of the table of payloads the shader reads (0: it reads none).
    pub payload_bytes: u32,
    /// Bytes of the workgroup memory of a workgroup in the buffer at [`extra::MESH_SHARED`] (0: it has none there).
    pub shared_bytes: u32,
    /// The shader outputs the layer, the viewport index, the primitive id or the shading rate of its primitives.
    pub writes_layer: bool,
    pub writes_viewport: bool,
    /// The shader reads `gl_DrawID`, `gl_ViewIndex`.
    pub uses_draw_id: bool,
}

impl MeshFacts {
    /// Invocations of a workgroup.
    pub fn invocations(&self) -> u32 {
        self.workgroup_size.iter().product()
    }
}

/// What a task shader declares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TaskFacts {
    pub workgroup_size: [u32; 3],
    /// Bytes of an element of the table of payloads (0: the shader hands over none).
    pub payload_bytes: u32,
    /// Bytes of the workgroup memory of a workgroup in the buffer at [`extra::TASK_SHARED`] (0: it has none there).
    pub shared_bytes: u32,
}

impl TaskFacts {
    pub fn invocations(&self) -> u32 {
        self.workgroup_size.iter().product()
    }
}

/// The stages of a mesh pipeline as the generators take them.
pub struct MeshInput<'a> {
    pub mesh: StageRef<'a>,
    pub task: Option<StageRef<'a>>,
    /// The descriptor placement of each stage (`flip_y` is for the stage the draw reads, the mesh stage).
    pub mesh_map: &'a BindingMap,
    pub task_map: Option<&'a BindingMap>,
    /// The WebGPU group of the extra bindings.
    pub extra_group: u32,
}

/// What a mesh pass is made for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MeshPassOptions {
    /// The pass counts the primitives the workgroups output (culled ones too) in the buffer at [`extra::MESH_COUNT`], for
    /// `MESH_PRIMITIVES_GENERATED_EXT`.
    pub count: bool,
}

fn prim_of(p: MeshPrimitive) -> MeshPrim {
    match p {
        MeshPrimitive::Points => MeshPrim::Points,
        MeshPrimitive::Lines => MeshPrim::Lines,
        MeshPrimitive::Triangles => MeshPrim::Triangles,
    }
}

fn mesh_info(st: &TranslatedStage, stage: MeshStage) -> Result<&MeshInfo, ShaderError> {
    st.mesh.as_ref().filter(|m| m.stage == stage).ok_or_else(|| ShaderError::new(if stage == MeshStage::Mesh { "not a mesh shader" } else { "not a task shader" }))
}

fn local_size(st: &TranslatedStage) -> [u32; 3] {
    [st.workgroup_size[0].max(1) as u32, st.workgroup_size[1].max(1) as u32, st.workgroup_size[2].max(1) as u32]
}

/// Whether a record is made for every corner of a primitive (the shader outputs data of its primitives).
fn corner_records(st: &TranslatedStage, info: &MeshInfo) -> bool {
    st.outputs.iter().any(|o| o.borrow().patch)
        || info.builtins.iter().any(|b| b.per_primitive && matches!(b.builtin, BuiltIn::PrimitiveId | BuiltIn::Layer | BuiltIn::ViewportIndex | BuiltIn::PrimitiveShadingRateKHR))
}

fn mesh_facts_of(st: &TranslatedStage) -> Result<MeshFacts, ShaderError> {
    let info = mesh_info(st, MeshStage::Mesh)?;
    let record = record_layout(st);
    let prim = prim_of(info.primitive);
    let (max_vertices, max_primitives) = (info.max_vertices.max(0) as u32, info.max_primitives.max(0) as u32);
    let indices = max_primitives * prim.vertices();
    Ok(MeshFacts {
        max_vertices,
        max_primitives,
        prim,
        workgroup_size: local_size(st),
        out_bytes: info.out_bytes.max(4) as u32,
        record_stride: record.stride as u32,
        records_per_group: if corner_records(st, info) { indices } else { max_vertices },
        indices_per_group: indices,
        payload_bytes: info.payload.as_ref().map_or(0, |p| p.bytes as u32),
        shared_bytes: st.shared_bytes,
        writes_layer: st.builtin_outputs.contains("gl_Layer"),
        writes_viewport: st.builtin_outputs.contains("gl_ViewportIndex"),
        uses_draw_id: st.builtin_inputs.contains("gl_DrawID"),
    })
}

static MESH_FACTS: Memo<ModuleKey, MeshFacts> = Memo::new();
static TASK_FACTS: Memo<ModuleKey, TaskFacts> = Memo::new();

/// What the mesh shader of `mesh` declares.
pub fn mesh_facts(mesh: &StageRef) -> Result<MeshFacts, ShaderError> {
    let key = ModuleKey::of(mesh);
    MESH_FACTS.get_or_make(module_hash(&key, ()), key.clone(), key.bytes(), |_| 0, || mesh_facts_of(&mesh.translate(Stage::Mesh)?))
}

/// What the task shader of `task` declares.
pub fn task_facts(task: &StageRef) -> Result<TaskFacts, ShaderError> {
    let key = ModuleKey::of(task);
    TASK_FACTS.get_or_make(module_hash(&key, ()), key.clone(), key.bytes(), |_| 0, || {
        let st = task.translate(Stage::Task)?;
        let info = mesh_info(&st, MeshStage::Task)?;
        Ok(TaskFacts { workgroup_size: local_size(&st), payload_bytes: info.payload.as_ref().map_or(0, |p| p.bytes as u32), shared_bytes: st.shared_bytes })
    })
}

/// The `MeshBuiltinOut` for a built-in the shader outputs.
fn builtin(info: &MeshInfo, code: u32) -> Option<&MeshBuiltinOut> {
    info.builtins.iter().find(|b| b.builtin == code)
}

/// Whether the invocations of the workgroup are laid out in 2x2 quads (a quads derivative group): the hardware's invocation is
/// numbered quad by quad, the quads in rows, so that a quad is 4 consecutive invocations of a subgroup (see `link::compute_entry`).
fn in_quads(st: &TranslatedStage) -> bool {
    let [x, y, _] = local_size(st);
    st.derivative_group == Some(DerivativeGroup::Quads) && x % 2 == 0 && y % 2 == 0
}

/// The local invocation id of the invocation `vk_lix` of a workgroup of `x` by `y` by any number of invocations (and the hardware's
/// invocation index the subgroup of a quads group is numbered by).
fn local_id(st: &TranslatedStage) -> String {
    let [x, y, _] = local_size(st);
    let mut l = if in_quads(st) {
        let (slice, quad_row) = (x * y, x / 2);
        format!(
            "  let vk_slice = vk_lix % {slice}u;\n  let vk_quad = vk_slice / 4u;\n  let vk_lid = vec3<u32>((vk_quad % {quad_row}u) * 2u + (vk_slice & 1u), (vk_quad / {quad_row}u) * 2u + ((vk_slice >> 1u) & 1u), vk_lix / {slice}u);"
        )
    } else {
        format!("  let vk_lid = vec3<u32>(vk_lix % {x}u, (vk_lix / {x}u) % {y}u, vk_lix / {}u);", x * y)
    };
    if st.builtin_inputs.contains("_w_hwix") {
        l.push_str("\n  _w_hwix = vk_lix;");
    }
    l
}

/// The module-scope declarations the entry point's prologue needs: the hardware's invocation index (see [`in_quads`]) and the
/// invocations of the workgroup (`gl_NumSubgroups` divides them by the subgroup size).
fn prologue_globals(st: &TranslatedStage) -> String {
    let [x, y, z] = local_size(st);
    let mut g = String::new();
    if st.builtin_inputs.contains("_w_hwix") {
        g.push_str("var<private> _w_hwix: u32;\n");
    }
    if st.builtin_inputs.contains("_w_wginv") {
        let _ = writeln!(g, "const _w_wginv = {}u;", x * y * z);
    }
    g
}

/// The compute entry point's prologue: the built-ins of the translated shader (the workgroup is `vk_l` of `groups`, the first
/// of them has the number `base` in the x dimension: `firstTask` of `vkCmdDrawMeshTasksNV`).
fn builtin_lines(st: &TranslatedStage, groups: &str, base: &str) -> Vec<String> {
    let bi = &st.builtin_inputs;
    let [x, y, z] = local_size(st);
    let mut l = Vec::new();
    l.push(format!("  let vk_wg = vec3<u32>(vk_l % {groups}.x + {base}, (vk_l / {groups}.x) % {groups}.y, vk_l / ({groups}.x * {groups}.y));"));
    l.push("  _wm_lead = vk_lix == 0u;".to_string());
    for (name, value) in [
        ("gl_WorkGroupID", "vk_wg".to_string()),
        ("gl_NumWorkGroups", groups.to_string()),
        ("gl_LocalInvocationID", "vk_lid".to_string()),
        ("gl_LocalInvocationIndex", if in_quads(st) { format!("(vk_lid.z * {y}u + vk_lid.y) * {x}u + vk_lid.x") } else { "vk_lix".to_string() }),
        ("gl_GlobalInvocationID", format!("vk_wg * vec3<u32>({x}u, {y}u, {z}u) + vk_lid")),
        ("gl_DrawID", "i32(vk_state.draw_id)".to_string()),
    ] {
        if bi.contains(name) {
            l.push(format!("  {name} = {value};"));
        }
    }
    l
}

/// The entry point's arguments. The workgroup is one-dimensional (WebGPU's limit on the depth of a workgroup is below the
/// specification's for the task and mesh shaders): `vk_lid` is made from the index of the invocation.
/// The bytes before the workgroup memory in its buffer of a mesh pass that counts its primitives: the count.
pub const MESH_MEMORY_START: u32 = 16;

const ENTRY_ARGS: &str = "@builtin(local_invocation_index) vk_lix: u32, @builtin(workgroup_id) vk_wid: vec3<u32>, @builtin(num_workgroups) vk_nwg: vec3<u32>";

/// What a mesh or task pass was made from: the stages and maps of the pipeline, and what the pass is (`None`: the task pass).
#[derive(PartialEq)]
struct PassKey {
    mesh: ModuleKey,
    task: Option<ModuleKey>,
    mesh_map: BindingMap,
    task_map: Option<BindingMap>,
    extra_group: u32,
    pass: Option<(bool, MeshPassOptions)>,
}

static PASSES: Memo<PassKey, PassModule> = Memo::new();

/// The pass of `input` that `pass` names, the same one for the same inputs (see [`Memo`]).
fn memoized(input: &MeshInput, pass: Option<(bool, MeshPassOptions)>, make: impl FnOnce() -> Result<PassModule, ShaderError>) -> Result<PassModule, ShaderError> {
    let key = PassKey {
        mesh: ModuleKey::of(&input.mesh),
        task: input.task.as_ref().map(ModuleKey::of),
        mesh_map: input.mesh_map.clone(),
        task_map: input.task_map.cloned(),
        extra_group: input.extra_group,
        pass,
    };
    let hash = module_hash(&key.mesh, (key.task.as_ref().map(|t| t.bytes()), input.extra_group, pass));
    let bytes = key.mesh.bytes() + key.task.as_ref().map_or(0, ModuleKey::bytes) + 2 * SMALL_INPUTS;
    PASSES.get_or_make(hash, key, bytes, |m| m.wgsl.len(), make)
}

/// The mesh pass for `opts`.
pub fn mesh_pass(input: &MeshInput, tasks: bool, opts: &MeshPassOptions) -> Result<PassModule, ShaderError> {
    memoized(input, Some((tasks, *opts)), || mesh_pass_now(input, tasks, opts))
}

fn mesh_pass_now(input: &MeshInput, tasks: bool, opts: &MeshPassOptions) -> Result<PassModule, ShaderError> {
    let st = input.mesh.translate(Stage::Mesh)?;
    let info = mesh_info(&st, MeshStage::Mesh)?;
    let facts = mesh_facts_of(&st)?;
    let record = record_layout(&st);
    let entry = mesh_entry(&st, info, &facts, &record, tasks, opts, input.extra_group);
    let mut extras = vec![
        // (The pass has many storage buffers already: its parameters are a uniform buffer.)
        ExtraBinding { binding: extra::MESH_PARAMS, ty: ExtraType::Uniform },
        ExtraBinding { binding: extra::MESH_OUT, ty: ExtraType::Storage },
        // (The index list is in the buffer of the records, after them: see `mesh_entry`.)
        ExtraBinding { binding: extra::MESH_REC, ty: ExtraType::Storage },
    ];
    if tasks {
        extras.push(ExtraBinding { binding: extra::MESH_TASKS, ty: ExtraType::ReadOnlyStorage });
    }
    if tasks && info.payload.is_some() {
        extras.push(ExtraBinding { binding: extra::MESH_PAY, ty: ExtraType::ReadOnlyStorage });
    }
    // (The count of the primitives is the first word of the buffer of the workgroup memory, when the pass has one.)
    if opts.count && st.shared_bytes == 0 {
        extras.push(ExtraBinding { binding: extra::MESH_COUNT, ty: ExtraType::Storage });
    }
    if st.shared_bytes > 0 {
        extras.push(ExtraBinding { binding: extra::MESH_SHARED, ty: ExtraType::Storage });
    }
    finish(&st, Stage::Mesh, input.mesh_map, &entry, false, extras)
}

fn mesh_entry(st: &TranslatedStage, info: &MeshInfo, facts: &MeshFacts, record: &GsRecordLayout, tasks: bool, opts: &MeshPassOptions, g: u32) -> String {
    let mut out = String::new();
    let [x, y, z] = facts.workgroup_size;
    let (max_v, max_p, vpp, stride) = (facts.max_vertices, facts.max_primitives, facts.prim.vertices(), facts.record_stride);
    let corners = corner_records(st, info);
    // The outputs of a workgroup.
    let mut members: Vec<String> = info.members.iter().map(|m| format!("  {}: {},", m.name, m.wgsl)).collect();
    if members.is_empty() {
        members.push("  _pad: u32,".to_string());
    }
    let _ = writeln!(out, "struct _WMOut {{\n{}\n}}", members.join("\n"));
    out.push_str("struct _WMParams { dims: vec3<u32>, first: u32, count: u32, tasks: u32, dead: u32, base: u32 }\n");
    let _ = writeln!(out, "@group({g}) @binding({}) var<uniform> _wmp: _WMParams;", extra::MESH_PARAMS);
    let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wmo: array<_WMOut>;", extra::MESH_OUT);
    let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wmr: array<u32>;", extra::MESH_REC);
    // The index list is in the buffer of the records, after the last one (the record `_wmp.dead`, which the primitives that are not
    // there point to): one storage binding less, which a stage that reads a large buffer in windows of the arena may need (a device
    // with WebGPU's 8 storage buffers to a stage).
    let _ = writeln!(out, "fn _wmi_st(i: u32, v: u32) {{ _wmr[(_wmp.dead + 1u) * {stride}u + i] = v; }}");
    if tasks {
        let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read> _wmt: array<u32>;", extra::MESH_TASKS);
    }
    if let Some(p) = &info.payload {
        if tasks {
            let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read> _wt_pay: array<{}>;", extra::MESH_PAY, p.wgsl);
        } else {
            // (A pipeline without a task shader has no payload: the shader reads zeros.)
            let _ = writeln!(out, "var<private> _wt_pay: array<{}, 1>;", p.wgsl);
        }
    }
    if opts.count && st.shared_bytes == 0 {
        let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wmc: array<atomic<u32>>;", extra::MESH_COUNT);
    }
    if st.shared_bytes > 0 {
        let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wg_mem: array<atomic<u32>>;", extra::MESH_SHARED);
    }

    // The words of a vertex, then of a primitive, in the record at word `r`.
    let patch_of = |name: &str| st.outputs.iter().any(|o| o.borrow().patch && o.borrow().name == name);
    let at = |b: Option<&MeshBuiltinOut>, k: &str| b.map(|b| b.acc.replace("$k", k));
    let mut vert = vec![];
    let position = at(builtin(info, BuiltIn::Position), "v").unwrap_or_else(|| "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)".to_string());
    vert.extend(word_writes("_wmr", "r", &GType::Vector(gl_shader::types::ScalarKind::Float, 4), &position));
    if record.psize_word >= 0 {
        let size = at(builtin(info, BuiltIn::PointSize), "v").unwrap_or_else(|| "1.0f".to_string());
        vert.push(format!("_wmr[r + {}u] = bitcast<u32>({size});", record.psize_word));
    }
    for (word, code) in [(record.clip_word, BuiltIn::ClipDistance), (record.cull_word, BuiltIn::CullDistance)] {
        if word < 0 {
            continue;
        }
        let b = builtin(info, code);
        for k in 0..8i64 {
            match at(b, "v").filter(|_| k < b.map_or(0, |b| b.len)) {
                Some(acc) => vert.push(format!("_wmr[r + {}u] = bitcast<u32>({acc}[{k}]);", word + k)),
                None => vert.push(format!("_wmr[r + {}u] = 0u;", word + k)),
            }
        }
    }
    let mut prim = vec![];
    for l in &record.leaves {
        let per_primitive = patch_of(&l.name);
        let writes = word_writes("_wmr", &format!("r + {}u", l.word), &l.ty, &l.acc.replace("$k", if per_primitive { "p" } else { "v" }));
        if per_primitive { prim.extend(writes) } else { vert.extend(writes) }
    }
    let first_of = |code: u32, default: &str| at(builtin(info, code), "p").map_or_else(|| default.to_string(), |a| format!("bitcast<u32>({a})"));
    prim.push(format!("_wmr[r + {}u] = {};", record.prim_word, first_of(BuiltIn::PrimitiveId, "p")));
    prim.push(format!("_wmr[r + {}u] = {};", record.layer_word, first_of(BuiltIn::Layer, "0u")));
    prim.push(format!("_wmr[r + {}u] = {};", record.viewport_word, first_of(BuiltIn::ViewportIndex, "0u")));
    prim.push(format!("_wmr[r + {}u] = {};", record.rate_word, first_of(BuiltIn::PrimitiveShadingRateKHR, "0u")));
    let _ = writeln!(out, "fn _wm_vert(r: u32, v: u32) {{\n  {}\n}}", vert.join("\n  "));
    let _ = writeln!(out, "fn _wm_prim(r: u32, p: u32) {{\n  {}\n}}", prim.join("\n  "));
    let _ = writeln!(out, "fn _wm_tail(r: u32) {{\n  _wmr[r + {}u] = 0u; _wmr[r + {}u] = 0u; _wmr[r + {}u] = 0u; _wmr[r + {}u] = 0u;\n}}", record.prim_word, record.layer_word, record.viewport_word, record.rate_word);

    out.push_str(&prologue_globals(st));
    let _ = writeln!(out, "@compute @workgroup_size({})\nfn main({ENTRY_ARGS}) {{", x * y * z);
    let mut m: Vec<String> = Vec::new();
    m.push(local_id(st));
    m.push("  let vk_slot = vk_wid.y * vk_nwg.x + vk_wid.x;".to_string());
    m.push("  if (vk_slot >= _wmp.count) { return; }".to_string());
    // The record that draws nothing (its position is NaN) ends the records.
    m.push(format!("  if (vk_slot == 0u && vk_lix == 0u) {{ for (var vk_w = 0u; vk_w < 4u; vk_w++) {{ _wmr[_wmp.dead * {stride}u + vk_w] = 0x7fc00000u; }} }}"));
    m.push("  let vk_lin = _wmp.first + vk_slot;".to_string());
    m.push("  _wm_g = vk_slot;".to_string());
    if st.shared_bytes > 0 {
        m.push(format!("  _wg_b = {}u + vk_slot * {}u;", if opts.count { MESH_MEMORY_START } else { 0 }, st.shared_bytes));
    }
    if info.nv {
        // (An NV mesh shader does not say how many vertices it outputs: all of them. The count of its primitives is a variable the
        // invocations store to.)
        m.push(format!("  if (vk_lix == 0u) {{ _wm_cnt.x = {max_v}u; }}"));
    }
    if tasks {
        // The task workgroup that launched this one: the last whose first mesh workgroup is not after it.
        m.push("  var vk_lo = 0u;\n  var vk_hi = _wmp.tasks;".to_string());
        m.push("  while (vk_hi - vk_lo > 1u) {\n    let vk_mid = (vk_lo + vk_hi) / 2u;\n    if (_wmt[4u * vk_mid + 3u] <= vk_lin) { vk_lo = vk_mid; } else { vk_hi = vk_mid; }\n  }".to_string());
        m.push("  _wt_t = vk_lo;".to_string());
        m.push("  let vk_d = vec3<u32>(_wmt[4u * vk_lo], _wmt[4u * vk_lo + 1u], _wmt[4u * vk_lo + 2u]);".to_string());
        m.push("  let vk_l = vk_lin - _wmt[4u * vk_lo + 3u];".to_string());
    } else {
        m.push("  let vk_d = _wmp.dims;\n  let vk_l = vk_lin;".to_string());
    }
    m.extend(builtin_lines(st, "vk_d", if tasks { "0u" } else { "_wmp.base" }));
    m.push(format!("  {}();", st.main_fn));
    m.push("  storageBarrier();\n  workgroupBarrier();".to_string());
    m.push(format!("  let vk_nv = min(_wm_cnt.x, {max_v}u);\n  let vk_np = min(_wm_cnt.y, {max_p}u);"));
    let invocations = facts.invocations();
    if !corners {
        m.push(format!("  for (var vk_v = vk_lix; vk_v < vk_nv; vk_v += {invocations}u) {{\n    let vk_r = (vk_slot * {max_v}u + vk_v) * {stride}u;\n    _wm_vert(vk_r, vk_v);\n    _wm_tail(vk_r);\n  }}"));
    }
    // The primitives: the indices of their vertices, in the order the shader gave them (the pulled stage that draws the list
    // rotates a primitive to start at its provoking vertex, as it does for the primitives of a vertex shader).
    let idx = builtin(info, match (info.nv, facts.prim) {
        (true, _) => BuiltIn::PrimitiveIndicesNV,
        (_, MeshPrim::Points) => BuiltIn::PrimitivePointIndicesEXT,
        (_, MeshPrim::Lines) => BuiltIn::PrimitiveLineIndicesEXT,
        (_, MeshPrim::Triangles) => BuiltIn::PrimitiveTriangleIndicesEXT,
    });
    m.push(format!("  for (var vk_p = vk_lix; vk_p < {max_p}u; vk_p += {invocations}u) {{"));
    m.push(format!("    let vk_ib = (vk_slot * {max_p}u + vk_p) * {vpp}u;"));
    m.push("    var vk_live = vk_p < vk_np;".to_string());
    if let Some(cull) = at(builtin(info, BuiltIn::CullPrimitiveEXT), "vk_p") {
        m.push(format!("    if ({cull} != 0u) {{ vk_live = false; }}"));
    }
    let comps: Vec<String> = match (facts.prim, idx) {
        (_, None) => (0..vpp).map(|_| "0u".to_string()).collect(),
        // (NV's indices of the primitives are one array, a primitive's corners in a row.)
        (_, Some(i)) if info.nv => (0..vpp).map(|c| i.acc.replace("$k", &format!("(vk_p * {vpp}u + {c}u)"))).collect(),
        (MeshPrim::Points, Some(i)) => vec![i.acc.replace("$k", "vk_p")],
        (MeshPrim::Lines, Some(i)) => {
            let i = i.acc.replace("$k", "vk_p");
            vec![format!("{i}.x"), format!("{i}.y")]
        }
        (MeshPrim::Triangles, Some(i)) => {
            let i = i.acc.replace("$k", "vk_p");
            vec![format!("{i}.x"), format!("{i}.y"), format!("{i}.z")]
        }
    };
    for (k, c) in comps.iter().enumerate() {
        m.push(format!("    let vk_i{k} = select(0u, {c}, vk_live);"));
    }
    // A vertex past the ones the shader output makes no primitive.
    let outside: Vec<String> = (0..vpp).map(|k| format!("vk_i{k} >= vk_nv")).collect();
    m.push(format!("    if ({}) {{ vk_live = false; }}", outside.join(" || ")));
    m.push("    if (vk_live) {".to_string());
    for k in 0..vpp {
        if corners {
            m.push(format!("      {{ let vk_rec = vk_ib + {k}u;\n        _wm_vert(vk_rec * {stride}u, vk_i{k});\n        _wm_prim(vk_rec * {stride}u, vk_p);\n        _wmi_st(vk_rec, vk_rec); }}"));
        } else {
            m.push(format!("      _wmi_st(vk_ib + {k}u, vk_slot * {max_v}u + vk_i{k});"));
        }
    }
    m.push("    } else {".to_string());
    m.push(format!("      for (var vk_j = 0u; vk_j < {vpp}u; vk_j++) {{ _wmi_st(vk_ib + vk_j, _wmp.dead); }}"));
    m.push("    }\n  }".to_string());
    if opts.count {
        m.push(format!("  if (vk_lix == 0u && vk_np > 0u) {{ atomicAdd(&{}[0], vk_np); }}", if st.shared_bytes > 0 { "_wg_mem" } else { "_wmc" }));
    }
    let _ = writeln!(out, "{}\n}}", m.join("\n"));
    out
}

/// The task pass.
pub fn task_pass(input: &MeshInput) -> Result<PassModule, ShaderError> {
    memoized(input, None, || task_pass_now(input))
}

fn task_pass_now(input: &MeshInput) -> Result<PassModule, ShaderError> {
    let (Some(task), Some(task_map)) = (input.task, input.task_map) else { return Err(ShaderError::new("the pipeline has no task shader")) };
    let st = task.translate(Stage::Task)?;
    let info = mesh_info(&st, MeshStage::Task)?;
    let [x, y, z] = local_size(&st);
    let g = input.extra_group;
    let mut out = String::new();
    out.push_str("struct _WTParams { dims: vec3<u32>, first: u32, count: u32, base: u32, pad1: u32, pad2: u32 }\n");
    let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read> _wtp: _WTParams;", extra::TASK_PARAMS);
    let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wtt: array<u32>;", extra::TASK_TABLE);
    if let Some(p) = &info.payload {
        let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wt_pay: array<{}>;", extra::TASK_PAY, p.wgsl);
    }
    if st.shared_bytes > 0 {
        let _ = writeln!(out, "@group({g}) @binding({}) var<storage, read_write> _wg_mem: array<atomic<u32>>;", extra::TASK_SHARED);
    }
    out.push_str(&prologue_globals(&st));
    let _ = writeln!(out, "@compute @workgroup_size({})\nfn main({ENTRY_ARGS}) {{", x * y * z);
    let mut m: Vec<String> = Vec::new();
    m.push(local_id(&st));
    m.push("  let vk_slot = vk_wid.y * vk_nwg.x + vk_wid.x;".to_string());
    m.push("  if (vk_slot >= _wtp.count) { return; }".to_string());
    // (The table and the payloads are of the run of task workgroups from `first`: `vk_lin` numbers them from 0.)
    m.push("  let vk_l = _wtp.first + vk_slot;\n  let vk_lin = vk_slot;".to_string());
    if st.shared_bytes > 0 {
        m.push(format!("  _wg_b = vk_slot * {}u;", st.shared_bytes));
    }
    m.extend(builtin_lines(&st, "_wtp.dims", "_wtp.base"));
    m.push(format!("  {}();", st.main_fn));
    m.push("  storageBarrier();\n  workgroupBarrier();".to_string());
    m.push("  if (vk_lix == 0u) {".to_string());
    // (An NV task shader launches a row of workgroups.)
    let (y, z) = if info.nv { ("1u", "1u") } else { ("_wt_dim.y", "_wt_dim.z") };
    m.push(format!("    _wtt[4u * vk_lin] = _wt_dim.x;\n    _wtt[4u * vk_lin + 1u] = {y};\n    _wtt[4u * vk_lin + 2u] = {z};\n    _wtt[4u * vk_lin + 3u] = 0u;"));
    if let Some(p) = &info.payload {
        m.push(match &p.hand_over {
            Some(f) => format!("    {f}(vk_lin);"),
            None => format!("    _wt_pay[vk_lin] = {};", p.var),
        });
    }
    m.push("  }".to_string());
    let _ = writeln!(out, "{}\n}}", m.join("\n"));
    let mut extras = vec![ExtraBinding { binding: extra::TASK_PARAMS, ty: ExtraType::ReadOnlyStorage }, ExtraBinding { binding: extra::TASK_TABLE, ty: ExtraType::Storage }];
    if info.payload.is_some() {
        extras.push(ExtraBinding { binding: extra::TASK_PAY, ty: ExtraType::Storage });
    }
    if st.shared_bytes > 0 {
        extras.push(ExtraBinding { binding: extra::TASK_SHARED, ty: ExtraType::Storage });
    }
    finish(&st, Stage::Task, task_map, &out, false, extras)
}

/// The prefix pass: the workgroups each task workgroup launches (its dimensions limited to what a mesh shader may be launched with)
/// to the first mesh workgroup of each, and the total. Its bindings (group 0) are the number of task workgroups
/// ([`extra::PREP_PARAMS`], read), the table of tasks ([`extra::PREP_TABLE`]: four words each, the dimensions then the first mesh
/// workgroup, and one more entry with the total) and the total ([`extra::PREP_TOTAL`], word 0).
pub fn prefix_pass() -> PassModule {
    let wgsl = format!(
        "@group(0) @binding({}) var<storage, read> _wpp: array<u32>;
@group(0) @binding({}) var<storage, read_write> _wpt: array<u32>;
@group(0) @binding({}) var<storage, read_write> _wpo: array<u32>;
@compute @workgroup_size(1)
fn {ENTRY_POINT}() {{
  var off = 0u;
  for (var k = 0u; k < _wpp[0]; k++) {{
    let x = min(_wpt[4u * k], {MESH_GROUP_COUNT}u);
    let y = min(_wpt[4u * k + 1u], {MESH_GROUP_COUNT}u);
    let z = min(_wpt[4u * k + 2u], {MESH_GROUP_COUNT}u);
    var n = 0u;
    if (x != 0u && y != 0u && z != 0u) {{
      let xy = x * y;
      if (xy <= {MESH_GROUP_TOTAL}u / z) {{ n = xy * z; }}
    }}
    _wpt[4u * k] = select(1u, x, n != 0u);
    _wpt[4u * k + 1u] = select(1u, y, n != 0u);
    _wpt[4u * k + 2u] = select(1u, z, n != 0u);
    _wpt[4u * k + 3u] = off;
    off = select(off + n, 0xffffffffu, off + n < off);
  }}
  _wpt[4u * _wpp[0] + 3u] = off;
  _wpo[0] = off;
}}
",
        extra::PREP_PARAMS,
        extra::PREP_TABLE,
        extra::PREP_TOTAL
    );
    PassModule {
        wgsl,
        entry_point: ENTRY_POINT.to_string(),
        extras: vec![
            ExtraBinding { binding: extra::PREP_PARAMS, ty: ExtraType::ReadOnlyStorage },
            ExtraBinding { binding: extra::PREP_TABLE, ty: ExtraType::Storage },
            ExtraBinding { binding: extra::PREP_TOTAL, ty: ExtraType::Storage },
        ],
    }
}

/// The contents of the parameters of a mesh pass (`_WMParams`): the workgroups of a draw without a task shader (the number of the
/// first one in the x dimension is `base`), the first workgroup of the pass and how many it runs, the task workgroups (their
/// table), and the record of the primitives that draw nothing.
pub fn mesh_params(dims: [u32; 3], base: u32, first: u32, count: u32, tasks: u32, dead: u32) -> Vec<u8> {
    [dims[0], dims[1], dims[2], first, count, tasks, dead, base].iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The contents of the parameters of a task pass (`_WTParams`): the number of its first workgroup in the x dimension is `base`.
pub fn task_params(dims: [u32; 3], base: u32, first: u32, count: u32) -> Vec<u8> {
    [dims[0], dims[1], dims[2], first, count, base, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect()
}
