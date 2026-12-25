//! Pre-rasterization stages WebGPU does not have, built from `gl-shader`'s emulations of the same stages in OpenGL.
//!
//! A tessellated pipeline runs as three passes that share one set of buffers:
//!
//! 1. the *vertex cache*: the vertex shader as a compute pass over the draw's vertices, fetching its attributes from
//!    the vertex buffers by pulling (any Vulkan vertex format, any stride) and writing the outputs the control
//!    shader reads into records;
//! 2. the *control pass*: the tessellation control shader as a compute pass with a workgroup per patch (so
//!    `barrier()` and the shared `gl_out[]` behave), writing the output control points and the patch records, and
//!    the vertex count the largest patch needs into the arguments of the draw;
//! 3. the draw: the evaluation shader as the vertex stage of an indirect draw (an instance per patch, a vertex per
//!    generated primitive corner), with the fixed-function tessellator generated as WGSL in front of it.
//!
//! Everything those passes bind besides the application's descriptors goes into one extra bind group (the
//! [`ExtraBinding`]s), so the descriptor sets keep the WebGPU groups they have in any other pipeline.

use std::collections::HashMap;

use gl_shader::linker::geometry::vertex_cache_layout;
use gl_shader::linker::vertex::pulling_leaves;
use gl_shader::linker::{io_leaves, io_slots, match_producer};
use gl_shader::pulling::{
    pulled_vertex_entry, CaptureConfig, CaptureItem, PullAttrib, PullBindings, PullConfig, PullConstKind, PullEntryInput, PullIndex, PullOutput, PullPrim,
    VaryingExtras,
};
use gl_shader::tessellation::{
    tcs_entry, tcs_record_layouts, tes_vertex_entry, tess_prefix_module, TcsBindings, TcsEntryOptions, TesBindings, TesCapture, TesCaptureItem, TesControlPoints,
    TesEntryOptions, TesOutput, TesXfb, TesXfbItem, WordItem,
};
use gl_shader::translator::stage_types::{InterfaceVar, InterfaceVarRef, TessInfo};
use gl_shader::translator::TranslatedStage;
use gl_shader::types::{GType, ScalarKind};

use crate::link::assemble;
use crate::spirv::translate;
use crate::{BindingMap, Robust, ShaderError, Stage, TessPrim, ENTRY_POINT, VIEW_INDEX};

/// The most control points of an input patch (the size of the translated `gl_in[]`).
pub const MAX_PATCH_POINTS: usize = 32;

/// One shader stage of a pipeline: the module's words, the entry point and the specialization constants.
#[derive(Clone, Copy)]
pub struct StageRef<'a> {
    pub words: &'a [u32],
    pub entry: &'a str,
    pub spec: &'a HashMap<u32, Vec<u8>>,
    pub robust: Robust,
}

impl StageRef<'_> {
    pub(crate) fn translate(&self, stage: Stage) -> Result<TranslatedStage, ShaderError> {
        translate(self.words, self.entry, stage, self.spec, self.robust)
    }
}

/// How the index buffer of a draw is read (the vertex cache pass is generated for each).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IndexKind {
    None,
    U8,
    U16,
    U32,
}

impl IndexKind {
    pub const ALL: [IndexKind; 4] = [IndexKind::None, IndexKind::U8, IndexKind::U16, IndexKind::U32];

    pub(crate) fn pull(self) -> PullIndex {
        match self {
            IndexKind::None => PullIndex::None,
            IndexKind::U8 => PullIndex::U8,
            IndexKind::U16 => PullIndex::U16,
            IndexKind::U32 => PullIndex::U32,
        }
    }
}

/// How the pulling code decodes a vertex attribute: an OpenGL attribute type (`GL_FLOAT`, `GL_UNSIGNED_BYTE` ...; `PULL_SRGB8`
/// for the sRGB bytes that are read as linear values), its component count (or `GL_BGR` / `GL_BGRA`: blue first), and whether
/// integers are normalized or stay integers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AttribFormat {
    pub gl_type: u32,
    pub size: u32,
    pub normalized: bool,
    pub integer: bool,
}

/// A vertex attribute the vertex shader reads: its location, the slot of the vertex buffer it is fetched from
/// (slots count from 0; the slot's buffer is bound to the vertex cache pass) and how it is decoded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VertexAttrib {
    pub location: u32,
    pub slot: u32,
    pub format: AttribFormat,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExtraType {
    Uniform,
    ReadOnlyStorage,
    Storage,
}

/// A buffer of the extra bind group of a pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExtraBinding {
    pub binding: u32,
    pub ty: ExtraType,
}

/// One generated pass: the module, its entry point and the extra bindings it declares.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassModule {
    pub wgsl: String,
    pub entry_point: String,
    pub extras: Vec<ExtraBinding>,
}

/// Bindings of the extra group, by pass.
pub mod extra {
    /// Vertex cache pass: the pull parameters (uniform), the cache (storage), then a read-only storage buffer per
    /// vertex slot, then the index buffer when the draw is indexed.
    pub const PULL: u32 = 0;
    pub const CACHE_OUT: u32 = 1;
    pub const FIRST_SLOT: u32 = 2;
    /// Control pass: the tessellation parameters (uniform), the vertex cache, the control points, the patch records
    /// and the draw arguments (storage).
    pub const TCS_PARAMS: u32 = 0;
    pub const TCS_CACHE: u32 = 1;
    pub const TCS_CP: u32 = 2;
    pub const TCS_PATCH: u32 = 3;
    pub const TCS_ARGS: u32 = 4;
    /// Evaluation (the vertex stage of the draw): the parameters, the control points, the patch records.
    pub const TES_PARAMS: u32 = 0;
    pub const TES_CP: u32 = 1;
    pub const TES_PATCH: u32 = 2;
    /// The evaluation shader as a compute pass (feeding a geometry shader): the vertex records it writes.
    pub const TES_OUT: u32 = 3;
    /// The evaluation shader as a transform feedback capture pass: the prefix buffer (the first vertex of every patch).
    pub const TES_PRE: u32 = 4;
    /// Geometry pass: the parameters (uniform), the vertex cache (read), the output vertex records and the index list of
    /// the output primitives (storage).
    pub const GS_PARAMS: u32 = 0;
    pub const GS_CACHE: u32 = 1;
    pub const GS_OUT: u32 = 2;
    pub const GS_IDX: u32 = 3;
    /// Mesh pass: the parameters (read), the outputs of the workgroups, the vertex records and the index list it writes (one buffer:
    /// the list after the records), the table of the task workgroups (read) and the payloads they handed over (read), and the count
    /// of the primitives it made. (3 is not used.)
    pub const MESH_PARAMS: u32 = 0;
    pub const MESH_OUT: u32 = 1;
    pub const MESH_REC: u32 = 2;
    pub const MESH_TASKS: u32 = 4;
    pub const MESH_PAY: u32 = 5;
    pub const MESH_COUNT: u32 = 6;
    /// The workgroup memory of a task or mesh shader, when it is in a buffer (`Robust::shared_in_buffer`).
    pub const MESH_SHARED: u32 = 7;
    /// Task pass: the parameters (read), the table of the workgroups' mesh workgroup counts and the payloads they hand over.
    pub const TASK_PARAMS: u32 = 0;
    pub const TASK_TABLE: u32 = 1;
    pub const TASK_PAY: u32 = 2;
    pub const TASK_SHARED: u32 = 3;
    /// Prefix pass over the table of tasks: the number of task workgroups (read), the table, the total of mesh workgroups.
    pub const PREP_PARAMS: u32 = 0;
    pub const PREP_TABLE: u32 = 1;
    pub const PREP_TOTAL: u32 = 2;
    /// Transform feedback capture passes: the first of the (up to four) capture buffers; the pass reads the vertex slots
    /// and the index buffer at `FIRST_SLOT` as the vertex cache pass does.
    pub const XFB_FIRST: u32 = 24;
}

/// Sizes and facts of the generated passes the engine needs to allocate and fill the buffers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TessLayout {
    /// Words of a vertex cache record.
    pub cache_stride: u32,
    /// Words of a control point record, and the control points of an output patch.
    pub cp_stride: u32,
    pub cp_count: u32,
    /// Words of a patch record (levels, then the per-patch outputs).
    pub patch_stride: u32,
    /// What the tessellator generates (the topology of the draw).
    pub prim: TessPrim,
    /// Vertices per generated primitive (3 triangles, 2 lines, 1 points).
    pub verts_per_prim: u32,
    /// The most vertices a patch can generate (its levels all at the limit).
    pub max_verts: u32,
}

pub struct TessInput<'a> {
    pub vs: StageRef<'a>,
    pub tcs: StageRef<'a>,
    pub tes: StageRef<'a>,
    /// The descriptor placement of each stage (`flip_y` set for the evaluation stage only).
    pub vs_map: &'a BindingMap,
    pub tcs_map: &'a BindingMap,
    pub tes_map: &'a BindingMap,
    pub attribs: &'a [VertexAttrib],
    /// Vertex buffer slots (the highest slot of `attribs` + 1).
    pub slots: u32,
    /// The WebGPU group of the extra bindings.
    pub extra_group: u32,
}

pub struct TessModules {
    /// The vertex cache pass for each [`IndexKind`], in [`IndexKind::ALL`] order.
    pub cache: Vec<PassModule>,
    pub control: PassModule,
    pub eval: PassModule,
    pub layout: TessLayout,
}

impl TessModules {
    pub fn cache_for(&self, index: IndexKind) -> &PassModule {
        &self.cache[IndexKind::ALL.iter().position(|&k| k == index).unwrap_or(0)]
    }
}

/// `main` of an emulation entry point is `vk_main` in the generated module.
fn rename_entry(code: &str) -> Result<String, ShaderError> {
    if code.matches("\nfn main(").count() + usize::from(code.starts_with("fn main(")) != 1 {
        return Err(ShaderError::new("a generated entry point is not unique"));
    }
    Ok(code.replacen("fn main(", &format!("fn {ENTRY_POINT}("), 1))
}

/// The emulation entries read OpenGL's draw header where Vulkan has no such state: the base vertex, base instance and
/// draw id come from the state buffer's header (`state`: the module binds it; it holds Vulkan's `gl_BaseVertex`, the
/// first vertex of a draw without indices, which the pull parameters do not), else the base vertex and instance from
/// the pull parameters and the draw id 0, and every clip plane is enabled.
fn without_gl_header(code: &str, pull_params: bool, state: bool) -> String {
    let mut s = code.to_string();
    if state {
        s = s.replace("_u._w_hdr.a.x", "vk_state.base_vertex").replace("_u._w_hdr.a.y", "i32(vk_state.base_instance)");
    } else if pull_params {
        s = s.replace("_u._w_hdr.a.x", "_wpl.baseVertex").replace("_u._w_hdr.a.y", "i32(_wpl.baseInstance)");
    }
    s.replace("_u._w_hdr.a.z", if state { "i32(vk_state.draw_id)" } else { "0i" })
        .replace("_u._w_hdr.view", if state { VIEW_INDEX } else { "0i" })
        .replace("(_u._w_hdr.a.w >> 8u) & 0xffi", "0xffi")
}

/// A stage that reads `gl_ViewIndex` (multiview) gets the view the draw renders, the state buffer's layer, at the top of
/// its entry point (the generators of the vertex cache passes set it themselves).
fn with_view_index(entry: String) -> String {
    if entry.contains("gl_ViewIndex =") {
        return entry;
    }
    let at = entry.find(&format!("fn {ENTRY_POINT}(")).and_then(|i| entry[i..].find("{\n").map(|j| i + j + 2));
    match at {
        Some(at) => {
            let mut s = entry;
            s.insert_str(at, &format!("  gl_ViewIndex = {VIEW_INDEX};\n"));
            s
        }
        None => entry,
    }
}

/// A pass module that only reads the state buffer (see [`crate::link::assemble_bare`]).
pub(crate) fn finish_bare(map: &BindingMap, entry: &str, extras: Vec<ExtraBinding>) -> Result<PassModule, ShaderError> {
    let entry = without_gl_header(&rename_entry(entry)?, false, true);
    let wgsl = crate::link::assemble_bare(map, &entry)?;
    Ok(PassModule { wgsl, entry_point: ENTRY_POINT.to_string(), extras })
}

pub(crate) fn finish(st: &TranslatedStage, stage: Stage, map: &BindingMap, entry: &str, pull_params: bool, extras: Vec<ExtraBinding>) -> Result<PassModule, ShaderError> {
    let mut entry = without_gl_header(&rename_entry(entry)?, pull_params, map.vk_state.is_some());
    if map.vk_state.is_some() && st.builtin_inputs.contains("gl_ViewIndex") {
        entry = with_view_index(entry);
    }
    let wgsl = assemble(st, stage, map, &entry)?;
    Ok(PassModule { wgsl, entry_point: ENTRY_POINT.to_string(), extras })
}

/// The interface variable `inp` of the evaluation stage as the control stage's output that feeds it.
fn producer_of<'a>(tcs: &'a TranslatedStage, tes: &'a TranslatedStage) -> impl Fn(&InterfaceVar) -> Option<InterfaceVarRef> + 'a {
    move |inp: &InterfaceVar| {
        let r = tes.inputs.iter().find(|r| std::ptr::eq(r.as_ptr() as *const InterfaceVar, inp as *const InterfaceVar))?;
        match_producer(&tcs.outputs, &tes.inputs, r, false)
    }
}

/// The outputs of the evaluation shader as the vertex stage's interface: a `TesOutput` per location.
fn tes_outputs(st: &TranslatedStage, map: &BindingMap) -> Result<Vec<TesOutput>, ShaderError> {
    let mut out = Vec::new();
    for v in &st.outputs {
        let v = v.borrow();
        let Some(base) = v.location else { return Err(ShaderError::new(format!("interface variable {} has no location", v.name))) };
        if v.component.is_some_and(|c| c != 0) {
            return Err(ShaderError::new("component qualifiers on interface variables are not supported"));
        }
        let interp = crate::link::interpolation(&v);
        // A 64-bit output nothing reads (transform feedback captures it from the variable) is not a varying.
        let leaves: Vec<_> = io_leaves(&v.ty, &v.accessor)
            .into_iter()
            .filter(|l| !(l.comp.is_some() && crate::link::output_interpolation(map, (base + l.loc) as u32).is_none()))
            .collect();
        for slot in io_slots(&leaves) {
            let loc = base + slot.loc;
            let interp = crate::link::output_interpolation(map, loc as u32).map_or_else(|| crate::link::slot_interpolation(&interp, &slot.ty), str::to_string);
            out.push(TesOutput { field: format!("o{loc}"), loc: loc as u32, ty: slot.ty, interp, acc: slot.value });
        }
    }
    Ok(out)
}

/// The tessellation mode of a control and evaluation pair: SPIR-V lets either stage declare the domain, the spacing, the
/// vertex order and the point mode (HLSL puts them all on the control stage), and they agree where both declare them.
fn tess_info_of(tcs: &TranslatedStage, tes: &TranslatedStage) -> Result<TessInfo, ShaderError> {
    use gl_shader::translator::stage_types::{TessOrder, TessSpacing};
    let evaluation = tes.tess.clone().ok_or_else(|| ShaderError::new("the tessellation evaluation shader declares no tessellation mode"))?;
    let control = tcs.tess.clone().ok_or_else(|| ShaderError::new("the tessellation control shader declares no tessellation mode"))?;
    let mut ti = evaluation;
    if !ti.domain_declared && control.domain_declared {
        ti.domain = control.domain;
        ti.domain_declared = true;
    }
    if !ti.domain_declared {
        return Err(ShaderError::new("neither tessellation shader declares the tessellation domain"));
    }
    // The defaults (equal spacing, counter-clockwise) are what a stage that says nothing has.
    if ti.spacing == TessSpacing::Equal {
        ti.spacing = control.spacing;
    }
    if ti.order == TessOrder::Ccw {
        ti.order = control.order;
    }
    ti.point_mode |= control.point_mode;
    Ok(ti)
}

/// The tessellation level limit (`maxTessellationGenerationLevel`).
const MAX_TESS_LEVEL: f64 = 64.0;

/// The most vertices (corners of the generated primitives) one patch can generate.
fn max_tess_vertices(ti: &TessInfo) -> u32 {
    gl_shader::tessellation::tess_vertex_count_cpu(ti, &[MAX_TESS_LEVEL; 4], &[MAX_TESS_LEVEL; 2]).max(1) as u32
}

fn prim_of(ti: &TessInfo) -> (TessPrim, u32) {
    match gl_shader::tessellation::tess_output_prim(ti) {
        "points" => (TessPrim::Points, 1),
        "lines" => (TessPrim::Lines, 2),
        _ => (TessPrim::Triangles, 3),
    }
}

/// The vertex cache passes of a vertex shader (one for each [`IndexKind`]): the vertex shader as a compute pass over the
/// draw's vertices, fetching its attributes by pulling and writing the `items` of `cache` into a record of `stride`
/// words per vertex at [`extra::CACHE_OUT`].
pub(crate) fn vertex_cache_passes(
    vs: &TranslatedStage,
    items: &[gl_shader::linker::VertexCacheItem],
    stride: u32,
    map: &BindingMap,
    attribs: &[VertexAttrib],
    slot_count: u32,
    g: u32,
) -> Result<Vec<PassModule>, ShaderError> {
    let location_of: HashMap<String, i64> = vs.inputs.iter().filter_map(|v| v.borrow().location.map(|l| (v.borrow().name.clone(), l))).collect();
    let attribs: Vec<PullAttrib> = attribs
        .iter()
        .map(|a| PullAttrib {
            location: a.location,
            constant: false,
            const_kind: PullConstKind::Float,
            slot: a.slot,
            ty: a.format.gl_type,
            size: a.format.size,
            normalized: a.format.normalized,
            integer: a.format.integer,
        })
        .collect();
    let mut caches = Vec::new();
    for index in IndexKind::ALL {
        let cfg = PullConfig { attribs: attribs.clone(), slots: slot_count, index: index.pull(), prim: PullPrim::Points, output: PullOutput::Points, wide_doubles: true, reinterpret_inputs: true, default_inputs: true, ..PullConfig::default() };
        let slots: Vec<u32> = (0..slot_count).map(|i| extra::FIRST_SLOT + i).collect();
        let index_binding = (index != IndexKind::None).then_some(extra::FIRST_SLOT + slot_count);
        let capture_items = items.iter().map(|it| CaptureItem { buffer: 0, offset: it.word as u32 * 4, acc: it.acc.clone(), ty: it.ty.clone(), stream: None }).collect();
        let capture = CaptureConfig { items: capture_items, strides: vec![stride * 4], bindings: Some(vec![extra::CACHE_OUT]), ..CaptureConfig::default() };
        let entry = pulled_vertex_entry(
            &cfg,
            &PullEntryInput {
                capture: Some(capture),
                st: vs,
                attrib_location: Box::new(|name| location_of.get(name).copied().unwrap_or(-1)),
                outputs: Vec::new(),
                extras: Default::default(),
                bindings: PullBindings { pull: extra::PULL, slots, index: index_binding, cache: None },
                group: g,
                io_leaves: Box::new(pulling_leaves),
                epilogue: Box::new(|_| Vec::new()),
                clip_distances: false,
            },
        )
        .map_err(|e| ShaderError::new(format!("vertex cache pass: {e:?}")))?;
        let mut extras = vec![
            ExtraBinding { binding: extra::PULL, ty: ExtraType::ReadOnlyStorage },
            ExtraBinding { binding: extra::CACHE_OUT, ty: ExtraType::Storage },
        ];
        extras.extend((0..slot_count).map(|i| ExtraBinding { binding: extra::FIRST_SLOT + i, ty: ExtraType::ReadOnlyStorage }));
        extras.extend(index_binding.map(|binding| ExtraBinding { binding, ty: ExtraType::ReadOnlyStorage }));
        let entry = crate::pulled::pull_params_in_storage(&entry);
        caches.push(finish(vs, Stage::Vertex, map, &entry, true, extras)?);
    }
    Ok(caches)
}

/// What the vertex cache passes are made from when the vertex input is only known at draw time (a dynamic one): the
/// rest of the passes of a tessellated or geometry pipeline do not depend on it.
pub struct VertexCacheInput<'a> {
    pub vs: StageRef<'a>,
    /// The stage that reads the cache: the control or the geometry shader.
    pub consumer: StageRef<'a>,
    pub consumer_stage: Stage,
    pub vs_map: &'a BindingMap,
    pub attribs: &'a [VertexAttrib],
    pub slots: u32,
    pub extra_group: u32,
}

/// The vertex cache passes (one per index kind, see [`cache_module_for`]) for the vertex input in `input`.
pub fn vertex_cache_modules(input: &VertexCacheInput) -> Result<Vec<PassModule>, ShaderError> {
    let vs = input.vs.translate(Stage::Vertex)?;
    let consumer = input.consumer.translate(input.consumer_stage)?;
    let cache = vertex_cache_layout(&vs, &consumer, false);
    vertex_cache_passes(&vs, &cache.items, cache.stride as u32, input.vs_map, input.attribs, input.slots, input.extra_group)
}

/// The pass of `index` among the passes [`vertex_cache_modules`] made.
pub fn cache_module_for(passes: &[PassModule], index: IndexKind) -> &PassModule {
    &passes[IndexKind::ALL.iter().position(|&k| k == index).unwrap_or(0)]
}

pub fn tess_modules(input: &TessInput) -> Result<TessModules, ShaderError> {
    let vs = input.vs.translate(Stage::Vertex)?;
    let tcs = input.tcs.translate(Stage::TessControl)?;
    let mut tes = input.tes.translate(Stage::TessEval)?;
    let ti = tess_info_of(&tcs, &tes)?;
    tes.tess = Some(ti.clone());
    let (prim, verts_per_prim) = prim_of(&ti);
    let g = input.extra_group;

    // The vertex cache: the position, point size and the outputs the control shader reads.
    let cache = vertex_cache_layout(&vs, &tcs, false);
    let cache_items: Vec<WordItem> =
        cache.items.iter().map(|it| WordItem { name: it.name.clone(), acc: it.acc.clone(), ty: it.ty.clone(), word: it.word as u32 }).collect();
    let cache_stride = cache.stride as u32;

    // The control point and patch records, and which of them the evaluation shader's inputs read.
    let producer = producer_of(&tcs, &tes);
    let records = tcs_record_layouts(&tcs, &pulling_leaves, Some(&tes), Some(&producer));
    let cp_count = tcs.tess.as_ref().map_or(0, |t| t.out_vertices).max(0) as u32;
    let layout = TessLayout {
        cache_stride,
        cp_stride: records.cp.stride,
        cp_count,
        patch_stride: records.patch.stride,
        prim,
        verts_per_prim,
        max_verts: max_tess_vertices(&ti),
    };

    let caches = vertex_cache_passes(&vs, &cache.items, cache_stride, input.vs_map, input.attribs, input.slots, g)?;

    // Control pass.
    let control = {
        let entry = tcs_entry(
            &tcs,
            &TcsEntryOptions { cache_items: cache_items.clone(), cache_has_clip: false, records: records.clone(), tes: ti.clone() },
            &TcsBindings { params: extra::TCS_PARAMS, cache: extra::TCS_CACHE, cp: extra::TCS_CP, patch: extra::TCS_PATCH, args: extra::TCS_ARGS },
            g,
            &pulling_leaves,
        )
        .map_err(|e| ShaderError::new(format!("tessellation control pass: {e:?}")))?;
        let extras = vec![
            ExtraBinding { binding: extra::TCS_PARAMS, ty: ExtraType::Uniform },
            ExtraBinding { binding: extra::TCS_CACHE, ty: ExtraType::ReadOnlyStorage },
            ExtraBinding { binding: extra::TCS_CP, ty: ExtraType::Storage },
            ExtraBinding { binding: extra::TCS_PATCH, ty: ExtraType::Storage },
            ExtraBinding { binding: extra::TCS_ARGS, ty: ExtraType::Storage },
        ];
        finish(&tcs, Stage::TessControl, input.tcs_map, &entry, false, extras)?
    };

    // Evaluation: the vertex stage of the draw.
    let eval = {
        let options = TesEntryOptions {
            cp: TesControlPoints { stride: records.cp.stride, items: records.cp.items.clone(), from_cache: false },
            patch: Some(records.patch.clone()),
            cp_count,
            outputs: tes_outputs(&tes, input.tes_map)?,
            epilogue: {
                // (The evaluation shader's layer and viewport index send each primitive to one of them, as the vertex shader's do.)
                let routes: Vec<(&'static str, &'static str)> =
                    [("gl_Layer", "layer"), ("gl_ViewportIndex", "viewport")].into_iter().filter(|(n, _)| tes.builtin_outputs.contains(*n)).collect();
                let nv = input.tes_map.viewport_nv;
                let soft_depth = input.tes_map.soft_depth_varying.is_some();
                Box::new(move |v| {
                    let mut lines: Vec<String> = crate::link::position_lines(v, nv).into_iter().map(|l| format!("  {l}")).collect();
                    if soft_depth {
                        lines.extend(crate::link::soft_depth_lines(v, "_wo._wsz").into_iter().map(|l| format!("  {l}")));
                    }
                    for (name, field) in &routes {
                        lines.push(format!("  if ({name} != vk_state.{field}) {{ {v} = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f); }}"));
                    }
                    lines
                })
            },
            capture: None,
            xfb: None,
            extras: (input.tes_map.clip_distance_varying.is_some()
                || input.tes_map.cull_distance_varying.is_some()
                || input.tes_map.primitive_id_varying.is_some()
                || input.tes_map.fsr.as_ref().is_some_and(|f| f.primitive_varying.is_some())
                || input.tes_map.point_coord_varying.is_some()
                || input.tes_map.soft_depth_varying.is_some()
                || input.tes_map.line_varying.is_some())
            .then(|| VaryingExtras {
                clip_distance: input.tes_map.clip_distance_varying,
                cull_distance: input.tes_map.cull_distance_varying,
                primitive_id: input.tes_map.primitive_id_varying,
                primitive_rate: input.tes_map.fsr.as_ref().and_then(|f| f.primitive_varying),
                point_coord: input.tes_map.point_coord_varying,
                line_coord: input.tes_map.line_varying,
                soft_depth: input.tes_map.soft_depth_varying,
                ..Default::default()
            }),
            clip_distances: tes.builtin_outputs.contains("gl_ClipDistance") && !input.tes_map.clip_by_discard,
        };
        let entry = tes_vertex_entry(
            &tes,
            &options,
            &TesBindings { params: extra::TES_PARAMS, cp: extra::TES_CP, patch: Some(extra::TES_PATCH), out: None, pre: None, xfb: None },
            g,
            &pulling_leaves,
        )
        .map_err(|e| ShaderError::new(format!("tessellation evaluation: {e:?}")))?;
        let extras = vec![
            ExtraBinding { binding: extra::TES_PARAMS, ty: ExtraType::Uniform },
            ExtraBinding { binding: extra::TES_CP, ty: ExtraType::ReadOnlyStorage },
            ExtraBinding { binding: extra::TES_PATCH, ty: ExtraType::ReadOnlyStorage },
        ];
        finish(&tes, Stage::TessEval, input.tes_map, &entry, false, extras)?
    };

    Ok(TessModules { cache: caches, control, eval, layout })
}

/// A pipeline with tessellation and a geometry shader: the stages after the control shader.
pub struct TessGeometryInput<'a> {
    pub tcs: StageRef<'a>,
    pub tes: StageRef<'a>,
    pub gs: StageRef<'a>,
    /// The descriptor placement of the evaluation and the geometry stage (`flip_y` is for the geometry stage).
    pub tes_map: &'a BindingMap,
    pub gs_map: &'a BindingMap,
    /// The WebGPU group of the extra bindings.
    pub extra_group: u32,
}

pub struct TessGeometryModules {
    /// The evaluation shader as a compute pass: a cache record for every vertex slot of every patch (a patch generates up
    /// to [`TessLayout::max_verts`] vertices; the slots it does not use are marked invalid), at [`extra::TES_OUT`].
    pub capture: PassModule,
    /// The geometry shader's layout (its cache record is the evaluation shader's outputs and a validity word).
    pub layout: crate::GeometryLayout,
    /// Vertex slots per patch.
    pub per_patch: u32,
    /// The primitives the geometry shader reads (what the tessellator generates).
    pub draw: crate::GeometryDraw,
}

/// The stages a geometry shader after tessellation reads from, with the cache record that carries one evaluated vertex.
struct TessFeed {
    tes: TranslatedStage,
    gs: TranslatedStage,
    cache: gl_shader::linker::VertexCacheLayout,
    draw: crate::GeometryDraw,
}

/// The evaluation shader (with the mode both tessellation shaders declare) and the geometry shader of a pipeline.
fn tess_feed(input: &TessGeometryInput) -> Result<(TessFeed, TessInfo, TranslatedStage), ShaderError> {
    let tcs = input.tcs.translate(Stage::TessControl)?;
    let mut tes = input.tes.translate(Stage::TessEval)?;
    let ti = tess_info_of(&tcs, &tes)?;
    tes.tess = Some(ti.clone());
    let gs = input.gs.translate(Stage::Geometry)?;
    let facts = crate::geometry::facts_of(&gs)?;
    let (prim, _) = prim_of(&ti);
    let draw = match (prim, facts.input) {
        (TessPrim::Points, crate::GeometryIn::Points) => crate::GeometryDraw::Points,
        (TessPrim::Lines, crate::GeometryIn::Lines) => crate::GeometryDraw::Lines,
        (TessPrim::Triangles, crate::GeometryIn::Triangles) => crate::GeometryDraw::Triangles,
        _ => return Err(ShaderError::new("the geometry shader's input primitive is not what the tessellation generates")),
    };
    let mut cache = vertex_cache_layout(&tes, &gs, false);
    // The validity word after the outputs: the patch number + 1 of a vertex a patch generated, 0 of a slot it did not.
    cache.stride += 1;
    Ok((TessFeed { tes, gs, cache, draw }, ti, tcs))
}

/// The evaluation shader as a compute pass writing `items` (`stride` words) for every vertex slot of every patch: `per_patch`
/// slots a patch, `valid_word` (negative: none) set to the patch number + 1 in the slots it generated, a slot it did not
/// generate moved outside the clip volume.
fn tes_capture_pass(tcs: &TranslatedStage, tes: &TranslatedStage, tes_map: &BindingMap, extra_group: u32, items: Vec<TesCaptureItem>, stride: u32, valid_word: i64, per_patch: u32) -> Result<PassModule, ShaderError> {
    let producer = producer_of(tcs, tes);
    let records = tcs_record_layouts(tcs, &pulling_leaves, Some(tes), Some(&producer));
    let cp_count = tcs.tess.as_ref().map_or(0, |t| t.out_vertices).max(0) as u32;
    let options = TesEntryOptions {
        cp: TesControlPoints { stride: records.cp.stride, items: records.cp.items.clone(), from_cache: false },
        patch: Some(records.patch.clone()),
        cp_count,
        outputs: Vec::new(),
        epilogue: Box::new(|_| Vec::new()),
        capture: Some(TesCapture { items, stride, valid_word, per_patch, points: false }),
        xfb: None,
        extras: None,
        clip_distances: false,
    };
    let entry = tes_vertex_entry(
        tes,
        &options,
        &TesBindings { params: extra::TES_PARAMS, cp: extra::TES_CP, patch: Some(extra::TES_PATCH), out: Some(extra::TES_OUT), pre: None, xfb: None },
        extra_group,
        &pulling_leaves,
    )
    .map_err(|e| ShaderError::new(format!("tessellation evaluation capture: {e:?}")))?;
    let extras = vec![
        ExtraBinding { binding: extra::TES_PARAMS, ty: ExtraType::Uniform },
        ExtraBinding { binding: extra::TES_CP, ty: ExtraType::ReadOnlyStorage },
        ExtraBinding { binding: extra::TES_PATCH, ty: ExtraType::ReadOnlyStorage },
        ExtraBinding { binding: extra::TES_OUT, ty: ExtraType::Storage },
    ];
    finish(tes, Stage::TessEval, tes_map, &entry, false, extras)
}

/// The evaluation shader of a pipeline without a geometry shader as a compute pass writing a vertex record per vertex slot
/// (see `vertex_record_stride`), which a [`crate::PulledConfig::cache`] vertex stage draws: for what the evaluation
/// shader cannot do as the vertex stage of a draw (stores, points and lines larger than a pixel, polygon mode).
pub struct TessRecordsInput<'a> {
    pub tcs: StageRef<'a>,
    pub tes: StageRef<'a>,
    pub tes_map: &'a BindingMap,
    pub extra_group: u32,
}

pub struct TessRecordsModule {
    /// The capture pass, writing at [`extra::TES_OUT`].
    pub capture: PassModule,
    /// Vertex slots per patch.
    pub per_patch: u32,
    /// Words of a record.
    pub record_words: u32,
}

pub fn tess_records_module(input: &TessRecordsInput) -> Result<TessRecordsModule, ShaderError> {
    let tcs = input.tcs.translate(Stage::TessControl)?;
    let mut tes = input.tes.translate(Stage::TessEval)?;
    let ti = tess_info_of(&tcs, &tes)?;
    tes.tess = Some(ti.clone());
    let outs = crate::pulled::outputs(&tes, input.tes_map)?;
    let stride = gl_shader::pulling::vertex_record_stride(outs.iter().map(|o| &o.ty));
    let f4 = GType::Vector(ScalarKind::Float, 4);
    let distances = |name: &str, first: u32| -> Vec<TesCaptureItem> {
        let written = tes.builtin_outputs.contains(name);
        (0..2u32)
            .map(|half| {
                let acc = if written { format!("vec4<f32>({name}[{}], {name}[{}], {name}[{}], {name}[{}])", 4 * half, 4 * half + 1, 4 * half + 2, 4 * half + 3) } else { "vec4<f32>(1.0f)".to_string() };
                TesCaptureItem { acc, ty: f4.clone(), word: first + 4 * half }
            })
            .collect()
    };
    let mut items = vec![
        TesCaptureItem { acc: if tes.builtin_outputs.contains("gl_Position") { "gl_Position".into() } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)".into() }, ty: f4.clone(), word: 0 },
        TesCaptureItem { acc: if tes.builtin_outputs.contains("gl_PointSize") { "gl_PointSize".into() } else { "1.0f".into() }, ty: GType::Scalar(ScalarKind::Float), word: 4 },
    ];
    items.extend(distances("gl_ClipDistance", 5));
    items.extend(distances("gl_CullDistance", 13));
    let mut word = gl_shader::pulling::VERTEX_RECORD_HEADER;
    for o in &outs {
        items.push(TesCaptureItem { acc: o.acc.clone(), ty: o.ty.clone(), word });
        word += if let GType::Vector(_, n) = &o.ty { *n as u32 } else { 1 };
    }
    let per_patch = max_tess_vertices(&ti);
    let capture = tes_capture_pass(&tcs, &tes, input.tes_map, input.extra_group, items, stride, -1, per_patch)?;
    Ok(TessRecordsModule { capture, per_patch, record_words: stride })
}

/// The passes that count what the tessellator generates and capture the outputs of the evaluation shader to transform
/// feedback buffers (see [`tess_feedback_modules`]).
pub struct TessFeedbackModules {
    /// Vertices of a generated primitive.
    pub per: u32,
    /// Vertex slots per patch.
    pub per_patch: u32,
    /// The single-invocation pass giving every patch the index of its first generated vertex and totalling the vertices and
    /// the primitives (bindings of its own group 0: the parameters, the prefix buffer, the patch records and the GPU
    /// vertex counter; the prefix buffer holds `FEEDBACK_HEADER` words, a word per patch and four results).
    pub prefix: PassModule,
    /// The evaluation shader writing the captured outputs of the vertices that fit the buffers (bindings of the extra
    /// group: [`extra::TES_PARAMS`], [`extra::TES_CP`], [`extra::TES_PATCH`], the prefix buffer at [`extra::TES_PRE`] and a
    /// buffer at [`extra::XFB_FIRST`] + its number for each one the stage captures to); `None` when it captures nothing.
    pub capture: Option<PassModule>,
    /// The buffers (by number) the stage captures to.
    pub buffers: Vec<u32>,
    /// The buffers the capture pass binds: one for each WebGPU buffer (see the `alias` of [`tess_feedback_modules`]).
    pub primaries: Vec<u32>,
}

/// The passes of a tessellated pipeline's transform feedback: the prefix pass counts the vertices each patch generates
/// (from the levels the control pass wrote), the capture pass runs the evaluation shader again over the vertex slots of
/// every patch and writes the ones that fit. `alias` gives for each transform feedback buffer the first one bound to the same
/// WebGPU buffer (empty: none share).
pub fn tess_feedback_modules(input: &TessRecordsInput, alias: &[u32]) -> Result<TessFeedbackModules, ShaderError> {
    let tcs = input.tcs.translate(Stage::TessControl)?;
    let mut tes = input.tes.translate(Stage::TessEval)?;
    let ti = tess_info_of(&tcs, &tes)?;
    tes.tess = Some(ti.clone());
    let (_, per) = prim_of(&ti);
    let per_patch = max_tess_vertices(&ti);
    let producer = producer_of(&tcs, &tes);
    let records = tcs_record_layouts(&tcs, &pulling_leaves, Some(&tes), Some(&producer));
    let cp_count = tcs.tess.as_ref().map_or(0, |t| t.out_vertices).max(0) as u32;

    let uniform = ExtraBinding { binding: 0, ty: ExtraType::Uniform };
    let ro = |binding| ExtraBinding { binding, ty: ExtraType::ReadOnlyStorage };
    let rw = |binding| ExtraBinding { binding, ty: ExtraType::Storage };
    let prefix = PassModule { wgsl: tess_prefix_module(&ti, Some(records.patch.stride)), entry_point: "main".to_string(), extras: vec![uniform, rw(1), ro(2), rw(3)] };

    let decl = tes.xfb_decl.clone();
    let strides: Vec<u32> = decl.as_ref().map(|d| d.strides.iter().map(|&s| s.max(0) as u32).collect()).unwrap_or_default();
    let items: Vec<TesXfbItem> = decl
        .iter()
        .flat_map(|d| d.items.iter())
        .filter(|it| it.stream.unwrap_or(0) == 0)
        .map(|it| TesXfbItem { buffer: it.buffer.max(0) as u32, offset: it.offset.max(0) as u32, acc: it.acc.clone(), ty: it.ty.clone() })
        .collect();
    let mut buffers: Vec<u32> = Vec::new();
    for it in &items {
        if !buffers.contains(&it.buffer) {
            buffers.push(it.buffer);
        }
    }
    buffers.sort_unstable();
    let Some(&first) = buffers.first() else {
        return Ok(TessFeedbackModules { per, per_patch, prefix, capture: None, buffers, primaries: Vec::new() });
    };
    // The buffers that get nothing share the first one's binding.
    let alias: Vec<u32> = (0..strides.len() as u32).map(|b| if buffers.contains(&b) { alias.get(b as usize).copied().unwrap_or(b) } else { first }).collect();
    let mut primaries: Vec<u32> = Vec::new();
    for &b in &buffers {
        if !primaries.contains(&alias[b as usize]) {
            primaries.push(alias[b as usize]);
        }
    }
    let options = TesEntryOptions {
        cp: TesControlPoints { stride: records.cp.stride, items: records.cp.items.clone(), from_cache: false },
        patch: Some(records.patch.clone()),
        cp_count,
        outputs: Vec::new(),
        epilogue: Box::new(|_| Vec::new()),
        capture: None,
        xfb: Some(TesXfb { items, strides: strides.clone(), per_patch, alias: Some(alias.clone()) }),
        extras: None,
        clip_distances: false,
    };
    let entry = tes_vertex_entry(
        &tes,
        &options,
        &TesBindings {
            params: extra::TES_PARAMS,
            cp: extra::TES_CP,
            patch: Some(extra::TES_PATCH),
            out: None,
            pre: Some(extra::TES_PRE),
            xfb: Some((0..strides.len() as u32).map(|b| extra::XFB_FIRST + b).collect()),
        },
        input.extra_group,
        &pulling_leaves,
    )
    .map_err(|e| ShaderError::new(format!("tessellation evaluation transform feedback: {e:?}")))?;
    let mut extras = vec![
        ExtraBinding { binding: extra::TES_PARAMS, ty: ExtraType::Uniform },
        ExtraBinding { binding: extra::TES_CP, ty: ExtraType::ReadOnlyStorage },
        ExtraBinding { binding: extra::TES_PATCH, ty: ExtraType::ReadOnlyStorage },
        ExtraBinding { binding: extra::TES_PRE, ty: ExtraType::ReadOnlyStorage },
    ];
    extras.extend(primaries.iter().map(|&b| ExtraBinding { binding: extra::XFB_FIRST + b, ty: ExtraType::Storage }));
    let capture = finish(&tes, Stage::TessEval, input.tes_map, &entry, false, extras)?;
    Ok(TessFeedbackModules { per, per_patch, prefix, capture: Some(capture), buffers, primaries })
}

/// The capture pass of the evaluation shader, and the layout of the geometry shader that reads its records.
pub fn tess_geometry_modules(input: &TessGeometryInput) -> Result<TessGeometryModules, ShaderError> {
    let (feed, ti, tcs) = tess_feed(input)?;
    let valid_word = i64::from(feed.cache.stride) - 1;
    let items: Vec<TesCaptureItem> = feed.cache.items.iter().map(|it| TesCaptureItem { acc: it.acc.clone(), ty: it.ty.clone(), word: it.word as u32 }).collect();
    let per_patch = max_tess_vertices(&ti);
    let capture = tes_capture_pass(&tcs, &feed.tes, input.tes_map, input.extra_group, items, feed.cache.stride as u32, valid_word, per_patch)?;
    let facts = crate::geometry::facts_of(&feed.gs)?;
    let layout = crate::GeometryLayout {
        facts,
        cache_stride: feed.cache.stride as u32,
        record_stride: crate::geometry::record_layout(&feed.gs).stride as u32,
        indices_per_invocation: crate::indices_per_invocation(&facts),
    };
    Ok(TessGeometryModules { capture, layout, per_patch, draw: feed.draw })
}

/// The geometry pass over the records of the capture pass (`provoking_first` as for [`crate::geometry_pass`]).
/// `reverse_winding`: the geometry shader reads the triangles with their vertices 1 and 2 swapped (the tessellator's
/// winding with the upper left domain origin).
pub fn tess_geometry_pass(input: &TessGeometryInput, provoking_first: bool, reverse_winding: bool) -> Result<PassModule, ShaderError> {
    let (feed, _, _) = tess_feed(input)?;
    let facts = crate::geometry::facts_of(&feed.gs)?;
    let valid_word = i64::from(feed.cache.stride) - 1;
    let options = gl_shader::linker::GsOptions {
        draw_mode: feed.draw,
        cache: feed.cache.clone(),
        record: crate::geometry::record_layout(&feed.gs),
        indices_per_invocation: i64::from(crate::indices_per_invocation(&facts)),
        valid_word: Some(valid_word),
        streams: Some(i64::from(facts.streams)),
        provoking_first,
        reverse_winding,
    };
    crate::geometry::geometry_pass_module(&feed.gs, &options, input.gs_map, input.extra_group)
}

/// The GL attribute type constants the pulling code decodes by (see [`AttribFormat`]).
pub mod gl {
    pub use gl_shader::pulling::decode::{
        GL_BGR, GL_BGRA, GL_BYTE, GL_DOUBLE, GL_FLOAT, GL_HALF_FLOAT, GL_INT, GL_INT_2_10_10_10_REV, GL_SHORT, GL_UNSIGNED_BYTE, GL_UNSIGNED_INT,
        GL_UNSIGNED_INT_10F_11F_11F_REV, GL_UNSIGNED_INT_2_10_10_10_REV, GL_UNSIGNED_SHORT, PULL_SRGB8,
    };
}

/// Where the pull parameters of a vertex attribute come from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PullAttribData {
    pub location: u32,
    /// Byte offset of the attribute's first element in its slot's buffer (buffer offset + attribute offset).
    pub offset: u64,
    pub stride: u32,
    /// 0: per vertex; n: per n instances.
    pub divisor: u32,
    /// The bytes of the slot's buffer that exist (a robust pulled stage reads zeros past them).
    pub limit: u64,
}

/// The vertex attributes the pull parameters have room for (locations `0..MAX_VERTEX_ATTRIBS`).
pub const MAX_VERTEX_ATTRIBS: u32 = gl_shader::compat::GENERIC_VERTEX_ATTRIBS;

/// The values of the pull parameters of one draw.
#[derive(Clone, Debug, Default)]
pub struct PullParams {
    /// First vertex of a draw without indices.
    pub first: u32,
    /// Vertices per instance.
    pub count: u32,
    /// Byte offset of the first index in the index buffer.
    pub index_offset: u64,
    pub base_vertex: i32,
    pub base_instance: u32,
    pub instances: u32,
    pub attribs: Vec<PullAttribData>,
    /// The bytes of the index buffer that exist from its start (a robust stage reads zero for the indices past them);
    /// `None` for no limit.
    pub index_limit: Option<u64>,
}

/// The uniform buffer contents the vertex cache pass reads.
pub fn pull_uniform(p: &PullParams) -> Vec<u8> {
    pull_uniform_for(p, p.count, u64::from(p.count) * u64::from(p.instances), &[0])
}

/// The uniform buffer contents of a pass over `total` vertices, `verts_per_instance` of them to an instance (a transform
/// feedback capture pass: the primitives' vertices, the bytes each capture buffer starts at).
pub fn pull_uniform_for(p: &PullParams, verts_per_instance: u32, total: u64, xfb_base: &[u32]) -> Vec<u8> {
    use gl_shader::pulling::{write_pull_uniform, PullUniformAttr, PullUniformParams, PULL_UNIFORM_BYTES};
    let mut bytes = vec![0u8; PULL_UNIFORM_BYTES];
    let params = PullUniformParams {
        first: p.first.into(),
        count: p.count.into(),
        index_offset: p.index_offset as i64,
        base_vertex: p.base_vertex.into(),
        base_instance: p.base_instance.into(),
        verts_per_instance: Some(verts_per_instance.into()),
        total: Some(total.min(u64::from(u32::MAX)) as i64),
        xfb_base: xfb_base.iter().map(|&b| i64::from(b)).collect(),
        attrs: p
            .attribs
            .iter()
            .map(|a| PullUniformAttr { location: a.location.into(), offset: a.offset as i64, stride: a.stride.into(), divisor: a.divisor.into(), value: None })
            .collect(),
    };
    write_pull_uniform(&mut bytes, 0, &params).expect("the attribute locations are below the generic attribute count");
    let limit = p.index_limit.map_or(u32::MAX, |l| l.min(u64::from(u32::MAX)) as u32);
    gl_shader::pulling::write_pull_index_limit(&mut bytes, 0, limit).expect("the uniform holds the index limit");
    for a in &p.attribs {
        gl_shader::pulling::write_pull_limit(&mut bytes, 0, a.location.into(), a.limit.min(u64::from(u32::MAX)) as u32).expect("the attribute locations are below the generic attribute count");
    }
    bytes
}

/// The values of the tessellation parameters of one draw.
#[derive(Clone, Copy, Debug)]
pub struct TessParams {
    /// Input patch size.
    pub patch_points: u32,
    /// Vertices per instance (a multiple of the patch size is drawn; the rest is ignored).
    pub count: u32,
    pub instances: u32,
    pub layout: TessLayout,
    /// The vertex slots the capture passes give each patch (the vertices of the biggest patch of the draw); 0: the
    /// bound the passes were made with.
    pub slots_per_patch: u32,
}

/// The uniform buffer contents the control and evaluation passes read.
pub fn tess_params(p: &TessParams) -> Vec<u8> {
    let patches = p.count / p.patch_points.max(1);
    let total = patches * p.instances;
    let words: [u32; 12] = [
        patches,
        p.instances,
        p.patch_points,
        p.layout.cache_stride,
        p.layout.cp_count,
        p.layout.cp_stride,
        p.layout.patch_stride,
        total,
        p.count,
        0,
        total,
        p.slots_per_patch,
    ];
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    // Default levels (OpenGL's glPatchParameterfv for a pipeline without a control shader): unused.
    bytes.resize(gl_shader::tessellation::TESS_PARAMS_BYTES, 0);
    bytes
}

/// Numbers the patches of tessellation parameters (`tess_params`) from `base`: `gl_PrimitiveID` of a piece of a draw cut into runs of
/// its patches counts on from the draw's own.
pub fn set_tess_prim_base(params: &mut [u8], base: u32) {
    let at = gl_shader::tessellation::TESS_PRIM_BASE_AT;
    if let Some(s) = params.get_mut(at..at + 4) {
        s.copy_from_slice(&base.to_le_bytes());
    }
}

/// Numbers the primitives a pulled stage lists (`pull_uniform`) from `base` (see `set_tess_prim_base`).
pub fn set_pull_prim_base(params: &mut [u8], base: u32) {
    gl_shader::pulling::write_pull_prim_base(params, 0, base).expect("the uniform holds the primitive base");
}

/// Numbers the input primitives of geometry parameters (`geometry_uniform`) from `base` (see `set_tess_prim_base`).
pub fn set_geometry_prim_base(params: &mut [u8], base: u32) {
    let at = gl_shader::linker::geometry::GS_PRIM_BASE_WORD * 4;
    if let Some(s) = params.get_mut(at..at + 4) {
        s.copy_from_slice(&base.to_le_bytes());
    }
}

#[cfg(test)]
mod prim_base_tests {
    use super::*;

    #[test]
    fn the_primitive_base_has_a_word_of_its_own_in_each_parameter_block() {
        // (The words the shaders read: `_WTessParams.primBase`, `_WGsParams.primBase`, `_WPull.primBase`.)
        assert!(gl_shader::tessellation::TESS_PARAMS_WGSL.contains("defInner: vec2<f32>, primBase: u32"));
        assert!(gl_shader::linker::geometry::GS_PARAMS_WGSL.contains("res: u32, primBase: u32"));
        let mut t = vec![0u8; gl_shader::tessellation::TESS_PARAMS_BYTES];
        set_tess_prim_base(&mut t, 7);
        assert_eq!(&t[72..76], &7u32.to_le_bytes());
        assert_eq!(t.iter().filter(|&&b| b != 0).count(), 1);
        let mut g = vec![0u8; gl_shader::linker::geometry::GS_PARAMS_BYTES as usize];
        set_geometry_prim_base(&mut g, 9);
        assert_eq!(&g[36..40], &9u32.to_le_bytes());
        let mut p = vec![0u8; gl_shader::pulling::PULL_UNIFORM_BYTES];
        set_pull_prim_base(&mut p, 11);
        assert_eq!(&p[52..56], &11u32.to_le_bytes());
    }
}
