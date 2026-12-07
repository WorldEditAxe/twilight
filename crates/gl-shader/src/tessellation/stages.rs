//! Tessellation: TCS / prefix / expand compute modules and the control point / patch record layouts.
//! Ports `src/glsl/tessellation/stages.ts`.
use super::tessellator::{tess_output_verts, tessellator_wgsl, TESS_PARAMS_WGSL};
use crate::pulling::IoLeaf;
use crate::translator::stage_types::{InterfaceVar, InterfaceVarRef, TessInfo, TranslatedStage};
use crate::types::{scalar_kind, wgsl_scalar, GType, ScalarKind};
use crate::{CompileError, Result};

// ---------------------------------------------------------------------------
// Record layouts

#[derive(Clone, Debug, PartialEq)]
pub struct WordItem {
    /// Interface name + '#' + leaf index, or a builtin name.
    pub name: String,
    pub acc: String,
    pub ty: GType,
    pub word: u32,
}

/// `{ stride, items }` of a record layout.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RecordLayout {
    pub stride: u32,
    pub items: Vec<WordItem>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct TessRecordLayouts {
    /// Control point record (position, point size, then per-vertex outputs).
    pub cp: RecordLayout,
    /// Patch record (outer[4], inner[2], then patch outputs).
    pub patch: RecordLayout,
}

/// `Leaves`: the interface leaves of a value (`ioLeaves`).
pub type Leaves<'a> = &'a dyn Fn(&GType, &str) -> Vec<IoLeaf>;

fn words(t: &GType) -> u32 {
    if let GType::Vector(_, n) = t {
        *n
    } else {
        1
    }
}

/// Layouts of the TCS output buffers (`tcs` given) for the consumer TES inputs.
pub fn tcs_record_layouts(
    tcs: &TranslatedStage,
    io_leaves: Leaves,
    tes: Option<&TranslatedStage>,
    producer_of: Option<&dyn Fn(&InterfaceVar) -> Option<InterfaceVarRef>>,
) -> TessRecordLayouts {
    let mut cp_items: Vec<WordItem> = Vec::new();
    let mut w: u32 = 5;
    if tcs.builtin_outputs.contains("gl_out") {
        // gl_out[].gl_ClipDistance / gl_CullDistance (read by the TES as gl_in[].gl_ClipDistance / gl_CullDistance).
        for b in ["gl_ClipDistance", "gl_CullDistance"] {
            for i in 0..8 {
                cp_items.push(WordItem { name: format!("{b}[{i}]"), acc: format!("gl_out[$k].{b}[{i}]"), ty: GType::Scalar(ScalarKind::Float), word: w });
                w += 1;
            }
        }
    }
    for o in &tcs.outputs {
        let o = o.borrow();
        if o.patch {
            continue;
        }
        for (i, l) in io_leaves(&o.ty, &o.accessor).into_iter().enumerate() {
            let n = words(&l.ty);
            cp_items.push(WordItem { name: format!("{}#{i}", o.name), acc: l.acc, ty: l.ty, word: w });
            w += n;
        }
    }
    let cp_stride = w;
    let mut p_items: Vec<WordItem> = Vec::new();
    w = 6;
    for o in &tcs.outputs {
        let o = o.borrow();
        if !o.patch {
            continue;
        }
        for (i, l) in io_leaves(&o.ty, &o.accessor).into_iter().enumerate() {
            let n = words(&l.ty);
            p_items.push(WordItem { name: format!("{}#{i}", o.name), acc: l.acc, ty: l.ty, word: w });
            w += n;
        }
    }
    // Evaluation inputs matched to outputs of another name (by location): the same words under the input's name,
    // ahead of the items (an output may have the input's name and another location).
    let mut alias_cp: Vec<WordItem> = Vec::new();
    let mut alias_p: Vec<WordItem> = Vec::new();
    if let (Some(tes), Some(producer_of)) = (tes, producer_of) {
        for inp in &tes.inputs {
            let inp = inp.borrow();
            let Some(o) = producer_of(&inp) else { continue };
            let oname = o.borrow().name.clone();
            if oname == inp.name {
                continue;
            }
            let list = if inp.patch { &p_items } else { &cp_items };
            let prefix = format!("{oname}#");
            let found: Vec<WordItem> = list
                .iter()
                .filter(|x| x.name.starts_with(&prefix))
                .map(|it| WordItem { name: format!("{}{}", inp.name, &it.name[oname.len()..]), ..it.clone() })
                .collect();
            if inp.patch {
                alias_p.extend(found);
            } else {
                alias_cp.extend(found);
            }
        }
    }
    alias_cp.extend(cp_items);
    alias_p.extend(p_items);
    TessRecordLayouts { cp: RecordLayout { stride: cp_stride, items: alias_cp }, patch: RecordLayout { stride: w, items: alias_p } }
}

pub fn read_words(buf: &str, word: &str, t: &GType) -> String {
    let n = words(t);
    let s = scalar_kind(t);
    let comp = |k: u32| {
        let x = format!("{buf}[{word} + {k}u]");
        match s {
            Some(ScalarKind::Float) => format!("bitcast<f32>({x})"),
            Some(ScalarKind::Int) => format!("bitcast<i32>({x})"),
            _ => x,
        }
    };
    if n == 1 {
        return comp(0);
    }
    let cs: Vec<String> = (0..n).map(comp).collect();
    format!("vec{n}<{}>({})", wgsl_scalar(s.unwrap_or(ScalarKind::Float)), cs.join(", "))
}

pub fn write_words(buf: &str, word: &str, t: &GType, v: &str) -> Vec<String> {
    let n = words(t);
    let s = scalar_kind(t);
    let mut out = Vec::new();
    for k in 0..n {
        let c = if n == 1 { v.to_string() } else { format!("{v}.{}", ['x', 'y', 'z', 'w'][k as usize]) };
        out.push(format!("{buf}[{word} + {k}u] = {};", if s == Some(ScalarKind::Uint) { c } else { format!("bitcast<u32>({c})") }));
    }
    out
}

pub struct TcsEntryOptions {
    /// Vertex cache layout (vertex shader outputs consumed by the TCS).
    pub cache_items: Vec<WordItem>,
    pub cache_has_clip: bool,
    pub records: TessRecordLayouts,
    /// TES configuration (for the primitive count).
    pub tes: TessInfo,
}

/// Bindings of the TCS compute entry (`b` of `tcsEntry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TcsBindings {
    pub params: u32,
    pub cache: u32,
    pub cp: u32,
    pub patch: u32,
    pub args: u32,
}

fn indent(v: Vec<String>, pre: &str) -> impl Iterator<Item = String> + '_ {
    v.into_iter().map(move |x| format!("{pre}{x}"))
}

/// Compute entry for the tessellation control shader.
pub fn tcs_entry(st: &TranslatedStage, o: &TcsEntryOptions, b: &TcsBindings, g: u32, io_leaves: Leaves) -> Result<String> {
    let n = st.tess.as_ref().ok_or_else(|| CompileError::internal("tess info missing"))?.out_vertices;
    let mut out: Vec<String> = vec![TESS_PARAMS_WGSL.to_string(), tessellator_wgsl(&o.tes)];
    out.push(format!("@group({g}) @binding({}) var<uniform> _wtp: _WTessParams;", b.params));
    out.push(format!("@group({g}) @binding({}) var<storage, read> _wvc: array<u32>;", b.cache));
    out.push(format!("@group({g}) @binding({}) var<storage, read_write> _wcp: array<u32>;", b.cp));
    out.push(format!("@group({g}) @binding({}) var<storage, read_write> _wpp: array<u32>;", b.patch));
    out.push(format!("@group({g}) @binding({}) var<storage, read_write> _wargs: array<atomic<u32>>;", b.args));
    let mut m: Vec<String> = Vec::new();
    m.push("  let pid = wid.x + wid.y * nwg.x;".into());
    m.push("  if (pid >= _wtp.total) { return; }".into());
    m.push("  let _wpatch = pid % _wtp.patches;".into());
    m.push("  let inst = pid / _wtp.patches;".into());
    m.push("  for (var k = 0u; k < _wtp.pv; k++) {".into());
    m.push("    let rec = (inst * _wtp.count + _wpatch * _wtp.pv + k) * _wtp.cacheStride;".into());
    if st.builtin_inputs.contains("gl_in") {
        m.push(format!("    gl_in[k].gl_Position = {};", read_words("_wvc", "rec", &GType::Vector(ScalarKind::Float, 4))));
        m.push(format!("    gl_in[k].gl_PointSize = {};", read_words("_wvc", "rec + 4u", &GType::Scalar(ScalarKind::Float))));
        for it in &o.cache_items {
            if it.name.starts_with("gl_ClipDistance[") || it.name.starts_with("gl_CullDistance[") {
                m.push(format!("    gl_in[k].{} = {};", it.name, read_words("_wvc", &format!("rec + {}u", it.word), &it.ty)));
            }
        }
    }
    for inp in &st.inputs {
        let inp = inp.borrow();
        if inp.patch {
            continue;
        }
        for (i, l) in io_leaves(&inp.ty, &inp.accessor.replace("$k", "k")).into_iter().enumerate() {
            let key = format!("{}#{i}", inp.name);
            if let Some(item) = o.cache_items.iter().find(|it| it.name == key) {
                m.push(format!("    {} = {};", l.acc, read_words("_wvc", &format!("rec + {}u", item.word), &l.ty)));
            }
        }
    }
    m.push("  }".into());
    if st.builtin_inputs.contains("gl_InvocationID") {
        m.push("  gl_InvocationID = i32(li);".into());
    }
    if st.builtin_inputs.contains("gl_PrimitiveID") {
        m.push("  gl_PrimitiveID = i32(_wpatch + _wtp.primBase);".into());
    }
    if st.builtin_inputs.contains("gl_PatchVerticesIn") {
        m.push("  gl_PatchVerticesIn = i32(_wtp.pv);".into());
    }
    m.push(format!("  {}();", st.main_fn));
    m.push("  workgroupBarrier();".into());
    m.push(format!("  let r = (pid * {n}u + li) * {}u;", o.records.cp.stride));
    if st.builtin_outputs.contains("gl_out") {
        m.extend(indent(write_words("_wcp", "r", &GType::Vector(ScalarKind::Float, 4), "gl_out[li].gl_Position"), "  "));
        m.extend(indent(write_words("_wcp", "r + 4u", &GType::Scalar(ScalarKind::Float), "gl_out[li].gl_PointSize"), "  "));
    }
    for it in &o.records.cp.items {
        m.extend(indent(write_words("_wcp", &format!("r + {}u", it.word), &it.ty, &it.acc.replace("$k", "li")), "  "));
    }
    m.push("  if (li == 0u) {".into());
    m.push(format!("    let q = pid * {}u;", o.records.patch.stride));
    let lv = |arr: &str, k: usize, dflt: String| if st.builtin_outputs.contains(arr) { format!("{arr}[{k}]") } else { dflt };
    let ov: Vec<String> = (0..4).map(|k| lv("gl_TessLevelOuter", k, format!("_wtp.defOuter[{k}]"))).collect();
    m.push(format!("    let ov = vec4<f32>({});", ov.join(", ")));
    let iv: Vec<String> = (0..2).map(|k| lv("gl_TessLevelInner", k, format!("_wtp.defInner[{k}]"))).collect();
    m.push(format!("    let iv = vec2<f32>({});", iv.join(", ")));
    m.push("    for (var k = 0u; k < 4u; k++) { _wpp[q + k] = bitcast<u32>(ov[k]); }".into());
    m.push("    _wpp[q + 4u] = bitcast<u32>(iv.x);".into());
    m.push("    _wpp[q + 5u] = bitcast<u32>(iv.y);".into());
    for it in &o.records.patch.items {
        m.extend(indent(write_words("_wpp", &format!("q + {}u", it.word), &it.ty, &it.acc), "    "));
    }
    m.push("    atomicMax(&_wargs[0], _w_tess_vcount(_w_lv(ov, iv)));".into());
    m.push("  }".into());
    out.push(format!(
        "@compute @workgroup_size({n})\nfn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n{}\n}}",
        m.join("\n")
    ));
    Ok(out.join("\n"))
}

pub const TESS_PREFIX_HEADER: u32 = 8;

/// Reads the six level words of patch `q` into `ov` / `iv` (shared by the prefix and expand modules).
fn patch_levels(index: &str, stride: u32, pad: &str) -> String {
    format!(
        "let q = {index} * {stride}u;\n{pad}let lv = _w_lv(vec4<f32>(bitcast<f32>(_wpp[q]), bitcast<f32>(_wpp[q + 1u]), bitcast<f32>(_wpp[q + 2u]), bitcast<f32>(_wpp[q + 3u])), vec2<f32>(bitcast<f32>(_wpp[q + 4u]), bitcast<f32>(_wpp[q + 5u])));"
    )
}

/// Single-invocation compute module computing, for every patch instance, the index of its first emitted
/// vertex (exclusive prefix sum of the vertex counts), then the total vertex count, the number of
/// generated primitives and the number of primitives that fit the capacity (header word 4).
pub fn tess_prefix_module(t: &TessInfo, patch_stride: Option<u32>) -> String {
    let mut out: Vec<String> = vec![TESS_PARAMS_WGSL.to_string(), tessellator_wgsl(t)];
    out.push("@group(0) @binding(0) var<uniform> _wtp: _WTessParams;".into());
    out.push("@group(0) @binding(1) var<storage, read_write> _wpre: array<u32>;".into());
    if patch_stride.is_some() {
        out.push("@group(0) @binding(2) var<storage, read> _wpp: array<u32>;".into());
    }
    out.push("@group(0) @binding(3) var<storage, read_write> _wbase: array<u32>;".into());
    let h = TESS_PREFIX_HEADER;
    let vpo = tess_output_verts(t);
    let lv = match patch_stride {
        Some(s) => patch_levels("i", s, "    "),
        None => "let lv = _w_lv(_wtp.defOuter, _wtp.defInner.xy);".to_string(),
    };
    out.push(format!(
        "@compute @workgroup_size(1)
fn main() {{
  // Header word 5: start after the vertices already written by earlier GPU-counted draws (_wbase).
  let gpuBase = _wpre[5u] != 0u;
  var start = 0u;
  if (gpuBase) {{ start = _wbase[0]; }}
  var sum = 0u;
  for (var i = 0u; i < _wtp.total; i++) {{
    _wpre[{h}u + i] = start + sum;
    {lv}
    sum += _w_tess_vcount(lv);
  }}
  let cap = _wpre[4u];
  let fit = select(0u, min(sum, cap - start), cap > start);
  _wpre[{h}u + _wtp.p1] = sum;
  _wpre[{h}u + _wtp.p1 + 1u] = sum / {vpo}u;
  _wpre[{h}u + _wtp.p1 + 2u] = fit / {vpo}u;
  if (gpuBase) {{ _wbase[0] = start + fit; }}
}}"
    ));
    crate::tag_wgsl!(
        "single-invocation compute pass of tessellated transform feedback: gives every patch instance the index of its first emitted vertex \
         (prefix sum of the vertex counts) and totals the vertices and primitives that fit the capture buffer.",
        out.join("\n"),
        also = &["crates/gl-shader/src/tessellation/tessellator.rs"]
    )
}

/// Compute module expanding vertex records evaluated once per tessellated point (`points_per` slots per patch
/// instance, binding 1) into records per emitted vertex (`per_patch` slots, binding 2); slack slots get a
/// position outside the clip volume (valid_word < 0) or a zero valid word. Binding 0: parameters, 3: patch records.
pub fn tess_expand_module(t: &TessInfo, patch_stride: Option<u32>, stride: u32, points_per: u32, per_patch: u32, valid_word: i64) -> String {
    let mut out: Vec<String> = vec![TESS_PARAMS_WGSL.to_string(), tessellator_wgsl(t)];
    out.push("@group(0) @binding(0) var<uniform> _wtp: _WTessParams;".into());
    out.push("@group(0) @binding(1) var<storage, read> _wsrc: array<u32>;".into());
    out.push("@group(0) @binding(2) var<storage, read_write> _wdst: array<u32>;".into());
    if patch_stride.is_some() {
        out.push("@group(0) @binding(3) var<storage, read> _wpp: array<u32>;".into());
    }
    let lv = match patch_stride {
        Some(s) => patch_levels("ii", s, "  "),
        None => "let lv = _w_lv(_wtp.defOuter, _wtp.defInner.xy);".to_string(),
    };
    let slack = if valid_word < 0 {
        "_wdst[d] = bitcast<u32>(2.0f); _wdst[d + 1u] = bitcast<u32>(2.0f); _wdst[d + 2u] = bitcast<u32>(2.0f); _wdst[d + 3u] = bitcast<u32>(1.0f);".to_string()
    } else {
        format!("_wdst[d + {valid_word}u] = 0u;")
    };
    out.push(format!(
        "@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
  let id = gid.x + gid.y * nwg.x * 64u;
  let ii = id / {per_patch}u;
  let vi = id % {per_patch}u;
  if (ii >= _wtp.total) {{ return; }}
  {lv}
  let d = id * {stride}u;
  if (vi >= _w_tess_vcount(lv)) {{ {slack} return; }}
  let s = (ii * {points_per}u + _w_tess_vpoint(lv, vi)) * {stride}u;
  for (var k = 0u; k < {stride}u; k++) {{ _wdst[d + k] = _wsrc[s + k]; }}
}}"
    ));
    crate::tag_wgsl!(
        "compute pass of a tessellated draw: expands the vertex records evaluated once per tessellated point into one record per emitted vertex, \
         with slack slots moved outside the clip volume.",
        out.join("\n"),
        also = &["crates/gl-shader/src/tessellation/tessellator.rs"]
    )
}
