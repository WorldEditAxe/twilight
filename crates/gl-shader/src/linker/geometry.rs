//! Geometry emulation: geometry shader records, compute emulation and the passthrough vertex stage.
//! Ports `src/glsl/linker/geometry.ts`. The record / option types (`GsRecordLayout`, `VertexCacheLayout`,
//! `GsOptions`) are declared in `types.rs`; `matchProducer` lives in `matching.rs`.
use std::sync::LazyLock;

use indexmap::IndexSet;
use regex::Regex;

use super::gl_support::LResult as Result;
use super::io::{io_leaves, io_slots, IoLeaf, IoSlot, LinkError};
pub use super::matching::match_producer;
use super::types::*;
use super::varyings::packed_output_fields;
use super::vertex::{clip_epilogue, gs_record_rejected, interp, io_type};
use crate::pulling::{VaryingExtras, VERTEX_RECORD_HEADER};
use crate::translator::stage_types::{InterfaceVarRef, TranslatedStage};
use crate::types::{scalar_kind, wgsl_scalar, GType, ScalarKind};

// ---------------------------------------------------------------------------
// Geometry shader emulation (compute) and the passthrough vertex stage drawing its output.

/// Record words of each component of each interface slot of `leaves` (see ioSlots; a double leaf is two words).
pub fn slot_words(leaves: &[IoLeaf], word: &dyn Fn(usize) -> i64) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < leaves.len() {
        let l = &leaves[i];
        if l.comp.is_none() {
            let n = if let GType::Vector(_, n) = &l.ty { *n as i64 } else { 1 };
            out.push((0..n).map(|c| word(i) + c).collect());
            i += 1;
            continue;
        }
        if leaves.get(i + 1).is_some_and(|nx| nx.comp == Some(2) && nx.loc == l.loc) {
            out.push(vec![word(i), word(i) + 1, word(i + 1), word(i + 1) + 1]);
            i += 1;
        } else {
            out.push(vec![word(i), word(i) + 1]);
        }
        i += 1;
    }
    out
}

/// Spilled varyings read from records: the record word of every component of every packed location (-1: unused).
pub fn spill_words_for(varyings: &VaryingAssignment, outputs: &[InterfaceVarRef], leaf_word: &dyn Fn(&str, usize) -> Option<i64>) -> Vec<Vec<i64>> {
    let Some(p) = &varyings.packed else { return Vec::new() };
    let mut words: Vec<Vec<i64>> = p.locs.iter().map(|_| vec![-1, -1, -1, -1]).collect();
    for o in outputs {
        let o = o.borrow();
        let Some(place) = p.outputs.get(&o.name) else { continue };
        let leaves = io_leaves(&o.ty, &o.accessor);
        for (si, ws) in slot_words(&leaves, &|i| leaf_word(&o.name, i).unwrap_or(0)).iter().enumerate() {
            for (c, w) in ws.iter().enumerate() {
                if let Some(q) = place.get(si).and_then(|s| s.get(c)) {
                    if let Some(slot) = words.get_mut(q.loc as usize).and_then(|l| l.get_mut(q.comp as usize)) {
                        *slot = *w;
                    }
                }
            }
        }
    }
    words
}

/// Vertex records of a vertex shader (vertexRecordStride): the packed locations follow the header as vec4s.
pub fn vertex_record_spill_words(varyings: &VaryingAssignment) -> Vec<Vec<i64>> {
    varyings
        .packed
        .as_ref()
        .map(|p| &p.locs[..])
        .unwrap_or(&[])
        .iter()
        .enumerate()
        .map(|(i, _)| (0..4).map(|c| VERTEX_RECORD_HEADER as i64 + 4 * i as i64 + c).collect())
        .collect()
}

/// Layout of a geometry output vertex record: position, varyings (leaves), primitive id.
pub fn gs_record_layout(gs: &TranslatedStage) -> GsRecordLayout {
    let mut word = 4;
    let mut leaves = Vec::new();
    for o in &gs.outputs {
        let o = o.borrow();
        for (i, l) in io_leaves(&o.ty, &o.accessor).into_iter().enumerate() {
            let n = if let GType::Vector(_, n) = &l.ty { *n as i64 } else { 1 };
            leaves.push(GsRecordLeaf { name: o.name.clone(), leaf: i as i64, acc: l.acc, ty: l.ty, word });
            word += n;
        }
    }
    let prim_word = word;
    word += 1;
    let layer_word = word;
    word += 1;
    let viewport_word = word;
    word += 1;
    let mut clip_word = -1;
    let mut cull_word = -1;
    if gs.builtin_outputs.contains("gl_ClipDistance") {
        clip_word = word;
        word += 8;
    }
    if gs.builtin_outputs.contains("gl_CullDistance") {
        cull_word = word;
        word += 8;
    }
    let psize_word = if gs.builtin_outputs.contains("gl_PointSize") {
        word += 1;
        word - 1
    } else {
        -1
    };
    GsRecordLayout { stride: word, leaves, prim_word, rate_word: -1, layer_word, viewport_word, clip_word, cull_word, psize_word }
}

pub fn vertex_cache_layout(vs: &TranslatedStage, gs: &TranslatedStage, separate: bool) -> VertexCacheLayout {
    let mut items = vec![
        VertexCacheItem {
            name: "gl_Position".to_string(),
            acc: if vs.builtin_outputs.contains("gl_Position") { "gl_Position".to_string() } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)".to_string() },
            ty: GType::Vector(ScalarKind::Float, 4),
            word: 0,
        },
        VertexCacheItem {
            name: "gl_PointSize".to_string(),
            acc: if vs.builtin_outputs.contains("gl_PointSize") { "gl_PointSize".to_string() } else { "1.0f".to_string() },
            ty: GType::Scalar(ScalarKind::Float),
            word: 4,
        },
    ];
    let mut word = 5;
    for b in ["gl_ClipDistance", "gl_CullDistance"] {
        if !vs.builtin_outputs.contains(b) {
            continue;
        }
        for i in 0..8 {
            items.push(VertexCacheItem { name: format!("{b}[{i}]"), acc: format!("{b}[{i}]"), ty: GType::Scalar(ScalarKind::Float), word });
            word += 1;
        }
    }
    for inp in &gs.inputs {
        let Some(out) = match_producer(&vs.outputs, &gs.inputs, inp, separate) else { continue };
        let inp_name = inp.borrow().name.clone();
        let out = out.borrow();
        for (i, l) in io_leaves(&out.ty, &out.accessor).into_iter().enumerate() {
            let n = if let GType::Vector(_, n) = &l.ty { *n as i64 } else { 1 };
            items.push(VertexCacheItem { name: format!("{inp_name}#{i}"), acc: l.acc, ty: l.ty, word });
            word += n;
        }
    }
    VertexCacheLayout { stride: word, items }
}

/// res: word of the prefix buffer where the transform feedback prefix pass writes its results (after the per-invocation words).
pub const GS_PARAMS_WGSL: &str = "struct _WGsParams { count: u32, prims: u32, instances: u32, total: u32, dead: u32, p0: u32, p1: u32, p2: u32, res: u32, primBase: u32, q1: u32, q2: u32 }";
/// Bytes of _WGsParams.
pub const GS_PARAMS_BYTES: i64 = 48;
/// Word of `_WGsParams.primBase`: the number of the draw's first input primitive (a piece of a draw too big for the passes, cut into
/// runs of its primitives, numbers them from the draw's own), added to `gl_PrimitiveIDIn`.
pub const GS_PRIM_BASE_WORD: usize = 9;

pub fn word_read(buf: &str, word: &str, t: &GType) -> String {
    let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
    let s = scalar_kind(t);
    let comp = |k: usize| {
        let w = format!("{buf}[{word} + {k}u]");
        match s {
            Some(ScalarKind::Float) => format!("bitcast<f32>({w})"),
            Some(ScalarKind::Int) => format!("bitcast<i32>({w})"),
            _ => w,
        }
    };
    if n == 1 {
        return comp(0);
    }
    format!("vec{n}<{}>({})", s.map(wgsl_scalar).unwrap_or("undefined"), (0..n).map(comp).collect::<Vec<_>>().join(", "))
}

pub fn word_writes(buf: &str, word: &str, t: &GType, v: &str) -> Vec<String> {
    let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
    let s = scalar_kind(t);
    (0..n)
        .map(|k| {
            let c = if n == 1 { v.to_string() } else { format!("{v}.{}", &"xyzw"[k..k + 1]) };
            format!("{buf}[{word} + {k}u] = {};", if s == Some(ScalarKind::Uint) { c } else { format!("bitcast<u32>({c})") })
        })
        .collect()
}

/// Bindings of the geometry emulation entry (`b` of `geometryEntry`).
#[derive(Clone, Copy, Debug)]
pub struct GsBindings {
    pub params: i64,
    pub cache: i64,
    pub out: i64,
    pub idx: i64,
}

static RE_R_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[r \+ (\d+)u - 0u \+ (\d+)u\]").unwrap());

pub fn geometry_entry(st: &TranslatedStage, o: &GsOptions, b: &GsBindings, g: i64) -> Result<String> {
    geometry_entry_with(st, o, b, g, false)
}

/// [`geometry_entry`]; `stream_prims`: the vertex streams 1 to 3 have the output primitive of stream 0 (lines or triangles:
/// Vulkan's `transformFeedbackStreamsLinesTriangles`), each with the index list of `indices_per_invocation` entries per
/// invocation that stream 0 has (OpenGL's streams 1 to 3 are point lists; for points the two are the same). Then the
/// shader calls `_w_gs_end_s{n}()` for `EndStreamPrimitive(n)`.
pub fn geometry_entry_with(st: &TranslatedStage, o: &GsOptions, b: &GsBindings, g: i64, stream_prims: bool) -> Result<String> {
    let gi = st.geometry.as_ref().ok_or_else(|| LinkError::new("Cannot read properties of undefined"))?;
    let mut out: Vec<String> = vec![GS_PARAMS_WGSL.to_string()];
    out.push(format!("@group({g}) @binding({}) var<uniform> _wgp: _WGsParams;", b.params));
    out.push(format!("@group({g}) @binding({}) var<storage, read> _wvc: array<u32>;", b.cache));
    out.push(format!("@group({g}) @binding({}) var<storage, read_write> _wgo: array<u32>;", b.out));
    out.push(format!("@group({g}) @binding({}) var<storage, read_write> _wgi: array<u32>;", b.idx));
    let r = &o.record;
    let max_v = gi.max_vertices;
    for v in ["_wgs_base", "_wgs_v", "_wgs_n", "_wgs_ib", "_wgs_ic", "_wgs_p0", "_wgs_p1", "_wgs_prim"] {
        out.push(format!("var<private> {v}: u32;"));
    }
    let streams = gi.streams.unwrap_or(1).min(o.streams.unwrap_or(1));
    let ipi = o.indices_per_invocation;
    let stream_assembly = stream_prims && streams > 1 && !matches!(gi.output, crate::translator::stage_types::GsOutput::Points);
    if streams > 1 {
        out.push("var<private> _wgs_id: u32;".to_string());
        for s in 0..streams - 1 {
            out.push(format!("var<private> _wgs_ic{}: u32;", s + 1));
            if stream_assembly {
                for v in ["n", "p0_", "p1_"] {
                    out.push(format!("var<private> _wgs_{v}{}: u32;", s + 1));
                }
            }
        }
    }
    // EmitVertex
    let mut emit: Vec<String> = Vec::new();
    emit.push(format!("  if (_wgs_v >= {max_v}u) {{ return; }}"));
    emit.push("  let slot = _wgs_base + _wgs_v;".to_string());
    emit.push(format!("  let r = slot * {}u;", r.stride));
    let pos = if st.builtin_outputs.contains("gl_Position") { "gl_Position" } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)" };
    emit.extend(word_writes("_wgo", "r", &GType::Vector(ScalarKind::Float, 4), pos).into_iter().map(|x| format!("  {x}")));
    for l in &r.leaves {
        for x in word_writes("_wgo", &format!("r + {}u - 0u", l.word), &l.ty, &l.acc) {
            let x = RE_R_WORD.replace(&x, |c: &regex::Captures| {
                let a: i64 = c[1].parse().unwrap_or(0);
                let k: i64 = c[2].parse().unwrap_or(0);
                format!("[r + {}u]", a + k)
            });
            emit.push(format!("  {x}"));
        }
    }
    emit.push(format!(
        "  _wgo[r + {}u] = {};",
        r.prim_word,
        if st.builtin_outputs.contains("gl_PrimitiveID") { "bitcast<u32>(gl_PrimitiveID)" } else { "_wgs_prim" }
    ));
    if r.rate_word >= 0 {
        let rate = if st.builtin_outputs.contains("gl_PrimitiveShadingRateEXT") { "bitcast<u32>(gl_PrimitiveShadingRateEXT)" } else { "0u" };
        emit.push(format!("  _wgo[r + {}u] = {rate};", r.rate_word));
    }
    // NV_viewport_array2 (see gsRecordRejected): a viewport_relative layer has bit 30 set, a viewport mask bit 31.
    let layer_bits = if st.builtin_outputs.contains("gl_Layer") {
        format!("bitcast<u32>(gl_Layer){}", if st.viewport_relative_layer { " | 0x40000000u" } else { "" })
    } else {
        "0u".to_string()
    };
    emit.push(format!("  _wgo[r + {}u] = {layer_bits};", r.layer_word));
    emit.push(format!(
        "  _wgo[r + {}u] = {};",
        r.viewport_word,
        if st.builtin_outputs.contains("gl_ViewportMask") {
            "(bitcast<u32>(gl_ViewportMask[0]) & 0xffffu) | 0x80000000u"
        } else if st.builtin_outputs.contains("gl_ViewportIndex") {
            "bitcast<u32>(gl_ViewportIndex)"
        } else {
            "0u"
        }
    ));
    if r.clip_word >= 0 {
        emit.push(format!("  for (var _wk = 0u; _wk < 8u; _wk++) {{ _wgo[r + {}u + _wk] = bitcast<u32>(gl_ClipDistance[_wk]); }}", r.clip_word));
    }
    if r.psize_word >= 0 {
        emit.push(format!("  _wgo[r + {}u] = bitcast<u32>(gl_PointSize);", r.psize_word));
    }
    if r.cull_word >= 0 {
        emit.push(format!("  for (var _wk = 0u; _wk < 8u; _wk++) {{ _wgo[r + {}u + _wk] = bitcast<u32>(gl_CullDistance[_wk]); }}", r.cull_word));
    }
    // Primitive assembly into list indices: the provoking vertex first (WebGPU flat interpolation), the GL winding kept.
    // Last-vertex convention: the newest (last emitted) vertex; first-vertex convention: the oldest. (Consumers that
    // need the GL vertex order find it from the newest vertex, the highest slot: see gsXfbModules.)
    let pf = o.provoking_first;
    // The assembly of the vertex just recorded (at `slot`), for the state of one vertex stream: its list (`ib`), the entries
    // of it made (`ic`), the vertices of its primitive so far (`n`) and the two before the new one (`p0`, `p1`).
    let assembly = |ib: &str, ic: &str, n: &str, p0: &str, p1: &str| -> Vec<String> {
        let mut a: Vec<String> = Vec::new();
        match gi.output {
            crate::translator::stage_types::GsOutput::TriangleStrip => {
                a.push(format!("  if ({n} >= 2u) {{"));
                a.push(format!("    let ip = {ib} + {ic} * 3u;"));
                if pf {
                    a.push(format!("    if (({n} & 1u) == 0u) {{ _wgi[ip] = {p0}; _wgi[ip + 1u] = {p1}; _wgi[ip + 2u] = slot; }}"));
                    a.push(format!("    else {{ _wgi[ip] = {p0}; _wgi[ip + 1u] = slot; _wgi[ip + 2u] = {p1}; }}"));
                } else {
                    a.push(format!("    if (({n} & 1u) == 0u) {{ _wgi[ip] = slot; _wgi[ip + 1u] = {p0}; _wgi[ip + 2u] = {p1}; }}"));
                    a.push(format!("    else {{ _wgi[ip] = slot; _wgi[ip + 1u] = {p1}; _wgi[ip + 2u] = {p0}; }}"));
                }
                a.push(format!("    {ic}++;"));
                a.push("  }".to_string());
                a.push(format!("  {p0} = {p1}; {p1} = slot;"));
            }
            crate::translator::stage_types::GsOutput::LineStrip => {
                a.push(if pf {
                    format!("  if ({n} >= 1u) {{ let ip = {ib} + {ic} * 2u; _wgi[ip] = {p1}; _wgi[ip + 1u] = slot; {ic}++; }}")
                } else {
                    format!("  if ({n} >= 1u) {{ let ip = {ib} + {ic} * 2u; _wgi[ip] = slot; _wgi[ip + 1u] = {p1}; {ic}++; }}")
                });
                a.push(format!("  {p1} = slot;"));
            }
            _ => a.push(format!("  _wgi[{ib} + {ic}] = slot; {ic}++;")),
        }
        a
    };
    // The record of a vertex (what the assembly follows), for the emit functions of the other streams.
    let rec: Vec<String> = emit.clone();
    emit.extend(assembly("_wgs_ib", "_wgs_ic", "_wgs_n", "_wgs_p0", "_wgs_p1"));
    emit.push("  _wgs_v++; _wgs_n++;".to_string());
    out.push(format!("fn _w_gs_emit() {{\n{}\n}}", emit.join("\n")));
    // EmitStreamVertex(s), s > 0: the vertex record, then the stream's list (of points, or of the output primitive).
    for s in 1..streams {
        if stream_assembly {
            let ib = format!("(_wgp.p{} + _wgs_id * {ipi}u)", s - 1);
            let asm = assembly(&ib, &format!("_wgs_ic{s}"), &format!("_wgs_n{s}"), &format!("_wgs_p0_{s}"), &format!("_wgs_p1_{s}"));
            out.push(format!("fn _w_gs_emit_s{s}() {{\n{}\n{}\n  _wgs_v++; _wgs_n{s}++;\n}}", rec.join("\n"), asm.join("\n")));
            out.push(format!("fn _w_gs_end_s{s}() {{ _wgs_n{s} = 0u; }}"));
        } else {
            out.push(format!(
                "fn _w_gs_emit_s{s}() {{\n{}\n  _wgi[_wgp.p{} + _wgs_id * {ipi}u + _wgs_ic{s}] = slot;\n  _wgs_ic{s}++;\n  _wgs_v++;\n}}",
                rec.join("\n"),
                s - 1
            ));
            out.push(format!("fn _w_gs_end_s{s}() {{}}"));
        }
    }
    for s in streams..4 {
        out.push(format!("fn _w_gs_emit_s{s}() {{}}"));
    }
    let dead_streams = |ic: &dyn Fn(i64) -> String| -> Vec<String> {
        (0..streams - 1).map(|k| format!("  for (var i = {}; i < {ipi}u; i++) {{ _wgi[_wgp.p{k} + id * {ipi}u + i] = _wgp.dead; }}", ic(k + 1))).collect()
    };
    out.push("fn _w_gs_end() { _wgs_n = 0u; }".to_string());
    // Input vertex k of primitive p -> sequence position.
    let map: String = match o.draw_mode {
        GsDrawMode::Points => "return p;".to_string(),
        GsDrawMode::Lines => "return 2u * p + k;".to_string(),
        GsDrawMode::LineStrip => "return p + k;".to_string(),
        GsDrawMode::LineLoop => "return (p + k) % _wgp.count;".to_string(),
        GsDrawMode::LinesAdjacency => "return 4u * p + k;".to_string(),
        GsDrawMode::LineStripAdjacency => "return p + k;".to_string(),
        GsDrawMode::Triangles if o.reverse_winding => "return 3u * p + select(k, 3u - k, k > 0u);".to_string(),
        GsDrawMode::Triangles => "return 3u * p + k;".to_string(),
        GsDrawMode::TriangleStrip => "if ((p & 1u) == 0u) { return p + k; }\n  return array<u32, 3>(p + 1u, p, p + 2u)[k];".to_string(),
        GsDrawMode::TriangleFan => "if (k == 0u) { return 0u; }\n  return p + k;".to_string(),
        GsDrawMode::TrianglesAdjacency => "return 6u * p + k;".to_string(),
        GsDrawMode::TriangleStripAdjacency => {
            // GL 4.6 table 10.1 (triangle strips with adjacency), in GS input order
            // (1st, adj 1-2, 2nd, adj 2-3, 3rd, adj 3-1).
            format!(
                "let i = p;
  let last = p + 1u == _wgp.prims;
  var v: array<u32, 6>;
  if (_wgp.prims == 1u) {{ v = array<u32, 6>(0u, 1u, 2u, 5u, 4u, 3u); }}
  else if (i == 0u) {{ v = array<u32, 6>(0u, 1u, 2u, 6u, 4u, 3u); }}
  else if ((i & 1u) == 1u) {{ v = array<u32, 6>(2u * i + 2u, 2u * i - 2u, 2u * i, 2u * i + 3u, 2u * i + 4u, select(2u * i + 6u, 2u * i + 5u, last));{} }}
  else {{ v = array<u32, 6>(2u * i, 2u * i - 2u, 2u * i + 2u, select(2u * i + 6u, 2u * i + 5u, last), 2u * i + 4u, 2u * i + 3u); }}
  return v[k];",
                if o.provoking_first {
                    "
    // First-vertex convention: rotated so that the provoking vertex (2i) is input vertex 0, the winding kept.
    v = array<u32, 6>(v[2], v[3], v[4], v[5], v[0], v[1]);"
                } else {
                    ""
                }
            )
        }
    };
    out.push(format!("fn _w_gs_seq(p: u32, k: u32) -> u32 {{\n  {map}\n}}"));
    // Main.
    let mut m: Vec<String> = Vec::new();
    let inv = gi.invocations;
    m.push("  let id = gid.x + gid.y * nwg.x * 64u;".to_string());
    m.push(format!("  if (id == 0u) {{ for (var w = 0u; w < 4u; w++) {{ _wgo[_wgp.dead * {}u + w] = 0x7fc00000u; }} }}", r.stride));
    m.push("  if (id >= _wgp.total) { return; }".to_string());
    m.push(format!("  let inv = id % {inv}u;"));
    m.push(format!("  let p = (id / {inv}u) % _wgp.prims;"));
    m.push(format!("  let inst = id / ({inv}u * _wgp.prims);"));
    if let Some(vw) = o.valid_word {
        m.push(format!("  if (_wvc[(inst * _wgp.count + _w_gs_seq(p, 0u)) * {}u + {vw}u] == 0u) {{", o.cache.stride));
        m.push(format!("    for (var i = 0u; i < {}u; i++) {{ _wgi[id * {}u + i] = _wgp.dead; }}", o.indices_per_invocation, o.indices_per_invocation));
        m.extend(dead_streams(&|_| "0u".to_string()).into_iter().map(|l| format!("  {l}")));
        m.push("    return;".to_string());
        m.push("  }".to_string());
    }
    for k in 0..gi.verts {
        m.push("  {".to_string());
        m.push(format!("    let rec = (inst * _wgp.count + _w_gs_seq(p, {k}u)) * {}u;", o.cache.stride));
        if st.builtin_inputs.contains("gl_in") {
            m.push(format!("    gl_in[{k}].gl_Position = {};", word_read("_wvc", "rec", &GType::Vector(ScalarKind::Float, 4))));
            m.push(format!("    gl_in[{k}].gl_PointSize = {};", word_read("_wvc", "rec + 4u", &GType::Scalar(ScalarKind::Float))));
            for it in &o.cache.items {
                if it.name.starts_with("gl_ClipDistance[") || it.name.starts_with("gl_CullDistance[") {
                    m.push(format!("    gl_in[{k}].{} = {};", it.name, word_read("_wvc", &format!("rec + {}u", it.word), &it.ty)));
                }
            }
        }
        for inp in &st.inputs {
            let inp = inp.borrow();
            let acc = inp.accessor.split("$k").collect::<Vec<_>>().join(&k.to_string());
            for (i, l) in io_leaves(&inp.ty, &acc).iter().enumerate() {
                let key = format!("{}#{i}", inp.name);
                if let Some(item) = o.cache.items.iter().find(|it| it.name == key) {
                    m.push(format!("    {} = {};", l.acc, word_read("_wvc", &format!("rec + {}u", item.word), &l.ty)));
                }
            }
        }
        m.push("  }".to_string());
    }
    // After tessellation (records with a valid word = patch number + 1), the input primitive is the patch.
    if st.builtin_inputs.contains("gl_PrimitiveIDIn") {
        m.push(match o.valid_word {
            Some(vw) => format!("  gl_PrimitiveIDIn = i32(_wvc[(inst * _wgp.count + _w_gs_seq(p, 0u)) * {}u + {vw}u]) - 1;", o.cache.stride),
            None => "  gl_PrimitiveIDIn = i32(p + _wgp.primBase);".to_string(),
        });
    }
    if st.builtin_inputs.contains("gl_InvocationID") {
        m.push("  gl_InvocationID = i32(inv);".to_string());
    }
    m.push(format!("  _wgs_base = id * {max_v}u;"));
    m.push(format!("  _wgs_ib = id * {}u;", o.indices_per_invocation));
    m.push("  _wgs_v = 0u;".to_string());
    m.push("  _wgs_n = 0u;".to_string());
    m.push("  _wgs_ic = 0u;".to_string());
    m.push("  _wgs_prim = p + _wgp.primBase;".to_string());
    if streams > 1 {
        m.push("  _wgs_id = id;".to_string());
        for s in 0..streams - 1 {
            m.push(format!("  _wgs_ic{} = 0u;", s + 1));
            if stream_assembly {
                for v in ["n", "p0_", "p1_"] {
                    m.push(format!("  _wgs_{v}{} = 0u;", s + 1));
                }
            }
        }
    }
    m.push(format!("  {}();", st.main_fn));
    let per = match gi.output {
        crate::translator::stage_types::GsOutput::TriangleStrip => 3,
        crate::translator::stage_types::GsOutput::LineStrip => 2,
        _ => 1,
    };
    m.push(format!("  for (var i = _wgs_ic * {per}u; i < {}u; i++) {{ _wgi[_wgs_ib + i] = _wgp.dead; }}", o.indices_per_invocation));
    m.extend(dead_streams(&|s| if stream_assembly { format!("_wgs_ic{s} * {per}u") } else { format!("_wgs_ic{s}") }));
    out.push(format!("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n{}\n}}", m.join("\n")));
    Ok(out.join("\n"))
}

/// The record word of a component of a vector output (`spv_cg_out0[0][2]`: component 2 of the leaf `spv_cg_out0[0]`), the way
/// outputs that share a location through the Component decoration are captured.
fn component_word(record: &GsRecordLayout, acc: &str) -> Option<i64> {
    let (head, tail) = acc.rsplit_once('[')?;
    let c: i64 = tail.strip_suffix(']')?.parse().ok()?;
    let leaf = record.leaves.iter().find(|l| l.acc == head)?;
    let n = if let GType::Vector(_, n) = &leaf.ty { i64::from(*n) } else { 1 };
    (c < n).then_some(leaf.word + c)
}

/// One captured output of [`gs_xfb_modules`].
#[derive(Clone, Debug)]
pub struct GsXfbItem {
    pub buffer: i64,
    pub offset: i64,
    pub acc: String,
    pub ty: GType,
}

static RE_CLIP_CULL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^gl_(Clip|Cull)Distance\[(\d+)\]$").unwrap());

/// Geometry shader transform feedback: a single-invocation prefix pass counting the primitives each GS
/// invocation emitted (header: capture buffer word bases [0..3], capacity in vertices [4], GPU base flag
/// [5], start vertex [6]; per invocation prefix from word 8, then total / generated / written primitives),
/// and a capture pass writing the captured outputs of every emitted primitive in GL order.
/// Returns `(prefix, capture)`.
pub fn gs_xfb_modules(record: &GsRecordLayout, per: i64, ipi: i64, items: &[GsXfbItem], strides: &[i64], counter: i64, alias: &[i64]) -> (String, String) {
    let al = |b: i64| alias.get(b as usize).copied().unwrap_or(b);
    let max_prims = 1.max(ipi.div_euclid(per));
    let prefix = format!(
        "{GS_PARAMS_WGSL}
@group(0) @binding(0) var<uniform> _wgp: _WGsParams;
@group(0) @binding(1) var<storage, read> _wgi: array<u32>;
@group(0) @binding(2) var<storage, read_write> _wpre: array<u32>;
@group(0) @binding(3) var<storage, read_write> _wbase: array<u32>;
@compute @workgroup_size(1)
fn main() {{
  let gpuBase = _wpre[5u] != 0u;
  var start = 0u;
  if (gpuBase) {{ start = _wbase[{counter}]; }}
  _wpre[6u] = start;
  var sum = 0u;
  for (var id = 0u; id < _wgp.total; id++) {{
    _wpre[8u + id] = sum;
    for (var j = 0u; j < {max_prims}u; j++) {{
      if (_wgi[id * {ipi}u + j * {per}u] == _wgp.dead) {{ break; }}
      sum++;
    }}
  }}
  let verts = sum * {per}u;
  let cap = _wpre[4u];
  let fit = select(0u, min(verts, cap - start), cap > start) / {per}u * {per}u;
  _wpre[8u + _wgp.res] = sum;
  _wpre[8u + _wgp.res + 1u] = sum;
  _wpre[8u + _wgp.res + 2u] = fit / {per}u;
  _wpre[8u + _wgp.res + 3u] = select(0u, 1u, fit / {per}u < sum);
  if (gpuBase) {{ _wbase[{counter}] = start + fit; }}
}}"
    );
    let mut lines: Vec<String> = vec![
        GS_PARAMS_WGSL.to_string(),
        "@group(0) @binding(0) var<uniform> _wgp: _WGsParams;".to_string(),
        "@group(0) @binding(1) var<storage, read> _wgi: array<u32>;".to_string(),
        "@group(0) @binding(2) var<storage, read> _wgo: array<u32>;".to_string(),
        "@group(0) @binding(3) var<storage, read> _wpre: array<u32>;".to_string(),
    ];
    // Only the bindings of buffers the items write (one per GPU buffer: aliased bindings share it).
    let bufs: IndexSet<i64> = items.iter().map(|it| al(it.buffer)).collect();
    for b in &bufs {
        lines.push(format!("@group(0) @binding({}) var<storage, read_write> _wxb{b}: array<u32>;", 4 + b));
    }
    let mut m: Vec<String> = vec![
        "  let t = gid.x + gid.y * nwg.x * 64u;".to_string(),
        format!("  let id = t / {max_prims}u;"),
        format!("  let j = t % {max_prims}u;"),
        "  if (id >= _wgp.total) { return; }".to_string(),
        format!("  let base = id * {ipi}u + j * {per}u;"),
        "  if (_wgi[base] == _wgp.dead) { return; }".to_string(),
        format!("  let v0 = _wpre[6u] + (_wpre[8u + id] + j) * {per}u;"),
        format!("  if (v0 + {per}u > _wpre[4u]) {{ return; }}"),
        // Index entries are a rotation of the GL order (the provoking vertex first, see geometryEntry): the GL order
        // ends with the newest vertex, the highest slot.
        "  var q = 0u;".to_string(),
        format!("  for (var k = 1u; k < {per}u; k++) {{ if (_wgi[base + k] > _wgi[base + q]) {{ q = k; }} }}"),
        format!("  for (var k = 0u; k < {per}u; k++) {{"),
        format!("    let r = _wgi[base + (q + 1u + k) % {per}u] * {}u;", record.stride),
        "    let vi = v0 + k;".to_string(),
    ];
    for it in items {
        // Built-in outputs have fixed words of the record (gl_Layer, gl_ViewportIndex, gl_PrimitiveID, ...).
        let cd = RE_CLIP_CULL.captures(&it.acc);
        let fixed = match it.acc.as_str() {
            "gl_Position" => Some(0),
            "gl_Layer" => Some(record.layer_word),
            "gl_ViewportIndex" => Some(record.viewport_word),
            "gl_PrimitiveID" => Some(record.prim_word),
            "gl_PointSize" => Some(record.psize_word),
            _ => None,
        };
        let word: Option<i64> = match (fixed, &cd) {
            (Some(w), _) => Some(w),
            (None, Some(c)) => {
                let base = if &c[1] == "Clip" { record.clip_word } else { record.cull_word };
                Some(base + c[2].parse::<i64>().unwrap_or(0))
            }
            (None, None) => record.leaves.iter().find(|l| l.acc == it.acc).map(|l| l.word).or_else(|| component_word(record, &it.acc)),
        };
        let Some(word) = word else { continue };
        if word < 0 {
            continue;
        }
        if let Some(c) = &cd {
            if (if &c[1] == "Clip" { record.clip_word } else { record.cull_word }) < 0 {
                continue;
            }
        }
        let n = if let GType::Vector(_, n) = &it.ty { *n as i64 } else { 1 };
        for cc in 0..n {
            let stride = strides.get(it.buffer as usize).copied().unwrap_or(0);
            m.push(format!(
                "    _wxb{}[_wpre[{}u] + vi * {}u + {}u] = _wgo[r + {}u];",
                al(it.buffer),
                it.buffer,
                crate::jsnum::fmt(stride as f64 / 4.0),
                crate::jsnum::fmt(it.offset as f64 / 4.0 + cc as f64),
                word + cc
            ));
        }
    }
    m.push("  }".to_string());
    lines.push(format!("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n{}\n}}", m.join("\n")));
    let also = &["crates/gl-shader/src/linker/types.rs"];
    (
        crate::tag_wgsl!(
            "single-invocation compute pass of geometry shader transform feedback: counts the primitives each geometry shader invocation emitted \
             and prefix-sums them, so that the capture pass knows where each one writes.",
            prefix,
            also = also
        ),
        crate::tag_wgsl!(
            "compute pass of geometry shader transform feedback: writes the captured outputs of every emitted primitive to the transform feedback \
             buffers in GL order.",
            lines.join("\n"),
            also = also
        ),
    )
}

/// Options of [`gs_passthrough_module`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GsPassthroughOptions {
    pub clip_distances: bool,
    pub per: i64,
    pub point_quads: bool,
}

/// Passthrough vertex module drawing geometry shader output records. Without cull distances it is drawn
/// with the GS index buffer; with them (`per` vertices per output primitive) it is a non-indexed draw that
/// reads the index buffer itself and drops primitives whose vertices all have one negative cull distance.
pub fn gs_passthrough_module(gs: &TranslatedStage, record: &GsRecordLayout, varyings: &VaryingAssignment, extras: &VaryingExtras, o: &GsPassthroughOptions) -> Result<String> {
    let cull = record.cull_word >= 0;
    // Point sprites: each output point is drawn as two triangles (6 vertices) of its point size.
    let quads = o.point_quads;
    let clip_builtin = o.clip_distances && record.clip_word >= 0;
    let mut lines: Vec<String> = Vec::new();
    if clip_builtin {
        lines.push("enable clip_distances;".to_string());
    }
    lines.push(COMMON_WGSL.to_string());
    lines.push("struct _WPT { _w_hdr: _WHeader }".to_string());
    lines.push("@group(0) @binding(0) var<uniform> _u: _WPT;".to_string());
    lines.push("@group(0) @binding(1) var<storage, read> _wgo: array<u32>;".to_string());
    // Spilled varyings: the fragment stage reads the records of the primitive (non-indexed draw).
    let sp = extras.spill_index.is_some();
    // Lines read their vertices through the index list (non-indexed draw), each line its own pair (see lineNudge).
    let line_list = !quads && o.per == 2;
    if cull || quads || sp || line_list {
        lines.push("@group(0) @binding(2) var<storage, read> _wgi: array<u32>;".to_string());
    }
    let mut fields: Vec<String> = vec!["  @builtin(position) @invariant _wpos: vec4<f32>,".to_string()];
    let quad_pos: Vec<String> = if quads {
        vec![
            "  let _wqc = vi % 6u;".to_string(),
            "  let _wcx = array<f32, 6>(-1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f)[_wqc];".to_string(),
            "  let _wcy = array<f32, 6>(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f)[_wqc];".to_string(),
            "  let _wvp = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));".to_string(),
            format!(
                "  let _wps = clamp(select(_u._w_hdr.b.w, {}, (_u._w_hdr.a.w & 4i) != 0i), 1.0f, 2048.0f);",
                if record.psize_word >= 0 { format!("bitcast<f32>(_wgo[r + {}u])", record.psize_word) } else { "1.0f".to_string() }
            ),
            // (in GL clip space, before the epilogue's Y flip)
            "  _wp = vec4<f32>(_wp.xy + vec2<f32>(_wcx, _wcy) * _wps / _wvp * _wp.w, _wp.zw);".to_string(),
        ]
    } else {
        Vec::new()
    };
    // Lines: a line exactly on a pixel boundary (an edge of the framebuffer, a horizontal line at an integer window y)
    // touches the diamonds of the pixels on both sides only at their corners, where GL lets the implementation perturb
    // the endpoints (GL 4.6 section 14.5.1); GL drivers light the pixels above / right of it, the GPU's rectangle lines
    // neither (piglit nv_fill_rectangle gs-lines-ignore-fill-rect: a line on the bottom edge lights row 0). Both
    // vertices of a line move 1/128 pixel along its minor axis (up / right), which changes neither its fragments
    // elsewhere nor the interpolation along it.
    let line_nudge: Vec<String> = if line_list {
        vec![
            format!("  let _wrb = _wgi[vi ^ 1u] * {}u;", record.stride),
            format!("  let _wpb = {};", word_read("_wgo", "_wrb", &GType::Vector(ScalarKind::Float, 4))),
            "  if (_wp.w > 0.0f && _wpb.w > 0.0f) {".to_string(),
            "    let _wvn = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));".to_string(),
            "    let _wd = (_wpb.xy / _wpb.w - _wp.xy / _wp.w) * _wvn;".to_string(),
            "    let _wn = select(vec2<f32>(1.0f, 0.0f), vec2<f32>(0.0f, 1.0f), abs(_wd.x) >= abs(_wd.y)) * (2.0f / 128.0f) / _wvn;".to_string(),
            "    _wp = vec4<f32>(_wp.xy + _wn * _wp.w, _wp.zw);".to_string(),
            "  }".to_string(),
        ]
    } else {
        Vec::new()
    };
    let first = if quads {
        format!("  let r = _wgi[vi / 6u] * {}u;", record.stride)
    } else if cull || sp || line_list {
        format!("  let r = _wgi[vi] * {}u;", record.stride)
    } else {
        format!("  let r = vi * {}u;", record.stride)
    };
    let mut body: Vec<String> = vec![first, format!("  var _wp = {};", word_read("_wgo", "r", &GType::Vector(ScalarKind::Float, 4)))];
    body.extend(quad_pos);
    body.extend(line_nudge);
    body.extend(clip_epilogue("_wp"));
    body.push("  var _wo: _wVSOut;".to_string());
    body.push("  _wo._wpos = _wp;".to_string());
    // Layered / multi-viewport rendering: this draw only keeps primitives of one layer / viewport.
    body.push(format!(
        "  if ({}) {{ _wo._wpos = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f); }}",
        gs_record_rejected(
            &format!("_wgo[r + {}u]", record.layer_word),
            &format!("_wgo[r + {}u]", record.viewport_word),
            "(_u._w_hdr.a.w & (1i << 16u)) != 0i",
            "(_u._w_hdr.a.w & (1i << 17u)) != 0i",
            "bitcast<u32>(_u._w_hdr.d.y)",
            "bitcast<u32>(_u._w_hdr.d.z)"
        )
    ));
    if cull {
        body.push(format!("  let _wpi = vi / {}u;", o.per));
        body.push("  var _wcm = 0xffu;".to_string());
        body.push(format!("  for (var j = 0u; j < {}u; j++) {{", o.per));
        body.push(format!("    let rr = _wgi[_wpi * {}u + j] * {}u;", o.per, record.stride));
        body.push("    var mj = 0u;".to_string());
        body.push(format!("    for (var k = 0u; k < 8u; k++) {{ if (bitcast<f32>(_wgo[rr + {}u + k]) < 0.0f) {{ mj |= 1u << k; }} }}", record.cull_word));
        body.push("    _wcm &= mj;".to_string());
        body.push("  }".to_string());
        body.push("  if (_wcm != 0u) { _wo._wpos = vec4<f32>(0.0f, 0.0f, 0.0f, -1.0f); }".to_string());
    }
    if record.clip_word >= 0 {
        // Only enabled clip planes (GL_CLIP_DISTANCEi) clip.
        body.push("  var _wcd: array<f32, 8>;".to_string());
        body.push("  let _wcen = (_u._w_hdr.a.w >> 8u) & 0xffi;".to_string());
        body.push(format!("  for (var k = 0u; k < 8u; k++) {{ _wcd[k] = select(1.0f, bitcast<f32>(_wgo[r + {}u + k]), ((_wcen >> k) & 1i) != 0i); }}", record.clip_word));
        if clip_builtin {
            fields.push("  @builtin(clip_distances) _wcdo: array<f32, 8>,".to_string());
            body.push("  _wo._wcdo = _wcd;".to_string());
        }
    }
    if let Some(cd) = extras.clip_distance {
        fields.push(format!("  @location({cd}) _wcd0: vec4<f32>,"));
        fields.push(format!("  @location({}) _wcd1: vec4<f32>,", cd + 1));
        // The values written (unmasked: the fragment stage reads them and masks its clip test).
        let cw = |k: i64| format!("bitcast<f32>(_wgo[r + {}u + {k}u])", record.clip_word);
        if record.clip_word >= 0 {
            body.push(format!("  _wo._wcd0 = vec4<f32>({}, {}, {}, {});", cw(0), cw(1), cw(2), cw(3)));
            body.push(format!("  _wo._wcd1 = vec4<f32>({}, {}, {}, {});", cw(4), cw(5), cw(6), cw(7)));
        } else {
            body.push("  _wo._wcd0 = vec4<f32>(1.0f);".to_string());
            body.push("  _wo._wcd1 = vec4<f32>(1.0f);".to_string());
        }
    }
    if let Some(cu) = extras.cull_distance {
        fields.push(format!("  @location({cu}) _wcu0: vec4<f32>,"));
        fields.push(format!("  @location({}) _wcu1: vec4<f32>,", cu + 1));
        if cull {
            let w = |k: i64| format!("bitcast<f32>(_wgo[r + {}u])", record.cull_word + k);
            body.push(format!("  _wo._wcu0 = vec4<f32>({});", (0..4).map(w).collect::<Vec<_>>().join(", ")));
            body.push(format!("  _wo._wcu1 = vec4<f32>({});", (4..8).map(w).collect::<Vec<_>>().join(", ")));
        } else {
            body.push("  _wo._wcu0 = vec4<f32>(1.0f);".to_string());
            body.push("  _wo._wcu1 = vec4<f32>(1.0f);".to_string());
        }
    }
    let mut k = 0;
    let mut packed_items: Vec<(String, Vec<IoSlot>)> = Vec::new();
    for out in &gs.outputs {
        let out = out.borrow();
        let Some(loc) = varyings.outputs.get(&out.name) else { continue };
        let ls = io_leaves(&out.ty, &out.accessor);
        // Leaves read from the record, then packed into inter-stage slots (doubles share locations).
        let mut vals: Vec<IoLeaf> = Vec::new();
        for (i, l) in ls.iter().enumerate() {
            let rl = record
                .leaves
                .iter()
                .find(|x| x.name == out.name && x.leaf == i as i64)
                .ok_or_else(|| LinkError::new("Cannot read properties of undefined (reading 'word')"))?;
            vals.push(IoLeaf { acc: word_read("_wgo", &format!("r + {}u", rl.word), &l.ty), ..l.clone() });
        }
        if varyings.packed.is_some() {
            packed_items.push((out.name.clone(), io_slots(&vals)));
            continue;
        }
        for slot in io_slots(&vals) {
            let f = format!("_wv{k}");
            k += 1;
            let consumer = varyings.consumers.as_ref().and_then(|c| c.get(&out.name));
            let ip = match consumer {
                Some(c) => interp(&c.borrow(), Some(&slot.ty)),
                None => interp(&out, Some(&slot.ty)),
            };
            fields.push(format!("  @location({}){ip} {f}: {},", loc + slot.loc, io_type(&slot.ty)?));
            body.push(format!("  _wo.{f} = {};", slot.value));
        }
    }
    if let Some(packed) = &varyings.packed {
        for pf in packed_output_fields(packed, &packed_items) {
            if pf.spilled {
                continue;
            }
            fields.push(format!("  @location({}){} {}: {},", pf.loc, pf.interp, pf.field, io_type(&pf.ty)?));
            body.push(format!("  _wo.{} = {};", pf.field, pf.acc));
        }
    }
    if let Some(si) = extras.spill_index {
        // Records of the output primitive's vertices (index order: provoking vertex first) and barycentrics.
        fields.push(format!("  @location({si}) @interpolate(flat) _wspi: vec4<u32>,"));
        let per = if quads { 1 } else { o.per };
        let p0 = if quads { "vi / 6u".to_string() } else { format!("(vi / {per}u) * {per}u") };
        let idx: Vec<String> = (0..3).map(|j: i64| format!("_wgi[{p0} + {}u] * {}u", j.min(per - 1), record.stride)).collect();
        body.push(format!("  _wo._wspi = vec4<u32>({}, 0u);", idx.join(", ")));
        let kk = if quads { "0u".to_string() } else { format!("vi % {per}u") };
        let bc = format!("vec2<f32>(select(0.0f, 1.0f, {kk} == 1u), select(0.0f, 1.0f, {kk} == 2u))");
        if let Some(b) = extras.spill_bary {
            fields.push(format!("  @location({b}) _wspb: vec2<f32>,"));
            body.push(format!("  _wo._wspb = {bc};"));
        }
        if let Some(b) = extras.spill_bary_linear {
            fields.push(format!("  @location({b}) @interpolate(linear) _wspl: vec2<f32>,"));
            body.push(format!("  _wo._wspl = {bc};"));
        }
    }
    if let Some(p) = extras.primitive_id {
        fields.push(format!("  @location({p}) @interpolate(flat) _wpid: u32,"));
        body.push(format!("  _wo._wpid = _wgo[r + {}u];", record.prim_word));
    }
    if let Some(p) = extras.point_coord {
        fields.push(format!("  @location({p}) _wpc: vec2<f32>,"));
        // GL_POINT_SPRITE_COORD_ORIGIN upper left: (0, 0) at the top left corner.
        body.push(if quads { "  _wo._wpc = vec2<f32>((_wcx + 1.0f) * 0.5f, (1.0f - _wcy) * 0.5f);".to_string() } else { "  _wo._wpc = vec2<f32>(0.5f, 0.5f);".to_string() });
    }
    lines.push(format!("struct _wVSOut {{\n{}\n}}", fields.join("\n")));
    lines.push(format!("@vertex\nfn main(@builtin(vertex_index) vi: u32) -> _wVSOut {{\n{}\n  return _wo;\n}}", body.join("\n")));
    Ok(crate::tag_wgsl!(
        "vertex stage that draws the output records of a geometry shader (primitives the geometry shader compute pass wrote to a buffer), \
         expanding point sprites and dropping culled primitives.",
        lines.join("\n"),
        also = &["crates/gl-shader/src/linker/vertex.rs", "crates/gl-shader/src/linker/types.rs"]
    ))
}
