//! Vertex pulling: the pulled vertex entry point generator. Ports `src/glsl/pulling/entry.ts`.
use std::collections::HashSet;

use super::capture::{capture_entry, io_type_of};
use super::config::{
    vertex_record_stride, CaptureConfig, FaceFilter, PullConfig, PullIndex, PullOutput, PullPolygon, PullPrim, VaryingExtras,
    PRIM_WORD_SHIFT, PULL_WGSL_STRUCTS, VERTEX_RECORD_HEADER,
};
use super::decode::{attrib_bytes, decode_attrib, GL_DOUBLE, PULL_HELPERS};
use crate::fp64lib::fp64_source;
use crate::translator::stage_types::TranslatedStage;
use crate::types::{contains64, scalar_kind, wgsl_scalar, GType, ScalarKind};
use crate::{CompileError, Result};

macro_rules! pushm {
    ($m:expr, $($x:expr),+ $(,)?) => { $( $m.push(String::from($x)); )+ };
}

/// One column of a double-precision vertex input (`doubleColumns`): location offset (one per column), component
/// count and accessor.
#[derive(Clone, Debug, PartialEq)]
pub struct DoubleColumn {
    pub loc: i64,
    pub n: u32,
    pub acc: String,
}

/// Columns of a double-precision vertex input.
///
/// `wide`: Vulkan locations, where a dvec3 / dvec4 (a column of that size too) takes two; GL attribute indices take one.
pub fn double_columns(t: &GType, acc: &str, wide: bool) -> Vec<DoubleColumn> {
    fn rec(out: &mut Vec<DoubleColumn>, t: &GType, acc: &str, mut loc: i64, wide: bool) -> i64 {
        match t {
            GType::Array(of, n) => {
                for i in 0..*n.max(&0) {
                    loc = rec(out, of, &format!("{acc}[{i}]"), loc, wide);
                }
                loc
            }
            GType::Matrix(m) => {
                let step = if wide && m.r > 2 { 2 } else { 1 };
                for i in 0..m.c {
                    out.push(DoubleColumn { loc: loc + i as i64 * step, n: m.r, acc: format!("{acc}[{i}]") });
                }
                loc + m.c as i64 * step
            }
            _ => {
                let n = if let GType::Vector(_, n) = t { *n } else { 1 };
                out.push(DoubleColumn { loc, n, acc: acc.to_string() });
                loc + if wide && n > 2 { 2 } else { 1 }
            }
        }
    }
    let mut out = Vec::new();
    rec(&mut out, t, acc, 0, wide);
    out
}

/// One output of the vertex stage (`PullEntryInput.outputs` element).
#[derive(Clone, Debug, PartialEq)]
pub struct PullOutputVar {
    pub field: String,
    pub loc: u32,
    pub ty: GType,
    /// Interpolation attribute text (with its leading space, e.g. " @interpolate(flat)"), or "".
    pub interp: String,
    pub acc: String,
    pub spilled: bool,
}

/// An interface leaf (`IoLeaf` of linker/io.ts): defined once, in `linker::io`.
pub use crate::linker::io::IoLeaf;

/// `PullEntryInput.bindings`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PullBindings {
    pub pull: u32,
    pub slots: Vec<u32>,
    pub index: Option<u32>,
    pub cache: Option<u32>,
}

pub struct PullEntryInput<'a> {
    /// Transform feedback capture: emit a compute entry point instead of a vertex entry.
    pub capture: Option<CaptureConfig>,
    pub st: &'a TranslatedStage,
    /// Attribute name -> base location.
    pub attrib_location: Box<dyn Fn(&str) -> i64 + 'a>,
    pub outputs: Vec<PullOutputVar>,
    pub extras: VaryingExtras,
    pub bindings: PullBindings,
    pub group: u32,
    pub io_leaves: Box<dyn Fn(&GType, &str) -> Vec<IoLeaf> + 'a>,
    pub epilogue: Box<dyn Fn(&str) -> Vec<String> + 'a>,
    pub clip_distances: bool,
}

fn once(fetched: &mut HashSet<String>, body: &mut Vec<String>, key: String, line: String) {
    if !fetched.insert(key) {
        return;
    }
    body.push(line);
}

/// Statements running the shader for the vertices `seqs` of one primitive into _wv0.., and the cull test.
fn run_prim(m: &mut Vec<String>, cull: bool, seqs: &[&str]) {
    for (j, q) in seqs.iter().enumerate() {
        m.push(format!("  var _wv{j} = _w_runvs(_w_elem({q}), ii);"));
    }
    if cull {
        let ands: Vec<String> = (0..seqs.len()).map(|j| format!("_w_cneg(_wv{j})")).collect();
        m.push(format!("  let _wculled = ({}) != 0u;", ands.join(" & ")));
    }
}

/// Pick vertex j (expression) of the evaluated primitive.
fn pick(m: &mut Vec<String>, n: usize, j: &str) -> String {
    if n == 1 {
        return "  var v = _wv0;".to_string();
    }
    let vs: Vec<String> = (0..n).map(|k| format!("_wv{k}")).collect();
    m.push(format!("  var _wvs = array<_WVs, {n}>({});", vs.join(", ")));
    format!("  var v = _wvs[{j}];")
}

/// Spilled varyings: the records of the primitive's vertices (emitted order) and this vertex's barycentrics.
fn spill(m: &mut Vec<String>, sp: bool, seqs: &[&str], bary: &str) {
    if !sp {
        return;
    }
    let recs: Vec<String> = (0..3).map(|j| format!("_w_rec({}, ii)", seqs[j.min(seqs.len() - 1)])).collect();
    m.push(format!("  _wspr = vec4<u32>({}, 0u);", recs.join(", ")));
    m.push(format!("  _wspc = {bary};"));
}

fn rd_cache(t: &GType, w: u32) -> String {
    let n = if let GType::Vector(_, n) = t { *n } else { 1 };
    let sk = scalar_kind(t).unwrap_or(ScalarKind::Float);
    let comp = |k: u32| {
        if sk == ScalarKind::Uint {
            format!("_wvcache[r + {}u]", w + k)
        } else {
            format!("bitcast<{}>(_wvcache[r + {}u])", wgsl_scalar(sk), w + k)
        }
    };
    if n == 1 {
        comp(0)
    } else {
        let cs: Vec<String> = (0..n).map(comp).collect();
        format!("vec{n}<{}>({})", wgsl_scalar(sk), cs.join(", "))
    }
}

/// Generate declarations + the @vertex entry point for pulled vertex fetching.
pub fn pulled_vertex_entry(cfg: &PullConfig, inp: &PullEntryInput) -> Result<String> {
    let st = inp.st;
    let g = inp.group;
    let mut out: Vec<String> = vec![PULL_WGSL_STRUCTS.clone(), PULL_HELPERS.to_string()];
    out.push(format!("@group({g}) @binding({}) var<uniform> _wpl: _WPull;", inp.bindings.pull));
    let nslots = if cfg.cache { 0 } else { cfg.slots as usize };
    for i in 0..nslots {
        let bind = inp.bindings.slots.get(i).map(|b| b.to_string()).unwrap_or_else(|| "undefined".to_string());
        out.push(format!("@group({g}) @binding({bind}) var<storage, read> _wvb{i}: array<u32>;"));
        out.push(format!(
            "fn _w_rd{i}(a: u32) -> u32 {{\n  let w = a >> 2u;\n  let s = (a & 3u) * 8u;\n  if (s == 0u) {{ return _wvb{i}[w]; }}\n  return (_wvb{i}[w] >> s) | (_wvb{i}[w + 1u] << (32u - s));\n}}"
        ));
        if cfg.robust {
            // The bytes of the buffer that exist (`lim`, absolute) are the only ones read; the others are zeros.
            out.push(format!(
                "fn _w_rdw{i}(w: u32, lim: u32) -> u32 {{\n  let base = w * 4u;\n  if (base >= lim || w >= arrayLength(&_wvb{i})) {{ return 0u; }}\n  let v = _wvb{i}[w];\n  if (lim - base >= 4u) {{ return v; }}\n  return v & ((1u << ((lim - base) * 8u)) - 1u);\n}}\nfn _w_rdr{i}(a: u32, lim: u32) -> u32 {{\n  let w = a >> 2u;\n  let s = (a & 3u) * 8u;\n  if (s == 0u) {{ return _w_rdw{i}(w, lim); }}\n  return (_w_rdw{i}(w, lim) >> s) | (_w_rdw{i}(w + 1u, lim) << (32u - s));\n}}"
            ));
        }
    }
    if cfg.index != PullIndex::None {
        let bind = inp.bindings.index.map(|b| b.to_string()).unwrap_or_else(|| "null".to_string());
        out.push(format!("@group({g}) @binding({bind}) var<storage, read> _wib: array<u32>;"));
    }
    // Sequence position -> vertex element (index buffer + base vertex, or first + i).
    let idx = match (cfg.index, cfg.robust) {
        (PullIndex::U32, false) => "let raw = _wib[(_wpl.indexOffset >> 2u) + i];".to_string(),
        (PullIndex::U16, false) => "let a = _wpl.indexOffset + i * 2u;\n  let raw = (_wib[a >> 2u] >> ((a & 2u) * 8u)) & 0xffffu;".to_string(),
        (PullIndex::U8, false) => "let a = _wpl.indexOffset + i;\n  let raw = (_wib[a >> 2u] >> ((a & 3u) * 8u)) & 0xffu;".to_string(),
        // (Vulkan robust access: an index past the bound range, `_wpl.indexLimit` bytes from the buffer's start, reads zero.)
        (PullIndex::U32, true) => "let a = _wpl.indexOffset + i * 4u;\n  let raw = select(0u, _wib[a >> 2u], a + 4u <= _wpl.indexLimit);".to_string(),
        (PullIndex::U16, true) => "let a = _wpl.indexOffset + i * 2u;\n  let raw = select(0u, (_wib[a >> 2u] >> ((a & 2u) * 8u)) & 0xffffu, a + 2u <= _wpl.indexLimit);".to_string(),
        (PullIndex::U8, true) => "let a = _wpl.indexOffset + i;\n  let raw = select(0u, (_wib[a >> 2u] >> ((a & 3u) * 8u)) & 0xffu, a + 1u <= _wpl.indexLimit);".to_string(),
        (PullIndex::None, _) => String::new(),
    };
    // (Records read from a cache are addressed by the sequence position, or by an index list when there is one.)
    out.push(if cfg.cache && cfg.index == PullIndex::None {
        "fn _w_elem(i: u32) -> u32 { return i; }".to_string()
    } else if cfg.index == PullIndex::None {
        "fn _w_elem(i: u32) -> u32 { return _wpl.first + i; }".to_string()
    } else {
        format!("fn _w_elem(i: u32) -> u32 {{\n  {idx}\n  return u32(i32(raw) + _wpl.baseVertex);\n}}")
    });

    // Run the GLSL vertex main for one vertex and collect its outputs.
    let cap_items = inp.capture.as_ref().map(|c| c.items.as_slice()).unwrap_or(&[]);
    let mut out_fields: Vec<String> = ["pos: vec4<f32>", "psize: f32", "cd0: vec4<f32>", "cd1: vec4<f32>", "cu0: vec4<f32>", "cu1: vec4<f32>"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for o in &inp.outputs {
        out_fields.push(format!("{}: {}", o.field, io_type_of(&o.ty)?));
    }
    for (i, c) in cap_items.iter().enumerate() {
        out_fields.push(format!("_wx{i}: {}", io_type_of(&c.ty)?));
    }
    out.push(format!("struct _WVs {{ {} }}", out_fields.join(", ")));
    let rec_stride = vertex_record_stride(inp.outputs.iter().map(|o| &o.ty));
    if cfg.cache {
        // Vertex record cache written by the side-effect pass (sequence position + instance).
        let cache_bind = inp.bindings.cache.map(|b| b.to_string()).unwrap_or_else(|| "undefined".to_string());
        out.push(format!("@group({g}) @binding({cache_bind}) var<storage, read> _wvcache: array<u32>;"));
        let f4 = GType::Vector(ScalarKind::Float, 4);
        let mut cb: Vec<String> = vec![
            format!("  let r = ((inst - _wpl.baseInstance) * _wpl.count + elem) * {rec_stride}u;"),
            "  var o: _WVs;".into(),
            format!("  o.pos = {};", rd_cache(&f4, 0)),
            format!("  o.psize = {};", rd_cache(&GType::Scalar(ScalarKind::Float), 4)),
            format!("  o.cd0 = {};", rd_cache(&f4, 5)),
            format!("  o.cd1 = {};", rd_cache(&f4, 9)),
            format!("  o.cu0 = {};", rd_cache(&f4, 13)),
            format!("  o.cu1 = {};", rd_cache(&f4, 17)),
        ];
        let mut w = VERTEX_RECORD_HEADER;
        for o in &inp.outputs {
            cb.push(format!("  o.{} = {};", o.field, rd_cache(&o.ty, w)));
            w += if let GType::Vector(_, n) = &o.ty { *n } else { 1 };
        }
        cb.push("  return o;".into());
        out.push(format!("fn _w_runvs(elem: u32, inst: u32) -> _WVs {{\n{}\n}}", cb.join("\n")));
    }
    let mut body: Vec<String> = Vec::new();
    let bi = &st.builtin_inputs;
    let mut need_f2d = false;
    // Aliased attributes (several inputs at one location) fetch the location once.
    let mut fetched: HashSet<String> = HashSet::new();
    let no_inputs: Vec<crate::translator::stage_types::InterfaceVarRef> = Vec::new();
    for vref in if cfg.cache { &no_inputs } else { &st.inputs } {
        let v = vref.borrow();
        let base = (inp.attrib_location)(&v.name);
        // (An unused attribute without a location: nothing to fetch.)
        if base < 0 {
            continue;
        }
        if contains64(&v.ty) {
            // Double-precision input: raw 64-bit words (glVertexAttribLPointer / glVertexAttribL*), missing components (0, 0, 0, 1).
            for col in double_columns(&v.ty, &v.accessor, cfg.wide_doubles) {
                let loc = base + col.loc;
                let a = cfg.attribs.iter().find(|x| x.location as i64 == loc);
                let mut comps: Vec<String> = Vec::new();
                // layout(component = 2): the input starts at the location's second double.
                let dc = (v.component.unwrap_or(0) >> 1) as u32;
                match a {
                    Some(a) if !a.constant => {
                        let slot = a.slot;
                        let rd = |e: &str| if cfg.robust { format!("_w_rdr{slot}({e}, _wl{loc})") } else { format!("_w_rd{slot}({e})") };
                        once(&mut fetched, &mut body, format!("a{loc}"), format!("  let _wa{loc} = _wpl.attrs[{loc}u];"));
                        once(&mut fetched, &mut body, format!("e{loc}"), format!("  let _we{loc} = select(elem, (inst - _wpl.baseInstance) / max(_wa{loc}.divisor, 1u) + _wpl.baseInstance, _wa{loc}.divisor != 0u);"));
                        if cfg.robust {
                            // (An attribute with a byte past the limit is out of bounds as a whole: it reads zeros.)
                            let end = attrib_bytes(a);
                            once(&mut fetched, &mut body, format!("l{loc}"), format!("  let _wl{loc} = select(0u, _wa{loc}.pad, _wa{loc}.offset + _we{loc} * _wa{loc}.stride <= _wa{loc}.pad && _wa{loc}.pad - (_wa{loc}.offset + _we{loc} * _wa{loc}.stride) >= {end}u);"));
                        }
                        let addr = format!("(_wa{loc}.offset + _we{loc} * _wa{loc}.stride)");
                        if a.ty == GL_DOUBLE {
                            once(&mut fetched, &mut body, format!("d{loc}"), format!("  let _wd{loc} = {addr};"));
                            for j in 0..col.n {
                                let k = j + dc;
                                comps.push(if k < a.size {
                                    format!("vec2<u32>({}, {})", rd(&format!("_wd{loc} + {}u", 8 * k)), rd(&format!("_wd{loc} + {}u", 8 * k + 4)))
                                } else if k == 3 {
                                    "vec2<u32>(0u, 0x3ff00000u)".to_string()
                                } else {
                                    "vec2<u32>(0u, 0u)".to_string()
                                });
                            }
                        } else {
                            // Single-precision data feeding a double input: convert exactly.
                            let d = decode_attrib(a, &rd, &addr);
                            once(&mut fetched, &mut body, format!("f{loc}"), format!("  let _wf{loc} = {};", d.code));
                            need_f2d = true;
                            for j in 0..col.n {
                                comps.push(format!("_wp_f2d(f32(_wf{loc}[{}]))", j + dc));
                            }
                        }
                    }
                    _ => {
                        for j in 0..col.n {
                            let k = j + dc;
                            comps.push(format!("_wpl.attrs[{loc}u].value{}.{}", if (k >> 1) != 0 { "2" } else { "" }, if (k & 1) != 0 { "zw" } else { "xy" }));
                        }
                    }
                }
                body.push(if col.n == 1 {
                    format!("  {} = {};", col.acc, comps[0])
                } else {
                    format!("  {} = array<vec2<u32>, {}>({});", col.acc, col.n, comps.join(", "))
                });
            }
            continue;
        }
        for leaf in (inp.io_leaves)(&v.ty, &v.accessor) {
            let loc = base + leaf.loc;
            let a = cfg.attribs.iter().find(|x| x.location as i64 == loc);
            let comp = v.component.unwrap_or(0) as usize;
            let shader_s = scalar_kind(&leaf.ty).ok_or_else(|| CompileError::internal("bad interface leaf type"))?;
            let shader_n = if let GType::Vector(_, n) = &leaf.ty { *n as usize } else { 1 };
            let target = wgsl_scalar(shader_s);
            let v4: String;
            let s4: &str;
            match a {
                Some(a) if !a.constant => {
                    let slot = a.slot;
                    let rd = |e: &str| if cfg.robust { format!("_w_rdr{slot}({e}, _wl{loc})") } else { format!("_w_rd{slot}({e})") };
                    once(&mut fetched, &mut body, format!("a{loc}"), format!("  let _wa{loc} = _wpl.attrs[{loc}u];"));
                    once(&mut fetched, &mut body, format!("e{loc}"), format!("  let _we{loc} = select(elem, (inst - _wpl.baseInstance) / max(_wa{loc}.divisor, 1u) + _wpl.baseInstance, _wa{loc}.divisor != 0u);"));
                    if cfg.robust {
                        // (An attribute with a byte past the limit is out of bounds as a whole: it reads zeros.)
                        let end = attrib_bytes(a);
                        once(&mut fetched, &mut body, format!("l{loc}"), format!("  let _wl{loc} = select(0u, _wa{loc}.pad, _wa{loc}.offset + _we{loc} * _wa{loc}.stride <= _wa{loc}.pad && _wa{loc}.pad - (_wa{loc}.offset + _we{loc} * _wa{loc}.stride) >= {end}u);"));
                    }
                    let d = decode_attrib(a, &rd, &format!("(_wa{loc}.offset + _we{loc} * _wa{loc}.stride)"));
                    v4 = d.code;
                    s4 = d.scalar;
                }
                None if cfg.default_inputs => {
                    // (0, 0, 0, 1) in the input's own scalar type.
                    s4 = target;
                    v4 = match shader_s {
                        ScalarKind::Float => "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)".to_string(),
                        ScalarKind::Int => "vec4<i32>(0i, 0i, 0i, 1i)".to_string(),
                        _ => "vec4<u32>(0u, 0u, 0u, 1u)".to_string(),
                    };
                }
                _ => {
                    use super::config::PullConstKind;
                    let kind = a.map(|a| a.const_kind).unwrap_or(PullConstKind::Float);
                    s4 = match kind {
                        PullConstKind::Float => "f32",
                        PullConstKind::Sint => "i32",
                        PullConstKind::Uint => "u32",
                    };
                    v4 = format!("bitcast<vec4<{s4}>>(_wpl.attrs[{loc}u].value)");
                }
            }
            let sw: String = format!(".{}", "xyzw".get(comp.min(4)..(comp + shader_n).min(4)).unwrap_or(""));
            let tgt_t = if shader_n == 1 { target.to_string() } else { format!("vec{shader_n}<{target}>") };
            let val = if s4 == target {
                format!("({v4}){sw}")
            } else if cfg.reinterpret_inputs {
                format!("bitcast<{tgt_t}>(({v4}){sw})")
            } else {
                format!("{tgt_t}(({v4}){sw})")
            };
            body.push(format!("  {} = {val};", leaf.acc));
        }
    }
    if bi.contains("gl_VertexID") {
        body.push("  gl_VertexID = i32(elem);".into());
    }
    if bi.contains("gl_VertexIndex") {
        body.push("  gl_VertexIndex = i32(elem);".into());
    }
    if bi.contains("gl_InstanceID") {
        body.push("  gl_InstanceID = i32(inst - _wpl.baseInstance);".into());
    }
    if bi.contains("gl_InstanceIndex") {
        body.push("  gl_InstanceIndex = i32(inst);".into());
    }
    if bi.contains("gl_BaseVertex") {
        body.push("  gl_BaseVertex = _u._w_hdr.a.x;".into());
    }
    if bi.contains("gl_BaseInstance") {
        body.push("  gl_BaseInstance = _u._w_hdr.a.y;".into());
    }
    if bi.contains("gl_DrawID") {
        body.push("  gl_DrawID = _u._w_hdr.a.z;".into());
    }
    if bi.contains("gl_ViewIndex") {
        // (Vulkan multiview: the embedder maps the field to the view the draw renders.)
        body.push("  gl_ViewIndex = _u._w_hdr.view;".into());
    }
    if need_f2d {
        out.push(fp64_source(&["_d_from_f32"])?.replace("_d_from_f32", "_wp_f2d"));
    }
    body.push(format!("  {}();", st.main_fn));
    body.push("  var o: _WVs;".into());
    body.push(format!("  o.pos = {};", if st.builtin_outputs.contains("gl_Position") { "gl_Position" } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)" }));
    body.push(format!("  o.psize = {};", if st.builtin_outputs.contains("gl_PointSize") { "gl_PointSize" } else { "1.0f" }));
    if st.builtin_outputs.contains("gl_ClipDistance") {
        body.push("  o.cd0 = vec4<f32>(gl_ClipDistance[0], gl_ClipDistance[1], gl_ClipDistance[2], gl_ClipDistance[3]);".into());
        body.push("  o.cd1 = vec4<f32>(gl_ClipDistance[4], gl_ClipDistance[5], gl_ClipDistance[6], gl_ClipDistance[7]);".into());
    } else {
        body.push("  o.cd0 = vec4<f32>(1.0f); o.cd1 = vec4<f32>(1.0f);".into());
    }
    if st.builtin_outputs.contains("gl_CullDistance") {
        body.push("  o.cu0 = vec4<f32>(gl_CullDistance[0], gl_CullDistance[1], gl_CullDistance[2], gl_CullDistance[3]);".into());
        body.push("  o.cu1 = vec4<f32>(gl_CullDistance[4], gl_CullDistance[5], gl_CullDistance[6], gl_CullDistance[7]);".into());
    } else {
        body.push("  o.cu0 = vec4<f32>(1.0f); o.cu1 = vec4<f32>(1.0f);".into());
    }
    for o in &inp.outputs {
        body.push(format!("  o.{} = {};", o.field, o.acc));
    }
    for (i, c) in cap_items.iter().enumerate() {
        body.push(format!("  o._wx{i} = {};", c.acc));
    }
    body.push("  return o;".into());
    if !cfg.cache {
        out.push(format!("fn _w_runvs(elem: u32, inst: u32) -> _WVs {{\n{}\n}}", body.join("\n")));
    }

    // Primitive assembly helpers.
    let tri_body = if cfg.prim == PullPrim::TriangleStrip {
        format!(
            "if ((t & 1u) == 0u) {{ return t + j; }}\n  return array<u32, 3>({})[j];",
            if cfg.fan_first { "t, t + 2u, t + 1u" } else { "t + 1u, t, t + 2u" }
        )
    } else if cfg.prim == PullPrim::TriangleFan {
        if !cfg.fan_first {
            "if (j == 0u) { return 0u; }\n  return t + j;".to_string()
        } else {
            // First-vertex convention: (t + 1, t + 2, 0), the provoking vertex first (as the fan expansion and
            // ARB_provoking_vertex's transform feedback order), same winding.
            "return array<u32, 3>(t + 1u, t + 2u, 0u)[j];".to_string()
        }
    } else {
        "return 3u * t + j;".to_string()
    };
    out.push(format!("fn _w_tri(t: u32, j: u32) -> u32 {{\n  {tri_body}\n}}"));
    let pv_first_tri = if cfg.fan_first {
        "0u"
    } else if cfg.prim == PullPrim::TriangleStrip {
        "select(0u, 1u, (t & 1u) == 1u)"
    } else if cfg.prim == PullPrim::TriangleFan {
        "1u"
    } else {
        "0u"
    };
    let pv_tri = if cfg.provoking_last { "2u" } else { pv_first_tri };
    let seg_body = match cfg.prim {
        PullPrim::LineStrip => "return s + j;",
        PullPrim::LineLoop => "return (s + j) % _wpl.count;",
        _ => "return 2u * s + j;",
    };
    out.push(format!("fn _w_seg(s: u32, j: u32) -> u32 {{\n  {seg_body}\n}}"));

    if let Some(capc) = &inp.capture {
        let outs: Vec<(&str, &GType)> = inp.outputs.iter().map(|o| (o.field.as_str(), &o.ty)).collect();
        out.push(capture_entry(cfg, capc, g, pv_tri, &outs)?);
        return Ok(out.join("\n"));
    }

    // Output struct (same as the regular vertex entry).
    let ex = &inp.extras;
    let mut vs_out: Vec<String> = vec!["  @builtin(position) @invariant _wpos: vec4<f32>,".into()];
    let mut epi: Vec<String> = Vec::new();
    if inp.clip_distances {
        vs_out.push("  @builtin(clip_distances) _wcd: array<f32, 8>,".into());
    }
    for o in inp.outputs.iter().filter(|x| !x.spilled) {
        vs_out.push(format!("  @location({}){} {}: {},", o.loc, o.interp, o.field, io_type_of(&o.ty)?));
    }
    if let Some(l) = ex.primitive_id {
        vs_out.push(format!("  @location({l}) @interpolate(flat) _wpid: u32,"));
    }
    if let Some(l) = ex.primitive_rate {
        vs_out.push(format!("  @location({l}) @interpolate(flat) _wprr: u32,"));
    }
    if let Some(l) = ex.point_coord {
        vs_out.push(format!("  @location({l}) _wpc: vec2<f32>,"));
    }
    if let Some(l) = ex.line_coord {
        vs_out.push(format!("  @location({l}) @interpolate(linear) _wln: vec4<f32>,"));
    }
    if let Some(l) = ex.soft_depth {
        vs_out.push(format!("  @location({l}) _wsz0: vec4<f32>,"));
        vs_out.push(format!("  @location({}) _wsz1: vec4<f32>,", l + 1));
    }
    if let Some(l) = ex.point_smooth {
        vs_out.push(format!("  @location({l}) @interpolate(linear) _wpsm: vec4<f32>,"));
    }
    if let Some(l) = ex.polygon_smooth {
        vs_out.push(format!("  @location({l}) @interpolate(linear) _wbary: vec3<f32>,"));
    }
    if let Some(l) = ex.fill_rect {
        vs_out.push(format!("  @location({l}) @interpolate(linear) _wfrp: vec2<f32>,"));
        vs_out.push(format!("  @location({}) @interpolate(flat) _wfrr: vec4<f32>,", l + 1));
    }
    if let Some(l) = ex.conservative {
        vs_out.push(format!("  @location({l}) @interpolate(linear) _wcr0: vec4<f32>,"));
        vs_out.push(format!("  @location({}) @interpolate(linear) _wcr1: vec2<f32>,", l + 1));
        vs_out.push(format!("  @location({}) @interpolate(flat) _wca0: vec4<f32>,", l + 2));
        vs_out.push(format!("  @location({}) @interpolate(flat) _wca1: vec2<f32>,", l + 3));
    }
    if let Some(l) = ex.ms_tag {
        vs_out.push(format!("  @location({l}) @interpolate(flat) _wmst: u32,"));
        out.push("var<private> _wms_inst: u32;".into());
    }
    let cov = ex.coverage.is_some();
    if let Some(l) = ex.coverage {
        vs_out.push(format!("  @location({l}) @interpolate(linear) _wcov: vec4<f32>,"));
        out.push("var<private> _wcovv: vec4<f32>;".into());
    }
    // Polygon offset of polygons drawn as lines / points (GL 4.6 14.6.5): every vertex carries the depth slope m of its
    // source triangle, m = max(|dz/dx|, |dz/dy|) in window coordinates (eq. 14.12's bound), from the plane through the
    // triangle's three vertices. The plane is found in homogeneous window coordinates (the generalized cross product of
    // the three points), which holds for any w (a projective map keeps planes) and leaves out the viewport's and the
    // depth range's translations (they do not change slopes); each point is scaled by its largest component first (a
    // homogeneous point's scale does not change the plane) to keep f32 in range. A triangle seen edge-on (no window
    // area) takes m = 0.
    let pslope = ex
        .polygon_slope
        .filter(|_| cfg.polygon_slope && cfg.polygon != PullPolygon::Fill && matches!(cfg.prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan));
    if let Some(l) = pslope {
        vs_out.push(format!("  @location({l}) @interpolate(flat) _wpsl: f32,"));
        out.push("var<private> _wpsl_ii: u32;".into());
        out.push(format!(
            "fn _w_pslope(t: u32, ii: u32) -> f32 {{\n  let vp = _u._w_hdr.c.zw * 0.5f;\n  let z01 = (_u._w_hdr.a.w & {zo}i) != 0i;\n  let zs = select(0.5f, 1.0f, z01);\n  let zw = select(0.5f, 0.0f, z01);\n  let dr = _u._w_hdr.b.y - _u._w_hdr.b.x;\n  var q: array<vec4<f32>, 3>;\n  for (var j = 0u; j < 3u; j++) {{\n    let p = _w_runvs(_w_elem(_w_tri(t, j)), ii).pos;\n    let h = vec4<f32>(p.x * vp.x, p.y * vp.y, (p.z * zs + p.w * zw) * dr, p.w);\n    let a = abs(h);\n    q[j] = h / max(max(max(a.x, a.y), max(a.z, a.w)), 1e-30f);\n  }}\n  let dx = determinant(mat3x3<f32>(q[0].yzw, q[1].yzw, q[2].yzw));\n  let dy = determinant(mat3x3<f32>(q[0].xzw, q[1].xzw, q[2].xzw));\n  let dz = determinant(mat3x3<f32>(q[0].xyw, q[1].xyw, q[2].xyw));\n  if (dz == 0.0f) {{ return 0.0f; }}\n  return max(abs(dx), abs(dy)) / abs(dz);\n}}",
            zo = crate::linker::HDR_FLAG_DEPTH_ZERO_TO_ONE
        ));
    }
    // gl_FrontFacing of polygons drawn as lines / points (GL 4.6 14.6.1: the facing of the polygon, decided before the
    // polygon mode): every vertex carries the facing of its source triangle, from the sign of the homogeneous determinant
    // of its clip positions as the face filter finds it (`_w_keepface`); the configuration's GL_CCW includes the clip
    // origin.
    let pface = ex
        .polygon_facing
        .zip(cfg.polygon_facing)
        .filter(|_| cfg.polygon != PullPolygon::Fill && matches!(cfg.prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan));
    if let Some((l, ccw)) = pface {
        vs_out.push(format!("  @location({l}) @interpolate(flat) _wpff: u32,"));
        out.push("var<private> _wpff_ii: u32;".into());
        out.push(format!(
            "fn _w_pface(t: u32, ii: u32) -> u32 {{\n  let p0 = _w_runvs(_w_elem(_w_tri(t, 0u)), ii).pos;\n  let p1 = _w_runvs(_w_elem(_w_tri(t, 1u)), ii).pos;\n  let p2 = _w_runvs(_w_elem(_w_tri(t, 2u)), ii).pos;\n  let det = determinant(mat3x3<f32>(p0.xyw, p1.xyw, p2.xyw));\n  return select(0u, 1u, {});\n}}",
            if ccw { "det > 0.0f" } else { "det < 0.0f" }
        ));
    }
    if let Some(l) = ex.clip_distance {
        vs_out.push(format!("  @location({l}) _wcd0: vec4<f32>,"));
        vs_out.push(format!("  @location({}) _wcd1: vec4<f32>,", l + 1));
    }
    if let Some(l) = ex.cull_distance {
        vs_out.push(format!("  @location({l}) _wcu0: vec4<f32>,"));
        vs_out.push(format!("  @location({}) _wcu1: vec4<f32>,", l + 1));
    }
    // Spilled varyings: the fragment stage reads the vertex records of the primitive (cache mode).
    let sp = ex.spill_index.is_some();
    if let Some(l) = ex.spill_index {
        if !cfg.cache {
            return Err(CompileError::internal("internal: spilled varyings need vertex records"));
        }
        vs_out.push(format!("  @location({l}) @interpolate(flat) _wspi: vec4<u32>,"));
        if let Some(b) = ex.spill_bary {
            let attr = if ex.spill_bary_sampling.is_empty() { String::new() } else { format!(" @interpolate(perspective, {})", ex.spill_bary_sampling) };
            vs_out.push(format!("  @location({b}){attr} _wspb: vec2<f32>,"));
        }
        if let Some(b) = ex.spill_bary_linear {
            let sampling = ex.spill_bary_linear_sampling;
            let attr = if sampling.is_empty() { "linear".to_string() } else { format!("linear, {sampling}") };
            vs_out.push(format!("  @location({b}) @interpolate({attr}) _wspl: vec2<f32>,"));
        }
        if let Some(b) = ex.spill_bary_centroid {
            vs_out.push(format!("  @location({b}) @interpolate(linear, centroid) _wspk: vec2<f32>,"));
        }
        out.push("var<private> _wspr: vec4<u32>;".into());
        out.push("var<private> _wspc: vec2<f32>;".into());
        // (The records of an assembled primitive's vertices are where the vertex shader's records are read from, which an
        // index list of record numbers can order differently from the draw.)
        let rec = if cfg.spill_assembly { "_w_elem(seq)" } else { "seq" };
        out.push(format!("fn _w_rec(seq: u32, inst: u32) -> u32 {{ return ((inst - _wpl.baseInstance) * _wpl.count + {rec}) * {rec_stride}u; }}"));
        out.push("fn _w_b3(k: u32) -> vec2<f32> { return vec2<f32>(select(0.0f, 1.0f, k == 1u), select(0.0f, 1.0f, k == 2u)); }".into());
    }
    out.push(format!("struct _wVSOut {{\n{}\n}}", vs_out.join("\n")));

    // The primitive words of decomposed quads / polygons follow the indices (one per triangle, as the edge masks).
    let prim_words = cfg.prim_words
        && matches!(cfg.prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan)
        && cfg.index == PullIndex::U32
        && !cfg.cache;
    if prim_words {
        out.push("fn _w_pword(t: u32) -> u32 { return _wib[(_wpl.indexOffset >> 2u) + _wpl.count + t]; }".into());
    }
    // Final write of one vertex.
    epi.push("fn _w_emit(v: _WVs, prim: u32, pc: vec2<f32>) -> _wVSOut {".into());
    epi.push("  var _wo: _wVSOut;".into());
    epi.push("  var _wp = v.pos;".into());
    epi.extend((inp.epilogue)("_wp"));
    epi.push("  _wo._wpos = _wp;".into());
    epi.push("  let cmask = (_u._w_hdr.a.w >> 8u) & 0xffi;".into());
    epi.push("  var cd0 = v.cd0; var cd1 = v.cd1;".into());
    epi.push("  for (var k = 0u; k < 4u; k++) { if (((cmask >> k) & 1i) == 0i) { cd0[k] = 1.0f; } if (((cmask >> (k + 4u)) & 1i) == 0i) { cd1[k] = 1.0f; } }".into());
    if inp.clip_distances {
        epi.push("  _wo._wcd = array<f32, 8>(cd0.x, cd0.y, cd0.z, cd0.w, cd1.x, cd1.y, cd1.z, cd1.w);".into());
    }
    // The varyings keep the values written (the fragment stage reads them and masks its clip test).
    if ex.clip_distance.is_some() {
        epi.push("  _wo._wcd0 = v.cd0;".into());
        epi.push("  _wo._wcd1 = v.cd1;".into());
    }
    if ex.cull_distance.is_some() {
        epi.push("  _wo._wcu0 = v.cu0;".into());
        epi.push("  _wo._wcu1 = v.cu1;".into());
    }
    for o in inp.outputs.iter().filter(|x| !x.spilled) {
        epi.push(format!("  _wo.{} = v.{};", o.field, o.field));
    }
    if ex.primitive_id.is_some() {
        let div = cfg.prim_divisor.unwrap_or(1);
        if inp.outputs.iter().any(|o| o.spilled && o.field == "_wgp") {
            // The records of a geometry shader carry the primitive id the shader wrote.
            epi.push("  _wo._wpid = v._wgp;".into());
        } else if prim_words {
            // The GL primitive of the triangle, from its primitive word (`PullConfig::prim_words`).
            epi.push(format!("  _wo._wpid = (_w_pword(prim) >> {PRIM_WORD_SHIFT}u) + _wpl.primBase;"));
        } else {
            epi.push(format!("  _wo._wpid = prim{} + _wpl.primBase;", if div > 1 { format!(" / {div}u") } else { String::new() }));
        }
    }
    if ex.ms_tag.is_some() {
        epi.push("  _wo._wmst = prim + _wms_inst * 0x9e3779b1u;".into());
    }
    if ex.primitive_rate.is_some() {
        if inp.outputs.iter().any(|o| o.spilled && o.field == "_wgr") {
            // The records of a geometry shader carry the rate the shader wrote.
            epi.push("  _wo._wprr = v._wgr;".into());
        } else {
            epi.push(format!("  _wo._wprr = {};", if st.builtin_outputs.contains("gl_PrimitiveShadingRateEXT") { "u32(gl_PrimitiveShadingRateEXT)" } else { "0u" }));
        }
    }
    if cov {
        epi.push("  _wo._wcov = _wcovv;".into());
    }
    if pslope.is_some() {
        // (`prim` is the source triangle of every vertex of a polygon drawn as lines / points.)
        epi.push("  _wo._wpsl = _w_pslope(prim, _wpsl_ii);".into());
    }
    if pface.is_some() {
        // (`prim` is the source triangle, as for the slope.)
        epi.push("  _wo._wpff = _w_pface(prim, _wpff_ii);".into());
    }
    if ex.point_coord.is_some() {
        epi.push("  _wo._wpc = pc;".into());
    }
    if sp {
        epi.push("  _wo._wspi = _wspr;".into());
        if ex.spill_bary.is_some() {
            epi.push("  _wo._wspb = _wspc;".into());
        }
        if ex.spill_bary_linear.is_some() {
            epi.push("  _wo._wspl = _wspc;".into());
        }
        if ex.spill_bary_centroid.is_some() {
            epi.push("  _wo._wspk = _wspc;".into());
        }
    }
    epi.push("  _ = pc; _ = prim;".into());
    epi.push("  return _wo;".into());
    epi.push("}".into());
    out.push(epi.join("\n"));

    if cfg.line_smooth || cfg.polygon_smooth || cfg.fill_rect || cfg.conservative || (cfg.line_diamond && cfg.output == PullOutput::WideLines) {
        // The vertex at screen-space barycentric coordinates l of the (possibly degenerate) triangle a, b, c:
        // perspective-correct values are homogeneous combinations (weights l / w), noperspective ones screen-linear,
        // flat ones those of a (the provoking vertex).
        let mut bl: Vec<String> = vec![
            "fn _w_blend(a: _WVs, b: _WVs, c: _WVs, l: vec3<f32>) -> _WVs {".into(),
            "  var o = a;".into(),
            "  let h = l / vec3<f32>(a.pos.w, b.pos.w, c.pos.w);".into(),
            "  let p = h / (h.x + h.y + h.z);".into(),
        ];
        for f in ["pos", "cd0", "cd1", "cu0", "cu1"] {
            bl.push(format!("  o.{f} = a.{f} * p.x + b.{f} * p.y + c.{f} * p.z;"));
        }
        for o in &inp.outputs {
            if o.interp.contains("flat") || scalar_kind(&o.ty) != Some(ScalarKind::Float) {
                continue;
            }
            let w = if o.interp.contains("linear") { "l" } else { "p" };
            bl.push(format!("  o.{f} = a.{f} * {w}.x + b.{f} * {w}.y + c.{f} * {w}.z;", f = o.field));
        }
        bl.push("  return o;".into());
        bl.push("}".into());
        out.push(bl.join("\n"));
    }

    // Main: map vertex_index to logical vertices.
    let is_tri = matches!(cfg.prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan);
    let ff: Option<FaceFilter> = if is_tri && cfg.polygon != PullPolygon::Fill { cfg.face_filter } else { None };
    if let Some(ff) = ff {
        // Facing of triangle t from the homogeneous determinant (valid without clipping), GL 4.6 §14.6.1.
        out.push(format!(
            "fn _w_keepface(t: u32, ii: u32) -> bool {{\n  let p0 = _w_runvs(_w_elem(_w_tri(t, 0u)), ii).pos;\n  let p1 = _w_runvs(_w_elem(_w_tri(t, 1u)), ii).pos;\n  let p2 = _w_runvs(_w_elem(_w_tri(t, 2u)), ii).pos;\n  let det = determinant(mat3x3<f32>(p0.xyw, p1.xyw, p2.xyw));\n  let front = {};\n  return (front && {}) || (!front && {});\n}}",
            if ff.ccw { "det > 0.0f" } else { "det < 0.0f" },
            ff.front,
            ff.back
        ));
    }
    let has_ff = ff.is_some();
    // A vertex outside the view volume: primitives of rejected faces are clipped away.
    let reject = |prim: &str| -> String {
        if has_ff {
            format!("  if (!_w_keepface({prim}, ii)) {{ var r = _w_runvs(_w_elem(0u), ii); r.pos = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f); return _w_emit(r, {prim}, vec2<f32>(0.0f, 0.0f)); }}")
        } else {
            String::new()
        }
    };
    // Polygon edges / vertices not drawn (interior edges of decomposed polygons, edge flags): rejected likewise.
    let em = cfg.edge_mask && is_tri && cfg.polygon != PullPolygon::Fill && cfg.index == PullIndex::U32 && !cfg.cache;
    if em {
        out.push("fn _w_emask(t: u32) -> u32 { return _wib[(_wpl.indexOffset >> 2u) + _wpl.count + t]; }".into());
    }
    let mask_reject = |prim: &str, bit: &str| -> String {
        if em {
            format!("  if (((_w_emask({prim}) >> ({bit})) & 1u) == 0u) {{ var r = _w_runvs(_w_elem(0u), ii); r.pos = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f); return _w_emit(r, {prim}, vec2<f32>(0.0f, 0.0f)); }}")
        } else {
            String::new()
        }
    };
    // Polygon mode LINE / POINT: flat-shaded outputs of every edge / vertex come from the polygon's provoking vertex.
    let flat_outs: Vec<&PullOutputVar> = if is_tri && cfg.polygon != PullPolygon::Fill {
        inp.outputs.iter().filter(|o| o.interp.contains("flat") && !o.spilled).collect()
    } else {
        Vec::new()
    };
    if !flat_outs.is_empty() {
        let assigns: Vec<String> = flat_outs.iter().map(|o| format!("  r.{f} = p.{f};", f = o.field)).collect();
        out.push(format!(
            "fn _w_flatfix(v: _WVs, t: u32, ii: u32) -> _WVs {{\n  var r = v;\n  let p = _w_runvs(_w_elem(_w_tri(t, {pv_tri})), ii);\n{}\n  return r;\n}}",
            assigns.join("\n")
        ));
    }
    let has_flat = !flat_outs.is_empty();
    let flat_fix = |v: &str, t: &str| -> String {
        if has_flat {
            format!("  {v} = _w_flatfix({v}, {t}, ii);")
        } else {
            String::new()
        }
    };
    let mut m: Vec<String> = Vec::new();
    let zero2 = "vec2<f32>(0.0f, 0.0f)";
    let cull = cfg.cull;
    if cull {
        // A primitive is culled when, for some cull distance, every vertex has a negative value
        // (bit k of the mask: cull distance k is negative at this vertex).
        out.push("fn _w_cneg(v: _WVs) -> u32 {\n  var m = 0u;\n  for (var k = 0u; k < 4u; k++) {\n    if (v.cu0[k] < 0.0f) { m |= 1u << k; }\n    if (v.cu1[k] < 0.0f) { m |= 1u << (k + 4u); }\n  }\n  return m;\n}\nconst _W_CULLED_POS = vec4<f32>(0.0f, 0.0f, 0.0f, -1.0f);".into());
    }
    let culled_pos: Vec<String> = if cull { vec!["  if (_wculled) { v.pos = _W_CULLED_POS; }".to_string()] } else { Vec::new() };
    let tri3 = ["_w_tri(t, 0u)", "_w_tri(t, 1u)", "_w_tri(t, 2u)"];
    let tri3_pv = ["_w_tri(t, pv)", "_w_tri(t, (pv + 1u) % 3u)", "_w_tri(t, (pv + 2u) % 3u)"];
    match cfg.output {
        PullOutput::Triangles => {
            pushm!(m, "  let t = vi / 3u;", "  let k = vi % 3u;", format!("  let pv = {pv_tri};"));
            if cov {
                m.push("  _wcovv = vec4<f32>(select(0.0f, 1.0f, k == 1u), select(0.0f, 1.0f, k == 2u), 0.0f, 0.0f);".into());
            }
            if cfg.fill_rect {
                // NV_fill_rectangle: corner k of a triangle enclosing the window-space bounding rectangle (one pixel more on
                // each side), at its barycentric coordinates in the original triangle (the varyings of its plane).
                run_prim(&mut m, cull, &tri3_pv);
                if cull {
                    m.push("  if (_wculled) { _wv0.pos = _W_CULLED_POS; _wv1.pos = _W_CULLED_POS; _wv2.pos = _W_CULLED_POS; }".into());
                }
                pushm!(
                    m,
                    "  let vp = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));",
                    "  let ws = array<vec2<f32>, 3>(_wv0.pos.xy / _wv0.pos.w * vp * 0.5f, _wv1.pos.xy / _wv1.pos.w * vp * 0.5f, _wv2.pos.xy / _wv2.pos.w * vp * 0.5f);",
                    "  let area2 = (ws[1].x - ws[0].x) * (ws[2].y - ws[0].y) - (ws[2].x - ws[0].x) * (ws[1].y - ws[0].y);",
                    "  let mn = min(min(ws[0], ws[1]), ws[2]);",
                    "  let mx = max(max(ws[0], ws[1]), ws[2]);",
                    "  var vk = _wv0;",
                    "  if (k == 1u) { vk = _wv1; }",
                    "  if (k == 2u) { vk = _wv2; }",
                    "  var q = ws[k];",
                    "  var rect = vec4<f32>(1.0f, 1.0f, -1.0f, -1.0f);",
                    "  if (_wv0.pos.w > 0.0f && _wv1.pos.w > 0.0f && _wv2.pos.w > 0.0f && abs(area2) > 1e-6f) {",
                    "    let o = mn - vec2<f32>(1.0f);",
                    "    let d = (mx - mn + vec2<f32>(2.0f)) * 2.0f;",
                    "    q = select(select(o, o + vec2<f32>(d.x, 0.0f), k == 1u), o + vec2<f32>(0.0f, d.y), k == 2u);",
                    "    let d1 = ws[1] - ws[0];",
                    "    let d2 = ws[2] - ws[0];",
                    "    let dq = q - ws[0];",
                    "    let b1 = (dq.x * d2.y - d2.x * dq.y) / area2;",
                    "    let b2 = (d1.x * dq.y - dq.x * d1.y) / area2;",
                    "    vk = _w_blend(_wv0, _wv1, _wv2, vec3<f32>(1.0f - b1 - b2, b1, b2));",
                    "    rect = vec4<f32>(mn, mx);",
                    "  }",
                    format!("  var o = _w_emit(vk, t, {zero2});"),
                    "  o._wfrp = q;",
                    "  o._wfrr = rect;",
                    "  return o;"
                );
            } else if cfg.conservative && ex.conservative.is_some() {
                // Vulkan conservative rasterization: with the overestimating mode (`cons.x` is 1) corner k of a triangle that
                // encloses the window-space bounding box of the triangle grown by the reach of the box around a pixel center
                // (`cons.y`) and one pixel more, at its barycentric coordinates in the original triangle (the plane of the
                // triangle's varyings). The varyings are the offsets from the corner to the vertices of the original triangle:
                // linear in the window, they give the fragment stage the vertices' offsets from the fragment itself.
                run_prim(&mut m, cull, &tri3_pv);
                if cull {
                    m.push("  if (_wculled) { _wv0.pos = _W_CULLED_POS; _wv1.pos = _W_CULLED_POS; _wv2.pos = _W_CULLED_POS; }".into());
                }
                pushm!(
                    m,
                    "  let vp = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));",
                    "  var ws = array<vec2<f32>, 3>(_wv0.pos.xy / _wv0.pos.w * vp * 0.5f, _wv1.pos.xy / _wv1.pos.w * vp * 0.5f, _wv2.pos.xy / _wv2.pos.w * vp * 0.5f);",
                    // (`cons.z` 3: the corners are on the grid the rasterizer snaps them to, 1/256 of a pixel, so that the fragment stage
                    // finds the offsets to the vertices the samples were taken against.)
                    "  let snap = _u._w_hdr.cons.z > 2.5f && _wv0.pos.w > 0.0f && _wv1.pos.w > 0.0f && _wv2.pos.w > 0.0f;",
                    "  if (snap) { ws = array<vec2<f32>, 3>(round(ws[0] * 256.0f) / 256.0f, round(ws[1] * 256.0f) / 256.0f, round(ws[2] * 256.0f) / 256.0f); }",
                    "  let area2 = (ws[1].x - ws[0].x) * (ws[2].y - ws[0].y) - (ws[2].x - ws[0].x) * (ws[1].y - ws[0].y);",
                    "  let mn = min(min(ws[0], ws[1]), ws[2]);",
                    "  let mx = max(max(ws[0], ws[1]), ws[2]);",
                    "  var vk = _wv0;",
                    "  if (k == 1u) { vk = _wv1; }",
                    "  if (k == 2u) { vk = _wv2; }",
                    "  var q = ws[k];",
                    "  if (_u._w_hdr.cons.x > 0.5f && _u._w_hdr.cons.x < 1.5f && _wv0.pos.w > 0.0f && _wv1.pos.w > 0.0f && _wv2.pos.w > 0.0f && abs(area2) > 1e-6f) {",
                    "    let g = _u._w_hdr.cons.y + 1.0f;",
                    "    let o = mn - vec2<f32>(g);",
                    "    let d = (mx - mn + vec2<f32>(2.0f * g)) * 2.0f;",
                    "    q = select(select(o, o + vec2<f32>(d.x, 0.0f), k == 1u), o + vec2<f32>(0.0f, d.y), k == 2u);",
                    "    let d1 = ws[1] - ws[0];",
                    "    let d2 = ws[2] - ws[0];",
                    "    let dq = q - ws[0];",
                    "    let b1 = (dq.x * d2.y - d2.x * dq.y) / area2;",
                    "    let b2 = (d1.x * dq.y - dq.x * d1.y) / area2;",
                    "    vk = _w_blend(_wv0, _wv1, _wv2, vec3<f32>(1.0f - b1 - b2, b1, b2));",
                    "  }",
                    "  if (snap) { vk.pos = vec4<f32>(q / (vp * 0.5f) * vk.pos.w, vk.pos.zw); }",
                    format!("  var o = _w_emit(vk, t, {zero2});"),
                    "  o._wcr0 = vec4<f32>(ws[0] - q, ws[1] - q);",
                    "  o._wcr1 = ws[2] - q;",
                    // (The vertices themselves, as the vertex stage worked them out: what the rasterizer interpolates is exact at
                    // the corners only, and the passes of a multisampled draw, which it clips and snaps differently, would not
                    // all find the offsets to the vertices that the pixel is tested against.)
                    "  o._wca0 = vec4<f32>(ws[0], ws[1]);",
                    "  o._wca1 = ws[2];",
                    "  return o;"
                );
            } else if cfg.polygon_smooth {
                // GL_POLYGON_SMOOTH: the corner k (from the provoking vertex) of the enlarged triangle.
                run_prim(&mut m, cull, &tri3_pv);
                let pe = cfg.polygon_edges.filter(|d| *d > 0);
                if let Some(d) = pe {
                    // Internal diagonals of the polygon's fan (opposite each corner of this rotated order).
                    m.push(format!("  let jj = t % {d}u;"));
                    m.push(format!(
                        "  let _wio = {};",
                        if cfg.provoking_last { format!("vec3<bool>(jj != {}u, jj != 0u, false)", d - 1) } else { format!("vec3<bool>(false, jj != {}u, jj != 0u)", d - 1) }
                    ));
                    m.push("  let _wint = vec3<bool>(_wio[pv % 3u], _wio[(pv + 1u) % 3u], _wio[(pv + 2u) % 3u]);".into());
                }
                if cull {
                    m.push("  if (_wculled) { _wv0.pos = _W_CULLED_POS; _wv1.pos = _W_CULLED_POS; _wv2.pos = _W_CULLED_POS; }".into());
                }
                pushm!(
                    m,
                    "  let vp = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));",
                    "  let ws = array<vec2<f32>, 3>(_wv0.pos.xy / _wv0.pos.w * vp * 0.5f, _wv1.pos.xy / _wv1.pos.w * vp * 0.5f, _wv2.pos.xy / _wv2.pos.w * vp * 0.5f);",
                    "  let area2 = (ws[1].x - ws[0].x) * (ws[2].y - ws[0].y) - (ws[2].x - ws[0].x) * (ws[1].y - ws[0].y);",
                    "  var l = vec3<f32>(0.0f);",
                    "  l[k] = 1.0f;",
                    "  var vk = _wv0;",
                    "  if (k == 1u) { vk = _wv1; }",
                    "  if (k == 2u) { vk = _wv2; }",
                    "  if (_wv0.pos.w > 0.0f && _wv1.pos.w > 0.0f && _wv2.pos.w > 0.0f && abs(area2) > 1e-6f) {",
                    // Outward edge normals (window space) of the edges at the corner; the corner moves so that both edges
                    // move outwards by 0.75 pixel (miter, limited for very sharp corners).
                    "    let sg = sign(area2);",
                    "    let pk = ws[k];",
                    "    let pn = ws[(k + 1u) % 3u];",
                    "    let pp = ws[(k + 2u) % 3u];",
                    "    let e1 = normalize(pn - pk);",
                    "    let e0 = normalize(pk - pp);",
                    "    let n1 = vec2<f32>(e1.y, -e1.x) * sg;",
                    "    let n0 = vec2<f32>(e0.y, -e0.x) * sg;"
                );
                if pe.is_some() {
                    // Moved 0.75 pixel out across boundary edges, kept on internal diagonals: n0 . off = g0, n1 . off = g1.
                    pushm!(
                        m,
                        "    let g1 = select(0.75f, 0.0f, _wint[(k + 2u) % 3u]);",
                        "    let g0 = select(0.75f, 0.0f, _wint[(k + 1u) % 3u]);",
                        "    let det = n0.x * n1.y - n0.y * n1.x;",
                        "    var off = (n0 * g0 + n1 * g1) * 0.5f;",
                        "    if (abs(det) > 0.02f) { off = vec2<f32>(g0 * n1.y - g1 * n0.y, n0.x * g1 - n1.x * g0) / det; }"
                    );
                } else {
                    m.push("    var off = (n0 + n1) * (0.75f / max(1.0f + dot(n0, n1), 0.02f));".into());
                }
                pushm!(
                    m,
                    "    if (length(off) > 6.0f) { off = normalize(off) * 6.0f; }",
                    "    let q = pk + off;",
                    // Barycentric coordinates of q in the original triangle.
                    "    let d1 = ws[1] - ws[0];",
                    "    let d2 = ws[2] - ws[0];",
                    "    let dq = q - ws[0];",
                    "    let b1 = (dq.x * d2.y - d2.x * dq.y) / area2;",
                    "    let b2 = (d1.x * dq.y - dq.x * d1.y) / area2;",
                    "    l = vec3<f32>(1.0f - b1 - b2, b1, b2);",
                    "    vk = _w_blend(_wv0, _wv1, _wv2, l);",
                    "  }"
                );
                if cov {
                    m.push("  _wcovv = vec4<f32>(l.y, l.z, 0.0f, 0.0f);".into());
                }
                if pe.is_some() {
                    m.push("  l = l + select(vec3<f32>(0.0f), vec3<f32>(100.0f), _wint);".into());
                }
                pushm!(m, format!("  var o = _w_emit(vk, t, {zero2});"), "  o._wbary = l;", "  return o;");
            } else {
                if cull {
                    run_prim(&mut m, cull, &tri3);
                    let p = pick(&mut m, 3, "(k + pv) % 3u");
                    m.push(p);
                    m.extend(culled_pos.iter().cloned());
                } else {
                    pushm!(m, "  let seq = _w_tri(t, (k + pv) % 3u);", "  var v = _w_runvs(_w_elem(seq), ii);");
                }
                if cfg.spill_assembly {
                    // The assembled order starts at the provoking vertex when that is the first one (`pv` is its place then) and
                    // otherwise is the order of the primitive; the corner `k` carries the vertex `(k + pv) % 3` of that order.
                    let r = if cfg.provoking_last { "0u" } else if cfg.spill_unrotate { "1u" } else { "pv" };
                    let order = [0, 1, 2].map(|j| format!("_w_tri(t, ({j}u + {r}) % 3u)"));
                    spill(&mut m, sp, &[&order[0], &order[1], &order[2]], &format!("_w_b3((k + pv + 3u - {r}) % 3u)"));
                } else {
                    spill(&mut m, sp, &["_w_tri(t, pv % 3u)", "_w_tri(t, (1u + pv) % 3u)", "_w_tri(t, (2u + pv) % 3u)"], "_w_b3(k)");
                }
                m.push(format!("  return _w_emit(v, t, {zero2});"));
            }
        }
        PullOutput::Points => {
            if cull && is_tri {
                // Polygon mode GL_POINT: the corners of each (unculled) triangle.
                pushm!(m, "  let t = vi / 3u;", "  let k = vi % 3u;", reject("t"), mask_reject("t", "3u + k"));
                run_prim(&mut m, cull, &tri3);
                let p = pick(&mut m, 3, "k");
                m.push(p);
                m.extend(culled_pos.iter().cloned());
                m.push(flat_fix("v", "t"));
                spill(&mut m, sp, &["_w_tri(t, k)"], zero2);
                m.push(format!("  return _w_emit(v, t, {zero2});"));
            } else if cull {
                run_prim(&mut m, cull, &["vi"]);
                let p = pick(&mut m, 1, "");
                m.push(p);
                m.extend(culled_pos.iter().cloned());
                spill(&mut m, sp, &["vi"], zero2);
                m.push(format!("  return _w_emit(v, vi, {zero2});"));
            } else if has_ff || em || (is_tri && cfg.polygon_corners) {
                pushm!(m, "  let t = vi / 3u;", reject("t"), mask_reject("t", "3u + vi % 3u"));
                spill(&mut m, sp, &["_w_tri(t, vi % 3u)"], zero2);
                pushm!(m, "  var v = _w_runvs(_w_elem(_w_tri(t, vi % 3u)), ii);", flat_fix("v", "t"));
                m.push(format!("  return _w_emit(v, t, {zero2});"));
            } else {
                spill(&mut m, sp, &["vi"], zero2);
                m.push(format!("  return _w_emit(_w_runvs(_w_elem(vi), ii), vi, {zero2});"));
            }
        }
        PullOutput::Lines => {
            if is_tri {
                // Polygon mode GL_LINE: triangle edges.
                pushm!(m, "  let s = vi / 2u;", "  let k = vi % 2u;", "  let t = s / 3u;", "  let e = s % 3u;", reject("t"), mask_reject("t", "e"));
                if cull {
                    run_prim(&mut m, cull, &tri3);
                    let p = pick(&mut m, 3, "(e + k) % 3u");
                    m.push(p);
                    m.extend(culled_pos.iter().cloned());
                } else {
                    pushm!(m, "  let seq = _w_tri(t, (e + k) % 3u);", "  var v = _w_runvs(_w_elem(seq), ii);");
                }
                m.push(flat_fix("v", "t"));
                spill(&mut m, sp, &["_w_tri(t, e)", "_w_tri(t, (e + 1u) % 3u)"], "_w_b3(k)");
                m.push(format!("  return _w_emit(v, t, {zero2});"));
            } else {
                pushm!(m, "  let s = vi / 2u;", "  let k = vi % 2u;", format!("  let j = {};", if cfg.provoking_last { "1u - k" } else { "k" }));
                let unrotate = cfg.spill_assembly && cfg.spill_unrotate;
                let (s0, s1) = if (cfg.provoking_last && !cfg.spill_assembly) || unrotate { ("_w_seg(s, 1u)", "_w_seg(s, 0u)") } else { ("_w_seg(s, 0u)", "_w_seg(s, 1u)") };
                spill(&mut m, sp, &[s0, s1], if unrotate { "_w_b3(1u - k)" } else if cfg.spill_assembly { "_w_b3(j)" } else { "_w_b3(k)" });
                if cull {
                    run_prim(&mut m, cull, &["_w_seg(s, 0u)", "_w_seg(s, 1u)"]);
                    let p = pick(&mut m, 2, "j");
                    m.push(p);
                    m.extend(culled_pos.iter().cloned());
                } else {
                    m.push("  var v = _w_runvs(_w_elem(_w_seg(s, j)), ii);".into());
                }
                m.push(format!("  return _w_emit(v, s, {zero2});"));
            }
        }
        PullOutput::WideLines => {
            pushm!(m, "  let s = vi / 6u;", "  let c = vi % 6u;");
            if is_tri {
                pushm!(
                    m,
                    "  let t = s / 3u;",
                    "  let e = s % 3u;",
                    reject("t"),
                    mask_reject("t", "e"),
                    "  let sa = _w_tri(t, e);",
                    "  let sb = _w_tri(t, (e + 1u) % 3u);",
                    "  let prim = t;"
                );
            } else {
                pushm!(m, "  let sa = _w_seg(s, 0u);", "  let sb = _w_seg(s, 1u);", "  let prim = s;");
            }
            pushm!(m, "  var va = _w_runvs(_w_elem(sa), ii);", "  var vb = _w_runvs(_w_elem(sb), ii);");
            if is_tri {
                pushm!(m, flat_fix("va", "t"), flat_fix("vb", "t"));
            }
            if cull {
                if is_tri {
                    m.push("  let vc = _w_runvs(_w_elem(_w_tri(t, (e + 2u) % 3u)), ii);".into());
                    m.push("  let _wculled = (_w_cneg(va) & _w_cneg(vb) & _w_cneg(vc)) != 0u;".into());
                } else {
                    m.push("  let _wculled = (_w_cneg(va) & _w_cneg(vb)) != 0u;".into());
                }
                m.push("  if (_wculled) { va.pos = _W_CULLED_POS; vb.pos = _W_CULLED_POS; }".into());
            }
            m.push("  let vp = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));".into());
            let lc = ex.line_coord.is_some() && !cfg.skip_line_coord;
            if lc {
                // Stipple counter (pixels along the major axis, GL 4.6 compatibility §14.5.2.2; Vulkan's rectangular and
                // smooth lines count along the line): from the start of the segment for GL_LINES, of the strip / loop, or
                // of the polygon's first edge (polygon mode GL_LINE).
                m.push("  let seglen = _w_seglen(va.pos, vb.pos, vp);".into());
                out.push(format!(
                    "fn _w_seglen(a: vec4<f32>, b: vec4<f32>, vp: vec2<f32>) -> f32 {{\n  let d = abs(b.xy / b.w - a.xy / a.w) * vp * 0.5f;\n  return {};\n}}",
                    if cfg.line_euclid { "length(d)" } else { "max(d.x, d.y)" }
                ));
                if is_tri {
                    pushm!(
                        m,
                        "  var base = 0.0f;",
                        "  for (var k = 0u; k < e; k++) {",
                        "    base += _w_seglen(_w_runvs(_w_elem(_w_tri(t, k)), ii).pos, _w_runvs(_w_elem(_w_tri(t, (k + 1u) % 3u)), ii).pos, vp);",
                        "  }"
                    );
                } else if cfg.prim == PullPrim::LineStrip || cfg.prim == PullPrim::LineLoop {
                    pushm!(
                        m,
                        "  var base = 0.0f;",
                        "  for (var k = 0u; k < min(s, 4096u); k++) {",
                        "    base += _w_seglen(_w_runvs(_w_elem(_w_seg(k, 0u)), ii).pos, _w_runvs(_w_elem(_w_seg(k, 1u)), ii).pos, vp);",
                        "  }"
                    );
                } else {
                    m.push("  let base = 0.0f;".into());
                }
                pushm!(m, "  var ca = base;", "  var cb = base + seglen;");
            }
            if cfg.provoking_last && !is_tri {
                m.push(format!("  let tmp = va; va = vb; vb = tmp;{}", if lc { " let tc = ca; ca = cb; cb = tc;" } else { "" }));
            }
            // Corner c: (endpoint, side): two triangles both starting at the provoking endpoint (va).
            pushm!(
                m,
                "  let ends = array<u32, 6>(0u, 1u, 1u, 0u, 0u, 1u);",
                "  let sides = array<f32, 6>(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f);"
            );
            if cov {
                m.push("  _wcovv = vec4<f32>(sides[c], 0.0f, 0.0f, 2.0f);".into());
            }
            pushm!(m, "  let na = va.pos.xy / va.pos.w;", "  let nb = vb.pos.xy / vb.pos.w;");
            pushm!(m, "  var dir = (nb - na) * vp;", "  if (dot(dir, dir) < 1e-12f) { dir = vec2<f32>(1.0f, 0.0f); }");
            let dil = cfg.line_dilate > 0.0 && cfg.line_diamond && cfg.line_minor && !cfg.line_smooth;
            let dil_px = format!("{:.3}", cfg.line_dilate);
            m.push(format!(
                "  let lw = max(_u._w_hdr.b.z, 1.0f){};",
                if cfg.line_smooth {
                    " + 1.5f".to_string()
                } else if dil {
                    format!(" + {}f", format!("{:.3}", 2.0 * cfg.line_dilate))
                } else {
                    String::new()
                }
            ));
            if cfg.line_diamond && cfg.line_minor && !cfg.line_smooth {
                m.push("  let nrm = select(vec2<f32>(lw, 0.0f), vec2<f32>(0.0f, lw), abs(dir.x) >= abs(dir.y)) / vp;".into());
            } else {
                m.push("  let nrm = normalize(vec2<f32>(-dir.y, dir.x)) * lw / vp;".into());
            }
            pushm!(m, "  var v = va;", "  if (ends[c] == 1u) { v = vb; }");
            let diamond = cfg.line_diamond && !cfg.line_smooth;
            // (The diamond-exit rule's shift along the major axis, back along the direction of travel.)
            let ts = if cfg.provoking_last && !is_tri { "-1.0f" } else { "1.0f" };
            let half = if cfg.line_minor { "(0.5f - 1.0f / 32.0f)" } else { "0.5f" };
            if cfg.line_smooth {
                // Smooth lines: the quad also extends 0.75 pixel beyond the endpoints (varyings extrapolated);
                // t is the position along the segment (0 at va, 1 at vb).
                pushm!(m, "  let len = max(length(dir * 0.5f), 1e-4f);", "  let ext = 0.75f / len;");
                m.push("  let tl = select(-ext, 1.0f + ext, ends[c] == 1u);".into());
                m.push("  if (va.pos.w > 0.0f && vb.pos.w > 0.0f) { v = _w_blend(va, vb, vb, vec3<f32>(1.0f - tl, tl, 0.0f)); }".into());
            } else if diamond {
                // Diamond-exit rule: half a pixel back along the major axis of the direction of travel (from the line's
                // first vertex; va / vb are swapped for the last-vertex convention).
                // (OpenGL ES lines: a 1/32 pixel less, so that the GPU's top-left rule on the ends of the parallelogram
                // keeps fragment centers on the shifted far end and drops those on the shifted start, as the half-open
                // diamonds do: a segment ending on a pixel edge exits the last diamond, one starting there misses it.)
                m.push("  let mj = max(max(abs(dir.x), abs(dir.y)) * 0.5f, 1e-4f);".into());
                if dil {
                    // (The corners are also dilated along the line: outward from the exact parallelogram.)
                    m.push(format!("  let tl = select(0.0f, 1.0f, ends[c] == 1u) - {ts} * {half} / mj + select(-{dil_px}f, {dil_px}f, ends[c] == 1u) / mj;"));
                } else {
                    m.push(format!("  let tl = select(0.0f, 1.0f, ends[c] == 1u) - {ts} * {half} / mj;"));
                }
                m.push("  let pe = v.pos;".into());
                if cfg.line_minor {
                    // Minor-axis parallelograms: a corner takes the values (and w) of the line at its perpendicular projection
                    // onto the line, so that interpolation inside the parallelogram is that of the line's fragments (GL 4.6 /
                    // ES 3.2 section 13.6.2.1, t of the fragment center's projection).
                    // (Wide lines replicate the center fragment along the minor axis: their corners keep the values at tl.)
                    m.push(format!(
                        "  let tq = tl + select(0.0f, sides[c] * dot(nrm * vp, dir) / dot(dir, dir), {});",
                        if dil { "max(_u._w_hdr.b.z, 1.0f) <= 1.0f" } else { "lw <= 1.0f" }
                    ));
                    pushm!(m, "  var wq = pe.w;", "  var zq = pe.z;");
                    m.push("  if (va.pos.w > 0.0f && vb.pos.w > 0.0f) { v = _w_blend(va, vb, vb, vec3<f32>(1.0f - tq, tq, 0.0f)); wq = v.pos.w; zq = v.pos.z; }".into());
                    if dil {
                        m.push(format!("  v.pos = vec4<f32>((pe.xy / pe.w + (select(-{dil_px}f, {dil_px}f, ends[c] == 1u) - {ts} * {half}) * (dir / vp) / mj) * wq, zq, wq);"));
                    } else {
                        m.push(format!("  v.pos = vec4<f32>((pe.xy / pe.w - {ts} * {half} * (dir / vp) / mj) * wq, zq, wq);"));
                    }
                } else {
                    m.push("  if (va.pos.w > 0.0f && vb.pos.w > 0.0f) { v = _w_blend(va, vb, vb, vec3<f32>(1.0f - tl, tl, 0.0f)); }".into());
                    m.push(format!("  v.pos = vec4<f32>(pe.xy - {ts} * 0.5f * (dir / vp) / mj * pe.w, pe.zw);"));
                }
            }
            let (sa, sb) = if cfg.provoking_last && !is_tri { ("sb", "sa") } else { ("sa", "sb") };
            spill(
                &mut m,
                sp,
                &[sa, sb],
                if cfg.line_smooth || diamond { "vec2<f32>(tl, 0.0f)" } else { "vec2<f32>(select(0.0f, 1.0f, ends[c] == 1u), 0.0f)" },
            );
            m.push("  v.pos = vec4<f32>(v.pos.xy + nrm * sides[c] * v.pos.w, v.pos.zw);".into());
            let cons_line = cfg.conservative && ex.conservative.is_some();
            if cons_line {
                // Conservative rasterization (see the triangles): with the overestimating mode the quad is the window-space
                // bounding box of the line's rectangle grown by the reach of the box around a pixel center and one pixel more; a
                // corner takes the values of the line at its projection onto it. The varyings are the offsets from the corner to
                // the line's endpoints (both the same when the endpoints snap to one subpixel: a degenerate line, which no
                // fragment is generated for) and the line's half width.
                pushm!(
                    m,
                    "  let wa = na * vp * 0.5f;",
                    "  var wb = nb * vp * 0.5f;",
                    "  if (all(round(wa * 256.0f) == round(wb * 256.0f))) { wb = wa; }",
                    "  if (_u._w_hdr.cons.x > 0.5f && all(wa == wb)) { v.pos = vec4<f32>(0.0f, 0.0f, 2.0f, 1.0f); }",
                    "  if (_u._w_hdr.cons.x > 0.5f && _u._w_hdr.cons.x < 1.5f && va.pos.w > 0.0f && vb.pos.w > 0.0f && any(wa != wb)) {",
                    "    let ln = max(length(wb - wa), 1e-4f);",
                    "    let ud = (wb - wa) / ln;",
                    "    let hw = max(_u._w_hdr.b.z, 1.0f) * 0.5f;",
                    "    let grow = _u._w_hdr.cons.y + 0.5f;",
                    "    let ext = vec2<f32>(0.5f * ln * abs(ud.x) + hw * abs(ud.y), 0.5f * ln * abs(ud.y) + hw * abs(ud.x)) + vec2<f32>(grow);",
                    "    let sx = array<f32, 6>(-1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f)[c];",
                    "    let sy = array<f32, 6>(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f)[c];",
                    "    let qc = (wa + wb) * 0.5f + vec2<f32>(sx, sy) * ext;",
                    "    let tq = dot(qc - wa, wb - wa) / (ln * ln);",
                    "    v = _w_blend(va, vb, vb, vec3<f32>(1.0f - tq, tq, 0.0f));",
                    "    v.pos = vec4<f32>(qc / (vp * 0.5f) * v.pos.w, v.pos.zw);",
                    "  }",
                    "  let qw = v.pos.xy / v.pos.w * vp * 0.5f;"
                );
            }
            if lc {
                m.push(format!("  var o = _w_emit(v, prim, {zero2});"));
                if cfg.line_smooth || diamond {
                    m.push(format!(
                        "  o._wln = vec4<f32>(mix(ca, cb, tl), sides[c] * lw * 0.5f, {}max(_u._w_hdr.b.z, 1.0f) * 0.5f, {});",
                        // (The sign of the half width says which side of the parallelogram is open: the top-left rule,
                        // in the window's y-down coordinates, for the pixel centers on its edges.)
                        if dil { "select(1.0f, -1.0f, abs(dir.x) >= abs(dir.y)) * " } else { "" },
                        if cfg.line_smooth {
                            "tl".to_string()
                        } else if dil {
                            // The position along the exact parallelogram: 0 at its start, 1 at its end.
                            format!("tl + {ts} * {half} / mj")
                        } else {
                            "0.0f".to_string()
                        }
                    ));
                } else {
                    m.push("  o._wln = vec4<f32>(select(ca, cb, ends[c] == 1u), sides[c] * lw * 0.5f, max(_u._w_hdr.b.z, 1.0f) * 0.5f, 0.0f);".into());
                }
                if cons_line {
                    pushm!(m, "  o._wcr0 = vec4<f32>(wa - qw, wb - qw);", "  o._wcr1 = vec2<f32>(max(_u._w_hdr.b.z, 1.0f) * 0.5f, 0.0f);");
                }
                m.push("  return o;".into());
            } else if cons_line {
                pushm!(
                    m,
                    format!("  var o = _w_emit(v, prim, {zero2});"),
                    "  o._wcr0 = vec4<f32>(wa - qw, wb - qw);",
                    "  o._wcr1 = vec2<f32>(max(_u._w_hdr.b.z, 1.0f) * 0.5f, 0.0f);",
                    "  return o;"
                );
            } else {
                m.push(format!("  return _w_emit(v, prim, {zero2});"));
            }
        }
        PullOutput::PointQuads => {
            pushm!(m, "  let p = vi / 6u;", "  let c = vi % 6u;");
            if cull && is_tri {
                pushm!(m, "  let t = p / 3u;", reject("t"), mask_reject("t", "3u + p % 3u"));
                run_prim(&mut m, cull, &tri3);
                let p = pick(&mut m, 3, "p % 3u");
                m.push(p);
                m.extend(culled_pos.iter().cloned());
                m.push(flat_fix("v", "t"));
            } else if cull {
                run_prim(&mut m, cull, &["p"]);
                let p = pick(&mut m, 1, "");
                m.push(p);
                m.extend(culled_pos.iter().cloned());
            } else if has_ff || em || (is_tri && cfg.polygon_corners) {
                pushm!(
                    m,
                    "  let t = p / 3u;",
                    reject("t"),
                    mask_reject("t", "3u + p % 3u"),
                    "  var v = _w_runvs(_w_elem(_w_tri(t, p % 3u)), ii);",
                    flat_fix("v", "t")
                );
            } else {
                m.push("  var v = _w_runvs(_w_elem(p), ii);".into());
            }
            let corners = is_tri && (cull || has_ff || em || cfg.polygon_corners);
            spill(&mut m, sp, &[if corners { "_w_tri(p / 3u, p % 3u)" } else { "p" }], zero2);
            pushm!(
                m,
                "  let cx = array<f32, 6>(-1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f)[c];",
                "  let cy = array<f32, 6>(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f)[c];"
            );
            if cov {
                m.push("  _wcovv = vec4<f32>((cx + 1.0f) * 0.5f, (cy + 1.0f) * 0.5f, 0.0f, 1.0f);".into());
            }
            m.push("  let vp = max(_u._w_hdr.c.zw, vec2<f32>(1.0f, 1.0f));".into());
            m.push("  let size0 = clamp(select(_u._w_hdr.b.w, v.psize, (_u._w_hdr.a.w & 4i) != 0i), 1.0f, 2048.0f); // (GL_POINT_SIZE_RANGE)".into());
            let cons_point = cfg.conservative && ex.conservative.is_some();
            if cons_point {
                // Conservative rasterization: the square is grown by the reach of the box around a pixel center (and one pixel)
                // when the mode overestimates; the varyings are the offset from the corner to the point and its half size.
                m.push("  let grow = select(0.0f, _u._w_hdr.cons.y + 0.5f, _u._w_hdr.cons.x > 0.5f && _u._w_hdr.cons.x < 1.5f);".into());
                m.push("  let size = size0 + 2.0f * grow;".into());
                m.push("  let wc = v.pos.xy / v.pos.w * vp * 0.5f;".into());
            } else {
                m.push(format!("  let size = size0{};", if cfg.point_smooth { " + 1.0f" } else { "" }));
            }
            m.push("  v.pos = vec4<f32>(v.pos.xy + vec2<f32>(cx, cy) * size / vp * v.pos.w, v.pos.zw);".into());
            // gl_PointCoord: t grows downwards (GL_UPPER_LEFT) or upwards (GL_LOWER_LEFT, header flag 1 << 23).
            let prim_arg = if corners { "p / 3u" } else { "p" };
            if ex.point_smooth.is_some() {
                m.push(format!("  var o = _w_emit(v, {prim_arg}, vec2<f32>((cx + 1.0f) * 0.5f, select((1.0f - cy) * 0.5f, (cy + 1.0f) * 0.5f, (_u._w_hdr.a.w & 0x800000i) != 0i)));"));
                m.push("  o._wpsm = vec4<f32>(cx * size * 0.5f, cy * size * 0.5f, size0 * 0.5f, 0.0f);".into());
                m.push("  return o;".into());
            } else if cons_point {
                pushm!(
                    m,
                    format!("  var o = _w_emit(v, {prim_arg}, vec2<f32>((cx + 1.0f) * 0.5f, select((1.0f - cy) * 0.5f, (cy + 1.0f) * 0.5f, (_u._w_hdr.a.w & 0x800000i) != 0i)));"),
                    "  o._wcr0 = vec4<f32>(-vec2<f32>(cx, cy) * size * 0.5f, 0.0f, 0.0f);",
                    "  o._wcr1 = vec2<f32>(size0 * 0.5f, 0.0f);",
                    "  return o;"
                );
            } else {
                m.push(format!("  return _w_emit(v, {prim_arg}, vec2<f32>((cx + 1.0f) * 0.5f, select((1.0f - cy) * 0.5f, (cy + 1.0f) * 0.5f, (_u._w_hdr.a.w & 0x800000i) != 0i)));"));
            }
        }
    }
    // instOffset: base instance of GPU-written indirect commands (drawn with first instance 0).
    out.push(format!(
        "@vertex\nfn main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii0: u32) -> _wVSOut {{\n  let ii = ii0 + _wpl.instOffset;{}\n{}\n}}",
        format!(
            "{}{}{}",
            if ex.ms_tag.is_some() { "\n  _wms_inst = ii;" } else { "" },
            if pslope.is_some() { "\n  _wpsl_ii = ii;" } else { "" },
            if pface.is_some() { "\n  _wpff_ii = ii;" } else { "" }
        ),
        m.join("\n")
    ));
    Ok(out.join("\n"))
}
