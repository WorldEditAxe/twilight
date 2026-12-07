//! Tessellation: the tessellation evaluation shader vertex entry. Ports `src/glsl/tessellation/tes.ts`.
use super::stages::{read_words, write_words, Leaves, RecordLayout, WordItem, TESS_PREFIX_HEADER};
use super::tessellator::{tess_output_verts, tessellator_wgsl, TESS_PARAMS_WGSL};
use crate::jsnum;
use crate::pulling::capture::io_type_of;
use crate::pulling::VaryingExtras;
use crate::translator::stage_types::TranslatedStage;
use crate::types::{scalar_kind, GType, ScalarKind};
use crate::{CompileError, Result};

/// `TesEntryOptions.cp`: control point source.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TesControlPoints {
    pub stride: u32,
    pub items: Vec<WordItem>,
    /// Records come from the vertex cache (no TCS).
    pub from_cache: bool,
}

/// `TesEntryOptions.outputs` element.
#[derive(Clone, Debug, PartialEq)]
pub struct TesOutput {
    pub field: String,
    pub loc: u32,
    pub ty: GType,
    /// Interpolation attribute text (with its leading space), or "".
    pub interp: String,
    pub acc: String,
}

/// `TesEntryOptions.capture.items` element.
#[derive(Clone, Debug, PartialEq)]
pub struct TesCaptureItem {
    pub acc: String,
    pub ty: GType,
    pub word: u32,
}

/// `TesEntryOptions.capture`: run as a compute shader writing each tessellated primitive corner into a vertex cache
/// (feeding a geometry shader) instead of as the vertex stage of a draw: `per_patch` corner slots per patch
/// instance, record words `items`, and `valid_word` set to the patch number + 1 for generated corners (0 for slack slots).
#[derive(Clone, Debug, PartialEq)]
pub struct TesCapture {
    pub items: Vec<TesCaptureItem>,
    pub stride: u32,
    pub valid_word: i64,
    pub per_patch: u32,
    pub points: bool,
}

/// `TesEntryOptions.xfb.items` element.
#[derive(Clone, Debug, PartialEq)]
pub struct TesXfbItem {
    pub buffer: u32,
    pub offset: u32,
    pub acc: String,
    pub ty: GType,
}

/// `TesEntryOptions.xfb`: transform feedback, run as a compute shader (`per_patch` vertex slots per patch instance)
/// writing the captured items of each emitted vertex at its position in the output order, from the prefix buffer
/// of `tess_prefix_module` (header: buffer word bases [0..3], capacity in vertices [4]; per patch prefix from word 8).
#[derive(Clone, Debug, PartialEq)]
pub struct TesXfb {
    pub items: Vec<TesXfbItem>,
    pub strides: Vec<u32>,
    pub per_patch: u32,
    pub alias: Option<Vec<u32>>,
}

pub struct TesEntryOptions<'a> {
    /// Control point source: TCS output records, or the vertex cache when there is no TCS.
    pub cp: TesControlPoints,
    pub patch: Option<RecordLayout>,
    /// Number of control points per patch (TCS output size or patch vertices).
    pub cp_count: u32,
    pub outputs: Vec<TesOutput>,
    pub epilogue: Box<dyn Fn(&str) -> Vec<String> + 'a>,
    pub capture: Option<TesCapture>,
    pub xfb: Option<TesXfb>,
    /// Vertex stage only: emulation varyings for the fragment shader (clip / cull distances).
    pub extras: Option<VaryingExtras>,
    /// Vertex stage only: the device has the clip-distances feature.
    pub clip_distances: bool,
}

/// Bindings of the TES entry (`b` of `tesVertexEntry`). `patch: null` is `None`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TesBindings {
    pub params: u32,
    pub cp: u32,
    pub patch: Option<u32>,
    pub out: Option<u32>,
    pub pre: Option<u32>,
    pub xfb: Option<Vec<u32>>,
}

fn opt(b: Option<u32>) -> String {
    b.map(|b| b.to_string()).unwrap_or_else(|| "undefined".to_string())
}

/// What the compute variants (capture / xfb) share.
struct CapView<'a> {
    items: &'a [TesCaptureItem],
    stride: u32,
    valid_word: i64,
    per_patch: u32,
}

/// Vertex entry evaluating the tessellation evaluation shader for one tessellated primitive corner.
pub fn tes_vertex_entry(st: &TranslatedStage, o: &TesEntryOptions, b: &TesBindings, g: u32, io_leaves: Leaves) -> Result<String> {
    let t = st.tess.as_ref().ok_or_else(|| CompileError::internal("tess info missing"))?;
    let xfb = o.xfb.as_ref();
    let cap: Option<CapView> = match (&o.capture, xfb) {
        (Some(c), _) => Some(CapView { items: &c.items, stride: c.stride, valid_word: c.valid_word, per_patch: c.per_patch }),
        (None, Some(x)) => Some(CapView { items: &[], stride: 0, valid_word: 0, per_patch: x.per_patch }),
        (None, None) => None,
    };
    let capture_points = o.capture.as_ref().is_some_and(|c| c.points);
    let mut out: Vec<String> = vec![TESS_PARAMS_WGSL.to_string(), tessellator_wgsl(t)];
    out.push(format!("@group({g}) @binding({}) var<uniform> _wtp: _WTessParams;", b.params));
    out.push(format!("@group({g}) @binding({}) var<storage, read> _wcp: array<u32>;", b.cp));
    if let Some(p) = b.patch {
        out.push(format!("@group({g}) @binding({p}) var<storage, read> _wpp: array<u32>;"));
    }
    if o.capture.is_some() {
        out.push(format!("@group({g}) @binding({}) var<storage, read_write> _wtc: array<u32>;", opt(b.out)));
    }
    if let Some(x) = xfb {
        out.push(format!("@group({g}) @binding({}) var<storage, read> _wpre: array<u32>;", opt(b.pre)));
        for k in 0..x.strides.len() {
            let a = x.alias.as_ref().and_then(|a| a.get(k)).copied().unwrap_or(k as u32);
            if a as usize == k {
                let bind = b.xfb.as_ref().and_then(|v| v.get(k)).map(|v| v.to_string()).unwrap_or_else(|| "undefined".to_string());
                out.push(format!("@group({g}) @binding({bind}) var<storage, read_write> _wxb{k}: array<u32>;"));
            }
        }
    }
    let clip = st.builtin_outputs.contains("gl_ClipDistance");
    let cull = st.builtin_outputs.contains("gl_CullDistance");
    let default_extras = VaryingExtras::default();
    let extras = o.extras.as_ref().unwrap_or(&default_extras);

    // Patch levels (ov, iv, lv) and the patch record base q for patch instance `ii`.
    let mut levels: Vec<String> = Vec::new();
    if b.patch.is_some() {
        let p = o.patch.as_ref().ok_or_else(|| CompileError::internal("patch record layout missing"))?;
        levels.push(format!("  let q = ii * {}u;", p.stride));
        levels.push("  let ov = vec4<f32>(bitcast<f32>(_wpp[q]), bitcast<f32>(_wpp[q + 1u]), bitcast<f32>(_wpp[q + 2u]), bitcast<f32>(_wpp[q + 3u]));".into());
        levels.push("  let iv = vec2<f32>(bitcast<f32>(_wpp[q + 4u]), bitcast<f32>(_wpp[q + 5u]));".into());
    } else {
        levels.push("  let ov = _wtp.defOuter;".into());
        levels.push("  let iv = _wtp.defInner.xy;".into());
    }
    levels.push("  let lv = _w_lv(ov, iv);".into());
    // Shader inputs for corner `vi` of patch instance `ii` (levels known), then the shader's main.
    let mut evaluate: Vec<String> = Vec::new();
    evaluate.push(if capture_points { "  let tc = _w_tess_pcoord(lv, vi);" } else { "  let tc = _w_tess_vcoord(lv, vi);" }.into());
    if st.builtin_inputs.contains("gl_TessCoord") {
        evaluate.push("  gl_TessCoord = tc;".into());
    }
    if st.builtin_inputs.contains("gl_TessLevelOuter") {
        evaluate.push("  gl_TessLevelOuter = array<f32, 4>(ov.x, ov.y, ov.z, ov.w);".into());
    }
    if st.builtin_inputs.contains("gl_TessLevelInner") {
        evaluate.push("  gl_TessLevelInner = array<f32, 2>(iv.x, iv.y);".into());
    }
    if st.builtin_inputs.contains("gl_PrimitiveID") {
        evaluate.push("  gl_PrimitiveID = i32(_wpatch + _wtp.primBase);".into());
    }
    if st.builtin_inputs.contains("gl_PatchVerticesIn") {
        evaluate.push(format!("  gl_PatchVerticesIn = {}i;", o.cp_count));
    }
    evaluate.push(format!("  for (var k = 0u; k < {}u; k++) {{", o.cp_count));
    evaluate.push(if o.cp.from_cache {
        format!("    let rec = (inst * _wtp.count + _wpatch * _wtp.pv + k) * {}u;", o.cp.stride)
    } else {
        format!("    let rec = (ii * {}u + k) * {}u;", o.cp_count, o.cp.stride)
    });
    if st.builtin_inputs.contains("gl_in") {
        evaluate.push(format!("    gl_in[k].gl_Position = {};", read_words("_wcp", "rec", &GType::Vector(ScalarKind::Float, 4))));
        evaluate.push(format!("    gl_in[k].gl_PointSize = {};", read_words("_wcp", "rec + 4u", &GType::Scalar(ScalarKind::Float))));
        for it in &o.cp.items {
            if it.name.starts_with("gl_ClipDistance[") || it.name.starts_with("gl_CullDistance[") {
                evaluate.push(format!("    gl_in[k].{} = {};", it.name, read_words("_wcp", &format!("rec + {}u", it.word), &it.ty)));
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
            if let Some(item) = o.cp.items.iter().find(|it| it.name == key) {
                evaluate.push(format!("    {} = {};", l.acc, read_words("_wcp", &format!("rec + {}u", item.word), &l.ty)));
            }
        }
    }
    evaluate.push("  }".into());
    for inp in &st.inputs {
        let inp = inp.borrow();
        let Some(patch) = o.patch.as_ref() else { continue };
        if !inp.patch {
            continue;
        }
        for (i, l) in io_leaves(&inp.ty, &inp.accessor).into_iter().enumerate() {
            let key = format!("{}#{i}", inp.name);
            if let Some(item) = patch.items.iter().find(|it| it.name == key) {
                evaluate.push(format!("  {} = {};", l.acc, read_words("_wpp", &format!("q + {}u", item.word), &l.ty)));
            }
        }
    }
    evaluate.push(format!("  {}();", st.main_fn));

    let mut m: Vec<String> = Vec::new();
    if let Some(cap) = &cap {
        // Compute variants (capture for a geometry shader / vertex records, transform feedback).
        m.push("  let _wid = gid.x + gid.y * nwg.x * 64u;".into());
        // _wtp.p0: first patch instance of this dispatch (chunked captures; records are relative to it).
        // _wtp.p2: the slots per patch instance when the draw knows the biggest patch (else the bound the module was made with).
        m.push(format!("  let _wpps = select({}u, _wtp.p2, _wtp.p2 != 0u);", cap.per_patch));
        m.push("  let ii = _wid / _wpps + _wtp.p0;".into());
        m.push("  let vi = _wid % _wpps;".into());
        m.push("  if (ii >= _wtp.total) { return; }".into());
        m.push(format!("  let _wrec = _wid * {}u;", cap.stride));
        m.push("  let _wpatch = ii % _wtp.patches;".into());
        m.push("  let inst = ii / _wtp.patches;".into());
        m.extend(levels.iter().cloned());
        if capture_points {
            m.push("  if (vi >= _w_tess_pcount(lv)) { return; }".into());
        } else if xfb.is_some() {
            m.push("  if (vi >= _w_tess_vcount(lv)) { return; }".into());
        } else if cap.valid_word < 0 {
            // Vertex records: unused slots get a position outside the clip volume.
            m.push("  if (vi >= _w_tess_vcount(lv)) { _wtc[_wrec] = bitcast<u32>(2.0f); _wtc[_wrec + 1u] = bitcast<u32>(2.0f); _wtc[_wrec + 2u] = bitcast<u32>(2.0f); _wtc[_wrec + 3u] = bitcast<u32>(1.0f); return; }".into());
        } else {
            m.push(format!("  if (vi >= _w_tess_vcount(lv)) {{ _wtc[_wrec + {}u] = 0u; return; }}", cap.valid_word));
        }
        m.extend(evaluate.iter().cloned());
        if let Some(x) = xfb {
            let vpo = tess_output_verts(t);
            m.push(format!("  let _wpre0 = _wpre[{TESS_PREFIX_HEADER}u + ii];"));
            m.push("  let _wov = _wpre0 + vi;".into());
            m.push(format!("  if (_wpre0 + (vi / {vpo}u + 1u) * {vpo}u <= _wpre[4u]) {{"));
            for it in &x.items {
                let n = if let GType::Vector(_, n) = &it.ty { *n } else { 1 };
                let sk = scalar_kind(&it.ty);
                for k in 0..n {
                    let c = if n == 1 { it.acc.clone() } else { format!("{}.{}", it.acc, ['x', 'y', 'z', 'w'][k as usize]) };
                    let val = match sk {
                        Some(ScalarKind::Uint) => c,
                        Some(ScalarKind::Bool) => format!("u32({c})"),
                        _ => format!("bitcast<u32>({c})"),
                    };
                    let bi = it.buffer as usize;
                    let alias = x.alias.as_ref().and_then(|a| a.get(bi)).copied().unwrap_or(it.buffer);
                    let stride = x.strides.get(bi).map(|s| jsnum::fmt(*s as f64 / 4.0)).unwrap_or_else(|| "NaN".to_string());
                    m.push(format!(
                        "    _wxb{alias}[_wpre[{}u] + _wov * {stride}u + {}u] = {val};",
                        it.buffer,
                        jsnum::fmt(it.offset as f64 / 4.0 + k as f64)
                    ));
                }
            }
            m.push("  }".into());
        } else {
            for it in cap.items {
                m.extend(write_words("_wtc", &format!("_wrec + {}u", it.word), &it.ty, &it.acc).into_iter().map(|x| format!("  {x}")));
            }
            // Valid word: patch number + 1 (gl_PrimitiveIDIn of a geometry shader after tessellation).
            if cap.valid_word >= 0 {
                m.push(format!("  _wtc[_wrec + {}u] = _wpatch + _wtp.primBase + 1u;", cap.valid_word));
            }
        }
        out.push(format!(
            "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n{}\n}}",
            m.join("\n")
        ));
        return Ok(out.join("\n"));
    }

    // Vertex stage of the draw: _w_tes_eval runs the shader for one corner (cull distances need every
    // corner of the primitive: a primitive is dropped when one distance is negative at all of them).
    let mut ev_fields: Vec<String> = vec!["pos: vec4<f32>".into(), "cd: array<f32, 8>".into(), "cu: array<f32, 8>".into()];
    // (Vulkan: the primitive shading rate this stage writes, for the fragment shader.)
    if extras.primitive_rate.is_some() {
        ev_fields.push("pr: u32".into());
    }
    for x in &o.outputs {
        ev_fields.push(format!("{}: {}", x.field, io_type_of(&x.ty)?));
    }
    out.push(format!("struct _WTesV {{ {} }}", ev_fields.join(", ")));
    let ones = "array<f32, 8>(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)";
    let mut out_assigns: Vec<String> = o.outputs.iter().map(|x| format!("  e.{} = {};", x.field, x.acc)).collect();
    if extras.primitive_rate.is_some() {
        out_assigns.push(format!("  e.pr = {};", if st.builtin_outputs.contains("gl_PrimitiveShadingRateEXT") { "u32(gl_PrimitiveShadingRateEXT)" } else { "0u" }));
    }
    out.push(format!(
        "fn _w_tes_eval(ii: u32, vi: u32) -> _WTesV {{
  let _wpatch = ii % _wtp.patches;
  let inst = ii / _wtp.patches;
{}
{}
  var e: _WTesV;
  e.pos = {};
  e.cd = {};
  e.cu = {};
{}
  return e;
}}",
        levels.join("\n"),
        evaluate.join("\n"),
        if st.builtin_outputs.contains("gl_Position") { "gl_Position" } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)" },
        if clip { "gl_ClipDistance" } else { ones },
        if cull { "gl_CullDistance" } else { ones },
        out_assigns.join("\n")
    ));
    let mut fields: Vec<String> = vec!["  @builtin(position) @invariant _wpos: vec4<f32>,".into()];
    for x in &o.outputs {
        fields.push(format!("  @location({}){} {}: {},", x.loc, x.interp, x.field, io_type_of(&x.ty)?));
    }
    if clip && o.clip_distances {
        fields.push("  @builtin(clip_distances) _wcdo: array<f32, 8>,".into());
    }
    if let Some(l) = extras.clip_distance {
        fields.push(format!("  @location({l}) _wcd0: vec4<f32>,"));
        fields.push(format!("  @location({}) _wcd1: vec4<f32>,", l + 1));
    }
    if let Some(l) = extras.cull_distance {
        fields.push(format!("  @location({l}) _wcu0: vec4<f32>,"));
        fields.push(format!("  @location({}) _wcu1: vec4<f32>,", l + 1));
    }
    // gl_PrimitiveID of the fragment shader: the patch number (restarting with every instance).
    if let Some(l) = extras.primitive_id {
        fields.push(format!("  @location({l}) @interpolate(flat) _wpid: u32,"));
    }
    if let Some(l) = extras.primitive_rate {
        fields.push(format!("  @location({l}) @interpolate(flat) _wprr: u32,"));
    }
    if let Some(l) = extras.point_coord {
        fields.push(format!("  @location({l}) _wpc: vec2<f32>,"));
    }
    // The line coordinates of a fragment shader that can draw stippled lines: draws that are not quads of lines have none.
    if let Some(l) = extras.line_coord {
        fields.push(format!("  @location({l}) @interpolate(linear) _wln: vec4<f32>,"));
    }
    if let Some(l) = extras.soft_depth {
        fields.push(format!("  @location({l}) _wsz0: vec4<f32>,"));
        fields.push(format!("  @location({}) _wsz1: vec4<f32>,", l + 1));
    }
    out.push(format!("struct _wVSOut {{\n{}\n}}", fields.join("\n")));
    m.push("  var _wo: _wVSOut;".into());
    m.extend(levels.iter().cloned());
    m.push("  if (vi >= _w_tess_vcount(lv)) { _wo._wpos = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f); return _wo; }".into());
    m.push("  let e = _w_tes_eval(ii, vi);".into());
    m.push("  var _wp = e.pos;".into());
    if cull {
        let vpo = tess_output_verts(t);
        m.push(format!("  let _wb = vi - vi % {vpo}u;"));
        m.push("  var _wcm = 0xffu;".into());
        m.push(format!("  for (var j = 0u; j < {vpo}u; j++) {{"));
        m.push("    var c = e.cu;".into());
        m.push("    if (_wb + j != vi) { c = _w_tes_eval(ii, _wb + j).cu; }".into());
        m.push("    var mj = 0u;".into());
        m.push("    for (var k = 0u; k < 8u; k++) { if (c[k] < 0.0f) { mj |= 1u << k; } }".into());
        m.push("    _wcm &= mj;".into());
        m.push("  }".into());
        m.push("  if (_wcm != 0u) { _wp = vec4<f32>(0.0f, 0.0f, 0.0f, -1.0f); }".into());
    }
    m.extend((o.epilogue)("_wp"));
    m.push("  _wo._wpos = _wp;".into());
    if clip || extras.clip_distance.is_some() {
        // Only enabled clip planes (GL_CLIP_DISTANCEi) clip.
        m.push("  var _wcd = e.cd;".into());
        m.push("  let _wcen = (_u._w_hdr.a.w >> 8u) & 0xffi;".into());
        m.push("  for (var k = 0u; k < 8u; k++) { if (((_wcen >> k) & 1i) == 0i) { _wcd[k] = 1.0f; } }".into());
        if clip && o.clip_distances {
            m.push("  _wo._wcdo = _wcd;".into());
        }
        // The varyings keep the values written (the fragment stage reads them and masks its clip test).
        if extras.clip_distance.is_some() {
            m.push("  _wo._wcd0 = vec4<f32>(e.cd[0], e.cd[1], e.cd[2], e.cd[3]);".into());
            m.push("  _wo._wcd1 = vec4<f32>(e.cd[4], e.cd[5], e.cd[6], e.cd[7]);".into());
        }
    }
    if extras.cull_distance.is_some() {
        m.push("  _wo._wcu0 = vec4<f32>(e.cu[0], e.cu[1], e.cu[2], e.cu[3]);".into());
        m.push("  _wo._wcu1 = vec4<f32>(e.cu[4], e.cu[5], e.cu[6], e.cu[7]);".into());
    }
    for x in &o.outputs {
        m.push(format!("  _wo.{} = e.{};", x.field, x.field));
    }
    if extras.primitive_id.is_some() {
        m.push("  _wo._wpid = ii % _wtp.patches + _wtp.primBase;".into());
    }
    if extras.primitive_rate.is_some() {
        m.push("  _wo._wprr = e.pr;".into());
    }
    if extras.point_coord.is_some() {
        m.push("  _wo._wpc = vec2<f32>(0.5f, 0.5f);".into());
    }
    if extras.line_coord.is_some() {
        m.push("  _wo._wln = vec4<f32>(0.0f, 0.0f, 0.0f, 0.0f);".into());
    }
    m.push("  return _wo;".into());
    out.push(format!("@vertex\nfn main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> _wVSOut {{\n{}\n}}", m.join("\n")));
    Ok(out.join("\n"))
}
