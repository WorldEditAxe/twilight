//! Vertex entry: interface types, epilogues, vertex outputs, vertex / compute entry points.
//! Ports `src/glsl/linker/vertex.ts`.
use std::cell::Cell;
use std::sync::LazyLock;

use indexmap::IndexMap;
use regex::{Captures, Regex};

use super::io::{io_leaves, io_slots};
use super::types::{InputKind, ModuleOptions, Normalize32, ProgramLayout, VaryingAssignment};
use super::varyings::{packed_output_fields, OutputField};
use crate::pulling::{pulled_vertex_entry, PullBindings, PullEntryInput, PullOutputVar};
use crate::translator::stage_types::{InterfaceVar, InterpolationKind, ShaderStage, TranslatedStage};
use crate::types::{scalar_kind, type_name, wgsl_scalar, GType, ScalarKind};
use super::gl_support::LResult as Result;
use super::io::LinkError;

/// `ioType`: the WGSL type of an interface scalar / vector.
pub fn io_type(t: &GType) -> Result<String> {
    match t {
        GType::Scalar(s) => Ok(wgsl_scalar(*s).to_string()),
        GType::Vector(s, n) => Ok(format!("vec{}<{}>", n, wgsl_scalar(*s))),
        _ => Err(LinkError::new(format!("bad interface type {}", type_name(t)))),
    }
}

thread_local! {
    /// glShadeModel(GL_FLAT) for this module: legacy color varyings without an interpolation qualifier are flat.
    static FLAT_LEGACY_COLORS: Cell<bool> = const { Cell::new(false) };
}

pub fn set_flat_legacy_colors(v: bool) {
    FLAT_LEGACY_COLORS.with(|c| c.set(v));
}

pub fn flat_legacy_colors() -> bool {
    FLAT_LEGACY_COLORS.with(|c| c.get())
}

/// Interpolation attributes of an inter-stage variable. Sample / centroid sampling is not declared: the
/// fragment entry moves center-interpolated values to the sample / centroid itself (see fragmentEntry),
/// so that they agree exactly with interpolateAtSample / interpolateAtCentroid.
pub fn interp(v: &InterfaceVar, slot: Option<&GType>) -> String {
    // WGSL requires integral inter-stage values to be flat (GLSL: only fragment inputs must be declared flat; integer
    // members of structure varyings, e.g. the struct outputs of mesh shaders, arrive here without a qualifier).
    if let Some(slot) = slot {
        let k = scalar_kind(slot);
        if k != Some(ScalarKind::Float) && k != Some(ScalarKind::Float16) {
            return " @interpolate(flat)".to_string();
        }
    }
    if v.interpolation == InterpolationKind::Flat || (flat_legacy_colors() && v.legacy_color && !v.interpolation_explicit) {
        return " @interpolate(flat)".to_string();
    }
    if v.interpolation == InterpolationKind::Linear {
        return " @interpolate(linear)".to_string();
    }
    String::new()
}

/// The epilogue of a stage: statements finishing the position variable `v`.
pub type Epilogue = Box<dyn Fn(&str) -> Vec<String>>;

/// Convert GL clip coordinates to WebGPU: clip-control depth, depth range and the Y flip.
pub fn clip_epilogue(v: &str) -> Vec<String> {
    vec![
        // NV_viewport_swizzle (header e.z: 3 bits per component, source * 2 + negate, bit 12 set when not identity).
        format!("  {{ let _wsw = bitcast<i32>(_u._w_hdr.e.z); if (_wsw != 0i) {{ let _wsv = {v}; var _wsr: vec4<f32>; for (var _wk = 0u; _wk < 4u; _wk++) {{ let _wc = (_wsw >> (3u * _wk)) & 7i; _wsr[_wk] = select(1.0f, -1.0f, (_wc & 1i) != 0i) * _wsv[u32(_wc >> 1u)]; }} {v} = _wsr; }} }}"),
        format!("  var _wz01 = {v}.z;"),
        format!("  if ((_u._w_hdr.a.w & 1i) == 0i) {{ _wz01 = ({v}.z + {v}.w) * 0.5f; }}"),
        format!("  if ((_u._w_hdr.a.w & 8i) != 0i) {{ {v}.z = select({v}.w - _wz01, _wz01, _u._w_hdr.b.x <= _u._w_hdr.b.y); }}"),
        // Depth range not applied by the viewport (a gl_FragDepth-writing draw, or one whose fragment stage applies the
        // polygon offset, with a narrowed range; viewport depths [0, 1]): the clip depth stays the [0, 1] one, so that
        // WebGPU clips at GL's near / far planes; the fragment stage maps it to the depth range
        // (`fragment_outputs::depth_range_map`, `PolygonOffsetEmu::range`).
        format!("  else {{ {v}.z = _wz01; }}"),
        // Constant polygon offset: GL clips before offsetting and clamps the result to [0, 1]; vertices inside the
        // depth range stay inside. (Approximation, exact for primitives at least |e.y| away from the near / far
        // planes: WebGPU clips after the shift, the per-vertex clamp bends the depth of primitives within |e.y| of a
        // plane, and the result is confined to the viewport's depth range rather than [0, 1]. Only where the
        // fragment stage cannot apply it, see gl-core `polygon_offset_fragment`; with the depth range mapped by the
        // fragment stage, that stage adds it.)
        format!("  if (_u._w_hdr.e.y != 0.0f && (_u._w_hdr.a.w & 8i) != 0i) {{ let _wzo = {v}.z + _u._w_hdr.e.y * {v}.w; {v}.z = select(_wzo, clamp(_wzo, 0.0f, {v}.w), {v}.z >= 0.0f && {v}.z <= {v}.w); }}"),
        // GL_DEPTH_CLAMP without depth-clip-control: the depth is compressed so that WebGPU does not clip it (the
        // fragment stage restores and clamps it, see depth_clamp.rs).
        super::depth_clamp::compress_stmt(v),
        format!("  if ((_u._w_hdr.a.w & 2i) == 0i) {{ {v}.y = -{v}.y; }}"),
        // A pass on a part of the target (a tile of a texture larger than the device's, or a viewport larger than the device has): header g maps the
        // viewport's clip coordinates to the part's.
        format!("  if (_u._w_hdr.g.x != 0.0f) {{ {v}.x = {v}.x * _u._w_hdr.g.x + {v}.w * _u._w_hdr.g.y; {v}.y = {v}.y * _u._w_hdr.g.z + {v}.w * _u._w_hdr.g.w; }}"),
    ]
}

/// WGSL condition: a geometry shader output record of layer word `lw` and viewport word `vw` is not drawn in the pass of
/// layer `L` / viewport `V` (when the pass filters layers `fl` / viewports `fv`). NV_viewport_array2: a viewport word
/// with bit 31 holds a viewport mask (the primitive is broadcast to those viewports); a layer word with bit 30 is
/// relative to the pass's viewport.
pub fn gs_record_rejected(lw: &str, vw: &str, fl: &str, fv: &str, l: &str, v: &str) -> String {
    let v_rej = format!("select({vw} != {v}, (({vw} >> {v}) & 1u) == 0u, ({vw} & 0x80000000u) != 0u)");
    let layer = format!("(({lw} & 0x3fffffffu) + select(0u, select(0u, {v}, {fv}), ({lw} & 0x40000000u) != 0u))");
    format!("(({fl}) && {layer} != {l}) || (({fv}) && {v_rej})")
}

/// Epilogue of a vertex / tessellation evaluation stage that writes gl_Layer or gl_ViewportIndex
/// (ARB_shader_viewport_layer_array, AMD_vertex_shader_layer / _viewport_index): the draw is repeated once per
/// layer / viewport (see drawPerLayer), the pass's layer / viewport in the draw header (flags 1 << 16 / 1 << 17 of
/// a.w, values d.y / d.z); vertices of another layer / viewport are moved outside the clip volume.
pub fn stage_epilogue(st: &TranslatedStage) -> Epilogue {
    let mut filters: Vec<String> = Vec::new();
    let mask = st.builtin_outputs.contains("gl_ViewportMask");
    // NV_viewport_array2: a viewport_relative gl_Layer is offset by the viewport index (the pass's with a mask).
    let vpi = if mask {
        "select(0i, bitcast<i32>(_u._w_hdr.d.z), (_u._w_hdr.a.w & (1i << 17u)) != 0i)"
    } else if st.builtin_outputs.contains("gl_ViewportIndex") {
        "gl_ViewportIndex"
    } else {
        "0i"
    };
    let layer = if st.viewport_relative_layer { format!("(gl_Layer + {vpi})") } else { "gl_Layer".to_string() };
    if st.builtin_outputs.contains("gl_Layer") {
        filters.push(format!("((_u._w_hdr.a.w & (1i << 16u)) != 0i && {layer} != bitcast<i32>(_u._w_hdr.d.y))"));
    }
    // A viewport mask broadcasts the primitive to every viewport of the mask (one pass per viewport).
    if mask {
        filters.push("((_u._w_hdr.a.w & (1i << 17u)) != 0i && ((gl_ViewportMask[0] >> bitcast<u32>(_u._w_hdr.d.z)) & 1i) == 0i)".to_string());
    } else if st.builtin_outputs.contains("gl_ViewportIndex") {
        filters.push("((_u._w_hdr.a.w & (1i << 17u)) != 0i && gl_ViewportIndex != bitcast<i32>(_u._w_hdr.d.z))".to_string());
    }
    if filters.is_empty() || (st.stage != ShaderStage::Vertex && st.stage != ShaderStage::TessEvaluation) {
        return Box::new(clip_epilogue);
    }
    Box::new(move |v: &str| {
        let mut r = vec![format!("  if ({}) {{ {v} = vec4<f32>(0.0f, 0.0f, 0.0f, -1.0f); }}", filters.join(" || "))];
        r.extend(clip_epilogue(v));
        r
    })
}

/// Vertex outputs consumed by the fragment stage, flattened to interface leaves.
pub fn vertex_outputs(st: &TranslatedStage, varyings: &VaryingAssignment) -> Result<Vec<OutputField>> {
    if let Some(packed) = &varyings.packed {
        let items: Vec<(String, Vec<_>)> = st
            .outputs
            .iter()
            .map(|v| {
                let v = v.borrow();
                (v.name.clone(), io_slots(&io_leaves(&v.ty, &v.accessor)))
            })
            .collect();
        return Ok(packed_output_fields(packed, &items));
    }
    let mut res = Vec::new();
    let mut k = 0;
    for v in &st.outputs {
        let v = v.borrow();
        let Some(loc) = varyings.outputs.get(&v.name) else { continue };
        for slot in io_slots(&io_leaves(&v.ty, &v.accessor)) {
            let consumer = varyings.consumers.as_ref().and_then(|c| c.get(&v.name));
            let interp_s = match consumer {
                Some(c) => interp(&c.borrow(), Some(&slot.ty)),
                None => interp(&v, Some(&slot.ty)),
            };
            res.push(OutputField { field: format!("_wv{k}"), loc: loc + slot.loc, ty: slot.ty.clone(), interp: interp_s, acc: slot.value.clone(), spilled: false });
            k += 1;
        }
    }
    Ok(res)
}

/// `ioLeaves` in the form the pulling / tessellation emitters take (they have no double component).
pub fn pulling_leaves(t: &GType, acc: &str) -> Vec<crate::pulling::IoLeaf> {
    io_leaves(t, acc).into_iter().map(|l| crate::pulling::IoLeaf { acc: l.acc, ty: l.ty, loc: l.loc, comp: l.comp }).collect()
}

/// An [`OutputField`] as an output of the pulling emitter.
pub fn pull_output(o: &OutputField) -> PullOutputVar {
    PullOutputVar { field: o.field.clone(), loc: o.loc as u32, ty: o.ty.clone(), interp: o.interp.clone(), acc: o.acc.clone(), spilled: o.spilled }
}

struct Fetched {
    fname: String,
    kind: &'static str,
    comps: i64,
}

fn ws_of(kind: &str) -> &'static str {
    match kind {
        "sint" => "i32",
        "uint" => "u32",
        _ => "f32",
    }
}

fn xyzw(a: usize, b: usize) -> String {
    "xyzw".get(a.min(4)..b.min(4)).unwrap_or("").to_string()
}

pub fn vertex_entry(layout: &ProgramLayout, st: &TranslatedStage, opts: &ModuleOptions, pull_bindings: Option<&PullBindings>) -> Result<String> {
    let varyings = opts.varyings.as_ref().unwrap_or(&layout.varyings);
    let outputs = vertex_outputs(st, varyings)?;
    let default_extras = Default::default();
    let extras = opts.extras.as_ref().unwrap_or(&default_extras);
    let clip_builtin = opts.clip_distances_builtin && st.builtin_outputs.contains("gl_ClipDistance");
    if let (Some(pull), Some(pb)) = (&opts.pull, pull_bindings) {
        let attrs = &layout.attributes;
        return Ok(pulled_vertex_entry(
            pull,
            &PullEntryInput {
                capture: opts.capture.clone(),
                st,
                attrib_location: Box::new(|name: &str| attrs.iter().find(|a| a.name == name).map(|a| a.location).unwrap_or(0)),
                outputs: outputs.iter().map(pull_output).collect(),
                extras: extras.clone(),
                bindings: pb.clone(),
                group: opts.group as u32,
                io_leaves: Box::new(pulling_leaves),
                epilogue: stage_epilogue(st),
                clip_distances: clip_builtin,
            },
        )?);
    }
    let mut in_fields: Vec<String> = Vec::new();
    let mut pro: Vec<String> = Vec::new();
    let attrs = &layout.attributes;
    let mut n = 0;
    // Attributes sharing a location (layout(component)) read one vertex input: the whole vec4, then their components.
    let mut leaf_locs: IndexMap<i64, i64> = IndexMap::new();
    // (Unused attributes left without a location, see the attribute allocation: no vertex input.)
    let inputs: Vec<_> = st.inputs.iter().filter(|v| attrs.iter().find(|x| x.name == v.borrow().name).map(|a| a.location).unwrap_or(0) >= 0).collect();
    let attr_of = |name: &str| -> Result<&super::types::AttributeInfo> {
        attrs.iter().find(|x| x.name == name).ok_or_else(|| LinkError::new("Cannot read properties of undefined (reading 'location')"))
    };
    for v in &inputs {
        let v = v.borrow();
        let a = attr_of(&v.name)?;
        for leaf in io_leaves(&v.ty, &v.accessor) {
            *leaf_locs.entry(a.location + leaf.loc).or_insert(0) += 1;
        }
    }
    let mut fetched: IndexMap<i64, Fetched> = IndexMap::new();
    for v in &inputs {
        let v = v.borrow();
        let a = attr_of(&v.name)?;
        for leaf in io_leaves(&v.ty, &v.accessor) {
            let loc = a.location + leaf.loc;
            let shader_kind = scalar_kind(&leaf.ty).ok_or_else(|| LinkError::new("no scalar kind"))?;
            let shader_n = if let GType::Vector(_, n) = &leaf.ty { *n as i64 } else { 1 };
            let comp = v.component.unwrap_or(0);
            let aliased = comp > 0 || leaf_locs.get(&loc).copied().unwrap_or(0) > 1;
            let want_n = if aliased { 4 } else { shader_n };
            let fmt = opts.vertex_inputs.as_ref().and_then(|m| m.get(&loc));
            if !fetched.contains_key(&loc) {
                let kind: &'static str = match fmt {
                    Some(f) => match f.kind {
                        InputKind::Float => "float",
                        InputKind::Sint => "sint",
                        InputKind::Uint => "uint",
                    },
                    None => match shader_kind {
                        ScalarKind::Int => "sint",
                        ScalarKind::Uint => "uint",
                        _ => "float",
                    },
                };
                let f = Fetched { fname: format!("_wa{n}"), kind, comps: fmt.map(|f| f.components).unwrap_or(want_n) };
                n += 1;
                let ws0 = ws_of(f.kind);
                in_fields.push(format!("  @location({loc}) {}: {},", f.fname, if f.comps == 1 { ws0.to_string() } else { format!("vec{}<{ws0}>", f.comps) }));
                fetched.insert(loc, f);
            }
            let f = &fetched[&loc];
            let mut comps = f.comps;
            let mut ws = ws_of(f.kind);
            // Expand/shrink to the shader's component count with GL defaults (0,0,0,1), then convert.
            let mut val = format!("_wi.{}", f.fname);
            if let Some(norm) = fmt.and_then(|f| f.normalize.as_ref()) {
                // GL normalization of 32-bit integers: u / (2^32 - 1), max(i / (2^31 - 1), -1).
                let ft = if comps == 1 { "f32".to_string() } else { format!("vec{comps}<f32>") };
                val = match *norm {
                    Normalize32::Unorm32 => format!("({ft}({val}) / 4294967295.0f)"),
                    Normalize32::Snorm32 => format!("max({ft}({val}) / 2147483647.0f, {ft}(-1.0f))"),
                    // 16.16 fixed point (fetched as sint).
                    Normalize32::Fixed => format!("({ft}({val}) / 65536.0f)"),
                    // GL 4.6 section 10.3.8 / 2.3.5.2: c / (2^(b-1) - 1) clamped to -1 (signed), c / (2^b - 1) (unsigned).
                    Normalize32::Packed1010102 { signed, normalized, bgra } => {
                        let w = format!("u32({val})");
                        let mut c: Vec<String> = [(10u32, 0u32), (10, 10), (10, 20), (2, 30)]
                            .iter()
                            .map(|&(b, s)| {
                                if signed {
                                    let v = format!("f32(bitcast<i32>({w} << {}u) >> {}u)", 32 - b - s, 32 - b);
                                    if normalized { format!("max({v} / {}.0f, -1.0f)", (1u32 << (b - 1)) - 1) } else { v }
                                } else {
                                    let v = format!("f32(({w} >> {s}u) & {}u)", (1u32 << b) - 1);
                                    if normalized { format!("({v} / {}.0f)", (1u32 << b) - 1) } else { v }
                                }
                            })
                            .collect();
                        if bgra {
                            c.swap(0, 2);
                        }
                        comps = 4;
                        format!("vec4<f32>({})", c.join(", "))
                    }
                };
                ws = "f32";
            }
            if comps != want_n {
                let zero = match ws { "f32" => "0.0f", "i32" => "0i", _ => "0u" };
                let one = match ws { "f32" => "1.0f", "i32" => "1i", _ => "1u" };
                let src: Vec<String> = if comps == 1 { vec![val.clone()] } else { (0..comps as usize).map(|k| format!("{val}.{}", xyzw(k, k + 1))).collect() };
                let g = |i: usize, d: &str| src.get(i).cloned().unwrap_or_else(|| d.to_string());
                let mut full = vec![g(0, zero), g(1, zero), g(2, zero), g(3, one)];
                full.truncate(want_n as usize);
                val = if want_n == 1 { full[0].clone() } else { format!("vec{want_n}<{ws}>({})", full.join(", ")) };
            }
            if aliased {
                val = format!("({val}).{}", xyzw(comp as usize, (comp + shader_n) as usize));
            }
            let target = io_type(&leaf.ty)?;
            if ws != wgsl_scalar(shader_kind) {
                val = format!("{target}({val})");
            }
            pro.push(format!("  {} = {val};", leaf.acc));
        }
    }
    let bi = &st.builtin_inputs;
    if bi.contains("gl_VertexID") || bi.contains("gl_VertexIndex") {
        in_fields.push("  @builtin(vertex_index) _wvi: u32,".to_string());
        if bi.contains("gl_VertexID") {
            pro.push("  gl_VertexID = i32(_wi._wvi);".to_string());
        }
        if bi.contains("gl_VertexIndex") {
            pro.push("  gl_VertexIndex = i32(_wi._wvi);".to_string());
        }
    }
    let records = opts.draw_records;
    if bi.contains("gl_InstanceID") || bi.contains("gl_InstanceIndex") || records.is_some() {
        in_fields.push("  @builtin(instance_index) _wii: u32,".to_string());
        if records.is_some() {
            // Per-draw records (see `DrawRecords`): the first instance of a draw bound to a window of records is its
            // record (header word f.w of the window's first record set); a block of its own is record 0.
            pro.insert(0, "  _wrecon = bitcast<u32>(_ua[0u]._w_hdr.f.w) != 0u;\n  _wrec = select(0u, _wi._wii, _wrecon);".to_string());
        }
        if bi.contains("gl_InstanceID") {
            pro.push(if records.is_some() { "  gl_InstanceID = select(i32(_wi._wii) - _u._w_hdr.a.y, 0i, _wrecon);" } else { "  gl_InstanceID = i32(_wi._wii) - _u._w_hdr.a.y;" }.to_string());
        }
        if bi.contains("gl_InstanceIndex") {
            pro.push(if records.is_some() { "  gl_InstanceIndex = select(i32(_wi._wii), _u._w_hdr.a.y, _wrecon);" } else { "  gl_InstanceIndex = i32(_wi._wii);" }.to_string());
        }
    }
    if bi.contains("gl_BaseVertex") {
        pro.push("  gl_BaseVertex = _u._w_hdr.a.x;".to_string());
    }
    if bi.contains("gl_BaseInstance") {
        pro.push("  gl_BaseInstance = _u._w_hdr.a.y;".to_string());
    }
    if bi.contains("gl_DrawID") {
        pro.push("  gl_DrawID = _u._w_hdr.a.z;".to_string());
    }

    // @invariant: positions computed identically in different programs give identical values (GLSL invariant
    // gl_Position; also what multi-pass algorithms relying on GL_EQUAL depth tests expect).
    let mut out_fields: Vec<String> = vec!["  @builtin(position) @invariant _wpos: vec4<f32>,".to_string()];
    let mut epi: Vec<String> = Vec::new();
    let pos = if st.builtin_outputs.contains("gl_Position") { "gl_Position" } else { "vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)" };
    epi.push(format!("  var _wp = {pos};"));
    epi.extend(stage_epilogue(st)("_wp"));
    epi.push("  _wo._wpos = _wp;".to_string());
    if st.builtin_outputs.contains("gl_ClipDistance") && clip_builtin {
        // Only enabled clip planes (GL_CLIP_DISTANCEi) clip; the varyings keep the values written (the fragment stage
        // reads them, and its clip test masks the planes itself).
        epi.push("  let _wcm = (_u._w_hdr.a.w >> 8u) & 0xffi;".to_string());
        epi.push("  var _wcdc = gl_ClipDistance;".to_string());
        epi.push("  for (var _wk = 0; _wk < 8; _wk++) { if (((_wcm >> u32(_wk)) & 1i) == 0i) { _wcdc[_wk] = 1.0f; } }".to_string());
        out_fields.push("  @builtin(clip_distances) _wcd: array<f32, 8>,".to_string());
        epi.push("  _wo._wcd = _wcdc;".to_string());
    }
    if let Some(cd) = extras.clip_distance {
        out_fields.push(format!("  @location({cd}) _wcd0: vec4<f32>,"));
        out_fields.push(format!("  @location({}) _wcd1: vec4<f32>,", cd + 1));
        if st.builtin_outputs.contains("gl_ClipDistance") {
            epi.push("  _wo._wcd0 = vec4<f32>(gl_ClipDistance[0], gl_ClipDistance[1], gl_ClipDistance[2], gl_ClipDistance[3]);".to_string());
            epi.push("  _wo._wcd1 = vec4<f32>(gl_ClipDistance[4], gl_ClipDistance[5], gl_ClipDistance[6], gl_ClipDistance[7]);".to_string());
        } else {
            epi.push("  _wo._wcd0 = vec4<f32>(1.0f); _wo._wcd1 = vec4<f32>(1.0f);".to_string());
        }
    }
    if let Some(cu) = extras.cull_distance {
        out_fields.push(format!("  @location({cu}) _wcu0: vec4<f32>,"));
        out_fields.push(format!("  @location({}) _wcu1: vec4<f32>,", cu + 1));
        if st.builtin_outputs.contains("gl_CullDistance") {
            epi.push("  _wo._wcu0 = vec4<f32>(gl_CullDistance[0], gl_CullDistance[1], gl_CullDistance[2], gl_CullDistance[3]);".to_string());
            epi.push("  _wo._wcu1 = vec4<f32>(gl_CullDistance[4], gl_CullDistance[5], gl_CullDistance[6], gl_CullDistance[7]);".to_string());
        } else {
            epi.push("  _wo._wcu0 = vec4<f32>(1.0f); _wo._wcu1 = vec4<f32>(1.0f);".to_string());
        }
    }
    for o in outputs.iter().filter(|x| !x.spilled) {
        out_fields.push(format!("  @location({}){} {}: {},", o.loc, o.interp, o.field, io_type(&o.ty)?));
        epi.push(format!("  _wo.{} = {};", o.field, o.acc));
    }
    if let Some(l) = records.and_then(|r| r.location) {
        out_fields.push(format!("  @location({l}) @interpolate(flat) _wrecv: u32,"));
        epi.push("  _wo._wrecv = _wrec;".to_string());
    }
    let in_decl = if in_fields.is_empty() { String::new() } else { format!("struct _wVSIn {{\n{}\n}}\n", in_fields.join("\n")) };
    Ok(format!(
        "{in_decl}struct _wVSOut {{\n{}\n}}\n@vertex\nfn main({}) -> _wVSOut {{\n{}\n  {}();\n  var _wo: _wVSOut;\n{}\n  return _wo;\n}}",
        out_fields.join("\n"),
        if in_fields.is_empty() { "" } else { "_wi: _wVSIn" },
        pro.join("\n"),
        st.main_fn,
        epi.join("\n")
    ))
}

static RE_ENTRY_FN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(@(?:compute|fragment)\b[^\n]*\n\s*fn (\w+)\()").unwrap());
static RE_ENTRY_BODY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(@(?:compute|fragment)\b[^\n]*\n\s*fn \w+\([^{]*\{)").unwrap());

/// GL_ARB_shader_ballot: every compute / fragment entry point of a module receives the subgroup builtins and stores
/// them in the gl_SubGroupInvocationARB / gl_SubGroupSizeARB privates the shader reads.
pub fn subgroup_entries(code: &str) -> String {
    // (The exchange of emulated subgroups; predicated functions on native subgroups have the native builtins.)
    if code.contains("fn _wsg_put(") {
        return crate::subgroup_emu::emulated_entries(code);
    }
    let a = RE_ENTRY_FN.replace_all(code, |c: &Captures| {
        format!("{}@builtin(subgroup_invocation_id) _w_sgid: u32, @builtin(subgroup_size) _w_sgsz: u32, ", &c[0])
    });
    RE_ENTRY_BODY
        .replace_all(&a, |c: &Captures| format!("{}\n  gl_SubGroupInvocationARB = _w_sgid;\n  gl_SubGroupSizeARB = _w_sgsz;", &c[0]))
        .into_owned()
}

pub fn compute_entry(st: &TranslatedStage, size: Option<[i64; 3]>, virt: Option<([i64; 3], [i64; 3])>, shared_index: bool) -> Result<String> {
    let mut params: Vec<String> = Vec::new();
    let mut pro: Vec<String> = Vec::new();
    let bi = &st.builtin_inputs;
    let map: [(&str, &str, &str); 5] = [
        ("gl_GlobalInvocationID", "global_invocation_id", "vec3<u32>"),
        ("gl_LocalInvocationID", "local_invocation_id", "vec3<u32>"),
        ("gl_WorkGroupID", "workgroup_id", "vec3<u32>"),
        ("gl_NumWorkGroups", "num_workgroups", "vec3<u32>"),
        ("gl_LocalInvocationIndex", "local_invocation_index", "u32"),
    ];
    for (g, w, t) in map {
        if bi.contains(g) {
            params.push(format!("@builtin({w}) _w_{w}: {t}"));
            if !st.main_args.iter().any(|a| a == g) {
                pro.push(format!("  {g} = _w_{w};"));
            }
        }
    }
    let mut args: Vec<String> = Vec::new();
    for g in &st.main_args {
        let m = map.iter().find(|m| m.0 == g).ok_or_else(|| LinkError::new("Cannot read properties of undefined (reading '1')"))?;
        args.push(format!("_w_{}", m.1));
    }
    let [x, y, z] = size.unwrap_or(st.workgroup_size);
    // A workgroup larger than the device's is several of the device's: what the invocations are told is worked out from where they are.
    if let Some((real, many)) = virt {
        let [rx, ry, rz] = real;
        let (span, s) = (format!("vec3<u32>({}u, {}u, {}u)", rx * many[0], ry * many[1], rz * many[2]), format!("vec3<u32>({x}u, {y}u, {z}u)"));
        let m = format!("vec3<u32>({}u, {}u, {}u)", many[0], many[1], many[2]);
        let mut lets = vec![
            "  _wrli = _w_real_li;".to_string(),
            // (The device's invocation and workgroup counts, past what one dispatch of it can make: `_wvo` has the part this dispatch is.)
            format!("  let _w_real_at = _w_real_gid + _wvo[0].xyz * vec3<u32>({rx}u, {ry}u, {rz}u);"),
            format!("  let _w_workgroup_id = _w_real_at / {span};"),
            format!("  let _w_local_invocation_id = _w_real_at - _w_workgroup_id * {span};"),
            format!("  let _w_num_workgroups = _wvo[1].xyz / {m};"),
            format!("  let _w_global_invocation_id = _w_workgroup_id * {s} + _w_local_invocation_id;"),
            format!("  let _w_local_invocation_index = _w_local_invocation_id.z * {}u + _w_local_invocation_id.y * {x}u + _w_local_invocation_id.x;", x * y),
            "  _wgi = (_w_workgroup_id.z * _w_num_workgroups.y + _w_workgroup_id.y) * _w_num_workgroups.x + _w_workgroup_id.x;".to_string(),
        ];
        lets.extend(pro);
        let lgs = format!(
            "{}{}",
            if st.variable_group_size { format!("const _w_lgs = vec3<u32>({x}u, {y}u, {z}u);\n") } else { String::new() },
            if st.builtin_inputs.contains("_w_wginv") { format!("const _w_wginv = {}u;\n", crate::jsnum::fmt((x as f64) * (y as f64) * (z as f64))) } else { String::new() }
        );
        return Ok(format!(
            "{lgs}@compute @workgroup_size({rx}, {ry}, {rz})\nfn main(@builtin(global_invocation_id) _w_real_gid: vec3<u32>, @builtin(local_invocation_index) _w_real_li: u32) {{\n{}\n  {}({});\n}}",
            lets.join("\n"),
            st.main_fn,
            args.join(", ")
        ));
    }
    if shared_index {
        for (w, t) in [("workgroup_id", "vec3<u32>"), ("num_workgroups", "vec3<u32>")] {
            if !params.iter().any(|p| p.contains(&format!("@builtin({w})"))) {
                params.push(format!("@builtin({w}) _w_{w}: {t}"));
            }
        }
        pro.insert(0, "  _wgi = (_w_workgroup_id.z * _w_num_workgroups.y + _w_workgroup_id.y) * _w_num_workgroups.x + _w_workgroup_id.x;".to_string());
    }
    // gl_LocalGroupSizeARB of a variable-size shader.
    let lgs = format!(
        "{}{}",
        if st.variable_group_size { format!("const _w_lgs = vec3<u32>({x}u, {y}u, {z}u);\n") } else { String::new() },
        // gl_NumSubgroups (GL_KHR_shader_subgroup): the invocations of a work group.
        if st.builtin_inputs.contains("_w_wginv") { format!("const _w_wginv = {}u;\n", crate::jsnum::fmt((x as f64) * (y as f64) * (z as f64))) } else { String::new() }
    );
    Ok(format!("{lgs}@compute @workgroup_size({x}, {y}, {z})\nfn main({}) {{\n{}\n  {}({});\n}}", params.join(", "), pro.join("\n"), st.main_fn, args.join(", ")))
}
