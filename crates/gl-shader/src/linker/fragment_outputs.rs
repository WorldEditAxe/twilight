//! Fragment entry: outputs, emulated fixed-function epilogue and the assembled entry point.
//! Ports the second half of `fragmentEntry` in `src/glsl/linker/fragment.ts`.
use super::fragment::{FragCtx, FSR_AT};
use super::gl_support::*;
use super::io::io_leaves;
use super::types::*;
use crate::jsnum;
use crate::types::{scalar_kind, wgsl_scalar, GType, ScalarKind};

fn alpha_acc(o: &FragOutputInfo) -> Option<String> {
    match &o.ty {
        GType::Vector(s, 4) if *s == ScalarKind::Float => Some(format!("{}.a", o.accessor)),
        GType::Array(..) => Some(format!("{}[0].a", o.accessor)),
        _ => None,
    }
}

fn zero_one(ws: &str) -> (&'static str, &'static str) {
    match ws {
        "f32" => ("0.0f", "1.0f"),
        "i32" => ("0i", "1i"),
        _ => ("0u", "1u"),
    }
}

/// Framebuffer-fetch assignment of `acc` (recursing into arrays of outputs).
fn fb_assign(pro: &mut Vec<String>, ff: &FbFetchOptions, si: &str, at: &str, ly: &str, acc: &str, ty: &GType, loc: i64) {
    if let GType::Array(of, n) = ty {
        for k in 0..*n {
            fb_assign(pro, ff, si, at, ly, &format!("{acc}[{k}]"), of, loc + k);
        }
        return;
    }
    let Some(col) = ff.colors.get(&loc) else { return };
    let v = format!("textureLoad(_w_fbf{loc}, {at}, {}{})", if col.layered { format!("{ly}, ") } else { String::new() }, if col.samples > 1 { si } else { "0" });
    let sk = scalar_kind(ty).unwrap_or(ScalarKind::Float);
    let t = match sk {
        ScalarKind::Int => "i32",
        ScalarKind::Uint => "u32",
        _ => "f32",
    };
    let n = if let GType::Vector(_, n) = ty { *n as usize } else { 1 };
    let sw = &"xyzw"[..n.min(4)];
    pro.push(format!("  {acc} = {};", if n == 1 { format!("{t}(({v}).x)") } else { format!("vec{n}<{t}>(({v}).{sw})") }));
}

/// A WGSL f32 literal of `x` (rounded to f32; `x` finite), in parentheses (it may be negative).
fn po_lit(x: f64) -> String {
    let v = jsnum::fround(if x.is_finite() { x } else { 0.0 });
    let v = if v.is_finite() { v } else if v > 0.0 { 3.4e38 } else { -3.4e38 };
    format!("({}f)", jsnum::fmt(v))
}

/// The statements applying the polygon offset `po` in the fragment stage (GL 4.6 14.6.5): the window depth `out`
/// becomes `clamp(z + o, 0, 1)`, `z` being the rasterized window depth `z` (after clipping). `o = m * factor + r *
/// units`, clamped by the offset clamp; `m = max(|dz/dx|, |dz/dy|)` from the derivatives of the window depth (exact for
/// the plane of a polygon), `r` the fixed-point format's or, for a floating-point depth buffer, `2^(e - 23)` with `e`
/// the exponent of the fragment's depth. Run first in the entry point (uniform control flow, for the derivatives).
pub fn polygon_offset_stmts(z: &str, out: &str, po: &PolygonOffsetEmu) -> Vec<String> {
    polygon_offset_stmts_ex(&PoStmts { z: z.to_string(), xy: None, out: out.to_string(), slope: None, sample: None, range: po.range, lo: None, hi: None }, po)
}

/// Where [`polygon_offset_stmts_ex`] reads and writes.
pub struct PoStmts {
    /// The window depth (gl_FragCoord.z of the fragment, before the offset).
    pub z: String,
    /// The window position the depth is at (`.xy` of the position input): needed for `PolygonOffsetEmu::per_sample`.
    pub xy: Option<String>,
    /// Where the offset depth goes.
    pub out: String,
    /// The flat input with the source polygon's slope (`PolygonOffsetEmu::slope`); `None`: the slope part is left out
    /// for such a polygon.
    pub slope: Option<String>,
    /// The sample index input (`PolygonOffsetEmu::per_sample`).
    pub sample: Option<String>,
    /// The depth range the statements apply first (see `PolygonOffsetEmu::range`).
    pub range: Option<(f64, f64)>,
    /// The bounds the result is clamped to: [0, 1] by default (GL_DEPTH_CLAMP emulated: the depth range, which also
    /// holds GL's [0, 1] clamp).
    pub lo: Option<f64>,
    pub hi: Option<f64>,
}

/// [`polygon_offset_stmts`] with the depth range mapping, the sample-rate depth, the slope input and the clamp bounds
/// of `io`.
pub fn polygon_offset_stmts_ex(io: &PoStmts, po: &PolygonOffsetEmu) -> Vec<String> {
    polygon_offset_stmts_with(io, po, false)
}

/// Draw header words of the fragment-stage polygon offset of a module made with `header` (see [`polygon_offset_stmts_with`]),
/// written by gl-core's `make_header` (f32 bits): the factor (`_w_hdr.f.z`), the constant (`h.z`: `fround(r * units)` for a
/// fixed-point format, the units for a floating-point one) and the offset clamp (`h.w`, 0: none).
pub const PO_HEADER_FACTOR_WORD: usize = 22;
pub const PO_HEADER_CONSTANT_WORD: usize = 30;
pub const PO_HEADER_CLAMP_WORD: usize = 31;

/// [`polygon_offset_stmts_ex`]; `header`: the factor, the constant part and the clamp are read from the draw header (see
/// [`PO_HEADER_FACTOR_WORD`]) instead of being literals, so that one module serves every value (the module's key keeps only
/// the representation of `r`, the slope input, the depth range and the per-sample depth). The arithmetic is the literal
/// form's: `_wpm * factor` (0 for factor 0: the literal form leaves the term out), plus the constant (0 for units 0), clamped
/// by the sign of the clamp, all in f32 with the same roundings (the header holds the literals' f32 values).
pub fn polygon_offset_stmts_with(io: &PoStmts, po: &PolygonOffsetEmu, header: bool) -> Vec<String> {
    let z = &io.z;
    let mut terms: Vec<String> = Vec::new();
    let mut s = vec![match io.range {
        // The depth range applied here: the viewport took [0, 1] (see `PolygonOffsetEmu::range`).
        Some((n, f)) => format!("  let _wpb = {} + {} * {z};", po_lit(n), po_lit(f - n)),
        None => format!("  let _wpb = {z};"),
    }];
    let factor = (header || (po.factor != 0.0 && po.factor.is_finite())) && (!po.slope || io.slope.is_some());
    let per_sample = po.per_sample && io.sample.is_some() && io.xy.is_some();
    let derivs = (factor && !po.slope) || per_sample;
    if derivs {
        s.push("  let _wpdx = dpdxFine(_wpb);".to_string());
        s.push("  let _wpdy = dpdyFine(_wpb);".to_string());
    }
    match (per_sample, io.sample.as_deref(), io.xy.as_deref()) {
        (true, Some(si), Some(xy)) => {
            // The depth of the sample (its standard 4x location), along the plane: every sample keeps its own depth.
            s.push(format!(
                "  let _wpsp = floor({xy}) + array<vec2<f32>, 4>(vec2<f32>(0.375f, 0.125f), vec2<f32>(0.875f, 0.375f), vec2<f32>(0.125f, 0.625f), vec2<f32>(0.625f, 0.875f))[{si} & 3u] - {xy};"
            ));
            s.push("  let _wpz = _wpb + _wpdx * _wpsp.x + _wpdy * _wpsp.y;".to_string());
        }
        _ => s.push("  let _wpz = _wpb;".to_string()),
    }
    if factor {
        match (po.slope, io.slope.as_deref()) {
            (true, Some(m)) => s.push(format!("  let _wpm = {m};")),
            _ => s.push("  let _wpm = max(abs(_wpdx), abs(_wpdy));".to_string()),
        }
        terms.push(if header { "select(0.0f, _wpm * _u._w_hdr.f.z, _u._w_hdr.f.z != 0.0f)".to_string() } else { format!("_wpm * {}", po_lit(po.factor)) });
    }
    if header {
        terms.push(match po.r {
            Some(_) => "_u._w_hdr.h.z".to_string(),
            None => "ldexp(1.0f, frexp(max(abs(_wpz), 1.17549435e-38f)).exp - 24i) * _u._w_hdr.h.z".to_string(),
        });
    } else if po.units != 0.0 && po.units.is_finite() {
        match po.r {
            Some(r) => terms.push(po_lit(r * po.units)),
            None => terms.push(format!("ldexp(1.0f, frexp(max(abs(_wpz), 1.17549435e-38f)).exp - 24i) * {}", po_lit(po.units))),
        }
    }
    if terms.is_empty() {
        terms.push("0.0f".to_string());
    }
    s.push(format!("  var _wpo = {};", terms.join(" + ")));
    if header {
        s.push("  let _wpk = _u._w_hdr.h.w;".to_string());
        s.push("  if (_wpk > 0.0f) { _wpo = min(_wpo, _wpk); } else if (_wpk < 0.0f) { _wpo = max(_wpo, _wpk); }".to_string());
    } else if po.clamp > 0.0 && po.clamp.is_finite() {
        s.push(format!("  _wpo = min(_wpo, {});", po_lit(po.clamp)));
    } else if po.clamp < 0.0 && po.clamp.is_finite() {
        s.push(format!("  _wpo = max(_wpo, {});", po_lit(po.clamp)));
    }
    // Fragment depths are clamped to [0, 1] after the offset is added (whatever the depth buffer's representation).
    let lo = io.lo.map_or("0.0f".to_string(), po_lit);
    let hi = io.hi.map_or("1.0f".to_string(), po_lit);
    s.push(format!("  {} = clamp(_wpz + _wpo, {lo}, {hi});", io.out));
    vec![format!("  {{\n{}\n  }}", s.iter().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n"))]
}

/// The statement mapping the window depth `z` of a draw whose depth range the viewport does not apply (header flag
/// `HDR_FLAG_DEPTH_RANGE_VIEWPORT` clear: a gl_FragDepth-writing draw with a depth range narrower than [0, 1]; the
/// window depth is then the [0, 1] one, clipped by WebGPU at GL's near / far planes) to the depth range into `out`:
/// `n + (f - n) * z` (reversed ranges included), plus the vertex-stage polygon offset constant (header e.y), clamped
/// to [0, 1] after the addition (GL 4.6 14.6.5).
pub fn depth_range_map(out: &str, z: &str) -> String {
    format!(
        "  if ((_u._w_hdr.a.w & {HDR_FLAG_DEPTH_RANGE_VIEWPORT}i) == 0i) {{ {out} = _u._w_hdr.b.x + (_u._w_hdr.b.y - _u._w_hdr.b.x) * {z}; if (_u._w_hdr.e.y != 0.0f) {{ {out} = clamp({out} + _u._w_hdr.e.y, 0.0f, 1.0f); }} }}"
    )
}

/// The fragment module of a draw without a fragment shader whose polygon offset the fragment stage applies: it only
/// writes the offset depth.
pub fn polygon_offset_depth_fragment(po: &PolygonOffsetEmu) -> String {
    polygon_offset_depth_fragment_ex(po, None, false, None)
}

/// [`polygon_offset_depth_fragment`] with the GL_DEPTH_CLAMP emulation `dc` (the depth restored before the offset, the
/// sum clamped to the depth range), as the marker stage of the early fragment tests emulation (`marker`: a constant
/// color written for every sample passing the tests, see `depth_clamp::marker_fragment`), and with the flat slope input
/// of polygons drawn as lines / points at location `slope` (`PolygonOffsetEmu::slope`). With
/// `PolygonOffsetEmu::per_sample` the stage runs per sample (it has no shader whose invocations could tell).
pub fn polygon_offset_depth_fragment_ex(po: &PolygonOffsetEmu, dc: Option<&DepthClampEmu>, marker: bool, slope: Option<u32>) -> String {
    let mut fields = vec!["  @builtin(position) _wfc: vec4<f32>,".to_string()];
    let slope = slope.filter(|_| po.slope);
    if let Some(l) = slope {
        fields.push(format!("  @location({l}) @interpolate(flat) _wpsl: f32,"));
    }
    if po.per_sample {
        fields.push("  @builtin(sample_index) _wpsi: u32,".to_string());
    }
    let mut body = vec!["  var _wi = _wi0;".to_string()];
    let mut io = PoStmts {
        z: "_wi._wfc.z".to_string(),
        xy: Some("_wi._wfc.xy".to_string()),
        out: "_wi._wfc.z".to_string(),
        slope: slope.map(|_| "_wi._wpsl".to_string()),
        sample: po.per_sample.then(|| "_wi._wpsi".to_string()),
        range: po.range,
        lo: None,
        hi: None,
    };
    if let Some(dc) = dc {
        body.push(super::depth_clamp::restore_unclamped_stmt("_wi._wfc.z", dc));
        io.range = None;
        (io.lo, io.hi) = (Some(dc.lo), Some(dc.hi.max(dc.lo)));
    }
    body.extend(polygon_offset_stmts_ex(&io, po));
    let wgsl = if marker {
        format!(
            "struct _wPOIn {{\n{}\n}}\nstruct _wMarkerOut {{ @location(0) c: vec4<f32>, @builtin(frag_depth) d: f32 }}\n@fragment\nfn main(_wi0: _wPOIn) -> _wMarkerOut {{\n{}\n  return _wMarkerOut(vec4<f32>(1.0f), _wi._wfc.z);\n}}",
            fields.join("\n"),
            body.join("\n")
        )
    } else {
        format!(
            "struct _wPOIn {{\n{}\n}}\n@fragment\nfn main(_wi0: _wPOIn) -> @builtin(frag_depth) f32 {{\n{}\n  return _wi._wfc.z;\n}}",
            fields.join("\n"),
            body.join("\n")
        )
    };
    crate::tag_wgsl!(
        "fragment stage of a polygon-offset draw without a fragment shader (or of the marker pass of the early fragment tests emulation) whose \
         offset WebGPU's depth bias cannot represent exactly: it only writes the window depth plus the offset, clamped to [0, 1] (to the depth \
         range with the GL_DEPTH_CLAMP emulation).",
        wgsl
    )
}

pub(super) fn fragment_outputs(mut c: FragCtx) -> super::gl_support::LResult<String> {
    let layout = c.layout;
    let st = c.st;
    let opts = c.opts;
    let bi = &st.builtin_inputs;
    let emu_s = c.emu_s;
    let fsr = c.fsr;
    // Polygon offset applied here: `_wi` becomes a copy of the inputs with the offset window depth (with the GL_DEPTH_CLAMP
    // emulation: of the restored one, the sum clamped to the depth range; an empty range keeps its one depth). With
    // layout(early_fragment_tests) the offset depth is written too: gl_FragDepth has no effect there, and a stage
    // without side effects cannot tell the late tests of that depth from GL's early ones (the early tests emulation
    // takes the others, testing `_wi._wfc.z`, the offset depth).
    let po = opts.polygon_offset.filter(|_| !opts.no_depth_output && !opts.depth_clamp.is_some_and(|d| d.hi <= d.lo));
    // The depth range is mapped here (see the gl_FragDepth outputs below).
    let mut map_range = false;
    let mut out_fields: Vec<String> = Vec::new();
    let mut epi: Vec<String> = Vec::new();
    let mut float_outs: Vec<String> = Vec::new();
    // Dual-source blending: both location 0 outputs carry @blend_src (WGSL requires it on every member then).
    let dual_source = !opts.dual_emulated && layout.frag_outputs.iter().any(|o| o.index != 0);
    let dual_location = if opts.dual_emulated { dual_output_location(&layout.frag_outputs) } else { None };
    for o0 in &layout.frag_outputs {
        if o0.name.starts_with("gl_FragData") && !st.builtin_outputs.contains("gl_FragData") {
            continue;
        }
        let list: Vec<FragOutputInfo> = if o0.broadcast { (0..8).map(|i| FragOutputInfo { location: i, ..o0.clone() }).collect() } else { vec![o0.clone()] };
        for o in &list {
            for leaf in io_leaves(&o.ty, &o.accessor) {
                let loc = o.location + leaf.loc;
                // Output arrays span several locations: each element is written only to an active color target.
                if opts.color_targets.as_ref().is_some_and(|t| !t.contains(&loc)) {
                    continue;
                }
                if opts.coverage_output == Some(loc) || opts.count_output == Some(loc) {
                    continue;
                }
                let s = scalar_kind(&leaf.ty).ok_or_else(|| super::io::LinkError::new("no scalar kind"))?;
                let ws0 = wgsl_scalar(s);
                let ws = match opts.output_cast.as_ref().and_then(|m| m.get(&loc)) {
                    Some(OutputCast::I32) => "i32",
                    Some(OutputCast::U32) => "u32",
                    None => ws0,
                };
                let n = if let GType::Vector(_, n) = &leaf.ty { *n } else { 1 };
                // Dual-source blending: index 1 of location 0 is a second field (@blend_src(1)).
                let f = format!("_wo{loc}{}", if o.index != 0 { format!("i{}", o.index) } else { String::new() });
                let blend = if dual_source && loc == 0 { format!(" @blend_src({})", o.index) } else { String::new() };
                let at = if o.index != 0 { dual_location.unwrap_or(loc) } else { loc };
                out_fields.push(format!("  @location({at}){blend} {f}: vec4<{ws}>,"));
                let (zero, one) = zero_one(ws);
                let acc = if ws != ws0 {
                    if n == 1 { format!("{ws}({})", leaf.acc) } else { format!("vec{n}<{ws}>({})", leaf.acc) }
                } else {
                    leaf.acc.clone()
                };
                let pad = match n {
                    4 => acc,
                    1 => format!("vec4<{ws}>({acc}, {zero}, {zero}, {one})"),
                    2 => format!("vec4<{ws}>({acc}, {zero}, {one})"),
                    _ => format!("vec4<{ws}>({acc}, {one})"),
                };
                epi.push(format!("  _wo.{f} = {pad};"));
                if ws == "f32" {
                    float_outs.push(f);
                }
            }
        }
    }
    let has_fd = st.builtin_outputs.contains("gl_FragData");
    // Compatibility alpha test (glAlphaFunc), on the alpha of color 0; the reference value is header d.w.
    if let Some(at) = opts.alpha_test.filter(|a| *a != GL_ALWAYS) {
        let o = layout.frag_outputs.iter().find(|x| x.location == 0 && x.index == 0 && (x.name != "gl_FragData[0]" || has_fd));
        let acc = match o {
            Some(o) => alpha_acc(o).unwrap_or_else(|| "1.0f".to_string()),
            None => "1.0f".to_string(),
        };
        let op = match at {
            GL_LESS => "<",
            GL_LEQUAL => "<=",
            GL_EQUAL => "==",
            GL_GEQUAL => ">=",
            GL_GREATER => ">",
            GL_NOTEQUAL => "!=",
            _ => "undefined",
        };
        // GL 4.6 compatibility 17.3.2: the reference is converted to the representation of the fragment's alpha. A
        // fixed-point draw buffer 0 (or none: at least 8 bits): both are converted to fixed point (equations 2.3 / 2.4,
        // the alpha clamped and rounded to the nearest integer). A floating-point one: compared as floats, the alpha
        // clamped only by fragment color clamping.
        let cond = if at == GL_NEVER {
            "false".to_string()
        } else if let Some((bits, signed)) = opts.alpha_test_fixed {
            let bits = bits.clamp(1, 24);
            let (m, lo) = if signed { ((1u64 << (bits.max(2) - 1)) - 1, "-1.0f") } else { ((1u64 << bits) - 1, "0.0f") };
            format!("(round(clamp({acc}, {lo}, 1.0f) * {m}.0f) {op} round(_u._w_hdr.d.w * {m}.0f))")
        } else if opts.clamp_fragment_color {
            format!("(clamp({acc}, 0.0f, 1.0f) {op} _u._w_hdr.d.w)")
        } else {
            format!("({acc} {op} _u._w_hdr.d.w)")
        };
        epi.insert(0, format!("  if (!{cond}) {{ discard; }}"));
    }
    if let Some(co) = opts.coverage_output {
        out_fields.push(format!("  @location({co}) _wcov: vec4<f32>,"));
        epi.push("  _wo._wcov = vec4<f32>(1.0f);".to_string());
    }
    if let Some(co) = opts.count_output.filter(|c| opts.coverage_output != Some(*c)) {
        out_fields.push(format!("  @location({co}) _wcnt: vec4<f32>,"));
        epi.push("  _wo._wcnt = vec4<f32>(1.0f);".to_string());
    }
    // GL_DEPTH_CLAMP emulation: the depth that is tested and stored is the restored, clamped rasterized one (see
    // depth_clamp.rs), which the hardware cannot supply (it has the compressed one).
    let clamp_depth = opts.depth_clamp.is_some_and(|d| d.write) && !opts.no_depth_output;
    if st.writes_frag_depth {
        // GL clamps gl_FragDepth to [0, 1], WebGPU frag_depth to the viewport's depth range: with a depth range
        // narrower than [0, 1] the draw takes viewport depths [0, 1] (header flag HDR_FLAG_DEPTH_RANGE_VIEWPORT clear,
        // gl-core `depth_range_viewport`) and the vertex stage leaves the clip depth unmapped (`clip_epilogue`), so that
        // WebGPU clips against GL's near / far planes exactly and the window depth is the [0, 1] one. The depth range
        // is applied here (`depth_range_map`, first in the entry point): gl_FragCoord.z and the default gl_FragDepth
        // are the depth-range value, the vertex-stage polygon offset constant (header e.y) is added to it.
        if !st.early_fragment_tests && opts.depth_clamp.is_none() {
            map_range = true;
        }
        c.pro.push("  gl_FragDepth = _wi._wfc.z;".to_string());
        // layout(early_fragment_tests): the depth tested and written is the rasterized one (GL 4.6 §14.9: gl_FragDepth
        // writes have no effect).
        if !st.early_fragment_tests && !opts.no_depth_output {
            out_fields.push("  @builtin(frag_depth) _wfd: f32,".to_string());
            epi.push("  _wo._wfd = gl_FragDepth;".to_string());
        } else if clamp_depth || po.is_some() {
            out_fields.push("  @builtin(frag_depth) _wfd: f32,".to_string());
            epi.push("  _wo._wfd = _wi._wfc.z;".to_string());
        }
    } else if clamp_depth || po.is_some() {
        out_fields.push("  @builtin(frag_depth) _wfd: f32,".to_string());
        epi.push("  _wo._wfd = _wi._wfc.z;".to_string());
    }
    if let Some(bp) = opts.bindless_pass {
        if super::stage_module_helpers::has_word(&st.body, "_w_blhit") {
            epi.insert(0, if bp != 0 { "  if (_w_blmiss || !_w_blhit) { discard; }".to_string() } else { "  if (_w_blmiss) { discard; }".to_string() });
        }
    }
    for r in ["gl_FragStencilRefARB", "gl_FragStencilRefAMD"] {
        if st.builtin_outputs.contains(r) && opts.stencil_export_bit.unwrap_or(-1) >= 0 {
            epi.push(format!("  if ((({r} >> {}u) & 1i) == 0i) {{ discard; }}", opts.stencil_export_bit.unwrap_or(0)));
        }
    }
    if st.builtin_outputs.contains("gl_SampleMask") {
        c.pro.push("  gl_SampleMask[0] = -1i;".to_string());
        if emu_s.is_some() {
            epi.push("  var _wsmk = bitcast<u32>(gl_SampleMask[0]);".to_string());
        } else if !opts.single_sample {
            out_fields.push("  @builtin(sample_mask) _wsm: u32,".to_string());
            // Single-sampled framebuffers skip the multisample fragment operations: gl_SampleMask has no effect.
            epi.push("  _wo._wsm = select(0xffffffffu, bitcast<u32>(gl_SampleMask[0]), _u._w_hdr.d.x > 1.0f);".to_string());
        }
    } else if emu_s.is_some() {
        epi.push("  var _wsmk = 0xffffffffu;".to_string());
    }
    // GL_SAMPLE_ALPHA_TO_COVERAGE computed in the shader (needed when alpha-to-one replaces the alpha
    // the fixed-function alpha-to-coverage would read): n = round(alpha * samples) samples covered.
    let a2c = opts.alpha_to_coverage_samples;
    // Alpha of fragment color 0 (also without a color target 0).
    let out0 = layout.frag_outputs.iter().find(|x| x.location == 0 && x.index == 0 && scalar_kind(&x.ty) == Some(ScalarKind::Float) && (x.name != "gl_FragData[0]" || has_fd));
    let a2c_alpha: Option<String> = if float_outs.iter().any(|f| f == "_wo0") {
        Some("_wo._wo0.a".to_string())
    } else {
        match out0 {
            Some(o) => match &o.ty {
                GType::Vector(_, 4) => Some(format!("{}.a", o.accessor)),
                GType::Array(..) => Some(format!("{}[0].a", o.accessor)),
                _ => None,
            },
            None => None,
        }
    };
    if a2c > 1 {
        if let Some(alpha) = &a2c_alpha {
            let m = if emu_s.is_some() { "_wsmk" } else { "_wo._wsm" };
            if emu_s.is_none() && !out_fields.iter().any(|f| f.contains("_wsm:")) {
                out_fields.push("  @builtin(sample_mask) _wsm: u32,".to_string());
                epi.push("  _wo._wsm = 0xffffffffu;".to_string());
            }
            if opts.alpha_to_coverage_dither {
                epi.push("  let _wa2cd = (array<f32, 16>(0.0f, 8.0f, 2.0f, 10.0f, 12.0f, 4.0f, 14.0f, 6.0f, 3.0f, 11.0f, 1.0f, 9.0f, 15.0f, 7.0f, 13.0f, 5.0f)[(u32(_wi._wfc.y) & 3u) * 4u + (u32(_wi._wfc.x) & 3u)] + 0.5f) / 16.0f;".to_string());
                epi.push(format!("  let _wa2cn = u32(floor(clamp({alpha}, 0.0f, 1.0f) * {a2c}.0f + _wa2cd));"));
            } else {
                epi.push(format!("  let _wa2cn = u32(round(clamp({alpha}, 0.0f, 1.0f) * {a2c}.0f));"));
            }
            epi.push(format!("  {m} = {m} & select((1u << _wa2cn) - 1u, 0xffffffffu, _wa2cn >= 32u);"));
        }
    }
    // Multisample point discs (native 4x): the samples inside the disc (WebGPU standard 4x positions).
    if c.point_disc_mask {
        if !out_fields.iter().any(|f| f.contains("_wsm:")) {
            out_fields.push("  @builtin(sample_mask) _wsm: u32,".to_string());
            epi.push("  _wo._wsm = 0xffffffffu;".to_string());
        }
        epi.push("  { var _wdm = 0u; let _wdp = array<vec2<f32>, 4>(vec2<f32>(-0.125f, -0.375f), vec2<f32>(0.375f, -0.125f), vec2<f32>(-0.375f, 0.125f), vec2<f32>(0.125f, 0.375f));".to_string());
        epi.push("    for (var k = 0u; k < 4u; k++) { if (length(_wi._wpsm.xy + _wdp[k]) <= _wi._wpsm.z) { _wdm |= 1u << k; } }".to_string());
        epi.push("    if (_wdm == 0u) { discard; }".to_string());
        epi.push("    _wo._wsm = _wo._wsm & _wdm; }".to_string());
    }
    // Early tests through the marker (natively multisampled): samples failing them are not written.
    if c.marker_mask {
        if !out_fields.iter().any(|f| f.contains("_wsm:")) {
            out_fields.push("  @builtin(sample_mask) _wsm: u32,".to_string());
            epi.push("  _wo._wsm = 0xffffffffu;".to_string());
        }
        epi.push("  _wo._wsm = _wo._wsm & _wpdm;".to_string());
    }
    // Emulated multisampling: a coverage mask without this draw's sample drops the fragment.
    if let Some(e) = emu_s {
        epi.push(format!("  if (((_wsmk >> {}u) & 1u) == 0u) {{ discard; }}", e.index));
    }
    // Smoothing: the coverage multiplies the fragment alpha (no fragment without coverage).
    if let Some(cov) = &c.coverage {
        epi.push(format!("  if ({cov} <= 0.0f) {{ discard; }}"));
        for f in &float_outs {
            epi.push(format!("  _wo.{f}.a = _wo.{f}.a * {cov};"));
        }
    }
    if opts.clamp_fragment_color {
        for f in &float_outs {
            epi.push(format!("  _wo.{f} = clamp(_wo.{f}, vec4<f32>(0.0f), vec4<f32>(1.0f));"));
        }
    }
    if let Some(nc) = &opts.norm_clamp {
        for (loc, lo) in nc {
            let f = format!("_wo{loc}");
            if float_outs.contains(&f) {
                epi.push(format!("  _wo.{f} = clamp(_wo.{f}, vec4<f32>({}f), vec4<f32>(1.0f));", jsnum::to_fixed(*lo, 1)));
            }
        }
    }
    // GL_SAMPLE_ALPHA_TO_ONE: alpha of every floating-point / normalized color output becomes 1.
    if opts.alpha_to_one_samples > 1 {
        for f in &float_outs {
            epi.push(format!("  _wo.{f}.a = 1.0f;"));
        }
    }
    if let Some(of) = &opts.output_factors {
        for (loc, x) in of {
            let f = format!("_wo{loc}");
            if !float_outs.contains(&f) {
                continue;
            }
            let lit = |v: f64| -> String {
                let n = if v.is_finite() {
                    jsnum::fround(v)
                } else if v > 0.0 {
                    3.4e38
                } else {
                    -3.4e38
                };
                format!("{}f", jsnum::fmt(n))
            };
            let rgb = if x.lo.is_finite() {
                format!("clamp(_wo.{f}.rgb, vec3<f32>({}), vec3<f32>({}))", lit(x.lo), lit(x.hi))
            } else {
                format!("_wo.{f}.rgb")
            };
            epi.push(format!("  _wo.{f} = vec4<f32>({rgb} * vec3<f32>({}), _wo.{f}.a);", x.f.iter().map(|v| lit(*v)).collect::<Vec<_>>().join(", ")));
        }
    }
    if bi.contains("gl_ShadingRateEXT") {
        c.pro.push(if fsr.is_some() { "  gl_ShadingRateEXT = i32((_wsr.x << 2u) | _wsr.y);".to_string() } else { "  gl_ShadingRateEXT = 0i;".to_string() });
    }
    let fsr_at = c.pro.iter().position(|p| p == FSR_AT);
    if let Some(fsr) = fsr {
        // Rates as (log2 width, log2 height): draw call, primitive (provoking vertex) and attachment rates, combined
        // and clamped to the supported rates (every rate up to 4x4: a component-wise clamp to 2).
        let comb = |a: &str, b: &str, op: i64| -> String {
            match op {
                0 => a.to_string(),
                1 => b.to_string(),
                2 => format!("min({a}, {b})"),
                3 => format!("max({a}, {b})"),
                _ => format!("({a} + {b})"),
            }
        };
        let unpack = |v: &str| format!("min(vec2<u32>(({v} >> 2u) & 3u, {v} & 3u), vec2<u32>(2u))");
        let att = match fsr.attachment {
            Some((w, h)) => format!("textureLoad(_wsrt, vec2<i32>(_wi._wfc.xy) / vec2<i32>({w}i, {h}i), 0i, 0i).x"),
            None => "0u".to_string(),
        };
        let repl = vec![
            format!("  let _wsr0 = vec2<u32>({}u, {}u);", fsr.rate >> 2, fsr.rate & 3),
            format!("  let _wsrp = {};", c.ps_expr),
            format!("  let _wsr1 = {};", unpack("_wsrp")),
            format!("  let _wsra = {att};"),
            format!("  let _wsr2 = {};", unpack("_wsra")),
            format!("  let _wsrc = min({}, vec2<u32>(2u));", comb("_wsr0", "_wsr1", fsr.ops[0])),
            format!("  let _wsr = min({}, vec2<u32>(2u));", comb("_wsrc", "_wsr2", fsr.ops[1])),
            "  let _wsz = vec2<f32>(vec2<u32>(1u) << _wsr);".to_string(),
            "  let _wfro = (floor(_wi._wfc.xy / _wsz) + vec2<f32>(0.5f)) * _wsz - _wi._wfc.xy;".to_string(),
        ];
        if let Some(i) = fsr_at {
            c.pro.splice(i..i + 1, repl);
        }
    } else if let Some(i) = fsr_at {
        c.pro.remove(i);
    }
    // Framebuffer fetch: `inout` outputs and the gl_LastFrag* built-ins start with the framebuffer's value of the
    // fragment's sample (sample-rate shading on multisampled targets), read from the draw's snapshots.
    if let (Some(ff), Some(sf)) = (&opts.fb_fetch, &st.fb_fetch) {
        let mut si = "0".to_string();
        if ff.colors.values().map(|c| c.samples).chain([ff.depth.unwrap_or(1), ff.stencil.unwrap_or(1)]).any(|n| n > 1) {
            if !c.in_fields.iter().any(|x| x.contains("_wsi:")) {
                c.in_fields.push("  @builtin(sample_index) _wsi: u32,".to_string());
            }
            si = "i32(_wi._wsi)".to_string();
        }
        let at = "vec2<i32>(_wi._wfc.xy)";
        // Layered framebuffers: the layer the pass renders (draw header, see the gl_Layer input).
        let ly = "(select(0i, bitcast<i32>(_u._w_hdr.d.y), (_u._w_hdr.a.w & (1i << 16u)) != 0i))";
        for o in &layout.frag_outputs {
            if o.fetch && o.index == 0 {
                fb_assign(&mut c.pro, ff, &si, at, ly, &o.accessor, &o.ty, o.location);
            }
        }
        if sf.last_frag_data {
            for k in 0..8 {
                fb_assign(&mut c.pro, ff, &si, at, ly, &format!("gl_LastFragData[{k}]"), &GType::Vector(ScalarKind::Float, 4), k);
            }
        }
        let dl = if ff.layered { format!("{ly}, ") } else { String::new() };
        if let (true, Some(d)) = (sf.depth, ff.depth.filter(|d| *d != 0)) {
            c.pro.push(format!("  gl_LastFragDepthARM = textureLoad(_w_fbfd, {at}, {dl}{}).x;", if d > 1 { &si } else { "0" }));
        }
        if let (true, Some(s)) = (sf.stencil, ff.stencil.filter(|s| *s != 0)) {
            c.pro.push(format!("  gl_LastFragStencilARM = i32(textureLoad(_w_fbfs, {at}, {dl}{}).x);", if s > 1 { &si } else { "0" }));
        }
    }
    if let Some(ff) = &opts.fb_fetch {
        if let (true, Some(depth)) = (ff.depth_bounds, ff.depth.filter(|d| *d != 0)) {
            let mut si = "0".to_string();
            if depth > 1 {
                if !c.in_fields.iter().any(|x| x.contains("_wsi:")) {
                    c.in_fields.push("  @builtin(sample_index) _wsi: u32,".to_string());
                }
                si = "i32(_wi._wsi)".to_string();
            }
            let dl = if ff.layered { "(select(0i, bitcast<i32>(_u._w_hdr.d.y), (_u._w_hdr.a.w & (1i << 16u)) != 0i)), " } else { "" };
            c.pro.push(format!("  {{ let _wdb = textureLoad(_w_fbfd, vec2<i32>(_wi._wfc.xy), {dl}{si}).x; if (_wdb < _u._w_hdr.f.x || _wdb > _u._w_hdr.f.y) {{ discard; }} }}"));
        }
    }
    // Per-draw records of the default block: the record the vertex stage read (see `DrawRecords`).
    if let Some(n) = opts.fragment_mark {
        let at = format!("@location({n})");
        for f in out_fields.iter().filter(|f| f.contains(&at)).cloned().collect::<Vec<_>>() {
            if let Some(name) = f.split(':').next().and_then(|x| x.rsplit(' ').next()) {
                let name = format!("_wo.{name}");
                epi.retain(|l| !l.contains(&name));
            }
        }
        out_fields.retain(|f| !f.contains(&at));
        out_fields.push(format!("  {at} _wmk: vec4<f32>,"));
        epi.push("  _wo._wmk = vec4<f32>(1.0f);".to_string());
    }
    if c.late_discard {
        epi.insert(0, "  if (_wpdm == 0u) { discard; }".to_string());
    }
    let record_loc = opts.draw_records.and_then(|r| r.location);
    if let Some(l) = record_loc {
        c.in_fields.push(format!("  @location({l}) @interpolate(flat) _wrecv: u32,"));
    }
    // (The fragment-stage polygon offset and the depth range mapping read the window position.)
    if (po.is_some() || map_range) && !c.in_fields.iter().any(|f| f.contains(" _wfc:")) {
        c.in_fields.push("  @builtin(position) _wfc: vec4<f32>,".to_string());
    }
    // The fragment-stage polygon offset's inputs: the source polygon's slope (polygons drawn as lines / points), the sample
    // index (per-sample depths of a natively multisampled draw: the stage already runs per sample, see gl-core
    // `polygon_offset_fragment`).
    let mut po_slope: Option<String> = None;
    let mut po_sample: Option<String> = None;
    if let Some(po) = &po {
        if let (true, Some(l)) = (po.slope, opts.extras.as_ref().and_then(|x| x.polygon_slope)) {
            c.in_fields.push(format!("  @location({l}) @interpolate(flat) _wpsl: f32,"));
            po_slope = Some("_wi._wpsl".to_string());
        }
        if po.per_sample && !opts.single_sample && opts.ms_emu_sample.is_none() {
            let existing = c.in_fields.iter().find(|f| f.contains("@builtin(sample_index)")).and_then(|f| f.split(')').nth(1)).and_then(|r| r.split(':').next()).map(|n| n.trim().to_string());
            let name = match existing {
                Some(n) if !n.is_empty() => n,
                _ => {
                    c.in_fields.push("  @builtin(sample_index) _wpsi: u32,".to_string());
                    "_wpsi".to_string()
                }
            };
            po_sample = Some(format!("_wi.{name}"));
        }
    }
    let psr_decl = if st.inputs.iter().any(|v| v.borrow().accessor == "_wpsr") { "var<private> _wpsr: i32;\n" } else { "" };
    let in_decl = format!("{psr_decl}{}", if c.in_fields.is_empty() { String::new() } else { format!("struct _wFSIn {{\n{}\n}}\n", c.in_fields.join("\n")) });
    // GL_DEPTH_CLAMP emulation / fragment-stage polygon offset: the stage works on a copy of the inputs whose fragment
    // depth is the restored / offset one.
    let params = if c.in_fields.is_empty() {
        ""
    } else if po.is_some() || map_range {
        // (First of all: everything else reads the mapped, restored, offset depth.)
        let mut pre = vec!["  var _wi = _wi0;".to_string()];
        if map_range {
            pre.push(depth_range_map("_wi._wfc.z", "_wi0._wfc.z"));
        }
        if let Some(po) = &po {
            let mut io = PoStmts {
                z: "_wi._wfc.z".to_string(),
                xy: Some("_wi._wfc.xy".to_string()),
                out: "_wi._wfc.z".to_string(),
                slope: po_slope,
                sample: po_sample,
                // (gl_FragDepth writers map the range by the header, above.)
                range: po.range.filter(|_| !map_range),
                lo: None,
                hi: None,
            };
            if let Some(dc) = &opts.depth_clamp {
                pre.push(super::depth_clamp::restore_unclamped_stmt("_wi._wfc.z", dc));
                io.range = None;
                (io.lo, io.hi) = (Some(dc.lo), Some(dc.hi));
            }
            // (The values from the draw header: one module for every factor / units / clamp, see `stage_module`'s
            // `frag_header`.)
            pre.extend(polygon_offset_stmts_with(&io, po, true));
        }
        c.pro.splice(0..0, pre);
        "_wi0: _wFSIn"
    } else if let Some(dc) = &opts.depth_clamp {
        c.pro.insert(0, super::depth_clamp::restore_stmt("_wi._wfc.z", dc));
        c.pro.insert(0, "  var _wi = _wi0;".to_string());
        "_wi0: _wFSIn"
    } else {
        "_wi: _wFSIn"
    };
    if record_loc.is_some() {
        // (First of all, after the depth clamp's copy of the inputs: everything else may read the block.)
        let at = usize::from(opts.depth_clamp.is_some() || po.is_some() || map_range);
        c.pro.insert(at, "  _wrec = _wi._wrecv;".to_string());
    } else if opts.draw_records.is_some() {
        c.pro.insert(0, "  _wrec = 0u;".to_string());
    }
    if out_fields.is_empty() {
        let tail: Vec<&String> = epi.iter().filter(|l| !l.contains("_wo.")).collect();
        return Ok(format!(
            "{in_decl}@fragment\nfn main({params}) {{\n{}\n  {}();\n{}\n}}",
            c.pro.join("\n"),
            st.main_fn,
            tail.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n")
        ));
    }
    Ok(format!(
        "{in_decl}struct _wFSOut {{\n{}\n}}\n@fragment\nfn main({params}) -> _wFSOut {{\n{}\n  {}();\n  var _wo: _wFSOut;\n{}\n  return _wo;\n}}",
        out_fields.join("\n"),
        c.pro.join("\n"),
        st.main_fn,
        epi.join("\n")
    ))
}

/// The color location of the output with index 1 on a device without dual-source blending (see [`LinkOptions::dual_emulated`]): the highest
/// one no other output has, or `None` when no output has index 1.
pub fn dual_output_location(outputs: &[FragOutputInfo]) -> Option<i64> {
    if !outputs.iter().any(|o| o.index != 0) {
        return None;
    }
    (1..8i64).rev().find(|l| !outputs.iter().any(|o| o.index == 0 && o.location == *l))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn po(factor: f64, units: f64, r: Option<f64>, clamp: f64) -> PolygonOffsetEmu {
        PolygonOffsetEmu { factor, units, r, clamp, slope: false, range: None, per_sample: false }
    }

    #[test]
    fn polygon_offset_statements() {
        // Fixed point: m * factor + r * units, clamped to the offset clamp, then to [0, 1].
        let s = polygon_offset_stmts("z", "o", &po(2.0, 4.0, Some(0.5), 1.5)).join("\n");
        assert!(s.contains("let _wpb = z;") && s.contains("let _wpz = _wpb;"), "{s}");
        assert!(s.contains("let _wpdx = dpdxFine(_wpb);") && s.contains("let _wpm = max(abs(_wpdx), abs(_wpdy));"), "{s}");
        assert!(s.contains("var _wpo = _wpm * (2f) + (2f);"), "{s}");
        assert!(s.contains("_wpo = min(_wpo, (1.5f));"), "{s}");
        assert!(s.contains("o = clamp(_wpz + _wpo, 0.0f, 1.0f);"), "{s}");
        // Floating point, no slope (lines / points), negative clamp: r from the fragment's exponent.
        let s = polygon_offset_stmts("z", "o", &po(0.0, -1.0, None, -0.25)).join("\n");
        assert!(!s.contains("dpdx"), "{s}");
        assert!(s.contains("ldexp(1.0f, frexp(max(abs(_wpz), 1.17549435e-38f)).exp - 24i) * (-1f)"), "{s}");
        assert!(s.contains("_wpo = max(_wpo, (-0.25f));"), "{s}");
        let w = polygon_offset_depth_fragment(&po(1.0, 1.0, Some(2f64.powi(-23)), 0.0));
        assert!(crate::provenance::is_tagged(&w), "{w}");
        assert!(w.contains("-> @builtin(frag_depth) f32") && w.contains("_wi._wfc.z = clamp(_wpz + _wpo, 0.0f, 1.0f);") && w.contains("return _wi._wfc.z;"), "{w}");
    }

    #[test]
    fn polygon_offset_slope_range_and_samples() {
        // Polygons drawn as lines / points: m from the flat slope input, no derivatives; the depth range applied first.
        let p = PolygonOffsetEmu { slope: true, range: Some((0.25, 0.75)), ..po(2.0, 1.0, Some(0.5), 0.0) };
        let io = PoStmts { z: "z".into(), xy: None, out: "o".into(), slope: Some("m".into()), sample: None, range: p.range, lo: None, hi: None };
        let s = polygon_offset_stmts_ex(&io, &p).join("\n");
        assert!(s.contains("let _wpb = (0.25f) + (0.5f) * z;") && s.contains("let _wpm = m;") && !s.contains("dpdx"), "{s}");
        assert!(s.contains("o = clamp(_wpz + _wpo, 0.0f, 1.0f);"), "{s}");
        // Without the input the slope part is left out.
        let io = PoStmts { slope: None, ..io };
        let s = polygon_offset_stmts_ex(&io, &p).join("\n");
        assert!(!s.contains("_wpm") && s.contains("var _wpo = (0.5f);"), "{s}");
        // Per-sample depths of a natively multisampled draw; the depth clamp emulation's bounds.
        let p = PolygonOffsetEmu { per_sample: true, ..po(0.0, 1.0, Some(0.5), 0.0) };
        let io = PoStmts { z: "q.z".into(), xy: Some("q.xy".into()), out: "o".into(), slope: None, sample: Some("si".into()), range: None, lo: Some(0.25), hi: Some(0.5) };
        let s = polygon_offset_stmts_ex(&io, &p).join("\n");
        assert!(s.contains("[si & 3u] - q.xy;") && s.contains("let _wpz = _wpb + _wpdx * _wpsp.x + _wpdy * _wpsp.y;"), "{s}");
        assert!(s.contains("o = clamp(_wpz + _wpo, (0.25f), (0.5f));"), "{s}");
        let w = polygon_offset_depth_fragment_ex(&PolygonOffsetEmu { slope: true, per_sample: true, ..po(1.0, 0.0, None, 0.0) }, None, true, Some(3));
        assert!(w.contains("@location(3) @interpolate(flat) _wpsl: f32,") && w.contains("@builtin(sample_index) _wpsi: u32,") && w.contains("let _wpm = _wi._wpsl;"), "{w}");
        assert!(w.contains("return _wMarkerOut(vec4<f32>(1.0f), _wi._wfc.z);"), "{w}");
    }

    #[test]
    fn polygon_offset_values_from_the_header() {
        // Fixed point: the constant word, the factor selected (0: no term), the clamp by its sign; no literal of the values.
        let io = PoStmts { z: "z".into(), xy: None, out: "o".into(), slope: None, sample: None, range: None, lo: None, hi: None };
        let a = polygon_offset_stmts_with(&io, &po(2.0, 4.0, Some(0.5), 1.5), true).join("\n");
        let b = polygon_offset_stmts_with(&io, &po(0.0, -1.0, Some(0.5), -0.25), true).join("\n");
        assert_eq!(a, b);
        assert!(a.contains("var _wpo = select(0.0f, _wpm * _u._w_hdr.f.z, _u._w_hdr.f.z != 0.0f) + _u._w_hdr.h.z;"), "{a}");
        assert!(a.contains("let _wpk = _u._w_hdr.h.w;") && a.contains("dpdxFine") && !a.contains("(2f)") && !a.contains("(1.5f)"), "{a}");
        // Floating point: the units scaled by the depth's exponent.
        let f = polygon_offset_stmts_with(&io, &po(0.0, 3.0, None, 0.0), true).join("\n");
        assert!(f.contains("ldexp(1.0f, frexp(max(abs(_wpz), 1.17549435e-38f)).exp - 24i) * _u._w_hdr.h.z"), "{f}");
        // Lines / points without the slope input: no slope term, as the literal form.
        let p = PolygonOffsetEmu { slope: true, ..po(2.0, 1.0, Some(0.5), 0.0) };
        let s = polygon_offset_stmts_with(&io, &p, true).join("\n");
        assert!(!s.contains("_wpm") && s.contains("var _wpo = _u._w_hdr.h.z;"), "{s}");
        // The literal form is unchanged.
        assert_eq!(polygon_offset_stmts_ex(&io, &po(2.0, 4.0, Some(0.5), 1.5)), polygon_offset_stmts_with(&io, &po(2.0, 4.0, Some(0.5), 1.5), false));
    }

    #[test]
    fn depth_range_mapping() {
        let s = depth_range_map("a", "b");
        assert!(s.contains("if ((_u._w_hdr.a.w & 8i) == 0i) { a = _u._w_hdr.b.x + (_u._w_hdr.b.y - _u._w_hdr.b.x) * b;"), "{s}");
        assert!(s.contains("a = clamp(a + _u._w_hdr.e.y, 0.0f, 1.0f);"), "{s}");
    }
}
