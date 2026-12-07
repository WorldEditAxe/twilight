//! Fragment entry: the fragment stage entry point (inputs and built-ins; the outputs are in `fragment_outputs.rs`).
//! Ports `src/glsl/linker/fragment.ts`.
use std::sync::LazyLock;

use regex::Regex;

use super::fragment_outputs::fragment_outputs;
use super::gl_support::LResult as Result;
use super::io::{io_leaves, io_slots, LinkError};
use super::types::*;
use super::varyings::{packed_input_value, spilled_varyings};
use super::vertex::{interp, io_type};
use crate::jsnum;
use crate::translator::stage_types::{InterpolationKind, TranslatedStage};
use crate::types::{scalar_kind, wgsl_scalar, GType, ScalarKind};

/// The state `fragment_entry` threads through its sections (the local variables of the TS function).
pub(super) struct FragCtx<'a> {
    pub layout: &'a ProgramLayout,
    pub st: &'a TranslatedStage,
    pub opts: &'a ModuleOptions,
    pub in_fields: Vec<String>,
    pub pro: Vec<String>,
    pub fsr: Option<&'a FsrOptions>,
    pub ps_expr: String,
    pub need_sofs: bool,
    pub need_cofs: bool,
    pub coverage: Option<String>,
    pub point_disc_mask: bool,
    pub marker_mask: bool,
    /// `EarlyMarker::late`: the fragment without a marked sample is dropped after the shader.
    pub late_discard: bool,
    pub emu_s: Option<MsEmuSample>,
}

pub(super) const FSR_AT: &str = "@@fsr@@";

/// `${n}` of a possibly undefined JS number.
fn opt_str<T: std::fmt::Display>(v: Option<T>) -> String {
    match v {
        Some(v) => v.to_string(),
        None => "undefined".to_string(),
    }
}

/// `x >>> 0` of an integer-valued JS number.
pub(super) fn u32_of(x: i64) -> u32 {
    jsnum::to_uint32(x as f64)
}

/// `1 << n` of JS (32-bit, shift count mod 32).
pub(super) fn shl1(n: i64) -> i32 {
    1i32.wrapping_shl((n & 31) as u32)
}

static RE_NAME_FIELD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(_w\w+):").unwrap());

pub fn fragment_entry(layout: &ProgramLayout, st: &TranslatedStage, opts: &ModuleOptions) -> Result<String> {
    let bi = &st.builtin_inputs;
    let varyings = opts.varyings.as_ref().unwrap_or(&layout.varyings);
    let mut k = 0;
    let packed = varyings.packed.as_ref();
    // Natively multisampled draws: sample / centroid inputs are interpolated at the pixel center and moved to
    // the sample / centroid with their screen-space derivatives, exactly like interpolateAtSample /
    // interpolateAtCentroid (GL requires them to agree; WebGPU's own sample / centroid interpolation
    // would round differently).
    let native = opts.ms_emu_sample.is_none();
    // Emulated passes whose GL fragment shader runs per sample (sample shading, or sample-rate built-ins).
    let emu_per_sample = opts.ms_emu_sample.is_some_and(|e| e.per_sample) || bi.contains("gl_SampleID") || bi.contains("gl_SamplePosition");
    // EXT_fragment_shading_rate: a coarse fragment is shaded by one invocation per covered pixel, each seeing the
    // coarse fragment's inputs (moved from the pixel center to the coarse fragment center with their screen-space
    // derivatives), gl_FragCoord (its center) and gl_ShadingRateEXT. The rate is 1x1 for per-sample shading, depth or
    // sample mask outputs (FRAGMENT_SHADING_RATE_WITH_*_SUPPORTED_EXT are false), and gl_FragCoord without the
    // extension enabled (EXT_fragment_shading_rate §14.X.4).
    let per_sample_fs = opts.sample_shading
        || opts.ms_emu_sample.is_some_and(|e| e.per_sample)
        || bi.contains("gl_SampleID")
        || bi.contains("gl_SamplePosition")
        || st.inputs.iter().any(|v| v.borrow().sampling.as_deref() == Some("sample"));
    let fsr = match &opts.fsr {
        Some(f) if !per_sample_fs && !st.writes_frag_depth && !opts.depth_clamp.is_some_and(|d| d.write) && opts.polygon_offset.is_none() && !st.builtin_outputs.contains("gl_SampleMask") && !(bi.contains("gl_FragCoord") && !st.shading_rate_ext) => Some(f),
        _ => None,
    };
    let mut c = FragCtx {
        layout,
        st,
        opts,
        in_fields: Vec::new(),
        pro: Vec::new(),
        fsr,
        ps_expr: "0u".to_string(),
        need_sofs: false,
        need_cofs: false,
        coverage: None,
        point_disc_mask: false,
        marker_mask: false,
        late_discard: false,
        emu_s: opts.ms_emu_sample,
    };
    let coarse = |v: &str| -> String {
        if fsr.is_some() {
            format!("({v} + dpdx({v}) * _wfro.x + dpdy({v}) * _wfro.y)")
        } else {
            v.to_string()
        }
    };
    // Coarse float values come after the rate computation (FSR_AT), which reads the primitive rate (flat).
    let mut deferred: Vec<String> = Vec::new();
    let any_shadow = st.inputs.iter().any(|v| v.borrow().center_shadow.is_some());
    if let Some(packed) = packed {
        let default_extras = Default::default();
        let ex = opts.extras.as_ref().unwrap_or(&default_extras);
        for (i, l) in packed.locs.iter().enumerate() {
            let mut val: String;
            if !l.spilled {
                c.in_fields.push(format!("  @location({i}){} _wpk{i}: vec4<{}>,", l.interp, wgsl_scalar(pack_scalar(l.s))));
                val = format!("_wi._wpk{i}");
            } else {
                // Spilled: the values of the primitive's vertices (vertex records at _wspi.xyz), interpolated with the
                // barycentrics of the fragment (as hardware does: v0 + b1 (v1 - v0) + b2 (v2 - v0)).
                let empty = Vec::new();
                let words = opts.spill_words.as_ref().and_then(|w| w.get(i)).unwrap_or(&empty);
                let rd = |r: &str, ci: usize| -> String {
                    match words.get(ci) {
                        None => "0u".to_string(),
                        Some(w) if *w < 0 => "0u".to_string(),
                        Some(w) => format!("_wsbuf[_wi._wspi.{r} + {w}u]"),
                    }
                };
                if l.s == PackScalar::Uint {
                    val = format!("vec4<u32>({})", (0..4).map(|ci| rd("x", ci)).collect::<Vec<_>>().join(", "));
                } else {
                    let v = |r: &str| format!("vec4<f32>({})", (0..4).map(|ci| format!("bitcast<f32>({})", rd(r, ci))).collect::<Vec<_>>().join(", "));
                    let bc = if l.interp.is_empty() { "_wi._wspb" } else { "_wi._wspl" };
                    c.pro.push(format!("  let _wsa{i} = {};", v("x")));
                    val = format!("(_wsa{i} + {bc}.x * ({} - _wsa{i}) + {bc}.y * ({} - _wsa{i}))", v("y"), v("z"));
                }
            }
            // Value at the pixel center (interpolateAt* of centroid / sample inputs, see centerShadow).
            if any_shadow {
                let z = if l.s == PackScalar::Float && !native { format!("({val} + dpdx({val}) * _W_CENTER.x + dpdy({val}) * _W_CENTER.y)") } else { val.clone() };
                c.pro.push(format!("  let _wpkz{i} = {z};"));
            }
            if l.s == PackScalar::Float {
                let at_sample = (native && l.sampling == PackSampling::Sample) || (opts.sample_shading && l.sampling == PackSampling::Center);
                let at_centroid = native && l.sampling == PackSampling::Centroid;
                // Emulated multisampling without per-sample shading: plain inputs at the pixel center, centroid inputs
                // like interpolateAtCentroid (as for unpacked inputs below).
                let emu_center = !native && !at_sample && !emu_per_sample && (l.sampling == PackSampling::Center || l.sampling == PackSampling::Centroid);
                if at_sample || at_centroid {
                    c.pro.push(format!("  let _wpkr{i} = {val};"));
                    let o = if at_sample { "_wsofs" } else { "_wcofs" };
                    val = format!("(_wpkr{i} + dpdx(_wpkr{i}) * {o}.x + dpdy(_wpkr{i}) * {o}.y)");
                    if at_sample {
                        c.need_sofs = true;
                    } else {
                        c.need_cofs = true;
                    }
                } else if emu_center {
                    c.pro.push(format!("  let _wpkr{i} = {val};"));
                    c.pro.push(format!("  let _wpkm{i} = (_wpkr{i} + dpdx(_wpkr{i}) * _W_CENTER.x + dpdy(_wpkr{i}) * _W_CENTER.y);"));
                    val = if l.sampling == PackSampling::Centroid { format!("(_wpkm{i} + dpdx(_wpkm{i}) * _wcofs.x + dpdy(_wpkm{i}) * _wcofs.y)") } else { format!("_wpkm{i}") };
                }
            }
            if l.s == PackScalar::Float && fsr.is_some() {
                c.pro.push(format!("  let _wpkc{i} = {val};"));
                deferred.push(format!("  let _wpkv{i} = {};", coarse(&format!("_wpkc{i}"))));
            } else {
                c.pro.push(format!("  let _wpkv{i} = {val};"));
            }
        }
        if let Some(ps) = packed.inputs.get(PRIMITIVE_SHADING_RATE) {
            c.ps_expr = format!("bitcast<u32>({})", packed_input_value(packed, &ps[0], &GType::Scalar(ScalarKind::Int), &|loc| format!("_wpkv{loc}")));
        }
        if spilled_varyings(varyings).is_some() {
            c.in_fields.push(format!("  @location({}) @interpolate(flat) _wspi: vec4<u32>,", opt_str(ex.spill_index)));
            if let Some(b) = ex.spill_bary {
                c.in_fields.push(format!("  @location({b}) _wspb: vec2<f32>,"));
            }
            if let Some(b) = ex.spill_bary_linear {
                c.in_fields.push(format!("  @location({b}) @interpolate(linear) _wspl: vec2<f32>,"));
            }
        }
    }
    c.pro.push(FSR_AT.to_string());
    c.pro.extend(deferred);
    for v in &st.inputs {
        let v = v.borrow();
        if let Some(packed) = packed {
            let Some(place) = packed.inputs.get(&v.name) else {
                if v.legacy || !v.referenced {
                    continue;
                }
                return Err(LinkError::new(format!("fragment input '{}' has no location", v.name)));
            };
            for (i, slot) in io_slots(&io_leaves(&v.ty, &v.accessor)).iter().enumerate() {
                let pl = place.get(i).map(|p| p.as_slice()).unwrap_or(&[]);
                let val = packed_input_value(packed, pl, &slot.ty, &|loc| format!("_wpkv{loc}"));
                c.pro.extend(slot.assign(&val).into_iter().map(|x| format!("  {x}")));
            }
            if let Some(cs) = &v.center_shadow {
                for (i, slot) in io_slots(&io_leaves(&v.ty, cs)).iter().enumerate() {
                    let pl = place.get(i).map(|p| p.as_slice()).unwrap_or(&[]);
                    let val = packed_input_value(packed, pl, &slot.ty, &|loc| format!("_wpkz{loc}"));
                    c.pro.extend(slot.assign(&val).into_iter().map(|x| format!("  {x}")));
                }
            }
            continue;
        }
        let loc = varyings.locations.get(&v.name).copied();
        if loc.is_none() && (v.legacy || !v.referenced) {
            continue;
        }
        let Some(loc) = loc else { return Err(LinkError::new(format!("fragment input '{}' has no location", v.name))) };
        let slots = io_slots(&io_leaves(&v.ty, &v.accessor));
        let n_slots = slots.len();
        for slot in &slots {
            let f = format!("_wv{k}");
            k += 1;
            let is_float = v.interpolation != InterpolationKind::Flat && scalar_kind(&slot.ty) == Some(ScalarKind::Float);
            let sampling = v.sampling.as_deref();
            let own = native && is_float && (sampling == Some("sample") || sampling == Some("centroid"));
            c.in_fields.push(format!("  @location({}){} {f}: {},", loc + slot.loc, interp(&v, Some(&slot.ty)), io_type(&slot.ty)?));
            // Sample shading (natively multisampled targets): inputs interpolated at the pixel center are
            // moved to the sample position with their screen-space derivatives (GL interpolates per sample).
            let at_sample = is_float && ((opts.sample_shading && sampling.is_none()) || (own && sampling == Some("sample")));
            let at_centroid = own && sampling == Some("centroid");
            // Emulated multisampling without per-sample shading: the pass rasterizes at the sample position, but GL
            // evaluates plain inputs at the pixel center (the value every covered sample receives).
            let emu_center = !native && is_float && !emu_per_sample && (sampling.is_none() || sampling == Some("centroid"));
            let centered = format!("(_wi.{f} + dpdx(_wi.{f}) * _W_CENTER.x + dpdy(_wi.{f}) * _W_CENTER.y)");
            // (Emulated centroid inputs: computed exactly like interpolateAtCentroid of a plain input, so they compare equal.)
            let val0 = if at_sample {
                format!("(_wi.{f} + dpdx(_wi.{f}) * _wsofs.x + dpdy(_wi.{f}) * _wsofs.y)")
            } else if at_centroid {
                format!("(_wi.{f} + dpdx(_wi.{f}) * _wcofs.x + dpdy(_wi.{f}) * _wcofs.y)")
            } else if emu_center && sampling == Some("centroid") {
                format!("({centered} + dpdx({centered}) * _wcofs.x + dpdy({centered}) * _wcofs.y)")
            } else if emu_center {
                centered
            } else {
                format!("_wi.{f}")
            };
            let val = if is_float { coarse(&val0) } else { val0 };
            if v.accessor == "_wpsr" {
                c.ps_expr = format!("bitcast<u32>(_wi.{f})");
            }
            if at_sample {
                c.need_sofs = true;
            }
            if at_centroid {
                c.need_cofs = true;
            }
            c.pro.extend(slot.assign(&val).into_iter().map(|x| format!("  {x}")));
        }
        // interpolateAt* of a centroid / sample input extrapolates from its value at the pixel center.
        if let Some(cs) = &v.center_shadow {
            let mut j = k - n_slots;
            for slot in io_slots(&io_leaves(&v.ty, cs)) {
                let f = format!("_wv{j}");
                j += 1;
                let is_float = v.interpolation != InterpolationKind::Flat && scalar_kind(&slot.ty) == Some(ScalarKind::Float);
                let center = if is_float && !native { format!("(_wi.{f} + dpdx(_wi.{f}) * _W_CENTER.x + dpdy(_wi.{f}) * _W_CENTER.y)") } else { format!("_wi.{f}") };
                c.pro.extend(slot.assign(&center).into_iter().map(|x| format!("  {x}")));
            }
        }
    }
    if native && (c.need_cofs || st.body.contains("_wcofs")) {
        // Centroid: the mean of the covered sample positions (inside the primitive); the center when every
        // sample (or a single-sampled target) is covered. Sample shading covers one sample: its position.
        c.in_fields.push("  @builtin(sample_mask) _wcmk: u32,".to_string());
        let pre = [
            "  _wcofs = vec2<f32>(0.0f);",
            "  if (_u._w_hdr.d.x == 4.0f && (_wi._wcmk & 15u) != 15u && (_wi._wcmk & 15u) != 0u) {",
            "    var _wcs = vec2<f32>(0.0f); var _wcn = 0.0f;",
            "    for (var _wci = 0u; _wci < 4u; _wci++) { if (((_wi._wcmk >> _wci) & 1u) != 0u) { _wcs += array<vec2<f32>, 4>(vec2<f32>(-0.125f, -0.375f), vec2<f32>(0.375f, -0.125f), vec2<f32>(-0.375f, 0.125f), vec2<f32>(0.125f, 0.375f))[_wci]; _wcn += 1.0f; } }",
            "    _wcofs = _wcs / _wcn;",
            "  }",
        ];
        c.pro.splice(0..0, pre.iter().map(|s| s.to_string()));
    }
    // Emulated passes: the centroid is the pass's sample position (inside the primitive), which is where
    // centroid inputs were evaluated; plain inputs are at the pixel center (_W_IPOFS 0) or at the sample.
    if !native {
        c.pro.insert(0, "  _wcofs = _W_IPOFS - _W_CENTER;".to_string());
    }
    builtins(&mut c, bi, emu_per_sample)?;
    fragment_outputs(c)
}

fn pack_scalar(s: PackScalar) -> ScalarKind {
    match s {
        PackScalar::Float => ScalarKind::Float,
        PackScalar::Uint => ScalarKind::Uint,
    }
}

/// Built-in inputs and emulation sections of the prologue (between the interpolated inputs and the outputs).
fn builtins(c: &mut FragCtx, bi: &indexmap::IndexSet<String>, emu_per_sample: bool) -> Result<()> {
    let st = c.st;
    let opts = c.opts;
    let fsr = c.fsr;
    let early_t = opts.early_tests.as_ref();
    if bi.contains("gl_FragCoord") || st.writes_frag_depth || early_t.is_some() || fsr.is_some() || opts.fb_fetch.is_some() || opts.depth_clip.is_some() || opts.depth_clamp.is_some() || opts.alpha_to_coverage_dither || opts.window_rects.is_some() {
        c.in_fields.push("  @builtin(position) _wfc: vec4<f32>,".to_string());
        if let Some(w) = &opts.window_rects {
            // (The fragment position is in GL window coordinates: storage rows go bottom-up.)
            let r = |rect: &Vec<f64>, i: usize| rect.get(i).copied().unwrap_or(f64::NAN);
            let inside = w
                .rects
                .iter()
                .map(|rc| {
                    let (x, y, rw, rh) = (r(rc, 0), r(rc, 1), r(rc, 2), r(rc, 3));
                    format!(
                        "(_wwx >= {}.0f && _wwx < {}.0f && _wwy >= {}.0f && _wwy < {}.0f)",
                        jsnum::fmt(x),
                        jsnum::fmt(x + rw),
                        jsnum::fmt(y),
                        jsnum::fmt(y + rh)
                    )
                })
                .collect::<Vec<_>>()
                .join(" || ");
            let inside = if inside.is_empty() { "false".to_string() } else { inside };
            c.pro.push(format!("  {{ let _wwx = _wi._wfc.x; let _wwy = _wi._wfc.y; if ({}({inside})) {{ discard; }} }}", if w.inclusive { "!" } else { "" }));
        }
        if let Some(dc) = &opts.depth_clip {
            // The clipped plane's window depth; fragments below / above it are beyond the plane.
            c.pro.push(format!("  if (_wi._wfc.z {} {}f) {{ discard; }}", if dc.below { "<" } else { ">" }, jsnum::fmt(jsnum::fround(dc.plane))));
        }
        // WGSL's fragment position.w is already 1/w_clip, like gl_FragCoord.w.
        if bi.contains("gl_FragCoord") {
            let rate = "  gl_FragCoord = vec4<f32>(_wi._wfc.xy + _wfro, _wi._wfc.zw);";
            if let Some(emu) = opts.ms_emu_sample {
                let sp = emu.position(emu.index);
                let cc = if emu.per_sample { format!("vec2<f32>({}f, {}f)", jsnum::fmt(sp.0), jsnum::fmt(sp.1)) } else { "vec2<f32>(0.5f)".to_string() };
                // (Emulated multisampling shades coarse fragments per pixel too: _wfro reaches the coarse center.)
                c.pro.push(if fsr.is_some() { rate.to_string() } else { format!("  gl_FragCoord = vec4<f32>(floor(_wi._wfc.xy) + {cc}, _wi._wfc.zw);") });
            } else {
                c.pro.push(if fsr.is_some() { rate.to_string() } else { "  gl_FragCoord = _wi._wfc;".to_string() });
            }
            // (A pass on a part of the target: header h holds where the part starts.)
            c.pro.push("  gl_FragCoord = vec4<f32>(gl_FragCoord.xy + _u._w_hdr.h.xy, gl_FragCoord.zw);".to_string());
            // Fragment coordinate conventions (GLSL layout(origin_upper_left, pixel_center_integer) on
            // gl_FragCoord, SPIR-V OriginUpperLeft / PixelCenterInteger): window y is measured from the top
            // of the draw framebuffer (header e.x = its height), and pixel centers are at integers.
            if let Some(fc) = st.frag_coord_convention {
                if fc.upper_left {
                    c.pro.push("  gl_FragCoord.y = _u._w_hdr.e.x - gl_FragCoord.y;".to_string());
                }
                if fc.center_integer {
                    c.pro.push("  gl_FragCoord = vec4<f32>(gl_FragCoord.xy - vec2<f32>(0.5f), gl_FragCoord.zw);".to_string());
                }
            }
        }
    }
    if let Some(early) = early_t {
        // Early fragment tests (emulated): fragments failing them are discarded before any side effect.
        let mut tests: Vec<String> = Vec::new();
        let op = |o: &str, a: &str, b: &str| if o == "true" || o == "false" { o.to_string() } else { format!("({a} {o} {b})") };
        if let Some(d) = early.depth.as_ref().filter(|d| !d.is_empty()) {
            tests.push(op(d, "_wi._wfc.z", "textureLoad(_w_edepth, vec2<i32>(_wi._wfc.xy), 0i)"));
        }
        if let Some(sc) = &early.stencil {
            let m = u32_of(sc.mask);
            let r = ((jsnum::to_int32(sc.reference as f64)) & (m as i32)) as u32;
            tests.push(op(&sc.op, &format!("{r}u"), &format!("(textureLoad(_w_estencil, vec2<i32>(_wi._wfc.xy), 0i).x & {m}u)")));
        }
        if !tests.is_empty() {
            c.pro.insert(0, format!("  if (!({})) {{ discard; }}", tests.join(" && ")));
        }
    }
    if bi.contains("gl_FrontFacing") && opts.front_facing.is_some() {
        // Polygons rasterized as lines / points (polygon mode, one face per draw): the facing of the polygon.
        c.pro.push(format!("  gl_FrontFacing = {};", opts.front_facing.unwrap_or(false)));
    } else if let (true, Some(l)) = (bi.contains("gl_FrontFacing"), opts.extras.as_ref().and_then(|x| x.polygon_facing)) {
        // Polygons rasterized as lines / points by a pulled vertex stage: the facing of each source polygon, passed flat
        // (`PullConfig::polygon_facing`).
        c.in_fields.push(format!("  @location({l}) @interpolate(flat) _wpff: u32,"));
        c.pro.push("  gl_FrontFacing = _wi._wpff != 0u;".to_string());
    } else if bi.contains("gl_FrontFacing") {
        c.in_fields.push("  @builtin(front_facing) _wff: bool,".to_string());
        c.pro.push("  gl_FrontFacing = _wi._wff;".to_string());
    }
    let emu_s = opts.ms_emu_sample;
    if let Some(e) = emu_s {
        if bi.contains("gl_SampleID") {
            c.pro.push(format!("  gl_SampleID = {}i;", e.index));
        }
        if bi.contains("gl_SamplePosition") {
            let sp = e.position(e.index);
            c.pro.push(format!("  gl_SamplePosition = vec2<f32>({}f, {}f);", jsnum::fmt(sp.0), jsnum::fmt(sp.1)));
        }
        let cov_loc = opts.extras.as_ref().and_then(|x| x.coverage);
        if bi.contains("gl_SampleMaskIn") && cov_loc.is_some() && !emu_per_sample {
            // A fragment shading every sample of its pixel: gl_SampleMaskIn holds every sample position the primitive
            // covers, tested with the screen-linear coverage varying moved to each sample by its derivatives.
            c.in_fields.push(format!("  @location({}) @interpolate(linear) _wcov: vec4<f32>,", cov_loc.unwrap_or(0)));
            let here = e.position(e.index);
            let offs: Vec<String> = (0..e.count)
                .map(|kk| {
                    let q = e.position(kk);
                    format!("vec2<f32>({}f, {}f)", jsnum::fmt(q.0 - here.0), jsnum::fmt(q.1 - here.1))
                })
                .collect();
            let mask_and = match opts.sample_mask_in {
                Some(m) => format!(" & {}u", u32_of(m)),
                None => String::new(),
            };
            c.pro.push(format!(
                "  {{
    let cv = _wi._wcov;
    let cx = dpdx(cv);
    let cy = dpdy(cv);
    let offs = array<vec2<f32>, {}>({});
    var m = {}u;
    for (var k = 0u; k < {}u; k++) {{
      let v = cv + cx * offs[k].x + cy * offs[k].y;
      var inside: bool;
      if (cv.w < 0.5f) {{ inside = v.x >= 0.0f && v.y >= 0.0f && v.x + v.y <= 1.0f; }}
      else if (cv.w < 1.5f) {{ inside = all(v.xy >= vec2<f32>(0.0f)) && all(v.xy <= vec2<f32>(1.0f)); }}
      else {{ inside = abs(v.x) <= 1.0f; }}
      if (inside) {{ m |= 1u << k; }}
    }}
    gl_SampleMaskIn[0] = bitcast<i32>(m{mask_and});
  }}",
                e.count,
                offs.join(", "),
                shl1(e.index),
                e.count
            ));
        } else if bi.contains("gl_SampleMaskIn") {
            let m = (shl1(e.index) & opts.sample_mask_in.map(|m| jsnum::to_int32(m as f64)).unwrap_or(-1)) as u32;
            c.pro.push(format!("  gl_SampleMaskIn[0] = bitcast<i32>({m}u);"));
        }
    }
    if emu_s.is_none() && bi.contains("gl_SampleID") {
        c.in_fields.push("  @builtin(sample_index) _wsi: u32,".to_string());
        c.pro.push("  gl_SampleID = i32(_wi._wsi);".to_string());
    }
    if emu_s.is_none() && bi.contains("gl_SamplePosition") {
        // Standard sample locations (D3D/Vulkan/Metal 4x pattern); pixel center for single-sampled targets.
        let mut si = "_wi._wsi";
        if !bi.contains("gl_SampleID") {
            c.in_fields.push("  @builtin(sample_index) _wspi: u32,".to_string());
            si = "_wi._wspi";
        }
        c.pro.push(format!("  if (_u._w_hdr.d.x == 4.0f) {{ gl_SamplePosition = array<vec2<f32>, 4>(vec2<f32>(0.375f, 0.125f), vec2<f32>(0.875f, 0.375f), vec2<f32>(0.125f, 0.625f), vec2<f32>(0.625f, 0.875f))[{si} & 3u]; }}"));
    }
    if emu_s.is_none() && bi.contains("gl_SampleMaskIn") && opts.sample_mask_in_bit.is_some() {
        c.pro.push(format!("  gl_SampleMaskIn[0] = bitcast<i32>({}u);", shl1(opts.sample_mask_in_bit.unwrap_or(0)) as u32));
    } else if emu_s.is_none() && bi.contains("gl_SampleMaskIn") {
        // (One sample_mask input: the centroid computation may have declared it already.)
        let smi = if c.in_fields.iter().any(|f| f.contains("_wcmk:")) { "_wi._wcmk" } else { "_wi._wsmi" };
        if smi == "_wi._wsmi" {
            c.in_fields.push("  @builtin(sample_mask) _wsmi: u32,".to_string());
        }
        // Per-sample invocations (gl_SampleID / gl_SamplePosition / sample inputs) only see their own sample.
        // GL_SAMPLE_SHADING (any MIN_SAMPLE_SHADING_VALUE > 0) shades each sample alone: groups of one sample.
        let per_sample = if bi.contains("gl_SampleID") {
            Some("_wi._wsi")
        } else if bi.contains("gl_SamplePosition") {
            Some("_wi._wspi")
        } else if opts.sample_shading {
            Some("_wi._wssi")
        } else {
            None
        };
        let m = match opts.sample_mask_in {
            Some(m) => format!(" & {}u", u32_of(m)),
            None => String::new(),
        };
        c.pro.push(match per_sample {
            Some(ps) => format!("  gl_SampleMaskIn[0] = bitcast<i32>({smi} & (1u << {ps}){m});"),
            None => format!("  gl_SampleMaskIn[0] = bitcast<i32>({smi}{m});"),
        });
    }
    let extras_default = Default::default();
    let extras = opts.extras.as_ref().unwrap_or(&extras_default);
    if bi.contains("gl_PrimitiveID") && st.enables.contains("primitive_index") && extras.primitive_id.is_none() {
        c.in_fields.push("  @builtin(primitive_index) _wpid: u32,".to_string());
        c.pro.push("  gl_PrimitiveID = i32(_wi._wpid);".to_string());
    }
    if bi.contains("gl_HelperInvocation") {
        // Helper invocations (the uncovered pixels of a 2x2 quad, run for derivatives) cover no sample: their
        // sample_mask input is 0 (Vulkan / D3D / Metal coverage of helpers).
        let have = c.in_fields.iter().find(|f| f.contains("_wcmk:") || f.contains("_wsmi:")).cloned();
        let hm = match &have {
            Some(h) => format!("_wi.{}", if h.contains("_wcmk") { "_wcmk" } else { "_wsmi" }),
            None => "_wi._whmk".to_string(),
        };
        if have.is_none() {
            c.in_fields.push("  @builtin(sample_mask) _whmk: u32,".to_string());
        }
        c.pro.push(format!("  gl_HelperInvocation = {hm} == 0u;"));
    }
    // Early fragment tests through the marker of the samples that passed them (see drawEarlyMarker): _wpdm is the
    // fragment's post-depth coverage. Fragments without a passing sample are discarded before the shader runs; the
    // output sample mask drops the failing samples; with layout(post_depth_coverage), gl_SampleMaskIn holds only
    // the passing samples (ARB_post_depth_coverage).
    if let Some(mk) = early_t.and_then(|e| e.marker) {
        let cc = "vec2<i32>(_wi._wfc.xy)";
        if let Some(emu) = mk.emu {
            c.pro.push("  var _wpdm = 0u;".to_string());
            c.pro.push(format!("  for (var _wk = 0u; _wk < {}u; _wk++) {{ if (textureLoad(_w_emark, {cc}, _wk, 0i).x > 0.5f) {{ _wpdm |= 1u << _wk; }} }}", emu.count));
            c.pro.push(format!("  if (((_wpdm >> {}u) & 1u) == 0u) {{ discard; }}", emu.index));
        } else if mk.samples > 1 {
            let have = c.in_fields.iter().find(|f| f.contains("_wcmk:") || f.contains("_wsmi:") || f.contains("_whmk:")).cloned();
            let smi = match &have {
                Some(h) => format!("_wi.{}", if h.contains("_wcmk") { "_wcmk" } else if h.contains("_wsmi") { "_wsmi" } else { "_whmk" }),
                None => "_wi._wemk".to_string(),
            };
            if have.is_none() {
                c.in_fields.push("  @builtin(sample_mask) _wemk: u32,".to_string());
            }
            c.pro.push("  var _wpdm = 0u;".to_string());
            c.pro.push(format!("  for (var _wk = 0u; _wk < {}u; _wk++) {{ if ((({smi} >> _wk) & 1u) != 0u && textureLoad(_w_emark, {cc}, _wk).x > 0.5f) {{ _wpdm |= 1u << _wk; }} }}", mk.samples));
            if mk.late { c.late_discard = true; } else { c.pro.push("  if (_wpdm == 0u) { discard; }".to_string()); }
            c.marker_mask = true;
        } else {
            c.pro.push(format!("  let _wpdm = select(0u, 1u, textureLoad(_w_emark, {cc}, 0i).x > 0.5f);"));
            if mk.late { c.late_discard = true; } else { c.pro.push("  if (_wpdm == 0u) { discard; }".to_string()); }
        }
        if st.post_depth_coverage && bi.contains("gl_SampleMaskIn") {
            c.pro.push("  gl_SampleMaskIn[0] = gl_SampleMaskIn[0] & bitcast<i32>(_wpdm);".to_string());
        }
    }
    // ARB_fragment_layer_viewport: the layer / viewport the pass renders (header flags bits 16 / 17, see the
    // geometry shader passes), 0 when the previous stages do not write it.
    if bi.contains("gl_Layer") {
        c.pro.push("  gl_Layer = select(0i, bitcast<i32>(_u._w_hdr.d.y), (_u._w_hdr.a.w & (1i << 16u)) != 0i);".to_string());
    }
    if bi.contains("gl_ViewportIndex") {
        c.pro.push("  gl_ViewportIndex = select(0i, bitcast<i32>(_u._w_hdr.d.z), (_u._w_hdr.a.w & (1i << 17u)) != 0i);".to_string());
    }
    if let Some(p) = extras.primitive_id {
        c.in_fields.push(format!("  @location({p}) @interpolate(flat) _wpid: u32,"));
        if bi.contains("gl_PrimitiveID") {
            c.pro.push("  gl_PrimitiveID = i32(_wi._wpid);".to_string());
        }
    }
    if let Some(p) = extras.point_coord {
        c.in_fields.push(format!("  @location({p}) _wpc: vec2<f32>,"));
        if bi.contains("gl_PointCoord") {
            c.pro.push("  gl_PointCoord = _wi._wpc;".to_string());
        }
    }
    // Point sprite coordinate replacement (GL_COORD_REPLACE) of gl_TexCoord[i].
    let cr = opts.coord_replace.unwrap_or(0);
    for i in 0..32 {
        if cr == 0 {
            break;
        }
        if jsnum::to_int32(cr as f64) & shl1(i) == 0 {
            continue;
        }
        let name = format!("gl_TexCoord[{i}]");
        let inp = st.inputs.iter().find(|v| v.borrow().name == name);
        if let Some(inp) = inp {
            c.pro.push(format!("  {} = vec4<f32>({}, 0.0f, 1.0f);", inp.borrow().accessor, if extras.point_coord.is_some() { "_wi._wpc" } else { "vec2<f32>(0.5f)" }));
        }
    }
    if let Some(cd) = extras.clip_distance {
        c.in_fields.push(format!("  @location({cd}) _wcd0: vec4<f32>,"));
        c.in_fields.push(format!("  @location({}) _wcd1: vec4<f32>,", cd + 1));
        // Emulated clipping: only the enabled planes (GL_CLIP_DISTANCEi) clip; the varyings hold every value written.
        if extras.clip_distance_discard {
            c.pro.insert(
                0,
                "  { let _wcm = (_u._w_hdr.a.w >> 8u) & 0xffi;".to_string()
                    + " let _wce0 = vec4<bool>((_wcm & 1i) != 0i, (_wcm & 2i) != 0i, (_wcm & 4i) != 0i, (_wcm & 8i) != 0i);"
                    + " let _wce1 = vec4<bool>((_wcm & 16i) != 0i, (_wcm & 32i) != 0i, (_wcm & 64i) != 0i, (_wcm & 128i) != 0i);"
                    + " if (any((_wi._wcd0 < vec4<f32>(0.0f)) & _wce0) || any((_wi._wcd1 < vec4<f32>(0.0f)) & _wce1)) { discard; } }",
            );
        }
        if bi.contains("gl_ClipDistance") {
            c.pro.push("  gl_ClipDistance = array<f32, 8>(_wi._wcd0.x, _wi._wcd0.y, _wi._wcd0.z, _wi._wcd0.w, _wi._wcd1.x, _wi._wcd1.y, _wi._wcd1.z, _wi._wcd1.w);".to_string());
        }
    }
    if let Some(cu) = extras.cull_distance {
        c.in_fields.push(format!("  @location({cu}) _wcu0: vec4<f32>,"));
        c.in_fields.push(format!("  @location({}) _wcu1: vec4<f32>,", cu + 1));
        if bi.contains("gl_CullDistance") {
            c.pro.push("  gl_CullDistance = array<f32, 8>(_wi._wcu0.x, _wi._wcu0.y, _wi._wcu0.z, _wi._wcu0.w, _wi._wcu1.x, _wi._wcu1.y, _wi._wcu1.z, _wi._wcu1.w);".to_string());
        }
    }
    // Compatibility profile stipple and smoothing (GL 4.6 compatibility §14.4.3, §14.5.2.2, §14.6.6).
    if let Some(ps) = &opts.polygon_stipple {
        let mut fc = "_wi._wfc";
        if !c.in_fields.iter().any(|f| f.contains("@builtin(position)")) {
            c.in_fields.push("  @builtin(position) _wsfc: vec4<f32>,".to_string());
            fc = "_wi._wsfc";
        } else if !c.in_fields.iter().any(|f| f.contains(" _wfc:")) {
            fc = "_wi._wsfc";
        }
        let list = ps.iter().map(|v| format!("{}u", u32_of(*v))).collect::<Vec<_>>().join(", ");
        c.pro.insert(0, format!("  {{ let _wsp = vec2<u32>({fc}.xy) % vec2<u32>(32u); if (((array<u32, 32>({list})[_wsp.y] >> _wsp.x) & 1u) == 0u) {{ discard; }} }}"));
    }
    if let Some(lc) = extras.line_coord {
        c.in_fields.push(format!("  @location({lc}) @interpolate(linear) _wln: vec4<f32>,"));
        let mut stipple_cov: Option<String> = None;
        if let Some(ls) = &opts.line_stipple {
            let (pattern, factor) = (u32_of(ls.pattern), ls.factor.max(1));
            let bit = |u: &str| format!("f32(({pattern}u >> ((u32(max({u}, 0.0f)) / {factor}u) % 16u)) & 1u)");
            if opts.line_smooth {
                // Smooth stippled lines: the fraction of the pixel's extent along the line ([c - 0.5, c + 0.5] of the
                // stipple counter) whose pattern bits are set (box-filtered stipple).
                let pre = [
                    "  let _wstk = floor(_wi._wln.x - 0.5f);".to_string(),
                    "  let _wstt = _wi._wln.x - 0.5f - _wstk;".to_string(),
                    format!("  let _wstc = {} * (1.0f - _wstt) + {} * _wstt;", bit("_wstk"), bit("_wstk + 1.0f")),
                ];
                c.pro.splice(0..0, pre);
                stipple_cov = Some("_wstc".to_string());
            } else {
                // Fragment n of the line: its center lies n pixels (major axis) past the first one, which is less than
                // half a pixel past the start (diamond-exit rule); robust to interpolation error at pixel centers.
                c.pro.insert(0, format!("  {{ let _wsc = u32(max(ceil(_wi._wln.x - 0.5f), 0.0f)); if ((({pattern}u >> ((_wsc / {factor}u) % 16u)) & 1u) == 0u) {{ discard; }} }}"));
            }
        }
        if opts.line_smooth {
            // Rectangle of the line (GL 4.6 §14.5.1 / compatibility §14.5.2): |across| <= half width, 0 <= t <= 1 along
            // the segment, as half-planes around the pixel center from the screen-space gradients (exact: affine).
            let pre = [
                "  let _wcovv = vec4<f32>(dpdxFine(_wi._wln.y), dpdyFine(_wi._wln.y), dpdxFine(_wi._wln.w), dpdyFine(_wi._wln.w));".to_string(),
                "  let _wcov = _w_clip_area(array<vec3<f32>, 4>(vec3<f32>(-_wcovv.xy, _wi._wln.z - _wi._wln.y), vec3<f32>(_wcovv.xy, _wi._wln.z + _wi._wln.y),".to_string()
                    + " vec3<f32>(_wcovv.zw, _wi._wln.w), vec3<f32>(-_wcovv.zw, 1.0f - _wi._wln.w)), 4u);",
            ];
            c.pro.splice(0..0, pre);
            c.coverage = Some(match stipple_cov {
                Some(s) => format!("(_wcov * {s})"),
                None => "_wcov".to_string(),
            });
        }
    }
    if let Some(ps) = extras.point_smooth {
        c.in_fields.push(format!("  @location({ps}) @interpolate(linear) _wpsm: vec4<f32>,"));
        // Disc of the point's diameter (GL 4.6 compatibility §14.4.2), coverage falling off linearly over the last pixel
        // inside its edge: clamp(radius - distance of the pixel center, 0, 1), as Mesa's drivers (nir_lower_point_smooth)
        // and piglit gl-2.1-point_smooth's reference compute it.
        if opts.point_smooth {
            c.pro.insert(0, "  let _wcov = clamp(_wi._wpsm.z - length(_wi._wpsm.xy), 0.0f, 1.0f);".to_string());
            c.coverage = Some("_wcov".to_string());
        } else if opts.point_disc.is_some_and(|d| d != 0) {
            if emu_s.is_some() {
                c.pro.insert(0, "  if (length(_wi._wpsm.xy) > _wi._wpsm.z) { discard; }".to_string());
            } else {
                c.point_disc_mask = true;
            }
        }
    }
    if let Some(fr) = extras.fill_rect {
        // NV_fill_rectangle: the pixels whose center lies in the primitive's window-space bounding rectangle.
        c.in_fields.push(format!("  @location({fr}) @interpolate(linear) _wfrp: vec2<f32>,"));
        c.in_fields.push(format!("  @location({}) @interpolate(flat) _wfrr: vec4<f32>,", fr + 1));
        c.pro.insert(0, "  if (any(_wi._wfrp < _wi._wfrr.xy) || any(_wi._wfrp >= _wi._wfrr.zw)) { discard; }".to_string());
    }
    if let Some(psm) = extras.polygon_smooth {
        c.in_fields.push(format!("  @location({psm}) @interpolate(linear) _wbary: vec3<f32>,"));
        // Triangle (GL 4.6 §14.6.3): the screen-space barycentric coordinates are >= 0 inside; each is a half-plane
        // around the pixel center from its gradient.
        if opts.polygon_smooth || opts.conservative {
            let pre = [
                "  let _wcovx = dpdxFine(_wi._wbary);".to_string(),
                "  let _wcovy = dpdyFine(_wi._wbary);".to_string(),
                "  let _wcov = _w_clip_area(array<vec3<f32>, 4>(vec3<f32>(_wcovx.x, _wcovy.x, _wi._wbary.x), vec3<f32>(_wcovx.y, _wcovy.y, _wi._wbary.y),".to_string()
                    + " vec3<f32>(_wcovx.z, _wcovy.z, _wi._wbary.z), vec3<f32>(0.0f, 0.0f, 1.0f)), 3u);",
            ];
            c.pro.splice(0..0, pre);
            if opts.polygon_smooth {
                c.coverage = Some("_wcov".to_string());
            } else {
                // Conservative rasterization: every pixel the triangle touches, fully covered.
                let at = 3.min(c.pro.len());
                c.pro.insert(at, "  if (_wcov <= 0.0f) { discard; }".to_string());
                if st.inner_coverage && bi.contains("gl_SampleMaskIn") {
                    c.pro.push("  if (_wcov < 0.99999f) { gl_SampleMaskIn[0] = 0i; }".to_string());
                }
            }
        }
    }
    // The sample_index input (one per entry point): declared for gl_SampleID / gl_SamplePosition, or here.
    let si_field: Option<String> = c
        .in_fields
        .iter()
        .find(|f| f.contains("@builtin(sample_index)"))
        .and_then(|f| RE_NAME_FIELD.captures(f).map(|m| m[1].to_string()));
    if (opts.sample_shading || c.need_sofs) && si_field.is_none() && emu_s.is_none() {
        // Per-sample shading: consuming sample_index forces sample-rate execution.
        c.in_fields.push("  @builtin(sample_index) _wssi: u32,".to_string());
        c.pro.push("  _ = _wi._wssi;".to_string());
    }
    if c.need_sofs {
        let si = format!("_wi.{}", si_field.as_deref().unwrap_or("_wssi"));
        c.pro.insert(0, format!("  let _wsofs = select(vec2<f32>(0.0f), array<vec2<f32>, 4>(vec2<f32>(-0.125f, -0.375f), vec2<f32>(0.375f, -0.125f), vec2<f32>(-0.375f, 0.125f), vec2<f32>(0.125f, 0.375f))[{si} & 3u], _u._w_hdr.d.x == 4.0f);"));
    }
    // GL_FRAGMENT_SHADER_INVOCATIONS: after the emulated fixed-function tests (early tests, stipple, clipping) that
    // discard before the shader would run.
    if opts.count_invocations {
        c.pro.push("  atomicAdd(&_wfsinv, 1u);".to_string());
    }
    Ok(())
}
