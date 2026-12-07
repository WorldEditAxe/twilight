//! `VK_KHR_fragment_shading_rate`: a fragment of several pixels (2x2, 2x1, 1x2) shaded by one invocation.
//!
//! WebGPU shades every pixel, in quads of 2x2 whose invocations are neighbours for the derivatives. The fragment module runs
//! the shader on a quad of fragments' worth of positions instead: the *rate* of the draw (the pipeline's, the primitive's and
//! the attachment's, combined and clamped in the module) says how many pixels of the quad one fragment covers, and
//!
//! - the invocations of a fragment's pixels are its *group*; the lowest covered one (the *executor*) shades the fragment: it
//!   alone makes the shader's effects on memory (see `TranslateFeatures::fragment_rate`) and kills the fragment, and the
//!   color outputs of the others are the executor's (a broadcast in the quad),
//! - the positions the invocations of a quad shade at are `Q + (x * w, y * h)` for the pixel `(x, y)` of the quad (a fragment
//!   `w` by `h` wide): the derivatives the hardware takes between the invocations are then the fragment's size, as a coarse
//!   fragment's neighbours would give. `Q` is chosen so that the executor is at the center of its fragment (the invocations
//!   of the group that are not the executor, or not covered, stand in for the neighbouring fragments),
//! - the inputs the rasterizer interpolates are moved to those positions (`v + dpdx(v) * sx + dpdy(v) * sy`, exact for what is
//!   linear in the screen), and `gl_FragCoord` is the position.
//!
//! The groups of a quad are lined up so that the executors agree on `Q` (a group's executor is the covered lane of the group
//! whose coordinate along the groups agrees with the reference's). That fails only for a quad whose two groups are each covered
//! at one pixel, diagonally; the second group then shades one fragment off in x or y. Where the pixel's region of the fragment
//! density map asks for the coarse fragment (the draw has none of a lattice's use: nothing compares what the groups see), each
//! lane is placed from the executor of its own group instead, which shades at the center of its own fragment.
//!
//! - `gl_SampleMaskIn` of a coarse fragment has a bit for each covered sample of each pixel of it (`sample + samples * p`: the last
//!   pixel in raster order is `p` 0, and the bits run on through the words of the mask: a fragment of 2x2 pixels of a 64-sample image
//!   has 256); the `gl_SampleMask` the executor writes covers the samples whose bits it has set.
//!
//! A multisampled image is drawn sample by sample (one pass over a layer of its own for each, the pixel center of which is the
//! sample): every pass has the same fragments, and shades each with an invocation that is the same in all of them (the shader runs
//! at the center of the fragment, whatever pass and executor, and the records that make its effects once for all the samples are
//! those of the fragment's first pixel, made by the executor only: see `vk_fsr_setup` and `crate::link`). Where a pass covers a pixel,
//! the fragment's outputs are the pixel's sample.
//!
//! The fragment size is `1x1` (and the module does nothing of this) when the rate of the draw is.
//!
//! On a device without WGSL's subgroups the quad's values are exchanged through the fine derivatives instead (`vk_fsr_q4`): the
//! derivative across x (y) of a value is the difference to the neighbour in the quad, so every invocation has the four values of
//! its quad. A word is exchanged as two 16-bit halves held in floats, which the differences keep exact.

/// Module-scope declarations and helpers (the words of `vk_state.fsr` are described at [`crate::FSR_OFFSET`]).
pub(crate) const MODULE_WGSL: &str = "var<private> _wfsr_lead: bool = true;
var<private> _wfsr_killed: bool = false;
var<private> _wfsr_coarse: bool = false;
var<private> _wfsr_exec: u32 = 0u;
var<private> _wfsr_mask: array<u32, 8>;
var<private> _wfsr_bit: u32 = 0u;
var<private> _wfsr_rate: u32 = 0u;
var<private> _wfsr_shift: vec2<f32> = vec2<f32>(0.0f, 0.0f);
var<private> _wfsr_sub: vec2<f32> = vec2<f32>(0.0f, 0.0f);
var<private> _wfsr_own: bool = false;
var<private> _wfsr_origin: vec2<u32> = vec2<u32>(0u, 0u);
var<private> _wfsr_vshift: vec2<f32> = vec2<f32>(0.0f, 0.0f);
var<private> _wfsr_quad: vec2<u32> = vec2<u32>(0u, 0u);
fn vk_fsr_q4(v: f32, p: vec2<u32>) -> vec4<f32> {
  let dx = dpdxFine(v);
  let r0 = select(v, v - dx, p.x == 1u);
  let r1 = select(v + dx, v, p.x == 1u);
  let d0 = dpdyFine(r0);
  let d1 = dpdyFine(r1);
  let o0 = select(r0 + d0, r0 - d0, p.y == 1u);
  let o1 = select(r1 + d1, r1 - d1, p.y == 1u);
  return select(vec4<f32>(r0, r1, o0, o1), vec4<f32>(o0, o1, r0, r1), p.y == 1u);
}
fn vk_fsr_qu(v: u32, k: u32, p: vec2<u32>) -> u32 {
  let lo = vk_fsr_q4(f32(v & 65535u), p);
  let hi = vk_fsr_q4(f32(v >> 16u), p);
  return u32(round(lo[k])) | (u32(round(hi[k])) << 16u);
}
fn vk_fsr_size(e: u32) -> vec2<u32> {
  return vec2<u32>(1u << ((e >> 2u) & 3u), 1u << (e & 3u));
}
fn vk_fsr_combine(op: u32, a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  switch (op) {
    case 1u: { return b; }
    case 2u: { return min(a, b); }
    case 3u: { return max(a, b); }
    case 4u: { return a * b; }
    default: { return a; }
  }
}
fn vk_fsr_members(i: u32, w2: bool, h2: bool) -> u32 {
  var m = 0u;
  for (var k = 0u; k < 4u; k = k + 1u) {
    if ((w2 || (k & 1u) == (i & 1u)) && (h2 || (k >> 1u) == (i >> 1u))) { m = m | (1u << k); }
  }
  return m;
}
fn vk_fsr_setup(f: vec2<u32>, pos: vec2<f32>, cm: u32, own: bool) {
  let w2 = f.x == 2u;
  let h2 = f.y == 2u;
  let pix = vec2<u32>(pos);
  let lx = pix.x & 1u;
  let ly = pix.y & 1u;
  let lane = lx | (ly << 1u);
  let r = select(firstTrailingBit(cm), 0u, cm == 0u);
  let rx = r & 1u;
  let ry = r >> 1u;
  var aligned = 15u;
  if (w2 && !h2) { aligned = select(5u, 10u, rx == 1u); }
  if (h2 && !w2) { aligned = select(3u, 12u, ry == 1u); }
  let mem = vk_fsr_members(lane, w2, h2);
  let live = cm & mem;
  let pick = live & aligned;
  let exec = firstTrailingBit(select(select(mem, live, live != 0u), pick, pick != 0u));
  // The sample mask of the fragment: a bit for each covered pixel of it in the sample of this pass, the last pixel (in raster order) at
  // the sample's bit, the others samples-many bits above one another.
  let area = select(1u, 2u, w2) * select(1u, 2u, h2);
  let samples = max((vk_state.frag >> 8u) & 255u, 1u);
  let sample = (vk_state.frag >> 16u) & 255u;
  var covered = array<u32, 8>();
  for (var k = 0u; k < 4u; k = k + 1u) {
    if (((live >> k) & 1u) != 0u) {
      let p = select(0u, k & 1u, w2) + select(0u, k >> 1u, h2) * select(1u, 2u, w2);
      let b = sample + samples * (area - 1u - p);
      covered[b >> 5u] = covered[b >> 5u] | (1u << (b & 31u));
    }
  }
  _wfsr_mask = covered;
  _wfsr_bit = sample + samples * (area - 1u - (select(0u, lx, w2) + select(0u, ly, h2) * select(1u, 2u, w2)));
  // The first pixel of the fragment: the passes over the samples all find the fragment's records at it.
  _wfsr_origin = vec2<u32>(select(pix.x, pix.x & 0xfffffffeu, w2), select(pix.y, pix.y & 0xfffffffeu, h2));
  let origin = vec2<f32>(f32(pix.x & 0xfffffffeu), f32(pix.y & 0xfffffffeu));
  let center = vec2<f32>(select(origin.x + f32(rx) + 0.5f, origin.x + 1.0f, w2), select(origin.y + f32(ry) + 0.5f, origin.y + 1.0f, h2));
  let size = vec2<f32>(f);
  let q = center - vec2<f32>(f32(rx), f32(ry)) * size;
  _wfsr_exec = exec;
  _wfsr_quad = vec2<u32>(lx, ly);
  _wfsr_lead = exec == lane;
  _wfsr_shift = q + vec2<f32>(f32(lx), f32(ly)) * size - pos;
  if (own) {
    // A lane is a fragment's width (or height) from its executor, which is at the center of the fragment.
    let at = vec2<f32>(f32(lx), f32(ly)) - vec2<f32>(f32(exec & 1u), f32(exec >> 1u));
    _wfsr_shift = select(vec2<f32>(0.0f, 0.0f), origin + vec2<f32>(1.0f, 1.0f) + at * size - pos, vec2<bool>(w2, h2));
  }
  // The pixel a subpass input is read at: for a fragment placed from its own group, where the fragment is; for the others the one at the middle
  // of the pixels of the fragment (for every fragment the same one of its pixels), whichever invocation of the group is the executor.
  _wfsr_own = own;
  // (What the rasterizer interpolates is at the sample of the pass, which is not the pixel's center; it is moved to the fragment's.)
  _wfsr_vshift = _wfsr_shift + (vec2<f32>(0.5f, 0.5f) - vk_state.sample_pos);
  _wfsr_sub = pos + _wfsr_shift;
  if (!own) { _wfsr_sub = vec2<f32>(select(pos.x, origin.x + 1.5f, w2), select(pos.y, origin.y + 1.5f, h2)); }
}
fn vk_fsr_s1(v: f32) -> f32 {
  if (!_wfsr_coarse) { return v; }
  return v + dpdxFine(v) * _wfsr_vshift.x + dpdyFine(v) * _wfsr_vshift.y;
}
fn vk_fsr_s2(v: vec2<f32>) -> vec2<f32> {
  if (!_wfsr_coarse) { return v; }
  return v + dpdxFine(v) * _wfsr_vshift.x + dpdyFine(v) * _wfsr_vshift.y;
}
fn vk_fsr_s3(v: vec3<f32>) -> vec3<f32> {
  if (!_wfsr_coarse) { return v; }
  return v + dpdxFine(v) * _wfsr_vshift.x + dpdyFine(v) * _wfsr_vshift.y;
}
fn vk_fsr_s4(v: vec4<f32>) -> vec4<f32> {
  if (!_wfsr_coarse) { return v; }
  return v + dpdxFine(v) * _wfsr_vshift.x + dpdyFine(v) * _wfsr_vshift.y;
}
";

/// The statements that work out the rate of the fragment and set up its group (`pos`: the `vec4<f32>` position of the
/// invocation; `covered`: the `u32` that is not zero where the invocation covers its pixel; `primitive`: the primitive's rate
/// is the flat varying `vk_in.vk_fpr`; `attachment`: the draw may have a shading rate attachment, the texture `vk_fsra`; `density`: it
/// may have a fragment density map, the texture `vk_fsrd`).
pub(crate) fn rate_block(pos: &str, covered: &str, primitive: bool, attachment: bool, density: bool) -> String {
    let primitive = if primitive { "vk_b = min(vk_fsr_size(vk_in.vk_fpr & 15u), vk_mx);" } else { "" };
    let attachment = if attachment {
        format!(
            "if ((vk_w0 & {att}u) != 0u) {{ let vk_ts = max(vec2<u32>(vk_state.fsr.y & 65535u, vk_state.fsr.y >> 16u), vec2<u32>(1u, 1u)); \
             vk_t = min(vk_fsr_size(textureLoad(vk_fsra, vec2<i32>(vec2<u32>({pos}.xy) / vk_ts), 0).x & 15u), vk_mx); }}",
            att = crate::FSR_ATTACHMENT
        )
    } else {
        String::new()
    };
    // The density map: the texel of the region the invocation's pixel is in (the pixels of a quad are in one region: a region is
    // at least 2 pixels a side, and so are the offsets), its density as a fragment of 1 / density pixels a side, down to the
    // sizes the device shades (the area may be clamped to a smaller one).
    let density = if density {
        format!(
            "if ((vk_state.fdm.x & {fdm_on}u) != 0u) {{
    let vk_dl = vec2<u32>((vk_state.fdm.x >> {fdm_shift}u) & 15u, (vk_state.fdm.x >> {fdm_shift_h}u) & 15u);
    let vk_dp = vec2<i32>(vec2<u32>({pos}.xy)) - vec2<i32>(bitcast<i32>(vk_state.fdm.y), bitcast<i32>(vk_state.fdm.z));
    let vk_dc = clamp(vec2<i32>(vk_dp.x >> vk_dl.x, vk_dp.y >> vk_dl.y), vec2<i32>(0, 0), vec2<i32>(textureDimensions(vk_fsrd)) - vec2<i32>(1, 1));
    let vk_dv = textureLoad(vk_fsrd, vk_dc, 0).xy;
    vk_d = min(vec2<u32>(select(1u, 2u, vk_dv.x > 0.0 && vk_dv.x <= 0.5), select(1u, 2u, vk_dv.y > 0.0 && vk_dv.y <= 0.5)), vk_mx);
  }}",
            fdm_on = crate::FDM_ON,
            fdm_shift = crate::FDM_SHIFT,
            fdm_shift_h = crate::FDM_SHIFT + 4,
        )
    } else {
        String::new()
    };
    format!(
        "if ((vk_state.fsr.x & {on}u) != 0u) {{
  let vk_w0 = vk_state.fsr.x;
  let vk_mx = vec2<u32>(1u << ((vk_w0 >> {max}u) & 3u), 1u << ((vk_w0 >> {max_h}u) & 3u));
  var vk_b = vec2<u32>(1u, 1u);
  {primitive}
  var vk_t = vec2<u32>(1u, 1u);
  {attachment}
  var vk_d = vec2<u32>(1u, 1u);
  {density}
  let vk_c = min(vk_fsr_combine((vk_w0 >> {c0}u) & 7u, min(vk_fsr_size((vk_w0 >> {pipe}u) & 15u), vk_mx), vk_b), vk_mx);
  var vk_f = min(max(vk_fsr_combine((vk_w0 >> {c1}u) & 7u, vk_c, vk_t), vk_d), vk_mx);
  if ((vk_w0 & {no22}u) != 0u && vk_f.x == 2u && vk_f.y == 2u) {{ vk_f.y = 1u; }}
  _wfsr_rate = (firstTrailingBit(vk_f.x) << 2u) | firstTrailingBit(vk_f.y);
  if (vk_f.x * vk_f.y > 1u) {{
    _wfsr_coarse = true;
    let vk_cv = select(0u, 1u, {covered});
    {cm}
    vk_fsr_setup(vk_f, {pos}.xy, vk_cm, vk_d.x * vk_d.y > 1u);
  }}
}}",
        on = crate::FSR_ON,
        no22 = crate::FSR_NO_2X2,
        max = crate::FSR_MAX_SHIFT,
        max_h = crate::FSR_MAX_SHIFT + 2,
        c0 = crate::FSR_COMBINER0_SHIFT,
        c1 = crate::FSR_COMBINER1_SHIFT,
        pipe = crate::FSR_PIPELINE_SHIFT,
        cm = if native_quads() {
            "let vk_cm = quadBroadcast(vk_cv, 0u) | (quadBroadcast(vk_cv, 1u) << 1u) | (quadBroadcast(vk_cv, 2u) << 2u) | (quadBroadcast(vk_cv, 3u) << 3u);".to_string()
        } else {
            format!("let vk_cq = vk_fsr_q4(f32(vk_cv), vec2<u32>({pos}.xy) & vec2<u32>(1u, 1u)); let vk_cm = u32(vk_cq.x) | (u32(vk_cq.y) << 1u) | (u32(vk_cq.z) << 2u) | (u32(vk_cq.w) << 3u);")
        },
    )
}

/// Whether the quad operations are WGSL's (the device has subgroups); else they are made of the fine derivatives (`vk_fsr_q4`).
pub(crate) fn native_quads() -> bool {
    !gl_shader::subgroup::single_invocation_subgroups() && !gl_shader::subgroup_emu::emulated_subgroups()
}

/// The expression for the input `expr` (of the WGSL type `ty`, with the attributes `attr`) at the position of the invocation, when
/// the fragment is coarse: what the rasterizer interpolates (floats that are not `flat`) is moved there.
pub(crate) fn shifted(ty: &str, attr: &str, expr: &str) -> String {
    if attr.contains("flat") {
        return expr.to_string();
    }
    let f = match ty {
        "f32" => "vk_fsr_s1",
        "vec2<f32>" => "vk_fsr_s2",
        "vec3<f32>" => "vk_fsr_s3",
        "vec4<f32>" => "vk_fsr_s4",
        _ => return expr.to_string(),
    };
    format!("{f}({expr})")
}

/// The name of the function that takes the value of the executor of the group in the quad, and its declaration, for a value of
/// the WGSL type `ty` (`None`: a type the subgroup operations do not take).
pub(crate) fn broadcast(ty: &str) -> Option<(String, String)> {
    let scalar = ty.strip_prefix("vec").and_then(|t| t.split_once('<')).map_or(ty, |(_, s)| s.trim_end_matches('>'));
    if !matches!(scalar, "f32" | "i32" | "u32" | "f16") {
        return None;
    }
    let name = format!("vk_fsr_bc_{}", ty.replace(['<', '>'], "_"));
    if !native_quads() {
        // (Each component as a word: f16 through f32, which holds it exactly.)
        let n: usize = ty.strip_prefix("vec").and_then(|t| t[..1].parse().ok()).unwrap_or(1);
        let word = |x: &str| match scalar {
            "f32" => format!("vk_fsr_qu(bitcast<u32>({x}), e, _wfsr_quad)"),
            "f16" => format!("vk_fsr_qu(bitcast<u32>(f32({x})), e, _wfsr_quad)"),
            "i32" => format!("vk_fsr_qu(bitcast<u32>({x}), e, _wfsr_quad)"),
            _ => format!("vk_fsr_qu({x}, e, _wfsr_quad)"),
        };
        let back = |w: String| match scalar {
            "f32" => format!("bitcast<f32>({w})"),
            "f16" => format!("f16(bitcast<f32>({w}))"),
            "i32" => format!("bitcast<i32>({w})"),
            _ => w,
        };
        let body = if n == 1 {
            back(word("v"))
        } else {
            let comps: Vec<String> = ["x", "y", "z", "w"][..n].iter().map(|c| back(word(&format!("v.{c}")))).collect();
            format!("{ty}({})", comps.join(", "))
        };
        return Some((name.clone(), format!("fn {name}(v: {ty}, e: u32) -> {ty} {{\n  return {body};\n}}\n")));
    }
    let code = format!(
        "fn {name}(v: {ty}, e: u32) -> {ty} {{
  let a = quadBroadcast(v, 0u);
  let b = quadBroadcast(v, 1u);
  let c = quadBroadcast(v, 2u);
  let d = quadBroadcast(v, 3u);
  return select(select(select(a, b, e == 1u), c, e == 2u), d, e == 3u);
}}
"
    );
    Some((name, code))
}

/// A fragment the executor killed is killed in every pixel of its group.
pub(crate) fn kill_block() -> String {
    if !native_quads() {
        return "if (_wfsr_coarse) {
  let vk_kq = vk_fsr_q4(select(0.0f, 1.0f, _wfsr_killed), _wfsr_quad);
  if (vk_kq[_wfsr_exec] != 0.0f) { discard; }
}"
        .to_string();
    }
    KILL_BLOCK.to_string()
}

const KILL_BLOCK: &str = "if (_wfsr_coarse) {
  let vk_kv = select(0u, 1u, _wfsr_killed);
  let vk_ka = quadBroadcast(vk_kv, 0u);
  let vk_kb = quadBroadcast(vk_kv, 1u);
  let vk_kc = quadBroadcast(vk_kv, 2u);
  let vk_kd = quadBroadcast(vk_kv, 3u);
  if (select(select(select(vk_ka, vk_kb, _wfsr_exec == 1u), vk_kc, _wfsr_exec == 2u), vk_kd, _wfsr_exec == 3u) != 0u) { discard; }
}";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_interpolated_floats_are_moved() {
        assert_eq!(shifted("vec4<f32>", "", "x"), "vk_fsr_s4(x)");
        assert_eq!(shifted("f32", " @interpolate(linear)", "x"), "vk_fsr_s1(x)");
        assert_eq!(shifted("vec4<f32>", " @interpolate(flat)", "x"), "x");
        assert_eq!(shifted("vec2<u32>", "", "x"), "x");
        assert_eq!(shifted("vec2<f16>", "", "x"), "x");
    }

    #[test]
    fn a_broadcast_is_made_for_what_the_quad_operations_take() {
        let (name, code) = broadcast("vec4<f32>").unwrap();
        assert_eq!(name, "vk_fsr_bc_vec4_f32_");
        assert!(code.contains("fn vk_fsr_bc_vec4_f32_(v: vec4<f32>, e: u32) -> vec4<f32>"), "{code}");
        assert!(broadcast("u32").is_some() && broadcast("vec2<i32>").is_some());
        assert!(broadcast("bool").is_none() && broadcast("vec2<bool>").is_none());
    }

    #[test]
    fn the_rate_block_reads_what_the_pipeline_has() {
        let both = rate_block("vk_in.vk_fc", "vk_in.vk_hm != 0u", true, true, true);
        assert!(both.contains("vk_in.vk_fpr") && both.contains("vk_fsra") && both.contains("vk_fsrd"), "{both}");
        let neither = rate_block("vk_in.vk_fc", "vk_in.vk_hm != 0u", false, false, false);
        assert!(!neither.contains("vk_in.vk_fpr") && !neither.contains("vk_fsra") && !neither.contains("vk_fsrd"), "{neither}");
    }
}
