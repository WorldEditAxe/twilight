//! Tessellation: the WGSL fixed-function tessellator generator, output primitive helpers and memoized CPU counts.
//! Ports `src/glsl/tessellation/tessellator.ts`.
use std::cell::RefCell;
use std::collections::HashMap;

use super::reference::{tessellate_ref, FINAL_POS, LOOP_END, LOOP_START, RECIP};
use crate::jsnum;
use crate::translator::stage_types::{TessDomain, TessInfo, TessOrder, TessSpacing};

pub const TESS_PARAMS_WGSL: &str = "struct _WTessParams { patches: u32, instances: u32, pv: u32, cacheStride: u32, cpCount: u32, cpStride: u32, patchStride: u32, total: u32, count: u32, p0: u32, p1: u32, p2: u32, defOuter: vec4<f32>, defInner: vec2<f32>, primBase: u32, ipad: u32 }";
pub const TESS_PARAMS_BYTES: usize = 80;
/// Byte offset of `_WTessParams.primBase`: the number of the first patch of the draw (a piece of a draw too big for the passes, cut
/// into runs of its patches, numbers them from the draw's own), added to `gl_PrimitiveID`.
pub const TESS_PRIM_BASE_AT: usize = 72;

/// Per-domain primitive vertex count (3 for triangles, 2 for isolines).
pub fn tess_verts_per_prim(t: &TessInfo) -> u32 {
    if t.domain == TessDomain::Isolines {
        2
    } else {
        3
    }
}

/// `if (k == 0) return (a, b, c); k--;` for the WGSL triangle replays (the `<<E a|b|c>>` markers of the templates).
fn expand_emit(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("<<E ") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 4..];
        let j = after.find(">>").unwrap_or(after.len());
        let mut it = after[..j].split('|');
        let (a, b, c) = (it.next().unwrap_or(""), it.next().unwrap_or(""), it.next().unwrap_or(""));
        out.push_str(&format!("if (k == 0) {{ return vec3<i32>({a}, {b}, {c}); }} k--;"));
        rest = after.get(j + 2..).unwrap_or("");
    }
    out.push_str(rest);
    out
}

fn join_nums(v: &[i64], suffix: &str) -> String {
    v.iter().map(|x| format!("{x}{suffix}")).collect::<Vec<_>>().join(", ")
}

const TW_A: &str = r#"struct _WTc { nh: i32, sp: i32, fi: u32, ci: u32, hf: u32, odd: bool, np: i32 }
struct _WLv { ok: bool, ones: bool, c: array<_WTc, 6> }
struct _WIp { m: i32, v0: i32, v1: i32, v2: i32, v3: i32, v4: i32, v5: i32, v6: i32 }
var<private> _w_recip: array<u32, 65> = array<u32, 65>(@RECIP@);
var<private> _w_fpos: array<i32, 33> = array<i32, 33>(@FPOS@);
var<private> _w_lst: array<i32, 33> = array<i32, 33>(@LST@);
var<private> _w_lend: array<i32, 33> = array<i32, 33>(@LEND@);
fn _w_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn _w_cull(x: f32) -> bool { return _w_nan(x) || x <= 0.0f; }
fn _w_cl(x: f32, lo: f32, hi: f32) -> f32 { if (_w_nan(x)) { return lo; } return min(hi, max(lo, x)); }
fn _w_fx(x: f32) -> u32 { return u32(round(x * 65536.0f)); }
fn _w_rmsb(v: i32) -> i32 { if (v <= 0) { return 0; } return v & ~(1i << u32(firstLeadingBit(v))); }
fn _w_fceil(x: u32) -> u32 { if ((x & 0xffffu) != 0u) { return (x & 0x7fff0000u) + 0x10000u; } return x; }
fn _w_ctx(fxp: u32, odd: bool) -> _WTc {
  let half = (fxp + 1u) / 2u;
  var h = half;
  if (odd || h == 0x8000u) { h += 0x8000u; }
  let fl = h & 0x7fff0000u;
  let ce = _w_fceil(h);
  var c: _WTc;
  c.hf = h - fl;
  c.nh = i32(ce >> 16u);
  if (ce == fl) { c.sp = c.nh + 1; }
  else if (odd) { if (fl == 0x10000u) { c.sp = 0; } else { c.sp = (_w_rmsb(i32(fl >> 16u) - 1) << 1u) + 1; } }
  else { c.sp = (_w_rmsb(i32(fl >> 16u)) << 1u) + 1; }
  var nfs = (fl * 2u) >> 16u;
  var ncs = (ce * 2u) >> 16u;
  if (odd) { nfs -= 1u; ncs -= 1u; }
  c.fi = _w_recip[min(nfs, 64u)];
  c.ci = _w_recip[min(ncs, 64u)];
  c.odd = odd;
  if (odd) { c.np = i32((_w_fceil(half + 0x8000u) * 2u) >> 16u); } else { c.np = i32((_w_fceil(half) * 2u) >> 16u) + 1; }
  return c;
}
fn _w_place(c: _WTc, point: i32) -> u32 {
  var p = point;
  var flip = false;
  if (p >= c.nh) { p = (c.nh << 1u) - p; if (c.odd) { p -= 1; } flip = true; }
  if (p == c.nh) { return 0x8000u; }
  var ifl = p;
  if (p > c.sp) { ifl -= 1; }
  let loc = (u32(ifl) * c.fi * (0x10000u - c.hf) + u32(p) * c.ci * c.hf + 0x8000u) >> 16u;
  if (flip) { return 0x10000u - loc; }
  return loc;
}
fn _w_pidx(q: _WIp, i: i32) -> i32 {
  if (q.m == 1) {
    if (i >= q.v3) { if (i == q.v5) { return q.v6; } return i + q.v4; }
    if (i == q.v1) { return q.v2; }
    return i + q.v0;
  }
  if (q.m == 2) {
    if (i >= q.v0) { if (i == q.v1) { return q.v2; } return q.v3 - i; }
    if (i == q.v1) { return q.v2; }
  }
  return i;
}
fn _w_patch1(inDelta: i32, inBad: i32, inRepl: i32, outBase: i32, outDelta: i32, outBad: i32, outRepl: i32) -> _WIp {
  return _WIp(1, inDelta, inBad, inRepl, outBase, outDelta, outBad, outRepl);
}
fn _w_patch2(base: i32, bad: i32, repl: i32, end: i32) -> _WIp { return _WIp(2, base, bad, repl, end, 0, 0, 0); }
/** Triangle k of StitchRegular (diagonals 0: inside to outside, 1: except middle, 2: mirrored). */
fn _w_sreg(trap: bool, diag: i32, nIn: i32, inB: i32, outB: i32, k0: i32) -> vec3<i32> {
  var k = k0;
  var ip = inB;
  var op = outB;
  if (trap) { <<E op|op + 1|ip>> op++; }
  var p = 0;
  if (diag == 0) {
    for (p = 0; p < nIn - 1; p++) { <<E ip|op|op + 1>> <<E ip|op + 1|ip + 1>> ip++; op++; }
  } else if (diag == 1) {
    for (p = 0; p < (nIn >> 1u) - 1; p++) { <<E op|op + 1|ip>> <<E ip|op + 1|ip + 1>> ip++; op++; }
    <<E op|ip + 1|ip>> <<E op|op + 1|ip + 1>> ip++; op++; p += 2;
    for (; p < nIn; p++) { <<E op|op + 1|ip>> <<E ip|op + 1|ip + 1>> ip++; op++; }
  } else {
    for (p = 0; p < (nIn >> 1u); p++) { <<E op|ip + 1|ip>> <<E op|op + 1|ip + 1>> ip++; op++; }
    for (; p < nIn - 1; p++) { <<E ip|op|op + 1>> <<E ip|op + 1|ip + 1>> ip++; op++; }
  }
  return vec3<i32>(op, op + 1, ip);
}
/** Triangle k of StitchTransition (ruler function stitching of two rows of points). */
fn _w_strans(inB: i32, inNH0: i32, inOdd: bool, outB: i32, outNH0: i32, outOdd: bool, k0: i32) -> vec3<i32> {
  var k = k0;
  var inNH = inNH0;
  if (inOdd) { inNH -= 1; }
  var outNH = outNH0;
  if (outOdd) { outNH -= 1; }
  var op = outB;
  var ip = inB;
  let iStart = min(_w_lst[inNH], _w_lst[outNH]);
  let iEnd = max(_w_lend[inNH], _w_lend[outNH]);
  if (0 < outNH) { <<E op|op + 1|ip>> op++; }
  for (var i = iStart; i <= iEnd; i++) {
    if (_w_fpos[i] < inNH) { <<E ip|op|ip + 1>> ip++; }
    if (_w_fpos[i] < outNH) { <<E op|op + 1|ip>> op++; }
  }
  if (inOdd != outOdd || inOdd) {
    if (inOdd == outOdd) { <<E ip|op|ip + 1>> <<E ip + 1|op|op + 1>> ip++; op++; }
    else if (!inOdd) { <<E ip|op|op + 1>> op++; }
    else { <<E ip|op|ip + 1>> ip++; }
  }
  for (var i = iEnd; i >= iStart; i--) {
    if (_w_fpos[i] < outNH) { <<E op|op + 1|ip>> op++; }
    if (_w_fpos[i] < inNH) { <<E ip|op|ip + 1>> ip++; }
  }
  return vec3<i32>(op, op + 1, ip);
}
fn _w_fc(v: vec2<u32>) -> vec2<f32> { return vec2<f32>(f32(v.x), f32(v.y)) * 0.0000152587890625f; }"#;

const TW_QUADS: &str = r#"fn _w_lv(o: vec4<f32>, i: vec2<f32>) -> _WLv {
  var l: _WLv;
  l.ok = !(_w_cull(o.x) || _w_cull(o.y) || _w_cull(o.z) || _w_cull(o.w));
  if (!l.ok) { return l; }
  let oc = @OC@;
  var ilo = @LO@;
  @ILO@
  let ic = @IC@;
  let ofx = vec4<u32>(_w_fx(oc.x), _w_fx(oc.y), _w_fx(oc.z), _w_fx(oc.w));
  let iff = vec2<u32>(_w_fx(ic.x), _w_fx(ic.y));
  @ONES@
  for (var e = 0; e < 4; e++) { l.c[e] = _w_ctx(ofx[e], @OODD@); }
  for (var a = 0; a < 2; a++) {
    l.c[4 + a] = _w_ctx(iff[a], @IODD@);
    l.c[4 + a].np = max(select(3, 4, l.c[4 + a].odd), l.c[4 + a].np);
  }
  return l;
}
fn _w_tess_pcount(l0: _WLv) -> u32 {
  var l = l0;
  if (!l.ok) { return 0u; }
  if (l.ones) { return 4u; }
  return u32(l.c[0].np + l.c[1].np + l.c[2].np + l.c[3].np - 4 + (l.c[4].np - 2) * (l.c[5].np - 2));
}
fn _w_tess_ipoint(l0: _WLv, p0: i32) -> vec2<u32> {
  var l = l0;
  if (l.ones) { var a = array<vec2<u32>, 4>(vec2<u32>(0u, 0u), vec2<u32>(0x10000u, 0u), vec2<u32>(0x10000u, 0x10000u), vec2<u32>(0u, 0x10000u)); return a[p0 & 3]; }
  var p = p0;
  for (var e = 0; e < 4; e++) {
    let end = l.c[e].np - 1;
    if (p < end) {
      var q = end - p;
      if (e == 1 || e == 2) { q = p; }
      let x = _w_place(l.c[e], q);
      if ((e & 1) == 1) { return vec2<u32>(x, select(0u, 0x10000u, e == 3)); }
      return vec2<u32>(select(0u, 0x10000u, e == 2), x);
    }
    p -= end;
  }
  let npU = l.c[4].np;
  let npV = l.c[5].np;
  let nr = min(npU, npV) >> 1u;
  for (var ring = 1; ring < nr; ring++) {
    var endP = array<i32, 2>(npU - 1 - ring, npV - 1 - ring);
    for (var e = 0; e < 4; e++) {
      let a0 = e & 1;
      let a1 = (e + 1) & 1;
      let cnt = endP[a1] - ring;
      if (p < cnt) {
        let perp = _w_place(l.c[4 + a0], select(endP[a0], ring, e < 2));
        let pp = p + ring;
        var q = endP[a1] - (pp - ring);
        if (e == 1 || e == 2) { q = pp; }
        let x = _w_place(l.c[4 + a1], q);
        if (a1 == 1) { return vec2<u32>(perp, x); }
        return vec2<u32>(x, perp);
      }
      p -= cnt;
    }
  }
  if (npU > npV && !l.c[5].odd) { return vec2<u32>(_w_place(l.c[4], nr + p), 0x8000u); }
  return vec2<u32>(0x8000u, _w_place(l.c[5], npV - 1 - nr - p));
}
/** Primitive count (k < 0) or the point indices of triangle k (D3D clockwise = GL ccw). */
fn _w_qtri(l0: _WLv, k0: i32) -> vec4<i32> {
  var l = l0;
  var k = k0;
  if (l.ones) {
    if (k == 0) { return vec4<i32>(0, 1, 3, 1); }
    if (k == 1) { return vec4<i32>(1, 2, 3, 1); }
    return vec4<i32>(2, 0, 0, 0);
  }
  let npU = l.c[4].np;
  let npV = l.c[5].np;
  let rU = (npU + 1) >> 1u;
  let rV = (npV + 1) >> 1u;
  let numRings = min(rU, rV);
  var degen = array<i32, 2>(select(rV - 1, -1, l.c[5].odd), select(rU - 1, -1, l.c[4].odd));
  var nOut = array<i32, 4>(l.c[0].np, l.c[1].np, l.c[2].np, l.c[3].np);
  var inBase = nOut[0] + nOut[1] + nOut[2] + nOut[3] - 4;
  var outBase = 0;
  var total = 0;
  for (var ring = 1; ring < numRings; ring++) {
    var nIn = array<i32, 2>(npU - 2 * ring, npV - 2 * ring);
    let in0 = inBase;
    let out0 = outBase;
    for (var e = 0; e < 4; e++) {
      let par = (e + 1) & 1;
      let nt = nIn[par] + nOut[e] - 2;
      let dg = ring == degen[par];
      if (k >= 0 && k < nt) {
        var pq: _WIp;
        pq.m = 0;
        var ib = inBase;
        var ob = outBase;
        if (e == 3) {
          if (dg) { ib = inBase + 1; pq = _w_patch2(ib, outBase + nOut[e] - 1, out0, (ib << 1u) - 1); }
          else { let pb = nIn[par]; pq = _w_patch1(inBase, nIn[par] - 1, in0, pb, outBase - pb, pb + nOut[e] - 1, out0); ib = 0; ob = pb; }
        } else if (e == 2 && dg) { pq = _w_patch2(inBase, -1, -1, inBase << 1u); }
        var r: vec3<i32>;
        if (ring == 1) { r = _w_strans(ib, l.c[4 + par].nh, l.c[4 + par].odd, ob, l.c[e].nh, l.c[e].odd, k); }
        else { r = _w_sreg(true, 2, nIn[par], ib, ob, k); }
        return vec4<i32>(_w_pidx(pq, r.x), _w_pidx(pq, r.y), _w_pidx(pq, r.z), 1);
      }
      k -= nt;
      total += nt;
      outBase += nOut[e] - 1;
      if (e == 2 && dg) { inBase -= nIn[par] - 1; } else { inBase += nIn[par] - 1; }
      nOut[e] = nIn[par];
    }
  }
  var strip = 0;
  var pq: _WIp;
  var ib = 0;
  var ob = outBase;
  var diag = 0;
  if (npU > npV && l.c[5].odd) {
    strip = (((npU >> 1u) - (npV >> 1u)) << 1u) + select(2, 1, l.c[4].odd);
    ib = outBase + strip + 2;
    pq = _w_patch2(ib, ib, outBase, ib + ib + strip);
    ob = outBase + 1;
  } else if (npV >= npU && l.c[4].odd) {
    strip = (((npV >> 1u) - (npU >> 1u)) << 1u) + select(2, 1, l.c[5].odd);
    ib = outBase + strip + 1;
    pq = _w_patch2(ib, -1, -1, ib + ib + strip);
    diag = select(0, 1, l.c[5].odd);
  }
  if (k >= 0 && k < 2 * strip) {
    let r = _w_sreg(false, diag, strip + 1, ib, ob, k);
    return vec4<i32>(_w_pidx(pq, r.x), _w_pidx(pq, r.y), _w_pidx(pq, r.z), 1);
  }
  return vec4<i32>(total + 2 * strip, 0, 0, 0);
}
fn _w_tess_count(l: _WLv) -> u32 { if (!l.ok) { return 0u; } return u32(_w_qtri(l, -1).x); }
fn _w_tess_point(l: _WLv, p: u32) -> vec3<f32> { return vec3<f32>(_w_fc(_w_tess_ipoint(l, i32(p))), 0.0f); }
fn _w_tess_pidx(l: _WLv, t: u32, c: u32) -> u32 { return u32(_w_qtri(l, i32(t))[c]); }"#;

const TW_TRIS: &str = r#"fn _w_lv(o: vec4<f32>, i: vec2<f32>) -> _WLv {
  var l: _WLv;
  l.ok = !(_w_cull(o.x) || _w_cull(o.y) || _w_cull(o.z));
  if (!l.ok) { return l; }
  let oc = @OC@;
  var ilo = @LO@;
  @ILO@
  let ic = @IC@;
  let ofx = vec3<u32>(_w_fx(oc.x), _w_fx(oc.y), _w_fx(oc.z));
  let iff = _w_fx(ic);
  @ONES@
  for (var e = 0; e < 3; e++) { l.c[e] = _w_ctx(ofx[e], @OODD@); }
  l.c[4] = _w_ctx(iff, @IODD@);
  l.c[4].np = max(select(3, 4, l.c[4].odd), l.c[4].np);
  return l;
}
fn _w_tess_pcount(l0: _WLv) -> u32 {
  var l = l0;
  if (!l.ok) { return 0u; }
  if (l.ones) { return 3u; }
  let r = (l.c[4].np >> 1u) - 1;
  var n = l.c[0].np + l.c[1].np + l.c[2].np - 3;
  if (l.c[4].odd) { n += 3 * (r * (r + 1) - r); } else { n += 3 * r * (r + 1) + 1; }
  return u32(n);
}
fn _w_tess_ipoint(l0: _WLv, p0: i32) -> vec2<u32> {
  var l = l0;
  if (l.ones) { var a = array<vec2<u32>, 3>(vec2<u32>(0u, 0x10000u), vec2<u32>(0u, 0u), vec2<u32>(0x10000u, 0u)); return a[min(p0, 2)]; }
  var p = p0;
  for (var e = 0; e < 3; e++) {
    let end = l.c[e].np - 1;
    if (p < end) {
      var q = end - p;
      if ((e & 1) == 1) { q = p; }
      let x = _w_place(l.c[e], q);
      if (e == 0) { return vec2<u32>(0u, x); }
      return vec2<u32>(x, select(0u, 0x10000u - x, e == 2));
    }
    p -= end;
  }
  let ci = l.c[4];
  let nr = ci.np >> 1u;
  for (var ring = 1; ring < nr; ring++) {
    let end = ci.np - 1 - ring;
    let cnt = end - ring;
    for (var e = 0; e < 3; e++) {
      if (p < cnt) {
        var perp = _w_place(ci, ring);
        perp = (perp * 0xaaaau + 0x8000u) >> 16u;
        let d = (perp + 1u) / 2u;
        let pp = p + ring;
        var q = end - (pp - ring);
        if ((e & 1) == 1) { q = pp; }
        let x = _w_place(ci, q) - d;
        if (e == 0) { return vec2<u32>(perp, x); }
        if (e == 1) { return vec2<u32>(x, perp); }
        return vec2<u32>(x, 0x10000u - x - perp);
      }
      p -= cnt;
    }
  }
  return vec2<u32>(0x5555u, 0x5555u);
}
fn _w_ttri(l0: _WLv, k0: i32) -> vec4<i32> {
  var l = l0;
  var k = k0;
  if (l.ones) {
    if (k == 0) { return vec4<i32>(0, 1, 2, 1); }
    return vec4<i32>(1, 0, 0, 0);
  }
  let ci = l.c[4];
  let numRings = (ci.np + 1) >> 1u;
  var nOut = array<i32, 3>(l.c[0].np, l.c[1].np, l.c[2].np);
  var inBase = nOut[0] + nOut[1] + nOut[2] - 3;
  var outBase = 0;
  var total = 0;
  for (var ring = 1; ring < numRings; ring++) {
    let nIn = ci.np - 2 * ring;
    let in0 = inBase;
    let out0 = outBase;
    for (var e = 0; e < 3; e++) {
      let nt = nIn + nOut[e] - 2;
      if (k >= 0 && k < nt) {
        var pq: _WIp;
        pq.m = 0;
        var ib = inBase;
        var ob = outBase;
        if (e == 2) { let pb = nIn; pq = _w_patch1(inBase, nIn - 1, in0, pb, outBase - pb, pb + nOut[e] - 1, out0); ib = 0; ob = pb; }
        var r: vec3<i32>;
        if (ring == 1) { r = _w_strans(ib, ci.nh, ci.odd, ob, l.c[e].nh, l.c[e].odd, k); }
        else { r = _w_sreg(true, 2, nIn, ib, ob, k); }
        return vec4<i32>(_w_pidx(pq, r.x), _w_pidx(pq, r.y), _w_pidx(pq, r.z), 1);
      }
      k -= nt;
      total += nt;
      outBase += nOut[e] - 1;
      inBase += nIn - 1;
      nOut[e] = nIn;
    }
  }
  if (ci.odd) {
    if (k == 0) { return vec4<i32>(outBase, outBase + 1, outBase + 2, 1); }
    total += 1;
  }
  return vec4<i32>(total, 0, 0, 0);
}
fn _w_tess_count(l: _WLv) -> u32 { if (!l.ok) { return 0u; } return u32(_w_ttri(l, -1).x); }
fn _w_tess_point(l: _WLv, p: u32) -> vec3<f32> {
  let uv = _w_fc(_w_tess_ipoint(l, i32(p)));
  return vec3<f32>(uv, 1.0f - uv.x - uv.y);
}
fn _w_tess_pidx(l: _WLv, t: u32, c: u32) -> u32 { return u32(_w_ttri(l, i32(t))[c]); }"#;

const TW_ISO: &str = r#"fn _w_lv(o: vec4<f32>, i: vec2<f32>) -> _WLv {
  var l: _WLv;
  l.ok = !(_w_cull(o.x) || _w_cull(o.y));
  if (!l.ok) { return l; }
  let det = @DET@;
  let den = ceil(_w_cl(o.x, 1.0f, 64.0f));
  l.c[0] = _w_ctx(_w_fx(den), (u32(den) & 1u) == 1u);
  l.c[1] = _w_ctx(_w_fx(det), @DODD@);
  _ = i;
  return l;
}
fn _w_tess_count(l: _WLv) -> u32 { if (!l.ok) { return 0u; } return u32((l.c[0].np - 1) * (l.c[1].np - 1)); }
fn _w_tess_pcount(l: _WLv) -> u32 { if (!l.ok) { return 0u; } return u32((l.c[0].np - 1) * l.c[1].np); }
fn _w_tess_point(l: _WLv, p: u32) -> vec3<f32> {
  let n = u32(l.c[1].np);
  return vec3<f32>(_w_fc(vec2<u32>(_w_place(l.c[1], i32(p % n)), _w_place(l.c[0], i32(p / n)))), 0.0f);
}
fn _w_tess_pidx(l: _WLv, t: u32, c: u32) -> u32 {
  let s = u32(l.c[1].np - 1);
  return (t / s) * (s + 1u) + t % s + c;
}"#;

const TW_VCOUNT_POINT: &str = r#"fn _w_tess_vcount(l: _WLv) -> u32 { return _w_tess_pcount(l); }
fn _w_tess_vpoint(l: _WLv, vi: u32) -> u32 { return vi; }"#;

const TW_VCOUNT_TRI: &str = r#"fn _w_tess_vcount(l: _WLv) -> u32 { return _w_tess_count(l) * @VPP@u; }
fn _w_tess_vpoint(l: _WLv, vi: u32) -> u32 {
  var c = vi % @VPP@u;
  @CWFIX@
  return _w_tess_pidx(l, vi / @VPP@u, c);
}"#;

const TW_PCOORD: &str = r#"fn _w_tess_pcoord(l: _WLv, p: u32) -> vec3<f32> { return clamp(_w_tess_point(l, p), vec3<f32>(0.0f), vec3<f32>(1.0f)); }
fn _w_tess_vcoord(l: _WLv, vi: u32) -> vec3<f32> { return _w_tess_pcoord(l, _w_tess_vpoint(l, vi)); }"#;

/// WGSL implementation of the fixed-function tessellator for a domain/spacing.
pub fn tessellator_wgsl(t: &TessInfo) -> String {
    let int = t.spacing == TessSpacing::Equal;
    let odd = t.spacing == TessSpacing::FractionalOdd;
    let (lo, hi) = if int {
        ("1.0f", "64.0f")
    } else if odd {
        ("1.0f", "63.0f")
    } else {
        ("2.0f", "64.0f")
    };
    let mut parts: Vec<String> = Vec::new();
    parts.push(
        expand_emit(TW_A)
            .replace("@RECIP@", &join_nums(&RECIP, "u"))
            .replace("@FPOS@", &join_nums(&FINAL_POS, ""))
            .replace("@LST@", &join_nums(&LOOP_START, ""))
            .replace("@LEND@", &join_nums(&LOOP_END, "")),
    );
    let is_odd = |x: &str| -> String {
        if int {
            format!("(u32({x}) & 1u) == 1u")
        } else if odd {
            "true".to_string()
        } else {
            "false".to_string()
        }
    };
    let inner_odd = |x: &str| -> String {
        if int {
            format!("!((u32({x}) & 1u) == 0u || {x} == 1.0f)")
        } else if odd {
            "true".to_string()
        } else {
            "false".to_string()
        }
    };
    let ceil = |x: String| -> String {
        if int {
            format!("ceil({x})")
        } else {
            x
        }
    };
    let thr = "1.00000762939453125f";
    let ones_flag = int || odd;
    match t.domain {
        TessDomain::Quads => {
            let oc = ceil(format!("vec4<f32>(_w_cl(o.x, {lo}, {hi}), _w_cl(o.y, {lo}, {hi}), _w_cl(o.z, {lo}, {hi}), _w_cl(o.w, {lo}, {hi}))"));
            let ilo = if odd {
                format!("if (any(oc > vec4<f32>({thr})) || (!_w_nan(i.x) && i.x > {thr}) || (!_w_nan(i.y) && i.y > {thr})) {{ ilo = 1.0000152587890625f; }}")
            } else {
                String::new()
            };
            let ic = ceil(format!("vec2<f32>(_w_cl(i.x, ilo, {hi}), _w_cl(i.y, ilo, {hi}))"));
            let ones = if ones_flag { "if (all(ofx == vec4<u32>(0x10000u)) && all(iff == vec2<u32>(0x10000u))) { l.ones = true; return l; }" } else { "" };
            parts.push(
                expand_emit(TW_QUADS)
                    .replace("@OC@", &oc)
                    .replace("@LO@", lo)
                    .replace("@ILO@", &ilo)
                    .replace("@IC@", &ic)
                    .replace("@ONES@", ones)
                    .replace("@OODD@", &is_odd("oc[e]"))
                    .replace("@IODD@", &inner_odd("ic[a]")),
            );
        }
        TessDomain::Triangles => {
            let oc = ceil(format!("vec3<f32>(_w_cl(o.x, {lo}, {hi}), _w_cl(o.y, {lo}, {hi}), _w_cl(o.z, {lo}, {hi}))"));
            let ilo = if odd { format!("if (any(oc > vec3<f32>({thr}))) {{ ilo = 1.0000152587890625f; }}") } else { String::new() };
            let ic = ceil(format!("_w_cl(i.x, ilo, {hi})"));
            let ones = if ones_flag { "if (all(ofx == vec3<u32>(0x10000u)) && iff == 0x10000u) { l.ones = true; return l; }" } else { "" };
            parts.push(
                expand_emit(TW_TRIS)
                    .replace("@OC@", &oc)
                    .replace("@LO@", lo)
                    .replace("@ILO@", &ilo)
                    .replace("@IC@", &ic)
                    .replace("@ONES@", ones)
                    .replace("@OODD@", &is_odd("oc[e]"))
                    .replace("@IODD@", &inner_odd("ic")),
            );
        }
        TessDomain::Isolines => {
            let det = ceil(format!("_w_cl(o.y, {lo}, {hi})"));
            parts.push(expand_emit(TW_ISO).replace("@DET@", &det).replace("@DODD@", &is_odd("det")));
        }
    }
    let vpp = tess_verts_per_prim(t);
    // Emitted vertices per patch, the point emitted as vertex `vi` (each point once in point mode) and its
    // domain coordinate.
    if t.point_mode {
        parts.push(TW_VCOUNT_POINT.to_string());
    } else {
        let cw_fix = if t.order == TessOrder::Cw && vpp == 3 { "if (c != 0u) { c = 3u - c; }" } else { "" };
        parts.push(TW_VCOUNT_TRI.replace("@VPP@", &vpp.to_string()).replace("@CWFIX@", cw_fix));
    }
    parts.push(TW_PCOORD.to_string());
    parts.join("\n")
}

/// Primitive emitted by the tessellator (points in point mode).
pub fn tess_output_prim(t: &TessInfo) -> &'static str {
    if t.point_mode {
        "points"
    } else if t.domain == TessDomain::Isolines {
        "lines"
    } else {
        "triangles"
    }
}

/// Vertices per output primitive (1 in point mode).
pub fn tess_output_verts(t: &TessInfo) -> u32 {
    if t.point_mode {
        1
    } else {
        tess_verts_per_prim(t)
    }
}

/// Point and primitive counts of one patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TessCounts {
    pub points: usize,
    pub prims: usize,
}

thread_local! {
    static COUNT_CACHE: RefCell<HashMap<String, TessCounts>> = RefCell::new(HashMap::new());
}

fn join_levels(v: &[f64], n: usize) -> String {
    v.iter().take(n).map(|x| jsnum::fmt(*x)).collect::<Vec<_>>().join(",")
}

/// Point and primitive counts of one patch (memoized: draws ask for them with the same levels).
pub fn tess_counts(domain: TessDomain, spacing: TessSpacing, outer: &[f64], inner: &[f64]) -> TessCounts {
    let key = format!("{}|{}|{}|{}", domain.as_str(), spacing.as_str(), join_levels(outer, 4), join_levels(inner, 2));
    if let Some(c) = COUNT_CACHE.with(|c| c.borrow().get(&key).copied()) {
        return c;
    }
    let r = tessellate_ref(domain, spacing, outer, inner);
    let c = TessCounts { points: r.points.len(), prims: r.prims.len() };
    COUNT_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() > 256 {
            cache.clear();
        }
        cache.insert(key, c);
    });
    c
}

/// CPU count of vertices emitted for one patch (each point once in point mode).
pub fn tess_vertex_count_cpu(t: &TessInfo, outer: &[f64], inner: &[f64]) -> usize {
    let c = tess_counts(t.domain, t.spacing, outer, inner);
    if t.point_mode {
        c.points
    } else {
        c.prims * tess_verts_per_prim(t) as usize
    }
}

/// CPU count of tessellated primitives (used when there is no tessellation control shader).
pub fn tess_count_cpu(t: &TessInfo, outer: &[f64], inner: &[f64]) -> usize {
    tess_counts(t.domain, t.spacing, outer, inner).prims
}

/// CPU count of the distinct points of one patch (tessellation evaluation shader invocations).
pub fn tess_point_count_cpu(t: &TessInfo, outer: &[f64], inner: &[f64]) -> usize {
    tess_counts(t.domain, t.spacing, outer, inner).points
}
