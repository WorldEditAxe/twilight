//! IEEE-754 binary64 arithmetic in WGSL (GL_ARB_gpu_shader_fp64 emulation). Ports `src/glsl/fp64lib.ts`.
//!
//! A double is its raw bit pattern in a vec2<u32> (x = low word, y = high word); 64-bit unsigned
//! integers use the same layout. The algorithms follow Berkeley SoftFloat (release 2): results of
//! +, -, *, /, sqrt, conversions and fma are correctly rounded (round to nearest, ties to even),
//! subnormals, infinities and NaNs are handled. NaN results are quiet NaNs.
//!
//! Every helper is emitted on demand with its dependencies (see `fp64_helper`), so shaders that do
//! not use doubles are unaffected and shaders that do only carry what they reference.
use std::collections::HashMap;
use std::sync::LazyLock;

use crate::error::{CompileError, Result};

struct LibFn {
    name: &'static str,
    deps: &'static [&'static str],
    code: &'static str,
}

/// The helper library in TS declaration order (each WGSL text is the trimmed template of the TS `def`).
static LIB: &[LibFn] = &[
    LibFn {
        name: "_u64_add",
        deps: &[],
        code: r#"fn _u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}"#,
    },
    LibFn {
        name: "_u64_sub",
        deps: &[],
        code: r#"fn _u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}"#,
    },
    LibFn {
        name: "_u64_lt",
        deps: &[],
        code: r#"fn _u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}"#,
    },
    LibFn {
        name: "_u64_shl",
        deps: &[],
        code: r#"fn _u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
  let m = n & 31u;
  let c = select((a.x >> 1u) >> (31u - m), 0u, m == 0u);
  let r = select(vec2<u32>(a.x << m, (a.y << m) | c), vec2<u32>(0u, a.x << m), n >= 32u);
  return select(r, vec2<u32>(0u, 0u), n >= 64u);
}"#,
    },
    LibFn {
        name: "_u64_shr",
        deps: &[],
        code: r#"fn _u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
  let m = n & 31u;
  let c = select((a.y << 1u) << (31u - m), 0u, m == 0u);
  let r = select(vec2<u32>((a.x >> m) | c, a.y >> m), vec2<u32>(a.y >> m, 0u), n >= 32u);
  return select(r, vec2<u32>(0u, 0u), n >= 64u);
}"#,
    },
    LibFn {
        name: "_u64_shrj",
        deps: &["_u64_shr", "_u64_shl"],
        code: r#"fn _u64_shrj(a: vec2<u32>, n: u32) -> vec2<u32> {
  let r = _u64_shr(a, n);
  let lost = _u64_shl(a, 64u - n);
  let lo = r.x | select(0u, 1u, (lost.x | lost.y) != 0u);
  return select(vec2<u32>(lo, r.y), vec2<u32>(select(0u, 1u, (a.x | a.y) != 0u), 0u), n >= 64u);
}"#,
    },
    LibFn {
        name: "_u64_clz",
        deps: &[],
        code: r#"fn _u64_clz(a: vec2<u32>) -> u32 {
  if (a.y != 0u) { return countLeadingZeros(a.y); }
  return 32u + countLeadingZeros(a.x);
}"#,
    },
    LibFn {
        name: "_u32_mul64",
        deps: &[],
        code: r#"fn _u32_mul64(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return vec2<u32>((mid << 16u) | (p00 & 0xffffu), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}"#,
    },
    LibFn {
        name: "_u64_mul128",
        deps: &["_u32_mul64"],
        code: r#"fn _u64_mul128(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
  let p00 = _u32_mul64(a.x, b.x);
  let p01 = _u32_mul64(a.x, b.y);
  let p10 = _u32_mul64(a.y, b.x);
  let p11 = _u32_mul64(a.y, b.y);
  var w1 = p00.y + p01.x;
  var c1 = select(0u, 1u, w1 < p01.x);
  w1 = w1 + p10.x;
  c1 = c1 + select(0u, 1u, w1 < p10.x);
  var w2 = p11.x + p01.y;
  var c2 = select(0u, 1u, w2 < p01.y);
  w2 = w2 + p10.y;
  c2 = c2 + select(0u, 1u, w2 < p10.y);
  w2 = w2 + c1;
  c2 = c2 + select(0u, 1u, w2 < c1);
  return vec4<u32>(p00.x, w1, w2, p11.y + c2);
}"#,
    },
    LibFn {
        name: "_d_isnan",
        deps: &[],
        code: r#"fn _d_isnan(a: vec2<u32>) -> bool {
  let h = a.y & 0x7fffffffu;
  return h > 0x7ff00000u || (h == 0x7ff00000u && a.x != 0u);
}"#,
    },
    LibFn {
        name: "_d_isinf",
        deps: &[],
        code: r#"fn _d_isinf(a: vec2<u32>) -> bool {
  return (a.y & 0x7fffffffu) == 0x7ff00000u && a.x == 0u;
}"#,
    },
    LibFn {
        name: "_d_pack",
        deps: &["_u64_add"],
        code: r#"fn _d_pack(s: u32, e: u32, sig: vec2<u32>) -> vec2<u32> {
  return _u64_add(vec2<u32>(0u, (s << 31u) + (e << 20u)), sig);
}"#,
    },
    LibFn {
        name: "_d_nan2",
        deps: &["_d_isnan"],
        code: r#"fn _d_nan2(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (_d_isnan(a)) { return vec2<u32>(a.x, a.y | 0x00080000u); }
  if (_d_isnan(b)) { return vec2<u32>(b.x, b.y | 0x00080000u); }
  return vec2<u32>(0u, 0x7ff80000u);
}"#,
    },
    LibFn {
        name: "_d_rpack",
        deps: &["_u64_add", "_u64_shr", "_u64_shrj", "_d_pack"],
        code: r#"fn _d_rpack(s: u32, e0: i32, sig0: vec2<u32>) -> vec2<u32> {
  let ovf = e0 >= 0x7fd && (e0 > 0x7fd || (_u64_add(sig0, vec2<u32>(0x200u, 0u)).y & 0x80000000u) != 0u);
  let under = e0 < 0;
  let sig = select(sig0, _u64_shrj(sig0, u32(min(-e0, 64))), under);
  let e = select(e0, 0, under);
  let rb = sig.x & 0x3ffu;
  var sg = _u64_shr(_u64_add(sig, vec2<u32>(0x200u, 0u)), 10u);
  sg.x = select(sg.x, sg.x & 0xfffffffeu, rb == 0x200u);
  let e2 = select(e, 0, (sg.x | sg.y) == 0u);
  return select(_d_pack(s, u32(e2), sg), vec2<u32>(0u, (s << 31u) | 0x7ff00000u), ovf);
}"#,
    },
    LibFn {
        name: "_d_nrpack",
        deps: &["_u64_clz", "_u64_shl", "_d_rpack"],
        code: r#"fn _d_nrpack(s: u32, e: i32, sig: vec2<u32>) -> vec2<u32> {
  let sc = i32(_u64_clz(sig)) - 1;
  return _d_rpack(s, e - sc, _u64_shl(sig, u32(sc)));
}"#,
    },
    LibFn {
        name: "_d_add",
        // (`_d_nan2` stays a dependency, unused by the body: the helper set of an addition is the one the TS fixture pins.)
        deps: &["_u64_shl", "_u64_shrj", "_u64_add", "_u64_sub", "_d_isnan", "_d_nan2", "_d_rpack"],
        code: r#"fn _d_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let ma = a.y & 0x7fffffffu;
  let mb = b.y & 0x7fffffffu;
  let ia = ma >= 0x7ff00000u;
  let ib = mb >= 0x7ff00000u;
  let na = _d_isnan(a);
  let nb = _d_isnan(b);
  var sp = select(b, a, ia);
  sp = select(sp, vec2<u32>(0u, 0xfff80000u), ia && ib && a.y != b.y);
  sp = select(sp, select(vec2<u32>(b.x, b.y | 0x00080000u), vec2<u32>(a.x, a.y | 0x00080000u), na), na || nb);
  let swap = mb > ma || (mb == ma && b.x > a.x);
  let x = select(a, b, swap);
  let y = select(b, a, swap);
  let rx = (x.y >> 20u) & 0x7ffu;
  let ry = (y.y >> 20u) & 0x7ffu;
  let hx = (x.y & 0xfffffu) | select(0u, 0x100000u, rx != 0u);
  let hy = (y.y & 0xfffffu) | select(0u, 0x100000u, ry != 0u);
  let mx = vec2<u32>(x.x << 10u, (hx << 10u) | (x.x >> 22u));
  let my = _u64_shrj(vec2<u32>(y.x << 10u, (hy << 10u) | (y.x >> 22u)), max(rx, 1u) - max(ry, 1u));
  let sub = ((a.y ^ b.y) & 0x80000000u) != 0u;
  let m0 = select(_u64_add(mx, my), _u64_sub(mx, my), sub);
  let s = x.y >> 31u;
  let zero = (m0.x | m0.y) == 0u;
  let carry = (m0.y & 0x80000000u) != 0u;
  let m = select(m0, vec2<u32>((m0.x >> 1u) | (m0.y << 31u) | (m0.x & 1u), m0.y >> 1u), carry);
  let e = select(i32(max(rx, 1u)), i32(max(rx, 1u)) + 1, carry);
  let sc = select(32u + countLeadingZeros(m.x), countLeadingZeros(m.y), m.y != 0u) - 1u;
  let nrm = _d_rpack(s, e - 1 - i32(sc), _u64_shl(m, sc));
  let res = select(nrm, vec2<u32>(0u, select(s << 31u, 0u, sub)), zero);
  return select(res, sp, ia || ib);
}"#,
    },
    LibFn {
        name: "_d_sub",
        deps: &["_d_add"],
        code: r#"fn _d_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return _d_add(a, vec2<u32>(b.x, b.y ^ 0x80000000u));
}"#,
    },
    LibFn {
        name: "_d_norm",
        deps: &["_u64_clz", "_u64_shl"],
        code: r#"struct _DNorm { sig: vec2<u32>, e: i32 }
fn _d_norm(a: vec2<u32>) -> _DNorm {
  var sig = vec2<u32>(a.x, a.y & 0xfffffu);
  var e = i32((a.y >> 20u) & 0x7ffu);
  if (e == 0) {
    let sc = i32(_u64_clz(sig)) - 11;
    sig = _u64_shl(sig, u32(sc));
    e = 1 - sc;
  }
  sig.y = sig.y | 0x00100000u;
  return _DNorm(sig, e);
}"#,
    },
    LibFn {
        name: "_d_mul",
        deps: &["_d_norm", "_u64_shl", "_u64_mul128", "_d_rpack", "_d_nan2"],
        code: r#"fn _d_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let ae = (a.y >> 20u) & 0x7ffu;
  let be = (b.y >> 20u) & 0x7ffu;
  let aZ = ((a.y & 0xfffffu) | a.x) == 0u;
  let bZ = ((b.y & 0xfffffu) | b.x) == 0u;
  let zs = (a.y ^ b.y) >> 31u;
  if (ae == 0x7ffu || be == 0x7ffu) {
    if ((ae == 0x7ffu && !aZ) || (be == 0x7ffu && !bZ)) { return _d_nan2(a, b); }
    if ((ae == 0u && aZ) || (be == 0u && bZ)) { return vec2<u32>(0u, 0xfff80000u); }
    return vec2<u32>(0u, (zs << 31u) | 0x7ff00000u);
  }
  if ((ae == 0u && aZ) || (be == 0u && bZ)) { return vec2<u32>(0u, zs << 31u); }
  let na = _d_norm(a);
  let nb = _d_norm(b);
  var ze = na.e + nb.e - 0x3ff;
  let p = _u64_mul128(_u64_shl(na.sig, 10u), _u64_shl(nb.sig, 11u));
  var z = vec2<u32>(p.z, p.w);
  if ((p.x | p.y) != 0u) { z.x = z.x | 1u; }
  if ((z.y & 0x40000000u) == 0u) {
    z = _u64_shl(z, 1u);
    ze = ze - 1;
  }
  return _d_rpack(zs, ze, z);
}"#,
    },
    LibFn {
        name: "_d_div",
        deps: &["_d_norm", "_u64_shl", "_u64_sub", "_u64_lt", "_d_rpack", "_d_nan2"],
        code: r#"fn _d_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let ae = (a.y >> 20u) & 0x7ffu;
  let be = (b.y >> 20u) & 0x7ffu;
  let aZ = ((a.y & 0xfffffu) | a.x) == 0u;
  let bZ = ((b.y & 0xfffffu) | b.x) == 0u;
  let zs = (a.y ^ b.y) >> 31u;
  if (ae == 0x7ffu) {
    if (!aZ || (be == 0x7ffu && !bZ)) { return _d_nan2(a, b); }
    if (be == 0x7ffu) { return vec2<u32>(0u, 0xfff80000u); }
    return vec2<u32>(0u, (zs << 31u) | 0x7ff00000u);
  }
  if (be == 0x7ffu) {
    if (!bZ) { return _d_nan2(a, b); }
    return vec2<u32>(0u, zs << 31u);
  }
  if (be == 0u && bZ) {
    if (ae == 0u && aZ) { return vec2<u32>(0u, 0xfff80000u); }
    return vec2<u32>(0u, (zs << 31u) | 0x7ff00000u);
  }
  if (ae == 0u && aZ) { return vec2<u32>(0u, zs << 31u); }
  let na = _d_norm(a);
  let nb = _d_norm(b);
  var ze = na.e - nb.e + 0x3fe;
  var r = na.sig;
  let m = nb.sig;
  if (_u64_lt(r, m)) {
    r = _u64_shl(r, 1u);
    ze = ze - 1;
  }
  // Restoring division: 56 quotient bits, the first one is 1.
  var q = vec2<u32>(0u, 0u);
  for (var i = 0u; i < 56u; i = i + 1u) {
    q = _u64_shl(q, 1u);
    if (!_u64_lt(r, m)) {
      r = _u64_sub(r, m);
      q.x = q.x | 1u;
    }
    r = _u64_shl(r, 1u);
  }
  var z = _u64_shl(q, 7u);
  if ((r.x | r.y) != 0u) { z.x = z.x | 1u; }
  return _d_rpack(zs, ze, z);
}"#,
    },
    LibFn {
        name: "_d_sqrt",
        deps: &["_d_norm", "_u64_shl", "_u64_shr", "_u64_sub", "_u64_lt", "_d_rpack", "_d_nan2"],
        code: r#"fn _d_sqrt(a: vec2<u32>) -> vec2<u32> {
  let ae = (a.y >> 20u) & 0x7ffu;
  let aZ = ((a.y & 0xfffffu) | a.x) == 0u;
  let neg = (a.y >> 31u) != 0u;
  if (ae == 0x7ffu) {
    if (!aZ) { return _d_nan2(a, a); }
    if (!neg) { return a; }
    return vec2<u32>(0u, 0xfff80000u);
  }
  if (ae == 0u && aZ) { return a; }
  if (neg) { return vec2<u32>(0u, 0xfff80000u); }
  let na = _d_norm(a);
  var m = na.sig;
  var e = na.e - 0x3ff;
  if ((e & 1) != 0) {
    m = _u64_shl(m, 1u);
    e = e - 1;
  }
  // Digit-by-digit square root of m * 2^58 (56 result bits).
  var rem = vec2<u32>(0u, 0u);
  var root = vec2<u32>(0u, 0u);
  for (var i = 0; i < 56; i = i + 1) {
    var nb = 0u;
    let sh = 52 - 2 * i;
    if (sh >= 0) { nb = _u64_shr(m, u32(sh)).x & 3u; }
    rem = _u64_shl(rem, 2u);
    rem.x = rem.x | nb;
    var trial = _u64_shl(root, 2u);
    trial.x = trial.x | 1u;
    root = _u64_shl(root, 1u);
    if (!_u64_lt(rem, trial)) {
      rem = _u64_sub(rem, trial);
      root.x = root.x | 1u;
    }
  }
  var z = _u64_shl(root, 7u);
  if ((rem.x | rem.y) != 0u) { z.x = z.x | 1u; }
  return _d_rpack(0u, e / 2 + 0x3fe, z);
}"#,
    },
    LibFn {
        name: "_d_fma",
        deps: &["_d_norm", "_u64_mul128", "_d_rpack", "_d_nan2", "_d_isnan"],
        code: r#"fn _d_shr128j(v: vec4<u32>, n: u32) -> vec4<u32> {
  if (n == 0u) { return v; }
  if (n >= 128u) { return vec4<u32>(select(0u, 1u, (v.x | v.y | v.z | v.w) != 0u), 0u, 0u, 0u); }
  var w = v;
  var sticky = 0u;
  var k = n;
  while (k >= 32u) {
    sticky = sticky | w.x;
    w = vec4<u32>(w.y, w.z, w.w, 0u);
    k = k - 32u;
  }
  if (k > 0u) {
    sticky = sticky | (w.x << (32u - k));
    w = vec4<u32>((w.x >> k) | (w.y << (32u - k)), (w.y >> k) | (w.z << (32u - k)), (w.z >> k) | (w.w << (32u - k)), w.w >> k);
  }
  w.x = w.x | select(0u, 1u, sticky != 0u);
  return w;
}
fn _d_add128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  let x = a.x + b.x;
  var c = select(0u, 1u, x < a.x);
  let y0 = a.y + b.y;
  let y = y0 + c;
  c = select(0u, 1u, y0 < a.y) + select(0u, 1u, y < y0);
  let z0 = a.z + b.z;
  let z = z0 + c;
  c = select(0u, 1u, z0 < a.z) + select(0u, 1u, z < z0);
  return vec4<u32>(x, y, z, a.w + b.w + c);
}
fn _d_sub128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  return _d_add128(_d_add128(a, ~b), vec4<u32>(1u, 0u, 0u, 0u));
}
fn _d_lt128(a: vec4<u32>, b: vec4<u32>) -> bool {
  if (a.w != b.w) { return a.w < b.w; }
  if (a.z != b.z) { return a.z < b.z; }
  if (a.y != b.y) { return a.y < b.y; }
  return a.x < b.x;
}
fn _d_fma(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
  let ae = (a.y >> 20u) & 0x7ffu;
  let be = (b.y >> 20u) & 0x7ffu;
  let ce = (c.y >> 20u) & 0x7ffu;
  let aZ = ((a.y & 0xfffffu) | a.x) == 0u;
  let bZ = ((b.y & 0xfffffu) | b.x) == 0u;
  let cZ = ((c.y & 0xfffffu) | c.x) == 0u;
  if (_d_isnan(a) || _d_isnan(b) || _d_isnan(c)) { return _d_nan2(_d_nan2(a, b), c); }
  let ps = (a.y ^ b.y) >> 31u;
  let cs = c.y >> 31u;
  let a0 = ae == 0u && aZ;
  let b0 = be == 0u && bZ;
  let c0 = ce == 0u && cZ;
  if (ae == 0x7ffu || be == 0x7ffu) {
    // Infinite product (inf * 0 is invalid); inf + (-inf) is invalid.
    if (a0 || b0 || (ce == 0x7ffu && cs != ps)) { return vec2<u32>(0u, 0xfff80000u); }
    return vec2<u32>(0u, (ps << 31u) | 0x7ff00000u);
  }
  if (ce == 0x7ffu) { return c; }
  if (a0 || b0) {
    // Zero product: exactly c, or a signed zero (+0 unless both zeros are negative).
    if (c0) { return vec2<u32>(0u, (ps & cs) << 31u); }
    return c;
  }
  let na = _d_norm(a);
  let nb = _d_norm(b);
  var nc = _DNorm(vec2<u32>(0u, 0u), na.e + nb.e - 0x3ff);
  if (!c0) { nc = _d_norm(c); }
  // Exact product (leading bit 104 or 105) shifted left by 20: P * 2^(pe - 0x3ff - 124).
  let pp = _u64_mul128(na.sig, nb.sig);
  var P = vec4<u32>(pp.x << 20u, (pp.y << 20u) | (pp.x >> 12u), (pp.z << 20u) | (pp.y >> 12u), (pp.w << 20u) | (pp.z >> 12u));
  let pe = na.e + nb.e - 0x3ff;
  // Addend significand (leading bit 52) shifted left by 72: C * 2^(nc.e - 0x3ff - 124).
  var C = vec4<u32>(0u, 0u, nc.sig.x << 8u, (nc.sig.y << 8u) | (nc.sig.x >> 24u));
  var e = pe;
  // (A zero addend has C = 0 at the product's exponent: the sum is the exact product, rounded once.)
  let d = pe - nc.e;
  if (d > 0) {
    C = _d_shr128j(C, u32(min(d, 200)));
  } else if (d < 0) {
    P = _d_shr128j(P, u32(min(-d, 200)));
    e = nc.e;
  }
  var R: vec4<u32>;
  var rs = ps;
  if (ps == cs) {
    R = _d_add128(P, C);
  } else if (_d_lt128(P, C)) {
    R = _d_sub128(C, P);
    rs = cs;
  } else {
    R = _d_sub128(P, C);
  }
  if ((R.x | R.y | R.z | R.w) == 0u) { return vec2<u32>(0u, 0u); }
  var lz: u32;
  if (R.w != 0u) { lz = countLeadingZeros(R.w); }
  else if (R.z != 0u) { lz = 32u + countLeadingZeros(R.z); }
  else if (R.y != 0u) { lz = 64u + countLeadingZeros(R.y); }
  else { lz = 96u + countLeadingZeros(R.x); }
  // Move the leading bit to bit 126 (bit 62 of the upper 64 bits); the rest is sticky.
  let sh = i32(lz) - 1;
  if (sh > 0) {
    var k = u32(sh);
    while (k >= 32u) {
      R = vec4<u32>(0u, R.x, R.y, R.z);
      k = k - 32u;
    }
    if (k > 0u) {
      R = vec4<u32>(R.x << k, (R.y << k) | (R.x >> (32u - k)), (R.z << k) | (R.y >> (32u - k)), (R.w << k) | (R.z >> (32u - k)));
    }
  } else if (sh < 0) {
    R = _d_shr128j(R, u32(-sh));
  }
  var z = vec2<u32>(R.z, R.w);
  if ((R.x | R.y) != 0u) { z.x = z.x | 1u; }
  return _d_rpack(rs, e - sh + 1, z);
}"#,
    },
    LibFn {
        name: "_d_eq",
        deps: &["_d_isnan"],
        code: r#"fn _d_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
  if (_d_isnan(a) || _d_isnan(b)) { return false; }
  return (a.x == b.x && a.y == b.y) || (((a.y | b.y) & 0x7fffffffu) == 0u && (a.x | b.x) == 0u);
}"#,
    },
    LibFn {
        name: "_d_lt",
        deps: &["_d_isnan", "_u64_lt"],
        code: r#"fn _d_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  if (_d_isnan(a) || _d_isnan(b)) { return false; }
  let as_ = a.y >> 31u;
  let bs_ = b.y >> 31u;
  if (as_ != bs_) { return as_ != 0u && (((a.y | b.y) & 0x7fffffffu) | a.x | b.x) != 0u; }
  if (as_ != 0u) { return _u64_lt(b, a); }
  return _u64_lt(a, b);
}"#,
    },
    LibFn {
        name: "_d_le",
        deps: &["_d_isnan", "_u64_lt"],
        code: r#"fn _d_le(a: vec2<u32>, b: vec2<u32>) -> bool {
  if (_d_isnan(a) || _d_isnan(b)) { return false; }
  let as_ = a.y >> 31u;
  let bs_ = b.y >> 31u;
  if (as_ != bs_) { return as_ != 0u || (((a.y | b.y) & 0x7fffffffu) | a.x | b.x) == 0u; }
  if (a.x == b.x && a.y == b.y) { return true; }
  if (as_ != 0u) { return _u64_lt(b, a); }
  return _u64_lt(a, b);
}"#,
    },
    LibFn {
        name: "_d_from_f32",
        deps: &[],
        code: r#"fn _d_from_f32(f: f32) -> vec2<u32> {
  let u = bitcast<u32>(f);
  let s = u & 0x80000000u;
  let e = (u >> 23u) & 0xffu;
  var m = u & 0x7fffffu;
  if (e == 0xffu) {
    if (m != 0u) { return vec2<u32>(m << 29u, s | 0x7ff80000u | (m >> 3u)); }
    return vec2<u32>(0u, s | 0x7ff00000u);
  }
  if (e == 0u) {
    if (m == 0u) { return vec2<u32>(0u, s); }
    let sc = countLeadingZeros(m) - 8u;
    m = (m << sc) & 0x7fffffu;
    return vec2<u32>(m << 29u, s | ((897u - sc) << 20u) | (m >> 3u));
  }
  return vec2<u32>(m << 29u, s | ((e + 896u) << 20u) | (m >> 3u));
}"#,
    },
    LibFn {
        name: "_w_hr",
        deps: &[],
        code: r#"fn _w_hr(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  if (a >= 0x7f800000u) { return x; }
  if (a >= 0x477ff000u) { return bitcast<f32>(s | 0x7f800000u); }
  if (a >= 0x38800000u) { return bitcast<f32>(s | ((a + 0xfffu + ((a >> 13u) & 1u)) & 0xffffe000u)); }
  let q = round(bitcast<f32>(a) * 16777216.0f);
  return bitcast<f32>(s | bitcast<u32>(q * 5.9604644775390625e-8f));
}"#,
    },
    LibFn {
        name: "_w_dhr",
        deps: &["_w_hr"],
        code: r#"fn _w_dhr(d: vec2<u32>) -> f32 {
  let s = d.y & 0x80000000u;
  let e = i32((d.y >> 20u) & 0x7ffu) - 1023;
  if (e == 1024) { return bitcast<f32>(select(s | 0x7f800000u, 0x7fc00000u, ((d.y & 0xfffffu) | d.x) != 0u)); }
  if (e >= 16) { return bitcast<f32>(s | 0x7f800000u); }
  if (e < -26) { return bitcast<f32>(s); }
  var m = ((d.y & 0xfffffu) << 3u) | (d.x >> 29u);
  if ((d.x & 0x1fffffffu) != 0u) { m = m | 1u; }
  return _w_hr(bitcast<f32>(s | (u32(e + 127) << 23u) | m));
}"#,
    },
    LibFn {
        name: "_w_dhodd",
        deps: &[],
        code: r#"fn _w_dhodd(d: vec2<u32>) -> f32 {
  let s = d.y & 0x80000000u;
  let e = i32((d.y >> 20u) & 0x7ffu) - 1023;
  if (e == 1024) { return bitcast<f32>(select(s | 0x7f800000u, 0x7fc00000u, ((d.y & 0xfffffu) | d.x) != 0u)); }
  if (e >= 128) { return bitcast<f32>(s | 0x7f7fffffu); }
  if (e < -26) { return bitcast<f32>(s); }
  var m = ((d.y & 0xfffffu) << 3u) | (d.x >> 29u);
  if ((d.x & 0x1fffffffu) != 0u) { m = m | 1u; }
  return bitcast<f32>(s | (u32(e + 127) << 23u) | m);
}"#,
    },
    LibFn {
        name: "_d_to_f32",
        deps: &[],
        code: r#"fn _d_to_f32(a: vec2<u32>) -> f32 {
  let s = a.y & 0x80000000u;
  let e = i32((a.y >> 20u) & 0x7ffu);
  let fh = a.y & 0xfffffu;
  if (e == 0x7ff) {
    if ((fh | a.x) != 0u) { return bitcast<f32>(s | 0x7fc00000u | (fh << 3u)); }
    return bitcast<f32>(s | 0x7f800000u);
  }
  if (e == 0) { return bitcast<f32>(s); }
  // 32-bit significand with the implicit bit at bit 30 and 7 rounding bits (SoftFloat float32 rounding).
  var z = 0x40000000u | (fh << 10u) | (a.x >> 22u);
  if ((a.x & 0x3fffffu) != 0u) { z = z | 1u; }
  var ze = e - 897;
  if (ze >= 0xfd) {
    if (ze > 0xfd || z + 0x40u >= 0x80000000u) { return bitcast<f32>(s | 0x7f800000u); }
  }
  if (ze < 0) {
    let n = u32(-ze);
    if (n >= 32u) { z = select(0u, 1u, z != 0u); }
    else { z = (z >> n) | select(0u, 1u, (z << (32u - n)) != 0u); }
    ze = 0;
  }
  let rb = z & 0x7fu;
  z = (z + 0x40u) >> 7u;
  if (rb == 0x40u) { z = z & 0xfffffffeu; }
  if (z == 0u) { ze = 0; }
  return bitcast<f32>(s + (u32(ze) << 23u) + z);
}"#,
    },
    LibFn {
        name: "_d_from_u32",
        deps: &["_u64_shl"],
        code: r#"fn _d_from_u32(u: u32) -> vec2<u32> {
  if (u == 0u) { return vec2<u32>(0u, 0u); }
  let sc = countLeadingZeros(u);
  let m = _u64_shl(vec2<u32>(u, 0u), 21u + sc);
  return vec2<u32>(m.x, ((1054u - sc) << 20u) | (m.y & 0xfffffu));
}"#,
    },
    LibFn {
        name: "_d_from_i32",
        deps: &["_d_from_u32"],
        code: r#"fn _d_from_i32(i: i32) -> vec2<u32> {
  let u = bitcast<u32>(i);
  if (i < 0) {
    let r = _d_from_u32(0u - u);
    return vec2<u32>(r.x, r.y | 0x80000000u);
  }
  return _d_from_u32(u);
}"#,
    },
    LibFn {
        name: "_d_trunc_mag32",
        deps: &["_u64_shr"],
        code: r#"fn _d_trunc_mag32(a: vec2<u32>) -> u32 {
  let e = i32((a.y >> 20u) & 0x7ffu) - 0x3ff;
  if (e < 0) { return 0u; }
  if (e > 31) { return 0xffffffffu; }
  return _u64_shr(vec2<u32>(a.x, (a.y & 0xfffffu) | 0x00100000u), u32(52 - e)).x;
}"#,
    },
    LibFn {
        name: "_d_to_i32",
        deps: &["_d_trunc_mag32", "_d_isnan"],
        code: r#"fn _d_to_i32(a: vec2<u32>) -> i32 {
  if (_d_isnan(a)) { return 0i; }
  let m = _d_trunc_mag32(a);
  if ((a.y >> 31u) != 0u) {
    if (m >= 0x80000000u) { return i32(-2147483647) - 1i; }
    return -i32(m);
  }
  return i32(min(m, 0x7fffffffu));
}"#,
    },
    LibFn {
        name: "_d_to_u32",
        deps: &["_d_trunc_mag32", "_d_isnan"],
        code: r#"fn _d_to_u32(a: vec2<u32>) -> u32 {
  if (_d_isnan(a)) { return 0u; }
  let m = _d_trunc_mag32(a);
  if ((a.y >> 31u) != 0u) { return 0u; }
  return m;
}"#,
    },
    LibFn {
        name: "_d_trunc",
        deps: &[],
        code: r#"fn _d_trunc(a: vec2<u32>) -> vec2<u32> {
  let e = i32((a.y >> 20u) & 0x7ffu) - 0x3ff;
  if (e < 0) { return vec2<u32>(0u, a.y & 0x80000000u); }
  if (e >= 52) { return a; }
  let n = u32(52 - e);
  if (n >= 32u) { return vec2<u32>(0u, a.y & ~((1u << (n - 32u)) - 1u)); }
  return vec2<u32>(a.x & ~((1u << n) - 1u), a.y);
}"#,
    },
    LibFn {
        name: "_d_incmag",
        deps: &["_u64_add", "_u64_shl"],
        code: r#"fn _d_incmag(y: vec2<u32>) -> vec2<u32> {
  let e = i32((y.y >> 20u) & 0x7ffu) - 0x3ff;
  if (e < 0) { return vec2<u32>(0u, (y.y & 0x80000000u) | 0x3ff00000u); }
  return _u64_add(y, _u64_shl(vec2<u32>(1u, 0u), u32(52 - e)));
}"#,
    },
    LibFn {
        name: "_d_floor",
        deps: &["_d_trunc", "_d_incmag"],
        code: r#"fn _d_floor(a: vec2<u32>) -> vec2<u32> {
  let t = _d_trunc(a);
  if ((a.y >> 31u) != 0u && (t.x != a.x || t.y != a.y)) { return _d_incmag(t); }
  return t;
}"#,
    },
    LibFn {
        name: "_d_ceil",
        deps: &["_d_trunc", "_d_incmag"],
        code: r#"fn _d_ceil(a: vec2<u32>) -> vec2<u32> {
  let t = _d_trunc(a);
  if ((a.y >> 31u) == 0u && (t.x != a.x || t.y != a.y)) { return _d_incmag(t); }
  return t;
}"#,
    },
    LibFn {
        name: "_d_fract",
        deps: &["_d_floor", "_d_sub"],
        code: r#"fn _d_fract(a: vec2<u32>) -> vec2<u32> {
  return _d_sub(a, _d_floor(a));
}"#,
    },
    LibFn {
        name: "_d_mfrac",
        deps: &["_d_sub", "_d_isinf"],
        code: r#"fn _d_mfrac(a: vec2<u32>, w: vec2<u32>) -> vec2<u32> {
  let f = _d_sub(a, w);
  if (_d_isinf(a) || (((f.y & 0x7fffffffu) | f.x) == 0u)) { return vec2<u32>(0u, a.y & 0x80000000u); }
  return f;
}"#,
    },
    LibFn {
        name: "_d_round",
        deps: &["_d_trunc", "_d_incmag", "_u64_shr"],
        code: r#"fn _d_round(a: vec2<u32>) -> vec2<u32> {
  let e = i32((a.y >> 20u) & 0x7ffu) - 0x3ff;
  let s = a.y & 0x80000000u;
  if (e >= 52) { return a; }
  if (e < -1) { return vec2<u32>(0u, s); }
  if (e == -1) { return vec2<u32>(0u, s | 0x3ff00000u); }
  let t = _d_trunc(a);
  if ((_u64_shr(vec2<u32>(a.x, a.y & 0xfffffu), u32(51 - e)).x & 1u) != 0u) { return _d_incmag(t); }
  return t;
}"#,
    },
    LibFn {
        name: "_d_roundeven",
        deps: &["_d_trunc", "_d_incmag", "_u64_shr", "_u64_shl"],
        code: r#"fn _d_roundeven(a: vec2<u32>) -> vec2<u32> {
  let e = i32((a.y >> 20u) & 0x7ffu) - 0x3ff;
  let s = a.y & 0x80000000u;
  let m = vec2<u32>(a.x, a.y & 0xfffffu);
  if (e >= 52) { return a; }
  if (e < -1) { return vec2<u32>(0u, s); }
  if (e == -1) {
    if ((m.x | m.y) == 0u) { return vec2<u32>(0u, s); }
    return vec2<u32>(0u, s | 0x3ff00000u);
  }
  let t = _d_trunc(a);
  let p = u32(51 - e);
  let half = (_u64_shr(m, p).x & 1u) != 0u;
  let rest = _u64_shl(m, 64u - p);
  let odd = e == 0 || (_u64_shr(m, p + 1u).x & 1u) != 0u;
  if (half && ((rest.x | rest.y) != 0u || odd)) { return _d_incmag(t); }
  return t;
}"#,
    },
    LibFn {
        name: "_d_mod",
        deps: &["_d_sub", "_d_mul", "_d_floor", "_d_div"],
        code: r#"fn _d_mod(x: vec2<u32>, y: vec2<u32>) -> vec2<u32> {
  return _d_sub(x, _d_mul(y, _d_floor(_d_div(x, y))));
}"#,
    },
    LibFn {
        name: "_d_abs",
        deps: &[],
        code: r#"fn _d_abs(a: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x, a.y & 0x7fffffffu);
}"#,
    },
    LibFn {
        name: "_d_sign",
        deps: &["_d_isnan"],
        code: r#"fn _d_sign(a: vec2<u32>) -> vec2<u32> {
  if (_d_isnan(a)) { return vec2<u32>(0u, 0u); }
  if (((a.y & 0x7fffffffu) | a.x) == 0u) { return a; }
  return vec2<u32>(0u, (a.y & 0x80000000u) | 0x3ff00000u);
}"#,
    },
    LibFn {
        name: "_d_min",
        deps: &["_d_lt"],
        code: r#"fn _d_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (((a.y | b.y) & 0x7fffffffu) == 0u && (a.x | b.x) == 0u) { return vec2<u32>(0u, a.y | b.y); }
  return select(a, b, _d_lt(b, a));
}"#,
    },
    LibFn {
        name: "_d_max",
        deps: &["_d_lt"],
        code: r#"fn _d_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (((a.y | b.y) & 0x7fffffffu) == 0u && (a.x | b.x) == 0u) { return vec2<u32>(0u, a.y & b.y); }
  return select(a, b, _d_lt(a, b));
}"#,
    },
    LibFn {
        name: "_d_clamp",
        deps: &["_d_min", "_d_max"],
        code: r#"fn _d_clamp(x: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
  return _d_min(_d_max(x, lo), hi);
}"#,
    },
    LibFn {
        name: "_d_nmin",
        deps: &["_d_min", "_d_isnan"],
        code: r#"fn _d_nmin(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (_d_isnan(a)) { return b; }
  return _d_min(a, b);
}"#,
    },
    LibFn {
        name: "_d_nmax",
        deps: &["_d_max", "_d_isnan"],
        code: r#"fn _d_nmax(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (_d_isnan(a)) { return b; }
  return _d_max(a, b);
}"#,
    },
    LibFn {
        name: "_d_nclamp",
        deps: &["_d_nmin", "_d_nmax"],
        code: r#"fn _d_nclamp(x: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
  return _d_nmin(_d_nmax(x, lo), hi);
}"#,
    },
    LibFn {
        name: "_d_mix",
        deps: &["_d_add", "_d_sub", "_d_mul"],
        code: r#"fn _d_mix(x: vec2<u32>, y: vec2<u32>, a: vec2<u32>) -> vec2<u32> {
  return _d_add(_d_mul(x, _d_sub(vec2<u32>(0u, 0x3ff00000u), a)), _d_mul(y, a));
}"#,
    },
    LibFn {
        name: "_d_step",
        deps: &["_d_lt"],
        code: r#"fn _d_step(edge: vec2<u32>, x: vec2<u32>) -> vec2<u32> {
  return select(vec2<u32>(0u, 0x3ff00000u), vec2<u32>(0u, 0u), _d_lt(x, edge));
}"#,
    },
    LibFn {
        name: "_d_smoothstep",
        deps: &["_d_clamp", "_d_div", "_d_sub", "_d_mul"],
        code: r#"fn _d_smoothstep(e0: vec2<u32>, e1: vec2<u32>, x: vec2<u32>) -> vec2<u32> {
  let t = _d_clamp(_d_div(_d_sub(x, e0), _d_sub(e1, e0)), vec2<u32>(0u, 0u), vec2<u32>(0u, 0x3ff00000u));
  return _d_mul(_d_mul(t, t), _d_sub(vec2<u32>(0u, 0x40080000u), _d_mul(vec2<u32>(0u, 0x40000000u), t)));
}"#,
    },
    LibFn {
        name: "_d_inversesqrt",
        deps: &["_d_div", "_d_sqrt"],
        code: r#"fn _d_inversesqrt(a: vec2<u32>) -> vec2<u32> {
  return _d_div(vec2<u32>(0u, 0x3ff00000u), _d_sqrt(a));
}"#,
    },
    LibFn {
        name: "_d_frexp",
        deps: &["_d_norm"],
        code: r#"struct _DFrexp { fract: vec2<u32>, exp: i32 }
fn _d_frexp(a: vec2<u32>) -> _DFrexp {
  let e = (a.y >> 20u) & 0x7ffu;
  if (e == 0x7ffu || (((a.y & 0x7fffffffu) | a.x) == 0u)) { return _DFrexp(a, 0i); }
  let n = _d_norm(a);
  return _DFrexp(vec2<u32>(n.sig.x, (a.y & 0x80000000u) | 0x3fe00000u | (n.sig.y & 0xfffffu)), n.e - 0x3fe);
}"#,
    },
    LibFn {
        name: "_d_ldexp",
        deps: &["_d_norm", "_u64_shl", "_d_rpack"],
        code: r#"fn _d_ldexp(a: vec2<u32>, n: i32) -> vec2<u32> {
  let e = (a.y >> 20u) & 0x7ffu;
  if (e == 0x7ffu || (((a.y & 0x7fffffffu) | a.x) == 0u)) { return a; }
  let m = _d_norm(a);
  return _d_rpack(a.y >> 31u, m.e + clamp(n, -4000, 4000) - 1, _u64_shl(m.sig, 10u));
}"#,
    },
    LibFn {
        name: "_l_neg",
        deps: &[],
        code: r#"fn _l_neg(a: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(0u - a.x, 0u - a.y - select(0u, 1u, a.x != 0u));
}"#,
    },
    LibFn {
        name: "_l_mul",
        deps: &["_u32_mul64"],
        code: r#"fn _l_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let p = _u32_mul64(a.x, b.x);
  return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}"#,
    },
    LibFn {
        name: "_u64_divmod",
        deps: &["_u64_clz", "_u64_lt", "_u64_sub"],
        code: r#"fn _u64_divmod(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
  if ((b.x | b.y) == 0u) { return vec4<u32>(0xffffffffu, 0xffffffffu, a); }
  if ((a.y | b.y) == 0u) { return vec4<u32>(a.x / b.x, 0u, a.x % b.x, 0u); }
  if (_u64_lt(a, b)) { return vec4<u32>(0u, 0u, a); }
  var q = vec2<u32>(0u, 0u);
  var r = vec2<u32>(0u, 0u);
  let top = 63u - _u64_clz(a);
  for (var i = i32(top); i >= 0; i = i - 1) {
    let bit = select((a.x >> u32(i)) & 1u, (a.y >> u32(i - 32)) & 1u, i >= 32);
    r = vec2<u32>((r.x << 1u) | bit, (r.y << 1u) | (r.x >> 31u));
    if (!_u64_lt(r, b)) {
      r = _u64_sub(r, b);
      if (i >= 32) { q.y = q.y | (1u << u32(i - 32)); } else { q.x = q.x | (1u << u32(i)); }
    }
  }
  return vec4<u32>(q, r);
}"#,
    },
    LibFn {
        name: "_u64_div",
        deps: &["_u64_divmod"],
        code: r#"fn _u64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return _u64_divmod(a, b).xy;
}"#,
    },
    LibFn {
        name: "_u64_mod",
        deps: &["_u64_divmod"],
        code: r#"fn _u64_mod(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return _u64_divmod(a, b).zw;
}"#,
    },
    LibFn {
        name: "_l_abs",
        deps: &["_l_neg"],
        code: r#"fn _l_abs(a: vec2<u32>) -> vec2<u32> {
  return select(a, _l_neg(a), (a.y >> 31u) != 0u);
}"#,
    },
    LibFn {
        name: "_l_div",
        deps: &["_u64_divmod", "_l_abs", "_l_neg"],
        code: r#"fn _l_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let q = _u64_divmod(_l_abs(a), _l_abs(b)).xy;
  return select(q, _l_neg(q), ((a.y ^ b.y) >> 31u) != 0u);
}"#,
    },
    LibFn {
        name: "_l_mod",
        deps: &["_u64_divmod", "_l_abs", "_l_neg"],
        code: r#"fn _l_mod(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let r = _u64_divmod(_l_abs(a), _l_abs(b)).zw;
  return select(r, _l_neg(r), (a.y >> 31u) != 0u);
}"#,
    },
    LibFn {
        name: "_l_lt",
        deps: &[],
        code: r#"fn _l_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  return bitcast<i32>(a.y) < bitcast<i32>(b.y) || (a.y == b.y && a.x < b.x);
}"#,
    },
    LibFn {
        name: "_l_le",
        deps: &["_l_lt"],
        code: r#"fn _l_le(a: vec2<u32>, b: vec2<u32>) -> bool {
  return !_l_lt(b, a);
}"#,
    },
    LibFn {
        name: "_u64_le",
        deps: &["_u64_lt"],
        code: r#"fn _u64_le(a: vec2<u32>, b: vec2<u32>) -> bool {
  return !_u64_lt(b, a);
}"#,
    },
    LibFn {
        name: "_l_shl",
        deps: &[],
        code: r#"fn _l_shl(a: vec2<u32>, c: u32) -> vec2<u32> {
  let n = c & 63u;
  if (n == 0u) { return a; }
  if (n >= 32u) { return vec2<u32>(0u, a.x << (n - 32u)); }
  return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}"#,
    },
    LibFn {
        name: "_u64_ushr",
        deps: &[],
        code: r#"fn _u64_ushr(a: vec2<u32>, c: u32) -> vec2<u32> {
  let n = c & 63u;
  if (n == 0u) { return a; }
  if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }
  return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}"#,
    },
    LibFn {
        name: "_l_sar",
        deps: &[],
        code: r#"fn _l_sar(a: vec2<u32>, c: u32) -> vec2<u32> {
  let n = c & 63u;
  if (n == 0u) { return a; }
  let h = bitcast<i32>(a.y);
  if (n >= 32u) { return vec2<u32>(bitcast<u32>(h >> (n - 32u)), bitcast<u32>(h >> 31u)); }
  return vec2<u32>((a.x >> n) | (a.y << (32u - n)), bitcast<u32>(h >> n));
}"#,
    },
    LibFn {
        name: "_l_min",
        deps: &["_l_lt"],
        code: r#"fn _l_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return select(a, b, _l_lt(b, a));
}"#,
    },
    LibFn {
        name: "_l_max",
        deps: &["_l_lt"],
        code: r#"fn _l_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return select(a, b, _l_lt(a, b));
}"#,
    },
    LibFn {
        name: "_u64_min",
        deps: &["_u64_lt"],
        code: r#"fn _u64_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return select(a, b, _u64_lt(b, a));
}"#,
    },
    LibFn {
        name: "_u64_max",
        deps: &["_u64_lt"],
        code: r#"fn _u64_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return select(a, b, _u64_lt(a, b));
}"#,
    },
    LibFn {
        name: "_l_clamp",
        deps: &["_l_min", "_l_max"],
        code: r#"fn _l_clamp(x: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
  return _l_min(_l_max(x, lo), hi);
}"#,
    },
    LibFn {
        name: "_u64_clamp",
        deps: &["_u64_min", "_u64_max"],
        code: r#"fn _u64_clamp(x: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
  return _u64_min(_u64_max(x, lo), hi);
}"#,
    },
    LibFn {
        name: "_u64_popcnt",
        deps: &[],
        code: r#"fn _u64_popcnt(a: vec2<u32>) -> u32 {
  return countOneBits(a.x) + countOneBits(a.y);
}"#,
    },
    LibFn {
        name: "_u64_brev",
        deps: &[],
        code: r#"fn _u64_brev(a: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(reverseBits(a.y), reverseBits(a.x));
}"#,
    },
    // OpBitFieldUExtract / OpBitFieldSExtract / OpBitFieldInsert on 64-bit values (offset and count are 32-bit words).
    LibFn {
        name: "_u64_bfx",
        deps: &["_l_shl", "_u64_ushr"],
        code: r#"fn _u64_bfx(a: vec2<u32>, o: u32, c: u32) -> vec2<u32> {
  if (c == 0u) { return vec2<u32>(0u, 0u); }
  return _u64_ushr(_l_shl(a, 64u - o - c), 64u - c);
}"#,
    },
    LibFn {
        name: "_l_bfx",
        deps: &["_l_shl", "_l_sar"],
        code: r#"fn _l_bfx(a: vec2<u32>, o: u32, c: u32) -> vec2<u32> {
  if (c == 0u) { return vec2<u32>(0u, 0u); }
  return _l_sar(_l_shl(a, 64u - o - c), 64u - c);
}"#,
    },
    LibFn {
        name: "_u64_bfi",
        deps: &["_l_shl", "_u64_ushr"],
        code: r#"fn _u64_bfi(b: vec2<u32>, i: vec2<u32>, o: u32, c: u32) -> vec2<u32> {
  if (c == 0u) { return b; }
  let m = _l_shl(_u64_ushr(vec2<u32>(0xffffffffu, 0xffffffffu), 64u - c), o);
  return (b & ~m) | (_l_shl(i, o) & m);
}"#,
    },
    LibFn {
        name: "_l_sign",
        deps: &[],
        code: r#"fn _l_sign(a: vec2<u32>) -> vec2<u32> {
  if ((a.y >> 31u) != 0u) { return vec2<u32>(0xffffffffu, 0xffffffffu); }
  return vec2<u32>(select(0u, 1u, (a.x | a.y) != 0u), 0u);
}"#,
    },
    LibFn {
        name: "_l_from_i32",
        deps: &[],
        code: r#"fn _l_from_i32(x: i32) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(x), bitcast<u32>(x >> 31u));
}"#,
    },
    LibFn {
        name: "_u64_to_d_s",
        deps: &["_u64_shrj", "_d_nrpack"],
        code: r#"fn _u64_to_d_s(s: u32, m: vec2<u32>) -> vec2<u32> {
  if ((m.x | m.y) == 0u) { return vec2<u32>(0u, s << 31u); }
  if ((m.y >> 31u) != 0u) { return _d_nrpack(s, 0x43d, _u64_shrj(m, 1u)); }
  return _d_nrpack(s, 0x43c, m);
}"#,
    },
    LibFn {
        name: "_u64_to_d",
        deps: &["_u64_to_d_s"],
        code: r#"fn _u64_to_d(a: vec2<u32>) -> vec2<u32> {
  return _u64_to_d_s(0u, a);
}"#,
    },
    LibFn {
        name: "_l_to_d",
        deps: &["_u64_to_d_s", "_l_abs"],
        code: r#"fn _l_to_d(a: vec2<u32>) -> vec2<u32> {
  return _u64_to_d_s(a.y >> 31u, _l_abs(a));
}"#,
    },
    LibFn {
        name: "_u64_to_f_s",
        deps: &["_u64_clz", "_u64_shl"],
        code: r#"fn _u64_to_f_s(s: u32, m: vec2<u32>) -> f32 {
  if ((m.x | m.y) == 0u) { return bitcast<f32>(s << 31u); }
  let lz = _u64_clz(m);
  let n = _u64_shl(m, lz);
  var sig = n.y >> 8u;
  let rb = n.y & 0xffu;
  let sticky = n.x != 0u;
  if (rb > 0x80u || (rb == 0x80u && (sticky || (sig & 1u) != 0u))) { sig = sig + 1u; }
  // A carry out of the 24-bit significand bumps the exponent through the addition.
  return bitcast<f32>((s << 31u) + ((190u - lz) << 23u) + (sig - 0x800000u));
}"#,
    },
    LibFn {
        name: "_u64_to_f32",
        deps: &["_u64_to_f_s"],
        code: r#"fn _u64_to_f32(a: vec2<u32>) -> f32 {
  return _u64_to_f_s(0u, a);
}"#,
    },
    LibFn {
        name: "_l_to_f32",
        deps: &["_u64_to_f_s", "_l_abs"],
        code: r#"fn _l_to_f32(a: vec2<u32>) -> f32 {
  return _u64_to_f_s(a.y >> 31u, _l_abs(a));
}"#,
    },
    LibFn {
        name: "_d_trunc_mag64",
        deps: &["_u64_shl", "_u64_shr"],
        code: r#"fn _d_trunc_mag64(a: vec2<u32>) -> vec2<u32> {
  let e = i32((a.y >> 20u) & 0x7ffu) - 0x3ff;
  if (e < 0) { return vec2<u32>(0u, 0u); }
  if (e > 63) { return vec2<u32>(0xffffffffu, 0xffffffffu); }
  let sig = vec2<u32>(a.x, (a.y & 0xfffffu) | 0x00100000u);
  if (e >= 52) { return _u64_shl(sig, u32(e - 52)); }
  return _u64_shr(sig, u32(52 - e));
}"#,
    },
    LibFn {
        name: "_d_to_l",
        deps: &["_d_trunc_mag64", "_d_isnan", "_l_neg"],
        code: r#"fn _d_to_l(a: vec2<u32>) -> vec2<u32> {
  if (_d_isnan(a)) { return vec2<u32>(0u, 0u); }
  let m = _d_trunc_mag64(a);
  if ((a.y >> 31u) != 0u) {
    if ((m.y >> 31u) != 0u) { return vec2<u32>(0u, 0x80000000u); }
    return _l_neg(m);
  }
  if ((m.y >> 31u) != 0u) { return vec2<u32>(0xffffffffu, 0x7fffffffu); }
  return m;
}"#,
    },
    LibFn {
        name: "_d_to_u64",
        deps: &["_d_trunc_mag64", "_d_isnan", "_l_neg"],
        code: r#"fn _d_to_u64(a: vec2<u32>) -> vec2<u32> {
  if (_d_isnan(a)) { return vec2<u32>(0u, 0u); }
  let m = _d_trunc_mag64(a);
  if ((a.y >> 31u) != 0u) { return _l_neg(m); }
  return m;
}"#,
    },
    LibFn {
        name: "_l_addsat",
        deps: &["_u64_add"],
        code: r#"fn _l_addsat(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let s = _u64_add(a, b);
  if ((((a.y ^ s.y) & (b.y ^ s.y)) >> 31u) != 0u) { return select(vec2<u32>(0xffffffffu, 0x7fffffffu), vec2<u32>(0u, 0x80000000u), (a.y >> 31u) != 0u); }
  return s;
}"#,
    },
    LibFn {
        name: "_u64_addsat",
        deps: &["_u64_add", "_u64_lt"],
        code: r#"fn _u64_addsat(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let s = _u64_add(a, b);
  return select(s, vec2<u32>(0xffffffffu, 0xffffffffu), _u64_lt(s, a));
}"#,
    },
    LibFn {
        name: "_l_subsat",
        deps: &["_u64_sub"],
        code: r#"fn _l_subsat(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let d = _u64_sub(a, b);
  if ((((a.y ^ b.y) & (a.y ^ d.y)) >> 31u) != 0u) { return select(vec2<u32>(0xffffffffu, 0x7fffffffu), vec2<u32>(0u, 0x80000000u), (a.y >> 31u) != 0u); }
  return d;
}"#,
    },
    LibFn {
        name: "_u64_subsat",
        deps: &["_u64_sub", "_u64_lt"],
        code: r#"fn _u64_subsat(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return select(_u64_sub(a, b), vec2<u32>(0u, 0u), _u64_lt(a, b));
}"#,
    },
    LibFn {
        name: "_l_avg",
        deps: &["_u64_add", "_l_sar"],
        code: r#"fn _l_avg(a: vec2<u32>, b: vec2<u32>, r: u32) -> vec2<u32> {
  let low = select(a.x & b.x, a.x | b.x, r != 0u) & 1u;
  return _u64_add(_u64_add(_l_sar(a, 1u), _l_sar(b, 1u)), vec2<u32>(low, 0u));
}"#,
    },
    LibFn {
        name: "_u64_avg",
        deps: &["_u64_add", "_u64_ushr"],
        code: r#"fn _u64_avg(a: vec2<u32>, b: vec2<u32>, r: u32) -> vec2<u32> {
  let low = select(a.x & b.x, a.x | b.x, r != 0u) & 1u;
  return _u64_add(_u64_add(_u64_ushr(a, 1u), _u64_ushr(b, 1u)), vec2<u32>(low, 0u));
}"#,
    },
    LibFn {
        name: "_l_absdiff",
        deps: &["_u64_sub", "_l_min", "_l_max"],
        code: r#"fn _l_absdiff(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return _u64_sub(_l_max(a, b), _l_min(a, b));
}"#,
    },
    LibFn {
        name: "_u64_absdiff",
        deps: &["_u64_sub", "_u64_min", "_u64_max"],
        code: r#"fn _u64_absdiff(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return _u64_sub(_u64_max(a, b), _u64_min(a, b));
}"#,
    },
    LibFn {
        name: "_f_to_l",
        deps: &["_d_from_f32", "_d_to_l"],
        code: r#"fn _f_to_l(f: f32) -> vec2<u32> {
  return _d_to_l(_d_from_f32(f));
}"#,
    },
    LibFn {
        name: "_f_to_u64",
        deps: &["_d_from_f32", "_d_to_u64"],
        code: r#"fn _f_to_u64(f: f32) -> vec2<u32> {
  return _d_to_u64(_d_from_f32(f));
}"#,
    },
];

static INDEX: LazyLock<HashMap<&'static str, &'static LibFn>> =
    LazyLock::new(|| LIB.iter().map(|f| (f.name, f)).collect());

fn lookup(n: &str) -> Result<&'static LibFn> {
    INDEX.get(n).copied().ok_or_else(|| CompileError::internal(format!("internal: unknown fp64 helper {n}")))
}

/// All helper names (for tests).
pub fn fp64_library_names() -> Vec<&'static str> {
    LIB.iter().map(|f| f.name).collect()
}

/// WGSL source of a helper and all its dependencies (each once), in dependency order.
pub fn fp64_source(names: &[&str]) -> Result<String> {
    fn visit(n: &str, seen: &mut Vec<String>, out: &mut Vec<&'static str>) -> Result<()> {
        if seen.iter().any(|s| s == n) {
            return Ok(());
        }
        seen.push(n.to_string());
        let f = lookup(n)?;
        for d in f.deps {
            visit(d, seen, out)?;
        }
        out.push(f.code);
        Ok(())
    }
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for n in names {
        visit(n, &mut seen, &mut out)?;
    }
    Ok(out.join("\n"))
}

/// Receives each helper (dependencies first) emitted by `fp64_helper`; the translator implements it
/// (TS: `{ helper(name, text): string }`).
pub trait HelperSink {
    fn helper(&mut self, name: &str, text: &str) -> String;
}

/// Register a helper and its dependencies through a translator-like helper sink; returns `name`.
pub fn fp64_helper<'a>(sink: &mut dyn HelperSink, name: &'a str) -> Result<&'a str> {
    fn visit(sink: &mut dyn HelperSink, n: &str) -> Result<()> {
        let f = lookup(n)?;
        for d in f.deps {
            visit(sink, d)?;
        }
        sink.helper(n, f.code);
        Ok(())
    }
    visit(sink, name)?;
    Ok(name)
}
