// The sampled images of a pipeline with more of them than WebGPU binds (descriptor indexing): their texels are words of one storage
// buffer (`vk_bl`), their descriptors records of another (`vk_blt`), and every lookup is made here. See `bindless.rs`.
fn _bl_t(k: u32, i: u32) -> u32 {
  if (i >= vk_blt[17u + 2u * k]) { return 0u; }
  return vk_blt[16u + 2u * k] + i * 16u;
}
fn _bl_s(k: u32, i: u32) -> u32 {
  if (i >= vk_blt[17u + 2u * k]) { return 0u; }
  return vk_blt[16u + 2u * k] + i * 12u;
}
fn _bl_b(k: u32, i: u32) -> u32 {
  if (i >= vk_blt[17u + 2u * k]) { return 0u; }
  return vk_blt[16u + 2u * k] + i * 2u;
}
fn _bl_f(v: f32) -> u32 { return bitcast<u32>(v); }
fn _bl_fv(v: vec4<f32>) -> vec4<u32> { return bitcast<vec4<u32>>(v); }
fn _bl_srgb(c: f32) -> f32 { if (c <= 0.04045f) { return c / 12.92f; } return pow((c + 0.055f) / 1.055f, 2.4f); }
fn _bl_sx8(v: u32) -> u32 { return bitcast<u32>(bitcast<i32>(v << 24u) >> 24u); }
fn _bl_sx16(v: u32) -> u32 { return bitcast<u32>(bitcast<i32>(v << 16u) >> 16u); }
fn _bl_uf11(v: u32, bits: u32) -> f32 {
  let e = i32(v >> (bits - 5u));
  let m = f32(v & ((1u << (bits - 5u)) - 1u)) / f32(1u << (bits - 5u));
  if (e == 0) { return m * exp2(-14.0f); }
  // (Through the value: a constant infinity or NaN is an error in WGSL.)
  if (e == 31) { return bitcast<f32>(0x7f800000u | ((v & ((1u << (bits - 5u)) - 1u)) << (23u - (bits - 5u)))); }
  return (1.0f + m) * exp2(f32(e - 15));
}
// The texel at the word `o`, `b` bits into it, of the format code `fmt`, as bits (floats as their bits).
fn _bl_decode(fmt: u32, o: u32, b: u32) -> vec4<u32> {
  let a = vk_bl[o] >> b;
  let z = vec4<u32>(0u, 0u, 0u, 0x3f800000u);
  let zi = vec4<u32>(0u, 0u, 0u, 1u);
  switch fmt {
    case 1u { return _bl_fv(vec4<f32>(f32(a & 255u) / 255.0f, 0.0f, 0.0f, 1.0f)); }
    case 2u { return _bl_fv(vec4<f32>(max(f32(bitcast<i32>(_bl_sx8(a))) / 127.0f, -1.0f), 0.0f, 0.0f, 1.0f)); }
    case 3u, 47u { return vec4<u32>(a & 255u, 0u, 0u, 1u); }
    case 4u { return vec4<u32>(_bl_sx8(a), 0u, 0u, 1u); }
    case 5u { let v = unpack4x8unorm(a); return _bl_fv(vec4<f32>(v.x, v.y, 0.0f, 1.0f)); }
    case 6u { let v = unpack4x8snorm(a); return _bl_fv(vec4<f32>(v.x, v.y, 0.0f, 1.0f)); }
    case 7u { return vec4<u32>(a & 255u, (a >> 8u) & 255u, 0u, 1u); }
    case 8u { return vec4<u32>(_bl_sx8(a), _bl_sx8(a >> 8u), 0u, 1u); }
    case 9u { return _bl_fv(unpack4x8unorm(a)); }
    case 10u { let v = unpack4x8unorm(a); return _bl_fv(vec4<f32>(_bl_srgb(v.x), _bl_srgb(v.y), _bl_srgb(v.z), v.w)); }
    case 11u { return _bl_fv(unpack4x8snorm(a)); }
    case 12u { return vec4<u32>(a & 255u, (a >> 8u) & 255u, (a >> 16u) & 255u, a >> 24u); }
    case 13u { return vec4<u32>(_bl_sx8(a), _bl_sx8(a >> 8u), _bl_sx8(a >> 16u), _bl_sx8(a >> 24u)); }
    case 14u { return _bl_fv(unpack4x8unorm(a).bgra); }
    case 15u { let v = unpack4x8unorm(a).bgra; return _bl_fv(vec4<f32>(_bl_srgb(v.x), _bl_srgb(v.y), _bl_srgb(v.z), v.w)); }
    case 16u { return vec4<u32>(a & 65535u, 0u, 0u, 1u); }
    case 17u { return vec4<u32>(_bl_sx16(a), 0u, 0u, 1u); }
    case 18u { return _bl_fv(vec4<f32>(unpack2x16float(a).x, 0.0f, 0.0f, 1.0f)); }
    case 19u, 45u { return _bl_fv(vec4<f32>(unpack2x16unorm(a).x, 0.0f, 0.0f, 1.0f)); }
    case 20u { return _bl_fv(vec4<f32>(unpack2x16snorm(a).x, 0.0f, 0.0f, 1.0f)); }
    case 21u { return vec4<u32>(a & 65535u, a >> 16u, 0u, 1u); }
    case 22u { return vec4<u32>(_bl_sx16(a), _bl_sx16(a >> 16u), 0u, 1u); }
    case 23u { let v = unpack2x16float(a); return _bl_fv(vec4<f32>(v.x, v.y, 0.0f, 1.0f)); }
    case 24u { let v = unpack2x16unorm(a); return _bl_fv(vec4<f32>(v.x, v.y, 0.0f, 1.0f)); }
    case 25u { let v = unpack2x16snorm(a); return _bl_fv(vec4<f32>(v.x, v.y, 0.0f, 1.0f)); }
    case 26u { let c = vk_bl[o + 1u]; return vec4<u32>(a & 65535u, a >> 16u, c & 65535u, c >> 16u); }
    case 27u { let c = vk_bl[o + 1u]; return vec4<u32>(_bl_sx16(a), _bl_sx16(a >> 16u), _bl_sx16(c), _bl_sx16(c >> 16u)); }
    case 28u { let u = unpack2x16float(a); let v = unpack2x16float(vk_bl[o + 1u]); return _bl_fv(vec4<f32>(u.x, u.y, v.x, v.y)); }
    case 29u { let u = unpack2x16unorm(a); let v = unpack2x16unorm(vk_bl[o + 1u]); return _bl_fv(vec4<f32>(u.x, u.y, v.x, v.y)); }
    case 30u { let u = unpack2x16snorm(a); let v = unpack2x16snorm(vk_bl[o + 1u]); return _bl_fv(vec4<f32>(u.x, u.y, v.x, v.y)); }
    case 31u, 32u { return vec4<u32>(a, 0u, 0u, 1u); }
    case 33u, 44u { return vec4<u32>(a, 0u, 0u, 0x3f800000u); }
    case 34u, 35u { return vec4<u32>(a, vk_bl[o + 1u], 0u, 1u); }
    case 36u { return vec4<u32>(a, vk_bl[o + 1u], 0u, 0x3f800000u); }
    case 37u, 38u, 39u { return vec4<u32>(a, vk_bl[o + 1u], vk_bl[o + 2u], vk_bl[o + 3u]); }
    case 40u { return _bl_fv(vec4<f32>(f32(a & 1023u) / 1023.0f, f32((a >> 10u) & 1023u) / 1023.0f, f32((a >> 20u) & 1023u) / 1023.0f, f32(a >> 30u) / 3.0f)); }
    case 41u { return vec4<u32>(a & 1023u, (a >> 10u) & 1023u, (a >> 20u) & 1023u, a >> 30u); }
    case 42u { return _bl_fv(vec4<f32>(_bl_uf11(a & 2047u, 11u), _bl_uf11((a >> 11u) & 2047u, 11u), _bl_uf11(a >> 22u, 10u), 1.0f)); }
    case 43u {
      let e = exp2(f32(i32(a >> 27u) - 24));
      return _bl_fv(vec4<f32>(f32(a & 511u) * e, f32((a >> 9u) & 511u) * e, f32((a >> 18u) & 511u) * e, 1.0f));
    }
    case 46u { return _bl_fv(vec4<f32>(f32(a & 0xffffffu) / 16777215.0f, 0.0f, 0.0f, 1.0f)); }
    default { return z * 0u; }
  }
}
// The texel (x, y) of the level `lv` of the image, slice or layer `z`, sample `s`, as the record `t` views it: bits, with the view's
// swizzle not applied. (`lv` and `z` count from the image's first.)
fn _bl_texel(t: u32, x: u32, y: u32, z: u32, lv: u32, s: u32) -> vec4<u32> {
  let lt = vk_blt[t];
  if (lt == 0u) { return vec4<u32>(0u); }
  let off = vk_blt[lt + 2u * lv];
  let pitch = vk_blt[lt + 2u * lv + 1u];
  let w1 = vk_blt[t + 1u];
  let h = max(vk_blt[t + 3u] >> lv, 1u);
  let row = (z * vk_blt[t + 9u] + s) * h + y;
  let at = row * pitch + x * vk_blt[t + 15u];
  let v = _bl_decode(w1 & 255u, off + (at >> 2u), (at & 3u) * 8u);
  // (A scaled format: a texture of integers a shader reads as floats.)
  if ((w1 & 256u) != 0u) { return _bl_fv(vec4<f32>(v)); }
  if ((w1 & 512u) != 0u) { return _bl_fv(vec4<f32>(bitcast<vec4<i32>>(v))); }
  return v;
}
fn _bl_int(t: u32) -> bool { return (vk_blt[t + 1u] & 1024u) != 0u; }
// The view's swizzle (3 bits a channel, from red; 4 zero, 5 one).
fn _bl_sw(t: u32, v: vec4<u32>) -> vec4<u32> {
  let sw = vk_blt[t + 10u];
  if ((sw & 4096u) == 0u) { return v; }
  let one = select(0x3f800000u, 1u, _bl_int(t));
  let a = array<u32, 6>(v.x, v.y, v.z, v.w, 0u, one);
  return vec4<u32>(a[sw & 7u], a[(sw >> 3u) & 7u], a[(sw >> 6u) & 7u], a[(sw >> 9u) & 7u]);
}
fn _bl_flags(s: u32) -> u32 { return vk_blt[s + 5u]; }
fn _bl_word1(s: u32) -> u32 { return vk_blt[s + 7u]; }
fn _bl_border(t: u32, s: u32) -> vec4<u32> {
  let b = vec4<u32>(vk_blt[s], vk_blt[s + 1u], vk_blt[s + 2u], vk_blt[s + 3u]);
  if (!_bl_int(t) || (_bl_flags(s) & 65536u) != 0u) { return b; }
  return vec4<u32>(bitcast<vec4<f32>>(b));
}
fn _bl_wrap(i: i32, n: i32, mode: u32) -> i32 {
  switch mode {
    case 0u { return ((i % n) + n) % n; }
    case 2u { let m = ((i % (2 * n)) + 2 * n) % (2 * n); if (m >= n) { return 2 * n - 1 - m; } return m; }
    case 3u { if (i < 0 || i >= n) { return -1; } return i; }
    default { return clamp(i, 0, n - 1); }
  }
}
fn _bl_dim(t: u32) -> u32 { return vk_blt[t + 11u] & 15u; }
// The extent of level `lv` of the image (x, y, z; 1 past the dimensions of the view's type).
fn _bl_ext(t: u32, lv: u32) -> vec3<i32> {
  return vec3<i32>(i32(max(vk_blt[t + 2u] >> lv, 1u)), i32(max(vk_blt[t + 3u] >> lv, 1u)), i32(max(vk_blt[t + 4u] >> lv, 1u)));
}
// Which face and where in it a direction points: (s, t, face), s and t from 0 to 1.
fn _bl_face(d: vec3<f32>) -> vec3<f32> {
  let a = abs(d);
  var sc: f32; var tc: f32; var ma: f32; var f: f32;
  if (a.x >= a.y && a.x >= a.z) {
    ma = a.x;
    if (d.x >= 0.0f) { f = 0.0f; sc = -d.z; tc = -d.y; } else { f = 1.0f; sc = d.z; tc = -d.y; }
  } else if (a.y >= a.z) {
    ma = a.y;
    if (d.y >= 0.0f) { f = 2.0f; sc = d.x; tc = d.z; } else { f = 3.0f; sc = d.x; tc = -d.z; }
  } else {
    ma = a.z;
    if (d.z >= 0.0f) { f = 4.0f; sc = d.x; tc = -d.y; } else { f = 5.0f; sc = -d.x; tc = -d.y; }
  }
  return vec3<f32>(0.5f * (sc / ma + 1.0f), 0.5f * (tc / ma + 1.0f), f);
}
fn _bl_cube_dir(f: i32, a: f32, b: f32) -> vec3<f32> {
  switch f {
    case 0 { return vec3<f32>(1.0f, -b, -a); }
    case 1 { return vec3<f32>(-1.0f, -b, a); }
    case 2 { return vec3<f32>(a, 1.0f, b); }
    case 3 { return vec3<f32>(a, -1.0f, -b); }
    case 4 { return vec3<f32>(a, -b, 1.0f); }
    default { return vec3<f32>(-a, -b, -1.0f); }
  }
}
// The texel `i` of the level `lv` of a view, layer `ly` of the view (a face of a cube counts as a layer), through the sampler's address
// modes: its border color past the edge. A cube's texels past the edge of a face are those of the next face.
fn _bl_at(t: u32, s: u32, i: vec3<i32>, ly: i32, lv: u32) -> vec4<u32> {
  let e = _bl_ext(t, lv);
  let w = _bl_word1(s);
  let dim = _bl_dim(t);
  var x = i.x; var y = i.y; var z = i.z; var l = ly;
  if (dim == 3u && (_bl_flags(s) & (1u << 25u)) == 0u && (x < 0 || y < 0 || x >= e.x || y >= e.y)) {
    let f = l % 6;
    let d = _bl_cube_dir(f, (2.0f * f32(x) + 1.0f) / f32(e.x) - 1.0f, (2.0f * f32(y) + 1.0f) / f32(e.y) - 1.0f);
    let q = _bl_face(d);
    x = clamp(i32(floor(q.x * f32(e.x))), 0, e.x - 1);
    y = clamp(i32(floor(q.y * f32(e.y))), 0, e.y - 1);
    l = l - f + i32(q.z);
  } else {
    x = _bl_wrap(x, e.x, u32(w) & 3u);
    if (dim != 0u) { y = _bl_wrap(y, e.y, (u32(w) >> 2u) & 3u); } else { y = 0; }
    if (dim == 2u) { z = _bl_wrap(z, e.z, (u32(w) >> 4u) & 3u); } else { z = l; }
    if (x < 0 || y < 0 || z < 0) { return _bl_border(t, s); }
  }
  if (dim == 3u) { z = l; }
  let base = i32(vk_blt[t + 8u]);
  if (dim != 2u) { z = z + base; }
  return _bl_sw(t, _bl_texel(t, u32(x), u32(y), u32(z), lv, 0u));
}
fn _bl_cmp(op: u32, r: f32, d: f32) -> f32 {
  var p = false;
  switch op {
    case 0u { p = false; }
    case 1u { p = r < d; }
    case 2u { p = r == d; }
    case 3u { p = r <= d; }
    case 4u { p = r > d; }
    case 5u { p = r != d; }
    case 6u { p = r >= d; }
    default { p = true; }
  }
  return select(0.0f, 1.0f, p);
}
// `c` in texels at the level; `lin` filters. The weighted average, or the reduction the sampler asks for, or the comparison against `r`.
// (One loop over the texels of the footprint and one read of a texel: the code of a lookup is inlined at each lookup of the shader, and
// a read of a texel for each filter took a driver's compiler minutes over a shader of hundreds of lookups.)
fn _bl_level(t: u32, s: u32, c: vec3<f32>, ly: i32, lv: u32, lin: bool, cub: bool, off: vec3<i32>, cmp: bool, r: f32) -> vec4<u32> {
  let dim = _bl_dim(t);
  let n3 = dim == 2u;
  let n1 = dim == 0u;
  let op = (_bl_word1(s) >> 10u) & 7u;
  let red = (_bl_flags(s) >> 20u) & 3u;
  var i0 = vec3<i32>(floor(c)) + off;
  var wx = vec4<f32>(1.0f, 0.0f, 0.0f, 0.0f);
  var wy = wx;
  var wz = wx;
  var n = vec3<i32>(1);
  if (lin && cub && !n3 && !n1) {
    let f = fract(c.xy - 0.5f);
    i0 = vec3<i32>(vec2<i32>(floor(c.xy - 0.5f)) + off.xy - vec2<i32>(1), 0);
    wx = _bl_cr(f.x);
    wy = _bl_cr(f.y);
    n = vec3<i32>(4, 4, 1);
  } else if (lin) {
    let f = fract(c - vec3<f32>(0.5f));
    i0 = vec3<i32>(floor(c - vec3<f32>(0.5f))) + off;
    wx = vec4<f32>(1.0f - f.x, f.x, 0.0f, 0.0f);
    n.x = 2;
    if (!n1) { wy = vec4<f32>(1.0f - f.y, f.y, 0.0f, 0.0f); n.y = 2; }
    if (n3) { wz = vec4<f32>(1.0f - f.z, f.z, 0.0f, 0.0f); n.z = 2; }
  }
  var acc = vec4<f32>(0.0f);
  var low = vec4<f32>(1e30f);
  var high = vec4<f32>(-1e30f);
  for (var k = 0; k < n.z; k = k + 1) {
    for (var b = 0; b < n.y; b = b + 1) {
      for (var a = 0; a < n.x; a = a + 1) {
        let bits = _bl_at(t, s, i0 + vec3<i32>(a, b, k), ly, lv);
        // (The texel of an integer image is not a float to be added: its bits are the answer.)
        if (n.x == 1 && !cmp) { return bits; }
        var v = bitcast<vec4<f32>>(bits);
        if (cmp) { v = vec4<f32>(_bl_cmp(op, r, v.x), 0.0f, 0.0f, 1.0f); }
        let wt = wx[a] * wy[b] * wz[k];
        acc = acc + v * wt;
        if (wt != 0.0f) { low = min(low, v); high = max(high, v); }
      }
    }
  }
  if (red == 1u) { return _bl_fv(low); }
  if (red == 2u) { return _bl_fv(high); }
  return _bl_fv(acc);
}
fn _bl_cr(a: f32) -> vec4<f32> {
  let a2 = a * a;
  let a3 = a2 * a;
  return vec4<f32>(-0.5f * a + a2 - 0.5f * a3, 1.0f - 2.5f * a2 + 1.5f * a3, 0.5f * a + 2.0f * a2 - 1.5f * a3, -0.5f * a2 + 0.5f * a3);
}
// The coordinates `c` in texels of the level, with the mirror-clamp modes; on a cube, the face takes the layer.
fn _bl_texcoord(t: u32, s: u32, c: vec3<f32>, lv: u32) -> vec3<f32> {
  let e = vec3<f32>(_bl_ext(t, lv));
  var q = c;
  let fl = _bl_flags(s);
  if ((fl & 128u) != 0u) { q.x = abs(q.x); }
  if ((fl & 256u) != 0u) { q.y = abs(q.y); }
  if ((fl & 512u) != 0u) { q.z = abs(q.z); }
  // (Unnormalized coordinates are in texels already.)
  if ((fl & (1u << 26u)) != 0u) { return q; }
  return q * e;
}
// A lookup at the level of detail `lam` (of the sampler's clamps already), of the coordinates `c`.
fn _bl_lam(t: u32, s: u32, c0: vec3<f32>, a: f32, lam: f32, off: vec3<i32>, cmp: bool, r: f32) -> vec4<u32> {
  let w = _bl_word1(s);
  let fl = _bl_flags(s);
  let dim = _bl_dim(t);
  let int_kind = _bl_int(t);
  let lin_m = !int_kind && (w & 64u) != 0u;
  let lin_n = !int_kind && (w & 128u) != 0u;
  let lin = select(lin_m, lin_n, lam > 0.0f);
  let cub = select((fl & (1u << 22u)) != 0u, (fl & (1u << 23u)) != 0u, lam > 0.0f);
  let levels = vk_blt[t + 6u];
  let base = vk_blt[t + 7u];
  let q = f32(levels) - 1.0f;
  let d = clamp(lam, 0.0f, q);
  let mode = (w >> 8u) & 3u;
  // (A view of several layers: the layer of the array coordinate, the nearest.)
  var ly = 0;
  let layers = i32(vk_blt[t + 5u]);
  var c = c0;
  if (dim == 3u) {
    let g = _bl_face(c0);
    c = vec3<f32>(g.x, g.y, 0.0f);
    ly = clamp(i32(floor(a + 0.5f)), 0, max(layers / 6, 1) - 1) * 6 + i32(g.z);
  } else if (dim != 2u) {
    ly = clamp(i32(floor(a + 0.5f)), 0, layers - 1);
  }
  var l0 = 0u;
  var count = 1;
  if (mode == 2u && !int_kind && q > 0.0f && fract(d) != 0.0f) {
    l0 = u32(floor(d));
    count = 2;
  } else if (mode != 0u) {
    l0 = min(u32(max(ceil(d + 0.5f) - 1.0f, 0.0f)), u32(q));
  }
  var v0 = vec4<u32>(0u);
  for (var n = 0; n < count; n = n + 1) {
    let lb = base + min(l0 + u32(n), u32(q));
    let v = _bl_level(t, s, _bl_texcoord(t, s, c, lb), ly, lb, lin, cub, off, cmp, r);
    if (n == 0) {
      v0 = v;
    } else {
      let red = (fl >> 20u) & 3u;
      let f0 = bitcast<vec4<f32>>(v0);
      let f1 = bitcast<vec4<f32>>(v);
      if (red == 1u) { return _bl_fv(min(f0, f1)); }
      if (red == 2u) { return _bl_fv(max(f0, f1)); }
      return _bl_fv(mix(f0, f1, fract(d)));
    }
  }
  return v0;
}
fn _bl_clamp_lod(s: u32, t: u32, l: f32, min_lod: f32) -> f32 {
  let bias = bitcast<f32>(vk_blt[s + 6u]);
  var v = clamp(l + bias, bitcast<f32>(vk_blt[s + 8u]), bitcast<f32>(vk_blt[s + 9u]));
  v = max(v, max(min_lod, bitcast<f32>(vk_blt[t + 12u])));
  return v;
}
fn _bl_rho(t: u32, c: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> vec2<f32> {
  let e = vec3<f32>(_bl_ext(t, vk_blt[t + 7u]));
  let dim = _bl_dim(t);
  var ax = dx * e;
  var ay = dy * e;
  if (dim == 3u) {
    let m = max(abs(c.x), max(abs(c.y), abs(c.z)));
    ax = dx * e.x * 0.5f / m;
    ay = dy * e.x * 0.5f / m;
  } else if (dim == 1u) {
    ax.z = 0.0f; ay.z = 0.0f;
  } else if (dim == 0u) {
    ax = vec3<f32>(ax.x, 0.0f, 0.0f); ay = vec3<f32>(ay.x, 0.0f, 0.0f);
  }
  return vec2<f32>(length(ax), length(ay));
}
// A lookup with gradients: the level of detail from them; with anisotropy, the samples along the longer one.
fn _bl_grad(t: u32, s: u32, c: vec3<f32>, a: f32, dx: vec3<f32>, dy: vec3<f32>, bias: f32, min_lod: f32, off: vec3<i32>, cmp: bool, r: f32) -> vec4<u32> {
  let rho = _bl_rho(t, c, dx, dy);
  let rmax = max(rho.x, rho.y);
  let rmin = min(rho.x, rho.y);
  let aniso = bitcast<f32>(vk_blt[s + 10u]);
  var n = 1.0f;
  if (aniso > 1.0f && rmin > 0.0f && rmax / rmin > 1.0f && _bl_dim(t) != 3u && !_bl_int(t)) { n = min(ceil(rmax / rmin), aniso); }
  var lam = -1000.0f;
  if (rmax > 0.0f) { lam = log2(rmax / n); }
  let l = _bl_clamp_lod(s, t, lam + bias, min_lod);
  let axis = select(dy, dx, rho.x >= rho.y);
  var acc = vec4<f32>(0.0f);
  for (var i = 0.0f; i < n; i = i + 1.0f) {
    let v = _bl_lam(t, s, c + axis * ((i + 0.5f) / n - 0.5f), a, l, off, cmp, r);
    if (n == 1.0f) { return v; }
    acc = acc + bitcast<vec4<f32>>(v);
  }
  return _bl_fv(acc / n);
}
fn _bl_lod(t: u32, s: u32, c: vec3<f32>, a: f32, l: f32, off: vec3<i32>, cmp: bool, r: f32) -> vec4<u32> {
  return _bl_lam(t, s, c, a, _bl_clamp_lod(s, t, l, 0.0f), off, cmp, r);
}
fn _bl_qlod(t: u32, s: u32, c: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> vec2<f32> {
  let rho = _bl_rho(t, c, dx, dy);
  let rmax = max(rho.x, rho.y);
  var lam = -1000.0f;
  if (rmax > 0.0f) { lam = log2(rmax); }
  let l = _bl_clamp_lod(s, t, lam, 0.0f);
  let q = f32(vk_blt[t + 6u]) - 1.0f;
  var d = clamp(l, 0.0f, q);
  if (((_bl_word1(s) >> 8u) & 3u) != 2u) { d = max(ceil(d + 0.5f) - 1.0f, 0.0f); }
  return vec2<f32>(d, lam);
}
fn _bl_gather(t: u32, s: u32, c0: vec3<f32>, a: f32, comp: u32, off: array<vec2<i32>, 4>, cmp: bool, r: f32, l: f32) -> vec4<u32> {
  let base = vk_blt[t + 7u];
  let lv = base + u32(clamp(l, 0.0f, f32(vk_blt[t + 6u]) - 1.0f));
  let op = (_bl_word1(s) >> 10u) & 7u;
  var ly = 0;
  var c = c0;
  let layers = i32(vk_blt[t + 5u]);
  if (_bl_dim(t) == 3u) {
    let g = _bl_face(c0);
    c = vec3<f32>(g.x, g.y, 0.0f);
    ly = clamp(i32(floor(a + 0.5f)), 0, max(layers / 6, 1) - 1) * 6 + i32(g.z);
  } else {
    ly = clamp(i32(floor(a + 0.5f)), 0, layers - 1);
  }
  let q = _bl_texcoord(t, s, c, lv);
  let i0 = vec2<i32>(floor(q.xy - vec2<f32>(0.5f)));
  let pick = array<vec2<i32>, 4>(vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(0, 0));
  var out = vec4<u32>(0u);
  for (var k = 0; k < 4; k = k + 1) {
    let i = i0 + pick[k] + off[k];
    let v = _bl_at(t, s, vec3<i32>(i, 0), ly, lv);
    if (cmp) {
      out[k] = bitcast<u32>(_bl_cmp(op, r, bitcast<f32>(v.x)));
    } else {
      out[k] = v[comp];
    }
  }
  return out;
}
// A fetch: `i` in the level `l` of the view, `ly` the layer of the view, `n` the sample. Out of the view: zeros.
fn _bl_fetch(t: u32, i: vec3<i32>, ly: i32, l: i32, n: i32) -> vec4<u32> {
  let levels = i32(vk_blt[t + 6u]);
  if (vk_blt[t] == 0u || l < 0 || l >= levels || n < 0 || n >= i32(max(vk_blt[t + 9u], 1u))) { return vec4<u32>(0u); }
  let lv = vk_blt[t + 7u] + u32(l);
  let e = _bl_ext(t, lv);
  let dim = _bl_dim(t);
  if (i.x < 0 || i.x >= e.x || (dim != 0u && (i.y < 0 || i.y >= e.y))) { return vec4<u32>(0u); }
  var z = 0u;
  if (dim == 2u) {
    if (i.z < 0 || i.z >= e.z) { return vec4<u32>(0u); }
    z = u32(i.z);
  } else {
    if (ly < 0 || ly >= i32(vk_blt[t + 5u])) { return vec4<u32>(0u); }
    z = u32(ly) + vk_blt[t + 8u];
  }
  return _bl_sw(t, _bl_texel(t, u32(i.x), u32(max(i.y, 0)), z, lv, u32(n)));
}
// The texel `i` of a texel buffer's element: rows of `vk_blt[t + 2]` texels.
fn _bl_fetch_buffer(t: u32, i: i32) -> vec4<u32> {
  let n = i32(vk_blt[t + 5u]);
  if (vk_blt[t] == 0u || i < 0 || i >= n) { return vec4<u32>(0u); }
  let row = vk_blt[t + 2u];
  return _bl_sw(t, _bl_texel(t, u32(i) % row, u32(i) / row, 0u, 0u, 0u));
}
fn _bl_size(t: u32, l: i32) -> vec4<i32> {
  if (vk_blt[t] == 0u) { return vec4<i32>(0); }
  let e = _bl_ext(t, vk_blt[t + 7u] + u32(max(l, 0)));
  var layers = i32(vk_blt[t + 5u]);
  if (_bl_dim(t) == 3u) { layers = layers / 6; }
  return vec4<i32>(e, layers);
}
