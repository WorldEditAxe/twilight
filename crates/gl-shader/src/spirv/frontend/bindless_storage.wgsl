// The storage images and storage texel buffers of an array too long to have a binding or a record for each: their texels are in the device
// address arena for the draw or dispatch (see `bindless.rs`), and the descriptor (`_bl_t`) says where.
fn _bls_word(t: u32, x: u32, y: u32, z: u32, s: u32) -> vec2<u32> {
  let lt = vk_blt[t];
  let at = (z * vk_blt[t + 9u] + s) * vk_blt[t + 3u] * vk_blt[lt + 1u] + y * vk_blt[lt + 1u] + x * vk_blt[t + 15u];
  return vec2<u32>(vk_blt[lt] + (at >> 2u), (at & 3u) * 8u);
}
fn _bls_inside(t: u32, c: vec3<i32>, n: i32) -> bool {
  if (vk_blt[t] == 0u || n < 0 || n >= i32(max(vk_blt[t + 9u], 1u))) { return false; }
  let e = vec3<i32>(i32(vk_blt[t + 2u]), i32(vk_blt[t + 3u]), i32(max(vk_blt[t + 4u], vk_blt[t + 5u])));
  return all(c >= vec3<i32>(0)) && all(c < e);
}
fn _bls_load(t: u32, c: vec3<i32>, n: i32) -> vec4<u32> {
  if (!_bls_inside(t, c, n)) { return vec4<u32>(0u); }
  let w = _bls_word(t, u32(c.x), u32(c.y), u32(c.z), u32(n));
  return _bl_sw(t, _bls_decode(vk_blt[t + 1u] & 255u, w.x, w.y));
}
fn _bls_part(o: u32, b: u32, mask: u32, v: u32) {
  bda_and(o, ~(mask << b));
  bda_or(o, (v & mask) << b);
}
fn _bls_unorm(v: u32, m: f32) -> u32 { return u32(clamp(bitcast<f32>(v), 0.0f, 1.0f) * m + 0.5f); }
fn _bls_snorm(v: u32, m: f32) -> u32 { return bitcast<u32>(i32(round(clamp(bitcast<f32>(v), -1.0f, 1.0f) * m))); }
fn _bls_store(t: u32, c: vec3<i32>, n: i32, v: vec4<u32>) {
  if (!_bls_inside(t, c, n)) { return; }
  let w = _bls_word(t, u32(c.x), u32(c.y), u32(c.z), u32(n));
  let o = w.x;
  let b = w.y;
  switch vk_blt[t + 1u] & 255u {
    case 1u { _bls_part(o, b, 255u, _bls_unorm(v.x, 255.0f)); }
    case 2u { _bls_part(o, b, 255u, _bls_snorm(v.x, 127.0f)); }
    case 3u, 4u { _bls_part(o, b, 255u, v.x); }
    case 5u { _bls_part(o, b, 65535u, _bls_unorm(v.x, 255.0f) | (_bls_unorm(v.y, 255.0f) << 8u)); }
    case 6u { _bls_part(o, b, 65535u, (_bls_snorm(v.x, 127.0f) & 255u) | ((_bls_snorm(v.y, 127.0f) & 255u) << 8u)); }
    case 7u, 8u { _bls_part(o, b, 65535u, (v.x & 255u) | ((v.y & 255u) << 8u)); }
    case 9u { bda_st(o, pack4x8unorm(bitcast<vec4<f32>>(v))); }
    case 11u { bda_st(o, pack4x8snorm(bitcast<vec4<f32>>(v))); }
    case 12u, 13u { bda_st(o, (v.x & 255u) | ((v.y & 255u) << 8u) | ((v.z & 255u) << 16u) | (v.w << 24u)); }
    case 14u { bda_st(o, pack4x8unorm(bitcast<vec4<f32>>(v).bgra)); }
    case 16u, 17u { _bls_part(o, b, 65535u, v.x); }
    case 18u { _bls_part(o, b, 65535u, pack2x16float(vec2<f32>(bitcast<f32>(v.x), 0.0f))); }
    case 19u { _bls_part(o, b, 65535u, _bls_unorm(v.x, 65535.0f)); }
    case 20u { _bls_part(o, b, 65535u, _bls_snorm(v.x, 32767.0f)); }
    case 21u, 22u { bda_st(o, (v.x & 65535u) | (v.y << 16u)); }
    case 23u { bda_st(o, pack2x16float(bitcast<vec2<f32>>(v.xy))); }
    case 24u { bda_st(o, _bls_unorm(v.x, 65535.0f) | (_bls_unorm(v.y, 65535.0f) << 16u)); }
    case 25u { bda_st(o, (_bls_snorm(v.x, 32767.0f) & 65535u) | (_bls_snorm(v.y, 32767.0f) << 16u)); }
    case 26u, 27u { bda_st(o, (v.x & 65535u) | (v.y << 16u)); bda_st(o + 1u, (v.z & 65535u) | (v.w << 16u)); }
    case 28u { bda_st(o, pack2x16float(bitcast<vec2<f32>>(v.xy))); bda_st(o + 1u, pack2x16float(bitcast<vec2<f32>>(v.zw))); }
    case 29u { bda_st(o, _bls_unorm(v.x, 65535.0f) | (_bls_unorm(v.y, 65535.0f) << 16u)); bda_st(o + 1u, _bls_unorm(v.z, 65535.0f) | (_bls_unorm(v.w, 65535.0f) << 16u)); }
    case 30u { bda_st(o, (_bls_snorm(v.x, 32767.0f) & 65535u) | (_bls_snorm(v.y, 32767.0f) << 16u)); bda_st(o + 1u, (_bls_snorm(v.z, 32767.0f) & 65535u) | (_bls_snorm(v.w, 32767.0f) << 16u)); }
    case 31u, 32u, 33u { bda_st(o, v.x); }
    case 34u, 35u, 36u { bda_st(o, v.x); bda_st(o + 1u, v.y); }
    case 37u, 38u, 39u { bda_st(o, v.x); bda_st(o + 1u, v.y); bda_st(o + 2u, v.z); bda_st(o + 3u, v.w); }
    case 40u { bda_st(o, _bls_unorm(v.x, 1023.0f) | (_bls_unorm(v.y, 1023.0f) << 10u) | (_bls_unorm(v.z, 1023.0f) << 20u) | (_bls_unorm(v.w, 3.0f) << 30u)); }
    case 41u { bda_st(o, (v.x & 1023u) | ((v.y & 1023u) << 10u) | ((v.z & 1023u) << 20u) | (v.w << 30u)); }
    default {}
  }
}
