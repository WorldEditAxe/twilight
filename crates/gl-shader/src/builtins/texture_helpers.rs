//! WGSL helper generators for wrap, cube, border texel, manual gather / sample and LOD queries. Ports
//! `src/glsl/builtins/texture-helpers.ts`.
//!
//! Each `*_helper(tr)` registers its WGSL text(s) with `tr.helper(name, text)`. The WGSL texts are templates with
//! `@X@` placeholders (see `fill`; the TS interpolates with `${}`).

use crate::error::Result;
use crate::translator::stage_types::ShaderStage;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{vec, SamplerDim, SamplerType, SampledKind, ScalarKind, FLOAT};

use super::special::{parse_tex_name, TexBase, SAMPLER_DEFAULT_STATE};

/// Replace every `@KEY@` placeholder of `text`.
fn fill(text: &str, vars: &[(&str, &str)]) -> String {
    let mut s = text.to_string();
    for (k, v) in vars {
        s = s.replace(&format!("@{k}@"), v);
    }
    s
}

/// GL wrap of an integer texel coordinate (mode: 0 repeat, 1 clamp to edge, 2 mirrored repeat, 3 border -> -1,
/// 4 mirror clamp to edge). _w_wmode: the mode of axis a from the sampler state (p.w, p.y mirror clamp flags).
fn wrap_helper(tr: &mut Translator) -> Result<()> {
    tr.helper(
        "_w_wmode",
        "fn _w_wmode(st: _WSmpState, a: u32) -> i32 {
  if ((st.p.y & (128i << a)) != 0i) { return 4i; }
  return (st.p.w >> (2u * a)) & 3i;
}",
    );
    tr.helper(
        "_w_wrapc",
        "fn _w_wrapc(i: i32, n: i32, m: i32) -> i32 {
  switch m {
    case 1: { return clamp(i, 0i, n - 1i); }
    case 4: { return min(select(i, -1i - i, i < 0i), n - 1i); }
    case 2: { let n2 = 2i * n; let t = ((i % n2) + n2) % n2; return select(n2 - 1i - t, t, t < n); }
    case 3: { return select(-1i, i, i >= 0i && i < n); }
    default: { return ((i % n) + n) % n; }
  }
}",
    );
    Ok(())
}

/// Filter blend of two footprint values with weight f of b (ARB_texture_filter_minmax): mix() for the weighted
/// average; the component-wise minimum / maximum of the values with a nonzero weight for MIN / MAX. Nested over
/// the axes (and the two mipmap levels) this reduces over exactly the texels with a nonzero filter weight.
fn reduction_mix_helper(tr: &mut Translator) -> Result<()> {
    tr.helper(
        "_w_rmix",
        "fn _w_rmix(a: vec4<f32>, b: vec4<f32>, f: f32, st: _WSmpState) -> vec4<f32> {
  let m = (st.p.w >> 13u) & 3i;
  if (m == 0i) { return mix(a, b, f); }
  if (f <= 0.0f) { return a; }
  if (f >= 1.0f) { return b; }
  return select(max(a, b), min(a, b), m == 1i);
}",
    );
    Ok(())
}

/// Depth comparison (func: GL_NEVER + n) of reference r against texel value d.
fn compare_helper(tr: &mut Translator) -> Result<()> {
    tr.helper(
        "_w_cmpf",
        "fn _w_cmpf(r: f32, d: f32, f: i32) -> f32 {
  var b = true;
  switch f {
    case 0: { b = false; }
    case 1: { b = r < d; }
    case 2: { b = r == d; }
    case 3: { b = r <= d; }
    case 4: { b = r > d; }
    case 5: { b = r != d; }
    case 6: { b = r >= d; }
    default: {}
  }
  return select(0.0f, 1.0f, b);
}",
    );
    Ok(())
}

/// `coords` (an `n`-component vector) of a Vulkan sampler with `unnormalizedCoordinates` (flag 1024 of the sampler
/// state record): texel coordinates, divided by the size of level 0 of `tex` to normalized ones.
pub fn unnormalized_coords(tr: &mut Translator, n: u32, coords: &str, state: &str, tex: &str) -> String {
    tr.helper(
        &format!("_w_unorm{n}"),
        &format!(
            "fn _w_unorm{n}(c: vec{n}<f32>, f: i32, d: vec{n}<f32>) -> vec{n}<f32> {{
  if ((f & 1024) != 0) {{ return c / d; }}
  return c;
}}"
        ),
    );
    format!("_w_unorm{n}({coords}, {state}.p.y, vec{n}<f32>(textureDimensions({tex}, 0i)))")
}

/// Cube direction -> (s, t, face) in [0, 1]^2 x {0..5} (GL 4.6 table 8.19).
pub fn cube_uv_helper(tr: &mut Translator) -> Result<()> {
    tr.helper(
        "_w_cubeuv",
        "fn _w_cubeuv(d: vec3<f32>) -> vec3<f32> {
  let a = abs(d);
  var sc: f32; var tc: f32; var ma: f32; var face: f32;
  if (a.x >= a.y && a.x >= a.z) {
    ma = a.x;
    if (d.x > 0.0f) { face = 0.0f; sc = -d.z; tc = -d.y; } else { face = 1.0f; sc = d.z; tc = -d.y; }
  } else if (a.y >= a.z) {
    ma = a.y;
    if (d.y > 0.0f) { face = 2.0f; sc = d.x; tc = d.z; } else { face = 3.0f; sc = d.x; tc = -d.z; }
  } else {
    ma = a.z;
    if (d.z > 0.0f) { face = 4.0f; sc = d.x; tc = -d.y; } else { face = 5.0f; sc = -d.x; tc = -d.y; }
  }
  // A zero direction (undefined in GL) reads the center of the selected face, as hardware does, not NaN.
  if (ma == 0.0f) { ma = 1.0f; }
  return vec3<f32>((sc / ma + 1.0f) * 0.5f, (tc / ma + 1.0f) * 0.5f, face);
}",
    );
    Ok(())
}

/// Derivative of the cube face coordinates (s, t) along a direction derivative g (GL 4.6 section 8.13).
pub fn cube_duv_helper(tr: &mut Translator) -> Result<()> {
    tr.helper(
        "_w_cubeduv",
        "fn _w_cubeduv(d: vec3<f32>, g: vec3<f32>) -> vec2<f32> {
  let a = abs(d);
  var sc: f32; var tc: f32; var ma: f32; var dsc: f32; var dtc: f32; var dma: f32;
  if (a.x >= a.y && a.x >= a.z) {
    ma = d.x; dma = g.x; tc = -d.y; dtc = -g.y;
    if (d.x > 0.0f) { sc = -d.z; dsc = -g.z; } else { sc = d.z; dsc = g.z; }
  } else if (a.y >= a.z) {
    ma = d.y; dma = g.y; sc = d.x; dsc = g.x;
    if (d.y > 0.0f) { tc = d.z; dtc = g.z; } else { tc = -d.z; dtc = -g.z; }
  } else {
    ma = d.z; dma = g.z; tc = -d.y; dtc = -g.y;
    if (d.z > 0.0f) { sc = d.x; dsc = g.x; } else { sc = -d.x; dsc = -g.x; }
  }
  let m = abs(ma);
  let dm = sign(ma) * dma;
  return 0.5f * vec2<f32>(dsc * m - sc * dm, dtc * m - tc * dm) / (m * m);
}",
    );
    Ok(())
}

/// Non-seamless cube map filtering (GL 4.6 section 8.13 with TEXTURE_CUBE_MAP_SEAMLESS disabled): the face is
/// selected by the major axis, and the face's (s, t) are filtered like a 2D texture with the sampler's wrap modes
/// applied within the face. The faces are read with textureLoad from a 2D array view of the cube texture (one
/// face per layer: layer = face + 6 * cube), bound by the module variant that the context selects while seamless
/// filtering is off (see cubeFaceBinding in the linker: _wns_* / _wnsc_* / _wnsg_*). LOD selection follows
/// manualSampleHelper. Helpers:
///   _w_nsc_{f,d}(t, dir, layer, lambda, ref, state) -> vec4<f32> (f32 comparison result for depth)
///   _w_nsg_{f,d}(t, dir, layer, component, ref, state) -> vec4<f32>
pub fn ns_cube_helpers(tr: &mut Translator, depth: bool) -> Result<()> {
    let k = if depth { "d" } else { "f" };
    let name = format!("_w_nsc_{k}");
    let tex_t = if depth { "texture_depth_2d_array" } else { "texture_2d_array<f32>" };
    let r = if depth { "f32" } else { "vec4<f32>" };
    wrap_helper(tr)?;
    cube_uv_helper(tr)?;
    if depth {
        compare_helper(tr)?;
    }
    let val = |v: &str| if depth { format!("_w_cmpf(rf, {v}, (st.p.w >> 10u) & 7i)") } else { v.to_string() };
    // Wrap mode of axis a: GL_CLAMP takes the border color outside the face (its coordinate is clamped to [0, 1]),
    // GL_MIRROR_CLAMP_TO_EDGE mirrors once (its coordinate is clamped to [-1, 1]).
    tr.helper(
        "_w_nsc_mode",
        "fn _w_nsc_mode(st: _WSmpState, a: u32) -> i32 {
  if ((st.p.y & (16i << a)) != 0i) { return 3i; }
  return _w_wmode(st, a);
}",
    );
    // (Nearest filtering: GL_CLAMP is the edge clamp, table 8.28; the coordinate 1 is in the last texel, not the border.)
    tr.helper(
        "_w_nsc_near",
        "fn _w_nsc_near(u: vec2<f32>, n: i32, st: _WSmpState) -> vec2<i32> {
  var i = vec2<i32>(floor(u));
  for (var a = 0u; a < 2u; a++) {
    if ((st.p.y & (16i << a)) != 0i) { i[a] = min(i[a], n - 1i); }
  }
  return i;
}",
    );
    tr.helper(
        "_w_nsc_uv",
        "fn _w_nsc_uv(uv: vec2<f32>, st: _WSmpState) -> vec2<f32> {
  var r = uv;
  for (var a = 0u; a < 2u; a++) {
    if ((st.p.y & (16i << a)) != 0i) { r[a] = clamp(r[a], 0.0f, 1.0f); }
  }
  return r;
}",
    );
    let border = val(if depth { "st.border.x" } else { "st.border" });
    let load = val("textureLoad(t, w, ly, l)");
    // (Vulkan: a comparison by hand reads the next face where the sampler is seamless, past the edge of a face; the texel that
    // is not past the edge, or the one of a sampler that filters face by face, is the one of `@N@_x`.)
    let seamless = depth && tr.vulkan_env();
    let texel = if seamless { format!("{name}_x") } else { format!("{name}_t") };
    tr.helper(
        &texel,
        &fill(
            "fn @T@(t: @TEXT@, i: vec2<i32>, ly: i32, l: i32, rf: f32, st: _WSmpState) -> @R@ {
  let n = i32(textureDimensions(t, l).x);
  let w = vec2<i32>(_w_wrapc(i.x, n, _w_nsc_mode(st, 0u)), _w_wrapc(i.y, n, _w_nsc_mode(st, 1u)));
  if (any(w < vec2<i32>(0i))) { return @BORDER@; }
  return @LOAD@;
}",
            &[("T", &texel), ("TEXT", tex_t), ("R", r), ("BORDER", &border), ("LOAD", &load)],
        ),
    );
    if seamless {
        tr.helper(
            "_w_cubedir",
            "fn _w_cubedir(face: i32, s: vec2<f32>) -> vec3<f32> {
  switch face {
    case 0: { return vec3<f32>(1.0f, -s.y, -s.x); }
    case 1: { return vec3<f32>(-1.0f, -s.y, s.x); }
    case 2: { return vec3<f32>(s.x, 1.0f, s.y); }
    case 3: { return vec3<f32>(s.x, -1.0f, -s.y); }
    case 4: { return vec3<f32>(s.x, -s.y, 1.0f); }
    default: { return vec3<f32>(-s.x, -s.y, -1.0f); }
  }
}",
        );
        tr.helper(
            &format!("{name}_t"),
            &fill(
                "fn @N@_t(t: @TEXT@, i: vec2<i32>, ly: i32, l: i32, rf: f32, st: _WSmpState) -> @R@ {
  let n = i32(textureDimensions(t, l).x);
  var j = i;
  var f = ly;
  if ((st.p.y & 33554432i) == 0i && !(all(i >= vec2<i32>(0i)) && all(i < vec2<i32>(n)))) {
    let fc = _w_cubeuv(_w_cubedir(ly % 6i, (vec2<f32>(i) + vec2<f32>(0.5f)) * (2.0f / f32(n)) - vec2<f32>(1.0f)));
    j = clamp(vec2<i32>(fc.xy * f32(n)), vec2<i32>(0i), vec2<i32>(n - 1i));
    f = ly - ly % 6i + i32(fc.z);
  }
  return @N@_x(t, j, f, l, rf, st);
}",
                &[("N", &name), ("TEXT", tex_t), ("R", r)],
            ),
        );
    }
    let tap = |o: &str| format!("{name}_t(t, i0 + vec2<i32>({o}), ly, l, rf, st)");
    let mixed = format!(
        "mix(mix({}, {}, f.x), mix({}, {}, f.x), f.y)",
        tap("0i, 0i"),
        tap("1i, 0i"),
        tap("0i, 1i"),
        tap("1i, 1i")
    );
    // (Vulkan: the texels of the footprint are read by one loop, and the levels by another: the code of a lookup is inlined into
    // the shader at each one of them, and a shader with an array of cube shadow samplers took NVIDIA's compiler 4 GB.)
    let compact = tr.vulkan_env();
    tr.helper(
        &format!("{name}_l"),
        &fill(
            if compact {
                "fn @N@_l(t: @TEXT@, uv: vec2<f32>, ly: i32, l: i32, lin: bool, rf: f32, st: _WSmpState) -> @R@ {
  let u = uv * f32(textureDimensions(t, l).x);
  let b = u - vec2<f32>(0.5f);
  let i0 = vec2<i32>(floor(b));
  let f = b - floor(b);
  var cs: array<@R@, 4>;
  for (var q = 0i; q < select(1i, 4i, lin); q++) {
    cs[q] = @N@_t(t, select(_w_nsc_near(u, i32(textureDimensions(t, l).x), st), i0 + vec2<i32>(q & 1i, q / 2i), lin), ly, l, rf, st);
  }
  if (!lin) { return cs[0]; }
  return mix(mix(cs[0], cs[1], f.x), mix(cs[2], cs[3], f.x), f.y);
}"
            } else {
                "fn @N@_l(t: @TEXT@, uv: vec2<f32>, ly: i32, l: i32, lin: bool, rf: f32, st: _WSmpState) -> @R@ {
  let u = uv * f32(textureDimensions(t, l).x);
  if (!lin) { return @N@_t(t, _w_nsc_near(u, i32(textureDimensions(t, l).x), st), ly, l, rf, st); }
  let b = u - vec2<f32>(0.5f);
  let i0 = vec2<i32>(floor(b));
  let f = b - floor(b);
  return @MIXED@;
}"
            },
            &[("N", &name), ("TEXT", tex_t), ("R", r), ("MIXED", &mixed)],
        ),
    );
    // Vulkan magnifies at a level of detail up to 0 (GL: up to 0.5 for a linear magnification over nearest levels), and never
    // looks below the minimum level of the image view.
    let (threshold, lv, lvdecl) = if tr.vulkan_env() {
        ("0.0f", "lv", "\n  let lv = max(lam, st.l.w);")
    } else {
        ("select(0.0f, 0.5f, magLin && mip == 1i)", "lam", "")
    };
    let face = "let fc = _w_cubeuv(d);
  let ly = i32(fc.z) + 6i * clamp(layer, 0i, max(i32(textureNumLayers(t)) / 6i - 1i, 0i));
  let uv = _w_nsc_uv(fc.xy, st);";
    tr.helper(
        &name,
        &fill(
            if compact {
                "fn @N@(t: @TEXT@, d: vec3<f32>, layer: i32, lambda: f32, rf: f32, st: _WSmpState) -> @R@ {
  @FACE@
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);@LVDECL@
  let c = @C@;
  let q = f32(nl - 1i);
  var l0 = 0i;
  var l1 = 0i;
  var wl = 0.0f;
  var lin = select(magLin, minLin, lam > c);
  if (!(@LV@ <= c || mip == 0i || nl <= 1i)) {
    lin = minLin;
    if (mip == 1i) {
      l0 = i32(clamp(ceil(@LV@ + 0.5f) - 1.0f, 0.0f, q));
    } else {
      let lc = min(@LV@, q);
      l0 = i32(floor(lc));
      l1 = min(l0 + 1i, nl - 1i);
      wl = lc - floor(lc);
    }
  }
  var a = @R@(0.0f);
  for (var i = 0i; i < 2i; i++) {
    if (i == 1i && wl <= 0.0f) { break; }
    let r = @N@_l(t, uv, ly, select(l0, l1, i == 1i), lin, rf, st);
    a = select(r, mix(a, r, wl), i == 1i);
  }
  return a;
}"
            } else {
                "fn @N@(t: @TEXT@, d: vec3<f32>, layer: i32, lambda: f32, rf: f32, st: _WSmpState) -> @R@ {
  @FACE@
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);@LVDECL@
  let c = @C@;
  if (@LV@ <= c || mip == 0i || nl <= 1i) { return @N@_l(t, uv, ly, 0i, select(magLin, minLin, lam > c), rf, st); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return @N@_l(t, uv, ly, i32(clamp(ceil(@LV@ + 0.5f) - 1.0f, 0.0f, q)), minLin, rf, st); }
  let lc = min(@LV@, q);
  let d0 = i32(floor(lc));
  let a = @N@_l(t, uv, ly, d0, minLin, rf, st);
  if (lc == floor(lc)) { return a; }
  return mix(a, @N@_l(t, uv, ly, min(d0 + 1i, nl - 1i), minLin, rf, st), lc - floor(lc));
}"
            },
            &[("N", &name), ("TEXT", tex_t), ("R", r), ("FACE", face), ("C", threshold), ("LV", lv), ("LVDECL", lvdecl)],
        ),
    );
    let g = format!("_w_nsg_{k}");
    let comp = |o: &str| if depth { tap(o) } else { format!("{}[c]", tap(o)) };
    tr.helper(
        &g,
        &fill(
            if compact {
                // (The texels in the order of a gather: (0, 1), (1, 1), (1, 0), (0, 0).)
                "fn @G@(t: @TEXT@, d: vec3<f32>, layer: i32, c: i32, rf: f32, st: _WSmpState) -> vec4<f32> {
  @FACE@
  let l = 0i;
  let i0 = vec2<i32>(floor(uv * f32(textureDimensions(t, 0).x) - vec2<f32>(0.5f)));
  var r = vec4<f32>(0.0f);
  for (var q = 0i; q < 4i; q++) {
    r[q] = @N@_t(t, i0 + vec2<i32>(((q + 1i) >> 1u) & 1i, 1i - (q >> 1u)), ly, l, rf, st)@COMP@;
  }
  return r;
}"
            } else {
                "fn @G@(t: @TEXT@, d: vec3<f32>, layer: i32, c: i32, rf: f32, st: _WSmpState) -> vec4<f32> {
  @FACE@
  let l = 0i;
  let i0 = vec2<i32>(floor(uv * f32(textureDimensions(t, 0).x) - vec2<f32>(0.5f)));
  return vec4<f32>(@C1@, @C2@, @C3@, @C4@);
}"
            },
            &[
                ("G", &g),
                ("N", &name),
                ("TEXT", tex_t),
                ("FACE", face),
                ("COMP", if depth { "" } else { "[c]" }),
                ("C1", &comp("0i, 1i")),
                ("C2", &comp("1i, 1i")),
                ("C3", &comp("1i, 0i")),
                ("C4", &comp("0i, 0i")),
            ],
        ),
    );
    Ok(())
}

/// Non-seamless cube maps with stored border texels (compatibility cube map faces specified with a border, `border.rs`; GL 4.6
/// 8.13 with TEXTURE_CUBE_MAP_SEAMLESS disabled, 8.14.2): `ns_cube_helpers` with the texels past the edge of a face read from
/// the border store `b` (R32Float holding the depth in R for depth textures; slice level * 6 + face of the view from the base
/// level, texel (i + 1, j + 1)) where the wrap mode reaches the border (GL_CLAMP, CLAMP_TO_BORDER: table 8.28's
/// clamp(coord, -1, size)), compared to the reference by shadow samplers (GL 4.6 8.23). Used by the module variant that binds
/// the store (`cube_face_binding`). Helpers:
///   _w_nscb_{f,d}(t, b, dir, layer, lambda, ref, state) -> vec4<f32> (f32 comparison result for depth)
///   _w_nsgb_{f,d}(t, b, dir, layer, component, ref, state) -> vec4<f32>
pub fn ns_cube_border_helpers(tr: &mut Translator, depth: bool) -> Result<()> {
    ns_cube_helpers(tr, depth)?;
    let k = if depth { "d" } else { "f" };
    let name = format!("_w_nscb_{k}");
    let tex_t = if depth { "texture_depth_2d_array" } else { "texture_2d_array<f32>" };
    let r = if depth { "f32" } else { "vec4<f32>" };
    let val = |v: &str| if depth { format!("_w_cmpf(rf, {v}, (st.p.w >> 10u) & 7i)") } else { v.to_string() };
    let border = val(if depth { "st.border.x" } else { "st.border" });
    let bval = val(if depth { "bv.x" } else { "bv" });
    let load = val("textureLoad(t, w, ly, l)");
    tr.helper(
        &format!("{name}_t"),
        &fill(
            "fn @N@_t(t: @TEXT@, b: texture_2d_array<f32>, i: vec2<i32>, ly: i32, l: i32, rf: f32, st: _WSmpState) -> @R@ {
  let n = i32(textureDimensions(t, l).x);
  var w = vec2<i32>(0i);
  var edge = false;
  for (var a = 0u; a < 2u; a++) {
    let m = _w_nsc_mode(st, a);
    if (m == 3i) {
      w[a] = clamp(i[a], -1i, n);
      edge = edge || w[a] == -1i || w[a] == n;
    } else {
      w[a] = _w_wrapc(i[a], n, m);
    }
  }
  if (edge) {
    if ((st.p.y & 1024i) == 0i) { return @BORDER@; }
    let bv = textureLoad(b, w + vec2<i32>(1i), l * 6i + ly % 6i, 0i);
    return @BVAL@;
  }
  return @LOAD@;
}",
            &[("N", &name), ("TEXT", tex_t), ("R", r), ("BORDER", &border), ("BVAL", &bval), ("LOAD", &load)],
        ),
    );
    let tap = |o: &str| format!("{name}_t(t, b, i0 + vec2<i32>({o}), ly, l, rf, st)");
    let mixed = format!("mix(mix({}, {}, f.x), mix({}, {}, f.x), f.y)", tap("0i, 0i"), tap("1i, 0i"), tap("0i, 1i"), tap("1i, 1i"));
    tr.helper(
        &format!("{name}_l"),
        &fill(
            "fn @N@_l(t: @TEXT@, b: texture_2d_array<f32>, uv: vec2<f32>, ly: i32, l: i32, lin: bool, rf: f32, st: _WSmpState) -> @R@ {
  let u = uv * f32(textureDimensions(t, l).x);
  if (!lin) { return @N@_t(t, b, _w_nsc_near(u, i32(textureDimensions(t, l).x), st), ly, l, rf, st); }
  let c = u - vec2<f32>(0.5f);
  let i0 = vec2<i32>(floor(c));
  let f = c - floor(c);
  return @MIXED@;
}",
            &[("N", &name), ("TEXT", tex_t), ("R", r), ("MIXED", &mixed)],
        ),
    );
    let face = "let fc = _w_cubeuv(d);
  let ly = i32(fc.z) + 6i * clamp(layer, 0i, max(i32(textureNumLayers(t)) / 6i - 1i, 0i));
  let uv = _w_nsc_uv(fc.xy, st);";
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: @TEXT@, b: texture_2d_array<f32>, d: vec3<f32>, layer: i32, lambda: f32, rf: f32, st: _WSmpState) -> @R@ {
  @FACE@
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let c = select(0.0f, 0.5f, magLin && mip == 1i);
  if (lam <= c || mip == 0i || nl <= 1i) { return @N@_l(t, b, uv, ly, 0i, select(magLin, minLin, lam > c), rf, st); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return @N@_l(t, b, uv, ly, i32(clamp(ceil(lam + 0.5f) - 1.0f, 0.0f, q)), minLin, rf, st); }
  let lc = min(lam, q);
  let d0 = i32(floor(lc));
  let a = @N@_l(t, b, uv, ly, d0, minLin, rf, st);
  if (lc == floor(lc)) { return a; }
  return mix(a, @N@_l(t, b, uv, ly, min(d0 + 1i, nl - 1i), minLin, rf, st), lc - floor(lc));
}",
            &[("N", &name), ("TEXT", tex_t), ("R", r), ("FACE", face)],
        ),
    );
    let comp = |o: &str| {
        let t = format!("{name}_t(t, b, i0 + vec2<i32>({o}), ly, l, rf, st)");
        if depth {
            t
        } else {
            format!("{t}[c]")
        }
    };
    tr.helper(
        &format!("_w_nsgb_{k}"),
        &fill(
            "fn _w_nsgb_@K@(t: @TEXT@, b: texture_2d_array<f32>, d: vec3<f32>, layer: i32, c: i32, rf: f32, st: _WSmpState) -> vec4<f32> {
  @FACE@
  let l = 0i;
  let i0 = vec2<i32>(floor(uv * f32(textureDimensions(t, 0).x) - vec2<f32>(0.5f)));
  return vec4<f32>(@C1@, @C2@, @C3@, @C4@);
}",
            &[("K", k), ("TEXT", tex_t), ("FACE", face), ("C1", &comp("0i, 1i")), ("C2", &comp("1i, 1i")), ("C3", &comp("1i, 0i")), ("C4", &comp("0i, 0i"))],
        ),
    );
    Ok(())
}

/// Gathers (GL 4.6 8.14.1: the 2x2 footprint of LINEAR filtering in the base level, or in level `lv` of a gather at a
/// level of detail) of 2D / 2D array textures with stored border texels (compatibility images with a border,
/// `border.rs`): where the wrap mode reaches the border (GL_CLAMP, CLAMP_TO_BORDER: table 8.28's clamp(coord, -1, size)
/// for linear filtering; GL_CLAMP clamps the coordinate, offset included, to [0, size] first), the border texels are read
/// from the border store `b` (slice `lv`, or `lv * layers + layer` for arrays, levels counted from the view's base level
/// as `border_texel_helpers(_ext)` count them; texel (i + 1, j + 1); depth textures: R32Float, the depth in R), each
/// compared to the reference by a shadow gather (GL 4.6 8.23). Used by the module variant that binds the store
/// (`border_texel_binding`), by the constant-offset gathers (level 0) and the gathers made by hand (non-constant offsets,
/// textureGatherOffsets, a level of detail).
/// Helper: _w_btg_<2d|2da>_<f|d>(t, b, uv, layer, level, offset, component, ref, state) -> vec4<f32>. Returns the helper
/// name.
pub fn border_gather_helper(tr: &mut Translator, arrayed: bool, depth: bool) -> Result<String> {
    wrap_helper(tr)?;
    if depth {
        compare_helper(tr)?;
    }
    let name = format!("_w_btg_{}_{}", if arrayed { "2da" } else { "2d" }, if depth { "d" } else { "f" });
    let tex_t = match (arrayed, depth) {
        (false, false) => "texture_2d<f32>",
        (true, false) => "texture_2d_array<f32>",
        (false, true) => "texture_depth_2d",
        (true, true) => "texture_depth_2d_array",
    };
    let val = |v: &str| if depth { format!("_w_cmpf(rf, {v}, (st.p.w >> 10u) & 7i)") } else { format!("{v}[c]") };
    let border = val(if depth { "st.border.x" } else { "st.border" });
    let bval = val(if depth { "bv.x" } else { "bv" });
    let load = val(if arrayed { "textureLoad(t, w, ly, l)" } else { "textureLoad(t, w, l)" });
    let (slice, layer) = if arrayed { ("l * i32(textureNumLayers(t)) + ly", "clamp(ly0, 0i, i32(textureNumLayers(t)) - 1i)") } else { ("l", "ly0") };
    tr.helper(
        &format!("{name}_t"),
        &fill(
            "fn @N@_t(t: @TEXT@, b: texture_2d_array<f32>, i: vec2<i32>, ly: i32, l: i32, c: i32, rf: f32, st: _WSmpState) -> f32 {
  let sz = vec2<i32>(textureDimensions(t, l));
  var w = vec2<i32>(0i);
  var edge = false;
  for (var a = 0u; a < 2u; a++) {
    if ((st.p.y & (16i << a)) != 0i || ((st.p.w >> (2u * a)) & 3i) == 3i) {
      w[a] = clamp(i[a], -1i, sz[a]);
      edge = edge || w[a] == -1i || w[a] == sz[a];
    } else {
      w[a] = _w_wrapc(i[a], sz[a], _w_wmode(st, a));
    }
  }
  if (edge) {
    if ((st.p.y & 1024i) == 0i) { return @BORDER@; }
    let bv = textureLoad(b, w + vec2<i32>(1i), @SLICE@, 0i);
    return @BVAL@;
  }
  return @LOAD@;
}",
            &[("N", &name), ("TEXT", tex_t), ("BORDER", &border), ("BVAL", &bval), ("LOAD", &load), ("SLICE", slice)],
        ),
    );
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: @TEXT@, b: texture_2d_array<f32>, uv: vec2<f32>, ly0: i32, l: i32, off: vec2<i32>, c: i32, rf: f32, st: _WSmpState) -> vec4<f32> {
  let ly = @LAYER@;
  let sz = vec2<f32>(vec2<i32>(textureDimensions(t, l)));
  var u = uv * sz + vec2<f32>(off);
  for (var a = 0u; a < 2u; a++) {
    if ((st.p.y & (16i << a)) != 0i) { u[a] = clamp(u[a], 0.0f, sz[a]); }
  }
  let i0 = vec2<i32>(floor(u - vec2<f32>(0.5f)));
  return vec4<f32>(@N@_t(t, b, i0 + vec2<i32>(0i, 1i), ly, l, c, rf, st), @N@_t(t, b, i0 + vec2<i32>(1i, 1i), ly, l, c, rf, st),
    @N@_t(t, b, i0 + vec2<i32>(1i, 0i), ly, l, c, rf, st), @N@_t(t, b, i0, ly, l, c, rf, st));
}",
            &[("N", &name), ("TEXT", tex_t), ("LAYER", layer)],
        ),
    );
    Ok(name)
}

/// Texel borders (compatibility profile images specified with border = 1, GL 2.1 section 3.8.8): with GL_CLAMP
/// and CLAMP_TO_BORDER the filter footprint reaches the border texels (index -1 and N along those axes) instead
/// of the border color; CLAMP_TO_BORDER clamps the texel coordinate to [-1/2, N + 1/2] so that only border texels
/// (never the border color) are sampled beyond the edge. The interior is read from the texture, the border texels
/// from the border store `b` (layer = level, texel (i + 1, j + 1), interior unused), bound by the module variant
/// the context selects while such a sampler reaches stored border texels (see borderTexelBinding in the linker).
/// Helper: _w_bts{1,2}(t, b, uv, lambda, offset, state) -> vec4<f32> (before the swizzle). `dims` is 1 or 2.
pub fn border_texel_helpers(tr: &mut Translator, dims: u32) -> Result<()> {
    wrap_helper(tr)?;
    reduction_mix_helper(tr)?;
    let name = format!("_w_bts{dims}");
    let n = dims.to_string();
    let y1 = if dims == 2 { "1i" } else { "0i" };
    tr.helper(
        &format!("{name}_t"),
        &fill(
            "fn @N@_t(t: texture_2d<f32>, b: texture_2d_array<f32>, i: vec2<i32>, l: i32, st: _WSmpState) -> vec4<f32> {
  let sz = vec2<i32>(textureDimensions(t, l));
  var w = vec2<i32>(i.x, 0i);
  var edge = false;
  for (var a = 0u; a < @n@u; a++) {
    let m = (st.p.w >> (2u * a)) & 3i;
    if ((st.p.y & (16i << a)) != 0i || m == 3i) {
      if (i[a] < -1i || i[a] > sz[a]) { return st.border; }
      w[a] = i[a];
      edge = edge || i[a] == -1i || i[a] == sz[a];
    } else {
      w[a] = _w_wrapc(i[a], sz[a], _w_wmode(st, a));
    }
  }
  if (edge) {
    if ((st.p.y & 1024i) == 0i) { return st.border; }
    return textureLoad(b, w + vec2<i32>(1i, @Y1@), l, 0i);
  }
  return textureLoad(t, w, l);
}",
            &[("N", &name), ("n", &n), ("Y1", y1)],
        ),
    );
    let tap = |o: &str| format!("{name}_t(t, b, i0 + vec2<i32>({o}), l, st)");
    // Texel coordinates of level l: GL_CLAMP clamps u (the texel offset included, GL 4.6 8.14.1, 8.14.2) to [0, N]
    // (nearest filtering: to the last texel, table 8.28's clamp(coord, 0, N - 1)), CLAMP_TO_BORDER clamps u to
    // [-1/2, N + 1/2] (mirror clamp to edge wraps the texel coordinates: _w_wrapc mode 4).
    let f = if dims == 2 { "c - floor(c)" } else { "vec2<f32>(c.x - floor(c.x), 0.0f)" };
    let rm = format!(
        "_w_rmix(_w_rmix({}, {}, f.x, st), _w_rmix({}, {}, f.x, st), f.y, st)",
        tap("0i, 0i"),
        tap("1i, 0i"),
        tap("0i, 1i"),
        tap("1i, 1i")
    );
    tr.helper(
        &format!("{name}_l"),
        &fill(
            "fn @N@_l(t: texture_2d<f32>, b: texture_2d_array<f32>, uv: vec2<f32>, l: i32, lin: bool, off: vec2<i32>, st: _WSmpState) -> vec4<f32> {
  let sz = vec2<f32>(textureDimensions(t, l));
  var u = uv * sz + vec2<f32>(off);
  for (var a = 0u; a < @n@u; a++) {
    if ((st.p.y & (16i << a)) != 0i) { u[a] = clamp(u[a], 0.0f, select(sz[a], sz[a] - 0.5f, !lin)); }
  }
  for (var a = 0u; a < @n@u; a++) {
    if (((st.p.w >> (2u * a)) & 3i) == 3i) { u[a] = clamp(u[a], -0.5f, sz[a] + 0.5f); }
  }
  if (!lin) { return @N@_t(t, b, vec2<i32>(floor(u)), l, st); }
  let c = u - vec2<f32>(0.5f);
  let i0 = vec2<i32>(floor(c));
  let f = @F@;
  return @RM@;
}",
            &[("N", &name), ("n", &n), ("F", f), ("RM", &rm)],
        ),
    );
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: texture_2d<f32>, b: texture_2d_array<f32>, uv: vec2<f32>, lambda: f32, off: vec2<i32>, st: _WSmpState) -> vec4<f32> {
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let c = select(0.0f, 0.5f, magLin && mip == 1i);
  if (lam <= c || mip == 0i || nl <= 1i) { return @N@_l(t, b, uv, 0i, select(magLin, minLin, lam > c), off, st); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return @N@_l(t, b, uv, i32(clamp(ceil(lam + 0.5f) - 1.0f, 0.0f, q)), minLin, off, st); }
  let lc = min(lam, q);
  let d0 = i32(floor(lc));
  let a = @N@_l(t, b, uv, d0, minLin, off, st);
  if (lc == floor(lc)) { return a; }
  return _w_rmix(a, @N@_l(t, b, uv, min(d0 + 1i, nl - 1i), minLin, off, st), lc - floor(lc), st);
}",
            &[("N", &name)],
        ),
    );
    Ok(())
}

/// Texel borders of depth textures compared by shadow samplers (GL 4.6 8.14.2, 8.23): `border_texel_helpers` with each
/// texel compared to the reference before the filter blends the results. The interior is read from the depth texture,
/// the border texels from the border store `b` (R32Float, the depth in R: layer = level, or level * layers + layer for
/// arrays, texel (i + 1, j + 1)), the border color's depth beyond them. GL_CLAMP clamps the texel coordinate (offset
/// included) to [0, N] (nearest filtering: to the last texel). `dims` is 1 or 2; `arrayed`: 1D / 2D array textures.
/// Helper: _w_btd{dims}[a](t, b, uv, layer, lambda, offset, ref, state) -> f32. Returns the helper name.
pub fn border_texel_depth_helpers(tr: &mut Translator, dims: u32, arrayed: bool) -> Result<String> {
    wrap_helper(tr)?;
    compare_helper(tr)?;
    let name = format!("_w_btd{dims}{}", if arrayed { "a" } else { "" });
    let n = dims.to_string();
    let tex_t = if arrayed { "texture_depth_2d_array" } else { "texture_depth_2d" };
    let y1 = if dims == 2 { "w.y + 1i" } else { "0i" };
    let (slice, load, layer) = if arrayed {
        ("l * i32(textureNumLayers(t)) + ly", "textureLoad(t, w, ly, l)", "clamp(ly0, 0i, i32(textureNumLayers(t)) - 1i)")
    } else {
        ("l", "textureLoad(t, w, l)", "ly0")
    };
    tr.helper(
        &format!("{name}_t"),
        &fill(
            "fn @N@_t(t: @T@, b: texture_2d_array<f32>, i: vec2<i32>, ly: i32, l: i32, rf: f32, st: _WSmpState) -> f32 {
  let sz = vec2<i32>(textureDimensions(t, l));
  let cf = (st.p.w >> 10u) & 7i;
  var w = vec2<i32>(i.x, 0i);
  var edge = false;
  for (var a = 0u; a < @n@u; a++) {
    let m = (st.p.w >> (2u * a)) & 3i;
    if ((st.p.y & (16i << a)) != 0i || m == 3i) {
      if (i[a] < -1i || i[a] > sz[a]) { return _w_cmpf(rf, st.border.x, cf); }
      w[a] = i[a];
      edge = edge || i[a] == -1i || i[a] == sz[a];
    } else {
      w[a] = _w_wrapc(i[a], sz[a], _w_wmode(st, a));
    }
  }
  if (edge) {
    if ((st.p.y & 1024i) == 0i) { return _w_cmpf(rf, st.border.x, cf); }
    return _w_cmpf(rf, textureLoad(b, vec2<i32>(w.x + 1i, @Y1@), @SLICE@, 0i).x, cf);
  }
  return _w_cmpf(rf, @LOAD@, cf);
}",
            &[("N", &name), ("T", tex_t), ("n", &n), ("Y1", y1), ("SLICE", slice), ("LOAD", load)],
        ),
    );
    let tap = |o: &str| format!("{name}_t(t, b, i0 + vec2<i32>({o}), ly, l, rf, st)");
    let f = if dims == 2 { "c - floor(c)" } else { "vec2<f32>(c.x - floor(c.x), 0.0f)" };
    let taps = format!("mix(mix({}, {}, f.x), mix({}, {}, f.x), f.y)", tap("0i, 0i"), tap("1i, 0i"), tap("0i, 1i"), tap("1i, 1i"));
    tr.helper(
        &format!("{name}_l"),
        &fill(
            "fn @N@_l(t: @T@, b: texture_2d_array<f32>, uv: vec2<f32>, ly: i32, l: i32, lin: bool, off: vec2<i32>, rf: f32, st: _WSmpState) -> f32 {
  let sz = vec2<f32>(textureDimensions(t, l));
  var u = uv * sz + vec2<f32>(off);
  for (var a = 0u; a < @n@u; a++) {
    if ((st.p.y & (16i << a)) != 0i) { u[a] = clamp(u[a], 0.0f, select(sz[a], sz[a] - 0.5f, !lin)); }
    if (((st.p.w >> (2u * a)) & 3i) == 3i) { u[a] = clamp(u[a], -0.5f, sz[a] + 0.5f); }
  }
  if (!lin) { return @N@_t(t, b, vec2<i32>(floor(u)), ly, l, rf, st); }
  let c = u - vec2<f32>(0.5f);
  let i0 = vec2<i32>(floor(c));
  let f = @F@;
  return @TAPS@;
}",
            &[("N", &name), ("T", tex_t), ("n", &n), ("F", f), ("TAPS", &taps)],
        ),
    );
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: @T@, b: texture_2d_array<f32>, uv: vec2<f32>, ly0: i32, lambda: f32, off: vec2<i32>, rf: f32, st: _WSmpState) -> f32 {
  let ly = @LAYER@;
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let c = select(0.0f, 0.5f, magLin && mip == 1i);
  if (lam <= c || mip == 0i || nl <= 1i) { return @N@_l(t, b, uv, ly, 0i, select(magLin, minLin, lam > c), off, rf, st); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return @N@_l(t, b, uv, ly, i32(clamp(ceil(lam + 0.5f) - 1.0f, 0.0f, q)), minLin, off, rf, st); }
  let lc = min(lam, q);
  let d0 = i32(floor(lc));
  let a = @N@_l(t, b, uv, ly, d0, minLin, off, rf, st);
  if (lc == floor(lc)) { return a; }
  return mix(a, @N@_l(t, b, uv, ly, min(d0 + 1i, nl - 1i), minLin, off, rf, st), lc - floor(lc));
}",
            &[("N", &name), ("T", tex_t), ("LAYER", layer)],
        ),
    );
    Ok(name)
}

/// Texel borders (borderTexelHelpers) of 1D / 2D array textures (`a1` / `a2`: the border store holds slice
/// level * layers + layer), 3D textures (`3`: slice level * (depth + 2) + z + 1, the border images z = -1 and
/// z = depth included) and cube maps without seamless filtering (`c`: the faces read from their 2D array view,
/// slice level * 6 + face, the face selected by the major axis). The coordinates come as a vec4 (array: s, t,
/// layer; 3D: s, t, r; cube: the direction).
/// Helper: _w_btx_<kind>(t, b, c, lambda, offset, state) -> vec4<f32> (before the swizzle). `kind` is "a1", "a2", "3" or "c".
pub fn border_texel_helpers_ext(tr: &mut Translator, kind: &str) -> Result<()> {
    wrap_helper(tr)?;
    reduction_mix_helper(tr)?;
    if kind == "c" {
        cube_uv_helper(tr)?;
    }
    let name = format!("_w_btx_{kind}");
    let n: usize = if kind == "a1" { 1 } else if kind == "3" { 3 } else { 2 };
    let ns = n.to_string();
    let t = if kind == "3" { "texture_3d<f32>" } else { "texture_2d_array<f32>" };
    let size = |l: &str| {
        if kind == "3" {
            format!("vec3<i32>(textureDimensions(t, {l}))")
        } else {
            format!("vec3<i32>(vec2<i32>(textureDimensions(t, {l})), 1i)")
        }
    };
    let slice = if kind == "3" {
        "l * (i32(textureDimensions(t, 0).z) + 2i) + w.z + 1i"
    } else if kind == "c" {
        "l * 6i + ly"
    } else {
        "l * i32(textureNumLayers(t)) + ly"
    };
    let load = if kind == "3" { "textureLoad(t, w, l)" } else { "textureLoad(t, w.xy, ly, l)" };
    let y1 = if n >= 2 { "w.y + 1i" } else { "0i" };
    tr.helper(
        &format!("{name}_t"),
        &fill(
            "fn @N@_t(t: @T@, b: texture_2d_array<f32>, i: vec3<i32>, ly: i32, l: i32, st: _WSmpState) -> vec4<f32> {
  let sz = @SIZE@;
  var w = vec3<i32>(0i);
  var edge = false;
  for (var a = 0u; a < @n@u; a++) {
    let m = (st.p.w >> (2u * a)) & 3i;
    if ((st.p.y & (16i << a)) != 0i || m == 3i) {
      if (i[a] < -1i || i[a] > sz[a]) { return st.border; }
      w[a] = i[a];
      edge = edge || i[a] == -1i || i[a] == sz[a];
    } else {
      w[a] = _w_wrapc(i[a], sz[a], _w_wmode(st, a));
    }
  }
  if (edge) {
    if ((st.p.y & 1024i) == 0i) { return st.border; }
    return textureLoad(b, vec2<i32>(w.x + 1i, @Y1@), @SLICE@, 0i);
  }
  return @LOAD@;
}",
            &[("N", &name), ("T", t), ("SIZE", &size("l")), ("n", &ns), ("Y1", y1), ("SLICE", slice), ("LOAD", load)],
        ),
    );
    let tp = |x: i32, y: i32, z: i32| format!("{name}_t(t, b, i0 + vec3<i32>({x}i, {y}i, {z}i), ly, l, st)");
    let plane = |z: i32| {
        format!(
            "_w_rmix(_w_rmix({}, {}, f.x, st), _w_rmix({}, {}, f.x, st), f.y, st)",
            tp(0, 0, z),
            tp(1, 0, z),
            tp(0, 1, z),
            tp(1, 1, z)
        )
    };
    let taps = if n == 3 { format!("_w_rmix({}, {}, f.z, st)", plane(0), plane(1)) } else { plane(0) };
    tr.helper(
        &format!("{name}_l"),
        &fill(
            "fn @N@_l(t: @T@, b: texture_2d_array<f32>, uv: vec3<f32>, ly: i32, l: i32, lin: bool, off: vec3<i32>, st: _WSmpState) -> vec4<f32> {
  let sz = vec3<f32>(@SIZE@);
  var u = uv * sz + vec3<f32>(off);
  for (var a = 0u; a < @n@u; a++) {
    if ((st.p.y & (16i << a)) != 0i) { u[a] = clamp(u[a], 0.0f, select(sz[a], sz[a] - 0.5f, !lin)); }
  }
  for (var a = 0u; a < @n@u; a++) {
    if (((st.p.w >> (2u * a)) & 3i) == 3i) { u[a] = clamp(u[a], -0.5f, sz[a] + 0.5f); }
  }
  if (!lin) { return @N@_t(t, b, vec3<i32>(floor(u)), ly, l, st); }
  let c = u - vec3<f32>(0.5f);
  let i0 = vec3<i32>(floor(c));
  var f = c - floor(c);
  for (var a = @n@u; a < 3u; a++) { f[a] = 0.0f; }
  return @TAPS@;
}",
            &[("N", &name), ("T", t), ("SIZE", &size("l")), ("n", &ns), ("TAPS", &taps)],
        ),
    );
    let setup = if kind == "c" {
        "let fc = _w_cubeuv(c.xyz);\n  let uv = vec3<f32>(fc.xy, 0.0f);\n  let ly = i32(fc.z);".to_string()
    } else if kind == "3" {
        "let uv = c.xyz;\n  let ly = 0i;".to_string()
    } else {
        format!(
            "let uv = vec3<f32>(c.x, {}, 0.0f);\n  let ly = clamp(i32(floor(c.{} + 0.5f)), 0i, i32(textureNumLayers(t)) - 1i);",
            if n == 2 { "c.y" } else { "0.5f" },
            if n == 2 { "z" } else { "y" }
        )
    };
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: @T@, b: texture_2d_array<f32>, c: vec4<f32>, lambda: f32, off: vec3<i32>, st: _WSmpState) -> vec4<f32> {
  @SETUP@
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let cc = select(0.0f, 0.5f, magLin && mip == 1i);
  if (lam <= cc || mip == 0i || nl <= 1i) { return @N@_l(t, b, uv, ly, 0i, select(magLin, minLin, lam > cc), off, st); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return @N@_l(t, b, uv, ly, i32(clamp(ceil(lam + 0.5f) - 1.0f, 0.0f, q)), minLin, off, st); }
  let lc = min(lam, q);
  let d0 = i32(floor(lc));
  let a = @N@_l(t, b, uv, ly, d0, minLin, off, st);
  if (lc == floor(lc)) { return a; }
  return _w_rmix(a, @N@_l(t, b, uv, ly, min(d0 + 1i, nl - 1i), minLin, off, st), lc - floor(lc), st);
}",
            &[("N", &name), ("T", t), ("SETUP", &setup)],
        ),
    );
    Ok(())
}

/// Manual textureGather* with textureLoad (GL 4.6 §8.14.1 / GLSL 8.9.4): the 2x2 LINEAR footprint of the
/// base level with GL wrap modes, per-texel offsets of any value (WGSL needs constant offsets in [-8, 7]),
/// depth comparison for shadow samplers and integer cube maps (bound as 2D arrays, one face per layer).
/// Returns the helper name: fn(t, uv, layer, offset, component, ref, state) -> vec4.
pub fn manual_gather_helper(tr: &mut Translator, st: &SamplerType) -> Result<String> {
    manual_gather_level_helper(tr, st, false)
}

/// `manual_gather_helper`, or (`level`, `SPV_AMD_texture_gather_bias_lod`) the variant that takes the mip level to read after the layer.
pub fn manual_gather_level_helper(tr: &mut Translator, st: &SamplerType, level: bool) -> Result<String> {
    // (The texel functions' and the gather's parameter for the level, its argument, and the level itself.)
    let (lvp, lva, lv) = if level { (", lv: i32", ", lv", "lv") } else { ("", "", "0") };
    let cube = st.dim == SamplerDim::Cube && st.s != SampledKind::Float;
    let arr = st.arrayed || cube;
    let kind = if st.shadow {
        "d"
    } else if st.s == SampledKind::Int {
        "i"
    } else if st.s == SampledKind::Uint {
        "u"
    } else {
        "f"
    };
    let name = format!("_w_gath{}_{}_{kind}", if level { "l" } else { "" }, if cube { "cube" } else if arr { "2da" } else { "2d" });
    let t = if kind == "i" { "i32" } else if kind == "u" { "u32" } else { "f32" };
    let tex_t = tr.handle_type(st)?;
    wrap_helper(tr)?;
    if kind == "d" {
        compare_helper(tr)?;
    }
    // (Array layers clamp to the texture's layers, GLSL 4.60 section 8.9.1: textureLoad does not clamp.)
    let layer_arg = if arr { ", clamp(ly, 0i, i32(textureNumLayers(t)) - 1i)" } else { "" };
    let vulkan = tr.vulkan_env();
    let value = |v: &str, border: bool| -> String {
        if kind == "d" {
            format!("_w_cmpf(rf, {}, (st.p.w >> 10u) & 7i)", if border { "st.border.x" } else { v })
        } else if border {
            // (An integer border color is converted from a float, or holds the integer's own bits when flag 65536 says so: a
            // float cannot hold every 32-bit integer.)
            if vulkan {
                format!("select({t}(st.border[c]), bitcast<{t}>(st.border[c]), (st.p.y & 65536i) != 0i)")
            } else {
                format!("{t}(st.border[c])")
            }
        } else {
            format!("{v}[c]")
        }
    };
    if cube {
        // Cube maps are seamless (OpenGL ES; GL with TEXTURE_CUBE_MAP_SEAMLESS): texels past a face edge are read from
        // the adjacent face (the direction through the texel center, projected again).
        cube_uv_helper(tr)?;
        tr.helper(
            "_w_cubedir",
            "fn _w_cubedir(f: i32, s: f32, t: f32) -> vec3<f32> {
  switch (f) {
    case 0i: { return vec3<f32>(1.0f, -t, -s); }
    case 1i: { return vec3<f32>(-1.0f, -t, s); }
    case 2i: { return vec3<f32>(s, 1.0f, t); }
    case 3i: { return vec3<f32>(s, -1.0f, -t); }
    case 4i: { return vec3<f32>(s, -t, 1.0f); }
    default: { return vec3<f32>(-s, -t, -1.0f); }
  }
}",
        );
        tr.helper(
            &format!("{name}_t"),
            &fill(
                "fn @N@_t(t: @TEXT@, i: vec2<i32>, ly: i32@LVP@, c: i32, rf: f32, st: _WSmpState) -> @T@ {
  let n = i32(textureDimensions(t, @LV@).x);
  var w = i;
  var l = clamp(ly, 0i, i32(textureNumLayers(t)) - 1i);
  if (any(i < vec2<i32>(0i)) || any(i >= vec2<i32>(n))) {
    let face = l % 6i;
    let uv = (vec2<f32>(i) + vec2<f32>(0.5f)) / f32(n) * 2.0f - vec2<f32>(1.0f);
    let p = _w_cubeuv(_w_cubedir(face, uv.x, uv.y));
    w = clamp(vec2<i32>(floor(p.xy * f32(n))), vec2<i32>(0i), vec2<i32>(n - 1i));
    l = l - face + i32(p.z);
  }
  let v = textureLoad(t, w, l, @LV@);
  return @VAL@;
}",
                &[("N", &name), ("TEXT", &tex_t), ("T", t), ("VAL", &value("v", false)), ("LVP", lvp), ("LV", lv)],
            ),
        );
    }
    if !cube {
        tr.helper(
            &format!("{name}_t"),
            &fill(
                "fn @N@_t(t: @TEXT@, i: vec2<i32>, ly: i32@LVP@, c: i32, rf: f32, st: _WSmpState) -> @T@ {
  let sz = vec2<i32>(textureDimensions(t, @LV@));
  let w = vec2<i32>(_w_wrapc(i.x, sz.x, _w_wmode(st, 0u)), _w_wrapc(i.y, sz.y, _w_wmode(st, 1u)));
  if (any(w < vec2<i32>(0i))) { return @BORDER@; }
  let v = textureLoad(t, w@LAYER@, @LV@);
  return @VAL@;
}",
                &[("N", &name), ("TEXT", &tex_t), ("T", t), ("BORDER", &value("", true)), ("LAYER", layer_arg), ("VAL", &value("v", false)), ("LVP", lvp), ("LV", lv)],
            ),
        );
    }
    // GL_CLAMP (compatibility profile, flags 16 << axis of the record; its wrap mode in p.w is the edge clamp): the gather's
    // footprint is the linear filter's (GL 4.6 8.14.1), so the texel coordinate (offset included) is clamped to [0, size]
    // and the texels past the edge are the border's (table 8.28: clamp(coord, -1, size) for linear filtering), compared
    // one by one for a shadow gather. (Cube maps have their own edges; Vulkan has no GL_CLAMP.)
    let gl_clamp = !cube && !vulkan;
    let (st_param, i0) = if gl_clamp {
        (
            "st0",
            fill(
                "var st = st0;
  var i0 = vec2<i32>(floor(uv * vec2<f32>(vec2<i32>(textureDimensions(t, @LV@))) - vec2<f32>(0.5f))) + off;
  if ((st.p.y & 48i) != 0i) {
    let sz = vec2<f32>(vec2<i32>(textureDimensions(t, @LV@)));
    let u = uv * sz + vec2<f32>(off);
    for (var a = 0u; a < 2u; a++) {
      if ((st.p.y & (16i << a)) != 0i) {
        i0[a] = i32(floor(clamp(u[a], 0.0f, sz[a]) - 0.5f));
        st.p.w = st.p.w | (3i << (2u * a));
      }
    }
  }",
                &[("LV", lv)],
            ),
        )
    } else {
        ("st", fill("let i0 = vec2<i32>(floor(uv * vec2<f32>(vec2<i32>(textureDimensions(t, @LV@))) - vec2<f32>(0.5f))) + off;", &[("LV", lv)]))
    };
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: @TEXT@, uv: vec2<f32>, ly: i32@LVP@, off: vec2<i32>, c: i32, rf: f32, @ST@: _WSmpState) -> vec4<@T@> {
  @I0@
  return vec4<@T@>(@N@_t(t, i0 + vec2<i32>(0i, 1i), ly@LVA@, c, rf, st), @N@_t(t, i0 + vec2<i32>(1i, 1i), ly@LVA@, c, rf, st),
    @N@_t(t, i0 + vec2<i32>(1i, 0i), ly@LVA@, c, rf, st), @N@_t(t, i0, ly@LVA@, c, rf, st));
}",
            &[("N", &name), ("TEXT", &tex_t), ("T", t), ("LVP", lvp), ("LVA", lva), ("LV", lv), ("ST", st_param), ("I0", &i0)],
        ),
    );
    Ok(name)
}

/// `_w_red`: the blend of two filtered colors by the weight `w` of the second, or (reduction `red` 1: min, 2: max, Vulkan's
/// `VkSamplerReductionMode`) their minimum or maximum when it has a weight.
fn reduce_helper(tr: &mut Translator) {
    tr.helper(
        "_w_red",
        "fn _w_red(a: vec4<f32>, b: vec4<f32>, w: f32, red: i32) -> vec4<f32> {
  if (red == 0i) { return mix(a, b, w); }
  if (w <= 0.0f) { return a; }
  if (red == 1i) { return min(a, b); }
  return max(a, b);
}",
    );
}

/// Lookups in a float cube map by hand, from the 2D array of its faces (Vulkan, a sampler with a min or max reduction mode,
/// `VK_EXT_sampler_filter_minmax`): the face and the texel coordinates in it from the direction, the level of detail
/// as `manualSampleHelper` has it, and filtering across the edges of the faces the way Vulkan's seamless cube maps do (a
/// texel past an edge is the one of the face on the other side of it, a texel past a corner the average of the other
/// three). `t` is the cube map as the array of its faces, `cube` the index of the cube (0 without an array).
/// Returns the helper name.
pub fn cube_reduce_helper(tr: &mut Translator) -> Result<String> {
    cube_uv_helper(tr)?;
    reduce_helper(tr);
    wrap_helper(tr)?;
    tr.helper(
        "_w_cubeedge",
        "fn _w_cubeedge(face: i32, s: i32, t: i32, n: i32) -> vec3<i32> {
  let sIn = s >= 0i && s < n;
  let tIn = t >= 0i && t < n;
  if (sIn && tIn) { return vec3<i32>(face, s, t); }
  if (!sIn && !tIn) { return vec3<i32>(-1i); }
  let cx = clamp(s, -1i, n);
  let cy = clamp(t, -1i, n);
  var c = vec3<i32>(0i);
  switch (face) {
    case 1i: { c = vec3<i32>(0i, n - 1i - cy, cx); }
    case 0i: { c = vec3<i32>(n - 1i, n - 1i - cy, n - 1i - cx); }
    case 3i: { c = vec3<i32>(cx, 0i, n - 1i - cy); }
    case 2i: { c = vec3<i32>(cx, n - 1i, cy); }
    case 5i: { c = vec3<i32>(n - 1i - cx, n - 1i - cy, 0i); }
    default: { c = vec3<i32>(cx, n - 1i - cy, n - 1i); }
  }
  if (c.x == -1i) { return vec3<i32>(1i, c.z, n - 1i - c.y); }
  if (c.x == n) { return vec3<i32>(0i, n - 1i - c.z, n - 1i - c.y); }
  if (c.y == -1i) { return vec3<i32>(3i, c.x, n - 1i - c.z); }
  if (c.y == n) { return vec3<i32>(2i, c.x, c.z); }
  if (c.z == -1i) { return vec3<i32>(5i, n - 1i - c.x, n - 1i - c.y); }
  return vec3<i32>(4i, c.x, n - 1i - c.y);
}",
    );
    tr.helper(
        "_w_cubetap",
        "fn _w_cubetap(t: texture_2d_array<f32>, e: vec3<i32>, cube: i32, l: i32) -> vec4<f32> {
  return textureLoad(t, max(e.yz, vec2<i32>(0i)), cube * 6i + max(e.x, 0i), l);
}",
    );
    // A sampler that filters face by face (VK_EXT_non_seamless_cube_map): the texel past a face's edge is the address
    // mode's, as in a 2D image (the border color for a texel the mode puts outside).
    tr.helper(
        "_w_cubenstap",
        "fn _w_cubenstap(t: texture_2d_array<f32>, face: i32, i: vec2<i32>, cube: i32, l: i32, st: _WSmpState) -> vec4<f32> {
  let n = i32(textureDimensions(t, l).x);
  let w = vec2<i32>(_w_wrapc(i.x, n, _w_wmode(st, 0u)), _w_wrapc(i.y, n, _w_wmode(st, 1u)));
  if (any(w < vec2<i32>(0i))) { return st.border; }
  return textureLoad(t, w, cube * 6i + face, l);
}",
    );
    tr.helper(
        "_w_cubered_l",
        "fn _w_cubered_l(t: texture_2d_array<f32>, f: vec3<f32>, cube: i32, l: i32, lin: bool, st: _WSmpState) -> vec4<f32> {
  let n = i32(textureDimensions(t, l).x);
  let face = i32(f.z);
  let u = f.xy * f32(n);
  let ns = (st.p.y & 33554432i) != 0i;
  let b = u - vec2<f32>(0.5f);
  let p0 = vec2<i32>(floor(b));
  let w = b - floor(b);
  // (The texels by one loop, of the count the filter has: a corner texel has the weight of its place in the filter. The code of
  // a lookup is inlined into the shader at each one of them, and the drivers unroll a loop of a count they know.)
  var c: array<vec4<f32>, 4>;
  var off = 0u;
  for (var q = 0i; q < select(1i, 4i, lin); q++) {
    let i = select(vec2<i32>(floor(u)), p0 + vec2<i32>(q & 1i, q / 2i), lin);
    if (ns) {
      c[q] = _w_cubenstap(t, face, i, cube, l, st);
      continue;
    }
    // (The one texel of a nearest filter is the one of the face, at the nearest place in it.)
    let j = select(clamp(i, vec2<i32>(0i), vec2<i32>(n - 1i)), i, lin);
    let e = _w_cubeedge(face, j.x, j.y, n);
    let o = e.x < 0i;
    off |= select(0u, 1u, o) << u32(q);
    c[q] = select(_w_cubetap(t, e, cube, l), vec4<f32>(0.0f), o);
  }
  if (!lin) { return c[0]; }
  if (off != 0u) {
    let avg = (c[0] + c[1] + c[2] + c[3]) / 3.0f;
    for (var q = 0i; q < 4i; q++) {
      c[q] = select(c[q], avg, ((off >> u32(q)) & 1u) != 0u);
    }
  }
  let red = (st.p.y >> 20u) & 3i;
  if (red == 0i) { return mix(mix(c[0], c[1], w.x), mix(c[2], c[3], w.x), w.y); }
  // The minimum or maximum of the texels that have a weight.
  var r = c[0];
  if (w.x > 0.0f) { r = select(max(r, c[1]), min(r, c[1]), red == 1i); }
  if (w.y > 0.0f) { r = select(max(r, c[2]), min(r, c[2]), red == 1i); }
  if (w.x > 0.0f && w.y > 0.0f) { r = select(max(r, c[3]), min(r, c[3]), red == 1i); }
  return r;
}",
    );
    let name = "_w_cubered";
    tr.helper(
        name,
        "fn _w_cubered(t: texture_2d_array<f32>, dir: vec3<f32>, cube: i32, lambda: f32, st: _WSmpState) -> vec4<f32> {
  let f = _w_cubeuv(dir);
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let lv = max(lam, st.l.w);
  var l0 = 0i;
  var l1 = 0i;
  var wl = 0.0f;
  let lin = select(magLin, minLin, lam > 0.0f);
  if (!(lv <= 0.0f || mip == 0i || nl <= 1i)) {
    let q = f32(nl - 1i);
    if (mip == 1i) {
      l0 = i32(clamp(ceil(lv + 0.5f) - 1.0f, 0.0f, q));
    } else {
      let lc = min(lv, q);
      l0 = i32(floor(lc));
      l1 = min(l0 + 1i, nl - 1i);
      wl = lc - floor(lc);
    }
  }
  var a = vec4<f32>(0.0f);
  for (var i = 0i; i < select(2i, 1i, wl <= 0.0f); i++) {
    let r = _w_cubered_l(t, f, cube, select(l0, l1, i == 1i), lin, st);
    a = select(r, _w_red(a, r, wl, (st.p.y >> 20u) & 3i), i == 1i);
  }
  return a;
}",
    );
    Ok(name.to_string())
}

/// Manual sampling with textureLoad: GL wrap modes, nearest/linear filtering, LOD selection and depth
/// comparison. Used where WGSL has no equivalent: integer textures (cannot be sampled) and depth
/// comparisons at an explicit LOD or gradient (textureSampleCompareLevel only reads level 0), and the offsets of float
/// textures that WGSL cannot take (Vulkan: runtime offsets).
/// Returns the helper name.
pub fn manual_sample_helper(tr: &mut Translator, st: &SamplerType) -> Result<String> {
    let dim = if st.dim == SamplerDim::D3 {
        "3d"
    } else if st.arrayed {
        "2da"
    } else {
        "2d"
    };
    // "f": a depth comparison; "c": the filtered color of a float texture (a lookup with an offset WGSL cannot take).
    let kind = if st.shadow {
        "f"
    } else if st.s == SampledKind::Int {
        "i"
    } else if st.s == SampledKind::Float {
        "c"
    } else {
        "u"
    };
    // Filtering blends the texels: the comparison results and the colors of float textures (not the integers).
    let blends = kind == "f" || kind == "c";
    let name = format!("_w_msmp_{dim}_{kind}");
    let n: usize = if dim == "3d" { 3 } else { 2 };
    let t = if kind == "f" || kind == "c" { "f32" } else if kind == "i" { "i32" } else { "u32" };
    let r = if kind == "f" { "f32".to_string() } else { format!("vec4<{t}>") };
    let tex_t = tr.handle_type(st)?;
    let fv = format!("vec{n}<f32>");
    let iv = format!("vec{n}<i32>");
    let axes = &["x", "y", "z"][..n];
    // A color lookup of a Vulkan device that has sampler reductions or cubic filters, and a depth comparison of Vulkan, is made
    // small: its texels are read by one loop and its levels by another (the code of a lookup is inlined into the shader at each
    // one of them, a shader with dozens of them took the drivers gigabytes to compile when each level and each filter read the
    // texels again; an array of eight shadow samplers indexed four times took NVIDIA's compiler 80 seconds).
    let compact = (kind == "c" && (tr.filter_minmax() || (n == 2 && tr.filter_cubic()))) || (kind == "f" && tr.vulkan_env());
    // The level of a Vulkan lookup is never below the minimum level of the image view (`st.l.w`); GL has no such thing.
    let (lv, lvdecl) = if tr.vulkan_env() { ("lv", "\n  let lv = max(lam, st.l.w);") } else { ("lam", "") };
    // The filter of the texel lookups follows the lod the sampler clamped (Vulkan); GL takes `minLin` for the levels past the first.
    let (lin0, lin1, lindecl) = if tr.vulkan_env() {
        ("lin", "lin", "\n  let lin = select(magLin, minLin, lam > c);")
    } else {
        ("select(magLin, minLin, lam > c)", "minLin", "")
    };
    wrap_helper(tr)?;
    if kind == "f" {
        compare_helper(tr)?;
    }
    let layer_arg = if dim == "2da" { ", clamp(ly, 0i, i32(textureNumLayers(t)) - 1i)" } else { "" };
    let ret = |v: &str| if kind == "f" { format!("_w_cmpf(rf, {v}, (st.p.w >> 10u) & 7i)") } else { v.to_string() };
    let border = if kind == "f" {
        "st.border.x".to_string()
    } else if tr.vulkan_env() {
        format!("select(vec4<{t}>(st.border), bitcast<vec4<{t}>>(st.border), (st.p.y & 65536i) != 0i)")
    } else {
        format!("vec4<{t}>(st.border)")
    };
    let wraps: Vec<String> = axes.iter().enumerate().map(|(k, a)| format!("_w_wrapc(i.{a}, sz.{a}, _w_wmode(st, {k}u))")).collect();
    tr.helper(
        &format!("{name}_t"),
        &fill(
            "fn @N@_t(t: @TEXT@, i: @IV@, ly: i32, l: i32, rf: f32, st: _WSmpState) -> @R@ {
  let sz = @IV@(textureDimensions(t, l));
  let w = @IV@(@WRAPS@);
  if (any(w < @IV@(0i))) { return @BORDER@; }
  return @LOAD@;
}",
            &[
                ("N", &name),
                ("TEXT", &tex_t),
                ("IV", &iv),
                ("R", &r),
                ("WRAPS", &wraps.join(", ")),
                ("BORDER", &ret(&border)),
                ("LOAD", &ret(&format!("textureLoad(t, w{layer_arg}, l)"))),
            ],
        ),
    );
    let corner = |bits: &[i32]| {
        if compact {
            // (The texels of the loop in `{name}_l`: x is the lowest bit of the index, then y, then z.)
            return format!("cs[{}]", bits.iter().enumerate().map(|(k, b)| b << k).sum::<i32>());
        }
        format!("{name}_t(t, i0 + {iv}({}), ly, l, rf, st)", bits.iter().map(|b| format!("{b}i")).collect::<Vec<_>>().join(", "))
    };
    // A float color is blended by the sampler's weights, or (Vulkan, VK_EXT_sampler_filter_minmax) reduced to the minimum or
    // maximum of the texels that have a weight, as the sampler's flags say (`red`: 0 weighted average, 1 min, 2 max).
    // Magnification ends at a level of detail of 0, except for OpenGL's mix of a linear magnification and a nearest-mipmap
    // minification, where it ends at 0.5. (Vulkan has no such exception.)
    let threshold = if tr.vulkan_env() { "0.0f" } else { "select(0.0f, 0.5f, magLin && mip == 1i)" };
    let reduce = kind == "c" && tr.filter_minmax();
    if reduce {
        reduce_helper(tr);
    }
    // Catmull-Rom filtering (Vulkan, VK_EXT_filter_cubic) of 2D float images: `cub` says the filter the lookup takes (the
    // magnification or minification filter) is the cubic one; the 16 texels of the footprint are weighted by the
    // sampler (or reduced to their minimum or maximum, when it asks for that).
    let cubic = kind == "c" && n == 2 && tr.filter_cubic();
    let blend = |a: String, b: String, w: &str| if reduce { format!("_w_red({a}, {b}, {w}, red)") } else { format!("mix({a}, {b}, {w})") };
    let red_decl = if reduce { "let red = (st.p.y >> 20u) & 3i;\n  " } else { "" };
    let filtered = if n == 2 {
        blend(
            blend(corner(&[0, 0]), corner(&[1, 0]), "f.x"),
            blend(corner(&[0, 1]), corner(&[1, 1]), "f.x"),
            "f.y",
        )
    } else {
        let row = |z: i32| {
            blend(
                blend(corner(&[0, 0, z]), corner(&[1, 0, z]), "f.x"),
                blend(corner(&[0, 1, z]), corner(&[1, 1, z]), "f.x"),
                "f.y",
            )
        };
        blend(row(0), row(1), "f.z")
    };
    if cubic {
        tr.helper(
            "_w_cr",
            "fn _w_cr(a: f32) -> vec4<f32> {
  let a2 = a * a;
  let a3 = a2 * a;
  return vec4<f32>(-0.5f * a + a2 - 0.5f * a3, 1.0f - 2.5f * a2 + 1.5f * a3, 0.5f * a + 2.0f * a2 - 1.5f * a3, -0.5f * a2 + 0.5f * a3);
}",
        );
    }
    let cubic_body = if cubic {
        "if (cub) {
    let wx = _w_cr(f.x);
    let wy = _w_cr(f.y);
    var acc = vec4<f32>(0.0f);
    var lo = vec4<f32>(3.4e38f);
    var hi = vec4<f32>(-3.4e38f);
    for (var j = 0i; j < 4i; j++) {
      for (var k = 0i; k < 4i; k++) {
        let w = wx[k] * wy[j];
        let c = cs[j * 4i + k];
        acc += c * w;
        if (w != 0.0f) { lo = min(lo, c); hi = max(hi, c); }
      }
    }
    if (red == 1i) { return lo; }
    if (red == 2i) { return hi; }
    return acc;
  }
  "
        .to_string()
    } else {
        String::new()
    };
    // (Where a cubic filter is possible, the lookups of a level say with a flag which filter the level takes.)
    let (cub_param, cub_mag, cub_min) = if cubic {
        (", cub: bool", ", select(magCub, minCub, lam > c)", ", select(magCub, minCub, lam > c)")
    } else {
        ("", "", "")
    };
    let l_body = if compact {
        // The texels of the footprint by one loop: 1 (nearest), 4 or 8 (linear), 16 (cubic), then the filters work on them.
        let (taps, count, offset) = match (n, cubic) {
            (_, true) => (16, "select(1i, select(4i, 16i, cub), lin)", "select(vec2<i32>(q & 1i, q / 2i), vec2<i32>((q & 3i) - 1i, q / 4i - 1i), cub)"),
            (2, false) => (4, "select(1i, 4i, lin)", "vec2<i32>(q & 1i, q / 2i)"),
            _ => (8, "select(1i, 8i, lin)", "vec3<i32>(q & 1i, (q / 2i) & 1i, q / 4i)"),
        };
        let red = if reduce { "(st.p.y >> 20u) & 3i" } else { "0i" };
        fill(
            "let b = u - @FV@(0.5f);
  let i0 = @IV@(floor(b));
  let f = b - floor(b);
  let red = @RED@;
  var cs: array<@R@, @TAPS@>;
  let nt = @COUNT@;
  for (var q = 0i; q < nt; q++) {
    cs[q] = @N@_t(t, select(@IV@(floor(u)), i0 + @OFFSET@, lin), ly, l, rf, st);
  }
  if (!lin) { return cs[0]; }
  @CUBIC@return @FILTERED@;",
            &[
                ("N", &name),
                ("IV", &iv),
                ("FV", &fv),
                ("FILTERED", &filtered),
                ("CUBIC", &cubic_body),
                ("RED", red),
                ("R", &r),
                ("TAPS", &taps.to_string()),
                ("COUNT", count),
                ("OFFSET", offset),
            ],
        )
    } else if blends {
        fill(
            "if (!lin) { return @N@_t(t, @IV@(floor(u)), ly, l, rf, st); }
  @CUBIC@@RED@let b = u - @FV@(0.5f);
  let i0 = @IV@(floor(b));
  let f = b - floor(b);
  return @FILTERED@;",
            &[("N", &name), ("IV", &iv), ("FV", &fv), ("FILTERED", &filtered), ("RED", red_decl), ("CUBIC", &cubic_body)],
        )
    } else {
        fill("_ = lin;\n  return @N@_t(t, @IV@(floor(u)), ly, l, rf, st);", &[("N", &name), ("IV", &iv)])
    };
    // GL_CLAMP (compatibility profile, flags 16 << axis of the record; its wrap mode in p.w is the edge clamp) of a depth
    // comparison: the texel coordinate (offset included) is clamped to [0, size], and a linear filter takes the texels
    // past the edge from the border (table 8.28: clamp(coord, -1, size)), each compared before the filter blends the results
    // (GL 4.6 8.23); nearest filtering keeps the edge clamp. (The hardware comparison has no such mode: the shadow lookups
    // of a sampler with GL_CLAMP and a linear filter come here, see `shadow_lookup`.)
    let gl_clamp = kind == "f" && !tr.vulkan_env();
    let st_param = if gl_clamp { "st0" } else { "st" };
    let u_decl = if gl_clamp {
        fill(
            "var st = st0;
  let sz = @FV@(@IV@(textureDimensions(t, l)));
  var u = uv * sz + @FV@(off);
  for (var a = 0u; a < @n@u; a++) {
    if ((st.p.y & (16i << a)) != 0i) {
      u[a] = clamp(u[a], 0.0f, sz[a]);
      if (lin) { st.p.w = st.p.w | (3i << (2u * a)); }
    }
  }",
            &[("FV", &fv), ("IV", &iv), ("n", &n.to_string())],
        )
    } else {
        fill("let u = uv * @FV@(@IV@(textureDimensions(t, l))) + @FV@(off);", &[("FV", &fv), ("IV", &iv)])
    };
    tr.helper(
        &format!("{name}_l"),
        &fill(
            "fn @N@_l(t: @TEXT@, uv: @FV@, ly: i32, l: i32, lin: bool@CUBP@, off: @IV@, rf: f32, @ST@: _WSmpState) -> @R@ {
  @U@
  @BODY@
}",
            &[("N", &name), ("TEXT", &tex_t), ("FV", &fv), ("IV", &iv), ("R", &r), ("BODY", &l_body), ("CUBP", cub_param), ("ST", st_param), ("U", &u_decl)],
        ),
    );
    // Integer textures are only complete with nearest filtering: never blend.
    let last_level = if blends {
        fill(
            "let lc = min(@LV@, q);
  let d0 = i32(floor(lc));
  let a = @N@_l(t, uv, ly, d0, @LIN1@@CMIN@, off, rf, st);
  if (lc == floor(lc)) { return a; }
  return @MIX@;",
            &[
                ("N", &name),
                ("LV", lv),
                ("LIN1", lin1),
                ("CMIN", cub_min),
                (
                    "MIX",
                    &blend(
                        "a".to_string(),
                        format!("{name}_l(t, uv, ly, min(d0 + 1i, nl - 1i), {lin1}{cub_min}, off, rf, st)"),
                        "lc - floor(lc)",
                    ),
                ),
            ],
        )
    } else {
        fill("return @N@_l(t, uv, ly, i32(floor(min(@LV@, q))), @LIN1@, off, rf, st);", &[("N", &name), ("LV", lv), ("LIN1", lin1)])
    };
    let ly = if dim == "2da" { "clamp(layer, 0i, i32(textureNumLayers(t)) - 1i)" } else { "layer" };
    if compact {
        // The level or the two levels (the weight `wl` of the second) of the lookup, read by one loop.
        let (cub_var, cub_arg) = if cubic { ("\n  var cub = select(magCub, minCub, lam > c);", ", cub") } else { ("", "") };
        tr.helper(
            &name,
            &fill(
                "fn @N@(t: @TEXT@, uv: @FV@, layer: i32, lambda: f32, off: @IV@, rf: f32, st: _WSmpState) -> @R@ {
  let ly = @LY@;
  @RED@let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;@CUBFLAGS@
  let lam = clamp(lambda, st.l.x, st.l.y);
  let lv = max(lam, st.l.w);
  let c = @THRESHOLD@;
  let q = f32(nl - 1i);
  var l0 = 0i;
  var l1 = 0i;
  var wl = 0.0f;
  var lin = select(magLin, minLin, lam > c);@CUBVAR@
  if (!(lv <= c || mip == 0i || nl <= 1i)) {
    if (mip == 1i) {
      l0 = i32(clamp(ceil(lv + 0.5f) - 1.0f, 0.0f, q));
    } else {
      let lc = min(lv, q);
      l0 = i32(floor(lc));
      l1 = min(l0 + 1i, nl - 1i);
      wl = lc - floor(lc);
    }
  }
  var a = @R@(0.0f);
  for (var i = 0i; i < 2i; i++) {
    if (i == 1i && wl <= 0.0f) { break; }
    let r = @N@_l(t, uv, ly, select(l0, l1, i == 1i), lin@CUBARG@, off, rf, st);
    a = select(r, @MIX@, i == 1i);
  }
  return a;
}",
                &[
                    ("N", &name),
                    ("TEXT", &tex_t),
                    ("FV", &fv),
                    ("IV", &iv),
                    ("R", &r),
                    ("LY", ly),
                    ("RED", red_decl),
                    ("CUBFLAGS", if cubic { "\n  let magCub = (st.p.y & 4194304i) != 0i;\n  let minCub = (st.p.y & 8388608i) != 0i;" } else { "" }),
                    ("THRESHOLD", threshold),
                    ("CUBVAR", cub_var),
                    ("CUBARG", cub_arg),
                    ("MIX", &blend("a".to_string(), "r".to_string(), "wl")),
                ],
            ),
        );
        return Ok(name);
    }
    if !blends && tr.vulkan_env() {
        // An integer texture has one level to read: the level is chosen first and the lookup of the level made once (the code of
        // a lookup is inlined at each call, and a shader of a hundred and twenty of them, as the descriptor heap tests have, took
        // the adapter's compiler fifteen seconds with the lookup written at three places).
        tr.helper(
            &name,
            &fill(
                "fn @N@(t: @TEXT@, uv: @FV@, layer: i32, lambda: f32, off: @IV@, rf: f32, st: _WSmpState) -> @R@ {
  let ly = @LY@;
  let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let lv = max(lam, st.l.w);
  let c = 0.0f;
  let lin = select(magLin, minLin, lam > c);
  let q = f32(nl - 1i);
  var l0 = 0i;
  if (!(lv <= c || mip == 0i || nl <= 1i)) {
    l0 = select(i32(floor(min(lv, q))), i32(clamp(ceil(lv + 0.5f) - 1.0f, 0.0f, q)), mip == 1i);
  }
  return @N@_l(t, uv, ly, l0, lin, off, rf, st);
}",
                &[("N", &name), ("TEXT", &tex_t), ("FV", &fv), ("IV", &iv), ("R", &r), ("LY", ly)],
            ),
        );
        return Ok(name);
    }
    tr.helper(
        &name,
        &fill(
            "fn @N@(t: @TEXT@, uv: @FV@, layer: i32, lambda: f32, off: @IV@, rf: f32, st: _WSmpState) -> @R@ {
  let ly = @LY@;
  @RED@let nl = i32(textureNumLevels(t));
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;@CUBFLAGS@
  let lam = clamp(lambda, st.l.x, st.l.y);@LVDECL@
  let c = @THRESHOLD@;@LINDECL@
  if (@LV@ <= c || mip == 0i || nl <= 1i) { return @N@_l(t, uv, ly, 0i, @LIN0@@CMAG@, off, rf, st); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return @N@_l(t, uv, ly, i32(clamp(ceil(@LV@ + 0.5f) - 1.0f, 0.0f, q)), @LIN1@@CMIN@, off, rf, st); }
  @LAST@
}",
            &[
                ("N", &name),
                ("TEXT", &tex_t),
                ("FV", &fv),
                ("IV", &iv),
                ("R", &r),
                ("LY", ly),
                ("LAST", &last_level),
                ("RED", red_decl),
                ("CUBFLAGS", if cubic { "\n  let magCub = (st.p.y & 4194304i) != 0i;\n  let minCub = (st.p.y & 8388608i) != 0i;" } else { "" }),
                ("CMAG", cub_mag),
                ("CMIN", cub_min),
                ("THRESHOLD", threshold),
                ("LVDECL", lvdecl),
                ("LV", lv),
                ("LINDECL", lindecl),
                ("LIN0", lin0),
                ("LIN1", lin1),
            ],
        ),
    );
    Ok(name)
}

/// Derivative of `p` along `axis` for textureQueryLod (`dpdx` / `dpdy` in fragment shaders, else the quad derivative
/// of GL_NV_compute_shader_derivatives hoisted into a temporary).
fn query_deriv(tr: &mut Translator, p: &EV, axis: char, pre: &mut Vec<String>) -> Result<String> {
    if tr.stage == ShaderStage::Fragment {
        return Ok(format!("dp{}({})", if axis == 'x' { "dx" } else { "dy" }, p.code));
    }
    let d = tr.compute_derivative(p, axis, false, pre)?;
    Ok(tr.hoist(&d, pre, false)?.code)
}

/// textureQueryLod (GLSL 4.60 section 8.9.1, GL 4.6 section 8.14.1): y is the computed level of detail relative to the
/// base level (lambda' = log2(rho) + TEXTURE_LOD_BIAS), x the mipmap level(s) a lookup with these coordinates accesses:
/// 0 without mipmapping or when magnifying, the nearest level (GL 4.6 eq. 8.7) for *_MIPMAP_NEAREST, and the level
/// clamped to [MIN_LOD, MAX_LOD] and [0, q] (fraction included) for *_MIPMAP_LINEAR.
pub fn emit_query_lod(tr: &mut Translator, st: &SamplerType, tex: &str, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<EV> {
    let n: u32 = match st.dim {
        SamplerDim::D1 => 1,
        SamplerDim::D2 => 2,
        _ => 3,
    };
    if args.len() != 2 {
        return tr.fail(line, "textureQueryLod requires a sampler and coordinates");
    }
    let pc = tr.coerce(&args[1], &if n == 1 { FLOAT } else { vec(ScalarKind::Float, n) }, line)?;
    let p = tr.hoist(&pc, pre, false)?;
    let state = tr.sampler_state(tex).unwrap_or_else(|| SAMPLER_DEFAULT_STATE.to_string());
    // Compute shaders (GL_NV_compute_shader_derivatives): the derivatives from the invocations of the quad.
    let rho: String;
    if st.dim == SamplerDim::Cube {
        cube_duv_helper(tr)?;
        let dx = query_deriv(tr, &p, 'x', pre)?;
        let dy = query_deriv(tr, &p, 'y', pre)?;
        rho = format!(
            "(max(length(_w_cubeduv({pcode}, {dx})), length(_w_cubeduv({pcode}, {dy}))) * f32(textureDimensions({tex}, 0i).x))",
            pcode = p.code
        );
    } else if n == 1 {
        let dx = query_deriv(tr, &p, 'x', pre)?;
        let dy = query_deriv(tr, &p, 'y', pre)?;
        rho = format!("(max(abs({dx}), abs({dy})) * f32(textureDimensions({tex}, 0i).x))");
    } else {
        let size = if n == 2 { format!("vec2<f32>(textureDimensions({tex}, 0i).xy)") } else { format!("vec3<f32>(textureDimensions({tex}, 0i))") };
        let dx = query_deriv(tr, &p, 'x', pre)?;
        let dy = query_deriv(tr, &p, 'y', pre)?;
        rho = format!("max(length({dx} * {size}), length({dy} * {size}))");
    }
    tr.helper(
        "_w_qlod",
        "fn _w_qlod(rho: f32, nl: i32, st: _WSmpState) -> vec2<f32> {
  let lam = log2(rho) + bitcast<f32>(st.p.z);
  let mip = (st.p.w >> 8u) & 3i;
  let lc = clamp(lam, st.l.x, st.l.y);
  let c = select(0.0f, 0.5f, (st.p.w & 64i) != 0i && mip == 1i);
  if (mip == 0i || nl <= 1i || lc <= c) { return vec2<f32>(0.0f, lam); }
  let q = f32(nl - 1i);
  if (mip == 1i) { return vec2<f32>(clamp(ceil(lc + 0.5f) - 1.0f, 0.0f, q), lam); }
  return vec2<f32>(clamp(lc, 0.0f, q), lam);
}",
    );
    Ok(EV::new(format!("_w_qlod({rho}, i32(textureNumLevels({tex})), {state})"), vec(ScalarKind::Float, 2)))
}

/// ESSL texture lookup overloads that do not exist (ESSL 3.20 section 8.9.2): texelFetch / textureProj on cube maps,
/// projective lookups on arrays, and the shadow lookups that only GL_EXT_texture_shadow_lod adds (textureLod on
/// cube and array shadow samplers, textureOffset on sampler2DArrayShadow, texture with bias on sampler2DArrayShadow).
pub fn check_es_texture_overload(tr: &mut Translator, name: &str, st: &SamplerType, nargs: usize, line: i64) -> Result<()> {
    let Some(call) = parse_tex_name(name) else { return Ok(()) };
    if name.starts_with("textureGather") {
        return Ok(());
    }
    let shadow_lod = tr.es_ext_enabled.contains("GL_EXT_texture_shadow_lod");
    let cube = st.dim == SamplerDim::Cube;
    let mut bad = false;
    if call.base == TexBase::TexelFetch && (cube || st.shadow) {
        bad = true;
    }
    if call.proj && (cube || st.arrayed || st.dim == SamplerDim::Buffer || st.ms) {
        bad = true;
    }
    if st.shadow && !shadow_lod {
        if call.base == TexBase::TextureLod && (cube || st.arrayed) {
            bad = true;
        }
        if call.base == TexBase::Texture && call.offset && st.arrayed && st.dim == SamplerDim::D2 {
            bad = true;
        }
        if call.base == TexBase::Texture && !call.offset && !call.proj && st.arrayed && st.dim == SamplerDim::D2 && nargs > 2 {
            bad = true;
        }
    }
    if bad {
        return tr.fail(
            line,
            format!(
                "no matching overloaded function found for '{name}' with a {}{}{} sampler",
                if st.shadow { "shadow " } else { "" },
                st.dim.as_str(),
                if st.arrayed { " array" } else { "" }
            ),
        );
    }
    Ok(())
}
