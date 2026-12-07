//! WGSL of the internal passes (port of the shader strings of `src/gl/utils.ts`).
//!
//! The generators are pure functions of small keys so that every shader a context can create is listed by
//! [`all_wgsl`] and validated by `tools/validate-wgsl.mjs`.

use super::{BlitShaderKey, ModuleKey, SampleKind, SampleSel, Scalar, SrcMs, Swizzle};

/// The uniform block shared by the blit-like passes: source rect (x, y, w, h in source texels), source size,
/// frag depth, (unused), viewport (x, y, w, h), extra parameters.
const PARAMS: &str = "struct Params { rect: vec4<f32>, size: vec2<f32>, depth: f32, samples: f32, vp: vec4<f32>, extra: vec4<f32> }
@group(0) @binding(0) var<uniform> P: Params;";

/// The fullscreen triangle: `uv` is recomputed per fragment from the viewport (varyings may round differently
/// across the triangle), so the vertex output is only the position.
const VS: &str = "struct VO { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4<f32>(xy * 2.0 - 1.0, P.depth, 1.0);
  o.uv = vec2<f32>(xy.x, 1.0 - xy.y);
  return o;
}";

const BOUNDS: &str = "if (any(pc < vec2<f32>(0.0)) || any(pc >= P.size)) { discard; }\n  ";

/// Four loads of a 2x2 neighbourhood mixed bilinearly by hand (formats that cannot be sampled with a filter).
fn manual_bilinear(bounds: &str) -> String {
    let ld = |o: &str| {
        format!("textureLoad(t, clamp(i0 + vec2<i32>({o}), vec2<i32>(0), vec2<i32>(P.size) - vec2<i32>(1)), 0)")
    };
    format!(
        "let pc = P.rect.xy + uv * P.rect.zw;\n  {bounds}let b = pc - vec2<f32>(0.5);\n  let i0 = vec2<i32>(floor(b));\n  let f = fract(b);\n  let v = mix(mix({}, {}, f.x), mix({}, {}, f.x), f.y);",
        ld("0, 0"),
        ld("1, 0"),
        ld("0, 1"),
        ld("1, 1")
    )
}

/// The WGSL load of sample `s` of a multisample source (`Native`: multisampled texture, `Layered`: sample layers).
fn load_sample(src: SrcMs, s: &str) -> String {
    match src {
        SrcMs::Layered => format!("textureLoad(t, ic, {s}, 0)"),
        _ => format!("textureLoad(t, ic, {s})"),
    }
}

/// The sample index expression of a fixed / per-sample read.
fn sample_arg(sel: SampleSel) -> &'static str {
    match sel {
        SampleSel::Fixed => "i32(P.extra.x)",
        SampleSel::PerSample => "i32(si)",
        SampleSel::Resolve => "0",
    }
}

/// The texture declaration of a multisample (or sample-layer) source of the given scalar type name.
fn ms_texture(src: SrcMs, scalar: &str, depth: bool) -> String {
    let ty = match (src, depth) {
        (SrcMs::Layered, true) => "texture_depth_2d_array".to_string(),
        (SrcMs::Layered, false) => format!("texture_2d_array<{scalar}>"),
        (_, true) => "texture_depth_multisampled_2d".to_string(),
        (_, false) => format!("texture_multisampled_2d<{scalar}>"),
    };
    format!("@group(0) @binding(1) var t: {ty};")
}

/// The blit shader of `k`.
pub(super) fn blit(k: &BlitShaderKey) -> String {
    gl_shader::tag_wgsl!(
        "render pass of the engine's internal color and depth blits (glBlitFramebuffer and copies between \
         formats): samples the source with the filtering, swizzle, clipping and sample selection of its key \
         into the destination.",
        blit_text(k)
    )
}

fn blit_text(k: &BlitShaderKey) -> String {
    let bounds = if k.clip { BOUNDS } else { "" };
    let coord = format!(
        "let pc = P.rect.xy + uv * P.rect.zw;\n  {bounds}let ic = clamp(vec2<i32>(floor(pc)), vec2<i32>(0), vec2<i32>(P.size) - vec2<i32>(1));"
    );
    let ms = k.src != SrcMs::Single;
    let per_sample = ms && k.sel == SampleSel::PerSample;
    let (tex, body) = if ms {
        let one = format!("{coord}\n  let v = {};", load_sample(k.src, sample_arg(k.sel)));
        match k.kind {
            SampleKind::Depth => (ms_texture(k.src, "f32", true), one),
            SampleKind::Sint => (ms_texture(k.src, "i32", false), one),
            SampleKind::Uint => (ms_texture(k.src, "u32", false), one),
            // Float color: a resolve averages the samples.
            SampleKind::Float | SampleKind::Unfilterable if k.sel == SampleSel::Resolve => (
                ms_texture(k.src, "f32", false),
                format!(
                    "{coord}\n  var v = vec4<f32>(0.0);\n  let n = i32(P.samples);\n  for (var s = 0; s < n; s++) {{ v += {}; }}\n  v = v / f32(n);",
                    load_sample(k.src, "s")
                ),
            ),
            SampleKind::Float | SampleKind::Unfilterable => (ms_texture(k.src, "f32", false), one),
        }
    } else {
        match k.kind {
            SampleKind::Depth => (
                "@group(0) @binding(1) var t: texture_depth_2d;".to_string(),
                // Depth cannot be filtered by a sampler: bilinear by hand (mipmap generation).
                if k.linear { manual_bilinear(bounds) } else { format!("{coord}\n  let v = textureLoad(t, ic, 0);") },
            ),
            SampleKind::Sint | SampleKind::Uint => {
                let st = if k.kind == SampleKind::Sint { "i32" } else { "u32" };
                (
                    format!("@group(0) @binding(1) var t: texture_2d<{st}>;"),
                    format!("{coord}\n  let v = textureLoad(t, ic, 0);"),
                )
            }
            SampleKind::Unfilterable => (
                "@group(0) @binding(1) var t: texture_2d<f32>;".to_string(),
                if k.linear { manual_bilinear(bounds) } else { format!("{coord}\n  let v = textureLoad(t, ic, 0);") },
            ),
            SampleKind::Float => (
                "@group(0) @binding(1) var t: texture_2d<f32>;\n@group(0) @binding(2) var s: sampler;".to_string(),
                format!("let pc = P.rect.xy + uv * P.rect.zw;\n  {bounds}let v = textureSampleLevel(t, s, pc / P.size, 0.0);"),
            ),
        }
    };
    let out = k.out.wgsl();
    let (fs_out, ret) = if k.depth {
        ("@builtin(frag_depth) f32".to_string(), if k.kind == SampleKind::Depth { "v" } else { "f32(v.x)" }.to_string())
    } else {
        let ret = if k.kind == SampleKind::Depth {
            format!("vec4<{out}>({out}(v), {out}(0), {out}(0), {out}(1))")
        } else {
            swizzle_expr(out, k.swizzle)
        };
        (format!("@location(0) vec4<{out}>"), ret)
    };
    let si = if per_sample { ", @builtin(sample_index) si: u32" } else { "" };
    format!(
        "{PARAMS}\n{tex}\n{VS}\n@fragment fn fs(@builtin(position) fp: vec4<f32>{si}) -> {fs_out} {{\n  let uv = (fp.xy - P.vp.xy) / P.vp.zw;\n  {body}\n  return {ret};\n}}\n"
    )
}

/// `vec4<out>(v.<swizzle>)`, with '0' / '1' channels constant.
fn swizzle_expr(out: &str, sw: Swizzle) -> String {
    if sw == Swizzle::IDENTITY {
        return format!("vec4<{out}>(v)");
    }
    if sw.0.iter().all(|c| b"xyzw".contains(c)) {
        let s: String = sw.0.iter().map(|&c| c as char).collect();
        return format!("vec4<{out}>(v.{s})");
    }
    let parts: Vec<String> = sw
        .0
        .iter()
        .map(|&c| if c == b'0' || c == b'1' { format!("{out}({})", c as char) } else { format!("{out}(v.{})", c as char) })
        .collect();
    format!("vec4<{out}>({})", parts.join(", "))
}

/// The stencil-bit blit shader: `bit < 0` has no test (the region is cleared), else fragments whose source
/// stencil bit is 0 are discarded.
pub(super) fn stencil_blit(bit: i8, clip: bool, src: SrcMs, sel: SampleSel) -> String {
    gl_shader::tag_wgsl!(
        "render pass of a stencil blit: drawn once per stencil bit (and once untested to clear the region), \
         discarding the fragments whose source stencil bit is 0, so that the stencil operation sets that bit only \
         where the source has it.",
        stencil_blit_text(bit, clip, src, sel)
    )
}

fn stencil_blit_text(bit: i8, clip: bool, src: SrcMs, sel: SampleSel) -> String {
    let clip_test = if clip { "if (any(tc < vec2<f32>(0.0)) || any(tc >= P.size)) { discard; }" } else { "" };
    let per_sample = src != SrcMs::Single && sel == SampleSel::PerSample;
    let tex = match src {
        SrcMs::Single => "texture_2d<u32>",
        SrcMs::Native => "texture_multisampled_2d<u32>",
        SrcMs::Layered => "texture_2d_array<u32>",
    };
    let load = match src {
        SrcMs::Single => "textureLoad(t, ic, 0)".to_string(),
        SrcMs::Native => format!("textureLoad(t, ic, {})", sample_arg(sel)),
        SrcMs::Layered => format!("textureLoad(t, ic, {}, 0)", sample_arg(sel)),
    };
    let test = if bit < 0 { String::new() } else { format!("if (({load}.x & {}u) == 0u) {{ discard; }}", 1u32 << bit) };
    let si = if per_sample { ", @builtin(sample_index) si: u32" } else { "" };
    format!(
        "{PARAMS}\n@group(0) @binding(1) var t: {tex};\n{VS}\n@fragment fn fs(@builtin(position) fp: vec4<f32>{si}) {{\n  let uv = (fp.xy - P.vp.xy) / P.vp.zw;\n  let tc = P.rect.xy + uv * P.rect.zw;\n  {clip_test}\n  let ic = clamp(vec2<i32>(floor(tc)), vec2<i32>(0), vec2<i32>(P.size) - vec2<i32>(1));\n  {test}\n}}\n"
    )
}

/// EXT_framebuffer_multisample_blit_scaled: a float multisample source resolved and scaled in one pass. The
/// samples of a pixel form a grid (2: 2x1, 4: 2x2, 8: 2x4, 16: 4x4, 32: 8x4; numbered as Intel hardware, Mesa and
/// the reference shader of the extension's tests define them) and the destination bilinearly filters that grid.
pub(super) fn scaled_resolve(n: u32, layered: bool, out: Scalar) -> String {
    gl_shader::tag_wgsl!(
        "render pass of EXT_framebuffer_multisample_blit_scaled: resolves a float multisample source and scales \
         it in one pass, the destination bilinearly filtering the grid of samples of each source pixel.",
        scaled_resolve_text(n, layered, out)
    )
}

fn scaled_resolve_text(n: u32, layered: bool, out: Scalar) -> String {
    let map = match n {
        8 => "var M = array<i32, 8>(3, 7, 5, 0, 1, 2, 4, 6);",
        16 => "var M = array<i32, 16>(15, 10, 9, 7, 4, 1, 3, 13, 12, 2, 0, 6, 11, 8, 5, 14);",
        _ => "",
    };
    let idx = match n {
        2 => "i32(2.0 * f.x)",
        4 => "i32(2.0 * f.x + 4.0 * f.y)",
        8 => "M[i32(2.0 * f.x + 8.0 * f.y)]",
        16 => "M[i32(4.0 * f.x + 16.0 * f.y)]",
        32 => "i32(8.0 * f.x) + 8 * i32(4.0 * f.y)",
        _ => "0",
    };
    let (tex, load) = if layered {
        ("texture_2d_array<f32>", "textureLoad(t, vec2<i32>(c), s, 0)")
    } else {
        ("texture_multisampled_2d<f32>", "textureLoad(t, vec2<i32>(c), s)")
    };
    let out = out.wgsl();
    format!(
        "{PARAMS}\n@group(0) @binding(1) var t: {tex};\n{VS}
fn fetch(c: vec2<f32>) -> vec4<f32> {{
  {map}
  let f = fract(c);
  let s = {idx};
  return {load};
}}
@fragment fn fs(@builtin(position) fp: vec4<f32>) -> @location(0) vec4<{out}> {{
  let uv = (fp.xy - P.vp.xy) / P.vp.zw;
  let sc = P.extra.xy;
  let inv = vec2<f32>(1.0) / sc;
  var c = (P.rect.xy + uv * P.rect.zw - 0.5 * inv) * sc;
  c = clamp(c, vec2<f32>(0.0), sc * P.size - vec2<f32>(1.0));
  let w = fract(c);
  let b = floor(c) * inv;
  let v = mix(mix(fetch(b), fetch(b + vec2<f32>(inv.x, 0.0)), w.x), mix(fetch(b + vec2<f32>(0.0, inv.y)), fetch(b + inv), w.x), w.y);
  return vec4<{out}>(v);
}}
"
    )
}

/// The 3D mipmap shader: the average of the (up to) 2x2x2 texels of the level above.
pub(super) fn mip3d() -> String {
    gl_shader::tag_wgsl!(
        "render pass of 3D texture mipmap generation: each texel of a level is the average of the up to 2x2x2 \
         texels of the level above.",
        mip3d_text()
    )
}

fn mip3d_text() -> String {
    format!(
        "{PARAMS}\n@group(0) @binding(1) var t: texture_3d<f32>;\n{VS}\n@fragment fn fs(@builtin(position) fp: vec4<f32>) -> @location(0) vec4<f32> {{
  let src = vec3<i32>(textureDimensions(t, 0));
  let d = vec3<i32>(i32(fp.x), i32(fp.y), i32(P.extra.x)) * 2;
  var s = vec4<f32>(0.0);
  var n = 0.0;
  for (var k = 0; k < 2; k++) {{ for (var j = 0; j < 2; j++) {{ for (var i = 0; i < 2; i++) {{
    let c = d + vec3<i32>(i, j, k);
    if (all(c < src)) {{ s += textureLoad(t, c, 0); n += 1.0; }}
  }} }} }}
  return s / max(n, 1.0);
}}
"
    )
}

/// The clear-quad shader of the given color slots (`None`: no output at that location).
pub(super) fn clear(slots: &[Option<Scalar>]) -> String {
    gl_shader::tag_wgsl!(
        "render pass that clears targets inside an open render pass by drawing a fullscreen quad (a masked clear \
         that a load operation cannot express): writes the clear colors to the color slots of its key and the \
         clear depth as the fragment depth.",
        clear_text(slots)
    )
}

fn clear_text(slots: &[Option<Scalar>]) -> String {
    let mut outs = Vec::new();
    let mut sets = Vec::new();
    for (i, s) in slots.iter().enumerate() {
        let Some(s) = s else { continue };
        outs.push(format!("@location({i}) c{i}: vec4<{}>,", s.wgsl()));
        sets.push(match s {
            Scalar::F32 => format!("o.c{i} = P.color;"),
            Scalar::I32 => format!("o.c{i} = bitcast<vec4<i32>>(P.icolor);"),
            Scalar::U32 => format!("o.c{i} = P.icolor;"),
        });
    }
    let (decl, ret, body) = if outs.is_empty() {
        (String::new(), String::new(), String::new())
    } else {
        (
            format!("struct FO {{ {} }}", outs.join(" ")),
            "-> FO ".to_string(),
            format!("var o: FO; {} return o;", sets.join(" ")),
        )
    };
    format!(
        "struct Params {{ color: vec4<f32>, icolor: vec4<u32>, depth: f32 }}\n@group(0) @binding(0) var<uniform> P: Params;\n{VS}\n{decl}\n@fragment fn fs() {ret}{{\n  {body}\n}}\n"
    )
}

/// EXT_texture_shared_exponent packing of an rgba16float region into a buffer (rows padded to 256 bytes).
pub(super) fn rgb9e5_pack() -> String {
    gl_shader::tag_wgsl!(
        "compute pass of EXT_texture_shared_exponent: packs a region of an rgba16float texture into RGB9_E5 words \
         in a buffer (rows padded to 256 bytes).",
        rgb9e5_pack_text()
    )
}

fn rgb9e5_pack_text() -> String {
    "struct Prm { r: vec4<u32> }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> outw: array<u32>;
@group(0) @binding(2) var<uniform> P: Prm;
fn pack(c: vec3<f32>) -> u32 {
  // NaN and negative components are 0, larger ones clamp to the largest RGB9_E5 value (511 / 512 * 2^16).
  let rc = select(vec3<f32>(0.0), min(c, vec3<f32>(65408.0)), c > vec3<f32>(0.0));
  let maxc = max(rc.x, max(rc.y, rc.z));
  var ep = 0i;
  if (maxc >= exp2(-16.0)) {
    ep = i32(floor(log2(maxc))) + 16i;
    // log2 rounding guards: 2^(ep - 16) <= maxc < 2^(ep - 15).
    if (exp2(f32(ep - 16i)) > maxc) { ep -= 1i; } else if (exp2(f32(ep - 15i)) <= maxc) { ep += 1i; }
  }
  var denom = exp2(f32(ep - 24i));
  if (floor(maxc / denom + 0.5) >= 512.0) { denom *= 2.0; ep += 1i; }
  let m = min(vec3<u32>(floor(rc / denom + 0.5)), vec3<u32>(511u));
  return m.x | (m.y << 9u) | (m.z << 18u) | (u32(ep) << 27u);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= P.r.z || id.y >= P.r.w) { return; }
  let v = textureLoad(src, vec2<i32>(i32(P.r.x + id.x), i32(P.r.y + id.y)), 0);
  outw[id.y * (((P.r.z * 4u + 255u) / 256u) * 64u) + id.x] = pack(v.rgb);
}
"
    .to_string()
}

/// Copies an rgb9e5ufloat level / layer (or 3D slice) into an rgba16float storage texture with alpha 1.
pub(super) fn rgb9e5_unpack(is_3d: bool) -> String {
    gl_shader::tag_wgsl!(
        "compute pass of EXT_texture_shared_exponent: copies an RGB9_E5 level, layer or 3D slice into an \
         rgba16float storage texture with alpha 1.",
        rgb9e5_unpack_text(is_3d)
    )
}

fn rgb9e5_unpack_text(is_3d: bool) -> String {
    let (ty, load) = if is_3d {
        ("texture_3d<f32>", "textureLoad(src, vec3<i32>(vec2<i32>(id.xy), i32(P.x)), i32(P.y))")
    } else {
        ("texture_2d_array<f32>", "textureLoad(src, vec2<i32>(id.xy), i32(P.x), i32(P.y))")
    };
    format!(
        "@group(0) @binding(0) var src: {ty};
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
  if (id.x >= P.z || id.y >= P.w) {{ return; }}
  let v = {load};
  textureStore(dst, vec2<i32>(id.xy), v);
}}
"
    )
}

/// The WGSL of a module key.
pub(super) fn source(key: &ModuleKey) -> String {
    match key {
        ModuleKey::Blit(k) => blit(k),
        ModuleKey::StencilBlit { bit, clip, src, sel } => stencil_blit(*bit, *clip, *src, *sel),
        ModuleKey::ScaledResolve { samples, layered, out } => scaled_resolve(*samples, *layered, *out),
        ModuleKey::Mip3d => mip3d(),
        ModuleKey::Clear(slots) => clear(slots),
        ModuleKey::Rgb9e5Pack => rgb9e5_pack(),
        ModuleKey::R11fPack => R11F_PACK.to_string(),
        ModuleKey::NormPack { n, bits, signed } => norm_pack(*n, *bits, *signed),
        ModuleKey::NormUnpack { n, bits, signed, format } => norm_unpack(*n, *bits, *signed, *format),
        ModuleKey::R11fUnpack => R11F_UNPACK.to_string(),
        ModuleKey::Rgb9e5Unpack { is_3d } => rgb9e5_unpack(*is_3d),
    }
}

#[cfg(any(test, feature = "wgsl-variants"))]
/// Every shader the passes can create: (name, WGSL), for validation with a real WGSL compiler.
pub(crate) fn all_wgsl() -> Vec<(String, String)> {
    let mut v = Vec::new();
    let kinds = [SampleKind::Float, SampleKind::Unfilterable, SampleKind::Sint, SampleKind::Uint, SampleKind::Depth];
    let swizzles = [Swizzle::IDENTITY, Swizzle(*b"wyzw"), Swizzle(*b"x001"), Swizzle(*b"zyxw")];
    for kind in kinds {
        for out in [Scalar::F32, Scalar::I32, Scalar::U32] {
            for depth in [false, true] {
                for linear in [false, true] {
                    for clip in [false, true] {
                        for (i, swizzle) in swizzles.iter().enumerate() {
                            if (depth || kind == SampleKind::Depth) && i > 0 || depth && out != Scalar::F32 {
                                continue;
                            }
                            let k = BlitShaderKey { kind, out, depth, linear, clip, swizzle: *swizzle, src: SrcMs::Single, sel: SampleSel::Resolve };
                            v.push((format!("blit-{kind:?}-{out:?}-d{depth}-l{linear}-c{clip}-s{i}"), blit(&k)));
                        }
                    }
                }
            }
        }
    }
    for bit in -1..8 {
        for clip in [false, true] {
            v.push((format!("stencil-blit-{bit}-c{clip}"), stencil_blit(bit, clip, SrcMs::Single, SampleSel::Resolve)));
        }
        for src in [SrcMs::Native, SrcMs::Layered] {
            for sel in [SampleSel::Resolve, SampleSel::Fixed, SampleSel::PerSample] {
                v.push((format!("stencil-blitms-{bit}-{src:?}-{sel:?}"), stencil_blit(bit, true, src, sel)));
            }
        }
    }
    for kind in kinds {
        for out in [Scalar::F32, Scalar::I32, Scalar::U32] {
            for depth in [false, true] {
                if depth && out != Scalar::F32 {
                    continue;
                }
                for src in [SrcMs::Native, SrcMs::Layered] {
                    for sel in [SampleSel::Resolve, SampleSel::Fixed, SampleSel::PerSample] {
                        let k = BlitShaderKey { kind, out, depth, linear: false, clip: true, swizzle: Swizzle::IDENTITY, src, sel };
                        v.push((format!("blitms-{kind:?}-{out:?}-d{depth}-{src:?}-{sel:?}"), blit(&k)));
                    }
                }
            }
        }
    }
    for n in [2, 4, 8, 16, 32] {
        for layered in [false, true] {
            for out in [Scalar::F32, Scalar::I32] {
                v.push((format!("scaledresolve-{n}-l{layered}-{out:?}"), scaled_resolve(n, layered, out)));
            }
        }
    }
    v.push(("mip3d".into(), mip3d()));
    let slots: [&[Option<Scalar>]; 5] = [
        &[],
        &[Some(Scalar::F32)],
        &[Some(Scalar::I32), None, Some(Scalar::U32)],
        &[Some(Scalar::F32), Some(Scalar::F32), Some(Scalar::I32), Some(Scalar::U32)],
        &[None, Some(Scalar::U32)],
    ];
    for (i, s) in slots.iter().enumerate() {
        v.push((format!("clear-{i}"), clear(s)));
    }
    v.push(("rgb9e5-pack".into(), rgb9e5_pack()));
    v.push(("rgb9e5-unpack-2d".into(), rgb9e5_unpack(false)));
    v.push(("rgb9e5-unpack-3d".into(), rgb9e5_unpack(true)));
    v
}

/// The texels of an rgba16float texture as the words of GL_R11F_G11F_B10F, in a buffer (see `Context::copy_r11f_stand_in`): the 11 and 10-bit
/// floats are the top bits of the half floats, whose exponents they share.
const R11F_PACK: &str = "
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> words: array<u32>;
struct P { o: vec2<u32>, size: vec2<u32>, pitch: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(2) var<uniform> p: P;
fn half(v: f32) -> u32 { return pack2x16float(vec2<f32>(max(v, 0.0f), 0.0f)) & 0x7fffu; }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.size.x || g.y >= p.size.y) { return; }
  let t = textureLoad(src, vec2<i32>(g.xy + p.o), 0);
  words[g.y * p.pitch + g.x] = (half(t.r) >> 4u) | ((half(t.g) >> 4u) << 11u) | ((half(t.b) >> 5u) << 22u);
}";

/// The words of GL_R11F_G11F_B10F in a buffer as the texels of an rgba16float texture.
const R11F_UNPACK: &str = "
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
struct P { o: vec2<u32>, size: vec2<u32>, pitch: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.size.x || g.y >= p.size.y) { return; }
  let w = words[g.y * p.pitch + g.x];
  let r = unpack2x16float((w & 0x7ffu) << 4u).x;
  let c = unpack2x16float(((w >> 11u) & 0x7ffu) << 4u).x;
  let b = unpack2x16float(((w >> 22u) & 0x3ffu) << 5u).x;
  textureStore(dst, vec2<i32>(g.xy), vec4<f32>(r, c, b, 1.0f));
}";

/// The float texels of a texture as the components of a normalized format of `n` components of `bits` bits, in a buffer: a row at a time, whose words
/// no other invocation writes.
fn norm_pack(n: u32, bits: u32, signed: bool) -> String {
    let scale = if signed { (1u32 << (bits - 1)) - 1 } else { (1u32 << bits) - 1 };
    let lo = if signed { "-1.0f" } else { "0.0f" };
    let (mask, bytes) = ((1u32 << bits) - 1, bits / 8);
    format!(
        "
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> words: array<u32>;
struct P {{ o: vec2<u32>, size: vec2<u32>, pitch: u32, a: u32, b: u32, c: u32 }}
@group(0) @binding(2) var<uniform> p: P;
fn value(v: f32) -> u32 {{ return u32(i32(round(clamp(v, {lo}, 1.0f) * {scale}.0f))) & {mask}u; }}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.y >= p.size.y) {{ return; }}
  var word = 0u;
  var at = 0u;
  for (var x = 0u; x < p.size.x; x++) {{
    let t = textureLoad(src, vec2<i32>(vec2<u32>(x, g.y) + p.o), 0);
    for (var k = 0u; k < {n}u; k++) {{
      word = word | (value(t[k]) << (8u * (at % 4u)));
      at = at + {bytes}u;
      if (at % 4u == 0u) {{ words[g.y * p.pitch + at / 4u - 1u] = word; word = 0u; }}
    }}
  }}
  if (at % 4u != 0u) {{ words[g.y * p.pitch + at / 4u] = word; }}
}}"
    )
}

/// The 16-bit components of a normalized format of `n` components, in a buffer, as the float texels of a texture of `format`.
/// WGSL `fn norm_value(r: f32) -> f32`: the integer `r` of a `bits`-bit normalized texel as its value, `r / (2^bits - 1)` (signed:
/// `max(r / (2^(bits-1) - 1), -1)`), correctly rounded as an upload makes it on the CPU. A division on the GPU need not be (nor an `fma` fused): the
/// 24 bits of the quotient by integer long division, rounded by the remainder (never a tie: the divisor is odd).
pub(crate) fn norm_value_wgsl(bits: u32, signed: bool) -> String {
    let scale = if signed { (1u32 << (bits - 1)) - 1 } else { (1u32 << bits) - 1 };
    let clamp = if signed { "max(-1.0f, sign(r) * b)" } else { "b" };
    format!(
        "fn norm_value(r: f32) -> f32 {{
  if (r == 0.0f) {{ return 0.0f; }}
  var rem = u32(abs(r));
  var e = 0i;
  loop {{ if (rem >= {scale}u) {{ break; }} rem = rem * 2u; e = e - 1i; }}
  var q = 0u;
  for (var i = 0u; i < 24u; i = i + 1u) {{
    q = q * 2u;
    if (rem >= {scale}u) {{ q = q | 1u; rem = rem - {scale}u; }}
    rem = rem * 2u;
  }}
  if (rem > {scale}u) {{
    q = q + 1u;
    if (q == 0x1000000u) {{ q = 0x800000u; e = e + 1i; }}
  }}
  let b = bitcast<f32>((u32(e + 127i) << 23u) | (q & 0x7fffffu));
  return {clamp};
}}"
    )
}

fn norm_unpack(n: u32, bits: u32, signed: bool, format: gpu::TextureFormat) -> String {
    let shift = 32 - bits;
    let raw = if signed { format!("f32(i32(v << {shift}u) >> {shift}u)") } else { "f32(v)".to_string() };
    let value = format!("norm_value({raw})");
    let helper = norm_value_wgsl(bits, signed);
    let (per, mask) = (32 / bits, (1u64 << bits) - 1);
    let f = format.as_str();
    let c = |k: u32, none: &str| if k < n { format!("comp(g.xy, {k}u)") } else { none.to_string() };
    let (c0, c1, c2, c3) = (c(0, "0.0f"), c(1, "0.0f"), c(2, "0.0f"), c(3, "1.0f"));
    format!(
        "
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var dst: texture_storage_2d<{f}, write>;
struct P {{ o: vec2<u32>, size: vec2<u32>, pitch: u32, a: u32, b: u32, c: u32 }}
@group(0) @binding(2) var<uniform> p: P;
{helper}
fn comp(t: vec2<u32>, k: u32) -> f32 {{
  let at = t.x * {n}u + k;
  let v = (words[t.y * p.pitch + at / {per}u] >> ({bits}u * (at % {per}u))) & {mask}u;
  return {value};
}}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= p.size.x || g.y >= p.size.y) {{ return; }}
  textureStore(dst, vec2<i32>(g.xy), vec4<f32>({c0}, {c1}, {c2}, {c3}));
}}"
    )
}
