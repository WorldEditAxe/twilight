//! KHR_blend_equation_advanced emulation (WebGPU only has the basic blend operations). Port of
//! `src/gl/blend-advanced.ts` (the equation list and `isAdvancedBlendEquation` / `advancedBlendBit` are in
//! `mappings.rs`).
//!
//! A draw using an advanced blend equation is rendered like a logic-op draw (see `logicop.rs` and
//! `draw/redirect.rs` `draw_redirected`): the fragment colors go to a temporary rgba16float "source" texture
//! (blending off) plus a coverage target, the destination attachment is copied, and a fullscreen composite pass
//! writes blend(source, destination) where coverage was recorded, with the equations of the extension
//! (premultiplied colors, X = Y = Z = 1).
//!
//! This is the non-coherent flavour of the extension: every fragment of a draw blends against the destination as it
//! was before the draw. Overlapping fragments of one draw are composited once (the last one wins); the
//! specification leaves that undefined without GL_KHR_blend_equation_advanced_coherent (applications separate such
//! draws with glBlendBarrier, which needs no work here). Each such draw costs a destination copy, a redirected pass
//! and a composite pass.

use crate::enums::*;
use crate::types::GLenum;

/// WGSL expression of f(Cs, Cd) (unpremultiplied vec3 `cs`, `cd`) of an advanced equation (TS `blendFn`; `None`: not
/// an advanced equation).
fn blend_fn(e: GLenum) -> Option<String> {
    // The TS `per`: the scalar expression applied to each of the three channels.
    let per = |f: &str| {
        let ch: Vec<String> = (0..3).map(|i| replace_word(&replace_word(f, 's', &format!("cs[{i}]")), 'd', &format!("cd[{i}]"))).collect();
        format!("vec3<f32>({})", ch.join(", "))
    };
    Some(match e {
        GL_MULTIPLY_KHR => "cs * cd".into(),
        GL_SCREEN_KHR => "cs + cd - cs * cd".into(),
        GL_OVERLAY_KHR => per("select(1.0f - 2.0f * (1.0f - s) * (1.0f - d), 2.0f * s * d, d <= 0.5f)"),
        GL_DARKEN_KHR => "min(cs, cd)".into(),
        GL_LIGHTEN_KHR => "max(cs, cd)".into(),
        GL_COLORDODGE_KHR => per("colorDodge(s, d)"),
        GL_COLORBURN_KHR => per("colorBurn(s, d)"),
        GL_HARDLIGHT_KHR => per("select(1.0f - 2.0f * (1.0f - s) * (1.0f - d), 2.0f * s * d, s <= 0.5f)"),
        GL_SOFTLIGHT_KHR => per("softLight(s, d)"),
        GL_DIFFERENCE_KHR => "abs(cs - cd)".into(),
        GL_EXCLUSION_KHR => "cs + cd - 2.0f * cs * cd".into(),
        GL_HSL_HUE_KHR => "setLumSat(cs, cd, cd)".into(),
        GL_HSL_SATURATION_KHR => "setLumSat(cd, cs, cd)".into(),
        GL_HSL_COLOR_KHR => "setLum(cs, cd)".into(),
        GL_HSL_LUMINOSITY_KHR => "setLum(cd, cs)".into(),
        _ => return None,
    })
}

/// The WGSL of the weights p0, p1, p2 of overlap mode `overlap` (NV_blend_equation_advanced; `GL_UNCORRELATED_NV` is the
/// default).
fn overlap_weights(overlap: GLenum) -> [&'static str; 3] {
    match overlap {
        GL_CONJOINT_NV => ["min(s.a, d.a)", "max(s.a - d.a, 0.0f)", "max(d.a - s.a, 0.0f)"],
        GL_DISJOINT_NV => ["max(s.a + d.a - 1.0f, 0.0f)", "min(s.a, 1.0f - d.a)", "min(d.a, 1.0f - s.a)"],
        _ => ["s.a * d.a", "s.a * (1.0f - d.a)", "d.a * (1.0f - s.a)"],
    }
}

/// `s.replace(/\bw\b/g, with)` for a single-letter identifier `w`.
fn replace_word(s: &str, w: char, with: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::new();
    for (i, &c) in b.iter().enumerate() {
        let before = i > 0 && is_word(b[i - 1]);
        let after = i + 1 < b.len() && is_word(b[i + 1]);
        if c == w && !before && !after {
            out.push_str(with);
        } else {
            out.push(c);
        }
    }
    out
}

const HELPERS: &str = "
fn colorDodge(s: f32, d: f32) -> f32 {
  if (d <= 0.0f) { return 0.0f; }
  if (s < 1.0f) { return min(1.0f, d / (1.0f - s)); }
  return 1.0f;
}
fn colorBurn(s: f32, d: f32) -> f32 {
  if (d >= 1.0f) { return 1.0f; }
  if (s > 0.0f) { return 1.0f - min(1.0f, (1.0f - d) / s); }
  return 0.0f;
}
fn softLight(s: f32, d: f32) -> f32 {
  if (s <= 0.5f) { return d - (1.0f - 2.0f * s) * d * (1.0f - d); }
  if (d <= 0.25f) { return d + (2.0f * s - 1.0f) * d * ((16.0f * d - 12.0f) * d + 3.0f); }
  return d + (2.0f * s - 1.0f) * (sqrt(d) - d);
}
fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.30f, 0.59f, 0.11f)); }
fn minv(c: vec3<f32>) -> f32 { return min(min(c.r, c.g), c.b); }
fn maxv(c: vec3<f32>) -> f32 { return max(max(c.r, c.g), c.b); }
fn setLum(cbase: vec3<f32>, clum: vec3<f32>) -> vec3<f32> {
  let lbase = lum(cbase);
  let llum = lum(clum);
  let color = cbase + vec3<f32>(llum - lbase);
  let mn = minv(color);
  let mx = maxv(color);
  if (mn < 0.0f) { return vec3<f32>(llum) + (color - vec3<f32>(llum)) * llum / (llum - mn); }
  if (mx > 1.0f) { return vec3<f32>(llum) + (color - vec3<f32>(llum)) * (1.0f - llum) / (mx - llum); }
  return color;
}
fn setLumSat(cbase: vec3<f32>, csat: vec3<f32>, clum: vec3<f32>) -> vec3<f32> {
  let minbase = minv(cbase);
  let sbase = maxv(cbase) - minbase;
  let ssat = maxv(csat) - minv(csat);
  var color = vec3<f32>(0.0f);
  if (sbase > 0.0f) { color = (cbase - vec3<f32>(minbase)) * ssat / sbase; }
  return setLum(color, clum);
}
fn premultiply(c: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(c.rgb * c.a, c.a);
}
fn unpremultiply(c: vec4<f32>) -> vec3<f32> {
  if (c.a == 0.0f) { return vec3<f32>(0.0f); }
  return c.rgb / c.a;
}
";

/// The WGSL of the composite pass of advanced equation `eq` into a target of `format` (the template of TS
/// `AdvancedBlendCompositor.pipeline`); `None`: not an advanced equation.
pub fn advanced_blend_wgsl(eq: GLenum, format: gpu::TextureFormat, samples: u32, overlap: GLenum, premultiplied: bool) -> Option<String> {
    advanced_blend_wgsl_text(eq, format, samples, overlap, premultiplied).map(|wgsl| gl_shader::tag_wgsl!("composite pass of the KHR_blend_equation_advanced emulation: blends the colors the draw rendered to a \
         temporary texture with the attachment's previous colors where the draw recorded coverage. The equation, \
         the overlap mode and the sample count are baked into the text.", wgsl))
}

fn advanced_blend_wgsl_text(eq: GLenum, format: gpu::TextureFormat, samples: u32, overlap: GLenum, premultiplied: bool) -> Option<String> {
    let f = blend_fn(eq)?;
    let ms = samples > 1;
    let tex = if ms { "texture_multisampled_2d<f32>" } else { "texture_2d<f32>" };
    // Fixed-point buffers clamp the source and destination colors to [0, 1] (the extension's equations are defined
    // for that range); floating-point buffers keep them.
    let clamp = !format.as_str().contains("float");
    let cl = |e: &str| if clamp { format!("clamp({e}, vec4<f32>(0.0f), vec4<f32>(1.0f))") } else { e.to_string() };
    // A non-premultiplied source color is multiplied by its alpha (NV_blend_equation_advanced, BLEND_PREMULTIPLIED_SRC_NV).
    let src = if premultiplied { cl("textureLoad(ts, ic, k)") } else { format!("premultiply({})", cl("textureLoad(ts, ic, k)")) };
    let sample_arg = if ms { ", @builtin(sample_index) si: u32" } else { "" };
    let k = if ms { "i32(si)" } else { "0i" };
    let [w0, w1, w2] = overlap_weights(overlap);
    Some(format!(
        "{HELPERS}
@group(0) @binding(0) var ts: {tex};
@group(0) @binding(1) var td: {tex};
@group(0) @binding(2) var tc: {tex};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0f - 1.0f, 0.0f, 1.0f);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>{sample_arg}) -> @location(0) vec4<f32> {{
  let ic = vec2<i32>(floor(pos.xy));
  let k = {k};
  if (textureLoad(tc, ic, k).r < 0.5f) {{ discard; }}
  let s = {s};
  let d = {d};
  let cs = unpremultiply(s);
  let cd = unpremultiply(d);
  let p0 = {w0};
  let p1 = {w1};
  let p2 = {w2};
  let f = {f};
  return vec4<f32>(f * p0 + cs * p1 + cd * p2, p0 + p1 + p2);
}}",
        s = src,
        d = cl("textureLoad(td, ic, k)"),
        w0 = w0,
        w1 = w1,
        w2 = w2,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_channel_expressions() {
        assert_eq!(blend_fn(GL_COLORDODGE_KHR).unwrap(), "vec3<f32>(colorDodge(cs[0], cd[0]), colorDodge(cs[1], cd[1]), colorDodge(cs[2], cd[2]))");
        assert_eq!(
            blend_fn(GL_OVERLAY_KHR).unwrap(),
            "vec3<f32>(select(1.0f - 2.0f * (1.0f - cs[0]) * (1.0f - cd[0]), 2.0f * cs[0] * cd[0], cd[0] <= 0.5f), \
             select(1.0f - 2.0f * (1.0f - cs[1]) * (1.0f - cd[1]), 2.0f * cs[1] * cd[1], cd[1] <= 0.5f), \
             select(1.0f - 2.0f * (1.0f - cs[2]) * (1.0f - cd[2]), 2.0f * cs[2] * cd[2], cd[2] <= 0.5f))"
        );
        assert_eq!(blend_fn(GL_MULTIPLY_KHR).unwrap(), "cs * cd");
        assert!(blend_fn(GL_FUNC_ADD).is_none());
    }

    #[test]
    fn clamping_follows_the_format() {
        let w = advanced_blend_wgsl(GL_MULTIPLY_KHR, gpu::TextureFormat::Rgba8Unorm, 1, GL_UNCORRELATED_NV, true).unwrap();
        assert!(w.contains("let s = clamp(textureLoad(ts, ic, k), vec4<f32>(0.0f), vec4<f32>(1.0f));"));
        assert!(w.contains("let f = cs * cd;"));
        let w = advanced_blend_wgsl(GL_MULTIPLY_KHR, gpu::TextureFormat::Rgba16Float, 4, GL_UNCORRELATED_NV, true).unwrap();
        assert!(w.contains("let p0 = s.a * d.a;"));
        let w = advanced_blend_wgsl(GL_MULTIPLY_KHR, gpu::TextureFormat::Rgba16Float, 1, GL_CONJOINT_NV, true).unwrap();
        assert!(w.contains("let p1 = max(s.a - d.a, 0.0f);"));
        let w = advanced_blend_wgsl(GL_MULTIPLY_KHR, gpu::TextureFormat::Rgba16Float, 4, GL_UNCORRELATED_NV, true).unwrap();
        assert!(w.contains("let s = textureLoad(ts, ic, k);"));
        assert!(w.contains("var tc: texture_multisampled_2d<f32>;"));
        assert!(w.contains("let k = i32(si);"));
        let w = advanced_blend_wgsl(GL_MULTIPLY_KHR, gpu::TextureFormat::Rgba16Float, 1, GL_UNCORRELATED_NV, false).unwrap();
        assert!(w.contains("let s = premultiply(textureLoad(ts, ic, k));"));
    }
}

/// The composite pass of a blend with the second output of the fragment shader on a device without dual-source blending: `factors` are the
/// equations and the factors of the attachment (`rgb`, `alpha`, source `rgb`, destination `rgb`, source `alpha`, destination `alpha`), and the
/// inputs the first output, the destination, the coverage and the second output.
pub fn dual_source_blend_wgsl(factors: [GLenum; 6], constant: [f32; 4], lo: Option<f32>, samples: u32) -> String {
    let [eq_rgb, eq_alpha, src_rgb, dst_rgb, src_alpha, dst_alpha] = factors;
    let ms = samples > 1;
    let tex = if ms { "texture_multisampled_2d<f32>" } else { "texture_2d<f32>" };
    let sample_arg = if ms { ", @builtin(sample_index) si: u32" } else { "" };
    let k = if ms { "i32(si)" } else { "0i" };
    // (Normalized formats, also where 32-bit floats hold them, clamp the colors, the constant and the result.)
    let cl = |e: String| match lo {
        Some(lo) => format!("clamp({e}, vec4<f32>({lo:?}f), vec4<f32>(1.0f))"),
        None => e,
    };
    let factor = |f: GLenum, alpha: bool| -> String {
        let pick = |v: &str| if alpha { format!("{v}.a") } else { format!("{v}.rgb") };
        let all = |v: &str| if alpha { v.to_string() } else { format!("vec3<f32>({v})") };
        match f {
            GL_ZERO => all("0.0f"),
            GL_ONE => all("1.0f"),
            GL_SRC_COLOR => pick("s"),
            GL_ONE_MINUS_SRC_COLOR => format!("(1.0f - {})", pick("s")),
            GL_DST_COLOR => pick("d"),
            GL_ONE_MINUS_DST_COLOR => format!("(1.0f - {})", pick("d")),
            GL_SRC_ALPHA => all("s.a"),
            GL_ONE_MINUS_SRC_ALPHA => all("(1.0f - s.a)"),
            GL_DST_ALPHA => all("d.a"),
            GL_ONE_MINUS_DST_ALPHA => all("(1.0f - d.a)"),
            GL_CONSTANT_COLOR => pick("c"),
            GL_ONE_MINUS_CONSTANT_COLOR => format!("(1.0f - {})", pick("c")),
            GL_CONSTANT_ALPHA => all("c.a"),
            GL_ONE_MINUS_CONSTANT_ALPHA => all("(1.0f - c.a)"),
            GL_SRC_ALPHA_SATURATE => if alpha { "1.0f".to_string() } else { "vec3<f32>(min(s.a, 1.0f - d.a))".to_string() },
            GL_SRC1_COLOR => pick("t"),
            GL_ONE_MINUS_SRC1_COLOR => format!("(1.0f - {})", pick("t")),
            GL_SRC1_ALPHA => all("t.a"),
            GL_ONE_MINUS_SRC1_ALPHA => all("(1.0f - t.a)"),
            _ => all("0.0f"),
        }
    };
    let blend = |eq: GLenum, alpha: bool, src: GLenum, dst: GLenum| -> String {
        let (sv, dv) = if alpha { ("s.a", "d.a") } else { ("s.rgb", "d.rgb") };
        let (a, b) = (format!("{sv} * {}", factor(src, alpha)), format!("{dv} * {}", factor(dst, alpha)));
        match eq {
            GL_FUNC_SUBTRACT => format!("{a} - {b}"),
            GL_FUNC_REVERSE_SUBTRACT => format!("{b} - {a}"),
            GL_MIN => format!("min({sv}, {dv})"),
            GL_MAX => format!("max({sv}, {dv})"),
            _ => format!("{a} + {b}"),
        }
    };
    let [c0, c1, c2, c3] = constant;
    let text = format!(
        "
@group(0) @binding(0) var ts: {tex};
@group(0) @binding(1) var td: {tex};
@group(0) @binding(2) var tc: {tex};
@group(0) @binding(3) var tt: {tex};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0f - 1.0f, 0.0f, 1.0f);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>{sample_arg}) -> @location(0) vec4<f32> {{
  let ic = vec2<i32>(floor(pos.xy));
  let k = {k};
  if (textureLoad(tc, ic, k).r < 0.5f) {{ discard; }}
  let s = {s};
  let d = {d};
  let t = {t};
  let c = {c};
  return {result};
}}",
        result = cl(format!("vec4<f32>({}, {})", blend(eq_rgb, false, src_rgb, dst_rgb), blend(eq_alpha, true, src_alpha, dst_alpha))),
        s = cl("textureLoad(ts, ic, k)".to_string()),
        d = cl("textureLoad(td, ic, k)".to_string()),
        t = cl("textureLoad(tt, ic, k)".to_string()),
        c = cl(format!("vec4<f32>({c0:?}f, {c1:?}f, {c2:?}f, {c3:?}f)")),
    );
    gl_shader::tag_wgsl!("composite pass of ARB_blend_func_extended on a device without dual-source blending: blends the two outputs of the draw with the attachment's previous colors where the draw recorded coverage.", text)
}
