//! glLogicOp emulation (WebGPU has neither logic ops nor framebuffer fetch). Port of `src/gl/logicop.ts`.
//!
//! A draw with GL_COLOR_LOGIC_OP enabled is rendered into a temporary "source" texture (plus an r8unorm coverage
//! target written by the fragment shader), the destination attachment is copied, and a fullscreen composite pass
//! writes logicop(source, destination) wherever coverage was recorded. Unsigned normalized formats operate on their
//! n-bit integer representation; integer formats on their bits. Floating-point and sRGB buffers are not affected
//! (as in GL).
//!
//! Fragments of one draw that overlap apply the op one after the other: for the ops that read the destination the
//! draw is made one primitive at a time (`draw::redirect_fetch::draw_primitive_ordered`, a composite each), the others
//! (CLEAR, COPY, COPY_INVERTED, SET, NOOP) composite the last fragment once. Draws of several primitives first capture
//! the window-space bounds of their primitives and are drawn in passes of primitives with disjoint bounds, a composite
//! per pass (`draw::logic_op_batch`; per primitive when the bounds cannot be captured). Draws that cannot be split (indirect
//! commands, GPU-written strip indices, instanced draws reading gl_InstanceID) and overlapping output primitives of
//! one geometry shader invocation or patch still composite once. The coverage target needs a free color attachment
//! slot (and bytes of the pass): without one the draw is made in groups of attachments (`Context::draw_in_groups`).
//! Each composite costs a destination copy, an extra pass and a composite pass per affected attachment.
//!
//! The TS `LogicOpCompositor` class is [`Context::composite_logic_op`] (pipelines cached in
//! `ctx.draw.redirect`, see `feedback_composite.rs` for the shared pass recording).

use gpu::TextureFormat;

use crate::enums::*;
use crate::types::GLenum;

/// WGSL expression of a GL logic op on u32 vectors `s` (source) and `d` (destination) (TS `logicOpExpr`).
pub fn logic_op_expr(op: GLenum) -> Option<&'static str> {
    Some(match op {
        GL_CLEAR => "vec4<u32>(0u)",
        GL_AND => "s & d",
        GL_AND_REVERSE => "s & ~d",
        GL_COPY => "s",
        GL_AND_INVERTED => "~s & d",
        GL_NOOP => "d",
        GL_XOR => "s ^ d",
        GL_OR => "s | d",
        GL_NOR => "~(s | d)",
        GL_EQUIV => "~(s ^ d)",
        GL_INVERT => "~d",
        GL_OR_REVERSE => "s | ~d",
        GL_COPY_INVERTED => "~s",
        GL_OR_INVERTED => "~s | d",
        GL_NAND => "~(s & d)",
        GL_SET => "vec4<u32>(0xffffffffu)",
        _ => return None,
    })
}

/// How the channels of a format are interpreted (TS `LogicFormat.kind`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogicKind {
    Unorm,
    Uint,
    Sint,
}

/// TS `LogicFormat`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LogicFormat {
    pub kind: LogicKind,
    /// Bits per channel (r, g, b, a); 0 for absent channels.
    pub bits: [u32; 4],
}

/// Normalized GL images keep their integer interpretation when their GPU storage
/// falls back to floating point. Actual floating-point GL images remain unaffected.
pub(crate) fn attachment_logic_format(format: TextureFormat, info: &crate::formats::FormatInfo) -> Option<LogicFormat> {
    if info.kind == crate::formats::ComponentKind::Unorm && format.as_str().contains("float") {
        let features = [gpu::Feature::TextureFormatsTier1].into_iter().collect();
        let native = crate::formats::format_info(info.internal, features)?;
        return logic_format(native.gpu);
    }
    logic_format(format)
}

/// How a color format takes part in logic ops (`None`: unaffected, e.g. float, snorm or sRGB) (TS `logicFormat`).
pub fn logic_format(f: TextureFormat) -> Option<LogicFormat> {
    let s = f.as_str();
    if s.ends_with("-srgb") || s.contains("float") || s.contains("snorm") {
        return None;
    }
    match s {
        "rgb10a2unorm" => return Some(LogicFormat { kind: LogicKind::Unorm, bits: [10, 10, 10, 2] }),
        "rgb10a2uint" => return Some(LogicFormat { kind: LogicKind::Uint, bits: [10, 10, 10, 2] }),
        "bgra8unorm" => return Some(LogicFormat { kind: LogicKind::Unorm, bits: [8, 8, 8, 8] }),
        _ => {}
    }
    // /^(r|rg|rgba)(8|16|32)(unorm|uint|sint)$/
    let (n, rest) = if let Some(r) = s.strip_prefix("rgba") {
        (4, r)
    } else if let Some(r) = s.strip_prefix("rg") {
        (2, r)
    } else if let Some(r) = s.strip_prefix('r') {
        (1, r)
    } else {
        return None;
    };
    let (b, kind) = [("8", 8u32), ("16", 16), ("32", 32)].iter().find_map(|(p, b)| rest.strip_prefix(p).map(|k| (*b, k)))?;
    let kind = match kind {
        "unorm" => LogicKind::Unorm,
        "uint" => LogicKind::Uint,
        "sint" => LogicKind::Sint,
        _ => return None,
    };
    let mut bits = [0; 4];
    for x in bits.iter_mut().take(n) {
        *x = b;
    }
    Some(LogicFormat { kind, bits })
}

/// The WGSL scalar type a texture of `kind` is sampled as.
pub(crate) fn scalar_of(kind: LogicKind) -> &'static str {
    match kind {
        LogicKind::Sint => "i32",
        LogicKind::Uint => "u32",
        LogicKind::Unorm => "f32",
    }
}

/// The WGSL of the composite pass of a logic op (the template of TS `LogicOpCompositor.pipeline`).
pub fn logic_op_wgsl(op: GLenum, lf: LogicFormat, samples: u32) -> String {
    gl_shader::tag_wgsl!(
        "composite pass of the glLogicOp emulation: writes logicop(source, destination) to the attachment \
         wherever the draw recorded coverage. The operation, the format class and the sample count are baked into \
         the text.",
        logic_op_wgsl_text(op, lf, samples)
    )
}

fn logic_op_wgsl_text(op: GLenum, lf: LogicFormat, samples: u32) -> String {
    let ms = samples > 1;
    let st = scalar_of(lf.kind);
    let tex = |t: &str| if ms { format!("texture_multisampled_2d<{t}>") } else { format!("texture_2d<{t}>") };
    let u32v = |v: &[u32; 4]| format!("vec4<u32>({})", v.iter().map(|x| format!("{x}u")).collect::<Vec<_>>().join(", "));
    let maxv: [u32; 4] = lf.bits.map(|b| if b != 0 { if b >= 32 { 0xffff_ffff } else { (1u32 << b) - 1 } } else { 0xff });
    let (to_bits, from_bits, mask): (Box<dyn Fn(&str) -> String>, String, String) = match lf.kind {
        LogicKind::Unorm => {
            let mf = format!("vec4<f32>({})", maxv.iter().map(|m| format!("{m}.0f")).collect::<Vec<_>>().join(", "));
            let mf2 = mf.clone();
            (
                Box::new(move |e| format!("vec4<u32>(round(clamp({e}, vec4<f32>(0.0f), vec4<f32>(1.0f)) * {mf2}))")),
                format!("vec4<f32>(r) / {mf}"),
                u32v(&maxv),
            )
        }
        LogicKind::Uint => (Box::new(|e| e.to_string()), "r".to_string(), u32v(&maxv)),
        // Signed values are sign-extended to 32 bits; bitwise ops preserve the sign extension.
        LogicKind::Sint => (Box::new(|e| format!("bitcast<vec4<u32>>({e})")), "bitcast<vec4<i32>>(r)".to_string(), "vec4<u32>(0xffffffffu)".to_string()),
    };
    let sample_arg = if ms { ", @builtin(sample_index) si: u32" } else { "" };
    let k = if ms { "i32(si)" } else { "0i" };
    format!(
        "
@group(0) @binding(0) var ts: {t_st};
@group(0) @binding(1) var td: {t_st};
@group(0) @binding(2) var tc: {t_f32};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0f - 1.0f, 0.0f, 1.0f);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>{sample_arg}) -> @location(0) vec4<{st}> {{
  let ic = vec2<i32>(floor(pos.xy));
  let k = {k};
  if (textureLoad(tc, ic, k).r < 0.5f) {{ discard; }}
  let s = {s};
  let d = {d};
  let r = ({expr}) & {mask};
  return {from_bits};
}}",
        t_st = tex(st),
        t_f32 = tex("f32"),
        s = to_bits("textureLoad(ts, ic, k)"),
        d = to_bits("textureLoad(td, ic, k)"),
        expr = logic_op_expr(op).unwrap_or("s"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(logic_format(TextureFormat::Rgba8Unorm), Some(LogicFormat { kind: LogicKind::Unorm, bits: [8; 4] }));
        assert_eq!(logic_format(TextureFormat::Rg16Sint), Some(LogicFormat { kind: LogicKind::Sint, bits: [16, 16, 0, 0] }));
        assert_eq!(logic_format(TextureFormat::R32Uint), Some(LogicFormat { kind: LogicKind::Uint, bits: [32, 0, 0, 0] }));
        assert_eq!(logic_format(TextureFormat::Rgb10a2Unorm).unwrap().bits, [10, 10, 10, 2]);
        assert_eq!(logic_format(TextureFormat::Bgra8Unorm).unwrap().kind, LogicKind::Unorm);
        assert_eq!(logic_format(TextureFormat::Rgba8UnormSrgb), None);
        assert_eq!(logic_format(TextureFormat::Rgba16Float), None);
        assert_eq!(logic_format(TextureFormat::Rgba8Snorm), None);
        assert_eq!(logic_format(TextureFormat::Rg11b10Ufloat), None);
    }

    #[test]
    fn expressions() {
        assert_eq!(logic_op_expr(GL_XOR), Some("s ^ d"));
        assert_eq!(logic_op_expr(GL_NAND), Some("~(s & d)"));
        assert_eq!(logic_op_expr(0x1234), None);
    }

    #[test]
    fn normalized_float_storage_keeps_logic_operations() {
        for (internal, bits) in [(GL_R16, [16, 0, 0, 0]), (GL_RG16, [16, 16, 0, 0]), (GL_RGB16, [16, 16, 16, 16]), (GL_RGBA16, [16; 4])] {
            let fallback = crate::formats::format_info(internal, gpu::Features::empty()).unwrap();
            assert!(fallback.gpu.as_str().contains("float"));
            assert_eq!(attachment_logic_format(fallback.gpu, &fallback), Some(LogicFormat { kind: LogicKind::Unorm, bits }));
        }
        let float = crate::formats::format_info(GL_RG16F, gpu::Features::empty()).unwrap();
        assert_eq!(attachment_logic_format(float.gpu, &float), None);
        let snorm = crate::formats::format_info(GL_RG16_SNORM, gpu::Features::empty()).unwrap();
        assert_eq!(attachment_logic_format(snorm.gpu, &snorm), None);
    }

    #[test]
    fn wgsl_text() {
        let lf = logic_format(TextureFormat::Rgba8Unorm).unwrap();
        let w = logic_op_wgsl(GL_XOR, lf, 1);
        assert!(w.contains("let s = vec4<u32>(round(clamp(textureLoad(ts, ic, k), vec4<f32>(0.0f), vec4<f32>(1.0f)) * vec4<f32>(255.0f, 255.0f, 255.0f, 255.0f)));"), "{w}");
        assert!(w.contains("let r = (s ^ d) & vec4<u32>(255u, 255u, 255u, 255u);"));
        assert!(w.contains("return vec4<f32>(r) / vec4<f32>(255.0f, 255.0f, 255.0f, 255.0f);"));
        assert!(w.contains("var ts: texture_2d<f32>;"));
        let w = logic_op_wgsl(GL_OR, logic_format(TextureFormat::Rg16Sint).unwrap(), 4);
        assert!(w.contains("var td: texture_multisampled_2d<i32>;"));
        assert!(w.contains("@builtin(sample_index) si: u32) -> @location(0) vec4<i32>"));
        assert!(w.contains("let k = i32(si);"));
        assert!(w.contains("let s = bitcast<vec4<u32>>(textureLoad(ts, ic, k));"));
        assert!(w.contains("return bitcast<vec4<i32>>(r);"));
    }
}
