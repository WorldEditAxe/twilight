//! GL enum -> WebGPU enum conversions. Port of `src/gl/mappings.ts` (the sampler-only helpers live in `samplers.rs`),
//! plus the advanced blend equation list of `src/gl/blend-advanced.ts` and the logic op check of `src/gl/logicop.ts`.

use gpu::{BlendFactor, BlendOperation, CompareFunction, PrimitiveTopology, StencilOperation, VertexFormat, ViewDimension};

use crate::enums::*;
use crate::types::GLenum;

pub fn compare_func(f: GLenum) -> CompareFunction {
    match f {
        GL_NEVER => CompareFunction::Never,
        GL_LESS => CompareFunction::Less,
        GL_EQUAL => CompareFunction::Equal,
        GL_LEQUAL => CompareFunction::LessEqual,
        GL_GREATER => CompareFunction::Greater,
        GL_NOTEQUAL => CompareFunction::NotEqual,
        GL_GEQUAL => CompareFunction::GreaterEqual,
        _ => CompareFunction::Always,
    }
}

pub fn is_compare_func(f: GLenum) -> bool {
    (GL_NEVER..=GL_ALWAYS).contains(&f)
}

pub fn stencil_op(op: GLenum) -> StencilOperation {
    match op {
        GL_ZERO => StencilOperation::Zero,
        GL_REPLACE => StencilOperation::Replace,
        GL_INCR => StencilOperation::IncrementClamp,
        GL_DECR => StencilOperation::DecrementClamp,
        GL_INVERT => StencilOperation::Invert,
        GL_INCR_WRAP => StencilOperation::IncrementWrap,
        GL_DECR_WRAP => StencilOperation::DecrementWrap,
        _ => StencilOperation::Keep,
    }
}

pub fn is_stencil_op(op: GLenum) -> bool {
    matches!(op, GL_KEEP | GL_ZERO | GL_REPLACE | GL_INCR | GL_DECR | GL_INVERT | GL_INCR_WRAP | GL_DECR_WRAP)
}

/// The WebGPU factor of a GL blend factor (CONSTANT_ALPHA reads the constant like CONSTANT_COLOR: the draw path
/// arranges the constant, see `blendConstantPlan`).
pub fn blend_factor(f: GLenum) -> BlendFactor {
    match f {
        GL_ZERO => BlendFactor::Zero,
        GL_ONE => BlendFactor::One,
        GL_SRC_COLOR => BlendFactor::Src,
        GL_ONE_MINUS_SRC_COLOR => BlendFactor::OneMinusSrc,
        GL_DST_COLOR => BlendFactor::Dst,
        GL_ONE_MINUS_DST_COLOR => BlendFactor::OneMinusDst,
        GL_SRC_ALPHA => BlendFactor::SrcAlpha,
        GL_ONE_MINUS_SRC_ALPHA => BlendFactor::OneMinusSrcAlpha,
        GL_DST_ALPHA => BlendFactor::DstAlpha,
        GL_ONE_MINUS_DST_ALPHA => BlendFactor::OneMinusDstAlpha,
        GL_CONSTANT_COLOR | GL_CONSTANT_ALPHA => BlendFactor::Constant,
        GL_ONE_MINUS_CONSTANT_COLOR | GL_ONE_MINUS_CONSTANT_ALPHA => BlendFactor::OneMinusConstant,
        GL_SRC_ALPHA_SATURATE => BlendFactor::SrcAlphaSaturated,
        GL_SRC1_COLOR => BlendFactor::Src1,
        GL_ONE_MINUS_SRC1_COLOR => BlendFactor::OneMinusSrc1,
        GL_SRC1_ALPHA => BlendFactor::Src1Alpha,
        GL_ONE_MINUS_SRC1_ALPHA => BlendFactor::OneMinusSrc1Alpha,
        _ => BlendFactor::One,
    }
}

pub fn is_blend_factor(f: GLenum) -> bool {
    matches!(
        f,
        GL_ZERO
            | GL_ONE
            | GL_SRC_COLOR
            | GL_ONE_MINUS_SRC_COLOR
            | GL_DST_COLOR
            | GL_ONE_MINUS_DST_COLOR
            | GL_SRC_ALPHA
            | GL_ONE_MINUS_SRC_ALPHA
            | GL_DST_ALPHA
            | GL_ONE_MINUS_DST_ALPHA
            | GL_CONSTANT_COLOR
            | GL_ONE_MINUS_CONSTANT_COLOR
            | GL_CONSTANT_ALPHA
            | GL_ONE_MINUS_CONSTANT_ALPHA
            | GL_SRC_ALPHA_SATURATE
            | GL_SRC1_COLOR
            | GL_ONE_MINUS_SRC1_COLOR
            | GL_SRC1_ALPHA
            | GL_ONE_MINUS_SRC1_ALPHA
    )
}

pub fn uses_constant_alpha(f: GLenum) -> bool {
    f == GL_CONSTANT_ALPHA || f == GL_ONE_MINUS_CONSTANT_ALPHA
}

pub fn uses_constant_color(f: GLenum) -> bool {
    f == GL_CONSTANT_COLOR || f == GL_ONE_MINUS_CONSTANT_COLOR
}

pub fn uses_dual_source(f: GLenum) -> bool {
    matches!(f, GL_SRC1_COLOR | GL_ONE_MINUS_SRC1_COLOR | GL_SRC1_ALPHA | GL_ONE_MINUS_SRC1_ALPHA)
}

pub fn blend_op(e: GLenum) -> BlendOperation {
    match e {
        GL_FUNC_SUBTRACT => BlendOperation::Subtract,
        GL_FUNC_REVERSE_SUBTRACT => BlendOperation::ReverseSubtract,
        GL_MIN => BlendOperation::Min,
        GL_MAX => BlendOperation::Max,
        _ => BlendOperation::Add,
    }
}

pub fn is_blend_equation(e: GLenum) -> bool {
    matches!(e, GL_FUNC_ADD | GL_FUNC_SUBTRACT | GL_FUNC_REVERSE_SUBTRACT | GL_MIN | GL_MAX)
}

/// KHR_blend_equation_advanced equations, in the bit order of `BLEND_SUPPORT_BITS` (src/gl/blend-advanced.ts).
pub const BLEND_ADVANCED_EQUATIONS: [GLenum; 15] = [
    GL_MULTIPLY_KHR,
    GL_SCREEN_KHR,
    GL_OVERLAY_KHR,
    GL_DARKEN_KHR,
    GL_LIGHTEN_KHR,
    GL_COLORDODGE_KHR,
    GL_COLORBURN_KHR,
    GL_HARDLIGHT_KHR,
    GL_SOFTLIGHT_KHR,
    GL_DIFFERENCE_KHR,
    GL_EXCLUSION_KHR,
    GL_HSL_HUE_KHR,
    GL_HSL_SATURATION_KHR,
    GL_HSL_COLOR_KHR,
    GL_HSL_LUMINOSITY_KHR,
];

pub fn is_advanced_blend_equation(e: GLenum) -> bool {
    BLEND_ADVANCED_EQUATIONS.contains(&e)
}

/// Bit of an advanced equation in a fragment shader's layout(blend_support_*) set (0 when not advanced).
pub fn advanced_blend_bit(e: GLenum) -> u32 {
    BLEND_ADVANCED_EQUATIONS.iter().position(|&x| x == e).map_or(0, |i| 1 << i)
}

/// A GL logic op (GL_CLEAR ..= GL_SET) (TS `logicOpExpr(op) !== null`).
pub fn is_logic_op(op: GLenum) -> bool {
    (GL_CLEAR..=GL_SET).contains(&op)
}

/// The basic primitive of a draw mode (TS `DrawMode`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DrawMode {
    Points,
    Lines,
    LineLoop,
    LineStrip,
    Triangles,
    TriangleStrip,
    TriangleFan,
}

impl DrawMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            DrawMode::Points => "points",
            DrawMode::Lines => "lines",
            DrawMode::LineLoop => "line_loop",
            DrawMode::LineStrip => "line_strip",
            DrawMode::Triangles => "triangles",
            DrawMode::TriangleStrip => "triangle_strip",
            DrawMode::TriangleFan => "triangle_fan",
        }
    }
}

pub fn draw_mode(mode: GLenum) -> Option<DrawMode> {
    Some(match mode {
        GL_POINTS => DrawMode::Points,
        GL_LINES => DrawMode::Lines,
        GL_LINE_LOOP => DrawMode::LineLoop,
        GL_LINE_STRIP => DrawMode::LineStrip,
        GL_TRIANGLES => DrawMode::Triangles,
        GL_TRIANGLE_STRIP => DrawMode::TriangleStrip,
        GL_TRIANGLE_FAN => DrawMode::TriangleFan,
        _ => return None,
    })
}

pub fn is_triangle_mode(m: DrawMode) -> bool {
    matches!(m, DrawMode::Triangles | DrawMode::TriangleStrip | DrawMode::TriangleFan)
}

pub fn topology_of(m: DrawMode) -> PrimitiveTopology {
    match m {
        DrawMode::Points => PrimitiveTopology::PointList,
        DrawMode::Lines => PrimitiveTopology::LineList,
        DrawMode::LineStrip | DrawMode::LineLoop => PrimitiveTopology::LineStrip,
        DrawMode::Triangles | DrawMode::TriangleFan => PrimitiveTopology::TriangleList,
        DrawMode::TriangleStrip => PrimitiveTopology::TriangleStrip,
    }
}

/// The scalar kind a vertex format feeds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AttribKind {
    Float,
    Sint,
    Uint,
}

/// 32-bit normalized integers (no WebGPU format): fetched as integers, normalized in the shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Normalize32 {
    Unorm32,
    Snorm32,
    /// Packed 2_10_10_10 formats WebGPU has no vertex format for (signed, unnormalized, BGRA order): one 32-bit word
    /// unpacked in the shader.
    Packed1010102 { signed: bool, normalized: bool, bgra: bool },
    /// GL_FIXED: 16.16 fixed point integers converted in the shader.
    Fixed,
}

/// TS `VertexFormatInfo`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VertexFormatInfo {
    pub format: VertexFormat,
    /// Byte size of the GPU format.
    pub byte_size: u32,
    pub kind: AttribKind,
    pub components: u32,
    pub normalize: Option<Normalize32>,
}

/// Byte size of a GL vertex attribute component type.
pub fn attrib_type_size(t: GLenum) -> u32 {
    match t {
        GL_BYTE | GL_UNSIGNED_BYTE => 1,
        GL_SHORT | GL_UNSIGNED_SHORT | GL_HALF_FLOAT => 2,
        GL_INT | GL_UNSIGNED_INT | GL_FLOAT | GL_FIXED => 4,
        GL_DOUBLE => 8,
        GL_INT_2_10_10_10_REV | GL_UNSIGNED_INT_2_10_10_10_REV | GL_UNSIGNED_INT_10F_11F_11F_REV => 4,
        _ => 0,
    }
}

/// Size in bytes of one vertex attribute as laid out in client memory (`size` may be GL_BGRA).
pub fn attrib_byte_size(size: i32, t: GLenum) -> u32 {
    if matches!(t, GL_INT_2_10_10_10_REV | GL_UNSIGNED_INT_2_10_10_10_REV | GL_UNSIGNED_INT_10F_11F_11F_REV) {
        return 4;
    }
    let n = if size == GL_BGRA as i32 { 4 } else { size.max(0) as u32 };
    n * attrib_type_size(t)
}

/// WebGPU vertex format for a GL attribute (size, type, normalized, integer). 3-component 8/16-bit formats are
/// widened to 4 components (the extra component is ignored by the shader wrapper).
pub fn vertex_format(size: i32, t: GLenum, normalized: bool, integer: bool) -> Option<VertexFormatInfo> {
    use VertexFormat as F;
    let bgra = size == GL_BGRA as i32;
    let n: u32 = if bgra { 4 } else { size.clamp(0, 4) as u32 };
    let mk = |format, byte_size, kind, components| VertexFormatInfo { format, byte_size, kind, components, normalize: None };
    // (base x1, x2, x3 (32-bit only), x4) formats.
    let pick = |f: [Option<F>; 4], bytes: u32, kind: AttribKind| -> Option<VertexFormatInfo> {
        Some(match n {
            1 => mk(f[0]?, bytes, kind, 1),
            2 => mk(f[1]?, bytes * 2, kind, 2),
            3 if bytes == 4 => mk(f[2]?, 12, kind, 3),
            // 3-component 8 / 16-bit data read as 4 components: the shader input keeps 3 (w is the default 1).
            _ => mk(f[3]?, bytes * 4, kind, if n == 3 { 3 } else { 4 }),
        })
    };
    use AttribKind::*;
    match t {
        GL_FLOAT if !integer => pick([Some(F::Float32), Some(F::Float32x2), Some(F::Float32x3), Some(F::Float32x4)], 4, Float),
        GL_HALF_FLOAT if !integer => pick([Some(F::Float16), Some(F::Float16x2), None, Some(F::Float16x4)], 2, Float),
        GL_UNSIGNED_BYTE => {
            if bgra {
                return normalized.then(|| mk(F::Unorm8x4Bgra, 4, Float, 4));
            }
            if integer || !normalized {
                pick([Some(F::Uint8), Some(F::Uint8x2), None, Some(F::Uint8x4)], 1, Uint)
            } else {
                pick([Some(F::Unorm8), Some(F::Unorm8x2), None, Some(F::Unorm8x4)], 1, Float)
            }
        }
        GL_BYTE => {
            if integer || !normalized {
                pick([Some(F::Sint8), Some(F::Sint8x2), None, Some(F::Sint8x4)], 1, Sint)
            } else {
                pick([Some(F::Snorm8), Some(F::Snorm8x2), None, Some(F::Snorm8x4)], 1, Float)
            }
        }
        GL_UNSIGNED_SHORT => {
            if integer || !normalized {
                pick([Some(F::Uint16), Some(F::Uint16x2), None, Some(F::Uint16x4)], 2, Uint)
            } else {
                pick([Some(F::Unorm16), Some(F::Unorm16x2), None, Some(F::Unorm16x4)], 2, Float)
            }
        }
        GL_SHORT => {
            if integer || !normalized {
                pick([Some(F::Sint16), Some(F::Sint16x2), None, Some(F::Sint16x4)], 2, Sint)
            } else {
                pick([Some(F::Snorm16), Some(F::Snorm16x2), None, Some(F::Snorm16x4)], 2, Float)
            }
        }
        GL_UNSIGNED_INT => {
            let mut v = pick([Some(F::Uint32), Some(F::Uint32x2), Some(F::Uint32x3), Some(F::Uint32x4)], 4, Uint)?;
            if normalized && !integer {
                v.normalize = Some(Normalize32::Unorm32);
            }
            Some(v)
        }
        GL_INT => {
            let mut v = pick([Some(F::Sint32), Some(F::Sint32x2), Some(F::Sint32x3), Some(F::Sint32x4)], 4, Sint)?;
            if normalized && !integer {
                v.normalize = Some(Normalize32::Snorm32);
            }
            Some(v)
        }
        GL_UNSIGNED_INT_2_10_10_10_REV if normalized && !integer && !bgra => Some(mk(F::Unorm10_10_10_2, 4, Float, 4)),
        // (Packed formats need 4 components, or GL_BGRA; integer attributes cannot use them.)
        GL_INT_2_10_10_10_REV | GL_UNSIGNED_INT_2_10_10_10_REV if !integer && (n == 4) => {
            let mut v = mk(F::Uint32, 4, Uint, 1);
            v.normalize = Some(Normalize32::Packed1010102 { signed: t == GL_INT_2_10_10_10_REV, normalized, bgra });
            Some(v)
        }
        GL_FIXED if !integer => {
            let mut v = pick([Some(F::Sint32), Some(F::Sint32x2), Some(F::Sint32x3), Some(F::Sint32x4)], 4, Sint)?;
            v.normalize = Some(Normalize32::Fixed);
            Some(v)
        }
        _ => None,
    }
}

/// Texture target -> WebGPU view dimension.
pub fn target_view_dimension(target: GLenum) -> ViewDimension {
    match target {
        GL_TEXTURE_2D_ARRAY | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => ViewDimension::D2Array,
        GL_TEXTURE_3D => ViewDimension::D3,
        GL_TEXTURE_CUBE_MAP => ViewDimension::Cube,
        GL_TEXTURE_CUBE_MAP_ARRAY => ViewDimension::CubeArray,
        _ => ViewDimension::D2,
    }
}

/// Sampler GLSL dimension (`1D`, `2D`, `3D`, `Cube`, `Rect`, `Buffer`) -> required texture target.
pub fn sampler_target(dim: &str, arrayed: bool, ms: bool) -> GLenum {
    if ms {
        return if arrayed { GL_TEXTURE_2D_MULTISAMPLE_ARRAY } else { GL_TEXTURE_2D_MULTISAMPLE };
    }
    match dim {
        "1D" => {
            if arrayed {
                GL_TEXTURE_1D_ARRAY
            } else {
                GL_TEXTURE_1D
            }
        }
        "2D" => {
            if arrayed {
                GL_TEXTURE_2D_ARRAY
            } else {
                GL_TEXTURE_2D
            }
        }
        "3D" => GL_TEXTURE_3D,
        "Cube" => {
            if arrayed {
                GL_TEXTURE_CUBE_MAP_ARRAY
            } else {
                GL_TEXTURE_CUBE_MAP
            }
        }
        "Rect" => GL_TEXTURE_RECTANGLE,
        "Buffer" => GL_TEXTURE_BUFFER,
        _ => GL_TEXTURE_2D,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_formats() {
        let f = vertex_format(3, GL_UNSIGNED_BYTE, true, false).unwrap();
        assert_eq!((f.format, f.byte_size, f.components, f.kind), (VertexFormat::Unorm8x4, 4, 3, AttribKind::Float));
        let f = vertex_format(GL_BGRA as i32, GL_UNSIGNED_BYTE, true, false).unwrap();
        assert_eq!(f.format, VertexFormat::Unorm8x4Bgra);
        assert!(vertex_format(GL_BGRA as i32, GL_UNSIGNED_BYTE, false, false).is_none());
        let f = vertex_format(3, GL_FLOAT, false, false).unwrap();
        assert_eq!((f.format, f.byte_size), (VertexFormat::Float32x3, 12));
        let f = vertex_format(2, GL_INT, true, false).unwrap();
        assert_eq!((f.format, f.normalize), (VertexFormat::Sint32x2, Some(Normalize32::Snorm32)));
        assert!(vertex_format(4, GL_FLOAT, false, true).is_none());
        assert_eq!(vertex_format(3, GL_HALF_FLOAT, false, false).unwrap().format, VertexFormat::Float16x4);
        assert_eq!(attrib_byte_size(GL_BGRA as i32, GL_UNSIGNED_BYTE), 4);
        assert_eq!(attrib_byte_size(3, GL_SHORT), 6);
    }

    #[test]
    fn enums() {
        assert!(is_compare_func(GL_ALWAYS) && !is_compare_func(GL_ALWAYS + 1));
        assert!(is_logic_op(GL_SET) && !is_logic_op(GL_SET + 1));
        assert_eq!(advanced_blend_bit(GL_SCREEN_KHR), 2);
        assert_eq!(topology_of(draw_mode(GL_TRIANGLE_FAN).unwrap()), PrimitiveTopology::TriangleList);
    }
}
