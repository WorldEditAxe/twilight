//! Vertex pulling: configuration types, uniform layout, vertex record layout, primitive counting and topology.
//! Ports `src/glsl/pulling/config.ts`.
//!
//! Vertex pulling: the vertex stage fetches its attributes from storage buffers instead of WebGPU vertex buffers.
//! This emulates GL features WebGPU vertex input cannot express (instance divisors > 1, every GL attribute format,
//! unaligned strides/offsets) and lets the vertex stage remap `vertex_index` to emulate primitive processing:
//! provoking-vertex selection, gl_PrimitiveID, triangle fans / line loops / polygon modes without CPU index
//! rewriting, wide lines and large points (quads, with gl_PointCoord).
use std::sync::LazyLock;

use crate::compat::GENERIC_VERTEX_ATTRIBS;
use crate::types::GType;
use crate::{CompileError, Result};

/// Declares a string-literal union as an enum with the TS spelling (`as_str` / `parse`); the first variant is the Default.
macro_rules! str_enum {
    ($(#[$m:meta])* $name:ident { $first:ident = $fs:literal $(, $var:ident = $s:literal)* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
        pub enum $name { #[default] $first $(, $var)* }
        impl $name {
            /// The TS spelling.
            pub fn as_str(self) -> &'static str {
                match self { $name::$first => $fs $(, $name::$var => $s)* }
            }
            pub fn parse(s: &str) -> Option<$name> {
                match s { $fs => Some($name::$first), $($s => Some($name::$var),)* _ => None }
            }
        }
    };
}

str_enum!(
    /// TS `PullPrim`.
    PullPrim {
        Points = "points", Lines = "lines", LineStrip = "line_strip", LineLoop = "line_loop", Triangles = "triangles",
        TriangleStrip = "triangle_strip", TriangleFan = "triangle_fan",
    }
);
str_enum!(
    /// TS `PullOutput`.
    PullOutput {
        Triangles = "triangles", Lines = "lines", Points = "points", WideLines = "wide-lines", PointQuads = "point-quads",
    }
);
str_enum!(
    /// `PullAttrib.constKind`.
    PullConstKind { Float = "float", Sint = "sint", Uint = "uint" }
);
str_enum!(
    /// `PullConfig.index`.
    PullIndex { None = "none", U8 = "u8", U16 = "u16", U32 = "u32" }
);
str_enum!(
    /// `PullConfig.polygon`.
    PullPolygon { Fill = "fill", Line = "line", Point = "point" }
);
str_enum!(
    /// The `GPUPrimitiveTopology` values `pull_topology` returns.
    PullTopology { TriangleList = "triangle-list", LineList = "line-list", PointList = "point-list" }
);

#[derive(Clone, Debug, PartialEq)]
pub struct PullAttrib {
    pub location: u32,
    /// Disabled array: value comes from the uniform (current generic attribute).
    pub constant: bool,
    pub const_kind: PullConstKind,
    /// Storage buffer slot.
    pub slot: u32,
    /// GL data type enum (TS `type`).
    pub ty: u32,
    /// 1..4, GL_BGR or GL_BGRA.
    pub size: u32,
    pub normalized: bool,
    pub integer: bool,
}

/// `PullConfig.faceFilter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FaceFilter {
    pub front: bool,
    pub back: bool,
    /// GL_CCW front faces.
    pub ccw: bool,
}

/// `PullConfig` (optional flags `?: boolean` are plain bools, false = absent).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PullConfig {
    pub attribs: Vec<PullAttrib>,
    pub slots: u32,
    pub index: PullIndex,
    pub prim: PullPrim,
    /// Polygon mode for triangle primitives.
    pub polygon: PullPolygon,
    pub output: PullOutput,
    pub provoking_last: bool,
    /// GL_FIRST_VERTEX_CONVENTION (also for capture passes): fan triangles are (t + 1, t + 2, 0) and odd strip
    /// triangles (t, t + 2, t + 1): the provoking vertex first, same winding.
    pub fan_first: bool,
    /// The spilled varyings list a primitive's vertices in the order of primitive assembly, which puts the provoking vertex
    /// first or last by the provoking vertex mode (Vulkan's `pervertexEXT` arrays), not rotated to start at the provoking
    /// vertex (OpenGL).
    pub spill_assembly: bool,
    /// With `spill_assembly`, the primitives are listed starting at the provoking vertex although the last one provokes (a
    /// geometry shader's pass lists them so for WebGPU's flat interpolation): the order of assembly is the listed one
    /// rotated one place (triangles) or swapped (lines).
    pub spill_unrotate: bool,
    /// The vertex shader already ran (as a compute pass, for its side effects): vertices are read from a vertex
    /// record cache indexed by sequence position instead.
    pub cache: bool,
    /// The shader writes gl_CullDistance: each vertex evaluates every vertex of its primitive and the primitive is
    /// dropped when one cull distance is negative at all of them.
    pub cull: bool,
    /// Compatibility profile: only polygons facing these ways are emitted.
    pub face_filter: Option<FaceFilter>,
    /// Line smoothing (wide-lines output): quads 0.75 pixel larger on every side.
    pub line_smooth: bool,
    /// Polygon smoothing (triangles output): each triangle enlarged by 0.75 pixel (extras.polygonSmooth).
    pub polygon_smooth: bool,
    /// NV_fill_rectangle (triangles output).
    pub fill_rect: bool,
    /// Vulkan conservative rasterization (triangles output, `extras.conservative`): the draw's state buffer (`cons`: the mode, then
    /// the reach of the box around a pixel center) says whether the corners of a triangle enclose its window-space bounding box
    /// grown by that reach (overestimation), and the varyings carry the offsets of the triangle's vertices from the fragment, for
    /// the fragment stage's exact test.
    pub conservative: bool,
    /// Polygon smoothing of decomposed quads / polygons: every run of this many triangles is a fan of one polygon.
    pub polygon_edges: Option<u32>,
    /// Single-sample non-smooth lines (wide-lines output): GL's diamond-exit rule.
    pub line_diamond: bool,
    /// With lineDiamond: the width is measured along the minor axis.
    pub line_minor: bool,
    /// Vulkan: the line coordinate varying (`extras.line_coord`) is left zero (the draw's lines are neither stippled nor
    /// smooth), which saves the strip loop that finds a segment's stipple counter.
    pub skip_line_coord: bool,
    /// Vulkan Bresenham lines of a multisampled target (with lineDiamond and lineMinor): the quads are this many pixels
    /// larger on every side, and the line coordinates (`extras.line_coord`) say where the exact parallelogram is
    /// (across: `y` within `z` of the axis, along: `w` in [0, 1)): the fragment stage keeps the pixels whose center is in it,
    /// whole (a multisampled target would otherwise see them partly covered). 0: not so.
    pub line_dilate: f32,
    /// Vulkan rectangular and smooth lines: the stipple counter counts pixels along the line (its length), not along its
    /// major axis (Bresenham's, OpenGL's).
    pub line_euclid: bool,
    /// Point smoothing (point-quads output): quads one pixel larger for the coverage ramp.
    pub point_smooth: bool,
    /// Compatibility polygons in polygon mode LINE / POINT (u32 indices): per-triangle edge / vertex masks follow the indices.
    pub edge_mask: bool,
    /// gl_PrimitiveID of decomposed quads / polygons: consecutive triangles of one primitive.
    pub prim_divisor: Option<u32>,
    /// Polygon mode GL_POINT whose points need their triangle: the corners of each triangle, not every vertex once.
    pub polygon_corners: bool,
    /// Polygon mode LINE / POINT with a polygon offset factor: every emitted vertex carries the slope of its source
    /// triangle (`VaryingExtras::polygon_slope`), computed from the triangle's three clip positions. Points are drawn
    /// per triangle corner (as `polygon_corners`).
    pub polygon_slope: bool,
    /// Polygon mode LINE / POINT with a fragment stage reading gl_FrontFacing: every emitted vertex carries the facing of
    /// its source triangle (`VaryingExtras::polygon_facing`, GL 4.6 14.6.1: facing is decided for the polygon before the
    /// polygon mode), from the triangle's three clip positions like the face filter. The value: GL_CCW front faces (in the
    /// window, clip origin included). Points are drawn per triangle corner (as `polygon_corners`).
    pub polygon_facing: Option<bool>,
    /// The triangles of decomposed quads / polygons (u32 indices, `edge_mask` layout): the word after the indices of each
    /// triangle (its edge mask, bits 0-5) holds its GL primitive in bits 6 and up, which is gl_PrimitiveID
    /// ([`PRIM_WORD_SHIFT`]; polygons split by primitive restart number their polygons, not their triangles).
    pub prim_words: bool,
    /// Vulkan robustBufferAccess2: an attribute with a byte past the limit its record states (`_WPullAttr.pad`, the bytes
    /// of its buffer that exist, see [`write_pull_limit`]) reads zeros as a whole.
    pub robust: bool,
    /// Vulkan locations: a double input of three or four components (a matrix column too) takes two locations.
    pub wide_doubles: bool,
    /// Vulkan VK_EXT_legacy_vertex_attributes: an input whose scalar type differs from the class of its attribute's
    /// format (float, signed or unsigned integer) takes the bits of the decoded 32-bit value (a conversion otherwise).
    pub reinterpret_inputs: bool,
    /// Vulkan: an input whose location has no attribute reads (0, 0, 0, 1) of its own scalar type
    /// (`defaultVertexAttributeValue`), not the zero of an unset current attribute.
    pub default_inputs: bool,
    /// The cached vertex records are triangles already clipped against the enabled clip planes (no clip-distances feature: GL 4.6
    /// 13.7 clipping by a compute pass), so the fragment stage does not discard by its clip distances.
    pub clipped: bool,
}

/// Extra varyings used for emulation (locations chosen by the caller).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct VaryingExtras {
    pub primitive_id: Option<u32>,
    /// Vulkan: a flat `u32` location for `gl_PrimitiveShadingRateEXT` of the stage (the fragment shader's fragment size of the
    /// primitive, taken from the provoking vertex).
    pub primitive_rate: Option<u32>,
    pub point_coord: Option<u32>,
    /// Two vec4 locations holding gl_ClipDistance[0..7].
    pub clip_distance: Option<u32>,
    /// The fragment shader discards fragments with a negative clip distance (no clip-distances feature).
    pub clip_distance_discard: bool,
    /// Two vec4 locations holding gl_CullDistance[0..7] (read by the fragment shader).
    pub cull_distance: Option<u32>,
    /// Compatibility profile line rasterization (wide-lines output): vec4 line coordinates.
    pub line_coord: Option<u32>,
    /// Vulkan: two vec4 locations with the depth of a draw the hardware does not clip (`vk_shader::DEPTH_SOFT`); the entry point's
    /// epilogue fills them.
    pub soft_depth: Option<u32>,
    /// Compatibility profile point smoothing (point-quads output): vec4.
    pub point_smooth: Option<u32>,
    /// Spilled varyings (see fitVaryings): flat vec4<u32> location with the record word offsets of the primitive's
    /// vertices, and vec2 barycentrics interpolated perspective-correctly (`spill_bary`) / linearly (`spill_bary_linear`).
    pub spill_index: Option<u32>,
    pub spill_bary: Option<u32>,
    pub spill_bary_linear: Option<u32>,
    /// The screen-linear weights sampled at the centroid (`centroid` interpolation of `_wspl`'s values), for interpolateAtCentroid.
    pub spill_bary_centroid: Option<u32>,
    /// The sampling of the two barycentrics (`centroid` or `sample`, empty for the pixel's center): the fragment stage's
    /// interpolation of an input must be the vertex stage's.
    pub spill_bary_sampling: &'static str,
    pub spill_bary_linear_sampling: &'static str,
    /// Words per vertex record of the spill source (vertex pulling from records).
    pub spill_stride: Option<u32>,
    /// Polygon smoothing: screen-space barycentric coordinates of the original triangle.
    pub polygon_smooth: Option<u32>,
    /// NV_fill_rectangle: window position (screen-linear) and, flat, the bounding rectangle (two locations).
    pub fill_rect: Option<u32>,
    /// Vulkan conservative rasterization: two screen-linear locations (a vec4 and a vec2) holding the offsets from the fragment
    /// to the three vertices of the original triangle, in window-space pixels, then two flat ones (a vec4 and a vec2) holding the
    /// vertices of a triangle themselves (relative to the center of the viewport, before the viewport transform).
    pub conservative: Option<u32>,
    /// Vulkan multisampled draws: a flat `u32` location holding a tag of the primitive (its index and instance mixed), which tells
    /// the fragments of the samples of a pixel that one primitive made from those of another.
    pub ms_tag: Option<u32>,
    /// Emulated multisampling: screen-linear vec4 locating the fragment in its primitive.
    pub coverage: Option<u32>,
    /// Polygon offset of polygons drawn as lines / points (`PullConfig::polygon_slope`): a flat `f32` location holding the
    /// source polygon's depth slope `m` (GL 4.6 eq. 14.12 / 14.13, window coordinates).
    pub polygon_slope: Option<u32>,
    /// gl_FrontFacing of polygons drawn as lines / points (`PullConfig::polygon_facing`): a flat `u32` location, 1 for
    /// a front-facing source polygon.
    pub polygon_facing: Option<u32>,
}

/// The bit of a primitive word (`PullConfig::prim_words`) where the GL primitive starts (bits 0-5: the edge / corner
/// mask of the triangle).
pub const PRIM_WORD_SHIFT: u32 = 6;

impl VaryingExtras {
    /// A compact key of every field, for module cache keys: equal keys, equal values.
    pub fn key(&self) -> String {
        fn push(out: &mut String, v: Option<u32>) {
            match v {
                None => out.push('-'),
                Some(mut n) => {
                    let mut digits = [0u8; 10];
                    let mut i = digits.len();
                    loop {
                        i -= 1;
                        digits[i] = b'0' + (n % 10) as u8;
                        n /= 10;
                        if n == 0 {
                            break;
                        }
                    }
                    out.extend(digits[i..].iter().map(|&d| char::from(d)));
                }
            }
            out.push(',');
        }
        let mut out = String::with_capacity(48);
        for v in [
            self.primitive_id,
            self.primitive_rate,
            self.point_coord,
            self.clip_distance,
            self.cull_distance,
            self.line_coord,
            self.soft_depth,
            self.point_smooth,
            self.spill_index,
            self.spill_bary,
            self.spill_bary_linear,
            self.spill_bary_centroid,
            self.spill_stride,
            self.polygon_smooth,
            self.fill_rect,
            self.conservative,
            self.ms_tag,
            self.coverage,
            self.polygon_slope,
            self.polygon_facing,
        ] {
            push(&mut out, v);
        }
        out.push(if self.clip_distance_discard { '1' } else { '0' });
        out.push_str(self.spill_bary_sampling);
        out.push(',');
        out.push_str(self.spill_bary_linear_sampling);
        out
    }
}

/// Uniform record layout of the pull parameters (must match `write_pull_uniform`).
pub const PULL_UNIFORM_BYTES: usize = PULL_ATTRS_AT + GENERIC_VERTEX_ATTRIBS as usize * 48;

/// Byte offset of the attribute records in the uniform: the parameters (48 bytes) and the index limit (16).
const PULL_ATTRS_AT: usize = 64;

/// value: current attribute value (4 x 32 bits, or doubles 0-1 with doubles 2-3 in value2).
pub static PULL_WGSL_STRUCTS: LazyLock<String> = LazyLock::new(|| {
    format!("struct _WPullAttr {{ offset: u32, stride: u32, divisor: u32, pad: u32, value: vec4<u32>, value2: vec4<u32> }}\nstruct _WPull {{ first: u32, count: u32, indexOffset: u32, baseVertex: i32, baseInstance: u32, vertsPerInstance: u32, total: u32, instOffset: u32, xfbBase: vec4<u32>, indexLimit: u32, primBase: u32, ipad1: u32, ipad2: u32, attrs: array<_WPullAttr, {GENERIC_VERTEX_ATTRIBS}> }}")
});

/// One captured transform feedback item (a varying, gl_Position...).
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureItem {
    pub buffer: u32,
    /// Byte offset within the vertex record of its buffer.
    pub offset: u32,
    /// WGSL expression of the value after the vertex shader ran (private variable path).
    pub acc: String,
    pub ty: GType,
    /// Geometry shader vertex stream of the varying (0 when absent).
    pub stream: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct CaptureConfig {
    pub items: Vec<CaptureItem>,
    /// Byte stride per buffer.
    pub strides: Vec<u32>,
    /// First binding of the capture buffers.
    pub bindings: Option<Vec<u32>>,
    /// Write the whole vertex record (see `vertex_record_stride`) of every sequence element to buffer 0.
    pub vertex_record: bool,
    /// Transform feedback capture also writing the vertex records of the draw, to this buffer.
    pub record: Option<u32>,
    /// Transform feedback bindings sharing a GPU buffer (alias[b] = first binding with b's buffer).
    pub alias: Option<Vec<u32>>,
}

/// First output word of a cached vertex record (position, point size, clip distances 0..7, cull distances 0..7).
pub const VERTEX_RECORD_HEADER: u32 = 21;

/// Words of a cached vertex record: position, point size, clip distances 0..7, cull distances 0..7, then the
/// outputs (given by their types).
pub fn vertex_record_stride<'a>(output_types: impl IntoIterator<Item = &'a GType>) -> u32 {
    let mut w = VERTEX_RECORD_HEADER;
    for t in output_types {
        w += if let GType::Vector(_, n) = t { *n } else { 1 };
    }
    w
}

/// Number of emitted vertices for a pulled draw of `count` sequence elements.
pub fn pulled_vertex_count(cfg: &PullConfig, count: i64) -> i64 {
    let prims = primitive_count(cfg, count);
    match cfg.output {
        PullOutput::Triangles => prims * 3,
        PullOutput::Lines => prims * 2,
        PullOutput::Points => prims,
        PullOutput::WideLines => prims * 6,
        PullOutput::PointQuads => prims * 6,
    }
}

/// Number of logical primitives (triangles, segments or points) emitted.
pub fn primitive_count(cfg: &PullConfig, n: i64) -> i64 {
    let tri = match cfg.prim {
        PullPrim::Triangles => n.div_euclid(3),
        PullPrim::TriangleStrip | PullPrim::TriangleFan => (n - 2).max(0),
        _ => -1,
    };
    if tri >= 0 {
        if cfg.polygon == PullPolygon::Line {
            return tri * 3;
        }
        // Polygon mode GL_POINT: every vertex once; with cull distances / face filtering, the corners of each triangle.
        if cfg.polygon == PullPolygon::Point {
            return if cfg.cull || cfg.face_filter.is_some() || cfg.edge_mask || cfg.polygon_corners { tri * 3 } else { n };
        }
        return tri;
    }
    match cfg.prim {
        PullPrim::Lines => n.div_euclid(2),
        PullPrim::LineStrip => (n - 1).max(0),
        PullPrim::LineLoop => {
            if n >= 2 {
                n
            } else {
                0
            }
        }
        _ => n,
    }
}

pub fn pull_topology(cfg: &PullConfig) -> PullTopology {
    match cfg.output {
        PullOutput::Triangles | PullOutput::WideLines | PullOutput::PointQuads => PullTopology::TriangleList,
        PullOutput::Lines => PullTopology::LineList,
        PullOutput::Points => PullTopology::PointList,
    }
}

/// `writePullUniform`'s attribute record.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PullUniformAttr {
    pub location: i64,
    pub offset: i64,
    pub stride: i64,
    pub divisor: i64,
    /// Current value bytes (at most 32 are copied).
    pub value: Option<Vec<u8>>,
}

/// `writePullUniform`'s parameter record (values are truncated to 32 bits as `>>> 0` / `| 0` do).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PullUniformParams {
    pub first: i64,
    pub count: i64,
    pub index_offset: i64,
    pub base_vertex: i64,
    pub base_instance: i64,
    pub verts_per_instance: Option<i64>,
    pub total: Option<i64>,
    pub xfb_base: Vec<i64>,
    pub attrs: Vec<PullUniformAttr>,
}

/// Fill the pull uniform record at byte offset `off` of `dv` (little endian). An out of range write is an error
/// (the DataView's RangeError).
/// Sets the byte limit of the attribute at `location` in the uniform written at `off`: the bytes of its buffer that
/// exist (a robust pulled stage reads zeros past them).
pub fn write_pull_limit(dv: &mut [u8], off: usize, location: i64, limit: u32) -> Result<()> {
    let at = (off as i64 + PULL_ATTRS_AT as i64 + location * 48 + 12) as usize;
    match dv.get_mut(at..at + 4) {
        Some(s) => {
            s.copy_from_slice(&limit.to_le_bytes());
            Ok(())
        }
        None => Err(CompileError::internal("Offset is outside the bounds of the DataView")),
    }
}

/// Sets the number of the first primitive of the draw (`_WPull.primBase`, added to the `gl_PrimitiveID` the stage numbers): a piece of
/// a draw cut into runs of its primitives numbers them from the draw's own.
pub fn write_pull_prim_base(dv: &mut [u8], off: usize, base: u32) -> Result<()> {
    match dv.get_mut(off + 52..off + 56) {
        Some(s) => {
            s.copy_from_slice(&base.to_le_bytes());
            Ok(())
        }
        None => Err(CompileError::internal("Offset is outside the bounds of the DataView")),
    }
}

/// Sets the bytes of the index buffer that exist, from its start (a robust pulled stage reads zero for the indices past them).
pub fn write_pull_index_limit(dv: &mut [u8], off: usize, limit: u32) -> Result<()> {
    match dv.get_mut(off + 48..off + 52) {
        Some(s) => {
            s.copy_from_slice(&limit.to_le_bytes());
            Ok(())
        }
        None => Err(CompileError::internal("Offset is outside the bounds of the DataView")),
    }
}

pub fn write_pull_uniform(dv: &mut [u8], off: usize, p: &PullUniformParams) -> Result<()> {
    fn set(dv: &mut [u8], at: usize, v: u32) -> Result<()> {
        match dv.get_mut(at..at + 4) {
            Some(s) => {
                s.copy_from_slice(&v.to_le_bytes());
                Ok(())
            }
            None => Err(CompileError::internal("Offset is outside the bounds of the DataView")),
        }
    }
    set(dv, off, p.first as u32)?;
    set(dv, off + 4, p.count as u32)?;
    set(dv, off + 8, p.index_offset as u32)?;
    set(dv, off + 12, p.base_vertex as i32 as u32)?;
    set(dv, off + 16, p.base_instance as u32)?;
    set(dv, off + 20, p.verts_per_instance.unwrap_or(0) as u32)?;
    set(dv, off + 24, p.total.unwrap_or(0) as u32)?;
    for (i, b) in p.xfb_base.iter().enumerate() {
        set(dv, off + 32 + i * 4, *b as u32)?;
    }
    for a in &p.attrs {
        let o = (off as i64 + PULL_ATTRS_AT as i64 + a.location * 48) as usize;
        set(dv, o, a.offset as u32)?;
        set(dv, o + 4, a.stride as u32)?;
        set(dv, o + 8, a.divisor as u32)?;
        if let Some(v) = &a.value {
            let n = v.len().min(32);
            match dv.get_mut(o + 16..o + 16 + n) {
                Some(s) => s.copy_from_slice(&v[..n]),
                None => return Err(CompileError::internal("Invalid typed array length")),
            }
        }
    }
    Ok(())
}
