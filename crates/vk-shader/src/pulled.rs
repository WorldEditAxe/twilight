//! The vertex stage as a pulled draw.
//!
//! WebGPU's vertex fetch cannot express everything a Vulkan draw needs, and its primitive assembly is fixed. A pulled
//! vertex stage fetches the attributes itself (any Vulkan vertex format, instance divisors, any stride) and maps the
//! `vertex_index` of a draw it sizes itself to the vertex of the primitive it assembles: the edges and the corners of
//! triangles in polygon mode LINE and POINT (with the facing test of culling, which has to see the positions),
//! triangle fans, flat attributes taken from the last vertex. This is `gl-shader`'s pulling entry point (OpenGL's
//! emulation of the same things) with the Vulkan state buffer around it.
//!
//! The module has one extra bind group ([`ExtraBinding`]s): the pull parameters, a read-only storage buffer per
//! vertex slot and, for an indexed draw, the index buffer.

use gl_shader::linker::{io_leaves, io_slots};
use gl_shader::linker::vertex::pulling_leaves;
use gl_shader::pulling::{
    pull_topology, pulled_vertex_count, pulled_vertex_entry, FaceFilter, PullAttrib, PullBindings, PullConfig, PullConstKind, PullEntryInput, PullOutput,
    PullOutputVar, PullTopology, VaryingExtras,
};
pub use gl_shader::pulling::{PullPolygon, PullPrim};

use crate::link::{interpolation, output_interpolation};
use crate::memo::{module_hash, Memo, ModuleKey, SMALL_INPUTS};
use crate::prerast::{extra, finish, finish_bare, ExtraBinding, ExtraType, IndexKind, PassModule, StageRef, VertexAttrib};
use crate::spirv::translate;
use crate::{BindingMap, ShaderError, Stage, VIEW_INDEX};

/// Which polygons a polygon-mode draw keeps (the facing test of culling, made on the positions the vertex shader wrote).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PulledFace {
    pub front: bool,
    pub back: bool,
    /// A polygon whose vertices wind counter-clockwise *in the clip space the vertex shader writes* is a front face.
    pub ccw: bool,
}

/// How the lines a pulled stage draws as quads (`PulledConfig::wide_lines`) are rasterized (`VkLineRasterizationMode`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum LineStyle {
    /// A rectangle of the line width around the segment: a wide line of the default mode, and a rectangular line.
    #[default]
    Rectangle,
    /// Bresenham's lines: a fragment per pixel along the major axis, as many as the width along the minor axis (a
    /// parallelogram), the ends by the diamond-exit rule.
    Bresenham,
    /// Bresenham's lines of a multisampled target: pixels whose center is in the parallelogram are covered whole (the quad
    /// is larger, the fragment stage discards the pixels whose center is outside).
    BresenhamMultisample,
    /// Rectangular smooth lines: a rectangle 0.75 pixel larger on every side, its fragments' coverage (the area of the pixel
    /// inside the line's rectangle) multiplies their alpha.
    Smooth,
}

/// What a pulled vertex stage assembles.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PulledConfig {
    /// The primitives the draw's vertices make (fans, strips, lists).
    pub prim: PullPrim,
    /// Polygon mode: how the triangles of a triangle primitive are drawn.
    pub polygon: PullPolygon,
    pub index: IndexKind,
    /// The last vertex of a primitive provokes its flat attributes.
    pub provoking_last: bool,
    /// The primitives are a geometry shader's, listed from their provoking vertex while the last one provokes (the mode at the draw): the order
    /// the arrays of the fragment shader list the vertices in is that rotated back.
    pub unrotate_list: bool,
    pub face: Option<PulledFace>,
    /// The attributes the vertex shader reads and the vertex buffer slot of each.
    pub attribs: Vec<VertexAttrib>,
    pub slots: u32,
    /// The vertex shader does not run in this stage: its outputs were written to a record per vertex by a capture
    /// pass ([`capture_module`]) and are read from there (`attribs` and `slots` are then empty; `index` is an index list
    /// of record numbers, or none when the records are in the order of the draw).
    pub cache: bool,
    /// The stage writes `gl_CullDistance`: a primitive is dropped when one distance is negative at all its vertices.
    pub cull: bool,
    /// Points are drawn as squares of the size the stage writes to `gl_PointSize` (or 1), lines as rectangles of the
    /// rasterization state's line width (WebGPU draws both a pixel wide).
    pub large_points: bool,
    pub wide_lines: bool,
    /// The rasterization of those lines.
    pub line_style: LineStyle,
    /// The lines are stippled: the quads carry the stipple counter to the fragment shader.
    pub stipple: bool,
    /// The draw's vertices are lists or strips with adjacency that no geometry shader reads: `prim` is the plain list or
    /// strip they make once the adjacent vertices are skipped.
    pub adjacency: bool,
    /// The triangles are rasterized conservatively when the state buffer's conservative block says so (see
    /// [`CONSERVATIVE_OFFSET`]): the vertex stage encloses them, and passes the offsets to their vertices to the fragment stage.
    pub conservative: bool,
}

impl PulledConfig {
    fn output(&self) -> PullOutput {
        let triangles = matches!(self.prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan);
        let output = match (self.prim, self.polygon) {
            (_, PullPolygon::Line) if triangles => PullOutput::Lines,
            (_, PullPolygon::Point) if triangles => PullOutput::Points,
            (PullPrim::Points, _) => PullOutput::Points,
            (PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop, _) => PullOutput::Lines,
            _ => PullOutput::Triangles,
        };
        match output {
            PullOutput::Points if self.large_points => PullOutput::PointQuads,
            PullOutput::Lines if self.wide_lines => PullOutput::WideLines,
            o => o,
        }
    }

    pub(crate) fn pull_config(&self) -> PullConfig {
        self.pull()
    }

    fn pull(&self) -> PullConfig {
        let attribs = self
            .attribs
            .iter()
            .map(|a| PullAttrib {
                location: a.location,
                constant: false,
                const_kind: PullConstKind::Float,
                slot: a.slot,
                ty: a.format.gl_type,
                size: a.format.size,
                normalized: a.format.normalized,
                integer: a.format.integer,
            })
            .collect();
        PullConfig {
            attribs,
            slots: self.slots,
            index: self.index.pull(),
            prim: self.prim,
            polygon: self.polygon,
            output: self.output(),
            provoking_last: self.provoking_last,
            face_filter: self.face.map(|f| FaceFilter { front: f.front, back: f.back, ccw: f.ccw }),
            cache: self.cache,
            cull: self.cull,
            // A triangle with adjacency draws its corners, picked from among the vertices the draw gives.
            polygon_corners: self.adjacency,
            wide_doubles: true,
            reinterpret_inputs: true,
            default_inputs: true,
            line_diamond: matches!(self.line_style, LineStyle::Bresenham | LineStyle::BresenhamMultisample),
            line_minor: matches!(self.line_style, LineStyle::Bresenham | LineStyle::BresenhamMultisample),
            line_dilate: if self.line_style == LineStyle::BresenhamMultisample { 1.0 } else { 0.0 },
            conservative: self.conservative,
            line_smooth: self.line_style == LineStyle::Smooth,
            line_euclid: !matches!(self.line_style, LineStyle::Bresenham | LineStyle::BresenhamMultisample),
            skip_line_coord: !self.stipple && !matches!(self.line_style, LineStyle::Smooth | LineStyle::BresenhamMultisample),
            ..PullConfig::default()
        }
    }

    /// The vertices one instance of a draw of `count` vertices (indices) comes to.
    pub fn vertex_count(&self, count: u32) -> u32 {
        pulled_vertex_count(&self.pull(), i64::from(self.plain_count(count))).clamp(0, i64::from(u32::MAX)) as u32
    }

    /// The vertices of the plain list or strip that the `count` vertices of a draw with adjacency make.
    fn plain_count(&self, count: u32) -> u32 {
        if !self.adjacency {
            return count;
        }
        match self.prim {
            PullPrim::Lines => count / 4 * 2,
            PullPrim::LineStrip if count >= 4 => count - 2,
            PullPrim::Triangles => count / 6 * 3,
            PullPrim::TriangleStrip if count >= 6 => (count - 4) / 2 + 2,
            _ => 0,
        }
    }

    /// What the vertices of the pulled draw make.
    pub fn topology(&self) -> PulledTopology {
        match pull_topology(&self.pull()) {
            PullTopology::TriangleList => PulledTopology::Triangles,
            PullTopology::LineList => PulledTopology::Lines,
            PullTopology::PointList => PulledTopology::Points,
        }
    }
}

/// The topology the pulled vertices are drawn as.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PulledTopology {
    Triangles,
    Lines,
    Points,
}

pub struct PulledInput<'a> {
    /// The stage whose outputs are drawn: the vertex shader, or (from records only) the last stage of a pipeline with
    /// tessellation or a geometry shader.
    pub stage: Stage,
    pub vs: StageRef<'a>,
    /// The vertex stage's descriptor placement (`flip_y` set: it is the stage before the rasterizer).
    pub map: &'a BindingMap,
    /// The WebGPU group of the extra bindings.
    pub extra_group: u32,
}

/// The bindings of the extra group of a pulled vertex module: the pull parameters, a buffer per vertex slot, the
/// index buffer; or, when the vertex shader ran in a capture pass, the pull parameters and the records it wrote.
pub fn pulled_extras(slots: u32, index: IndexKind, cache: bool) -> Vec<ExtraBinding> {
    let mut extras = vec![ExtraBinding { binding: extra::PULL, ty: ExtraType::ReadOnlyStorage }];
    if cache {
        extras.push(ExtraBinding { binding: extra::CACHE_OUT, ty: ExtraType::ReadOnlyStorage });
        if index != IndexKind::None {
            extras.push(ExtraBinding { binding: extra::FIRST_SLOT, ty: ExtraType::ReadOnlyStorage });
        }
        return extras;
    }
    extras.extend((0..slots).map(|i| ExtraBinding { binding: extra::FIRST_SLOT + i, ty: ExtraType::ReadOnlyStorage }));
    if index != IndexKind::None {
        extras.push(ExtraBinding { binding: extra::FIRST_SLOT + slots, ty: ExtraType::ReadOnlyStorage });
    }
    extras
}

/// The words a geometry shader's output record has after its outputs: the primitive id, the layer, the viewport index and the
/// primitive shading rate.
pub(crate) const GEOMETRY_RECORD_TAIL: [&str; 4] = ["_wgp", "_wgl", "_wgv", "_wgr"];

/// Whether the fragment shader reads the output at `loc` from the vertex records (per vertex, or interpolated by itself).
fn in_records(map: &BindingMap, loc: u32) -> bool {
    map.barycentric.as_ref().is_some_and(|b| b.locations.contains(&loc) || b.spilled.contains(&loc))
}

/// The outputs of the vertex shader as the vertex stage's interface: a variable per location.
pub(crate) fn outputs(st: &gl_shader::translator::TranslatedStage, map: &BindingMap) -> Result<Vec<PullOutputVar>, ShaderError> {
    let mut out = Vec::new();
    for v in &st.outputs {
        let v = v.borrow();
        let Some(base) = v.location else { return Err(ShaderError::new(format!("interface variable {} has no location", v.name))) };
        if v.component.is_some_and(|c| c != 0) {
            return Err(ShaderError::new("component qualifiers on interface variables are not supported"));
        }
        let interp = interpolation(&v);
        // A 64-bit output nothing reads (transform feedback captures it from the variable) is not a varying.
        let leaves: Vec<_> = io_leaves(&v.ty, &v.accessor)
            .into_iter()
            .filter(|l| {
                let loc = (base + l.loc) as u32;
                !(l.comp.is_some() && output_interpolation(map, loc).is_none() && !in_records(map, loc))
            })
            .collect();
        for slot in io_slots(&leaves) {
            let loc = base + slot.loc;
            let interp = output_interpolation(map, loc as u32).map_or_else(|| interp.clone(), str::to_string);
            // An output the fragment shader reads per vertex, or does not read at all, is in the records only (it is no varying:
            // WebGPU counts every varying against the stage's limit, which the outputs of a geometry shader can exceed).
            let spilled = in_records(map, loc as u32) || output_interpolation(map, loc as u32).is_none();
            out.push(PullOutputVar { field: format!("o{loc}"), loc: loc as u32, ty: slot.ty, interp, acc: slot.value, spilled });
        }
    }
    // A geometry shader's records end with words the geometry pass wrote for the draw (read, never a varying); so do a mesh shader's.
    if st.geometry.is_some() || st.mesh.is_some() {
        for f in GEOMETRY_RECORD_TAIL {
            out.push(PullOutputVar { field: f.to_string(), loc: 0, ty: gl_shader::types::GType::Scalar(gl_shader::types::ScalarKind::Uint), interp: String::new(), acc: String::new(), spilled: true });
        }
    }
    Ok(out)
}


/// The fields of OpenGL's draw header the pulling entry reads, from the state buffer's header (the draw parameters ride
/// there, as in the vertex module of an ordinary draw) or fixed where Vulkan has no such state: the size of a point is
/// the stage's `gl_PointSize` when it writes one (else 1) and the point coordinate's origin is the upper left. (The epilogue
/// of a stage before the rasterizer flips the y of the position after the corners of a point's square are added: the
/// header's lower left origin is the Vulkan upper left then, `flipped`.)
fn vulkan_header(code: &str, writes_point_size: bool, flipped: bool) -> String {
    pull_params_in_storage(code)
        .replace("_u._w_hdr.a.x", "vk_state.base_vertex")
        .replace("_u._w_hdr.a.y", "i32(vk_state.base_instance)")
        .replace("_u._w_hdr.a.z", "i32(vk_state.draw_id)")
        .replace("_u._w_hdr.view", VIEW_INDEX)
        .replace("(_u._w_hdr.a.w >> 8u) & 0xffi", "0xffi")
        .replace("(_u._w_hdr.a.w & 4i) != 0i", if writes_point_size { "true" } else { "false" })
        .replace("(_u._w_hdr.a.w & 0x800000i) != 0i", if flipped { "true" } else { "false" })
        .replace("_u._w_hdr.b.z", "vk_state.line_width")
        .replace("_u._w_hdr.b.w", "1.0f")
        .replace("_u._w_hdr.c.zw", "vk_state.vp_size")
        .replace("_u._w_hdr.cons", "vk_state.cons")
}

/// The pull parameters as a read-only storage buffer (`extra::PULL`): a stage may use as many uniform buffers as the device has,
/// and the pass that pulls the vertices of its draw has no uniform buffer to spare.
pub(crate) fn pull_params_in_storage(code: &str) -> String {
    code.replace("var<uniform> _wpl: _WPull;", "var<storage, read> _wpl: _WPull;")
}

/// What `pulled_module` was given.
#[derive(PartialEq)]
struct PulledKey {
    module: ModuleKey,
    stage: Stage,
    map: BindingMap,
    extra_group: u32,
    cfg: PulledConfig,
}

static PULLED: Memo<PulledKey, PassModule> = Memo::new();

/// The vertex module of a pulled draw: it replaces the pipeline's vertex module for draws `cfg` describes (the same one for the same
/// inputs: see [`Memo`]).
pub fn pulled_module(input: &PulledInput, cfg: &PulledConfig) -> Result<PassModule, ShaderError> {
    let key = PulledKey { module: ModuleKey::of(&input.vs), stage: input.stage, map: input.map.clone(), extra_group: input.extra_group, cfg: cfg.clone() };
    let hash = module_hash(&key.module, (input.stage, input.extra_group, cfg));
    let bytes = key.module.bytes() + SMALL_INPUTS;
    PULLED.get_or_make(hash, key, bytes, |m| m.wgsl.len(), || pulled_module_now(input, cfg))
}

fn pulled_module_now(input: &PulledInput, cfg: &PulledConfig) -> Result<PassModule, ShaderError> {
    let vs = translate(input.vs.words, input.vs.entry, input.stage, input.vs.spec, input.vs.robust)?;
    let map = input.map;
    let location_of: std::collections::HashMap<String, i64> = vs.inputs.iter().filter_map(|v| v.borrow().location.map(|l| (v.borrow().name.clone(), l))).collect();
    let slots: Vec<u32> = (0..cfg.slots).map(|i| extra::FIRST_SLOT + i).collect();
    let index_binding = (cfg.index != IndexKind::None).then_some(extra::FIRST_SLOT + cfg.slots);
    let flip = map.flip_y;
    let nv = map.viewport_nv;
    let soft_depth = map.soft_depth_varying.is_some();
    let vs_is_geometry = vs.geometry.is_some() || vs.mesh.is_some();
    let routes_layer = vs.builtin_outputs.contains("gl_Layer");
    let routes_viewport = vs.builtin_outputs.contains("gl_ViewportIndex");
    let entry = pulled_vertex_entry(
        &PullConfig { robust: map.robust.vertex, spill_assembly: map.barycentric.is_some(), spill_unrotate: cfg.unrotate_list, ..cfg.pull() },
        &PullEntryInput {
            capture: None,
            st: &vs,
            attrib_location: Box::new(|name| location_of.get(name).copied().unwrap_or(-1)),
            outputs: outputs(&vs, map)?,
            extras: VaryingExtras {
                clip_distance: map.clip_distance_varying,
                cull_distance: map.cull_distance_varying,
                primitive_id: map.primitive_id_varying,
                primitive_rate: map.fsr.as_ref().and_then(|f| f.primitive_varying),
                point_coord: map.point_coord_varying,
                line_coord: map.line_varying,
                soft_depth: map.soft_depth_varying,
                conservative: map.conservative,
                ms_tag: map.ms_tag_varying,
                spill_index: map.barycentric.as_ref().map(|b| b.records),
                spill_bary: map.barycentric.as_ref().and_then(|b| b.perspective),
                spill_bary_linear: map.barycentric.as_ref().and_then(|b| b.linear),
                spill_bary_centroid: map.barycentric.as_ref().and_then(|b| b.centroid),
                spill_bary_sampling: map.barycentric.as_ref().map_or("", |b| b.sampling.0),
                spill_bary_linear_sampling: map.barycentric.as_ref().map_or("", |b| b.sampling.1),
                ..Default::default()
            },
            bindings: PullBindings { pull: extra::PULL, slots, index: index_binding, cache: cfg.cache.then_some(extra::CACHE_OUT) },
            group: input.extra_group,
            io_leaves: Box::new(pulling_leaves),
            epilogue: Box::new(move |v| {
                let mut lines = Vec::new();
                if flip {
                    lines.extend(crate::link::position_lines(v, nv).into_iter().map(|l| format!("  {l}")));
                    if soft_depth {
                        lines.extend(crate::link::soft_depth_lines(v, "_wo._wsz").into_iter().map(|l| format!("  {l}")));
                    }
                }
                // A geometry shader's primitives of other layers and viewports than the draw's are moved out of the clip volume
                // (the vertex shader's, which writes them to globals, the same).
                for (routed, word, global) in [(routes_layer, "_wgl", "gl_Layer"), (routes_viewport, "_wgv", "gl_ViewportIndex")] {
                    if routed {
                        let target = if word == "_wgl" { "layer" } else { "viewport" };
                        let value = if vs_is_geometry { format!("i32(v.{word})") } else { global.to_string() };
                        lines.push(format!("  if ({value} != vk_state.{target}) {{ {v} = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f); }}"));
                    }
                }
                lines
            }),
            clip_distances: vs.builtin_outputs.contains("gl_ClipDistance") && !map.clip_by_discard,
        },
    )
    .map_err(|e| ShaderError::new(format!("pulled vertex stage: {e:?}")))?;
    let entry = vulkan_header(&entry, vs.builtin_outputs.contains("gl_PointSize"), flip);
    let entry = if cfg.adjacency { skip_adjacent(&entry, cfg.prim) } else { entry };
    let extras = pulled_extras(cfg.slots, cfg.index, cfg.cache);
    if cfg.cache {
        // The vertex shader ran in the capture pass: this stage only reads the records it wrote.
        return finish_bare(map, &entry, extras);
    }
    finish(&vs, Stage::Vertex, map, &entry, false, extras)
}

/// The vertex stage with the primitive pickers (`_w_seg`: the position of an end of a segment in the draw's vertices,
/// `_w_tri`: of a corner of a triangle) of a draw with adjacency: the vertices that an adjacency primitive has besides those
/// of the plain primitive it is drawn as are skipped.
fn skip_adjacent(code: &str, prim: PullPrim) -> String {
    let picker = match prim {
        PullPrim::Lines => "fn _w_seg(s: u32, j: u32) -> u32 {\n  return 4u * s + 1u + j;\n}",
        PullPrim::LineStrip => "fn _w_seg(s: u32, j: u32) -> u32 {\n  return s + 1u + j;\n}",
        PullPrim::Triangles => "fn _w_tri(t: u32, j: u32) -> u32 {\n  return 6u * t + 2u * j;\n}",
        // The triangles are a strip of the even vertices (with the winding alternating the same way).
        PullPrim::TriangleStrip => "fn _w_tri(t: u32, j: u32) -> u32 {\n  return 2u * _w_tri0(t, j);\n}",
        _ => return code.to_string(),
    };
    let (from, to) = if matches!(prim, PullPrim::Lines | PullPrim::LineStrip) { ("fn _w_seg(", "fn _w_seg0(") } else { ("fn _w_tri(", "fn _w_tri0(") };
    format!("{}\n{picker}", code.replace(from, to))
}

/// What a capture pass fetches: the attributes the vertex shader reads, the vertex buffer slots behind them and how
/// the draw is indexed.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CaptureSpec {
    pub attribs: Vec<VertexAttrib>,
    pub slots: u32,
    pub index: IndexKind,
}

/// The vertex shader as a compute pass over every vertex of a draw, for what the vertex stage of WebGPU cannot do
/// (shader stores and atomics): it writes one record per vertex (position, point size, clip and cull distances, then
/// the outputs, see `vertex_record_stride`) at `((instance - first instance) * count + position) * stride` words of the
/// buffer at [`extra::CACHE_OUT`], which [`PulledConfig::cache`] modules draw from.
pub fn capture_module(input: &PulledInput, spec: &CaptureSpec) -> Result<PassModule, ShaderError> {
    let vs = translate(input.vs.words, input.vs.entry, Stage::Vertex, input.vs.spec, input.vs.robust)?;
    let map = input.map;
    let location_of: std::collections::HashMap<String, i64> = vs.inputs.iter().filter_map(|v| v.borrow().location.map(|l| (v.borrow().name.clone(), l))).collect();
    let slots: Vec<u32> = (0..spec.slots).map(|i| extra::FIRST_SLOT + i).collect();
    let index_binding = (spec.index != IndexKind::None).then_some(extra::FIRST_SLOT + spec.slots);
    let outs = outputs(&vs, map)?;
    let types: Vec<gl_shader::types::GType> = outs.iter().map(|o| o.ty.clone()).collect();
    let stride = gl_shader::pulling::vertex_record_stride(types.iter());
    let cfg = PullConfig {
        attribs: spec
            .attribs
            .iter()
            .map(|a| PullAttrib {
                location: a.location,
                constant: false,
                const_kind: PullConstKind::Float,
                slot: a.slot,
                ty: a.format.gl_type,
                size: a.format.size,
                normalized: a.format.normalized,
                integer: a.format.integer,
            })
            .collect(),
        slots: spec.slots,
        index: spec.index.pull(),
        prim: PullPrim::Points,
        output: PullOutput::Points,
        robust: map.robust.vertex,
        wide_doubles: true,
        reinterpret_inputs: true,
            default_inputs: true,
        ..PullConfig::default()
    };
    let capture = gl_shader::pulling::CaptureConfig {
        strides: vec![stride * 4],
        bindings: Some(vec![extra::CACHE_OUT]),
        vertex_record: true,
        ..Default::default()
    };
    let entry = pulled_vertex_entry(
        &cfg,
        &PullEntryInput {
            capture: Some(capture),
            st: &vs,
            attrib_location: Box::new(|name| location_of.get(name).copied().unwrap_or(-1)),
            outputs: outs,
            extras: VaryingExtras::default(),
            bindings: PullBindings { pull: extra::PULL, slots, index: index_binding, cache: None },
            group: input.extra_group,
            io_leaves: Box::new(pulling_leaves),
            epilogue: Box::new(|_| Vec::new()),
            clip_distances: false,
        },
    )
    .map_err(|e| ShaderError::new(format!("vertex capture pass: {e:?}")))?;
    let entry = vulkan_header(&entry, false, false);
    let mut extras = vec![ExtraBinding { binding: extra::PULL, ty: ExtraType::ReadOnlyStorage }, ExtraBinding { binding: extra::CACHE_OUT, ty: ExtraType::Storage }];
    extras.extend((0..spec.slots).map(|i| ExtraBinding { binding: extra::FIRST_SLOT + i, ty: ExtraType::ReadOnlyStorage }));
    extras.extend(index_binding.map(|binding| ExtraBinding { binding, ty: ExtraType::ReadOnlyStorage }));
    finish(&vs, Stage::Compute, map, &entry, false, extras)
}

/// Where the values at the locations of the stage's outputs start in its vertex records (the fragment shader reads the
/// per-vertex inputs there, see [`crate::Barycentric::words`]): `(location, first word)`, for the outputs that are
/// values of the stage (a geometry shader's records end with words of the draw).
pub fn record_words(input: &PulledInput) -> Result<Vec<(u32, u32)>, ShaderError> {
    let vs = translate(input.vs.words, input.vs.entry, input.stage, input.vs.spec, input.vs.robust)?;
    let mut word = gl_shader::pulling::VERTEX_RECORD_HEADER;
    let mut out = Vec::new();
    for o in outputs(&vs, input.map)? {
        if !o.acc.is_empty() {
            out.push((o.loc, word));
        }
        word += if let gl_shader::types::GType::Vector(_, n) = &o.ty { *n } else { 1 };
    }
    Ok(out)
}

/// The words of a captured vertex record for a vertex shader (the buffer holds a record per vertex).
pub fn capture_record_words(input: &PulledInput) -> Result<u32, ShaderError> {
    let vs = translate(input.vs.words, input.vs.entry, Stage::Vertex, input.vs.spec, input.vs.robust)?;
    let outs = outputs(&vs, input.map)?;
    Ok(gl_shader::pulling::vertex_record_stride(outs.iter().map(|o| &o.ty)))
}

/// What a transform feedback capture pass assembles: the vertices of the draw's primitives as the lists they make.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct XfbSpec {
    pub attribs: Vec<VertexAttrib>,
    pub slots: u32,
    pub index: IndexKind,
    pub prim: PullPrim,
    /// The draw's vertices have adjacency that no geometry shader reads: `prim` is the plain list or strip they make.
    pub adjacency: bool,
    /// The primitives are captured with their first vertex provoking (`transformFeedbackPreservesProvokingVertex`, in the first vertex mode).
    pub first_vertex: bool,
    /// Per transform feedback buffer, the first buffer bound to the same WebGPU buffer (a buffer is bound to the pass
    /// once); empty: no two share one.
    pub alias: Vec<u32>,
}

impl XfbSpec {
    fn config(&self) -> PulledConfig {
        PulledConfig {
            prim: self.prim,
            polygon: PullPolygon::Fill,
            index: self.index,
            provoking_last: false,
            unrotate_list: false,
            face: None,
            attribs: self.attribs.clone(),
            slots: self.slots,
            cache: false,
            cull: false,
            large_points: false,
            wide_lines: false,
            line_style: LineStyle::default(),
            stipple: false,
            adjacency: self.adjacency,
            conservative: false,
        }
    }

    /// The vertices one instance of a draw of `count` vertices captures (the primitives' vertices as lists).
    pub fn vertex_count(&self, count: u32) -> u32 {
        self.config().vertex_count(count)
    }

    /// Vertices of one primitive.
    pub fn verts_per_prim(&self) -> u32 {
        match self.prim {
            PullPrim::Points => 1,
            PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop => 2,
            _ => 3,
        }
    }
}

/// The vertex shader as a compute pass over the vertices of the primitives a draw assembles, writing the outputs the
/// `Xfb` execution mode names to the transform feedback buffers (the bindings at [`extra::XFB_FIRST`]), at the byte offsets
/// the pass's uniform gives (`xfbBase`).
pub fn xfb_module(input: &PulledInput, spec: &XfbSpec) -> Result<PassModule, ShaderError> {
    let vs = translate(input.vs.words, input.vs.entry, Stage::Vertex, input.vs.spec, input.vs.robust)?;
    let decl = vs.xfb_decl.clone().ok_or_else(|| ShaderError::new("the vertex shader captures nothing to transform feedback buffers"))?;
    let map = input.map;
    let location_of: std::collections::HashMap<String, i64> = vs.inputs.iter().filter_map(|v| v.borrow().location.map(|l| (v.borrow().name.clone(), l))).collect();
    let slots: Vec<u32> = (0..spec.slots).map(|i| extra::FIRST_SLOT + i).collect();
    let index_binding = (spec.index != IndexKind::None).then_some(extra::FIRST_SLOT + spec.slots);
    let outs = outputs(&vs, map)?;
    let cfg = spec.config();
    let pull = PullConfig { robust: map.robust.vertex, fan_first: spec.first_vertex, ..cfg.pull_config() };
    let items: Vec<gl_shader::pulling::CaptureItem> = decl
        .items
        .iter()
        .filter(|it| it.stream.unwrap_or(0) == 0)
        .map(|it| gl_shader::pulling::CaptureItem { buffer: it.buffer.max(0) as u32, offset: it.offset.max(0) as u32, acc: it.acc.clone(), ty: it.ty.clone(), stream: None })
        .collect();
    let buffers = decl.strides.len();
    let alias: Vec<u32> = (0..buffers as u32).map(|b| spec.alias.get(b as usize).copied().unwrap_or(b)).collect();
    let capture = gl_shader::pulling::CaptureConfig {
        items,
        strides: decl.strides.iter().map(|&s| s.max(0) as u32).collect(),
        bindings: Some((0..buffers as u32).map(|b| extra::XFB_FIRST + b).collect()),
        alias: Some(alias.clone()),
        ..Default::default()
    };
    let entry = pulled_vertex_entry(
        &pull,
        &PullEntryInput {
            capture: Some(capture),
            st: &vs,
            attrib_location: Box::new(|name| location_of.get(name).copied().unwrap_or(-1)),
            outputs: outs,
            extras: VaryingExtras::default(),
            bindings: PullBindings { pull: extra::PULL, slots, index: index_binding, cache: None },
            group: input.extra_group,
            io_leaves: Box::new(pulling_leaves),
            epilogue: Box::new(|_| Vec::new()),
            clip_distances: false,
        },
    )
    .map_err(|e| ShaderError::new(format!("transform feedback pass: {e:?}")))?;
    let entry = vulkan_header(&entry, false, false);
    let entry = if spec.adjacency { skip_adjacent(&entry, spec.prim) } else { entry };
    let mut extras = vec![ExtraBinding { binding: extra::PULL, ty: ExtraType::ReadOnlyStorage }];
    extras.extend((0..spec.slots).map(|i| ExtraBinding { binding: extra::FIRST_SLOT + i, ty: ExtraType::ReadOnlyStorage }));
    extras.extend(index_binding.map(|binding| ExtraBinding { binding, ty: ExtraType::ReadOnlyStorage }));
    extras.extend((0..buffers as u32).filter(|&b| alias[b as usize] == b).map(|b| ExtraBinding { binding: extra::XFB_FIRST + b, ty: ExtraType::Storage }));
    finish(&vs, Stage::Compute, map, &entry, false, extras)
}
