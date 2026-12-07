//! Draw calls, vertex input: vertex buffer slots, vertex pulling plans. Port of `src/gl/draw/vertex-input.ts`.
//!
//! The vertex array comes from [`Context::vao_snapshot`] (plain data, see `vxq_hooks.rs`). Client-side arrays
//! (`VaoBinding::client`) are uploaded to the arena (or a transient buffer) and used like buffer bindings.
//! Vertex pulling of GPU-written indirect commands: `pull_indirect_args` (`indirect_patch.rs`).

use std::collections::BTreeMap;
use std::sync::Arc;

use gl_shader::linker::stage_module::vertex_side_effects;
use gl_shader::linker::{InputKind, Normalize32 as ShaderNorm, VertexInputFormat};
use gl_shader::pulling::{
    pulled_vertex_count, write_pull_uniform, FaceFilter, PullAttrib, PullConfig, PullConstKind, PullIndex, PullOutput, PullPolygon, PullPrim,
    PullUniformAttr, PullUniformParams, PULL_UNIFORM_BYTES,
};
use gl_shader::translator::ShaderStage;
use gl_shader::types::{is64_type, GType};
use gpu::{BufferId, VertexAttribute, VertexBufferLayout, VertexFormat};

use super::types::{PullPlan, VertexSlot};
use super::vxq_hooks::{CurrentKind, VaoAttrib, VaoBinding, VaoSnapshot};
use crate::enums::*;
use crate::mappings::{is_triangle_mode, vertex_format, AttribKind, DrawMode, Normalize32};
use crate::share::ShareTables;
use crate::{Context, GlError, GlResult};

/// How many pull configuration keys a context remembers (see `Context::pull_key`).
const PULL_KEYS_REMEMBERED: usize = 16;

/// One vertex shader input of a program (a column of a matrix input is a location of its own).
#[derive(Clone, Copy, Debug)]
pub struct AttrFact {
    pub location: i64,
    /// The conventional array slot (compatibility built-in attribute).
    pub slot: Option<i64>,
    /// Locations taken (matrix columns x array size).
    pub locations: i64,
    /// A double-precision input.
    pub double: bool,
}

/// One distinct vertex shader input location of a program.
#[derive(Clone, Copy, Debug)]
pub struct LocFact {
    pub location: i64,
    /// The vertex array slot feeding the location (compatibility built-in attributes read conventional arrays).
    pub slot: Option<i64>,
    /// A double-precision input (always fetched by the vertex shader).
    pub double: bool,
}

/// The vertex shader inputs of one link of a program: the declared inputs and their distinct locations.
#[derive(Clone, Debug, Default)]
pub struct AttrFacts {
    pub facts: Vec<AttrFact>,
    /// One per distinct location, in the order the inputs first take them.
    pub locs: Vec<LocFact>,
}

/// What `plan_pull` asks the caller to force (TS `force`: transform feedback / geometry capture passes).
#[derive(Clone, Debug)]
pub struct ForcePull {
    pub output: PullOutput,
    pub instances: i64,
    pub xfb_base: Vec<i64>,
}

/// The vertex buffers of a draw (TS `vertexInputs` result).
#[derive(Clone, Debug)]
pub struct VertexInputs {
    pub slots: Vec<VertexSlot>,
    pub formats: BTreeMap<i64, VertexInputFormat>,
    pub key: String,
}

/// Facts about the stages a pulling plan depends on, read under the share lock.
#[derive(Clone, Debug, Default)]
struct PullFacts {
    side_effects: bool,
    point_size_out: bool,
    cull_distance_out: bool,
    instance_builtins: bool,
    flat_inputs: bool,
    fs_primitive_id: bool,
    fs_point_coord: bool,
    ms_coverage: bool,
    has_fs: bool,
    /// The fragment stage reads gl_FrontFacing.
    fs_front_facing: bool,
}

fn norm_of(n: Option<Normalize32>) -> Option<ShaderNorm> {
    n.map(|n| match n {
        Normalize32::Unorm32 => ShaderNorm::Unorm32,
        Normalize32::Snorm32 => ShaderNorm::Snorm32,
        Normalize32::Packed1010102 { signed, normalized, bgra } => ShaderNorm::Packed1010102 { signed, normalized, bgra },
        Normalize32::Fixed => ShaderNorm::Fixed,
    })
}

fn input_kind(k: AttribKind) -> InputKind {
    match k {
        AttribKind::Float => InputKind::Float,
        AttribKind::Sint => InputKind::Sint,
        AttribKind::Uint => InputKind::Uint,
    }
}

fn pull_prim(m: DrawMode) -> PullPrim {
    match m {
        DrawMode::Points => PullPrim::Points,
        DrawMode::Lines => PullPrim::Lines,
        DrawMode::LineStrip => PullPrim::LineStrip,
        DrawMode::LineLoop => PullPrim::LineLoop,
        DrawMode::Triangles => PullPrim::Triangles,
        DrawMode::TriangleStrip => PullPrim::TriangleStrip,
        DrawMode::TriangleFan => PullPrim::TriangleFan,
    }
}

/// A vertex buffer binding resolved to GPU storage.
struct Source {
    /// Identity of the source (buffer name, or a client array of the binding index).
    id: SrcId,
    buffer: BufferId,
    /// The GPU buffer's size.
    size: u64,
    /// Added to the binding's offset (transient uploads of client arrays).
    base: u64,
}

impl Context {
    /// The vertex shader inputs of a program (TS `layout.attributes`), under the share lock.
    ///
    /// Found once per link of the program (the cache is in the [`crate::programs::Program`], by link generation).
    pub(crate) fn vertex_attrib_facts(&self, prog: u32) -> Arc<AttrFacts> {
        self.with_layout(prog, attr_facts_of).unwrap_or_default()
    }
}

/// [`Context::vertex_attrib_facts`] of the linked program `p` (layout `l`), for callers holding the share lock.
pub(crate) fn attr_facts_of(p: &crate::programs::Program, l: &gl_shader::linker::ProgramLayout) -> Arc<AttrFacts> {
    if let Some((generation, facts)) = &*p.attr_facts.borrow() {
        if *generation == p.link_generation {
            return facts.clone();
        }
    }
    let list: Vec<AttrFact> = l
        .attributes
        .iter()
        .filter(|a| a.location >= 0)
        .map(|a| AttrFact {
            location: a.location,
            slot: a.slot,
            locations: (if let GType::Matrix(m) = &a.ty { i64::from(m.c) } else { 1 }) * a.size,
            double: is64_type(&a.ty),
        })
        .collect();
    let mut locs: Vec<LocFact> = Vec::new();
    for a in &list {
        for k in 0..a.locations {
            let location = a.location + k;
            let at = match locs.iter().position(|x| x.location == location) {
                Some(i) => i,
                None => {
                    locs.push(LocFact { location, slot: None, double: false });
                    locs.len() - 1
                }
            };
            // (The last input naming a slot wins.)
            if a.slot.is_some() {
                locs[at].slot = a.slot;
            }
            locs[at].double |= a.double;
        }
    }
    let facts = Arc::new(AttrFacts { facts: list, locs });
    *p.attr_facts.borrow_mut() = Some((p.link_generation, facts.clone()));
    facts
}

impl Context {
    /// The vertex array attribute and current value feeding attribute slot `slot` (TS `attribSource`): a generic
    /// attribute, or a conventional array (FF_ATTRIB) for compatibility built-in attributes.
    pub(crate) fn attrib_source(&self, vao: &VaoSnapshot, loc: i64, slot: Option<i64>) -> (VaoAttrib, super::vxq_hooks::CurrentAttrib) {
        let s = slot.unwrap_or(loc).max(0) as usize;
        (vao.attrib(s), self.draw_current_attrib(s))
    }

    /// Resolves a binding to GPU storage: its buffer, or the transient upload of its client array.
    fn binding_source(&mut self, t: &ShareTables, b: &VaoBinding, index: u32, loc: i64, func: &str) -> GlResult<Source> {
        if let Some(c) = &b.client {
            let (buffer, base) = self.transient_write(c, 4);
            return Ok(Source { id: client_id(c), buffer, size: base + (c.len() as u64).next_multiple_of(4), base });
        }
        match t.buffers.get(b.buffer).and_then(|x| x.gpu()) {
            Some((buffer, size)) => Ok(Source { id: SrcId::Buffer(b.buffer as u64), buffer, size, base: 0 }),
            None => Err(GlError::invalid_operation(format!("{func}: vertex attribute {loc} is enabled but has no buffer"))),
        }
    }

    /// Assembles the vertex buffers for the vertex shader's inputs (TS `vertexInputs`).
    pub(crate) fn vertex_inputs(&mut self, vs_prog: u32, vao: &VaoSnapshot, func: &str) -> GlResult<VertexInputs> {
        struct Group {
            src: Source,
            stride: i64,
            divisor: u32,
            binding: Option<u32>,
            attrs: Vec<(i64, u64, crate::mappings::VertexFormatInfo)>,
        }
        let facts = self.vertex_attrib_facts(vs_prog);
        let share = self.share_ref();
        let t = share.lock();
        let mut groups: Vec<Group> = Vec::with_capacity(2);
        let mut constants: Vec<(i64, CurrentKind, [u8; 16])> = Vec::new();
        let mut formats: BTreeMap<i64, VertexInputFormat> = BTreeMap::new();
        let mut seen: Vec<(i64, i64)> = Vec::with_capacity(facts.facts.len());
        let mut client_uploads: BTreeMap<SrcId, (BufferId, u64, u64)> = BTreeMap::new();
        for a in facts.facts.iter() {
            for k in 0..a.locations {
                let loc = a.location + k;
                // Aliased attributes share one input per location.
                if seen.contains(&(loc, a.slot.unwrap_or(-1))) {
                    continue;
                }
                seen.push((loc, a.slot.unwrap_or(-1)));
                let (attr, cur) = self.attrib_source(vao, loc, a.slot);
                if !attr.enabled {
                    let (kind, bytes) = cur.as_32bit();
                    constants.push((loc, kind, bytes));
                    let ik = match kind {
                        CurrentKind::Sint => InputKind::Sint,
                        CurrentKind::Uint => InputKind::Uint,
                        _ => InputKind::Float,
                    };
                    formats.insert(loc, VertexInputFormat { kind: ik, components: 4, normalize: None });
                    continue;
                }
                let binding = vao.binding(&attr);
                let src = if binding.client.is_some() {
                    // One upload per client array.
                    let (buffer, size, base) = *client_uploads.entry(client_id(binding.client.as_deref().unwrap_or(&[]))).or_insert_with(|| {
                        let c = binding.client.as_deref().unwrap_or(&[]);
                        let (b, o) = self.transient_write(c, 4);
                        (b, o + (c.len() as u64).next_multiple_of(4), o)
                    });
                    Source { id: client_id(binding.client.as_deref().unwrap_or(&[])), buffer, size, base }
                } else {
                    self.binding_source(&t, &binding, attr.binding, loc, func)?
                };
                let Some(fmt) = vertex_format(attr.size, attr.ty, attr.normalized, attr.integer) else {
                    return Err(GlError::invalid_operation(format!(
                        "{func}: unsupported vertex format (size {}, type 0x{:x}, normalized {})",
                        attr.size, attr.ty, attr.normalized
                    )));
                };
                let offset = src.base + binding.offset + u64::from(attr.relative_offset);
                match groups.iter_mut().find(|g| g.src.id == src.id && g.stride == i64::from(binding.stride) && g.divisor == binding.divisor) {
                    Some(g) => {
                        g.attrs.push((loc, offset, fmt));
                        if g.binding != Some(attr.binding) {
                            g.binding = None;
                        }
                    }
                    None => groups.push(Group {
                        stride: i64::from(binding.stride),
                        divisor: binding.divisor,
                        binding: Some(attr.binding),
                        attrs: vec![(loc, offset, fmt)],
                        src,
                    }),
                }
                formats.insert(loc, VertexInputFormat { kind: input_kind(fmt.kind), components: i64::from(fmt.components), normalize: norm_of(fmt.normalize) });
            }
        }
        drop(t);
        let mut slots: Vec<VertexSlot> = Vec::with_capacity(groups.len() + usize::from(!constants.is_empty()));
        for g in &mut groups {
            if g.stride % 4 != 0 {
                return Err(GlError::invalid_operation(format!("{func}: vertex stride {} is not a multiple of 4 (WebGPU requirement)", g.stride)));
            }
            // (A divisor > 1 is not supported by vertex buffers: the plan pulls those draws, otherwise 1.)
            // Split attributes into windows that fit in one stride.
            g.attrs.sort_by_key(|a| a.1);
            let mut cur: Vec<(i64, u64, crate::mappings::VertexFormatInfo)> = Vec::new();
            let flush = |cur: &mut Vec<(i64, u64, crate::mappings::VertexFormatInfo)>, slots: &mut Vec<VertexSlot>| {
                if cur.is_empty() {
                    return;
                }
                let base = cur[0].1 / 4 * 4;
                let attributes: Vec<VertexAttribute> =
                    cur.iter().map(|a| VertexAttribute { format: a.2.format, offset: a.1 - base, shader_location: a.0 as u32 }).collect();
                let end = cur.iter().map(|a| a.1 - base + u64::from(a.2.byte_size)).max().unwrap_or(0);
                slots.push(VertexSlot {
                    buffer: g.src.buffer,
                    offset: base,
                    stride: g.stride as u64,
                    max_attrib_end: end,
                    step_instance: g.divisor != 0,
                    size: g.src.size,
                    layout: VertexBufferLayout { array_stride: g.stride as u64, step_instance: g.divisor != 0, attributes },
                    binding: g.binding,
                    constants: false,
                });
                cur.clear();
            };
            for a in g.attrs.iter().copied() {
                if !cur.is_empty() {
                    let base = cur[0].1 / 4 * 4;
                    if g.stride == 0 || a.1 - base + u64::from(a.2.byte_size) > g.stride as u64 {
                        flush(&mut cur, &mut slots);
                    }
                }
                cur.push(a);
            }
            flush(&mut cur, &mut slots);
        }
        if !constants.is_empty() {
            let mut data = Vec::with_capacity(constants.len() * 16);
            for c in &constants {
                data.extend_from_slice(&c.2);
            }
            let off = self.arena_write_or_flush(&data, 4)?;
            let attributes = constants
                .iter()
                .enumerate()
                .map(|(i, c)| VertexAttribute {
                    shader_location: c.0 as u32,
                    offset: i as u64 * 16,
                    format: match c.1 {
                        CurrentKind::Sint => VertexFormat::Sint32x4,
                        CurrentKind::Uint => VertexFormat::Uint32x4,
                        _ => VertexFormat::Float32x4,
                    },
                })
                .collect();
            slots.push(VertexSlot {
                buffer: self.stream.arena_buffer(),
                offset: off,
                stride: 0,
                max_attrib_end: data.len() as u64,
                step_instance: true,
                size: gpu::ARENA_SIZE as u64 - off,
                layout: VertexBufferLayout { array_stride: 0, step_instance: true, attributes },
                binding: None,
                constants: true,
            });
        }
        let max = self.adapter.limits().max_vertex_buffers as usize;
        if slots.len() > max {
            return Err(GlError::invalid_operation(format!("{func}: draw needs {} vertex buffers but WebGPU allows {max}", slots.len())));
        }
        let mut key = String::with_capacity(formats.len() * 6);
        for (l, f) in &formats {
            super::util::push_int(&mut key, *l);
            key.push(match f.kind {
                InputKind::Float => 'f',
                InputKind::Sint => 's',
                InputKind::Uint => 'u',
            });
            super::util::push_int(&mut key, f.components);
            key.push_str(match f.normalize {
                Some(ShaderNorm::Unorm32) => "u",
                Some(ShaderNorm::Snorm32) => "s",
                Some(ShaderNorm::Packed1010102 { signed, normalized, bgra }) => match (signed, normalized, bgra) {
                    (false, false, false) => "p0",
                    (false, false, true) => "p1",
                    (false, true, false) => "p2",
                    (false, true, true) => "p3",
                    (true, false, false) => "p4",
                    (true, false, true) => "p5",
                    (true, true, false) => "p6",
                    (true, true, true) => "p7",
                },
                Some(ShaderNorm::Fixed) => "x",
                None => "",
            });
        }
        Ok(VertexInputs { slots, formats, key })
    }

    /// The text key of a pull configuration (its `Debug` form), remembered for the configurations drawn lately: draws
    /// repeat a handful of them, and formatting one costs more than the draw's other work.
    pub(crate) fn pull_key(&mut self, cfg: &PullConfig) -> String {
        if let Some((_, k)) = self.draw.pull_keys.iter().find(|(c, _)| c == cfg) {
            return k.clone();
        }
        let k = format!("{cfg:?}");
        if self.draw.pull_keys.len() >= PULL_KEYS_REMEMBERED {
            self.draw.pull_keys.remove(0);
        }
        self.draw.pull_keys.push((cfg.clone(), k.clone()));
        k
    }

    /// Facts about the vertex and fragment stages (under the share lock).
    fn pull_facts(&self, vs_prog: u32, fs_prog: Option<u32>, flat_colors: bool) -> PullFacts {
        let mut f = PullFacts::default();
        // The vertex stage's flat outputs holding one value for every vertex of an instance (name, location): their
        // fragment inputs take the same value from any vertex, whatever the provoking vertex convention.
        let mut uniform_outs: Vec<(String, Option<i64>)> = Vec::new();
        if let Some((se, ps, cd, ib)) = self.with_stage(vs_prog, ShaderStage::Vertex, |vs| {
            if !vs.instance_uniform_outputs.is_empty() {
                uniform_outs = vs.outputs.iter().map(|o| o.borrow()).filter(|o| vs.instance_uniform_outputs.contains(&o.name)).map(|o| (o.name.clone(), o.location)).collect();
            }
            (
                vertex_side_effects(vs),
                vs.builtin_outputs.contains("gl_PointSize"),
                vs.builtin_outputs.contains("gl_CullDistance"),
                vs.builtin_inputs.contains("gl_InstanceID") || vs.builtin_inputs.contains("gl_InstanceIndex"),
            )
        }) {
            (f.side_effects, f.point_size_out, f.cull_distance_out, f.instance_builtins) = (se, ps, cd, ib);
        }
        if let Some(fp) = fs_prog {
            if let Some(r) = self.with_stage(fp, ShaderStage::Fragment, |fs| {
                let flat = fs.inputs.iter().any(|i| {
                    let i = i.borrow();
                    let flat = i.interpolation == gl_shader::translator::stage_types::InterpolationKind::Flat;
                    let uniform = flat
                        && uniform_outs.iter().any(|(n, l)| match (i.location, *l) {
                            (Some(a), Some(b)) => a == b,
                            (None, None) => *n == i.name,
                            _ => false,
                        });
                    (flat && !uniform) || (flat_colors && i.legacy_color && !i.interpolation_explicit)
                });
                (
                    flat,
                    fs.builtin_inputs.contains("gl_PrimitiveID"),
                    fs.builtin_inputs.contains("gl_PointCoord"),
                    super::ms_emulation::ms_coverage_needed(self, Some(fs)),
                    fs.builtin_inputs.contains("gl_FrontFacing"),
                )
            }) {
                f.has_fs = true;
                (f.flat_inputs, f.fs_primitive_id, f.fs_point_coord, f.ms_coverage, f.fs_front_facing) = r;
            }
        }
        f
    }

    /// Decides whether a draw needs vertex pulling and prepares its resources (TS `planPull`). `Ok(None)`: the
    /// draw uses vertex buffers. `force`: capture passes always pull. `spill`: spilled varyings need the vertex
    /// records.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_pull(
        &mut self,
        func: &str,
        mode: DrawMode,
        opts: &super::types::DrawOpts,
        vao: &VaoSnapshot,
        vs_prog: u32,
        fs_prog: Option<u32>,
        force: Option<&ForcePull>,
        spill: bool,
    ) -> GlResult<Option<PullPlan>> {
        let tri = is_triangle_mode(mode);
        let polygon = if tri && force.is_none() { self.state.raster.polygon_mode } else { GL_FILL };
        let lineish = matches!(mode, DrawMode::Lines | DrawMode::LineStrip | DrawMode::LineLoop) || polygon == GL_LINE;
        let pointish = mode == DrawMode::Points || polygon == GL_POINT;
        let mut reasons: Vec<&'static str> = Vec::new();
        // Vertex format / layout limitations. One location per column (also for dvec3/dvec4 columns).
        let facts = self.vertex_attrib_facts(vs_prog);
        let locs = &facts.locs;
        // Double-precision inputs are always fetched by the vertex shader (raw 64-bit words).
        if locs.iter().any(|l| l.double) {
            reasons.push("double");
        }
        let (max_stride, max_buffers, max_attributes, uniform_align) = {
            let lim = self.adapter.limits();
            (lim.max_vertex_buffer_array_stride, lim.max_vertex_buffers, lim.max_vertex_attributes, lim.min_uniform_buffer_offset_alignment)
        };
        let features = self.adapter.features();
        let mut buffers_used: Vec<SrcId> = Vec::new();
        for lf in locs.iter() {
            let at = self.attrib_source(vao, lf.location, lf.slot).0;
            if !at.enabled {
                continue;
            }
            let bd = vao.binding(&at);
            let used = if bd.client.is_some() {
                Some(client_id(bd.client.as_deref().unwrap_or(&[])))
            } else if bd.buffer != 0 {
                Some(SrcId::Buffer(bd.buffer as u64))
            } else {
                None
            };
            if let Some(u) = used.filter(|u| !buffers_used.contains(u)) {
                buffers_used.push(u);
            }
            let fmt = vertex_format(at.size, at.ty, at.normalized, at.integer);
            let off = bd.offset + u64::from(at.relative_offset);
            match fmt {
                None => reasons.push(match at.ty {
                    GL_UNSIGNED_INT_10F_11F_11F_REV => "format: 10f_11f_11f",
                    GL_INT_2_10_10_10_REV | GL_UNSIGNED_INT_2_10_10_10_REV => "format: 2_10_10_10 (size < 4)",
                    GL_HALF_FLOAT | GL_FLOAT if at.integer => "format: integer float",
                    _ => "format",
                }),
                Some(_) if at.long => reasons.push("format"),
                Some(f) => {
                    if bd.stride % 4 != 0 || off % u64::from(f.byte_size.min(4)) != 0 || bd.stride.max(0) as u64 > max_stride {
                        reasons.push("alignment");
                    }
                }
            }
            if bd.divisor > 1 {
                reasons.push("divisor");
            }
        }
        if buffers_used.len() as u64 + 1 > max_buffers {
            reasons.push("buffers");
        }
        // Locations beyond WebGPU's vertex attributes (GL_MAX_VERTEX_ATTRIBS is 32): fetched by the vertex shader.
        if locs.len() as u64 > max_attributes || locs.iter().any(|l| l.location as u64 >= max_attributes) {
            reasons.push("attribute-locations");
        }
        let vv = self.vertex_variant();
        let pf = self.pull_facts(vs_prog, fs_prog, vv.flat_legacy_colors);
        let provoking_last = self.state.raster.provoking_vertex == GL_LAST_VERTEX_CONVENTION;
        if provoking_last && !pointish && pf.flat_inputs {
            reasons.push("provoking");
        }
        // Polygon mode LINE / POINT: flat outputs of the edges / vertices come from the polygon's provoking vertex.
        if tri && polygon != GL_FILL && pf.flat_inputs && !reasons.contains(&"provoking") {
            reasons.push("provoking");
        }
        let prim_divisor = if tri && force.is_none() { opts.prim_divisor.unwrap_or(1) } else { 1 };
        // (Polygon mode LINE / POINT draws the edges / vertices: the hardware index would count those.)
        if pf.fs_primitive_id && (!features.has(gpu::Feature::PrimitiveIndex) || prim_divisor > 1 || (tri && polygon != GL_FILL)) {
            reasons.push("primitive-id");
        }
        let lr = if force.is_some() { None } else { self.draw.legacy_raster.clone() };
        // Emulated multisampling with gl_SampleMaskIn of whole-pixel fragments: primitives drawn as polygons whose
        // coverage of every sample position the fragment shader tests (lines as rectangles, points as squares).
        let ms_cov = force.is_none() && pf.ms_coverage;
        if ms_cov {
            reasons.push("sample-coverage");
        }
        // OpenGL ES: single-sample lines of any width follow the diamond-exit rule (ES 3.2 section 13.6.2.1), which
        // the GPU's native lines (rectangles) do not: they are drawn as minor-axis parallelograms like wide lines.
        let ms_target = self.state.enabled(GL_MULTISAMPLE) == Some(true) && (self.draw.ms_sample.is_some() || self.fb_sample_info(self.framebuffers.draw).0 > 1);
        let es_lines = self.is_native_es() && lineish && !ms_target;
        let wide = lineish && (self.state.raster.line_width > 1.0 || lr.as_ref().is_some_and(|l| l.line_coord) || ms_cov || es_lines);
        if wide {
            reasons.push("wide-lines");
        }
        let program_point_size = self.program_point_size_enabled() && pf.point_size_out;
        let coord_replace = fs_prog.is_some_and(|fp| self.with_stage(fp, ShaderStage::Fragment, |fs| self.point_coord_replace(fs) != 0).unwrap_or(false));
        let quads = pointish
            && (self.state.raster.point_size != 1.0 || program_point_size || pf.fs_point_coord || coord_replace || lr.as_ref().is_some_and(|l| l.point_smooth) || ms_cov);
        if quads {
            reasons.push("points");
        }
        // Polygon offset of polygons drawn as lines / points: the vertex stage passes each source triangle's depth slope
        // to the fragment stage (`PullConfig::polygon_slope`; no geometry / tessellation stage makes the triangles).
        let polygon_slope = tri && force.is_none() && polygon != GL_FILL && self.polygon_slope_wanted() && {
            let st = self.active_stages();
            st.gs.is_none() && st.tes.is_none()
        };
        if polygon_slope {
            reasons.push("polygon-slope");
        }
        // gl_FrontFacing of polygons drawn as lines / points (GL 4.6 14.6.1: decided for the polygon, before the polygon
        // mode): the vertex stage passes each source triangle's facing to the fragment stage (`PullConfig::polygon_facing`;
        // the output triangles of geometry / tessellation stages are drawn from their records, `polygon_groups`).
        let polygon_facing = tri && force.is_none() && polygon != GL_FILL && pf.fs_front_facing && {
            let st = self.active_stages();
            st.gs.is_none() && st.tes.is_none()
        };
        if polygon_facing {
            reasons.push("polygon-facing");
        }
        // gl_PrimitiveID of decomposed quads / polygons from the primitive words that follow the triangles' indices
        // (`PullConfig::prim_words`: polygons split by primitive restart).
        let prim_words = tri && force.is_none() && opts.prim_words && pf.fs_primitive_id && indexed_u32_words(opts, vao);
        if prim_words {
            reasons.push("primitive-id");
        }
        // (Culling applies before the polygon mode, GL 4.6 14.6.1 / 14.6.4: without a compatibility face filter, a culled
        // face of polygons drawn as lines / points is filtered here; the GPU does not cull line / point lists.)
        let cull_filter = (force.is_none() && self.state.enabled(GL_CULL_FACE) == Some(true))
            .then(|| FaceFilter { front: self.state.raster.cull_face == GL_BACK, back: self.state.raster.cull_face == GL_FRONT, ccw: false });
        let face_filter = lr
            .as_ref()
            .and_then(|l| l.face_filter)
            .or(cull_filter)
            .filter(|_| tri && polygon != GL_FILL)
            .map(|f| FaceFilter { ccw: self.front_ccw(), ..f });
        if face_filter.is_some() {
            reasons.push("face-filter");
        }
        // INTEL_conservative_rasterization: enlarged like smoothed polygons (the fragment stage keeps the touched
        // pixels).
        let polygon_smooth = tri
            && polygon == GL_FILL
            && (lr.as_ref().is_some_and(|l| l.polygon_smooth) || self.state.enabled(super::variants::GL_CONSERVATIVE_RASTERIZATION_INTEL) == Some(true));
        if polygon_smooth {
            reasons.push("polygon-smooth");
        }
        // NV_fill_rectangle: triangles drawn as their bounding rectangles.
        let fill_rect = tri && force.is_none() && polygon == GL_FILL && self.draw.fill_rect_draw && !polygon_smooth;
        if fill_rect {
            reasons.push("fill-rectangle");
        }
        if force.is_none() && pf.side_effects {
            reasons.push("side-effects");
        }
        // Spilled varyings: the fragment stage reads vertex records (side-effect pass, then a pulled draw).
        if spill {
            reasons.push("spilled-varyings");
        }
        // Clip planes without clip distances: the triangles are clipped as geometry from vertex records (`clip_record_pass`).
        if force.is_none() && !spill && self.clip_geometry_mask(mode, opts, vs_prog) != 0 {
            reasons.push("clip-planes");
        }
        // Cull distances: the vertex stage evaluates every vertex of its primitive.
        let cull = force.is_none() && pf.cull_distance_out;
        if cull {
            reasons.push("cull-distances");
        }
        let indexed = opts.index_type.is_some();
        // GPU-written indirect commands: topologies, polygon modes and 8-bit indices WebGPU cannot draw natively are
        // pulled (the commands cannot be read to expand them).
        if opts.indirect.is_some() && (matches!(mode, DrawMode::TriangleFan | DrawMode::LineLoop) || polygon != GL_FILL) {
            reasons.push("indirect-topology");
        }
        if opts.indirect.is_some() && opts.index_type == Some(GL_UNSIGNED_BYTE) {
            reasons.push("indirect-u8-indices");
        }
        // Without indirect-first-instance, a GPU command's base instance is applied by vertex pulling when the stage counts instances
        // from it (gl_InstanceID is the instance index less the base instance; the stage reads gl_BaseInstance itself from the header a
        // patch writes).
        if opts.indirect.is_some()
            && force.is_none()
            && !features.has(gpu::Feature::IndirectFirstInstance)
            && (pf.instance_builtins
                || locs.iter().any(|l| {
                    let at = self.attrib_source(vao, l.location, l.slot).0;
                    at.enabled && vao.binding(&at).divisor > 0
                }))
        {
            reasons.push("indirect-base-instance");
        }
        if (matches!(mode, DrawMode::TriangleFan | DrawMode::LineLoop) || polygon != GL_FILL) && indexed {
            let eb = vao.element_buffer;
            if eb != 0 && self.share.lock().buffers.get(eb).is_some_and(|b| !b.shadow_valid) {
                reasons.push("gpu-indices");
            }
        }
        if reasons.is_empty() && force.is_none() {
            return Ok(None);
        }
        if force.is_none() {
            for r in &reasons {
                crate::planlog::template_lookup(r);
            }
        }
        // Build the configuration.
        let share = self.share_ref();
        let t = share.lock();
        let mut slot_of: Vec<SrcId> = Vec::new();
        let mut slots: Vec<BufferId> = Vec::new();
        let mut attribs: Vec<PullAttrib> = Vec::new();
        let mut uattrs: Vec<PullUniformAttr> = Vec::new();
        let mut client_uploads: BTreeMap<SrcId, (BufferId, u64)> = BTreeMap::new();
        for lf in locs.iter() {
            let (loc, src) = (lf.location, lf.slot);
            let (at, cur) = self.attrib_source(vao, loc, src);
            if !at.enabled {
                if lf.double {
                    // 4 doubles (32 bytes: value and value2 of the location's record).
                    attribs.push(PullAttrib { location: loc as u32, constant: true, const_kind: PullConstKind::Float, slot: 0, ty: GL_DOUBLE, size: 4, normalized: false, integer: false });
                    let slot = src.unwrap_or(loc).max(0) as usize;
                    uattrs.push(PullUniformAttr { location: loc, offset: 0, stride: 0, divisor: 0, value: Some(self.draw_current_attrib_doubles(slot).to_vec()) });
                    continue;
                }
                let (kind, bytes) = cur.as_32bit();
                let ck = match kind {
                    CurrentKind::Sint => PullConstKind::Sint,
                    CurrentKind::Uint => PullConstKind::Uint,
                    _ => PullConstKind::Float,
                };
                attribs.push(PullAttrib { location: loc as u32, constant: true, const_kind: ck, slot: 0, ty: GL_FLOAT, size: 4, normalized: false, integer: false });
                uattrs.push(PullUniformAttr { location: loc, offset: 0, stride: 0, divisor: 0, value: Some(bytes.to_vec()) });
                continue;
            }
            let bd = vao.binding(&at);
            let (id, buffer, base) = if let Some(c) = &bd.client {
                let id = client_id(c);
                let (b, o) = *client_uploads.entry(id).or_insert_with(|| self.transient_write(c, 4));
                (id, b, o)
            } else {
                match t.buffers.get(bd.buffer).and_then(|x| x.gpu()) {
                    Some((b, _)) => (SrcId::Buffer(bd.buffer as u64), b, 0),
                    None => return Err(GlError::invalid_operation(format!("{func}: vertex attribute {loc} is enabled but has no buffer"))),
                }
            };
            let slot = match slot_of.iter().position(|s| *s == id) {
                Some(i) => i,
                None => {
                    slot_of.push(id);
                    slots.push(buffer);
                    slots.len() - 1
                }
            };
            attribs.push(PullAttrib { location: loc as u32, constant: false, const_kind: PullConstKind::Float, slot: slot as u32, ty: at.ty, size: at.size as u32, normalized: at.normalized, integer: at.integer });
            uattrs.push(PullUniformAttr { location: loc, offset: (base + bd.offset + u64::from(at.relative_offset)) as i64, stride: i64::from(bd.stride), divisor: i64::from(bd.divisor), value: None });
        }
        let mut index: Option<BufferId> = None;
        let mut index_offset: u64 = 0;
        let mut index_kind = PullIndex::None;
        if indexed {
            index_kind = match opts.index_type {
                Some(GL_UNSIGNED_BYTE) => PullIndex::U8,
                Some(GL_UNSIGNED_SHORT) => PullIndex::U16,
                _ => PullIndex::U32,
            };
            let eb = vao.element_buffer;
            match &opts.indices {
                super::types::Indices::Client(bytes) => {
                    let mut padded = bytes.to_vec();
                    padded.resize(bytes.len().next_multiple_of(4) + 4, 0);
                    let (b, o) = self.transient_write(&padded, 256);
                    index = Some(b);
                    index_offset = o;
                }
                other if eb != 0 => {
                    let Some((b, _)) = t.buffers.get(eb).and_then(|x| x.gpu()) else {
                        return Err(GlError::invalid_operation(format!("{func}: element buffer has no storage")));
                    };
                    index = Some(b);
                    index_offset = other.offset();
                }
                _ => return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound"))),
            }
        }
        drop(t);
        let output = if let Some(f) = force {
            f.output
        } else if pointish {
            if quads {
                PullOutput::PointQuads
            } else {
                PullOutput::Points
            }
        } else if lineish {
            if wide {
                PullOutput::WideLines
            } else {
                PullOutput::Lines
            }
        } else {
            PullOutput::Triangles
        };
        let lr_line_smooth = lr.as_ref().is_some_and(|l| l.line_smooth);
        let lr_point_smooth = lr.as_ref().is_some_and(|l| l.point_smooth);
        let cfg = PullConfig {
            attribs,
            slots: slots.len() as u32,
            index: index_kind,
            prim: pull_prim(mode),
            polygon: match polygon {
                GL_LINE => PullPolygon::Line,
                GL_POINT => PullPolygon::Point,
                _ => PullPolygon::Fill,
            },
            output,
            provoking_last: force.is_none() && provoking_last,
            fan_first: self.state.raster.provoking_vertex == GL_FIRST_VERTEX_CONVENTION,
            cull,
            prim_divisor: (prim_divisor > 1 && pf.fs_primitive_id).then_some(prim_divisor),
            polygon_corners: tri && polygon == GL_POINT && force.is_none() && (pf.flat_inputs || pf.fs_primitive_id || polygon_slope || polygon_facing),
            polygon_slope,
            polygon_facing: polygon_facing.then(|| self.front_ccw()),
            prim_words: prim_words && index_kind == PullIndex::U32,
            edge_mask: opts.edge_mask
                && tri
                && polygon != GL_FILL
                && index_kind == PullIndex::U32
                && (opts.indices.is_client() || vao.element_buffer == super::rewrite::MASKED_ELEMENT_BUFFER),
            face_filter,
            line_smooth: wide && lr_line_smooth,
            line_diamond: wide && !lr_line_smooth && !ms_cov && !ms_target,
            line_minor: wide && es_lines && !ms_cov,
            point_smooth: quads && lr_point_smooth,
            polygon_smooth,
            polygon_edges: (polygon_smooth && prim_divisor > 1).then_some(prim_divisor),
            fill_rect,
            ..PullConfig::default()
        };
        let key = self.pull_key(&cfg);
        let vertex_count = pulled_vertex_count(&cfg, opts.count);
        let mut bytes = vec![0u8; PULL_UNIFORM_BYTES];
        let params = PullUniformParams {
            first: opts.first,
            count: opts.count,
            index_offset: index_offset as i64,
            base_vertex: i64::from(opts.base_vertex),
            base_instance: i64::from(opts.base_instance),
            verts_per_instance: Some(vertex_count),
            total: Some(force.map_or(0, |f| vertex_count * f.instances)),
            xfb_base: force.map(|f| f.xfb_base.clone()).unwrap_or_default(),
            attrs: uattrs,
        };
        write_pull_uniform(&mut bytes, 0, &params).map_err(|e| GlError::invalid_operation(format!("{func}: {e}")))?;
        let align = 256.max(uniform_align) as usize;
        let uoff = self.arena_write_or_flush(&bytes, align)?;
        let (mut indirect_args, mut dispatch_args) = (None, None);
        if opts.indirect.is_some() {
            // Commands written by the GPU: a compute pass reads the command, fills the pull uniform and writes the
            // pulled draw's (or capture pass's) arguments.
            let Some(ic) = self.draw.gpu_header.clone() else {
                return Err(GlError::invalid_operation(format!("{func}: internal: GPU indirect draw without its command context")));
            };
            let (a, d) = self.pull_indirect_args(&cfg, &ic, uoff, force.is_some());
            indirect_args = Some(a);
            dispatch_args = d;
        }
        Ok(Some(PullPlan {
            cfg,
            key,
            vertex_count,
            uniform_offset: uoff,
            slots,
            index,
            capture_buffers: None,
            cache_buffer: None,
            indirect_args,
            dispatch_args,
            params: Some(params),
        }))
    }

    /// The 2D grid for `threads` invocations of a 64-wide workgroup (shaders use gid.x + gid.y * nwg.x * 64) (TS
    /// `dispatch1D`).
    pub(crate) fn dispatch_1d(threads: u64) -> (u32, u32) {
        let groups = threads.div_ceil(64);
        let gx = groups.clamp(1, 65535);
        (gx as u32, groups.div_ceil(gx).max(1) as u32)
    }
}


/// The indices of a draw are u32 values followed by one word per triangle (`DrawOpts::edge_mask` / `prim_words`): client
/// indices the engine generated, or the masked list of `rewrite::draw_masked_polygons`.
fn indexed_u32_words(opts: &super::types::DrawOpts, vao: &VaoSnapshot) -> bool {
    opts.index_type == Some(GL_UNSIGNED_INT) && (opts.indices.is_client() || vao.element_buffer == super::rewrite::MASKED_ELEMENT_BUFFER)
}

/// Identity of a client array's data: bindings sharing one block (the columns of a legacy draw's packed client
/// arrays) share one upload and one vertex buffer slot (TS: one GLBuffer per group).
fn client_id(c: &[u8]) -> SrcId {
    SrcId::Client(c.as_ptr() as usize)
}

/// Identity of the data a vertex binding reads: a buffer, or a client array (by the address of its data).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum SrcId {
    Buffer(u64),
    Client(usize),
}
