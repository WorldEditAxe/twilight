//! Geometry shaders, built from `gl-shader`'s emulation of the same stage in OpenGL.
//!
//! WebGPU has no geometry stage. A pipeline with one runs as passes that share buffers:
//!
//! 1. the *vertex cache*: the vertex shader as a compute pass over the draw's vertices (see
//!    [`crate::prerast::vertex_cache_passes`]), writing the outputs the geometry shader reads;
//! 2. the *geometry pass*: the geometry shader as a compute pass with a thread for every invocation of every input
//!    primitive. Each emitted vertex is a record (the layout of a vertex shader's cached record: position, point size,
//!    clip and cull distances, then the outputs, so that a pulled stage can read it, then the primitive id, the layer
//!    and the viewport index), and the emitted primitives are an index list (lists of triangles, lines or points; a
//!    slot a thread did not use holds the index of a record with a NaN position, which draws nothing);
//! 3. the draw: a pulled vertex stage that reads the records through the index list (see [`crate::PulledConfig`]).

use gl_shader::linker::geometry::{geometry_entry_with, gs_xfb_modules, vertex_cache_layout, GsBindings, GsXfbItem};
use gl_shader::linker::{io_leaves, GsOptions, GsRecordLayout, GsRecordLeaf};
use gl_shader::pulling::VERTEX_RECORD_HEADER;
use gl_shader::translator::stage_types::{GsInput, GsOutput};
use gl_shader::translator::TranslatedStage;
use gl_shader::types::GType;

pub use gl_shader::linker::GsDrawMode as GeometryDraw;

use crate::prerast::{extra, finish, vertex_cache_passes, ExtraBinding, ExtraType, PassModule, StageRef, VertexAttrib};
use crate::{BindingMap, ShaderError, Stage};

/// The primitives a geometry shader reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GeometryIn {
    Points,
    Lines,
    LinesAdjacency,
    Triangles,
    TrianglesAdjacency,
}

/// The primitives a geometry shader writes (as strips of emitted vertices).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GeometryOut {
    Points,
    LineStrip,
    TriangleStrip,
}

/// What a geometry shader declares.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GeometryFacts {
    pub input: GeometryIn,
    pub output: GeometryOut,
    pub max_vertices: u32,
    pub invocations: u32,
    /// Vertex streams the shader emits to (1 without `EmitStreamVertex`).
    pub streams: u32,
    pub writes_layer: bool,
    pub writes_viewport: bool,
}

/// Sizes the engine needs to allocate and fill the buffers of the passes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GeometryLayout {
    pub facts: GeometryFacts,
    /// Words of a vertex cache record, and of an output vertex record.
    pub cache_stride: u32,
    pub record_stride: u32,
    /// Indices a geometry invocation writes (its output primitives as lists).
    pub indices_per_invocation: u32,
}

pub struct GeometryInput<'a> {
    pub vs: StageRef<'a>,
    pub gs: StageRef<'a>,
    /// The descriptor placement of each stage (`flip_y` is for the stage the draw reads, the geometry stage).
    pub vs_map: &'a BindingMap,
    pub gs_map: &'a BindingMap,
    pub attribs: &'a [VertexAttrib],
    /// Vertex buffer slots (the highest slot of `attribs` + 1).
    pub slots: u32,
    /// The WebGPU group of the extra bindings.
    pub extra_group: u32,
}

pub struct GeometryModules {
    /// The vertex cache pass for each [`crate::IndexKind`], in [`crate::IndexKind::ALL`] order.
    pub cache: Vec<PassModule>,
    pub layout: GeometryLayout,
}

impl GeometryModules {
    pub fn cache_for(&self, index: crate::IndexKind) -> &PassModule {
        &self.cache[crate::IndexKind::ALL.iter().position(|&k| k == index).unwrap_or(0)]
    }
}

pub(crate) fn facts_of(gs: &TranslatedStage) -> Result<GeometryFacts, ShaderError> {
    let gi = gs.geometry.as_ref().ok_or_else(|| ShaderError::new("not a geometry shader"))?;
    Ok(GeometryFacts {
        input: match gi.input {
            GsInput::Points => GeometryIn::Points,
            GsInput::Lines => GeometryIn::Lines,
            GsInput::LinesAdjacency => GeometryIn::LinesAdjacency,
            GsInput::Triangles => GeometryIn::Triangles,
            GsInput::TrianglesAdjacency => GeometryIn::TrianglesAdjacency,
        },
        output: match gi.output {
            GsOutput::Points => GeometryOut::Points,
            GsOutput::LineStrip => GeometryOut::LineStrip,
            GsOutput::TriangleStrip => GeometryOut::TriangleStrip,
        },
        max_vertices: gi.max_vertices.max(0) as u32,
        invocations: gi.invocations.max(1) as u32,
        streams: gi.streams.unwrap_or(1).clamp(1, 4) as u32,
        writes_layer: gs.builtin_outputs.contains("gl_Layer"),
        writes_viewport: gs.builtin_outputs.contains("gl_ViewportIndex"),
    })
}

/// What the geometry shader of `gs` declares.
pub fn geometry_facts(gs: &StageRef) -> Result<GeometryFacts, ShaderError> {
    facts_of(&gs.translate(Stage::Geometry)?)
}

/// Indices per invocation of a geometry shader of `facts` (a strip of `n` vertices makes `n - 2` triangles).
pub fn indices_per_invocation(facts: &GeometryFacts) -> u32 {
    match facts.output {
        GeometryOut::TriangleStrip => facts.max_vertices.saturating_sub(2) * 3,
        GeometryOut::LineStrip => facts.max_vertices.saturating_sub(1) * 2,
        GeometryOut::Points => facts.max_vertices,
    }
}

/// The record of an emitted vertex: the layout of a vertex shader's cached record (see
/// `gl_shader::pulling::vertex_record_stride`), the primitive id, layer, viewport and primitive shading rate words after it.
pub(crate) fn record_layout(gs: &TranslatedStage) -> GsRecordLayout {
    let mut word = i64::from(VERTEX_RECORD_HEADER);
    let mut leaves = Vec::new();
    for o in &gs.outputs {
        let o = o.borrow();
        for (i, l) in io_leaves(&o.ty, &o.accessor).into_iter().enumerate() {
            let n = if let GType::Vector(_, n) = &l.ty { i64::from(*n) } else { 1 };
            leaves.push(GsRecordLeaf { name: o.name.clone(), leaf: i as i64, acc: l.acc, ty: l.ty, word });
            word += n;
        }
    }
    let (prim_word, layer_word, viewport_word, rate_word) = (word, word + 1, word + 2, word + 3);
    GsRecordLayout {
        stride: word + 4,
        leaves,
        prim_word,
        rate_word,
        layer_word,
        viewport_word,
        clip_word: if gs.builtin_outputs.contains("gl_ClipDistance") { 5 } else { -1 },
        cull_word: if gs.builtin_outputs.contains("gl_CullDistance") { 13 } else { -1 },
        psize_word: if gs.builtin_outputs.contains("gl_PointSize") { 4 } else { -1 },
    }
}

/// The vertex cache passes and the sizes of a pipeline with a geometry shader.
pub fn geometry_modules(input: &GeometryInput) -> Result<GeometryModules, ShaderError> {
    let vs = input.vs.translate(Stage::Vertex)?;
    let gs = input.gs.translate(Stage::Geometry)?;
    let facts = facts_of(&gs)?;
    let cache = vertex_cache_layout(&vs, &gs, false);
    let cache_stride = cache.stride as u32;
    let caches = vertex_cache_passes(&vs, &cache.items, cache_stride, input.vs_map, input.attribs, input.slots, input.extra_group)?;
    let record = record_layout(&gs);
    Ok(GeometryModules {
        cache: caches,
        layout: GeometryLayout { facts, cache_stride, record_stride: record.stride as u32, indices_per_invocation: indices_per_invocation(&facts) },
    })
}

/// The geometry pass for draws of `draw` primitives. `provoking_first`: the first vertex of a primitive provokes its flat
/// attributes (Vulkan's default); the pass lists the vertices of an emitted primitive in the order the draw's flat
/// interpolation takes them from.
pub fn geometry_pass(input: &GeometryInput, draw: GeometryDraw, provoking_first: bool) -> Result<PassModule, ShaderError> {
    let vs = input.vs.translate(Stage::Vertex)?;
    let gs = input.gs.translate(Stage::Geometry)?;
    let facts = facts_of(&gs)?;
    let cache = vertex_cache_layout(&vs, &gs, false);
    let options = GsOptions {
        draw_mode: draw,
        cache,
        record: record_layout(&gs),
        indices_per_invocation: i64::from(indices_per_invocation(&facts)),
        valid_word: None,
        streams: Some(i64::from(facts.streams)),
        provoking_first,
        reverse_winding: false,
    };
    geometry_pass_module(&gs, &options, input.gs_map, input.extra_group)
}

/// The compute pass of the geometry shader `gs` for `options`.
pub(crate) fn geometry_pass_module(gs: &TranslatedStage, options: &GsOptions, gs_map: &BindingMap, extra_group: u32) -> Result<PassModule, ShaderError> {
    let bindings = GsBindings { params: i64::from(extra::GS_PARAMS), cache: i64::from(extra::GS_CACHE), out: i64::from(extra::GS_OUT), idx: i64::from(extra::GS_IDX) };
    let entry = geometry_entry_with(gs, options, &bindings, i64::from(extra_group), true).map_err(|e| ShaderError::new(format!("geometry pass: {e:?}")))?;
    let extras = vec![
        ExtraBinding { binding: extra::GS_PARAMS, ty: ExtraType::Uniform },
        ExtraBinding { binding: extra::GS_CACHE, ty: ExtraType::ReadOnlyStorage },
        ExtraBinding { binding: extra::GS_OUT, ty: ExtraType::Storage },
        ExtraBinding { binding: extra::GS_IDX, ty: ExtraType::Storage },
    ];
    finish(gs, Stage::Geometry, gs_map, &entry, false, extras)
}

/// The input primitives `count` vertices of a draw in `draw` mode make.
pub fn input_primitives(draw: GeometryDraw, count: u32) -> u32 {
    use GeometryDraw as D;
    match draw {
        D::Points => count,
        D::Lines => count / 2,
        D::LineStrip => count.saturating_sub(1),
        D::LineLoop => count,
        D::LinesAdjacency => count / 4,
        D::LineStripAdjacency => count.saturating_sub(3),
        D::Triangles => count / 3,
        D::TriangleStrip | D::TriangleFan => count.saturating_sub(2),
        D::TrianglesAdjacency => count / 6,
        D::TriangleStripAdjacency => {
            if count < 6 {
                0
            } else {
                (count - 4) / 2
            }
        }
    }
}

/// The values of the geometry parameters of one draw.
#[derive(Clone, Copy, Debug)]
pub struct GeometryParams {
    /// Vertices of the draw per instance (the records of the vertex cache per instance).
    pub count: u32,
    /// Input primitives per instance.
    pub prims: u32,
    pub instances: u32,
    pub layout: GeometryLayout,
}

impl GeometryParams {
    /// Invocations in all.
    pub fn total(&self) -> u64 {
        u64::from(self.prims) * u64::from(self.layout.facts.invocations) * u64::from(self.instances)
    }

    /// Output vertex records, with the one that draws nothing at the end.
    pub fn records(&self) -> u64 {
        self.total() * u64::from(self.layout.facts.max_vertices) + 1
    }

    /// Index list entries of stream 0 (the primitives the draw rasterizes).
    pub fn indices(&self) -> u64 {
        self.total() * u64::from(self.layout.indices_per_invocation)
    }

    /// Word offset in the index buffer of the list of vertex stream `stream` (1 to 3): as many entries per invocation as
    /// stream 0's (the shader's output primitive), each list at a 256-byte boundary after the one before it. Stream 0's
    /// list starts the buffer.
    pub fn stream_base(&self, stream: u32) -> u64 {
        if stream == 0 {
            return 0;
        }
        let align = |v: u64| v.div_ceil(64) * 64;
        let mut base = align(self.indices());
        for _ in 1..stream.min(self.layout.facts.streams) {
            base += align(self.indices());
        }
        base
    }

    /// Words of the whole index buffer: stream 0's list, then the lists of the other streams.
    pub fn index_words(&self) -> u64 {
        if self.layout.facts.streams > 1 {
            self.stream_base(self.layout.facts.streams - 1) + self.indices()
        } else {
            self.indices()
        }
    }
}

/// The uniform buffer contents the geometry pass reads (`_WGsParams`).
pub fn geometry_uniform(p: &GeometryParams) -> Vec<u8> {
    let total = p.total() as u32;
    let dead = p.records() as u32 - 1;
    let base = |stream: u32| if stream < p.layout.facts.streams { p.stream_base(stream) as u32 } else { 0 };
    let words: [u32; 12] = [p.count, p.prims, p.instances, total, dead, base(1), base(2), base(3), total, 0, 0, 0];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The passes that count what a geometry shader emitted to a vertex stream and capture it (see
/// [`geometry_feedback_modules`]).
pub struct GeometryFeedback {
    /// Vertices of a primitive of the stream, and index list entries per invocation.
    pub per: u32,
    pub ipi: u32,
    /// The single-invocation pass that counts the primitives of every invocation and sums them (bindings: the parameters,
    /// the stream's index list, the prefix buffer, the GPU vertex counter).
    pub prefix: PassModule,
    /// The pass writing the captured outputs of every primitive to the transform feedback buffers (bindings: the
    /// parameters, the index list, the records, the prefix buffer, then a buffer at 4 + its number for each one the stream
    /// captures to); `None` for a stream that captures nothing.
    pub capture: Option<PassModule>,
    /// The buffers (by number) the stream captures to.
    pub buffers: Vec<u32>,
    /// The buffers the capture pass binds: one for each WebGPU buffer (a buffer that shares one has the first of them
    /// bound for it, see the `alias` of [`geometry_feedback_modules`]).
    pub primaries: Vec<u32>,
}

/// Header words of the prefix buffer before the per-invocation sums (see `gs_xfb_modules`).
pub const FEEDBACK_HEADER: u64 = 8;

/// The passes of vertex stream `stream` of a geometry shader: the stream's primitives are what the shader emitted to it
/// (every stream has the output primitive of the shader).
///
/// `alias` gives for each transform feedback buffer the first one bound to the same WebGPU buffer (empty: none share).
pub fn geometry_feedback_modules(input: &GeometryInput, stream: u32, alias: &[u32]) -> Result<GeometryFeedback, ShaderError> {
    let gs = input.gs.translate(Stage::Geometry)?;
    let facts = facts_of(&gs)?;
    let record = record_layout(&gs);
    // (Every vertex stream has the output primitive of the shader.)
    let (per, ipi) = (
        match facts.output {
            GeometryOut::TriangleStrip => 3,
            GeometryOut::LineStrip => 2,
            GeometryOut::Points => 1,
        },
        indices_per_invocation(&facts),
    );
    let decl = gs.xfb_decl.clone();
    let strides: Vec<i64> = decl.as_ref().map(|d| d.strides.clone()).unwrap_or_default();
    let items: Vec<GsXfbItem> = decl
        .iter()
        .flat_map(|d| d.items.iter())
        .filter(|it| it.stream.unwrap_or(0) == i64::from(stream))
        .map(|it| GsXfbItem { buffer: it.buffer.max(0), offset: it.offset.max(0), acc: it.acc.clone(), ty: it.ty.clone() })
        .collect();
    let al = |b: u32| alias.get(b as usize).copied().unwrap_or(b);
    let alias_i: Vec<i64> = (0..strides.len() as u32).map(|b| i64::from(al(b))).collect();
    let (prefix, capture) = gs_xfb_modules(&record, i64::from(per), i64::from(ipi), &items, &strides, i64::from(stream), &alias_i);
    let mut buffers: Vec<u32> = Vec::new();
    let mut primaries: Vec<u32> = Vec::new();
    for it in &items {
        if !buffers.contains(&(it.buffer as u32)) {
            buffers.push(it.buffer as u32);
        }
        if !primaries.contains(&al(it.buffer as u32)) {
            primaries.push(al(it.buffer as u32));
        }
    }
    let uniform = ExtraBinding { binding: 0, ty: ExtraType::Uniform };
    let ro = |binding| ExtraBinding { binding, ty: ExtraType::ReadOnlyStorage };
    let rw = |binding| ExtraBinding { binding, ty: ExtraType::Storage };
    let prefix = PassModule { wgsl: prefix, entry_point: "main".to_string(), extras: vec![uniform, ro(1), rw(2), rw(3)] };
    let capture = (!items.is_empty()).then(|| {
        let mut extras = vec![uniform, ro(1), ro(2), ro(3)];
        extras.extend(primaries.iter().map(|&b| rw(4 + b)));
        PassModule { wgsl: capture, entry_point: "main".to_string(), extras }
    });
    Ok(GeometryFeedback { per, ipi, prefix, capture, buffers, primaries })
}
