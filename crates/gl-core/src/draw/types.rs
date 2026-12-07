//! Types shared by the draw path (port of `src/gl/draw/types.ts`, `DrawOpts` of `src/gl/draw/draw.ts` and
//! `GpuIndirect` / `PatchWrite` of `src/gl/indirect.ts`). Defined first so that the draw spine and the emulation
//! modules (restart, rewrite, indirect patches, geometry, tessellation, transform feedback capture ...) agree on them.
//!
//! GL objects are referenced by name (programs, buffers); GPU objects by `gpu` handles. Everything here is `Send`.

use std::sync::{Arc, Mutex};

use crate::types::GLenum;

/// The index data of an indexed draw (TS `opts.indices: number | ArrayBufferView | null`).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Indices {
    /// Non-indexed draw, or an indexed draw at offset 0 of the element buffer.
    #[default]
    None,
    /// Byte offset into the bound element array buffer.
    Offset(u64),
    /// Index bytes in client memory (compatibility / ES client arrays: copied by the API layer), or index data the
    /// engine generated itself (restart resolution, rewrites: u32 indices; with `edge_mask`, the masks follow).
    Client(Arc<[u8]>),
}

impl Indices {
    /// The element-buffer byte offset (0 for client data).
    /// The indices `bytes` further on.
    pub fn advanced(&self, bytes: usize) -> Indices {
        match self {
            Indices::None => Indices::Offset(bytes as u64),
            Indices::Offset(o) => Indices::Offset(o + bytes as u64),
            Indices::Client(b) => Indices::Client(b[bytes.min(b.len())..].into()),
        }
    }

    pub fn offset(&self) -> u64 {
        match self {
            Indices::Offset(o) => *o,
            _ => 0,
        }
    }

    /// Whether the indices are in client memory (TS `typeof opts.indices === 'object' && opts.indices`).
    pub fn is_client(&self) -> bool {
        matches!(self, Indices::Client(_))
    }
}

/// Options of a draw command (TS `DrawOpts`). Cloned freely (emulations re-issue draws with changed options).
#[derive(Clone, Debug)]
pub struct DrawOpts {
    /// glDrawArrays `first` (0 for element draws).
    pub first: i64,
    pub count: i64,
    /// Instance count (1 for non-instanced draws).
    pub instances: i64,
    pub base_instance: u32,
    pub base_vertex: i32,
    /// GL_UNSIGNED_BYTE / SHORT / INT for element draws; `None` for array draws.
    pub index_type: Option<GLenum>,
    pub indices: Indices,
    /// gl_DrawID (multi-draws).
    pub draw_id: u32,
    /// A command in a buffer whose contents exist only on the GPU (glDraw*Indirect).
    pub indirect: Option<Arc<GpuIndirect>>,
    /// Internal: indices were rewritten by primitive restart resolution (no restart semantics left).
    pub restart_resolved: bool,
    /// Internal: transform feedback capture and primitive queries were already handled for this draw.
    pub skip_accounting: bool,
    /// Internal (compatibility polygons in polygon mode LINE / POINT): `indices` (u32) holds after the `count`
    /// indices one mask per triangle of the edges / vertices to draw.
    pub edge_mask: bool,
    /// Internal (decomposed quads / polygons): consecutive triangles forming one primitive (gl_PrimitiveID).
    pub prim_divisor: Option<u32>,
    /// Internal (decomposed quads / polygons, u32 client or masked-list indices with `edge_mask`): the mask word of each
    /// triangle also holds its GL primitive (gl_PrimitiveID) from bit `gl_shader::pulling::PRIM_WORD_SHIFT` on
    /// (`PullConfig::prim_words`): polygons split by primitive restart, whose triangles no divisor numbers.
    pub prim_words: bool,
}

impl Default for DrawOpts {
    fn default() -> Self {
        DrawOpts {
            first: 0,
            count: 0,
            instances: 1,
            base_instance: 0,
            base_vertex: 0,
            index_type: None,
            indices: Indices::None,
            draw_id: 0,
            indirect: None,
            restart_resolved: false,
            skip_accounting: false,
            edge_mask: false,
            prim_divisor: None,
            prim_words: false,
        }
    }
}

impl DrawOpts {
    /// An array draw.
    pub fn arrays(first: i64, count: i64, instances: i64) -> Self {
        DrawOpts { first, count, instances, ..Default::default() }
    }

    /// An element draw.
    pub fn elements(count: i64, index_type: GLenum, indices: Indices, instances: i64) -> Self {
        DrawOpts { count, instances, index_type: Some(index_type), indices, ..Default::default() }
    }

    /// The index size in bytes (0 for array draws).
    pub fn index_size(&self) -> u32 {
        index_size(self.index_type)
    }
}

/// Bytes per index of a GL index type (0: none / invalid).
pub fn index_size(t: Option<GLenum>) -> u32 {
    match t {
        Some(crate::enums::GL_UNSIGNED_BYTE) => 1,
        Some(crate::enums::GL_UNSIGNED_SHORT) => 2,
        Some(crate::enums::GL_UNSIGNED_INT) => 4,
        _ => 0,
    }
}

/// An indirect draw command in a buffer the CPU cannot read (TS `GpuIndirect`).
#[derive(Debug)]
pub struct GpuIndirect {
    /// The GL buffer name holding the command, and its GPU buffer (captured when the draw is issued).
    pub buffer: u32,
    pub gpu: gpu::BufferId,
    /// Byte offset of the command.
    pub offset: u64,
    /// glMulti*IndirectCount: the command is skipped unless `draw_index` < the draw count stored here (GPU):
    /// (GL buffer name, its GPU buffer, byte offset).
    pub count: Option<(u32, gpu::BufferId, u64)>,
    pub draw_index: Option<u32>,
    /// Per-draw mutable state (the TS sets these fields on the object during the draw).
    pub state: Mutex<GpuIndirectState>,
}

/// TS `GpuIndirect.bound` / `.counts`.
#[derive(Debug, Default)]
pub struct GpuIndirectState {
    /// CPU bounds of the command's vertex count and instance count for emulation buffers (set once per draw): the
    /// GPU clamps the command to them.
    pub bound: Option<(u32, u32)>,
    /// The command read back (n, instances) for query accounting, started at a point of the draw where flushing is
    /// safe (a readback of the command's words).
    pub counts: Option<gpu::Readback>,
}

impl GpuIndirect {
    pub fn new(buffer: u32, gpu: gpu::BufferId, offset: u64) -> Self {
        GpuIndirect { buffer, gpu, offset, count: None, draw_index: None, state: Mutex::new(GpuIndirectState::default()) }
    }

    /// The CPU bounds set for this draw.
    pub fn bound(&self) -> Option<(u32, u32)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).bound
    }

    pub fn set_bound(&self, b: (u32, u32)) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).bound = Some(b);
    }
}

/// An indirect draw command written by the GPU, as drawn: index size (0: arrays) (TS `IndCtx`).
#[derive(Clone, Debug)]
pub struct IndCtx {
    pub ind: Arc<GpuIndirect>,
    pub isz: u32,
}

/// One value an indirect patch writes: word `word` of destination `dst` (0: the upload arena, 1..: extra buffers)
/// (TS `PatchWrite`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PatchWrite {
    pub dst: u32,
    pub word: u32,
    /// WGSL u32 expression over n, inst, first, fi, bv (i32), bi, ioff (byte offset of the first index).
    pub expr: String,
}

/// The programs providing each stage of a draw / dispatch (TS `ActiveStages`): program names (the linked layout
/// is read from the share group under its lock). A stage comes from the current program, or from the bound
/// program pipeline's stage program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActiveStages {
    pub vs: Option<u32>,
    pub tcs: Option<u32>,
    pub tes: Option<u32>,
    pub gs: Option<u32>,
    pub fs: Option<u32>,
    pub cs: Option<u32>,
}

impl ActiveStages {
    /// The distinct programs of the graphics stages (vs, tcs, tes, gs, fs order).
    pub fn graphics_programs(&self) -> Progs {
        let mut v = Progs::default();
        for p in [self.vs, self.tcs, self.tes, self.gs, self.fs].into_iter().flatten() {
            v.push(p);
        }
        v
    }

    /// The distinct programs of all the stages (vs, tcs, tes, gs, fs, cs order).
    pub fn all_programs(&self) -> Progs {
        let mut v = self.graphics_programs();
        if let Some(cs) = self.cs {
            v.push(cs);
        }
        v
    }
}

/// The distinct programs of a draw or dispatch (at most six stages: no allocation).
#[derive(Clone, Copy, Debug, Default)]
pub struct Progs {
    len: usize,
    names: [u32; 6],
}

impl Progs {
    /// Adds `p` unless it is there.
    pub fn push(&mut self, p: u32) {
        if !self.contains(&p) {
            self.names[self.len] = p;
            self.len += 1;
        }
    }
}

impl std::ops::Deref for Progs {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.names[..self.len]
    }
}

impl IntoIterator for Progs {
    type Item = u32;
    type IntoIter = std::iter::Take<std::array::IntoIter<u32, 6>>;
    fn into_iter(self) -> Self::IntoIter {
        self.names.into_iter().take(self.len)
    }
}

/// Default bounds of GPU-written commands for emulation buffers when no buffer bounds them (TS util.ts).
pub const INDIRECT_DEFAULT_VERTICES: u32 = 1 << 16;
pub const INDIRECT_DEFAULT_INSTANCES: u32 = 1 << 10;

/// Compatibility profile GL_QUADS, GL_QUAD_STRIP, GL_POLYGON (TS `LEGACY_MODES`), and GL_TRIANGLE_LIST_SUN
/// (converted to triangles before the draw, `legacy_ff.rs`).
pub const LEGACY_MODES: [GLenum; 4] = [0x0007, 0x0008, 0x0009, 0x81D7];

/// The adjacency primitive modes (TS `ADJACENCY_MODES`).
pub const ADJACENCY_MODES: [GLenum; 4] = [
    crate::enums::GL_LINES_ADJACENCY,
    crate::enums::GL_LINE_STRIP_ADJACENCY,
    crate::enums::GL_TRIANGLES_ADJACENCY,
    crate::enums::GL_TRIANGLE_STRIP_ADJACENCY,
];

/// The low `n` bits set (n up to 32: sample masks of 32-sample pixels).
pub fn low_bits(n: u32) -> u32 {
    if n >= 32 {
        u32::MAX
    } else {
        (1u32 << n) - 1
    }
}

// -- types added by the draw spine (TS `types.ts`: VertexSlot, PullPlan; `ColorTarget` / `DepthTarget` / `FBTargets`
// are `framebuffers::{ColorTarget, DepthTarget, DrawTargets}`) ----------------------------------------------

/// The scalar kind of a color attachment or fragment output (TS `'float' | 'sint' | 'uint'`).
pub use gl_shader::linker::InputKind as ColorKind;

/// A vertex buffer slot of a draw (TS `VertexSlot`).
#[derive(Clone, Debug)]
pub struct VertexSlot {
    pub buffer: gpu::BufferId,
    /// Byte offset the slot is bound at.
    pub offset: u64,
    pub layout: gpu::VertexBufferLayout,
    /// For range validation.
    pub stride: u64,
    pub max_attrib_end: u64,
    pub step_instance: bool,
    /// The size of the GPU buffer.
    pub size: u64,
    /// The vertex array binding all of the slot's attributes read (a draw template moves the slot with its offset);
    /// `None`: attributes of several bindings, or no binding.
    pub binding: Option<u32>,
    /// The slot holds the current values of disabled attributes (uploaded per draw).
    pub constants: bool,
}

/// A vertex pulling plan (TS `PullPlan`): the pull configuration, its uniform record in the arena and the buffers
/// the pulling vertex stage reads.
#[derive(Clone, Debug)]
pub struct PullPlan {
    pub cfg: gl_shader::pulling::PullConfig,
    pub key: String,
    pub vertex_count: i64,
    /// Arena offset of the pull uniform.
    pub uniform_offset: u64,
    pub slots: Vec<gpu::BufferId>,
    pub index: Option<gpu::BufferId>,
    /// Destination buffers for capture bindings (default: transform feedback bindings).
    pub capture_buffers: Option<Vec<Option<gpu::BufferId>>>,
    /// Vertex record cache read by a draw whose vertex shader ran in a side-effect pass.
    pub cache_buffer: Option<gpu::BufferId>,
    /// Indirect draw with commands written by the GPU: the buffer and the offset in it of the draw arguments computed on the GPU.
    pub indirect_args: Option<(gpu::BufferId, u64)>,
    /// ... and the indirect dispatch arguments of a capture pass over the pulled vertices.
    pub dispatch_args: Option<gpu::BufferId>,
    /// The uniform record's parameters, kept by the plain draw path so that a draw plan can write the record of each
    /// draw after the first (only `first`, `count`, the offsets and the vertex count differ between them).
    pub params: Option<gl_shader::pulling::PullUniformParams>,
}

/// What a pass clears when it begins (TS `ClearOps` of `beginPass`).
#[derive(Clone, Debug, Default)]
pub struct PassClears {
    /// Draw buffer index and clear value.
    pub color: Vec<(usize, [f64; 4])>,
    pub depth: Option<f32>,
    pub stencil: Option<u32>,
}
