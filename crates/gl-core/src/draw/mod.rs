//! The draw path: validation, pipelines, bind groups, passes and the emulations (port of `src/gl/draw/`, see each
//! file's header). Phase 4 builds it in waves; `types.rs` holds the types every part shares.
//!
//! Files (TS file -> Rust file):
//!   draw/variants.ts      -> `variants.rs`      module variants of per-fragment emulation
//!   draw/stages.ts        -> `stages.rs`        active stages, draw header, sampler states, uniform slots, dummy resources
//!   draw/varyings.ts      -> `varyings.rs`      inter-stage variables of a draw
//!   draw/util.ts          -> `util.rs`          helpers
//!   draw/pipeline.ts      -> `pipeline.rs`      dynamic state, polygon offset, blend constants, render pipelines
//!   draw/pass.ts          -> `pass.rs`          render passes, occlusion query slots
//!   draw/vertex-input.ts  -> `vertex_input.rs`  vertex buffers, current attributes, vertex pulling plans
//!   draw/bindings.ts      -> `bindings.rs`      bind groups of the stages
//!   draw/images.ts        -> `images.rs`        image units, buffer-backed images, feedback loop snapshots
//!   draw/draw.ts          -> `draw.rs`, `draw_body.rs`   the draw routine
//!   draw/commands.ts      -> `commands.rs`      the glDraw* / glMultiDraw* entry points
//!   draw/compute.ts       -> `compute.rs`       glDispatchCompute*
//!   draw/restart.ts, restart.ts -> `restart.rs` primitive restart, index expansion (CPU parts)
//!   context-draw.ts fields -> [`DrawState`] (`ctx.draw`)
//!
//! Emulations (ported from the TS files of the same names): `rewrite.rs`, `redirect.rs`, `layered.rs`,
//! `ms_emulation.rs`, `early_tests.rs`, `geometry*.rs`, `tessellation*.rs`, `indirect_patch.rs`, `vertex_records.rs`,
//! `../indirect.rs`, `../xfb/capture.rs`, `../queries/statistics.rs`.
//!
//! # Entry points for the compatibility layer (phase 5)
//!
//! * [`Context::draw`]: the core routine every `glDraw*` uses. Client index data goes through
//!   [`Indices::Client`]; client vertex arrays through the VAO's client bindings (`VaoBinding::client`), which
//!   `vertex_input` uploads.
//! * Internal programs: [`Context::create_internal_program`] links a program from GLSL sources into the reserved
//!   name range ([`INTERNAL_PROGRAM_BASE`] and above, invisible to the application), and
//!   [`Context::with_internal_program`] draws with it, restoring the current program afterwards.
//! * Hooks the TS subclasses override are in `hooks.rs` (and the vertex array / query / transform feedback state
//!   the vxq wave provides in `vxq_hooks.rs`); phase 5 edits only those files to plug in.

// (Hooks, helpers and state the emulation waves and phase 5 use are not all called from the spine itself.)
#![allow(dead_code)]

pub(crate) mod bias_probe;
pub mod bindings;
pub mod commands;
pub mod compute;
pub mod draw;
pub mod draw_body;
pub mod early_tests;
pub mod emu_util;
pub mod geometry;
pub mod geometry_render;
pub mod geometry_xfb;
pub mod hooks;
pub mod images;
pub mod indirect_patch;
pub mod internal;
pub mod internal_link;
pub mod layered;
pub mod lookup;
pub mod ms_emulation;
pub mod pass;
pub mod pipeline;
pub(crate) mod polygon_groups;
pub mod redirect;
pub mod redirect_fetch;
pub(crate) mod logic_op_batch;
pub(crate) mod split_stencil;
pub(crate) mod tiles;
pub mod restart;
pub mod rewrite;
pub mod stages;
pub mod targets;
pub mod tessellation;
pub mod tessellation_draw;
pub mod tessellation_xfb;
pub mod types;
pub mod util;
pub mod varyings;
pub mod variants;
pub mod vertex_input;

/// What `Context::varyings_spill` and a draw's varyings depend on besides the vertex and fragment layouts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SpillKey {
    clip_slots: i64,
    sample_shading: bool,
    flat_legacy_colors: bool,
    es: bool,
    clip_emulated: bool,
    inter_stage_variables: u64,
    /// A pulled draw (its varyings may be spilled): what of its pull configuration and the state the varyings
    /// depend on (see `Context::pull_vary_key`).
    pull: Option<PullVaryKey>,
}

/// The part of a pulled draw that `Context::varying_extras` reads (with the pull configuration).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PullVaryKey {
    output: gl_shader::pulling::PullOutput,
    polygon: gl_shader::pulling::PullPolygon,
    prim_divided: bool,
    polygon_smooth: bool,
    fill_rect: bool,
    /// `cache` or attributes: the coverage varying is possible.
    pulls: bool,
    point_coord_replace: u32,
    line_coord: bool,
    point_smooth: bool,
    ms_coverage: bool,
    polygon_slope: bool,
    polygon_facing: bool,
}
pub mod vertex_records;
pub mod vxq_hooks;
#[cfg(test)]
mod bench_tests;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use gl_shader::linker::{EarlyMarker, EarlyStencil, FbFetchOptions, ModuleOptions};
use gl_shader::pulling::FaceFilter;
use gpu::{
    BindGroupId, BindGroupLayoutRef, BufferId, ComputePipelineRef, Lru, ModuleRef, ObjectCache, PipelineLayoutRef,
    RenderPipelineId, RenderPipelineRef, SamplerId, SharedAdapter, TextureFormat, TextureId, TextureViewId,
};

use crate::types::GLenum;
use crate::Context;

pub use internal::INTERNAL_PROGRAM_BASE;
pub use types::*;
pub use vxq_hooks::{CurrentAttrib, CurrentKind, VaoAttrib, VaoBinding, VaoSnapshot};

/// Limit of the per-context render pipeline cache (TS `renderPipelineCache`).
pub const RENDER_PIPELINE_CACHE: usize = 512;
/// Limit of the per-context compute pipeline cache.
pub const COMPUTE_PIPELINE_CACHE: usize = 256;
/// Limit of the per-context bind group cache.
pub const BIND_GROUP_CACHE: usize = 2048;
/// Occlusion queries per query set (TS `createQuerySet({ type: 'occlusion', count: 4096 })`).
pub const OCCLUSION_SLOTS: u32 = 4096;
/// Render passes the stream records before the next application draw submits (see [`Context::draw`]).
pub const ENCODED_PASS_LIMIT: u32 = gpu::ENCODED_PASS_LIMIT;

/// The device-wide object cache of `adapter`: one per adapter, shared by every context created over it. A process
/// registry maps the adapter (by identity) to a weak reference of its cache, so that the cache lives as long as
/// some context uses it (the leases it hands out keep the adapter alive meanwhile).
pub fn object_cache_for(adapter: &SharedAdapter) -> Arc<ObjectCache> {
    type Registry = Mutex<Vec<(usize, Weak<ObjectCache>)>>;
    static REGISTRY: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
    let key = Arc::as_ptr(adapter) as *const () as usize;
    let mut reg = REGISTRY.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    reg.retain(|(_, w)| w.strong_count() > 0);
    if let Some(c) = reg.iter().find(|(k, _)| *k == key).and_then(|(_, w)| w.upgrade()) {
        return c;
    }
    let c = Arc::new(ObjectCache::new());
    reg.push((key, Arc::downgrade(&c)));
    c
}

/// A cached slot of a program's default uniform block in the upload arena (TS `uniformSlotCache` value).
#[derive(Clone, Debug)]
pub struct UniformSlot {
    pub version: u64,
    pub header: [i32; stages::HEADER_WORDS],
    pub epoch: u64,
    pub offset: u64,
    /// A per-draw record (see [`stages::DefaultSlot`]): `offset` is its window, which is the one of this id, and this is
    /// its index.
    pub record: Option<(u64, u32)>,
}

/// State of the render pass being recorded (TS `PassInfo`): what the draw set in the pass so far, to skip
/// redundant commands, and what the pass renders to.
#[derive(Clone, Debug, Default)]
pub struct PassInfo {
    pub key: String,
    pub framebuffer: u32,
    pub width: u32,
    pub height: u32,
    pub color_formats: Vec<Option<TextureFormat>>,
    pub depth_format: Option<TextureFormat>,
    pub samples: u32,
    pub has_depth: bool,
    pub has_stencil: bool,
    pub draws: u32,
    /// The viewport as `f64::to_bits` of x, y, width, height, near and far (`None`: not set in the pass).
    pub viewport: Option<[u64; 6]>,
    /// The scissor rectangle (`None`: not set in the pass).
    pub scissor: Option<[u32; 4]>,
    /// The blend constant as `f64::to_bits` (`None`: not set in the pass).
    pub blend_constant: Option<[u64; 4]>,
    pub stencil_ref: i32,
    pub pipeline: Option<RenderPipelineId>,
    pub bind_groups: [Option<BindGroupId>; 4],
    /// The dynamic offsets set with each bind group.
    pub bind_offsets: [Vec<u32>; 4],
    /// Per vertex buffer slot: the buffer and offset set in the pass (`None`: not set).
    pub vertex_buffers: Vec<Option<(BufferId, u64)>>,
    /// The index buffer, its format and offset set in the pass (`None`: not set).
    pub index_buffer: Option<(BufferId, gpu::IndexFormat, u64)>,
    /// The occlusion query slot being counted into (-1: none).
    pub occlusion_slot: i64,
    pub occlusion_set: bool,
    /// Textures attached to the pass (feedback loop detection).
    pub attachment_textures: gpu::FxHashSet<TextureId>,
    /// `CommandStream::pass_command_count` after the last command this module recorded in the pass.
    pub stream_cmds: u64,
    /// The stream's pass serial when the pass began (a cached state of an earlier pass is stale).
    pub serial: u64,
}

/// A framebuffer fetch snapshot view (TS `fetchState.views` value).
#[derive(Clone, Copy, Debug)]
pub struct FetchView {
    pub view: TextureViewId,
    pub sample_type: gpu::SampleType,
    pub samples: u32,
    pub layered: bool,
}

/// Framebuffer fetch of the current draw (TS `fetchState`, set by `redirect.rs`).
#[derive(Clone, Debug)]
pub struct FetchState {
    pub desc: FbFetchOptions,
    /// By binding index: draw buffer, 8 depth, 9 stencil.
    pub views: HashMap<i64, FetchView>,
    pub discard: bool,
    /// The depth is read from the depth attachment itself, bound read-only in the draw's pass (the draw writes no depth
    /// or stencil): no snapshot, and the pass goes on (see `fetch_once`).
    pub read_only_depth: bool,
}

/// The early fragment tests emulation state of the current draw (TS `earlyTestsState`, set by `early_tests.rs`).
#[derive(Clone, Debug, Default)]
pub struct EarlyTestsState {
    pub depth: Option<String>,
    pub stencil: Option<EarlyStencil>,
    pub depth_view: Option<TextureViewId>,
    pub stencil_view: Option<TextureViewId>,
    pub marker: Option<EarlyMarker>,
    pub marker_view: Option<TextureViewId>,
}

/// Compatibility profile rasterization of the current draw (TS `legacyRaster`, set by the compatibility layer around
/// draws): face filtering of polygons drawn as lines / points, line coordinates (stipple / smoothing), point
/// smoothing and fragment-module options.
#[derive(Clone, Default)]
pub struct LegacyRaster {
    pub face_filter: Option<FaceFilter>,
    pub line_coord: bool,
    pub line_smooth: bool,
    pub point_smooth: bool,
    pub polygon_smooth: bool,
    /// Adds the fragment-module options (stipple patterns, coverage ...) (TS `fs`); `fs_key` names them.
    pub fs: Option<Arc<dyn Fn(&mut ModuleOptions) + Send + Sync>>,
    pub fs_key: String,
}

impl std::fmt::Debug for LegacyRaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LegacyRaster").field("face_filter", &self.face_filter).field("fs_key", &self.fs_key).finish()
    }
}

/// `gsFilter`: the layer / viewport a layered draw keeps (TS; -1: all).
#[derive(Clone, Copy, Debug)]
pub struct GsFilter {
    pub layer: i32,
    pub viewport: i32,
}

/// The draws of one glMultiDraw* command, made with nothing changing between them (no GL command runs inside the
/// call): the first draw that qualifies leaves its plan here for the following ones (see `draw_body::DrawPlan`).
#[derive(Default)]
pub(crate) struct BatchState {
    /// A multi-draw command is making its draws.
    pub(crate) active: bool,
    pub(crate) plan: Option<Box<draw_body::DrawPlan>>,
    /// Draws made from a plan so far (for the tests).
    pub(crate) replays: u64,
}

/// The draw-time state of a context (the fields of TS `GLContextDraw` and the draw-related fields of its base
/// classes that are not GL state proper). GL state is in `ctx.state`.
pub struct DrawState {
    /// The device-wide cache of modules, layouts and pipelines (see [`object_cache_for`]).
    pub(crate) cache: Arc<ObjectCache>,
    // -- per-context caches (TS `renderPipelineCache` ... `bglCache`)
    pub(crate) render_pipelines: Lru<pipeline::RenderPipelineKey, RenderPipelineRef>,
    pub(crate) compute_pipelines: Lru<String, ComputePipelineRef>,
    pub(crate) bind_groups: Lru<String, BindGroupId>,
    pub(crate) bgls: gpu::FxHashMap<String, BindGroupLayoutRef>,
    pub(crate) pipeline_layouts: gpu::FxHashMap<String, PipelineLayoutRef>,
    /// Buffers for the cache keys that every draw builds and looks up (they are copied only when a cache misses): taken
    /// while a draw builds its keys, put back after, so their capacity lives on between draws.
    pub(crate) key_scratch: String,
    pub(crate) bind_group_key_scratch: String,
    /// Bindings of draws that are made, emptied (see `Context::recycle_bindings`).
    pub(crate) bindings_pool: Vec<bindings::StageBindings>,
    /// The textures attached to the framebuffer a draw targets (see `draw_plain`), kept for their capacity.
    pub(crate) attached_scratch: gpu::FxHashSet<TextureId>,
    pub(crate) samplers: gpu::FxHashMap<bindings::SamplerKey, SamplerId>,
    /// The framebuffer whose status `draw_plain` has just found complete (`fb_targets_sample` does not check it again).
    pub(crate) fb_status_checked: Option<u32>,
    /// The GL command being executed cannot change framebuffer completeness (`Context::begin_gl_command_with`):
    /// `fb_status_cache` may be used and filled.
    pub(crate) fb_status_safe: bool,
    /// `(framebuffer, ShareGroup::fb_epoch, status)` of the last status computed in a safe command.
    pub(crate) fb_status_cache: Option<(u32, u64, crate::types::GLenum)>,
    /// The draws of the multi-draw command being made (see [`BatchState`]).
    pub(crate) batch: BatchState,
    /// A prepared plain draw that can be replayed by consecutive draw commands while no GL state command ran.
    ///
    /// The API boundary clears this before a non-draw command. Keeping this separate from `batch` lets
    /// ordinary consecutive `glDraw*` calls share the same preparation work as a multi-draw command.
    pub(crate) single_plan: Option<Box<draw_body::DrawPlan>>,
    /// Moved by every GL command that is not a draw, a default-uniform setter or a bind (see
    /// `Context::begin_gl_command_full`): the draw templates are keyed with it.
    pub(crate) state_gen: u64,
    /// Draw templates are made and replayed: the context is driven by the GL API dispatcher, which classifies every
    /// command (`Context::enable_draw_templates`; contexts called directly have none).
    pub(crate) templates_enabled: bool,
    /// Moved by every present (swap) of the default framebuffer: part of the key of a template that draws into it.
    pub(crate) default_fb_epoch: u64,
    /// Draw templates: prepared plain draws keyed by the state generation and the bindings they
    /// read (see `draw_body::template_key`), replayed by later draws with the same key.
    /// (The map gives a slot of `template_plans`: a replay takes the plan out of its slot and puts it back, one
    /// lookup per draw.)
    pub(crate) templates: draw_body::TemplateMap,
    /// The plans of `templates` by slot (`None`: in use by a replay, or retired).
    pub(crate) template_plans: Vec<Option<Box<draw_body::DrawPlan>>>,
    /// Moved when `templates` is cleared or swept: a replay in progress does not put its plan back into a slot reused
    /// since.
    pub(crate) template_epoch: u64,
    /// By slot of `template_plans`: the `template_sweep` the template was last captured or replayed in.
    pub(crate) template_used: Vec<u64>,
    /// Counts the sweeps of a full `templates` (`draw_body::template_sweep`).
    pub(crate) template_sweep: u64,
    /// The size of `templates` that makes a sweep (twice what the last sweep kept, within the table's bounds).
    pub(crate) template_cap: usize,
    /// The key of the draw command in progress (scratch).
    pub(crate) template_key: Vec<u32>,
    /// What `template_key` needs of each program, for the state generations `template_programs_gen` (see
    /// `draw_body::TemplateProgram`).
    pub(crate) template_programs: gpu::FxHashMap<u32, draw_body::TemplateProgram>,
    pub(crate) template_programs_gen: [u32; 4],
    /// A command other than a key-neutral one ran since `template_key` was last built (see
    /// `Context::begin_gl_command_keyed`).
    pub(crate) key_dirty: bool,
    /// What the last `template_key` was built for (generations, program, framebuffer, mode, index type, default
    /// framebuffer epoch, vertex array, draw nesting depth) and its result.
    pub(crate) key_memo: Option<([u32; 13], bool)>,
    /// The template slot the last key was found in or captured into, with the `template_epoch` of then.
    pub(crate) key_slot: Option<(u32, u64)>,
    /// The current draw reuses the last key (set by `template_key_cached`).
    pub(crate) key_reused: bool,
    /// The draw in progress found no template for `template_key`: the plan it prepares becomes one.
    pub(crate) template_pending: bool,
    /// How the key of the template the draw in progress found missing was built.
    pub(crate) template_pending_mode: draw_body::KeyMode,
    /// `TWILIGHT_TEMPLATE_CHECK`: the template a draw would have replayed, compared with the plan it prepares.
    pub(crate) template_check: Option<Box<draw_body::DrawPlan>>,
    /// A command changed `Context::state` since the fingerprint below was taken (see `State::fingerprint`).
    pub(crate) state_dirty: bool,
    /// The fingerprint of `Context::state` and its hash: part of a draw template's key.
    pub(crate) state_fp: std::sync::Arc<[u32]>,
    pub(crate) state_fp_hash: u64,
    /// The fingerprints taken, by hash: a state seen again takes the copy its templates hold (they compare it by
    /// pointer first).
    pub(crate) state_fp_seen: gpu::FxHashMap<u64, std::sync::Arc<[u32]>>,
    /// The texture parameter values this context numbered (see `Context::texture_params_changed`).
    pub(crate) param_ids: gpu::FxHashMap<[u32; 35], u32>,
    /// True only within an API draw/default-uniform command; direct core calls never reuse independent plans.
    pub(crate) single_plan_allowed: bool,
    /// Build a plan only after consecutive eligible draws; alternating bind/draw calls pay no capture cost.
    pub(crate) single_plan_ready: bool,
    /// A default-uniform setter ran since the independent plan was captured or last refreshed. Other commands
    /// invalidate the plan at the API boundary, so unchanged draws need no share-table version lookup.
    pub(crate) single_plan_uniforms_dirty: bool,
    /// Every intervening update was a validated scalar `glUniform4f` write to ordinary default-uniform data, so the
    /// replay can skip sampler / subroutine synchronization while uploading the new block snapshot.
    pub(crate) single_plan_uniforms_simple: bool,
    pub(crate) dummy_buffers: HashMap<u64, BufferId>,
    pub(crate) dummy_textures: HashMap<String, TextureId>,
    pub(crate) dummy_views: HashMap<String, TextureViewId>,
    pub(crate) dummy_storage_views: HashMap<String, Option<TextureViewId>>,
    pub(crate) empty_fs: Option<ModuleRef>,
    pub(crate) lock64_buffer: Option<BufferId>,
    pub(crate) non_sparse: Option<BufferId>,
    /// Cached arena slots of the default uniform blocks by program name.
    pub(crate) uniform_slots: gpu::FxHashMap<u32, UniformSlot>,
    /// The window of per-draw default block records being filled (see [`stages::DefaultSlot`]), and how many were begun.
    pub(crate) record_window: Option<stages::RecordWindow>,
    pub(crate) record_windows: u64,
    /// Draws may take per-draw records of their default blocks (`TWILIGHT_DRAW_RECORDS`, see [`stages::DefaultSlot`]).
    pub(crate) draw_records: bool,
    /// Increments at every submit: arena offsets of an earlier epoch are stale.
    pub(crate) arena_epoch: u64,
    /// The render pass being recorded (boxed: `with_pass` moves it out and back for every draw).
    pub(crate) pass: Option<Box<PassInfo>>,
    /// Render passes encoded since the last submit (TS `encodedPasses`).
    pub(crate) encoded_passes: u32,
    /// The share group's lock is held by the draw path: the arena must not be flushed (a submit locks it too).
    pub(crate) share_locked: bool,
    /// Nesting depth of `draw` (draws made by draws: per sample, per view, per default buffer ...).
    pub(crate) draw_depth: u32,
    /// `Context::draws_to_float_color_with` of the draw being prepared (the framebuffer it was found for): the fixed-function
    /// state asks for it several times per draw. Cleared where a draw begins and ends.
    pub(crate) float_color_memo: std::cell::Cell<Option<(u32, bool)>>,
    /// During a template replay's uniform refresh: the template's answer of `draws_to_float_color` (draw framebuffer,
    /// value).
    pub(crate) replay_float_color: Option<(u32, bool)>,
    /// Nesting of `Context::draw` calls (a draw hook draws through `draw` again).
    pub(crate) api_depth: u32,
    /// The draw in progress staged transient data (a temporary buffer or arena space the commands it records read):
    /// submitting before it records them would release the buffers and reset the arena under it.
    pub(crate) transient_live: bool,
    /// [`Context::draw`] made room in the arena for the draw in progress (see `ARENA_DRAW_RESERVE`): the draw's own uploads
    /// (a pulled draw's record, the slots) are in the arena from then on, and a submit before the draw records them would
    /// leave them, and the patches that fill them, behind.
    pub(crate) room_made: bool,
    // -- occlusion queries (see pass.rs)
    pub(crate) occlusion_set: Option<gpu::QuerySetId>,
    pub(crate) occlusion_slots: u32,
    /// Query name and slot of each occlusion slot begun since the last resolve.
    pub(crate) occlusion_pending: Vec<(u32, u32)>,
    pub(crate) occlusion_resolve: Option<pass::OcclusionResolve>,
    /// The buffer of the last resolve, idle after its readback copy was submitted: the next resolve reuses it (an application that
    /// polls occlusion queries submits many times a frame, and creating a GPU buffer each time costs more than the submission).
    pub(crate) occlusion_buffer: Option<gpu::BufferId>,
    // -- transient state of the draw being made (set by the emulations)
    /// Primitive mode of the draw being executed (polygon offset applies to its polygons).
    pub offset_draw_mode: GLenum,
    /// The primitive mode whose polygon offset applies when it is not `offset_draw_mode`'s: quads / quad strips / polygons
    /// rewritten on the GPU into the line / point lists of their polygon mode (`rewrite::draw_rewritten`).
    pub(crate) offset_prim_mode: Option<GLenum>,
    /// The fragment shader of the draw being prepared writes gl_SampleMask.
    pub draw_fs_sample_mask: bool,
    /// The location of the flat polygon slope varying (`VaryingExtras::polygon_slope`) of the draw whose pipeline is being
    /// made without a fragment shader (read by `render_pipeline` for its polygon offset stage; `None` otherwise).
    pub po_slope_location: Option<u32>,
    /// The triangles of a geometry / tessellation stage are being drawn as lines / points (`polygon_groups`) by a pulled
    /// vertex stage that passes each triangle's depth slope (`PullConfig::polygon_slope`): the polygon offset's slope part
    /// applies to them (`polygon_offset_emulated`).
    pub(crate) output_polygon_slope: bool,
    /// The draw runs without the program's fragment shader (depth / stencil only).
    pub suppress_fragment: bool,
    pub suppress_occlusion: bool,
    /// The vertex stage's default block binding is visible to the fragment stage too (its module reads it there: one
    /// dynamic offset for both stages of a program), while the vertex bindings of a draw are made.
    pub default_for_fragment: bool,
    pub in_stencil_split: bool,
    pub in_logic_op: bool,
    pub in_interlock: bool,
    pub in_primitive_order: bool,
    pub fill_rect_draw: bool,
    /// Emulated multisampling: the sample of the pass being drawn, and the GL sample count.
    pub ms_sample: Option<u32>,
    pub ms_sample_count: u32,
    /// A draw on a natively multisampled framebuffer run per sample on stand-ins of its attachments (GL_MULTISAMPLE
    /// disabled on the default framebuffer, an inexact polygon offset; `ms_emulation::begin_stand_ins`):
    /// `fb_targets_sample` and `fb_ms_emu` of that framebuffer give the stand-ins' sample layers.
    pub(crate) ms_stand_ins: Option<ms_emulation::MsStandIns>,
    /// Stand-in textures of finished per-sample draws kept for the next one (`ms_emulation::StandInPool`).
    pub(crate) stand_in_pool: Vec<ms_emulation::PooledStandIn>,
    /// Alias group copies written through image units by the draw being prepared, and the GPU levels written
    /// (group identity, levels) (TS `pendingAliasWrites` / `pendingAliasLevels`).
    pub(crate) alias_writes: Vec<crate::textures::alias::AliasMember>,
    pub(crate) alias_levels: Vec<(usize, std::collections::BTreeSet<u32>)>,
    /// Default framebuffer draw buffers naming several buffers: the buffer set being drawn (`eachDefaultBuffer`).
    pub default_split: Option<u32>,
    /// OVR_multiview: the view being drawn.
    pub mv_view: Option<u32>,
    /// A layer override of layered clears / draws.
    pub layer_override: Option<u32>,
    pub gs_filter: Option<GsFilter>,
    pub fetch_state: Option<FetchState>,
    pub early_tests_state: Option<EarlyTestsState>,
    pub early_marker_pass: bool,
    pub legacy_raster: Option<LegacyRaster>,
    pub bindless_pass_index: Option<u32>,
    pub bindless_passes: u32,
    pub stencil_export_bit: Option<i32>,
    pub logic_op_coverage: Option<i64>,
    /// Exact GL_SAMPLES_PASSED: the color location of the count target the draw writes 1 to (`queries/exact_samples.rs`).
    pub sample_count_output: Option<i64>,
    /// Exact GL_SAMPLES_PASSED drawing in color groups to make room for the count target (`queries/exact_samples.rs`).
    pub count_group_pass: bool,
    /// The color location of the second output of a dual-source blend redirected to a composite (see `Redirect::DualSource`).
    pub(crate) dual_second: Option<i64>,
    /// Render targets substituted for the draw framebuffer (logic op, early tests).
    pub logic_op_redirect: Option<crate::framebuffers::DrawTargets>,
    pub early_tests_redirect: Option<crate::framebuffers::DrawTargets>,
    /// Vertex record buffer read by fragment shaders with spilled varyings (the 'spill' binding).
    pub spill_source: Option<BufferId>,
    /// Geometry shader / tessellation emulation resources bound to the current draw's stages (set by `geometry.rs`
    /// / `tessellation.rs`).
    pub gs_res: Option<bindings::GsResources>,
    pub ts_res: Option<bindings::TsResources>,
    /// Copies of packed atomic counters back to their buffers, recorded after the compute pass.
    pub(crate) atomic_unpack: Vec<gpu::Command>,
    /// Stand-ins for the texel buffers of buffer-backed images without a valid texture (per stage and binding).
    pub(crate) image_scratch: HashMap<String, BufferId>,
    /// The content version each buffer texture's 2D mirror was last refreshed from (texture name).
    pub(crate) buffer_mirror_versions: HashMap<u32, u64>,
    /// The GPU indirect draw being encoded: program uniform slots get its base vertex / base instance.
    pub gpu_header: Option<IndCtx>,
    /// Patches of GPU indirect draws not yet encoded (see `Context::queue_indirect_patch`).
    pub(crate) gpu_patches: Vec<indirect_patch::PendingPatch>,
    pub(crate) encoding_patches: bool,
    /// The group of patch records of the open render pass the next patch joins, and the records the next group takes.
    pub(crate) patch_group: Option<indirect_patch::PatchGroup>,
    pub(crate) patch_group_cap: usize,
    /// The buffer the indirect draw arguments of the submission are sliced from.
    pub(crate) args_chunk: Option<indirect_patch::ArgsChunk>,
    /// The text keys of the pull configurations drawn lately (see `Context::pull_key`).
    pub(crate) pull_keys: Vec<(gl_shader::pulling::PullConfig, String)>,
    /// A scratch element array buffer (a name of the share group's buffer table) standing in for the vertex array's
    /// while a rewritten index list is drawn (`rewrite.rs`).
    pub(crate) element_override: Option<u32>,
    /// Transform feedback capture of the current draw, deferred to its vertex record pass.
    pub deferred_xfb: Option<crate::xfb::capture::DeferredXfb>,
    /// GPU-computed values queries read back after the next submit (see `emu_util.rs`).
    pub(crate) query_reads: emu_util::QueryReads,
    /// Passthrough vertex modules of geometry shader output by key (TS `passthroughModules`).
    pub(crate) passthrough_modules: HashMap<String, ModuleRef>,
    /// Draw framebuffer overrides used by internal draws (compat layer): the program drawn with while an internal
    /// program is current.
    pub(crate) internal_depth: u32,
    /// Unit tests: a vertex array snapshot `Context::vao_snapshot` returns instead of the bound vertex array.
    #[cfg(test)]
    pub vao_stub: Option<VaoSnapshot>,
    /// Core profile: drawing without a vertex array object bound is allowed (TS `options.defaultVertexArray`).
    pub allow_default_vao: bool,
    /// Buffer-backed image mirrors by (texture name, region key) (see `images.rs`).
    pub(crate) image_mirrors: HashMap<(u32, String), images::ImageMirror>,
    /// The buffer, size and program object of each pool of a program's buffer-backed images (see `image_pools`).
    pub(crate) image_pools: HashMap<(u32, u8), images::ImagePool>,
    /// The workgroups the dispatch being made asks for (`None`: an indirect one).
    pub(crate) dispatch_workgroups: Option<u64>,
    /// The buffer that tells a dispatch of a workgroup larger than the device's where it starts and how many there are.
    pub(crate) in_pooled_draw: bool,
    /// The (current program, current pipeline) for which the top-level draw of this API command series found no pooled storage
    /// blocks and no misaligned bindings (`Context::draw_needs_pools`); dropped by every command that may change the draw plan.
    pub(crate) pool_free: Option<(u32, u32)>,
    /// GL_COLOR_LOGIC_OP: per draw shape, whether capturing primitive bounds paid (`logic_op_batch::LogicOpHistory`).
    pub(crate) logic_op_history: logic_op_batch::LogicOpHistory,
    /// The part of the target a pass draws to (`tiles.rs`), and the targets of that part.
    pub(crate) tile: Option<tiles::Tile>,
    pub(crate) tile_redirect: Option<crate::framebuffers::DrawTargets>,
    pub(crate) in_split_stencil: bool,
    pub(crate) split_marks: u32,
    /// The fragment shader writes a mark to this color location, and nothing else to the color targets.
    pub(crate) mark_output: Option<i64>,
    pub(crate) virtual_base: Option<BufferId>,
    /// Where the transform feedback bindings of the draw start in stores larger than a storage binding.
    pub(crate) xfb_windows: Vec<u64>,
    /// An outer draw owns image synchronization across its emulated stage passes.
    pub(crate) buffered_images_active: bool,
    /// Copies of textures sampled while attached to the draw framebuffer, by source texture (see `images.rs`).
    pub(crate) feedback_copy_cache: HashMap<TextureId, (TextureId, u64)>,
    pub(crate) feedback_copy_allocations: u64,
    /// Feedback copies of the draw being made: source texture name -> copy.
    pub(crate) feedback_copies: Option<HashMap<u32, TextureId>>,
    /// Texture views of the context's textures keyed by (texture, descriptor) for textures it does not own.
    pub(crate) view_cache: gpu::FxHashMap<(TextureId, gpu::TextureViewDesc), TextureViewId>,
    /// Stand-in attachments of framebuffers without attachments (by size and samples) and of differently sized
    /// attachments (see `framebuffers/targets.rs`).
    pub(crate) no_attachment_targets: HashMap<String, (TextureId, TextureViewId)>,
    pub(crate) attachment_proxies: HashMap<String, (TextureId, TextureViewId)>,
    /// Temporaries and pipelines of the redirected draws (`redirect.rs`, `early_tests.rs`).
    pub(crate) redirect: redirect::RedirectState,
}

impl DrawState {
    pub(crate) fn new(adapter: &SharedAdapter) -> Self {
        DrawState {
            cache: object_cache_for(adapter),
            render_pipelines: Lru::new(RENDER_PIPELINE_CACHE),
            compute_pipelines: Lru::new(COMPUTE_PIPELINE_CACHE),
            bind_groups: Lru::new(BIND_GROUP_CACHE),
            bgls: Default::default(),
            pipeline_layouts: Default::default(),
            key_scratch: String::new(),
            bind_group_key_scratch: String::new(),
            attached_scratch: Default::default(),
            bindings_pool: Vec::new(),
            samplers: Default::default(),
            fb_status_checked: None,
            fb_status_safe: false,
            fb_status_cache: None,
            batch: BatchState::default(),
            single_plan: None,
            state_gen: 0,
            templates_enabled: false,
            default_fb_epoch: 0,
            templates: Default::default(),
            template_plans: Vec::new(),
            template_epoch: 0,
            template_used: Vec::new(),
            template_sweep: 0,
            template_cap: 0,
            template_key: Vec::new(),
            template_programs: Default::default(),
            template_programs_gen: [u32::MAX; 4],
            key_dirty: true,
            key_memo: None,
            key_slot: None,
            key_reused: false,
            template_pending: false,
            template_pending_mode: Default::default(),
            template_check: None,
            state_dirty: true,
            state_fp: std::sync::Arc::from(Vec::new()),
            state_fp_hash: 0,
            state_fp_seen: Default::default(),
            param_ids: Default::default(),
            single_plan_allowed: false,
            single_plan_ready: false,
            single_plan_uniforms_dirty: false,
            single_plan_uniforms_simple: false,
            dummy_buffers: HashMap::new(),
            dummy_textures: HashMap::new(),
            dummy_views: HashMap::new(),
            dummy_storage_views: HashMap::new(),
            empty_fs: None,
            lock64_buffer: None,
            non_sparse: None,
            uniform_slots: Default::default(),
            record_window: None,
            record_windows: 0,
            draw_records: stages::draw_records_on(),
            arena_epoch: 0,
            pass: None,
            encoded_passes: 0,
            share_locked: false,
            draw_depth: 0,
            float_color_memo: std::cell::Cell::new(None),
            replay_float_color: None,
            api_depth: 0,
            transient_live: false,
            room_made: false,
            occlusion_set: None,
            occlusion_slots: 0,
            occlusion_pending: Vec::new(),
            occlusion_resolve: None,
            occlusion_buffer: None,
            offset_draw_mode: 0,
            offset_prim_mode: None,
            draw_fs_sample_mask: false,
            po_slope_location: None,
            output_polygon_slope: false,
            suppress_fragment: false,
            suppress_occlusion: false,
            default_for_fragment: false,
            in_stencil_split: false,
            in_logic_op: false,
            in_interlock: false,
            in_primitive_order: false,
            fill_rect_draw: false,
            ms_sample: None,
            ms_sample_count: 1,
            ms_stand_ins: None,
            stand_in_pool: Vec::new(),
            default_split: None,
            alias_writes: Vec::new(),
            alias_levels: Vec::new(),
            mv_view: None,
            layer_override: None,
            gs_filter: None,
            fetch_state: None,
            early_tests_state: None,
            early_marker_pass: false,
            legacy_raster: None,
            bindless_pass_index: None,
            bindless_passes: 1,
            stencil_export_bit: None,
            logic_op_coverage: None,
            sample_count_output: None,
            count_group_pass: false,
            dual_second: None,
            logic_op_redirect: None,
            early_tests_redirect: None,
            spill_source: None,
            gs_res: None,
            ts_res: None,
            atomic_unpack: Vec::new(),
            image_scratch: HashMap::new(),
            buffer_mirror_versions: HashMap::new(),
            gpu_header: None,
            gpu_patches: Vec::new(),
            encoding_patches: false,
            patch_group: None,
            patch_group_cap: 0,
            args_chunk: None,
            pull_keys: Vec::new(),
            element_override: None,
            deferred_xfb: None,
            internal_depth: 0,
            query_reads: Default::default(),
            passthrough_modules: HashMap::new(),
            #[cfg(test)]
            vao_stub: None,
            allow_default_vao: false,
            image_mirrors: HashMap::new(),
            image_pools: HashMap::new(),
            dispatch_workgroups: None,
            in_pooled_draw: false,
            pool_free: None,
            logic_op_history: Default::default(),
            tile: None,
            tile_redirect: None,
            in_split_stencil: false,
            split_marks: 0,
            mark_output: None,
            virtual_base: None,
            xfb_windows: Vec::new(),
            buffered_images_active: false,
            feedback_copy_cache: HashMap::new(),
            feedback_copy_allocations: 0,
            feedback_copies: None,
            view_cache: Default::default(),
            no_attachment_targets: HashMap::new(),
            attachment_proxies: HashMap::new(),
            redirect: Default::default(),
        }
    }
}

impl std::fmt::Debug for DrawState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DrawState(..)")
    }
}

/// Called by [`Context::submit`] before the stream is flushed: resolves the occlusion queries recorded in this
/// submission and encodes pending indirect patches (TS `GLContextDraw.flush`).
pub(crate) fn before_submit(ctx: &mut Context) {
    ctx.resolve_occlusion_queries();
    ctx.resolve_timer_queries();
    ctx.encode_pending_patches();
}

/// Called by [`Context::submit`] after the stream was flushed: arena offsets of the old epoch are stale.
pub(crate) fn after_submit(ctx: &mut Context) {
    ctx.start_occlusion_readback();
    ctx.start_timer_readback();
    ctx.start_query_reads();
    ctx.draw.arena_epoch += 1;
    ctx.draw.pass = None;
    ctx.draw.encoded_passes = 0;
}

/// Releases the GPU objects the draw state owns (called when the context is destroyed).
pub(crate) fn on_context_drop(ctx: &mut Context) {
    use gpu::Resource;
    let d = &mut ctx.draw;
    let mut retire = Vec::new();
    retire.extend(d.samplers.drain().map(|(_, s)| Resource::Sampler(s)));
    retire.extend(d.dummy_buffers.drain().map(|(_, b)| Resource::Buffer(b)));
    retire.extend(d.dummy_views.drain().map(|(_, v)| Resource::TextureView(v)));
    retire.extend(d.dummy_textures.drain().map(|(_, t)| Resource::Texture(t)));
    retire.extend(d.dummy_storage_views.drain().filter_map(|(_, v)| v).map(Resource::TextureView));
    retire.extend(d.bind_groups.drain().into_iter().map(Resource::BindGroup));
    retire.extend(d.lock64_buffer.take().map(Resource::Buffer));
    retire.extend(d.image_scratch.drain().map(|(_, b)| Resource::Buffer(b)));
    retire.extend(d.image_pools.drain().map(|(_, b)| Resource::Buffer(b.buffer)));
    retire.extend(d.non_sparse.take().map(Resource::Buffer));
    retire.extend(d.occlusion_set.take().map(Resource::QuerySet));
    retire.extend(d.occlusion_buffer.take().map(Resource::Buffer));
    retire.extend(d.no_attachment_targets.drain().flat_map(|(_, (t, v))| [Resource::TextureView(v), Resource::Texture(t)]));
    retire.extend(d.attachment_proxies.drain().flat_map(|(_, (t, v))| [Resource::TextureView(v), Resource::Texture(t)]));
    retire.extend(d.stand_in_pool.drain(..).flat_map(|p| p.resources()));
    retire.extend(d.feedback_copy_cache.drain().map(|(_, (t, _))| Resource::Texture(t)));
    retire.extend(d.view_cache.drain().map(|(_, v)| Resource::TextureView(v)));
    retire.extend(d.image_mirrors.drain().flat_map(|(_, m)| (0..8).filter_map(move |c| m.part(c))).map(Resource::Buffer));
    d.passthrough_modules.clear();
    d.render_pipelines.drain();
    d.compute_pipelines.drain();
    d.bgls.clear();
    d.pipeline_layouts.clear();
    d.empty_fs = None;
    ctx.stream.set_default_occlusion_set(None);
    for r in retire {
        ctx.stream.release_after_submit(r);
    }
    redirect::RedirectState::release(ctx);
}
