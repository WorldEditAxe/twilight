//! Draw calls: the plain draw path (second half of `drawBody`): validation, vertex pulling, indices, vertex
//! inputs, modules, bind groups, pipeline and the draw commands. Port of `src/gl/draw/draw.ts`.
//!
//! Locking: everything that touches gl-shader values (varyings, stage modules, bindings) happens in one section
//! under the share group's lock ([`Context::prepare_draw_state`]); the section never submits (the arena is
//! reserved before it), and it returns only plain data.

use std::collections::{BTreeSet, HashSet};
use std::rc::Rc;

use gl_shader::linker::geometry::vertex_record_spill_words;
use gl_shader::linker::stage_module::vertex_side_effects;
use gl_shader::linker::{fit_key, match_varyings, spilled_varyings, ModuleOptions, ProgramLayout, VaryingAssignment};
use gl_shader::pulling::{pull_topology, pulled_vertex_count, write_pull_uniform, PullTopology, PULL_UNIFORM_BYTES};
use gl_shader::translator::ShaderStage;
use gpu::{BindGroupId, BufferId, Command, IndexFormat, PrimitiveTopology, RenderPipelineRef, TextureId};

use super::types::{ActiveStages, DrawOpts, IndCtx, PullPlan};
use super::util::{color_targets_of, ds_stencil, frag_output_kinds};
use super::vertex_input::VertexInputs;
use crate::enums::*;
use crate::framebuffers::DrawTargets;
use crate::mappings::{is_triangle_mode, topology_of, DrawMode};
use crate::state::fragment_ops::StencilFace;
use crate::types::GLenum;
use crate::xfb::capture::DeferredXfb;
use crate::{Context, GlError, GlResult};

/// The indices of a draw (TS locals of `drawBody`).
struct IndexPlan {
    format: Option<IndexFormat>,
    buffer: Option<BufferId>,
    offset: u64,
    first_index: u32,
    draw_count: i64,
    topology: PrimitiveTopology,
    use_indexed: bool,
    base_vertex: i32,
    first_vertex: i64,
}

/// The stage modules and bindings built under the share lock.
struct Staged {
    vs_mod: crate::programs::stage_module::StageModuleRef,
    fs_mod: Option<crate::programs::stage_module::StageModuleRef>,
    vb: super::bindings::StageBindings,
    fb_bindings: super::bindings::StageBindings,
    color_targets: BTreeSet<i64>,
    written: HashSet<u32>,
    /// The vertex stage reads none of the header words a draw's own parameters set (base vertex, base instance, draw id).
    header_free: bool,
    /// Which of those words the vertex stage reads (bit 0 base vertex, bit 1 base instance, bit 2 draw id).
    header_words: u8,
    header: [i32; super::stages::HEADER_WORDS],
    records: u32,
    rec: Option<u32>,
}

/// Everything the draw commands need.
#[derive(Clone)]
struct Prepared {
    pipeline: RenderPipelineRef,
    vs_group: BindGroupId,
    vs_offsets: Vec<u32>,
    /// Which of the vertex group's dynamic offsets are the default block's slot and the pull uniform's, which of the
    /// fragment group's the default block's (the others are offsets of buffer ranges).
    vs_default_at: Option<usize>,
    vs_pull_at: Option<usize>,
    fs_group: BindGroupId,
    fs_offsets: Vec<u32>,
    fs_default_at: Option<usize>,
    /// The uniform blocks of buffer ranges of each stage (a draw template binds them at the offsets of now).
    vs_ranges: Vec<super::bindings::RangeBinding>,
    fs_ranges: Vec<super::bindings::RangeBinding>,
    /// A binding a draw template cannot replay.
    no_template: bool,
    /// Hashes of the resources of the two groups (`TWILIGHT_TEMPLATE_CHECK` compares them: a group of the cache may
    /// have been made again under another id).
    vs_res: u64,
    fs_res: u64,
    written: HashSet<u32>,
    header_free: bool,
    header_words: u8,
    header: [i32; super::stages::HEADER_WORDS],
    /// The vertex stage's default block binding is an array of per-draw records of this stride, and the draws of this
    /// state may be drawn from them (one instance: see `stages::DefaultSlot`); 0: never.
    records: u32,
    /// The draw's record in the window bound at the default block's offset (its first instance); `None`: a block of its own.
    rec: Option<u32>,
}

impl Prepared {
    /// Binds the vertex stage's default block (and the fragment stage's of the same program) at `slot`.
    fn set_default_slot(&mut self, slot: super::stages::DefaultSlot, fs_same: bool) {
        if let Some(i) = self.vs_default_at {
            self.vs_offsets[i] = slot.offset as u32;
        }
        if let (Some(i), true) = (self.fs_default_at, fs_same) {
            self.fs_offsets[i] = slot.offset as u32;
        }
        self.rec = slot.rec;
    }
}

/// CPU snapshot of one program's default block for a run of preserved scalar-uniform updates. It lets the following
/// draw upload the latest contents without reacquiring the share-group mutex.
#[derive(Default, Clone)]
struct UniformShadow {
    program: u32,
    version: u64,
    data: Vec<u8>,
}

/// What the draws after the first of a multi-draw command repeat of the first: the plain draws of one command differ in
/// first / count / indices / base vertex / draw id / base instance only, and with a vertex stage that reads none of
/// the last three, nothing the draw state is made of (targets, vertex inputs, uniform slot, bindings, pipeline) depends
/// on them. A vertex stage that does read them (gl_BaseVertex / gl_BaseInstance / gl_DrawID: a multi-draw of vertex-pulled
/// meshes) is planned too, but each draw then has a slot of its own in the default block (the header with its own
/// values), as has the draw of a vertex-pulled command (its uniform record): [`Context::plan_draw_slots`] makes them,
/// and rebinds the shader groups at their offsets. Valid while the arena
/// epoch is the one it was made in (a submit releases the slots).
#[derive(Clone)]
pub(crate) struct DrawPlan {
    /// Template replays: the sampler state records of the vertex and fragment programs, every byte (computed by the
    /// first replay). The template key holds the units' textures and samplers, and a change of their parameters or
    /// images moves the generation, so they stay what the records were computed from.
    sampler_bytes: [Option<std::sync::Arc<[(usize, [u8; 4])]>>; 2],
    /// The vertex array slot each attribute of `vertex_sources` reads (computed by the first replay).
    vertex_src: Vec<usize>,
    epoch: u64,
    mode_enum: GLenum,
    mode: DrawMode,
    index_type: Option<GLenum>,
    polygon: GLenum,
    framebuffer: u32,
    vao_bound: u32,
    current_program: u32,
    current_pipeline: u32,
    vs_prog: u32,
    fs_prog: Option<u32>,
    header: [i32; super::stages::HEADER_WORDS],
    program_versions: [(u64, u64, u64); 2],
    /// Pass serial and command count after this plan last established all render state and drew successfully.
    /// Any intervening command or pass change requires the ordinary replay to establish that state again.
    pass_stamp: Option<(u64, u64)>,
    targets: DrawTargets,
    vao: super::VaoSnapshot,
    vin: VertexInputs,
    /// The GPU index buffer captured by a plain indexed draw, if it can be replayed without rebuilding its plan.
    /// The size is the GL-visible size and remains stable while the API scope preserves this plan.
    index_buffer: Option<(BufferId, IndexFormat, u64)>,
    uniform_shadow: [Option<UniformShadow>; 2],
    prepared: Prepared,
    written: Vec<u32>,
    /// The vertex pulling of a pulled draw: each draw of the command writes its own uniform record (and slot).
    pull: Option<PullPlan>,
    /// Vertex inputs in the upload arena (constant attributes, client arrays): valid in the arena epoch the plan was
    /// made in only (a template made of it replays in that epoch).
    arena_vin: bool,
    /// The source of each vertex input attribute in the bound vertex array (see `Context::template_vertex_sources`).
    vertex_sources: Vec<(u32, u64)>,
    /// The state fingerprint the plan was made with (the key holds its hash; a template compares it in full).
    state_fp: std::sync::Arc<[u32]>,
    /// The draws of the command are GPU-written indirect commands drawn natively: each draw has arguments of its own (and, when the
    /// vertex stage reads the header, a slot) that patches fill on the GPU.
    indirect: bool,
    /// Template replays (compatibility profile): whether the framebuffer has a float color buffer (computed by the first
    /// replay, see `DrawState::replay_float_color`).
    float_color: Option<bool>,
    /// By slot of `vin`: the slot reads a client copy of a nested draw of the compatibility layer, uploaded by each
    /// replay (see `Context::template_client_inputs`).
    client_slots: Vec<bool>,
    /// The draw's indices are client-side indices, uploaded by each replay.
    client_indices: bool,
}

fn u32_sat(v: i64) -> u32 {
    v.clamp(0, i64::from(u32::MAX)) as u32
}

impl Context {
    /// The varying assignment of the vertex and fragment stages (TS `varyingsFor` / the program's own).
    pub(crate) fn base_varyings(&self, vs_prog: u32, fs_prog: Option<u32>, vsl: &ProgramLayout, vs: &gl_shader::translator::TranslatedStage, fs: Option<&gl_shader::translator::TranslatedStage>) -> GlResult<Rc<VaryingAssignment>> {
        let Some(fs) = fs else { return Ok(Rc::default()) };
        if fs_prog == Some(vs_prog) {
            return Ok(vsl.varyings.clone());
        }
        match_varyings(vs, fs, !self.is_es(), false).map(Rc::new).map_err(|e| GlError::invalid_operation(format!("varying interface: {e}")))
    }

    /// The vertex and fragment layouts and stages of a draw (cloned `Rc`s: use and drop them under the lock).
    pub(crate) fn stage_pair(&self, t: &crate::share::ShareTables, vs_prog: u32, fs_prog: Option<u32>) -> Option<(Rc<ProgramLayout>, Option<Rc<ProgramLayout>>)> {
        let vsl: Rc<ProgramLayout> = (**t.program_opt(vs_prog)?.layout.as_ref()?).clone();
        let fsl = match fs_prog {
            Some(p) if p == vs_prog => Some(vsl.clone()),
            Some(p) => Some((**t.program_opt(p)?.layout.as_ref()?).clone()),
            None => None,
        };
        Some((vsl, fsl))
    }

    /// Whether the varyings of the draw need to be spilled (TS `preFit`): they exceed the inter-stage variables
    /// with the emulation varyings the plain path adds.
    fn varyings_spill(&self, vs_prog: u32, fs_prog: Option<u32>, clip_slots: i64) -> GlResult<bool> {
        let share = self.share_ref();
        let t = share.lock();
        let Some((vsl, fsl)) = self.stage_pair(&t, vs_prog, fs_prog) else { return Ok(false) };
        let Some(fsl) = fsl else { return Ok(false) };
        let Some(fs_stage) = fsl.stages.get(&ShaderStage::Fragment) else { return Ok(false) };
        let key = self.spill_key(fs_stage, clip_slots, None);
        let prog = fs_prog.and_then(|p| t.program_opt(p));
        if let Some(m) = prog.and_then(|p| p.spill_memo.borrow().as_ref().filter(|m| m.key == key && Rc::ptr_eq(&m.vsl, &vsl) && Rc::ptr_eq(&m.fsl, &fsl)).map(|m| m.spilled)) {
            return Ok(m);
        }
        let (Some(vs), Some(fs)) = (vsl.stages.get(&ShaderStage::Vertex), fsl.stages.get(&ShaderStage::Fragment)) else { return Ok(false) };
        let base = self.base_varyings(vs_prog, fs_prog, &vsl, vs, Some(fs))?;
        let extras = self.varying_extras(vs, Some(fs), &base, None, false);
        let fit = self.fit_draw_varyings(vs, fs, &base, &extras, clip_slots, true);
        let spilled = spilled_varyings(&fit).is_some();
        if let Some(p) = prog {
            *p.spill_memo.borrow_mut() = Some(crate::programs::Locked::new(crate::programs::SpillMemo { vsl: vsl.clone(), fsl: fsl.clone(), key, spilled }));
        }
        Ok(spilled)
    }

    /// The plain draw (TS `drawBody` after the emulation dispatch).
    pub(crate) fn draw_plain(&mut self, func: &str, mode_enum: GLenum, mode: DrawMode, opts: DrawOpts, _stages0: ActiveStages) -> GlResult<()> {
        // A nested draw of the compatibility layer from client copies: its own template.
        if self.draw.templates_enabled && self.compat.imm.draw_override.is_some() {
            if let Some(r) = self.draw_from_template_nested(mode_enum, &opts) {
                return r;
            }
        }
        if crate::planlog::on() {
            crate::planlog::full();
        }
        let on = |c: &Context, cap| c.state.enabled(cap) == Some(true);
        let count = opts.count;
        let instances = opts.instances;
        if count < 0 || instances < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative count")));
        }
        let fb = self.framebuffers.draw;
        if fb != 0 && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{func}: framebuffer incomplete")));
        }
        let stages = self.active_stages();
        let cur = self.programs.current_program;
        if cur == 0 && self.programs.current_pipeline != 0 {
            let invalid = {
                let t = self.share.lock();
                self.pipeline_execution_error(&t, self.programs.current_pipeline)
            };
            if let Some(c) = invalid {
                return Err(GlError::invalid_operation(format!("{func}: {c}")));
            }
        } else if cur != 0 {
            if let Some(c) = self.sampler_unit_conflict(&[cur]) {
                return Err(GlError::invalid_operation(format!("{func}: {c}")));
            }
        }
        let Some(vs_prog) = stages.vs else {
            // Undefined results: draw nothing.
            // (The executable in use: a failed relink keeps the last successful link's, GL 4.6 section 7.3.)
            let (no_vertex, linked) = self.share.lock().program_opt(cur).map_or((false, false), |p| (p.no_vertex_stage, p.layout.is_some()));
            if cur != 0 && no_vertex && linked {
                return Ok(());
            }
            // Desktop GL and OpenGL ES 3.1+: without a vertex shader (no program, or a pipeline without one) the
            // results are undefined, not an error (the WebGL-style ES flavour: INVALID_OPERATION).
            let webgl_style = !self.is_native_es() && (self.is_es() || self.attribs.api_gles);
            if !webgl_style && (self.programs.current_pipeline != 0 || cur == 0) {
                return Ok(());
            }
            return Err(GlError::invalid_operation(format!("{func}: no program with a vertex shader is active")));
        };
        if self.context_lost_for_draw() {
            return Ok(());
        }
        let xfb = self.xfb_draw_state();
        let tri = is_triangle_mode(mode);
        let cull_all = tri && on(self, GL_CULL_FACE) && self.state.raster.cull_face == GL_FRONT_AND_BACK;
        let discard_all = on(self, GL_RASTERIZER_DISCARD) || cull_all;
        if xfb.active && !xfb.paused && !self.draw.in_stencil_split && !opts.skip_accounting && count > 0 && instances > 0 {
            // A vertex shader with side effects that is also rasterized: captured by the vertex record pass below, so
            // that it runs once per vertex (draw() captures it anyway if the draw ends before that pass).
            let side = self.with_stage(vs_prog, ShaderStage::Vertex, vertex_side_effects).unwrap_or(false);
            if !discard_all && opts.indirect.is_none() && side {
                self.draw.deferred_xfb = Some(DeferredXfb { func: func.to_string(), mode, opts: opts.clone(), stages });
            } else {
                // The capture pass runs the vertex shader (as a compute shader): its buffer-backed image writes need
                // the mirrors and the write-back like any pass that runs a shader (the TS engine lacks this here); the
                // captured ranges keep the captured values (`xfb_keep`, taken from the positions before the capture).
                let wb = if side { self.prepare_buffered_images(&[vs_prog]) } else { None };
                let r = crate::xfb::capture::capture_transform_feedback(self, func, mode, &opts, &stages);
                if let Some(w) = wb {
                    self.finish_buffered_images(w);
                }
                if !r? {
                    return Ok(());
                }
            }
        }
        if !self.draw.in_stencil_split && !opts.skip_accounting {
            self.count_primitive_queries(mode, count, instances, opts.indirect.as_deref());
        }
        if self.conditional_render_discards() {
            return Ok(());
        }
        if discard_all {
            // Nothing is rasterized, but a vertex shader with side effects still runs for every vertex.
            return self.discarded_vertex_pass(func, &opts, vs_prog);
        }
        if opts.indirect.is_none() && (count == 0 || instances == 0) {
            return Ok(());
        }
        if cull_all {
            return Ok(());
        }
        self.draw.fb_status_checked = Some(fb).filter(|&f| f != 0);
        let targets = self.draw_render_targets();
        self.draw.fb_status_checked = None;
        let targets = targets?;
        // WebGPU has a single stencil reference / read mask / write mask; GL has one per face. When they differ, draw
        // front faces and back faces separately.
        if !self.draw.in_stencil_split && tri && on(self, GL_STENCIL_TEST) && ds_stencil(targets.depth.as_ref()) {
            let f = self.state.frag.stencil_front;
            let b = self.state.frag.stencil_back;
            // (GL 4.6 17.3.3: the references are clamped to [0, 2^s - 1], the masks use their s low bits; s = 8.)
            let differs = f.reference.clamp(0, 255) != b.reference.clamp(0, 255) || (f.value_mask & 0xff) != (b.value_mask & 0xff) || (f.write_mask & 0xff) != (b.write_mask & 0xff);
            let culling = on(self, GL_CULL_FACE);
            let back_values = StencilFace { reference: b.reference, value_mask: b.value_mask, write_mask: b.write_mask, ..f };
            if differs && !culling {
                // GL 4.6 2.1: primitives are processed in order. Drawing all the front faces then all the back faces
                // reorders overlapping ones, which matters when the draw writes anything: then one primitive at a time
                // (each is front- or back-facing, and its own draw splits into the two culled draws below). Not split
                // (one primitive, indirect or GPU-written strip indices, instanced draws reading gl_InstanceID): the
                // two culled draws of the whole draw.
                let writes_stencil = |s: &StencilFace| s.write_mask & 0xff != 0 && [s.fail, s.zfail, s.zpass].iter().any(|&op| op != GL_KEEP);
                let writes = writes_stencil(&f)
                    || writes_stencil(&b)
                    || (on(self, GL_DEPTH_TEST) && self.state.depth_mask)
                    || self.state.frag.blend.iter().any(|t| t.color_mask.iter().any(|&m| m));
                if writes {
                    let ordered = DrawOpts { skip_accounting: true, ..opts.clone() };
                    if super::redirect_fetch::draw_primitive_ordered(self, func, mode_enum, &ordered, super::redirect_fetch::Ordered::Interlock { per_sample: 0 })? {
                        return Ok(());
                    }
                }
                let saved_mode = self.state.raster.cull_face;
                self.draw.in_stencil_split = true;
                self.state.set_cap(GL_CULL_FACE, true);
                self.state.raster.cull_face = GL_BACK;
                let r1 = self.draw(func, mode_enum, opts.clone());
                self.state.raster.cull_face = GL_FRONT;
                self.state.frag.stencil_front = back_values;
                let r2 = self.draw(func, mode_enum, opts);
                self.state.frag.stencil_front = f;
                self.state.raster.cull_face = saved_mode;
                self.state.set_cap(GL_CULL_FACE, false);
                self.draw.in_stencil_split = false;
                return r1.and(r2);
            }
            if differs && culling && self.state.raster.cull_face == GL_FRONT {
                // Only back faces are drawn: use the back-face values.
                self.draw.in_stencil_split = true;
                self.state.frag.stencil_front = back_values;
                let r = self.draw(func, mode_enum, opts);
                self.state.frag.stencil_front = f;
                self.draw.in_stencil_split = false;
                return r;
            }
        }
        if super::split_stencil::applies(self, &targets) {
            return super::split_stencil::draw(self, func, mode_enum, opts);
        }
        let vao = self.vao_snapshot();
        let fs_prog = stages.fs;
        // -- varyings: packed, or spilled to vertex records when they exceed the inter-stage variables (the vertices
        // are then pulled from records written by the vertex shader run as a compute pass)
        let polygon = if tri { self.state.raster.polygon_mode } else { GL_FILL };
        let clip_slots = i64::from(self.adapter.features().has(gpu::Feature::ClipDistances) && self.with_stage(vs_prog, ShaderStage::Vertex, |s| s.builtin_outputs.contains("gl_ClipDistance")).unwrap_or(false)) * 2
            + i64::from(mode == DrawMode::Points || (tri && polygon == GL_POINT));
        let pre_spill = if fs_prog.is_some() { self.varyings_spill(vs_prog, fs_prog, clip_slots)? } else { false };
        // -- vertex pulling (emulates divisors, formats, provoking vertex, primitive id, wide lines, point sizes)
        let pull = self.plan_pull(func, mode, &opts, &vao, vs_prog, fs_prog, None, pre_spill)?;
        if pull.is_some() && matches!(mode, DrawMode::LineStrip | DrawMode::TriangleStrip) && !opts.restart_resolved && opts.index_type.is_some() {
            // Vertex pulling has no primitive restart: resolve it on the CPU instead (on the GPU for GPU index data).
            if let Some((m, o)) = self.resolve_restart_draw(mode, &opts, true) {
                return self.draw(func, m, DrawOpts { skip_accounting: true, ..o });
            }
            if self.restart_value(opts.index_type).is_some() && self.gpu_only_indices(&opts) {
                return super::rewrite::draw_rewritten(self, func, mode_enum, DrawOpts { skip_accounting: true, ..opts });
            }
        }
        // -- indices
        let indexed = opts.index_type.is_some();
        let needs_expansion = matches!(mode, DrawMode::TriangleFan | DrawMode::LineLoop) || polygon != GL_FILL;
        let transient_before = self.draw.transient_live;
        let ip = self.plan_indices(func, mode, &opts, &vao, pull.is_some(), needs_expansion, polygon, indexed)?;
        let ip = match ip {
            Some(x) => x,
            None => return Ok(()),
        };
        // -- vertex inputs
        let vin = match &pull {
            Some(p) => VertexInputs { slots: Vec::new(), formats: Default::default(), key: super::util::concat(&["pull:", &p.key]) },
            None => self.vertex_inputs(vs_prog, &vao, func)?,
        };
        if !ip.use_indexed && pull.is_none() && !self.vertex_ranges_ok(func, &vin, &ip, &opts)? {
            return Ok(());
        }
        // -- buffer-backed images (image atomics) and buffer textures
        let progs: Vec<u32> = std::iter::once(vs_prog).chain(fs_prog).collect();
        self.sync_sampled_buffer_textures(&progs);
        let buffered = self.prepare_buffered_images(&progs);
        // -- vertex shader with side effects or spilled varyings: run once as a compute pass writing vertex records
        let mut pull = pull;
        let mut records = false;
        // Clip planes without clip distances: the vertex records clipped as geometry (GL 4.6 13.7), not discarded fragments.
        let clip_mask = if pull.is_some() && !pre_spill { self.clip_geometry_mask(mode, &opts, vs_prog) } else { 0 };
        if let Some(p) = pull.as_mut() {
            if clip_mask != 0 || self.needs_vertex_records(vs_prog, fs_prog, p, clip_slots) {
                records = true;
                let cfg0 = p.cfg.clone();
                match self.vertex_record_pass(func, vs_prog, fs_prog, clip_slots, &opts, &vao, p, targets.samples) {
                    Ok(true) => {}
                    other => {
                        if let Some(w) = buffered {
                            self.finish_buffered_images(w);
                        }
                        return other.map(|_| ());
                    }
                }
                if clip_mask != 0 {
                    if let Err(e) = self.clip_record_pass(vs_prog, fs_prog, clip_slots, &opts, mode, clip_mask, p, &cfg0) {
                        if let Some(w) = buffered {
                            self.finish_buffered_images(w);
                        }
                        return Err(e);
                    }
                }
            }
        }
        // -- a depth texture sampled while it is the depth attachment, with no depth or stencil write: bound read-only
        let mut targets = targets;
        if self.samples_read_only_depth(&progs, &targets) {
            targets.depth_read_only = true;
            targets.key.push_str("|dro");
        }
        // -- textures sampled while attached to the target framebuffer: sample a copy taken now
        // (The set is kept between draws; only `contains` and `is_empty` read it, so its capacity does not show.)
        let mut attached = std::mem::take(&mut self.draw.attached_scratch);
        attached.clear();
        attached.extend(targets.colors.iter().flatten().map(|c| c.texture));
        if let (Some(d), false) = (targets.depth, targets.depth_read_only) {
            attached.insert(d.texture);
        }
        attached.extend(targets.proxies.iter().map(|p| p.real));
        self.draw.feedback_copies = self.snapshot_feedback_textures(&progs, &attached);
        let feedback_copies_none = self.draw.feedback_copies.is_none();
        // -- uniforms, modules, bindings and the pipeline
        let header = self.make_header(ip.base_vertex, opts.base_instance, opts.draw_id, targets.samples, Some(&targets));
        let prepared = self.prepare_draw_state(func, mode, &opts, vs_prog, fs_prog, &targets, &vin, pull.as_ref(), &header, &ip, &attached, polygon);
        self.draw.attached_scratch = attached;
        self.draw.feedback_copies = None;
        let prepared = match prepared {
            Ok(Some(p)) => p,
            Ok(None) => return Ok(()),
            Err(e) => {
                if let Some(w) = buffered {
                    self.finish_buffered_images(w);
                }
                return Err(e);
            }
        };
        // -- GPU-written command drawn natively: a copy of it with the draw count of *IndirectCount draws applied and
        // the base instance as first instance (indirect-first-instance; otherwise vertex pulling applies it).
        let native_args = if opts.indirect.is_some() && pull.is_none() { self.queue_native_args(indexed) } else { None };
        // -- open the pass
        if !self.begin_pass(&targets, None) {
            if let Some(w) = buffered {
                self.finish_buffered_images(w);
            }
            return Ok(());
        }
        let recorded = self.record_draw(&targets, &prepared, &vin, pull.as_ref(), &ip, instances, opts.base_instance, needs_expansion && !indexed, native_args)?;
        let written: Vec<u32> = prepared.written.iter().copied().collect();
        for &w in &written {
            self.buffer_written_by_gpu(w);
        }
        // A draw that writes buffers changes what later draws may have decided from their contents: no template is
        // replayed past it.
        if !written.is_empty() || (xfb.active && !xfb.paused) {
            crate::planlog::internal_move("buffer-writing draw");
            self.move_template_gen();
        }
        // A pulled draw is planned in a multi-draw command only: its draws write a uniform record each (and a slot of the
        // default block when the stage reads the header), where a lone draw's plan is replayed with bare commands.
        let pull_replayable = pull.as_ref().is_none_or(|p| {
            !records
                && p.params.is_some()
                && prepared.vs_pull_at.is_some()
                && p.cache_buffer.is_none()
                && p.capture_buffers.is_none()
                && p.indirect_args.is_none()
                && p.dispatch_args.is_none()
        });
        let capture = (prepared.header_free || self.header_slot_replayable(&prepared, vs_prog, fs_prog, &opts, mode))
            && written.is_empty()
            && pull_replayable
            && buffered.is_none()
            && feedback_copies_none
            && !targets.depth_read_only
            && !needs_expansion
            && !(xfb.active && !xfb.paused)
            && (self.batch_can_plan(&opts, mode) || (pull.is_none() && self.single_can_plan(&opts, mode)));
        if !capture && crate::planlog::on() {
            let reason = if !(prepared.header_free || self.header_slot_replayable(&prepared, vs_prog, fs_prog, &opts, mode)) {
                "per-draw header"
            } else if !written.is_empty() {
                "storage / image writes"
            } else if !pull_replayable {
                "pull not replayable"
            } else if buffered.is_some() {
                "buffered images"
            } else if !feedback_copies_none {
                "feedback copies"
            } else if targets.depth_read_only {
                "read-only depth"
            } else if needs_expansion {
                "expansion"
            } else if xfb.active && !xfb.paused {
                "transform feedback"
            } else if pull.is_some() {
                "pulled"
            } else {
                self.single_plan_blocker(&opts, mode)
            };
            crate::planlog::no_plan(reason);
        }
        // The draw of a command that found no template for its key: its plan becomes the template (a plain draw whose
        // replay needs nothing per draw but the uniforms).
        let km = self.draw.template_pending_mode;
        let vertex_sources = if self.draw.template_pending { self.template_vertex_sources(vs_prog, &vin, km.nested) } else { None };
        // The slots reading client copies (uploaded by each replay of a nested draw's template), and client indices.
        let mut client_slots = vec![false; vin.slots.len()];
        if let Some(src) = &vertex_sources {
            let mut at = 0;
            for (si, s) in vin.slots.iter().enumerate().filter(|(_, s)| !s.constants) {
                client_slots[si] = src.get(at).is_some_and(|x| x.0 == 0);
                at += s.layout.attributes.len();
            }
        }
        let client_indices = km.client_indices && ip.use_indexed && matches!(opts.indices, super::Indices::Client(_));
        // (The client copies and indices uploaded for the draw are what a replay uploads again: not live transient data
        // a template would miss.)
        let scope_ok = {
            let relaxed = if km.nested || km.client_indices { transient_before } else { self.draw.transient_live };
            let live = std::mem::replace(&mut self.draw.transient_live, relaxed);
            let ok = self.template_scope_ok(mode_enum, opts.index_type, true);
            self.draw.transient_live = live;
            ok
        };
        let template = self.draw.template_pending
            && vertex_sources.is_some()
            && !prepared.no_template
            && prepared.header_free
            && written.is_empty()
            && pull.is_none()
            && buffered.is_none()
            && feedback_copies_none
            && !needs_expansion
            && native_args.is_none()
            && km.client_indices == client_indices
            && scope_ok;
        if self.draw.template_pending && !template && crate::planlog::on() {
            let why = if prepared.no_template {
                "binding not replayable"
            } else if !prepared.header_free {
                "per-draw header"
            } else if !written.is_empty() {
                "writes"
            } else if pull.is_some() {
                "pulled"
            } else if buffered.is_some() {
                "buffered images"
            } else if !feedback_copies_none {
                "feedback copies"
            } else if needs_expansion {
                "expansion"
            } else if native_args.is_some() {
                "native indirect"
            } else {
                "scope"
            };
            crate::planlog::template_lookup(match why {
                "binding not replayable" => "not captured: binding not replayable",
                "per-draw header" => "not captured: per-draw header",
                "writes" => "not captured: writes",
                "pulled" => "not captured: pulled",
                "buffered images" => "not captured: buffered images",
                "feedback copies" => "not captured: feedback copies",
                "expansion" => "not captured: expansion",
                "native indirect" => "not captured: native indirect",
                _ => match self.template_refusal(mode_enum, opts.index_type, true) {
                    "nested" => {
                        crate::planlog::sample_depths(self.draw.api_depth, self.draw.draw_depth, self.compat.imm.legacy_depth, self.compat.imm.draw_override.is_some(), self.draw.internal_depth, self.draw.legacy_raster.as_ref().map(|r| format!("line_coord {} line_smooth {} point_smooth {} polygon_smooth {} fs {} | polygon {:#x} modes {:x?}", r.line_coord, r.line_smooth, r.point_smooth, r.polygon_smooth, r.fs.is_some(), self.state.raster.polygon_mode, self.polygon_modes())), self.draw.default_split, self.draw.in_stencil_split);
                        "not captured: nested"
                    }
                    "internal / legacy raster" => "not captured: internal / legacy raster",
                    "compat immediate / list" => "not captured: compat override",
                    "polygon mode" => "not captured: polygon mode",
                    "query" => "not captured: query",
                    "split / layer / sample" => "not captured: split / layer / sample",
                    "transient" => "not captured: transient",
                    _ => "not captured: scope (other)",
                },
            });
        }
        self.draw.template_pending = false;
        if let Some(w) = buffered {
            self.finish_buffered_images(w);
        }
        let arena_vin = {
            let arena = self.stream.arena_buffer();
            vin.slots.iter().enumerate().any(|(i, s)| s.buffer == arena && !s.constants && !client_slots[i])
        };
        if capture || template {
            let index_buffer = if ip.use_indexed {
                match (ip.buffer, ip.format) {
                    (Some(buffer), Some(format)) => {
                        let size = self.share.lock().buffers.get(vao.element_buffer).map_or(0, |b| b.size);
                        Some((buffer, format, size))
                    }
                    _ => None,
                }
            } else {
                None
            };
            let plan = Box::new(DrawPlan {
                sampler_bytes: [None, None],
                vertex_src: Vec::new(),
                epoch: self.draw.arena_epoch,
                mode_enum,
                mode,
                index_type: opts.index_type,
                polygon,
                framebuffer: fb,
                vao_bound: self.vertex.bound,
                current_program: self.programs.current_program,
                current_pipeline: self.programs.current_pipeline,
                vs_prog,
                fs_prog,
                header: prepared.header,
                program_versions: self.draw_plan_program_versions(vs_prog, fs_prog),
                pass_stamp: recorded.then(|| (self.stream.pass_serial(), self.stream.pass_command_count())),
                targets,
                vao,
                vin,
                index_buffer,
                uniform_shadow: Default::default(),
                prepared,
                written,
                pull,
                indirect: native_args.is_some(),
                arena_vin,
                vertex_sources: vertex_sources.unwrap_or_default(),
                state_fp: self.draw.state_fp.clone(),
                float_color: None,
                client_slots,
                client_indices,
            });
            if template {
                // (Check mode: the sampler records a first replay computed are carried on, to be compared by later checks.)
                let mut kept = [None, None];
                if let Some(old) = self.draw.template_check.take() {
                    self.template_compare(&old, Some(&plan));
                    kept = old.sampler_bytes.clone();
                }
                if self.draw.templates.len() >= self.draw.template_cap.max(TEMPLATES) {
                    self.template_sweep();
                }
                let slot = match self.draw.templates.get(self.draw.template_key.as_slice()) {
                    Some(&i) => i,
                    None => {
                        let i = self.draw.template_plans.len() as u32;
                        self.draw.template_plans.push(None);
                        self.draw.template_used.push(0);
                        self.draw.templates.insert(self.draw.template_key.clone(), i);
                        i
                    }
                };
                let mut tp = plan.clone();
                tp.sampler_bytes = kept;
                self.draw.template_plans[slot as usize] = Some(tp);
                self.draw.template_used[slot as usize] = self.draw.template_sweep;
                self.draw.key_slot = Some((slot, self.draw.template_epoch));
            }
            if capture {
                if self.draw.batch.active {
                    self.draw.batch.plan = Some(plan);
                } else {
                    self.draw.single_plan = Some(plan);
                    self.draw.single_plan_uniforms_dirty = false;
                    self.draw.single_plan_uniforms_simple = false;
                }
            }
        }
        if let Some(old) = self.draw.template_check.take() {
            self.template_compare(&old, None);
        }
        Ok(())
    }

    /// The arguments of the GPU-written command being drawn natively: a slice of the arguments buffer shared by the draws of the
    /// submission, which a patch fills on the GPU with a copy of the command (the draw count of *IndirectCount draws applied, and
    /// the base instance as first instance on a device with indirect-first-instance; otherwise vertex pulling applies it).
    fn queue_native_args(&mut self, indexed: bool) -> Option<(BufferId, u64)> {
        let ic = self.draw.gpu_header.clone()?;
        let (b, at) = self.args_slice(20);
        let fi = if self.adapter.features().has(gpu::Feature::IndirectFirstInstance) { "bi" } else { "0u" };
        let w: Vec<&str> = if indexed { vec!["n", "inst", "fi", "bitcast<u32>(bv)", fi] } else { vec!["n", "inst", "first", fi] };
        let first_word = (at >> 2) as u32;
        let writes = w.into_iter().enumerate().map(|(word, e)| super::types::PatchWrite { dst: 1, word: first_word + word as u32, expr: e.to_string() }).collect();
        self.queue_indirect_patch(&ic, writes, vec![b]);
        Some((b, at))
    }

    /// WebGPU validates vertex buffer ranges for non-indexed draws: the vertex buffers must hold the vertices (and the
    /// instances) the draw reads. `Ok(false)`: the draw is dropped.
    fn vertex_ranges_ok(&self, func: &str, vin: &VertexInputs, ip: &IndexPlan, opts: &DrawOpts) -> GlResult<bool> {
        for s in &vin.slots {
            if s.stride == 0 {
                continue;
            }
            let n = if s.step_instance { i64::from(opts.base_instance) + opts.instances } else { ip.first_vertex + ip.draw_count };
            let need = s.offset as i64 + (n - 1) * s.stride as i64 + s.max_attrib_end as i64;
            if need > s.size as i64 {
                // Robust contexts (KHR_robust_buffer_access_behavior): out-of-bounds vertex fetches are no error and
                // must not fault; the draw is dropped (WebGPU would reject it).
                if self.attribs.robust_access {
                    return Ok(false);
                }
                return Err(GlError::invalid_operation(format!("{func}: vertex buffer too small for the draw (needs {need} bytes, has {})", s.size)));
            }
        }
        Ok(true)
    }

    /// Whether the draw being made is one a [`DrawPlan`] can stand for (the rest of the conditions are the plain path's
    /// own): the draw of a multi-draw command made by it directly (not by an emulation of another draw), of arrays or of
    /// 16 / 32-bit indices in a buffer without primitive restart, in a core or ES context, with nothing recorded for it
    /// that the commands after it would not repeat. The draws after it then skip everything in front of the plain path
    /// too: it is the same for them (nothing changes between the draws of one command), and what depends on the draw
    /// itself (first, count, indices, base vertex) is done again by [`Context::draw_replay_with`].
    fn batch_can_plan(&self, opts: &DrawOpts, mode: DrawMode) -> bool {
        let d = &self.draw;
        let strip = matches!(mode, DrawMode::LineStrip | DrawMode::TriangleStrip);
        d.batch.active
            && d.batch.plan.is_none()
            && d.api_depth == 1
            && d.draw_depth == 1
            && self.batch_scope_ok(opts)
            && !d.transient_live
            && d.atomic_unpack.is_empty()
            && !self.draw_query_active()
            && self.queries.conditional.is_none()
            && !self.is_compat()
            && (opts.index_type.is_none() || (!strip && self.restart_value(opts.index_type).is_none()))
    }

    /// The conditions on a draw's options for [`Context::batch_can_plan`] and [`Context::draw_from_plan`].
    fn batch_scope_ok(&self, opts: &DrawOpts) -> bool {
        self.draw.bindless_pass_index.is_none()
            && !self.draw.in_stencil_split
            && !opts.skip_accounting
            && !opts.restart_resolved
            && !opts.edge_mask
            && !opts.prim_words
            && opts.prim_divisor.is_none()
            && !opts.indices.is_client()
            && opts.index_type != Some(GL_UNSIGNED_BYTE)
    }

    /// A draw after the first of a multi-draw command that [`DrawPlan`] stands for: the draw is made from the plan, with
    /// none of the checks and emulation dispatch of the draw path in front of it. `None`: not such a draw (it is made
    /// the usual way).
    pub(crate) fn draw_from_plan(&mut self, func: &str, mode_enum: GLenum, opts: &DrawOpts) -> Option<GlResult<()>> {
        let epoch = self.draw.batch.plan.as_ref()?.epoch;
        if epoch != self.draw.arena_epoch {
            self.draw.batch.plan = None;
            return None;
        }
        let d = &self.draw;
        let p = d.batch.plan.as_ref()?;
        if p.mode_enum != mode_enum
            || p.index_type != opts.index_type
            || p.indirect != opts.indirect.is_some()
            || opts.count <= 0
            || opts.instances <= 0
            || opts.first < 0
            || d.api_depth != 0
            || d.draw_depth != 0
            || d.transient_live
            || d.encoded_passes >= super::ENCODED_PASS_LIMIT
            || self.stream.arena_remaining() < super::stages::ARENA_DRAW_RESERVE
            || (p.prepared.rec.is_some() && opts.instances != 1)
            || !self.batch_scope_ok(opts)
        {
            return None;
        }
        let mut plan = self.draw.batch.plan.take()?;
        self.draw.api_depth += 1;
        self.draw.draw_depth += 1;
        self.draw.offset_draw_mode = mode_enum;
        self.draw.batch.replays += 1;
        self.perf_stats_mut().draws += 1;
        // (What the GPU writes for a draw of a GPU-written command: the header of its slot and its arguments.)
        if let Some(ind) = &opts.indirect {
            self.draw.gpu_header = Some(IndCtx { ind: ind.clone(), isz: super::types::index_size(opts.index_type) });
        }
        let r = self.draw_replay_with(func, plan.mode, opts, &mut plan);
        if opts.indirect.is_some() {
            self.draw.gpu_header = None;
        }
        self.draw.api_depth -= 1;
        self.draw.draw_depth -= 1;
        self.draw.transient_live = false;
        self.draw.batch.plan = Some(plan);
        Some(r)
    }

    /// The plans replayed without `begin_pass` (their pass stamp) take it again: something of the open pass that the
    /// stamp does not see changed (an occlusion query began or ended in it, see `occlusion_query_boundary`).
    pub(crate) fn forget_plan_pass_stamps(&mut self) {
        if let Some(p) = self.draw.single_plan.as_mut() {
            p.pass_stamp = None;
        }
        if let Some(p) = self.draw.batch.plan.as_mut() {
            p.pass_stamp = None;
        }
    }

    /// Link, default-uniform and resource versions used by a prepared draw.
    fn draw_plan_program_versions(&self, vs_prog: u32, fs_prog: Option<u32>) -> [(u64, u64, u64); 2] {
        let t = self.share.lock();
        let version = |prog| t.program_opt(prog).map_or((0, 0, 0), |p| (p.link_generation, p.uniform_version, p.resource_version));
        [version(vs_prog), fs_prog.map_or((0, 0, 0), version)]
    }

    /// Refresh only the default-uniform arena offsets after a uniform update. Shader modules, bindings, pipeline and
    /// bind groups remain valid; their default block bindings use dynamic offsets.
    fn refresh_draw_plan_uniforms_locked(&mut self, t: &mut crate::share::ShareTables, p: &mut DrawPlan, one_instance: bool) -> GlResult<()> {
        self.refresh_plan_uniforms(t, p, false, one_instance)
    }

    /// `cached_samplers`: a template replay, whose sampler state records are those of its first replay (see
    /// `DrawPlan::sampler_bytes`). `one_instance`: the draw has one instance (it may be drawn from a per-draw record).
    fn refresh_plan_uniforms(&mut self, t: &mut crate::share::ShareTables, p: &mut DrawPlan, cached_samplers: bool, one_instance: bool) -> GlResult<()> {
        use super::stages::{DefaultSlot, SlotSync};
        // Uploads must not submit while the share mutex is held; the draw's arena reserve normally covers them.
        self.draw.share_locked = true;
        let stride = if one_instance { p.prepared.records } else { 0 };
        let offsets = (|| -> GlResult<(DefaultSlot, u32)> {
            let mut slot = |me: &mut Context, t: &mut crate::share::ShareTables, prog: u32, i: usize, stride: u32| -> GlResult<DefaultSlot> {
                if me.draw.single_plan_uniforms_simple {
                    return me.default_slot(t, prog, &p.header, SlotSync::Preserved, stride);
                }
                if !cached_samplers {
                    return me.default_slot(t, prog, &p.header, SlotSync::Full, stride);
                }
                if p.sampler_bytes[i].is_none() {
                    let mut v = Vec::new();
                    me.sampler_state_bytes(t, prog, true, &mut v);
                    p.sampler_bytes[i] = Some(v.into());
                }
                match &p.sampler_bytes[i] {
                    Some(r) => me.default_slot(t, prog, &p.header, SlotSync::Records(r), stride),
                    None => me.default_slot(t, prog, &p.header, SlotSync::Samplers(&[]), stride),
                }
            };
            let vs = slot(self, t, p.vs_prog, 0, stride)?;
            let fs_offset = match p.fs_prog {
                Some(prog) if prog == p.vs_prog => vs.offset as u32,
                Some(prog) => slot(self, t, prog, 1, 0)?.offset as u32,
                None => 0,
            };
            Ok((vs, fs_offset))
        })();
        self.draw.share_locked = false;
        let (vs, fs_offset) = offsets?;
        p.prepared.set_default_slot(vs, false);
        if let Some(i) = p.prepared.fs_default_at {
            p.prepared.fs_offsets[i] = fs_offset;
        }
        p.pass_stamp = None;
        p.program_versions = self.draw_plan_program_versions_locked(&t, p.vs_prog, p.fs_prog);
        Ok(())
    }

    /// The block of `data` with `header` in the arena: a block of its own, or with a `stride`, a per-draw record.
    fn uniform_slot_snapshot(&mut self, _prog: u32, _version: u64, data: &[u8], header: &[i32; super::stages::HEADER_WORDS], stride: u32) -> GlResult<super::stages::DefaultSlot> {
        let align = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment).max(self.adapter.limits().min_storage_buffer_offset_alignment) as usize;
        let bytes_len = data.len().max(super::stages::HEADER_WORDS * 4);
        let write = |bytes: &mut [u8], marker: bool| {
            bytes[..data.len()].copy_from_slice(data);
            for (i, w) in header.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let m = gl_shader::linker::HDR_RECORDS_WORD * 4;
            bytes[m..m + 4].copy_from_slice(&u32::from(marker).to_le_bytes());
        };
        if stride != 0 && bytes_len <= stride as usize {
            let (offset, rec, _) = self.record_write(stride as usize, bytes_len, |b| write(b, true))?;
            return Ok(super::stages::DefaultSlot { offset, rec: Some(rec) });
        }
        let offset = self.arena_write_with_or_flush(bytes_len, align, |b| write(b, false))?;
        Ok(super::stages::DefaultSlot { offset, rec: None })
    }

    pub(crate) fn single_plan_needs_uniform_patch(&self, program: u32) -> bool {
        self.draw.single_plan.as_ref().is_some_and(|plan| {
            (plan.vs_prog == program || plan.fs_prog == Some(program))
                && plan.uniform_shadow.iter().flatten().any(|shadow| shadow.program == program)
        })
    }

    /// Saves the latest changed bytes while the uniform setter already owns the share lock.
    pub(crate) fn remember_single_plan_uniform_patch(&mut self, t: &crate::share::ShareTables, program: u32, patch: Option<crate::programs::uniforms::UniformPatch>) {
        let Some(source) = t.program_opt(program) else {
            self.draw.single_plan_uniforms_simple = false;
            return;
        };
        let Some(plan) = self.draw.single_plan.as_deref_mut() else { return };
        let matches = [plan.vs_prog == program, plan.fs_prog == Some(program)];
        if !matches[0] && !matches[1] {
            return;
        }
        if (0..2).any(|i| matches[i] && {
            let old = plan.program_versions[i];
            old.0 != source.link_generation || old.2 != source.resource_version
        }) {
            self.draw.single_plan_uniforms_simple = false;
            return;
        }
        let shadow_index = plan.uniform_shadow.iter().position(|s| s.as_ref().is_some_and(|s| s.program == program)).unwrap_or(if matches[0] { 0 } else { 1 });
        let shadow = plan.uniform_shadow[shadow_index].get_or_insert_with(UniformShadow::default);
        if shadow.program != program || shadow.data.len() != source.uniform_data.len() || shadow.version + 1 != source.uniform_version || patch.is_none() {
            shadow.program = program;
            shadow.version = source.uniform_version;
            shadow.data.clone_from(&source.uniform_data);
        } else if let Some(patch) = patch {
            let Ok(offset) = usize::try_from(patch.offset) else {
                shadow.program = program;
                shadow.version = source.uniform_version;
                shadow.data.clone_from(&source.uniform_data);
                return;
            };
            if let Some(dst) = shadow.data.get_mut(offset..offset + patch.len) {
                dst.copy_from_slice(&patch.bytes[..patch.len]);
                shadow.version = source.uniform_version;
            } else {
                shadow.program = program;
                shadow.version = source.uniform_version;
                shadow.data.clone_from(&source.uniform_data);
            }
        }
        for i in 0..2 {
            if matches[i] {
                plan.program_versions[i].1 = source.uniform_version;
            }
        }
    }

    fn draw_plan_program_versions_locked(&self, t: &crate::share::ShareTables, vs_prog: u32, fs_prog: Option<u32>) -> [(u64, u64, u64); 2] {
        let version = |prog| t.program_opt(prog).map_or((0, 0, 0), |p| (p.link_generation, p.uniform_version, p.resource_version));
        [version(vs_prog), fs_prog.map_or((0, 0, 0), version)]
    }

    /// Takes the reusable plan when its prepared state is still current in the open pass.
    /// Default-uniform setters are allowed between preserving draw commands, so a dirty uniform version does not
    /// invalidate the plan; the stage offsets are refreshed separately before recording the next draw.
    fn take_single_plan_for_fast_replay(&mut self, mode_enum: GLenum, index_type: Option<GLenum>) -> Option<Box<DrawPlan>> {
        let p = self.draw.single_plan.take()?;
        let polygon = if is_triangle_mode(p.mode) { self.state.raster.polygon_mode } else { GL_FILL };
        let valid = p.mode_enum == mode_enum
            && p.index_type == index_type
            && self.draw.single_plan_allowed
            && p.epoch == self.draw.arena_epoch
            && self.draw.api_depth == 0
            && self.draw.draw_depth == 0
            && !self.draw.batch.active
            && !self.draw.transient_live
            && self.draw.bindless_pass_index.is_none()
            && !self.draw.in_stencil_split
            && self.draw.gpu_header.is_none()
            && self.draw.encoded_passes < super::ENCODED_PASS_LIMIT
            && self.stream.arena_remaining() >= super::stages::ARENA_DRAW_RESERVE
            && !self.share.has_shared_contexts()
            && !self.has_pinned_buffers()
            && p.framebuffer == self.framebuffers.draw
            && p.vao_bound == self.vertex.bound
            && p.current_program == self.programs.current_program
            && p.current_pipeline == self.programs.current_pipeline
            && p.polygon == polygon
            && p.pass_stamp == Some((self.stream.pass_serial(), self.stream.pass_command_count()))
            && self.stream.render_pass_open();
        if !valid {
            self.draw.single_plan = Some(p);
            return None;
        }
        Some(p)
    }

    /// Refreshes the default-uniform offsets of a replay plan, leaving pipeline and other bindings intact.
    /// Returns false when a link or resource change requires the ordinary draw preparation path.
    fn refresh_single_plan_uniforms(&mut self, p: &mut DrawPlan, one_instance: bool) -> GlResult<bool> {
        if !self.draw.single_plan_uniforms_dirty {
            return Ok(true);
        }
        if self.draw.single_plan_uniforms_simple {
            let stride = if one_instance { p.prepared.records } else { 0 };
            for shadow in p.uniform_shadow.iter().flatten() {
                let vs = p.vs_prog == shadow.program;
                let slot = self.uniform_slot_snapshot(shadow.program, shadow.version, &shadow.data, &p.header, if vs { stride } else { 0 })?;
                if vs {
                    p.prepared.set_default_slot(slot, false);
                }
                if let Some(i) = p.prepared.fs_default_at.filter(|_| p.fs_prog == Some(shadow.program)) {
                    p.prepared.fs_offsets[i] = slot.offset as u32;
                }
            }
            p.pass_stamp = None;
            self.draw.single_plan_uniforms_dirty = false;
            self.draw.single_plan_uniforms_simple = false;
            return Ok(true);
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let versions = self.draw_plan_program_versions_locked(&t, p.vs_prog, p.fs_prog);
        if p.program_versions.iter().zip(versions).any(|(old, new)| old.0 != new.0 || old.2 != new.2) {
            return Ok(false);
        }
        if p.program_versions != versions {
            self.refresh_draw_plan_uniforms_locked(&mut t, p, one_instance)?;
        }
        self.draw.single_plan_uniforms_dirty = false;
        self.draw.single_plan_uniforms_simple = false;
        Ok(true)
    }

    /// Rebinds only the two shader groups when uniform refresh changed their dynamic offsets.
    fn update_single_plan_uniform_bindings(&mut self, p: &Prepared) {
        for (index, group, offsets) in [(0, p.vs_group, &p.vs_offsets), (1, p.fs_group, &p.fs_offsets)] {
            let changed = self.draw.pass.as_ref().is_none_or(|info| {
                info.bind_groups[index] != Some(group) || info.bind_offsets[index].as_slice() != offsets.as_slice()
            });
            if changed {
                self.stream.pass_command(Command::SetBindGroup { index: index as u32, group, dynamic_offsets: offsets.clone() });
            }
            let info = self.draw.pass.as_mut().expect("replay requires a prepared render pass");
            info.bind_groups[index] = Some(group);
            info.bind_offsets[index].clone_from(offsets);
        }
    }

    /// Appends a draw to the already prepared pass and refreshes its replay stamp.
    fn record_single_plan_fast_replay(&mut self, mut p: Box<DrawPlan>, mode: GLenum, command: Command) -> GlResult<()> {
        self.update_single_plan_uniform_bindings(&p.prepared);
        self.perf_stats_mut().draws += 1;
        self.draw.offset_draw_mode = mode;
        self.stream.pass_command(command);
        let serial = self.stream.pass_serial();
        let stream_cmds = self.stream.pass_command_count();
        let info = self.draw.pass.as_mut().expect("replay requires a prepared render pass");
        info.draws += 1;
        info.stream_cmds = stream_cmds;
        p.pass_stamp = Some((serial, stream_cmds));
        self.draw.single_plan = Some(p);
        Ok(())
    }

    /// Whether this plain draw may leave a plan for the next independent draw command. It is deliberately the same
    /// conservative scope as the multi-draw plan: no emulation-generated transient resources, queries, compatibility
    /// arrays, or per-draw header values.
    /// The first condition of [`Context::single_can_plan`] that fails (`TWILIGHT_PLAN_LOG`).
    fn single_plan_blocker(&self, opts: &DrawOpts, mode: DrawMode) -> &'static str {
        let d = &self.draw;
        if d.batch.active {
            "batch active"
        } else if !d.single_plan_allowed {
            "command not plan-preserving"
        } else if !d.single_plan_ready {
            "plan not ready"
        } else if self.share.has_shared_contexts() {
            "shared contexts"
        } else if self.has_pinned_buffers() {
            "pinned buffers"
        } else if d.api_depth != 1 || d.draw_depth != 1 {
            "nested draw"
        } else if !self.batch_scope_ok(opts) {
            "batch scope"
        } else if d.transient_live {
            "transient resources"
        } else if !d.atomic_unpack.is_empty() {
            "atomic unpack"
        } else if self.draw_query_active() {
            "query active"
        } else if self.queries.conditional.is_some() {
            "conditional render"
        } else if self.is_compat() {
            "compatibility context"
        } else if self.single_can_plan(opts, mode) {
            "batch plan refused"
        } else {
            "restart / strip"
        }
    }

    fn single_can_plan(&self, opts: &DrawOpts, mode: DrawMode) -> bool {
        let d = &self.draw;
        !d.batch.active
            && d.single_plan_allowed
            && d.single_plan_ready
            && !self.share.has_shared_contexts()
            && !self.has_pinned_buffers()
            && d.api_depth == 1
            && d.draw_depth == 1
            && self.batch_scope_ok(opts)
            && !d.transient_live
            && d.atomic_unpack.is_empty()
            && !self.draw_query_active()
            && self.queries.conditional.is_none()
            && !self.is_compat()
            && (opts.index_type.is_none() || (!matches!(mode, DrawMode::LineStrip | DrawMode::TriangleStrip) && self.restart_value(opts.index_type).is_none()))
    }

    /// Records an ordinary array draw directly when its prepared state is still established in the current pass.
    /// The scalar arguments avoid constructing the general emulation options and index plan for this common case.
    /// Any changed state, invalid range or stale pass goes through the ordinary path and its error handling.
    pub(crate) fn draw_arrays_from_single_plan(&mut self, mode: GLenum, first: i32, count: i32, instances: i32, base_instance: u32) -> Option<GlResult<()>> {
        if first < 0
            || count <= 0
            || instances <= 0
        {
            return None;
        }
        // Keep the established unchanged-uniform path lean: it borrows the plan and appends the draw without taking
        // its Box or comparing / cloning bind-group offsets. Uniform updates use the more complete refresh below.
        if !self.draw.single_plan_uniforms_dirty {
            let d = &self.draw;
            let Some(p) = d.single_plan.as_ref() else { return None };
            if !d.single_plan_allowed
                || p.mode_enum != mode
                || p.index_type.is_some()
                || p.epoch != d.arena_epoch
                || d.api_depth != 0
                || d.draw_depth != 0
                || d.batch.active
                || d.transient_live
                || d.bindless_pass_index.is_some()
                || d.in_stencil_split
                || d.gpu_header.is_some()
                || d.encoded_passes >= super::ENCODED_PASS_LIMIT
                || self.stream.arena_remaining() < super::stages::ARENA_DRAW_RESERVE
                || self.share.has_shared_contexts()
                || self.has_pinned_buffers()
                || p.framebuffer != self.framebuffers.draw
                || p.vao_bound != self.vertex.bound
                || p.current_program != self.programs.current_program
                || p.current_pipeline != self.programs.current_pipeline
                || p.polygon != if is_triangle_mode(p.mode) { self.state.raster.polygon_mode } else { GL_FILL }
                || p.pass_stamp != Some((self.stream.pass_serial(), self.stream.pass_command_count()))
                || !self.stream.render_pass_open()
                || (p.prepared.rec.is_some() && instances != 1)
            {
                return None;
            }
            let first_instance = p.prepared.rec.unwrap_or(base_instance);
            for slot in &p.vin.slots {
                if slot.stride != 0 {
                    let n = if slot.step_instance { i64::from(base_instance) + i64::from(instances) } else { i64::from(first) + i64::from(count) };
                    let need = slot.offset as i64 + (n - 1) * slot.stride as i64 + slot.max_attrib_end as i64;
                    if need > slot.size as i64 {
                        return None;
                    }
                }
            }
            self.perf_stats_mut().draws += 1;
            self.draw.offset_draw_mode = mode;
            self.stream.pass_command(Command::Draw {
                vertex_count: count as u32,
                instance_count: instances as u32,
                first_vertex: first as u32,
                first_instance,
            });
            let info = self.draw.pass.as_mut().expect("prepared draw pass");
            info.draws += 1;
            info.stream_cmds = self.stream.pass_command_count();
            self.draw.single_plan.as_mut().unwrap().pass_stamp = Some((self.stream.pass_serial(), info.stream_cmds));
            return Some(Ok(()));
        }
        let mut p = self.take_single_plan_for_fast_replay(mode, None)?;
        if p.prepared.rec.is_some() && instances != 1 {
            self.draw.single_plan = Some(p);
            return None;
        }
        for slot in &p.vin.slots {
            if slot.stride != 0 {
                let n = if slot.step_instance { i64::from(base_instance) + i64::from(instances) } else { i64::from(first) + i64::from(count) };
                let need = slot.offset as i64 + (n - 1) * slot.stride as i64 + slot.max_attrib_end as i64;
                if need > slot.size as i64 {
                    self.draw.single_plan = Some(p);
                    return None;
                }
            }
        }
        match self.refresh_single_plan_uniforms(&mut p, instances == 1) {
            Ok(true) => {}
            Ok(false) => {
                self.draw.single_plan = Some(p);
                return None;
            }
            Err(e) => return Some(Err(e)),
        }
        let first_instance = p.prepared.rec.unwrap_or(base_instance);
        Some(self.record_single_plan_fast_replay(p, mode, Command::Draw {
            vertex_count: count as u32,
            instance_count: instances as u32,
            first_vertex: first as u32,
            first_instance,
        }))
    }

    /// Records a plain indexed draw from a prepared plan. The element buffer and its GL-visible bounds are captured
    /// with the plan, so the common offset form avoids the share lock and index-plan construction on every call.
    pub(crate) fn draw_elements_from_single_plan(&mut self, mode: GLenum, count: i32, ty: GLenum, indices: &super::Indices, instances: i32, base_vertex: i32, base_instance: u32) -> Option<GlResult<()>> {
        if count <= 0 || instances <= 0 {
            return None;
        }
        if !self.draw.single_plan_uniforms_dirty {
            let d = &self.draw;
            let Some(p) = d.single_plan.as_ref() else { return None };
            let Some((buffer, format, size)) = p.index_buffer else { return None };
            let index_size = match (ty, format) {
                (GL_UNSIGNED_SHORT, IndexFormat::Uint16) => 2u64,
                (GL_UNSIGNED_INT, IndexFormat::Uint32) => 4u64,
                _ => return None,
            };
            let super::Indices::Offset(offset) = indices else { return None };
            if !d.single_plan_allowed
                || p.mode_enum != mode
                || p.index_type != Some(ty)
                || offset % index_size != 0
                || offset.checked_add(count as u64 * index_size).is_none_or(|end| end > size)
                || offset / index_size > u64::from(u32::MAX)
                || p.epoch != d.arena_epoch
                || d.api_depth != 0
                || d.draw_depth != 0
                || d.batch.active
                || d.transient_live
                || d.bindless_pass_index.is_some()
                || d.in_stencil_split
                || d.gpu_header.is_some()
                || d.encoded_passes >= super::ENCODED_PASS_LIMIT
                || self.stream.arena_remaining() < super::stages::ARENA_DRAW_RESERVE
                || self.share.has_shared_contexts()
                || self.has_pinned_buffers()
                || p.framebuffer != self.framebuffers.draw
                || p.vao_bound != self.vertex.bound
                || p.current_program != self.programs.current_program
                || p.current_pipeline != self.programs.current_pipeline
                || p.polygon != if is_triangle_mode(p.mode) { self.state.raster.polygon_mode } else { GL_FILL }
                || p.pass_stamp != Some((self.stream.pass_serial(), self.stream.pass_command_count()))
                || !self.stream.render_pass_open()
                || (p.prepared.rec.is_some() && instances != 1)
            {
                return None;
            }
            let first_instance = p.prepared.rec.unwrap_or(base_instance);
            self.perf_stats_mut().draws += 1;
            self.draw.offset_draw_mode = mode;
            let key = Some((buffer, format, 0));
            let needs_index_binding = self.draw.pass.as_ref().is_none_or(|info| info.index_buffer != key);
            if needs_index_binding {
                self.stream.pass_command(Command::SetIndexBuffer { buffer, format, offset: 0, size: None });
            }
            self.stream.pass_command(Command::DrawIndexed {
                index_count: count as u32,
                instance_count: instances as u32,
                first_index: (offset / index_size) as u32,
                base_vertex,
                first_instance,
            });
            let info = self.draw.pass.as_mut().expect("prepared draw pass");
            info.index_buffer = key;
            info.draws += 1;
            info.stream_cmds = self.stream.pass_command_count();
            self.draw.single_plan.as_mut().unwrap().pass_stamp = Some((self.stream.pass_serial(), info.stream_cmds));
            return Some(Ok(()));
        }
        let mut p = self.take_single_plan_for_fast_replay(mode, Some(ty))?;
        if p.prepared.rec.is_some() && instances != 1 {
            self.draw.single_plan = Some(p);
            return None;
        }
        let Some((buffer, format, size)) = p.index_buffer else {
            self.draw.single_plan = Some(p);
            return None;
        };
        let index_size = match (ty, format) {
            (GL_UNSIGNED_SHORT, IndexFormat::Uint16) => 2u64,
            (GL_UNSIGNED_INT, IndexFormat::Uint32) => 4u64,
            _ => {
                self.draw.single_plan = Some(p);
                return None;
            }
        };
        let super::Indices::Offset(offset) = indices else {
            self.draw.single_plan = Some(p);
            return None;
        };
        if offset % index_size != 0
            || offset.checked_add(count as u64 * index_size).is_none_or(|end| end > size)
            || offset / index_size > u64::from(u32::MAX)
        {
            self.draw.single_plan = Some(p);
            return None;
        }
        match self.refresh_single_plan_uniforms(&mut p, instances == 1) {
            Ok(true) => {}
            Ok(false) => {
                self.draw.single_plan = Some(p);
                return None;
            }
            Err(e) => return Some(Err(e)),
        }
        let first_index = (*offset / index_size) as u32;
        // `plan_indices` keeps GL's element offset in `first_index`, while the render-pass binding starts at byte 0.
        let key = Some((buffer, format, 0));
        let needs_index_binding = self.draw.pass.as_ref().is_none_or(|info| info.index_buffer != key);
        if needs_index_binding {
            self.stream.pass_command(Command::SetIndexBuffer { buffer, format, offset: 0, size: None });
        }
        let first_instance = p.prepared.rec.unwrap_or(base_instance);
        let result = self.record_single_plan_fast_replay(p, mode, Command::DrawIndexed {
            index_count: count as u32,
            instance_count: instances as u32,
            first_index,
            base_vertex,
            first_instance,
        });
        let info = self.draw.pass.as_mut().expect("replay requires a prepared render pass");
        info.index_buffer = key;
        Some(result)
    }

    /// Replays the general draw options, including indexed and instanced draws and changed uniform offsets.
    pub(crate) fn draw_from_single_plan(&mut self, func: &str, mode_enum: GLenum, mode: DrawMode, opts: &DrawOpts) -> Option<GlResult<()>> {
        let epoch = self.draw.single_plan.as_ref()?.epoch;
        if epoch != self.draw.arena_epoch {
            self.draw.single_plan = None;
            return None;
        }
        let mut p = self.draw.single_plan.take()?;
        let polygon = if is_triangle_mode(mode) { self.state.raster.polygon_mode } else { GL_FILL };
        let valid = p.mode_enum == mode_enum
            && self.draw.single_plan_allowed
            && !self.share.has_shared_contexts()
            && !self.has_pinned_buffers()
            && p.mode == mode
            && p.index_type == opts.index_type
            && p.polygon == polygon
            && p.framebuffer == self.framebuffers.draw
            && p.vao_bound == self.vertex.bound
            && p.current_program == self.programs.current_program
            && p.current_pipeline == self.programs.current_pipeline
            && opts.count > 0
            && opts.instances > 0
            && opts.first >= 0
            && self.draw.api_depth == 0
            && self.draw.draw_depth == 0
            && !self.draw.transient_live
            && self.draw.encoded_passes < super::ENCODED_PASS_LIMIT
            && self.stream.arena_remaining() >= super::stages::ARENA_DRAW_RESERVE
            && !self.draw.batch.active
            && (p.prepared.rec.is_none() || opts.instances == 1)
            && self.batch_scope_ok(opts);
        if !valid {
            return None;
        }
        // Shared contexts are excluded above, and every other API command invalidates before execution. Only a
        // uniform setter can change program data while retaining this plan; it marks the versions dirty explicitly.
        if self.draw.single_plan_uniforms_dirty {
            let share = self.share_ref();
            let mut t = share.lock();
            let versions = self.draw_plan_program_versions_locked(&t, p.vs_prog, p.fs_prog);
            if p.program_versions.iter().zip(versions).any(|(old, new)| old.0 != new.0 || old.2 != new.2) {
                return None;
            }
            if p.program_versions != versions {
                if let Err(e) = self.refresh_draw_plan_uniforms_locked(&mut t, &mut p, opts.instances == 1) {
                    self.draw.single_plan = None;
                    return Some(Err(e));
                }
            }
            self.draw.single_plan_uniforms_dirty = false;
            self.draw.single_plan_uniforms_simple = false;
        }
        if let Some((buffer, format, size)) = p.index_buffer {
            let index_size = match format {
                IndexFormat::Uint16 => 2,
                IndexFormat::Uint32 => 4,
            };
            let offset = opts.indices.offset();
            if opts.index_type != Some(if index_size == 2 { GL_UNSIGNED_SHORT } else { GL_UNSIGNED_INT })
                || !matches!(opts.indices, super::Indices::Offset(_))
                || offset % index_size != 0
                || offset.checked_add(opts.count as u64 * index_size).is_none_or(|end| end > size)
            {
                self.draw.single_plan = None;
                return None;
            }
            p.index_buffer = Some((buffer, format, size));
        } else if opts.index_type.is_some() {
            return None;
        }
        self.draw.api_depth += 1;
        self.draw.draw_depth += 1;
        self.draw.offset_draw_mode = mode_enum;
        self.perf_stats_mut().draws += 1;
        let r = self.draw_replay_with(func, mode, opts, &mut p);
        self.draw.api_depth -= 1;
        self.draw.draw_depth -= 1;
        self.draw.transient_live = false;
        self.draw.single_plan = Some(p);
        Some(r)
    }

    fn draw_replay_with(&mut self, func: &str, mode: DrawMode, opts: &DrawOpts, plan: &mut DrawPlan) -> GlResult<()> {
        let Some(ip) = self.plan_indices(func, mode, opts, &plan.vao, plan.pull.is_some(), false, plan.polygon, opts.index_type.is_some())? else { return Ok(()) };
        if !ip.use_indexed && !self.vertex_ranges_ok(func, &plan.vin, &ip, opts)? {
            return Ok(());
        }
        if plan.pull.is_some() || plan.prepared.header_words != 0 {
            self.plan_draw_slots(plan, ip.base_vertex, opts)?;
        }
        let native_args = if plan.indirect { self.queue_native_args(ip.use_indexed) } else { None };
        // (The GPU writes the values of a GPU-written draw before the pass: its patches join those of the draws before it.)
        let stamped = plan.pass_stamp == Some((self.stream.pass_serial(), self.stream.pass_command_count())) && self.stream.render_pass_open();
        if stamped && (self.draw.gpu_patches.is_empty() || self.attach_pending_patches()) {
            // Only draw parameters can differ within a batch or the API's preserving scope. The pass has received no
            // intervening command, so its pipeline, bindings, vertex buffers and dynamic state are already established.
            let info = self.draw.pass.as_mut().expect("prepared draw pass");
            if let (true, Some(buffer), Some(format)) = (ip.use_indexed, ip.buffer, ip.format) {
                let key = Some((buffer, format, ip.offset));
                if info.index_buffer != key {
                    self.stream.pass_command(Command::SetIndexBuffer { buffer, format, offset: ip.offset, size: None });
                    info.index_buffer = key;
                }
            }
            let command = if let Some((buffer, offset)) = native_args {
                if ip.use_indexed {
                    Command::DrawIndexedIndirect { buffer, offset }
                } else {
                    Command::DrawIndirect { buffer, offset }
                }
            } else if let Some(pl) = &plan.pull {
                Command::Draw { vertex_count: u32_sat(pl.vertex_count), instance_count: u32_sat(opts.instances), first_vertex: 0, first_instance: opts.base_instance }
            } else if ip.use_indexed {
                Command::DrawIndexed { index_count: u32_sat(ip.draw_count), instance_count: u32_sat(opts.instances),
                    first_index: ip.first_index, base_vertex: ip.base_vertex, first_instance: plan.prepared.rec.unwrap_or(opts.base_instance) }
            } else {
                Command::Draw { vertex_count: u32_sat(ip.draw_count), instance_count: u32_sat(opts.instances),
                    first_vertex: u32_sat(ip.first_vertex), first_instance: plan.prepared.rec.unwrap_or(opts.base_instance) }
            };
            self.stream.pass_command(command);
            info.draws += 1;
            info.stream_cmds = self.stream.pass_command_count();
            plan.pass_stamp = Some((self.stream.pass_serial(), info.stream_cmds));
            return Ok(());
        }
        if !self.begin_pass(&plan.targets, None) {
            return Ok(());
        }
        let recorded = self.record_draw(&plan.targets, &plan.prepared, &plan.vin, plan.pull.as_ref(), &ip, opts.instances, opts.base_instance, false, native_args)?;
        plan.pass_stamp = recorded.then(|| (self.stream.pass_serial(), self.stream.pass_command_count()));
        for &w in &plan.written {
            self.buffer_written_by_gpu(w);
        }
        Ok(())
    }

    /// Whether the draws of this multi-draw command can be made from a plan although the vertex stage reads the header
    /// words of a draw's own parameters: the stage's default block is the only thing that depends on them, its slot is
    /// one dynamic offset of the vertex group (`vs_default_at`; the pull uniform's is the other, see
    /// [`Context::plan_draw_slots`]), and one program stands for both stages (or the draw has no fragment stage), so one
    /// new slot per draw is all a draw needs.
    fn header_slot_replayable(&self, p: &Prepared, vs_prog: u32, fs_prog: Option<u32>, opts: &DrawOpts, mode: DrawMode) -> bool {
        p.header_words != 0
            && self.draw.batch.active
            && p.vs_default_at.is_some()
            && fs_prog.is_none_or(|f| f == vs_prog)
            && self.batch_can_plan(opts, mode)
    }

    /// The slots a draw of a plan has of its own, and the shader groups rebound at them:
    /// - a pulled draw's uniform record (first vertex, count, index offset, base vertex and instance: the record of the
    ///   draw the plain path would have made) and its vertex count;
    /// - when the vertex stage reads gl_BaseVertex / gl_BaseInstance / gl_DrawID, the default block with this draw's
    ///   values (what the plain path's `uniform_slot` makes: the block's contents, the header).
    /// Nothing else of the draw state depends on the draw's parameters.
    fn plan_draw_slots(&mut self, plan: &mut DrawPlan, base_vertex: i32, opts: &DrawOpts) -> GlResult<()> {
        let mut changed = false;
        if let Some(pull) = plan.pull.as_mut() {
            let vertex_count = pulled_vertex_count(&pull.cfg, opts.count);
            let params = pull.params.as_mut().expect("a planned pull keeps its uniform parameters");
            params.first = opts.first;
            params.count = opts.count;
            params.index_offset = if opts.index_type.is_some() { opts.indices.offset() as i64 } else { 0 };
            params.base_vertex = i64::from(opts.base_vertex);
            params.base_instance = i64::from(opts.base_instance);
            params.verts_per_instance = Some(vertex_count);
            let align = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment) as usize;
            // (A submit would release the plan's slots: the arena has the room the plan checked for, or the draw fails.)
            self.draw.share_locked = true;
            let at = self.arena_write_with_or_flush(PULL_UNIFORM_BYTES, align, |bytes| {
                bytes.fill(0);
                let _ = write_pull_uniform(bytes, 0, &*params);
            });
            self.draw.share_locked = false;
            let at = at?;
            pull.uniform_offset = at;
            pull.vertex_count = vertex_count;
            if let Some(i) = plan.prepared.vs_pull_at {
                plan.prepared.vs_offsets[i] = at as u32;
            }
            changed = true;
        }
        let words = plan.prepared.header_words;
        if words != 0 {
            let mut header = plan.header;
            if words & 1 != 0 {
                header[0] = base_vertex;
            }
            if words & 2 != 0 {
                header[1] = opts.base_instance as i32;
            }
            if words & 4 != 0 {
                header[2] = opts.draw_id as i32;
            }
            if header != plan.header || plan.indirect {
                plan.header = header;
                // (Nothing changes between the draws of one command: the first draw has synchronised the block's inputs.)
                let share = self.share_ref();
                let mut t = share.lock();
                self.draw.share_locked = true;
                let stride = if opts.instances == 1 { plan.prepared.records } else { 0 };
                let slot = self.default_slot(&mut t, plan.vs_prog, &header, super::stages::SlotSync::Preserved, stride);
                self.draw.share_locked = false;
                drop(t);
                plan.prepared.set_default_slot(slot?, true);
                plan.prepared.header = header;
                changed = true;
            }
        }
        if !changed {
            return Ok(());
        }
        let open = plan.pass_stamp == Some((self.stream.pass_serial(), self.stream.pass_command_count())) && self.stream.render_pass_open();
        if open {
            // The pass is as the plan left it: only the groups' offsets change, and the stamp follows the commands.
            self.update_single_plan_uniform_bindings(&plan.prepared);
            let commands = self.stream.pass_command_count();
            self.draw.pass.as_mut().expect("prepared draw pass").stream_cmds = commands;
            plan.pass_stamp = Some((self.stream.pass_serial(), commands));
        } else {
            plan.pass_stamp = None;
        }
        Ok(())
    }

    /// Starts the draws of a multi-draw command (the draws after the first repeat the first's draw state); the result is
    /// for [`Context::batch_end`].
    pub(crate) fn batch_begin(&mut self) -> bool {
        // A plain plan belongs to the independent-draw scope. The first draw of a multi-draw command must establish
        // the batch plan itself, even when the command follows a plain draw with identical GL state.
        self.draw.single_plan = None;
        std::mem::replace(&mut self.draw.batch.active, true)
    }

    pub(crate) fn batch_end(&mut self, was_active: bool) {
        self.draw.batch.active = was_active;
        self.draw.single_plan = None;
        if !was_active {
            self.draw.batch.plan = None;
        }
    }

    /// The index data of the draw (TS "indices" section): expanded fans / loops / polygon modes, converted 8-bit
    /// indices, client indices. `Ok(None)`: nothing to draw.
    #[allow(clippy::too_many_arguments)]
    fn plan_indices(&mut self, func: &str, mode: DrawMode, opts: &DrawOpts, vao: &super::VaoSnapshot, pulled: bool, needs_expansion: bool, polygon: GLenum, indexed: bool) -> GlResult<Option<IndexPlan>> {
        let mut ip = IndexPlan {
            format: None,
            buffer: None,
            offset: 0,
            first_index: 0,
            draw_count: opts.count,
            topology: topology_of(mode),
            use_indexed: indexed && !pulled,
            base_vertex: opts.base_vertex,
            first_vertex: opts.first,
        };
        if pulled {
            // Indices and vertices are fetched by the vertex shader.
            return Ok(Some(ip));
        }
        if needs_expansion {
            let mut src: Option<Vec<u32>> = None;
            if indexed {
                let client = match &opts.indices {
                    super::Indices::Client(b) => Some(b.clone()),
                    _ => None,
                };
                let ty = opts.index_type.unwrap_or(GL_UNSIGNED_INT);
                // Edge-masked draws (decomposed quads / polygons) keep one mask word per triangle after the indices.
                let with_masks = if opts.edge_mask && opts.indices.is_client() { opts.count + opts.count / 3 } else { opts.count };
                let s = self.read_indices(vao.element_buffer, client.as_deref(), ty, opts.indices.offset(), with_masks, func)?;
                match s {
                    Some(v) => src = Some(v),
                    None => return Ok(None),
                }
            }
            let masks: Option<Vec<u32>> = if opts.edge_mask {
                match (&opts.indices, &src) {
                    (_, Some(s)) if s.len() as i64 > opts.count => Some(s[opts.count as usize..].to_vec()),
                    _ => None,
                }
            } else {
                None
            };
            let src_idx = src.as_deref().map(|s| &s[..(opts.count as usize).min(s.len())]);
            let Some((indices, topology)) = self.expand_indices(mode, src_idx, opts.first, opts.count, polygon, masks.as_deref()) else { return Ok(None) };
            if indices.is_empty() {
                return Ok(None);
            }
            ip.topology = topology;
            let bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (b, o) = self.transient_write(&bytes, 4);
            ip.buffer = Some(b);
            ip.offset = o;
            ip.format = Some(IndexFormat::Uint32);
            ip.draw_count = indices.len() as i64;
            ip.use_indexed = true;
            ip.first_vertex = 0;
            if !indexed {
                ip.base_vertex = 0;
            }
            return Ok(Some(ip));
        }
        if !indexed {
            return Ok(Some(ip));
        }
        let ty = opts.index_type.unwrap_or(GL_UNSIGNED_INT);
        let size = super::types::index_size(Some(ty)) as u64;
        if size == 0 {
            return Err(GlError::invalid_enum(format!("{func}: invalid index type")));
        }
        let max = match size {
            1 => 0xffu32,
            2 => 0xffff,
            _ => 0xffff_ffff,
        };
        let restart = self.state.enabled(GL_PRIMITIVE_RESTART_FIXED_INDEX) == Some(true) || (self.primitive_restart_on() && self.state.raster.primitive_restart_index == max);
        match &opts.indices {
            super::Indices::Client(bytes) => {
                // Client-side indices (compatibility convenience).
                let n = opts.count as usize;
                let need = n * size as usize;
                if bytes.len() < need {
                    return Err(GlError::invalid_operation(format!("{func}: index range exceeds the client data")));
                }
                let data: Vec<u8>;
                if ty == GL_UNSIGNED_BYTE {
                    let mut conv: Vec<u16> = (0..n).map(|i| if restart && bytes[i] == 0xff { 0xffff } else { u16::from(bytes[i]) }).collect();
                    if n & 1 == 1 {
                        conv.push(0);
                    }
                    data = conv.iter().flat_map(|v| v.to_le_bytes()).collect();
                    ip.format = Some(IndexFormat::Uint16);
                } else {
                    let mut d = bytes[..need].to_vec();
                    d.resize(need.next_multiple_of(4), 0);
                    data = d;
                    ip.format = Some(if ty == GL_UNSIGNED_SHORT { IndexFormat::Uint16 } else { IndexFormat::Uint32 });
                }
                let (b, o) = self.transient_write(&data, 4);
                ip.buffer = Some(b);
                ip.offset = o;
            }
            other => {
                let eb = vao.element_buffer;
                if eb == 0 {
                    return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound")));
                }
                let off = other.offset();
                if off % size != 0 {
                    return Err(GlError::invalid_operation(format!("{func}: index offset must be a multiple of the index size")));
                }
                let (gpu_buf, bsize, shadow): (Option<(BufferId, u64)>, u64, Option<Vec<u8>>) = {
                    let t = self.share.lock();
                    match t.buffers.get(eb) {
                        Some(b) => (b.gpu(), b.size, if ty == GL_UNSIGNED_BYTE && b.shadow_valid && off + opts.count as u64 <= b.size { Some(b.shadow[off as usize..(off + opts.count as u64) as usize].to_vec()) } else { None }),
                        None => (None, 0, None),
                    }
                };
                let Some((gbuf, _)) = gpu_buf else {
                    return Err(GlError::invalid_operation(format!("{func}: element buffer has no storage")));
                };
                if opts.indirect.is_none() && off + opts.count as u64 * size > bsize {
                    return Err(GlError::invalid_operation(format!("{func}: index range exceeds the element buffer")));
                }
                if ty == GL_UNSIGNED_BYTE {
                    // WebGPU has no 8-bit indices: converted to 16 bits (the restart index 0xff becomes 0xffff).
                    let Some(sh) = shadow else {
                        // Converted on the GPU.
                        let me = match mode {
                            DrawMode::Points => GL_POINTS,
                            DrawMode::Lines => GL_LINES,
                            DrawMode::LineLoop => GL_LINE_LOOP,
                            DrawMode::LineStrip => GL_LINE_STRIP,
                            DrawMode::Triangles => GL_TRIANGLES,
                            DrawMode::TriangleStrip => GL_TRIANGLE_STRIP,
                            DrawMode::TriangleFan => GL_TRIANGLE_FAN,
                        };
                        return super::rewrite::draw_rewritten(self, func, me, DrawOpts { skip_accounting: true, ..opts.clone() }).map(|_| None);
                    };
                    let mut conv: Vec<u16> = sh.iter().map(|&b| if restart && b == 0xff { 0xffff } else { u16::from(b) }).collect();
                    if conv.len() & 1 == 1 {
                        conv.push(0);
                    }
                    let data: Vec<u8> = conv.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let (b, o) = self.transient_write(&data, 4);
                    ip.buffer = Some(b);
                    ip.offset = o;
                    ip.format = Some(IndexFormat::Uint16);
                    ip.first_index = 0;
                } else {
                    ip.buffer = Some(gbuf);
                    ip.format = Some(if ty == GL_UNSIGNED_SHORT { IndexFormat::Uint16 } else { IndexFormat::Uint32 });
                    ip.first_index = (off / size) as u32;
                }
            }
        }
        Ok(Some(ip))
    }

    /// Builds the uniform slots, the stage modules, the bindings, the bind groups and the pipeline of the draw
    /// under the share group's lock (TS: the middle of `drawBody`). `Ok(None)`: a stage cannot be bound, nothing is
    /// drawn.
    #[allow(clippy::too_many_arguments)]
    fn prepare_draw_state(
        &mut self,
        func: &str,
        mode: DrawMode,
        opts: &DrawOpts,
        vs_prog: u32,
        fs_prog: Option<u32>,
        targets: &DrawTargets,
        vin: &VertexInputs,
        pull: Option<&PullPlan>,
        header: &[i32; super::stages::HEADER_WORDS],
        ip: &IndexPlan,
        attached: &gpu::FxHashSet<TextureId>,
        polygon: GLenum,
    ) -> GlResult<Option<Prepared>> {
        let on = |c: &Context, cap| c.state.enabled(cap) == Some(true);
        // Room for this draw's arena uploads (the section below must not submit while it holds the lock). Not for the draw
        // that made room at its start: what it uploaded since (a pulled draw's record) is read by the commands it records.
        let own_room = self.draw.room_made && self.draw.draw_depth == 1;
        if self.stream.arena_remaining() < super::stages::ARENA_DRAW_RESERVE && !self.draw.transient_live && !own_room {
            self.submit();
        }
        self.draw.share_locked = true;
        let r = self.prepare_draw_state_locked(func, mode, opts, vs_prog, fs_prog, targets, vin, pull, header, attached, polygon, on(self, GL_SAMPLE_SHADING));
        self.draw.share_locked = false;
        let Some(st) = r? else { return Ok(None) };
        // (Outside the lock: the pipeline reads the active stages.)
        let Staged { vs_mod, fs_mod, mut vb, mut fb_bindings, color_targets, written, header_free, header_words, header, records, rec } = st;
        // The three keys side by side in one buffer: v:<vs layout>, f:<fs layout>, <vs layout>#<fs layout>.
        let mut keys = std::mem::take(&mut self.draw.key_scratch);
        keys.clear();
        keys.push_str("v:");
        keys.push_str(&vb.layout_key);
        let vs_end = keys.len();
        keys.push_str("f:");
        keys.push_str(&fb_bindings.layout_key);
        let fs_end = keys.len();
        keys.push_str(&vb.layout_key);
        keys.push('#');
        keys.push_str(&fb_bindings.layout_key);
        let (vs_lkey, rest) = keys.split_at(vs_end);
        let (fs_lkey, pl_key) = rest.split_at(fs_end - vs_end);
        let vs_bgl = self.bind_group_layout_of(&vb.entries, vs_lkey);
        let fs_bgl = self.bind_group_layout_of(&fb_bindings.entries, fs_lkey);
        let pl = self.pipeline_layout_of(&[vs_bgl.clone(), fs_bgl.clone()], pl_key);
        // -- pipeline
        let real_triangles = is_triangle_mode(mode) && polygon == GL_FILL;
        let topology = match pull {
            Some(p) => match pull_topology(&p.cfg) {
                PullTopology::TriangleList => PrimitiveTopology::TriangleList,
                PullTopology::LineList => PrimitiveTopology::LineList,
                PullTopology::PointList => PrimitiveTopology::PointList,
            },
            None => ip.topology,
        };
        // (Without a fragment shader the polygon slope varying of a pulled draw is at location 0, see `varying_extras`.)
        self.draw.po_slope_location = (fs_mod.is_none() && pull.is_some_and(|p| p.cfg.polygon_slope)).then_some(0);
        let pipeline = self.render_pipeline(
            &pl,
            pl_key,
            &vs_mod.module,
            fs_mod.as_ref().map(|m| &m.module),
            &vin.slots,
            topology,
            if pull.is_some() { None } else { ip.format },
            targets,
            &color_targets,
            real_triangles,
        );
        self.draw.po_slope_location = None;
        let vs_group = self.bind_group_of(&vs_bgl, vs_lkey, &vb.resources, &vb.res_key);
        let fs_group = self.bind_group_of(&fs_bgl, fs_lkey, &fb_bindings.resources, &fb_bindings.res_key);
        let res_hash = |k: &str| {
            if !template_check_on() {
                return 0;
            }
            use std::hash::{Hash, Hasher};
            let mut h = gpu::FxHasher::default();
            k.hash(&mut h);
            h.finish()
        };
        let (vs_res, fs_res) = (res_hash(&vb.res_key), res_hash(&fb_bindings.res_key));
        self.draw.key_scratch = keys;
        let _ = opts;
        let (vs_default_at, vs_pull_at) = (vb.default_at, vb.pull_at);
        let fs_default_at = fb_bindings.default_at;
        let vs_offsets = std::mem::take(&mut vb.dynamic_offsets);
        let fs_offsets = std::mem::take(&mut fb_bindings.dynamic_offsets);
        let (vs_ranges, fs_ranges) = (std::mem::take(&mut vb.ranges), std::mem::take(&mut fb_bindings.ranges));
        let no_template = vb.no_template || fb_bindings.no_template;
        self.recycle_bindings(vb);
        self.recycle_bindings(fb_bindings);
        Ok(Some(Prepared {
            pipeline,
            vs_group,
            vs_offsets,
            vs_default_at,
            vs_pull_at,
            fs_group,
            fs_offsets,
            fs_default_at,
            vs_ranges,
            fs_ranges,
            no_template,
            vs_res,
            fs_res,
            written,
            header_free,
            header_words,
            header,
            records,
            rec,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_draw_state_locked(
        &mut self,
        func: &str,
        mode: DrawMode,
        _opts: &DrawOpts,
        vs_prog: u32,
        fs_prog: Option<u32>,
        targets: &DrawTargets,
        vin: &VertexInputs,
        pull: Option<&PullPlan>,
        header: &[i32; super::stages::HEADER_WORDS],
        attached: &gpu::FxHashSet<TextureId>,
        polygon: GLenum,
        sample_shading_on: bool,
    ) -> GlResult<Option<Staged>> {
        let share = self.share_ref();
        let mut guard = share.lock();
        let t: &mut crate::share::ShareTables = &mut guard;
        let Some((vsl, fsl)) = self.stage_pair(t, vs_prog, fs_prog) else {
            return Err(GlError::invalid_operation(format!("{func}: the program is not linked")));
        };
        let vs_stage = vsl.stages.get(&ShaderStage::Vertex).cloned().ok_or_else(|| GlError::invalid_operation(format!("{func}: no vertex stage")))?;
        let fs_stage = fsl.as_ref().and_then(|l| l.stages.get(&ShaderStage::Fragment).cloned());
        // The header words of the draw's own parameters that the vertex stage does not read are zero: draws that differ
        // only in those share the uniform slot (and the bind groups that name it).
        let words = vs_stage.draw_header_words();
        let mut masked = *header;
        for (i, w) in masked.iter_mut().take(3).enumerate() {
            if words & (1 << i) == 0 {
                *w = 0;
            }
        }
        let header_free = words == 0;
        let header_words = words;
        let header = &masked;
        // -- shader modules
        let color_formats: Vec<_> = targets.colors.iter().map(|c| c.map(|c| c.format)).collect();
        let mut out_kinds = std::collections::BTreeMap::new();
        if let Some(l) = &fsl {
            frag_output_kinds(&l.frag_outputs, &mut out_kinds);
        }
        let (mut color_targets, output_cast) = color_targets_of(&color_formats, &out_kinds);
        let pull_cfg = pull.map(|p| &p.cfg);
        let clip_slots = i64::from(self.adapter.features().has(gpu::Feature::ClipDistances) && vs_stage.builtin_outputs.contains("gl_ClipDistance")) * 2
            + i64::from(mode == DrawMode::Points || (is_triangle_mode(mode) && polygon == GL_POINT));
        // A draw takes its varyings from the two layouts and this small key alone: the last ones are kept.
        let memo_key = fs_stage.as_deref().map(|fs| self.spill_key(fs, clip_slots, pull_cfg));
        let fsl_rc = fsl.as_ref();
        let memoized = memo_key.zip(fs_prog.and_then(|p| t.program_opt(p))).zip(fsl_rc).and_then(|((key, prog), fsl)| {
            let memo = prog.varyings_memo.borrow();
            let m = memo.as_ref().filter(|m| m.key == key && Rc::ptr_eq(&m.vsl, &vsl) && Rc::ptr_eq(&m.fsl, fsl))?;
            Some((m.varyings.clone(), m.extras.clone(), m.spilled, m.fit_key.clone(), m.extras_key.clone()))
        });
        let (varyings, extras, spilled, fit_k, ex_key) = match memoized {
            Some(m) => m,
            None => {
                let base = self.base_varyings(vs_prog, fs_prog, &vsl, &vs_stage, fs_stage.as_deref())?;
                let mut varyings = base.clone();
                let mut extras = self.varying_extras(&vs_stage, fs_stage.as_deref(), &varyings, pull_cfg, false);
                if let Some(fs) = &fs_stage {
                    varyings = self.fit_draw_varyings(&vs_stage, fs, &base, &extras, clip_slots, pull.is_some());
                    if !Rc::ptr_eq(&varyings, &base) && fit_key(&varyings) != fit_key(&base) {
                        extras = self.varying_extras(&vs_stage, Some(fs), &varyings, pull_cfg, false);
                    }
                }
                let spilled = spilled_varyings(&varyings).is_some();
                let fit_k: Rc<str> = fit_key(&varyings).into();
                let ex_key: Rc<str> = extras.key().into();
                if let (Some(key), Some(prog), Some(fsl)) = (memo_key, fs_prog.and_then(|p| t.program_opt(p)), fsl_rc) {
                    *prog.varyings_memo.borrow_mut() = Some(crate::programs::Locked::new(crate::programs::DrawVaryingsMemo {
                        vsl: vsl.clone(),
                        fsl: fsl.clone(),
                        key,
                        varyings: varyings.clone(),
                        extras: extras.clone(),
                        spilled,
                        fit_key: fit_k.clone(),
                        extras_key: ex_key.clone(),
                    }));
                }
                (varyings, extras, spilled, fit_k, ex_key)
            }
        };
        // Stages of different programs: the interface depends on both (e.g. a vertex-only program with the
        // fixed-function fragment stage, which other vertex stages feed differently). (Without a fragment stage, e.g.
        // the depth / stencil pass of the early tests emulation, the vertex stage writes no varyings: a module of its
        // own.)
        // Per-draw records of the default block (see `stages::DefaultSlot`): a plain draw whose fragment stage, if it reads
        // the block, is of the same program (it reads it through the vertex group's binding) and has a location left for
        // the record index.
        let records: Option<gl_shader::linker::DrawRecords> = (|| {
            if !self.draw.draw_records || pull.is_some() || spilled || self.draw.gpu_header.is_some() || _opts.indirect.is_some() {
                return None;
            }
            let size = vsl.default_block_size;
            let max_ubo = (self.adapter.limits().max_uniform_buffer_binding_size as i64).min(super::stages::RECORD_WINDOW as i64);
            if size <= 0 || gl_shader::linker::stage_module::default_block_in_storage(&vsl, Some(max_ubo)) {
                return None;
            }
            let count = (super::stages::RECORD_WINDOW as i64 / ((size + 15) / 16 * 16)).min(max_ubo / ((size + 15) / 16 * 16));
            if count < 4 {
                return None;
            }
            let location = match (&fs_stage, fs_prog) {
                (None, _) => None,
                (Some(fs), Some(fp)) if fp == vs_prog => Some(self.spare_varying_location(fs, &varyings, &extras, clip_slots)?),
                // (A fragment stage of another program binds its own block.)
                _ => None,
            };
            Some(gl_shader::linker::DrawRecords { count, location })
        })();
        let mut vary_key = match (&fs_stage, fs_prog) {
            (None, _) => "nofs".to_string(),
            (Some(_), Some(fp)) if fp == vs_prog => String::new(),
            (Some(_), Some(fp)) => {
                let gen = |p: u32| t.program_opt(p).map_or(0, |x| x.link_generation);
                format!("p{fp}g{}v{vs_prog}g{}", gen(fp), gen(vs_prog))
            }
            _ => String::new(),
        };
        vary_key.push_str(&fit_k);
        let clip_builtin = self.adapter.features().has(gpu::Feature::ClipDistances);
        let sample_shading = sample_shading_on && targets.samples > 1 && self.state.frag.min_sample_shading > 0.0;
        let vv = self.vertex_variant();
        // The options of a module are made only when it is not built yet.
        let make_vopts = || {
            let mut vopts = ModuleOptions {
                group: 0,
                vertex_inputs: Some(vin.formats.clone()),
                varyings: Some(varyings.clone()),
                pull: pull.map(|p| p.cfg.clone()),
                extras: Some(extras.clone()),
                clip_distances_builtin: clip_builtin,
                draw_records: records,
                ..ModuleOptions::default()
            };
            if let Some(a) = &vv.apply {
                a(&mut vopts);
            }
            vopts
        };
        let mut vs_key = std::mem::take(&mut self.draw.key_scratch);
        vs_key.clear();
        for part in [vin.key.as_str(), "|", &vary_key, "|", &ex_key, "|", &vv.key] {
            vs_key.push_str(part);
        }
        if let Some(r) = records {
            vs_key.push_str(&format!("|R{}@{}", r.count, r.location.unwrap_or(-1)));
        }
        let vs_mod = self.stage_module_with(t, vs_prog, ShaderStage::Vertex, make_vopts, &vs_key);
        self.draw.key_scratch = vs_key;
        let vs_mod = vs_mod?;
        self.draw.draw_fs_sample_mask = fs_stage.as_ref().is_some_and(|f| f.builtin_outputs.contains("gl_SampleMask"));
        // One program for both stages: the fragment stage reads the default block through the vertex group's binding (one
        // dynamic offset to set per draw whose uniforms changed, not two).
        let share_default = fs_prog == Some(vs_prog) && vs_mod.info.bindings.iter().any(|b| b.kind == gl_shader::linker::BindingKind::Default && b.binding == 0 && !b.storage);
        let fs_mod = if let (Some(fp), Some(fs)) = (fs_prog, &fs_stage) {
            let fs_records = records.filter(|r| share_default && r.location.is_some() && vs_mod.info.draw_records == r.count);
            let mut fopts = ModuleOptions { group: 1, color_targets: None, sample_shading, default_group: share_default.then_some(0), draw_records: fs_records, ..ModuleOptions::default() };
            let stages = ActiveStages { vs: Some(vs_prog), fs: Some(fp), ..ActiveStages::default() };
            let fv_key = self.fragment_variant(t, targets, &stages, Some(fs), &mut color_targets, &mut fopts);
            let mut key = std::mem::take(&mut self.draw.key_scratch);
            key.clear();
            for (i, c) in color_targets.iter().enumerate() {
                if i > 0 {
                    key.push(',');
                }
                super::util::push_int(&mut key, *c);
            }
            if let Some(c) = &output_cast {
                key.push_str(&format!("{c:?}"));
            }
            key.push('|');
            key.push_str(&vary_key);
            key.push('|');
            key.push_str(&ex_key);
            key.push_str(if sample_shading { "|true|" } else { "|false|" });
            if share_default {
                key.push_str("dg0|");
            }
            if let Some(r) = fs_records {
                key.push_str(&format!("R{}@{}|", r.count, r.location.unwrap_or(-1)));
            }
            key.push_str(&fv_key);
            // The rest of the options (copies of the draw's state) only when the module is built.
            let (ct, oc, vr, ex) = (&color_targets, &output_cast, &varyings, &extras);
            let make_fopts = move || {
                fopts.color_targets = Some(ct.clone());
                fopts.output_cast = oc.clone();
                fopts.varyings = Some(vr.clone());
                fopts.extras = Some(ex.clone());
                fopts.spill_words = spilled.then(|| vertex_record_spill_words(vr));
                fopts
            };
            let m = self.stage_module_with(t, fp, ShaderStage::Fragment, make_fopts, &key);
            self.draw.key_scratch = key;
            Some(m?)
        } else {
            None
        };
        // -- the default blocks: a record of the window being filled when both stages read it as records (or the fragment
        // stage is of another program or reads none) and the draw may be drawn from one (one instance, no instance-rate
        // vertex buffers); a block of its own otherwise
        let stride = ((vsl.default_block_size + 15) / 16 * 16) as u32;
        let records_ok = records.is_some_and(|r| {
            vs_mod.info.draw_records == r.count
                && match (&fs_mod, fs_prog) {
                    (Some(m), Some(fp)) if fp == vs_prog => m.info.draw_records == r.count,
                    _ => true,
                }
        }) && !vin.slots.iter().any(|s| s.step_instance);
        let records_stride = if records_ok { stride } else { 0 };
        let vs_slot = self.default_slot(t, vs_prog, header, super::stages::SlotSync::Full, if _opts.instances == 1 { records_stride } else { 0 })?;
        let vs_offset = vs_slot.offset;
        // (One program for both stages has one slot: a GPU-written command patches the header of one, not two.)
        let fs_offset = match fs_prog {
            Some(p) if p == vs_prog => vs_offset,
            Some(p) => self.uniform_slot(t, p, header)?,
            None => 0,
        };
        // -- bind groups
        let mut written: HashSet<u32> = HashSet::new();
        // The pipeline layout holds both groups: the default blocks and the pull parameters take dynamic uniform buffers (or the
        // default blocks storage buffers) of its limits, the blocks of buffer ranges share what is left.
        let dynamic = self.dynamic_buffers(2, 3, 2);
        // (Visible to the fragment stage only if its module declares the block: a binding visible to a stage counts against the
        // stage's uniform buffer limit, which a fragment shader with all the blocks it may have, and no uniform of the default
        // block, has no room left for.)
        self.draw.default_for_fragment = share_default && fs_mod.as_ref().is_some_and(|m| m.info.reads_default);
        let vb = self.stage_bindings_with(t, vs_prog, &vs_mod.info, gpu::shader_stage::VERTEX, vs_offset, &mut written, func, pull, attached, dynamic);
        self.draw.default_for_fragment = false;
        let vb = match vb? {
            Some(b) => b,
            None => return Ok(None),
        };
        self.draw.spill_source = if spilled { pull.and_then(|p| p.cache_buffer) } else { None };
        let fb_bindings = match (&fs_mod, fs_prog) {
            (Some(m), Some(fp)) => self.stage_bindings_with(t, fp, &m.info, gpu::shader_stage::FRAGMENT, fs_offset, &mut written, func, None, attached, dynamic)?,
            _ => None,
        };
        self.draw.spill_source = None;
        if fs_mod.is_some() && fb_bindings.is_none() {
            return Ok(None);
        }
        let fb_bindings = fb_bindings.unwrap_or_default();
        Ok(Some(Staged { vs_mod, fs_mod, vb, fb_bindings, color_targets, written, header_free, header_words, header: *header, records: records_stride, rec: vs_slot.rec }))
    }

    /// Records the pipeline, bind groups, dynamic state, buffers and the draw command into the open pass.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn record_draw(&mut self, targets: &DrawTargets, p: &Prepared, vin: &VertexInputs, pull: Option<&PullPlan>, ip: &IndexPlan, instances: i64, base_instance: u32, expanded_not_indexed: bool, native_args: Option<(BufferId, u64)>) -> GlResult<bool> {
        let pipeline_id = p.pipeline.id();
        let r = self.with_pass(|c, info| -> bool {
            if info.pipeline != Some(pipeline_id) {
                // (The bind groups set in the pass stay set across pipelines in WebGPU: a group already set at its index
                // with the offsets this draw needs is not set again.)
                c.pass_cmd(info, Command::SetRenderPipeline(pipeline_id));
                info.pipeline = Some(pipeline_id);
            }
            if info.bind_groups[0] != Some(p.vs_group) || info.bind_offsets[0] != p.vs_offsets {
                c.pass_cmd(info, Command::SetBindGroup { index: 0, group: p.vs_group, dynamic_offsets: p.vs_offsets.clone() });
                info.bind_groups[0] = Some(p.vs_group);
                info.bind_offsets[0].clone_from(&p.vs_offsets);
            }
            if info.bind_groups[1] != Some(p.fs_group) || info.bind_offsets[1] != p.fs_offsets {
                c.pass_cmd(info, Command::SetBindGroup { index: 1, group: p.fs_group, dynamic_offsets: p.fs_offsets.clone() });
                info.bind_groups[1] = Some(p.fs_group);
                info.bind_offsets[1].clone_from(&p.fs_offsets);
            }
            // -- dynamic state
            if !c.apply_dynamic_state(info, targets) {
                return false;
            }
            for (i, s) in vin.slots.iter().enumerate() {
                let k = Some((s.buffer, s.offset));
                if info.vertex_buffers.get(i) != Some(&k) {
                    c.pass_cmd(info, Command::SetVertexBuffer { slot: i as u32, buffer: s.buffer, offset: s.offset, size: None });
                    if info.vertex_buffers.len() <= i {
                        info.vertex_buffers.resize(i + 1, None);
                    }
                    info.vertex_buffers[i] = k;
                }
            }
            if let (true, Some(buf), Some(fmt)) = (ip.use_indexed, ip.buffer, ip.format) {
                let k = Some((buf, fmt, ip.offset));
                if info.index_buffer != k {
                    c.pass_cmd(info, Command::SetIndexBuffer { buffer: buf, format: fmt, offset: ip.offset, size: None });
                    info.index_buffer = k;
                }
            }
            // -- draw
            let inst = u32_sat(instances);
            // (A draw bound to a per-draw record draws one instance, the record its first: see `stages::DefaultSlot`.)
            let first_instance = p.rec.unwrap_or(base_instance);
            debug_assert!(p.rec.is_none() || (instances == 1 && pull.is_none() && native_args.is_none()));
            if let Some((args, offset)) = pull.and_then(|pl| pl.indirect_args) {
                c.pass_cmd(info, Command::DrawIndirect { buffer: args, offset });
            } else if let Some(pl) = pull {
                c.pass_cmd(info, Command::Draw { vertex_count: u32_sat(pl.vertex_count), instance_count: inst, first_vertex: 0, first_instance: base_instance });
            } else if let Some((args, offset)) = native_args {
                if ip.use_indexed {
                    c.pass_cmd(info, Command::DrawIndexedIndirect { buffer: args, offset });
                } else {
                    c.pass_cmd(info, Command::DrawIndirect { buffer: args, offset });
                }
            } else if ip.use_indexed {
                c.pass_cmd(
                    info,
                    Command::DrawIndexed {
                        index_count: u32_sat(ip.draw_count),
                        instance_count: inst,
                        first_index: ip.first_index,
                        base_vertex: if expanded_not_indexed { 0 } else { ip.base_vertex },
                        first_instance,
                    },
                );
            } else {
                c.pass_cmd(info, Command::Draw { vertex_count: u32_sat(ip.draw_count), instance_count: inst, first_vertex: u32_sat(ip.first_vertex), first_instance });
            }
            info.draws += 1;
            true
        });
        Ok(r.unwrap_or(false))
    }
}

/// Draw templates kept before the first sweep of the table (`DrawState::templates`, `Context::template_sweep`).
const TEMPLATES: usize = 4096;
/// The most draw templates a table grows to (see `Context::template_sweep`).
const TEMPLATES_MAX: usize = 16384;

/// `TWILIGHT_TEMPLATE_CHECK=1`: a draw with a template is prepared in full anyway, and the plan it prepares is compared
/// with the template (differences are printed: what the template's key misses).
fn template_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_TEMPLATE_CHECK").is_some_and(|v| v != "0"))
}

/// The arguments of a draw command a template replays.
#[derive(Clone, Copy)]
pub(crate) enum TemplateDraw {
    Arrays { first: i32, count: i32, instances: i32, base_instance: u32 },
    Elements { count: i32, ty: GLenum, offset: u64, instances: i32, base_vertex: i32, base_instance: u32 },
}

/// The templates' keys to their slots (see `DrawState::templates`), hashed by [`KeyHasher`].
pub(crate) type TemplateMap = std::collections::HashMap<Vec<u32>, u32, std::hash::BuildHasherDefault<KeyHasher>>;

/// The hasher of the templates' keys: long slices of words (a key holds a few hundred bytes), hashed four words at a time in
/// four independent lanes (where a word-serial hash waits on each multiply), then mixed.
#[derive(Default, Clone, Copy)]
pub(crate) struct KeyHasher {
    lanes: [u64; 4],
    len: u64,
}

impl std::hash::Hasher for KeyHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x9e37_79b9_7f4a_7c15;
        let word = |b: &[u8]| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let mut blocks = bytes.chunks_exact(32);
        for b in &mut blocks {
            for (i, l) in self.lanes.iter_mut().enumerate() {
                *l = (l.rotate_left(23) ^ word(&b[i * 8..])).wrapping_mul(K);
            }
        }
        let rest = blocks.remainder();
        let mut words = rest.chunks_exact(8);
        for (i, w) in (&mut words).enumerate() {
            self.lanes[i] = (self.lanes[i].rotate_left(23) ^ word(w)).wrapping_mul(K);
        }
        let mut tail = 0u64;
        for (i, &b) in words.remainder().iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        self.lanes[3] = (self.lanes[3].rotate_left(23) ^ tail).wrapping_mul(K);
        self.len = self.len.wrapping_add(bytes.len() as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.lanes[0] = (self.lanes[0] ^ i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    #[inline]
    fn finish(&self) -> u64 {
        let [a, b, c, d] = self.lanes;
        let mut x = a ^ b.rotate_left(17) ^ c.rotate_left(31) ^ d.rotate_left(47) ^ self.len;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^ (x >> 33)
    }
}

/// Fingerprints of `Context::state` kept for templates to share (see `DrawState::state_fp_seen`).
const STATE_FPS_KEPT: usize = 1024;

/// How a template key is built: in a nested draw of the compatibility layer (from its vertex array, see
/// `Context::draw_from_template_nested`), for a draw with client-side indices (uploaded by each replay).
#[derive(Clone, Copy, Default)]
pub(crate) struct KeyMode {
    pub nested: bool,
    pub client_indices: bool,
}

impl KeyMode {
    fn word(self) -> u32 {
        u32::from(self.nested) | u32::from(self.client_indices) << 1
    }
}

/// Where an enabled vertex attribute a template reads its data from.
#[derive(Clone, Copy)]
pub(crate) enum InputData<'a> {
    /// A buffer object (its name).
    Buffer(u32),
    /// The compatibility layer's copy of client memory, and the first binding of the vertex array with the same copy.
    Client(&'a std::sync::Arc<[u8]>, u32),
    /// Neither (a client address in the bound vertex array, or no binding).
    None,
}

/// An enabled vertex attribute of the vertex array a template reads (see `Context::template_slot_input`).
#[derive(Clone, Copy)]
pub(crate) struct SlotInput<'a> {
    pub size: i32,
    pub ty: GLenum,
    pub normalized: bool,
    pub integer: bool,
    pub long: bool,
    pub relative_offset: u32,
    pub binding: u32,
    pub offset: i64,
    pub stride: i32,
    pub divisor: u32,
    pub src: InputData<'a>,
}

/// What the key of a draw template needs of the current program (see `Context::template_key`), kept per program in
/// `DrawState::template_programs` for its link and resource versions (and the state generations: a program deleted
/// and made again under its name moves them).
pub(crate) struct TemplateProgram {
    link_generation: u64,
    resource_version: u64,
    /// The program can have templates: linked, a vertex and a fragment shader of its own, no images, storage blocks,
    /// atomic counters, buffer textures or bindless units.
    eligible: bool,
    /// The vertex inputs the key holds, in order: (location, vertex array slot) of each location of each input (once
    /// per location and named slot).
    inputs: Vec<(u32, usize)>,
    /// (unit, target) of each sampler.
    samplers: Vec<(i64, GLenum)>,
    uniform_blocks: usize,
}

impl TemplateProgram {
    fn of(p: &crate::programs::Program) -> TemplateProgram {
        let mut m = TemplateProgram { link_generation: p.link_generation, resource_version: p.resource_version, eligible: false, inputs: Vec::new(), samplers: Vec::new(), uniform_blocks: 0 };
        // (The executable the draw uses: a failed relink keeps the last successful one, `layout`, while `link_status`
        // turns false; draws go on with that executable, and so may its templates.)
        let Some(l) = p.layout.as_ref() else { return m };
        m.eligible = l.stages.len() == 2
            && l.stages.contains_key(&ShaderStage::Vertex)
            && l.stages.contains_key(&ShaderStage::Fragment)
            && l.images.is_empty()
            && l.storage_blocks.is_empty()
            && l.atomic_counter_buffers.is_empty()
            && l.samplers.iter().all(|s| s.ty.dim != gl_shader::types::SamplerDim::Buffer && s.unit >= 0 && s.unit < gl_shader::types_layout::BINDLESS_UNIT_BASE);
        if !m.eligible {
            return m;
        }
        let facts = super::vertex_input::attr_facts_of(p, l);
        let mut seen: Vec<(i64, i64)> = Vec::new();
        for a in facts.facts.iter() {
            for kk in 0..a.locations {
                let loc = a.location + kk;
                if seen.contains(&(loc, a.slot.unwrap_or(-1))) {
                    continue;
                }
                seen.push((loc, a.slot.unwrap_or(-1)));
                m.inputs.push((loc as u32, a.slot.unwrap_or(loc).max(0) as usize));
            }
        }
        m.samplers = l.samplers.iter().map(|s| (s.unit, crate::mappings::sampler_target(s.ty.dim.as_str(), s.ty.arrayed, s.ty.ms))).collect();
        m.uniform_blocks = l.uniform_blocks.len();
        m
    }
}

impl Context {
    /// What a draw template needs besides its key: no draw-scoped emulation in progress, nothing the application writes
    /// without commands (persistent or pinned mappings, other contexts), no query or transform feedback, one program with
    /// both stages of its own, and in the compatibility profile a draw the legacy hooks pass on as it is (no client
    /// arrays, immediate mode, display list, legacy primitive or polygon mode). `nested`: asked inside the draw (when it
    /// is captured), else at the start of the command.
    fn template_scope_ok(&self, mode_enum: GLenum, index_type: Option<GLenum>, nested: bool) -> bool {
        let d = &self.draw;
        // (A draw a compatibility override passes on with its own vertex array is made one level down: its arrays
        // copy those of the bound vertex array, which the key holds.)
        let overridden = nested && self.is_compat() && self.compat.imm.legacy_depth == 1 && self.compat.imm.draw_override.is_some();
        let fetch = nested && self.template_fetch_level();
        // (The outer draw of an override counts in `api_depth` only: `draw_depth` counts from its pre-draw hook on.)
        let depth = u32::from(nested) + u32::from(overridden) + u32::from(fetch);
        if !d.templates_enabled
            || d.api_depth != depth
            || d.draw_depth != u32::from(nested) + u32::from(fetch)
            || d.batch.active
            || d.transient_live
            || d.bindless_pass_index.is_some()
            || d.in_stencil_split
            || d.gpu_header.is_some()
            || d.logic_op_redirect.is_some()
            || d.early_tests_redirect.is_some()
            || d.default_split.is_some()
            || d.layer_override.is_some()
            || d.ms_sample.is_some()
            || d.internal_depth != 0
            || d.legacy_raster.is_some()
            || !d.atomic_unpack.is_empty()
        {
            return false;
        }
        // (Persistent mappings are uploaded before each submit, by the full path as well: nothing per draw.)
        // (Occlusion queries count through the pass: `begin_pass` opens and ends their slots, for replays too. The key
        // tells draws inside one from the others: the full path redirects some of them, see `template_key`.)
        if self.has_pinned_buffers()
            || self.draw_query_active_counted()
            || self.queries.conditional.is_some()
            || self.xfb_draw_state().active
            || self.programs.current_pipeline != 0
            || self.programs.current_program == 0
        {
            return false;
        }
        // (As `single_can_plan`: strips and primitive restart are resolved per draw.)
        if index_type.is_some() && (matches!(mode_enum, GL_LINE_STRIP | GL_TRIANGLE_STRIP) || self.restart_value(index_type).is_some()) {
            return false;
        }
        if self.is_compat() {
            let imm = &self.compat.imm;
            if imm.capture.is_some() || imm.sources.is_some() || (!overridden && (imm.draw_override.is_some() || imm.legacy_depth != 0)) || imm.imm.is_some() {
                return false;
            }
            if crate::compat::legacy_vertex_types::is_legacy_mode(mode_enum) || mode_enum == GL_TRIANGLE_LIST_SUN || self.polygon_modes().iter().any(|&m| m != GL_FILL) {
                return false;
            }
        }
        true
    }

    /// Whether the draw being made is the one draw of a depth-only framebuffer fetch that reads the depth attachment
    /// itself, bound read-only (`fetch_depth_read_only`, EXT_depth_bounds_test / depth fetch with no depth or stencil
    /// write): made one level below the command's draw, but what decided it is the key's (the program, the framebuffer
    /// and its attachments, the state's fingerprint), and what it adds to the draw is in its plan (the read-only pass of
    /// its targets, the depth view in its fragment bind group, the fetch variant of its pipeline). So it is a template:
    /// a replay draws it as the full path would. (Not one of a primitive-ordered fetch: a draw per primitive.)
    fn template_fetch_level(&self) -> bool {
        self.draw.fetch_state.as_ref().is_some_and(|f| f.read_only_depth && !f.discard) && !self.draw.in_primitive_order
    }

    /// `TWILIGHT_PLAN_LOG`: the first condition of [`Context::template_scope_ok`] (at the start of a command) that keeps
    /// a draw from having a template, or "eligible".
    fn template_refusal(&self, mode_enum: GLenum, index_type: Option<GLenum>, nested: bool) -> &'static str {
        let d = &self.draw;
        let overridden = nested && self.is_compat() && self.compat.imm.legacy_depth == 1 && self.compat.imm.draw_override.is_some();
        let fetch = nested && self.template_fetch_level();
        let depth = u32::from(nested) + u32::from(overridden) + u32::from(fetch);
        let checks: [(bool, &'static str); 19] = [
            (!d.templates_enabled, "templates off"),
            (d.api_depth != depth || d.draw_depth != u32::from(nested) + u32::from(fetch), "nested"),
            (d.batch.active, "batch"),
            (d.transient_live, "transient"),
            (d.bindless_pass_index.is_some() || d.gpu_header.is_some(), "bindless / gpu header"),
            (d.in_stencil_split, "stencil split"),
            (d.logic_op_redirect.is_some() || d.early_tests_redirect.is_some(), "redirect"),
            (d.default_split.is_some() || d.layer_override.is_some() || d.ms_sample.is_some(), "split / layer / sample"),
            (d.internal_depth != 0 || d.legacy_raster.is_some(), "internal / legacy raster"),
            (!d.atomic_unpack.is_empty(), "atomic unpack"),
            (self.has_pinned_buffers(), "pinned buffers"),
            // (Occlusion queries count through the pass: `begin_pass` opens and ends their slots, for replays too.)
            (self.draw_query_active_counted() || self.queries.conditional.is_some(), "query"),
            (self.xfb_draw_state().active, "transform feedback"),
            (self.programs.current_pipeline != 0, "program pipeline"),
            (self.programs.current_program == 0, "no program"),
            (index_type.is_some() && (matches!(mode_enum, GL_LINE_STRIP | GL_TRIANGLE_STRIP) || self.restart_value(index_type).is_some()), "strip / restart"),
            (self.is_compat() && (self.compat.imm.capture.is_some() || self.compat.imm.sources.is_some() || (!overridden && (self.compat.imm.draw_override.is_some() || self.compat.imm.legacy_depth != 0)) || self.compat.imm.imm.is_some()), "compat immediate / list"),
            (self.is_compat() && (crate::compat::legacy_vertex_types::is_legacy_mode(mode_enum) || mode_enum == GL_TRIANGLE_LIST_SUN), "legacy mode"),
            (self.is_compat() && self.polygon_modes().iter().any(|&m| m != GL_FILL), "polygon mode"),
        ];
        checks.iter().find(|c| c.0).map_or("eligible", |c| c.1)
    }

    /// The key of the draw command's template, into `DrawState::template_key`: the state generation, the program, the
    /// vertex array and its element buffer, the draw framebuffer, mode, index type and polygon mode, and what the
    /// program's sampler units (every target and the sampler object) and uniform block binding points bind. `false`:
    /// the program has no template (images, storage blocks, atomic counters, buffer textures, bindless units, or other
    /// stages than a vertex and a fragment shader).
    /// [`Context::template_key`], or the key of the last draw when only key-neutral commands ran since and it was built
    /// for the same generations, program, framebuffer, mode and index type (`DrawState::key_reused`).
    fn template_key_cached(&mut self, mode_enum: GLenum, index_type: Option<GLenum>, km: KeyMode) -> bool {
        let g = self.draw.state_gen;
        let sg = if self.share.has_shared_contexts() { self.share.template_gen() } else { 0 };
        let e = self.draw.default_fb_epoch;
        let inputs = [
            g as u32, (g >> 32) as u32, sg as u32, (sg >> 32) as u32, self.programs.current_program, self.framebuffers.draw, mode_enum,
            index_type.unwrap_or(0), e as u32, (e >> 32) as u32, self.vertex.bound, self.draw.draw_depth as u32, km.word(),
        ];
        // (A nested draw's vertex array is the compatibility layer's of this draw: its key is built each time.)
        if !self.draw.key_dirty && !km.nested {
            if let Some((memo, ok)) = self.draw.key_memo {
                if memo == inputs {
                    self.draw.key_reused = true;
                    return ok;
                }
            }
        }
        self.draw.key_reused = false;
        self.draw.key_slot = None;
        let ok = self.template_key(mode_enum, index_type, km);
        self.draw.key_dirty = km.nested;
        self.draw.key_memo = Some((inputs, ok));
        ok
    }

    fn template_key(&mut self, mode_enum: GLenum, index_type: Option<GLenum>, km: KeyMode) -> bool {
        let mut k = std::mem::take(&mut self.draw.template_key);
        k.clear();
        let g = self.draw.state_gen;
        // (With other contexts in the group: theirs, which move it, see `Context::move_template_gen`.)
        let sg = if self.share.has_shared_contexts() { self.share.template_gen() } else { 0 };
        let gen = [g as u32, (g >> 32) as u32, sg as u32, (sg >> 32) as u32];
        let prog = self.programs.current_program;
        let fb = self.framebuffers.draw;
        k.extend_from_slice(&gen);
        k.extend_from_slice(&[prog, fb, mode_enum, index_type.unwrap_or(0), self.state.raster.polygon_mode, km.word()]);
        // Whether an occlusion query is active (the draws of programs with early fragment tests are redirected then).
        k.push(u32::from(self.draw_query_active()));
        if let Some(f) = self.framebuffers.get(fb) {
            k.extend(f.draw_buffers.iter().copied());
            // The attachments: which ones exist, then theirs.
            let mut present = 0u32;
            for (i, a) in f.color.iter().chain([&f.depth, &f.stencil]).enumerate() {
                present |= u32::from(a.is_some()) << i;
            }
            k.push(present);
            for a in f.color.iter().chain([&f.depth, &f.stencil]).filter(|a| a.is_some()) {
                crate::framebuffers::Attachment::key_words(a, &mut k);
            }
        }
        if fb == 0 {
            // The buffers of the default framebuffer (a swap may exchange them, a present resize them): their views and
            // size. (Not the swaps themselves: buffers that stay keep their templates.)
            self.with_default_draw(|d| {
                let id = |v: gpu::TextureViewId| [v.raw()];
                k.extend_from_slice(&[d.width, d.height]);
                for b in &d.bufs {
                    match b {
                        Some(c) => {
                            k.push(1 | u32::from(c.resolve.is_some()) << 1 | u32::from(c.srgb.is_some()) << 2 | u32::from(c.emu.is_some()) << 3);
                            k.extend_from_slice(&id(c.view));
                            if let Some((_, r)) = c.resolve {
                                k.extend_from_slice(&id(r));
                            }
                            if let Some((v, r)) = c.srgb {
                                k.extend_from_slice(&id(v));
                                k.extend_from_slice(&id(r.unwrap_or(v)));
                            }
                            if let Some(e) = &c.emu {
                                k.push(e.len() as u32);
                                k.extend_from_slice(&id(e.first().copied().unwrap_or(c.view)));
                            }
                        }
                        None => k.push(0),
                    }
                }
                match d.depth_stencil {
                    Some((_, v)) => {
                        k.push(1 | u32::from(d.depth_emu.is_some()) << 1);
                        k.extend_from_slice(&id(v));
                        if let Some(e) = &d.depth_emu {
                            k.push(e.len() as u32);
                            k.extend_from_slice(&id(e.first().copied().unwrap_or(v)));
                        }
                    }
                    None => k.push(0),
                }
            });
        }
        if self.draw.state_dirty {
            let mut fp = Vec::with_capacity(self.draw.state_fp.len().max(256));
            self.state.fingerprint(&mut fp);
            if *fp != *self.draw.state_fp {
                use std::hash::{Hash, Hasher};
                let mut h = gpu::FxHasher::default();
                fp.hash(&mut h);
                let hash = h.finish();
                self.draw.state_fp_hash = hash;
                // (One shared copy per fingerprint: a template made in a state seen before compares it by pointer.)
                let d = &mut self.draw;
                match d.state_fp_seen.get(&hash).filter(|a| ***a == *fp) {
                    Some(a) => d.state_fp = a.clone(),
                    None => {
                        if d.state_fp_seen.len() >= STATE_FPS_KEPT {
                            d.state_fp_seen.clear();
                        }
                        let a: std::sync::Arc<[u32]> = std::sync::Arc::from(fp);
                        d.state_fp_seen.insert(hash, a.clone());
                        d.state_fp = a;
                    }
                }
            }
            self.draw.state_dirty = false;
        }
        k.extend_from_slice(&[self.draw.state_fp_hash as u32, (self.draw.state_fp_hash >> 32) as u32]);
        // The facts of the program the key needs (fixed while its link and resource versions and the state generations
        // are those of then).
        if self.draw.template_programs_gen != gen {
            self.draw.template_programs.clear();
            self.draw.template_programs_gen = gen;
        }
        let mut memo = std::mem::take(&mut self.draw.template_programs);
        let ok = {
            let share = self.share_ref();
            let t = share.lock();
            // (Buffer names: a replay binds their GPU buffers of now, see `template_move_vertex_inputs`. Client indices
            // are uploaded by each replay.)
            k.push(if km.client_indices { 0 } else { self.template_element_buffer(km.nested) });
            match t.program_opt(prog) {
                None => false,
                Some(p) => {
                    if memo.get(&prog).is_none_or(|m| m.link_generation != p.link_generation || m.resource_version != p.resource_version) {
                        memo.insert(prog, TemplateProgram::of(p));
                    }
                    let facts = &memo[&prog];
                    facts.eligible && self.template_key_bindings(&t, p, facts, km.nested, &mut k)
                }
            }
        };
        self.draw.template_programs = memo;
        self.draw.template_key = k;
        ok
    }

    /// Whether the draw being made is a nested draw of the compatibility layer drawing from its own vertex array (client
    /// arrays copied for the draw, see `compat/client_draw.rs`).
    pub(crate) fn template_nested_view(&self) -> bool {
        self.is_compat() && self.compat.imm.legacy_depth == 1 && self.compat.imm.draw_override.is_some()
    }

    /// Vertex array slot `slot` as a template reads it (`None`: disabled): of the bound vertex array, or with `nested` of
    /// the compatibility layer's vertex array of the draw.
    pub(crate) fn template_slot_input(&self, slot: usize, nested: bool) -> Option<SlotInput<'_>> {
        if nested {
            let v = self.override_vao_ref()?;
            let a = v.attribs.get(slot).filter(|a| a.enabled)?;
            let Some(b) = v.bindings.get(a.binding as usize) else {
                return Some(SlotInput { size: a.size, ty: a.ty, normalized: a.normalized, integer: a.integer, long: a.long, relative_offset: a.relative_offset, binding: a.binding, offset: 0, stride: 0, divisor: 0, src: InputData::None });
            };
            let src = match &b.client {
                Some(c) => {
                    let first = v.bindings.iter().position(|x| x.client.as_ref().is_some_and(|y| std::sync::Arc::ptr_eq(y, c))).unwrap_or(a.binding as usize);
                    InputData::Client(c, first as u32)
                }
                None if b.buffer != 0 => InputData::Buffer(b.buffer),
                None => InputData::None,
            };
            return Some(SlotInput { size: a.size, ty: a.ty, normalized: a.normalized, integer: a.integer, long: a.long, relative_offset: a.relative_offset, binding: a.binding, offset: b.offset as i64, stride: b.stride, divisor: b.divisor, src });
        }
        let v = self.vertex.current_vao();
        let a = v.attribs.get(slot).filter(|a| a.enabled)?;
        let b = v.bindings.get(a.binding as usize);
        let src = match b {
            Some(b) if b.client == 0 && b.buffer != 0 => InputData::Buffer(b.buffer),
            _ => InputData::None,
        };
        let (offset, stride, divisor) = b.map_or((0, 0, 0), |b| (b.offset, b.stride, b.divisor));
        Some(SlotInput { size: a.size, ty: a.ty, normalized: a.normalized, integer: a.integer, long: a.long, relative_offset: a.relative_offset, binding: a.binding, offset, stride, divisor, src })
    }

    /// The element array buffer a template's draw reads (of the bound vertex array, or with `nested` of the
    /// compatibility layer's).
    fn template_element_buffer(&self, nested: bool) -> u32 {
        if nested {
            self.vao_element_buffer()
        } else {
            self.vertex.current_vao().element_buffer
        }
    }

    /// The part of [`Context::template_key`] the program's inputs, samplers and uniform blocks read, from `facts` (the
    /// program `p`'s): the vertex array as far as the program reads it (per input location its attribute and binding:
    /// buffer name, stride, divisor, offset modulo 4, as a replay moves the template's vertex buffers with the binding
    /// offsets; or the kind of its current value), per sampler its unit, the texture bound to the unit for the
    /// sampler's target with its parameters (`Texture::params_id`) and the sampler object, per uniform block its
    /// binding point and buffer. `false`: a location without a buffer or a texture of an alias group.
    fn template_key_bindings(&self, t: &crate::share::ShareTables, p: &crate::programs::Program, facts: &TemplateProgram, nested: bool, k: &mut Vec<u32>) -> bool {
        for &(loc, slot) in &facts.inputs {
            match self.template_slot_input(slot, nested) {
                None => {
                    let kind = match self.draw_current_attrib(slot).as_32bit().0 {
                        super::vxq_hooks::CurrentKind::Sint => 1,
                        super::vxq_hooks::CurrentKind::Uint => 2,
                        _ => 0,
                    };
                    k.extend_from_slice(&[loc, slot as u32, 0, kind]);
                }
                Some(at) => {
                    let flags = u32::from(at.normalized) | u32::from(at.integer) << 1 | u32::from(at.long) << 2;
                    match at.src {
                        InputData::Buffer(name) => {
                            if t.buffers.get(name).and_then(|x| x.gpu()).is_none() {
                                return false;
                            }
                            k.extend_from_slice(&[loc, slot as u32, 1, at.size as u32, at.ty, flags, at.relative_offset, at.binding]);
                            k.extend_from_slice(&[name, at.stride as u32, at.divisor, (at.offset.max(0) & 3) as u32]);
                        }
                        // The compatibility layer's copy of client memory (a nested draw): uploaded by each replay, keyed
                        // by its layout and the first binding of the same copy (the attributes a vertex buffer slot reads).
                        InputData::Client(_, group) => {
                            k.extend_from_slice(&[loc, slot as u32, 2, at.size as u32, at.ty, flags, at.relative_offset, at.binding]);
                            k.extend_from_slice(&[group, at.stride as u32, at.divisor, at.offset as u32, (at.offset >> 32) as u32]);
                        }
                        InputData::None => return false,
                    }
                }
            }
        }
        let mut ok = true;
        for &(unit, target) in &facts.samplers {
            // A texture of an alias group (views of other formats of one storage) is synchronized per draw by the full
            // path (`prepare_buffered_images`): no template samples one.
            let tex = self.unit_texture(t, unit, target);
            if tex.is_some_and(|x| x.alias.is_some()) {
                ok = false;
            }
            let u = unit as usize;
            k.extend_from_slice(&[unit as u32, self.textures.bound_name(u, target), self.textures.sampler_name(u), tex.map_or(0, |x| x.params_id)]);
        }
        for i in 0..facts.uniform_blocks {
            let bp = p.ubo_bindings.get(i).copied().unwrap_or(-1);
            k.push(bp as u32);
            match self.indexed_buffer(t, GL_UNIFORM_BUFFER, bp) {
                // (Not the offset: a replay binds the range at the offset of now, see `template_move_ranges`.)
                Some((b, buf)) => {
                    let gid = buf.gpu().map_or(0, |(g, _)| g.raw());
                    k.extend_from_slice(&[b.name, gid, b.size as u32, (b.size >> 32) as u32]);
                }
                None => k.push(u32::MAX),
            }
        }
        ok
    }

    /// Makes room in a full template table: keeps the templates of the state generations of now that were captured or
    /// replayed since the last sweep (those of other generations can never be found again), drops the others, and lets
    /// the table grow to twice what it kept (a frame's draws may need more than `TEMPLATES`); when more than half of
    /// `TEMPLATES_MAX` would be kept, drops all. The slots are numbered anew.
    fn template_sweep(&mut self) {
        let g = self.draw.state_gen;
        let sg = if self.share.has_shared_contexts() { self.share.template_gen() } else { 0 };
        let gen = [g as u32, (g >> 32) as u32, sg as u32, (sg >> 32) as u32];
        let d = &mut self.draw;
        let sweep = d.template_sweep;
        let mut keys: TemplateMap = Default::default();
        let mut plans = Vec::new();
        let mut used = Vec::new();
        for (k, i) in d.templates.drain() {
            let i = i as usize;
            if k.get(..4) != Some(&gen[..]) || d.template_used.get(i) != Some(&sweep) {
                continue;
            }
            if let Some(p) = d.template_plans.get_mut(i).and_then(Option::take) {
                keys.insert(k, plans.len() as u32);
                plans.push(Some(p));
                used.push(sweep);
            }
        }
        if keys.len() > TEMPLATES_MAX / 2 {
            crate::planlog::template_lookup("table full: cleared");
            keys.clear();
            plans.clear();
            used.clear();
        } else {
            crate::planlog::template_lookup("table full: swept");
        }
        d.template_cap = (keys.len() * 2).clamp(TEMPLATES, TEMPLATES_MAX);
        d.templates = keys;
        d.template_plans = plans;
        d.template_used = used;
        d.template_sweep += 1;
        d.template_epoch += 1;
    }

    /// Puts a replayed plan back into its slot (unless the templates were cleared since it was taken).
    fn template_put(&mut self, slot: u32, epoch: u64, p: Box<DrawPlan>) {
        if self.draw.template_epoch == epoch {
            if let Some(s) = self.draw.template_plans.get_mut(slot as usize) {
                *s = Some(p);
            }
        }
    }

    /// Replays the template of this draw command (see `DrawState::templates`): the prepared state of an earlier draw
    /// with the same key, its default uniforms (and sampler states, compatibility built-ins) brought up to date.
    /// `None`: no template; the draw takes the full path, whose plan becomes the template.
    pub(crate) fn draw_from_template(&mut self, mode_enum: GLenum, draw: TemplateDraw) -> Option<GlResult<()>> {
        self.draw_from_template_with(mode_enum, draw, KeyMode::default(), None)
    }

    /// [`Context::draw_from_template`] of an element draw with client-side indices (`bytes`, of 16 or 32-bit indices):
    /// each replay uploads them.
    pub(crate) fn draw_from_template_client_indices(&mut self, mode_enum: GLenum, draw: TemplateDraw, bytes: &std::sync::Arc<[u8]>) -> Option<GlResult<()>> {
        self.draw.template_pending = false;
        match draw {
            TemplateDraw::Elements { ty: GL_UNSIGNED_SHORT | GL_UNSIGNED_INT, offset: 0, .. } => {}
            _ => return None,
        }
        self.draw_from_template_with(mode_enum, draw, KeyMode { nested: false, client_indices: true }, Some(bytes))
    }

    /// The template of a nested draw of the compatibility layer, which draws from its own vertex array (client arrays
    /// copied for the draw, see `compat/client_draw.rs`): looked up at the start of that draw (`draw_plain`) when the
    /// command found no template of its own. Each replay uploads the copies again.
    pub(crate) fn draw_from_template_nested(&mut self, mode_enum: GLenum, opts: &DrawOpts) -> Option<GlResult<()>> {
        if self.draw.template_pending || !self.template_nested_view() || opts.indirect.is_some() || opts.draw_id != 0 || opts.edge_mask || opts.prim_words || opts.prim_divisor.is_some() {
            return None;
        }
        // (Only a vertex array with client copies: the others have the command's template.)
        if !self.override_vao_ref().is_some_and(|v| v.bindings.iter().any(|b| b.client.is_some())) {
            return None;
        }
        let instances = i32::try_from(opts.instances).ok()?;
        let count = i32::try_from(opts.count).ok()?;
        let (draw, client) = match (opts.index_type, &opts.indices) {
            (None, _) => (TemplateDraw::Arrays { first: i32::try_from(opts.first).ok()?, count, instances, base_instance: opts.base_instance }, None),
            (Some(ty), super::Indices::Client(bytes)) => {
                if !matches!(ty, GL_UNSIGNED_SHORT | GL_UNSIGNED_INT) {
                    return None;
                }
                (TemplateDraw::Elements { count, ty, offset: 0, instances, base_vertex: opts.base_vertex, base_instance: opts.base_instance }, Some(bytes.clone()))
            }
            (Some(ty), i) => (TemplateDraw::Elements { count, ty, offset: i.offset(), instances, base_vertex: opts.base_vertex, base_instance: opts.base_instance }, None),
        };
        let km = KeyMode { nested: true, client_indices: client.is_some() };
        self.draw_from_template_with(mode_enum, draw, km, client.as_ref())
    }

    fn draw_from_template_with(&mut self, mode_enum: GLenum, draw: TemplateDraw, km: KeyMode, client_indices: Option<&std::sync::Arc<[u8]>>) -> Option<GlResult<()>> {
        self.draw.template_pending = false;
        let (index_type, instances, base_instance) = match draw {
            TemplateDraw::Arrays { first, count, instances, base_instance } => {
                if first < 0 || count <= 0 || instances <= 0 {
                    return None;
                }
                (None, instances, base_instance)
            }
            TemplateDraw::Elements { count, ty, instances, base_instance, .. } => {
                if count <= 0 || instances <= 0 {
                    return None;
                }
                (Some(ty), instances, base_instance)
            }
        };
        if crate::planlog::on() {
            crate::planlog::template_lookup(self.template_refusal(mode_enum, index_type, km.nested));
        }
        if !self.template_scope_ok(mode_enum, index_type, km.nested) {
            return None;
        }
        if self.draw.encoded_passes >= gpu::submit_pass_limit() || self.stream.arena_remaining() < super::stages::ARENA_DRAW_RESERVE {
            crate::planlog::template_lookup("submit first");
            return None;
        }
        if !self.template_key_cached(mode_enum, index_type, km) {
            crate::planlog::template_lookup("no key");
            return None;
        }
        let epoch = self.draw.template_epoch;
        // `fresh`: only key-neutral commands since the last draw, which replayed this template or captured it: its vertex
        // buffers, index buffer, uniform ranges and constant attributes are those of now.
        let last = self.draw.key_slot.filter(|&(_, e)| self.draw.key_reused && e == epoch).map(|(i, _)| i);
        let fresh = last.is_some();
        let found = last.or_else(|| self.draw.templates.get(self.draw.template_key.as_slice()).copied());
        // (Set again by a replay that completes, or by the capture: a replay given up leaves no fresh slot behind.)
        self.draw.key_slot = None;
        let taken = found.and_then(|i| Some((i, self.draw.template_plans.get_mut(i as usize)?.take()?)));
        let Some((slot, mut p)) = taken else {
            crate::planlog::template_lookup(if found.is_some() { "miss (slot empty)" } else { "miss" });
            crate::planlog::sample_key(&self.draw.template_key, &self.draw.state_fp);
            self.draw.template_pending = true;
            self.draw.template_pending_mode = km;
            return None;
        };
        crate::planlog::template_lookup("hit");
        if let Some(u) = self.draw.template_used.get_mut(slot as usize) {
            *u = self.draw.template_sweep;
        }
        // (The key holds the hash of the state's fingerprint: the template's must be the same.)
        if !std::sync::Arc::ptr_eq(&p.state_fp, &self.draw.state_fp) && *p.state_fp != *self.draw.state_fp {
            crate::planlog::template_lookup("state hash collision");
            self.draw.template_pending = true;
            self.draw.template_pending_mode = km;
            return None;
        }
        // Vertex inputs uploaded to the arena (constant attributes) are gone after a submit: the template retires.
        if p.arena_vin && p.epoch != self.draw.arena_epoch {
            crate::planlog::template_lookup("arena inputs of another epoch");
            self.draw.template_pending = true;
            self.draw.template_pending_mode = km;
            return None;
        }
        // The vertex buffers of now: each slot of one binding moves with that binding's offset (the key holds the
        // rest of the binding); slots of several bindings need the offsets unchanged. Constant attributes are uploaded
        // again with the current values.
        if !fresh {
            let moved = {
                let share = self.share_ref();
                let t = share.lock();
                if !self.template_move_vertex_inputs(&t, &mut p, km.nested) {
                    Some("moved bindings of a shared slot")
                } else if !self.template_move_ranges(&t, &mut p) {
                    Some("uniform range not movable")
                } else {
                    None
                }
            };
            if let Some(why) = moved {
                crate::planlog::template_lookup(why);
                self.template_put(slot, epoch, p);
                return None;
            }
        }
        // The viewport and the depth bounds of now in the header (the key's state fingerprint leaves them out).
        self.header_dynamic_words(&mut p.header);
        p.prepared.header = p.header;
        if template_check_on() {
            // The sampler records of the template's first replay must be those of now.
            let share = self.share_ref();
            let t = share.lock();
            for (i, prog) in [(0, Some(p.vs_prog)), (1, p.fs_prog.filter(|&f| f != p.vs_prog))] {
                let Some(prog) = prog else { continue };
                let mut now = Vec::new();
                self.sampler_state_bytes(&t, prog, true, &mut now);
                match &p.sampler_bytes[i] {
                    Some(b) if **b != *now => eprintln!("Twilight: template check: the template differs in the sampler records of program {prog} (key {:?})", self.draw.template_key),
                    Some(_) => {}
                    None => p.sampler_bytes[i] = Some(now.into()),
                }
            }
            drop(t);
            // (Compared after the moves: what a replay would draw with.)
            self.draw.template_check = Some(p);
            self.draw.template_pending = true;
            self.draw.template_pending_mode = km;
            return None;
        }
        if !(fresh && p.epoch == self.draw.arena_epoch) {
            if let Err(e) = self.template_constants(&mut p, km.nested) {
                return Some(Err(e));
            }
        }
        // Client copies (a nested draw) and client indices: uploaded again. (Once the draw is recorded they are no
        // live transient data: see `DrawState::transient_live`.)
        let live = self.draw.transient_live;
        if !self.template_client_inputs(&mut p) {
            crate::planlog::template_lookup("client copies moved apart");
            self.template_put(slot, epoch, p);
            return None;
        }
        // The ranges of the draw (as the replays of the last plan check them: anything else takes the full path).
        let ip = match draw {
            TemplateDraw::Arrays { first, count, .. } => {
                let fits = p.vin.slots.iter().all(|slot| {
                    slot.stride == 0 || {
                        let n = if slot.step_instance { i64::from(base_instance) + i64::from(instances) } else { i64::from(first) + i64::from(count) };
                        slot.offset as i64 + (n - 1) * slot.stride as i64 + slot.max_attrib_end as i64 <= slot.size as i64
                    }
                });
                if !fits {
                    self.template_put(slot, epoch, p);
                    return None;
                }
                IndexPlan { format: None, buffer: None, offset: 0, first_index: 0, draw_count: i64::from(count), topology: topology_of(p.mode), use_indexed: false, base_vertex: 0, first_vertex: i64::from(first) }
            }
            TemplateDraw::Elements { count, ty, base_vertex, .. } if p.client_indices => {
                let (Some(bytes), Some((_, format, _))) = (client_indices, p.index_buffer) else {
                    self.template_put(slot, epoch, p);
                    return None;
                };
                let size = match (ty, format) {
                    (GL_UNSIGNED_SHORT, IndexFormat::Uint16) => 2usize,
                    (GL_UNSIGNED_INT, IndexFormat::Uint32) => 4usize,
                    _ => 0,
                };
                let need = count as usize * size;
                if size == 0 || bytes.len() < need {
                    self.template_put(slot, epoch, p);
                    return None;
                }
                // (As `plan_indices` uploads client indices.)
                let mut d = bytes[..need].to_vec();
                d.resize(need.next_multiple_of(4), 0);
                let (b, o) = self.transient_write(&d, 4);
                IndexPlan { format: Some(format), buffer: Some(b), offset: o, first_index: 0, draw_count: i64::from(count), topology: topology_of(p.mode), use_indexed: true, base_vertex, first_vertex: 0 }
            }
            TemplateDraw::Elements { count, ty, offset, base_vertex, .. } => {
                if client_indices.is_some() {
                    self.template_put(slot, epoch, p);
                    return None;
                }
                let index = p.index_buffer.and_then(|(buffer, format, size)| {
                    let index_size = match (ty, format) {
                        (GL_UNSIGNED_SHORT, IndexFormat::Uint16) => 2u64,
                        (GL_UNSIGNED_INT, IndexFormat::Uint32) => 4u64,
                        _ => return None,
                    };
                    let fits = offset % index_size == 0 && offset.checked_add(count as u64 * index_size).is_some_and(|end| end <= size) && offset / index_size <= u64::from(u32::MAX);
                    fits.then_some((buffer, format, (offset / index_size) as u32))
                });
                let Some((buffer, format, first_index)) = index else {
                    self.template_put(slot, epoch, p);
                    return None;
                };
                IndexPlan { format: Some(format), buffer: Some(buffer), offset: 0, first_index, draw_count: i64::from(count), topology: topology_of(p.mode), use_indexed: true, base_vertex, first_vertex: 0 }
            }
        };
        // The default uniforms of now: `uniform_slot` also writes the sampler states of the bound textures and the
        // compatibility built-ins. A relink or a changed sampler unit (resource version) retires the template.
        let refreshed = {
            let share = self.share_ref();
            let mut t = share.lock();
            let versions = self.draw_plan_program_versions_locked(&t, p.vs_prog, p.fs_prog);
            if p.program_versions.iter().zip(versions).any(|(old, new)| old.0 != new.0 || old.2 != new.2) {
                None
            } else {
                if self.is_compat() {
                    // (Whether the framebuffer draws to a float color buffer: the key holds the framebuffer and its
                    // attachments, and their formats change with the state generation only.)
                    let fb = self.framebuffers.draw;
                    let v = match p.float_color {
                        Some(v) => v,
                        None => *p.float_color.insert(self.draws_to_float_color_with(Some(&*t))),
                    };
                    self.draw.replay_float_color = Some((fb, v));
                }
                let simple = std::mem::replace(&mut self.draw.single_plan_uniforms_simple, false);
                let r = self.refresh_plan_uniforms(&mut t, &mut p, true, instances == 1);
                self.draw.single_plan_uniforms_simple = simple;
                self.draw.replay_float_color = None;
                Some(r)
            }
        };
        match refreshed {
            None => return None,
            Some(Err(e)) => return Some(Err(e)),
            Some(Ok(())) => {}
        }
        p.epoch = self.draw.arena_epoch;
        if !self.begin_pass(&p.targets, None) {
            self.draw.transient_live = live;
            self.template_put(slot, epoch, p);
            return Some(Ok(()));
        }
        if self.is_compat() {
            // What `ff_draw_prepare` resolves for a program with both stages: no substitution.
            self.compat.ffdraw.resolved = Some(Default::default());
            self.compat.ffdraw.vertex_active = false;
        }
        self.template_attachment_writes();
        self.perf_stats_mut().draws += 1;
        self.draw.offset_draw_mode = mode_enum;
        let r = self.record_draw(&p.targets, &p.prepared, &p.vin, None, &ip, i64::from(instances), base_instance, false, None);
        self.draw.transient_live = live;
        self.template_put(slot, epoch, p);
        if r.is_ok() && self.draw.template_epoch == epoch {
            self.draw.key_slot = Some((slot, epoch));
        }
        crate::planlog::note_template();
        Some(r.map(|_| ()))
    }

    /// The source in the bound vertex array of each attribute of the vertex buffer slots of `vin` (constant slots
    /// aside), in slot and attribute order: the buffer name and the binding offset of the array the attribute's location
    /// reads (through a compatibility override as well: its arrays copy these). `None`: a location without a buffer.
    /// With `nested`, of the compatibility layer's vertex array of a nested draw, where a client copy has the name 0.
    fn template_vertex_sources(&self, vs_prog: u32, vin: &VertexInputs, nested: bool) -> Option<Vec<(u32, u64)>> {
        let facts = self.vertex_attrib_facts(vs_prog);
        let mut out = Vec::with_capacity(vin.slots.len() * 2);
        for slot in vin.slots.iter().filter(|s| !s.constants) {
            for a in &slot.layout.attributes {
                let loc = i64::from(a.shader_location);
                let fact = facts.facts.iter().find(|f| f.location <= loc && loc < f.location + f.locations)?;
                let src = fact.slot.unwrap_or(loc).max(0) as usize;
                let at = self.template_slot_input(src, nested)?;
                match at.src {
                    InputData::Buffer(name) => out.push((name, at.offset.max(0) as u64)),
                    InputData::Client(..) => out.push((0, 0)),
                    InputData::None => return None,
                }
            }
        }
        Some(out)
    }

    /// Uploads the client copies of the vertex buffer slots of template `p` that read them (`DrawPlan::client_slots`,
    /// a nested draw of the compatibility layer): as `vertex_inputs` uploads them, one upload per copy. `false`: the
    /// attributes of a slot read different copies.
    fn template_client_inputs(&mut self, p: &mut DrawPlan) -> bool {
        if !p.client_slots.iter().any(|&c| c) {
            return true;
        }
        let mut work: Vec<(usize, std::sync::Arc<[u8]>, u64)> = Vec::new();
        {
            let Some(v) = self.override_vao_ref() else { return false };
            if p.vertex_src.len() != p.vertex_sources.len() {
                return false;
            }
            let mut at = 0;
            for (si, slot) in p.vin.slots.iter().enumerate().filter(|(_, s)| !s.constants) {
                let n = slot.layout.attributes.len();
                if p.client_slots.get(si) == Some(&true) {
                    let mut data: Option<&std::sync::Arc<[u8]>> = None;
                    let mut first = u64::MAX;
                    for i in at..at + n {
                        let Some(a) = v.attribs.get(p.vertex_src[i]).filter(|a| a.enabled) else { return false };
                        let Some((b, c)) = v.bindings.get(a.binding as usize).and_then(|b| Some((b, b.client.as_ref()?))) else { return false };
                        if data.is_some_and(|d| !std::sync::Arc::ptr_eq(d, c)) {
                            return false;
                        }
                        data = Some(c);
                        first = first.min(b.offset + u64::from(a.relative_offset));
                    }
                    let Some(c) = data else { return false };
                    // (`vertex_inputs`: a slot starts at its first attribute, rounded down to 4 bytes.)
                    work.push((si, c.clone(), first / 4 * 4));
                }
                at += n;
            }
        }
        let mut uploads: Vec<(*const u8, BufferId, u64)> = Vec::with_capacity(work.len());
        for (si, c, first) in work {
            let (buffer, base) = match uploads.iter().find(|u| u.0 == c.as_ptr()) {
                Some(u) => (u.1, u.2),
                None => {
                    let (b, o) = self.transient_write(&c, 4);
                    uploads.push((c.as_ptr(), b, o));
                    (b, o)
                }
            };
            let s = &mut p.vin.slots[si];
            s.buffer = buffer;
            s.offset = base + first;
            s.size = base + (c.len() as u64).next_multiple_of(4);
        }
        true
    }

    /// Moves the vertex buffer slots of template `p` with the arrays they come from (`DrawPlan::vertex_sources`): each
    /// slot by the one move of the binding offsets of its attributes (interleaved arrays at a new base keep the
    /// attributes' places), onto the GPU buffer of now of their buffer (orphaned since: a new store). `false`: the
    /// attributes of a slot moved apart, or a buffer changed.
    fn template_move_vertex_inputs(&self, t: &crate::share::ShareTables, p: &mut DrawPlan, nested: bool) -> bool {
        // (The vertex array slot each attribute is read from: the program's, fixed while the template lives.)
        if p.vertex_src.len() != p.vertex_sources.len() {
            let Some(src) = self.template_source_slots(t, p.vs_prog, &p.vin) else { return false };
            p.vertex_src = src;
        }
        if p.vertex_src.len() != p.vertex_sources.len() {
            return false;
        }
        let mut at = 0;
        for (si, slot) in p.vin.slots.iter_mut().enumerate().filter(|(_, s)| !s.constants) {
            let n = slot.layout.attributes.len();
            // (Client copies: uploaded by `template_client_inputs`.)
            if p.client_slots.get(si) == Some(&true) {
                at += n;
                continue;
            }
            let mut delta: Option<i64> = None;
            for i in at..at + n {
                let Some((name, off)) = self.template_slot_input(p.vertex_src[i], nested).and_then(|x| match x.src {
                    InputData::Buffer(name) => Some((name, x.offset.max(0) as u64)),
                    _ => None,
                }) else {
                    return false;
                };
                if name != p.vertex_sources[i].0 {
                    return false;
                }
                let d = off as i64 - p.vertex_sources[i].1 as i64;
                if delta.is_some_and(|x| x != d) {
                    return false;
                }
                delta = Some(d);
            }
            let Some((gid, gsize)) = t.buffers.get(p.vertex_sources[at].0).and_then(|x| x.gpu()) else { return false };
            // (The key holds the offsets modulo 4: the slot moves by a multiple of 4, its layout stays.)
            let d = delta.unwrap_or(0);
            slot.offset = (slot.offset as i64 + d) as u64;
            slot.buffer = gid;
            slot.size = gsize;
            for src in &mut p.vertex_sources[at..at + n] {
                src.1 = (src.1 as i64 + d) as u64;
            }
            at += n;
        }
        if let (Some((_, format, _)), false) = (p.index_buffer, p.client_indices) {
            let eb = self.template_element_buffer(nested);
            let Some(((gid, _), size)) = t.buffers.get(eb).and_then(|x| Some((x.gpu()?, x.size))) else { return false };
            p.index_buffer = Some((gid, format, size));
        }
        true
    }

    /// The vertex array slot of each attribute of the template's vertex buffer slots, in `template_vertex_sources`'s
    /// order.
    fn template_source_slots(&self, t: &crate::share::ShareTables, vs_prog: u32, vin: &VertexInputs) -> Option<Vec<usize>> {
        let facts = t.program_opt(vs_prog).and_then(|p| Some(super::vertex_input::attr_facts_of(p, p.layout.as_ref()?))).unwrap_or_default();
        let mut out = Vec::with_capacity(vin.slots.len() * 2);
        for slot in vin.slots.iter().filter(|s| !s.constants) {
            for a in &slot.layout.attributes {
                let loc = i64::from(a.shader_location);
                let fact = facts.facts.iter().find(|f| f.location <= loc && loc < f.location + f.locations)?;
                out.push(fact.slot.unwrap_or(loc).max(0) as usize);
            }
        }
        Some(out)
    }

    /// Binds the uniform blocks of buffer ranges of template `p` at the ranges' offsets of now (dynamic offsets of the
    /// bind groups). `false`: a range moved where the template cannot follow (no dynamic offset, another bound size).
    fn template_move_ranges(&self, t: &crate::share::ShareTables, p: &mut DrawPlan) -> bool {
        if p.prepared.vs_ranges.is_empty() && p.prepared.fs_ranges.is_empty() {
            return true;
        }
        let max_bind = self.adapter.limits().max_uniform_buffer_binding_size;
        let pr = &mut p.prepared;
        for (ranges, offsets) in [(&mut pr.vs_ranges, &mut pr.vs_offsets), (&mut pr.fs_ranges, &mut pr.fs_offsets)] {
            for r in ranges.iter_mut() {
                let Some((bb, buf)) = self.indexed_buffer(t, GL_UNIFORM_BUFFER, r.bp) else {
                    if r.bound {
                        return false;
                    }
                    continue;
                };
                if !r.bound {
                    return false;
                }
                if bb.offset == r.offset {
                    continue;
                }
                let (Some(at), Some((_, gpu_size))) = (r.dyn_at, buf.gpu()) else { return false };
                let size = super::bindings::ubo_range_size(bb.size, buf.size, gpu_size, bb.offset, r.min_size, max_bind);
                if size != Some(r.size) || bb.offset > u64::from(u32::MAX) || bb.offset + r.size > gpu_size {
                    return false;
                }
                offsets[at] = bb.offset as u32;
                r.offset = bb.offset;
            }
        }
        true
    }

    /// Uploads the current values of the disabled attributes a template's vertex stage reads (its constants slot, in
    /// the order `vertex_inputs` lists them).
    fn template_constants(&mut self, p: &mut DrawPlan, nested: bool) -> GlResult<()> {
        let Some(i) = p.vin.slots.iter().position(|s| s.constants) else { return Ok(()) };
        let facts = self.vertex_attrib_facts(p.vs_prog);
        let mut data: Vec<u8> = Vec::with_capacity(p.vin.slots[i].max_attrib_end as usize);
        let mut seen: Vec<(i64, i64)> = Vec::with_capacity(facts.facts.len());
        {
            for a in facts.facts.iter() {
                for kk in 0..a.locations {
                    let loc = a.location + kk;
                    if seen.contains(&(loc, a.slot.unwrap_or(-1))) {
                        continue;
                    }
                    seen.push((loc, a.slot.unwrap_or(-1)));
                    let slot = a.slot.unwrap_or(loc).max(0) as usize;
                    if self.template_slot_input(slot, nested).is_none() {
                        data.extend_from_slice(&self.draw_current_attrib(slot).as_32bit().1);
                    }
                }
            }
        }
        let off = self.arena_write_or_flush(&data, 4)?;
        let s = &mut p.vin.slots[i];
        s.buffer = self.stream.arena_buffer();
        s.offset = off;
        s.size = gpu::ARENA_SIZE as u64 - off;
        Ok(())
    }

    /// The writes a draw makes to its attachments, for their alias groups (what `fb_targets_sample` records when it
    /// builds the targets): the color attachments of the draw buffers, the depth and stencil attachments.
    fn template_attachment_writes(&mut self) {
        use crate::framebuffers::MAX_DRAW_BUFFERS;
        let fb = self.framebuffers.draw;
        if fb == 0 {
            return;
        }
        let mut written: [Option<crate::framebuffers::Attachment>; MAX_DRAW_BUFFERS + 2] = [None; MAX_DRAW_BUFFERS + 2];
        {
            let Some(f) = self.framebuffers.get(fb) else { return };
            for (i, w) in written.iter_mut().take(MAX_DRAW_BUFFERS).enumerate() {
                let db = f.draw_buffers[i];
                if (GL_COLOR_ATTACHMENT0..GL_COLOR_ATTACHMENT0 + MAX_DRAW_BUFFERS as u32).contains(&db) {
                    *w = f.color[(db - GL_COLOR_ATTACHMENT0) as usize];
                }
            }
            match f.depth.zip(f.stencil).filter(|(d, s)| d != s) {
                Some((d, s)) => {
                    written[MAX_DRAW_BUFFERS] = Some(d);
                    written[MAX_DRAW_BUFFERS + 1] = Some(s);
                }
                None => written[MAX_DRAW_BUFFERS] = f.depth.or(f.stencil),
            }
        }
        // (One lock for all: `alias_write_attachment` of each.)
        let share = self.share_ref();
        let mut t = share.lock();
        for a in written.iter().flatten() {
            if let crate::framebuffers::Attachment::Texture { name, .. } = *a {
                if let Some(tex) = t.attached_texture_mut(name) {
                    self.alias_write(tex);
                }
            }
        }
    }

    /// `TWILIGHT_TEMPLATE_CHECK`: the differences of the plan `new` a draw prepared in full from the template `old`
    /// it would have replayed (printed on stderr).
    fn template_compare(&self, old: &DrawPlan, new: Option<&DrawPlan>) {
        let Some(new) = new else {
            eprintln!("Twilight: template check: the draw had a template but made no plan (key {:?})", self.draw.template_key);
            return;
        };
        let mut diffs: Vec<&str> = Vec::new();
        let (a, b) = (&old.prepared, &new.prepared);
        let masked = |v: &[u32], at: Option<usize>| -> Vec<u32> { v.iter().enumerate().filter(|(i, _)| Some(*i) != at).map(|(_, x)| *x).collect() };
        if a.pipeline.id() != b.pipeline.id() {
            diffs.push("pipeline");
        }
        if (a.vs_group != b.vs_group && a.vs_res != b.vs_res) || masked(&a.vs_offsets, a.vs_default_at) != masked(&b.vs_offsets, b.vs_default_at) {
            diffs.push("vertex bind group");
        }
        if (a.fs_group != b.fs_group && a.fs_res != b.fs_res) || masked(&a.fs_offsets, a.fs_default_at) != masked(&b.fs_offsets, b.fs_default_at) {
            diffs.push("fragment bind group");
        }
        let shape = |v: &VertexInputs| -> Vec<String> {
            v.slots
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    // (Client copies are uploaded per draw: their places differ.)
                    let place = if s.constants || s.binding.is_some() || old.client_slots.get(i) == Some(&true) { String::new() } else { format!("{:?}@{}", s.buffer, s.offset) };
                    format!("{:?}|{}|{}|{}|{:?}|{}|{}", s.layout, s.stride, s.step_instance, s.max_attrib_end, s.binding, s.constants, place)
                })
                .collect()
        };
        if shape(&old.vin) != shape(&new.vin) || format!("{:?}", old.vin.formats) != format!("{:?}", new.vin.formats) || old.vin.key != new.vin.key {
            diffs.push("vertex inputs");
        }
        if old.targets.key != new.targets.key || format!("{:?}", old.targets.colors) != format!("{:?}", new.targets.colors) {
            diffs.push("targets");
        }
        if !old.client_indices && old.index_buffer != new.index_buffer {
            diffs.push("index buffer");
        }
        if (old.vs_prog, old.fs_prog, old.header) != (new.vs_prog, new.fs_prog, new.header) {
            diffs.push("programs / header");
        }
        if !diffs.is_empty() {
            eprintln!("Twilight: template check: the template differs in {} (key {:?})", diffs.join(", "), self.draw.template_key);
        }
    }
}
