//! Draw calls: the draw entry points (`draw`, `draw_command`, `draw_body`) and the validation and emulation
//! dispatch in front of the plain path (`draw_body.rs`). Port of `src/gl/draw/draw.ts` (the first half of
//! `drawBody`).

use std::sync::Arc;

use gl_shader::translator::ShaderStage;

use super::types::{DrawOpts, IndCtx, ADJACENCY_MODES, LEGACY_MODES};
use super::util::{ds_depth, ds_stencil};
use super::ms_emulation;
use crate::enums::*;
use crate::mappings::{draw_mode, DrawMode};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// The core draw routine shared by all `glDraw*` entry points (TS `draw`). `cmd` names the GL command in error
    /// messages. Client index data goes through [`super::Indices::Client`], client vertex arrays through the VAO's
    /// client bindings.
    ///
    /// Before a draw issued by the application, the recorded work is submitted once the stream holds
    /// [`super::ENCODED_PASS_LIMIT`] render passes: emulated multisampling records one pass per sample and draw (32 per
    /// draw at 32 samples), and Dawn keeps every recorded command in host memory until the submission.
    pub fn draw(&mut self, cmd: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
        // Targets the device cannot draw to in one pass: a pass for each part.
        if let Some(r) = self.draw_tiled(cmd, mode, &opts) {
            return r;
        }
        // Storage blocks that are members of one binding (past the storage buffers of a stage): copied in before the draw's pass, and back after it.
        // (So are the ranges of blocks bound at offsets the device cannot bind.)
        if !self.draw.in_pooled_draw && self.draw_needs_pools() {
            self.end_pass();
            self.draw.in_pooled_draw = true;
            self.draw.single_plan = None;
            self.draw.single_plan_ready = false;
            let r = self.draw(cmd, mode, opts);
            self.draw.in_pooled_draw = false;
            self.end_pass();
            for c in std::mem::take(&mut self.draw.atomic_unpack) {
                self.stream.command(c);
            }
            // (A plan prepared inside the pooled draw must not be replayed without the pooling.)
            self.draw.single_plan = None;
            self.draw.single_plan_ready = false;
            return r;
        }
        if self.draw.api_depth == 0 && !self.draw.single_plan_allowed {
            self.draw.single_plan = None;
            self.draw.single_plan_ready = false;
        }
        // A draw of a multi-draw command after the first one is made from the first one's plan.
        if self.draw.batch.plan.is_some() {
            if let Some(r) = self.draw_from_plan(cmd, mode, &opts) {
                return r;
            }
        }
        // Consecutive independent draw commands with unchanged GL state can reuse the same prepared state. Keep this
        // after the multi-draw check: a batch plan has stronger scope and must win while it is active.
        if let Some(mode_kind) = draw_mode(mode) {
            if let Some(r) = self.draw_from_single_plan(cmd, mode, mode_kind, &opts) {
                return r;
            }
        }
        // AMD_pinned_memory: draws that read vertex data on the CPU (shadow) see the application's writes.
        crate::buffers::sync_pinned(self);
        // (Not while a draw hook staged transient data for this draw: see `DrawState::transient_live`. Arena room for
        // the draw's uploads is made here, before any of them.)
        if self.draw.draw_depth == 0 && !self.draw.transient_live {
            if self.draw.encoded_passes >= gpu::submit_pass_limit() || self.stream.arena_remaining() < super::stages::ARENA_DRAW_RESERVE {
                self.submit();
            }
            self.draw.room_made = true;
        }
        self.draw.api_depth += 1;
        let r = self.draw_checked(cmd, mode, opts);
        if r.is_err() {
            // An error can leave validation state changed before the API recorder sees the result. Do not let a
            // caller that invokes Context methods directly replay a plan prepared before the failed command.
            self.draw.single_plan = None;
        }
        self.draw.api_depth -= 1;
        if self.draw.api_depth == 0 {
            self.draw.transient_live = false;
            self.draw.room_made = false;
            self.draw.single_plan_ready = self.draw.single_plan_allowed && r.is_ok();
        }
        r
    }

    /// Whether the draw goes through the pooled path of [`Context::draw`]: storage blocks past the device's storage buffers of a
    /// stage (`draw_has_block_pools`), or blocks bound at offsets the device cannot bind (`draw_has_misaligned_bindings`).
    /// Both take share-group locks and walk the programs' blocks, so a negative answer of a top-level draw is remembered for
    /// the current program / pipeline (`DrawState::pool_free`) until a command that may change the draw plan: only draws
    /// and default-uniform setters keep `single_plan_allowed`, and neither changes a program's blocks, the device limits or
    /// the indexed bindings the answer depends on. Not with shared contexts (their links and binds are not seen here).
    pub(crate) fn draw_needs_pools(&mut self) -> bool {
        let key = (self.programs.current_program, self.programs.current_pipeline);
        let memo_ok = self.draw.api_depth == 0 && self.draw.single_plan_allowed && !self.share.has_shared_contexts();
        if memo_ok && self.draw.pool_free == Some(key) {
            return false;
        }
        let needs = (self.limits().max_storage_buffers_per_shader_stage < 20 && self.draw_has_block_pools()) || self.draw_has_misaligned_bindings();
        if memo_ok {
            self.draw.pool_free = (!needs).then_some(key);
        }
        needs
    }

    fn draw_checked(&mut self, cmd: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
        // Compatibility profile (TS `draw` overrides of GLContextArbProgram / GLContextCompat): the draw checks of the
        // ARB / ATI programs, and what the draw renders (point sprites).
        self.arb_draw_checks(cmd, opts.skip_accounting || opts.restart_resolved)?;
        let saved = self.ff_draw_enter(mode);
        let r = self.draw_hooked(cmd, mode, opts);
        self.ff_draw_leave(saved);
        r
    }

    fn draw_hooked(&mut self, cmd: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
        // Before the compatibility hooks decompose quads and polygons into triangles (not while a display list
        // captures the draw: it is not executed then).
        if !opts.skip_accounting && !opts.restart_resolved && self.compat.imm.capture.is_none() {
            if let Some(e) = self.legacy_mode_stage_error(cmd, mode) {
                return Err(e);
            }
        }
        if self.draw_pre_hook(cmd, mode, &opts)? {
            return Ok(());
        }
        // The fixed-function / ARB / ATI programs of the stages no program supplies.
        self.ff_draw_prepare();
        self.draw.draw_depth += 1;
        self.draw.float_color_memo.set(None);
        let r = self.draw_command(cmd, mode, opts);
        self.draw.draw_depth -= 1;
        self.draw.float_color_memo.set(None);
        r
    }

    fn draw_command(&mut self, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
        // A default framebuffer draw buffer naming several buffers (GL_FRONT_AND_BACK, GL_LEFT, stereo GL_BACK ...):
        // the draw runs once per buffer set (TS `eachDefaultBuffer`; the sets after the first have no depth /
        // stencil target and are not counted).
        if self.framebuffers.draw == 0 && self.draw.default_split.is_none() {
            let n = self.default_draw_splits();
            if n > 1 {
                let mut r = Ok(());
                for k in 0..n {
                    self.draw.default_split = Some(k);
                    r = self.draw(func, mode, if k > 0 { DrawOpts { skip_accounting: true, ..opts.clone() } } else { opts.clone() });
                    if r.is_err() {
                        break;
                    }
                }
                self.draw.default_split = None;
                return r;
            }
        }
        if self.state.raster.polygon_mode == GL_FILL_RECTANGLE_NV {
            // NV_fill_rectangle: filled triangles drawn as their bounding rectangles (lines and points as they are).
            self.state.raster.polygon_mode = GL_FILL;
            self.draw.fill_rect_draw = true;
            let r = self.draw(func, mode, opts);
            self.state.raster.polygon_mode = GL_FILL_RECTANGLE_NV;
            self.draw.fill_rect_draw = false;
            return r;
        }
        self.upgrade_active_mixed_images();
        self.draw.offset_draw_mode = mode;
        let prev = self.draw.gpu_header.clone();
        if let Some(ind) = &opts.indirect {
            if !self.draw.gpu_header.as_ref().is_some_and(|h| Arc::ptr_eq(&h.ind, ind)) {
                let isz = super::types::index_size(opts.index_type);
                self.draw.gpu_header = Some(IndCtx { ind: ind.clone(), isz });
            }
        }
        // (A draw predicated by conditional rendering arms the stream's gate in `draw_body`: disarmed when it is done.)
        let mut r = self.with_gate_scope(|c| c.draw_body(func, mode, opts));
        // Transform feedback deferred to a vertex record pass the draw did not reach: captured now.
        if let Some(dx) = self.draw.deferred_xfb.take() {
            let c = crate::xfb::capture::capture_transform_feedback(self, &dx.func, dx.mode, &dx.opts, &dx.stages);
            if r.is_ok() {
                r = c.map(|_| ());
            }
        }
        self.draw.gpu_header = prev;
        self.draw.deferred_xfb = None;
        r
    }

    /// Facts about the last vertex-processing stage a draw's built-in outputs depend on (under the share lock):
    /// (writes gl_Layer, writes gl_ViewportIndex / gl_ViewportMask).
    fn layered_outputs(&self, st: &super::ActiveStages) -> Option<(bool, bool)> {
        if st.gs.is_some() {
            return None;
        }
        let (prog, stage) = if let Some(p) = st.tes {
            (p, ShaderStage::TessEvaluation)
        } else {
            (st.vs?, ShaderStage::Vertex)
        };
        self.with_stage(prog, stage, |s| {
            let vp = s.builtin_outputs.contains("gl_ViewportIndex") || s.builtin_outputs.contains("gl_ViewportMask");
            let layer = s.builtin_outputs.contains("gl_Layer");
            (layer, vp)
        })
    }

    /// Quads, quad strips and polygons feed no tessellation (GL 4.6 section 10.1.15: only GL_PATCHES) and no
    /// geometry shader (GL 4.6 compatibility section 11.3.1: no input primitive type accepts them, whether the
    /// shader is a GLSL 1.50 or an ARB_geometry_shader4 one): GL_INVALID_OPERATION.
    fn legacy_mode_stage_error(&self, func: &str, mode: GLenum) -> Option<GlError> {
        if !LEGACY_MODES.contains(&mode) {
            return None;
        }
        let st = self.active_stages();
        if st.tes.is_some() && st.vs.is_some() {
            return Some(GlError::invalid_operation(format!("{func}: draws with tessellation shaders must use GL_PATCHES")));
        }
        if st.gs.is_some() {
            return Some(GlError::invalid_operation(format!("{func}: quads and polygons cannot feed a geometry shader")));
        }
        None
    }

    /// The errors of a draw that conditional rendering discards: the checks the plain, tessellation and geometry paths
    /// make after the discard point. An incomplete draw framebuffer is INVALID_FRAMEBUFFER_OPERATION "regardless of
    /// whether fragments are actually read from or written to the framebuffer" (GL 4.6 section 9.4.4), and the other
    /// draw errors do not depend on the query result either (section 10.9 discards the rendering, not the command's
    /// validation). Only discarded draws run these checks (all CPU state, the framebuffer status cached).
    fn discarded_draw_errors(&mut self, func: &str, mode_enum: GLenum, opts: &DrawOpts, st: &super::ActiveStages) -> GlResult<()> {
        let fb = self.framebuffers.draw;
        if fb != 0 && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{func}: framebuffer incomplete")));
        }
        let cur = self.programs.current_program;
        if cur == 0 && self.programs.current_pipeline != 0 {
            let invalid = {
                let t = self.share.lock();
                self.pipeline_execution_error(&t, self.programs.current_pipeline)
            };
            if let Some(c) = invalid {
                return Err(GlError::invalid_operation(format!("{func}: {c}")));
            }
        }
        if st.tes.is_some() && st.vs.is_some() {
            if self.is_native_es() && st.tcs.is_none() {
                return Err(GlError::invalid_operation(format!("{func}: a tessellation evaluation shader without a tessellation control shader")));
            }
            if mode_enum != GL_PATCHES {
                return Err(GlError::invalid_operation(format!("{func}: draws with tessellation shaders must use GL_PATCHES")));
            }
        } else if mode_enum == GL_PATCHES {
            return Err(GlError::invalid_operation(format!("{func}: GL_PATCHES requires a tessellation evaluation shader")));
        }
        if st.vs.is_none() {
            // (As `draw_plain`: a linked program without a vertex shader, a pipeline without one, or no program at all
            // draw nothing on desktop GL; the WebGL-style ES flavour and a current program otherwise fail.)
            let no_vertex = cur != 0 && self.share.lock().program_opt(cur).is_some_and(|p| p.no_vertex_stage && p.layout.is_some());
            let webgl_style = !self.is_native_es() && (self.is_es() || self.attribs.api_gles);
            if !no_vertex && (webgl_style || (self.programs.current_pipeline == 0 && cur != 0)) {
                return Err(GlError::invalid_operation(format!("{func}: no program with a vertex shader is active")));
            }
        }
        if opts.index_type.is_some() && opts.indirect.is_none() && !opts.indices.is_client() && self.vao_element_buffer() == 0 {
            return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound")));
        }
        Ok(())
    }

    fn stage_has_builtin_out(&self, prog: Option<u32>, stage: ShaderStage, names: &[&str]) -> bool {
        prog.and_then(|p| self.with_stage(p, stage, |s| names.iter().any(|n| s.builtin_outputs.contains(*n)))).unwrap_or(false)
    }

    /// The first half of TS `drawBody`: redirections and error checks in the order GL reports them, then the
    /// emulation dispatch; the plain path is `draw_plain`.
    fn draw_body(&mut self, func: &str, mode_enum: GLenum, opts: DrawOpts) -> GlResult<()> {
        let on = |c: &Context, cap| c.state.enabled(cap) == Some(true);
        self.scrub_sparse();
        self.draw.bindless_passes = 1;
        self.prepare_draw_resources();
        if self.draw.bindless_passes > 1 && self.draw.bindless_pass_index.is_none() {
            let n = self.draw.bindless_passes;
            let mut r = Ok(());
            for p in 0..n {
                self.draw.bindless_pass_index = Some(p);
                let o = if p > 0 { DrawOpts { skip_accounting: true, ..opts.clone() } } else { opts.clone() };
                r = self.draw_body(func, mode_enum, o);
                if r.is_err() {
                    break;
                }
            }
            self.draw.bindless_pass_index = None;
            return r;
        }
        let fb = self.framebuffers.draw;
        if self.draw.mv_view.is_none() && self.draw.logic_op_redirect.is_none() {
            let views = super::layered::fb_view_count(self, fb);
            if views > 0 {
                return super::layered::draw_per_view(self, func, mode_enum, opts, views);
            }
        }
        // The active stages, looked up once (a share lock and a program lookup each): nothing below changes the program
        // bindings or what the compatibility layer resolved for the draw before the redirections, which draw again.
        let stages_body = self.active_stages();
        if self.draw.gs_filter.is_none() {
            // gl_Layer / gl_ViewportIndex written by the vertex or tessellation evaluation stage (no geometry shader).
            let st = stages_body;
            if let Some((layer, vp)) = self.layered_outputs(&st) {
                if layer || vp {
                    return super::layered::draw_per_layer(self, func, mode_enum, opts, layer, vp);
                }
            }
        }
        if self.draw.stencil_export_bit.is_none() && on(self, GL_STENCIL_TEST) {
            // ARB_shader_stencil_export: WebGPU fragment shaders cannot output a stencil reference.
            let st = stages_body;
            if self.stage_has_builtin_out(st.fs, ShaderStage::Fragment, &["gl_FragStencilRefARB", "gl_FragStencilRefAMD"]) {
                return super::layered::draw_stencil_export(self, func, mode_enum, opts);
            }
        }
        if self.draw.ms_sample.is_none() && self.draw.logic_op_redirect.is_none() {
            // GL_MULTISAMPLE disabled on a multisample framebuffer object converts the attachments to the emulated
            // representation (the default framebuffer is emulated for the sample counts WebGPU lacks).
            if fb != 0 {
                ms_emulation::convert_for_multisample_off(self, fb);
            }
            // GL_MULTISAMPLE disabled on the natively multisampled default framebuffer, or a polygon offset WebGPU's depth
            // bias cannot represent on a natively multisampled draw whose fragment stage does not run per sample: drawn
            // per sample on single-sample stand-ins of the attachments, copied in and back around the draw.
            if ms_emulation::stand_ins_wanted(self, fb) {
                if let Some(n) = ms_emulation::begin_stand_ins(self, fb) {
                    let r = ms_emulation::draw_per_sample(self, func, mode_enum, opts, n);
                    ms_emulation::end_stand_ins(self);
                    return r;
                }
            }
            let n = ms_emulation::fb_ms_emu(self, fb);
            if n > 0 {
                return ms_emulation::draw_per_sample(self, func, mode_enum, opts, n);
            }
        }
        // Exact GL_SAMPLES_PASSED on a backend whose occlusion queries are booleans: drawn with a count target.
        if let Some(r) = self.sample_count_redirect(func, mode_enum, &opts) {
            return r;
        }
        if !opts.restart_resolved && !opts.skip_accounting {
            // GL 4.6 10.4 / 10.5 error checks, in the order GL reports them.
            if draw_mode(mode_enum).is_none() && !ADJACENCY_MODES.contains(&mode_enum) && mode_enum != GL_PATCHES && !(self.is_compat() && LEGACY_MODES.contains(&mode_enum)) {
                return Err(GlError::invalid_enum(format!("{func}: invalid mode 0x{mode_enum:x}")));
            }
            if let Some(t) = opts.index_type {
                if !matches!(t, GL_UNSIGNED_BYTE | GL_UNSIGNED_SHORT | GL_UNSIGNED_INT) {
                    return Err(GlError::invalid_enum(format!("{func}: invalid index type")));
                }
            }
            if opts.count < 0 || opts.instances < 0 {
                return Err(GlError::invalid_value(format!("{func}: negative count")));
            }
            if opts.first < 0 {
                return Err(GlError::invalid_value(format!("{func}: negative first")));
            }
            self.vao_bound_for_draw(func)?;
            if let Some(e) = super::redirect::advanced_blend_error(self, func).or_else(|| super::redirect::dual_source_blend_error(self, func)) {
                return Err(e);
            }
            let st0 = stages_body;
            let tris = |this: &Context| {
                let gout = st0.gs.and_then(|p| this.with_stage(p, ShaderStage::Geometry, |s| s.geometry.as_ref().map(|g| g.output))).flatten();
                let ti = st0.tes.and_then(|p| this.with_stage(p, ShaderStage::TessEvaluation, |s| s.tess.as_ref().map(|t| (t.point_mode, t.domain)))).flatten();
                if let Some(o) = gout {
                    o == gl_shader::translator::stage_types::GsOutput::TriangleStrip
                } else if let Some((pm, d)) = ti {
                    !pm && d != gl_shader::translator::stage_types::TessDomain::Isolines
                } else {
                    matches!(mode_enum, GL_TRIANGLES | GL_TRIANGLE_STRIP | GL_TRIANGLE_FAN | GL_TRIANGLES_ADJACENCY | GL_TRIANGLE_STRIP_ADJACENCY)
                        || (this.is_compat() && [0x0007, 0x0008, 0x0009].contains(&mode_enum))
                }
            };
            // INTEL_conservative_rasterization: only filled triangles.
            if on(self, super::variants::GL_CONSERVATIVE_RASTERIZATION_INTEL) && (!tris(self) || self.state.raster.polygon_mode != GL_FILL) {
                return Err(GlError::invalid_operation(format!("{func}: conservative rasterization draws filled triangles only")));
            }
            // OVR_multiview: a program declaring several views draws only into a framebuffer with that many views.
            let declared = st0.vs.and_then(|p| self.with_stage(p, ShaderStage::Vertex, |s| s.num_views)).flatten().unwrap_or(1);
            if declared > 1 && super::layered::fb_view_count(self, fb) == 0 {
                return Err(GlError::invalid_operation(format!("{func}: the program's num_views ({declared}) differs from the framebuffer's views")));
            }
            // (Before the quads are rewritten into triangles below.)
            if let Some(e) = self.legacy_mode_stage_error(func, mode_enum) {
                return Err(e);
            }
            let progs = st0.graphics_programs();
            if let Some(c) = self.sampler_unit_conflict(&progs) {
                return Err(GlError::invalid_operation(format!("{func}: {c}")));
            }
            // A draw discarded by conditional rendering does not reach any query, statistic or transform feedback, but
            // still generates the errors of the draw (GL 4.6 sections 9.4.4 and 10.9).
            if self.conditional_render_discards() {
                return self.discarded_draw_errors(func, mode_enum, &opts, &st0);
            }
            if !self.draw.in_stencil_split && !self.draw.in_logic_op {
                self.count_submitted_statistics(mode_enum, &opts);
            }
            // A GPU-written command is read back for queries now (reading back flushes, which is safe only here).
            if let (Some(ind), true) = (&opts.indirect, self.indirect_count_query_active()) {
                self.indirect_counts(ind);
            }
        }
        self.draw.feedback_copies = None;
        let stages0 = stages_body;
        // Compatibility polygons in polygon mode LINE / POINT (edge-flagged triangles, quads, quad strips, polygons) with
        // commands or index data on the GPU: decomposed on the GPU into edge-masked triangles.
        if super::rewrite::masked_polygons_wanted(self, mode_enum, &opts) || super::rewrite::primitive_words_wanted(self, mode_enum, &opts) {
            return super::rewrite::draw_masked_polygons(self, func, mode_enum, opts);
        }
        // Quads, quad strips and polygons that reach here (commands or index data on the GPU): rewritten on the GPU.
        if !opts.restart_resolved && LEGACY_MODES.contains(&mode_enum) {
            return super::rewrite::draw_rewritten(self, func, mode_enum, opts);
        }
        if !opts.restart_resolved && ADJACENCY_MODES.contains(&mode_enum) && stages0.gs.is_none() && !(stages0.tes.is_some() && stages0.vs.is_some()) {
            // Adjacency primitives without a geometry shader: the adjacent vertices are ignored.
            if self.gpu_only_indices(&opts) {
                return super::rewrite::draw_rewritten(self, func, mode_enum, opts);
            }
            return match super::rewrite::resolve_adjacency_draw(self, func, mode_enum, &opts)? {
                Some((m, o)) => self.draw(func, m, o),
                None => Ok(()),
            };
        }
        // Adjacency strips with primitive restart feeding a geometry shader: split into adjacency lists (the GPU
        // rewrite; primitive IDs keep counting across restarts).
        if !opts.restart_resolved
            && opts.index_type.is_some()
            && stages0.gs.is_some()
            && matches!(mode_enum, GL_LINE_STRIP_ADJACENCY | GL_TRIANGLE_STRIP_ADJACENCY)
            && self.restart_value(opts.index_type).is_some()
        {
            if opts.indirect.is_none() && !self.gpu_only_indices(&opts) {
                return match super::rewrite::resolve_adjacency_strip_lists(self, func, mode_enum, &opts)? {
                    Some((m, o)) => self.draw(func, m, o),
                    None => Ok(()),
                };
            }
            return super::rewrite::draw_rewritten(self, func, mode_enum, opts);
        }
        if !opts.restart_resolved && opts.index_type.is_some() {
            let m0 = draw_mode(mode_enum);
            let xfb0 = self.xfb_draw_state();
            let force_strips = stages0.gs.is_some() || (xfb0.active && !xfb0.paused);
            if let Some(m0) = m0 {
                if let Some((m, o)) = self.resolve_restart_draw(m0, &opts, force_strips) {
                    return self.draw(func, m, o);
                }
            }
            // Index data / command on the GPU with primitive restart that WebGPU cannot apply (restart of lists,
            // points, loops and fans, other restart values, geometry shaders and transform feedback): rewritten on
            // the GPU.
            let rv = self.restart_value(opts.index_type);
            if let (Some(rv), true, true) = (rv, self.gpu_only_indices(&opts), mode_enum != GL_PATCHES) {
                let tmax = match opts.index_type {
                    Some(GL_UNSIGNED_BYTE) => 0xff,
                    Some(GL_UNSIGNED_SHORT) => 0xffff,
                    _ => 0xffff_ffff,
                };
                let strip = matches!(m0, Some(DrawMode::LineStrip | DrawMode::TriangleStrip));
                if force_strips || !strip || rv != tmax || (opts.indirect.is_some() && opts.index_type == Some(GL_UNSIGNED_BYTE)) {
                    return super::rewrite::draw_rewritten(self, func, mode_enum, opts);
                }
            }
            // Strips without primitive restart: WebGPU always restarts strips at 0xffff / 0xffffffff. Index data or
            // commands on the GPU that may hold that value are rewritten as lists (CPU-known data:
            // resolve_restart_draw).
            if rv.is_none()
                && matches!(m0, Some(DrawMode::LineStrip | DrawMode::TriangleStrip))
                && opts.index_type != Some(GL_UNSIGNED_BYTE)
                && !force_strips
                && self.gpu_only_indices(&opts)
                && self.may_hold_type_max(opts.index_type)
            {
                return super::rewrite::draw_rewritten(self, func, mode_enum, opts);
            }
        }
        // INTEL_blackhole_render: draws are no-ops.
        if self.blackhole() {
            return Ok(());
        }
        if !opts.skip_accounting {
            self.perf_stats_mut().draws += 1;
        }
        // layout(early_fragment_tests) etc.: the redirections.
        let fs_facts = stages0.fs.and_then(|p| {
            self.with_stage(p, ShaderStage::Fragment, |s| (s.interlock, s.fb_fetch.map(|f| f.coherent), s.early_fragment_tests, gl_shader::linker::stage_module::vertex_side_effects(s), s.post_depth_coverage && s.builtin_inputs.contains("gl_SampleMaskIn")))
        });
        if let Some((true, ..)) = fs_facts {
            if !self.draw.in_interlock && !on(self, GL_RASTERIZER_DISCARD) {
                return super::redirect_fetch::draw_interlocked(self, func, mode_enum, opts);
            }
        }
        // Framebuffer fetch: the shader reads snapshots of the attachments taken before the draw (fb-fetch.ts).
        let fs_fetch = fs_facts.and_then(|f| f.1);
        // EXT_depth_bounds_test: fragments are discarded where the stored depth is outside the bounds (read from a
        // snapshot).
        let bounds = on(self, GL_DEPTH_BOUNDS_TEST_EXT) && stages0.fs.is_some();
        if (fs_fetch.is_some() || bounds) && self.draw.fetch_state.is_none() {
            return super::redirect_fetch::draw_with_fetch(self, func, mode_enum, opts, fs_fetch == Some(true));
        }
        // GL_COLOR_LOGIC_OP: overlapping fragments of the draw apply the op in order (one composite per primitive) for
        // the ops that read the destination; the color attachments in groups (with room for the coverage target) when
        // a pass cannot hold them all (`draw_with_logic_op`).
        if super::redirect::logic_op_active(self) {
            if super::redirect::logic_op_needs_order(self) && super::redirect_fetch::draw_primitive_ordered(self, func, mode_enum, &opts, super::redirect_fetch::Ordered::LogicOp)? {
                return Ok(());
            }
            return super::redirect::draw_with_logic_op(self, func, mode_enum, opts);
        }
        if !self.draw.in_logic_op && self.limits().max_color_attachment_bytes_per_sample < 64 && super::redirect::color_groups_possible(self) {
            if let Ok(t) = self.draw_render_targets() {
                if let Some(groups) = super::redirect::color_target_groups(self, &t) {
                    return self.draw_in_groups(func, mode_enum, opts, &t, groups, None);
                }
            }
        }
        // (Overlapping primitives of the draw blend in order: one composite per primitive.)
        if let Some(location) = super::redirect::dual_source_location(self) {
            if super::redirect_fetch::draw_primitive_ordered(self, func, mode_enum, &opts, super::redirect_fetch::Ordered::DualSource(location))? {
                return Ok(());
            }
            return super::redirect::draw_with_dual_source(self, func, mode_enum, opts, location);
        }
        if super::redirect::float32_blend_active(self) {
            if super::redirect_fetch::draw_primitive_ordered(self, func, mode_enum, &opts, super::redirect_fetch::Ordered::Float32Blend)? {
                return Ok(());
            }
            return super::redirect::draw_with_float32_blend(self, func, mode_enum, opts);
        }
        if super::redirect::advanced_blend_active(self) {
            // KHR_blend_equation_advanced_coherent: overlapping primitives of the draw blend in order (one composite
            // per primitive); without coherence every fragment blends against the destination before the draw.
            if on(self, GL_BLEND_ADVANCED_COHERENT_KHR) && super::redirect_fetch::draw_primitive_ordered(self, func, mode_enum, &opts, super::redirect_fetch::Ordered::AdvancedBlend)? {
                return Ok(());
            }
            return super::redirect::draw_with_advanced_blend(self, func, mode_enum, opts);
        }
        if !self.draw.in_logic_op && !self.draw.suppress_fragment {
            if let Some(c) = super::redirect::image_attachment_conflicts(self, &stages0) {
                return super::redirect::draw_with_image_feedback(self, func, mode_enum, opts, c);
            }
        }
        // layout(early_fragment_tests): the depth / stencil tests (and updates) happen before the fragment shader,
        // whose side effects must not happen for fragments failing them (WebGPU tests late). Occlusion queries count
        // the samples passing the early tests, also those the shader then discards: the depth / stencil pass of the
        // emulation counts them, the shader pass does not.
        if let Some((_, _, early, side, pdc)) = fs_facts {
            // (An emulated exact GL_SAMPLES_PASSED counts as well: its count target is written by the depth / stencil pass
            // of the emulation, not after the shader's discards; piglit arb_shader_image_load_store@early-z.)
            let counting = self.draw.sample_count_output.is_some() && !self.draw.suppress_occlusion;
            let occ_early = early && (self.active_occlusion_query_name_for_pass().is_some() || counting);
            if self.draw.early_tests_state.is_none() && !self.draw.suppress_fragment && early && (side || occ_early || pdc) && !on(self, GL_RASTERIZER_DISCARD) {
                let t = self.draw_render_targets().ok();
                let tested = t.as_ref().is_some_and(|t| (on(self, GL_DEPTH_TEST) && ds_depth(t.depth.as_ref())) || (on(self, GL_STENCIL_TEST) && ds_stencil(t.depth.as_ref())));
                if let Some(t) = &t {
                    if tested && super::early_tests::draw_early_tests(self, func, mode_enum, &opts, t)? {
                        return Ok(());
                    }
                    if !tested && occ_early {
                        return super::early_tests::draw_counting_early(self, func, mode_enum, opts);
                    }
                }
            }
        }
        if stages0.tes.is_some() && stages0.vs.is_some() {
            if opts.count < 0 {
                return Err(GlError::invalid_value(format!("{func}: negative count")));
            }
            // OpenGL ES 3.2 section 11.1.3.11: tessellation needs both a control and an evaluation shader.
            if self.is_native_es() && stages0.tcs.is_none() {
                return Err(GlError::invalid_operation(format!("{func}: a tessellation evaluation shader without a tessellation control shader")));
            }
            if mode_enum != GL_PATCHES {
                return Err(GlError::invalid_operation(format!("{func}: draws with tessellation shaders must use GL_PATCHES")));
            }
            if self.conditional_render_discards() {
                return Ok(());
            }
            let t = self.draw_render_targets()?;
            return super::tessellation::draw_tessellation(self, func, opts, &stages0, &t);
        }
        if mode_enum == GL_PATCHES {
            return Err(GlError::invalid_operation(format!("{func}: GL_PATCHES requires a tessellation evaluation shader")));
        }
        if stages0.gs.is_some() && stages0.vs.is_some() {
            if opts.count < 0 {
                return Err(GlError::invalid_value(format!("{func}: negative count")));
            }
            if self.conditional_render_discards() {
                return Ok(());
            }
            let t = self.draw_render_targets()?;
            if opts.index_type.is_some() && self.vao_element_buffer() == 0 && !opts.indices.is_client() {
                return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound")));
            }
            return super::geometry::draw_geometry(self, func, mode_enum, opts, &stages0, &t);
        }
        let Some(mode) = draw_mode(mode_enum) else {
            return Err(GlError::invalid_enum(format!("{func}: invalid mode 0x{mode_enum:x}")));
        };
        self.draw_plain(func, mode_enum, mode, opts, stages0)
    }

    /// Active samplers of different types (texture targets) referring to the same texture unit (GL 4.6 section
    /// 11.1.3.11): draws fail with GL_INVALID_OPERATION (TS `samplerUnitConflict`). The message, if any.
    pub(crate) fn sampler_unit_conflict(&self, progs: &[u32]) -> Option<String> {
        let t = self.share.lock();
        crate::programs::pipelines::sampler_unit_conflict(&t, progs)
    }
}

