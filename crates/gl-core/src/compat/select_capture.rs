//! Draws in `GL_SELECT` / `GL_FEEDBACK` render mode (port of `captureForRenderMode` /
//! `captureForRenderModeCounts` of `src/gl/compat/select-feedback.ts`): the vertex stage runs as a compute pass
//! capturing the clip positions (and colors / texture coordinates / fog) of every vertex; the readback starts at
//! draw time and is resolved (blocking) at `glRenderMode`, where primitive assembly runs on the CPU
//! (`select_resolve.rs`).

use gl_shader::pulling::{CaptureItem, PullOutput};
use gl_shader::translator::ShaderStage;
use gl_shader::types::{GType, ScalarKind};
use gpu::{buffer_usage, BufferDesc, ReadSource, Readback, Resource};

use super::select_feedback::{FbVertex, PrimitiveState, RenderModeEvent};
use crate::draw::types::{DrawOpts, IndCtx};
use crate::draw::vertex_input::ForcePull;
use crate::mappings::DrawMode;
use crate::queries::statistics::command_counts;
use crate::types::GLenum;
use crate::vertex::ff_attrib;
use crate::xfb::capture::CaptureItems;
use crate::{Context, GlError, GlResult};

/// Largest capture buffer a draw in a render mode may need.
const MAX_CAPTURE_BYTES: u64 = 1 << 30;

/// A draw's capture in flight (TS: the event's `data` promise and the values `captureForRenderModeCounts` closed
/// over).
#[derive(Clone, Debug, PartialEq)]
pub struct PendingCapture {
    pub(crate) mode: GLenum,
    pub(crate) state: PrimitiveState,
    /// The captured vertex records.
    pub(crate) read: Readback,
    /// A GPU-written command's words (and draw count) read back for the number of vertices actually drawn.
    pub(crate) counts: Vec<Readback>,
    pub(crate) bound: Option<(u32, u32)>,
    pub(crate) draw_index: u32,
    pub(crate) gated: bool,
    pub(crate) total: usize,
    /// Bytes per vertex record.
    pub(crate) stride: usize,
    pub(crate) tex_sets: usize,
    pub(crate) color_out: bool,
    pub(crate) tex_out: bool,
    pub(crate) sec_out: bool,
    pub(crate) fog_out: bool,
    pub(crate) cur_color: [f64; 4],
    pub(crate) cur_tex: [f64; 4],
}

/// What the vertex shader's outputs provide (plain data read under the share lock).
#[derive(Default)]
struct VsOutputs {
    pos_acc: Option<String>,
    color_found: bool,
    color_acc: Option<String>,
    sec_found: bool,
    sec_acc: Option<String>,
    fog_found: bool,
    fog_acc: Option<String>,
    tex_accs: Vec<String>,
}

fn f4() -> GType {
    GType::Vector(ScalarKind::Float, 4)
}

fn read_vs_outputs(s: &gl_shader::translator::TranslatedStage) -> VsOutputs {
    let mut o = VsOutputs { pos_acc: s.builtin_outputs.contains("gl_Position").then(|| "gl_Position".to_string()), ..VsOutputs::default() };
    let find = |names: &[&str]| -> Option<(String, GType)> {
        for nm in names {
            for x in &s.outputs {
                let x = x.borrow();
                if x.name == *nm || x.name.ends_with(&format!(".{nm}")) {
                    return Some((x.accessor.clone(), x.ty.clone()));
                }
            }
        }
        None
    };
    if let Some((acc, ty)) = find(&["gl_FrontColor", "gl_Color"]) {
        o.color_found = true;
        if matches!(ty, GType::Vector(..)) {
            o.color_acc = Some(acc);
        }
    }
    let tex_arr = find(&["gl_TexCoord"]);
    let tex_acc = |k: usize| -> Option<String> {
        let name = format!("gl_TexCoord[{k}]");
        if let Some(x) = s.outputs.iter().find(|x| x.borrow().name == name) {
            return Some(x.borrow().accessor.clone());
        }
        match &tex_arr {
            Some((acc, GType::Array(_, n))) if (k as i64) < *n => Some(format!("{acc}[{k}]")),
            Some((acc, _)) if k == 0 => Some(acc.clone()),
            _ => None,
        }
    };
    while o.tex_accs.len() < 8 {
        match tex_acc(o.tex_accs.len()) {
            Some(a) => o.tex_accs.push(a),
            None => break,
        }
    }
    if let Some((acc, ty)) = find(&["gl_FrontSecondaryColor"]) {
        o.sec_found = true;
        if matches!(ty, GType::Vector(..)) {
            o.sec_acc = Some(acc);
        }
    }
    if let Some((acc, ty)) = find(&["gl_FogFragCoord"]) {
        o.fog_found = true;
        if matches!(ty, GType::Scalar(_)) {
            o.fog_acc = Some(acc);
        }
    }
    o
}

impl Context {
    /// Draws in selection / feedback mode (TS `captureForRenderMode`): captures the vertices on the GPU and records
    /// a pending draw event.
    pub(crate) fn capture_for_render_mode(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<()> {
        // Compatibility fixed-function programs of the stages no program supplies.
        self.ff_draw_prepare();
        let stages = self.active_stages();
        let state = self.primitive_state();
        let Some(vs_prog) = stages.vs else {
            return Err(GlError::invalid_operation(format!("{func}: no program with a vertex shader is active")));
        };
        // A command written by the GPU: captured for its CPU bounds, the actual counts read back with the vertices.
        let ic = opts.indirect.as_ref().map(|ind| IndCtx { ind: ind.clone(), isz: crate::draw::types::index_size(opts.index_type) });
        let counts = match &opts.indirect {
            Some(ind) => self.read_indirect_counts(ind),
            None => Vec::new(),
        };
        let bound = ic.as_ref().map(|ic| self.indirect_bound(ic, 48));
        let (count, instances) = match bound {
            Some((n, i)) => (i64::from(n), i64::from(i)),
            None => (opts.count, opts.instances),
        };
        if count <= 0 || instances <= 0 {
            for r in counts {
                self.adapter.release_readback(r.id);
            }
            return Ok(());
        }
        let prev = self.draw.gpu_header.clone();
        if ic.is_some() {
            self.draw.gpu_header = ic;
        }
        let r = self.capture_for_render_mode_counts(func, mode, opts, vs_prog, state, count, instances, counts);
        self.draw.gpu_header = prev;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_for_render_mode_counts(
        &mut self,
        func: &str,
        mode: GLenum,
        opts: &DrawOpts,
        vs_prog: u32,
        state: PrimitiveState,
        count: i64,
        instances: i64,
        counts: Vec<Readback>,
    ) -> GlResult<()> {
        let release_counts = |ctx: &Context, counts: &[Readback]| {
            for r in counts {
                ctx.adapter.release_readback(r.id);
            }
        };
        self.end_pass();
        let vao = self.vao_snapshot();
        let force = ForcePull { output: PullOutput::Points, instances, xfb_base: vec![0] };
        let mut plan = match self.plan_pull(func, DrawMode::Points, opts, &vao, vs_prog, None, Some(&force), false) {
            Ok(Some(p)) => p,
            Ok(None) => {
                release_counts(self, &counts);
                return Ok(());
            }
            Err(e) => {
                release_counts(self, &counts);
                return Err(e);
            }
        };
        let Some(outs) = self.with_stage(vs_prog, ShaderStage::Vertex, read_vs_outputs) else {
            release_counts(self, &counts);
            return Ok(());
        };
        let item = |offset: u32, acc: &str, ty: GType| CaptureItem { buffer: 0, offset, acc: acc.to_string(), ty, stream: None };
        let mut items = vec![item(0, outs.pos_acc.as_deref().unwrap_or("vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)"), f4())];
        let tex_out = !outs.tex_accs.is_empty();
        if let Some(a) = &outs.color_acc {
            items.push(item(16, a, f4()));
        }
        if tex_out {
            items.push(item(32, &outs.tex_accs[0], f4()));
        }
        // Raster position (glRasterPos with a vertex shader): also the secondary color, gl_FogFragCoord and every
        // texture coordinate set.
        let tex_sets = outs.tex_accs.len();
        if let Some(a) = &outs.sec_acc {
            items.push(item(48, a, f4()));
        }
        if let Some(a) = &outs.fog_acc {
            items.push(item(64, a, GType::Scalar(ScalarKind::Float)));
        }
        for k in 1..tex_sets {
            items.push(item(64 + 16 * k as u32, &outs.tex_accs[k], f4()));
        }
        let total = count * instances;
        let stride = 80 + 16 * tex_sets.saturating_sub(1);
        let bytes = (total as u64).saturating_mul(stride as u64);
        if bytes > MAX_CAPTURE_BYTES {
            release_counts(self, &counts);
            return Err(GlError::out_of_memory(format!("{func}: too many vertices for selection / feedback")));
        }
        let size = bytes.max(16);
        let buf = self.adapter.create_buffer(&BufferDesc { label: "render mode capture", size, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC });
        plan.capture_buffers = Some(vec![Some(buf)]);
        let hdr = (opts.base_vertex, opts.base_instance, opts.draw_id);
        match self.vertex_capture_pass(func, vs_prog, &plan, CaptureItems::Given(items), &[stride as u32], total, hdr, None) {
            Ok(true) => {}
            other => {
                self.stream.release_after_submit(Resource::Buffer(buf));
                release_counts(self, &counts);
                return other.map(|_| ());
            }
        }
        // The readback starts now (it copies at call time); the buffer is released once it started.
        self.submit();
        let read = self.adapter.readback(&ReadSource::Buffer { buffer: buf, offset: 0, size });
        self.adapter.release(Resource::Buffer(buf));
        let cur_color = self.raster_current(ff_attrib::COLOR);
        let cur_tex = self.raster_current(ff_attrib::TEXCOORD0);
        let (bound, draw_index, gated) = match &opts.indirect {
            Some(ind) => (ind.bound(), ind.draw_index.unwrap_or(0), ind.count.is_some()),
            None => (None, 0, false),
        };
        self.compat.select.events.push(RenderModeEvent::DrawPending(PendingCapture {
            mode,
            state,
            read,
            counts,
            bound,
            draw_index,
            gated,
            total: total as usize,
            stride,
            tex_sets,
            color_out: outs.color_found,
            tex_out,
            sec_out: outs.sec_found,
            fog_out: outs.fog_found,
            cur_color,
            cur_tex,
        }));
        Ok(())
    }

    /// Resolves the pending draws of the recorded events into `Draw` events (blocking), at `glRenderMode`. Every
    /// future is waited for before any readback is taken, so that a host that cannot block finds the events
    /// unchanged and the command can be repeated.
    pub(crate) fn resolve_render_mode_draws(&mut self, cmd: &str) -> GlResult<()> {
        if !self.compat.select.events.iter().any(|e| matches!(e, RenderModeEvent::DrawPending(_))) {
            return Ok(());
        }
        self.submit();
        let futures: Vec<gpu::FutureId> = self
            .compat
            .select
            .events
            .iter()
            .filter_map(|e| if let RenderModeEvent::DrawPending(p) = e { Some(p) } else { None })
            .flat_map(|p| std::iter::once(p.read.future).chain(p.counts.iter().map(|c| c.future)))
            .collect();
        let adapter = self.adapter.clone();
        for f in futures {
            match adapter.wait(f, u64::MAX) {
                gpu::WaitResult::Completed => {}
                gpu::WaitResult::Lost => return Err(GlError::context_lost(format!("{cmd}: the device was lost"))),
                gpu::WaitResult::WouldBlock => return Err(GlError::invalid_operation(format!("{cmd} cannot block here"))),
                gpu::WaitResult::TimedOut => return Err(GlError::invalid_operation(format!("{cmd}: the readback timed out"))),
            }
        }
        // (Read back: allocation failures are reported by now, see `Context::end_gl_command`.)
        self.out_of_memory_sync_point(cmd);
        for i in 0..self.compat.select.events.len() {
            let RenderModeEvent::DrawPending(p) = &self.compat.select.events[i] else { continue };
            let p = p.clone();
            let bytes = adapter.take_readback(p.read.id).unwrap_or_default();
            let cdata: Vec<Vec<u8>> = p.counts.iter().map(|c| adapter.take_readback(c.id).unwrap_or_default()).collect();
            let used = if p.counts.is_empty() {
                p.total
            } else {
                let (n, inst) = command_counts(&cdata, p.bound, p.draw_index, p.gated);
                p.total.min((n.max(0) as usize).saturating_mul(inst.max(0) as usize))
            };
            let verts = decode_vertices(&bytes, &p, used);
            self.compat.select.events[i] = RenderModeEvent::Draw { mode: p.mode, state: p.state, verts };
        }
        Ok(())
    }
}

/// The vertex records of a capture as `FbVertex`es (TS `readGPUBuffer(...).then`).
fn decode_vertices(bytes: &[u8], p: &PendingCapture, used: usize) -> Vec<FbVertex> {
    let w = p.stride / 4;
    let word = |i: usize| bytes.get(i * 4..i * 4 + 4).map_or(0.0, |b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
    let mut verts = Vec::with_capacity(used.min(1 << 20));
    for i in 0..used {
        let o = i * w;
        let v4 = |k: usize| [word(o + k), word(o + k + 1), word(o + k + 2), word(o + k + 3)];
        verts.push(FbVertex {
            clip: v4(0),
            color: if p.color_out { v4(4) } else { p.cur_color },
            tex: if p.tex_out { v4(8) } else { p.cur_tex },
            secondary: p.sec_out.then(|| v4(12)),
            fog: p.fog_out.then(|| word(o + 16)),
            tex_all: (0..p.tex_sets).map(|k| if k > 0 { v4(16 + 4 * k) } else { v4(8) }).collect(),
        });
    }
    verts
}
