//! Render pass lifetime: `begin_pass`, occlusion query slots and their resolution. Port of
//! `src/gl/draw/pass.ts`.
//!
//! Passes are recorded through the context's `CommandStream` (which merges passes of equal targets and ends an
//! open occlusion query when a pass ends). [`PassInfo`] caches what the draw path set in the open pass so redundant
//! state commands are skipped; it is dropped whenever the pass ends or somebody else recorded commands in it.
//!
//! Occlusion queries: each query counting in a pass gets a slot of a 4096-entry query set; at submit the used slots
//! are resolved into a buffer and read back after the submission. `queries/` (`occlusion_register`) hands the
//! per-query sample counts to the query objects (the vxq wave).

use gpu::{
    buffer_usage, ColorAttachment, Command, DepthStencilAttachment, LoadOp, QuerySetDesc, QueryKind, ReadSource, RenderPassDesc, Resource,
};

use super::types::PassClears;
use super::{PassInfo, OCCLUSION_SLOTS};
use crate::framebuffers::DrawTargets;
use crate::Context;

/// The resolve of the current submission: the buffer the query set is resolved into and the slots' owners.
#[derive(Debug)]
pub struct OcclusionResolve {
    pub buffer: gpu::BufferId,
    pub count: u32,
    pub entries: Vec<(u32, Vec<u32>)>,
}

impl Context {
    fn ensure_occlusion_query_set(&mut self) -> gpu::QuerySetId {
        if let Some(s) = self.draw.occlusion_set {
            return s;
        }
        let s = self.adapter.create_query_set(&QuerySetDesc { label: "Twilight occlusion", kind: QueryKind::Occlusion, count: OCCLUSION_SLOTS });
        self.draw.occlusion_set = Some(s);
        // (Every pass begun from now on has it: see `occlusion_query_boundary`.)
        self.stream.set_default_occlusion_set(Some(s));
        s
    }

    /// Runs `f` with the state of the open pass (`None`: no pass is open).
    pub(crate) fn with_pass<R>(&mut self, f: impl FnOnce(&mut Context, &mut PassInfo) -> R) -> Option<R> {
        let mut info = self.draw.pass.take()?;
        let r = f(self, &mut *info);
        self.draw.pass = Some(info);
        Some(r)
    }

    /// Ends the open render or compute pass, if any (TS `endPass`). An open occlusion query ends with it, and the
    /// copies of attachment stand-ins follow it.
    #[track_caller]
    pub(crate) fn end_pass(&mut self) {
        if gpu::command_log_on() && self.stream.render_pass_open() {
            let at = std::panic::Location::caller();
            gpu::log_event(format!("pass:end<-{}:{}", at.file().rsplit("src/").next().unwrap_or(""), at.line()));
        }
        self.draw.pass = None;
        self.stream.end_pass();
    }

    /// Begins (or continues) a render pass for the given targets (TS `beginPass`). `false`: the framebuffer has no
    /// attachments, nothing can be drawn. The pass's state is then `self.draw.pass`.
    pub(crate) fn begin_pass(&mut self, t: &DrawTargets, clears: Option<&PassClears>) -> bool {
        if !t.colors.iter().any(Option::is_some) && t.depth.is_none() {
            self.warn("framebuffer has no attachments; draw ignored");
            return false;
        }
        let occ = self.active_occlusion_query_name_for_pass();
        // Once the context has an occlusion query set, every pass of the draw path has it attached (a pass counts only
        // between its BeginOcclusionQuery and EndOcclusionQuery commands): queries that begin and end between draws then
        // open and close slots in the pass that goes on (see `occlusion_query_boundary`), instead of ending it.
        let set = match occ {
            Some(_) => Some(self.ensure_occlusion_query_set()),
            None => self.draw.occlusion_set,
        };
        // Most draws continue the current pass. Check its target ids directly before constructing the owned render
        // descriptor: collecting `color` allocates a Vec per draw even though `CommandStream` discards that descriptor
        // on a continuation.
        let mut continuing = clears.is_none()
            && self.stream.render_pass().is_some_and(|d| {
                d.occlusion_query_set == set
                    && d.color.len() == t.colors.len()
                    && d.color.iter().zip(&t.colors).all(|(a, b)| match (a, b) {
                        (None, None) => true,
                        (Some(a), Some(b)) => a.view == b.view && a.resolve_target == b.resolve && a.depth_slice == b.depth_slice,
                        _ => false,
                    })
                    && match (d.depth_stencil, t.depth) {
                        (None, None) => true,
                        (Some(a), Some(b)) => {
                            a.view == b.view
                                && a.depth_read_only == (t.depth_read_only && b.format.has_depth())
                                && a.stencil_read_only == (t.depth_read_only && b.format.has_stencil())
                        }
                        _ => false,
                    }
            });
        // Values the GPU computes for this draw (GPU-written indirect commands) are written before the pass: by a compute pass
        // placed before the pass that goes on (or, below, before the one that begins).
        if continuing && !self.draw.gpu_patches.is_empty() && !self.attach_pending_patches() {
            self.end_pass();
            self.encode_pending_patches();
            continuing = false;
        }
        let serial = self.stream.pass_serial();
        if continuing && self.draw.pass.as_ref().is_some_and(|p| p.key == t.key && p.serial == serial) {
            // Same pass: what somebody else recorded in it since may have changed the state we cached.
            let cmds = self.stream.pass_command_count();
            if let Some(info) = self.draw.pass.as_mut() {
                if info.stream_cmds != cmds {
                    if gpu::command_log_on() {
                        gpu::log_event("pass:reset cached state".into());
                    }
                    reset_cached_state(info);
                    info.stream_cmds = cmds;
                }
            }
            // Counting resumes after a clear drawn in the pass (clears generate no fragments for occlusion queries), and
            // after a query boundary.
            if let Some(q) = occ {
                let resume = !self.stream.occlusion_open() && self.draw.pass.as_ref().is_some_and(|p| p.occlusion_set);
                if resume {
                    self.begin_occlusion_slot(q);
                }
            } else if self.stream.occlusion_open() {
                // (A draw that must not count, `suppress_occlusion`: the slot ends before it; the next counted draw begins another.)
                self.end_occlusion_slot();
            }
            return true;
        }
        let color: Vec<Option<ColorAttachment>> = t
            .colors
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let c = c.as_ref()?;
                let cl = clears.and_then(|k| k.color.iter().find(|x| x.0 == i)).map(|x| x.1);
                Some(ColorAttachment {
                    view: c.view,
                    resolve_target: c.resolve,
                    depth_slice: c.depth_slice,
                    load: cl.map_or(LoadOp::Load, LoadOp::Clear),
                    store: true,
                })
            })
            .collect();
        let depth_stencil = t.depth.map(|d| {
            let mut a = DepthStencilAttachment::new(
                d.view,
                d.format,
                clears.and_then(|k| k.depth).map(LoadOp::Clear),
                clears.and_then(|k| k.stencil).map(|s| LoadOp::Clear(s & 0xff)),
            );
            if t.depth_read_only && clears.is_none() {
                // (The aspects are read-only: no load or store, and the pass can sample the texture.)
                a.depth_read_only = d.format.has_depth();
                a.stencil_read_only = d.format.has_stencil();
                a.depth = None;
                a.stencil = None;
            }
            a
        });
        let desc = RenderPassDesc { color, depth_stencil, occlusion_query_set: set };
        let mut epilogue = None;
        if !continuing {
            self.end_pass();
            // Attachments rendered through stand-ins: their contents are copied in before the pass, out after it.
            if !t.proxies.is_empty() {
                self.sync_proxies_in(&t.proxies, t.width, t.height);
                epilogue = Some(self.proxy_copies(&t.proxies, t.width, t.height, true));
            }
        }
        // (The pass that begins takes them as well; where the arena has no room, a compute pass of their own goes first.)
        if !self.draw.gpu_patches.is_empty() && !self.attach_pending_patches() {
            self.end_pass();
            self.encode_pending_patches();
        }
        self.stream.begin_render_pass(desc);
        if let Some(out) = epilogue {
            self.stream.set_pass_epilogue(out);
        }
        let mut attach: gpu::FxHashSet<gpu::TextureId> = t.colors.iter().flatten().map(|c| c.texture).collect();
        if let Some(d) = t.depth {
            attach.insert(d.texture);
        }
        attach.extend(t.proxies.iter().map(|p| p.real));
        let info = PassInfo {
            key: t.key.clone(),
            framebuffer: t.framebuffer,
            width: t.width,
            height: t.height,
            color_formats: t.colors.iter().map(|c| c.map(|c| c.format)).collect(),
            depth_format: t.depth.map(|d| d.format),
            samples: t.samples,
            has_depth: super::util::ds_depth(t.depth.as_ref()),
            has_stencil: super::util::ds_stencil(t.depth.as_ref()),
            draws: 0,
            stencil_ref: -1,
            occlusion_slot: -1,
            occlusion_set: set.is_some(),
            attachment_textures: attach,
            stream_cmds: self.stream.pass_command_count(),
            serial: self.stream.pass_serial(),
            ..PassInfo::default()
        };
        self.draw.encoded_passes += 1;
        self.draw.pass = Some(Box::new(info));
        if let Some(q) = occ {
            self.begin_occlusion_slot(q);
        } else if self.stream.occlusion_open() {
            // (The stream went on with its pass, whose slot this draw must not count into.)
            self.end_occlusion_slot();
        }
        true
    }

    /// The occlusion query a pass counts into (TS `activeOcclusionQuery`), unless occlusion counting is suppressed.
    pub(crate) fn active_occlusion_query_name_for_pass(&self) -> Option<u32> {
        if self.draw.suppress_occlusion {
            return None;
        }
        // (An emulated exact GL_SAMPLES_PASSED counts with its count targets instead: `queries/exact_samples.rs`.)
        self.active_occlusion_query_name().filter(|&q| !self.query_exact(q))
    }

    /// Starts counting `q` into a new slot of the open pass (TS `beginOcclusionSlot`).
    pub(crate) fn begin_occlusion_slot(&mut self, q: u32) {
        if self.draw.pass.is_none() {
            return;
        }
        if self.draw.occlusion_slots >= OCCLUSION_SLOTS {
            self.warn("too many occlusion queries in flight");
            return;
        }
        // (A slot still open in a pass the stream went on with ends first: a pass counts into one slot at a time.)
        self.end_occlusion_slot();
        let slot = self.draw.occlusion_slots;
        self.draw.occlusion_slots += 1;
        self.note_occlusion_slot(q, slot);
        self.stream.pass_command(Command::BeginOcclusionQuery(slot));
        let cmds = self.stream.pass_command_count();
        if let Some(p) = self.draw.pass.as_mut() {
            p.occlusion_slot = i64::from(slot);
            p.stream_cmds = cmds;
        }
    }

    /// Ends the occlusion query slot counting in the open pass (the pass goes on; a later draw of an active query begins
    /// a new slot, see `begin_pass`).
    fn end_occlusion_slot(&mut self) {
        if !self.stream.occlusion_open() {
            return;
        }
        // (Somebody else's commands since the draw path's last one still reset the cached state at the next draw.)
        let fresh = self.draw.pass.as_ref().is_some_and(|p| p.stream_cmds == self.stream.pass_command_count());
        self.stream.pass_command(Command::EndOcclusionQuery);
        let cmds = self.stream.pass_command_count();
        if let Some(p) = self.draw.pass.as_mut() {
            p.occlusion_slot = -1;
            if fresh {
                p.stream_cmds = cmds;
            }
        }
    }

    /// An occlusion query begins or ends (`glBeginQuery` / `glEndQuery`): the slot the open pass counts into ends there.
    /// The pass goes on when it is the draw path's and has the context's query set attached (then the next draw of an
    /// active query begins a slot of its own); otherwise it ends, and the next draw begins a pass with the set. A
    /// submission holds at most `OCCLUSION_SLOTS` slots: close to that, the work recorded so far is submitted.
    pub(crate) fn occlusion_query_boundary(&mut self) {
        let attached = self.draw.occlusion_set.is_some()
            && self.stream.render_pass().is_some_and(|d| d.occlusion_query_set == self.draw.occlusion_set)
            && self.draw.pass.as_ref().is_some_and(|p| p.serial == self.stream.pass_serial() && p.occlusion_set);
        if !attached {
            self.end_pass();
            return;
        }
        // (A draw replayed from a plan goes through `begin_pass` again, which begins the slot of an active query.)
        self.forget_plan_pass_stamps();
        self.end_occlusion_slot();
        if self.draw.occlusion_slots + 2 >= OCCLUSION_SLOTS {
            self.submit();
        }
    }

    /// Resolves the occlusion query slots recorded in this submission into a buffer (TS
    /// `resolveOcclusionQueries`; called before the submission, the readback starts after it).
    pub(crate) fn resolve_occlusion_queries(&mut self) {
        let Some(set) = self.draw.occlusion_set else { return };
        let count = self.draw.occlusion_slots;
        if count == 0 {
            return;
        }
        self.end_pass();
        let buffer = match self.draw.occlusion_buffer.take() {
            Some(b) => b,
            None => self.adapter.create_buffer(&gpu::BufferDesc {
                label: "occlusion resolve",
                size: u64::from(OCCLUSION_SLOTS) * 8,
                // (STORAGE: conditional rendering reads the counts on the GPU.)
                usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC | buffer_usage::STORAGE,
            }),
        };
        self.stream.command(Command::ResolveQuerySet { set, first: 0, count, dst: buffer, dst_offset: 0 });
        let mut entries: Vec<(u32, Vec<u32>)> = Vec::new();
        for (q, s) in std::mem::take(&mut self.draw.occlusion_pending) {
            match entries.iter_mut().find(|e| e.0 == q) {
                Some(e) => e.1.push(s),
                None => entries.push((q, vec![s])),
            }
        }
        self.draw.occlusion_slots = 0;
        self.draw.occlusion_resolve = Some(OcclusionResolve { buffer, count, entries });
    }

    /// Starts the readback of the occlusion results after the submission that resolved them.
    pub(crate) fn start_occlusion_readback(&mut self) {
        let Some(r) = self.draw.occlusion_resolve.take() else { return };
        let rb = self.adapter.readback(&ReadSource::Buffer { buffer: r.buffer, offset: 0, size: u64::from(r.count) * 8 });
        // The buffer stays with the readback until it is applied (conditional rendering reads the counts there on the GPU), then
        // goes back to `occlusion_buffer` for a later resolve.
        let _ = r.entries;
        let (finished, active) = self.occlusion_waiting();
        self.occlusion_register_buffer(rb, Some(r.buffer), finished, active);
    }

    /// A resolve buffer whose readback was applied: kept for the next resolve (one is kept; the others are released after the
    /// submission being recorded, which may read them).
    pub(crate) fn recycle_resolve_buffer(&mut self, buffer: gpu::BufferId) {
        if self.draw.occlusion_buffer.is_none() {
            self.draw.occlusion_buffer = Some(buffer);
        } else {
            self.stream.release_after_submit(Resource::Buffer(buffer));
        }
    }
}

/// Forgets what the draw path set in a pass (somebody else recorded commands in it).
fn reset_cached_state(info: &mut PassInfo) {
    info.viewport = None;
    info.scissor = None;
    info.blend_constant = None;
    info.stencil_ref = -1;
    info.pipeline = None;
    info.bind_groups = Default::default();
    info.bind_offsets = Default::default();
    info.vertex_buffers.clear();
    info.index_buffer = None;
}
