//! [`CommandStream`]: lazy recording of GPU work into a [`CommandList`], with the upload arena.

use crate::{
    buffer_usage, BufferCopy, BufferDesc, BufferId, BufferWrite, Command, CommandList, Extent3d, LoadOp, Origin3d, RenderPassDesc,
    Resource, SharedAdapter, SubmissionId, TextureCopy, TextureDesc, TextureId, COPY_BYTES_PER_ROW_ALIGNMENT,
};

mod gate;
pub use gate::*;

/// Size of the upload arena (bytes written at submit time, then read by the submission's commands).
pub const ARENA_SIZE: usize = 4 * 1024 * 1024;
/// Bytes of the arena's GPU buffer past [`ARENA_SIZE`] (never written): a binding of a fixed size (a window of per-draw
/// uniform records, 64 KiB at most) may begin anywhere in the arena.
pub const ARENA_SLACK: usize = 64 * 1024;
/// Uploads up to this size go through the arena; larger ones through a temporary buffer of their own.
pub const ARENA_UPLOAD_MAX: usize = 1024 * 1024;
/// Render passes per command buffer before the stream submits (long command buffers stall drivers).
pub const ENCODED_PASS_LIMIT: u32 = 1024;

/// The render passes a command buffer holds before the stream wants to be submitted: [`ENCODED_PASS_LIMIT`], or
/// `TWILIGHT_SUBMIT_PASSES` (at least 1). Smaller command buffers reach the GPU process and the GPU while the program still
/// records the rest of its frame.
/// `TWILIGHT_SUBMIT_US`: a command buffer is submitted at the start of a pass once it holds work and that many microseconds have
/// passed since the last submission (1000 by default; 0: only at the pass limit): the GPU process and the GPU work on the first passes of a frame while the
/// program records the rest, instead of starting when the frame is done (a program that waits for each frame's fence otherwise
/// runs its CPU and GPU work one after the other).
pub fn submit_interval() -> Option<std::time::Duration> {
    static INTERVAL: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let us = std::env::var("TWILIGHT_SUBMIT_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1000);
        (us > 0).then(|| std::time::Duration::from_micros(us))
    })
}

pub fn submit_pass_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("TWILIGHT_SUBMIT_PASSES").ok().and_then(|v| v.trim().parse().ok()).map_or(ENCODED_PASS_LIMIT, |n: u32| n.clamp(1, ENCODED_PASS_LIMIT)))
}

/// Usage of the arena buffer: a copy source and anything a shader or draw can read.
const ARENA_USAGE: u32 = buffer_usage::COPY_SRC
    | buffer_usage::COPY_DST
    | buffer_usage::UNIFORM
    | buffer_usage::STORAGE
    | buffer_usage::VERTEX
    | buffer_usage::INDEX
    | buffer_usage::INDIRECT;

/// The pass being recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Open {
    None,
    /// `begin`: index of the `BeginRenderPass` command; `draws`: draws recorded since.
    Render { begin: usize, draws: u32 },
    Compute,
}

/// Whether the commands of a render pass (its `BeginRenderPass` first, not its end) do nothing: no draws or queries, nothing cleared
/// or resolved, every attachment loaded and stored (a discard is not nothing: the contents become undefined); what is left only sets
/// state for draws that never came.
fn no_op_pass(cmds: &[Command]) -> bool {
    let Some(Command::BeginRenderPass(d)) = cmds.first() else { return false };
    let color_kept = d.color.iter().flatten().all(|c| c.store && c.resolve_target.is_none() && matches!(c.load, LoadOp::Load));
    let depth_kept = d.depth_stencil.as_ref().is_none_or(|z| {
        z.depth.is_none_or(|(op, store)| store && matches!(op, LoadOp::Load)) && z.stencil.is_none_or(|(op, store)| store && matches!(op, LoadOp::Load))
    });
    color_kept
        && depth_kept
        && cmds[1..].iter().all(|c| {
            matches!(
                c,
                Command::SetRenderPipeline(_)
                    | Command::SetBindGroup { .. }
                    | Command::SetViewport { .. }
                    | Command::SetScissorRect { .. }
                    | Command::SetStencilReference(_)
                    | Command::SetBlendConstant(_)
                    | Command::SetVertexBuffer { .. }
                    | Command::SetIndexBuffer { .. }
            )
        })
}

/// A render pass the stream set aside while it records another (see [`CommandStream::set_lanes`]).
struct Parked {
    /// The pass's `BeginRenderPass` and the commands after it (not its end).
    commands: Vec<Command>,
    draws: u32,
    occlusion_open: bool,
    epilogue: Vec<Command>,
}

/// The immediately preceding upload whose private arena bytes can still be replaced.
/// This is deliberately narrower than general copy coalescing: any intervening command or arena allocation
/// invalidates it, so an earlier GPU read can never observe overwritten staging bytes.
#[derive(Clone, Copy)]
struct LastUpload {
    command: usize,
    dst: BufferId,
    dst_offset: u64,
    size: usize,
    src_offset: u64,
}

/// Whether [`CommandStream::begin_render_pass`] continued the open pass or started a new one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PassStart {
    Continued,
    Started,
}

/// Records a context's GPU work and submits it at flush points.
///
/// Uploads go through the arena: [`CommandStream::arena_write`] stores bytes in a CPU mirror of a GPU buffer, the
/// mirror is written with one `writeBuffer` at submit time, and commands of the same submission read the buffer
/// (copies into resources, uniforms). The arena is reused only after a submit, so command order is preserved.
pub struct CommandStream {
    adapter: SharedAdapter,
    list: CommandList,
    open: Open,
    passes: u32,
    arena_buffer: BufferId,
    arena: Vec<u8>,
    /// The arena's memory when the adapter gives it (`GraphicsAdapter::arena_memory`, see [`ArenaMemory`]); else `arena`.
    arena_ext: Option<ArenaMemory>,
    arena_used: usize,
    submissions: u64,
    /// When the stream was last submitted (see [`submit_interval`]).
    last_flush: Option<u64>,
    /// Submits are timed ([`submit_interval`]; see [`CommandStream::set_timed_submits`]).
    timed_submits: bool,
    /// Times the retired resources were released (a flush with nothing to submit releases them too).
    retire_epoch: u64,
    /// The stream would like to be submitted (arena full, many passes): see [`CommandStream::flush_wanted`].
    flush_wanted: bool,
    /// Resources the recorded commands may use, released after the next submit.
    retired: Vec<Resource>,
    /// Scratch buffers in use until the next submit (`scratch_buffer`): `(size class, usage, buffer)`.
    scratch_busy: Vec<(u64, u32, BufferId)>,
    /// The next flush keeps the scratch buffers and the temporary buffers in use (see [`CommandStream::flush_holding_transients`]).
    hold_transients: bool,
    /// Idle scratch buffers, reused by `scratch_buffer` (their contents are stale).
    scratch_idle: Vec<(u64, u32, BufferId)>,
    /// Retired data stores (`retire_store`) whose last commands are not submitted yet: `(size, usage, buffer)`.
    store_busy: Vec<(u64, u32, BufferId)>,
    /// Bytes of `store_busy`: the memory orphaned data stores hold until the next submit (bounded, see `retire_store`).
    store_busy_bytes: u64,
    /// Retired data stores reused by `store_buffer` (contents stale): `(size, usage, buffer, retire epoch)`.
    store_idle: Vec<(u64, u32, BufferId, u64)>,
    /// Upload buffers of `stage` in use until the next submit: `(size class, buffer)`.
    upload_busy: Vec<(u64, BufferId)>,
    /// Idle upload buffers (contents stale): `(size class, buffer, retire epoch)`.
    upload_idle: Vec<(u64, BufferId, u64)>,
    /// Textures of `pooled_texture` in use until the next submit.
    texture_busy: Vec<(TextureDesc, TextureId)>,
    /// Idle pooled textures (contents stale): `(desc, texture, retire epoch)`.
    texture_idle: Vec<(TextureDesc, TextureId, u64)>,
    /// Bytes allocated by temporary buffers since the last submit.
    temp_bytes: u64,
    /// Bytes retained by busy and idle scratch buffers.
    scratch_bytes: u64,
    peak_transient_buffer_bytes: u64,
    /// An occlusion query was begun in the open render pass and not ended yet: [`CommandStream::end_pass`] ends it.
    occlusion_open: bool,
    /// Pass commands recorded so far (a draw path that caches the state it set in the open pass compares this with
    /// the value it saw after its own last command: a difference means someone else drew or set state in the pass).
    pass_cmds: u64,
    /// Passes begun so far (never reset): tells whether the open pass is the one a cached state belongs to.
    pass_serial: u64,
    /// Commands recorded right after the open render pass ends (see [`CommandStream::set_pass_epilogue`]).
    epilogue: Vec<Command>,
    last_upload: Option<LastUpload>,
    /// Commands of a compute pass that runs right before the open render pass (see [`CommandStream::prepass_push`]).
    prepass: Vec<Command>,
    /// Changes whenever the pre-pass commands are placed in the list: tells whether a [`PrepassPos`] is still valid.
    prepass_serial: u64,
    /// Commands placed before the open pass so far (marks taken earlier are that much further back).
    spliced: usize,
    /// `spliced` at the last [`CommandStream::command_mark`].
    mark_spliced: usize,
    /// The mark [`CommandStream::command_mark`] gave last (0 after a submission).
    last_mark: usize,
    /// Render passes left out because they did nothing (see [`CommandStream::end_pass`]).
    passes_left_out: u64,
    /// A render pass for other targets than the open pass's sets that pass aside instead of ending it (see [`CommandStream::set_lanes`]).
    lanes: bool,
    /// The passes set aside, each for other targets than the open pass's and the others'.
    parked: Vec<Parked>,
    /// The commands of the open render pass while `in_lane` (a pass begun with lanes on records into a vector of its own, so that
    /// setting it aside and going on with it are moves, not copies of everything it recorded); empty otherwise.
    lane: Vec<Command>,
    /// The open render pass is in `lane` (its `BeginRenderPass` at index 0) and not at the end of the list.
    in_lane: bool,
    /// Emptied vectors of passes, kept for the next ones.
    spare_lanes: Vec<Vec<Command>>,
    /// The occlusion query set of render passes that name none (see [`CommandStream::set_default_occlusion_set`]).
    default_occlusion_set: Option<crate::QuerySetId>,
    /// GPU predication of draws and dispatches (see [`gate`]).
    gate: gate::GateState,
}

/// Where a command added by [`CommandStream::prepass_push`] is, while the pre-pass commands are not placed yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PrepassPos {
    serial: u64,
    index: usize,
}

/// Total bytes of idle scratch buffers a stream keeps.
const SCRATCH_POOL_MAX: u64 = 128 << 20;

/// Bytes of idle data stores kept for reuse (`store_buffer`).
const STORE_POOL_MAX: u64 = 64 << 20;

/// Submits an idle data store waits for reuse before it is released.
const STORE_IDLE_SUBMITS: u64 = 120;
/// Bytes of idle upload buffers kept for reuse (`stage`).
const UPLOAD_POOL_MAX: u64 = 64 << 20;
/// Idle textures kept for reuse (`pooled_texture`).
const TEXTURE_POOL_MAX: usize = 16;
/// Submits an idle upload buffer or pooled texture waits for reuse before it is released.
const POOL_IDLE_SUBMITS: u64 = 600;
/// Bound transient (non-pooled) allocations kept alive until the next submit.
const TEMP_BUFFER_LIMIT: u64 = 16 << 20;

/// Arena memory of the adapter (`ARENA_SIZE` bytes, the stream's to write until the submission that uploads it).
#[derive(Clone, Copy)]
struct ArenaMemory(std::ptr::NonNull<u8>);

// SAFETY: memory the adapter gave the stream for its own use (only the stream, under `&mut self`, reaches it).
unsafe impl Send for ArenaMemory {}
unsafe impl Sync for ArenaMemory {}

/// The arena's bytes: the adapter's memory, else the stream's own.
fn arena_bytes(own: &mut [u8], ext: Option<ArenaMemory>) -> &mut [u8] {
    match ext {
        // SAFETY: `ARENA_SIZE` bytes the adapter gave the stream to write until it submits them (see `arena_memory`).
        Some(m) => unsafe { std::slice::from_raw_parts_mut(m.0.as_ptr(), ARENA_SIZE) },
        None => own,
    }
}

impl CommandStream {
    /// A stream with its own arena buffer.
    pub fn new(adapter: SharedAdapter) -> Self {
        crate::profile::start();
        let arena_buffer = adapter.create_buffer(&BufferDesc {
            label: "Twilight upload arena",
            size: (ARENA_SIZE + ARENA_SLACK) as u64,
            usage: ARENA_USAGE,
        });
        let mut s = CommandStream {
            adapter,
            list: CommandList::default(),
            open: Open::None,
            passes: 0,
            arena_buffer,
            arena: Vec::new(),
            arena_ext: None,
            arena_used: 0,
            submissions: 0,
            last_flush: now_us(),
            timed_submits: true,
            retire_epoch: 0,
            flush_wanted: false,
            retired: Vec::new(),
            scratch_busy: Vec::new(),
            hold_transients: false,
            scratch_idle: Vec::new(),
            store_busy: Vec::new(),
            store_busy_bytes: 0,
            store_idle: Vec::new(),
            upload_busy: Vec::new(),
            upload_idle: Vec::new(),
            texture_busy: Vec::new(),
            texture_idle: Vec::new(),
            temp_bytes: 0,
            scratch_bytes: 0,
            peak_transient_buffer_bytes: 0,
            occlusion_open: false,
            pass_cmds: 0,
            pass_serial: 0,
            epilogue: Vec::new(),
            last_upload: None,
            prepass: Vec::new(),
            prepass_serial: 0,
            spliced: 0,
            mark_spliced: 0,
            last_mark: 0,
            passes_left_out: 0,
            lanes: false,
            parked: Vec::new(),
            lane: Vec::new(),
            in_lane: false,
            spare_lanes: Vec::new(),
            default_occlusion_set: None,
            gate: Default::default(),
        };
        s.next_arena();
        s
    }

    /// Render passes begun without an occlusion query set get `set` (a pass counts only between its
    /// `BeginOcclusionQuery` and `EndOcclusionQuery` commands, so attaching it changes nothing else): with one set on
    /// every pass, a pass that counts and one that does not are the same targets, and occlusion queries that begin and
    /// end between draws need no new pass.
    pub fn set_default_occlusion_set(&mut self, set: Option<crate::QuerySetId>) {
        self.default_occlusion_set = set;
    }

    /// See [`CommandStream::set_default_occlusion_set`].
    pub fn default_occlusion_set(&self) -> Option<crate::QuerySetId> {
        self.default_occlusion_set
    }

    /// The adapter the stream submits to.
    pub fn adapter(&self) -> &SharedAdapter {
        &self.adapter
    }

    /// The arena's GPU buffer (bind it with offsets returned by [`CommandStream::arena_write`]).
    pub fn arena_buffer(&self) -> BufferId {
        self.arena_buffer
    }

    /// Free bytes in the arena.
    pub fn arena_remaining(&self) -> usize {
        ARENA_SIZE - self.arena_used
    }

    /// Times submits or not (on by default): unit tests that look at the passes of a submission turn it off, so that
    /// a test held up by the others does not see a pass split by a timed submit.
    pub fn set_timed_submits(&mut self, on: bool) {
        self.timed_submits = on;
    }

    /// Asks the context to submit after the current command (see [`CommandStream::flush_wanted`]).
    pub fn want_flush(&mut self) {
        self.flush_wanted = true;
    }

    /// Reserves `bytes` of arena space at a multiple of `align` (a power of two). `None`: larger than the arena,
    /// or the arena is full (then [`CommandStream::flush_wanted`] is set; the stream never submits by itself, the
    /// context does, through its hooks): use a temporary buffer, as [`CommandStream::stage`] does.
    pub fn arena_alloc(&mut self, bytes: usize, align: usize) -> Option<u64> {
        // Any fresh arena allocation ends the consecutive-upload window. The one exception is an exact upload,
        // which patches the existing allocation directly without calling this function.
        self.last_upload = None;
        if bytes > ARENA_SIZE {
            return None;
        }
        let off = self.arena_used.next_multiple_of(align);
        if off + bytes > ARENA_SIZE {
            self.flush_wanted = true;
            return None;
        }
        self.arena_used = off + bytes.max(4);
        Some(off as u64)
    }

    /// Copies `data` into the arena (see [`CommandStream::arena_alloc`]) and returns its offset.
    pub fn arena_write(&mut self, data: &[u8], align: usize) -> Option<u64> {
        let off = self.arena_alloc(data.len(), align)?;
        let o = off as usize;
        arena_bytes(&mut self.arena, self.arena_ext)[o..o + data.len()].copy_from_slice(data);
        Some(off)
    }

    /// Reserves an arena range and fills it in place, avoiding an intermediate upload buffer.
    pub fn arena_write_with(&mut self, bytes: usize, align: usize, mut write: impl FnMut(&mut [u8])) -> Option<u64> {
        let off = self.arena_alloc(bytes, align)? as usize;
        write(&mut arena_bytes(&mut self.arena, self.arena_ext)[off..off + bytes]);
        Some(off as u64)
    }

    /// Overwrites bytes of arena space reserved earlier (a record whose value is only known after it was written,
    /// e.g. a clamped vertex count): `offset` is a value [`CommandStream::arena_alloc`] returned in this submission.
    pub fn arena_patch(&mut self, offset: u64, data: &[u8]) {
        self.last_upload = None;
        let o = offset as usize;
        if let Some(dst) = arena_bytes(&mut self.arena, self.arena_ext).get_mut(o..o + data.len()) {
            dst.copy_from_slice(data);
        }
    }

    /// Fills `bytes` of arena space reserved earlier in this submission (see [`CommandStream::arena_patch`]) in place.
    pub fn arena_fill(&mut self, offset: u64, bytes: usize, write: impl FnOnce(&mut [u8])) {
        self.last_upload = None;
        let o = offset as usize;
        if let Some(dst) = arena_bytes(&mut self.arena, self.arena_ext).get_mut(o..o + bytes) {
            write(dst);
        }
    }

    /// Opens a render pass. When the open pass renders to the same targets it continues: a pass that only
    /// loads continues as is, and a clearing one takes over the open pass if that has not drawn yet (its clears
    /// replace the open pass's load ops). Otherwise the open pass ends and a new one begins.
    pub fn begin_render_pass(&mut self, mut desc: RenderPassDesc) -> PassStart {
        if crate::write_log::active() {
            for a in desc.color.iter().flatten() {
                crate::write_log::note_attachment(a.view);
                if let Some(r) = a.resolve_target {
                    crate::write_log::note_attachment(r);
                }
            }
            if let Some(d) = &desc.depth_stencil {
                crate::write_log::note_attachment(d.view);
            }
        }
        if self.gate.armed.is_some() && desc.clears() {
            // (A load-op clear cannot be predicated: callers clear with draws under a gate.)
            self.gate_violation();
        }
        if desc.occlusion_query_set.is_none() {
            desc.occlusion_query_set = self.default_occlusion_set;
        }
        if let Open::Render { begin, draws } = self.open {
            let open_commands = if self.in_lane { &mut self.lane } else { &mut self.list.commands };
            if let Some(Command::BeginRenderPass(cur)) = open_commands.get_mut(begin) {
                if cur.same_targets(&desc) {
                    if !desc.clears() {
                        self.end_occlusion_slot();
                        return PassStart::Continued;
                    }
                    if draws == 0 {
                        cur.merge_clears(&desc);
                        self.end_occlusion_slot();
                        return PassStart::Continued;
                    }
                }
            }
            if command_log_on() {
                log_event("pass:end<-new targets".into());
            }
        }
        if self.lanes && !desc.clears() && matches!(self.open, Open::Render { .. }) {
            // The open pass goes aside, and the pass of the targets goes on where it was left, or begins.
            self.park();
            if let Some(i) = self.parked.iter().position(|p| matches!(p.commands.first(), Some(Command::BeginRenderPass(cur)) if cur.same_targets(&desc))) {
                self.unpark(i);
                return PassStart::Continued;
            }
        } else {
            self.end_pass();
        }
        self.passes += 1;
        self.pass_serial += 1;
        self.note_pass_begun();
        if command_log_on() {
            log_event("pass:BeginRenderPass".into());
        }
        if self.lanes {
            // (A pass that may be set aside records into a vector of its own.)
            debug_assert!(!self.in_lane && self.lane.is_empty());
            self.in_lane = true;
            self.open = Open::Render { begin: 0, draws: 0 };
            self.lane.push(Command::BeginRenderPass(desc));
        } else {
            self.open = Open::Render { begin: self.list.commands.len(), draws: 0 };
            self.list.commands.push(Command::BeginRenderPass(desc));
        }
        PassStart::Started
    }

    /// A pass that goes on for a caller that asks for it again counts nothing of what that caller records (a clear or a
    /// blit drawn in the pass): an occlusion query slot still open ends (the draw path begins another for its next
    /// counted draw).
    fn end_occlusion_slot(&mut self) {
        if self.occlusion_open {
            self.pass_command(Command::EndOcclusionQuery);
        }
    }

    /// The vector the open pass records into.
    fn active(&mut self) -> &mut Vec<Command> {
        if self.in_lane {
            &mut self.lane
        } else {
            &mut self.list.commands
        }
    }

    /// A vector for the next pass set aside: an emptied one kept before, or a new one.
    fn fresh_lane(&mut self) -> Vec<Command> {
        self.spare_lanes.pop().unwrap_or_default()
    }

    /// Keeps the emptied vector of a pass for later.
    fn keep_lane(&mut self, mut v: Vec<Command>) {
        v.clear();
        if v.capacity() > 0 && self.spare_lanes.len() < 8 {
            self.spare_lanes.push(v);
        }
    }

    /// Moves the commands of the open pass from its own vector to the end of the list, where the pass is the last thing recorded
    /// (what the callers that index the list need).
    fn leave_lane(&mut self) {
        if !self.in_lane {
            return;
        }
        let base = self.list.commands.len();
        self.list.commands.append(&mut self.lane);
        self.in_lane = false;
        if let Open::Render { begin, .. } = &mut self.open {
            *begin += base;
        }
    }

    /// Lets [`CommandStream::begin_render_pass`] set the open render pass aside, instead of ending it, when the pass it begins (one
    /// that clears nothing) is for other targets: a pass that returns to targets it left goes on where it was. The passes set aside
    /// end, in the order they were set aside, when the stream ends a pass for any other reason (and the mode ends with it): a caller
    /// that alternates between targets makes one pass for each instead of one for each switch, as long as what it draws to one of them
    /// does not depend on what it draws to the others between (they all end before a copy or a compute pass is recorded, but draws
    /// in different passes are not ordered the way they were recorded). Ending a pass turns the mode off: ask for it before each pass
    /// that may be set aside.
    pub fn set_lanes(&mut self, on: bool) {
        self.lanes = on;
    }

    /// Whether [`CommandStream::set_lanes`] is on.
    pub fn lanes(&self) -> bool {
        self.lanes
    }

    /// Sets the open render pass aside (its prepass commands first: they run before it, wherever it ends up).
    fn park(&mut self) {
        self.splice_prepass();
        let Open::Render { begin, draws } = self.open else { return };
        let commands = if self.in_lane {
            self.in_lane = false;
            let next = self.fresh_lane();
            std::mem::replace(&mut self.lane, next)
        } else {
            self.list.commands.split_off(begin)
        };
        let occlusion_open = std::mem::take(&mut self.occlusion_open);
        let epilogue = std::mem::take(&mut self.epilogue);
        self.parked.push(Parked { commands, draws, occlusion_open, epilogue });
        self.open = Open::None;
        self.last_upload = None;
    }

    /// Makes the pass set aside at `index` the open one again.
    fn unpark(&mut self, index: usize) {
        let lane = self.parked.remove(index);
        debug_assert!(!self.in_lane);
        let idle = std::mem::replace(&mut self.lane, lane.commands);
        self.keep_lane(idle);
        self.in_lane = true;
        self.open = Open::Render { begin: 0, draws: lane.draws };
        self.occlusion_open = lane.occlusion_open;
        self.epilogue = lane.epilogue;
        // (What a caller cached of the pass it was in is not of this one.)
        self.pass_serial += 1;
        self.last_upload = None;
    }

    /// Ends the passes set aside.
    fn end_parked(&mut self) {
        for mut lane in std::mem::take(&mut self.parked) {
            self.list.commands.append(&mut lane.commands);
            self.keep_lane(lane.commands);
            if lane.occlusion_open {
                self.list.commands.push(Command::EndOcclusionQuery);
            }
            self.list.commands.push(Command::EndRenderPass);
            self.list.commands.extend(lane.epilogue);
        }
    }

    /// Whether an occlusion query begun in the open render pass has not ended yet.
    pub fn occlusion_open(&self) -> bool {
        self.occlusion_open
    }

    /// The open render pass, if any.
    pub fn render_pass(&self) -> Option<&RenderPassDesc> {
        match self.open {
            Open::Render { begin, .. } => match (if self.in_lane { &self.lane } else { &self.list.commands }).get(begin) {
                Some(Command::BeginRenderPass(d)) => Some(d),
                _ => None,
            },
            _ => None,
        }
    }

    /// Opens a compute pass (ending an open render pass).
    pub fn begin_compute_pass(&mut self) {
        if self.open == Open::Compute {
            return;
        }
        self.end_pass();
        self.passes += 1;
        self.note_pass_begun();
        self.open = Open::Compute;
        self.list.commands.push(Command::BeginComputePass);
    }

    /// Ends the open pass, if any. An occlusion query begun in a render pass is ended first, and the commands of
    /// [`CommandStream::set_pass_epilogue`] follow the pass.
    pub fn end_pass(&mut self) {
        match self.open {
            Open::None => {}
            Open::Render { .. } => {
                self.splice_prepass();
                let occlusion = std::mem::take(&mut self.occlusion_open);
                let Open::Render { begin, draws } = self.open else { unreachable!() };
                // A pass that drew nothing and loads and stores all its attachments changes nothing: it is left out. (On a tiled GPU
                // it is not free: the attachments are read into tile memory and written back, a full-screen copy of each.) A pass that
                // a mark was taken in stays (`take_commands_from` counts its commands).
                let unmarked = self.in_lane || begin >= self.last_mark + (self.spliced - self.mark_spliced);
                if draws == 0 && !occlusion && unmarked && no_op_pass(&self.active()[begin..]) {
                    self.active().truncate(begin);
                    self.passes_left_out += 1;
                } else {
                    if occlusion {
                        self.active().push(Command::EndOcclusionQuery);
                    }
                    self.active().push(Command::EndRenderPass);
                }
                let epilogue = std::mem::take(&mut self.epilogue);
                self.active().extend(epilogue);
                if self.in_lane {
                    // (The pass goes to the end of the list, after the passes that ended before it, before the ones set aside.)
                    let next = self.fresh_lane();
                    let mut done = std::mem::replace(&mut self.lane, next);
                    self.in_lane = false;
                    self.list.commands.append(&mut done);
                    self.keep_lane(done);
                }
            }
            Open::Compute => self.list.commands.push(Command::EndComputePass),
        }
        self.open = Open::None;
        self.lanes = false;
        if !self.parked.is_empty() {
            self.end_parked();
        }
    }

    /// Commands (copies) to record right after the open render pass ends, whoever ends it; replaces earlier ones.
    /// Cleared when a new render pass begins (the draw path sets it again for the pass it opens).
    pub fn set_pass_epilogue(&mut self, cmds: Vec<Command>) {
        self.epilogue = cmds;
    }

    /// The number of commands recorded so far: a mark for [`CommandStream::take_commands_from`].
    pub fn command_mark(&mut self) -> usize {
        // An upload recorded after a mark must remain available to take_commands_from, even if it overwrites
        // the upload immediately before the mark.
        self.last_upload = None;
        self.leave_lane();
        // (The passes set aside are before the mark, wherever they are.)
        if !self.parked.is_empty() {
            self.end_pass();
        }
        self.splice_prepass();
        self.mark_spliced = self.spliced;
        self.last_mark = self.list.commands.len();
        self.last_mark
    }

    /// Ends the open pass and removes the commands recorded since `mark` (from [`CommandStream::command_mark`]),
    /// returning them: an operation recorded through the usual helpers becomes a command list to replay later (the
    /// epilogue of a pass, see [`CommandStream::set_pass_epilogue`]). Nothing may have been submitted since.
    pub fn take_commands_from(&mut self, mark: usize) -> Vec<Command> {
        self.end_pass();
        self.last_upload = None;
        // (Commands placed before the open pass since the mark moved what followed it.)
        let mark = mark + (self.spliced - self.mark_spliced);
        self.list.commands.split_off(mark.min(self.list.commands.len()))
    }

    /// Adds a command to the compute pass that runs right before the open render pass, or before the one that begins next when
    /// none is open: work the pass's draws need done first (they read what it writes), recorded while the pass goes on instead
    /// of ending it. The commands are placed when the pass ends, between the commands recorded before the pass and the pass
    /// itself. `None`: a compute pass is open (nothing is added).
    pub fn prepass_push(&mut self, cmd: Command) -> Option<PrepassPos> {
        if self.open == Open::Compute {
            return None;
        }
        self.prepass.push(cmd);
        Some(PrepassPos { serial: self.prepass_serial, index: self.prepass.len() - 1 })
    }

    /// A command added by [`CommandStream::prepass_push`], while it is not placed yet.
    pub fn prepass_command_mut(&mut self, pos: PrepassPos) -> Option<&mut Command> {
        if pos.serial != self.prepass_serial {
            return None;
        }
        self.prepass.get_mut(pos.index)
    }

    /// Places the pre-pass commands (a compute pass) before the open render pass, which stays open.
    fn splice_prepass(&mut self) {
        if self.prepass.is_empty() {
            return;
        }
        // (Without an open render pass the commands wait for the one that begins next.)
        let Open::Render { begin, .. } = &mut self.open else { return };
        let mut cmds = Vec::with_capacity(self.prepass.len() + 2);
        cmds.push(Command::BeginComputePass);
        cmds.append(&mut self.prepass);
        cmds.push(Command::EndComputePass);
        let n = cmds.len();
        if self.in_lane {
            // (The pass is in a vector of its own: the commands go to the list, before every pass recorded this way.)
            self.list.commands.extend(cmds);
        } else {
            self.list.commands.splice(*begin..*begin, cmds);
            *begin += n;
            self.spliced += n;
        }
        self.prepass_serial += 1;
        self.passes += 1;
        self.note_pass_begun();
        self.last_upload = None;
    }

    /// The number of render passes begun so far (a cached pass state is stale when this moved).
    pub fn pass_serial(&self) -> u64 {
        self.pass_serial
    }

    /// The [`CommandStream::pass_serial`] of the render pass that is open, or of the one that begins next (when none is open and
    /// it does not continue another).
    pub fn next_pass_serial(&self) -> u64 {
        self.pass_serial + u64::from(!self.render_pass_open())
    }

    /// Whether [`CommandStream::prepass_push`] takes commands (no compute pass is open).
    pub fn prepass_open(&self) -> bool {
        self.open != Open::Compute
    }

    /// Pass commands recorded so far (see the field).
    pub fn pass_command_count(&self) -> u64 {
        self.pass_cmds
    }

    /// The last command recorded, when no pass is open or set aside (what a caller may build on: nothing ran after it).
    pub fn last_command(&self) -> Option<&Command> {
        if self.open != Open::None || !self.parked.is_empty() || self.in_lane {
            return None;
        }
        self.list.commands.last()
    }

    /// The render passes left out so far because they did nothing (see [`CommandStream::end_pass`]).
    pub fn passes_left_out(&self) -> u64 {
        self.passes_left_out
    }

    /// Whether a render pass is open.
    pub fn render_pass_open(&self) -> bool {
        matches!(self.open, Open::Render { .. })
    }

    /// Records a command of the open pass (draws are counted: see [`CommandStream::begin_render_pass`]).
    pub fn pass_command(&mut self, cmd: Command) {
        let cmd = if self.gate.armed.is_some() { self.gate_rewrite(&cmd).unwrap_or(cmd) } else { cmd };
        debug_assert!(self.open != Open::None, "pass command outside a pass: {cmd:?}");
        self.pass_cmds += 1;
        command_log(&cmd);
        match cmd {
            Command::BeginOcclusionQuery(_) => self.occlusion_open = true,
            Command::EndOcclusionQuery => self.occlusion_open = false,
            _ => {}
        }
        if let Open::Render { draws, .. } = &mut self.open {
            if matches!(
                cmd,
                Command::Draw { .. }
                    | Command::DrawIndexed { .. }
                    | Command::DrawIndirect { .. }
                    | Command::DrawIndexedIndirect { .. }
            ) {
                *draws += 1;
            }
        }
        self.active().push(cmd);
        self.last_upload = None;
    }

    /// Records a command outside passes (copies): ends the open pass first.
    pub fn command(&mut self, cmd: Command) {
        if crate::write_log::active() {
            match &cmd {
                Command::CopyBufferToTexture { dst, .. } | Command::CopyTextureToTexture { dst, .. } => crate::write_log::note_texture(dst.texture),
                _ => {}
            }
        }
        if command_log_on() && matches!(self.open, Open::Render { .. }) {
            let text = format!("{cmd:?}");
            log_event(format!("pass:end<-command {}", text.split(|c: char| c == ' ' || c == '(' || c == '{').next().unwrap_or("?")));
        }
        self.end_pass();
        self.list.commands.push(cmd);
        self.last_upload = None;
    }

    /// Releases `r` once the work recorded so far is submitted (recorded commands may still use it). Use this
    /// instead of `GraphicsAdapter::release` for anything the stream's commands may reference.
    pub fn release_after_submit(&mut self, r: Resource) {
        // EGL image storage is shared by objects of any context: it is never released (see `pin_texture`).
        if let Resource::Texture(t) = &r {
            if is_pinned(*t) {
                return;
            }
        }
        if self.is_empty() {
            self.adapter.release(r);
        } else {
            self.retired.push(r);
        }
    }

    /// Counts a pass that begins: the stream wants to be submitted after [`submit_pass_limit`] passes, or once the
    /// [`submit_interval`] passed since the last submission with earlier passes recorded.
    fn note_pass_begun(&mut self) {
        self.flush_wanted |= self.passes >= submit_pass_limit();
        if let Some(d) = submit_interval().filter(|_| self.timed_submits) {
            // (Without a clock — a browser build before the platform registered one — no submit is timed.)
            if let (Some(last), Some(now)) = (self.last_flush, now_us()) {
                self.flush_wanted |= self.passes >= 2 && now.saturating_sub(last) >= d.as_micros() as u64;
            }
        }
    }

    /// A buffer that lives until the next submit (scratch space of copies and conversions).
    pub fn temp_buffer(&mut self, label: &'static str, size: u64, usage: u32) -> BufferId {
        let size = size.max(4).next_multiple_of(4);
        self.temp_bytes = self.temp_bytes.saturating_add(size);
        self.record_transient_buffer_peak();
        if self.temp_bytes >= TEMP_BUFFER_LIMIT {
            self.flush_wanted = true;
        }
        let b = self.adapter.create_buffer(&BufferDesc { label, size, usage });
        self.retired.push(Resource::Buffer(b));
        b
    }

    /// Like [`CommandStream::temp_buffer`], but pooled (size rounded up to a power of two, at least 256 bytes) and
    /// NOT zeroed: the contents are whatever an earlier scratch use left. Only for scratch space the recorded
    /// commands write before they read. Reused after the next submit.
    pub fn scratch_buffer(&mut self, label: &'static str, size: u64, usage: u32) -> BufferId {
        let class = size.max(4).next_power_of_two().max(256);
        let b = match self.scratch_idle.iter().position(|(c, u, _)| *c == class && *u == usage) {
            Some(i) => self.scratch_idle.swap_remove(i).2,
            None => {
                self.scratch_bytes = self.scratch_bytes.saturating_add(class);
                self.record_transient_buffer_peak();
                self.adapter.create_buffer(&BufferDesc { label, size: class, usage })
            },
        };
        self.scratch_busy.push((class, usage, b));
        b
    }

    /// A buffer of exactly `size` bytes for a data store: a store of that size and usage retired by an earlier
    /// submit (`retire_store`) when there is one, else a new buffer. The second value is `true` for a reused
    /// buffer, whose contents are stale (a new one is zeroed). Applications that re-specify a store every frame
    /// (`glBufferData` orphaning) then need no new buffer per frame.
    pub fn store_buffer(&mut self, label: &'static str, size: u64, usage: u32) -> (BufferId, bool) {
        match self.store_idle.iter().rposition(|e| e.0 == size && e.1 == usage) {
            Some(i) => (self.store_idle.swap_remove(i).2, true),
            None => (self.adapter.create_buffer(&BufferDesc { label, size, usage }), false),
        }
    }

    /// Retires a data store made by `store_buffer`: the recorded commands may still use it; `store_buffer` hands it
    /// out again after the next submit (the queue orders its new writes after the work submitted before them).
    pub fn retire_store(&mut self, buffer: BufferId, size: u64, usage: u32) {
        self.store_busy.push((size, usage, buffer));
        // Retired stores are reused only after a submit: a program that re-specifies a store faster than anything else asks
        // for a submit (`glBufferData` orphaning in a loop of small draws, one render pass after another without the submit
        // interval passing) would otherwise make a new store for every one, holding them all until it waits.
        self.store_busy_bytes = self.store_busy_bytes.saturating_add(size);
        if self.store_busy_bytes >= TEMP_BUFFER_LIMIT {
            self.flush_wanted = true;
        }
    }

    /// Retired stores whose commands were submitted become reusable; stores idle for `STORE_IDLE_SUBMITS` submits
    /// and those over `STORE_POOL_MAX` are released.
    fn recycle_stores(&mut self) {
        let epoch = self.retire_epoch;
        let adapter = self.adapter.clone();
        self.store_idle.retain(|e| {
            let keep = epoch.saturating_sub(e.3) < STORE_IDLE_SUBMITS;
            if !keep {
                adapter.release(Resource::Buffer(e.2));
            }
            keep
        });
        let mut idle: u64 = self.store_idle.iter().map(|e| e.0).sum();
        self.store_busy_bytes = 0;
        for (size, usage, b) in std::mem::take(&mut self.store_busy) {
            if idle + size <= STORE_POOL_MAX {
                idle += size;
                self.store_idle.push((size, usage, b, epoch));
            } else {
                self.adapter.release(Resource::Buffer(b));
            }
        }
    }

    /// Scratch buffers whose commands were submitted go back to the pool (bounded; the rest are released).
    fn recycle_scratch(&mut self) {
        let mut idle: u64 = self.scratch_idle.iter().map(|e| e.0).sum();
        for e in std::mem::take(&mut self.scratch_busy) {
            if idle + e.0 <= SCRATCH_POOL_MAX {
                idle += e.0;
                self.scratch_idle.push(e);
            } else {
                self.scratch_bytes = self.scratch_bytes.saturating_sub(e.0);
                self.adapter.release(Resource::Buffer(e.2));
            }
        }
    }

    /// Stages `data` (length a multiple of 4) in GPU memory, in stream order: returns the buffer and offset holding
    /// it for the commands recorded next. Small uploads use the arena (the offset is a multiple of `align`, a power
    /// of two), large ones a temporary buffer (offset 0). Never submits (a full arena falls back to a temporary buffer).
    pub fn stage(&mut self, data: &[u8], align: usize) -> (BufferId, u64) {
        debug_assert!(data.len() % 4 == 0, "staged data must be a multiple of 4 bytes");
        if data.len() <= ARENA_UPLOAD_MAX {
            if let Some(off) = self.arena_write(data, align.max(4)) {
                return (self.arena_buffer, off);
            }
        }
        // (With the usages of the arena: a draw binds the staged data as a uniform, storage or vertex buffer too.)
        let b = self.upload_buffer_for(data.len() as u64);
        self.adapter.write_buffer(b, 0, data);
        (b, 0)
    }

    /// A buffer of at least `size` bytes with the arena's usages for [`CommandStream::stage`]: an idle one of the size class
    /// (a power of two) when there is one, else a new one. It is busy until the next submit, then idle again: its next
    /// `writeBuffer` is queue-ordered after the submission that read it (WebGPU queue order, the same on every backend).
    fn upload_buffer_for(&mut self, size: u64) -> BufferId {
        let class = size.max(4).next_power_of_two().max(256);
        // (Counted as a temporary: many large uploads in one submission still ask for a submit.)
        self.temp_bytes = self.temp_bytes.saturating_add(class);
        self.record_transient_buffer_peak();
        if self.temp_bytes >= TEMP_BUFFER_LIMIT {
            self.flush_wanted = true;
        }
        let b = match self.upload_idle.iter().rposition(|e| e.0 == class) {
            Some(i) => self.upload_idle.swap_remove(i).1,
            None => self.adapter.create_buffer(&BufferDesc { label: "Twilight upload", size: class, usage: ARENA_USAGE }),
        };
        self.upload_busy.push((class, b));
        b
    }

    /// A texture of `desc` that lives until the next submit, like a temporary one, but pooled: an idle texture of the same
    /// descriptor (the label aside) made for an earlier submission when there is one. Its contents are whatever an earlier
    /// use left (NOT zeroed): only for textures the recorded commands overwrite completely before they read them (a resolve
    /// target, a copy of a whole image). The stream owns it: never release it.
    pub fn pooled_texture(&mut self, desc: &TextureDesc) -> TextureId {
        let same = |d: &TextureDesc| {
            d.size == desc.size && d.mip_level_count == desc.mip_level_count && d.sample_count == desc.sample_count
                && d.dimension == desc.dimension && d.format == desc.format && d.usage == desc.usage && d.view_formats == desc.view_formats
        };
        let t = match self.texture_idle.iter().rposition(|e| same(&e.0)) {
            Some(i) => self.texture_idle.swap_remove(i).1,
            None => self.adapter.create_texture(desc),
        };
        self.texture_busy.push((desc.clone(), t));
        t
    }

    /// Upload buffers and pooled textures whose commands were submitted become reusable; idle ones unused for
    /// `POOL_IDLE_SUBMITS` submits, and those over the pool bounds, are released.
    fn recycle_pools(&mut self) {
        let epoch = self.retire_epoch;
        let adapter = self.adapter.clone();
        self.upload_idle.retain(|e| {
            let keep = epoch.saturating_sub(e.2) < POOL_IDLE_SUBMITS;
            if !keep {
                adapter.release(Resource::Buffer(e.1));
            }
            keep
        });
        let mut idle: u64 = self.upload_idle.iter().map(|e| e.0).sum();
        for (class, b) in std::mem::take(&mut self.upload_busy) {
            if idle + class <= UPLOAD_POOL_MAX {
                idle += class;
                self.upload_idle.push((class, b, epoch));
            } else {
                adapter.release(Resource::Buffer(b));
            }
        }
        self.texture_idle.retain(|e| {
            let keep = epoch.saturating_sub(e.2) < POOL_IDLE_SUBMITS;
            if !keep {
                adapter.release(Resource::Texture(e.1));
            }
            keep
        });
        for (desc, t) in std::mem::take(&mut self.texture_busy) {
            if self.texture_idle.len() < TEXTURE_POOL_MAX {
                self.texture_idle.push((desc, t, epoch));
            } else {
                adapter.release(Resource::Texture(t));
            }
        }
    }

    /// Writes `data` into `dst` at `offset` in stream order (after the commands recorded so far, before the ones
    /// recorded next). `offset` and `data.len()` must be multiples of 4 (WebGPU copy alignment).
    pub fn upload_buffer(&mut self, dst: BufferId, offset: u64, data: &[u8]) {
        debug_assert!(offset % 4 == 0 && data.len() % 4 == 0, "unaligned buffer upload");
        if data.is_empty() {
            return;
        }
        if let Some(last) = self.last_upload {
            if self.list.commands.len() == last.command + 1 && self.open == Open::None
                && last.dst == dst && last.dst_offset == offset && last.size == data.len()
            {
                let start = last.src_offset as usize;
                arena_bytes(&mut self.arena, self.arena_ext)[start..start + data.len()].copy_from_slice(data);
                return;
            }
        }
        let (src, src_offset) = self.stage(data, 4);
        self.command(Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset: offset, size: data.len() as u64 });
        if src == self.arena_buffer {
            self.last_upload = Some(LastUpload { command: self.list.commands.len() - 1, dst, dst_offset: offset, size: data.len(), src_offset });
        }
    }

    /// [`CommandStream::upload_buffer`] into a buffer that no command recorded since the last submission uses (a data
    /// store just made, or one `store_buffer` handed out again): an open render pass goes on, the copy is placed before it
    /// (nothing recorded before it reads the buffer), instead of ending it.
    pub fn upload_unused_buffer(&mut self, dst: BufferId, offset: u64, data: &[u8]) {
        debug_assert!(offset % 4 == 0 && data.len() % 4 == 0, "unaligned buffer upload");
        if data.is_empty() {
            return;
        }
        if !matches!(self.open, Open::Render { .. }) {
            return self.upload_buffer(dst, offset, data);
        }
        let (src, src_offset) = self.stage(data, 4);
        self.command_before_pass(Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset: offset, size: data.len() as u64 });
    }

    /// Whether the open render pass names `buffer` in a vertex, index or indirect buffer command (bind groups are not
    /// looked into). For diagnostics (`TWILIGHT_COMMAND_LOG`): it scans the pass.
    pub fn open_pass_names_buffer(&self, buffer: BufferId) -> bool {
        let Open::Render { begin, .. } = self.open else { return false };
        let v = if self.in_lane { &self.lane } else { &self.list.commands };
        v[begin.min(v.len())..].iter().any(|c| match c {
            Command::SetVertexBuffer { buffer: b, .. } | Command::SetIndexBuffer { buffer: b, .. } => *b == buffer,
            Command::DrawIndirect { buffer: b, .. } | Command::DrawIndexedIndirect { buffer: b, .. } => *b == buffer,
            _ => false,
        })
    }

    /// Records `cmd`, a command outside passes about resources no command recorded since the last submission uses (see
    /// [`CommandStream::upload_unused_buffer`]): before the open render pass, which goes on; with no render pass open, as
    /// [`CommandStream::command`] does.
    pub fn command_before_pass(&mut self, cmd: Command) {
        let Open::Render { begin, .. } = &mut self.open else { return self.command(cmd) };
        if self.in_lane {
            // (The pass is in a vector of its own and goes to the end of the list when it ends.)
            self.list.commands.push(cmd);
        } else {
            self.list.commands.insert(*begin, cmd);
            *begin += 1;
            self.spliced += 1;
        }
        self.last_upload = None;
        if command_log_on() {
            log_event("pass:command placed before the pass".into());
        }
    }

    /// Writes texels into a texture region in stream order. `data` holds `rows_per_image * size.depth_or_array_layers`
    /// rows of `bytes_per_row` bytes (a multiple of [`COPY_BYTES_PER_ROW_ALIGNMENT`]), the layout of
    /// `copyBufferToTexture`.
    pub fn upload_texture(&mut self, data: &[u8], bytes_per_row: u32, rows_per_image: u32, dst: TextureCopy, size: Extent3d) {
        debug_assert!(bytes_per_row % COPY_BYTES_PER_ROW_ALIGNMENT == 0, "unaligned bytes_per_row");
        if data.is_empty() || size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return;
        }
        // (More than one buffer of the device holds, staged in size classes of powers of two: in parts, of whole layers, else of whole rows of a layer of
        // a format of one row of data per row of texels.)
        let max = self.adapter.device_limits().max_buffer_size.max(1);
        let max = 1u64 << (63 - max.leading_zeros());
        let layer_bytes = u64::from(bytes_per_row) * u64::from(rows_per_image);
        if data.len() as u64 > max && layer_bytes > 0 {
            let layers_per = (max / layer_bytes) as u32;
            if layers_per >= 1 {
                let mut z = 0u32;
                while z < size.depth_or_array_layers {
                    let n = layers_per.min(size.depth_or_array_layers - z);
                    let a = (u64::from(z) * layer_bytes) as usize;
                    let b = ((u64::from(z + n) * layer_bytes) as usize).min(data.len());
                    let part = TextureCopy { origin: Origin3d { z: dst.origin.z + z, ..dst.origin }, ..dst };
                    self.upload_texture(&data[a..b], bytes_per_row, rows_per_image, part, Extent3d { depth_or_array_layers: n, ..size });
                    z += n;
                }
                return;
            }
            if rows_per_image >= size.height {
                let rows_per = ((max / u64::from(bytes_per_row)) as u32).max(1);
                for z in 0..size.depth_or_array_layers {
                    let mut y = 0u32;
                    while y < size.height {
                        let n = rows_per.min(size.height - y);
                        let a = (u64::from(z) * layer_bytes + u64::from(y) * u64::from(bytes_per_row)) as usize;
                        let b = (a + n as usize * bytes_per_row as usize).min(data.len());
                        let part = TextureCopy { origin: Origin3d { y: dst.origin.y + y, z: dst.origin.z + z, ..dst.origin }, ..dst };
                        self.upload_texture(&data[a..b], bytes_per_row, n, part, Extent3d { height: n, depth_or_array_layers: 1, ..size });
                        y += n;
                    }
                }
                return;
            }
        }
        let (buffer, offset) = self.stage(data, COPY_BYTES_PER_ROW_ALIGNMENT as usize);
        self.command(Command::CopyBufferToTexture {
            src: BufferCopy { buffer, offset, bytes_per_row, rows_per_image },
            dst,
            size,
        });
    }

    /// Whether nothing is waiting to be submitted.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty() && self.lane.is_empty() && self.parked.is_empty() && self.arena_used == 0
    }

    /// Whether the stream wants to be submitted: the arena filled up (later uploads use temporary buffers) or
    /// [`ENCODED_PASS_LIMIT`] passes were recorded. The stream never submits by itself, because the context's
    /// submit hooks (uploads of persistent mappings) must run before every submission: the context checks this
    /// between commands and goes through its own `submit`.
    pub fn flush_wanted(&self) -> bool {
        self.flush_wanted
    }

    fn record_transient_buffer_peak(&mut self) {
        self.peak_transient_buffer_bytes = self.peak_transient_buffer_bytes.max(self.temp_bytes.saturating_add(self.scratch_bytes));
    }

    /// Maximum temporary and pooled scratch buffer bytes retained by this stream.
    pub fn peak_transient_buffer_bytes(&self) -> u64 {
        self.peak_transient_buffer_bytes
    }

    /// Submissions made so far.
    pub fn submissions(&self) -> u64 {
        self.submissions
    }

    /// A number that changes whenever the resources `release_after_submit` holds are released (by any flush): what was made
    /// for the commands recorded since is the same objects for as long as it stays the same.
    pub fn retire_epoch(&self) -> u64 {
        self.retire_epoch
    }

    /// Submits the recorded work (ending the open pass). `None` when there was nothing to submit.
    pub fn flush(&mut self) -> Option<SubmissionId> {
        if command_log_on() {
            if matches!(self.open, Open::Render { .. }) {
                log_event("pass:end<-flush".into());
            }
            let what = if self.is_empty() && !matches!(self.open, Open::Render { .. } | Open::Compute) {
                "empty"
            } else if self.arena_used + 64 * 1024 > ARENA_SIZE {
                "arena full"
            } else if self.passes >= submit_pass_limit() {
                "pass limit"
            } else {
                "work"
            };
            log_event(format!("pass:flush ({what})"));
        }
        self.end_pass();
        self.retire_epoch += 1;
        self.gate.new_submission();
        if self.is_empty() {
            self.retire_transients();
            self.recycle_stores();
            self.recycle_pools();
            self.temp_bytes = 0;
            self.flush_wanted = false;
            return None;
        }
        // (The arena's bytes go from the arena itself, ahead of the list's writes: no copy of them is made here.)
        let upload = self.arena_used.next_multiple_of(4);
        self.arena_used = 0;
        self.last_upload = None;
        self.passes = 0;
        self.flush_wanted = false;
        self.temp_bytes = 0;
        self.submissions += 1;
        self.last_flush = now_us();
        // (`TWILIGHT_ARENA_COPY=1`: the arena is copied into the list, as before; for comparisons.)
        static COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let id = if *COPY.get_or_init(|| std::env::var_os("TWILIGHT_ARENA_COPY").is_some_and(|v| v == "1")) {
            let mut list = std::mem::take(&mut self.list);
            if upload > 0 {
                list.writes.insert(0, BufferWrite { buffer: self.arena_buffer, offset: 0, data: arena_bytes(&mut self.arena, self.arena_ext)[..upload].to_vec() });
            }
            self.adapter.submit(list)
        } else {
            // (The list's vectors stay the stream's when the adapter encodes from them: the next submission is recorded into them.)
            let bytes: &[u8] = arena_bytes(&mut self.arena, self.arena_ext);
            let upload = (upload > 0).then(|| (self.arena_buffer, &bytes[..upload]));
            let id = self.adapter.submit_from(upload, &mut self.list);
            self.list.writes.clear();
            self.list.commands.clear();
            id
        };
        self.last_mark = 0;
        // The submitted arena memory is the adapter's now: the next arena's. (Arena memory of the adapter that was not
        // uploaded, nothing having been written to it, is still the stream's: kept.)
        if upload > 0 || self.arena_ext.is_none() {
            self.next_arena();
        }
        self.retire_transients();
        self.recycle_stores();
        self.recycle_pools();
        Some(id)
    }

    /// Like [`CommandStream::flush`], for a submission in the middle of a command (to read back what its first passes made): the
    /// scratch and temporary buffers handed out so far stay in use until the next flush, since what the command records next may
    /// bind them again (the copies of the ranges a draw reads, the records of its passes). Recycled at once, a scratch buffer would
    /// be another user's (or, past the pool's bound, released) while the command still names it.
    pub fn flush_holding_transients(&mut self) -> Option<SubmissionId> {
        self.hold_transients = true;
        let id = self.flush();
        self.hold_transients = false;
        id
    }

    /// Releases the temporary buffers and the other resources retired for the submission just made, and makes the scratch buffers
    /// reusable; or keeps them all for the next flush (see [`CommandStream::flush_holding_transients`]).
    fn retire_transients(&mut self) {
        if self.hold_transients {
            return;
        }
        for r in self.retired.drain(..) {
            self.adapter.release(r);
        }
        self.recycle_scratch();
    }

    /// Memory for the next arena: the adapter's (`GraphicsAdapter::arena_memory`), else the stream's own.
    fn next_arena(&mut self) {
        self.arena_ext = self.adapter.arena_memory(ARENA_SIZE).map(ArenaMemory);
        if self.arena_ext.is_none() && self.arena.is_empty() {
            self.arena = vec![0; ARENA_SIZE];
        }
    }
}

impl Drop for CommandStream {
    fn drop(&mut self) {
        self.flush();
        if let Some(m) = self.arena_ext.take() {
            self.adapter.arena_memory_unused(m.0);
        }
        for e in self.scratch_idle.drain(..) {
            self.adapter.release(Resource::Buffer(e.2));
        }
        for e in self.store_idle.drain(..) {
            self.adapter.release(Resource::Buffer(e.2));
        }
        for e in self.upload_idle.drain(..) {
            self.adapter.release(Resource::Buffer(e.1));
        }
        for e in self.texture_idle.drain(..) {
            self.adapter.release(Resource::Texture(e.1));
        }
        self.adapter.release(Resource::Buffer(self.arena_buffer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::NullAdapter;
    use crate::{ColorAttachment, LoadOp, TextureViewId};
    use std::sync::Arc;

    fn pass(view: u32, load: LoadOp<[f64; 4]>) -> RenderPassDesc {
        RenderPassDesc {
            color: vec![Some(ColorAttachment {
                view: TextureViewId(view),
                resolve_target: None,
                depth_slice: None,
                load,
                store: true,
            })],
            depth_stencil: None,
            occlusion_query_set: None,
        }
    }

    #[test]
    fn retired_stores_are_reused_only_after_a_submit_and_by_exact_size() {
        let mut s = CommandStream::new(Arc::new(NullAdapter::default()));
        let (a, reused) = s.store_buffer("t", 1024, 7);
        assert!(!reused);
        s.retire_store(a, 1024, 7);
        let (b, reused) = s.store_buffer("t", 1024, 7);
        assert!(!reused && b != a, "a store retired before the submit is still in use");
        s.flush();
        assert!(s.store_buffer("t", 2048, 7).1 == false, "other sizes get new buffers");
        assert!(s.store_buffer("t", 1024, 3).1 == false, "other usages get new buffers");
        assert_eq!(s.store_buffer("t", 1024, 7), (a, true));
    }

    #[test]
    fn orphaned_stores_ask_for_a_submit_once_they_hold_much_memory() {
        let mut s = CommandStream::new(Arc::new(NullAdapter::default()));
        let size = 5 << 20;
        let mut n = 0;
        while !s.flush_wanted() {
            let (b, _) = s.store_buffer("t", size, 7);
            s.retire_store(b, size, 7);
            n += 1;
        }
        assert_eq!(n, TEMP_BUFFER_LIMIT.div_ceil(size));
        s.flush();
        assert!(!s.flush_wanted());
        // (After the submit the retired stores are reused: no new memory is held, and no submit asked for.)
        for _ in 0..n {
            let (b, reused) = s.store_buffer("t", size, 7);
            assert!(reused);
            s.retire_store(b, size, 7);
        }
        assert!(s.flush_wanted(), "reused stores are busy until the next submit too");
    }

    #[test]
    fn clears_merge_into_an_undrawn_pass() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Started);
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Clear([1.0; 4]))), PassStart::Continued);
        assert!(s.render_pass().unwrap().clears());
        s.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Continued);
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Clear([0.0; 4]))), PassStart::Started);
        assert_eq!(s.begin_render_pass(pass(2, LoadOp::Load)), PassStart::Started);
        s.pass_command(draw());
        s.flush();
        let subs = a.submitted();
        assert_eq!(subs.len(), 1);
        let begins = subs[0].commands.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count();
        let ends = subs[0].commands.iter().filter(|c| matches!(c, Command::EndRenderPass)).count();
        assert_eq!((begins, ends), (3, 3));
    }

    fn draw() -> Command {
        Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
    }

    /// The passes of a submission: the view each renders to and the number of its draws.
    fn passes_of(list: &CommandList) -> Vec<(u32, usize)> {
        let mut out: Vec<(u32, usize)> = Vec::new();
        let mut open = false;
        for c in &list.commands {
            match c {
                Command::BeginRenderPass(d) => {
                    assert!(!open, "a pass begins inside a pass");
                    open = true;
                    out.push((d.color[0].as_ref().unwrap().view.0, 0));
                }
                Command::EndRenderPass => {
                    assert!(open, "a pass ends that is not open");
                    open = false;
                }
                Command::Draw { .. } => {
                    assert!(open, "a draw outside a pass");
                    out.last_mut().unwrap().1 += 1;
                }
                _ => {}
            }
        }
        assert!(!open, "a pass is not ended");
        out
    }

    #[test]
    fn passes_set_aside_go_on_where_they_were_left() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.set_lanes(true);
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Started);
        s.pass_command(draw());
        s.set_lanes(true);
        assert_eq!(s.begin_render_pass(pass(2, LoadOp::Load)), PassStart::Started);
        s.pass_command(draw());
        s.set_lanes(true);
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Continued);
        s.pass_command(draw());
        s.pass_command(draw());
        s.set_lanes(true);
        assert_eq!(s.begin_render_pass(pass(2, LoadOp::Load)), PassStart::Continued);
        s.pass_command(draw());
        assert!(s.lanes());
        s.flush();
        assert!(!s.lanes());
        assert_eq!(passes_of(&a.submitted()[0]), vec![(2, 2), (1, 3)]);
    }

    #[test]
    fn switching_between_many_passes_keeps_every_command_once_and_the_compute_work_outside_passes() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        for round in 0..50 {
            for view in 1..=4 {
                s.set_lanes(true);
                let start = s.begin_render_pass(pass(view, LoadOp::Load));
                assert_eq!(start, if round == 0 { PassStart::Started } else { PassStart::Continued }, "round {round} view {view}");
                if view == 2 {
                    s.prepass_push(Command::Dispatch { x: 1, y: 1, z: 1 });
                }
                s.pass_command(draw());
            }
        }
        s.flush();
        let list = &a.submitted()[0];
        let mut passes = passes_of(list);
        passes.sort();
        assert_eq!(passes, vec![(1, 50), (2, 50), (3, 50), (4, 50)]);
        assert_eq!(list.commands.len(), 4 * (50 + 2) + 50 * 3);
        // (Each compute pass holds its dispatch and is not inside a render pass.)
        let mut in_render = false;
        let mut dispatches = 0;
        for (i, c) in list.commands.iter().enumerate() {
            match c {
                Command::BeginRenderPass(_) => in_render = true,
                Command::EndRenderPass => in_render = false,
                Command::BeginComputePass => {
                    assert!(!in_render);
                    assert!(matches!(list.commands[i + 1], Command::Dispatch { .. }));
                    assert!(matches!(list.commands[i + 2], Command::EndComputePass));
                }
                Command::Dispatch { .. } => dispatches += 1,
                _ => {}
            }
        }
        assert_eq!(dispatches, 50);
    }

    #[test]
    fn a_resource_released_while_a_pass_is_recorded_waits_for_the_submit() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.set_lanes(true);
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(draw());
        assert!(!s.is_empty());
        s.release_after_submit(Resource::Buffer(BufferId(5)));
        assert_eq!(s.retired.len(), 1);
        s.flush();
        assert!(s.retired.is_empty());
    }

    #[test]
    fn a_copy_ends_every_pass_set_aside_and_a_clear_does_not_set_one_aside() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.set_lanes(true);
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(draw());
        s.set_lanes(true);
        s.begin_render_pass(pass(2, LoadOp::Load));
        s.pass_command(draw());
        // (The copy goes after both, and what is drawn after it begins passes of its own.)
        s.command(Command::CopyBufferToBuffer { src: BufferId(1), src_offset: 0, dst: BufferId(2), dst_offset: 0, size: 4 });
        assert!(!s.lanes());
        s.set_lanes(true);
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Started);
        s.pass_command(draw());
        // A pass that clears begins a pass of its own, after the one set aside before it.
        s.set_lanes(true);
        assert_eq!(s.begin_render_pass(pass(2, LoadOp::Clear([0.0; 4]))), PassStart::Started);
        s.pass_command(draw());
        s.flush();
        let list = &a.submitted()[0];
        let copy = list.commands.iter().position(|c| matches!(c, Command::CopyBufferToBuffer { .. })).unwrap();
        assert_eq!(passes_of(&CommandList { writes: vec![], commands: list.commands[..copy].to_vec() }), vec![(2, 1), (1, 1)]);
        assert_eq!(passes_of(&CommandList { writes: vec![], commands: list.commands[copy + 1..].to_vec() }), vec![(1, 1), (2, 1)]);
    }

    #[test]
    fn passes_end_in_the_order_they_began_when_nothing_is_set_aside() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(draw());
        assert_eq!(s.begin_render_pass(pass(2, LoadOp::Load)), PassStart::Started);
        s.pass_command(draw());
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Started);
        s.pass_command(draw());
        s.flush();
        assert_eq!(passes_of(&a.submitted()[0]), vec![(1, 1), (2, 1), (1, 1)]);
    }

    #[test]
    fn arena_is_written_before_the_commands() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        assert_eq!(s.arena_write(&[1, 2, 3], 4), Some(0));
        assert_eq!(s.arena_write(&[4], 256), Some(256));
        assert!(s.arena_alloc(ARENA_SIZE + 1, 4).is_none());
        s.flush();
        let subs = a.submitted();
        assert_eq!(subs[0].writes[0].buffer, s.arena_buffer());
        assert_eq!(subs[0].writes[0].data.len(), 260);
        assert!(s.flush().is_none());
    }

    #[test]
    fn uploads_are_ordered_and_temporaries_released_after_submit() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.upload_buffer(BufferId(77), 8, &[1, 2, 3, 4]);
        let big = vec![0u8; ARENA_UPLOAD_MAX + 4];
        s.upload_buffer(BufferId(77), 0, &big);
        s.flush();
        let cmds = &a.submitted()[0].commands;
        assert!(matches!(cmds[0], Command::CopyBufferToBuffer { dst_offset: 8, size: 4, .. }));
        let Command::CopyBufferToBuffer { src, src_offset: 0, size, .. } = cmds[1] else { panic!("{cmds:?}") };
        assert_ne!(src, s.arena_buffer());
        assert_eq!(size, big.len() as u64);
        assert!(s.retired.is_empty());
        // The upload buffer is reused by the next submission's large upload, not by one of the same submission.
        s.upload_buffer(BufferId(77), 0, &big);
        s.upload_buffer(BufferId(78), 0, &big);
        s.flush();
        let cmds = &a.submitted()[1].commands;
        let srcs: Vec<BufferId> = cmds.iter().filter_map(|c| match c { Command::CopyBufferToBuffer { src, .. } => Some(*src), _ => None }).collect();
        assert_eq!(srcs.len(), 2);
        assert!(srcs.contains(&src) && srcs[0] != srcs[1], "{srcs:?} reuse {src:?} once");
    }

    #[test]
    fn pooled_textures_are_reused_after_a_submit_by_descriptor() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        let desc = |w: u32| TextureDesc {
            label: "t",
            size: Extent3d { width: w, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: crate::TextureDimension::D2,
            format: crate::TextureFormat::Rgba8Unorm,
            usage: crate::texture_usage::COPY_DST,
            view_formats: Vec::new(),
        };
        let t = s.pooled_texture(&desc(4));
        let u = s.pooled_texture(&desc(4));
        assert_ne!(u, t, "busy until the submit");
        s.flush();
        let w = s.pooled_texture(&desc(8));
        assert!(w != t && w != u, "another size");
        let r = s.pooled_texture(&TextureDesc { label: "other", ..desc(4) });
        assert!(r == t || r == u);
    }

    // Interpret copy commands against the submission's actual staged bytes, so tests check values observed in
    // command order as well as the number of copies retained.
    fn copied_buffers(list: &CommandList) -> std::collections::HashMap<BufferId, Vec<u8>> {
        let mut buffers = std::collections::HashMap::<BufferId, Vec<u8>>::new();
        for write in &list.writes {
            let dst = buffers.entry(write.buffer).or_default();
            dst.resize(dst.len().max(write.offset as usize + write.data.len()), 0);
            dst[write.offset as usize..write.offset as usize + write.data.len()].copy_from_slice(&write.data);
        }
        for command in &list.commands {
            if let Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset, size } = *command {
                let data = buffers[&src][src_offset as usize..(src_offset + size) as usize].to_vec();
                let target = buffers.entry(dst).or_default();
                target.resize(target.len().max((dst_offset + size) as usize), 0);
                target[dst_offset as usize..(dst_offset + size) as usize].copy_from_slice(&data);
            }
        }
        buffers
    }

    #[test]
    fn consecutive_exact_uploads_keep_only_the_final_value() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        for value in 0..100 {
            s.upload_buffer(BufferId(77), 8, &[value; 64]);
        }
        assert_eq!(s.arena_used, 64);
        s.flush();
        let submissions = a.submitted();
        assert_eq!(submissions[0].commands.len(), 1);
        assert_eq!(&copied_buffers(&submissions[0])[&BufferId(77)][8..], &[99; 64]);
    }

    #[test]
    fn intervening_reads_keep_the_earlier_upload_value() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.upload_buffer(BufferId(77), 0, &[1; 4]);
        s.command(Command::CopyBufferToBuffer { src: BufferId(77), src_offset: 0, dst: BufferId(78), dst_offset: 0, size: 4 });
        s.upload_buffer(BufferId(77), 0, &[2; 4]);
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        s.upload_buffer(BufferId(77), 0, &[3; 4]);
        s.flush();
        let submissions = a.submitted();
        let buffers = copied_buffers(&submissions[0]);
        assert_eq!(buffers[&BufferId(78)], [1; 4]);
        assert_eq!(buffers[&BufferId(77)], [3; 4]);
        assert_eq!(&submissions[0].writes[0].data[..12], &[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
    }

    #[test]
    fn uploads_do_not_coalesce_across_ranges_allocations_or_submissions() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.upload_buffer(BufferId(77), 0, &[1; 8]);
        s.upload_buffer(BufferId(77), 4, &[2; 8]);
        s.upload_buffer(BufferId(77), 4, &[3; 4]);
        s.upload_buffer(BufferId(78), 4, &[4; 4]);
        s.arena_alloc(4, 4).unwrap();
        s.upload_buffer(BufferId(78), 4, &[5; 4]);
        s.flush();
        s.upload_buffer(BufferId(78), 4, &[6; 4]);
        s.flush();
        let submissions = a.submitted();
        assert_eq!(submissions[0].commands.len(), 5);
        assert_eq!(submissions[1].commands.len(), 1);
        let buffers = copied_buffers(&submissions[0]);
        assert_eq!(buffers[&BufferId(77)], [1, 1, 1, 1, 3, 3, 3, 3, 2, 2, 2, 2]);
        assert_eq!(&buffers[&BufferId(78)][4..], &[5; 4]);
        assert_eq!(&copied_buffers(&submissions[1])[&BufferId(78)][4..], &[6; 4]);
    }

    #[test]
    fn deferred_commands_keep_private_uploads_separate() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.upload_buffer(BufferId(77), 0, &[1; 4]);
        let mark = s.command_mark();
        s.upload_buffer(BufferId(77), 0, &[2; 4]);
        let deferred = s.take_commands_from(mark);
        assert_eq!(deferred.len(), 1);
        s.upload_buffer(BufferId(77), 0, &[3; 4]);
        for cmd in deferred { s.command(cmd); }
        s.upload_buffer(BufferId(77), 0, &[4; 4]);
        s.flush();
        let submissions = a.submitted();
        assert_eq!(submissions[0].commands.len(), 4);
        assert_eq!(copied_buffers(&submissions[0])[&BufferId(77)], [4; 4]);
        assert_eq!(&submissions[0].writes[0].data[..16], &[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]);
    }

    #[test]
    fn full_arena_never_submits() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.arena_alloc(ARENA_SIZE - 8, 4).unwrap();
        assert!(!s.flush_wanted());
        assert_eq!(s.arena_alloc(64, 4), None);
        assert!(s.flush_wanted());
        // `stage` falls back to a temporary buffer, in stream order.
        let (_, off) = s.stage(&[1; 64], 4);
        assert_eq!(off, 0);
        assert_eq!(s.arena_used, ARENA_SIZE - 8, "the arena is untouched");
        assert_eq!(s.upload_busy.len(), 1, "an upload buffer holds the data");
        assert!(a.submitted().is_empty());
        s.flush();
        assert!(!s.flush_wanted());
        assert_eq!(a.submitted().len(), 1);
    }

    #[test]
    fn temporary_buffers_request_submit_at_cumulative_limit() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a);
        s.temp_buffer("temporary", TEMP_BUFFER_LIMIT / 2, buffer_usage::COPY_SRC);
        assert!(!s.flush_wanted());
        // The limit applies to the sum of allocations in this submission, not
        // to each individual buffer.
        s.temp_buffer("temporary", TEMP_BUFFER_LIMIT / 2, buffer_usage::COPY_SRC);
        assert!(s.flush_wanted());
        s.flush();
        assert!(!s.flush_wanted());
        s.temp_buffer("temporary", 4, buffer_usage::COPY_SRC);
        assert!(!s.flush_wanted());
    }

    #[test]
    fn transient_peak_survives_submit_and_counts_pooled_scratch_once() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a);
        s.temp_buffer("temporary", 1024, buffer_usage::COPY_SRC);
        let scratch = s.scratch_buffer("scratch", 300, buffer_usage::STORAGE);
        assert_eq!(s.peak_transient_buffer_bytes(), 1536);
        s.flush();
        assert_eq!(s.peak_transient_buffer_bytes(), 1536);
        assert_eq!(s.scratch_buffer("scratch", 300, buffer_usage::STORAGE), scratch);
        s.temp_buffer("temporary", 2048, buffer_usage::COPY_SRC);
        assert_eq!(s.peak_transient_buffer_bytes(), 2560);
        s.flush();
        s.temp_buffer("temporary", 4, buffer_usage::COPY_SRC);
        assert_eq!(s.peak_transient_buffer_bytes(), 2560);
    }

    #[test]
    fn a_submit_in_the_middle_of_a_command_keeps_its_scratch_buffers_in_use() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a);
        let scratch = s.scratch_buffer("scratch", 300, buffer_usage::STORAGE);
        // (The command goes on binding it after the submit: it is not handed out again, nor released.)
        s.flush_holding_transients();
        assert_ne!(s.scratch_buffer("scratch", 300, buffer_usage::STORAGE), scratch);
        // A submit between commands makes both reusable.
        s.flush();
        let again = [s.scratch_buffer("scratch", 300, buffer_usage::STORAGE), s.scratch_buffer("scratch", 300, buffer_usage::STORAGE)];
        assert!(again.contains(&scratch));
    }

    #[test]
    fn pass_limit_never_submits() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        for i in 0..=ENCODED_PASS_LIMIT {
            s.begin_render_pass(pass(i + 1, LoadOp::Load));
            s.pass_command(draw());
        }
        assert!(s.flush_wanted());
        assert!(a.submitted().is_empty());
        s.flush();
        assert!(!s.flush_wanted());
        assert_eq!(a.submitted()[0].commands.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count(), 1025);
    }

    #[test]
    fn query_sets_split_passes() {
        use crate::QuerySetId;
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        let with = |q: Option<u32>| RenderPassDesc { occlusion_query_set: q.map(QuerySetId), ..pass(1, LoadOp::Load) };
        assert_eq!(s.begin_render_pass(with(Some(1))), PassStart::Started);
        // The same targets and the same set continue the pass.
        assert_eq!(s.begin_render_pass(with(Some(1))), PassStart::Continued);
        s.pass_command(Command::BeginOcclusionQuery(0));
        s.pass_command(Command::DrawIndirect { buffer: BufferId(5), offset: 0 });
        s.pass_command(Command::EndOcclusionQuery);
        // A different set (or none) is a different pass.
        assert_eq!(s.begin_render_pass(with(Some(2))), PassStart::Started);
        s.pass_command(draw());
        assert_eq!(s.begin_render_pass(with(None)), PassStart::Started);
        assert_eq!(s.begin_render_pass(with(None)), PassStart::Continued);
        s.pass_command(draw());
        s.command(Command::ResolveQuerySet { set: QuerySetId(1), first: 0, count: 1, dst: BufferId(6), dst_offset: 0 });
        s.flush();
        let cmds = &a.submitted()[0].commands;
        let begins = cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count();
        let ends = cmds.iter().filter(|c| matches!(c, Command::EndRenderPass)).count();
        assert_eq!((begins, ends), (3, 3));
        // The resolve is outside every pass.
        assert!(matches!(cmds[cmds.len() - 1], Command::ResolveQuerySet { .. }));
        assert!(matches!(cmds[cmds.len() - 2], Command::EndRenderPass));
    }

    #[test]
    fn pre_pass_commands_run_before_the_pass_that_was_open_when_they_were_added() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.begin_compute_pass();
        assert!(s.prepass_push(Command::Dispatch { x: 1, y: 1, z: 1 }).is_none(), "a compute pass is open");
        s.end_pass();
        s.command(Command::ClearBuffer { buffer: BufferId(1), offset: 0, size: None });
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        let at = s.prepass_push(Command::Dispatch { x: 1, y: 1, z: 1 }).unwrap();
        s.pass_command(Command::Draw { vertex_count: 6, instance_count: 1, first_vertex: 0, first_instance: 0 });
        if let Some(Command::Dispatch { x, .. }) = s.prepass_command_mut(at) {
            *x = 7;
        }
        // The pass goes on; the commands are placed when it ends.
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Load)), PassStart::Continued);
        assert_eq!(s.pass_command_count(), 2, "the pre-pass commands are not commands of the pass");
        s.begin_render_pass(pass(2, LoadOp::Load));
        assert!(s.prepass_command_mut(at).is_none(), "placed");
        s.pass_command(draw());
        s.flush();
        let cmds = &a.submitted()[0].commands;
        let names: Vec<&str> = cmds
            .iter()
            .map(|c| match c {
                Command::ClearBuffer { .. } => "clear",
                Command::BeginComputePass => "compute",
                Command::Dispatch { x: 7, .. } => "dispatch",
                Command::EndComputePass => "end-compute",
                Command::BeginRenderPass(_) => "render",
                Command::Draw { .. } => "draw",
                Command::EndRenderPass => "end-render",
                _ => "?",
            })
            .collect();
        assert_eq!(names, ["compute", "end-compute", "clear", "compute", "dispatch", "end-compute", "render", "draw", "draw", "end-render", "render", "draw", "end-render"]);
    }

    #[test]
    fn pre_pass_commands_added_without_an_open_pass_run_before_the_pass_that_begins_next() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        assert_eq!(s.next_pass_serial(), 1);
        let at = s.prepass_push(Command::Dispatch { x: 3, y: 1, z: 1 }).unwrap();
        s.end_pass();
        s.begin_render_pass(pass(1, LoadOp::Load));
        assert_eq!(s.pass_serial(), 1);
        assert_eq!(s.next_pass_serial(), 1, "the open pass");
        assert!(matches!(s.prepass_command_mut(at), Some(Command::Dispatch { x: 3, .. })), "still to be placed");
        s.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        s.end_pass();
        assert!(s.prepass_command_mut(at).is_none(), "placed");
        s.flush();
        let cmds = &a.submitted()[0].commands;
        assert!(
            matches!(
                cmds.as_slice(),
                [Command::BeginComputePass, Command::Dispatch { x: 3, .. }, Command::EndComputePass, Command::BeginRenderPass(_), Command::Draw { .. }, Command::EndRenderPass]
            ),
            "{cmds:?}"
        );
    }

    #[test]
    fn a_mark_survives_pre_pass_commands_placed_after_it() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.begin_render_pass(pass(1, LoadOp::Load));
        let mark = s.command_mark();
        // (Placed before the pass, that is before the mark, when the copy below ends the pass.)
        s.prepass_push(Command::Dispatch { x: 1, y: 1, z: 1 });
        s.command(Command::ClearBuffer { buffer: BufferId(1), offset: 0, size: None });
        let taken = s.take_commands_from(mark);
        assert!(matches!(taken.as_slice(), [Command::EndRenderPass, Command::ClearBuffer { .. }]), "{taken:?}");
        s.flush();
        let cmds = &a.submitted()[0].commands;
        assert!(matches!(cmds.as_slice(), [Command::BeginComputePass, Command::Dispatch { .. }, Command::EndComputePass, Command::BeginRenderPass(_)]), "{cmds:?}");
    }

    #[test]
    fn passes_that_do_nothing_are_left_out() {
        use crate::QuerySetId;
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        // Loaded and stored, state set but nothing drawn: left out (the copy after it stays).
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(Command::SetViewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 });
        s.pass_command(Command::SetStencilReference(1));
        s.command(Command::ClearBuffer { buffer: BufferId(1), offset: 0, size: None });
        // A clear, a discard, a resolve or an occlusion query each do something.
        s.begin_render_pass(pass(2, LoadOp::Clear([0.0; 4])));
        let mut discard = pass(3, LoadOp::Load);
        discard.color[0].as_mut().unwrap().store = false;
        s.begin_render_pass(discard);
        let mut resolve = pass(4, LoadOp::Load);
        resolve.color[0].as_mut().unwrap().resolve_target = Some(TextureViewId(40));
        s.begin_render_pass(resolve);
        s.begin_render_pass(RenderPassDesc { occlusion_query_set: Some(QuerySetId(1)), ..pass(5, LoadOp::Load) });
        s.pass_command(Command::BeginOcclusionQuery(0));
        s.pass_command(Command::EndOcclusionQuery);
        // A pass a mark was taken in stays (the commands after the mark are taken with its end).
        s.begin_render_pass(pass(6, LoadOp::Load));
        let mark = s.command_mark();
        let taken = s.take_commands_from(mark);
        assert!(matches!(taken.as_slice(), [Command::EndRenderPass]), "{taken:?}");
        s.begin_render_pass(pass(7, LoadOp::Load));
        s.pass_command(draw());
        s.flush();
        assert_eq!(s.passes_left_out(), 1);
        let views: Vec<u32> = a.submitted()[0]
            .commands
            .iter()
            .filter_map(|c| match c {
                Command::BeginRenderPass(d) => d.color[0].as_ref().map(|c| c.view.0),
                _ => None,
            })
            .collect();
        assert_eq!(views, [2, 3, 4, 5, 6, 7]);
        assert!(matches!(a.submitted()[0].commands[0], Command::ClearBuffer { .. }));
    }

    #[test]
    fn indirect_draws_count_as_draws() {
        let a = Arc::new(NullAdapter::default());
        let mut s = CommandStream::new(a.clone());
        s.begin_render_pass(pass(1, LoadOp::Load));
        s.pass_command(Command::DrawIndexedIndirect { buffer: BufferId(5), offset: 0 });
        // Drawn: a clearing pass on the same targets must not take it over.
        assert_eq!(s.begin_render_pass(pass(1, LoadOp::Clear([0.0; 4]))), PassStart::Started);
    }
}

static PINNED: std::sync::Mutex<Vec<crate::TextureId>> = std::sync::Mutex::new(Vec::new());

/// Marks `t` as storage of an EGL image: `CommandStream::release_after_submit` leaves it alive (GL objects releasing
/// it must not destroy it while another sibling may use it; the memory is not reclaimed).
pub fn pin_texture(t: crate::TextureId) {
    let mut p = PINNED.lock().unwrap_or_else(|e| e.into_inner());
    if !p.contains(&t) {
        p.push(t);
    }
}

/// Whether `t` is pinned EGL image storage.
pub fn is_pinned(t: crate::TextureId) -> bool {
    PINNED.lock().unwrap_or_else(|e| e.into_inner()).contains(&t)
}

/// `TWILIGHT_COMMAND_LOG=1`: the pass commands recorded, by kind, printed on stderr every 5 s (what each draw costs the
/// GPU process to encode), with events of the pass bookkeeping (`pass:` entries: passes begun, continued and why they ended).
pub fn command_log_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_COMMAND_LOG").is_some_and(|v| v != "0"))
}

fn command_log(cmd: &Command) {
    if !command_log_on() {
        return;
    }
    if let Command::SetBindGroup { index, dynamic_offsets, .. } = cmd {
        log_event(format!("SetBindGroup#{index}/{}dyn", dynamic_offsets.len()));
        return;
    }
    let text = format!("{cmd:?}");
    let name = text.split(|c: char| c == ' ' || c == '(' || c == '{').next().unwrap_or("?").to_string();
    log_event(name);
}

/// Counts an event in the `TWILIGHT_COMMAND_LOG` report (callers check [`command_log_on`] first).
pub fn log_event(name: String) {
    use std::sync::Mutex;
    static LOG: Mutex<Option<(std::collections::HashMap<String, u64>, u64)>> = Mutex::new(None);
    let mut g = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let now = now_us().unwrap_or(0);
    let (counts, since) = g.get_or_insert_with(|| (Default::default(), now));
    *counts.entry(name).or_default() += 1;
    if now.saturating_sub(*since) >= 5_000_000 {
        let mut v: Vec<_> = counts.drain().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!("Twilight: pass commands in the last 5 s: {}", v.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", "));
        *since = now;
    }
}

/// Microseconds on a monotonic clock, `None` when there is none. Native: `std::time::Instant`. A browser build
/// (wasm32-unknown-unknown, where `Instant::now` panics): the clock the platform registers ([`set_clock`]; the browser's
/// `performance.now()`), none before that.
#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
pub fn now_us() -> Option<u64> {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    Some(START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64)
}

#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
static CLOCK: std::sync::OnceLock<fn() -> u64> = std::sync::OnceLock::new();

/// See [`now_us`].
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub fn now_us() -> Option<u64> {
    CLOCK.get().map(|f| f() / 1000)
}

/// Registers the clock of a browser build (nanoseconds; any epoch): the submit interval ([`submit_interval`]) is timed
/// with it.
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub fn set_clock(f: fn() -> u64) {
    let _ = CLOCK.set(f);
}

#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
static SLEEPER: std::sync::OnceLock<fn(u64)> = std::sync::OnceLock::new();

/// Registers the sleeper of a browser build (nanoseconds): an import that suspends the wasm stack (JSPI) so the page's
/// event loop runs meanwhile.
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub fn set_sleeper(f: fn(u64)) {
    let _ = SLEEPER.set(f);
}

/// Sleeps for `d` on the sleeper the platform registered ([`set_sleeper`]); returns at once without one, and in a deferred-wait
/// scope ([`crate::defer`]: no JSPI suspension there).
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub fn sleep(d: std::time::Duration) {
    if crate::defer_active() {
        return;
    }
    if let Some(f) = SLEEPER.get() {
        f(u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
    }
}
