//! Conditional rendering (GL 4.6 section 10.9) without waiting: when the result of the condition's query is not known on the
//! CPU, the rendering commands are predicated on the GPU.
//!
//! The decision ([`cond_action`]): a result known on the CPU (available, or known non-zero already: a positive count of an
//! occlusion query's applied slots or of a counting query's CPU part, or a value only waiting for earlier queries to become
//! available) decides there. Otherwise an occlusion query whose sample counts are all reachable by the GPU (the slots of the
//! open submission, resolved on the spot, and the resolve buffers of the submitted ones, kept until their readback is
//! applied) gets a predicate computed on the GPU (`gpu::CommandStream::record_predicate`, once per conditional render
//! block): the command runs with the stream's gate armed, which turns its draws (or, for `glDispatchCompute*`, dispatches)
//! into indirect ones whose parameters are zero when the predicate says to discard (see `gpu::Gate`). Nothing waits. The
//! queries' own results are untouched.
//!
//! What is not predicated on the GPU (a condition only a readback can tell: indirect-draw counts of primitive queries; a
//! command whose CPU-side effects would have to be undone: transform feedback, primitive and statistics queries being
//! counted) waits for the result in the WAIT modes as before, and is drawn in the NO_WAIT modes (or where the host
//! cannot block).

use gpu::{BufferDesc, BufferId, Command, Gate, GatePipelines, Resource, PREDICATE_BYTES, PREDICATE_USAGE, PRED_INIT, PRED_INVERTED};

use super::{is_occlusion_target, Pending};
use crate::enums::*;
use crate::types::GLenum;
use crate::Context;

/// What is known about a condition's value without waiting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CondKnown {
    /// Whether the query's result is non-zero.
    Value(bool),
    /// The GPU can compute it.
    Gpu,
    /// Only waiting (or a readback) tells.
    Unknown,
}

/// What a rendering command under conditional rendering does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CondAction {
    Run,
    Discard,
    /// Run predicated on the GPU.
    Gate,
    /// Wait for the result (WAIT modes), then decide.
    Wait,
}

pub(crate) fn mode_inverted(mode: GLenum) -> bool {
    matches!(mode, GL_QUERY_WAIT_INVERTED | GL_QUERY_NO_WAIT_INVERTED | GL_QUERY_BY_REGION_WAIT_INVERTED | GL_QUERY_BY_REGION_NO_WAIT_INVERTED)
}

pub(crate) fn mode_waits(mode: GLenum) -> bool {
    matches!(mode, GL_QUERY_WAIT | GL_QUERY_WAIT_INVERTED | GL_QUERY_BY_REGION_WAIT | GL_QUERY_BY_REGION_WAIT_INVERTED)
}

/// The decision (see the module docs). `gateable`: the command can run predicated on the GPU. The NO_WAIT modes are predicated
/// too when they can be (an exact answer that costs no wait).
pub(crate) fn cond_action(known: CondKnown, inverted: bool, wait_mode: bool, gateable: bool) -> CondAction {
    match known {
        CondKnown::Value(v) => {
            if v != inverted {
                CondAction::Run
            } else {
                CondAction::Discard
            }
        }
        CondKnown::Gpu if gateable && gpu_predication_enabled() => CondAction::Gate,
        _ if wait_mode => CondAction::Wait,
        _ => CondAction::Run,
    }
}

/// `TWILIGHT_COND_GPU=0`: no GPU predication (the WAIT modes wait, as before; for comparisons).
fn gpu_predication_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_COND_GPU").is_none_or(|v| v != "0"))
}

/// The sample counts of an occlusion query the GPU can reach: (resolve buffer, slots) of submitted resolves, and the slots
/// of the open submission.
pub(crate) struct OccSources {
    /// Buffers and the byte offsets of the 32-bit words in them whose OR is the count's non-zero-ness.
    pub submitted: Vec<(BufferId, Vec<u64>)>,
    pub open: Vec<u32>,
}

impl Context {
    /// What is known about the value of query `id` without waiting (polls it).
    pub(crate) fn condition_known(&mut self, id: u32) -> CondKnown {
        // (The value itself decides, whether or not its availability still waits for earlier queries.)
        if self.poll_query(id) {
            return CondKnown::Value(self.queries.objects.get(id).is_some_and(|q| q.result != 0));
        }
        let Some(q) = self.queries.objects.get(id) else { return CondKnown::Unknown };
        match &q.pending {
            // An emulated exact GL_SAMPLES_PASSED: the GPU summed its count into `sum_buffer`.
            Pending::Counts { base: 0, .. } if q.exact && q.sum_buffer.is_some() => return CondKnown::Gpu,
            // Counts the GPU computed (geometry / tessellation emulation, transform feedback capture): their words were copied
            // for the predicate. (Counts of GPU-written draw commands are not words to OR: only a readback tells.)
            Pending::Counts { counts, reads, base: 0 } if counts.is_empty() && !reads.is_empty() && q.cond_words.is_some() && !q.cond_words_lost => {
                return CondKnown::Gpu
            }
            Pending::Counts { base, .. } if *base > 0 => return CondKnown::Value(true),
            _ => {}
        }
        if !is_occlusion_target(q.target) || q.active {
            return CondKnown::Unknown;
        }
        if q.cpu_count > 0 {
            return CondKnown::Value(true);
        }
        match self.occlusion_sources(id) {
            Some(s) if !s.submitted.is_empty() || !s.open.is_empty() => CondKnown::Gpu,
            _ => CondKnown::Unknown,
        }
    }

    /// The GPU-reachable sample counts of occlusion query `id` (`None`: some are not reachable).
    pub(crate) fn occlusion_sources(&self, id: u32) -> Option<OccSources> {
        let q = self.queries.objects.get(id)?;
        let mut submitted = Vec::new();
        if let Some(b) = q.sum_buffer {
            submitted.push((b, vec![0]));
        }
        if let Some((b, n)) = q.cond_words.filter(|_| !q.cond_words_lost) {
            if n > 0 {
                submitted.push((b, (0..u64::from(n)).map(|i| i * 4).collect()));
            }
        }
        for r in self.queries.occ_reads.values() {
            for o in r.owners.iter().filter(|o| o.name == id && o.generation == q.generation && !o.slots.is_empty()) {
                submitted.push((r.buffer?, slot_words(&o.slots)));
            }
        }
        Some(OccSources { submitted, open: q.slots.clone() })
    }

    /// Whether the current rendering command can run predicated on the GPU: nothing it does on the CPU depends on whether it
    /// runs (transform feedback's buffer offsets are kept on the CPU). The CPU counts of the active counting queries are moved
    /// onto the GPU by [`Context::with_gate_scope`].
    pub(crate) fn gate_allowed(&self) -> bool {
        let x = self.xfb_draw_state();
        !(x.active && !x.paused)
    }

    /// The active queries whose counts a command adds on the CPU: (key, name, CPU count, GPU-written counts queued).
    fn counting_snapshot(&self) -> Vec<(u32, u32, u64, usize)> {
        self.queries
            .active
            .iter()
            .filter(|(&k, _)| {
                let t = k & 0xffff;
                !is_occlusion_target(t) && t != GL_TIME_ELAPSED && t != GL_TIMESTAMP
            })
            .filter_map(|(&k, &n)| self.queries.objects.get(n).map(|q| (k, n, q.cpu_count, q.pending_counts.len())))
            .collect()
    }

    /// The conditional rendering hook of the rendering commands: whether the command is discarded. A command predicated on
    /// the GPU returns `false` with the stream's gate armed (`draws`: its draws are gated, else its dispatches); the
    /// command's caller disarms it when the command is done ([`Context::with_gate_scope`]).
    pub(crate) fn conditional_gate(&mut self, draws: bool) -> bool {
        let Some((id, mode)) = self.queries.conditional else { return false };
        let inverted = mode_inverted(mode);
        let known = self.condition_known(id);
        let gateable = self.gate_allowed();
        match cond_action(known, inverted, mode_waits(mode), gateable) {
            CondAction::Run => false,
            CondAction::Discard => true,
            CondAction::Gate => match self.condition_gate(id, inverted, draws) {
                Some(g) => {
                    self.stream.gate_arm(Some(g));
                    false
                }
                None => !self.conditional_pass(),
            },
            CondAction::Wait => !self.conditional_pass(),
        }
    }

    /// The gate of the conditional render block on query `id`, its predicate computed on the GPU the first time.
    fn condition_gate(&mut self, id: u32, inverted: bool, draws: bool) -> Option<Gate> {
        let adapter = self.adapter.clone();
        let pipelines = *self.queries.gate_pipelines.get_or_insert_with(|| GatePipelines::new(adapter.as_ref()));
        let pred = match self.queries.cond_pred {
            Some(p) => p,
            None => {
                let sources = self.occlusion_sources(id)?;
                let pred = adapter.create_buffer(&BufferDesc { label: "Twilight conditional predicate", size: PREDICATE_BYTES, usage: PREDICATE_USAGE });
                self.record_occlusion_predicate(&pipelines, pred, &sources, inverted);
                self.queries.cond_pred = Some(pred);
                pred
            }
        };
        // A draw's dispatches are gated too where they run the program's stages (side effects included): with rasterizer
        // discard (the vertex stage runs as a compute pass), and the geometry / tessellation emulation's compute passes (their
        // outputs feed only the draw's own, gated, draws). The draw path's other compute work (converted index data and the
        // like, which may be cached for later draws) runs ungated.
        let dispatches = !draws || self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) || {
            let st = self.active_stages();
            st.gs.is_some() || st.tcs.is_some() || st.tes.is_some()
        };
        Some(Gate { pred, pipelines, draws, dispatches, first_instance: adapter.features().has(gpu::Feature::IndirectFirstInstance) })
    }

    /// Records the computation of the predicate of an occlusion query from `sources` into `pred`.
    fn record_occlusion_predicate(&mut self, pipelines: &GatePipelines, pred: BufferId, sources: &OccSources, inverted: bool) {
        // (The predicate runs outside any pass; the draw path's pass, if open, ends here.)
        let armed = self.stream.gate_arm(None);
        self.end_pass();
        let mut steps: Vec<(BufferId, Vec<u64>)> = Vec::new();
        for (buffer, words) in &sources.submitted {
            steps.push((*buffer, words.clone()));
        }
        if let (false, Some(set)) = (sources.open.is_empty(), self.draw.occlusion_set) {
            // The slots of the open submission are resolved now (again at the submit, for the readback).
            let count = sources.open.iter().copied().max().unwrap_or(0) + 1;
            let dst = self.stream.scratch_buffer(
                "Twilight conditional resolve",
                u64::from(count) * 8,
                gpu::buffer_usage::QUERY_RESOLVE | gpu::buffer_usage::STORAGE,
            );
            self.stream.command(Command::ResolveQuerySet { set, first: 0, count, dst, dst_offset: 0 });
            steps.push((dst, slot_words(&sources.open)));
        }
        let flags = if inverted { PRED_INVERTED } else { 0 };
        if steps.is_empty() {
            self.stream.write_predicate(pred, inverted);
        }
        for (i, (buffer, words)) in steps.iter().enumerate() {
            self.stream.record_predicate(pipelines, pred, *buffer, words, flags | if i == 0 { PRED_INIT } else { 0 });
        }
        self.stream.gate_arm(armed);
    }

    /// Runs the rendering command `f`, disarming a gate its conditional rendering hook armed when it is done (the gate armed
    /// before it, if any, is armed again: commands nest).
    pub(crate) fn with_gate_scope<R>(&mut self, f: impl FnOnce(&mut Context) -> R) -> R {
        let saved = self.stream.gate_armed();
        let counting = if self.queries.conditional.is_some() && saved.is_none() { self.counting_snapshot() } else { Vec::new() };
        let r = f(self);
        if let (Some(g), None) = (self.stream.gate_armed(), saved) {
            self.gate_counts(g.pred, &counting);
        }
        self.stream.gate_arm(saved);
        r
    }

    /// The counts a predicated command added on the CPU to the active counting queries (`before`: their snapshot) are added on
    /// the GPU instead, times the predicate: a copy of the predicate word (0 or 1) read back scaled by the count.
    fn gate_counts(&mut self, pred: BufferId, before: &[(u32, u32, u64, usize)]) {
        for &(key, name, count, pending) in before {
            let Some(q) = self.queries.objects.get_mut(name) else { continue };
            if q.pending_counts.len() > pending {
                // (A count of a GPU-written draw command, read back whether or not the predicate held: reported.)
                eprintln!("Twilight: a count of a GPU-written command under conditional rendering predicated on the GPU is added unconditionally");
            }
            let delta = q.cpu_count.saturating_sub(count);
            if delta == 0 {
                continue;
            }
            q.cpu_count = count;
            let armed = self.stream.gate_arm(None);
            let word = self.adapter.create_buffer(&BufferDesc { label: "Twilight predicated count", size: 4, usage: gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST });
            self.own_query_read_buffer(word);
            self.end_pass();
            self.stream.command(Command::CopyBufferToBuffer { src: pred, src_offset: 4, dst: word, dst_offset: 0, size: 4 });
            // (Counts beyond u32 are split into reads of at most u32::MAX each.)
            let mut left = delta;
            while left > 0 {
                let part = left.min(u64::from(u32::MAX));
                self.queue_query_read(key, word, 0, part as u32);
                left -= part;
            }
            self.stream.gate_arm(armed);
        }
    }

    /// A GPU-computed word at `offset` of `buffer` is added to the result of query `name` (`queue_query_read`): it is copied
    /// into the query's condition words (in stream order, after the commands that write it).
    pub(crate) fn note_condition_word(&mut self, name: u32, buffer: BufferId, offset: u64) {
        let Some(q) = self.queries.objects.get(name) else { return };
        if q.cond_words_lost {
            return;
        }
        let (dst, used) = match q.cond_words {
            Some(c) => c,
            None => {
                let b = self.adapter.create_buffer(&BufferDesc {
                    label: "Twilight query condition words",
                    size: u64::from(COND_WORDS) * 4,
                    usage: gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_DST,
                });
                (b, 0)
            }
        };
        if used >= COND_WORDS {
            if let Some(q) = self.queries.objects.get_mut(name) {
                q.cond_words_lost = true;
            }
            return;
        }
        self.end_pass();
        self.stream.command(Command::CopyBufferToBuffer { src: buffer, src_offset: offset, dst, dst_offset: u64::from(used) * 4, size: 4 });
        if let Some(q) = self.queries.objects.get_mut(name) {
            q.cond_words = Some((dst, used + 1));
        }
    }

    /// Releases the condition words of query `name` (it begins again or is deleted).
    pub(crate) fn release_condition_words(&mut self, name: u32) {
        let Some(q) = self.queries.objects.get_mut(name) else { return };
        q.cond_words_lost = false;
        if let Some((b, _)) = q.cond_words.take() {
            self.stream.release_after_submit(Resource::Buffer(b));
        }
    }

    /// The conditional render block ends (or a new one begins): its predicate is released after the submission using it.
    pub(crate) fn release_condition_predicate(&mut self) {
        if let Some(p) = self.queries.cond_pred.take() {
            self.stream.release_after_submit(Resource::Buffer(p));
        }
    }
}

/// Words a query keeps for its condition (more: only a readback tells).
const COND_WORDS: u32 = 256;

/// Byte offsets of both words of each 8-byte slot (an OR of the two is non-zero exactly when the count is).
fn slot_words(slots: &[u32]) -> Vec<u64> {
    let mut v: Vec<u64> = slots.iter().flat_map(|&s| [u64::from(s) * 8, u64::from(s) * 8 + 4]).collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decisions() {
        use CondAction::*;
        use CondKnown::*;
        // Known on the CPU: decided there, inverted modes flip it.
        assert_eq!(cond_action(Value(true), false, true, true), Run);
        assert_eq!(cond_action(Value(false), false, true, true), Discard);
        assert_eq!(cond_action(Value(false), true, false, false), Run);
        assert_eq!(cond_action(Value(true), true, true, true), Discard);
        // Unknown on the CPU, reachable by the GPU: predicated, whatever the mode.
        assert_eq!(cond_action(Gpu, false, true, true), Gate);
        assert_eq!(cond_action(Gpu, true, false, true), Gate);
        // Not predicable: WAIT waits, NO_WAIT draws.
        assert_eq!(cond_action(Gpu, false, true, false), Wait);
        assert_eq!(cond_action(Unknown, false, true, true), Wait);
        assert_eq!(cond_action(Unknown, true, false, true), Run);
        assert!(mode_inverted(GL_QUERY_BY_REGION_NO_WAIT_INVERTED) && !mode_inverted(GL_QUERY_BY_REGION_WAIT));
        assert!(mode_waits(GL_QUERY_BY_REGION_WAIT_INVERTED) && !mode_waits(GL_QUERY_NO_WAIT));
        assert_eq!(slot_words(&[2, 0, 2]), vec![0, 4, 16, 20]);
    }
}
