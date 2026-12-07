//! GPU predication ("gating") of draws and dispatches: conditional rendering without waiting for the condition.
//!
//! The condition is computed on the GPU into a predicate buffer ([`CommandStream::record_predicate`]: word 1 is non-zero
//! when the gated commands run). While a [`Gate`] is armed ([`CommandStream::gate_arm`]), the stream rewrites the draws
//! and dispatches recorded through [`CommandStream::pass_command`]:
//!
//! * `Draw` / `DrawIndexed` / `DrawIndirect` / `DrawIndexedIndirect` (render passes): the parameters (from the arena for
//!   direct draws, from the command's buffer for indirect ones) are copied by a one-invocation compute job in the pass's
//!   pre-pass into an indirect-argument buffer of the stream, as they are when the predicate holds and as zeros when it
//!   does not; the draw becomes an indirect draw of the copy. (The pre-pass runs right before the render pass, after
//!   everything recorded before the pass began: after the predicate's computation.)
//! * `Dispatch` / `DispatchIndirect` (compute passes): the same copy runs in the compute pass right before the dispatch
//!   (which becomes `DispatchIndirect`); the pass's pipeline and bind group 0 are set again after it.
//!
//! What cannot be gated is counted in [`CommandStream::gate_violations`] (render pass load-op clears; a draw with a first
//! instance on a device without `indirect-first-instance`, which then runs ungated): callers keep such work out of a gate.
//! Only core WebGPU is used (compute, storage buffers, indirect draws and dispatches).

use crate::{
    buffer_usage, BindGroupDesc, BindGroupEntry, BindGroupId, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutId,
    BindingResource, BindingType, BufferBindingType, BufferId, Command, ComputePipelineDesc, ComputePipelineId, GraphicsAdapter,
    PipelineLayoutDesc, ProgrammableStage, Resource, ShaderModuleDesc,
};

use super::{CommandStream, Open};

/// Bytes of an indirect-argument record of the gate (draw: 4 or 5 words; dispatch: 3).
pub const GATE_RECORD: u64 = 32;
/// Records of one argument buffer.
pub const GATE_RECORDS: u32 = 2048;
/// Bytes of a predicate buffer: word 0 the condition's raw value (OR of its sources), word 1 the predicate.
pub const PREDICATE_BYTES: u64 = 16;

/// Usage of a predicate buffer.
pub const PREDICATE_USAGE: u32 = buffer_usage::STORAGE | buffer_usage::COPY_DST | buffer_usage::COPY_SRC;

/// The copy job: `dst[job.dst + i] = predicate ? src[job.src + i] : 0` for `i < job.words`.
pub const GATE_COPY_WGSL: &str = r#"
struct Job { src: u32, dst: u32, words: u32, pad: u32 }
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read> pred: array<u32, 4>;
@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(1)
fn main() {
    let on = pred[1] != 0u;
    for (var i = 0u; i < job.words; i = i + 1u) {
        dst[job.dst + i] = select(0u, src[job.src + i], on);
    }
}
"#;

/// The predicate: ORs `src[list[4 + i]]` for `i < list[0]` into word 0 of `pred` (flags `list[1]`: bit 0 starts from zero
/// instead of the word's value, bit 1 inverts the predicate, bit 2 the condition is known to be non-zero) and sets word 1
/// to `(word 0 != 0) != inverted`.
pub const GATE_PREDICATE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> list: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> pred: array<u32, 4>;
@compute @workgroup_size(1)
fn main() {
    let count = list[0];
    let flags = list[1];
    var acc = select(pred[0], 0u, (flags & 1u) != 0u);
    if ((flags & 4u) != 0u) {
        acc = 1u;
    }
    for (var i = 0u; i < count; i = i + 1u) {
        acc = acc | src[list[4u + i]];
    }
    pred[0] = acc;
    pred[1] = select(0u, 1u, (acc != 0u) != ((flags & 2u) != 0u));
}
"#;

/// Flags of a predicate step ([`CommandStream::record_predicate`]).
pub const PRED_INIT: u32 = 1;
pub const PRED_INVERTED: u32 = 2;
pub const PRED_KNOWN_NONZERO: u32 = 4;

/// The pipelines of gating (one set per device; see [`GatePipelines::new`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GatePipelines {
    pub copy: ComputePipelineId,
    pub copy_layout: BindGroupLayoutId,
    pub predicate: ComputePipelineId,
    pub predicate_layout: BindGroupLayoutId,
}

impl GatePipelines {
    pub fn new(adapter: &dyn GraphicsAdapter) -> GatePipelines {
        let entry = |binding: u32, ty: BufferBindingType, dynamic: bool| BindGroupLayoutEntry {
            binding,
            visibility: crate::shader_stage::COMPUTE,
            ty: BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: 0 },
        };
        let copy_layout = adapter.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![
                entry(0, BufferBindingType::Uniform, true),
                entry(1, BufferBindingType::ReadOnlyStorage, false),
                entry(2, BufferBindingType::ReadOnlyStorage, false),
                entry(3, BufferBindingType::Storage, false),
            ],
        });
        let predicate_layout = adapter.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![
                entry(0, BufferBindingType::ReadOnlyStorage, false),
                entry(1, BufferBindingType::ReadOnlyStorage, false),
                entry(2, BufferBindingType::Storage, false),
            ],
        });
        let pipeline = |label: &str, wgsl: &str, bgl: BindGroupLayoutId| {
            let module = adapter.create_shader_module(&ShaderModuleDesc { label: label.into(), wgsl: wgsl.into() });
            let layout = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
            adapter.create_compute_pipeline(&ComputePipelineDesc {
                label: label.into(),
                layout,
                compute: ProgrammableStage { module, entry_point: "main".into() },
            })
        };
        GatePipelines {
            copy: pipeline("Twilight gate copy", GATE_COPY_WGSL, copy_layout),
            copy_layout,
            predicate: pipeline("Twilight gate predicate", GATE_PREDICATE_WGSL, predicate_layout),
            predicate_layout,
        }
    }
}

/// An armed gate: the predicate buffer (see the module docs) and what is gated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Gate {
    pub pred: BufferId,
    pub pipelines: GatePipelines,
    /// Gate the draws of render passes.
    pub draws: bool,
    /// Gate the dispatches of compute passes.
    pub dispatches: bool,
    /// The device has `indirect-first-instance` (else a draw with a first instance cannot be gated).
    pub first_instance: bool,
}

/// The gate state of a stream.
#[derive(Default)]
pub(crate) struct GateState {
    pub(crate) armed: Option<Gate>,
    /// The argument buffer of this submission and the records used in it.
    args: Option<(BufferId, u32)>,
    /// Bind groups of copy jobs made in this submission: (params buffer, source, source window, args, predicate).
    groups: Vec<((BufferId, BufferId, u64, BufferId, BufferId), BindGroupId)>,
    violations: u64,
    gated: u64,
}

impl GateState {
    /// A submission was made: its argument buffer and bind groups are not used again.
    pub(crate) fn new_submission(&mut self) {
        self.args = None;
        self.groups.clear();
    }
}

/// What a gated command becomes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Rewrite {
    /// Leave the command as it is (not gated, or it does nothing anyway).
    Keep,
    /// Copy `words` words from `src` at byte `offset` (gated) and issue the indirect form of the command.
    Copy { src: Option<(BufferId, u64)>, words: u32 },
}

/// How `cmd` is gated (`draws` / `dispatches`: what the gate covers; `first_instance`: see [`Gate`]). `None`: it cannot be
/// (a violation; it runs ungated).
pub(crate) fn plan(cmd: &Command, draws: bool, dispatches: bool, first_instance: bool) -> Option<Rewrite> {
    Some(match *cmd {
        Command::Draw { vertex_count, instance_count, first_instance: fi, .. } if draws => {
            if vertex_count == 0 || instance_count == 0 {
                Rewrite::Keep
            } else if fi != 0 && !first_instance {
                return None;
            } else {
                Rewrite::Copy { src: None, words: 4 }
            }
        }
        Command::DrawIndexed { index_count, instance_count, first_instance: fi, .. } if draws => {
            if index_count == 0 || instance_count == 0 {
                Rewrite::Keep
            } else if fi != 0 && !first_instance {
                return None;
            } else {
                Rewrite::Copy { src: None, words: 5 }
            }
        }
        Command::DrawIndirect { buffer, offset } if draws => Rewrite::Copy { src: Some((buffer, offset)), words: 4 },
        Command::DrawIndexedIndirect { buffer, offset } if draws => Rewrite::Copy { src: Some((buffer, offset)), words: 5 },
        Command::Dispatch { x, y, z } if dispatches => {
            if x == 0 || y == 0 || z == 0 {
                Rewrite::Keep
            } else {
                Rewrite::Copy { src: None, words: 3 }
            }
        }
        Command::DispatchIndirect { buffer, offset } if dispatches => Rewrite::Copy { src: Some((buffer, offset)), words: 3 },
        _ => Rewrite::Keep,
    })
}

/// The parameter words of a direct command.
fn direct_words(cmd: &Command) -> [u32; 5] {
    match *cmd {
        Command::Draw { vertex_count, instance_count, first_vertex, first_instance } => [vertex_count, instance_count, first_vertex, first_instance, 0],
        Command::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
            [index_count, instance_count, first_index, base_vertex as u32, first_instance]
        }
        Command::Dispatch { x, y, z } => [x, y, z, 0, 0],
        _ => [0; 5],
    }
}

/// The indirect form of `cmd` reading its parameters at `offset` of `args`.
fn indirect_form(cmd: &Command, args: BufferId, offset: u64) -> Command {
    match cmd {
        Command::Draw { .. } | Command::DrawIndirect { .. } => Command::DrawIndirect { buffer: args, offset },
        Command::DrawIndexed { .. } | Command::DrawIndexedIndirect { .. } => Command::DrawIndexedIndirect { buffer: args, offset },
        _ => Command::DispatchIndirect { buffer: args, offset },
    }
}

impl CommandStream {
    /// Arms `gate` (`None`: disarms); returns the gate armed before.
    pub fn gate_arm(&mut self, gate: Option<Gate>) -> Option<Gate> {
        std::mem::replace(&mut self.gate.armed, gate)
    }

    /// The armed gate.
    pub fn gate_armed(&self) -> Option<Gate> {
        self.gate.armed
    }

    /// Commands recorded under an armed gate that could not be gated (they ran unconditionally) so far.
    pub fn gate_violations(&self) -> u64 {
        self.gate.violations
    }

    /// Commands gated so far.
    pub fn gated_commands(&self) -> u64 {
        self.gate.gated
    }

    /// Notes work recorded under an armed gate that cannot be gated (it runs unconditionally).
    pub fn gate_violation(&mut self) {
        if self.gate.armed.is_some() {
            self.gate.violations += 1;
            if command_log_on_or_debug() {
                eprintln!("Twilight: work under conditional rendering that cannot be predicated on the GPU runs unconditionally");
            }
        }
    }

    /// Records (outside any pass) a step of the predicate in `pred` ([`PREDICATE_BYTES`] bytes, [`PREDICATE_USAGE`]): ORs the
    /// words at byte offsets `word_offsets` (multiples of 4) of `src` (which needs `STORAGE` usage) into it; `flags`:
    /// [`PRED_INIT`], [`PRED_INVERTED`], [`PRED_KNOWN_NONZERO`]. `src` is bound from `window` (a multiple of 256 at most the
    /// smallest offset) to the end of the last word.
    pub fn record_predicate(&mut self, pipes: &GatePipelines, pred: BufferId, src: BufferId, word_offsets: &[u64], flags: u32) {
        let armed = self.gate.armed.take();
        let window = word_offsets.iter().copied().min().unwrap_or(0) & !255;
        let end = word_offsets.iter().copied().max().map_or(window + 4, |o| o + 4);
        let mut list: Vec<u32> = vec![word_offsets.len() as u32, flags, 0, 0];
        list.extend(word_offsets.iter().map(|o| ((o - window) / 4) as u32));
        let bytes: Vec<u8> = list.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (lb, lo) = self.stage(&bytes, 256);
        let group = self.adapter.create_bind_group(&BindGroupDesc {
            layout: pipes.predicate_layout,
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: lb, offset: lo, size: Some(bytes.len() as u64) } },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: src, offset: window, size: Some(end - window) } },
                BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: pred, offset: 0, size: Some(PREDICATE_BYTES) } },
            ],
        });
        self.retired.push(Resource::BindGroup(group));
        self.end_pass();
        self.begin_compute_pass();
        self.pass_command(Command::SetComputePipeline(pipes.predicate));
        self.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.pass_command(Command::Dispatch { x: 1, y: 1, z: 1 });
        self.end_pass();
        self.gate.armed = armed;
    }

    /// Sets the predicate in `pred` from the host (a condition known without the GPU): recorded in stream order.
    pub fn write_predicate(&mut self, pred: BufferId, value: bool) {
        let armed = self.gate.armed.take();
        let words = [u32::from(value), u32::from(value), 0, 0];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.upload_buffer(pred, 0, &bytes);
        self.gate.armed = armed;
    }

    /// The pass command `cmd` under the armed gate: the command to record instead (`None`: record `cmd`).
    pub(crate) fn gate_rewrite(&mut self, cmd: &Command) -> Option<Command> {
        let g = self.gate.armed?;
        let in_render = matches!(self.open, Open::Render { .. });
        let in_compute = self.open == Open::Compute;
        let plan = plan(cmd, g.draws && in_render, g.dispatches && in_compute, g.first_instance);
        let (src, words) = match plan {
            None => {
                self.gate_violation();
                return None;
            }
            Some(Rewrite::Keep) => return None,
            Some(Rewrite::Copy { src, words }) => (src, words),
        };
        let (src_buf, src_off) = match src {
            Some(s) => s,
            None => {
                let w = direct_words(cmd);
                let bytes: Vec<u8> = w[..words as usize].iter().flat_map(|w| w.to_le_bytes()).collect();
                self.stage(&bytes, 4)
            }
        };
        // The record in the argument buffer.
        let (args, slot) = match self.gate.args {
            Some((b, used)) if used < GATE_RECORDS => (b, used),
            _ => (self.scratch_buffer("Twilight gate args", GATE_RECORD * u64::from(GATE_RECORDS), buffer_usage::STORAGE | buffer_usage::INDIRECT), 0),
        };
        self.gate.args = Some((args, slot + 1));
        let dst_off = u64::from(slot) * GATE_RECORD;
        // The source binding: the arena whole, another buffer from a 256-byte aligned window.
        let window = if src_buf == self.arena_buffer { 0 } else { src_off & !255 };
        let job = [((src_off - window) / 4) as u32, (dst_off / 4) as u32, words, 0];
        let job_bytes: Vec<u8> = job.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (pb, po) = self.stage(&job_bytes, 256);
        let key = (pb, src_buf, window, args, g.pred);
        let group = match self.gate.groups.iter().find(|e| e.0 == key) {
            Some(e) => e.1,
            None => {
                let src_size = if src_buf == self.arena_buffer { None } else { Some(src_off - window + u64::from(words) * 4) };
                let group = self.adapter.create_bind_group(&BindGroupDesc {
                    layout: g.pipelines.copy_layout,
                    entries: vec![
                        BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: pb, offset: 0, size: Some(16) } },
                        BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: g.pred, offset: 0, size: Some(PREDICATE_BYTES) } },
                        BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: src_buf, offset: window, size: src_size } },
                        BindGroupEntry { binding: 3, resource: BindingResource::Buffer { buffer: args, offset: 0, size: None } },
                    ],
                });
                self.retired.push(Resource::BindGroup(group));
                // (A window of another buffer is rarely used twice: only the arena's groups are kept.)
                if src_size.is_none() {
                    self.gate.groups.push((key, group));
                }
                group
            }
        };
        let job_cmds = [
            Command::SetComputePipeline(g.pipelines.copy),
            Command::SetBindGroup { index: 0, group, dynamic_offsets: vec![po as u32] },
            Command::Dispatch { x: 1, y: 1, z: 1 },
        ];
        if in_render {
            for c in job_cmds {
                if self.prepass_push(c).is_none() {
                    self.gate.violations += 1;
                    return None;
                }
            }
        } else {
            // In the compute pass, right before the dispatch: its pipeline and bind group 0 are set again after the job.
            let (pipeline, group0) = self.compute_pass_state();
            self.list.commands.extend(job_cmds);
            if let Some(p) = pipeline {
                self.list.commands.push(p);
            }
            if let Some(b) = group0 {
                self.list.commands.push(b);
            }
        }
        self.gate.gated += 1;
        Some(indirect_form(cmd, args, dst_off))
    }

    /// The last `SetComputePipeline` and `SetBindGroup` of group 0 of the open compute pass.
    fn compute_pass_state(&self) -> (Option<Command>, Option<Command>) {
        let (mut pipeline, mut group0) = (None, None);
        for c in self.list.commands.iter().rev() {
            match c {
                Command::BeginComputePass => break,
                Command::SetComputePipeline(_) if pipeline.is_none() => pipeline = Some(c.clone()),
                Command::SetBindGroup { index: 0, .. } if group0.is_none() => group0 = Some(c.clone()),
                _ => {}
            }
            if pipeline.is_some() && group0.is_some() {
                break;
            }
        }
        (pipeline, group0)
    }
}

fn command_log_on_or_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_GATE_LOG").is_some_and(|v| v != "0")) || super::command_log_on()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_of_gated_commands() {
        let d = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        assert_eq!(plan(&d, true, false, false), Some(Rewrite::Copy { src: None, words: 4 }));
        assert_eq!(plan(&d, false, true, false), Some(Rewrite::Keep), "draws are not gated by a dispatch gate");
        let empty = Command::Draw { vertex_count: 0, instance_count: 1, first_vertex: 0, first_instance: 0 };
        assert_eq!(plan(&empty, true, false, false), Some(Rewrite::Keep));
        let fi = Command::DrawIndexed { index_count: 6, instance_count: 2, first_index: 0, base_vertex: -1, first_instance: 3 };
        assert_eq!(plan(&fi, true, false, false), None, "a first instance needs indirect-first-instance");
        assert_eq!(plan(&fi, true, false, true), Some(Rewrite::Copy { src: None, words: 5 }));
        let ind = Command::DrawIndexedIndirect { buffer: BufferId(7), offset: 20 };
        assert_eq!(plan(&ind, true, false, false), Some(Rewrite::Copy { src: Some((BufferId(7), 20)), words: 5 }));
        let disp = Command::Dispatch { x: 4, y: 1, z: 1 };
        assert_eq!(plan(&disp, false, true, false), Some(Rewrite::Copy { src: None, words: 3 }));
        assert_eq!(plan(&disp, true, false, false), Some(Rewrite::Keep));
        assert_eq!(plan(&Command::Dispatch { x: 0, y: 1, z: 1 }, false, true, false), Some(Rewrite::Keep));
        assert_eq!(plan(&Command::SetStencilReference(1), true, true, true), Some(Rewrite::Keep));
        assert_eq!(direct_words(&fi), [6, 2, 0, u32::MAX, 3]);
        assert_eq!(indirect_form(&d, BufferId(9), 32), Command::DrawIndirect { buffer: BufferId(9), offset: 32 });
        assert_eq!(indirect_form(&disp, BufferId(9), 64), Command::DispatchIndirect { buffer: BufferId(9), offset: 64 });
    }

    fn stream() -> (std::sync::Arc<crate::testing::NullAdapter>, CommandStream, Gate) {
        let a = std::sync::Arc::new(crate::testing::NullAdapter::default());
        let s = CommandStream::new(a.clone());
        let pipelines = GatePipelines::new(a.as_ref());
        let pred = a.create_buffer(&crate::BufferDesc { label: "pred", size: PREDICATE_BYTES, usage: PREDICATE_USAGE });
        (a, s, Gate { pred, pipelines, draws: true, dispatches: false, first_instance: false })
    }

    #[test]
    fn gated_draws_become_indirect_draws_of_a_predicated_copy() {
        let (a, mut s, g) = stream();
        // The predicate: computed outside any pass, before the pass of the draws.
        let src = a.create_buffer(&crate::BufferDesc { label: "resolve", size: 64, usage: buffer_usage::STORAGE });
        s.record_predicate(&g.pipelines, g.pred, src, &[0, 4], PRED_INIT | PRED_INVERTED);
        s.gate_arm(Some(g));
        s.begin_render_pass(crate::RenderPassDesc { color: Vec::new(), depth_stencil: None, occlusion_query_set: None });
        s.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        s.pass_command(Command::DrawIndexedIndirect { buffer: src, offset: 20 });
        // Not gated: empty draws, and a draw whose first instance needs a feature the device lacks (counted).
        s.pass_command(Command::Draw { vertex_count: 0, instance_count: 1, first_vertex: 0, first_instance: 0 });
        s.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 2 });
        assert_eq!(s.gate_violations(), 1);
        assert_eq!(s.gate_arm(None), Some(g));
        s.pass_command(Command::Draw { vertex_count: 6, instance_count: 1, first_vertex: 0, first_instance: 0 });
        s.flush();
        let cmds = &a.submitted()[0].commands;
        let pos = |f: &dyn Fn(&Command) -> bool| cmds.iter().position(|c| f(c)).unwrap();
        let pred_pass = pos(&|c| matches!(c, Command::SetComputePipeline(p) if *p == g.pipelines.predicate));
        let copy = pos(&|c| matches!(c, Command::SetComputePipeline(p) if *p == g.pipelines.copy));
        let rp = pos(&|c| matches!(c, Command::BeginRenderPass(_)));
        assert!(pred_pass < copy && copy < rp, "predicate, then the copies of the pre-pass, then the pass: {cmds:?}");
        let copies = cmds.iter().filter(|c| matches!(c, Command::SetComputePipeline(p) if *p == g.pipelines.copy)).count();
        assert_eq!(copies, 2);
        let draws: Vec<&Command> = cmds[rp..].iter().filter(|c| matches!(c, Command::Draw { .. } | Command::DrawIndirect { .. } | Command::DrawIndexedIndirect { .. })).collect();
        assert!(matches!(draws[0], Command::DrawIndirect { offset: 0, .. }));
        assert!(matches!(draws[1], Command::DrawIndexedIndirect { offset: 32, buffer } if *buffer != src));
        assert!(matches!(draws[2], Command::Draw { vertex_count: 0, .. }));
        assert!(matches!(draws[3], Command::Draw { first_instance: 2, .. }));
        assert!(matches!(draws[4], Command::Draw { vertex_count: 6, .. }), "disarmed: drawn as recorded");
        assert_eq!(s.gated_commands(), 2);
    }

    #[test]
    fn gated_dispatches_restore_the_pass_state() {
        let (a, mut s, g) = stream();
        let g = Gate { draws: false, dispatches: true, ..g };
        let user = crate::ComputePipelineId(900);
        let group = crate::BindGroupId(901);
        s.gate_arm(Some(g));
        s.begin_compute_pass();
        s.pass_command(Command::SetComputePipeline(user));
        s.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        s.pass_command(Command::Dispatch { x: 8, y: 2, z: 1 });
        s.gate_arm(None);
        s.flush();
        let cmds = &a.submitted()[0].commands;
        let n = cmds.len();
        assert!(matches!(cmds[n - 2], Command::DispatchIndirect { offset: 0, .. }), "{cmds:?}");
        assert_eq!(cmds[n - 4], Command::SetComputePipeline(user));
        assert_eq!(cmds[n - 3], Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        assert!(matches!(cmds[n - 5], Command::Dispatch { x: 1, y: 1, z: 1 }));
        assert!(!cmds.iter().any(|c| matches!(c, Command::Dispatch { x: 8, .. })));
    }
}
