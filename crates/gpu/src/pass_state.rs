//! Redundant pass state: a command that sets what the open pass already has.
//!
//! In WebGPU the state a pass encoder was given (pipeline, bind groups, vertex and index buffers, viewport, scissor, stencil
//! reference, blend constant) persists until it is set again, bind groups across pipeline changes too, and a new pass starts
//! with none of it. Setting a value the pass already holds is a no-op that still costs the implementation its validation and
//! usage tracking (and in a browser a call into WebGPU and a message to the GPU process), so every backend drops it when it
//! turns a [`CommandList`](crate::CommandList) into WebGPU calls: `gpu-dawn`'s replay (desktop, the GPU process of
//! `gpu-remote`, and the browser-Linux guest's `/dev/webgpu`) and `gpu-web`'s submit encoding (the page's WebGPU).
//!
//! The filter runs on the list as it is submitted, not while it is recorded: recorded commands are also cut out and replayed
//! elsewhere (templates, passes set aside and resumed, pre-pass splices), and only the submitted order says what a pass holds.

use crate::{Command, IndexFormat};

/// The kind of pass the commands seen so far left open.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
enum Kind {
    #[default]
    None,
    Render,
    Compute,
}

/// What the open pass has set; feed it every command of a submission in order ([`PassState::redundant`]).
#[derive(Default, Debug)]
pub struct PassState<'a> {
    kind: Kind,
    pipeline: Option<u32>,
    bind_groups: [Option<(u32, &'a [u32])>; 8],
    vertex_buffers: [Option<(u32, u64, Option<u64>)>; 16],
    index_buffer: Option<(u32, IndexFormat, u64, Option<u64>)>,
    viewport: Option<[u32; 6]>,
    scissor: Option<[u32; 4]>,
    stencil_reference: Option<u32>,
    blend_constant: Option<[u64; 4]>,
}

/// Whether `slot` already holds `value` (then `true`); otherwise it is set to it. No slot (an index out of range): `false`.
fn same<T: PartialEq>(slot: Option<&mut Option<T>>, value: T) -> bool {
    match slot {
        Some(s) if s.as_ref() == Some(&value) => true,
        Some(s) => {
            *s = Some(value);
            false
        }
        None => false,
    }
}

impl<'a> PassState<'a> {
    /// Whether `c` sets only what the open pass already has (the backend leaves it out); records what it sets otherwise.
    /// Pass boundaries reset the state; a command outside a pass of its kind is never redundant (the backend reports it).
    pub fn redundant(&mut self, c: &'a Command) -> bool {
        let render = self.kind == Kind::Render;
        let open = self.kind != Kind::None;
        match c {
            Command::BeginRenderPass(_) => self.reset(Kind::Render),
            Command::BeginComputePass => self.reset(Kind::Compute),
            Command::EndRenderPass | Command::EndComputePass => self.reset(Kind::None),
            Command::SetRenderPipeline(p) if render => return same(Some(&mut self.pipeline), p.0),
            Command::SetComputePipeline(p) if self.kind == Kind::Compute => return same(Some(&mut self.pipeline), p.0),
            Command::SetBindGroup { index, group, dynamic_offsets } if open => {
                return same(self.bind_groups.get_mut(*index as usize), (group.0, dynamic_offsets.as_slice()))
            }
            Command::SetVertexBuffer { slot, buffer, offset, size } if render => {
                return same(self.vertex_buffers.get_mut(*slot as usize), (buffer.0, *offset, *size))
            }
            Command::SetIndexBuffer { buffer, format, offset, size } if render => {
                return same(Some(&mut self.index_buffer), (buffer.0, *format, *offset, *size))
            }
            Command::SetViewport { x, y, width, height, min_depth, max_depth } if render => {
                let v = [x, y, width, height, min_depth, max_depth].map(|f| f.to_bits());
                return same(Some(&mut self.viewport), v);
            }
            Command::SetScissorRect { x, y, width, height } if render => return same(Some(&mut self.scissor), [*x, *y, *width, *height]),
            Command::SetStencilReference(v) if render => return same(Some(&mut self.stencil_reference), *v),
            Command::SetBlendConstant(col) if render => return same(Some(&mut self.blend_constant), col.map(f64::to_bits)),
            _ => {}
        }
        false
    }

    /// The pass that the last command began could not be begun (the backend skips its commands): nothing of it is redundant.
    pub fn pass_failed(&mut self) {
        self.reset(Kind::None);
    }

    fn reset(&mut self, kind: Kind) {
        *self = PassState { kind, ..PassState::default() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    fn pass() -> Command {
        Command::BeginRenderPass(RenderPassDesc { color: vec![], depth_stencil: None, occlusion_query_set: None })
    }

    fn kept(cmds: &[Command]) -> Vec<usize> {
        let mut st = PassState::default();
        cmds.iter().enumerate().filter(|(_, c)| !st.redundant(*c)).map(|(i, _)| i).collect()
    }

    #[test]
    fn repeated_state_in_a_pass_is_dropped_and_a_new_pass_starts_empty() {
        let bg = |g, o: &[u32]| Command::SetBindGroup { index: 1, group: BindGroupId(g), dynamic_offsets: o.to_vec() };
        let vb = |o| Command::SetVertexBuffer { slot: 0, buffer: BufferId(3), offset: o, size: None };
        let cmds = vec![
            pass(),                                             // 0
            Command::SetRenderPipeline(RenderPipelineId(1)),    // 1
            Command::SetRenderPipeline(RenderPipelineId(1)),    // 2 dropped
            bg(5, &[256]),                                      // 3
            bg(5, &[256]),                                      // 4 dropped
            bg(5, &[512]),                                      // 5 other offset
            Command::SetRenderPipeline(RenderPipelineId(2)),    // 6
            bg(5, &[512]),                                      // 7 dropped: bind groups survive a pipeline change
            vb(0),                                              // 8
            vb(0),                                              // 9 dropped
            vb(16),                                             // 10
            Command::SetStencilReference(1),                    // 11
            Command::SetStencilReference(1),                    // 12 dropped
            Command::SetScissorRect { x: 0, y: 0, width: 4, height: 4 }, // 13
            Command::SetScissorRect { x: 0, y: 0, width: 4, height: 4 }, // 14 dropped
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }, // 15
            Command::EndRenderPass,                             // 16
            pass(),                                             // 17
            Command::SetRenderPipeline(RenderPipelineId(2)),    // 18 kept: a new pass
            bg(5, &[512]),                                      // 19 kept
            Command::EndRenderPass,                             // 20
            Command::SetRenderPipeline(RenderPipelineId(2)),    // 21 kept: no pass (the backend reports it)
            Command::SetRenderPipeline(RenderPipelineId(2)),    // 22 kept
        ];
        assert_eq!(kept(&cmds), [0, 1, 3, 5, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22]);
    }

    #[test]
    fn compute_and_render_state_do_not_mix() {
        let cmds = vec![
            Command::BeginComputePass,
            Command::SetComputePipeline(ComputePipelineId(1)),
            Command::SetComputePipeline(ComputePipelineId(1)), // dropped
            Command::SetRenderPipeline(RenderPipelineId(1)),   // kept: wrong pass kind
            Command::EndComputePass,
            Command::BeginComputePass,
            Command::SetComputePipeline(ComputePipelineId(1)), // kept
            Command::EndComputePass,
        ];
        assert_eq!(kept(&cmds), [0, 1, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn a_failed_pass_drops_nothing() {
        let cmds = [pass(), Command::SetRenderPipeline(RenderPipelineId(1)), Command::SetRenderPipeline(RenderPipelineId(1))];
        let mut st = PassState::default();
        assert!(!st.redundant(&cmds[0]));
        st.pass_failed();
        assert!(!st.redundant(&cmds[1]));
        assert!(!st.redundant(&cmds[2]));
    }

    #[test]
    fn out_of_range_slots_are_kept() {
        let cmds = [
            pass(),
            Command::SetBindGroup { index: 9, group: BindGroupId(1), dynamic_offsets: vec![] },
            Command::SetBindGroup { index: 9, group: BindGroupId(1), dynamic_offsets: vec![] },
        ];
        assert_eq!(kept(&cmds), [0, 1, 2]);
    }
}
