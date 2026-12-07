//! Encoder of command lists (see [`Opcode`] for the field layout).

use super::{Opcode, WireWriter};
use crate::*;

fn op(w: &mut WireWriter, o: Opcode) {
    w.u32(o as u32);
}

fn load_f64x4(w: &mut WireWriter, l: &LoadOp<[f64; 4]>) {
    match l {
        LoadOp::Load => w.u32(0),
        LoadOp::Clear(c) => {
            w.u32(1);
            c.iter().for_each(|v| w.f64(*v));
        }
    }
}

fn aspect_ops<T: Copy>(w: &mut WireWriter, a: Option<(LoadOp<T>, bool)>, put: fn(&mut WireWriter, T)) {
    w.opt(a, |w, (l, store)| {
        match l {
            LoadOp::Load => w.u32(0),
            LoadOp::Clear(v) => {
                w.u32(1);
                put(w, v);
            }
        }
        w.bool(store);
    });
}

fn render_pass(w: &mut WireWriter, d: &RenderPassDesc) {
    w.list(&d.color, |w, c| {
        w.opt(c.as_ref(), |w, c| {
            w.u32(c.view.0);
            w.opt_u32(c.resolve_target.map(|v| v.0));
            w.opt_u32(c.depth_slice);
            load_f64x4(w, &c.load);
            w.bool(c.store);
        });
    });
    w.opt(d.depth_stencil.as_ref(), |w, ds| {
        w.u32(ds.view.0);
        aspect_ops(w, ds.depth, |w, v| w.f32(v));
        aspect_ops(w, ds.stencil, |w, v| w.u32(v));
        w.bool(ds.depth_read_only);
        w.bool(ds.stencil_read_only);
    });
    w.opt_u32(d.occlusion_query_set.map(|q| q.0));
}

fn buffer_copy(w: &mut WireWriter, c: &BufferCopy) {
    w.u32(c.buffer.0);
    w.u64(c.offset);
    w.u32(c.bytes_per_row);
    w.u32(c.rows_per_image);
}

fn texture_copy(w: &mut WireWriter, c: &TextureCopy) {
    w.u32(c.texture.0);
    w.u32(c.mip_level);
    w.u32(c.origin.x);
    w.u32(c.origin.y);
    w.u32(c.origin.z);
    w.en(c.aspect);
}

fn extent(w: &mut WireWriter, e: &Extent3d) {
    w.u32(e.width);
    w.u32(e.height);
    w.u32(e.depth_or_array_layers);
}

/// Appends `cmds` (opcode word, then the fields of each command).
pub fn encode_commands(w: &mut WireWriter, cmds: &[Command]) {
    encode_commands_where(w, cmds, |_| true);
}

/// Appends the commands of `cmds` that `keep` accepts (called once per command, in order: a [`crate::PassState`] filter, for one).
pub fn encode_commands_where<'a>(w: &mut WireWriter, cmds: &'a [Command], mut keep: impl FnMut(&'a Command) -> bool) {
    for c in cmds.iter().filter(|c| keep(*c)) {
        match c {
            Command::BeginRenderPass(d) => {
                op(w, Opcode::BeginRenderPass);
                render_pass(w, d);
            }
            Command::EndRenderPass => op(w, Opcode::EndRenderPass),
            Command::BeginComputePass => op(w, Opcode::BeginComputePass),
            Command::EndComputePass => op(w, Opcode::EndComputePass),
            Command::SetRenderPipeline(p) => {
                op(w, Opcode::SetRenderPipeline);
                w.u32(p.0);
            }
            Command::SetComputePipeline(p) => {
                op(w, Opcode::SetComputePipeline);
                w.u32(p.0);
            }
            Command::SetBindGroup { index, group, dynamic_offsets } => {
                op(w, Opcode::SetBindGroup);
                w.u32(*index);
                w.u32(group.0);
                w.list(dynamic_offsets, |w, o| w.u32(*o));
            }
            Command::SetViewport { x, y, width, height, min_depth, max_depth } => {
                op(w, Opcode::SetViewport);
                for v in [x, y, width, height, min_depth, max_depth] {
                    w.f32(*v);
                }
            }
            Command::SetScissorRect { x, y, width, height } => {
                op(w, Opcode::SetScissorRect);
                for v in [x, y, width, height] {
                    w.u32(*v);
                }
            }
            Command::SetStencilReference(v) => {
                op(w, Opcode::SetStencilReference);
                w.u32(*v);
            }
            Command::SetBlendConstant(c) => {
                op(w, Opcode::SetBlendConstant);
                c.iter().for_each(|v| w.f64(*v));
            }
            Command::SetVertexBuffer { slot, buffer, offset, size } => {
                op(w, Opcode::SetVertexBuffer);
                w.u32(*slot);
                w.u32(buffer.0);
                w.u64(*offset);
                w.opt_u64(*size);
            }
            Command::SetIndexBuffer { buffer, format, offset, size } => {
                op(w, Opcode::SetIndexBuffer);
                w.u32(buffer.0);
                w.en(*format);
                w.u64(*offset);
                w.opt_u64(*size);
            }
            Command::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
                op(w, Opcode::Draw);
                for v in [vertex_count, instance_count, first_vertex, first_instance] {
                    w.u32(*v);
                }
            }
            Command::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
                op(w, Opcode::DrawIndexed);
                w.u32(*index_count);
                w.u32(*instance_count);
                w.u32(*first_index);
                w.i32(*base_vertex);
                w.u32(*first_instance);
            }
            Command::Dispatch { x, y, z } => {
                op(w, Opcode::Dispatch);
                for v in [x, y, z] {
                    w.u32(*v);
                }
            }
            Command::DrawIndirect { buffer, offset } => {
                op(w, Opcode::DrawIndirect);
                w.u32(buffer.0);
                w.u64(*offset);
            }
            Command::DrawIndexedIndirect { buffer, offset } => {
                op(w, Opcode::DrawIndexedIndirect);
                w.u32(buffer.0);
                w.u64(*offset);
            }
            Command::DispatchIndirect { buffer, offset } => {
                op(w, Opcode::DispatchIndirect);
                w.u32(buffer.0);
                w.u64(*offset);
            }
            Command::BeginOcclusionQuery(i) => {
                op(w, Opcode::BeginOcclusionQuery);
                w.u32(*i);
            }
            Command::EndOcclusionQuery => op(w, Opcode::EndOcclusionQuery),
            Command::ResolveQuerySet { set, first, count, dst, dst_offset } => {
                op(w, Opcode::ResolveQuerySet);
                w.u32(set.0);
                w.u32(*first);
                w.u32(*count);
                w.u32(dst.0);
                w.u64(*dst_offset);
            }
            Command::WriteTimestamp { set, index } => {
                op(w, Opcode::WriteTimestamp);
                w.u32(set.0);
                w.u32(*index);
            }
            Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset, size } => {
                op(w, Opcode::CopyBufferToBuffer);
                w.u32(src.0);
                w.u64(*src_offset);
                w.u32(dst.0);
                w.u64(*dst_offset);
                w.u64(*size);
            }
            Command::CopyBufferToTexture { src, dst, size } => {
                op(w, Opcode::CopyBufferToTexture);
                buffer_copy(w, src);
                texture_copy(w, dst);
                extent(w, size);
            }
            Command::CopyTextureToBuffer { src, dst, size } => {
                op(w, Opcode::CopyTextureToBuffer);
                texture_copy(w, src);
                buffer_copy(w, dst);
                extent(w, size);
            }
            Command::CopyTextureToTexture { src, dst, size } => {
                op(w, Opcode::CopyTextureToTexture);
                texture_copy(w, src);
                texture_copy(w, dst);
                extent(w, size);
            }
            Command::ClearBuffer { buffer, offset, size } => {
                op(w, Opcode::ClearBuffer);
                w.u32(buffer.0);
                w.u64(*offset);
                w.opt_u64(*size);
            }
        }
    }
}
