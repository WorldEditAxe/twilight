//! Which parts of the buffers in memory the application maps a batch of command buffers can read or write.
//!
//! The application writes mapped memory without telling the driver, so every submit compares the memory with what the GPU has
//! (see [`crate::memory`]). Comparing all of a buffer that is mapped for good costs its size at every submit (a mapped
//! 128 MiB heap: a hundred milliseconds), but a batch only reads what its commands name: the descriptors of the sets it binds,
//! the vertex, index and indirect buffers, the sources and destinations of the copies. Those parts are compared, the rest
//! when something names them. A vertex buffer is named by the draws, not by its binding: the vertices (or instances) a draw
//! reads, by the strides and attributes of the bound pipeline; for an indexed draw, the vertices from the lowest to the
//! highest index it reads, when the indices are in mapped memory (a program that writes its vertices and indices for each
//! frame into one large mapped buffer, as RBDOOM-3-BFG does, binds it at an offset and reads a little of it per draw: the
//! binding reaches to the end of the buffer).
//!
//! Whatever cannot be told from the commands is compared whole: a buffer that has a device address when the batch binds a
//! pipeline whose shaders dereference addresses (they reach any byte of it through a pointer), a sparse buffer, a command that
//! works on addresses, generated commands. (A buffer with an address that no such pipeline can reach is read only where the
//! commands name it: NVRHI gives every buffer an address, and comparing all of its mapped upload and vertex buffers at every
//! submit was most of the frame of RBDOOM-3-BFG.)

use std::sync::Arc;

use vk_types::*;

use crate::command::{Cmd, Recorded};
use crate::descriptor::{Descriptor, DescriptorSet};
use crate::resource::Buffer;
use crate::util::lock;

/// A set with more descriptors than this is not looked at one by one (a bindless set: everything is compared whole).
const MAX_SET_DESCRIPTORS: usize = 4096;

/// The end of a span that reaches the end of its buffer.
const TO_END: u64 = u64::MAX;

/// What a batch uses of the buffers that need to be compared (the candidates): per candidate the span `[from, to)` of it, the hull of
/// what the commands name.
pub struct HostUses {
    slots: gpu::FxHashMap<u64, usize>,
    spans: Vec<Option<(u64, u64)>>,
    /// The index buffer bound in the recording being looked at, of 16- or 32-bit indices (buffer, offset, size, bytes of an index):
    /// the indexed draws name the indices they read of it (an index buffer of another type, and the indirect draws, name it whole).
    index: Option<(Arc<Buffer>, u64, u64, u64)>,
    /// Something reads memory that no buffer is named for: every candidate is compared whole.
    all: bool,
    /// The vertex buffers bound in the recording being looked at, by binding: (buffer, offset, size, stride given with the bind).
    vertex: Vec<Option<(Arc<Buffer>, u64, u64, Option<u32>)>>,
    /// The vertex input of the bound graphics pipeline, by binding: (binding, stride, per instance, the end of its last
    /// attribute in an element). `None`: not known (no pipeline, or a vertex input that is dynamic state): a draw names the
    /// bound vertex buffers whole.
    layout: Option<Arc<[(u32, u32, bool, u64)]>>,
    /// The index buffer bound in the recording being looked at, of 16- or 32-bit indices (buffer, offset, size, bytes of an
    /// index): where an indexed draw's vertices are found.
    indices: Option<(Arc<Buffer>, u64, u64, u64)>,
    /// The candidates that have a device address: compared whole when a shader of the batch dereferences addresses.
    addressed: Vec<bool>,
    /// The batch binds a pipeline or shader that dereferences device addresses (or reads a descriptor heap).
    pointers: bool,
}

impl HostUses {
    pub fn new(candidates: &[&Arc<Buffer>]) -> HostUses {
        let mut uses = HostUses {
            slots: candidates.iter().enumerate().map(|(i, b)| (b.id, i)).collect(),
            spans: vec![None; candidates.len()],
            index: None,
            vertex: Vec::new(),
            layout: None,
            indices: None,
            all: false,
            addressed: candidates.iter().map(|b| b.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT != 0).collect(),
            pointers: false,
        };
        for b in candidates {
            // (A sparse buffer is made of parts in other memories; the commands that use a linear image name the image, not the
            // buffer its texels are in.)
            if b.sparse || b.is_image_backing() {
                uses.whole(b);
            }
        }
        uses
    }

    /// Every candidate is compared whole.
    pub fn everything(&mut self) {
        self.all = true;
    }

    /// A shader of the batch dereferences device addresses: the candidates that have one are compared whole.
    pub fn pointers(&mut self) {
        self.pointers = true;
    }

    /// The span of candidate `slot` to compare: `None` when the batch does not name it.
    pub fn span(&self, slot: usize) -> Option<(u64, u64)> {
        if self.all || (self.pointers && self.addressed.get(slot).copied().unwrap_or(false)) {
            return Some((0, TO_END));
        }
        self.spans.get(slot).copied().flatten()
    }

    fn add(&mut self, b: &Buffer, from: u64, to: u64) {
        if let Some(&i) = self.slots.get(&b.id) {
            let span = &mut self.spans[i];
            *span = Some(match *span {
                Some((a, z)) => (a.min(from), z.max(to)),
                None => (from, to),
            });
        }
    }

    fn whole(&mut self, b: &Buffer) {
        self.add(b, 0, TO_END);
    }

    /// Bytes `[offset, offset + size)` (`VK_WHOLE_SIZE`: to the end of the buffer).
    fn range(&mut self, b: &Buffer, offset: u64, size: u64) {
        let to = if size == VK_WHOLE_SIZE { TO_END } else { offset.saturating_add(size) };
        self.add(b, offset, to);
    }

    /// The commands of the recordings of a batch.
    pub fn recordings(&mut self, recs: &[Arc<Recorded>]) {
        for r in recs {
            self.commands(&r.cmds);
        }
    }

    pub fn commands(&mut self, cmds: &[Cmd]) {
        // (A recording starts with no index or vertex buffer and no pipeline bound: the state of another is not inherited.)
        let outer = (self.index.take(), std::mem::take(&mut self.vertex), self.layout.take(), self.indices.take());
        self.run(cmds);
        (self.index, self.vertex, self.layout, self.indices) = outer;
    }

    /// The commands, in the state of the recording so far.
    fn run(&mut self, cmds: &[Cmd]) {
        for c in cmds {
            if self.all {
                break;
            }
            self.command(c);
        }
    }

    /// The indexed draws to come name the indices they read of the index buffer bound now, as the index buffer of the
    /// indirect ones (the whole bound range): from the next bind on, nothing more of it.
    fn index_whole(&mut self) {
        if let Some((b, offset, size, _)) = self.index.take() {
            self.range(&b, offset, size);
        }
    }

    fn command(&mut self, c: &Cmd) {
        match c {
            Cmd::BindDescriptorSets { sets, dynamic_offsets, .. } => {
                // (The dynamic offsets are the sets' in order, as the executor takes them.)
                let mut at = 0usize;
                for s in sets.iter().flatten() {
                    let n = s.layout.bindings.iter().filter(|b| is_dynamic(b.ty)).map(|b| b.count as usize).sum::<usize>();
                    let mine = dynamic_offsets.get(at..).map_or(&[][..], |rest| &rest[..n.min(rest.len())]);
                    at += n;
                    self.set(s, mine);
                }
            }
            Cmd::BindDescriptorBuffers(buffers) => buffers.iter().flatten().for_each(|(b, _)| self.whole(b)),
            Cmd::BindResourceHeap(heap) | Cmd::BindSamplerHeap(heap) => {
                if let Some(h) = heap {
                    self.whole(&h.buffer);
                }
            }
            Cmd::BindVertexBuffers { first, buffers, strides, sizes } => {
                for (i, bound) in buffers.iter().enumerate() {
                    let slot = *first as usize + i;
                    if self.vertex.len() <= slot {
                        self.vertex.resize(slot + 1, None);
                    }
                    self.vertex[slot] = bound.as_ref().map(|(b, offset)| (b.clone(), *offset, sizes.get(i).copied().unwrap_or(VK_WHOLE_SIZE), strides.get(i).copied()));
                }
            }
            Cmd::BindIndexBuffer { buffer, offset, size, index_type } => {
                self.index = None;
                self.indices = None;
                if let Some(b) = buffer {
                    let bytes = match *index_type {
                        VK_INDEX_TYPE_UINT16 => 2,
                        VK_INDEX_TYPE_UINT32 => 4,
                        _ => 0,
                    };
                    if bytes > 0 {
                        self.indices = Some((b.clone(), *offset, *size, bytes));
                    }
                    // (`VK_TWILIGHT_INDEX_SPANS=0`: the whole bound range, as before.)
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if bytes > 0 && *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_INDEX_SPANS").is_none_or(|v| v != "0")) && self.slots.contains_key(&b.id) {
                        self.index = Some((b.clone(), *offset, *size, bytes));
                    } else {
                        self.range(b, *offset, *size);
                    }
                }
            }
            Cmd::DrawIndexed { index_count, first_index, vertex_offset, instance_count, first_instance } => {
                if let Some((b, offset, size, bytes)) = &self.index {
                    let from = offset.saturating_add(u64::from(*first_index) * bytes);
                    let to = from.saturating_add(u64::from(*index_count) * bytes);
                    let end = if *size == VK_WHOLE_SIZE { TO_END } else { offset.saturating_add(*size) };
                    let b = b.clone();
                    self.add(&b, from.min(end), to.min(end));
                }
                if *index_count > 0 && *instance_count > 0 {
                    let vertices = self.index_bounds(*first_index, *index_count).and_then(|(lo, hi)| {
                        let (lo, hi) = (i64::from(lo) + i64::from(*vertex_offset), i64::from(hi) + i64::from(*vertex_offset));
                        (lo >= 0).then_some((lo as u64, hi as u64 + 1))
                    });
                    self.vertices(vertices, (u64::from(*first_instance), u64::from(*first_instance) + u64::from(*instance_count)));
                }
            }
            Cmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
                if *vertex_count > 0 && *instance_count > 0 {
                    let (v, i) = (u64::from(*first_vertex), u64::from(*first_instance));
                    self.vertices(Some((v, v + u64::from(*vertex_count))), (i, i + u64::from(*instance_count)));
                }
            }
            Cmd::DrawIndexedIndirect { buffer, offset, .. } => {
                self.index_whole();
                self.vertex_whole();
                self.range(buffer, *offset, VK_WHOLE_SIZE);
            }
            Cmd::DrawIndirect { buffer, offset, .. } => {
                self.vertex_whole();
                self.range(buffer, *offset, VK_WHOLE_SIZE);
            }
            Cmd::DrawMeshTasksIndirect { buffer, offset, .. } => {
                self.range(buffer, *offset, VK_WHOLE_SIZE);
            }
            Cmd::DrawIndirectCount { buffer, offset, count_buffer, count_offset, indexed, .. } => {
                self.vertex_whole();
                if *indexed {
                    self.index_whole();
                }
                self.range(buffer, *offset, VK_WHOLE_SIZE);
                self.range(count_buffer, *count_offset, 4);
            }
            Cmd::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, .. } => {
                self.range(buffer, *offset, VK_WHOLE_SIZE);
                self.range(count_buffer, *count_offset, 4);
            }
            Cmd::DispatchIndirect { buffer, offset } => self.range(buffer, *offset, 12),
            Cmd::BeginConditional { buffer, offset, .. } => self.range(buffer, *offset, 4),
            Cmd::DrawByteCount { counter, .. } => {
                self.vertex_whole();
                self.whole(counter);
            }
            Cmd::CopyBuffer { src, dst, regions } => {
                for r in regions {
                    self.range(src, r.srcOffset, r.size);
                    self.range(dst, r.dstOffset, r.size);
                }
            }
            Cmd::CopyBufferToImage { src, regions, .. } => {
                for r in regions {
                    self.range(src, r.bufferOffset, VK_WHOLE_SIZE);
                }
            }
            Cmd::CopyImageToBuffer { dst, .. } => self.whole(dst),
            Cmd::FillBuffer { buffer, offset, size, .. } => self.range(buffer, *offset, *size),
            Cmd::UpdateBuffer { buffer, offset, data } => self.range(buffer, *offset, data.len() as u64),
            Cmd::CopyQueryPoolResults { dst, .. } => self.whole(dst),
            Cmd::BindXfbBuffers { buffers, .. } => buffers.iter().flatten().for_each(|(b, _, _)| self.whole(b)),
            Cmd::BeginXfb { counters, .. } | Cmd::EndXfb { counters, .. } => counters.iter().flatten().for_each(|(b, _)| self.whole(b)),
            Cmd::CopyTensor { src, dst, .. } => {
                self.whole(src.buffer());
                self.whole(dst.buffer());
            }
            Cmd::CopyMemoryIndirect { table, .. } => self.whole(table),
            Cmd::ExecuteCommands(recs) => self.recordings(recs),
            // Work on addresses (the buffers that have one are compared whole anyway) and on commands the GPU makes.
            Cmd::DecompressMemory { .. }
            | Cmd::DecompressMemoryIndirect { .. }
            | Cmd::CopyMemoryToImageIndirect { .. }
            | Cmd::ConvertCooperativeVectorMatrix { .. }
            | Cmd::DispatchDataGraph { .. }
            | Cmd::ExecuteGenerated(_)
            | Cmd::ExecuteGeneratedNv(_) => self.all = true,
            // A pipeline whose shaders follow pointers reaches every buffer that has an address.
            Cmd::BindPipeline(p) => {
                if p.reads_addresses || p.layout.heap.is_some() {
                    self.pointers();
                }
                if p.bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS {
                    // (A vertex input that is dynamic state is not looked for: draws then name the buffers whole.)
                    let input = match &p.kind {
                        crate::pipeline::Kind::Graphics(g) if !g.dynamic.vertex_input => g.static_input.as_ref(),
                        _ => None,
                    };
                    self.vertex_input(input);
                }
            }
            Cmd::BindShaders(b) => {
                // (Shader objects take their vertex input from dynamic state.)
                self.layout = None;
                if b.shaders.iter().flatten().any(|s| s.info.bda) {
                    self.pointers();
                }
            }
            // Commands that name no buffer (the images and the state they change are not compared).
            Cmd::BeginRenderPass { .. }
            | Cmd::NextSubpass
            | Cmd::EndRenderPass
            | Cmd::FragmentDensityOffsets(_)
            | Cmd::SetDescriptorBufferOffsets { .. }
            | Cmd::BindEmbeddedSamplers { .. }
            | Cmd::PushConstants { .. }
            | Cmd::SetViewport { .. }
            | Cmd::InheritViewportScissor { .. }
            | Cmd::SetScissor { .. }
            | Cmd::SetBlendConstants(_)
            | Cmd::SetStencilReference { .. }
            | Cmd::SetStencilCompareMask { .. }
            | Cmd::SetStencilWriteMask { .. }
            | Cmd::SetDepthBias { .. }
            | Cmd::SetAttachmentLocations(_)
            | Cmd::SetLineWidth(_)
            | Cmd::SetLineStipple { .. }
            | Cmd::SetCullMode(_)
            | Cmd::SetFrontFace(_)
            | Cmd::SetFrontFaceIndirect(_)
            | Cmd::SetPrimitiveTopology(_)
            | Cmd::SetDepthTestEnable(_)
            | Cmd::SetDepthWriteEnable(_)
            | Cmd::SetDepthCompareOp(_)
            | Cmd::SetStencilTestEnable(_)
            | Cmd::SetStencilOp { .. }
            | Cmd::SetRasterizerDiscardEnable(_)
            | Cmd::SetPrimitiveRestartEnable(_)
            | Cmd::SetPrimitiveRestartIndex(_)
            | Cmd::SetDepthBiasEnable(_)
            | Cmd::SetPatchControlPoints(_)
            | Cmd::SetTessellationDomainOrigin(_)
            | Cmd::Dyn(_)
            | Cmd::DrawId(_)
            | Cmd::DrawMeshTasks { .. }
            | Cmd::Dispatch { .. }
            | Cmd::Checkpoint { .. }
            | Cmd::CopyImage { .. }
            | Cmd::BlitImage { .. }
            | Cmd::ResolveImage { .. }
            | Cmd::ClearColorImage { .. }
            | Cmd::ClearDepthStencilImage { .. }
            | Cmd::ClearAttachments { .. }
            | Cmd::SetEvent { .. }
            | Cmd::Barrier
            | Cmd::BeginQuery { .. }
            | Cmd::EndQuery { .. }
            | Cmd::BeginQueryIndexed { .. }
            | Cmd::EndQueryIndexed { .. }
            | Cmd::ResetQueryPool { .. }
            | Cmd::WriteTimestamp { .. }
            | Cmd::EndConditional => {}
        }
    }

    /// The vertex input of the graphics pipeline bound from now on (`None`: not known).
    pub fn vertex_input(&mut self, input: Option<&crate::gfxstate::VertexInput>) {
        self.layout = input.map(vertex_layout);
    }

    /// A draw reads the elements `vertices` (`None`: not known) of the per-vertex buffers bound, and `instances` of the
    /// per-instance ones.
    fn vertices(&mut self, vertices: Option<(u64, u64)>, instances: (u64, u64)) {
        let Some(layout) = self.layout.clone() else { return self.vertex_whole() };
        for &(binding, stride, per_instance, attr_end) in layout.iter() {
            let Some(Some((b, offset, size, given))) = self.vertex.get(binding as usize).cloned() else { continue };
            let Some((lo, hi)) = (if per_instance { Some(instances) } else { vertices }) else {
                self.range(&b, offset, size);
                continue;
            };
            // (An instance divisor other than 1 reads fewer instances: still within these.)
            let stride = u64::from(given.unwrap_or(stride));
            let from = offset.saturating_add(lo.saturating_mul(stride));
            let to = offset.saturating_add((hi - 1).saturating_mul(stride)).saturating_add(attr_end);
            let end = if size == VK_WHOLE_SIZE { TO_END } else { offset.saturating_add(size) };
            self.add(&b, from.min(end), to.min(end));
        }
    }

    /// The vertex buffers bound are named whole (a draw whose vertices are not known).
    fn vertex_whole(&mut self) {
        for (b, offset, size, _) in self.vertex.clone().into_iter().flatten() {
            self.range(&b, offset, size);
        }
    }

    /// The lowest and highest of the indices `first..first + count` of the index buffer bound, read from its mapped memory;
    /// `None` when they cannot be read there (memory the GPU writes or that is not mapped) or when the highest is the
    /// all-ones value (a primitive restart: the draws' vertices are then taken as unknown).
    fn index_bounds(&self, first: u32, count: u32) -> Option<(u32, u32)> {
        let (b, offset, size, bytes) = self.indices.as_ref()?;
        if !self.slots.contains_key(&b.id) || b.gpu_dirty.load(std::sync::atomic::Ordering::SeqCst) {
            return None;
        }
        let from = offset.checked_add(u64::from(first) * bytes)?;
        let len = u64::from(count) * bytes;
        if *size != VK_WHOLE_SIZE && from + len > offset + size || from + len > b.gpu_size() {
            return None;
        }
        let binding = b.binding()?;
        let (lo, hi) = binding.memory.with_shadow(binding.offset + from, len as usize, |data| {
            let (mut lo, mut hi) = (u32::MAX, 0u32);
            if *bytes == 2 {
                for c in data.chunks_exact(2) {
                    let i = u32::from(u16::from_le_bytes([c[0], c[1]]));
                    lo = lo.min(i);
                    hi = hi.max(i);
                }
            } else {
                for c in data.chunks_exact(4) {
                    let i = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    lo = lo.min(i);
                    hi = hi.max(i);
                }
            }
            (lo, hi)
        })?;
        let restart = if *bytes == 2 { 0xFFFF } else { u32::MAX };
        (hi != restart).then_some((lo, hi))
    }

    /// The buffers a descriptor set holds, with `dynamic` the offsets it was bound with.
    fn set(&mut self, set: &DescriptorSet, dynamic: &[u32]) {
        let data = lock(&set.data);
        if data.slots.iter().map(Vec::len).sum::<usize>() > MAX_SET_DESCRIPTORS {
            self.all = true;
            return;
        }
        // (The dynamic descriptors are numbered in the order of the bindings.)
        let mut before = 0usize;
        for (slot, lb) in data.slots.iter().zip(&set.layout.bindings) {
            let moves = is_dynamic(lb.ty);
            for (element, d) in slot.iter().enumerate() {
                match d {
                    Descriptor::Buffer { buffer, offset, range } => {
                        let moved = if moves { dynamic.get(before + element).copied().unwrap_or(0) as u64 } else { 0 };
                        self.range(buffer, offset.saturating_add(moved), *range);
                    }
                    // (A storage texel buffer is written back whole.)
                    Descriptor::TexelBuffer(v) if lb.ty == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER => self.range(&v.buffer, v.offset, u64::from(v.texels) * u64::from(v.info.texel_bytes)),
                    Descriptor::TexelBuffer(v) => self.whole(&v.buffer),
                    Descriptor::Tensor(v) => self.whole(v.tensor.buffer()),
                    Descriptor::Image { .. } | Descriptor::Inline(_) | Descriptor::None => {}
                }
            }
            if moves {
                before += lb.count as usize;
            }
        }
    }
}

/// The vertex input of a pipeline by binding: (binding, stride, per instance, the end of its last attribute in an element; an
/// attribute of a format without a size known here counts as 32 bytes, the largest there is).
fn vertex_layout(input: &crate::gfxstate::VertexInput) -> Arc<[(u32, u32, bool, u64)]> {
    input
        .bindings
        .iter()
        .map(|b| {
            let end = input
                .attributes
                .iter()
                .filter(|a| a.binding == b.binding)
                .map(|a| u64::from(a.offset) + crate::formats::format_info(a.format).map_or(32, |f| u64::from(f.texel_bytes)))
                .max()
                .unwrap_or(0);
            (b.binding, b.stride, b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE, end)
        })
        .collect()
}

fn is_dynamic(ty: VkDescriptorType) -> bool {
    matches!(ty, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
}

/// Whether the batch's buffers are all compared (`VK_TWILIGHT_SYNC_ALL`: the way to tell a missed use from another fault).
pub fn compare_everything() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var_os("VK_TWILIGHT_SYNC_ALL").is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{DescriptorSetLayout, LayoutBinding};
    use crate::memory::{DeviceMemory, BLOCK};

    const B: u64 = BLOCK as u64;

    /// A mapped buffer of 8 blocks whose every block the application has written.
    fn written(dev: &Arc<crate::device::Device>) -> (Arc<Buffer>, Arc<DeviceMemory>) {
        let memory = DeviceMemory::new(8 * B, 1);
        let buffer = Buffer::new(dev, 8 * B, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT).unwrap();
        assert_eq!(buffer.bind(memory.clone(), 0), VK_SUCCESS);
        let p = memory.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: 8 blocks are mapped.
        unsafe { core::slice::from_raw_parts_mut(p, 8 * B as usize) }.iter_mut().for_each(|b| *b = 7);
        (buffer, memory)
    }

    /// The (offset, size) of the uploads a sync for the commands makes.
    fn uploads(dev: &Arc<crate::device::Device>, cmds: &[Cmd]) -> Vec<(u64, u64)> {
        let mut stream = lock(&dev.stream);
        let mark = stream.command_mark();
        dev.sync_host_writes_for(&mut stream, |u| u.commands(cmds));
        stream
            .take_commands_from(mark)
            .into_iter()
            .filter_map(|c| match c {
                gpu::Command::CopyBufferToBuffer { dst_offset, size, .. } => Some((dst_offset, size)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn only_the_blocks_a_vertex_binding_names_are_compared_and_the_others_when_something_names_them() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (buffer, _memory) = written(&dev);
        // (A draw with no pipeline whose vertex input is known names the bound range whole.)
        let draw = || Cmd::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
        let bind = |offset, size| Cmd::BindVertexBuffers { first: 0, buffers: vec![Some((buffer.clone(), offset))].into(), strides: Default::default(), sizes: vec![size].into() };
        assert_eq!(uploads(&dev, &[bind(2 * B, B + 5), draw()]), vec![(2 * B, 2 * B)]);
        // The blocks of the earlier submit are known; a binding from the middle of a block to the end of the buffer takes the rest.
        assert_eq!(uploads(&dev, &[bind(2 * B + 7, VK_WHOLE_SIZE), draw()]), vec![(4 * B, 4 * B)]);
        assert!(uploads(&dev, &[bind(0, VK_WHOLE_SIZE), draw()]).len() == 1);
        assert!(uploads(&dev, &[bind(0, VK_WHOLE_SIZE), draw()]).is_empty());
    }

    #[test]
    fn an_index_buffer_is_compared_where_the_indexed_draws_read_it_and_whole_for_an_indirect_draw() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (buffer, memory) = written(&dev);
        let bind = |offset, index_type| Cmd::BindIndexBuffer { buffer: Some(buffer.clone()), offset, size: VK_WHOLE_SIZE, index_type };
        let draw = |first_index, index_count| Cmd::DrawIndexed { index_count, instance_count: 1, first_index, vertex_offset: 0, first_instance: 0 };
        // 32-bit indices 1024..1536 of a binding at the second block: bytes 2 B .. 2 B + 2 KiB, in block 2 alone.
        assert_eq!(uploads(&dev, &[bind(B, VK_INDEX_TYPE_UINT32), draw(1024, 512)]), vec![(2 * B, B)]);
        // (A bind with no draw names nothing; the rest of the buffer is still to be looked at.)
        assert!(uploads(&dev, &[bind(0, VK_INDEX_TYPE_UINT16)]).is_empty());
        assert!(memory.needs_sync());
        // An indirect indexed draw reads any of the bound indices.
        let indirect = Cmd::DrawIndexedIndirect { buffer: buffer.clone(), offset: 7 * B, draw_count: 1, stride: 20 };
        assert_eq!(uploads(&dev, &[bind(0, VK_INDEX_TYPE_UINT16), indirect]), vec![(0, 2 * B), (3 * B, 5 * B)]);
    }

    #[test]
    fn a_batch_that_names_no_buffer_compares_none_and_leaves_the_memory_pending() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (buffer, memory) = written(&dev);
        assert!(uploads(&dev, &[Cmd::Barrier]).is_empty());
        // (Unmapped: the writes made while it was mapped are still to be looked at.)
        memory.unmap();
        assert!(memory.needs_sync());
        assert!(uploads(&dev, &[Cmd::Barrier]).is_empty());
        assert!(memory.needs_sync());
        let copy = Cmd::CopyBuffer { src: buffer.clone(), dst: buffer.clone(), regions: vec![VkBufferCopy { srcOffset: B, dstOffset: 3 * B, size: B }] };
        assert_eq!(uploads(&dev, &[copy]), vec![(B, 3 * B)]);
        // Part of the buffer is still unlooked at: the memory stays pending until the rest has been.
        assert!(memory.needs_sync());
        let fill = Cmd::FillBuffer { buffer: buffer.clone(), offset: 0, size: VK_WHOLE_SIZE, data: 0 };
        assert_eq!(uploads(&dev, &[fill]), vec![(0, B), (4 * B, 4 * B)]);
        assert!(!memory.needs_sync());
    }

    #[test]
    fn a_dynamic_offset_moves_the_range_of_the_descriptor_and_commands_that_work_on_addresses_compare_everything() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (buffer, _memory) = written(&dev);
        let layout = Arc::new(DescriptorSetLayout {
            id: dev.next_id(),
            flags: 0,
            bindings: vec![LayoutBinding { binding: 0, ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, count: 1, stages: 0, immutable_samplers: vec![], mutable: vec![], flags: 0 }],
        });
        let set = DescriptorSet::new(&dev, &layout);
        lock(&set.data).slots[0][0] = Descriptor::Buffer { buffer: buffer.clone(), offset: B, range: B };
        let bind = |dynamic: u64| Cmd::BindDescriptorSets { bind_point: VK_PIPELINE_BIND_POINT_COMPUTE, first: 0, sets: vec![None, Some(set.clone())].into(), dynamic_offsets: vec![dynamic as u32].into() };
        // Offset B + 3 B: the block 4 (a range of one block that starts at a block ends in it).
        assert_eq!(uploads(&dev, &[bind(3 * B)]), vec![(4 * B, B)]);
        assert_eq!(uploads(&dev, &[bind(0)]), vec![(B, B)]);
        assert!(uploads(&dev, &[bind(0)]).is_empty());
        let indirect = Cmd::DecompressMemory { regions: vec![] };
        assert_eq!(uploads(&dev, &[indirect]), vec![(0, B), (2 * B, 2 * B), (5 * B, 3 * B)]);
    }

    #[test]
    fn the_buffer_of_a_linear_image_is_compared_whole_for_commands_that_name_only_the_image() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (buffer, _memory) = written(&dev);
        buffer.mark_image_backing();
        assert_eq!(uploads(&dev, &[Cmd::Barrier]), vec![(0, 8 * B)]);
    }

    /// The uploads a sync makes for the commands, with the vertex input `input` bound first.
    fn uploads_with(dev: &Arc<crate::device::Device>, input: Option<&crate::gfxstate::VertexInput>, cmds: &[Cmd]) -> Vec<(u64, u64)> {
        let mut stream = lock(&dev.stream);
        let mark = stream.command_mark();
        dev.sync_host_writes_for(&mut stream, |u| {
            u.vertex_input(input);
            u.run(cmds);
        });
        stream
            .take_commands_from(mark)
            .into_iter()
            .filter_map(|c| match c {
                gpu::Command::CopyBufferToBuffer { dst_offset, size, .. } => Some((dst_offset, size)),
                _ => None,
            })
            .collect()
    }

    /// One binding of 16-byte vertices with an attribute of 12 bytes at 0.
    fn input(stride: u32) -> crate::gfxstate::VertexInput {
        crate::gfxstate::VertexInput {
            bindings: vec![VkVertexInputBindingDescription { binding: 0, stride, inputRate: VK_VERTEX_INPUT_RATE_VERTEX }],
            attributes: vec![VkVertexInputAttributeDescription { location: 0, binding: 0, format: VK_FORMAT_R32G32B32_SFLOAT, offset: 0 }],
            divisors: Vec::new(),
        }
    }

    #[test]
    fn a_draw_names_the_vertices_it_reads_not_the_binding_to_the_end_of_the_buffer() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (buffer, _memory) = written(&dev);
        let bind = || Cmd::BindVertexBuffers { first: 0, buffers: vec![Some((buffer.clone(), B))].into(), strides: Default::default(), sizes: Default::default() };
        // 16-byte vertices 256..512 of the binding at block 1: bytes B + 4096 .. B + 8192 - 4, the blocks 2 (and nothing past).
        let draw = Cmd::Draw { vertex_count: 256, instance_count: 1, first_vertex: 256, first_instance: 0 };
        assert_eq!(uploads_with(&dev, Some(&input(16)), &[bind(), draw]), vec![(2 * B, B)]);
        // Bound but not drawn from: nothing. Without a known vertex input: the binding to the end.
        assert_eq!(uploads_with(&dev, Some(&input(16)), &[bind()]), vec![]);
        let draw = Cmd::Draw { vertex_count: 1, instance_count: 1, first_vertex: 0, first_instance: 0 };
        assert_eq!(uploads_with(&dev, None, &[bind(), draw]), vec![(B, B), (3 * B, 5 * B)]);
    }

    #[test]
    fn an_indexed_draw_names_the_vertices_from_its_lowest_to_its_highest_index() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (vertices, _vm) = written(&dev);
        // Indices in mapped memory: 300, 260, 500 (16-bit) at the start of their buffer.
        let memory = DeviceMemory::new(B, 1);
        let indices = Buffer::new(&dev, B, VK_BUFFER_USAGE_INDEX_BUFFER_BIT).unwrap();
        assert_eq!(indices.bind(memory.clone(), 0), VK_SUCCESS);
        let p = memory.map(0, VK_WHOLE_SIZE).unwrap();
        for (i, v) in [300u16, 260, 500].iter().enumerate() {
            // SAFETY: the block is mapped.
            unsafe { core::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), p.add(2 * i), 2) };
        }
        let bind = Cmd::BindVertexBuffers { first: 0, buffers: vec![Some((vertices.clone(), 0))].into(), strides: Default::default(), sizes: Default::default() };
        let index = Cmd::BindIndexBuffer { buffer: Some(indices.clone()), offset: 0, size: VK_WHOLE_SIZE, index_type: VK_INDEX_TYPE_UINT16 };
        // With a base vertex of 100: vertices 360..=600, bytes 5760 .. 9612: blocks 1 and 2 of the vertex buffer (and the
        // indices' block).
        let draw = Cmd::DrawIndexed { index_count: 3, instance_count: 1, first_index: 0, vertex_offset: 100, first_instance: 0 };
        let ups = uploads_with(&dev, Some(&input(16)), &[bind, index, draw]);
        assert!(ups.contains(&(B, 2 * B)), "{ups:?}");
        assert!(!ups.iter().any(|&(o, l)| o + l > 3 * B && l > B), "{ups:?}");
    }

    #[test]
    fn a_buffer_with_an_address_is_compared_whole_when_a_shader_follows_pointers() {
        let (dev, _null) = crate::testutil::test_device_null();
        let memory = DeviceMemory::new(4 * B, 1);
        let buffer = Buffer::new(&dev, 4 * B, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT).unwrap();
        assert_eq!(buffer.bind(memory.clone(), 0), VK_SUCCESS);
        let p = memory.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: 4 blocks are mapped.
        unsafe {
            *p.add(B as usize) = 8;
            *p.add(3 * B as usize) = 9;
        }
        // No shader follows a pointer: only what the commands name (nothing, then a vertex binding of the second block).
        assert_eq!(uploads(&dev, &[Cmd::Barrier]), vec![]);
        let bind = Cmd::BindVertexBuffers { first: 0, buffers: vec![Some((buffer.clone(), B))].into(), strides: Default::default(), sizes: vec![B].into() };
        assert_eq!(uploads(&dev, &[bind, Cmd::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }]), vec![(B, B)]);
        // A shader that does: the whole buffer (what changed of it, the last block).
        let mut stream = lock(&dev.stream);
        let mark = stream.command_mark();
        dev.sync_host_writes_for(&mut stream, |u| {
            u.pointers();
            u.commands(&[Cmd::Barrier]);
        });
        let ups: Vec<(u64, u64)> = stream
            .take_commands_from(mark)
            .into_iter()
            .filter_map(|c| match c {
                gpu::Command::CopyBufferToBuffer { dst_offset, size, .. } => Some((dst_offset, size)),
                _ => None,
            })
            .collect();
        assert_eq!(ups, vec![(3 * B, B)]);
    }
}
