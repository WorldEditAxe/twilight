//! The list a fan, or a draw whose indices restart, is made of when its indices are not in host-written memory (the GPU wrote them):
//! worked out by the passes of `vk_shader::restart_list` over the index buffer, a window of it at a time (a window a binding holds).
//! The passes that count and number the primitives run once; each piece of the list a cut draw is made of (`Exec::draw_cut`) is
//! written when it is drawn.

use gpu::{BindGroupEntry, BindGroupId, BindingResource};
use vk_shader::restart_list::{
    list_count_pass, list_emit_pass, list_scan_pass, list_shape, ListParams, LIST_BLOCK, LIST_BLOCKS, LIST_INDICES, LIST_OUT, LIST_PARAMS,
    LIST_SUMMARY, LIST_SUMMARY_WORDS, LIST_TOTAL,
};

use super::restart::RestartList;
use super::tess::grid;
use super::*;
use crate::restart::{list_of, restart_index};

/// The list of a draw the GPU works out (see the module).
#[derive(Clone, Copy, Debug)]
pub(super) struct GpuList {
    params: ListParams,
    index: BufferId,
    /// The byte of the index buffer the draw's first index is at, and the size of the buffer.
    base: u64,
    size: u64,
    blocks: BufferId,
    total_buf: BufferId,
    /// The primitives of the list, and the vertices of one.
    pub total: u32,
    pub per: u32,
    pub topology: VkPrimitiveTopology,
}

/// The number `vk_shader::restart_list` gives `topology`.
fn topology_number(topology: VkPrimitiveTopology) -> Option<u32> {
    Some(match topology {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => 0,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST => 1,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => 2,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => 3,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => 4,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => 5,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => 6,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => 7,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => 8,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => 9,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST => 10,
        _ => return None,
    })
}

/// The windows of the index buffer the passes bind: `(first block, blocks, binding offset, binding size, first position, the byte of
/// the binding the first position is at)`. A window reaches 8 indices to either side of its blocks (a primitive's vertices after its
/// first, the vertices of a strip with adjacency before it).
fn windows(count: u32, size: u32, base: u64, buffer: u64, limit: u64, align: u64) -> Vec<(u32, u32, u64, u64, u32, u32)> {
    let size64 = u64::from(size);
    let room = limit.saturating_sub(2 * align + 16 * size64) / size64 / u64::from(LIST_BLOCK);
    let per_window = room.clamp(1, u64::from(u32::MAX / LIST_BLOCK)) as u32;
    let blocks = count.div_ceil(LIST_BLOCK);
    (0..blocks)
        .step_by(per_window as usize)
        .map(|first_block| {
            let n = per_window.min(blocks - first_block);
            let first = first_block * LIST_BLOCK;
            let end = (first + n * LIST_BLOCK).min(count);
            let start = (base + u64::from(first) * size64).saturating_sub(8 * size64);
            let at = start / align * align;
            let stop = (base + (u64::from(end) + 8) * size64).min(buffer).max(at + 4);
            let bytes = (stop - at).next_multiple_of(4).min(buffer.saturating_sub(at) / 4 * 4).max(4);
            (first_block, n, at, bytes, first, (base + u64::from(first) * size64 - at) as u32)
        })
        .collect()
}

impl Exec<'_> {
    /// Works out on the GPU the list the indexed draw of `count` indices from `first_index` with the bound pipeline is made of (see the
    /// module): counts and numbers its primitives (the commands so far are submitted to read how many). `None`: the indices are not in
    /// one GPU buffer, the topology has no list, or the blocks' counts are more than a binding holds.
    pub(super) fn gpu_list(&mut self, first_index: u32, count: u32) -> Option<GpuList> {
        let pipe = self.gfx.clone()?;
        let Kind::Graphics(g) = &pipe.kind else { return None };
        let topology = self.effective_topology(g);
        let target = list_of(topology)?;
        let number = topology_number(topology)?;
        let (buffer, offset, ty) = self.index.clone()?;
        let size: u32 = match ty {
            VK_INDEX_TYPE_UINT8 => 1,
            VK_INDEX_TYPE_UINT16 => 2,
            VK_INDEX_TYPE_UINT32 => 4,
            _ => return None,
        };
        let index = buffer.gpu()?;
        let limits = self.dev.adapter.limits();
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let blocks = count.div_ceil(LIST_BLOCK);
        if u64::from(blocks) * u64::from(LIST_SUMMARY_WORDS) * 4 > limit {
            diag(&format!("the blocks of a list of {count} indices are more than a binding holds"));
            return None;
        }
        let points = match &g.tess {
            Some(t) if t.dynamic_patch_points => self.patch_points,
            Some(t) => t.patch_points,
            None => 1,
        };
        let (m, span, per) = list_shape(number, points);
        // (The indices past the range `vkCmdBindIndexBuffer2` bound read zero.)
        let start = u64::from(first_index) * u64::from(size);
        let avail = (self.index_size.min(buffer.size.saturating_sub(offset)).saturating_sub(start) / u64::from(size)).min(u64::from(count)) as u32;
        let restart = self.restart_enabled(g);
        let params = ListParams {
            count,
            avail,
            size,
            restart: self.dynamic.restart_index.unwrap_or(restart_index(size)),
            restart_on: u32::from(restart),
            topology: number,
            m,
            span,
            per_out: per,
            provoking_first: u32::from(!self.effective_provoking_last(g)),
            ..ListParams::default()
        };
        let usage = buffer_usage::STORAGE | buffer_usage::COPY_SRC;
        let summary = self.keep_buffer("vk list summary", u64::from(blocks) * u64::from(LIST_SUMMARY_WORDS) * 4, usage);
        let block_buf = self.keep_buffer("vk list blocks", u64::from(blocks) * 12, usage);
        let total_buf = self.keep_buffer("vk list total", 16, usage);
        let mut list = GpuList { params, index, base: offset + start, size: buffer.size, blocks: block_buf, total_buf, total: 0, per, topology: target };
        let align = u64::from(limits.min_storage_buffer_offset_alignment).max(4);
        let count_pass = crate::tessellation::standalone_pass(self.dev, &list_count_pass(), "vk list count");
        let entry = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        self.stream.end_pass();
        for (first_block, n, at, bytes, first, byte) in windows(count, size, list.base, list.size, limit, align) {
            let p = ListParams { first_block, blocks: n, win_first: first, win_byte: byte, ..params };
            let (pb, po) = self.stream.stage(&p.bytes(), 256);
            let group = self.extra_group(&count_pass.bgl, vec![entry(LIST_PARAMS, pb, po, Some(64)), entry(LIST_INDICES, index, at, Some(bytes)), entry(LIST_SUMMARY, summary, 0, None)]);
            self.list_dispatch(&count_pass, group, u64::from(n).div_ceil(64));
        }
        let scan_pass = crate::tessellation::standalone_pass(self.dev, &list_scan_pass(), "vk list scan");
        let p = ListParams { blocks, ..params };
        let (pb, po) = self.stream.stage(&p.bytes(), 256);
        let group = self.extra_group(
            &scan_pass.bgl,
            vec![entry(LIST_PARAMS, pb, po, Some(64)), entry(LIST_SUMMARY, summary, 0, None), entry(LIST_BLOCKS, block_buf, 0, None), entry(LIST_TOTAL, total_buf, 0, None)],
        );
        self.list_dispatch(&scan_pass, group, 1);
        list.total = self.read_first_word(total_buf)?;
        diag(&format!("the GPU works out the list of {count} indices: {} primitives", list.total));
        Some(list)
    }

    /// Writes the primitives `k0` to `k1` of the list `list` to a buffer of their own: the list a piece of the draw is drawn from.
    pub(super) fn gpu_list_run(&mut self, list: &GpuList, k0: u32, k1: u32) -> Option<RestartList> {
        let limits = self.dev.adapter.limits();
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let align = u64::from(limits.min_storage_buffer_offset_alignment).max(4);
        let words = u64::from(k1 - k0) * u64::from(list.per);
        let out = self.keep_buffer("vk list piece", words * 4, buffer_usage::STORAGE | buffer_usage::INDEX);
        let emit_pass = crate::tessellation::standalone_pass(self.dev, &list_emit_pass(), "vk list emit");
        let entry = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        self.stream.end_pass();
        let p0 = list.params;
        for (first_block, n, at, bytes, first, byte) in windows(p0.count, p0.size, list.base, list.size, limit, align) {
            let p = ListParams { first_block, blocks: n, win_first: first, win_byte: byte, k0, k1, ..p0 };
            let (pb, po) = self.stream.stage(&p.bytes(), 256);
            let group = self.extra_group(
                &emit_pass.bgl,
                vec![
                    entry(LIST_PARAMS, pb, po, Some(64)),
                    entry(LIST_INDICES, list.index, at, Some(bytes)),
                    entry(LIST_BLOCKS, list.blocks, 0, None),
                    entry(LIST_TOTAL, list.total_buf, 0, None),
                    entry(LIST_OUT, out, 0, None),
                ],
            );
            self.list_dispatch(&emit_pass, group, u64::from(n).div_ceil(64));
        }
        Some(RestartList { topology: list.topology, buffer: out, offset: 0, count: words as u32 })
    }

    fn list_dispatch(&mut self, pass: &crate::tessellation::TessPass, group: BindGroupId, workgroups: u64) {
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pass.pipeline.id()));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        let (x, y) = grid(workgroups);
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
    }
}

#[cfg(test)]
mod tests {
    use super::windows;

    #[test]
    fn the_windows_cover_the_blocks_with_room_to_either_side() {
        // (64 KiB bindings of 2-byte indices from byte 1000: windows of whole blocks, aligned to 256, 8 indices of slack each way.)
        let w = windows(100_000, 2, 1000, 1 << 20, 65536, 256);
        assert!(w.len() > 1);
        let mut next = 0;
        for &(first_block, n, at, bytes, first, byte) in &w {
            assert_eq!(first_block, next);
            next += n;
            assert_eq!(at % 256, 0);
            assert!(bytes <= 65536 && bytes % 4 == 0);
            assert_eq!(first, first_block * 256);
            assert_eq!(u64::from(byte) + at, 1000 + u64::from(first) * 2);
            // (8 indices before the first, and after the last of the window, are in the binding.)
            assert!(at + 16 <= 1000 + u64::from(first) * 2 || first == 0);
            let end = (first + n * 256).min(100_000);
            assert!(at + bytes >= (1000 + (u64::from(end) + 8) * 2).min(1 << 20) / 4 * 4);
        }
        assert_eq!(next, 100_000u32.div_ceil(256));
    }
}
