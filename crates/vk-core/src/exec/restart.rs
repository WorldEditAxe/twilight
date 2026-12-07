//! Primitive restart of the draws WebGPU cannot restart (see [`crate::restart`]): the indices are read on the host and
//! drawn as a list, from a buffer of their own.

use super::*;
use super::tess::TessArgs;
use crate::pipeline::Graphics;
use crate::restart::{as_list, list_of, restart_index};

/// The list that a draw with primitive restart is made of instead of the indices the application gave.
#[derive(Clone, Copy, Debug)]
pub(super) struct RestartList {
    pub topology: VkPrimitiveTopology,
    pub buffer: BufferId,
    pub offset: u64,
    /// Indices of the list (none: the draw makes no primitive).
    pub count: u32,
}

impl Exec<'_> {
    /// Whether the next draw with `g` restarts primitives at the largest index.
    pub(super) fn restart_enabled(&self, g: &Graphics) -> bool {
        if g.dynamic.primitive_restart_enable {
            self.dynamic.restart.unwrap_or(g.static_restart)
        } else {
            g.static_restart
        }
    }

    /// The indices of the draw with `g` may have to be rewritten: `(topology, index size, restart index, the index
    /// WebGPU restarts at anyway)`, when the state restarts the primitives other than as WebGPU's strips do (always, at
    /// the largest index), or the indices are bytes (which WebGPU has no format for).
    fn restart_need(&self, g: &Graphics) -> Option<(VkPrimitiveTopology, u32, Option<u32>, Option<u32>)> {
        let (_, _, ty) = self.index.as_ref()?;
        let size = match *ty {
            VK_INDEX_TYPE_UINT8 => 1,
            VK_INDEX_TYPE_UINT16 => 2,
            VK_INDEX_TYPE_UINT32 => 4,
            _ => return None,
        };
        let topology = self.effective_topology(g);
        list_of(topology)?;
        let default = restart_index(size);
        let restart = self.restart_enabled(g).then(|| self.dynamic.restart_index.unwrap_or(default));
        // Strips that WebGPU draws itself restart at the largest index, which is wrong when the state restarts elsewhere
        // or not at all.
        let native_strip = g.geom.is_none() && g.tess.is_none() && self.pull_plan(g).is_none() && matches!(topology, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
        let native = native_strip.then_some(default);
        // The capture of transform feedback assembles the primitives from the indices as they are: a restart is a list for it.
        let captured = restart.is_some() && self.xfb_counting();
        (size == 1 || restart != native || captured).then_some((topology, size, restart, native))
    }

    /// The control points of the patches of the draw with `g`.
    fn draw_patch_points(&self, g: &Graphics) -> u32 {
        match &g.tess {
            Some(t) if t.dynamic_patch_points => self.patch_points,
            Some(t) => t.patch_points,
            None => 1,
        }
    }

    /// Whether the indexed draws with the bound pipeline may have to be rewritten.
    pub(super) fn restart_matters(&self) -> bool {
        matches!(self.gfx.as_ref().map(|p| &p.kind), Some(Kind::Graphics(g)) if self.restart_need(g).is_some())
    }

    /// The list that the indexed draw `a` is made of instead of its own indices, when primitive restart needs that;
    /// `None` when the draw goes ahead as it is (or its indices are not in host-written memory).
    pub(super) fn restart_rewrite(&mut self, g: &Graphics, a: &TessArgs) -> Option<RestartList> {
        let (topology, size, restart, native) = self.restart_need(g)?;
        let Some((indices, _)) = self.host_indices(a.first_index, a.count) else {
            diag("primitive restart needs host-written indices");
            return None;
        };
        // Bytes cannot be drawn as they are; the others only when an index that restarts, or restarts in WebGPU, is among them.
        if size != 1 && ![restart, native].into_iter().flatten().any(|v| indices.contains(&v)) {
            return None;
        }
        let list = as_list(topology, &indices, restart, !self.effective_provoking_last(g), self.draw_patch_points(g))?;
        let target = list_of(topology)?;
        if list.is_empty() {
            return Some(RestartList { topology: target, buffer: BufferId(0), offset: 0, count: 0 });
        }
        let data: Vec<u8> = list.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (buffer, offset) = self.stage_data(&data, buffer_usage::INDEX | buffer_usage::STORAGE);
        Some(RestartList { topology: target, buffer, offset, count: list.len() as u32 })
    }

    /// The `count` indices of the bound index buffer from `first_index`, read on the host (`None`: they are not in host-written
    /// memory), and their size in bytes. (The indices past the range `vkCmdBindIndexBuffer2` bound read zero.)
    pub(super) fn host_indices(&self, first_index: u32, count: u32) -> Option<(Vec<u32>, u32)> {
        let (buffer, offset, ty) = self.index.clone()?;
        let size: u32 = match ty {
            VK_INDEX_TYPE_UINT8 => 1,
            VK_INDEX_TYPE_UINT16 => 2,
            VK_INDEX_TYPE_UINT32 => 4,
            _ => return None,
        };
        let start = u64::from(first_index) * u64::from(size);
        let want = count as usize * size as usize;
        let within = self.index_size.saturating_sub(start).min(want as u64) as usize;
        let mut bytes = buffer.host_bytes(offset + start, within)?;
        bytes.resize(want, 0);
        let indices = match size {
            1 => bytes.iter().map(|&b| u32::from(b)).collect(),
            2 => bytes.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
            _ => bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        };
        Some((indices, size))
    }

    /// The list a draw of `count` vertices (from 0: the draw adds its first vertex) or indices from `first_index` of the bound
    /// pipeline is made of, its primitives in the draw's order (a primitive's number is its place in the list, as a draw that
    /// restarts numbers them on across the restarts): `(list, its topology, vertices of a primitive)`. `None`: the indices are
    /// not read on the host, or the topology has no list.
    pub(super) fn draw_as_list(&self, g: &Graphics, indexed: bool, first_index: u32, count: u32) -> Option<(Vec<u32>, VkPrimitiveTopology, u32)> {
        let topology = self.effective_topology(g);
        let target = list_of(topology)?;
        let (indices, restart) = if indexed {
            let (indices, size) = self.host_indices(first_index, count)?;
            let restart = self.restart_enabled(g).then(|| self.dynamic.restart_index.unwrap_or(restart_index(size)));
            (indices, restart)
        } else {
            ((0..count).collect(), None)
        };
        let points = self.draw_patch_points(g);
        let list = as_list(topology, &indices, restart, !self.effective_provoking_last(g), points)?;
        let per = match target {
            VK_PRIMITIVE_TOPOLOGY_POINT_LIST => 1,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST => 2,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => 3,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => 4,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => 6,
            _ => points.max(1),
        };
        Some((list, target, per))
    }

    /// Draws the list of a rewritten draw.
    pub(super) fn restart_draw(&mut self, r: &RestartList, instance_count: u32, vertex_offset: i32, first_instance: u32) {
        self.stream.pass_command(Command::SetIndexBuffer { buffer: r.buffer, format: IndexFormat::Uint32, offset: r.offset, size: None });
        self.applied.index = None;
        self.stream.pass_command(Command::DrawIndexed { index_count: r.count, instance_count, first_index: 0, base_vertex: vertex_offset, first_instance });
    }
}
