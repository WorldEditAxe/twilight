//! Primitive restart emulation: GL restart semantics WebGPU cannot express, resolved on the CPU by rewriting the
//! indices (restart for lists / loops / fans, custom restart indices, strips without restart), and the index
//! expansion of fans, loops and polygon modes. Ports the CPU parts of `src/gl/draw/restart.ts` and
//! `src/gl/restart.ts` (the GPU rewrites are `rewrite.rs`).
//!
//! WebGPU only restarts strip topologies, always, and only at 0xffff / 0xffffffff. GL restarts every primitive type
//! (points, lists, loops, fans) at the configured index, and not at all when restart is disabled. When an index
//! array needs GL semantics that WebGPU cannot express, it is rewritten as a list (points, lines or triangles) with
//! the restart indices removed.

use gpu::PrimitiveTopology;

use super::types::{index_size, DrawOpts, Indices};
use crate::enums::*;
use crate::mappings::{is_triangle_mode, DrawMode};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The list primitive restart resolution produces (TS `ListMode`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ListMode {
    Points,
    Lines,
    Triangles,
}

/// Rewrites `idx` drawn as `mode` into a list primitive. `restart` is the restart index, or `None` when primitive
/// restart is disabled (no splitting). Vertex order within each primitive follows the fan / loop / strip expansion
/// used elsewhere (odd strip triangles as (i+1, i, i+2)) (TS `resolveRestart`).
pub fn resolve_restart(mode: DrawMode, idx: &[u32], restart: Option<u32>) -> (ListMode, Vec<u32>) {
    let mut out: Vec<u32> = Vec::new();
    let list = match mode {
        DrawMode::Points => ListMode::Points,
        DrawMode::Lines | DrawMode::LineStrip | DrawMode::LineLoop => ListMode::Lines,
        _ => ListMode::Triangles,
    };
    let mut emit = |s: usize, e: usize| {
        let n = e - s;
        let at = |i: usize| idx[s + i];
        match mode {
            DrawMode::Points => out.extend((0..n).map(at)),
            DrawMode::Lines => {
                let mut i = 0;
                while i + 1 < n {
                    out.extend([at(i), at(i + 1)]);
                    i += 2;
                }
            }
            DrawMode::LineStrip => {
                for i in 0..n.saturating_sub(1) {
                    out.extend([at(i), at(i + 1)]);
                }
            }
            DrawMode::LineLoop => {
                for i in 0..n.saturating_sub(1) {
                    out.extend([at(i), at(i + 1)]);
                }
                if n > 1 {
                    out.extend([at(n - 1), at(0)]);
                }
            }
            DrawMode::Triangles => {
                let mut i = 0;
                while i + 2 < n {
                    out.extend([at(i), at(i + 1), at(i + 2)]);
                    i += 3;
                }
            }
            DrawMode::TriangleStrip => {
                for i in 0..n.saturating_sub(2) {
                    if i % 2 == 1 {
                        out.extend([at(i + 1), at(i), at(i + 2)]);
                    } else {
                        out.extend([at(i), at(i + 1), at(i + 2)]);
                    }
                }
            }
            DrawMode::TriangleFan => {
                for i in 1..n.saturating_sub(1) {
                    out.extend([at(0), at(i), at(i + 1)]);
                }
            }
        }
    };
    let mut start = 0;
    if let Some(r) = restart {
        for (i, &v) in idx.iter().enumerate() {
            if v == r {
                emit(start, i);
                start = i + 1;
            }
        }
    }
    emit(start, idx.len());
    (list, out)
}

/// The largest value of an index type.
fn type_max(size: u32) -> u32 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        _ => 0xffff_ffff,
    }
}

fn decode(bytes: &[u8], size: u32) -> Vec<u32> {
    match size {
        1 => bytes.iter().map(|&b| u32::from(b)).collect(),
        2 => bytes.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        _ => bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
    }
}

impl Context {
    /// The primitive restart index of an indexed draw, or `None` (TS `restartValue`).
    pub(crate) fn restart_value(&self, index_type: Option<GLenum>) -> Option<u32> {
        let size = index_size(index_type);
        if size == 0 {
            return None;
        }
        if self.state.enabled(GL_PRIMITIVE_RESTART_FIXED_INDEX) == Some(true) {
            Some(type_max(size))
        } else if self.primitive_restart_on() {
            Some(self.state.raster.primitive_restart_index)
        } else {
            None
        }
    }

    /// The draw's index data exists only on the GPU (or its command does): CPU index rewrites are impossible (TS
    /// `gpuOnlyIndices`).
    pub(crate) fn gpu_only_indices(&self, opts: &DrawOpts) -> bool {
        if opts.indirect.is_some() {
            return true;
        }
        if opts.index_type.is_none() || opts.indices.is_client() {
            return false;
        }
        let eb = self.vao_element_buffer();
        eb != 0 && self.share.lock().buffers.get(eb).is_some_and(|b| !b.shadow_valid)
    }

    /// The element buffer may hold the largest value of the index type (unknown on the CPU, or present) (TS
    /// `mayHoldTypeMax`).
    pub(crate) fn may_hold_type_max(&self, index_type: Option<GLenum>) -> bool {
        let eb = self.vao_element_buffer();
        let t = self.share.lock();
        let Some(b) = t.buffers.get(eb).filter(|b| b.shadow_valid) else { return true };
        let size = if index_type == Some(GL_UNSIGNED_SHORT) { 2 } else { 4 };
        let max = type_max(size);
        decode(&b.shadow[..b.shadow.len() / size as usize * size as usize], size).contains(&max)
    }

    /// The `count` indices of a draw on the CPU: from the element buffer's shadow, or the client memory; `None`
    /// when not readable (GPU-written data, range beyond the data: left to the regular validation).
    fn index_values(&self, opts: &DrawOpts, size: u32) -> Option<Vec<u32>> {
        let need = (opts.count.max(0) as usize).checked_mul(size as usize)?;
        match &opts.indices {
            Indices::Client(bytes) => (bytes.len() >= need).then(|| decode(&bytes[..need], size)),
            Indices::None | Indices::Offset(_) => {
                let off = opts.indices.offset() as usize;
                let eb = self.vao_element_buffer();
                let t = self.share.lock();
                let b = t.buffers.get(eb).filter(|b| b.shadow_valid)?;
                if off % size as usize != 0 || off + need > b.shadow.len() {
                    return None;
                }
                Some(decode(&b.shadow[off..off + need], size))
            }
        }
    }

    /// GL primitive restart semantics that WebGPU cannot express natively (restart for points, lists, loops and
    /// fans; custom restart indices; no restart for strips when disabled; strips drawn by vertex pulling) are
    /// resolved by rewriting the indices as a list primitive. Returns `None` when the draw can go ahead unchanged
    /// (or the indices are not readable on the CPU) (TS `resolveRestartDraw`).
    pub(crate) fn resolve_restart_draw(&self, mode: DrawMode, opts: &DrawOpts, force_strips: bool) -> Option<(GLenum, DrawOpts)> {
        let size = opts.index_size();
        if opts.index_type.is_none() || opts.indirect.is_some() || opts.count <= 0 || size == 0 {
            return None;
        }
        let max = type_max(size);
        let restart = self.restart_value(opts.index_type);
        let strip = matches!(mode, DrawMode::LineStrip | DrawMode::TriangleStrip);
        // Values whose presence requires the rewrite.
        let mut probes: Vec<u32> = Vec::new();
        if strip && !force_strips {
            if restart == Some(max) {
                return None; // WebGPU strips restart at the same value
            }
            if let Some(r) = restart {
                probes.push(r);
            }
            if size > 1 {
                probes.push(max); // WebGPU would restart where GL does not
            }
        } else if let Some(r) = restart {
            probes.push(r);
        }
        if probes.is_empty() {
            return None;
        }
        let view = self.index_values(opts, size)?;
        if !probes.iter().any(|p| view.contains(p)) {
            return None;
        }
        let (list, indices) = resolve_restart(mode, &view, restart);
        let mode_enum = match list {
            ListMode::Points => GL_POINTS,
            ListMode::Lines => GL_LINES,
            ListMode::Triangles => GL_TRIANGLES,
        };
        let mut o = opts.clone();
        o.count = indices.len() as i64;
        o.index_type = Some(GL_UNSIGNED_INT);
        o.indices = Indices::Client(indices.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into());
        o.restart_resolved = true;
        Some((mode_enum, o))
    }

    /// Lengths of the index sequences of a draw split by primitive restart (when its indices are readable on the
    /// CPU); `[count]` without restart (TS `restartSegments`).
    pub(crate) fn restart_segments(&self, opts: &DrawOpts) -> Vec<i64> {
        let size = opts.index_size();
        if opts.index_type.is_none() || opts.count <= 0 || size == 0 {
            return vec![opts.count.max(0)];
        }
        let Some(restart) = self.restart_value(opts.index_type) else { return vec![opts.count] };
        let Some(view) = self.index_values(opts, size) else { return vec![opts.count] };
        let mut segs = Vec::new();
        let mut n = 0;
        for v in view {
            if v == restart {
                segs.push(n);
                n = 0;
            } else {
                n += 1;
            }
        }
        segs.push(n);
        segs
    }

    /// Reads the indices of an element buffer (or client data) on the CPU (TS `readIndices`); `None`: no index
    /// source. Errors when the buffer's contents are on the GPU only or the range exceeds the data.
    pub(crate) fn read_indices(&self, buffer: u32, client: Option<&[u8]>, ty: GLenum, offset: u64, count: i64, func: &str) -> GlResult<Option<Vec<u32>>> {
        let size = index_size(Some(ty)) as usize;
        let n = count.max(0) as usize;
        let t = self.share.lock();
        let (bytes, offset): (&[u8], usize) = if buffer != 0 {
            let Some(b) = t.buffers.get(buffer) else { return Ok(None) };
            if !b.shadow_valid {
                return Err(GlError::invalid_operation(format!("{func}: index data produced on the GPU cannot be converted on the CPU")));
            }
            (&b.shadow, offset as usize)
        } else if let Some(c) = client {
            (c, 0)
        } else {
            return Ok(None);
        };
        if offset + n * size > bytes.len() {
            return Err(GlError::invalid_operation(format!("{func}: index range exceeds the buffer")));
        }
        Ok(Some(decode(&bytes[offset..offset + n * size], size as u32)))
    }

    /// Expands fans, loops and polygon modes into an index list (u32 indices) (TS `expandIndices`). `src`: the
    /// indices of an indexed draw (else `first + i`); `masks`: per-triangle edge / vertex masks of decomposed quads
    /// and polygons (bits 0-2 the edges, 3-5 the corners drawn).
    pub(crate) fn expand_indices(&self, mode: DrawMode, src: Option<&[u32]>, first: i64, count: i64, polygon: GLenum, masks: Option<&[u32]>) -> Option<(Vec<u32>, PrimitiveTopology)> {
        let n = count.max(0) as usize;
        let at = |i: usize| src.map_or((first + i as i64) as u32, |s| s[i]);
        let mut out: Vec<u32> = Vec::new();
        let topology;
        if is_triangle_mode(mode) && polygon != GL_FILL {
            let mut tris: Vec<[u32; 3]> = Vec::new();
            match mode {
                DrawMode::Triangles => {
                    let mut i = 0;
                    while i + 2 < n {
                        tris.push([at(i), at(i + 1), at(i + 2)]);
                        i += 3;
                    }
                }
                DrawMode::TriangleStrip => {
                    for i in 0..n.saturating_sub(2) {
                        tris.push(if i % 2 == 1 { [at(i + 1), at(i), at(i + 2)] } else { [at(i), at(i + 1), at(i + 2)] });
                    }
                }
                _ => {
                    for i in 1..n.saturating_sub(1) {
                        tris.push([at(0), at(i), at(i + 1)]);
                    }
                }
            }
            let mk = |t: usize| masks.map_or(0x3f, |m| m.get(t).copied().unwrap_or(0x3f));
            if polygon == GL_LINE {
                for (t, [a, b, c]) in tris.iter().copied().enumerate() {
                    let m = mk(t);
                    if m & 1 != 0 {
                        out.extend([a, b]);
                    }
                    if m & 2 != 0 {
                        out.extend([b, c]);
                    }
                    if m & 4 != 0 {
                        out.extend([c, a]);
                    }
                }
                topology = PrimitiveTopology::LineList;
            } else {
                for (t, tri) in tris.iter().enumerate() {
                    for (k, v) in tri.iter().enumerate() {
                        if mk(t) & (8 << k) != 0 {
                            out.push(*v);
                        }
                    }
                }
                topology = PrimitiveTopology::PointList;
            }
        } else if mode == DrawMode::TriangleFan {
            // First-vertex convention: (i, i + 1, 0), the same winding with the provoking vertex (i) first; the
            // last-vertex convention keeps (0, i, i + 1) (provoking vertex i + 1 last).
            let first_pv = self.state.raster.provoking_vertex == GL_FIRST_VERTEX_CONVENTION;
            for i in 1..n.saturating_sub(1) {
                if first_pv {
                    out.extend([at(i), at(i + 1), at(0)]);
                } else {
                    out.extend([at(0), at(i), at(i + 1)]);
                }
            }
            topology = PrimitiveTopology::TriangleList;
        } else if mode == DrawMode::LineLoop {
            out.extend((0..n).map(at));
            if n > 1 {
                out.push(at(0));
            }
            topology = PrimitiveTopology::LineStrip;
        } else {
            return None;
        }
        Some((out, topology))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restart_splits_strips_into_triangles() {
        let (m, i) = resolve_restart(DrawMode::TriangleStrip, &[0, 1, 2, 3, 99, 4, 5, 6], Some(99));
        assert_eq!(m, ListMode::Triangles);
        assert_eq!(i, vec![0, 1, 2, 2, 1, 3, 4, 5, 6]);
    }

    #[test]
    fn restart_loops_close_each_part() {
        let (m, i) = resolve_restart(DrawMode::LineLoop, &[0, 1, 2, 7, 3, 4], Some(7));
        assert_eq!(m, ListMode::Lines);
        assert_eq!(i, vec![0, 1, 1, 2, 2, 0, 3, 4, 4, 3]);
    }

    #[test]
    fn no_restart_keeps_everything() {
        let (m, i) = resolve_restart(DrawMode::Points, &[5, 6], None);
        assert_eq!((m, i), (ListMode::Points, vec![5, 6]));
    }
}
