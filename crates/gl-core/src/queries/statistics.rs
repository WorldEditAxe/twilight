//! Pipeline statistics and primitive queries counted at draw time. Port of `src/gl/queries/statistics.ts`
//! (`conditionalPass` is `Context::conditional_pass` in `queries.rs`).
//!
//! Counts of commands written by the GPU (indirect draws) come from readbacks of the command words. The TS shares one
//! promise per draw (`GpuIndirect.counts`); a started readback here is consumed by one query, so every query that
//! counts the draw starts its own small readback (the command's 8 bytes, plus the 4-byte draw count of
//! *IndirectCount draws) after one submission.

use gpu::Readback;

use super::PendingCount;
use crate::draw::types::{DrawOpts, GpuIndirect};
use crate::enums::*;
use crate::mappings::DrawMode;
use crate::types::GLenum;
use crate::Context;

/// Primitives of `count` vertices of a draw mode (TS `primitivesOf`, without the patch size lookup).
fn primitives(mode: GLenum, count: i64, patch_vertices: i64) -> i64 {
    match mode {
        GL_POINTS => count,
        GL_LINES => count / 2,
        GL_LINE_STRIP => (count - 1).max(0),
        GL_LINE_LOOP => {
            if count > 2 {
                count
            } else if count == 2 {
                1
            } else {
                0
            }
        }
        GL_TRIANGLES => count / 3,
        GL_LINES_ADJACENCY => count / 4,
        GL_LINE_STRIP_ADJACENCY => (count - 3).max(0),
        GL_TRIANGLES_ADJACENCY => count / 6,
        GL_TRIANGLE_STRIP_ADJACENCY => {
            if count >= 6 {
                (count - 4) / 2
            } else {
                0
            }
        }
        GL_PATCHES => count / patch_vertices.max(1),
        _ => (count - 2).max(0),
    }
}

/// (n, instances) of a command from its read words (TS `indirectCounts` promise body).
pub(crate) fn command_counts(data: &[Vec<u8>], bound: Option<(u32, u32)>, draw_index: u32, gated: bool) -> (i64, i64) {
    let word = |d: Option<&Vec<u8>>, i: usize| d.and_then(|b| b.get(i * 4..i * 4 + 4)).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
    if gated && draw_index >= word(data.get(1), 0) {
        return (0, 0);
    }
    let (mn, mi) = bound.unwrap_or((u32::MAX, u32::MAX));
    (i64::from(word(data.first(), 0).min(mn)), i64::from(word(data.first(), 1).min(mi)))
}

impl Context {
    /// `GL_COMPUTE_SHADER_INVOCATIONS` of a dispatch (TS `dispatch`): work group count times the local size; the
    /// counts of a GPU-written command are read back.
    pub(crate) fn count_compute_invocations(&mut self, g: [u32; 3], local: i64, indirect: Option<(u32, u64)>) {
        let mut g = [u64::from(g[0]), u64::from(g[1]), u64::from(g[2])];
        let local = local.max(0) as u64;
        if let Some((name, off)) = indirect {
            let (gpu, shadow) = {
                let t = self.share.lock();
                match t.buffers.get(name) {
                    Some(b) => (b.gpu().map(|x| x.0), (b.shadow_valid && b.shadow.len() as u64 >= off + 12).then(|| b.shadow[off as usize..off as usize + 12].to_vec())),
                    None => (None, None),
                }
            };
            match (shadow, gpu) {
                (Some(sh), _) => {
                    for (i, w) in g.iter_mut().enumerate() {
                        *w = u64::from(u32::from_le_bytes(sh[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4])));
                    }
                }
                (None, Some(buffer)) => {
                    // Work group counts written by the GPU: read them back for the query result.
                    self.submit();
                    let rb = self.start_query_read_now(buffer, off, 12);
                    if let Some(q) = self.active_query_mut(GL_COMPUTE_SHADER_INVOCATIONS) {
                        q.pending_counts.push(PendingCount {
                            reads: vec![rb],
                            combine: Box::new(move |d| {
                                let w = |i: usize| d.first().and_then(|b| b.get(i * 4..i * 4 + 4)).map_or(0, |b| u64::from(u32::from_le_bytes(b.try_into().unwrap_or([0; 4]))));
                                w(0) * w(1) * w(2) * local
                            }),
                        });
                    }
                    return;
                }
                _ => {}
            }
        }
        if let Some(q) = self.active_query_mut(GL_COMPUTE_SHADER_INVOCATIONS) {
            q.cpu_count += g[0] * g[1] * g[2] * local;
        }
    }

    /// Starts the readbacks of a GPU-written command's counts (the submission first: the command may be written by
    /// recorded work) (TS `indirectCounts`).
    pub(crate) fn read_indirect_counts(&mut self, ind: &GpuIndirect) -> Vec<Readback> {
        self.submit();
        let mut v = vec![self.start_query_read_now(ind.gpu, ind.offset, 8)];
        if let Some((_, b, o)) = ind.count {
            v.push(self.start_query_read_now(b, o, 4));
        }
        v
    }

    /// A pending count of the query `target` for the GPU-written command: `f(n, instances)`.
    fn push_indirect_count(&mut self, target: GLenum, ind: &GpuIndirect, f: impl FnOnce(i64, i64) -> i64 + Send + 'static) {
        if !self.query_active(target) {
            return;
        }
        let reads = self.read_indirect_counts(ind);
        let (bound, draw_index, gated) = (ind.bound(), ind.draw_index.unwrap_or(0), ind.count.is_some());
        if let Some(q) = self.active_query_mut(target) {
            q.pending_counts.push(PendingCount {
                reads,
                combine: Box::new(move |d| {
                    let (n, i) = command_counts(d, bound, draw_index, gated);
                    f(n, i).max(0) as u64
                }),
            });
        }
    }

    /// Pipeline statistics of the submitted draw (GL 4.6 4.2.1), counted on the CPU before any emulation rewrites it:
    /// vertices and primitives submitted (restart indices excluded), vertex shader invocations (one per submitted
    /// vertex) and tessellation control patches. Commands written by the GPU (indirect draws) are read back (TS
    /// `countSubmittedStatistics`).
    pub(crate) fn count_submitted_statistics(&mut self, mode: GLenum, opts: &DrawOpts) {
        let vs = self.query_active(GL_VERTICES_SUBMITTED);
        let ps = self.query_active(GL_PRIMITIVES_SUBMITTED);
        let vsi = self.query_active(GL_VERTEX_SHADER_INVOCATIONS);
        let tcp = self.query_active(GL_TESS_CONTROL_SHADER_PATCHES);
        let tcs = mode == GL_PATCHES && self.active_stages().tcs.is_some();
        if !vs && !ps && !vsi && !(tcp && tcs) {
            return;
        }
        let pv = i64::from(self.state.raster.patch_vertices);
        if let Some(ind) = opts.indirect.clone() {
            // (count, instances) of the command written by the GPU.
            self.push_indirect_count(GL_VERTICES_SUBMITTED, &ind, |n, i| n * i);
            self.push_indirect_count(GL_PRIMITIVES_SUBMITTED, &ind, move |n, i| primitives(mode, n, pv) * i);
            self.push_indirect_count(GL_VERTEX_SHADER_INVOCATIONS, &ind, |n, i| n * i);
            if tcs {
                self.push_indirect_count(GL_TESS_CONTROL_SHADER_PATCHES, &ind, move |n, i| primitives(mode, n, pv) * i);
            }
            return;
        }
        let instances = opts.instances;
        let mut verts = 0i64;
        let mut prims = 0i64;
        for n in self.restart_segments(opts) {
            verts += n;
            prims += primitives(mode, n, pv);
        }
        let (verts, prims) = ((verts * instances).max(0) as u64, (prims * instances).max(0) as u64);
        if let Some(q) = self.active_query_mut(GL_VERTICES_SUBMITTED) {
            q.cpu_count += verts;
        }
        if let Some(q) = self.active_query_mut(GL_PRIMITIVES_SUBMITTED) {
            q.cpu_count += prims;
        }
        if let Some(q) = self.active_query_mut(GL_VERTEX_SHADER_INVOCATIONS) {
            q.cpu_count += verts;
        }
        if tcs {
            if let Some(q) = self.active_query_mut(GL_TESS_CONTROL_SHADER_PATCHES) {
                q.cpu_count += prims;
            }
        }
    }

    /// A GPU-written command is read back for queries at the start of the draw (reading back submits, which is safe
    /// only there): the submission part of TS `indirectCounts` (the reads themselves are started per query by the
    /// counting functions).
    pub(crate) fn indirect_counts(&mut self, _ind: &GpuIndirect) {
        self.submit();
    }

    /// Whether an active query counts the commands of GPU-written draws, which [`Self::push_indirect_count`] reads back
    /// (the other queries - timers, occlusion, ... - never look at them, so a draw needs no submission for those).
    pub(crate) fn indirect_count_query_active(&self) -> bool {
        [
            GL_VERTICES_SUBMITTED,
            GL_PRIMITIVES_SUBMITTED,
            GL_VERTEX_SHADER_INVOCATIONS,
            GL_TESS_CONTROL_SHADER_PATCHES,
            GL_PRIMITIVES_GENERATED,
            GL_CLIPPING_INPUT_PRIMITIVES,
            GL_CLIPPING_OUTPUT_PRIMITIVES,
        ]
        .iter()
        .any(|&t| self.query_active(t))
    }

    /// Counts the primitives of the draw for the primitive queries (TS `countPrimitiveQueries`).
    pub(crate) fn count_primitive_queries(&mut self, mode: DrawMode, count: i64, instances: i64, indirect: Option<&GpuIndirect>) {
        let q = self.query_active(GL_PRIMITIVES_GENERATED);
        let stats = [GL_CLIPPING_INPUT_PRIMITIVES, GL_CLIPPING_OUTPUT_PRIMITIVES];
        if !q && !stats.iter().any(|&t| self.query_active(t)) {
            return;
        }
        let discard = self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true);
        let prims_of = move |n: i64| -> i64 {
            match mode {
                DrawMode::Points => n,
                DrawMode::Lines => n / 2,
                DrawMode::LineStrip => (n - 1).max(0),
                DrawMode::LineLoop => {
                    if n > 1 {
                        n
                    } else {
                        0
                    }
                }
                DrawMode::Triangles => n / 3,
                _ => (n - 2).max(0),
            }
        };
        if let Some(ind) = indirect {
            // Counts of a command written by the GPU: added once read back.
            self.push_indirect_count(GL_PRIMITIVES_GENERATED, ind, move |n, i| prims_of(n) * i);
            if !discard {
                for t in stats {
                    self.push_indirect_count(t, ind, move |n, i| (if mode == DrawMode::LineLoop && n == 2 { 1 } else { prims_of(n) }) * i);
                }
            }
            return;
        }
        let prims = prims_of(count);
        if let Some(q) = self.active_query_mut(GL_PRIMITIVES_GENERATED) {
            q.cpu_count += (prims * instances).max(0) as u64;
        }
        // Clipping is counted as passing all primitives (a two-vertex line loop is one segment).
        let clip = if mode == DrawMode::LineLoop && count == 2 { 1 } else { prims };
        if !discard {
            for t in stats {
                if let Some(q) = self.active_query_mut(t) {
                    q.cpu_count += (clip * instances).max(0) as u64;
                }
            }
        }
    }
}
