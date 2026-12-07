//! Primitive restart for the draws WebGPU's own restart does not cover.
//!
//! WebGPU restarts strips, always, at the largest index of the index format. Vulkan restarts at that index only when
//! the state enables it, and then for every topology that allows it (lists with `primitiveTopologyListRestart`, fans,
//! strips with adjacency). A draw that needs the other behavior is rewritten on the host as the list that draws the
//! same primitives, with the restart indices removed.

use vk_types::*;

/// The index that restarts a primitive for indices of `size` bytes.
pub fn restart_index(size: u32) -> u32 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        _ => 0xffff_ffff,
    }
}

/// The list topology that draws the same primitives as `topology`.
pub fn list_of(topology: VkPrimitiveTopology) -> Option<VkPrimitiveTopology> {
    Some(match topology {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST | VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY | VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY
        }
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST => VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        _ => return None,
    })
}

/// Rewrites `indices` drawn as `topology` into the list of [`list_of`] it, cut at `restart` (`None`: nowhere).
///
/// The vertices of a primitive keep the order that the draw's strip, fan or list gives them, except that the
/// provoking vertex leads (`provoking_first`) or ends it, with the winding kept: triangles of a strip that run the
/// other way round (the odd ones) and of a fan are rotated for that. A patch list keeps whole patches of
/// `patch_points` control points.
pub fn as_list(topology: VkPrimitiveTopology, indices: &[u32], restart: Option<u32>, provoking_first: bool, patch_points: u32) -> Option<Vec<u32>> {
    list_of(topology)?;
    let mut out: Vec<u32> = Vec::with_capacity(indices.len() * 2);
    let mut start = 0;
    let mut run = |s: usize, e: usize| emit(topology, &indices[s..e], provoking_first, patch_points, &mut out);
    if let Some(r) = restart {
        for (i, &v) in indices.iter().enumerate() {
            if v == r {
                run(start, i);
                start = i + 1;
            }
        }
    }
    run(start, indices.len());
    Some(out)
}

/// Appends the primitives of one run of indices (between two restarts).
fn emit(topology: VkPrimitiveTopology, run: &[u32], provoking_first: bool, patch_points: u32, out: &mut Vec<u32>) {
    let n = run.len();
    match topology {
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST => {
            let p = patch_points.max(1) as usize;
            out.extend_from_slice(&run[..n / p * p]);
        }
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST => out.extend_from_slice(run),
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST => out.extend_from_slice(&run[..n / 2 * 2]),
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => {
            for w in run.windows(2) {
                out.extend_from_slice(w);
            }
        }
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => out.extend_from_slice(&run[..n / 3 * 3]),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
            for (i, w) in run.windows(3).enumerate() {
                match (i % 2 == 1, provoking_first) {
                    (false, _) => out.extend_from_slice(w),
                    // (i + 1, i, i + 2), the first vertex of the strip's triangle (i) leading.
                    (true, true) => out.extend_from_slice(&[w[0], w[2], w[1]]),
                    (true, false) => out.extend_from_slice(&[w[1], w[0], w[2]]),
                }
            }
        }
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
            // The triangles are (i + 1, i + 2, 0); the last vertex of one that provokes with it is i + 2.
            if n >= 3 {
                for w in run[1..].windows(2) {
                    if provoking_first {
                        out.extend_from_slice(&[w[0], w[1], run[0]]);
                    } else {
                        out.extend_from_slice(&[run[0], w[0], w[1]]);
                    }
                }
            }
        }
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => out.extend_from_slice(&run[..n / 4 * 4]),
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
            for w in run.windows(4) {
                out.extend_from_slice(w);
            }
        }
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => out.extend_from_slice(&run[..n / 6 * 6]),
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
            let prims = if n < 6 { 0 } else { (n - 4) / 2 };
            for p in 0..prims {
                let at = strip_adjacency(p, prims, provoking_first);
                out.extend(at.iter().map(|&k| run[k]));
            }
        }
        _ => {}
    }
}

/// The positions in a strip with adjacency of the vertices of its triangle `i` of `prims`, in the order of a list with
/// adjacency (first, adjacent to first and second, second, adjacent to second and third, third, adjacent to third and
/// first). Table 10.1 of the OpenGL specification, as in the geometry shader's input.
fn strip_adjacency(i: usize, prims: usize, provoking_first: bool) -> [usize; 6] {
    let last = i + 1 == prims;
    if prims == 1 {
        [0, 1, 2, 5, 4, 3]
    } else if i == 0 {
        [0, 1, 2, 6, 4, 3]
    } else if i % 2 == 1 {
        let v = [2 * i + 2, 2 * i - 2, 2 * i, 2 * i + 3, 2 * i + 4, if last { 2 * i + 5 } else { 2 * i + 6 }];
        // The first vertex leads: rotated to start at the vertex 2i, the winding kept.
        if provoking_first {
            [v[2], v[3], v[4], v[5], v[0], v[1]]
        } else {
            v
        }
    } else {
        [2 * i, 2 * i - 2, 2 * i + 2, if last { 2 * i + 5 } else { 2 * i + 6 }, 2 * i + 4, 2 * i + 3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_cut_where_it_restarts() {
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, &[0, 1, 2, 3, 0xffff, 4, 5, 6], Some(0xffff), true, 3).unwrap();
        assert_eq!(v, [0, 1, 2, 4, 5, 6]);
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, &[0, 1, 2, 0xffff, 3, 4], Some(0xffff), true, 3).unwrap();
        assert_eq!(v, [0, 1, 3, 4]);
    }

    #[test]
    fn a_strip_restarts_into_separate_strips() {
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, &[1, 4, 0xffff, 2, 1], Some(0xffff), true, 3).unwrap();
        assert_eq!(v, [1, 4, 2, 1]);
        // Without restart the largest index is a vertex.
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, &[1, 0xffff, 2], None, true, 3).unwrap();
        assert_eq!(v, [1, 0xffff, 0xffff, 2]);
    }

    #[test]
    fn the_triangles_of_a_strip_keep_their_winding_and_their_provoking_vertex() {
        let strip = [0, 1, 2, 3, 4];
        assert_eq!(as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, &strip, None, false, 3).unwrap(), [0, 1, 2, 2, 1, 3, 2, 3, 4]);
        // The second triangle (1, 2, 3) runs the other way: (2, 1, 3) leads with 2, (1, 3, 2) with 1.
        assert_eq!(as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, &strip, None, true, 3).unwrap(), [0, 1, 2, 1, 3, 2, 2, 3, 4]);
    }

    #[test]
    fn a_fan_is_a_list_of_triangles_around_its_first_vertex() {
        let fan = [9, 1, 2, 3];
        assert_eq!(as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, &fan, None, true, 3).unwrap(), [1, 2, 9, 2, 3, 9]);
        assert_eq!(as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, &fan, None, false, 3).unwrap(), [9, 1, 2, 9, 2, 3]);
        let cut = [9, 1, 2, 0xffff, 8, 4, 5];
        assert_eq!(as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, &cut, Some(0xffff), true, 3).unwrap(), [1, 2, 9, 4, 5, 8]);
    }

    #[test]
    fn strips_with_adjacency_become_lists_with_adjacency() {
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, &[0, 1, 2, 3, 4], None, true, 3).unwrap();
        assert_eq!(v, [0, 1, 2, 3, 1, 2, 3, 4]);
        let one = as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY, &[0, 1, 2, 3, 4, 5], None, true, 3).unwrap();
        assert_eq!(one, [0, 1, 2, 5, 4, 3]);
        let two = as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY, &[0, 1, 2, 3, 4, 5, 6, 7], None, false, 3).unwrap();
        assert_eq!(two, [0, 1, 2, 6, 4, 3, 4, 0, 2, 5, 6, 7]);
    }

    #[test]
    fn a_patch_list_keeps_whole_patches() {
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, &[0, 1, 2, 3, 0xffff, 4, 5, 6, 7, 8, 0xffff, 9], Some(0xffff), true, 3).unwrap();
        assert_eq!(v, [0, 1, 2, 4, 5, 6]);
        let v = as_list(VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, &[0, 1, 0xffff, 2, 3, 4], Some(0xffff), true, 3).unwrap();
        assert_eq!(v, [2, 3, 4]);
    }
}

/// The passes of `vk_shader::restart_list` (which work out the list of a draw whose indices the GPU wrote) step by step on the host,
/// with blocks of `block` indices: the list must be `as_list`'s.
#[cfg(test)]
mod gpu_list_tests {
    use super::*;
    use vk_shader::restart_list::list_shape;

    const NONE: u32 = u32::MAX;

    struct Run<'a> {
        idx: &'a [u32],
        restart: Option<u32>,
        topology: u32,
        m: u32,
        span: u32,
        per: u32,
        pf: bool,
    }

    impl Run<'_> {
        fn val(&self, q: u32) -> u32 {
            self.idx.get(q as usize).copied().unwrap_or(0)
        }
        fn is_restart(&self, q: u32) -> bool {
            (q as usize) < self.idx.len() && Some(self.val(q)) == self.restart
        }
        fn in_run(&self, a: u32, b: u32) -> bool {
            (b as usize) < self.idx.len() && (a..=b).all(|t| !self.is_restart(t))
        }
        fn starts(&self, q: u32, rs: u32) -> bool {
            let j = q - rs;
            !(self.topology == 5 && j == 0) && j % self.m == 0 && self.in_run(q, q + self.span)
        }
        fn emit(&self, q: u32, rs: u32, hub: u32, out: &mut Vec<u32>) {
            match self.topology {
                4 => {
                    let v = [self.val(q), self.val(q + 1), self.val(q + 2)];
                    out.extend(match ((q - rs) % 2 == 1, self.pf) {
                        (false, _) => v,
                        (true, true) => [v[0], v[2], v[1]],
                        (true, false) => [v[1], v[0], v[2]],
                    });
                }
                5 => out.extend(if self.pf { [self.val(q), self.val(q + 1), hub] } else { [hub, self.val(q), self.val(q + 1)] }),
                9 => {
                    let i = (q - rs) / 2;
                    let last = !self.in_run(q + 6, q + 7);
                    let e = if last { 2 * i + 5 } else { 2 * i + 6 };
                    let v: [u32; 6] = if i == 0 && last {
                        [0, 1, 2, 5, 4, 3]
                    } else if i == 0 {
                        [0, 1, 2, 6, 4, 3]
                    } else if i % 2 == 1 {
                        if self.pf { [2 * i, 2 * i + 3, 2 * i + 4, e, 2 * i + 2, 2 * i - 2] } else { [2 * i + 2, 2 * i - 2, 2 * i, 2 * i + 3, 2 * i + 4, e] }
                    } else {
                        [2 * i, 2 * i - 2, 2 * i + 2, e, 2 * i + 4, 2 * i + 3]
                    };
                    out.extend(v.iter().map(|&k| self.val(rs + k)));
                }
                _ => out.extend((0..self.per).map(|t| self.val(q + t))),
            }
        }

        /// The count, scan and emit passes, with blocks of `block` indices; the primitives `k0` to `k1`.
        fn list(&self, block: u32, k0: u32, k1: u32) -> (u32, Vec<u32>) {
            let n = self.idx.len() as u32;
            let blocks = n.div_ceil(block);
            // Count.
            let mut summary = Vec::new();
            for b in 0..blocks {
                let (bs, be) = (b * block, (b * block + block).min(n));
                let mut c = [0u32; 32];
                let (mut rs, mut suffix, mut fbv) = (NONE, 0, 0);
                for q in bs..be {
                    if rs == NONE {
                        if self.topology == 5 && q == bs {
                            fbv = u32::from(self.in_run(q, q + self.span));
                        } else if self.in_run(q, q + self.span) {
                            c[((q - bs) % self.m) as usize] += 1;
                        }
                    } else if self.starts(q, rs) {
                        suffix += 1;
                    }
                    if self.is_restart(q) {
                        rs = q + 1;
                    }
                }
                let hub = if rs != NONE && rs < n { self.val(rs) } else { 0 };
                summary.push((c, rs != NONE, rs, suffix, hub, self.val(bs), fbv));
            }
            // Scan.
            let (mut rs, mut hub, mut k) = (0, summary.first().map_or(0, |s| s.5), 0);
            let mut lb = Vec::new();
            for (b, s) in summary.iter().enumerate() {
                let bs = b as u32 * block;
                lb.push((k, rs, hub));
                let r = (self.m - (bs - rs) % self.m) % self.m;
                k += s.0[r as usize] + s.3;
                if self.topology == 5 && s.6 != 0 && rs != bs {
                    k += 1;
                }
                if s.1 {
                    (rs, hub) = (s.2, s.4);
                }
            }
            let total = k;
            // Emit.
            let mut out = Vec::new();
            for b in 0..blocks {
                let (bs, be) = (b * block, (b * block + block).min(n));
                let (mut k, mut rs, mut hub) = lb[b as usize];
                let next = lb.get(b as usize + 1).map_or(total, |l| l.0);
                if k >= k1 || next <= k0 {
                    continue;
                }
                for q in bs..be {
                    if self.starts(q, rs) {
                        if k >= k0 {
                            self.emit(q, rs, hub, &mut out);
                        }
                        k += 1;
                        if k >= k1 {
                            break;
                        }
                    }
                    if self.is_restart(q) {
                        rs = q + 1;
                        hub = if q + 1 < n { self.val(q + 1) } else { 0 };
                    }
                }
            }
            (total, out)
        }
    }

    const TOPOLOGIES: [VkPrimitiveTopology; 11] = [
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
    ];

    #[test]
    fn the_gpu_passes_make_the_list_the_host_makes() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let r = 0xffff;
        for (number, &topology) in TOPOLOGIES.iter().enumerate() {
            for case in 0..300 {
                let patch = 1 + (next() % 5) as u32;
                let len = (next() % 60) as usize;
                // (Restarts often, rarely or never; the restart index without restart is a vertex.)
                let every = [3, 9, 1000][case % 3];
                let idx: Vec<u32> = (0..len).map(|_| if next() % every == 0 { r } else { (next() % 50) as u32 }).collect();
                let restart = (case % 4 != 3).then_some(r);
                let pf = case % 2 == 0;
                let want = as_list(topology, &idx, restart, pf, patch).unwrap();
                let (m, span, per) = list_shape(number as u32, patch);
                let run = Run { idx: &idx, restart, topology: number as u32, m, span, per, pf };
                for block in [1, 2, 3, 5, 8, 64] {
                    let (total, all) = run.list(block, 0, u32::MAX);
                    assert_eq!(all, want, "topology {number} block {block} restart {restart:?} indices {idx:?}");
                    assert_eq!(total as usize * per as usize, want.len());
                    // (A run of the list from k0 to k1 is that part of the list.)
                    if total > 2 {
                        let (k0, k1) = (1, total - 1);
                        let (_, part) = run.list(block, k0, k1);
                        assert_eq!(part, want[(k0 * per) as usize..(k1 * per) as usize], "topology {number} block {block} run {k0}..{k1}");
                    }
                }
            }
        }
    }
}
