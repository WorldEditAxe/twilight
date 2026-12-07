//! Page tracking of sparse textures (ARB_sparse_texture / ARB_sparse_texture2): the pure data structure, ported
//! from `src/gl/sparse.ts`. Sparse textures are fully allocated; commitment is tracked per virtual page. Uncommitted
//! pages always hold zeros (they are cleared when decommitted and after every write that may reach them, see
//! `sparse.rs`), the sparse GLSL lookups read residency from the bitmap of [`SparseTexture::residency_words`].

use crate::enums::*;
use crate::types::GLenum;

/// Bytes per texel of the formats with standard virtual page sizes (ARB_sparse_texture2, table 8.X).
fn sparse_format_bytes(f: GLenum) -> Option<u32> {
    Some(match f {
        GL_R8 | GL_R8_SNORM | GL_R8I | GL_R8UI => 1,
        GL_R16 | GL_R16_SNORM | GL_RG8 | GL_RG8_SNORM | GL_RGB565 | GL_R16F | GL_R16I | GL_R16UI | GL_RG8I | GL_RG8UI => 2,
        // Depth: only depth16unorm can be a buffer copy destination (uncommitted pages are zeroed by copies).
        GL_DEPTH_COMPONENT16 => 2,
        GL_RG16 | GL_RG16_SNORM | GL_RGBA8 | GL_RGBA8_SNORM | GL_RGB10_A2 | GL_RGB10_A2UI | GL_RG16F | GL_R32F | GL_R11F_G11F_B10F
        | GL_RGB9_E5 | GL_R32I | GL_R32UI | GL_RG16I | GL_RG16UI | GL_RGBA8I | GL_RGBA8UI => 4,
        GL_RGBA16 | GL_RGBA16_SNORM | GL_RGBA16F | GL_RG32F | GL_RG32I | GL_RG32UI | GL_RGBA16I | GL_RGBA16UI => 8,
        GL_RGBA32F | GL_RGBA32I | GL_RGBA32UI => 16,
        _ => return None,
    })
}

/// Standard 64 KiB page shapes by bytes per texel: 2D (and layered) images.
fn page_2d(bytes: u32) -> [u32; 3] {
    match bytes {
        1 => [256, 256, 1],
        2 => [256, 128, 1],
        4 => [128, 128, 1],
        8 => [128, 64, 1],
        _ => [64, 64, 1],
    }
}

/// 3D images.
fn page_3d(bytes: u32) -> [u32; 3] {
    match bytes {
        1 => [64, 32, 32],
        2 => [32, 32, 32],
        4 => [32, 32, 16],
        8 => [32, 16, 16],
        _ => [16, 16, 16],
    }
}

/// Targets that accept `GL_TEXTURE_SPARSE_ARB` (ARB_sparse_texture; multisample targets with ARB_sparse_texture2).
pub(crate) fn is_sparse_target(t: GLenum) -> bool {
    matches!(
        t,
        GL_TEXTURE_2D
            | GL_TEXTURE_2D_ARRAY
            | GL_TEXTURE_CUBE_MAP
            | GL_TEXTURE_CUBE_MAP_ARRAY
            | GL_TEXTURE_3D
            | GL_TEXTURE_RECTANGLE
            | GL_TEXTURE_2D_MULTISAMPLE
            | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
    )
}

/// Virtual page size (x, y, z) of an internal format for a target (`None`: the format has no sparse page sizes).
pub(crate) fn virtual_page_size(target: GLenum, internalformat: GLenum) -> Option<[u32; 3]> {
    let b = sparse_format_bytes(internalformat)?;
    Some(if target == GL_TEXTURE_3D { page_3d(b) } else { page_2d(b) })
}

/// One mip level of a sparse texture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SparseLevel {
    /// Level size; `d` is the depth (3D) or the layer count (arrays, cube faces).
    pub w: u32,
    pub h: u32,
    pub d: u32,
    /// Pages per dimension.
    pub px: u32,
    pub py: u32,
    pub pz: u32,
    /// First bit of the level in the page bitmap.
    pub bit: u32,
}

/// A page (level and page coordinates).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Page {
    pub level: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// A texel region.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Region {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
}

/// Commitment of a sparse texture's pages.
#[derive(Debug)]
pub(crate) struct SparseTexture {
    pub page: [u32; 3],
    pub levels: Vec<SparseLevel>,
    /// Levels at or above this index form the mip tail (committed as a unit per layer).
    pub num_sparse_levels: u32,
    pub is_3d: bool,
    pub bits: Vec<u32>,
    /// Residency record on the GPU (see [`residency_words`](Self::residency_words)), rewritten after commitment changes.
    pub gpu: Option<gpu::BufferId>,
    /// Size in bytes of `gpu`.
    pub gpu_size: u64,
    pub gpu_stale: bool,
}

fn shr(v: u32, l: u32) -> u32 {
    v.checked_shr(l).unwrap_or(0)
}

impl SparseTexture {
    /// `d` is the depth of a 3D texture, else the layer count (1 for plain 2D).
    pub fn new(page: [u32; 3], w: u32, h: u32, d: u32, levels: u32, is_3d: bool) -> Self {
        let mut out = Vec::with_capacity(levels as usize);
        let mut bit = 0u32;
        let mut sparse = levels;
        for l in 0..levels {
            let lw = shr(w, l).max(1);
            let lh = shr(h, l).max(1);
            let ld = if is_3d { shr(d, l).max(1) } else { d };
            if sparse == levels && (lw < page[0] || lh < page[1] || (is_3d && ld < page[2])) {
                sparse = l;
            }
            let px = lw.div_ceil(page[0]);
            let py = lh.div_ceil(page[1]);
            let pz = ld.div_ceil(page[2]);
            out.push(SparseLevel { w: lw, h: lh, d: ld, px, py, pz, bit });
            bit += px * py * pz;
        }
        SparseTexture {
            page,
            levels: out,
            num_sparse_levels: sparse,
            is_3d,
            bits: vec![0; (bit.div_ceil(32) as usize).max(1)],
            gpu: None,
            gpu_size: 0,
            gpu_stale: true,
        }
    }

    fn index(&self, level: u32, x: u32, y: u32, z: u32) -> u32 {
        let l = &self.levels[level as usize];
        l.bit + (z * l.py + y) * l.px + x
    }

    pub fn is_committed(&self, level: u32, x: u32, y: u32, z: u32) -> bool {
        let b = self.index(level, x, y, z);
        (self.bits[(b >> 5) as usize] >> (b & 31)) & 1 != 0
    }

    fn set(&mut self, level: u32, x: u32, y: u32, z: u32, on: bool) {
        let b = self.index(level, x, y, z);
        if on {
            self.bits[(b >> 5) as usize] |= 1 << (b & 31);
        } else {
            self.bits[(b >> 5) as usize] &= !(1 << (b & 31));
        }
    }

    /// Commits / decommits the pages covering a region (validated by the caller). Returns the decommitted pages
    /// whose contents must be cleared.
    #[allow(clippy::too_many_arguments)]
    pub fn commit(&mut self, level: u32, x: u32, y: u32, z: u32, w: u32, h: u32, d: u32, on: bool) -> Vec<Page> {
        let mut cleared = Vec::new();
        let [sx, sy, sz] = self.page;
        if level >= self.num_sparse_levels {
            // Mip tail: every tail level of the layers touched (3D: the whole tail).
            for l in self.num_sparse_levels..self.levels.len() as u32 {
                let lv = self.levels[l as usize];
                let (z0, z1) = if self.is_3d { (0, lv.pz) } else { (z / sz, lv.pz.min((z + d).div_ceil(sz))) };
                self.apply(l, (0, lv.px), (0, lv.py), (z0, z1), on, &mut cleared);
            }
        } else {
            let lv = self.levels[level as usize];
            let xs = (x / sx, lv.px.min((x + w).div_ceil(sx)));
            let ys = (y / sy, lv.py.min((y + h).div_ceil(sy)));
            let zs = (z / sz, lv.pz.min((z + d).div_ceil(sz)));
            self.apply(level, xs, ys, zs, on, &mut cleared);
        }
        if !cleared.is_empty() || on {
            self.gpu_stale = true;
        }
        cleared
    }

    fn apply(&mut self, l: u32, xs: (u32, u32), ys: (u32, u32), zs: (u32, u32), on: bool, cleared: &mut Vec<Page>) {
        for pz in zs.0..zs.1 {
            for py in ys.0..ys.1 {
                for px in xs.0..xs.1 {
                    if self.is_committed(l, px, py, pz) == on {
                        continue;
                    }
                    self.set(l, px, py, pz, on);
                    if !on {
                        cleared.push(Page { level: l, x: px, y: py, z: pz });
                    }
                }
            }
        }
    }

    /// Uncommitted page regions (texel ranges) of a level: runs of pages along x.
    pub fn uncommitted_regions(&self, level: u32) -> Vec<Region> {
        let l = self.levels[level as usize];
        let [sx, sy, sz] = self.page;
        let mut out = Vec::new();
        for pz in 0..l.pz {
            for py in 0..l.py {
                let mut px = 0;
                while px < l.px {
                    if self.is_committed(level, px, py, pz) {
                        px += 1;
                        continue;
                    }
                    let start = px;
                    while px < l.px && !self.is_committed(level, px, py, pz) {
                        px += 1;
                    }
                    let (x0, y0, z0) = (start * sx, py * sy, pz * sz);
                    out.push(Region { x: x0, y: y0, z: z0, w: l.w.min(px * sx) - x0, h: l.h.min(y0 + sy) - y0, d: l.d.min(z0 + sz) - z0 });
                }
            }
        }
        out
    }

    /// The texel region of a page.
    pub fn page_region(&self, p: Page) -> Region {
        let l = self.levels[p.level as usize];
        let [sx, sy, sz] = self.page;
        let (x0, y0, z0) = (p.x * sx, p.y * sy, p.z * sz);
        Region { x: x0, y: y0, z: z0, w: l.w.min(x0 + sx) - x0, h: l.h.min(y0 + sy) - y0, d: l.d.min(z0 + sz) - z0 }
    }

    /// Whether every page of every level is committed.
    pub fn all_committed(&self) -> bool {
        let n: u32 = self.levels.iter().map(|l| l.px * l.py * l.pz).sum();
        (0..n).all(|b| (self.bits[(b >> 5) as usize] >> (b & 31)) & 1 != 0)
    }

    /// GPU residency record: `[levels, sparse levels, page x, page y, page z, 0, 0, 0]`, per level
    /// `[first bit, pages x, pages y, pages z]`, then the page bitmap.
    pub fn residency_words(&self) -> Vec<u32> {
        let n = self.levels.len();
        let mut out = vec![0u32; 8 + 4 * n + self.bits.len()];
        out[..5].copy_from_slice(&[n as u32, self.num_sparse_levels, self.page[0], self.page[1], self.page[2]]);
        for (i, l) in self.levels.iter().enumerate() {
            out[8 + 4 * i..12 + 4 * i].copy_from_slice(&[l.bit, l.px, l.py, l.pz]);
        }
        out[8 + 4 * n..].copy_from_slice(&self.bits);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_sizes_by_format_and_target() {
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_RGBA8), Some([128, 128, 1]));
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_R8), Some([256, 256, 1]));
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_RGBA16F), Some([128, 64, 1]));
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_RGBA32F), Some([64, 64, 1]));
        assert_eq!(virtual_page_size(GL_TEXTURE_3D, GL_RGBA8), Some([32, 32, 16]));
        assert_eq!(virtual_page_size(GL_TEXTURE_3D, GL_R16F), Some([32, 32, 32]));
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_DEPTH_COMPONENT16), Some([256, 128, 1]));
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_RGB8), None);
        assert_eq!(virtual_page_size(GL_TEXTURE_2D, GL_DEPTH24_STENCIL8), None);
        assert!(is_sparse_target(GL_TEXTURE_CUBE_MAP) && !is_sparse_target(GL_TEXTURE_1D) && !is_sparse_target(GL_TEXTURE_BUFFER));
    }

    #[test]
    fn levels_and_mip_tail() {
        // 512x256, page 128x128: level 0 is 4x2 pages, level 1 (256x128) 2x1, level 2 (128x64) is shorter than a page: the tail.
        let s = SparseTexture::new([128, 128, 1], 512, 256, 1, 10, false);
        assert_eq!(s.num_sparse_levels, 2);
        assert_eq!((s.levels[0].px, s.levels[0].py, s.levels[0].pz, s.levels[0].bit), (4, 2, 1, 0));
        assert_eq!((s.levels[1].px, s.levels[1].py, s.levels[1].bit), (2, 1, 8));
        assert_eq!((s.levels[2].w, s.levels[2].h, s.levels[2].px, s.levels[2].bit), (128, 64, 1, 10));
        assert_eq!(s.levels[9].w, 1);
        assert_eq!(s.bits.len(), 1);
        // A texture smaller than a page is all tail.
        assert_eq!(SparseTexture::new([128, 128, 1], 64, 64, 1, 1, false).num_sparse_levels, 0);
        // No tail when every level is at least a page.
        assert_eq!(SparseTexture::new([128, 128, 1], 256, 256, 1, 2, false).num_sparse_levels, 2);
    }

    #[test]
    fn commit_and_uncommitted_regions_2d() {
        let mut s = SparseTexture::new([128, 128, 1], 300, 200, 1, 1, false);
        assert_eq!((s.levels[0].px, s.levels[0].py), (3, 2));
        // Everything is uncommitted: one run per page row.
        assert_eq!(s.uncommitted_regions(0), vec![Region { x: 0, y: 0, z: 0, w: 300, h: 128, d: 1 }, Region { x: 0, y: 128, z: 0, w: 300, h: 72, d: 1 }]);
        assert!(s.commit(0, 128, 0, 0, 128, 128, 1, true).is_empty());
        assert!(s.is_committed(0, 1, 0, 0) && !s.is_committed(0, 0, 0, 0));
        assert!(s.gpu_stale);
        let r = s.uncommitted_regions(0);
        assert_eq!(r.len(), 3);
        assert_eq!(r[0], Region { x: 0, y: 0, z: 0, w: 128, h: 128, d: 1 });
        assert_eq!(r[1], Region { x: 256, y: 0, z: 0, w: 44, h: 128, d: 1 });
        assert_eq!(r[2], Region { x: 0, y: 128, z: 0, w: 300, h: 72, d: 1 });
        // The partial edge page commits with a size ending at the level edge.
        s.commit(0, 256, 128, 0, 44, 72, 1, true);
        assert!(s.is_committed(0, 2, 1, 0));
        assert!(!s.all_committed());
        s.commit(0, 0, 0, 0, 300, 200, 1, true);
        assert!(s.all_committed());
        assert!(s.uncommitted_regions(0).is_empty());
        // Decommitting reports only pages that were committed.
        assert_eq!(s.commit(0, 0, 0, 0, 128, 128, 1, false), vec![Page { level: 0, x: 0, y: 0, z: 0 }]);
        assert!(s.commit(0, 0, 0, 0, 128, 128, 1, false).is_empty());
        assert_eq!(s.page_region(Page { level: 0, x: 2, y: 1, z: 0 }), Region { x: 256, y: 128, z: 0, w: 44, h: 72, d: 1 });
    }

    #[test]
    fn commit_3d() {
        let mut s = SparseTexture::new([32, 32, 16], 64, 64, 40, 3, true);
        assert_eq!((s.levels[0].px, s.levels[0].py, s.levels[0].pz), (2, 2, 3));
        // Level 1 is 32x32x20 (still sparse), level 2 is 16x16x10: the tail.
        assert_eq!(s.num_sparse_levels, 2);
        s.commit(0, 32, 0, 16, 32, 32, 16, true);
        assert!(s.is_committed(0, 1, 0, 1));
        assert!(!s.is_committed(0, 1, 0, 0) && !s.is_committed(0, 0, 0, 1) && !s.is_committed(0, 1, 1, 1));
        // The partial last slab: depth 40 = 2 * 16 + 8.
        s.commit(0, 0, 0, 32, 64, 64, 8, true);
        assert!(s.is_committed(0, 0, 0, 2) && s.is_committed(0, 1, 1, 2));
        let r = s.uncommitted_regions(0);
        // Slab 0: two page rows of 64 wide runs; slab 1: row 0 has page x=0 only, row 1 both.
        assert_eq!(r.len(), 2 + 2);
        assert_eq!(r[2], Region { x: 0, y: 0, z: 16, w: 32, h: 32, d: 16 });
        assert_eq!(r[3], Region { x: 0, y: 32, z: 16, w: 64, h: 32, d: 16 });
        // Tail: a commit commits the whole tail of a 3D texture.
        s.commit(2, 0, 0, 0, 16, 16, 10, true);
        assert!(s.is_committed(2, 0, 0, 0));
        assert_eq!(s.commit(2, 0, 0, 0, 16, 16, 10, false), vec![Page { level: 2, x: 0, y: 0, z: 0 }]);
    }

    #[test]
    fn arrays_and_cube_maps_commit_per_layer_with_a_per_layer_tail() {
        // 2D array of 4 layers, 256x256: level 0 (2x2 pages per layer) is sparse, level 1 (128x128) is the first below... equal to a page.
        let mut s = SparseTexture::new([128, 128, 1], 256, 256, 4, 9, false);
        assert_eq!(s.num_sparse_levels, 2);
        assert_eq!((s.levels[0].pz, s.levels[1].pz), (4, 4));
        s.commit(0, 0, 0, 1, 128, 128, 2, true);
        assert!(s.is_committed(0, 0, 0, 1) && s.is_committed(0, 0, 0, 2) && !s.is_committed(0, 0, 0, 0) && !s.is_committed(0, 0, 0, 3));
        // Committing the tail of layers 2..3 commits every tail level of those layers only.
        s.commit(2, 0, 0, 2, 64, 64, 2, true);
        for l in 2..9 {
            assert!(s.is_committed(l, 0, 0, 2) && s.is_committed(l, 0, 0, 3), "level {l}");
            assert!(!s.is_committed(l, 0, 0, 0) && !s.is_committed(l, 0, 0, 1), "level {l}");
        }
        assert_eq!(s.commit(5, 0, 0, 2, 1, 1, 1, false).len(), 7, "levels 2..=8 of layer 2");
        // Cube map: 6 layers per level.
        let c = SparseTexture::new([128, 128, 1], 128, 128, 6, 8, false);
        assert_eq!(c.levels[0].pz, 6);
        assert_eq!(c.num_sparse_levels, 1);
        assert_eq!(c.uncommitted_regions(0).len(), 6);
        assert_eq!(c.uncommitted_regions(1).len(), 6);
    }

    #[test]
    fn residency_words_layout() {
        let mut s = SparseTexture::new([128, 128, 1], 256, 256, 1, 3, false);
        s.commit(0, 128, 128, 0, 128, 128, 1, true);
        let w = s.residency_words();
        // Level 1 is 128x128 (sparse), level 2 is 64x64: the tail starts at 2.
        assert_eq!(s.num_sparse_levels, 2);
        assert_eq!(&w[..8], &[3, 2, 128, 128, 1, 0, 0, 0]);
        assert_eq!(&w[8..12], &[0, 2, 2, 1]);
        assert_eq!(&w[12..16], &[4, 1, 1, 1]);
        assert_eq!(&w[16..20], &[5, 1, 1, 1]);
        assert_eq!(w.len(), 8 + 12 + 1);
        assert_eq!(w[20], 1 << 3);
    }

    #[test]
    fn bitmap_spans_words() {
        let mut s = SparseTexture::new([64, 64, 1], 64 * 40, 64, 1, 1, false);
        assert_eq!(s.bits.len(), 2);
        s.commit(0, 64 * 33, 0, 0, 64, 64, 1, true);
        assert_eq!(s.bits[1], 1 << 1);
        assert_eq!(s.residency_words().len(), 8 + 4 + 2);
    }
}
