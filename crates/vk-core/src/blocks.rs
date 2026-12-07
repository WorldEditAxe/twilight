//! Block-compressed images (BC, ETC2/EAC, ASTC).
//!
//! WebGPU's compressed textures are optional, and a texture could not give back the bytes an application wrote anyway, so
//! an image of a block-compressed format is two things:
//!
//! * a texture of decoded texels (`FormatInfo::gpu`, see [`crate::formats::decoded_format`]) that views and samplers
//!   read, and blits sample from;
//! * the shadow: the image's blocks as the application wrote them, in the layout of [`BlockLayout`], which the copies out
//!   of the image return byte for byte.
//!
//! The shadow lives on the CPU. Everything that writes such an image (buffer to image copies, image to image copies and
//! the host image copies, which run as commands) goes through [`crate::exec`], which stores the blocks in the shadow and
//! then decodes the touched ones into the texture ([`refresh`]); a compressed image is not a render target, a storage
//! image or a blit destination, so nothing else writes it. Copies out of the image and copies between compressed images
//! never reach the GPU for their source, and only a source the GPU produced (a buffer an earlier command wrote, an
//! uncompressed image) needs a readback.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use gpu::{CommandStream, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureFormat, TextureId};
use vk_decode::Format;

use crate::util::{align_up, lock};

/// Where the blocks of a block-compressed image lie in its shadow: the mip levels one after the other, in each the array
/// layers (a 3D image has one), in each the block layers in z, the rows of blocks in y and the blocks in x. Partial
/// blocks at the edges of a level count as whole blocks.
pub struct BlockLayout {
    pub codec: Format,
    extent: [u32; 3],
    is_3d: bool,
    layers: u32,
    /// The byte offset of each mip level, then the size of the shadow.
    levels: Vec<u64>,
}

/// Blocks of one mip level, in a range of array layers (or, in a 3D image, of block layers): the unit of a copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockRegion {
    pub mip: u32,
    /// The first array layer and how many (a 3D image: 0 and 1).
    pub layer: u32,
    pub layers: u32,
    /// The first block and the number of blocks in x, y and z (z only counts in a 3D image).
    pub origin: [u32; 3],
    pub count: [u32; 3],
}

/// How the blocks of a region lie in a buffer (or in the host's memory): the byte offset of the first block, and the
/// bytes between two rows and between two slices (array layers, or block layers of a 3D image).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Geometry {
    pub offset: u64,
    pub row_pitch: u64,
    pub slice_pitch: u64,
}

impl BlockLayout {
    pub fn new(codec: Format, is_3d: bool, extent: [u32; 3], mips: u32, layers: u32) -> BlockLayout {
        let mut l = BlockLayout { codec, extent, is_3d, layers, levels: Vec::with_capacity(mips as usize + 1) };
        let mut at = 0u64;
        for m in 0..mips {
            l.levels.push(at);
            at += l.level_bytes(m);
        }
        l.levels.push(at);
        l
    }

    /// The mip levels.
    pub fn mips(&self) -> u32 {
        self.levels.len().saturating_sub(1) as u32
    }

    /// The size of the shadow.
    pub fn total_bytes(&self) -> u64 {
        self.levels.last().copied().unwrap_or(0)
    }

    pub fn block_bytes(&self) -> u64 {
        self.codec.block_bytes() as u64
    }

    /// The size of mip level `mip` in texels (the depth is 1 in an image that is not 3D).
    pub fn mip_extent(&self, mip: u32) -> [u32; 3] {
        let d = |v: u32| (v >> mip).max(1);
        [d(self.extent[0]), d(self.extent[1]), if self.is_3d { d(self.extent[2]) } else { 1 }]
    }

    /// The blocks of mip level `mip` in x, y and z.
    pub fn mip_blocks(&self, mip: u32) -> [u32; 3] {
        let (bw, bh, bd) = self.codec.block_dim();
        let e = self.mip_extent(mip);
        [e[0].div_ceil(bw), e[1].div_ceil(bh), e[2].div_ceil(bd)]
    }

    fn layer_bytes(&self, mip: u32) -> u64 {
        let b = self.mip_blocks(mip);
        b[0] as u64 * b[1] as u64 * b[2] as u64 * self.block_bytes()
    }

    fn level_bytes(&self, mip: u32) -> u64 {
        self.layer_bytes(mip) * self.layers as u64
    }

    /// The byte offset in the shadow of block `(x, y, z)` of `layer` of mip level `mip`.
    pub fn block_offset(&self, mip: u32, layer: u32, [x, y, z]: [u32; 3]) -> u64 {
        let b = self.mip_blocks(mip);
        let index = (z as u64 * b[1] as u64 + y as u64) * b[0] as u64 + x as u64;
        self.levels[mip as usize] + layer as u64 * self.layer_bytes(mip) + index * self.block_bytes()
    }

    /// The region of the texels `offset` and `extent` of mip level `mip` and of `layers` array layers from `layer`.
    /// The offset is a multiple of the block size, and the extent is too unless it ends at the edge of the level.
    pub fn region(&self, mip: u32, layer: u32, layers: u32, offset: [u32; 3], extent: [u32; 3]) -> BlockRegion {
        let (bw, bh, bd) = self.codec.block_dim();
        let z = |v: u32, b: u32| if self.is_3d { v.div_ceil(b) } else { 1 };
        BlockRegion {
            mip,
            layer: if self.is_3d { 0 } else { layer },
            layers: if self.is_3d { 1 } else { layers },
            origin: [offset[0] / bw, offset[1] / bh, if self.is_3d { offset[2] / bd } else { 0 }],
            count: [extent[0].div_ceil(bw), extent[1].div_ceil(bh), z(extent[2], bd)],
        }
    }

    /// `r` with its size replaced: `blocks` in x and y and `slices` slices (array layers, or block layers of a 3D image).
    /// The blocks a copy moves are the same whatever the formats at its two ends.
    pub fn resized(&self, mut r: BlockRegion, blocks: [u32; 2], slices: u32) -> BlockRegion {
        r.count[0] = blocks[0];
        r.count[1] = blocks[1];
        if self.is_3d {
            r.count[2] = slices;
        } else {
            r.layers = slices;
        }
        r
    }

    /// The slices of a region: its array layers, or the block layers of a 3D image.
    pub fn slices(&self, r: &BlockRegion) -> u32 {
        if self.is_3d {
            r.count[2]
        } else {
            r.layers
        }
    }

    /// The size of the region in texels, cropped at the edge of the level; the depth counts the layers of an image that
    /// is not 3D.
    pub fn texel_extent(&self, r: &BlockRegion) -> [u32; 3] {
        let (bw, bh, bd) = self.codec.block_dim();
        let e = self.mip_extent(r.mip);
        let crop = |origin: u32, count: u32, block: u32, size: u32| (count * block).min(size.saturating_sub(origin * block));
        [
            crop(r.origin[0], r.count[0], bw, e[0]),
            crop(r.origin[1], r.count[1], bh, e[1]),
            if self.is_3d { crop(r.origin[2], r.count[2], bd, e[2]) } else { r.layers },
        ]
    }

    /// The geometry of the region's blocks packed tightly, from byte 0.
    pub fn tight(&self, r: &BlockRegion) -> Geometry {
        let row = r.count[0] as u64 * self.block_bytes();
        Geometry { offset: 0, row_pitch: row, slice_pitch: row * r.count[1] as u64 }
    }

    /// The geometry of a Vulkan buffer image copy of the region: `row_length` and `image_height` are in texels (the
    /// extent's when the copy gives 0).
    pub fn buffer_geometry(&self, offset: u64, row_length: u32, image_height: u32) -> Geometry {
        let (bw, bh, _) = self.codec.block_dim();
        let row = row_length.div_ceil(bw) as u64 * self.block_bytes();
        Geometry { offset, row_pitch: row, slice_pitch: row * image_height.div_ceil(bh) as u64 }
    }

    /// The bytes a buffer holds for the region, from its first block to the end of its last: where the region ends.
    pub fn span(&self, r: &BlockRegion, g: &Geometry) -> u64 {
        let n = self.slices(r) as u64;
        if n == 0 || r.count[0] == 0 || r.count[1] == 0 {
            return 0;
        }
        (n - 1) * g.slice_pitch + (r.count[1] as u64 - 1) * g.row_pitch + r.count[0] as u64 * self.block_bytes()
    }

    /// Calls `f(shadow offset, buffer offset, bytes)` for each stretch of the region that is contiguous in both the shadow
    /// and the buffer laid out as `g`.
    pub fn runs(&self, r: &BlockRegion, g: &Geometry, mut f: impl FnMut(u64, u64, usize)) {
        let len = r.count[0] as u64 * self.block_bytes();
        let mut pending: Option<(u64, u64, u64)> = None;
        for s in 0..self.slices(r) {
            let (layer, z) = if self.is_3d { (0, r.origin[2] + s) } else { (r.layer + s, 0) };
            for y in 0..r.count[1] {
                let shadow = self.block_offset(r.mip, layer, [r.origin[0], r.origin[1] + y, z]);
                let buffer = g.offset + s as u64 * g.slice_pitch + y as u64 * g.row_pitch;
                match &mut pending {
                    Some((ps, pb, pl)) if *ps + *pl == shadow && *pb + *pl == buffer => *pl += len,
                    _ => {
                        if let Some((ps, pb, pl)) = pending.replace((shadow, buffer, len)) {
                            f(ps, pb, pl as usize);
                        }
                    }
                }
            }
        }
        if let Some((ps, pb, pl)) = pending {
            f(ps, pb, pl as usize);
        }
    }

    /// Copies the region's blocks from `buf`, which holds the buffer from byte `base` on laid out as `g`, into `shadow`.
    pub fn store(&self, shadow: &mut [u8], r: &BlockRegion, g: &Geometry, base: u64, buf: &[u8]) {
        self.runs(r, g, |s, b, n| {
            let from = (b - base) as usize;
            if let (Some(src), Some(dst)) = (buf.get(from..from + n), shadow.get_mut(s as usize..s as usize + n)) {
                dst.copy_from_slice(src);
            }
        });
    }

    /// Copies the region's blocks out of `shadow` into `buf`, which holds the buffer from byte `base` on laid out as `g`.
    pub fn load(&self, shadow: &[u8], r: &BlockRegion, g: &Geometry, base: u64, buf: &mut [u8]) {
        self.runs(r, g, |s, b, n| {
            let to = (b - base) as usize;
            if let (Some(src), Some(dst)) = (shadow.get(s as usize..s as usize + n), buf.get_mut(to..to + n)) {
                dst.copy_from_slice(src);
            }
        });
    }
}

/// The shadow of one image.
pub struct BlockStore {
    pub layout: BlockLayout,
    /// The format of the texture that holds the decoded texels.
    pub decoded: TextureFormat,
    /// The blocks; empty until the image is first written or read (a block never written reads as zeros).
    shadow: Mutex<Vec<u8>>,
    /// How many times the blocks of each mip level were stored: what the raw images of its texel views (see
    /// [`crate::resource::Image::raw_level`]) compare to know the blocks changed.
    generations: Vec<AtomicU64>,
}

impl BlockStore {
    pub fn new(layout: BlockLayout, decoded: TextureFormat) -> BlockStore {
        let generations = (0..layout.mips()).map(|_| AtomicU64::new(0)).collect();
        BlockStore { layout, decoded, shadow: Mutex::new(Vec::new()), generations }
    }

    fn shadow(&self) -> std::sync::MutexGuard<'_, Vec<u8>> {
        let mut s = lock(&self.shadow);
        if s.is_empty() {
            s.resize(self.layout.total_bytes() as usize, 0);
        }
        s
    }

    /// Stores the region's blocks from `buf` (see [`BlockLayout::store`]).
    pub fn store(&self, r: &BlockRegion, g: &Geometry, base: u64, buf: &[u8]) {
        self.layout.store(&mut self.shadow(), r, g, base, buf);
        if let Some(n) = self.generations.get(r.mip as usize) {
            n.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The number of stores into mip level `mip`.
    pub fn generation(&self, mip: u32) -> u64 {
        self.generations.get(mip as usize).map_or(0, |n| n.load(Ordering::SeqCst))
    }

    /// Reads the region's blocks into `buf` (see [`BlockLayout::load`]).
    pub fn load(&self, r: &BlockRegion, g: &Geometry, base: u64, buf: &mut [u8]) {
        self.layout.load(&self.shadow(), r, g, base, buf);
    }

    /// The region's blocks as `(buffer offset, bytes)` runs of a buffer laid out as `g`: the stretches a copy to the buffer
    /// writes, leaving the bytes between rows alone.
    pub fn read_runs(&self, r: &BlockRegion, g: &Geometry) -> Vec<(u64, Vec<u8>)> {
        let shadow = self.shadow();
        let mut out = Vec::new();
        self.layout.runs(r, g, |s, b, n| {
            if let Some(bytes) = shadow.get(s as usize..s as usize + n) {
                out.push((b, bytes.to_vec()));
            }
        });
        out
    }

    /// The region's blocks packed tightly.
    pub fn read_tight(&self, r: &BlockRegion) -> Vec<u8> {
        let g = self.layout.tight(r);
        let mut out = vec![0u8; self.layout.span(r, &g) as usize];
        self.load(r, &g, 0, &mut out);
        out
    }
}

/// `v` as the bits of an IEEE half float, rounded to nearest even.
pub fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let man = x & 0x7F_FFFF;
    if exp == 0xFF {
        // Infinity, or a NaN that stays one.
        return sign | 0x7C00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    let round = |value: u32, rem: u32, half: u32| value + (rem > half || (rem == half && value & 1 == 1)) as u32;
    if e <= 0 {
        // A subnormal half, or zero.
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        return sign | round(m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16;
    }
    // A carry out of the mantissa raises the exponent, which is the right rounding.
    sign | round(((e as u32) << 10) | (man >> 13), man & 0x1FFF, 0x1000) as u16
}

/// The texels of the blocks `blocks` (tightly packed, `w` x `h` x `d` texels with `d` counting independent slices for the
/// formats that are not 3D) in the bytes of a texture of the format `decoded`, packed.
pub fn decode_texels(codec: &Format, decoded: TextureFormat, blocks: &[u8], w: u32, h: u32, d: u32) -> Vec<u8> {
    let half = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&f16_bits(v).to_le_bytes());
    match decoded {
        TextureFormat::R16Float => {
            let mut out = Vec::new();
            vk_decode::decode_image(codec, blocks, w, h, d).iter().for_each(|t| half(&mut out, t[0]));
            out
        }
        TextureFormat::Rg16Float => {
            let mut out = Vec::new();
            vk_decode::decode_image(codec, blocks, w, h, d).iter().for_each(|t| t[..2].iter().for_each(|&v| half(&mut out, v)));
            out
        }
        TextureFormat::Rgba16Float => {
            let mut out = Vec::new();
            vk_decode::decode_image(codec, blocks, w, h, d).iter().for_each(|t| t.iter().for_each(|&v| half(&mut out, v)));
            out
        }
        // The 8-bit formats; the sRGB ones as their encoded values, which the sRGB texture decodes when it is sampled.
        _ => vk_decode::decode_image_rgba8(codec, blocks, w, h, d).into_iter().flatten().collect(),
    }
}

/// The most texels one decode and upload handle: it bounds the memory a large region takes (decoded floats are 16 bytes a
/// texel before they are halved).
const BAND_TEXELS: u64 = 1 << 20;

/// Decodes the blocks of `r` from the shadow into `tex`, the decoded texture of the image, and records the uploads on
/// `stream`.
pub fn refresh(stream: &mut CommandStream, store: &BlockStore, tex: TextureId, r: &BlockRegion) {
    let l = &store.layout;
    let (bw, bh, bd) = l.codec.block_dim();
    let texel = store.decoded.bytes_per_texel() as u64;
    let [w, h, _] = l.texel_extent(r);
    let slices = l.slices(r);
    if slices == 0 || w == 0 || h == 0 {
        return;
    }
    // Bands of whole block rows and of as many slices as fit: a slice is a layer, or a block layer of a 3D image.
    let layer_texels = if l.is_3d { bd as u64 } else { 1 };
    let row_texels = r.count[0] as u64 * bw as u64 * bh as u64 * layer_texels;
    let slice_texels = row_texels * r.count[1] as u64;
    let (slices_per_band, rows_per_band) = if slice_texels <= BAND_TEXELS {
        ((BAND_TEXELS / slice_texels.max(1)).clamp(1, slices as u64) as u32, r.count[1])
    } else {
        (1, (BAND_TEXELS / row_texels.max(1)).clamp(1, r.count[1] as u64) as u32)
    };
    let mut s0 = 0;
    while s0 < slices {
        let n = slices_per_band.min(slices - s0);
        let mut y0 = 0;
        while y0 < r.count[1] {
            let rows = rows_per_band.min(r.count[1] - y0);
            let band = BlockRegion {
                mip: r.mip,
                layer: if l.is_3d { 0 } else { r.layer + s0 },
                layers: if l.is_3d { 1 } else { n },
                origin: [r.origin[0], r.origin[1] + y0, if l.is_3d { r.origin[2] + s0 } else { 0 }],
                count: [r.count[0], rows, if l.is_3d { n } else { 1 }],
            };
            let [bw_texels, bh_texels, bd_texels] = l.texel_extent(&band);
            let blocks = store.read_tight(&band);
            let texels = decode_texels(&l.codec, store.decoded, &blocks, bw_texels, bh_texels, bd_texels);
            let row = align_up(bw_texels as u64 * texel, 256) as usize;
            let mut data = vec![0u8; row * bh_texels as usize * bd_texels as usize];
            let packed = bw_texels as usize * texel as usize;
            for (i, src) in texels.chunks_exact(packed).enumerate() {
                data[i * row..i * row + packed].copy_from_slice(src);
            }
            let dst = TextureCopy {
                texture: tex,
                mip_level: band.mip,
                origin: Origin3d {
                    x: band.origin[0] * bw,
                    y: band.origin[1] * bh,
                    z: if l.is_3d { band.origin[2] * bd } else { band.layer },
                },
                aspect: TextureAspect::All,
            };
            let size = Extent3d { width: bw_texels, height: bh_texels, depth_or_array_layers: bd_texels };
            stream.upload_texture(&data, row as u32, bh_texels, dst, size);
            y0 += rows;
        }
        s0 += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_decode::Codec;

    fn bc1() -> Format {
        Format::new(Codec::Bc1Rgba, false, false, false)
    }

    fn astc_3d() -> Format {
        Format::new(Codec::Astc { x: 4, y: 4, z: 3 }, false, false, false)
    }

    #[test]
    fn mip_chain_of_a_2d_array() {
        // 10 x 6 texels, 4 x 4 blocks of 8 bytes: 3 x 2 blocks, then 2 x 1 (5 x 3), 1 x 1 (2 x 1), 1 x 1.
        let l = BlockLayout::new(bc1(), false, [10, 6, 1], 4, 2);
        assert_eq!([l.mip_blocks(0), l.mip_blocks(1), l.mip_blocks(2)], [[3, 2, 1], [2, 1, 1], [1, 1, 1]]);
        assert_eq!(l.mip_extent(2), [2, 1, 1]);
        // Two layers of 6 blocks, two of 2, two of 1, two of 1.
        assert_eq!(l.total_bytes(), (12 + 4 + 2 + 2) * 8);
        assert_eq!(l.block_offset(0, 0, [0, 0, 0]), 0);
        assert_eq!(l.block_offset(0, 0, [2, 1, 0]), 5 * 8);
        assert_eq!(l.block_offset(0, 1, [0, 0, 0]), 6 * 8);
        assert_eq!(l.block_offset(1, 0, [0, 0, 0]), 12 * 8);
        assert_eq!(l.block_offset(1, 1, [1, 0, 0]), (12 + 2 + 1) * 8);
    }

    #[test]
    fn a_3d_astc_image_has_block_layers() {
        // 9 x 5 x 7 texels in 4 x 4 x 3 blocks: 3 x 2 x 3.
        let l = BlockLayout::new(astc_3d(), true, [9, 5, 7], 2, 1);
        assert_eq!(l.mip_blocks(0), [3, 2, 3]);
        assert_eq!(l.mip_extent(1), [4, 2, 3]);
        assert_eq!(l.mip_blocks(1), [1, 1, 1]);
        assert_eq!(l.total_bytes(), (18 + 1) * 16);
        assert_eq!(l.block_offset(0, 0, [1, 1, 2]), ((2 * 2 + 1) * 3 + 1) * 16);
        // A 2D image of the format has one block layer.
        let flat = BlockLayout::new(astc_3d(), false, [9, 5, 1], 1, 3);
        assert_eq!(flat.mip_blocks(0), [3, 2, 1]);
        assert_eq!(flat.total_bytes(), 3 * 6 * 16);
    }

    #[test]
    fn regions_from_texels() {
        let l = BlockLayout::new(bc1(), false, [10, 6, 1], 1, 2);
        let r = l.region(0, 1, 1, [4, 4, 0], [6, 2, 1]);
        assert_eq!((r.layer, r.layers, r.origin, r.count), (1, 1, [1, 1, 0], [2, 1, 1]));
        // The region reaches the edge of the level: the texels are cropped there.
        assert_eq!(l.texel_extent(&r), [6, 2, 1]);
        let whole = l.region(0, 0, 2, [0, 0, 0], [10, 6, 1]);
        assert_eq!(l.texel_extent(&whole), [10, 6, 2]);
        assert_eq!(l.slices(&whole), 2);
        let l3 = BlockLayout::new(astc_3d(), true, [9, 5, 7], 1, 1);
        let r3 = l3.region(0, 0, 1, [4, 0, 3], [5, 5, 4]);
        assert_eq!((r3.origin, r3.count), ([1, 0, 1], [2, 2, 2]));
        assert_eq!(l3.texel_extent(&r3), [5, 5, 4]);
    }

    #[test]
    fn rows_of_a_full_width_region_are_one_run() {
        let l = BlockLayout::new(bc1(), false, [16, 8, 1], 1, 1);
        let r = l.region(0, 0, 1, [0, 0, 0], [16, 8, 1]);
        let mut runs = Vec::new();
        l.runs(&r, &l.tight(&r), |s, b, n| runs.push((s, b, n)));
        assert_eq!(runs, [(0, 0, 8 * 8)]);
        // A buffer with padded rows splits them.
        let g = l.buffer_geometry(64, 20, 8);
        assert_eq!((g.row_pitch, g.slice_pitch), (5 * 8, 5 * 8 * 2));
        let mut runs = Vec::new();
        l.runs(&r, &g, |s, b, n| runs.push((s, b, n)));
        assert_eq!(runs, [(0, 64, 32), (32, 104, 32)]);
        // A narrower region splits them in the shadow too.
        let r = l.region(0, 0, 1, [4, 0, 0], [8, 8, 1]);
        let mut runs = Vec::new();
        l.runs(&r, &l.tight(&r), |s, b, n| runs.push((s, b, n)));
        assert_eq!(runs, [(8, 0, 16), (40, 16, 16)]);
    }

    #[test]
    fn store_and_load_round_trip_through_padded_buffers() {
        let l = BlockLayout::new(bc1(), false, [8, 8, 1], 1, 2);
        let store = BlockStore::new(BlockLayout::new(bc1(), false, [8, 8, 1], 1, 2), TextureFormat::Rgba8Unorm);
        let r = l.region(0, 1, 1, [4, 0, 0], [4, 8, 1]);
        // Two blocks (one column), rows 24 bytes apart in the buffer, which starts at byte 100.
        let g = Geometry { offset: 100 + 8, row_pitch: 24, slice_pitch: 48 };
        let mut buf = vec![0u8; 8 + 24 + 8];
        buf[8..16].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        buf[32..40].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        store.store(&r, &g, 100, &buf);
        assert_eq!(store.read_tight(&r), (1..=16).collect::<Vec<u8>>());
        let mut back = vec![0u8; buf.len()];
        store.load(&r, &g, 100, &mut back);
        assert_eq!(back, buf);
        // The other layer and column are untouched.
        let other = l.region(0, 0, 1, [0, 0, 0], [8, 8, 1]);
        assert!(store.read_tight(&other).iter().all(|&b| b == 0));
        assert_eq!(l.span(&r, &g), 24 + 8);
    }

    #[test]
    fn halves_round_to_nearest_even() {
        assert_eq!(f16_bits(0.0), 0);
        assert_eq!(f16_bits(-0.0), 0x8000);
        assert_eq!(f16_bits(1.0), 0x3C00);
        assert_eq!(f16_bits(-2.0), 0xC000);
        assert_eq!(f16_bits(65504.0), 0x7BFF);
        assert_eq!(f16_bits(65520.0), 0x7C00);
        assert_eq!(f16_bits(1e9), 0x7C00);
        assert_eq!(f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f16_bits(f32::NAN) & 0x7C00, 0x7C00);
        assert_ne!(f16_bits(f32::NAN) & 0x3FF, 0);
        // The smallest subnormal half and half of it (ties to even: zero).
        assert_eq!(f16_bits(5.960_464_5e-8), 1);
        assert_eq!(f16_bits(2.980_232_2e-8), 0);
        assert_eq!(f16_bits(1e-10), 0);
        // 1 + 2^-11 is halfway between two halves: the even one is 1.
        assert_eq!(f16_bits(1.0 + 1.0 / 2048.0), 0x3C00);
        assert_eq!(f16_bits(1.0 + 3.0 / 2048.0), 0x3C02);
        // Every half converts back to itself.
        for bits in (0u16..0x7C00).step_by(7) {
            let e = ((bits >> 10) & 31) as i32;
            let m = (bits & 0x3FF) as f32;
            let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
            assert_eq!(f16_bits(v), bits, "{bits:#x}");
            assert_eq!(f16_bits(-v), bits | 0x8000, "{bits:#x}");
        }
    }

    #[test]
    fn decoded_texels_have_the_texture_formats_layout() {
        // A BC1 block whose four colours are all one: an opaque grey, 4 x 4 texels of 4 bytes.
        let mut block = [0u8; 8];
        block[0..2].copy_from_slice(&0x8410u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x8410u16.to_le_bytes());
        let t = decode_texels(&bc1(), TextureFormat::Rgba8Unorm, &block, 4, 4, 1);
        assert_eq!(t.len(), 4 * 4 * 4);
        assert_eq!(t[3], 255);
        // BC4 is one half float a texel, BC5 two, BC6H four.
        let bc4 = Format::new(Codec::Bc4, false, false, false);
        assert_eq!(decode_texels(&bc4, TextureFormat::R16Float, &[0; 8], 4, 4, 1).len(), 16 * 2);
        let bc5 = Format::new(Codec::Bc5, false, false, false);
        assert_eq!(decode_texels(&bc5, TextureFormat::Rg16Float, &[0; 16], 4, 4, 1).len(), 16 * 4);
        let bc6 = Format::new(Codec::Bc6h, false, false, false);
        assert_eq!(decode_texels(&bc6, TextureFormat::Rgba16Float, &[0; 16], 4, 4, 1).len(), 16 * 8);
        // A block cropped at the edge of the level gives only its texels.
        assert_eq!(decode_texels(&bc1(), TextureFormat::Rgba8Unorm, &block, 3, 2, 1).len(), 3 * 2 * 4);
        // BC4: a block of all-zero endpoints and indices decodes to zero (alpha 1 is not part of the texture).
        assert!(decode_texels(&bc4, TextureFormat::R16Float, &[0; 8], 4, 4, 1).iter().all(|&b| b == 0));
        // An ASTC LDR UNORM block decodes at 16 bits or at 8: a void-extent block of half-transparent grey (0x8000).
        let astc = Format::new(Codec::Astc { x: 4, y: 4, z: 1 }, false, false, false);
        let mut void = [0u8; 16];
        void[..8].copy_from_slice(&[0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        for (i, c) in [0x8000u16, 0x8000, 0x8000, 0x8000].iter().enumerate() {
            void[8 + 2 * i..10 + 2 * i].copy_from_slice(&c.to_le_bytes());
        }
        let wide = decode_texels(&astc, TextureFormat::Rgba16Float, &void, 4, 4, 1);
        assert_eq!(wide.len(), 16 * 8);
        // 0x8000 / 65535 is a half that rounds to 0.5.
        assert_eq!(&wide[..8], &[0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x38]);
        let narrow = decode_texels(&astc, TextureFormat::Rgba8Unorm, &void, 4, 4, 1);
        assert_eq!(&narrow[..4], &[128, 128, 128, 128]);
    }
}
