//! Compressed texture image readback: `glGetCompressedTexImage`, `glGetnCompressedTexImage`,
//! `glGetCompressedTextureImage`, `glGetCompressedTextureSubImage` (port of `src/gl/textures/get-compressed.ts`),
//! and the decoding of compressed texels for `glGetTexImage` ([`Context::plan_compressed_region`]).
//!
//! Natively compressed textures are read as blocks in the `ReadStep` model of `readback.rs`: the copy into a
//! scratch buffer (rows padded to 256 bytes) is recorded, the read is a step, and its conversion scatters the block
//! rows into the destination: client memory (blocking, or deferred for [`PixelDst::Deferred`]) or the pixel pack
//! buffer. Into a pack buffer the blocks are copied on the GPU without any readback (`blocks.rs`); only
//! destinations that buffer copies cannot address are read back. Emulated formats return the blocks kept on the CPU
//! ([`Texture::compressed_shadow`]; images never written read as zero blocks), no GPU read at all.

mod blocks;

use gpu::{Extent3d, Origin3d, ReadSource, TextureId};

use self::blocks::BlockCopy;
use super::object::Texture;
use super::{cube_face_index, is_cube_face, is_multisample_target, PixelDst, TexRef};
use crate::enums::*;
use crate::formats::{
    decode_compressed_cpu, decode_emulated_blocks, decoded_format_info, emulated_plain_info, is_astc, is_etc, CompressedInfo, FormatInfo,
};
use crate::readback::{ClientMem, OutMem, ReadStep, StepFn};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// What a compressed readback covers.
#[derive(Clone, Copy, Debug)]
enum Area {
    /// The whole image of the level (`z`: the first layer / face, `layers`: how many).
    Whole,
    /// A box of it (`glGetCompressedTextureSubImage`).
    Sub { x: i32, y: i32, z: i32, w: i32, h: i32, d: i32 },
}

/// The client memory layout of a compressed pack (GL 4.6 8.4.2 / 8.11: with `GL_PACK_COMPRESSED_BLOCK_*` set the row
/// length, image height and skips select whole blocks of a larger client image; each parameter pair applies on its
/// own, as in Mesa): `rows` are `(offset, length)` of each block row written, image after image; `end` the bytes
/// touched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackLayout {
    pub rows: Vec<(usize, usize)>,
    pub end: usize,
}

/// Dimensionality of a compressed readback's client image: 3 for layered targets (whole cube maps included).
fn pack_dims(tex_target: GLenum, call_target: GLenum) -> u32 {
    if is_cube_face(call_target) {
        return 2;
    }
    match tex_target {
        GL_TEXTURE_1D => 1,
        GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_CUBE_MAP => 3,
        _ => 2,
    }
}

/// Everything a compressed readback needs, copied out under the share lock.
struct Plan {
    gpu: TextureId,
    info: FormatInfo,
    /// GPU mip level and layer / slice of the first image, block-aligned origin and block counts.
    mip: u32,
    layer0: u32,
    x: u32,
    y: u32,
    bw: u32,
    bh: u32,
    layers: u32,
    layout: PackLayout,
    /// The blocks of an emulated format, tightly packed (assembled from the kept blocks).
    packed: Option<Vec<u8>>,
}

impl Context {
    /// The client layout of a compressed pack of `w` x `h` x `d` texels under the pack state (`dims`: image
    /// dimensionality of the command).
    pub(crate) fn compressed_pack_layout(&self, c: &CompressedInfo, w: u32, h: u32, d: u32, dims: u32) -> PackLayout {
        let st = &self.state.pack;
        let [cbw, cbh, cbd, cbs] = st.compressed_block.map(|v| v.max(0) as usize);
        let (nbw, nbh) = (w.div_ceil(c.block_width) as usize, h.div_ceil(c.block_height) as usize);
        let copy_row = nbw * c.block_bytes as usize;
        let (mut row_stride, mut rows_per_slice, mut skip) = (copy_row, nbh, 0usize);
        if cbw != 0 && cbs != 0 {
            if st.row_length != 0 {
                row_stride = cbs * (st.row_length as usize).div_ceil(cbw);
            }
            skip += (st.skip_pixels.max(0) as usize * cbs) / cbw;
        }
        if dims > 1 && cbh != 0 && cbs != 0 {
            skip += (st.skip_rows.max(0) as usize * row_stride) / cbh;
            if st.image_height != 0 {
                rows_per_slice = (st.image_height as usize).div_ceil(cbh);
            }
        }
        if dims > 2 && cbd != 0 && cbs != 0 {
            skip += (st.skip_images.max(0) as usize * row_stride * rows_per_slice) / cbd;
        }
        let mut rows = Vec::with_capacity(nbh * d as usize);
        for l in 0..d as usize {
            for r in 0..nbh {
                rows.push((skip + (l * rows_per_slice + r) * row_stride, copy_row));
            }
        }
        let end = rows.last().map_or(0, |(o, n)| o + n);
        PackLayout { rows, end }
    }

    /// `glGetCompressedTexImage` / `glGetnCompressedTexImage` (`buf_size`): the whole image of `level` of the texture
    /// bound to `target`. Returns the bytes of client memory involved (`dst` `None`: validate only).
    pub fn get_compressed_tex_image(&mut self, target: GLenum, level: i32, buf_size: Option<i32>, dst: Option<PixelDst<'_>>) -> GlResult<usize> {
        let cmd = if buf_size.is_some() { "glGetnCompressedTexImage" } else { "glGetCompressedTexImage" };
        self.get_compressed_impl(cmd, TexRef::Bound(target), target, level, Area::Whole, buf_size, dst)
    }

    /// `glGetCompressedTextureImage`.
    pub fn get_compressed_texture_image(&mut self, texture: u32, level: i32, buf_size: Option<i32>, dst: Option<PixelDst<'_>>) -> GlResult<usize> {
        self.get_compressed_impl("glGetCompressedTextureImage", TexRef::Named(texture), 0, level, Area::Whole, buf_size, dst)
    }

    /// `glGetCompressedTextureSubImage`.
    #[allow(clippy::too_many_arguments)]
    pub fn get_compressed_texture_sub_image(
        &mut self,
        texture: u32,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        buf_size: Option<i32>,
        dst: Option<PixelDst<'_>>,
    ) -> GlResult<usize> {
        let area = Area::Sub { x, y, z, w, h, d };
        self.get_compressed_impl("glGetCompressedTextureSubImage", TexRef::Named(texture), 0, level, area, buf_size, dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_compressed_impl(&mut self, cmd: &'static str, r: TexRef, target: GLenum, level: i32, area: Area, buf_size: Option<i32>, dst: Option<PixelDst<'_>>) -> GlResult<usize> {
        let has_pack = self.has_pack_buffer();
        let Some(plan) = self.with_texture(r, cmd, |ctx, tex| ctx.plan_get_compressed(cmd, tex, target, level, area, buf_size, has_pack))? else {
            return Ok(0);
        };
        let end = plan.layout.end;
        let Some(dst) = dst else { return Ok(end) };
        if matches!(dst, PixelDst::None) {
            return Ok(end);
        }
        // The pack buffer's checks come before the readback.
        let target_buf = match &dst {
            PixelDst::Offset(off) => match self.pixel_pack_target(*off, end as u64, cmd)? {
                Some(t) => Some(t),
                None => return Err(GlError::invalid_operation(format!("{cmd}: no destination"))),
            },
            _ => None,
        };
        let c = plan.info.compressed.expect("compressed");
        let row_bytes = plan.bw as usize * c.block_bytes as usize;
        match dst {
            PixelDst::Client(out) => {
                let out = OutMem::Client(ClientMem::from_slice(out));
                match &plan.packed {
                    Some(p) => scatter_rows(&out, &plan.layout, row_bytes, p),
                    None => {
                        let steps = vec![self.block_step(&plan, Sink::Mem(out))];
                        self.run_read_steps(steps, cmd, false)?;
                    }
                }
            }
            PixelDst::Deferred(mem) => {
                let out = OutMem::Client(mem);
                match &plan.packed {
                    Some(p) => scatter_rows(&out, &plan.layout, row_bytes, p),
                    None => {
                        let steps = vec![self.block_step(&plan, Sink::Mem(out))];
                        self.run_read_steps(steps, cmd, true)?;
                    }
                }
            }
            PixelDst::Offset(off) => {
                let t = target_buf.expect("checked above");
                if let Some(p) = &plan.packed {
                    // The CPU blocks of an emulated format: written in stream order, no GPU involved.
                    for (i, &(o, n)) in plan.layout.rows.iter().enumerate() {
                        self.write_buffer_bytes(t.name, off + o as u64, &p[i * row_bytes..i * row_bytes + n]);
                    }
                } else if self.copy_blocks_to_pack(&plan, &t) {
                    self.buffer_written_by_gpu(t.name);
                } else {
                    // Rows at offsets that buffer copies cannot address: read the blocks and write them.
                    let steps = vec![self.block_step(&plan, Sink::Pack { name: t.name, off })];
                    self.run_read_steps(steps, cmd, true)?;
                }
            }
            PixelDst::None => {}
        }
        Ok(end)
    }

    /// The step that reads the planned blocks of a natively compressed texture (the copy into its scratch buffer
    /// is recorded now) and writes the block rows to `sink`.
    fn block_step(&mut self, plan: &Plan, sink: Sink) -> ReadStep {
        let c = plan.info.compressed.expect("compressed");
        let size = Extent3d { width: plan.bw * c.block_width, height: plan.bh * c.block_height, depth_or_array_layers: plan.layers };
        let (src, copy) = self.record_block_copy(plan.gpu, plan.mip, Origin3d { x: plan.x, y: plan.y, z: plan.layer0 }, size, &c);
        let (layout, row_bytes) = (plan.layout.clone(), copy.row_bytes);
        let apply: StepFn = Box::new(move |ctx, data| {
            let (_, d) = data.into_iter().next().ok_or_else(|| GlError::out_of_memory("missing readback data"))?;
            let packed = copy.tight(&d);
            match sink {
                Sink::Mem(out) => scatter_rows(&out, &layout, row_bytes, &packed),
                Sink::Pack { name, off } => {
                    for (i, &(o, n)) in layout.rows.iter().enumerate() {
                        ctx.write_buffer_bytes(name, off + o as u64, &packed[i * row_bytes..i * row_bytes + n]);
                    }
                }
            }
            Ok(())
        });
        ReadStep { srcs: vec![src], staged: Vec::new(), apply }
    }

    /// The checks of a compressed readback and the information it needs from the texture (`None`: nothing to read).
    #[allow(clippy::too_many_arguments)]
    fn plan_get_compressed(&mut self, cmd: &str, tex: &mut Texture, target: GLenum, level: i32, area: Area, buf_size: Option<i32>, has_pack: bool) -> GlResult<Option<Plan>> {
        let dsa = target == 0;
        let tt = tex.target;
        let sub = matches!(area, Area::Sub { .. });
        if sub {
            if tt == GL_TEXTURE_BUFFER || is_multisample_target(tt) {
                return Err(GlError::invalid_operation(format!("{cmd}: buffer and multisample textures have no images to read")));
            }
            if level < 0 || level as u32 > self.max_level_index(tt) {
                return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
            }
        }
        if level >= 0 {
            self.restore_orphan_level(tex, level as u32);
        }
        let li = if level >= 0 { tex.level_info(level as u32).copied() } else { None };
        let comp = tex.gpu.zip(tex.format.filter(|i| i.compressed.is_some()));
        self.alias_sync(tex);
        if !sub && comp.is_none() {
            return Err(GlError::invalid_operation(format!("{cmd}: not a compressed texture")));
        }
        let Some(li) = li else {
            return Err(GlError::invalid_value(format!("{cmd}: level {level} is not defined")));
        };
        let level_u = level as u32;
        let face_call = !dsa && is_cube_face(target);
        let (x, y, z, w, h, d) = match area {
            Area::Whole => {
                // GL 4.6 8.11.4: GetCompressedTextureImage of a cube map that is not cube complete.
                if dsa && !super::get::cube_level_complete(tex, level_u) {
                    return Err(GlError::invalid_operation(format!("{cmd}: the cube map is not cube complete")));
                }
                let layers = if face_call {
                    1
                } else {
                    match tt {
                        GL_TEXTURE_3D => (tex.depth >> level_u).max(1),
                        GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => tex.depth,
                        GL_TEXTURE_CUBE_MAP if dsa => 6,
                        _ => 1,
                    }
                };
                (0, 0, if face_call { cube_face_index(target) } else { 0 }, li.width, li.height, layers)
            }
            Area::Sub { x, y, z, w, h, d } => {
                if x < 0 || y < 0 || z < 0 || w < 0 || h < 0 || d < 0 {
                    return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
                }
                if tt == GL_TEXTURE_1D && (y != 0 || h != 1) {
                    return Err(GlError::invalid_value(format!("{cmd}: 1D textures need yoffset 0 and height 1")));
                }
                if matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE) && (z != 0 || d != 1) {
                    return Err(GlError::invalid_value(format!("{cmd}: this target needs zoffset 0 and depth 1")));
                }
                let lh = if tt == GL_TEXTURE_1D { 1 } else { li.height };
                let ld = match tt {
                    GL_TEXTURE_3D => (tex.depth >> level_u).max(1),
                    GL_TEXTURE_CUBE_MAP => 6,
                    GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => tex.depth,
                    _ => 1,
                };
                let (x, y, z, w, h, d) = (x as u32, y as u32, z as u32, w as u32, h as u32, d as u32);
                if x + w > li.width || y + h > lh || z + d > ld {
                    return Err(GlError::invalid_value(format!("{cmd}: region exceeds the image")));
                }
                if !super::get::cube_level_complete(tex, level_u) {
                    return Err(GlError::invalid_operation(format!("{cmd}: the cube map is not cube complete")));
                }
                (x, y, z, w, h, d)
            }
        };
        let Some((gpu, info)) = comp else {
            return Err(GlError::invalid_operation(format!("{cmd}: not a compressed texture")));
        };
        let c = info.compressed.expect("filtered");
        let (lw, lh) = ((tex.width >> level_u).max(1), (tex.height >> level_u).max(1));
        if x % c.block_width != 0 || y % c.block_height != 0 || (w % c.block_width != 0 && x + w != lw) || (h % c.block_height != 0 && y + h != lh) {
            return Err(GlError::invalid_operation(format!("{cmd}: region is not block aligned")));
        }
        let (bw, bh) = (w.div_ceil(c.block_width), h.div_ceil(c.block_height));
        let layout = self.compressed_pack_layout(&c, w, h, d, pack_dims(tt, target));
        if let Some(n) = buf_size {
            if !has_pack && layout.end as i64 > i64::from(n) {
                return Err(GlError::invalid_operation(format!("{cmd}: bufSize is too small")));
            }
        }
        if bw == 0 || bh == 0 || d == 0 {
            return Ok(None);
        }
        let row_bytes = bw as usize * c.block_bytes as usize;
        let packed = if c.emulated {
            // Blocks kept on the CPU (the GPU texture holds decoded texels).
            let lbw = lw.div_ceil(c.block_width) as usize;
            let mut packed = vec![0u8; row_bytes * bh as usize * d as usize];
            for l in 0..d {
                let Some(img) = tex.compressed_shadow.get(&(level_u, z + l)) else { continue };
                for r in 0..bh as usize {
                    let so = ((y / c.block_height) as usize + r) * lbw * c.block_bytes as usize + (x / c.block_width) as usize * c.block_bytes as usize;
                    if let Some(s) = img.get(so..so + row_bytes) {
                        let o = (l as usize * bh as usize + r) * row_bytes;
                        packed[o..o + row_bytes].copy_from_slice(s);
                    }
                }
            }
            Some(packed)
        } else {
            None
        };
        let layer0 = if tt == GL_TEXTURE_3D { z } else { tex.gpu_layer(z) };
        Ok(Some(Plan { gpu, info, mip: tex.gpu_level(level_u), layer0, x, y, bw, bh, layers: d, layout, packed }))
    }

    /// Plans the read of the blocks covering the region `(x, y, w, h)` of layer `layer` of GPU level `mip` of a
    /// natively compressed texture for `glGetTexImage` (GL returns compressed images uncompressed through it): the
    /// copy into a scratch buffer is recorded now; the returned source is the readback of the step, whose data
    /// [`CompressedRegion::decode`] turns into texel rows. `level_size` is the size of the GL level. Emulated
    /// formats hold plain texels on the GPU and are read as such ([`readback_info`]).
    ///
    /// Errors: `GL_INVALID_OPERATION` when the format cannot be decoded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_compressed_region(&mut self, cmd: &str, gpu: TextureId, info: &FormatInfo, mip: u32, layer: u32, (x, y, w, h): (u32, u32, u32, u32), (lw, lh): (u32, u32)) -> GlResult<(ReadSource, CompressedRegion)> {
        let unsupported = || GlError::invalid_operation(format!("{cmd}: reading this compressed format is not supported"));
        let c = info.compressed.ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a compressed format")))?;
        let (decoder, plain) = if let Some(dec) = decoded_format_info(info) {
            (Decoder::Cpu, dec)
        } else if is_etc(info) || is_astc(info) {
            // The device decodes these in hardware: the CPU decoders of the emulation give the plain texels.
            let emu = crate::formats::format_info(info.internal, gpu::Features::empty()).filter(|e| e.compressed.is_some_and(|c| c.emulated)).ok_or_else(unsupported)?;
            (Decoder::Emulated(emu), emulated_plain_info(&emu))
        } else {
            return Err(unsupported());
        };
        // Legacy compressed formats (LATC, 3DC): the stored channels are the base format's components.
        let plain = if info.legacy.is_some() { FormatInfo { base: info.base, legacy: info.legacy, ..plain } } else { plain };
        let (bx0, by0) = (x / c.block_width, y / c.block_height);
        let (bx1, by1) = ((x + w).div_ceil(c.block_width), (y + h).div_ceil(c.block_height));
        let (bw, bh) = (bx1.min(lw.div_ceil(c.block_width)) - bx0, by1.min(lh.div_ceil(c.block_height)) - by0);
        let size = Extent3d { width: bw * c.block_width, height: bh * c.block_height, depth_or_array_layers: 1 };
        let origin = Origin3d { x: bx0 * c.block_width, y: by0 * c.block_height, z: layer };
        let (src, copy) = self.record_block_copy(gpu, mip, origin, size, &c);
        let bytes_per_row = (bw * c.block_width) as usize * plain.bytes_per_texel as usize;
        let skip = (y - by0 * c.block_height) as usize * bytes_per_row + (x - bx0 * c.block_width) as usize * plain.bytes_per_texel as usize;
        Ok((src, CompressedRegion { copy, info: *info, decoder, plain, bw: bw as usize, bh: bh as usize, bytes_per_row, skip }))
    }
}

/// How the blocks of a region become texels.
enum Decoder {
    /// `decode_compressed_cpu` (BC1-3, RGTC, BPTC, FXT1: float32 texels).
    Cpu,
    /// The decoders of the emulation (ETC2, ASTC; the format is the emulated twin of the format).
    Emulated(FormatInfo),
}

/// A planned read of compressed blocks for `glGetTexImage` (see [`Context::plan_compressed_region`]).
pub(super) struct CompressedRegion {
    copy: BlockCopy,
    info: FormatInfo,
    decoder: Decoder,
    plain: FormatInfo,
    bw: usize,
    bh: usize,
    bytes_per_row: usize,
    skip: usize,
}

impl CompressedRegion {
    /// Decodes the readback `data` into texel rows.
    pub fn decode(&self, cmd: &str, data: &[u8]) -> GlResult<DecodedRows> {
        let blocks = self.copy.tight(data);
        let texels = match &self.decoder {
            Decoder::Cpu => {
                let f = decode_compressed_cpu(&self.info, &blocks, self.bw, self.bh).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: reading this compressed format is not supported")))?;
                f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
            }
            Decoder::Emulated(emu) => decode_emulated_blocks(emu, &blocks, self.bw, self.bh, 1),
        };
        Ok(DecodedRows { data: texels, bytes_per_row: self.bytes_per_row, skip: self.skip, info: self.plain })
    }
}

/// Decoded texel rows of a compressed image region (see [`CompressedRegion::decode`]).
pub(super) struct DecodedRows {
    pub data: Vec<u8>,
    /// Bytes per row of `data`.
    pub bytes_per_row: usize,
    /// Offset of the region's first texel in `data`.
    pub skip: usize,
    /// The uncompressed format of the texels.
    pub info: FormatInfo,
}

/// The format `glGetTexImage` converts from for a compressed texture whose GPU texture holds decoded texels
/// (emulated formats); other formats are returned unchanged.
pub(super) fn readback_info(info: &FormatInfo) -> FormatInfo {
    if info.compressed.is_some_and(|c| c.emulated) {
        // (Legacy compressed formats, LATC and 3DC: the stored channels are the base format's components, as natively.)
        let plain = emulated_plain_info(info);
        if info.legacy.is_some() { FormatInfo { base: info.base, legacy: info.legacy, ..plain } } else { plain }
    } else {
        *info
    }
}

/// Where the block rows of a compressed readback go.
enum Sink {
    /// Client memory (or a shared buffer): rows at the pack layout's offsets.
    Mem(OutMem),
    /// The pixel pack buffer `name` at `off`, written in stream order.
    Pack { name: u32, off: u64 },
}

/// Writes the tightly packed block rows `packed` at the offsets of `layout` (what falls outside is dropped).
fn scatter_rows(out: &OutMem, layout: &PackLayout, row_bytes: usize, packed: &[u8]) {
    out.with(layout.end, |o| {
        for (i, &(off, n)) in layout.rows.iter().enumerate() {
            if off < o.len() {
                let m = n.min(o.len() - off);
                o[off..off + m].copy_from_slice(&packed[i * row_bytes..i * row_bytes + m]);
            }
        }
    });
}
