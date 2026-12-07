//! `glCopyImageSubData` with a compressed format decoded on upload (ETC2 / EAC and ASTC without the WebGPU
//! feature, FXT1) and a different format of the same block size: the copy moves the compressed blocks, kept on
//! the CPU for those formats. Blocks written into such a format are decoded again; blocks read from an
//! uncompressed image are read back from the GPU first (this command blocks, like a readback).

use gpu::{Extent3d, Origin3d, ReadSource, TextureAspect};

use super::copy_image::Img;
use crate::{Context, GlError, GlResult};

const CMD: &str = "glCopyImageSubData";

impl Context {
    /// Copies the `(w, h, d)` region at `so` of the source image to `to` of the destination, one side (or both)
    /// holding decoded texels. `levels` are the GL levels, `(tw, th)` the destination region clamped to its image.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_image_emulated(
        &mut self,
        s: &Img,
        t: &Img,
        levels: (u32, u32),
        so: (u32, u32, u32),
        to: (u32, u32, u32),
        (w, h, d): (u32, u32, u32),
        (tw, th): (u32, u32),
    ) -> GlResult<()> {
        let (sc, tc) = (s.info.compressed, t.info.compressed);
        let block_bytes = sc.or(tc).map_or(0, |c| c.block_bytes) as usize;
        let other = if sc.is_some() { &t.info } else { &s.info };
        // (A 16-bit normalized format held in floats has GL's texel size: its texels are converted at the copy's ends.)
        let gl_bytes = |i: &crate::formats::FormatInfo| crate::formats::norm16_held(i).map_or(i.bytes_per_texel, |h| h.n * 2) as usize;
        if !(sc.is_some() && tc.is_some()) && gl_bytes(other) != block_bytes {
            return Err(GlError::invalid_operation(format!("{CMD}: the uncompressed format does not match the block size")));
        }
        let (bw, bh) = match sc {
            Some(c) => (w.div_ceil(c.block_width) as usize, h.div_ceil(c.block_height) as usize),
            None => (w as usize, h as usize),
        };
        let row_bytes = bw * block_bytes;
        let blocks: Vec<u8> = if let Some(c) = sc {
            // Source blocks from the CPU copy (missing images read as zero blocks).
            let lbw = s.lw.div_ceil(c.block_width) as usize;
            let mut out = vec![0u8; row_bytes * bh * d as usize];
            let share = self.share_ref();
            let tables = share.lock();
            if let Some(tex) = tables.textures.get(s.name) {
                for l in 0..d {
                    let Some(img) = tex.compressed_shadow.get(&(levels.0, so.2 + l)) else { continue };
                    for r in 0..bh {
                        let o = ((so.1 / c.block_height) as usize + r) * lbw * block_bytes + (so.0 / c.block_width) as usize * block_bytes;
                        if let Some(src) = img.get(o..o + row_bytes) {
                            let dst = (l as usize * bh + r) * row_bytes;
                            out[dst..dst + row_bytes].copy_from_slice(src);
                        }
                    }
                }
            }
            out
        } else {
            // Uncompressed source: read the texels back (their bytes are the blocks).
            if !s.is_rb {
                let share = self.share_ref();
                let mut tables = share.lock();
                if let Some(tex) = tables.textures.get_mut(s.name) {
                    self.alias_sync(tex);
                }
            }
            let src = ReadSource::Texture {
                texture: s.gpu,
                mip_level: s.mip,
                origin: Origin3d { x: so.0, y: so.1, z: so.2 + s.zoff },
                size: Extent3d { width: bw as u32, height: bh as u32, depth_or_array_layers: d },
                aspect: TextureAspect::All,
                bytes_per_texel: s.info.bytes_per_texel,
            };
            let (rb, data) = self.read_now(&src, CMD)?;
            let bpr = rb.bytes_per_row as usize;
            let mut out = vec![0u8; row_bytes * bh * d as usize];
            let held = crate::formats::norm16_held(&s.info);
            for r in 0..bh * d as usize {
                match held {
                    // (Floats of 16-bit normalized texels: the 16-bit values again.)
                    Some(h) => {
                        let n = row_bytes / 2;
                        for k in 0..n {
                            let at = r * bpr + k * 4;
                            let f = data.get(at..at + 4).map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                            let v = if h.signed { ((f.clamp(-1.0, 1.0) * 32767.0).round() as i16) as u16 } else { (f.clamp(0.0, 1.0) * 65535.0).round() as u16 };
                            out[r * row_bytes + k * 2..r * row_bytes + k * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    None => out[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&data[r * bpr..r * bpr + row_bytes]),
                }
            }
            out
        };
        // (A destination of 16-bit normalized texels held in floats: the floats of the texels.)
        let blocks = match (tc, crate::formats::norm16_held(&t.info)) {
            (None, Some(h)) => blocks
                .chunks_exact(2)
                .flat_map(|c| {
                    let v = u16::from_le_bytes([c[0], c[1]]);
                    let f = if h.signed { (f32::from(v as i16) / 32767.0).max(-1.0) } else { f32::from(v) / 65535.0 };
                    f.to_le_bytes()
                })
                .collect(),
            _ => blocks,
        };
        let block_bytes = match (tc, crate::formats::norm16_held(&t.info)) {
            (None, Some(_)) => block_bytes * 2,
            _ => block_bytes,
        };
        if t.is_rb {
            // A renderbuffer destination: its texels are written straight into the GPU image.
            let size = Extent3d { width: bw as u32, height: bh as u32, depth_or_array_layers: d };
            let row = (bw * block_bytes) as u32;
            let padded = super::upload::pad_rows(&blocks, row, bh as u32 * d);
            self.stream.upload_texture(
                &padded,
                super::upload::padded_row_bytes(row),
                bh as u32,
                gpu::TextureCopy { texture: t.gpu, mip_level: t.mip, origin: Origin3d { x: to.0, y: to.1, z: to.2 + t.zoff }, aspect: TextureAspect::All },
                size,
            );
            return Ok(());
        }
        let share = self.share_ref();
        let mut tables = share.lock();
        let Some(tex) = tables.textures.get_mut(t.name) else { return Ok(()) };
        let origin = Origin3d { x: to.0, y: to.1, z: to.2 };
        if let Some(c) = tc {
            let size = Extent3d {
                width: (bw as u32 * c.block_width).min(tw),
                height: (bh as u32 * c.block_height).min(th),
                depth_or_array_layers: d,
            };
            self.write_compressed(CMD, tex, levels.1, origin, size, &blocks)
        } else {
            // An uncompressed destination: the blocks are its texels.
            let size = Extent3d { width: bw as u32, height: bh as u32, depth_or_array_layers: d };
            self.write_texels(tex, levels.1, origin, size, &blocks, None, CMD)
        }
    }
}
