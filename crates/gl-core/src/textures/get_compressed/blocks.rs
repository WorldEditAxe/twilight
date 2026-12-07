//! Block copies of natively compressed textures for the readbacks of `get_compressed.rs`: a copy into a scratch
//! buffer (rows padded to 256 bytes) that a [`ReadStep`](crate::readback::ReadStep) reads, and the pure GPU path
//! into a pixel pack buffer.

use gpu::{BufferCopy, BufferDesc, Command, Extent3d, Origin3d, ReadSource, TextureAspect, TextureCopy, TextureId};

use super::Plan;
use crate::buffers::PackTarget;
use crate::formats::CompressedInfo;
use crate::Context;

/// Whole blocks of a texture region copied into a scratch buffer the read steps own (see
/// [`Context::own_read_buffer`]): the buffer must stay alive until the readback of the step reading it started,
/// so it is never released through `release_after_submit` before the submit inside the read.
pub(super) struct BlockCopy {
    /// Bytes per (padded) row of the scratch buffer.
    pub bpr: usize,
    /// Bytes of the blocks of one row.
    pub row_bytes: usize,
    /// Block rows, image after image.
    pub rows: usize,
}

impl BlockCopy {
    /// The tightly packed block rows of the readback `data`.
    pub fn tight(&self, data: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; self.row_bytes * self.rows];
        for r in 0..self.rows {
            if let Some(s) = data.get(r * self.bpr..r * self.bpr + self.row_bytes) {
                out[r * self.row_bytes..(r + 1) * self.row_bytes].copy_from_slice(s);
            }
        }
        out
    }
}

/// Bytes per row, bytes per padded row and block rows of a copy of `size` texels (whole blocks) of format `c`.
fn geometry(size: Extent3d, c: &CompressedInfo) -> (u64, u64, u64) {
    let (bw, bh) = (u64::from(size.width / c.block_width), u64::from(size.height / c.block_height));
    let row_bytes = bw * u64::from(c.block_bytes);
    (row_bytes, row_bytes.next_multiple_of(256), bh * u64::from(size.depth_or_array_layers))
}

impl Context {
    /// Records the copy of the blocks in `size` (whole blocks) at `origin` into a new scratch buffer and returns
    /// the source of its readback and the layout of its data; the caller builds the step reading it right away.
    pub(super) fn record_block_copy(&mut self, gpu: TextureId, mip: u32, origin: Origin3d, size: Extent3d, c: &CompressedInfo) -> (ReadSource, BlockCopy) {
        let (row_bytes, bpr, rows) = geometry(size, c);
        let total = bpr * rows;
        let buffer = self.adapter.create_buffer(&BufferDesc { label: "Twilight compressed readback", size: total, usage: gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST });
        self.own_read_buffer(buffer);
        self.stream.command(Command::CopyTextureToBuffer {
            src: TextureCopy { texture: gpu, mip_level: mip, origin, aspect: TextureAspect::All },
            dst: BufferCopy { buffer, offset: 0, bytes_per_row: bpr as u32, rows_per_image: (rows / u64::from(size.depth_or_array_layers.max(1))) as u32 },
            size,
        });
        (ReadSource::Buffer { buffer, offset: 0, size: total }, BlockCopy { bpr: bpr as usize, row_bytes: row_bytes as usize, rows: rows as usize })
    }

    /// Records the copy of the planned blocks into the pack buffer `t` without any readback: straight into place
    /// when the rows are consecutive and 256-byte aligned, otherwise through a scratch buffer and one buffer copy
    /// per block row. False (nothing recorded) when a destination offset or row is not a multiple of 4 bytes (the
    /// caller reads back and writes the rows).
    pub(super) fn copy_blocks_to_pack(&mut self, p: &Plan, t: &PackTarget) -> bool {
        let Some(c) = p.info.compressed else { return false };
        let rb = u64::from(p.bw) * u64::from(c.block_bytes);
        let rows = &p.layout.rows;
        let at = |o: usize| t.offset + o as u64;
        if rows.is_empty() || !rb.is_multiple_of(4) || rows.iter().any(|&(o, _)| !at(o).is_multiple_of(4) || at(o) + rb > t.gpu_size) {
            return false;
        }
        let size = Extent3d { width: p.bw * c.block_width, height: p.bh * c.block_height, depth_or_array_layers: p.layers };
        let src = TextureCopy { texture: p.gpu, mip_level: p.mip, origin: Origin3d { x: p.x, y: p.y, z: p.layer0 }, aspect: TextureAspect::All };
        let first = rows[0].0 as u64;
        let consecutive = rows.iter().enumerate().all(|(i, &(o, _))| o as u64 == first + i as u64 * rb);
        if consecutive && rb.is_multiple_of(256) && at(first as usize).is_multiple_of(u64::from(c.block_bytes)) {
            self.stream.command(Command::CopyTextureToBuffer {
                src,
                dst: BufferCopy { buffer: t.gpu, offset: at(first as usize), bytes_per_row: rb as u32, rows_per_image: p.bh },
                size,
            });
            return true;
        }
        let (_, bpr, n) = geometry(size, &c);
        let tmp = self.stream.temp_buffer("Twilight compressed readback", bpr * n, gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST);
        self.stream.command(Command::CopyTextureToBuffer { src, dst: BufferCopy { buffer: tmp, offset: 0, bytes_per_row: bpr as u32, rows_per_image: p.bh }, size });
        for (i, &(o, len)) in rows.iter().enumerate() {
            self.stream.command(Command::CopyBufferToBuffer { src: tmp, src_offset: i as u64 * bpr, dst: t.gpu, dst_offset: at(o), size: len as u64 });
        }
        true
    }
}
