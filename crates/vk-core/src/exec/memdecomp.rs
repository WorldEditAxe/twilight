//! `vkCmdDecompressMemoryEXT` and `vkCmdDecompressMemoryIndirectCountEXT` (see [`crate::decompress`]).
//!
//! The pages are decoded on the host: the compressed bytes of a region are read as the commands before this one left them,
//! decoded, and the result is put in the destination as a buffer update.

use super::*;
use crate::decompress::{decode_page, PAGE_BYTES};

impl Exec<'_> {
    /// Decompresses each region of `regions`, in order.
    pub(super) fn decompress_memory(&mut self, regions: &[VkDecompressMemoryRegionEXT]) {
        for r in regions {
            if r.compressedSize == 0 || r.decompressedSize == 0 {
                continue;
            }
            let (Some((src, src_offset)), Some((dst, dst_offset))) = (self.resolve_range(r.srcAddress, r.compressedSize), self.resolve_range(r.dstAddress, r.decompressedSize)) else { continue };
            let page = self.buffer_contents(&src, src_offset, r.compressedSize);
            // (A page holds at most one tile of the stream: a larger output is not a page's.)
            let mut out = vec![0u8; r.decompressedSize.min(PAGE_BYTES as u64) as usize];
            if let Err(e) = decode_page(&page, &mut out) {
                diag(&format!("vkCmdDecompressMemoryEXT: the page is not valid GDeflate data ({e:?})"));
            }
            self.write_bytes(&dst, dst_offset, &out);
        }
    }

    /// `vkCmdDecompressMemoryIndirectCountEXT`: the regions the records of the table say.
    pub(super) fn decompress_memory_indirect(&mut self, table: &Arc<Buffer>, offset: u64, stride: u64, count_buffer: &Arc<Buffer>, count_offset: u64, max_count: u32) {
        const RECORD: u64 = std::mem::size_of::<VkDecompressMemoryRegionEXT>() as u64;
        let count = u32::from_le_bytes(self.buffer_contents(count_buffer, count_offset, 4).try_into().unwrap_or([0; 4])).min(max_count);
        let regions: Vec<VkDecompressMemoryRegionEXT> = self
            .indirect_records(table, offset, stride, count, RECORD)
            .iter()
            .map(|rec| {
                let word = |at: usize| u64::from_le_bytes(rec[at..at + 8].try_into().unwrap());
                VkDecompressMemoryRegionEXT { srcAddress: word(0), dstAddress: word(8), compressedSize: word(16), decompressedSize: word(24) }
            })
            .collect();
        self.decompress_memory(&regions);
    }

    /// Puts `data` at byte `offset` of `buf`: the words that it covers only in part keep their other bytes.
    pub(super) fn write_bytes(&mut self, buf: &Arc<Buffer>, offset: u64, data: &[u8]) {
        let Some(gpu) = buf.gpu() else { return };
        if data.is_empty() {
            return;
        }
        let end = offset + data.len() as u64;
        let (start, padded_end) = (offset & !3, align_up(end, 4));
        if (start, padded_end) == (offset, end) {
            self.stream.upload_buffer(gpu, offset, data);
        } else {
            let mut words = self.buffer_contents(buf, start, padded_end - start);
            let at = (offset - start) as usize;
            words[at..at + data.len()].copy_from_slice(data);
            self.stream.upload_buffer(gpu, start, &words);
        }
        buf.mark_range_written(offset, data.len() as u64);
    }
}
