//! `vkCmdCopyTensorARM` (see [`crate::tensor`]): the elements move on the host, from the bytes the commands before this one left, as a
//! buffer update of the destination.

use super::*;
use crate::tensor::Tensor;

impl Exec<'_> {
    /// Copies each region of `regions` (source offset, destination offset, extent), in order.
    pub(super) fn copy_tensor(&mut self, src: &Arc<Tensor>, dst: &Arc<Tensor>, regions: &[(Vec<u64>, Vec<u64>, Vec<u64>)]) {
        let (sb, db) = (src.buffer().clone(), dst.buffer().clone());
        for (src_offset, dst_offset, extent) in regions {
            let runs = src.shape.copy_runs(&dst.shape, src_offset, dst_offset, extent);
            let Some(first) = runs.first() else { continue };
            // The bytes the runs read and write, as one range of each tensor.
            let (s_lo, s_hi) = runs.iter().fold((first.0, first.0 + first.2), |(lo, hi), r| (lo.min(r.0), hi.max(r.0 + r.2)));
            let (d_lo, d_hi) = runs.iter().fold((first.1, first.1 + first.2), |(lo, hi), r| (lo.min(r.1), hi.max(r.1 + r.2)));
            let from = self.buffer_contents(&sb, s_lo, s_hi - s_lo);
            // (The bytes between the runs keep what they hold: a copy within one tensor reads before it writes.)
            let mut to = self.buffer_contents(&db, d_lo, d_hi - d_lo);
            for &(s, d, n) in &runs {
                to[(d - d_lo) as usize..(d - d_lo + n) as usize].copy_from_slice(&from[(s - s_lo) as usize..(s - s_lo + n) as usize]);
            }
            self.write_bytes(&db, d_lo, &to);
        }
    }

    /// A tensor that aliases an image takes the bytes the image's packed buffer holds (before a command reads them); one the command
    /// writes (`writable`) gives them back after it ([`Exec::flush_image_mirrors`]).
    pub(super) fn sync_tensor_link(&mut self, tensor: &Arc<Tensor>, writable: bool) {
        let Some(backing) = tensor.image_backing() else { return };
        let size = tensor.buffer().gpu_size().min(backing.gpu_size());
        self.stream.end_pass();
        self.copy_buffer(&backing, tensor.buffer(), &[VkBufferCopy { srcOffset: 0, dstOffset: 0, size }]);
        if writable && !self.tensor_pending.iter().any(|t| Arc::ptr_eq(t, tensor)) {
            self.tensor_pending.push(tensor.clone());
        }
    }

    /// A buffer bound over the memory of a tensor holds the tensor's bytes (the CTS fills and reads a tensor through one): the tensors
    /// bound to the same device-local memory as `buffer` give the bytes `[offset, offset + size)` of it to the buffer (`from_tensor`,
    /// before a command reads them) or take them from it (after a command wrote them). Host-visible memory shares its bytes already.
    pub(super) fn alias_tensors(&mut self, buffer: &Arc<Buffer>, offset: u64, size: u64, from_tensor: bool) {
        let Some(b) = buffer.binding() else { return };
        if b.memory.is_host_visible() {
            return;
        }
        let size = if size == VK_WHOLE_SIZE { buffer.size.saturating_sub(offset) } else { size };
        for tensor in b.memory.tensors() {
            let Some(tb) = tensor.buffer().binding() else { continue };
            if Arc::ptr_eq(tensor.buffer(), buffer) {
                continue;
            }
            let (lo, hi) = ((b.offset + offset).max(tb.offset), (b.offset + offset + size).min(tb.offset + tensor.shape.size));
            if lo >= hi {
                continue;
            }
            let (at_buffer, at_tensor) = (lo - b.offset, lo - tb.offset);
            let len = align_up(hi - lo, 4).min(buffer.gpu_size().saturating_sub(at_buffer)).min(tensor.buffer().gpu_size().saturating_sub(at_tensor)) & !3;
            if len == 0 {
                continue;
            }
            let (from, to, src_offset, dst_offset) = if from_tensor { (tensor.buffer().clone(), buffer.clone(), at_tensor, at_buffer) } else { (buffer.clone(), tensor.buffer().clone(), at_buffer, at_tensor) };
            self.copy_buffer(&from, &to, &[VkBufferCopy { srcOffset: src_offset, dstOffset: dst_offset, size: len }]);
        }
    }
}
