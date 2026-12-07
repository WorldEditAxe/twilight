//! `vkCmdConvertCooperativeVectorMatrixNV` (see [`crate::coopvec`]): the matrices are converted on the host, from the bytes the commands before
//! this one left, into the destination as a buffer update.

use super::*;
use crate::coopvec::{convert, Conversion};

impl Exec<'_> {
    /// Converts each matrix of `conversions`, in order.
    pub(super) fn convert_cooperative_vector_matrices(&mut self, conversions: &[Conversion]) {
        for c in conversions {
            let Some(need) = c.to.size().map(|n| n as u64) else { continue };
            if need == 0 || need > c.dst_size {
                continue;
            }
            let (Some((src, src_offset)), Some((dst, dst_offset))) = (self.resolve_range(c.src_address, c.src_size), self.resolve_range(c.dst_address, need)) else { continue };
            let bytes = self.buffer_contents(&src, src_offset, c.src_size);
            let Some(out) = convert(&bytes, &c.from, &c.to) else {
                diag("vkCmdConvertCooperativeVectorMatrixNV: a component type is not one a matrix may hold");
                continue;
            };
            self.write_bytes(&dst, dst_offset, &out);
        }
    }
}
