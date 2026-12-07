//! Indirect draws with a count (`vkCmdDraw[Indexed]IndirectCount`).

use super::*;

/// The most draws one counted draw makes when the count is only known to the GPU (the draws are laid out for the
/// largest count `maxDrawCount` allows).
const MAX_GPU_COUNTED_DRAWS: u32 = 1 << 20;

impl Exec<'_> {
    /// WebGPU draws a fixed number of indirect draws: a count the host can read is applied here, one the GPU wrote
    /// is applied by a compute pass that empties the draws past it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_indirect_count(
        &mut self,
        buffer: &Arc<Buffer>,
        offset: u64,
        count_buffer: &Arc<Buffer>,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
        indexed: bool,
        rest: &[Cmd],
    ) {
        // (The passes of a pulled or tessellated draw are sized by the parameters: a count the GPU wrote is read back.)
        let pulled = self.gfx_is_tessellated() || self.gfx_pulls();
        let host_count = if pulled || self.indirect_on_host() { self.read_words(count_buffer, count_offset, 1).map(|w| w[0]) } else { count_buffer.host_bytes(count_offset, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])) };
        if let Some(n) = host_count {
            let draw_count = n.min(max_draw_count);
            let c = if indexed {
                Cmd::DrawIndexedIndirect { buffer: buffer.clone(), offset, draw_count, stride }
            } else {
                Cmd::DrawIndirect { buffer: buffer.clone(), offset, draw_count, stride }
            };
            self.exec(&c, rest);
            return;
        }
        let words: u32 = if indexed { 5 } else { 4 };
        let step = if stride == 0 { u64::from(words) * 4 } else { u64::from(stride) };
        if pulled {
            diag("indirect draws of tessellated and pulled pipelines need a readable count");
            return;
        }
        let (Some(args), Some(counts)) = (buffer.gpu(), count_buffer.gpu()) else { return };
        // (The draws the GPU counts are in the buffer: the ones that fit it are the most there can be.)
        let fits = buffer.size.saturating_sub(offset).checked_sub(u64::from(words) * 4).map_or(0, |room| room / step + 1);
        let max = u64::from(max_draw_count).min(fits).min(u64::from(MAX_GPU_COUNTED_DRAWS)) as u32;
        if max == 0 {
            return;
        }
        if u64::from(max) < u64::from(max_draw_count).min(fits) {
            diag("a draw count only the GPU knows is limited to 1048576 draws");
        }
        let draws = transfer::counted_draws(self.dev, self.stream, args, offset, step, counts, count_offset, max, words);
        let at = |i: u64| i * u64::from(words) * 4;
        let issue = move |ex: &mut Self, i: u64| {
            if indexed {
                ex.stream.pass_command(Command::DrawIndexedIndirect { buffer: draws, offset: at(i) });
            } else {
                ex.stream.pass_command(Command::DrawIndirect { buffer: draws, offset: at(i) });
            }
        };
        if self.gfx_uses_draw_id() && max > 1 {
            for i in 0..u64::from(max) {
                self.draw_id = i as u32;
                self.draw(indexed, |ex, _| issue(ex, i));
            }
            return;
        }
        self.draw(indexed, |ex, fan| {
            if fan {
                diag("indirect triangle fans need host-written draw parameters");
                return;
            }
            for i in 0..u64::from(max) {
                issue(ex, i);
            }
        });
    }
}
