//! Sample positions (port of `src/gl/sample-positions.ts`).
//!
//! WebGPU multisamples natively with 4 samples only, at the standard D3D / Vulkan / Metal 4x positions. The other
//! GL sample counts (2, 8, 16, 32) are emulated by one single-sample layer per sample, each rendered with its
//! viewport moved by the sample's offset from the pixel center (the draw path, phase 4, uses
//! [`sample_offset`]). Positions are in GL window coordinates within the pixel ([0, 1), the convention of
//! `glGetMultisamplefv(GL_SAMPLE_POSITION)`).

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A pattern point in 1/16 pixel units from the pixel center.
type Pt = (f32, f32);

const P1: [Pt; 1] = [(0.0, 0.0)];
const P2: [Pt; 2] = [(4.0, 4.0), (-4.0, -4.0)];
const P4: [Pt; 4] = [(-2.0, -6.0), (6.0, -2.0), (-6.0, 2.0), (2.0, 6.0)];
const P8: [Pt; 8] = [(1.0, -3.0), (-1.0, 3.0), (5.0, 1.0), (-3.0, -5.0), (-5.0, 5.0), (-7.0, -1.0), (3.0, 7.0), (7.0, -7.0)];
// The standard pattern's -8 coordinates are moved in by half a unit (see the TS file): emulated passes evaluate
// inputs at such positions with a half-pixel viewport shift, where values like 0.5 round differently.
const P16: [Pt; 16] = [
    (1.0, 1.0),
    (-1.0, -3.0),
    (-3.0, 2.0),
    (4.0, -1.0),
    (-5.0, -2.0),
    (2.0, 5.0),
    (5.0, 3.0),
    (3.0, -5.0),
    (-2.0, 6.0),
    (0.0, -7.0),
    (-4.0, -6.0),
    (-6.0, 4.0),
    (-7.5, 0.0),
    (7.0, -4.0),
    (6.0, 7.0),
    (-7.0, -7.5),
];

/// 32 samples (no standard pattern): a scrambled Hammersley set on the 1/32 pixel grid (point `i` at column `i`,
/// row the 5-bit reversal of `i` XOR 16, clamped to rows / columns 1-30). Sample `k` is point `(k + 15) mod 32`.
fn p32(k: usize) -> Pt {
    let i = ((k + 15) % 32) as u32;
    let r = (i.reverse_bits() >> 27) ^ 16;
    let c = |v: u32| v.clamp(1, 30) as f32;
    ((c(i) - 16.0) / 2.0, (c(r) - 16.0) / 2.0)
}

/// Offset of sample `index` of a `count`-sample pixel from the pixel center in 1/16 pixel units (the center for
/// an unknown count or an out-of-range index).
fn pattern(count: u32, index: usize) -> Pt {
    let from = |p: &[Pt]| p.get(index).copied().unwrap_or((0.0, 0.0));
    match count {
        2 => from(&P2),
        4 => from(&P4),
        8 => from(&P8),
        16 => from(&P16),
        32 if index < 32 => p32(index),
        _ => from(&P1),
    }
}

/// Offset of sample `index` of a `count`-sample pixel from the pixel center, in pixels (what a per-sample pass
/// shifts its viewport by).
pub fn sample_offset(count: u32, index: u32) -> [f32; 2] {
    let (x, y) = pattern(count, index as usize);
    [x / 16.0, y / 16.0]
}

/// Position of sample `index` of a `count`-sample pixel in GL window coordinates within the pixel
/// (`glGetMultisamplefv(GL_SAMPLE_POSITION)`; (0.5, 0.5) when out of range).
pub fn sample_position(count: u32, index: u32) -> [f32; 2] {
    let [x, y] = sample_offset(count, index);
    [0.5 + x, 0.5 + y]
}

impl Context {
    /// `glGetMultisamplefv`: the position of sample `index` of the draw framebuffer (GL 4.6 section 14.3.1;
    /// `GL_INVALID_ENUM` for another `pname`, `GL_INVALID_VALUE` when the index is not below `GL_SAMPLES`, which
    /// includes single-sample framebuffers).
    pub fn multisample_position(&mut self, pname: GLenum, index: u32) -> GlResult<[f32; 2]> {
        if pname == GL_PROGRAMMABLE_SAMPLE_LOCATION_ARB {
            return self.programmable_sample_location(index);
        }
        if pname != GL_SAMPLE_POSITION {
            return Err(GlError::invalid_enum("glGetMultisamplefv: invalid pname"));
        }
        let (n, _) = self.fb_sample_info(self.framebuffers.draw);
        if n <= 1 || index >= n {
            return Err(GlError::invalid_value("glGetMultisamplefv: index must be less than GL_SAMPLES"));
        }
        // AMD_sample_positions: the locations set through glSetMultisamplefvAMD.
        if let Some(f) = self.framebuffers.get(self.framebuffers.draw).filter(|f| f.sample_locations.amd) {
            return Ok(f.sample_locations.location(index));
        }
        Ok(sample_position(n, index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_patterns() {
        assert_eq!(sample_position(4, 0), [0.5 - 2.0 / 16.0, 0.5 - 6.0 / 16.0]);
        assert_eq!(sample_position(4, 3), [0.5 + 2.0 / 16.0, 0.5 + 6.0 / 16.0]);
        assert_eq!(sample_position(2, 1), [0.25, 0.25]);
        assert_eq!(sample_position(16, 12), [0.5 - 7.5 / 16.0, 0.5]);
        assert_eq!(sample_position(1, 0), [0.5, 0.5]);
        assert_eq!(sample_position(4, 9), [0.5, 0.5], "out of range");
    }

    #[test]
    fn the_32_sample_set_matches_the_ts_table() {
        // Sample 0 is point 15: column 15, row (reverse5(15) = 30) ^ 16 = 14 -> (-0.5, -1) in 1/16 units.
        assert_eq!(sample_offset(32, 0), [-0.5 / 16.0, -1.0 / 16.0]);
        for k in 0..32 {
            let [x, y] = sample_position(32, k);
            assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y));
        }
        let mut cols: Vec<i32> = (0..32).map(|k| (sample_position(32, k)[0] * 32.0).round() as i32).collect();
        cols.sort_unstable();
        cols.dedup();
        assert_eq!(cols.len(), 30, "the clamped points share columns 1 and 30");
    }
}
