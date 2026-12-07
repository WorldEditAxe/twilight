//! Color index state (GL 4.6 compatibility 17.4.2 / 17.4.3) and line / polygon stipple. Port of
//! `src/gl/compat/color-index-stipple.ts`. The context has RGBA framebuffers only (`GL_RGBA_MODE`), so the index
//! clear value and mask are stored and queried but affect no buffer.

use crate::enums::*;
use crate::formats::{client_image_size, pack_bitmap, unpack_bitmap};
use crate::query::Value;
use crate::textures::PixelDst;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Source of `glPolygonStipple`.
#[derive(Clone, Copy, Debug)]
pub enum StippleSrc<'a> {
    /// A null pointer.
    None,
    /// Client memory.
    Bytes(&'a [u8]),
    /// A byte offset into the buffer bound to `GL_PIXEL_UNPACK_BUFFER`.
    Offset(u64),
}

/// Color index and stipple state.
#[derive(Clone, Debug)]
pub(crate) struct StippleState {
    pub clear_index: f64,
    pub index_mask: u32,
    pub line_factor: i32,
    pub line_pattern: u16,
    /// The 32x32 polygon stipple, one byte (0 / 1) per pixel, row 0 first.
    pub polygon: Vec<u8>,
}

impl Default for StippleState {
    fn default() -> Self {
        StippleState { clear_index: 0.0, index_mask: 0xffff_ffff, line_factor: 1, line_pattern: 0xffff, polygon: vec![1; 32 * 32] }
    }
}

impl Context {
    /// `glClearIndex`.
    pub fn clear_index(&mut self, c: f64) -> GlResult<()> {
        self.compat_only("glClearIndex")?;
        self.compat.stipple.clear_index = c;
        Ok(())
    }

    /// `glIndexMask`.
    pub fn index_mask(&mut self, mask: u32) -> GlResult<()> {
        self.compat_only("glIndexMask")?;
        self.compat.stipple.index_mask = mask;
        Ok(())
    }

    /// `glLineStipple`: the repeat factor clamps to [1, 256].
    pub fn line_stipple(&mut self, factor: i32, pattern: u16) -> GlResult<()> {
        self.compat_only("glLineStipple")?;
        self.compat.stipple.line_factor = factor.clamp(1, 256);
        self.compat.stipple.line_pattern = pattern;
        Ok(())
    }

    /// Bytes of client memory `glPolygonStipple` reads / `glGetPolygonStipple` writes under the unpack / pack state.
    pub fn polygon_stipple_bytes(&self, pack: bool) -> usize {
        let store = if pack { self.state.pack } else { self.state.unpack };
        client_image_size(32, 32, 1, GL_COLOR_INDEX, GL_BITMAP, &store).and_then(|n| usize::try_from(n).ok()).unwrap_or(0)
    }

    /// `glPolygonStipple`: a 32x32 `GL_BITMAP` image unpacked with the pixel store state (or from the unpack buffer).
    pub fn polygon_stipple(&mut self, mask: StippleSrc<'_>) -> GlResult<()> {
        let cmd = "glPolygonStipple";
        self.compat_only(cmd)?;
        let need = self.polygon_stipple_bytes(false);
        let bytes = match mask {
            StippleSrc::Bytes(b) => Some(b.to_vec()),
            StippleSrc::Offset(o) => self.pixel_unpack_data(o, need as u64, cmd)?,
            StippleSrc::None => None,
        };
        let Some(bytes) = bytes else {
            return Err(GlError::invalid_operation(format!("{cmd}: no client data")));
        };
        if bytes.len() < need {
            return Err(GlError::invalid_operation(format!("{cmd}: client data too small (need {need} bytes)")));
        }
        self.compat.stipple.polygon = unpack_bitmap(&bytes, 32, 32, &self.state.unpack);
        Ok(())
    }

    /// `glGetPolygonStipple` and, with `buf_size`, `glGetnPolygonStipple`: packs the pattern into client memory or the
    /// pixel pack buffer.
    pub fn get_polygon_stipple(&mut self, buf_size: Option<i32>, dst: PixelDst<'_>) -> GlResult<()> {
        let cmd = if buf_size.is_some() { "glGetnPolygonStipple" } else { "glGetPolygonStipple" };
        self.compat_only(cmd)?;
        let need = self.polygon_stipple_bytes(true);
        let pack = self.has_pack_buffer();
        if let Some(b) = buf_size {
            if !pack && usize::try_from(b).map_or(true, |b| need > b) {
                return Err(GlError::invalid_operation(format!("{cmd}: bufSize too small")));
            }
        }
        let store = self.state.pack;
        match dst {
            PixelDst::Offset(off) => {
                let Some(t) = self.pixel_pack_target(off, need as u64, cmd)? else {
                    return Err(GlError::invalid_operation(format!("{cmd}: no destination")));
                };
                // Bytes the pack layout skips keep their contents.
                let mut out = self.read_buffer_range(t.name, off, need as u64, cmd)?;
                pack_bitmap(&self.compat.stipple.polygon, 32, 32, &store, &mut out);
                self.write_buffer_bytes(t.name, off, &out);
            }
            PixelDst::Client(o) => {
                if o.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: destination too small")));
                }
                pack_bitmap(&self.compat.stipple.polygon, 32, 32, &store, &mut o[..need]);
            }
            PixelDst::Deferred(m) => {
                if m.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: destination too small")));
                }
                let pattern = self.compat.stipple.polygon.clone();
                m.with(need, |o| pack_bitmap(&pattern, 32, 32, &store, o));
            }
            PixelDst::None => {}
        }
        Ok(())
    }

    /// `glGet*` of the color index / stipple state (`None`: not one of its pnames).
    pub(crate) fn stipple_value(&self, pname: GLenum) -> Option<Value> {
        let s = &self.compat.stipple;
        Some(match pname {
            GL_LINE_STIPPLE_PATTERN => Value::Int(i64::from(s.line_pattern)),
            GL_LINE_STIPPLE_REPEAT => Value::Int(i64::from(s.line_factor)),
            GL_INDEX_CLEAR_VALUE => Value::Float(s.clear_index),
            // The mask is a GLuint; integer queries see its bit pattern as a signed integer (all ones: -1).
            GL_INDEX_WRITEMASK => Value::Int(i64::from(s.index_mask as i32)),
            _ => return None,
        })
    }

    /// The polygon stipple pattern, one byte (0 / 1) per pixel of the 32x32 pattern, row 0 first (the draw path).
    #[allow(dead_code)]
    pub(crate) fn polygon_stipple_pattern(&self) -> &[u8] {
        &self.compat.stipple.polygon
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn initial_values_and_core_errors() {
        let c = compat();
        assert_eq!(c.stipple_value(GL_LINE_STIPPLE_PATTERN), Some(Value::Int(0xffff)));
        assert_eq!(c.stipple_value(GL_LINE_STIPPLE_REPEAT), Some(Value::Int(1)));
        assert_eq!(c.stipple_value(GL_INDEX_WRITEMASK), Some(Value::Int(-1)));
        assert_eq!(c.stipple_value(GL_INDEX_CLEAR_VALUE), Some(Value::Float(0.0)));
        let (mut core, _) = test_context();
        assert_eq!(core.line_stipple(1, 1).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(core.clear_index(1.0).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(core.polygon_stipple(StippleSrc::None).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn line_stipple_clamps_and_index_state() {
        let mut c = compat();
        c.line_stipple(1000, 0x00ff).unwrap();
        assert_eq!(c.stipple_value(GL_LINE_STIPPLE_REPEAT), Some(Value::Int(256)));
        c.line_stipple(-5, 0x00ff).unwrap();
        assert_eq!(c.stipple_value(GL_LINE_STIPPLE_REPEAT), Some(Value::Int(1)));
        assert_eq!(c.stipple_value(GL_LINE_STIPPLE_PATTERN), Some(Value::Int(0xff)));
        c.clear_index(5.0).unwrap();
        c.index_mask(0xf0).unwrap();
        assert_eq!(c.stipple_value(GL_INDEX_CLEAR_VALUE), Some(Value::Float(5.0)));
        assert_eq!(c.stipple_value(GL_INDEX_WRITEMASK), Some(Value::Int(0xf0)));
    }

    #[test]
    fn polygon_stipple_roundtrip_msb_first() {
        let mut c = compat();
        let mut pattern = vec![0u8; 128];
        pattern[0] = 0b1000_0001;
        pattern[4] = 0b0100_0000;
        c.polygon_stipple(StippleSrc::Bytes(&pattern)).unwrap();
        let bits = c.polygon_stipple_pattern();
        assert_eq!(bits[0], 1);
        assert_eq!(bits[7], 1);
        assert_eq!(bits[1], 0);
        // Row 1 starts at byte 4.
        assert_eq!(bits[32 + 1], 1);
        assert_eq!(bits.iter().map(|&b| u32::from(b)).sum::<u32>(), 3);
        let mut out = vec![0xaau8; 128];
        c.get_polygon_stipple(None, PixelDst::Client(&mut out)).unwrap();
        assert_eq!(out, pattern);
        assert_eq!(c.get_polygon_stipple(Some(127), PixelDst::Client(&mut out)).unwrap_err().code, GL_INVALID_OPERATION);
        c.get_polygon_stipple(Some(128), PixelDst::Client(&mut out)).unwrap();
    }

    #[test]
    fn polygon_stipple_lsb_first_and_alignment() {
        let mut c = compat();
        c.pixel_store(GL_UNPACK_LSB_FIRST, 1).unwrap();
        let mut pattern = vec![0u8; 128];
        pattern[0] = 0b0000_0001;
        c.polygon_stipple(StippleSrc::Bytes(&pattern)).unwrap();
        assert_eq!(c.polygon_stipple_pattern()[0], 1);
        assert_eq!(c.polygon_stipple_pattern()[7], 0);
        // Skipped rows move the start (alignment 1: rows of 4 bytes).
        c.pixel_store(GL_UNPACK_LSB_FIRST, 0).unwrap();
        c.pixel_store(GL_UNPACK_ALIGNMENT, 1).unwrap();
        c.pixel_store(GL_UNPACK_SKIP_ROWS, 1).unwrap();
        let mut big = vec![0u8; 132];
        big[4] = 0x80;
        assert_eq!(c.polygon_stipple_bytes(false), 132);
        c.polygon_stipple(StippleSrc::Bytes(&big)).unwrap();
        assert_eq!(c.polygon_stipple_pattern()[0], 1);
        // Too little data.
        assert_eq!(c.polygon_stipple(StippleSrc::Bytes(&big[..100])).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.polygon_stipple(StippleSrc::None).unwrap_err().code, GL_INVALID_OPERATION);
    }
}
