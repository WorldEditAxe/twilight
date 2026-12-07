//! Client memory layout under the pixel store state (GL 4.6 8.4.4.1), and `GL_BITMAP` helpers.
//!
//! Sizes are bytes as `u64` with overflow checks (`None` on overflow). Dimensions are texels.

use super::client::client_pixel_size;
use crate::enums::GL_BITMAP;
use crate::state::PixelStore;
use crate::types::GLenum;

/// Byte layout of a client image: all values in bytes from the client pointer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Layout {
    pub pixel_size: u64,
    pub row_stride: u64,
    pub image_stride: u64,
    /// Offset of the first pixel (skip pixels / rows / images).
    pub start: u64,
}

/// GL 4.6 8.4.4.1 layout. `skip_images` / `image_height` are always applied: callers doing 2D (non-array,
/// non-3D) transfers must pass a store with both 0, as GL ignores them for those targets.
pub(crate) fn compute_layout(width: u32, height: u32, pixel_size: u32, store: &PixelStore) -> Option<Layout> {
    let ps = pixel_size as u64;
    let a = if store.alignment > 0 { store.alignment as u64 } else { 1 };
    let l = if store.row_length > 0 { store.row_length as u64 } else { width as u64 };
    let row_stride = (ps * l).div_ceil(a) * a;
    let ih = if store.image_height > 0 { store.image_height as u64 } else { height as u64 };
    let image_stride = row_stride.checked_mul(ih)?;
    let start = (store.skip_pixels.max(0) as u64 * ps)
        .checked_add((store.skip_rows.max(0) as u64).checked_mul(row_stride)?)?
        .checked_add((store.skip_images.max(0) as u64).checked_mul(image_stride)?)?;
    Some(Layout { pixel_size: ps, row_stride, image_stride, start })
}

impl Layout {
    /// Bytes from the pointer touched by a `width` x `height` x `depth` transfer (all at least 1).
    pub fn extent(&self, width: u32, height: u32, depth: u32) -> Option<u64> {
        self.start
            .checked_add((depth as u64 - 1).checked_mul(self.image_stride)?)?
            .checked_add((height as u64 - 1).checked_mul(self.row_stride)?)?
            .checked_add(width as u64 * self.pixel_size)
    }
}

/// Bytes of client memory (from the pointer) touched by a `width` x `height` x `depth` transfer. 0 for an
/// empty image or an invalid `(format, type)`; `None` when the size overflows `u64`.
pub(crate) fn client_image_size(
    width: u32,
    height: u32,
    depth: u32,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
) -> Option<u64> {
    if width == 0 || height == 0 || depth == 0 {
        return Some(0);
    }
    if type_ == GL_BITMAP {
        return bitmap_image_size(width, height, store);
    }
    let ps = client_pixel_size(format, type_);
    if ps == 0 {
        return Some(0);
    }
    compute_layout(width, height, ps, store)?.extent(width, height, depth)
}

/// The byte ranges `(offset, length)` from the pointer that a pack of a `width` x `height` x `depth` image
/// writes, row by row, with adjacent rows merged. `None` when they cover [`client_image_size`] bytes without
/// gaps (or for `GL_BITMAP` data, empty images and overflow). Bytes outside these ranges (skipped pixels /
/// rows / images, longer rows, alignment padding) must keep their contents.
pub(crate) fn client_image_segments(
    width: u32,
    height: u32,
    depth: u32,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
) -> Option<Vec<(u64, u64)>> {
    if type_ == GL_BITMAP || width == 0 || height == 0 || depth == 0 {
        return None;
    }
    let ps = client_pixel_size(format, type_);
    if ps == 0 {
        return None;
    }
    let l = compute_layout(width, height, ps, store)?;
    let row_bytes = width as u64 * ps as u64;
    let contiguous_rows = l.row_stride == row_bytes || height == 1;
    let contiguous_images = depth == 1 || l.image_stride == l.row_stride * height as u64;
    if l.start == 0 && contiguous_rows && contiguous_images {
        return None;
    }
    let mut segs: Vec<(u64, u64)> = Vec::new();
    for z in 0..depth as u64 {
        for y in 0..height as u64 {
            let off = l.start + z * l.image_stride + y * l.row_stride;
            match segs.last_mut() {
                Some(last) if last.0 + last.1 == off => last.1 += row_bytes,
                _ => segs.push((off, row_bytes)),
            }
        }
    }
    Some(segs)
}

/// `GL_BITMAP` layout (compatibility profile 8.4.4.1): rows of `ceil(l / (8a)) * a` bytes (`l` the row length
/// in bits, `a` the alignment), `UNPACK_SKIP_PIXELS` counted in bits.
struct BitmapLayout {
    row_stride: u64,
    start_bit: u64,
    start_byte: u64,
}

fn bitmap_layout(width: u32, store: &PixelStore) -> Option<BitmapLayout> {
    let a = if store.alignment > 0 { store.alignment as u64 } else { 1 };
    let l = if store.row_length > 0 { store.row_length as u64 } else { width as u64 };
    let row_stride = l.div_ceil(8 * a) * a;
    let skip = store.skip_pixels.max(0) as u64;
    let start_byte = (skip / 8).checked_add((store.skip_rows.max(0) as u64).checked_mul(row_stride)?)?;
    Some(BitmapLayout { row_stride, start_bit: skip % 8, start_byte })
}

/// Bytes of client memory touched by a `width` x `height` `GL_BITMAP` image (0 for an empty one).
pub(crate) fn bitmap_image_size(width: u32, height: u32, store: &PixelStore) -> Option<u64> {
    if width == 0 || height == 0 {
        return Some(0);
    }
    let l = bitmap_layout(width, store)?;
    l.start_byte
        .checked_add((height as u64 - 1).checked_mul(l.row_stride)?)?
        .checked_add((l.start_bit + width as u64).div_ceil(8))
}

/// Unpacks a `GL_BITMAP` image into one byte (0 / 1) per pixel, row 0 first. Bytes beyond `src` read as 0.
pub(crate) fn unpack_bitmap(src: &[u8], width: u32, height: u32, store: &PixelStore) -> Vec<u8> {
    let mut out = vec![0u8; width as usize * height as usize];
    let Some(l) = bitmap_layout(width, store) else { return out };
    for y in 0..height as u64 {
        let row = l.start_byte.saturating_add(y * l.row_stride);
        for x in 0..width as u64 {
            let bit = l.start_bit + x;
            let byte = usize::try_from(row.saturating_add(bit >> 3)).ok().and_then(|i| src.get(i)).copied().unwrap_or(0);
            let k = (bit & 7) as u32;
            let v = if store.lsb_first { byte >> k } else { byte >> (7 - k) };
            out[(y * width as u64 + x) as usize] = v & 1;
        }
    }
    out
}

/// Packs one byte (0 / 1) per pixel into `GL_BITMAP` client memory (the `glGetPolygonStipple` direction); bits
/// beyond `dst` are skipped.
pub(crate) fn pack_bitmap(bits: &[u8], width: u32, height: u32, store: &PixelStore, dst: &mut [u8]) {
    let Some(l) = bitmap_layout(width, store) else { return };
    for y in 0..height as u64 {
        let row = l.start_byte.saturating_add(y * l.row_stride);
        for x in 0..width as u64 {
            let bit = l.start_bit + x;
            let Ok(i) = usize::try_from(row.saturating_add(bit >> 3)) else { continue };
            if i >= dst.len() {
                continue;
            }
            let k = (bit & 7) as u32;
            let m = if store.lsb_first { 1u8 << k } else { 0x80 >> k };
            if bits.get((y * width as u64 + x) as usize).copied().unwrap_or(0) != 0 {
                dst[i] |= m;
            } else {
                dst[i] &= !m;
            }
        }
    }
}
