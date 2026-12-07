//! Unpacking and packing of the imaging subset's images (color tables, convolution filters, histogram and minmax
//! values): `checkImageFormat`, `unpackGroups` and `packGroups` of `src/gl/context-imaging.ts`.

use crate::enums::*;
use crate::formats::{client_image_size, convert_readback, decode_client_image, format_type_error};
use crate::state::PixelStore;
use crate::textures::{PixelDst, PixelSrc};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Client formats of imaging images (no index, depth, stencil or integer data).
fn is_image_format(format: GLenum) -> bool {
    matches!(format, GL_RED | GL_GREEN | GL_BLUE | GL_ALPHA | GL_RGB | GL_BGR | GL_RGBA | GL_BGRA | GL_LUMINANCE | GL_LUMINANCE_ALPHA)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

impl Context {
    /// Client format / type validation of an imaging image (`GL_INVALID_ENUM` / `GL_INVALID_OPERATION`).
    pub(crate) fn imaging_check_format(&self, cmd: &str, format: GLenum, type_: GLenum) -> GlResult<()> {
        if !is_image_format(format) || type_ == GL_BITMAP {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid format or type")));
        }
        match format_type_error(format, type_, true, false) {
            0 => Ok(()),
            code => Err(GlError { code, message: format!("{cmd}: invalid format / type combination").into() }),
        }
    }

    fn imaging_unpack_store(&self) -> PixelStore {
        PixelStore { image_height: 0, skip_images: 0, ..self.state.unpack }
    }

    /// Bytes of client memory a `width` x `height` imaging image is read from (0 for an empty or invalid image); the
    /// size the C entry points turn their pointer into a slice with.
    pub fn imaging_unpack_bytes(&self, width: i32, height: i32, format: GLenum, type_: GLenum) -> usize {
        if width <= 0 || height <= 0 {
            return 0;
        }
        client_image_size(width as u32, height as u32, 1, format, type_, &self.imaging_unpack_store()).and_then(|n| usize::try_from(n).ok()).unwrap_or(0)
    }

    /// Bytes of client memory a getter writes a `width` x `height` imaging image to (0 for an empty or invalid image).
    pub fn imaging_pack_bytes(&self, width: u32, height: u32, format: GLenum, type_: GLenum) -> usize {
        if width == 0 || height == 0 {
            return 0;
        }
        client_image_size(width, height, 1, format, type_, &self.read_store()).and_then(|n| usize::try_from(n).ok()).unwrap_or(0)
    }

    /// RGBA float groups of a client (or pixel unpack buffer) image, without pixel transfer (TS `unpackGroups`).
    pub(crate) fn imaging_unpack(&mut self, cmd: &str, width: i32, height: i32, format: GLenum, type_: GLenum, src: PixelSrc<'_>) -> GlResult<Vec<f32>> {
        let store = self.imaging_unpack_store();
        let (w, h) = (width.max(0) as u32, height.max(0) as u32);
        let need = if w > 0 && h > 0 {
            client_image_size(w, h, 1, format, type_, &store).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: image too large")))?
        } else {
            0
        };
        let bytes: std::borrow::Cow<'_, [u8]> = match src {
            PixelSrc::Offset(o) => match self.pixel_unpack_data(o, need as u64, cmd)? {
                Some(b) => b.into(),
                None => return Err(GlError::invalid_operation(format!("{cmd}: no client data"))),
            },
            PixelSrc::Client(b) => {
                if b.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: client data too small (need {need} bytes)")));
                }
                b.into()
            }
            PixelSrc::None => {
                if need > 0 {
                    return Err(GlError::invalid_operation(format!("{cmd}: no client data")));
                }
                Vec::new().into()
            }
        };
        let vals = decode_client_image(&bytes, w, h, 1, format, type_, &store).map_err(|e| GlError::invalid_operation(format!("{cmd}: {e}")))?;
        Ok(vals.into_iter().map(|v| v as f32).collect())
    }

    /// Packs RGBA float groups (`width` x `height`) into client memory or the pixel pack buffer (TS `packGroups`).
    /// With `buf_size`, client memory writes beyond it are `GL_INVALID_OPERATION` (`glGetn*`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn imaging_pack(
        &mut self,
        cmd: &str,
        groups: &[f32],
        width: u32,
        height: u32,
        format: GLenum,
        type_: GLenum,
        dst: PixelDst<'_>,
        buf_size: Option<i32>,
    ) -> GlResult<()> {
        let store = self.read_store();
        let need = if width > 0 && height > 0 {
            client_image_size(width, height, 1, format, type_, &store).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: image too large")))?
        } else {
            0
        };
        let info = self.format_of(GL_RGBA32F).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no float format")))?;
        let n = (width as usize).saturating_mul(height as usize).saturating_mul(4).min(groups.len());
        let src = f32_bytes(&groups[..n]);
        let conv = |out: &mut [u8]| convert_readback(&src, width as usize * 16, width, height, 1, &info, format, type_, &store, out, None, false).map_err(|e| GlError::invalid_operation(format!("{cmd}: {e}")));
        if self.has_pack_buffer() {
            let off = match dst {
                PixelDst::Offset(o) => o,
                _ => 0,
            };
            let Some(t) = self.pixel_pack_target(off, need as u64, cmd)? else { return Ok(()) };
            // Bytes the pack layout skips keep their contents.
            let mut bytes = if need > 0 { self.read_buffer_range(t.name, off, need as u64, cmd)? } else { Vec::new() };
            conv(&mut bytes)?;
            self.write_buffer_bytes(t.name, off, &bytes);
            return Ok(());
        }
        if let Some(b) = buf_size {
            if usize::try_from(b).map_or(true, |b| need > b) {
                return Err(GlError::invalid_operation(format!("{cmd}: bufSize too small")));
            }
        }
        match dst {
            PixelDst::Client(o) => {
                if o.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: destination too small")));
                }
                conv(&mut o[..need])
            }
            PixelDst::Deferred(m) => {
                if m.len() < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: destination too small")));
                }
                m.with(need, |o| conv(o))
            }
            // (A null pointer: the conversion still validates the format / type pair.)
            PixelDst::None | PixelDst::Offset(_) => conv(&mut vec![0u8; need]),
        }
    }
}
