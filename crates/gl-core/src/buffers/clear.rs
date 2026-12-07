//! `glClearBufferData` and `glClearBufferSubData` (GL 4.6 section 6.5).

use gpu::Command;

use super::data::write_range;
use super::BufRef;
use crate::enums::*;
use crate::formats::{client_desc, client_pixel_size, convert_upload, format_info, format_type_error, ComponentKind, FormatInfo};
use crate::state::PixelStore;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

#[cfg(test)]
pub(super) use crate::formats::{f16_to_f32, f32_to_f16};

/// The element is stored in GL's layout (R16 is 16-bit unorm), whatever the adapter lacks: describe the formats as
/// if every feature were present (no fallback storage formats).
fn gl_layout_features() -> gpu::Features {
    gpu::Feature::ALL.iter().copied().collect()
}

/// Bytes of one element of a sized format valid for buffer clears and buffer textures (GL 4.6 table 8.16).
fn elem_size(internalformat: GLenum) -> Option<usize> {
    let size = match internalformat {
        GL_R8 => 1,
        GL_R16 => 2,
        GL_R16F => 2,
        GL_R32F => 4,
        GL_R8I => 1,
        GL_R16I => 2,
        GL_R32I => 4,
        GL_R8UI => 1,
        GL_R16UI => 2,
        GL_R32UI => 4,
        GL_RG8 => 2,
        GL_RG16 => 4,
        GL_RG16F => 4,
        GL_RG32F => 8,
        GL_RG8I => 2,
        GL_RG16I => 4,
        GL_RG32I => 8,
        GL_RG8UI => 2,
        GL_RG16UI => 4,
        GL_RG32UI => 8,
        GL_RGB32F => 12,
        GL_RGB32I => 12,
        GL_RGB32UI => 12,
        GL_RGBA8 => 4,
        GL_RGBA16 => 8,
        GL_RGBA16F => 8,
        GL_RGBA32F => 16,
        GL_RGBA8I => 4,
        GL_RGBA16I => 8,
        GL_RGBA32I => 16,
        GL_RGBA8UI => 4,
        GL_RGBA16UI => 8,
        GL_RGBA32UI => 16,
        _ => return None,
    };
    Some(size)
}

impl Context {
    /// The number of bytes of client memory a buffer clear reads for (`format`, `ty`): one element. 0 when the
    /// pair is invalid (the clear then fails before reading it).
    pub fn clear_data_len(format: GLenum, ty: GLenum) -> usize {
        client_pixel_size(format, ty) as usize
    }

    /// `glClearBufferData` / `glClearNamedBufferData`: fills the whole buffer.
    pub fn clear_buffer_data(&mut self, r: BufRef, internalformat: GLenum, format: GLenum, ty: GLenum, data: Option<&[u8]>) -> GlResult<()> {
        self.clear_buffer(r, internalformat, None, format, ty, data, "glClearBufferData")
    }

    /// `glClearBufferSubData` / `glClearNamedBufferSubData`: fills `[offset, offset + size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn clear_buffer_sub_data(
        &mut self,
        r: BufRef,
        internalformat: GLenum,
        offset: i64,
        size: i64,
        format: GLenum,
        ty: GLenum,
        data: Option<&[u8]>,
    ) -> GlResult<()> {
        self.clear_buffer(r, internalformat, Some((offset, size)), format, ty, data, "glClearBufferSubData")
    }

    #[allow(clippy::too_many_arguments)]
    fn clear_buffer(
        &mut self,
        r: BufRef,
        internalformat: GLenum,
        range: Option<(i64, i64)>,
        format: GLenum,
        ty: GLenum,
        data: Option<&[u8]>,
        cmd: &str,
    ) -> GlResult<()> {
        // An empty binding point is GL_INVALID_VALUE for the clears (GL 4.6 section 6.5).
        let name = self.resolve_buffer(r, cmd, GL_INVALID_VALUE)?;
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a buffer")))?;
        let (Some(esize), Some(info)) = (elem_size(internalformat), format_info(internalformat, gl_layout_features())) else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format 0x{internalformat:04X}")));
        };
        let (offset, size) = range.unwrap_or((0, b.size as i64));
        if offset < 0 || size < 0 || (offset as u64).saturating_add(size as u64) > b.size {
            return Err(GlError::invalid_value(format!("{cmd}: range out of bounds")));
        }
        let (offset, size) = (offset as u64, size as u64);
        let esize_u = esize as u64;
        if offset % esize_u != 0 || size % esize_u != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: offset and size must be multiples of the element size")));
        }
        if b.mapped_range_overlaps(offset, size) {
            return Err(GlError::invalid_operation(format!("{cmd}: the range is mapped")));
        }
        // GL 4.6 section 6.5: an invalid format or type is GL_INVALID_VALUE for the buffer clears.
        match format_type_error(format, ty, false, false) {
            0 => {}
            GL_INVALID_ENUM => return Err(GlError::invalid_value(format!("{cmd}: invalid format or type"))),
            _ => return Err(GlError::invalid_operation(format!("{cmd}: format and type do not match"))),
        }
        let elem_bytes: Vec<u8> = match data {
            Some(d) => {
                if d.len() < Self::clear_data_len(format, ty) {
                    return Err(GlError::invalid_operation(format!("{cmd}: data is smaller than one element")));
                }
                // GL 4.6 section 6.5: unlike the texture clears, every conversion is allowed, also between integer and
                // floating-point components. The value is converted as data of its own kind (integer client data as
                // the raw integers); the store's encoding (which clamps to its range) depends on its format only.
                let client_int = client_desc(format, ty).is_some_and(|c| c.integer);
                let int_store = matches!(info.kind, ComponentKind::Uint | ComponentKind::Sint);
                let info = if client_int != int_store && !info.depth && !info.stencil {
                    FormatInfo { kind: if client_int { ComponentKind::Sint } else { ComponentKind::Float }, ..info }
                } else {
                    info
                };
                let store = PixelStore { alignment: 1, ..PixelStore::default() };
                let conv = convert_upload(d, 1, 1, 1, format, ty, &store, &info, false).map_err(|_| {
                    GlError::invalid_operation(format!("{cmd}: format/type cannot be converted to the internal format"))
                })?;
                conv.get(..esize).unwrap_or(&conv).to_vec()
            }
            None => vec![0; esize],
        };
        if size == 0 {
            return Ok(());
        }
        let Some(gpu) = b.gpu else { return Ok(()) };
        // (The part of a sparse buffer past its store is not committed: a clear of it writes nothing.)
        let size = if b.sparse_pages.is_some() { size.min(b.gpu_size.saturating_sub(offset)) } else { size };
        if size == 0 {
            return Ok(());
        }
        if elem_bytes.iter().all(|&x| x == 0) && offset % 4 == 0 && size % 4 == 0 {
            self.stream.command(Command::ClearBuffer { buffer: gpu, offset, size: Some(size) });
            if b.shadow_valid {
                b.shadow[offset as usize..(offset + size) as usize].fill(0);
            }
            b.version += 1;
            return Ok(());
        }
        // (In pieces: the store of a large buffer is more than an upload buffer can be.)
        let piece = (1u64 << 24) / esize_u * esize_u;
        let fill: Vec<u8> = elem_bytes.iter().copied().cycle().take(size.min(piece) as usize).collect();
        let mut at = 0;
        while at < size {
            let n = (size - at).min(piece) as usize;
            write_range(&mut self.buffer_env(), b, offset + at, &fill[..n], false);
            at += n as u64;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffers::spy::spy_context;

    #[test]
    fn packed_client_types_are_one_pixel_and_convert() {
        assert_eq!(Context::clear_data_len(GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV), 4);
        assert_eq!(Context::clear_data_len(GL_RGB, GL_UNSIGNED_SHORT_5_6_5), 2);
        let (mut c, _) = spy_context();
        let a = BufRef::Target(GL_ARRAY_BUFFER);
        let n = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
        c.buffer_data(a, 8, Some(&[0xFF; 8]), GL_STATIC_DRAW).unwrap();
        // 5_6_5 white into RGBA8.
        c.clear_buffer_data(a, GL_RGBA8, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, Some(&0xFFFFu16.to_le_bytes())).unwrap();
        let mut out = [0u8; 8];
        c.get_buffer_sub_data(BufRef::Named(n), 0, 8, Some(&mut out)).unwrap();
        assert_eq!(out, [255, 255, 255, 255, 255, 255, 255, 255]);
        // 2_10_10_10_REV: alpha 0, colour 0 -> zeros.
        c.clear_buffer_data(a, GL_RGBA8, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, Some(&0u32.to_le_bytes())).unwrap();
        c.get_buffer_sub_data(BufRef::Named(n), 0, 8, Some(&mut out)).unwrap();
        assert_eq!(out, [0; 8]);
        // A pair the packed type does not match is an error.
        let e = c.clear_buffer_data(a, GL_RGBA8, GL_RG, GL_UNSIGNED_INT_2_10_10_10_REV, Some(&[0; 4])).unwrap_err();
        assert_eq!(e.code, GL_INVALID_OPERATION);
    }

    /// GL 4.6 section 6.5: the buffer clears convert between integer and floating-point components.
    #[test]
    fn integer_and_float_values_convert() {
        let (mut c, _) = spy_context();
        let a = BufRef::Target(GL_ARRAY_BUFFER);
        let n = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
        c.buffer_data(a, 8, None, GL_STATIC_DRAW).unwrap();
        let mut out = [0u8; 8];
        // An integer value into a float format: the integer.
        c.clear_buffer_data(a, GL_R32F, GL_RED_INTEGER, GL_INT, Some(&7i32.to_le_bytes())).unwrap();
        c.get_buffer_sub_data(BufRef::Named(n), 0, 8, Some(&mut out)).unwrap();
        assert_eq!(out[..4], 7.0f32.to_le_bytes());
        // A float value into an integer format.
        c.clear_buffer_data(a, GL_R32UI, GL_RED, GL_FLOAT, Some(&3.0f32.to_le_bytes())).unwrap();
        c.get_buffer_sub_data(BufRef::Named(n), 0, 8, Some(&mut out)).unwrap();
        assert_eq!(out[4..], 3u32.to_le_bytes());
        // An integer value into a normalized format clamps.
        c.clear_buffer_data(a, GL_R8, GL_RED_INTEGER, GL_UNSIGNED_BYTE, Some(&[5])).unwrap();
        c.get_buffer_sub_data(BufRef::Named(n), 0, 8, Some(&mut out)).unwrap();
        assert_eq!(out, [255; 8]);
    }
}
