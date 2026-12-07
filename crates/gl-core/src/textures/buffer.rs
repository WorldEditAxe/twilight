//! Buffer textures (`glTexBuffer`, `glTexBufferRange`, `glTextureBuffer`, `glTextureBufferRange`): the texture
//! records its buffer, range and format; sampling it (copying the buffer into a texture the shader reads) belongs
//! to the draw path, which compares the buffer's `version` with the one it last copied.

use super::object::BufferTexture;
use super::params::buffer_texel_size;
use super::{TexRef, TEXTURE_BUFFER_OFFSET_ALIGNMENT};
use crate::enums::*;
use crate::formats::legacy_buffer_format_info;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// Bytes per texel of a buffer texture format (compatibility profile: the legacy formats too); 0 if invalid.
    pub(crate) fn buffer_format_texel_size(&self, f: GLenum) -> u64 {
        let n = buffer_texel_size(f);
        if n != 0 || !self.is_compat() {
            return n;
        }
        // (16-bit normalized storage held in floats, on a device without them: the buffer's texels are still 16 bits a component.)
        legacy_buffer_format_info(f, self.adapter.features()).map_or(0, |i| crate::formats::norm16_held(&i).map_or(u64::from(i.bytes_per_texel), |h| u64::from(h.n) * 2))
    }

    /// `glTexBuffer` / `glTextureBuffer` (`range` `None`) and `glTexBufferRange` / `glTextureBufferRange`
    /// (`range` is `(offset, size)`). Buffer 0 detaches.
    pub fn tex_buffer(&mut self, r: TexRef, internalformat: GLenum, buffer: u32, range: Option<(i64, i64)>) -> GlResult<()> {
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = match (dsa, range.is_some()) {
            (false, false) => "glTexBuffer",
            (false, true) => "glTexBufferRange",
            (true, false) => "glTextureBuffer",
            (true, true) => "glTextureBufferRange",
        };
        if let TexRef::Bound(t) = r {
            if t != GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_enum(format!("{cmd}: target must be GL_TEXTURE_BUFFER")));
            }
        }
        // The buffer is looked up before the texture lock is taken.
        let buf_size = if buffer == 0 { None } else { self.share.lock().buffers.get(buffer).map(|b| b.size()) };
        let texel = self.buffer_format_texel_size(internalformat);
        self.with_texture(r, cmd, |ctx, tex| {
            // DSA entry points name the texture: a non-buffer texture is `GL_INVALID_OPERATION`.
            if tex.target != GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_operation(format!("{cmd}: not a buffer texture")));
            }
            if texel == 0 {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format for buffer textures")));
            }
            if ctx.texture_bindless_locked(tex.name) {
                return Err(GlError::invalid_operation(format!("{cmd}: a bindless handle references the texture")));
            }
            if buffer == 0 {
                tex.buffer = Some(BufferTexture { buffer: 0, offset: 0, size: None, internal_format: internalformat });
                tex.touch();
                return Ok(());
            }
            let Some(bsize) = buf_size else {
                return Err(GlError::invalid_operation(format!("{cmd}: invalid buffer")));
            };
            let (offset, size) = match range {
                Some((o, s)) => {
                    if o < 0 || s <= 0 || (o as u64).saturating_add(s as u64) > bsize {
                        return Err(GlError::invalid_value(format!("{cmd}: invalid range")));
                    }
                    if !(o as u64).is_multiple_of(TEXTURE_BUFFER_OFFSET_ALIGNMENT) {
                        return Err(GlError::invalid_value(format!(
                            "{cmd}: offset is not a multiple of GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT"
                        )));
                    }
                    (o as u64, Some(s as u64))
                }
                None => (0, None),
            };
            tex.buffer = Some(BufferTexture { buffer, offset, size, internal_format: internalformat });
            // The 2D mirror holds the previous range / format: refresh it at the next draw.
            ctx.draw.buffer_mirror_versions.remove(&tex.name);
            tex.touch();
            Ok(())
        })
    }
}
