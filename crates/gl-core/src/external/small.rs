//! `glCopyImageSubDataNV` (NV_copy_image): as `glCopyImageSubData`, with the internal formats of the two images
//! required to match (port of the TS command in `src/gl/textures/copy-image.ts`).

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

type Side = (u32, GLenum, i32, (i32, i32, i32));

impl Context {
    /// The internal format of a texture level (or of a renderbuffer) as `glCopyImageSubDataNV` compares them.
    fn copy_image_format(&self, name: u32, target: GLenum, level: i32) -> Option<GLenum> {
        let t = self.share.lock();
        if target == GL_RENDERBUFFER {
            return t.renderbuffers.get(name).map(|r| r.internal_format);
        }
        let tex = t.textures.get(name)?;
        let l = u32::try_from(level).ok();
        l.and_then(|l| tex.level_info(l)).or_else(|| tex.level_info(0)).map(|li| li.internal_format)
    }

    /// `glCopyImageSubDataNV`.
    pub fn copy_image_sub_data_nv(&mut self, src: Side, dst: Side, size: (i32, i32, i32)) -> GlResult<()> {
        let sf = self.copy_image_format(src.0, src.1, src.2);
        let df = self.copy_image_format(dst.0, dst.1, dst.2);
        if let (Some(a), Some(b)) = (sf, df) {
            if a != b {
                return Err(GlError::invalid_operation("glCopyImageSubDataNV: the internal formats differ"));
            }
        }
        self.copy_image_sub_data(src, dst, size)
    }
}
