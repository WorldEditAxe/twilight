//! The OpenGL ES 3.2 section 16.2.1 restrictions of `glBlitFramebuffer` (the `nativeES` block of
//! `src/gl/framebuffers/blit.ts`).

use super::{Attachment, Framebuffer};
use crate::enums::*;
use crate::types::{GLbitfield, GLenum};
use crate::{Context, GlError, GlResult};

/// Whether two attachments name the same image (TS `same`: texture or renderbuffer, level and layer; a layered
/// attachment counts as layer 0).
fn same(a: Option<Attachment>, b: Option<Attachment>) -> bool {
    let (Some(a), Some(b)) = (a, b) else { return false };
    a.same_object(&b)
        && match (a, b) {
            (Attachment::Texture { level: l1, layer: y1, .. }, Attachment::Texture { level: l2, layer: y2, .. }) => l1 == l2 && y1.unwrap_or(0) == y2.unwrap_or(0),
            _ => true,
        }
}

fn color_slot(f: &Framebuffer, point: GLenum) -> Option<Attachment> {
    point.checked_sub(GL_COLOR_ATTACHMENT0).and_then(|i| f.color.get(i as usize).copied()).flatten()
}

impl Context {
    /// No multisample destination; a resolve keeps the color format; the source and destination images of a mask bit
    /// are not the same image. `read_ms`: the source is multisampled; `draw_multisampled`: the draw framebuffer has
    /// more than one sample.
    pub(super) fn check_es_blit(&self, read: u32, draw: u32, mask: GLbitfield, read_ms: bool, draw_multisampled: bool, cmd: &str) -> GlResult<()> {
        if draw_multisampled {
            return Err(GlError::invalid_operation(format!("{cmd}: the draw framebuffer is multisampled")));
        }
        let (Some(rf), Some(df)) = (self.framebuffers.get(read), self.framebuffers.get(draw)) else { return Ok(()) };
        if mask & GL_COLOR_BUFFER_BIT != 0 && rf.read_buffer != GL_NONE {
            let src = self.fb_image_info(read, rf.read_buffer);
            for &db in df.draw_buffers.iter().filter(|&&b| b != GL_NONE) {
                let dst = self.fb_image_info(draw, db);
                if let (true, Some(s), Some(d)) = (read_ms, &src, &dst) {
                    if s.internal != d.internal {
                        return Err(GlError::invalid_operation(format!("{cmd}: a multisample resolve needs identical color formats")));
                    }
                }
                let same_image = if read == 0 && draw == 0 { true } else { read != 0 && draw != 0 && same(color_slot(rf, rf.read_buffer), color_slot(df, db)) };
                if same_image && src.is_some() && dst.is_some() {
                    return Err(GlError::invalid_operation(format!("{cmd}: the source and destination color images are the same")));
                }
            }
        }
        if read != 0
            && draw != 0
            && ((mask & GL_DEPTH_BUFFER_BIT != 0 && same(rf.depth, df.depth)) || (mask & GL_STENCIL_BUFFER_BIT != 0 && same(rf.stencil, df.stencil)))
        {
            return Err(GlError::invalid_operation(format!("{cmd}: the source and destination depth / stencil images are the same")));
        }
        Ok(())
    }
}
