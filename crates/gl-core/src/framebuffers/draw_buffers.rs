//! `glDrawBuffer(s)`, `glReadBuffer` and the named variants (port of `src/gl/framebuffers/draw-buffers.ts`).

use super::MAX_DRAW_BUFFERS;
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

fn is_color(b: GLenum) -> bool {
    (GL_COLOR_ATTACHMENT0..=GL_COLOR_ATTACHMENT0 + 31).contains(&b)
}

impl Context {
    /// Common part of `glDrawBuffers` (`single`: `glDrawBuffer`, which also takes `GL_FRONT` / `GL_LEFT` /
    /// `GL_RIGHT` / `GL_FRONT_AND_BACK`).
    fn set_draw_buffers(&mut self, fb: u32, bufs: &[GLenum], single: bool, cmd: &str) -> GlResult<()> {
        let max = self.max_color_attachments() as usize;
        if bufs.len() > max {
            return Err(GlError::invalid_value(format!("{cmd}: invalid count")));
        }
        let defaults = [GL_FRONT_LEFT, GL_FRONT_RIGHT, GL_BACK_LEFT, GL_BACK_RIGHT, GL_BACK];
        let single_only = [GL_FRONT, GL_LEFT, GL_RIGHT, GL_FRONT_AND_BACK];
        let mut list = [GL_NONE; MAX_DRAW_BUFFERS];
        for (i, &b) in bufs.iter().enumerate() {
            list[i] = b;
            if b != GL_NONE && !is_color(b) && !defaults.contains(&b) && !(single && single_only.contains(&b)) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid buffer 0x{b:X}")));
            }
        }
        for (i, &b) in bufs.iter().enumerate() {
            if b == GL_NONE {
                continue;
            }
            if fb == 0 {
                if is_color(b) {
                    return Err(GlError::invalid_operation(format!("{cmd}: color attachments are invalid for the default framebuffer")));
                }
                if b == GL_BACK && bufs.len() != 1 {
                    return Err(GlError::invalid_operation(format!("{cmd}: GL_BACK is only valid alone")));
                }
            } else {
                if !is_color(b) {
                    return Err(GlError::invalid_operation(format!("{cmd}: invalid buffer for a framebuffer object")));
                }
                if b >= GL_COLOR_ATTACHMENT0 + max as u32 {
                    return Err(GlError::invalid_operation(format!("{cmd}: color attachment index >= GL_MAX_COLOR_ATTACHMENTS")));
                }
            }
            if bufs[..i].contains(&b) {
                return Err(GlError::invalid_operation(format!("{cmd}: buffer listed twice")));
            }
        }
        if let Some(f) = self.framebuffers.get_mut(fb) {
            f.draw_buffers = list;
        }
        Ok(())
    }

    /// `glDrawBuffers` on the draw framebuffer.
    pub fn draw_buffers(&mut self, bufs: &[GLenum]) -> GlResult<()> {
        self.set_draw_buffers(self.framebuffers.draw, bufs, false, "glDrawBuffers")
    }

    /// `glDrawBuffer`.
    pub fn draw_buffer(&mut self, buf: GLenum) -> GlResult<()> {
        self.set_draw_buffers(self.framebuffers.draw, &[buf], true, "glDrawBuffer")
    }

    /// `glNamedFramebufferDrawBuffers`.
    pub fn named_framebuffer_draw_buffers(&mut self, framebuffer: u32, bufs: &[GLenum]) -> GlResult<()> {
        let cmd = "glNamedFramebufferDrawBuffers";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.set_draw_buffers(fb, bufs, false, cmd)
    }

    /// `glNamedFramebufferDrawBuffer`.
    pub fn named_framebuffer_draw_buffer(&mut self, framebuffer: u32, buf: GLenum) -> GlResult<()> {
        let cmd = "glNamedFramebufferDrawBuffer";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.set_draw_buffers(fb, &[buf], true, cmd)
    }

    fn set_read_buffer(&mut self, fb: u32, src: GLenum, cmd: &str) -> GlResult<()> {
        let color = is_color(src);
        let defaults = [GL_FRONT_LEFT, GL_FRONT_RIGHT, GL_BACK_LEFT, GL_BACK_RIGHT, GL_FRONT, GL_BACK, GL_LEFT, GL_RIGHT, GL_FRONT_AND_BACK];
        if src != GL_NONE && !color && !defaults.contains(&src) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid buffer 0x{src:X}")));
        }
        if fb == 0 {
            // A mono default framebuffer has no right buffers or attachments. The compatibility profile keeps GL
            // 2.1's rule (FRONT_AND_BACK reads the front left buffer); the core profile has no such buffer.
            // (A stereo default framebuffer has right buffers.)
            let right = matches!(src, GL_FRONT_RIGHT | GL_BACK_RIGHT | GL_RIGHT) && !self.surface_config().stereo;
            if color || right || (src == GL_FRONT_AND_BACK && !self.is_compat()) {
                return Err(GlError::invalid_operation(format!("{cmd}: buffer not present in the default framebuffer")));
            }
        } else {
            if src != GL_NONE && !color {
                return Err(GlError::invalid_operation(format!("{cmd}: invalid buffer for a framebuffer object")));
            }
            if color && src >= GL_COLOR_ATTACHMENT0 + self.max_color_attachments() {
                return Err(GlError::invalid_operation(format!("{cmd}: color attachment index >= GL_MAX_COLOR_ATTACHMENTS")));
            }
        }
        if let Some(f) = self.framebuffers.get_mut(fb) {
            f.read_buffer = src;
        }
        Ok(())
    }

    /// `glReadBuffer`.
    pub fn read_buffer(&mut self, src: GLenum) -> GlResult<()> {
        // OpenGL ES: only BACK, NONE and COLOR_ATTACHMENTi name read buffers.
        if self.is_native_es() && src != GL_BACK && src != GL_NONE && !is_color(src) {
            return Err(GlError::invalid_enum("glReadBuffer: invalid buffer"));
        }
        self.set_read_buffer(self.framebuffers.read, src, "glReadBuffer")
    }

    /// `glNamedFramebufferReadBuffer`.
    pub fn named_framebuffer_read_buffer(&mut self, framebuffer: u32, src: GLenum) -> GlResult<()> {
        let cmd = "glNamedFramebufferReadBuffer";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.set_read_buffer(fb, src, cmd)
    }
}
