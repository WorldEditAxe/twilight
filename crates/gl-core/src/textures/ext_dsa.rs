//! EXT_direct_state_access selectors (port of `withTexture` / `withUnit` of `src/gl/context-ext.ts`): the `*EXT`
//! commands name a texture, texture unit, framebuffer or renderbuffer directly and are run by temporarily making
//! the named object the bound one, so the selector-based commands implement them unchanged.

use super::object::Texture;
use super::proxy::proxy_of;
use super::{is_cube_face, is_texture_target};
use crate::enums::*;
use crate::framebuffers::Framebuffer;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// Runs `f` with `texture` bound to `target`'s binding point on the active unit (texture 0: the default
    /// texture); `f` gets the binding target (a cube map face is bound as its cube map). A name no texture has
    /// names a new texture, also in the core profile; a texture without a target is created with `target`.
    /// Proxy targets take texture 0 only. `None` after raising the error.
    pub fn ext_with_texture<R>(&mut self, cmd: &str, texture: u32, target: GLenum, f: impl FnOnce(&mut Context, GLenum) -> R) -> Option<R> {
        if proxy_of(target).is_some() {
            if texture != 0 {
                self.error(GlError::invalid_operation(format!("{cmd}: a proxy target takes texture 0")));
                return None;
            }
            return Some(f(self, target));
        }
        let bind_target = if is_cube_face(target) { GL_TEXTURE_CUBE_MAP } else { target };
        if !is_texture_target(bind_target) {
            self.error(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
            return None;
        }
        if texture != 0 {
            let r: GlResult<()> = {
                let mut t = self.share.lock();
                if !t.textures.is_object(texture) {
                    t.textures.reserve(texture);
                    t.textures.insert(texture, Texture::new(texture, 0));
                }
                let tex = t.textures.get_mut(texture).expect("created above");
                if tex.target != 0 && tex.target != bind_target {
                    Err(GlError::invalid_operation(format!("{cmd}: texture target mismatch")))
                } else {
                    if tex.target == 0 {
                        tex.init_target(bind_target);
                    }
                    Ok(())
                }
            };
            if let Err(e) = r {
                self.error(e);
                return None;
            }
        }
        let unit = self.textures.active;
        let prev = self.textures.bound_name(unit, bind_target);
        self.textures.set_bound(unit, bind_target, texture);
        let r = f(self, bind_target);
        // (The texture may have been deleted by `f`: only a live name is bound again.)
        let live = prev == 0 || self.share.lock().textures.is_object(prev);
        self.textures.set_bound(unit, bind_target, if live { prev } else { 0 });
        Some(r)
    }

    /// Runs `f` with `GL_TEXTURE0 + i` (`texunit`) as the active texture unit.
    pub fn ext_with_unit<R>(&mut self, cmd: &str, texunit: GLenum, f: impl FnOnce(&mut Context) -> R) -> Option<R> {
        let unit = texunit.wrapping_sub(GL_TEXTURE0) as usize;
        if texunit < GL_TEXTURE0 || unit >= super::MAX_TEXTURE_UNITS {
            self.error(GlError::invalid_enum(format!("{cmd}: invalid texture unit 0x{texunit:04X}")));
            return None;
        }
        let prev = std::mem::replace(&mut self.textures.active, unit);
        let r = f(self);
        self.textures.active = prev;
        Some(r)
    }

    /// Makes sure the framebuffer a `*EXT` command names exists (0: the default one): a name no framebuffer has
    /// creates one, as a first bind does.
    pub fn ext_framebuffer(&mut self, name: u32) {
        if name != 0 && !self.framebuffers.objects.is_object(name) {
            self.framebuffers.objects.reserve(name);
            self.framebuffers.objects.insert(name, Framebuffer::new(name));
        }
        if let Some(f) = self.framebuffers.objects.get_mut(name) {
            f.ever_bound = true;
        }
    }

    /// Whether `name` is a framebuffer object (a name `glGenFramebuffers` returned, bound or not).
    pub fn framebuffer_object_exists(&self, name: u32) -> bool {
        self.framebuffers.objects.is_object(name)
    }

    /// Runs `f` with `framebuffer` as the draw and read framebuffer.
    pub fn ext_with_framebuffer<R>(&mut self, framebuffer: u32, f: impl FnOnce(&mut Context) -> R) -> R {
        self.ext_framebuffer(framebuffer);
        let (draw, read) = (self.framebuffers.draw, self.framebuffers.read);
        self.framebuffers.draw = framebuffer;
        self.framebuffers.read = framebuffer;
        let r = f(self);
        // (A deleted framebuffer is not bound again.)
        let live = |n: u32| n == 0 || self.framebuffers.objects.is_object(n);
        self.framebuffers.draw = if live(draw) { draw } else { 0 };
        self.framebuffers.read = if live(read) { read } else { 0 };
        r
    }

    /// A renderbuffer a `*EXT` command names: a name no renderbuffer has creates one (as a first bind does).
    pub fn ext_renderbuffer(&mut self, name: u32) -> bool {
        if name == 0 {
            return false;
        }
        let mut t = self.share.lock();
        if !t.renderbuffers.is_object(name) {
            t.renderbuffers.reserve(name);
            t.renderbuffers.insert(name, crate::framebuffers::Renderbuffer::new(name));
        }
        if let Some(rb) = t.renderbuffers.get_mut(name) {
            rb.ever_bound = true;
        }
        true
    }
}
