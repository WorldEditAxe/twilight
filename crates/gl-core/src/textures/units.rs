//! Texture names, units and bindings: `glGenTextures`, `glBindTexture`, `glActiveTexture`, `glBindTextureUnit`,
//! `glBindTextures`, `glDeleteTextures`, image units, and the lookup helper [`Context::with_texture`].

use super::object::Texture;
use super::{is_cube_face, is_texture_target, target_index, TextureBindings, MAX_IMAGE_UNITS, MAX_TEXTURE_UNITS, TARGETS};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The bindings of one texture unit: a texture name per target and the sampler object.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Unit {
    bound: [u32; TARGETS.len()],
    sampler: u32,
}

impl TextureBindings {
    /// The texture bound to `target` on `unit` (0: none).
    pub fn bound_name(&self, unit: usize, target: GLenum) -> u32 {
        match (self.units.get(unit), target_index(target)) {
            (Some(u), Some(i)) => u.bound[i],
            _ => 0,
        }
    }

    pub(crate) fn set_bound(&mut self, unit: usize, target: GLenum, name: u32) {
        if let (Some(u), Some(i)) = (self.units.get_mut(unit), target_index(target)) {
            u.bound[i] = name;
        }
    }

    /// Unbinds every target of `unit` (`glBindTextureUnit` with texture 0).
    pub(crate) fn clear_unit(&mut self, unit: usize) {
        if let Some(u) = self.units.get_mut(unit) {
            u.bound = [0; TARGETS.len()];
        }
    }

    /// The sampler object bound to `unit` (0: none).
    pub fn sampler_name(&self, unit: usize) -> u32 {
        self.units.get(unit).map_or(0, |u| u.sampler)
    }

    pub(crate) fn set_sampler(&mut self, unit: usize, name: u32) {
        if let Some(u) = self.units.get_mut(unit) {
            u.sampler = name;
        }
    }

    /// Unbinds a deleted texture from every unit of this context.
    pub(crate) fn unbind_texture(&mut self, name: u32) {
        for u in &mut self.units {
            for b in &mut u.bound {
                if *b == name {
                    *b = 0;
                }
            }
        }
        let unbound = self.unbound_image;
        for i in &mut self.images {
            if i.texture == name {
                *i = unbound;
            }
        }
    }

    /// Unbinds a deleted sampler from every unit of this context.
    pub(crate) fn unbind_sampler(&mut self, name: u32) {
        for u in &mut self.units {
            if u.sampler == name {
                u.sampler = 0;
            }
        }
    }
}

/// The state of one image unit (`glBindImageTexture`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImageUnit {
    /// The texture name (0: none).
    pub texture: u32,
    pub level: i32,
    pub layered: bool,
    pub layer: i32,
    pub access: GLenum,
    pub format: GLenum,
}

impl Default for ImageUnit {
    fn default() -> Self {
        ImageUnit { texture: 0, level: 0, layered: false, layer: 0, access: GL_READ_ONLY, format: GL_R32UI }
    }
}

/// The internal formats image units accept (GL 4.6 table 8.33).
pub(crate) const IMAGE_UNIT_FORMATS: &[GLenum] = &[
    GL_RGBA32F,
    GL_RGBA16F,
    GL_RG32F,
    GL_RG16F,
    GL_R11F_G11F_B10F,
    GL_R32F,
    GL_R16F,
    GL_RGBA32UI,
    GL_RGBA16UI,
    GL_RGB10_A2UI,
    GL_RGBA8UI,
    GL_RG32UI,
    GL_RG16UI,
    GL_RG8UI,
    GL_R32UI,
    GL_R16UI,
    GL_R8UI,
    GL_RGBA32I,
    GL_RGBA16I,
    GL_RGBA8I,
    GL_RG32I,
    GL_RG16I,
    GL_RG8I,
    GL_R32I,
    GL_R16I,
    GL_R8I,
    GL_RGBA16,
    GL_RGB10_A2,
    GL_RGBA8,
    GL_RG16,
    GL_RG8,
    GL_R16,
    GL_R8,
    GL_RGBA16_SNORM,
    GL_RGBA8_SNORM,
    GL_RG16_SNORM,
    GL_RG8_SNORM,
    GL_R16_SNORM,
    GL_R8_SNORM,
];

/// How a command names its texture: through the binding point of the active unit or directly (DSA).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TexRef {
    /// The texture bound to this target on the active unit (cube face targets resolve to the cube map). The
    /// default texture (name 0) is used when none is bound.
    Bound(GLenum),
    /// The texture bound to this target on this unit (what the draw path samples), else the default texture.
    Unit(usize, GLenum),
    /// The texture with this name (`GL_INVALID_OPERATION` when it is not a texture object or was never bound).
    Named(u32),
}

impl Context {
    /// Runs `f` on the texture `r` names, with the context (stream, adapter, state) at hand: the lookup the other
    /// subsystems use. The share group's lock is held while `f` runs: `f` must not call anything that locks it
    /// (buffer helpers such as `pixel_unpack_data`, `buffer_written_by_gpu`, `write_buffer_bytes`).
    ///
    /// Errors: `GL_INVALID_ENUM` for a bad target, `GL_INVALID_OPERATION` for a name that is no texture.
    pub(crate) fn with_texture<R>(
        &mut self,
        r: TexRef,
        cmd: &str,
        f: impl FnOnce(&mut Context, &mut Texture) -> GlResult<R>,
    ) -> GlResult<R> {
        match r {
            TexRef::Named(name) => {
                let share = self.share_ref();
                let mut t = share.lock();
                match t.textures.get_mut(name).filter(|t| t.target != 0) {
                    Some(tex) => f(self, tex),
                    None => Err(GlError::invalid_operation(format!("{cmd}: {name} is not a texture object"))),
                }
            }
            TexRef::Bound(target) => self.with_bound_texture(self.textures.active, target, cmd, f),
            TexRef::Unit(unit, target) => self.with_bound_texture(unit, target, cmd, f),
        }
    }

    /// [`Context::with_texture`] of the texture bound to `target` on `unit` (the default texture when none is).
    fn with_bound_texture<R>(
        &mut self,
        unit: usize,
        target: GLenum,
        cmd: &str,
        f: impl FnOnce(&mut Context, &mut Texture) -> GlResult<R>,
    ) -> GlResult<R> {
        let target = if is_cube_face(target) { GL_TEXTURE_CUBE_MAP } else { target };
        if !is_texture_target(target) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid texture target 0x{target:04X}")));
        }
        let name = self.textures.bound_name(unit, target);
        if name != 0 {
            let share = self.share_ref();
            let mut t = share.lock();
            if let Some(tex) = t.textures.get_mut(name) {
                return f(self, tex);
            }
        }
        if !self.attribs.default_textures {
            return Err(GlError::invalid_operation(format!("{cmd}: no texture is bound")));
        }
        // The default texture lives in this context: detach it so that `f` can borrow the context too.
        let mut tex = self.textures.defaults.remove(&target).unwrap_or_else(|| Texture::new(0, target));
        let r = f(self, &mut tex);
        self.textures.defaults.insert(target, tex);
        r
    }

    /// Whether binding / using a name that was never generated creates the texture (compatibility profile, ES).
    fn texture_may_bind_unreserved(&self) -> bool {
        self.legacy_formats()
    }

    /// `glActiveTexture`.
    pub fn active_texture(&mut self, texture: GLenum) -> GlResult<()> {
        let unit = texture.wrapping_sub(GL_TEXTURE0) as usize;
        if texture < GL_TEXTURE0 || unit >= MAX_TEXTURE_UNITS {
            return Err(GlError::invalid_enum("glActiveTexture: invalid unit"));
        }
        self.textures.active = unit;
        Ok(())
    }

    /// `glGenTextures`: names with their (unbound) objects.
    pub fn gen_textures(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glGenTextures: n < 0"))?;
        let mut t = self.share.lock();
        let names = t.textures.gen_names(n);
        for &name in &names {
            t.textures.insert(name, Texture::new(name, 0));
        }
        Ok(names)
    }

    /// `glCreateTextures`: names with objects of `target`.
    pub fn create_textures(&mut self, target: GLenum, n: i32) -> GlResult<Vec<u32>> {
        if !is_texture_target(target) {
            return Err(GlError::invalid_enum("glCreateTextures: invalid target"));
        }
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glCreateTextures: n < 0"))?;
        let mut t = self.share.lock();
        let names = t.textures.gen_names(n);
        for &name in &names {
            t.textures.insert(name, Texture::new(name, target));
        }
        Ok(names)
    }

    /// `glDeleteTextures`: unbinds the textures from this context and releases their GPU memory once the recorded
    /// work is submitted. Storage shared with texture views lives until the last of them is deleted. Other contexts
    /// of the share group keep stale names (a lookup that finds no object behaves as unbound). Framebuffer
    /// attachments of deleted textures are the framebuffer code's to drop (it sees the name vanish).
    pub fn delete_textures(&mut self, names: &[u32]) {
        let share = self.share_ref();
        let mut t = share.lock();
        for &name in names.iter().filter(|&&n| n != 0) {
            let Some(tex) = t.textures.remove(name) else { continue };
            self.textures.unbind_texture(name);
            // (Other contexts of the share group drop theirs when they next make a mirror.)
            self.retain_image_mirrors(|n, _| n != name);
            self.bindless_texture_deleted(name);
            crate::framebuffers::on_texture_deleted(self, name);
            // A framebuffer that is not bound keeps the deleted texture attached (and alive).
            if self.attached_anywhere(|a| matches!(a, crate::framebuffers::Attachment::Texture { name: n, .. } if *n == name)) {
                let key = t.new_zombie_key(name);
                self.rekey_attachments(true, name, key);
                t.zombie_textures.insert(key, tex);
            } else {
                self.release_deleted_texture(&t, tex);
            }
        }
    }

    /// Releases the GPU objects of a deleted texture (`t`: the share group's tables without it).
    pub(crate) fn release_deleted_texture(&mut self, t: &crate::ShareTables, mut tex: Texture) {
        // `texture_refs` counts the users of a shared GPU texture: no scan of the tables.
        if tex.storage_id().is_some_and(|g| !t.texture_refs.release_user(g)) {
            // A view (or its parent) still uses the storage: only this texture's own views go.
            tex.release_views(&mut self.stream);
            tex.gpu = None;
            tex.alias = None;
        } else {
            tex.view_of = None;
            tex.release(&mut self.stream);
        }
    }

    /// `glIsTexture`: true for names bound at least once.
    pub fn is_texture(&self, name: u32) -> bool {
        self.share.lock().textures.get(name).is_some_and(|t| t.target != 0)
    }

    /// `glBindTexture`.
    pub fn bind_texture(&mut self, target: GLenum, name: u32) -> GlResult<()> {
        if !is_texture_target(target) {
            return Err(GlError::invalid_enum(format!("glBindTexture: invalid target 0x{target:04X}")));
        }
        let unit = self.textures.active;
        if name == 0 {
            self.textures.set_bound(unit, target, 0);
            return Ok(());
        }
        let unreserved = self.texture_may_bind_unreserved();
        let mut t = self.share.lock();
        if !t.textures.is_object(name) {
            if unreserved && !t.textures.is_name(name) {
                t.textures.reserve(name);
                t.textures.insert(name, Texture::new(name, 0));
            } else {
                return Err(GlError::invalid_operation(format!("glBindTexture: {name} is not a texture name")));
            }
        }
        let tex = t.textures.get_mut(name).expect("checked above");
        if tex.target != 0 && tex.target != target {
            return Err(GlError::invalid_operation("glBindTexture: texture was previously bound to a different target"));
        }
        if tex.target == 0 {
            tex.init_target(target);
        }
        drop(t);
        self.textures.set_bound(unit, target, name);
        Ok(())
    }

    /// The target of an existing, bound-once texture, or `GL_INVALID_OPERATION`.
    fn texture_target_of(&self, name: u32, cmd: &str) -> GlResult<GLenum> {
        match self.share.lock().textures.get(name) {
            Some(t) if t.target != 0 => Ok(t.target),
            _ => Err(GlError::invalid_operation(format!("{cmd}: {name} is not a texture object with a target"))),
        }
    }

    /// `glBindTextureUnit`.
    pub fn bind_texture_unit(&mut self, unit: u32, texture: u32) -> GlResult<()> {
        if unit as usize >= MAX_TEXTURE_UNITS {
            return Err(GlError::invalid_value("glBindTextureUnit: invalid unit"));
        }
        if texture == 0 {
            self.textures.clear_unit(unit as usize);
            return Ok(());
        }
        let target = self.texture_target_of(texture, "glBindTextureUnit")?;
        self.textures.set_bound(unit as usize, target, texture);
        Ok(())
    }

    /// `glBindTextures`: invalid entries are skipped with their error (the first is returned).
    pub fn bind_textures(&mut self, first: u32, count: i32, textures: Option<&[u32]>) -> GlResult<()> {
        let count = usize::try_from(count).map_err(|_| GlError::invalid_value("glBindTextures: negative count"))?;
        if first as usize + count > MAX_TEXTURE_UNITS {
            return Err(GlError::invalid_operation("glBindTextures: first + count exceeds GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS"));
        }
        for i in 0..count {
            let unit = first as usize + i;
            let name = textures.and_then(|t| t.get(i)).copied().unwrap_or(0);
            if name == 0 {
                self.textures.clear_unit(unit);
                continue;
            }
            match self.texture_target_of(name, "glBindTextures") {
                Ok(target) => self.textures.set_bound(unit, target, name),
                Err(e) => self.error(e),
            }
        }
        // Invalid entries recorded their errors one by one.
        Ok(())
    }

    /// `glBindImageTexture`.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_image_texture(&mut self, unit: u32, texture: u32, level: i32, layered: bool, layer: i32, access: GLenum, format: GLenum) -> GlResult<()> {
        let cmd = "glBindImageTexture";
        if unit as usize >= MAX_IMAGE_UNITS {
            return Err(GlError::invalid_value(format!("{cmd}: invalid unit")));
        }
        if texture != 0 && !self.share.lock().textures.is_object(texture) {
            return Err(GlError::invalid_value(format!("{cmd}: {texture} is not a texture object")));
        }
        if level < 0 || layer < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative level or layer")));
        }
        if !matches!(access, GL_READ_ONLY | GL_WRITE_ONLY | GL_READ_WRITE) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid access")));
        }
        if !IMAGE_UNIT_FORMATS.contains(&format) {
            return Err(GlError::invalid_value(format!("{cmd}: format is not an image unit format")));
        }
        if self.is_native_es() && texture != 0 {
            let t = self.share.lock();
            let tex = t.textures.get(texture).expect("checked above");
            if !tex.immutable && tex.target != GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_operation(format!("{cmd}: texture is not immutable")));
            }
        }
        self.textures.images[unit as usize] = ImageUnit { texture, level, layered, layer, access, format };
        Ok(())
    }

    /// `glBindImageTextures`: invalid entries are skipped with their error recorded.
    pub fn bind_image_textures(&mut self, first: u32, count: i32, textures: Option<&[u32]>) -> GlResult<()> {
        let cmd = "glBindImageTextures";
        let count = usize::try_from(count).map_err(|_| GlError::invalid_value(format!("{cmd}: negative count")))?;
        if first as usize + count > MAX_IMAGE_UNITS {
            return Err(GlError::invalid_operation(format!("{cmd}: first + count exceeds GL_MAX_IMAGE_UNITS")));
        }
        for i in 0..count {
            let unit = first as usize + i;
            let name = textures.and_then(|t| t.get(i)).copied().unwrap_or(0);
            if name == 0 {
                self.textures.images[unit] = self.textures.unbound_image;
                continue;
            }
            let l0 = {
                let t = self.share.lock();
                t.textures.get(name).map(|tex| {
                    if tex.target == GL_TEXTURE_BUFFER {
                        tex.buffer.map(|b| (1u32, 1u32, 1u32, b.internal_format))
                    } else {
                        tex.level_info(0).map(|l| (l.width, l.height, l.depth, l.internal_format))
                    }
                })
            };
            let err = match l0 {
                None => Some(GlError::invalid_operation(format!("{cmd}: {name} is not a texture object"))),
                Some(None) => Some(GlError::invalid_operation(format!("{cmd}: level 0 of texture {name} has no image unit format"))),
                Some(Some((_, _, _, f))) if !IMAGE_UNIT_FORMATS.contains(&f) => {
                    Some(GlError::invalid_operation(format!("{cmd}: level 0 of texture {name} has no image unit format")))
                }
                Some(Some((w, h, d, _))) if w == 0 || h == 0 || d == 0 => {
                    Some(GlError::invalid_operation(format!("{cmd}: level 0 of texture {name} has a zero dimension")))
                }
                Some(Some((_, _, _, f))) => {
                    self.textures.images[unit] =
                        ImageUnit { texture: name, level: 0, layered: true, layer: 0, access: GL_READ_WRITE, format: f };
                    None
                }
            };
            if let Some(e) = err {
                self.error(e);
            }
        }
        Ok(())
    }

    /// The image unit state (`glGetIntegeri_v(GL_IMAGE_BINDING_*)`).
    pub fn image_unit(&self, unit: u32) -> Option<ImageUnit> {
        self.textures.images.get(unit as usize).copied()
    }
}

/// `glGetIntegeri_v(GL_IMAGE_BINDING_*, unit)`.
pub(crate) fn image_unit_state(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    if !matches!(
        pname,
        GL_IMAGE_BINDING_NAME | GL_IMAGE_BINDING_LEVEL | GL_IMAGE_BINDING_LAYERED | GL_IMAGE_BINDING_LAYER | GL_IMAGE_BINDING_ACCESS | GL_IMAGE_BINDING_FORMAT
    ) {
        return None;
    }
    let Some(u) = ctx.image_unit(index) else {
        return Some(Err(GlError::invalid_value("glGetIntegeri_v: image unit out of range")));
    };
    let v = match pname {
        GL_IMAGE_BINDING_NAME => Value::Int(i64::from(u.texture)),
        GL_IMAGE_BINDING_LEVEL => Value::Int(i64::from(u.level)),
        GL_IMAGE_BINDING_LAYERED => Value::Bool(u.layered),
        GL_IMAGE_BINDING_LAYER => Value::Int(i64::from(u.layer)),
        GL_IMAGE_BINDING_ACCESS => Value::Enum(u.access),
        _ => Value::Enum(u.format),
    };
    Some(Ok(Values::new(&[v])))
}
