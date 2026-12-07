//! Lock-free lookups of the objects units and bindings refer to, for code that already holds the share group's
//! lock (`let share = self.share_ref(); let t = share.lock();`): the texture and sampler state of a unit, image
//! units, indexed buffer bindings. Ports `unitTexture`, `textureRoot` and the `samplerUnits` / `imageUnits` /
//! `*BufferBindings` accesses of the TS draw path.

use crate::buffers::{Buffer, IndexedBinding};
use crate::enums::*;
use crate::share::ShareTables;
use crate::textures::{ImageUnit, Texture, TextureParams};
use crate::types::GLenum;
use crate::Context;

/// The root of a texture view chain: the texture a `glTextureView` texture views (TS `textureRoot`).
pub(crate) fn texture_root<'a>(t: &'a ShareTables, tex: &'a Texture) -> &'a Texture {
    match tex.view_of {
        Some(v) => t.attached_texture(v.parent).unwrap_or(tex),
        None => tex,
    }
}

impl Context {
    /// The texture object `unit` uses for `target`: the bound one, else the default texture (TS `unitTexture`).
    pub(crate) fn unit_texture<'a>(&'a self, t: &'a ShareTables, unit: i64, target: GLenum) -> Option<&'a Texture> {
        // ARB_bindless_texture: the virtual units of the dispatch tables.
        if unit >= gl_shader::types_layout::BINDLESS_UNIT_BASE {
            return t.textures.get(self.ext.bindless.virtual_texture(unit, target));
        }
        let unit = usize::try_from(unit).ok()?;
        let name = self.textures.bound_name(unit, target);
        if name != 0 {
            if let Some(tex) = t.textures.get(name) {
                return Some(tex);
            }
        }
        self.textures.defaults.get(&target)
    }

    /// The sampler state of the sampler object bound to `unit` (TS `samplerUnits[unit]?.params`).
    pub(crate) fn unit_sampler_params<'a>(&'a self, t: &'a ShareTables, unit: i64) -> Option<&'a TextureParams> {
        if unit >= gl_shader::types_layout::BINDLESS_UNIT_BASE {
            let name = self.ext.bindless.vsampler.get(&unit).copied().unwrap_or(0);
            return if name == 0 { None } else { t.samplers.get(name).map(|s| &s.params) };
        }
        let name = self.textures.sampler_name(usize::try_from(unit).ok()?);
        if name == 0 {
            return None;
        }
        t.samplers.get(name).map(|s| &s.params)
    }

    /// The image unit state (TS `imageUnits[unit]`).
    pub(crate) fn image_unit_at(&self, unit: i64) -> Option<ImageUnit> {
        if unit >= gl_shader::types_layout::BINDLESS_UNIT_BASE {
            return self.virtual_image_unit(unit);
        }
        self.textures.images.get(usize::try_from(unit).ok()?).copied()
    }

    /// The texture bound to image unit `unit`, if any.
    pub(crate) fn image_unit_texture<'a>(&'a self, t: &'a ShareTables, unit: i64) -> Option<(&'a Texture, ImageUnit)> {
        let u = self.image_unit_at(unit)?;
        if u.texture == 0 {
            return None;
        }
        t.textures.get(u.texture).map(|tex| (tex, u))
    }

    /// An indexed buffer binding with its buffer (TS `uniformBufferBindings[i]` and friends): `None` when nothing
    /// is bound or the buffer object is gone.
    pub(crate) fn indexed_buffer<'a>(&'a self, t: &'a ShareTables, target: GLenum, index: i64) -> Option<(IndexedBinding, &'a Buffer)> {
        let b = self.indexed_binding_raw(target, u32::try_from(index).ok()?)?;
        t.buffers.get(b.name).map(|buf| (b, buf))
    }

    /// The buffer bound to a generic binding point.
    pub(crate) fn generic_buffer<'a>(&'a self, t: &'a ShareTables, target: GLenum) -> Option<(u32, &'a Buffer)> {
        let name = self.bound_buffer_name_raw(target);
        if name == 0 {
            return None;
        }
        t.buffers.get(name).map(|b| (name, b))
    }

    /// Whether the TS `warn`s of the draw path print (they do nothing: drivers report through `glGetError` and the
    /// debug log, and the engine is silent otherwise).
    pub(crate) fn warn(&self, _message: &str) {}

    /// The `GL_TEXTURE_CUBE_MAP_SEAMLESS` state of the context (OpenGL ES always filters cube maps seamlessly).
    pub(crate) fn cube_seamless_global(&self) -> bool {
        self.attribs.profile == crate::Profile::Es || self.state.enabled(GL_TEXTURE_CUBE_MAP_SEAMLESS) == Some(true)
    }
}
