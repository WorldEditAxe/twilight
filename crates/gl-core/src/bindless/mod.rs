//! ARB_bindless_texture: texture and image handles (port of `src/gl/context-bindless.ts`; the per-draw tables are in
//! `draw.rs`).
//!
//! Handles are 64-bit values naming a texture (with its own or a sampler object's sampler state) or a texture image
//! (level, layer, format). Creating one makes the referenced state immutable; a handle must be resident to be used.
//! Handle values: hi word 0x4f (textures) / 0x4e (images), lo word a serial number.

mod draw;

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::enums::*;
use crate::textures::{ImageUnit, IMAGE_UNIT_FORMATS};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

const TEX_HI: u64 = 0x4f;
const IMG_HI: u64 = 0x4e;
const TWO32: u64 = 1 << 32;

/// What a handle names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HandleKind {
    Texture,
    Image,
}

/// A texture or image handle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Handle {
    pub kind: HandleKind,
    pub value: u64,
    pub texture: u32,
    /// Texture handles: the sampler object (0: the texture's own sampler state).
    pub sampler: u32,
    pub resident: bool,
    /// Image handles.
    pub level: i32,
    pub layered: bool,
    pub layer: i32,
    pub format: GLenum,
    pub access: GLenum,
}

/// Bindless state of a context.
#[derive(Debug, Default)]
pub(crate) struct BindlessState {
    pub handles: BTreeMap<u64, Handle>,
    serial: u64,
    /// Textures / samplers a handle references (their state is immutable from then on).
    pub locked_textures: HashSet<u32>,
    pub locked_samplers: HashSet<u32>,
    /// The virtual texture / image units of the draw-time dispatch tables (units >= `BINDLESS_UNIT_BASE`).
    pub vtex: HashMap<i64, (GLenum, u32)>,
    pub vsampler: HashMap<i64, u32>,
    pub vimage: HashMap<i64, ImageUnit>,
}

impl BindlessState {
    /// The virtual unit's texture for `target` (0: none).
    pub(crate) fn virtual_texture(&self, unit: i64, target: GLenum) -> u32 {
        match self.vtex.get(&unit) {
            Some(&(t, name)) if t == target => name,
            _ => 0,
        }
    }
}

impl Context {
    /// Drops the handles of deleted textures, and the non-resident handles of deleted samplers (TS
    /// `onTextureDeleted` / `onSamplerDeleted`, which the Rust texture code has no hook for: applied lazily).
    pub(crate) fn bindless_prune(&mut self) {
        if self.ext.bindless.handles.is_empty() {
            return;
        }
        let share = self.share_ref();
        let t = share.lock();
        self.ext.bindless.handles.retain(|_, h| {
            t.textures.is_object(h.texture) && (h.kind != HandleKind::Texture || h.sampler == 0 || h.resident || t.samplers.is_object(h.sampler))
        });
    }

    fn texture_handle(&mut self, f: &str, texture: u32, sampler: Option<u32>) -> GlResult<u64> {
        self.bindless_prune();
        let share = self.share_ref();
        let t = share.lock();
        let Some(tex) = t.textures.get(texture).filter(|_| texture != 0) else {
            return Err(GlError::invalid_value(format!("{f}: invalid texture")));
        };
        let s = match sampler {
            Some(n) => Some(t.samplers.get(n).ok_or_else(|| GlError::invalid_value(format!("{f}: invalid sampler")))?),
            None => None,
        };
        let params = s.map_or(&tex.params, |s| &s.params);
        let complete = if tex.target == GL_TEXTURE_BUFFER { tex.buffer.is_some() } else { tex.format.is_some() && tex.is_complete_with_sampler(s.map(|s| &s.params)) };
        if !complete {
            return Err(GlError::invalid_operation(format!("{f}: the texture is not complete")));
        }
        // The border color is one of the four allowed values.
        let [r, g, b, a] = params.border_color;
        if !(r == g && g == b && (r == 0.0 || r == 1.0) && (a == 0.0 || a == 1.0)) {
            return Err(GlError::invalid_operation(format!("{f}: the border color is not (0,0,0,0), (0,0,0,1), (1,1,1,0) or (1,1,1,1)")));
        }
        drop(t);
        let sname = sampler.unwrap_or(0);
        let b = &mut self.ext.bindless;
        if let Some(h) = b.handles.values().find(|h| h.kind == HandleKind::Texture && h.texture == texture && h.sampler == sname) {
            return Ok(h.value);
        }
        b.serial += 1;
        let value = TEX_HI * TWO32 + 0x10000 + b.serial;
        b.handles.insert(value, Handle { kind: HandleKind::Texture, value, texture, sampler: sname, resident: false, level: 0, layered: false, layer: 0, format: 0, access: GL_READ_WRITE });
        b.locked_textures.insert(texture);
        if sname != 0 {
            b.locked_samplers.insert(sname);
        }
        Ok(value)
    }

    /// `glGetTextureHandleARB`.
    pub fn get_texture_handle(&mut self, texture: u32) -> GlResult<u64> {
        self.texture_handle("glGetTextureHandleARB", texture, None)
    }

    /// `glGetTextureSamplerHandleARB`.
    pub fn get_texture_sampler_handle(&mut self, texture: u32, sampler: u32) -> GlResult<u64> {
        self.texture_handle("glGetTextureSamplerHandleARB", texture, Some(sampler))
    }

    fn handle_of(&mut self, f: &str, handle: u64, kind: HandleKind) -> GlResult<u64> {
        self.bindless_prune();
        match self.ext.bindless.handles.get(&handle) {
            Some(h) if h.kind == kind => Ok(handle),
            _ => Err(GlError::invalid_operation(format!("{f}: invalid handle"))),
        }
    }

    /// `glMakeTextureHandleResidentARB` / `glMakeTextureHandleNonResidentARB`.
    pub fn make_texture_handle_resident(&mut self, handle: u64, resident: bool) -> GlResult<()> {
        let f = if resident { "glMakeTextureHandleResidentARB" } else { "glMakeTextureHandleNonResidentARB" };
        let key = self.handle_of(f, handle, HandleKind::Texture)?;
        self.set_resident(f, key, resident)?;
        if !resident {
            // A handle whose sampler was deleted lives only while resident.
            self.bindless_prune();
        }
        Ok(())
    }

    fn set_resident(&mut self, f: &str, key: u64, resident: bool) -> GlResult<()> {
        let Some(h) = self.ext.bindless.handles.get_mut(&key) else { return Ok(()) };
        if h.resident == resident {
            return Err(GlError::invalid_operation(if resident {
                format!("{f}: the handle is already resident")
            } else {
                format!("{f}: the handle is not resident")
            }));
        }
        h.resident = resident;
        Ok(())
    }

    /// `glIsTextureHandleResidentARB`.
    pub fn is_texture_handle_resident(&mut self, handle: u64) -> GlResult<bool> {
        let key = self.handle_of("glIsTextureHandleResidentARB", handle, HandleKind::Texture)?;
        Ok(self.ext.bindless.handles.get(&key).is_some_and(|h| h.resident))
    }

    /// `glGetImageHandleARB`.
    pub fn get_image_handle(&mut self, texture: u32, level: i32, layered: bool, layer: i32, format: GLenum) -> GlResult<u64> {
        const F: &str = "glGetImageHandleARB";
        self.bindless_prune();
        let share = self.share_ref();
        let t = share.lock();
        let Some(tex) = t.textures.get(texture).filter(|_| texture != 0) else {
            return Err(GlError::invalid_value(format!("{F}: invalid texture")));
        };
        let nlevels = i64::from(if tex.levels > 0 { tex.levels } else { tex.level_info.len() as u32 }).max(1);
        if level < 0 || i64::from(level) >= nlevels {
            return Err(GlError::invalid_value(format!("{F}: invalid level")));
        }
        let layers = match tex.target {
            GL_TEXTURE_3D => i64::from((tex.depth >> level.min(31)).max(1)),
            GL_TEXTURE_CUBE_MAP => 6,
            _ => i64::from(tex.depth.max(1)),
        };
        if layer < 0 || (layer > 0 && i64::from(layer) >= layers) {
            return Err(GlError::invalid_value(format!("{F}: invalid layer")));
        }
        if !IMAGE_UNIT_FORMATS.contains(&format) {
            return Err(GlError::invalid_value(format!("{F}: format is not an image unit format")));
        }
        if tex.format.is_none() || (tex.target != GL_TEXTURE_BUFFER && !tex.is_complete(&tex.params)) {
            return Err(GlError::invalid_operation(format!("{F}: the texture is not complete")));
        }
        let layered_target = matches!(
            tex.target,
            GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_3D | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
        );
        if layered && !layered_target {
            return Err(GlError::invalid_operation(format!("{F}: the texture is not layered")));
        }
        drop(t);
        let b = &mut self.ext.bindless;
        if let Some(h) = b.handles.values().find(|h| {
            h.kind == HandleKind::Image && h.texture == texture && h.level == level && h.layered == layered && h.layer == layer && h.format == format
        }) {
            return Ok(h.value);
        }
        b.serial += 1;
        let value = IMG_HI * TWO32 + 0x10000 + b.serial;
        b.handles.insert(value, Handle { kind: HandleKind::Image, value, texture, sampler: 0, resident: false, level, layered, layer, format, access: GL_READ_WRITE });
        b.locked_textures.insert(texture);
        Ok(value)
    }

    /// `glMakeImageHandleResidentARB`.
    pub fn make_image_handle_resident(&mut self, handle: u64, access: GLenum) -> GlResult<()> {
        const F: &str = "glMakeImageHandleResidentARB";
        if access != GL_READ_ONLY && access != GL_WRITE_ONLY && access != GL_READ_WRITE {
            return Err(GlError::invalid_enum(format!("{F}: invalid access")));
        }
        let key = self.handle_of(F, handle, HandleKind::Image)?;
        self.set_resident(F, key, true)?;
        if let Some(h) = self.ext.bindless.handles.get_mut(&key) {
            h.access = access;
        }
        Ok(())
    }

    /// `glMakeImageHandleNonResidentARB`.
    pub fn make_image_handle_non_resident(&mut self, handle: u64) -> GlResult<()> {
        const F: &str = "glMakeImageHandleNonResidentARB";
        let key = self.handle_of(F, handle, HandleKind::Image)?;
        self.set_resident(F, key, false)
    }

    /// `glIsImageHandleResidentARB`.
    pub fn is_image_handle_resident(&mut self, handle: u64) -> GlResult<bool> {
        let key = self.handle_of("glIsImageHandleResidentARB", handle, HandleKind::Image)?;
        Ok(self.ext.bindless.handles.get(&key).is_some_and(|h| h.resident))
    }

    /// Whether a bindless handle references texture `name` (its state is immutable; TS `bindlessLocked`). The
    /// parameter, image, compressed image, copy and buffer texture commands fail with `GL_INVALID_OPERATION`.
    pub fn texture_bindless_locked(&self, name: u32) -> bool {
        name != 0 && self.ext.bindless.handles.values().any(|h| h.texture == name)
    }

    /// Whether a texture handle references sampler object `name`.
    pub fn sampler_bindless_locked(&self, name: u32) -> bool {
        name != 0 && self.ext.bindless.handles.values().any(|h| h.kind == HandleKind::Texture && h.sampler == name)
    }

    /// Whether a handle references a buffer texture whose data store is buffer `name` (`textures`: the share
    /// group's texture table, for callers that hold its lock).
    pub(crate) fn buffer_bindless_locked(&self, textures: &crate::ObjectTable<crate::textures::Texture>, name: u32) -> bool {
        name != 0
            && self.ext.bindless.handles.values().any(|h| textures.get(h.texture).and_then(|t| t.buffer.as_ref()).is_some_and(|b| b.buffer == name))
    }

    /// A texture was deleted: its handles go away (TS `onTextureDeleted`).
    pub(crate) fn bindless_texture_deleted(&mut self, name: u32) {
        self.ext.bindless.handles.retain(|_, h| h.texture != name);
        self.ext.bindless.locked_textures.remove(&name);
    }

    /// A sampler was deleted: its non-resident handles go away (TS `onSamplerDeleted`).
    pub(crate) fn bindless_sampler_deleted(&mut self, name: u32) {
        self.ext.bindless.handles.retain(|_, h| h.kind != HandleKind::Texture || h.sampler != name || h.resident);
        self.ext.bindless.locked_samplers.remove(&name);
    }

    /// `glUniformHandleui64{,v}ARB` / `glProgramUniformHandleui64{,v}ARB` on program `program`: writes handle values
    /// into bindless sampler / image uniforms (ARB_bindless_texture section 2.14.x).
    pub fn uniform_handles(&mut self, program: u32, location: i32, count: i32, values: &[u64], f: &str) -> GlResult<()> {
        if location == -1 {
            return Ok(());
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let Some(p) = t.program_opt_mut(program) else { return Ok(()) };
        let Some(layout) = p.layout.as_ref().filter(|_| p.link_status) else {
            return Err(GlError::invalid_operation(format!("{f}: program not linked")));
        };
        let li = usize::try_from(location).ok().and_then(|l| layout.locations.get(l).copied().flatten());
        let Some(li) = li else {
            if layout.inactive_locations.as_ref().is_some_and(|s| s.contains(&i64::from(location))) {
                return Ok(());
            }
            return Err(GlError::invalid_operation(format!("{f}: invalid location {location}")));
        };
        let Some(u) = layout.uniforms.get(li.uniform as usize) else {
            return Err(GlError::invalid_operation(format!("{f}: invalid location {location}")));
        };
        let bindless = match &u.ty {
            gl_shader::types::GType::Sampler(s) => s.bh,
            gl_shader::types::GType::Image(i) => i.bh,
            _ => false,
        };
        if !bindless {
            return Err(GlError::invalid_operation(format!("{f}: '{}' is not a bindless sampler or image uniform", u.name)));
        }
        if count < 0 {
            return Err(GlError::invalid_value(format!("{f}: negative count")));
        }
        if count > 1 && u.size == 1 && !u.name.ends_with(']') {
            return Err(GlError::invalid_operation(format!("{f}: count > 1 for a non-array uniform")));
        }
        let n = i64::from(count).min(u.size - li.element).max(0) as usize;
        let n = n.min(values.len());
        let (base, size, stride, element) = (u.offset, u.size, u.array_stride, li.element);
        for (k, v) in values.iter().take(n).enumerate() {
            let off = base + (element + k as i64) * if size > 1 { stride } else { 0 };
            let Ok(off) = usize::try_from(off) else { continue };
            if let Some(dst) = p.uniform_data.get_mut(off..off + 8) {
                dst[..4].copy_from_slice(&(*v as u32).to_le_bytes());
                dst[4..].copy_from_slice(&((*v >> 32) as u32).to_le_bytes());
            }
        }
        p.uniform_version += 1;
        Ok(())
    }

    /// `glVertexAttribL1ui64ARB`: read as a uvec2 (a bindless handle) by the vertex stage.
    pub fn vertex_attrib_l1_ui64(&mut self, index: u32, x: u64) -> GlResult<()> {
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value("glVertexAttribL1ui64ARB: invalid index"));
        }
        self.set_attrib_uint(index, &[x as u32, (x >> 32) as u32], 2)
    }

    /// `glGetVertexAttribLui64vARB`: the two 64-bit halves of the current value.
    pub fn get_vertex_attrib_lui64(&mut self, index: u32, pname: GLenum) -> GlResult<[u64; 2]> {
        const F: &str = "glGetVertexAttribLui64vARB";
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{F}: invalid index")));
        }
        if pname != GL_CURRENT_VERTEX_ATTRIB {
            return Err(GlError::invalid_enum(format!("{F}: invalid pname")));
        }
        let w = match self.current_attrib(index as usize) {
            crate::vertex::CurrentAttrib::Uint(w) => w,
            // A three or four component 64-bit integer value (`vertex_attrib_l_64_wide`): its bit patterns.
            crate::vertex::CurrentAttrib::Double(d) => return Ok([d[0].to_bits(), d[1].to_bits()]),
            _ => [0; 4],
        };
        Ok([u64::from(w[0]) | (u64::from(w[1]) << 32), u64::from(w[2]) | (u64::from(w[3]) << 32)])
    }
}
