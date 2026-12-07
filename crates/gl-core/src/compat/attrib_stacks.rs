//! Attribute stacks (GL 4.6 compatibility section 21.6): `glPushAttrib` / `glPopAttrib`, `glPushClientAttrib` /
//! `glPopClientAttrib` and the EXT_direct_state_access client attribute defaults. Port of
//! `src/gl/compat/attrib-stacks.ts`.
//!
//! The TS registers save functions per mask bit and runs those of the pushed mask; here a push builds one snapshot
//! from the modules that own the state: the fixed-function groups ([`Context::ff_save_attrib`]), the legacy groups
//! ([`Context::save_legacy_attrib`]) and the core groups (`attrib_core.rs`).

use super::attrib_core::CoreAttribSnapshot;
use super::ff_attrib::FfAttribSnapshot;
use super::legacy_state::LegacyAttribSnapshot;
use crate::buffers::Slot;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::state::PixelStore;
use crate::types::{GLbitfield, GLenum};
use crate::vertex::VertexArray;
use crate::{Context, GlError, GlResult};

/// `GL_MAX_ATTRIB_STACK_DEPTH` (TS `MAX_ATTRIB_STACK_DEPTH`).
pub const MAX_ATTRIB_STACK_DEPTH: usize = 16;
/// `GL_MAX_CLIENT_ATTRIB_STACK_DEPTH` (TS `MAX_CLIENT_ATTRIB_STACK_DEPTH`).
pub const MAX_CLIENT_ATTRIB_STACK_DEPTH: usize = 16;

/// One `glPushAttrib` entry.
struct AttribEntry {
    ff: FfAttribSnapshot,
    legacy: LegacyAttribSnapshot,
    imaging: super::ImagingAttribSnapshot,
    core: CoreAttribSnapshot,
    /// `GL_CURRENT_BIT`: the raster position state.
    raster: Option<super::raster_pos::RasterState>,
    /// `GL_ACCUM_BUFFER_BIT`: the accumulation clear value.
    accum: Option<[f64; 4]>,
    /// `GL_MULTISAMPLE_BIT_3DFX` (GL_3DFX_tbuffer): TBUFFER_WRITE_MASK_3DFX, part of the multisample group.
    tbuffer: Option<u32>,
    /// `GL_PIXEL_MODE_BIT`: the read framebuffer and its GL_READ_BUFFER.
    read_buffer: Option<(u32, GLenum)>,
    /// `GL_LIGHTING_BIT`: the provoking vertex convention (GL_PROVOKING_VERTEX).
    provoking: Option<GLenum>,
}

/// The saved `GL_CLIENT_PIXEL_STORE_BIT` group: both stores and the pixel buffer bindings.
struct PixelStoreSave {
    pack: PixelStore,
    unpack: PixelStore,
    pack_buffer: u32,
    unpack_buffer: u32,
}

/// The saved `GL_CLIENT_VERTEX_ARRAY_BIT` group.
struct VertexArraySave {
    /// The bound vertex array object name (0: the default one).
    bound: u32,
    vao: VertexArray,
    array_buffer: u32,
    restart: bool,
    restart_index: u32,
    /// `clientActiveTexture`.
    client_active_texture: usize,
}

/// One `glPushClientAttrib` entry.
struct ClientEntry {
    pixel: Option<PixelStoreSave>,
    vertex: Option<VertexArraySave>,
}

/// The attribute stacks of a context.
#[derive(Default)]
pub struct AttribStacks {
    attrib: Vec<AttribEntry>,
    client: Vec<ClientEntry>,
}

impl AttribStacks {
    /// `GL_ATTRIB_STACK_DEPTH`.
    pub fn attrib_depth(&self) -> usize {
        self.attrib.len()
    }

    /// `GL_CLIENT_ATTRIB_STACK_DEPTH`.
    pub fn client_depth(&self) -> usize {
        self.client.len()
    }
}

/// `glGet*` of the stack depths and limits (`None`: not one of them, or not a compatibility context).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let v = match pname {
        GL_MAX_ATTRIB_STACK_DEPTH => MAX_ATTRIB_STACK_DEPTH,
        GL_MAX_CLIENT_ATTRIB_STACK_DEPTH => MAX_CLIENT_ATTRIB_STACK_DEPTH,
        GL_ATTRIB_STACK_DEPTH => ctx.compat.attribs.attrib_depth(),
        GL_CLIENT_ATTRIB_STACK_DEPTH => ctx.compat.attribs.client_depth(),
        _ => return None,
    };
    if !ctx.is_compat() {
        return None;
    }
    Some(Ok(Values::new(&[Value::Int(v as i64)])))
}

impl Context {
    /// `glPushAttrib`.
    pub fn push_attrib(&mut self, mask: GLbitfield) -> GlResult<()> {
        self.compat_only("glPushAttrib")?;
        if self.compat.attribs.attrib.len() >= MAX_ATTRIB_STACK_DEPTH {
            return Err(GlError { code: GL_STACK_OVERFLOW, message: "glPushAttrib: attribute stack overflow".into() });
        }
        let entry = AttribEntry {
            ff: self.ff_save_attrib(mask),
            legacy: self.save_legacy_attrib(mask),
            imaging: self.save_imaging_attrib(mask),
            core: self.save_core_attrib(mask),
            raster: (mask & super::attrib_core::bits::CURRENT != 0).then(|| self.save_raster_attrib()),
            accum: (mask & super::attrib_core::bits::ACCUM_BUFFER != 0).then(|| self.save_accum_attrib()),
            tbuffer: (mask & GL_MULTISAMPLE_BIT_3DFX != 0).then_some(self.legacy_ff.tbuffer_mask),
            read_buffer: (mask & GL_PIXEL_MODE_BIT != 0).then(|| {
                let fb = self.framebuffers.read;
                (fb, self.framebuffers.get(fb).map_or(GL_NONE, |f| f.read_buffer))
            }),
            provoking: (mask & GL_LIGHTING_BIT != 0).then_some(self.state.raster.provoking_vertex),
        };
        self.compat.attribs.attrib.push(entry);
        Ok(())
    }

    /// `glPopAttrib`.
    pub fn pop_attrib(&mut self) -> GlResult<()> {
        self.compat_only("glPopAttrib")?;
        let Some(e) = self.compat.attribs.attrib.pop() else {
            return Err(GlError { code: GL_STACK_UNDERFLOW, message: "glPopAttrib: attribute stack underflow".into() });
        };
        self.ff_restore_attrib(&e.ff);
        self.restore_legacy_attrib(e.legacy);
        self.restore_imaging_attrib(e.imaging);
        self.restore_core_attrib(e.core);
        if let Some(r) = e.raster {
            self.restore_raster_attrib(r);
        }
        if let Some(c) = e.accum {
            self.restore_accum_attrib(c);
        }
        if let Some(m) = e.tbuffer {
            self.legacy_ff.tbuffer_mask = m;
        }
        if let Some((fb, buf)) = e.read_buffer {
            // (Skipped when the framebuffer was deleted in the meantime.)
            if let Some(f) = self.framebuffers.get_mut(fb) {
                f.read_buffer = buf;
            }
        }
        if let Some(p) = e.provoking {
            self.state.raster.provoking_vertex = p;
        }
        Ok(())
    }

    /// `glPushClientAttrib`.
    pub fn push_client_attrib(&mut self, mask: GLbitfield) -> GlResult<()> {
        self.compat_only("glPushClientAttrib")?;
        if self.compat.attribs.client.len() >= MAX_CLIENT_ATTRIB_STACK_DEPTH {
            return Err(GlError { code: GL_STACK_OVERFLOW, message: "glPushClientAttrib: client attribute stack overflow".into() });
        }
        let pixel = (mask & GL_CLIENT_PIXEL_STORE_BIT != 0).then(|| PixelStoreSave {
            pack: self.state.pack,
            unpack: self.state.unpack,
            pack_buffer: self.buffers.generic(Slot::PixelPack),
            unpack_buffer: self.buffers.generic(Slot::PixelUnpack),
        });
        let vertex = (mask & GL_CLIENT_VERTEX_ARRAY_BIT != 0).then(|| VertexArraySave {
            bound: self.vertex.bound,
            vao: self.vertex.current_vao().clone(),
            array_buffer: self.buffers.generic(Slot::Array),
            restart: self.state.enabled(GL_PRIMITIVE_RESTART) == Some(true),
            restart_index: self.state.raster.primitive_restart_index,
            // (The legacy client arrays and `primitiveRestartNV` are slots / a field of the cloned vertex array.)
            client_active_texture: self.compat.imm.client_active_texture,
        });
        self.compat.attribs.client.push(ClientEntry { pixel, vertex });
        Ok(())
    }

    /// `glPopClientAttrib`.
    pub fn pop_client_attrib(&mut self) -> GlResult<()> {
        self.compat_only("glPopClientAttrib")?;
        let Some(e) = self.compat.attribs.client.pop() else {
            return Err(GlError { code: GL_STACK_UNDERFLOW, message: "glPopClientAttrib: client attribute stack underflow".into() });
        };
        if let Some(p) = e.pixel {
            self.state.pack = p.pack;
            self.state.unpack = p.unpack;
            let (pack, unpack) = (self.live_buffer_name(p.pack_buffer), self.live_buffer_name(p.unpack_buffer));
            self.buffers.set_generic(Slot::PixelPack, pack);
            self.buffers.set_generic(Slot::PixelUnpack, unpack);
        }
        if let Some(v) = e.vertex {
            // APPLE_vertex_array_object: popping a vertex array object deleted in the meantime recreates it.
            if v.bound != 0 && self.vertex.vaos.get(v.bound).is_none() && self.compat.imm.apple_vaos.contains(&v.bound) {
                let mut fresh = VertexArray::new();
                fresh.ever_bound = true;
                self.vertex.vaos.insert(v.bound, fresh);
            }
            let alive = v.bound == 0 || self.vertex.vaos.get(v.bound).is_some();
            let name = if alive { v.bound } else { 0 };
            self.vertex.bound = name;
            if alive {
                if let Some(dst) = self.vertex.vao_mut(name) {
                    dst.attribs = v.vao.attribs;
                    dst.bindings = v.vao.bindings;
                    dst.element_buffer = v.vao.element_buffer;
                    dst.primitive_restart_nv = v.vao.primitive_restart_nv;
                }
            }
            self.compat.imm.client_active_texture = v.client_active_texture;
            let ab = self.live_buffer_name(v.array_buffer);
            self.buffers.set_generic(Slot::Array, ab);
            self.state.set_cap(GL_PRIMITIVE_RESTART, v.restart);
            self.state.raster.primitive_restart_index = v.restart_index;
        }
        Ok(())
    }

    /// Resets the client attribute groups of `mask` to their initial values (TS `clientAttribDefault`,
    /// `glClientAttribDefaultEXT`).
    pub(crate) fn client_attrib_default(&mut self, mask: GLbitfield) {
        if mask & GL_CLIENT_PIXEL_STORE_BIT != 0 {
            self.state.pack = PixelStore::default();
            self.state.unpack = PixelStore::default();
            self.buffers.set_generic(Slot::PixelPack, 0);
            self.buffers.set_generic(Slot::PixelUnpack, 0);
        }
        if mask & GL_CLIENT_VERTEX_ARRAY_BIT != 0 {
            let fresh = VertexArray::new();
            let v = self.vertex.current_vao_mut();
            v.attribs = fresh.attribs;
            v.bindings = fresh.bindings;
            v.element_buffer = 0;
            v.primitive_restart_nv = false;
            self.buffers.set_generic(Slot::Array, 0);
            self.state.set_cap(GL_PRIMITIVE_RESTART, false);
            self.state.raster.primitive_restart_index = 0;
            self.compat.imm.client_active_texture = 0;
        }
    }

    /// `glClientAttribDefaultEXT`.
    pub fn client_attrib_default_ext(&mut self, mask: GLbitfield) -> GlResult<()> {
        self.compat_only("glClientAttribDefaultEXT")?;
        self.client_attrib_default(mask);
        Ok(())
    }

    /// `glPushClientAttribDefaultEXT`: pushes the client attributes of `mask`, then resets them.
    pub fn push_client_attrib_default_ext(&mut self, mask: GLbitfield) -> GlResult<()> {
        self.compat_only("glPushClientAttribDefaultEXT")?;
        self.push_client_attrib(mask)?;
        self.client_attrib_default(mask);
        Ok(())
    }
}
