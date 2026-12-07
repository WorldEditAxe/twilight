//! Vertex arrays (GL 4.6 chapter 10): vertex array objects, attribute formats and bindings, the element buffer and
//! the current generic attribute values. Ports `src/gl/objects.ts` (`GLVertexArray`, `VertexAttrib`, `VertexBinding`,
//! `FF_ATTRIB`, `VAO_ATTRIB_SLOTS`, `MAX_VERTEX_ATTRIBS`) and the state fields of `context-base.ts`.
//!
//! * `arrays`: VAO commands, formats, bindings, divisors and the element buffer (`src/gl/vertex/arrays.ts`).
//! * `current`: current attribute values and the vertex attribute queries (`src/gl/vertex/current.ts`).
//!
//! VAOs are container objects: they live in the context ([`VertexState`]), not in the share group. Buffer
//! references are buffer *names*; a name whose object was deleted (through any context of the share group) reads as
//! unbound (see [`Context::live_buffer_name`]); a deleted buffer that an unbound VAO or transform feedback object still
//! refers to is kept alive under a hidden name (`keep_buffer_for_containers`). Deleting a buffer unbinds it from the current VAO of the deleting
//! context only (GL 4.6 section 5.1.2): [`Context::unbind_buffer_from_vertex_state`].

pub(crate) mod arrays;
mod current;
#[cfg(test)]
mod tests;

pub use current::CurrentAttrib;

#[cfg(test)]
use crate::context::Profile;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlResult, ObjectTable};

/// The first hidden name of a buffer kept alive by vertex arrays / transform feedback objects after `glDeleteBuffers`.
pub(crate) const KEPT_BUFFER_BASE: u32 = 0x7000_0000;

fn gpu_resource(b: gpu::BufferId) -> gpu::Resource {
    gpu::Resource::Buffer(b)
}

/// `GL_MAX_VERTEX_ATTRIBS` (and `GL_MAX_VERTEX_ATTRIB_BINDINGS`): more than WebGPU's vertex attributes; draws using
/// locations beyond the device's `maxVertexAttributes` pull their vertices in the vertex shader.
pub const MAX_VERTEX_ATTRIBS: usize = 32;

/// Compatibility profile conventional vertex attributes: numbering shared with the client array / immediate mode
/// layer (gl_Vertex is generic attribute 0, then COLOR 32 ... EDGE_FLAG 44, COLOR_INDEX 45). Each one is a vertex
/// array object attribute *and* binding slot after the generic ones, and its current value (glNormal3f, glColor4f,
/// ...) is the context's `current[slot]`. Shaders read them through the built-in attributes (`AttributeInfo.slot`).
pub mod ff_attrib {
    use super::MAX_VERTEX_ATTRIBS;
    pub const VERTEX: usize = 0;
    pub const COLOR: usize = MAX_VERTEX_ATTRIBS;
    pub const SECONDARY_COLOR: usize = MAX_VERTEX_ATTRIBS + 1;
    pub const NORMAL: usize = MAX_VERTEX_ATTRIBS + 2;
    pub const FOG_COORD: usize = MAX_VERTEX_ATTRIBS + 3;
    pub const TEXCOORD0: usize = MAX_VERTEX_ATTRIBS + 4;
    pub const EDGE_FLAG: usize = MAX_VERTEX_ATTRIBS + 12;
    pub const COLOR_INDEX: usize = MAX_VERTEX_ATTRIBS + 13;
    /// GL_EXT_coordinate_frame tangent and binormal.
    pub const TANGENT: usize = MAX_VERTEX_ATTRIBS + 14;
    pub const BINORMAL: usize = MAX_VERTEX_ATTRIBS + 15;
    /// GL_EXT_vertex_weighting / GL_ARB_vertex_blend weights (up to four per vertex).
    pub const WEIGHT: usize = MAX_VERTEX_ATTRIBS + 16;
    /// GL_ARB_matrix_palette matrix indices (up to four per vertex).
    pub const MATRIX_INDEX: usize = MAX_VERTEX_ATTRIBS + 17;
}
/// Conventional texture coordinate sets (`GL_MAX_TEXTURE_COORDS`).
pub const FF_MAX_TEXTURE_COORDS: usize = 8;
/// Generic + conventional attribute slots of a vertex array object.
pub const VAO_ATTRIB_SLOTS: usize = ff_attrib::MATRIX_INDEX + 1;
/// The slot of the conventional vertex array (`glVertexPointer`; generic attribute 0 has its own array, they alias at
/// draw time): TS `S_VERTEX_ARRAY`.
pub const S_VERTEX_ARRAY: usize = VAO_ATTRIB_SLOTS;
/// Slots of a vertex array object: the attribute slots plus the conventional vertex array (TS `VAO_SLOTS`).
pub const VAO_SLOTS: usize = VAO_ATTRIB_SLOTS + 1;

/// `GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET`.
pub(crate) const MAX_RELATIVE_OFFSET: i64 = 2047;

/// One vertex attribute of a VAO (format, enable, binding index).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct VertexAttrib {
    pub enabled: bool,
    /// 1..4, or `GL_BGRA`.
    pub size: i32,
    pub ty: GLenum,
    pub normalized: bool,
    /// `glVertexAttribIPointer` / `IFormat`.
    pub integer: bool,
    /// `glVertexAttribLPointer`.
    pub long: bool,
    pub relative_offset: u32,
    pub binding: u32,
    /// Stride as given to `glVertexAttrib*Pointer` (0 = tightly packed), reported by `VERTEX_ATTRIB_ARRAY_STRIDE`.
    pub pointer_stride: i32,
    /// Pointer (buffer offset, or the client address) given to `glVertexAttrib*Pointer`, reported by
    /// `VERTEX_ATTRIB_ARRAY_POINTER`.
    pub pointer: usize,
}

/// One vertex buffer binding of a VAO.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VertexBinding {
    /// Buffer name; 0: none (the object may be gone: see [`Context::live_buffer_name`]).
    pub buffer: u32,
    pub offset: i64,
    pub stride: i32,
    pub divisor: u32,
    /// Compatibility profile / OpenGL ES: the client memory address of a `glVertexAttrib*Pointer` array with no
    /// buffer bound (vertex array object 0); 0: none. Read at draw time by `compat/client_draw.rs`
    /// (which copies the client memory).
    pub client: usize,
}

/// A vertex array object.
#[derive(Clone, Debug)]
pub struct VertexArray {
    /// Generic attributes `0..MAX_VERTEX_ATTRIBS`, then the conventional arrays ([`ff_attrib`]).
    pub attribs: Vec<VertexAttrib>,
    /// Generic bindings `0..MAX_VERTEX_ATTRIBS`, then one binding per conventional array (same index as its attribute).
    pub bindings: Vec<VertexBinding>,
    /// Element array buffer name (0: none).
    pub element_buffer: u32,
    /// Whether the name has been bound or created (`glIsVertexArray`).
    pub(crate) ever_bound: bool,
    /// NV_primitive_restart client state (`glEnableClientState(GL_PRIMITIVE_RESTART_NV)`), per vertex array object
    /// (TS `legacyArrays(vao).primitiveRestartNV`).
    pub primitive_restart_nv: bool,
}

/// The attribute of slot `slot` of a new vertex array object: disabled, bound to the binding of its own index, with the
/// initial sizes of the conventional arrays (GL 4.6 compatibility table 23.4; TS `ensureSlots`).
pub(crate) fn initial_attrib(slot: usize) -> VertexAttrib {
    let (size, ty) = initial_format(slot);
    VertexAttrib { enabled: false, size, ty, normalized: false, integer: false, long: false, relative_offset: 0, binding: slot as u32, pointer_stride: 0, pointer: 0 }
}

/// The size and type of slot `slot` of a new vertex array object.
#[inline]
fn initial_format(slot: usize) -> (i32, GLenum) {
    match slot {
        ff_attrib::SECONDARY_COLOR | ff_attrib::NORMAL => (3, GL_FLOAT),
        ff_attrib::FOG_COORD | ff_attrib::COLOR_INDEX => (1, GL_FLOAT),
        ff_attrib::EDGE_FLAG => (1, GL_UNSIGNED_BYTE),
        _ => (4, GL_FLOAT),
    }
}

/// Whether `a` is still what slot `slot` of a new vertex array object holds (as far as a draw reads it).
#[inline]
pub(crate) fn is_initial_attrib(slot: usize, a: &VertexAttrib) -> bool {
    let (size, ty) = initial_format(slot);
    !a.enabled && a.size == size && a.ty == ty && !a.normalized && !a.integer && !a.long && a.relative_offset == 0 && a.binding == slot as u32
}

impl VertexArray {
    pub(crate) fn new() -> VertexArray {
        let attribs: Vec<VertexAttrib> = (0..VAO_SLOTS).map(initial_attrib).collect();
        let bindings = vec![VertexBinding { buffer: 0, offset: 0, stride: 16, divisor: 0, client: 0 }; VAO_SLOTS];
        VertexArray { attribs, bindings, element_buffer: 0, ever_bound: false, primitive_restart_nv: false }
    }
}

/// The vertex state of a context: the VAO table, the binding and the current attribute values.
#[derive(Debug)]
pub struct VertexState {
    pub(crate) vaos: ObjectTable<VertexArray>,
    /// Kept buffers (hidden name -> the name they were deleted under, see `keep_buffer_for_containers`).
    pub(crate) kept_names: std::collections::HashMap<u32, u32>,
    /// Vertex array object 0.
    pub(crate) default: VertexArray,
    /// The bound VAO (0: the default one).
    pub(crate) bound: u32,
    /// Current generic (and conventional) attribute values, one per VAO attribute slot.
    pub(crate) current: Vec<CurrentAttrib>,
    /// The slots of `current` written since the last `glBegin` (bit per slot; every writer sets it): an immediate-mode
    /// vertex compares only those with their `glBegin` values.
    pub(crate) current_written: u128,
    /// `GL_MAX_VERTEX_ATTRIBS` of this context (at most [`MAX_VERTEX_ATTRIBS`]).
    pub(crate) limit: usize,
    /// Vertex array object 0 is usable (ES, or the `defaultVertexArray` option): no error without a bound VAO.
    pub(crate) default_usable: bool,
    /// Client-side arrays with vertex array object 0 (compatibility profile / ES).
    pub(crate) client_arrays: bool,
    /// Native OpenGL ES context (the ES 3.1 VAO restrictions apply).
    pub(crate) native_es: bool,
}

impl VertexState {
    pub(crate) fn new(attribs: &crate::ContextAttribs) -> VertexState {
        VertexState {
            vaos: ObjectTable::new(),
            kept_names: Default::default(),
            default: VertexArray::new(),
            bound: 0,
            current: (0..VAO_ATTRIB_SLOTS).map(CurrentAttrib::initial).collect(),
            current_written: 0,
            limit: (attribs.max_vertex_attribs as usize).clamp(1, MAX_VERTEX_ATTRIBS),
            // The compatibility profile and native ES have a usable vertex array object 0 (GL 4.6 compatibility
            // section 10.3.1, ES 3.2 section 10.3); WebGL-style ES and core need the `defaultVertexArray` /
            // `clientArrays` options (TS defaults: `ContextAttribs::default_vertex_array_enabled`).
            default_usable: attribs.default_vertex_array_enabled(),
            client_arrays: attribs.client_arrays_enabled(),
            native_es: attribs.is_native_es(),
        }
    }

    /// The bound vertex array (the default one for name 0).
    pub fn current_vao(&self) -> &VertexArray {
        self.vao(self.bound).unwrap_or(&self.default)
    }

    pub fn current_vao_mut(&mut self) -> &mut VertexArray {
        let b = self.bound;
        if b == 0 {
            &mut self.default
        } else {
            self.vaos.get_mut(b).unwrap_or(&mut self.default)
        }
    }

    /// The vertex array with this name (0: the default one); `None` for a name without an object.
    pub fn vao(&self, name: u32) -> Option<&VertexArray> {
        if name == 0 {
            Some(&self.default)
        } else {
            self.vaos.get(name)
        }
    }

    pub fn vao_mut(&mut self, name: u32) -> Option<&mut VertexArray> {
        if name == 0 {
            Some(&mut self.default)
        } else {
            self.vaos.get_mut(name)
        }
    }

    /// Whether vertex array object 0 is the bound one.
    pub fn default_bound(&self) -> bool {
        self.bound == 0
    }
}

impl Context {
    /// The name of buffer `name` if its object exists (0 when it was deleted, e.g. by another context of the share
    /// group: such a binding reads as unbound).
    pub(crate) fn live_buffer_name(&self, name: u32) -> u32 {
        // A kept buffer (deleted, still referenced by an unbound container) reports the name it had.
        if name >= KEPT_BUFFER_BASE {
            return self.vertex.kept_names.get(&name).copied().unwrap_or(0);
        }
        if name != 0 && self.share.lock().buffers.is_object(name) {
            name
        } else {
            0
        }
    }

    /// Whether an unbound vertex array or transform feedback object of this context still refers to buffer `name`
    /// (the current ones were unbound by [`Context::unbind_buffer_from_vertex_state`]).
    fn buffer_referenced_by_containers(&self, name: u32) -> bool {
        let vao = |v: &VertexArray| v.element_buffer == name || v.bindings.iter().any(|b| b.buffer == name);
        vao(&self.vertex.default)
            || self.vertex.vaos.iter().any(|(_, v)| vao(v))
            || self.xfb.default.bindings.iter().any(|b| b.name == name)
            || self.xfb.objects.iter().any(|(_, x)| x.bindings.iter().any(|b| b.name == name))
    }

    /// `glDeleteBuffers` hook (TS `GLBuffer` reference semantics): a buffer that an unbound vertex array or
    /// transform feedback object still refers to stays alive, under a hidden name those objects are re-pointed
    /// to; its GPU buffer is released when the last reference goes ([`Context::sweep_kept_buffers`]). Returns
    /// whether the buffer was kept (then its GPU buffer must not be released). Under the share lock (`t`).
    pub(crate) fn keep_buffer_for_containers(&mut self, t: &mut crate::share::ShareTables, name: u32) -> bool {
        if !self.buffer_referenced_by_containers(name) {
            return false;
        }
        let mut z = KEPT_BUFFER_BASE;
        while t.buffers.is_name(z) {
            z += 1;
        }
        let Some(b) = t.buffers.remove(name) else { return false };
        t.buffers.insert(z, b);
        self.vertex.kept_names.insert(z, name);
        let remap = |v: &mut VertexArray| {
            if v.element_buffer == name {
                v.element_buffer = z;
            }
            for b in v.bindings.iter_mut().filter(|b| b.buffer == name) {
                b.buffer = z;
            }
        };
        remap(&mut self.vertex.default);
        let names: Vec<u32> = self.vertex.vaos.iter().map(|(n, _)| n).collect();
        for n in names {
            if let Some(v) = self.vertex.vaos.get_mut(n) {
                remap(v);
            }
        }
        let rx = |x: &mut crate::xfb::XfbObject| {
            for b in x.bindings.iter_mut().filter(|b| b.name == name) {
                b.name = z;
            }
        };
        rx(&mut self.xfb.default);
        let names: Vec<u32> = self.xfb.objects.iter().map(|(n, _)| n).collect();
        for n in names {
            if let Some(x) = self.xfb.objects.get_mut(n) {
                rx(x);
            }
        }
        true
    }

    /// Releases the kept buffers nothing refers to any more (after a vertex array or transform feedback object was
    /// deleted, or a kept buffer's last reference was rebound).
    pub(crate) fn sweep_kept_buffers(&mut self) {
        let share = self.share_ref();
        let mut t = share.lock();
        let kept: Vec<u32> = t.buffers.iter().map(|(n, _)| n).filter(|&n| n >= KEPT_BUFFER_BASE).collect();
        for n in kept {
            if !self.buffer_referenced_by_containers(n) {
                self.vertex.kept_names.remove(&n);
                if let Some(gpu) = t.buffers.remove(n).and_then(|b| b.gpu) {
                    self.stream.release_after_submit(gpu_resource(gpu));
                }
            }
        }
    }

    /// `glDeleteBuffers` hook: unbinds `name` from the current VAO's element buffer and vertex buffer bindings, and
    /// from the bound transform feedback object (GL 4.6 section 5.1.2: only the current objects of the deleting
    /// context). Does not lock the share group.
    pub(crate) fn unbind_buffer_from_vertex_state(&mut self, name: u32) {
        let v = self.vertex.current_vao_mut();
        if v.element_buffer == name {
            v.element_buffer = 0;
        }
        for b in v.bindings.iter_mut().filter(|b| b.buffer == name) {
            b.buffer = 0;
        }
        self.xfb.unbind_buffer(name);
    }
}

/// `GL_VERTEX_ARRAY_BINDING`. (`GL_ELEMENT_ARRAY_BUFFER_BINDING` is answered by the buffers, which resolve it
/// through the bound VAO.)
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    match pname {
        GL_VERTEX_ARRAY_BINDING => Some(Ok(Values::new(&[Value::Int(i64::from(ctx.vertex.bound))]))),
        _ => None,
    }
}

/// `GL_VERTEX_BINDING_BUFFER`, `_OFFSET`, `_STRIDE` and `_DIVISOR` of the binding `index` of the bound vertex array
/// (`glGetIntegeri_v`; `src/gl/state/get-indexed.ts`).
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    if !matches!(pname, GL_VERTEX_BINDING_BUFFER | GL_VERTEX_BINDING_OFFSET | GL_VERTEX_BINDING_STRIDE | GL_VERTEX_BINDING_DIVISOR) {
        return None;
    }
    if index as usize >= ctx.vertex.limit {
        return Some(Err(crate::GlError::invalid_value(format!("glGet*i_v: index {index} out of range"))));
    }
    let b = ctx.vertex.current_vao().bindings[index as usize];
    let v = match pname {
        GL_VERTEX_BINDING_BUFFER => i64::from(ctx.live_buffer_name(b.buffer)),
        GL_VERTEX_BINDING_OFFSET => b.offset,
        GL_VERTEX_BINDING_STRIDE => i64::from(b.stride),
        _ => i64::from(b.divisor),
    };
    Some(Ok(Values::new(&[Value::Int(v)])))
}

// (`VertexState::current_written` has a bit per slot.)
const _: () = assert!(VAO_ATTRIB_SLOTS <= 128);
