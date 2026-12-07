//! Client-side vertex array state: the conventional `gl*Pointer` commands, client state enables,
//! `glInterleavedArrays`, `glArrayElement`, `glGetPointerv` and the client array queries (port of
//! `src/gl/compat/client-arrays.ts`, `compat/queries.ts`, `compat/bind-compat.ts` and the client array parts of
//! `getParameter` / `glIsEnabled` of `context-legacy-vertex.ts`; the EXT_direct_state_access vertex array commands of
//! `context-ext.ts`).
//!
//! The state is in the vertex array object's slots ([`LegacyArray`]): client pointers only with vertex array
//! object 0 (or an APPLE_vertex_array_object one); the draw reads them through `client_draw.rs`.

use super::legacy_prims::interleaved_layout;
use super::legacy_vertex_types::*;
use crate::buffers::Slot;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::vertex::S_VERTEX_ARRAY;
use crate::{Context, GlError, GlResult};

/// One attribute update of a `glArrayElement` (TS `arrayElementOps` closures).
#[derive(Clone, Copy, Debug)]
pub enum ArrayOp {
    /// Attribute 0: sets the current value and provokes a vertex (between `glBegin` and `glEnd`).
    Pos([f64; 4], Kind),
    /// A slot set to a value of a kind.
    Set(usize, [f64; 4], Kind),
}

const SHORT_INT_FLOAT_DOUBLE_HALF_PACKED: [GLenum; 7] =
    [GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE, GL_HALF_FLOAT, GL_INT_2_10_10_10_REV, GL_UNSIGNED_INT_2_10_10_10_REV];
const NORMAL_TYPES: [GLenum; 8] = [GL_BYTE, GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE, GL_HALF_FLOAT, GL_INT_2_10_10_10_REV, GL_UNSIGNED_INT_2_10_10_10_REV];
const COLOR_TYPES: [GLenum; 11] = [
    GL_BYTE,
    GL_UNSIGNED_BYTE,
    GL_SHORT,
    GL_UNSIGNED_SHORT,
    GL_INT,
    GL_UNSIGNED_INT,
    GL_FLOAT,
    GL_DOUBLE,
    GL_HALF_FLOAT,
    GL_INT_2_10_10_10_REV,
    GL_UNSIGNED_INT_2_10_10_10_REV,
];

impl Context {
    /// The vertex array object currently bound.
    pub(crate) fn legacy_vao(&self) -> &crate::vertex::VertexArray {
        self.vertex.current_vao()
    }

    /// A conventional array of the bound vertex array object.
    pub(crate) fn legacy_array(&self, slot: usize) -> LegacyArray {
        LegacyArray::of(self.vertex.current_vao(), slot)
    }

    /// TS `checkPointer`.
    fn check_pointer(cmd: &str, size: i32, sizes: &[i32], ty: GLenum, types: &[GLenum], allow_bgra: bool) -> GlResult<()> {
        let bgra = size as u32 == GL_BGRA;
        if !sizes.contains(&size) && !(allow_bgra && bgra) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size {size}")));
        }
        if !types.contains(&ty) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid type 0x{ty:x}")));
        }
        let packed = ty == GL_INT_2_10_10_10_REV || ty == GL_UNSIGNED_INT_2_10_10_10_REV;
        if packed && size != 4 && !bgra && size != 3 {
            return Err(GlError::invalid_operation(format!("{cmd}: packed types need size 4")));
        }
        if bgra && ty != GL_UNSIGNED_BYTE && !packed {
            return Err(GlError::invalid_operation(format!("{cmd}: GL_BGRA needs GL_UNSIGNED_BYTE")));
        }
        Ok(())
    }

    /// GL 4.6 compatibility 10.3.1: client pointers only with vertex array object 0 (TS `legacyPointer`).
    pub(crate) fn legacy_pointer(&mut self, cmd: &str, slot: usize, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        if stride < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative stride")));
        }
        self.store_legacy_pointer(cmd, slot, size, ty, stride, pointer)
    }

    /// The state of [`Context::legacy_pointer`] without its stride check (the list pointers take negative strides).
    pub(crate) fn store_legacy_pointer(&mut self, cmd: &str, slot: usize, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        let buf = self.bound_buffer_name(GL_ARRAY_BUFFER);
        // (APPLE_vertex_array_object vertex array objects hold client arrays.)
        if buf == 0 && pointer != 0 && self.vertex.bound != 0 && !self.compat.imm.apple_vaos.contains(&self.vertex.bound) {
            return Err(GlError::invalid_operation(format!("{cmd}: a vertex array object is bound and no buffer is bound to GL_ARRAY_BUFFER")));
        }
        LegacyArray::set(self.vertex.current_vao_mut(), slot, size, ty, stride, buf, pointer);
        self.compat.imm.gather.remove(&slot);
        Ok(())
    }

    /// `glVertexPointer`.
    pub fn vertex_pointer(&mut self, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glVertexPointer")?;
        Self::check_pointer("glVertexPointer", size, &[2, 3, 4], ty, &SHORT_INT_FLOAT_DOUBLE_HALF_PACKED, false)?;
        self.legacy_pointer("glVertexPointer", S_VERTEX_ARRAY, size, ty, stride, pointer)
    }

    /// `glNormalPointer`.
    pub fn normal_pointer(&mut self, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glNormalPointer")?;
        Self::check_pointer("glNormalPointer", 3, &[3], ty, &NORMAL_TYPES, false)?;
        self.legacy_pointer("glNormalPointer", S_NORMAL, 3, ty, stride, pointer)
    }

    /// `glColorPointer`.
    pub fn color_pointer(&mut self, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glColorPointer")?;
        Self::check_pointer("glColorPointer", size, &[3, 4], ty, &COLOR_TYPES, true)?;
        self.legacy_pointer("glColorPointer", S_COLOR, size, ty, stride, pointer)
    }

    /// `glSecondaryColorPointer`.
    pub fn secondary_color_pointer(&mut self, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glSecondaryColorPointer")?;
        Self::check_pointer("glSecondaryColorPointer", size, &[3], ty, &COLOR_TYPES, true)?;
        self.legacy_pointer("glSecondaryColorPointer", S_COLOR2, size, ty, stride, pointer)
    }

    /// `glFogCoordPointer`.
    pub fn fog_coord_pointer(&mut self, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glFogCoordPointer")?;
        Self::check_pointer("glFogCoordPointer", 1, &[1], ty, &[GL_FLOAT, GL_DOUBLE, GL_HALF_FLOAT], false)?;
        self.legacy_pointer("glFogCoordPointer", S_FOG, 1, ty, stride, pointer)
    }

    /// `glTexCoordPointer` (the client active texture's array).
    pub fn tex_coord_pointer(&mut self, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glTexCoordPointer")?;
        Self::check_pointer("glTexCoordPointer", size, &[1, 2, 3, 4], ty, &SHORT_INT_FLOAT_DOUBLE_HALF_PACKED, false)?;
        let slot = S_TEX + self.compat.imm.client_active_texture;
        self.legacy_pointer("glTexCoordPointer", slot, size, ty, stride, pointer)
    }

    /// `glEdgeFlagPointer`.
    pub fn edge_flag_pointer(&mut self, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glEdgeFlagPointer")?;
        self.legacy_pointer("glEdgeFlagPointer", S_EDGE, 1, GL_UNSIGNED_BYTE, stride, pointer)
    }

    /// `glIndexPointer`.
    pub fn index_pointer(&mut self, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glIndexPointer")?;
        Self::check_pointer("glIndexPointer", 1, &[1], ty, &[GL_UNSIGNED_BYTE, GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE], false)?;
        self.legacy_pointer("glIndexPointer", S_INDEX, 1, ty, stride, pointer)
    }

    /// EXT_vertex_array: `count` (elements the application promises to have specified) is only checked.
    pub fn ext_pointer_count(&self, cmd: &str, count: i32) -> GlResult<()> {
        self.compat_only(cmd)?;
        if count < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative count")));
        }
        Ok(())
    }

    // -- client state

    /// TS `clientState`.
    pub(crate) fn client_state(&mut self, cap: GLenum, on: bool, cmd: &str) -> GlResult<()> {
        if cap == GL_PRIMITIVE_RESTART_NV {
            self.vertex.current_vao_mut().primitive_restart_nv = on;
            return Ok(());
        }
        let slot = cap_slot(cap, self.compat.imm.client_active_texture).ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid array 0x{cap:x}")))?;
        self.vertex.current_vao_mut().attribs[slot].enabled = on;
        Ok(())
    }

    /// `glEnableClientState` / `glDisableClientState`.
    pub fn enable_client_state(&mut self, cap: GLenum, on: bool) -> GlResult<()> {
        let cmd = if on { "glEnableClientState" } else { "glDisableClientState" };
        self.compat_only(cmd)?;
        if self.set_legacy_array_enabled(cap, on) || self.set_code_array_enabled(cap, on) {
            return Ok(());
        }
        self.client_state(cap, on, cmd)
    }

    /// `glEnableClientStateiEXT` / `glDisableClientStateiEXT` (and the `IndexedEXT` forms).
    pub fn enable_client_state_indexed(&mut self, cap: GLenum, index: u32, on: bool) -> GlResult<()> {
        let cmd = if on { "glEnableClientStateiEXT" } else { "glDisableClientStateiEXT" };
        self.compat_only(cmd)?;
        if cap != GL_TEXTURE_COORD_ARRAY {
            return Err(GlError::invalid_enum("glEnableClientStatei: invalid array"));
        }
        if index as usize >= MAX_TEXTURE_COORDS {
            return Err(GlError::invalid_value("glEnableClientStatei: invalid index"));
        }
        self.vertex.current_vao_mut().attribs[S_TEX + index as usize].enabled = on;
        Ok(())
    }

    /// `glClientActiveTexture`.
    pub fn client_active_texture(&mut self, texture: GLenum) -> GlResult<()> {
        self.compat_only("glClientActiveTexture")?;
        let i = texture.wrapping_sub(GL_TEXTURE0) as usize;
        if i >= MAX_TEXTURE_COORDS {
            return Err(GlError::invalid_enum("glClientActiveTexture: invalid texture unit"));
        }
        self.compat.imm.client_active_texture = i;
        Ok(())
    }

    /// TS `withClientUnit`: runs `f` with texture coordinate set `index` as the client active texture.
    pub(crate) fn with_client_unit<T>(&mut self, cmd: &str, index: u32, f: impl FnOnce(&mut Context) -> GlResult<T>) -> GlResult<T> {
        if index as usize >= MAX_TEXTURE_COORDS {
            return Err(GlError::invalid_value(format!("{cmd}: invalid texture coordinate set {index}")));
        }
        let prev = std::mem::replace(&mut self.compat.imm.client_active_texture, index as usize);
        let r = f(self);
        self.compat.imm.client_active_texture = prev;
        r
    }

    /// `glInterleavedArrays`.
    pub fn interleaved_arrays(&mut self, format: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        const CMD: &str = "glInterleavedArrays";
        self.compat_only(CMD)?;
        if stride < 0 {
            return Err(GlError::invalid_value("glInterleavedArrays: negative stride"));
        }
        let l = interleaved_layout(format).ok_or_else(|| GlError::invalid_enum("glInterleavedArrays: invalid format"))?;
        let s = if stride != 0 { stride } else { l.s as i32 };
        let at = |off: usize| pointer.wrapping_add(off);
        let t = S_TEX + self.compat.imm.client_active_texture;
        {
            let v = self.vertex.current_vao_mut();
            v.attribs[S_EDGE].enabled = false;
            v.attribs[S_INDEX].enabled = false;
            v.attribs[S_COLOR2].enabled = false;
            v.attribs[S_FOG].enabled = false;
            v.attribs[t].enabled = l.tex > 0;
        }
        if l.tex > 0 {
            self.legacy_pointer(CMD, t, l.tex, GL_FLOAT, s, at(0))?;
        }
        self.vertex.current_vao_mut().attribs[S_COLOR].enabled = l.color > 0;
        if l.color > 0 {
            self.legacy_pointer(CMD, S_COLOR, l.color, l.color_type, s, at(l.pc))?;
        }
        self.vertex.current_vao_mut().attribs[S_NORMAL].enabled = l.normal;
        if l.normal {
            self.legacy_pointer(CMD, S_NORMAL, 3, GL_FLOAT, s, at(l.pn))?;
        }
        self.vertex.current_vao_mut().attribs[S_VERTEX_ARRAY].enabled = true;
        self.legacy_pointer(CMD, S_VERTEX_ARRAY, l.vertex, GL_FLOAT, s, at(l.pv))
    }

    // -- glArrayElement

    /// `glArrayElement`: the attribute updates of one array element (position last: it provokes a vertex). The bool:
    /// some array could not be read (a display list cannot capture it).
    pub(crate) fn array_element_ops(&self, i: i64) -> (Vec<ArrayOp>, bool) {
        let vao = self.vertex.current_vao();
        let mut ops = Vec::new();
        let mut failed = false;
        let mut add = |slot: usize| {
            let Some(src) = slot_source(vao, slot) else { return };
            // GL 4.6 compatibility 10.7.4: an instanced array (divisor > 0) transfers its first element.
            let k = if src.divisor > 0 { 0 } else { i };
            let Some(raw) = self.read_array(&src.spec, k, k) else {
                failed = true;
                return;
            };
            let e = decode_element(&raw, 0, src.spec.size, src.spec.ty, src.spec.normalized, src.integer);
            let kind = if src.integer { if is_signed_int(src.spec.ty) { Kind::Sint } else { Kind::Uint } } else { Kind::Float };
            ops.push(match slot {
                0 => ArrayOp::Pos(e, kind),
                S_EDGE => ArrayOp::Set(S_EDGE, [if e[0] != 0.0 { 1.0 } else { 0.0 }, 0.0, 0.0, 1.0], Kind::Float),
                S_NORMAL | S_COLOR2 => ArrayOp::Set(slot, [e[0], e[1], e[2], 1.0], Kind::Float),
                S_FOG => ArrayOp::Set(S_FOG, [e[0], 0.0, 0.0, 1.0], Kind::Float),
                _ => ArrayOp::Set(slot, e, kind),
            });
        };
        for s in 1..MAX_GENERIC {
            add(s);
        }
        for s in [S_COLOR, S_COLOR2, S_NORMAL, S_FOG, S_EDGE] {
            add(s);
        }
        for t in 0..MAX_TEXTURE_COORDS {
            add(S_TEX + t);
        }
        add(0);
        (ops, failed)
    }

    /// Applies the updates of [`Context::array_element_ops`].
    pub(crate) fn apply_array_ops(&mut self, ops: &[ArrayOp]) {
        for op in ops {
            match *op {
                ArrayOp::Pos(e, kind) => {
                    if self.compat.imm.imm.is_some() {
                        self.set_slot(0, e, kind);
                        self.emit_vertex(None);
                    }
                }
                ArrayOp::Set(slot, e, kind) => self.set_slot(slot, e, kind),
            }
        }
    }

    /// NV_primitive_restart: `glArrayElement` of the restart index restarts the primitive.
    pub(crate) fn is_restart_element(&self, i: i64) -> bool {
        self.vertex.current_vao().primitive_restart_nv && i == i64::from(self.state.raster.primitive_restart_index)
    }

    /// `glArrayElement`.
    pub fn array_element(&mut self, i: i32) -> GlResult<()> {
        self.compat_only("glArrayElement")?;
        if i < 0 {
            return Err(GlError::invalid_value("glArrayElement: negative index"));
        }
        let i = i64::from(i);
        let restart = self.is_restart_element(i);
        if self.compat.imm.capture.is_some() {
            // Display list compilation: the element's data is captured now.
            let (ops, failed) = if restart { (Vec::new(), false) } else { self.array_element_ops(i) };
            if let Some(c) = self.compat.imm.capture.as_mut() {
                c.restart = restart;
                c.ops = Some(ops);
                c.failed |= failed;
            }
            return Ok(());
        }
        if self.compat.imm.imm.is_some() && restart {
            return self.primitive_restart_nv_cmd();
        }
        let (ops, _) = self.array_element_ops(i);
        self.apply_array_ops(&ops);
        Ok(())
    }

    // -- queries

    /// The pointer of an array (`*_ARRAY_POINTER` pnames of `glGetPointerv`), TS `glGetPointerv`.
    pub fn get_pointer(&self, pname: GLenum) -> GlResult<usize> {
        if let Some(p) = self.legacy_array_pointer(pname) {
            return Ok(p);
        }
        // Core pnames (KHR_debug): the callback and its user parameter.
        if let Some(p) = self.debug_pointer(pname) {
            return Ok(p);
        }
        if let Some(r) = crate::legacy_ff::pointer_query(self, pname) {
            return r;
        }
        if pname == GL_INSTRUMENT_BUFFER_POINTER_SGIX {
            return Ok(self.legacy_sgi.instrument_buffer());
        }
        if !self.is_compat() {
            return Err(GlError::invalid_enum("glGetPointerv: invalid pname"));
        }
        let slot = match pname {
            GL_VERTEX_ARRAY_POINTER => S_VERTEX_ARRAY,
            GL_NORMAL_ARRAY_POINTER => S_NORMAL,
            GL_COLOR_ARRAY_POINTER => S_COLOR,
            GL_INDEX_ARRAY_POINTER => S_INDEX,
            GL_TEXTURE_COORD_ARRAY_POINTER => S_TEX + self.compat.imm.client_active_texture,
            GL_EDGE_FLAG_ARRAY_POINTER => S_EDGE,
            GL_FOG_COORD_ARRAY_POINTER => S_FOG,
            GL_SECONDARY_COLOR_ARRAY_POINTER => S_COLOR2,
            GL_TANGENT_ARRAY_POINTER_EXT => S_TANGENT,
            GL_BINORMAL_ARRAY_POINTER_EXT => S_BINORMAL,
            GL_FEEDBACK_BUFFER_POINTER => return Ok(self.compat.select.feedback.and_then(|b| b.mem).map_or(0, |m| m.addr())),
            GL_SELECTION_BUFFER_POINTER => return Ok(self.compat.select.select.and_then(|b| b.mem).map_or(0, |m| m.addr())),
            _ => return Err(GlError::invalid_enum("glGetPointerv: invalid pname")),
        };
        Ok(self.legacy_array(slot).pointer)
    }

    /// `glGetPointerIndexedvEXT` / `glGetPointeri_vEXT`.
    pub fn get_pointer_indexed(&mut self, pname: GLenum, index: u32) -> GlResult<usize> {
        const CMD: &str = "glGetPointerIndexedvEXT";
        if pname != GL_TEXTURE_COORD_ARRAY_POINTER {
            return Err(GlError::invalid_enum("glGetPointerIndexedvEXT: invalid pname"));
        }
        self.with_client_unit(CMD, index, |c| c.get_pointer(pname))
    }

    // -- EXT_direct_state_access vertex arrays

    /// TS `withVertexArray`: runs `f` with vertex array `vaobj` bound (and, with `buffer` >= 0, that buffer as
    /// `GL_ARRAY_BUFFER`).
    pub(crate) fn with_vertex_array<T>(&mut self, cmd: &str, vaobj: u32, buffer: i64, f: impl FnOnce(&mut Context) -> GlResult<T>) -> GlResult<T> {
        // A generated but never bound name names its (new) vertex array object, as a first glBindVertexArray would.
        if let Some(v) = self.vertex.vaos.get_mut(vaobj) {
            v.ever_bound = true;
        }
        let v = self.vao_named(vaobj, cmd)?;
        if buffer > 0 {
            self.ext_buffer(buffer as u32);
        }
        let prev_vao = self.vertex.bound;
        let prev_buf = self.buffers.generic(Slot::Array);
        self.vertex.bound = v;
        if buffer >= 0 {
            self.buffers.set_generic(Slot::Array, buffer as u32);
        }
        let r = f(self);
        self.vertex.bound = prev_vao;
        if buffer >= 0 {
            self.buffers.set_generic(Slot::Array, prev_buf);
        }
        r
    }

    /// `glVertexArray{Vertex,Color,SecondaryColor,TexCoord}OffsetEXT` and the others: `what` selects the array.
    pub fn vertex_array_offset(&mut self, cmd: &str, vaobj: u32, buffer: u32, what: OffsetArray, size: i32, ty: GLenum, stride: i32, offset: usize) -> GlResult<()> {
        self.compat_only(cmd)?;
        self.with_vertex_array(cmd, vaobj, i64::from(buffer), |c| match what {
            OffsetArray::Vertex => c.vertex_pointer(size, ty, stride, offset),
            OffsetArray::Color => c.color_pointer(size, ty, stride, offset),
            OffsetArray::EdgeFlag => c.edge_flag_pointer(stride, offset),
            OffsetArray::Index => c.index_pointer(ty, stride, offset),
            OffsetArray::Normal => c.normal_pointer(ty, stride, offset),
            OffsetArray::TexCoord => c.tex_coord_pointer(size, ty, stride, offset),
            OffsetArray::FogCoord => c.fog_coord_pointer(ty, stride, offset),
            OffsetArray::SecondaryColor => c.secondary_color_pointer(size, ty, stride, offset),
        })
    }

    /// `glVertexArrayVertexAttrib{,I,L}OffsetEXT` (TS `withVertexArray(.., () => glVertexAttrib[IL]Pointer(..))`).
    #[allow(clippy::too_many_arguments)]
    pub fn vertex_array_attrib_offset(
        &mut self,
        cmd: &str,
        vaobj: u32,
        buffer: u32,
        index: u32,
        size: i32,
        ty: GLenum,
        normalized: bool,
        stride: i32,
        offset: usize,
        integer: bool,
        long: bool,
    ) -> GlResult<()> {
        self.with_vertex_array(cmd, vaobj, i64::from(buffer), |c| c.vertex_attrib_pointer(index, size, ty, normalized, stride, offset, integer, long))
    }

    /// `glVertexArrayMultiTexCoordOffsetEXT` (`texunit` as `GL_TEXTUREi`).
    pub fn vertex_array_multi_tex_coord_offset(&mut self, vaobj: u32, buffer: u32, texunit: GLenum, size: i32, ty: GLenum, stride: i32, offset: usize) -> GlResult<()> {
        const CMD: &str = "glVertexArrayMultiTexCoordOffsetEXT";
        self.compat_only(CMD)?;
        self.with_vertex_array(CMD, vaobj, i64::from(buffer), |c| c.multi_tex_coord_pointer(texunit, size, ty, stride, offset))
    }

    /// `glMultiTexCoordPointerEXT`.
    pub fn multi_tex_coord_pointer(&mut self, texunit: GLenum, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        const CMD: &str = "glMultiTexCoordPointerEXT";
        self.compat_only(CMD)?;
        self.with_client_unit(CMD, texunit.wrapping_sub(GL_TEXTURE0), |c| c.tex_coord_pointer(size, ty, stride, pointer))
    }

    /// `glEnableVertexArrayEXT` / `glDisableVertexArrayEXT`: `array` may also be `GL_TEXTUREi`.
    pub fn enable_vertex_array_ext(&mut self, vaobj: u32, array: GLenum, on: bool) -> GlResult<()> {
        let cmd = if on { "glEnableVertexArrayEXT" } else { "glDisableVertexArrayEXT" };
        self.compat_only(cmd)?;
        self.with_vertex_array(cmd, vaobj, -1, |c| {
            if (GL_TEXTURE0..GL_TEXTURE0 + 32).contains(&array) {
                if (array - GL_TEXTURE0) as usize >= MAX_TEXTURE_COORDS {
                    return Err(GlError::invalid_enum(format!("{cmd}: invalid texture coordinate set")));
                }
                c.with_client_unit(cmd, array - GL_TEXTURE0, |c| c.client_state(GL_TEXTURE_COORD_ARRAY, on, cmd))
            } else {
                c.client_state(array, on, cmd)
            }
        })
    }

    /// `glBindVertexArrayAPPLE`: any name creates its object on first bind (as texture names); such vertex array
    /// objects hold client arrays.
    pub fn bind_vertex_array_apple(&mut self, array: u32) -> GlResult<()> {
        self.compat_only("glBindVertexArrayAPPLE")?;
        if array != 0 && self.vertex.vaos.get(array).is_none() {
            self.vertex.vaos.insert(array, crate::vertex::VertexArray::new());
        }
        self.bind_vertex_array(array)?;
        if array != 0 && self.vertex.bound == array {
            self.compat.imm.apple_vaos.insert(array);
        }
        Ok(())
    }
}

/// Which conventional array a `glVertexArray*OffsetEXT` command sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetArray {
    Vertex,
    Color,
    EdgeFlag,
    Index,
    Normal,
    TexCoord,
    FogCoord,
    SecondaryColor,
}

/// `glEnable` / `glDisable` of a client array capability (as `glEnableClientState`, in compatibility contexts).
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    if let Some(r) = crate::legacy_ff::set_cap(ctx, cap, on) {
        return Some(r);
    }
    if !ctx.is_compat() || !is_client_cap(cap) {
        return None;
    }
    let cmd = if on { "glEnable" } else { "glDisable" };
    Some(ctx.client_state(cap, on, cmd))
}

/// `glIsEnabled` of a client array capability.
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    if let Some(r) = crate::legacy_ff::is_enabled(ctx, cap) {
        return Some(r);
    }
    if !ctx.is_compat() {
        return None;
    }
    if cap == GL_PRIMITIVE_RESTART_NV {
        return Some(Ok(ctx.vertex.current_vao().primitive_restart_nv));
    }
    let slot = cap_slot(cap, ctx.compat.imm.client_active_texture)?;
    Some(Ok(ctx.legacy_array(slot).enabled))
}

/// `glGet*` of the client array state (the client array part of TS `getParameter`).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let t = ctx.compat.imm.client_active_texture;
    let arr = |s: usize| ctx.legacy_array(s);
    let int = |x: i32| Value::Int(i64::from(x));
    let en = |x: GLenum| Value::Enum(x);
    let buf = |a: LegacyArray| Value::Int(i64::from(ctx.live_buffer_name(a.buffer)));
    let v = match pname {
        GL_VERTEX_ARRAY | GL_NORMAL_ARRAY | GL_COLOR_ARRAY | GL_INDEX_ARRAY | GL_TEXTURE_COORD_ARRAY | GL_EDGE_FLAG_ARRAY | GL_FOG_COORD_ARRAY
        | GL_SECONDARY_COLOR_ARRAY => Value::Bool(arr(cap_slot(pname, t)?).enabled),
        GL_VERTEX_ARRAY_SIZE => int(arr(S_VERTEX_ARRAY).size),
        GL_VERTEX_ARRAY_TYPE => en(arr(S_VERTEX_ARRAY).ty),
        GL_VERTEX_ARRAY_STRIDE => int(arr(S_VERTEX_ARRAY).stride),
        GL_NORMAL_ARRAY_TYPE => en(arr(S_NORMAL).ty),
        GL_NORMAL_ARRAY_STRIDE => int(arr(S_NORMAL).stride),
        GL_COLOR_ARRAY_SIZE => int(arr(S_COLOR).size),
        GL_COLOR_ARRAY_TYPE => en(arr(S_COLOR).ty),
        GL_COLOR_ARRAY_STRIDE => int(arr(S_COLOR).stride),
        GL_SECONDARY_COLOR_ARRAY_SIZE => int(arr(S_COLOR2).size),
        GL_SECONDARY_COLOR_ARRAY_TYPE => en(arr(S_COLOR2).ty),
        GL_SECONDARY_COLOR_ARRAY_STRIDE => int(arr(S_COLOR2).stride),
        GL_FOG_COORD_ARRAY_TYPE => en(arr(S_FOG).ty),
        GL_FOG_COORD_ARRAY_STRIDE => int(arr(S_FOG).stride),
        GL_INDEX_ARRAY_TYPE => en(arr(S_INDEX).ty),
        GL_INDEX_ARRAY_STRIDE => int(arr(S_INDEX).stride),
        GL_TEXTURE_COORD_ARRAY_SIZE => int(arr(S_TEX + t).size),
        GL_TEXTURE_COORD_ARRAY_TYPE => en(arr(S_TEX + t).ty),
        GL_TEXTURE_COORD_ARRAY_STRIDE => int(arr(S_TEX + t).stride),
        GL_EDGE_FLAG_ARRAY_STRIDE => int(arr(S_EDGE).stride),
        GL_VERTEX_ARRAY_BUFFER_BINDING => buf(arr(S_VERTEX_ARRAY)),
        GL_NORMAL_ARRAY_BUFFER_BINDING => buf(arr(S_NORMAL)),
        GL_COLOR_ARRAY_BUFFER_BINDING => buf(arr(S_COLOR)),
        GL_INDEX_ARRAY_BUFFER_BINDING => buf(arr(S_INDEX)),
        GL_TEXTURE_COORD_ARRAY_BUFFER_BINDING => buf(arr(S_TEX + t)),
        GL_EDGE_FLAG_ARRAY_BUFFER_BINDING => buf(arr(S_EDGE)),
        GL_SECONDARY_COLOR_ARRAY_BUFFER_BINDING => buf(arr(S_COLOR2)),
        GL_FOG_COORD_ARRAY_BUFFER_BINDING => buf(arr(S_FOG)),
        GL_PRIMITIVE_RESTART_NV => Value::Bool(ctx.vertex.current_vao().primitive_restart_nv),
        GL_CLIENT_ACTIVE_TEXTURE => en(GL_TEXTURE0 + t as u32),
        GL_QUADS_FOLLOW_PROVOKING_VERTEX_CONVENTION => Value::Bool(true),
        _ => return None,
    };
    Some(Ok(Values::new(&[v])))
}

#[cfg(test)]
mod tests {
    use super::ArrayOp;
    use crate::context::test_context_with;
    use crate::enums::*;
    use crate::{Context, ContextAttribs, Profile};

    fn compat() -> Context {
        test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn array_element_takes_the_first_element_of_instanced_arrays() {
        let mut c = compat();
        let data: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        c.vertex_attrib_pointer(1, 4, GL_FLOAT, false, 16, data.as_ptr() as usize, false, false).unwrap();
        c.enable_vertex_attrib_array(1, true).unwrap();
        let value = |c: &Context| match c.array_element_ops(1).0.iter().find(|op| matches!(op, ArrayOp::Set(1, ..))) {
            Some(ArrayOp::Set(_, e, _)) => *e,
            _ => panic!("no update of attribute 1"),
        };
        assert_eq!(value(&c), [5.0, 6.0, 7.0, 8.0]);
        c.vertex_attrib_divisor(1, 1).unwrap();
        assert_eq!(value(&c), [1.0, 2.0, 3.0, 4.0]);
    }
}
