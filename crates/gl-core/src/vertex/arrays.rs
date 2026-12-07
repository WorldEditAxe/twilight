//! Vertex array objects and their state-setting commands: enables, attribute formats and pointers, vertex buffer
//! bindings, divisors and the element buffer. Ports `src/gl/vertex/arrays.ts`.
//!
//! The DSA forms (`glVertexArray*`) name a VAO (name 0 only where vertex array object 0 is usable); the others use
//! the bound one, which must not be the default vertex array in the core profile.

use super::{VertexArray, MAX_RELATIVE_OFFSET};
use crate::buffers::Slot;
use crate::enums::*;
use crate::mappings::attrib_byte_size;
use crate::types::GLenum;
use crate::buffers::Buffer;
use crate::{Context, GlError, GlResult};

const INT_TYPES: [GLenum; 6] = [GL_BYTE, GL_UNSIGNED_BYTE, GL_SHORT, GL_UNSIGNED_SHORT, GL_INT, GL_UNSIGNED_INT];
const FLOAT_TYPES: [GLenum; 6] = [
    GL_HALF_FLOAT,
    GL_FLOAT,
    GL_DOUBLE,
    GL_FIXED,
    GL_INT_2_10_10_10_REV,
    GL_UNSIGNED_INT_2_10_10_10_REV,
];

impl Context {
    // -- objects

    /// `glGenVertexArrays`.
    pub fn gen_vertex_arrays(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glGenVertexArrays: n < 0"))?;
        let names = self.vertex.vaos.gen_names(n);
        for &name in &names {
            self.vertex.vaos.insert(name, VertexArray::new());
        }
        Ok(names)
    }

    /// `glCreateVertexArrays`.
    pub fn create_vertex_arrays(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let names = self.gen_vertex_arrays(n).map_err(|_| GlError::invalid_value("glCreateVertexArrays: n < 0"))?;
        for &name in &names {
            if let Some(v) = self.vertex.vaos.get_mut(name) {
                v.ever_bound = true;
            }
        }
        Ok(names)
    }

    /// `glDeleteVertexArrays`: deleting the bound array binds vertex array object 0.
    pub fn delete_vertex_arrays(&mut self, names: &[u32]) {
        for &name in names {
            if self.vertex.vaos.remove(name).is_some() && self.vertex.bound == name {
                self.vertex.bound = 0;
            }
        }
        self.sweep_kept_buffers();
    }

    /// `glIsVertexArray`.
    pub fn is_vertex_array(&self, name: u32) -> bool {
        self.vertex.vaos.get(name).is_some_and(|v| v.ever_bound)
    }

    /// `glBindVertexArray`.
    pub fn bind_vertex_array(&mut self, array: u32) -> GlResult<()> {
        if array == 0 {
            self.vertex.bound = 0;
            return Ok(());
        }
        let Some(v) = self.vertex.vaos.get_mut(array) else {
            return Err(GlError::invalid_operation("glBindVertexArray: invalid vertex array"));
        };
        v.ever_bound = true;
        self.vertex.bound = array;
        Ok(())
    }

    /// The vertex array named by a DSA command (0 names the default vertex array only where it is usable).
    pub(crate) fn vao_named(&self, name: u32, cmd: &str) -> GlResult<u32> {
        if name == 0 && self.vertex.default_usable {
            return Ok(0);
        }
        if name != 0 && self.vertex.vaos.get(name).is_some_and(|v| v.ever_bound) {
            return Ok(name);
        }
        Err(GlError::invalid_operation(format!("{cmd}: {name} is not a vertex array object")))
    }

    /// The bound vertex array for state-setting commands (`GL_INVALID_OPERATION` when none is bound in the core
    /// profile).
    pub(crate) fn bound_vao(&self, cmd: &str) -> GlResult<u32> {
        if self.vertex.default_bound() && !self.vertex.default_usable {
            return Err(GlError::invalid_operation(format!("{cmd}: no vertex array object is bound")));
        }
        Ok(self.vertex.bound)
    }

    /// Makes sure `buffer` (non-zero) is a buffer object, creating the object of a generated name and marking it as
    /// bound (`glIsBuffer`), as the vertex buffer binding commands do. False: not a buffer name.
    fn touch_buffer(&mut self, buffer: u32) -> bool {
        let mut t = self.share.lock();
        if let Some(b) = t.buffers.get_mut(buffer) {
            b.ever_bound = true;
            return true;
        }
        if !t.buffers.is_name(buffer) {
            return false;
        }
        let mut b = Buffer::new();
        b.ever_bound = true;
        t.buffers.insert(buffer, b);
        true
    }

    // -- enables

    fn enable_attrib(&mut self, vao: u32, index: u32, on: bool, cmd: &str) -> GlResult<()> {
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
        }
        if let Some(v) = self.vertex.vao_mut(vao) {
            v.attribs[index as usize].enabled = on;
        }
        Ok(())
    }

    // Enable/DisableVertexAttribArray and VertexAttribDivisor list no error for a missing vertex array object
    // (GL 4.6 section 10.3); with none bound they update the (unused) default vertex array state.

    /// `glEnableVertexAttribArray` (`on`) / `glDisableVertexAttribArray`.
    pub fn enable_vertex_attrib_array(&mut self, index: u32, on: bool) -> GlResult<()> {
        let cmd = if on { "glEnableVertexAttribArray" } else { "glDisableVertexAttribArray" };
        self.enable_attrib(self.vertex.bound, index, on, cmd)
    }

    /// `glEnableVertexArrayAttrib` (`on`) / `glDisableVertexArrayAttrib`.
    pub fn enable_vertex_array_attrib(&mut self, vaobj: u32, index: u32, on: bool) -> GlResult<()> {
        let cmd = if on { "glEnableVertexArrayAttrib" } else { "glDisableVertexArrayAttrib" };
        let v = self.vao_named(vaobj, cmd)?;
        self.enable_attrib(v, index, on, cmd)
    }

    // -- formats

    /// Validation shared by `glVertexAttrib*Pointer` and `glVertexAttrib*Format` (GL 4.6 section 10.3.1-2).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn valid_attrib_format(
        &self,
        cmd: &str,
        index: u32,
        size: i32,
        ty: GLenum,
        normalized: bool,
        integer: bool,
        long: bool,
    ) -> GlResult<()> {
        attrib_format_check(self.vertex.limit, cmd, index, size, ty, normalized, integer, long)
    }
}

/// [`Context::valid_attrib_format`] of a context with `limit` vertex attributes (the threaded dispatch asks it too, see
/// `threading`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attrib_format_check(limit: usize, cmd: &str, index: u32, size: i32, ty: GLenum, normalized: bool, integer: bool, long: bool) -> GlResult<()> {
    if index as usize >= limit {
        return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
    }
    let bgra = size == GL_BGRA as i32;
    if !(1..=4).contains(&size) && !(bgra && !integer && !long) {
        return Err(GlError::invalid_value(format!("{cmd}: invalid size")));
    }
    let packed = ty == GL_INT_2_10_10_10_REV || ty == GL_UNSIGNED_INT_2_10_10_10_REV;
    let valid = if long {
        ty == GL_DOUBLE
    } else if integer {
        INT_TYPES.contains(&ty)
    } else {
        INT_TYPES.contains(&ty) || FLOAT_TYPES.contains(&ty) || ty == GL_UNSIGNED_INT_10F_11F_11F_REV
    };
    if !valid {
        return Err(GlError::invalid_enum(format!("{cmd}: invalid type 0x{ty:x}")));
    }
    if bgra && ty != GL_UNSIGNED_BYTE && !packed {
        return Err(GlError::invalid_operation(format!("{cmd}: GL_BGRA size requires UNSIGNED_BYTE or a packed type")));
    }
    if packed && size != 4 && !bgra {
        return Err(GlError::invalid_operation(format!("{cmd}: packed types require size 4 or GL_BGRA")));
    }
    if ty == GL_UNSIGNED_INT_10F_11F_11F_REV && size != 3 {
        return Err(GlError::invalid_operation(format!("{cmd}: GL_UNSIGNED_INT_10F_11F_11F_REV requires size 3")));
    }
    if bgra && !normalized {
        return Err(GlError::invalid_operation(format!("{cmd}: GL_BGRA size requires normalized = TRUE")));
    }
    Ok(())
}

impl Context {
    /// `GL_MAX_VERTEX_ATTRIB_STRIDE`.
    pub(crate) fn max_vertex_stride(&self) -> u64 {
        self.adapter.limits().max_vertex_buffer_array_stride
    }

    /// `glVertexAttribPointer` (`integer`: `glVertexAttribIPointer`, `long`: `glVertexAttribLPointer`). `pointer`
    /// is an offset into the bound `GL_ARRAY_BUFFER`, or a client address when none is bound.
    #[allow(clippy::too_many_arguments)]
    pub fn vertex_attrib_pointer(
        &mut self,
        index: u32,
        size: i32,
        ty: GLenum,
        normalized: bool,
        stride: i32,
        pointer: usize,
        integer: bool,
        long: bool,
    ) -> GlResult<()> {
        // OES_vertex_half_float: HALF_FLOAT_OES (0x8D61) is the 16-bit float type under its ES 2.0 name.
        let ty = if self.is_native_es() && ty == 0x8D61 { GL_HALF_FLOAT } else { ty };
        let cmd = if integer {
            "glVertexAttribIPointer"
        } else if long {
            "glVertexAttribLPointer"
        } else {
            "glVertexAttribPointer"
        };
        self.valid_attrib_format(cmd, index, size, ty, normalized, integer, long)?;
        if stride < 0 || stride as u64 > self.max_vertex_stride() {
            return Err(GlError::invalid_value(format!("{cmd}: invalid stride")));
        }
        let vao = self.bound_vao(cmd)?;
        let buf = self.bound_slot_name(Slot::Array);
        // Client-side arrays: only with vertex array object 0 of the compatibility profile (GL 4.6 compat 10.3.1).
        let client_ok = self.vertex.client_arrays && vao == 0;
        if buf == 0 && pointer != 0 && !client_ok {
            return Err(GlError::invalid_operation(format!(
                "{cmd}: client-side vertex arrays need vertex array object 0 (compatibility profile / OpenGL ES)"
            )));
        }
        let Some(v) = self.vertex.vao_mut(vao) else { return Ok(()) };
        let i = index as usize;
        let a = &mut v.attribs[i];
        a.size = size;
        a.ty = ty;
        a.normalized = normalized;
        a.integer = integer;
        a.long = long;
        a.relative_offset = 0;
        a.binding = index;
        a.pointer_stride = stride;
        a.pointer = pointer;
        let b = &mut v.bindings[i];
        b.buffer = buf;
        b.offset = if buf != 0 { pointer as i64 } else { 0 };
        b.client = if buf != 0 { 0 } else { pointer };
        b.stride = if stride != 0 { stride } else { attrib_byte_size(size, ty) as i32 };
        Ok(())
    }

    /// `glVertexAttribFormat` / `IFormat` / `LFormat` on the vertex array `vao`.
    #[allow(clippy::too_many_arguments)]
    fn attrib_format(
        &mut self,
        vao: u32,
        index: u32,
        size: i32,
        ty: GLenum,
        normalized: bool,
        relative_offset: u32,
        integer: bool,
        long: bool,
        cmd: &str,
    ) -> GlResult<()> {
        self.valid_attrib_format(cmd, index, size, ty, normalized, integer, long)?;
        if i64::from(relative_offset) > MAX_RELATIVE_OFFSET {
            return Err(GlError::invalid_value(format!("{cmd}: relativeoffset exceeds GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET")));
        }
        if let Some(v) = self.vertex.vao_mut(vao) {
            let a = &mut v.attribs[index as usize];
            a.size = size;
            a.ty = ty;
            a.normalized = normalized;
            a.relative_offset = relative_offset;
            a.integer = integer;
            a.long = long;
        }
        Ok(())
    }

    /// OpenGL ES 3.1 section 10.3.2: the vertex attribute format / binding commands need a vertex array object other
    /// than 0.
    fn es_default_vao(&self, cmd: &str) -> GlResult<()> {
        if self.vertex.native_es && self.vertex.default_bound() {
            return Err(GlError::invalid_operation(format!("{cmd}: the default vertex array object is bound")));
        }
        Ok(())
    }

    /// OpenGL ES 3.1 section 10.5: indirect draws need a vertex array object other than 0, a draw indirect buffer and
    /// buffers for the enabled arrays (and the indices).
    pub fn es_indirect_ok(&self, cmd: &str, elements: bool) -> GlResult<()> {
        if !self.vertex.native_es {
            return Ok(());
        }
        let v = self.vertex.current_vao();
        let bad = if self.vertex.default_bound() {
            Some("the default vertex array object is bound")
        } else if self.bound_slot_name(Slot::DrawIndirect) == 0 {
            Some("no buffer is bound to GL_DRAW_INDIRECT_BUFFER")
        } else if elements && self.live_buffer_name(v.element_buffer) == 0 {
            Some("no element array buffer is bound")
        } else if v.attribs.iter().any(|a| a.enabled && self.live_buffer_name(v.bindings[a.binding as usize].buffer) == 0) {
            Some("an enabled vertex array has no buffer")
        } else {
            None
        };
        match bad {
            Some(m) => Err(GlError::invalid_operation(format!("{cmd}: {m}"))),
            None => Ok(()),
        }
    }

    /// `glVertexAttribFormat` (`integer`: `IFormat`, `long`: `LFormat`) on the bound vertex array.
    pub fn vertex_attrib_format(
        &mut self,
        index: u32,
        size: i32,
        ty: GLenum,
        normalized: bool,
        relative_offset: u32,
        integer: bool,
        long: bool,
    ) -> GlResult<()> {
        let cmd = if integer {
            "glVertexAttribIFormat"
        } else if long {
            "glVertexAttribLFormat"
        } else {
            "glVertexAttribFormat"
        };
        // (The TS engine has no ES check for LFormat: double attributes do not exist in ES.)
        if !long {
            self.es_default_vao(cmd)?;
        }
        let v = self.bound_vao(cmd)?;
        self.attrib_format(v, index, size, ty, normalized, relative_offset, integer, long, cmd)
    }

    /// `glVertexArrayAttribFormat` (`integer`: `IFormat`, `long`: `LFormat`).
    #[allow(clippy::too_many_arguments)]
    pub fn vertex_array_attrib_format(
        &mut self,
        vaobj: u32,
        index: u32,
        size: i32,
        ty: GLenum,
        normalized: bool,
        relative_offset: u32,
        integer: bool,
        long: bool,
    ) -> GlResult<()> {
        let cmd = if integer {
            "glVertexArrayAttribIFormat"
        } else if long {
            "glVertexArrayAttribLFormat"
        } else {
            "glVertexArrayAttribFormat"
        };
        let v = self.vao_named(vaobj, cmd)?;
        self.attrib_format(v, index, size, ty, normalized, relative_offset, integer, long, cmd)
    }

    // -- bindings

    fn attrib_binding(&mut self, vao: u32, attribindex: u32, bindingindex: u32, cmd: &str) -> GlResult<()> {
        if attribindex as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid attribute index")));
        }
        if bindingindex as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid binding index")));
        }
        if let Some(v) = self.vertex.vao_mut(vao) {
            v.attribs[attribindex as usize].binding = bindingindex;
        }
        Ok(())
    }

    /// `glVertexAttribBinding`.
    pub fn vertex_attrib_binding(&mut self, attribindex: u32, bindingindex: u32) -> GlResult<()> {
        const CMD: &str = "glVertexAttribBinding";
        self.es_default_vao(CMD)?;
        let v = self.bound_vao(CMD)?;
        self.attrib_binding(v, attribindex, bindingindex, CMD)
    }

    /// `glVertexArrayAttribBinding`.
    pub fn vertex_array_attrib_binding(&mut self, vaobj: u32, attribindex: u32, bindingindex: u32) -> GlResult<()> {
        const CMD: &str = "glVertexArrayAttribBinding";
        let v = self.vao_named(vaobj, CMD)?;
        self.attrib_binding(v, attribindex, bindingindex, CMD)
    }

    /// Binds a vertex buffer to a binding of vertex array `vao`; an error leaves the binding unchanged.
    fn bind_vertex_buffer_to(&mut self, vao: u32, bindingindex: u32, buffer: u32, offset: i64, stride: i32, cmd: &str) -> GlResult<()> {
        if bindingindex as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid binding index")));
        }
        if offset < 0 || stride < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset or stride")));
        }
        if stride as u64 > self.max_vertex_stride() {
            return Err(GlError::invalid_value(format!("{cmd}: stride exceeds GL_MAX_VERTEX_ATTRIB_STRIDE")));
        }
        if buffer != 0 && !self.touch_buffer(buffer) {
            return Err(GlError::invalid_operation(format!("{cmd}: {buffer} is not a buffer object name")));
        }
        if let Some(v) = self.vertex.vao_mut(vao) {
            let b = &mut v.bindings[bindingindex as usize];
            b.buffer = buffer;
            b.offset = offset;
            b.stride = stride;
            b.client = 0;
        }
        Ok(())
    }

    /// `glBindVertexBuffer`.
    pub fn bind_vertex_buffer(&mut self, bindingindex: u32, buffer: u32, offset: i64, stride: i32) -> GlResult<()> {
        const CMD: &str = "glBindVertexBuffer";
        self.es_default_vao(CMD)?;
        let v = self.bound_vao(CMD)?;
        self.bind_vertex_buffer_to(v, bindingindex, buffer, offset, stride, CMD)
    }

    /// `glVertexArrayVertexBuffer`.
    pub fn vertex_array_vertex_buffer(&mut self, vaobj: u32, bindingindex: u32, buffer: u32, offset: i64, stride: i32) -> GlResult<()> {
        const CMD: &str = "glVertexArrayVertexBuffer";
        let v = self.vao_named(vaobj, CMD)?;
        self.bind_vertex_buffer_to(v, bindingindex, buffer, offset, stride, CMD)
    }

    /// `glBindVertexBuffers` / `glVertexArrayVertexBuffers` (GL 4.6 section 10.3.1): an error in one entry leaves
    /// only that binding unchanged (the error is recorded, the other entries are bound). `buffers` `None` unbinds.
    #[allow(clippy::too_many_arguments)]
    fn bind_vertex_buffers_to(
        &mut self,
        vao: u32,
        first: u32,
        count: i32,
        buffers: Option<&[u32]>,
        offsets: Option<&[i64]>,
        strides: Option<&[i32]>,
        cmd: &str,
    ) -> GlResult<()> {
        if count < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative count")));
        }
        if first as usize + count as usize > self.vertex.limit {
            return Err(GlError::invalid_operation(format!("{cmd}: first + count exceeds GL_MAX_VERTEX_ATTRIB_BINDINGS")));
        }
        for i in 0..count as usize {
            let r = match buffers {
                Some(b) => self.bind_vertex_buffer_to(
                    vao,
                    first + i as u32,
                    b[i],
                    offsets.map_or(0, |o| o[i]),
                    strides.map_or(0, |s| s[i]),
                    cmd,
                ),
                None => self.bind_vertex_buffer_to(vao, first + i as u32, 0, 0, 16, cmd),
            };
            if let Err(e) = r {
                self.error(e);
            }
        }
        Ok(())
    }

    /// `glBindVertexBuffers`. The slices, when given, hold `count` entries.
    pub fn bind_vertex_buffers(
        &mut self,
        first: u32,
        count: i32,
        buffers: Option<&[u32]>,
        offsets: Option<&[i64]>,
        strides: Option<&[i32]>,
    ) -> GlResult<()> {
        const CMD: &str = "glBindVertexBuffers";
        let v = self.bound_vao(CMD)?;
        self.bind_vertex_buffers_to(v, first, count, buffers, offsets, strides, CMD)
    }

    /// `glVertexArrayVertexBuffers`.
    pub fn vertex_array_vertex_buffers(
        &mut self,
        vaobj: u32,
        first: u32,
        count: i32,
        buffers: Option<&[u32]>,
        offsets: Option<&[i64]>,
        strides: Option<&[i32]>,
    ) -> GlResult<()> {
        const CMD: &str = "glVertexArrayVertexBuffers";
        let v = self.vao_named(vaobj, CMD)?;
        self.bind_vertex_buffers_to(v, first, count, buffers, offsets, strides, CMD)
    }

    // -- divisors

    fn binding_divisor(&mut self, vao: u32, bindingindex: u32, divisor: u32, cmd: &str) -> GlResult<()> {
        if bindingindex as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid binding index")));
        }
        if let Some(v) = self.vertex.vao_mut(vao) {
            v.bindings[bindingindex as usize].divisor = divisor;
        }
        Ok(())
    }

    /// `glVertexBindingDivisor`.
    pub fn vertex_binding_divisor(&mut self, bindingindex: u32, divisor: u32) -> GlResult<()> {
        const CMD: &str = "glVertexBindingDivisor";
        self.es_default_vao(CMD)?;
        let v = self.bound_vao(CMD)?;
        self.binding_divisor(v, bindingindex, divisor, CMD)
    }

    /// `glVertexArrayBindingDivisor`.
    pub fn vertex_array_binding_divisor(&mut self, vaobj: u32, bindingindex: u32, divisor: u32) -> GlResult<()> {
        const CMD: &str = "glVertexArrayBindingDivisor";
        let v = self.vao_named(vaobj, CMD)?;
        self.binding_divisor(v, bindingindex, divisor, CMD)
    }

    /// `glVertexAttribDivisor`: also binds the attribute to the binding of the same index.
    pub fn vertex_attrib_divisor(&mut self, index: u32, divisor: u32) -> GlResult<()> {
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value("glVertexAttribDivisor: invalid index"));
        }
        let v = self.vertex.current_vao_mut();
        v.attribs[index as usize].binding = index;
        v.bindings[index as usize].divisor = divisor;
        Ok(())
    }

    // -- element buffer

    /// `glVertexArrayElementBuffer`.
    pub fn vertex_array_element_buffer(&mut self, vaobj: u32, buffer: u32) -> GlResult<()> {
        const CMD: &str = "glVertexArrayElementBuffer";
        let v = self.vao_named(vaobj, CMD)?;
        if buffer != 0 && !self.touch_buffer(buffer) {
            return Err(GlError::invalid_operation(format!("{CMD}: {buffer} is not a buffer object name")));
        }
        if let Some(v) = self.vertex.vao_mut(v) {
            v.element_buffer = buffer;
        }
        Ok(())
    }
}
