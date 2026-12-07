//! Memory-range hints and client element arrays of the vendor extensions: NV_vertex_array_range and
//! APPLE_vertex_array_range (one range state: the registry gives both the same tokens), NV_pixel_data_range,
//! APPLE_element_array and ATI_element_array.
//!
//! The ranges are hints: the engine copies no memory for them, so their state and errors are the extensions'
//! and nothing else changes. The element arrays are client index memory that the element draws read, with the
//! first index of the draw as an offset (`glDrawElementArrayAPPLE`) or the whole array (`glDrawElementArrayATI`).

use std::collections::HashMap;

use crate::buffers::BufRef;
use crate::compat::legacy_vertex_types::{S_COLOR, S_EDGE, S_INDEX, S_NORMAL, S_TEX};
use crate::vertex::S_VERTEX_ARRAY;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::{GLenum, GLint, GLsizei, GLuint};
use crate::{Context, GlError, GlResult};

/// The element array extensions, each with its own state (the enable token, type and pointer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementExt {
    Apple,
    Ati,
}

/// A vertex or pixel range: the memory of the range and whether it is valid.
#[derive(Clone, Copy, Debug, Default)]
struct Range {
    pointer: usize,
    length: GLsizei,
    valid: bool,
}

/// A client element array.
#[derive(Clone, Copy, Debug)]
struct Element {
    enabled: bool,
    ty: GLenum,
    pointer: usize,
}

/// The state of this module, per context.
#[derive(Debug)]
pub(crate) struct LegacyArrays {
    vertex_range: Range,
    vertex_range_enabled: bool,
    /// Indexed by [`pixel_index`].
    pixel_range: [Range; 2],
    pixel_range_enabled: [bool; 2],
    /// Indexed by [`ElementExt`] (APPLE, ATI).
    elements: [Element; 2],
    /// The object buffers of ATI_vertex_array_object: name to the usage they were created with.
    object_buffers: HashMap<u32, GLenum>,
    /// APPLE_texture_range: the range of each texture object (by name) that has one.
    texture_ranges: HashMap<u32, Range>,
    /// APPLE_texture_range: the storage hint of each texture object (by name); the default is `GL_STORAGE_SHARED_APPLE`.
    texture_storage: HashMap<u32, GLenum>,
}

impl Default for LegacyArrays {
    fn default() -> Self {
        let element = Element { enabled: false, ty: GL_UNSIGNED_INT, pointer: 0 };
        LegacyArrays {
            vertex_range: Range::default(),
            vertex_range_enabled: false,
            pixel_range: [Range::default(); 2],
            pixel_range_enabled: [false; 2],
            elements: [element; 2],
            object_buffers: HashMap::new(),
            texture_ranges: HashMap::new(),
            texture_storage: HashMap::new(),
        }
    }
}

/// The index of a pixel data range target (`GL_READ_PIXEL_DATA_RANGE_NV` / `GL_WRITE_PIXEL_DATA_RANGE_NV`).
fn pixel_index(target: GLenum) -> Option<usize> {
    match target {
        GL_READ_PIXEL_DATA_RANGE_NV => Some(0),
        GL_WRITE_PIXEL_DATA_RANGE_NV => Some(1),
        _ => None,
    }
}

fn element_index(ext: ElementExt) -> usize {
    match ext {
        ElementExt::Apple => 0,
        ElementExt::Ati => 1,
    }
}

/// The size in bytes of an index of `ty` (0 for an invalid type).
pub fn index_size(ty: GLenum) -> usize {
    match ty {
        GL_UNSIGNED_BYTE => 1,
        GL_UNSIGNED_SHORT => 2,
        GL_UNSIGNED_INT => 4,
        _ => 0,
    }
}

impl Context {
    /// `glNewObjectBufferATI`: a buffer object of `size` bytes, initialized from `data` (`None`: uninitialized).
    pub fn new_object_buffer(&mut self, size: GLsizei, data: Option<&[u8]>, usage: GLenum) -> GlResult<u32> {
        const CMD: &str = "glNewObjectBufferATI";
        let gl_usage = match usage {
            GL_STATIC_ATI => GL_STATIC_DRAW,
            GL_DYNAMIC_ATI => GL_DYNAMIC_DRAW,
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid usage"))),
        };
        if size < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: negative size")));
        }
        // (A buffer object from the start: a named command on a generated name without one is an error.)
        let name = self.create_buffers(1)?[0];
        self.buffer_data(BufRef::Named(name), i64::from(size), data, gl_usage)?;
        self.legacy_arrays.object_buffers.insert(name, usage);
        Ok(name)
    }

    /// `glIsObjectBufferATI`.
    pub fn is_object_buffer(&self, name: GLuint) -> bool {
        self.legacy_arrays.object_buffers.contains_key(&name)
    }

    /// The error of a command on a name that is not an object buffer.
    fn object_buffer_check(&self, cmd: &str, name: GLuint) -> GlResult<()> {
        if self.is_object_buffer(name) {
            Ok(())
        } else {
            Err(GlError::invalid_value(format!("{cmd}: not an object buffer")))
        }
    }

    /// `glUpdateObjectBufferATI`: `preserve` is `GL_PRESERVE_ATI` or `GL_DISCARD_ATI`.
    pub fn update_object_buffer(&mut self, name: GLuint, offset: GLuint, size: GLsizei, data: Option<&[u8]>, preserve: GLenum) -> GlResult<()> {
        const CMD: &str = "glUpdateObjectBufferATI";
        self.object_buffer_check(CMD, name)?;
        if !matches!(preserve, GL_PRESERVE_ATI | GL_DISCARD_ATI) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid preserve")));
        }
        if size < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: negative size")));
        }
        self.buffer_sub_data(BufRef::Named(name), i64::from(offset), i64::from(size), data)
    }

    /// `glFreeObjectBufferATI`.
    pub fn free_object_buffer(&mut self, name: GLuint) -> GlResult<()> {
        const CMD: &str = "glFreeObjectBufferATI";
        self.object_buffer_check(CMD, name)?;
        self.legacy_arrays.object_buffers.remove(&name);
        self.delete_buffers(&[name]);
        Ok(())
    }

    /// `glGetObjectBufferfvATI` / `glGetObjectBufferivATI`: `OBJECT_BUFFER_SIZE_ATI` or `OBJECT_BUFFER_USAGE_ATI`.
    pub fn object_buffer_param(&mut self, name: GLuint, pname: GLenum) -> GlResult<i64> {
        const CMD: &str = "glGetObjectBufferivATI";
        self.object_buffer_check(CMD, name)?;
        match pname {
            GL_OBJECT_BUFFER_SIZE_ATI => self.buffer_parameter(BufRef::Named(name), GL_BUFFER_SIZE),
            GL_OBJECT_BUFFER_USAGE_ATI => Ok(i64::from(self.legacy_arrays.object_buffers[&name])),
            _ => Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
    }

    /// `glMapObjectBufferATI`: maps the whole object buffer read-write.
    pub fn map_object_buffer(&mut self, name: GLuint) -> GlResult<*mut u8> {
        const CMD: &str = "glMapObjectBufferATI";
        self.object_buffer_check(CMD, name)?;
        self.map_buffer(BufRef::Named(name), GL_READ_WRITE)
    }

    /// `glUnmapObjectBufferATI`.
    pub fn unmap_object_buffer(&mut self, name: GLuint) -> GlResult<()> {
        const CMD: &str = "glUnmapObjectBufferATI";
        self.object_buffer_check(CMD, name)?;
        self.unmap_buffer(BufRef::Named(name)).map(|_| ())
    }

    /// `glGetArrayObjectivATI` / `glGetArrayObjectfvATI`: `ARRAY_OBJECT_BUFFER_ATI` or `ARRAY_OBJECT_OFFSET_ATI` of
    /// one of the conventional arrays.
    pub fn array_object_param(&self, array: GLenum, pname: GLenum) -> GlResult<i64> {
        const CMD: &str = "glGetArrayObjectivATI";
        let slot = match array {
            GL_VERTEX_ARRAY => S_VERTEX_ARRAY,
            GL_NORMAL_ARRAY => S_NORMAL,
            GL_COLOR_ARRAY => S_COLOR,
            GL_INDEX_ARRAY => S_INDEX,
            GL_TEXTURE_COORD_ARRAY => S_TEX + self.compat.imm.client_active_texture,
            GL_EDGE_FLAG_ARRAY => S_EDGE,
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid array"))),
        };
        let a = self.legacy_array(slot);
        match pname {
            GL_ARRAY_OBJECT_BUFFER_ATI => Ok(i64::from(a.buffer)),
            GL_ARRAY_OBJECT_OFFSET_ATI => Ok(a.pointer as i64),
            _ => Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
    }

    /// The texture object bound to `target` on the active unit, for the APPLE_texture_range commands.
    fn texture_range_name(&self, cmd: &str, target: GLenum) -> GlResult<u32> {
        if !matches!(target, GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let name = self.bound_texture_name(self.active_texture_unit(), target);
        if name == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: no texture bound to the target")));
        }
        Ok(name)
    }

    /// `glTextureRangeAPPLE`: the range of the texture bound to `target`.
    pub fn texture_range(&mut self, target: GLenum, length: GLsizei, pointer: usize) -> GlResult<()> {
        const CMD: &str = "glTextureRangeAPPLE";
        let name = self.texture_range_name(CMD, target)?;
        self.legacy_array_outside_begin_end(CMD)?;
        if length < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: negative length")));
        }
        let texs = &mut self.legacy_arrays.texture_ranges;
        if length == 0 || pointer == 0 {
            texs.remove(&name);
        } else {
            texs.insert(name, Range { pointer, length, valid: true });
        }
        Ok(())
    }

    /// `glGetTexParameterPointervAPPLE` with `GL_TEXTURE_RANGE_POINTER_APPLE`.
    pub fn texture_range_pointer(&self, target: GLenum) -> GlResult<usize> {
        let name = self.texture_range_name("glGetTexParameterPointervAPPLE", target)?;
        Ok(self.legacy_arrays.texture_ranges.get(&name).map_or(0, |r| r.pointer))
    }

    /// `glTexParameteri(target, GL_TEXTURE_STORAGE_HINT_APPLE, param)` (validated; the storage is the engine's).
    pub fn texture_storage_hint(&mut self, target: GLenum, param: GLint) -> GlResult<()> {
        const CMD: &str = "glTexParameteri";
        let name = self.texture_range_name(CMD, target)?;
        let storage = u32::try_from(param).ok().filter(|p| matches!(*p, GL_STORAGE_CLIENT_APPLE | GL_STORAGE_CACHED_APPLE | GL_STORAGE_SHARED_APPLE));
        let Some(storage) = storage else {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid storage hint")));
        };
        self.legacy_arrays.texture_storage.insert(name, storage);
        Ok(())
    }

    /// The storage hint of the texture bound to `target` (`glGetTexParameter*` with `GL_TEXTURE_STORAGE_HINT_APPLE`).
    pub fn texture_storage_hint_value(&self, target: GLenum) -> GlResult<GLenum> {
        let name = self.texture_range_name("glGetTexParameteriv", target)?;
        Ok(self.legacy_arrays.texture_storage.get(&name).copied().unwrap_or(GL_STORAGE_SHARED_APPLE))
    }

    /// `glGetVertexAttribArrayObjectfvATI` / `glGetVertexAttribArrayObjectivATI`: `ARRAY_OBJECT_BUFFER_ATI` or
    /// `ARRAY_OBJECT_OFFSET_ATI` of a generic attribute.
    pub fn vertex_attrib_array_object_param(&self, index: GLuint, pname: GLenum) -> GlResult<i64> {
        const CMD: &str = "glGetVertexAttribArrayObjectivATI";
        let v = self.vertex.current_vao();
        let binding = v.attribs.get(index as usize).map(|a| &v.bindings[a.binding as usize]);
        let Some(b) = binding else {
            return Err(GlError::invalid_value(format!("{CMD}: invalid index")));
        };
        match pname {
            GL_ARRAY_OBJECT_BUFFER_ATI => Ok(i64::from(self.live_buffer_name(b.buffer))),
            GL_ARRAY_OBJECT_OFFSET_ATI => Ok(b.offset),
            _ => Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
    }

    /// Whether the range and element commands may run: they are errors between `glBegin` and `glEnd`.
    fn legacy_array_outside_begin_end(&self, cmd: &str) -> GlResult<()> {
        if self.in_begin_end() {
            return Err(GlError::invalid_operation(format!("{cmd}: between glBegin and glEnd")));
        }
        Ok(())
    }

    /// Sets a range: a zero length or a null pointer releases it.
    fn set_range(range: &mut Range, length: GLsizei, pointer: usize) {
        *range = if length == 0 || pointer == 0 { Range::default() } else { Range { pointer, length, valid: true } };
    }

    /// `glVertexArrayRangeNV` and `glVertexArrayRangeAPPLE`.
    pub fn vertex_array_range(&mut self, cmd: &str, length: GLsizei, pointer: usize) -> GlResult<()> {
        self.legacy_array_outside_begin_end(cmd)?;
        if length < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative length")));
        }
        Self::set_range(&mut self.legacy_arrays.vertex_range, length, pointer);
        Ok(())
    }

    /// `glFlushVertexArrayRangeNV` and `glFlushVertexArrayRangeAPPLE`: no data is pending in the engine.
    pub fn flush_vertex_array_range(&self, cmd: &str) -> GlResult<()> {
        self.legacy_array_outside_begin_end(cmd)
    }

    /// `glVertexArrayParameteriAPPLE`: the storage hint is validated (it does not change the engine's storage).
    pub fn vertex_array_parameter(&self, pname: GLenum, param: GLint) -> GlResult<()> {
        if pname != GL_VERTEX_ARRAY_STORAGE_HINT_APPLE {
            return Err(GlError::invalid_enum("glVertexArrayParameteriAPPLE: invalid pname"));
        }
        let storage = u32::try_from(param).ok();
        if !storage.is_some_and(|p| matches!(p, GL_STORAGE_CLIENT_APPLE | GL_STORAGE_CACHED_APPLE | GL_STORAGE_SHARED_APPLE)) {
            return Err(GlError::invalid_enum("glVertexArrayParameteriAPPLE: invalid storage hint"));
        }
        Ok(())
    }

    /// `glPixelDataRangeNV`.
    pub fn pixel_data_range(&mut self, target: GLenum, length: GLsizei, pointer: usize) -> GlResult<()> {
        const CMD: &str = "glPixelDataRangeNV";
        let i = pixel_index(target).ok_or_else(|| GlError::invalid_enum(format!("{CMD}: invalid target")))?;
        self.legacy_array_outside_begin_end(CMD)?;
        if length < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: negative length")));
        }
        Self::set_range(&mut self.legacy_arrays.pixel_range[i], length, pointer);
        Ok(())
    }

    /// `glFlushPixelDataRangeNV`: no data is pending in the engine.
    pub fn flush_pixel_data_range(&self, target: GLenum) -> GlResult<()> {
        const CMD: &str = "glFlushPixelDataRangeNV";
        pixel_index(target).ok_or_else(|| GlError::invalid_enum(format!("{CMD}: invalid target")))?;
        self.legacy_array_outside_begin_end(CMD)
    }

    /// `glElementPointerAPPLE` and `glElementPointerATI`.
    pub fn element_pointer(&mut self, ext: ElementExt, cmd: &str, ty: GLenum, pointer: usize) -> GlResult<()> {
        if index_size(ty) == 0 {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid index type")));
        }
        self.legacy_arrays.elements[element_index(ext)].ty = ty;
        self.legacy_arrays.elements[element_index(ext)].pointer = pointer;
        Ok(())
    }

    /// The index type and the address of the first index of an element draw (`first` indices into the element
    /// array). Errors: no enabled element array, a negative `first`.
    pub fn element_draw_source(&self, cmd: &str, ext: ElementExt, first: i64) -> GlResult<(GLenum, usize)> {
        let e = self.legacy_arrays.elements[element_index(ext)];
        if !e.enabled {
            return Err(GlError::invalid_operation(format!("{cmd}: no enabled element array")));
        }
        if first < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative first")));
        }
        Ok((e.ty, e.pointer + first as usize * index_size(e.ty)))
    }

    /// Sets the enable state of a client state token of this module; `false` if the token is not one of them.
    pub(crate) fn set_legacy_array_enabled(&mut self, cap: GLenum, on: bool) -> bool {
        if let Some(i) = element_cap(cap) {
            self.legacy_arrays.elements[i].enabled = on;
        } else if cap == GL_VERTEX_ARRAY_RANGE_NV {
            self.legacy_arrays.vertex_range_enabled = on;
        } else if let Some(i) = pixel_index(cap) {
            self.legacy_arrays.pixel_range_enabled[i] = on;
        } else {
            return false;
        }
        true
    }

    /// The enable state of a token of this module (`glIsEnabled`); `None`: not one of them.
    pub(crate) fn legacy_array_enabled(&self, cap: GLenum) -> Option<bool> {
        if let Some(i) = element_cap(cap) {
            return Some(self.legacy_arrays.elements[i].enabled);
        }
        if cap == GL_VERTEX_ARRAY_RANGE_NV {
            return Some(self.legacy_arrays.vertex_range_enabled);
        }
        pixel_index(cap).map(|i| self.legacy_arrays.pixel_range_enabled[i])
    }

    /// The pointer of a range or element array (`glGetPointerv`); `None`: not one of them.
    pub(crate) fn legacy_array_pointer(&self, pname: GLenum) -> Option<usize> {
        let l = &self.legacy_arrays;
        Some(match pname {
            GL_VERTEX_ARRAY_RANGE_POINTER_NV => l.vertex_range.pointer,
            GL_READ_PIXEL_DATA_RANGE_POINTER_NV => l.pixel_range[0].pointer,
            GL_WRITE_PIXEL_DATA_RANGE_POINTER_NV => l.pixel_range[1].pointer,
            GL_ELEMENT_ARRAY_POINTER_APPLE => l.elements[0].pointer,
            GL_ELEMENT_ARRAY_POINTER_ATI => l.elements[1].pointer,
            _ => return None,
        })
    }
}

/// The element array a client state token names (`GL_ELEMENT_ARRAY_APPLE` / `GL_ELEMENT_ARRAY_ATI`).
fn element_cap(cap: GLenum) -> Option<usize> {
    match cap {
        GL_ELEMENT_ARRAY_APPLE => Some(0),
        GL_ELEMENT_ARRAY_ATI => Some(1),
        _ => None,
    }
}

/// `glGet*` of the range and element array state; `None`: not one of its pnames.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let l = &ctx.legacy_arrays;
    let int = |v: i64| Some(Ok(Values::new(&[Value::Int(v)])));
    match pname {
        GL_VERTEX_ARRAY_RANGE_LENGTH_NV => int(i64::from(l.vertex_range.length)),
        GL_VERTEX_ARRAY_RANGE_VALID_NV => Some(Ok(Values::new(&[Value::Bool(l.vertex_range.valid)]))),
        GL_MAX_VERTEX_ARRAY_RANGE_ELEMENT_NV => int(65535),
        GL_ELEMENT_ARRAY_TYPE_APPLE => int(i64::from(l.elements[0].ty)),
        GL_ELEMENT_ARRAY_TYPE_ATI => int(i64::from(l.elements[1].ty)),
        GL_WRITE_PIXEL_DATA_RANGE_LENGTH_NV => int(i64::from(l.pixel_range[1].length)),
        GL_READ_PIXEL_DATA_RANGE_LENGTH_NV => int(i64::from(l.pixel_range[0].length)),
        _ => None,
    }
}

