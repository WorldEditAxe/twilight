//! EXT_direct_state_access: the vertex array queries and divisor commands that name their vertex array (port of
//! `glGetVertexArray*EXT` and `glVertexArrayVertexAttribDivisorEXT` of `src/gl/context-ext.ts`). Each runs the
//! selector-based command with the named vertex array made the bound one (`with_vertex_array`). The format /
//! binding commands map onto the GL 4.5 `glVertexArray*` commands in the API layer.

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlResult, Value, Values};

/// Texture coordinate array state: the index selects the client active texture.
const CLIENT_UNIT_PNAMES: [GLenum; 6] = [
    GL_TEXTURE_COORD_ARRAY,
    GL_TEXTURE_COORD_ARRAY_SIZE,
    GL_TEXTURE_COORD_ARRAY_TYPE,
    GL_TEXTURE_COORD_ARRAY_STRIDE,
    GL_TEXTURE_COORD_ARRAY_POINTER,
    GL_TEXTURE_COORD_ARRAY_BUFFER_BINDING,
];

/// `glGetVertexArrayIntegervEXT` pnames answered by `glGetPointerv` (EXT_direct_state_access: tables 6.6-6.9).
const VAO_POINTER_PNAMES: [GLenum; 8] = [
    GL_VERTEX_ARRAY_POINTER,
    GL_COLOR_ARRAY_POINTER,
    GL_EDGE_FLAG_ARRAY_POINTER,
    GL_INDEX_ARRAY_POINTER,
    GL_NORMAL_ARRAY_POINTER,
    GL_TEXTURE_COORD_ARRAY_POINTER,
    GL_FOG_COORD_ARRAY_POINTER,
    GL_SECONDARY_COLOR_ARRAY_POINTER,
];

impl Context {
    /// `glGetVertexArrayIntegervEXT`.
    pub fn get_vertex_array_integer_ext(&mut self, vaobj: u32, pname: GLenum) -> GlResult<Values> {
        self.with_vertex_array("glGetVertexArrayIntegervEXT", vaobj, -1, |c| {
            // The *_ARRAY_POINTER tokens (GetPointerv state) return the pointer value, truncated to an integer.
            if VAO_POINTER_PNAMES.contains(&pname) {
                let p = c.get_pointer(pname).unwrap_or(0);
                return Ok(Values::new(&[Value::Int(i64::from(p as i32))]));
            }
            c.get(pname)
        })
    }

    /// `glGetVertexArrayPointervEXT`.
    pub fn get_vertex_array_pointer_ext(&mut self, vaobj: u32, pname: GLenum) -> GlResult<usize> {
        self.with_vertex_array("glGetVertexArrayPointervEXT", vaobj, -1, |c| c.get_pointer(pname))
    }

    /// `glGetVertexArrayIntegeri_vEXT`: texture coordinate array state of set `index`, or (other pnames) generic
    /// attribute `index` state.
    pub fn get_vertex_array_integer_indexed_ext(&mut self, vaobj: u32, index: u32, pname: GLenum) -> GlResult<Values> {
        const CMD: &str = "glGetVertexArrayIntegeri_vEXT";
        self.with_vertex_array(CMD, vaobj, -1, |c| {
            if CLIENT_UNIT_PNAMES.contains(&pname) {
                return c.with_client_unit(CMD, index, |c| c.get(pname));
            }
            c.get_vertex_attrib(index, pname, "glGetVertexAttribiv")
        })
    }

    /// `glGetVertexArrayPointeri_vEXT`.
    pub fn get_vertex_array_pointer_indexed_ext(&mut self, vaobj: u32, index: u32, pname: GLenum) -> GlResult<usize> {
        const CMD: &str = "glGetVertexArrayPointeri_vEXT";
        self.with_vertex_array(CMD, vaobj, -1, |c| {
            if pname == GL_TEXTURE_COORD_ARRAY_POINTER {
                return c.with_client_unit(CMD, index, |c| c.get_pointer(pname));
            }
            c.get_vertex_attrib_pointer(index, pname)
        })
    }

    /// `glVertexArrayVertexAttribDivisorEXT`.
    pub fn vertex_array_attrib_divisor_ext(&mut self, vaobj: u32, index: u32, divisor: u32) -> GlResult<()> {
        self.with_vertex_array("glVertexArrayVertexAttribDivisorEXT", vaobj, -1, |c| c.vertex_attrib_divisor(index, divisor))
    }
}
