//! Current (generic) vertex attribute values (`glVertexAttrib*`, packed and 64-bit variants) and the vertex
//! attribute / array queries. Ports `src/gl/vertex/current.ts`.
//!
//! The compatibility profile's conventional attributes (`glColor*`, `glNormal*` ...) are phase 5; their current
//! values live in the same table, at the slots of [`super::ff_attrib`].

use super::{ff_attrib, VertexArray, VAO_ATTRIB_SLOTS};
use crate::enums::*;
use crate::formats::unpack_r11g11b10f;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The current value of a vertex attribute: four components of the kind the last `glVertexAttrib*` gave.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum CurrentAttrib {
    Float([f32; 4]),
    Int([i32; 4]),
    Uint([u32; 4]),
    /// `glVertexAttribL*`: 4 doubles, stored exactly.
    Double([f64; 4]),
}

impl CurrentAttrib {
    /// The initial current value of attribute slot `slot` (GL 4.6 compatibility section 10.2.2): normal (0,0,1),
    /// color (1,1,1,1), color index 1, edge flag TRUE, everything else (0,0,0,1).
    pub(crate) fn initial(slot: usize) -> CurrentAttrib {
        let v = match slot {
            ff_attrib::NORMAL => [0.0, 0.0, 1.0, 1.0],
            ff_attrib::COLOR => [1.0, 1.0, 1.0, 1.0],
            ff_attrib::COLOR_INDEX | ff_attrib::EDGE_FLAG => [1.0, 0.0, 0.0, 1.0],
            ff_attrib::TANGENT => [1.0, 0.0, 0.0, 1.0],
            ff_attrib::BINORMAL => [0.0, 1.0, 0.0, 1.0],
            ff_attrib::WEIGHT => [1.0, 0.0, 0.0, 1.0],
            _ => [0.0, 0.0, 0.0, 1.0],
        };
        CurrentAttrib::Float(v)
    }

    /// The value as 4 doubles (for double-precision shader inputs).
    pub fn as_doubles(&self) -> [f64; 4] {
        match *self {
            CurrentAttrib::Float(v) => v.map(f64::from),
            CurrentAttrib::Int(v) => v.map(f64::from),
            CurrentAttrib::Uint(v) => v.map(f64::from),
            CurrentAttrib::Double(v) => v,
        }
    }

    fn values(&self) -> Values {
        let v: [Value; 4] = match *self {
            CurrentAttrib::Float(v) => v.map(|x| Value::Float(f64::from(x))),
            CurrentAttrib::Int(v) => v.map(|x| Value::Int(i64::from(x))),
            CurrentAttrib::Uint(v) => v.map(|x| Value::Int(i64::from(x))),
            CurrentAttrib::Double(v) => v.map(Value::Float),
        };
        Values::new(&v)
    }
}

/// `[x0.., 0, 0, 1]`: the first `n` components from `v`, the rest from the default (0, 0, 0, 1).
fn fill<T: Copy>(v: &[T], n: usize, dflt: [T; 4]) -> [T; 4] {
    let mut out = dflt;
    for (o, x) in out.iter_mut().zip(v.iter()).take(n) {
        *o = *x;
    }
    out
}

/// Unpacks a `glVertexAttribP*` value: (x, y, z, w) of the 2_10_10_10 types (signed / unsigned, normalized or
/// not), or (r, g, b, 1) of 10F_11F_11F; components beyond `n` keep the default (0, 0, 0, 1).
pub(crate) fn unpack_p(ty: GLenum, normalized: bool, value: u32, n: usize) -> [f64; 4] {
    let mut out = [0.0, 0.0, 0.0, 1.0];
    if ty == GL_UNSIGNED_INT_10F_11F_11F_REV {
        let c = unpack_r11g11b10f(value);
        for i in 0..3 {
            out[i] = if i < n { c[i] } else { 0.0 };
        }
        return out;
    }
    let comps = [value & 0x3ff, (value >> 10) & 0x3ff, (value >> 20) & 0x3ff, value >> 30];
    for i in 0..n.min(4) {
        let bits = if i == 3 { 2 } else { 10 };
        let mut c = i64::from(comps[i]);
        let signed = ty == GL_INT_2_10_10_10_REV;
        if signed && c >= 1 << (bits - 1) {
            c -= 1 << bits;
        }
        out[i] = if normalized {
            if signed {
                (c as f64 / ((1i64 << (bits - 1)) - 1) as f64).max(-1.0)
            } else {
                c as f64 / ((1i64 << bits) - 1) as f64
            }
        } else {
            c as f64
        };
    }
    out
}

impl Context {
    // -- current values

    fn check_attrib_index(&self, index: u32, cmd: &str) -> GlResult<usize> {
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
        }
        Ok(index as usize)
    }

    /// Between `glBegin` and `glEnd` generic attribute 0 provokes a vertex (TS `setAttrib` override of the
    /// compatibility vertex layer).
    fn attrib0_provokes(&mut self, i: usize) {
        if i == 0 && self.is_compat() && self.compat.imm.imm.is_some() {
            self.emit_vertex(None);
        }
    }

    /// Sets the current value of generic attribute `index` from `n` float components (the rest keep (0, 0, 0, 1)).
    /// Every `glVertexAttrib{1234}{fdsiub}[v]` ends here (the values arrive as doubles, rounded to float).
    pub fn set_attrib_float(&mut self, index: u32, v: &[f64], n: usize) -> GlResult<()> {
        let i = self.check_attrib_index(index, "glVertexAttrib")?;
        let vals = fill(v, n, [0.0, 0.0, 0.0, 1.0]);
        self.vertex.current[i] = CurrentAttrib::Float(vals.map(|x| x as f32));
        self.vertex.current_written |= 1 << i;
        self.attrib0_provokes(i);
        Ok(())
    }

    /// `glVertexAttribI*i[v]` (and the signed integer forms of `4bv` / `4sv`).
    pub fn set_attrib_int(&mut self, index: u32, v: &[i32], n: usize) -> GlResult<()> {
        let i = self.check_attrib_index(index, "glVertexAttrib")?;
        self.vertex.current[i] = CurrentAttrib::Int(fill(v, n, [0, 0, 0, 1]));
        self.vertex.current_written |= 1 << i;
        self.attrib0_provokes(i);
        Ok(())
    }

    /// `glVertexAttribI*ui[v]` (and the unsigned integer forms of `4ubv` / `4usv`).
    pub fn set_attrib_uint(&mut self, index: u32, v: &[u32], n: usize) -> GlResult<()> {
        let i = self.check_attrib_index(index, "glVertexAttrib")?;
        self.vertex.current[i] = CurrentAttrib::Uint(fill(v, n, [0, 0, 0, 1]));
        self.vertex.current_written |= 1 << i;
        self.attrib0_provokes(i);
        Ok(())
    }

    /// `glVertexAttribL*`: double-precision current value. `cmd` names the command in the error message.
    pub fn set_attrib_double(&mut self, index: u32, v: &[f64], n: usize, cmd: &str) -> GlResult<()> {
        let i = self.check_attrib_index(index, cmd)?;
        self.vertex.current[i] = CurrentAttrib::Double(fill(v, n, [0.0, 0.0, 0.0, 1.0]));
        self.vertex.current_written |= 1 << i;
        self.attrib0_provokes(i);
        Ok(())
    }

    /// `glVertexAttrib4N{b,s,i,ub,us,ui}[v]`: the integer components `v` normalized to float (`signed`: divided by
    /// the type's maximum and clamped at -1, else divided by the maximum of the unsigned type, `divisor`).
    pub fn set_attrib_normalized(&mut self, index: u32, v: [f64; 4], divisor: f64, signed: bool) -> GlResult<()> {
        let c = v.map(|x| if signed { (x / divisor).max(-1.0) } else { x / divisor });
        self.set_attrib_float(index, &c, 4)
    }

    /// `glVertexAttribP{1234}ui[v]`: only the packed 2_10_10_10 types, plus 10F_11F_11F for one to three components
    /// (GL 4.6 section 10.2.1).
    pub fn vertex_attrib_p(&mut self, index: u32, n: usize, ty: GLenum, normalized: bool, value: u32) -> GlResult<()> {
        if ty != GL_INT_2_10_10_10_REV && ty != GL_UNSIGNED_INT_2_10_10_10_REV && !(ty == GL_UNSIGNED_INT_10F_11F_11F_REV && n < 4) {
            return Err(GlError::invalid_enum(format!("glVertexAttribP{n}ui: invalid type")));
        }
        self.set_attrib_float(index, &unpack_p(ty, normalized, value, n), n)
    }

    /// The current value of generic attribute `index` as 4 doubles (for double-precision shader inputs).
    pub fn current_attrib_doubles(&self, index: usize) -> [f64; 4] {
        self.vertex.current[index].as_doubles()
    }

    /// The current value of attribute slot `slot` (`< VAO_ATTRIB_SLOTS`).
    pub fn current_attrib(&self, slot: usize) -> CurrentAttrib {
        self.vertex.current[slot.min(VAO_ATTRIB_SLOTS - 1)]
    }

    // -- queries

    /// One vertex attribute parameter of vertex array `vao`.
    fn vertex_attrib_param(&self, vao: u32, index: u32, pname: GLenum) -> GlResult<Values> {
        let v: &VertexArray = self.vertex.vao(vao).unwrap_or(&self.vertex.default);
        let (Some(a), Some(c)) = (v.attribs.get(index as usize), self.vertex.current.get(index as usize)) else {
            return Err(GlError::invalid_value("glGetVertexAttrib: invalid index"));
        };
        let b = &v.bindings[a.binding as usize];
        let one = |x: Value| Ok(Values::new(&[x]));
        match pname {
            GL_VERTEX_ATTRIB_ARRAY_ENABLED => one(Value::Bool(a.enabled)),
            GL_VERTEX_ATTRIB_ARRAY_SIZE => one(Value::Int(i64::from(a.size))),
            // Legacy state: the stride given to glVertexAttrib*Pointer (GL 4.6 table 23.4), not the binding's.
            GL_VERTEX_ATTRIB_ARRAY_STRIDE => one(Value::Int(i64::from(a.pointer_stride))),
            GL_VERTEX_ATTRIB_ARRAY_TYPE => one(Value::Enum(a.ty)),
            GL_VERTEX_ATTRIB_ARRAY_NORMALIZED => one(Value::Bool(a.normalized)),
            GL_VERTEX_ATTRIB_ARRAY_INTEGER => one(Value::Bool(a.integer)),
            GL_VERTEX_ATTRIB_ARRAY_LONG => one(Value::Bool(a.long)),
            GL_VERTEX_ATTRIB_ARRAY_DIVISOR => one(Value::Int(i64::from(b.divisor))),
            GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING => one(Value::Int(i64::from(self.live_buffer_name(b.buffer)))),
            GL_VERTEX_ATTRIB_BINDING => one(Value::Int(i64::from(a.binding))),
            GL_VERTEX_ATTRIB_RELATIVE_OFFSET => one(Value::Int(i64::from(a.relative_offset))),
            GL_CURRENT_VERTEX_ATTRIB => Ok(c.values()),
            _ => Err(GlError::invalid_enum("glGetVertexAttrib: invalid pname")),
        }
    }

    /// `glGetVertexAttrib{i,f,d,Ii,Iui,Ld}v`: in the core profile only `GL_CURRENT_VERTEX_ATTRIB` is available with
    /// no vertex array bound.
    pub fn get_vertex_attrib(&self, index: u32, pname: GLenum, cmd: &str) -> GlResult<Values> {
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
        }
        // In the compatibility profile generic attribute 0 has no current value (it aliases the vertex position).
        if self.is_compat() && index == 0 && pname == GL_CURRENT_VERTEX_ATTRIB {
            return Err(GlError::invalid_operation(format!("{cmd}: generic attribute 0 has no current value in the compatibility profile")));
        }
        if pname != GL_CURRENT_VERTEX_ATTRIB {
            self.bound_vao(cmd)?;
        }
        self.vertex_attrib_param(self.vertex.bound, index, pname)
    }

    /// `glGetVertexAttribPointerv`: the pointer (offset or client address) of the last `glVertexAttrib*Pointer`.
    pub fn get_vertex_attrib_pointer(&self, index: u32, pname: GLenum) -> GlResult<usize> {
        const CMD: &str = "glGetVertexAttribPointerv";
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{CMD}: invalid index")));
        }
        if pname != GL_VERTEX_ATTRIB_ARRAY_POINTER {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid pname")));
        }
        self.bound_vao(CMD)?;
        Ok(self.vertex.current_vao().attribs[index as usize].pointer)
    }

    /// `glGetVertexArrayiv`.
    pub fn get_vertex_array_iv(&self, vaobj: u32, pname: GLenum) -> GlResult<Values> {
        const CMD: &str = "glGetVertexArrayiv";
        let name = self.vao_named(vaobj, CMD)?;
        if pname == GL_ELEMENT_ARRAY_BUFFER_BINDING {
            let e = self.vertex.vao(name).map_or(0, |v| v.element_buffer);
            return Ok(Values::new(&[Value::Int(i64::from(self.live_buffer_name(e)))]));
        }
        Err(GlError::invalid_enum(format!("{CMD}: invalid pname")))
    }

    /// `glGetVertexArrayIndexediv`.
    pub fn get_vertex_array_indexed_iv(&self, vaobj: u32, index: u32, pname: GLenum) -> GlResult<Values> {
        const CMD: &str = "glGetVertexArrayIndexediv";
        let name = self.vao_named(vaobj, CMD)?;
        // pnames of GL 4.6 section 10.5.
        const PNAMES: [GLenum; 9] = [
            GL_VERTEX_ATTRIB_ARRAY_ENABLED,
            GL_VERTEX_ATTRIB_ARRAY_SIZE,
            GL_VERTEX_ATTRIB_ARRAY_STRIDE,
            GL_VERTEX_ATTRIB_ARRAY_TYPE,
            GL_VERTEX_ATTRIB_ARRAY_NORMALIZED,
            GL_VERTEX_ATTRIB_ARRAY_INTEGER,
            GL_VERTEX_ATTRIB_ARRAY_LONG,
            GL_VERTEX_ATTRIB_ARRAY_DIVISOR,
            GL_VERTEX_ATTRIB_RELATIVE_OFFSET,
        ];
        if !PNAMES.contains(&pname) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid pname")));
        }
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{CMD}: invalid index")));
        }
        self.vertex_attrib_param(name, index, pname)
    }

    /// `glGetVertexArrayIndexed64iv`: `GL_VERTEX_BINDING_OFFSET`.
    pub fn get_vertex_array_indexed_64iv(&self, vaobj: u32, index: u32, pname: GLenum) -> GlResult<i64> {
        const CMD: &str = "glGetVertexArrayIndexed64iv";
        let name = self.vao_named(vaobj, CMD)?;
        if pname != GL_VERTEX_BINDING_OFFSET {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid pname")));
        }
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value(format!("{CMD}: invalid index")));
        }
        Ok(self.vertex.vao(name).map_or(0, |v| v.bindings[index as usize].offset))
    }
}
