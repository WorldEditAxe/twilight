//! The conventional vertex attribute commands (`glColor*`, `glNormal*`, `glTexCoord*`, `glMultiTexCoord*`,
//! `glSecondaryColor*`, `glFogCoord*`, `glIndex*`, `glEdgeFlag*`, `glVertex*` and the packed `*P*ui` forms), the
//! current values behind them and their queries (port of the generated commands at the end of
//! `src/gl/context-legacy-vertex.ts`, `setCurrent` / `setSlot` of `compat/immediate.ts`, and the current value part
//! of its `getParameter`).
//!
//! The values live in `Context::vertex.current` (phase 4's table, FF_ATTRIB slot layout). The gl-api layer converts
//! the typed arguments of each command (normalizing the integer suffixes with [`super::legacy_vertex_types::norm`])
//! and calls [`Context::attrib_cmd`] and friends.

use super::legacy_vertex_types::*;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::vertex::CurrentAttrib;
use crate::{Context, GlError, GlResult};

/// A current value as 4 numbers and its kind (doubles as floats), TS `valueOf`.
pub fn value_of(c: &CurrentAttrib) -> (Kind, [f64; 4]) {
    match *c {
        CurrentAttrib::Float(v) => (Kind::Float, v.map(f64::from)),
        CurrentAttrib::Int(v) => (Kind::Sint, v.map(f64::from)),
        CurrentAttrib::Uint(v) => (Kind::Uint, v.map(f64::from)),
        CurrentAttrib::Double(v) => (Kind::Float, v),
    }
}

/// Whether two current values are identical bit for bit (the TS compares the value objects: a setter always makes a
/// new one; equal bits are as good here).
pub fn same_value(a: &CurrentAttrib, b: &CurrentAttrib) -> bool {
    let bits = |c: &CurrentAttrib| -> (u8, [u64; 4]) {
        match *c {
            CurrentAttrib::Float(v) => (0, v.map(|x| u64::from(x.to_bits()))),
            CurrentAttrib::Int(v) => (1, v.map(|x| u64::from(x as u32))),
            CurrentAttrib::Uint(v) => (2, v.map(u64::from)),
            CurrentAttrib::Double(v) => (3, v.map(f64::to_bits)),
        }
    };
    bits(a) == bits(b)
}

/// `[x, y, z, w]` of the first `n` components (the rest: 0, 0, 0, 1).
pub fn pad(v: &[f64], n: usize) -> [f64; 4] {
    let mut o = [0.0, 0.0, 0.0, 1.0];
    for i in 0..n.min(4) {
        o[i] = v.get(i).copied().unwrap_or(0.0);
    }
    o
}

/// TS `unpackPacked`: the components of a packed attribute value (`None`: invalid type).
pub fn unpack_packed(ty: GLenum, value: u32, n: usize, normalized: bool) -> Option<[f64; 4]> {
    if ty != GL_INT_2_10_10_10_REV && ty != GL_UNSIGNED_INT_2_10_10_10_REV && !(ty == GL_UNSIGNED_INT_10F_11F_11F_REV && n == 3) {
        return None;
    }
    let mut e = decode_element(&value.to_le_bytes(), 0, 4, ty, normalized, false);
    if n < 4 {
        e[3] = 1.0;
    }
    if n < 3 {
        e[2] = 0.0;
    }
    if n < 2 {
        e[1] = 0.0;
    }
    Some(e)
}

impl Context {
    /// The current value of attribute slot `slot` as 4 numbers and its kind (TS `slotValue`).
    pub(crate) fn slot_value(&self, slot: usize) -> (Kind, [f64; 4]) {
        match self.vertex.current.get(slot) {
            Some(c) => value_of(c),
            None => (Kind::Float, initial_current(slot)),
        }
    }

    /// Sets the current value of a conventional attribute slot (TS `setCurrent` with the color material tracking of
    /// the fixed-function layer).
    pub(crate) fn set_current(&mut self, slot: usize, v: [f64; 4]) {
        if let Some(c) = self.vertex.current.get_mut(slot) {
            *c = CurrentAttrib::Float(v.map(|x| x as f32));
            self.vertex.current_written |= 1 << slot;
        }
        if slot == S_COLOR && self.compat.ff.enabled(GL_COLOR_MATERIAL) {
            self.apply_color_material();
        }
    }

    /// Sets the current value of an attribute slot; generic slots keep their integer kinds (TS `setSlot`).
    pub(crate) fn set_slot(&mut self, slot: usize, v: [f64; 4], kind: Kind) {
        if slot < MAX_GENERIC && kind != Kind::Float {
            if let Some(c) = self.vertex.current.get_mut(slot) {
                *c = if kind == Kind::Sint { CurrentAttrib::Int(v.map(js_i32)) } else { CurrentAttrib::Uint(v.map(js_u32)) };
                self.vertex.current_written |= 1 << slot;
            }
            return;
        }
        self.set_current(slot, v);
    }

    /// Attribute slot updates shared by the conventional attribute commands (TS `legacyAttrib`): attribute 0
    /// provokes a vertex.
    pub(crate) fn legacy_attrib(&mut self, slot: usize, v: [f64; 4]) {
        if slot == 0 {
            self.vertex_cmd(v);
        } else {
            self.set_slot(slot, v, Kind::Float);
        }
    }

    /// `glVertex*`: attribute 0 provokes a vertex (ignored outside `glBegin` / `glEnd`).
    pub(crate) fn vertex_cmd(&mut self, v: [f64; 4]) {
        if self.compat.imm.imm.is_some() {
            self.emit_vertex(Some(v));
        }
    }

    /// A conventional attribute command: `glVertex*` (slot 0), `glColor*`, `glNormal*`, `glSecondaryColor*`,
    /// `glFogCoord*`, `glTexCoord*` (the first texture coordinate set). `v` has the final 4 components.
    pub fn attrib_cmd(&mut self, cmd: &str, slot: usize, v: [f64; 4]) -> GlResult<()> {
        self.compat_only(cmd)?;
        self.legacy_attrib(slot, v);
        Ok(())
    }

    /// `glMultiTexCoord*`.
    pub fn multi_tex_coord_cmd(&mut self, cmd: &str, target: GLenum, v: [f64; 4]) -> GlResult<()> {
        self.compat_only(cmd)?;
        let unit = target.wrapping_sub(GL_TEXTURE0) as usize;
        if unit >= MAX_TEXTURE_COORDS {
            return Err(GlError::invalid_enum("glMultiTexCoord: invalid texture unit"));
        }
        self.legacy_attrib(S_TEX + unit, v);
        Ok(())
    }

    /// `glIndex*`.
    pub fn index_cmd(&mut self, cmd: &str, c: f64) -> GlResult<()> {
        self.compat_only(cmd)?;
        self.set_current(S_INDEX, [c, 0.0, 0.0, 1.0]);
        Ok(())
    }

    /// `glEdgeFlag` / `glEdgeFlagv`.
    pub fn edge_flag_cmd(&mut self, cmd: &str, flag: bool) -> GlResult<()> {
        self.compat_only(cmd)?;
        self.set_slot(S_EDGE, [if flag { 1.0 } else { 0.0 }, 0.0, 0.0, 1.0], Kind::Float);
        Ok(())
    }

    /// The packed commands (`glVertexP*ui`, `glTexCoordP*ui`, `glColorP*ui`, `glSecondaryColorP3ui`, `glNormalP3ui`):
    /// `slot` is the attribute slot, `n` the component count.
    pub fn packed_attrib_cmd(&mut self, cmd: &str, slot: usize, n: usize, ty: GLenum, value: u32, normalized: bool) -> GlResult<()> {
        self.compat_only(cmd)?;
        let e = unpack_packed(ty, value, n, normalized).ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid type")))?;
        self.legacy_attrib(slot, e);
        Ok(())
    }

    /// `glMultiTexCoordP*ui`.
    pub fn packed_multi_tex_coord_cmd(&mut self, cmd: &str, target: GLenum, n: usize, ty: GLenum, value: u32) -> GlResult<()> {
        self.compat_only(cmd)?;
        let unit = target.wrapping_sub(GL_TEXTURE0) as usize;
        if unit >= MAX_TEXTURE_COORDS {
            return Err(GlError::invalid_enum("glMultiTexCoordP: invalid texture unit"));
        }
        let e = unpack_packed(ty, value, n, false).ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid type")))?;
        self.legacy_attrib(S_TEX + unit, e);
        Ok(())
    }

    /// NV_half_float `glVertexAttrib{1..4}h[v]NV` (a generic attribute; the values are float already).
    pub fn vertex_attrib_half(&mut self, index: u32, v: [f64; 4], n: usize) -> GlResult<()> {
        self.compat_only("glVertexAttribhNV")?;
        self.set_attrib_float(index, &v, n)
    }

    /// NV_half_float `glVertexAttribs{1..4}hvNV`: `count` attributes of `comps` components in `vals`.
    pub fn vertex_attribs_half(&mut self, cmd: &str, index: u32, count: i32, comps: usize, vals: &[f64]) -> GlResult<()> {
        self.compat_only(cmd)?;
        if count < 0 {
            return Err(GlError::invalid_value("glVertexAttribs: negative count"));
        }
        for i in 0..count as usize {
            let v = vals.get(i * comps..(i + 1) * comps).unwrap_or(&[]);
            self.set_attrib_float(index.wrapping_add(i as u32), &pad(v, comps), 4)?;
        }
        Ok(())
    }

    /// A conventional command that has no effect (`glVertexWeighth*NV`: no vertex blending).
    pub fn noop_cmd(&self, cmd: &str) -> GlResult<()> {
        self.compat_only(cmd)
    }
}

/// `glGet*` of the current values and the edge flag (the current-value part of TS `getParameter`).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let cur = |s: usize| ctx.slot_value(s).1;
    let floats = |v: &[f64]| Values::new(&v.iter().map(|&x| Value::Float(x)).collect::<Vec<_>>());
    // Colours and normals convert to integers as normalized values (GL 4.6 section 2.2.2).
    let norms = |v: &[f64]| Values::new(&v.iter().map(|&x| Value::Normalized(x)).collect::<Vec<_>>());
    Some(Ok(match pname {
        GL_CURRENT_COLOR => norms(&cur(S_COLOR)),
        GL_CURRENT_SECONDARY_COLOR => norms(&cur(S_COLOR2)),
        GL_CURRENT_NORMAL => norms(&cur(S_NORMAL)[..3]),
        GL_CURRENT_FOG_COORD => floats(&cur(S_FOG)[..1]),
        GL_CURRENT_INDEX => Values::new(&[Value::Float(cur(S_INDEX)[0])]),
        GL_CURRENT_TEXTURE_COORDS => {
            let u = ctx.textures.active;
            floats(&if u < MAX_TEXTURE_COORDS { cur(S_TEX + u) } else { [0.0, 0.0, 0.0, 1.0] })
        }
        GL_EDGE_FLAG => Values::new(&[Value::Bool(cur(S_EDGE)[0] != 0.0)]),
        _ => return None,
    }))
}
