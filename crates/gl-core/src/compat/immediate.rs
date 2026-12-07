//! Immediate mode: `glBegin` / `glEnd`, vertex collection, `glRect*`, NV_primitive_restart (port of
//! `src/gl/compat/immediate.ts` and the `glBegin` / `glEnd` wrappers of `context-compat.ts` /
//! `context-arbprog.ts`).
//!
//! The vertices between `glBegin` and `glEnd` are collected per attribute slot (only the slots whose current value
//! changed since `glBegin` get a column); `glEnd` turns the columns into a client-side vertex buffer (a client
//! binding of the draw's vertex array snapshot, see `client_draw.rs`) and draws through [`Context::draw`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::current_attribs::{same_value, value_of};
use super::legacy_vertex_types::*;
use crate::draw::DrawOpts;
use crate::enums::*;
use crate::types::GLenum;
use crate::vertex::CurrentAttrib;
use crate::{Context, GlError, GlResult};

/// `glBegin` / `glEnd` state (TS `imm`): the current values at `glBegin` (`base`) and, for the slots changed since,
/// their value at each vertex (`cols`; the other slots keep their `glBegin` value at every vertex).
pub struct Imm {
    pub mode: GLenum,
    pub n: usize,
    pub base: Vec<CurrentAttrib>,
    pub cols: Vec<Option<ColData>>,
    /// The slots of `cols` that are `Some` (bit per slot).
    pub active: u128,
    pub pos: Option<[f64; 4]>,
    /// GL_TRIANGLE_LIST_SUN: the replacement code of each vertex.
    pub codes: Vec<u32>,
}

/// Vertices of an immediate-mode draw as a client-side buffer (TS `immSources` / `immConsts` / `immEdge`).
#[derive(Clone)]
pub struct ImmSources {
    /// The interleaved columns: `stride` bytes per vertex.
    pub bytes: Arc<[u8]>,
    pub stride: usize,
    /// (attribute slot, column index, kind).
    pub cols: Vec<(usize, usize, Kind)>,
    /// Constant inputs.
    pub consts: Option<HashMap<usize, [f64; 4]>>,
    /// Edge flags per vertex when some is false.
    pub edge: Option<Vec<f64>>,
}

/// The immediate-mode, client array and capture state of a compatibility context.
#[derive(Default)]
pub struct ImmState {
    pub(crate) imm: Option<Imm>,
    pub(crate) sources: Option<ImmSources>,
    /// > 0 while a legacy draw runs the core draw routine (TS `legacyDrawDepth`).
    pub(crate) legacy_depth: u32,
    /// The draw being captured into a display list (TS `captureBatches`, `captureFailed`, ...).
    pub(crate) capture: Option<super::client_capture::Capture>,
    /// The vertex array / current values the draw in progress uses instead of the bound ones (TS `plan`).
    pub(crate) draw_override: Option<super::client_draw::DrawOverride>,
    /// `glClientActiveTexture` as a texture coordinate set index (TS `clientActiveTexture`).
    pub(crate) client_active_texture: usize,
    /// GL_INTEL_parallel_arrays and GL_IBM_vertex_array_lists: how the client arrays of a slot are gathered (`legacy_ff.rs`).
    pub(crate) gather: std::collections::BTreeMap<usize, crate::legacy_ff::Gather>,
    /// `glEnable(GL_PARALLEL_ARRAYS_INTEL)`: the parallel arrays of `gather` are used by draws.
    pub(crate) parallel_mode: bool,
    /// The list element the next draw reads (the i-th sub-draw of glMultiModeDraw*IBM; 0 otherwise).
    pub(crate) list_index: usize,
    /// Vertex array objects bound through APPLE_vertex_array_object (they hold client arrays).
    pub(crate) apple_vaos: std::collections::HashSet<u32>,
}

impl Context {
    /// TS `ffIntegerError`: fixed-function fragment processing into an integer color buffer is invalid.
    fn imm_ff_integer_error(&self, cmd: &str) -> Option<GlError> {
        self.ff_integer_error(cmd)
    }

    /// `glBegin`.
    pub fn begin_cmd(&mut self, mode: GLenum) -> GlResult<()> {
        self.compat_only("glBegin")?;
        if let Some(e) = self.arb_invalid_program_error("glBegin") {
            return Err(e);
        }
        if self.compat.imm.imm.is_some() {
            return Err(GlError::invalid_operation("glBegin: already between glBegin and glEnd"));
        }
        if mode > GL_PATCHES && mode != GL_TRIANGLE_LIST_SUN {
            return Err(GlError::invalid_enum(format!("glBegin: invalid mode 0x{mode:x}")));
        }
        // GL 4.6 compatibility section 10.7: an incomplete draw framebuffer fails glBegin, which then has no effect
        // (no glBegin / glEnd pair is entered: the following glEnd is GL_INVALID_OPERATION).
        let fb = self.framebuffers.draw;
        if fb != 0 && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation("glBegin: draw framebuffer incomplete"));
        }
        if let Some(e) = crate::draw::redirect::dual_source_blend_error(self, "glBegin").or_else(|| self.imm_ff_integer_error("glBegin")) {
            return Err(e);
        }
        self.compat.imm.imm = Some(Imm {
            mode,
            n: 0,
            base: self.vertex.current[..CURRENT_SLOTS].to_vec(),
            cols: vec![None; CURRENT_SLOTS],
            active: 0,
            pos: None,
            codes: Vec::new(),
        });
        self.vertex.current_written = 0;
        self.set_in_begin_end(true);
        self.ff_begin(true);
        Ok(())
    }

    /// GL_TRIANGLE_LIST_SUN at `glEnd`: the vertices are reordered into the triangles their replacement codes assemble,
    /// and the primitive becomes GL_TRIANGLES.
    pub(crate) fn triangle_list_to_triangles(&mut self) {
        let Some(imm) = self.compat.imm.imm.as_mut() else { return };
        if imm.mode != GL_TRIANGLE_LIST_SUN {
            return;
        }
        let ids: Vec<usize> = crate::legacy_ff::triangle_list_assembly(&imm.codes).into_iter().flatten().collect();
        for col in imm.cols.iter_mut().flatten() {
            let mut data = Vec::with_capacity(ids.len() * 4);
            for &v in &ids {
                data.extend_from_slice(&col.data[v * 4..v * 4 + 4]);
            }
            col.data = data;
        }
        imm.n = ids.len();
        imm.mode = GL_TRIANGLES;
        imm.codes.clear();
    }

    /// `glEnd` (with the per-vertex materials and pending `glMaterial` calls of the fixed-function layer).
    pub fn end_cmd(&mut self) -> GlResult<()> {
        self.compat_only("glEnd")?;
        self.triangle_list_to_triangles();
        let changes = self.ff_take_imm_materials();
        let n = self.compat.imm.imm.as_ref().map_or(0, |i| i.n);
        let r = self.end_with_materials(&changes, n);
        self.ff_end();
        r
    }

    /// NV_primitive_restart `glPrimitiveRestartNV`: ends the current primitive and starts a new one of the same
    /// mode; outside `glBegin` / `glEnd`: `GL_INVALID_OPERATION`.
    pub fn primitive_restart_nv_cmd(&mut self) -> GlResult<()> {
        self.compat_only("glPrimitiveRestartNV")?;
        let Some(mode) = self.compat.imm.imm.as_ref().map(|i| i.mode) else {
            return Err(GlError::invalid_operation("glPrimitiveRestartNV: not between glBegin and glEnd"));
        };
        let r = self.end_cmd();
        self.record(r);
        self.begin_cmd(mode)
    }

    /// `glPrimitiveRestartIndexNV`.
    pub fn primitive_restart_index_nv_cmd(&mut self, index: u32) -> GlResult<()> {
        self.compat_only("glPrimitiveRestartIndexNV")?;
        if self.compat.imm.imm.is_some() {
            return Err(GlError::invalid_operation("glPrimitiveRestartIndexNV: between glBegin and glEnd"));
        }
        self.primitive_restart_index(index);
        Ok(())
    }

    /// Emits a vertex with the current values (between `glBegin` and `glEnd`). Only the slots whose current value
    /// changed since `glBegin` are recorded per vertex. `pos`: the `glVertex` position (the position becomes the
    /// current value of attribute 0 at `glEnd`), `None`: generic attribute 0 provoked the vertex.
    pub(crate) fn emit_vertex(&mut self, pos: Option<[f64; 4]>) {
        let code = self.legacy_ff.replacement_code;
        let Some(imm) = self.compat.imm.imm.as_mut() else { return };
        let cur = &self.vertex.current;
        let n = imm.n;
        if imm.mode == GL_TRIANGLE_LIST_SUN {
            imm.codes.push(code);
        }
        let mut start = 0;
        match pos {
            Some(p) => {
                let (bk, bv) = value_of(&imm.base[0]);
                let col = imm.cols[0].get_or_insert_with(|| {
                    let mut c = ColData { kind: if n == 0 { Kind::Float } else { bk }, data: Vec::new() };
                    for _ in 0..n {
                        c.data.extend(bv);
                    }
                    c
                });
                col.data.extend(p);
                imm.active |= 1;
                imm.pos = Some(p);
                start = 1;
            }
            None => imm.pos = None,
        }
        // Only the slots with a column, or written since glBegin, can differ from their glBegin values.
        let mut todo = (imm.active | self.vertex.current_written) >> start << start;
        while todo != 0 {
            let s = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            if s >= CURRENT_SLOTS {
                break;
            }
            if s == S_INDEX {
                continue;
            }
            let c = &cur[s];
            if imm.cols[s].is_none() {
                if same_value(c, &imm.base[s]) {
                    continue;
                }
                // First change: the earlier vertices had the glBegin value.
                let (bk, bv) = value_of(&imm.base[s]);
                let mut col = ColData { kind: if n == 0 { value_of(c).0 } else { bk }, data: Vec::new() };
                for _ in 0..n {
                    col.data.extend(bv);
                }
                imm.cols[s] = Some(col);
                imm.active |= 1 << s;
            }
            if let Some(col) = imm.cols[s].as_mut() {
                col.data.extend(value_of(c).1);
            }
        }
        imm.n += 1;
    }

    /// The part of `glEnd` the TS compat layer wraps: per-vertex materials of `glMaterial` calls between `glBegin`
    /// and `glEnd` are bound as a storage buffer for the draw.
    fn end_with_materials(&mut self, changes: &[crate::ff::ImmMaterial], n: usize) -> GlResult<()> {
        if changes.is_empty() || n == 0 {
            return self.end_inner();
        }
        // Shaders see in gl_FrontMaterial the material current at glBegin; the generated vertex shader reads the
        // records per vertex from the last shader storage binding point (TS `ffVertexMaterials`).
        let base = self.material_record();
        let mut data: Vec<u8> = Vec::with_capacity(n * 160);
        let (mut ci, mut cur) = (0, base);
        for v in 0..n {
            while ci < changes.len() && changes[ci].from <= v {
                cur = changes[ci].rec;
                ci += 1;
            }
            for f in cur {
                data.extend(f.to_le_bytes());
            }
        }
        let binding = (crate::buffers::MAX_SSBO_BINDINGS - 1) as u32;
        let name = IMM_MATERIAL_BUFFER;
        let saved = self.indexed_buffer_binding(GL_SHADER_STORAGE_BUFFER, binding);
        let ok = {
            self.ext_buffer(name);
            self.buffer_data(crate::buffers::BufRef::Named(name), data.len() as i64, Some(&data), GL_STREAM_DRAW).is_ok()
                && self.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding, name).is_ok()
        };
        if ok {
            self.compat.ff.vertex_materials = Some(i64::from(binding));
        }
        let r = self.end_inner();
        self.compat.ff.vertex_materials = None;
        if ok {
            match saved {
                Some(s) if s.size > 0 && self.bind_buffer_range(GL_SHADER_STORAGE_BUFFER, binding, s.name, s.offset as i64, s.size).is_ok() => {}
                Some(s) => {
                    let _ = self.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding, s.name);
                }
                None => {
                    let _ = self.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, binding, 0);
                }
            }
            self.delete_buffers(&[name]);
        }
        r
    }

    /// The immediate-mode `glEnd`: collects the vertices into attribute columns and draws them.
    fn end_inner(&mut self) -> GlResult<()> {
        let Some(imm) = self.compat.imm.imm.take() else {
            return Err(GlError::invalid_operation("glEnd: not between glBegin and glEnd"));
        };
        self.set_in_begin_end(false);
        // The last glVertex position becomes the current value of attribute 0.
        if let Some(p) = imm.pos {
            self.set_slot(0, p, Kind::Float);
        }
        if imm.n == 0 {
            return Ok(());
        }
        // Attributes that vary become per-vertex columns; the others are constant inputs.
        let mut cols: BTreeMap<usize, ColData> = BTreeMap::new();
        let mut consts: HashMap<usize, [f64; 4]> = HashMap::new();
        let mut imm = imm;
        for s in 0..CURRENT_SLOTS {
            if s == S_INDEX {
                continue;
            }
            let mut c = imm.cols[s].take();
            if c.is_none() && (s == 0 || s == S_EDGE) {
                // Always a column (the position; edge flags are read per vertex): the glBegin value at every vertex.
                let (bk, bv) = value_of(&imm.base[s]);
                let mut d = Vec::with_capacity(imm.n * 4);
                for _ in 0..imm.n {
                    d.extend(bv);
                }
                c = Some(ColData { kind: bk, data: d });
            }
            let Some(c) = c else {
                consts.insert(s, value_of(&imm.base[s]).1);
                continue;
            };
            let d = &c.data;
            let mut varies = s == 0;
            let mut i = 4;
            while !varies && i < d.len() {
                if d[i].to_bits() != d[i % 4].to_bits() {
                    varies = true;
                }
                i += 1;
            }
            if varies || s == S_EDGE {
                cols.insert(s, c);
            } else {
                consts.insert(s, [d[0], d[1], d[2], d[3]]);
            }
        }
        self.draw_columns("glEnd", imm.mode, imm.n, &cols, Some(consts))
    }

    /// Draws vertices given as vec4 columns per attribute slot (immediate mode, captured display list draws), TS
    /// `drawColumns`. The columns become one client-side vertex buffer of the draw's vertex array.
    pub(crate) fn draw_columns(&mut self, func: &str, mode: GLenum, n: usize, cols: &BTreeMap<usize, ColData>, consts: Option<HashMap<usize, [f64; 4]>>) -> GlResult<()> {
        let slots: Vec<usize> = cols.keys().copied().filter(|&s| s != S_EDGE).collect();
        let stride = (slots.len() * 16).max(16);
        let total = stride.checked_mul(n).filter(|&t| t <= 1 << 30).ok_or_else(|| GlError::out_of_memory(format!("{func}: too many vertices")))?;
        let mut bytes = vec![0u8; total];
        let mut descs = Vec::with_capacity(slots.len());
        for (ci, &s) in slots.iter().enumerate() {
            let c = &cols[&s];
            descs.push((s, ci, c.kind));
            for v in 0..n {
                for k in 0..4 {
                    let x = c.data.get(v * 4 + k).copied().unwrap_or(0.0);
                    let b = match c.kind {
                        Kind::Float => (x as f32).to_le_bytes(),
                        Kind::Sint => js_i32(x).to_le_bytes(),
                        Kind::Uint => js_u32(x).to_le_bytes(),
                    };
                    let o = v * stride + ci * 16 + k * 4;
                    bytes[o..o + 4].copy_from_slice(&b);
                }
            }
        }
        let edge = cols.get(&S_EDGE).and_then(|e| {
            let flags: Vec<f64> = e.data.iter().step_by(4).copied().collect();
            flags.iter().any(|&f| f == 0.0).then_some(flags)
        });
        let new = ImmSources { bytes: Arc::from(bytes), stride, cols: descs, consts, edge };
        let saved = self.compat.imm.sources.replace(new);
        let r = self.draw(func, mode, DrawOpts { first: 0, count: n as i64, ..DrawOpts::default() });
        self.compat.imm.sources = saved;
        r
    }

    /// `glRect*`: a polygon of the four corners.
    pub fn rect_cmd(&mut self, cmd: &str, x1: f64, y1: f64, x2: f64, y2: f64) -> GlResult<()> {
        self.compat_only(cmd)?;
        self.begin_cmd(GL_POLYGON)?;
        for (x, y) in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)] {
            self.vertex_cmd([x, y, 0.0, 1.0]);
        }
        self.end_cmd()
    }
}

/// The reserved name of the buffer holding the per-vertex materials of one `glEnd`.
const IMM_MATERIAL_BUFFER: u32 = 0xffff_fff0;

#[cfg(test)]
mod tests {
    use crate::context::test_context_with;
    use crate::enums::*;
    use crate::{Context, ContextAttribs, Profile};

    fn compat() -> Context {
        test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn begin_with_an_incomplete_draw_framebuffer_fails_and_has_no_effect() {
        let mut c = compat();
        let f = c.gen_framebuffers(1).unwrap()[0];
        c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
        assert_eq!(c.begin_cmd(GL_TRIANGLES).unwrap_err().code, GL_INVALID_FRAMEBUFFER_OPERATION);
        assert!(c.compat.imm.imm.is_none());
        assert_eq!(c.end_cmd().unwrap_err().code, GL_INVALID_OPERATION);
        c.bind_framebuffer(GL_FRAMEBUFFER, 0).unwrap();
        c.begin_cmd(GL_TRIANGLES).unwrap();
        c.end_cmd().unwrap();
    }
}
