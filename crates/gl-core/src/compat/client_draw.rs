//! Draws from client memory and immediate mode vertices (port of the draw override of `context-legacy-vertex.ts` and
//! `src/gl/compat/client-draw.ts`): quads / quad strips / polygons and edge-flagged primitives as triangle lists,
//! shader input planning (client arrays and immediate mode columns become client bindings of a temporary vertex array
//! snapshot), index / vertex range reading.
//!
//! Plumbing: `draw/hooks.rs::draw_pre_hook` calls [`Context::legacy_pre_draw`]. When the draw needs different inputs,
//! it stores a [`DrawOverride`] and runs the core draw routine again (`Context::draw`, which then passes through while
//! `legacy_depth > 0`); `draw/vxq_hooks.rs` answers `vao_snapshot` / `draw_current_attrib` from the override.
//! Client memory is read at draw time from its address (the application's contract, as in any GL).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::current_attribs::value_of;
use super::legacy_prims::*;
use super::legacy_vertex_types::*;
use crate::draw::vxq_hooks::{CurrentAttrib as DrawCurrent, CurrentKind, VaoAttrib, VaoBinding, VaoSnapshot};
use crate::draw::{DrawOpts, Indices};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The vertex array and current values a legacy draw uses instead of the bound ones (TS `plan`).
#[derive(Clone, Debug)]
pub struct DrawOverride {
    pub vao: VaoSnapshot,
    pub current: HashMap<usize, DrawCurrent>,
}

/// Largest block of client memory a draw reads / a decoded column set takes.
const MAX_CLIENT_BYTES: usize = 1 << 30;

/// A float vec4 as the draw path's current value.
fn float_current(v: [f64; 4]) -> DrawCurrent {
    let mut value = [0u8; 32];
    for (k, x) in v.iter().enumerate() {
        value[k * 4..k * 4 + 4].copy_from_slice(&(*x as f32).to_le_bytes());
    }
    DrawCurrent { kind: CurrentKind::Float, value }
}

/// How one shader input is fed (TS `InputDesc`).
#[derive(Clone)]
enum Desc {
    Keep,
    Const(DrawCurrent),
    Buf { buffer: u32, offset: u64, stride: i32, size: i32, ty: GLenum, normalized: bool, integer: bool, divisor: u32 },
    /// A column of the immediate mode vertices.
    ImmCol { ci: usize, kind: Kind },
    /// `parallel`: the component pointers of a GL_INTEL_parallel_arrays array (`spec` gives size, type and flags).
    Client { spec: ArraySpec, integer: bool, divisor: u32, parallel: Option<Vec<usize>> },
}

impl Context {
    // -- client memory

    /// Reads client memory (TS `readClient` for addresses). `None`: a null pointer or an unreadable size.
    pub(crate) fn read_client(&self, ptr: usize, start: i64, len: usize) -> Option<Vec<u8>> {
        if len == 0 {
            return Some(Vec::new());
        }
        if ptr == 0 || len > MAX_CLIENT_BYTES {
            return None;
        }
        let addr = ptr.checked_add_signed(isize::try_from(start).ok()?)?;

        // If a readClientMemory callback is registered, use it (wasm with the JS-provided callback).
        if let Some(ref callback) = self.read_client_memory {
            return callback(addr, len);
        }

        // Otherwise, read directly from the address (native or wasm without the callback).
        // SAFETY: client-side vertex arrays are the application's memory: the GL contract is that every address a
        // draw reads is valid (as in any OpenGL implementation); in wasm the address is a linear memory offset.
        Some(unsafe { std::slice::from_raw_parts(addr as *const u8, len) }.to_vec())
    }

    /// Bytes of array elements `min..=max`, TS `readArray`: element i is at `i * stride` from the pointer. A positive
    /// (or zero) stride keeps the elements where they are; a negative stride (IBM_vertex_array_lists) walks backwards,
    /// so the elements are gathered in index order: element i is at `(i - min) * |stride|` of the result.
    pub(crate) fn read_array(&self, spec: &ArraySpec, min: i64, max: i64) -> Option<Vec<u8>> {
        let eb = elem_bytes(spec.size, spec.ty) as i64;
        let step = spec.stride.abs();
        let len = (max - min).checked_mul(step)?.checked_add(eb)?;
        if len < 0 || len as usize > MAX_CLIENT_BYTES {
            return None;
        }
        let len = len as usize;
        // The lowest address: element `min` for a positive stride, element `max` for a negative one.
        let first = if spec.stride < 0 { max } else { min };
        let rel = spec.offset.checked_add(first.checked_mul(spec.stride)?)?;
        let raw = if spec.buffer != 0 {
            let start = i64::try_from(spec.pointer).ok()?.checked_add(rel)?;
            let t = self.share.lock();
            let b = t.buffers.get(spec.buffer)?;
            if !b.shadow_valid || (b.shadow.len() as u64) < b.size {
                return None;
            }
            let mut out = vec![0u8; len];
            if start >= 0 && (start as u64) < b.size {
                let s = start as usize;
                let e = (b.size as usize).min(s.saturating_add(len));
                out[..e - s].copy_from_slice(&b.shadow[s..e]);
            }
            out
        } else {
            self.read_client(spec.pointer, rel, len)?
        };
        if spec.stride >= 0 {
            return Some(raw);
        }
        let mut out = vec![0u8; len];
        for i in min..=max {
            let from = ((max - i) * step) as usize;
            let to = ((i - min) * step) as usize;
            out[to..to + eb as usize].copy_from_slice(&raw[from..from + eb as usize]);
        }
        Some(out)
    }

    /// The bytes of a parallel array's elements `min..=max`: element i holds the scalar i of each component pointer in
    /// turn (`spec.size` components, each `type_bytes(spec.ty)` long).
    pub(crate) fn read_parallel(&self, pointers: &[usize], spec: &ArraySpec, min: i64, max: i64) -> Option<Vec<u8>> {
        let sc = type_bytes(spec.ty);
        let n = usize::try_from(max - min + 1).ok()?;
        let blocks: Vec<Vec<u8>> = pointers.iter().map(|&p| self.read_client(p, min * sc as i64, n * sc)).collect::<Option<_>>()?;
        let k = blocks.len();
        let mut out = vec![0u8; n * sc * k];
        for i in 0..n {
            for (c, b) in blocks.iter().enumerate() {
                let at = (i * k + c) * sc;
                out[at..at + sc].copy_from_slice(&b[i * sc..(i + 1) * sc]);
            }
        }
        Some(out)
    }

    /// Whether the CPU knows the contents of buffer `name`.
    fn buffer_cpu_known(&self, name: u32) -> bool {
        self.share.lock().buffers.get(name).is_some_and(|b| b.shadow_valid && (b.shadow.len() as u64) >= b.size)
    }

    // -- index data

    /// The index values of an indexed draw (client array, or the element buffer's CPU copy) and the restart value
    /// (TS `indexValues`).
    pub(crate) fn legacy_index_values(&self, o: &DrawOpts) -> Option<(Vec<u32>, Option<u32>)> {
        let size = o.index_size() as usize;
        if size == 0 {
            return None;
        }
        let count = usize::try_from(o.count).unwrap_or(0);
        let vals: Vec<u32> = match &o.indices {
            Indices::Client(b) => decode_indices(b, 0, count, size),
            other => {
                let eb = self.vertex.current_vao().element_buffer;
                let off = other.offset() as usize;
                if eb == 0 || off % size != 0 {
                    return None;
                }
                let t = self.share.lock();
                let b = t.buffers.get(eb).filter(|b| b.shadow_valid && (b.shadow.len() as u64) >= b.size)?;
                decode_indices(&b.shadow, off, count, size)
            }
        };
        let type_max = match size {
            1 => 0xff,
            2 => 0xffff,
            _ => 0xffff_ffff,
        };
        let restart_nv = self.vertex.current_vao().primitive_restart_nv;
        let restart = if self.state.enabled(GL_PRIMITIVE_RESTART_FIXED_INDEX) == Some(true) {
            Some(type_max)
        } else if self.state.enabled(GL_PRIMITIVE_RESTART) == Some(true) || restart_nv {
            Some(self.state.raster.primitive_restart_index)
        } else {
            None
        };
        Some((vals, restart))
    }

    /// `[min, max]` vertex index read by a draw, including the base vertex (TS `vertexRange`).
    pub(crate) fn vertex_range(&self, o: &DrawOpts) -> Option<(i64, i64)> {
        if o.index_type.is_none() {
            return Some((o.first, o.first + o.count - 1));
        }
        let (vals, restart) = self.legacy_index_values(o)?;
        let mut min = i64::MAX;
        let mut max = i64::MIN;
        for &v in &vals {
            if Some(v) == restart {
                continue;
            }
            min = min.min(i64::from(v));
            max = max.max(i64::from(v));
        }
        if min > max {
            return Some((0, 0));
        }
        let bv = i64::from(o.base_vertex);
        Some(((min + bv).max(0), (max + bv).max(0)))
    }

    // -- quads, polygons, edge flags

    /// Edge flag of a vertex id; `None` when every edge is a boundary edge (TS `edgeFlagReader`).
    fn edge_flag_reader<'a>(&'a self, o: &DrawOpts) -> Option<Box<dyn Fn(i64) -> bool + 'a>> {
        if self.polygon_modes().iter().all(|&m| m == GL_FILL) {
            return None;
        }
        if let Some(s) = &self.compat.imm.sources {
            let e = s.edge.as_ref()?;
            return Some(Box::new(move |id| usize::try_from(id).ok().and_then(|i| e.get(i)).is_none_or(|&v| v != 0.0)));
        }
        let arr = self.legacy_array(S_EDGE);
        if !arr.enabled {
            // GL 4.6 compatibility 10.1.17 / 10.3.5: without the array every vertex takes the current edge flag.
            if self.slot_value(S_EDGE).1[0] != 0.0 {
                return None;
            }
            return Some(Box::new(|_: i64| false));
        }
        let bv = if o.index_type.is_some() { i64::from(o.base_vertex) } else { 0 };
        let spec = ArraySpec {
            buffer: arr.buffer,
            pointer: arr.pointer,
            offset: 0,
            stride: if arr.stride != 0 { i64::from(arr.stride) } else { 1 },
            size: 1,
            ty: GL_UNSIGNED_BYTE,
            normalized: false,
        };
        Some(Box::new(move |id| self.read_array(&spec, id + bv, id + bv).is_none_or(|d| d[0] != 0)))
    }

    /// Quads / quad strips / polygons (and edge-flagged primitives in polygon mode LINE / POINT) as indexed lists
    /// (TS `convertLegacyDraw`). `None`: nothing to draw.
    fn convert_legacy_draw(&self, func: &str, mode: GLenum, o: &DrawOpts) -> GlResult<Option<(GLenum, DrawOpts)>> {
        let (ids, restart): (Vec<u32>, Option<u32>) = if o.index_type.is_some() {
            self.legacy_index_values(o).ok_or_else(|| GlError::invalid_operation(format!("{func}: index data produced on the GPU cannot be decomposed on the CPU")))?
        } else {
            if o.count > 1 << 27 {
                return Err(GlError::out_of_memory(format!("{func}: too many vertices")));
            }
            ((0..o.count).map(|i| (o.first + i) as u32).collect(), None)
        };
        let polygon_mode = self.state.raster.polygon_mode;
        let edge_of = self.edge_flag_reader(o);
        let mut out: Vec<u32> = Vec::new();
        let mut out_mode = LegacyOutMode::Triangles;
        let masked = self.polygon_modes().iter().any(|&m| m != GL_FILL);
        let mut masks: Vec<u32> = Vec::new();
        // The GL primitive of each triangle (quads / polygons decomposed into triangles; gl_PrimitiveID), and the
        // primitives of the earlier segments.
        let mut prims: Vec<u32> = Vec::new();
        let mut prim_base = 0u32;
        let provoking_last = self.state.raster.provoking_vertex == GL_LAST_VERTEX_CONVENTION;
        let mut segment = |start: usize, end: usize| {
            let seg = &ids[start..end];
            let edge = edge_of.as_ref().map(|e| move |pos: usize| e(i64::from(seg[pos])));
            let edge_ref: Option<&dyn Fn(usize) -> bool> = edge.as_ref().map(|f| f as &dyn Fn(usize) -> bool);
            let before = out.len();
            if masked {
                let (i, m) = decompose_legacy_edges(mode, seg, provoking_last, edge_ref);
                out.extend(i);
                masks.extend(m);
            } else {
                let (m, i) = decompose_legacy(mode, seg, &DecomposeOptions { provoking_last, polygon_mode, edge: edge_ref });
                out_mode = m;
                out.extend(i);
            }
            if out_mode == LegacyOutMode::Triangles {
                let tris = ((out.len() - before) / 3) as u32;
                prims.extend(legacy_triangle_primitives(mode, tris).into_iter().map(|p| prim_base.saturating_add(p)));
                prim_base = prim_base.saturating_add(legacy_primitive_count(mode, tris));
            }
        };
        let (mut s, mut segments) = (0usize, 1u32);
        for i in 0..ids.len() {
            if restart == Some(ids[i]) {
                segment(s, i);
                s = i + 1;
                segments += 1;
            }
        }
        segment(s, ids.len());
        if out.is_empty() {
            return Ok(None);
        }
        // gl_PrimitiveID counts the quads / polygons, not their triangles: a divisor where every primitive has as many
        // triangles, else (polygons split by primitive restart) the primitive of each triangle in its word after the
        // indices (`DrawOpts::prim_words`; with the masks, in their upper bits).
        let tris = (out.len() / 3) as u32;
        let prim_divisor = if out_mode != LegacyOutMode::Triangles {
            1
        } else if mode == GL_QUADS || mode == GL_QUAD_STRIP {
            2
        } else if mode == GL_POLYGON && segments == 1 {
            tris
        } else {
            1
        };
        let prim_words = out_mode == LegacyOutMode::Triangles && (masked || (mode == GL_POLYGON && segments > 1)) && prims.len() == tris as usize;
        if prim_words {
            let shift = gl_shader::pulling::PRIM_WORD_SHIFT;
            if masked {
                for (m, p) in masks.iter_mut().zip(&prims) {
                    *m |= p << shift;
                }
            } else {
                masks = prims.iter().map(|p| p << shift).collect();
            }
        }
        let m = match out_mode {
            LegacyOutMode::Triangles => GL_TRIANGLES,
            LegacyOutMode::Lines => GL_LINES,
            LegacyOutMode::Points => GL_POINTS,
        };
        // The masks follow the indices in the same array (index count + triangle t: the mask of triangle t).
        let count = out.len();
        let mut bytes = Vec::with_capacity((count + masks.len()) * 4);
        for v in out.iter().chain(masks.iter()) {
            bytes.extend(v.to_le_bytes());
        }
        let opts = DrawOpts {
            count: count as i64,
            index_type: Some(GL_UNSIGNED_INT),
            indices: Indices::Client(Arc::from(bytes)),
            base_vertex: if o.index_type.is_some() { o.base_vertex } else { 0 },
            instances: o.instances,
            base_instance: o.base_instance,
            draw_id: o.draw_id,
            restart_resolved: true,
            edge_mask: masked,
            prim_divisor: (prim_divisor > 1).then_some(prim_divisor),
            prim_words,
            ..DrawOpts::default()
        };
        Ok(Some((m, opts)))
    }

    // -- shader input planning

    /// Shader inputs of the vertex stage: (location, attribute slot feeding it) (TS `shaderInputs`).
    fn shader_inputs(&self, vs: u32) -> Vec<(i64, usize)> {
        self.with_layout(vs, |_, l| {
            let mut out: Vec<(i64, usize)> = Vec::new();
            for a in &l.attributes {
                if a.location < 0 && a.slot.is_none() {
                    continue;
                }
                let n = (if let gl_shader::types::GType::Matrix(m) = &a.ty { i64::from(m.c) } else { 1 }) * a.size;
                let builtin = a.slot.or_else(|| builtin_slot(&a.name).map(|s| s as i64));
                for k in 0..n.clamp(0, 64) {
                    let loc = a.location + k;
                    if !out.iter().any(|o| o.0 == loc) {
                        out.push((loc, builtin.unwrap_or(loc).max(0) as usize));
                    }
                }
            }
            out
        })
        .unwrap_or_default()
    }

    /// Sources of the vertex shader inputs for a draw: `None` when the bound vertex array can be used as it is, else
    /// a temporary vertex array snapshot (and current values) to draw with (TS `planInputs`).
    fn plan_inputs(&mut self, func: &str, o: &DrawOpts) -> GlResult<Option<DrawOverride>> {
        // The fixed-function programs of the stages no program supplies (resolved per draw).
        self.ff_draw_prepare();
        let Some(vs) = self.active_stages().vs else { return Ok(None) };
        let inputs = self.shader_inputs(vs);
        let mut descs: Vec<(i64, Desc)> = Vec::new();
        let mut needed = false;
        for &(loc, slot) in &inputs {
            let d = if let Some(s) = &self.compat.imm.sources {
                match s.cols.iter().find(|c| c.0 == slot) {
                    Some(&(_, ci, kind)) => Desc::ImmCol { ci, kind },
                    None => match s.consts.as_ref().and_then(|c| c.get(&slot)) {
                        Some(v) => Desc::Const(float_current(*v)),
                        None => Desc::Const(self.draw_current_attrib(slot)),
                    },
                }
            } else {
                let vao = self.vertex.current_vao();
                match slot_source(vao, slot) {
                    None => {
                        if slot as i64 == loc {
                            Desc::Keep
                        } else {
                            Desc::Const(self.draw_current_attrib(slot))
                        }
                    }
                    // (A negative stride is not a vertex buffer stride: such an array is read as client memory.)
                    Some(src) if src.spec.buffer != 0 && src.spec.stride >= 0 => {
                        if slot as i64 == loc && slot < MAX_GENERIC && vao.attribs[slot].enabled {
                            Desc::Keep
                        } else {
                            Desc::Buf {
                                buffer: src.spec.buffer,
                                offset: (src.spec.pointer as i64 + src.spec.offset).max(0) as u64,
                                stride: src.spec.stride as i32,
                                size: src.spec.size,
                                ty: src.spec.ty,
                                normalized: src.spec.normalized,
                                integer: src.integer,
                                divisor: src.divisor,
                            }
                        }
                    }
                    Some(src) => {
                        let parallel = match self.compat.imm.gather.get(&slot) {
                            Some(crate::legacy_ff::Gather::Parallel { pointers, .. }) if self.compat.imm.parallel_mode => Some(pointers.clone()),
                            _ => None,
                        };
                        Desc::Client { spec: src.spec, integer: src.integer, divisor: src.divisor, parallel }
                    }
                }
            };
            let keep = matches!(d, Desc::Keep);
            if !keep {
                needed = true;
            }
            descs.push((loc, d.clone()));
            // Draw paths that read built-in inputs by their source slot (FF_ATTRIB) see the same source.
            if slot as i64 != loc && !keep {
                descs.push((slot as i64, d));
            }
        }
        if !needed {
            return Ok(None);
        }
        let imm = self.compat.imm.sources.clone();
        // Temporary vertex array: copy of the bound one with the planned sources.
        let mut tmp = self.vao_snapshot();
        let mut current: HashMap<usize, DrawCurrent> = HashMap::new();
        let max_loc = descs.iter().map(|d| d.0).max().unwrap_or(0).clamp(0, 1 << 16) as usize;
        while tmp.attribs.len() <= max_loc {
            tmp.attribs.push(VaoAttrib::default());
        }
        let mut imm_binding: Option<usize> = None;
        let mut clients: BTreeMap<u32, Vec<(usize, ArraySpec, bool, Option<Vec<usize>>)>> = BTreeMap::new();
        fn set_attrib(tmp: &mut VaoSnapshot, loc: usize, a: VaoAttrib, b: VaoBinding) {
            tmp.bindings.push(b);
            tmp.attribs[loc] = VaoAttrib { enabled: true, long: false, ..a };
            tmp.attribs[loc].binding = (tmp.bindings.len() - 1) as u32;
        }
        for (loc, d) in &descs {
            if *loc < 0 {
                continue;
            }
            let loc = *loc as usize;
            match d {
                Desc::Keep => {}
                Desc::Const(v) => {
                    tmp.attribs[loc].enabled = false;
                    current.insert(loc, *v);
                }
                Desc::Buf { buffer, offset, stride, size, ty, normalized, integer, divisor } => set_attrib(
                    &mut tmp,
                    loc,
                    VaoAttrib { size: *size, ty: *ty, normalized: *normalized, integer: *integer, ..VaoAttrib::default() },
                    VaoBinding { buffer: *buffer, offset: *offset, stride: *stride, divisor: *divisor, client: None },
                ),
                Desc::ImmCol { ci, kind } => {
                    let s = imm.as_ref().ok_or_else(|| GlError::invalid_operation("immediate mode source missing"))?;
                    let bi = *imm_binding.get_or_insert_with(|| {
                        tmp.bindings.push(VaoBinding { buffer: 0, offset: 0, stride: s.stride as i32, divisor: 0, client: Some(s.bytes.clone()) });
                        tmp.bindings.len() - 1
                    });
                    tmp.attribs[loc] = VaoAttrib {
                        enabled: true,
                        size: 4,
                        ty: match kind {
                            Kind::Float => GL_FLOAT,
                            Kind::Sint => GL_INT,
                            Kind::Uint => GL_UNSIGNED_INT,
                        },
                        normalized: false,
                        integer: *kind != Kind::Float,
                        long: false,
                        relative_offset: (*ci * 16) as u32,
                        binding: bi as u32,
                    };
                }
                Desc::Client { spec, integer, divisor, parallel } => {
                    clients.entry(*divisor).or_default().push((loc, *spec, *integer, parallel.clone()))
                }
            }
        }
        if !clients.is_empty() && o.count <= 0 {
            // Nothing is read: the inputs read their current values.
            for group in clients.values() {
                for (loc, ..) in group {
                    tmp.attribs[*loc].enabled = false;
                    current.insert(*loc, self.draw_current_attrib(*loc));
                }
            }
            clients.clear();
        }
        for (divisor, group) in &clients {
            let (min, max) = if *divisor != 0 {
                let min = i64::from(o.base_instance);
                (min, min + (o.instances - 1).max(0) / i64::from(*divisor))
            } else {
                self.vertex_range(o).ok_or_else(|| {
                    GlError::invalid_operation(format!("{func}: the vertex range of client-side arrays cannot be determined (index data produced on the GPU)"))
                })?
            };
            let n = usize::try_from(max - min + 1).unwrap_or(0);
            // (Plain 32-bit float arrays are copied as they are: `F32` (raw bytes, stride, components); the others are
            // decoded to f64 first.)
            enum Col {
                F64(Vec<f64>),
                F32(Vec<u8>, usize, usize),
            }
            let mut cols: Vec<(usize, Kind, Col)> = Vec::new();
            for (loc, spec, integer, parallel) in group {
                let unavailable = || GlError::invalid_operation(format!("{func}: client-side vertex array memory is not available"));
                // A parallel array is gathered into elements of `size` consecutive components.
                let (raw, stride) = match parallel {
                    Some(pointers) => (self.read_parallel(pointers, spec, min, max).ok_or_else(unavailable)?, elem_bytes(spec.size, spec.ty) as i64),
                    None => (self.read_array(spec, min, max).ok_or_else(unavailable)?, spec.stride.abs()),
                };
                let kind = if *integer { if is_signed_int(spec.ty) { Kind::Sint } else { Kind::Uint } } else { Kind::Float };
                if spec.ty == GL_FLOAT && !*integer && (1..=4).contains(&spec.size) && stride >= 0 {
                    cols.push((*loc, kind, Col::F32(raw, stride as usize, spec.size as usize)));
                    continue;
                }
                let mut data = Vec::with_capacity(n * 4);
                for i in 0..n {
                    data.extend(decode_element(&raw, (i as i64) * stride, spec.size, spec.ty, spec.normalized, *integer));
                }
                cols.push((*loc, kind, Col::F64(data)));
            }
            let stride = cols.len() * 16;
            let pre = (min.max(0) as usize).checked_mul(stride).filter(|&p| p <= MAX_CLIENT_BYTES);
            let total = pre.and_then(|p| n.checked_mul(stride).and_then(|d| d.checked_add(p))).filter(|&t| t <= MAX_CLIENT_BYTES);
            let (Some(pre), Some(total)) = (pre, total) else {
                return Err(GlError::out_of_memory(format!("{func}: client-side vertex arrays are too large")));
            };
            let mut bytes = vec![0u8; total];
            for (ci, (_, kind, col)) in cols.iter().enumerate() {
                let data = match col {
                    Col::F64(d) => d,
                    Col::F32(raw, estride, size) => {
                        // (As `decode_element`: an element out of the data reads (0, 0, 0, 1), missing components 0, 0, 1.)
                        const DEFAULT: [[u8; 4]; 4] = [[0; 4], [0; 4], [0; 4], 1f32.to_le_bytes()];
                        for v in 0..n {
                            let src = v * estride;
                            let inside = src + size * 4 <= raw.len();
                            for (k, d) in DEFAULT.iter().enumerate() {
                                let off = pre + v * stride + ci * 16 + k * 4;
                                if inside && k < *size {
                                    bytes[off..off + 4].copy_from_slice(&raw[src + k * 4..src + k * 4 + 4]);
                                } else {
                                    bytes[off..off + 4].copy_from_slice(d);
                                }
                            }
                        }
                        continue;
                    }
                };
                for v in 0..n {
                    for k in 0..4 {
                        let x = data[v * 4 + k];
                        let b = match kind {
                            Kind::Float => (x as f32).to_le_bytes(),
                            Kind::Sint => js_i32(x).to_le_bytes(),
                            Kind::Uint => js_u32(x).to_le_bytes(),
                        };
                        let off = pre + v * stride + ci * 16 + k * 4;
                        bytes[off..off + 4].copy_from_slice(&b);
                    }
                }
            }
            let bytes: Arc<[u8]> = Arc::from(bytes);
            for (ci, (loc, kind, _)) in cols.iter().enumerate() {
                set_attrib(
                    &mut tmp,
                    *loc,
                    VaoAttrib {
                        size: 4,
                        ty: match kind {
                            Kind::Float => GL_FLOAT,
                            Kind::Sint => GL_INT,
                            Kind::Uint => GL_UNSIGNED_INT,
                        },
                        integer: *kind != Kind::Float,
                        relative_offset: (ci * 16) as u32,
                        ..VaoAttrib::default()
                    },
                    VaoBinding { buffer: 0, offset: 0, stride: stride as i32, divisor: *divisor, client: Some(bytes.clone()) },
                );
            }
        }
        Ok(Some(DrawOverride { vao: tmp, current }))
    }

    // -- the draw override

    /// The legacy `draw` override (TS `draw` of `context-legacy-vertex.ts`), called before the core draw routine:
    /// `true` when the draw was handled (drawn through the override, or captured into a display list).
    pub(crate) fn legacy_pre_draw(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<bool> {
        // (Before the early returns: draws whose indices the GPU writes, indirect ones included, decompose polygons on
        // the GPU and read the edge flags from `legacy_edge_flag_source`.)
        self.prepare_edge_flag_false();
        if opts.indirect.is_some() && self.compat.imm.legacy_depth == 0 && self.indirect_client_edge_flags(mode, opts) {
            return self.indirect_with_client_edge_flags(func, mode, opts).map(|()| true);
        }
        if !self.vertex.client_arrays || self.compat.imm.legacy_depth > 0 || opts.indirect.is_some() {
            if let Some(c) = self.compat.imm.capture.as_mut() {
                c.failed = true;
                return Ok(true);
            }
            return Ok(false);
        }
        if mode == GL_TRIANGLE_LIST_SUN && self.compat.imm.legacy_depth == 0 {
            return self.triangle_list_draw(func, opts).map(|()| true);
        }
        self.resolve_array_lists();
        let passthrough = |this: &mut Context| -> GlResult<bool> {
            if let Some(c) = this.compat.imm.capture.as_mut() {
                c.failed = true;
                return Ok(true);
            }
            this.compat.imm.legacy_depth += 1;
            let r = this.draw(func, mode, opts.clone());
            this.compat.imm.legacy_depth -= 1;
            r.map(|()| true)
        };
        // (Invalid modes and counts: the draw's errors, before client data is read.)
        if opts.count < 0 || opts.instances < 0 || mode > GL_PATCHES {
            return passthrough(self);
        }
        let mut o = opts.clone();
        let imm_sources = self.compat.imm.sources.is_some();
        let eb = self.vertex.current_vao().element_buffer;
        // Client-side indices that cannot be read (a null pointer).
        if o.index_type.is_some() && !imm_sources && eb == 0 && matches!(o.indices, Indices::None | Indices::Offset(_)) {
            if o.index_size() == 0 || o.count == 0 {
                return passthrough(self);
            }
            if self.compat.imm.capture.is_some() {
                if let Some(c) = self.compat.imm.capture.as_mut() {
                    c.failed = true;
                }
                return Ok(true);
            }
            return Err(GlError::invalid_operation(format!("{func}: no element array buffer is bound and the client index array cannot be read")));
        }
        if self.compat.imm.capture.is_some() {
            self.capture_draw(&o, mode);
            return Ok(true);
        }
        // Quads, quad strips, polygons; edge flags in polygon modes LINE / POINT.
        let masked = self.polygon_modes().iter().any(|&m| m != GL_FILL);
        let edge_flags = masked
            && (mode == GL_TRIANGLES || is_legacy_mode(mode))
            && match &self.compat.imm.sources {
                Some(s) => s.edge.is_some(),
                // (The current edge flag stands for a disabled array: a FALSE one flags every edge non-boundary.)
                None => self.legacy_array(S_EDGE).enabled || self.slot_value(S_EDGE).1[0] == 0.0,
            };
        // Index data written by the GPU: quads / quad strips / polygons (and edge-flagged triangles) are decomposed on the GPU
        // by the draw (`rewrite::draw_masked_polygons`).
        let mut gpu_indices = o.index_type.is_some() && !o.indices.is_client() && !imm_sources && eb != 0 && !self.buffer_cpu_known(eb);
        if edge_flags && !imm_sources {
            let arr = self.legacy_array(S_EDGE);
            if gpu_indices && arr.enabled && (arr.buffer == 0 || arr.stride < 0) {
                // An edge flag array in client memory: the decomposition on the GPU cannot read it, and which of its
                // elements the draw reads depends on the indices: they are read back (a wait for the GPU, only in this
                // case) and the draw is decomposed on the CPU.
                let size = u64::from(o.index_size());
                let (off, len) = (o.indices.offset(), o.count.max(0) as u64 * size);
                let fits = self.share.lock().buffers.get(eb).is_some_and(|b| off.checked_add(len).is_some_and(|e| e <= b.size));
                if fits && off % size.max(1) == 0 {
                    let bytes = self.read_buffer_range(eb, off, len, func)?;
                    o.indices = Indices::Client(Arc::from(bytes));
                    gpu_indices = false;
                }
            } else if !gpu_indices && !o.indices.is_client() && (o.index_type.is_none() || eb != 0) && arr.enabled && arr.buffer != 0 && arr.stride >= 0 && !self.buffer_cpu_known(arr.buffer) {
                // An edge flag array in a buffer whose contents exist only on the GPU: read by the decomposition on the GPU.
                gpu_indices = true;
            }
        }
        // Quads, quad strips and polygons are no geometry shader input primitive (see `draw/draw.rs`).
        if self.is_compat() && is_legacy_mode(mode) {
            let st = self.active_stages();
            let gs4 = st.gs.and_then(|p| self.with_stage(p, gl_shader::translator::ShaderStage::Geometry, |s| s.geometry4)).unwrap_or(false);
            if gs4 && st.tes.is_none() {
                return Err(GlError::invalid_operation(format!("{func}: quads and polygons cannot feed a geometry shader")));
            }
        }
        let mut m = mode;
        let mut converted = false;
        if ((self.is_compat() && is_legacy_mode(mode)) || edge_flags) && !gpu_indices {
            match self.convert_legacy_draw(func, mode, &o)? {
                None => return Ok(true),
                Some((nm, no)) => {
                    m = nm;
                    o = no;
                    converted = true;
                }
            }
        }
        let plan = self.plan_inputs(func, &o)?;
        // The bound vertex array as it is and the draw unconverted: the inner draw would be this one (`legacy_depth`
        // only stops this hook), so the draw goes on in place.
        if plan.is_none() && !converted && self.compat.imm.draw_override.is_none() {
            return Ok(false);
        }
        self.compat.imm.legacy_depth += 1;
        let prev = std::mem::replace(&mut self.compat.imm.draw_override, plan);
        let r = self.draw(func, m, o);
        self.compat.imm.draw_override = prev;
        self.compat.imm.legacy_depth -= 1;
        r.map(|()| true)
    }

    /// An indirect draw of the application (command in a buffer object the CPU cannot read) of triangles, quads or
    /// polygons drawn in polygon mode LINE / POINT with the edge flag array in client memory (GL 4.6 compatibility
    /// 10.1.17): the GPU decomposition cannot read that memory, and which of its elements the draw reads depends on the
    /// command. (Not with a geometry / tessellation stage: their output primitives take no edge flags.)
    fn indirect_client_edge_flags(&self, mode: GLenum, opts: &DrawOpts) -> bool {
        // (Internal draws of GPU commands, the rewrites', have no buffer name.)
        if !self.is_compat() || self.compat.imm.sources.is_some() || self.compat.imm.capture.is_some() || opts.indirect.as_ref().is_none_or(|i| i.buffer == 0) {
            return false;
        }
        if !matches!(mode, GL_TRIANGLES | GL_QUADS | GL_POLYGON) || self.polygon_modes().iter().all(|&m| m == GL_FILL) {
            return false;
        }
        let arr = self.legacy_array(S_EDGE);
        if !arr.enabled || (arr.buffer != 0 && arr.stride >= 0) {
            return false;
        }
        let st = self.active_stages();
        st.gs.is_none() && st.tes.is_none()
    }

    /// The draw of [`Self::indirect_client_edge_flags`]: the command (and the draw count of glMulti*IndirectCount) is
    /// read back (a wait for the GPU, only in this case) and drawn as the direct draw it describes, which decomposes the
    /// polygons on the CPU with their edge flags (`convert_legacy_draw`).
    fn indirect_with_client_edge_flags(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<()> {
        let Some(ind) = opts.indirect.clone() else { return Ok(()) };
        let word = |b: &[u8], i: usize| b.get(i * 4..i * 4 + 4).map_or(0, |c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        if let (Some((cb, _, co)), Some(di)) = (ind.count, ind.draw_index) {
            let c = self.read_buffer_range(cb, co, 4, func)?;
            if di >= word(&c, 0) {
                return Ok(());
            }
        }
        let o = if let Some(ty) = opts.index_type {
            let w = self.read_buffer_range(ind.buffer, ind.offset, 20, func)?;
            let size = u64::from(opts.index_size());
            DrawOpts {
                base_vertex: word(&w, 3) as i32,
                base_instance: word(&w, 4),
                draw_id: opts.draw_id,
                skip_accounting: opts.skip_accounting,
                ..DrawOpts::elements(i64::from(word(&w, 0)), ty, Indices::Offset(u64::from(word(&w, 2)) * size), i64::from(word(&w, 1)))
            }
        } else {
            let w = self.read_buffer_range(ind.buffer, ind.offset, 16, func)?;
            DrawOpts {
                first: i64::from(word(&w, 2)),
                count: i64::from(word(&w, 0)),
                instances: i64::from(word(&w, 1)),
                base_instance: word(&w, 3),
                draw_id: opts.draw_id,
                skip_accounting: opts.skip_accounting,
                ..DrawOpts::default()
            }
        };
        self.draw(func, mode, o)
    }

    /// Compatibility profile: the edge flag array (in a buffer object) of polygons drawn in polygon mode LINE / POINT
    /// (TS `edgeFlagSource`).
    pub(crate) fn legacy_edge_flag_source(&self) -> Option<(gpu::BufferId, u64, u64)> {
        if !self.is_compat() || self.compat.imm.sources.is_some() || self.polygon_modes().iter().all(|&m| m == GL_FILL) {
            return None;
        }
        let arr = self.legacy_array(S_EDGE);
        if !arr.enabled {
            // GL 4.6 compatibility 10.1.17 / 10.3.5: without the array every vertex takes the current edge flag. TRUE: every
            // edge is a boundary edge (no source); FALSE: a zeroed buffer read with stride 0 (`prepare_edge_flag_false`).
            if self.slot_value(S_EDGE).1[0] != 0.0 {
                return None;
            }
            return self.compat.legacy.edge_flag_false.map(|b| (b, 0, 0));
        }
        // (A negative list stride is read as client memory: see `read_array`.)
        if arr.buffer == 0 || arr.stride < 0 {
            return None;
        }
        let (gpu, _) = self.share.lock().buffers.get(arr.buffer)?.gpu()?;
        Some((gpu, arr.pointer as u64, if arr.stride != 0 { arr.stride as u64 } else { 1 }))
    }

    /// Makes the zeroed buffer of [`Context::legacy_edge_flag_source`] for a disabled edge flag array with a FALSE
    /// current edge flag (once per context; only while polygons are drawn as lines / points in that state).
    pub(crate) fn prepare_edge_flag_false(&mut self) {
        if self.compat.legacy.edge_flag_false.is_some() || !self.is_compat() || self.compat.imm.sources.is_some() || self.polygon_modes().iter().all(|&m| m == GL_FILL) {
            return;
        }
        if self.legacy_array(S_EDGE).enabled || self.slot_value(S_EDGE).1[0] != 0.0 {
            return;
        }
        let b = self.adapter.create_buffer(&gpu::BufferDesc { label: "edge flags FALSE", size: 16, usage: gpu::buffer_usage::STORAGE });
        self.compat.legacy.edge_flag_false = Some(b);
    }

    /// Indirect commands in client memory (TS `clientIndirectWords`).
    pub(crate) fn legacy_client_indirect_words(&self, func: &str, address: u64, words: usize) -> Option<GlResult<Vec<u32>>> {
        if !self.is_compat() || self.bound_buffer_name(GL_DRAW_INDIRECT_BUFFER) != 0 {
            return None;
        }
        let bytes = if address != 0 { self.read_client(address as usize, 0, words * 4) } else { None };
        Some(match bytes {
            Some(b) if b.len() >= words * 4 => Ok(b[..words * 4].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            _ => Err(GlError::invalid_operation(format!("{func}: no GL_DRAW_INDIRECT_BUFFER bound and the command cannot be read from client memory"))),
        })
    }

    /// The current value of `slot` for the draw (from the override while a legacy draw runs).
    pub(crate) fn override_current(&self, slot: usize) -> Option<DrawCurrent> {
        self.compat.imm.draw_override.as_ref()?.current.get(&slot).copied()
    }

    /// The vertex array snapshot of the draw override, if any.
    pub(crate) fn override_vao(&self) -> Option<VaoSnapshot> {
        self.override_vao_ref().cloned()
    }

    /// [`Context::override_vao`] by reference.
    pub(crate) fn override_vao_ref(&self) -> Option<&VaoSnapshot> {
        self.compat.imm.draw_override.as_ref().map(|o| &o.vao)
    }
}

/// `n` indices of `size` bytes at byte `off` of `bytes` (as many as fit), little endian.
fn decode_indices(bytes: &[u8], off: usize, n: usize, size: usize) -> Vec<u32> {
    let avail = bytes.len().saturating_sub(off) / size;
    let n = n.min(avail);
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let p = off + i * size;
        v.push(match size {
            1 => u32::from(bytes[p]),
            2 => u32::from(u16::from_le_bytes([bytes[p], bytes[p + 1]])),
            _ => u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]),
        });
    }
    v
}

/// Used by the capture path: the value kind of a current attribute.
#[allow(dead_code)]
pub(crate) fn kind_of(c: &crate::vertex::CurrentAttrib) -> Kind {
    value_of(c).0
}

#[cfg(test)]
mod tests {
    use crate::context::test_context_with;
    use crate::draw::DrawOpts;
    use crate::enums::*;
    use crate::{Context, ContextAttribs, Profile};

    fn compat() -> Context {
        test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn without_an_edge_flag_array_the_current_edge_flag_flags_the_edges() {
        let mut c = compat();
        c.polygon_mode(GL_FRONT_AND_BACK, GL_LINE).unwrap();
        // TRUE (the initial value): every edge is a boundary edge.
        assert!(c.edge_flag_reader(&DrawOpts::default()).is_none());
        c.edge_flag_cmd("glEdgeFlag", false).unwrap();
        let edge = c.edge_flag_reader(&DrawOpts::default()).expect("a FALSE current edge flag");
        assert!(!edge(0) && !edge(5));
    }

    #[test]
    fn gpu_decomposition_reads_a_false_current_edge_flag_from_a_constant_source() {
        let mut c = compat();
        c.polygon_mode(GL_FRONT_AND_BACK, GL_LINE).unwrap();
        // TRUE: every edge is a boundary edge, no source (and no buffer made).
        c.prepare_edge_flag_false();
        assert!(c.legacy_edge_flag_source().is_none());
        assert!(c.compat.legacy.edge_flag_false.is_none());
        // FALSE without the array: every vertex reads the zeroed buffer's first byte (offset 0, stride 0).
        c.edge_flag_cmd("glEdgeFlag", false).unwrap();
        c.prepare_edge_flag_false();
        let (b, off, stride) = c.legacy_edge_flag_source().expect("a constant FALSE edge flag source");
        assert_eq!((Some(b), off, stride), (c.compat.legacy.edge_flag_false, 0, 0));
        // Filled polygons have no edge flags.
        c.polygon_mode(GL_FRONT_AND_BACK, GL_FILL).unwrap();
        assert!(c.legacy_edge_flag_source().is_none());
    }
}
