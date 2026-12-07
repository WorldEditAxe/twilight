//! Display list capture of draws from client arrays (port of `captureDraw` of `src/gl/compat/client-draw.ts` and the
//! captured-draw branches of `compileCommand` in `src/gl/compat/dispatch.ts`).
//!
//! The vertex data of a draw (and the element of a `glArrayElement`) is dereferenced when the list is compiled: the
//! draw command is run once in capture mode (the legacy draw hook turns it into [`Batch`]es instead of drawing), and
//! the list keeps the decoded columns, so later changes of the client arrays do not affect the list.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::client_arrays::ArrayOp;
use super::dispatch::ListFn;
use super::legacy_vertex_types::*;
use crate::draw::{DrawOpts, Indices};
use crate::types::GLenum;
use crate::Context;

/// One captured primitive batch (TS `captureBatches` entry).
#[derive(Clone, Debug)]
pub struct Batch {
    pub mode: GLenum,
    pub n: usize,
    pub cols: BTreeMap<usize, ColData>,
}

/// The capture of one draw / `glArrayElement` being compiled (TS `captureBatches`, `captureFailed`).
#[derive(Default)]
pub struct Capture {
    pub batches: Vec<Batch>,
    pub failed: bool,
    /// `glArrayElement` of the NV_primitive_restart index.
    pub restart: bool,
    /// `glArrayElement`: the attribute updates.
    pub ops: Option<Vec<ArrayOp>>,
}

impl Context {
    /// Display list compilation of a draw: captures the vertex data as immediate mode columns (TS `captureDraw`).
    pub(crate) fn capture_draw(&mut self, o: &DrawOpts, mode: GLenum) {
        let batches = self.capture_batches(o, mode);
        if let Some(c) = self.compat.imm.capture.as_mut() {
            match batches {
                Some(b) => c.batches.extend(b),
                None => c.failed = true,
            }
        }
    }

    fn capture_batches(&self, o: &DrawOpts, mode: GLenum) -> Option<Vec<Batch>> {
        if o.instances != 1 || o.base_instance != 0 {
            return None;
        }
        // -1: a primitive restart splits the draw into several primitives (one batch each).
        let ids: Vec<i64> = if o.index_type.is_some() {
            let (vals, restart) = self.legacy_index_values(o)?;
            let bv = i64::from(o.base_vertex);
            vals.iter().map(|&v| if Some(v) == restart { -1 } else { i64::from(v) + bv }).collect()
        } else {
            if o.count > 1 << 27 {
                return None;
            }
            (0..o.count).map(|i| o.first + i).collect()
        };
        let vao = self.vertex.current_vao();
        let mut slots = Vec::new();
        for s in 0..=S_EDGE {
            if s > MAX_GENERIC - 1 && s < S_COLOR {
                continue;
            }
            if let Some(src) = slot_source(vao, s) {
                slots.push((s, src));
            }
        }
        let mut segments: Vec<Vec<i64>> = vec![Vec::new()];
        for id in ids {
            if id < 0 {
                segments.push(Vec::new());
            } else if let Some(last) = segments.last_mut() {
                last.push(id);
            }
        }
        let mut out = Vec::new();
        for seg in segments {
            if seg.is_empty() {
                continue;
            }
            let min = *seg.iter().min()?;
            let max = *seg.iter().max()?;
            let mut cols = BTreeMap::new();
            for (slot, src) in &slots {
                let raw = self.read_array(&src.spec, min, max)?;
                let kind = if src.integer { if is_signed_int(src.spec.ty) { Kind::Sint } else { Kind::Uint } } else { Kind::Float };
                let mut data = Vec::with_capacity(seg.len() * 4);
                for &id in &seg {
                    let e = decode_element(&raw, (id - min) * src.spec.stride.abs(), src.spec.size, src.spec.ty, src.spec.normalized, src.integer);
                    if *slot == S_EDGE {
                        data.extend([if e[0] != 0.0 { 1.0 } else { 0.0 }, 0.0, 0.0, 1.0]);
                    } else {
                        data.extend(e);
                    }
                }
                cols.insert(*slot, ColData { kind, data });
            }
            out.push(Batch { mode, n: seg.len(), cols });
        }
        Some(out)
    }

    /// The captured-draw branch of TS `compileCommand`: runs `replay` (the command with copies of its arguments) in
    /// capture mode. The replay of the list item: the captured columns / array element updates, or `replay` itself
    /// when the command raised errors or its data cannot be read by the CPU (errors then are raised when the list is
    /// executed).
    pub(crate) fn compile_captured(&mut self, replay: ListFn) -> ListFn {
        let cp = self.checkpoint();
        // (Errors raised by the capture run are not the application's: the checkpoint restores the error state.)
        let _ = self.take_last_error();
        self.compat.imm.capture = Some(Capture::default());
        replay(self);
        let cap = self.compat.imm.capture.take().unwrap_or_default();
        let errored = self.take_last_error().is_some();
        self.rollback(cp);
        if errored || cap.failed {
            return replay;
        }
        if cap.restart {
            return Arc::new(|c: &mut Context| {
                let r = c.primitive_restart_nv_cmd();
                c.record(r);
            });
        }
        if let Some(ops) = cap.ops {
            return Arc::new(move |c: &mut Context| c.apply_array_ops(&ops));
        }
        let batches = Arc::new(cap.batches);
        Arc::new(move |c: &mut Context| {
            for b in batches.iter() {
                let r = c.draw_columns("glCallList", b.mode, b.n, &b.cols, None);
                c.record(r);
            }
        })
    }
}

#[allow(dead_code)]
fn _indices_used(_: &Indices) {}
