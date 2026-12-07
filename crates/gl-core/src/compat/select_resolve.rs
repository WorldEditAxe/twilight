//! Resolution of the recorded selection / feedback work at `glRenderMode` (port of `finishRenderMode` and
//! `assemblePrimitives` of `src/gl/compat/select-feedback.ts`): hit records with minimum / maximum depth, feedback
//! tokens per primitive, view volume clipping, facing / culling and polygon modes.

use super::raster_pos::clamp01;
use super::select_feedback::{
    FbVertex, FeedbackBuffer, NameOp, PrimitiveState, RenderModeEvent, RenderModeOutput, SelectBuffer,
};
use crate::enums::*;
use crate::types::GLenum;
use crate::Context;

/// A vertex of an assembled primitive: clip and window coordinates, color, texture coordinates.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OutVertex {
    pub clip: [f64; 4],
    pub win: [f64; 3],
    pub color: [f64; 4],
    pub tex: [f64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrimKind {
    Point,
    Line,
    Polygon,
}

/// An assembled, clipped primitive.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Primitive {
    pub kind: PrimKind,
    pub reset: bool,
    pub verts: Vec<OutVertex>,
}

fn lerp4(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t]
}

fn lerp(a: &FbVertex, b: &FbVertex, t: f64) -> FbVertex {
    FbVertex::new(lerp4(a.clip, b.clip, t), lerp4(a.color, b.color, t), lerp4(a.tex, b.tex, t))
}

/// The six view volume planes: `w + x >= 0`, `w - x >= 0`, ...
fn plane(i: usize, c: &[f64; 4]) -> f64 {
    let axis = c[i / 2];
    if i % 2 == 0 {
        c[3] + axis
    } else {
        c[3] - axis
    }
}

fn clip_poly(poly: Vec<FbVertex>) -> Vec<FbVertex> {
    let mut cur = poly;
    for pl in 0..6 {
        let mut next = Vec::new();
        for i in 0..cur.len() {
            let (a, b) = (&cur[i], &cur[(i + 1) % cur.len()]);
            let (da, db) = (plane(pl, &a.clip), plane(pl, &b.clip));
            if da >= 0.0 {
                next.push(a.clone());
            }
            if (da >= 0.0) != (db >= 0.0) {
                next.push(lerp(a, b, da / (da - db)));
            }
        }
        cur = next;
        if cur.is_empty() {
            break;
        }
    }
    cur
}

fn clip_line(a: &FbVertex, b: &FbVertex) -> Option<(FbVertex, FbVertex)> {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for pl in 0..6 {
        let (da, db) = (plane(pl, &a.clip), plane(pl, &b.clip));
        if da < 0.0 && db < 0.0 {
            return None;
        }
        if da < 0.0 {
            t0 = t0.max(da / (da - db));
        } else if db < 0.0 {
            t1 = t1.min(da / (da - db));
        }
    }
    if t0 > t1 {
        return None;
    }
    Some((if t0 > 0.0 { lerp(a, b, t0) } else { a.clone() }, if t1 < 1.0 { lerp(a, b, t1) } else { b.clone() }))
}

fn inside(v: &FbVertex) -> bool {
    let c = v.clip;
    c[3] > 0.0 && c[0].abs() <= c[3] && c[1].abs() <= c[3] && c[2].abs() <= c[3]
}

/// Primitive assembly, clipping (view volume), facing / culling and polygon modes of a captured draw (TS
/// `assemblePrimitives`). `select`: polygons are not clipped to a minimum of three vertices and are not drawn as
/// lines / points.
pub(crate) fn assemble_primitives(mode: GLenum, st: &PrimitiveState, verts: &[FbVertex], select: bool) -> Vec<Primitive> {
    let mut res: Vec<Primitive> = Vec::new();
    let n = verts.len();
    let to_out = |v: &FbVertex| OutVertex { clip: v.clip, win: Context::clip_to_window(v.clip, st), color: v.color, tex: v.tex };
    let emit_point = |res: &mut Vec<Primitive>, v: &FbVertex| {
        if inside(v) {
            res.push(Primitive { kind: PrimKind::Point, reset: false, verts: vec![to_out(v)] });
        }
    };
    let emit_line = |res: &mut Vec<Primitive>, a: &FbVertex, b: &FbVertex, reset: bool| {
        if let Some((c0, c1)) = clip_line(a, b) {
            res.push(Primitive { kind: PrimKind::Line, reset, verts: vec![to_out(&c0), to_out(&c1)] });
        }
    };
    let emit_polygon = |res: &mut Vec<Primitive>, poly: Vec<FbVertex>| {
        if poly.len() < 3 {
            return;
        }
        // Facing from the window-space signed area (GL 4.6 14.6.1).
        let w: Vec<[f64; 3]> = poly.iter().map(|v| Context::clip_to_window(v.clip, st)).collect();
        let mut area = 0.0;
        for i in 0..w.len() {
            let j = (i + 1) % w.len();
            area += w[i][0] * w[j][1] - w[j][0] * w[i][1];
        }
        let front = if st.front_face == GL_CCW { area > 0.0 } else { area < 0.0 };
        if st.cull && (st.cull_face == GL_FRONT_AND_BACK || (st.cull_face == GL_FRONT) == front) {
            return;
        }
        let pmode = st.modes[if front { 0 } else { 1 }];
        if pmode == GL_FILL || select {
            let c = clip_poly(poly);
            if c.len() >= 3 || (select && !c.is_empty()) {
                res.push(Primitive { kind: PrimKind::Polygon, reset: false, verts: c.iter().map(&to_out).collect() });
            }
            return;
        }
        if pmode == GL_LINE {
            for i in 0..poly.len() {
                emit_line(res, &poly[i], &poly[(i + 1) % poly.len()], i == 0);
            }
            return;
        }
        for v in &poly {
            emit_point(res, v);
        }
    };
    let mut first_line = true;
    match mode {
        GL_POINTS => {
            for v in verts {
                emit_point(&mut res, v);
            }
        }
        GL_LINES => {
            let mut i = 0;
            while i + 1 < n {
                emit_line(&mut res, &verts[i], &verts[i + 1], true);
                i += 2;
            }
        }
        GL_LINE_STRIP => {
            for i in 0..n.saturating_sub(1) {
                emit_line(&mut res, &verts[i], &verts[i + 1], first_line);
                first_line = false;
            }
        }
        GL_LINE_LOOP => {
            for i in 0..n.saturating_sub(1) {
                emit_line(&mut res, &verts[i], &verts[i + 1], first_line);
                first_line = false;
            }
            if n >= 2 {
                emit_line(&mut res, &verts[n - 1], &verts[0], false);
            }
        }
        GL_TRIANGLES => {
            let mut i = 0;
            while i + 2 < n {
                emit_polygon(&mut res, vec![verts[i].clone(), verts[i + 1].clone(), verts[i + 2].clone()]);
                i += 3;
            }
        }
        GL_TRIANGLE_STRIP => {
            for i in 0..n.saturating_sub(2) {
                let tri = if i & 1 == 1 { [i + 1, i, i + 2] } else { [i, i + 1, i + 2] };
                emit_polygon(&mut res, tri.iter().map(|&k| verts[k].clone()).collect());
            }
        }
        GL_TRIANGLE_FAN => {
            let mut i = 1;
            while i + 1 < n {
                emit_polygon(&mut res, vec![verts[0].clone(), verts[i].clone(), verts[i + 1].clone()]);
                i += 1;
            }
        }
        GL_QUADS => {
            let mut i = 0;
            while i + 3 < n {
                emit_polygon(&mut res, verts[i..i + 4].to_vec());
                i += 4;
            }
        }
        GL_QUAD_STRIP => {
            let mut i = 0;
            while i + 3 < n {
                emit_polygon(&mut res, vec![verts[i].clone(), verts[i + 1].clone(), verts[i + 3].clone(), verts[i + 2].clone()]);
                i += 2;
            }
        }
        GL_POLYGON => {
            if n >= 3 {
                emit_polygon(&mut res, verts.to_vec());
            }
        }
        _ => {}
    }
    res
}

/// JS `Math.round(x) >>> 0` of a clamped depth scaled to 32 bits.
fn depth_to_u32(z: f64) -> u32 {
    let v = (clamp01(z) * 4_294_967_295.0 + 0.5).floor();
    if v.is_nan() {
        0
    } else {
        v as u32
    }
}

impl Context {
    /// Resolves the recorded selection / feedback work into the buffer; returns `glRenderMode`'s value (TS
    /// `finishRenderMode`).
    pub(crate) fn finish_render_mode(&mut self, events: Vec<RenderModeEvent>, sel: Option<SelectBuffer>, fbk: Option<FeedbackBuffer>) -> i32 {
        if let Some(sel) = sel {
            let (out, records, overflow) = resolve_select(&events, sel.size.max(0) as usize);
            if let Some(mem) = sel.mem {
                mem.with(out.len() * 4, |b| {
                    for (i, v) in out.iter().enumerate() {
                        if let Some(c) = b.get_mut(i * 4..i * 4 + 4) {
                            c.copy_from_slice(&v.to_ne_bytes());
                        }
                    }
                });
            }
            self.compat.select.last_output = Some(RenderModeOutput::Select(out));
            return if overflow { -1 } else { records };
        }
        if let Some(fbk) = fbk {
            let (out, overflow) = self.resolve_feedback(&events, fbk.size.max(0) as usize);
            if let Some(mem) = fbk.mem {
                mem.with(out.len() * 4, |b| {
                    for (i, v) in out.iter().enumerate() {
                        if let Some(c) = b.get_mut(i * 4..i * 4 + 4) {
                            if fbk.fixed {
                                c.copy_from_slice(&((*v * 65536.0).round().clamp(-2147483648.0, 2147483647.0) as i32).to_ne_bytes());
                            } else {
                                c.copy_from_slice(&(*v as f32).to_ne_bytes());
                            }
                        }
                    }
                });
            }
            let len = out.len() as i32;
            self.compat.select.last_output = Some(RenderModeOutput::Feedback(out));
            return if overflow { -1 } else { len };
        }
        0
    }

    fn resolve_feedback(&self, events: &[RenderModeEvent], size: usize) -> (Vec<f64>, bool) {
        let mut out: Vec<f64> = Vec::new();
        let mut overflow = false;
        let mut put = |vals: &[f64]| {
            for &v in vals {
                if out.len() < size {
                    out.push(v);
                } else {
                    overflow = true;
                }
            }
        };
        for e in events {
            match e {
                RenderModeEvent::Token { token, values } => {
                    put(&[f64::from(*token)]);
                    put(values);
                }
                RenderModeEvent::Draw { mode, state, verts } => {
                    for p in assemble_primitives(*mode, state, verts, false) {
                        let vv: Vec<Vec<f64>> = p
                            .verts
                            .iter()
                            .map(|v| self.feedback_vertex_values([v.win[0], v.win[1], v.win[2], v.clip[3]], v.color, v.tex))
                            .collect();
                        match p.kind {
                            PrimKind::Point => {
                                put(&[f64::from(GL_POINT_TOKEN)]);
                                put(&vv[0]);
                            }
                            PrimKind::Line => {
                                put(&[f64::from(if p.reset { GL_LINE_RESET_TOKEN } else { GL_LINE_TOKEN })]);
                                put(&vv[0]);
                                put(&vv[1]);
                            }
                            PrimKind::Polygon => {
                                put(&[f64::from(GL_POLYGON_TOKEN), vv.len() as f64]);
                                for v in &vv {
                                    put(v);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        (out, overflow)
    }
}

/// The hit records of the selection events: (values written, records counted, overflow).
fn resolve_select(events: &[RenderModeEvent], size: usize) -> (Vec<u32>, i32, bool) {
    struct Acc {
        out: Vec<u32>,
        size: usize,
        records: i32,
        overflow: bool,
        stack: Vec<u32>,
        hit: bool,
        zmin: f64,
        zmax: f64,
    }
    impl Acc {
        fn flush(&mut self) {
            if !self.hit {
                return;
            }
            let mut rec = vec![self.stack.len() as u32, depth_to_u32(self.zmin), depth_to_u32(self.zmax)];
            rec.extend_from_slice(&self.stack);
            if self.out.len() + rec.len() > self.size {
                self.overflow = true;
            }
            if !self.overflow {
                self.records += 1;
            }
            for v in rec {
                if self.out.len() < self.size {
                    self.out.push(v);
                }
            }
            self.hit = false;
            self.zmin = f64::INFINITY;
            self.zmax = f64::NEG_INFINITY;
        }
        fn add_hit(&mut self, z: f64) {
            self.hit = true;
            self.zmin = self.zmin.min(z);
            self.zmax = self.zmax.max(z);
        }
    }
    let mut a = Acc { out: Vec::new(), size, records: 0, overflow: false, stack: Vec::new(), hit: false, zmin: f64::INFINITY, zmax: f64::NEG_INFINITY };
    for e in events {
        match e {
            RenderModeEvent::Names { op, name } => {
                a.flush();
                match op {
                    NameOp::Init => a.stack.clear(),
                    NameOp::Load => {
                        if let Some(t) = a.stack.last_mut() {
                            *t = *name;
                        }
                    }
                    NameOp::Push => a.stack.push(*name),
                    NameOp::Pop => {
                        a.stack.pop();
                    }
                }
            }
            RenderModeEvent::Hit { z } => a.add_hit(*z),
            RenderModeEvent::Draw { mode, state, verts } => {
                for p in assemble_primitives(*mode, state, verts, true) {
                    for v in &p.verts {
                        a.add_hit(v.win[2]);
                    }
                }
            }
            RenderModeEvent::Token { .. } | RenderModeEvent::DrawPending(_) => {}
        }
    }
    a.flush();
    (a.out, a.records, a.overflow)
}
