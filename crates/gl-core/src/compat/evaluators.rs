//! Evaluators (GL 4.6 compatibility 12.1): `glMap*`, `glMapGrid*`, `glEvalCoord*`, `glEvalPoint*`, `glEvalMesh*`,
//! `glGetMap*` and the evaluator enables (port of `src/gl/compat/evaluators.ts`; the math is in `legacy_prims.rs`).

use std::collections::{BTreeSet, HashMap};

use super::legacy_prims::*;
use super::legacy_vertex_types::*;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `glMapGrid1` state.
#[derive(Clone, Copy, Debug)]
pub struct Grid1 {
    pub n: i32,
    pub u1: f64,
    pub u2: f64,
}

/// `glMapGrid2` state.
#[derive(Clone, Copy, Debug)]
pub struct Grid2 {
    pub un: i32,
    pub u1: f64,
    pub u2: f64,
    pub vn: i32,
    pub v1: f64,
    pub v2: f64,
}

/// The evaluator state of a context (TS `evalEnables`, `maps1`, `maps2`, `grid1`, `grid2`).
#[derive(Clone, Debug)]
pub struct EvalState {
    pub enables: BTreeSet<GLenum>,
    pub maps1: HashMap<GLenum, Map1>,
    pub maps2: HashMap<GLenum, Map2>,
    pub grid1: Grid1,
    pub grid2: Grid2,
}

impl Default for EvalState {
    fn default() -> Self {
        EvalState {
            enables: BTreeSet::new(),
            maps1: HashMap::new(),
            maps2: HashMap::new(),
            grid1: Grid1 { n: 1, u1: 0.0, u2: 1.0 },
            grid2: Grid2 { un: 1, u1: 0.0, u2: 1.0, vn: 1, v1: 0.0, v2: 1.0 },
        }
    }
}

impl Context {
    fn map1_of(&mut self, target: GLenum) -> Map1 {
        self.compat
            .eval
            .maps1
            .entry(target)
            .or_insert_with(|| {
                let d = map_default(target);
                Map1 { u1: 0.0, u2: 1.0, order: 1, k: d.len(), points: d }
            })
            .clone()
    }

    fn map2_of(&mut self, target: GLenum) -> Map2 {
        self.compat
            .eval
            .maps2
            .entry(target)
            .or_insert_with(|| {
                let d = map_default(target);
                Map2 { u1: 0.0, u2: 1.0, v1: 0.0, v2: 1.0, uorder: 1, vorder: 1, k: d.len(), points: d }
            })
            .clone()
    }

    /// `glMap1f` / `glMap1d`: validates, then asks `read` for the `n` values (`(order - 1) * stride + k` elements at
    /// `points`; `None`: a null pointer, zeros) to store.
    pub fn map1(&mut self, target: GLenum, u1: f64, u2: f64, stride: i32, order: i32, read: impl FnOnce(usize) -> Option<Vec<f64>>) -> GlResult<()> {
        self.compat_only("glMap1")?;
        if !is_map1(target) {
            return Err(GlError::invalid_enum("glMap1: invalid target"));
        }
        let k = map_components(target);
        if u1 == u2 {
            return Err(GlError::invalid_value("glMap1: u1 == u2"));
        }
        if (stride as usize) < k || stride < 0 {
            return Err(GlError::invalid_value("glMap1: stride < k"));
        }
        if !(1..=MAX_EVAL_ORDER).contains(&order) {
            return Err(GlError::invalid_value("glMap1: invalid order"));
        }
        let (order, stride) = (order as usize, stride as usize);
        let src = read((order - 1) * stride + k);
        let at = |i: usize| src.as_ref().and_then(|s| s.get(i)).copied().unwrap_or(0.0);
        let mut p = vec![0.0; order * k];
        for i in 0..order {
            for c in 0..k {
                p[i * k + c] = at(i * stride + c);
            }
        }
        self.compat.eval.maps1.insert(target, Map1 { u1, u2, order, k, points: p });
        Ok(())
    }

    /// `glMap2f` / `glMap2d`: `read` gets the number of elements to read (`(uorder - 1) * ustride + (vorder - 1) *
    /// vstride + k`).
    #[allow(clippy::too_many_arguments)]
    pub fn map2(&mut self, target: GLenum, u1: f64, u2: f64, ustride: i32, uorder: i32, v1: f64, v2: f64, vstride: i32, vorder: i32, read: impl FnOnce(usize) -> Option<Vec<f64>>) -> GlResult<()> {
        self.compat_only("glMap2")?;
        if !is_map2(target) {
            return Err(GlError::invalid_enum("glMap2: invalid target"));
        }
        let k = map_components(target);
        if u1 == u2 || v1 == v2 {
            return Err(GlError::invalid_value("glMap2: empty domain"));
        }
        if ustride < 0 || vstride < 0 || (ustride as usize) < k || (vstride as usize) < k {
            return Err(GlError::invalid_value("glMap2: stride < k"));
        }
        if !(1..=MAX_EVAL_ORDER).contains(&uorder) || !(1..=MAX_EVAL_ORDER).contains(&vorder) {
            return Err(GlError::invalid_value("glMap2: invalid order"));
        }
        let (uo, vo, us, vs) = (uorder as usize, vorder as usize, ustride as usize, vstride as usize);
        let src = read((uo - 1) * us + (vo - 1) * vs + k);
        let at = |i: usize| src.as_ref().and_then(|s| s.get(i)).copied().unwrap_or(0.0);
        let mut p = vec![0.0; uo * vo * k];
        for i in 0..uo {
            for j in 0..vo {
                for c in 0..k {
                    p[(i * vo + j) * k + c] = at(i * us + j * vs + c);
                }
            }
        }
        self.compat.eval.maps2.insert(target, Map2 { u1, u2, v1, v2, uorder: uo, vorder: vo, k, points: p });
        Ok(())
    }

    /// The number of values `glMap1*` reads for these arguments (0 when they are invalid): the display list size.
    pub fn map1_read_len(&self, target: GLenum, stride: i32, order: i32) -> usize {
        let k = map_components(target);
        if !is_map1(target) || stride < 0 || (stride as usize) < k || !(1..=MAX_EVAL_ORDER).contains(&order) {
            return 0;
        }
        (order as usize - 1) * stride as usize + k
    }

    /// The number of values `glMap2*` reads for these arguments (0 when they are invalid).
    pub fn map2_read_len(&self, target: GLenum, ustride: i32, uorder: i32, vstride: i32, vorder: i32) -> usize {
        let k = map_components(target);
        if !is_map2(target) || ustride < 0 || vstride < 0 || (ustride as usize) < k || (vstride as usize) < k {
            return 0;
        }
        if !(1..=MAX_EVAL_ORDER).contains(&uorder) || !(1..=MAX_EVAL_ORDER).contains(&vorder) {
            return 0;
        }
        (uorder as usize - 1) * ustride as usize + (vorder as usize - 1) * vstride as usize + k
    }

    /// `glMapGrid1*`.
    pub fn map_grid1(&mut self, un: i32, u1: f64, u2: f64) -> GlResult<()> {
        self.compat_only("glMapGrid1")?;
        if un <= 0 {
            return Err(GlError::invalid_value("glMapGrid1: un <= 0"));
        }
        self.compat.eval.grid1 = Grid1 { n: un, u1, u2 };
        Ok(())
    }

    /// `glMapGrid2*`.
    pub fn map_grid2(&mut self, un: i32, u1: f64, u2: f64, vn: i32, v1: f64, v2: f64) -> GlResult<()> {
        self.compat_only("glMapGrid2")?;
        if un <= 0 || vn <= 0 {
            return Err(GlError::invalid_value("glMapGrid2: un or vn <= 0"));
        }
        self.compat.eval.grid2 = Grid2 { un, u1, u2, vn, v1, v2 };
        Ok(())
    }

    /// Applies the enabled maps of a dimension at (u[, v]); the current values are left unchanged (TS `evalCoord`).
    pub(crate) fn eval_coord(&mut self, dim: u8, u: f64, v: f64) {
        let base = if dim == 1 { GL_MAP1_COLOR_4 } else { GL_MAP2_COLOR_4 };
        let on = |c: &Context, t: GLenum| c.compat.eval.enables.contains(&(base + (t - GL_MAP1_COLOR_4)));
        let ev = |c: &mut Context, t: GLenum| -> Vec<f64> {
            let target = base + (t - GL_MAP1_COLOR_4);
            if dim == 1 {
                eval_map1(&c.map1_of(target), u)
            } else {
                eval_map2(&c.map2_of(target), u, v).p
            }
        };
        let saved: Vec<(usize, [f64; 4])> = [S_COLOR, S_NORMAL, S_TEX, S_INDEX, S_TANGENT, S_BINORMAL].iter().map(|&s| (s, self.slot_value(s).1)).collect();
        if on(self, GL_MAP1_INDEX) {
            let c = ev(self, GL_MAP1_INDEX);
            self.set_slot(S_INDEX, [c[0], 0.0, 0.0, 1.0], Kind::Float);
        }
        if on(self, GL_MAP1_COLOR_4) {
            let c = ev(self, GL_MAP1_COLOR_4);
            self.set_slot(S_COLOR, [c[0], c[1], c[2], c[3]], Kind::Float);
        }
        if on(self, GL_MAP1_NORMAL) {
            let n = ev(self, GL_MAP1_NORMAL);
            self.set_slot(S_NORMAL, [n[0], n[1], n[2], 1.0], Kind::Float);
        }
        // GL_EXT_coordinate_frame: a one-dimensional tangent or binormal map sets the current tangent or binormal. The
        // two-dimensional case is not defined by the spec (its Issues section: "We need to address how evaluators can
        // generate these values"), so MAP2_TANGENT_EXT and MAP2_BINORMAL_EXT only store and report their control points.
        if dim == 1 {
            for (t, slot) in [(GL_MAP1_TANGENT_EXT, S_TANGENT), (GL_MAP1_BINORMAL_EXT, S_BINORMAL)] {
                if on(self, t) {
                    let n = ev(self, t);
                    self.set_slot(slot, [n[0], n[1], n[2], 1.0], Kind::Float);
                }
            }
        }
        for t in [GL_MAP1_TEXTURE_COORD_4, GL_MAP1_TEXTURE_COORD_3, GL_MAP1_TEXTURE_COORD_2, GL_MAP1_TEXTURE_COORD_1] {
            if !on(self, t) {
                continue;
            }
            let c = ev(self, t);
            let g = |i: usize| c.get(i).copied().unwrap_or(0.0);
            self.set_slot(S_TEX, [g(0), g(1), g(2), if c.len() == 4 { c[3] } else { 1.0 }], Kind::Float);
            break;
        }
        let vt = if on(self, GL_MAP1_VERTEX_4) {
            GL_MAP1_VERTEX_4
        } else if on(self, GL_MAP1_VERTEX_3) {
            GL_MAP1_VERTEX_3
        } else {
            0
        };
        if vt != 0 {
            let p: Vec<f64> = if dim == 2 {
                let target = base + (vt - GL_MAP1_COLOR_4);
                let r = eval_map2(&self.map2_of(target), u, v);
                if self.compat.eval.enables.contains(&GL_AUTO_NORMAL) {
                    // Normal: du x dv (of the projected position for 4-component maps), normalized as Mesa does.
                    let (mut du, mut dv) = (r.du.clone(), r.dv.clone());
                    if r.p.len() == 4 {
                        let (p, a, b) = (&r.p, &r.du, &r.dv);
                        du = (0..3).map(|c| a[c] * p[3] - a[3] * p[c]).collect();
                        dv = (0..3).map(|c| b[c] * p[3] - b[3] * p[c]).collect();
                    }
                    let nrm = [du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]];
                    let len = nrm[0].hypot(nrm[1]).hypot(nrm[2]);
                    let n = if len != 0.0 { [nrm[0] / len, nrm[1] / len, nrm[2] / len, 1.0] } else { [nrm[0], nrm[1], nrm[2], 1.0] };
                    self.set_slot(S_NORMAL, n, Kind::Float);
                }
                r.p
            } else {
                ev(self, vt)
            };
            self.vertex_cmd(if p.len() == 4 { [p[0], p[1], p[2], p[3]] } else { [p[0], p[1], p[2], 1.0] });
        }
        // EvalCoord does not change the current values.
        for (s, val) in saved {
            self.set_slot(s, val, Kind::Float);
        }
    }

    /// `glEvalCoord1*`.
    pub fn eval_coord1(&mut self, u: f64) -> GlResult<()> {
        self.compat_only("glEvalCoord1")?;
        self.eval_coord(1, u, 0.0);
        Ok(())
    }

    /// `glEvalCoord2*`.
    pub fn eval_coord2(&mut self, u: f64, v: f64) -> GlResult<()> {
        self.compat_only("glEvalCoord2")?;
        self.eval_coord(2, u, v);
        Ok(())
    }

    fn grid_u(&self, i: i32) -> f64 {
        let g = self.compat.eval.grid1;
        if i == g.n { g.u2 } else { g.u1 + (f64::from(i) * (g.u2 - g.u1)) / f64::from(g.n) }
    }

    fn grid2_u(&self, i: i32) -> f64 {
        let g = self.compat.eval.grid2;
        if i == g.un { g.u2 } else { g.u1 + (f64::from(i) * (g.u2 - g.u1)) / f64::from(g.un) }
    }

    fn grid2_v(&self, j: i32) -> f64 {
        let g = self.compat.eval.grid2;
        if j == g.vn { g.v2 } else { g.v1 + (f64::from(j) * (g.v2 - g.v1)) / f64::from(g.vn) }
    }

    /// `glEvalPoint1`.
    pub fn eval_point1(&mut self, i: i32) -> GlResult<()> {
        self.compat_only("glEvalPoint1")?;
        let u = self.grid_u(i);
        self.eval_coord(1, u, 0.0);
        Ok(())
    }

    /// `glEvalPoint2`.
    pub fn eval_point2(&mut self, i: i32, j: i32) -> GlResult<()> {
        self.compat_only("glEvalPoint2")?;
        let (u, v) = (self.grid2_u(i), self.grid2_v(j));
        self.eval_coord(2, u, v);
        Ok(())
    }

    /// `glEvalMesh1`.
    pub fn eval_mesh1(&mut self, mode: GLenum, i1: i32, i2: i32) -> GlResult<()> {
        self.compat_only("glEvalMesh1")?;
        if mode != GL_POINT && mode != GL_LINE {
            return Err(GlError::invalid_enum("glEvalMesh1: invalid mode"));
        }
        self.begin_cmd(if mode == GL_POINT { GL_POINTS } else { GL_LINE_STRIP })?;
        // (A hostile range is bounded by the vertices the application is willing to wait for.)
        for i in i1..=i2 {
            let u = self.grid_u(i);
            self.eval_coord(1, u, 0.0);
        }
        self.end_cmd()
    }

    /// `glEvalMesh2`.
    pub fn eval_mesh2(&mut self, mode: GLenum, i1: i32, i2: i32, j1: i32, j2: i32) -> GlResult<()> {
        self.compat_only("glEvalMesh2")?;
        if mode != GL_POINT && mode != GL_LINE && mode != GL_FILL {
            return Err(GlError::invalid_enum("glEvalMesh2: invalid mode"));
        }
        if mode == GL_FILL {
            for j in j1..j2 {
                self.begin_cmd(GL_QUAD_STRIP)?;
                for i in i1..=i2 {
                    let (u, v0, v1) = (self.grid2_u(i), self.grid2_v(j), self.grid2_v(j + 1));
                    self.eval_coord(2, u, v0);
                    self.eval_coord(2, u, v1);
                }
                self.end_cmd()?;
            }
        } else if mode == GL_LINE {
            for j in j1..=j2 {
                self.begin_cmd(GL_LINE_STRIP)?;
                for i in i1..=i2 {
                    let (u, v) = (self.grid2_u(i), self.grid2_v(j));
                    self.eval_coord(2, u, v);
                }
                self.end_cmd()?;
            }
            for i in i1..=i2 {
                self.begin_cmd(GL_LINE_STRIP)?;
                for j in j1..=j2 {
                    let (u, v) = (self.grid2_u(i), self.grid2_v(j));
                    self.eval_coord(2, u, v);
                }
                self.end_cmd()?;
            }
        } else {
            self.begin_cmd(GL_POINTS)?;
            for j in j1..=j2 {
                for i in i1..=i2 {
                    let (u, v) = (self.grid2_u(i), self.grid2_v(j));
                    self.eval_coord(2, u, v);
                }
            }
            self.end_cmd()?;
        }
        Ok(())
    }

    /// `glGetMap{f,d,i}v`: the values of a map query (TS `getMap`).
    pub fn get_map(&mut self, cmd: &str, target: GLenum, query: GLenum) -> GlResult<Vec<f64>> {
        self.compat_only(cmd)?;
        let is1 = is_map1(target);
        if !is1 && !is_map2(target) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if is1 {
            let m = self.map1_of(target);
            match query {
                GL_COEFF => return Ok(m.points),
                GL_ORDER => return Ok(vec![m.order as f64]),
                GL_DOMAIN => return Ok(vec![m.u1, m.u2]),
                _ => {}
            }
        } else {
            let m = self.map2_of(target);
            match query {
                GL_COEFF => return Ok(m.points),
                GL_ORDER => return Ok(vec![m.uorder as f64, m.vorder as f64]),
                GL_DOMAIN => return Ok(vec![m.u1, m.u2, m.v1, m.v2]),
                _ => {}
            }
        }
        Err(GlError::invalid_enum(format!("{cmd}: invalid query")))
    }

    /// `glGetnMap*v`: `GL_INVALID_OPERATION` when the values need more than `buf_size` bytes.
    pub fn get_n_map(&mut self, cmd: &str, target: GLenum, query: GLenum, buf_size: i32, elem: usize) -> GlResult<Vec<f64>> {
        let v = self.get_map(cmd, target, query)?;
        if (v.len() * elem) as i64 > i64::from(buf_size) {
            return Err(GlError::invalid_operation(format!("{cmd}: bufSize too small")));
        }
        Ok(v)
    }
}

/// `glEnable` / `glDisable` of an evaluator capability.
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    if !ctx.is_compat() || !is_eval_cap(cap) {
        return None;
    }
    if on {
        ctx.compat.eval.enables.insert(cap);
    } else {
        ctx.compat.eval.enables.remove(&cap);
    }
    Some(Ok(()))
}

/// `glIsEnabled` of an evaluator capability.
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    if !ctx.is_compat() || !is_eval_cap(cap) {
        return None;
    }
    Some(Ok(ctx.compat.eval.enables.contains(&cap)))
}

/// `glGet*` of the evaluator state.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let (g1, g2) = (ctx.compat.eval.grid1, ctx.compat.eval.grid2);
    let f = |v: &[f64]| Values::new(&v.iter().map(|&x| Value::Float(x)).collect::<Vec<_>>());
    let i = |v: &[i32]| Values::new(&v.iter().map(|&x| Value::Int(i64::from(x))).collect::<Vec<_>>());
    Some(Ok(match pname {
        GL_MAX_EVAL_ORDER => i(&[MAX_EVAL_ORDER]),
        GL_MAP1_GRID_DOMAIN => f(&[g1.u1, g1.u2]),
        GL_MAP1_GRID_SEGMENTS => i(&[g1.n]),
        GL_MAP2_GRID_DOMAIN => f(&[g2.u1, g2.u2, g2.v1, g2.v2]),
        GL_MAP2_GRID_SEGMENTS => i(&[g2.un, g2.vn]),
        p if is_eval_cap(p) => Values::new(&[Value::Bool(ctx.compat.eval.enables.contains(&p))]),
        _ => return None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::test_context_with;
    use crate::{ContextAttribs, Profile};

    fn compat() -> Context {
        test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility).0
    }

    #[test]
    fn tangent_and_binormal_map_targets_are_maps_of_their_dimension() {
        let mut c = compat();
        assert!(c.map1(GL_MAP1_TANGENT_EXT, 0.0, 1.0, 3, 2, |n| {
            assert_eq!(n, 6);
            Some(vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0])
        })
        .is_ok());
        assert_eq!(c.get_map("glGetMapfv", GL_MAP1_TANGENT_EXT, GL_COEFF).unwrap(), vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
        assert_eq!(c.get_map("glGetMapfv", GL_MAP1_TANGENT_EXT, GL_ORDER).unwrap(), vec![2.0]);
        assert!(c.map2(GL_MAP2_BINORMAL_EXT, 0.0, 1.0, 3, 1, 0.0, 1.0, 3, 1, |n| {
            assert_eq!(n, 3);
            None
        })
        .is_ok());
        assert_eq!(c.get_map("glGetMapfv", GL_MAP2_BINORMAL_EXT, GL_ORDER).unwrap(), vec![1.0, 1.0]);
        // The MAP1 and MAP2 tokens are not each other's targets.
        assert_eq!(c.map1(GL_MAP2_TANGENT_EXT, 0.0, 1.0, 3, 1, |_| None).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.map2(GL_MAP1_BINORMAL_EXT, 0.0, 1.0, 3, 1, 0.0, 1.0, 3, 1, |_| None).unwrap_err().code, GL_INVALID_ENUM);
        assert!(is_eval_cap(GL_MAP1_TANGENT_EXT) && is_eval_cap(GL_MAP2_BINORMAL_EXT));
        assert_eq!(map_components(GL_MAP2_TANGENT_EXT), 3);
    }

    #[test]
    fn enabled_tangent_map_sets_the_generated_current_tangent() {
        let mut c = compat();
        c.map1(GL_MAP1_TANGENT_EXT, 0.0, 1.0, 3, 2, |_| Some(vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0])).unwrap();
        c.map1(GL_MAP1_VERTEX_3, 0.0, 1.0, 3, 1, |_| None).unwrap();
        c.compat.eval.enables.insert(GL_MAP1_TANGENT_EXT);
        c.compat.eval.enables.insert(GL_MAP1_VERTEX_3);
        c.begin_cmd(GL_POINTS).unwrap();
        c.eval_coord1(0.5).unwrap();
        // The vertex took the tangent at u = 0.5 (the Bernstein blend of the two control points); the current tangent
        // is not changed by the evaluation.
        let imm = c.compat.imm.imm.as_ref().expect("between glBegin and glEnd");
        let tangent = imm.cols[S_TANGENT].as_ref().expect("the generated tangent of the vertex");
        assert_eq!(tangent.data, vec![0.5, 1.0, 0.0, 1.0]);
        assert!(imm.cols[S_BINORMAL].is_none());
        c.end_cmd().unwrap();
        assert_eq!(c.slot_value(S_TANGENT).1, [1.0, 0.0, 0.0, 1.0]);
    }
}
