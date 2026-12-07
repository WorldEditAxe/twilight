//! Pure helpers of the compatibility profile vertex specification (port of `src/gl/legacy-prims.ts`): decomposition of
//! quads, quad strips and polygons (provoking vertex and edge flag rules), glInterleavedArrays layouts and
//! evaluator (Bezier) math. (`decodeListNames` lives in `display_lists.rs`.)

use super::legacy_vertex_types::map1_target;
use crate::enums::*;
use crate::types::GLenum;

/// The output primitive of [`decompose_legacy`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LegacyOutMode {
    Triangles,
    Lines,
    Points,
}

/// Options of the decomposition.
pub struct DecomposeOptions<'a> {
    /// `GL_LAST_VERTEX_CONVENTION`: the triangles of the result must end with the provoking vertex.
    pub provoking_last: bool,
    /// `GL_FILL`, `GL_LINE` or `GL_POINT` (the polygon mode of the faces drawn).
    pub polygon_mode: GLenum,
    /// Edge flag of the vertex at a position of `ids` (boundary edge starting there); default all true.
    pub edge: Option<&'a dyn Fn(usize) -> bool>,
}

/// Polygon descriptions (positions in `ids`, position of the provoking vertex in the polygon, whether edge flags
/// apply) of a primitive mode: the shared iteration of both decompositions.
fn polygons(mode: GLenum, n: usize, provoking_last: bool) -> Vec<(Vec<usize>, usize, bool)> {
    let mut out = Vec::new();
    match mode {
        GL_QUADS => {
            let mut i = 0;
            while i + 3 < n {
                out.push((vec![i, i + 1, i + 2, i + 3], if provoking_last { 3 } else { 0 }, true));
                i += 4;
            }
        }
        GL_QUAD_STRIP => {
            let mut i = 0;
            while i + 3 < n {
                out.push((vec![i, i + 1, i + 3, i + 2], if provoking_last { 2 } else { 0 }, false));
                i += 2;
            }
        }
        GL_POLYGON => {
            if n >= 3 {
                out.push(((0..n).collect(), 0, true));
            }
        }
        GL_TRIANGLES => {
            let mut i = 0;
            while i + 2 < n {
                out.push((vec![i, i + 1, i + 2], if provoking_last { 2 } else { 0 }, true));
                i += 3;
            }
        }
        GL_TRIANGLE_STRIP => {
            for i in 0..n.saturating_sub(2) {
                let poly = if i % 2 == 1 { vec![i + 1, i, i + 2] } else { vec![i, i + 1, i + 2] };
                out.push((poly, if provoking_last { 2 } else if i % 2 == 1 { 1 } else { 0 }, false));
            }
        }
        GL_TRIANGLE_FAN => {
            for i in 1..n.saturating_sub(1) {
                out.push((vec![0, i, i + 1], if provoking_last { 2 } else { 1 }, false));
            }
        }
        _ => {}
    }
    out
}

/// GL 4.6 compatibility 10.1: `GL_QUADS`, `GL_QUAD_STRIP` and `GL_POLYGON` (and `GL_TRIANGLES` when edge flags
/// matter) as triangle, line or point lists of vertex ids (TS `decomposeLegacy`). `ids` are the vertex ids in draw
/// order (one primitive restart segment).
pub fn decompose_legacy(mode: GLenum, ids: &[u32], o: &DecomposeOptions) -> (LegacyOutMode, Vec<u32>) {
    let mut out: Vec<u32> = Vec::new();
    let fill = o.polygon_mode == GL_FILL;
    let out_mode = if fill {
        LegacyOutMode::Triangles
    } else if o.polygon_mode == GL_LINE {
        LegacyOutMode::Lines
    } else {
        LegacyOutMode::Points
    };
    for (poly, prov, use_flags) in polygons(mode, ids.len(), o.provoking_last) {
        let m = poly.len();
        if m < 3 {
            continue;
        }
        if fill {
            if o.provoking_last {
                let q: Vec<usize> = (1..=m).map(|k| poly[(prov + k) % m]).collect();
                for i in 0..m - 2 {
                    out.extend([ids[q[i]], ids[q[i + 1]], ids[q[m - 1]]]);
                }
            } else {
                let q: Vec<usize> = (0..m).map(|k| poly[(prov + k) % m]).collect();
                for i in 1..m - 1 {
                    out.extend([ids[q[0]], ids[q[i]], ids[q[i + 1]]]);
                }
            }
            continue;
        }
        for i in 0..m {
            if use_flags && o.edge.is_some_and(|e| !e(poly[i])) {
                continue;
            }
            if out_mode == LegacyOutMode::Lines {
                out.extend([ids[poly[i]], ids[poly[(i + 1) % m]]]);
            } else {
                out.push(ids[poly[i]]);
            }
        }
    }
    (out_mode, out)
}

/// Triangles a GL primitive of `mode` decomposes into ([`decompose_legacy`] / [`decompose_legacy_edges`]): two for a
/// quad, all of a segment's for a polygon (`None`), one otherwise.
fn triangles_per_primitive(mode: GLenum) -> Option<u32> {
    match mode {
        GL_QUADS | GL_QUAD_STRIP => Some(2),
        GL_POLYGON => None,
        _ => Some(1),
    }
}

/// The GL primitive (from 0) of each of the `tris` triangles that one primitive restart segment of `mode` decomposes
/// into (gl_PrimitiveID counts quads and polygons, GL 4.6 compatibility 10.1.13-14 / 11.1.3.10).
pub fn legacy_triangle_primitives(mode: GLenum, tris: u32) -> Vec<u32> {
    match triangles_per_primitive(mode) {
        Some(k) => (0..tris).map(|t| t / k).collect(),
        None => vec![0; tris as usize],
    }
}

/// The GL primitives the `tris` triangles of one segment of `mode` make (see [`legacy_triangle_primitives`]).
pub fn legacy_primitive_count(mode: GLenum, tris: u32) -> u32 {
    match triangles_per_primitive(mode) {
        Some(k) => tris / k,
        None => u32::from(tris > 0),
    }
}

/// Polygon modes `GL_LINE` / `GL_POINT`: the polygons as triangles with a mask of what the polygon mode draws (TS
/// `decomposeLegacyEdges`): bit k (0-2) the triangle edge from corner k to corner k + 1 is a boundary edge whose edge
/// flag is set; bit 3 + k corner k is a polygon vertex drawn in `GL_POINT` mode. Returns (indices, masks).
pub fn decompose_legacy_edges(mode: GLenum, ids: &[u32], provoking_last: bool, edge: Option<&dyn Fn(usize) -> bool>) -> (Vec<u32>, Vec<u32>) {
    let mut indices = Vec::new();
    let mut masks = Vec::new();
    for (poly, prov, use_flags) in polygons(mode, ids.len(), provoking_last) {
        let m = poly.len();
        if m < 3 {
            continue;
        }
        let flag = |p: usize| !use_flags || edge.is_none_or(|e| e(p));
        if provoking_last {
            let q: Vec<usize> = (1..=m).map(|k| poly[(prov + k) % m]).collect();
            for i in 0..m - 2 {
                indices.extend([ids[q[i]], ids[q[i + 1]], ids[q[m - 1]]]);
                let mut mask = u32::from(flag(q[i]));
                if i + 1 == m - 2 && flag(q[m - 2]) {
                    mask |= 2;
                }
                if i == 0 && flag(q[m - 1]) {
                    mask |= 4;
                }
                if flag(q[i]) {
                    mask |= 8;
                }
                if i + 1 == m - 2 && flag(q[m - 2]) {
                    mask |= 16;
                }
                if i + 1 == m - 2 && flag(q[m - 1]) {
                    mask |= 32;
                }
                masks.push(mask);
            }
        } else {
            let q: Vec<usize> = (0..m).map(|k| poly[(prov + k) % m]).collect();
            for i in 1..m - 1 {
                indices.extend([ids[q[0]], ids[q[i]], ids[q[i + 1]]]);
                let mut mask = 0;
                if i == 1 && flag(q[0]) {
                    mask |= 1;
                }
                if flag(q[i]) {
                    mask |= 2;
                }
                if i + 1 == m - 1 && flag(q[m - 1]) {
                    mask |= 4;
                }
                if i == 1 && flag(q[0]) {
                    mask |= 8;
                }
                if flag(q[i]) {
                    mask |= 16;
                }
                if i + 1 == m - 1 && flag(q[m - 1]) {
                    mask |= 32;
                }
                masks.push(mask);
            }
        }
    }
    (indices, masks)
}

/// glInterleavedArrays (GL 4.6 compatibility table 10.5): enabled arrays, sizes and offsets in bytes.
#[derive(Clone, Copy, Debug)]
pub struct InterleavedLayout {
    /// Texture coordinate size (0: disabled).
    pub tex: i32,
    /// Color size (0: disabled).
    pub color: i32,
    pub color_type: GLenum,
    pub normal: bool,
    pub vertex: i32,
    /// Offset of the color.
    pub pc: usize,
    /// Offset of the normal.
    pub pn: usize,
    /// Offset of the vertex.
    pub pv: usize,
    /// Stride when the stride argument is 0.
    pub s: usize,
}

pub fn interleaved_layout(format: GLenum) -> Option<InterleavedLayout> {
    let f = 4usize;
    let c = 4usize;
    let ub = GL_UNSIGNED_BYTE;
    let fl = GL_FLOAT;
    let l = |tex, color, color_type, normal, vertex, pc, pn, pv, s| InterleavedLayout { tex, color, color_type, normal, vertex, pc, pn, pv, s };
    Some(match format {
        GL_V2F => l(0, 0, fl, false, 2, 0, 0, 0, 2 * f),
        GL_V3F => l(0, 0, fl, false, 3, 0, 0, 0, 3 * f),
        GL_C4UB_V2F => l(0, 4, ub, false, 2, 0, 0, c, c + 2 * f),
        GL_C4UB_V3F => l(0, 4, ub, false, 3, 0, 0, c, c + 3 * f),
        GL_C3F_V3F => l(0, 3, fl, false, 3, 0, 0, 3 * f, 6 * f),
        GL_N3F_V3F => l(0, 0, fl, true, 3, 0, 0, 3 * f, 6 * f),
        GL_C4F_N3F_V3F => l(0, 4, fl, true, 3, 0, 4 * f, 7 * f, 10 * f),
        GL_T2F_V3F => l(2, 0, fl, false, 3, 0, 0, 2 * f, 5 * f),
        GL_T4F_V4F => l(4, 0, fl, false, 4, 0, 0, 4 * f, 8 * f),
        GL_T2F_C4UB_V3F => l(2, 4, ub, false, 3, 2 * f, 0, c + 2 * f, c + 5 * f),
        GL_T2F_C3F_V3F => l(2, 3, fl, false, 3, 2 * f, 0, 5 * f, 8 * f),
        GL_T2F_N3F_V3F => l(2, 0, fl, true, 3, 0, 2 * f, 5 * f, 8 * f),
        GL_T2F_C4F_N3F_V3F => l(2, 4, fl, true, 3, 2 * f, 6 * f, 9 * f, 12 * f),
        GL_T4F_C4F_N3F_V4F => l(4, 4, fl, true, 4, 4 * f, 8 * f, 11 * f, 15 * f),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// Evaluators (GL 4.6 compatibility 12.1)

/// Bernstein basis B_i^n(t) for i = 0..n (order = n + 1) and their derivatives (TS `bernstein`).
pub fn bernstein(order: usize, t: f64) -> (Vec<f64>, Vec<f64>) {
    let n = order.saturating_sub(1);
    let mut b = vec![0.0; order];
    let d = vec![0.0; order];
    if order == 0 {
        return (b, d);
    }
    if n == 0 {
        b[0] = 1.0;
        return (b, d);
    }
    let mut d = d;
    let mut lower = vec![0.0; order];
    lower[0] = 1.0;
    for k in 1..n {
        for i in (0..=k).rev() {
            lower[i] = (if i > 0 { lower[i - 1] * t } else { 0.0 }) + lower[i] * (1.0 - t);
        }
    }
    for i in 0..=n {
        b[i] = (if i > 0 { lower[i - 1] * t } else { 0.0 }) + (if i < n { lower[i] * (1.0 - t) } else { 0.0 });
        d[i] = n as f64 * ((if i > 0 { lower[i - 1] } else { 0.0 }) - (if i < n { lower[i] } else { 0.0 }));
    }
    (b, d)
}

/// Components produced by an evaluator target (k of table 12.1; TS `mapComponents`).
pub fn map_components(target: GLenum) -> usize {
    match target {
        GL_MAP1_VERTEX_3 | GL_MAP2_VERTEX_3 | GL_MAP1_NORMAL | GL_MAP2_NORMAL | GL_MAP1_TEXTURE_COORD_3 | GL_MAP2_TEXTURE_COORD_3 => 3,
        GL_MAP1_TANGENT_EXT | GL_MAP2_TANGENT_EXT | GL_MAP1_BINORMAL_EXT | GL_MAP2_BINORMAL_EXT => 3,
        GL_MAP1_VERTEX_4 | GL_MAP2_VERTEX_4 | GL_MAP1_COLOR_4 | GL_MAP2_COLOR_4 | GL_MAP1_TEXTURE_COORD_4 | GL_MAP2_TEXTURE_COORD_4 => 4,
        GL_MAP1_INDEX | GL_MAP2_INDEX | GL_MAP1_TEXTURE_COORD_1 | GL_MAP2_TEXTURE_COORD_1 => 1,
        GL_MAP1_TEXTURE_COORD_2 | GL_MAP2_TEXTURE_COORD_2 => 2,
        _ => 0,
    }
}

/// Initial (order 1) control point of each map (TS `mapDefault`).
pub fn map_default(target: GLenum) -> Vec<f64> {
    match map1_target(target) {
        GL_MAP1_COLOR_4 => vec![1.0, 1.0, 1.0, 1.0],
        GL_MAP1_INDEX => vec![1.0],
        GL_MAP1_NORMAL => vec![0.0, 0.0, 1.0],
        // The initial current tangent and binormal (GL_EXT_coordinate_frame's CURRENT_TANGENT_EXT / CURRENT_BINORMAL_EXT).
        GL_MAP1_TANGENT_EXT => vec![1.0, 0.0, 0.0],
        GL_MAP1_BINORMAL_EXT => vec![0.0, 1.0, 0.0],
        GL_MAP1_TEXTURE_COORD_1 => vec![0.0],
        GL_MAP1_TEXTURE_COORD_2 => vec![0.0, 0.0],
        GL_MAP1_TEXTURE_COORD_3 => vec![0.0, 0.0, 0.0],
        GL_MAP1_TEXTURE_COORD_4 => vec![0.0, 0.0, 0.0, 1.0],
        GL_MAP1_VERTEX_3 => vec![0.0, 0.0, 0.0],
        GL_MAP1_VERTEX_4 => vec![0.0, 0.0, 0.0, 1.0],
        _ => vec![],
    }
}

/// A one-dimensional map (TS `Map1`).
#[derive(Clone, Debug)]
pub struct Map1 {
    pub u1: f64,
    pub u2: f64,
    pub order: usize,
    pub k: usize,
    pub points: Vec<f64>,
}

/// A two-dimensional map (TS `Map2`).
#[derive(Clone, Debug)]
pub struct Map2 {
    pub u1: f64,
    pub u2: f64,
    pub v1: f64,
    pub v2: f64,
    pub uorder: usize,
    pub vorder: usize,
    pub k: usize,
    pub points: Vec<f64>,
}

pub fn eval_map1(m: &Map1, u: f64) -> Vec<f64> {
    let t = if m.u2 == m.u1 { 0.0 } else { (u - m.u1) / (m.u2 - m.u1) };
    let (b, _) = bernstein(m.order, t);
    let mut out = vec![0.0; m.k];
    for i in 0..m.order {
        for c in 0..m.k {
            out[c] += b[i] * m.points.get(i * m.k + c).copied().unwrap_or(0.0);
        }
    }
    out
}

/// Value and partial derivatives (with respect to u and v, in domain units) of a 2D map.
pub struct Eval2 {
    pub p: Vec<f64>,
    pub du: Vec<f64>,
    pub dv: Vec<f64>,
}

pub fn eval_map2(m: &Map2, u: f64, v: f64) -> Eval2 {
    let su = if m.u2 == m.u1 { 0.0 } else { 1.0 / (m.u2 - m.u1) };
    let sv = if m.v2 == m.v1 { 0.0 } else { 1.0 / (m.v2 - m.v1) };
    let (bu, bud) = bernstein(m.uorder, (u - m.u1) * su);
    let (bv, bvd) = bernstein(m.vorder, (v - m.v1) * sv);
    let mut p = vec![0.0; m.k];
    let mut du = vec![0.0; m.k];
    let mut dv = vec![0.0; m.k];
    for i in 0..m.uorder {
        for j in 0..m.vorder {
            let o = (i * m.vorder + j) * m.k;
            for c in 0..m.k {
                let r = m.points.get(o + c).copied().unwrap_or(0.0);
                p[c] += bu[i] * bv[j] * r;
                du[c] += bud[i] * su * bv[j] * r;
                dv[c] += bu[i] * bvd[j] * sv * r;
            }
        }
    }
    Eval2 { p, du, dv }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_of_decomposed_triangles() {
        assert_eq!(legacy_triangle_primitives(GL_QUADS, 4), vec![0, 0, 1, 1]);
        assert_eq!(legacy_triangle_primitives(GL_QUAD_STRIP, 2), vec![0, 0]);
        assert_eq!(legacy_triangle_primitives(GL_POLYGON, 3), vec![0, 0, 0]);
        assert_eq!(legacy_triangle_primitives(GL_TRIANGLES, 2), vec![0, 1]);
        assert_eq!(legacy_primitive_count(GL_POLYGON, 3), 1);
        assert_eq!(legacy_primitive_count(GL_POLYGON, 0), 0);
        assert_eq!(legacy_primitive_count(GL_QUADS, 4), 2);
        // A polygon decomposes into one fan: its triangles count as one primitive.
        let (idx, masks) = decompose_legacy_edges(GL_POLYGON, &[0, 1, 2, 3, 4], false, None);
        assert_eq!(idx.len() / 3, masks.len());
        assert_eq!(legacy_triangle_primitives(GL_POLYGON, masks.len() as u32), vec![0; 3]);
    }

    #[test]
    fn bernstein_cubic() {
        let (b, d) = bernstein(4, 0.5);
        assert_eq!(b, vec![0.125, 0.375, 0.375, 0.125]);
        assert_eq!(d[0], -0.75);
        let s: f64 = b.iter().sum();
        assert!((s - 1.0).abs() < 1e-12);
    }

    #[test]
    fn quads_fan_provoking() {
        let ids = [10, 11, 12, 13];
        let o = DecomposeOptions { provoking_last: false, polygon_mode: GL_FILL, edge: None };
        let (m, out) = decompose_legacy(GL_QUADS, &ids, &o);
        assert_eq!(m, LegacyOutMode::Triangles);
        assert_eq!(out, vec![10, 11, 12, 10, 12, 13]);
        let o = DecomposeOptions { provoking_last: true, polygon_mode: GL_FILL, edge: None };
        assert_eq!(decompose_legacy(GL_QUADS, &ids, &o).1, vec![10, 11, 13, 11, 12, 13]);
    }

    #[test]
    fn interleaved() {
        assert_eq!(interleaved_layout(GL_T2F_C4UB_V3F).unwrap().s, 4 + 20);
        assert!(interleaved_layout(0).is_none());
    }
}
