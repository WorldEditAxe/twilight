//! Tessellation: CPU reference tessellator (D3D11 fixed-function port). Ports `src/glsl/tessellation/reference.ts`.
//!
//! A port of the D3D11 fixed function tessellator reference (CHWTessellator, Microsoft, MIT licence), which Mesa's
//! draw module / llvmpipe use for GL. GL ccw output corresponds to its "clockwise" triangles (its v axis points the
//! other way). The WGSL tessellator computes the same points and triangles procedurally; this version gives the CPU
//! counts and is the reference in the unit tests.
use crate::jsnum::fround;
use crate::translator::stage_types::{TessDomain, TessSpacing};

const FXP_ONE: i64 = 0x10000;
const FXP_HALF: i64 = 0x8000;
const FXP_ONE_THIRD: i64 = 0x5555;
const FXP_TWO_THIRDS: i64 = 0xaaaa;
/// 2^-16, the smallest fixed point fraction.
const TESS_EPS: f64 = 0.0000152587890625;
pub const RECIP: [i64; 65] = [
    0xffffffff, 0x10000, 0x8000, 0x5555, 0x4000, 0x3333, 0x2aab, 0x2492, 0x2000, 0x1c72, 0x199a, 0x1746, 0x1555, 0x13b1, 0x1249, 0x1111,
    0x1000, 0xf0f, 0xe39, 0xd79, 0xccd, 0xc31, 0xba3, 0xb21, 0xaab, 0xa3d, 0x9d9, 0x97b, 0x925, 0x8d4, 0x889, 0x842, 0x800, 0x7c2, 0x788,
    0x750, 0x71c, 0x6eb, 0x6bd, 0x690, 0x666, 0x63e, 0x618, 0x5f4, 0x5d1, 0x5b0, 0x591, 0x572, 0x555, 0x539, 0x51f, 0x505, 0x4ec, 0x4d5,
    0x4be, 0x4a8, 0x492, 0x47e, 0x46a, 0x457, 0x444, 0x432, 0x421, 0x410, 0x400,
];
pub const FINAL_POS: [i64; 33] = [0, 32, 16, 8, 17, 4, 18, 9, 19, 2, 20, 10, 21, 5, 22, 11, 23, 1, 24, 12, 25, 6, 26, 13, 27, 3, 28, 14, 29, 7, 30, 15, 31];
pub const LOOP_START: [i64; 33] = [1, 1, 17, 9, 9, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2];
pub const LOOP_END: [i64; 33] = [0, 0, 17, 17, 25, 25, 25, 25, 29, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 32];

/// `TessCtx`: one edge / axis context of the processed levels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TessCtx {
    pub nh: i64,
    pub sp: i64,
    pub fi: i64,
    pub ci: i64,
    pub hf: i64,
    pub odd: bool,
    pub np: i64,
}

/// Float (already clamped to [1, 64]) to 16.16 fixed point, rounding to nearest even.
fn to_fixed(x: f64) -> i64 {
    let v = fround(x) * 65536.0;
    let f = v.floor();
    let d = v - f;
    let fi = f as i64;
    if d > 0.5 || (d == 0.5 && (fi & 1) == 1) {
        fi + 1
    } else {
        fi
    }
}

fn remove_msb(v: i64) -> i64 {
    if v <= 0 {
        0
    } else {
        v & !(1i64 << (63 - v.leading_zeros()))
    }
}

/// `RECIP[i]` (0 for an index outside the table, where JS reads `undefined`).
fn recip(i: i64) -> i64 {
    usize::try_from(i).ok().and_then(|i| RECIP.get(i).copied()).unwrap_or(0)
}

fn tess_ctx(fxp: i64, odd: bool) -> TessCtx {
    let mut h = (fxp + 1).div_euclid(2);
    if odd || h == FXP_HALF {
        h += FXP_HALF;
    }
    let fl = h & 0x7fff0000;
    let ce = if (h & 0xffff) != 0 { fl + FXP_ONE } else { h };
    let hf = h - fl;
    let nh = ce >> 16;
    let sp = if ce == fl {
        nh + 1
    } else if odd {
        if fl == FXP_ONE {
            0
        } else {
            (remove_msb((fl >> 16) - 1) << 1) + 1
        }
    } else {
        (remove_msb(fl >> 16) << 1) + 1
    };
    let mut nfs = (fl * 2) >> 16;
    let mut ncs = (ce * 2) >> 16;
    if odd {
        nfs -= 1;
        ncs -= 1;
    }
    let half = (fxp + 1).div_euclid(2);
    let np = if odd {
        let a = half + FXP_HALF;
        let v = if (a & 0xffff) != 0 { (a & 0x7fff0000) + FXP_ONE } else { a };
        (v * 2) >> 16
    } else {
        let v = if (half & 0xffff) != 0 { (half & 0x7fff0000) + FXP_ONE } else { half };
        ((v * 2) >> 16) + 1
    };
    TessCtx { nh, sp, fi: recip(nfs), ci: recip(ncs), hf, odd, np }
}

fn place_point(c: &TessCtx, point0: i64) -> i64 {
    let mut point = point0;
    let mut flip = false;
    if point >= c.nh {
        point = (c.nh << 1) - point;
        if c.odd {
            point -= 1;
        }
        flip = true;
    }
    if point == c.nh {
        return FXP_HALF;
    }
    let ic = point;
    let mut ifl = point;
    if point > c.sp {
        ifl -= 1;
    }
    // (f64 arithmetic as in JS: the products can exceed 2^53 for degenerate contexts.)
    let lf = ifl as f64 * c.fi as f64;
    let lc = ic as f64 * c.ci as f64;
    let mut loc = lf * (FXP_ONE - c.hf) as f64 + lc * c.hf as f64;
    loc = ((loc + FXP_HALF as f64) / 65536.0).floor();
    let loc = loc as i64;
    if flip {
        FXP_ONE - loc
    } else {
        loc
    }
}

fn clamp_level(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        return lo;
    }
    hi.min(lo.max(x))
}

fn bounds(s: TessSpacing) -> (f64, f64) {
    match s {
        TessSpacing::Equal => (1.0, 64.0),
        TessSpacing::FractionalOdd => (1.0, 63.0),
        TessSpacing::FractionalEven => (2.0, 64.0),
    }
}

/// Processed levels of a patch (as the WGSL `_w_lv`): contexts 0..3 outer edges, 4..5 inner axes (unused slots
/// are default contexts).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TessLevelsRef {
    pub ok: bool,
    pub ones: bool,
    pub c: Vec<TessCtx>,
}

fn at(v: &[f64], i: usize) -> f64 {
    v.get(i).copied().unwrap_or(f64::NAN)
}

fn set_c(c: &mut Vec<TessCtx>, i: usize, x: TessCtx) {
    while c.len() <= i {
        c.push(TessCtx::default());
    }
    c[i] = x;
}

/// JS `x & 1` for an integral-valued double.
fn odd_int(x: f64) -> bool {
    (crate::jsnum::to_int32(x) & 1) == 1
}

pub fn tess_levels_ref(domain: TessDomain, s: TessSpacing, outer: &[f64], inner: &[f64]) -> TessLevelsRef {
    let f = fround;
    let ints = s == TessSpacing::Equal;
    let odd_sp = s == TessSpacing::FractionalOdd;
    let empty = TessLevelsRef { ok: false, ones: false, c: Vec::new() };
    if domain == TessDomain::Isolines {
        if !(f(at(outer, 0)) > 0.0 && f(at(outer, 1)) > 0.0) {
            return empty;
        }
        let (lo, hi) = bounds(s);
        let mut det = clamp_level(f(at(outer, 1)), lo, hi);
        let mut det_odd = odd_sp;
        if ints {
            det = det.ceil();
            det_odd = odd_int(det);
        }
        let den = clamp_level(f(at(outer, 0)), 1.0, 64.0).ceil();
        let mut c = Vec::new();
        set_c(&mut c, 0, tess_ctx(to_fixed(den), odd_int(den)));
        set_c(&mut c, 1, tess_ctx(to_fixed(det), det_odd));
        return TessLevelsRef { ok: true, ones: false, c };
    }
    let k = if domain == TessDomain::Quads { 4 } else { 3 };
    let na = if domain == TessDomain::Quads { 2 } else { 1 };
    let o: Vec<f64> = (0..k).map(|i| f(at(outer, i))).collect();
    if !o.iter().all(|x| *x > 0.0) {
        return empty;
    }
    let (lo, hi) = bounds(s);
    let oc: Vec<f64> = o.iter().map(|&x| if ints { clamp_level(x, lo, hi).ceil() } else { clamp_level(x, lo, hi) }).collect();
    let mut ilo = lo;
    let iraw: Vec<f64> = (0..na).map(|i| f(at(inner, i))).collect();
    let thr = 1.0 + TESS_EPS / 2.0;
    if odd_sp && (oc.iter().any(|x| *x > thr) || (domain == TessDomain::Quads && iraw.iter().any(|x| *x > thr))) {
        ilo = 1.0 + TESS_EPS;
    }
    let ic: Vec<f64> = iraw.iter().map(|&x| if ints { clamp_level(x, ilo, hi).ceil() } else { clamp_level(x, ilo, hi) }).collect();
    let o_odd: Vec<bool> = oc.iter().map(|&x| if ints { odd_int(x) } else { odd_sp }).collect();
    let i_odd: Vec<bool> = ic.iter().map(|&x| if ints { !(!odd_int(x) || x == 1.0) } else { odd_sp }).collect();
    let ofx: Vec<i64> = oc.iter().map(|&x| to_fixed(x)).collect();
    let ifx: Vec<i64> = ic.iter().map(|&x| to_fixed(x)).collect();
    if (ints || odd_sp) && ofx.iter().all(|x| *x == FXP_ONE) && ifx.iter().all(|x| *x == FXP_ONE) {
        return TessLevelsRef { ok: true, ones: true, c: Vec::new() };
    }
    let mut c = Vec::new();
    for e in 0..k {
        set_c(&mut c, e, tess_ctx(ofx[e], o_odd[e]));
    }
    for a in 0..na {
        let mut x = tess_ctx(ifx[a], i_odd[a]);
        x.np = x.np.max(if x.odd { 4 } else { 3 });
        set_c(&mut c, 4 + a, x);
    }
    TessLevelsRef { ok: true, ones: false, c }
}

/// Index patching (`PatchIndexValue`).
#[derive(Clone, Copy)]
enum Patch {
    None,
    P1 { in_delta: i64, in_bad: i64, in_repl: i64, out_base: i64, out_delta: i64, out_bad: i64, out_repl: i64 },
    P2 { base: i64, bad: i64, repl: i64, end: i64 },
}

impl Patch {
    fn apply(self, i: i64) -> i64 {
        match self {
            Patch::None => i,
            Patch::P1 { in_delta, in_bad, in_repl, out_base, out_delta, out_bad, out_repl } => {
                if i >= out_base {
                    if i == out_bad { out_repl } else { i + out_delta }
                } else if i == in_bad {
                    in_repl
                } else {
                    i + in_delta
                }
            }
            Patch::P2 { base, bad, repl, end } => {
                if i >= base {
                    if i == bad { repl } else { end - i }
                } else if i == bad {
                    repl
                } else {
                    i
                }
            }
        }
    }
}

struct Prims {
    prims: Vec<Vec<i64>>,
    patch: Patch,
}

impl Prims {
    fn tri(&mut self, a: i64, b: i64, c: i64) {
        let m = self.patch;
        self.prims.push(vec![m.apply(a), m.apply(b), m.apply(c)]);
    }

    fn stitch_regular(&mut self, trap: bool, diag: i64, n_in: i64, in_b: i64, out_b: i64) {
        let mut ip = in_b;
        let mut op = out_b;
        if trap {
            self.tri(op, op + 1, ip);
            op += 1;
        }
        let mut p: i64;
        if diag == 0 {
            p = 0;
            while p < n_in - 1 {
                self.tri(ip, op, op + 1);
                self.tri(ip, op + 1, ip + 1);
                ip += 1;
                op += 1;
                p += 1;
            }
        } else if diag == 1 {
            p = 0;
            while p < (n_in >> 1) - 1 {
                self.tri(op, op + 1, ip);
                self.tri(ip, op + 1, ip + 1);
                ip += 1;
                op += 1;
                p += 1;
            }
            self.tri(op, ip + 1, ip);
            self.tri(op, op + 1, ip + 1);
            ip += 1;
            op += 1;
            p += 2;
            while p < n_in {
                self.tri(op, op + 1, ip);
                self.tri(ip, op + 1, ip + 1);
                ip += 1;
                op += 1;
                p += 1;
            }
        } else {
            p = 0;
            while p < (n_in >> 1) {
                self.tri(op, ip + 1, ip);
                self.tri(op, op + 1, ip + 1);
                ip += 1;
                op += 1;
                p += 1;
            }
            while p < n_in - 1 {
                self.tri(ip, op, op + 1);
                self.tri(ip, op + 1, ip + 1);
                ip += 1;
                op += 1;
                p += 1;
            }
        }
        if trap {
            self.tri(op, op + 1, ip);
        }
    }

    fn stitch_transition(&mut self, in_b: i64, in_nh0: i64, in_odd: bool, out_b: i64, out_nh0: i64, out_odd: bool) {
        let in_nh = if in_odd { in_nh0 - 1 } else { in_nh0 };
        let out_nh = if out_odd { out_nh0 - 1 } else { out_nh0 };
        let mut op = out_b;
        let mut ip = in_b;
        let i_start = LOOP_START[in_nh as usize].min(LOOP_START[out_nh as usize]);
        let i_end = LOOP_END[in_nh as usize].max(LOOP_END[out_nh as usize]);
        if FINAL_POS[0] < out_nh {
            self.tri(op, op + 1, ip);
            op += 1;
        }
        for i in i_start..=i_end {
            if FINAL_POS[i as usize] < in_nh {
                self.tri(ip, op, ip + 1);
                ip += 1;
            }
            if FINAL_POS[i as usize] < out_nh {
                self.tri(op, op + 1, ip);
                op += 1;
            }
        }
        if in_odd != out_odd || in_odd {
            if in_odd == out_odd {
                self.tri(ip, op, ip + 1);
                self.tri(ip + 1, op, op + 1);
                ip += 1;
                op += 1;
            } else if !in_odd {
                self.tri(ip, op, op + 1);
                op += 1;
            } else {
                self.tri(ip, op, ip + 1);
                ip += 1;
            }
        }
        let mut i = i_end;
        while i >= i_start {
            if FINAL_POS[i as usize] < out_nh {
                self.tri(op, op + 1, ip);
                op += 1;
            }
            if FINAL_POS[i as usize] < in_nh {
                self.tri(ip, op, ip + 1);
                ip += 1;
            }
            i -= 1;
        }
        if FINAL_POS[0] < out_nh {
            self.tri(op, op + 1, ip);
        }
    }
}

/// Result of [`tessellate_ref`]: points (u, v in 16.16 fixed point) and D3D-clockwise (GL ccw) primitives.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TessRef {
    pub points: Vec<[i64; 2]>,
    pub prims: Vec<Vec<i64>>,
}

/// Reference tessellation of one patch: points (u, v in 16.16 fixed point) and D3D-clockwise (GL ccw) primitives.
pub fn tessellate_ref(domain: TessDomain, spacing: TessSpacing, outer: &[f64], inner: &[f64]) -> TessRef {
    let l = tess_levels_ref(domain, spacing, outer, inner);
    let mut pts: Vec<[i64; 2]> = Vec::new();
    let mut pr = Prims { prims: Vec::new(), patch: Patch::None };
    if !l.ok {
        return TessRef { points: pts, prims: pr.prims };
    }
    if domain == TessDomain::Isolines {
        let nppl = l.c[1].np;
        let lines = l.c[0].np - 1;
        for line in 0..lines {
            for p in 0..nppl {
                pts.push([place_point(&l.c[1], p), place_point(&l.c[0], line)]);
            }
        }
        for line in 0..lines {
            for p in 1..nppl {
                pr.prims.push(vec![line * nppl + p - 1, line * nppl + p]);
            }
        }
        return TessRef { points: pts, prims: pr.prims };
    }
    if domain == TessDomain::Quads {
        if l.ones {
            pts.extend([[0, 0], [FXP_ONE, 0], [FXP_ONE, FXP_ONE], [0, FXP_ONE]]);
            pr.tri(0, 1, 3);
            pr.tri(1, 2, 3);
            return TessRef { points: pts, prims: pr.prims };
        }
        let c = &l.c;
        let np_i = [c[4].np, c[5].np];
        for e in 0..4usize {
            let end = c[e].np - 1;
            for p in 0..end {
                let q = if e == 1 || e == 2 { p } else { end - p };
                let x = place_point(&c[e], q);
                pts.push(if (e & 1) != 0 { [x, if e == 3 { FXP_ONE } else { 0 }] } else { [if e == 2 { FXP_ONE } else { 0 }, x] });
            }
        }
        let num_rings_p = np_i[0].min(np_i[1]) >> 1;
        for ring in 1..num_rings_p {
            let end_p = [np_i[0] - 1 - ring, np_i[1] - 1 - ring];
            for e in 0..4usize {
                let p0 = e & 1;
                let p1 = (e + 1) & 1;
                let perp = place_point(&c[4 + p0], if e < 2 { ring } else { end_p[p0] });
                for p in ring..end_p[p1] {
                    let q = if e == 1 || e == 2 { p } else { end_p[p1] - (p - ring) };
                    let x = place_point(&c[4 + p1], q);
                    pts.push(if p1 != 0 { [perp, x] } else { [x, perp] });
                }
            }
        }
        if np_i[0] > np_i[1] && !c[5].odd {
            for p in num_rings_p..=(np_i[0] - 1 - num_rings_p) {
                pts.push([place_point(&c[4], p), FXP_HALF]);
            }
        } else if np_i[1] >= np_i[0] && !c[4].odd {
            let mut p = np_i[1] - 1 - num_rings_p;
            while p >= num_rings_p {
                pts.push([FXP_HALF, place_point(&c[5], p)]);
                p -= 1;
            }
        }
        // Connectivity
        let rows = [(np_i[0] + 1) >> 1, (np_i[1] + 1) >> 1];
        let num_rings = rows[0].min(rows[1]);
        let degen = [if c[5].odd { -1 } else { rows[1] - 1 }, if c[4].odd { -1 } else { rows[0] - 1 }];
        let mut n_out = [c[0].np, c[1].np, c[2].np, c[3].np];
        let mut in_base = 0;
        for e in 0..4 {
            in_base += c[e].np - 1;
        }
        let mut out_base = 0;
        for ring in 1..num_rings {
            let n_in = [np_i[0] - 2 * ring, np_i[1] - 2 * ring];
            let in0 = in_base;
            let out0 = out_base;
            for e in 0..4usize {
                let par = (e + 1) & 1;
                let mut ib = in_base;
                let mut ob = out_base;
                if e == 3 {
                    if ring == degen[par] {
                        let b = in_base + 1;
                        pr.patch = Patch::P2 { base: b, bad: out_base + n_out[e] - 1, repl: out0, end: (b << 1) - 1 };
                        ib = b;
                    } else {
                        let in_bad = n_in[par] - 1;
                        let pb = in_bad + 1;
                        pr.patch = Patch::P1 { in_delta: in_base, in_bad, in_repl: in0, out_base: pb, out_delta: out_base - pb, out_bad: pb + n_out[e] - 1, out_repl: out0 };
                        ib = 0;
                        ob = pb;
                    }
                } else if e == 2 && ring == degen[par] {
                    pr.patch = Patch::P2 { base: in_base, bad: -1, repl: -1, end: in_base << 1 };
                }
                if ring == 1 {
                    pr.stitch_transition(ib, c[4 + par].nh, c[4 + par].odd, ob, c[e].nh, c[e].odd);
                } else {
                    pr.stitch_regular(true, 2, n_in[par], ib, ob);
                }
                pr.patch = Patch::None;
                out_base += n_out[e] - 1;
                if e == 2 && ring == degen[par] {
                    in_base -= n_in[par] - 1;
                } else {
                    in_base += n_in[par] - 1;
                }
                n_out[e] = n_in[par];
            }
        }
        if np_i[0] > np_i[1] && c[5].odd {
            let strip = (((np_i[0] >> 1) - (np_i[1] >> 1)) << 1) + if c[4].odd { 1 } else { 2 };
            let b = out_base + strip + 2;
            pr.patch = Patch::P2 { base: b, bad: b, repl: out_base, end: b + b + strip };
            pr.stitch_regular(false, 0, strip + 1, b, out_base + 1);
            pr.patch = Patch::None;
        } else if np_i[1] >= np_i[0] && c[4].odd {
            let strip = (((np_i[1] >> 1) - (np_i[0] >> 1)) << 1) + if c[5].odd { 1 } else { 2 };
            let b = out_base + strip + 1;
            pr.patch = Patch::P2 { base: b, bad: -1, repl: -1, end: b + b + strip };
            pr.stitch_regular(false, if c[5].odd { 1 } else { 0 }, strip + 1, b, out_base);
            pr.patch = Patch::None;
        }
        return TessRef { points: pts, prims: pr.prims };
    }
    // Triangles
    if l.ones {
        pts.extend([[0, FXP_ONE], [0, 0], [FXP_ONE, 0]]);
        pr.tri(0, 1, 2);
        return TessRef { points: pts, prims: pr.prims };
    }
    let c = &l.c;
    let ci = c[4];
    for e in 0..3usize {
        let end = c[e].np - 1;
        for p in 0..end {
            let x = place_point(&c[e], if (e & 1) != 0 { p } else { end - p });
            pts.push(if e == 0 { [0, x] } else { [x, if e == 2 { FXP_ONE - x } else { 0 }] });
        }
    }
    let num_rings_p = ci.np >> 1;
    for ring in 1..num_rings_p {
        let end = ci.np - 1 - ring;
        for e in 0..3usize {
            let mut perp = place_point(&ci, ring);
            perp = (((perp * FXP_TWO_THIRDS + FXP_HALF) as f64) / 65536.0).floor() as i64;
            let d = (perp + 1).div_euclid(2);
            for p in ring..end {
                let x = place_point(&ci, if (e & 1) != 0 { p } else { end - (p - ring) });
                if e == 0 {
                    pts.push([perp, x - d]);
                } else if e == 1 {
                    pts.push([x - d, perp]);
                } else {
                    pts.push([x - d, FXP_ONE - (x - d) - perp]);
                }
            }
        }
    }
    if !ci.odd {
        pts.push([FXP_ONE_THIRD, FXP_ONE_THIRD]);
    }
    let num_rings = (ci.np + 1) >> 1;
    let mut n_out = [c[0].np, c[1].np, c[2].np];
    let mut in_base = c[0].np + c[1].np + c[2].np - 3;
    let mut out_base = 0;
    for ring in 1..num_rings {
        let n_in = ci.np - 2 * ring;
        let in0 = in_base;
        let out0 = out_base;
        for e in 0..3usize {
            let mut ib = in_base;
            let mut ob = out_base;
            if e == 2 {
                let in_bad = n_in - 1;
                let pb = in_bad + 1;
                pr.patch = Patch::P1 { in_delta: in_base, in_bad, in_repl: in0, out_base: pb, out_delta: out_base - pb, out_bad: pb + n_out[e] - 1, out_repl: out0 };
                ib = 0;
                ob = pb;
            }
            if ring == 1 {
                pr.stitch_transition(ib, ci.nh, ci.odd, ob, c[e].nh, c[e].odd);
            } else {
                pr.stitch_regular(true, 2, n_in, ib, ob);
            }
            pr.patch = Patch::None;
            out_base += n_out[e] - 1;
            in_base += n_in - 1;
            n_out[e] = n_in;
        }
    }
    if ci.odd {
        pr.tri(out_base, out_base + 1, out_base + 2);
    }
    TessRef { points: pts, prims: pr.prims }
}

/// Domain coordinate (gl_TessCoord) of a reference point.
pub fn tess_coord_ref(domain: TessDomain, p: [i64; 2]) -> [f64; 3] {
    let u = fround(p[0] as f64 / 65536.0);
    let v = fround(p[1] as f64 / 65536.0);
    if domain == TessDomain::Triangles {
        [u, v, fround(fround(1.0 - u) - v)]
    } else {
        [u, v, 0.0]
    }
}
