//! Translator: conversions, l-values, stores, ++/--. Ports `src/glsl/translator/assignment.ts`.
//!
//! `lvalue()` results carry `swizzle` / `base` in the `EV` itself (TS: `EV & { swizzle?, base? }`).
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Expr, ExprKind};
use crate::consteval::{num, ConstScalar, ConstVal};
use crate::error::{CompileError, Result};
use crate::fp64::{dconst, dconvert};
use crate::int64::lconst;
use crate::layout::rep::{atomic_bits, comp_kind, is_atomic_rep};
use crate::layout::MemRep;
use crate::names::wgsl_field_name;
use crate::types::{
    can_implicitly_convert, contains_opaque, is64_kind, is64_type, is_half_type, is_handle_type, is_int64_kind, scalar_kind,
    type_equals, type_name, vec, GType, ScalarKind, DOUBLE, FLOAT, INT, INT64, UINT, UINT64,
};

use super::base::{Access, Translator};
use super::calls::cs0;
use super::stage_types::{ConstLevels, ShaderStage};
use super::symbols::EV;
use super::util::{component_suffix, const_code, convert_const, has_array_type, parse_swizzle, uniform_scalar_of};

static RE_TESS_LEVEL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^gl_TessLevel(Outer|Inner)\[(\d+)[iu]?\]$").unwrap());

/// `name.replace(/_(in|out)$/, '')` when `name` matches `/_(in|out)$/`.
fn strip_io_suffix(name: &str) -> Option<&str> {
    name.strip_suffix("_in").or_else(|| name.strip_suffix("_out"))
}

fn const_f64(c: &ConstVal) -> f64 {
    num(Some(&cs0(c)))
}

impl Translator {
    // -- conversions ---------------------------------------------------------------
    /// Implicitly convert to type t (GLSL rules), or fail.
    pub fn coerce(&mut self, ev: &EV, t: &GType, line: i64) -> Result<EV> {
        if is_handle_type(t) && !is_handle_type(&ev.ty) && matches!(ev.ty, GType::Sampler(_) | GType::Image(_)) && type_equals(&ev.ty, t) {
            let code = self.handle_value(ev, line)?;
            return Ok(EV { effects: ev.effects, ..EV::new(code, t.clone()) });
        }
        if type_equals(&ev.ty, t) {
            return self.value(ev);
        }
        // An input block instance copied to the output block of the same name (both declare the same members): one
        // block type in GLSL, two structures here (piglit glsl-1.50 interface-block-copy-vs-gs-fs).
        if let (GType::Struct(ft), GType::Struct(ts)) = (&ev.ty, t) {
            if let (Some(fb), Some(tb)) = (strip_io_suffix(&ft.name), strip_io_suffix(&ts.name)) {
                if fb == tb
                    && ft.fields.len() == ts.fields.len()
                    && ft.fields.iter().zip(ts.fields.iter()).all(|(f, g)| f.name == g.name && type_equals(&f.ty, &g.ty))
                {
                    // (Block values are variables or array elements: reading them per member has no side effects.)
                    let v = self.value(ev)?.code;
                    let code = format!(
                        "{}({})",
                        self.wgsl_type(t)?,
                        ts.fields.iter().map(|f| format!("({v}).{}", wgsl_field_name(&f.name))).collect::<Vec<_>>().join(", ")
                    );
                    return Ok(EV::new(code, t.clone()));
                }
            }
        }
        if !can_implicitly_convert(&ev.ty, t) {
            return self.fail(line, format!("cannot convert from '{}' to '{}'", type_name(&ev.ty), type_name(t)));
        }
        self.convert(ev, t)
    }

    /// Explicit numeric conversion between scalar/vector types of the same size (or bool).
    pub fn convert(&mut self, ev: &EV, t: &GType) -> Result<EV> {
        let v = self.value(ev)?;
        if type_equals(&v.ty, t) {
            return Ok(v);
        }
        if let Some(c) = &v.const_val {
            let cv = convert_const(c, t);
            let code = const_code(&cv, &|x| self.wgsl_type(x))?;
            return Ok(EV { simple: true, const_val: Some(cv), ..EV::new(code, t.clone()) });
        }
        if is64_type(&v.ty) || is64_type(t) {
            return dconvert(self, &v, t);
        }
        let code = if is_half_type(t) && !is_half_type(&v.ty) && scalar_kind(&v.ty) != Some(ScalarKind::Bool) {
            let inner = format!("{}({})", self.wgsl_type(t)?, v.code);
            self.half_round(&inner, t)?
        } else {
            format!("{}({})", self.wgsl_type(t)?, v.code)
        };
        Ok(EV { effects: v.effects, simple: false, uniform_scalar: uniform_scalar_of(&v), ..EV::new(code, t.clone()) })
    }

    // -- assignment ---------------------------------------------------------------
    /// Emit an assignment (`e.kind` is `ExprKind::Assign`). When `need_value`, returns the assigned value expression.
    pub(crate) fn assign(&mut self, e: &Expr, pre: &mut Vec<String>, need_value: bool) -> Result<Option<EV>> {
        let ExprKind::Assign { op: eop, target: etarget, value: evalue } = &e.kind else {
            return Err(CompileError::internal("assign: not an assignment"));
        };
        let target = self.lvalue(etarget, pre)?;
        if contains_opaque(&target.ty) || matches!(target.ty, GType::AtomicUint) {
            return self.fail(e.line, "opaque variables cannot be assigned");
        }
        if matches!(target.ty, GType::Array(..)) && self.es_version == 0 && self.version < 120 {
            return self.fail(e.line, "arrays cannot be assigned before GLSL 1.20");
        }
        // ESSL 1.00 sections 4.1.9 / 5.7: arrays (also inside structures) have no operators but indexing.
        if self.es_version == 100 && has_array_type(&target.ty) {
            return self.fail(e.line, "arrays and structures containing arrays cannot be assigned in ESSL 1.00");
        }
        if let ExprKind::Ident(n) = &etarget.kind {
            if self.implicit_arrays.contains(n) {
                return self.fail(e.line, format!("implicitly sized array '{n}' cannot be assigned"));
            }
        }
        let mut rhs: EV;
        if eop == "=" {
            let v = self.expr(evalue, pre, false)?;
            rhs = self.coerce(&v, &target.ty, e.line)?;
        } else {
            let op = &eop[..eop.len() - 1];
            // Evaluate target once: lvalue() already stabilized it.
            let whole = self.value(&EV { swizzle: None, ..target.clone() })?;
            let cur = match &target.swizzle {
                Some(sw) => self.swizzle_value(&whole, sw)?,
                None => whole,
            };
            let r = self.expr(evalue, pre, false)?;
            rhs = self.arith(op, &cur, &r, e.line, pre)?;
            rhs = self.coerce(&rhs, &target.ty, e.line)?;
        }
        if need_value {
            rhs = self.hoist(&rhs, pre, false)?;
        }
        self.store(&target, &rhs, pre, e.line)?;
        if need_value {
            Ok(Some(self.value(&EV { lvalue: false, ..target })?))
        } else {
            Ok(None)
        }
    }

    /// Evaluate an lvalue to a stable reference (index expressions with side effects hoisted). Swizzles: `EV::swizzle`
    /// (and `EV::base`).
    pub(crate) fn lvalue(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        if let ExprKind::Member { base: ebase, name } = &e.kind {
            let base = self.lvalue(ebase, pre)?;
            if matches!(base.ty, GType::Vector(..) | GType::Scalar(_)) {
                let n = if let GType::Vector(_, n) = &base.ty { *n as usize } else { 1 };
                let Some(idx) = parse_swizzle(name, n) else {
                    return self.fail(e.line, format!("invalid swizzle '{name}'"));
                };
                let mut uniq = idx.clone();
                uniq.sort_unstable();
                uniq.dedup();
                if uniq.len() != idx.len() {
                    return self.fail(e.line, format!("l-value swizzle '{name}' has repeated components"));
                }
                if let Some(bsw) = &base.swizzle {
                    // Swizzle of swizzle: compose.
                    let comp: Vec<usize> = idx.iter().map(|i| bsw.get(*i).copied().unwrap_or(0)).collect();
                    let ty = vec(scalar_kind(&base.ty).unwrap(), comp.len() as u32);
                    return Ok(EV { swizzle: Some(comp), ty, ..base });
                }
                if matches!(base.ty, GType::Scalar(_)) {
                    if idx.len() != 1 {
                        return self.fail(e.line, "cannot assign to multiple components of a scalar");
                    }
                    return Ok(base);
                }
                let GType::Vector(bs, _) = &base.ty else { unreachable!() };
                let bs = *bs;
                if idx.len() == 1 {
                    let i0 = idx[0];
                    let sc = vec(bs, 1);
                    let basebox = Some(Box::new(base.clone()));
                    match &base.rep {
                        Some(MemRep::Raw(_)) => {
                            let Some((rc, rr)) = self.layout.index(&base.code, &format!("{i0}u"), base.rep.as_ref().unwrap())? else {
                                return Err(CompileError::internal("Cannot read properties of null (reading 'code')"));
                            };
                            return Ok(EV { code: rc, ty: sc, rep: Some(rr), base: basebox, ..base });
                        }
                        Some(MemRep::Rmcol { base: rb, col, .. }) => {
                            let code = format!("{rb}[{i0}][{col}]");
                            return Ok(EV { code, ty: sc, rep: None, base: basebox, ..base });
                        }
                        Some(MemRep::Avec { .. }) => {
                            let code = format!("{}[{i0}]", base.code);
                            return Ok(EV { code, ty: sc.clone(), rep: Some(MemRep::Atomic(sc)), base: basebox, ..base });
                        }
                        Some(MemRep::Adbl { .. }) => {
                            let code = format!("{}[{i0}]", base.code);
                            return Ok(EV {
                                code,
                                ty: sc,
                                rep: Some(MemRep::Adbl { t: vec(ScalarKind::Double, 1), slots: 1 }),
                                base: basebox,
                                ..base
                            });
                        }
                        _ => {}
                    }
                    if is64_kind(Some(bs)) {
                        let code = format!("{}[{i0}]", base.code);
                        return Ok(EV { code, ty: sc, rep: None, base: basebox, ..base });
                    }
                    let code = format!("{}.{}", base.code, ['x', 'y', 'z', 'w'][i0]);
                    return Ok(EV { code, ty: sc, rep: None, base: basebox, ..base });
                }
                let ty = vec(bs, idx.len() as u32);
                return Ok(EV { swizzle: Some(idx), ty, ..base });
            }
        }
        if let ExprKind::Index { base: ebase, index: eindex } = &e.kind {
            if self.stage == ShaderStage::TessControl {
                if let ExprKind::Ident(name) = &ebase.kind {
                    // Per-vertex outputs may only be written at gl_InvocationID.
                    let per_vertex_out = name == "gl_out"
                        || self.tcs_out_instances.contains(name)
                        || self.outputs.iter().any(|o| {
                            let o = o.borrow();
                            o.per_vertex && (o.name == *name || o.name.starts_with(&format!("{name}.")))
                        });
                    if per_vertex_out && !matches!(&eindex.kind, ExprKind::Ident(n) if n == "gl_InvocationID") {
                        return self.fail(
                            e.line,
                            format!("per-vertex tessellation control output '{name}' can only be written at index gl_InvocationID"),
                        );
                    }
                }
            }
            self.check_implicit_index(e)?;
            let base = self.lvalue(ebase, pre)?;
            let idx = self.stable_index(eindex, pre)?;
            self.check_distance_index(e, &idx)?;
            if let Some(sw) = &base.swizzle {
                // Component of an l-value swizzle, e.g. `v.zyx[i] = x`: index the vector through the swizzle map.
                if base.rep.as_ref().is_some_and(|r| !matches!(r, MemRep::Nat(_))) {
                    return self.fail(e.line, "indexing a swizzle of this block member is not supported");
                }
                let sk = scalar_kind(&base.ty).unwrap();
                if let Some(c) = &idx.const_val {
                    let i = const_f64(c);
                    if i < 0.0 || i >= sw.len() as f64 {
                        return self.fail(e.line, format!("index {} out of range", crate::jsnum::fmt(i)));
                    }
                    let code = format!("{}.{}", base.code, ['x', 'y', 'z', 'w'][sw[i as usize]]);
                    let basebox = Some(Box::new(base.clone()));
                    return Ok(EV { swizzle: None, code, ty: vec(sk, 1), simple: true, base: basebox, ..base });
                }
                let ic = if matches!(idx.ty, GType::Scalar(ScalarKind::Uint)) { format!("i32({})", idx.code) } else { idx.code.clone() };
                let mut k = format!("{}i", sw[0]);
                for (j, s) in sw.iter().enumerate().skip(1) {
                    k = format!("select({k}, {s}i, {ic} == {j}i)");
                }
                let code = format!("{}[{k}]", base.code);
                let basebox = Some(Box::new(base.clone()));
                return Ok(EV { swizzle: None, code, ty: vec(sk, 1), simple: false, base: basebox, ..base });
            }
            if matches!(&base.ty, GType::Vector(ScalarKind::Float, 2))
                && idx.const_val.is_none()
                && base.rep.as_ref().is_none_or(|r| matches!(r, MemRep::Nat(_)))
            {
                // A store through a dynamically uniform index into a vec2 lands in component 0 on NVIDIA's Vulkan driver
                // (piglit vs-inout-index-inout-mat2-row): index through a select, which it compiles correctly.
                let ic = if matches!(idx.ty, GType::Scalar(ScalarKind::Uint)) { format!("i32({})", idx.code) } else { idx.code.clone() };
                let sel = EV { code: format!("select(0i, 1i, {ic} == 1i)"), ty: INT, simple: false, ..idx };
                return self.index_value(&base, &sel, e.line, None);
            }
            return self.index_value(&base, &idx, e.line, None);
        }
        if let ExprKind::Member { base: ebase, name } = &e.kind {
            self.check_buffer_access(e, Access::Write)?;
            let base = self.lvalue(ebase, pre)?;
            return self.member_value(&base, name, e.line, pre);
        }
        if let ExprKind::Ident(name) = &e.kind {
            self.check_buffer_access(e, Access::Write)?;
            let v = self.ident(e)?;
            if !v.lvalue {
                return self.fail(e.line, format!("'{name}': l-value required (read-only variable)"));
            }
            return Ok(v);
        }
        self.fail(e.line, "l-value required")
    }

    /// Assign a value to an l-value expression (used for out parameters of builtins).
    pub fn assign_to(&mut self, target: &Expr, v: &EV, pre: &mut Vec<String>, line: i64) -> Result<()> {
        let t = self.lvalue(target, pre)?;
        // (Built-ins of half floats compute in float: their out values are converted back.)
        let back = is_half_type(&t.ty) && scalar_kind(&v.ty) == Some(ScalarKind::Float);
        let val = if back { self.convert(v, &t.ty)? } else { self.coerce(v, &t.ty, line)? };
        self.store(&t, &val, pre, line)
    }

    pub(crate) fn stable_index(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ev = self.expr(e, pre, false)?;
        let v = self.value(&ev)?;
        if !matches!(v.ty, GType::Scalar(ScalarKind::Int | ScalarKind::Uint)) {
            return self.fail(e.line, "array index must be an integer");
        }
        let snap = self.snapshot_indices;
        self.hoist(&v, pre, snap)
    }

    /// Store a value into an lvalue (handles swizzles, atomics, layouts).
    pub(crate) fn store(&mut self, target: &EV, value: &EV, pre: &mut Vec<String>, line: i64) -> Result<()> {
        let root = target.root.clone();
        if self.stage == ShaderStage::TessControl {
            if let Some(root) = &root {
                let rn = root.borrow().name.clone();
                if rn == "gl_TessLevelOuter" || rn == "gl_TessLevelInner" {
                    self.note_tess_level_store(target, value);
                }
            }
        }
        if let Some(root) = &root {
            let (iface, block) = {
                let mut r = root.borrow_mut();
                r.written = true;
                (r.iface.clone(), r.block.clone())
            };
            if let Some(i) = iface {
                i.borrow_mut().written = true;
            }
            if let Some(b) = block {
                if b.borrow().kind == super::stage_types::BlockKind::Ubo {
                    return self.fail(line, "cannot write to a uniform block");
                }
                b.borrow_mut().written = true;
            }
        }
        if let Some(MemRep::Rmcol { base: rb, col, .. }) = &target.rep {
            // Column of a row_major matrix: one store per row.
            let vv = self.value(value)?;
            let v = self.hoist(&vv, pre, true)?;
            let comps: Vec<usize> = match &target.swizzle {
                Some(s) => s.clone(),
                None => (0..if let GType::Vector(_, n) = &target.ty { *n as usize } else { 1 }).collect(),
            };
            for (i, c) in comps.iter().enumerate() {
                pre.push(format!("{rb}[{c}][{col}] = {}{};", v.code, component_suffix(&v.ty, i)));
            }
            return Ok(());
        }
        if let Some(MemRep::Raw(rep)) = &target.rep {
            // Block stored as words (emulated half floats): component by component.
            let vv = self.value(value)?;
            let v = self.hoist(&vv, pre, true)?;
            if let Some(sw) = &target.swizzle {
                for (i, c) in sw.iter().enumerate() {
                    let Some((rc, rr)) = self.layout.index(&target.code, &format!("{c}u"), target.rep.as_ref().unwrap())? else {
                        return Err(CompileError::internal("Cannot read properties of null (reading 'code')"));
                    };
                    let MemRep::Raw(rr) = rr else {
                        return Err(CompileError::internal("raw store: not a raw representation"));
                    };
                    let lines = self.layout.raw_stores(&rc, &rr, &format!("{}{}", v.code, component_suffix(&v.ty, i)))?;
                    pre.extend(lines);
                }
            } else {
                let lines = self.layout.raw_stores(&target.code, rep, &v.code)?;
                pre.extend(lines);
            }
            return Ok(());
        }
        if let Some(sw) = &target.swizzle {
            // Snapshot the value: it may read the components being written (v.xyzw = v.wwwx).
            let vv = self.value(value)?;
            let v = self.hoist(&vv, pre, sw.len() > 1)?;
            let dbl = is64_kind(scalar_kind(&v.ty));
            if let Some(MemRep::Avec { s, .. }) = &target.rep {
                // Atomic vector (coherent / volatile member): one atomic store per component.
                for (i, c) in sw.iter().enumerate() {
                    pre.push(self.layout.word_store(&format!("{}[{c}]", target.code), Some(*s), &format!("{}{}", v.code, component_suffix(&v.ty, i))));
                }
                return Ok(());
            }
            if let Some(MemRep::Adbl { .. }) = &target.rep {
                // Atomic double vector: both halves of each component.
                for (i, c) in sw.iter().enumerate() {
                    let x = format!("{}{}", v.code, component_suffix(&v.ty, i));
                    pre.push(self.layout.word_store(&format!("{}[{c}][0]", target.code), Some(ScalarKind::Uint), &format!("{x}.x")));
                    pre.push(self.layout.word_store(&format!("{}[{c}][1]", target.code), Some(ScalarKind::Uint), &format!("{x}.y")));
                }
                return Ok(());
            }
            if let Some(r) = &target.rep {
                if !matches!(r, MemRep::Nat(_)) && !(dbl && matches!(r, MemRep::Dwrap { .. })) {
                    return self.fail(line, "swizzled store into this block member is not supported");
                }
            }
            for (i, c) in sw.iter().enumerate() {
                let acc = if dbl { format!("[{c}]") } else { format!(".{}", ['x', 'y', 'z', 'w'][*c]) };
                pre.push(format!("{}{acc} = {}{};", target.code, v.code, component_suffix(&v.ty, i)));
            }
            return Ok(());
        }
        let rep = target.rep.clone();
        // Atomics standing for floats (coherent / volatile members) hold their bits.
        let bits = |r: &MemRep, x: &str| atomic_bits(x, comp_kind(&r.t()));
        if let Some(MemRep::Atomic(t)) = &rep {
            pre.push(self.layout.word_store(&target.code, comp_kind(t), &value.code));
            return Ok(());
        }
        if let Some(MemRep::Avec { s, n, .. }) = &rep {
            let vv = self.value(value)?;
            let v = self.hoist(&vv, pre, false)?;
            for i in 0..*n as usize {
                pre.push(self.layout.word_store(&format!("{}[{i}]", target.code), Some(*s), &format!("{}.{}", v.code, ['x', 'y', 'z', 'w'][i])));
            }
            return Ok(());
        }
        if let Some(rep) = &rep {
            let array_of_atomics = matches!(rep, MemRep::Array { of, .. } if matches!(**of, MemRep::Atomic(_) | MemRep::Avec { .. }));
            if is_atomic_rep(rep) && (self.layout.fence || !array_of_atomics) {
                // Other atomic representations (coherent matrices, doubles, structs, padded arrays): word by word.
                let vv = self.value(value)?;
                let v = self.hoist(&vv, pre, true)?;
                let lines = self.layout.atomic_stores(&target.code, rep, &v.code)?;
                pre.extend(lines);
                return Ok(());
            }
            if let MemRep::Array { of, .. } = rep {
                if matches!(**of, MemRep::Atomic(_) | MemRep::Avec { .. }) {
                    if let GType::Array(_, tn) = &target.ty {
                        if *tn > 0 {
                            // Whole-array store into an array of atomics (e.g. shared int a[64] used with atomic*): element by element.
                            let vv = self.value(value)?;
                            let v = self.hoist(&vv, pre, true)?;
                            let i = self.fresh("i");
                            let el: Vec<String> = match &**of {
                                MemRep::Atomic(_) => {
                                    vec![format!("atomicStore(&{}[{i}], {});", target.code, bits(of, &format!("{}[{i}]", v.code)))]
                                }
                                other => {
                                    let n = if let GType::Vector(_, n) = other.t() { n } else { 0 };
                                    (0..n as usize)
                                        .map(|c| {
                                            format!(
                                                "atomicStore(&{}[{i}][{c}], {});",
                                                target.code,
                                                bits(of, &format!("{}[{i}].{}", v.code, ['x', 'y', 'z', 'w'][c]))
                                            )
                                        })
                                        .collect()
                                }
                            };
                            pre.push(format!("for (var {i} = 0u; {i} < {tn}u; {i} = {i} + 1u) {{"));
                            for l in el {
                                pre.push(format!("  {l}"));
                            }
                            pre.push("}".to_string());
                            return Ok(());
                        }
                    }
                }
            }
            if let MemRep::Wrap4(rt) = rep {
                let n = if let GType::Vector(_, n) = rt { *n } else { 1 };
                // (bool / bvec2 elements are stored as u32 words.)
                let is_bool = matches!(rt, GType::Scalar(ScalarKind::Bool) | GType::Vector(ScalarKind::Bool, _));
                let conv = |x: String| if is_bool { format!("select(0u, 1u, {x})") } else { x };
                if n == 1 {
                    pre.push(format!("{}.x = {};", target.code, conv(value.code.clone())));
                } else {
                    let v = self.hoist(value, pre, false)?;
                    pre.push(format!("{}.x = {};", target.code, conv(format!("{}.x", v.code))));
                    pre.push(format!("{}.y = {};", target.code, conv(format!("{}.y", v.code))));
                }
                return Ok(());
            }
            if !matches!(rep, MemRep::Nat(_)) {
                let sv = self.layout.store_value(&value.code, rep)?;
                pre.push(format!("{} = {sv};", target.code));
                return Ok(());
            }
        }
        pre.push(format!("{} = {};", target.code, value.code));
        Ok(())
    }

    /// Constant tessellation levels let the emulation size its work on the CPU (see `store`).
    fn note_tess_level_store(&mut self, target: &EV, value: &EV) {
        let cl = self.tess.const_levels.get_or_insert_with(|| ConstLevels {
            outer: vec![None; 4],
            inner: vec![None; 2],
            dynamic: false,
            outer_u: None,
            inner_u: None,
        });
        let m = RE_TESS_LEVEL.captures(&target.code);
        let cv = &value.const_val;
        let un = uniform_scalar_of(value);
        let outer = m.as_ref().is_some_and(|m| &m[1] == "Outer");
        let slot: Option<usize> = m.as_ref().and_then(|m| m[2].parse::<usize>().ok());
        // A level assigned different values (in different branches) is known on the GPU only.
        let prev_c: Option<f64> = slot.and_then(|i| (if outer { &cl.outer } else { &cl.inner }).get(i).copied().flatten());
        let prev_u: Option<String> = slot.and_then(|i| {
            let u = if outer { cl.outer_u.as_ref() } else { cl.inner_u.as_ref() };
            u.and_then(|u| u.get(i).cloned().flatten())
        });
        let no_swizzle = target.swizzle.is_none();
        let scalar_cv = cv.as_ref().filter(|c| matches!(c.ty, GType::Scalar(_)));
        if let (Some(_), Some(pc)) = (slot, prev_c) {
            let differs = match &prev_u {
                Some(pu) => Some(pu) != un.as_ref(),
                None => cv.is_none() || const_f64(cv.as_ref().unwrap()) != pc,
            };
            if differs {
                cl.dynamic = true;
                return;
            }
        }
        if let (Some(i), Some(c), true) = (slot, scalar_cv, no_swizzle) {
            let arr = if outer { &mut cl.outer } else { &mut cl.inner };
            if i < arr.len() {
                arr[i] = Some(const_f64(c));
            }
        } else if let (Some(i), Some(u), true) = (slot, un, no_swizzle) {
            // A uniform: known on the CPU at draw time (stored as level 0 here, the uniform name beside it).
            let arr = if outer { &mut cl.outer } else { &mut cl.inner };
            if i < arr.len() {
                arr[i] = Some(0.0);
            }
            let ua = if outer { cl.outer_u.get_or_insert_with(|| vec![None; 4]) } else { cl.inner_u.get_or_insert_with(|| vec![None; 2]) };
            if i < ua.len() {
                ua[i] = Some(u);
            }
        } else {
            cl.dynamic = true;
        }
    }

    /// `++` / `--` of `operand` (`op` is `"++"` or `"--"`).
    pub(crate) fn inc_dec(&mut self, operand: &Expr, op: &str, prefix: bool, pre: &mut Vec<String>, need_value: bool) -> Result<Option<EV>> {
        let target = self.lvalue(operand, pre)?;
        let t = target.ty.clone();
        let sk = scalar_kind(&t);
        let sk = match sk {
            Some(s) if s != ScalarKind::Bool => s,
            _ => return self.fail(operand.line, format!("'{op}' requires a numeric operand")),
        };
        let cur = self.value(&EV { swizzle: None, ..target.clone() })?;
        let cur_v = match &target.swizzle {
            Some(sw) => self.swizzle_value(&cur, sw)?,
            None => cur,
        };
        let mut old: Option<EV> = None;
        if need_value && !prefix {
            old = Some(self.hoist(&cur_v, pre, true)?);
        }
        let one_ev: EV = if is_int64_kind(Some(sk)) {
            let ty = if sk == ScalarKind::Int64 { INT64 } else { UINT64 };
            EV { simple: true, const_val: Some(ConstVal { ty: ty.clone(), v: vec![ConstScalar::Big(1)] }), ..EV::new(lconst(1), ty) }
        } else if sk == ScalarKind::Double {
            EV { simple: true, const_val: Some(ConstVal { ty: DOUBLE, v: vec![ConstScalar::Num(1.0)] }), ..EV::new(dconst(1.0), DOUBLE) }
        } else if sk == ScalarKind::Float {
            EV { simple: true, const_val: Some(ConstVal { ty: FLOAT, v: vec![ConstScalar::Num(1.0)] }), ..EV::new("1.0f", FLOAT) }
        } else if sk == ScalarKind::Uint {
            EV { simple: true, const_val: Some(ConstVal { ty: UINT, v: vec![ConstScalar::Num(1.0)] }), ..EV::new("1u", UINT) }
        } else {
            EV { simple: true, const_val: Some(ConstVal { ty: INT, v: vec![ConstScalar::Num(1.0)] }), ..EV::new("1i", INT) }
        };
        let lhs = EV { const_val: None, ..old.clone().unwrap_or(cur_v) };
        let r = self.arith(&op[..1], &lhs, &one_ev, operand.line, pre)?;
        let nv = EV::new(r.code, t);
        if need_value && prefix {
            let h = self.hoist(&nv, pre, false)?;
            self.store(&target, &h, pre, operand.line)?;
            return Ok(Some(h));
        }
        self.store(&target, &nv, pre, operand.line)?;
        Ok(old)
    }
}
