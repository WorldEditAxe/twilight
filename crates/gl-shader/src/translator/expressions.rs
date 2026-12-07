//! Translator: expression dispatch, identifiers, unary / binary / ternary operators.
//! Ports `src/glsl/translator/expressions.ts`.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use crate::ast::{Expr, ExprKind};
use crate::consteval::{convert_scalar, fold_binary, fold_unary, num, truthy, ConstScalar, ConstVal};
use crate::error::{CompileError, Result};
use crate::fp64::{darith, dconst, dequality_parts, dneg};
use crate::int64::{larith, lconst, lequality_parts, lshift, lunary};
use crate::jsnum;
use crate::names::wgsl_field_name;
use crate::types::{
    can_implicitly_convert, contains_opaque, is64_kind, is_double_type, is_half_type, is_int64_kind, mat_of, scalar, scalar_kind,
    type_equals, type_name, vec, GType, ScalarKind, BOOL, DOUBLE, FLOAT, INT, INT64, UINT, UINT64,
};

use super::ast_walk::{expr_has_effects, has_call};
use super::base::Translator;
use super::calls::cs0;
use super::stage_types::UniformUse;
use super::symbols::{Sym, Storage, EV};
use super::util::{
    const_code, float_literal, half_literal, has_array_type, indent, int_literal, parenthesize, vec_of,
};

impl Translator {
    // ---------------------------------------------------------------------------
    // Expressions

    /// `discard_result` is set for a call whose value is unused.
    pub fn expr(&mut self, e: &Expr, pre: &mut Vec<String>, discard_result: bool) -> Result<EV> {
        // ESSL 3.00 section 4.3.7: a uniform block instance (or block array element) is only usable as the
        // operand of member selection (and a block array as the operand of indexing / length()).
        if self.es_version >= 300
            && matches!(e.kind, ExprKind::Ident(_) | ExprKind::Index { .. })
            && !self.block_operands.contains(&e.id)
            && self.is_block_instance_ref(e)
        {
            return self.fail(e.line, "a uniform block instance can only be used to select a member");
        }
        match &e.kind {
            ExprKind::IntLit { value, unsigned, big } => {
                if let Some(big) = big {
                    self.require_int64(e.line)?;
                    let ty = if *unsigned { UINT64 } else { INT64 };
                    let v: i128 = if *unsigned { (*big as u64) as i128 } else { (*big as i64) as i128 };
                    return Ok(EV {
                        simple: true,
                        const_val: Some(ConstVal { ty: ty.clone(), v: vec![ConstScalar::Big(v)] }),
                        ..EV::new(lconst(v), ty)
                    });
                }
                let ty = if *unsigned { UINT } else { INT };
                let v: f64 = if *unsigned { jsnum::to_uint32(*value as f64) as f64 } else { jsnum::to_int32(*value as f64) as f64 };
                let code = int_literal(v, if *unsigned { ScalarKind::Uint } else { ScalarKind::Int });
                Ok(EV { simple: true, const_val: Some(ConstVal { ty: ty.clone(), v: vec![ConstScalar::Num(v)] }), ..EV::new(code, ty) })
            }
            ExprKind::FloatLit { value, double, half, .. } => {
                if *half {
                    self.require_half(e.line)?;
                    let v = num(Some(&convert_scalar(ConstScalar::Num(*value), ScalarKind::Float16)));
                    let ty = GType::Scalar(ScalarKind::Float16);
                    return Ok(EV {
                        simple: true,
                        const_val: Some(ConstVal { ty: ty.clone(), v: vec![ConstScalar::Num(v)] }),
                        ..EV::new(half_literal(v), ty)
                    });
                }
                if *double {
                    return Ok(EV {
                        simple: true,
                        const_val: Some(ConstVal { ty: DOUBLE, v: vec![ConstScalar::Num(*value)] }),
                        ..EV::new(dconst(*value), DOUBLE)
                    });
                }
                Ok(EV {
                    simple: true,
                    const_val: Some(ConstVal { ty: FLOAT, v: vec![ConstScalar::Num(jsnum::fround(*value))] }),
                    ..EV::new(float_literal(*value), FLOAT)
                })
            }
            ExprKind::BoolLit(b) => Ok(EV {
                simple: true,
                const_val: Some(ConstVal { ty: BOOL, v: vec![ConstScalar::Bool(*b)] }),
                ..EV::new(b.to_string(), BOOL)
            }),
            ExprKind::Ident(_) => {
                self.check_buffer_access(e, super::base::Access::Read)?;
                self.ident(e)
            }
            ExprKind::Sequence(exprs) => {
                self.check_operator(",", exprs, e.line)?;
                for x in &exprs[..exprs.len().saturating_sub(1)] {
                    self.expr_statement(x, pre)?;
                }
                let Some(last_e) = exprs.last() else {
                    return Err(CompileError::internal("Cannot read properties of undefined (reading 'kind')"));
                };
                let last = self.expr(last_e, pre, false)?;
                // ESSL 3.00 section 12.43: the sequence operator never yields a constant expression (it may in ESSL 1.00);
                // nor in desktop GLSL (array-size-sequence: `float a[5, 3]` / `a[(5, 3)]` are errors).
                Ok(if self.es_version != 100 { EV { const_val: None, ..last } } else { last })
            }
            ExprKind::Assign { .. } => match self.assign(e, pre, true)? {
                Some(v) => Ok(v),
                None => Err(CompileError::internal("assignment without a value")),
            },
            ExprKind::Unary { .. } => self.unary(e, pre),
            ExprKind::Postfix { op, operand } => match self.inc_dec(operand, op, false, pre, true)? {
                Some(v) => Ok(v),
                None => Err(CompileError::internal("increment without a value")),
            },
            ExprKind::Binary { .. } => self.binary(e, pre),
            ExprKind::Ternary { .. } => self.ternary(e, pre),
            ExprKind::Call { .. } => self.call(e, pre, discard_result),
            ExprKind::Length(_) => {
                self.check_gl_in_access(e)?;
                self.length_of(e, pre)
            }
            ExprKind::Index { .. } => {
                self.check_gl_in_access(e)?;
                self.index(e, pre)
            }
            ExprKind::Member { .. } => {
                self.check_buffer_access(e, super::base::Access::Read)?;
                self.check_gl_in_access(e)?;
                self.member(e, pre)
            }
            ExprKind::InitList(_) => self.fail(e.line, "initializer list not allowed here"),
        }
    }

    /// `e` names a uniform/buffer block instance or an element of a block instance array.
    pub(crate) fn is_block_instance_ref(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(n) => matches!(self.lookup(n), Some(Sym::Var(s)) if s.borrow().storage == Storage::Block),
            ExprKind::Index { base, .. } => {
                if let ExprKind::Ident(n) = &base.kind {
                    matches!(self.lookup(n), Some(Sym::Var(s)) if {
                        let s = s.borrow();
                        s.storage == Storage::Block && matches!(s.ty, GType::Array(..))
                    })
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// An identifier expression (`e.kind` is `ExprKind::Ident`).
    pub(crate) fn ident(&mut self, e: &Expr) -> Result<EV> {
        let ExprKind::Ident(name) = &e.kind else {
            return Err(CompileError::internal("ident: not an identifier"));
        };
        let Some(sym) = self.lookup(name) else {
            let saved = self.builtin_ident.take();
            self.builtin_ident = Some(e.clone());
            let b = self.builtin_variable(name, e.line);
            self.builtin_ident = saved;
            if let Some(b) = b? {
                return Ok(b);
            }
            return self.fail(e.line, format!("'{name}': undeclared identifier"));
        };
        let s = match sym {
            Sym::Func(_) => return self.fail(e.line, format!("'{name}' is a function")),
            Sym::Var(s) => s,
        };
        if s.borrow().subroutine.is_some() {
            return self.fail(e.line, format!("subroutine uniform '{name}' can only be called"));
        }
        let sv = s.borrow().clone();
        if sv.storage == Storage::Uniform && sv.code.starts_with("_u.") {
            self.uses_default_block = true;
        }
        if let Some(i) = &sv.iface {
            i.borrow_mut().referenced = true;
        }
        if let Some(keys) = &sv.use_keys {
            for k in keys {
                self.used_resources.insert(k.clone());
            }
            match &self.current_fn {
                Some(f) => self.fn_uses.entry(super::symbols::overload_key(&f.borrow())).or_default().extend(keys.iter().cloned()),
                None => self.global_uses.extend(keys.iter().cloned()),
            }
        }
        if let Some(ud) = self.uniform_decls.get(&super::symbols::PtrKey(s.clone())).cloned() {
            // Indexed with a constant: index() records the element; otherwise the whole uniform is used.
            let mut u = ud.borrow_mut();
            if self.index_base == Some(e.id) && matches!(u.ty, GType::Array(..)) {
                if u.use_.is_none() {
                    u.use_ = Some(UniformUse { max: -2 });
                }
            } else {
                u.use_ = Some(UniformUse { max: -1 });
            }
        }
        if let Some(h) = &sv.handles {
            return Ok(EV { handles: Some(h.clone()), root: Some(s.clone()), simple: true, ..EV::new("", sv.ty.clone()) });
        }
        if sv.storage == Storage::Block && sv.code.is_empty() {
            // Array of blocks: only indexable.
            return Ok(EV { rep: sv.rep.clone(), root: Some(s.clone()), simple: true, lvalue: !sv.readonly, ..EV::new("", sv.ty.clone()) });
        }
        Ok(EV {
            rep: sv.rep.clone(),
            lvalue: !sv.readonly,
            root: Some(s.clone()),
            simple: true,
            const_val: sv.const_val.clone(),
            ac_flat: sv.ac_flat.clone(),
            ..EV::new(sv.code.clone(), sv.ty.clone())
        })
    }

    pub(crate) fn swizzle_value(&mut self, v: &EV, idx: &[usize]) -> Result<EV> {
        let Some(s) = scalar_kind(&v.ty) else {
            return Err(CompileError::internal("Cannot read properties of undefined (reading 'k')"));
        };
        if is64_kind(Some(s)) {
            let rt = vec(s, idx.len() as u32);
            if matches!(v.ty, GType::Scalar(_)) {
                if idx.len() == 1 {
                    return Ok(v.clone());
                }
                let code = format!("{}({})", self.wgsl_type(&rt)?, idx.iter().map(|_| v.code.clone()).collect::<Vec<_>>().join(", "));
                return Ok(EV::new(code, rt));
            }
            if idx.len() == 1 {
                return Ok(EV::new(format!("{}[{}]", v.code, idx[0]), rt));
            }
            let code = format!(
                "{}({})",
                self.wgsl_type(&rt)?,
                idx.iter().map(|i| format!("{}[{i}]", v.code)).collect::<Vec<_>>().join(", ")
            );
            return Ok(EV::new(code, rt));
        }
        let sw: String = idx.iter().map(|i| ['x', 'y', 'z', 'w'][*i]).collect();
        Ok(EV::new(format!("{}.{sw}", v.code), vec(s, idx.len() as u32)))
    }

    // -- operators -------------------------------------------------------------------
    /// A unary expression (`e.kind` is `ExprKind::Unary`).
    pub(crate) fn unary(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Unary { op, operand } = &e.kind else {
            return Err(CompileError::internal("unary: not a unary expression"));
        };
        if op == "++" || op == "--" {
            return match self.inc_dec(operand, op, true, pre, true)? {
                Some(v) => Ok(v),
                None => Err(CompileError::internal("increment without a value")),
            };
        }
        let ev = self.expr(operand, pre, false)?;
        let v = self.value(&ev)?;
        let sk = scalar_kind(&v.ty);
        let cv = v.const_val.as_ref().and_then(|c| fold_unary(op, c));
        let with_const = |r: EV| -> EV {
            match &cv {
                Some(c) => EV { const_val: Some(c.clone()), ..r },
                None => r,
            }
        };
        match op.as_str() {
            "+" => {
                if sk.is_none() || sk == Some(ScalarKind::Bool) {
                    return self.fail(e.line, "'+' requires a numeric operand");
                }
                Ok(v)
            }
            "-" => {
                if sk.is_none() || sk == Some(ScalarKind::Bool) {
                    return self.fail(e.line, "'-' requires a numeric operand");
                }
                if sk == Some(ScalarKind::Uint) {
                    let code = format!("({}() - {})", self.wgsl_type(&v.ty)?, v.code);
                    return Ok(with_const(EV { effects: v.effects, ..EV::new(code, v.ty.clone()) }));
                }
                if is_int64_kind(sk) {
                    if let Some(cv) = &cv {
                        let code = const_code(cv, &|x| self.wgsl_type(x))?;
                        return Ok(EV { simple: true, const_val: Some(cv.clone()), ..EV::new(code, v.ty.clone()) });
                    }
                    return lunary(self, "-", &v, pre);
                }
                if sk == Some(ScalarKind::Double) {
                    if let Some(cv) = &cv {
                        let code = const_code(cv, &|x| self.wgsl_type(x))?;
                        return Ok(EV { simple: true, const_val: Some(cv.clone()), ..EV::new(code, v.ty.clone()) });
                    }
                    return dneg(self, &v, pre);
                }
                if matches!(v.ty, GType::Matrix(_)) {
                    return Ok(with_const(EV { effects: v.effects, ..EV::new(format!("({} * -1.0f)", v.code), v.ty.clone()) }));
                }
                // Infinite constants are re-emitted (their bits), not negated at run time.
                if let Some(cv) = &cv {
                    if sk == Some(ScalarKind::Float) && cv.v.iter().any(|x| !num(Some(x)).is_finite()) {
                        let code = const_code(cv, &|x| self.wgsl_type(x))?;
                        return Ok(EV { simple: true, const_val: Some(cv.clone()), ..EV::new(code, v.ty.clone()) });
                    }
                }
                Ok(with_const(EV { effects: v.effects, ..EV::new(format!("-{}", parenthesize(&v.code)), v.ty.clone()) }))
            }
            "!" => {
                if !type_equals(&v.ty, &BOOL) {
                    return self.fail(e.line, "'!' requires a bool operand");
                }
                Ok(with_const(EV { effects: v.effects, ..EV::new(format!("!{}", parenthesize(&v.code)), BOOL) }))
            }
            "~" => {
                if (self.es_version == 0 && self.version < 130 && !self.gpu_shader4()) || self.es_version == 100 {
                    return self.fail(e.line, "operator '~' is reserved before GLSL 1.30 / in ESSL 1.00");
                }
                if is_int64_kind(sk) {
                    if let Some(cv) = &cv {
                        let code = const_code(cv, &|x| self.wgsl_type(x))?;
                        return Ok(EV { simple: true, const_val: Some(cv.clone()), ..EV::new(code, v.ty.clone()) });
                    }
                    return lunary(self, "~", &v, pre);
                }
                if sk != Some(ScalarKind::Int) && sk != Some(ScalarKind::Uint) {
                    return self.fail(e.line, "'~' requires an integer operand");
                }
                Ok(with_const(EV { effects: v.effects, ..EV::new(format!("~{}", parenthesize(&v.code)), v.ty.clone()) }))
            }
            _ => Err(CompileError::internal("unary: unknown operator")),
        }
    }

    /// A binary expression (`e.kind` is `ExprKind::Binary`).
    pub(crate) fn binary(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Binary { op, left, right } = &e.kind else {
            return Err(CompileError::internal("binary: not a binary expression"));
        };
        let op = op.as_str();
        if (op == "==" || op == "!=")
            && [left, right].iter().any(|x| matches!(&x.kind, ExprKind::Ident(n) if self.implicit_arrays.contains(n)))
        {
            return self.fail(e.line, format!("'{op}': implicitly sized arrays cannot be compared"));
        }
        if op == "&&" || op == "||" {
            let lv = self.expr(left, pre, false)?;
            let l = self.value(&lv)?;
            if !type_equals(&l.ty, &BOOL) {
                return self.fail(e.line, format!("'{op}' requires bool operands"));
            }
            let mut rpre: Vec<String> = Vec::new();
            let rv = self.expr(right, &mut rpre, false)?;
            let r = self.value(&rv)?;
            if !type_equals(&r.ty, &BOOL) {
                return self.fail(e.line, format!("'{op}' requires bool operands"));
            }
            if rpre.is_empty() {
                let cv = match (&l.const_val, &r.const_val) {
                    (Some(lc), Some(rc)) => {
                        let (a, b) = (cs0(lc), cs0(rc));
                        let v = if op == "&&" {
                            if truthy(Some(&a)) { b } else { a }
                        } else if truthy(Some(&a)) {
                            a
                        } else {
                            b
                        };
                        Some(ConstVal { ty: BOOL, v: vec![v] })
                    }
                    _ => None,
                };
                return Ok(EV {
                    effects: l.effects || r.effects,
                    const_val: cv,
                    ..EV::new(format!("({} {op} {})", l.code, r.code), BOOL)
                });
            }
            let t = self.fresh("t");
            pre.push(format!("var {t} = {};", l.code));
            pre.push(if op == "&&" { format!("if ({t}) {{") } else { format!("if (!{t}) {{") });
            for l in &rpre {
                pre.push(indent(l));
            }
            pre.push(format!("  {t} = {};", r.code));
            pre.push("}".to_string());
            return Ok(EV { simple: true, ..EV::new(t, BOOL) });
        }
        let l = self.expr(left, pre, false)?;
        if expr_has_effects(right) && !l.simple && l.const_val.is_none() {
            // Preserve left-to-right evaluation order.
            let lh = self.hoist(&l, pre, false)?;
            let r = self.expr(right, pre, false)?;
            return self.arith(op, &lh, &r, e.line, pre);
        }
        let r = self.expr(right, pre, false)?;
        let res = self.arith(op, &l, &r, e.line, pre)?;
        // Long operator chains (a[0] + a[1] + ... + a[128]): bound the parenthesis nesting of the WGSL expression.
        let depth = l.depth.max(r.depth) + 1;
        if depth > 32 && res.const_val.is_none() && !matches!(res.ty, GType::Void) {
            return self.hoist(&res, pre, true);
        }
        Ok(EV { depth, ..res })
    }

    /// Typecheck and emit a binary operator on already-evaluated operands.
    pub fn arith(&mut self, op: &str, a0: &EV, b0: &EV, line: i64, pre: &mut Vec<String>) -> Result<EV> {
        let r = self.arith_op(op, a0, b0, line, pre)?;
        // Emulated half floats: each operation rounds (f32 holds products exactly; sums and quotients round once more
        // harmlessly, f32 having more than 2 * 11 + 2 bits).
        if self.half_emu() && r.const_val.is_none() && is_half_type(&r.ty) && ["+", "-", "*", "/"].contains(&op) {
            let code = self.half_round(&r.code, &r.ty)?;
            return Ok(EV { code, simple: false, ..r });
        }
        Ok(r)
    }

    pub(crate) fn arith_op(&mut self, op: &str, a0: &EV, b0: &EV, line: i64, pre: &mut Vec<String>) -> Result<EV> {
        let mut a = self.value(a0)?;
        let mut b = self.value(b0)?;
        let effects = a.effects || b.effects;
        let ta = a.ty.clone();
        let tb = b.ty.clone();
        let sa = scalar_kind(&ta);
        let sb = scalar_kind(&tb);
        let eq_op = op == "==" || op == "!=";
        if eq_op && (matches!(ta, GType::Array(..)) || matches!(tb, GType::Array(..))) && self.es_version == 0 && self.version < 120 {
            return self.fail(line, format!("'{op}': arrays cannot be compared before GLSL 1.20"));
        }
        if eq_op && self.es_version == 100 && (has_array_type(&ta) || has_array_type(&tb)) {
            return self.fail(line, format!("'{op}': arrays and structures containing arrays cannot be compared in ESSL 1.00"));
        }
        if eq_op && matches!(ta, GType::Array(..) | GType::Struct(_)) || eq_op && matches!(tb, GType::Array(..) | GType::Struct(_)) {
            if !type_equals(&ta, &tb) || type_name(&ta) != type_name(&tb) || contains_opaque(&ta) {
                return self.fail(line, format!("'{op}': operand types differ"));
            }
            let code = self.equality(op, &a, &b, pre)?;
            return Ok(EV { effects, ..EV::new(code, BOOL) });
        }
        let (Some(sa), Some(sb)) = (sa, sb) else {
            return self.fail(line, format!("'{op}': wrong operand types {} and {}", type_name(&ta), type_name(&tb)));
        };
        if eq_op {
            // Bring to a common type.
            (a, b) = self.common_type(&a, &b, line, op)?;
            // (A folded comparison is emitted as its literal: the NaN-safe helpers cannot appear in module-scope constants.)
            let code = self.equality(op, &a, &b, pre)?;
            return self.dfold(op, &a, &b, EV { effects, ..EV::new(code, BOOL) });
        }
        if op == "^^" {
            if !type_equals(&ta, &BOOL) || !type_equals(&tb, &BOOL) {
                return self.fail(line, "'^^' requires bool operands");
            }
            return Ok(fold_ev(op, &a, &b, EV { effects, ..EV::new(format!("({} != {})", a.code, b.code), BOOL) }));
        }
        if sa == ScalarKind::Bool || sb == ScalarKind::Bool {
            return self.fail(line, format!("'{op}': operands cannot be bool"));
        }
        if ["<", ">", "<=", ">="].contains(&op) {
            if !matches!(ta, GType::Scalar(_)) || !matches!(tb, GType::Scalar(_)) {
                return self.fail(line, format!("'{op}' requires scalar operands (use lessThan() etc. for vectors)"));
            }
            (a, b) = self.common_type(&a, &b, line, op)?;
            if scalar_kind(&a.ty) == Some(ScalarKind::Double) {
                let r = darith(self, op, &a, &b, line, pre)?;
                return Ok(fold_ev(op, &a, &b, r));
            }
            if is_int64_kind(scalar_kind(&a.ty)) {
                let r = larith(self, op, &a, &b, line, pre)?;
                return Ok(fold_ev(op, &a, &b, r));
            }
            return Ok(fold_ev(op, &a, &b, EV { effects, ..EV::new(format!("({} {op} {})", a.code, b.code), BOOL) }));
        }
        if (op == "<<" || op == ">>") && self.es_version == 100 {
            return self.fail(line, format!("operator '{op}' is reserved in ESSL 1.00"));
        }
        if op == "<<" || op == ">>" {
            if sa == ScalarKind::Float
                || sb == ScalarKind::Float
                || sa == ScalarKind::Double
                || sb == ScalarKind::Double
                || matches!(ta, GType::Matrix(_))
                || matches!(tb, GType::Matrix(_))
            {
                return self.fail(line, format!("'{op}' requires integer operands"));
            }
            if matches!(ta, GType::Scalar(_)) && matches!(tb, GType::Vector(..)) {
                return self.fail(line, format!("'{op}': scalar shifted by a vector"));
            }
            let n = if let GType::Vector(_, n) = &ta { *n as usize } else { 1 };
            if let GType::Vector(_, tn) = &tb {
                if *tn as usize != n {
                    return self.fail(line, format!("'{op}': vector size mismatch"));
                }
            }
            if is_int64_kind(Some(sa)) || is_int64_kind(Some(sb)) {
                let r = lshift(self, op, &a, &b, pre)?;
                let f = fold_ev(op, &a, &b, r);
                if let Some(cv) = &f.const_val {
                    let code = const_code(cv, &|x| self.wgsl_type(x))?;
                    return Ok(EV { code, simple: true, ..f });
                }
                return Ok(f);
            }
            let shift_t = vec(ScalarKind::Uint, n as u32);
            let rb: String = if let (Some(c), GType::Scalar(_)) = (&b.const_val, &tb) {
                let u = jsnum::to_uint32(num(Some(&cs0(c))));
                if n == 1 { format!("{u}u") } else { format!("vec{n}<u32>({u}u)") }
            } else if type_equals(&tb, &shift_t) {
                b.code.clone()
            } else if matches!(tb, GType::Scalar(_)) && n > 1 {
                format!("vec{n}<u32>(u32({}))", b.code)
            } else {
                format!("{}({})", self.wgsl_type(&shift_t)?, b.code)
            };
            return Ok(fold_ev(op, &a, &b, EV { effects, ..EV::new(format!("({} {op} {rb})", a.code), ta.clone()) }));
        }
        if ["%", "&", "|", "^", "<<", ">>"].contains(&op)
            && ((self.es_version == 0 && self.version < 130 && !self.gpu_shader4()) || self.es_version == 100)
        {
            return self.fail(line, format!("operator '{op}' is reserved before GLSL 1.30 / in ESSL 1.00"));
        }
        if ["%", "&", "|", "^"].contains(&op) {
            if sa == ScalarKind::Float || sb == ScalarKind::Float || sa == ScalarKind::Double || sb == ScalarKind::Double {
                return self.fail(line, format!("'{op}' requires integer operands"));
            }
            (a, b) = self.common_type(&a, &b, line, op)?;
            if is_int64_kind(scalar_kind(&a.ty)) {
                let r = larith(self, op, &a, &b, line, pre)?;
                return self.dfold(op, &a, &b, r);
            }
            // WGSL requires matching shapes for bitwise operators and %.
            let ra = a.ty.clone();
            let rb2 = b.ty.clone();
            let mut ac = a.code.clone();
            let mut bc = b.code.clone();
            let mut rt = ra.clone();
            match (&ra, &rb2) {
                (GType::Vector(..), GType::Scalar(_)) => bc = format!("{}({})", self.wgsl_type(&ra)?, bc),
                (GType::Scalar(_), GType::Vector(..)) => {
                    ac = format!("{}({})", self.wgsl_type(&rb2)?, ac);
                    rt = rb2.clone();
                }
                (GType::Vector(_, n1), GType::Vector(_, n2)) if n1 != n2 => {
                    return self.fail(line, format!("'{op}': vector size mismatch"));
                }
                _ => {}
            }
            return Ok(fold_ev(op, &a, &b, EV { effects, ..EV::new(format!("({ac} {op} {bc})"), rt) }));
        }
        if ["+", "-", "*", "/"].contains(&op) {
            (a, b) = self.common_type(&a, &b, line, op)?;
            if scalar_kind(&a.ty) == Some(ScalarKind::Double) {
                let r = darith(self, op, &a, &b, line, pre)?;
                return self.dfold(op, &a, &b, r);
            }
            if is_int64_kind(scalar_kind(&a.ty)) {
                let r = larith(self, op, &a, &b, line, pre)?;
                return self.dfold(op, &a, &b, r);
            }
            // Folded half float arithmetic: the rounded literal (WGSL rejects constant f16 expressions that overflow).
            if scalar_kind(&a.ty) == Some(ScalarKind::Float16) && a.const_val.is_some() && b.const_val.is_some() {
                let r = if matches!(a.ty, GType::Matrix(_)) || matches!(b.ty, GType::Matrix(_)) {
                    self.matrix_arith(op, &a, &b, line, pre)?
                } else {
                    let ty = if matches!(a.ty, GType::Vector(..)) { a.ty.clone() } else { b.ty.clone() };
                    EV { effects, ..EV::new(format!("({} {op} {})", a.code, b.code), ty) }
                };
                let f = fold_ev(op, &a, &b, r);
                if let Some(cv) = &f.const_val {
                    let code = const_code(cv, &|x| self.wgsl_type(x))?;
                    return Ok(EV { code, simple: true, ..f });
                }
            }
            let aa = a.ty.clone();
            let bb = b.ty.clone();
            if matches!(aa, GType::Matrix(_)) || matches!(bb, GType::Matrix(_)) {
                let r = self.matrix_arith(op, &a, &b, line, pre)?;
                return Ok(fold_ev(op, &a, &b, r));
            }
            if let (GType::Vector(_, n1), GType::Vector(_, n2)) = (&aa, &bb) {
                if n1 != n2 {
                    return self.fail(line, format!("'{op}': vector size mismatch"));
                }
            }
            let rt = if matches!(aa, GType::Vector(..)) { aa.clone() } else { bb.clone() };
            if op == "*"
                && self.identifiers.contains("precise")
                && scalar_kind(&rt) == Some(ScalarKind::Float)
                && !(a.const_val.is_some() && b.const_val.is_some())
            {
                // `precise` (GLSL 4.00 section 4.7): products must not be fused into a following addition (FMA). WGSL has no
                // NoContraction: the product passes through an XOR with a runtime zero the compiler cannot see through.
                self.uses_default_block = true;
                let z = self.helper("_wpz", "fn _wpz() -> u32 { return bitcast<u32>(_u._w_hdr.a.w) >> 31u; }");
                let n = if let GType::Vector(_, n) = &rt { *n } else { 1 };
                let ft = if n == 1 { "f32".to_string() } else { format!("vec{n}<f32>") };
                let ut = if n == 1 { "u32".to_string() } else { format!("vec{n}<u32>") };
                let code = format!("bitcast<{ft}>(bitcast<{ut}>({} * {}) ^ {ut}({z}()))", a.code, b.code);
                return Ok(EV { effects, ..EV::new(code, rt) });
            }
            return Ok(fold_ev(op, &a, &b, EV { effects, ..EV::new(format!("({} {op} {})", a.code, b.code), rt) }));
        }
        self.fail(line, format!("unknown operator '{op}'"))
    }

    /// Folded double / 64-bit integer arithmetic is exact in JS: use the literal instead of the emulation.
    fn dfold(&mut self, op: &str, a: &EV, b: &EV, r: EV) -> Result<EV> {
        let f = fold_ev(op, a, b, r);
        if let Some(cv) = &f.const_val {
            let code = const_code(cv, &|x| self.wgsl_type(x))?;
            return Ok(EV { code, simple: true, ..f });
        }
        Ok(f)
    }

    pub(crate) fn matrix_arith(&mut self, op: &str, a: &EV, b: &EV, line: i64, pre: &mut Vec<String>) -> Result<EV> {
        let ta = a.ty.clone();
        let tb = b.ty.clone();
        let effects = a.effects || b.effects;
        // (float or float16 matrices: one kind after commonType.)
        let mk = scalar_kind(if matches!(ta, GType::Matrix(_)) { &ta } else { &tb }).unwrap_or(ScalarKind::Float);
        if op == "*" {
            match (&ta, &tb) {
                (GType::Matrix(ma), GType::Matrix(mb)) => {
                    if ma.c != mb.r {
                        return self.fail(line, "matrix dimensions do not match for *");
                    }
                    return Ok(EV { effects, ..EV::new(format!("({} * {})", a.code, b.code), mat_of(mb.c, ma.r, mk)) });
                }
                (GType::Matrix(ma), GType::Vector(_, bn)) => {
                    if ma.c != *bn {
                        return self.fail(line, "matrix/vector dimensions do not match");
                    }
                    return Ok(EV { effects, ..EV::new(format!("({} * {})", a.code, b.code), vec(mk, ma.r)) });
                }
                (GType::Vector(_, an), GType::Matrix(mb)) => {
                    if *an != mb.r {
                        return self.fail(line, "vector/matrix dimensions do not match");
                    }
                    return Ok(EV { effects, ..EV::new(format!("({} * {})", a.code, b.code), vec(mk, mb.c)) });
                }
                _ => {}
            }
            // matrix * scalar
            let rt = if matches!(ta, GType::Matrix(_)) { ta.clone() } else { tb.clone() };
            return Ok(EV { effects, ..EV::new(format!("({} * {})", a.code, b.code), rt) });
        }
        // + - / : component-wise.
        let GType::Matrix(m) = (if matches!(ta, GType::Matrix(_)) { &ta } else { &tb }) else {
            return Err(CompileError::internal("matrixArith: no matrix operand"));
        };
        let m = *m;
        let mt = GType::Matrix(m);
        if let (GType::Matrix(ma), GType::Matrix(mb)) = (&ta, &tb) {
            if ma.c != mb.c || ma.r != mb.r {
                return self.fail(line, "matrix dimensions must match");
            }
            if op != "/" {
                return Ok(EV { effects, ..EV::new(format!("({} {op} {})", a.code, b.code), mt) });
            }
        }
        if matches!(ta, GType::Vector(..)) || matches!(tb, GType::Vector(..)) {
            return self.fail(line, format!("'{op}' between matrix and vector"));
        }
        if op == "/" && matches!(ta, GType::Matrix(_)) && matches!(tb, GType::Scalar(_)) {
            return Ok(EV {
                effects,
                ..EV::new(format!("({} * ({} / {}))", a.code, if m.h { "1.0h" } else { "1.0f" }, b.code), mt)
            });
        }
        // Expand per column.
        let ha = self.hoist(a, pre, false)?;
        let hb = self.hoist(b, pre, false)?;
        let mut cols: Vec<String> = Vec::new();
        for i in 0..m.c {
            let ca = if matches!(ta, GType::Matrix(_)) { format!("{}[{i}]", ha.code) } else { ha.code.clone() };
            let cb = if matches!(tb, GType::Matrix(_)) { format!("{}[{i}]", hb.code) } else { hb.code.clone() };
            cols.push(format!("({ca} {op} {cb})"));
        }
        let code = format!("{}({})", self.wgsl_type(&mt)?, cols.join(", "));
        Ok(EV { effects, ..EV::new(code, mt) })
    }

    pub(crate) fn equality(&mut self, op: &str, a: &EV, b: &EV, pre: &mut Vec<String>) -> Result<String> {
        let t = a.ty.clone();
        if is_double_type(&t) && matches!(t, GType::Scalar(_)) {
            let parts = dequality_parts(self, &t, &a.code, &b.code)?;
            let e = parts.into_iter().next().unwrap_or_else(|| "undefined".to_string());
            return Ok(if op == "==" { e } else { format!("!{e}") });
        }
        if let GType::Scalar(s) = &t {
            if is_int64_kind(Some(*s)) {
                return Ok(if op == "==" { format!("all({} == {})", a.code, b.code) } else { format!("any({} != {})", a.code, b.code) });
            }
        }
        if matches!(t, GType::Scalar(_) | GType::Vector(..)) && scalar_kind(&t) == Some(ScalarKind::Float) {
            // IEEE comparisons with NaN (e.g. from intBitsToFloat): drivers may assume finite math, so the NaN test is
            // done on the bits.
            let n = if let GType::Vector(_, n) = &t { *n } else { 1 };
            let ty = if n == 1 { "f32".to_string() } else { format!("vec{n}<f32>") };
            let uty = if n == 1 { "u32".to_string() } else { format!("vec{n}<u32>") };
            let ret = if n == 1 { "a == b && !na && !nb" } else { "all(a == b) && !any(na) && !any(nb)" };
            let name = self.helper(
                &format!("_w_feq{n}"),
                &format!(
                    "fn _w_feq{n}(a: {ty}, b: {ty}) -> bool {{\n  let na = (bitcast<{uty}>(a) & {uty}(0x7fffffffu)) > {uty}(0x7f800000u);\n  let nb = (bitcast<{uty}>(b) & {uty}(0x7fffffffu)) > {uty}(0x7f800000u);\n  return {ret};\n}}"
                ),
            );
            return Ok(if op == "==" { format!("{name}({}, {})", a.code, b.code) } else { format!("!{name}({}, {})", a.code, b.code) });
        }
        if matches!(t, GType::Scalar(_)) {
            return Ok(format!("({} {op} {})", a.code, b.code));
        }
        if let GType::Vector(s, _) = &t {
            if !is64_kind(Some(*s)) {
                return Ok(if op == "==" { format!("all({} == {})", a.code, b.code) } else { format!("any({} != {})", a.code, b.code) });
            }
        }
        let ha = self.hoist(a, pre, false)?;
        let hb = self.hoist(b, pre, false)?;
        let parts = self.equality_parts(&t, &ha.code, &hb.code)?;
        let all = if parts.is_empty() { "true".to_string() } else { parts.join(" && ") };
        Ok(if op == "==" { format!("({all})") } else { format!("!({all})") })
    }

    pub(crate) fn equality_parts(&mut self, t: &GType, a: &str, b: &str) -> Result<Vec<String>> {
        if is_double_type(t) {
            return dequality_parts(self, t, a, b);
        }
        if let GType::Scalar(s) | GType::Vector(s, _) = t {
            if is_int64_kind(Some(*s)) {
                return Ok(lequality_parts(t, a, b));
            }
        }
        match t {
            GType::Scalar(_) => Ok(vec![format!("({a} == {b})")]),
            GType::Vector(..) => Ok(vec![format!("all({a} == {b})")]),
            GType::Matrix(m) => Ok((0..m.c).map(|i| format!("all({a}[{i}] == {b}[{i}])")).collect()),
            GType::Array(of, n) => {
                let mut r = Vec::new();
                for i in 0..*n {
                    r.extend(self.equality_parts(of, &format!("{a}[{i}]"), &format!("{b}[{i}]"))?);
                }
                Ok(r)
            }
            GType::Struct(st) => {
                let mut r = Vec::new();
                for f in &st.fields {
                    let n = wgsl_field_name(&f.name);
                    r.extend(self.equality_parts(&f.ty, &format!("{a}.{n}"), &format!("{b}.{n}"))?);
                }
                Ok(r)
            }
            _ => Ok(vec!["false".to_string()]),
        }
    }

    /// Apply GLSL implicit conversions so both operands share a scalar type.
    pub(crate) fn common_type(&mut self, a: &EV, b: &EV, line: i64, op: &str) -> Result<(EV, EV)> {
        // Arrays are not first-class (comparable) before GLSL 1.20.
        if (matches!(a.ty, GType::Array(..)) || matches!(b.ty, GType::Array(..))) && self.es_version == 0 && self.version < 120 {
            return self.fail(line, format!("'{op}': arrays cannot be operands before GLSL 1.20"));
        }
        let sa = scalar_kind(&a.ty);
        let sb = scalar_kind(&b.ty);
        let (sa, sb) = match (sa, sb) {
            (Some(x), Some(y)) if x != y => (x, y),
            _ => {
                if sa != sb {
                    return self.fail(line, format!("'{op}': incompatible operand types"));
                }
                if (op == "==" || op == "!=") && !type_equals(&a.ty, &b.ty) {
                    return self.fail(line, format!("'{op}': operand types differ"));
                }
                return Ok((a.clone(), b.clone()));
            }
        };
        // The common type is the "smallest" type both operands convert to (GL_ARB_gpu_shader_int64 issue 2: as close
        // as possible in size and type to the operands), e.g. int64_t + float -> double.
        use ScalarKind::*;
        let order = [Int, Uint, Int64, Uint64, Float16, Float, Double];
        let msg = || format!("'{op}': incompatible operand types {} and {}", type_name(&a.ty), type_name(&b.ty));
        if !order.contains(&sa) || !order.contains(&sb) {
            return self.fail(line, msg());
        }
        // GLSL 4.60 section 4.1.10: only the implicit conversions of the shader's version (int -> uint from 4.00).
        let found = order.iter().copied().find(|k| {
            (*k == sa || can_implicitly_convert(&scalar(sa), &scalar(*k))) && (*k == sb || can_implicitly_convert(&scalar(sb), &scalar(*k)))
        });
        let Some(target) = found else {
            return self.fail(line, msg());
        };
        let conv = |s: &mut Translator, v: &EV| -> Result<EV> {
            let t = match &v.ty {
                GType::Matrix(m) => mat_of(m.c, m.r, target),
                other => vec_of(other, target),
            };
            if type_equals(&v.ty, &t) {
                Ok(v.clone())
            } else {
                s.convert(v, &t)
            }
        };
        let ca = conv(self, a)?;
        let cb = conv(self, b)?;
        Ok((ca, cb))
    }

    /// A conditional expression (`e.kind` is `ExprKind::Ternary`).
    pub(crate) fn ternary(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Ternary { cond, then, else_ } = &e.kind else {
            return Err(CompileError::internal("ternary: not a conditional expression"));
        };
        let cev = self.expr(cond, pre, false)?;
        let c = self.value(&cev)?;
        if !type_equals(&c.ty, &BOOL) {
            return self.fail(e.line, "ternary condition must be bool");
        }
        let mut apre: Vec<String> = Vec::new();
        let mut bpre: Vec<String> = Vec::new();
        let av = self.expr(then, &mut apre, false)?;
        let mut a = self.value(&av)?;
        let bv = self.expr(else_, &mut bpre, false)?;
        let mut b = self.value(&bv)?;
        let hook = self.opts.hooks.as_ref().and_then(|h| h.operator.clone());
        if let Some(h) = hook {
            if let Some(msg) = h("?:", &[a.ty.clone(), b.ty.clone()], self.es_version).filter(|m| !m.is_empty()) {
                return self.fail(e.line, msg);
            }
        }
        // Opaque values are only operands of indexing, member selection and parentheses (GLSL 4.60 section 4.1.7).
        if contains_opaque(&a.ty) || contains_opaque(&b.ty) {
            return self.fail(e.line, "opaque types cannot be operands of ?:");
        }
        if (matches!(a.ty, GType::Array(..)) || matches!(b.ty, GType::Array(..))) && self.es_version == 0 && self.version < 120 {
            return self.fail(e.line, "arrays cannot be operands of ?: before GLSL 1.20");
        }
        if !type_equals(&a.ty, &b.ty) {
            if can_implicitly_convert(&a.ty, &b.ty) {
                a = self.convert(&a, &b.ty)?;
            } else if can_implicitly_convert(&b.ty, &a.ty) {
                b = self.convert(&b, &a.ty)?;
            } else {
                return self.fail(e.line, format!("ternary branches have different types {} and {}", type_name(&a.ty), type_name(&b.ty)));
            }
        }
        let t = a.ty.clone();
        if let Some(cv) = &c.const_val {
            return if truthy(cv.v.first()) {
                pre.extend(apre);
                Ok(a)
            } else {
                pre.extend(bpre);
                Ok(b)
            };
        }
        let selectable = matches!(t, GType::Scalar(_)) || matches!(&t, GType::Vector(s, _) if !is64_kind(Some(*s)));
        if selectable && apre.is_empty() && bpre.is_empty() && !a.effects && !b.effects && !has_call(then) && !has_call(else_) {
            return Ok(EV::new(format!("select({}, {}, {})", b.code, a.code, c.code), t));
        }
        let tmp = self.fresh("t");
        pre.push(format!("var {tmp}: {};", self.wgsl_type(&t)?));
        pre.push(format!("if ({}) {{", c.code));
        for l in &apre {
            pre.push(indent(l));
        }
        pre.push(format!("  {tmp} = {};", a.code));
        pre.push("} else {".to_string());
        for l in &bpre {
            pre.push(indent(l));
        }
        pre.push(format!("  {tmp} = {};", b.code));
        pre.push("}".to_string());
        Ok(EV { simple: true, ..EV::new(tmp, t) })
    }
}

/// `fold(r)` of `arithOp`: attach the folded value of `a op b` when both operands are constants.
fn fold_ev(op: &str, a: &EV, b: &EV, r: EV) -> EV {
    if let (Some(ac), Some(bc)) = (&a.const_val, &b.const_val) {
        if let Some(cv) = fold_binary(op, ac, bc, &r.ty) {
            // A float operation of constants with a NaN / infinite result (0.0 / 0.0, 1.0 / 0.0): Tint rejects
            // such constant expressions, so the result is emitted from its bits.
            if let (GType::Scalar(ScalarKind::Float), Some(v)) = (&cv.ty, cv.v.first()) {
                let x = num(Some(v));
                if !x.is_finite() {
                    return EV { code: float_literal(x), const_val: Some(cv), ..r };
                }
            }
            return EV { const_val: Some(cv), ..r };
        }
    }
    r
}
