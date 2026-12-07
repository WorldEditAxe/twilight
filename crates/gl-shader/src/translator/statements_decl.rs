//! Translator: switch statements, local declarations, initializers and expression statements. Ports the second
//! half of `src/glsl/translator/statements.ts` (`switchStmt` .. `exprStatement`).
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged

use crate::ast::{Expr, ExprKind, Stmt, StmtKind, VarDecl};
use crate::consteval::ConstVal;
use crate::error::{CompileError, Result};
use crate::jsnum;
use crate::types::{
    can_implicitly_convert, contains_opaque, type_name, vec, GType, ScalarKind,
};

use super::ast_walk::is_user_call;
use super::base::Translator;
use super::globals::QualWhere;
use super::stage_types::ShaderStage;
use super::symbols::{LoopCtx, LoopKind, Storage, Sym, VarSym, EV};
use super::util::{has_unsized_dim, indent, same_array_shape, INF_VAR};

/// A label of a `case` clause.
#[derive(Clone, Copy, PartialEq)]
enum Label {
    Num(i64),
    Default,
}

struct Clause<'a> {
    labels: Vec<Label>,
    stmts: Vec<&'a Stmt>,
}

impl Translator {
    pub(crate) fn switch_stmt(&mut self, s: &Stmt, out: &mut Vec<String>) -> Result<()> {
        let StmtKind::Switch { expr: sexpr, body } = &s.kind else {
            return Err(CompileError::internal("switchStmt: not a switch statement"));
        };
        let mut pre: Vec<String> = Vec::new();
        let ev = self.expr(sexpr, &mut pre, false)?;
        let sel = self.value(&ev)?;
        if !matches!(sel.ty, GType::Scalar(ScalarKind::Int | ScalarKind::Uint)) {
            return self.fail(s.line, "switch selector must be int or uint");
        }
        out.extend(pre);
        // The switch body is one scope (ESSL 3.10 section 4.2.2): a variable declared under one case label
        // is visible under the following ones, which WGSL's separate case blocks cannot express. Such
        // declarations are hoisted in front of the switch; in place they only assign the initializer.
        let hoisted: Vec<(&Stmt, &VarDecl)> = body
            .iter()
            .filter_map(|st| match &st.kind {
                StmtKind::Decl(d) if !d.declarators.is_empty() && d.quals.storage != Some(crate::ast::StorageQualifier::Const) => Some((st, d)),
                _ => None,
            })
            .collect();
        if !hoisted.is_empty() {
            let mut inner: Vec<String> = Vec::new();
            self.push_scope();
            for (hs, hd) in &hoisted {
                if let Some(st) = hd.quals.storage {
                    return self.fail(hs.line, format!("storage qualifier '{}' not allowed on local variables", st.as_str()));
                }
                for decl in &hd.declarators {
                    let t = self.resolve_type(&hd.ty, &decl.array_dims, decl.init.as_ref())?;
                    if matches!(&t, GType::Array(_, n) if *n < 0) {
                        return self.fail(decl.line, format!("'{}': unsized array needs an initializer", decl.name));
                    }
                    if contains_opaque(&t) {
                        return self.fail(decl.line, "opaque types cannot be local variables");
                    }
                    let name = self.names.borrow_mut().ident(&decl.name);
                    inner.push(format!("var {name}: {};", self.wgsl_type(&t)?));
                    let sym = VarSym::new(decl.name.clone(), t, Storage::Local, name);
                    self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
                }
                self.hoisted_decls.insert(*hd as *const VarDecl as usize);
            }
            let r = self.switch_clauses(s, &sel, &mut inner);
            // (The addresses stay meaningful only while the statements are alive: forget them.)
            for (_, hd) in &hoisted {
                self.hoisted_decls.remove(&(*hd as *const VarDecl as usize));
            }
            r?;
            self.pop_scope();
            out.push("{".to_string());
            out.extend(inner.iter().map(|l| indent(l)));
            out.push("}".to_string());
            return Ok(());
        }
        self.switch_clauses(s, &sel, out)
    }

    /// Initializers of a declaration hoisted out of a switch body (see switchStmt).
    pub(crate) fn hoisted_decl_init(&mut self, d: &VarDecl, out: &mut Vec<String>) -> Result<()> {
        for decl in &d.declarators {
            let Some(init_e) = &decl.init else { continue };
            let sym = match self.lookup(&decl.name) {
                Some(Sym::Var(v)) => v,
                _ => return self.fail(decl.line, format!("'{}': undeclared identifier", decl.name)),
            };
            let (sty, scode) = {
                let s = sym.borrow();
                (s.ty.clone(), s.code.clone())
            };
            let mut pre: Vec<String> = Vec::new();
            let init = self.initializer(init_e, &sty, &mut pre)?;
            out.extend(pre);
            out.push(format!("{scode} = {};", init.code));
        }
        Ok(())
    }

    pub(crate) fn switch_clauses(&mut self, s: &Stmt, sel: &EV, out: &mut Vec<String>) -> Result<()> {
        let StmtKind::Switch { body, .. } = &s.kind else {
            return Err(CompileError::internal("switchClauses: not a switch statement"));
        };
        // Group statements into clauses.
        let mut clauses: Vec<Clause> = Vec::new();
        for st in body {
            if let StmtKind::Case(ce) = &st.kind {
                if clauses.last().is_none_or(|c| !c.stmts.is_empty()) {
                    clauses.push(Clause { labels: Vec::new(), stmts: Vec::new() });
                }
                if let Some(ce) = ce {
                    let v = self.const_int(ce, "case label")?;
                    if self.es_version == 0 {
                        let lt = self.expr(ce, &mut Vec::new(), true)?.ty;
                        if !can_implicitly_convert(&lt, &sel.ty) {
                            return self.fail(
                                st.line,
                                format!("case label type does not match the switch selector type '{}'", type_name(&sel.ty)),
                            );
                        }
                    }
                    if clauses.iter().any(|c| c.labels.contains(&Label::Num(v))) {
                        return self.fail(st.line, format!("duplicate case label '{v}'"));
                    }
                    clauses.last_mut().unwrap().labels.push(Label::Num(v));
                } else {
                    if clauses.iter().any(|c| c.labels.contains(&Label::Default)) {
                        return self.fail(st.line, "duplicate default label");
                    }
                    clauses.last_mut().unwrap().labels.push(Label::Default);
                }
            } else {
                let Some(cur) = clauses.last_mut() else {
                    return self.fail(st.line, "statement before the first case label");
                };
                cur.stmts.push(st);
            }
        }
        // GLSL 4.60 section 6.2: a label must be followed by a statement before the end of the switch.
        if self.es_version == 0 && clauses.last().is_some_and(|c| c.stmts.is_empty()) {
            return self.fail(s.line, "a case label must be followed by a statement");
        }
        let terminates = |stmts: &[&Stmt]| -> bool {
            stmts.last().is_some_and(|l| matches!(l.kind, StmtKind::Break | StmtKind::Continue | StmtKind::Return(_) | StmtKind::Discard))
        };
        let is_uint = matches!(sel.ty, GType::Scalar(ScalarKind::Uint));
        let lit = |v: i64| if is_uint { format!("{}u", jsnum::to_uint32(v as f64)) } else { format!("{}i", jsnum::to_int32(v as f64)) };
        let mut lines: Vec<String> = Vec::new();
        let mut has_default = false;
        self.loop_stack.push(LoopCtx { kind: LoopKind::Switch });
        for ci in 0..clauses.len() {
            // Fallthrough: append following clauses' statements until one terminates.
            let mut stmts: Vec<&Stmt> = clauses[ci].stmts.clone();
            let mut k = ci;
            while !terminates(&stmts) && k + 1 < clauses.len() {
                k += 1;
                stmts.extend(clauses[k].stmts.iter().copied());
            }
            if stmts.last().is_some_and(|l| matches!(l.kind, StmtKind::Break)) {
                stmts.pop();
            }
            let labels: Vec<String> = clauses[ci]
                .labels
                .iter()
                .map(|l| match l {
                    Label::Default => "default".to_string(),
                    Label::Num(v) => lit(*v),
                })
                .collect();
            if clauses[ci].labels.contains(&Label::Default) {
                has_default = true;
            }
            let mut bodyl: Vec<String> = Vec::new();
            self.push_scope();
            for st in &stmts {
                self.stmt(st, &mut bodyl)?;
            }
            self.pop_scope();
            lines.push(format!("case {}: {{", labels.join(", ")));
            lines.extend(bodyl.iter().map(|l| indent(l)));
            lines.push("}".to_string());
        }
        self.loop_stack.pop();
        if !has_default {
            lines.push("default: {}".to_string());
        }
        out.push(format!("switch ({}) {{", sel.code));
        out.extend(lines.iter().map(|l| indent(l)));
        out.push("}".to_string());
        Ok(())
    }

    pub(crate) fn local_decl(&mut self, d: &VarDecl, out: &mut Vec<String>) -> Result<()> {
        if d.declarators.is_empty() {
            if d.ty.struct_def.is_some() {
                self.resolve_type(&d.ty, &[], None)?;
            }
            return Ok(());
        }
        let is_const = d.quals.storage == Some(crate::ast::StorageQualifier::Const);
        if let (Some(st), false) = (d.quals.storage, is_const) {
            return self.fail(d.line, format!("storage qualifier '{}' not allowed on local variables", st.as_str()));
        }
        // GLSL 1.20 §4.6.1: invariant only at global scope (on outputs).
        if d.quals.invariant && self.es_version == 0 {
            return self.fail(d.line, "'invariant' is only allowed at global scope");
        }
        for decl in &d.declarators {
            if decl.name.starts_with("gl_") {
                return self.fail(decl.line, format!("'{}': identifiers starting with 'gl_' are reserved", decl.name));
            }
            let mut t = self.resolve_type(&d.ty, &decl.array_dims, decl.init.as_ref())?;
            if !is_const && self.resize_redeclaration(decl, &t, decl.init.as_ref(), out)? {
                continue;
            }
            // (GLSL 1.10 / 1.20: a local unsized array that is never indexed nor resized is harmless; Mesa accepts it,
            // piglit glslparsertest CorrectFull.frag. It gets one element.)
            // (Also in later versions: `float[] x = float[](1), y;`, VK-GL-CTS arrays_of_arrays_gl UnsizedArrays2.)
            let implicit_n: Option<i64> = self.unsized_array_size(&decl.name).or(if self.es_version == 0 { Some(1) } else { None });
            if let (GType::Array(of, n), None, Some(inn)) = (&t, &decl.init, implicit_n) {
                if *n < 0 {
                    t = GType::Array(of.clone(), inn);
                    self.implicit_arrays.insert(decl.name.clone());
                    let sid = self.scopes.last().map(|s| s.id).unwrap_or(0);
                    self.resizable.insert(decl.name.clone(), sid);
                }
            }
            self.check_memory_qualifiers(&d.quals, &t, QualWhere::Local, decl.line)?;
            if let Some(l0) = d.quals.layout.first() {
                return self.fail(decl.line, format!("layout({}) cannot qualify a local variable", l0.name));
            }
            self.check_storage_and_precision(&d.quals, &d.ty, decl.line, false)?;
            let prec = d.quals.precision.clone().or_else(|| d.ty.precision.clone());
            self.check_es_float_precision(prec.as_deref(), &t, decl.line)?;
            self.check_aux_qualifiers(&d.quals, QualWhere::Local, d.quals.storage.map(|s| s.as_str()), decl.line)?;
            if matches!(&t, GType::Array(_, n) if *n < 0) {
                return self.fail(decl.line, format!("'{}': unsized array needs an initializer", decl.name));
            }
            if contains_opaque(&t) {
                return self.fail(decl.line, "opaque types cannot be local variables");
            }
            let name = self.names.borrow_mut().ident(&decl.name);
            let mut pre: Vec<String> = Vec::new();
            let mut init: Option<EV> = None;
            if let Some(ie) = &decl.init {
                init = Some(self.initializer(ie, &t, &mut pre)?);
            }
            if let Some(i) = &init {
                if has_unsized_dim(&t) {
                    t = i.ty.clone();
                }
            }
            out.extend(pre);
            // Declare after evaluating the initializer (GLSL: the name is visible in its own initializer, rarely relied upon).
            let mut sym = VarSym::new(decl.name.clone(), t.clone(), Storage::Local, name.clone());
            if is_const {
                let Some(init) = &init else {
                    return self.fail(decl.line, format!("const '{}' requires an initializer", decl.name));
                };
                let ie = decl.init.as_ref().unwrap();
                if self.es_version != 0 && init.const_val.is_none() && !self.es_constant_expr(ie) {
                    return self.fail(decl.line, format!("const '{}' must be initialized with a constant expression", decl.name));
                }
                if self.es_version == 0 && !self.desktop_const_init(ie, init, true) {
                    return self.fail(decl.line, format!("const '{}' must be initialized with a constant expression", decl.name));
                }
                sym.readonly = true;
                sym.const_decl = true;
                if let Some(cv) = &init.const_val {
                    sym.const_val = Some(cv.clone());
                    let kw = if init.code.contains(INF_VAR) { "let" } else { "const" };
                    out.push(format!("{kw} {name}: {} = {};", self.wgsl_type(&t)?, init.code));
                } else {
                    out.push(format!("let {name}: {} = {};", self.wgsl_type(&t)?, init.code));
                }
            } else if let Some(init) = &init {
                out.push(format!("var {name}: {} = {};", self.wgsl_type(&t)?, init.code));
            } else if !(matches!(t, GType::Array(..)) && self.length_only_local(&decl.name)) {
                out.push(format!("var {name}: {};", self.wgsl_type(&t)?));
            }
            self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
        }
        Ok(())
    }

    /// Evaluate an initializer (expression or initializer list) as type t.
    pub(crate) fn initializer(&mut self, e: &Expr, t: &GType, pre: &mut Vec<String>) -> Result<EV> {
        if let ExprKind::InitList(elements) = &e.kind {
            match t {
                GType::Scalar(_) => {
                    return self.fail(e.line, format!("an initializer list cannot initialize the scalar type '{}'", type_name(t)));
                }
                GType::Array(of, n) => {
                    if *n >= 0 && elements.len() as i64 != *n {
                        return self.fail(e.line, format!("initializer list has {} elements, expected {}", elements.len(), n));
                    }
                    let mut els: Vec<EV> = Vec::with_capacity(elements.len());
                    for x in elements {
                        els.push(self.initializer(x, of, pre)?);
                    }
                    let at = GType::Array(of.clone(), els.len() as i64);
                    let cv = if els.iter().all(|x| x.const_val.as_ref().is_some_and(|c| !matches!(c.ty, GType::Struct(_)))) {
                        Some(ConstVal { ty: at.clone(), v: els.iter().flat_map(|x| x.const_val.as_ref().unwrap().v.clone()).collect() })
                    } else {
                        None
                    };
                    let code = format!("{}({})", self.wgsl_type(&at)?, els.iter().map(|x| x.code.clone()).collect::<Vec<_>>().join(", "));
                    return Ok(EV { const_val: cv, ..EV::new(code, at) });
                }
                GType::Struct(st) => {
                    if elements.len() != st.fields.len() {
                        return self.fail(e.line, "wrong number of struct initializers");
                    }
                    let mut els: Vec<EV> = Vec::new();
                    for (i, x) in elements.iter().enumerate() {
                        els.push(self.initializer(x, &st.fields[i].ty, pre)?);
                    }
                    let code = format!("{}({})", self.wgsl_type(t)?, els.iter().map(|x| x.code.clone()).collect::<Vec<_>>().join(", "));
                    return Ok(EV::new(code, t.clone()));
                }
                GType::Vector(s, n) => {
                    let mut els: Vec<EV> = Vec::new();
                    for x in elements {
                        els.push(self.initializer(x, &vec(*s, 1), pre)?);
                    }
                    if els.len() != *n as usize {
                        return self.fail(e.line, "wrong number of vector initializers");
                    }
                    return self.construct_value(t, &els, e.line, pre);
                }
                GType::Matrix(m) => {
                    let col = vec(if m.d { ScalarKind::Double } else { ScalarKind::Float }, m.r);
                    let mut els: Vec<EV> = Vec::new();
                    for x in elements {
                        els.push(self.initializer(x, &col, pre)?);
                    }
                    if els.len() != m.c as usize {
                        return self.fail(e.line, "wrong number of matrix initializers");
                    }
                    return self.construct_value(t, &els, e.line, pre);
                }
                _ => {}
            }
            if elements.len() != 1 {
                return self.fail(e.line, "scalar initializer list must have one element");
            }
            return self.initializer(&elements[0], t, pre);
        }
        let v = self.expr(e, pre, false)?;
        // Implicitly sized (also inner) dimensions take the initializer's sizes (GLSL 4.30 / ESSL 3.10 section 4.1.9).
        if has_unsized_dim(t) && matches!(v.ty, GType::Array(..)) && same_array_shape(t, &v.ty) {
            return self.value(&v);
        }
        self.coerce(&v, t, e.line)
    }

    /// Expression evaluated for side effects only.
    pub(crate) fn expr_statement(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<()> {
        match &e.kind {
            ExprKind::Assign { .. } => {
                self.assign(e, pre, false)?;
                return Ok(());
            }
            ExprKind::Unary { op, operand } => {
                if op == "++" || op == "--" {
                    self.inc_dec(operand, op, true, pre, false)?;
                    return Ok(());
                }
            }
            ExprKind::Postfix { op, operand } => {
                self.inc_dec(operand, op, false, pre, false)?;
                return Ok(());
            }
            ExprKind::Sequence(exprs) => {
                self.check_operator(",", exprs, e.line)?;
                for x in exprs {
                    self.expr_statement(x, pre)?;
                }
                return Ok(());
            }
            ExprKind::Ident(name) => {
                // GL_EXT_demote_to_helper_invocation: `demote;` (WGSL's discard: the invocation goes on as a helper).
                if name == "demote" && self.lookup("demote").is_none() && self.extension_enabled("GL_EXT_demote_to_helper_invocation") {
                    if self.stage != ShaderStage::Fragment {
                        return self.fail(e.line, "'demote' is only allowed in fragment shaders");
                    }
                    let flag = self.demoted_flag();
                    pre.push(format!("{flag} = true;"));
                    pre.push("discard;".to_string());
                    return Ok(());
                }
            }
            ExprKind::Call { .. } => {
                let v = self.expr(e, pre, true)?;
                if !v.code.is_empty() && !matches!(v.ty, GType::Void) {
                    pre.push(if is_user_call(&v) { format!("{};", v.code) } else { format!("_ = {};", v.code) });
                } else if !v.code.is_empty() {
                    pre.push(format!("{};", v.code));
                }
                return Ok(());
            }
            ExprKind::Ternary { cond, then, else_ } => {
                self.check_operator("?:", &[(**then).clone(), (**else_).clone()], e.line)?;
                // Opaque values are only operands of indexing, member selection and parentheses (GLSL 4.60 section 4.1.7).
                for x in [then, else_] {
                    if let ExprKind::Ident(n) = &x.kind {
                        if let Some(Sym::Var(v)) = self.lookup(n) {
                            let vb = v.borrow();
                            if contains_opaque(&vb.ty) || matches!(vb.ty, GType::AtomicUint) {
                                drop(vb);
                                return self.fail(e.line, "opaque types cannot be operands of ?:");
                            }
                        }
                    }
                }
                // Evaluate as if/else to preserve side effects of branches.
                let c = self.cond_expr(cond, pre)?;
                let mut a: Vec<String> = Vec::new();
                let mut b: Vec<String> = Vec::new();
                self.expr_statement(then, &mut a)?;
                self.expr_statement(else_, &mut b)?;
                pre.push(format!("if ({c}) {{"));
                pre.extend(a.iter().map(|l| indent(l)));
                pre.push("} else {".to_string());
                pre.extend(b.iter().map(|l| indent(l)));
                pre.push("}".to_string());
                return Ok(());
            }
            _ => {}
        }
        let v = self.expr(e, pre, false)?;
        if v.effects {
            let vv = self.value(&v)?;
            pre.push(format!("_ = {};", vv.code));
        }
        Ok(())
    }
}
