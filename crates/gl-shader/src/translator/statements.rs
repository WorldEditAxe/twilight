//! Translator: statements and control flow (loops, switch, barriers, discard, local declarations).
//! Ports `src/glsl/translator/statements.ts`.
//!
//! Narrowed TS statement kinds (`If`, `For`, `Switch`) are `s: &Stmt` whose `kind` is that variant.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use indexmap::IndexSet;

use crate::ast::{Cond, Declarator, Expr, ExprKind, FunctionDecl, ExternalDecl, Stmt, StmtKind, VarDecl};
use crate::consteval::truthy;
use crate::error::{CompileError, Result};
use crate::types::{
    type_equals, type_name, GType, BOOL,
};

use super::ast_walk::{find_node, Node};
use super::base::Translator;
use super::stage_types::ShaderStage;
use super::symbols::{LoopCtx, LoopKind, PtrKey, Storage, Sym, VarSym};
use super::util::indent;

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
    /// Translate a statement into `out` (lines of WGSL).
    pub(crate) fn stmt(&mut self, s: &Stmt, out: &mut Vec<String>) -> Result<()> {
        let flow = matches!(
            s.kind,
            StmtKind::If { .. } | StmtKind::For { .. } | StmtKind::While { .. } | StmtKind::DoWhile { .. } | StmtKind::Switch { .. }
        );
        if flow {
            self.flow_depth += 1;
        }
        let r = self.stmt_impl(s, out);
        if flow {
            self.flow_depth -= 1;
        }
        r?;
        if matches!(s.kind, StmtKind::Return(_)) && self.current_fn.as_ref().is_some_and(|f| f.borrow().name == "main") {
            self.main_returned = true;
        }
        Ok(())
    }

    /// beginInvocationInterlockARB / endInvocationInterlockARB (ARB_fragment_shader_interlock): only in main(), outside
    /// flow control and before any return; each called once, begin first.
    pub fn interlock_call(&mut self, name: &str, line: i64) -> Result<()> {
        let ext = if name.ends_with("ARB") {
            "GL_ARB_fragment_shader_interlock"
        } else if name.ends_with("NV") {
            "GL_NV_fragment_shader_interlock"
        } else {
            "GL_INTEL_fragment_shader_ordering"
        };
        if self.stage != ShaderStage::Fragment || !self.extension_enabled(ext) {
            return self.fail(line, format!("{name}() requires #extension {ext} in a fragment shader"));
        }
        self.interlock_used = true;
        if ext == "GL_INTEL_fragment_shader_ordering" {
            return Ok(());
        }
        if !self.current_fn.as_ref().is_some_and(|f| f.borrow().name == "main") {
            return self.fail(line, format!("{name}() can only be called from main()"));
        }
        if self.flow_depth > 0 {
            return self.fail(line, format!("{name}() cannot be called within flow control"));
        }
        if self.main_returned {
            return self.fail(line, format!("{name}() cannot be called after a return"));
        }
        if name.starts_with("begin") {
            if self.interlock_begin != 0 {
                return self.fail(line, format!("{name}() can only be called once"));
            }
            self.interlock_begin = if line != 0 { line } else { 1 };
        } else {
            if self.interlock_end != 0 {
                return self.fail(line, format!("{name}() can only be called once"));
            }
            if self.interlock_begin == 0 {
                return self.fail(line, format!("{name}() is called before the matching begin"));
            }
            self.interlock_end = if line != 0 { line } else { 1 };
        }
        Ok(())
    }

    /// Tessellation control barrier() only in main(), outside flow control and before any return (GLSL 4.60 section 8.16).
    pub fn check_barrier_placement(&mut self, line: i64) -> Result<()> {
        if self.stage != ShaderStage::TessControl {
            return Ok(());
        }
        if !self.current_fn.as_ref().is_some_and(|f| f.borrow().name == "main") {
            return self.fail(line, "barrier() can only be called from main() in a tessellation control shader");
        }
        if self.flow_depth > 0 {
            return self.fail(line, "barrier() cannot be called within flow control in a tessellation control shader");
        }
        if self.main_returned {
            return self.fail(line, "barrier() cannot be called after a return in a tessellation control shader");
        }
        Ok(())
    }

    pub(crate) fn stmt_impl(&mut self, s: &Stmt, out: &mut Vec<String>) -> Result<()> {
        if let StmtKind::Expr(e) = &s.kind {
            if self.dyn_block_stmt(s, &[Some(e)], out)? {
                return Ok(());
            }
        }
        if let StmtKind::Decl(decl) = &s.kind {
            if decl.declarators.iter().any(|d| d.init.as_ref().is_some_and(|i| self.find_dyn_block_index(Some(i)).is_some()))
                && decl.quals.storage.is_none()
            {
                // Declare first, then assign through the switch expansion.
                for d in &decl.declarators {
                    let d1 = Declarator { init: None, ..d.clone() };
                    let s1 = Stmt { line: s.line, kind: StmtKind::Decl(VarDecl { declarators: vec![d1], ..decl.clone() }) };
                    self.stmt(&s1, out)?;
                    if let Some(init) = &d.init {
                        let target = Expr::new(d.line, ExprKind::Ident(d.name.clone()));
                        let assign = Expr::new(
                            d.line,
                            ExprKind::Assign { op: "=".to_string(), target: Box::new(target), value: Box::new(init.clone()) },
                        );
                        let s2 = Stmt { line: d.line, kind: StmtKind::Expr(assign) };
                        self.stmt(&s2, out)?;
                    }
                }
                return Ok(());
            }
        }
        if let StmtKind::Return(Some(re)) = &s.kind {
            if self.current_fn.is_some() && self.find_dyn_block_index(Some(re)).is_some() {
                let t = self.fresh("rv");
                let ret = self.current_fn.as_ref().unwrap().borrow().ret.clone();
                out.push(format!("var {t}: {};", self.wgsl_type(&ret)?));
                let mut pre: Vec<String> = Vec::new();
                self.dyn_block_stmt(s, &[Some(re)], &mut pre)?;
                // Each case returns directly (the switch covers every element; out-of-range falls through).
                out.extend(pre);
                out.push(format!("return {t};"));
                return Ok(());
            }
        }
        match &s.kind {
            StmtKind::Block(b) => {
                // `precise x;` in a function re-qualifies a variable of the function, not a global (GLSL 4.60 section 4.7.1).
                if b.precise.is_some() {
                    self.gs5_feature("'precise'", s.line, &[])?;
                }
                for n in b.precise.iter().flatten() {
                    if !self.scopes.iter().skip(1).any(|sc| sc.syms.contains_key(n)) {
                        return self.fail(s.line, format!("'precise {n}': not a variable declared in this function"));
                    }
                }
                self.push_scope();
                let mut inner: Vec<String> = Vec::new();
                for x in &b.stmts {
                    self.stmt(x, &mut inner)?;
                }
                self.pop_scope();
                out.push("{".to_string());
                out.extend(inner.iter().map(|l| indent(l)));
                out.push("}".to_string());
                Ok(())
            }
            StmtKind::Empty { precision } => {
                if let Some(p) = precision {
                    self.precision_decl(p)?;
                }
                Ok(())
            }
            StmtKind::Decl(d) => {
                if self.hoisted_decls.contains(&(d as *const VarDecl as usize)) {
                    return self.hoisted_decl_init(d, out);
                }
                self.local_decl(d, out)
            }
            StmtKind::Expr(e) => {
                let mut pre: Vec<String> = Vec::new();
                self.expr_statement(e, &mut pre)?;
                out.extend(pre);
                Ok(())
            }
            StmtKind::If { cond, then, else_ } => {
                let mut pre: Vec<String> = Vec::new();
                // A constant condition: only the branch taken is emitted. The other is still checked, but the functions it
                // calls are not required to exist (glsl-const-folding-01: undefined functions in dead branches link).
                let cev = self.expr(cond, &mut pre, false)?;
                let cv = self.value(&cev)?;
                if let (Some(c), true) = (&cv.const_val, type_equals(&cv.ty, &BOOL)) {
                    let take = truthy(c.v.first());
                    let t = self.const_branch(Some(&**then), take)?;
                    let e = self.const_branch(else_.as_deref(), !take)?;
                    out.extend(pre);
                    out.push("{".to_string());
                    out.extend(if take { t } else { e }.iter().map(|l| indent(l)));
                    out.push("}".to_string());
                    return Ok(());
                }
                let mut c = cv.code.clone();
                if !type_equals(&cv.ty, &BOOL) {
                    return self.fail(cond.line, format!("boolean expression expected, got {}", type_name(&cv.ty)));
                }
                if self.needs_uniform_branch(s) {
                    c = self.uniform_cond(&c, &mut pre);
                }
                out.extend(pre);
                let then_lines = self.sub_stmt(then)?;
                let sel = if else_.is_none() { self.bool_assignment(then, &then_lines, &c) } else { None };
                if let Some(sel) = sel.filter(|x| !x.is_empty()) {
                    out.push(sel);
                    return Ok(());
                }
                out.push(format!("if ({c}) {{"));
                out.extend(then_lines.iter().map(|l| indent(l)));
                let mut els: Option<&Stmt> = else_.as_deref();
                while let Some(el) = els {
                    if let StmtKind::If { cond: c2e, then: then2, else_: else2 } = &el.kind {
                        let mut pre2: Vec<String> = Vec::new();
                        let c2 = self.cond_expr(c2e, &mut pre2)?;
                        if self.needs_uniform_branch(el) {
                            pre2.push(String::new());
                        }
                        if !pre2.is_empty() {
                            let inner = self.sub_stmt(el)?;
                            out.push("} else {".to_string());
                            out.extend(inner.iter().map(|l| indent(l)));
                            break;
                        }
                        out.push(format!("}} else if ({c2}) {{"));
                        let lines = self.sub_stmt(then2)?;
                        out.extend(lines.iter().map(|l| indent(l)));
                        els = else2.as_deref();
                    } else {
                        out.push("} else {".to_string());
                        let lines = self.sub_stmt(el)?;
                        out.extend(lines.iter().map(|l| indent(l)));
                        break;
                    }
                }
                out.push("}".to_string());
                Ok(())
            }
            StmtKind::For { .. } => self.for_stmt(s, out),
            StmtKind::While { cond, body } => {
                self.push_scope();
                let mut pre: Vec<String> = Vec::new();
                let mut cond_s = self.loop_cond(cond, &mut pre)?;
                let barrier_loop = self.barrier_stage() && self.reaches_barrier(Some(Node::Stmt(body)));
                if barrier_loop {
                    cond_s = self.uniform_cond(&cond_s, &mut pre);
                }
                self.loop_stack.push(LoopCtx { kind: LoopKind::Loop });
                if barrier_loop {
                    self.barrier_depth += 1;
                }
                let body_lines = self.loop_body(body)?;
                if barrier_loop {
                    self.barrier_depth -= 1;
                }
                self.loop_stack.pop();
                self.pop_scope();
                if pre.is_empty() {
                    out.push(format!("while ({cond_s}) {{"));
                    out.extend(body_lines.iter().map(|l| indent(l)));
                    out.push("}".to_string());
                } else {
                    out.push("loop {".to_string());
                    out.extend(pre.iter().map(|l| indent(l)));
                    out.push(indent(&format!("if (!({cond_s})) {{ break; }}")));
                    out.extend(body_lines.iter().map(|l| indent(l)));
                    out.push("}".to_string());
                }
                Ok(())
            }
            StmtKind::DoWhile { body, cond } => {
                let barrier_loop = self.barrier_stage() && self.reaches_barrier(Some(Node::Stmt(body)));
                self.loop_stack.push(LoopCtx { kind: LoopKind::Loop });
                if barrier_loop {
                    self.barrier_depth += 1;
                }
                let mut body_lines = self.sub_stmt(body)?;
                let guards = self.loop_guards();
                if let Some(err) = self.deferred_error.take() {
                    return Err(err);
                }
                body_lines.splice(0..0, guards);
                if barrier_loop {
                    self.barrier_depth -= 1;
                }
                self.loop_stack.pop();
                let mut pre: Vec<String> = Vec::new();
                let mut c = self.cond_expr(cond, &mut pre)?;
                if barrier_loop {
                    c = self.uniform_cond(&c, &mut pre);
                }
                // The body in a block of its own: the test (in `continuing`) must not see the body's declarations
                // (GLSL 4.60 section 6.3: the body's scope ends before the while test).
                out.push("loop {".to_string());
                out.push("  {".to_string());
                out.extend(body_lines.iter().map(|l| indent(&indent(l))));
                out.push("  }".to_string());
                out.push("  continuing {".to_string());
                out.extend(pre.iter().map(|l| indent(&indent(l))));
                out.push(format!("    break if !({c});"));
                out.push("  }".to_string());
                out.push("}".to_string());
                Ok(())
            }
            StmtKind::Switch { .. } => self.switch_stmt(s, out),
            StmtKind::Case(_) => self.fail(s.line, "'case' outside of a switch"),
            StmtKind::Break => {
                if self.loop_stack.is_empty() {
                    return self.fail(s.line, "'break' outside of a loop or switch");
                }
                out.push("break;".to_string());
                Ok(())
            }
            StmtKind::Continue => {
                if !self.loop_stack.iter().any(|l| l.kind == LoopKind::Loop) {
                    return self.fail(s.line, "'continue' outside of a loop");
                }
                out.push("continue;".to_string());
                Ok(())
            }
            StmtKind::Discard => {
                if self.stage != ShaderStage::Fragment {
                    return self.fail(s.line, "'discard' is only allowed in fragment shaders");
                }
                let g = self.discard_guard_emit();
                if let Some(err) = self.deferred_error.take() {
                    return Err(err);
                }
                if g.is_some_and(|g| !g.is_empty()) {
                    out.push("_wdisc = true;".to_string());
                }
                out.push("discard;".to_string());
                Ok(())
            }
            StmtKind::Return(re) => {
                let Some(func) = self.current_fn.clone() else {
                    return Err(CompileError::internal("Cannot read properties of null (reading 'ret')"));
                };
                let fret = func.borrow().ret.clone();
                let Some(re) = re else {
                    if !matches!(fret, GType::Void) {
                        return self.fail(s.line, "non-void function must return a value");
                    }
                    out.push("return;".to_string());
                    return Ok(());
                };
                if matches!(fret, GType::Void) {
                    return self.fail(s.line, "void function cannot return a value");
                }
                let mut pre: Vec<String> = Vec::new();
                let rv = self.expr(re, &mut pre, false)?;
                // Implicit conversion of a return value: GLSL 4.20 / ARB_shading_language_420pack.
                if self.es_version == 0
                    && self.version < 420
                    && !self.extension_enabled("GL_ARB_shading_language_420pack")
                    && !type_equals(&rv.ty, &fret)
                {
                    return self.fail(
                        s.line,
                        format!("cannot return '{}' from a function returning '{}'", type_name(&rv.ty), type_name(&fret)),
                    );
                }
                let v = self.coerce(&rv, &fret, s.line)?;
                out.extend(pre);
                out.push(format!("return {};", v.code));
                Ok(())
            }
        }
    }

    /// One branch of an `if` with a constant condition (the `branch` closure of `stmtImpl`).
    fn const_branch(&mut self, st: Option<&Stmt>, live: bool) -> Result<Vec<String>> {
        let Some(st) = st else { return Ok(Vec::new()) };
        let before: IndexSet<PtrKey<super::symbols::FuncOverload>> = self.called_overloads.clone();
        let lines = self.sub_stmt(st)?;
        if !live {
            let now: Vec<PtrKey<super::symbols::FuncOverload>> = self.called_overloads.iter().cloned().collect();
            for o in now {
                if !before.contains(&o) {
                    self.called_overloads.shift_remove(&o);
                }
            }
        }
        Ok(lines)
    }

    /// Body of a for / while loop: it does not introduce a new scope for names (GLSL 4.60 / ESSL 3.00 section 6.3),
    /// so it shares the scope of the loop's init / condition declarations (the caller pushed it).
    pub(crate) fn loop_body(&mut self, s: &Stmt) -> Result<Vec<String>> {
        let mut lines: Vec<String> = Vec::new();
        let guards = self.loop_guards();
        if let Some(err) = self.deferred_error.take() {
            return Err(err);
        }
        lines.extend(guards);
        if let StmtKind::Block(b) = &s.kind {
            for x in &b.stmts {
                self.stmt(x, &mut lines)?;
            }
        } else {
            self.stmt(s, &mut lines)?;
        }
        Ok(lines)
    }

    /// Statements starting every loop body of a fragment shader (see discardGuard, helperGuard). An error of
    /// `helper_guard` is left in `deferred_error` (the caller takes it).
    pub(crate) fn loop_guards(&mut self) -> Vec<String> {
        let mut r = Vec::new();
        if let Some(g) = self.discard_guard_emit() {
            r.push(g);
        }
        if let Some(g) = self.helper_guard() {
            r.push(g);
        }
        r
    }

    /// Atomic operations of helper invocations do nothing and return undefined values (SPIR-V): a loop that ends once
    /// an atomic returns the expected value (piglit arb_shader_image_load_store atomicity: imageAtomicMin / Max /
    /// CompSwap retry loops) may never end in a helper invocation and hang the GPU. Helper invocations of fragment
    /// shaders using atomics leave loops after a bounded number of iterations (their results only feed derivatives).
    pub(crate) fn helper_guard(&mut self) -> Option<String> {
        if self.stage != ShaderStage::Fragment || !self.uses_atomics() {
            return None;
        }
        let h = match self.builtin_variable("gl_HelperInvocation", -1) {
            Ok(Some(ev)) => ev.code,
            Ok(None) => {
                self.deferred_error = Some(CompileError::internal("Cannot read properties of null (reading 'code')"));
                return None;
            }
            Err(e) => {
                self.deferred_error = Some(e);
                return None;
            }
        };
        if !self.globals.iter().any(|g| g == "var<private> _w_hl: u32;") {
            self.globals.push("var<private> _w_hl: u32;".to_string());
        }
        Some(format!("if ({h}) {{ _w_hl += 1u; if (_w_hl > 65536u) {{ break; }} }}"))
    }

    pub(crate) fn uses_atomics(&mut self) -> bool {
        if let Some(b) = self.atomics_used {
            return b;
        }
        let b = self.identifiers.iter().any(|n| n.starts_with("atomic") || n.starts_with("imageAtomic"));
        self.atomics_used = Some(b);
        b
    }

    /// WGSL's discard demotes the invocation to a helper that keeps running; GLSL's terminates it. A loop whose exit
    /// depends on values the discard skipped (piglit glsl-1.30 fs-discard-exit-2: `i += 0` after discarding) would never
    /// end and hang the GPU: loops of a discarding fragment shader leave the function once the invocation discarded.
    ///
    /// (The TS also declares the `_wdisc` global here; this `&self` version only computes the guard, the callers in
    /// this file use `discard_guard_emit`.)
    pub(crate) fn discard_guard(&self) -> Option<String> {
        if self.stage != ShaderStage::Fragment || !self.has_discard {
            return None;
        }
        let f = self.current_fn.as_ref()?;
        let r = f.borrow().ret.clone();
        let ret = if matches!(r, GType::Void) {
            String::new()
        } else {
            match self.wgsl_type(&r) {
                Ok(t) => format!(" {t}()"),
                Err(_) => return None,
            }
        };
        Some(format!("if (_wdisc) {{ return{ret}; }}"))
    }

    /// `discard_guard` with its side effect (the `_wdisc` global is declared).
    fn discard_guard_emit(&mut self) -> Option<String> {
        if self.stage != ShaderStage::Fragment || !self.has_discard || self.current_fn.is_none() {
            return None;
        }
        if !self.globals.iter().any(|g| g == "var<private> _wdisc: bool;") {
            self.globals.push("var<private> _wdisc: bool;".to_string());
        }
        let r = self.current_fn.as_ref().unwrap().borrow().ret.clone();
        let ret = if matches!(r, GType::Void) {
            String::new()
        } else {
            match self.wgsl_type(&r) {
                Ok(t) => format!(" {t}()"),
                Err(e) => {
                    self.deferred_error = Some(e);
                    return None;
                }
            }
        };
        Some(format!("if (_wdisc) {{ return{ret}; }}"))
    }

    pub(crate) fn barrier_stage(&self) -> bool {
        self.stage == ShaderStage::Compute || self.stage == ShaderStage::TessControl
    }

    /// Whether an AST subtree calls barrier(), directly or through user functions.
    pub(crate) fn reaches_barrier(&mut self, n: Option<Node<'_>>) -> bool {
        if !self.barrier_stage() {
            return false;
        }
        if self.barrier_fns.is_none() {
            let mut fns: IndexSet<String> = IndexSet::new();
            let unit = self.unit.clone();
            let decls: Vec<&std::rc::Rc<FunctionDecl>> = unit
                .as_ref()
                .map(|u| {
                    u.decls
                        .iter()
                        .filter_map(|d| match d {
                            ExternalDecl::Function(f) if f.body.is_some() => Some(f),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            loop {
                let mut changed = false;
                for d in &decls {
                    if !fns.contains(&d.name) {
                        let body = d.body.as_ref().unwrap();
                        let found = find_node(Node::Block(body), &|x| {
                            x.kind() == "Call" && (x.name() == Some("barrier") || fns.contains(x.name().unwrap_or("")))
                        });
                        if found {
                            fns.insert(d.name.clone());
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            self.barrier_fns = Some(fns);
        }
        let fns = self.barrier_fns.as_ref().unwrap();
        match n {
            None => false,
            Some(n) => find_node(n, &|x| x.kind() == "Call" && (x.name() == Some("barrier") || fns.contains(x.name().unwrap_or("")))),
        }
    }

    /// `if (c) x = false;` / `if (c) x = true;` with a bool variable x of this invocation: `x = x & !(c);` /
    /// `x = x | (c);`. Shaders checking many values (`if (u.a != 1) pass = false;` a thousand times, Piglit's generated
    /// UBO tests) otherwise take NVIDIA's compiler time quadratic in the number of checks (25 s for 1045 branches, also
    /// with select(); 0.2 s with the logical operators).
    pub(crate) fn bool_assignment(&mut self, then: &Stmt, then_lines: &[String], cond: &str) -> Option<String> {
        let st: &Stmt = match &then.kind {
            StmtKind::Block(b) if b.stmts.len() == 1 => &b.stmts[0],
            _ => then,
        };
        let StmtKind::Expr(ex) = &st.kind else { return None };
        let ExprKind::Assign { op, target, value } = &ex.kind else { return None };
        if op != "=" {
            return None;
        }
        let ExprKind::Ident(tname) = &target.kind else { return None };
        let ExprKind::BoolLit(bv) = &value.kind else { return None };
        // Only variables of this invocation (a workgroup variable written by every invocation would race).
        let Some(Sym::Var(sym)) = self.lookup(tname) else { return None };
        let (storage, ty, code) = {
            let s = sym.borrow();
            (s.storage, s.ty.clone(), s.code.clone())
        };
        if (storage != Storage::Local && storage != Storage::Private) || !type_equals(&ty, &BOOL) {
            return None;
        }
        let lines: Vec<&String> = then_lines.iter().filter(|l| l.trim() != "{" && l.trim() != "}").collect();
        if lines.len() != 1 || lines[0].trim() != format!("{code} = {bv};") {
            return None;
        }
        Some(if *bv { format!("{code} = {code} | ({cond});") } else { format!("{code} = {code} & !({cond});") })
    }

    pub(crate) fn needs_uniform_branch(&mut self, s: &Stmt) -> bool {
        let StmtKind::If { then, else_, .. } = &s.kind else { return false };
        if !self.barrier_stage() {
            return false;
        }
        if self.reaches_barrier(Some(Node::Stmt(then))) || self.reaches_barrier(else_.as_deref().map(Node::Stmt)) {
            return true;
        }
        let pred = |x: &Node| matches!(x.kind(), "Break" | "Continue" | "Return");
        self.barrier_depth > 0
            && (find_node(Node::Stmt(then), &pred) || else_.as_deref().is_some_and(|e| find_node(Node::Stmt(e), &pred)))
    }

    pub(crate) fn uniform_cond(&mut self, c: &str, pre: &mut Vec<String>) -> String {
        let word = self.uniform_word(&format!("select(0u, 1u, {c})"), pre);
        format!("({word} != 0u)")
    }

    /// The `u32` expression `w`, as the one load that WGSL's analysis takes for the same in every invocation of the workgroup
    /// (the stored value is the one every invocation has, or a barrier is waiting for it in vain).
    pub(crate) fn uniform_word(&mut self, w: &str, pre: &mut Vec<String>) -> String {
        if !self.globals.iter().any(|g| g == "var<workgroup> _w_uc: u32;") {
            self.globals.push("var<workgroup> _w_uc: u32;".to_string());
        }
        pre.push(format!("_w_uc = {w};"));
        "workgroupUniformLoad(&_w_uc)".to_string()
    }

    /// Statements of an if/loop body as a list of lines (braces added by the caller).
    pub(crate) fn sub_stmt(&mut self, s: &Stmt) -> Result<Vec<String>> {
        let mut lines: Vec<String> = Vec::new();
        if let StmtKind::Block(b) = &s.kind {
            self.push_scope();
            for x in &b.stmts {
                self.stmt(x, &mut lines)?;
            }
            self.pop_scope();
        } else {
            self.push_scope();
            self.stmt(s, &mut lines)?;
            self.pop_scope();
        }
        Ok(lines)
    }

    pub(crate) fn cond_expr(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<String> {
        let ev = self.expr(e, pre, false)?;
        let v = self.value(&ev)?;
        if !type_equals(&v.ty, &BOOL) {
            return self.fail(e.line, format!("boolean expression expected, got {}", type_name(&v.ty)));
        }
        Ok(v.code)
    }

    pub(crate) fn loop_cond(&mut self, c: &Cond, pre: &mut Vec<String>) -> Result<String> {
        if let Cond::Decl(c) = c {
            let t = self.resolve_type(&c.ty, &[], None)?;
            let iv = self.expr(&c.init, pre, false)?;
            let v = self.coerce(&iv, &t, c.line)?;
            let name = self.names.borrow_mut().ident(&c.name);
            pre.push(format!("let {name} = {};", v.code));
            let mut sym = VarSym::new(c.name.clone(), t.clone(), Storage::Local, name.clone());
            sym.readonly = true;
            self.declare(&c.name, Sym::Var(sym.into_ref()), c.line)?;
            if !type_equals(&t, &BOOL) {
                return self.fail(c.line, "condition must be bool");
            }
            return Ok(name);
        }
        let Cond::Expr(e) = c else { unreachable!() };
        self.cond_expr(e, pre)
    }

    pub(crate) fn for_stmt(&mut self, s: &Stmt, out: &mut Vec<String>) -> Result<()> {
        let StmtKind::For { init, cond: scond, update, body } = &s.kind else {
            return Err(CompileError::internal("forStmt: not a for statement"));
        };
        self.push_scope();
        let mut init_lines: Vec<String> = Vec::new();
        if let Some(i) = init {
            self.stmt(i, &mut init_lines)?;
        }
        let mut cond_pre: Vec<String> = Vec::new();
        let mut cond: Option<String> = match scond {
            Some(c) => Some(self.loop_cond(c, &mut cond_pre)?),
            None => None,
        };
        let barrier_loop = self.barrier_stage() && self.reaches_barrier(Some(Node::Stmt(body)));
        if barrier_loop && cond.as_ref().is_some_and(|c| !c.is_empty()) {
            let c = cond.take().unwrap();
            cond = Some(self.uniform_cond(&c, &mut cond_pre));
        }
        if barrier_loop {
            self.barrier_depth += 1;
        }
        let mut upd_pre: Vec<String> = Vec::new();
        if let Some(u) = update {
            self.expr_statement(u, &mut upd_pre)?;
        }
        self.loop_stack.push(LoopCtx { kind: LoopKind::Loop });
        let body_lines = self.loop_body(body)?;
        if barrier_loop {
            self.barrier_depth -= 1;
        }
        self.loop_stack.pop();
        self.pop_scope();
        let simple_init = init_lines.is_empty()
            || (init_lines.len() == 1 && !init_lines[0].contains('\n') && (init_lines[0].starts_with("var ") || init_lines[0].starts_with("let ")));
        let upd0 = upd_pre.first().map(|s| s.as_str()).unwrap_or("");
        let simple_upd = upd_pre.len() <= 1 && !upd0.contains('{') && !upd0.contains('\n');
        if simple_init && cond_pre.is_empty() && simple_upd {
            let init_s = match init_lines.first() {
                Some(l) if !l.is_empty() => l.strip_suffix(';').unwrap_or(l).to_string(),
                _ => String::new(),
            };
            let upd_s = match upd_pre.first() {
                Some(l) if !l.is_empty() => l.strip_suffix(';').unwrap_or(l).to_string(),
                _ => String::new(),
            };
            out.push(format!("for ({init_s}; {}; {upd_s}) {{", cond.clone().unwrap_or_default()));
            out.extend(body_lines.iter().map(|l| indent(l)));
            out.push("}".to_string());
            return Ok(());
        }
        let mut lp: Vec<String> = Vec::new();
        lp.extend(cond_pre);
        if let Some(c) = cond.as_ref().filter(|c| !c.is_empty()) {
            lp.push(format!("if (!({c})) {{ break; }}"));
        }
        lp.extend(body_lines);
        let mut lines: Vec<String> = vec!["loop {".to_string()];
        lines.extend(lp.iter().map(|l| indent(l)));
        if !upd_pre.is_empty() {
            lines.push("  continuing {".to_string());
            lines.extend(upd_pre.iter().map(|l| indent(&indent(l))));
            lines.push("  }".to_string());
        }
        lines.push("}".to_string());
        if !init_lines.is_empty() {
            out.push("{".to_string());
            out.extend(init_lines.iter().map(|l| indent(l)));
            out.extend(lines.iter().map(|l| indent(l)));
            out.push("}".to_string());
        } else {
            out.extend(lines);
        }
        Ok(())
    }

}

