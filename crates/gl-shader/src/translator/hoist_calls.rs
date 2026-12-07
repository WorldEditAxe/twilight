//! Hoisting of texture-reading function calls out of non-uniform control flow (a GLSL -> GLSL rewrite of the AST before
//! the translation, enabled by [`TranslateFeatures::hoist_texture_calls`](super::stage_types::TranslateFeatures)).
//!
//! Some drivers mis-compile shaders that read a texture inside a user function called in a non-uniform branch and read a
//! texture again after the branches rejoin (the NVIDIA Vulkan driver loses the device on them). This pass evaluates such
//! calls before the outermost `if` they are in, unconditionally, into temporaries that the branches then use:
//!
//! ```glsl
//! if (d < s0) { a = shadow(p0); if (d > b0) a = mix(a, shadow(p1), t); } else if (d < s1) a = shadow(p1);
//! // becomes
//! { float _whoist0 = shadow(p0); float _whoist1 = shadow(p1);
//!   if (d < s0) { a = _whoist0; if (d > b0) a = mix(a, _whoist1, t); } else if (d < s1) a = _whoist1; }
//! ```
//!
//! It keeps the GLSL semantics because only calls that cannot be told apart from their hoisted evaluation move:
//!   - the called function (every overload of the name, and everything it calls) has a body, no `out` / `inout`
//!     parameters, stores to nothing but its own locals, has no `discard`, no barriers, atomics, image or subgroup
//!     operations, no clock reads, and only loops that terminate (`for` loops counting from a literal to a literal),
//!     and returns a non-array value;
//!   - the arguments have no side effects (no assignments, `++` / `--`, impure calls);
//!   - nothing the call reads (the identifiers of the arguments, and every identifier the function reaches) is written
//!     or declared anywhere in the `if` statement, and the statement has no store of unknown target (barrier, ...);
//!   - calls inside loops or switches of the statement stay where they are.
//! Implicit-derivative lookups in non-uniform control flow are undefined in GL, so evaluating them in uniform control
//! flow is allowed; WebGPU's out-of-bounds reads are defined. A hoisted call that never ran before costs time only.
//! Conditions made of uniforms and constants only are uniform control flow, which is left alone.
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexSet;

use crate::ast::{Block, Cond, Declarator, Expr, ExprKind, ExternalDecl, FunctionDecl, Qualifiers, StorageQualifier, Stmt, StmtKind, TranslationUnit, TypeSpec, VarDecl};
use crate::builtins::signatures::is_builtin_function;
use crate::subgroup::is_subgroup_function;

use super::ast_walk::{expr_key, map_expr, walk_expr};

/// Marker in a write set: a store whose target is not known (or an ordering point such as a barrier).
const UNKNOWN: &str = "*";

/// What one function name (all its overloads) does.
#[derive(Clone, Default)]
struct NameInfo {
    /// Every overload qualifies for hoisting (see the module comment).
    pure: bool,
    /// Some overload reads a texture (directly or through calls).
    reads_tex: bool,
    /// Some overload has an `out` / `inout` parameter.
    out_params: bool,
    /// The return type shared by all overloads (None: void, an array, or differing types).
    ret: Option<TypeSpec>,
    /// Every identifier the overloads (and their callees) mention.
    refs: HashSet<String>,
    /// Identifiers outside the functions they store to (UNKNOWN for unknown targets).
    global_writes: HashSet<String>,
}

fn is_texture_builtin(name: &str) -> bool {
    !name.contains("Sparse") && (name.starts_with("texture") || name.starts_with("texel") || name.starts_with("shadow"))
}

/// Builtins with an `out` parameter (the arguments after the first are stored to).
fn has_out_args(name: &str) -> bool {
    matches!(name, "modf" | "frexp" | "uaddCarry" | "usubBorrow" | "umulExtended" | "imulExtended") || name.contains("Sparse")
}

/// Builtins with effects on memory or whose result depends on the set of active invocations: never hoisted, and an
/// `if` statement that contains one of the second kind hoists nothing.
fn effect_builtin(name: &str) -> Option<bool> {
    // Some(true): stores to the root of the first argument; Some(false): unknown effect / ordering point.
    if name.starts_with("atomic") || name.starts_with("image") {
        return Some(true);
    }
    const PREFIXES: [&str; 12] =
        ["barrier", "memoryBarrier", "groupMemoryBarrier", "Emit", "End", "clock", "begin", "end", "demote", "terminate", "ballot", "readFirstInvocation"];
    if PREFIXES.iter().any(|p| name.starts_with(p))
        || name.contains("Invocation")
        || name.contains("Mesh")
        || name.contains("Ray")
        || name.contains("Intersection")
        || name.contains("Callable")
        || name.starts_with("subgroup")
        || is_subgroup_function(name)
        || name == "writePackedPrimitiveIndices4x8NV"
    {
        return Some(false);
    }
    None
}

/// The variable an l-value stores to.
fn root(mut e: &Expr) -> Option<&str> {
    loop {
        match &e.kind {
            ExprKind::Index { base, .. } | ExprKind::Member { base, .. } => e = base,
            ExprKind::Ident(n) => return Some(n),
            _ => return None,
        }
    }
}

struct Ctx {
    defs: HashMap<String, Vec<Rc<FunctionDecl>>>,
    /// Functions declared (prototype) without a body anywhere.
    bodiless: HashSet<String>,
    /// Global uniforms and constants (and the members of uniform blocks without an instance name).
    uniforms: HashSet<String>,
    infos: RefCell<HashMap<String, Option<NameInfo>>>,
}

impl Ctx {
    fn new(units: &[Rc<TranslationUnit>]) -> Ctx {
        let mut defs: HashMap<String, Vec<Rc<FunctionDecl>>> = HashMap::new();
        let mut protos = HashSet::new();
        let mut uniforms = HashSet::new();
        for u in units {
            for d in &u.decls {
                match d {
                    ExternalDecl::Function(f) => {
                        if f.body.is_some() {
                            defs.entry(f.name.clone()).or_default().push(f.clone());
                        } else {
                            protos.insert(f.name.clone());
                        }
                    }
                    ExternalDecl::Var(v) if matches!(v.quals.storage, Some(StorageQualifier::Uniform | StorageQualifier::Const)) => {
                        uniforms.extend(v.declarators.iter().map(|d| d.name.clone()));
                    }
                    ExternalDecl::Block(b) if b.quals.storage == Some(StorageQualifier::Uniform) => match &b.instance_name {
                        Some(n) => {
                            uniforms.insert(n.clone());
                        }
                        None => uniforms.extend(b.members.iter().flat_map(|m| m.declarators.iter().map(|d| d.name.clone()))),
                    },
                    _ => {}
                }
            }
        }
        let bodiless = protos.into_iter().filter(|n| !defs.contains_key(n)).collect();
        Ctx { defs, bodiless, uniforms, infos: RefCell::new(HashMap::new()) }
    }

    /// The summary of a user function name; None while it is being computed (recursion) or when it is not a user function.
    fn info(&self, name: &str) -> Option<NameInfo> {
        if let Some(i) = self.infos.borrow().get(name) {
            return i.clone();
        }
        let defs = self.defs.get(name)?.clone();
        self.infos.borrow_mut().insert(name.to_string(), None);
        let mut info = NameInfo { pure: !self.bodiless.contains(name), ..Default::default() };
        let mut ret_key: Option<String> = None;
        for (i, f) in defs.iter().enumerate() {
            let rt = &f.return_type;
            let key = format!("{}:{}:{}", rt.name, rt.array_dims.len(), rt.struct_def.is_some());
            if i == 0 {
                ret_key = Some(key.clone());
                if rt.name != "void" && rt.array_dims.is_empty() && rt.struct_def.is_none() {
                    info.ret = Some(rt.clone());
                }
            } else if ret_key.as_deref() != Some(key.as_str()) {
                info.ret = None;
            }
            let mut w = Walk::new(self);
            let mut params = HashSet::new();
            for p in &f.params {
                if matches!(p.quals.storage, Some(StorageQualifier::Out | StorageQualifier::Inout)) {
                    info.out_params = true;
                    info.pure = false;
                }
                if !p.array_dims.is_empty() || !p.ty.array_dims.is_empty() {
                    // Array parameters are copied in; fine, but keep the analysis simple.
                }
                if let Some(n) = &p.name {
                    params.insert(n.clone());
                }
            }
            w.scopes.push(params);
            if let Some(b) = &f.body {
                w.block(b);
            }
            if w.unsafe_ || !w.nonlocal_writes.is_empty() {
                info.pure = false;
            }
            info.reads_tex |= w.reads_tex;
            info.refs.extend(w.refs);
            info.global_writes.extend(w.nonlocal_writes);
        }
        if info.ret.is_none() {
            info.pure = false;
        }
        self.infos.borrow_mut().insert(name.to_string(), Some(info.clone()));
        Some(info)
    }

    /// Whether an `if` condition is uniform control flow: only uniforms, constants and literals, no calls.
    fn uniform_cond(&self, e: &Expr) -> bool {
        let mut ok = true;
        walk_expr(Some(e), &mut |x| match &x.kind {
            ExprKind::Ident(n) if !self.uniforms.contains(n) => ok = false,
            ExprKind::Call { ctor: None, .. } | ExprKind::Assign { .. } | ExprKind::Postfix { .. } => ok = false,
            ExprKind::Unary { op, .. } if op == "++" || op == "--" => ok = false,
            _ => {}
        });
        ok
    }
}

/// Effects and references of a statement or expression subtree.
struct Walk<'a> {
    ctx: &'a Ctx,
    scopes: Vec<HashSet<String>>,
    /// Every variable stored to (local or not).
    writes: HashSet<String>,
    /// Variables stored to that are not declared in the walked code (UNKNOWN for unknown targets).
    nonlocal_writes: HashSet<String>,
    refs: HashSet<String>,
    decls: HashSet<String>,
    /// Something that cannot be evaluated speculatively: discard, an unbounded loop, an effect builtin, an unknown or
    /// impure call.
    unsafe_: bool,
    reads_tex: bool,
}

impl<'a> Walk<'a> {
    fn new(ctx: &'a Ctx) -> Walk<'a> {
        Walk {
            ctx,
            scopes: vec![HashSet::new()],
            writes: HashSet::new(),
            nonlocal_writes: HashSet::new(),
            refs: HashSet::new(),
            decls: HashSet::new(),
            unsafe_: false,
            reads_tex: false,
        }
    }

    fn declare(&mut self, n: &str) {
        self.decls.insert(n.to_string());
        self.scopes.last_mut().expect("scope").insert(n.to_string());
    }

    fn write_name(&mut self, n: &str) {
        self.writes.insert(n.to_string());
        if !self.scopes.iter().any(|s| s.contains(n)) {
            self.nonlocal_writes.insert(n.to_string());
        }
    }

    fn write(&mut self, target: &Expr) {
        match root(target) {
            Some(n) => self.write_name(n),
            None => {
                self.writes.insert(UNKNOWN.into());
                self.nonlocal_writes.insert(UNKNOWN.into());
            }
        }
    }

    fn unknown(&mut self) {
        self.unsafe_ = true;
        self.writes.insert(UNKNOWN.into());
        self.nonlocal_writes.insert(UNKNOWN.into());
    }

    fn scoped(&mut self, f: impl FnOnce(&mut Self)) {
        self.scopes.push(HashSet::new());
        f(self);
        self.scopes.pop();
    }

    fn block(&mut self, b: &Block) {
        if b.scoped {
            self.scoped(|w| b.stmts.iter().for_each(|s| w.stmt(s)));
        } else {
            b.stmts.iter().for_each(|s| self.stmt(s));
        }
    }

    fn var_decl(&mut self, d: &VarDecl) {
        for x in &d.declarators {
            if let Some(e) = &x.init {
                self.expr(e);
            }
            for e in x.array_dims.iter().flatten() {
                self.expr(e);
            }
            self.declare(&x.name);
        }
    }

    fn cond(&mut self, c: &Cond) {
        match c {
            Cond::Expr(e) => self.expr(e),
            Cond::Decl(d) => {
                self.expr(&d.init);
                self.declare(&d.name);
            }
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        match &s.kind {
            StmtKind::Block(b) => self.block(b),
            StmtKind::Expr(e) => self.expr(e),
            StmtKind::Decl(d) => self.var_decl(d),
            StmtKind::If { cond, then, else_ } => {
                self.expr(cond);
                self.scoped(|w| w.stmt(then));
                if let Some(e) = else_ {
                    self.scoped(|w| w.stmt(e));
                }
            }
            StmtKind::For { init, cond, update, body } => {
                if !bounded_for(init.as_deref(), cond.as_ref(), update.as_ref(), body) {
                    self.unsafe_ = true;
                }
                self.scoped(|w| {
                    if let Some(i) = init {
                        w.stmt(i);
                    }
                    if let Some(c) = cond {
                        w.cond(c);
                    }
                    if let Some(u) = update {
                        w.expr(u);
                    }
                    w.scoped(|w| w.stmt(body));
                });
            }
            StmtKind::While { cond, body } => {
                self.unsafe_ = true;
                self.scoped(|w| {
                    w.cond(cond);
                    w.scoped(|w| w.stmt(body));
                });
            }
            StmtKind::DoWhile { body, cond } => {
                self.unsafe_ = true;
                self.scoped(|w| w.stmt(body));
                self.expr(cond);
            }
            StmtKind::Switch { expr, body } => {
                self.expr(expr);
                self.scoped(|w| body.iter().for_each(|s| w.stmt(s)));
            }
            StmtKind::Case(e) | StmtKind::Return(e) => {
                if let Some(e) = e {
                    self.expr(e);
                }
            }
            StmtKind::Discard => self.unsafe_ = true,
            StmtKind::Break | StmtKind::Continue | StmtKind::Empty { .. } => {}
        }
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Ident(n) => {
                self.refs.insert(n.clone());
            }
            ExprKind::IntLit { .. } | ExprKind::FloatLit { .. } | ExprKind::BoolLit(_) => {}
            ExprKind::Unary { op, operand } => {
                self.expr(operand);
                if op == "++" || op == "--" {
                    self.write(operand);
                }
            }
            ExprKind::Postfix { operand, .. } => {
                self.expr(operand);
                self.write(operand);
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr(left);
                self.expr(right);
            }
            ExprKind::Assign { target, value, .. } => {
                self.expr(target);
                self.expr(value);
                self.write(target);
            }
            ExprKind::Ternary { cond, then, else_ } => {
                self.expr(cond);
                self.expr(then);
                self.expr(else_);
            }
            ExprKind::Sequence(es) | ExprKind::InitList(es) => es.iter().for_each(|x| self.expr(x)),
            ExprKind::Length(b) => self.expr(b),
            ExprKind::Index { base, index } => {
                self.expr(base);
                self.expr(index);
            }
            ExprKind::Member { base, .. } => self.expr(base),
            ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => {
                args.iter().for_each(|x| self.expr(x));
                if let Some(t) = ctor {
                    for d in t.array_dims.iter().flatten() {
                        self.expr(d);
                    }
                    return;
                }
                if subroutine_index.is_some() || subroutine_indices.is_some() {
                    self.unknown();
                    return;
                }
                if let Some(info) = self.ctx.info(name) {
                    if !info.pure {
                        self.unsafe_ = true;
                    }
                    self.reads_tex |= info.reads_tex;
                    self.refs.extend(info.refs.iter().cloned());
                    for g in &info.global_writes {
                        self.write_name(g);
                    }
                    if info.out_params {
                        for a in args {
                            self.write(a);
                        }
                    }
                } else if self.ctx.defs.contains_key(name) || self.ctx.bodiless.contains(name) || !is_builtin_function(name) {
                    // Recursion (an error), a function without a body, or not a function at all.
                    self.unknown();
                } else if let Some(stores_first) = effect_builtin(name) {
                    self.unsafe_ = true;
                    match (stores_first, args.first()) {
                        (true, Some(a)) => self.write(a),
                        _ => self.unknown(),
                    }
                } else {
                    if is_texture_builtin(name) {
                        self.reads_tex = true;
                    }
                    if has_out_args(name) {
                        for a in args.iter().skip(1) {
                            self.write(a);
                        }
                    }
                }
            }
        }
    }
}

fn int_lit(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::IntLit { value, .. } => Some(*value),
        ExprKind::Unary { op, operand } if op == "-" => int_lit(operand).map(|v| -v),
        _ => None,
    }
}

/// `for (int i = A; i < B; i++)` (any comparison against a literal, a step of literal size towards it) whose body does not
/// store to `i`: a loop that terminates.
fn bounded_for(init: Option<&Stmt>, cond: Option<&Cond>, update: Option<&Expr>, body: &Stmt) -> bool {
    let (Some(init), Some(Cond::Expr(cond)), Some(update)) = (init, cond, update) else { return false };
    let var = match &init.kind {
        StmtKind::Decl(d) if d.declarators.len() == 1 && d.declarators[0].init.as_ref().and_then(int_lit).is_some() => d.declarators[0].name.clone(),
        _ => return false,
    };
    let ExprKind::Binary { op, left, right } = &cond.kind else { return false };
    let up = match (&left.kind, int_lit(right)) {
        (ExprKind::Ident(n), Some(_)) if *n == var => match op.as_str() {
            "<" | "<=" => true,
            ">" | ">=" => false,
            _ => return false,
        },
        _ => return false,
    };
    let step = match &update.kind {
        ExprKind::Postfix { op, operand } | ExprKind::Unary { op, operand } if matches!(&operand.kind, ExprKind::Ident(n) if *n == var) => match op.as_str() {
            "++" => 1,
            "--" => -1,
            _ => return false,
        },
        ExprKind::Assign { op, target, value } if matches!(&target.kind, ExprKind::Ident(n) if *n == var) => match (op.as_str(), int_lit(value)) {
            ("+=", Some(v)) => v,
            ("-=", Some(v)) => -v,
            _ => return false,
        },
        _ => return false,
    };
    if (up && step <= 0) || (!up && step >= 0) {
        return false;
    }
    let ctx = Ctx { defs: HashMap::new(), bodiless: HashSet::new(), uniforms: HashSet::new(), infos: RefCell::new(HashMap::new()) };
    let mut w = Walk::new(&ctx);
    // The writes of the body only (calls in it are judged by the enclosing walk).
    collect_writes(body, &mut w);
    !w.writes.contains(&var) && !w.writes.contains(UNKNOWN)
}

/// Syntactic stores of a statement tree (assignment targets, ++ / --, every argument of a call): for the loop-counter check.
fn collect_writes(s: &Stmt, w: &mut Walk) {
    let mut f = |e: Option<&Expr>| {
        walk_expr(e, &mut |x| match &x.kind {
            ExprKind::Assign { target, .. } | ExprKind::Postfix { operand: target, .. } => {
                w.writes.insert(root(target).unwrap_or(UNKNOWN).to_string());
            }
            ExprKind::Unary { op, operand } if op == "++" || op == "--" => {
                w.writes.insert(root(operand).unwrap_or(UNKNOWN).to_string());
            }
            ExprKind::Call { args, ctor: None, .. } => {
                for a in args {
                    if let Some(r) = root(a) {
                        w.writes.insert(r.to_string());
                    }
                }
            }
            _ => {}
        })
    };
    super::ast_walk::walk_stmt(Some(s), &mut f);
}

/// The rewrite of one compilation (all its units share the analysis).
struct Hoister<'a> {
    ctx: Ctx,
    idents: &'a IndexSet<String>,
    counter: usize,
    changed: bool,
}

/// Facts about the `if` statement calls are hoisted out of.
struct Site {
    writes: HashSet<String>,
    decls: HashSet<String>,
    temps: Vec<(String, Stmt)>,
    keys: HashMap<String, String>,
}

impl<'a> Hoister<'a> {
    fn fresh(&mut self) -> String {
        loop {
            let n = format!("_whoist{}", self.counter);
            self.counter += 1;
            if !self.idents.contains(&n) {
                return n;
            }
        }
    }

    /// Whether `e` (a call) can be evaluated before the `if` statement of `site`.
    fn candidate(&self, e: &Expr, site: &Site) -> Option<TypeSpec> {
        let ExprKind::Call { name, ctor: None, args, subroutine_index: None, subroutine_indices: None } = &e.kind else { return None };
        if is_builtin_function(name) || site.decls.contains(name) || site.writes.contains(UNKNOWN) {
            return None;
        }
        let info = self.ctx.info(name)?;
        if !info.pure || !info.reads_tex || !info.global_writes.is_empty() {
            return None;
        }
        if info.refs.iter().any(|r| site.writes.contains(r)) {
            return None;
        }
        let mut w = Walk::new(&self.ctx);
        args.iter().for_each(|a| w.expr(a));
        if w.unsafe_ || !w.writes.is_empty() {
            return None;
        }
        if w.refs.iter().any(|r| site.writes.contains(r) || site.decls.contains(r)) {
            return None;
        }
        info.ret
    }

    fn rewrite_expr(&mut self, e: &Expr, site: &mut Site) -> Expr {
        map_expr(e, &mut |x| {
            let ty = self.candidate(x, site)?;
            let key = expr_key(x);
            let name = match site.keys.get(&key) {
                Some(n) => n.clone(),
                None => {
                    let n = self.fresh();
                    let decl = VarDecl {
                        line: x.line,
                        quals: Qualifiers::default(),
                        ty,
                        declarators: vec![Declarator { line: x.line, name: n.clone(), array_dims: vec![], init: Some(x.clone()) }],
                    };
                    site.temps.push((n.clone(), Stmt { line: x.line, kind: StmtKind::Decl(decl) }));
                    site.keys.insert(key, n.clone());
                    n
                }
            };
            Some(Expr::new(x.line, ExprKind::Ident(name)))
        })
    }

    /// Replace the hoistable calls of a statement inside the `if` (not inside its loops and switches).
    fn rewrite_stmt(&mut self, s: &Stmt, site: &mut Site) -> Stmt {
        let kind = match &s.kind {
            StmtKind::Block(b) => StmtKind::Block(Block { stmts: b.stmts.iter().map(|x| self.rewrite_stmt(x, site)).collect(), ..b.clone() }),
            StmtKind::Expr(e) => StmtKind::Expr(self.rewrite_expr(e, site)),
            StmtKind::Decl(d) => {
                let mut d2 = d.clone();
                for x in d2.declarators.iter_mut() {
                    if let Some(init) = &x.init {
                        x.init = Some(self.rewrite_expr(init, site));
                    }
                }
                StmtKind::Decl(d2)
            }
            StmtKind::Return(Some(e)) => StmtKind::Return(Some(self.rewrite_expr(e, site))),
            StmtKind::If { cond, then, else_ } => StmtKind::If {
                cond: self.rewrite_expr(cond, site),
                then: Box::new(self.rewrite_stmt(then, site)),
                else_: else_.as_ref().map(|x| Box::new(self.rewrite_stmt(x, site))),
            },
            _ => return s.clone(),
        };
        Stmt { line: s.line, kind }
    }

    /// Hoist out of an `if` statement: the declarations of the temporaries and the rewritten statement.
    fn hoist_if(&mut self, s: &Stmt) -> Option<(Vec<Stmt>, Stmt)> {
        let StmtKind::If { cond, then, else_ } = &s.kind else { return None };
        let mut w = Walk::new(&self.ctx);
        w.stmt(s);
        let mut site = Site { writes: w.writes, decls: w.decls, temps: Vec::new(), keys: HashMap::new() };
        if site.writes.contains(UNKNOWN) {
            return None;
        }
        let then2 = self.rewrite_stmt(then, &mut site);
        let else2 = else_.as_ref().map(|x| Box::new(self.rewrite_stmt(x, &mut site)));
        if site.temps.is_empty() {
            return None;
        }
        let new_if = Stmt { line: s.line, kind: StmtKind::If { cond: cond.clone(), then: Box::new(then2), else_: else2 } };
        Some((site.temps.into_iter().map(|(_, d)| d).collect(), new_if))
    }

    fn transform_stmt(&mut self, s: &Stmt) -> Stmt {
        let line = s.line;
        let kind = match &s.kind {
            StmtKind::Block(b) => StmtKind::Block(Block { stmts: b.stmts.iter().map(|x| self.transform_stmt(x)).collect(), ..b.clone() }),
            StmtKind::If { cond, .. } => {
                let literal = matches!(cond.kind, ExprKind::BoolLit(_) | ExprKind::IntLit { .. });
                let skip = literal || self.ctx.uniform_cond(cond);
                let (decls, st) = match if skip { None } else { self.hoist_if(s) } {
                    Some((d, st)) => (d, st),
                    None => (Vec::new(), s.clone()),
                };
                let StmtKind::If { cond, then, else_ } = st.kind else { unreachable!() };
                let inner = Stmt {
                    line,
                    kind: StmtKind::If {
                        cond,
                        then: Box::new(self.transform_stmt(&then)),
                        else_: else_.map(|x| Box::new(self.transform_stmt(&x))),
                    },
                };
                if decls.is_empty() {
                    return inner;
                }
                self.changed = true;
                let mut stmts = decls;
                stmts.push(inner);
                StmtKind::Block(Block { line, stmts, scoped: true, precise: None })
            }
            StmtKind::For { init, cond, update, body } => {
                StmtKind::For { init: init.clone(), cond: cond.clone(), update: update.clone(), body: Box::new(self.transform_stmt(body)) }
            }
            StmtKind::While { cond, body } => StmtKind::While { cond: cond.clone(), body: Box::new(self.transform_stmt(body)) },
            StmtKind::DoWhile { body, cond } => StmtKind::DoWhile { body: Box::new(self.transform_stmt(body)), cond: cond.clone() },
            StmtKind::Switch { expr, body } => StmtKind::Switch { expr: expr.clone(), body: body.iter().map(|x| self.transform_stmt(x)).collect() },
            _ => return s.clone(),
        };
        Stmt { line, kind }
    }
}

/// Hoist the texture-reading calls of the units of one stage out of non-uniform `if` statements (see the module
/// comment). `idents` are the identifiers of the sources (the temporaries avoid them). None when nothing moved.
pub fn hoist_texture_calls(units: &[Rc<TranslationUnit>], idents: &IndexSet<String>) -> Option<Vec<Rc<TranslationUnit>>> {
    let mut h = Hoister { ctx: Ctx::new(units), idents, counter: 0, changed: false };
    let mut out = Vec::with_capacity(units.len());
    for u in units {
        let mut decls = Vec::with_capacity(u.decls.len());
        for d in &u.decls {
            match d {
                ExternalDecl::Function(f) if f.body.is_some() => {
                    let body = f.body.as_ref().expect("body");
                    let stmts = body.stmts.iter().map(|s| h.transform_stmt(s)).collect();
                    let f2 = FunctionDecl { body: Some(Block { stmts, ..body.clone() }), ..(**f).clone() };
                    decls.push(ExternalDecl::Function(Rc::new(f2)));
                }
                _ => decls.push(d.clone()),
            }
        }
        out.push(Rc::new(TranslationUnit { decls }));
    }
    h.changed.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::super::compile::compile_glsl;
    use super::super::stage_types::{ShaderStage, TranslateOptions};
    use super::*;
    use crate::parser::{parse, ParseOptions};

    fn hoisted(src: &str) -> Option<TranslationUnit> {
        let code: String = src.lines().filter(|l| !l.starts_with('#')).map(|l| format!("{l}\n")).collect();
        let unit = Rc::new(parse(&code, &ParseOptions::default()).expect("parse"));
        let idents = IndexSet::new();
        hoist_texture_calls(&[unit], &idents).map(|mut v| (*v.pop().unwrap()).clone())
    }

    /// The `main` body of a unit, as the kinds of its top-level statements.
    fn main_kinds(u: &TranslationUnit) -> Vec<String> {
        for d in &u.decls {
            if let ExternalDecl::Function(f) = d {
                if f.name == "main" {
                    return f.body.as_ref().unwrap().stmts.iter().map(|s| super::super::ast_walk::stmt_kind_str(&s.kind).to_string()).collect();
                }
            }
        }
        vec![]
    }

    /// The hoisted temporaries of the first Block statement of `main`, with the called function names.
    fn temps(u: &TranslationUnit) -> Vec<String> {
        let mut out = vec![];
        for d in &u.decls {
            let ExternalDecl::Function(f) = d else { continue };
            if f.name != "main" {
                continue;
            }
            fn go(s: &Stmt, out: &mut Vec<String>) {
                match &s.kind {
                    StmtKind::Block(b) => b.stmts.iter().for_each(|x| go(x, out)),
                    StmtKind::Decl(d) => {
                        for x in &d.declarators {
                            if let Some(Expr { kind: ExprKind::Call { name, .. }, .. }) = &x.init {
                                if x.name.starts_with("_whoist") {
                                    out.push(name.clone());
                                }
                            }
                        }
                    }
                    StmtKind::If { then, else_, .. } => {
                        go(then, out);
                        if let Some(e) = else_ {
                            go(e, out);
                        }
                    }
                    StmtKind::For { body, .. } | StmtKind::While { body, .. } | StmtKind::DoWhile { body, .. } => go(body, out),
                    _ => {}
                }
            }
            f.body.as_ref().unwrap().stmts.iter().for_each(|s| go(s, &mut out));
        }
        out
    }

    const PSSM: &str = r#"#version 330 core
uniform sampler2DShadow sm;
uniform sampler2D other;
uniform float split0;
uniform float split1;
in vec4 p0;
in vec4 p1;
in float depth;
out vec4 color;
float shadow(vec4 p, vec2 off) {
    float r = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 uv = p.xy / p.w + off * float(i);
        r += p.z <= 0.0 ? 1.0 : texture(sm, vec3(uv, p.z / p.w));
    }
    return r * 0.25;
}
void main() {
    float f = 1.0;
    if (depth <= split0) {
        f = shadow(p0, vec2(0.0));
        if (depth > 0.5 * split0) {
            f = mix(f, shadow(p1, vec2(0.5)), 0.5);
        }
    } else if (depth <= split1) {
        f = shadow(p1, vec2(0.5));
    }
    color = vec4(f) * texture(other, p0.xy);
}
"#;

    #[test]
    fn hoists_shadow_lookups_out_of_the_pssm_chain() {
        let u = hoisted(PSSM).expect("changed");
        assert_eq!(main_kinds(&u), ["DeclStmt", "Block", "ExprStmt"]);
        // shadow(p1, vec2(0.5)) appears twice and is evaluated once.
        assert_eq!(temps(&u), ["shadow", "shadow"]);
    }

    #[test]
    fn translates_with_and_without_the_transform() {
        let mut o = TranslateOptions::default();
        let off = compile_glsl(PSSM, ShaderStage::Fragment, &o);
        assert!(off.ok, "{}", off.log);
        o.features.hoist_texture_calls = true;
        let on = compile_glsl(PSSM, ShaderStage::Fragment, &o);
        assert!(on.ok, "{}", on.log);
        let body = on.stage.unwrap().body;
        assert!(body.contains("whoist0"), "{body}");
        assert!(!off.stage.unwrap().body.contains("whoist"));
    }

    fn src(func: &str, main_body: &str) -> String {
        format!(
            "#version 330 core\nuniform sampler2D s;\nuniform float k;\nin vec2 uv;\nin float c;\nout vec4 color;\nfloat g;\n{func}\nvoid main() {{\n{main_body}\n}}\n"
        )
    }

    const LOOKUP: &str = "vec4 look(vec2 t) { return texture(s, t); }";

    fn changed(func: &str, main_body: &str) -> bool {
        hoisted(&src(func, main_body)).is_some()
    }

    #[test]
    fn plain_branch_call_is_hoisted() {
        assert!(changed(LOOKUP, "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"));
    }

    #[test]
    fn uniform_condition_is_left_alone() {
        assert!(!changed(LOOKUP, "vec4 r = vec4(0.0); if (k > 0.5) r = look(uv); color = r;"));
    }

    #[test]
    fn functions_without_texture_reads_are_left_alone() {
        assert!(!changed("vec4 look(vec2 t) { return vec4(t, 0.0, 1.0); }", "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"));
    }

    #[test]
    fn impure_functions_are_left_alone() {
        // Stores to a global.
        assert!(!changed("vec4 look(vec2 t) { g = 1.0; return texture(s, t); }", "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"));
        // Discards.
        assert!(!changed("vec4 look(vec2 t) { if (t.x > 0.5) discard; return texture(s, t); }", "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"));
        // out parameter.
        assert!(!changed("vec4 look(vec2 t, out float o) { o = 1.0; return texture(s, t); }", "vec4 r = vec4(0.0); float o; if (c > 0.5) r = look(uv, o); color = r;"));
        // Unbounded loop.
        assert!(!changed(
            "vec4 look(vec2 t) { vec4 a = vec4(0.0); int n = int(t.x * 8.0); while (n > 0) { a += texture(s, t); n--; } return a; }",
            "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"
        ));
        // Calls an impure function.
        assert!(!changed(
            "void bump() { g += 1.0; }\nvec4 look(vec2 t) { bump(); return texture(s, t); }",
            "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"
        ));
    }

    #[test]
    fn locals_and_bounded_loops_are_pure() {
        assert!(changed(
            "vec4 look(vec2 t) { vec4 a = vec4(0.0); for (int i = 0; i < 4; ++i) { vec2 o = t + float(i); a += texture(s, o); } t.x = 1.0; return a; }",
            "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"
        ));
        // A loop whose counter the body changes is not known to end.
        assert!(!changed(
            "vec4 look(vec2 t) { vec4 a = vec4(0.0); for (int i = 0; i < 4; ++i) { a += texture(s, t); i -= 2; } return a; }",
            "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv); color = r;"
        ));
    }

    #[test]
    fn arguments_changed_or_declared_in_the_statement_stay() {
        // The argument is assigned in the branch before the call.
        assert!(!changed(LOOKUP, "vec4 r = vec4(0.0); vec2 t = uv; if (c > 0.5) { t *= 2.0; r = look(t); } color = r;"));
        // The argument is a variable of the branch.
        assert!(!changed(LOOKUP, "vec4 r = vec4(0.0); if (c > 0.5) { vec2 t = uv * 2.0; r = look(t); } color = r;"));
        // The argument has a side effect.
        assert!(!changed(LOOKUP, "vec4 r = vec4(0.0); vec2 t = uv; if (c > 0.5) { r = look(t++); } color = r;"));
        // A global the function reads is written in the statement.
        assert!(!changed(
            "vec4 look(vec2 t) { return texture(s, t) * g; }",
            "vec4 r = vec4(0.0); if (c > 0.5) { g = 2.0; r = look(uv); } color = r;"
        ));
    }

    #[test]
    fn calls_in_loops_and_barriers_stay() {
        assert!(!changed(LOOKUP, "vec4 r = vec4(0.0); if (c > 0.5) { for (int i = 0; i < 2; i++) r += look(uv); } color = r;"));
        // A loop around the `if`: the hoist point is inside the loop.
        let u = hoisted(&src(LOOKUP, "vec4 r = vec4(0.0); for (int i = 0; i < 2; i++) { vec2 t = uv * float(i); if (c > 0.5) r += look(t); } color = r;"));
        assert!(u.is_some());
    }

    #[test]
    fn falls_back_when_the_rewrite_does_not_translate() {
        // A program that fails to compile reports the same error with the transform on.
        let bad = src(LOOKUP, "vec4 r = vec4(0.0); if (c > 0.5) r = look(uv, 1.0); color = r;");
        let mut o = TranslateOptions::default();
        let off = compile_glsl(&bad, ShaderStage::Fragment, &o);
        o.features.hoist_texture_calls = true;
        let on = compile_glsl(&bad, ShaderStage::Fragment, &o);
        assert!(!off.ok && !on.ok);
        assert_eq!(off.log, on.log);
    }
}
