//! Outputs of a vertex shader whose value is the same for every vertex of a draw instance.
//!
//! A flat fragment input takes the value of the primitive's provoking vertex, the last vertex in GL by default and
//! the first in WebGPU. When the vertex stage writes an output from values that do not change between the vertices of
//! one instance (uniforms, constants, `gl_DrawID`, `gl_BaseInstance`, `gl_InstanceID`, ...), every vertex of a
//! primitive holds the same value and the provoking vertex does not matter: such a draw needs no vertex pulling.
//!
//! The analysis is conservative and flow-insensitive: names are merged across scopes and overloads, a value derived
//! from anything that may differ between vertices (attributes, `gl_VertexID`, other built-ins, buffer or image
//! contents the stage itself writes, atomics, subgroup operations) taints the variable it is stored to, and so does
//! every store made under a condition or in a loop that depends on such a value, or after a jump such a condition
//! decides. Iterated to a fixed point.
use indexmap::{IndexMap, IndexSet};

use crate::ast::{Block, Cond, Declarator, Expr, ExprKind, ExternalDecl, Interpolation, Stmt, StmtKind, StorageQualifier, TranslationUnit};

/// Built-in variables that are the same for every vertex of a draw instance.
fn uniform_builtin(name: &str) -> bool {
    matches!(
        name,
        "gl_DrawID" | "gl_DrawIDARB" | "gl_BaseInstance" | "gl_BaseInstanceARB" | "gl_BaseVertex" | "gl_BaseVertexARB" | "gl_InstanceID" | "gl_InstanceIndex"
            | "gl_DepthRange" | "gl_ModelViewMatrix" | "gl_ProjectionMatrix" | "gl_ModelViewProjectionMatrix" | "gl_NormalMatrix"
            | "gl_ModelViewMatrixInverse" | "gl_ProjectionMatrixInverse" | "gl_ModelViewProjectionMatrixInverse" | "gl_TextureMatrix"
    ) || name.starts_with("gl_Max")
        || name.starts_with("gl_Min")
}

/// Built-in functions whose result may differ between vertices for the same arguments.
fn varying_builtin_call(name: &str) -> bool {
    name.starts_with("atomic") || name.starts_with("subgroup") || name.starts_with("image") || name.starts_with("ballot")
        || name.starts_with("readInvocation") || name.starts_with("readFirstInvocation") || name.starts_with("anyInvocation")
        || name.starts_with("allInvocation") || name.starts_with("sparse") || name == "clock2x32ARB" || name == "clockARB"
        || name == "clockRealtime2x32EXT" || name == "clockRealtimeEXT" || name == "shadowClock" || name == "noise1"
}

struct Analysis<'a> {
    /// User functions by name (overloads merged): parameter names and out / inout flags, body.
    functions: IndexMap<&'a str, Vec<(Vec<(Option<&'a str>, bool)>, &'a Block)>>,
    /// Names holding values that may differ between vertices.
    tainted: IndexSet<String>,
    /// User functions whose result or out parameters may differ between vertices.
    tainted_fns: IndexSet<String>,
    /// User functions called under a condition that may differ between vertices (their stores are conditional).
    tainted_ctx_fns: IndexSet<String>,
    /// Names whose contents the stage may change between vertices other than by its own variables: buffer blocks
    /// and their members (when the stage writes buffers or images).
    memory: IndexSet<String>,
    changed: bool,
    /// The function body being walked returns a value that may differ between vertices.
    return_tainted: bool,
}

impl<'a> Analysis<'a> {
    fn taint(&mut self, name: &str) {
        if self.tainted.insert(name.to_string()) {
            self.changed = true;
        }
    }

    /// Whether the value of `e` may differ between vertices.
    fn expr(&mut self, e: &Expr, ctx: bool) -> bool {
        match &e.kind {
            ExprKind::Ident(n) => {
                if n.starts_with("gl_") {
                    !uniform_builtin(n) || self.tainted.contains(n.as_str())
                } else {
                    self.tainted.contains(n.as_str()) || self.memory.contains(n.as_str())
                }
            }
            ExprKind::IntLit { .. } | ExprKind::FloatLit { .. } | ExprKind::BoolLit(_) => false,
            ExprKind::Unary { operand, .. } => self.expr(operand, ctx),
            ExprKind::Postfix { operand, .. } => {
                let t = self.expr(operand, ctx);
                self.store(operand, t || ctx, ctx);
                t
            }
            ExprKind::Binary { left, right, .. } => {
                let l = self.expr(left, ctx);
                self.expr(right, ctx || l) | l
            }
            ExprKind::Assign { op, target, value } => {
                let v = self.expr(value, ctx);
                let old = op != "=" && self.expr(target, ctx);
                self.store(target, v || old || ctx, ctx);
                v || old
            }
            ExprKind::Ternary { cond, then, else_ } => {
                let c = self.expr(cond, ctx);
                let t = self.expr(then, ctx || c);
                let f = self.expr(else_, ctx || c);
                c || t || f
            }
            ExprKind::Sequence(v) | ExprKind::InitList(v) => {
                let mut any = false;
                for x in v {
                    any |= self.expr(x, ctx);
                }
                any
            }
            ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => {
                let mut any = false;
                for a in args {
                    any |= self.expr(a, ctx);
                }
                for x in subroutine_index.iter().map(|b| &**b).chain(subroutine_indices.iter().flatten()) {
                    any |= self.expr(x, ctx);
                }
                if ctor.is_some() {
                    return any;
                }
                // Subroutine calls: any subroutine function may run.
                if subroutine_index.is_some() || subroutine_indices.is_some() {
                    any = true;
                }
                let Some(defs) = self.functions.get(name.as_str()).cloned() else {
                    return any || varying_builtin_call(name);
                };
                if ctx && self.tainted_ctx_fns.insert(name.clone()) {
                    self.changed = true;
                }
                // Arguments flow into every overload's parameters; out / inout arguments receive the call's values.
                let call_tainted = any || self.tainted_fns.contains(name.as_str());
                for (params, _) in &defs {
                    for (k, (pname, out)) in params.iter().enumerate() {
                        let arg_t = args.get(k).is_some_and(|a| self.peek(a));
                        if let Some(p) = pname {
                            if arg_t || ctx {
                                self.taint(p);
                            }
                        }
                        if *out {
                            if let Some(a) = args.get(k) {
                                let pt = pname.is_some_and(|p| self.tainted.contains(p));
                                self.store(a, call_tainted || pt || ctx, ctx);
                            }
                        }
                    }
                }
                call_tainted
            }
            ExprKind::Length(b) => self.expr(b, ctx),
            ExprKind::Index { base, index } => {
                let i = self.expr(index, ctx);
                self.expr(base, ctx) || i
            }
            ExprKind::Member { base, .. } => self.expr(base, ctx),
        }
    }

    /// `expr` without effects (the value of an argument already walked).
    fn peek(&self, e: &Expr) -> bool {
        let mut names = Vec::new();
        collect_idents(e, &mut names);
        names.iter().any(|n| {
            if n.starts_with("gl_") {
                !uniform_builtin(n) || self.tainted.contains(*n)
            } else {
                self.tainted.contains(*n) || self.memory.contains(*n) || self.tainted_fns.contains(*n)
            }
        })
    }

    /// A store to the l-value `target`: its root name is tainted by a tainted value, condition or index.
    fn store(&mut self, target: &Expr, value: bool, ctx: bool) {
        let mut t = target;
        let mut tainted = value;
        loop {
            match &t.kind {
                ExprKind::Index { base, index } => {
                    tainted |= self.expr(index, ctx);
                    t = base;
                }
                ExprKind::Member { base, .. } => t = base,
                ExprKind::Ident(n) => {
                    if tainted {
                        let n = n.clone();
                        self.taint(&n);
                    }
                    return;
                }
                // Anything else (a call returning a reference cannot occur in GLSL): nothing to store to.
                _ => return,
            }
        }
    }

    fn declarator(&mut self, d: &Declarator, ctx: bool) {
        for dim in d.array_dims.iter().flatten() {
            self.expr(dim, ctx);
        }
        if let Some(init) = &d.init {
            if self.expr(init, ctx) || ctx {
                self.taint(&d.name);
            }
        }
    }

    /// Walks a statement; returns whether it may jump (`return`, `break`, `continue`, `discard`) under a condition
    /// that differs between vertices, after which every later store of the function or loop is conditional too.
    fn stmt(&mut self, s: &Stmt, ctx: bool) -> bool {
        match &s.kind {
            StmtKind::Block(b) => self.block(b, ctx),
            StmtKind::Expr(e) => {
                self.expr(e, ctx);
                false
            }
            StmtKind::Decl(v) => {
                for d in &v.declarators {
                    self.declarator(d, ctx);
                }
                false
            }
            StmtKind::If { cond, then, else_ } => {
                let c = self.expr(cond, ctx) || ctx;
                let a = self.stmt(then, c);
                let b = else_.as_ref().is_some_and(|e| self.stmt(e, c));
                a || b || (c && (has_jump(then) || else_.as_ref().is_some_and(|e| has_jump(e))))
            }
            StmtKind::For { init, cond, update, body } => {
                if let Some(i) = init {
                    self.stmt(i, ctx);
                }
                self.looped(|me, ctx| {
                    let mut c = ctx;
                    match cond {
                        Some(Cond::Expr(e)) => c |= me.expr(e, ctx),
                        Some(Cond::Decl(d)) => {
                            let t = me.expr(&d.init, ctx);
                            if t || ctx {
                                me.taint(&d.name);
                            }
                            c |= t;
                        }
                        None => {}
                    }
                    let j = me.stmt(body, c);
                    if let Some(u) = update {
                        me.expr(u, c || j);
                    }
                    (c && !ctx) || j
                }, ctx)
            }
            StmtKind::While { cond, body } => self.looped(|me, ctx| {
                let c = match cond {
                    Cond::Expr(e) => me.expr(e, ctx),
                    Cond::Decl(d) => {
                        let t = me.expr(&d.init, ctx);
                        if t || ctx {
                            me.taint(&d.name);
                        }
                        t
                    }
                } || ctx;
                let j = me.stmt(body, c);
                (c && !ctx) || j
            }, ctx),
            StmtKind::DoWhile { body, cond } => self.looped(|me, ctx| {
                let j = me.stmt(body, ctx);
                let c = me.expr(cond, ctx || j);
                c || j
            }, ctx),
            StmtKind::Switch { expr, body } => {
                let c = self.expr(expr, ctx) || ctx;
                let mut j = false;
                for st in body {
                    j |= self.stmt(st, c || j);
                }
                j || (c && body.iter().any(has_jump))
            }
            StmtKind::Case(e) => {
                if let Some(e) = e {
                    self.expr(e, ctx);
                }
                false
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::Discard => false,
            StmtKind::Return(e) => {
                if let Some(e) = e {
                    let t = self.expr(e, ctx);
                    if t || ctx {
                        self.return_tainted = true;
                    }
                }
                false
            }
            StmtKind::Empty { .. } => false,
        }
    }

    /// A loop body walked until its taint settles: once an iteration may depend on a vertex-varying value, every store
    /// in the loop is conditional.
    fn looped(&mut self, mut f: impl FnMut(&mut Self, bool) -> bool, ctx: bool) -> bool {
        let varying = f(self, ctx);
        if varying {
            f(self, true);
        }
        varying
    }

    fn block(&mut self, b: &Block, ctx: bool) -> bool {
        let mut c = ctx;
        let mut jumped = false;
        for s in &b.stmts {
            let j = self.stmt(s, c);
            if j {
                c = true;
                jumped = true;
            }
        }
        jumped
    }
}

fn has_jump(s: &Stmt) -> bool {
    match &s.kind {
        StmtKind::Break | StmtKind::Continue | StmtKind::Discard | StmtKind::Return(_) => true,
        StmtKind::Block(b) => b.stmts.iter().any(has_jump),
        StmtKind::If { then, else_, .. } => has_jump(then) || else_.as_ref().is_some_and(|e| has_jump(e)),
        StmtKind::For { body, .. } | StmtKind::While { body, .. } | StmtKind::DoWhile { body, .. } => has_jump(body),
        StmtKind::Switch { body, .. } => body.iter().any(has_jump),
        _ => false,
    }
}

fn collect_idents<'e>(e: &'e Expr, out: &mut Vec<&'e str>) {
    match &e.kind {
        ExprKind::Ident(n) => out.push(n),
        ExprKind::IntLit { .. } | ExprKind::FloatLit { .. } | ExprKind::BoolLit(_) => {}
        ExprKind::Unary { operand, .. } | ExprKind::Postfix { operand, .. } => collect_idents(operand, out),
        ExprKind::Binary { left, right, .. } => {
            collect_idents(left, out);
            collect_idents(right, out);
        }
        ExprKind::Assign { target, value, .. } => {
            collect_idents(target, out);
            collect_idents(value, out);
        }
        ExprKind::Ternary { cond, then, else_ } => {
            collect_idents(cond, out);
            collect_idents(then, out);
            collect_idents(else_, out);
        }
        ExprKind::Sequence(v) | ExprKind::InitList(v) => v.iter().for_each(|x| collect_idents(x, out)),
        ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => {
            if ctor.is_none() {
                out.push(name);
            }
            args.iter().for_each(|x| collect_idents(x, out));
            subroutine_index.iter().for_each(|x| collect_idents(x, out));
            subroutine_indices.iter().flatten().for_each(|x| collect_idents(x, out));
        }
        ExprKind::Length(b) | ExprKind::Member { base: b, .. } => collect_idents(b, out),
        ExprKind::Index { base, index } => {
            collect_idents(base, out);
            collect_idents(index, out);
        }
    }
}

/// Whether the units write buffer or image memory (or use atomics): then what they read from memory may differ
/// between vertices.
fn writes_memory(units: &[&TranslationUnit], buffers: &IndexSet<String>) -> bool {
    fn call_names<'e>(e: &'e Expr, out: &mut Vec<&'e str>) {
        collect_idents(e, out);
    }
    fn stores(e: &Expr, buffers: &IndexSet<String>) -> bool {
        match &e.kind {
            ExprKind::Assign { target, value, .. } => root(target).is_some_and(|r| buffers.contains(r)) || stores(target, buffers) || stores(value, buffers),
            ExprKind::Postfix { operand, .. } | ExprKind::Unary { operand, .. } => {
                root(operand).is_some_and(|r| buffers.contains(r)) || stores(operand, buffers)
            }
            ExprKind::Binary { left, right, .. } => stores(left, buffers) || stores(right, buffers),
            ExprKind::Ternary { cond, then, else_ } => stores(cond, buffers) || stores(then, buffers) || stores(else_, buffers),
            ExprKind::Sequence(v) | ExprKind::InitList(v) => v.iter().any(|x| stores(x, buffers)),
            // A buffer passed to a user function may be written through an out parameter.
            ExprKind::Call { args, ctor, .. } => args.iter().any(|a| stores(a, buffers) || (ctor.is_none() && root(a).is_some_and(|r| buffers.contains(r)))),
            ExprKind::Length(b) | ExprKind::Member { base: b, .. } => stores(b, buffers),
            ExprKind::Index { base, index } => stores(base, buffers) || stores(index, buffers),
            _ => false,
        }
    }
    fn root(e: &Expr) -> Option<&str> {
        match &e.kind {
            ExprKind::Ident(n) => Some(n),
            ExprKind::Index { base, .. } | ExprKind::Member { base, .. } => root(base),
            _ => None,
        }
    }
    fn stmt_exprs<'s>(s: &'s Stmt, out: &mut Vec<&'s Expr>) {
        match &s.kind {
            StmtKind::Block(b) => b.stmts.iter().for_each(|x| stmt_exprs(x, out)),
            StmtKind::Expr(e) | StmtKind::Return(Some(e)) | StmtKind::Case(Some(e)) => out.push(e),
            StmtKind::Decl(v) => v.declarators.iter().filter_map(|d| d.init.as_ref()).for_each(|e| out.push(e)),
            StmtKind::If { cond, then, else_ } => {
                out.push(cond);
                stmt_exprs(then, out);
                if let Some(e) = else_ {
                    stmt_exprs(e, out);
                }
            }
            StmtKind::For { init, cond, update, body } => {
                if let Some(i) = init {
                    stmt_exprs(i, out);
                }
                match cond {
                    Some(Cond::Expr(e)) => out.push(e),
                    Some(Cond::Decl(d)) => out.push(&d.init),
                    None => {}
                }
                if let Some(u) = update {
                    out.push(u);
                }
                stmt_exprs(body, out);
            }
            StmtKind::While { cond, body } => {
                match cond {
                    Cond::Expr(e) => out.push(e),
                    Cond::Decl(d) => out.push(&d.init),
                }
                stmt_exprs(body, out);
            }
            StmtKind::DoWhile { body, cond } => {
                stmt_exprs(body, out);
                out.push(cond);
            }
            StmtKind::Switch { expr, body } => {
                out.push(expr);
                body.iter().for_each(|x| stmt_exprs(x, out));
            }
            _ => {}
        }
    }
    for u in units {
        for d in &u.decls {
            let ExternalDecl::Function(f) = d else { continue };
            let Some(body) = &f.body else { continue };
            let mut exprs = Vec::new();
            body.stmts.iter().for_each(|s| stmt_exprs(s, &mut exprs));
            for e in exprs {
                if stores(e, buffers) {
                    return true;
                }
                let mut names = Vec::new();
                call_names(e, &mut names);
                if names.iter().any(|n| n.starts_with("atomic") || n.starts_with("imageStore") || n.starts_with("imageAtomic")) {
                    return true;
                }
            }
        }
    }
    false
}

/// The `flat` outputs (plain global `out` variables) of a vertex stage made of `units` whose value is the same for
/// every vertex of a draw instance.
pub fn instance_uniform_outputs(units: &[&TranslationUnit]) -> IndexSet<String> {
    let mut a = Analysis {
        functions: IndexMap::new(),
        tainted: IndexSet::new(),
        tainted_fns: IndexSet::new(),
        tainted_ctx_fns: IndexSet::new(),
        memory: IndexSet::new(),
        changed: false,
        return_tainted: false,
    };
    let mut flat_outs: Vec<&str> = Vec::new();
    let mut buffers: IndexSet<String> = IndexSet::new();
    let mut globals: Vec<&Declarator> = Vec::new();
    for u in units {
        for d in &u.decls {
            match d {
                ExternalDecl::Var(v) => {
                    match v.quals.storage {
                        // Vertex attributes differ between vertices.
                        Some(StorageQualifier::In | StorageQualifier::Attribute | StorageQualifier::Varying) => {
                            for d in &v.declarators {
                                a.tainted.insert(d.name.clone());
                            }
                        }
                        Some(StorageQualifier::Out) if v.quals.interpolation == Some(Interpolation::Flat) => {
                            flat_outs.extend(v.declarators.iter().map(|d| d.name.as_str()));
                        }
                        Some(StorageQualifier::Buffer) => buffers.extend(v.declarators.iter().map(|d| d.name.clone())),
                        _ => {}
                    }
                    globals.extend(v.declarators.iter());
                }
                ExternalDecl::Block(b) => {
                    let names = b.members.iter().flat_map(|m| m.declarators.iter().map(|d| d.name.clone())).chain(b.instance_name.clone());
                    match b.quals.storage {
                        Some(StorageQualifier::In | StorageQualifier::Attribute | StorageQualifier::Varying) => {
                            for n in names {
                                a.tainted.insert(n);
                            }
                        }
                        Some(StorageQualifier::Buffer) => buffers.extend(names),
                        _ => {}
                    }
                }
                ExternalDecl::Function(f) => {
                    if let Some(body) = &f.body {
                        let params = f.params.iter().map(|p| (p.name.as_deref(), matches!(p.quals.storage, Some(StorageQualifier::Out | StorageQualifier::Inout)))).collect();
                        a.functions.entry(f.name.as_str()).or_default().push((params, body));
                    }
                }
                ExternalDecl::Qualifier(_) | ExternalDecl::Precision(_) => {}
            }
        }
    }
    if flat_outs.is_empty() {
        return IndexSet::new();
    }
    // Buffer contents the stage may change between vertices.
    if writes_memory(units, &buffers) {
        a.memory = buffers;
    }
    let fns: Vec<(String, Vec<&Block>)> = a.functions.iter().map(|(n, v)| (n.to_string(), v.iter().map(|(_, b)| *b).collect())).collect();
    loop {
        a.changed = false;
        for d in &globals {
            a.declarator(d, false);
        }
        for (name, bodies) in &fns {
            let ctx = a.tainted_ctx_fns.contains(name.as_str());
            for body in bodies {
                a.return_tainted = false;
                a.block(body, ctx);
                // Out parameters tainted inside the function taint its calls' out arguments (via `tainted`).
                if a.return_tainted && a.tainted_fns.insert(name.clone()) {
                    a.changed = true;
                }
            }
        }
        if !a.changed {
            break;
        }
    }
    flat_outs.into_iter().filter(|n| !a.tainted.contains(*n)).map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use crate::translator::compile::compile_glsl;
    use crate::translator::stage_types::{ShaderStage, TranslateOptions};

    /// The uniform flat outputs of a vertex shader made of `decls` and `body` (main's statements).
    fn uniform(decls: &str, body: &str) -> Vec<String> {
        let src = format!("#version 460\nin vec4 pos;\nin vec4 attr;\nuniform vec4 u;\nuniform int n;\n{decls}\nvoid main() {{\n gl_Position = pos;\n{body}\n}}\n");
        let r = compile_glsl(&src, ShaderStage::Vertex, &TranslateOptions::default());
        assert!(r.ok, "{}\n{src}", r.log);
        r.stage.unwrap().instance_uniform_outputs.into_iter().collect()
    }

    #[test]
    fn uniform_sources() {
        assert_eq!(uniform("flat out int a;", "a = gl_DrawID;"), ["a"]);
        assert_eq!(uniform("flat out int a; flat out int b;", "a = gl_BaseInstance + gl_InstanceID; b = n * 2;"), ["a", "b"]);
        assert_eq!(uniform("flat out vec4 a;", "vec4 t = u; for (int i = 0; i < n; i++) t += u; a = t;"), ["a"]);
        assert_eq!(uniform("flat out vec4 a; vec4 f(vec4 x) { return x * 2.0; }", "a = f(u);"), ["a"]);
        assert_eq!(uniform("flat out vec4 a; uniform sampler2D s;", "a = texture(s, u.xy);"), ["a"]);
        assert_eq!(uniform("flat out vec4 a; buffer B { vec4 m[]; };", "a = m[gl_DrawID];"), ["a"]);
    }

    #[test]
    fn varying_sources() {
        let none: [&str; 0] = [];
        assert_eq!(uniform("flat out vec4 a;", "a = attr;"), none);
        assert_eq!(uniform("flat out int a;", "a = gl_VertexID;"), none);
        assert_eq!(uniform("flat out vec4 a;", "vec4 t = attr; a = t.yxzw;"), none);
        // Stores under, or after, a condition that differs between vertices.
        assert_eq!(uniform("flat out vec4 a;", "a = u; if (attr.x > 0.0) a = vec4(1.0);"), none);
        assert_eq!(uniform("flat out vec4 a;", "if (attr.x > 0.0) return; a = u;"), none);
        assert_eq!(uniform("flat out int a;", "a = 0; for (int i = 0; i < n; i++) { if (attr.x > float(i)) break; a = i; }"), none);
        assert_eq!(uniform("flat out vec4 a;", "a = attr.x > 0.0 ? u : vec4(0.0);"), none);
        // Through functions: results, out parameters, conditional calls.
        assert_eq!(uniform("flat out vec4 a; vec4 f(vec4 x) { return x; }", "a = f(attr);"), none);
        assert_eq!(uniform("flat out vec4 a; vec4 f() { return attr; }", "a = f();"), none);
        assert_eq!(uniform("flat out vec4 a; void f(out vec4 o) { o = attr; }", "f(a);"), none);
        assert_eq!(uniform("flat out vec4 a; void f() { a = u; }", "a = vec4(0.0); if (attr.x > 0.0) f();"), none);
        // Memory the stage writes, atomics, indices.
        assert_eq!(uniform("flat out vec4 a; buffer B { vec4 m[]; };", "m[gl_VertexID] = attr; a = m[0];"), none);
        assert_eq!(uniform("flat out uint a; layout(binding = 0) uniform atomic_uint c;", "a = atomicCounterIncrement(c);"), none);
        assert_eq!(uniform("flat out vec4 a[2];", "a[0] = u; a[gl_VertexID & 1] = u;"), none);
        // Smooth outputs are not reported.
        assert_eq!(uniform("out vec4 a;", "a = u;"), none);
    }
}
