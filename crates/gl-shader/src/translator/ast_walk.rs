//! AST traversal helpers of the translator. Ports `src/glsl/translator/ast-walk.ts`.
//!
//! The TS `findNode` / `containsNode` walk any object graph; here `Node` names the AST nodes whose TS `kind` string a
//! predicate can see (expressions, statements, blocks, declarations) and the walk covers every expression / statement
//! position of the tree (including array dimensions and layout values inside types and qualifiers).
use indexmap::IndexSet;

use crate::ast::{Block, Cond, Expr, ExprKind, MemberDecl, Qualifiers, Stmt, StmtKind, TypeSpec, VarDecl};

use super::symbols::EV;
use crate::builtins::signatures::is_builtin_function;

/// A node a `find_node` predicate inspects.
#[derive(Clone, Copy)]
pub enum Node<'a> {
    Expr(&'a Expr),
    Stmt(&'a Stmt),
    Block(&'a Block),
    VarDecl(&'a VarDecl),
}

impl<'a> Node<'a> {
    /// The TS `kind` string.
    pub fn kind(&self) -> &'static str {
        match self {
            Node::Expr(e) => e.kind.kind_str(),
            Node::Block(_) => "Block",
            Node::VarDecl(_) => "VarDecl",
            Node::Stmt(s) => stmt_kind_str(&s.kind),
        }
    }
    /// The TS `name` property (identifiers, calls, members), if the node has one.
    pub fn name(&self) -> Option<&'a str> {
        match self {
            Node::Expr(e) => match &e.kind {
                ExprKind::Ident(n) => Some(n),
                ExprKind::Call { name, .. } => Some(name),
                ExprKind::Member { name, .. } => Some(name),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The TS `kind` of a statement.
pub fn stmt_kind_str(k: &StmtKind) -> &'static str {
    match k {
        StmtKind::Block(_) => "Block",
        StmtKind::Expr(_) => "ExprStmt",
        StmtKind::Decl(_) => "DeclStmt",
        StmtKind::If { .. } => "If",
        StmtKind::For { .. } => "For",
        StmtKind::While { .. } => "While",
        StmtKind::DoWhile { .. } => "DoWhile",
        StmtKind::Switch { .. } => "Switch",
        StmtKind::Case(_) => "Case",
        StmtKind::Break => "Break",
        StmtKind::Continue => "Continue",
        StmtKind::Discard => "Discard",
        StmtKind::Return(_) => "Return",
        StmtKind::Empty { .. } => "Empty",
    }
}

/// Whether the last line is a `return` / `discard;` statement.
pub fn ends_with_return(lines: &[String]) -> bool {
    let Some(last) = lines.last() else { return false };
    let t = last.trim();
    if t.starts_with("discard;") {
        return true;
    }
    match t.strip_prefix("return") {
        Some(rest) => !rest.chars().next().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_'),
        None => false,
    }
}

pub fn is_user_call(v: &EV) -> bool {
    v.user_call
}

pub fn has_call(e: &Expr) -> bool {
    let mut found = false;
    walk_expr(Some(e), &mut |x| {
        if let ExprKind::Call { ctor: None, .. } = &x.kind {
            found = true;
        }
    });
    found
}

pub fn expr_has_effects(e: &Expr) -> bool {
    let mut found = false;
    walk_expr(Some(e), &mut |x| match &x.kind {
        ExprKind::Assign { .. } | ExprKind::Postfix { .. } => found = true,
        ExprKind::Unary { op, .. } if op == "++" || op == "--" => found = true,
        ExprKind::Call { name, ctor, .. } => {
            if ctor.is_none() && !is_builtin_function(name) {
                found = true;
            }
            if name.starts_with("atomic") || name.starts_with("imageStore") || name.starts_with("imageAtomic") {
                found = true;
            }
        }
        _ => {}
    });
    found
}

// -- generic search (TS findNode / containsNode) -------------------------------------------

fn visit_type_spec(t: &TypeSpec, pred: &dyn Fn(&Node) -> bool) -> bool {
    t.array_dims.iter().flatten().any(|e| find_in_expr(e, pred))
        || t.struct_def.as_ref().is_some_and(|sd| sd.members.iter().any(|m| visit_member(m, pred)))
}

fn visit_member(m: &MemberDecl, pred: &dyn Fn(&Node) -> bool) -> bool {
    visit_quals(&m.quals, pred)
        || visit_type_spec(&m.ty, pred)
        || m.declarators.iter().any(|d| d.array_dims.iter().flatten().any(|e| find_in_expr(e, pred)))
}

fn visit_quals(q: &Qualifiers, pred: &dyn Fn(&Node) -> bool) -> bool {
    q.layout.iter().any(|l| l.value.as_ref().is_some_and(|e| find_in_expr(e, pred)))
}

fn visit_var_decl(d: &VarDecl, pred: &dyn Fn(&Node) -> bool) -> bool {
    pred(&Node::VarDecl(d))
        || visit_quals(&d.quals, pred)
        || visit_type_spec(&d.ty, pred)
        || d.declarators.iter().any(|x| {
            x.array_dims.iter().flatten().any(|e| find_in_expr(e, pred)) || x.init.as_ref().is_some_and(|e| find_in_expr(e, pred))
        })
}

/// Whether an expression subtree contains a node matching `pred` (the expression itself included).
pub fn find_in_expr(e: &Expr, pred: &dyn Fn(&Node) -> bool) -> bool {
    if pred(&Node::Expr(e)) {
        return true;
    }
    let f = |x: &Expr| find_in_expr(x, pred);
    match &e.kind {
        ExprKind::Unary { operand, .. } | ExprKind::Postfix { operand, .. } | ExprKind::Length(operand) => f(operand),
        ExprKind::Binary { left, right, .. } => f(left) || f(right),
        ExprKind::Assign { target, value, .. } => f(target) || f(value),
        ExprKind::Ternary { cond, then, else_ } => f(cond) || f(then) || f(else_),
        ExprKind::Sequence(es) | ExprKind::InitList(es) => es.iter().any(f),
        ExprKind::Call { ctor, args, subroutine_index, subroutine_indices, .. } => {
            ctor.as_ref().is_some_and(|t| visit_type_spec(t, pred))
                || args.iter().any(f)
                || subroutine_index.as_ref().is_some_and(|x| f(x))
                || subroutine_indices.as_ref().is_some_and(|v| v.iter().any(f))
        }
        ExprKind::Index { base, index } => f(base) || f(index),
        ExprKind::Member { base, .. } => f(base),
        _ => false,
    }
}

/// Whether a block subtree contains a node matching `pred`.
pub fn find_in_block(b: &Block, pred: &dyn Fn(&Node) -> bool) -> bool {
    pred(&Node::Block(b)) || b.stmts.iter().any(|s| find_in_stmt(s, pred))
}

/// Whether a statement subtree contains a node matching `pred` (the statement itself included).
pub fn find_in_stmt(s: &Stmt, pred: &dyn Fn(&Node) -> bool) -> bool {
    if pred(&Node::Stmt(s)) {
        return true;
    }
    let st = |x: &Stmt| find_in_stmt(x, pred);
    let ex = |x: &Expr| find_in_expr(x, pred);
    let cond = |c: &Cond| match c {
        Cond::Expr(e) => ex(e),
        Cond::Decl(d) => visit_type_spec(&d.ty, pred) || ex(&d.init),
    };
    match &s.kind {
        StmtKind::Block(b) => b.stmts.iter().any(st),
        StmtKind::Expr(e) => ex(e),
        StmtKind::Decl(d) => visit_var_decl(d, pred),
        StmtKind::If { cond, then, else_ } => ex(cond) || st(then) || else_.as_ref().is_some_and(|x| st(x)),
        StmtKind::For { init, cond: c, update, body } => {
            init.as_ref().is_some_and(|x| st(x)) || c.as_ref().is_some_and(cond) || update.as_ref().is_some_and(ex) || st(body)
        }
        StmtKind::While { cond: c, body } => cond(c) || st(body),
        StmtKind::DoWhile { body, cond } => st(body) || ex(cond),
        StmtKind::Switch { expr, body } => ex(expr) || body.iter().any(st),
        StmtKind::Case(e) => e.as_ref().is_some_and(ex),
        StmtKind::Return(e) => e.as_ref().is_some_and(ex),
        StmtKind::Empty { .. } | StmtKind::Break | StmtKind::Continue | StmtKind::Discard => false,
    }
}

/// `findNode` over any node.
pub fn find_node(n: Node, pred: &dyn Fn(&Node) -> bool) -> bool {
    match n {
        Node::Expr(e) => find_in_expr(e, pred),
        Node::Stmt(s) => find_in_stmt(s, pred),
        Node::Block(b) => find_in_block(b, pred),
        Node::VarDecl(d) => visit_var_decl(d, pred),
    }
}

/// Whether an AST subtree contains a node of the given TS kind (`containsNode(n, 'Return')`).
pub fn contains_node(n: Node, kind: &str) -> bool {
    find_node(n, &|x| x.kind() == kind)
}

// -- statement / expression walks ------------------------------------------------------------

/// Visit every expression of a statement tree (`f` receives `None` for an absent optional expression, e.g. `default:`).
pub fn walk_stmt(st: Option<&Stmt>, f: &mut dyn FnMut(Option<&Expr>)) {
    let Some(st) = st else { return };
    match &st.kind {
        StmtKind::Block(b) => walk_block(b, f),
        StmtKind::Expr(e) => f(Some(e)),
        StmtKind::Decl(d) => {
            for x in &d.declarators {
                f(x.init.as_ref());
            }
        }
        StmtKind::If { cond, then, else_ } => {
            f(Some(cond));
            walk_stmt(Some(then), f);
            walk_stmt(else_.as_deref(), f);
        }
        StmtKind::For { init, cond, update, body } => {
            walk_stmt(init.as_deref(), f);
            if let Some(c) = cond {
                f(Some(cond_expr(c)));
            }
            f(update.as_ref());
            walk_stmt(Some(body), f);
        }
        StmtKind::While { cond, body } => {
            f(Some(cond_expr(cond)));
            walk_stmt(Some(body), f);
        }
        StmtKind::DoWhile { body, cond } => {
            walk_stmt(Some(body), f);
            f(Some(cond));
        }
        StmtKind::Switch { expr, body } => {
            f(Some(expr));
            for x in body {
                walk_stmt(Some(x), f);
            }
        }
        StmtKind::Case(e) => f(e.as_ref()),
        StmtKind::Return(e) => f(e.as_ref()),
        _ => {}
    }
}

/// `walkStmt` of a `Block` (the TS passes function bodies, which are `Block` statements).
pub fn walk_block(b: &Block, f: &mut dyn FnMut(Option<&Expr>)) {
    for x in &b.stmts {
        walk_stmt(Some(x), f);
    }
}

/// The expression of a loop condition (`CondDecl` -> its initializer).
fn cond_expr(c: &Cond) -> &Expr {
    match c {
        Cond::Expr(e) => e,
        Cond::Decl(d) => &d.init,
    }
}

/// Copy an expression tree, replacing nodes for which `f` returns a replacement. Copied nodes get fresh ids;
/// unchanged leaves keep theirs (TS: the same object).
pub fn map_expr(e: &Expr, f: &mut dyn FnMut(&Expr) -> Option<Expr>) -> Expr {
    if let Some(r) = f(e) {
        return r;
    }
    let mut m = |x: &Expr| map_expr(x, f);
    let boxed = |r: Expr| Box::new(r);
    let kind = match &e.kind {
        ExprKind::Unary { op, operand } => ExprKind::Unary { op: op.clone(), operand: boxed(m(operand)) },
        ExprKind::Postfix { op, operand } => ExprKind::Postfix { op: op.clone(), operand: boxed(m(operand)) },
        ExprKind::Binary { op, left, right } => {
            let l = m(left);
            let r = m(right);
            ExprKind::Binary { op: op.clone(), left: boxed(l), right: boxed(r) }
        }
        ExprKind::Assign { op, target, value } => {
            let t = m(target);
            let v = m(value);
            ExprKind::Assign { op: op.clone(), target: boxed(t), value: boxed(v) }
        }
        ExprKind::Ternary { cond, then, else_ } => {
            let c = m(cond);
            let t = m(then);
            let el = m(else_);
            ExprKind::Ternary { cond: boxed(c), then: boxed(t), else_: boxed(el) }
        }
        ExprKind::Sequence(es) => ExprKind::Sequence(es.iter().map(&mut m).collect()),
        ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => {
            let args2: Vec<Expr> = args.iter().map(&mut m).collect();
            let si = subroutine_index.as_ref().map(|x| boxed(m(x)));
            let sis = subroutine_indices.as_ref().map(|v| v.iter().map(&mut m).collect());
            ExprKind::Call { name: name.clone(), ctor: ctor.clone(), args: args2, subroutine_index: si, subroutine_indices: sis }
        }
        ExprKind::Length(operand) => ExprKind::Length(boxed(m(operand))),
        ExprKind::Index { base, index } => {
            let b = m(base);
            let i = m(index);
            ExprKind::Index { base: boxed(b), index: boxed(i) }
        }
        ExprKind::Member { base, name } => ExprKind::Member { base: boxed(m(base)), name: name.clone() },
        ExprKind::InitList(es) => ExprKind::InitList(es.iter().map(&mut m).collect()),
        _ => return e.clone(),
    };
    Expr::new(e.line, kind)
}

/// Copy a simple statement (expression / declaration / return) with its expressions mapped.
pub fn map_stmt_exprs(s: &Stmt, f: &mut dyn FnMut(&Expr) -> Expr) -> Stmt {
    let kind = match &s.kind {
        StmtKind::Expr(e) => StmtKind::Expr(f(e)),
        StmtKind::Return(Some(e)) => StmtKind::Return(Some(f(e))),
        StmtKind::Decl(d) => {
            let mut d2 = d.clone();
            for x in d2.declarators.iter_mut() {
                if let Some(init) = &x.init {
                    x.init = Some(f(init));
                }
            }
            StmtKind::Decl(d2)
        }
        _ => return s.clone(),
    };
    Stmt { line: s.line, kind }
}

/// Visit an expression and all its subexpressions (pre-order). Call: arguments, `subroutine_index`, and the
/// `subroutine_indices` after the first.
pub fn walk_expr(e: Option<&Expr>, f: &mut dyn FnMut(&Expr)) {
    let Some(e) = e else { return };
    f(e);
    match &e.kind {
        ExprKind::Unary { operand, .. } | ExprKind::Postfix { operand, .. } | ExprKind::Length(operand) => walk_expr(Some(operand), f),
        ExprKind::Binary { left, right, .. } => {
            walk_expr(Some(left), f);
            walk_expr(Some(right), f);
        }
        ExprKind::Assign { target, value, .. } => {
            walk_expr(Some(target), f);
            walk_expr(Some(value), f);
        }
        ExprKind::Ternary { cond, then, else_ } => {
            walk_expr(Some(cond), f);
            walk_expr(Some(then), f);
            walk_expr(Some(else_), f);
        }
        ExprKind::Sequence(es) | ExprKind::InitList(es) => {
            for x in es {
                walk_expr(Some(x), f);
            }
        }
        ExprKind::Call { args, subroutine_index, subroutine_indices, .. } => {
            for x in args {
                walk_expr(Some(x), f);
            }
            walk_expr(subroutine_index.as_deref(), f);
            if let Some(v) = subroutine_indices {
                for x in v.iter().skip(1) {
                    walk_expr(Some(x), f);
                }
            }
        }
        ExprKind::Index { base, index } => {
            walk_expr(Some(base), f);
            walk_expr(Some(index), f);
        }
        ExprKind::Member { base, .. } => walk_expr(Some(base), f),
        _ => {}
    }
}

/// Names that are (syntactically) assigned anywhere in a block: assignment targets, ++/--, call arguments
/// (`include_call_args`, TS default true).
pub fn assigned_names(b: &Block, include_call_args: bool) -> IndexSet<String> {
    fn root(mut e: &Expr) -> Option<&str> {
        loop {
            match &e.kind {
                ExprKind::Index { base, .. } | ExprKind::Member { base, .. } => e = base,
                ExprKind::Ident(n) => return Some(n),
                _ => return None,
            }
        }
    }
    let mut out = IndexSet::new();
    walk_block(b, &mut |e| {
        walk_expr(e, &mut |x| match &x.kind {
            ExprKind::Assign { target, .. } => {
                if let Some(r) = root(target) {
                    out.insert(r.to_string());
                }
            }
            ExprKind::Postfix { operand, .. } => {
                if let Some(r) = root(operand) {
                    out.insert(r.to_string());
                }
            }
            ExprKind::Unary { op, operand } if op == "++" || op == "--" => {
                if let Some(r) = root(operand) {
                    out.insert(r.to_string());
                }
            }
            ExprKind::Call { args, .. } if include_call_args => {
                for a in args {
                    if let Some(r) = root(a) {
                        out.insert(r.to_string());
                    }
                }
            }
            _ => {}
        })
    });
    out
}

/// Structural key of an expression ignoring `line` and `id` (TS: `JSON.stringify(e, (k, v) => k === 'ty' || k === 'line' ? undefined : v)`):
/// two expressions have the same key iff they have the same shape and values.
pub fn expr_key(e: &Expr) -> String {
    fn dims(out: &mut String, d: &[Option<Expr>]) {
        out.push('[');
        for x in d {
            match x {
                Some(e) => go(out, e),
                None => out.push('~'),
            }
            out.push(',');
        }
        out.push(']');
    }
    fn go(out: &mut String, e: &Expr) {
        out.push('{');
        out.push_str(e.kind.kind_str());
        out.push(':');
        match &e.kind {
            ExprKind::Ident(n) => out.push_str(&format!("{n:?}")),
            ExprKind::IntLit { value, unsigned, big } => out.push_str(&format!("{value},{unsigned},{big:?}")),
            ExprKind::FloatLit { value, text, double, half } => out.push_str(&format!("{value:?},{text:?},{double},{half}")),
            ExprKind::BoolLit(b) => out.push_str(&b.to_string()),
            ExprKind::Unary { op, operand } | ExprKind::Postfix { op, operand } => {
                out.push_str(&format!("{op:?},"));
                go(out, operand);
            }
            ExprKind::Binary { op, left, right } => {
                out.push_str(&format!("{op:?},"));
                go(out, left);
                out.push(',');
                go(out, right);
            }
            ExprKind::Assign { op, target, value } => {
                out.push_str(&format!("{op:?},"));
                go(out, target);
                out.push(',');
                go(out, value);
            }
            ExprKind::Ternary { cond, then, else_ } => {
                go(out, cond);
                out.push(',');
                go(out, then);
                out.push(',');
                go(out, else_);
            }
            ExprKind::Sequence(es) | ExprKind::InitList(es) => {
                for x in es {
                    go(out, x);
                    out.push(',');
                }
            }
            ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => {
                out.push_str(&format!("{name:?},"));
                if let Some(t) = ctor {
                    out.push_str(&format!("ctor:{:?}:{:?}:", t.name, t.precision));
                    dims(out, &t.array_dims);
                }
                for x in args {
                    go(out, x);
                    out.push(',');
                }
                if let Some(x) = subroutine_index {
                    out.push_str("si:");
                    go(out, x);
                }
                if let Some(v) = subroutine_indices {
                    out.push_str("sis:");
                    for x in v {
                        go(out, x);
                        out.push(',');
                    }
                }
            }
            ExprKind::Length(operand) => go(out, operand),
            ExprKind::Index { base, index } => {
                go(out, base);
                out.push(',');
                go(out, index);
            }
            ExprKind::Member { base, name } => {
                go(out, base);
                out.push_str(&format!(",{name:?}"));
            }
        }
        out.push('}');
    }
    let mut s = String::new();
    go(&mut s, e);
    s
}
