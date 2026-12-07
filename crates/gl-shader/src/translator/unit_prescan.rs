//! Translator: prescan of the translation units. Ports `propagateImageAccess` and `prescan` of
//! `src/glsl/translator/unit.ts`.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Cond, Expr, ExprKind, ExternalDecl, Stmt, StmtKind, TranslationUnit};
use crate::error::Result;

use super::base::Translator;
use super::base_types::{CallArgRoot, ImageParamName};
use super::stage_types::ShaderStage;

static RE_ATOMIC_OP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^atomic(Add|Min|Max|And|Or|Xor|Exchange|CompSwap)$").unwrap());
static RE_IMAGE_LOAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(image(Load|Size|Samples)|sparseImageLoadARB)$").unwrap());
static RE_NOISE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^noise[1-4]$").unwrap());

/// `GLSL ... vertices` of the input primitive layouts of a geometry shader.
fn gs_input_verts(name: &str) -> Option<i64> {
    Some(match name {
        "points" => 1,
        "lines" => 2,
        "lines_adjacency" => 4,
        "triangles" => 3,
        "triangles_adjacency" => 6,
        _ => return None,
    })
}

/// A member of a location group placed at a location (`place` of `locationGroup`).
struct Placed {
    acc: String,
    comp: i64,
    n: i64,
    cast: bool,
}

impl Translator {
    /// Image loads / stores / atomics through function parameters apply to the images passed in.
    pub(crate) fn propagate_image_access(&mut self) {
        let params: Vec<ImageParamName> = self.image_param_names.clone();
        let roots: Vec<CallArgRoot> = self.call_arg_roots.clone();
        let mut changed = true;
        while changed {
            changed = false;
            for p in &params {
                for which in 0..3 {
                    let set = match which {
                        0 => &mut self.image_loads,
                        1 => &mut self.image_stores,
                        _ => &mut self.image_atomics,
                    };
                    if !set.contains(&p.name) {
                        continue;
                    }
                    for c in &roots {
                        if c.fn_ == p.fn_ && c.i == p.i && !set.contains(&c.root) {
                            set.insert(c.root.clone());
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn prescan(&mut self, unit: &TranslationUnit) -> Result<()> {
        for d in &unit.decls {
            let ExternalDecl::Function(f) = d else { continue };
            if f.body.is_none() {
                continue;
            }
            for (i, p) in f.params.iter().enumerate() {
                if let Some(n) = &p.name {
                    if !n.is_empty() && p.ty.name.contains("image") {
                        self.image_param_names.push(ImageParamName { fn_: f.name.clone(), i, name: n.clone() });
                    }
                }
            }
        }
        for d in &unit.decls {
            match d {
                ExternalDecl::Function(f) => {
                    if let Some(body) = &f.body {
                        for s in &body.stmts {
                            self.prescan_stmt(s)?;
                        }
                    }
                }
                ExternalDecl::Var(v) => self.note_array_sizes(v)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn prescan_expr(&mut self, e: &Expr) {
        fn root_name(mut e: &Expr) -> Option<String> {
            while matches!(e.kind, ExprKind::Index { .. } | ExprKind::Member { .. }) {
                if let ExprKind::Member { base, name } = &e.kind {
                    if let ExprKind::Ident(bn) = &base.kind {
                        return Some(format!("{bn}.{name}"));
                    }
                }
                match &e.kind {
                    ExprKind::Index { base, .. } | ExprKind::Member { base, .. } => e = base,
                    _ => unreachable!(),
                }
            }
            if let ExprKind::Ident(n) = &e.kind {
                Some(n.clone())
            } else {
                None
            }
        }
        fn is_swizzle_char(s: &str) -> bool {
            s.len() == 1 && "xyzwrgbastpq".contains(s)
        }
        match &e.kind {
            ExprKind::Ident(name) => {
                if self.stage == ShaderStage::Compute
                    && (name == "gl_WorkGroupID" || name == "gl_NumWorkGroups")
                    && !self.uniform_params.contains(name)
                {
                    self.uniform_params.push(name.clone());
                }
            }
            ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => {
                if name == "memoryBarrier" || name == "memoryBarrierBuffer" || name == "groupMemoryBarrier" {
                    self.calls_memory_barrier = true;
                }
                if name.starts_with("atomic") && RE_ATOMIC_OP.is_match(name) && !args.is_empty() {
                    if let Some(r) = root_name(&args[0]) {
                        self.atomic_names.insert(r.clone());
                        if r.contains('.') {
                            let mut it = r.split('.');
                            let first = it.next().unwrap_or("").to_string();
                            let second = it.next().unwrap_or("").to_string();
                            self.atomic_names.insert(second.clone());
                            // `a.x`: also a component of the integer vector a (a shared variable or anonymous block member).
                            if is_swizzle_char(&second) {
                                self.atomic_vector_roots.insert(first);
                            } else {
                                // `s.field` of a struct member s of a block without instance name: s is stored atomically
                                // (field by field). (When `first` is a block's instance name, no member or variable has it.)
                                self.atomic_names.insert(first);
                            }
                        }
                    }
                    // A component of a vector (atomicMin(v.x, 2), possibly v[i].y / b.v.x): the vector is atomic.
                    let a0 = &args[0];
                    if let ExprKind::Member { base, name: mn } = &a0.kind {
                        if is_swizzle_char(mn) {
                            if let Some(v) = root_name(base) {
                                self.atomic_names.insert(v.clone());
                                if v.contains('.') {
                                    self.atomic_names.insert(v.split('.').nth(1).unwrap_or("").to_string());
                                }
                            }
                        }
                    }
                }
                if (name.starts_with("image") || name.starts_with("sparseImageLoad")) && RE_IMAGE_LOAD.is_match(name) && !args.is_empty() {
                    let r = root_name(&args[0]);
                    if let Some(r) = r {
                        if name == "imageLoad" || name == "sparseImageLoadARB" {
                            self.image_loads.insert(r);
                        }
                    }
                }
                if name == "imageStore" && !args.is_empty() {
                    if let Some(r) = root_name(&args[0]) {
                        self.image_stores.insert(r);
                    }
                }
                if name.starts_with("imageAtomic") && !args.is_empty() {
                    if let Some(r) = root_name(&args[0]) {
                        self.image_atomics.insert(r.clone());
                        self.image_loads.insert(r.clone());
                        self.image_stores.insert(r);
                    }
                }
                if ctor.is_none() {
                    for (i, a) in args.iter().enumerate() {
                        if let Some(r) = root_name(a) {
                            self.call_arg_roots.push(CallArgRoot { fn_: name.clone(), i, root: r });
                        }
                    }
                }
                for a in args {
                    self.prescan_expr(a);
                }
                if let Some(si) = subroutine_index {
                    self.prescan_expr(si);
                }
                if let Some(sis) = subroutine_indices {
                    for x in sis.iter().skip(1) {
                        self.prescan_expr(x);
                    }
                }
            }
            ExprKind::Unary { op, operand } | ExprKind::Postfix { op, operand } => {
                if op == "++" || op == "--" {
                    if let Some(r) = root_name(operand) {
                        self.written_roots.insert(r);
                    }
                }
                self.prescan_expr(operand);
            }
            ExprKind::Binary { left, right, .. } => {
                self.prescan_expr(left);
                self.prescan_expr(right);
            }
            ExprKind::Assign { target, value, .. } => {
                if let Some(r) = root_name(target) {
                    self.written_roots.insert(r);
                }
                self.prescan_expr(target);
                self.prescan_expr(value);
            }
            ExprKind::Ternary { cond, then, else_ } => {
                self.prescan_expr(cond);
                self.prescan_expr(then);
                self.prescan_expr(else_);
            }
            ExprKind::Sequence(es) => {
                for x in es {
                    self.prescan_expr(x);
                }
            }
            ExprKind::Length(op) => self.prescan_expr(op),
            ExprKind::Index { base, index } => {
                // Implicitly sized arrays (GLSL 1.10 §4.1.9): the largest constant index used.
                if let (ExprKind::Ident(bn), ExprKind::IntLit { value, .. }) = (&base.kind, &index.kind) {
                    let n = *value + 1;
                    if n > self.implicit_sizes.get(bn).copied().unwrap_or(0) {
                        self.implicit_sizes.insert(bn.clone(), n);
                    }
                }
                self.prescan_expr(base);
                self.prescan_expr(index);
            }
            ExprKind::Member { base, .. } => self.prescan_expr(base),
            ExprKind::InitList(es) => {
                for x in es {
                    self.prescan_expr(x);
                }
            }
            _ => {}
        }
    }

    fn prescan_stmt(&mut self, s: &Stmt) -> Result<()> {
        match &s.kind {
            StmtKind::Block(b) => {
                for x in &b.stmts {
                    self.prescan_stmt(x)?;
                }
            }
            StmtKind::Expr(e) => self.prescan_expr(e),
            StmtKind::Decl(d) => {
                for x in &d.declarators {
                    if let Some(i) = &x.init {
                        self.prescan_expr(i);
                    }
                }
                self.note_array_sizes(d)?;
            }
            StmtKind::If { cond, then, else_ } => {
                self.prescan_expr(cond);
                self.prescan_stmt(then)?;
                if let Some(e) = else_ {
                    self.prescan_stmt(e)?;
                }
            }
            StmtKind::For { init, cond, update, body } => {
                if let Some(i) = init {
                    self.prescan_stmt(i)?;
                }
                if let Some(c) = cond {
                    self.prescan_expr(match c {
                        Cond::Decl(d) => &d.init,
                        Cond::Expr(e) => e,
                    });
                }
                if let Some(u) = update {
                    self.prescan_expr(u);
                }
                self.prescan_stmt(body)?;
            }
            StmtKind::While { cond, body } => {
                self.prescan_expr(match cond {
                    Cond::Decl(d) => &d.init,
                    Cond::Expr(e) => e,
                });
                self.prescan_stmt(body)?;
            }
            StmtKind::DoWhile { body, cond } => {
                self.prescan_stmt(body)?;
                self.prescan_expr(cond);
            }
            StmtKind::Switch { expr, body } => {
                self.prescan_expr(expr);
                for x in body {
                    self.prescan_stmt(x)?;
                }
            }
            StmtKind::Return(e) => {
                if let Some(e) = e {
                    self.prescan_expr(e);
                }
            }
            StmtKind::Discard => self.has_discard = true,
            _ => {}
        }
        Ok(())
    }
}
