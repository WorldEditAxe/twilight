//! AST for GLSL 4.60 (core profile). Port of `src/glsl/ast.ts`. Produced by the parser, consumed by the translator.
//!
//! Differences from the TS: the tagged unions are enums; the `ty` annotation the TS translator stores on
//! expressions is not part of the AST (the Rust translator keeps its own side tables keyed by `Expr::id`);
//! `Expr::id` is unique per constructed expression (clones keep the id, mirroring shared TS nodes).

use indexmap::IndexSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::rc::Rc;

/// Process-wide (the engine compiles on short-lived worker threads; ids must stay unique across compiles).
static NEXT_EXPR_ID: AtomicU32 = AtomicU32::new(1);

#[derive(Clone, Debug)]
pub struct Expr {
    pub id: u32,
    pub line: i64,
    pub kind: ExprKind,
    /// Height of the tree rooted here (a leaf is 1): 1 + the maximum over the direct children. Computed at
    /// construction; the parser bounds it because every later pass recurses over the tree on the native stack.
    pub height: u32,
}

impl Expr {
    pub fn new(line: i64, kind: ExprKind) -> Expr {
        let id = NEXT_EXPR_ID.fetch_add(1, Ordering::Relaxed);
        let height = 1 + kind.child_height();
        Expr { id, line, kind, height }
    }
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Ident(String),
    /// `value` is the TS number (the unsigned 32-bit pattern); `big` the exact value of an `l` / `ul` literal.
    IntLit { value: i64, unsigned: bool, big: Option<i128> },
    FloatLit { value: f64, text: String, double: bool, half: bool },
    BoolLit(bool),
    Unary { op: String, operand: Box<Expr> },
    Postfix { op: String, operand: Box<Expr> },
    Binary { op: String, left: Box<Expr>, right: Box<Expr> },
    Assign { op: String, target: Box<Expr>, value: Box<Expr> },
    Ternary { cond: Box<Expr>, then: Box<Expr>, else_: Box<Expr> },
    Sequence(Vec<Expr>),
    /// `ctor` is set for a constructor; `subroutine_index(es)` for a call through a subroutine uniform array element.
    Call {
        name: String,
        ctor: Option<TypeSpec>,
        args: Vec<Expr>,
        subroutine_index: Option<Box<Expr>>,
        subroutine_indices: Option<Vec<Expr>>,
    },
    Length(Box<Expr>),
    Index { base: Box<Expr>, index: Box<Expr> },
    Member { base: Box<Expr>, name: String },
    InitList(Vec<Expr>),
}

impl ExprKind {
    /// Maximum height of the direct children (0 for a leaf).
    fn child_height(&self) -> u32 {
        fn m<'a>(it: impl IntoIterator<Item = &'a Expr>) -> u32 {
            it.into_iter().map(|e| e.height).max().unwrap_or(0)
        }
        match self {
            ExprKind::Ident(_) | ExprKind::IntLit { .. } | ExprKind::FloatLit { .. } | ExprKind::BoolLit(_) => 0,
            ExprKind::Unary { operand, .. } | ExprKind::Postfix { operand, .. } => operand.height,
            ExprKind::Binary { left, right, .. } => left.height.max(right.height),
            ExprKind::Assign { target, value, .. } => target.height.max(value.height),
            ExprKind::Ternary { cond, then, else_ } => cond.height.max(then.height).max(else_.height),
            ExprKind::Sequence(v) | ExprKind::InitList(v) => m(v),
            ExprKind::Call { ctor, args, subroutine_index, subroutine_indices, .. } => {
                let dims = ctor.iter().flat_map(|t| t.array_dims.iter().flatten());
                m(args).max(m(dims)).max(m(subroutine_index.iter().map(|b| &**b))).max(m(subroutine_indices.iter().flatten()))
            }
            ExprKind::Length(b) => b.height,
            ExprKind::Index { base, index } => base.height.max(index.height),
            ExprKind::Member { base, .. } => base.height,
        }
    }

    /// The TS `kind` spelling.
    pub fn kind_str(&self) -> &'static str {
        match self {
            ExprKind::Ident(_) => "Ident",
            ExprKind::IntLit { .. } => "IntLit",
            ExprKind::FloatLit { .. } => "FloatLit",
            ExprKind::BoolLit(_) => "BoolLit",
            ExprKind::Unary { .. } => "Unary",
            ExprKind::Postfix { .. } => "Postfix",
            ExprKind::Binary { .. } => "Binary",
            ExprKind::Assign { .. } => "Assign",
            ExprKind::Ternary { .. } => "Ternary",
            ExprKind::Sequence(_) => "Sequence",
            ExprKind::Call { .. } => "Call",
            ExprKind::Length(_) => "Length",
            ExprKind::Index { .. } => "Index",
            ExprKind::Member { .. } => "Member",
            ExprKind::InitList(_) => "InitList",
        }
    }
}

// ---------------------------------------------------------------------------
// Types and qualifiers (syntax)

#[derive(Clone, Debug)]
pub struct TypeSpec {
    pub line: i64,
    /// Builtin type name or struct name. For an inline struct definition this is the struct's name (may be generated).
    pub name: String,
    pub struct_def: Option<Rc<StructDef>>,
    /// Array dimensions written on the type itself, e.g. `float[3] x` (None = unsized `[]`).
    pub array_dims: Vec<Option<Expr>>,
    pub precision: Option<String>,
}

#[derive(Clone, Debug)]
pub struct StructDef {
    pub line: i64,
    pub name: String,
    pub members: Vec<MemberDecl>,
}

#[derive(Clone, Debug)]
pub struct MemberDeclarator {
    pub name: String,
    pub array_dims: Vec<Option<Expr>>,
    pub line: i64,
}

/// A member of a struct or interface block: `layout(...) qualifiers type a, b[2];`
#[derive(Clone, Debug)]
pub struct MemberDecl {
    pub line: i64,
    pub quals: Qualifiers,
    pub ty: TypeSpec,
    pub declarators: Vec<MemberDeclarator>,
}

#[derive(Clone, Debug)]
pub struct LayoutQualifier {
    pub name: String,
    pub value: Option<Expr>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageQualifier {
    Const,
    In,
    Out,
    Inout,
    Uniform,
    Buffer,
    Shared,
    Attribute,
    Varying,
}

impl StorageQualifier {
    pub fn as_str(self) -> &'static str {
        match self {
            StorageQualifier::Const => "const",
            StorageQualifier::In => "in",
            StorageQualifier::Out => "out",
            StorageQualifier::Inout => "inout",
            StorageQualifier::Uniform => "uniform",
            StorageQualifier::Buffer => "buffer",
            StorageQualifier::Shared => "shared",
            StorageQualifier::Attribute => "attribute",
            StorageQualifier::Varying => "varying",
        }
    }
    pub fn from_name(s: &str) -> Option<StorageQualifier> {
        Some(match s {
            "const" => StorageQualifier::Const,
            "in" => StorageQualifier::In,
            "out" => StorageQualifier::Out,
            "inout" => StorageQualifier::Inout,
            "uniform" => StorageQualifier::Uniform,
            "buffer" => StorageQualifier::Buffer,
            "shared" => StorageQualifier::Shared,
            "attribute" => StorageQualifier::Attribute,
            "varying" => StorageQualifier::Varying,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Smooth,
    Flat,
    Noperspective,
}

impl Interpolation {
    pub fn as_str(self) -> &'static str {
        match self {
            Interpolation::Smooth => "smooth",
            Interpolation::Flat => "flat",
            Interpolation::Noperspective => "noperspective",
        }
    }
    pub fn from_name(s: &str) -> Option<Interpolation> {
        Some(match s {
            "smooth" => Interpolation::Smooth,
            "flat" => Interpolation::Flat,
            "noperspective" => Interpolation::Noperspective,
            _ => return None,
        })
    }
}

/// TS `emptyQualifiers()` is `Qualifiers::default()`.
#[derive(Clone, Debug, Default)]
pub struct Qualifiers {
    pub storage: Option<StorageQualifier>,
    /// Auxiliary storage qualifiers.
    pub centroid: bool,
    pub sample: bool,
    pub patch: bool,
    pub interpolation: Option<Interpolation>,
    pub invariant: bool,
    pub precise: bool,
    pub precision: Option<String>,
    /// `const in` (only valid on function parameters).
    pub const_in: bool,
    pub memory: IndexSet<String>,
    pub layout: Vec<LayoutQualifier>,
    /// `subroutine` (empty list: subroutine type or subroutine uniform) or `subroutine(T1, T2)` (subroutine function).
    pub subroutine: Option<Vec<String>>,
    /// True if any qualifier at all was written (used to disambiguate declarations).
    pub any: bool,
}

// ---------------------------------------------------------------------------
// Declarations

#[derive(Clone, Debug)]
pub struct Declarator {
    pub line: i64,
    pub name: String,
    pub array_dims: Vec<Option<Expr>>,
    pub init: Option<Expr>,
}

#[derive(Clone, Debug)]
pub struct VarDecl {
    pub line: i64,
    pub quals: Qualifiers,
    pub ty: TypeSpec,
    pub declarators: Vec<Declarator>,
}

#[derive(Clone, Debug)]
pub struct BlockDecl {
    pub line: i64,
    pub quals: Qualifiers,
    pub block_name: String,
    pub members: Vec<MemberDecl>,
    pub instance_name: Option<String>,
    pub instance_dims: Vec<Option<Expr>>,
}

#[derive(Clone, Debug)]
pub struct ParamDecl {
    pub line: i64,
    pub quals: Qualifiers,
    pub ty: TypeSpec,
    pub name: Option<String>,
    pub array_dims: Vec<Option<Expr>>,
}

#[derive(Clone, Debug)]
pub struct FunctionDecl {
    pub line: i64,
    pub return_type: TypeSpec,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub body: Option<Block>,
    /// Qualifiers written before the return type (only `subroutine` is meaningful).
    pub quals: Option<Qualifiers>,
}

/// `layout(local_size_x = 8) in;`, `layout(std140) uniform;`, `invariant gl_Position;`, `precise x;`
#[derive(Clone, Debug)]
pub struct QualifierDecl {
    pub line: i64,
    pub quals: Qualifiers,
    pub names: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct PrecisionDecl {
    pub line: i64,
    pub precision: String,
    pub ty: TypeSpec,
}

#[derive(Clone, Debug)]
pub enum ExternalDecl {
    Var(VarDecl),
    Block(BlockDecl),
    Function(Rc<FunctionDecl>),
    Qualifier(QualifierDecl),
    Precision(PrecisionDecl),
}

#[derive(Clone, Debug)]
pub struct TranslationUnit {
    pub decls: Vec<ExternalDecl>,
}

// ---------------------------------------------------------------------------
// Statements

#[derive(Clone, Debug)]
pub struct Block {
    pub line: i64,
    pub stmts: Vec<Stmt>,
    /// false for the `precise x, y;` statement (an empty block that does not open a scope).
    pub scoped: bool,
    /// `precise x, y;` statement: the re-qualified names.
    pub precise: Option<Vec<String>>,
}

/// `while (bool b = f())` style condition declarations.
#[derive(Clone, Debug)]
pub struct CondDecl {
    pub line: i64,
    pub ty: TypeSpec,
    pub name: String,
    pub init: Expr,
}

#[derive(Clone, Debug)]
pub enum Cond {
    Expr(Expr),
    Decl(CondDecl),
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub line: i64,
    pub kind: StmtKind,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Block(Block),
    Expr(Expr),
    Decl(VarDecl),
    If { cond: Expr, then: Box<Stmt>, else_: Option<Box<Stmt>> },
    For { init: Option<Box<Stmt>>, cond: Option<Cond>, update: Option<Expr>, body: Box<Stmt> },
    While { cond: Cond, body: Box<Stmt> },
    DoWhile { body: Box<Stmt>, cond: Expr },
    Switch { expr: Expr, body: Vec<Stmt> },
    /// `None` = `default:`.
    Case(Option<Expr>),
    Break,
    Continue,
    Discard,
    Return(Option<Expr>),
    /// `precision` is a precision statement in a block.
    Empty { precision: Option<PrecisionDecl> },
}
