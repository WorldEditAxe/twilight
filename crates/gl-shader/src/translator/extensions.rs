//! Translator: layout qualifier values, extension checks, half / int64 / derivative / subgroup support, geometry
//! shader 4 units. Ports `src/glsl/translator/extensions.ts`.
#![allow(dead_code)]

use std::rc::Rc;

use crate::ast::{
    Block, BlockDecl, Cond, CondDecl, Declarator, Expr, ExprKind, ExternalDecl, FunctionDecl, LayoutQualifier, MemberDecl,
    MemberDeclarator, ParamDecl, PrecisionDecl, QualifierDecl, Qualifiers, Stmt, StmtKind, StorageQualifier, StructDef,
    TranslationUnit, TypeSpec, VarDecl,
};
use crate::error::{CompileError, Result};
use crate::fp64lib::fp64_helper;
use crate::linker::LOCK64_STRIPES;
use crate::types::{is_half_type, scalar_kind, GType, ScalarKind, UINT};

use super::base::Translator;
use super::base_types::DerivativeGroup;
use super::stage_types::{blend_support_bit, GsInput, GsOutput, ShaderStage};
use super::symbols::{Sym, VarSym, VarSymRef, EV};

/// Result of `layoutValue`: the TS `number | null | undefined`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutValue {
    /// `undefined`: the qualifier is absent.
    Undefined,
    /// `null`: present without a value (`layout(shared)`).
    Null,
    Value(i64),
}

impl LayoutValue {
    /// `v ?? null` / `v != null`: the value, if present with one.
    pub fn value(self) -> Option<i64> {
        match self {
            LayoutValue::Value(v) => Some(v),
            _ => None,
        }
    }
    /// `v !== undefined`.
    pub fn is_defined(self) -> bool {
        self != LayoutValue::Undefined
    }
}

/// `checkBinding` kind (TS `'sampler' | 'image' | 'atomic' | 'ubo' | 'ssbo'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Sampler,
    Image,
    Atomic,
    Ubo,
    Ssbo,
}

/// ARB_geometry_shader4 per-vertex inputs and the gl_PerVertex members they are (TS `IN`).
const GS4_IN: [(&str, &str); 10] = [
    ("gl_PositionIn", "gl_Position"),
    ("gl_PointSizeIn", "gl_PointSize"),
    ("gl_ClipVertexIn", "gl_ClipVertex"),
    ("gl_FrontColorIn", "gl_FrontColor"),
    ("gl_BackColorIn", "gl_BackColor"),
    ("gl_FrontSecondaryColorIn", "gl_FrontSecondaryColor"),
    ("gl_BackSecondaryColorIn", "gl_BackSecondaryColor"),
    ("gl_TexCoordIn", "gl_TexCoord"),
    ("gl_FogFragCoordIn", "gl_FogFragCoord"),
    ("gl_ClipDistanceIn", "gl_ClipDistance"),
];

fn gs4_in(name: &str) -> Option<&'static str> {
    GS4_IN.iter().find(|(n, _)| *n == name).map(|(_, m)| *m)
}

/// TS `IN_TYPE[name] ?? 'vec4'`.
fn gs4_in_type(name: &str) -> &'static str {
    match name {
        "gl_PointSizeIn" | "gl_FogFragCoordIn" | "gl_ClipDistanceIn" => "float",
        _ => "vec4",
    }
}

/// `sized` element of geometryShader4Unit: a per-vertex member redeclared with an inner array size.
struct Gs4Sized {
    name: String,
    ty: TypeSpec,
    n: Option<Expr>,
    line: i64,
}

/// The deep copy of geometryShader4Unit (the TS `map`): replaces gl_VerticesIn, gl_xxxIn[i], gl_xxxIn.length() and whole
/// gl_xxxIn arrays; every node is copied (fresh `Expr::id`s, like the fresh TS objects).
struct Gs4Map<'a> {
    verts: i64,
    sized: &'a [Gs4Sized],
}

impl Gs4Map<'_> {
    fn lit(&self, value: i64, line: i64) -> Expr {
        Expr::new(line, ExprKind::IntLit { value, unsigned: false, big: None })
    }

    fn member(&self, b: &str, i: Expr, line: i64) -> Expr {
        let base = Expr::new(line, ExprKind::Ident("gl_in".to_string()));
        let idx = Expr::new(line, ExprKind::Index { base: Box::new(base), index: Box::new(i) });
        Expr::new(line, ExprKind::Member { base: Box::new(idx), name: gs4_in(b).unwrap_or_default().to_string() })
    }

    fn opt_expr(&self, e: &Option<Expr>) -> Option<Expr> {
        e.as_ref().map(|e| self.expr(e))
    }

    fn exprs(&self, es: &[Expr]) -> Vec<Expr> {
        es.iter().map(|e| self.expr(e)).collect()
    }

    fn dims(&self, d: &[Option<Expr>]) -> Vec<Option<Expr>> {
        d.iter().map(|e| self.opt_expr(e)).collect()
    }

    fn expr(&self, o: &Expr) -> Expr {
        let line = o.line;
        match &o.kind {
            ExprKind::Ident(name) if name == "gl_VerticesIn" => return self.lit(self.verts, line),
            ExprKind::Index { base, index } => {
                if let ExprKind::Ident(n) = &base.kind {
                    if gs4_in(n).is_some() {
                        return self.member(n, self.expr(index), line);
                    }
                }
            }
            ExprKind::Length(operand) => {
                if let ExprKind::Ident(n) = &operand.kind {
                    if gs4_in(n).is_some() {
                        return self.lit(self.verts, line);
                    }
                }
            }
            ExprKind::Ident(name) if gs4_in(name).is_some() => {
                // The whole per-vertex array: an array constructor of the vertices' members.
                let inner = self.sized.iter().find(|x| Some(x.name.as_str()) == gs4_in(name));
                let mut dims = vec![Some(self.lit(self.verts, line))];
                if let Some(inner) = inner {
                    dims.push(inner.n.clone());
                }
                let ctor = TypeSpec { line, name: gs4_in_type(name).to_string(), struct_def: None, array_dims: dims, precision: None };
                // A member redeclared smaller than its storage (gl_ClipDistance is stored as 8) is rebuilt element-wise.
                let el = |v: i64| -> Expr {
                    let m = self.member(name, self.lit(v, line), line);
                    let Some(Some(Expr { kind: ExprKind::IntLit { value: cnt, .. }, .. })) = inner.map(|i| &i.n) else { return m };
                    let t = TypeSpec { line, name: ctor.name.clone(), struct_def: None, array_dims: vec![inner.and_then(|i| i.n.clone())], precision: None };
                    let args: Vec<Expr> = (0..*cnt)
                        .map(|j| Expr::new(line, ExprKind::Index { base: Box::new(m.clone()), index: Box::new(self.lit(j, line)) }))
                        .collect();
                    Expr::new(line, ExprKind::Call { name: t.name.clone(), ctor: Some(t), args, subroutine_index: None, subroutine_indices: None })
                };
                let args: Vec<Expr> = (0..self.verts).map(el).collect();
                return Expr::new(
                    line,
                    ExprKind::Call { name: ctor.name.clone(), ctor: Some(ctor), args, subroutine_index: None, subroutine_indices: None },
                );
            }
            _ => {}
        }
        let b = |e: &Expr| Box::new(self.expr(e));
        let kind = match &o.kind {
            ExprKind::Ident(_) | ExprKind::IntLit { .. } | ExprKind::FloatLit { .. } | ExprKind::BoolLit(_) => o.kind.clone(),
            ExprKind::Unary { op, operand } => ExprKind::Unary { op: op.clone(), operand: b(operand) },
            ExprKind::Postfix { op, operand } => ExprKind::Postfix { op: op.clone(), operand: b(operand) },
            ExprKind::Binary { op, left, right } => ExprKind::Binary { op: op.clone(), left: b(left), right: b(right) },
            ExprKind::Assign { op, target, value } => ExprKind::Assign { op: op.clone(), target: b(target), value: b(value) },
            ExprKind::Ternary { cond, then, else_ } => ExprKind::Ternary { cond: b(cond), then: b(then), else_: b(else_) },
            ExprKind::Sequence(es) => ExprKind::Sequence(self.exprs(es)),
            ExprKind::Call { name, ctor, args, subroutine_index, subroutine_indices } => ExprKind::Call {
                name: name.clone(),
                ctor: ctor.as_ref().map(|t| self.type_spec(t)),
                args: self.exprs(args),
                subroutine_index: subroutine_index.as_ref().map(|e| b(e)),
                subroutine_indices: subroutine_indices.as_ref().map(|v| self.exprs(v)),
            },
            ExprKind::Length(operand) => ExprKind::Length(b(operand)),
            ExprKind::Index { base, index } => ExprKind::Index { base: b(base), index: b(index) },
            ExprKind::Member { base, name } => ExprKind::Member { base: b(base), name: name.clone() },
            ExprKind::InitList(es) => ExprKind::InitList(self.exprs(es)),
        };
        Expr::new(line, kind)
    }

    fn type_spec(&self, t: &TypeSpec) -> TypeSpec {
        TypeSpec {
            line: t.line,
            name: t.name.clone(),
            struct_def: t.struct_def.as_ref().map(|sd| {
                Rc::new(StructDef { line: sd.line, name: sd.name.clone(), members: sd.members.iter().map(|m| self.member_decl(m)).collect() })
            }),
            array_dims: self.dims(&t.array_dims),
            precision: t.precision.clone(),
        }
    }

    fn quals(&self, q: &Qualifiers) -> Qualifiers {
        let mut r = q.clone();
        r.layout = q.layout.iter().map(|l| LayoutQualifier { name: l.name.clone(), value: self.opt_expr(&l.value) }).collect();
        r
    }

    fn member_decl(&self, m: &MemberDecl) -> MemberDecl {
        MemberDecl {
            line: m.line,
            quals: self.quals(&m.quals),
            ty: self.type_spec(&m.ty),
            declarators: m
                .declarators
                .iter()
                .map(|d| MemberDeclarator { name: d.name.clone(), array_dims: self.dims(&d.array_dims), line: d.line })
                .collect(),
        }
    }

    fn declarator(&self, d: &Declarator) -> Declarator {
        Declarator { line: d.line, name: d.name.clone(), array_dims: self.dims(&d.array_dims), init: self.opt_expr(&d.init) }
    }

    fn var_decl(&self, d: &VarDecl) -> VarDecl {
        VarDecl {
            line: d.line,
            quals: self.quals(&d.quals),
            ty: self.type_spec(&d.ty),
            declarators: d.declarators.iter().map(|x| self.declarator(x)).collect(),
        }
    }

    fn precision_decl(&self, p: &PrecisionDecl) -> PrecisionDecl {
        PrecisionDecl { line: p.line, precision: p.precision.clone(), ty: self.type_spec(&p.ty) }
    }

    fn cond(&self, c: &Cond) -> Cond {
        match c {
            Cond::Expr(e) => Cond::Expr(self.expr(e)),
            Cond::Decl(d) => Cond::Decl(CondDecl { line: d.line, ty: self.type_spec(&d.ty), name: d.name.clone(), init: self.expr(&d.init) }),
        }
    }

    fn block(&self, b: &Block) -> Block {
        Block { line: b.line, stmts: b.stmts.iter().map(|s| self.stmt(s)).collect(), scoped: b.scoped, precise: b.precise.clone() }
    }

    fn stmt(&self, s: &Stmt) -> Stmt {
        let kind = match &s.kind {
            StmtKind::Block(b) => StmtKind::Block(self.block(b)),
            StmtKind::Expr(e) => StmtKind::Expr(self.expr(e)),
            StmtKind::Decl(d) => StmtKind::Decl(self.var_decl(d)),
            StmtKind::If { cond, then, else_ } => {
                StmtKind::If { cond: self.expr(cond), then: Box::new(self.stmt(then)), else_: else_.as_ref().map(|e| Box::new(self.stmt(e))) }
            }
            StmtKind::For { init, cond, update, body } => StmtKind::For {
                init: init.as_ref().map(|i| Box::new(self.stmt(i))),
                cond: cond.as_ref().map(|c| self.cond(c)),
                update: self.opt_expr(update),
                body: Box::new(self.stmt(body)),
            },
            StmtKind::While { cond, body } => StmtKind::While { cond: self.cond(cond), body: Box::new(self.stmt(body)) },
            StmtKind::DoWhile { body, cond } => StmtKind::DoWhile { body: Box::new(self.stmt(body)), cond: self.expr(cond) },
            StmtKind::Switch { expr, body } => StmtKind::Switch { expr: self.expr(expr), body: body.iter().map(|x| self.stmt(x)).collect() },
            StmtKind::Case(e) => StmtKind::Case(self.opt_expr(e)),
            StmtKind::Break => StmtKind::Break,
            StmtKind::Continue => StmtKind::Continue,
            StmtKind::Discard => StmtKind::Discard,
            StmtKind::Return(e) => StmtKind::Return(self.opt_expr(e)),
            StmtKind::Empty { precision } => StmtKind::Empty { precision: precision.as_ref().map(|p| self.precision_decl(p)) },
        };
        Stmt { line: s.line, kind }
    }

    fn function_decl(&self, f: &FunctionDecl) -> FunctionDecl {
        FunctionDecl {
            line: f.line,
            return_type: self.type_spec(&f.return_type),
            name: f.name.clone(),
            params: f
                .params
                .iter()
                .map(|p| ParamDecl {
                    line: p.line,
                    quals: self.quals(&p.quals),
                    ty: self.type_spec(&p.ty),
                    name: p.name.clone(),
                    array_dims: self.dims(&p.array_dims),
                })
                .collect(),
            body: f.body.as_ref().map(|b| self.block(b)),
            quals: f.quals.as_ref().map(|q| self.quals(q)),
        }
    }

    fn external_decl(&self, d: &ExternalDecl) -> ExternalDecl {
        match d {
            ExternalDecl::Var(v) => ExternalDecl::Var(self.var_decl(v)),
            ExternalDecl::Block(b) => ExternalDecl::Block(BlockDecl {
                line: b.line,
                quals: self.quals(&b.quals),
                block_name: b.block_name.clone(),
                members: b.members.iter().map(|m| self.member_decl(m)).collect(),
                instance_name: b.instance_name.clone(),
                instance_dims: self.dims(&b.instance_dims),
            }),
            ExternalDecl::Function(f) => ExternalDecl::Function(Rc::new(self.function_decl(f))),
            ExternalDecl::Qualifier(q) => {
                ExternalDecl::Qualifier(QualifierDecl { line: q.line, quals: self.quals(&q.quals), names: q.names.clone() })
            }
            ExternalDecl::Precision(p) => ExternalDecl::Precision(self.precision_decl(p)),
        }
    }
}

/// The layout qualifiers that only apply to a stage's default `in` / `out` declaration: whether `name` is allowed in
/// this stage and direction (`None`: not such a qualifier). TS `where`.
fn decl_only_layout_ok(name: &str, st: ShaderStage, dir: Option<StorageQualifier>) -> Option<bool> {
    use ShaderStage::*;
    let dir_in = dir == Some(StorageQualifier::In);
    let dir_out = dir == Some(StorageQualifier::Out);
    Some(match name {
        "early_fragment_tests" | "post_depth_coverage" | "inner_coverage" => st == Fragment && dir_in,
        "num_views" => st == Vertex && dir_in,
        _ if blend_support_bit(name).is_some() => st == Fragment && dir_out,
        "local_size_x" | "local_size_y" | "local_size_z" | "derivative_group_quadsNV" | "derivative_group_linearNV"
        | "local_size_variable" => st == Compute && dir_in,
        "invocations" | "lines" | "lines_adjacency" | "triangles_adjacency" => st == Geometry && dir_in,
        "triangles" => (st == Geometry || st == TessEvaluation) && dir_in,
        "points" => st == Geometry && (dir_in || dir_out),
        "line_strip" | "triangle_strip" | "max_vertices" => st == Geometry && dir_out,
        "vertices" => st == TessControl && dir_out,
        "quads" | "isolines" | "equal_spacing" | "fractional_even_spacing" | "fractional_odd_spacing" | "cw" | "ccw"
        | "point_mode" => st == TessEvaluation && dir_in,
        _ => return None,
    })
}

impl Translator {
    /// Value of a layout qualifier; the last occurrence in a declaration wins (GLSL 4.60 section 4.4).
    pub(crate) fn layout_value(&mut self, q: &Qualifiers, name: &str) -> Result<LayoutValue> {
        for l in q.layout.iter().rev() {
            if l.name == name {
                let Some(value) = &l.value else { return Ok(LayoutValue::Null) };
                // Before GLSL 4.40 / ARB_enhanced_layouts (and in ESSL) location values are integer literals, not constant expressions.
                if name == "location"
                    && self.glsl_version() < 440
                    && !self.extension_enabled("GL_ARB_enhanced_layouts")
                    && !matches!(value.kind, ExprKind::IntLit { .. })
                {
                    return self.fail(value.line, format!("layout({name}) requires an integer literal before GLSL 4.40"));
                }
                let v = self.const_int(value, &format!("layout({name})"))?;
                if v < 0 && name != "xfb_stride" {
                    return self.fail(value.line, format!("layout({name}) must not be negative"));
                }
                return Ok(LayoutValue::Value(v));
            }
        }
        Ok(LayoutValue::Undefined)
    }

    /// Half float types and literals need GL_AMD_gpu_shader_half_float (WGSL f16).
    pub(crate) fn require_half(&mut self, line: i64) -> Result<()> {
        if !self.extension_enabled("GL_AMD_gpu_shader_half_float") {
            return self.fail(line, "half float types require GL_AMD_gpu_shader_half_float");
        }
        // Without 'shader-f16': f32 holding binary16 values (the linker spells f16 as f32), rounded after each operation.
        self.enables.insert(if self.half_emu() { "_f16emu" } else { "f16" }.to_string());
        Ok(())
    }

    /// WGSL of a half-typed value rounded to binary16 (emulation; native f16 values already are).
    pub(crate) fn half_round(&mut self, code: &str, t: &GType) -> Result<String> {
        if !self.half_emu() || !is_half_type(t) {
            return Ok(code.to_string());
        }
        let f = fp64_helper(self, "_w_hr")?.to_string();
        if matches!(t, GType::Scalar(_)) {
            return Ok(format!("{f}({code})"));
        }
        let n = match t {
            GType::Vector(_, n) => *n,
            GType::Matrix(m) => m.r,
            _ => 1,
        };
        let comps = (0..n).map(|i| format!("{f}(v[{i}])")).collect::<Vec<_>>().join(", ");
        let vf = self.helper(
            &format!("_w_hr{n}"),
            &format!("fn _w_hr{n}(v: vec{n}<f32>) -> vec{n}<f32> {{\n  return vec{n}<f32>({comps});\n}}"),
        );
        if matches!(t, GType::Vector(..)) {
            return Ok(format!("{vf}({code})"));
        }
        let GType::Matrix(m) = t else { return Ok(code.to_string()) };
        let (c, r) = (m.c, m.r);
        let cols = (0..c).map(|i| format!("{vf}(m[{i}])")).collect::<Vec<_>>().join(", ");
        let mf = self.helper(
            &format!("_w_hrm{c}x{r}"),
            &format!("fn _w_hrm{c}x{r}(m: mat{c}x{r}<f32>) -> mat{c}x{r}<f32> {{\n  return mat{c}x{r}<f32>({cols});\n}}"),
        );
        Ok(format!("{mf}({code})"))
    }

    /// 64-bit integer types and literals need GL_ARB_gpu_shader_int64 (or AMD_gpu_shader_int64).
    pub(crate) fn require_int64(&self, line: i64) -> Result<()> {
        if !self.extension_enabled("GL_ARB_gpu_shader_int64") && !self.extension_enabled("GL_AMD_gpu_shader_int64") {
            return self.fail(line, "64-bit integer types require GL_ARB_gpu_shader_int64");
        }
        Ok(())
    }

    /// WGSL code of gl_HelperInvocation in fragment shaders (atomic retry loops skip helper invocations), else None.
    pub(crate) fn helper_invocation_code(&mut self) -> Result<Option<String>> {
        if self.stage != ShaderStage::Fragment {
            return Ok(None);
        }
        match self.builtin_variable("gl_HelperInvocation", -1)? {
            Some(ev) => Ok(Some(ev.code)),
            None => Err(CompileError::internal("gl_HelperInvocation is not available")),
        }
    }

    /// The lock of a 64-bit atomic on the storage or shared variable `root` whose element is the reference `code`: a workgroup
    /// lock for shared variables, else a word of the lock buffer. Each buffer variable owns [`LOCK64_STRIPES`] words of it, and
    /// the word is picked by the indices in `code` (`let` lines for it go to `pre`), so atomics on different elements do not
    /// wait for each other (the same element always takes the same word).
    pub(crate) fn lock64(&mut self, root: Option<&VarSymRef>, code: &str, pre: &mut Vec<String>) -> String {
        if let Some(r) = root {
            if r.borrow().storage == super::symbols::Storage::Shared {
                let decl = "var<workgroup> _w_lock64s: atomic<u32>;";
                if !self.globals.iter().any(|g| g == decl) {
                    self.globals.push(decl.to_string());
                }
                return "_w_lock64s".to_string();
            }
        }
        self.enables.insert("_lock64".to_string());
        let mut h: u32 = 0;
        if let Some(r) = root {
            for c in r.borrow().name.encode_utf16() {
                h = h.wrapping_mul(31).wrapping_add(c as u32);
            }
        }
        let base = (h % 64) * LOCK64_STRIPES as u32;
        let groups = index_groups(code);
        if groups.is_empty() {
            return format!("_w_lock64g[{base}]");
        }
        let stripe = self.helper("_w_lock64_stripe", "fn _w_lock64_stripe(i: u32) -> u32 {\n  return (i ^ (i >> 7u)) & 127u;\n}");
        let mix = groups.iter().map(|g| format!("u32({g})")).reduce(|acc, g| format!("({acc} * 31u + {g})")).unwrap_or_default();
        let slot = self.fresh("ls");
        pre.push(format!("let {slot}: u32 = {base}u + {stripe}({mix});"));
        format!("_w_lock64g[{slot}]")
    }

    /// Whether the shader demotes invocations (the flag exists once a `demote` was translated or the frontend saw one).
    pub(crate) fn has_demoted_flag(&self) -> bool {
        self.globals.iter().any(|g| g == "var<private> _w_demoted: bool;")
    }

    /// Private flag set by `demote` (helperInvocationEXT of EXT_demote_to_helper_invocation).
    pub(crate) fn demoted_flag(&mut self) -> String {
        let decl = "var<private> _w_demoted: bool;";
        if !self.globals.iter().any(|g| g == decl) {
            self.globals.push(decl.to_string());
        }
        "_w_demoted".to_string()
    }

    /// The WGSL function `OpReadClockKHR` calls (SPV_KHR_shader_clock): a 64-bit count (low word first) that the host sets to the time
    /// of the submission in the state buffer and each invocation advances by one for every read, so that reads never go back, and by
    /// one for every iteration of a loop (the SPIR-V front end's `clock_used`): WGSL has no clock, and the count of the work the
    /// invocation did between two reads stands in for the time it took.
    pub(crate) fn clock_function(&mut self) -> Result<String> {
        if !self.vulkan_env() {
            return Err(CompileError::internal("the shader clock needs the Vulkan state buffer"));
        }
        // (Marks the stage: the draws and dispatches of a pipeline none of whose stages read the clock leave it out of the state buffer.)
        self.enables.insert("_clock".to_string());
        self.helper("_w_clock_ticks", "var<private> _w_clock_ticks: u32 = 0u;");
        self.helper(
            "_w_clock",
            "fn _w_clock() -> vec2<u32> {\n  _w_clock_ticks = _w_clock_ticks + 1u;\n  let low = vk_state.clock.x + _w_clock_ticks;\n  return vec2<u32>(low, vk_state.clock.y + select(0u, 1u, low < _w_clock_ticks));\n}",
        );
        Ok("_w_clock".to_string())
    }

    /// Quads need an even width and height, linear groups a multiple of four invocations (a compile-time error).
    pub(crate) fn check_derivative_group(&self, line: i64) -> Result<()> {
        let Some(g) = self.derivative_group else { return Ok(()) };
        if !self.workgroup_size_declared {
            return Ok(());
        }
        let [x, y, z] = self.workgroup_size;
        if g == DerivativeGroup::Quads && (x % 2 != 0 || y % 2 != 0) {
            return self.fail(line, "derivative_group_quadsNV requires an even local size in x and y");
        }
        if g == DerivativeGroup::Linear && (x * y * z) % 4 != 0 {
            return self.fail(line, "derivative_group_linearNV requires a multiple of four invocations");
        }
        Ok(())
    }

    /// Compute shaders differentiate when GL_NV_compute_shader_derivatives is enabled, or (SPIR-V) when they have a derivative group.
    pub(crate) fn compute_derivatives(&self) -> bool {
        self.stage == ShaderStage::Compute && (self.extension_enabled("GL_NV_compute_shader_derivatives") || self.derivative_group.is_some())
    }

    /// The group memory the invocations of a compute derivative group exchange values through (one vec4 of 32-bit words each),
    /// with the group, the local index and local id of the invocation and the index of the first invocation of its quad
    /// (2x2 in local x / y, or 4 consecutive local indices). `None` without a derivative group.
    fn derivative_exchange(&mut self) -> Result<Option<(DerivativeGroup, String, String, String)>> {
        let Some(group) = self.derivative_group else { return Ok(None) };
        let [sx, sy, sz] = if self.workgroup_size_declared { self.workgroup_size } else { [1024, 1, 1] };
        let decl = format!("var<workgroup> _w_dsh: array<vec4<f32>, {}>;", sx * sy * sz);
        if !self.globals.iter().any(|g| g.starts_with("var<workgroup> _w_dsh:")) {
            self.globals.push(decl);
        }
        let li = self.builtin_variable("gl_LocalInvocationIndex", -1)?.map(|e| e.code).unwrap_or_default();
        let lid = self.builtin_variable("gl_LocalInvocationID", -1)?.map(|e| e.code).unwrap_or_default();
        let first = if group == DerivativeGroup::Quads {
            format!("({li} - ({lid}.x & 1u) - ({lid}.y & 1u) * {sx}u)")
        } else {
            format!("({li} & ~3u)")
        };
        Ok(Some((group, li, lid, first)))
    }

    /// Derivative of a float scalar / vector in a compute shader (GL_NV_compute_shader_derivatives, SPV_KHR_compute_shader_derivatives):
    /// the values of the invocations of the quad are exchanged through workgroup memory (store, barrier, read, barrier:
    /// derivatives are in uniform control flow). Without a derivative group, zero. `axis` is 'x' or 'y'.
    pub(crate) fn compute_derivative(&mut self, v: &EV, axis: char, coarse: bool, pre: &mut Vec<String>) -> Result<EV> {
        let val = self.value(v)?.code;
        self.compute_derivative_of(&val, &v.ty, axis, coarse, pre)
    }

    /// `compute_derivative` of the WGSL expression `val` of type `t`.
    pub(crate) fn compute_derivative_of(&mut self, val: &str, t: &GType, axis: char, coarse: bool, pre: &mut Vec<String>) -> Result<EV> {
        let t = t.clone();
        let n = if let GType::Vector(_, n) = &t { *n as usize } else { 1 };
        let Some((group, li, lid, first)) = self.derivative_exchange()? else {
            return Ok(EV::new(format!("{}()", self.wgsl_type(&t)?), t));
        };
        let sx = if self.workgroup_size_declared { self.workgroup_size[0] } else { 1024 };
        let (i0, step);
        if group == DerivativeGroup::Quads {
            let qx = format!("({li} - ({lid}.x & 1u))");
            i0 = if axis == 'x' {
                if coarse { first } else { qx }
            } else if coarse {
                first
            } else {
                format!("({li} - ({lid}.y & 1u) * {sx}u)")
            };
            step = if axis == 'x' { "1u".to_string() } else { format!("{sx}u") };
        } else {
            i0 = if coarse {
                first
            } else if axis == 'x' {
                format!("({first} + ({li} & 2u))")
            } else {
                format!("({first} + ({li} & 1u))")
            };
            step = if axis == 'x' { "1u".to_string() } else { "2u".to_string() };
        }
        let pad = if n == 4 { val.to_string() } else { format!("vec4<f32>({val}{})", ", 0.0f".repeat(4 - n)) };
        let d = self.fresh("dd");
        let a = self.fresh("di");
        pre.push(format!("_w_dsh[{li}] = {pad};"));
        pre.push("workgroupBarrier();".to_string());
        pre.push(format!("let {a} = {i0};"));
        pre.push(format!("let {d} = _w_dsh[{a} + {step}] - _w_dsh[{a}];"));
        pre.push("workgroupBarrier();".to_string());
        let code = if n == 1 { format!("{d}.x") } else { format!("{d}.{}", &"xyzw"[..n]) };
        Ok(EV::new(code, t))
    }

    /// The value `v` has in the invocation of this quad whose place is `lane(own)` (places 0..3: x + 2 * y; `own` is this
    /// invocation's), in a compute shader with a derivative group: the quad operations (OpGroupNonUniformQuadBroadcast / QuadSwap)
    /// follow the group's quads, which are not the 4 consecutive invocations of the subgroup. `None` when there is no group or
    /// the value is not made of 32-bit words.
    pub(crate) fn compute_quad_read(&mut self, v: &EV, lane: &dyn Fn(&str) -> String, pre: &mut Vec<String>) -> Result<Option<EV>> {
        let t = v.ty.clone();
        let (n, k) = match (&t, scalar_kind(&t)) {
            (GType::Scalar(_), Some(k)) => (1usize, k),
            (GType::Vector(_, n), Some(k)) if *n <= 4 => (*n as usize, k),
            _ => return Ok(None),
        };
        if !matches!(k, ScalarKind::Float | ScalarKind::Int | ScalarKind::Uint | ScalarKind::Bool) {
            return Ok(None);
        }
        let Some((group, li, lid, first)) = self.derivative_exchange()? else { return Ok(None) };
        let sx = if self.workgroup_size_declared { self.workgroup_size[0] } else { 1024 };
        let own = if group == DerivativeGroup::Quads { format!("(({lid}.x & 1u) + ({lid}.y & 1u) * 2u)") } else { format!("({li} & 3u)") };
        let from = lane(&own);
        let place = if group == DerivativeGroup::Quads { format!("(({from} & 1u) + ({from} >> 1u) * {sx}u)") } else { from };
        let val = self.value(v)?.code;
        let words = |ty: &str| if n == 1 { ty.to_string() } else { format!("vec{n}<{ty}>") };
        // The words of the value: floats as they are, the other kinds as their bits.
        let bits = match k {
            ScalarKind::Float => val,
            ScalarKind::Bool => format!("bitcast<{}>(select({u}(0u), {u}(1u), {val}))", words("f32"), u = words("u32")),
            _ => format!("bitcast<{}>({val})", words("f32")),
        };
        let pad = if n == 4 { bits } else { format!("vec4<f32>({bits}{})", ", 0.0f".repeat(4 - n)) };
        let src = self.fresh("qi");
        let got = self.fresh("qv");
        pre.push(format!("_w_dsh[{li}] = {pad};"));
        pre.push("workgroupBarrier();".to_string());
        pre.push(format!("let {src} = {first} + {place};"));
        pre.push(format!("let {got} = _w_dsh[{src}];"));
        pre.push("workgroupBarrier();".to_string());
        let read = if n == 1 { format!("{got}.x") } else { format!("{got}.{}", &"xyzw"[..n]) };
        let code = match k {
            ScalarKind::Float => read,
            ScalarKind::Bool => format!("(bitcast<{u}>({read}) != {u}(0u))", u = words("u32")),
            _ => format!("bitcast<{}>({read})", self.wgsl_type(&t)?),
        };
        Ok(Some(EV::new(code, t)))
    }

    /// The shader uses WGSL subgroup operations (GL_ARB_shader_ballot).
    pub(crate) fn use_subgroups(&mut self) {
        // (Emulated subgroups have no WGSL subgroup builtin in them: see `subgroup_emu`.)
        if !self.sg_emulated() {
            self.enables.insert("subgroups".to_string());
        }
        for n in ["gl_SubGroupInvocationARB", "gl_SubGroupSizeARB"] {
            if !self.scopes[0].syms.contains_key(n) {
                self.globals.push(format!("var<private> {n}: u32;"));
                let mut sym = VarSym::new(n, UINT, super::symbols::Storage::Builtin, n);
                sym.readonly = true;
                self.scopes[0].syms.insert(n.to_string(), Sym::Var(sym.into_ref()));
            }
            self.builtin_inputs.insert(n.to_string());
        }
    }

    /// ARB_geometry_shader4 shader object as a GLSL 1.50 one: the input / output primitives and vertex count of the
    /// program parameters (options.geometry4) become layout declarations, gl_VerticesIn their vertex count, and the
    /// per-vertex inputs gl_PositionIn[i], gl_TexCoordIn[i][j], ... members of gl_in[i]. Redeclarations of those
    /// inputs (to size gl_TexCoordIn) become the gl_in block redeclaration of the members.
    pub(crate) fn geometry_shader4_unit(&mut self, u: &Rc<TranslationUnit>) -> Result<Rc<TranslationUnit>> {
        // Compiling the shader object (no program parameters yet): the input primitive is left open, so per-vertex
        // array sizes and constant indices are checked when the program links (with its parameters).
        let (g_input, g_output, g_max_vertices): (Option<GsInput>, GsOutput, i64) = match &self.opts.geometry4 {
            Some(g) => (Some(g.input), g.output, g.max_vertices),
            None => (None, GsOutput::TriangleStrip, 1),
        };
        let mut verts: i64 = match g_input {
            Some(GsInput::Points) => 1,
            Some(GsInput::Lines) => 2,
            Some(GsInput::LinesAdjacency) => 4,
            Some(GsInput::Triangles) => 3,
            Some(GsInput::TrianglesAdjacency) => 6,
            None => self.opts.geometry4_vertices_in.unwrap_or(6),
        };
        if g_input.is_none() {
            // Compiled alone: the vertex count of the first explicitly sized input (as the translator sizes gl_in).
            for d in &u.decls {
                let ExternalDecl::Var(d) = d else { continue };
                if d.quals.storage != Some(StorageQualifier::In) {
                    continue;
                }
                let x = d.declarators.first();
                let outer = d.ty.array_dims.first().and_then(|e| e.as_ref()).or_else(|| x.and_then(|x| x.array_dims.first()).and_then(|e| e.as_ref()));
                if let Some(Expr { kind: ExprKind::IntLit { value, .. }, .. }) = outer {
                    verts = *value;
                    break;
                }
            }
        }
        let is_redecl = |d: &ExternalDecl| -> bool {
            matches!(d, ExternalDecl::Var(v) if v.declarators.iter().all(|x| gs4_in(&x.name).is_some()))
        };
        let mut sized: Vec<Gs4Sized> = Vec::new();
        for d in &u.decls {
            // `varying in vec4 gl_TexCoordIn[][2];`: the size of the per-vertex member.
            if !is_redecl(d) {
                continue;
            }
            let ExternalDecl::Var(d) = d else { continue };
            for x in &d.declarators {
                let dims: Vec<&Option<Expr>> = d.ty.array_dims.iter().chain(x.array_dims.iter()).collect();
                let mapper = Gs4Map { verts, sized: &sized };
                if dims.len() >= 2 {
                    let n = mapper.opt_expr(dims[dims.len() - 1]);
                    let mut ty = d.ty.clone();
                    ty.array_dims = Vec::new();
                    let name = gs4_in(&x.name).unwrap_or_default().to_string();
                    sized.push(Gs4Sized { name, ty, n, line: d.line });
                }
                let mapper = Gs4Map { verts, sized: &sized };
                let outer = if dims.is_empty() { None } else { mapper.opt_expr(dims[0]) };
                if g_input.is_some() {
                    if let Some(Expr { kind: ExprKind::IntLit { value, .. }, .. }) = &outer {
                        if *value != verts {
                            return self.fail(
                                d.line,
                                format!("'{}' size {value} does not match the input primitive ({verts} vertices)", x.name),
                            );
                        }
                    }
                }
            }
        }
        let mapper = Gs4Map { verts, sized: &sized };
        let decls: Vec<ExternalDecl> = u.decls.iter().filter(|d| !is_redecl(d)).map(|d| mapper.external_decl(d)).collect();
        let line = 0;
        let q = |storage: StorageQualifier, layout: Vec<LayoutQualifier>| -> Qualifiers {
            Qualifiers { storage: Some(storage), layout, any: true, ..Qualifiers::default() }
        };
        let mut pre: Vec<ExternalDecl> = vec![ExternalDecl::Qualifier(QualifierDecl {
            line,
            quals: q(
                StorageQualifier::Out,
                vec![
                    LayoutQualifier { name: g_output.as_str().to_string(), value: None },
                    LayoutQualifier { name: "max_vertices".to_string(), value: Some(mapper.lit(g_max_vertices, line)) },
                ],
            ),
            names: Vec::new(),
        })];
        if let Some(input) = g_input {
            pre.insert(
                0,
                ExternalDecl::Qualifier(QualifierDecl {
                    line,
                    quals: q(StorageQualifier::In, vec![LayoutQualifier { name: input.as_str().to_string(), value: None }]),
                    names: Vec::new(),
                }),
            );
        }
        if !sized.is_empty() {
            let mdecl = |ty: &str, name: &str| -> MemberDecl {
                MemberDecl {
                    line,
                    quals: Qualifiers::default(),
                    ty: TypeSpec { line, name: ty.to_string(), struct_def: None, array_dims: Vec::new(), precision: None },
                    declarators: vec![MemberDeclarator { name: name.to_string(), array_dims: Vec::new(), line }],
                }
            };
            let mut members = vec![mdecl("vec4", "gl_Position"), mdecl("float", "gl_PointSize")];
            if self.compat {
                for n in ["gl_ClipVertex", "gl_FrontColor", "gl_BackColor", "gl_FrontSecondaryColor", "gl_BackSecondaryColor"] {
                    members.push(mdecl("vec4", n));
                }
                members.push(mdecl("float", "gl_FogFragCoord"));
            }
            for s in &sized {
                members.push(MemberDecl {
                    line: s.line,
                    quals: Qualifiers::default(),
                    ty: s.ty.clone(),
                    declarators: vec![MemberDeclarator { name: s.name.clone(), array_dims: vec![s.n.clone()], line: s.line }],
                });
            }
            pre.push(ExternalDecl::Block(BlockDecl {
                line,
                quals: q(StorageQualifier::In, Vec::new()),
                block_name: "gl_PerVertex".to_string(),
                members,
                instance_name: Some("gl_in".to_string()),
                instance_dims: vec![None],
            }));
        }
        pre.extend(decls);
        Ok(Rc::new(TranslationUnit { decls: pre }))
    }

    /// GL_ARB_geometry_shader4 / GL_EXT_geometry_shader4 enabled in a geometry shader.
    pub(crate) fn geometry_shader4(&self) -> bool {
        self.es_version == 0
            && self.stage == ShaderStage::Geometry
            && (self.extension_enabled("GL_ARB_geometry_shader4") || self.extension_enabled("GL_EXT_geometry_shader4"))
    }

    /// GL_EXT_gpu_shader4 enabled in a desktop GLSL 1.10 / 1.20 shader (its GLSL 1.30 features).
    pub(crate) fn gpu_shader4(&self) -> bool {
        self.es_version == 0 && self.extension_enabled("GL_EXT_gpu_shader4")
    }

    /// `#extension` enabled (enable / require / warn), directly or by `all`.
    pub fn extension_enabled(&self, name: &str) -> bool {
        let on = |n: &str| {
            let b = self.glsl_extensions.get(n).or_else(|| self.glsl_extensions.get("all"));
            matches!(b.map(|s| s.as_str()), Some("enable" | "require" | "warn"))
        };
        // GL_NV_bindless_texture is GL_ARB_bindless_texture's language (its handle types and layouts).
        on(name) || (name == "GL_ARB_bindless_texture" && self.glsl_extensions.contains_key("GL_NV_bindless_texture") && on("GL_NV_bindless_texture"))
    }

    /// GLSL 4.60 §4.4.5-6: a binding must be non-negative and every bound element below the binding point limit.
    pub(crate) fn check_binding(&self, binding: Option<i64>, count: i64, kind: BindingKind, line: i64) -> Result<()> {
        let Some(binding) = binding else { return Ok(()) };
        let c = |name: &str| self.opts.constants.as_ref().and_then(|c| c.get(name)).copied();
        let max = match kind {
            BindingKind::Sampler => self.builtin_limit("gl_MaxCombinedTextureImageUnits"),
            BindingKind::Image => self.builtin_limit("gl_MaxImageUnits"),
            BindingKind::Atomic => self.builtin_limit("gl_MaxAtomicCounterBindings"),
            BindingKind::Ubo => c("_maxUniformBufferBindings").unwrap_or(84),
            BindingKind::Ssbo => c("_maxShaderStorageBufferBindings").unwrap_or(16),
        };
        if binding < 0 {
            return self.fail(line, "layout(binding) must be non-negative");
        }
        if binding + count.max(1) > max {
            return self.fail(line, format!("layout(binding = {binding}) exceeds the number of binding points ({max})"));
        }
        Ok(())
    }

    pub(crate) fn has_layout(&self, q: &Qualifiers, name: &str) -> bool {
        q.layout.iter().any(|l| l.name == name)
    }

    /// Layout qualifiers that only apply to a stage's default `in` / `out` declaration (GLSL 4.60 sections
    /// 4.4.1.1-4.4.2.4): rejected on variables and blocks, and in other stages or directions.
    pub(crate) fn check_decl_only_layouts(&mut self, q: &Qualifiers, line: i64, is_qualifier_decl: bool) -> Result<()> {
        let st = self.stage;
        let dir = q.storage;
        // Before GLSL 4.20 (GL_ARB_shading_language_420pack / GL_ARB_enhanced_layouts) a layout qualifier name
        // may appear only once in a declaration.
        if self.es_version == 0
            && self.version < 420
            && !self.extension_enabled("GL_ARB_shading_language_420pack")
            && !self.extension_enabled("GL_ARB_enhanced_layouts")
        {
            let mut seen: Vec<&str> = Vec::new();
            for l in &q.layout {
                // (ARB_shader_atomic_counters declarations repeat binding / offset, the last one counting, as Mesa
                // accepts: piglit arb_shader_atomic_counters active-counters.)
                let ac_repeat = (l.name == "binding" || l.name == "offset") && self.extension_enabled("GL_ARB_shader_atomic_counters");
                if seen.contains(&l.name.as_str()) && !ac_repeat {
                    return self.fail(line, format!("layout({}) is specified more than once", l.name));
                }
                seen.push(&l.name);
            }
        }
        if q.layout.iter().any(|l| l.name == "stream") {
            if !(st == ShaderStage::Geometry && dir == Some(StorageQualifier::Out)) {
                return self.fail(line, "layout(stream) only applies to geometry shader outputs");
            }
            let v = self.layout_value(q, "stream")?.value().unwrap_or(0);
            if v >= 4 {
                return self.fail(line, "layout(stream) exceeds GL_MAX_VERTEX_STREAMS");
            }
        }
        for l in &q.layout {
            let Some(ok) = decl_only_layout_ok(&l.name, st, dir) else { continue };
            if !is_qualifier_decl {
                return self.fail(
                    line,
                    format!("layout({}) is only allowed on a default '{}' declaration", l.name, if dir == Some(StorageQualifier::Out) { "out" } else { "in" }),
                );
            }
            if !ok {
                return self.fail(
                    line,
                    format!(
                        "layout({}) is not allowed on '{}' in a {} shader",
                        l.name,
                        dir.map_or("", |d| d.as_str()),
                        st.as_str().replacen('_', " ", 1)
                    ),
                );
            }
        }
        Ok(())
    }

    /// Size of a geometry shader input array: unsized ones take the input primitive's vertex count (declared
    /// before or after them); sized ones must match it and each other (GLSL 4.60 section 4.3.4).
    pub(crate) fn gs_input_size(&mut self, n: i64, name: &str, line: i64) -> Result<i64> {
        let verts = self.gs_declared_verts.or(self.gs_first_input_size);
        if n >= 0 {
            if let Some(dv) = self.gs_declared_verts {
                if n != dv {
                    return self.fail(line, format!("geometry shader input '{name}' size {n} does not match the input primitive ({dv} vertices)"));
                }
            }
            if let Some(fi) = self.gs_first_input_size {
                if n != fi {
                    return self.fail(line, format!("geometry shader input '{name}' size {n} does not match the other inputs ({fi})"));
                }
            }
            if self.gs_first_input_size.is_none() {
                self.gs_first_input_size = Some(n);
            }
            return Ok(n);
        }
        self.gs_unsized_inputs.insert(name.to_string());
        // Without an input layout in this shader object the size comes from another one at link time: compiled
        // alone, any index up to the largest primitive is accepted (a program without any input layout fails to link).
        Ok(verts.unwrap_or(6))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decl_only_layouts_by_stage_and_direction() {
        let i = Some(StorageQualifier::In);
        let o = Some(StorageQualifier::Out);
        assert_eq!(decl_only_layout_ok("local_size_x", ShaderStage::Compute, i), Some(true));
        assert_eq!(decl_only_layout_ok("local_size_x", ShaderStage::Fragment, i), Some(false));
        assert_eq!(decl_only_layout_ok("points", ShaderStage::Geometry, o), Some(true));
        assert_eq!(decl_only_layout_ok("triangles", ShaderStage::TessEvaluation, i), Some(true));
        assert_eq!(decl_only_layout_ok("triangles", ShaderStage::TessEvaluation, o), Some(false));
        assert_eq!(decl_only_layout_ok("blend_support_all_equations", ShaderStage::Fragment, o), Some(true));
        assert_eq!(decl_only_layout_ok("location", ShaderStage::Fragment, o), None);
    }

    #[test]
    fn geometry_shader4_names() {
        assert_eq!(gs4_in("gl_PositionIn"), Some("gl_Position"));
        assert_eq!(gs4_in("gl_Position"), None);
        assert_eq!(gs4_in_type("gl_FogFragCoordIn"), "float");
        assert_eq!(gs4_in_type("gl_TexCoordIn"), "vec4");
    }
}

/// The text of the top-level `[...]` groups of the reference `code`, in order (`a.b[i].c[j + 1]` gives `i` and `j + 1`).
fn index_groups(code: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, c) in code.char_indices() {
        match c {
            '[' => {
                if depth == 0 {
                    start = i + 1;
                }
                depth += 1;
            }
            ']' if depth > 0 => {
                depth -= 1;
                if depth == 0 && i > start {
                    out.push(&code[start..i]);
                }
            }
            _ => {}
        }
    }
    out
}
