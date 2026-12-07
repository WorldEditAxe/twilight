//! ARB_vertex_program / ARB_fragment_program programs (parse.rs) as compatibility GLSL. The program's state bindings are
//! the built-in uniforms of the compatibility profile (gl_ModelViewMatrix, gl_LightSource[], gl_Fog, ...), its attributes
//! and results the built-in attributes and varyings, so that a program combines with fixed-function processing of the
//! other stage through the built-in varyings. Environment and local parameters are the uniform arrays _arb_env[] and
//! _arb_local[], program matrices _arb_progmat[] (four per matrix: plain, inverse, transpose, inverse transpose); the
//! context fills them at draw time. Ports `src/gl/arbprogram/glsl.ts`.

use super::parse_tables::NV_LIMITS;
use super::parse_types::*;
use crate::error::{CompileError, Result};
use crate::jsnum;
use indexmap::IndexMap;
use std::collections::{BTreeSet, HashMap, HashSet};

const C: [char; 4] = ['x', 'y', 'z', 'w'];

fn num(x: f64) -> String {
    if x.is_nan() {
        return "(0.0 / 0.0)".into();
    }
    if !x.is_finite() {
        return if x > 0.0 { "(1.0 / 0.0)".into() } else { "(-1.0 / 0.0)".into() };
    }
    let f = jsnum::fround(x);
    let mut s = jsnum::fmt(f);
    if !s.contains(['.', 'e']) {
        s.push_str(".0");
    }
    if s.contains('e') && !s.split('e').next().unwrap_or("").contains('.') {
        s = s.replacen('e', ".0e", 1);
    }
    s
}

fn param_expr(v: &ParamValue) -> String {
    match v {
        ParamValue::Const(c) => format!("vec4({})", c.iter().map(|&x| num(x)).collect::<Vec<_>>().join(", ")),
        ParamValue::Env(i) => format!("_arb_env[{}]", i),
        ParamValue::Local(i) => format!("_arb_local[{}]", i),
        ParamValue::State { expr, .. } => expr.clone(),
    }
}

/// Names of the GLSL variables / arrays of the program's declarations.
fn temp_name(n: &str) -> String {
    format!("t_{}", n)
}
fn addr_name(n: &str) -> String {
    format!("a_{}", n)
}
fn arr_name(n: &str) -> String {
    format!("p_{}", n)
}

#[derive(Clone, Debug)]
pub struct ArbGLSL {
    pub source: String,
    /// Uniform array sizes declared (0: not declared).
    pub env_size: usize,
    pub local_size: usize,
    pub prog_matrices: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ArbGLSLOptions {
    /// Units of SHADOW targets whose texture is not a depth texture: sampled without comparison (as AMD / NVIDIA / Mesa).
    pub plain_shadow_units: Option<HashSet<usize>>,
}

/// How a parameter array is accessed (the closures of the TS `arrayAccess` map).
enum ArrayAccess {
    /// A slice of the env / local uniform array.
    Slice { u: &'static str, base: usize, len: usize },
    /// A non-relative array: its entries.
    Entries(Vec<ParamValue>),
    /// A local array.
    Local { name: String, len: usize },
}

impl ArrayAccess {
    fn access(&self, idx: &str, ci: Option<usize>) -> Result<String> {
        Ok(match self {
            ArrayAccess::Slice { u, base, len } => match ci {
                Some(ci) => format!("{}[{}]", u, base + ci),
                None => format!("{}[clamp({} + ({}), 0, {})]", u, base, idx, base + len - 1),
            },
            ArrayAccess::Entries(e) => match ci.and_then(|ci| e.get(ci)) {
                Some(v) => param_expr(v),
                None => return Err(CompileError::internal("parameter array index out of range")),
            },
            ArrayAccess::Local { name, len } => match ci {
                Some(ci) => format!("{}[{}]", arr_name(name), ci),
                None => format!("{}[clamp({}, 0, {})]", arr_name(name), idx, len - 1),
            },
        })
    }
}

fn plain(unit: usize, target: TexTarget, opts: &ArbGLSLOptions) -> TexTarget {
    if target.is_shadow() && opts.plain_shadow_units.as_ref().is_some_and(|s| s.contains(&unit)) {
        match target {
            TexTarget::Shadow1D => TexTarget::T1D,
            TexTarget::Shadow2D => TexTarget::T2D,
            _ => TexTarget::Rect,
        }
    } else {
        target
    }
}

fn sampler_type(t: TexTarget) -> &'static str {
    match t {
        TexTarget::T1D => "sampler1D",
        TexTarget::T2D => "sampler2D",
        TexTarget::T3D => "sampler3D",
        TexTarget::Cube => "samplerCube",
        TexTarget::Rect => "sampler2DRect",
        TexTarget::Shadow1D => "sampler1DShadow",
        TexTarget::Shadow2D => "sampler2DShadow",
        TexTarget::ShadowRect => "sampler2DRectShadow",
    }
}

fn tex_expr(fp: bool, opts: &ArbGLSLOptions, ins: &Instr, a: &str, d: &[String]) -> Result<String> {
    let tex = ins.tex.ok_or_else(|| CompileError::internal("texture instruction without a target"))?;
    let unit = tex.unit;
    let target = plain(unit, tex.target, opts);
    let s = format!("_arb_tex{}", unit);
    let op = ins.op.as_str();
    // Vertex programs (NV_vertex_program3): no implicit derivatives; TXB / TXL give the level of detail in .w.
    if !fp || op == "TXL" || op == "TXD" {
        let lod = if op == "TXB" || op == "TXL" { format!("({}).w", a) } else { "0.0".to_string() };
        let shadow = target.is_shadow();
        let coord = match target {
            TexTarget::T1D => format!("({}).x", a),
            TexTarget::T2D | TexTarget::Rect => format!("({}).xy", a),
            TexTarget::Shadow1D => format!("vec3(({a}).x, 0.0, ({a}).z)", a = a),
            _ => format!("({}).xyz", a),
        };
        let dd = |e: &str| match target {
            TexTarget::T1D | TexTarget::Shadow1D => format!("({}).x", e),
            TexTarget::T3D | TexTarget::Cube => format!("({}).xyz", e),
            _ => format!("({}).xy", e),
        };
        let rect = target == TexTarget::Rect || target == TexTarget::ShadowRect;
        let e = if op == "TXD" {
            let d0 = d.first().map_or("undefined".to_string(), |x| dd(x));
            let d1 = d.get(1).map_or("undefined".to_string(), |x| dd(x));
            format!("textureGrad({}, {}, {}, {})", s, coord, d0, d1)
        } else if op == "TXP" && target != TexTarget::Cube {
            let pc = match target {
                TexTarget::T1D => format!("({}).xw", a),
                TexTarget::T2D | TexTarget::Rect => format!("({}).xyw", a),
                _ => format!("({})", a),
            };
            if rect {
                format!("textureProj({}, {})", s, pc)
            } else {
                format!("textureProjLod({}, {}, 0.0)", s, pc)
            }
        } else if rect {
            format!("texture({}, {})", s, coord)
        } else {
            format!("textureLod({}, {}, {})", s, coord, lod)
        };
        return Ok(if shadow { format!("vec4(vec3({}), 1.0)", e) } else { e });
    }
    let bias = if op == "TXB" { format!(", ({}).w", a) } else { String::new() };
    let txp = op == "TXP";
    Ok(match target {
        TexTarget::T1D => if txp { format!("texture1DProj({}, {})", s, a) } else { format!("texture1D({}, ({}).x{})", s, a, bias) },
        TexTarget::T2D => if txp { format!("texture2DProj({}, {})", s, a) } else { format!("texture2D({}, ({}).xy{})", s, a, bias) },
        TexTarget::T3D => if txp { format!("texture3DProj({}, {})", s, a) } else { format!("texture3D({}, ({}).xyz{})", s, a, bias) },
        TexTarget::Cube => format!("textureCube({}, ({}).xyz{})", s, a, bias),
        TexTarget::Rect => if txp { format!("texture2DRectProj({}, {})", s, a) } else { format!("texture2DRect({}, ({}).xy)", s, a) },
        TexTarget::Shadow1D => if txp { format!("shadow1DProj({}, {})", s, a) } else { format!("shadow1D({}, ({}).xyz{})", s, a, bias) },
        TexTarget::Shadow2D => if txp { format!("shadow2DProj({}, {})", s, a) } else { format!("shadow2D({}, ({}).xyz{})", s, a, bias) },
        TexTarget::ShadowRect => if txp { format!("shadow2DRectProj({}, {})", s, a) } else { format!("shadow2DRect({}, ({}).xyz)", s, a) },
    })
}

/// The components of a condition test that pass (bvec4).
fn cond_expr(c: &CondTest) -> String {
    let sw = if c.swz == [0, 1, 2, 3] { String::new() } else { format!(".{}", c.swz.iter().map(|&i| C[i]).collect::<String>()) };
    let v = format!("_cc{}{}", c.reg, sw);
    match c.test.as_str() {
        "EQ" => format!("equal({}, vec4(0.0))", v),
        "NE" => format!("notEqual({}, vec4(0.0))", v),
        "LT" => format!("lessThan({}, vec4(0.0))", v),
        "LE" => format!("lessThanEqual({}, vec4(0.0))", v),
        "GT" => format!("greaterThan({}, vec4(0.0))", v),
        "GE" => format!("greaterThanEqual({}, vec4(0.0))", v),
        "TR" => "bvec4(true)".into(),
        _ => "bvec4(false)".into(),
    }
}

struct Gen {
    arrays: HashMap<String, ArrayAccess>,
    prog_matrices: bool,
}

impl Gen {
    fn note_value(&mut self, v: &ParamValue) {
        if let ParamValue::State { expr, .. } = v {
            if expr.contains("_arb_progmat") {
                self.prog_matrices = true;
            }
        }
    }

    fn operand_expr(&mut self, s: &Src) -> Result<String> {
        Ok(match &s.op {
            Operand::Temp(n) => temp_name(n),
            Operand::Attrib { expr, .. } => expr.clone(),
            Operand::Param(v) => {
                self.note_value(v);
                param_expr(v)
            }
            Operand::Array { arr, index } => self.access(&arr.borrow().name, "", Some(*index))?,
            Operand::Rel { arr, addr, comp, offset } => {
                let off = if *offset != 0 {
                    if *offset > 0 { format!(" + {}", offset) } else { format!(" - {}", -offset) }
                } else {
                    String::new()
                };
                self.access(&arr.borrow().name, &format!("{}.{}{}", addr_name(addr), C[*comp], off), None)?
            }
            Operand::Addr(n) => addr_name(n),
        })
    }

    fn access(&self, name: &str, idx: &str, ci: Option<usize>) -> Result<String> {
        match self.arrays.get(name) {
            Some(a) => a.access(idx, ci),
            None => Err(CompileError::internal(format!("undeclared parameter array {}", name))),
        }
    }

    /// Swizzle, then absolute value (NV options), then negation.
    fn src(&mut self, s: &Src) -> Result<String> {
        let mut e = self.operand_expr(s)?;
        if s.swz != [0, 1, 2, 3] {
            e = format!("({}).{}", e, s.swz.iter().map(|&c| C[c]).collect::<String>());
        }
        if s.abs {
            e = format!("abs({})", e);
        }
        Ok(if s.neg { format!("(-{})", e) } else { e })
    }
    fn scalar(&mut self, s: &Src) -> Result<String> {
        let e = self.operand_expr(s)?;
        let mut x = format!("({}).{}", e, C[s.swz[0]]);
        if s.abs {
            x = format!("abs({})", x);
        }
        Ok(if s.neg { format!("(-{})", x) } else { x })
    }
    fn v(&mut self, s: &[Src], i: usize) -> Result<String> {
        match s.get(i) {
            Some(x) => self.src(x),
            None => Err(CompileError::internal("missing source operand")),
        }
    }
    fn s(&mut self, s: &[Src], i: usize) -> Result<String> {
        match s.get(i) {
            Some(x) => self.scalar(x),
            None => Err(CompileError::internal("missing source operand")),
        }
    }
}

pub fn arb_program_to_glsl(prog: &ArbProgram, opts: &ArbGLSLOptions) -> Result<ArbGLSL> {
    let fp = prog.kind == ArbKind::Fp;
    let mut decls: Vec<String> = Vec::new();
    let mut body: Vec<String> = Vec::new();
    let mut helpers: HashSet<&'static str> = HashSet::new();
    let mut env_size = prog.env_size;
    let mut local_size = prog.local_size;
    let mut g = Gen { arrays: HashMap::new(), prog_matrices: false };

    // Parameter arrays: a slice of the env / local uniform array when contiguous, else a local array (constant arrays
    // as constants).
    for a in &prog.arrays {
        let a = a.borrow();
        for e in &a.entries {
            g.note_value(e);
        }
        let e = &a.entries;
        let idx_of = |v: &ParamValue, env: bool| match (v, env) {
            (ParamValue::Env(i), true) | (ParamValue::Local(i), false) => Some(*i),
            _ => None,
        };
        let first = e.first();
        let contiguous = |env: bool| {
            let b = first.and_then(|f| idx_of(f, env));
            e.iter().enumerate().all(|(i, x)| matches!((idx_of(x, env), b), (Some(xi), Some(b)) if xi == b + i))
        };
        if let Some(first) = first {
            let env = matches!(first, ParamValue::Env(_));
            if contiguous(true) || contiguous(false) {
                let base = idx_of(first, env).unwrap_or(0);
                let u = if env { "_arb_env" } else { "_arb_local" };
                g.arrays.insert(a.name.clone(), ArrayAccess::Slice { u, base, len: e.len() });
                continue;
            }
        }
        if !a.relative {
            g.arrays.insert(a.name.clone(), ArrayAccess::Entries(e.clone()));
            continue;
        }
        let all_const = e.iter().all(|x| matches!(x, ParamValue::Const(_)));
        let ctor = format!("vec4[{}]({})", e.len(), e.iter().map(param_expr).collect::<Vec<_>>().join(", "));
        if all_const {
            decls.push(format!("const vec4 {}[{}] = {};", arr_name(&a.name), e.len(), ctor));
        } else {
            body.push(format!("  vec4 {}[{}] = {};", arr_name(&a.name), e.len(), ctor));
        }
        g.arrays.insert(a.name.clone(), ArrayAccess::Local { name: a.name.clone(), len: e.len() });
    }

    for t in &prog.temps {
        decls.push(format!("vec4 {};", temp_name(t)));
    }
    // Address registers: four integer components (one with plain ARB_vertex_program).
    for a in &prog.addrs {
        decls.push(format!("ivec4 {};", addr_name(a)));
    }
    // Outputs go through temporaries (write masks; never read back by the program).
    let mut out_vars: IndexMap<String, String> = IndexMap::new();
    for o in &prog.outputs {
        let v = format!("o_{}", o.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect::<String>());
        out_vars.insert(o.clone(), v.clone());
        decls.push(format!("vec4 {};", v));
    }
    if !prog.temps.is_empty() {
        body.push(format!("  {};", prog.temps.iter().map(|t| format!("{} = vec4(0.0)", temp_name(t))).collect::<Vec<_>>().join("; ")));
    }
    if !prog.addrs.is_empty() {
        body.push(format!("  {};", prog.addrs.iter().map(|a| format!("{} = ivec4(0)", addr_name(a))).collect::<Vec<_>>().join("; ")));
    }
    // NV condition code registers (initially EQ: zero).
    let uses_cc = prog.instrs.iter().any(|i| i.cc.is_some() || i.cond.is_some());
    if uses_cc {
        decls.push("vec4 _cc0;".into());
        decls.push("vec4 _cc1;".into());
        body.push("  _cc0 = vec4(0.0); _cc1 = vec4(0.0);".into());
    }
    let uses_astack = prog.instrs.iter().any(|i| i.op == "PUSHA" || i.op == "POPA");
    if uses_astack {
        decls.push(format!("ivec4 _astk[{}];", NV_LIMITS.stack_depth));
        decls.push("int _asp;".into());
        body.push("  _asp = 0;".into());
    }
    for v in out_vars.values() {
        body.push(format!("  {} = vec4(0.0, 0.0, 0.0, 1.0);", v));
    }

    for (&unit, &target) in &prog.tex_units {
        decls.push(format!("layout(binding = {}) uniform {} _arb_tex{};", unit, sampler_type(plain(unit, target, opts)), unit));
    }

    // Branches (NV_vertex_program2 BRA / CAL / RET): the program is cut into blocks at labels and after branches, run
    // by a dispatch loop on a block counter (with a call stack of return blocks).
    let is_branch = |i: &Instr| i.op == "BRA" || i.op == "CAL" || i.op == "RET";
    let branching = prog.instrs.iter().any(is_branch);
    let n = prog.instrs.len();
    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    leaders.insert(0);
    if branching {
        for (i, ins) in prog.instrs.iter().enumerate() {
            if is_branch(ins) {
                leaders.insert(i + 1);
            }
        }
        for &i in prog.labels.values() {
            leaders.insert(i);
        }
    }
    let starts: Vec<usize> = leaders.iter().copied().filter(|&i| i < n).collect();
    let block_of = |i: usize| -> i64 {
        if i >= n {
            -1
        } else {
            starts.iter().position(|&s| s == i).map_or(-1, |p| p as i64)
        }
    };
    let mut block_body: Vec<Vec<String>> = starts.iter().map(|_| Vec::new()).collect();

    for (idx, ins) in prog.instrs.iter().enumerate() {
        let mut out: Vec<String> = Vec::new();
        let s = ins.srcs.as_slice();
        let next = block_of(idx + 1);
        let r: String = match ins.op.as_str() {
            "ABS" => format!("abs({})", g.v(s, 0)?),
            "ADD" => format!("{} + {}", g.v(s, 0)?, g.v(s, 1)?),
            "SUB" => format!("{} - {}", g.v(s, 0)?, g.v(s, 1)?),
            "MUL" => format!("{} * {}", g.v(s, 0)?, g.v(s, 1)?),
            "MAD" => format!("{} * {} + {}", g.v(s, 0)?, g.v(s, 1)?, g.v(s, 2)?),
            "MAX" => format!("max({}, {})", g.v(s, 0)?, g.v(s, 1)?),
            "MIN" => format!("min({}, {})", g.v(s, 0)?, g.v(s, 1)?),
            "MOV" => g.v(s, 0)?,
            "FLR" => format!("floor({})", g.v(s, 0)?),
            "FRC" => format!("fract({})", g.v(s, 0)?),
            "DP3" => format!("vec4(dot(({}).xyz, ({}).xyz))", g.v(s, 0)?, g.v(s, 1)?),
            "DP4" => format!("vec4(dot({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "DPH" => format!("vec4(dot(({}).xyz, ({}).xyz) + ({}).w)", g.v(s, 0)?, g.v(s, 1)?, g.v(s, 1)?),
            "DST" => format!("vec4(1.0, ({}).y * ({}).y, ({}).z, ({}).w)", g.v(s, 0)?, g.v(s, 1)?, g.v(s, 0)?, g.v(s, 1)?),
            "SGE" => format!("vec4(greaterThanEqual({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "SLT" => format!("vec4(lessThan({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "SEQ" => format!("vec4(equal({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "SNE" => format!("vec4(notEqual({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "SGT" => format!("vec4(greaterThan({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "SLE" => format!("vec4(lessThanEqual({}, {}))", g.v(s, 0)?, g.v(s, 1)?),
            "SFL" => "vec4(0.0)".into(),
            "STR" => "vec4(1.0)".into(),
            "SSG" => format!("sign({})", g.v(s, 0)?),
            "CMP" => format!("mix({}, {}, lessThan({}, vec4(0.0)))", g.v(s, 2)?, g.v(s, 1)?, g.v(s, 0)?),
            "LRP" => format!("{a} * {b} + (vec4(1.0) - {a}) * {c}", a = g.v(s, 0)?, b = g.v(s, 1)?, c = g.v(s, 2)?),
            "XPD" => format!("vec4(cross(({}).xyz, ({}).xyz), 1.0)", g.v(s, 0)?, g.v(s, 1)?),
            "EX2" => format!("vec4(exp2({}))", g.s(s, 0)?),
            "LG2" => {
                if fp { format!("vec4(log2({}))", g.s(s, 0)?) } else { format!("vec4(log2(abs({})))", g.s(s, 0)?) }
            }
            "RCP" => format!("vec4(1.0 / {})", g.s(s, 0)?),
            "RCC" => {
                helpers.insert("rcc");
                format!("vec4(_arb_rcc({}))", g.s(s, 0)?)
            }
            "RSQ" => format!("vec4(inversesqrt(abs({})))", g.s(s, 0)?),
            "POW" => {
                helpers.insert("pow");
                format!("vec4(_arb_pow({}, {}))", g.s(s, 0)?, g.s(s, 1)?)
            }
            "COS" => format!("vec4(cos({}))", g.s(s, 0)?),
            "SIN" => format!("vec4(sin({}))", g.s(s, 0)?),
            "SCS" => format!("vec4(cos({}), sin({}), 0.0, 1.0)", g.s(s, 0)?, g.s(s, 0)?),
            "EXP" => {
                helpers.insert("exp");
                format!("_arb_exp({})", g.s(s, 0)?)
            }
            "LOG" => {
                helpers.insert("log");
                format!("_arb_log({})", g.s(s, 0)?)
            }
            "LIT" => {
                helpers.insert("lit");
                format!("_arb_lit({})", g.v(s, 0)?)
            }
            "DDX" => format!("dFdx({})", g.v(s, 0)?),
            "DDY" => format!("dFdy({})", g.v(s, 0)?),
            // Pack / unpack (NV_fragment_program): the packed bits as the float of every component.
            "PK2H" => format!("vec4(uintBitsToFloat(packHalf2x16(({}).xy)))", g.v(s, 0)?),
            "PK2US" => format!("vec4(uintBitsToFloat(packUnorm2x16(({}).xy)))", g.v(s, 0)?),
            "PK4UB" => format!("vec4(uintBitsToFloat(packUnorm4x8({})))", g.v(s, 0)?),
            "PK4B" => {
                helpers.insert("pk4b");
                format!("vec4(uintBitsToFloat(_arb_pk4b({})))", g.v(s, 0)?)
            }
            "UP2H" => format!("unpackHalf2x16(floatBitsToUint({})).xyxy", g.s(s, 0)?),
            "UP2US" => format!("unpackUnorm2x16(floatBitsToUint({})).xyxy", g.s(s, 0)?),
            "UP4UB" => format!("unpackUnorm4x8(floatBitsToUint({}))", g.s(s, 0)?),
            "UP4B" => format!("(vec4((uvec4(floatBitsToUint({})) >> uvec4(0u, 8u, 16u, 24u)) & uvec4(255u)) - 128.0) / 127.0", g.s(s, 0)?),
            "RFL" => {
                helpers.insert("rfl");
                format!("_arb_rfl({}, {})", g.v(s, 0)?, g.v(s, 1)?)
            }
            "X2D" => {
                helpers.insert("x2d");
                format!("_arb_x2d({}, {}, {})", g.v(s, 0)?, g.v(s, 1)?, g.v(s, 2)?)
            }
            "SWZ" => {
                let s0 = s.first().ok_or_else(|| CompileError::internal("missing source operand"))?;
                let base = g.operand_expr(s0)?;
                let ext = ins.ext.as_ref().ok_or_else(|| CompileError::internal("SWZ without extended swizzle"))?;
                let comps: Vec<String> = ext
                    .iter()
                    .map(|e| {
                        let mut c = if e.c == 4 { "0.0".to_string() } else if e.c == 5 { "1.0".to_string() } else { format!("({}).{}", base, C[e.c]) };
                        if s0.abs {
                            c = format!("abs({})", c);
                        }
                        if if s0.neg { !e.neg } else { e.neg } { format!("-{}", c) } else { c }
                    })
                    .collect();
                format!("vec4({})", comps.join(", "))
            }
            "ARL" => {
                let d = ins.dst.as_ref().ok_or_else(|| CompileError::internal("missing destination"))?;
                let s0 = s.first().ok_or_else(|| CompileError::internal("missing source operand"))?;
                if d.mask == 1 && s0.swz.iter().all(|&c| c == s0.swz[0]) {
                    format!("ivec4(int(floor({})))", g.s(s, 0)?)
                } else {
                    format!("ivec4(floor({}))", g.v(s, 0)?)
                }
            }
            "ARR" => format!("ivec4(floor({} + vec4(0.5)))", g.v(s, 0)?),
            "ARA" => {
                let s0 = s.first().ok_or_else(|| CompileError::internal("missing source operand"))?;
                let a = g.operand_expr(s0)?;
                format!("ivec4({a}.x + {a}.z, {a}.y + {a}.w, {a}.x + {a}.z, {a}.y + {a}.w)", a = a)
            }
            "PUSHA" => {
                let s0 = s.first().ok_or_else(|| CompileError::internal("missing source operand"))?;
                let e = g.operand_expr(s0)?;
                out.push(format!("  if (_asp < {}) {{ _astk[_asp] = {}; _asp++; }}", NV_LIMITS.stack_depth, e));
                push_out(&mut body, &mut block_body, &starts, branching, idx, out);
                continue;
            }
            "POPA" => {
                out.push("  _asp = max(_asp - 1, 0);".into());
                "_astk[max(_asp - 1, 0)]".into()
            }
            "KIL" => {
                if let Some(c) = &ins.cond {
                    out.push(format!("  if (any({})) discard;", cond_expr(c)));
                } else {
                    out.push(format!("  if (any(lessThan({}, vec4(0.0)))) discard;", g.v(s, 0)?));
                }
                push_out(&mut body, &mut block_body, &starts, branching, idx, out);
                continue;
            }
            "BRA" | "CAL" | "RET" => {
                let cond = match &ins.cond {
                    Some(c) => format!("any({})", cond_expr(c)),
                    None => "true".to_string(),
                };
                let target = match &ins.label {
                    Some(l) => match prog.labels.get(l) {
                        Some(&i) => block_of(i),
                        None => return Err(CompileError::internal("undefined label")),
                    },
                    None => -1,
                };
                let taken = if ins.op == "BRA" {
                    format!("_pc = {};", target)
                } else if ins.op == "CAL" {
                    format!(
                        "if (_csp < {d}) {{ _cstk[_csp] = {next}; _csp++; _pc = {target}; }} else _pc = -1;",
                        d = NV_LIMITS.stack_depth, next = next, target = target
                    )
                } else {
                    "if (_csp > 0) { _csp--; _pc = _cstk[_csp]; } else _pc = -1;".to_string()
                };
                out.push(format!("  if ({}) {{ {} }} else _pc = {};", cond, taken, next));
                push_out(&mut body, &mut block_body, &starts, branching, idx, out);
                continue;
            }
            "TEX" | "TXB" | "TXP" | "TXL" => {
                let a = g.v(s, 0)?;
                tex_expr(fp, opts, ins, &a, &[])?
            }
            "TXD" => {
                let a = g.v(s, 0)?;
                let d = [g.v(s, 1)?, g.v(s, 2)?];
                tex_expr(fp, opts, ins, &a, &d)?
            }
            other => return Err(CompileError::internal(format!("unhandled instruction {}", other))),
        };
        let mut r = r;
        if ins.sat {
            r = format!("clamp({}, 0.0, 1.0)", r);
        }
        if ins.ssat {
            r = format!("clamp({}, -1.0, 1.0)", r);
        }
        let d = ins.dst.as_ref().ok_or_else(|| CompileError::internal("missing destination"))?;
        let is_addr = d.k == DstKind::Addr;
        let target = match d.k {
            DstKind::Temp => temp_name(&d.name),
            DstKind::Addr => addr_name(&d.name),
            DstKind::Out => out_vars.get(&d.name).cloned().unwrap_or_else(|| "undefined".to_string()),
        };
        let comps: Vec<char> = (0..4).filter(|i| d.mask & (1 << i) != 0).map(|i| C[i]).collect();
        let ty = if is_addr { "ivec4" } else { "vec4" };
        if ins.cond.is_some() || ins.cc.is_some() {
            // NV condition codes: components written where the condition passes; the C suffix stores them in the register.
            let mut lines = vec![format!("  {{ {} _r = {};", ty, r)];
            if let Some(c) = &ins.cond {
                lines.push(format!(" bvec4 _c = {};", cond_expr(c)));
            }
            for c in &comps {
                let cc = match ins.cc {
                    Some(k) => format!(" _cc{}.{} = float(_r.{});", k, c, c),
                    None => String::new(),
                };
                let w = format!("{}.{} = _r.{};{}", target, c, c, cc);
                lines.push(if ins.cond.is_some() { format!(" if (_c.{}) {{ {} }}", c, w) } else { format!(" {}", w) });
            }
            out.push(format!("{} }}", lines.join("")));
        } else if d.mask == 0xf {
            out.push(format!("  {} = {};", target, r));
        } else {
            let m: String = comps.iter().collect();
            out.push(format!("  {{ {} _r = {}; {}.{} = _r.{}; }}", ty, r, target, m, m));
        }
        push_out(&mut body, &mut block_body, &starts, branching, idx, out);
    }
    if branching {
        decls.push(format!("int _cstk[{}];", NV_LIMITS.stack_depth));
        body.push("  int _pc = 0;".into());
        body.push("  int _csp = 0;".into());
        body.push(format!("  for (int _it = 0; _it < {} && _pc >= 0; _it++) {{", NV_LIMITS.max_exec_instructions));
        for (b, &_st) in starts.iter().enumerate() {
            let end = starts.get(b + 1).copied().unwrap_or(n);
            let last = &prog.instrs[end - 1];
            let mut lines = std::mem::take(&mut block_body[b]);
            // Blocks not ending with a branch fall through to the next block.
            if !is_branch(last) {
                lines.push(format!("  _pc = {};", block_of(end)));
            }
            body.push(format!("    {}if (_pc == {}) {{", if b > 0 { "else " } else { "" }, b));
            body.extend(lines.iter().map(|l| format!("    {}", l)));
            body.push("    }".into());
        }
        body.push("  }".into());
    }

    // Results.
    let mut tail: Vec<String> = Vec::new();
    for (o, v) in &out_vars {
        if o == "gl_FogFragCoord" || o == "gl_PointSize" || o.starts_with("gl_ClipDistance") {
            tail.push(format!("  {} = {}.x;", o, v));
        } else if o == "gl_FragDepth" {
            tail.push(format!("  gl_FragDepth = {}.z;", v));
        } else {
            tail.push(format!("  {} = {};", o, v));
        }
    }
    let has_clip = out_vars.keys().any(|o| o.starts_with("gl_ClipDistance"));
    if !fp && prog.options.contains("ARB_position_invariant") {
        tail.push("  gl_Position = ftransform();".into());
        // User clip planes clip position-invariant programs in eye coordinates, like fixed-function processing.
        if !has_clip {
            tail.push("  gl_ClipVertex = gl_ModelViewMatrix * gl_Vertex;".into());
        }
    } else if !fp && !has_clip {
        // Otherwise the planes apply to the clip coordinates transformed back by the projection (as Mesa).
        tail.push("  gl_ClipVertex = gl_ProjectionMatrixInverse * gl_Position;".into());
    }
    if fp {
        let fog = ["ARB_fog_linear", "ARB_fog_exp", "ARB_fog_exp2"].into_iter().find(|x| prog.options.contains(*x));
        let color = if out_vars.contains_key("gl_FragColor") {
            Some("gl_FragColor")
        } else if out_vars.contains_key("gl_FragData[0]") {
            Some("gl_FragData[0]")
        } else {
            None
        };
        if let (Some(fog), Some(color)) = (fog, color) {
            // The fog coordinate: |eye z| (or the fog coordinate attribute, positive in practice).
            let c = "abs(gl_FogFragCoord)";
            let f = if fog == "ARB_fog_linear" {
                format!("(gl_Fog.end - {}) * gl_Fog.scale", c)
            } else if fog == "ARB_fog_exp" {
                format!("exp(-gl_Fog.density * {})", c)
            } else {
                format!("exp(-(gl_Fog.density * {c}) * (gl_Fog.density * {c}))", c = c)
            };
            tail.push(format!("  {c}.rgb = mix(gl_Fog.color.rgb, {c}.rgb, clamp({f}, 0.0, 1.0));", c = color, f = f));
        }
    }

    let mut h: Vec<String> = Vec::new();
    if helpers.contains("pow") {
        h.push("float _arb_pow(float x, float y) { return y == 0.0 ? 1.0 : exp2(y * log2(x)); }".into());
    }
    if helpers.contains("exp") {
        h.push("vec4 _arb_exp(float x) { float f = floor(x); return vec4(exp2(f), x - f, exp2(x), 1.0); }".into());
    }
    if helpers.contains("log") {
        h.push("vec4 _arb_log(float x) { float a = abs(x); float e = floor(log2(a)); return vec4(e, a / exp2(e), log2(a), 1.0); }".into());
    }
    // RCC: the reciprocal clamped to [2^-64, 2^64] in magnitude (NV_vertex_program2: 5.42101e-020 .. 1.884467e+019).
    if helpers.contains("rcc") {
        h.push("float _arb_rcc(float x) { float r = 1.0 / x; return sign(r) * clamp(abs(r), 5.42101e-20, 1.884467e19); }".into());
    }
    // PK4B: bytes of round(127 x) + 128 (x clamped to [-128/127, 1]).
    if helpers.contains("pk4b") {
        h.push("uint _arb_pk4b(vec4 x) { uvec4 b = uvec4(round(clamp(x, -128.0 / 127.0, 1.0) * 127.0 + 128.0)); return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24); }".into());
    }
    // RFL: the direction b reflected about the axis a.
    if helpers.contains("rfl") {
        h.push("vec4 _arb_rfl(vec4 a, vec4 b) { float t = 2.0 * dot(a.xyz, b.xyz) / dot(a.xyz, a.xyz); return vec4(t * a.xyz - b.xyz, 0.0); }".into());
    }
    // X2D: a 2D coordinate transform.
    if helpers.contains("x2d") {
        h.push("vec4 _arb_x2d(vec4 a, vec4 b, vec4 c) { vec2 r = vec2(a.x + b.x * c.x + b.y * c.y, a.y + b.x * c.z + b.y * c.w); return r.xyxy; }".into());
    }
    if helpers.contains("lit") {
        h.push(
            "vec4 _arb_lit(vec4 a) {\n  float x = max(a.x, 0.0);\n  float y = max(a.y, 0.0);\n  float w = clamp(a.w, -128.0 + 1.0 / 256.0, 128.0 - 1.0 / 256.0);\n  float z = x > 0.0 ? (y == 0.0 ? (w == 0.0 ? 1.0 : 0.0) : exp2(w * log2(y))) : 0.0;\n  return vec4(1.0, x, z, 1.0);\n}"
                .into(),
        );
    }
    // state.light[n].half: the infinite light half-angle vector (ARB_vertex_program: normalize(L + (0, 0, 1)), w = 1).
    let prog_text = format!("{}{}", body.join("\n"), decls.join("\n"));
    if prog_text.contains("_arb_half(") {
        h.push("vec4 _arb_half(int n) { return vec4(normalize(normalize(gl_LightSource[n].position.xyz) + vec3(0.0, 0.0, 1.0)), 1.0); }".into());
    }
    let mut prog_matrices = g.prog_matrices;
    if prog_text.contains("_arb_progmat") {
        prog_matrices = true;
    }
    if prog_text.contains("_arb_env[") {
        env_size = env_size.max(1);
    }
    if prog_text.contains("_arb_local[") {
        local_size = local_size.max(1);
    }
    let mut uni: Vec<String> = Vec::new();
    if env_size != 0 {
        uni.push(format!("uniform vec4 _arb_env[{}];", env_size));
    }
    if local_size != 0 {
        uni.push(format!("uniform vec4 _arb_local[{}];", local_size));
    }
    if prog_matrices {
        uni.push("uniform mat4 _arb_progmat[32];".into());
    }
    for n in &prog.generic_attribs {
        uni.push(format!("layout(location = {}) in vec4 _arb_attrib{};", n, n));
    }
    // ARB_fragment_coord_conventions program options.
    let mut fc: Vec<&str> = Vec::new();
    if prog.options.contains("ARB_fragment_coord_origin_upper_left") {
        fc.push("origin_upper_left");
    }
    if prog.options.contains("ARB_fragment_coord_pixel_center_integer") {
        fc.push("pixel_center_integer");
    }
    if fp && !fc.is_empty() {
        uni.push(format!("layout({}) in vec4 gl_FragCoord;", fc.join(", ")));
    }
    let source = format!(
        "#version 460 compatibility\n// ARB_{}_program\n{}\n{}\n{}\nvoid main() {{\n{}\n{}\n}}\n",
        if fp { "fragment" } else { "vertex" },
        uni.join("\n"),
        decls.join("\n"),
        h.join("\n"),
        body.join("\n"),
        tail.join("\n")
    );
    Ok(ArbGLSL { source, env_size, local_size, prog_matrices })
}

/// Appends the lines of instruction `idx` to the program body, or to its block when the program branches.
fn push_out(body: &mut Vec<String>, block_body: &mut [Vec<String>], starts: &[usize], branching: bool, idx: usize, out: Vec<String>) {
    if branching {
        let k = starts.iter().filter(|&&st| st <= idx).count();
        if let Some(b) = k.checked_sub(1).and_then(|k| block_body.get_mut(k)) {
            b.extend(out);
        }
    } else {
        body.extend(out);
    }
}
