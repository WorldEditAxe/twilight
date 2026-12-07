//! Double-precision (fp64) instructions. Ports `src/spirv/frontend/doubles.ts`.
use crate::builtins::calls::emit_builtin_call;
use crate::error::CompileError;
use crate::fp64::{darith, dconvert, dconvert_to_half, dneg, dnan_minmax, elementwise};
use crate::fp64lib::fp64_helper;
use crate::spirv::spirv::{GLSLstd450 as X, Instruction, Op};
use crate::translator::symbols::EV;
use crate::types::{GType, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;
use super::subgroup_int64::wrap_err;

impl SpirvFrontend {
    // -- doubles (GL_ARB_gpu_shader_fp64: exact binary64 emulation of the GLSL path) -------------------------

    pub(crate) fn is_double(&self, ty: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = self.is_double_inner(ty);
        self.leave();
        r
    }

    fn is_double_inner(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            None => false,
            Some(SType::Float { width }) => *width == 64,
            Some(SType::Vector { comp, .. }) => self.is_double(*comp),
            Some(SType::Matrix { col, .. }) => self.is_double(*col),
            Some(SType::Array { elem, .. } | SType::RuntimeArray { elem }) => self.is_double(*elem),
            Some(SType::Struct { members }) => members.iter().any(|m| self.is_double(*m)),
            Some(_) => false,
        }
    }

    fn d_builtin(&mut self, pre: &mut Vec<String>, name: &str, args: &[EV]) -> R<EV> {
        let r = emit_builtin_call(&mut self.tr, name, args, 0, pre, &[]).map_err(|e| wrap_err(name, e))?;
        match r {
            Some(r) => Ok(r),
            None => fail(format!("unsupported double operation {name}")),
        }
    }

    /// Double-typed scalar / vector / matrix arithmetic, conversions and GLSL.std.450 functions. Returns false when the instruction is not one.
    pub(crate) fn emit_double(&mut self, ins: &Instruction) -> R<bool> {
        let w = &ins.w;
        let op = ins.op;
        if !has_result(op) {
            return Ok(false);
        }
        let rt = w[0];
        let id = w[1];
        let operands: &[u32] = if op == Op::ExtInst { w.sub(4) } else { w.sub(2) };
        let dres = self.is_double(rt);
        let dop = operands.iter().any(|x| self.result_types.get(x).map(|t| self.is_double(*t)).unwrap_or(false));
        if !dres && !dop {
            return Ok(false);
        }
        let mut pre: Vec<String> = Vec::new();
        let lt = fp64_helper(&mut self.tr, "_d_lt")?.to_string();
        let le = fp64_helper(&mut self.tr, "_d_le")?.to_string();
        let eq = fp64_helper(&mut self.tr, "_d_eq")?.to_string();
        let nan = fp64_helper(&mut self.tr, "_d_isnan")?.to_string();
        let unord = |x: &str, y: &str| format!("({nan}({x}) || {nan}({y}))");
        macro_rules! compare {
            ($f:expr) => {{
                let a = self.wide_ev(w[2])?;
                let b = self.wide_ev(w[3])?;
                let rg = self.gtype(rt)?;
                let f = $f;
                let code = elementwise(&mut self.tr, &a.ty, &rg, &[a.clone(), b], &mut pre, &mut |_, xs: &[String]| Ok(f(&xs[0], &xs[1])))?.code;
                return self.finish(&pre, id, rt, &code);
            }};
        }
        macro_rules! dar {
            ($sym:expr) => {{
                let a = self.wide_ev(w[2])?;
                let b = self.wide_ev(w[3])?;
                let code = darith(&mut self.tr, $sym, &a, &b, 0, &mut pre)?.code;
                return self.finish(&pre, id, rt, &code);
            }};
        }
        match op {
            Op::FAdd => dar!("+"),
            Op::FSub => dar!("-"),
            Op::FMul | Op::VectorTimesScalar | Op::MatrixTimesScalar | Op::VectorTimesMatrix | Op::MatrixTimesVector | Op::MatrixTimesMatrix => {
                dar!("*")
            }
            Op::FDiv => dar!("/"),
            Op::FNegate => {
                let a = self.wide_ev(w[2])?;
                let code = dneg(&mut self.tr, &a, &mut pre)?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::FMod => {
                let (a, b) = (self.wide_ev(w[2])?, self.wide_ev(w[3])?);
                let code = self.d_builtin(&mut pre, "mod", &[a, b])?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::FRem => {
                let a = self.wide_ev(w[2])?;
                let sub = fp64_helper(&mut self.tr, "_d_sub")?.to_string();
                let mul = fp64_helper(&mut self.tr, "_d_mul")?.to_string();
                let div = fp64_helper(&mut self.tr, "_d_div")?.to_string();
                let trunc = fp64_helper(&mut self.tr, "_d_trunc")?.to_string();
                let b = self.wide_ev(w[3])?;
                let code = elementwise(&mut self.tr, &a.ty, &a.ty, &[a.clone(), b], &mut pre, &mut |_, xs: &[String]| {
                    let (x, y) = (&xs[0], &xs[1]);
                    Ok(format!("{sub}({x}, {mul}({y}, {trunc}({div}({x}, {y}))))"))
                })?
                .code;
                self.finish(&pre, id, rt, &code)
            }
            Op::Dot => {
                let (a, b) = (self.wide_ev(w[2])?, self.wide_ev(w[3])?);
                let code = self.d_builtin(&mut pre, "dot", &[a, b])?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::Transpose => {
                let a = self.wide_ev(w[2])?;
                let code = self.d_builtin(&mut pre, "transpose", &[a])?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::OuterProduct => {
                let (a, b) = (self.wide_ev(w[2])?, self.wide_ev(w[3])?);
                let code = self.d_builtin(&mut pre, "outerProduct", &[a, b])?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::IsNan => {
                let a = self.wide_ev(w[2])?;
                let code = self.d_builtin(&mut pre, "isnan", &[a])?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::IsInf => {
                let a = self.wide_ev(w[2])?;
                let code = self.d_builtin(&mut pre, "isinf", &[a])?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::FOrdEqual => compare!(|x: &str, y: &str| format!("{eq}({x}, {y})")),
            Op::FUnordEqual => compare!(|x: &str, y: &str| format!("({eq}({x}, {y}) || {})", unord(x, y))),
            Op::FOrdNotEqual => compare!(|x: &str, y: &str| format!("(!{eq}({x}, {y}) && !{})", unord(x, y))),
            Op::FUnordNotEqual => compare!(|x: &str, y: &str| format!("!{eq}({x}, {y})")),
            Op::FOrdLessThan => compare!(|x: &str, y: &str| format!("{lt}({x}, {y})")),
            Op::FOrdGreaterThan => compare!(|x: &str, y: &str| format!("{lt}({y}, {x})")),
            Op::FOrdLessThanEqual => compare!(|x: &str, y: &str| format!("{le}({x}, {y})")),
            Op::FOrdGreaterThanEqual => compare!(|x: &str, y: &str| format!("{le}({y}, {x})")),
            Op::FUnordLessThan => compare!(|x: &str, y: &str| format!("({lt}({x}, {y}) || {})", unord(x, y))),
            Op::FUnordGreaterThan => compare!(|x: &str, y: &str| format!("({lt}({y}, {x}) || {})", unord(x, y))),
            Op::FUnordLessThanEqual => compare!(|x: &str, y: &str| format!("({le}({x}, {y}) || {})", unord(x, y))),
            Op::FUnordGreaterThanEqual => compare!(|x: &str, y: &str| format!("({le}({y}, {x}) || {})", unord(x, y))),
            Op::FConvert | Op::ConvertSToF | Op::ConvertUToF | Op::ConvertFToS | Op::ConvertFToU => {
                let k = if op == Op::ConvertSToF {
                    Some(ScalarKind::Int)
                } else if op == Op::ConvertUToF {
                    Some(ScalarKind::Uint)
                } else {
                    None
                };
                let operand = self.type_of(w[2])?;
                // (A microscaling format is converted from its bits, decoded to singles.)
                let a = match if op == Op::FConvert { self.mx_decode(w[2])? } else { None } {
                    Some(d) => {
                        let n = self.comp_count(operand)?;
                        EV::new(d, if n > 1 { crate::types::vec(ScalarKind::Float, n as u32) } else { GType::Scalar(ScalarKind::Float) })
                    }
                    None => self.wide_ev(w[2])?,
                };
                let src = match k {
                    // A 64-bit integer operand keeps its 64-bit kind (its code is the vec2<u32> pair).
                    Some(k) if self.is_int64(operand) => self.i64_signed_of(if k == ScalarKind::Int { ScalarKind::Int64 } else { ScalarKind::Uint64 }, w[2])?,
                    Some(k) => {
                        let code = self.as_kind(w[2], k)?;
                        EV::new(code, self.with_kind(&a.ty, k))
                    }
                    None => a,
                };
                let rg = self.gtype(rt)?;
                // A half float is held in an `f32` that is rounded to half after the instruction: from a double it goes through a
                // single rounded to odd (rounding twice to nearest gives a different half for some doubles).
                let to_half = op == Op::FConvert && self.is_double(operand) && self.narrow_of(rt).is_some_and(|n| n.0 == super::narrow::Narrow::F16);
                let mut code = if to_half { dconvert_to_half(&mut self.tr, &src, &rg)? } else { dconvert(&mut self.tr, &src, &rg)? }.code;
                // Rounding toward zero (FPRoundingMode RTZ) into half precision: an overflow gives the largest finite half.
                if op == Op::FConvert
                    && self.deco0(id, crate::spirv::spirv::Decoration::FPRoundingMode) == Some(1)
                    && self.narrow_of(rt).is_some_and(|n| n.0 == super::narrow::Narrow::F16)
                {
                    code = self.f16_toward_zero(rt, &code);
                }
                // SaturatedToLargestFloat8NormalConversionEXT: an overflow converts to the largest finite value.
                if op == Op::FConvert && self.deco(id, crate::spirv::spirv::Decoration::SaturatedToLargestFloat8NormalConversionEXT).is_some() {
                    code = self.float8_saturate(rt, &code);
                }
                self.finish(&pre, id, rt, &code)
            }
            Op::Bitcast => {
                // double <-> a 4-vector of 16-bit values: the halves packed into, or unpacked from, the two words.
                let src = self.type_of(w[2])?;
                if dres && self.narrow_of(src).is_some() {
                    let a = self.operand_code(w[2])?;
                    let Some(code) = self.narrow4x16_to_pair(&a, src, &mut pre) else { return fail("unsupported bitcast to a double") };
                    return self.finish(&pre, id, rt, &code);
                }
                if self.narrow_of(rt).is_some() {
                    let a = self.wide_ev(w[2])?;
                    let Some(code) = self.pair_to_narrow4x16(&a.code, rt, &mut pre) else { return fail("unsupported bitcast of a double") };
                    return self.finish(&pre, id, rt, &code);
                }
                // double <-> uvec2 / ivec2: the same bits (vec2<u32>).
                let a = self.wide_ev(w[2])?;
                let k = self.scalar_kind_of(rt);
                let src = self.type_of(w[2])?;
                let code = if dres {
                    if self.scalar_kind_of(src) == Some(ScalarKind::Int) { format!("bitcast<vec2<u32>>({})", a.code) } else { a.code.clone() }
                } else if k == Some(ScalarKind::Int) {
                    format!("bitcast<vec2<i32>>({})", a.code)
                } else {
                    a.code.clone()
                };
                self.finish(&pre, id, rt, &code)
            }
            Op::Select => self.wide_select(&mut pre, w, id, rt, false),
            Op::CompositeConstruct => {
                if !matches!(self.t(rt)?, SType::Vector { .. }) {
                    return Ok(false);
                }
                self.wide_construct(&mut pre, w, id, rt, false)
            }
            Op::VectorShuffle => self.wide_shuffle(&mut pre, w, id, rt, false),
            Op::ExtInst => self.emit_double_ext(ins, &mut pre),
            _ => Ok(false),
        }
    }

    /// SPV_AMD_shader_trinary_minmax on doubles: FMin3AMD (1), FMax3AMD (4) and FMid3AMD (7), through the double `min` and `max`.
    fn double_trinary(&mut self, ins: &Instruction, pre: &mut Vec<String>) -> R<bool> {
        let w = &ins.w;
        let n = w[3];
        if !matches!(n, 1 | 4 | 7) || w.sub(4).len() < 3 {
            return Ok(false);
        }
        let mut x = Vec::new();
        for a in w.sub(4).iter().take(3) {
            x.push(self.wide_ev(*a)?);
        }
        let mut pick = |s: &mut Self, name: &str, a: &EV, b: &EV| -> R<EV> {
            let r = s.d_builtin(pre, name, &[a.clone(), b.clone()])?;
            s.tr.hoist(&r, pre, false)
        };
        let code = match n {
            1 => {
                let m = pick(self, "min", &x[0], &x[1])?;
                pick(self, "min", &m, &x[2])?.code
            }
            4 => {
                let m = pick(self, "max", &x[0], &x[1])?;
                pick(self, "max", &m, &x[2])?.code
            }
            _ => {
                let lo = pick(self, "min", &x[0], &x[1])?;
                let hi = pick(self, "max", &x[0], &x[1])?;
                let hi = pick(self, "min", &hi, &x[2])?;
                pick(self, "max", &lo, &hi)?.code
            }
        };
        self.finish(pre, w[1], w[0], &code)
    }

    pub(crate) fn emit_double_ext(&mut self, ins: &Instruction, pre: &mut Vec<String>) -> R<bool> {
        let w = &ins.w;
        let rt = w[0];
        let id = w[1];
        let set = self.ext_imports.get(&w[2]).cloned().unwrap_or_default();
        if set == "SPV_AMD_shader_trinary_minmax" {
            return self.double_trinary(ins, pre);
        }
        if set != "GLSL.std.450" {
            return Ok(false);
        }
        let n = w[3];
        let args: Vec<u32> = w.sub(4).to_vec();
        if n == X::Refract {
            // The ratio of indices is a double in GLSL.
            let r = self.wide_ev(*args.get(2).unwrap_or(&0))?;
            let a0 = self.wide_ev(args[0])?;
            let a1 = self.wide_ev(args[1])?;
            let r = if matches!(r.ty, GType::Scalar(ScalarKind::Float)) {
                dconvert(&mut self.tr, &r, &GType::Scalar(ScalarKind::Double))?
            } else {
                r
            };
            let code = self.d_builtin(pre, "refract", &[a0, a1, r])?.code;
            return self.finish(pre, id, rt, &code);
        }
        if matches!(n, X::NMin | X::NMax | X::NClamp) {
            let helper = match n {
                X::NMin => "_d_nmin",
                X::NMax => "_d_nmax",
                _ => "_d_nclamp",
            };
            let mut evs = Vec::new();
            for a in &args {
                evs.push(self.wide_ev(*a)?);
            }
            let code = dnan_minmax(&mut self.tr, helper, &evs, pre)?.code;
            return self.finish(pre, id, rt, &code);
        }
        let name = match n {
            X::Round => Some("round"),
            X::RoundEven => Some("roundEven"),
            X::Trunc => Some("trunc"),
            X::FAbs => Some("abs"),
            X::FSign => Some("sign"),
            X::Floor => Some("floor"),
            X::Ceil => Some("ceil"),
            X::Fract => Some("fract"),
            X::Sqrt => Some("sqrt"),
            X::InverseSqrt => Some("inversesqrt"),
            X::Determinant => Some("determinant"),
            X::MatrixInverse => Some("inverse"),
            X::FMin => Some("min"),
            X::FMax => Some("max"),
            X::FClamp => Some("clamp"),
            X::FMix => Some("mix"),
            X::Step => Some("step"),
            X::SmoothStep => Some("smoothstep"),
            X::Fma => Some("fma"),
            X::Length => Some("length"),
            X::Distance => Some("distance"),
            X::Cross => Some("cross"),
            X::Normalize => Some("normalize"),
            X::FaceForward => Some("faceforward"),
            X::Reflect => Some("reflect"),
            X::Ldexp => Some("ldexp"),
            X::PackDouble2x32 => Some("packDouble2x32"),
            X::UnpackDouble2x32 => Some("unpackDouble2x32"),
            _ => None,
        };
        if let Some(name) = name {
            let mut evs = Vec::new();
            for a in &args {
                evs.push(self.wide_ev(*a)?);
            }
            if n == X::Ldexp && self.is_int64(self.type_of(args[1])?) {
                let (code, ty) = (self.ldexp_exponent(args[1])?, self.with_kind(&evs[1].ty, ScalarKind::Int));
                evs[1] = EV::new(code, ty);
            }
            let code = self.d_builtin(pre, name, &evs)?.code;
            return self.finish(pre, id, rt, &code);
        }
        if n == X::ModfStruct || n == X::FrexpStruct || n == X::Modf || n == X::Frexp {
            let a0 = self.wide_ev(args[0])?;
            let a = self.tr.hoist(&a0, pre, false)?;
            let shape = a.ty.clone();
            let first: String;
            let mut second: String;
            let struct_second = |s: &SpirvFrontend| -> R<u32> {
                match s.t(w[0])? {
                    SType::Struct { members } => Ok(members.get(1).copied().unwrap_or(UNDEF)),
                    _ => Err(CompileError::internal("Cannot read properties of undefined (reading 'members')")),
                }
            };
            if n == X::ModfStruct || n == X::Modf {
                let tr = self.d_builtin(pre, "trunc", &[a.clone()])?;
                let whole = self.tr.hoist(&tr, pre, false)?;
                let mfrac = fp64_helper(&mut self.tr, "_d_mfrac")?.to_string();
                let e = elementwise(&mut self.tr, &shape, &shape, &[a.clone(), whole.clone()], pre, &mut |_, xs: &[String]| Ok(format!("{mfrac}({}, {})", xs[0], xs[1])))?;
                first = self.tr.hoist(&e, pre, false)?.code;
                second = whole.code.clone();
                if n == X::Modf { self.ptr_of(args[1])?; } else { struct_second(self)?; }
            } else {
                let fx = fp64_helper(&mut self.tr, "_d_frexp")?.to_string();
                let comps: Vec<String> = match &shape {
                    GType::Vector(_, k) => (0..*k).map(|i| format!("{}[{i}]", a.code)).collect(),
                    _ => vec![a.code.clone()],
                };
                let mut tmps = Vec::new();
                for c in &comps {
                    let t = self.tr.fresh("t");
                    pre.push(format!("let {t} = {fx}({c});"));
                    tmps.push(t);
                }
                first = match &shape {
                    GType::Vector(_, k) => format!("array<vec2<u32>, {k}>({})", tmps.iter().map(|t| format!("{t}.fract")).collect::<Vec<_>>().join(", ")),
                    _ => format!("{}.fract", tmps[0]),
                };
                second = match &shape {
                    GType::Vector(_, k) => format!("vec{k}<i32>({})", tmps.iter().map(|t| format!("{t}.exp")).collect::<Vec<_>>().join(", ")),
                    _ => format!("{}.exp", tmps[0]),
                };
                let second_type = if n == X::Frexp { self.ptr_of(args[1])?.ty } else { struct_second(self)? };
                if self.scalar_kind_of(second_type) == Some(ScalarKind::Uint) {
                    second = format!("bitcast<{}>({second})", self.wt(second_type)?);
                }
            }
            if n == X::Modf || n == X::Frexp {
                for l in std::mem::take(pre) {
                    self.emit(&l);
                }
                let p = self.ptr_of(args[1])?;
                for l in self.store(&p, &second)? {
                    self.emit(&l);
                }
                return self.finish(pre, id, rt, &first);
            }
            let head = self.wt(w[0])?;
            return self.finish(pre, id, rt, &format!("{head}({first}, {second})"));
        }
        Ok(false)
    }
}
