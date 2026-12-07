//! Subgroup and 64-bit integer instructions. Ports `src/spirv/frontend/subgroup-int64.ts`.
use crate::consteval::{ConstScalar, ConstVal};
use crate::error::CompileError;
use crate::fp64::elementwise;
use crate::fp64lib::fp64_helper;
use crate::int64::{emit_int64_builtin, larith, lshift, lunary};
use crate::spirv::spirv::{spirv_error, GLSLstd450 as X, Instruction, Op};
use crate::subgroup::emit_subgroup;
use crate::translator::symbols::EV;
use crate::types::{scalar_kind, vec, GType, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;

/// TS `catch (err) { fail(`${name}: ${err.message}`) }`.
pub(crate) fn wrap_err(name: &str, e: CompileError) -> CompileError {
    spirv_error(format!("{name}: {}", e.message))
}

impl SpirvFrontend {
    // -- GL_KHR_shader_subgroup (OpGroupNonUniform*: the GLSL subgroup emitter, glsl/subgroup.ts) -----------------
    pub(crate) fn emit_subgroup_op(&mut self, ins: &Instruction) -> R<()> {
        let (op, w) = (ins.op, &ins.w);
        let rt = w[0];
        let id = w[1];
        let u: GType = GType::Scalar(ScalarKind::Uint);
        let name: String;
        let args: Vec<EV>;
        if let Some(arith) = subgroup_arith(op) {
            let group_op = w[3];
            let mut a = vec![self.sg_ev(w[4])?];
            if group_op == 0 {
                name = format!("subgroup{arith}");
            } else if group_op == 1 {
                name = format!("subgroupInclusive{arith}");
            } else if group_op == 2 {
                name = format!("subgroupExclusive{arith}");
            } else if group_op == 3 {
                name = format!("subgroupClustered{arith}");
                let n = self.const_int(w[5])?;
                let mut e = EV::new(format!("{}u", crate::jsnum::fmt(n)), u.clone());
                e.const_val = Some(ConstVal { ty: u.clone(), v: vec![ConstScalar::Num(n)] });
                a.push(e);
            } else if (6..=8).contains(&group_op) {
                // SPV_NV_shader_subgroup_partitioned: PartitionedReduceNV / InclusiveScanNV / ExclusiveScanNV with the ballot.
                name = format!("subgroupPartitioned{}{arith}NV", ["", "Inclusive", "Exclusive"][(group_op - 6) as usize]);
                a.push(self.sg_ev(w[5])?);
            } else {
                return fail(format!("unsupported group operation {group_op}"));
            }
            args = a;
        } else {
            let (n, a): (&str, Vec<EV>) = match op {
                Op::GroupNonUniformElect => ("subgroupElect", vec![]),
                // (No execution scope: the operand follows the result id.)
                Op::GroupNonUniformQuadAllKHR => ("subgroupQuadAll", vec![self.sg_ev(w[2])?]),
                Op::GroupNonUniformQuadAnyKHR => ("subgroupQuadAny", vec![self.sg_ev(w[2])?]),
                Op::SubgroupBallotKHR => ("subgroupBallot", vec![self.sg_ev(w[2])?]),
                Op::SubgroupFirstInvocationKHR => ("subgroupBroadcastFirst", vec![self.sg_ev(w[2])?]),
                Op::SubgroupAllKHR => ("subgroupAll", vec![self.sg_ev(w[2])?]),
                Op::SubgroupAnyKHR => ("subgroupAny", vec![self.sg_ev(w[2])?]),
                Op::SubgroupAllEqualKHR => ("subgroupAllEqual", vec![self.sg_ev(w[2])?]),
                Op::SubgroupReadInvocationKHR => ("subgroupBroadcast", vec![self.sg_ev(w[2])?, self.sg_ev(w[3])?]),
                Op::GroupNonUniformPartitionNV => ("subgroupPartitionNV", vec![self.sg_ev(w[2])?]),
                Op::GroupNonUniformAll => ("subgroupAll", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformAny => ("subgroupAny", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformAllEqual => ("subgroupAllEqual", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformBroadcast => ("subgroupBroadcast", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformBroadcastFirst => ("subgroupBroadcastFirst", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformBallot => ("subgroupBallot", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformInverseBallot => ("subgroupInverseBallot", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformBallotBitExtract => ("subgroupBallotBitExtract", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformBallotBitCount => {
                    let n = match w[3] {
                        0 => "subgroupBallotBitCount",
                        1 => "subgroupBallotInclusiveBitCount",
                        2 => "subgroupBallotExclusiveBitCount",
                        _ => return fail(format!("unsupported group operation {}", w[3])),
                    };
                    (n, vec![self.sg_ev(w[4])?])
                }
                Op::GroupNonUniformBallotFindLSB => ("subgroupBallotFindLSB", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformBallotFindMSB => ("subgroupBallotFindMSB", vec![self.sg_ev(w[3])?]),
                Op::GroupNonUniformShuffle => ("subgroupShuffle", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformShuffleXor => ("subgroupShuffleXor", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformShuffleUp => ("subgroupShuffleUp", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformShuffleDown => ("subgroupShuffleDown", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformRotateKHR => {
                    if w.len() > 5 {
                        ("subgroupClusteredRotate", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?, self.sg_ev(w[5])?])
                    } else {
                        ("subgroupRotate", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?])
                    }
                }
                Op::GroupNonUniformQuadBroadcast => ("subgroupQuadBroadcast", vec![self.sg_ev(w[3])?, self.sg_ev(w[4])?]),
                Op::GroupNonUniformQuadSwap => {
                    let c = self.const_int(w[4])?;
                    let n = match c as i64 {
                        0 => "subgroupQuadSwapHorizontal",
                        1 => "subgroupQuadSwapVertical",
                        2 => "subgroupQuadSwapDiagonal",
                        _ => return fail("invalid quad swap direction"),
                    };
                    (n, vec![self.sg_ev(w[3])?])
                }
                _ => return fail(format!("unsupported SPIR-V instruction (opcode {op})")),
            };
            name = n.to_string();
            args = a;
        }
        let mut pre: Vec<String> = Vec::new();
        let r = emit_subgroup(&mut self.tr, &name, &args, 0, &mut pre).map_err(|e| wrap_err(&name, e))?;
        for l in &pre {
            self.emit(l);
        }
        let Some(r) = r else { return fail(format!("unsupported subgroup operation {name}")) };
        let want = self.wt(rt)?;
        let got = self.tr.wgsl_type(&r.ty)?;
        let mut code = if want == got { r.code.clone() } else { format!("bitcast<{want}>({})", r.code) };
        // The first invocation of an exclusive scan gets the identity of the operation: of the narrow type, not of the
        // 32-bit one the value is kept in.
        if let (Some(arith), Some((super::narrow::Narrow::Int { bits, signed }, _, _))) = (subgroup_arith(op), self.narrow_of(rt)) {
            if w[3] == 2 || (6..=8).contains(&w[3]) {
                let top = (1i64 << (bits - 1)) - 1;
                let ids: Option<(String, String)> = match (arith, signed) {
                    ("Min", true) => Some(("2147483647i".into(), format!("{top}i"))),
                    ("Max", true) => Some(("bitcast<i32>(0x80000000u)".into(), format!("{}i", -top - 1))),
                    ("Min" | "And", false) => Some(("0xffffffffu".into(), format!("{}u", (1i64 << bits) - 1))),
                    _ => None,
                };
                if let Some((full, narrow)) = ids {
                    code = format!("select({code}, {want}({narrow}), {code} == {want}({full}))");
                }
            }
        }
        self.def(id, rt, &code)
    }

    pub(crate) fn sg_ev(&mut self, x: u32) -> R<EV> {
        let code = self.operand_code(x)?;
        let t = self.type_of(x)?;
        let ty = self.gtype(t)?;
        let mut e = EV::new(code, ty.clone());
        if let Some(c) = self.consts.get(&x) {
            if let (false, CVal::S(ConstScalar::Num(n))) = (c.spec, &c.v) {
                e.const_val = Some(ConstVal { ty, v: vec![ConstScalar::Num(*n)] });
            }
        }
        Ok(e)
    }

    // -- 64-bit integers (GL_ARB_gpu_shader_int64: the vec2<u32> emulation of the GLSL path, see glsl/int64.ts) -----

    /// Doubles and 64-bit integers: values stored as vec2<u32> bits (vectors: arrays of them).
    pub(crate) fn is64(&self, ty: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = self.is64_inner(ty);
        self.leave();
        r
    }

    fn is64_inner(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            None => false,
            Some(SType::Int { width, .. }) => *width == 64,
            Some(SType::Vector { comp, .. }) => self.is64(*comp),
            Some(_) => self.is_double(ty),
        }
    }

    pub(crate) fn is_int64(&self, ty: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = self.is_int64_inner(ty);
        self.leave();
        r
    }

    fn is_int64_inner(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            None => false,
            Some(SType::Int { width, .. }) => *width == 64,
            Some(SType::Vector { comp, .. }) => self.is_int64(*comp),
            Some(_) => false,
        }
    }

    /// The exponent `x` of an `ldexp` as the 32-bit integer (or vector of them) the builtin takes. One of 64 bits is narrowed to the
    /// `i32` nearest to it: whatever the exponent is beyond a few thousand, the result is the same.
    pub(crate) fn ldexp_exponent(&mut self, x: u32) -> R<String> {
        let t = self.type_of(x)?;
        if !self.is_int64(t) {
            return self.as_kind(x, ScalarKind::Int);
        }
        let code = self.operand_code(x)?;
        // (`-2147483648i` is no WGSL literal: the 2147483648 under the minus does not fit.)
        let nearest = |v: &str| {
            let fits = format!("{v}.y == select(0u, 0xffffffffu, ({v}.x & 0x80000000u) != 0u)");
            format!("select(select(2147483647i, bitcast<i32>(0x80000000u), ({v}.y & 0x80000000u) != 0u), bitcast<i32>({v}.x), {fits})")
        };
        Ok(match self.gtype(t)? {
            GType::Vector(_, n) => {
                let comps: Vec<String> = (0..n).map(|i| nearest(&format!("{code}[{i}]"))).collect();
                format!("vec{n}<i32>({})", comps.join(", "))
            }
            _ => nearest(&code),
        })
    }

    /// GLSL type `t` with scalar kind `k`.
    pub(crate) fn with_kind(&self, t: &GType, k: ScalarKind) -> GType {
        match t {
            GType::Vector(_, n) => vec(k, *n),
            _ => GType::Scalar(k),
        }
    }

    fn i64_ev(&mut self, x: u32, k: Option<ScalarKind>) -> R<EV> {
        let t = self.type_of(x)?;
        let ty = self.gtype(t)?;
        let ty2 = match k {
            Some(k) if matches!(ty, GType::Scalar(_) | GType::Vector(..)) => self.with_kind(&ty, k),
            _ => ty,
        };
        Ok(EV::new(self.operand_code(x)?, ty2))
    }

    /// `signedOf(k)(x)`.
    pub(crate) fn i64_signed_of(&mut self, k: ScalarKind, x: u32) -> R<EV> {
        let t = self.type_of(x)?;
        let kk = if self.is_int64(t) { Some(k) } else { None };
        self.i64_ev(x, kk)
    }

    pub(crate) fn finish(&mut self, pre: &[String], id: u32, rt: u32, code: &str) -> R<bool> {
        for l in pre {
            self.emit(l);
        }
        self.def(id, rt, code)?;
        Ok(true)
    }

    fn i64_cmp(&mut self, pre: &mut Vec<String>, w: &crate::spirv::spirv::Words, id: u32, rt: u32, sym: &str, signed: bool) -> R<bool> {
        let k = if signed { ScalarKind::Int64 } else { ScalarKind::Uint64 };
        let a = self.i64_signed_of(k, w[2])?;
        let b = self.i64_signed_of(k, w[3])?;
        if matches!(a.ty, GType::Scalar(_)) {
            let code = larith(&mut self.tr, sym, &a, &b, 0, pre)?.code;
            return self.finish(pre, id, rt, &code);
        }
        let lt = sym == "<" || sym == ">";
        let fname = if scalar_kind(&a.ty) == Some(ScalarKind::Int64) {
            if lt { "_l_lt" } else { "_l_le" }
        } else if lt {
            "_u64_lt"
        } else {
            "_u64_le"
        };
        let f = fp64_helper(&mut self.tr, fname)?.to_string();
        let swap = !(sym == "<" || sym == "<=");
        let rg = self.gtype(rt)?;
        let code = elementwise(&mut self.tr, &a.ty, &rg, &[a.clone(), b], pre, &mut |_, xs: &[String]| {
            Ok(if !swap { format!("{f}({}, {})", xs[0], xs[1]) } else { format!("{f}({}, {})", xs[1], xs[0]) })
        })?
        .code;
        self.finish(pre, id, rt, &code)
    }

    /// Instructions with 64-bit integer results or operands. Returns false when the instruction is not one.
    pub(crate) fn emit_int64(&mut self, ins: &Instruction) -> R<bool> {
        let w = &ins.w;
        let op = ins.op;
        if !has_result(op) {
            return Ok(false);
        }
        let rt = w[0];
        let id = w[1];
        let operands: &[u32] = if op == Op::ExtInst { w.sub(4) } else { w.sub(2) };
        let ires = self.is_int64(rt);
        let iop = operands.iter().any(|x| self.result_types.get(x).map(|t| self.is_int64(*t)).unwrap_or(false));
        if !ires && !iop {
            return Ok(false);
        }
        let mut pre: Vec<String> = Vec::new();
        macro_rules! kres {
            () => {
                self.rk(rt)
            };
        }
        macro_rules! arith {
            ($sym:expr, $a:expr, $b:expr) => {{
                let a = $a;
                let b = $b;
                let code = larith(&mut self.tr, $sym, &a, &b, 0, &mut pre)?.code;
                return self.finish(&pre, id, rt, &code);
            }};
        }
        match op {
            Op::IAdd => {
                let k = kres!();
                arith!("+", self.i64_ev(w[2], k)?, self.i64_ev(w[3], k)?)
            }
            Op::ISub => {
                let k = kres!();
                arith!("-", self.i64_ev(w[2], k)?, self.i64_ev(w[3], k)?)
            }
            Op::IMul => {
                let k = kres!();
                arith!("*", self.i64_ev(w[2], k)?, self.i64_ev(w[3], k)?)
            }
            Op::UMulExtended | Op::SMulExtended => {
                // The product of 128 bits as { low 64 bits, high 64 bits }. The high half of a signed product is that of the unsigned
                // one less each operand where the other is negative.
                let t = self.type_of(w[2])?;
                if !matches!(self.gtype(t)?, GType::Scalar(_)) {
                    return fail("OpUMulExtended of a vector of 64-bit integers");
                }
                let mul = fp64_helper(&mut self.tr, "_u64_mul128")?.to_string();
                let (a, b) = (self.operand_code(w[2])?, self.operand_code(w[3])?);
                let (x, y, p) = (self.tr.fresh("mx"), self.tr.fresh("mx"), self.tr.fresh("mx"));
                pre.push(format!("let {x} = {a};"));
                pre.push(format!("let {y} = {b};"));
                pre.push(format!("let {p} = {mul}({x}, {y});"));
                let mut hi = format!("{p}.zw");
                if op == Op::SMulExtended {
                    let sub = fp64_helper(&mut self.tr, "_u64_sub")?.to_string();
                    let (zero, neg) = ("vec2<u32>(0u, 0u)", |v: &str| format!("(({v}.y & 0x80000000u) != 0u)"));
                    hi = format!("{sub}({sub}({hi}, select({zero}, {y}, {})), select({zero}, {x}, {}))", neg(&x), neg(&y));
                }
                let head = self.wt(rt)?;
                self.finish(&pre, id, rt, &format!("{head}({p}.xy, {hi})"))
            }
            Op::SDiv | Op::UDiv | Op::SRem | Op::UMod => {
                let signed = op == Op::SDiv || op == Op::SRem;
                let k = if signed { ScalarKind::Int64 } else { ScalarKind::Uint64 };
                let sym = if op == Op::SDiv || op == Op::UDiv { "/" } else { "%" };
                let a = self.i64_signed_of(k, w[2])?;
                let b = self.i64_signed_of(k, w[3])?;
                let e = larith(&mut self.tr, sym, &a, &b, 0, &mut pre)?;
                let code = self.to_kind(&e, rt);
                self.finish(&pre, id, rt, &code)
            }
            Op::SMod => {
                // Remainder with the sign of the divisor: r + y when r and y have different signs.
                let y0 = self.i64_signed_of(ScalarKind::Int64, w[3])?;
                let y = self.tr.hoist(&y0, &mut pre, false)?;
                let x0 = self.i64_signed_of(ScalarKind::Int64, w[2])?;
                let rr = larith(&mut self.tr, "%", &x0, &y, 0, &mut pre)?;
                let r = self.tr.hoist(&rr, &mut pre, false)?;
                let add = fp64_helper(&mut self.tr, "_u64_add")?.to_string();
                let code = elementwise(&mut self.tr, &r.ty, &r.ty, &[r.clone(), y], &mut pre, &mut |_, xs: &[String]| {
                    let (a, b) = (&xs[0], &xs[1]);
                    Ok(format!("select({a}, {add}({a}, {b}), any({a} != vec2<u32>(0u, 0u)) && (({a}.y ^ {b}.y) >> 31u) != 0u)"))
                })?
                .code;
                self.finish(&pre, id, rt, &code)
            }
            Op::SNegate | Op::Not => {
                let k = kres!();
                let a = self.i64_ev(w[2], k)?;
                let code = lunary(&mut self.tr, if op == Op::SNegate { "-" } else { "~" }, &a, &mut pre)?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::BitwiseAnd => {
                let k = kres!();
                arith!("&", self.i64_ev(w[2], k)?, self.i64_ev(w[3], k)?)
            }
            Op::BitwiseOr => {
                let k = kres!();
                arith!("|", self.i64_ev(w[2], k)?, self.i64_ev(w[3], k)?)
            }
            Op::BitwiseXor => {
                let k = kres!();
                arith!("^", self.i64_ev(w[2], k)?, self.i64_ev(w[3], k)?)
            }
            Op::ShiftLeftLogical => {
                let k = kres!();
                let a = self.i64_ev(w[2], k)?;
                let b = self.i64_ev(w[3], None)?;
                let code = lshift(&mut self.tr, "<<", &a, &b, &mut pre)?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::ShiftRightLogical | Op::ShiftRightArithmetic if !ires => {
                // A base of 32 bits or fewer shifts in its own width (the 8-bit -128 >> 7 is 1 when logical, the u32 0xffffffff
                // >> 31 is 0xffffffff when arithmetic), by the low word of a 64-bit amount (SPIR-V keeps it below the width).
                let k = if op == Op::ShiftRightLogical { ScalarKind::Uint } else { ScalarKind::Int };
                let st = self.type_of(w[3])?;
                let sh = match self.gtype(st)? {
                    GType::Vector(_, n) => {
                        let amount = self.operand_code(w[3])?;
                        let comps: Vec<String> = (0..n).map(|i| format!("({amount}[{i}]).x")).collect();
                        format!("vec{n}<u32>({})", comps.join(", "))
                    }
                    _ => self.bit_amount(w[3])?,
                };
                let x = self.as_kind(w[2], k)?;
                let code = self.to_result(&format!("({x} >> {sh})"), k, rt)?;
                self.finish(&pre, id, rt, &code)
            }
            Op::ShiftRightLogical | Op::ShiftRightArithmetic => {
                let k = if op == Op::ShiftRightLogical { ScalarKind::Uint64 } else { ScalarKind::Int64 };
                let a = self.i64_signed_of(k, w[2])?;
                let b = self.i64_ev(w[3], None)?;
                let e = lshift(&mut self.tr, ">>", &a, &b, &mut pre)?;
                let code = self.to_kind(&e, rt);
                self.finish(&pre, id, rt, &code)
            }
            Op::IEqual | Op::INotEqual => {
                let a = self.i64_signed_of(ScalarKind::Uint64, w[2])?;
                let b = self.i64_signed_of(ScalarKind::Uint64, w[3])?;
                let ne = op == Op::INotEqual;
                let rg = self.gtype(rt)?;
                let code = elementwise(&mut self.tr, &a.ty, &rg, &[a.clone(), b], &mut pre, &mut |_, xs: &[String]| {
                    Ok(if ne { format!("any({} != {})", xs[0], xs[1]) } else { format!("all({} == {})", xs[0], xs[1]) })
                })?
                .code;
                self.finish(&pre, id, rt, &code)
            }
            Op::SLessThan => self.i64_cmp(&mut pre, w, id, rt, "<", true),
            Op::SLessThanEqual => self.i64_cmp(&mut pre, w, id, rt, "<=", true),
            Op::SGreaterThan => self.i64_cmp(&mut pre, w, id, rt, ">", true),
            Op::SGreaterThanEqual => self.i64_cmp(&mut pre, w, id, rt, ">=", true),
            Op::ULessThan => self.i64_cmp(&mut pre, w, id, rt, "<", false),
            Op::ULessThanEqual => self.i64_cmp(&mut pre, w, id, rt, "<=", false),
            Op::UGreaterThan => self.i64_cmp(&mut pre, w, id, rt, ">", false),
            Op::UGreaterThanEqual => self.i64_cmp(&mut pre, w, id, rt, ">=", false),
            Op::SConvert | Op::UConvert => {
                // Width changes: sign- / zero-extension or truncation (the operand's signedness is the instruction's).
                let k = if op == Op::SConvert {
                    if ires { ScalarKind::Int } else { ScalarKind::Int64 }
                } else if ires {
                    ScalarKind::Uint
                } else {
                    ScalarKind::Uint64
                };
                let src = self.type_of(w[2])?;
                let a = if self.narrow_of(src).is_some() || !self.is_int64(src) {
                    // A narrow or 32-bit integer: sign- or zero-extended to 32 bits first, read as the instruction says.
                    let from = if op == Op::SConvert { ScalarKind::Int } else { ScalarKind::Uint };
                    let code = self.as_kind(w[2], from)?;
                    let ty = self.gtype(src)?;
                    EV::new(code, self.with_kind(&ty, from))
                } else {
                    self.i64_ev(w[2], Some(k))?
                };
                let rk = self.rk(rt).ok_or_else(|| CompileError::internal("Cannot read properties of null"))?;
                let target = self.with_kind(&a.ty, rk);
                let code = self.tr.convert(&a, &target)?.code;
                self.finish(&pre, id, rt, &code)
            }
            Op::ConvertSToF | Op::ConvertUToF | Op::ConvertFToS | Op::ConvertFToU => {
                let a = if op == Op::ConvertSToF {
                    self.i64_signed_of(ScalarKind::Int64, w[2])?
                } else if op == Op::ConvertUToF {
                    self.i64_signed_of(ScalarKind::Uint64, w[2])?
                } else {
                    self.i64_ev(w[2], None)?
                };
                let rg = self.gtype(rt)?;
                let target = if op == Op::ConvertFToS {
                    self.with_kind(&rg, ScalarKind::Int64)
                } else if op == Op::ConvertFToU {
                    self.with_kind(&rg, ScalarKind::Uint64)
                } else {
                    rg
                };
                let e = self.tr.convert(&a, &target)?;
                let code = self.to_kind(&e, rt);
                self.finish(&pre, id, rt, &code)
            }
            Op::Bitcast => {
                // 64-bit integer <-> a 4-vector of 16-bit values: the halves packed into, or unpacked from, the two words.
                let src = self.type_of(w[2])?;
                if ires && self.narrow_of(src).is_some() {
                    let a = self.operand_code(w[2])?;
                    let Some(code) = self.narrow4x16_to_pair(&a, src, &mut pre) else { return fail("unsupported bitcast to a 64-bit integer") };
                    return self.finish(&pre, id, rt, &code);
                }
                if self.narrow_of(rt).is_some() {
                    let a = self.i64_ev(w[2], None)?;
                    let Some(code) = self.pair_to_narrow4x16(&a.code, rt, &mut pre) else { return fail("unsupported bitcast of a 64-bit integer") };
                    return self.finish(&pre, id, rt, &code);
                }
                // 64-bit integer <-> double / ivec2 / uvec2: the same bits (vec2<u32>).
                let a = self.i64_ev(w[2], None)?;
                let k = self.scalar_kind_of(rt);
                let src = self.type_of(w[2])?;
                let code = if ires {
                    if self.scalar_kind_of(src) == Some(ScalarKind::Int) { format!("bitcast<vec2<u32>>({})", a.code) } else { a.code.clone() }
                } else if k == Some(ScalarKind::Int) {
                    format!("bitcast<vec2<i32>>({})", a.code)
                } else {
                    a.code.clone()
                };
                self.finish(&pre, id, rt, &code)
            }
            // Bit counting, reversal and bit fields with a 64-bit operand (or result, or field offset / count).
            Op::BitCount => {
                let t = self.type_of(w[2])?;
                let cnt = if self.is_int64(t) {
                    let a = self.i64_ev(w[2], Some(ScalarKind::Uint64))?;
                    let f = fp64_helper(&mut self.tr, "_u64_popcnt")?.to_string();
                    let out = self.with_kind(&a.ty, ScalarKind::Uint);
                    elementwise(&mut self.tr, &a.ty, &out, &[a.clone()], &mut pre, &mut |_, xs: &[String]| Ok(format!("{f}({})", xs[0])))?
                } else {
                    let a = self.as_kind(w[2], ScalarKind::Uint)?;
                    let g = self.gtype(t)?;
                    EV::new(format!("countOneBits({a})"), self.with_kind(&g, ScalarKind::Uint))
                };
                if ires {
                    let rk = self.rk(rt).ok_or_else(|| CompileError::internal("Cannot read properties of null"))?;
                    let target = self.with_kind(&cnt.ty, rk);
                    let code = self.tr.convert(&cnt, &target)?.code;
                    return self.finish(&pre, id, rt, &code);
                }
                let code = self.to_result(&cnt.code, ScalarKind::Uint, rt)?;
                self.finish(&pre, id, rt, &code)
            }
            Op::BitReverse => {
                let a = self.i64_ev(w[2], Some(ScalarKind::Uint64))?;
                let f = fp64_helper(&mut self.tr, "_u64_brev")?.to_string();
                let e = elementwise(&mut self.tr, &a.ty, &a.ty, &[a.clone()], &mut pre, &mut |_, xs: &[String]| Ok(format!("{f}({})", xs[0])))?;
                let code = self.to_kind(&e, rt);
                self.finish(&pre, id, rt, &code)
            }
            Op::BitFieldInsert | Op::BitFieldSExtract | Op::BitFieldUExtract => {
                let (oi, ci) = if op == Op::BitFieldInsert { (4, 5) } else { (3, 4) };
                let off = self.bit_amount(w[oi])?;
                let cnt = self.bit_amount(w[ci])?;
                if !self.is_int64(rt) {
                    // A 32-bit or narrow base with a 64-bit offset or count.
                    let code = match op {
                        Op::BitFieldInsert => {
                            let k = self.rk(rt);
                            let (a2, a3) = (self.as_kind_opt(w[2], k)?, self.as_kind_opt(w[3], k)?);
                            format!("insertBits({a2}, {a3}, {off}, {cnt})")
                        }
                        Op::BitFieldSExtract => {
                            let a2 = self.as_kind(w[2], ScalarKind::Int)?;
                            self.to_result(&format!("extractBits({a2}, {off}, {cnt})"), ScalarKind::Int, rt)?
                        }
                        _ => {
                            let a2 = self.as_kind(w[2], ScalarKind::Uint)?;
                            self.to_result(&format!("extractBits({a2}, {off}, {cnt})"), ScalarKind::Uint, rt)?
                        }
                    };
                    return self.finish(&pre, id, rt, &code);
                }
                let a = self.i64_ev(w[2], Some(if op == Op::BitFieldSExtract { ScalarKind::Int64 } else { ScalarKind::Uint64 }))?;
                let shape = a.ty.clone();
                let e = if op == Op::BitFieldInsert {
                    let b = self.i64_ev(w[3], Some(ScalarKind::Uint64))?;
                    let f = fp64_helper(&mut self.tr, "_u64_bfi")?.to_string();
                    elementwise(&mut self.tr, &shape, &shape, &[a, b], &mut pre, &mut |_, xs: &[String]| Ok(format!("{f}({}, {}, {off}, {cnt})", xs[0], xs[1])))?
                } else {
                    let f = fp64_helper(&mut self.tr, if op == Op::BitFieldSExtract { "_l_bfx" } else { "_u64_bfx" })?.to_string();
                    elementwise(&mut self.tr, &shape, &shape, &[a], &mut pre, &mut |_, xs: &[String]| Ok(format!("{f}({}, {off}, {cnt})", xs[0])))?
                };
                let code = self.to_kind(&e, rt);
                self.finish(&pre, id, rt, &code)
            }
            Op::Select => self.wide_select(&mut pre, w, id, rt, true),
            Op::CompositeConstruct => {
                if !matches!(self.t(rt)?, SType::Vector { .. }) {
                    return Ok(false);
                }
                self.wide_construct(&mut pre, w, id, rt, true)
            }
            Op::VectorShuffle => self.wide_shuffle(&mut pre, w, id, rt, true),
            Op::ExtInst => {
                let set = self.ext_imports.get(&w[2]).cloned().unwrap_or_default();
                let n = w[3];
                let args: Vec<u32> = w.sub(4).to_vec();
                if set == "SPV_AMD_shader_trinary_minmax" {
                    let unsigned = n == 2 || n == 5 || n == 8;
                    let (f1, f2) = if n <= 3 { ("min", "min") } else if n <= 6 { ("max", "max") } else { ("mid", "") };
                    let mut a: Vec<EV> = Vec::new();
                    for x in &args {
                        a.push(self.i64_signed_of(if unsigned { ScalarKind::Uint64 } else { ScalarKind::Int64 }, *x)?);
                    }
                    let nn = || CompileError::internal("Cannot read properties of undefined (reading 'ty')");
                    if a.len() < 3 {
                        return Err(nn());
                    }
                    let ty0 = a[0].ty.clone();
                    if f1 != "mid" {
                        let ab = emit_int64_builtin(&mut self.tr, f1, &ty0, &[a[0].clone(), a[1].clone()], &mut pre)?.ok_or_else(nn)?;
                        let h = self.tr.hoist(&ab, &mut pre, false)?;
                        let e = emit_int64_builtin(&mut self.tr, f2, &ty0, &[h, a[2].clone()], &mut pre)?.ok_or_else(nn)?;
                        let code = self.to_kind(&e, rt);
                        return self.finish(&pre, id, rt, &code);
                    }
                    let mn0 = emit_int64_builtin(&mut self.tr, "min", &ty0, &[a[0].clone(), a[1].clone()], &mut pre)?.ok_or_else(nn)?;
                    let mn = self.tr.hoist(&mn0, &mut pre, false)?;
                    let mx0 = emit_int64_builtin(&mut self.tr, "max", &ty0, &[a[0].clone(), a[1].clone()], &mut pre)?.ok_or_else(nn)?;
                    let mx = self.tr.hoist(&mx0, &mut pre, false)?;
                    let m20 = emit_int64_builtin(&mut self.tr, "min", &ty0, &[mx, a[2].clone()], &mut pre)?.ok_or_else(nn)?;
                    let m2 = self.tr.hoist(&m20, &mut pre, false)?;
                    let e = emit_int64_builtin(&mut self.tr, "max", &ty0, &[mn, m2], &mut pre)?.ok_or_else(nn)?;
                    let code = self.to_kind(&e, rt);
                    return self.finish(&pre, id, rt, &code);
                }
                if set != "GLSL.std.450" {
                    return Ok(false);
                }
                let (name, signed) = match n {
                    X::SAbs => ("abs", true),
                    X::SSign => ("sign", true),
                    X::SMin => ("min", true),
                    X::UMin => ("min", false),
                    X::SMax => ("max", true),
                    X::UMax => ("max", false),
                    X::SClamp => ("clamp", true),
                    X::UClamp => ("clamp", false),
                    _ => return Ok(false),
                };
                let k = if signed { ScalarKind::Int64 } else { ScalarKind::Uint64 };
                let mut evs = Vec::new();
                for x in &args {
                    evs.push(self.i64_signed_of(k, *x)?);
                }
                let rg = self.gtype(rt)?;
                let r = emit_int64_builtin(&mut self.tr, name, &rg, &evs, &mut pre)?;
                let Some(r) = r else { return fail(format!("unsupported 64-bit integer operation {name}")) };
                let code = self.to_kind(&r, rt);
                self.finish(&pre, id, rt, &code)
            }
            _ => Ok(false),
        }
    }

    /// Shared by the double / 64-bit integer paths: OpSelect.
    pub(crate) fn wide_select(&mut self, pre: &mut Vec<String>, w: &crate::spirv::spirv::Words, id: u32, rt: u32, tf: bool) -> R<bool> {
        let c = self.wide_ev_t(w[2], tf)?;
        let a = self.wide_ev_t(w[3], tf)?;
        let b = self.wide_ev_t(w[4], tf)?;
        if matches!(c.ty, GType::Scalar(_)) {
            if matches!(a.ty, GType::Scalar(_)) {
                return self.finish(pre, id, rt, &format!("select({}, {}, {})", b.code, a.code, c.code));
            }
            let tmp = self.tr.fresh("sel");
            let wt = self.wt(rt)?;
            self.emit(&format!("var {tmp}: {wt};"));
            self.emit(&format!("if ({}) {{ {tmp} = {}; }} else {{ {tmp} = {}; }}", c.code, a.code, b.code));
            return self.finish(pre, id, rt, &tmp);
        }
        let code = elementwise(&mut self.tr, &a.ty, &a.ty, &[c, a.clone(), b], pre, &mut |_, xs: &[String]| {
            Ok(format!("select({}, {}, {})", xs[2], xs[1], xs[0]))
        })?
        .code;
        self.finish(pre, id, rt, &code)
    }

    /// `ev(x)` of the double / 64-bit paths: `{ code: operandCode(x), ty: gtype(typeOf(x)) }`.
    pub(crate) fn wide_ev(&mut self, x: u32) -> R<EV> {
        let code = self.operand_code(x)?;
        let t = self.type_of(x)?;
        Ok(EV::new(code, self.gtype(t)?))
    }

    /// `ev(x)` of the 64-bit integer path: the type is looked up before the operand.
    pub(crate) fn wide_ev_t(&mut self, x: u32, type_first: bool) -> R<EV> {
        if !type_first {
            return self.wide_ev(x);
        }
        let t = self.type_of(x)?;
        let ty = self.gtype(t)?;
        Ok(EV::new(self.operand_code(x)?, ty))
    }

    /// Shared: OpCompositeConstruct of vectors.
    pub(crate) fn wide_construct(&mut self, pre: &mut Vec<String>, w: &crate::spirv::spirv::Words, id: u32, rt: u32, tf: bool) -> R<bool> {
        let mut comps: Vec<String> = Vec::new();
        for x in w.get(2..).unwrap_or(&[]) {
            let e = self.wide_ev_t(*x, tf)?;
            if let GType::Vector(_, n) = &e.ty {
                let h = self.tr.hoist(&e, pre, false)?.code;
                for i in 0..*n {
                    comps.push(format!("{h}[{i}]"));
                }
            } else {
                comps.push(e.code);
            }
        }
        let head = self.wt(rt)?;
        self.finish(pre, id, rt, &format!("{head}({})", comps.join(", ")))
    }

    /// Shared: OpVectorShuffle of vectors.
    pub(crate) fn wide_shuffle(&mut self, pre: &mut Vec<String>, w: &crate::spirv::spirv::Words, id: u32, rt: u32, tf: bool) -> R<bool> {
        let n1 = self.comp_count(self.type_of(w[2])?)?;
        let e1 = self.wide_ev_t(w[2], tf)?;
        let v1 = self.tr.hoist(&e1, pre, false)?.code;
        let e2 = self.wide_ev_t(w[3], tf)?;
        let v2 = self.tr.hoist(&e2, pre, false)?.code;
        let comps: Vec<String> = w
            .get(4..).unwrap_or(&[]).iter()
            .map(|c| {
                if *c == 0xffff_ffff {
                    format!("{v1}[0]")
                } else if (*c as i64) < n1 {
                    format!("{v1}[{c}]")
                } else {
                    format!("{v2}[{}]", *c as i64 - n1)
                }
            })
            .collect();
        let head = self.wt(rt)?;
        self.finish(pre, id, rt, &format!("{head}({})", comps.join(", ")))
    }

    /// An EV of 64-bit integer type retyped to the signedness of SPIR-V type `rt` (same bits).
    pub(crate) fn to_kind(&self, e: &EV, _rt: u32) -> String {
        e.code.clone()
    }

    /// A bit field offset or count operand as a u32 expression (the low word of a 64-bit one).
    fn bit_amount(&mut self, x: u32) -> R<String> {
        let t = self.type_of(x)?;
        if self.is_int64(t) {
            return Ok(format!("({}).x", self.operand_code(x)?));
        }
        self.as_kind(x, ScalarKind::Uint)
    }
}
