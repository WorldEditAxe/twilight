//! Cooperative matrices (SPV_KHR_cooperative_matrix).
//!
//! A cooperative matrix is shared by the invocations of a subgroup, each holding a part of it. WGSL has nothing to spread
//! a matrix over invocations with, so every invocation here holds the whole matrix, as an array of its `rows * cols`
//! components, row by row: a load reads all of them from memory, a multiply-add computes all of the product, a store
//! writes all of them (the invocations of the subgroup write the same values to the same places). `OpCooperativeMatrixLengthKHR`
//! is then the number of components of the matrix, and the component `i` of an invocation is the same element in each of
//! them, which is all a shader may rely on.
use crate::consteval::ConstScalar;
use crate::spirv::spirv::{Instruction, Op};
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::Idx;

/// MemoryLayout of a load and a store.
const LAYOUT_ROW_MAJOR: u32 = 0;
/// Cooperative matrix operands of a multiply-add.
const OPERAND_A_SIGNED: u32 = 0x1;
const OPERAND_B_SIGNED: u32 = 0x2;
const OPERAND_C_SIGNED: u32 = 0x4;
const OPERAND_RESULT_SIGNED: u32 = 0x8;
const OPERAND_SATURATING: u32 = 0x10;

impl SpirvFrontend {
    /// The component type and the size of a cooperative matrix type.
    fn coop_type(&self, ty: u32) -> R<(u32, i64, i64)> {
        match self.t(ty)? {
            SType::CoopMat { elem, rows, cols, .. } => Ok((elem, rows, cols)),
            _ => fail("expected a cooperative matrix type"),
        }
    }

    fn is_coop_type(&self, ty: u32) -> bool {
        matches!(self.types.get(&ty), Some(SType::CoopMat { .. }))
    }

    /// `code` (a component of the type `ety`) as a value of the scalar kind `k`, the way `as_kind` reads an operand.
    fn coop_as(&self, code: &str, ety: u32, k: ScalarKind) -> R<String> {
        let sk = self.scalar_kind_of(ety);
        if sk == Some(k) || sk.is_none() {
            return Ok(code.to_string());
        }
        let is_int = |x: Option<ScalarKind>| x == Some(ScalarKind::Int) || x == Some(ScalarKind::Uint);
        if is_int(sk) && is_int(Some(k)) {
            if let Some(c) = self.narrow_reinterpret(code, ety, k) {
                return Ok(c);
            }
            return Ok(format!("bitcast<{}>({code})", self.wt_kind(ety, k)?));
        }
        Ok(code.to_string())
    }

    /// The pointer to the component of the matrix in the row (or column) `major` at the place `minor` of it: elements of the
    /// array `base` points into are `stride` apart per row. When they are vectors the components of a row follow each other
    /// through them, so the stride and the elements count vectors.
    fn coop_elem_ptr(&mut self, base: &Ptr, major: &str, stride: &str, minor: &str) -> R<Ptr> {
        let lanes = match self.t(base.ty)? {
            SType::Vector { n, .. } => Some(n),
            _ => None,
        };
        let at = match lanes {
            Some(n) => format!("({major} * {stride} + {minor} / {n}u)"),
            None => format!("({major} * {stride} + {minor})"),
        };
        let elem = if let Some(parent) = &base.elem_of {
            let (pp, pi) = (parent.0.clone(), parent.1.clone());
            self.step(&pp, &Idx { c: None, code: format!("(u32({pi}) + {at})"), wide: None })?
        } else if base.kind == PKind::Raw {
            // (A pointer that is a value: the elements are packed.)
            let Some(rp) = base.raw.as_deref().cloned() else { return fail("internal: raw pointer without location") };
            let bytes = self.wg_layout(base.ty)?.0;
            let mut q = base.clone();
            q.raw = Some(Box::new(rp.plus_idx(&Idx { c: None, code: at, wide: None }, bytes)));
            q
        } else {
            return fail("a cooperative matrix is loaded from and stored to the elements of an array");
        };
        match lanes {
            Some(n) => self.step(&elem, &Idx { c: None, code: format!("({minor} % {n}u)"), wide: None }),
            None => Ok(elem),
        }
    }

    /// The element at row `major` / column `minor` of a matrix in memory behind an untyped pointer (already retyped to the
    /// component type): its stride is in bytes.
    fn coop_elem_ptr_bytes(&mut self, base: &Ptr, major: &str, stride: &str, minor: &str) -> R<Ptr> {
        let Some(rp) = base.raw.as_deref().cloned().filter(|_| base.kind == PKind::Raw) else {
            return fail("a cooperative matrix is loaded from and stored to memory of explicit layout through an untyped pointer");
        };
        let bytes = self.wg_layout(base.ty)?.0;
        let at = format!("({major} * {stride} + {minor} * {bytes}u)");
        let mut q = base.clone();
        q.raw = Some(Box::new(rp.plus_idx(&Idx { c: None, code: at, wide: None }, 1)));
        Ok(q)
    }

    /// A memory component (`code`, of the type `mt`) as a component `et` of a matrix, and the other way round: the signedness
    /// of an integer may differ, and so may the width of integers (of at most 32 bits) and of floats (a conversion, as a
    /// constructor of the other type would make it: an integer is extended by its own signedness).
    pub(crate) fn coop_mem_elem(&mut self, code: &str, from: u32, to: u32) -> R<String> {
        if from == to {
            return Ok(code.to_string());
        }
        let (fk, tk) = (self.scalar_kind_of(from), self.scalar_kind_of(to));
        let widths = |s: &Self, t: u32| match s.types.get(&t) {
            Some(SType::Int { width, .. } | SType::Float { width }) => Some(*width),
            _ => None,
        };
        let (fw, tw) = (widths(self, from), widths(self, to));
        if fk.is_some() && fw == tw {
            if fk == tk {
                return Ok(code.to_string());
            }
            if let Some(tk) = tk {
                let c = self.coop_as(code, from, tk)?;
                return Ok(self.normalize_narrow(to, &c));
            }
        }
        if let (Some(fk), Some(tk), Some(fw), Some(tw)) = (fk, tk, fw, tw) {
            let int = |k: ScalarKind| k == ScalarKind::Int || k == ScalarKind::Uint;
            if int(fk) && int(tk) && fw <= 32 && tw <= 32 {
                // (A narrow integer is held in a word, extended by its signedness: only the kind of the word may change.)
                let c = if fk == tk { code.to_string() } else { format!("bitcast<{}>({code})", self.wt_kind(to, tk)?) };
                return Ok(self.normalize_narrow(to, &c));
            }
            if fk == ScalarKind::Float && tk == ScalarKind::Float {
                let c = format!("{}({code})", self.wt_kind(to, tk)?);
                return Ok(self.normalize_narrow(to, &c));
            }
        }
        fail("the component type of a cooperative matrix differs from the type of the memory it is loaded from")
    }

    pub(crate) fn emit_coopmat(&mut self, ins: &Instruction) -> R<bool> {
        let w = &ins.w;
        let op = ins.op;
        match op {
            Op::CooperativeMatrixLengthKHR | Op::CooperativeMatrixLengthNV => {
                let (_, rows, cols) = self.coop_type(w[2])?;
                let c = self.to_result(&format!("{}u", rows * cols), ScalarKind::Uint, w[0])?;
                self.def(w[1], w[0], &c)?;
                return Ok(true);
            }
            Op::CooperativeMatrixLoadKHR | Op::CooperativeMatrixLoadNV => {
                self.coop_load(ins)?;
                return Ok(true);
            }
            Op::CooperativeMatrixStoreKHR | Op::CooperativeMatrixStoreNV => {
                self.coop_store(ins)?;
                return Ok(true);
            }
            Op::CooperativeMatrixMulAddKHR | Op::CooperativeMatrixMulAddNV => {
                self.coop_mul_add(ins)?;
                return Ok(true);
            }
            Op::CooperativeMatrixGetCoordinateEXT => {
                // Component `i` of every invocation is the element `i` of the matrix, row by row.
                let (_, _, cols) = self.coop_type(self.type_of(w[2])?)?;
                let i = self.as_kind(w[3], ScalarKind::Uint)?;
                let c = format!("vec2<u32>(({i}) / {cols}u, ({i}) % {cols}u)");
                let c = self.to_result(&c, ScalarKind::Uint, w[0])?;
                self.def(w[1], w[0], &c)?;
                return Ok(true);
            }
            Op::CooperativeMatrixConvertUseEXT => {
                self.coop_convert_use(ins)?;
                return Ok(true);
            }
            Op::CooperativeMatrixReduceEXT => {
                self.coop_reduce(ins)?;
                return Ok(true);
            }
            Op::CooperativeMatrixPerElementOpEXT => {
                self.coop_per_element(ins)?;
                return Ok(true);
            }
            _ => {}
        }
        let elementwise = matches!(
            op,
            Op::CompositeConstruct
                | Op::FNegate
                | Op::SNegate
                | Op::FConvert
                | Op::SConvert
                | Op::UConvert
                | Op::ConvertFToS
                | Op::ConvertFToU
                | Op::ConvertSToF
                | Op::ConvertUToF
                | Op::Bitcast
                | Op::FAdd
                | Op::FSub
                | Op::FMul
                | Op::FDiv
                | Op::IAdd
                | Op::ISub
                | Op::IMul
                | Op::SDiv
                | Op::UDiv
                | Op::MatrixTimesScalar
        );
        if !elementwise || w.len() < 2 || !self.is_coop_type(w[0]) {
            return Ok(false);
        }
        self.coop_elementwise(ins)?;
        Ok(true)
    }

    /// The layout and the stride (a `u32` expression) of a load or a store: the operands from `at` on (`OpCooperativeMatrix*NV` has
    /// the stride and then a boolean that says whether the matrix is column major).
    fn coop_layout(&mut self, w: &crate::spirv::spirv::Words, at: usize, rows: i64, cols: i64, nv: bool) -> R<(bool, String)> {
        if nv {
            let stride = self.as_kind(w[at], ScalarKind::Uint)?;
            let column_major = match self.const_val(w[at + 1])? {
                CVal::S(ConstScalar::Bool(b)) => b,
                CVal::S(ConstScalar::Num(n)) => n != 0.0,
                _ => return fail("the column major operand of a cooperative matrix load or store is not a constant"),
            };
            return Ok((!column_major, stride));
        }
        let layout = self.const_int(w[at])? as u32;
        let row_major = layout == LAYOUT_ROW_MAJOR;
        let stride = match w.get(at + 1) {
            // (The memory operand that may follow is for the memory model; this memory is read as it is.)
            Some(&s) => self.as_kind(s, ScalarKind::Uint)?,
            None => format!("{}u", if row_major { cols } else { rows }),
        };
        Ok((row_major, stride))
    }

    fn coop_load(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (et, rows, cols) = self.coop_type(rt)?;
        let untyped = self.result_types.get(&w[2]).is_some_and(|t| self.is_untyped_ptr_type(*t));
        let base = self.ptr_for(w[2], et)?;
        let (row_major, stride) = self.coop_layout(w, 3, rows, cols, ins.op == Op::CooperativeMatrixLoadNV)?;
        let stride_v = self.tr.fresh("cs");
        self.emit(&format!("let {stride_v} = {stride};"));
        let (t, r, c) = (self.tr.fresh("cm"), self.tr.fresh("cr"), self.tr.fresh("cc"));
        let wt = self.wt(rt)?;
        self.emit(&format!("var {t}: {wt};"));
        self.emit(&format!("for (var {r} = 0u; {r} < {rows}u; {r}++) {{"));
        self.emit(&format!("for (var {c} = 0u; {c} < {cols}u; {c}++) {{"));
        let (major, minor) = if row_major { (&r, &c) } else { (&c, &r) };
        let ep = if untyped { self.coop_elem_ptr_bytes(&base, major, &stride_v, minor)? } else { self.coop_elem_ptr(&base, major, &stride_v, minor)? };
        let v = self.load(&ep)?;
        let v = self.coop_mem_elem(&v, ep.ty, et)?;
        self.emit(&format!("{t}[{r} * {cols}u + {c}] = {v};"));
        self.emit("}");
        self.emit("}");
        self.def(id, rt, &t)
    }

    fn coop_store(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let ot = self.type_of(w[1])?;
        let (et, rows, cols) = self.coop_type(ot)?;
        let untyped = self.result_types.get(&w[0]).is_some_and(|t| self.is_untyped_ptr_type(*t));
        let base = self.ptr_for(w[0], et)?;
        let (row_major, stride) = self.coop_layout(w, 2, rows, cols, ins.op == Op::CooperativeMatrixStoreNV)?;
        let stride_v = self.tr.fresh("cs");
        self.emit(&format!("let {stride_v} = {stride};"));
        let (obj, r, c) = (self.tr.fresh("cm"), self.tr.fresh("cr"), self.tr.fresh("cc"));
        let wt = self.wt(ot)?;
        let o = self.operand_code(w[1])?;
        self.emit(&format!("var {obj}: {wt} = {o};"));
        self.emit(&format!("for (var {r} = 0u; {r} < {rows}u; {r}++) {{"));
        self.emit(&format!("for (var {c} = 0u; {c} < {cols}u; {c}++) {{"));
        let (major, minor) = if row_major { (&r, &c) } else { (&c, &r) };
        let ep = if untyped { self.coop_elem_ptr_bytes(&base, major, &stride_v, minor)? } else { self.coop_elem_ptr(&base, major, &stride_v, minor)? };
        let v = self.coop_mem_elem(&format!("{obj}[{r} * {cols}u + {c}]"), et, ep.ty)?;
        for l in self.store(&ep, &v)? {
            self.emit(&l);
        }
        self.emit("}");
        self.emit("}");
        Ok(())
    }

    /// OpCooperativeMatrixMulAddKHR: `A * B + C`, every component the sum of the products of a row of `A` and a column of
    /// `B` and the component of `C`. A float result is accumulated in single precision and rounded to its type; an
    /// integer one in 32 bits, with the signedness the operands say, and clamped when the accumulation saturates (the
    /// products of 8 and 16-bit components are summed exactly, `C` is added with the clamp).
    fn coop_mul_add(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (at, bt, ct) = (self.type_of(w[2])?, self.type_of(w[3])?, self.type_of(w[4])?);
        let (ea, m, k) = self.coop_type(at)?;
        let (eb, k2, n) = self.coop_type(bt)?;
        let (ec, ..) = self.coop_type(ct)?;
        let (er, ..) = self.coop_type(rt)?;
        if k != k2 {
            return fail("cooperative matrix multiply-add of matrices whose sizes do not fit");
        }
        // (`OpCooperativeMatrixMulAddNV` has no operands: the signedness of each matrix is that of its component type.)
        let ops = if ins.op == Op::CooperativeMatrixMulAddNV {
            let signed = |s: &Self, t: u32, bit: u32| if s.scalar_kind_of(t) == Some(ScalarKind::Int) { bit } else { 0 };
            signed(self, ea, OPERAND_A_SIGNED) | signed(self, eb, OPERAND_B_SIGNED) | signed(self, ec, OPERAND_C_SIGNED) | signed(self, er, OPERAND_RESULT_SIGNED)
        } else {
            w.get(5).copied().unwrap_or(0)
        };
        let (a, b, c) = (self.tr.fresh("ca"), self.tr.fresh("cb"), self.tr.fresh("cc"));
        let res = self.tr.fresh("cm");
        for (name, ty, src) in [(&a, at, w[2]), (&b, bt, w[3]), (&c, ct, w[4])] {
            let wt = self.wt(ty)?;
            let code = self.operand_code(src)?;
            self.emit(&format!("var {name}: {wt} = {code};"));
        }
        let wt = self.wt(rt)?;
        self.emit(&format!("var {res}: {wt};"));
        let (mi, ni, ki) = (self.tr.fresh("cr"), self.tr.fresh("cc"), self.tr.fresh("ck"));
        self.emit(&format!("for (var {mi} = 0u; {mi} < {m}u; {mi}++) {{"));
        self.emit(&format!("for (var {ni} = 0u; {ni} < {n}u; {ni}++) {{"));
        let is_float = self.scalar_kind_of(er) == Some(ScalarKind::Float);
        let acc = self.tr.fresh("acc");
        let (ai, bi) = (format!("{a}[{mi} * {k}u + {ki}]"), format!("{b}[{ki} * {n}u + {ni}]"));
        let ci = format!("{c}[{mi} * {n}u + {ni}]");
        if is_float {
            let cv = self.coop_as(&ci, ec, ScalarKind::Float)?;
            self.emit(&format!("var {acc}: f32 = {cv};"));
            self.emit(&format!("for (var {ki} = 0u; {ki} < {k}u; {ki}++) {{ {acc} = {acc} + {ai} * {bi}; }}"));
            let r = self.normalize_narrow(er, &acc);
            self.emit(&format!("{res}[{mi} * {n}u + {ni}] = {r};"));
        } else {
            let kind = |signed: bool| if signed { ScalarKind::Int } else { ScalarKind::Uint };
            let (sa, sb, sc, sr) = (ops & OPERAND_A_SIGNED != 0, ops & OPERAND_B_SIGNED != 0, ops & OPERAND_C_SIGNED != 0, ops & OPERAND_RESULT_SIGNED != 0);
            // (The products are summed as signed 32-bit integers: those of 8 and 16-bit components cannot overflow.)
            let to_i = |s: &Self, code: &str, ety: u32, signed: bool| -> R<String> {
                let v = s.coop_as(code, ety, kind(signed))?;
                Ok(if signed { v } else { format!("bitcast<i32>({v})") })
            };
            let (av, bv) = (to_i(self, &ai, ea, sa)?, to_i(self, &bi, eb, sb)?);
            let cv = to_i(self, &ci, ec, sc)?;
            self.emit(&format!("var {acc}: i32 = 0i;"));
            self.emit(&format!("for (var {ki} = 0u; {ki} < {k}u; {ki}++) {{ {acc} = {acc} + {av} * {bv}; }}"));
            let sum = acc;
            let r = if ops & OPERAND_SATURATING == 0 {
                format!("{cv} + {sum}")
            } else if sr {
                // Signed: overflow when both addends have the sign the sum lacks.
                format!(
                    "select({cv} + {sum}, select(2147483647i, bitcast<i32>(0x80000000u), {cv} < 0i), (({cv} ^ ({cv} + {sum})) & ({sum} ^ ({cv} + {sum}))) < 0i)"
                )
            } else {
                // Unsigned: the sum is a signed addend to a 32-bit unsigned value.
                let cu = format!("bitcast<u32>({cv})");
                format!(
                    "bitcast<i32>(select(select({cu} - u32(-{sum}), 0u, {cu} < u32(-{sum})), select({cu} + u32({sum}), 0xffffffffu, ({cu} + u32({sum})) < {cu}), {sum} >= 0i))"
                )
            };
            let rk = self.scalar_kind_of(er).unwrap_or(ScalarKind::Int);
            let r = if rk == ScalarKind::Int { r } else { format!("bitcast<u32>({r})") };
            let r = self.normalize_narrow(er, &r);
            self.emit(&format!("{res}[{mi} * {n}u + {ni}] = {r};"));
        }
        self.emit("}");
        self.emit("}");
        self.def(id, rt, &res)
    }

    /// A call of the SPIR-V function `f`; its parameters that are pointers (the front ends pass arguments of `const in` that way)
    /// get a variable of their own.
    fn coop_call(&mut self, f: u32, args: &[String]) -> R<String> {
        let ptypes: Vec<u32> = self.functions.get(&f).map(|f| f.params.iter().map(|p| p.1).collect()).unwrap_or_default();
        let mut out = Vec::new();
        for (i, a) in args.iter().enumerate() {
            match ptypes.get(i).and_then(|t| self.types.get(t)).cloned() {
                Some(SType::Pointer { pointee, .. }) => {
                    let v = self.tr.fresh("ca");
                    let wt = self.wt(pointee)?;
                    self.emit(&format!("var {v}: {wt} = {a};"));
                    out.push(format!("&{v}"));
                }
                _ => out.push(a.clone()),
            }
        }
        Ok(format!("{}({})", self.fn_name(f), out.join(", ")))
    }

    /// The component `el` (of the component type `se`) converted to the component type `re` the way a C cast does: a signed
    /// or unsigned integer keeps its value (so its bits are reinterpreted when the signedness differs and then wrapped to the
    /// width), a float is rounded to the format (saturating to the largest finite float8 when the instruction asks).
    fn coop_convert_elem(&mut self, el: &str, se: u32, re: u32, id: u32) -> R<String> {
        if se == re {
            return Ok(el.to_string());
        }
        let (sk, rk) = (self.scalar_kind_of(se), self.scalar_kind_of(re));
        let (Some(sk), Some(rk)) = (sk, rk) else { return fail("cooperative matrix component conversion of an unsupported type") };
        let target = self.wt_kind(re, rk)?;
        let v = match (sk == ScalarKind::Float, rk == ScalarKind::Float) {
            (true, true) => {
                if self.deco(id, crate::spirv::spirv::Decoration::SaturatedToLargestFloat8NormalConversionEXT).is_some() {
                    self.float8_saturate(re, el)
                } else {
                    el.to_string()
                }
            }
            (false, true) => {
                let v = format!("{target}({el})");
                if self.deco(id, crate::spirv::spirv::Decoration::SaturatedToLargestFloat8NormalConversionEXT).is_some() {
                    self.float8_saturate(re, &v)
                } else {
                    v
                }
            }
            (true, false) => format!("{target}({el})"),
            (false, false) if sk == rk => el.to_string(),
            (false, false) => format!("bitcast<{target}>({el})"),
        };
        Ok(self.normalize_narrow(re, &v))
    }

    /// OpCooperativeMatrixConvertUseEXT: the components for another use (and component type); when the result is decorated
    /// `CooperativeMatrixTransposeEXT` (an accumulator turned into an operand of the product) they are transposed.
    fn coop_convert_use(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (re, rows, cols) = self.coop_type(rt)?;
        let st = self.type_of(w[2])?;
        let (se, srows, scols) = self.coop_type(st)?;
        let src = self.operand_code(w[2])?;
        if (rows, cols) == (srows, scols) && se == re && self.deco(id, crate::spirv::spirv::Decoration::CooperativeMatrixTransposeEXT).is_none() {
            return self.def(id, rt, &src);
        }
        let transposed = self.deco(id, crate::spirv::spirv::Decoration::CooperativeMatrixTransposeEXT).is_some();
        if (rows, cols) != if transposed { (scols, srows) } else { (srows, scols) } {
            return fail("cooperative matrix conversion between different shapes");
        }
        let (s, t, r, c) = (self.tr.fresh("cx"), self.tr.fresh("cm"), self.tr.fresh("cr"), self.tr.fresh("cc"));
        let (wt, swt) = (self.wt(rt)?, self.wt(st)?);
        self.emit(&format!("var {s}: {swt} = {src};"));
        self.emit(&format!("var {t}: {wt};"));
        self.emit(&format!("for (var {r} = 0u; {r} < {rows}u; {r}++) {{"));
        self.emit(&format!("for (var {c} = 0u; {c} < {cols}u; {c}++) {{"));
        let from = if transposed { format!("{s}[{c} * {scols}u + {r}]") } else { format!("{s}[{r} * {scols}u + {c}]") };
        let v = self.coop_convert_elem(&from, se, re, id)?;
        self.emit(&format!("{t}[{r} * {cols}u + {c}] = {v};"));
        self.emit("}");
        self.emit("}");
        self.def(id, rt, &t)
    }

    /// OpCooperativeMatrixReduceEXT: the combining function applied to the components of every row (1), column (2) or both
    /// (3), or to each 2x2 block (4); the result holds the combined value at each of the components that took part (so a row
    /// reduction fills a whole row of the result, whatever its width).
    fn coop_reduce(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let at = self.type_of(w[2])?;
        let (ae, arows, acols) = self.coop_type(at)?;
        let (_, rrows, rcols) = self.coop_type(rt)?;
        let mode = w[3];
        let f = w[4];
        let a = self.tr.fresh("cx");
        let (wa, wr) = (self.wt(at)?, self.wt(rt)?);
        let code = self.operand_code(w[2])?;
        self.emit(&format!("var {a}: {wa} = {code};"));
        let out = self.tr.fresh("cm");
        self.emit(&format!("var {out}: {wr};"));
        let (i, j, k, l) = (self.tr.fresh("cr"), self.tr.fresh("cc"), self.tr.fresh("ck"), self.tr.fresh("cl"));
        let acc = self.tr.fresh("acc");
        let at_ = |r: &str, c: &str| format!("{a}[({r}) * {acols}u + ({c})]");
        let ewt = self.wt(ae)?;
        self.emit(&format!("for (var {i} = 0u; {i} < {rrows}u; {i}++) {{"));
        self.emit(&format!("for (var {j} = 0u; {j} < {rcols}u; {j}++) {{"));
        match mode {
            1 | 2 | 3 => {
                // The span of rows and columns the combination covers for the component (i, j).
                let (r0, r1, c0, c1) = match mode {
                    1 => (i.clone(), format!("{i} + 1u"), "0u".to_string(), format!("{acols}u")),
                    2 => ("0u".to_string(), format!("{arows}u"), j.clone(), format!("{j} + 1u")),
                    _ => ("0u".to_string(), format!("{arows}u"), "0u".to_string(), format!("{acols}u")),
                };
                self.emit(&format!("var {acc}: {ewt} = {};", at_(&r0, &c0)));
                self.emit(&format!("for (var {k} = {r0}; {k} < {r1}; {k}++) {{"));
                self.emit(&format!("for (var {l} = {c0}; {l} < {c1}; {l}++) {{"));
                self.emit(&format!("if ({k} == {r0} && {l} == {c0}) {{ continue; }}"));
                let call = self.coop_call(f, &[acc.clone(), at_(&k, &l)])?;
                self.emit(&format!("{acc} = {call};"));
                self.emit("}");
                self.emit("}");
            }
            4 => {
                let (r, c) = (format!("{i} * 2u"), format!("{j} * 2u"));
                self.emit(&format!("var {acc}: {ewt} = {};", at_(&r, &c)));
                for (dr, dc) in [(0, 1), (1, 0), (1, 1)] {
                    let call = self.coop_call(f, &[acc.clone(), at_(&format!("{r} + {dr}u"), &format!("{c} + {dc}u"))])?;
                    self.emit(&format!("{acc} = {call};"));
                }
            }
            _ => return fail("unsupported cooperative matrix reduction"),
        }
        self.emit(&format!("{out}[{i} * {rcols}u + {j}] = {acc};"));
        self.emit("}");
        self.emit("}");
        self.def(id, rt, &out)
    }

    /// OpCooperativeMatrixPerElementOpEXT: the function called for each component with its row, column and value and the
    /// operands (a matrix operand contributes its component of the same place).
    fn coop_per_element(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let at = self.type_of(w[2])?;
        let (_, rows, cols) = self.coop_type(at)?;
        let f = w[3];
        let a = self.tr.fresh("cx");
        let wa = self.wt(at)?;
        let code = self.operand_code(w[2])?;
        self.emit(&format!("var {a}: {wa} = {code};"));
        // The operands that are matrices are copied to a variable to index.
        let mut extras: Vec<(String, bool)> = Vec::new();
        for &x in w.sub(4) {
            let ty = self.type_of(x)?;
            let c = self.operand_code(x)?;
            if self.is_coop_type(ty) {
                let v = self.tr.fresh("cx");
                let wt = self.wt(ty)?;
                self.emit(&format!("var {v}: {wt} = {c};"));
                extras.push((v, true));
            } else {
                extras.push((c, false));
            }
        }
        let out = self.tr.fresh("cm");
        let wr = self.wt(rt)?;
        self.emit(&format!("var {out}: {wr};"));
        let (r, c) = (self.tr.fresh("cr"), self.tr.fresh("cc"));
        self.emit(&format!("for (var {r} = 0u; {r} < {rows}u; {r}++) {{"));
        self.emit(&format!("for (var {c} = 0u; {c} < {cols}u; {c}++) {{"));
        let idx = format!("{r} * {cols}u + {c}");
        let mut args = vec![r.clone(), c.clone(), format!("{a}[{idx}]")];
        for (e, is_matrix) in &extras {
            args.push(if *is_matrix { format!("{e}[{idx}]") } else { e.clone() });
        }
        let call = self.coop_call(f, &args)?;
        self.emit(&format!("{out}[{idx}] = {call};"));
        self.emit("}");
        self.emit("}");
        self.def(id, rt, &out)
    }

    /// The instructions that compute a matrix from matrices and scalars component by component.
    fn coop_elementwise(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let (rt, id) = (w[0], w[1]);
        let (re, rows, cols) = self.coop_type(rt)?;
        let n = rows * cols;
        let rk = self.scalar_kind_of(re);
        // The operands: a matrix is copied to a variable (indexed by the loop), a scalar is the value.
        let mut args: Vec<(String, u32, bool)> = Vec::new();
        let operand_ids: Vec<u32> = match op {
            Op::CompositeConstruct => w.sub(2).iter().copied().take(1).collect(),
            Op::FNegate | Op::SNegate | Op::FConvert | Op::SConvert | Op::UConvert | Op::ConvertFToS | Op::ConvertFToU | Op::ConvertSToF
            | Op::ConvertUToF | Op::Bitcast => vec![w[2]],
            Op::FAdd | Op::FSub | Op::FMul | Op::FDiv | Op::IAdd | Op::ISub | Op::IMul | Op::SDiv | Op::UDiv | Op::MatrixTimesScalar => vec![w[2], w[3]],
            _ => return fail(format!("unsupported cooperative matrix instruction {op}")),
        };
        for src in operand_ids {
            let ty = self.type_of(src)?;
            let code = self.operand_code(src)?;
            if self.is_coop_type(ty) {
                let v = self.tr.fresh("cx");
                let wt = self.wt(ty)?;
                self.emit(&format!("var {v}: {wt} = {code};"));
                args.push((v, ty, true));
            } else {
                args.push((code, ty, false));
            }
        }
        let t = self.tr.fresh("cm");
        let i = self.tr.fresh("ci");
        let wt = self.wt(rt)?;
        self.emit(&format!("var {t}: {wt};"));
        self.emit(&format!("for (var {i} = 0u; {i} < {n}u; {i}++) {{"));
        // A conversion decorated `CooperativeMatrixTransposeEXT` takes the component (row, column) from (column, row).
        let transposed = self.deco(id, crate::spirv::spirv::Decoration::CooperativeMatrixTransposeEXT).is_some();
        // The operand `k` as a value of the kind `kind`.
        let get = |this: &mut Self, k: usize, kind: Option<ScalarKind>| -> R<String> {
            let (code, ty, is_m) = args[k].clone();
            let (el, ety) = if is_m {
                let (ety, _, scols) = this.coop_type(ty)?;
                let at = if transposed { format!("({i} % {cols}u) * {scols}u + {i} / {cols}u") } else { i.clone() };
                (format!("{code}[{at}]"), ety)
            } else {
                (code, ty)
            };
            match kind {
                Some(kind) => this.coop_as(&el, ety, kind),
                None => Ok(el),
            }
        };
        let val = match op {
            Op::CompositeConstruct => get(self, 0, rk)?,
            Op::FNegate => format!("(-{})", get(self, 0, None)?),
            Op::SNegate => {
                let a = get(self, 0, Some(ScalarKind::Int))?;
                self.to_result(&format!("(-{a})"), ScalarKind::Int, re)?
            }
            Op::FAdd | Op::FSub | Op::FMul | Op::FDiv | Op::MatrixTimesScalar => {
                let sym = match op {
                    Op::FAdd => "+",
                    Op::FSub => "-",
                    Op::FDiv => "/",
                    _ => "*",
                };
                format!("({} {sym} {})", get(self, 0, None)?, get(self, 1, None)?)
            }
            Op::IAdd | Op::ISub | Op::IMul => {
                let sym = match op {
                    Op::IAdd => "+",
                    Op::ISub => "-",
                    _ => "*",
                };
                format!("({} {sym} {})", get(self, 0, rk)?, get(self, 1, rk)?)
            }
            Op::SDiv | Op::UDiv => {
                let k = if op == Op::SDiv { ScalarKind::Int } else { ScalarKind::Uint };
                let e = format!("({} / {})", get(self, 0, Some(k))?, get(self, 1, Some(k))?);
                self.to_result(&e, k, re)?
            }
            Op::FConvert | Op::ConvertSToF | Op::ConvertUToF | Op::ConvertFToS | Op::ConvertFToU => {
                let src = match op {
                    Op::ConvertSToF => get(self, 0, Some(ScalarKind::Int))?,
                    Op::ConvertUToF => get(self, 0, Some(ScalarKind::Uint))?,
                    _ => get(self, 0, None)?,
                };
                let target = self.wt_kind(re, rk.unwrap_or(ScalarKind::Float))?;
                let saturate = self.deco(id, crate::spirv::spirv::Decoration::SaturatedToLargestFloat8NormalConversionEXT).is_some();
                let value = if matches!(op, Op::FConvert) { src } else { format!("{target}({src})") };
                if saturate && matches!(op, Op::FConvert | Op::ConvertSToF | Op::ConvertUToF) {
                    self.float8_saturate(re, &value)
                } else {
                    value
                }
            }
            Op::SConvert | Op::UConvert => {
                let from = if op == Op::SConvert { ScalarKind::Int } else { ScalarKind::Uint };
                let c = get(self, 0, Some(from))?;
                self.to_result_opt(&c, Some(from), re)?
            }
            Op::Bitcast => {
                let (_, sty, is_m) = args[0].clone();
                let se = if is_m { self.coop_type(sty)?.0 } else { sty };
                let (from, to) = (self.wt(se)?, self.wt(re)?);
                let a = get(self, 0, None)?;
                if from == to {
                    a
                } else {
                    format!("bitcast<{to}>({a})")
                }
            }
            _ => unreachable!(),
        };
        let val = self.normalize_narrow(re, &val);
        self.emit(&format!("{t}[{i}] = {val};"));
        self.emit("}");
        self.def(id, rt, &t)
    }
}
