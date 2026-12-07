//! Cooperative vectors (SPV_NV_cooperative_vector). A cooperative vector type is `OpTypeVectorIdEXT` (the instruction
//! `OpTypeCooperativeVectorNV` became), so `long_vectors.rs` has made it an array of its components, or left it a WGSL vector
//! of two to four; the arithmetic, conversions and `GLSL.std.450` functions on it are the long vectors' per-component ones.
//! What this file adds are the seven instructions of the extension, each a loop over the components:
//!
//! * `OpCooperativeVectorLoadNV` / `OpCooperativeVectorStoreNV` transfer the components from or to the bytes at a byte offset
//!   of an array in memory. In a storage buffer or the device address space (a raw block, see `raw.rs`: a module with the
//!   capability keeps all of its blocks raw) the offset is added to the block's byte offset. In a Workgroup array the
//!   components are the bytes that follow the offset in the array's own elements.
//! * `OpCooperativeVectorMatrixMulNV` / `OpCooperativeVectorMatrixMulAddNV` multiply the vector, converted to the
//!   interpretation of the instruction, by a matrix and add a bias, both read from storage buffer bytes as their
//!   interpretations say. A float result is accumulated in single precision; an integer one in wrapping 32-bit integers.
//! * `OpCooperativeVectorOuterProductAccumulateNV` / `OpCooperativeVectorReduceSumAccumulateNV` add into memory atomically
//!   (compare-exchange loops where the element is a float or a half of a word).
//!
//! The optimal matrix layouts are implementation defined; here both are the row-major matrix with the rows `round16(columns *
//! element size)` bytes apart, the layout `vkConvertCooperativeVectorMatrixNV` converts to and from.
use crate::consteval::ConstScalar;
use crate::spirv::spirv::{Instruction, Op};
use crate::translator::stage_types::{BlockKind, SpirvEnv};
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::Idx;
use super::narrow::Narrow;
use super::raw::Sc;
use super::varptr::{BDA, VPD};

/// `CooperativeVectorNV`.
pub(crate) const CAP_COOPERATIVE_VECTOR: u32 = 5394;

/// Cooperative Vector Matrix Layout.
const LAYOUT_ROW_MAJOR: u32 = 0;
const LAYOUT_COLUMN_MAJOR: u32 = 1;

/// Cooperative Matrix Operands.
const OPERAND_B_SIGNED: u32 = 0x2;

/// The component types an interpretation operand names (`VkComponentTypeKHR`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Interp {
    F16,
    F32,
    Bf16,
    E4m3,
    E5m2,
    Int { bits: u32, signed: bool },
    /// Four (or two) of 8 or 16 bits in each 32-bit component of the input vector.
    Packed { signed: bool },
}

impl Interp {
    fn of(c: u32) -> R<Interp> {
        Ok(match c {
            0 => Interp::F16,
            1 => Interp::F32,
            3 => Interp::Int { bits: 8, signed: true },
            4 => Interp::Int { bits: 16, signed: true },
            5 => Interp::Int { bits: 32, signed: true },
            7 => Interp::Int { bits: 8, signed: false },
            8 => Interp::Int { bits: 16, signed: false },
            9 => Interp::Int { bits: 32, signed: false },
            1000141000 => Interp::Bf16,
            1000491000 => Interp::Packed { signed: true },
            1000491001 => Interp::Packed { signed: false },
            1000491002 => Interp::E4m3,
            1000491003 => Interp::E5m2,
            _ => return fail("a cooperative vector interpretation of 64-bit components is not supported"),
        })
    }

    fn bytes(self) -> i64 {
        match self {
            Interp::F32 => 4,
            Interp::F16 | Interp::Bf16 => 2,
            Interp::E4m3 | Interp::E5m2 | Interp::Packed { .. } => 1,
            Interp::Int { bits, .. } => i64::from(bits / 8),
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Interp::F16 | Interp::F32 | Interp::Bf16 | Interp::E4m3 | Interp::E5m2)
    }

    fn narrow(self) -> Option<Narrow> {
        match self {
            Interp::F16 => Some(Narrow::F16),
            Interp::Bf16 => Some(Narrow::Bf16),
            Interp::E4m3 => Some(Narrow::E4m3),
            Interp::E5m2 => Some(Narrow::E5m2),
            _ => None,
        }
    }
}

/// What an accumulation into memory adds to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Acc {
    F32,
    F16,
    Word,
}

/// A matrix in memory as the instruction describes it.
struct Mat {
    rp: RawPtr,
    /// The byte offset of the matrix (a `u32` variable) from the block's, and the stride of its rows or columns (a `u32` expression).
    off: String,
    stride: String,
    row_major: bool,
    interp: Interp,
}

fn round16(n: i64) -> i64 {
    (n + 15) & !15
}

impl SpirvFrontend {
    /// Whether the module declares the capability: all of its blocks are then raw word arrays.
    pub(crate) fn coopvec_mode(&self) -> bool {
        self.env == SpirvEnv::Vulkan && self.caps.contains(&CAP_COOPERATIVE_VECTOR)
    }

    pub(crate) fn emit_coopvec(&mut self, ins: &Instruction) -> R<bool> {
        match ins.op {
            Op::CooperativeVectorLoadNV => self.cv_load(ins)?,
            Op::CooperativeVectorStoreNV => self.cv_store(ins)?,
            Op::CooperativeVectorMatrixMulNV => self.cv_matmul(ins, false)?,
            Op::CooperativeVectorMatrixMulAddNV => self.cv_matmul(ins, true)?,
            Op::CooperativeVectorReduceSumAccumulateNV => self.cv_reduce_sum(ins)?,
            Op::CooperativeVectorOuterProductAccumulateNV => self.cv_outer_product(ins)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The component type and the number of components of a cooperative vector type.
    fn cv_shape(&self, ty: u32) -> R<(u32, i64)> {
        match self.t(ty)? {
            SType::Vector { comp, n } => Ok((comp, n)),
            SType::Array { elem, len } => Ok((elem, len)),
            _ => fail("expected a cooperative vector type"),
        }
    }

    /// A 32-bit offset operand as a `u32` (the low word of a 64-bit one).
    fn cv_offset(&mut self, id: u32) -> R<String> {
        let t = self.type_of(id)?;
        if matches!(self.t(t)?, SType::Int { width: 64, .. }) {
            let c = self.operand_code(id)?;
            return Ok(format!("bitcast<u32>(({c}).x)"));
        }
        self.as_kind(id, ScalarKind::Uint)
    }

    /// A constant integer operand.
    fn cv_const(&self, id: u32) -> R<i64> {
        Ok(self.const_int(id)? as i64)
    }

    fn cv_const_bool(&self, id: u32) -> R<bool> {
        match self.const_val(id)? {
            CVal::S(ConstScalar::Bool(b)) => Ok(b),
            CVal::S(ConstScalar::Num(n)) => Ok(n != 0.0),
            _ => fail("a cooperative vector operand is not a constant"),
        }
    }

    /// The location in a raw block of a pointer operand.
    fn cv_raw(&self, id: u32, what: &str) -> R<RawPtr> {
        let p = self.ptr_of(id)?;
        match p.raw.as_deref() {
            Some(rp) if p.kind == PKind::Raw => Ok(rp.clone()),
            _ => fail(format!("the {what} of a cooperative vector instruction must be in a storage buffer or the device address space")),
        }
    }

    /// A location `at` (a `u32` expression) bytes into the block `rp` is in.
    fn cv_loc(rp: &RawPtr, at: &str) -> RawPtr {
        let mut q = rp.clone();
        q.off_c = None;
        q.off = format!("({} + {at})", rp.off);
        q
    }

    /// The checks and the bookkeeping of a write through `p`.
    fn cv_mark_written(&mut self, p: &Ptr) -> R<()> {
        if p.readonly {
            return fail("cannot write to a read-only variable");
        }
        if let Some(b) = &p.block {
            if b.borrow().kind == BlockKind::Ubo {
                return fail("cannot write to a uniform block");
            }
            b.borrow_mut().written = true;
        }
        if let Some(rp) = p.raw.as_deref() {
            if rp.var == VPD {
                self.vp_mark_written();
            }
            if rp.var == BDA {
                self.bda_writes = true;
            }
        }
        Ok(())
    }

    /// `let name = code;` and the name.
    fn cv_let(&mut self, prefix: &str, code: &str) -> String {
        let n = self.tr.fresh(prefix);
        self.emit(&format!("let {n} = {code};"));
        n
    }

    // ===========================================================================
    // Memory in the elements of a typed array (Workgroup memory)

    /// The scalar element type of the array `p` points to.
    fn cv_array_elem(&self, p: &Ptr) -> R<u32> {
        match self.t(p.ty)? {
            SType::Array { elem, .. } | SType::RuntimeArray { elem } if matches!(self.t(elem)?, SType::Int { .. } | SType::Float { .. }) => Ok(elem),
            _ => fail("a cooperative vector is loaded from and stored to an array of scalars"),
        }
    }

    /// The bits (in the low bytes of a `u32`) of `v`, a value of the scalar type `ty`.
    fn cv_bits(&self, v: &str, ty: u32) -> R<String> {
        let (bytes, sc) = self.scalar_info(ty)?;
        let mask = |s: &str| match bytes {
            1 => format!("({s} & 0xffu)"),
            2 => format!("({s} & 0xffffu)"),
            _ => s.to_string(),
        };
        Ok(match sc {
            Sc::Uint => mask(v),
            Sc::Sint => mask(&format!("bitcast<u32>({v})")),
            Sc::Float if bytes == 4 => format!("bitcast<u32>({v})"),
            Sc::Float => Self::float_to_bits(self.narrow_of(ty).map_or(if bytes == 2 { Narrow::F16 } else { Narrow::E5m2 }, |n| n.0), v),
        })
    }

    /// The value of the scalar type `ty` whose bits (in the low bytes of a `u32`) are `b`.
    fn cv_from_bits(&self, b: &str, ty: u32) -> R<String> {
        let (bytes, sc) = self.scalar_info(ty)?;
        Ok(match (sc, bytes) {
            (Sc::Uint, _) => b.to_string(),
            (Sc::Sint, 4) => format!("bitcast<i32>({b})"),
            (Sc::Sint, n) => format!("(bitcast<i32>({b} << {}u) >> {}u)", 32 - 8 * n, 32 - 8 * n),
            (Sc::Float, 4) => format!("bitcast<f32>({b})"),
            (Sc::Float, n) => Self::float_from_bits(self.narrow_of(ty).map_or(if n == 2 { Narrow::F16 } else { Narrow::E5m2 }, |n| n.0), b),
        })
    }

    /// Whether components of the type `ct` can be moved to and from elements of the type `se` as they are.
    fn cv_same_kind(&self, ct: u32, se: u32) -> bool {
        let (a, b) = (self.scalar_info(ct), self.scalar_info(se));
        match (a, b) {
            (Ok((x, p)), Ok((y, q))) => x == y && ((p == Sc::Float) == (q == Sc::Float)),
            _ => false,
        }
    }

    // ===========================================================================
    // OpCooperativeVectorLoadNV / OpCooperativeVectorStoreNV

    /// The component `i` (a `u32` variable) of the vector at the byte offset `off` (a `u32` variable) of the array `p` points to.
    fn cv_elem_load(&mut self, p: &Ptr, off: &str, i: &str, ct: u32) -> R<String> {
        let (cb, _) = self.scalar_info(ct)?;
        if p.kind == PKind::Raw {
            let Some(rp) = p.raw.as_deref() else { return fail("internal: raw pointer without a location") };
            let q = Self::cv_loc(rp, &format!("({off} + {i} * {cb}u)"));
            return self.raw_scalar_load(&q, ct);
        }
        let se = self.cv_array_elem(p)?;
        let (sb, _) = self.scalar_info(se)?;
        if self.cv_same_kind(ct, se) {
            let ep = self.step(p, &Idx { c: None, code: format!("(({off} + {i} * {cb}u) / {sb}u)"), wide: None })?;
            let v = self.load(&ep)?;
            return self.coop_mem_elem(&v, se, ct);
        }
        // The bytes of the component, each from the element it lies in.
        let (acc, j, at, e) = (self.tr.fresh("cb"), self.tr.fresh("cj"), self.tr.fresh("ca"), self.tr.fresh("ce"));
        self.emit(&format!("var {acc} = 0u;"));
        self.emit(&format!("for (var {j} = 0u; {j} < {cb}u; {j}++) {{"));
        self.emit(&format!("let {at} = {off} + {i} * {cb}u + {j};"));
        let ep = self.step(p, &Idx { c: None, code: format!("({at} / {sb}u)"), wide: None })?;
        let v = self.load(&ep)?;
        let bits = self.cv_bits(&v, se)?;
        self.emit(&format!("let {e} = {bits};"));
        self.emit(&format!("{acc} = {acc} | ((({e} >> (({at} % {sb}u) * 8u)) & 0xffu) << ({j} * 8u));"));
        self.emit("}");
        self.cv_from_bits(&acc, ct)
    }

    fn cv_elem_store(&mut self, p: &Ptr, off: &str, i: &str, ct: u32, v: &str) -> R<()> {
        let (cb, _) = self.scalar_info(ct)?;
        if p.kind == PKind::Raw {
            let Some(rp) = p.raw.as_deref() else { return fail("internal: raw pointer without a location") };
            let q = Self::cv_loc(rp, &format!("({off} + {i} * {cb}u)"));
            let mut out = Vec::new();
            self.raw_scalar_store(&q, ct, v, &mut out)?;
            for l in out {
                self.emit(&l);
            }
            return Ok(());
        }
        let se = self.cv_array_elem(p)?;
        let (sb, _) = self.scalar_info(se)?;
        if self.cv_same_kind(ct, se) {
            let ep = self.step(p, &Idx { c: None, code: format!("(({off} + {i} * {cb}u) / {sb}u)"), wide: None })?;
            let v = self.coop_mem_elem(v, ct, se)?;
            for l in self.store(&ep, &v)? {
                self.emit(&l);
            }
            return Ok(());
        }
        // Each byte of the component replaces its byte of the element it lies in.
        let (bits, j, at, e) = (self.cv_let("cw", &self.cv_bits(v, ct)?), self.tr.fresh("cj"), self.tr.fresh("ca"), self.tr.fresh("ce"));
        self.emit(&format!("for (var {j} = 0u; {j} < {cb}u; {j}++) {{"));
        self.emit(&format!("let {at} = {off} + {i} * {cb}u + {j};"));
        let ep = self.step(p, &Idx { c: None, code: format!("({at} / {sb}u)"), wide: None })?;
        let old = self.load(&ep)?;
        let old_bits = self.cv_bits(&old, se)?;
        self.emit(&format!("let {e} = ({old_bits} & ~(0xffu << (({at} % {sb}u) * 8u))) | ((({bits} >> ({j} * 8u)) & 0xffu) << (({at} % {sb}u) * 8u));"));
        let nv = self.cv_from_bits(&e, se)?;
        for l in self.store(&ep, &nv)? {
            self.emit(&l);
        }
        self.emit("}");
        Ok(())
    }

    fn cv_load(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (ct, n) = self.cv_shape(rt)?;
        let p = self.ptr_of(w[2])?;
        let off = self.cv_offset(w[3])?;
        let off = self.cv_let("co", &off);
        let (wt, res, i) = (self.wt(rt)?, self.tr.fresh("cv"), self.tr.fresh("ci"));
        self.emit(&format!("var {res}: {wt};"));
        self.emit(&format!("for (var {i} = 0u; {i} < {n}u; {i}++) {{"));
        let v = self.cv_elem_load(&p, &off, &i, ct)?;
        self.emit(&format!("{res}[{i}] = {v};"));
        self.emit("}");
        self.def(id, rt, &res)
    }

    fn cv_store(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let ot = self.type_of(w[2])?;
        let (ct, n) = self.cv_shape(ot)?;
        let p = self.ptr_of(w[0])?;
        self.cv_mark_written(&p)?;
        let off = self.cv_offset(w[1])?;
        let off = self.cv_let("co", &off);
        let (wt, obj, i) = (self.wt(ot)?, self.tr.fresh("cv"), self.tr.fresh("ci"));
        let o = self.operand_code(w[2])?;
        self.emit(&format!("var {obj}: {wt} = {o};"));
        self.emit(&format!("for (var {i} = 0u; {i} < {n}u; {i}++) {{"));
        self.cv_elem_store(&p, &off, &i, ct, &format!("{obj}[{i}]"))?;
        self.emit("}");
        Ok(())
    }

    // ===========================================================================
    // Matrices in memory

    /// The element at the byte offset `at` (a `u32` expression, from the start of the block) of the block `rp`, as an `f32` for
    /// a float interpretation and an `i32` (the value, sign- or zero-extended) for an integer one.
    fn cv_mem_elem(&mut self, rp: &RawPtr, at: &str, it: Interp) -> R<String> {
        let word = format!("{}_ld(({at}) >> 2u)", rp.var);
        let raw = match it.bytes() {
            4 => word,
            2 => format!("(({word} >> ((({at}) & 2u) << 3u)) & 0xffffu)"),
            _ => format!("(({word} >> ((({at}) & 3u) << 3u)) & 0xffu)"),
        };
        Ok(match it {
            Interp::F32 => format!("bitcast<f32>({raw})"),
            Interp::Int { bits: 32, .. } => format!("bitcast<i32>({raw})"),
            Interp::Int { bits, signed: true } => format!("(bitcast<i32>({raw} << {}u) >> {}u)", 32 - bits, 32 - bits),
            Interp::Int { .. } => format!("bitcast<i32>({raw})"),
            Interp::Packed { .. } => return fail("a cooperative vector matrix of packed components is not supported"),
            f => {
                let kind = f.narrow().unwrap_or(Narrow::F16);
                self.ensure_round_helpers(kind);
                Self::float_from_bits(kind, &raw)
            }
        })
    }

    /// `v`, an `f32` or an `i32` (an unsigned 32-bit integer in its bits) of the interpretation `it`, as the `f32` or the `i32` the
    /// accumulation uses.
    fn cv_to_domain(v: &str, it: Interp, float: bool) -> R<String> {
        match (it.is_float(), float) {
            (true, true) | (false, false) => Ok(v.to_string()),
            (false, true) => Ok(match it {
                Interp::Int { bits: 32, signed: false } => format!("f32(bitcast<u32>({v}))"),
                _ => format!("f32({v})"),
            }),
            (true, false) => fail("a cooperative vector matrix of floats with a result of integers"),
        }
    }

    /// The matrix operands (`w[at]` the pointer, then the offset, the interpretation): the layout of the matrix of `rows` rows
    /// and `cols` columns, in the bytes the layout and the stride operand give.
    #[allow(clippy::too_many_arguments)]
    fn cv_matrix(&mut self, ptr: u32, off: u32, interp: Interp, layout: u32, stride: Option<u32>, rows: i64, cols: i64) -> R<Mat> {
        let rp = self.cv_raw(ptr, "matrix")?;
        let off = self.cv_offset(off)?;
        let off = self.cv_let("cmo", &off);
        let es = interp.bytes();
        let row_major = layout != LAYOUT_COLUMN_MAJOR;
        let stride = if layout == LAYOUT_ROW_MAJOR || layout == LAYOUT_COLUMN_MAJOR {
            let tight = if row_major { cols * es } else { rows * es };
            match stride {
                Some(s) => {
                    let s = self.as_kind(s, ScalarKind::Uint)?;
                    let s = self.cv_let("cms", &s);
                    // (A stride of 0 packs the rows or columns.)
                    format!("select({s}, {tight}u, {s} == 0u)")
                }
                None => format!("{tight}u"),
            }
        } else {
            // The optimal layouts: the rows padded to 16 bytes.
            format!("{}u", round16(cols * es))
        };
        Ok(Mat { rp, off, stride, row_major, interp })
    }

    /// The byte offset (a `u32` expression) of the element in the row `r` and the column `c` of `m`.
    fn cv_elem_at(m: &Mat, r: &str, c: &str) -> String {
        let es = m.interp.bytes();
        let (major, minor) = if m.row_major { (r, c) } else { (c, r) };
        format!("({} + {} + {major} * {} + {minor} * {es}u)", m.rp.off, m.off, m.stride)
    }

    // ===========================================================================
    // OpCooperativeVectorMatrixMulNV / OpCooperativeVectorMatrixMulAddNV

    /// `x`, a component of the input vector (of the SPIR-V type `ct`; `signed` says how an integer is read), converted to the
    /// interpretation `it`: arithmetically, an integer saturating to the range of the interpretation and a float rounding to
    /// nearest even.
    fn cv_convert_in(&mut self, x: &str, ct: u32, signed: bool, it: Interp) -> R<String> {
        let (src_float, width) = match self.t(ct)? {
            SType::Float { .. } => (true, 32),
            SType::Int { width, .. } => (false, width),
            _ => return fail("a cooperative vector of an unsupported component type"),
        };
        if it.is_float() {
            let f = if src_float {
                x.to_string()
            } else if signed {
                format!("f32({})", self.cv_sint(x, ct, width)?)
            } else {
                format!("f32({})", self.cv_uint(x, ct, width)?)
            };
            return Ok(match it.narrow() {
                Some(Narrow::F16) | Some(Narrow::Bf16) => {
                    let k = it.narrow().unwrap_or(Narrow::F16);
                    self.ensure_round_helpers(k);
                    format!("{}({f})", k.round_prefix())
                }
                // (The float8 formats saturate: the largest finite value is as far as an overflow goes.)
                Some(k) => {
                    self.ensure_round_helpers(k);
                    format!("{}s({f})", k.round_prefix())
                }
                None => f,
            });
        }
        let Interp::Int { bits, signed: isg } = it else { return fail("a cooperative vector input of packed components needs a vector of 32-bit integers") };
        let (lo, hi): (i64, i64) = match (bits, isg) {
            (32, true) => (i64::from(i32::MIN), i64::from(i32::MAX)),
            (32, false) => (0, i64::from(u32::MAX)),
            (b, true) => (-(1i64 << (b - 1)), (1i64 << (b - 1)) - 1),
            (b, false) => (0, (1i64 << b) - 1),
        };
        if src_float {
            let r = format!("round({x})");
            return Ok(match (bits, isg) {
                (32, true) => format!("i32({r})"),
                (32, false) => format!("bitcast<i32>(u32({r}))"),
                _ => format!("i32(clamp({r}, {lo}.0, {hi}.0))"),
            });
        }
        Ok(if signed {
            let v = self.cv_sint(x, ct, width)?;
            match (bits, isg) {
                (32, true) => v,
                (32, false) => format!("max({v}, 0i)"),
                _ => format!("clamp({v}, {lo}i, {hi}i)"),
            }
        } else {
            let v = self.cv_uint(x, ct, width)?;
            match (bits, isg) {
                (32, false) => format!("bitcast<i32>({v})"),
                _ => format!("bitcast<i32>(min({v}, {hi}u))"),
            }
        })
    }

    /// `x`, an integer component of the type `ct` and `width` bits, as the `i32` of its signed value.
    fn cv_sint(&self, x: &str, ct: u32, width: u32) -> R<String> {
        let v = if self.scalar_kind_of(ct) == Some(ScalarKind::Int) { x.to_string() } else { format!("bitcast<i32>({x})") };
        Ok(if width < 32 { format!("(({v} << {}u) >> {}u)", 32 - width, 32 - width) } else { v })
    }

    /// The same as the `u32` of its unsigned value.
    fn cv_uint(&self, x: &str, ct: u32, width: u32) -> R<String> {
        let v = if self.scalar_kind_of(ct) == Some(ScalarKind::Uint) { x.to_string() } else { format!("bitcast<u32>({x})") };
        Ok(if width < 32 { format!("({v} & {}u)", (1u64 << width) - 1) } else { v })
    }

    fn cv_matmul(&mut self, ins: &Instruction, add: bool) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (rc, m) = self.cv_shape(rt)?;
        let input = w[2];
        let in_interp = Interp::of(self.cv_const(w[3])? as u32)?;
        let mat_interp = Interp::of(self.cv_const(w[6])? as u32)?;
        // (Matrix, MatrixOffset and MatrixInterpretation are w[4..7]; the bias, if any, w[7..10].)
        let at = if add { 10 } else { 7 };
        if self.cv_const(w[at])? != m {
            return fail("the number of rows of a cooperative vector multiplication differs from the size of its result");
        }
        let k = self.cv_const(w[at + 1])?;
        let layout = self.cv_const(w[at + 2])? as u32;
        let mut next = at + 3;
        let transpose = match w.get(next) {
            Some(&t) => {
                next += 1;
                self.cv_const_bool(t)?
            }
            None => false,
        };
        let stride = w.get(next).copied().map(|s| {
            next += 1;
            s
        });
        let ops = w.get(next).copied().unwrap_or(0);
        let (rows, cols) = if transpose { (k, m) } else { (m, k) };
        let mat = self.cv_matrix(w[4], w[5], mat_interp, layout, stride, rows, cols)?;
        let bias = if add {
            let bi = Interp::of(self.cv_const(w[9])? as u32)?;
            let rp = self.cv_raw(w[7], "bias")?;
            let off = self.cv_offset(w[8])?;
            let off = self.cv_let("cbo", &off);
            Some((rp, off, bi))
        } else {
            None
        };

        let in_ty = self.type_of(input)?;
        let (ic, ilen) = self.cv_shape(in_ty)?;
        let float = self.scalar_kind_of(rc) == Some(ScalarKind::Float);
        let dom = if float { "f32" } else { "i32" };
        let inp = self.tr.fresh("cin");
        let in_wt = self.wt(in_ty)?;
        let code = self.operand_code(input)?;
        self.emit(&format!("var {inp}: {in_wt} = {code};"));

        // The input in the interpretation, one value for each of the K columns.
        let (x, kk) = (self.tr.fresh("cx"), self.tr.fresh("ck"));
        self.emit(&format!("var {x}: array<{dom}, {k}>;"));
        self.emit(&format!("for (var {kk} = 0u; {kk} < {k}u; {kk}++) {{"));
        if let Interp::Packed { signed } = in_interp {
            if ilen * 4 < k {
                return fail("a packed cooperative vector input has too few components for the columns of the matrix");
            }
            let b = format!("(({inp}[{kk} >> 2u] >> (({kk} & 3u) << 3u)) & 0xffu)");
            let v = if signed { format!("(bitcast<i32>({b} << 24u) >> 24u)") } else { format!("bitcast<i32>({b})") };
            let v = Self::cv_to_domain(&v, Interp::Int { bits: 8, signed }, float)?;
            self.emit(&format!("{x}[{kk}] = {v};"));
        } else {
            if ilen < k {
                return fail("a cooperative vector input has too few components for the columns of the matrix");
            }
            let signed = ops & OPERAND_B_SIGNED != 0;
            let conv = self.cv_convert_in(&format!("{inp}[{kk}]"), ic, signed, in_interp)?;
            let v = Self::cv_to_domain(&conv, in_interp, float)?;
            self.emit(&format!("{x}[{kk}] = {v};"));
        }
        self.emit("}");

        let (wt, res, mi, acc) = (self.wt(rt)?, self.tr.fresh("cv"), self.tr.fresh("cr"), self.tr.fresh("acc"));
        self.emit(&format!("var {res}: {wt};"));
        self.emit(&format!("for (var {mi} = 0u; {mi} < {m}u; {mi}++) {{"));
        let init = match &bias {
            Some((rp, off, bi)) => {
                let at = format!("({} + {off} + {mi} * {}u)", rp.off, bi.bytes());
                let e = self.cv_mem_elem(rp, &at, *bi)?;
                Self::cv_to_domain(&e, *bi, float)?
            }
            None => (if float { "0.0" } else { "0i" }).to_string(),
        };
        self.emit(&format!("var {acc}: {dom} = {init};"));
        let kk = self.tr.fresh("ck");
        self.emit(&format!("for (var {kk} = 0u; {kk} < {k}u; {kk}++) {{"));
        let (r, c) = if transpose { (&kk, &mi) } else { (&mi, &kk) };
        let at = Self::cv_elem_at(&mat, r, c);
        let e = self.cv_mem_elem(&mat.rp, &at, mat.interp)?;
        let e = Self::cv_to_domain(&e, mat.interp, float)?;
        self.emit(&format!("{acc} = {acc} + {x}[{kk}] * {e};"));
        self.emit("}");
        let out = if float {
            self.normalize_narrow(rc, &acc)
        } else {
            let v = if self.scalar_kind_of(rc) == Some(ScalarKind::Uint) { format!("bitcast<u32>({acc})") } else { acc.clone() };
            self.normalize_narrow(rc, &v)
        };
        self.emit(&format!("{res}[{mi}] = {out};"));
        self.emit("}");
        self.def(id, rt, &res)
    }

    // ===========================================================================
    // OpCooperativeVectorReduceSumAccumulateNV / OpCooperativeVectorOuterProductAccumulateNV

    /// Statements adding `v` (an `f32` for `F32` and `F16`, a `u32` for `Word`) to the element at the byte offset `at` of the
    /// block `rp`, atomically.
    fn cv_atomic_add(&mut self, rp: &RawPtr, at: &str, acc: Acc, v: &str) -> R<()> {
        let dynp = rp.var == VPD;
        let device = rp.var == BDA;
        let word = format!("(({at}) >> 2u)");
        let call = |this: &mut Self, name: &'static str, extra: &[String]| -> String {
            let (name, extra, take) = super::calls_atomics::fence_atomic(this.tr.layout.fence, name, extra, false);
            let call = this.raw_atomic_call(&rp.var, dynp, device, &word, name, &extra);
            take.map_or(call.clone(), |t| format!("{t}({call})"))
        };
        if acc == Acc::Word {
            let c = call(self, "atomicAdd", &[v.to_string()]);
            self.emit(&format!("_ = {c};"));
            return Ok(());
        }
        let (old, r, sh) = (self.tr.fresh("ao"), self.tr.fresh("ar"), self.tr.fresh("ash"));
        let load = call(self, "atomicLoad", &[]);
        self.emit(&format!("var {old} = {load};"));
        self.emit("loop {");
        self.helper_exit()?;
        let next = if acc == Acc::F32 {
            format!("bitcast<u32>(bitcast<f32>({old}) + {v})")
        } else {
            self.ensure_round_helpers(Narrow::F16);
            self.emit(&format!("  let {sh} = (({at}) & 2u) << 3u;"));
            format!("(({old} & ~(0xffffu << {sh})) | (spvF16Enc(spvF16(spvF16Dec(({old} >> {sh}) & 0xffffu) + {v})) << {sh}))")
        };
        let cas = call(self, "atomicCompareExchangeWeak", &[old.clone(), next]);
        self.emit(&format!("  let {r} = {cas};"));
        let (ex, prev) = if dynp || device { (format!("{r}.y == 1u"), format!("{r}.x")) } else { (format!("{r}.exchanged"), format!("{r}.old_value")) };
        self.emit(&format!("  if ({ex}) {{ break; }}"));
        self.emit(&format!("  {old} = {prev};"));
        self.emit("}");
        Ok(())
    }

    fn cv_acc(&self, it: Interp) -> R<Acc> {
        match it {
            Interp::F32 => Ok(Acc::F32),
            Interp::F16 => Ok(Acc::F16),
            _ => fail("a cooperative vector accumulates into 16 and 32-bit floats"),
        }
    }

    fn cv_reduce_sum(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let p = self.ptr_of(w[0])?;
        self.cv_mark_written(&p)?;
        let rp = self.cv_raw(w[0], "pointer")?;
        let vt = self.type_of(w[2])?;
        let (ct, n) = self.cv_shape(vt)?;
        let (bytes, sc) = self.scalar_info(ct)?;
        let off = self.cv_offset(w[1])?;
        let off = self.cv_let("co", &off);
        let (wt, obj, i) = (self.wt(vt)?, self.tr.fresh("cv"), self.tr.fresh("ci"));
        let o = self.operand_code(w[2])?;
        self.emit(&format!("var {obj}: {wt} = {o};"));
        self.emit(&format!("for (var {i} = 0u; {i} < {n}u; {i}++) {{"));
        let at = format!("({} + {off} + {i} * {bytes}u)", rp.off);
        match (sc, bytes) {
            (Sc::Float, 4) => self.cv_atomic_add(&rp, &at, Acc::F32, &format!("{obj}[{i}]"))?,
            (Sc::Float, 2) => self.cv_atomic_add(&rp, &at, Acc::F16, &format!("{obj}[{i}]"))?,
            (Sc::Sint, 4) => self.cv_atomic_add(&rp, &at, Acc::Word, &format!("bitcast<u32>({obj}[{i}])"))?,
            (Sc::Uint, 4) => self.cv_atomic_add(&rp, &at, Acc::Word, &format!("{obj}[{i}]"))?,
            _ => return fail("a cooperative vector reduction into components of this type is not supported"),
        }
        self.emit("}");
        Ok(())
    }

    fn cv_outer_product(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let p = self.ptr_of(w[0])?;
        self.cv_mark_written(&p)?;
        let (at, bt) = (self.type_of(w[2])?, self.type_of(w[3])?);
        let (ac, m) = self.cv_shape(at)?;
        let (_, n) = self.cv_shape(bt)?;
        if self.scalar_kind_of(ac) != Some(ScalarKind::Float) {
            return fail("the outer product of cooperative vectors accumulates floats");
        }
        let layout = self.cv_const(w[4])? as u32;
        let interp = match w.get(5) {
            Some(&i) => Interp::of(self.cv_const(i)? as u32)?,
            None => {
                if self.scalar_info(ac)?.0 == 2 {
                    Interp::F16
                } else {
                    Interp::F32
                }
            }
        };
        let acc = self.cv_acc(interp)?;
        let stride = w.get(6).copied();
        let mat = self.cv_matrix(w[0], w[1], interp, layout, stride, m, n)?;
        let (a, b) = (self.tr.fresh("ca"), self.tr.fresh("cb"));
        let (awt, bwt) = (self.wt(at)?, self.wt(bt)?);
        let (ao, bo) = (self.operand_code(w[2])?, self.operand_code(w[3])?);
        self.emit(&format!("var {a}: {awt} = {ao};"));
        self.emit(&format!("var {b}: {bwt} = {bo};"));
        let (i, j) = (self.tr.fresh("ci"), self.tr.fresh("cj"));
        self.emit(&format!("for (var {i} = 0u; {i} < {m}u; {i}++) {{"));
        self.emit(&format!("for (var {j} = 0u; {j} < {n}u; {j}++) {{"));
        let at = Self::cv_elem_at(&mat, &i, &j);
        self.cv_atomic_add(&mat.rp, &at, acc, &format!("({a}[{i}] * {b}[{j}])"))?;
        self.emit("}");
        self.emit("}");
        Ok(())
    }
}
