//! SPV_EXT_long_vector: vectors of one component or of more than four, and `OpTypeVectorIdEXT`. WGSL has no such vectors, so the
//! module is rewritten before the frontend reads it. A long vector type becomes an array of its component type under the same id
//! (so every variable, pointer, function type and constant of the vector is the array's), with the stride of the component for the
//! blocks that hold it, and the instructions that act on the vector as a whole become one scalar instruction per component.
use std::collections::HashMap;

use crate::spirv::spirv::{read_string, BuiltIn, Decoration, GLSLstd450 as X, Instruction, Op, SpirvModule};

use super::ir::{fail, has_result, R};

/// More components than any device offers (`maxVectorComponents` is far below this): a module asking for more is refused rather
/// than allocated.
const MAX_COMPONENTS: u64 = 1024;
/// StorageClass Function.
const FUNCTION: u32 = 7;
/// StorageClass Input.
const INPUT: u32 = 1;
/// From this many components on, an instruction that acts on each component alone is left as it is (its result type is the array
/// the vector became) and `lane_loops.rs` writes it as a loop: one scalar instruction per component, thousands of them with the
/// rounding helpers of a narrow float after each, is more than a driver's compiler builds in a minute.
pub(crate) const LOOP_LANES: u32 = 64;

/// A long vector of 64-bit components is a loop from this many components on, for the instructions `lane_positions` names: each
/// component of a double or a 64-bit integer is emulated in many instructions (a multiplication, a subgroup operation), and one copy
/// of them is what the driver's compiler builds fast.
pub(crate) const WIDE_LOOP_LANES: u32 = 4;

/// Whether the instruction `op` on long vectors of `n` components of `bytes` bytes is a loop (see [`LOOP_LANES`]).
pub(crate) fn lane_loop(op: u32, bytes: u32, n: u32) -> bool {
    n >= LOOP_LANES || (bytes == 8 && n >= WIDE_LOOP_LANES && lane_positions(op).is_some())
}
/// From this many components on, a construct of a long vector is a variable of the array and a store of each component
/// (`spread_constructs`), each at a place the driver's compiler cannot know. Given the values of a thousand loads at constant places
/// of an array the NVIDIA compiler makes a thousand values of it and takes minutes (150 to 290 s, whether in one constructor or in
/// stores as the values are made); at places it cannot know, the array stays in memory and it takes seconds.
const SPREAD_LANES: u32 = 256;

/// Rewrite the long vectors of `module` (`spec` is SpecId -> value: a component count can be a specialization constant).
pub(crate) fn lower(module: &mut SpirvModule, spec: &HashMap<u32, u64>) -> R<()> {
    let is_long = |i: &Instruction| i.op == Op::TypeVectorIdEXT || (i.op == Op::TypeVector && (i.w[2] == 1 || i.w[2] > 4));
    if !module.instructions.iter().any(is_long) {
        return Ok(());
    }
    let mut l = Lower { next: module.bound, spec: spec.clone(), ..Lower::default() };
    for ins in std::mem::take(&mut module.instructions) {
        l.step(ins)?;
    }
    let mut out = l.out;
    if !l.pending.is_empty() {
        let at = l.first_fn.unwrap_or(out.len());
        out.splice(at..at, l.pending);
    }
    module.instructions = out;
    module.bound = l.next;
    Ok(())
}

#[derive(Default)]
struct Lower {
    out: Vec<Instruction>,
    /// The next unused id.
    next: u32,
    /// SpecId -> value.
    spec: HashMap<u32, u64>,
    /// Constant id -> SpecId.
    spec_ids: HashMap<u32, u32>,
    /// Integer constants, for the component counts.
    ints: HashMap<u32, u64>,
    /// Extended instruction set id -> name.
    sets: HashMap<u32, String>,
    /// Bytes of the integer and float types.
    bytes: HashMap<u32, u32>,
    uint: Option<u32>,
    boolean: Option<u32>,
    /// The long vector types (now arrays): type id -> (component type, count).
    long: HashMap<u32, (u32, u32)>,
    /// The vectors of 2 to 4 components.
    short: HashMap<u32, (u32, u32)>,
    /// Value id -> its type.
    vals: HashMap<u32, u32>,
    /// Types and constants the rewritten bodies need, declared before the first function.
    pending: Vec<Instruction>,
    first_fn: Option<usize>,
    /// Where the function being written starts in `out`.
    fn_start: usize,
    /// Type id -> pointer type to it in the Function storage class.
    ptrs: HashMap<u32, u32>,
    /// Float type id -> its null constant and its one.
    zeros: HashMap<u32, u32>,
    ones: HashMap<u32, u32>,
    /// Float types that are not the IEEE ones of their size (bfloat16, the 8-bit formats).
    encoded: Vec<u32>,
    /// The members of the structs, and what the pointer types point to (storage class, type).
    structs: HashMap<u32, Vec<u32>>,
    pointers: HashMap<u32, (u32, u32)>,
    /// (storage class, type) -> the pointer type, and (member types) -> the struct a scalar instruction returns.
    ptr_to: HashMap<(u32, u32), u32>,
    pairs: HashMap<(u32, u32), u32>,
    /// Index -> its unsigned constant.
    indices: HashMap<u32, u32>,
    /// The Input variable that holds zero at run time, unknown to the driver's compiler (`BuiltIn::TwilightOpaqueZero`).
    zero: Option<u32>,
    /// The variables the current function needs (dynamic indexing), and the first label to put them after.
    fvars: Vec<Instruction>,
    fvar_of: HashMap<u32, u32>,
    label_at: Option<usize>,
    in_fn: bool,
    /// The decorations of a conversion (its rounding mode, saturation) by the id they decorate: each lane of the instruction, once it
    /// is split, carries them.
    lane_deco: HashMap<u32, Vec<Vec<u32>>>,
}

/// The instruction acting on each component alone: the positions of its operands that are values.
pub(crate) fn lane_positions(op: u32) -> Option<&'static [usize]> {
    Some(match op {
        Op::SNegate | Op::FNegate | Op::Not | Op::LogicalNot | Op::ConvertFToU | Op::ConvertFToS | Op::ConvertSToF | Op::ConvertUToF
        | Op::UConvert | Op::SConvert | Op::FConvert | Op::QuantizeToF16 | Op::IsNan | Op::IsInf | Op::IsFinite | Op::IsNormal
        | Op::SignBitSet | Op::BitReverse | Op::BitCount | Op::DPdx | Op::DPdy | Op::Fwidth | Op::DPdxFine | Op::DPdyFine | Op::FwidthFine
        | Op::DPdxCoarse | Op::DPdyCoarse | Op::FwidthCoarse | Op::BitcastExtractEXT => &[2],
        Op::IAdd | Op::FAdd | Op::ISub | Op::FSub | Op::IMul | Op::FMul | Op::UDiv | Op::SDiv | Op::FDiv | Op::UMod | Op::SRem | Op::SMod
        | Op::FRem | Op::FMod | Op::VectorTimesScalar | Op::LogicalEqual | Op::LogicalNotEqual | Op::LogicalOr | Op::LogicalAnd
        | Op::IEqual | Op::INotEqual | Op::UGreaterThan | Op::SGreaterThan | Op::UGreaterThanEqual | Op::SGreaterThanEqual | Op::ULessThan
        | Op::SLessThan | Op::ULessThanEqual | Op::SLessThanEqual | Op::FOrdEqual | Op::FUnordEqual | Op::FOrdNotEqual | Op::FUnordNotEqual
        | Op::FOrdLessThan | Op::FUnordLessThan | Op::FOrdGreaterThan | Op::FUnordGreaterThan | Op::FOrdLessThanEqual
        | Op::FUnordLessThanEqual | Op::FOrdGreaterThanEqual | Op::FUnordGreaterThanEqual | Op::ShiftRightLogical
        | Op::ShiftRightArithmetic | Op::ShiftLeftLogical | Op::BitwiseOr | Op::BitwiseXor | Op::BitwiseAnd => &[2, 3],
        Op::Select | Op::BitFieldSExtract | Op::BitFieldUExtract => &[2, 3, 4],
        Op::BitFieldInsert => &[2, 3, 4, 5],
        // (A subgroup operation on a vector reduces or moves each component alone: the value is the fifth word of a reduction, the
        // fourth of a broadcast or a shuffle.)
        Op::GroupNonUniformIAdd | Op::GroupNonUniformFAdd | Op::GroupNonUniformIMul | Op::GroupNonUniformFMul | Op::GroupNonUniformSMin
        | Op::GroupNonUniformUMin | Op::GroupNonUniformFMin | Op::GroupNonUniformSMax | Op::GroupNonUniformUMax | Op::GroupNonUniformFMax
        | Op::GroupNonUniformBitwiseAnd | Op::GroupNonUniformBitwiseOr | Op::GroupNonUniformBitwiseXor | Op::GroupNonUniformLogicalAnd
        | Op::GroupNonUniformLogicalOr | Op::GroupNonUniformLogicalXor => &[4],
        Op::GroupNonUniformBroadcast | Op::GroupNonUniformBroadcastFirst | Op::GroupNonUniformShuffle | Op::GroupNonUniformShuffleXor
        | Op::GroupNonUniformShuffleUp | Op::GroupNonUniformShuffleDown | Op::GroupNonUniformQuadBroadcast | Op::GroupNonUniformQuadSwap
        | Op::GroupNonUniformRotateKHR => &[3],
        _ => return None,
    })
}

/// The GLSL.std.450 instructions that act on each component alone.
pub(crate) fn lane_wise_glsl(inst: u32) -> bool {
    matches!(inst, 1..=32 | 37..=50 | 53 | 73..=75 | 79..=81)
}

/// The instructions whose long-vector result is what the array holds as it is.
fn keeps_value(op: u32) -> bool {
    matches!(
        op,
        Op::Load
            | Op::FunctionCall
            | Op::FunctionParameter
            | Op::Phi
            | Op::CopyObject
            | Op::CompositeExtract
            | Op::CompositeInsert
            | Op::Undef
            | Op::ConstantNull
            // (The cooperative vector instructions work on the arrays themselves; `coopvec.rs` emits them.)
            | Op::CooperativeVectorLoadNV
            | Op::CooperativeVectorMatrixMulNV
            | Op::CooperativeVectorMatrixMulAddNV
    )
}

impl Lower {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn push(&mut self, op: u32, w: Vec<u32>) {
        self.out.push(Instruction { op, w: w.into() });
    }

    /// The component count a constant gives.
    fn count(&self, id: u32) -> R<u32> {
        match self.ints.get(&id) {
            Some(&n) if (1..=MAX_COMPONENTS).contains(&n) => Ok(n as u32),
            Some(n) => fail(format!("unsupported vector component count {n}")),
            None => fail("a vector component count that is not an integer constant"),
        }
    }

    /// `id` is a long vector type: an array of `comp` of `n` from now on.
    fn declare(&mut self, id: u32, comp: u32, n: u32) -> R<()> {
        let uint = match self.uint {
            Some(u) => u,
            None => {
                let u = self.id();
                self.push(Op::TypeInt, vec![u, 32, 0]);
                self.bytes.insert(u, 4);
                self.uint = Some(u);
                u
            }
        };
        let len = self.id();
        self.push(Op::Constant, vec![uint, len, n]);
        self.ints.insert(len, u64::from(n));
        self.push(Op::TypeArray, vec![id, comp, len]);
        // (The components are packed: the stride is the component's size.)
        let stride = self.bytes.get(&comp).copied().unwrap_or(4);
        self.push(Op::Decorate, vec![id, Decoration::ArrayStride, stride]);
        self.long.insert(id, (comp, n));
        Ok(())
    }

    fn is_long(&self, v: u32) -> bool {
        self.vals.get(&v).is_some_and(|t| self.long.contains_key(t))
    }

    /// The component type and count of a vector value (long or not).
    fn shape(&self, v: u32) -> Option<(u32, u32)> {
        let t = self.vals.get(&v)?;
        self.long.get(t).or_else(|| self.short.get(t)).copied()
    }

    /// Component `i` of `v`, if it is a long vector (a scalar operand stands for itself, in every component).
    fn lane(&mut self, v: u32, i: u32) -> u32 {
        let Some(&(comp, _)) = self.vals.get(&v).and_then(|t| self.long.get(t)) else { return v };
        let r = self.id();
        self.push(Op::CompositeExtract, vec![comp, r, v, i]);
        r
    }

    /// A pointer type to `ty` in the Function storage class.
    fn ptr(&mut self, ty: u32) -> u32 {
        if let Some(&p) = self.ptrs.get(&ty) {
            return p;
        }
        let p = self.id();
        self.pending.push(Instruction { op: Op::TypePointer, w: vec![p, FUNCTION, ty].into() });
        self.ptrs.insert(ty, p);
        p
    }

    /// A variable of the current function that holds a `ty`.
    fn fn_var(&mut self, ty: u32) -> u32 {
        if let Some(&v) = self.fvar_of.get(&ty) {
            return v;
        }
        let (p, v) = (self.ptr(ty), self.id());
        self.fvars.push(Instruction { op: Op::Variable, w: vec![p, v, FUNCTION].into() });
        self.fvar_of.insert(ty, v);
        v
    }

    fn zero(&mut self, ty: u32) -> u32 {
        if let Some(&z) = self.zeros.get(&ty) {
            return z;
        }
        let z = self.id();
        self.pending.push(Instruction { op: Op::ConstantNull, w: vec![ty, z].into() });
        self.zeros.insert(ty, z);
        z
    }

    /// The constant 1.0 of the float type `ty`.
    fn one(&mut self, ty: u32) -> R<u32> {
        if let Some(&o) = self.ones.get(&ty) {
            return Ok(o);
        }
        let words = match (self.bytes.get(&ty), self.encoded.contains(&ty)) {
            (Some(2), false) => vec![0x3c00],
            (Some(4), false) => vec![0x3f80_0000],
            (Some(8), false) => vec![0, 0x3ff0_0000],
            _ => return fail("refract of a long vector of a float type that has no 1.0 here"),
        };
        let o = self.id();
        let mut w = vec![ty, o];
        w.extend(words);
        self.pending.push(Instruction { op: Op::Constant, w: w.into() });
        self.ones.insert(ty, o);
        Ok(o)
    }

    /// A pointer type to `ty` in the storage class `sc`.
    fn ptr_in(&mut self, sc: u32, ty: u32) -> u32 {
        if let Some(&p) = self.ptr_to.get(&(sc, ty)) {
            return p;
        }
        let p = self.id();
        self.pending.push(Instruction { op: Op::TypePointer, w: vec![p, sc, ty].into() });
        self.ptr_to.insert((sc, ty), p);
        p
    }

    /// The struct of two members of these types.
    fn pair(&mut self, a: u32, b: u32) -> u32 {
        if let Some(&s) = self.pairs.get(&(a, b)) {
            return s;
        }
        let s = self.id();
        self.pending.push(Instruction { op: Op::TypeStruct, w: vec![s, a, b].into() });
        self.pairs.insert((a, b), s);
        s
    }

    fn bool_type(&mut self) -> u32 {
        if let Some(b) = self.boolean {
            return b;
        }
        let b = self.id();
        self.pending.push(Instruction { op: Op::TypeBool, w: vec![b].into() });
        self.boolean = Some(b);
        b
    }

    fn step(&mut self, ins: Instruction) -> R<()> {
        let w = ins.w.clone();
        match ins.op {
            Op::ExtInstImport => {
                self.sets.insert(w[0], read_string(&w, 1).0);
            }
            Op::Decorate if w[1] == Decoration::SpecId => {
                self.spec_ids.insert(w[0], w[2]);
            }
            Op::Decorate if w[1] == Decoration::FPRoundingMode || w[1] == Decoration::SaturatedToLargestFloat8NormalConversionEXT => {
                self.lane_deco.entry(w[0]).or_default().push(w.sub(1).to_vec());
            }
            Op::TypeInt => {
                self.bytes.insert(w[0], w[1] / 8);
                if w[1] == 32 && w[2] == 0 && self.uint.is_none() {
                    self.uint = Some(w[0]);
                }
            }
            Op::TypeFloat => {
                self.bytes.insert(w[0], w[1] / 8);
                if w.len() > 2 {
                    self.encoded.push(w[0]);
                }
            }
            Op::TypeStruct => {
                self.structs.insert(w[0], w.sub(1).to_vec());
            }
            Op::TypePointer => {
                self.pointers.insert(w[0], (w[1], w[2]));
            }
            Op::TypeBool => {
                self.boolean.get_or_insert(w[0]);
            }
            Op::TypeVector if w[2] == 1 || w[2] > 4 => {
                if u64::from(w[2]) > MAX_COMPONENTS {
                    return fail(format!("unsupported vector component count {}", w[2]));
                }
                return self.declare(w[0], w[1], w[2]);
            }
            Op::TypeVector => {
                self.short.insert(w[0], (w[1], w[2]));
            }
            Op::TypeVectorIdEXT => {
                let n = self.count(w[2])?;
                if n == 1 || n > 4 {
                    return self.declare(w[0], w[1], n);
                }
                self.short.insert(w[0], (w[1], n));
                self.push(Op::TypeVector, vec![w[0], w[1], n]);
                return Ok(());
            }
            Op::Constant => {
                self.ints.insert(w[1], u64::from(w[2]) | u64::from(w[3]) << 32);
            }
            Op::SpecConstant => {
                let v = self.spec_ids.get(&w[1]).and_then(|s| self.spec.get(s)).copied().unwrap_or(u64::from(w[2]));
                self.ints.insert(w[1], v & 0xffff_ffff);
            }
            // (The arithmetic a component count is made with.)
            Op::SpecConstantOp => {
                let (a, b) = (self.ints.get(&w[3]).copied(), self.ints.get(&w[4]).copied());
                if let (Some(a), Some(b)) = (a, b) {
                    let v = match w[2] {
                        Op::IAdd => Some(a.wrapping_add(b)),
                        Op::ISub => Some(a.wrapping_sub(b)),
                        Op::IMul => Some(a.wrapping_mul(b)),
                        Op::UDiv if b != 0 => Some(a / b),
                        Op::UMod if b != 0 => Some(a % b),
                        Op::ShiftLeftLogical => Some(a << (b & 31)),
                        Op::ShiftRightLogical => Some(a >> (b & 31)),
                        Op::BitwiseAnd => Some(a & b),
                        Op::BitwiseOr => Some(a | b),
                        Op::BitwiseXor => Some(a ^ b),
                        _ => None,
                    };
                    if let Some(v) = v {
                        self.ints.insert(w[1], v & 0xffff_ffff);
                    }
                }
            }
            Op::Function => {
                self.in_fn = true;
                self.first_fn.get_or_insert(self.out.len());
                self.fn_start = self.out.len();
                self.label_at = None;
                self.fvars.clear();
                self.fvar_of.clear();
            }
            Op::FunctionEnd => {
                self.spread_constructs();
                if let Some(at) = self.label_at {
                    let vars = std::mem::take(&mut self.fvars);
                    self.out.splice(at + 1..at + 1, vars);
                }
                self.in_fn = false;
            }
            Op::Label => {
                if self.label_at.is_none() {
                    self.label_at = Some(self.out.len());
                }
            }
            Op::ConstantCompositeReplicateEXT | Op::SpecConstantCompositeReplicateEXT if self.long.contains_key(&w[0]) => {
                let n = self.long[&w[0]].1;
                let op = if ins.op == Op::ConstantCompositeReplicateEXT { Op::ConstantComposite } else { Op::SpecConstantComposite };
                let mut x = vec![w[0], w[1]];
                x.extend(std::iter::repeat_n(w[2], n as usize));
                self.vals.insert(w[1], w[0]);
                self.push(op, x);
                return Ok(());
            }
            // The constants and variables the bodies name.
            Op::ConstantTrue | Op::ConstantFalse | Op::ConstantComposite | Op::ConstantNull | Op::SpecConstantTrue | Op::SpecConstantFalse
            | Op::SpecConstantComposite | Op::Undef | Op::Variable
                if !self.in_fn =>
            {
                self.vals.insert(w[1], w[0]);
            }
            _ => {}
        }
        if matches!(ins.op, Op::Constant | Op::SpecConstant | Op::SpecConstantOp) && !self.in_fn {
            self.vals.insert(w[1], w[0]);
        }
        if self.in_fn && !matches!(ins.op, Op::Function | Op::FunctionEnd | Op::Label) {
            return self.inst(ins);
        }
        self.out.push(ins);
        Ok(())
    }

    /// An instruction of a function body.
    fn inst(&mut self, ins: Instruction) -> R<()> {
        let op = ins.op;
        if !has_result(op) {
            self.out.push(ins);
            return Ok(());
        }
        let w = ins.w.clone();
        let (rt, id) = (w[0], w[1]);
        self.vals.insert(id, rt);
        let res = self.long.get(&rt).copied();
        match op {
            Op::CompositeConstruct if res.is_some() => {
                let mut x = vec![rt, id];
                for &c in w.sub(2) {
                    match self.shape(c) {
                        Some((_, m)) => {
                            for i in 0..m {
                                let e = self.lane_of(c, i);
                                x.push(e);
                            }
                        }
                        None => x.push(c),
                    }
                }
                self.push(Op::CompositeConstruct, x);
            }
            Op::CompositeConstructReplicateEXT if res.is_some() => {
                let mut x = vec![rt, id];
                x.extend(std::iter::repeat_n(w[2], res.map_or(0, |r| r.1 as usize)));
                self.push(Op::CompositeConstruct, x);
            }
            Op::VectorShuffle if res.is_some() || self.is_long(w[2]) || self.is_long(w[3]) => {
                let n1 = self.shape(w[2]).map_or(0, |s| s.1);
                let mut x = vec![rt, id];
                for &c in w.sub(4) {
                    // (0xFFFFFFFF: the component has no value; any one does.)
                    let e = if c == u32::MAX || c < n1 { self.lane_of(w[2], if c == u32::MAX { 0 } else { c }) } else { self.lane_of(w[3], c - n1) };
                    x.push(e);
                }
                self.push(Op::CompositeConstruct, x);
            }
            Op::VectorExtractDynamic if self.is_long(w[2]) => {
                let (var, ep, p) = (self.fn_var(self.vals[&w[2]]), self.ptr(rt), self.id());
                self.push(Op::Store, vec![var, w[2]]);
                self.push(Op::AccessChain, vec![ep, p, var, w[3]]);
                self.push(Op::Load, vec![rt, id, p]);
            }
            Op::VectorInsertDynamic if res.is_some() => {
                let comp = res.map_or(0, |r| r.0);
                let (var, ep, p) = (self.fn_var(rt), self.ptr(comp), self.id());
                self.push(Op::Store, vec![var, w[2]]);
                self.push(Op::AccessChain, vec![ep, p, var, w[4]]);
                self.push(Op::Store, vec![p, w[3]]);
                self.push(Op::Load, vec![rt, id, var]);
            }
            Op::Dot if self.is_long(w[2]) => {
                let (comp, n) = self.shape(w[2]).unwrap_or_default();
                self.dot(comp, n, w[2], w[3], id);
            }
            Op::Any | Op::All if self.is_long(w[2]) => {
                let (_, n) = self.shape(w[2]).unwrap_or_default();
                let join = if op == Op::Any { Op::LogicalOr } else { Op::LogicalAnd };
                let mut acc = self.lane_of(w[2], 0);
                if n == 1 {
                    self.push(Op::CopyObject, vec![rt, id, acc]);
                }
                for i in 1..n {
                    let e = self.lane_of(w[2], i);
                    let r = if i + 1 == n { id } else { self.id() };
                    self.push(join, vec![rt, r, acc, e]);
                    acc = r;
                }
            }
            // The lanes whose whole value is this lane's: what each component's partition holds, in common.
            Op::GroupNonUniformPartitionNV if self.is_long(w[2]) => {
                let (_, n) = self.shape(w[2]).unwrap_or_default();
                let mut acc = 0;
                for i in 0..n {
                    let e = self.lane_of(w[2], i);
                    let p = if n == 1 { id } else { self.id() };
                    self.push(Op::GroupNonUniformPartitionNV, vec![rt, p, e]);
                    if i > 0 {
                        let r = if i + 1 == n { id } else { self.id() };
                        self.push(Op::BitwiseAnd, vec![rt, r, acc, p]);
                        acc = r;
                    } else {
                        acc = p;
                    }
                }
            }
            // The value is the same in every invocation when each of its components is: a vote on each, put together with AND.
            Op::GroupNonUniformAllEqual | Op::SubgroupAllEqualKHR if w.last().is_some_and(|&v| self.is_long(v)) => {
                let last = w.len() - 1;
                let (_, n) = self.shape(w[last]).unwrap_or_default();
                let mut acc = 0;
                for i in 0..n {
                    let e = self.lane_of(w[last], i);
                    let p = if n == 1 { id } else { self.id() };
                    let mut x = w.to_vec();
                    (x[1], x[last]) = (p, e);
                    self.push(op, x);
                    if i > 0 {
                        let r = if i + 1 == n { id } else { self.id() };
                        self.push(Op::LogicalAnd, vec![rt, r, acc, p]);
                        acc = r;
                    } else {
                        acc = p;
                    }
                }
            }
            // (The bits of a word as the 4 or 6-bit microscaling formats, and back: another number of components, so the frontend
            // writes the whole value, repacking the bits.)
            Op::Bitcast if (res.is_some() || self.is_long(w[2])) && res.map(|r| r.1) != self.shape(w[2]).map(|s| s.1) => {
                self.out.push(ins);
            }
            Op::Bitcast if self.is_long(w[2]) => {
                self.lanes(&ins, &[2])?;
            }
            // The struct of the two long vectors (the low and the high bits, the sum and the carry): each component's own struct, taken
            // apart and put together again.
            Op::UMulExtended | Op::SMulExtended | Op::IAddCarry | Op::ISubBorrow if self.is_long(w[2]) => {
                let Some(members) = self.structs.get(&rt).cloned().filter(|m| m.len() == 2) else { return fail("an extended arithmetic result that is not a struct of two") };
                let (Some(&(c0, n)), Some(&(c1, _))) = (self.long.get(&members[0]), self.long.get(&members[1])) else { return fail("an extended arithmetic result of members that are not long vectors") };
                let st = self.pair(c0, c1);
                let (mut first, mut second) = (vec![members[0], self.id()], vec![members[1], self.id()]);
                for i in 0..n {
                    let (x, y) = (self.lane(w[2], i), self.lane(w[3], i));
                    let [r, a, b] = std::array::from_fn(|_| self.id());
                    self.push(op, vec![st, r, x, y]);
                    self.push(Op::CompositeExtract, vec![c0, a, r, 0]);
                    self.push(Op::CompositeExtract, vec![c1, b, r, 1]);
                    first.push(a);
                    second.push(b);
                }
                let (f, s) = (first[1], second[1]);
                self.push(Op::CompositeConstruct, first);
                self.push(Op::CompositeConstruct, second);
                self.push(Op::CompositeConstruct, vec![rt, id, f, s]);
            }
            Op::ExtInst if self.sets.get(&w[2]).is_some_and(|s| s == "GLSL.std.450") && (res.is_some() || w.sub(4).iter().any(|v| self.is_long(*v))) => {
                self.glsl(&ins)?;
            }
            _ if res.is_some() => match lane_positions(op) {
                Some(pos) => self.lanes(&ins, pos)?,
                None if keeps_value(op) => self.out.push(ins),
                None => return fail(format!("SPIR-V instruction {op} on a long vector is not supported")),
            },
            _ => self.out.push(ins),
        }
        Ok(())
    }

    /// The constructs of long vectors of `SPREAD_LANES` components or more in the function just written, each as a variable of the
    /// array and a store of every component right after the instruction that made it (at `k + zero`, see `SPREAD_LANES`), the
    /// construct itself being the load of the variable. (A component that is not made in the block of the construct, a constant or
    /// a phi, is stored where the construct was.)
    fn spread_constructs(&mut self) {
        let body = self.out.split_off(self.fn_start);
        let mut def: HashMap<u32, usize> = HashMap::new();
        let mut block = Vec::with_capacity(body.len());
        let mut b = 0;
        for (i, ins) in body.iter().enumerate() {
            if ins.op == Op::Label {
                b += 1;
            }
            block.push(b);
            if has_result(ins.op) && ins.w.len() > 1 && !matches!(ins.op, Op::Phi | Op::FunctionParameter | Op::Variable | Op::Function) {
                def.insert(ins.w[1], i);
            }
        }
        // (The stores after the instruction at an index: variable, component type, component, value.)
        let mut after: HashMap<usize, Vec<(u32, u32, u32, u32)>> = HashMap::new();
        let mut sites: HashMap<usize, (u32, u32, Vec<(u32, u32)>)> = HashMap::new();
        for (ci, ins) in body.iter().enumerate() {
            if ins.op != Op::CompositeConstruct {
                continue;
            }
            let Some(&(comp, n)) = self.long.get(&ins.w[0]) else { continue };
            if n < SPREAD_LANES || ins.w.len() != n as usize + 2 {
                continue;
            }
            let (var, ptr) = (self.id(), self.ptr(ins.w[0]));
            self.fvars.push(Instruction { op: Op::Variable, w: vec![ptr, var, FUNCTION].into() });
            let mut here = Vec::new();
            for (k, &v) in ins.w.sub(2).iter().enumerate() {
                match def.get(&v) {
                    Some(&d) if d < ci && block[d] == block[ci] => after.entry(d).or_default().push((var, comp, k as u32, v)),
                    _ => here.push((k as u32, v)),
                }
            }
            sites.insert(ci, (var, comp, here));
        }
        if sites.is_empty() {
            self.out.extend(body);
            return;
        }
        // (The zero is read once, in the first block after its variables.)
        let uint = self.uint.unwrap_or(0);
        let (zero, zero_var) = (self.id(), self.opaque_zero());
        let entry = body.iter().position(|i| i.op == Op::Label).map_or(0, |l| l + 1 + body[l + 1..].iter().take_while(|i| i.op == Op::Variable).count());
        let mut out = Vec::with_capacity(body.len() + 3 * after.len());
        for (i, ins) in body.into_iter().enumerate() {
            if i == entry {
                out.push(Instruction { op: Op::Load, w: vec![uint, zero, zero_var].into() });
            }
            let stores = after.remove(&i);
            match sites.remove(&i) {
                Some((var, comp, here)) => {
                    for (k, v) in here {
                        self.store_component(&mut out, var, comp, k, v, zero);
                    }
                    out.push(Instruction { op: Op::Load, w: vec![ins.w[0], ins.w[1], var].into() });
                }
                None => out.push(ins),
            }
            for (var, comp, k, v) in stores.into_iter().flatten() {
                self.store_component(&mut out, var, comp, k, v, zero);
            }
        }
        self.out.extend(out);
    }

    /// The instructions that store `value` in component `k` of the array variable `var` (of `comp` components), at `k + zero`.
    fn store_component(&mut self, out: &mut Vec<Instruction>, var: u32, comp: u32, k: u32, value: u32, zero: u32) {
        let (ptr, p, at, uint) = (self.ptr(comp), self.id(), self.id(), self.uint.unwrap_or(0));
        let k = self.index(k);
        out.push(Instruction { op: Op::IAdd, w: vec![uint, at, k, zero].into() });
        out.push(Instruction { op: Op::AccessChain, w: vec![ptr, p, var, at].into() });
        out.push(Instruction { op: Op::Store, w: vec![p, value].into() });
    }

    /// The Input variable that holds zero at run time, unknown to the driver's compiler (the frontend gives it the value
    /// `BuiltIn::TwilightOpaqueZero` stands for).
    fn opaque_zero(&mut self) -> u32 {
        if let Some(z) = self.zero {
            return z;
        }
        let (var, uint) = (self.id(), self.uint.unwrap_or(0));
        let ptr = self.ptr_in(INPUT, uint);
        self.pending.push(Instruction { op: Op::Variable, w: vec![ptr, var, INPUT].into() });
        self.pending.push(Instruction { op: Op::Decorate, w: vec![var, Decoration::BuiltIn, BuiltIn::TwilightOpaqueZero].into() });
        self.zero = Some(var);
        var
    }

    /// Component `i` of a vector value that is long or not.
    fn lane_of(&mut self, v: u32, i: u32) -> u32 {
        if self.is_long(v) {
            return self.lane(v, i);
        }
        let Some((comp, _)) = self.shape(v) else { return v };
        let r = self.id();
        self.push(Op::CompositeExtract, vec![comp, r, v, i]);
        r
    }

    /// The instruction `ins`, with a long vector result, once for each component and the results put together.
    fn lanes(&mut self, ins: &Instruction, pos: &[usize]) -> R<()> {
        let w = &ins.w;
        let (comp, n) = self.long[&w[0]];
        if lane_loop(ins.op, self.bytes.get(&comp).copied().unwrap_or(4), n) {
            self.out.push(ins.clone());
            return Ok(());
        }
        let op = if ins.op == Op::VectorTimesScalar { Op::FMul } else { ins.op };
        let mut done = vec![w[0], w[1]];
        for i in 0..n {
            let mut x: Vec<u32> = w.to_vec();
            x[0] = comp;
            x[1] = self.id();
            for &p in pos {
                if p < x.len() {
                    x[p] = self.lane(w[p], i);
                }
            }
            done.push(x[1]);
            for d in self.lane_deco.get(&w[1]).cloned().unwrap_or_default() {
                let mut dw = vec![x[1]];
                dw.extend(d);
                self.pending.push(Instruction { op: Op::Decorate, w: dw.into() });
            }
            self.push(op, x);
        }
        self.push(Op::CompositeConstruct, done);
        Ok(())
    }

    /// `out` = the sum of the products of the components of `a` and `b`.
    fn dot(&mut self, comp: u32, n: u32, a: u32, b: u32, out: u32) {
        let mut acc = 0;
        for i in 0..n {
            let (x, y) = (self.lane(a, i), self.lane(b, i));
            let last = i + 1 == n;
            let p = if i == 0 && last { out } else { self.id() };
            self.push(Op::FMul, vec![comp, p, x, y]);
            if i == 0 {
                acc = p;
                continue;
            }
            let s = if last { out } else { self.id() };
            self.push(Op::FAdd, vec![comp, s, acc, p]);
            acc = s;
        }
    }

    /// The long vector `a` - `b`.
    fn difference(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.vals[&a];
        let (comp, n) = self.long[&ty];
        let mut done = vec![ty, 0];
        for i in 0..n {
            let (x, y, r) = (self.lane(a, i), self.lane(b, i), self.id());
            self.push(Op::FSub, vec![comp, r, x, y]);
            done.push(r);
        }
        let v = self.id();
        done[1] = v;
        self.push(Op::CompositeConstruct, done);
        self.vals.insert(v, ty);
        v
    }

    /// `out` = the length of `x`.
    fn length(&mut self, set: u32, x: u32, out: u32) {
        let (comp, n) = self.shape(x).unwrap_or_default();
        let d = self.id();
        self.dot(comp, n, x, x, d);
        self.push(Op::ExtInst, vec![comp, out, set, X::Sqrt, d]);
    }

    /// A GLSL.std.450 instruction with a long vector result or operand.
    fn glsl(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id, set, inst) = (w[0], w[1], w[2], w[3]);
        let res = self.long.get(&rt).copied();
        match inst {
            // The ones that act on each component alone.
            i if lane_wise_glsl(i) => {
                if res.is_none() {
                    return fail(format!("GLSL.std.450 instruction {inst} with a long vector operand and a result that is not one"));
                }
                let pos: Vec<usize> = (4..w.len()).collect();
                self.lanes(ins, &pos)
            }
            X::Length => {
                self.length(set, w[4], id);
                Ok(())
            }
            X::Distance => {
                let d = self.difference(w[4], w[5]);
                self.length(set, d, id);
                Ok(())
            }
            X::Normalize => {
                let (comp, n) = self.shape(w[4]).unwrap_or_default();
                let len = self.id();
                self.length(set, w[4], len);
                let mut done = vec![rt, id];
                for i in 0..n {
                    let (x, r) = (self.lane(w[4], i), self.id());
                    self.push(Op::FDiv, vec![comp, r, x, len]);
                    done.push(r);
                }
                self.push(Op::CompositeConstruct, done);
                Ok(())
            }
            // I - 2 dot(N, I) N
            X::Reflect => {
                let (comp, n) = self.shape(w[4]).unwrap_or_default();
                let (d, d2) = (self.id(), self.id());
                self.dot(comp, n, w[5], w[4], d);
                self.push(Op::FAdd, vec![comp, d2, d, d]);
                let mut done = vec![rt, id];
                for i in 0..n {
                    let (x, y, t, r) = (self.lane(w[4], i), self.lane(w[5], i), self.id(), self.id());
                    self.push(Op::FMul, vec![comp, t, d2, y]);
                    self.push(Op::FSub, vec![comp, r, x, t]);
                    done.push(r);
                }
                self.push(Op::CompositeConstruct, done);
                Ok(())
            }
            // dot(Nref, I) < 0 ? N : -N
            X::FaceForward => {
                let (comp, n) = self.shape(w[4]).unwrap_or_default();
                let (d, c, zero, boolean) = (self.id(), self.id(), self.zero(comp), self.bool_type());
                self.dot(comp, n, w[6], w[5], d);
                self.push(Op::FOrdLessThan, vec![boolean, c, d, zero]);
                let mut done = vec![rt, id];
                for i in 0..n {
                    let (x, neg, r) = (self.lane(w[4], i), self.id(), self.id());
                    self.push(Op::FNegate, vec![comp, neg, x]);
                    self.push(Op::Select, vec![comp, r, c, x, neg]);
                    done.push(r);
                }
                self.push(Op::CompositeConstruct, done);
                Ok(())
            }
            // I scaled by eta, minus the part along N, or zero when it does not get through.
            X::Refract => {
                let (comp, n) = self.shape(w[4]).unwrap_or_default();
                let (one, zero, boolean) = (self.one(comp)?, self.zero(comp), self.bool_type());
                let [d, d2, t, e2, e2t, k, c, sk, ed, s] = std::array::from_fn(|_| self.id());
                let eta = w[6];
                self.dot(comp, n, w[5], w[4], d);
                self.push(Op::FMul, vec![comp, d2, d, d]);
                self.push(Op::FSub, vec![comp, t, one, d2]);
                self.push(Op::FMul, vec![comp, e2, eta, eta]);
                self.push(Op::FMul, vec![comp, e2t, e2, t]);
                self.push(Op::FSub, vec![comp, k, one, e2t]);
                self.push(Op::FOrdLessThan, vec![boolean, c, k, zero]);
                self.push(Op::ExtInst, vec![comp, sk, set, X::Sqrt, k]);
                self.push(Op::FMul, vec![comp, ed, eta, d]);
                self.push(Op::FAdd, vec![comp, s, ed, sk]);
                let mut done = vec![rt, id];
                for i in 0..n {
                    let (x, y) = (self.lane(w[4], i), self.lane(w[5], i));
                    let [a, b, r, z] = std::array::from_fn(|_| self.id());
                    self.push(Op::FMul, vec![comp, a, eta, x]);
                    self.push(Op::FMul, vec![comp, b, s, y]);
                    self.push(Op::FSub, vec![comp, r, a, b]);
                    self.push(Op::Select, vec![comp, z, c, zero, r]);
                    done.push(z);
                }
                self.push(Op::CompositeConstruct, done);
                Ok(())
            }
            // The fraction (or significand) is the result and the whole part (or exponent) goes through the pointer.
            X::Modf | X::Frexp => {
                let (comp, n) = self.long[&rt];
                let Some(&(sc, pointee)) = self.vals.get(&w[5]).and_then(|t| self.pointers.get(t)) else { return fail("a Modf or Frexp pointer that is not one") };
                let Some(&(pcomp, _)) = self.long.get(&pointee) else { return fail("a Modf or Frexp pointer to something that is not a long vector") };
                let ep = self.ptr_in(sc, pcomp);
                let mut done = vec![rt, id];
                for i in 0..n {
                    let x = self.lane(w[4], i);
                    let [at, r] = std::array::from_fn(|_| self.id());
                    let index = self.index(i);
                    self.push(Op::AccessChain, vec![ep, at, w[5], index]);
                    self.push(Op::ExtInst, vec![comp, r, set, inst, x, at]);
                    done.push(r);
                }
                self.push(Op::CompositeConstruct, done);
                Ok(())
            }
            // The struct of the two long vectors: each component's own struct, taken apart and put together again.
            X::ModfStruct | X::FrexpStruct => {
                let Some(members) = self.structs.get(&rt).cloned().filter(|m| m.len() == 2) else { return fail("a ModfStruct or FrexpStruct result that is not a struct of two") };
                let (Some(&(c0, n)), Some(&(c1, _))) = (self.long.get(&members[0]), self.long.get(&members[1])) else { return fail("a ModfStruct or FrexpStruct of members that are not long vectors") };
                let st = self.pair(c0, c1);
                let (mut first, mut second) = (vec![members[0], self.id()], vec![members[1], self.id()]);
                for i in 0..n {
                    let x = self.lane(w[4], i);
                    let [r, a, b] = std::array::from_fn(|_| self.id());
                    self.push(Op::ExtInst, vec![st, r, set, inst, x]);
                    self.push(Op::CompositeExtract, vec![c0, a, r, 0]);
                    self.push(Op::CompositeExtract, vec![c1, b, r, 1]);
                    first.push(a);
                    second.push(b);
                }
                let (f, s) = (first[1], second[1]);
                self.push(Op::CompositeConstruct, first);
                self.push(Op::CompositeConstruct, second);
                self.push(Op::CompositeConstruct, vec![rt, id, f, s]);
                Ok(())
            }
            _ => fail(format!("GLSL.std.450 instruction {inst} on a long vector is not supported")),
        }
    }

    /// The unsigned constant `i`, for an index.
    fn index(&mut self, i: u32) -> u32 {
        if let Some(&c) = self.indices.get(&i) {
            return c;
        }
        let (c, uint) = (self.id(), self.uint.unwrap_or(0));
        self.pending.push(Instruction { op: Op::Constant, w: vec![uint, c, i].into() });
        self.indices.insert(i, c);
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_subgroup_operation_acts_on_the_value_of_each_component() {
        // OpGroupNonUniformIAdd %rt %id %scope %operation %value: the value is the fifth word.
        assert_eq!(lane_positions(Op::GroupNonUniformIAdd), Some(&[4][..]));
        assert_eq!(lane_positions(Op::GroupNonUniformLogicalXor), Some(&[4][..]));
        // OpGroupNonUniformShuffle %rt %id %scope %value %index: the value is the fourth word, the index stays.
        assert_eq!(lane_positions(Op::GroupNonUniformShuffle), Some(&[3][..]));
        assert_eq!(lane_positions(Op::GroupNonUniformBroadcastFirst), Some(&[3][..]));
        // A ballot is not on a value of the vector's components.
        assert_eq!(lane_positions(Op::GroupNonUniformBallot), None);
    }
}
