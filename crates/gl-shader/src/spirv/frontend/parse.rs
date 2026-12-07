//! Parsing: module parsing, constant folding. Ports `src/spirv/frontend/parse.ts`.
use std::collections::HashMap;
use std::rc::Rc;

use indexmap::IndexMap;

use crate::consteval::ConstScalar;
use crate::error::CompileError;
use crate::jsnum;
use crate::translator::stage_types::SpirvEnv;
use crate::spirv::spirv::{read_string, Decoration, GLSLstd450 as X, Instruction, Op};
use crate::types::ScalarKind;

use super::base::{ConstEntry, EntryPointInfo, ExecMode, SpirvFrontend};
use super::ir::*;

struct PartialBlock {
    label: u32,
    phis: Vec<Instruction>,
    body: Vec<Instruction>,
    merge: Option<Instruction>,
}

struct FnBuilder {
    id: u32,
    ret: u32,
    params: Vec<(u32, u32)>,
    vars: Vec<Instruction>,
    blocks: Vec<Rc<Block>>,
    by_label: HashMap<u32, Rc<Block>>,
}

fn js_undefined(what: &str) -> CompileError {
    CompileError::internal(format!("Cannot read properties of undefined (reading '{what}')"))
}

fn scalar_num(x: &ConstScalar) -> f64 {
    match x {
        ConstScalar::Num(n) => *n,
        ConstScalar::Bool(b) => *b as u8 as f64,
        ConstScalar::Big(b) => *b as f64,
    }
}

fn truthy(x: &ConstScalar) -> bool {
    match x {
        ConstScalar::Num(n) => *n != 0.0 && !n.is_nan(),
        ConstScalar::Bool(b) => *b,
        ConstScalar::Big(b) => *b != 0,
    }
}

/// `(typeof x === 'boolean' ? (x ? 1 : 0) : x) | 0`
fn sx(x: &ConstScalar) -> f64 {
    jsnum::to_int32(scalar_num(x)) as f64
}
/// `... >>> 0`
fn ux(x: &ConstScalar) -> f64 {
    jsnum::to_uint32(scalar_num(x)) as f64
}

fn norm(x: f64, k: Option<ScalarKind>) -> ConstScalar {
    match k {
        Some(ScalarKind::Bool) => ConstScalar::Bool(x != 0.0 && !x.is_nan()),
        Some(ScalarKind::Int) => ConstScalar::Num(jsnum::to_int32(x) as f64),
        Some(ScalarKind::Uint) => ConstScalar::Num(jsnum::to_uint32(x) as f64),
        _ => ConstScalar::Num(jsnum::fround(x)),
    }
}

fn b(x: bool) -> ConstScalar {
    ConstScalar::Bool(x)
}

/// `x` as an integer of `width` bits: the low bits, sign-extended for a signed type, zero-extended otherwise (an 8 or 16-bit
/// constant is held as the 32-bit integer of its value, a specialization's bytes being as many as the type has).
fn wrap_int(x: f64, width: u32, signed: bool) -> f64 {
    let w = jsnum::to_uint32(x);
    match (width, signed) {
        (8 | 16, true) => ((w << (32 - width)) as i32 >> (32 - width)) as f64,
        (8 | 16, false) => (w & ((1u32 << width) - 1)) as f64,
        (_, true) => w as i32 as f64,
        (_, false) => w as f64,
    }
}

/// OpQuantizeToF16 of a constant: the nearest half float (ties to even; an overflow gives an infinity, and an infinity and a
/// NaN stay), a half denormal flushed to a zero of its sign (as `spvF16f` does at run time).
fn quantize_f16(x: f64) -> f64 {
    let h = crate::consteval::to_half(x);
    if h.abs() < 6.103515625e-5 {
        0.0f64.copysign(h)
    } else {
        h
    }
}

/// Component-wise application over the vector / scalar operands.
fn zip(f: &dyn Fn(&[ConstScalar]) -> ConstScalar, vs: &[CVal]) -> CVal {
    let arr = vs.iter().find_map(|v| if let CVal::A(a) = v { Some(a.len()) } else { None });
    let Some(n) = arr else {
        let xs: Vec<ConstScalar> = vs
            .iter()
            .map(|v| match v {
                CVal::S(s) => s.clone(),
                CVal::A(_) => ConstScalar::Num(f64::NAN),
            })
            .collect();
        return CVal::S(f(&xs));
    };
    CVal::A(
        (0..n)
            .map(|i| {
                let sub: Vec<CVal> = vs
                    .iter()
                    .map(|v| match v {
                        CVal::A(a) => a.get(i).cloned().unwrap_or(CVal::num(f64::NAN)),
                        o => o.clone(),
                    })
                    .collect();
                zip(f, &sub)
            })
            .collect(),
    )
}

const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
/// The id `OpFmaKHR` takes for the extended instruction set it is translated as (no module has an id this large).
const FMA_SET: u32 = u32::MAX;

impl SpirvFrontend {
    pub(crate) fn parse(&mut self) -> R<()> {
        let mut fnb: Option<FnBuilder> = None;
        let mut block: Option<PartialBlock> = None;
        let mut groups: HashMap<u32, IndexMap<u32, Vec<u32>>> = HashMap::new();
        let mut group_members: HashMap<u32, HashMap<u32, IndexMap<u32, Vec<u32>>>> = HashMap::new();
        let insts = self.module.instructions.clone();
        // A demoted invocation is a helper one from then on, which the subgroup operations of the whole shader must know.
        if insts.iter().any(|i| i.op == Op::DemoteToHelperInvocation) {
            self.tr.demoted_flag();
            self.global_decls.push("var<private> _w_demoted: bool;".to_string());
        }
        for ins in &insts {
            // SPV_EXT_replicated_composites: a replicated composite is the plain one with its value named once per member.
            let replicated;
            let ins = if matches!(ins.op, Op::ConstantCompositeReplicateEXT | Op::SpecConstantCompositeReplicateEXT | Op::CompositeConstructReplicateEXT) {
                replicated = self.expand_replicate(ins)?;
                &replicated
            } else if ins.op == Op::ControlBarrierArriveEXT {
                // SPV_EXT_split_barrier: the barrier is made whole where it is waited for.
                continue;
            } else if ins.op == Op::ControlBarrierWaitEXT {
                replicated = Instruction { op: Op::ControlBarrier, w: ins.w.clone() };
                &replicated
            } else if ins.op == Op::FmaKHR {
                // SPV_KHR_fma: OpFmaKHR is the Fma of GLSL.std.450, whether or not the module imports that set.
                self.ext_imports.insert(FMA_SET, "GLSL.std.450".to_string());
                replicated = Instruction { op: Op::ExtInst, w: vec![ins.w[0], ins.w[1], FMA_SET, X::Fma, ins.w[2], ins.w[3], ins.w[4]].into() };
                &replicated
            } else {
                ins
            };
            let w = &ins.w;
            match ins.op {
                Op::Capability => {
                    self.caps.insert(w[0]);
                    continue;
                }
                Op::Name => {
                    self.names.insert(w[0], read_string(w, 1).0);
                    continue;
                }
                Op::MemberName => {
                    let idx = w[1] as usize;
                    let arr = self.member_names.entry(w[0]).or_default();
                    if idx < 1 << 20 {
                        if arr.len() <= idx {
                            arr.resize(idx + 1, None);
                        }
                        arr[idx] = Some(read_string(w, 2).0);
                    }
                    continue;
                }
                Op::ExtInstImport => {
                    self.ext_imports.insert(w[0], read_string(w, 1).0);
                    continue;
                }
                Op::EntryPoint => {
                    let (name, next) = read_string(w, 2);
                    self.entry_points.push(EntryPointInfo { model: w[0], fn_: w[1], name, iface: w.sub(next).to_vec() });
                    continue;
                }
                Op::ExecutionMode | Op::ExecutionModeId => {
                    self.modes.entry(w[0]).or_default().push(ExecMode { mode: w[1], args: w.sub(2).to_vec() });
                    continue;
                }
                Op::Decorate | Op::DecorateId | Op::DecorateString => {
                    self.decos.entry(w[0]).or_default().insert(w[1], w.sub(2).to_vec());
                    continue;
                }
                Op::MemberDecorate | Op::MemberDecorateString | Op::MemberDecorateIdEXT => {
                    self.member_decos.entry(w[0]).or_default().entry(w[1]).or_default().insert(w[2], w.sub(3).to_vec());
                    continue;
                }
                Op::DecorationGroup => {
                    groups.insert(w[0], self.decos.get(&w[0]).cloned().unwrap_or_default());
                    group_members.insert(w[0], self.member_decos.get(&w[0]).cloned().unwrap_or_default());
                    continue;
                }
                Op::GroupDecorate => {
                    let g = groups.get(&w[0]).cloned().unwrap_or_default();
                    for t in w.sub(1) {
                        let m = self.decos.entry(*t).or_default();
                        for (k, v) in &g {
                            m.insert(*k, v.clone());
                        }
                    }
                    continue;
                }
                Op::GroupMemberDecorate => {
                    let g = groups.get(&w[0]).cloned().unwrap_or_default();
                    let mut i = 1;
                    while i + 1 < w.len() {
                        let mm = self.member_decos.entry(w[i]).or_default().entry(w[i + 1]).or_default();
                        for (k, v) in &g {
                            mm.insert(*k, v.clone());
                        }
                        i += 2;
                    }
                    continue;
                }
                // Types
                Op::TypeVoid => {
                    self.types.insert(w[0], SType::Void);
                    continue;
                }
                Op::TypeBool => {
                    self.types.insert(w[0], SType::Bool);
                    continue;
                }
                Op::TypeInt => {
                    self.types.insert(w[0], SType::Int { width: w[1], signed: w[2] == 1 });
                    continue;
                }
                Op::TypeFloat if w.get(2).is_some_and(|e| super::mx::is_mx_encoding(*e)) => {
                    // (A microscaling format has no arithmetic: its values are the bits, in an unsigned integer.)
                    self.types.insert(w[0], SType::Int { width: w[1], signed: false });
                    self.fenc.insert(w[0], w[2]);
                    self.mx.insert(w[0], w[2]);
                    continue;
                }
                Op::TypeFloat => {
                    self.types.insert(w[0], SType::Float { width: w[1] });
                    if let Some(&enc) = w.get(2) {
                        self.fenc.insert(w[0], enc);
                        // The functions that round to the format and (de)code its bits, which loads and stores need.
                        if let Some((k, _, _)) = self.narrow_of(w[0]) {
                            self.ensure_round_helpers(k);
                        }
                    }
                    continue;
                }
                Op::TypeVector => {
                    // (Hostile counts would allocate per component: SPIR-V vectors have 2 to 4 components, 8 / 16 with Vector16.)
                    if w[2] > 16 {
                        return fail(format!("unsupported vector component count {}", w[2]));
                    }
                    self.types.insert(w[0], SType::Vector { comp: w[1], n: w[2] as i64 });
                    continue;
                }
                Op::TypeMatrix => {
                    if w[2] > 16 {
                        return fail(format!("unsupported matrix column count {}", w[2]));
                    }
                    self.types.insert(w[0], SType::Matrix { col: w[1], n: w[2] as i64 });
                    continue;
                }
                Op::TypeImage => {
                    self.types.insert(
                        w[0],
                        SType::Image { sampled: w[1], dim: w[2], depth: w[3], arrayed: w[4] == 1, ms: w[5] == 1, mode: w[6], format: w[7] },
                    );
                    continue;
                }
                Op::TypeSampler => {
                    self.types.insert(w[0], SType::Sampler);
                    continue;
                }
                Op::TypeSampledImage => {
                    self.types.insert(w[0], SType::SampledImage { image: w[1] });
                    continue;
                }
                Op::TypeArray => {
                    let len = self.const_int(w[2])? as i64;
                    self.types.insert(w[0], SType::Array { elem: w[1], len });
                    continue;
                }
                Op::TypeRuntimeArray => {
                    self.types.insert(w[0], SType::RuntimeArray { elem: w[1] });
                    continue;
                }
                Op::TypeStruct => {
                    self.types.insert(w[0], SType::Struct { members: w.sub(1).to_vec() });
                    continue;
                }
                Op::TypePointer => {
                    self.types.insert(w[0], SType::Pointer { sc: w[1], pointee: w[2] });
                    continue;
                }
                // SPV_KHR_untyped_pointers: a pointer that names no pointee (see `untyped.rs`).
                Op::TypeUntypedPointerKHR => {
                    self.types.insert(UNTYPED, SType::Struct { members: Vec::new() });
                    self.types.insert(w[0], SType::Pointer { sc: w[1], pointee: UNTYPED });
                    continue;
                }
                Op::TypeFunction => {
                    self.types.insert(w[0], SType::Function { ret: w[1], params: w.sub(2).to_vec() });
                    continue;
                }
                // SPV_KHR_cooperative_matrix: component type, scope, rows, columns and use. The sizes are constants (maybe
                // specialization ones, already folded above in module order).
                Op::TypeCooperativeMatrixKHR => {
                    let (rows, cols) = (self.const_int(w[3])? as i64, self.const_int(w[4])? as i64);
                    if rows <= 0 || cols <= 0 || rows.saturating_mul(cols) > 1 << 14 {
                        return fail(format!("unsupported cooperative matrix size {rows}x{cols}"));
                    }
                    let use_ = self.const_int(w[5]).unwrap_or(0.0) as u32;
                    self.types.insert(w[0], SType::CoopMat { elem: w[1], rows, cols, use_ });
                    continue;
                }
                // SPV_NV_cooperative_matrix: the same without a use (every matrix may be an operand or the accumulator).
                Op::TypeCooperativeMatrixNV => {
                    let (rows, cols) = (self.const_int(w[3])? as i64, self.const_int(w[4])? as i64);
                    if rows <= 0 || cols <= 0 || rows.saturating_mul(cols) > 1 << 14 {
                        return fail(format!("unsupported cooperative matrix size {rows}x{cols}"));
                    }
                    self.types.insert(w[0], SType::CoopMat { elem: w[1], rows, cols, use_: 2 });
                    continue;
                }
                // SPV_ARM_tensors: the element type and the rank (a constant); the shape, when there is one, is not needed (the
                // shader reads the sizes of the tensor bound).
                Op::TypeTensorARM => {
                    let rank = self.const_int(w[2])? as i64;
                    if !(1..=crate::spirv::frontend::tensors::MAX_RANK).contains(&rank) {
                        return fail(format!("unsupported tensor rank {rank}"));
                    }
                    self.types.insert(w[0], SType::Tensor { elem: w[1], rank: rank as u32 });
                    continue;
                }
                // SPV_EXT_descriptor_heap: a buffer is what the descriptor in the heap stands for (`heap.rs`).
                Op::TypeBufferEXT => {
                    self.types.insert(w[0], SType::Opaque);
                    continue;
                }
                Op::TypeOpaque | Op::TypeForwardPointer => {
                    self.types.insert(w[0], SType::Opaque);
                    continue;
                }
                // Constants
                Op::ConstantTrue | Op::ConstantFalse | Op::SpecConstantTrue | Op::SpecConstantFalse => {
                    let mut v = ins.op == Op::ConstantTrue || ins.op == Op::SpecConstantTrue;
                    let spec = ins.op == Op::SpecConstantTrue || ins.op == Op::SpecConstantFalse;
                    if spec {
                        if let Some(o) = self.spec_override(w[1]) {
                            v = o as u32 != 0;
                        }
                    }
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v: CVal::S(ConstScalar::Bool(v)), spec });
                    continue;
                }
                Op::Constant | Op::SpecConstant => {
                    let spec = ins.op == Op::SpecConstant;
                    let mut bits: Vec<u32> = w.sub(2).to_vec();
                    if spec {
                        if let Some(o) = self.spec_override(w[1]) {
                            bits = vec![o as u32, (o >> 32) as u32];
                        }
                    }
                    let v = self.decode_scalar(w[0], &bits)?;
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v, spec });
                    continue;
                }
                // SPV_KHR_constant_data: an array of integers or floats given as its bytes (a specialization replaces them all).
                Op::ConstantDataKHR | Op::SpecConstantDataKHR => {
                    let spec = ins.op == Op::SpecConstantDataKHR;
                    let mut bytes: Vec<u8> = w.sub(2).iter().flat_map(|x| x.to_le_bytes()).collect();
                    if spec {
                        if let Some(o) = self.spec_data_override(w[1]) {
                            bytes = o.clone();
                        }
                    }
                    let v = self.decode_constant_data(w[0], &bytes)?;
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v, spec });
                    continue;
                }
                Op::ConstantComposite | Op::SpecConstantComposite => {
                    let mut vs = Vec::new();
                    for id in w.sub(2) {
                        vs.push(self.const_val(*id)?);
                    }
                    // A cooperative matrix constant names its one component: every element has it.
                    if let Some(SType::CoopMat { rows, cols, .. }) = self.types.get(&w[0]) {
                        let v = vs.first().cloned().unwrap_or_else(|| CVal::num(0.0));
                        vs = vec![v; (rows * cols) as usize];
                    }
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v: CVal::A(vs), spec: ins.op == Op::SpecConstantComposite });
                    continue;
                }
                Op::ConstantNull => {
                    let v = self.zero_cval(w[0])?;
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v, spec: false });
                    continue;
                }
                Op::SpecConstantOp => {
                    let v = self.fold_spec_op(w[0], w[2], w.sub(3))?;
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v, spec: true });
                    continue;
                }
                // The size of a descriptor in the heap (every kind of descriptor has the same size).
                Op::ConstantSizeOfEXT => {
                    self.consts.insert(w[1], ConstEntry { ty: w[0], v: CVal::num(super::heap::DESCRIPTOR_SIZE as f64), spec: false });
                    continue;
                }
                Op::ConstantSampler => return fail("OpConstantSampler is not supported"),
                _ => {}
            }
            // Module-scope variables / undefs
            let Some(f) = fnb.as_mut() else {
                if ins.op == Op::Variable {
                    let Some(SType::Pointer { pointee, .. }) = self.types.get(&w[0]).cloned() else {
                        return fail("variable without pointer type");
                    };
                    self.globals.insert(
                        w[1],
                        Global { id: w[1], ty: w[0], pointee, sc: w[2], init: if w.len() > 3 { Some(w[3]) } else { None } },
                    );
                    self.result_types.insert(w[1], w[0]);
                    continue;
                }
                // The data type the variable is meant to hold (and its initializer) are optional operands.
                if ins.op == Op::UntypedVariableKHR {
                    let pointee = if w.len() > 3 { w[3] } else { UNTYPED };
                    self.globals.insert(w[1], Global { id: w[1], ty: w[0], pointee, sc: w[2], init: if w.len() > 4 { Some(w[4]) } else { None } });
                    self.result_types.insert(w[1], w[0]);
                    continue;
                }
                if ins.op == Op::Undef {
                    self.undefs.insert(w[1], w[0]);
                    self.result_types.insert(w[1], w[0]);
                    continue;
                }
                if ins.op == Op::Function {
                    fnb = Some(FnBuilder { id: w[1], ret: w[0], params: Vec::new(), vars: Vec::new(), blocks: Vec::new(), by_label: HashMap::new() });
                    continue;
                }
                continue;
            };
            // Inside a function
            match ins.op {
                Op::FunctionParameter => {
                    f.params.push((w[1], w[0]));
                    self.result_types.insert(w[1], w[0]);
                    continue;
                }
                Op::FunctionEnd => {
                    let Some(f) = fnb.take() else { return Err(crate::error::CompileError::internal("Cannot read properties of null (reading 'blocks')")) };
                    self.functions.insert(
                        f.id,
                        Rc::new(SpvFn { id: f.id, ret: f.ret, params: f.params, vars: f.vars, blocks: f.blocks, by_label: f.by_label }),
                    );
                    continue;
                }
                Op::Label => {
                    block = Some(PartialBlock { label: w[0], phis: Vec::new(), body: Vec::new(), merge: None });
                    continue;
                }
                Op::Line | Op::NoLine | Op::Nop => continue,
                _ => {}
            }
            // (An instruction of a non-semantic set, such as the end of a debug scope, may follow the terminator of the last block.)
            if block.is_none() && ins.op == Op::ExtInst {
                continue;
            }
            let Some(blk) = block.as_mut() else { return fail("instruction outside of a block") };
            match ins.op {
                Op::Variable => {
                    f.vars.push(ins.clone());
                    self.result_types.insert(w[1], w[0]);
                    continue;
                }
                Op::Phi => {
                    blk.phis.push(ins.clone());
                    self.result_types.insert(w[1], w[0]);
                    self.def_inst.insert(w[1], ins.clone());
                    continue;
                }
                Op::SelectionMerge | Op::LoopMerge => {
                    blk.merge = Some(ins.clone());
                    continue;
                }
                Op::Branch | Op::BranchConditional | Op::Switch | Op::Return | Op::ReturnValue | Op::Kill | Op::Unreachable
                | Op::TerminateInvocation | Op::AbortKHR | Op::EmitMeshTasksEXT => {
                    let Some(p) = block.take() else { return Err(crate::error::CompileError::internal("Cannot read properties of null (reading 'label')")) };
                    let bk = Rc::new(Block { label: p.label, phis: p.phis, body: p.body, merge: p.merge, term: ins.clone() });
                    f.blocks.push(bk.clone());
                    f.by_label.insert(bk.label, bk);
                    continue;
                }
                _ => {}
            }
            if !self.mm_wide && self.orders_memory(ins) && (self.caps.contains(&CAP_VULKAN_MEMORY_MODEL) || self.orders_coherent()) {
                self.mm_ordered = true;
                self.mm_wide = self.orders_widely(ins);
            }
            blk.body.push(ins.clone());
            if has_result(ins.op) {
                self.result_types.insert(w[1], w[0]);
                self.def_inst.insert(w[1], ins.clone());
            }
        }
        for (id, c) in &self.consts {
            self.result_types.insert(*id, c.ty);
        }
        self.resolve_id_decorations()?;
        Ok(())
    }

    /// Whether a module without the Vulkan memory model orders its coherent accesses (Vulkan 1.1: a variable or a member
    /// declared `Coherent` is seen by the other invocations, in the order the fences and atomics of the shader give).
    fn orders_coherent(&self) -> bool {
        self.env == SpirvEnv::Vulkan
            && (self.decos.values().any(|d| d.contains_key(&Decoration::Coherent))
                || self.member_decos.values().any(|m| m.values().any(|d| d.contains_key(&Decoration::Coherent))))
    }

    /// Whether the instruction asks for ordered memory accesses (Vulkan memory model: a fence, a NonPrivatePointer or
    /// Make*Available / Visible access, an atomic with acquire / release semantics).
    fn orders_memory(&self, ins: &Instruction) -> bool {
        let w = &ins.w;
        // The semantics operand is the id of a constant: Acquire 0x2, Release 0x4, AcquireRelease 0x8, SequentiallyConsistent
        // 0x10, MakeAvailable 0x2000, MakeVisible 0x4000.
        let sem = |i: usize| -> bool {
            let Some(c) = w.get(i).and_then(|id| self.consts.get(id)) else { return false };
            matches!(&c.v, CVal::S(ConstScalar::Num(n)) if (*n as u32) & 0x601e != 0)
        };
        match ins.op {
            Op::MemoryBarrier => true,
            // (A control barrier orders the memory of its workgroup by itself: only one with a wider memory scope says more.)
            Op::ControlBarrier => sem(2) && self.wide_scope(w[1]),
            Op::Load => w.get(3).is_some_and(|m| m & 0x38 != 0),
            Op::Store => w.get(2).is_some_and(|m| m & 0x38 != 0),
            Op::AtomicStore => sem(2),
            Op::AtomicLoad | Op::AtomicExchange | Op::AtomicIIncrement | Op::AtomicIDecrement | Op::AtomicIAdd | Op::AtomicISub | Op::AtomicSMin
            | Op::AtomicUMin | Op::AtomicSMax | Op::AtomicUMax | Op::AtomicAnd | Op::AtomicOr | Op::AtomicXor | Op::AtomicFMinEXT
            | Op::AtomicFMaxEXT | Op::AtomicFAddEXT => sem(4),
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => sem(4) || sem(5),
            _ => false,
        }
    }

    /// Whether the memory scope `id` (an id of a constant) reaches beyond the workgroup: CrossDevice 0, Device 1 or QueueFamily 5,
    /// or one only the run knows.
    fn wide_scope(&self, id: u32) -> bool {
        match self.consts.get(&id).map(|c| &c.v) {
            Some(CVal::S(ConstScalar::Num(n))) => matches!(*n as u32, 0 | 1 | 5),
            _ => true,
        }
    }

    /// Whether the ordering instruction (see `orders_memory`) orders the accesses of invocations of different workgroups: its
    /// memory scope is wider than the workgroup. The barrier of a compute shader only orders those of its own workgroup, and WGSL
    /// has no wider fence.
    fn orders_widely(&self, ins: &Instruction) -> bool {
        let w = &ins.w;
        // The scopes of MakePointerAvailable 0x8 and MakePointerVisible 0x10 follow the memory operands' mask (after the
        // alignment of Aligned 0x2).
        let access = |at: usize| -> bool {
            let Some(&m) = w.get(at) else { return false };
            let mut i = at + 1 + usize::from(m & 0x2 != 0);
            let mut wide = false;
            for bit in [0x8, 0x10] {
                if m & bit != 0 {
                    wide |= w.get(i).is_some_and(|&s| self.wide_scope(s));
                    i += 1;
                }
            }
            wide
        };
        match ins.op {
            Op::MemoryBarrier => self.wide_scope(w[0]),
            Op::ControlBarrier | Op::AtomicStore => self.wide_scope(w[1]),
            Op::Load => access(3),
            Op::Store => access(2),
            _ => w.get(3).is_some_and(|&s| self.wide_scope(s)),
        }
    }

    pub(crate) fn spec_override(&self, id: u32) -> Option<u64> {
        let sid = self.deco(id, Decoration::SpecId)?;
        // `if (!sid)` is false for an empty array; sid[0] is then undefined and the lookup misses.
        self.spec.get(sid.first()?).copied()
    }

    /// The bytes a specialization gives the array constant `id` (`None`: it keeps its own).
    pub(crate) fn spec_data_override(&self, id: u32) -> Option<&Vec<u8>> {
        let sid = self.deco(id, Decoration::SpecId)?;
        self.spec_data.get(sid.first()?)
    }

    /// The array of type `ty` that the little-endian `bytes` hold, element after element (a short run is padded with zeros).
    pub(crate) fn decode_constant_data(&self, ty: u32, bytes: &[u8]) -> R<CVal> {
        let Some(SType::Array { elem, len }) = self.types.get(&ty) else { return fail("constant data of a type that is not an array") };
        let (signed, width) = match self.types.get(elem) {
            Some(SType::Int { width, signed }) => (*signed, *width),
            Some(SType::Float { width }) => (false, *width),
            _ => return fail("constant data of an array of elements that are not numbers"),
        };
        let size = (width / 8).max(1) as usize;
        (0..(*len).max(0) as usize)
            .map(|i| {
                let mut raw = [0u8; 8];
                let from = (i * size).min(bytes.len());
                let to = ((i + 1) * size).min(bytes.len());
                raw[..to - from].copy_from_slice(&bytes[from..to]);
                let value = u64::from_le_bytes(raw);
                // (Narrow signed integers are held sign-extended in a word.)
                let low = if signed && width < 32 { (((value as u32) << (32 - width)) as i32 >> (32 - width)) as u32 } else { value as u32 };
                self.decode_scalar(*elem, &[low, (value >> 32) as u32])
            })
            .collect::<R<Vec<_>>>()
            .map(CVal::A)
    }

    pub(crate) fn decode_scalar(&self, ty: u32, bits: &[u32]) -> R<CVal> {
        let Some(t) = self.types.get(&ty) else { return fail(format!("unknown constant type {ty}")) };
        let bit = |i: usize| bits.get(i).copied().unwrap_or(0);
        match t {
            SType::Int { width, signed } => {
                // 64-bit integers (Int64, GL_ARB_gpu_shader_int64): exact bigints.
                if *width == 64 {
                    let v = ((bit(1) as u64) << 32) | bit(0) as u64;
                    return Ok(CVal::S(ConstScalar::Big(if *signed { v as i64 as i128 } else { v as i128 })));
                }
                // (The literal of a format narrower than a byte or a word holds its bits in the low ones.)
                if self.mx.contains_key(&ty) {
                    return Ok(CVal::num((bit(0) & ((1u32 << *width) - 1)) as f64));
                }
                Ok(CVal::num(wrap_int(bit(0) as f64, *width, *signed)))
            }
            SType::Float { width } => {
                if *width == 64 {
                    return Ok(CVal::num(f64::from_bits(((bit(1) as u64) << 32) | bit(0) as u64)));
                }
                match self.narrow_of(ty) {
                    Some((super::narrow::Narrow::Bf16, _, _)) => return Ok(CVal::num(bfloat16_to_float(bit(0)))),
                    Some((super::narrow::Narrow::E4m3, _, _)) => return Ok(CVal::num(e4m3_to_float(bit(0)))),
                    Some((super::narrow::Narrow::E5m2, _, _)) => return Ok(CVal::num(half_to_float((bit(0) & 0xff) << 8))),
                    _ => {}
                }
                if *width == 16 {
                    return Ok(CVal::num(half_to_float(bit(0) & 0xffff)));
                }
                Ok(CVal::num(f32::from_bits(bit(0)) as f64))
            }
            SType::Bool => Ok(CVal::S(ConstScalar::Bool(bits.first().map(|x| *x != 0).unwrap_or(true)))),
            _ => fail("unsupported scalar constant type"),
        }
    }

    pub(crate) fn const_val(&self, id: u32) -> R<CVal> {
        if let Some(c) = self.consts.get(&id) {
            return Ok(c.v.clone());
        }
        if let Some(u) = self.undefs.get(&id) {
            return self.zero_cval(*u);
        }
        fail(format!("id {id} is not a constant"))
    }

    pub(crate) fn const_int(&self, id: u32) -> R<f64> {
        match self.const_val(id)? {
            CVal::S(ConstScalar::Num(n)) => Ok(n),
            // (A 64-bit integer, as an access chain index with SPV_EXT_shader_64bit_indexing.)
            CVal::S(ConstScalar::Big(n)) => Ok(n as f64),
            _ => fail("expected an integer constant"),
        }
    }

    /// The plain composite instruction of a replicated one (OpConstantCompositeReplicateEXT and its two kin).
    fn expand_replicate(&self, ins: &Instruction) -> R<Instruction> {
        let w = &ins.w;
        let n = match self.types.get(&w[0]) {
            Some(SType::Vector { n, .. } | SType::Matrix { n, .. } | SType::Array { len: n, .. }) => (*n).max(0) as usize,
            Some(SType::Struct { members }) => members.len(),
            Some(SType::CoopMat { rows, cols, .. }) => (rows * cols) as usize,
            _ => return fail("a replicated composite of a type that is not a composite"),
        };
        let op = match ins.op {
            Op::ConstantCompositeReplicateEXT => Op::ConstantComposite,
            Op::SpecConstantCompositeReplicateEXT => Op::SpecConstantComposite,
            _ => Op::CompositeConstruct,
        };
        let mut words = vec![w[0], w[1]];
        words.extend(std::iter::repeat_n(w[2], n));
        Ok(Instruction { op, w: words.into() })
    }

    pub(crate) fn zero_cval(&self, ty: u32) -> R<CVal> {
        self.enter()?;
        let r = self.zero_cval_inner(ty);
        self.leave();
        r
    }

    fn zero_cval_inner(&self, ty: u32) -> R<CVal> {
        let Some(t) = self.types.get(&ty) else { return Err(js_undefined("k")) };
        match t {
            SType::Bool => Ok(CVal::S(ConstScalar::Bool(false))),
            SType::Int { .. } | SType::Float { .. } => Ok(CVal::num(0.0)),
            SType::Vector { comp, n } => (0..(*n).max(0)).map(|_| self.zero_cval(*comp)).collect::<R<Vec<_>>>().map(CVal::A),
            SType::Matrix { col, n } => (0..(*n).max(0)).map(|_| self.zero_cval(*col)).collect::<R<Vec<_>>>().map(CVal::A),
            SType::Array { elem, len } => (0..(*len).max(0)).map(|_| self.zero_cval(*elem)).collect::<R<Vec<_>>>().map(CVal::A),
            SType::Struct { members } => members.iter().map(|m| self.zero_cval(*m)).collect::<R<Vec<_>>>().map(CVal::A),
            SType::CoopMat { elem, rows, cols, .. } => (0..rows * cols).map(|_| self.zero_cval(*elem)).collect::<R<Vec<_>>>().map(CVal::A),
            // The null pointer (a variable pointer: see `varptr.rs`).
            SType::Pointer { .. } => Ok(CVal::num(0.0)),
            _ => fail("unsupported null constant type"),
        }
    }

    pub(crate) fn fold_spec_op(&self, ty: u32, opc: u32, ops: &[u32]) -> R<CVal> {
        let rk = self.scalar_kind_of(ty);
        let a = |i: usize| -> R<CVal> { self.const_val(ops.get(i).copied().unwrap_or(0)) };
        // (An operand of 8 or 16 bits is read from its own width, whatever the signedness of its type: the shifts, the divisions
        // and the comparisons see the bits it has. A result of that width wraps to it.)
        let obits = ops.first().and_then(|o| self.consts.get(o)).and_then(|c| self.narrow_bits(c.ty));
        let sx = |x: &ConstScalar| obits.map_or_else(|| sx(x), |b| wrap_int(ux(x), b, true));
        let ux = |x: &ConstScalar| obits.map_or_else(|| ux(x), |b| wrap_int(ux(x), b, false));
        let narrow = match self.narrow_of(ty) {
            Some((super::narrow::Narrow::Int { bits, signed }, _, _)) => Some((bits, signed)),
            _ => None,
        };
        let n = |x: f64| match narrow {
            Some((bits, signed)) => ConstScalar::Num(wrap_int(x, bits, signed)),
            None => norm(x, rk),
        };
        macro_rules! un {
            ($f:expr) => {{
                let v = a(0)?;
                Ok(zip(&|xs: &[ConstScalar]| $f(&xs[0]), &[v]))
            }};
        }
        macro_rules! bin {
            ($f:expr) => {{
                let (v0, v1) = (a(0)?, a(1)?);
                Ok(zip(&|xs: &[ConstScalar]| $f(&xs[0], &xs[1]), &[v0, v1]))
            }};
        }
        match opc {
            // (A narrow operand is extended from its own width: the 32-bit view of a signed 16-bit value is sign-extended already.)
            Op::SConvert => {
                let bits = ops.first().and_then(|o| self.consts.get(o)).and_then(|c| self.narrow_bits(c.ty));
                un!(|x: &ConstScalar| n(match bits {
                    Some(b) => ((sx(x) as i32) << (32 - b) >> (32 - b)) as f64,
                    None => sx(x),
                }))
            }
            Op::UConvert => {
                let bits = ops.first().and_then(|o| self.consts.get(o)).and_then(|c| self.narrow_bits(c.ty));
                un!(|x: &ConstScalar| n(match bits {
                    Some(b) => ((ux(x) as u32) & ((1u32 << b) - 1)) as f64,
                    None => ux(x),
                }))
            }
            // To a half float from a double in one rounding (rounding to a single first can round again to a different half).
            Op::FConvert if matches!(self.narrow_of(ty), Some((super::narrow::Narrow::F16, _, _))) => {
                un!(|x: &ConstScalar| ConstScalar::Num(crate::consteval::to_half(scalar_num(x))))
            }
            Op::FConvert => un!(|x: &ConstScalar| n(scalar_num(x))),
            Op::QuantizeToF16 => un!(|x: &ConstScalar| ConstScalar::Num(quantize_f16(scalar_num(x)))),
            Op::SNegate => un!(|x: &ConstScalar| n(-sx(x))),
            Op::Not => un!(|x: &ConstScalar| n(!(sx(x) as i32) as f64)),
            Op::IAdd => bin!(|x: &ConstScalar, y: &ConstScalar| n(sx(x) + sx(y))),
            Op::ISub => bin!(|x: &ConstScalar, y: &ConstScalar| n(sx(x) - sx(y))),
            Op::IMul => bin!(|x: &ConstScalar, y: &ConstScalar| n((sx(x) as i32).wrapping_mul(sx(y) as i32) as f64)),
            Op::UDiv => bin!(|x: &ConstScalar, y: &ConstScalar| n(if ux(y) != 0.0 { (ux(x) / ux(y)).floor() } else { ux(x) })),
            Op::SDiv => bin!(|x: &ConstScalar, y: &ConstScalar| n(if sx(y) != 0.0 { (sx(x) / sx(y)).trunc() } else { sx(x) })),
            Op::UMod => bin!(|x: &ConstScalar, y: &ConstScalar| n(if ux(y) != 0.0 { ux(x) % ux(y) } else { 0.0 })),
            Op::SRem => bin!(|x: &ConstScalar, y: &ConstScalar| n(if sx(y) != 0.0 { sx(x) % sx(y) } else { 0.0 })),
            Op::SMod => bin!(|x: &ConstScalar, y: &ConstScalar| {
                if sx(y) == 0.0 {
                    return n(0.0);
                }
                let mut r = sx(x) % sx(y);
                if r != 0.0 && (r < 0.0) != (sx(y) < 0.0) {
                    r += sx(y);
                }
                n(r)
            }),
            Op::ShiftRightLogical => bin!(|x: &ConstScalar, y: &ConstScalar| n((ux(x) as u32 >> (ux(y) as u32 & 31)) as f64)),
            Op::ShiftRightArithmetic => bin!(|x: &ConstScalar, y: &ConstScalar| n(((sx(x) as i32) >> (ux(y) as u32 & 31)) as f64)),
            Op::ShiftLeftLogical => bin!(|x: &ConstScalar, y: &ConstScalar| n(((sx(x) as i32) << (ux(y) as u32 & 31)) as f64)),
            Op::BitwiseOr => bin!(|x: &ConstScalar, y: &ConstScalar| n(((sx(x) as i32) | (sx(y) as i32)) as f64)),
            Op::BitwiseXor => bin!(|x: &ConstScalar, y: &ConstScalar| n(((sx(x) as i32) ^ (sx(y) as i32)) as f64)),
            Op::BitwiseAnd => bin!(|x: &ConstScalar, y: &ConstScalar| n(((sx(x) as i32) & (sx(y) as i32)) as f64)),
            Op::LogicalOr => bin!(|x: &ConstScalar, y: &ConstScalar| b(truthy(x) || truthy(y))),
            Op::LogicalAnd => bin!(|x: &ConstScalar, y: &ConstScalar| b(truthy(x) && truthy(y))),
            Op::LogicalNot => un!(|x: &ConstScalar| b(!truthy(x))),
            Op::LogicalEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(truthy(x) == truthy(y))),
            Op::LogicalNotEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(truthy(x) != truthy(y))),
            Op::Select => {
                let (c, x, y) = (a(0)?, a(1)?, a(2)?);
                Ok(zip(&|xs: &[ConstScalar]| if truthy(&xs[0]) { xs[1].clone() } else { xs[2].clone() }, &[c, x, y]))
            }
            Op::IEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(ux(x) == ux(y))),
            Op::INotEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(ux(x) != ux(y))),
            Op::ULessThan => bin!(|x: &ConstScalar, y: &ConstScalar| b(ux(x) < ux(y))),
            Op::SLessThan => bin!(|x: &ConstScalar, y: &ConstScalar| b(sx(x) < sx(y))),
            Op::UGreaterThan => bin!(|x: &ConstScalar, y: &ConstScalar| b(ux(x) > ux(y))),
            Op::SGreaterThan => bin!(|x: &ConstScalar, y: &ConstScalar| b(sx(x) > sx(y))),
            Op::ULessThanEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(ux(x) <= ux(y))),
            Op::SLessThanEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(sx(x) <= sx(y))),
            Op::UGreaterThanEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(ux(x) >= ux(y))),
            Op::SGreaterThanEqual => bin!(|x: &ConstScalar, y: &ConstScalar| b(sx(x) >= sx(y))),
            Op::FAdd => bin!(|x: &ConstScalar, y: &ConstScalar| n(scalar_num(x) + scalar_num(y))),
            Op::FSub => bin!(|x: &ConstScalar, y: &ConstScalar| n(scalar_num(x) - scalar_num(y))),
            Op::FMul => bin!(|x: &ConstScalar, y: &ConstScalar| n(scalar_num(x) * scalar_num(y))),
            Op::FDiv => bin!(|x: &ConstScalar, y: &ConstScalar| n(scalar_num(x) / scalar_num(y))),
            Op::FNegate => un!(|x: &ConstScalar| n(-scalar_num(x))),
            Op::VectorShuffle => {
                let v1 = match a(0)? {
                    CVal::A(v) => v,
                    _ => Vec::new(),
                };
                let v2 = match a(1)? {
                    CVal::A(v) => v,
                    _ => Vec::new(),
                };
                Ok(CVal::A(
                    ops.iter()
                        .skip(2)
                        .map(|c| {
                            let c = *c as usize;
                            if c < v1.len() {
                                v1[c].clone()
                            } else {
                                v2.get(c - v1.len()).cloned().unwrap_or(CVal::num(0.0))
                            }
                        })
                        .collect(),
                ))
            }
            Op::CompositeExtract => {
                let mut v = a(0)?;
                for i in ops.iter().skip(1) {
                    v = match v {
                        CVal::A(items) => match items.get(*i as usize) {
                            Some(x) => x.clone(),
                            None => return Err(js_undefined("0")),
                        },
                        _ => return Err(js_undefined(&i.to_string())),
                    };
                }
                Ok(v)
            }
            Op::CompositeInsert => {
                let obj = a(0)?;
                let mut comp = a(1)?;
                let idx: Vec<u32> = ops.iter().skip(2).copied().collect();
                fn set(p: &mut CVal, idx: &[u32], obj: CVal) -> R<()> {
                    let CVal::A(items) = p else { return Err(js_undefined("0")) };
                    let i = idx[0] as usize;
                    if idx.len() == 1 {
                        if i < items.len() {
                            items[i] = obj;
                        } else if i < 1 << 20 {
                            items.resize(i + 1, CVal::num(f64::NAN));
                            items[i] = obj;
                        }
                        return Ok(());
                    }
                    match items.get_mut(i) {
                        Some(x) => set(x, &idx[1..], obj),
                        None => Err(js_undefined("0")),
                    }
                }
                if idx.is_empty() {
                    return Err(js_undefined("NaN"));
                }
                set(&mut comp, &idx, obj)?;
                Ok(comp)
            }
            // (`length()` of a cooperative matrix type, a specialization constant to glslang: the components every invocation holds.)
            Op::CooperativeMatrixLengthNV | Op::CooperativeMatrixLengthKHR => match self.types.get(&ops.first().copied().unwrap_or(0)) {
                Some(SType::CoopMat { rows, cols, .. }) => Ok(CVal::num((rows * cols) as f64)),
                _ => fail("the length of a type that is not a cooperative matrix"),
            },
            _ => fail(format!("unsupported OpSpecConstantOp opcode {opc}")),
        }
    }
}
