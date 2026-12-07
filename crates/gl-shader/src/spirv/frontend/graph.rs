//! Graphs (SPV_ARM_graph with the TOSA extended instruction set `TOSA.001000.1`, `VK_ARM_data_graph`). A graph module has no functions:
//! its `OpGraphARM` is a list of `OpGraphInputARM`, `OpGraphConstantARM` and `OpExtInst` instructions of the TOSA set, each of which
//! makes a tensor, and `OpGraphSetOutputARM`s; `OpGraphEntryPointARM` names the graph and lists the tensor variables (descriptors) of
//! its inputs, then of its outputs.
//!
//! [`parse_graph`] reads the module (with the module's specialization constants given a value) into the plain data of [`GraphModule`]:
//! the interface variables, the graph constants (the tensors the pipeline's `pConstants` give, by their ids), the constants the nodes
//! use as attributes or as operands (a constant tensor is a composite of scalar constants, a replicated composite included), and the
//! nodes in the order of the module. It runs nothing: the embedder interprets the nodes.
use std::collections::HashMap;

use crate::error::CompileError;
use crate::spirv::spirv::{parse_spirv, read_string, spirv_error, Decoration, Instruction, Op};

type R<T> = Result<T, CompileError>;

/// The element type of a tensor of a graph. TOSA's `i48` is a 64-bit integer in SPIR-V.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum GraphElem {
    Bool,
    I8,
    I16,
    I32,
    I64,
    F16,
    Bf16,
    F32,
    F64,
    Fp8E4M3,
    Fp8E5M2,
}

impl GraphElem {
    /// The width in bits of the stored element (a `Bool` is a byte).
    pub fn bits(self) -> u32 {
        match self {
            GraphElem::Bool | GraphElem::I8 | GraphElem::Fp8E4M3 | GraphElem::Fp8E5M2 => 8,
            GraphElem::I16 | GraphElem::F16 | GraphElem::Bf16 => 16,
            GraphElem::I32 | GraphElem::F32 => 32,
            GraphElem::I64 | GraphElem::F64 => 64,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, GraphElem::F16 | GraphElem::Bf16 | GraphElem::F32 | GraphElem::F64 | GraphElem::Fp8E4M3 | GraphElem::Fp8E5M2)
    }
}

/// The element type and the sizes of a tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphTensorType {
    pub elem: GraphElem,
    pub shape: Vec<usize>,
}

impl GraphTensorType {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Where the tensor of a value comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphSource {
    /// `OpGraphInputARM`: the graph input of this index (the `n`th interface variable of the inputs).
    Input(u32),
    /// `OpGraphConstantARM`: the tensor that the constant of this id (`VkDataGraphPipelineConstantARM::id`) gives.
    Constant(u32),
    /// The result of a node (the index in [`GraphModule::nodes`]).
    Node(usize),
}

#[derive(Clone, Debug)]
pub struct GraphValue {
    pub ty: GraphTensorType,
    pub source: GraphSource,
}

/// An operand of a node: a tensor of the graph, or a constant of the module (an attribute, or a constant tensor such as a zero point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphOperand {
    Value(usize),
    Const(usize),
}

/// A constant of the module: a scalar (`shape` is `None`), or a tensor. `bits` holds each element as the module writes it (the low
/// `elem.bits()` bits; an integer is not sign-extended).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphConst {
    pub elem: GraphElem,
    pub shape: Option<Vec<usize>>,
    pub bits: Vec<u64>,
}

/// A node: the instruction `op` of the TOSA set with its operands in the order of the set (the attributes first), and the value it makes.
#[derive(Clone, Debug)]
pub struct GraphNode {
    pub op: u32,
    pub value: usize,
    pub operands: Vec<GraphOperand>,
}

/// A tensor variable of the entry point: a descriptor.
#[derive(Clone, Debug)]
pub struct GraphInterface {
    pub name: String,
    pub set: u32,
    pub binding: u32,
    pub ty: GraphTensorType,
}

#[derive(Clone, Debug)]
pub struct GraphModule {
    pub name: String,
    pub inputs: Vec<GraphInterface>,
    pub outputs: Vec<GraphInterface>,
    pub values: Vec<GraphValue>,
    pub consts: Vec<GraphConst>,
    pub nodes: Vec<GraphNode>,
    /// The value that each output (by `OpGraphSetOutputARM`'s index) is.
    pub output_values: Vec<usize>,
}

/// The extended instruction set the graphs use, as `OpExtInstImport` names it.
pub const TOSA_SET: &str = "TOSA.001000.1";

const CAP_GRAPH: u32 = 4191;

#[derive(Clone, Debug)]
enum Ty {
    Bool,
    Int(u32),
    Float(u32, Option<u32>),
    /// The id of the length.
    Array(u32),
    Tensor { elem: u32, shape: Option<u32> },
    Pointer(u32),
    Graph { inputs: usize, tys: Vec<u32> },
    Other,
}

struct Builder {
    types: HashMap<u32, Ty>,
    /// The constants (and specialization constants, with their value): the type and the elements, flattened.
    consts: HashMap<u32, (u32, Vec<u64>)>,
    spec_ids: HashMap<u32, u32>,
    bindings: HashMap<u32, u32>,
    sets: HashMap<u32, u32>,
    names: HashMap<u32, String>,
    vars: HashMap<u32, u32>,
    sets_imported: HashMap<u32, String>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn sext(v: u64, bits: u32) -> i64 {
    if bits >= 64 {
        v as i64
    } else {
        let s = 64 - bits;
        ((v << s) as i64) >> s
    }
}

impl Builder {
    fn ty(&self, id: u32) -> R<&Ty> {
        self.types.get(&id).ok_or_else(|| spirv_error(format!("type %{id} is not defined")))
    }

    fn int_width(&self, ty: u32) -> u32 {
        match self.types.get(&ty) {
            Some(Ty::Int(w)) => *w,
            Some(Ty::Bool) => 1,
            _ => 32,
        }
    }

    fn scalar_elem(&self, ty: u32) -> R<GraphElem> {
        Ok(match self.ty(ty)? {
            Ty::Bool => GraphElem::Bool,
            Ty::Int(8) => GraphElem::I8,
            Ty::Int(16) => GraphElem::I16,
            Ty::Int(32) => GraphElem::I32,
            Ty::Int(64) => GraphElem::I64,
            Ty::Float(16, None) => GraphElem::F16,
            Ty::Float(16, Some(0)) => GraphElem::Bf16,
            Ty::Float(32, _) => GraphElem::F32,
            Ty::Float(64, _) => GraphElem::F64,
            Ty::Float(8, Some(4214)) => GraphElem::Fp8E4M3,
            Ty::Float(8, Some(4215)) => GraphElem::Fp8E5M2,
            other => return Err(spirv_error(format!("a graph has no element type {other:?}"))),
        })
    }

    /// The elements of an array or tensor type (the product of the shape).
    fn element_count(&self, ty: u32) -> R<usize> {
        match self.ty(ty)? {
            Ty::Array(len) => Ok(self.scalar_const(*len)? as usize),
            Ty::Tensor { .. } => Ok(self.tensor_type(ty)?.elements()),
            _ => Ok(1),
        }
    }

    fn scalar_const(&self, id: u32) -> R<u64> {
        match self.consts.get(&id) {
            Some((_, v)) if !v.is_empty() => Ok(v[0]),
            _ => Err(spirv_error(format!("%{id} is not a constant"))),
        }
    }

    fn tensor_type(&self, ty: u32) -> R<GraphTensorType> {
        let Ty::Tensor { elem, shape } = self.ty(ty)? else { return Err(spirv_error(format!("type %{ty} is not a tensor"))) };
        let Some(shape) = shape else { return Err(spirv_error("a tensor of a graph has a shape")) };
        let dims = self.consts.get(shape).ok_or_else(|| spirv_error("the shape of a tensor is a constant"))?;
        let shape = dims.1.iter().map(|&d| sext(d, 32).max(0) as usize).collect();
        Ok(GraphTensorType { elem: self.scalar_elem(*elem)?, shape })
    }

    /// The elements of the constituents of a composite, flattened.
    fn flatten(&self, parts: &[u32]) -> R<Vec<u64>> {
        let mut out = Vec::new();
        for p in parts {
            let (_, v) = self.consts.get(p).ok_or_else(|| spirv_error(format!("constituent %{p} is not a constant")))?;
            out.extend_from_slice(v);
        }
        Ok(out)
    }

    /// `OpSpecConstantOp`: the integer and logical operations on scalars.
    fn spec_op(&self, ty: u32, op: u32, args: &[u32]) -> R<u64> {
        let width = self.int_width(ty);
        let get = |i: usize| -> R<(u64, u32)> {
            let id = *args.get(i).ok_or_else(|| spirv_error("OpSpecConstantOp is missing an operand"))?;
            let (t, v) = self.consts.get(&id).ok_or_else(|| spirv_error(format!("%{id} is not a constant")))?;
            Ok((v.first().copied().unwrap_or(0), self.int_width(*t)))
        };
        let (a, aw) = get(0)?;
        let b = get(1).ok();
        let (sa, ua) = (sext(a, aw), a & mask(aw));
        let bv = |f: &dyn Fn(u64, u32, i64) -> u64| -> R<u64> {
            let (bb, bw) = b.ok_or_else(|| spirv_error("OpSpecConstantOp is missing an operand"))?;
            Ok(f(bb & mask(bw), bw, sext(bb, bw)))
        };
        let cmp = |x: bool| x as u64;
        let r = match op {
            // OpSConvert, OpUConvert
            114 => sa as u64,
            113 => ua,
            // OpSNegate
            126 => (sa as u64).wrapping_neg(),
            // OpIAdd, OpISub, OpIMul
            128 => bv(&|ub, _, _| ua.wrapping_add(ub))?,
            130 => bv(&|ub, _, _| ua.wrapping_sub(ub))?,
            132 => bv(&|ub, _, _| ua.wrapping_mul(ub))?,
            // OpUDiv, OpSDiv, OpUMod, OpSRem, OpSMod
            134 => bv(&|ub, _, _| if ub == 0 { 0 } else { ua / ub })?,
            135 => bv(&|_, _, sb| if sb == 0 { 0 } else { sa.wrapping_div(sb) as u64 })?,
            137 => bv(&|ub, _, _| if ub == 0 { 0 } else { ua % ub })?,
            138 => bv(&|_, _, sb| if sb == 0 { 0 } else { sa.wrapping_rem(sb) as u64 })?,
            139 => bv(&|_, _, sb| if sb == 0 { 0 } else { sa.wrapping_rem(sb).wrapping_add(sb).wrapping_rem(sb) as u64 })?,
            // OpLogicalEqual .. OpLogicalNot
            164 => bv(&|ub, _, _| cmp((ua != 0) == (ub != 0)))?,
            165 => bv(&|ub, _, _| cmp((ua != 0) != (ub != 0)))?,
            166 => bv(&|ub, _, _| cmp(ua != 0 || ub != 0))?,
            167 => bv(&|ub, _, _| cmp(ua != 0 && ub != 0))?,
            168 => cmp(ua == 0),
            // OpSelect
            169 => {
                let (t, _) = get(1)?;
                let (f, _) = get(2)?;
                if ua != 0 {
                    t
                } else {
                    f
                }
            }
            // The comparisons
            170 => bv(&|ub, _, _| cmp(ua == ub))?,
            171 => bv(&|ub, _, _| cmp(ua != ub))?,
            172 => bv(&|ub, _, _| cmp(ua > ub))?,
            173 => bv(&|_, _, sb| cmp(sa > sb))?,
            174 => bv(&|ub, _, _| cmp(ua >= ub))?,
            175 => bv(&|_, _, sb| cmp(sa >= sb))?,
            176 => bv(&|ub, _, _| cmp(ua < ub))?,
            177 => bv(&|_, _, sb| cmp(sa < sb))?,
            178 => bv(&|ub, _, _| cmp(ua <= ub))?,
            179 => bv(&|_, _, sb| cmp(sa <= sb))?,
            // Shifts and bitwise operations
            194 => bv(&|ub, _, _| if ub >= 64 { 0 } else { ua >> ub })?,
            195 => bv(&|ub, _, _| (sa >> ub.min(63)) as u64)?,
            196 => bv(&|ub, _, _| if ub >= 64 { 0 } else { ua << ub })?,
            197 => bv(&|ub, _, _| ua | ub)?,
            198 => bv(&|ub, _, _| ua ^ ub)?,
            199 => bv(&|ub, _, _| ua & ub)?,
            200 => !ua,
            _ => return Err(spirv_error(format!("OpSpecConstantOp {op} is not supported in a graph module"))),
        };
        Ok(r & mask(width.max(1)))
    }
}

/// Parses the graph module `words` (its entry point `entry`, or the first one when `entry` is `None`). `spec(id)` is the value that the
/// pipeline's specialization data gives the constant of this `SpecId` (a `VkBool32` or a number of up to 8 bytes, little endian), or `None`
/// for the default the module states.
pub fn parse_graph(words: &[u32], entry: Option<&str>, spec: &dyn Fn(u32) -> Option<u64>) -> R<GraphModule> {
    let module = parse_spirv(words)?;
    let mut b = Builder {
        types: HashMap::new(),
        consts: HashMap::new(),
        spec_ids: HashMap::new(),
        bindings: HashMap::new(),
        sets: HashMap::new(),
        names: HashMap::new(),
        vars: HashMap::new(),
        sets_imported: HashMap::new(),
    };
    let mut has_graph_cap = false;
    // (graph type id of OpGraphARM, ops in between) by graph id.
    let mut graphs: HashMap<u32, (u32, Vec<Instruction>)> = HashMap::new();
    let mut open: Option<u32> = None;
    let mut entries: Vec<(u32, String, Vec<u32>)> = Vec::new();
    // The `OpGraphConstantARM`s outside the graph (the type, the result and the constant's id): the graphs of a module may use them.
    let mut module_constants: Vec<(u32, u32, u32)> = Vec::new();
    for ins in &module.instructions {
        let w = &ins.w;
        if let Some(g) = open {
            if ins.op == Op::GraphEndARM {
                open = None;
            } else if let Some(graph) = graphs.get_mut(&g) {
                graph.1.push(ins.clone());
            }
            continue;
        }
        match ins.op {
            Op::Capability => {
                has_graph_cap |= w[0] == CAP_GRAPH;
            }
            Op::Name => {
                b.names.insert(w[0], read_string(w, 1).0);
            }
            Op::ExtInstImport => {
                b.sets_imported.insert(w[0], read_string(w, 1).0);
            }
            Op::Decorate => match w[1] {
                Decoration::SpecId => {
                    b.spec_ids.insert(w[0], w[2]);
                }
                Decoration::Binding => {
                    b.bindings.insert(w[0], w[2]);
                }
                Decoration::DescriptorSet => {
                    b.sets.insert(w[0], w[2]);
                }
                _ => {}
            },
            Op::TypeBool => {
                b.types.insert(w[0], Ty::Bool);
            }
            Op::TypeInt => {
                b.types.insert(w[0], Ty::Int(w[1]));
            }
            Op::TypeFloat => {
                b.types.insert(w[0], Ty::Float(w[1], w.get(2).copied()));
            }
            Op::TypeArray => {
                b.types.insert(w[0], Ty::Array(w[2]));
            }
            Op::TypePointer => {
                b.types.insert(w[0], Ty::Pointer(w[2]));
            }
            Op::TypeTensorARM => {
                b.types.insert(w[0], Ty::Tensor { elem: w[1], shape: w.get(3).copied() });
            }
            Op::TypeGraphARM => {
                b.types.insert(w[0], Ty::Graph { inputs: w[1] as usize, tys: w.sub(2).to_vec() });
            }
            Op::TypeVoid | Op::TypeVector | Op::TypeStruct => {
                b.types.insert(w[0], Ty::Other);
            }
            Op::Variable => {
                b.vars.insert(w[1], w[0]);
            }
            Op::ConstantTrue => {
                b.consts.insert(w[1], (w[0], vec![1]));
            }
            Op::ConstantFalse => {
                b.consts.insert(w[1], (w[0], vec![0]));
            }
            Op::SpecConstantTrue | Op::SpecConstantFalse => {
                let default = (ins.op == Op::SpecConstantTrue) as u64;
                let v = b.spec_ids.get(&w[1]).and_then(|id| spec(*id)).map_or(default, |v| (v & 0xffff_ffff != 0) as u64);
                b.consts.insert(w[1], (w[0], vec![v]));
            }
            Op::Constant | Op::SpecConstant => {
                let width = b.int_width(w[0]).max(match b.types.get(&w[0]) {
                    Some(Ty::Float(f, _)) => *f,
                    _ => 0,
                });
                let lit = w.sub(2);
                let mut v = lit.first().copied().unwrap_or(0) as u64;
                if width > 32 {
                    v |= (lit.get(1).copied().unwrap_or(0) as u64) << 32;
                }
                if ins.op == Op::SpecConstant {
                    if let Some(s) = b.spec_ids.get(&w[1]).and_then(|id| spec(*id)) {
                        v = s;
                    }
                }
                b.consts.insert(w[1], (w[0], vec![v & mask(width.max(1))]));
            }
            Op::ConstantNull => {
                let n = b.element_count(w[0])?;
                b.consts.insert(w[1], (w[0], vec![0; n]));
            }
            Op::ConstantComposite | Op::SpecConstantComposite => {
                let v = b.flatten(w.sub(2))?;
                b.consts.insert(w[1], (w[0], v));
            }
            // SPV_EXT_replicated_composites: one constituent, repeated.
            Op::ConstantCompositeReplicateEXT | Op::SpecConstantCompositeReplicateEXT => {
                let one = b.flatten(&[w[2]])?;
                let n = b.element_count(w[0])?;
                let mut v = Vec::with_capacity(n * one.len().max(1));
                for _ in 0..n {
                    v.extend_from_slice(&one);
                }
                b.consts.insert(w[1], (w[0], v));
            }
            Op::SpecConstantOp => {
                let v = b.spec_op(w[0], w[2], w.sub(3))?;
                b.consts.insert(w[1], (w[0], vec![v]));
            }
            Op::GraphConstantARM => module_constants.push((w[0], w[1], w[2])),
            Op::GraphEntryPointARM => {
                let (name, next) = read_string(w, 1);
                entries.push((w[0], name, w.sub(next).to_vec()));
            }
            Op::GraphARM => {
                graphs.insert(w[1], (w[0], Vec::new()));
                open = Some(w[1]);
            }
            _ => {}
        }
    }
    if !has_graph_cap {
        return Err(spirv_error("the module has no GraphARM capability"));
    }
    let Some((graph_id, name, iface)) = entries.iter().find(|e| entry.is_none_or(|n| n == e.1)).cloned() else {
        return Err(spirv_error(format!("the module has no graph entry point {}", entry.unwrap_or(""))));
    };
    let (graph_ty, body) = graphs.remove(&graph_id).ok_or_else(|| spirv_error("the entry point names a graph the module does not define"))?;
    let Ty::Graph { inputs: n_in, tys } = b.ty(graph_ty)?.clone() else { return Err(spirv_error("OpGraphARM needs an OpTypeGraphARM")) };

    // The interface variables: the inputs, then the outputs.
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (i, var) in iface.iter().enumerate() {
        let ptr = *b.vars.get(var).ok_or_else(|| spirv_error("an interface variable of a graph is a variable"))?;
        let Ty::Pointer(pointee) = b.ty(ptr)?.clone() else { return Err(spirv_error("an interface variable of a graph is a pointer")) };
        let ty = b.tensor_type(pointee)?;
        let item = GraphInterface {
            name: b.names.get(var).cloned().unwrap_or_default(),
            set: b.sets.get(var).copied().unwrap_or(0),
            binding: b.bindings.get(var).copied().unwrap_or(0),
            ty,
        };
        if i < n_in {
            inputs.push(item);
        } else {
            outputs.push(item);
        }
    }
    let _ = tys;

    let mut values: Vec<GraphValue> = Vec::new();
    let mut by_id: HashMap<u32, usize> = HashMap::new();
    let mut const_index: HashMap<u32, usize> = HashMap::new();
    let mut consts: Vec<GraphConst> = Vec::new();
    let mut nodes: Vec<GraphNode> = Vec::new();
    let mut output_values: Vec<usize> = Vec::new();
    for &(ty, id, constant) in &module_constants {
        by_id.insert(id, values.len());
        values.push(GraphValue { ty: b.tensor_type(ty)?, source: GraphSource::Constant(constant) });
    }
    for ins in &body {
        let w = &ins.w;
        match ins.op {
            Op::GraphInputARM => {
                let idx = b.scalar_const(w[2])? as u32;
                by_id.insert(w[1], values.len());
                values.push(GraphValue { ty: b.tensor_type(w[0])?, source: GraphSource::Input(idx) });
            }
            Op::GraphConstantARM => {
                by_id.insert(w[1], values.len());
                values.push(GraphValue { ty: b.tensor_type(w[0])?, source: GraphSource::Constant(w[2]) });
            }
            Op::ExtInst => {
                match b.sets_imported.get(&w[2]) {
                    Some(s) if s.starts_with("TOSA.001000") => {}
                    other => return Err(spirv_error(format!("the graph uses the instruction set {other:?}, which is not {TOSA_SET}"))),
                }
                let mut operands = Vec::new();
                for &id in w.sub(4) {
                    if let Some(&v) = by_id.get(&id) {
                        operands.push(GraphOperand::Value(v));
                    } else if let Some((ty, bits)) = b.consts.get(&id) {
                        let idx = match const_index.get(&id) {
                            Some(&i) => i,
                            None => {
                                let (elem, shape) = match b.ty(*ty)? {
                                    Ty::Tensor { .. } => {
                                        let t = b.tensor_type(*ty)?;
                                        (t.elem, Some(t.shape))
                                    }
                                    _ => (b.scalar_elem(*ty)?, None),
                                };
                                consts.push(GraphConst { elem, shape, bits: bits.clone() });
                                const_index.insert(id, consts.len() - 1);
                                consts.len() - 1
                            }
                        };
                        operands.push(GraphOperand::Const(idx));
                    } else {
                        return Err(spirv_error(format!("the operand %{id} of a graph instruction is neither a tensor nor a constant")));
                    }
                }
                let value = values.len();
                by_id.insert(w[1], value);
                values.push(GraphValue { ty: b.tensor_type(w[0])?, source: GraphSource::Node(nodes.len()) });
                nodes.push(GraphNode { op: w[3], value, operands });
            }
            Op::GraphSetOutputARM => {
                let idx = b.scalar_const(w[1])? as usize;
                let v = *by_id.get(&w[0]).ok_or_else(|| spirv_error("OpGraphSetOutputARM of a value the graph does not have"))?;
                if output_values.len() <= idx {
                    output_values.resize(idx + 1, usize::MAX);
                }
                output_values[idx] = v;
            }
            _ => {}
        }
    }
    if output_values.iter().any(|&v| v == usize::MAX) || output_values.len() != outputs.len() {
        return Err(spirv_error("every output of a graph is set once"));
    }
    Ok(GraphModule { name, inputs, outputs, values, consts, nodes, output_values })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words of one instruction.
    fn ins(op: u32, ops: &[u32]) -> Vec<u32> {
        let mut v = vec![((ops.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(ops);
        v
    }

    fn string(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// A graph of two inputs of 2x2 `i32` elements: `ADD` (op 14) of them, then `CLAMP` (op 10) of the sum with a specialization constant
    /// (`SpecId` 7, default `spec_default`) as the lowest value.
    fn module(spec_default: u32) -> Vec<u32> {
        let (tosa, i32t, c2, shape_t, shape, tt, ptr, vin0, vin1, vout, gt, g) = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        let (in0, in1, add, idx0, idx1, k, nan, clamp) = (13, 14, 15, 16, 17, 18, 19, 20);
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 40, 0];
        m.extend(ins(Op::Capability, &[CAP_GRAPH]));
        let mut imp = vec![tosa];
        imp.extend(string(TOSA_SET));
        m.extend(ins(Op::ExtInstImport, &imp));
        let mut ep = vec![g];
        ep.extend(string("main"));
        ep.extend([vin0, vin1, vout]);
        m.extend(ins(Op::GraphEntryPointARM, &ep));
        m.extend(ins(Op::Decorate, &[vin0, Decoration::Binding, 0]));
        m.extend(ins(Op::Decorate, &[vin0, Decoration::DescriptorSet, 0]));
        m.extend(ins(Op::Decorate, &[vin1, Decoration::Binding, 1]));
        m.extend(ins(Op::Decorate, &[vin1, Decoration::DescriptorSet, 0]));
        m.extend(ins(Op::Decorate, &[vout, Decoration::Binding, 2]));
        m.extend(ins(Op::Decorate, &[vout, Decoration::DescriptorSet, 0]));
        m.extend(ins(Op::Decorate, &[k, Decoration::SpecId, 7]));
        m.extend(ins(Op::TypeInt, &[i32t, 32, 0]));
        m.extend(ins(Op::Constant, &[i32t, c2, 2]));
        m.extend(ins(Op::TypeArray, &[shape_t, i32t, c2]));
        m.extend(ins(Op::ConstantComposite, &[shape_t, shape, c2, c2]));
        m.extend(ins(Op::TypeTensorARM, &[tt, i32t, c2, shape]));
        m.extend(ins(Op::TypePointer, &[ptr, 0, tt]));
        m.extend(ins(Op::Variable, &[ptr, vin0, 0]));
        m.extend(ins(Op::Variable, &[ptr, vin1, 0]));
        m.extend(ins(Op::Variable, &[ptr, vout, 0]));
        m.extend(ins(Op::TypeGraphARM, &[gt, 2, tt, tt, tt]));
        m.extend(ins(Op::Constant, &[i32t, idx0, 0]));
        m.extend(ins(Op::Constant, &[i32t, idx1, 1]));
        m.extend(ins(Op::SpecConstant, &[i32t, k, spec_default]));
        m.extend(ins(Op::Constant, &[i32t, nan, 1]));
        m.extend(ins(Op::GraphARM, &[gt, g]));
        m.extend(ins(Op::GraphInputARM, &[tt, in0, idx0]));
        m.extend(ins(Op::GraphInputARM, &[tt, in1, idx1]));
        m.extend(ins(Op::ExtInst, &[tt, add, tosa, 14, in0, in1]));
        m.extend(ins(Op::ExtInst, &[tt, clamp, tosa, 10, k, c2, nan, add]));
        m.extend(ins(Op::GraphSetOutputARM, &[clamp, idx0]));
        m.extend(ins(Op::GraphEndARM, &[]));
        m
    }

    #[test]
    fn parses_a_graph() {
        let g = parse_graph(&module(5), Some("main"), &|_| None).unwrap();
        assert_eq!(g.name, "main");
        assert_eq!((g.inputs.len(), g.outputs.len()), (2, 1));
        assert_eq!((g.inputs[1].set, g.inputs[1].binding), (0, 1));
        assert_eq!((g.outputs[0].set, g.outputs[0].binding), (0, 2));
        assert_eq!(g.inputs[0].ty, GraphTensorType { elem: GraphElem::I32, shape: vec![2, 2] });
        assert_eq!(g.nodes.len(), 2);
        assert_eq!((g.nodes[0].op, g.nodes[1].op), (14, 10));
        assert_eq!(g.nodes[0].operands, vec![GraphOperand::Value(0), GraphOperand::Value(1)]);
        assert_eq!(g.nodes[1].operands, vec![GraphOperand::Const(0), GraphOperand::Const(1), GraphOperand::Const(2), GraphOperand::Value(2)]);
        // The lowest value is the module's default, unless the pipeline's specialization data gives one.
        assert_eq!(g.consts[0], GraphConst { elem: GraphElem::I32, shape: None, bits: vec![5] });
        assert_eq!(g.output_values, vec![3]);
        let g = parse_graph(&module(5), None, &|id| (id == 7).then_some(9)).unwrap();
        assert_eq!(g.consts[0].bits, vec![9]);
        assert!(parse_graph(&module(5), Some("other"), &|_| None).is_err());
    }

    #[test]
    fn evaluates_spec_constant_operations() {
        let mut b = Builder {
            types: HashMap::new(),
            consts: HashMap::new(),
            spec_ids: HashMap::new(),
            bindings: HashMap::new(),
            sets: HashMap::new(),
            names: HashMap::new(),
            vars: HashMap::new(),
            sets_imported: HashMap::new(),
        };
        b.types.insert(1, Ty::Int(32));
        b.consts.insert(2, (1, vec![40]));
        b.consts.insert(3, (1, vec![2]));
        assert_eq!(b.spec_op(1, 128, &[2, 3]).unwrap(), 42);
        assert_eq!(b.spec_op(1, 130, &[3, 2]).unwrap(), (-38i32) as u32 as u64);
        assert_eq!(b.spec_op(1, 132, &[2, 3]).unwrap(), 80);
    }
}
