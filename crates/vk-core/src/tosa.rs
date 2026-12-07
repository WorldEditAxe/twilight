//! The operators of the TOSA instruction set (`TOSA.001000.1`, the graphs of `VK_ARM_data_graph`), run on the host.
//!
//! A graph is a handful of operators on tensors whose sizes the application chose, and what the conformance reference does with them is
//! exact arithmetic that WGSL cannot promise (8-bit and 48-bit integers, a half float that rounds to nearest even after every operation,
//! tensors with strides that leave gaps): [`run`] therefore interprets the nodes of a parsed graph ([`vk_shader::spirv_graph::GraphModule`])
//! on [`HostTensor`]s, the way `vkCmdCopyTensorARM` moves tensors on the host. Integers are held as `i64` and wrapped to the width of the
//! element type after each operator; floats are held as `f32` and rounded to the element type (half, bfloat16, the 8-bit formats) after each
//! operator, and after each multiplication and addition of an accumulation, so that the result is the one the reference computes.
//!
//! Not run: `FFT2D`, `RFFT2D` and `RESIZE` ([`supported`]); a pipeline whose graph has one is not made.

use std::collections::HashMap;

use vk_shader::spirv_graph::{GraphConst, GraphElem, GraphModule, GraphOperand, GraphSource, GraphTensorType};

use crate::blocks::f16_bits;
use crate::coopvec::{bf16_bits, f16_to_f64, f64_to_f8, f8_to_f64};

/// The `nan_mode` operand: NaN is the result (`PROPAGATE`), or the other operand is (`IGNORE`).
const IGNORE: i64 = 2;

/// The elements of a tensor: integers (a bool is 0 or 1) or floats.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    Int(Vec<i64>),
    Float(Vec<f32>),
}

/// A tensor in host memory, its elements in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensor {
    pub elem: GraphElem,
    pub shape: Vec<usize>,
    pub data: Data,
}

/// One element.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Num {
    I(i64),
    F(f32),
}

impl Num {
    fn i(self) -> i64 {
        match self {
            Num::I(v) => v,
            Num::F(f) => f as i64,
        }
    }
    fn f(self) -> f32 {
        match self {
            Num::I(v) => v as f32,
            Num::F(f) => f,
        }
    }
}

/// `x` rounded to the float format `elem` (to nearest even).
pub fn round_float(elem: GraphElem, x: f32) -> f32 {
    match elem {
        GraphElem::F16 => f16_to_f64(f16_bits(x)) as f32,
        GraphElem::Bf16 => f32::from_bits(u32::from(bf16_bits(x)) << 16),
        GraphElem::Fp8E4M3 => f8_to_f64(f64_to_f8(f64::from(x), 4), 4) as f32,
        GraphElem::Fp8E5M2 => f8_to_f64(f64_to_f8(f64::from(x), 5), 5) as f32,
        _ => x,
    }
}

/// The integer `v` wrapped to the width of `elem`.
fn wrap(elem: GraphElem, v: i64) -> i64 {
    match elem {
        GraphElem::Bool => (v != 0) as i64,
        GraphElem::I8 => v as i8 as i64,
        GraphElem::I16 => v as i16 as i64,
        GraphElem::I32 => v as i32 as i64,
        _ => v,
    }
}

/// The least and greatest value of the integer type `elem`.
fn range(elem: GraphElem) -> (i64, i64) {
    match elem {
        GraphElem::Bool => (0, 1),
        GraphElem::I8 => (i8::MIN.into(), i8::MAX.into()),
        GraphElem::I16 => (i16::MIN.into(), i16::MAX.into()),
        GraphElem::I32 => (i32::MIN.into(), i32::MAX.into()),
        _ => (i64::MIN, i64::MAX),
    }
}

/// Bytes of an element in memory.
pub fn element_size(elem: GraphElem) -> usize {
    (elem.bits() / 8) as usize
}

fn decode(elem: GraphElem, b: &[u8]) -> Num {
    let mut w = [0u8; 8];
    w[..b.len()].copy_from_slice(b);
    let u = u64::from_le_bytes(w);
    match elem {
        GraphElem::Bool => Num::I((b[0] != 0) as i64),
        GraphElem::I8 => Num::I(u as u8 as i8 as i64),
        GraphElem::I16 => Num::I(u as u16 as i16 as i64),
        GraphElem::I32 => Num::I(u as u32 as i32 as i64),
        GraphElem::I64 => Num::I(u as i64),
        GraphElem::F16 => Num::F(f16_to_f64(u as u16) as f32),
        GraphElem::Bf16 => Num::F(f32::from_bits((u as u32) << 16)),
        GraphElem::F32 => Num::F(f32::from_bits(u as u32)),
        GraphElem::F64 => Num::F(f64::from_bits(u) as f32),
        GraphElem::Fp8E4M3 => Num::F(f8_to_f64(u as u8, 4) as f32),
        GraphElem::Fp8E5M2 => Num::F(f8_to_f64(u as u8, 5) as f32),
    }
}

fn encode(elem: GraphElem, n: Num, out: &mut [u8]) {
    let bytes: [u8; 8] = match elem {
        GraphElem::Bool => (n.i() != 0) as u64,
        GraphElem::F16 => u64::from(f16_bits(n.f())),
        GraphElem::Bf16 => u64::from(bf16_bits(n.f())),
        GraphElem::F32 => u64::from(n.f().to_bits()),
        GraphElem::F64 => f64::from(n.f()).to_bits(),
        GraphElem::Fp8E4M3 => u64::from(f64_to_f8(f64::from(n.f()), 4)),
        GraphElem::Fp8E5M2 => u64::from(f64_to_f8(f64::from(n.f()), 5)),
        _ => n.i() as u64,
    }
    .to_le_bytes();
    let n = out.len();
    out.copy_from_slice(&bytes[..n]);
}

fn strides_of(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1].max(1);
    }
    s
}

/// Steps the multi-index `idx` to the next element of `shape` in row-major order.
fn step(idx: &mut [usize], shape: &[usize]) {
    for d in (0..shape.len()).rev() {
        idx[d] += 1;
        if idx[d] < shape[d] {
            return;
        }
        idx[d] = 0;
    }
}

/// The byte offset of each element of a tensor of `dims` elements with byte `strides`, in row-major order.
fn offsets(dims: &[usize], strides: &[usize]) -> Vec<usize> {
    let n: usize = dims.iter().product();
    let mut out = Vec::with_capacity(n);
    let mut idx = vec![0usize; dims.len()];
    for _ in 0..n {
        out.push(idx.iter().zip(strides).map(|(i, s)| i * s).sum());
        step(&mut idx, dims);
    }
    out
}

impl HostTensor {
    pub fn new(elem: GraphElem, shape: Vec<usize>, data: Data) -> HostTensor {
        HostTensor { elem, shape, data }
    }

    pub fn from_ints(elem: GraphElem, shape: Vec<usize>, v: Vec<i64>) -> HostTensor {
        HostTensor { elem, shape, data: Data::Int(v) }
    }

    pub fn from_floats(elem: GraphElem, shape: Vec<usize>, v: Vec<f32>) -> HostTensor {
        HostTensor { elem, shape, data: Data::Float(v) }
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn num(&self, i: usize) -> Num {
        match &self.data {
            Data::Int(v) => Num::I(v[i]),
            Data::Float(v) => Num::F(v[i]),
        }
    }

    fn nums(&self) -> Vec<Num> {
        (0..self.len()).map(|i| self.num(i)).collect()
    }

    /// A tensor of the type `ty` made of `v` (wrapped or rounded to the element type).
    fn made(ty: &GraphTensorType, v: Vec<Num>) -> HostTensor {
        let data = if ty.elem.is_float() {
            Data::Float(v.iter().map(|n| round_float(ty.elem, n.f())).collect())
        } else {
            Data::Int(v.iter().map(|n| wrap(ty.elem, n.i())).collect())
        };
        HostTensor { elem: ty.elem, shape: ty.shape.clone(), data }
    }

    /// The tensor in `mem` with `dims` elements and the byte `strides` (the elements past the end of `mem` read as zero).
    pub fn load(elem: GraphElem, dims: &[usize], strides: &[usize], mem: &[u8]) -> HostTensor {
        let size = element_size(elem);
        let nums: Vec<Num> = offsets(dims, strides)
            .into_iter()
            .map(|o| match mem.get(o..o + size) {
                Some(b) => decode(elem, b),
                None => decode(elem, &vec![0u8; size]),
            })
            .collect();
        HostTensor::made(&GraphTensorType { elem, shape: dims.to_vec() }, nums)
    }

    /// Writes the elements to `mem` at the byte `strides` (the bytes between them are not touched).
    pub fn store(&self, strides: &[usize], mem: &mut [u8]) {
        let size = element_size(self.elem);
        for (i, o) in offsets(&self.shape, strides).into_iter().enumerate() {
            if let Some(b) = mem.get_mut(o..o + size) {
                encode(self.elem, self.num(i), b);
            }
        }
    }

    /// The tensor of the constant `c` (a scalar has no dimensions).
    pub fn from_const(c: &GraphConst) -> HostTensor {
        let size = element_size(c.elem);
        let nums = c.bits.iter().map(|&b| decode(c.elem, &b.to_le_bytes()[..size])).collect();
        let shape = c.shape.clone().unwrap_or_default();
        HostTensor::made(&GraphTensorType { elem: c.elem, shape: if c.shape.is_none() { vec![] } else { shape } }, nums)
    }

    fn ints(&self) -> Vec<i64> {
        self.nums().into_iter().map(Num::i).collect()
    }

    fn first_int(&self) -> i64 {
        if self.is_empty() {
            0
        } else {
            self.num(0).i()
        }
    }
}

/// Whether [`run`] runs the operator `op` of the set.
pub fn supported(op: u32) -> bool {
    op <= 65 && !matches!(op, 5 | 8 | 63)
}

/// The name of the operator `op` of the set.
pub fn name(op: u32) -> &'static str {
    const NAMES: [&str; 66] = [
        "ARGMAX", "AVG_POOL2D", "CONV2D", "CONV3D", "DEPTHWISE_CONV2D", "FFT2D", "MATMUL", "MAX_POOL2D", "RFFT2D", "TRANSPOSE_CONV2D", "CLAMP", "ERF", "SIGMOID", "TANH", "ADD",
        "ARITHMETIC_RIGHT_SHIFT", "BITWISE_AND", "BITWISE_OR", "BITWISE_XOR", "INTDIV", "LOGICAL_AND", "LOGICAL_LEFT_SHIFT", "LOGICAL_RIGHT_SHIFT", "LOGICAL_OR", "LOGICAL_XOR",
        "MAXIMUM", "MINIMUM", "MUL", "POW", "SUB", "TABLE", "ABS", "BITWISE_NOT", "CEIL", "CLZ", "COS", "EXP", "FLOOR", "LOG", "LOGICAL_NOT", "NEGATE", "RECIPROCAL", "RSQRT", "SIN",
        "SELECT", "EQUAL", "GREATER", "GREATER_EQUAL", "REDUCE_ALL", "REDUCE_ANY", "REDUCE_MAX", "REDUCE_MIN", "REDUCE_PRODUCT", "REDUCE_SUM", "CONCAT", "PAD", "RESHAPE", "REVERSE",
        "SLICE", "TILE", "TRANSPOSE", "GATHER", "SCATTER", "RESIZE", "CAST", "RESCALE",
    ];
    NAMES.get(op as usize).copied().unwrap_or("unknown")
}

/// Runs `graph` on the `inputs` (by graph input index), with the `constants` of the pipeline (by `OpGraphConstantARM` id); the outputs.
pub fn run(graph: &GraphModule, inputs: &[HostTensor], constants: &HashMap<u32, HostTensor>) -> Result<Vec<HostTensor>, String> {
    let consts: Vec<HostTensor> = graph.consts.iter().map(HostTensor::from_const).collect();
    let mut values: Vec<Option<HostTensor>> = vec![None; graph.values.len()];
    for (i, v) in graph.values.iter().enumerate() {
        match v.source {
            GraphSource::Input(n) => values[i] = Some(inputs.get(n as usize).ok_or_else(|| format!("graph input {n} is not bound"))?.clone()),
            GraphSource::Constant(id) => values[i] = Some(constants.get(&id).ok_or_else(|| format!("graph constant {id} has no data"))?.clone()),
            GraphSource::Node(_) => {}
        }
    }
    for node in &graph.nodes {
        let mut args: Vec<&HostTensor> = Vec::with_capacity(node.operands.len());
        for o in &node.operands {
            args.push(match *o {
                GraphOperand::Value(v) => values[v].as_ref().ok_or("a node uses a tensor before it is made")?,
                GraphOperand::Const(c) => &consts[c],
            });
        }
        let out = eval(node.op, &args, &graph.values[node.value].ty).map_err(|e| format!("{}: {e}", name(node.op)))?;
        values[node.value] = Some(out);
    }
    graph.output_values.iter().map(|&v| values[v].clone().ok_or_else(|| "an output of the graph is not made".to_string())).collect()
}

fn arg<'a>(args: &[&'a HostTensor], i: usize) -> Result<&'a HostTensor, String> {
    args.get(i).copied().ok_or_else(|| format!("operand {i} is missing"))
}

/// For each element of a tensor of `out` shape, the index of the element of a tensor of shape `shape` it broadcasts from.
fn broadcast(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let n: usize = out.iter().product();
    let st = strides_of(shape);
    let lead = out.len().saturating_sub(shape.len());
    let mut idx = vec![0usize; out.len()];
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut at = 0;
        for d in lead..out.len() {
            let sd = d - lead;
            if shape[sd] != 1 {
                at += idx[d] * st[sd];
            }
        }
        v.push(at);
        step(&mut idx, out);
    }
    v
}

fn unary(a: &HostTensor, out: &GraphTensorType, f: impl Fn(Num) -> Num) -> HostTensor {
    HostTensor::made(out, a.nums().into_iter().map(f).collect())
}

fn binary(a: &HostTensor, b: &HostTensor, out: &GraphTensorType, f: impl Fn(Num, Num) -> Num) -> HostTensor {
    let (ia, ib) = (broadcast(&a.shape, &out.shape), broadcast(&b.shape, &out.shape));
    HostTensor::made(out, ia.iter().zip(&ib).map(|(&x, &y)| f(a.num(x), b.num(y))).collect())
}

fn ternary(a: &HostTensor, b: &HostTensor, c: &HostTensor, out: &GraphTensorType, f: impl Fn(Num, Num, Num) -> Num) -> HostTensor {
    let (ia, ib, ic) = (broadcast(&a.shape, &out.shape), broadcast(&b.shape, &out.shape), broadcast(&c.shape, &out.shape));
    HostTensor::made(out, (0..ia.len()).map(|i| f(a.num(ia[i]), b.num(ib[i]), c.num(ic[i]))).collect())
}

/// The arithmetic of an accumulation in the element type `acc`: each operation wraps (integers) or rounds (floats) its result.
#[derive(Clone, Copy)]
struct Acc(GraphElem);

impl Acc {
    fn zero(self) -> Num {
        if self.0.is_float() {
            Num::F(0.0)
        } else {
            Num::I(0)
        }
    }
    fn conv(self, x: Num) -> Num {
        if self.0.is_float() {
            Num::F(round_float(self.0, x.f()))
        } else {
            Num::I(wrap(self.0, x.i()))
        }
    }
    fn add(self, a: Num, b: Num) -> Num {
        if self.0.is_float() {
            Num::F(round_float(self.0, a.f() + b.f()))
        } else {
            Num::I(wrap(self.0, a.i().wrapping_add(b.i())))
        }
    }
    fn sub(self, a: Num, b: Num) -> Num {
        if self.0.is_float() {
            Num::F(round_float(self.0, a.f() - b.f()))
        } else {
            Num::I(wrap(self.0, a.i().wrapping_sub(b.i())))
        }
    }
    fn mul(self, a: Num, b: Num) -> Num {
        if self.0.is_float() {
            Num::F(round_float(self.0, a.f() * b.f()))
        } else {
            Num::I(wrap(self.0, a.i().wrapping_mul(b.i())))
        }
    }
}

/// The accumulator type that an `acc_type` operand (1: `i32`, 2: `fp16`, 3: `fp32`, 4: `i48`) names.
fn acc_elem(code: i64) -> Result<GraphElem, String> {
    Ok(match code {
        1 => GraphElem::I32,
        2 => GraphElem::F16,
        3 => GraphElem::F32,
        4 => GraphElem::I64,
        _ => return Err(format!("acc_type {code} is not known")),
    })
}

fn is_nan(n: Num) -> bool {
    matches!(n, Num::F(f) if f.is_nan())
}

fn nan_pick(mode: i64, a: Num, b: Num, pick: impl Fn(Num, Num) -> Num) -> Num {
    match (is_nan(a), is_nan(b)) {
        (false, false) => pick(a, b),
        (true, true) => a,
        (true, false) => {
            if mode == IGNORE {
                b
            } else {
                a
            }
        }
        (false, true) => {
            if mode == IGNORE {
                a
            } else {
                b
            }
        }
    }
}

fn less(a: Num, b: Num) -> bool {
    match (a, b) {
        (Num::I(x), Num::I(y)) => x < y,
        _ => a.f() < b.f(),
    }
}

fn erf(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26 refined by one more term of the series is not needed at f32 tolerance: use the rational form with a
    // maximum error of 1.5e-7.
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t;
    let y = 1.0 - poly * (-x * x).exp();
    if x < 0.0 {
        -y
    } else {
        y
    }
}

/// The result of the operator `op` on `args` (the attributes first, as the set orders them); `out` is the type of the result.
pub fn eval(op: u32, args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let float = out.elem.is_float();
    let a0 = |i: usize| arg(args, i);
    Ok(match op {
        // ARGMAX(axis, nan_mode, input)
        0 => {
            let (axis, mode, x) = (a0(0)?.first_int() as usize, a0(1)?.first_int(), a0(2)?);
            reduce(x, axis, out, |vals| {
                let mut best = 0;
                for (i, &v) in vals.iter().enumerate().skip(1) {
                    let b = vals[best];
                    let take = if is_nan(b) { false } else if is_nan(v) { mode != IGNORE } else { less(b, v) };
                    if take {
                        best = i;
                    }
                }
                Num::I(best as i64)
            })
        }
        1 => avg_pool2d(args, out)?,
        2 => conv2d(args, out, 1)?,
        3 => conv3d(args, out)?,
        4 => conv2d(args, out, 0)?,
        6 => matmul(args, out)?,
        7 => max_pool2d(args, out)?,
        9 => transpose_conv2d(args, out)?,
        // CLAMP(min_val, max_val, nan_mode, input)
        10 => {
            let (lo, hi, mode) = (a0(0)?.num(0), a0(1)?.num(0), a0(2)?.first_int());
            unary(a0(3)?, out, |x| {
                if is_nan(x) {
                    return if mode == IGNORE { lo } else { x };
                }
                if less(x, lo) {
                    lo
                } else if less(hi, x) {
                    hi
                } else {
                    x
                }
            })
        }
        11 => unary(a0(0)?, out, |x| Num::F(erf(x.f()))),
        12 => unary(a0(0)?, out, |x| Num::F(1.0 / (1.0 + (-x.f()).exp()))),
        13 => unary(a0(0)?, out, |x| Num::F(x.f().tanh())),
        14 => binary(a0(0)?, a0(1)?, out, |a, b| if float { Num::F(a.f() + b.f()) } else { Num::I(a.i().wrapping_add(b.i())) }),
        29 => binary(a0(0)?, a0(1)?, out, |a, b| if float { Num::F(a.f() - b.f()) } else { Num::I(a.i().wrapping_sub(b.i())) }),
        // ARITHMETIC_RIGHT_SHIFT(round, input1, input2)
        15 => {
            let round = a0(0)?.first_int() != 0;
            binary(a0(1)?, a0(2)?, out, |a, b| {
                let (x, s) = (a.i(), b.i().clamp(0, 63));
                let mut r = x >> s;
                if round && s > 0 && (x >> (s - 1)) & 1 != 0 {
                    r += 1;
                }
                Num::I(r)
            })
        }
        16 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(a.i() & b.i())),
        17 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(a.i() | b.i())),
        18 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(a.i() ^ b.i())),
        19 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(if b.i() == 0 { 0 } else { a.i().wrapping_div(b.i()) })),
        20 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I((a.i() != 0 && b.i() != 0) as i64)),
        21 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(a.i().wrapping_shl(b.i().clamp(0, 63) as u32))),
        22 => {
            let bits = out.elem.bits();
            let m = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            binary(a0(0)?, a0(1)?, out, |a, b| Num::I(((a.i() as u64 & m) >> b.i().clamp(0, 63)) as i64))
        }
        23 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I((a.i() != 0 || b.i() != 0) as i64)),
        24 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(((a.i() != 0) != (b.i() != 0)) as i64)),
        // MAXIMUM(nan_mode, input1, input2), MINIMUM
        25 | 26 => {
            let mode = a0(0)?.first_int();
            binary(a0(1)?, a0(2)?, out, |a, b| {
                nan_pick(mode, a, b, |a, b| {
                    if (op == 25) == less(a, b) {
                        b
                    } else {
                        a
                    }
                })
            })
        }
        // MUL(input1, input2, shift)
        27 => {
            let shift = a0(2)?.first_int().clamp(0, 62);
            binary(a0(0)?, a0(1)?, out, |a, b| {
                if float {
                    Num::F(a.f() * b.f())
                } else {
                    let p = i128::from(a.i()) * i128::from(b.i());
                    let p = if shift > 0 { (p + (1i128 << (shift - 1))) >> shift } else { p };
                    Num::I(p as i64)
                }
            })
        }
        28 => binary(a0(0)?, a0(1)?, out, |a, b| Num::F(a.f().powf(b.f()))),
        30 => table(a0(0)?, a0(1)?, out)?,
        31 => unary(a0(0)?, out, |x| if float { Num::F(x.f().abs()) } else { Num::I(x.i().wrapping_abs()) }),
        32 => unary(a0(0)?, out, |x| Num::I(!x.i())),
        33 => unary(a0(0)?, out, |x| Num::F(x.f().ceil())),
        34 => unary(a0(0)?, out, |x| Num::I(i64::from((x.i() as i32).leading_zeros()))),
        35 => unary(a0(0)?, out, |x| Num::F(x.f().cos())),
        36 => unary(a0(0)?, out, |x| Num::F(x.f().exp())),
        37 => unary(a0(0)?, out, |x| Num::F(x.f().floor())),
        38 => unary(a0(0)?, out, |x| Num::F(x.f().ln())),
        39 => unary(a0(0)?, out, |x| Num::I((x.i() == 0) as i64)),
        // NEGATE(input1, input1_zp, output_zp)
        40 => {
            let (izp, ozp) = (a0(1)?.num(0), a0(2)?.num(0));
            let (lo, hi) = range(out.elem);
            unary(a0(0)?, out, |x| {
                if float {
                    Num::F(-x.f())
                } else {
                    Num::I((i128::from(ozp.i()) - (i128::from(x.i()) - i128::from(izp.i()))).clamp(i128::from(lo), i128::from(hi)) as i64)
                }
            })
        }
        41 => unary(a0(0)?, out, |x| Num::F(1.0 / x.f())),
        42 => unary(a0(0)?, out, |x| Num::F(1.0 / x.f().sqrt())),
        43 => unary(a0(0)?, out, |x| Num::F(x.f().sin())),
        44 => ternary(a0(0)?, a0(1)?, a0(2)?, out, |p, a, b| if p.i() != 0 { a } else { b }),
        45 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I((a == b) as i64)),
        46 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I(less(b, a) as i64)),
        47 => binary(a0(0)?, a0(1)?, out, |a, b| Num::I((!less(a, b) && !is_nan(a) && !is_nan(b)) as i64)),
        // REDUCE_*(axis, [nan_mode,] input)
        48..=53 => {
            let axis = a0(0)?.first_int() as usize;
            let (mode, x) = if matches!(op, 50 | 51) { (a0(1)?.first_int(), a0(2)?) } else { (0, a0(1)?) };
            reduce(x, axis, out, |v| match op {
                48 => Num::I(v.iter().all(|n| n.i() != 0) as i64),
                49 => Num::I(v.iter().any(|n| n.i() != 0) as i64),
                50 | 51 => v.iter().copied().reduce(|a, b| nan_pick(mode, a, b, |a, b| if (op == 50) == less(a, b) { b } else { a })).unwrap_or(Num::I(0)),
                52 => v.iter().fold(if float { Num::F(1.0) } else { Num::I(1) }, |acc, &n| if float { Num::F(acc.f() * n.f()) } else { Num::I(acc.i().wrapping_mul(n.i())) }),
                _ => v.iter().fold(if float { Num::F(0.0) } else { Num::I(0) }, |acc, &n| if float { Num::F(acc.f() + n.f()) } else { Num::I(acc.i().wrapping_add(n.i())) }),
            })
        }
        54 => concat(args, out)?,
        55 => pad(args, out)?,
        // RESHAPE(input1, shape): the same elements in order.
        56 => HostTensor::made(out, a0(0)?.nums()),
        57 => {
            let (axis, x) = (a0(0)?.first_int() as usize, a0(1)?);
            gather_index(x, out, |idx| {
                let mut i = idx.to_vec();
                i[axis] = x.shape[axis] - 1 - idx[axis];
                i
            })
        }
        58 => {
            let (x, start) = (a0(0)?, a0(1)?.ints());
            gather_index(x, out, |idx| idx.iter().zip(&start).map(|(i, s)| i + *s as usize).collect())
        }
        59 => {
            let x = a0(0)?;
            gather_index(x, out, |idx| idx.iter().zip(&x.shape).map(|(i, s)| i % s).collect())
        }
        60 => {
            let (perms, x) = (a0(0)?.ints(), a0(1)?);
            gather_index(x, out, |idx| {
                let mut i = vec![0usize; idx.len()];
                for (d, &p) in perms.iter().enumerate() {
                    i[p as usize] = idx[d];
                }
                i
            })
        }
        61 => gather(args, out)?,
        62 => scatter(args, out)?,
        64 => cast(a0(0)?, out),
        65 => rescale(args, out)?,
        _ => return Err(format!("the operator {op} is not supported")),
    })
}

/// A tensor of the type `out` whose element at a multi-index is the element of `x` at the multi-index `map` gives.
fn gather_index(x: &HostTensor, out: &GraphTensorType, map: impl Fn(&[usize]) -> Vec<usize>) -> HostTensor {
    let st = strides_of(&x.shape);
    let n = out.elements();
    let mut idx = vec![0usize; out.shape.len()];
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let src: usize = map(&idx).iter().zip(&st).map(|(i, s)| i * s).sum();
        v.push(x.num(src));
        step(&mut idx, &out.shape);
    }
    HostTensor::made(out, v)
}

/// Reduces `x` along `axis`: the result has that dimension at 1 (or none, for an `out` of lower rank).
fn reduce(x: &HostTensor, axis: usize, out: &GraphTensorType, f: impl Fn(&[Num]) -> Num) -> HostTensor {
    let st = strides_of(&x.shape);
    let mut oshape = x.shape.clone();
    oshape[axis] = 1;
    let n: usize = oshape.iter().product();
    let mut idx = vec![0usize; oshape.len()];
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let base: usize = idx.iter().zip(&st).map(|(i, s)| i * s).sum();
        let vals: Vec<Num> = (0..x.shape[axis]).map(|k| x.num(base + k * st[axis])).collect();
        v.push(f(&vals));
        step(&mut idx, &oshape);
    }
    HostTensor::made(out, v)
}

fn concat(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let axis = arg(args, 0)?.first_int() as usize;
    let parts = &args[1..];
    let n = out.elements();
    let mut idx = vec![0usize; out.shape.len()];
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut k = idx[axis];
        let mut part = None;
        for p in parts {
            if k < p.shape[axis] {
                part = Some(*p);
                break;
            }
            k -= p.shape[axis];
        }
        let p = part.ok_or("the inputs of CONCAT are smaller than the output")?;
        let st = strides_of(&p.shape);
        let at: usize = idx.iter().enumerate().map(|(d, &i)| if d == axis { k } else { i } * st[d]).sum();
        v.push(p.num(at));
        step(&mut idx, &out.shape);
    }
    Ok(HostTensor::made(out, v))
}

fn pad(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (x, padding, konst) = (arg(args, 0)?, arg(args, 1)?.ints(), arg(args, 2)?.num(0));
    let st = strides_of(&x.shape);
    let n = out.elements();
    let mut idx = vec![0usize; out.shape.len()];
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut at = Some(0usize);
        for d in 0..idx.len() {
            let i = idx[d] as i64 - padding[2 * d];
            if i < 0 || i >= x.shape[d] as i64 {
                at = None;
                break;
            }
            at = at.map(|a| a + i as usize * st[d]);
        }
        v.push(at.map_or(konst, |a| x.num(a)));
        step(&mut idx, &out.shape);
    }
    Ok(HostTensor::made(out, v))
}

/// GATHER(values[N,K,C], indices[N,W]) -> [N,W,C].
fn gather(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (values, indices) = (arg(args, 0)?, arg(args, 1)?.ints());
    let (k, c, w) = (values.shape[1], values.shape[2], out.shape[1]);
    let n = out.elements();
    let mut v = Vec::with_capacity(n);
    for o in 0..n {
        let (b, rest) = (o / (w * c), o % (w * c));
        let (wi, ci) = (rest / c, rest % c);
        let at = indices[b * w + wi];
        v.push(if at >= 0 && (at as usize) < k { values.num((b * k + at as usize) * c + ci) } else { values.num(0) });
    }
    Ok(HostTensor::made(out, v))
}

/// SCATTER(values_in[N,K,C], indices[N,W], input[N,W,C]) -> [N,K,C].
fn scatter(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (values, indices, input) = (arg(args, 0)?, arg(args, 1)?.ints(), arg(args, 2)?);
    let (k, c, w) = (values.shape[1], values.shape[2], input.shape[1]);
    let mut v = values.nums();
    for b in 0..values.shape[0] {
        for wi in 0..w {
            let at = indices[b * w + wi];
            if at >= 0 && (at as usize) < k {
                for ci in 0..c {
                    v[(b * k + at as usize) * c + ci] = input.num((b * w + wi) * c + ci);
                }
            }
        }
    }
    Ok(HostTensor::made(out, v))
}

fn cast(x: &HostTensor, out: &GraphTensorType) -> HostTensor {
    let from_float = x.elem.is_float();
    let v = x
        .nums()
        .into_iter()
        .map(|n| match (from_float, out.elem.is_float(), out.elem) {
            (_, _, GraphElem::Bool) => Num::I(if from_float { (n.f() != 0.0) as i64 } else { (n.i() != 0) as i64 }),
            (true, false, e) => {
                // A float to an integer: to nearest even, saturating; NaN is 0.
                let f = n.f();
                let (lo, hi) = range(e);
                Num::I(if f.is_nan() { 0 } else { f64::from(f).round_ties_even().clamp(lo as f64, hi as f64) as i64 })
            }
            (false, true, _) => Num::F(n.i() as f32),
            (true, true, _) => n,
            // An integer to a narrower integer keeps the low bits.
            (false, false, _) => n,
        })
        .collect();
    HostTensor::made(out, v)
}

/// TABLE(input1, table): the `i8` table has 256 entries, the `i16` one 513 (interpolated).
fn table(x: &HostTensor, table: &HostTensor, out: &GraphTensorType) -> Result<HostTensor, String> {
    let t = table.ints();
    let v = x
        .nums()
        .into_iter()
        .map(|n| {
            let i = n.i();
            if x.elem == GraphElem::I8 {
                Ok(Num::I(t[(i + 128).clamp(0, 255) as usize]))
            } else {
                let base = ((i + 32768) >> 7).clamp(0, 511) as usize;
                let frac = (i + 32768) & 0x7f;
                Ok(Num::I((t[base] << 7) + (t[base + 1] - t[base]) * frac))
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(HostTensor::made(out, v))
}

/// RESCALE(scale32, rounding_mode, per_channel, input_unsigned, output_unsigned, input, multiplier, shift, input_zp, output_zp).
fn rescale(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (scale32, mode, per_channel) = (arg(args, 0)?.first_int() != 0, arg(args, 1)?.first_int(), arg(args, 2)?.first_int() != 0);
    let (in_unsigned, out_unsigned) = (arg(args, 3)?.first_int() != 0, arg(args, 4)?.first_int() != 0);
    let (x, mult, shift) = (arg(args, 5)?, arg(args, 6)?.ints(), arg(args, 7)?.ints());
    let (izp, ozp) = (arg(args, 8)?.first_int(), arg(args, 9)?.first_int());
    let channels = *x.shape.last().unwrap_or(&1);
    let (lo, hi) = if out_unsigned {
        (0, (1i64 << out.elem.bits().min(62)) - 1)
    } else {
        range(out.elem)
    };
    let v = x
        .nums()
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let mut value = n.i();
            if in_unsigned {
                value &= (1i64 << x.elem.bits().min(62)) - 1;
            }
            value -= izp;
            let c = if per_channel { i % channels } else { 0 };
            let (m, s) = (i128::from(mult[c]), shift[c].clamp(0, 62));
            let mut round = if s > 0 { 1i128 << (s - 1) } else { 0 };
            // (Double rounding: the rounding constant itself is rounded by 2^30, for a shift past 31.)
            if scale32 && mode == 3 && s > 31 {
                round += if value >= 0 { 1 << 30 } else { -(1 << 30) };
            }
            let r = (i128::from(value) * m + round) >> s;
            Num::I((r + i128::from(ozp)).clamp(i128::from(lo), i128::from(hi)) as i64)
        })
        .collect();
    Ok(HostTensor::made(out, v))
}

/// A window of a pooling or convolution: the input position of an output position and a kernel position, if it is inside the input.
fn tap(o: usize, k: usize, stride: i64, dilation: i64, pad: i64, size: usize) -> Option<usize> {
    let p = o as i64 * stride + k as i64 * dilation - pad;
    (p >= 0 && (p as usize) < size).then_some(p as usize)
}

fn max_pool2d(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    // MAX_POOL2D(kernel, stride, pad, nan_mode, input), NHWC.
    let (kernel, stride, padding, mode, x) = (arg(args, 0)?.ints(), arg(args, 1)?.ints(), arg(args, 2)?.ints(), arg(args, 3)?.first_int(), arg(args, 4)?);
    let [n, h, w, c] = x.shape[..] else { return Err("MAX_POOL2D needs a tensor of rank 4".into()) };
    let (oh, ow) = (out.shape[1], out.shape[2]);
    let mut v = Vec::with_capacity(out.elements());
    for b in 0..n {
        for y in 0..oh {
            for xx in 0..ow {
                for ch in 0..c {
                    let mut best: Option<Num> = None;
                    for ky in 0..kernel[0] as usize {
                        for kx in 0..kernel[1] as usize {
                            let (Some(iy), Some(ix)) = (tap(y, ky, stride[0], 1, padding[0], h), tap(xx, kx, stride[1], 1, padding[2], w)) else { continue };
                            let e = x.num(((b * h + iy) * w + ix) * c + ch);
                            best = Some(match best {
                                None => e,
                                Some(m) => nan_pick(mode, m, e, |m, e| if less(m, e) { e } else { m }),
                            });
                        }
                    }
                    v.push(best.unwrap_or(if x.elem.is_float() { Num::F(f32::NEG_INFINITY) } else { Num::I(range(x.elem).0) }));
                }
            }
        }
    }
    Ok(HostTensor::made(out, v))
}

fn avg_pool2d(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    // AVG_POOL2D(kernel, stride, pad, acc_type, input, input_zp, output_zp), NHWC.
    let (kernel, stride, padding) = (arg(args, 0)?.ints(), arg(args, 1)?.ints(), arg(args, 2)?.ints());
    let acc = Acc(acc_elem(arg(args, 3)?.first_int())?);
    let (x, izp, ozp) = (arg(args, 4)?, arg(args, 5)?.num(0), arg(args, 6)?.num(0));
    let [n, h, w, c] = x.shape[..] else { return Err("AVG_POOL2D needs a tensor of rank 4".into()) };
    let (oh, ow) = (out.shape[1], out.shape[2]);
    let (lo, hi) = range(out.elem);
    let mut v = Vec::with_capacity(out.elements());
    for b in 0..n {
        for y in 0..oh {
            for xx in 0..ow {
                for ch in 0..c {
                    let (mut sum, mut count) = (acc.zero(), 0i64);
                    for ky in 0..kernel[0] as usize {
                        for kx in 0..kernel[1] as usize {
                            let (Some(iy), Some(ix)) = (tap(y, ky, stride[0], 1, padding[0], h), tap(xx, kx, stride[1], 1, padding[2], w)) else { continue };
                            sum = acc.add(sum, acc.sub(acc.conv(x.num(((b * h + iy) * w + ix) * c + ch)), acc.conv(izp)));
                            count += 1;
                        }
                    }
                    v.push(if acc.0.is_float() {
                        Num::F(sum.f() / count.max(1) as f32)
                    } else {
                        // The sum divided by the count, to nearest, halves away from zero; plus the output zero point.
                        let (s, k) = (i128::from(sum.i()), i128::from(count.max(1)));
                        let q = if s >= 0 { (2 * s + k) / (2 * k) } else { -((-2 * s + k) / (2 * k)) };
                        Num::I((q + i128::from(ozp.i())).clamp(i128::from(lo), i128::from(hi)) as i64)
                    });
                }
            }
        }
    }
    Ok(HostTensor::made(out, v))
}

/// CONV2D (`depthwise` 0 is DEPTHWISE_CONV2D): (pad, stride, dilation, acc_type, local_bound, input, weight, bias, input_zp, weight_zp).
/// The products and the sum are made in the accumulator type, the taps in the order of the reference (kh, kw, ic), and the bias is added last.
fn conv2d(args: &[&HostTensor], out: &GraphTensorType, full: u8) -> Result<HostTensor, String> {
    let (padding, stride, dilation) = (arg(args, 0)?.ints(), arg(args, 1)?.ints(), arg(args, 2)?.ints());
    let acc = Acc(acc_elem(arg(args, 3)?.first_int())?);
    let (x, wt, bias, izp, wzp) = (arg(args, 5)?, arg(args, 6)?, arg(args, 7)?, arg(args, 8)?.num(0), arg(args, 9)?.num(0));
    let [n, h, w, ic] = x.shape[..] else { return Err("a convolution needs a tensor of rank 4".into()) };
    let (oh, ow, oc) = (out.shape[1], out.shape[2], out.shape[3]);
    let (kh, kw) = if full == 1 { (wt.shape[1], wt.shape[2]) } else { (wt.shape[0], wt.shape[1]) };
    let mult = if full == 1 { 1 } else { wt.shape[3] };
    let mut v = Vec::with_capacity(out.elements());
    for b in 0..n {
        for y in 0..oh {
            for xx in 0..ow {
                for o in 0..oc {
                    let mut sum = acc.zero();
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let (Some(iy), Some(ix)) = (tap(y, ky, stride[0], dilation[0], padding[0], h), tap(xx, kx, stride[1], dilation[1], padding[2], w)) else { continue };
                            let channels = if full == 1 { 0..ic } else { o / mult..o / mult + 1 };
                            for c in channels {
                                let value = acc.sub(acc.conv(x.num(((b * h + iy) * w + ix) * ic + c)), acc.conv(izp));
                                let widx = if full == 1 { ((o * kh + ky) * kw + kx) * ic + c } else { ((ky * kw + kx) * wt.shape[2] + c) * mult + o % mult };
                                let weight = acc.sub(acc.conv(wt.num(widx)), acc.conv(wzp));
                                sum = acc.add(sum, acc.mul(value, weight));
                            }
                        }
                    }
                    v.push(acc.add(sum, acc.conv(bias.num(if bias.len() == 1 { 0 } else { o }))));
                }
            }
        }
    }
    Ok(HostTensor::made(out, v))
}

/// CONV3D: (pad, stride, dilation, acc_type, local_bound, input[N,D,H,W,IC], weight[OC,KD,KH,KW,IC], bias, input_zp, weight_zp).
fn conv3d(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (padding, stride, dilation) = (arg(args, 0)?.ints(), arg(args, 1)?.ints(), arg(args, 2)?.ints());
    let acc = Acc(acc_elem(arg(args, 3)?.first_int())?);
    let (x, wt, bias, izp, wzp) = (arg(args, 5)?, arg(args, 6)?, arg(args, 7)?, arg(args, 8)?.num(0), arg(args, 9)?.num(0));
    let [n, d, h, w, ic] = x.shape[..] else { return Err("CONV3D needs a tensor of rank 5".into()) };
    let (od, oh, ow, oc) = (out.shape[1], out.shape[2], out.shape[3], out.shape[4]);
    let (kd, kh, kw) = (wt.shape[1], wt.shape[2], wt.shape[3]);
    let mut v = Vec::with_capacity(out.elements());
    for b in 0..n {
        for z in 0..od {
            for y in 0..oh {
                for xx in 0..ow {
                    for o in 0..oc {
                        let mut sum = acc.zero();
                        for kz in 0..kd {
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let (Some(iz), Some(iy), Some(ix)) =
                                        (tap(z, kz, stride[0], dilation[0], padding[0], d), tap(y, ky, stride[1], dilation[1], padding[2], h), tap(xx, kx, stride[2], dilation[2], padding[4], w))
                                    else {
                                        continue;
                                    };
                                    for c in 0..ic {
                                        let value = acc.sub(acc.conv(x.num((((b * d + iz) * h + iy) * w + ix) * ic + c)), acc.conv(izp));
                                        let weight = acc.sub(acc.conv(wt.num((((o * kd + kz) * kh + ky) * kw + kx) * ic + c)), acc.conv(wzp));
                                        sum = acc.add(sum, acc.mul(value, weight));
                                    }
                                }
                            }
                        }
                        v.push(acc.add(sum, acc.conv(bias.num(if bias.len() == 1 { 0 } else { o }))));
                    }
                }
            }
        }
    }
    Ok(HostTensor::made(out, v))
}

/// TRANSPOSE_CONV2D: (out_pad, stride, acc_type, local_bound, input, weight[OC,KH,KW,IC], bias, input_zp, weight_zp).
fn transpose_conv2d(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (out_pad, stride) = (arg(args, 0)?.ints(), arg(args, 1)?.ints());
    let acc = Acc(acc_elem(arg(args, 2)?.first_int())?);
    let (x, wt, bias, izp, wzp) = (arg(args, 4)?, arg(args, 5)?, arg(args, 6)?, arg(args, 7)?.num(0), arg(args, 8)?.num(0));
    let [n, h, w, ic] = x.shape[..] else { return Err("TRANSPOSE_CONV2D needs a tensor of rank 4".into()) };
    let (oh, ow, oc) = (out.shape[1], out.shape[2], out.shape[3]);
    let (kh, kw) = (wt.shape[1], wt.shape[2]);
    let mut sums: Vec<Num> = (0..out.elements()).map(|i| acc.conv(bias.num(if bias.len() == 1 { 0 } else { i % oc }))).collect();
    for b in 0..n {
        for iy in 0..h {
            for ix in 0..w {
                for o in 0..oc {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let (y, xo) = (iy as i64 * stride[0] + ky as i64 + out_pad[0], ix as i64 * stride[1] + kx as i64 + out_pad[2]);
                            if y < 0 || xo < 0 || y as usize >= oh || xo as usize >= ow {
                                continue;
                            }
                            let at = ((b * oh + y as usize) * ow + xo as usize) * oc + o;
                            for c in 0..ic {
                                let value = acc.sub(acc.conv(x.num(((b * h + iy) * w + ix) * ic + c)), acc.conv(izp));
                                let weight = acc.sub(acc.conv(wt.num(((o * kh + ky) * kw + kx) * ic + c)), acc.conv(wzp));
                                sums[at] = acc.add(sums[at], acc.mul(value, weight));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(HostTensor::made(out, sums))
}

/// MATMUL(A[N,H,C], B[N,C,W], A_zp, B_zp) -> [N,H,W].
fn matmul(args: &[&HostTensor], out: &GraphTensorType) -> Result<HostTensor, String> {
    let (a, b, azp, bzp) = (arg(args, 0)?, arg(args, 1)?, arg(args, 2)?.num(0), arg(args, 3)?.num(0));
    let acc = Acc(if out.elem.is_float() { out.elem } else { GraphElem::I64 });
    let (n, h, c, w) = (a.shape[0], a.shape[1], a.shape[2], b.shape[2]);
    let mut v = Vec::with_capacity(out.elements());
    for bi in 0..n {
        for y in 0..h {
            for x in 0..w {
                let mut sum = acc.zero();
                for k in 0..c {
                    let (p, q) = (acc.sub(acc.conv(a.num((bi * h + y) * c + k)), acc.conv(azp)), acc.sub(acc.conv(b.num((bi * c + k) * w + x)), acc.conv(bzp)));
                    sum = acc.add(sum, acc.mul(p, q));
                }
                v.push(sum);
            }
        }
    }
    Ok(HostTensor::made(out, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(elem: GraphElem, shape: &[usize]) -> GraphTensorType {
        GraphTensorType { elem, shape: shape.to_vec() }
    }

    fn scalar(elem: GraphElem, v: i64) -> HostTensor {
        HostTensor::from_ints(elem, vec![], vec![v])
    }

    fn ints(elem: GraphElem, v: &[i64]) -> HostTensor {
        HostTensor::from_ints(elem, vec![v.len()], v.to_vec())
    }

    /// The CTS fill: `start + idx`, wrapped to the element type.
    fn fill_int(elem: GraphElem, shape: &[usize], start: i64) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor::from_ints(elem, shape.to_vec(), (0..n as i64).map(|i| wrap(elem, start + i)).collect())
    }

    fn fill_float(elem: GraphElem, shape: &[usize], start: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor::from_floats(elem, shape.to_vec(), (0..n).map(|i| round_float(elem, start + i as f32)).collect())
    }

    /// The reference of the conformance tests (vktDataGraphTosaReference.hpp), `conv2d`, in the accumulator type `acc`.
    fn reference_conv2d(input: &HostTensor, weight: &HostTensor, bias: &HostTensor, out: &GraphTensorType, pad: &[i64], stride: [i64; 2], dil: [i64; 2], acc: Acc) -> HostTensor {
        let (ih, iw, ic) = (input.shape[1] as i64, input.shape[2] as i64, input.shape[3]);
        let (kh, kw) = (weight.shape[1], weight.shape[2]);
        let (oh, ow, oc) = (out.shape[1], out.shape[2], out.shape[3]);
        let mut v = Vec::new();
        for n in 0..out.shape[0] {
            for y in 0..oh {
                for x in 0..ow {
                    for o in 0..oc {
                        let mut a = acc.zero();
                        let h = y as i64 * stride[0] - pad[0];
                        let w = x as i64 * stride[1] - pad[2];
                        for ky in 0..kh {
                            for kx in 0..kw {
                                for c in 0..ic {
                                    let (yy, xx) = (h + ky as i64 * dil[0], w + kx as i64 * dil[1]);
                                    if yy >= 0 && yy < ih && xx >= 0 && xx < iw {
                                        let value = acc.conv(input.num(((n * ih as usize + yy as usize) * iw as usize + xx as usize) * ic + c));
                                        let weight = acc.conv(weight.num(((o * kh + ky) * kw + kx) * ic + c));
                                        a = acc.add(a, acc.mul(value, weight));
                                    }
                                }
                            }
                        }
                        v.push(acc.add(a, acc.conv(bias.num(o))));
                    }
                }
            }
        }
        HostTensor::made(out, v)
    }

    #[test]
    fn add_and_sub_follow_the_fills_of_the_tests() {
        let t = ty(GraphElem::I32, &[1, 8, 16, 4]);
        let a = fill_int(GraphElem::I32, &[1, 8, 16, 4], 5);
        let b = fill_int(GraphElem::I32, &[1, 8, 16, 4], 3);
        let sum = eval(14, &[&a, &b], &t).unwrap();
        let diff = eval(29, &[&a, &b], &t).unwrap();
        assert_eq!(sum.ints()[10], 5 + 10 + 3 + 10);
        assert!(diff.ints().iter().all(|&d| d == 2));
    }

    #[test]
    fn half_floats_round_after_every_operation() {
        let t = ty(GraphElem::F16, &[2]);
        // 2049 is not a half; 2048 + 1 rounds to even (2048), and the sum of the rounded parts differs from the exact one.
        let a = HostTensor::from_floats(GraphElem::F16, vec![2], vec![2048.0, 1.0]);
        let b = HostTensor::from_floats(GraphElem::F16, vec![2], vec![1.0, 1.0]);
        let s = eval(14, &[&a, &b], &t).unwrap();
        assert_eq!(s.data, Data::Float(vec![2048.0, 2.0]));
    }

    #[test]
    fn max_pool_picks_the_greatest_of_each_window() {
        let x = fill_int(GraphElem::I8, &[1, 8, 16, 4], 7);
        let out = ty(GraphElem::I8, &[1, 4, 8, 4]);
        let r = eval(7, &[&ints(GraphElem::I32, &[2, 2]), &ints(GraphElem::I32, &[2, 2]), &ints(GraphElem::I32, &[0, 0, 0, 0]), &scalar(GraphElem::I32, 1), &x], &out).unwrap();
        // The reference: the maximum over the window of 2x2 pixels at the output's coordinates.
        let mut expect = Vec::new();
        for y in 0..4 {
            for xx in 0..8 {
                for c in 0..4 {
                    let mut m = i64::MIN;
                    for ky in 0..2 {
                        for kx in 0..2 {
                            m = m.max(x.ints()[(((2 * y + ky) * 16) + 2 * xx + kx) * 4 + c]);
                        }
                    }
                    expect.push(m);
                }
            }
        }
        assert_eq!(r.ints(), expect);
    }

    #[test]
    fn conv2d_matches_the_reference_of_the_conformance_tests() {
        let (pad, stride, dil) = (ints(GraphElem::I32, &[0, 0, 0, 0]), ints(GraphElem::I32, &[2, 2]), ints(GraphElem::I32, &[1, 1]));
        let local_bound = scalar(GraphElem::Bool, 0);
        // int8 input and weights, int32 accumulator and bias.
        let input = fill_int(GraphElem::I8, &[1, 8, 16, 4], 7);
        let weight = fill_int(GraphElem::I8, &[4, 2, 2, 4], 1);
        let bias = fill_int(GraphElem::I32, &[4], 2);
        let out = ty(GraphElem::I32, &[1, 4, 8, 4]);
        let zp8 = ints(GraphElem::I8, &[0]);
        let acc_i32 = scalar(GraphElem::I32, 1);
        let got = eval(2, &[&pad, &stride, &dil, &acc_i32, &local_bound, &input, &weight, &bias, &zp8, &zp8], &out).unwrap();
        let want = reference_conv2d(&input, &weight, &bias, &out, &[0, 0, 0, 0], [2, 2], [1, 1], Acc(GraphElem::I32));
        assert_eq!(got, want);
        assert_ne!(got.ints()[0], 0);

        // fp32: the values are multiples of 0.5, so every order of the sum is exact.
        let input = fill_float(GraphElem::F32, &[1, 8, 16, 4], 7.0);
        let weight = fill_float(GraphElem::F32, &[4, 2, 2, 4], 1.5);
        let bias = HostTensor::from_floats(GraphElem::F32, vec![4], (0..4).map(|i| 2.3 + i as f32).collect());
        let out = ty(GraphElem::F32, &[1, 4, 8, 4]);
        let zp = HostTensor::from_floats(GraphElem::F32, vec![1], vec![0.0]);
        let got = eval(2, &[&pad, &stride, &dil, &scalar(GraphElem::I32, 3), &local_bound, &input, &weight, &bias, &zp, &zp], &out).unwrap();
        let want = reference_conv2d(&input, &weight, &bias, &out, &[0, 0, 0, 0], [2, 2], [1, 1], Acc(GraphElem::F32));
        assert_eq!(got, want);

        // fp16: every product and every sum rounds to a half, in the order kh, kw, ic.
        let input = fill_float(GraphElem::F16, &[1, 8, 16, 4], 7.0);
        let weight = fill_float(GraphElem::F16, &[4, 2, 2, 4], 1.5);
        let bias = HostTensor::from_floats(GraphElem::F16, vec![4], (0..4).map(|i| round_float(GraphElem::F16, 2.3 + i as f32)).collect());
        let out = ty(GraphElem::F16, &[1, 4, 8, 4]);
        let zp = HostTensor::from_floats(GraphElem::F16, vec![1], vec![0.0]);
        let got = eval(2, &[&pad, &stride, &dil, &scalar(GraphElem::I32, 2), &local_bound, &input, &weight, &bias, &zp, &zp], &out).unwrap();
        let want = reference_conv2d(&input, &weight, &bias, &out, &[0, 0, 0, 0], [2, 2], [1, 1], Acc(GraphElem::F16));
        assert_eq!(got, want);
        // ... and differs from the sum made in f32 and rounded once at the end.
        let exact = reference_conv2d(&input, &weight, &bias, &ty(GraphElem::F32, &[1, 4, 8, 4]), &[0, 0, 0, 0], [2, 2], [1, 1], Acc(GraphElem::F32));
        assert!(got.nums().iter().zip(exact.nums()).any(|(g, e)| g.f() != round_float(GraphElem::F16, e.f())));
    }

    #[test]
    fn conv2d_skips_the_taps_outside_the_input_and_subtracts_the_zero_points() {
        let x = HostTensor::from_ints(GraphElem::I8, vec![1, 2, 2, 1], vec![1, 2, 3, 4]);
        let w = HostTensor::from_ints(GraphElem::I8, vec![1, 2, 2, 1], vec![1, 1, 1, 1]);
        let bias = ints(GraphElem::I32, &[10]);
        let out = ty(GraphElem::I32, &[1, 3, 3, 1]);
        let (pad, stride, dil) = (ints(GraphElem::I32, &[1, 1, 1, 1]), ints(GraphElem::I32, &[1, 1]), ints(GraphElem::I32, &[1, 1]));
        let r = eval(2, &[&pad, &stride, &dil, &scalar(GraphElem::I32, 1), &scalar(GraphElem::Bool, 0), &x, &w, &bias, &ints(GraphElem::I8, &[1]), &ints(GraphElem::I8, &[0])], &out).unwrap();
        // The center output covers all four pixels: (1-1)+(2-1)+(3-1)+(4-1) = 6, plus the bias.
        assert_eq!(r.ints()[4], 16);
        // The corner covers one pixel only (the others are padding): 1-1 = 0, plus the bias.
        assert_eq!(r.ints()[0], 10);
    }

    #[test]
    fn avg_pool_divides_by_the_taps_inside_the_input() {
        let x = HostTensor::from_floats(GraphElem::F32, vec![1, 2, 2, 1], vec![1.0, 2.0, 3.0, 4.0]);
        let out = ty(GraphElem::F32, &[1, 1, 1, 1]);
        let zp = HostTensor::from_floats(GraphElem::F32, vec![1], vec![0.0]);
        let r = eval(1, &[&ints(GraphElem::I32, &[2, 2]), &ints(GraphElem::I32, &[1, 1]), &ints(GraphElem::I32, &[0, 0, 0, 0]), &scalar(GraphElem::I32, 3), &x, &zp, &zp], &out).unwrap();
        assert_eq!(r.data, Data::Float(vec![2.5]));
        let xi = HostTensor::from_ints(GraphElem::I8, vec![1, 2, 2, 1], vec![1, 2, 3, 5]);
        let zi = ints(GraphElem::I8, &[0]);
        let r = eval(1, &[&ints(GraphElem::I32, &[2, 2]), &ints(GraphElem::I32, &[1, 1]), &ints(GraphElem::I32, &[0, 0, 0, 0]), &scalar(GraphElem::I32, 1), &xi, &zi, &zi], &ty(GraphElem::I8, &[1, 1, 1, 1])).unwrap();
        // 11 / 4 = 2.75, to nearest.
        assert_eq!(r.ints(), vec![3]);
    }

    #[test]
    fn clamp_shift_and_cast_follow_the_reference() {
        let x = ints(GraphElem::I16, &[-5, 0, 7, 300]);
        let t = ty(GraphElem::I16, &[4]);
        let c = eval(10, &[&scalar(GraphElem::I16, 0), &scalar(GraphElem::I16, 100), &scalar(GraphElem::I32, 1), &x], &t).unwrap();
        assert_eq!(c.ints(), vec![0, 0, 7, 100]);
        let sh = ints(GraphElem::I16, &[1, 1, 1, 2]);
        let plain = eval(15, &[&scalar(GraphElem::Bool, 0), &x, &sh], &t).unwrap();
        let rounded = eval(15, &[&scalar(GraphElem::Bool, 1), &x, &sh], &t).unwrap();
        assert_eq!(plain.ints(), vec![-3, 0, 3, 75]);
        // The last shifted-out bit is added: -5 >> 1 = -3 with bit 0 set (-5 = ...1011) -> -2; 7 -> 4.
        assert_eq!(rounded.ints(), vec![-2, 0, 4, 75]);
        // int32 -> int8 keeps the low bits (static_cast of the reference); float -> int rounds to even and saturates.
        let wide = ints(GraphElem::I32, &[1000, -129, 5]);
        assert_eq!(eval(64, &[&wide], &ty(GraphElem::I8, &[3])).unwrap().ints(), vec![-24, 127, 5]);
        let f = HostTensor::from_floats(GraphElem::F32, vec![4], vec![2.5, 3.5, 3e9, f32::NAN]);
        assert_eq!(eval(64, &[&f], &ty(GraphElem::I32, &[4])).unwrap().ints(), vec![2, 4, i32::MAX as i64, 0]);
    }

    #[test]
    fn strided_tensors_load_and_store_around_the_gaps() {
        // 2x2 tensor of i16 with the rows 12 bytes apart and the elements 4 bytes apart (the gaps hold other data).
        let mut mem = vec![0xAAu8; 24];
        let t = HostTensor::from_ints(GraphElem::I16, vec![2, 2], vec![1, -2, 3, 4]);
        t.store(&[12, 4], &mut mem);
        assert_eq!(&mem[0..2], &1i16.to_le_bytes());
        assert_eq!(&mem[2..4], &[0xAA, 0xAA]);
        assert_eq!(&mem[4..6], &(-2i16).to_le_bytes());
        assert_eq!(&mem[12..14], &3i16.to_le_bytes());
        assert_eq!(HostTensor::load(GraphElem::I16, &[2, 2], &[12, 4], &mem), t);
        // A half: written and read back as the rounded value.
        let h = HostTensor::from_floats(GraphElem::F16, vec![1], vec![1.0 / 3.0]);
        let mut b = [0u8; 2];
        h.store(&[2], &mut b);
        assert_eq!(HostTensor::load(GraphElem::F16, &[1], &[2], &b).data, Data::Float(vec![round_float(GraphElem::F16, 1.0 / 3.0)]));
    }

    #[test]
    fn shape_operators_move_the_elements() {
        let x = HostTensor::from_ints(GraphElem::I32, vec![2, 3], vec![1, 2, 3, 4, 5, 6]);
        let tr = eval(60, &[&ints(GraphElem::I32, &[1, 0]), &x], &ty(GraphElem::I32, &[3, 2])).unwrap();
        assert_eq!(tr.ints(), vec![1, 4, 2, 5, 3, 6]);
        let sl = eval(58, &[&x, &ints(GraphElem::I32, &[0, 1]), &ints(GraphElem::I32, &[2, 2])], &ty(GraphElem::I32, &[2, 2])).unwrap();
        assert_eq!(sl.ints(), vec![2, 3, 5, 6]);
        let rv = eval(57, &[&scalar(GraphElem::I32, 1), &x], &ty(GraphElem::I32, &[2, 3])).unwrap();
        assert_eq!(rv.ints(), vec![3, 2, 1, 6, 5, 4]);
        let cc = eval(54, &[&scalar(GraphElem::I32, 0), &x, &x], &ty(GraphElem::I32, &[4, 3])).unwrap();
        assert_eq!(cc.ints()[6..9], [1, 2, 3]);
        let rd = eval(53, &[&scalar(GraphElem::I32, 1), &x], &ty(GraphElem::I32, &[2, 1])).unwrap();
        assert_eq!(rd.ints(), vec![6, 15]);
        let pd = eval(55, &[&x, &ints(GraphElem::I32, &[1, 0, 0, 1]), &scalar(GraphElem::I32, 9)], &ty(GraphElem::I32, &[3, 4])).unwrap();
        assert_eq!(pd.ints(), vec![9, 9, 9, 9, 1, 2, 3, 9, 4, 5, 6, 9]);
    }
}
