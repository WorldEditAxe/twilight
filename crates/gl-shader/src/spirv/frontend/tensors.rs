//! Tensors (SPV_ARM_tensors). A tensor is a descriptor like a storage buffer: its elements are a raw block (see `raw.rs`; `globals_blocks.rs`
//! declares it, with the descriptor kind `Tensor`), and the sizes and byte strides of the tensor bound are words of a record the
//! embedder fills, which the code reads through two functions it declares for each variable:
//!
//! * `<var>_tdim(i)` is the size of the dimension `i`, and
//! * `<var>_tstr(i)` is the distance in bytes between two elements that differ by one in the dimension `i`.
//!
//! `OpLoad` of a tensor gives the pointer itself; the three instructions of the extension work on it:
//!
//! * `OpTensorReadARM` reads the element at the coordinates (an array of integers, one for each dimension), or, when the result is an
//!   array, the elements that follow it along the last dimension. An element outside the tensor reads as zero, or as the value of the
//!   `OutOfBoundsValueARM` operand.
//! * `OpTensorWriteARM` writes the same elements; those outside the tensor are not written.
//! * `OpTensorQuerySizeARM` is the size of a dimension (0 for one past the last).
//!
//! A dynamically indexed array of tensors is a switch over its elements (`emit_select`).
use crate::spirv::spirv::{Instruction, Op};

use super::base::SpirvFrontend;
use super::ir::*;
use super::raw::Sc;

/// The greatest rank of a tensor: its sizes and strides are twelve words, the record of a sampler.
pub(crate) const MAX_RANK: i64 = 6;

/// The most elements an instruction reads or writes along the last dimension.
const MAX_RUN: i64 = 256;

/// Tensor Operands.
const OPERAND_OUT_OF_BOUNDS_VALUE: u32 = 0x2;

/// The places of the elements an instruction on a tensor moves (see `tensor_bounds`).
struct Bounds {
    /// The byte offset of the first element, and the stride of the last dimension.
    off: String,
    stride: String,
    /// Whether the coordinates but the last are in the tensor, the last coordinate and the size of the last dimension.
    ok: String,
    last: String,
    dim: String,
}

impl Bounds {
    /// Whether the element `k` of the run is in the tensor.
    fn in_run(&self, k: i64) -> String {
        let Bounds { ok, last, dim, .. } = self;
        if k == 0 {
            format!("{ok} && {last} < {dim}")
        } else {
            format!("{ok} && {dim} > {k}u && {last} < {dim} - {k}u")
        }
    }
}

/// What an instruction on a tensor works on: the (unsigned) coordinates, and the elements along the last dimension.
struct Access {
    /// The coordinates as `u32` variables.
    coords: Vec<String>,
    /// The scalar type of the elements, and how many an instruction moves (`None`: one, not an array).
    elem: u32,
    run: Option<i64>,
}

impl SpirvFrontend {
    pub(crate) fn emit_tensor(&mut self, ins: &Instruction) -> R<bool> {
        match ins.op {
            Op::TensorReadARM => self.tensor_read(ins)?,
            Op::TensorWriteARM => self.tensor_write(ins)?,
            Op::TensorQuerySizeARM => self.tensor_query_size(ins)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The element type and the rank of the tensor `p` points to.
    fn tensor_shape(&self, p: &Ptr) -> R<(u32, u32)> {
        match self.t(p.ty)? {
            SType::Tensor { elem, rank } => Ok((elem, rank)),
            _ => fail("expected a tensor"),
        }
    }

    /// `body` for the tensor `p` points to; for each element of an array of tensors indexed at run time, in a `switch` on the index.
    fn tensor_each(&mut self, p: &Ptr, body: &mut dyn FnMut(&mut SpirvFrontend, &Ptr) -> R<()>) -> R<()> {
        if p.kind == PKind::Sel {
            return self.emit_select(p, &mut |fe, o| {
                body(fe, o)?;
                Ok(Vec::new())
            });
        }
        body(self, p)
    }

    /// The location in the raw block of a tensor of the element at `off` bytes (a `u32` expression).
    fn tensor_loc(p: &Ptr, off: &str) -> R<RawPtr> {
        match p.raw.as_deref() {
            Some(rp) if p.kind == PKind::Raw => {
                let mut q = rp.clone();
                q.off_c = None;
                q.off = format!("({} + {off})", rp.off);
                Ok(q)
            }
            _ => fail("internal: a tensor without a raw block"),
        }
    }

    /// The variable of the block of a tensor.
    fn tensor_var(p: &Ptr) -> R<String> {
        match p.raw.as_deref() {
            Some(rp) if p.kind == PKind::Raw => Ok(rp.var.clone()),
            _ => fail("internal: a tensor without a raw block"),
        }
    }

    /// The coordinates operand: an array of `rank` integers, as `u32` expressions (a negative coordinate is a very large one).
    fn tensor_coords(&mut self, id: u32, rank: u32) -> R<Vec<String>> {
        let ty = self.type_of(id)?;
        let SType::Array { elem, len } = self.t(ty)? else { return fail("the coordinates of a tensor are an array") };
        if len != i64::from(rank) {
            return fail(format!("the coordinates of a tensor of rank {rank} have {len} elements"));
        }
        let (bytes, sc) = self.scalar_info(elem)?;
        if bytes != 4 {
            return fail("tensor coordinates of 64 bits are not supported");
        }
        let code = self.operand_code(id)?;
        let n = self.tr.fresh("tc");
        self.emit(&format!("let {n} = {code};"));
        Ok((0..rank).map(|k| if sc == Sc::Sint { format!("bitcast<u32>({n}[{k}])") } else { format!("{n}[{k}]") }).collect())
    }

    /// The coordinates of an instruction and the elements it moves: the tensor operand `tensor`, the coordinates `coords`, and
    /// the type of the value read or written `value`.
    fn tensor_access(&mut self, tensor: &Ptr, coords: u32, value: u32) -> R<Access> {
        let (elem, rank) = self.tensor_shape(tensor)?;
        let coords = self.tensor_coords(coords, rank)?;
        let (run, vt) = match self.t(value)? {
            SType::Array { elem, len } => (Some(len), elem),
            _ => (None, value),
        };
        if run.is_some_and(|n| !(1..=MAX_RUN).contains(&n)) {
            return fail("unsupported length of the array of a tensor access");
        }
        // The values are of the element type (an unsigned or a signed integer of its width is the same bytes).
        let (a, b) = (self.scalar_info(elem)?, self.scalar_info(vt)?);
        let bool_elem = matches!(self.t(elem)?, SType::Bool);
        if !bool_elem && (a.0 != b.0 || (a.1 == Sc::Float) != (b.1 == Sc::Float)) {
            return fail("the value of a tensor access is not of the element type of the tensor");
        }
        Ok(Access { coords, elem: vt, run })
    }

    /// Declares whether the elements of the access are in the tensor `var`, and the byte offset of the first.
    fn tensor_bounds(&mut self, var: &str, a: &Access) -> Bounds {
        let rank = a.coords.len();
        let (ok, off) = (self.tr.fresh("tk"), self.tr.fresh("to"));
        let mut lead: Vec<String> = (0..rank - 1).map(|k| format!("{} < {var}_tdim({k}u)", a.coords[k])).collect();
        if lead.is_empty() {
            lead.push("true".to_string());
        }
        self.emit(&format!("let {ok} = {};", lead.join(" && ")));
        let terms: Vec<String> = (0..rank).map(|k| format!("{} * {var}_tstr({k}u)", a.coords[k])).collect();
        self.emit(&format!("let {off} = {};", terms.join(" + ")));
        Bounds { off, stride: format!("{var}_tstr({}u)", rank - 1), ok, last: a.coords[rank - 1].clone(), dim: format!("{var}_tdim({}u)", rank - 1) }
    }

    /// One element of a tensor, from `q`.
    fn tensor_elem_load(&mut self, q: &RawPtr, elem: u32) -> R<String> {
        if matches!(self.t(elem)?, SType::Bool) {
            return Ok(format!("((({}_ld({}) >> {}) & 0xffu) != 0u)", q.var, q.word(0), q.shift(0)));
        }
        self.raw_scalar_load(q, elem)
    }

    /// The statements that store `v` to the element at `q`.
    fn tensor_elem_store(&mut self, q: &RawPtr, elem: u32, v: &str) -> R<Vec<String>> {
        let mut out = Vec::new();
        if matches!(self.t(elem)?, SType::Bool) {
            let (var, word, shift) = (&q.var, q.word(0), q.shift(0));
            out.push(format!("{var}_and({word}, ~(0xffu << {shift}));"));
            out.push(format!("{var}_or({word}, select(0u, 1u, {v}) << {shift});"));
        } else {
            self.raw_scalar_store(q, elem, v, &mut out)?;
        }
        Ok(out)
    }

    /// The `OutOfBoundsValueARM` operand of the tensor operands `w[at..]`, when they have it.
    fn tensor_oob(&mut self, w: &[u32], at: usize) -> R<Option<String>> {
        // (The mask is a literal; the values it names follow.)
        let Some(&mask) = w.get(at) else { return Ok(None) };
        if mask & OPERAND_OUT_OF_BOUNDS_VALUE == 0 {
            return Ok(None);
        }
        let Some(&v) = w.get(at + 1) else { return fail("OutOfBoundsValueARM without a value") };
        Ok(Some(self.operand_code(v)?))
    }

    fn tensor_read(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let tensor = self.ptr_of(w[2])?;
        let a = self.tensor_access(&tensor, w[3], rt)?;
        let oob = self.tensor_oob(w, 4)?;
        let ty = self.wt(rt)?;
        let et = self.wt(a.elem)?;
        let fill = oob.unwrap_or_else(|| format!("{et}()"));
        let r = self.tr.fresh("tr");
        match a.run {
            Some(n) => {
                let fills = vec![fill; n as usize].join(", ");
                self.emit(&format!("var {r} = {ty}({fills});"));
            }
            None => self.emit(&format!("var {r} = {fill};")),
        }
        self.tensor_each(&tensor, &mut |fe, p| {
            let var = Self::tensor_var(p)?;
            let b = fe.tensor_bounds(&var, &a);
            for k in 0..a.run.unwrap_or(1) {
                let q = Self::tensor_loc(p, &format!("({} + {k}u * {})", b.off, b.stride))?;
                fe.emit(&format!("if ({}) {{", b.in_run(k)));
                let v = fe.tensor_elem_load(&q, a.elem)?;
                match a.run {
                    Some(_) => fe.emit(&format!("  {r}[{k}] = {v};")),
                    None => fe.emit(&format!("  {r} = {v};")),
                }
                fe.emit("}");
            }
            Ok(())
        })?;
        self.def(id, rt, &r)
    }

    fn tensor_write(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let tensor = self.ptr_of(w[0])?;
        let vt = self.type_of(w[2])?;
        let a = self.tensor_access(&tensor, w[1], vt)?;
        let value = self.operand_code(w[2])?;
        let value = {
            let n = self.tr.fresh("tv");
            self.emit(&format!("let {n} = {value};"));
            n
        };
        self.tensor_each(&tensor, &mut |fe, p| {
            if let Some(b) = &p.block {
                b.borrow_mut().written = true;
            }
            let var = Self::tensor_var(p)?;
            let b = fe.tensor_bounds(&var, &a);
            for k in 0..a.run.unwrap_or(1) {
                let q = Self::tensor_loc(p, &format!("({} + {k}u * {})", b.off, b.stride))?;
                fe.emit(&format!("if ({}) {{", b.in_run(k)));
                let v = if a.run.is_some() { format!("{value}[{k}]") } else { value.clone() };
                for l in fe.tensor_elem_store(&q, a.elem, &v)? {
                    fe.emit(&format!("  {l}"));
                }
                fe.emit("}");
            }
            Ok(())
        })
    }

    fn tensor_query_size(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let tensor = self.ptr_of(w[2])?;
        let (_, rank) = self.tensor_shape(&tensor)?;
        let dim = self.as_kind(w[3], crate::types::ScalarKind::Uint)?;
        let dim = {
            let n = self.tr.fresh("td");
            self.emit(&format!("let {n} = {dim};"));
            n
        };
        let r = self.tr.fresh("ts");
        self.emit(&format!("var {r} = 0u;"));
        self.tensor_each(&tensor, &mut |fe, p| {
            let var = Self::tensor_var(p)?;
            fe.emit(&format!("if ({dim} < {rank}u) {{ {r} = {var}_tdim({dim}); }}"));
            Ok(())
        })?;
        self.def(id, rt, &r)
    }
}
