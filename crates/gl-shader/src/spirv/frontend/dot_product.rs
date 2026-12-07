//! SPV_KHR_integer_dot_product: OpSDot, OpUDot, OpSUDot and their saturating accumulating forms. The components are
//! 32-bit in WGSL whatever their SPIR-V width, so a dot product is a sum of component products, and the packed 4x8-bit
//! form takes its bytes out with `extractBits`.

use crate::spirv::spirv::{Instruction, Op};
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;

impl SpirvFrontend {
    pub(crate) fn emit_dot_product(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let op = ins.op;
        let saturating = matches!(op, Op::SDotAccSat | Op::UDotAccSat | Op::SUDotAccSat);
        // Signedness of the two operands.
        let (a_signed, b_signed) = match op {
            Op::SDot | Op::SDotAccSat => (true, true),
            Op::UDot | Op::UDotAccSat => (false, false),
            _ => (true, false),
        };
        let result_signed = a_signed || b_signed;
        let kind = |signed: bool| if signed { ScalarKind::Int } else { ScalarKind::Uint };
        let (ty, zero) = if result_signed { ("i32", "0i") } else { ("u32", "0u") };

        let packed = !matches!(self.t(self.type_of(w[2])?)?, SType::Vector { .. });
        let mut terms = Vec::new();
        if packed {
            let (a, b) = (self.as_kind(w[2], kind(a_signed))?, self.as_kind(w[3], kind(b_signed))?);
            let (x, y) = (self.tr.fresh("d"), self.tr.fresh("d"));
            self.emit(&format!("let {x} = {a};"));
            self.emit(&format!("let {y} = {b};"));
            for k in 0..4 {
                let (ca, cb) = (format!("extractBits({x}, {}u, 8u)", k * 8), format!("extractBits({y}, {}u, 8u)", k * 8));
                terms.push(format!("{} * {}", as_type(&ca, a_signed, result_signed), as_type(&cb, b_signed, result_signed)));
            }
        } else {
            let SType::Vector { n, .. } = self.t(self.type_of(w[2])?)? else { return fail("a dot product of non-vectors") };
            let (a, b) = (self.as_kind(w[2], kind(a_signed))?, self.as_kind(w[3], kind(b_signed))?);
            let (x, y) = (self.tr.fresh("d"), self.tr.fresh("d"));
            self.emit(&format!("let {x} = {a};"));
            self.emit(&format!("let {y} = {b};"));
            for k in 0..n as usize {
                let (ca, cb) = (format!("{x}.{}", swz(k)), format!("{y}.{}", swz(k)));
                terms.push(format!("{} * {}", as_type(&ca, a_signed, result_signed), as_type(&cb, b_signed, result_signed)));
            }
        }
        let sum = self.tr.fresh("d");
        self.emit(&format!("let {sum}: {ty} = {zero} + {};", terms.iter().map(|t| format!("({t})")).collect::<Vec<_>>().join(" + ")));
        // A result of 8 or 16 bits wraps to them, and saturates at their limits.
        let bits = self.narrow_bits(rt).unwrap_or(32);
        if !saturating {
            let wrapped = if bits < 32 { self.normalize_narrow(rt, &sum) } else { sum };
            return self.def(id, rt, &wrapped);
        }
        let acc = self.tr.fresh("d");
        let acc_code = self.as_kind(w[4], kind(result_signed))?;
        self.emit(&format!("let {acc}: {ty} = {acc_code};"));
        let r = self.tr.fresh("d");
        self.emit(&format!("let {r}: {ty} = {sum} + {acc};"));
        let code = if result_signed {
            let word = format!("select(select({r}, 2147483647i, ({sum} > 0i) & ({r} < {acc})), (-2147483647i - 1i), ({sum} < 0i) & ({r} > {acc}))");
            if bits < 32 { format!("clamp({word}, {}i, {}i)", -(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) } else { word }
        } else {
            let word = format!("select({r}, 4294967295u, {r} < {sum})");
            if bits < 32 { format!("min({word}, {}u)", (1u64 << bits) - 1) } else { word }
        };
        self.def(id, rt, &code)
    }
}

/// `value` (an i32 or u32 by `from_signed`) as the type of the result.
fn as_type(value: &str, from_signed: bool, to_signed: bool) -> String {
    match (from_signed, to_signed) {
        (true, false) => format!("bitcast<u32>({value})"),
        (false, true) => format!("bitcast<i32>({value})"),
        _ => value.to_string(),
    }
}
