//! Long vectors of many components (SPV_EXT_long_vector, see `long_vectors.rs`): an instruction that acts on each component alone is
//! a loop here, not one scalar instruction per component. The rewrite leaves such an instruction as it is, with the array the vector
//! became for its result type; this runs the scalar instruction on one component of each operand. A vector of a thousand components
//! with its own copy of the instruction (and of the rounding of a narrow float after it) in every component takes the driver's
//! compiler most of a minute to build; the loop is the same code once.
use crate::spirv::spirv::{Instruction, Op};

use super::base::SpirvFrontend;
use super::ir::*;
use super::long_vectors::{lane_loop, lane_positions, lane_wise_glsl, LOOP_LANES};

/// Ids no module reaches: the scalars the body of a loop names.
const SYNTHETIC_IDS: u32 = 0xf000_0000;

impl SpirvFrontend {
    /// The loop that `ins` is when it acts on each component of long vectors of `LOOP_LANES` components or more (`false` for any
    /// other instruction, which the caller emits).
    pub(crate) fn emit_lane_loop(&mut self, ins: &Instruction) -> R<bool> {
        let w = &ins.w;
        let pos: Vec<usize> = match ins.op {
            Op::Bitcast => vec![2],
            Op::ExtInst if w.len() > 4 && self.ext_imports.get(&w[2]).is_some_and(|s| s == "GLSL.std.450") && lane_wise_glsl(w[3]) => (4..w.len()).collect(),
            op => match lane_positions(op) {
                Some(p) => p.to_vec(),
                None => return Ok(false),
            },
        };
        let Ok(SType::Array { elem, len: n }) = self.t(w[0]) else { return Ok(false) };
        let bytes = match self.t(elem) {
            Ok(SType::Float { width }) | Ok(SType::Int { width, .. }) => width / 8,
            _ => 4,
        };
        let loops = match ins.op {
            Op::Bitcast | Op::ExtInst => n >= i64::from(LOOP_LANES),
            op => n >= 0 && lane_loop(op, bytes, n as u32),
        };
        if !loops {
            return Ok(false);
        }
        let (rt, id) = (w[0], w[1]);
        let (res, i) = (self.tr.fresh("lv"), self.tr.fresh("li"));
        let mut scalar = w.to_vec();
        scalar[0] = elem;
        scalar[1] = self.lane_id();
        let result = scalar[1];
        // (An operand that is not a long vector stands for itself in every component.)
        let mut bound: Vec<(u32, u32)> = Vec::new();
        let words = scalar.len();
        for p in pos.into_iter().filter(|p| *p < words) {
            let v = w[p];
            let ot = self.type_of(v)?;
            let Ok(SType::Array { elem: oe, len }) = self.t(ot) else { continue };
            if len != n {
                continue;
            }
            if let Some(&(_, s)) = bound.iter().find(|(o, _)| *o == v) {
                scalar[p] = s;
                continue;
            }
            // (A variable: the component is read in place, where an array value would be copied to be indexed.)
            let (code, name, wt) = (self.operand_code(v)?, self.tr.fresh("ll"), self.wt(ot)?);
            self.emit(&format!("var {name}: {wt} = {code};"));
            let s = self.lane_id();
            self.result_types.insert(s, oe);
            self.values.insert(s, Val::Expr(format!("{name}[{i}]")));
            bound.push((v, s));
            scalar[p] = s;
        }
        let wt = self.wt(rt)?;
        self.emit(&format!("var {res}: {wt};"));
        self.emit(&format!("for (var {i} = 0u; {i} < {n}u; {i}++) {{"));
        let op = if ins.op == Op::VectorTimesScalar { Op::FMul } else { ins.op };
        self.emit_inst(&Instruction { op, w: scalar.into() })?;
        let r = self.operand_code(result)?;
        self.emit(&format!("{res}[{i}] = {r};"));
        self.emit("}");
        self.def(id, rt, &res)?;
        Ok(true)
    }

    /// A new id for a scalar of a loop body.
    fn lane_id(&mut self) -> u32 {
        self.lane_ids += 1;
        SYNTHETIC_IDS + self.lane_ids
    }
}
