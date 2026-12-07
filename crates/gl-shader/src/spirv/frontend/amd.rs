//! The shader extensions of AMD that have instructions of their own: `SPV_AMD_gcn_shader`, `SPV_AMD_shader_ballot` (its group
//! operations are the subgroup ones of `subgroup_int64.rs`), `SPV_AMD_shader_fragment_mask` and
//! `SPV_AMD_shader_explicit_vertex_parameter`.
use crate::spirv::spirv::{Dim, ImageOperands, Instruction, Op};
use crate::subgroup::emit_subgroup;
use crate::translator::symbols::EV;
use crate::types::{GType, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;
use super::subgroup_int64::wrap_err;

/// The face of a cube map a direction selects and the coordinates on it: (face, s, t) by the rules of the cube map lookup, with
/// `s` and `t` in 0 to 1 (`sc / |ma|` mapped from -1 to 1).
const CUBE_FACE: &str = "fn spvCubeFace(p: vec3<f32>) -> vec3<f32> {
  let a = abs(p);
  var face = 0.0f;
  var ma = a.x;
  var sc = 0.0f;
  var tc = 0.0f;
  if (a.x >= a.y && a.x >= a.z) {
    tc = -p.y;
    if (p.x >= 0.0f) { face = 0.0f; sc = -p.z; } else { face = 1.0f; sc = p.z; }
  } else if (a.y >= a.z) {
    ma = a.y;
    sc = p.x;
    if (p.y >= 0.0f) { face = 2.0f; tc = p.z; } else { face = 3.0f; tc = -p.z; }
  } else {
    ma = a.z;
    tc = -p.y;
    if (p.z >= 0.0f) { face = 4.0f; sc = p.x; } else { face = 5.0f; sc = -p.x; }
  }
  return vec3<f32>(face, 0.5f * (sc / ma) + 0.5f, 0.5f * (tc / ma) + 0.5f);
}";

/// The fragment mask of a pixel whose samples are not compressed: sample `i` is fragment `i`, four bits each.
const IDENTITY_MASK: u32 = 0x7654_3210;

impl SpirvFrontend {
    /// `SPV_AMD_shader_explicit_vertex_parameter`: `InterpolateAtVertexAMD` reads an input decorated `ExplicitInterpAMD` at the vertex of
    /// the primitive that its second operand numbers (the input holds the values of the three vertices, in the order the per-vertex
    /// inputs of `VK_KHR_fragment_shader_barycentric` have them: the provoking vertex first).
    pub(crate) fn emit_explicit_vertex(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id, n) = (w[0], w[1], w[3]);
        if n != 1 {
            return fail(format!("unsupported SPV_AMD_shader_explicit_vertex_parameter instruction {n}"));
        }
        let mut p = self.ptr_for(w[4], rt)?;
        let vertex = self.operand_code(w[5])?;
        // (The reference of the variable holds the first vertex's value: `name[0]`, and a member or element after it.)
        if !p.ref_.contains("[0]") {
            return fail("InterpolateAtVertexAMD of something that is not an input decorated ExplicitInterpAMD");
        }
        p.ref_ = p.ref_.replacen("[0]", &format!("[min(u32({vertex}), 2u)]"), 1);
        let value = self.load(&p)?;
        self.def(id, rt, &value)
    }

    /// `SPV_AMD_gcn_shader` (cube face index and coordinates, the time) and `SPV_AMD_shader_ballot` (swizzle, write, mbcnt).
    pub(crate) fn emit_amd_ext(&mut self, ins: &Instruction, set: &str) -> R<()> {
        let w = &ins.w;
        let (rt, id, n) = (w[0], w[1], w[3]);
        if set == "SPV_AMD_gcn_shader" {
            return match n {
                1 | 2 => {
                    if self.struct_done.insert("spvCubeFace".into()) {
                        self.struct_defs.push(CUBE_FACE.to_string());
                    }
                    let p = self.operand_code(w[4])?;
                    self.def(id, rt, &format!("spvCubeFace({p}){}", if n == 1 { ".x" } else { ".yz" }))
                }
                // The 64-bit counter of the shader clock.
                3 => {
                    let clock = self.tr.clock_function()?;
                    self.def(id, rt, &format!("{clock}()"))
                }
                _ => fail(format!("unsupported SPV_AMD_gcn_shader instruction {n}")),
            };
        }
        let lane = self.subgroup_builtin_var("gl_SubgroupInvocationID", "u32")?;
        let uint = GType::Scalar(ScalarKind::Uint);
        match n {
            // SwizzleInvocationsAMD / SwizzleInvocationsMaskedAMD: the data of another invocation, picked by the lane and a constant.
            1 | 2 => {
                let data = self.sg_ev(w[4])?;
                let index = if n == 1 {
                    let offset = self.operand_code(w[5])?;
                    format!("(({lane} & ~3u) | bitcast<vec4<u32>>({offset})[{lane} & 3u])")
                } else {
                    let mask = self.operand_code(w[5])?;
                    let m = self.tr.fresh("m");
                    self.emit(&format!("let {m} = bitcast<vec3<u32>>({mask});"));
                    format!("(({lane} & ~31u) | (((((({lane} & 31u) & {m}.x) | {m}.y) ^ {m}.z)) & 31u))")
                };
                let mut pre: Vec<String> = Vec::new();
                let r = emit_subgroup(&mut self.tr, "subgroupShuffle", &[data, EV::new(index, uint)], 0, &mut pre).map_err(|e| wrap_err("subgroupShuffle", e))?;
                for l in &pre {
                    self.emit(l);
                }
                let Some(r) = r else { return fail("unsupported subgroup operation subgroupShuffle") };
                let (want, got) = (self.wt(rt)?, self.tr.wgsl_type(&r.ty)?);
                let code = if want == got { r.code } else { format!("bitcast<{want}>({})", r.code) };
                self.def(id, rt, &code)
            }
            // WriteInvocationAMD: the value to write in the invocation of the index, the input's in every other.
            3 => {
                let (input, write, index) = (self.operand_code(w[4])?, self.operand_code(w[5])?, self.operand_code(w[6])?);
                self.def(id, rt, &format!("select({input}, {write}, {lane} == bitcast<u32>({index}))"))
            }
            // MbcntAMD: the bits of the 64-bit mask that are below the invocation's own (the mask is two words, low first).
            4 => {
                let mask = self.tr.fresh("mask");
                let operand = self.operand_code(w[4])?;
                self.emit(&format!("let {mask} = bitcast<vec2<u32>>({operand});"));
                let lo = format!("select(0xffffffffu, (1u << {lane}) - 1u, {lane} < 32u)");
                let hi = format!("select(0u, select(0xffffffffu, (1u << ({lane} - 32u)) - 1u, {lane} < 64u), {lane} >= 32u)");
                let code = format!("(countOneBits({mask}.x & {lo}) + countOneBits({mask}.y & {hi}))");
                let want = self.wt(rt)?;
                self.def(id, rt, &if want == "u32" { code } else { format!("bitcast<{want}>({code})") })
            }
            _ => fail(format!("unsupported SPV_AMD_shader_ballot instruction {n}")),
        }
    }

    /// `SPV_AMD_shader_fragment_mask`: the device keeps no compressed fragment masks, so the mask of a pixel says that each sample is
    /// its own fragment, and a fetch of fragment `i` is the fetch of sample `i`.
    pub(crate) fn emit_fragment_mask(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        if ins.op == Op::FragmentFetchAMD {
            // (A subpass input has no coordinate of its own: the fetch of one reads the pixel that the fragment shader shades.)
            let subpass = matches!(self.t(self.type_of(w[2])?)?, SType::Image { dim, .. } if dim == Dim::SubpassData);
            let op = if subpass { Op::ImageRead } else { Op::ImageFetch };
            let fetch = Instruction { op, w: vec![rt, id, w[2], w[3], ImageOperands::Sample, w[4]].into() };
            return self.emit_image(&fetch);
        }
        let wt = self.wt(rt)?;
        let signed = wt.contains("i32");
        let (one, zero) = if signed { (format!("{}i", IDENTITY_MASK as i32), "0i") } else { (format!("{IDENTITY_MASK:#x}u"), "0u") };
        let code = match self.comp_count(rt)? {
            1 => one,
            n => format!("{wt}({one}{})", format!(", {zero}").repeat(n as usize - 1)),
        };
        self.def(id, rt, &code)
    }
}
