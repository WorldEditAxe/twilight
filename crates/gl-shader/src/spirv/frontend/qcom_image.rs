//! Image processing (SPV_QCOM_image_processing, SPV_QCOM_image_processing2): weight image sampling, box filter sampling and block
//! matching. The operations have no WebGPU counterpart: each is a loop over the texels it combines, which reads them with
//! `textureLoad`.
//!
//! * `OpImageSampleWeightedQCOM` (the texels under a filter, each times the weight the weight image holds for the phase of the
//!   coordinate), `OpImageBoxFilterQCOM` (the average of the texels under a box of fractional size, weighted by how much of them the
//!   box covers) and `OpImageBlockMatch{SSD,SAD}QCOM` (the sum of the squared or absolute differences between a block of the target
//!   image and one of the reference image);
//! * `OpImageBlockMatchWindow{SSD,SAD}QCOM` (the block match for each position of a window of the target image, the least or the
//!   greatest one and where it is) and `OpImageBlockMatchGather{SSD,SAD}QCOM` (the block matches at four positions in a row).
//!
//! What the sampler and the view say comes from the sampler state record of the pair (the descriptors of the image and the
//! sampler): the address modes (clamp to edge or to border, or the others the loops take), the reduction mode (the weighted average,
//! or the least or the greatest texel), unnormalized coordinates, the format having no alpha, and the view's swizzle, which the
//! result takes. The filter of a weight view and the search window of a sampler are in the record word at byte 40 (`l.z`, see the
//! Vulkan engine's `image_processing` module for the layout).
//!
//! The texels are read as the texture holds them: a texel of a format without alpha has one there; the block matching does not
//! substitute components, so its result gets the format's missing components (and the swizzle of the target image's view) as the
//! last step, as the specification says.
use crate::spirv::spirv::{Instruction, Op};
use crate::translator::symbols::Handle;
use crate::types::{GType, SamplerDim};

use super::base::SpirvFrontend;
use super::ir::*;

// (The record flags the templates read: 8 the swizzle applies, 1024 unnormalized coordinates, bits 20 and 21 the reduction mode (1 the
// least, 2 the greatest texel), 262144 the format has no alpha; the wrap word has two bits for each axis. See the Vulkan engine's
// `sampler_state`.)

/// The index of the texel `i` of an axis of `n` texels under the wrap mode `m` (0 repeat, 1 clamp to edge, 2 mirrored repeat,
/// 3 clamp to border), or -1 for a texel of the border.
const IDX: &str = "fn _w_qc_idx(i: i32, n: i32, m: i32) -> i32 {
  if (i >= 0 && i < n) { return i; }
  if (m == 3) { return -1; }
  if (m == 0) { return ((i % n) + n) % n; }
  if (m == 2) {
    let p = ((i % (2 * n)) + 2 * n) % (2 * n);
    return select(p, 2 * n - 1 - p, p >= n);
  }
  return clamp(i, 0, n - 1);
}";

/// The result of an operation: a format without alpha has one in it (the components a format lacks are the texture's zeros), and
/// the swizzle of the view applies (see the sampler state's swizzle word).
const FIN: &str = "fn _w_qc_fin(v: vec4<f32>, st: _WSmpState, one: bool) -> vec4<f32> {
  var r = v;
  if (one && (st.p.y & 262144) != 0) { r.w = 1.0f; }
  if ((st.p.y & 8) != 0) {
    let s = st.p.x;
    let c = array<f32, 6>(r.x, r.y, r.z, r.w, 0.0f, 1.0f);
    let q = vec4<f32>(c[s & 7], c[(s >> 3) & 7], c[(s >> 6) & 7], c[(s >> 9) & 7]);
    let m = select(q, max(q, vec4<f32>(-1.0f)), (s & 4096) != 0);
    r = select(m, max(m, vec4<f32>(0.0f)), (s & 8192) != 0);
  }
  return r;
}";

/// Expands the `@NAME@` markers of `template` (once: what a value holds is not expanded again).
fn expand(template: &str, vars: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len() * 2);
    let mut rest = template;
    while let Some(at) = rest.find('@') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        match after.find('@') {
            Some(end) if vars.iter().any(|(k, _)| *k == &after[..end]) => {
                let key = &after[..end];
                out.push_str(vars.iter().find(|(k, _)| *k == key).map(|(_, v)| *v).unwrap_or(""));
                rest = &after[end + 1..];
            }
            _ => {
                out.push('@');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The texel `@P@t` of the texture `@TEX@` at `(@P@jx, @P@jy)` (zeros in the border, but the one of a format without alpha).
const TEXEL: &str = "    var @P@t = vec4<f32>(0.0f, 0.0f, 0.0f, select(0.0f, 1.0f, (@P@s.p.y & 262144) != 0));
    if (@P@jx >= 0 && @P@jy >= 0) {
      @P@t = textureLoad(@TEX@, vec2<i32>(@P@jx, @P@jy), 0i);
      if ((@P@s.p.y & 262144) != 0) { @P@t.w = 1.0f; }
    }
";

/// The box filter: the texels under the box, each times the part of it the box covers.
const BOX: &str = "let @P@s = @ST@;
let @P@d = vec2<i32>(textureDimensions(@TEX@));
let @P@c = vec2<f32>(@COORD@);
let @P@u = select(@P@c * vec2<f32>(@P@d), @P@c, (@P@s.p.y & 1024) != 0);
let @P@b = vec2<f32>(@BOX@);
let @P@o = @P@u - @P@b * 0.5f;
let @P@i = vec2<i32>(floor(@P@o));
let @P@sf = floor(fract(@P@o) * 256.0f) / 256.0f;
let @P@ef = floor(fract(@P@sf + @P@b) * 256.0f) / 256.0f;
let @P@n = clamp(vec2<i32>(ceil(@P@sf + @P@b)), vec2<i32>(0), vec2<i32>(65));
let @P@r = (@P@s.p.y >> 20) & 3;
var @P@sum = vec4<f32>(0.0f);
var @P@mn = vec4<f32>(3.0e38f);
var @P@mx = vec4<f32>(-3.0e38f);
for (var @P@y = 0; @P@y < @P@n.y; @P@y++) {
  let @P@jy = _w_qc_idx(@P@i.y + @P@y, @P@d.y, (@P@s.p.w >> 2) & 3);
  let @P@wy = select(select(1.0f, @P@ef.y, @P@y == @P@n.y - 1 && @P@ef.y != 0.0f), 1.0f - @P@sf.y, @P@y == 0);
  for (var @P@x = 0; @P@x < @P@n.x; @P@x++) {
    let @P@jx = _w_qc_idx(@P@i.x + @P@x, @P@d.x, @P@s.p.w & 3);
    let @P@wx = select(select(1.0f, @P@ef.x, @P@x == @P@n.x - 1 && @P@ef.x != 0.0f), 1.0f - @P@sf.x, @P@x == 0);
@TEXEL@    @P@sum = @P@sum + @P@t * (@P@wx * @P@wy);
    @P@mn = min(@P@mn, @P@t);
    @P@mx = max(@P@mx, @P@t);
  }
}
var @P@v = @P@sum / (@P@b.x * @P@b.y);
if (@P@r == 1) { @P@v = @P@mn; }
if (@P@r == 2) { @P@v = @P@mx; }
let @P@out = _w_qc_fin(@P@v, @P@s, true);
";

/// Weight image sampling: the texels under the filter, each times the weight of its place in the kernel of the phase.
const WEIGHTED: &str = "let @P@s = @ST@;
let @P@ws = @WST@;
let @P@d = vec2<i32>(textureDimensions(@TEX@));
let @P@c = vec2<f32>(@COORD@);
let @P@u = select(@P@c * vec2<f32>(@P@d), @P@c, (@P@s.p.y & 1024) != 0);
let @P@q0 = bitcast<u32>(@P@ws.l.z);
let @P@q = (@P@q0 & 0x7FFFFFu) | (((@P@q0 >> 24u) & 0x3Fu) << 23u);
let @P@fc = vec2<i32>(i32(@P@q & 63u), i32((@P@q >> 6u) & 63u));
let @P@fs = vec2<i32>(i32((@P@q >> 12u) & 63u) + 1, i32((@P@q >> 18u) & 63u) + 1);
let @P@pc = 1i << ((@P@q >> 24u) & 7u);
let @P@i = vec2<i32>(floor(@P@u - vec2<f32>(@P@fc)));
let @P@ph = clamp(vec2<i32>(floor(fract(@P@u - vec2<f32>(0.5f)) * f32(@P@pc))), vec2<i32>(0), vec2<i32>(@P@pc - 1));
let @P@r = (@P@s.p.y >> 20) & 3;
var @P@sum = vec4<f32>(0.0f);
var @P@mn = vec4<f32>(3.0e38f);
var @P@mx = vec4<f32>(-3.0e38f);
for (var @P@y = 0; @P@y < @P@fs.y; @P@y++) {
  let @P@jy = _w_qc_idx(@P@i.y + @P@y, @P@d.y, (@P@s.p.w >> 2) & 3);
  for (var @P@x = 0; @P@x < @P@fs.x; @P@x++) {
    let @P@jx = _w_qc_idx(@P@i.x + @P@x, @P@d.x, @P@s.p.w & 3);
@TEXEL@@WEIGHT@    @P@sum = @P@sum + @P@t * @P@w;
    if (@P@w != 0.0f) {
      @P@mn = min(@P@mn, @P@t * @P@w);
      @P@mx = max(@P@mx, @P@t * @P@w);
    }
  }
}
var @P@v = @P@sum;
if (@P@r == 1) { @P@v = select(vec4<f32>(0.0f), @P@mn, @P@mn < vec4<f32>(3.0e38f)); }
if (@P@r == 2) { @P@v = select(vec4<f32>(0.0f), @P@mx, @P@mx > vec4<f32>(-3.0e38f)); }
let @P@out = _w_qc_fin(@P@v, @P@s, false);
";

/// The weight of a texel of a 2D kernel (a layer of a 2D array for each phase) ...
const WEIGHT_2D: &str = "    let @P@w = textureLoad(@WTEX@, vec2<i32>(@P@x, @P@y), @P@ph.y * @P@pc + @P@ph.x, 0i).x;
";

/// ... and of a separable one (the horizontal weights in the first layer of a 1D array, the vertical ones in the second, in groups
/// of four by phase).
const WEIGHT_1D: &str = "    let @P@kx = @P@pc * 4 * (@P@x / 4) + @P@ph.x * 4 + (@P@x % 4);
    let @P@ky = @P@pc * 4 * (@P@y / 4) + @P@ph.y * 4 + (@P@y % 4);
    let @P@w = textureLoad(@WTEX@, vec2<i32>(@P@kx, 0i), 0i, 0i).x * textureLoad(@WTEX@, vec2<i32>(@P@ky, 0i), 1i, 0i).x;
";

/// The setup of the block matching operations: the states, the sizes and the coordinates of the blocks.
const MATCH_SETUP: &str = "let @P@ts = @TST@;
let @P@td = vec2<i32>(textureDimensions(@TTEX@));
let @P@tc = vec2<i32>(@TCOORD@);
let @P@rc = vec2<i32>(@RCOORD@);
let @P@bs = clamp(vec2<i32>(@BSIZE@), vec2<i32>(0), vec2<i32>(256));
let @P@r = (@P@ts.p.y >> 20) & 3;
";

/// The metric `@P@v` of the blocks at `@TC@` (the target's) and `@P@rc` (the reference's): the sum, the least or the greatest of
/// the differences (or of their squares).
const MATCH: &str = "var @P@sum = vec4<f32>(0.0f);
var @P@mn = vec4<f32>(3.0e38f);
var @P@mx = vec4<f32>(0.0f);
for (var @P@y = 0; @P@y < @P@bs.y; @P@y++) {
  let @P@jy = _w_qc_idx(@TC@.y + @P@y, @P@td.y, (@P@ts.p.w >> 2) & 3);
  for (var @P@x = 0; @P@x < @P@bs.x; @P@x++) {
    let @P@jx = _w_qc_idx(@TC@.x + @P@x, @P@td.x, @P@ts.p.w & 3);
    var @P@t = vec4<f32>(0.0f);
    if (@P@jx >= 0 && @P@jy >= 0) { @P@t = textureLoad(@TTEX@, vec2<i32>(@P@jx, @P@jy), 0i); }
    let @P@e = abs(textureLoad(@RTEX@, @P@rc + vec2<i32>(@P@x, @P@y), 0i) - @P@t);
    @P@sum = @P@sum + @SQUARE@;
    @P@mn = min(@P@mn, @P@e);
    @P@mx = max(@P@mx, @P@e);
  }
}
var @P@v = @P@sum;
if (@P@r == 1) { @P@v = @MN@; }
if (@P@r == 2) { @P@v = @MX@; }
";

impl SpirvFrontend {
    pub(crate) fn emit_qcom_image(&mut self, ins: &Instruction) -> R<bool> {
        match ins.op {
            Op::ImageBoxFilterQCOM => self.qcom_box_filter(ins)?,
            Op::ImageSampleWeightedQCOM => self.qcom_weighted(ins)?,
            Op::ImageBlockMatchSSDQCOM | Op::ImageBlockMatchSADQCOM => self.qcom_block_match(ins, Match::Block)?,
            Op::ImageBlockMatchWindowSSDQCOM | Op::ImageBlockMatchWindowSADQCOM => self.qcom_block_match(ins, Match::Window)?,
            Op::ImageBlockMatchGatherSSDQCOM | Op::ImageBlockMatchGatherSADQCOM => self.qcom_block_match(ins, Match::Gather)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The texture and the state record of the sampled image `id` (one texture: an array of them indexed at run time is not
    /// supported by these operations, which the specification does not allow either).
    fn qcom_image(&mut self, id: u32) -> R<(Handle, GType, String)> {
        let h = self.handle_of(id)?;
        if h.handles.len() != 1 || h.dyn_.is_some() {
            return fail("an image processing operation takes one image, not an array of images indexed at run time");
        }
        let handle = h.handles[0].clone();
        let Some(state) = self.tr.sampler_pair_state(&handle.tex, &handle.smp) else {
            return fail("an image processing operation takes an image of a binding, not of a function parameter");
        };
        self.tr.helper("_w_qc_idx", IDX);
        self.tr.helper("_w_qc_fin", FIN);
        Ok((handle, h.gt, state))
    }

    fn qcom_box_filter(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (tex, _, state) = self.qcom_image(w[2])?;
        let (coord, size) = (self.operand_code(w[3])?, self.operand_code(w[4])?);
        let p = self.tr.fresh("qb");
        let texel = expand(TEXEL, &[("P", &p), ("TEX", &tex.tex)]);
        let code = expand(BOX, &[("P", &p), ("ST", &state), ("TEX", &tex.tex), ("COORD", &coord), ("BOX", &size), ("TEXEL", &texel)]);
        self.emit(code.trim_end());
        self.def(id, rt, &format!("{p}out"))
    }

    fn qcom_weighted(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (tex, _, state) = self.qcom_image(w[2])?;
        let coord = self.operand_code(w[3])?;
        let (weights, weights_gt, weights_state) = self.qcom_image(w[4])?;
        // A 2D array of weights is a 2D kernel for each phase, a 1D array (of two layers) is a separable kernel.
        let separable = matches!(&weights_gt, GType::Sampler(s) if s.dim == SamplerDim::D1);
        let p = self.tr.fresh("qw");
        let texel = expand(TEXEL, &[("P", &p), ("TEX", &tex.tex)]);
        let weight = expand(if separable { WEIGHT_1D } else { WEIGHT_2D }, &[("P", &p), ("WTEX", &weights.tex)]);
        let code = expand(
            WEIGHTED,
            &[("P", &p), ("ST", &state), ("WST", &weights_state), ("TEX", &tex.tex), ("COORD", &coord), ("TEXEL", &texel), ("WEIGHT", &weight)],
        );
        self.emit(code.trim_end());
        self.def(id, rt, &format!("{p}out"))
    }

    fn qcom_block_match(&mut self, ins: &Instruction, kind: Match) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let ssd = matches!(ins.op, Op::ImageBlockMatchSSDQCOM | Op::ImageBlockMatchWindowSSDQCOM | Op::ImageBlockMatchGatherSSDQCOM);
        // (The state of the target is the one that counts: the address modes and the reduction are the sampler's, and the swizzle of
        // the reference image's view is ignored.)
        let (target, _, state) = self.qcom_image(w[2])?;
        let (tcoord, reference, rcoord, size) = (self.operand_code(w[3])?, self.qcom_image(w[4])?.0, self.operand_code(w[5])?, self.operand_code(w[6])?);
        let p = self.tr.fresh("qm");
        let (square, mn, mx) = if ssd {
            (format!("{p}e * {p}e"), format!("{p}mn * {p}mn"), format!("{p}mx * {p}mx"))
        } else {
            (format!("{p}e"), format!("{p}mn"), format!("{p}mx"))
        };
        let tc = format!("{p}tc");
        let matched = |tc: &str| {
            expand(
                MATCH,
                &[("P", &p), ("TC", tc), ("TTEX", &target.tex), ("RTEX", &reference.tex), ("SQUARE", &square), ("MN", &mn), ("MX", &mx)],
            )
        };
        let setup = expand(MATCH_SETUP, &[("P", &p), ("TST", &state), ("TTEX", &target.tex), ("TCOORD", &tcoord), ("RCOORD", &rcoord), ("BSIZE", &size)]);
        let mut code = setup;
        match kind {
            Match::Block => {
                code.push_str(&matched(&tc));
                code.push_str(&format!("let {p}out = _w_qc_fin({p}v, {p}ts, true);\n"));
            }
            // The least or the greatest metric of the window, and where it is (the first one the loop meets): the window is the
            // sampler's, from the record word.
            Match::Window => {
                code.push_str(&expand(
                    "let @P@q0 = bitcast<u32>(@P@ts.l.z);
let @P@q = (@P@q0 & 0x7FFFFFu) | (((@P@q0 >> 24u) & 0x3Fu) << 23u);
let @P@win = vec2<i32>(i32(@P@q & 63u) + 1, i32((@P@q >> 6u) & 63u) + 1);
let @P@big = ((@P@q >> 12u) & 1u) != 0u;
var @P@best = select(3.0e38f, -3.0e38f, @P@big);
var @P@at = vec2<i32>(0);
for (var @P@wx = 0; @P@wx < @P@win.x; @P@wx++) {
  for (var @P@wy = 0; @P@wy < @P@win.y; @P@wy++) {
    let @P@wc = @P@tc + vec2<i32>(@P@wx, @P@wy);
",
                    &[("P", &p)],
                ));
                code.push_str(&matched(&format!("{p}wc")));
                code.push_str(&expand(
                    "    let @P@m = @P@v.x;
    if (select((@P@m < @P@best), (@P@m > @P@best), @P@big)) {
      @P@best = @P@m;
      @P@at = vec2<i32>(@P@wx, @P@wy);
    }
  }
}
let @P@out = vec4<f32>(@P@best, f32(@P@at.x), f32(@P@at.y), 0.0f);
",
                    &[("P", &p)],
                ));
            }
            // The first component of the metric at four positions in a row.
            Match::Gather => {
                code.push_str(&expand("var @P@out = vec4<f32>(0.0f);\nfor (var @P@k = 0; @P@k < 4; @P@k++) {\n  let @P@gc = @P@tc + vec2<i32>(@P@k, 0);\n", &[("P", &p)]));
                code.push_str(&matched(&format!("{p}gc")));
                code.push_str(&expand("  @P@out[@P@k] = @P@v.x;\n}\n", &[("P", &p)]));
            }
        }
        self.emit(code.trim_end());
        self.def(id, rt, &format!("{p}out"))
    }
}

/// Which of the block matching operations.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Match {
    Block,
    Window,
    Gather,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_replaces_each_marker_once() {
        assert_eq!(expand("a @X@ b @Y@ @X@", &[("X", "1"), ("Y", "@X@")]), "a 1 b @X@ 1");
        // A lone @ and unknown markers stay.
        assert_eq!(expand("vk_state.smp[0u/*@smp:t*/] @Z@", &[("X", "1")]), "vk_state.smp[0u/*@smp:t*/] @Z@");
    }

    #[test]
    fn the_templates_use_only_known_markers() {
        let known = ["P", "ST", "WST", "TEX", "WTEX", "COORD", "BOX", "TEXEL", "WEIGHT", "TST", "TTEX", "RTEX", "TCOORD", "RCOORD", "BSIZE", "TC", "SQUARE", "MN", "MX"];
        for t in [TEXEL, BOX, WEIGHTED, WEIGHT_1D, WEIGHT_2D, MATCH_SETUP, MATCH] {
            let mut rest = t;
            while let Some(at) = rest.find('@') {
                let after = &rest[at + 1..];
                let end = after.find('@').expect("a marker is closed");
                assert!(known.contains(&&after[..end]), "{}", &after[..end]);
                rest = &after[end + 1..];
            }
        }
    }
}
