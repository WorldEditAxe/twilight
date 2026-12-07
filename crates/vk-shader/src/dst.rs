//! What a fragment shader reads of the attachments it renders to: the depth bounds test, the logical operations and the
//! advanced blend operations, none of which WebGPU has.
//!
//! The engine copies the attachments a draw needs before it (a texture cannot be an attachment and sampled in one pass) and
//! binds the copies; the fragment module reads the destination of its pixel from them. The depth bounds test discards the
//! fragments whose stored depth is outside the bounds, before the shader runs; the color outputs are replaced by the result of
//! the operation on them and the destination after the shader (the pipeline's own blend is off for those targets).
//!
//! The state buffer's [`DST_OFFSET`] block says what the draw does: word 0 holds [`DST_BOUNDS_ON`], words 1 and 2 the bounds
//! (as `f32` bits) and the word of the color output at location `n` is at `DST_COLOR_WORD + n`.
//!
//! A shader with post-depth coverage (`PostDepthCoverage`) finds the depth and the stencil of all the samples of its pixel in
//! copies with a layer for each (the textures of a tile read): a multisampled image is drawn one sample at a time, and the
//! invocation of a sample tests the others against the early tests of the draw (words from [`DST_EARLY_WORD`]).

use std::fmt::Write;

use crate::{tile_var, SampleKind, TileTarget, DISCARD_EXCLUSIVE_SCISSOR, EXCLUSIVE_SCISSOR_WORD, DST_COLOR_WORD, DST_EARLY_BITS_SHIFT, DST_EARLY_DEPTH, DST_EARLY_OP_SHIFT, DST_EARLY_STENCIL, DST_EARLY_WORD, DST_STENCIL_WORD, MAX_DISCARD_RECTANGLES};

/// A bit of the word of a color output: the advanced blend operation, as the offset of the operation from
/// `VK_BLEND_OP_ZERO_EXT` plus one (0: none).
pub const DST_BLEND_OP_MASK: u32 = 0xff;
/// The overlap mode (`VkBlendOverlapEXT`) is held in the two bits from here.
pub const DST_OVERLAP_SHIFT: u32 = 8;
pub const DST_SRC_PREMULTIPLIED: u32 = 1 << 10;
pub const DST_DST_PREMULTIPLIED: u32 = 1 << 11;
/// The output goes through the logical operation held in the four bits from [`DST_LOGIC_OP_SHIFT`].
pub const DST_LOGIC_ON: u32 = 1 << 12;
pub const DST_LOGIC_OP_SHIFT: u32 = 16;
/// Word 0 of the block: the depth bounds test is on.
pub const DST_BOUNDS_ON: u32 = 1;

/// How the stored values of a color attachment convert to the numbers of the operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DstClass {
    /// Floating point (also sRGB, which is blended in linear space): only the advanced blend operations apply.
    Float,
    /// Normalized: both apply (a logical operation works on the stored bits).
    Unorm,
    Snorm,
    /// Whole numbers: only the logical operations apply.
    Int,
}

/// A color attachment the fragment module reads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DstColor {
    /// The fragment output location the attachment is written through.
    pub location: u32,
    /// The `(group, binding)` of the texture that holds the destination.
    pub texture: (u32, u32),
    /// The sample type of the texture.
    pub kind: SampleKind,
    pub class: DstClass,
    /// The bits of each channel of the stored format.
    pub bits: [u8; 4],
}

/// The attachments of the draws a fragment module reads (the plan of the pipeline: a draw says in the state buffer which of them
/// it uses).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct DstReads {
    /// The `(group, binding)` of the depth texture (a `texture_depth_2d`), for the depth bounds test and the early depth test.
    pub depth: Option<(u32, u32)>,
    /// The `(group, binding)` of the stencil texture (a `texture_2d<u32>`), for the early stencil test.
    pub stencil: Option<(u32, u32)>,
    /// The module makes the early depth and stencil tests of the draw (the words [`DST_EARLY_WORD`] on) before its body runs: it discards
    /// the fragments the tests, run against the attachments as the draw found them, would have stopped. The effects of a shader that
    /// declares `EarlyFragmentTests` (or `EarlyAndLateFragmentTestsAMD`) are not made for those fragments.
    pub early: bool,
    /// The module works out the coverage the fragment shader reads after the depth and stencil tests (`PostDepthCoverage`): of the other
    /// samples of the pixel it keeps those that pass the draw's early tests (the words [`DST_EARLY_WORD`] on) against the depth and the
    /// stencil of that sample, which the `tile` textures of the depth and the stencil hold (a layer for each sample).
    pub post_depth: bool,
    pub colors: Vec<DstColor>,
    /// The copies the shader reads the attachments it names as tile images from (`VK_EXT_shader_tile_image`).
    pub tile: Vec<TileTexture>,
}

/// A texture that holds the copy of an attachment a draw takes for the fragment shader to read as a tile image: a
/// `texture_2d_array` (`texture_depth_2d_array` for the depth) with a layer for each sample, named `tile_var(target)`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TileTexture {
    pub target: TileTarget,
    /// The `(group, binding)` of the texture.
    pub texture: (u32, u32),
    pub kind: SampleKind,
}

impl DstReads {
    pub fn is_empty(&self) -> bool {
        self.depth.is_none() && self.stencil.is_none() && !self.early && self.colors.is_empty() && self.tile.is_empty()
    }
}

fn scalar(kind: SampleKind) -> &'static str {
    match kind {
        SampleKind::Uint => "u32",
        SampleKind::Sint => "i32",
        _ => "f32",
    }
}

/// The blend a fragment module with a second source makes (see [`crate::DST_DUAL_WORD`]): the factors are `VkBlendFactor`s, the operations
/// `VkBlendOp`s.
pub(crate) const DUAL_WGSL: &str = "fn vk_dual_f(f: u32, s: vec4<f32>, t: vec4<f32>, d: vec4<f32>, c: vec4<f32>) -> vec4<f32> {
  switch f {
    case 1u { return vec4<f32>(1.0f); }
    case 2u { return s; }
    case 3u { return 1.0f - s; }
    case 4u { return d; }
    case 5u { return 1.0f - d; }
    case 6u { return vec4<f32>(s.a); }
    case 7u { return vec4<f32>(1.0f - s.a); }
    case 8u { return vec4<f32>(d.a); }
    case 9u { return vec4<f32>(1.0f - d.a); }
    case 10u { return c; }
    case 11u { return 1.0f - c; }
    case 12u { return vec4<f32>(c.a); }
    case 13u { return vec4<f32>(1.0f - c.a); }
    case 14u { return vec4<f32>(vec3<f32>(min(s.a, 1.0f - d.a)), 1.0f); }
    case 15u { return t; }
    case 16u { return 1.0f - t; }
    case 17u { return vec4<f32>(t.a); }
    case 18u { return vec4<f32>(1.0f - t.a); }
    default { return vec4<f32>(0.0f); }
  }
}
fn vk_dual_o(op: u32, a: vec4<f32>, b: vec4<f32>, s: vec4<f32>, d: vec4<f32>) -> vec4<f32> {
  switch op {
    case 1u { return a - b; }
    case 2u { return b - a; }
    case 3u { return min(s, d); }
    case 4u { return max(s, d); }
    default { return a + b; }
  }
}
fn vk_dual(s00: vec4<f32>, s10: vec4<f32>, d0: vec4<f32>, w: u32) -> vec4<f32> {
  let p = vk_state.dst[7u];
  var s = s00;
  var t = s10;
  var d = d0;
  if ((w & 8u) != 0u) { d.a = 1.0f; }
  var c = vec4<f32>(bitcast<f32>(vk_state.dst[9u]), bitcast<f32>(vk_state.dst[10u]), bitcast<f32>(vk_state.dst[11u]), bitcast<f32>(vk_state.dst[12u]));
  if ((w & 2u) != 0u) { s = saturate(s); t = saturate(t); d = saturate(d); c = saturate(c); }
  if ((w & 4u) != 0u) { s = clamp(s, vec4<f32>(-1.0f), vec4<f32>(1.0f)); t = clamp(t, vec4<f32>(-1.0f), vec4<f32>(1.0f)); d = clamp(d, vec4<f32>(-1.0f), vec4<f32>(1.0f)); c = clamp(c, vec4<f32>(-1.0f), vec4<f32>(1.0f)); }
  let rgb = vk_dual_o((p >> 20u) & 7u, s * vk_dual_f(p & 31u, s, t, d, c), d * vk_dual_f((p >> 5u) & 31u, s, t, d, c), s, d);
  let a = vk_dual_o((p >> 23u) & 7u, s * vk_dual_f((p >> 10u) & 31u, s, t, d, c), d * vk_dual_f((p >> 15u) & 31u, s, t, d, c), s, d);
  return vec4<f32>(rgb.xyz, a.w);
}
";


/// The module-scope declarations of the textures of the locations `first..first + len` (and of the depth), and the helpers.
pub(crate) fn declarations(d: &DstReads, first: i64, len: i64, advanced: bool, logic: bool) -> String {
    let mut out = String::new();
    if let Some((g, b)) = d.depth {
        let _ = writeln!(out, "@group({g}) @binding({b}) var vk_dstz: texture_depth_2d;");
    }
    if let Some((g, b)) = d.stencil {
        let _ = writeln!(out, "@group({g}) @binding({b}) var vk_dsts: texture_2d<u32>;");
    }
    if d.early || d.post_depth {
        out.push_str(EARLY_WGSL);
    }
    for c in d.colors.iter().filter(|c| i64::from(c.location) >= first && i64::from(c.location) - first < len) {
        let _ = writeln!(out, "@group({}) @binding({}) var vk_dst{}: texture_2d<{}>;", c.texture.0, c.texture.1, c.location, scalar(c.kind));
    }
    // (Every group of targets declares them all: the code of a read names its texture whichever location the group has.)
    for t in &d.tile {
        let ty = match t.target {
            TileTarget::Depth => "texture_depth_2d_array".to_string(),
            TileTarget::Stencil => "texture_2d_array<u32>".to_string(),
            TileTarget::Color(_) => format!("texture_2d_array<{}>", scalar(t.kind)),
        };
        let _ = writeln!(out, "@group({}) @binding({}) var {}: {ty};", t.texture.0, t.texture.1, crate::tile_var(t.target));
    }
    if advanced {
        out.push_str(ADVANCED_WGSL);
    }
    if logic {
        out.push_str(LOGIC_WGSL);
    }
    if d.post_depth {
        out.push_str(&post_depth_function(d));
    }
    out
}

/// The statement that discards a fragment the discard rectangles of the draw discard (`pos`: the fragment's `vec4<f32>`
/// position): one outside every rectangle when the mode is inclusive, one inside any when it is exclusive; and one inside the
/// exclusive scissor of the draw's viewport.
pub(crate) fn discard_test(pos: &str) -> String {
    format!(
        "if ((vk_state.drects[0] & 1u) != 0u) {{ let vk_rp = vec2<i32>({pos}.xy); var vk_rin = false; for (var vk_ri = 0u; vk_ri < min(vk_state.drects[1], {MAX_DISCARD_RECTANGLES}u); vk_ri = vk_ri + 1u) {{ let vk_rb = 2u + vk_ri * 4u; if (vk_rp.x >= bitcast<i32>(vk_state.drects[vk_rb]) && vk_rp.y >= bitcast<i32>(vk_state.drects[vk_rb + 1u]) && vk_rp.x < bitcast<i32>(vk_state.drects[vk_rb + 2u]) && vk_rp.y < bitcast<i32>(vk_state.drects[vk_rb + 3u])) {{ vk_rin = true; }} }} if (vk_rin == ((vk_state.drects[0] & 2u) != 0u)) {{ discard; }} }} if ((vk_state.drects[0] & {DISCARD_EXCLUSIVE_SCISSOR}u) != 0u) {{ let vk_ep = vec2<i32>({pos}.xy); let vk_eb = {EXCLUSIVE_SCISSOR_WORD}u; if (vk_ep.x >= bitcast<i32>(vk_state.drects[vk_eb]) && vk_ep.y >= bitcast<i32>(vk_state.drects[vk_eb + 1u]) && vk_ep.x < bitcast<i32>(vk_state.drects[vk_eb + 2u]) && vk_ep.y < bitcast<i32>(vk_state.drects[vk_eb + 3u])) {{ discard; }} }}"
    )
}

/// The statement that discards a fragment outside the depth bounds (`pos`: the fragment's `vec4<f32>` position).
pub(crate) fn bounds_test(pos: &str) -> String {
    format!(
        "if ((vk_state.dst[0] & {DST_BOUNDS_ON}u) != 0u) {{ let vk_zd = textureLoad(vk_dstz, vec2<i32>({pos}.xy), 0); if (vk_zd < bitcast<f32>(vk_state.dst[1]) || vk_zd > bitcast<f32>(vk_state.dst[2])) {{ discard; }} }}"
    )
}

/// The comparison of the fragment tests (`VkCompareOp`): the value of the fragment against the stored one.
const EARLY_WGSL: &str = "fn vk_early_cmp_f(op: u32, a: f32, b: f32) -> bool {
  switch (op) {
    case 0u: { return false; }
    case 1u: { return a < b; }
    case 2u: { return a == b; }
    case 3u: { return a <= b; }
    case 4u: { return a > b; }
    case 5u: { return a != b; }
    case 6u: { return a >= b; }
    default: { return true; }
  }
}
fn vk_early_cmp_u(op: u32, a: u32, b: u32) -> bool {
  switch (op) {
    case 0u: { return false; }
    case 1u: { return a < b; }
    case 2u: { return a == b; }
    case 3u: { return a <= b; }
    case 4u: { return a > b; }
    case 5u: { return a != b; }
    case 6u: { return a >= b; }
    default: { return true; }
  }
}
";

/// The statements that discard a fragment the early depth and stencil tests of the draw stop (`pos`: the fragment's `vec4<f32>`
/// position, `z`: the fragment's depth, `front`: the expression that says the primitive is front facing). A normalized depth is compared
/// in the integers it is stored as (the fragment's depth is converted the way the hardware converts it).
pub(crate) fn early_test(pos: &str, z: &str, front: &str, depth: bool, stencil: bool) -> String {
    let w = format!("vk_state.dst[{DST_EARLY_WORD}u]");
    let mut out = String::new();
    if depth {
        let _ = write!(
            out,
            "if (({w} & {DST_EARLY_DEPTH}u) != 0u) {{ var vk_ezf = {z}; var vk_ezd = textureLoad(vk_dstz, vec2<i32>({pos}.xy), 0); let vk_ezb = ({w} >> {DST_EARLY_BITS_SHIFT}u) & 31u; if (vk_ezb != 0u) {{ let vk_ezn = f32((1u << vk_ezb) - 1u); vk_ezf = floor(vk_ezf * vk_ezn + 0.5f); vk_ezd = floor(vk_ezd * vk_ezn + 0.5f); }} if (!vk_early_cmp_f(({w} >> {DST_EARLY_OP_SHIFT}u) & 7u, vk_ezf, vk_ezd)) {{ discard; }} }}"
        );
    }
    if stencil {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = write!(
            out,
            "if (({w} & {DST_EARLY_STENCIL}u) != 0u) {{ let vk_esw = select(vk_state.dst[{}u], vk_state.dst[{DST_STENCIL_WORD}u], {front}); let vk_esm = (vk_esw >> 16u) & 255u; let vk_ess = textureLoad(vk_dsts, vec2<i32>({pos}.xy), 0).x; if (!vk_early_cmp_u(vk_esw & 7u, ((vk_esw >> 8u) & 255u) & vk_esm, vk_ess & vk_esm)) {{ discard; }} }}",
            DST_STENCIL_WORD + 1
        );
    }
    out
}

/// The function `vk_post_depth(xy, t, z, front)` that says whether a fragment of the draw passes the early depth bounds, stencil and
/// depth tests in sample `t` of its pixel, against the depth and the stencil of that sample (the layer `t` of the textures of the tile
/// reads), with `z` the depth the primitive has there. A test the draw does not make (its words say so) or a texture the module does
/// not have passes.
fn post_depth_function(d: &DstReads) -> String {
    let find = |target: TileTarget| d.tile.iter().find(|t| t.target == target).map(|t| tile_var(t.target));
    let (depth, stencil) = (find(TileTarget::Depth), find(TileTarget::Stencil));
    let w = format!("vk_state.dst[{DST_EARLY_WORD}u]");
    let mut out = String::from("fn vk_post_depth(xy: vec2<i32>, t: u32, z: f32, front: bool) -> bool {\n");
    if let Some(tex) = &depth {
        let _ = writeln!(out, "  let vk_pzd = textureLoad({tex}, xy, t, 0);");
        let _ = writeln!(
            out,
            "  if ((vk_state.dst[0u] & {DST_BOUNDS_ON}u) != 0u && (vk_pzd < bitcast<f32>(vk_state.dst[1u]) || vk_pzd > bitcast<f32>(vk_state.dst[2u]))) {{ return false; }}"
        );
    }
    if let Some(tex) = &stencil {
        let _ = writeln!(
            out,
            "  if (({w} & {DST_EARLY_STENCIL}u) != 0u) {{ let vk_psw = select(vk_state.dst[{}u], vk_state.dst[{DST_STENCIL_WORD}u], front); let vk_psm = (vk_psw >> 16u) & 255u; let vk_pss = textureLoad({tex}, xy, t, 0).x; if (!vk_early_cmp_u(vk_psw & 7u, ((vk_psw >> 8u) & 255u) & vk_psm, vk_pss & vk_psm)) {{ return false; }} }}",
            DST_STENCIL_WORD + 1
        );
    }
    if depth.is_some() {
        let _ = writeln!(
            out,
            "  if (({w} & {DST_EARLY_DEPTH}u) != 0u) {{ var vk_pzf = z; var vk_pzs = vk_pzd; let vk_pzb = ({w} >> {DST_EARLY_BITS_SHIFT}u) & 31u; if (vk_pzb != 0u) {{ let vk_pzn = f32((1u << vk_pzb) - 1u); vk_pzf = floor(vk_pzf * vk_pzn + 0.5f); vk_pzs = floor(vk_pzs * vk_pzn + 0.5f); }} if (!vk_early_cmp_f(({w} >> {DST_EARLY_OP_SHIFT}u) & 7u, vk_pzf, vk_pzs)) {{ return false; }} }}"
        );
    }
    out.push_str("  return true;\n}\n");
    out
}

/// The statement that replaces the color output `out` of the location `c.location` (a `vec4` of the texture's scalar) by the result
/// of the draw's operation on it and the destination at `pos`.
pub(crate) fn color_op(c: &DstColor, out: &str, pos: &str, advanced: bool, logic: bool) -> String {
    let applies = match c.kind {
        SampleKind::Float => advanced || (logic && matches!(c.class, DstClass::Unorm | DstClass::Snorm)),
        SampleKind::Uint | SampleKind::Sint => logic,
        SampleKind::Depth => false,
    };
    if !applies {
        return String::new();
    }
    let w = format!("vk_state.dst[{}u]", DST_COLOR_WORD + c.location);
    let load = format!("textureLoad(vk_dst{}, vec2<i32>({pos}.xy), 0)", c.location);
    let mut s = String::new();
    let bits = c.bits.map(u32::from);
    let mask = |b: u32| if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
    let masks = format!("vec4<u32>({}u, {}u, {}u, {}u)", mask(bits[0]), mask(bits[1]), mask(bits[2]), mask(bits[3]));
    let bits4 = format!("vec4<u32>({}u, {}u, {}u, {}u)", bits[0], bits[1], bits[2], bits[3]);
    let _ = write!(s, "{{ let vk_w = {w}; if (vk_w != 0u) {{ ");
    match c.kind {
        SampleKind::Float => {
            // (The operations of a normalized target work on the stored bits when they are logical ones.)
            if advanced {
                // The stored destination is only known to half a step of its narrowest color channel, so a step function
                // (hardmix) at its edge goes to the upper side.
                let tie = bits[..3].iter().filter(|&&b| b > 0 && c.class == DstClass::Unorm).map(|&b| 0.5 / mask(b) as f32).fold(0.0f32, f32::max);
                let _ = write!(s, "if ((vk_w & {DST_BLEND_OP_MASK}u) != 0u) {{ vk_tie = {tie:?}; {out} = vk_adv({out}, {load}, vk_w); }}");
            }
            if logic && matches!(c.class, DstClass::Unorm | DstClass::Snorm) {
                let f = if c.class == DstClass::Unorm { "vk_logic_unorm" } else { "vk_logic_snorm" };
                let _ = write!(s, "{}if ((vk_w & {DST_LOGIC_ON}u) != 0u) {{ {out} = {f}({out}, {load}, (vk_w >> {DST_LOGIC_OP_SHIFT}u) & 15u, {bits4}, {masks}); }}", if advanced { " else " } else { "" });
            }
        }
        SampleKind::Uint => {
            let _ = write!(s, "if ((vk_w & {DST_LOGIC_ON}u) != 0u) {{ {out} = vk_logic_op((vk_w >> {DST_LOGIC_OP_SHIFT}u) & 15u, {out}, {load}) & {masks}; }}");
        }
        SampleKind::Sint => {
            let _ = write!(
                s,
                "if ((vk_w & {DST_LOGIC_ON}u) != 0u) {{ {out} = vk_sext(vk_logic_op((vk_w >> {DST_LOGIC_OP_SHIFT}u) & 15u, bitcast<vec4<u32>>({out}), bitcast<vec4<u32>>({load})) & {masks}, {bits4}); }}"
            );
        }
        SampleKind::Depth => {}
    }
    s.push_str(" } }");
    s
}

/// The logical operations (`VkLogicOp`) on bit patterns, the conversions of normalized values to them and back.
const LOGIC_WGSL: &str = "
fn vk_logic_op(op: u32, s: vec4<u32>, d: vec4<u32>) -> vec4<u32> {
  switch (op) {
    case 0u: { return vec4<u32>(0u); }
    case 1u: { return s & d; }
    case 2u: { return s & ~d; }
    case 3u: { return s; }
    case 4u: { return ~s & d; }
    case 5u: { return d; }
    case 6u: { return s ^ d; }
    case 7u: { return s | d; }
    case 8u: { return ~(s | d); }
    case 9u: { return ~(s ^ d); }
    case 10u: { return ~d; }
    case 11u: { return s | ~d; }
    case 12u: { return ~s; }
    case 13u: { return ~s | d; }
    case 14u: { return ~(s & d); }
    default: { return vec4<u32>(0xffffffffu); }
  }
}
fn vk_sext(v: vec4<u32>, bits: vec4<u32>) -> vec4<i32> {
  let sh = vec4<u32>(32u) - min(bits, vec4<u32>(32u));
  return bitcast<vec4<i32>>(v << sh) >> sh;
}
fn vk_logic_unorm(s: vec4<f32>, d: vec4<f32>, op: u32, bits: vec4<u32>, masks: vec4<u32>) -> vec4<f32> {
  let m = vec4<f32>(masks);
  let si = vec4<u32>(round(clamp(s, vec4<f32>(0.0f), vec4<f32>(1.0f)) * m));
  let di = vec4<u32>(round(clamp(d, vec4<f32>(0.0f), vec4<f32>(1.0f)) * m));
  return vec4<f32>(vk_logic_op(op, si, di) & masks) / max(m, vec4<f32>(1.0f));
}
fn vk_logic_snorm(s: vec4<f32>, d: vec4<f32>, op: u32, bits: vec4<u32>, masks: vec4<u32>) -> vec4<f32> {
  let m = vec4<f32>(masks >> vec4<u32>(1u));
  let si = bitcast<vec4<u32>>(vec4<i32>(round(clamp(s, vec4<f32>(-1.0f), vec4<f32>(1.0f)) * m))) & masks;
  let di = bitcast<vec4<u32>>(vec4<i32>(round(clamp(d, vec4<f32>(-1.0f), vec4<f32>(1.0f)) * m))) & masks;
  let r = vk_sext(vk_logic_op(op, si, di) & masks, bits);
  return max(vec4<f32>(r) / max(m, vec4<f32>(1.0f)), vec4<f32>(-1.0f));
}
";

/// The advanced blend operations of `VK_EXT_blend_operation_advanced` (the equations of the specification: the blend of the
/// premultiplied colors weighted by the overlap of the coverage, and the operations that work on the premultiplied colors).
/// `op` is the offset of the operation from `VK_BLEND_OP_ZERO_EXT`.
const ADVANCED_WGSL: &str = "
var<private> vk_tie: f32 = 0.0f;
fn vk_a_overlay(s: f32, d: f32) -> f32 { return select(1.0f - 2.0f * (1.0f - s) * (1.0f - d), 2.0f * s * d, d <= 0.5f); }
fn vk_a_dodge(s: f32, d: f32) -> f32 {
  if (d <= 0.0f) { return 0.0f; }
  if (s < 1.0f) { return min(1.0f, d / (1.0f - s)); }
  return 1.0f;
}
fn vk_a_burn(s: f32, d: f32) -> f32 {
  if (d >= 1.0f) { return 1.0f; }
  if (s > 0.0f) { return 1.0f - min(1.0f, (1.0f - d) / s); }
  return 0.0f;
}
fn vk_a_hard(s: f32, d: f32) -> f32 { return select(1.0f - 2.0f * (1.0f - s) * (1.0f - d), 2.0f * s * d, s <= 0.5f); }
fn vk_a_soft(s: f32, d: f32) -> f32 {
  if (s <= 0.5f) { return d - (1.0f - 2.0f * s) * d * (1.0f - d); }
  if (d <= 0.25f) { return d + (2.0f * s - 1.0f) * d * ((16.0f * d - 12.0f) * d + 3.0f); }
  return d + (2.0f * s - 1.0f) * (sqrt(d) - d);
}
fn vk_a_ldodge(s: f32, d: f32) -> f32 { return select(1.0f, s + d, s + d <= 1.0f); }
fn vk_a_lburn(s: f32, d: f32) -> f32 { return select(0.0f, s + d - 1.0f, s + d > 1.0f); }
fn vk_a_vivid(s: f32, d: f32) -> f32 {
  if (s <= 0.0f) { return 0.0f; }
  if (s < 0.5f) { return 1.0f - min(1.0f, (1.0f - d) / (2.0f * s)); }
  if (s < 1.0f) { return min(1.0f, d / (2.0f * (1.0f - s))); }
  return 1.0f;
}
fn vk_a_llight(s: f32, d: f32) -> f32 {
  if (2.0f * s + d > 2.0f) { return 1.0f; }
  if (2.0f * s + d <= 1.0f) { return 0.0f; }
  return 2.0f * s + d - 1.0f;
}
fn vk_a_pin(s: f32, d: f32) -> f32 {
  let t = 2.0f * s - 1.0f;
  if (t > d && s < 0.5f) { return 0.0f; }
  if (t > d && s >= 0.5f) { return t; }
  if (t <= d && s < 0.5f * d) { return 2.0f * s; }
  if (t <= d && s >= 0.5f * d) { return d; }
  return 0.0f;
}
fn vk_a_hmix(s: f32, d: f32) -> f32 { return select(1.0f, 0.0f, s + d < 1.0f - vk_tie); }
fn vk_a_lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.3f, 0.59f, 0.11f)); }
fn vk_a_min3(c: vec3<f32>) -> f32 { return min(min(c.x, c.y), c.z); }
fn vk_a_max3(c: vec3<f32>) -> f32 { return max(max(c.x, c.y), c.z); }
fn vk_a_clip(c: vec3<f32>) -> vec3<f32> {
  let l = vk_a_lum(c);
  let mn = vk_a_min3(c);
  let mx = vk_a_max3(c);
  var r = c;
  if (mn < 0.0f) { r = vec3<f32>(l) + ((r - vec3<f32>(l)) * l) / (l - mn); }
  if (mx > 1.0f) { r = vec3<f32>(l) + ((r - vec3<f32>(l)) * (1.0f - l)) / (mx - l); }
  return r;
}
fn vk_a_setlum(base: vec3<f32>, lum: vec3<f32>) -> vec3<f32> {
  return vk_a_clip(base + vec3<f32>(vk_a_lum(lum) - vk_a_lum(base)));
}
fn vk_a_setlumsat(base: vec3<f32>, sat: vec3<f32>, lum: vec3<f32>) -> vec3<f32> {
  let sbase = vk_a_max3(base) - vk_a_min3(base);
  let ssat = vk_a_max3(sat) - vk_a_min3(sat);
  var c = vec3<f32>(0.0f);
  if (sbase > 0.0f) { c = (base - vec3<f32>(vk_a_min3(base))) * ssat / sbase; }
  return vk_a_setlum(c, lum);
}
fn vk_a_each(op: u32, s: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
  switch (op) {
    case 14u: { return vec3<f32>(vk_a_overlay(s.x, d.x), vk_a_overlay(s.y, d.y), vk_a_overlay(s.z, d.z)); }
    case 17u: { return vec3<f32>(vk_a_dodge(s.x, d.x), vk_a_dodge(s.y, d.y), vk_a_dodge(s.z, d.z)); }
    case 18u: { return vec3<f32>(vk_a_burn(s.x, d.x), vk_a_burn(s.y, d.y), vk_a_burn(s.z, d.z)); }
    case 19u: { return vec3<f32>(vk_a_hard(s.x, d.x), vk_a_hard(s.y, d.y), vk_a_hard(s.z, d.z)); }
    case 20u: { return vec3<f32>(vk_a_soft(s.x, d.x), vk_a_soft(s.y, d.y), vk_a_soft(s.z, d.z)); }
    case 25u: { return vec3<f32>(vk_a_ldodge(s.x, d.x), vk_a_ldodge(s.y, d.y), vk_a_ldodge(s.z, d.z)); }
    case 26u: { return vec3<f32>(vk_a_lburn(s.x, d.x), vk_a_lburn(s.y, d.y), vk_a_lburn(s.z, d.z)); }
    case 27u: { return vec3<f32>(vk_a_vivid(s.x, d.x), vk_a_vivid(s.y, d.y), vk_a_vivid(s.z, d.z)); }
    case 28u: { return vec3<f32>(vk_a_llight(s.x, d.x), vk_a_llight(s.y, d.y), vk_a_llight(s.z, d.z)); }
    case 29u: { return vec3<f32>(vk_a_pin(s.x, d.x), vk_a_pin(s.y, d.y), vk_a_pin(s.z, d.z)); }
    default: { return vec3<f32>(vk_a_hmix(s.x, d.x), vk_a_hmix(s.y, d.y), vk_a_hmix(s.z, d.z)); }
  }
}
fn vk_a_f(op: u32, s: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
  switch (op) {
    case 1u, 3u, 5u, 9u: { return s; }
    case 2u, 4u, 6u, 10u: { return d; }
    case 12u: { return s * d; }
    case 13u: { return s + d - s * d; }
    case 15u: { return min(s, d); }
    case 16u: { return max(s, d); }
    case 21u: { return abs(d - s); }
    case 22u: { return s + d - 2.0f * s * d; }
    case 23u: { return vec3<f32>(1.0f) - d; }
    case 24u: { return s * (vec3<f32>(1.0f) - d); }
    case 31u: { return vk_a_setlumsat(s, d, d); }
    case 32u: { return vk_a_setlumsat(d, s, d); }
    case 33u: { return vk_a_setlum(s, d); }
    case 34u: { return vk_a_setlum(d, s); }
    case 0u, 7u, 8u, 11u: { return vec3<f32>(0.0f); }
    default: { return vk_a_each(op, s, d); }
  }
}
fn vk_a_xyz(op: u32) -> vec3<f32> {
  switch (op) {
    case 0u: { return vec3<f32>(0.0f, 0.0f, 0.0f); }
    case 1u, 10u: { return vec3<f32>(1.0f, 1.0f, 0.0f); }
    case 2u, 9u, 23u, 24u: { return vec3<f32>(1.0f, 0.0f, 1.0f); }
    case 5u, 6u: { return vec3<f32>(1.0f, 0.0f, 0.0f); }
    case 7u: { return vec3<f32>(0.0f, 1.0f, 0.0f); }
    case 8u: { return vec3<f32>(0.0f, 0.0f, 1.0f); }
    case 11u: { return vec3<f32>(0.0f, 1.0f, 1.0f); }
    default: { return vec3<f32>(1.0f, 1.0f, 1.0f); }
  }
}
fn vk_a_plus(op: u32, s: vec4<f32>, d: vec4<f32>) -> vec4<f32> {
  let a = min(1.0f, s.w + d.w);
  switch (op) {
    case 35u: { return s + d; }
    case 36u: { return min(vec4<f32>(1.0f), s + d); }
    case 37u: { return vec4<f32>(min(vec3<f32>(a), s.xyz + d.xyz), a); }
    case 38u: { return vec4<f32>(max(vec3<f32>(0.0f), vec3<f32>(a) - ((vec3<f32>(s.w) - s.xyz) + (vec3<f32>(d.w) - d.xyz))), a); }
    case 39u: { return d - s; }
    case 40u: { return max(vec4<f32>(0.0f), d - s); }
    case 41u: { return vec4<f32>(vec3<f32>(d.w * 0.5f) + 2.0f * (d.xyz - vec3<f32>(d.w * 0.5f)) * (s.xyz - vec3<f32>(s.w * 0.5f)), d.w); }
    case 42u: { return vec4<f32>(s.w * (vec3<f32>(1.0f) - d.xyz) + (1.0f - s.w) * d.xyz, s.w + d.w - s.w * d.w); }
    case 43u: { return vec4<f32>(s.x, d.y, d.z, d.w); }
    case 44u: { return vec4<f32>(d.x, s.y, d.z, d.w); }
    default: { return vec4<f32>(d.x, d.y, s.z, d.w); }
  }
}
fn vk_adv_premul(s: vec4<f32>, d: vec4<f32>, w: u32) -> vec4<f32> {
  let op = (w & 255u) - 1u;
  let overlap = (w >> 8u) & 3u;
  var cs = s.xyz;
  var cd = d.xyz;
  if (op >= 35u) {
    if ((w & 1024u) == 0u) { cs = cs * s.w; }
    if ((w & 2048u) == 0u) { cd = cd * d.w; }
    return vk_a_plus(op, vec4<f32>(cs, s.w), vec4<f32>(cd, d.w));
  }
  if ((w & 1024u) != 0u) { cs = select(vec3<f32>(0.0f), cs / s.w, s.w != 0.0f); }
  if ((w & 2048u) != 0u) { cd = select(vec3<f32>(0.0f), cd / d.w, d.w != 0.0f); }
  var p = vec3<f32>(s.w * d.w, s.w * (1.0f - d.w), d.w * (1.0f - s.w));
  if (overlap == 1u) {
    p = vec3<f32>(max(s.w + d.w - 1.0f, 0.0f), min(s.w, 1.0f - d.w), min(d.w, 1.0f - s.w));
  } else if (overlap == 2u) {
    p = vec3<f32>(min(s.w, d.w), max(s.w - d.w, 0.0f), max(d.w - s.w, 0.0f));
  }
  let xyz = vk_a_xyz(op);
  return vec4<f32>(vk_a_f(op, cs, cd) * p.x + xyz.y * cs * p.y + xyz.z * cd * p.z, xyz.x * p.x + xyz.y * p.y + xyz.z * p.z);
}
fn vk_adv(s: vec4<f32>, d: vec4<f32>, w: u32) -> vec4<f32> {
  let r = vk_adv_premul(s, d, w);
  // The result is premultiplied by its alpha; a destination that is not premultiplied keeps the base color.
  if ((w & 2048u) == 0u) { return vec4<f32>(select(vec3<f32>(0.0f), r.xyz / r.w, r.w > 0.0f), r.w); }
  return r;
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_helpers_name_every_operation_of_the_extension() {
        // The 46 operations (ZERO to BLUE) are offsets 0..=45; BLUE (45) is the default of the premultiplied-color ones.
        for op in 35..=44 {
            assert!(ADVANCED_WGSL.contains(&format!("case {op}u")), "{op}");
        }
        for op in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 21, 22, 23, 24, 31, 32, 33, 34] {
            assert!(ADVANCED_WGSL.contains(&format!("{op}u")), "{op}");
        }
    }

    #[test]
    fn a_color_op_reads_the_word_of_its_location() {
        let c = DstColor { location: 2, texture: (0, 7), kind: SampleKind::Uint, class: DstClass::Int, bits: [8, 8, 0, 0] };
        let s = color_op(&c, "vk_out.vk_o2", "vk_in.vk_dp", false, true);
        assert!(s.contains(&format!("vk_state.dst[{}u]", DST_COLOR_WORD + 2)), "{s}");
        assert!(s.contains("vk_dst2"), "{s}");
        assert!(s.contains("vec4<u32>(255u, 255u, 0u, 0u)"), "{s}");
    }

    #[test]
    fn declarations_cover_the_locations_of_the_group_only() {
        let d = DstReads {
            depth: Some((0, 9)),
            colors: vec![
                DstColor { location: 0, texture: (0, 3), kind: SampleKind::Float, class: DstClass::Float, bits: [8; 4] },
                DstColor { location: 9, texture: (0, 4), kind: SampleKind::Uint, class: DstClass::Int, bits: [8; 4] },
            ],
            tile: Vec::new(),
            ..Default::default()
        };
        let s = declarations(&d, 0, 8, false, false);
        assert!(s.contains("vk_dst0") && !s.contains("vk_dst9") && s.contains("vk_dstz"), "{s}");
    }
}
