//! GL_KHR_shader_subgroup (GLSL GL_KHR_shader_subgroup_* extensions) on WGSL subgroups. Ports `src/glsl/subgroup.ts`
//!
//! Native WGSL operations where they exist (32-bit and f16 scalars / vectors: ballot, broadcast, shuffles, quad
//! operations, reductions and the add / mul scans); the rest (scans of min / max / and / or / xor, clustered
//! operations, bool and 64-bit values) loop over the active invocations of the subgroup with shuffles.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::builtins::emit_builtin_call;
use crate::consteval::num;
use crate::error::{CompileError, Result};
use crate::jsnum::{self, to_int32};
use crate::translator::stage_types::ShaderStage;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{is64_kind, scalar_kind, vec, GType, ScalarKind, BOOL, UINT, VOID};

/// Reduction operator of the arithmetic subgroup functions (TS `Op`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Mul,
    Min,
    Max,
    And,
    Or,
    Xor,
}

impl Op {
    /// The TS spelling ('Add', ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Op::Add => "Add",
            Op::Mul => "Mul",
            Op::Min => "Min",
            Op::Max => "Max",
            Op::And => "And",
            Op::Or => "Or",
            Op::Xor => "Xor",
        }
    }
}

/// `OPS` in TS order.
pub const OPS: [Op; 7] = [Op::Add, Op::Mul, Op::Min, Op::Max, Op::And, Op::Or, Op::Xor];

/// GL_NV_shader_subgroup_partitioned: partitions of invocations with equal values, operations within a partition.
pub const PARTITIONED_EXTENSION: &str = "GL_NV_shader_subgroup_partitioned";

/// Built-in function -> GLSL extension that provides it.
static SUBGROUP_FUNCTIONS: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    let mut fns = |ext: &str, names: Vec<String>| {
        for n in names {
            m.insert(n, format!("GL_KHR_shader_subgroup_{ext}"));
        }
    };
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    fns("basic", s(&["subgroupBarrier", "subgroupMemoryBarrier", "subgroupMemoryBarrierBuffer", "subgroupMemoryBarrierShared", "subgroupMemoryBarrierImage", "subgroupElect"]));
    fns("vote", s(&["subgroupAll", "subgroupAny", "subgroupAllEqual"]));
    fns(
        "ballot",
        s(&[
            "subgroupBroadcast", "subgroupBroadcastFirst", "subgroupBallot", "subgroupInverseBallot", "subgroupBallotBitExtract",
            "subgroupBallotBitCount", "subgroupBallotInclusiveBitCount", "subgroupBallotExclusiveBitCount", "subgroupBallotFindLSB",
            "subgroupBallotFindMSB",
        ]),
    );
    fns("shuffle", s(&["subgroupShuffle", "subgroupShuffleXor"]));
    fns("shuffle_relative", s(&["subgroupShuffleUp", "subgroupShuffleDown"]));
    fns(
        "arithmetic",
        OPS.iter().flat_map(|o| [format!("subgroup{}", o.as_str()), format!("subgroupInclusive{}", o.as_str()), format!("subgroupExclusive{}", o.as_str())]).collect(),
    );
    fns("clustered", OPS.iter().map(|o| format!("subgroupClustered{}", o.as_str())).collect());
    fns("rotate", s(&["subgroupRotate", "subgroupClusteredRotate"]));
    fns("quad", s(&["subgroupQuadBroadcast", "subgroupQuadSwapHorizontal", "subgroupQuadSwapVertical", "subgroupQuadSwapDiagonal", "subgroupQuadAll", "subgroupQuadAny"]));
    let mut part = vec!["subgroupPartitionNV".to_string()];
    for o in OPS {
        part.push(format!("subgroupPartitioned{}NV", o.as_str()));
        part.push(format!("subgroupPartitionedInclusive{}NV", o.as_str()));
        part.push(format!("subgroupPartitionedExclusive{}NV", o.as_str()));
    }
    for n in part {
        m.insert(n, PARTITIONED_EXTENSION.to_string());
    }
    m
});

/// `SUBGROUP_FUNCTIONS[name]`: the GLSL extension providing the built-in function.
pub fn subgroup_function_extension(name: &str) -> Option<&'static str> {
    SUBGROUP_FUNCTIONS.get(name).map(|s| s.as_str())
}

/// `name in SUBGROUP_FUNCTIONS`.
pub fn is_subgroup_function(name: &str) -> bool {
    SUBGROUP_FUNCTIONS.contains_key(name)
}

/// `SUBGROUP_EXTENSIONS`: the GL_KHR_shader_subgroup_* extension names, in TS order.
pub fn subgroup_extensions() -> Vec<String> {
    ["basic", "vote", "arithmetic", "ballot", "shuffle", "shuffle_relative", "clustered", "quad", "rotate"]
        .iter()
        .map(|e| format!("GL_KHR_shader_subgroup_{e}"))
        .collect()
}

/// Any GL_KHR_shader_subgroup_* extension (or the NV partitioned one) enables the basic one.
pub fn subgroup_extension_enabled(tr: &Translator, ext: &str) -> bool {
    if tr.extension_enabled(ext) {
        return true;
    }
    ext == "GL_KHR_shader_subgroup_basic"
        && subgroup_extensions().iter().map(|s| s.as_str()).chain(std::iter::once(PARTITIONED_EXTENSION)).any(|e| tr.extension_enabled(e))
}

/// translator.ts INF_VAR: a private u32 holding the bits of +inf (declared when a module's code uses it).
const INF: &str = "_w_infbits";

fn is64(t: &GType) -> bool {
    is64_kind(scalar_kind(t))
}

fn comps(t: &GType) -> usize {
    match t {
        GType::Vector(_, n) => *n as usize,
        _ => 1,
    }
}


/// `f` applied to every 32-bit lane of a value (bools as u32, 64-bit values per vec2<u32> component).
fn lanes(tr: &mut Translator, v: &EV, f: &dyn Fn(&str) -> String) -> Result<EV> {
    let t = &v.ty;
    let n = comps(t);
    if scalar_kind(t) == Some(ScalarKind::Bool) {
        let u = if n == 1 { "u32".to_string() } else { format!("vec{n}<u32>") };
        return Ok(EV::new(format!("({} != {u}(0u))", f(&format!("select({u}(0u), {u}(1u), {})", v.code))), t.clone()));
    }
    if is64(t) && n > 1 {
        let parts: Vec<String> = (0..n).map(|i| f(&format!("{}[{i}]", v.code))).collect();
        return Ok(EV::new(format!("{}({})", tr.wgsl_type(t)?, parts.join(", ")), t.clone()));
    }
    Ok(EV::new(f(&v.code), t.clone()))
}

/// Identity of a reduction (GL_KHR_shader_subgroup table) as WGSL of type t.
fn identity(tr: &mut Translator, op: Op, t: &GType) -> Result<String> {
    use ScalarKind as K;
    let s = scalar_kind(t).unwrap_or(K::Float);
    let n = comps(t);
    // (Infinities from the translator's runtime infinity bits: a constant inf is a WGSL error.)
    let one: String = match (s, op) {
        (K::Float, Op::Add) => "0.0f".into(),
        (K::Float, Op::Mul) => "1.0f".into(),
        (K::Float, Op::Min) => format!("bitcast<f32>({INF})"),
        (K::Float, Op::Max) => format!("bitcast<f32>({INF} | 0x80000000u)"),
        (K::Float16, Op::Add) => "0.0h".into(),
        (K::Float16, Op::Mul) => "1.0h".into(),
        (K::Float16, Op::Min) => format!("f16(bitcast<f32>({INF}))"),
        (K::Float16, Op::Max) => format!("f16(bitcast<f32>({INF} | 0x80000000u))"),
        (K::Int, Op::Add) => "0i".into(),
        (K::Int, Op::Mul) => "1i".into(),
        (K::Int, Op::Min) => "2147483647i".into(),
        (K::Int, Op::Max) => "bitcast<i32>(0x80000000u)".into(),
        (K::Int, Op::And) => "-1i".into(),
        (K::Int, Op::Or) => "0i".into(),
        (K::Int, Op::Xor) => "0i".into(),
        (K::Uint, Op::Add) => "0u".into(),
        (K::Uint, Op::Mul) => "1u".into(),
        (K::Uint, Op::Min) => "0xffffffffu".into(),
        (K::Uint, Op::Max) => "0u".into(),
        (K::Uint, Op::And) => "0xffffffffu".into(),
        (K::Uint, Op::Or) => "0u".into(),
        (K::Uint, Op::Xor) => "0u".into(),
        (K::Bool, Op::And) => "true".into(),
        (K::Bool, Op::Or) => "false".into(),
        (K::Bool, Op::Xor) => "false".into(),
        (K::Double, Op::Add) => "vec2<u32>(0u, 0u)".into(),
        (K::Double, Op::Mul) => "vec2<u32>(0u, 0x3ff00000u)".into(),
        (K::Double, Op::Min) => "vec2<u32>(0u, 0x7ff00000u)".into(),
        (K::Double, Op::Max) => "vec2<u32>(0u, 0xfff00000u)".into(),
        (K::Int64, Op::Add) => "vec2<u32>(0u, 0u)".into(),
        (K::Int64, Op::Mul) => "vec2<u32>(1u, 0u)".into(),
        (K::Int64, Op::Min) => "vec2<u32>(0xffffffffu, 0x7fffffffu)".into(),
        (K::Int64, Op::Max) => "vec2<u32>(0u, 0x80000000u)".into(),
        (K::Int64, Op::And) => "vec2<u32>(0xffffffffu, 0xffffffffu)".into(),
        (K::Int64, Op::Or) => "vec2<u32>(0u, 0u)".into(),
        (K::Int64, Op::Xor) => "vec2<u32>(0u, 0u)".into(),
        (K::Uint64, Op::Add) => "vec2<u32>(0u, 0u)".into(),
        (K::Uint64, Op::Mul) => "vec2<u32>(1u, 0u)".into(),
        (K::Uint64, Op::Min) => "vec2<u32>(0xffffffffu, 0xffffffffu)".into(),
        (K::Uint64, Op::Max) => "vec2<u32>(0u, 0u)".into(),
        (K::Uint64, Op::And) => "vec2<u32>(0xffffffffu, 0xffffffffu)".into(),
        (K::Uint64, Op::Or) => "vec2<u32>(0u, 0u)".into(),
        (K::Uint64, Op::Xor) => "vec2<u32>(0u, 0u)".into(),
        // TS: undefined (rejected by the callers' type checks).
        _ => "undefined".into(),
    };
    Ok(if n == 1 { one } else { format!("{}({})", tr.wgsl_type(t)?, vec![one; n].join(", ")) })
}

/// `identity` with the operation named ('Add', 'Mul', ...).
pub(crate) fn identity_of(tr: &mut Translator, op: &str, t: &GType) -> Result<String> {
    let op = OPS.iter().copied().find(|o| o.as_str() == op).unwrap_or(Op::Add);
    identity(tr, op, t)
}

/// The arithmetic function `name` as (mode: '', 'Inclusive', 'Exclusive' or 'Clustered'; operation; partitioned), if it is one.
pub(crate) fn arith_name(name: &str) -> Option<(String, String, bool)> {
    if let Some(c) = RE_PARTITIONED.captures(name) {
        return Some((c.get(1).map_or("", |m| m.as_str()).to_string(), c[2].to_string(), true));
    }
    RE_ARITH.captures(name).map(|c| (c.get(1).map_or("", |m| m.as_str()).to_string(), c[2].to_string(), false))
}

/// The ballot functions that are arithmetic on the ballot (`subgroupInverseBallot`, `subgroupBallotBitExtract`, the bit counts,
/// `subgroupBallotFindLSB` / `MSB`), with the invocation's lane `inv` and the subgroup's size `size` (WGSL expressions).
pub(crate) fn emit_ballot_bits(tr: &mut Translator, name: &str, args: &[EV], line: i64, pre: &mut Vec<String>, inv: &str, size: &str) -> Result<Option<EV>> {
    let uvec4 = vec(ScalarKind::Uint, 4);
    let bc = tr.coerce(&args[0], &uvec4, line)?;
    let b = tr.hoist(&bc, pre, false)?.code;
    let m = low_mask(tr)?;
    let bit = |i: &str| format!("((({b}[({i}) >> 5u] >> (({i}) & 31u)) & 1u) != 0u)");
    let count = |mask: &str| format!("dot(countOneBits({b} & {mask}), vec4<u32>(1u))");
    match name {
        "subgroupInverseBallot" => Ok(Some(EV::new(bit(inv), BOOL))),
        "subgroupBallotBitExtract" => {
            let i = u_arg(tr, args, 1, line, pre)?;
            Ok(Some(EV::new(bit(&format!("min({i}, 127u)")), BOOL)))
        }
        "subgroupBallotBitCount" => Ok(Some(EV::new(count(&format!("{m}({size})")), UINT))),
        "subgroupBallotInclusiveBitCount" => Ok(Some(EV::new(count(&format!("{m}({inv} + 1u)")), UINT))),
        "subgroupBallotExclusiveBitCount" => Ok(Some(EV::new(count(&format!("{m}({inv})")), UINT))),
        "subgroupBallotFindLSB" | "subgroupBallotFindMSB" => {
            let f = bit_helper(tr, name.ends_with("LSB"));
            Ok(Some(EV::new(format!("{f}({b} & {m}({size}))"), UINT)))
        }
        _ => Ok(None),
    }
}

/// The helper giving the lowest (`lsb`) or highest set bit of a ballot.
fn bit_helper(tr: &mut Translator, lsb: bool) -> String {
    let hn = if lsb { "_w_sglsb" } else { "_w_sgmsb" };
    let idx = if lsb { "k" } else { "3u - k" };
    let fb = if lsb { "firstTrailingBit" } else { "firstLeadingBit" };
    tr.helper(
        hn,
        &format!(
            "fn {hn}(b: vec4<u32>) -> u32 {{
  for (var k = 0u; k < 4u; k = k + 1u) {{
    let i = {idx};
    if (b[i] != 0u) {{ return i * 32u + {fb}(b[i]); }}
  }}
  return 0u;
}}"
        ),
    )
}

/// The lane of the first invocation of the subgroup that is not `excluded` (a WGSL bool), as a `let`.
fn first_lane(tr: &mut Translator, excluded: &str, pre: &mut Vec<String>) -> String {
    let f = bit_helper(tr, true);
    let l = tr.fresh("sgf");
    pre.push(format!("let {l} = {f}(subgroupBallot(!{excluded}));"));
    l
}

/// Bits [0, n) of a ballot (n <= 128).
fn low_mask(tr: &mut Translator) -> Result<String> {
    Ok(tr.helper(
        "_w_sgmask",
        "fn _w_sgmask(n: u32) -> vec4<u32> {
  var r = vec4<u32>(0u);
  for (var i = 0u; i < 4u; i = i + 1u) {
    let b = min(n, 32u * (i + 1u)) - min(n, 32u * i);
    r[i] = select((1u << b) - 1u, 0xffffffffu, b == 32u);
  }
  return r;
}",
    ))
}

/// gl_Subgroup*Mask (GL_KHR_shader_subgroup_ballot).
pub fn subgroup_mask(tr: &mut Translator, name: &str, inv: &str, size: &str) -> Result<String> {
    let m = low_mask(tr)?;
    Ok(match name {
        "gl_SubgroupEqMask" => format!("({m}({inv} + 1u) ^ {m}({inv}))"),
        "gl_SubgroupGeMask" => format!("({m}({size}) & ~{m}({inv}))"),
        "gl_SubgroupGtMask" => format!("({m}({size}) & ~{m}({inv} + 1u))"),
        "gl_SubgroupLeMask" => format!("{m}({inv} + 1u)"),
        _ => format!("{m}({inv})"),
    })
}

static RE_NARGS2: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^subgroup(Broadcast|BallotBitExtract|Shuffle|ShuffleXor|ShuffleUp|ShuffleDown|Clustered.*|QuadBroadcast|Partitioned.*)$").unwrap()
});
static RE_PARTITIONED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^subgroupPartitioned(Inclusive|Exclusive)?(Add|Mul|Min|Max|And|Or|Xor)NV$").unwrap());
static RE_ARITH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^subgroup(Inclusive|Exclusive|Clustered)?(Add|Mul|Min|Max|And|Or|Xor)$").unwrap());

fn ev_effects(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.effects = true;
    r
}

fn simple_ev(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.simple = true;
    r
}

/// `u(i)` of emitSubgroup: argument `i` converted to uint and hoisted.
fn u_arg(tr: &mut Translator, args: &[EV], i: usize, line: i64, pre: &mut Vec<String>) -> Result<String> {
    let c = tr.coerce(&args[i], &UINT, line)?;
    Ok(tr.hoist(&c, pre, false)?.code)
}

/// `valueArg()` of emitSubgroup.
fn value_arg(tr: &Translator, args: &[EV], name: &str, line: i64) -> Result<EV> {
    let t = &args[0].ty;
    let s = scalar_kind(t);
    if !matches!(t, GType::Scalar(_) | GType::Vector(..)) || s.is_none() {
        return tr.fail(line, format!("'{name}': the value must be a scalar or vector"));
    }
    Ok(args[0].clone())
}

/// Whether a quad operation on `args[0]` follows the quads of a compute derivative group (workgroup memory exchange) rather than the
/// subgroup's: the shader has a group and the value is made of 32-bit words.
fn quad_by_group(tr: &Translator, args: &[EV]) -> bool {
    tr.stage == ShaderStage::Compute
        && tr.derivative_group.is_some()
        && args.first().is_some_and(|a| {
            matches!(a.ty, GType::Scalar(_) | GType::Vector(_, 1..=4))
                && matches!(scalar_kind(&a.ty), Some(ScalarKind::Float | ScalarKind::Int | ScalarKind::Uint | ScalarKind::Bool))
        })
}

/// The flag of the invocations a shader has demoted, when it demotes any (they do not take part in the votes).
fn demoted(tr: &mut Translator) -> Option<String> {
    (tr.stage == ShaderStage::Fragment && tr.has_demoted_flag()).then(|| tr.demoted_flag())
}

/// The invocations that take no part in the votes and ballots: the demoted ones, and in a predicated function on native subgroups
/// the inactive ones (see [`predicated_out`]).
fn excluded(tr: &mut Translator) -> Option<String> {
    let d = demoted(tr);
    match predicated_out(tr) {
        Some(p) => Some(match d {
            Some(d) => format!("({p} || {d})"),
            None => p,
        }),
        None => d,
    }
}

/// In a predicated function on native subgroups (`Translator::sg_native_predicated`) every invocation of the subgroup runs every
/// operation: those that are not at it in the program (inactive, or terminated) take no part in it. `None` elsewhere.
fn predicated_out(tr: &mut Translator) -> Option<String> {
    if !tr.sg_native_predicated() {
        return None;
    }
    tr.sg_predicated_lib();
    Some("(!(_wsg_act && _wsg_live))".to_string())
}

/// `excluded` where the operation took no account of demoted invocations before: only in a predicated function.
fn predicated_excluded(tr: &mut Translator) -> Option<String> {
    if tr.sg_native_predicated() {
        excluded(tr)
    } else {
        None
    }
}

/// Set by the Vulkan driver on a device without WGSL's subgroups: a subgroup is its one invocation (`minSubgroupSize` =
/// `maxSubgroupSize` = 1, which the specification allows), so every operation has its value without any WGSL subgroup builtin.
static SINGLE_INVOCATION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`SINGLE_INVOCATION`].
pub fn set_single_invocation_subgroups(single: bool) {
    SINGLE_INVOCATION.store(single, std::sync::atomic::Ordering::Relaxed);
}

/// See [`SINGLE_INVOCATION`].
pub fn single_invocation_subgroups() -> bool {
    SINGLE_INVOCATION.load(std::sync::atomic::Ordering::Relaxed)
}

/// The operation `name` on a subgroup of one invocation (see [`SINGLE_INVOCATION`]).
fn emit_single_invocation(tr: &mut Translator, name: &str, raw_args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<Option<EV>> {
    let mut args: Vec<EV> = Vec::new();
    for a in raw_args {
        let v = tr.value(a)?;
        args.push(tr.hoist(&v, pre, false)?);
    }
    let uvec4 = vec(ScalarKind::Uint, 4);
    match name {
        "subgroupBarrier" | "subgroupMemoryBarrier" | "subgroupMemoryBarrierBuffer" | "subgroupMemoryBarrierImage" | "subgroupMemoryBarrierShared" => {
            return Ok(Some(EV::new("", VOID)));
        }
        "subgroupElect" => {
            let code = match demoted(tr) {
                Some(d) => format!("(!{d})"),
                None => "true".to_string(),
            };
            return Ok(Some(EV::new(code, BOOL)));
        }
        "subgroupAll" | "subgroupQuadAll" | "subgroupAny" | "subgroupQuadAny" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let all = name.ends_with("All");
            let code = match demoted(tr) {
                Some(d) if all => format!("({} || {d})", c.code),
                Some(d) => format!("({} && !{d})", c.code),
                None => c.code,
            };
            return Ok(Some(EV::new(code, BOOL)));
        }
        "subgroupAllEqual" => return Ok(Some(EV::new("true", BOOL))),
        "subgroupBroadcast" | "subgroupBroadcastFirst" | "subgroupShuffle" | "subgroupShuffleXor" | "subgroupShuffleUp" | "subgroupShuffleDown" | "subgroupRotate"
        | "subgroupClusteredRotate" | "subgroupQuadBroadcast" | "subgroupQuadSwapHorizontal" | "subgroupQuadSwapVertical" | "subgroupQuadSwapDiagonal" => {
            return value_arg(tr, &args, name, line).map(Some);
        }
        "subgroupBallot" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let p = match demoted(tr) {
                Some(d) => format!("({} && !{d})", c.code),
                None => c.code,
            };
            return Ok(Some(EV::new(format!("vec4<u32>(select(0u, 1u, {p}), 0u, 0u, 0u)"), uvec4)));
        }
        "subgroupPartitionNV" => return Ok(Some(EV::new("vec4<u32>(1u, 0u, 0u, 0u)", uvec4))),
        _ => {}
    }
    if name.starts_with("subgroupBallot") || name == "subgroupInverseBallot" {
        let bc = tr.coerce(&args[0], &uvec4, line)?;
        let b = tr.hoist(&bc, pre, false)?.code;
        let lane = format!("({b}.x & 1u)");
        return Ok(Some(match name {
            "subgroupInverseBallot" => EV::new(format!("({lane} != 0u)"), BOOL),
            "subgroupBallotBitExtract" => {
                let i = u_arg(tr, &args, 1, line, pre)?;
                EV::new(format!("((({b}[min({i}, 127u) >> 5u] >> (min({i}, 127u) & 31u)) & 1u) != 0u)"), BOOL)
            }
            "subgroupBallotBitCount" | "subgroupBallotInclusiveBitCount" => EV::new(lane, UINT),
            _ => EV::new("0u", UINT),
        }));
    }
    let Some(mm) = RE_PARTITIONED.captures(name).or_else(|| RE_ARITH.captures(name)) else {
        return Ok(None);
    };
    let v = value_arg(tr, &args, name, line)?;
    if mm.get(1).is_some_and(|m| m.as_str() == "Exclusive") {
        let op = OPS.iter().copied().find(|o| o.as_str() == &mm[2]).unwrap_or(Op::Add);
        let code = identity(tr, op, &v.ty)?;
        return Ok(Some(EV::new(code, v.ty)));
    }
    Ok(Some(v))
}

pub fn emit_subgroup(tr: &mut Translator, name: &str, raw_args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<Option<EV>> {
    let ext = subgroup_function_extension(name).unwrap_or("undefined");
    if !subgroup_extension_enabled(tr, ext) {
        return tr.fail(line, format!("'{name}' requires {ext}"));
    }
    // (A Vulkan device without WGSL's subgroups: subgroups of four, emulated.)
    if tr.sg_emulated() {
        return crate::subgroup_emu::emit_emulated(tr, name, raw_args, line, pre);
    }
    // (A device without subgroups, Vulkan's or OpenGL's: a subgroup is its one invocation.)
    if single_invocation_subgroups() || tr.opts.features.no_subgroups {
        return emit_single_invocation(tr, name, raw_args, line, pre);
    }
    tr.use_subgroups();
    let inv = "gl_SubGroupInvocationARB";
    let size = "gl_SubGroupSizeARB";
    let nargs = if name.starts_with("subgroupMemoryBarrier") || name == "subgroupBarrier" || name == "subgroupElect" {
        0
    } else if name == "subgroupClusteredRotate" {
        3
    } else if name == "subgroupRotate" || RE_NARGS2.is_match(name) {
        2
    } else {
        1
    };
    if raw_args.len() != nargs {
        return tr.fail(line, format!("'{name}': expected {nargs} argument(s)"));
    }
    let mut args: Vec<EV> = Vec::new();
    for a in raw_args {
        let v = tr.value(a)?;
        args.push(tr.hoist(&v, pre, false)?);
    }
    match name {
        "subgroupBarrier" | "subgroupMemoryBarrier" | "subgroupMemoryBarrierBuffer" | "subgroupMemoryBarrierImage" | "subgroupMemoryBarrierShared" => {
            if name == "subgroupMemoryBarrierShared" && tr.stage != ShaderStage::Compute {
                return tr.fail(line, "subgroupMemoryBarrierShared() is only available in compute shaders");
            }
            // Active invocations of the subgroup meet at a subgroup operation (WGSL has no subgroup-scope fences).
            pre.push("_ = subgroupBallot(true);".to_string());
            return Ok(Some(EV::new("", VOID)));
        }
        "subgroupElect" => {
            // (The first invocation that takes part: WGSL's would elect an inactive one of a predicated function.)
            if let Some(e) = predicated_excluded(tr) {
                let f = first_lane(tr, &e, pre);
                return Ok(Some(ev_effects(format!("(!{e} && {inv} == {f})"), BOOL)));
            }
            return Ok(Some(ev_effects("subgroupElect()".into(), BOOL)));
        }
        "subgroupAll" | "subgroupAny" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            // A demoted invocation is not part of the votes: it is for All what it cannot be against, and for Any what it cannot be for.
            let p = match excluded(tr) {
                Some(d) if name == "subgroupAll" => format!("({} || {d})", c.code),
                Some(d) => format!("({} && !{d})", c.code),
                None => c.code,
            };
            return Ok(Some(ev_effects(format!("{name}({p})"), BOOL)));
        }
        // GL_EXT_shader_quad_control: the predicate of the active invocations of the quad (the bits of the quad in the ballots).
        "subgroupQuadAny" | "subgroupQuadAll" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let nibble = |p: &str| format!("((subgroupBallot({p})[{inv} >> 5u] >> ({inv} & 28u)) & 15u)");
            let (p, taking) = match predicated_excluded(tr) {
                Some(e) => (format!("({} && !{e})", c.code), format!("!{e}")),
                None => (c.code.clone(), "true".to_string()),
            };
            let code = if name == "subgroupQuadAny" { format!("({} != 0u)", nibble(&p)) } else { format!("(({} & ~{}) == 0u)", nibble(&taking), nibble(&p)) };
            return Ok(Some(ev_effects(code, BOOL)));
        }
        "subgroupAllEqual" => {
            let v = value_arg(tr, &args, name, line)?;
            let e = predicated_excluded(tr);
            let l = match &e {
                Some(e) => {
                    let f = first_lane(tr, e, pre);
                    lanes(tr, &v, &|c| format!("subgroupShuffle({c}, {f})"))?
                }
                None => lanes(tr, &v, &|c| format!("subgroupBroadcastFirst({c})"))?,
            };
            let first = tr.hoist(&l, pre, false)?;
            let eq = tr.arith("==", &v, &first, line, pre)?;
            let p = match &e {
                Some(e) => format!("({} || {e})", eq.code),
                None => eq.code,
            };
            return Ok(Some(ev_effects(format!("subgroupAll({p})"), BOOL)));
        }
        "subgroupQuadBroadcast" | "subgroupQuadSwapHorizontal" | "subgroupQuadSwapVertical" | "subgroupQuadSwapDiagonal"
            if quad_by_group(tr, &args) =>
        {
            // The quads of a derivative group are not the subgroup's: the values are exchanged through workgroup memory.
            let v = value_arg(tr, &args, name, line)?;
            let v = tr.hoist(&v, pre, false)?;
            let read = if name == "subgroupQuadBroadcast" {
                let id = u_arg(tr, &args, 1, line, pre)?;
                tr.compute_quad_read(&v, &|_| id.clone(), pre)?
            } else {
                let x = match name {
                    "subgroupQuadSwapHorizontal" => 1,
                    "subgroupQuadSwapVertical" => 2,
                    _ => 3,
                };
                tr.compute_quad_read(&v, &|own| format!("({own} ^ {x}u)"), pre)?
            };
            if let Some(mut r) = read {
                r.effects = true;
                return Ok(Some(r));
            }
            return tr.fail(line, format!("'{name}': the value cannot be exchanged through workgroup memory"));
        }
        "subgroupBroadcast" | "subgroupShuffle" | "subgroupShuffleXor" | "subgroupShuffleUp" | "subgroupShuffleDown" | "subgroupQuadBroadcast" => {
            let v = value_arg(tr, &args, name, line)?;
            let cv = raw_args[1].const_val.as_ref();
            let mut fn_ = if name == "subgroupQuadBroadcast" { "quadBroadcast".to_string() } else { name.to_string() };
            let mut id = u_arg(tr, &args, 1, line, pre)?;
            if (name == "subgroupBroadcast" || name == "subgroupQuadBroadcast") && cv.is_none() {
                // WGSL wants a constant index; a dynamic one (SPIR-V 1.5 rules) is a shuffle.
                if name == "subgroupQuadBroadcast" {
                    id = format!("(({inv} & ~3u) + {id})");
                }
                fn_ = "subgroupShuffle".to_string();
            } else if let Some(cv) = cv {
                id = format!("{}u", jsnum::fmt(num(cv.v.first())));
            }
            let mut r = lanes(tr, &v, &|c| format!("{fn_}({c}, {id})"))?;
            r.effects = true;
            return Ok(Some(r));
        }
        "subgroupRotate" | "subgroupClusteredRotate" => {
            // The lane `delta` places above this one (inside its cluster), wrapping.
            let v = value_arg(tr, &args, name, line)?;
            let delta = u_arg(tr, &args, 1, line, pre)?;
            let id = if name == "subgroupRotate" {
                format!("(({inv} + {delta}) % {size})")
            } else {
                let cs = raw_args[2].const_val.as_ref().map_or(1, |c| num(c.v.first()) as u32).max(1);
                let m = cs.wrapping_sub(1);
                format!("(({inv} & ~{m}u) + ((({inv} & {m}u) + {delta}) & {m}u))")
            };
            let mut r = lanes(tr, &v, &|c| format!("subgroupShuffle({c}, {id})"))?;
            r.effects = true;
            return Ok(Some(r));
        }
        "subgroupBroadcastFirst" => {
            let v = value_arg(tr, &args, name, line)?;
            let mut r = match predicated_excluded(tr) {
                Some(e) => {
                    let f = first_lane(tr, &e, pre);
                    lanes(tr, &v, &|c| format!("subgroupShuffle({c}, {f})"))?
                }
                None => lanes(tr, &v, &|c| format!("subgroupBroadcastFirst({c})"))?,
            };
            r.effects = true;
            return Ok(Some(r));
        }
        "subgroupQuadSwapHorizontal" => {
            let v = value_arg(tr, &args, name, line)?;
            let mut r = lanes(tr, &v, &|c| format!("quadSwapX({c})"))?;
            r.effects = true;
            return Ok(Some(r));
        }
        "subgroupQuadSwapVertical" => {
            let v = value_arg(tr, &args, name, line)?;
            let mut r = lanes(tr, &v, &|c| format!("quadSwapY({c})"))?;
            r.effects = true;
            return Ok(Some(r));
        }
        "subgroupQuadSwapDiagonal" => {
            let v = value_arg(tr, &args, name, line)?;
            let mut r = lanes(tr, &v, &|c| format!("quadSwapDiagonal({c})"))?;
            r.effects = true;
            return Ok(Some(r));
        }
        "subgroupBallot" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let p = match excluded(tr) {
                Some(d) => format!("({} && !{d})", c.code),
                None => c.code,
            };
            return Ok(Some(ev_effects(format!("subgroupBallot({p})"), vec(ScalarKind::Uint, 4))));
        }
        _ => {}
    }
    let uvec4 = vec(ScalarKind::Uint, 4);
    if name == "subgroupPartitionNV" {
        // The invocations whose value equals this one's (active invocations only).
        let v = value_arg(tr, &args, name, line)?;
        let acc = tr.fresh("sgp");
        let ball = tr.fresh("sgb");
        let k = tr.fresh("sgk");
        let x = tr.fresh("sgx");
        let mut body: Vec<String> = Vec::new();
        let eq = tr.arith("==", &simple_ev(x.clone(), v.ty.clone()), &v, line, &mut body)?;
        let lane = lanes(tr, &v, &|c| format!("subgroupShuffle({c}, {k})"))?;
        let taking = predicated_excluded(tr).map_or("true".to_string(), |e| format!("!{e}"));
        pre.push(format!("var {acc} = vec4<u32>(0u);"));
        pre.push(format!("let {ball} = subgroupBallot({taking});"));
        pre.push(format!("for (var {k} = 0u; {k} < {size}; {k} = {k} + 1u) {{"));
        pre.push(format!("  let {x} = {};", lane.code));
        pre.extend(body.iter().map(|l| format!("  {l}")));
        pre.push(format!(
            "  if ((({ball}[{k} >> 5u] >> ({k} & 31u)) & 1u) != 0u && {}) {{ {acc}[{k} >> 5u] = {acc}[{k} >> 5u] | (1u << ({k} & 31u)); }}",
            eq.code
        ));
        pre.push("}".to_string());
        return Ok(Some(simple_ev(acc, uvec4)));
    }
    if name.starts_with("subgroupBallot") || name == "subgroupInverseBallot" {
        if let Some(r) = emit_ballot_bits(tr, name, &args, line, pre, inv, size)? {
            return Ok(Some(r));
        }
    }
    // Arithmetic: subgroup<op>, subgroupInclusive<op>, subgroupExclusive<op>, subgroupClustered<op>.
    let pm = RE_PARTITIONED.captures(name);
    let is_pm = pm.is_some();
    let Some(mm) = pm.or_else(|| RE_ARITH.captures(name)) else {
        return Ok(None);
    };
    let mode = mm.get(1).map(|x| x.as_str()).unwrap_or("");
    // Partitioned operations: over the invocations of the ballot (a uvec4 argument) only, always emulated.
    let partition: Option<String> = if is_pm {
        let c = tr.coerce(&args[1], &uvec4, line)?;
        Some(tr.hoist(&c, pre, false)?.code)
    } else {
        None
    };
    let op = match &mm[2] {
        "Add" => Op::Add,
        "Mul" => Op::Mul,
        "Min" => Op::Min,
        "Max" => Op::Max,
        "And" => Op::And,
        "Or" => Op::Or,
        _ => Op::Xor,
    };
    let v = value_arg(tr, &args, name, line)?;
    let t = v.ty.clone();
    let s = scalar_kind(&t).unwrap_or(ScalarKind::Float);
    let bitwise = matches!(op, Op::And | Op::Or | Op::Xor);
    let bad = if bitwise {
        !matches!(s, ScalarKind::Int | ScalarKind::Uint | ScalarKind::Bool | ScalarKind::Int64 | ScalarKind::Uint64)
    } else {
        s == ScalarKind::Bool
    };
    if bad {
        return tr.fail(line, format!("'{name}': invalid value type"));
    }
    let mut cluster = 0.0f64;
    if mode == "Clustered" {
        let c = raw_args[1].const_val.as_ref();
        cluster = match c {
            Some(c) => num(c.v.first()),
            None => 0.0,
        };
        let is_int = cluster.is_finite() && cluster.fract() == 0.0;
        if c.is_none() || !is_int || cluster < 1.0 || (to_int32(cluster) & to_int32(cluster - 1.0)) != 0 {
            return tr.fail(line, format!("'{name}': the cluster size must be a constant power of two"));
        }
    }
    // (In a predicated function the invocations that take no part give the identity of the operation.)
    let out = predicated_excluded(tr);
    let operand = match &out {
        Some(e) => format!("select({}, {}, !{e})", identity(tr, op, &t)?, v.code),
        None => v.code.clone(),
    };
    let native = partition.is_none() && matches!(s, ScalarKind::Float | ScalarKind::Float16 | ScalarKind::Int | ScalarKind::Uint);
    if native && mode.is_empty() {
        let f = format!("subgroup{}", op.as_str());
        let code = tr.half_round(&format!("{f}({operand})"), &t)?;
        return Ok(Some(ev_effects(code, t)));
    }
    if native && (op == Op::Add || op == Op::Mul) && (mode == "Inclusive" || mode == "Exclusive") {
        let code = tr.half_round(&format!("subgroup{mode}{}({operand})", op.as_str()), &t)?;
        return Ok(Some(ev_effects(code, t)));
    }
    if s == ScalarKind::Bool && mode.is_empty() && partition.is_none() {
        let n = comps(&t);
        let u_t = if n == 1 { "u32".to_string() } else { format!("vec{n}<u32>") };
        let f = format!("subgroup{}", op.as_str());
        return Ok(Some(ev_effects(format!("({f}(select({u_t}(0u), {u_t}(1u), {operand})) != {u_t}(0u))"), t)));
    }
    // Loop over the invocations of the subgroup (or cluster): every active invocation runs the same iterations.
    let acc = tr.fresh("sga");
    let ball = tr.fresh("sgb");
    let j = tr.fresh("sgj");
    let x = tr.fresh("sgx");
    let k = tr.fresh("sgk");
    let mut body: Vec<String> = Vec::new();
    let acc_ev = simple_ev(acc.clone(), t.clone());
    let x_ev = simple_ev(x.clone(), t.clone());
    let r: EV;
    if op == Op::Add || op == Op::Mul {
        r = tr.arith(if op == Op::Add { "+" } else { "*" }, &acc_ev, &x_ev, line, &mut body)?;
    } else if op == Op::Min || op == Op::Max {
        let mut rr = emit_builtin_call(tr, if op == Op::Min { "min" } else { "max" }, &[acc_ev.clone(), x_ev.clone()], line, &mut body, &[])?
            .ok_or_else(|| CompileError::internal("internal: subgroup min / max"))?;
        // Floating-point min / max ignore NaN operands (as the native reductions; VK-GL-CTS subgroups checks scans and
        // clustered operations against a NaN-skipping reference).
        if s == ScalarKind::Float || s == ScalarKind::Float16 {
            let nan = emit_builtin_call(tr, "isnan", &[x_ev.clone()], line, &mut body, &[])?
                .ok_or_else(|| CompileError::internal("internal: subgroup isnan"))?;
            rr = EV::new(format!("select({}, {acc}, {})", rr.code, nan.code), t.clone());
        }
        r = rr;
    } else if s == ScalarKind::Bool {
        let o = if op == Op::And { "&" } else if op == Op::Or { "|" } else { "!=" };
        r = EV::new(format!("({acc} {o} {x})"), t.clone());
    } else {
        r = tr.arith(if op == Op::And { "&" } else if op == Op::Or { "|" } else { "^" }, &acc_ev, &x_ev, line, &mut body)?;
    }
    let start = if cluster != 0.0 { format!("({inv} & ~{}u)", jsnum::fmt(cluster - 1.0)) } else { "0u".to_string() };
    let end = if cluster != 0.0 { format!("{}u", jsnum::fmt(cluster)) } else { size.to_string() };
    let mut cond = match mode {
        "Inclusive" => format!(" && {j} <= {inv}"),
        "Exclusive" => format!(" && {j} < {inv}"),
        _ => String::new(),
    };
    if let Some(p) = &partition {
        cond.push_str(&format!(" && (({p}[{j} >> 5u] >> ({j} & 31u)) & 1u) != 0u"));
    }
    let wt = tr.wgsl_type(&t)?;
    let ident = identity(tr, op, &t)?;
    let lane = lanes(tr, &v, &|c| format!("subgroupShuffle({c}, {j})"))?;
    let taking = out.map_or("true".to_string(), |e| format!("!{e}"));
    pre.push(format!("var {acc}: {wt} = {ident};"));
    pre.push(format!("let {ball} = subgroupBallot({taking});"));
    pre.push(format!("for (var {k} = 0u; {k} < {end}; {k} = {k} + 1u) {{"));
    pre.push(format!("  let {j} = {start} + {k};"));
    pre.push(format!("  let {x} = {};", lane.code));
    pre.push(format!("  if ((({ball}[{j} >> 5u] >> ({j} & 31u)) & 1u) != 0u{cond}) {{"));
    pre.extend(body.iter().map(|l| format!("    {l}")));
    pre.push(format!("    {acc} = {};", r.code));
    pre.push("  }".to_string());
    pre.push("}".to_string());
    Ok(Some(simple_ev(acc, t)))
}
