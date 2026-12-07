//! Subgroups without WGSL's (a Vulkan device whose WebGPU lacks the optional `subgroups` feature): subgroups of [`SIZE`]
//! invocations, emulated.
//!
//! Each invocation of the shader stays one WGSL invocation; a subgroup is four of them: four consecutive local invocation
//! indices in the stages that run as compute passes (compute, and the vertex, tessellation, geometry, task and mesh stages that
//! use subgroups), the 2x2 pixel quad in a fragment shader (lane `x + 2 * y` of the quad, so that a subgroup is a quad and the
//! quad operations and derivatives agree). The invocations of a subgroup exchange their values one 32-bit word at a time:
//!
//! - in a compute pass through two workgroup arrays (the words and the activity of each invocation), between two workgroup
//!   barriers;
//! - in a fragment shader through fine derivatives: a word is two 16-bit halves held exactly as floats, and the horizontal,
//!   vertical and diagonal neighbours of the quad are the value plus or minus the derivatives (no barrier, no memory).
//!
//! Every subgroup operation is then a loop over the four values of the subgroup and the mask of its active invocations.
//!
//! The exchange needs every invocation of the workgroup (of the quad) to take part, which divergent control flow does not give:
//! the SPIR-V front end emits the functions that use subgroup operations *predicated* (see `spirv::frontend::control_flow`): their
//! control flow is the same for all invocations, an invocation that would not run a part of it is inactive there (the private
//! `_wsg_act`), every effect is made by the active invocations only, and a loop runs until no invocation of the workgroup (of the
//! quad) is still in it. The active invocations of a subgroup at an operation are those that are at it in the SPIR-V program:
//! the masks reconverge where the program's constructs do (maximal reconvergence).
//!
//! Helper invocations (and demoted ones) run the code, as WGSL's do, but take no part in the operations but the quad ones.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

use regex::Regex;

use crate::builtins::emit_builtin_call;
use crate::consteval::num;
use crate::error::{CompileError, Result};
use crate::translator::stage_types::ShaderStage;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{scalar_kind, vec, GType, ScalarKind, BOOL, UINT, VOID};

/// The size of an emulated subgroup.
pub const SIZE: u32 = 4;

/// Set by the Vulkan driver on a device without WGSL's subgroups.
static EMULATED: AtomicBool = AtomicBool::new(false);

/// See [`EMULATED`].
pub fn set_emulated_subgroups(on: bool) {
    EMULATED.store(on, Ordering::Relaxed);
}

/// See [`EMULATED`].
pub fn emulated_subgroups() -> bool {
    EMULATED.load(Ordering::Relaxed)
}

/// The marker (an enable the linker drops) of a module that emulates subgroups.
pub const ENABLE: &str = "_subgroups_emu";

/// The marker (an enable the linker drops) of a module whose functions with subgroup operations are predicated on native subgroups
/// (`Translator::sg_native_predicated`).
pub const PREDICATED: &str = "_subgroups_pred";

/// The invocation's lane in its subgroup (a private the entry point sets).
pub const LANE: &str = "gl_SubGroupInvocationARB";

/// The workgroup arrays of a compute pass have a word per invocation: this many when the translator does not know the size of
/// the workgroup (the passes that run the other stages have at most this many).
const PASS_INVOCATIONS: i64 = 64;

/// The bytes of workgroup memory the emulation takes in a workgroup of `invocations` (four words and an activity word per invocation,
/// four invocations a subgroup, and the word of the loops' condition).
pub fn workgroup_bytes(invocations: u64) -> u64 {
    (5 * invocations.div_ceil(4) * 4 + 1) * 4
}

impl Translator {
    /// Whether subgroups are emulated in this module (see the module's documentation).
    pub fn sg_emulated(&self) -> bool {
        emulated_subgroups() && self.vulkan_env() && !self.opts.features.no_subgroups
    }

    /// Whether the functions with subgroup operations are predicated on native subgroups: a SPIR-V module that asks for maximal
    /// reconvergence (`MaximallyReconvergesKHR`), which WGSL's subgroups do not give (see `spirv::frontend::predicated`).
    pub fn sg_native_predicated(&self) -> bool {
        self.maximal_reconvergence
            && self.vulkan_env()
            && !self.sg_emulated()
            && !self.opts.features.no_subgroups
            && !crate::subgroup::single_invocation_subgroups()
    }

    /// Declares the state of the predicated functions on native subgroups (once).
    pub(crate) fn sg_predicated_lib(&mut self) {
        if self.enables.contains(PREDICATED) {
            return;
        }
        self.enables.insert(PREDICATED.to_string());
        self.use_subgroups();
        for g in ["var<private> _wsg_act: bool = true;", "var<private> _wsg_live: bool = true;", "var<private> _wsg_dead: bool;"] {
            self.globals.push(g.to_string());
        }
    }

    /// Declares the state of the predicated functions (`_wsg_act`, ...): with the emulation, or alone on native subgroups.
    pub(crate) fn sg_pred_state(&mut self) {
        if self.sg_native_predicated() {
            self.sg_predicated_lib();
        } else {
            self.sg_emu_lib();
        }
    }

    /// Declares what the emulation needs (once).
    pub(crate) fn sg_emu_lib(&mut self) {
        if self.enables.contains(ENABLE) {
            return;
        }
        self.enables.insert(ENABLE.to_string());
        self.use_subgroups();
        for g in [
            "var<private> _wsg_act: bool = true;",
            "var<private> _wsg_live: bool = true;",
            "var<private> _wsg_dead: bool;",
            "var<private> _wsg_r: array<u32, 4>;",
            "var<private> _wsg_m: u32;",
            "var<private> _wsg_mq: u32;",
        ] {
            self.globals.push(g.to_string());
        }
        // The exchange: `_wsg_put` hands four words of every invocation of the subgroup to the others, `_wsg_lane(l)` is then those of
        // lane `l`, `_wsg_mask()` the lanes that take part and `_wsg_amask()` the active ones (helpers too).
        if self.stage == ShaderStage::Fragment {
            self.globals.push("var<private> _wsg_q: array<vec4<u32>, 4>;".to_string());
            self.globals.push("var<private> _wsg_qa: array<u32, 4>;".to_string());
            self.helper(
                "_wsg_put",
                "fn _wsg_put(v: vec4<u32>) {
  let l = gl_SubGroupInvocationARB & 3u;
  // (Two exact halves of each word, and the activity, through the fine derivatives of the quad.)
  let a = f32(select(0u, 1u, _wsg_act) | select(0u, 2u, _wsg_act && _wsg_live));
  let lo = vec4<f32>(v & vec4<u32>(0xffffu));
  let hi = vec4<f32>(v >> vec4<u32>(16u));
  let sx = select(1.0f, -1.0f, (l & 1u) != 0u);
  let sy = select(1.0f, -1.0f, (l & 2u) != 0u);
  let hl = lo + sx * dpdxFine(lo);
  let hh = hi + sx * dpdxFine(hi);
  let ha = a + sx * dpdxFine(a);
  let ul = lo + sy * dpdyFine(lo);
  let uh = hi + sy * dpdyFine(hi);
  let ua = a + sy * dpdyFine(a);
  let dl = hl + sy * dpdyFine(hl);
  let dh = hh + sy * dpdyFine(hh);
  let da = ha + sy * dpdyFine(ha);
  _wsg_q[l] = v;
  _wsg_q[l ^ 1u] = vec4<u32>(round(max(hl, vec4<f32>(0.0f)))) | (vec4<u32>(round(max(hh, vec4<f32>(0.0f)))) << vec4<u32>(16u));
  _wsg_q[l ^ 2u] = vec4<u32>(round(max(ul, vec4<f32>(0.0f)))) | (vec4<u32>(round(max(uh, vec4<f32>(0.0f)))) << vec4<u32>(16u));
  _wsg_q[l ^ 3u] = vec4<u32>(round(max(dl, vec4<f32>(0.0f)))) | (vec4<u32>(round(max(dh, vec4<f32>(0.0f)))) << vec4<u32>(16u));
  _wsg_qa[l] = u32(a);
  _wsg_qa[l ^ 1u] = u32(round(max(ha, 0.0f)));
  _wsg_qa[l ^ 2u] = u32(round(max(ua, 0.0f)));
  _wsg_qa[l ^ 3u] = u32(round(max(da, 0.0f)));
}",
            );
            self.helper("_wsg_lane", "fn _wsg_lane(l: u32) -> vec4<u32> {\n  return _wsg_q[l & 3u];\n}");
            self.helper("_wsg_act4", "fn _wsg_act4(i: u32) -> u32 {\n  return _wsg_qa[i];\n}");
        } else {
            let n = if self.stage == ShaderStage::Compute && self.workgroup_size_declared {
                let [x, y, z] = self.workgroup_size;
                (x * y * z).max(1)
            } else {
                PASS_INVOCATIONS
            };
            let n = (n + 3) / 4 * 4;
            for g in [
                "var<private> _wsg_li: u32;".to_string(),
                format!("var<workgroup> _wsg_w: array<vec4<u32>, {n}>;"),
                format!("var<workgroup> _wsg_a: array<u32, {n}>;"),
                "var<workgroup> _wsg_u: u32;".to_string(),
            ] {
                self.globals.push(g);
            }
            self.helper(
                "_wsg_put",
                "fn _wsg_put(v: vec4<u32>) {
  workgroupBarrier();
  _wsg_w[_wsg_li] = v;
  _wsg_a[_wsg_li] = select(0u, 1u, _wsg_act) | select(0u, 2u, _wsg_act && _wsg_live);
  workgroupBarrier();
}",
            );
            self.helper("_wsg_lane", "fn _wsg_lane(l: u32) -> vec4<u32> {\n  return _wsg_w[(_wsg_li & ~3u) + (l & 3u)];\n}");
            self.helper("_wsg_act4", "fn _wsg_act4(i: u32) -> u32 {\n  return _wsg_a[(_wsg_li & ~3u) + i];\n}");
            self.helper(
                "_wsg_any",
                "fn _wsg_any(p: bool) -> bool {
  workgroupBarrier();
  _wsg_u = 0u;
  workgroupBarrier();
  if (p) { _wsg_u = 1u; }
  return workgroupUniformLoad(&_wsg_u) != 0u;
}",
            );
        }
        self.helper(
            "_wsg_mask",
            "fn _wsg_mask() -> u32 {
  return ((_wsg_act4(0u) >> 1u) & 1u) | (_wsg_act4(1u) & 2u) | ((_wsg_act4(2u) << 1u) & 4u) | ((_wsg_act4(3u) << 2u) & 8u);
}",
        );
        self.helper(
            "_wsg_amask",
            "fn _wsg_amask() -> u32 {
  return (_wsg_act4(0u) & 1u) | ((_wsg_act4(1u) & 1u) << 1u) | ((_wsg_act4(2u) & 1u) << 2u) | ((_wsg_act4(3u) & 1u) << 3u);
}",
        );
        self.helper(
            "_wsg_x",
            "fn _wsg_x(v: u32) {
  _wsg_put(vec4<u32>(v, 0u, 0u, 0u));
  for (var i = 0u; i < 4u; i = i + 1u) { _wsg_r[i] = _wsg_lane(i).x; }
  _wsg_m = _wsg_mask();
  _wsg_mq = _wsg_amask();
}",
        );
        if self.stage == ShaderStage::Fragment {
            self.helper(
                "_wsg_any",
                "fn _wsg_any(p: bool) -> bool {
  _wsg_put(vec4<u32>(select(0u, 1u, p), 0u, 0u, 0u));
  return (_wsg_lane(0u).x | _wsg_lane(1u).x | _wsg_lane(2u).x | _wsg_lane(3u).x) != 0u;
}",
            );
        }
    }

    /// The condition that keeps a predicated loop going: some invocation of the workgroup (of the quad) is still in it; on native
    /// subgroups, some invocation of the subgroup (the control flow is then the same for the subgroup, which is all the native
    /// operations need).
    pub fn sg_any(&mut self, p: &str) -> String {
        if self.sg_native_predicated() {
            self.sg_predicated_lib();
            return format!("subgroupAny({p})");
        }
        self.sg_emu_lib();
        format!("_wsg_any({p})")
    }
}

fn comps(t: &GType) -> usize {
    match t {
        GType::Vector(_, n) => *n as usize,
        _ => 1,
    }
}

/// The values of `v` in the four invocations of the subgroup: a variable `array<T, 4>` (the statements go to `pre`), with the
/// variable of the mask of the invocations that take part at the exchange (`m`).
struct Gathered {
    arr: String,
    m: String,
}

/// The mask of the invocations that took part in the last exchange, as a `let`.
fn exchange_mask(tr: &mut Translator, pre: &mut Vec<String>) -> String {
    let m = tr.fresh("sgm");
    pre.push(format!("let {m} = _wsg_m;"));
    m
}

/// The 32-bit words of a value of type `t` (WGSL `wt`) named `v`, and how a value is made again from such words.
fn words_of(t: &GType, wt: &str, v: &str) -> Result<(Vec<String>, Box<dyn Fn(&[String]) -> String>)> {
    let Some(k) = scalar_kind(t) else { return Err(CompileError::internal("subgroup value of no scalar kind")) };
    let n = comps(t);
    let vector = matches!(t, GType::Vector(..));
    let comp = |c: usize| if vector { format!("{v}[{c}]") } else { v.to_string() };
    let wide = matches!(k, ScalarKind::Double | ScalarKind::Int64 | ScalarKind::Uint64);
    let mut words = Vec::new();
    for c in 0..n {
        let x = comp(c);
        match k {
            ScalarKind::Float | ScalarKind::Int => words.push(format!("bitcast<u32>({x})")),
            ScalarKind::Uint => words.push(x),
            ScalarKind::Bool => words.push(format!("select(0u, 1u, {x})")),
            ScalarKind::Float16 => words.push(format!("pack2x16float(vec2<f32>(f32({x}), 0.0f))")),
            _ => {
                words.push(format!("{x}.x"));
                words.push(format!("{x}.y"));
            }
        }
    }
    let one = move |w: &[String]| -> String {
        match k {
            ScalarKind::Float => format!("bitcast<f32>({})", w[0]),
            ScalarKind::Int => format!("bitcast<i32>({})", w[0]),
            ScalarKind::Uint => w[0].clone(),
            ScalarKind::Bool => format!("({} != 0u)", w[0]),
            ScalarKind::Float16 => format!("f16(unpack2x16float({}).x)", w[0]),
            _ => format!("vec2<u32>({}, {})", w[0], w[1]),
        }
    };
    let per = if wide { 2 } else { 1 };
    let wt = wt.to_string();
    let build: Box<dyn Fn(&[String]) -> String> = Box::new(move |w: &[String]| {
        if !vector {
            return one(w);
        }
        let parts: Vec<String> = (0..n).map(|c| one(&w[c * per..(c + 1) * per])).collect();
        format!("{wt}({})", parts.join(", "))
    });
    Ok((words, build))
}

/// The helpers of the values of type `t`: `_wsg_rd*(v, l)` the value of lane `l`, `_wsg_ga*(v)` the values of the four lanes (the
/// masks of the exchange after it), `_wsg_fs*(v)` the value of the first lane that takes part. One exchange of four words takes a
/// value of up to four words (two for a wider one): the module has one copy of each, whatever the operations.
fn type_helpers(tr: &mut Translator, t: &GType) -> Result<String> {
    tr.sg_emu_lib();
    let wt = tr.wgsl_type(t)?;
    let tag: String = wt.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let rd = format!("_wsg_rd{tag}");
    if tr.helper_defs.contains_key(&rd) {
        return Ok(tag);
    }
    let (words, build) = words_of(t, &wt, "v")?;
    let chunks: Vec<&[String]> = words.chunks(4).collect();
    let put = |k: usize| -> String {
        let c = chunks[k];
        let mut w: Vec<String> = c.to_vec();
        while w.len() < 4 {
            w.push("0u".into());
        }
        format!("  _wsg_put(vec4<u32>({}));\n", w.join(", "))
    };
    let comps = ["x", "y", "z", "w"];
    let lane_words = |var: &str, k: usize| -> Vec<String> { (0..chunks[k].len()).map(|j| format!("{var}{k}.{}", comps[j])).collect() };
    // rd
    let mut body = String::new();
    let mut all: Vec<String> = Vec::new();
    for k in 0..chunks.len() {
        body.push_str(&put(k));
        body.push_str(&format!("  let c{k} = _wsg_lane(l);\n"));
        all.extend(lane_words("c", k));
    }
    tr.helper(&rd, &format!("fn {rd}(v: {wt}, l: u32) -> {wt} {{\n{body}  return {};\n}}", build(&all)));
    // fs
    let fs = format!("_wsg_fs{tag}");
    let mut body = String::new();
    for k in 0..chunks.len() {
        body.push_str(&put(k));
        if k == 0 {
            body.push_str("  let f = firstTrailingBit(_wsg_mask()) & 3u;\n");
        }
        body.push_str(&format!("  let c{k} = _wsg_lane(f);\n"));
    }
    tr.helper(&fs, &format!("fn {fs}(v: {wt}) -> {wt} {{\n{body}  return {};\n}}", build(&all)));
    // ga
    let ga = format!("_wsg_ga{tag}");
    let mut body = String::new();
    for k in 0..chunks.len() {
        body.push_str(&put(k));
        for i in 0..4 {
            body.push_str(&format!("  let c{k}_{i} = _wsg_lane({i}u);\n"));
        }
    }
    let lanes: Vec<String> = (0..4)
        .map(|i| {
            let w: Vec<String> = (0..chunks.len()).flat_map(|k| (0..chunks[k].len()).map(move |j| format!("c{k}_{i}.{}", comps[j]))).collect();
            build(&w)
        })
        .collect();
    tr.helper(&ga, &format!("fn {ga}(v: {wt}) -> array<{wt}, 4> {{\n{body}  return array<{wt}, 4>({});\n}}", lanes.join(", ")));
    Ok(tag)
}

fn gather(tr: &mut Translator, v: &EV, pre: &mut Vec<String>) -> Result<Gathered> {
    let tag = type_helpers(tr, &v.ty)?;
    let arr = tr.fresh("sga");
    pre.push(format!("var {arr} = _wsg_ga{tag}({});", v.code));
    let m = tr.fresh("sgm");
    pre.push(format!("let {m} = _wsg_mask();"));
    Ok(Gathered { arr, m })
}

/// The value `v` has in the lane `l` of the subgroup (a WGSL u32 expression).
fn read_lane(tr: &mut Translator, v: &EV, l: &str) -> Result<String> {
    let tag = type_helpers(tr, &v.ty)?;
    Ok(format!("_wsg_rd{tag}({}, {l})", v.code))
}

/// Hoisted value of argument `i` (TS `u(i)`).
fn u_arg(tr: &mut Translator, args: &[EV], i: usize, line: i64, pre: &mut Vec<String>) -> Result<String> {
    let c = tr.coerce(&args[i], &UINT, line)?;
    Ok(tr.hoist(&c, pre, false)?.code)
}

fn value_arg(tr: &Translator, args: &[EV], name: &str, line: i64) -> Result<EV> {
    let t = &args[0].ty;
    if !matches!(t, GType::Scalar(_) | GType::Vector(..)) || scalar_kind(t).is_none() {
        return tr.fail(line, format!("'{name}': the value must be a scalar or vector"));
    }
    Ok(args[0].clone())
}

/// A call of an exchange: an effect (it meets barriers), evaluated where it is.
fn ev_call(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.effects = true;
    r
}

fn simple_ev(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.simple = true;
    r
}

/// The bits of the invocations of the subgroup that take part and for which `p` holds.
/// (Also the mask of the invocations that take part.)
fn ballot_bits(tr: &mut Translator, p: &str, pre: &mut Vec<String>) -> (String, String) {
    tr.sg_emu_lib();
    pre.push(format!("_wsg_x(select(0u, 1u, {p}));"));
    let b = tr.fresh("sgb");
    pre.push(format!("let {b} = (_wsg_r[0] & 1u) | ((_wsg_r[1] & 1u) << 1u) | ((_wsg_r[2] & 1u) << 2u) | ((_wsg_r[3] & 1u) << 3u);"));
    let m = exchange_mask(tr, pre);
    let r = tr.fresh("sgb");
    pre.push(format!("let {r} = {b} & {m};"));
    (r, m)
}

/// The bits of the active invocations of the quad (helpers too) for which `p` holds.
fn quad_bits(tr: &mut Translator, p: &str, pre: &mut Vec<String>) -> String {
    tr.sg_emu_lib();
    pre.push(format!("_wsg_x(select(0u, 1u, {p}));"));
    let b = tr.fresh("sgb");
    pre.push(format!("let {b} = ((_wsg_r[0] & 1u) | ((_wsg_r[1] & 1u) << 1u) | ((_wsg_r[2] & 1u) << 2u) | ((_wsg_r[3] & 1u) << 3u)) & _wsg_mq;"));
    b
}

/// Identity of a reduction as WGSL of type t (see `subgroup::identity`).
fn identity(tr: &mut Translator, op: &str, t: &GType) -> Result<String> {
    crate::subgroup::identity_of(tr, op, t)
}

/// `name` (a GL_KHR_shader_subgroup / NV partitioned function) on emulated subgroups; `None` for a name that is not one.
pub fn emit_emulated(tr: &mut Translator, name: &str, raw_args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<Option<EV>> {
    tr.sg_emu_lib();
    let mut args: Vec<EV> = Vec::new();
    for a in raw_args {
        let v = tr.value(a)?;
        args.push(tr.hoist(&v, pre, false)?);
    }
    let lane = LANE;
    let uvec4 = vec(ScalarKind::Uint, 4);
    let compute = tr.stage != ShaderStage::Fragment;
    match name {
        "subgroupBarrier" | "subgroupMemoryBarrier" | "subgroupMemoryBarrierBuffer" | "subgroupMemoryBarrierImage" | "subgroupMemoryBarrierShared" => {
            if name == "subgroupMemoryBarrierShared" && tr.stage != ShaderStage::Compute {
                return tr.fail(line, "subgroupMemoryBarrierShared() is only available in compute shaders");
            }
            // The invocations of a subgroup are invocations of the workgroup: its barrier orders them (the predicated control
            // flow brings them all to it).
            if compute {
                pre.push("storageBarrier();".to_string());
                pre.push("workgroupBarrier();".to_string());
            }
            return Ok(Some(EV::new("", VOID)));
        }
        "subgroupElect" => {
            pre.push("_wsg_x(0u);".to_string());
            let m = exchange_mask(tr, pre);
            return Ok(Some(EV::new(format!("(({m} != 0u) && firstTrailingBit({m}) == {lane})"), BOOL)));
        }
        "subgroupAll" | "subgroupAny" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let c = tr.hoist(&c, pre, false)?;
            let (b, m) = ballot_bits(tr, &c.code, pre);
            let code = if name == "subgroupAll" { format!("({b} == {m})") } else { format!("({b} != 0u)") };
            return Ok(Some(EV::new(code, BOOL)));
        }
        "subgroupQuadAny" | "subgroupQuadAll" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let c = tr.hoist(&c, pre, false)?;
            let b = quad_bits(tr, &c.code, pre);
            let code = if name == "subgroupQuadAny" { format!("({b} != 0u)") } else { format!("({b} == _wsg_mq)") };
            return Ok(Some(EV::new(code, BOOL)));
        }
        "subgroupBallot" => {
            let c = tr.coerce(&args[0], &BOOL, line)?;
            let c = tr.hoist(&c, pre, false)?;
            let (b, _) = ballot_bits(tr, &c.code, pre);
            return Ok(Some(EV::new(format!("vec4<u32>({b}, 0u, 0u, 0u)"), uvec4)));
        }
        "subgroupAllEqual" => {
            let v = value_arg(tr, &args, name, line)?;
            let g = gather(tr, &v, pre)?;
            let first = simple_ev(format!("{}[firstTrailingBit({}) & 3u]", g.arr, g.m), v.ty.clone());
            let (r, i) = (tr.fresh("sge"), tr.fresh("sgi"));
            let x = simple_ev(format!("{}[{i}]", g.arr), v.ty.clone());
            let mut body = Vec::new();
            let eq = tr.arith("==", &x, &first, line, &mut body)?;
            pre.push(format!("var {r} = true;"));
            pre.push(format!("for (var {i} = 0u; {i} < 4u; {i} = {i} + 1u) {{"));
            pre.extend(body.iter().map(|l| format!("  {l}")));
            pre.push(format!("  if ((({} >> {i}) & 1u) != 0u && !({})) {{ {r} = false; }}", g.m, eq.code));
            pre.push("}".to_string());
            return Ok(Some(EV::new(r, BOOL)));
        }
        "subgroupBroadcast" | "subgroupShuffle" | "subgroupShuffleXor" | "subgroupShuffleUp" | "subgroupShuffleDown" | "subgroupQuadBroadcast"
        | "subgroupRotate" | "subgroupClusteredRotate" => {
            let v = value_arg(tr, &args, name, line)?;
            // A constant lane (or distance) that leaves the subgroup for every invocation reads a value the specification leaves
            // undefined: no exchange (a shader that tries every lane up to the largest subgroup size would otherwise compile one
            // per lane it can never read).
            let out_of_group = matches!(name, "subgroupBroadcast" | "subgroupShuffle" | "subgroupShuffleXor" | "subgroupShuffleUp" | "subgroupShuffleDown")
                && raw_args[1].const_val.as_ref().is_some_and(|c| num(c.v.first()) >= f64::from(SIZE));
            if out_of_group {
                return Ok(Some(v));
            }
            let id = u_arg(tr, &args, 1, line, pre)?;
            let idx = match name {
                "subgroupShuffleXor" => format!("({lane} ^ {id})"),
                "subgroupShuffleUp" => format!("({lane} - {id})"),
                "subgroupShuffleDown" | "subgroupRotate" => format!("({lane} + {id})"),
                "subgroupClusteredRotate" => {
                    let cs = raw_args[2].const_val.as_ref().map_or(1, |c| num(c.v.first()) as u32).max(1);
                    let m = cs.wrapping_sub(1);
                    format!("(({lane} & ~{m}u) + ((({lane} & {m}u) + {id}) & {m}u))")
                }
                _ => id,
            };
            let r = read_lane(tr, &v, &idx)?;
            return Ok(Some(ev_call(r, v.ty)));
        }
        "subgroupBroadcastFirst" => {
            let v = value_arg(tr, &args, name, line)?;
            let tag = type_helpers(tr, &v.ty)?;
            return Ok(Some(ev_call(format!("_wsg_fs{tag}({})", v.code), v.ty)));
        }
        "subgroupQuadSwapHorizontal" | "subgroupQuadSwapVertical" | "subgroupQuadSwapDiagonal" => {
            let v = value_arg(tr, &args, name, line)?;
            let x = match name {
                "subgroupQuadSwapHorizontal" => 1,
                "subgroupQuadSwapVertical" => 2,
                _ => 3,
            };
            let r = read_lane(tr, &v, &format!("({lane} ^ {x}u)"))?;
            return Ok(Some(ev_call(r, v.ty)));
        }
        "subgroupPartitionNV" => {
            let v = value_arg(tr, &args, name, line)?;
            let g = gather(tr, &v, pre)?;
            let (r, i) = (tr.fresh("sgp"), tr.fresh("sgi"));
            let x = simple_ev(format!("{}[{i}]", g.arr), v.ty.clone());
            let mut body = Vec::new();
            let eq = tr.arith("==", &x, &v, line, &mut body)?;
            pre.push(format!("var {r} = 0u;"));
            pre.push(format!("for (var {i} = 0u; {i} < 4u; {i} = {i} + 1u) {{"));
            pre.extend(body.iter().map(|l| format!("  {l}")));
            pre.push(format!("  if ({}) {{ {r} = {r} | (1u << {i}); }}", eq.code));
            pre.push("}".to_string());
            return Ok(Some(EV::new(format!("vec4<u32>({r} & {}, 0u, 0u, 0u)", g.m), uvec4)));
        }
        _ => {}
    }
    if name.starts_with("subgroupBallot") || name == "subgroupInverseBallot" {
        // (Plain arithmetic on the ballot: the generic emitter's, with the emulated lane and size.)
        return crate::subgroup::emit_ballot_bits(tr, name, &args, line, pre, lane, &format!("{SIZE}u"));
    }
    // Arithmetic: subgroup<op>, subgroupInclusive<op>, subgroupExclusive<op>, subgroupClustered<op>, subgroupPartitioned*<op>NV.
    let Some((mode, opname, partitioned)) = crate::subgroup::arith_name(name) else { return Ok(None) };
    let partition = if partitioned {
        let c = tr.coerce(&args[1], &uvec4, line)?;
        Some(tr.hoist(&c, pre, false)?.code)
    } else {
        None
    };
    let v = value_arg(tr, &args, name, line)?;
    let t = v.ty.clone();
    let s = scalar_kind(&t).unwrap_or(ScalarKind::Float);
    let bitwise = matches!(opname.as_str(), "And" | "Or" | "Xor");
    let bad = if bitwise {
        !matches!(s, ScalarKind::Int | ScalarKind::Uint | ScalarKind::Bool | ScalarKind::Int64 | ScalarKind::Uint64)
    } else {
        s == ScalarKind::Bool
    };
    if bad {
        return tr.fail(line, format!("'{name}': invalid value type"));
    }
    let mut cluster = 0u32;
    if mode == "Clustered" {
        let c = raw_args[1].const_val.as_ref().map(|c| num(c.v.first()));
        match c {
            Some(c) if c.is_finite() && c.fract() == 0.0 && c >= 1.0 && (c as u32).is_power_of_two() => cluster = c as u32,
            _ => return tr.fail(line, format!("'{name}': the cluster size must be a constant power of two")),
        }
    }
    let g = gather(tr, &v, pre)?;
    let wt = tr.wgsl_type(&t)?;
    let ident = identity(tr, &opname, &t)?;
    let acc = tr.fresh("sgr");
    pre.push(format!("var {acc}: {wt} = {ident};"));
    let acc_ev = simple_ev(acc.clone(), t.clone());
    let i = tr.fresh("sgi");
    {
        let x_ev = simple_ev(format!("{}[{i}]", g.arr), t.clone());
        let mut body: Vec<String> = Vec::new();
        let r: EV = match opname.as_str() {
            "Add" | "Mul" => tr.arith(if opname == "Add" { "+" } else { "*" }, &acc_ev, &x_ev, line, &mut body)?,
            "Min" | "Max" => {
                let mut rr = emit_builtin_call(tr, if opname == "Min" { "min" } else { "max" }, &[acc_ev.clone(), x_ev.clone()], line, &mut body, &[])?
                    .ok_or_else(|| CompileError::internal("internal: subgroup min / max"))?;
                // (Floating-point min / max ignore NaN operands, as the native reductions.)
                if s == ScalarKind::Float || s == ScalarKind::Float16 {
                    let nan = emit_builtin_call(tr, "isnan", &[x_ev.clone()], line, &mut body, &[])?
                        .ok_or_else(|| CompileError::internal("internal: subgroup isnan"))?;
                    rr = EV::new(format!("select({}, {acc}, {})", rr.code, nan.code), t.clone());
                }
                rr
            }
            _ if s == ScalarKind::Bool => {
                let o = match opname.as_str() {
                    "And" => "&",
                    "Or" => "|",
                    _ => "!=",
                };
                EV::new(format!("({acc} {o} {}[{i}])", g.arr), t.clone())
            }
            _ => tr.arith(
                match opname.as_str() {
                    "And" => "&",
                    "Or" => "|",
                    _ => "^",
                },
                &acc_ev,
                &x_ev,
                line,
                &mut body,
            )?,
        };
        let mut cond = format!("(({} >> {i}) & 1u) != 0u", g.m);
        match mode.as_str() {
            "Inclusive" => cond.push_str(&format!(" && {i} <= {lane}")),
            "Exclusive" => cond.push_str(&format!(" && {i} < {lane}")),
            "Clustered" => {
                let m = cluster - 1;
                cond.push_str(&format!(" && ({lane} & ~{m}u) == ({i} & ~{m}u)"));
            }
            _ => {}
        }
        if let Some(p) = &partition {
            cond.push_str(&format!(" && (({p}.x >> {i}) & 1u) != 0u"));
        }
        // (One loop over the invocations: the operation's code once.)
        pre.push(format!("for (var {i} = 0u; {i} < {SIZE}u; {i} = {i} + 1u) {{"));
        pre.push(format!("  if ({cond}) {{"));
        pre.extend(body.iter().map(|l| format!("    {l}")));
        pre.push(format!("    {acc} = {};", r.code));
        pre.push("  }".to_string());
        pre.push("}".to_string());
    }
    Ok(Some(simple_ev(acc, t)))
}

// ---------------------------------------------------------------------------
// Entry points.

static RE_ENTRY_SIG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"@(compute|fragment)\b[^\n]*\n\s*fn \w+\(").unwrap());

/// The WGSL expression an entry point with the parameters `params` has of the builtin `builtin`: a parameter, or a member of a
/// structure parameter (declared in `code`).
fn entry_builtin(code: &str, params: &str, builtin: &str) -> Option<String> {
    let at = format!("@builtin({builtin})");
    let after = |text: &str| -> Option<String> {
        let i = text.find(&at)?;
        let rest = text[i + at.len()..].trim_start();
        let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        (!name.is_empty()).then_some(name)
    };
    for p in params.split(',') {
        let p = p.trim();
        if p.contains(&at) {
            return after(p);
        }
        // `name: Struct`
        let Some((name, ty)) = p.split_once(':') else { continue };
        let (name, ty) = (name.trim(), ty.trim());
        if name.is_empty() || ty.contains('<') || name.contains('@') {
            continue;
        }
        let head = format!("struct {ty} {{");
        let Some(s) = code.find(&head) else { continue };
        let body = &code[s + head.len()..];
        let body = &body[..body.find('}').unwrap_or(body.len())];
        if let Some(f) = after(body) {
            return Some(format!("{name}.{f}"));
        }
    }
    None
}

/// The end (the index of the closing brace) of the block whose opening brace is just before `open` in `code`.
fn block_end(code: &str, open: usize) -> usize {
    let mut depth = 1;
    for (i, ch) in code[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return open + i;
                }
            }
            _ => {}
        }
    }
    code.len()
}

static RE_FN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^fn (\w+)\(").unwrap());
static RE_EARLY_OUT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\s*)if \((.*)\) \{ (.*?)return; \}\s*$").unwrap());

/// The functions of `code` that exchange values between the invocations of a subgroup (`_wsg_x`, `_wsg_any`), or call one that
/// does: their calls meet workgroup barriers.
fn exchanging_functions(code: &str) -> Vec<String> {
    let bodies: Vec<(String, &str)> = RE_FN
        .captures_iter(code)
        .filter_map(|c| {
            let at = c.get(0)?.end();
            let open = at + code[at..].find('{')? + 1;
            Some((c[1].to_string(), &code[open..block_end(code, open)]))
        })
        .collect();
    let mut found: Vec<String> = vec!["_wsg_x".to_string(), "_wsg_any".to_string()];
    loop {
        let before = found.len();
        for (name, body) in &bodies {
            if !found.contains(name) && found.iter().any(|f| body.contains(&format!("{f}("))) {
                found.push(name.clone());
            }
        }
        if found.len() == before {
            return found;
        }
    }
}

/// The body of a compute entry point of a module with emulated subgroups, with its early exits before the shader's code made
/// the invocations inactive instead: every invocation of the workgroup runs the shader (whose subgroup operations meet barriers),
/// those that would have left take no part in it (nor in what the entry point does up to it), and leave after it. An early exit
/// is a statement of the entry point's top level, `if (c) { ...; return; }` on one line or on several.
fn delay_early_exits(body: &str, exchanging: &[String]) -> String {
    let lines: Vec<&str> = body.split('\n').collect();
    let calls = |l: &str| exchanging.iter().any(|f| l.contains(&format!("{f}(")));
    let Some(last) = lines.iter().rposition(|l| calls(l)) else { return body.to_string() };
    let braces = |l: &str| l.chars().fold(0i32, |d, c| d + match c {
        '{' => 1,
        '}' => -1,
        _ => 0,
    });
    // (index of the `if` line, index of its closing line) of each early exit before the shader's call.
    let mut exits: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < last {
        let l = lines[i];
        let top = l.starts_with("  if (") && !l.starts_with("   ");
        if top && RE_EARLY_OUT.is_match(l) {
            exits.push((i, i));
        } else if top && l.trim_end().ends_with('{') {
            let mut depth = braces(l);
            let mut j = i + 1;
            let mut returns = false;
            while j < lines.len() && depth > 0 {
                if depth == 1 && lines[j].trim() == "return;" {
                    returns = true;
                }
                depth += braces(lines[j]);
                j += 1;
            }
            if returns && j <= last {
                exits.push((i, j - 1));
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if exits.is_empty() {
        return body.to_string();
    }
    let mut out: Vec<String> = vec![String::new(), "  var _wsg_out = false;".to_string()];
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if let Some(&(from, to)) = exits.iter().find(|e| e.0 == i) {
            if from == to {
                let c = RE_EARLY_OUT.captures(l).unwrap();
                out.push(format!("{}if (!_wsg_out && ({})) {{ {}_wsg_out = true; }}", &c[1], &c[2], &c[3]));
            } else {
                let cond = l.trim_end().trim_end_matches('{').trim_end();
                out.push(format!("  if (!_wsg_out && {}) {{", cond.trim_start().trim_start_matches("if ")));
                let mut depth = 1;
                for m in &lines[from + 1..=to] {
                    if depth == 1 && m.trim() == "return;" {
                        out.push(m.replace("return;", "_wsg_out = true;"));
                    } else {
                        out.push(m.to_string());
                    }
                    depth += braces(m);
                }
            }
            i = to + 1;
            continue;
        }
        if i == last {
            out.push("  _wsg_act = !_wsg_out;".to_string());
            out.push("  _wsg_live = !_wsg_out;".to_string());
        }
        out.push(l.to_string());
        if i == last {
            out.push("  if (_wsg_out) { return; }".to_string());
        }
        i += 1;
    }
    out.join("\n")
}

/// `linker::vertex::subgroup_entries` of a module that emulates its subgroups (`gl_shader::subgroup_emu`): every compute entry point sets the
/// invocation's slot in the workgroup's exchange arrays and its lane (the local invocation index, four consecutive ones a
/// subgroup); every fragment entry point the lane of the pixel in its 2x2 quad, and whether the invocation is a helper (no
/// sample covered) that takes no part in the operations.
pub fn emulated_entries(code: &str) -> String {
    let exchanging = exchanging_functions(code);
    let mut out = String::new();
    let mut last = 0;
    for c in RE_ENTRY_SIG.captures_iter(code) {
        let start = c.get(0).unwrap().end();
        // (The parameters end at the parenthesis that closes the list; the body opens at the next brace.)
        let mut depth = 1;
        let mut close = start;
        for (i, ch) in code[start..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = start + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(brace) = code[close..].find('{') else { continue };
        let open = close + brace + 1;
        let params = &code[start..close];
        out.push_str(&code[last..close]);
        let mut extra = String::new();
        let sep = if params.trim().is_empty() { "" } else { ", " };
        let mut pro: Vec<String> = Vec::new();
        if &c[1] == "compute" {
            let lix = match entry_builtin(code, params, "local_invocation_index") {
                Some(e) => e,
                None => {
                    extra = format!("{sep}@builtin(local_invocation_index) _wsg_lix: u32");
                    "_wsg_lix".to_string()
                }
            };
            if code.contains("var<private> _wsg_li:") {
                pro.push(format!("  _wsg_li = {lix};"));
            }
            pro.push(format!("  gl_SubGroupInvocationARB = {lix} & 3u;"));
        } else {
            let mut adds: Vec<String> = Vec::new();
            let pos = match entry_builtin(code, params, "position") {
                Some(e) => e,
                None => {
                    adds.push("@builtin(position) _wsg_pos: vec4<f32>".to_string());
                    "_wsg_pos".to_string()
                }
            };
            let mask = match entry_builtin(code, params, "sample_mask") {
                Some(e) => e,
                None => {
                    adds.push("@builtin(sample_mask) _wsg_smk: u32".to_string());
                    "_wsg_smk".to_string()
                }
            };
            if !adds.is_empty() {
                extra = format!("{sep}{}", adds.join(", "));
            }
            pro.push(format!("  gl_SubGroupInvocationARB = (u32({pos}.x) & 1u) | ((u32({pos}.y) & 1u) << 1u);"));
            // (A helper invocation covers no sample.)
            pro.push(format!("  _wsg_live = {mask} != 0u;"));
        }
        pro.push("  gl_SubGroupSizeARB = 4u;".to_string());
        out.push_str(&extra);
        out.push_str(&code[close..open]);
        out.push('\n');
        out.push_str(&pro.join("\n"));
        last = open;
        if &c[1] == "compute" {
            let end = block_end(code, open);
            out.push_str(&delay_early_exits(&code[open..end], &exchanging));
            last = end;
        }
    }
    out.push_str(&code[last..]);
    out
}
