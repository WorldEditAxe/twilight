//! Atomic functions on float and 64-bit integer buffer / shared variables (`emit_wide_atomic`). Ports the second half of
//! `src/glsl/builtins/calls.ts` (split off `calls.rs`).

use crate::error::{CompileError, Result};
use crate::fp64lib::fp64_helper;
use crate::layout::MemRep;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{scalar_kind, type_name, GType, ScalarKind};

use super::special::mark_written;

fn ev(code: String, ty: GType, effects: bool) -> EV {
    let mut r = EV::new(code, ty);
    r.effects = effects;
    r
}

fn simple_ev(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.simple = true;
    r
}

fn arg_at<T>(v: &[T], i: usize) -> Result<&T> {
    v.get(i).ok_or_else(|| CompileError::internal("Cannot read properties of undefined"))
}

/// Atomic functions on float (NV_shader_atomic_float: add, exchange; INTEL_shader_atomic_float_minmax: min, max,
/// compare-swap) and 64-bit integer (NV_shader_atomic_int64) buffer / shared variables. Floats are stored as the bits
/// of an atomic<u32> and updated by compare-exchange loops (exact: the new value is computed from the value replaced).
/// A 64-bit integer is two atomic words updated together under a spin lock (one per shared memory, one per variable
/// of the lock buffer for storage buffers), taken and released within one loop iteration so that invocations of a
/// subgroup cannot wait on each other. Helper invocations, whose atomics do nothing, skip the loops.
pub fn emit_wide_atomic(tr: &mut Translator, name: &str, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<EV> {
    let target = arg_at(args, 0)?;
    let t = target.ty.clone();
    let s = scalar_kind(&t);
    let is_float = s == Some(ScalarKind::Float);
    let op = name.get(6..).unwrap_or("");
    let mut ext: Vec<&str> = if is_float {
        if ["Add", "Exchange"].contains(&op) {
            vec!["GL_NV_shader_atomic_float", "GL_INTEL_shader_atomic_float_minmax"]
        } else {
            vec!["GL_INTEL_shader_atomic_float_minmax"]
        }
    } else {
        vec!["GL_NV_shader_atomic_int64"]
    };
    if is_float && op == "Add" {
        ext.pop();
    }
    if tr.glsl_source && !ext.iter().any(|x| tr.extension_enabled(x)) {
        return tr.fail(line, format!("{name}() on {} requires {}", type_name(&t), ext[0]));
    }
    if is_float && !["Add", "Exchange", "Min", "Max", "CompSwap"].contains(&op) {
        return tr.fail(line, format!("{name}() is not defined for float"));
    }
    let rep_ok = match &target.rep {
        Some(MemRep::Atomic(_)) => is_float,
        Some(MemRep::Adbl { .. }) => !is_float,
        _ => false,
    };
    if !rep_ok {
        return tr.fail(line, format!("{name}: first argument must be a buffer or shared variable"));
    }
    if args.len() != if op == "CompSwap" { 3 } else { 2 } {
        return tr.fail(line, format!("{name}: wrong number of arguments"));
    }
    mark_written(tr, target, line)?;
    let mut vals: Vec<String> = Vec::new();
    for a in &args[1..] {
        let cv = tr.coerce(a, &t, line)?;
        vals.push(tr.hoist(&cv, pre, false)?.code);
    }
    let val = |i: usize| vals.get(i).cloned().unwrap_or_else(|| "undefined".to_string());
    let helper = tr.helper_invocation_code()?;
    let helper_truthy = helper.as_deref().filter(|h| !h.is_empty()).map(|h| h.to_string());
    let r = tr.fresh("a");
    if is_float {
        let tt = format!("&{}", target.code);
        if op == "Exchange" {
            return Ok(ev(format!("bitcast<f32>(atomicExchange({tt}, bitcast<u32>({})))", val(0)), t, true));
        }
        let o = tr.fresh("o");
        let next = if op == "Add" {
            format!("bitcast<u32>(bitcast<f32>({o}) + {})", val(0))
        } else if op == "CompSwap" {
            let feq = float_bits_equal(tr)?;
            format!("select({o}, bitcast<u32>({}), {feq}({o}, bitcast<u32>({})))", val(1), val(0))
        } else {
            let f = atomic_float_min_max(tr, op == "Min")?;
            format!("{f}({o}, bitcast<u32>({}))", val(0))
        };
        pre.push(format!("var {r}: u32;"));
        pre.push(format!("{}{{", helper_truthy.as_ref().map(|h| format!("if (!{h}) ")).unwrap_or_default()));
        pre.push(format!("  var {o} = atomicLoad({tt});"));
        pre.push("  loop {".to_string());
        pre.push(format!("    let n = {next};"));
        if op == "CompSwap" {
            pre.push(format!("    if (n == {o}) {{ break; }}"));
        }
        pre.push(format!("    let x = atomicCompareExchangeWeak({tt}, {o}, n);"));
        pre.push("    if (x.exchanged) { break; }".to_string());
        pre.push(format!("    {o} = x.old_value;"));
        pre.push("  }".to_string());
        pre.push(format!("  {r} = {o};"));
        pre.push("}".to_string());
        return Ok(simple_ev(format!("bitcast<f32>({r})"), t));
    }
    // 64-bit integers.
    let slots = match &target.rep {
        Some(MemRep::Adbl { slots, .. }) => *slots,
        _ => 0,
    };
    let w = if slots == 1 { target.code.clone() } else { format!("{}[0]", target.code) };
    let lock = tr.lock64(target.root.as_ref(), &target.code, pre);
    let signed = s == Some(ScalarKind::Int64);
    let v = val(0);
    let next = match op {
        "Add" => format!("{}(o, {v})", fp64_helper(tr, "_u64_add")?),
        "Min" => format!("{}(o, {v})", fp64_helper(tr, if signed { "_l_min" } else { "_u64_min" })?),
        "Max" => format!("{}(o, {v})", fp64_helper(tr, if signed { "_l_max" } else { "_u64_max" })?),
        "And" => format!("(o & {v})"),
        "Or" => format!("(o | {v})"),
        "Xor" => format!("(o ^ {v})"),
        "Exchange" => v.clone(),
        _ => format!("select(o, {}, all(o == {v}))", val(1)),
    };
    // (The loop ends at its top through a flag: NVIDIA's driver deadlocks two invocations of a subgroup when the lock
    // owner leaves the loop with a break inside the locked branch.)
    let done = tr.fresh("d");
    pre.push(format!("var {r}: vec2<u32>;"));
    pre.push(format!("var {done} = {};", helper.clone().unwrap_or_else(|| "false".to_string())));
    pre.push(format!("while (!{done}) {{"));
    pre.push(format!("  if (atomicExchange(&{lock}, 1u) == 0u) {{"));
    pre.push(format!("    let o = vec2<u32>(atomicLoad(&{w}[0]), atomicLoad(&{w}[1]));"));
    pre.push(format!("    let n = {next};"));
    pre.push(format!("    atomicStore(&{w}[0], n.x);"));
    pre.push(format!("    atomicStore(&{w}[1], n.y);"));
    pre.push(format!("    {r} = o;"));
    pre.push(format!("    atomicExchange(&{lock}, 0u);"));
    pre.push(format!("    {done} = true;"));
    pre.push("  }".to_string());
    pre.push("}".to_string());
    Ok(simple_ev(r, t))
}

/// Float equality of two values given by their bits (+0 == -0, NaN unequal to everything).
fn float_bits_equal(tr: &mut Translator) -> Result<String> {
    Ok(tr.helper(
        "_w_feqbits",
        "fn _w_feqbits(a: u32, b: u32) -> bool {
  return (a == b && (a & 0x7fffffffu) <= 0x7f800000u) || ((a | b) & 0x7fffffffu) == 0u;
}",
    ))
}

/// Float min / max of atomicMin / atomicMax (INTEL_shader_atomic_float_minmax, as the hardware it describes): a
/// signaling NaN operand wins (the memory's first), a quiet NaN loses to a number, -0 is below +0.
fn atomic_float_min_max(tr: &mut Translator, min: bool) -> Result<String> {
    let name = if min { "_w_afmin" } else { "_w_afmax" };
    Ok(tr.helper(
        name,
        &format!(
            "fn {name}(a: u32, b: u32) -> u32 {{
  let na = (a & 0x7fffffffu) > 0x7f800000u;
  let nb = (b & 0x7fffffffu) > 0x7f800000u;
  if (na && (a & 0x00400000u) == 0u) {{ return a; }}
  if (nb && (b & 0x00400000u) == 0u) {{ return b; }}
  if (na) {{ return b; }}
  if (nb) {{ return a; }}
  let fa = bitcast<f32>(a);
  let fb = bitcast<f32>(b);
  if (fa == fb) {{ return select(a & b, a | b, {}); }}
  return select(a, b, {});
}}",
            if min { "true" } else { "false" },
            if min { "fb < fa" } else { "fb > fa" }
        ),
    ))
}
