//! Translator: function calls (built-in, user, subroutine) and constructors. Ports `src/glsl/translator/calls.ts`.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use indexmap::{IndexMap, IndexSet};

use crate::ast::{Expr, ExprKind, TypeSpec};
use crate::builtins::{emit_builtin_call, is_builtin_function};
use crate::consteval::{construct_const, convert_scalar, num, ConstScalar, ConstVal};
use crate::error::{CompileError, Result};
use crate::fp64::dconstruct;
use crate::jsnum;
use crate::types::{
    component_count, contains_opaque, conversion_cost, is64_type, is_handle_type, scalar_kind, type_equals, type_name, vec,
    GType, ScalarKind, VOID,
};

use super::ast_walk::expr_has_effects;
use super::base::Translator;
use super::symbols::{overload_key, FuncOverloadRef, ImageSpec, ParamQual, PtrKey, Storage, Sym, EV};
use super::util::{array_leaf, component_suffix, const_code, mat_identity, parenthesize};

/// JS `${x}` of a constant scalar (`undefined` for a missing one).
pub(super) fn cs_str(x: Option<&ConstScalar>) -> String {
    match x {
        Some(ConstScalar::Num(n)) => jsnum::fmt(*n),
        Some(ConstScalar::Bool(b)) => b.to_string(),
        Some(ConstScalar::Big(b)) => b.to_string(),
        None => "undefined".to_string(),
    }
}

/// The first scalar of a folded constant (`constVal.v[0]`, JS `undefined` becomes NaN).
pub(super) fn cs0(c: &ConstVal) -> ConstScalar {
    c.v.first().copied().unwrap_or(ConstScalar::Num(f64::NAN))
}

/// `v[i]` of a folded constant (JS `undefined` becomes NaN).
fn cs_at(c: &ConstVal, i: usize) -> ConstScalar {
    c.v.get(i).copied().unwrap_or(ConstScalar::Num(f64::NAN))
}

struct WriteBack {
    /// Index of the argument expression (`e.args[i]`).
    target: usize,
    tmp: String,
    ty: GType,
    lv: Option<EV>,
}

impl Translator {
    // -- calls ----------------------------------------------------------------------------
    /// A call expression; `e.kind` is `ExprKind::Call`. `discard_result` is set for a call whose value is unused.
    pub(crate) fn call(&mut self, e: &Expr, pre: &mut Vec<String>, discard_result: bool) -> Result<EV> {
        let ExprKind::Call { name: call_name, ctor, args: eargs, subroutine_index, .. } = &e.kind else {
            return Err(CompileError::internal("call: not a call expression"));
        };
        if ctor.is_some() {
            return self.constructor_(e, pre);
        }
        let sym0 = if self.separate_function_names() { self.function_names.get(call_name).cloned() } else { self.lookup(call_name) };
        // GLSL 1.10: a function redefining a built-in hides it only in the shader objects that declare it.
        let hidden = match &sym0 {
            Some(Sym::Func(f)) => {
                f.borrow().units.as_ref().is_some_and(|u| !u.contains(&self.unit_index)) && is_builtin_function(call_name)
            }
            _ => false,
        };
        let sym = if hidden { None } else { sym0 };
        if let Some(Sym::Var(v)) = &sym {
            let su = v.borrow().subroutine.clone();
            if let Some(su) = su {
                return self.subroutine_call(e, &su, pre, discard_result);
            }
        }
        if subroutine_index.is_some() {
            return self.fail(e.line, format!("'{call_name}' is not a subroutine uniform array"));
        }
        if let Some(Sym::Var(_)) = &sym {
            return self.fail(e.line, format!("'{call_name}' is not a function"));
        }
        // Evaluate arguments left to right; hoist when later arguments have side effects.
        let any_effects = eargs.iter().any(expr_has_effects);
        let mut args: Vec<EV> = Vec::new();
        let user_fn = matches!(&sym, Some(Sym::Func(_)));
        let overloads: Vec<FuncOverloadRef> = match &sym {
            Some(Sym::Func(f)) => f.borrow().overloads.clone(),
            _ => Vec::new(),
        };
        for (i, a) in eargs.iter().enumerate() {
            // An out/inout argument with indices is evaluated once, as a stable l-value reused for the write-back (its
            // indices are snapshot: another argument may change their variables during the call).
            if user_fn
                && matches!(a.kind, ExprKind::Index { .. } | ExprKind::Member { .. })
                && overloads.iter().any(|o| o.borrow().params.get(i).is_some_and(|p| p.qual != ParamQual::In))
            {
                let n = pre.len();
                let prev_snap = self.snapshot_indices;
                self.snapshot_indices = true;
                let attempt = (|| -> Result<EV> {
                    let lv = self.lvalue(a, pre)?;
                    self.snapshot_indices = prev_snap;
                    let whole = self.value(&EV { swizzle: None, ..lv.clone() })?;
                    let v = match &lv.swizzle {
                        Some(sw) => self.swizzle_value(&whole, sw)?,
                        None => whole,
                    };
                    Ok(EV { lvalue: true, stable_lvalue: Some(Box::new(lv)), ..v })
                })();
                self.snapshot_indices = prev_snap;
                match attempt {
                    Ok(v) => {
                        args.push(v);
                        continue;
                    }
                    Err(err) => {
                        if err.internal {
                            return Err(err);
                        }
                        pre.truncate(n);
                    }
                }
            }
            let mut v = self.expr(a, pre, false)?;
            if any_effects && v.handles.is_none() && !v.lvalue && !v.simple && v.const_val.is_none() {
                v = self.hoist(&v, pre, false)?;
            }
            args.push(v);
        }
        if user_fn {
            return self.user_call(e, &overloads, &args, pre, discard_result, None);
        }
        if self.compat && call_name == "ftransform" && self.stage == super::stage_types::ShaderStage::Vertex && eargs.is_empty() {
            // Invariant with the fixed-function transform, which computes the same product.
            let mk = |n: &str| Expr::new(e.line, ExprKind::Ident(n.to_string()));
            let bin = Expr::new(
                e.line,
                ExprKind::Binary {
                    op: "*".to_string(),
                    left: Box::new(mk("gl_ModelViewProjectionMatrix")),
                    right: Box::new(mk("gl_Vertex")),
                },
            );
            return self.expr(&bin, pre, false);
        }
        // EXT_gpu_shader4: truncate() is trunc().
        let mut bname: &str = call_name;
        if call_name == "truncate" && sym.is_none() && self.gpu_shader4() {
            bname = "trunc";
        }
        if is_builtin_function(bname) {
            let r = emit_builtin_call(self, bname, &args, e.line, pre, eargs)?;
            if let Some(r) = r {
                return Ok(r);
            }
            return self.fail(
                e.line,
                format!(
                    "no matching overload for builtin '{bname}({})'",
                    args.iter().map(|a| type_name(&a.ty)).collect::<Vec<_>>().join(", ")
                ),
            );
        }
        self.fail(e.line, format!("'{bname}': no matching function"))
    }

    /// A call of one of `overloads` (user function) with evaluated `args`. `lead`: TS optional first-argument code (subroutine selector).
    pub(crate) fn user_call(
        &mut self,
        e: &Expr,
        overloads: &[FuncOverloadRef],
        args: &[EV],
        pre: &mut Vec<String>,
        discard_result: bool,
        lead: Option<&str>,
    ) -> Result<EV> {
        let ExprKind::Call { name: call_name, args: eargs, .. } = &e.kind else {
            return Err(CompileError::internal("userCall: not a call expression"));
        };
        // An implicitly sized array has no size a parameter could match (GLSL 1.20 section 4.1.9).
        for a in eargs {
            if let ExprKind::Ident(n) = &a.kind {
                if self.implicit_arrays.contains(n) {
                    return self.fail(e.line, format!("implicitly sized array '{n}' cannot be a function argument"));
                }
            }
        }
        // Shader objects of a stage are linked together: a prototype that no object defines does not take part in
        // overload resolution when definitions of the name exist (piglit arb_gpu_shader5 overloads-linking, glsl-1.20
        // function-match-implicit-params; before GLSL 4.00 several definitions needing conversions are ambiguous).
        let mut overloads: Vec<FuncOverloadRef> = overloads.to_vec();
        if self.unit_count > 1 {
            let defined: Vec<FuncOverloadRef> = overloads
                .iter()
                .filter(|o| {
                    let o = o.borrow();
                    let sig = format!(
                        "{}({})",
                        o.name,
                        o.params.iter().map(|p| self.base_type_name(&p.ty)).collect::<Vec<_>>().join(",")
                    );
                    self.defined_signatures.contains(&sig)
                })
                .cloned()
                .collect();
            if !defined.is_empty() {
                overloads = defined;
            }
        }
        // Overload resolution.
        let mut best: Option<FuncOverloadRef> = None;
        let mut best_cost = f64::INFINITY;
        let mut ambiguous = false;
        let mut matches = 0;
        for o in &overloads {
            let ob = o.borrow();
            if ob.params.len() != args.len() {
                continue;
            }
            let mut cost = 0.0f64;
            for i in 0..args.len() {
                let p = &ob.params[i];
                if p.qual == ParamQual::Out && !type_equals(&p.ty, &args[i].ty) {
                    // GLSL 4.60 section 6.1: output parameters convert from the formal parameter type to the argument type.
                    let c = conversion_cost(&p.ty, &args[i].ty);
                    if c == f64::INFINITY || contains_opaque(&p.ty) {
                        cost = f64::INFINITY;
                        break;
                    }
                    cost += if c == 1.0 && scalar_kind(&p.ty) == Some(ScalarKind::Int) { 2.0 } else { c };
                } else if p.qual != ParamQual::In {
                    if !type_equals(&p.ty, &args[i].ty) {
                        cost = f64::INFINITY;
                        break;
                    }
                } else {
                    // GLSL 4.60 section 6.1: only float -> double ranks above other conversions (int -> uint and int -> float tie).
                    let c = conversion_cost(&args[i].ty, &p.ty);
                    cost += if c == 1.0 && scalar_kind(&args[i].ty) == Some(ScalarKind::Int) { 2.0 } else { c };
                }
            }
            if cost < f64::INFINITY {
                matches += 1;
            }
            if cost < best_cost {
                best = Some(o.clone());
                best_cost = cost;
                ambiguous = false;
            } else if cost == best_cost && cost < f64::INFINITY {
                ambiguous = true;
            }
        }
        let arg_types = || args.iter().map(|a| type_name(&a.ty)).collect::<Vec<_>>().join(", ");
        let best = match best {
            Some(b) if best_cost != f64::INFINITY => b,
            _ => {
                return self.fail(e.line, format!("no matching overloaded function found for '{call_name}({})'", arg_types()));
            }
        };
        // Before GLSL 4.00 (and ARB_gpu_shader5) there is no ranking of conversions: a call that needs conversions
        // must match exactly one overload (GLSL 1.30 section 6.1).
        if best_cost > 0.0
            && matches > 1
            && self.es_version == 0
            && self.version < 400
            && !self.extension_enabled("GL_ARB_gpu_shader5")
            && !self.extension_enabled("GL_MESA_shader_integer_functions")
        {
            ambiguous = true;
        }
        if ambiguous {
            return self.fail(e.line, format!("ambiguous call to '{call_name}'"));
        }
        self.called_overloads.insert(PtrKey(best.clone()));
        if let Some(cf) = self.current_fn.clone() {
            let best_key = overload_key(&best.borrow());
            self.called_from_function.insert(best_key.clone());
            // Static call graph for the recursion check; calls through a subroutine uniform reach every compatible function.
            let from = overload_key(&cf.borrow());
            let sub_type = self.current_sub_call_type.clone();
            let set = self.call_graph.entry(from).or_insert_with(IndexSet::new);
            match (lead, sub_type) {
                (Some(_), Some(t)) if !t.is_empty() => {
                    set.insert(format!("subroutine:{t}"));
                }
                _ => {
                    set.insert(best_key);
                }
            }
        }
        let mut arg_codes: Vec<String> = match lead {
            Some(l) if !l.is_empty() => vec![l.to_string()],
            _ => Vec::new(),
        };
        let mut write_backs: Vec<WriteBack> = Vec::new();
        let mut image_args: Vec<Option<EV>> = Vec::new();
        let (best_params, best_ret, best_wgsl) = {
            let b = best.borrow();
            (b.params.clone(), b.ret.clone(), b.wgsl.clone())
        };
        let set_image_arg = |image_args: &mut Vec<Option<EV>>, i: usize, a: &EV| {
            if image_args.len() <= i {
                image_args.resize(i + 1, None);
            }
            image_args[i] = Some(a.clone());
        };
        for (i, p) in best_params.iter().enumerate() {
            let a = &args[i];
            if matches!(&p.ty, GType::Image(it) if !it.bh) {
                if a.handles.as_ref().is_none_or(|h| h.is_empty()) || a.dyn_index.is_some() {
                    return self.fail(e.line, "passing a dynamically indexed image to a function is not supported");
                }
                // GLSL 4.60 section 4.10: a formal parameter may have more memory qualifiers than its argument, not fewer.
                let root_mem: Vec<String> = match &a.root {
                    Some(r) => r.borrow().memory.as_ref().map(|m| m.iter().cloned().collect()).unwrap_or_default(),
                    None => Vec::new(),
                };
                for m in &root_mem {
                    if !p.memory.as_ref().is_some_and(|pm| pm.contains(m)) {
                        return self.fail(e.line, format!("argument {} of '{call_name}' is '{m}' but the parameter is not", i + 1));
                    }
                }
                set_image_arg(&mut image_args, i, a);
                continue;
            }
            let ac_offset = a.root.as_ref().and_then(|r| r.borrow().ac_offset);
            if lead.is_none() && matches!(array_leaf(&p.ty), GType::AtomicUint) && ac_offset.is_some() {
                // Atomic counters of a global counter array (the whole array, a sub-array or one counter, any index): a
                // specialization per array that takes the flat index of the argument (in units of its type) as an i32.
                set_image_arg(&mut image_args, i, a);
                arg_codes.push(a.ac_flat.clone().unwrap_or_else(|| "0i".to_string()));
                continue;
            }
            if !matches!(p.ty, GType::Sampler(_)) && contains_opaque(&p.ty) {
                // Arrays / structures containing samplers: only whole global uniforms (a specialization per argument).
                let arg = &eargs[i];
                let ok = lead.is_none()
                    && match (&arg.kind, &a.root) {
                        (ExprKind::Ident(an), Some(root)) => {
                            let st = root.borrow().storage;
                            (st == Storage::Uniform || st == Storage::Handle)
                                && matches!(self.scopes[0].syms.get(an), Some(Sym::Var(v)) if std::rc::Rc::ptr_eq(v, root))
                        }
                        _ => false,
                    };
                if !ok {
                    return self.fail(e.line, "arrays/structs of samplers can only be passed as whole global uniforms");
                }
                set_image_arg(&mut image_args, i, a);
                continue;
            }
            if matches!(&p.ty, GType::Sampler(st) if !st.bh) {
                let Some(h) = a.handles.as_ref().and_then(|h| h.first()) else {
                    return self.fail(e.line, "sampler argument expected");
                };
                if a.dyn_index.is_some() {
                    return self.fail(e.line, "passing a dynamically indexed sampler to a function is not supported");
                }
                // Global samplers: a specialization of the function for them (see functionDecl).
                if lead.is_none() && self.samplers.iter().any(|s| s.tex_var == h.tex) {
                    set_image_arg(&mut image_args, i, a);
                    continue;
                }
                arg_codes.push(h.tex.clone());
                arg_codes.push(h.smp.clone());
                continue;
            }
            if p.qual == ParamQual::In {
                let c = self.coerce(a, &p.ty, e.line)?;
                arg_codes.push(c.code);
                continue;
            }
            // (An out / inout argument needs an lvalue: it is re-evaluated as one for the write-back; lvalue paths
            // are side-effect free except indices, which are stabilised.)
            let tmp = self.fresh("t");
            let wt = self.wgsl_type(&p.ty)?;
            if p.qual == ParamQual::Inout {
                let v = self.value(a)?;
                pre.push(format!("var {tmp}: {wt} = {};", v.code));
            } else {
                pre.push(format!("var {tmp}: {wt};"));
            }
            arg_codes.push(format!("&{tmp}"));
            write_backs.push(WriteBack { target: i, tmp, ty: p.ty.clone(), lv: a.stable_lvalue.as_ref().map(|b| (**b).clone()) });
        }
        arg_codes.extend(self.uniform_params.iter().cloned());
        let mut fn_name = best_wgsl.clone();
        if !image_args.is_empty() {
            let mut keys: Vec<String> = Vec::new();
            for a in &image_args {
                let Some(a) = a else {
                    keys.push(String::new());
                    continue;
                };
                if let Some(h) = &a.handles {
                    keys.push(h.iter().map(|h| h.tex.clone()).collect::<Vec<_>>().join("+"));
                    continue;
                }
                let Some(r) = &a.root else {
                    return Err(CompileError::internal("Cannot read properties of undefined (reading 'acOffset')"));
                };
                let r = r.borrow();
                keys.push(match r.ac_offset {
                    Some(off) => format!("@ac:{}:{}", r.code, off),
                    None => format!("@{}", r.name),
                });
            }
            let key = keys.join(",");
            let existing = {
                let mut b = best.borrow_mut();
                let specs = b.image_specs.get_or_insert_with(IndexMap::new);
                specs.get(&key).map(|s| s.wgsl.clone())
            };
            let sp_wgsl = match existing {
                Some(w) => w,
                None => {
                    let w = self.fresh(&format!("{best_wgsl}_img"));
                    best.borrow_mut()
                        .image_specs
                        .get_or_insert_with(IndexMap::new)
                        .insert(key, ImageSpec { wgsl: w.clone(), args: image_args.clone(), emitted: false });
                    if !self.image_fns.iter().any(|f| std::rc::Rc::ptr_eq(f, &best)) {
                        self.image_fns.push(best.clone());
                    }
                    w
                }
            };
            fn_name = sp_wgsl;
        }
        let call_code = format!("{fn_name}({})", arg_codes.join(", "));
        let result: EV;
        if !write_backs.is_empty() {
            if !matches!(best_ret, GType::Void) {
                let r = self.fresh("t");
                pre.push(format!("let {r} = {call_code};"));
                result = EV { simple: true, ..EV::new(r, best_ret.clone()) };
            } else {
                pre.push(format!("{call_code};"));
                result = EV::new("", VOID);
            }
            for wb in &write_backs {
                let target = match &wb.lv {
                    Some(lv) => lv.clone(),
                    None => self.lvalue(&eargs[wb.target], pre)?,
                };
                let v = EV { simple: true, ..EV::new(wb.tmp.clone(), wb.ty.clone()) };
                let v = if type_equals(&target.ty, &wb.ty) { v } else { self.convert(&v, &target.ty)? };
                self.store(&target, &v, pre, e.line)?;
            }
            return Ok(result);
        }
        if matches!(best_ret, GType::Void) && !discard_result {
            pre.push(format!("{call_code};"));
            return Ok(EV::new("", VOID));
        }
        if matches!(best_ret, GType::Void) {
            return Ok(EV { effects: true, user_call: true, ..EV::new(call_code, VOID) });
        }
        Ok(EV { effects: true, user_call: true, ..EV::new(call_code, best_ret) })
    }

    // -- constructors -----------------------------------------------------------------
    /// A constructor call (`e.kind` is `ExprKind::Call` with `ctor`). TS name `constructor_`.
    pub(crate) fn constructor_(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Call { ctor: Some(spec), args: eargs, .. } = &e.kind else {
            return Err(CompileError::internal("constructor_: not a constructor call"));
        };
        let spec: &TypeSpec = spec;
        // (Inner dimensions of an array constructor may be unsized too, GLSL 4.30 / ESSL 3.10: taken from the arguments.)
        let mut t = self.resolve_type(spec, &[], if spec.array_dims.len() > 1 { Some(e) } else { None })?;
        let mut args: Vec<EV> = Vec::with_capacity(eargs.len());
        for a in eargs {
            let v = self.expr(a, pre, false)?;
            args.push(self.value(&v)?);
        }
        if matches!(t, GType::Array(..)) || !spec.array_dims.is_empty() {
            if !matches!(t, GType::Array(..)) {
                return self.fail(e.line, "bad array constructor");
            }
            fn unsized_t(x: &GType) -> bool {
                match x {
                    GType::Array(of, n) => *n < 0 || unsized_t(of),
                    _ => false,
                }
            }
            if let GType::Array(of, n) = &t {
                if unsized_t(of) {
                    if let Some(a0) = args.first() {
                        if matches!(a0.ty, GType::Array(..)) {
                            t = GType::Array(std::rc::Rc::new(a0.ty.clone()), *n);
                        }
                    }
                }
            }
            if self.es_version == 0 && self.version < 120 {
                return self.fail(e.line, "array constructors require GLSL 1.20");
            }
            let GType::Array(el0, n0) = &t else { unreachable!() };
            if *n0 < 0 {
                t = GType::Array(el0.clone(), args.len() as i64);
            }
            let GType::Array(el, n) = &t else { unreachable!() };
            let (el, n) = ((**el).clone(), *n);
            if args.len() as i64 != n {
                return self.fail(e.line, format!("array constructor needs {n} arguments"));
            }
            let mut conv = Vec::with_capacity(args.len());
            for a in &args {
                conv.push(self.coerce(a, &el, e.line)?);
            }
            let codes: Vec<String> = conv.iter().map(|a| a.code.clone()).collect();
            // Constant array constructor (GLSL 4.60 section 4.3.3): arrays of scalars, vectors, matrices.
            let cv = if conv.iter().all(|a| a.const_val.as_ref().is_some_and(|c| !matches!(c.ty, GType::Struct(_)))) {
                Some(ConstVal { ty: t.clone(), v: conv.iter().flat_map(|a| a.const_val.as_ref().unwrap().v.clone()).collect() })
            } else {
                None
            };
            let code = format!("{}({})", self.wgsl_type(&t)?, codes.join(", "));
            return Ok(EV { effects: args.iter().any(|a| a.effects), const_val: cv, ..EV::new(code, t) });
        }
        // ARB_bindless_texture: a sampler / image from its uvec2 handle, and the handle of a sampler / image.
        if is_handle_type(&t) {
            if args.len() != 1 || !type_equals(&args[0].ty, &vec(ScalarKind::Uint, 2)) {
                return self.fail(e.line, format!("'{}' is constructed from a uvec2 handle", type_name(&t)));
            }
            return Ok(EV { effects: args[0].effects, ..EV::new(args[0].code.clone(), t) });
        }
        if self.bindless_mode()
            && type_equals(&t, &vec(ScalarKind::Uint, 2))
            && args.len() == 1
            && matches!(args[0].ty, GType::Sampler(_) | GType::Image(_))
        {
            let code = self.handle_value(&args[0], e.line)?;
            return Ok(EV { effects: args[0].effects, ..EV::new(code, t) });
        }
        if let GType::Struct(st) = &t {
            if args.len() != st.fields.len() {
                return self.fail(e.line, format!("constructor for '{}' needs {} arguments", st.name, st.fields.len()));
            }
            let mut codes = Vec::with_capacity(args.len());
            for (i, a) in args.iter().enumerate() {
                codes.push(self.coerce(a, &st.fields[i].ty, e.line)?.code);
            }
            let code = format!("{}({})", self.wgsl_type(&t)?, codes.join(", "));
            return Ok(EV { effects: args.iter().any(|a| a.effects), ..EV::new(code, t.clone()) });
        }
        if args.is_empty() {
            return self.fail(e.line, "constructor requires arguments");
        }
        if matches!(t, GType::Matrix(_)) && args.iter().any(|a| matches!(a.ty, GType::Matrix(_))) {
            // GLSL 1.20 §5.4.2: a matrix argument must be the only argument; GLSL 1.10 has no matrix-from-matrix constructors.
            if args.len() > 1 {
                return self.fail(e.line, "a matrix constructed from a matrix must have no other arguments");
            }
            if self.es_version == 0 && self.version < 120 {
                return self.fail(e.line, "matrix constructors from matrices require GLSL 1.20");
            }
        }
        self.construct_value(&t, &args, e.line, pre)
    }

    /// Construct a scalar/vector/matrix from GLSL constructor arguments.
    pub fn construct_value(&mut self, t: &GType, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<EV> {
        let r = self.construct_value_impl(t, args, line, pre)?;
        if r.const_val.is_none() && args.iter().all(|a| a.const_val.is_some()) {
            let cvs: Vec<ConstVal> = args.iter().map(|a| a.const_val.clone().unwrap()).collect();
            if let Some(cv) = construct_const(t, &cvs) {
                let code = const_code(&cv, &|x| self.wgsl_type(x))?;
                return Ok(EV { simple: true, const_val: Some(cv), ..EV::new(code, t.clone()) });
            }
        }
        Ok(r)
    }

    pub(crate) fn construct_value_impl(&mut self, t: &GType, args: &[EV], line: i64, pre: &mut Vec<String>) -> Result<EV> {
        let effects = args.iter().any(|a| a.effects);
        let Some(sk) = scalar_kind(t) else {
            return self.fail(line, format!("cannot construct {}", type_name(t)));
        };
        for a in args {
            if scalar_kind(&a.ty).is_none() {
                return self.fail(line, format!("invalid constructor argument of type {}", type_name(&a.ty)));
            }
        }
        let all_const = args.iter().all(|a| a.const_val.is_some());
        if is64_type(t) || args.iter().any(|a| is64_type(&a.ty)) {
            let r = dconstruct(self, t, args, line, pre)?;
            if all_const && !matches!(t, GType::Matrix(_)) && args.iter().all(|a| !matches!(a.ty, GType::Matrix(_))) {
                let mut vals: Vec<ConstScalar> = Vec::new();
                for a in args {
                    vals.extend(a.const_val.as_ref().unwrap().v.iter().copied());
                }
                let sk2 = scalar_kind(t).unwrap();
                let n = component_count(t) as usize;
                let v: Vec<ConstScalar> = if matches!(t, GType::Vector(..)) && args.len() == 1 && matches!(args[0].ty, GType::Scalar(_)) {
                    vec![vals.first().copied().unwrap_or(ConstScalar::Num(f64::NAN)); n]
                } else {
                    vals.iter().take(n).copied().collect()
                };
                if v.len() == n {
                    let cv = ConstVal { ty: t.clone(), v: v.into_iter().map(|x| convert_scalar(x, sk2)).collect() };
                    let code = const_code(&cv, &|x| self.wgsl_type(x))?;
                    return Ok(EV { simple: true, const_val: Some(cv), ..EV::new(code, t.clone()) });
                }
            }
            return Ok(r);
        }
        if let GType::Scalar(_) = t {
            if args.len() != 1 {
                return self.fail(line, "scalar constructor takes one argument");
            }
            let mut a = args[0].clone();
            if let GType::Vector(s, _) = &a.ty {
                let ct = vec(*s, 1);
                a = EV {
                    const_val: a.const_val.as_ref().map(|c| ConstVal { ty: ct.clone(), v: vec![cs0(c)] }),
                    effects: a.effects,
                    ..EV::new(format!("{}.x", parenthesize(&a.code)), ct)
                };
            } else if let GType::Matrix(_) = &a.ty {
                let ct = vec(scalar_kind(&a.ty).unwrap(), 1);
                a = EV {
                    const_val: a.const_val.as_ref().map(|c| ConstVal { ty: ct.clone(), v: vec![cs0(c)] }),
                    effects: a.effects,
                    ..EV::new(format!("{}[0].x", parenthesize(&a.code)), ct)
                };
            }
            return self.convert(&a, t);
        }
        if let GType::Vector(_, tn) = t {
            let tn = *tn as usize;
            if args.len() == 1 && matches!(args[0].ty, GType::Scalar(_)) {
                let a = self.convert(&args[0], &vec(sk, 1))?;
                let cv = a.const_val.as_ref().map(|c| ConstVal { ty: t.clone(), v: vec![cs0(c); tn] });
                let code = format!("{}({})", self.wgsl_type(t)?, a.code);
                return Ok(EV { effects, const_val: cv, ..EV::new(code, t.clone()) });
            }
            // Flatten components.
            let mut parts: Vec<String> = Vec::new();
            let mut cvals: Vec<ConstScalar> = Vec::new();
            let mut have = 0usize;
            for (i, a) in args.iter().enumerate() {
                if have >= tn {
                    return self.fail(line, "too many arguments to vector constructor");
                }
                let need = tn - have;
                if let GType::Matrix(am) = &a.ty {
                    let h = self.hoist(a, pre, false)?;
                    for c in 0..am.c as usize {
                        if have >= tn {
                            break;
                        }
                        for r in 0..am.r as usize {
                            if have >= tn {
                                break;
                            }
                            let el = EV::new(format!("{}[{c}][{r}]", h.code), vec(scalar_kind(&a.ty).unwrap(), 1));
                            parts.push(self.convert(&el, &vec(sk, 1))?.code);
                            if let Some(cv) = &a.const_val {
                                cvals.push(convert_scalar(cs_at(cv, c * am.r as usize + r), sk));
                            }
                            have += 1;
                        }
                    }
                    continue;
                }
                let n = if let GType::Vector(_, an) = &a.ty { *an as usize } else { 1 };
                let mut v = a.clone();
                if n > need {
                    if i != args.len() - 1 {
                        return self.fail(line, "too many arguments to vector constructor");
                    }
                    let s = if let GType::Vector(s, _) = &a.ty { *s } else { ScalarKind::Float };
                    let nt = vec(s, need as u32);
                    v = EV {
                        effects: a.effects,
                        const_val: a.const_val.as_ref().map(|c| ConstVal { ty: nt.clone(), v: c.v.iter().take(need).copied().collect() }),
                        ..EV::new(format!("{}.{}", parenthesize(&a.code), &"xyzw"[..need]), nt)
                    };
                }
                let m = n.min(need);
                let conv = self.convert(&v, &vec(sk, m as u32))?;
                parts.push(conv.code.clone());
                if let Some(cv) = &conv.const_val {
                    cvals.extend(cv.v.iter().copied());
                }
                have += m;
            }
            if have < tn {
                return self.fail(line, "not enough data provided for construction");
            }
            let code = format!("{}({})", self.wgsl_type(t)?, parts.join(", "));
            let cv = if all_const && cvals.len() == tn { Some(ConstVal { ty: t.clone(), v: cvals }) } else { None };
            return Ok(EV { effects, const_val: cv, ..EV::new(code, t.clone()) });
        }
        // Matrix (float or float16 components: ck, the WGSL scalar ws, zero z and one o).
        let GType::Matrix(m) = t else {
            return Err(CompileError::internal("constructValue: not a matrix"));
        };
        let (mc, mr) = (m.c as usize, m.r as usize);
        let ck = if m.h { ScalarKind::Float16 } else { ScalarKind::Float };
        let ckt = vec(ck, 1);
        let ws = if m.h { "f16" } else { "f32" };
        let (z, o) = if m.h { ("0.0h", "1.0h") } else { ("0.0f", "1.0f") };
        if args.len() == 1 && matches!(args[0].ty, GType::Scalar(_)) {
            let c = self.convert(&args[0], &ckt)?;
            let s = self.hoist(&c, pre, false)?;
            let mut cols: Vec<String> = Vec::new();
            for c in 0..mc {
                let comps: Vec<String> = (0..mr).map(|r| if c == r { s.code.clone() } else { z.to_string() }).collect();
                cols.push(format!("vec{mr}<{ws}>({})", comps.join(", ")));
            }
            let cv = s.const_val.as_ref().map(|c| ConstVal {
                ty: t.clone(),
                v: mat_identity(mc, mr, num(Some(&cs0(c)))).into_iter().map(ConstScalar::Num).collect(),
            });
            let code = format!("{}({})", self.wgsl_type(t)?, cols.join(", "));
            return Ok(EV { effects, const_val: cv, ..EV::new(code, t.clone()) });
        }
        if args.len() == 1 {
            if let GType::Matrix(src) = &args[0].ty {
                if src.c == m.c && src.r == m.r {
                    if src.h == m.h {
                        return Ok(args[0].clone());
                    }
                    let code = format!("{}({})", self.wgsl_type(t)?, args[0].code);
                    return Ok(EV { effects, ..EV::new(code, t.clone()) });
                }
                let h = self.hoist(&args[0], pre, false)?;
                let mut cols: Vec<String> = Vec::new();
                for c in 0..mc {
                    let mut comps: Vec<String> = Vec::new();
                    for r in 0..mr {
                        if c < src.c as usize && r < src.r as usize {
                            comps.push(if src.h == m.h { format!("{}[{c}][{r}]", h.code) } else { format!("{ws}({}[{c}][{r}])", h.code) });
                        } else {
                            comps.push(if c == r { o.to_string() } else { z.to_string() });
                        }
                    }
                    cols.push(format!("vec{mr}<{ws}>({})", comps.join(", ")));
                }
                let code = format!("{}({})", self.wgsl_type(t)?, cols.join(", "));
                return Ok(EV { effects, ..EV::new(code, t.clone()) });
            }
        }
        // Column vectors exactly?
        if args.len() == mc && args.iter().all(|a| matches!(&a.ty, GType::Vector(_, n) if *n as usize == mr)) {
            let mut codes = Vec::with_capacity(args.len());
            for a in args {
                codes.push(self.convert(a, &vec(ck, mr as u32))?.code);
            }
            let code = format!("{}({})", self.wgsl_type(t)?, codes.join(", "));
            return Ok(EV { effects, ..EV::new(code, t.clone()) });
        }
        // Flatten to scalars.
        let mut comps: Vec<String> = Vec::new();
        let mut cvals: Vec<ConstScalar> = Vec::new();
        for a in args {
            // GLSL: an argument beyond the last one used is an error (ESSL 1.00 / GLSL 4.60 section 5.4.2).
            if comps.len() >= mc * mr {
                return self.fail(line, "too many arguments to matrix constructor");
            }
            let h = if matches!(a.ty, GType::Scalar(_)) { a.clone() } else { self.hoist(a, pre, false)? };
            let n = component_count(&a.ty) as usize;
            match &a.ty {
                GType::Scalar(_) => {
                    let c = self.convert(&h, &ckt)?;
                    comps.push(c.code.clone());
                    if let Some(cv) = &c.const_val {
                        cvals.push(cs0(cv));
                    }
                }
                GType::Vector(vs, _) => {
                    for i in 0..n {
                        let el = EV::new(format!("{}{}", h.code, component_suffix(&a.ty, i)), vec(*vs, 1));
                        comps.push(self.convert(&el, &ckt)?.code);
                        if let Some(cv) = &a.const_val {
                            cvals.push(ConstScalar::Num(num(Some(&convert_scalar(cs_at(cv, i), ck)))));
                        }
                    }
                }
                GType::Matrix(am) => {
                    for c in 0..am.c as usize {
                        for r in 0..am.r as usize {
                            comps.push(if am.h == m.h { format!("{}[{c}][{r}]", h.code) } else { format!("{ws}({}[{c}][{r}])", h.code) });
                        }
                    }
                }
                _ => {}
            }
        }
        if comps.len() < mc * mr {
            return self.fail(line, "not enough data provided for matrix construction");
        }
        comps.truncate(mc * mr);
        let cv = if all_const && cvals.len() >= mc * mr {
            Some(ConstVal { ty: t.clone(), v: cvals.into_iter().take(mc * mr).collect() })
        } else {
            None
        };
        let code = format!("{}({})", self.wgsl_type(t)?, comps.join(", "));
        Ok(EV { effects, const_val: cv, ..EV::new(code, t.clone()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cs_str_formats_like_js_template_literals() {
        assert_eq!(cs_str(Some(&ConstScalar::Num(3.0))), "3");
        assert_eq!(cs_str(Some(&ConstScalar::Num(-0.0))), "0");
        assert_eq!(cs_str(Some(&ConstScalar::Num(1.5))), "1.5");
        assert_eq!(cs_str(Some(&ConstScalar::Bool(true))), "true");
        assert_eq!(cs_str(Some(&ConstScalar::Big(-12))), "-12");
        assert_eq!(cs_str(None), "undefined");
    }
}

