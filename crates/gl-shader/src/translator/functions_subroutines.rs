//! Translator: subroutine types, functions, uniforms, calls and dispatchers. Ports the subroutine part of
//! `src/glsl/translator/functions.ts`.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;


use crate::ast::{Declarator, Expr, ExprKind, FunctionDecl, Qualifiers, TypeSpec};
use crate::error::{CompileError, Result};
use crate::types::{type_equals, GType, ScalarKind, UINT};

use super::ast_walk::expr_has_effects;
use super::base::Translator;
use super::base_types::{SubFn, SubType};
use super::stage_types::{
    SubroutineFnInfo, SubroutineInfo, SubroutineUniformDecl, SubroutineUniformDeclRef, SubroutineUniformInfo,
};
use super::symbols::{
    FuncOverload, FuncOverloadRef, FuncParam, ParamQual, Storage, Sym,
    VarSym, EV,
};
use super::util::{sampler_wgsl_type, sanitize};


/// Result of `signature()`: the return type and parameter list of a function declaration.
#[derive(Clone, Debug)]
pub struct FuncSignature {
    pub ret: GType,
    pub params: Vec<FuncParam>,
}

/// `/^(texture(1D|2D|3D|Cube)|shadow(1D|2D))/`.
fn is_legacy_texture_name(n: &str) -> bool {
    ["texture1D", "texture2D", "texture3D", "textureCube", "shadow1D", "shadow2D"].iter().any(|p| n.starts_with(p))
}

/// JS `Set` holds at most 2^24 entries: a larger subroutine uniform array throws a RangeError in the TS (hostile sizes).
const SET_MAX: i64 = 1 << 24;

impl Translator {
    /// `subroutine vec4 ColorFn(vec3 n);`
    pub(crate) fn subroutine_type(&mut self, d: &FunctionDecl) -> Result<()> {
        if d.body.is_some() {
            return self.fail(d.line, format!("subroutine type '{}' cannot have a body", d.name));
        }
        if self.sub_types.contains_key(&d.name) {
            return self.fail(d.line, format!("'{}': subroutine type redefinition", d.name));
        }
        if self.scopes[0].syms.contains_key(&d.name) {
            return self.fail(d.line, format!("'{}': subroutine type name is already declared", d.name));
        }
        let sig = self.signature(d)?;
        self.sub_types.insert(d.name.clone(), SubType { ret: sig.ret, params: sig.params });
        Ok(())
    }

    /// `layout(index = N) subroutine(T1, T2) vec4 f(...)`
    pub(crate) fn subroutine_function(&mut self, d: &FunctionDecl, ov: &FuncOverloadRef, types: &[String]) -> Result<()> {
        for t in types {
            let Some(st) = self.sub_types.get(t).cloned() else {
                return self.fail(d.line, format!("'{t}' is not a subroutine type"));
            };
            let same = {
                let o = ov.borrow();
                type_equals(&st.ret, &o.ret)
                    && st.params.len() == o.params.len()
                    && st.params.iter().zip(o.params.iter()).all(|(p, q)| p.qual == q.qual && type_equals(&p.ty, &q.ty))
            };
            if !same {
                return self.fail(d.line, format!("subroutine function '{}' does not match the signature of subroutine type '{t}'", d.name));
            }
        }
        let Some(dq) = &d.quals else {
            return Err(CompileError::internal("Cannot read properties of undefined (reading 'layout')"));
        };
        if self.layout_value(dq, "location")?.is_defined() {
            return self.fail(d.line, "layout(location) cannot qualify a subroutine function");
        }
        if self.has_layout(dq, "index") && self.es_version == 0 && self.version < 430 && !self.extension_enabled("GL_ARB_explicit_uniform_location") {
            return self.fail(d.line, "layout(index) on subroutine functions requires GLSL 4.30 or GL_ARB_explicit_uniform_location");
        }
        let index: Option<i64> = self.layout_value(dq, "index")?.value();
        if let Some(prev) = self.sub_fns.iter_mut().find(|f| Rc::ptr_eq(&f.ov, ov)) {
            for t in types {
                if !prev.types.contains(t) {
                    prev.types.push(t.clone());
                }
            }
            if index.is_some() {
                prev.index = index;
            }
            return Ok(());
        }
        if self.sub_fns.iter().any(|f| f.name == d.name) {
            return self.fail(d.line, format!("subroutine function '{}' cannot be overloaded", d.name));
        }
        self.sub_fns.push(SubFn { name: d.name.clone(), ov: ov.clone(), types: types.to_vec(), index, line: d.line });
        Ok(())
    }

    /// `layout(location = N) subroutine uniform ColorFn u[2];`
    pub(crate) fn subroutine_uniform(&mut self, q: &Qualifiers, spec: &TypeSpec, decl: &Declarator) -> Result<()> {
        if !self.sub_types.contains_key(&spec.name) {
            return self.fail(decl.line, format!("'{}' is not a subroutine type", spec.name));
        }
        if self.layout_value(q, "index")?.is_defined() {
            return self.fail(decl.line, "layout(index) cannot qualify a subroutine uniform");
        }
        if decl.init.is_some() {
            return self.fail(decl.line, "subroutine uniforms cannot have initializers");
        }
        let dims: Vec<&Option<Expr>> = spec.array_dims.iter().chain(decl.array_dims.iter()).collect();
        let mut size: i64 = 1;
        let mut sizes: Vec<i64> = Vec::new();
        for dim in &dims {
            let Some(dim) = dim else {
                return self.fail(decl.line, "subroutine uniform arrays must have an explicit size");
            };
            let n = self.const_int(dim, "array size")?;
            if n <= 0 {
                return self.fail(decl.line, "array size must be positive");
            }
            sizes.push(n);
            size *= n;
        }
        let location = self.layout_value(q, "location")?.value();
        let loc_const = self.fresh(&format!("sl_{}_", sanitize(&decl.name)));
        let su = Rc::new(RefCell::new(SubroutineUniformDecl {
            name: decl.name.clone(),
            ty: spec.name.clone(),
            size,
            dims: sizes,
            arrayed: !dims.is_empty(),
            location,
            loc_const,
            dispatcher: None,
            line: decl.line,
        }));
        self.sub_uniforms.push(su.clone());
        let mut sym = VarSym::new(decl.name.clone(), UINT, Storage::Uniform, "");
        sym.readonly = true;
        sym.subroutine = Some(su);
        self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)
    }

    pub(crate) fn subroutine_call(&mut self, e: &Expr, su: &SubroutineUniformDeclRef, pre: &mut Vec<String>, discard_result: bool) -> Result<EV> {
        let ExprKind::Call { args: eargs, subroutine_index, subroutine_indices, .. } = &e.kind else {
            return Err(CompileError::internal("subroutineCall: not a call expression"));
        };
        let (su_ty, su_name, su_arrayed, su_dims, su_loc_const) = {
            let s = su.borrow();
            (s.ty.clone(), s.name.clone(), s.arrayed, s.dims.clone(), s.loc_const.clone())
        };
        let Some(st) = self.sub_types.get(&su_ty).cloned() else {
            return Err(CompileError::internal("Cannot read properties of undefined (reading 'params')"));
        };
        let mut sel = su_loc_const.clone();
        if let Some(si) = subroutine_index {
            if !su_arrayed {
                return self.fail(e.line, format!("'{su_name}' is not an array"));
            }
            let indices: Vec<&Expr> = match subroutine_indices {
                Some(v) => v.iter().collect(),
                None => vec![&**si],
            };
            if indices.len() != su_dims.len() {
                return self.fail(
                    e.line,
                    format!("subroutine uniform array '{su_name}' must be indexed with {} indices", su_dims.len()),
                );
            }
            // Flattened element index (row-major over the dimensions, outermost first).
            let mut flat = String::new();
            for (k, ie) in indices.iter().enumerate() {
                let iv = self.expr(ie, pre, false)?;
                let idx = self.value(&iv)?;
                if !matches!(idx.ty, GType::Scalar(ScalarKind::Int | ScalarKind::Uint)) {
                    return self.fail(e.line, "array index must be an integer");
                }
                let term = format!("min(u32({}), {}u)", idx.code, su_dims[k] - 1);
                flat = if k == 0 { term } else { format!("({flat}) * {}u + {term}", su_dims[k]) };
            }
            sel = format!("{su_loc_const} + {flat}");
        } else if su_arrayed {
            return self.fail(e.line, format!("subroutine uniform array '{su_name}' must be indexed"));
        }
        let any_effects = eargs.iter().any(expr_has_effects);
        let mut args: Vec<EV> = Vec::new();
        for a in eargs {
            let mut v = self.expr(a, pre, false)?;
            if any_effects && v.handles.is_none() && !v.lvalue && !v.simple && v.const_val.is_none() {
                v = self.hoist(&v, pre, false)?;
            }
            args.push(v);
        }
        self.uses_default_block = true;
        let dispatcher = {
            let existing = su.borrow().dispatcher.clone();
            match existing {
                Some(d) => d,
                None => {
                    let d = self.fresh(&format!("_sub_{}_", sanitize(&su_name)));
                    su.borrow_mut().dispatcher = Some(d.clone());
                    d
                }
            }
        };
        let ov: FuncOverloadRef = Rc::new(RefCell::new(FuncOverload {
            name: su_name,
            wgsl: dispatcher,
            params: st.params.clone(),
            ret: st.ret.clone(),
            defined: true,
            image_decl: None,
            proto_decl: None,
            image_specs: None,
        }));
        self.current_sub_call_type = Some(su_ty);
        let r = self.user_call(e, &[ov], &args, pre, discard_result, Some(&format!("_u._w_sub[{sel}].x")));
        self.current_sub_call_type = None;
        r
    }

    /// Assign subroutine indices and uniform locations; emit location constants and dispatchers.
    pub(crate) fn finish_subroutines(&mut self) -> Result<()> {
        if self.sub_fns.is_empty() && self.sub_uniforms.is_empty() {
            return Ok(());
        }
        // Indices: explicit layout(index) first, then declaration order.
        let mut used_idx: HashSet<i64> = HashSet::new();
        for f in &self.sub_fns {
            let Some(idx) = f.index else { continue };
            if idx < 0 {
                return self.fail(f.line, "subroutine index must be non-negative");
            }
            if used_idx.contains(&idx) {
                return self.fail(f.line, format!("subroutine index {idx} is used by more than one function"));
            }
            used_idx.insert(idx);
        }
        let mut next: i64 = 0;
        let mut functions: Vec<SubroutineFnInfo> = Vec::new();
        for fi in 0..self.sub_fns.len() {
            let (defined, name, line, index, types) = {
                let f = &self.sub_fns[fi];
                (f.ov.borrow().defined, f.name.clone(), f.line, f.index, f.types.clone())
            };
            if !defined {
                return self.fail(line, format!("subroutine function '{name}' is declared but never defined"));
            }
            let index = match index {
                Some(i) => i,
                None => {
                    while used_idx.contains(&next) {
                        next += 1;
                    }
                    self.sub_fns[fi].index = Some(next);
                    used_idx.insert(next);
                    next
                }
            };
            functions.push(SubroutineFnInfo { name, index, types });
        }
        // Locations: explicit layout(location) first, then declaration order.
        let mut used_loc: HashSet<i64> = HashSet::new();
        let uniforms_list: Vec<SubroutineUniformDeclRef> = self.sub_uniforms.clone();
        for u in &uniforms_list {
            let (location, size, line) = {
                let ub = u.borrow();
                (ub.location, ub.size, ub.line)
            };
            let Some(loc) = location else { continue };
            if loc < 0 {
                return self.fail(line, "subroutine uniform location must be non-negative");
            }
            if size > SET_MAX {
                return Err(CompileError::internal("Set maximum size exceeded"));
            }
            for i in 0..size {
                if used_loc.contains(&(loc + i)) {
                    return self.fail(line, format!("subroutine uniform location {} is used more than once", loc + i));
                }
                used_loc.insert(loc + i);
            }
        }
        let mut loc: i64 = 0;
        let mut num_locations: i64 = 0;
        let mut uniforms: Vec<SubroutineUniformInfo> = Vec::new();
        for u in &uniforms_list {
            let (location, size) = {
                let ub = u.borrow();
                (ub.location, ub.size)
            };
            let location = match location {
                Some(l) => l,
                None => {
                    if size > SET_MAX || used_loc.len() as i64 + size > SET_MAX {
                        return Err(CompileError::internal("Set maximum size exceeded"));
                    }
                    loop {
                        let mut ok = true;
                        for i in 0..size {
                            if used_loc.contains(&(loc + i)) {
                                ok = false;
                            }
                        }
                        if ok {
                            break;
                        }
                        loc += 1;
                    }
                    u.borrow_mut().location = Some(loc);
                    for i in 0..size {
                        used_loc.insert(loc + i);
                    }
                    loc
                }
            };
            num_locations = num_locations.max(location + size);
            let (uname, utype, arrayed, dims, loc_const, dispatcher) = {
                let ub = u.borrow();
                (ub.name.clone(), ub.ty.clone(), ub.arrayed, ub.dims.clone(), ub.loc_const.clone(), ub.dispatcher.clone())
            };
            let mut compatible: Vec<i64> =
                self.sub_fns.iter().filter(|f| f.types.contains(&utype)).map(|f| f.index.unwrap_or(0)).collect();
            compatible.sort();
            // No compatible function is a link error (another shader object of the stage may define them).
            uniforms.push(SubroutineUniformInfo {
                name: uname,
                ty: utype,
                location,
                size,
                arrayed,
                compatible,
                dims: if dims.len() > 1 { Some(dims) } else { None },
            });
            self.globals.push(format!("const {loc_const}: u32 = {location}u;"));
            if dispatcher.is_some() {
                let f = self.subroutine_dispatcher(u)?;
                self.functions.push(f);
            }
        }
        self.sub_info = Some(SubroutineInfo { functions, uniforms, num_locations });
        Ok(())
    }

    pub(crate) fn subroutine_dispatcher(&mut self, u: &SubroutineUniformDeclRef) -> Result<String> {
        let (u_ty, u_line, u_dispatcher) = {
            let ub = u.borrow();
            (ub.ty.clone(), ub.line, ub.dispatcher.clone())
        };
        let Some(st) = self.sub_types.get(&u_ty).cloned() else {
            return Err(CompileError::internal("Cannot read properties of undefined (reading 'params')"));
        };
        let sel = self.fresh("sel");
        let mut decls: Vec<String> = vec![format!("{sel}: u32")];
        let mut pass: Vec<String> = Vec::new();
        for p in &st.params {
            let a = self.fresh("sa");
            if let GType::Sampler(sty) = &p.ty {
                if !sty.bh {
                    decls.push(format!("{a}t: {}", self.handle_type(sty)?));
                    decls.push(format!("{a}s: {}", sampler_wgsl_type(sty)));
                    pass.push(format!("{a}t"));
                    pass.push(format!("{a}s"));
                    continue;
                }
            }
            if matches!(&p.ty, GType::Image(it) if !it.bh) {
                return self.fail(u_line, "image parameters are not supported in subroutines");
            }
            let wt = self.wgsl_type(&p.ty)?;
            decls.push(format!("{a}: {}", if p.qual == ParamQual::In { wt } else { format!("ptr<function, {wt}>") }));
            pass.push(a);
        }
        for up in &self.uniform_params {
            decls.push(format!("{up}: vec3<u32>"));
            pass.push(up.clone());
        }
        let is_void = matches!(st.ret, GType::Void);
        let mut fns: Vec<&SubFn> = self.sub_fns.iter().filter(|f| f.types.contains(&u_ty)).collect();
        fns.sort_by_key(|f| f.index.unwrap_or(0));
        let cases: Vec<String> = fns
            .iter()
            .map(|f| {
                let call = format!("{}({})", f.ov.borrow().wgsl, pass.join(", "));
                format!(
                    "    case {}u: {{ {} }}",
                    f.index.map(|i| i.to_string()).unwrap_or_else(|| "null".to_string()),
                    if is_void { format!("{call};") } else { format!("return {call};") }
                )
            })
            .collect();
        let mut body: Vec<String> = vec![format!("  switch ({sel}) {{")];
        body.extend(cases);
        body.push("    default: {}".to_string());
        body.push("  }".to_string());
        if !is_void {
            let z = self.zero_value(&st.ret)?;
            body.push(format!("  return {z};"));
        }
        let ret = if is_void { String::new() } else { format!(" -> {}", self.wgsl_type(&st.ret)?) };
        Ok(format!(
            "fn {}({}){ret} {{\n{}\n}}",
            u_dispatcher.unwrap_or_else(|| "null".to_string()),
            decls.join(", "),
            body.join("\n")
        ))
    }
}
