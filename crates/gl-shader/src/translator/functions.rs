//! Translator: function definitions, subroutines, call graph checks. Ports `src/glsl/translator/functions.ts`.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexSet;

use crate::ast::{Block, Declarator, Expr, ExprKind, FunctionDecl, Qualifiers, Stmt, StmtKind, VarDecl};
use crate::builtins::is_builtin_function;
use crate::error::{CompileError, Result};
use crate::types::{contains_opaque, type_equals, type_name, GType, UINT};

use super::ast_walk::{assigned_names, contains_node, find_in_block, Node};
use super::base::Translator;
use super::globals::QualWhere;
use super::symbols::{
    is_essl300_function, overload_key, FuncOverload, FuncOverloadRef, FuncParam, FuncSym, Handle, ParamQual, Storage, Sym,
    VarSym, EV,
};
use super::util::{array_leaf, contains_array_type, indent, sampler_wgsl_type, sanitize};

use crate::layout::MemRep;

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

impl Translator {
    // ---------------------------------------------------------------------------
    // Functions

    pub(crate) fn signature(&mut self, d: &FunctionDecl) -> Result<FuncSignature> {
        let ret = self.resolve_type(&d.return_type, &[], None)?;
        let mut params: Vec<FuncParam> = Vec::new();
        for p in &d.params {
            let t = self.resolve_type(&p.ty, &p.array_dims, None)?;
            if let Some(l0) = p.quals.layout.first() {
                return self.fail(p.line, format!("layout({}) cannot qualify a function parameter", l0.name));
            }
            if let Some(n) = &p.name {
                if n.starts_with("gl_") {
                    return self.fail(p.line, format!("'{n}': identifiers starting with 'gl_' are reserved"));
                }
            }
            let pname = p.name.clone().unwrap_or_default();
            if matches!(&t, GType::Array(_, n) if *n < 0) {
                return self.fail(p.line, format!("'{pname}': array parameters must have a size"));
            }
            let st = p.quals.storage;
            if let Some(s) = st {
                if !matches!(s, crate::ast::StorageQualifier::In | crate::ast::StorageQualifier::Out | crate::ast::StorageQualifier::Inout | crate::ast::StorageQualifier::Const) {
                    return self.fail(p.line, format!("'{}' cannot qualify a function parameter", s.as_str()));
                }
            }
            let qual = match st {
                Some(crate::ast::StorageQualifier::Out) => ParamQual::Out,
                Some(crate::ast::StorageQualifier::Inout) => ParamQual::Inout,
                _ => ParamQual::In,
            };
            self.check_memory_qualifiers(&p.quals, &t, QualWhere::Param, p.line)?;
            self.check_aux_qualifiers(&p.quals, QualWhere::Param, None, p.line)?;
            if qual != ParamQual::In && contains_opaque(&t) {
                return self.fail(p.line, format!("opaque parameter '{pname}' cannot be '{}'", qual.as_str()));
            }
            if qual != ParamQual::In && matches!(t, GType::Array(..)) && self.es_version == 0 && self.version < 120 {
                return self.fail(p.line, "array out parameters require GLSL 1.20");
            }
            params.push(FuncParam {
                ty: t,
                qual,
                memory: Some(p.quals.memory.clone()),
                is_const: st == Some(crate::ast::StorageQualifier::Const) || p.quals.const_in,
            });
        }
        if params.len() == 1 && matches!(params[0].ty, GType::Void) {
            params.clear();
        }
        if params.iter().any(|p| matches!(p.ty, GType::Void)) {
            return self.fail(d.line, format!("'{}': 'void' cannot be combined with other parameters", d.name));
        }
        Ok(FuncSignature { ret, params })
    }

    /// A function declaration / definition of the translation unit (stored in the overload for image functions: hence `Rc`).
    pub(crate) fn function_decl(&mut self, d: &Rc<FunctionDecl>) -> Result<()> {
        let sub: Option<Vec<String>> = d.quals.as_ref().and_then(|q| q.subroutine.clone());
        if let Some(s) = &sub {
            if s.is_empty() {
                return self.subroutine_type(d);
            }
        }
        let FuncSignature { ret, params } = self.signature(d)?;
        let sym0: Option<Sym> =
            if self.separate_function_names() { self.function_names.get(&d.name).cloned() } else { self.scopes[0].syms.get(&d.name).cloned() };
        if let Some(Sym::Var(_)) = &sym0 {
            return self.fail(d.line, format!("'{}': redefinition", d.name));
        }
        if self.structs.contains_key(&d.name) && self.es_version == 0 {
            return self.fail(d.line, format!("'{}': function name is already a structure name", d.name));
        }
        if self.block_names.contains(&d.name) {
            return self.fail(d.line, format!("'{}': function name is already a block name", d.name));
        }
        if d.name.starts_with("gl_") {
            return self.fail(d.line, format!("'{}': identifiers starting with 'gl_' are reserved", d.name));
        }
        // Subroutine types and functions share the function namespace (ARB_shader_subroutine; piglit shared-namespace).
        if self.sub_types.contains_key(&d.name) {
            return self.fail(d.line, format!("'{}': function name is already a subroutine type", d.name));
        }
        let dq_storage = d.quals.as_ref().and_then(|q| q.storage);
        if dq_storage == Some(crate::ast::StorageQualifier::Const) && self.es_version == 0 {
            return self.fail(d.line, format!("'{}': function return types cannot be 'const'", d.name));
        }
        if let Some(st) = dq_storage {
            if self.es_version != 0 && st != crate::ast::StorageQualifier::Const {
                return self.fail(d.line, format!("'{}': function return types cannot be '{}'", d.name, st.as_str()));
            }
        }
        // ESSL 1.00 section 6.1: arrays, and structures containing arrays, cannot be returned.
        if self.es_version == 100 && contains_array_type(&ret) {
            return self.fail(d.line, format!("'{}': functions cannot return arrays or structures containing arrays in ESSL 1.00", d.name));
        }
        if let Some(body) = &d.body {
            if !matches!(ret, GType::Void) && self.es_version == 0 && !contains_node(Node::Block(body), "Return") {
                return self.fail(d.line, format!("'{}': non-void function has no return statement", d.name));
            }
        }
        let sym = match sym0 {
            Some(Sym::Func(f)) => f,
            _ => {
                let f = Rc::new(RefCell::new(FuncSym { overloads: Vec::new(), units: None }));
                if self.separate_function_names() {
                    self.function_names.insert(d.name.clone(), Sym::Func(f.clone()));
                } else {
                    self.scopes[0].syms.insert(d.name.clone(), Sym::Func(f.clone()));
                }
                f
            }
        };
        // Shader objects declaring the function (a user function named like a built-in hides it in those only).
        sym.borrow_mut().units.get_or_insert_with(IndexSet::new).insert(self.unit_index);
        let existing: Option<FuncOverloadRef> = sym
            .borrow()
            .overloads
            .iter()
            .find(|o| {
                let o = o.borrow();
                o.params.len() == params.len() && o.params.iter().zip(params.iter()).all(|(p, q)| type_equals(&p.ty, &q.ty))
            })
            .cloned();
        let ov: FuncOverloadRef;
        if let Some(o) = existing {
            {
                let ob = o.borrow();
                if !type_equals(&ob.ret, &ret) {
                    return self.fail(d.line, format!("'{}': overloaded functions must not differ only in return type", d.name));
                }
                // GLSL 4.60 section 6.1: a definition matches its prototype's parameter qualifiers.
                if ob.params.iter().zip(params.iter()).any(|(p, q)| p.qual != q.qual || p.is_const != q.is_const) {
                    return self.fail(d.line, format!("'{}': parameter qualifiers differ from a previous declaration", d.name));
                }
                if ob.defined && d.body.is_some() {
                    return self.fail(d.line, format!("'{}': function already has a body", d.name));
                }
            }
            ov = o;
        } else {
            // GLSL 1.10/1.20 §6.1: a shader may redeclare (prototype) a built-in to define it in another shader object.
            if is_builtin_function(&d.name) && d.body.is_none() && (self.es_version != 0 || self.version >= 130) {
                return self.fail(d.line, format!("cannot redeclare builtin '{}'", d.name));
            }
            // ESSL 3.00 section 6.1: built-in functions cannot be redefined or overloaded (ESSL 1.00 allows hiding them).
            if self.es_version >= 300
                && is_builtin_function(&d.name)
                && !is_legacy_texture_name(&d.name)
                && (self.es_version >= 310 || is_essl300_function(&d.name))
            {
                return self.fail(d.line, format!("cannot redefine or overload the built-in function '{}'", d.name));
            }
            let n_overloads = sym.borrow().overloads.len();
            let wgsl = if d.name == "main" {
                "_wmain".to_string()
            } else if n_overloads == 0 && !self.separate_function_names() && !self.struct_names_in_unit().contains(&d.name) {
                self.names.borrow_mut().ident(&d.name)
            } else {
                self.fresh(&format!("{}_", sanitize(&d.name)))
            };
            let o = Rc::new(RefCell::new(FuncOverload {
                name: d.name.clone(),
                wgsl,
                params: params.clone(),
                ret: ret.clone(),
                defined: false,
                image_decl: None,
                proto_decl: None,
                image_specs: None,
            }));
            // "A program will fail to link if any shader contains two or more functions with the same name, at least one
            // of which is associated with a subroutine type" (ARB_shader_subroutine; piglit no-overloads).
            if n_overloads > 0 && (sub.is_some() || self.sub_fns.iter().any(|f| f.name == d.name)) {
                return self.fail(d.line, format!("subroutine function '{}' cannot be overloaded", d.name));
            }
            sym.borrow_mut().overloads.push(o.clone());
            // An overload declared after a first one shares the name; rename the first only if needed (WGSL has no overloading).
            ov = o;
        }
        if let Some(types) = &sub {
            self.subroutine_function(d, &ov, types)?;
        }
        if d.body.is_none() {
            let mut ob = ov.borrow_mut();
            if ob.proto_decl.is_none() {
                ob.proto_decl = Some(d.clone());
            }
            return Ok(());
        }
        ov.borrow_mut().defined = true;
        if d.name == "main" {
            if !params.is_empty() || !matches!(ret, GType::Void) {
                return self.fail(d.line, "main() must take no parameters and return void");
            }
            self.main_fn = ov.borrow().wgsl.clone();
        }
        if params.iter().any(|p| matches!(&p.ty, GType::Image(it) if !it.bh) || (!matches!(p.ty, GType::Sampler(_)) && contains_opaque(&p.ty))) {
            // (Also arrays / structures containing samplers: emitted per global argument, see userCall.)
            if sub.is_some() {
                return self.fail(d.line, "subroutine functions cannot have image parameters");
            }
            {
                let mut ob = ov.borrow_mut();
                ob.params = params;
                ob.image_decl = Some(d.clone());
            }
            self.image_fns.push(ov);
            return Ok(());
        }
        if params.iter().any(|p| matches!(&p.ty, GType::Sampler(st) if !st.bh)) {
            // Direct calls with global samplers use specializations too, so that the sampler state emulation (swizzle,
            // border color, non-seamless cube maps, ...) applies inside the function. The generic version (texture and
            // sampler parameters) serves subroutine dispatch and calls passing a sampler parameter.
            {
                let mut ob = ov.borrow_mut();
                ob.params = params;
                ob.image_decl = Some(d.clone());
            }
            if !self.image_fns.iter().any(|f| Rc::ptr_eq(f, &ov)) {
                self.image_fns.push(ov.clone());
            }
        }
        self.emit_function(d, &ov, None)
    }

    // ---------------------------------------------------------------------------
    // Subroutines: a subroutine uniform is a u32 selection (subroutine index) in the stage-local `_w_sub` table of the
    // default uniform block; calls go through a generated dispatcher that switches on the selection.

    /// Functions declared and called but never defined, by callers that main() never reaches (no link error, GLSL 4.60
    /// section 6.1; piglit declared-called-not-defined-not-in-main-shader): WGSL needs a definition, so they get one
    /// returning a zero value.
    pub(crate) fn emit_undefined_stubs(&mut self) -> Result<()> {
        let called: Vec<FuncOverloadRef> = self.called_overloads.iter().map(|k| k.0.clone()).collect();
        for ov in called {
            let (defined, d, name, skip, ret) = {
                let o = ov.borrow();
                (
                    o.defined,
                    o.proto_decl.clone(),
                    o.name.clone(),
                    o.params.iter().any(|p| contains_opaque(&p.ty)) || contains_opaque(&o.ret),
                    o.ret.clone(),
                )
            };
            // (A function main() reaches is a link error: no stub.)
            let Some(d) = d else { continue };
            if defined || self.undefined_functions.contains(&name) || skip {
                continue;
            }
            let line = d.line;
            let mut stmts: Vec<Stmt> = Vec::new();
            if !matches!(ret, GType::Void) {
                let quals = Qualifiers::default();
                stmts.push(Stmt {
                    line,
                    kind: StmtKind::Decl(VarDecl {
                        line,
                        quals,
                        ty: d.return_type.clone(),
                        declarators: vec![Declarator { line, name: "_wstub".to_string(), array_dims: Vec::new(), init: None }],
                    }),
                });
                stmts.push(Stmt { line, kind: StmtKind::Return(Some(Expr::new(line, ExprKind::Ident("_wstub".to_string())))) });
            }
            ov.borrow_mut().defined = true;
            let params: Vec<_> = d
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let mut p = p.clone();
                    if p.name.is_none() {
                        p.name = Some(format!("_wp{i}"));
                    }
                    p
                })
                .collect();
            let stub = Rc::new(FunctionDecl {
                line: d.line,
                return_type: d.return_type.clone(),
                name: d.name.clone(),
                params,
                body: Some(Block { line, stmts, scoped: false, precise: None }),
                quals: d.quals.clone(),
            });
            self.emit_function(&stub, &ov, None)?;
        }
        Ok(())
    }

    pub(crate) fn undefined_reachable(&mut self) -> Vec<String> {
        let undef: Vec<FuncOverloadRef> =
            self.called_overloads.iter().map(|k| k.0.clone()).filter(|o| !o.borrow().defined).collect();
        if undef.is_empty() {
            return Vec::new();
        }
        let seen = self.reachable_functions();
        // (Calls outside any function, e.g. in global initializers, count as reachable.)
        undef
            .iter()
            .filter(|o| {
                let key = overload_key(&o.borrow());
                seen.contains(&key) || !self.called_from_function.contains(&key)
            })
            .map(|o| o.borrow().name.clone())
            .collect()
    }

    /// The use keys of the symbols that code reachable from `main` names, what GL 4.6 7.3.1 means by an active variable
    /// (a function nothing calls does not make its samplers active). `None` when this unit cannot tell: it has no `main`,
    /// or it calls a function another unit defines.
    pub(crate) fn reachable_uses(&self) -> Option<IndexSet<String>> {
        if self.main_fn.is_empty() || !self.undefined_functions.is_empty() {
            return None;
        }
        let reachable = self.reachable_functions();
        let mut uses = self.global_uses.clone();
        for (f, keys) in &self.fn_uses {
            if reachable.contains(f) {
                uses.extend(keys.iter().cloned());
            }
        }
        Some(uses)
    }

    /// The overload keys of `main` and of what it calls, through subroutine uniforms too.
    fn reachable_functions(&self) -> HashSet<String> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut work: Vec<String> = self.call_graph.keys().chain(self.fn_uses.keys()).filter(|k| k.starts_with("main(")).cloned().collect();
        while let Some(k) = work.pop() {
            if seen.contains(&k) {
                continue;
            }
            seen.insert(k.clone());
            if let Some(callees) = self.call_graph.get(&k) {
                for c in callees {
                    if let Some(ty) = c.strip_prefix("subroutine:") {
                        for f in &self.sub_fns {
                            if f.types.iter().any(|t| t == ty) {
                                work.push(overload_key(&f.ov.borrow()));
                            }
                        }
                    } else {
                        work.push(c.clone());
                    }
                }
            }
        }
        seen
    }

    /// GLSL 4.60 section 6.1: no recursion, not even static, including calls through subroutine uniforms.
    pub(crate) fn check_recursion(&mut self) -> Result<()> {
        let mut state: HashMap<String, u8> = HashMap::new();
        let keys: Vec<String> = self.call_graph.keys().cloned().collect();
        for k in keys {
            if !state.contains_key(&k) {
                self.recursion_visit(&k, &mut state)?;
            }
        }
        Ok(())
    }

    fn recursion_edges(&self, k: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        if let Some(callees) = self.call_graph.get(k) {
            for c in callees {
                if let Some(ty) = c.strip_prefix("subroutine:") {
                    for f in &self.sub_fns {
                        if f.types.iter().any(|t| t == ty) {
                            out.push(overload_key(&f.ov.borrow()));
                        }
                    }
                } else {
                    out.push(c.clone());
                }
            }
        }
        out
    }

    fn recursion_visit(&self, k: &str, state: &mut HashMap<String, u8>) -> Result<()> {
        state.insert(k.to_string(), 1);
        for c in self.recursion_edges(k) {
            match state.get(&c).copied() {
                Some(1) => {
                    let short = c.split('(').next().unwrap_or(&c);
                    return self.fail(0, format!("recursion is not allowed ('{short}' calls itself)"));
                }
                None => self.recursion_visit(&c, state)?,
                _ => {}
            }
        }
        state.insert(k.to_string(), 2);
        Ok(())
    }

    pub(crate) fn emit_image_specializations(&mut self) -> Result<()> {
        let mut again = true;
        while again {
            again = false;
            // (The TS iterates the live array / map: entries added meanwhile are visited too.)
            let mut oi = 0usize;
            while oi < self.image_fns.len() {
                let ov = self.image_fns[oi].clone();
                oi += 1;
                let Some(decl) = ov.borrow().image_decl.clone() else { continue }; // called but never defined: a link error
                let mut si = 0usize;
                loop {
                    let sp = {
                        let b = ov.borrow();
                        b.image_specs.as_ref().and_then(|m| m.get_index(si)).map(|(_, s)| s.clone())
                    };
                    let Some(sp) = sp else { break };
                    si += 1;
                    if sp.emitted {
                        continue;
                    }
                    {
                        let mut b = ov.borrow_mut();
                        if let Some(m) = b.image_specs.as_mut() {
                            if let Some((_, s)) = m.get_index_mut(si - 1) {
                                s.emitted = true;
                            }
                        }
                    }
                    again = true;
                    let copy = {
                        let mut c = ov.borrow().clone();
                        c.wgsl = sp.wgsl.clone();
                        Rc::new(RefCell::new(c))
                    };
                    self.emit_function(&decl, &copy, Some(&sp.args))?;
                }
            }
        }
        Ok(())
    }

    /// Whether the function body uses the local `name` only as the operand of length() (`a.length()`, `a[i].length()`):
    /// such variables need no storage (WGSL rejects locals of more than 32767 elements).
    pub(crate) fn length_only_local(&mut self, name: &str) -> bool {
        let Some(cb) = self.current_body.clone() else { return true };
        let Some(body) = &cb.body else { return true };
        fn root_ident(e: &Expr) -> Option<(&str, u32)> {
            match &e.kind {
                ExprKind::Ident(n) => Some((n, e.id)),
                ExprKind::Index { base, .. } => root_ident(base),
                _ => None,
            }
        }
        let excluded: RefCell<HashSet<u32>> = RefCell::new(HashSet::new());
        let candidates: RefCell<Vec<u32>> = RefCell::new(Vec::new());
        let any = Cell::new(false);
        find_in_block(body, &|n| {
            if let Node::Expr(e) = n {
                match &e.kind {
                    ExprKind::Length(op) => {
                        if let Some((rn, id)) = root_ident(op) {
                            if rn == name {
                                // (Indices inside the operand still count.)
                                excluded.borrow_mut().insert(id);
                            }
                        }
                    }
                    ExprKind::Ident(n2) if n2 == name => {
                        candidates.borrow_mut().push(e.id);
                        any.set(true);
                    }
                    _ => {}
                }
            }
            false
        });
        let ex = excluded.borrow();
        let used = candidates.borrow().iter().any(|id| !ex.contains(id));
        !used
    }

    pub(crate) fn emit_function(&mut self, d: &Rc<FunctionDecl>, ov: &FuncOverloadRef, image_args: Option<&[Option<EV>]>) -> Result<()> {
        self.push_scope();
        self.current_fn = Some(ov.clone());
        self.current_body = Some(d.clone());
        let mut param_decls: Vec<String> = Vec::new();
        let mut prologue: Vec<String> = Vec::new();
        let Some(dbody) = &d.body else {
            return Err(CompileError::internal("Cannot read properties of undefined (reading 'stmts')"));
        };
        let assigned = assigned_names(dbody, true);
        let (ov_params, ov_ret, ov_wgsl) = {
            let o = ov.borrow();
            (o.params.clone(), o.ret.clone(), o.wgsl.clone())
        };
        let image_arg = |i: usize| -> Option<&EV> { image_args.and_then(|a| a.get(i)).and_then(|x| x.as_ref()) };
        for (i, p) in d.params.iter().enumerate() {
            let Some(fp) = ov_params.get(i) else {
                return Err(CompileError::internal("Cannot destructure property 'type' of 'ov.params[i]' as it is undefined."));
            };
            let (ty, qual) = (fp.ty.clone(), fp.qual);
            if contains_opaque(&ty) && qual != ParamQual::In {
                return self.fail(p.line, format!("opaque type '{}' parameters cannot be 'out' or 'inout'", type_name(&ty)));
            }
            let pname: &str = p.name.as_deref().unwrap_or("");
            if pname.is_empty() && self.es_version == 0 {
                return self.fail(p.line, format!("'{}': formal parameter lacks a name", d.name));
            }
            if pname.is_empty() {
                // Unnamed parameter.
                if let GType::Sampler(st) = &ty {
                    if !st.bh {
                        // (A specialization for a global sampler takes no parameter.)
                        if image_arg(i).and_then(|a| a.handles.as_ref()).is_none() {
                            let a = self.fresh("p");
                            param_decls.push(format!("{a}: {}", self.handle_type(st)?));
                            let b = self.fresh("p");
                            param_decls.push(format!("{b}: {}", sampler_wgsl_type(st)));
                        }
                        continue;
                    }
                }
                let a = self.fresh("p");
                let wt = self.wgsl_type(&ty)?;
                param_decls.push(format!(
                    "{a}: {}",
                    if qual == ParamQual::In { wt } else { format!("ptr<function, {wt}>") }
                ));
                continue;
            }
            if let GType::Sampler(st) = &ty {
                if !st.bh {
                    if let Some(a) = image_arg(i) {
                        if let Some(h) = &a.handles {
                            // Specialization for a global sampler argument.
                            let mut sym = VarSym::new(pname, ty.clone(), Storage::Handle, "");
                            sym.handles = Some(h.clone());
                            sym.readonly = true;
                            self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                            continue;
                        }
                    }
                }
            }
            if matches!(&ty, GType::Sampler(st) if !st.bh) || matches!(&ty, GType::Image(it) if !it.bh) {
                let tex = self.fresh(&format!("{}_tex", sanitize(pname)));
                if let GType::Sampler(st) = &ty {
                    let smp = self.fresh(&format!("{}_smp", sanitize(pname)));
                    param_decls.push(format!("{tex}: {}", self.handle_type(st)?));
                    param_decls.push(format!("{smp}: {}", sampler_wgsl_type(st)));
                    let mut sym = VarSym::new(pname, ty.clone(), Storage::Handle, "");
                    sym.handles = Some(vec![Handle { tex, smp, layer: None }]);
                    sym.readonly = true;
                    self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                } else {
                    let Some(a) = image_arg(i).filter(|a| a.handles.is_some()) else {
                        return self.fail(p.line, "internal: image parameter without an image argument");
                    };
                    let mut sym = VarSym::new(pname, ty.clone(), Storage::Handle, "");
                    sym.handles = a.handles.clone();
                    sym.readonly = true;
                    sym.image = a.root.as_ref().and_then(|r| r.borrow().image.clone());
                    sym.memory = fp.memory.clone();
                    self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                }
                continue;
            }
            let ac_root = image_arg(i).and_then(|a| a.root.clone());
            let ac_offset = ac_root.as_ref().and_then(|r| r.borrow().ac_offset);
            if matches!(array_leaf(&ty), GType::AtomicUint) && ac_offset.is_some() {
                let acr = ac_root.unwrap();
                let ac_offset = ac_offset.unwrap();
                // Atomic counters of a global counter array: the flat index of the argument (see userCall).
                let flat = self.fresh(&format!("{}_ac", sanitize(pname)));
                param_decls.push(format!("{flat}: i32"));
                let acb = acr.borrow().clone();
                if matches!(ty, GType::Array(..)) {
                    let mut sym = acb;
                    sym.name = pname.to_string();
                    sym.ty = ty.clone();
                    sym.readonly = true;
                    sym.ac_flat = Some(flat);
                    self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                } else {
                    let code = format!("{}[{ac_offset} + _wacb_{} + {flat}]", acb.code, acb.code);
                    let mut sym = VarSym::new(pname, ty.clone(), Storage::Uniform, code);
                    sym.readonly = true;
                    sym.use_keys = acb.use_keys.clone();
                    sym.rep = Some(MemRep::Atomic(UINT));
                    self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                }
                continue;
            }
            if contains_opaque(&ty) {
                // Specialization for a global array / structure containing samplers: the parameter names the global.
                let Some(root) = image_arg(i).and_then(|a| a.root.clone()) else {
                    return self.fail(p.line, "arrays/structs of opaque types cannot be function parameters");
                };
                let mut sym = root.borrow().clone();
                sym.name = pname.to_string();
                sym.readonly = true;
                self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                continue;
            }
            let wt = self.wgsl_type(&ty)?;
            if qual == ParamQual::In {
                if assigned.contains(pname) && p.quals.storage != Some(crate::ast::StorageQualifier::Const) && !p.quals.const_in {
                    let pin = self.fresh(&format!("{}_in", sanitize(pname)));
                    let local = self.names.borrow_mut().ident(pname);
                    param_decls.push(format!("{pin}: {wt}"));
                    prologue.push(format!("var {local} = {pin};"));
                    let sym = VarSym::new(pname, ty.clone(), Storage::Local, local);
                    self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                } else {
                    let local = self.names.borrow_mut().ident(pname);
                    param_decls.push(format!("{local}: {wt}"));
                    let mut sym = VarSym::new(pname, ty.clone(), Storage::Param, local);
                    sym.readonly = true;
                    self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
                }
            } else {
                let local = self.names.borrow_mut().ident(pname);
                param_decls.push(format!("{local}: ptr<function, {wt}>"));
                let sym = VarSym::new(pname, ty.clone(), Storage::Param, format!("(*{local})"));
                self.declare(pname, Sym::Var(sym.into_ref()), p.line)?;
            }
        }
        for u in &self.uniform_params {
            param_decls.push(format!("{u}: vec3<u32>"));
        }
        let mut lines: Vec<String> = Vec::new();
        for s in &dbody.stmts {
            self.stmt(s, &mut lines)?;
        }
        // Without what can never run (a WGSL compiler warns about each such statement), and a return at the end of a
        // non-void function only where the end can be reached (WGSL requires one there, and warns about one elsewhere).
        let (mut lines, falls_through) = crate::wgsl_reach::strip_lines(&lines);
        if !matches!(ov_ret, GType::Void) && falls_through {
            let z = self.zero_value(&ov_ret)?;
            lines.push(format!("return {z};"));
        }
        self.pop_scope();
        self.current_fn = None;
        let ret_type = if matches!(ov_ret, GType::Void) { String::new() } else { format!(" -> {}", self.wgsl_type(&ov_ret)?) };
        let body = prologue.iter().chain(lines.iter()).map(|l| indent(l)).collect::<Vec<_>>().join("\n");
        self.functions.push(format!("fn {ov_wgsl}({}){ret_type} {{\n{body}\n}}", param_decls.join(", ")));
        Ok(())
    }
}

