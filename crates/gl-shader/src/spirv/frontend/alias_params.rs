//! Pointers passed to functions that alias (Vulkan environment). A WGSL pointer parameter reaches the GLSL backends as an
//! `inout` parameter, copied in and out, so two parameters of one variable, or a parameter of a module-scope variable the function
//! names as well, would each work on a copy of their own. SPIR-V lets a function do both (`func(&a, &a)`; a `Private` variable
//! passed to a function that stores to it by name), so such a call goes to a copy of the function that names the variable once:
//! the parameters that are one variable are one parameter, and one that is a module-scope variable is not a parameter at all.
use std::collections::HashSet;
use std::rc::Rc;

use crate::spirv::spirv::Op;
use crate::translator::stage_types::SpirvEnv;

use super::base::SpirvFrontend;
use super::ir::*;

/// What a parameter of a function is in the copy made for a call with aliasing pointers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ParamBind {
    /// A parameter of its own.
    Own,
    /// The parameter of this index (before it), which is the same variable.
    Same(usize),
    /// The module-scope variable of this id.
    Global(u32),
}

impl SpirvFrontend {
    /// The module-scope variables the function `f` names, and the functions it calls.
    fn globals_named(&mut self, f: u32) -> Rc<HashSet<u32>> {
        if let Some(named) = self.named_globals.get(&f) {
            return named.clone();
        }
        let mut named: HashSet<u32> = HashSet::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let mut work = vec![f];
        while let Some(id) = work.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(func) = self.functions.get(&id) else { continue };
            for b in &func.blocks {
                for i in b.phis.iter().chain(b.body.iter()).chain(std::iter::once(&b.term)) {
                    if i.op == Op::FunctionCall {
                        work.push(i.w[2]);
                    }
                    named.extend(i.w.iter().copied().filter(|x| self.globals.contains_key(x)));
                }
            }
        }
        let named = Rc::new(named);
        self.named_globals.insert(f, named.clone());
        named
    }

    /// The code of the variable a pointer argument is, when it is a plain reference the callee takes as a pointer.
    fn aliasable_arg(&self, param_type: Option<u32>, arg: u32, param: Option<u32>) -> Option<String> {
        if param.is_some_and(|p| self.folded_param(p).is_some()) || param_type.is_some_and(|t| self.is_dyn_ptr_type(t)) {
            return None;
        }
        match self.values.get(&arg) {
            Some(Val::Ptr(p)) if p.kind == PKind::Ref && matches!(*p.rep, Rep::Nat) => Some(p.ref_.clone()),
            _ => None,
        }
    }

    /// How the parameters of the function `f` are the pointers `args` of a call, when some of them are one variable (or a
    /// variable the function names): `None` for a call with pointers of their own.
    pub(crate) fn alias_binds(&mut self, f: u32, args: &[u32]) -> Option<Vec<ParamBind>> {
        if self.env != SpirvEnv::Vulkan {
            return None;
        }
        let params = self.functions.get(&f)?.params.clone();
        let named = self.globals_named(f);
        let mut refs: Vec<Option<String>> = Vec::with_capacity(args.len());
        for (k, x) in args.iter().enumerate() {
            let param = params.get(k);
            refs.push(self.aliasable_arg(param.map(|p| p.1), *x, param.map(|p| p.0)));
        }
        let mut binds: Vec<ParamBind> = Vec::with_capacity(args.len());
        for (k, r) in refs.iter().enumerate() {
            let Some(r) = r else {
                binds.push(ParamBind::Own);
                continue;
            };
            // (A variable of the module the function names: the parameter is that variable.)
            let global = named.iter().copied().filter(|g| matches!(self.global_vals.get(g), Some(Val::Ptr(p)) if p.kind == PKind::Ref && p.ref_ == *r)).min();
            let earlier = refs[..k].iter().position(|e| e.as_ref() == Some(r));
            binds.push(match (global, earlier) {
                (Some(g), _) => ParamBind::Global(g),
                (None, Some(j)) => ParamBind::Same(j),
                (None, None) => ParamBind::Own,
            });
        }
        binds.iter().any(|b| *b != ParamBind::Own).then_some(binds)
    }

    /// The name of the copy of the function `f` for the parameters `binds`, which is emitted after the functions that call it.
    pub(crate) fn alias_variant(&mut self, f: u32, binds: Vec<ParamBind>) -> String {
        let key = (f, binds);
        if let Some(name) = self.alias_variants.get(&key) {
            return name.clone();
        }
        let name = format!("{}_a{}", self.fn_name(f), self.alias_variants.len());
        if let Some(func) = self.functions.get(&f).cloned() {
            self.alias_queue.push((func, key.1.clone(), name.clone()));
        }
        self.alias_variants.insert(key, name.clone());
        name
    }

    /// Emits the copies of functions that calls asked for (a copy asks for the ones it calls).
    pub(crate) fn emit_alias_variants(&mut self) -> R<()> {
        while let Some((func, binds, name)) = self.alias_queue.pop() {
            self.alias_variant_of = Some((name, binds));
            self.emit_function(&func, false)?;
        }
        Ok(())
    }
}
