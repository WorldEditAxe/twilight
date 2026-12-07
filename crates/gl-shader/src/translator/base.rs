//! Translator diagnostics, scopes, hoisting and buffer access checks. Ports `src/glsl/translator/base.ts`
//! (the state itself is the `Translator` struct of `base_state.rs`, its records are in `base_types.rs`).
//!
//! The TS `Translator` is a chain of partial classes; here there is one `Translator` struct holding the state of the
//! whole chain, and one `impl Translator` block per TS file (this file: `base.ts`). `protected` / `private` are
//! `pub(crate)`.
//!
//! Conventions (see also `TRANSLATOR-API.md`):
//! * `fail(line, msg)` returns `Err(CompileError)`: write `return self.fail(line, "...")`.
//! * `pre` / `out` statement buffers are `&mut Vec<String>`.
//! * JS object identity of AST nodes (`Set<Expr>`, `x === e`) is `Expr::id`; `Set<VarDecl>` is keyed by address.
//! * `WeakMap`s keyed by a scope's `Map` are keyed by `Scope::id`.
//! * `names` is `Rc<RefCell<NameMapper>>` shared with `layout`: keep `borrow_mut()` short, never across `layout` calls.
#![allow(dead_code)] // helpers are used by the method bodies still to be ported
use indexmap::{IndexMap, IndexSet};

use crate::ast::{BlockDecl, Cond, Expr, ExternalDecl, MemberDecl, Qualifiers, Stmt, StmtKind, StorageQualifier, TypeSpec};
use crate::error::{CompileError, Result};
use crate::fp64lib::HelperSink;
use crate::types::{wgsl_type, GType};

use super::stage_types::builtin_constant_default;
use super::symbols::{Scope, Sym, EV};

pub use super::base_state::Translator;
pub use super::base_types::*;

impl Translator {
    /// Names `a` of atomic operands: atomic if `name` is a known atomic, or an integer vector root (`atomicVectorRoots`).
    pub(crate) fn atomic_target(&self, name: &str, t: &GType) -> bool {
        if self.atomic_names.contains(name) {
            return true;
        }
        let mut e = t;
        while let GType::Array(of, _) = e {
            e = of;
        }
        self.atomic_vector_roots.contains(name)
            && matches!(e, GType::Vector(s, _) if matches!(s, crate::types::ScalarKind::Int | crate::types::ScalarKind::Uint))
    }

    /// A written root starts with `prefix` (`member.field` of a block without instance name).
    pub(crate) fn written_root_prefix(&self, prefix: &str) -> bool {
        self.written_roots.iter().any(|r| r.starts_with(prefix))
    }

    /// GLSL 1.10 section 4.2.6: functions and variables have separate name spaces (piglit glsl2 redeclaration-02/09).
    pub(crate) fn separate_function_names(&self) -> bool {
        self.es_version == 0 && self.version < 120
    }

    /// ARB_bindless_texture: samplers / images are handle values (bh types).
    pub fn bindless_mode(&self) -> bool {
        self.extension_enabled("GL_ARB_bindless_texture")
    }

    /// Geometry shader output stream of a declaration: explicit layout(stream) of the given qualifiers, or the default.
    pub(crate) fn out_stream(&mut self, qs: &[Option<&Qualifiers>]) -> Result<i64> {
        for q in qs.iter().flatten() {
            if let Some(s) = self.layout_value(q, "stream")?.value() {
                if s < 0 || s >= self.builtin_limit("gl_MaxVertexStreams") {
                    return self.fail(0, format!("stream {s} out of range"));
                }
                return Ok(s);
            }
        }
        Ok(self.gs_out_stream)
    }

    /// Compiled for a compatibility profile context (whatever the version): textures may have stored border texels.
    pub fn compat_context(&self) -> bool {
        self.opts.compatibility
    }

    /// Half floats are emulated in f32 (the device has no 'shader-f16').
    pub fn half_emu(&self) -> bool {
        self.opts.features.shader_f16 == Some(false)
    }

    /// The shader uses the `precise` qualifier: NaN-preserving (IEEE) arithmetic where WGSL leaves it undefined.
    pub fn uses_precise(&self) -> bool {
        self.identifiers.contains("precise")
    }

    // ---------------------------------------------------------------------------
    // Diagnostics & helpers

    /// TS `fail(line, msg): never`: `return self.fail(line, msg)`.
    pub fn fail<T>(&self, line: i64, msg: impl Into<String>) -> Result<T> {
        Err(CompileError::new(line, msg))
    }

    pub fn warn(&mut self, line: i64, msg: &str) {
        self.warnings.push(format!("WARNING: 0:{line}: {msg}"));
    }

    /// `opts.constants?.[name] ?? BUILTIN_CONSTANTS[name]` (0 for a name in neither: the TS would give `undefined`).
    pub(crate) fn builtin_limit(&self, name: &str) -> i64 {
        if let Some(v) = self.opts.constants.as_ref().and_then(|c| c.get(name)) {
            return *v;
        }
        builtin_constant_default(name).unwrap_or(0)
    }

    /// gl_CullDistance: GLSL 4.50, GL_ARB_cull_distance, or the ES extensions.
    pub(crate) fn cull_distance_available(&self) -> bool {
        if self.es_version != 0 {
            return self.es_ext_enabled.contains("GL_ANGLE_clip_cull_distance") || self.es_ext_enabled.contains("GL_EXT_clip_cull_distance");
        }
        self.version >= 450 || self.cull_distance_ext
    }

    /// Redeclaration of gl_ClipDistance / gl_CullDistance with an explicit size (GLSL 4.60 §7.1).
    pub(crate) fn clip_cull_redeclare(&mut self, name: &str, t: &GType, line: i64, record: bool) -> Result<()> {
        let GType::Array(_, n) = t else { return Ok(()) };
        let n = *n;
        if n < 0 {
            return Ok(());
        }
        let limit_name = if name == "gl_ClipDistance" { "gl_MaxClipDistances" } else { "gl_MaxCullDistances" };
        let max = self.builtin_limit(limit_name);
        if n > max {
            return self.fail(line, format!("'{name}': array size {n} exceeds {limit_name} ({max})"));
        }
        if record {
            self.clip_cull_declared.insert(name.to_string(), n);
        }
        Ok(())
    }

    pub(crate) fn effective_distance_sizes(&self) -> IndexMap<String, i64> {
        let mut r = IndexMap::new();
        for name in ["gl_ClipDistance", "gl_CullDistance"] {
            let ds = self.distance_sizes.get(name).copied();
            let use_ = self.clip_cull_use.get(name);
            let n = self.clip_cull_declared.get(name).copied().or_else(|| match ds {
                Some(d) if d >= 0 => Some(d),
                _ => use_.map(|u| u.max + 1),
            });
            if let Some(n) = n {
                r.insert(name.to_string(), n);
            }
        }
        r
    }

    /// Implicit sizes and the combined limit of gl_ClipDistance and gl_CullDistance.
    pub(crate) fn check_clip_cull_sizes(&mut self) -> Result<()> {
        let mut total = 0i64;
        for name in ["gl_ClipDistance", "gl_CullDistance"] {
            let use_ = self.clip_cull_use.get(name).copied();
            let ds = self.distance_sizes.get(name).copied();
            let declared = self.clip_cull_declared.get(name).copied().or(match ds {
                Some(d) if d >= 0 => Some(d),
                _ => None,
            });
            if let Some(u) = use_ {
                if u.dyn_line >= 0 && declared.is_none() {
                    return self.fail(
                        u.dyn_line,
                        format!("'{name}': array must be redeclared with an explicit size before it is indexed with a non-constant expression"),
                    );
                }
            }
            total += declared.unwrap_or_else(|| use_.map_or(0, |u| u.max + 1));
        }
        let combined = self.builtin_limit("gl_MaxCombinedClipAndCullDistances");
        if total > combined {
            return self.fail(
                0,
                format!("the combined size of gl_ClipDistance and gl_CullDistance ({total}) exceeds gl_MaxCombinedClipAndCullDistances ({combined})"),
            );
        }
        Ok(())
    }

    /// Register a module-scope helper (function/struct) by name; returns `name`.
    pub fn helper(&mut self, name: &str, text: &str) -> String {
        if !self.helper_defs.contains_key(name) {
            self.helper_defs.insert(name.to_string(), text.to_string());
        }
        name.to_string()
    }

    /// A fresh identifier (TS default hint `'t'`: pass `"t"`).
    pub fn fresh(&mut self, hint: &str) -> String {
        self.names.borrow_mut().fresh(hint)
    }

    pub fn wgsl_type(&self, t: &GType) -> Result<String> {
        wgsl_type(t, &|n| self.struct_wgsl_name(n))
    }

    /// Whether another coherent storage block of the unit has a written member named `member` (see blockDecl).
    /// `self_` must be a reference into `self.unit` (the TS compares by identity).
    pub(crate) fn coherent_written_member(&self, member: &str, self_: &BlockDecl) -> bool {
        let Some(unit) = &self.unit else { return false };
        for d in &unit.decls {
            let ExternalDecl::Block(d) = d else { continue };
            if std::ptr::eq(d, self_) || d.quals.storage != Some(StorageQualifier::Buffer) {
                continue;
            }
            let Some(inst) = &d.instance_name else { continue };
            if !["coherent", "volatile"].iter().any(|x| d.quals.memory.contains(*x)) {
                continue;
            }
            if !d.members.iter().any(|m| m.declarators.iter().any(|x| x.name == member)) {
                continue;
            }
            if self.written_roots.contains(&format!("{inst}.{member}")) || self.written_roots.contains(inst.as_str()) {
                return true;
            }
        }
        false
    }

    /// Whether another coherent image uniform of the unit with this format is buffer-backed (read and written, or atomics).
    pub(crate) fn buffered_coherent_image_peer(&self, name: &str, fmt: &str) -> bool {
        let Some(unit) = &self.unit else { return false };
        for d in &unit.decls {
            let ExternalDecl::Var(d) = d else { continue };
            if d.quals.storage != Some(StorageQualifier::Uniform) || !d.ty.name.contains("image") {
                continue;
            }
            if !["coherent", "volatile"].iter().any(|x| d.quals.memory.contains(*x)) || !d.quals.layout.iter().any(|l| l.name == fmt) {
                continue;
            }
            for x in &d.declarators {
                if x.name == name {
                    continue;
                }
                if self.image_atomics.contains(&x.name) || (self.image_loads.contains(&x.name) && self.image_stores.contains(&x.name)) {
                    return true;
                }
            }
        }
        false
    }

    /// Names of every structure the translation unit defines (any scope): functions of those names get fresh WGSL names.
    pub(crate) fn struct_names_in_unit(&mut self) -> IndexSet<String> {
        if let Some(c) = &self.struct_name_cache {
            return c.clone();
        }
        let mut names = IndexSet::new();
        if let Some(unit) = &self.unit {
            for d in &unit.decls {
                match d {
                    ExternalDecl::Var(v) => collect_struct_names_type(&v.ty, &mut names),
                    ExternalDecl::Block(b) => {
                        for m in &b.members {
                            collect_struct_names_member(m, &mut names);
                        }
                    }
                    ExternalDecl::Function(f) => {
                        collect_struct_names_type(&f.return_type, &mut names);
                        for p in &f.params {
                            collect_struct_names_type(&p.ty, &mut names);
                        }
                        if let Some(b) = &f.body {
                            for s in &b.stmts {
                                collect_struct_names_stmt(s, &mut names);
                            }
                        }
                    }
                    ExternalDecl::Precision(p) => collect_struct_names_type(&p.ty, &mut names),
                    ExternalDecl::Qualifier(_) => {}
                }
            }
        }
        self.struct_name_cache = Some(names.clone());
        names
    }

    pub(crate) fn struct_wgsl_name(&self, n: &str) -> String {
        self.names.borrow_mut().ident(n)
    }

    /// Hoist a value into a `let` temporary unless trivially re-evaluable. `snapshot` (TS default false) copies even
    /// plain variables (whose value may change later).
    pub fn hoist(&mut self, ev: &EV, pre: &mut Vec<String>, snapshot: bool) -> Result<EV> {
        if ev.const_val.is_some() || (ev.simple && !snapshot) {
            return Ok(ev.clone());
        }
        let v = self.value(ev)?;
        let name = self.fresh("t");
        pre.push(format!("let {name} = {};", v.code));
        let mut r = EV::new(name, v.ty);
        r.simple = true;
        Ok(r)
    }

    /// Load a stored representation into a natural value.
    pub fn value(&mut self, ev: &EV) -> Result<EV> {
        if let Some(rep) = &ev.rep {
            if !matches!(rep, crate::layout::MemRep::Nat(_)) {
                let code = self.layout.load(&ev.code, rep)?;
                let mut r = EV::new(code, ev.ty.clone());
                r.effects = ev.effects;
                r.simple = false;
                return Ok(r);
            }
        }
        Ok(ev.clone())
    }

    // ---------------------------------------------------------------------------
    // Scopes

    pub(crate) fn push_scope(&mut self) {
        let id = self.next_scope_id;
        self.next_scope_id += 1;
        self.scopes.push(Scope { id, syms: IndexMap::new() });
    }

    pub(crate) fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    pub(crate) fn lookup(&self, name: &str) -> Option<Sym> {
        for s in self.scopes.iter().rev() {
            if let Some(sym) = s.syms.get(name) {
                return Some(sym.clone());
            }
        }
        None
    }

    pub(crate) fn declare(&mut self, name: &str, sym: Sym, line: i64) -> Result<()> {
        // GL_EXT_demote_to_helper_invocation makes `demote` a keyword.
        if name == "demote" && self.extension_enabled("GL_EXT_demote_to_helper_invocation") {
            return self.fail(line, "'demote' is a keyword");
        }
        let top = self.scopes.len() - 1;
        let scope_id = self.scopes[top].id;
        if let Some(existing) = self.scopes[top].syms.get(name) {
            if !(existing.kind() == "func" && sym.kind() == "func") {
                return self.fail(line, format!("'{name}': redefinition"));
            }
        }
        if self.es_version == 0
            && sym.kind() == "var"
            && self.structs_by_scope.get(&scope_id).is_some_and(|m| m.contains_key(name))
        {
            return self.fail(line, format!("'{name}': already declared as a structure in this scope"));
        }
        if name == "subroutine" && self.es_version == 0 && (self.version >= 400 || self.extension_enabled("GL_ARB_shader_subroutine")) {
            return self.fail(line, "'subroutine' is a keyword");
        }
        if self.scopes.len() == 1 && self.block_names.contains(name) && name != self.declaring_block {
            return self.fail(line, format!("'{name}' is already used as a block name"));
        }
        let is_var = sym.kind() == "var";
        self.scopes[top].syms.insert(name.to_string(), sym);
        if self.scopes.len() == 1 && is_var {
            self.global_owner.insert(name.to_string(), self.unit_index);
        }
        Ok(())
    }

    /// Reads of writeonly and writes of readonly buffer variables are errors (GLSL 4.60 section 4.10).
    pub(crate) fn check_buffer_access(&mut self, e: &Expr, access: Access) -> Result<()> {
        use crate::ast::ExprKind;
        if self.buffer_member_memory.is_empty() || self.in_length {
            return Ok(());
        }
        let mut key: Option<String> = None;
        match &e.kind {
            ExprKind::Ident(name) => {
                if let Some(Sym::Var(s)) = self.lookup(name) {
                    if s.borrow().storage == super::symbols::Storage::BlockMember {
                        key = Some(format!(".{name}"));
                    }
                }
            }
            ExprKind::Member { base, name } => {
                let mut b: &Expr = base;
                while let ExprKind::Index { base, .. } = &b.kind {
                    b = base;
                }
                if let ExprKind::Ident(bn) = &b.kind {
                    if let Some(Sym::Var(s)) = self.lookup(bn) {
                        if s.borrow().storage == super::symbols::Storage::Block {
                            key = Some(format!("{bn}.{name}"));
                        }
                    }
                }
            }
            _ => {}
        }
        let Some(key) = key else { return Ok(()) };
        let Some(m) = self.buffer_member_memory.get(&key) else { return Ok(()) };
        let shown = key.strip_prefix('.').unwrap_or(&key).to_string();
        if access == Access::Read && m.contains("writeonly") {
            return self.fail(e.line, format!("'{shown}' is writeonly"));
        }
        if access == Access::Write && m.contains("readonly") {
            return self.fail(e.line, format!("'{shown}' is readonly"));
        }
        Ok(())
    }
}

impl HelperSink for Translator {
    fn helper(&mut self, name: &str, text: &str) -> String {
        Translator::helper(self, name, text)
    }
}

// -- struct name collection (structNamesInUnit) ------------------------------------------------

fn collect_struct_names_type(t: &TypeSpec, names: &mut IndexSet<String>) {
    if let Some(sd) = &t.struct_def {
        names.insert(sd.name.clone());
        for m in &sd.members {
            collect_struct_names_member(m, names);
        }
    }
}

fn collect_struct_names_member(m: &MemberDecl, names: &mut IndexSet<String>) {
    collect_struct_names_type(&m.ty, names);
}

fn collect_struct_names_stmt(s: &Stmt, names: &mut IndexSet<String>) {
    match &s.kind {
        StmtKind::Block(b) => {
            for x in &b.stmts {
                collect_struct_names_stmt(x, names);
            }
        }
        StmtKind::Decl(d) => collect_struct_names_type(&d.ty, names),
        StmtKind::If { then, else_, .. } => {
            collect_struct_names_stmt(then, names);
            if let Some(e) = else_ {
                collect_struct_names_stmt(e, names);
            }
        }
        StmtKind::For { init, cond, body, .. } => {
            if let Some(i) = init {
                collect_struct_names_stmt(i, names);
            }
            if let Some(Cond::Decl(d)) = cond {
                collect_struct_names_type(&d.ty, names);
            }
            collect_struct_names_stmt(body, names);
        }
        StmtKind::While { cond, body } => {
            if let Cond::Decl(d) = cond {
                collect_struct_names_type(&d.ty, names);
            }
            collect_struct_names_stmt(body, names);
        }
        StmtKind::DoWhile { body, .. } => collect_struct_names_stmt(body, names),
        StmtKind::Switch { body, .. } => {
            for x in body {
                collect_struct_names_stmt(x, names);
            }
        }
        StmtKind::Empty { precision: Some(p) } => collect_struct_names_type(&p.ty, names),
        _ => {}
    }
}
