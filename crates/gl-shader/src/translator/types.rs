//! Translator: type resolution, structures, array sizing. Ports `src/glsl/translator/types.ts`.
#![allow(dead_code)]

use std::rc::Rc;

use indexmap::IndexMap;

use crate::ast::{Declarator, Expr, ExprKind, ExternalDecl, MemberDecl, TypeSpec, VarDecl};
use crate::compat::{compat_struct_fields, compat_struct_type};
use crate::error::{CompileError, Result};
use crate::names::wgsl_field_name;
use crate::types::{
    contains_opaque, is_half_type, is_int64_kind, type_equals, type_name, GType, SamplerType, StructField, StructType, ImageType,
};

use super::base::Translator;
use super::globals::QualWhere;
use super::symbols::Sym;
use super::util::{builtin_type_or_null, image_format};

/// `/^[iu]?image/.test(name)`.
fn is_image_type_name(name: &str) -> bool {
    let rest = name.strip_prefix(['i', 'u']).unwrap_or(name);
    rest.starts_with("image") || name.starts_with("image")
}

impl Translator {
    /// Explicit sizes of array declarations, for unsized arrays redeclared with a size (GLSL 1.20 section 4.1.9).
    pub(crate) fn note_array_sizes(&mut self, d: &VarDecl) -> Result<()> {
        for decl in &d.declarators {
            let dims: Vec<&Option<Expr>> = decl.array_dims.iter().chain(d.ty.array_dims.iter()).collect();
            if dims.len() != 1 {
                continue;
            }
            let n = match dims[0] {
                Some(dim) => match &dim.kind {
                    ExprKind::IntLit { value, .. } => *value,
                    _ => 0,
                },
                None => match decl.init.as_ref().map(|i| &i.kind) {
                    Some(ExprKind::Call { args, .. }) => args.len() as i64,
                    _ => 0,
                },
            };
            if n > 0 {
                let prev = self.redecl_sizes.get(&decl.name).copied().unwrap_or(0);
                self.redecl_sizes.insert(decl.name.clone(), n.max(prev));
            }
        }
        Ok(())
    }

    /// Size of an unsized array declaration without initializer: its later explicit size, else its largest constant index + 1.
    pub(crate) fn unsized_array_size(&self, name: &str) -> Option<i64> {
        let a = self.implicit_sizes.get(name).copied();
        let b = self.redecl_sizes.get(name).copied();
        if let Some(b) = b {
            if a.is_none_or(|a| b >= a) {
                return Some(b);
            }
        }
        a
    }

    /// `float a[]; ... float a[3];`: an unsized array redeclared with a size in the same scope (GLSL 1.20 section
    /// 4.1.9) is the same variable, sized now. Returns true when `decl` is such a redeclaration (handled here).
    pub(crate) fn resize_redeclaration(&mut self, decl: &Declarator, t: &GType, init: Option<&Expr>, out: &mut Vec<String>) -> Result<bool> {
        let scope_id = self.scopes[self.scopes.len() - 1].id;
        let ex = self.scopes[self.scopes.len() - 1].syms.get(&decl.name).cloned();
        let Some(Sym::Var(ex)) = ex else { return Ok(false) };
        let (ex_ty, ex_code) = {
            let e = ex.borrow();
            (e.ty.clone(), e.code.clone())
        };
        if self.resizable.get(&decl.name).copied() != Some(scope_id) {
            return Ok(false);
        }
        let (GType::Array(t_of, t_n), GType::Array(ex_of, ex_n)) = (t, &ex_ty) else { return Ok(false) };
        if !type_equals(t_of, ex_of) {
            return Ok(false);
        }
        let (t_n, ex_n) = (*t_n, *ex_n);
        // Unsized again (the declaration of another shader object of the stage, linked into one unit): the
        // same variable, still implicitly sized by the largest index any of them uses.
        if t_n < 0 && init.is_none() {
            return Ok(true);
        }
        if t_n < self.implicit_sizes.get(&decl.name).copied().unwrap_or(0) {
            return self.fail(decl.line, format!("'{}' is redeclared smaller than an index already used", decl.name));
        }
        if t_n != ex_n {
            return self.fail(decl.line, format!("'{}': unsupported resizing redeclaration", decl.name));
        }
        self.implicit_arrays.shift_remove(&decl.name);
        self.resizable.shift_remove(&decl.name);
        if let Some(init) = init {
            let mut pre: Vec<String> = Vec::new();
            let v = self.initializer(init, t, &mut pre)?;
            out.extend(pre);
            out.push(format!("{ex_code} = {};", v.code));
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------------
    // Types

    /// Resolve a syntactic type plus declarator array dimensions. TS defaults: `dims = []`, `init = undefined`.
    pub(crate) fn resolve_type(&mut self, spec: &TypeSpec, dims: &[Option<Expr>], init: Option<&Expr>) -> Result<GType> {
        let base: GType;
        if let Some(sd) = &spec.struct_def {
            for m in &sd.members {
                self.check_aux_qualifiers(&m.quals, QualWhere::Struct, None, spec.line)?;
                // ARB_bindless_texture: image members take memory qualifiers and a format; without either they must be
                // writeonly (no format to read with).
                let bindless_image = self.bindless_mode() && is_image_type_name(&m.ty.name);
                if bindless_image {
                    if m.quals.layout.iter().any(|l| image_format(&l.name).is_none()) {
                        return self.fail(spec.line, format!("layout({}) cannot qualify a structure member", m.quals.layout[0].name));
                    }
                    if m.quals.layout.is_empty() && !m.quals.memory.contains("writeonly") {
                        return self.fail(spec.line, "image members need a format layout qualifier or writeonly");
                    }
                    if let Some(fmt) = m.quals.layout.iter().find(|l| image_format(&l.name).is_some()) {
                        let f = image_format(&fmt.name).unwrap_or_default();
                        let ok = if m.ty.name.starts_with("iimage") {
                            f.ends_with("sint")
                        } else if m.ty.name.starts_with("uimage") {
                            f.ends_with("uint")
                        } else {
                            f.ends_with("float") || f.ends_with("norm")
                        };
                        if !ok {
                            return self.fail(spec.line, format!("layout({}) does not match the image type '{}'", fmt.name, m.ty.name));
                        }
                    }
                } else if !m.quals.layout.is_empty() {
                    return self.fail(spec.line, format!("layout({}) cannot qualify a structure member", m.quals.layout[0].name));
                }
                // GLSL 4.60 section 4.1.8: struct members take precision qualifiers only.
                let bad: Option<String> = if let Some(s) = m.quals.storage {
                    Some(s.as_str().to_string())
                } else if m.quals.invariant {
                    Some("invariant".to_string())
                } else if m.quals.precise {
                    Some("precise".to_string())
                } else if let Some(i) = m.quals.interpolation {
                    Some(i.as_str().to_string())
                } else if bindless_image {
                    None
                } else {
                    m.quals.memory.iter().next().cloned()
                };
                if let Some(bad) = bad {
                    if !bad.is_empty() {
                        return self.fail(spec.line, format!("'{bad}' cannot qualify a structure member"));
                    }
                }
            }
            base = GType::Struct(self.declare_struct(&sd.name, &sd.members, spec.line)?);
        } else {
            // ESSL 1.00: a structure may be named like a type of later versions (uint, mat2x2, ...: identifiers there).
            let bt = if self.es_version == 100 && self.lookup_struct_declaring(&spec.name)?.is_some() {
                None
            } else {
                builtin_type_or_null(&spec.name)
            };
            if let Some(GType::Matrix(m)) = &bt {
                if m.c != m.r && self.es_version == 0 && self.version < 120 {
                    return self.fail(spec.line, format!("'{}' requires GLSL 1.20", spec.name));
                }
            }
            if matches!(bt, Some(GType::Sampler(_)))
                && spec.name.contains("Rect")
                && self.es_version == 0
                && self.version < 140
                && self.glsl_extensions.get("GL_ARB_texture_rectangle").map(|s| s.as_str()) == Some("disable")
            {
                return self.fail(spec.line, format!("'{}' requires GLSL 1.40 or GL_ARB_texture_rectangle", spec.name));
            }
            if let Some(GType::Scalar(s) | GType::Vector(s, _)) = &bt {
                if is_int64_kind(Some(*s)) {
                    self.require_int64(spec.line)?;
                }
            }
            if bt.as_ref().is_some_and(is_half_type) {
                self.require_half(spec.line)?;
            }
            if let Some(bt) = bt {
                // ARB_bindless_texture: samplers and images are values (handles); bound uniforms convert back (uniformVar).
                base = match bt {
                    GType::Sampler(s) if self.bindless_mode() => GType::Sampler(SamplerType { bh: true, ..s }),
                    GType::Image(i) if self.bindless_mode() => GType::Image(ImageType { bh: true, ..i }),
                    other => other,
                };
            } else {
                match self.lookup_struct_declaring(&spec.name)? {
                    Some(st) => base = GType::Struct(st),
                    None => return self.fail(spec.line, format!("'{}': undeclared type", spec.name)),
                }
            }
        }
        // GLSL: `float[2] a[3]` is an array of 3 arrays of 2 floats; declarator dims are outermost.
        let all_dims: Vec<&Option<Expr>> = dims.iter().chain(spec.array_dims.iter()).collect();
        // (ARB_geometry_shader4: two-dimensional geometry shader input arrays, and their copies.)
        if all_dims.len() > 1
            && self.version < 430
            && self.version != 310
            && self.version != 320
            && !self.extension_enabled("GL_ARB_arrays_of_arrays")
            && !self.geometry_shader4()
        {
            return self.fail(spec.line, "arrays of arrays require GLSL 4.30 (or ESSL 3.10)");
        }
        let mut t = base;
        for i in (0..all_dims.len()).rev() {
            let mut n: i64;
            match all_dims[i] {
                None => {
                    n = -1;
                    // Only the outermost dimension can be implicitly sized without an initializer (GLSL 4.60 section 4.1.9).
                    if i > 0 && init.is_none() {
                        return self.fail(spec.line, "only the outermost array dimension can be unsized");
                    }
                    if i == 0 {
                        if let Some(init) = init {
                            if let Some(len) = self.init_length(init)? {
                                n = len;
                            }
                        }
                    }
                }
                Some(d) => {
                    n = self.const_int(d, "array size")?;
                    if n <= 0 {
                        return self.fail(d.line, "array size must be a positive integer");
                    }
                }
            }
            t = GType::Array(Rc::new(t), n);
        }
        Ok(t)
    }

    pub(crate) fn init_length(&mut self, init: &Expr) -> Result<Option<i64>> {
        match &init.kind {
            ExprKind::InitList(els) => return Ok(Some(els.len() as i64)),
            ExprKind::Call { ctor: Some(ctor), args, .. } if !ctor.array_dims.is_empty() => return Ok(Some(args.len() as i64)),
            // Peek at the type of a variable initializer.
            ExprKind::Ident(name) => {
                if let Some(Sym::Var(s)) = self.lookup(name) {
                    if let GType::Array(_, n) = &s.borrow().ty {
                        return Ok(Some(*n));
                    }
                }
            }
            // An element of an array of arrays (`float a[] = in2d[i];`, ARB_geometry_shader4 inputs).
            ExprKind::Index { base, .. } => {
                if let ExprKind::Ident(name) = &base.kind {
                    if let Some(Sym::Var(s)) = self.lookup(name) {
                        if let GType::Array(of, _) = &s.borrow().ty {
                            if let GType::Array(_, n) = &**of {
                                return Ok(Some(*n));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(None)
    }

    /// The structure type of that name visible in the current scopes (honouring inner-scope aliases). Note: the TS also
    /// declares the compatibility built-in structures here (`lookup_struct_declaring`, used by the callers in this file:
    /// declaring needs `&mut self`).
    pub(crate) fn lookup_struct(&self, name: &str) -> Option<Rc<StructType>> {
        // Structures redeclared in an inner scope hide the outer ones (GLSL 4.60 section 4.2.2).
        for s in self.scopes.iter().rev() {
            if let Some(alias) = self.struct_aliases.get(&s.id).and_then(|m| m.get(name)) {
                if !alias.is_empty() {
                    return self.structs.get(alias).cloned();
                }
            }
        }
        self.structs.get(name).cloned()
    }

    /// `lookupStruct` of the TS: `lookup_struct` after declaring the compatibility built-in structure `name` on first use.
    fn lookup_struct_declaring(&mut self, name: &str) -> Result<Option<Rc<StructType>>> {
        for s in self.scopes.iter().rev() {
            if let Some(alias) = self.struct_aliases.get(&s.id).and_then(|m| m.get(name)) {
                if !alias.is_empty() {
                    return Ok(self.structs.get(alias).cloned());
                }
            }
        }
        if self.compat && !self.structs.contains_key(name) && compat_struct_fields(name).is_some() {
            if let Some(t) = compat_struct_type(name) {
                self.ensure_compat_structs(&t)?;
            }
        }
        Ok(self.structs.get(name).cloned())
    }

    pub(crate) fn declare_struct(&mut self, name: &str, members: &[MemberDecl], line: i64) -> Result<Rc<StructType>> {
        if name.starts_with("gl_") {
            return self.fail(line, format!("'{name}': identifiers starting with 'gl_' are reserved"));
        }
        if self.block_names.contains(name) {
            return self.fail(line, format!("'{name}' is already used as a block name"));
        }
        // A structure name conflicts with a function or variable of the same scope (GLSL 1.10 section 4.1.8).
        let scope_id = self.scopes[self.scopes.len() - 1].id;
        // (ESSL: a structure may share its name with a variable of an enclosing scope's redeclaration, not with a function.)
        if let Some(ex) = self.scopes[self.scopes.len() - 1].syms.get(name) {
            if self.es_version == 0 || ex.kind() == "func" {
                return self.fail(line, format!("'{name}': structure name is already declared in this scope"));
            }
        }
        if self.separate_function_names() && self.scopes.len() == 1 && self.function_names.contains_key(name) {
            return self.fail(line, format!("'{name}': structure name is already a function name"));
        }
        let key = (scope_id, name.to_string());
        let prev_members = self.structs_by_scope.get(&scope_id).and_then(|m| m.get(name)).is_some();
        let ids = (members.as_ptr() as usize, members.len());
        let same_members = self.struct_decl_ids.get(&key) == Some(&ids);
        if prev_members && !same_members && !name.starts_with("_anon_struct") && self.unit_index == 0 {
            return self.fail(line, format!("'{name}': struct redefinition"));
        }
        // The same anonymous struct declaration resolved again (e.g. a block member type): one definition.
        if prev_members && same_members {
            if let Some(s) = self.structs.get(name) {
                return Ok(s.clone());
            }
        }
        self.structs_by_scope.entry(scope_id).or_default().insert(name.to_string(), members.to_vec());
        self.struct_decl_ids.insert(key, ids);
        if self.structs.contains_key(name) && !name.starts_with("_anon_struct") {
            // Re-declaration in an inner scope with the same name: give it a unique WGSL name.
            let existing = self.structs.get(name).cloned().ok_or_else(|| CompileError::internal("struct vanished"))?;
            let t = self.build_struct(name, members, line)?;
            let field_key = |s: &StructType| -> Vec<String> { s.fields.iter().map(|f| format!("{} {}", f.name, type_name(&f.ty))).collect() };
            if type_equals(&GType::Struct(existing.clone()), &GType::Struct(t.clone())) && field_key(&existing) == field_key(&t) {
                return Ok(existing);
            }
            if self.scopes.len() == 1 {
                return self.fail(line, format!("'{name}': struct redefinition"));
            }
            // A different structure of the same name in an inner scope: a distinct type hiding the outer one.
            self.struct_alias_count += 1;
            let internal = format!("{name}_w{}", self.struct_alias_count);
            let ti = self.build_struct(&internal, members, line)?;
            self.structs.insert(internal.clone(), ti.clone());
            let aliases: &mut IndexMap<String, String> = self.struct_aliases.entry(scope_id).or_default();
            aliases.insert(name.to_string(), internal.clone());
            let mut ls: Vec<String> = Vec::new();
            for f in ti.fields.iter().filter(|f| !contains_opaque(&f.ty)) {
                ls.push(format!("  {}: {},", wgsl_field_name(&f.name), self.wgsl_type(&f.ty)?));
            }
            if ls.is_empty() {
                ls.push("  _w_empty: u32,".to_string());
            }
            let wn = self.struct_wgsl_name(&internal);
            self.struct_defs.push(format!("struct {wn} {{\n{}\n}}", ls.join("\n")));
            return Ok(ti);
        }
        let t = self.build_struct(name, members, line)?;
        self.structs.insert(name.to_string(), t.clone());
        let mut lines: Vec<String> = Vec::new();
        for f in t.fields.iter().filter(|f| !contains_opaque(&f.ty)) {
            lines.push(format!("  {}: {},", wgsl_field_name(&f.name), self.wgsl_type(&f.ty)?));
        }
        if lines.is_empty() {
            lines.push("  _w_empty: u32,".to_string());
        }
        let wn = self.struct_wgsl_name(name);
        self.struct_defs.push(format!("struct {wn} {{\n{}\n}}", lines.join("\n")));
        Ok(t)
    }

    pub(crate) fn build_struct(&mut self, name: &str, members: &[MemberDecl], line: i64) -> Result<Rc<StructType>> {
        let mut fields: Vec<StructField> = Vec::new();
        for m in members {
            for d in &m.declarators {
                let t = self.resolve_type(&m.ty, &d.array_dims, None)?;
                if let GType::Array(_, n) = &t {
                    if *n < 0 {
                        return self.fail(d.line, format!("unsized array in struct '{name}'"));
                    }
                }
                if fields.iter().any(|f| f.name == d.name) {
                    return self.fail(d.line, format!("'{}': duplicate field name", d.name));
                }
                let precision = if self.es_version != 0 {
                    let explicit = m.quals.precision.clone().or_else(|| m.ty.precision.clone());
                    self.precision_of(explicit.as_deref(), &t)
                } else {
                    None
                };
                fields.push(StructField { name: d.name.clone(), ty: t, precision });
            }
        }
        if fields.is_empty() {
            return self.fail(line, format!("struct '{name}' has no members"));
        }
        Ok(Rc::new(StructType { name: name.to_string(), fields }))
    }

    // ---------------------------------------------------------------------------
    // Constant folding

    /// Constant integer expression (`what` names the construct for the error message).
    pub(crate) fn const_int(&mut self, e: &Expr, what: &str) -> Result<i64> {
        let ev = self.expr(e, &mut Vec::new(), false)?;
        let c = ev.const_val;
        match c {
            Some(c)
                if matches!(c.ty, GType::Scalar(crate::types::ScalarKind::Int | crate::types::ScalarKind::Uint)) =>
            {
                Ok(crate::consteval::num(c.v.first()) as i64)
            }
            _ => self.fail(e.line, format!("{what} must be a constant integer expression")),
        }
    }

    // ---------------------------------------------------------------------------
    // External declarations

    /// One external declaration of the translation unit (dispatch to the per-kind methods).
    pub(crate) fn external_decl(&mut self, d: &ExternalDecl) -> Result<()> {
        self.declaring_block = String::new();
        match d {
            ExternalDecl::Precision(p) => self.precision_decl(p),
            ExternalDecl::Qualifier(q) => self.qualifier_decl(&q.quals, &q.names, q.line),
            ExternalDecl::Function(f) => self.function_decl(f),
            ExternalDecl::Block(b) => self.block_decl(b),
            ExternalDecl::Var(v) => self.global_var_decl(v),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_image_type_name;

    #[test]
    fn image_type_names() {
        for n in ["image2D", "iimage2D", "uimageBuffer"] {
            assert!(is_image_type_name(n), "{n}");
        }
        for n in ["sampler2D", "vec4", "iimag", "uuimage2D", "float"] {
            assert!(!is_image_type_name(n), "{n}");
        }
    }
}
