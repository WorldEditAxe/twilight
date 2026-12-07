//! Translator: compatibility-profile built-ins (second half of `src/glsl/translator/builtin-vars.ts`; the built-in
//! variables themselves are in `builtin_vars.rs`).
#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Expr, ExprKind};
use crate::compat::{
    compat_attribute_slot, compat_constant, compat_uniform as compat_uniform_type, compat_vertex_output, is_legacy_color_varying,
    HDR_FLAG_CLAMP_VERTEX_COLOR, HDR_FLAG_TWO_SIDE,
};
use crate::error::{CompileError, Result};
use crate::layout::Layout;
use crate::names::wgsl_field_name;
use crate::types::{vec, GType, ScalarKind, FLOAT};

use super::base::Translator;
use super::stage_types::{
    DefaultUniformDecl, InterfaceVar, InterfaceVarRef, InterpolationKind, ShaderStage,
};
use super::symbols::{
    legacy_per_vertex, Dir, PtrKey, Storage, Sym, VarSym, VarSymRef, EV,
};

static RE_SUBGROUP_ARB: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^gl_SubGroup(Invocation|Size|EqMask|GeMask|GtMask|LeMask|LtMask)ARB$").unwrap());
static RE_SUBGROUP_KHR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^gl_(Subgroup(Size|InvocationID|EqMask|GeMask|GtMask|LeMask|LtMask)|NumSubgroups|SubgroupID)$").unwrap());

const CLIP_INIT: &str = "array<f32, 8>(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)";

fn v4() -> GType {
    vec(ScalarKind::Float, 4)
}

fn arr(of: GType, n: i64) -> GType {
    GType::array(of, n)
}

impl Translator {
    // -- compatibility profile built-ins -----------------------------------------------

    /// Declare the WGSL structs of the compatibility built-in uniform types used by `t`.
    pub(crate) fn ensure_compat_structs(&mut self, t: &GType) -> Result<()> {
        let mut t = t;
        while let GType::Array(of, _) = t {
            t = of;
        }
        let GType::Struct(st) = t else { return Ok(()) };
        if self.structs.contains_key(&st.name) {
            return Ok(());
        }
        self.structs.insert(st.name.clone(), st.clone());
        let mut fl: Vec<String> = Vec::new();
        for f in &st.fields {
            fl.push(format!("  {}: {},", wgsl_field_name(&f.name), self.wgsl_type(&f.ty)?));
        }
        let wn = self.struct_wgsl_name(&st.name);
        self.struct_defs.push(format!("struct {wn} {{\n{}\n}}", fl.join("\n")));
        Ok(())
    }

    /// Declare a compatibility built-in uniform (see compat.rs) in the default uniform block. TS default `hidden = false`.
    pub(crate) fn compat_uniform(&mut self, name: &str, hidden: bool) -> Result<VarSymRef> {
        if let Some(Sym::Var(existing)) = self.scopes[0].syms.get(name).cloned() {
            if !hidden {
                self.hidden_uniforms.shift_remove(name);
            }
            return Ok(existing);
        }
        let t = compat_uniform_type(name).ok_or_else(|| CompileError::internal(format!("COMPAT_UNIFORMS[{name}] is not a function")))?;
        self.ensure_compat_structs(&t)?;
        let member = self.names.borrow_mut().ident(name);
        let mut sym = VarSym::new(name, t.clone(), Storage::Uniform, format!("_u.{member}"));
        sym.readonly = true;
        sym.rep = Some(self.layout.rep(&t, Layout::Std140, true)?);
        let decl = Rc::new(RefCell::new(DefaultUniformDecl {
            name: name.to_string(),
            ty: t,
            member,
            location: None,
            binding: None,
            builtin: true,
            hidden: false,
            precision: None,
            storage_type: None,
            use_: None,
            init: None,
        }));
        self.default_uniforms.push(decl.clone());
        let sym = sym.into_ref();
        // Element use of arrays (gl_LightSource[0], ...): only the used elements are active uniforms.
        self.uniform_decls.insert(PtrKey(sym.clone()), decl);
        if hidden {
            self.hidden_uniforms.insert(name.to_string());
        }
        self.scopes[0].syms.insert(name.to_string(), Sym::Var(sym.clone()));
        self.uses_default_block = true;
        Ok(sym)
    }

    /// GLSL 1.50 compatibility §7.1: the legacy varyings of gl_in[] (geometry, tessellation) and gl_out[]
    /// (tessellation control) vertices, matched by name with the neighbouring stages' legacy varyings (zero when
    /// the producer does not write them).
    pub(crate) fn legacy_per_vertex_interface(&mut self, dir: Dir, arr_name: &str) -> Result<()> {
        for (f, t) in legacy_per_vertex() {
            if f == "gl_TexCoord" {
                for i in 0..8 {
                    self.legacy_io_add(dir, &format!("gl_TexCoord[{i}]"), &format!("{arr_name}[$k].gl_TexCoord[{i}]"), v4());
                }
            } else {
                self.legacy_io_add(dir, f, &format!("{arr_name}[$k].{f}"), t);
            }
        }
        Ok(())
    }

    /// A legacy varying: vertex output or fragment input matched by name.
    pub(crate) fn legacy_varying(&mut self, dir: Dir, name: &str, t: &GType, code: &str, redecl: &str, color: bool) -> Result<InterfaceVarRef> {
        let q = self.legacy_redecl.get(redecl).map(|r| r.q.clone());
        let mut iv = InterfaceVar::new(name, t.clone(), None, code, InterpolationKind::Perspective);
        iv.legacy = true;
        iv.legacy_color = color;
        if let Some(q) = &q {
            let info = self.interpolation_of(q, t)?;
            iv.interpolation = info.interpolation;
            iv.sampling = info.sampling;
            iv.aux_qual = info.aux_qual;
        }
        iv.interpolation_explicit = q.as_ref().is_some_and(|q| q.interpolation.is_some());
        iv.legacy_qualifier = Some(q.as_ref().and_then(|q| q.interpolation).map_or("default", |i| i.as_str()).to_string());
        if q.as_ref().and_then(|q| q.interpolation) == Some(crate::ast::Interpolation::Smooth) {
            iv.interpolation_explicit = true;
        }
        let r = iv.into_ref();
        if dir == Dir::In {
            self.inputs.push(r.clone());
        } else {
            self.outputs.push(r.clone());
        }
        Ok(r)
    }

    /// `private_var` of compatBuiltin: a module-scope private variable standing for the built-in.
    fn compat_private_var(&mut self, name: &str, t: &GType, storage: Storage, readonly: bool, iface: Option<InterfaceVarRef>) -> Result<String> {
        let code = self.names.borrow_mut().ident(name);
        let wt = self.wgsl_type(t)?;
        self.globals.push(format!("var<private> {code}: {wt};"));
        let mut sym = VarSym::new(name, t.clone(), storage, code.clone());
        sym.readonly = readonly;
        sym.iface = iface;
        self.scopes[0].syms.insert(name.to_string(), Sym::Var(sym.into_ref()));
        Ok(code)
    }

    /// Compatibility built-in variables (GLSL 1.20 §7): declared on first use.
    pub(crate) fn compat_builtin(&mut self, name: &str, line: i64) -> Result<Option<EV>> {
        let st = self.stage;
        // The identifier being resolved (so that an index on it records the element use of the uniform).
        let ident_expr = |s: &Translator| -> Expr {
            match &s.builtin_ident {
                Some(e) if matches!(&e.kind, ExprKind::Ident(n) if n == name) => e.clone(),
                _ => Expr::new(line, ExprKind::Ident(name.to_string())),
            }
        };
        if compat_uniform_type(name).is_some() {
            self.compat_uniform(name, false)?;
            let e = ident_expr(self);
            return self.ident(&e).map(Some);
        }
        if st == ShaderStage::Vertex || st == ShaderStage::Geometry || st == ShaderStage::TessEvaluation {
            let a = if st == ShaderStage::Vertex { compat_attribute_slot(name) } else { None };
            if let Some((aty, slot)) = a {
                let code = self.names.borrow_mut().ident(name);
                let mut iv = InterfaceVar::new(name, aty.clone(), None, code.clone(), InterpolationKind::Perspective);
                iv.builtin_slot = Some(slot as i64);
                let iv = iv.into_ref();
                self.inputs.push(iv.clone());
                let wt = self.wgsl_type(&aty)?;
                self.globals.push(format!("var<private> {code}: {wt};"));
                let mut sym = VarSym::new(name, aty, Storage::Input, code);
                sym.readonly = true;
                sym.iface = Some(iv);
                self.scopes[0].syms.insert(name.to_string(), Sym::Var(sym.into_ref()));
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
            if let Some(ot) = compat_vertex_output(name) {
                let code = self.names.borrow_mut().ident(name);
                let iv = self.legacy_varying(Dir::Out, name, &ot, &code, name, is_legacy_color_varying(name))?;
                let wt = self.wgsl_type(&ot)?;
                self.globals.push(format!("var<private> {code}: {wt};"));
                let mut sym = VarSym::new(name, ot, Storage::Output, code);
                sym.iface = Some(iv);
                self.scopes[0].syms.insert(name.to_string(), Sym::Var(sym.into_ref()));
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
            if name == "gl_TexCoord" {
                let t = self.tex_coord_type_checked()?;
                let code = self.compat_private_var(name, &t, Storage::Builtin, false, None)?;
                let n = if let GType::Array(_, n) = &t { *n } else { 0 };
                for i in 0..n {
                    self.legacy_varying(Dir::Out, &format!("gl_TexCoord[{i}]"), &v4(), &format!("{code}[{i}]"), "gl_TexCoord", false)?;
                }
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
            if name == "gl_ClipVertex" {
                let code = self.compat_private_var(name, &v4(), Storage::Builtin, false, None)?;
                // Also a legacy varying of the vertex shader: a geometry shader reads it as gl_in[i].gl_ClipVertex.
                if st != ShaderStage::Geometry {
                    self.legacy_varying(Dir::Out, name, &v4(), &code, name, false)?;
                }
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
        } else if st == ShaderStage::Fragment {
            if name == "gl_TexCoord" {
                let t = self.tex_coord_type_checked()?;
                self.compat_private_var(name, &t, Storage::Builtin, true, None)?;
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
            if name == "gl_FogFragCoord" {
                let code = self.names.borrow_mut().ident(name);
                let iv = self.legacy_varying(Dir::In, name, &FLOAT, &code, name, false)?;
                iv.borrow_mut().referenced = true;
                self.compat_private_var(name, &FLOAT, Storage::Input, true, Some(iv))?;
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
            if name == "gl_Color" || name == "gl_SecondaryColor" {
                // gl_Color is gl_FrontColor, or gl_BackColor for back faces with two-sided color selection
                // (GL_VERTEX_PROGRAM_TWO_SIDE, or two-sided lighting in fixed-function vertex processing).
                let t = v4();
                let front = if name == "gl_Color" { "gl_FrontColor" } else { "gl_FrontSecondaryColor" };
                let back = if name == "gl_Color" { "gl_BackColor" } else { "gl_BackSecondaryColor" };
                let fv = self.fresh("fc");
                let bv = self.fresh("bc");
                self.globals.push(format!("var<private> {fv}: vec4<f32>;"));
                self.globals.push(format!("var<private> {bv}: vec4<f32>;"));
                self.legacy_varying(Dir::In, front, &t, &fv, name, true)?.borrow_mut().referenced = true;
                self.legacy_varying(Dir::In, back, &t, &bv, name, true)?.borrow_mut().referenced = true;
                let code = self.compat_private_var(name, &t, Storage::Builtin, true, None)?;
                let ff = self.builtin_variable("gl_FrontFacing", line)?.map(|e| e.code).unwrap_or_default();
                self.uses_default_block = true;
                self.prologue.push(format!("{code} = select({fv}, {bv}, (_u._w_hdr.a.w & {HDR_FLAG_TWO_SIDE}i) != 0i && !{ff});"));
                let e = ident_expr(self);
                return self.ident(&e).map(Some);
            }
        }
        Ok(None)
    }

    /// `texCoordType` of the TS reports an error through `fail` when gl_TexCoord is declared larger than
    /// gl_MaxTextureCoords; this signature cannot, so the callers here use [`Self::tex_coord_type_checked`].
    pub(crate) fn tex_coord_type(&self) -> GType {
        let r = self.legacy_redecl.get("gl_TexCoord");
        let max = compat_constant("gl_MaxTextureCoords").unwrap_or(8);
        let mut n = match r.and_then(|r| r.t.as_ref()) {
            Some(GType::Array(_, n)) => *n,
            _ => max,
        };
        if n < 0 {
            n = max;
        }
        arr(v4(), n)
    }

    fn tex_coord_type_checked(&self) -> Result<GType> {
        let t = self.tex_coord_type();
        let max = compat_constant("gl_MaxTextureCoords").unwrap_or(8);
        if let GType::Array(_, n) = &t {
            if *n > max {
                return self.fail(0, format!("gl_TexCoord size {n} exceeds gl_MaxTextureCoords ({max})"));
            }
        }
        Ok(t)
    }

    /// Fragment gl_TexCoord inputs: one per element read (all of them when indexed dynamically).
    pub(crate) fn finish_compat_inputs(&mut self) -> Result<()> {
        if self.stage != ShaderStage::Fragment {
            return Ok(());
        }
        let Some(Sym::Var(sym)) = self.scopes[0].syms.get("gl_TexCoord").cloned() else { return Ok(()) };
        let (n, code) = {
            let s = sym.borrow();
            if s.storage != Storage::Builtin {
                return Ok(());
            }
            (if let GType::Array(_, n) = &s.ty { *n } else { 0 }, s.code.clone())
        };
        let reads: Vec<i64> = match &self.tex_coord_reads {
            Some(r) => {
                let mut v: Vec<i64> = r.iter().copied().filter(|i| *i >= 0 && *i < n).collect();
                v.sort();
                v
            }
            None => (0..n).collect(),
        };
        for i in reads {
            self.legacy_varying(Dir::In, &format!("gl_TexCoord[{i}]"), &v4(), &format!("{code}[{i}]"), "gl_TexCoord", false)?
                .borrow_mut()
                .referenced = true;
        }
        Ok(())
    }

    /// Vertex shader epilogue of the compatibility profile, run after main():
    ///  - user clip planes: gl_ClipDistance[i] = dot(gl_ClipVertex, gl_ClipPlane[i]) (gl_Position when
    ///    gl_ClipVertex is not written; GLSL 1.30 compatibility §7.1), unless the shader writes gl_ClipDistance;
    ///  - vertex color clamping (GL_CLAMP_VERTEX_COLOR) of the legacy color outputs.
    pub(crate) fn compat_epilogue(&mut self) -> Result<()> {
        if self.stage != ShaderStage::Vertex && self.stage != ShaderStage::Geometry && self.stage != ShaderStage::TessEvaluation {
            return Ok(());
        }
        // Geometry shaders: run at each EmitVertex() (the function called there, see emitsCompat).
        if self.stage == ShaderStage::Geometry && !self.compat_emit_used {
            return Ok(());
        }
        let mut epi: Vec<String> = Vec::new();
        if !self.builtin_outputs.contains("gl_ClipDistance") {
            let cv = self.scopes[0].syms.get("gl_ClipVertex").cloned();
            let pos: Option<String> = match cv {
                Some(Sym::Var(v)) => Some(v.borrow().code.clone()),
                _ => {
                    if self.builtin_outputs.contains("gl_Position") {
                        Some("gl_Position".to_string())
                    } else {
                        None
                    }
                }
            };
            if let Some(pos) = pos {
                let cd = self.builtin_variable("gl_ClipDistance", -1)?.map(|e| e.code).unwrap_or_default();
                let planes = self.compat_uniform("gl_ClipPlane", true)?.borrow().code.clone();
                epi.push(format!("for (var i = 0; i < 8; i++) {{ {cd}[i] = dot({pos}, {planes}[i]); }}"));
            }
        }
        let colors: Vec<String> = self.outputs.iter().filter(|o| o.borrow().legacy_color).map(|o| o.borrow().accessor.clone()).collect();
        if !colors.is_empty() {
            self.uses_default_block = true;
            epi.push(format!("if ((_u._w_hdr.a.w & {HDR_FLAG_CLAMP_VERTEX_COLOR}i) != 0i) {{"));
            for a in &colors {
                epi.push(format!("  {a} = clamp({a}, vec4<f32>(0.0f), vec4<f32>(1.0f));"));
            }
            epi.push("}".to_string());
        }
        let body = epi.iter().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n");
        if self.stage == ShaderStage::Geometry {
            self.functions.push(format!("fn _w_compat_emit() {{\n{body}\n}}"));
            return Ok(());
        }
        if epi.is_empty() {
            return Ok(());
        }
        let wrapper = self.fresh("compat_main");
        self.functions.push(format!("fn {wrapper}() {{\n  {}();\n{body}\n}}", self.main_fn));
        self.main_fn = wrapper;
        Ok(())
    }
}
