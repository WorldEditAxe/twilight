//! Translator: transform feedback, gl_PerVertex and clip / cull distance redeclarations, shared variables.
//! Ports `src/glsl/translator/per-vertex.ts`.
#![allow(dead_code)]

use indexmap::IndexSet;

use crate::ast::{BlockDecl, Declarator, Expr, ExprKind, Qualifiers, StorageQualifier, VarDecl};
use crate::consteval::num;
use crate::error::Result;
use crate::jsnum;
use crate::types::{contains64, is64_kind, type_equals, type_name, GType, ScalarKind};

use super::base::Translator;
use super::base_types::{BlockSig, LegacyRedecl, XfbRange};
use super::stage_types::ShaderStage;
use super::symbols::{Dir, Storage, Sym, EV, PER_VERTEX_MEMBERS};

impl Translator {
    /// Bytes a type occupies in a transform feedback buffer, and whether it contains doubles.
    pub(crate) fn xfb_size(&self, t: &GType) -> i64 {
        match t {
            GType::Scalar(s) => {
                if is64_kind(Some(*s)) {
                    8
                } else {
                    4
                }
            }
            GType::Vector(s, n) => *n as i64 * if is64_kind(Some(*s)) { 8 } else { 4 },
            GType::Matrix(m) => m.c as i64 * m.r as i64 * if m.d { 8 } else { 4 },
            GType::Array(of, n) => (*n).max(0) * self.xfb_size(of),
            GType::Struct(s) => s.fields.iter().map(|f| self.xfb_size(&f.ty)).sum(),
            _ => 0,
        }
    }

    pub(crate) fn xfb_buffer_of(&mut self, q: &Qualifiers, line: i64, inherited: Option<i64>) -> Result<i64> {
        let b = self.layout_value(q, "xfb_buffer")?.value();
        let max = self.builtin_constant("gl_MaxTransformFeedbackBuffers");
        if let Some(b) = b {
            if b >= max {
                return self.fail(line, format!("layout(xfb_buffer = {b}) exceeds gl_MaxTransformFeedbackBuffers ({max})"));
            }
        }
        Ok(b.or(inherited).unwrap_or(self.xfb_default_buffer))
    }

    pub(crate) fn xfb_stride(&mut self, buffer: i64, q: &Qualifiers, line: i64) -> Result<()> {
        let Some(st) = self.layout_value(q, "xfb_stride")?.value() else { return Ok(()) };
        let max_bytes = self.builtin_constant("gl_MaxTransformFeedbackInterleavedComponents") * 4;
        if st % 4 != 0 {
            return self.fail(line, "layout(xfb_stride) must be a multiple of 4");
        }
        if st > max_bytes {
            return self.fail(line, format!("layout(xfb_stride = {st}) exceeds the maximum transform feedback stride ({max_bytes})"));
        }
        if let Some(prev) = self.xfb_strides.get(&buffer) {
            if *prev != st {
                return self.fail(line, format!("conflicting xfb_stride for transform feedback buffer {buffer}"));
            }
        }
        self.xfb_strides.insert(buffer, st);
        Ok(())
    }

    /// Record a captured range [offset, offset + size) of a buffer: alignment, overlap and size checks.
    pub(crate) fn xfb_capture(&mut self, buffer: i64, offset: i64, t: &GType, name: &str, line: i64) -> Result<i64> {
        if let GType::Array(_, n) = t {
            if *n < 0 {
                return self.fail(line, format!("unsized array '{name}' cannot be captured with xfb_offset"));
            }
        }
        let dbl = contains64(t);
        if offset % if dbl { 8 } else { 4 } != 0 {
            return self.fail(line, format!("xfb_offset of '{name}' must be a multiple of {}", if dbl { 8 } else { 4 }));
        }
        let end = offset + self.xfb_size(t);
        let max_bytes = self.builtin_constant("gl_MaxTransformFeedbackInterleavedComponents") * 4;
        if end > max_bytes {
            return self.fail(line, format!("transform feedback capture of '{name}' exceeds the maximum stride ({max_bytes} bytes)"));
        }
        for r in &self.xfb_ranges {
            if r.buffer == buffer && offset < r.end && r.start < end {
                return self.fail(line, format!("transform feedback captures of '{}' and '{name}' overlap", r.name));
            }
        }
        self.xfb_ranges.push(XfbRange { buffer, start: offset, end, name: name.to_string(), line });
        Ok(end)
    }

    /// Captures must fit the declared strides (checked once all declarations are seen).
    pub(crate) fn check_xfb_strides(&mut self) -> Result<()> {
        for r in &self.xfb_ranges {
            if let Some(st) = self.xfb_strides.get(&r.buffer) {
                if r.end > *st {
                    return self.fail(
                        r.line,
                        format!("transform feedback capture of '{}' exceeds xfb_stride {st} of buffer {}", r.name, r.buffer),
                    );
                }
            }
        }
        Ok(())
    }

    /// `out gl_PerVertex { ... };` / `in gl_PerVertex { ... } gl_in[];` (GLSL 4.60 section 7.1.1).
    pub(crate) fn per_vertex_redeclaration(&mut self, d: &BlockDecl) -> Result<()> {
        let dir = match d.quals.storage {
            Some(StorageQualifier::In) => Dir::In,
            Some(StorageQualifier::Out) => Dir::Out,
            _ => return self.fail(d.line, "gl_PerVertex can only be redeclared as 'in' or 'out'"),
        };
        let st = self.stage;
        if st == ShaderStage::Fragment || st == ShaderStage::Compute || (st == ShaderStage::Vertex && dir == Dir::In) {
            return self.fail(d.line, format!("gl_PerVertex cannot be redeclared as '{}' in a {} shader", dir.as_str(), st.as_str()));
        }
        let arrayed = dir == Dir::In || st == ShaderStage::TessControl;
        let expect: Option<&str> = if dir == Dir::In {
            Some("gl_in")
        } else if st == ShaderStage::TessControl {
            Some("gl_out")
        } else {
            None
        };
        if arrayed {
            if d.instance_name.as_deref() != expect || d.instance_dims.len() != 1 {
                return self.fail(
                    d.line,
                    format!("the redeclared {} gl_PerVertex block must be '{}[]'", dir.as_str(), expect.unwrap_or("undefined")),
                );
            }
        } else if d.instance_name.as_deref().is_some_and(|n| !n.is_empty()) || !d.instance_dims.is_empty() {
            return self.fail(d.line, "the redeclared out gl_PerVertex block cannot have an instance name");
        }
        if self.per_vertex_redeclared.contains_key(&dir) {
            return self.fail(d.line, "gl_PerVertex is redeclared more than once");
        }
        let mut members: IndexSet<String> = IndexSet::new();
        for m in &d.members {
            for x in &m.declarators {
                // ARB_shader_viewport_layer_array / AMD_vertex_shader_layer / _viewport_index: gl_Layer and gl_ViewportIndex
                // are members of the output block of the vertex (and tessellation evaluation) stage.
                let layer_member = dir == Dir::Out
                    && (x.name == "gl_Layer" || x.name == "gl_ViewportIndex")
                    && (st == ShaderStage::Vertex || st == ShaderStage::TessEvaluation)
                    && (self.extension_enabled("GL_ARB_shader_viewport_layer_array")
                        || (st == ShaderStage::Vertex
                            && self.extension_enabled(if x.name == "gl_Layer" {
                                "GL_AMD_vertex_shader_layer"
                            } else {
                                "GL_AMD_vertex_shader_viewport_index"
                            })));
                if !PER_VERTEX_MEMBERS.contains(&x.name.as_str()) && !layer_member {
                    return self.fail(x.line, format!("'{}' is not a member of gl_PerVertex", x.name));
                }
                members.insert(x.name.clone());
                // A sized gl_TexCoord member sizes the gl_TexCoord outputs (like `out vec4 gl_TexCoord[N];`).
                if x.name == "gl_TexCoord" && dir == Dir::Out && self.compat {
                    let t = self.resolve_type(&m.ty, &x.array_dims, None)?;
                    self.legacy_redecl.insert("gl_TexCoord".to_string(), LegacyRedecl { q: d.quals.clone(), t: Some(t) });
                }
                let dim: Option<&Expr> =
                    x.array_dims.first().and_then(|e| e.as_ref()).or_else(|| m.ty.array_dims.first().and_then(|e| e.as_ref()));
                if x.name == "gl_ClipDistance" || x.name == "gl_CullDistance" {
                    let n = match dim {
                        Some(dim) => self.const_int(dim, "array size")?,
                        None => -1,
                    };
                    let limit = self.builtin_constant(if x.name == "gl_ClipDistance" { "gl_MaxClipDistances" } else { "gl_MaxCullDistances" });
                    if n > limit {
                        return self.fail(x.line, format!("{} is larger than the maximum", x.name));
                    }
                }
                if dir == Dir::Out && (x.name == "gl_ClipDistance" || x.name == "gl_CullDistance") {
                    let n = match dim {
                        Some(dim) => self.const_int(dim, "array size")?,
                        None => -1,
                    };
                    self.distance_sizes.insert(x.name.clone(), n);
                }
                if dir == Dir::In && x.name == "gl_ClipDistance" {
                    let n = match dim {
                        Some(dim) => self.const_int(dim, "array size")?,
                        None => -1,
                    };
                    self.in_clip_distance_size = Some(n);
                    if n > self.builtin_constant("gl_MaxClipDistances") {
                        return self.fail(x.line, "gl_ClipDistance is larger than gl_MaxClipDistances");
                    }
                }
            }
        }
        if dir == Dir::In && self.builtin_inputs.contains("gl_in") {
            return self.fail(d.line, "gl_PerVertex is redeclared after gl_in was used");
        }
        // Redeclaring after a member was used or redeclared individually is an error.
        for n in PER_VERTEX_MEMBERS {
            let used = if dir == Dir::Out { &self.builtin_outputs } else { &self.builtin_inputs };
            if (dir == Dir::Out && used.contains(*n)) || self.redeclared_builtins.contains(*n) {
                return self.fail(d.line, format!("gl_PerVertex is redeclared after '{n}' was used or redeclared"));
            }
        }
        self.per_vertex_redeclared.insert(dir, members);
        self.per_vertex_units.insert(dir, self.unit_index);
        Ok(())
    }

    /// `out float gl_ClipDistance[N];` (GLSL 1.30+, gl_CullDistance with 4.50 / ARB_cull_distance): a float array
    /// no larger than the implementation maximum; constant indices beyond the declared size are errors. `e` is an
    /// `Index` expression.
    pub(crate) fn check_distance_index(&mut self, e: &Expr, idx: &EV) -> Result<()> {
        let ExprKind::Index { base, .. } = &e.kind else { return Ok(()) };
        let ExprKind::Ident(name) = &base.kind else { return Ok(()) };
        // Without a sized redeclaration gl_ClipDistance / gl_CullDistance are implicitly sized: constant indices only.
        if (name == "gl_ClipDistance" || name == "gl_CullDistance")
            && idx.const_val.is_none()
            && self.es_version == 0
            && self.distance_sizes.get(name.as_str()).copied().unwrap_or(-1) < 0
            && !self.lookup_user(name)
        {
            return self.fail(e.line, format!("{name} must be redeclared with a size to be indexed with a non-constant expression"));
        }
        let Some(cv) = &idx.const_val else { return Ok(()) };
        let Some(n) = self.distance_sizes.get(name.as_str()).copied() else { return Ok(()) };
        let i = num(cv.v.first());
        if n >= 0 && i >= n as f64 {
            return self.fail(e.line, format!("{name} index {} out of range (redeclared size {n})", jsnum::fmt(i)));
        }
        Ok(())
    }

    pub(crate) fn distance_redeclaration(&mut self, d: &VarDecl, decl: &Declarator) -> Result<()> {
        let clip = decl.name == "gl_ClipDistance";
        if self.es_version == 0 {
            if clip && self.version < 130 {
                return self.fail(decl.line, "gl_ClipDistance requires GLSL 1.30");
            }
            if !clip && self.version < 450 && !self.extension_enabled("GL_ARB_cull_distance") {
                return self.fail(decl.line, "gl_CullDistance requires GLSL 4.50 or GL_ARB_cull_distance");
            }
        }
        let t = self.resolve_type(&d.ty, &decl.array_dims, None)?;
        let tn = match &t {
            GType::Array(of, n) if matches!(&**of, GType::Scalar(ScalarKind::Float)) => *n,
            _ => return self.fail(decl.line, format!("'{}' must be redeclared as an array of float", decl.name)),
        };
        let limit_name = if clip { "gl_MaxClipDistances" } else { "gl_MaxCullDistances" };
        let max = self.builtin_constant(limit_name);
        if tn > max {
            return self.fail(decl.line, format!("'{}' is larger than {limit_name}", decl.name));
        }
        if let Some(prev) = self.distance_sizes.get(&decl.name) {
            if *prev >= 0 && tn >= 0 && *prev != tn {
                return self.fail(decl.line, format!("'{}' redeclared with a different size", decl.name));
            }
        }
        self.distance_sizes.insert(decl.name.clone(), tn);
        Ok(())
    }

    /// gl_in[i].member accesses: only members of a redeclared input gl_PerVertex block; gl_ClipDistance has no
    /// size unless redeclared with one (no length(), constant indices only), and indices must be in range.
    pub(crate) fn check_gl_in_access(&mut self, e: &Expr) -> Result<()> {
        if matches!(self.stage, ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute) {
            return Ok(());
        }
        let gl_in_member = |s: &Translator, x: &Expr| -> Option<String> {
            if let ExprKind::Member { base, name } = &x.kind {
                if let ExprKind::Index { base: b2, .. } = &base.kind {
                    if matches!(&b2.kind, ExprKind::Ident(n) if n == "gl_in") && !s.lookup_user("gl_in") {
                        return Some(name.clone());
                    }
                }
            }
            None
        };
        if let ExprKind::Member { .. } = &e.kind {
            let m = gl_in_member(self, e);
            let pv = self.per_vertex_redeclared.get(&Dir::In);
            if let (Some(m), Some(pv)) = (&m, pv) {
                if !pv.contains(m.as_str()) {
                    return self.fail(e.line, format!("'{m}' is not a member of the redeclared gl_PerVertex input block"));
                }
                // GLSL 4.10 section 7.1: every shader object of the stage using gl_in redeclares it the same way (piglit
                // intrastage-pervertex-in-redeclaration-needed).
                if self.per_vertex_units.get(&Dir::In) != Some(&self.unit_index) {
                    return self.fail(
                        e.line,
                        "gl_in is used by a shader that does not redeclare the input gl_PerVertex block another shader of the stage redeclares",
                    );
                }
            }
            return Ok(());
        }
        let target: Option<&Expr> = match &e.kind {
            ExprKind::Index { base, .. } => Some(base),
            ExprKind::Length(operand) => Some(operand),
            _ => None,
        };
        let Some(target) = target else { return Ok(()) };
        if gl_in_member(self, target).as_deref() != Some("gl_ClipDistance") {
            return Ok(());
        }
        let size = self.in_clip_distance_size.unwrap_or(-1);
        if let ExprKind::Length(_) = &e.kind {
            if size < 0 {
                return self.fail(e.line, "gl_in[].gl_ClipDistance has no size; redeclare gl_PerVertex with an explicit size to use length()");
            }
            return Ok(());
        }
        let ExprKind::Index { index, .. } = &e.kind else { return Ok(()) };
        let idx = if let ExprKind::IntLit { value, .. } = &index.kind { Some(*value) } else { None };
        if idx.is_none() && size < 0 {
            return self.fail(e.line, "gl_in[].gl_ClipDistance must be indexed with a constant unless redeclared with an explicit size");
        }
        if let Some(idx) = idx {
            if size >= 0 && idx >= size {
                return self.fail(e.line, format!("gl_in[].gl_ClipDistance index {idx} out of range (size {size})"));
            }
            if idx >= self.builtin_constant("gl_MaxClipDistances") {
                return self.fail(e.line, format!("gl_ClipDistance index {idx} exceeds gl_MaxClipDistances"));
            }
        }
        Ok(())
    }

    /// `varying` declares an output: vertex shaders, and geometry shaders of the compatibility profile.
    pub(crate) fn varying_is_output(&self) -> bool {
        self.stage == ShaderStage::Vertex || (self.stage == ShaderStage::Geometry && self.compat)
    }

    /// A user-declared (non built-in) symbol.
    pub(crate) fn lookup_user(&self, name: &str) -> bool {
        match self.lookup(name) {
            Some(Sym::Var(v)) => v.borrow().storage != Storage::Builtin,
            _ => false,
        }
    }

    pub(crate) fn shared_global(&mut self, name: &str, t: &GType, storage: Storage, line: i64, implicit: bool) -> Result<bool> {
        if self.unit_index == 0 {
            return Ok(false);
        }
        let Some(ex) = self.scopes[0].syms.get(name).cloned() else { return Ok(false) };
        if self.global_owner.get(name) == Some(&self.unit_index) {
            return Ok(false);
        }
        let Sym::Var(ex) = ex else { return self.fail(line, format!("'{name}': redefinition")) };
        let (ex_ty, ex_storage) = {
            let e = ex.borrow();
            (e.ty.clone(), e.storage)
        };
        // An unsized declaration matches a sized one at least as large as the indices it uses (GLSL 1.20 section 4.1.9).
        let fits = implicit
            && match (t, &ex_ty) {
                (GType::Array(to, tn), GType::Array(eo, en)) => type_equals(to, eo) && *en >= *tn,
                _ => false,
            };
        if !fits && (!type_equals(&ex_ty, t) || type_name(&ex_ty) != type_name(t)) {
            return self.fail(
                line,
                format!(
                    "'{name}' is declared with different types ({}, {}) in shaders of the same stage",
                    type_name(&ex_ty),
                    type_name(t)
                ),
            );
        }
        let family = |s: Storage| -> &'static str {
            match s {
                Storage::Private | Storage::Const => "const",
                Storage::Block | Storage::BlockMember => "block",
                o => o.as_str(),
            }
        };
        if family(ex_storage) != family(storage) {
            return self.fail(line, format!("'{name}' is declared with different storage qualifiers in shaders of the same stage"));
        }
        Ok(true)
    }

    /// A block redeclared by a later shader object of the stage: its members must match exactly
    /// (GLSL 4.60 section 4.3.9). Returns true when the declaration is to be skipped.
    pub(crate) fn shared_block(&mut self, d: &BlockDecl, line: i64) -> Result<bool> {
        let key = format!("{}:{}", d.quals.storage.map_or("undefined", |s| s.as_str()), d.block_name);
        let mut layout: Vec<String> = Vec::new();
        for l in &d.quals.layout {
            let v = match &l.value {
                Some(v) => self.const_int(v, "layout")?.to_string(),
                None => String::new(),
            };
            layout.push(format!("{}={}", l.name, v));
        }
        layout.sort();
        let mut members: Vec<String> = Vec::new();
        for m in &d.members {
            for x in &m.declarators {
                let tn = type_name(&self.resolve_type(&m.ty, &x.array_dims, None)?);
                let mut ls: Vec<String> = Vec::new();
                for l in &m.quals.layout {
                    match &l.value {
                        Some(v) => ls.push(format!("{}={}", l.name, self.const_int(v, "layout")?)),
                        None => ls.push(l.name.clone()),
                    }
                }
                members.push(format!("{tn} {} {}", x.name, ls.join(",")));
            }
        }
        let sig = format!("{{\"layout\":{layout:?},\"members\":{members:?}}}");
        let inst: Option<String> = d.instance_name.clone();
        let mut dims: Vec<i64> = Vec::new();
        for e in &d.instance_dims {
            dims.push(match e {
                Some(e) => self.const_int(e, "block array size")?,
                None => -1,
            });
        }
        let prev = self.block_sigs.get(&key).cloned();
        let prev = match prev {
            Some(p) if self.unit_index != 0 => p,
            _ => {
                self.block_sigs.insert(key, BlockSig { sig, inst, dims });
                return Ok(false);
            }
        };
        // The instance name is local to each shader object; an unsized array matches any size (sized at link time).
        let same_dims = prev.dims.len() == dims.len() && prev.dims.iter().zip(dims.iter()).all(|(n, m)| n == m || *n < 0 || *m < 0);
        if prev.sig != sig || prev.inst.is_none() != inst.is_none() || !same_dims {
            return self.fail(line, format!("block '{}' is declared differently in shaders of the same stage", d.block_name));
        }
        if let (Some(i), Some(pi)) = (&inst, &prev.inst) {
            if i != pi {
                if let Some(sym) = self.scopes[0].syms.get(pi.as_str()).cloned() {
                    self.scopes[0].syms.insert(i.clone(), sym);
                }
            }
        }
        Ok(true)
    }
}
