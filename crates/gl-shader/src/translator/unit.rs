//! Translator: translation units, prescan, link-time checks. Ports `src/glsl/translator/unit.ts`.
//! (`Translator` is the final class of the partial-class chain, see `../translator.ts`.)
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::IndexSet;
use regex::Regex;

use crate::ast::{Expr, ExprKind, ExternalDecl, PrecisionDecl, TranslationUnit};
use crate::builtins::is_builtin_function;
use crate::consteval::ConstScalar;
use crate::error::{CompileError, Result};
use crate::types::{
    is_opaque, scalar_kind, type_name, GType, ScalarKind,
};

use super::ast_walk::{assigned_names, walk_block, walk_expr};
use super::base::Translator;
use super::stage_types::{
    ShaderStage, TranslatedStage, XfbInfo,
};
use super::symbols::{is_essl320_core_extension, Dir, Sym, EV};
use super::util::{
    builtin_type_or_null, INF_VAR,
};

static RE_ATOMIC_OP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^atomic(Add|Min|Max|And|Or|Xor|Exchange|CompSwap)$").unwrap());
static RE_IMAGE_LOAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(image(Load|Size|Samples)|sparseImageLoadARB)$").unwrap());
static RE_NOISE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^noise[1-4]$").unwrap());

/// `GLSL ... vertices` of the input primitive layouts of a geometry shader.
fn gs_input_verts(name: &str) -> Option<i64> {
    Some(match name {
        "points" => 1,
        "lines" => 2,
        "lines_adjacency" => 4,
        "triangles" => 3,
        "triangles_adjacency" => 6,
        _ => return None,
    })
}

/// A member of a location group placed at a location (`place` of `locationGroup`).
struct Placed {
    acc: String,
    comp: i64,
    n: i64,
    cast: bool,
}

impl Translator {
    /// GLSL version of the source (TS getter `glslVersion`).
    pub fn glsl_version(&self) -> i32 {
        self.version
    }

    /// Name of the element type (struct name or `typeName`).
    pub(crate) fn base_type_name(&self, t: &GType) -> String {
        let mut t = t;
        while let GType::Array(of, _) = t {
            t = of;
        }
        match t {
            GType::Struct(st) => st.name.clone(),
            _ => type_name(t),
        }
    }

    pub fn translate(&mut self, unit: Rc<TranslationUnit>, version: i32) -> Result<TranslatedStage> {
        self.translate_units(vec![unit], version)
    }

    /// Translate the compilation units of one stage as one program stage (GLSL 4.60 section 2: shaders of the
    /// same stage are linked together; globals of the same name are the same variable).
    pub fn translate_units(&mut self, units: Vec<Rc<TranslationUnit>>, version: i32) -> Result<TranslatedStage> {
        // ARB_geometry_shader4 (GLSL 1.10-1.40): the program parameters as layouts, its built-ins as GLSL 1.50 ones.
        let mut units = units;
        if self.geometry_shader4() && version < 150 {
            let mut mapped = Vec::with_capacity(units.len());
            for u in &units {
                mapped.push(self.geometry_shader4_unit(u)?);
            }
            units = mapped;
        }
        let unit: Rc<TranslationUnit> = if units.len() == 1 {
            units[0].clone()
        } else {
            Rc::new(TranslationUnit { decls: units.iter().flat_map(|u| u.decls.iter().cloned()).collect() })
        };
        if self.es_version != 0 {
            // ESSL: compute shaders need 3.10; geometry / tessellation shaders 3.20, or 3.10 with their extension.
            let st = self.stage;
            if st == ShaderStage::Compute && self.es_version < 310 {
                return self.fail(1, "compute shaders require ESSL 3.10");
            }
            if matches!(st, ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEvaluation) {
                let exts: [&str; 2] = if st == ShaderStage::Geometry {
                    ["GL_EXT_geometry_shader", "GL_OES_geometry_shader"]
                } else {
                    ["GL_EXT_tessellation_shader", "GL_OES_tessellation_shader"]
                };
                let shown = st.as_str().replacen('_', " ", 1);
                if self.es_version < 310 {
                    return self.fail(1, format!("{shown} shaders require ESSL 3.20 (or 3.10 with {})", exts[0]));
                }
                let all = [exts[0], exts[1], "GL_ANDROID_extension_pack_es31a"];
                self.require_es_extension(&all, &format!("a {shown} shader"), 1)?;
            }
        }
        self.unit_count = units.len();
        if units.len() > 1 {
            for u in &units {
                for d in &u.decls {
                    let ExternalDecl::Function(d) = d else { continue };
                    if d.body.is_none() {
                        continue;
                    }
                    self.defined_signatures.insert(format!(
                        "{}({})",
                        d.name,
                        d.params.iter().filter(|p| p.ty.name != "void").map(|p| p.ty.name.clone()).collect::<Vec<_>>().join(",")
                    ));
                }
            }
        }
        self.unit = Some(unit.clone());
        self.struct_name_cache = None;
        self.version = version;
        if self.es_version != 0 {
            // ESSL predeclared default precisions (ESSL 3.00 section 4.5.4, ESSL 1.00 section 4.5.3).
            if self.stage != ShaderStage::Fragment {
                self.default_precision.insert("float".to_string(), "highp".to_string());
                self.default_precision.insert("int".to_string(), "highp".to_string());
            } else {
                self.default_precision.insert("int".to_string(), "mediump".to_string());
            }
            self.default_precision.insert("sampler2D".to_string(), "lowp".to_string());
            self.default_precision.insert("samplerCube".to_string(), "lowp".to_string());
            if self.es_version >= 310 {
                self.default_precision.insert("atomic_uint".to_string(), "highp".to_string()); // ESSL 3.10 section 4.7.4
            }
        }
        // Compute shaders: GLSL 4.30, ESSL 3.10 or GL_ARB_compute_shader.
        if self.stage == ShaderStage::Compute && self.es_version == 0 && version < 430 && !self.extension_enabled("GL_ARB_compute_shader") {
            return self.fail(0, "compute shaders require GLSL 4.30 or GL_ARB_compute_shader");
        }
        for u in &units {
            self.prescan(u)?;
        }
        // Unsized tessellation control outputs take their size from layout(vertices = N) out, which may come
        // after them (GLSL 4.60 §4.3.9): read a literal vertex count first.
        if self.stage == ShaderStage::TessControl {
            for u in &units {
                for d in &u.decls {
                    let ExternalDecl::Qualifier(d) = d else { continue };
                    if d.quals.storage != Some(crate::ast::StorageQualifier::Out) {
                        continue;
                    }
                    let v = d.quals.layout.iter().find(|l| l.name == "vertices").and_then(|l| l.value.as_ref());
                    if let Some(Expr { kind: ExprKind::IntLit { value, .. }, .. }) = v {
                        if *value > 0 {
                            self.tess.out_vertices = *value;
                        }
                    }
                }
            }
        }
        self.propagate_image_access();
        if self.stage == ShaderStage::Geometry {
            // (Any shader object of the stage may declare the input primitive.)
            for u in &units {
                for d in &u.decls {
                    let ExternalDecl::Qualifier(d) = d else { continue };
                    if d.quals.storage != Some(crate::ast::StorageQualifier::In) || !d.names.is_empty() {
                        continue;
                    }
                    for l in &d.quals.layout {
                        if let Some(v) = gs_input_verts(&l.name) {
                            self.gs_declared_verts = Some(v);
                        }
                    }
                }
            }
        }
        self.enables.insert("diagnostic".to_string());
        let mut offset = 0usize;
        for (i, u) in units.iter().enumerate() {
            self.unit_index = i;
            // (The merged unit's declarations: `coherent_written_member` compares blocks of `self.unit` by address.)
            for d in &unit.decls[offset..offset + u.decls.len()] {
                self.external_decl(d)?;
            }
            offset += u.decls.len();
        }
        self.undefined_functions = self.undefined_reachable();
        self.emit_undefined_stubs()?;
        if self.stage == ShaderStage::Fragment && units.len() > 1 {
            self.check_frag_coord_redeclarations(&units)?;
        }
        self.emit_image_specializations()?;
        self.check_xfb_strides()?;
        self.check_recursion()?;
        self.check_clip_cull_sizes()?;
        // A missing main() is a link-time error (GLSL 4.60 section 7: only one of the shaders of a stage
        // needs to define it): the linker checks mainFn.
        // ESSL 3.00 section 4.3.8.2: with more than one fragment output, every output needs a location.
        if self.es_version >= 300
            && self.stage == ShaderStage::Fragment
            && self.outputs.len() > 1
            && !self.extension_enabled("GL_EXT_blend_func_extended")
            && self.outputs.iter().any(|o| o.borrow().location.is_none())
        {
            return self.fail(0, "all fragment shader outputs must have a layout location when there is more than one");
        }
        self.finish_subroutines()?;
        // INTEL_conservative_rasterization: inner_coverage and post_depth_coverage are mutually exclusive.
        if self.inner_coverage && self.post_depth_coverage {
            return self.fail(0, "layout(inner_coverage) and layout(post_depth_coverage) cannot both be declared");
        }
        // ARB_fragment_shader_interlock: begin and end come in pairs.
        if (self.interlock_begin != 0) != (self.interlock_end != 0) {
            let line = if self.interlock_begin != 0 { self.interlock_begin } else { self.interlock_end };
            return self.fail(line, "beginInvocationInterlockARB() and endInvocationInterlockARB() must both be called");
        }
        // Before the compatibility epilogue derives gl_ClipDistance from gl_ClipVertex.
        self.clip_use = super::base_types::ClipUse {
            vertex: self.scopes[0].syms.contains_key("gl_ClipVertex"),
            distance: self.builtin_outputs.contains("gl_ClipDistance"),
        };
        if self.compat {
            self.finish_compat_inputs()?;
        }
        // EXT_blend_func_extended forbids mixing the Color and Data output families.
        let color_family = self.builtin_outputs.contains("gl_FragColor") || self.builtin_outputs.contains("gl_SecondaryFragColorEXT");
        let data_family = self.builtin_outputs.contains("gl_FragData") || self.builtin_outputs.contains("gl_SecondaryFragDataEXT");
        if self.stage == ShaderStage::Fragment && color_family && data_family
            && (self.builtin_outputs.contains("gl_SecondaryFragColorEXT") || self.builtin_outputs.contains("gl_SecondaryFragDataEXT"))
        {
            return self.fail(0, "fragment Color and Data output families cannot both be written");
        }
        // GLSL 1.10 §7.2: a shader may statically write gl_FragColor or gl_FragData, not both.
        if self.stage == ShaderStage::Fragment && self.builtin_outputs.contains("gl_FragColor") && self.builtin_outputs.contains("gl_FragData") {
            return self.fail(0, "gl_FragColor and gl_FragData cannot both be written");
        }
        // GLSL 1.30 section 7.2: nor together with a user-defined output (static assignments, before any dead-code removal).
        if self.stage == ShaderStage::Fragment
            && self.es_version == 0
            && (self.builtin_outputs.contains("gl_FragColor") || self.builtin_outputs.contains("gl_FragData"))
        {
            let user: IndexSet<String> = self
                .outputs
                .iter()
                .map(|o| o.borrow().name.clone())
                .filter(|n| !n.starts_with("gl_"))
                .map(|n| n.split(['.', '[']).next().unwrap_or("").to_string())
                .collect();
            for d in &unit.decls {
                let ExternalDecl::Function(f) = d else { continue };
                let Some(body) = &f.body else { continue };
                for n in assigned_names(body, false) {
                    if user.contains(&n) {
                        return self.fail(0, format!("gl_FragColor / gl_FragData and the user-defined output '{n}' cannot both be written"));
                    }
                }
            }
        }
        self.check_location_limits()?;
        let io_reflect = self.group_locations()?;
        let has_inf = self
            .struct_defs
            .iter()
            .chain(self.globals.iter())
            .chain(self.helper_defs.values())
            .chain(self.functions.iter())
            .chain(self.prologue.iter())
            .any(|p| p.contains(INF_VAR));
        if has_inf {
            // Drivers may fold a constant infinity to garbage (NVIDIA: 0): derive the bits from the draw header
            // (bit 31 of its flags is never set) so they are a runtime value.
            self.uses_default_block = true;
            self.prologue.insert(0, format!("{INF_VAR} = 0x7f800000u | (bitcast<u32>(_u._w_hdr.a.w) & 0x80000000u);"));
        }
        if !self.prologue.is_empty() && !self.main_fn.is_empty() {
            // Inject global initializers at the start of main.
            let needle = format!("fn {}(", self.main_fn);
            let Some(idx) = self.functions.iter().position(|f| f.starts_with(&needle)) else {
                return Err(CompileError::internal("Cannot read properties of undefined (reading 'indexOf')"));
            };
            let f = self.functions[idx].clone();
            let brace = f.find("{\n");
            let split = brace.map(|b| b + 2).unwrap_or(1);
            let head = f.get(..split).unwrap_or(&f);
            let tail = f.get(split..).unwrap_or("");
            let inject: Vec<String> = self.prologue.iter().map(|l| format!("  {l}")).collect();
            self.functions[idx] = format!("{head}{}\n{tail}", inject.join("\n"));
        }
        if self.compat {
            self.compat_epilogue()?;
        }
        let mut parts: Vec<String> = Vec::new();
        parts.extend(self.struct_defs.iter().cloned());
        parts.extend(self.globals.iter().cloned());
        parts.extend(self.helper_defs.values().cloned());
        parts.extend(self.functions.iter().cloned());
        if parts.iter().any(|p| p.contains(INF_VAR)) {
            parts.insert(0, format!("var<private> {INF_VAR}: u32 = 0x7f800000u;"));
        }
        let coherent_fence = self.layout.fence;
        let shading_rate_ext = self.extension_enabled("GL_EXT_fragment_shading_rate");
        let geometry4 = self.geometry_shader4() && self.version < 150;
        let layout = std::mem::replace(&mut self.layout, crate::layout::LayoutEmitter::with_names(self.names.clone()));
        let mut st = TranslatedStage::new(self.stage, version, layout);
        st.body = parts.join("\n");
        st.inputs = self.inputs.clone();
        st.outputs = self.outputs.clone();
        st.builtin_inputs = self.builtin_inputs.clone();
        st.builtin_outputs = self.builtin_outputs.clone();
        st.viewport_relative_layer = self.layer_layout.as_deref() == Some("viewport_relative");
        st.default_uniforms = self
            .default_uniforms
            .iter()
            .map(|u| {
                let hidden = self.hidden_uniforms.contains(&u.borrow().name);
                if hidden {
                    let mut c = u.borrow().clone();
                    c.hidden = true;
                    Rc::new(std::cell::RefCell::new(c))
                } else {
                    u.clone()
                }
            })
            .collect();
        st.uniform_use = true;
        st.samplers = self.samplers.clone();
        st.images = self.images.clone();
        st.blocks = self.blocks.clone();
        st.atomic_counters = self.atomic_counters.values().cloned().collect();
        st.workgroup_size = self.workgroup_size;
        st.shared_bytes = self.shared_bytes.clamp(0, i64::from(u32::MAX)) as u32;
        st.derivative_group = self.derivative_group;
        st.enables = self.enables.clone();
        st.early_fragment_tests = self.early_fragment_tests;
        st.post_depth_coverage = self.post_depth_coverage;
        st.fb_fetch = self.fb_fetch;
        st.interlock = self.interlock_used;
        st.inner_coverage = self.inner_coverage;
        st.blend_support = Some(self.blend_support);
        st.num_views = self.num_views.filter(|n| *n != 0);
        if !self.link_errors.is_empty() {
            st.link_errors = Some(self.link_errors.clone());
        }
        st.main_fn = self.main_fn.clone();
        st.undefined_functions = Some(self.undefined_functions.clone());
        st.main_args = self.uniform_params.clone();
        st.uses_default_block = self.uses_default_block;
        st.used_resources = Some(self.used_resources.clone());
        st.reachable_uses = self.reachable_uses();
        st.coherent_fence = coherent_fence;
        st.warnings = self.warnings.clone();
        st.writes_frag_depth = self.writes_frag_depth;
        st.frag_coord_convention = match self.frag_coord_layout.as_deref() {
            Some(l) if !l.is_empty() => Some(super::stage_types::FragCoordConvention {
                upper_left: l.split(',').any(|x| x == "origin_upper_left"),
                center_integer: l.split(',').any(|x| x == "pixel_center_integer"),
            }),
            _ => None,
        };
        st.workgroup_size_declared = self.workgroup_size_declared || self.variable_group_size;
        st.variable_group_size = self.variable_group_size;
        if self.stage == ShaderStage::Geometry {
            let mut g = self.gs.clone();
            g.input_declared = self.gs_in_set;
            st.geometry = Some(g);
        }
        if self.stage == ShaderStage::TessControl || self.stage == ShaderStage::TessEvaluation {
            st.tess = Some(self.tess.clone());
        }
        st.subroutines = self.sub_info.clone();
        st.per_vertex_in = self.per_vertex_redeclared.get(&Dir::In).map(|s| {
            let mut v: Vec<String> = s.iter().cloned().collect();
            v.sort();
            v
        });
        st.per_vertex_out = self.per_vertex_redeclared.get(&Dir::Out).map(|s| {
            let mut v: Vec<String> = s.iter().cloned().collect();
            v.sort();
            v
        });
        st.distance_sizes = Some(self.effective_distance_sizes());
        st.uses_clip_vertex = self.clip_use.vertex;
        st.uses_clip_distance = self.clip_use.distance;
        st.frag_coord_layout = match self.frag_coord_layout.as_deref() {
            Some(l) if !l.is_empty() => Some(l.split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect()),
            _ => None,
        };
        st.es_version = self.es_version;
        st.es_only = self.opts.es_only;
        st.sparse_tex = Some(self.sparse_tex_vars.clone());
        st.shading_rate_ext = shading_rate_ext;
        st.geometry4 = geometry4;
        st.io_reflect = io_reflect;
        if let Some(e) = self.location_limit_error.as_ref().filter(|e| !e.is_empty()) {
            st.location_limit_error = Some(e.clone());
        }
        if !self.xfb_decls.is_empty() {
            st.xfb = Some(XfbInfo {
                decls: self.xfb_decls.clone(),
                strides: self.xfb_strides.iter().map(|(k, v)| (*k, *v)).collect(),
            });
        }
        Ok(st)
    }

    /// Record an error reported when the program is linked (the shader compiles).
    pub fn defer_link_error(&mut self, msg: &str) {
        if self.location_limit_error.is_none() {
            self.location_limit_error = Some(msg.to_string());
        }
    }

    /// Explicitly sized per-vertex inputs of tessellation shaders have gl_MaxPatchVertices elements (a link error
    /// otherwise, as Mesa's).
    pub(crate) fn check_patch_input_size(&mut self, n: i64, name: &str) -> Result<()> {
        let max = self.builtin_constant("gl_MaxPatchVertices");
        if n >= 0 && n != max && !self.location_limit_error.as_ref().is_some_and(|e| !e.is_empty()) {
            self.location_limit_error = Some(format!(
                "the {} input '{name}' is declared with {n} elements (it must be gl_MaxPatchVertices, {max})",
                self.stage.as_str()
            ));
        }
        Ok(())
    }

    /// GLSL 1.50 section 4.3.8.1: when gl_FragCoord is redeclared in a fragment shader object, every shader object of
    /// the stage that uses it redeclares it with the same qualifiers.
    pub(crate) fn check_frag_coord_redeclarations(&mut self, units: &[Rc<TranslationUnit>]) -> Result<()> {
        let mut info: Vec<(Option<String>, bool)> = Vec::new();
        for u in units {
            let redecl = u.decls.iter().find_map(|d| match d {
                ExternalDecl::Var(v) if v.declarators.iter().any(|x| x.name == "gl_FragCoord") => Some(v),
                _ => None,
            });
            let mut uses = false;
            for d in &u.decls {
                if let ExternalDecl::Function(f) = d {
                    if let Some(body) = &f.body {
                        walk_block(body, &mut |e| {
                            walk_expr(e, &mut |x| {
                                if matches!(&x.kind, ExprKind::Ident(n) if n == "gl_FragCoord") {
                                    uses = true;
                                }
                            })
                        });
                    }
                }
            }
            let sig = redecl.map(|v| {
                let mut names: Vec<&str> = v.quals.layout.iter().map(|l| l.name.as_str()).collect();
                names.sort();
                names.join(",")
            });
            info.push((sig, uses));
        }
        let Some(first) = info.iter().find(|i| i.0.is_some()) else { return Ok(()) };
        let first_sig = first.0.clone();
        for i in &info {
            if (i.1 || i.0.is_some()) && i.0 != first_sig {
                return self.fail(0, "gl_FragCoord must be redeclared with the same qualifiers in every fragment shader that uses it");
            }
        }
        Ok(())
    }

    /// Flattened scalar values of a constant array / structure initializer (None when not constant).
    pub(crate) fn flat_const_init(&mut self, e: &Expr, t: &GType) -> Result<Option<Vec<ConstScalar>>> {
        if matches!(t, GType::Array(..) | GType::Struct(_)) {
            let elems: Option<&Vec<Expr>> = match &e.kind {
                ExprKind::InitList(els) => Some(els),
                ExprKind::Call { ctor: Some(_), args, .. } => Some(args),
                _ => None,
            };
            let Some(elems) = elems else { return Ok(None) };
            // A size that differs from the element count is `None` below: do not allocate `n` types for a hostile `n`.
            if matches!(t, GType::Array(_, n) if *n >= 0 && *n != elems.len() as i64) {
                return Ok(None);
            }
            let types: Vec<GType> = match t {
                GType::Array(of, n) => (0..if *n < 0 { elems.len() as i64 } else { *n }).map(|_| (**of).clone()).collect(),
                GType::Struct(st) => st.fields.iter().map(|f| f.ty.clone()).collect(),
                _ => unreachable!(),
            };
            if elems.len() != types.len() {
                return Ok(None);
            }
            let mut out: Vec<ConstScalar> = Vec::new();
            for i in 0..elems.len() {
                let Some(v) = self.flat_const_init(&elems[i], &types[i])? else { return Ok(None) };
                out.extend(v);
            }
            return Ok(Some(out));
        }
        // A vector / matrix element written as an initializer list ({1, 2, 3}, GLSL 4.20 / ARB_shading_language_420pack).
        let v = if matches!(e.kind, ExprKind::InitList(_)) {
            self.initializer(e, t, &mut Vec::new())?
        } else {
            let ev = self.expr(e, &mut Vec::new(), false)?;
            let vv = self.value(&ev)?;
            self.coerce(&vv, t, e.line)?
        };
        Ok(v.const_val.map(|c| c.v.clone()))
    }

    /// A geometry shader emits to vertex stream `s`.
    pub fn use_stream(&mut self, s: i64) {
        self.gs.streams = Some(self.gs.streams.unwrap_or(1).max(s + 1));
    }

    /// Value of an integer built-in constant (gl_Max*), as configured for this compile.
    pub fn builtin_constant(&self, name: &str) -> i64 {
        self.builtin_limit(name)
    }

    /// ESSL precision of a declaration: explicit qualifier, else the default precision of its type.
    pub fn precision_of(&self, explicit: Option<&str>, t: &GType) -> Option<String> {
        if let Some(e) = explicit.filter(|e| !e.is_empty()) {
            return Some(e.to_string());
        }
        let mut t = t;
        while let GType::Array(of, _) = t {
            t = of;
        }
        if is_opaque(t) {
            return self.default_precision.get(&type_name(t)).cloned();
        }
        if matches!(t, GType::Matrix(_)) {
            return self.default_precision.get("float").cloned();
        }
        match scalar_kind(t) {
            Some(ScalarKind::Float) => self.default_precision.get("float").cloned(),
            Some(ScalarKind::Int | ScalarKind::Uint) => self.default_precision.get("int").cloned(),
            _ => None,
        }
    }

    /// Default precision statement `precision <p> <type>;` (GLSL 4.60 section 4.7.4, ESSL 3.00 section 4.5.4).
    pub(crate) fn precision_decl(&mut self, d: &PrecisionDecl) -> Result<()> {
        let t = if d.ty.struct_def.is_some() || !d.ty.array_dims.is_empty() { None } else { builtin_type_or_null(&d.ty.name) };
        let ok = t.as_ref().is_some_and(|t| matches!(t, GType::Scalar(ScalarKind::Float | ScalarKind::Int)) || is_opaque(t));
        let Some(t) = t.filter(|_| ok) else {
            return self.fail(
                d.line,
                format!("precision statement: no default precision can be declared for type '{}' (only float, int and opaque types)", d.ty.name),
            );
        };
        if !["lowp", "mediump", "highp"].contains(&d.precision.as_str()) {
            return self.fail(d.line, format!("'{}': invalid precision qualifier", d.precision));
        }
        let key = match &t {
            GType::Scalar(s) => s.as_str().to_string(),
            other => type_name(other),
        };
        self.default_precision.insert(key, d.precision.clone());
        Ok(())
    }

    /// ESSL constant expression check for initializers that were not folded (built-in function calls are
    /// constant expressions in ESSL but are not folded here): no sequence operator, assignment, user function
    /// call or non-constant variable.
    pub(crate) fn es_constant_expr(&self, e: &Expr) -> bool {
        let mut ok = true;
        walk_expr(Some(e), &mut |x| match &x.kind {
            ExprKind::Sequence(_) if self.es_version >= 300 => ok = false,
            ExprKind::Assign { .. } | ExprKind::Postfix { .. } => ok = false,
            ExprKind::Unary { op, .. } if op == "++" || op == "--" => ok = false,
            ExprKind::Call { name, ctor: None, .. } if !is_builtin_function(name) => ok = false,
            ExprKind::Ident(name) => {
                let bad = match self.lookup(name) {
                    Some(Sym::Var(s)) => {
                        let s = s.borrow();
                        !(s.const_val.is_some() || s.const_decl)
                    }
                    Some(Sym::Func(_)) => true,
                    None => !name.starts_with("gl_Max") && !name.starts_with("gl_Min"),
                };
                if bad {
                    ok = false;
                }
            }
            _ => {}
        });
        ok
    }

    /// Desktop const initializers are constant expressions (GLSL 4.60 section 4.3.3): no user function calls, no
    /// noise functions, built-in calls only from GLSL 1.20. Local consts take any initializer from GLSL 4.20
    /// (ARB_shading_language_420pack).
    pub(crate) fn desktop_const_init(&self, e: &Expr, init: &EV, local: bool) -> bool {
        if local && (self.version >= 420 || self.extension_enabled("GL_ARB_shading_language_420pack")) {
            return true;
        }
        let mut builtin_call = false;
        let mut noise = false;
        walk_expr(Some(e), &mut |x| {
            if let ExprKind::Call { name, ctor: None, .. } = &x.kind {
                if is_builtin_function(name) {
                    builtin_call = true;
                    if RE_NOISE.is_match(name) {
                        noise = true;
                    }
                }
            }
        });
        if noise || (builtin_call && self.version < 120) {
            return false;
        }
        init.const_val.is_some() || self.es_constant_expr(e)
    }

    /// ESSL 3.00 section 4.3.4 / 4.3.6: vertex outputs and fragment inputs are not arrays of structures, nor structures
    /// containing arrays or structures.
    pub(crate) fn check_es_varying(&mut self, name: &str, t: &GType, line: i64, patch: bool) -> Result<()> {
        if self.es_version < 300 {
            return Ok(());
        }
        // ESSL 3.20 section 4.3.6: per-patch variables cannot be arrays of structures.
        if patch {
            if let GType::Array(of, _) = t {
                if matches!(**of, GType::Struct(_)) {
                    return self.fail(line, format!("'{name}': per-patch variables cannot be arrays of structures"));
                }
            }
            if let GType::Struct(st) = t {
                if st.fields.iter().any(|f| matches!(f.ty, GType::Array(..) | GType::Struct(_))) {
                    return self.fail(line, format!("'{name}': per-patch structures cannot contain arrays or structures"));
                }
            }
        }
        let varying = self.stage == ShaderStage::Vertex || self.stage == ShaderStage::Fragment;
        if !varying {
            return Ok(());
        }
        let st: &GType = if let GType::Array(of, _) = t { of } else { t };
        if let GType::Struct(s) = st {
            if matches!(t, GType::Array(..)) || s.fields.iter().any(|f| matches!(f.ty, GType::Array(..) | GType::Struct(_))) {
                return self.fail(
                    line,
                    format!(
                        "'{name}': {} cannot be arrays of structures or structures containing arrays or structures",
                        if self.stage == ShaderStage::Vertex { "vertex outputs" } else { "fragment inputs" }
                    ),
                );
            }
        }
        Ok(())
    }

    /// ESSL: a feature outside the core language needs one of `exts` enabled with #extension.
    pub fn require_es_extension(&mut self, exts: &[&str], what: &str, line: i64) -> Result<()> {
        if self.es_version == 0 || exts.iter().any(|x| self.es_ext_enabled.contains(*x)) {
            return Ok(());
        }
        // The Android Extension Pack functionality is core in ESSL 3.20 (and enabled by GL_ANDROID_extension_pack_es31a).
        if (self.es_version >= 320 || self.es_ext_enabled.contains("GL_ANDROID_extension_pack_es31a"))
            && exts.iter().any(|x| is_essl320_core_extension(x))
        {
            return Ok(());
        }
        self.fail(line, format!("{what} requires #extension {}", exts[0]))
    }

    /// Embedder hook for `?:` / `,` operands (types evaluated without emitting code).
    pub(crate) fn check_operator(&mut self, op: &str, operands: &[Expr], line: i64) -> Result<()> {
        let Some(hook) = self.opts.hooks.as_ref().and_then(|h| h.operator.clone()) else { return Ok(()) };
        let mut types: Vec<GType> = Vec::with_capacity(operands.len());
        for x in operands {
            types.push(self.expr(x, &mut Vec::new(), true)?.ty);
        }
        if let Some(msg) = hook(op, &types, self.es_version).filter(|m| !m.is_empty()) {
            return self.fail(line, msg);
        }
        Ok(())
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_input_primitive_vertex_counts() {
        assert_eq!(gs_input_verts("points"), Some(1));
        assert_eq!(gs_input_verts("lines_adjacency"), Some(4));
        assert_eq!(gs_input_verts("triangles_adjacency"), Some(6));
        assert_eq!(gs_input_verts("line_strip"), None);
    }
}
