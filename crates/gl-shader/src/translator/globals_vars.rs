//! Translator: global variable declarations (`globalVarDecl` of `src/glsl/translator/globals.ts`; `qualifierDecl` is
//! in `globals.rs`, the qualifier checks in `globals_checks.rs`).
#![allow(dead_code)]


use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Declarator, Interpolation, Qualifiers, StorageQualifier, VarDecl};
use crate::compat::{compat_constant, is_legacy_color_varying};
use crate::consteval::ConstScalar;
use crate::error::Result;
use crate::jsnum;
use crate::layout::{make_atomic_rep, MemRep};
use crate::types::{contains_opaque, layout_of, scalar_kind, type_name, BlockLayout, GType, ScalarKind};

use super::base::Translator;
use super::globals::QualWhere;
use super::base_types::{GlobalInit, LegacyRedecl};
use super::extensions::BindingKind;
use super::stage_types::ShaderStage;
use super::symbols::{Dir, Storage, Sym, VarSym, PER_VERTEX_MEMBERS};
use super::util::{array_leaf, const_code, image_format, INF_VAR};

static RE_BINDLESS_LAYOUT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(bindless|bound)_(sampler|image)$").unwrap());
static RE_SIZE_QUAL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^size[124]x(8|16|32)$").unwrap());
static RE_HELPER_CALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b_w_\w+\(").unwrap());

/// JS `String(v)` of a constant scalar (for `Array.join`).
fn scalar_js_string(v: &ConstScalar) -> String {
    match v {
        ConstScalar::Num(n) => jsnum::fmt(*n),
        ConstScalar::Bool(b) => b.to_string(),
        ConstScalar::Big(b) => b.to_string(),
    }
}

impl Translator {
    pub(crate) fn global_var_decl(&mut self, d: &VarDecl) -> Result<()> {
        // (The TS mutates `d.quals` below: `inout` fragment outputs become `out`, image size qualifiers become formats.)
        let mut q: Qualifiers = d.quals.clone();
        if d.declarators.is_empty() {
            if d.ty.struct_def.is_some() && (q.precision.as_deref().is_some_and(|p| !p.is_empty()) || d.ty.precision.as_deref().is_some_and(|p| !p.is_empty())) {
                return self.fail(d.line, "precision qualifiers cannot qualify structures");
            }
            // `buffer struct { ... };` is neither a block (struct is a keyword) nor a variable.
            // (Before GLSL 1.30 the storage qualifier of a struct-only declaration is ignored, as Mesa: piglit
            // glslparsertest CorrectFull.vert `varying struct light3 { ... };`.)
            if let (Some(_), Some(s)) = (&d.ty.struct_def, q.storage) {
                if s != StorageQualifier::Const && (s == StorageQualifier::Buffer || self.es_version != 0 || self.version >= 130) {
                    return self.fail(d.line, format!("'{}' cannot qualify a structure definition without a declarator", s.as_str()));
                }
            }
            // Struct definition only.
            if d.ty.struct_def.is_some() {
                self.resolve_type(&d.ty, &[], None)?;
            }
            // `layout(binding = b, offset = o) uniform atomic_uint;` sets the next offset of binding b (GLSL 4.60 section 4.4.6.1).
            if d.ty.name == "atomic_uint" && d.ty.array_dims.is_empty() && q.storage == Some(StorageQualifier::Uniform) {
                let binding = self.layout_value(&q, "binding")?.value();
                let Some(binding) = binding else {
                    return self.fail(d.line, "atomic counter default qualifiers require layout(binding = N)");
                };
                self.check_binding(Some(binding), 1, BindingKind::Atomic, d.line)?;
                if let Some(offset) = self.layout_value(&q, "offset")?.value() {
                    if offset % 4 != 0 {
                        return self.fail(d.line, "atomic counter offsets must be multiples of 4");
                    }
                    self.atomic_next_offset.insert(binding, offset);
                }
            }
            return Ok(());
        }
        if q.interpolation == Some(Interpolation::Noperspective) {
            self.require_es_extension(&["GL_NV_shader_noperspective_interpolation"], "'noperspective'", d.line)?;
        }
        if q.sample {
            self.require_es_extension(&["GL_OES_shader_multisample_interpolation"], "'sample'", d.line)?;
        }
        // EXT_shader_framebuffer_fetch(_non_coherent): fragment outputs declared `inout` read the framebuffer.
        let mut fetch_out: Option<bool> = None; // Some(true): coherent, Some(false): noncoherent
        if q.storage == Some(StorageQualifier::Inout)
            && self.stage == ShaderStage::Fragment
            && self.scopes.len() == 1
            && (self.extension_enabled("GL_EXT_shader_framebuffer_fetch") || self.extension_enabled("GL_EXT_shader_framebuffer_fetch_non_coherent"))
        {
            let nc = self.has_layout(&q, "noncoherent");
            if nc && !self.extension_enabled("GL_EXT_shader_framebuffer_fetch_non_coherent") {
                return self.fail(d.line, "layout(noncoherent) requires GL_EXT_shader_framebuffer_fetch_non_coherent");
            }
            if !nc && !self.extension_enabled("GL_EXT_shader_framebuffer_fetch") {
                return self.fail(
                    d.line,
                    "coherent framebuffer fetch requires GL_EXT_shader_framebuffer_fetch (layout(noncoherent) with the _non_coherent extension)",
                );
            }
            if self.es_version != 0 && self.es_version < 300 {
                return self.fail(d.line, "'inout' fragment outputs require ESSL 3.00 (gl_LastFragData in ESSL 1.00)");
            }
            fetch_out = Some(!nc);
            q.storage = Some(StorageQualifier::Out);
            q.layout.retain(|l| l.name != "noncoherent");
        }
        self.check_decl_only_layouts(&q, d.line, false)?;
        for l in &q.layout {
            if !(l.name.starts_with("bindless_") || l.name.starts_with("bound_")) || !RE_BINDLESS_LAYOUT.is_match(&l.name) {
                continue;
            }
            if !self.bindless_mode() {
                return self.fail(d.line, format!("layout({}) requires #extension GL_ARB_bindless_texture", l.name));
            }
            if q.storage != Some(StorageQualifier::Uniform) {
                return self.fail(d.line, format!("layout({}) only qualifies uniforms", l.name));
            }
        }
        self.check_aux_qualifiers(&q, QualWhere::Global, q.storage.map(|s| s.as_str()), d.line)?;
        self.check_storage_and_precision(&q, &d.ty, d.line, true)?;
        // GLSL 4.60 section 4.8.1: only shader outputs (and desktop fragment inputs, matching them) can be invariant.
        // Desktop GLSL: inputs of the later stages match invariant outputs of the previous one.
        let invariant_input = q.storage == Some(StorageQualifier::In)
            && (if self.es_version != 0 { self.stage == ShaderStage::Fragment && self.es_version < 300 } else { self.stage != ShaderStage::Vertex });
        if q.invariant && !(q.storage == Some(StorageQualifier::Out) || q.storage == Some(StorageQualifier::Varying) || invariant_input) {
            return self.fail(d.line, "'invariant' can only qualify shader outputs");
        }
        let storage_s = |q: &Qualifiers| q.storage.map_or("undefined", |s| s.as_str());
        for decl in &d.declarators {
            if q.layout.iter().any(|l| l.name == "viewport_relative") && decl.name != "gl_Layer" {
                return self.fail(decl.line, "'viewport_relative' only qualifies gl_Layer");
            }
            if decl.name == "gl_LastFragData" && self.es_version == 100 && self.stage == ShaderStage::Fragment && self.scopes.len() == 1 {
                self.last_frag_data_redeclaration(d, &q, decl)?;
                continue;
            }
            if decl.name.starts_with("gl_") {
                // Redeclaration of a builtin (e.g. `out float gl_FragDepth;` with layout(depth_*)). Only
                // the redeclarable builtins may be; other gl_ names are reserved (gl_FragColor /
                // gl_FragData are not redeclarable since GLSL 1.30).
                for l in &q.layout {
                    if !l.name.starts_with("depth_") {
                        continue;
                    }
                    self.require_es_extension(&["GL_EXT_conservative_depth"], &format!("layout({})", l.name), decl.line)?;
                    if self.es_version != 0 && !["depth_any", "depth_greater", "depth_less"].contains(&l.name.as_str()) {
                        return self.fail(decl.line, format!("'{}': invalid layout qualifier", l.name));
                    }
                }
                if self.compat
                    && (decl.name == "gl_TexCoord"
                        || is_legacy_color_varying(&decl.name)
                        || decl.name == "gl_Color"
                        || decl.name == "gl_SecondaryColor"
                        || decl.name == "gl_FogFragCoord")
                {
                    if self.lookup(&decl.name).is_some() {
                        return self.fail(decl.line, format!("'{}': built-in redeclared after its first use", decl.name));
                    }
                    let t = if decl.name == "gl_TexCoord" { Some(self.resolve_type(&d.ty, &decl.array_dims, None)?) } else { None };
                    // Only the storage of the built-in may be redeclared: a varying (in/out) of its type.
                    let st = q.storage;
                    let dir_ok = st == Some(StorageQualifier::Varying)
                        || (if self.stage == ShaderStage::Vertex {
                            st == Some(StorageQualifier::Out)
                        } else if self.stage == ShaderStage::Geometry {
                            st == Some(StorageQualifier::Out)
                        } else {
                            st == Some(StorageQualifier::In)
                        });
                    let want = if decl.name == "gl_FogFragCoord" { "float" } else { "vec4" };
                    let base = if decl.name == "gl_TexCoord" {
                        match &t {
                            Some(GType::Array(of, _)) => type_name(of),
                            _ => String::new(),
                        }
                    } else {
                        d.ty.name.clone()
                    };
                    if !dir_ok || base != want || (decl.name != "gl_TexCoord" && !decl.array_dims.is_empty()) {
                        return self.fail(decl.line, format!("'{}': invalid redeclaration of a built-in variable", decl.name));
                    }
                    let max_tc = compat_constant("gl_MaxTextureCoords").unwrap_or(8);
                    if let Some(GType::Array(_, n)) = &t {
                        if *n > max_tc {
                            return self.fail(decl.line, format!("gl_TexCoord size {n} exceeds gl_MaxTextureCoords ({max_tc})"));
                        }
                    }
                    self.legacy_redecl.insert(decl.name.clone(), LegacyRedecl { q: q.clone(), t });
                }
                const REDECLARABLE: [&str; 17] = [
                    "gl_FragDepth", "gl_FragCoord", "gl_ClipDistance", "gl_CullDistance", "gl_TexCoord", "gl_Position", "gl_PointSize",
                    "gl_Color", "gl_SecondaryColor", "gl_FrontColor", "gl_BackColor", "gl_FrontSecondaryColor", "gl_BackSecondaryColor",
                    "gl_FogFragCoord", "gl_Layer", "gl_ViewportIndex", "gl_SampleMask",
                ];
                if !REDECLARABLE.contains(&decl.name.as_str())
                    && !(self.version < 130 && (decl.name == "gl_FragColor" || decl.name == "gl_FragData"))
                {
                    return self.fail(decl.line, format!("'{}': identifiers starting with 'gl_' are reserved", decl.name));
                }
                // A built-in variable is redeclared with its storage (in / out / varying), never as a plain global or uniform.
                if (q.storage.is_none() || q.storage == Some(StorageQualifier::Uniform) || q.storage == Some(StorageQualifier::Const))
                    && decl.name != "gl_FragColor"
                    && decl.name != "gl_FragData"
                {
                    return self.fail(decl.line, format!("'{}': built-in variables must be redeclared with their storage qualifier", decl.name));
                }
                if decl.name == "gl_FragCoord" && self.stage != ShaderStage::Fragment {
                    return self.fail(decl.line, "gl_FragCoord can only be redeclared in a fragment shader");
                }
                // gl_Layer / gl_ViewportIndex: redeclared only for GL_NV_viewport_array2's viewport_relative layout.
                if (decl.name == "gl_Layer" || decl.name == "gl_ViewportIndex") && !self.extension_enabled("GL_NV_viewport_array2") {
                    return self.fail(decl.line, format!("'{}' cannot be redeclared without GL_NV_viewport_array2", decl.name));
                }
                let vr = q.layout.iter().any(|l| l.name == "viewport_relative");
                if vr && decl.name != "gl_Layer" {
                    return self.fail(decl.line, "'viewport_relative' only qualifies gl_Layer");
                }
                if decl.name == "gl_Layer" {
                    // Every shader object of the stage declares it with the same layout (mismatches are link errors).
                    let key = if vr { "viewport_relative" } else { "" };
                    if self.layer_layout.as_deref().is_some_and(|l| l != key) {
                        return self.fail(decl.line, "conflicting gl_Layer redeclarations (viewport_relative)");
                    }
                    self.layer_layout = Some(key.to_string());
                }
                if decl.name == "gl_FragDepth" {
                    // ARB / AMD_conservative_depth: a fragment shader output, redeclared before any use, with a depth layout.
                    if self.stage != ShaderStage::Fragment {
                        return self.fail(decl.line, "gl_FragDepth can only be redeclared in a fragment shader");
                    }
                    // ESSL: only GL_EXT_conservative_depth makes gl_FragDepth redeclarable.
                    self.require_es_extension(&["GL_EXT_conservative_depth"], "redeclaring gl_FragDepth", decl.line)?;
                    if self.frag_depth_use_units.contains(&self.unit_index) {
                        return self.fail(decl.line, "gl_FragDepth is redeclared after it was used");
                    }
                    if let Some(bad) = q.layout.iter().find(|l| !["depth_any", "depth_greater", "depth_less", "depth_unchanged"].contains(&l.name.as_str())) {
                        return self.fail(decl.line, format!("'{}': invalid layout qualifier for gl_FragDepth", bad.name));
                    }
                    // Every shader object of the program redeclaring it uses the same layout (a link error otherwise).
                    let mut names: Vec<&str> = q.layout.iter().map(|l| l.name.as_str()).collect();
                    names.sort();
                    let key = names.join(",");
                    if self.frag_depth_layout.as_deref().is_some_and(|l| l != key) {
                        return self.fail(decl.line, "conflicting gl_FragDepth layout qualifiers");
                    }
                    self.frag_depth_layout = Some(key);
                }
                if decl.name == "gl_ClipDistance" || decl.name == "gl_CullDistance" {
                    // An output of the vertex processing stages, an input of the fragment stage.
                    let dir_ok = if self.stage == ShaderStage::Fragment {
                        q.storage == Some(StorageQualifier::In)
                    } else if self.stage == ShaderStage::Vertex {
                        q.storage == Some(StorageQualifier::Out)
                    } else {
                        q.storage == Some(StorageQualifier::Out) || q.storage == Some(StorageQualifier::In)
                    };
                    if !dir_ok {
                        return self.fail(
                            decl.line,
                            format!("'{}' cannot be redeclared as '{}' in a {} shader", decl.name, storage_s(&q), self.stage.as_str()),
                        );
                    }
                    self.distance_redeclaration(d, decl)?;
                }
                if decl.name == "gl_FragCoord" && self.stage == ShaderStage::Fragment {
                    // GLSL 1.50 section 4.3.8.1: redeclarations precede any use and agree on their layout qualifiers.
                    if self.frag_coord_layout.is_none() && self.builtin_inputs.contains("gl_FragCoord") {
                        return self.fail(decl.line, "gl_FragCoord is redeclared after it was used");
                    }
                    let mut names: Vec<&str> = q.layout.iter().map(|l| l.name.as_str()).collect();
                    names.sort();
                    let key = names.join(",");
                    if self.frag_coord_layout.as_deref().is_some_and(|l| l != key) {
                        return self.fail(decl.line, "conflicting gl_FragCoord redeclarations");
                    }
                    self.frag_coord_layout = Some(key);
                }
                if PER_VERTEX_MEMBERS.contains(&decl.name.as_str()) {
                    if q.storage != Some(StorageQualifier::Out)
                        && q.storage != Some(StorageQualifier::Varying)
                        && !(q.storage == Some(StorageQualifier::In) && self.stage == ShaderStage::Fragment)
                    {
                        return self.fail(decl.line, format!("'{}' can only be redeclared as a shader output", decl.name));
                    }
                    if self.per_vertex_redeclared.contains_key(&Dir::Out) {
                        return self.fail(decl.line, format!("'{}' is redeclared after the gl_PerVertex block", decl.name));
                    }
                    self.redeclared_builtins.insert(decl.name.clone());
                }
                continue;
            }
            if q.subroutine.is_some() {
                if q.storage != Some(StorageQualifier::Uniform) {
                    return self.fail(decl.line, "'subroutine' variables must be declared 'uniform'");
                }
                self.subroutine_uniform(&q, &d.ty, decl)?;
                continue;
            }
            for l in ["origin_upper_left", "pixel_center_integer"] {
                if self.has_layout(&q, l) {
                    return self.fail(decl.line, format!("layout({l}) can only qualify gl_FragCoord"));
                }
            }
            let mut t = self.resolve_type(&d.ty, &decl.array_dims, decl.init.as_ref())?;
            if !decl.name.starts_with("gl_") {
                let explicit = q.precision.clone().or_else(|| d.ty.precision.clone());
                self.check_es_float_precision(explicit.as_deref(), &t, decl.line)?;
            }
            self.check_es_opaque_type(&t, decl.line)?;
            if q.storage.is_none() {
                let mut out: Vec<String> = Vec::new();
                let handled = self.resize_redeclaration(decl, &t, decl.init.as_ref(), &mut out)?;
                self.prologue.extend(out);
                if handled {
                    continue;
                }
            }
            let mut resizable = false;
            // Implicitly sized arrays (GLSL 1.20 section 4.1.9): sized by the largest constant index, also shader inputs
            // and outputs other than the per-vertex arrays of geometry / tessellation shaders.
            let per_vertex_io = (q.storage == Some(StorageQualifier::In)
                && (self.stage == ShaderStage::Geometry || self.stage == ShaderStage::TessControl || self.stage == ShaderStage::TessEvaluation))
                || (q.storage == Some(StorageQualifier::Out) && self.stage == ShaderStage::TessControl);
            // (Captured outputs must be sized: xfb_offset on an unsized array is an error.)
            let implicit_io = matches!(q.storage, Some(StorageQualifier::In | StorageQualifier::Out | StorageQualifier::Varying))
                && !per_vertex_io
                && !q.patch
                && !self.has_layout(&q, "xfb_offset");
            // GLSL 1.10 / 1.20: an unsized sampler array is sized by its largest constant index (Mesa; piglit glslparsertest
            // CorrectFull.vert declares one it never uses: one element). Not resizable by a later redeclaration here.
            if let GType::Array(of, n) = &t {
                if *n < 0
                    && decl.init.is_none()
                    && q.storage == Some(StorageQualifier::Uniform)
                    && matches!(**of, GType::Sampler(_))
                    && self.es_version == 0
                    && self.version < 130
                {
                    let sz = 1.max(self.implicit_sizes.get(&decl.name).copied().unwrap_or(1));
                    t = GType::Array(of.clone(), sz);
                }
            }
            if self.es_version >= 300 {
                // ESSL 3.10 section 4.1.9: no implicitly sized arrays (only an initializer or the last member of a buffer
                // block sizes an unsized array; per-vertex inputs take the patch / primitive size).
                if let GType::Array(_, n) = &t {
                    if *n < 0 && decl.init.is_none() && !per_vertex_io && q.storage != Some(StorageQualifier::Shared) {
                        return self.fail(decl.line, format!("'{}': unsized arrays need an initializer", decl.name));
                    }
                }
                // ESSL 3.10 sections 4.3.4 / 4.3.6: shader inputs and outputs cannot be arrays of arrays (beyond the
                // per-vertex dimension of geometry / tessellation stages).
                let io = q.storage == Some(StorageQualifier::In) || q.storage == Some(StorageQualifier::Out);
                let inner: &GType = match &t {
                    GType::Array(of, _) if per_vertex_io => of,
                    _ => &t,
                };
                if io && matches!(inner, GType::Array(of, _) if matches!(**of, GType::Array(..))) {
                    return self.fail(decl.line, format!("'{}': shader inputs and outputs cannot be arrays of arrays", decl.name));
                }
            }
            if let GType::Array(of, n) = &t {
                if *n < 0
                    && decl.init.is_none()
                    && (q.storage.is_none() || q.storage == Some(StorageQualifier::Uniform) || implicit_io)
                    && !contains_opaque(&t)
                    && !matches!(array_leaf(&t), GType::AtomicUint)
                {
                    if let Some(sz) = self.unsized_array_size(&decl.name) {
                        t = GType::Array(of.clone(), sz);
                        self.implicit_arrays.insert(decl.name.clone());
                        resizable = q.storage.is_none();
                    }
                }
            }
            if resizable {
                let sid = self.scopes[0].id;
                self.resizable.insert(decl.name.clone(), sid);
            }
            // GL_EXT_shader_image_load_store: the size qualifiers of images, as the image format of their data type.
            if let Some(si) = q.layout.iter().position(|l| l.name.starts_with("size") && RE_SIZE_QUAL.is_match(&l.name)) {
                let size_name = q.layout[si].name.clone();
                let leaf0 = if matches!(t, GType::Array(..)) { array_leaf(&t) } else { t.clone() };
                let GType::Image(im) = &leaf0 else {
                    return self.fail(decl.line, format!("invalid layout qualifier '{size_name}'"));
                };
                if !self.extension_enabled("GL_EXT_shader_image_load_store") {
                    return self.fail(decl.line, format!("invalid layout qualifier '{size_name}'"));
                }
                use crate::types::SampledKind;
                let fmt: Option<&str> = match (im.s, size_name.as_str()) {
                    (SampledKind::Float, "size1x16") => Some("r16f"),
                    (SampledKind::Float, "size1x32") => Some("r32f"),
                    (SampledKind::Float, "size2x32") => Some("rg32f"),
                    (SampledKind::Float, "size4x32") => Some("rgba32f"),
                    (SampledKind::Int, "size1x8") => Some("r8i"),
                    (SampledKind::Int, "size1x16") => Some("r16i"),
                    (SampledKind::Int, "size1x32") => Some("r32i"),
                    (SampledKind::Int, "size2x32") => Some("rg32i"),
                    (SampledKind::Int, "size4x32") => Some("rgba32i"),
                    (SampledKind::Uint, "size1x8") => Some("r8ui"),
                    (SampledKind::Uint, "size1x16") => Some("r16ui"),
                    (SampledKind::Uint, "size1x32") => Some("r32ui"),
                    (SampledKind::Uint, "size2x32") => Some("rg32ui"),
                    (SampledKind::Uint, "size4x32") => Some("rgba32ui"),
                    _ => None,
                };
                let Some(fmt) = fmt else {
                    return self.fail(decl.line, format!("'{size_name}' is not allowed for floating-point images"));
                };
                q.layout[si].name = fmt.to_string();
            }
            self.check_memory_qualifiers(&q, &t, QualWhere::Global, decl.line)?;
            // ESSL 1.00 section 4.3.4 (and 3.x): uniforms are read-only and have no initializers.
            if self.es_version == 100 && q.storage == Some(StorageQualifier::Uniform) && decl.init.is_some() {
                return self.fail(decl.line, format!("uniform '{}' cannot have an initializer", decl.name));
            }
            let t_is_array = matches!(t, GType::Array(..));
            if crate::types::is_opaque(&t) || (t_is_array && crate::types::is_opaque(&array_leaf(&t))) {
                if decl.init.is_some() {
                    return self.fail(decl.line, format!("opaque variable '{}' cannot have an initializer", decl.name));
                }
                let leaf = if t_is_array { array_leaf(&t) } else { t.clone() };
                // GLSL 4.60 section 4.4.6.2: an image without a format qualifier must be writeonly.
                // GL_EXT_shader_image_load_formatted lifts it: loads use the image unit's format.
                if matches!(leaf, GType::Image(_))
                    && q.storage == Some(StorageQualifier::Uniform)
                    && !q.layout.iter().any(|l| image_format(&l.name).is_some())
                    && !q.memory.contains("writeonly")
                    && self.es_version == 0
                    && !self.extension_enabled("GL_EXT_shader_image_load_formatted")
                {
                    return self.fail(decl.line, format!("image '{}' without a format layout qualifier must be 'writeonly'", decl.name));
                }
            }
            if matches!(q.storage, Some(StorageQualifier::In | StorageQualifier::Out | StorageQualifier::Varying)) {
                // Shader objects of a stage declaring the same interface variable give it the same location, component,
                // index and interpolation / auxiliary storage / invariant qualifiers.
                let mut parts: Vec<String> = Vec::new();
                for n in ["location", "component", "index"] {
                    parts.push(self.layout_value(&q, n)?.value().map_or(String::new(), |v| v.to_string()));
                }
                parts.push(q.interpolation.map_or("", |i| i.as_str()).to_string());
                parts.push(if q.centroid { "centroid" } else { "" }.to_string());
                parts.push(if q.sample { "sample" } else { "" }.to_string());
                parts.push(if q.patch { "patch" } else { "" }.to_string());
                parts.push(if q.invariant { "invariant" } else { "" }.to_string());
                let sig = parts.join("|");
                let key = format!("{} {}", storage_s(&q), decl.name);
                if let Some(prev) = self.io_layout_sigs.get(&key) {
                    if *prev != sig {
                        return self.fail(
                            decl.line,
                            format!("'{}' is declared with different layout, interpolation or auxiliary storage qualifiers in shaders of the same stage", decl.name),
                        );
                    }
                }
                self.io_layout_sigs.insert(key, sig);
            }
            // A varying declared by several shader objects of the stage: the same auxiliary qualifiers (GLSL 1.20 section 4.3.6).
            if matches!(q.storage, Some(StorageQualifier::Varying | StorageQualifier::In | StorageQualifier::Out)) && self.scopes.len() == 1 {
                let qs = format!(
                    "{}{}{}",
                    if q.centroid { "centroid " } else { "" },
                    if q.invariant { "invariant " } else { "" },
                    q.interpolation.map_or("", |i| i.as_str())
                );
                if let Some(prev) = self.global_quals.get(&decl.name) {
                    if *prev != qs {
                        return self.fail(decl.line, format!("'{}' is declared with different qualifiers in shaders of the same stage", decl.name));
                    }
                }
                self.global_quals.insert(decl.name.clone(), qs);
            }
            // Initializers of a global defined in several shader objects of the stage: equal constants only (GLSL 1.10 / 4.60 §4.3).
            if let Some(init) = &decl.init {
                if (q.storage.is_none() || q.storage == Some(StorageQualifier::Const)) && self.scopes.len() == 1 {
                    let sig = match self.flat_const_init(init, &t)? {
                        Some(v) => v.iter().map(scalar_js_string).collect::<Vec<_>>().join(","),
                        None => "<expr>".to_string(),
                    };
                    if let Some(prev) = self.global_inits.get(&decl.name) {
                        if prev.unit != self.unit_index && (sig == "<expr>" || prev.sig == "<expr>" || sig != prev.sig) {
                            return self.fail(
                                decl.line,
                                format!("global '{}' has different (or non-constant) initializers in shaders of the same stage", decl.name),
                            );
                        }
                    }
                    self.global_inits.insert(decl.name.clone(), GlobalInit { sig, unit: self.unit_index });
                }
            }
            if self.unit_index != 0 {
                let st = match q.storage {
                    Some(StorageQualifier::Uniform) => Storage::Uniform,
                    Some(StorageQualifier::Out) => Storage::Output,
                    Some(StorageQualifier::Varying) if self.varying_is_output() => Storage::Output,
                    Some(StorageQualifier::In | StorageQualifier::Attribute | StorageQualifier::Varying) => Storage::Input,
                    Some(StorageQualifier::Shared) => Storage::Shared,
                    Some(StorageQualifier::Const) => Storage::Const,
                    _ => Storage::Private,
                };
                let implicit = self.implicit_arrays.contains(&decl.name)
                    && t_is_array
                    && !decl.array_dims.is_empty()
                    && decl.array_dims[decl.array_dims.len() - 1].is_none();
                if self.shared_global(&decl.name, &t, st, decl.line, implicit)? {
                    continue;
                }
            }
            if self.es_version >= 300 && q.invariant && self.stage == ShaderStage::Fragment && q.storage == Some(StorageQualifier::In) {
                return self.fail(decl.line, "'invariant' cannot qualify fragment shader inputs in ESSL 3.00");
            }
            // ESSL: opaque types other than sampler2D / samplerCube have no default precision (ESSL 3.00 section 4.5.4).
            if self.es_version != 0 && q.storage == Some(StorageQualifier::Uniform) && crate::types::is_opaque(&t) {
                let explicit = q.precision.clone().or_else(|| d.ty.precision.clone());
                if self.precision_of(explicit.as_deref(), &t).is_none() {
                    return self.fail(decl.line, format!("'{}': no precision specified for '{}'", decl.name, type_name(&t)));
                }
            }
            match q.storage {
                Some(s @ (StorageQualifier::In | StorageQualifier::Attribute | StorageQualifier::Varying)) => {
                    if self.es_version == 100 {
                        // ESSL 1.00 sections 4.3.3 / 4.3.5: attributes in vertex shaders only; attributes and varyings are float
                        // scalars, vectors and matrices (varyings also arrays of them).
                        if s == StorageQualifier::Attribute && self.stage != ShaderStage::Vertex {
                            return self.fail(decl.line, "'attribute' is only allowed in vertex shaders");
                        }
                        let el: &GType = match &t {
                            GType::Array(of, _) if s == StorageQualifier::Varying => of,
                            _ => &t,
                        };
                        if !matches!(el, GType::Scalar(_) | GType::Vector(..) | GType::Matrix(_)) || scalar_kind(el) != Some(ScalarKind::Float) {
                            return self.fail(
                                decl.line,
                                format!("'{}': {} variables must have a floating-point scalar, vector or matrix type in ESSL 1.00", decl.name, s.as_str()),
                            );
                        }
                    }
                    // ARB_explicit_attrib_location: layout(location) qualifies 'in' / 'out' only (piglit attribute-01).
                    if s == StorageQualifier::Attribute && self.has_layout(&q, "location") {
                        return self.fail(decl.line, "layout(location) cannot qualify an 'attribute'; use 'in'");
                    }
                    if s == StorageQualifier::Attribute
                        && self.es_version == 0
                        && self.version < 130
                        && scalar_kind(&t) != Some(ScalarKind::Float)
                        && !self.gpu_shader4()
                    {
                        return self.fail(decl.line, format!("attribute '{}' must have a floating-point type before GLSL 1.30", decl.name));
                    }
                    if s == StorageQualifier::In {
                        self.check_es_varying(&decl.name, &t, decl.line, q.patch)?;
                    }
                    let dir = if s == StorageQualifier::Varying && self.varying_is_output() { Dir::Out } else { Dir::In };
                    self.interface_var(dir, &q, decl, &t)?;
                }
                Some(StorageQualifier::Out) => {
                    self.check_es_varying(&decl.name, &t, decl.line, q.patch)?;
                    self.interface_var(Dir::Out, &q, decl, &t)?;
                    if let Some(coherent) = fetch_out {
                        if let Some(o) = self.outputs.iter().find(|x| x.borrow().name == decl.name) {
                            o.borrow_mut().fetch = true;
                        }
                        let mut f = self.fb_fetch.unwrap_or_default();
                        f.coherent = f.coherent || coherent;
                        self.fb_fetch = Some(f);
                        self.uses_default_block = true;
                    }
                }
                Some(StorageQualifier::Uniform) => {
                    let precision = if self.es_version != 0 {
                        let explicit = q.precision.clone().or_else(|| d.ty.precision.clone());
                        self.precision_of(explicit.as_deref(), &t)
                    } else {
                        None
                    };
                    self.uniform_var(&q, decl, &t, precision.as_deref())?;
                }
                Some(StorageQualifier::Shared) => {
                    if self.stage != ShaderStage::Compute {
                        return self.fail(decl.line, "'shared' is only allowed in compute shaders");
                    }
                    if decl.init.is_some() {
                        return self.fail(decl.line, format!("shared variable '{}' cannot have an initializer", decl.name));
                    }
                    let atomic = self.atomic_target(&decl.name, &t);
                    let rep: Option<MemRep> = if atomic { Some(make_atomic_rep(&t)?) } else { None };
                    let code = self.names.borrow_mut().ident(&decl.name);
                    // GL_MAX_COMPUTE_SHARED_MEMORY_SIZE bounds the shared variables of a shader (ESSL 3.10 / GLSL 4.30 section 4.3.8).
                    self.shared_bytes += layout_of(&t, BlockLayout::Std430)?.size;
                    let max_shared = self.opts.constants.as_ref().and_then(|k| k.get("_maxComputeSharedMemorySize")).copied().unwrap_or(0);
                    if max_shared != 0 && self.shared_bytes > max_shared {
                        return self.fail(decl.line, format!("shared variables exceed GL_MAX_COMPUTE_SHARED_MEMORY_SIZE ({max_shared} bytes)"));
                    }
                    let ty_s = match &rep {
                        Some(r) => self.layout.type_of(r)?,
                        None => self.wgsl_type(&t)?,
                    };
                    self.globals.push(format!("var<workgroup> {code}: {ty_s};"));
                    let mut sym = VarSym::new(decl.name.clone(), t.clone(), Storage::Shared, code);
                    sym.rep = rep;
                    self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
                }
                Some(StorageQualifier::Buffer) => {
                    return self.fail(decl.line, "'buffer' variables must be declared in a block");
                }
                Some(StorageQualifier::Const) => {
                    let code = self.names.borrow_mut().ident(&decl.name);
                    let Some(dinit) = &decl.init else {
                        return self.fail(decl.line, format!("const '{}' requires an initializer", decl.name));
                    };
                    let mut pre: Vec<String> = Vec::new();
                    let init = self.initializer(dinit, &t, &mut pre)?;
                    if self.es_version != 0 && init.const_val.is_none() && !self.es_constant_expr(dinit) {
                        return self.fail(decl.line, format!("const '{}' must be initialized with a constant expression", decl.name));
                    }
                    if self.es_version == 0 && !self.desktop_const_init(dinit, &init, false) {
                        return self.fail(decl.line, format!("const '{}' must be initialized with a constant expression", decl.name));
                    }
                    match &init.const_val {
                        Some(cv) if !init.code.contains(INF_VAR) => {
                            // Helper functions cannot be called at module scope: such folded initializers are emitted as literals.
                            let lit = if init.code.contains("_w_") && RE_HELPER_CALL.is_match(&init.code) { const_code(cv, &|x| self.wgsl_type(x))? } else { init.code.clone() };
                            let wt = self.wgsl_type(&t)?;
                            self.globals.push(format!("const {code}: {wt} = {lit};"));
                            let mut sym = VarSym::new(decl.name.clone(), t.clone(), Storage::Const, code);
                            sym.readonly = true;
                            sym.const_val = Some(cv.clone());
                            self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
                        }
                        _ => {
                            let wt = self.wgsl_type(&t)?;
                            self.globals.push(format!("var<private> {code}: {wt};"));
                            self.prologue.extend(pre);
                            self.prologue.push(format!("{code} = {};", init.code));
                            let mut sym = VarSym::new(decl.name.clone(), t.clone(), Storage::Private, code);
                            sym.readonly = true;
                            sym.const_decl = true;
                            self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
                        }
                    }
                }
                _ => {
                    if contains_opaque(&t) {
                        return self.fail(decl.line, format!("opaque type '{}' must be uniform", type_name(&t)));
                    }
                    let code = self.names.borrow_mut().ident(&decl.name);
                    let wt = self.wgsl_type(&t)?;
                    self.globals.push(format!("var<private> {code}: {wt};"));
                    self.declare(&decl.name, Sym::Var(VarSym::new(decl.name.clone(), t.clone(), Storage::Private, code.clone()).into_ref()), decl.line)?;
                    if let Some(dinit) = &decl.init {
                        let mut pre: Vec<String> = Vec::new();
                        let init = self.initializer(dinit, &t, &mut pre)?;
                        // OpenGL ES (ESSL 1.00 / 3.x section 4.3): global initializers are constant expressions, unless
                        // GL_EXT_shader_non_constant_global_initializers is enabled. (Not the WebGL layer: its tests allow them.)
                        if self.es_version != 0
                            && self.opts.es_only
                            && init.const_val.is_none()
                            && !self.es_constant_expr(dinit)
                            && !self.es_ext_enabled.contains("GL_EXT_shader_non_constant_global_initializers")
                        {
                            return self.fail(decl.line, format!("'{}': global initializers must be constant expressions", decl.name));
                        }
                        self.prologue.extend(pre);
                        self.prologue.push(format!("{code} = {};", init.code));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Translator {
    /// ESSL 1.00 redeclaration of gl_LastFragData (EXT_shader_framebuffer_fetch, and EXT_shader_framebuffer_fetch_non_coherent
    /// with layout(noncoherent)): a vec4 array (`[gl_MaxDrawBuffers]`) with an optional precision qualifier. It declares no
    /// variable; reads of the name use the framebuffer built-in (builtin_variable).
    fn last_frag_data_redeclaration(&mut self, d: &VarDecl, q: &Qualifiers, decl: &Declarator) -> Result<()> {
        if q.storage.is_some() {
            return self.fail(decl.line, "'gl_LastFragData': redeclaration cannot have a storage qualifier");
        }
        if d.ty.name != "vec4" || (decl.array_dims.is_empty() && d.ty.array_dims.is_empty()) {
            return self.fail(decl.line, "'gl_LastFragData': redeclaration must be 'vec4 gl_LastFragData[gl_MaxDrawBuffers]'");
        }
        if let Some(bad) = q.layout.iter().find(|l| l.name != "noncoherent") {
            return self.fail(decl.line, format!("'{}': invalid layout qualifier for gl_LastFragData", bad.name));
        }
        let nc = self.has_layout(q, "noncoherent");
        if nc {
            self.require_es_extension(&["GL_EXT_shader_framebuffer_fetch_non_coherent"], "layout(noncoherent)", decl.line)?;
        } else {
            self.require_es_extension(&["GL_EXT_shader_framebuffer_fetch"], "redeclaring gl_LastFragData", decl.line)?;
        }
        if self.last_frag_data_redecl.is_some() {
            return self.fail(decl.line, "'gl_LastFragData' redeclared");
        }
        self.last_frag_data_redecl = Some(!nc);
        Ok(())
    }
}
