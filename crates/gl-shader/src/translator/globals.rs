//! Translator: qualifier declarations, global variables. Ports `src/glsl/translator/globals.ts` (`qualifierDecl` and
//! `globalVarDecl`; `interpolationOf`, `gs5Feature` and the qualifier checks are in `globals_checks.rs`).
#![allow(dead_code)]

use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Qualifiers, StorageQualifier};
use crate::error::{CompileError, Result};
use crate::types::BlockLayout;

use super::base::Translator;
use super::base_types::DerivativeGroup;
use super::extensions::BindingKind;
use super::stage_types::{blend_support_bit, GsInput, GsOutput, InterpolationKind, ShaderStage, TessDomain, TessOrder, TessSpacing};
use super::symbols::{Storage, Sym};

/// Where a qualifier appears (TS `'global' | 'member' | 'struct' | 'local' | 'param'` for `checkAuxQualifiers`, and
/// `'global' | 'param' | 'local' | 'member' | 'buffer'` for `checkMemoryQualifiers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualWhere {
    Global,
    Member,
    Struct,
    Local,
    Param,
    Buffer,
}

/// `interpolationOf` result: `Pick<InterfaceVar, 'interpolation' | 'sampling' | 'auxQual'>`.
#[derive(Clone, Debug)]
pub struct InterpolationInfo {
    pub interpolation: InterpolationKind,
    pub sampling: Option<String>,
    pub aux_qual: Option<String>,
}

static RE_LOCAL_SIZE_ID: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^local_size_[xyz]_id$").unwrap());

/// Geometry shader input primitive: its vertex count (TS `VERTS`).
fn gs_verts(name: &str) -> Option<i64> {
    Some(match name {
        "points" => 1,
        "lines" => 2,
        "lines_adjacency" => 4,
        "triangles" => 3,
        "triangles_adjacency" => 6,
        _ => return None,
    })
}

impl Translator {
    /// `layout(...) in;` / `invariant gl_Position;` / `precise x;` statements.
    pub(crate) fn qualifier_decl(&mut self, q: &Qualifiers, names: &[String], line: i64) -> Result<()> {
        if q.precise {
            self.gs5_feature("'precise'", line, &[])?;
        }
        if q.precise {
            self.require_es_extension(&["GL_EXT_gpu_shader5", "GL_OES_gpu_shader5"], "'precise'", line)?;
        }
        if !names.is_empty() {
            // `invariant x;` re-qualifies an output (GLSL 4.60 section 4.8.1); precise any variable.
            if q.invariant {
                for n in names {
                    let v = self.scopes[0].syms.get(n.as_str()).cloned();
                    // GLSL 1.20 section 4.6.1: invariant redeclarations precede any use of the variable.
                    if n.starts_with("gl_") && (self.builtin_outputs.contains(n.as_str()) || self.builtin_inputs.contains(n.as_str())) {
                        return self.fail(line, format!("'{n}' is declared invariant after its first use"));
                    }
                    if n.starts_with("gl_") {
                        continue;
                    }
                    let input_ok = match &v {
                        Some(Sym::Var(s)) => {
                            s.borrow().storage == Storage::Input
                                && (if self.es_version != 0 { self.stage == ShaderStage::Fragment && self.es_version < 300 } else { self.stage != ShaderStage::Vertex })
                        }
                        _ => false,
                    };
                    let Some(Sym::Var(sv)) = v else {
                        return self.fail(line, format!("'invariant' can only qualify shader outputs ('{n}')"));
                    };
                    if !(sv.borrow().storage == Storage::Output || input_ok) {
                        return self.fail(line, format!("'invariant' can only qualify shader outputs ('{n}')"));
                    }
                    let iface = sv.borrow().iface.clone();
                    if let Some(iv) = iface {
                        iv.borrow_mut().invariant = true;
                    }
                }
            }
            return Ok(());
        }
        self.check_decl_only_layouts(q, line, true)?;
        let storage = q.storage;
        let stage = self.stage;
        if storage == Some(StorageQualifier::In) || storage == Some(StorageQualifier::Out) {
            if let Some(bad) = q.layout.iter().find(|l| ["std140", "std430", "packed", "shared", "row_major", "column_major"].contains(&l.name.as_str())) {
                return self.fail(line, format!("layout({}) is not allowed on '{}'", bad.name, storage.map_or("", |s| s.as_str())));
            }
        }
        if q.layout.iter().any(|l| l.name.starts_with("xfb_")) {
            if storage != Some(StorageQualifier::Out) {
                return self.fail(line, "transform feedback layout qualifiers only apply to outputs");
            }
            if self.has_layout(q, "xfb_offset") {
                return self.fail(line, "layout(xfb_offset) cannot be a default out qualifier");
            }
            let b = self.xfb_buffer_of(q, line, None)?;
            if self.has_layout(q, "xfb_buffer") {
                self.xfb_default_buffer = b;
            }
            self.xfb_stride(b, q, line)?;
        }
        if storage == Some(StorageQualifier::In) && stage == ShaderStage::Compute {
            let x = self.layout_value(q, "local_size_x")?.value();
            let y = self.layout_value(q, "local_size_y")?.value();
            let z = self.layout_value(q, "local_size_z")?.value();
            // GL_ARB_compute_variable_group_size: the size comes from glDispatchComputeGroupSizeARB.
            if self.has_layout(q, "local_size_variable") {
                if !self.extension_enabled("GL_ARB_compute_variable_group_size") {
                    return self.fail(line, "layout(local_size_variable) requires GL_ARB_compute_variable_group_size");
                }
                if x.is_some() || y.is_some() || z.is_some() || self.workgroup_size_declared {
                    return self.fail(line, "local_size_variable cannot be combined with a fixed local size");
                }
                self.variable_group_size = true;
            }
            if (x.is_some() || y.is_some() || z.is_some()) && self.variable_group_size {
                return self.fail(line, "a fixed local size cannot be combined with local_size_variable");
            }
            if x.is_some() || y.is_some() || z.is_some() {
                // All declarations of the local size in a shader must agree (GLSL 4.60 section 4.4.1.4).
                let size: [i64; 3] = [x.unwrap_or(1), y.unwrap_or(1), z.unwrap_or(1)];
                if size.iter().any(|v| *v <= 0) {
                    return self.fail(line, "the local work group size must be positive");
                }
                let defaults = [1024i64, 1024, 64];
                let mut max_size = [0i64; 3];
                for (i, c) in ["X", "Y", "Z"].iter().enumerate() {
                    max_size[i] = self.opts.constants.as_ref().and_then(|k| k.get(&format!("gl_MaxComputeWorkGroupSize{c}"))).copied().unwrap_or(defaults[i]);
                }
                if size.iter().enumerate().any(|(i, v)| *v > max_size[i]) {
                    return self.fail(line, "the local work group size exceeds GL_MAX_COMPUTE_WORK_GROUP_SIZE");
                }
                let max_inv = self.opts.constants.as_ref().and_then(|k| k.get("_maxComputeWorkGroupInvocations")).copied().unwrap_or(1024);
                if size[0] * size[1] * size[2] > max_inv {
                    return self.fail(line, format!("the local work group has more than GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS ({max_inv}) invocations"));
                }
                if self.workgroup_size_declared && size.iter().enumerate().any(|(i, v)| *v != self.workgroup_size[i]) {
                    return self.fail(line, "conflicting local work group size declarations");
                }
                self.workgroup_size = size;
                self.workgroup_size_declared = true;
            }
            for l in &q.layout {
                if RE_LOCAL_SIZE_ID.is_match(&l.name) {
                    return self.fail(line, "specialization constants are not supported");
                }
                // GL_NV_compute_shader_derivatives: the arrangement of the invocations whose values derivatives difference.
                if l.name == "derivative_group_quadsNV" || l.name == "derivative_group_linearNV" {
                    if !self.extension_enabled("GL_NV_compute_shader_derivatives") {
                        return self.fail(line, format!("layout({}) requires GL_NV_compute_shader_derivatives", l.name));
                    }
                    let g = if l.name == "derivative_group_quadsNV" { DerivativeGroup::Quads } else { DerivativeGroup::Linear };
                    if self.derivative_group.is_some_and(|c| c != g) {
                        return self.fail(line, "conflicting derivative group layouts");
                    }
                    self.derivative_group = Some(g);
                }
            }
            self.check_derivative_group(line)?;
        } else if stage == ShaderStage::Geometry && (storage == Some(StorageQualifier::In) || storage == Some(StorageQualifier::Out)) {
            let is_in = storage == Some(StorageQualifier::In);
            // Within one layout qualifier the last occurrence of a qualifier wins (GLSL 4.20); separate
            // declarations must agree.
            let prims = q
                .layout
                .iter()
                .filter(|l| if is_in { gs_verts(&l.name).is_some() } else { ["points", "line_strip", "triangle_strip"].contains(&l.name.as_str()) })
                .count();
            if prims > 1
                && self.version < 420
                && !self.extension_enabled("GL_ARB_shading_language_420pack")
                && !self.extension_enabled("GL_ARB_enhanced_layouts")
            {
                return self.fail(line, format!("only one {} primitive type can be declared", if is_in { "input" } else { "output" }));
            }
            let mut seen: Vec<String> = Vec::new();
            let mut layout_list: Vec<&crate::ast::LayoutQualifier> = Vec::new();
            for l in q.layout.iter().rev() {
                let k = if gs_verts(&l.name).is_some()
                    || (l.name == "points" && !is_in && storage == Some(StorageQualifier::Out))
                    || l.name == "line_strip"
                    || l.name == "triangle_strip"
                {
                    format!("prim:{}", storage.map_or("undefined", |s| s.as_str()))
                } else {
                    l.name.clone()
                };
                if seen.contains(&k) {
                    continue;
                }
                seen.push(k);
                layout_list.push(l);
            }
            layout_list.reverse();
            for l in layout_list {
                if is_in && gs_verts(&l.name).is_some() {
                    let input = GsInput::parse(&l.name);
                    if self.gs_in_set && Some(self.gs.input) != input {
                        return self.fail(line, "conflicting geometry shader input primitive declarations");
                    }
                    if let Some(input) = input {
                        self.gs.input = input;
                    }
                    self.gs.verts = gs_verts(&l.name).unwrap_or(3);
                    self.gs_in_set = true;
                } else if is_in && l.name == "invocations" {
                    let v = l.value.as_ref().ok_or_else(|| CompileError::internal("Cannot read properties of undefined (reading 'kind')"))?;
                    let inv = self.const_int(v, "invocations")?;
                    if self.gs_invocations_declared && inv != self.gs.invocations {
                        return self.fail(line, "conflicting invocations declarations");
                    }
                    self.gs_invocations_declared = true;
                    self.gs.invocations = inv;
                    if self.gs.invocations < 1 || self.gs.invocations > 32 {
                        return self.fail(line, "invocations must be between 1 and GL_MAX_GEOMETRY_SHADER_INVOCATIONS (32)");
                    }
                } else if !is_in && (l.name == "points" || l.name == "line_strip" || l.name == "triangle_strip") {
                    let output = GsOutput::parse(&l.name);
                    if self.gs.output_declared && Some(self.gs.output) != output {
                        return self.fail(line, "conflicting geometry shader output primitive declarations");
                    }
                    if let Some(o) = output {
                        self.gs.output = o;
                    }
                    self.gs.output_declared = true;
                } else if !is_in && l.name == "max_vertices" {
                    let v = l.value.as_ref().ok_or_else(|| CompileError::internal("Cannot read properties of undefined (reading 'kind')"))?;
                    let n = self.const_int(v, "max_vertices")?;
                    if self.gs.max_vertices_declared && self.gs.max_vertices != n {
                        return self.fail(line, "conflicting max_vertices declarations");
                    }
                    if n < 0 {
                        return self.fail(line, "max_vertices must not be negative");
                    }
                    if n > 256 {
                        return self.fail(line, "max_vertices exceeds GL_MAX_GEOMETRY_OUTPUT_VERTICES (256)");
                    }
                    self.gs.max_vertices = n;
                    self.gs.max_vertices_declared = true;
                } else if l.name == "stream" && !is_in {
                    // Default stream of the following output declarations.
                    let s = match &l.value {
                        Some(v) => self.const_int(v, "stream")?,
                        None => 0,
                    };
                    if s < 0 || s >= self.builtin_limit("gl_MaxVertexStreams") {
                        return self.fail(line, format!("stream {s} out of range"));
                    }
                    self.gs_out_stream = s;
                }
            }
        } else if stage == ShaderStage::TessControl && storage == Some(StorageQualifier::Out) {
            if let Some(n) = self.layout_value(q, "vertices")?.value() {
                if n <= 0 {
                    return self.fail(line, "layout(vertices) must be positive");
                }
                if n > 32 {
                    return self.fail(line, "layout(vertices) exceeds GL_MAX_PATCH_VERTICES (32)");
                }
                if self.tess_vertices_declared && self.tess.out_vertices != n {
                    return self.fail(line, "conflicting layout(vertices) declarations");
                }
                self.tess.out_vertices = n;
                self.tess_vertices_declared = true;
            }
        } else if stage == ShaderStage::TessEvaluation && storage == Some(StorageQualifier::In) {
            // Declarations of the primitive mode, spacing or vertex order (in any shader object of the stage) must agree.
            let kind_of = |n: &str| -> Option<&'static str> {
                if ["triangles", "quads", "isolines"].contains(&n) {
                    Some("primitive mode")
                } else if n.ends_with("_spacing") {
                    Some("spacing")
                } else if n == "cw" || n == "ccw" {
                    Some("vertex order")
                } else {
                    None
                }
            };
            for l in &q.layout {
                let Some(k) = kind_of(&l.name) else { continue };
                if let Some(prev) = self.tess_layout_decls.get(k) {
                    if *prev != l.name {
                        return self.fail(line, format!("conflicting tessellation {k} declarations ('{prev}' and '{}')", l.name));
                    }
                }
                self.tess_layout_decls.insert(k.to_string(), l.name.clone());
            }
            for l in &q.layout {
                match l.name.as_str() {
                    "triangles" | "quads" | "isolines" => {
                        if let Some(d) = TessDomain::parse(&l.name) {
                            self.tess.domain = d;
                        }
                        self.tess.domain_declared = true;
                    }
                    "equal_spacing" => self.tess.spacing = TessSpacing::Equal,
                    "fractional_even_spacing" => self.tess.spacing = TessSpacing::FractionalEven,
                    "fractional_odd_spacing" => self.tess.spacing = TessSpacing::FractionalOdd,
                    "cw" | "ccw" => {
                        if let Some(o) = TessOrder::parse(&l.name) {
                            self.tess.order = o;
                        }
                    }
                    "point_mode" => self.tess.point_mode = true,
                    _ => {}
                }
            }
        } else if storage == Some(StorageQualifier::In) && stage == ShaderStage::Fragment {
            if self.has_layout(q, "early_fragment_tests") {
                self.early_fragment_tests = true;
            }
            if self.has_layout(q, "inner_coverage") {
                if !self.extension_enabled("GL_INTEL_conservative_rasterization") {
                    return self.fail(line, "layout(inner_coverage) requires #extension GL_INTEL_conservative_rasterization");
                }
                self.inner_coverage = true;
            }
            if self.has_layout(q, "post_depth_coverage") {
                if !self.extension_enabled("GL_ARB_post_depth_coverage") && !self.extension_enabled("GL_INTEL_conservative_rasterization") {
                    return self.fail(line, "layout(post_depth_coverage) requires #extension GL_ARB_post_depth_coverage");
                }
                // gl_SampleMaskIn reflects the samples passing the depth / stencil tests, which therefore run early.
                self.post_depth_coverage = true;
                self.early_fragment_tests = true;
            }
        } else if storage == Some(StorageQualifier::In) && stage == ShaderStage::Vertex && self.has_layout(q, "num_views") {
            if !self.extension_enabled("GL_OVR_multiview") && !self.extension_enabled("GL_OVR_multiview2") {
                return self.fail(line, "layout(num_views) requires #extension GL_OVR_multiview");
            }
            let n = self.layout_value(q, "num_views")?.value().unwrap_or(0);
            let max_views = self.opts.constants.as_ref().and_then(|k| k.get("_maxViews")).copied().unwrap_or(6);
            if n < 1 || n > max_views {
                return self.fail(line, "layout(num_views) must be in [1, GL_MAX_VIEWS_OVR]");
            }
            if self.num_views.is_some_and(|v| v != n) {
                return self.fail(line, "conflicting layout(num_views) declarations");
            }
            self.num_views = Some(n);
        } else if storage == Some(StorageQualifier::Out) && stage == ShaderStage::Fragment {
            for l in &q.layout {
                let Some(bits) = blend_support_bit(&l.name) else { continue };
                // (Core in ESSL 3.20.)
                if !self.extension_enabled("GL_KHR_blend_equation_advanced") && self.es_version < 320 {
                    return self.fail(line, format!("layout({}) requires #extension GL_KHR_blend_equation_advanced", l.name));
                }
                self.blend_support |= bits;
            }
        } else if storage == Some(StorageQualifier::Uniform) || storage == Some(StorageQualifier::Buffer) {
            let storage_q = storage.unwrap_or(StorageQualifier::Uniform);
            for kind in ["sampler", "image"] {
                let bl = self.has_layout(q, &format!("bindless_{kind}"));
                let bd = self.has_layout(q, &format!("bound_{kind}"));
                if !bl && !bd {
                    continue;
                }
                if !self.bindless_mode() {
                    return self.fail(line, format!("layout({}_{kind}) requires #extension GL_ARB_bindless_texture", if bl { "bindless" } else { "bound" }));
                }
                if storage != Some(StorageQualifier::Uniform) {
                    return self.fail(line, format!("layout({}_{kind}) only qualifies uniforms", if bl { "bindless" } else { "bound" }));
                }
                let v = if bl && !bd {
                    Some(super::base_types::BindlessMode::Bindless)
                } else if !bl && bd {
                    Some(super::base_types::BindlessMode::Bound)
                } else {
                    None
                };
                let cur = if kind == "sampler" { self.bindless_defaults.sampler } else { self.bindless_defaults.image };
                if v.is_none() || (cur.is_some() && cur != v) {
                    return self.fail(line, format!("conflicting bindless_{kind} / bound_{kind} defaults"));
                }
                if kind == "sampler" {
                    self.bindless_defaults.sampler = v;
                } else {
                    self.bindless_defaults.image = v;
                }
            }
            self.check_block_availability(storage_q, line)?;
            // `layout(binding = b, offset = o) uniform;` is accepted with atomic counters, but only the `uniform atomic_uint`
            // form sets a counter default: later counters of binding b still start at the binding's next offset, as Mesa
            // (piglit arb_shader_atomic_counters active-counters).
            let ac_default = storage == Some(StorageQualifier::Uniform)
                && self.has_layout(q, "offset")
                && (self.extension_enabled("GL_ARB_shader_atomic_counters") || self.version >= 420);
            if ac_default {
                let binding = self.layout_value(q, "binding")?.value();
                if binding.is_none() {
                    return self.fail(line, "atomic counter default qualifiers require layout(binding = N)");
                }
                self.check_binding(binding, 1, BindingKind::Atomic, line)?;
                if let Some(offset) = self.layout_value(q, "offset")?.value() {
                    if offset % 4 != 0 {
                        return self.fail(line, "atomic counter offsets must be multiples of 4");
                    }
                }
                return Ok(());
            }
            if self.has_layout(q, "binding") {
                return self.fail(line, format!("layout(binding) cannot be a default '{}' qualifier", storage_q.as_str()));
            }
            let l = q.layout.iter().find(|x| ["std140", "std430", "shared", "packed"].contains(&x.name.as_str()));
            let hook = self.opts.hooks.as_ref().and_then(|h| h.block_layout.clone());
            if let (Some(l), Some(hook)) = (l, hook) {
                if let Some(msg) = hook(&l.name, if storage == Some(StorageQualifier::Buffer) { "buffer" } else { "uniform" }, self.es_version) {
                    if !msg.is_empty() {
                        return self.fail(line, msg);
                    }
                }
            }
            if let Some(l) = l {
                if storage == Some(StorageQualifier::Uniform) {
                    self.default_layout_names.uniform = l.name.clone();
                } else {
                    self.default_layout_names.buffer = l.name.clone();
                }
                let v = if l.name == "std430" { BlockLayout::Std430 } else { BlockLayout::Std140 };
                if storage == Some(StorageQualifier::Uniform) {
                    self.default_ubo_layout = v;
                } else {
                    self.default_ssbo_layout = v;
                }
            }
            if let Some(major) = self.major_qualifier(q) {
                if storage == Some(StorageQualifier::Uniform) {
                    self.default_ubo_row_major = major;
                } else {
                    self.default_ssbo_row_major = major;
                }
            }
        }
        Ok(())
    }
}
