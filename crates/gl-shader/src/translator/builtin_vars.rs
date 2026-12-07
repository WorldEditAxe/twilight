//! Translator: built-in variables and compatibility-profile built-ins. Ports `src/glsl/translator/builtin-vars.ts`.
#![allow(dead_code)]

use std::rc::Rc;
use std::sync::LazyLock;

use regex::Regex;

use crate::compat::{
    compat_constant, is_legacy_color_varying,
};
use crate::consteval::{ConstScalar, ConstVal};
use crate::error::{CompileError, Result};
use crate::names::wgsl_field_name;
use crate::subgroup::{subgroup_extension_enabled, subgroup_mask};
use crate::types::{vec, GType, ScalarKind, StructField, StructType, BOOL, FLOAT, INT, UINT, UINT64};

use super::base::Translator;
use super::base_types::DerivativeGroup;
use super::stage_types::{
    builtin_constant_default, InterfaceVar, InterpolationKind, ShaderStage, MAX_PATCH_VERTICES,
};
use super::symbols::{
    is_es_sample_variable, legacy_per_vertex, Dir, Storage, Sym, VarSym, EV, PER_VERTEX_MEMBERS,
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
    /// `decl` of builtinVariable: declare the private variable of a built-in on first use.
    #[allow(clippy::too_many_arguments)]
    fn bv_decl(&mut self, name: &str, line: i64, code: &str, ty: GType, out: bool, init: Option<&str>, space: &str) -> Result<EV> {
        // A redeclared gl_PerVertex output block only provides the members it lists (GLSL 4.60 section 7.1.1).
        if out && line >= 0 && PER_VERTEX_MEMBERS.contains(&name) {
            if let Some(pv) = self.per_vertex_redeclared.get(&Dir::Out) {
                if !pv.contains(name) {
                    return self.fail(line, format!("'{name}' is not a member of the redeclared gl_PerVertex block"));
                }
            }
        }
        if self.lookup(name).is_none() {
            let init_s = match init {
                Some(i) if !i.is_empty() => format!(" = {i}"),
                _ => String::new(),
            };
            let wt = self.wgsl_type(&ty)?;
            self.globals.push(format!("var<{space}> {code}: {wt}{init_s};"));
            let mut sym = VarSym::new(name, ty.clone(), Storage::Builtin, code);
            sym.readonly = !out;
            self.scopes[0].syms.insert(name.to_string(), Sym::Var(sym.into_ref()));
        }
        if out {
            self.builtin_outputs.insert(name.to_string());
        } else {
            self.builtin_inputs.insert(name.to_string());
        }
        let mut ev = EV::new(code, ty);
        ev.lvalue = out;
        ev.simple = true;
        ev.root = self.scopes[0].syms.get(name).and_then(|s| s.as_var().cloned());
        Ok(ev)
    }

    fn bv_constant(&self, code: String, ty: GType, value: &[i64]) -> EV {
        let mut ev = EV::new(code, ty.clone());
        ev.simple = true;
        ev.const_val = Some(ConstVal { ty, v: value.iter().map(|v| ConstScalar::Num(*v as f64)).collect() });
        ev
    }

    /// The gl_PerVertex structure of tessellation shaders (declared on first use).
    fn tess_per_vertex_type(&mut self, legacy_members: &[(&'static str, GType)]) -> Result<Rc<StructType>> {
        if !self.structs.contains_key("gl_PerVertex") {
            let mut fields = vec![
                StructField { name: "gl_Position".into(), ty: v4(), precision: None },
                StructField { name: "gl_PointSize".into(), ty: FLOAT, precision: None },
                StructField { name: "gl_ClipDistance".into(), ty: arr(FLOAT, 8), precision: None },
                StructField { name: "gl_CullDistance".into(), ty: arr(FLOAT, 8), precision: None },
            ];
            let mut wgsl = "struct gl_PerVertex {\n  gl_Position: vec4<f32>,\n  gl_PointSize: f32,\n  gl_ClipDistance: array<f32, 8>,\n  gl_CullDistance: array<f32, 8>,\n".to_string();
            for (f, t) in legacy_members {
                fields.push(StructField { name: f.to_string(), ty: t.clone(), precision: None });
                wgsl.push_str(&format!("  {f}: {},\n", self.wgsl_type(t)?));
            }
            self.structs.insert("gl_PerVertex".to_string(), Rc::new(StructType { name: "gl_PerVertex".to_string(), fields }));
            self.struct_defs.push(format!("{wgsl}}}"));
        }
        self.structs.get("gl_PerVertex").cloned().ok_or_else(|| CompileError::internal("gl_PerVertex missing"))
    }

    /// Interface entries of the legacy members of gl_in[] / gl_out[] (per-vertex, matched by name).
    fn legacy_io_members(&mut self, members: &[(&'static str, GType)], dir: Dir, array: &str) {
        for (f, t) in members {
            if *f == "gl_TexCoord" {
                for i in 0..8 {
                    self.legacy_io_add(dir, &format!("gl_TexCoord[{i}]"), &format!("{array}[$k].gl_TexCoord[{i}]"), v4());
                }
            } else {
                self.legacy_io_add(dir, f, &format!("{array}[$k].{f}"), t.clone());
            }
        }
    }

    pub(crate) fn legacy_io_add(&mut self, dir: Dir, n: &str, acc: &str, ty: GType) {
        let mut iv = InterfaceVar::new(n, ty, None, acc, InterpolationKind::Perspective);
        iv.per_vertex = true;
        iv.legacy = true;
        iv.legacy_color = is_legacy_color_varying(n);
        iv.referenced = true;
        iv.legacy_qualifier = Some("default".to_string());
        let r = iv.into_ref();
        if dir == Dir::In {
            self.inputs.push(r);
        } else {
            self.outputs.push(r);
        }
    }

    /// The value of built-in variable `name` of this stage, or None when it is not one (declared on first use).
    pub(crate) fn builtin_variable(&mut self, name: &str, line: i64) -> Result<Option<EV>> {
        let st = self.stage;
        // ESSL 1.00 GL_EXT_frag_depth: gl_FragDepthEXT is gl_FragDepth.
        if name == "gl_FragDepthEXT" {
            if self.es_version != 100 || st != ShaderStage::Fragment || !self.es_ext_enabled.contains("GL_EXT_frag_depth") {
                return Ok(None);
            }
            self.frag_depth_ext = true;
            let r = self.builtin_variable("gl_FragDepth", line);
            self.frag_depth_ext = false;
            return r;
        }
        if self.es_version != 0
            && (name == "gl_ClipDistance" || name == "gl_CullDistance")
            && !self.es_ext_enabled.contains("GL_ANGLE_clip_cull_distance")
            && !self.es_ext_enabled.contains("GL_EXT_clip_cull_distance")
        {
            return Ok(None);
        }
        if name == "gl_CullDistance" && st != ShaderStage::Compute && st != ShaderStage::TessControl && !self.cull_distance_available() {
            return Ok(None);
        }
        // ESSL 3.00 / 3.10: the sample variables are only declared with GL_OES_sample_variables enabled (core in ESSL 3.20).
        if self.es_version != 0 && self.es_version < 320 && is_es_sample_variable(name) && !self.es_ext_enabled.contains("GL_OES_sample_variables") {
            return Ok(None);
        }
        if builtin_constant_default(name).is_some() {
            let v = self.builtin_limit(name);
            return Ok(Some(self.bv_constant(format!("{v}i"), INT, &[v])));
        }
        if self.compat {
            if let Some(c) = compat_constant(name) {
                return Ok(Some(self.bv_constant(format!("{c}i"), INT, &[c])));
            }
            if let Some(c) = self.compat_builtin(name, line)? {
                return Ok(Some(c));
            }
        }
        if name.starts_with("gl_SubGroup") && RE_SUBGROUP_ARB.is_match(name) && self.extension_enabled("GL_ARB_shader_ballot") {
            // GL_ARB_shader_ballot on WGSL subgroups: the invocation index and the subgroup size are entry point builtins
            // (subgroup_invocation_id / subgroup_size, assigned to these privates by every compute and fragment entry; vertex
            // stages using them run as compute passes), the masks are computed from them.
            let alone = self.opts.features.no_subgroups;
            if !alone {
                self.use_subgroups();
            }
            let priv_ = |s: &Translator, n: &str| -> EV {
                let mut ev = EV::new(n, UINT);
                ev.simple = true;
                ev.root = s.scopes[0].syms.get(n).and_then(|x| x.as_var().cloned());
                ev
            };
            // (A device without subgroups: every invocation is a subgroup of its own.)
            let (inv, size) = if alone { (EV::new("0u", UINT), EV::new("1u", UINT)) } else { (priv_(self, "gl_SubGroupInvocationARB"), priv_(self, "gl_SubGroupSizeARB")) };
            if name == "gl_SubGroupInvocationARB" {
                return Ok(Some(inv));
            }
            if name == "gl_SubGroupSizeARB" {
                let mut s = size;
                s.lvalue = false;
                return Ok(Some(s));
            }
            let low = self.helper(
                "_w_sglow",
                "fn _w_sglow(n: u32) -> vec2<u32> {\n  if (n >= 64u) { return vec2<u32>(0xffffffffu, 0xffffffffu); }\n  if (n >= 32u) { return vec2<u32>(0xffffffffu, (1u << (n - 32u)) - 1u); }\n  return vec2<u32>((1u << n) - 1u, 0u);\n}",
            );
            let i = &inv.code;
            let code = if name == "gl_SubGroupLtMaskARB" {
                format!("{low}({i})")
            } else if name == "gl_SubGroupLeMaskARB" {
                format!("{low}({i} + 1u)")
            } else if name == "gl_SubGroupEqMaskARB" {
                format!("({low}({i} + 1u) ^ {low}({i}))")
            } else if name == "gl_SubGroupGeMaskARB" {
                format!("({low}({}) & ~{low}({i}))", size.code)
            } else {
                format!("({low}({}) & ~{low}({i} + 1u))", size.code)
            };
            return Ok(Some(EV::new(code, UINT64)));
        }
        if name.contains("ubgroup") && RE_SUBGROUP_KHR.is_match(name) {
            // GL_KHR_shader_subgroup: the ARB_shader_ballot privates (subgroup_invocation_id / subgroup_size).
            let mask = name.ends_with("Mask");
            if !subgroup_extension_enabled(self, if mask { "GL_KHR_shader_subgroup_ballot" } else { "GL_KHR_shader_subgroup_basic" }) {
                return Ok(None);
            }
            // (On a device without subgroups a subgroup is its one invocation.)
            if crate::subgroup::single_invocation_subgroups() || self.opts.features.no_subgroups {
                let uvec4 = vec(ScalarKind::Uint, 4);
                return Ok(Some(match name {
                    "gl_SubgroupSize" => EV::new("1u", UINT),
                    "gl_SubgroupInvocationID" => EV::new("0u", UINT),
                    "gl_SubgroupEqMask" | "gl_SubgroupGeMask" | "gl_SubgroupLeMask" => EV::new("vec4<u32>(1u, 0u, 0u, 0u)", uvec4),
                    "gl_SubgroupGtMask" | "gl_SubgroupLtMask" => EV::new("vec4<u32>(0u)", uvec4),
                    "gl_SubgroupID" if self.stage == ShaderStage::Compute => {
                        let local = self.builtin_variable("gl_LocalInvocationIndex", line)?.map(|e| e.code).unwrap_or_default();
                        EV::new(local, UINT)
                    }
                    _ if self.stage == ShaderStage::Compute => {
                        self.builtin_inputs.insert("_w_wginv".to_string());
                        EV::new("_w_wginv", UINT)
                    }
                    _ => return Ok(None),
                }));
            }
            // (Emulated subgroups have a size that is a constant.)
            let size = if self.sg_emulated() {
                self.sg_emu_lib();
                "4u"
            } else {
                self.use_subgroups();
                "gl_SubGroupSizeARB"
            };
            let inv = "gl_SubGroupInvocationARB";
            if mask {
                return Ok(Some(EV::new(subgroup_mask(self, name, inv, size)?, vec(ScalarKind::Uint, 4))));
            }
            if name == "gl_SubgroupSize" {
                return Ok(Some(EV::new(size, UINT)));
            }
            if name == "gl_SubgroupInvocationID" {
                return Ok(Some(EV::new(inv, UINT)));
            }
            // Compute shaders: subgroups of consecutive local invocation indices.
            if self.stage != ShaderStage::Compute {
                return Ok(None);
            }
            let mut local = self.builtin_variable("gl_LocalInvocationIndex", line)?.map(|e| e.code).unwrap_or_default();
            // A quads derivative group lays the invocations out in 2x2 quads (the Vulkan linker numbers them so): the subgroups are
            // the consecutive invocations of the hardware's order.
            if self.vulkan_env() && self.derivative_group == Some(DerivativeGroup::Quads) {
                self.builtin_inputs.insert("_w_hwix".to_string());
                local = "_w_hwix".to_string();
            }
            if name == "gl_SubgroupID" {
                return Ok(Some(EV::new(format!("({local} / {size})"), UINT)));
            }
            self.builtin_inputs.insert("_w_wginv".to_string());
            return Ok(Some(EV::new(format!("((_w_wginv + {size} - 1u) / {size})"), UINT)));
        }
        if name == "gl_DepthRange" {
            // Uniform state from the per-draw header (b.x = near, b.y = far; every stage, compute included).
            if !self.structs.contains_key("gl_DepthRangeParameters") {
                let t = Rc::new(StructType {
                    name: "gl_DepthRangeParameters".to_string(),
                    fields: ["near", "far", "diff"].iter().map(|n| StructField { name: n.to_string(), ty: FLOAT, precision: None }).collect(),
                });
                self.structs.insert(t.name.clone(), t.clone());
                let wn = self.struct_wgsl_name(&t.name);
                let fl: Vec<String> = t.fields.iter().map(|f| format!("  {}: f32,", wgsl_field_name(&f.name))).collect();
                self.struct_defs.push(format!("struct {wn} {{\n{}\n}}", fl.join("\n")));
            }
            self.uses_default_block = true;
            // Compatibility profile: reported as the active built-in uniforms gl_DepthRange.near/far/diff (piglit getuniform-03).
            if self.compat {
                self.used_resources.insert("builtin:gl_DepthRange".to_string());
            }
            let wn = self.struct_wgsl_name("gl_DepthRangeParameters");
            let ty = self.structs.get("gl_DepthRangeParameters").cloned().map(GType::Struct).unwrap_or(GType::Void);
            return Ok(Some(EV::new(format!("{wn}(_u._w_hdr.b.x, _u._w_hdr.b.y, _u._w_hdr.b.y - _u._w_hdr.b.x)"), ty)));
        }
        if name == "gl_MaxComputeWorkGroupSize" || name == "gl_MaxComputeWorkGroupCount" {
            let def: [i64; 3] = if name == "gl_MaxComputeWorkGroupSize" { [1024, 1024, 64] } else { [65535, 65535, 65535] };
            let v: Vec<i64> = ["X", "Y", "Z"]
                .iter()
                .enumerate()
                .map(|(i, c)| self.opts.constants.as_ref().and_then(|k| k.get(&format!("{name}{c}"))).copied().unwrap_or(def[i]))
                .collect();
            let code = format!("vec3<i32>({})", v.iter().map(|x| format!("{x}i")).collect::<Vec<_>>().join(", "));
            return Ok(Some(self.bv_constant(code, vec(ScalarKind::Int, 3), &v)));
        }
        // EXT_fragment_shading_rate_primitive: written by the last pre-rasterization stage, read (from the
        // provoking vertex) by the fragment stage as a flat varying (see withPrimitiveShadingRate).
        if name == "gl_PrimitiveShadingRateEXT" && matches!(st, ShaderStage::Vertex | ShaderStage::TessEvaluation | ShaderStage::Geometry) {
            let ev = self.bv_decl(name, line, name, INT, true, None, "private")?;
            if !self.outputs.iter().any(|o| o.borrow().name == name) {
                let mut iv = InterfaceVar::new(name, INT, None, ev.code.clone(), InterpolationKind::Flat);
                iv.referenced = true;
                self.outputs.push(iv.into_ref());
            }
            return Ok(Some(ev));
        }
        if name == "gl_ShadingRateEXT" && st == ShaderStage::Fragment {
            return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?));
        }
        // OVR_multiview(2): the view index, from the draw header (each view is its own pass).
        if name == "gl_ViewID_OVR"
            && st != ShaderStage::Compute
            && (self.extension_enabled("GL_OVR_multiview") || self.extension_enabled("GL_OVR_multiview2"))
        {
            self.uses_default_block = true;
            return Ok(Some(EV::new("u32((_u._w_hdr.a.w >> 24u) & 15i)", UINT)));
        }
        // Framebuffer fetch built-ins of the fragment stage (read-only; the linker loads them from the snapshot of the
        // framebuffer, see fbFetch): gl_LastFragData (EXT_shader_framebuffer_fetch(_non_coherent), ESSL 1.00 and desktop
        // GLSL before 1.30), gl_LastFragDepthARM / gl_LastFragStencilARM (ARM_shader_framebuffer_fetch_depth_stencil).
        // The built-in array of GL_EXT_shader_framebuffer_fetch; GL_EXT_shader_framebuffer_fetch_non_coherent only provides
        // it once redeclared with layout(noncoherent) (the redeclaration, see global_var_decl, sets its coherence).
        let coherent_fetch = self.extension_enabled("GL_EXT_shader_framebuffer_fetch");
        if st == ShaderStage::Fragment
            && name == "gl_LastFragData"
            && (if self.es_version != 0 { self.es_version < 300 } else { self.version < 130 })
            && (self.last_frag_data_redecl.is_some() || coherent_fetch)
        {
            let mut f = self.fb_fetch.unwrap_or_default();
            f.coherent = f.coherent || self.last_frag_data_redecl.unwrap_or(coherent_fetch);
            f.last_frag_data = true;
            self.fb_fetch = Some(f);
            self.uses_default_block = true;
            let mut ev = self.bv_decl(name, line, name, arr(v4(), 8), false, None, "private")?;
            ev.lvalue = false;
            return Ok(Some(ev));
        }
        if st == ShaderStage::Fragment
            && (name == "gl_LastFragDepthARM" || name == "gl_LastFragStencilARM")
            && self.extension_enabled("GL_ARM_shader_framebuffer_fetch_depth_stencil")
        {
            let depth = name == "gl_LastFragDepthARM";
            let mut f = self.fb_fetch.unwrap_or_default();
            f.coherent = true;
            if depth {
                f.depth = true;
            } else {
                f.stencil = true;
            }
            self.fb_fetch = Some(f);
            self.uses_default_block = true;
            let mut ev = self.bv_decl(name, line, name, if depth { FLOAT } else { INT }, false, None, "private")?;
            ev.lvalue = false;
            return Ok(Some(ev));
        }
        // ARB_shader_viewport_layer_array (AMD_vertex_shader_layer / _viewport_index: vertex shaders): gl_Layer and
        // gl_ViewportIndex written by the vertex or tessellation evaluation stage (see stageEpilogue in the linker).
        if (name == "gl_Layer" || name == "gl_ViewportIndex")
            && (st == ShaderStage::Vertex || st == ShaderStage::TessEvaluation)
            && (self.extension_enabled("GL_ARB_shader_viewport_layer_array")
                || self.extension_enabled("GL_NV_viewport_array2")
                || (st == ShaderStage::Vertex
                    && self.extension_enabled(if name == "gl_Layer" { "GL_AMD_vertex_shader_layer" } else { "GL_AMD_vertex_shader_viewport_index" })))
        {
            self.uses_default_block = true;
            return Ok(Some(self.bv_decl(name, line, name, INT, true, None, "private")?));
        }
        // NV_viewport_array2: the viewports a primitive is broadcast to (one pass per viewport, see stageEpilogue).
        if name == "gl_ViewportMask" && st == ShaderStage::TessControl && self.extension_enabled("GL_NV_viewport_array2") {
            return Ok(Some(self.bv_decl(name, line, name, arr(INT, 1), true, Some("array<i32, 1>(0i)"), "private")?));
        }
        if name == "gl_ViewportMask"
            && matches!(st, ShaderStage::Vertex | ShaderStage::TessEvaluation | ShaderStage::Geometry)
            && self.extension_enabled("GL_NV_viewport_array2")
        {
            self.uses_default_block = true;
            return Ok(Some(self.bv_decl(name, line, name, arr(INT, 1), true, Some("array<i32, 1>(0i)"), "private")?));
        }
        // A tessellation control shader may redeclare gl_Layer viewport_relative (NV_viewport_array2): a plain variable.
        if name == "gl_Layer" && st == ShaderStage::TessControl && self.layer_layout.is_some() {
            return Ok(Some(self.bv_decl(name, line, name, INT, true, None, "private")?));
        }
        match st {
            ShaderStage::Vertex => match name {
                "gl_VertexID" | "gl_VertexIndex" => return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?)),
                "gl_InstanceID" | "gl_InstanceIndex" => {
                    self.uses_default_block = true;
                    return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?));
                }
                "gl_BaseVertex" | "gl_BaseInstance" | "gl_DrawID" => {
                    self.uses_default_block = true;
                    return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?));
                }
                // GL_ARB_shader_draw_parameters spellings.
                "gl_BaseVertexARB" | "gl_BaseInstanceARB" | "gl_DrawIDARB" => return self.builtin_variable(&name[..name.len() - 3], line),
                // GL_ARB_draw_instanced spelling.
                "gl_InstanceIDARB" => {
                    if self.extension_enabled("GL_ARB_draw_instanced") {
                        return self.builtin_variable("gl_InstanceID", line);
                    }
                }
                // GL_EXT_draw_instanced spelling (ESSL 1.00 and 3.00+).
                "gl_InstanceIDEXT" => {
                    if self.extension_enabled("GL_EXT_draw_instanced") {
                        return self.builtin_variable("gl_InstanceID", line);
                    }
                }
                "gl_Position" => return Ok(Some(self.bv_decl(name, line, name, v4(), true, None, "private")?)),
                "gl_PointSize" => return Ok(Some(self.bv_decl(name, line, name, FLOAT, true, None, "private")?)),
                "gl_ClipDistance" => {
                    // With the clip-distances feature this maps to the builtin; otherwise it is emulated with
                    // varyings and fragment discard.
                    if self.opts.features.clip_distances {
                        self.enables.insert("clip_distances".to_string());
                    }
                    return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 8), true, Some(CLIP_INIT), "private")?));
                }
                // Emulated: primitives with a negative distance at every vertex are culled before rasterization.
                "gl_CullDistance" => return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 8), true, Some(CLIP_INIT), "private")?)),
                _ => {}
            },
            ShaderStage::Fragment => match name {
                "gl_FragCoord" => return Ok(Some(self.bv_decl(name, line, name, v4(), false, None, "private")?)),
                "gl_FrontFacing" => return Ok(Some(self.bv_decl(name, line, name, BOOL, false, None, "private")?)),
                "gl_PointCoord" => {
                    return Ok(Some(self.bv_decl(name, line, name, vec(ScalarKind::Float, 2), false, Some("vec2<f32>(0.5f, 0.5f)"), "private")?))
                }
                "gl_SampleID" => return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?)),
                "gl_NumSamples" => {
                    self.uses_default_block = true;
                    return Ok(Some(EV::new("max(i32(abs(_u._w_hdr.d.x)), 1i)", INT)));
                }
                "gl_SamplePosition" => {
                    self.uses_default_block = true;
                    return Ok(Some(self.bv_decl(name, line, name, vec(ScalarKind::Float, 2), false, Some("vec2<f32>(0.5f, 0.5f)"), "private")?));
                }
                "gl_SampleMaskIn" => return Ok(Some(self.bv_decl(name, line, name, arr(INT, 1), false, None, "private")?)),
                "gl_PrimitiveID" => {
                    if self.opts.features.primitive_index {
                        self.enables.insert("primitive_index".to_string());
                    }
                    return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?));
                }
                // The pass's layer / viewport (geometry shader emulation draws one pass per layer / viewport): draw header.
                "gl_Layer" | "gl_ViewportIndex" => {
                    self.uses_default_block = true;
                    return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?));
                }
                "gl_HelperInvocation" => return Ok(Some(self.bv_decl(name, line, name, BOOL, false, None, "private")?)),
                // Interpolated clip distances written by the vertex stage.
                "gl_ClipDistance" | "gl_CullDistance" => return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 8), false, None, "private")?)),
                "gl_FragDepth" => {
                    // ESSL 1.00 has no gl_FragDepth (only gl_FragDepthEXT with EXT_frag_depth).
                    if self.es_version == 100 && !self.frag_depth_ext {
                        return Ok(None);
                    }
                    self.writes_frag_depth = true;
                    self.frag_depth_use_units.insert(self.unit_index);
                    return Ok(Some(self.bv_decl(name, line, name, FLOAT, true, None, "private")?));
                }
                "gl_SampleMask" => return Ok(Some(self.bv_decl(name, line, name, arr(INT, 1), true, None, "private")?)),
                // ARB / AMD_shader_stencil_export: the stencil reference of the fragment (one pass per stencil bit discards
                // the fragments whose reference has the bit clear, see the linker's stencilExportBit).
                "gl_FragStencilRefARB" | "gl_FragStencilRefAMD" => {
                    if !self.extension_enabled(if name == "gl_FragStencilRefARB" { "GL_ARB_shader_stencil_export" } else { "GL_AMD_shader_stencil_export" }) {
                        return Ok(None);
                    }
                    return Ok(Some(self.bv_decl(name, line, name, INT, true, None, "private")?));
                }
                "gl_SecondaryFragColorEXT" | "gl_SecondaryFragDataEXT" => {
                    if self.es_version != 100 || !self.extension_enabled("GL_EXT_blend_func_extended") {
                        return Ok(None);
                    }
                    let ty = if name == "gl_SecondaryFragDataEXT" { arr(v4(), 1) } else { v4() };
                    return Ok(Some(self.bv_decl(name, line, name, ty, true, None, "private")?));
                }
                "gl_FragColor" => return Ok(Some(self.bv_decl(name, line, name, v4(), true, None, "private")?)),
                // (ESSL 1.00: gl_MaxDrawBuffers elements, so that constant indices beyond them are errors.)
                "gl_FragData" => {
                    let n = if self.es_version == 100 {
                        let m = self.builtin_constant("gl_MaxDrawBuffers");
                        1.max(if m == 0 { 8 } else { m })
                    } else {
                        8
                    };
                    return Ok(Some(self.bv_decl(name, line, name, arr(v4(), n), true, None, "private")?));
                }
                _ => {}
            },
            ShaderStage::TessControl | ShaderStage::TessEvaluation => {
                // GLSL 1.50 compatibility §7.1: gl_PerVertex also has the legacy varyings (fed by / feeding the
                // adjacent stages' variables of the same name).
                let legacy_members: Vec<(&'static str, GType)> = if self.compat { legacy_per_vertex() } else { Vec::new() };
                let tc = st == ShaderStage::TessControl;
                match name {
                    "gl_in" => {
                        let t = self.tess_per_vertex_type(&legacy_members)?;
                        self.legacy_io_members(&legacy_members, Dir::In, "gl_in");
                        return Ok(Some(self.bv_decl(name, line, name, arr(GType::Struct(t), MAX_PATCH_VERTICES), false, None, "private")?));
                    }
                    "gl_PatchVerticesIn" | "gl_PrimitiveID" => return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?)),
                    "gl_InvocationID" => {
                        if tc {
                            return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?));
                        }
                    }
                    "gl_TessCoord" => {
                        if !tc {
                            return Ok(Some(self.bv_decl(name, line, name, vec(ScalarKind::Float, 3), false, None, "private")?));
                        }
                    }
                    "gl_out" => {
                        if tc {
                            // layout(vertices) may come from another shader object of the stage (the linker requires one): a
                            // shader compiled alone sizes gl_out with the maximum.
                            let t = self.tess_per_vertex_type(&legacy_members)?;
                            self.legacy_io_members(&legacy_members, Dir::Out, "gl_out");
                            let n = if self.tess.out_vertices != 0 { self.tess.out_vertices } else { MAX_PATCH_VERTICES };
                            return Ok(Some(self.bv_decl(name, line, name, arr(GType::Struct(t), n), true, None, "workgroup")?));
                        }
                    }
                    "gl_TessLevelOuter" => {
                        return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 4), tc, None, if tc { "workgroup" } else { "private" })?))
                    }
                    "gl_TessLevelInner" => {
                        return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 2), tc, None, if tc { "workgroup" } else { "private" })?))
                    }
                    // ESSL 3.20 / EXT_primitive_bounding_box: the patch's bounding box (a hint: written, never used).
                    "gl_BoundingBox" | "gl_BoundingBoxEXT" | "gl_BoundingBoxOES" => {
                        if tc && self.es_version != 0 {
                            return Ok(Some(self.bv_decl(name, line, name, arr(v4(), 2), true, None, "workgroup")?));
                        }
                    }
                    "gl_Position" => {
                        if !tc {
                            return Ok(Some(self.bv_decl(name, line, name, v4(), true, None, "private")?));
                        }
                    }
                    "gl_PointSize" => {
                        if !tc {
                            return Ok(Some(self.bv_decl(name, line, name, FLOAT, true, None, "private")?));
                        }
                    }
                    "gl_ClipDistance" => {
                        if !tc {
                            if self.opts.features.clip_distances {
                                self.enables.insert("clip_distances".to_string());
                            }
                            return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 8), true, Some(CLIP_INIT), "private")?));
                        }
                    }
                    "gl_CullDistance" => {
                        if !tc {
                            return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 8), true, Some(CLIP_INIT), "private")?));
                        }
                    }
                    _ => {}
                }
            }
            ShaderStage::Geometry => match name {
                "gl_in" => {
                    if !self.structs.contains_key("gl_PerVertex") {
                        let mut fields = vec![
                            StructField { name: "gl_Position".into(), ty: v4(), precision: None },
                            StructField { name: "gl_PointSize".into(), ty: FLOAT, precision: None },
                            StructField { name: "gl_ClipDistance".into(), ty: arr(FLOAT, 8), precision: None },
                            StructField { name: "gl_CullDistance".into(), ty: arr(FLOAT, 8), precision: None },
                        ];
                        let mut wgsl = "struct gl_PerVertex {\n  gl_Position: vec4<f32>,\n  gl_PointSize: f32,\n  gl_ClipDistance: array<f32, 8>,\n  gl_CullDistance: array<f32, 8>,\n".to_string();
                        if self.compat {
                            for (f, t) in legacy_per_vertex() {
                                fields.push(StructField { name: f.to_string(), ty: t.clone(), precision: None });
                                wgsl.push_str(&format!("  {f}: {},\n", self.wgsl_type(&t)?));
                            }
                            self.legacy_per_vertex_interface(Dir::In, "gl_in")?;
                        }
                        self.structs.insert("gl_PerVertex".to_string(), Rc::new(StructType { name: "gl_PerVertex".to_string(), fields }));
                        self.struct_defs.push(format!("{wgsl}}}"));
                    }
                    // ARB_geometry_shader4 shader objects compiled alone (the input primitive is a program parameter): constant
                    // vertex indices are checked when the program links ("A link error will occur in these cases").
                    let gs4_open = self.gs_declared_verts.is_none() && self.geometry_shader4();
                    let pv = self.structs.get("gl_PerVertex").cloned().ok_or_else(|| CompileError::internal("gl_PerVertex missing"))?;
                    let n = if gs4_open { self.gs_first_input_size.unwrap_or(64) } else { self.gs.verts };
                    return Ok(Some(self.bv_decl(name, line, name, arr(GType::Struct(pv), n), false, None, "private")?));
                }
                "gl_PrimitiveIDIn" | "gl_InvocationID" => return Ok(Some(self.bv_decl(name, line, name, INT, false, None, "private")?)),
                "gl_Position" => return Ok(Some(self.bv_decl(name, line, name, v4(), true, None, "private")?)),
                "gl_PointSize" => return Ok(Some(self.bv_decl(name, line, name, FLOAT, true, None, "private")?)),
                "gl_ClipDistance" | "gl_CullDistance" => {
                    return Ok(Some(self.bv_decl(name, line, name, arr(FLOAT, 8), true, Some(CLIP_INIT), "private")?))
                }
                "gl_Layer" | "gl_ViewportIndex" | "gl_PrimitiveID" => return Ok(Some(self.bv_decl(name, line, name, INT, true, None, "private")?)),
                _ => {}
            },
            ShaderStage::Compute => {
                let u3 = vec(ScalarKind::Uint, 3);
                match name {
                    "gl_NumWorkGroups" | "gl_WorkGroupID" => {
                        if self.uniform_params.iter().any(|p| p == name) {
                            self.builtin_inputs.insert(name.to_string());
                            let mut ev = EV::new(name, u3);
                            ev.simple = true;
                            return Ok(Some(ev));
                        }
                        return Ok(Some(self.bv_decl(name, line, name, u3, false, None, "private")?));
                    }
                    "gl_LocalInvocationID" | "gl_GlobalInvocationID" => return Ok(Some(self.bv_decl(name, line, name, u3, false, None, "private")?)),
                    "gl_LocalInvocationIndex" => return Ok(Some(self.bv_decl(name, line, name, UINT, false, None, "private")?)),
                    "gl_LocalGroupSizeARB" => {
                        // GL_ARB_compute_variable_group_size: gl_WorkGroupSize, or the dispatched size (_w_lgs, set by the module).
                        if !self.extension_enabled("GL_ARB_compute_variable_group_size") {
                            return Ok(None);
                        }
                        if self.variable_group_size {
                            let mut ev = EV::new("_w_lgs", u3);
                            ev.simple = true;
                            return Ok(Some(ev));
                        }
                        let [x, y, z] = self.workgroup_size;
                        return Ok(Some(self.bv_constant(format!("vec3<u32>({x}u, {y}u, {z}u)"), u3, &[x, y, z])));
                    }
                    "gl_WorkGroupSize" => {
                        // GLSL 4.60 section 7.1.6: using gl_WorkGroupSize before the local size is declared is an error.
                        if !self.workgroup_size_declared {
                            return self.fail(line, "gl_WorkGroupSize is used before the local work group size is declared");
                        }
                        let [x, y, z] = self.workgroup_size;
                        return Ok(Some(self.bv_constant(format!("vec3<u32>({x}u, {y}u, {z}u)"), u3, &[x, y, z])));
                    }
                    _ => {}
                }
            }
        }
        Ok(None)
    }
}
