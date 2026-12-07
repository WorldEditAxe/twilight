//! Globals and resources: global variables, builtins, interfaces. Ports `src/spirv/frontend/globals.ts` (first half;
//! blocks, uniform constants and opaque handles are in `globals_blocks.rs`).
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::linker::io::{gl_type_enum, io_leaves};
use crate::spirv::spirv::{BuiltIn, Decoration, StorageClass as SC};
use crate::translator::stage_types::{
    AtomicCounterDecl, AtomicCounterResource, InterfaceVar, InterpolationKind, MeshStage, ShaderStage, SpirvEnv, XfbItem, XfbVarying, MAX_PATCH_VERTICES,
};
use crate::types::{contains_double, round_up, vec, GType, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;

/// `builtinInfo` result.
pub(crate) struct BuiltinInfo {
    pub name: &'static str,
    pub ty: GType,
    pub wgsl: &'static str,
    pub init: Option<&'static str>,
    pub workgroup: bool,
}

const ONES: &str = "array<f32, 8>(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)";

/// The words of `gl_SampleMaskIn` and `gl_SampleMask` (`maxSampleMaskWords`): the samples of a fragment of four pixels of a 64-sample
/// image (`VK_KHR_fragment_shading_rate`). A module that declares fewer sees its first ones (see `Rep::Alen`), and the output starts
/// with every sample covered.
pub const SAMPLE_MASK_WORDS: i64 = 8;
const SAMPLE_MASK_ONES: &str = "array<i32, 8>(-1i, -1i, -1i, -1i, -1i, -1i, -1i, -1i)";

fn arr(of: GType, n: i64) -> GType {
    GType::Array(Rc::new(of), n)
}

impl SpirvFrontend {
    // ===========================================================================
    // Globals and resources

    pub(crate) fn var_name(&self, id: u32, hint: &str) -> String {
        let s = sanitize(self.names.get(&id).map(|s| s.as_str()));
        format!("{}_{id}", if s.is_empty() { hint } else { &s })
    }

    pub(crate) fn declare_global(&mut self, g: &Global) -> R<()> {
        if self.declare_heap(g)? {
            return Ok(());
        }
        match g.sc {
            SC::Input | SC::Output => self.declare_interface(g),
            SC::TaskPayloadWorkgroupEXT => self.declare_task_payload(g),
            SC::Uniform | SC::StorageBuffer => self.declare_block(g),
            SC::UniformConstant | SC::TileImageEXT => self.declare_uniform_constant(g),
            SC::Workgroup if self.wg_in_buffer() => self.declare_workgroup_in_buffer(g),
            SC::Workgroup if self.is_explicit_workgroup(g) => self.declare_workgroup_view(g),
            SC::Workgroup if self.wg_mode => self.declare_workgroup_raw(g),
            // 8 and 16-bit components keep their size in memory shared by the workgroup (as one `i32` each they would take up
            // four times the space of a device that packs them, and the limit on shared memory is the same).
            SC::Workgroup if self.env == SpirvEnv::Vulkan && self.has_narrow_scalars(g.pointee) => self.declare_workgroup_packed(g),
            SC::Workgroup | SC::Private => {
                let name = self.var_name(g.id, "v");
                let nr: (RepRef, String) = if self.atomic_keys.contains(&format!("V{}", g.id)) {
                    let l = self.atomic_laid(g.pointee)?;
                    (l.rep, l.wgsl)
                } else {
                    self.natural_rep(g.pointee)?
                };
                let init = match g.init {
                    // (The memory of a workgroup starts as zeros whatever the variable says, and its only initializer is the null constant
                    // of `VK_KHR_zero_initialize_workgroup_memory`: WGSL takes none on a workgroup variable.)
                    Some(_) if g.sc == SC::Workgroup => String::new(),
                    // (The pointer a variable starts with is a variable declared before it.)
                    Some(i) if self.is_dyn_ptr_type(g.pointee) => match self.global_vals.get(&i).cloned() {
                        Some(Val::Ptr(p)) => format!(" = {}", self.vp_enc(&p)?),
                        _ => format!(" = {}", self.vp_operand(i)?),
                    },
                    Some(i) => format!(" = {}", self.value_code_global(i)?),
                    None => String::new(),
                };
                self.global_decls.push(format!("var<{}> {name}: {}{init};", if g.sc == SC::Workgroup { "workgroup" } else { "private" }, nr.1));
                self.global_vals.insert(g.id, Val::Ptr(Ptr::reference(name, nr.0, g.pointee)));
                Ok(())
            }
            SC::AtomicCounter => {
                let Some(binding) = self.deco0(g.id, Decoration::Binding) else { return fail("atomic counters require a binding") };
                let binding = binding as i64;
                let offset = self.deco0(g.id, Decoration::Offset).unwrap_or(0) as i64;
                let ac = match self.atomic_counters.get(&binding) {
                    Some(a) => a.clone(),
                    None => {
                        let a = Rc::new(RefCell::new(AtomicCounterResource {
                            binding,
                            wgsl_var: format!("atomicCounters{binding}"),
                            counters: None,
                            data_size: None,
                        }));
                        self.atomic_counters.insert(binding, a.clone());
                        a
                    }
                };
                let t = self.t(g.pointee)?;
                let n = self.counter_count(g.pointee)?;
                {
                    let mut a = ac.borrow_mut();
                    a.data_size = Some(a.data_size.unwrap_or(4).max(offset.saturating_add(n.saturating_mul(4))));
                }
                // Reflection: active atomic counter uniforms (arrays of arrays split into their innermost arrays). SPIR-V
                // has no names: counters are identified by binding and offset (merged between stages).
                let mut counters = ac.borrow_mut().counters.take().unwrap_or_default();
                let r = self.ac_rec(&mut counters, g.pointee, &format!("spv_atomic_b{binding}_o{offset}"), offset);
                ac.borrow_mut().counters = Some(counters);
                r?;
                // `_wacb_*`: word bias of the binding (bound from the storage-aligned offset below the GL range; linker).
                let wv = ac.borrow().wgsl_var.clone();
                let off4 = crate::jsnum::fmt(offset as f64 / 4.0);
                if matches!(t, SType::Array { .. }) {
                    let mut p = Ptr::new(PKind::AcArr, wv, rep_nat(), g.pointee);
                    p.ac_base = Some(format!("{off4}u"));
                    self.global_vals.insert(g.id, Val::Ptr(p));
                } else {
                    self.global_vals.insert(
                        g.id,
                        Val::Ptr(Ptr::reference(format!("{wv}[{off4}u + u32(_wacb_{wv})]"), Rc::new(Rep::Atomic { s: "u32" }), g.pointee)),
                    );
                }
                Ok(())
            }
            // Vulkan environment: the push constants are a read-only block the embedder's linker binds (see `declare_block`).
            SC::PushConstant if self.env == SpirvEnv::Vulkan => self.declare_block(g),
            SC::PushConstant => fail("push constants are not supported in OpenGL"),
            o => fail(format!("unsupported storage class {o}")),
        }
    }

    fn ac_rec(&self, counters: &mut Vec<AtomicCounterDecl>, ty: u32, name: &str, off: i64) -> R<()> {
        let tt = self.t(ty)?;
        if let SType::Array { elem, len } = &tt {
            if matches!(self.t(*elem)?, SType::Array { .. }) {
                let per = self.counter_count(*elem)?;
                // (Quadratic in the array length: a hostile length must not hang the compiler.)
                if *len > 1 << 16 {
                    return fail(format!("atomic counter array of {len} elements is too large"));
                }
                for i in 0..*len {
                    self.ac_rec(counters, *elem, &format!("{name}[{i}]"), off.saturating_add(4i64.saturating_mul(i).saturating_mul(per)))?;
                }
                return Ok(());
            }
        }
        if !counters.iter().any(|c| c.offset == off) {
            counters.push(AtomicCounterDecl {
                name: name.to_string(),
                offset: off,
                array_size: if let SType::Array { len, .. } = tt { len } else { 0 },
                dims: None,
            });
        }
        Ok(())
    }

    /// Number of atomic counters in a counter (array) type.
    pub(crate) fn counter_count(&self, ty: u32) -> R<i64> {
        self.enter()?;
        let r = self.counter_count_inner(ty);
        self.leave();
        r
    }

    fn counter_count_inner(&self, ty: u32) -> R<i64> {
        Ok(match self.t(ty)? {
            SType::Array { elem, len } => len.max(1).saturating_mul(self.counter_count(elem)?),
            _ => 1,
        })
    }

    pub(crate) fn value_code_global(&mut self, id: u32) -> R<String> {
        if self.consts.contains_key(&id) {
            return self.const_code(id);
        }
        if let Some(u) = self.undefs.get(&id).copied() {
            return Ok(format!("{}()", self.wt(u)?));
        }
        fail("invalid initializer")
    }

    pub(crate) fn builtin_info(&mut self, bi: i64, dir_in: bool) -> Option<BuiltinInfo> {
        let st = self.stage;
        let i = GType::Scalar(ScalarKind::Int);
        let f = GType::Scalar(ScalarKind::Float);
        let b = GType::Scalar(ScalarKind::Bool);
        let u3 = vec(ScalarKind::Uint, 3);
        let r = |name: &'static str, ty: GType, wgsl: &'static str, init: Option<&'static str>| BuiltinInfo { name, ty, wgsl, init, workgroup: false };
        let bi = u32::try_from(bi).ok();
        // The index of the device that runs the invocation (device groups): every command runs once, as device 0.
        if dir_in && bi == Some(BuiltIn::DeviceIndex) {
            return Some(r("gl_DeviceIndex", i, "i32", Some("0i")));
        }
        // Vertex processing outputs (vertex, tessellation evaluation and geometry shaders).
        let vertex_out = |s: &mut SpirvFrontend| -> Option<BuiltinInfo> {
            match bi? {
                BuiltIn::Position => Some(r("gl_Position", vec(ScalarKind::Float, 4), "vec4<f32>", None)),
                BuiltIn::PointSize => Some(r("gl_PointSize", f.clone(), "f32", None)),
                BuiltIn::ClipDistance => {
                    if s.features.clip_distances {
                        s.enables.insert("clip_distances".to_string());
                    }
                    Some(r("gl_ClipDistance", arr(f.clone(), 8), "array<f32, 8>", Some(ONES)))
                }
                BuiltIn::CullDistance => Some(r("gl_CullDistance", arr(f.clone(), 8), "array<f32, 8>", Some(ONES))),
                // (The shading rate of the primitive, from its provoking vertex: the fragment stage combines it.)
                BuiltIn::PrimitiveShadingRateKHR => Some(r("gl_PrimitiveShadingRateEXT", i.clone(), "i32", None)),
                _ => None,
            }
        };
        match st {
            ShaderStage::Vertex => {
                if !dir_in {
                    // (The layer and the viewport the primitive goes to: `ShaderViewportIndexLayerEXT`.)
                    match bi? {
                        BuiltIn::Layer => return Some(r("gl_Layer", i, "i32", None)),
                        BuiltIn::ViewportIndex => return Some(r("gl_ViewportIndex", i, "i32", None)),
                        _ => {}
                    }
                    return vertex_out(self);
                }
                match bi? {
                    BuiltIn::VertexIndex => return Some(r("gl_VertexIndex", i, "i32", None)),
                    BuiltIn::InstanceIndex => {
                        self.uses_default_block = true;
                        return Some(r("gl_InstanceIndex", i, "i32", None));
                    }
                    BuiltIn::VertexId => return Some(r("gl_VertexID", i, "i32", None)),
                    BuiltIn::InstanceId => {
                        self.uses_default_block = true;
                        return Some(r("gl_InstanceID", i, "i32", None));
                    }
                    BuiltIn::BaseVertex => {
                        self.uses_default_block = true;
                        return Some(r("gl_BaseVertex", i, "i32", None));
                    }
                    BuiltIn::BaseInstance => {
                        self.uses_default_block = true;
                        return Some(r("gl_BaseInstance", i, "i32", None));
                    }
                    BuiltIn::DrawIndex => {
                        self.uses_default_block = true;
                        return Some(r("gl_DrawID", i, "i32", None));
                    }
                    BuiltIn::ViewIndex => return Some(r("gl_ViewIndex", i, "i32", None)),
                    _ => {}
                }
            }
            ShaderStage::Geometry => {
                if !dir_in {
                    match bi? {
                        BuiltIn::Layer => return Some(r("gl_Layer", i, "i32", None)),
                        BuiltIn::ViewportIndex => return Some(r("gl_ViewportIndex", i, "i32", None)),
                        BuiltIn::PrimitiveId => return Some(r("gl_PrimitiveID", i, "i32", None)),
                        _ => {}
                    }
                    return vertex_out(self);
                }
                match bi? {
                    BuiltIn::PrimitiveId => return Some(r("gl_PrimitiveIDIn", i, "i32", None)),
                    BuiltIn::InvocationId => return Some(r("gl_InvocationID", i, "i32", None)),
                    // (Multiview: the view the draw renders, which the embedder gives the stage.)
                    BuiltIn::ViewIndex => return Some(r("gl_ViewIndex", i, "i32", None)),
                    _ => {}
                }
            }
            ShaderStage::TessControl => {
                if !dir_in {
                    return match bi? {
                        BuiltIn::TessLevelOuter => Some(BuiltinInfo { workgroup: true, ..r("gl_TessLevelOuter", arr(f, 4), "array<f32, 4>", None) }),
                        BuiltIn::TessLevelInner => Some(BuiltinInfo { workgroup: true, ..r("gl_TessLevelInner", arr(f, 2), "array<f32, 2>", None) }),
                        _ => None,
                    };
                }
                match bi? {
                    BuiltIn::InvocationId => return Some(r("gl_InvocationID", i, "i32", None)),
                    BuiltIn::PrimitiveId => return Some(r("gl_PrimitiveID", i, "i32", None)),
                    BuiltIn::PatchVertices => return Some(r("gl_PatchVerticesIn", i, "i32", None)),
                    BuiltIn::ViewIndex => return Some(r("gl_ViewIndex", i, "i32", None)),
                    _ => {}
                }
            }
            ShaderStage::TessEvaluation => {
                if !dir_in {
                    match bi? {
                        BuiltIn::Layer => return Some(r("gl_Layer", i, "i32", None)),
                        BuiltIn::ViewportIndex => return Some(r("gl_ViewportIndex", i, "i32", None)),
                        _ => {}
                    }
                    return vertex_out(self);
                }
                match bi? {
                    BuiltIn::TessCoord => return Some(r("gl_TessCoord", vec(ScalarKind::Float, 3), "vec3<f32>", None)),
                    BuiltIn::TessLevelOuter => return Some(r("gl_TessLevelOuter", arr(f, 4), "array<f32, 4>", None)),
                    BuiltIn::TessLevelInner => return Some(r("gl_TessLevelInner", arr(f, 2), "array<f32, 2>", None)),
                    BuiltIn::PrimitiveId => return Some(r("gl_PrimitiveID", i, "i32", None)),
                    BuiltIn::PatchVertices => return Some(r("gl_PatchVerticesIn", i, "i32", None)),
                    BuiltIn::ViewIndex => return Some(r("gl_ViewIndex", i, "i32", None)),
                    _ => {}
                }
            }
            ShaderStage::Fragment => match bi? {
                BuiltIn::FragCoord => return Some(r("gl_FragCoord", vec(ScalarKind::Float, 4), "vec4<f32>", None)),
                BuiltIn::FrontFacing => return Some(r("gl_FrontFacing", b, "bool", None)),
                BuiltIn::PointCoord => return Some(r("gl_PointCoord", vec(ScalarKind::Float, 2), "vec2<f32>", Some("vec2<f32>(0.5f, 0.5f)"))),
                BuiltIn::SampleId => return Some(r("gl_SampleID", i, "i32", None)),
                BuiltIn::SamplePosition => {
                    return Some(r("gl_SamplePosition", vec(ScalarKind::Float, 2), "vec2<f32>", Some("vec2<f32>(0.5f, 0.5f)")))
                }
                BuiltIn::SampleMask => {
                    return Some(if dir_in {
                        r("gl_SampleMaskIn", arr(i, SAMPLE_MASK_WORDS), "array<i32, 8>", None)
                    } else {
                        r("gl_SampleMask", arr(i, SAMPLE_MASK_WORDS), "array<i32, 8>", Some(SAMPLE_MASK_ONES))
                    })
                }
                BuiltIn::PrimitiveId => {
                    if self.features.primitive_index {
                        self.enables.insert("primitive_index".to_string());
                    }
                    return Some(r("gl_PrimitiveID", i, "i32", None));
                }
                BuiltIn::Layer => return Some(r("gl_Layer", i, "i32", None)),
                BuiltIn::ViewportIndex => return Some(r("gl_ViewportIndex", i, "i32", None)),
                BuiltIn::ViewIndex => return Some(r("gl_ViewIndex", i, "i32", None)),
                BuiltIn::HelperInvocation => return Some(r("gl_HelperInvocation", b, "bool", None)),
                // (Whether conservative rasterization covers the fragment's pixel whole: the fragment entry tests it.)
                BuiltIn::FullyCoveredEXT => return Some(r("gl_FragFullyCoveredNV", b, "bool", None)),
                // (The primitive's shading rate, written by the stages before, has no effect: it is a hint for rates
                // other than the 1x1 this reads.)
                BuiltIn::ShadingRateKHR => return Some(r("gl_ShadingRateEXT", i, "i32", None)),
                // (The size of the fragment in pixels, and the invocations it may have, `VK_EXT_fragment_density_map`: the fragment entry
                // sets them when the draw shades fragments of several pixels, else a fragment is one pixel with one invocation.)
                BuiltIn::FragSizeEXT => return Some(r("gl_FragSizeEXT", vec(ScalarKind::Int, 2), "vec2<i32>", Some("vec2<i32>(1i, 1i)"))),
                BuiltIn::FragInvocationCountEXT => return Some(r("gl_FragInvocationCountEXT", i, "i32", Some("1i"))),
                // (The barycentric coordinates of the fragment in its primitive: the fragment entry computes them.)
                BuiltIn::BaryCoordKHR => return Some(r("gl_BaryCoordEXT", vec(ScalarKind::Float, 3), "vec3<f32>", None)),
                BuiltIn::BaryCoordNoPerspKHR => return Some(r("gl_BaryCoordNoPerspEXT", vec(ScalarKind::Float, 3), "vec3<f32>", None)),
                BuiltIn::FragDepth => {
                    self.writes_frag_depth = true;
                    return Some(r("gl_FragDepth", f, "f32", None));
                }
                // (The stencil reference of the fragment, `VK_EXT_shader_stencil_export`: the draw makes it the stencil's value.)
                BuiltIn::FragStencilRefEXT => return Some(r("gl_FragStencilRefARB", i, "i32", None)),
                BuiltIn::ClipDistance => return Some(r("gl_ClipDistance", arr(f, 8), "array<f32, 8>", None)),
                BuiltIn::CullDistance => return Some(r("gl_CullDistance", arr(f, 8), "array<f32, 8>", None)),
                _ => {}
            },
            ShaderStage::Compute => match bi? {
                BuiltIn::NumWorkgroups => return Some(r("gl_NumWorkGroups", u3, "vec3<u32>", None)),
                BuiltIn::WorkgroupId => return Some(r("gl_WorkGroupID", u3, "vec3<u32>", None)),
                BuiltIn::LocalInvocationId => return Some(r("gl_LocalInvocationID", u3, "vec3<u32>", None)),
                BuiltIn::GlobalInvocationId => return Some(r("gl_GlobalInvocationID", u3, "vec3<u32>", None)),
                BuiltIn::LocalInvocationIndex => return Some(r("gl_LocalInvocationIndex", GType::Scalar(ScalarKind::Uint), "u32", None)),
                // (The draw's number in a multi-draw and the view of a multiview draw, which the pass of a task or mesh shader sets.)
                BuiltIn::DrawIndex if self.mesh.is_some() => {
                    self.uses_default_block = true;
                    return Some(r("gl_DrawID", i, "i32", None));
                }
                BuiltIn::ViewIndex if self.mesh.is_some() => return Some(r("gl_ViewIndex", i, "i32", None)),
                _ => {}
            },
        }
        None
    }

    /// The private variable that holds the subgroup built-in `sg` (its GLSL name) of WGSL type `wt`, set at the start of main.
    pub(crate) fn subgroup_builtin_var(&mut self, sg: &str, wt: &str) -> R<String> {
        let name = format!("spvSg_{sg}");
        if !self.subgroup_builtins.contains(&name) {
            self.subgroup_builtins.insert(name.clone());
            let v = self.tr.builtin_variable(sg, 0)?;
            self.global_decls.push(format!("var<private> {name}: {wt};"));
            self.main_prologue.push(match v {
                Some(v) => format!("{name} = {wt}({});", v.code),
                None => format!("{name} = {wt}();"),
            });
        }
        Ok(name)
    }

    /// Whether main reads the workgroup-uniform inputs (`WORKGROUP_UNIFORM_INPUTS`) from copies made by a workgroup-uniform load:
    /// a compute shader (its entry calls main once, unconditionally, so the load at the start of main is in uniform control flow).
    pub(crate) fn workgroup_uniform_inputs(&self) -> bool {
        self.stage == ShaderStage::Compute && self.mesh.is_none()
    }

    /// A built-in output the module gives a value to start at (the tessellation levels of a control shader that sets them with
    /// the initializer of the variable): stored at the start of main. The outputs of a patch are one set for its invocations, so
    /// one of them stores, and all wait for it.
    fn builtin_output_init(&mut self, p: &Ptr, init: u32) -> R<()> {
        let code = self.value_code_global(init)?;
        let lines = self.store(p, &code)?;
        if self.stage != ShaderStage::TessControl {
            self.main_prologue.extend(lines);
            return Ok(());
        }
        if self.builtin_inputs.insert("gl_InvocationID".to_string()) {
            self.global_decls.push("var<private> gl_InvocationID: i32;".into());
        }
        self.main_prologue.push("if (gl_InvocationID == 0i) {".into());
        self.main_prologue.extend(lines.into_iter().map(|l| format!("  {l}")));
        self.main_prologue.push("}".into());
        self.main_prologue.push("workgroupBarrier();".into());
        Ok(())
    }

    pub(crate) fn builtin_ptr(&mut self, bi: i64, dir_in: bool, ty: u32) -> R<Ptr> {
        if dir_in {
            if let Some(sg) = subgroup_builtin(bi) {
                // GL_KHR_shader_subgroup built-ins: the GLSL path's values, computed once at the start of main.
                let wt = self.wt(ty)?;
                let name = self.subgroup_builtin_var(sg, &wt)?;
                let mut p = Ptr::reference(name, rep_nat(), ty);
                p.readonly = true;
                return Ok(p);
            }
        }
        // The long vector pass's zero (`_w_fsrc()`: read from the state buffer, which holds zero): a store at `k + zero` is a store at
        // a place the driver's compiler cannot know, and the array stays in memory (stores at constant places of an array of
        // hundreds of values the compiler would turn into as many values, and take minutes over).
        if dir_in && bi == i64::from(BuiltIn::TwilightOpaqueZero) {
            let name = "spvOpaqueZero".to_string();
            if self.subgroup_builtins.insert(name.clone()) {
                self.global_decls.push(format!("var<private> {name}: u32;"));
                self.main_prologue.push(format!("{name} = _w_fsrc();"));
            }
            let mut p = Ptr::reference(name, rep_nat(), ty);
            p.readonly = true;
            return Ok(p);
        }
        // `VK_NV_shader_sm_builtins`: the device is one streaming multiprocessor with one warp, which every invocation is in.
        if dir_in && u32::try_from(bi).is_ok_and(|b| matches!(b, BuiltIn::WarpsPerSMNV | BuiltIn::SMCountNV | BuiltIn::WarpIDNV | BuiltIn::SMIDNV)) {
            let name = format!("spvBuiltin{bi}");
            if !self.subgroup_builtins.contains(&name) {
                self.subgroup_builtins.insert(name.clone());
                let wt = self.wt(ty)?;
                let one = bi == i64::from(BuiltIn::WarpsPerSMNV) || bi == i64::from(BuiltIn::SMCountNV);
                self.global_decls.push(format!("var<private> {name}: {wt} = {wt}({}u);", u32::from(one)));
            }
            let mut p = Ptr::reference(name, rep_nat(), ty);
            p.readonly = true;
            return Ok(p);
        }
        // `SPV_AMD_shader_explicit_vertex_parameter`: the weights of the second and third vertex of the variable the fragment entry fills.
        if let (true, ShaderStage::Fragment, Some((name, sampling))) = (dir_in, self.stage, amd_barycentric(bi)) {
            if self.builtin_inputs.insert(name.to_string()) {
                self.global_decls.push(format!("var<private> {name}: vec3<f32>;"));
            }
            if !sampling.is_empty() {
                self.builtin_sampling.push((name.to_string(), sampling));
            }
            let mut p = Ptr::reference(format!("{name}.yz"), rep_nat(), ty);
            p.readonly = true;
            return Ok(p);
        }
        let Some(info) = self.builtin_info(bi, dir_in) else {
            // Unsupported builtin (e.g. gl_CullDistance): a plain private variable.
            let name = format!("spvBuiltin{bi}_{}", self.counter);
            self.counter += 1;
            let wt = self.wt(ty)?;
            self.global_decls.push(format!("var<private> {name}: {wt};"));
            self.warnings.push(format!("WARNING: SPIR-V builtin {bi} is not supported and has no effect"));
            return Ok(Ptr::reference(name, rep_nat(), ty));
        };
        if !self.builtin_inputs.contains(info.name) && !self.builtin_outputs.contains(info.name) {
            let init = match info.init {
                Some(i) if !info.workgroup => format!(" = {i}"),
                _ => String::new(),
            };
            self.global_decls.push(format!("var<{}> {}: {}{init};", if info.workgroup { "workgroup" } else { "private" }, info.name, info.wgsl));
        }
        if dir_in {
            self.builtin_inputs.insert(info.name.to_string());
        } else {
            self.builtin_outputs.insert(info.name.to_string());
        }
        let t = self.t(ty)?;
        let mut rep = rep_nat();
        if let SType::Array { len, elem } = t {
            // Fixed-size builtin arrays (gl_ClipDistance[8], ...) may be declared with another length.
            if let GType::Array(_, n) = &info.ty {
                if len != *n {
                    rep = Rc::new(Rep::Alen { len, wgsl: self.wt(ty)?, elem: self.wt(elem)? });
                }
            }
        } else {
            let sw = self.wt(ty)?;
            if sw != info.wgsl {
                rep = Rc::new(Rep::Cast { from: info.wgsl.to_string(), to: sw });
            }
        }
        // (An invocation demoted to a helper one is a helper from then on: the variable's volatile load of SPIR-V 1.6 sees it.)
        let name = if dir_in && info.name == "gl_HelperInvocation" && self.tr.has_demoted_flag() { "(gl_HelperInvocation || _w_demoted)" } else { info.name };
        let mut p = Ptr::reference(name, rep, ty);
        p.readonly = dir_in;
        Ok(p)
    }

    /// The lazily created members of a builtin block (`memberFn` of `declareInterface`).
    pub(crate) fn call_member_fn(&mut self, mf: &MemberFn, i: usize) -> R<Ptr> {
        if let Some(p) = mf.cache.borrow().get(&(i as i64)) {
            return Ok(p.clone());
        }
        let b = self.member_deco0(mf.strukt, i, Decoration::BuiltIn).map(|b| b as i64).unwrap_or(-1);
        let SType::Struct { members } = self.t(mf.strukt)? else { return fail("unexpected builtin block") };
        let mt = members.get(i).copied().unwrap_or(UNDEF);
        let p = self.builtin_ptr(b, mf.dir_in, mt)?;
        mf.cache.borrow_mut().insert(i as i64, p.clone());
        Ok(p)
    }

    /// The WGSL gl_PerVertex struct (builtin blocks of the tessellation / geometry stages, as in the GLSL path).
    pub(crate) fn per_vertex_struct(&mut self) {
        if self.struct_done.contains("gl_PerVertex") {
            return;
        }
        self.struct_done.insert("gl_PerVertex".into());
        self.struct_defs.push(
            "struct gl_PerVertex {\n  gl_Position: vec4<f32>,\n  gl_PointSize: f32,\n  gl_ClipDistance: array<f32, 8>,\n  gl_CullDistance: array<f32, 8>,\n}".into(),
        );
    }

    /// Representation of a SPIR-V gl_PerVertex struct (members decorated BuiltIn) stored as the WGSL gl_PerVertex.
    pub(crate) fn per_vertex_rep(&mut self, struct_id: u32) -> R<RepRef> {
        let SType::Struct { members } = self.t(struct_id)? else { return Err(crate::error::CompileError::internal("Cannot read properties of undefined (reading 'members')")) };
        let mut fields = Vec::new();
        let mut reps = Vec::new();
        for (i, m) in members.iter().enumerate() {
            let b = self.member_deco0(struct_id, i, Decoration::BuiltIn);
            let f = match b {
                Some(BuiltIn::Position) => Some("gl_Position"),
                Some(BuiltIn::PointSize) => Some("gl_PointSize"),
                Some(BuiltIn::ClipDistance) => Some("gl_ClipDistance"),
                Some(BuiltIn::CullDistance) => Some("gl_CullDistance"),
                _ => None,
            };
            let Some(f) = f else { return fail(format!("unsupported member {i} of a per-vertex builtin block")) };
            fields.push(f.to_string());
            let mt = self.t(*m)?;
            reps.push(match mt {
                SType::Array { len, elem } if len != 8 => Rc::new(Rep::Alen { len, wgsl: self.wt(*m)?, elem: self.wt(elem)? }),
                _ => rep_nat(),
            });
        }
        Ok(Rc::new(Rep::Pv { fields, reps }))
    }

    /// The pointer to a builtin input array outside a block (a per-vertex position, point size or distances of a
    /// geometry or tessellation shader): its element i is a member of `gl_in[i]`, where the blocks keep the same values.
    fn per_vertex_builtin_array(&mut self, g: &Global, bi: Option<u32>) -> R<Option<Ptr>> {
        let field = match bi {
            Some(BuiltIn::Position) => "gl_Position",
            Some(BuiltIn::PointSize) => "gl_PointSize",
            Some(BuiltIn::ClipDistance) => "gl_ClipDistance",
            Some(BuiltIn::CullDistance) => "gl_CullDistance",
            _ => return Ok(None),
        };
        let SType::Array { elem, len } = self.t(g.pointee)? else { return Ok(None) };
        let elem_rep = match self.t(elem)? {
            SType::Array { len: inner, elem: scalar } if inner != 8 => Rc::new(Rep::Alen { len: inner, wgsl: self.wt(elem)?, elem: self.wt(scalar)? }),
            _ => rep_nat(),
        };
        self.per_vertex_struct();
        let n = if self.stage == ShaderStage::Geometry { self.gs.verts } else { MAX_PATCH_VERTICES.max(len) };
        if !self.builtin_inputs.contains("gl_in") {
            self.global_decls.push(format!("var<private> gl_in: array<gl_PerVertex, {n}>;"));
            self.builtin_inputs.insert("gl_in".to_string());
        }
        let rep = Rc::new(Rep::PvArr { field: field.to_string(), elem: elem_rep });
        let mut p = Ptr::reference("gl_in", rep, g.pointee);
        p.readonly = true;
        Ok(Some(p))
    }

    /// `d(k)` of `declareInterface.interp`: the decoration on the variable / member, or (members) on the variable.
    fn iface_deco(&self, id: u32, mi: Option<usize>, gid: u32, k: u32) -> bool {
        match mi {
            None => self.deco(id, k).is_some(),
            Some(m) => self.member_deco(id, m, k).is_some() || self.deco(gid, k).is_some(),
        }
    }

    fn iface_interp(&self, id: u32, mi: Option<usize>, gid: u32, ty: u32) -> R<(InterpolationKind, Option<String>)> {
        // (An input a mesh shader gives a value for each primitive is not interpolated.)
        let mut interpolation = if self.iface_deco(id, mi, gid, Decoration::Flat) || self.iface_deco(id, mi, gid, Decoration::PerPrimitiveEXT) {
            InterpolationKind::Flat
        } else if self.iface_deco(id, mi, gid, Decoration::NoPerspective) {
            InterpolationKind::Linear
        } else {
            InterpolationKind::Perspective
        };
        let sk = self.leaf_kind(ty)?;
        if sk == Some(ScalarKind::Int) || sk == Some(ScalarKind::Uint) {
            interpolation = InterpolationKind::Flat;
        }
        let sampling = if interpolation == InterpolationKind::Flat {
            None
        } else if self.iface_deco(id, mi, gid, Decoration::Sample) {
            Some("sample".to_string())
        } else if self.iface_deco(id, mi, gid, Decoration::Centroid) {
            Some("centroid".to_string())
        } else {
            None
        };
        Ok((interpolation, sampling))
    }

    pub(crate) fn declare_interface(&mut self, g: &Global) -> R<()> {
        let dir_in = g.sc == SC::Input;
        let st = self.stage;
        // A block whose members share locations: its members are the variables of the location groups.
        if let Some(sb) = self.split_blocks.get(&g.id).cloned() {
            let mut ms = Vec::with_capacity(sb.members.len());
            for id in &sb.members {
                let Some(p) = self.component_ptrs.get(id).cloned() else { return fail("an interface block member has no location group") };
                ms.push(p);
            }
            let mut p = Ptr::new(PKind::Members, "", rep_nat(), g.pointee);
            if sb.per_vertex {
                p.vertex_members = Some(ms);
            } else {
                p.members = Some(ms);
            }
            p.readonly = dir_in;
            self.global_vals.insert(g.id, Val::Ptr(p));
            return Ok(());
        }
        if st == ShaderStage::Compute && self.mesh.is_none() && self.deco(g.id, Decoration::BuiltIn).is_none() {
            return fail("compute shaders cannot have user inputs/outputs");
        }
        let bi = self.deco(g.id, Decoration::BuiltIn).cloned();
        // (The counts and the data the NV task and mesh shaders pass on are variables of their interface.)
        if self.mesh.is_some() {
            if let Some(b) = bi.as_ref().and_then(|b| b.first().copied()) {
                if self.declare_nv_count(g, b)? {
                    return Ok(());
                }
            } else if self.is_per_task(g) {
                return self.declare_task_payload(g);
            }
        }
        // The outputs of a mesh shader are members of the buffer of its workgroup's outputs (see `mesh.rs`).
        let mesh_out = self.mesh == Some(MeshStage::Mesh) && !dir_in;
        if mesh_out && (bi.is_some() || self.is_mesh_builtin_block(g)?) {
            return self.declare_mesh_builtin_output(g);
        }
        let xfb_buffer = self.deco0(g.id, Decoration::XfbBuffer).map(|x| x as i64);
        let xfb_stride = self.deco0(g.id, Decoration::XfbStride).map(|x| x as i64);
        if let (Some(b), Some(s)) = (xfb_buffer, xfb_stride) {
            self.xfb_strides.insert(b, s);
        }
        let stream = self.deco0(g.id, Decoration::Stream).unwrap_or(0) as i64;
        if let Some(bi) = bi {
            if dir_in && matches!(st, ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEvaluation) {
                if let Some(p) = self.per_vertex_builtin_array(g, bi.first().copied())? {
                    self.global_vals.insert(g.id, Val::Ptr(p));
                    return Ok(());
                }
            }
            let p = self.builtin_ptr(bi.first().map(|x| *x as i64).unwrap_or(-1), dir_in, g.pointee)?;
            if dir_in && st == ShaderStage::Fragment {
                // (The barycentric coordinates of a fragment can be evaluated at the centroid or at each sample.)
                let sampling = if self.deco(g.id, Decoration::Sample).is_some() {
                    "sample"
                } else if self.deco(g.id, Decoration::Centroid).is_some() {
                    "centroid"
                } else {
                    ""
                };
                let name = match bi.first().copied() {
                    Some(b) if b == BuiltIn::BaryCoordKHR => "gl_BaryCoordEXT",
                    Some(b) if b == BuiltIn::BaryCoordNoPerspKHR => "gl_BaryCoordNoPerspEXT",
                    _ => "",
                };
                if !sampling.is_empty() && !name.is_empty() {
                    self.builtin_sampling.push((name.to_string(), sampling));
                }
            }
            let off = self.deco0(g.id, Decoration::Offset).map(|x| x as i64);
            let (pref, pty) = (p.ref_.clone(), g.pointee);
            if let (false, Some(init)) = (dir_in, g.init) {
                self.builtin_output_init(&p, init)?;
            }
            self.global_vals.insert(g.id, Val::Ptr(p));
            if let (false, Some(off), Some(xb)) = (dir_in, off, xfb_buffer) {
                let gt = self.gtype(pty)?;
                self.xfb_var(&pref, &gt, xb, off, stream);
            }
            return Ok(());
        }
        let t = self.t(g.pointee)?;
        if let SType::Struct { members } = &t {
            if self.member_deco(g.pointee, 0, Decoration::BuiltIn).is_some() {
                // gl_PerVertex style block of builtins.
                let mf = MemberFn { cache: Rc::new(RefCell::new(HashMap::new())), strukt: g.pointee, dir_in };
                if !dir_in {
                    for (i, m) in members.iter().enumerate() {
                        let off = self.member_deco0(g.pointee, i, Decoration::Offset).map(|x| x as i64);
                        let b = self.member_deco0(g.pointee, i, Decoration::XfbBuffer).map(|x| x as i64).or(xfb_buffer);
                        let (Some(off), Some(b)) = (off, b) else { continue };
                        let mp = self.call_member_fn(&mf, i)?;
                        let gt = self.gtype(*m)?;
                        let ms = self.member_deco0(g.pointee, i, Decoration::Stream).map(|x| x as i64).unwrap_or(stream);
                        self.xfb_var(&mp.ref_, &gt, b, off, ms);
                    }
                }
                let mut p = Ptr::new(PKind::Members, "", rep_nat(), g.pointee);
                p.member_fn = Some(mf);
                self.global_vals.insert(g.id, Val::Ptr(p));
                return Ok(());
            }
        }
        if let SType::Array { elem, len } = &t {
            if matches!(self.t(*elem)?, SType::Struct { .. }) && self.member_deco(*elem, 0, Decoration::BuiltIn).is_some() {
                // gl_in[] (tessellation / geometry inputs) and gl_out[] (tessellation control outputs).
                if st == ShaderStage::Vertex || st == ShaderStage::Fragment || (!dir_in && st != ShaderStage::TessControl) {
                    return fail("unexpected array of builtin blocks");
                }
                self.per_vertex_struct();
                let name = if dir_in { "gl_in" } else { "gl_out" };
                let n = if !dir_in {
                    *len
                } else if st == ShaderStage::Geometry {
                    self.gs.verts
                } else {
                    MAX_PATCH_VERTICES.max(*len)
                };
                let wgsl = format!("array<gl_PerVertex, {n}>");
                let present = if dir_in { self.builtin_inputs.contains(name) } else { self.builtin_outputs.contains(name) };
                if !present {
                    self.global_decls.push(format!("var<{}> {name}: {wgsl};", if !dir_in { "workgroup" } else { "private" }));
                }
                if dir_in {
                    self.builtin_inputs.insert(name.to_string());
                } else {
                    self.builtin_outputs.insert(name.to_string());
                }
                let elem_rep = self.per_vertex_rep(*elem)?;
                let rep = Rc::new(Rep::Arr { elem: elem_rep, wrap: false, wgsl, elem_type: *elem, len: *len });
                let mut p = Ptr::reference(name, rep, g.pointee);
                p.readonly = dir_in;
                self.global_vals.insert(g.id, Val::Ptr(p));
                return Ok(());
            }
        }
        if let Some(cp) = self.component_ptrs.get(&g.id).cloned() {
            self.global_vals.insert(g.id, Val::Ptr(cp.clone()));
            let off = self.deco0(g.id, Decoration::Offset).map(|x| x as i64);
            if let (false, Some(off), Some(xb)) = (dir_in, off, xfb_buffer) {
                self.xfb_packed(g, &cp, xb, off, stream)?;
            }
            return Ok(());
        }
        if self.leaf_kind(g.pointee)? == Some(ScalarKind::Bool) {
            return fail("bool shader inputs/outputs are not allowed");
        }
        let loc = self.deco0(g.id, Decoration::Location).map(|x| x as i64);
        // (A `patch` block carries the decoration on its members rather than on the variable.)
        let block_type = match &t {
            SType::Struct { .. } => Some(g.pointee),
            SType::Array { elem, .. } if matches!(self.t(*elem)?, SType::Struct { .. }) => Some(*elem),
            _ => None,
        };
        let patch = self.deco(g.id, Decoration::Patch).is_some()
            || block_type.is_some_and(|b| self.deco(b, Decoration::Block).is_some() && self.member_deco(b, 0, Decoration::Patch).is_some());
        // Per-vertex arrays: geometry inputs, tessellation control inputs/outputs and evaluation inputs (not patch).
        // (VK_KHR_fragment_shader_barycentric: a fragment input decorated PerVertexKHR is an array of the values the
        // primitive's vertices wrote, not an interpolated one.)
        let fragment_per_vertex = st == ShaderStage::Fragment && dir_in && self.deco(g.id, Decoration::PerVertexKHR).is_some();
        // (SPV_AMD_shader_explicit_vertex_parameter: an input decorated ExplicitInterpAMD holds the values of the primitive's vertices
        // too, but its type is one value's: a plain read is the first vertex's, `InterpolateAtVertexAMD` picks another.)
        let explicit_interp = st == ShaderStage::Fragment && dir_in && self.deco(g.id, Decoration::ExplicitInterpAMD).is_some() && !fragment_per_vertex;
        // (The outputs of a mesh shader are arrays of the vertices' or the primitives' values.)
        let per_vertex = mesh_out
            || (!patch
                && ((st == ShaderStage::Geometry && dir_in) || st == ShaderStage::TessControl || (st == ShaderStage::TessEvaluation && dir_in) || fragment_per_vertex || explicit_interp));
        if per_vertex && !explicit_interp && !matches!(t, SType::Array { .. }) {
            return fail("per-vertex shader inputs/outputs must be arrays");
        }
        let elem_type = if per_vertex && !explicit_interp {
            match &t {
                SType::Array { elem, .. } => *elem,
                _ => g.pointee,
            }
        } else {
            g.pointee
        };
        let space = if st == ShaderStage::TessControl && !dir_in { "workgroup" } else { "private" };
        // Varyings are matched by location (SPIR-V has no names): name them after it so both stages agree.
        let io_name = |raw: Option<&str>, l: Option<i64>, is_patch: bool| -> String {
            let is_varying = !((st == ShaderStage::Vertex && dir_in) || (st == ShaderStage::Fragment && !dir_in));
            if let (Some(l), true) = (l, is_varying) {
                return if is_patch { format!("spv_patch{l}") } else { format!("spv_loc{l}") };
            }
            match raw {
                Some(r) if !r.is_empty() => r.to_string(),
                _ => match l {
                    Some(l) => format!("spv_loc{l}"),
                    None => format!("spv_io{}", g.id),
                },
            }
        };
        let name = self.var_name(g.id, if dir_in { "in" } else { "out" });
        if space == "workgroup" && g.init.is_some() {
            return fail("tessellation control outputs cannot have initializers");
        }
        let init = match g.init {
            Some(i) => format!(" = {}", self.value_code_global(i)?),
            None => String::new(),
        };
        let wt = self.wt(g.pointee)?;
        // (A geometry shader's per-vertex inputs get a vertex of the input primitive each, whatever length the module gives the array:
        // the CTS transform_feedback tests declare two elements for the four vertices of a line with adjacency.)
        let wt = match &t {
            SType::Array { elem, len } if per_vertex && st == ShaderStage::Geometry && *len < self.gs.verts => format!("array<{}, {}>", self.wt(*elem)?, self.gs.verts),
            _ => wt,
        };
        // (An explicit input is three values; the variable of the module is the first one's.)
        let wt = if explicit_interp { format!("array<{wt}, 3>") } else { wt };
        let (name, gp_rep) = if mesh_out {
            self.mesh_member(g, &name)?
        } else {
            self.global_decls.push(format!("var<{space}> {name}: {wt}{init};"));
            (name, rep_nat())
        };
        let mut gp = Ptr::reference(if explicit_interp { format!("{name}[0]") } else { name.clone() }, gp_rep, g.pointee);
        gp.readonly = dir_in;
        self.global_vals.insert(g.id, Val::Ptr(gp));
        let vtx = if per_vertex { "[$k]" } else { "" };
        let et = self.t(elem_type)?;
        let is_gs_out = st == ShaderStage::Geometry && !dir_in;
        // User interface blocks (and arrays of them that are not per-vertex): one interface variable per member.
        let block_id: Option<u32> = if matches!(et, SType::Struct { .. }) && self.deco(elem_type, Decoration::Block).is_some() {
            Some(elem_type)
        } else if let (false, SType::Array { elem, .. }) = (per_vertex, &et) {
            if matches!(self.t(*elem)?, SType::Struct { .. }) && self.deco(*elem, Decoration::Block).is_some() { Some(*elem) } else { None }
        } else {
            None
        };
        if let Some(blk) = block_id {
            let SType::Struct { members } = self.t(blk)? else { return Ok(()) };
            let fns = self.field_names(blk)?;
            let count = if blk == elem_type {
                1
            } else if let SType::Array { len, .. } = &et {
                *len
            } else {
                1
            };
            let mut next = loc;
            for e in 0..count {
                let elem = if blk == elem_type { String::new() } else { format!("[{e}]") };
                for (i, m) in members.iter().enumerate() {
                    let ml = (if e == 0 { self.member_deco0(blk, i, Decoration::Location).map(|x| x as i64) } else { None }).or(next);
                    let mpatch = patch || self.member_deco(blk, i, Decoration::Patch).is_some();
                    let gt = self.gtype(*m)?;
                    let acc = format!("{name}{elem}{vtx}.{}", fns[i]);
                    let ms = self.member_deco0(blk, i, Decoration::Stream).map(|x| x as i64).unwrap_or(stream);
                    let (mut interpolation, mut sampling) = self.iface_interp(blk, Some(i), g.id, *m)?;
                    if fragment_per_vertex {
                        (interpolation, sampling) = (InterpolationKind::Flat, None);
                    }
                    let mut v = InterfaceVar::new(io_name(None, ml, mpatch), gt.clone(), ml, acc.clone(), interpolation);
                    v.sampling = sampling;
                    v.per_vertex = per_vertex;
                    // (A mesh shader's output with a value for each primitive is a patch's: the primitive is what `$k` counts.)
                    v.patch = if mesh_out { self.iface_deco(blk, Some(i), g.id, Decoration::PerPrimitiveEXT) } else { mpatch };
                    if is_gs_out {
                        v.stream = Some(ms);
                    }
                    if dir_in { self.inputs.push(v.into_ref()) } else { self.outputs.push(v.into_ref()) }
                    if let Some(ml) = ml {
                        next = Some(ml + location_count_of(&gt));
                    }
                    let off = self.member_deco0(blk, i, Decoration::Offset).map(|x| x as i64);
                    let b = self.member_deco0(blk, i, Decoration::XfbBuffer).map(|x| x as i64).or(xfb_buffer);
                    // Elements of an array of blocks capture into consecutive buffers.
                    if let (false, Some(off), Some(b), false) = (dir_in, off, b, per_vertex) {
                        self.xfb_var(&acc, &gt, b + e, off, ms);
                    }
                }
            }
            return Ok(());
        }
        let idx = self.deco0(g.id, Decoration::Index).map(|x| x as i64);
        let gt = self.gtype(elem_type)?;
        let (mut interpolation, mut sampling) = self.iface_interp(g.id, None, g.id, elem_type)?;
        if fragment_per_vertex || explicit_interp {
            (interpolation, sampling) = (InterpolationKind::Flat, None);
        }
        let mut v = InterfaceVar::new(
            io_name(self.names.get(&g.id).map(|s| s.as_str()), loc, patch),
            gt.clone(),
            loc,
            format!("{name}{vtx}"),
            interpolation,
        );
        v.sampling = sampling;
        v.index = idx;
        v.per_vertex = per_vertex;
        v.patch = if mesh_out { self.deco(g.id, Decoration::PerPrimitiveEXT).is_some() } else { patch };
        if is_gs_out {
            v.stream = Some(stream);
        }
        if dir_in { self.inputs.push(v.into_ref()) } else { self.outputs.push(v.into_ref()) }
        let off = self.deco0(g.id, Decoration::Offset).map(|x| x as i64);
        if let (false, Some(off), Some(xb), false) = (dir_in, off, xfb_buffer, per_vertex) {
            self.xfb_var(&name, &gt, xb, off, stream);
        }
        Ok(())
    }

    /// Transform feedback capture of an output (XfbBuffer / Offset decorations): one varying per basic-typed value
    /// or array of basic values; structs and arrays of aggregates are split (like Mesa's nir_gather_xfb_info).
    pub(crate) fn xfb_var(&mut self, acc: &str, t: &GType, buffer: i64, offset: i64, stream: i64) {
        fn align(x: &GType) -> i64 {
            if contains_double(x) { 8 } else { 4 }
        }
        fn size(x: &GType) -> i64 {
            match x {
                GType::Scalar(s) => if *s == ScalarKind::Double { 8 } else { 4 },
                GType::Vector(s, n) => *n as i64 * if *s == ScalarKind::Double { 8 } else { 4 },
                GType::Matrix(m) => m.c as i64 * m.r as i64 * if m.d { 8 } else { 4 },
                GType::Array(of, n) => (*n).max(0) * size(of),
                GType::Struct(s) => s.fields.iter().fold(0, |n, f| round_up(n, align(&f.ty)) + size(&f.ty)),
                _ => 0,
            }
        }
        fn basic(x: &GType) -> bool {
            matches!(x, GType::Scalar(_) | GType::Vector(..) | GType::Matrix(_))
        }
        fn rec(s: &mut SpirvFrontend, x: &GType, a: &str, off: i64, buffer: i64, stream: i64) {
            let arr_of_basic = matches!(x, GType::Array(of, _) if basic(of));
            if basic(x) || arr_of_basic {
                let leaf = if let GType::Array(of, _) = x { (**of).clone() } else { x.clone() };
                s.xfb_varyings.push(XfbVarying {
                    name: String::new(),
                    size: if let GType::Array(_, n) = x { *n } else { 1 },
                    gl_type: gl_type_enum(&leaf) as i64,
                    buffer,
                    offset: off,
                });
                let mut o = off;
                for l in io_leaves(x, a) {
                    let n = if let GType::Vector(_, n) = &l.ty { *n as i64 } else { 1 };
                    s.xfb_items.push(XfbItem { buffer, offset: o, acc: l.acc, ty: l.ty, stream: if stream != 0 { Some(stream) } else { None } });
                    o += 4 * n;
                }
                return;
            }
            if let GType::Array(of, n) = x {
                let es = round_up(size(of), align(of));
                for i in 0..*n {
                    rec(s, of, &format!("{a}[{i}]"), off + i * es, buffer, stream);
                }
                return;
            }
            if let GType::Struct(st) = x {
                let mut o = off;
                for f in &st.fields {
                    o = round_up(o, align(&f.ty));
                    rec(s, &f.ty, &format!("{a}.{}", f.name), o, buffer, stream);
                    o += size(&f.ty);
                }
            }
        }
        rec(self, t, acc, offset, buffer, stream);
    }

    pub(crate) fn leaf_kind(&self, ty: u32) -> R<Option<ScalarKind>> {
        self.enter()?;
        let r = self.leaf_kind_inner(ty);
        self.leave();
        r
    }

    fn leaf_kind_inner(&self, ty: u32) -> R<Option<ScalarKind>> {
        match self.t(ty)? {
            SType::Array { elem, .. } | SType::RuntimeArray { elem } => self.leaf_kind(elem),
            SType::Struct { members } => {
                let mut found = None;
                for m in &members {
                    let k = self.leaf_kind(*m)?;
                    if found.is_none() && k == Some(ScalarKind::Bool) {
                        found = k;
                    }
                }
                Ok(found.or(Some(ScalarKind::Float)))
            }
            _ => Ok(self.scalar_kind_of(ty)),
        }
    }
}

/// The built-in inputs of a compute shader that are the same in every invocation of the workgroup, which WGSL's analysis
/// cannot see once they are in private variables (where the translation keeps them for every function): the workgroup's
/// id and count, the subgroup size and the number of subgroups. See `SpirvFrontend::emit_function`.
pub(crate) const WORKGROUP_UNIFORM_INPUTS: [&str; 4] = ["gl_WorkGroupID", "gl_NumWorkGroups", "spvSg_gl_SubgroupSize", "spvSg_gl_NumSubgroups"];
