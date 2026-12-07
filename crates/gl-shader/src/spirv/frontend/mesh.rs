//! Task and mesh shaders (`SPV_EXT_mesh_shader`, `VK_EXT_mesh_shader`).
//!
//! WebGPU has neither stage. Both are translated as compute shaders: the embedder's entry point calls the translated `main` once
//! for each invocation of a workgroup and moves what the workgroup produced to where the next stage reads it (see [`MeshInfo`]).
//! A mesh shader's outputs are arrays of hundreds of vertices and primitives, far more than a workgroup's shared memory
//! holds, so the variables are members of `_WMOut`, the struct of one workgroup's outputs, that the embedder binds as the
//! array `_wmo` of them: the module refers to its workgroup's as `_wmo[_wm_g]`. The payload a task shader hands to the mesh
//! workgroups it launches is a workgroup variable of the task shader and `_wt_pay[_wt_t]` for the mesh shader.
use std::rc::Rc;

use crate::spirv::spirv::{BuiltIn, Decoration, Instruction};
use crate::translator::stage_types::{MeshBuiltinOut, MeshInfo, MeshMember, MeshPayload, MeshStage, SpirvEnv};
use crate::types::{round_up, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;

/// The built-ins a mesh shader outputs: the name of the variable the vertex stage that draws them reads (empty: the shader's
/// indices) and whether there is one for each primitive rather than each vertex.
fn mesh_builtin(b: u32) -> Option<(&'static str, bool)> {
    Some(match b {
        BuiltIn::Position => ("gl_Position", false),
        BuiltIn::PointSize => ("gl_PointSize", false),
        BuiltIn::ClipDistance => ("gl_ClipDistance", false),
        BuiltIn::CullDistance => ("gl_CullDistance", false),
        BuiltIn::PrimitiveId => ("gl_PrimitiveID", true),
        BuiltIn::Layer => ("gl_Layer", true),
        BuiltIn::ViewportIndex => ("gl_ViewportIndex", true),
        BuiltIn::PrimitiveShadingRateKHR => ("gl_PrimitiveShadingRateEXT", true),
        BuiltIn::CullPrimitiveEXT => ("gl_CullPrimitiveEXT", true),
        BuiltIn::PrimitivePointIndicesEXT | BuiltIn::PrimitiveLineIndicesEXT | BuiltIn::PrimitiveTriangleIndicesEXT | BuiltIn::PrimitiveIndicesNV => ("", true),
        _ => return None,
    })
}

/// The built-ins `SPV_NV_mesh_shader` mesh outputs may also have, which the extensions they belong to (`NV_viewport_array2`,
/// `NVX_multiview_per_view_attributes`) are not offered for: glslang declares them in the blocks all the same, and they are no outputs.
fn nv_unused_builtin(b: u32) -> bool {
    matches!(
        b,
        BuiltIn::ViewportMaskNV
            | BuiltIn::PositionPerViewNV
            | BuiltIn::ViewportMaskPerViewNV
            | BuiltIn::ClipDistancePerViewNV
            | BuiltIn::CullDistancePerViewNV
            | BuiltIn::LayerPerViewNV
    )
}

impl SpirvFrontend {
    /// The module-scope variables the translated code shares with the embedder's entry point.
    pub(crate) fn mesh_prepare(&mut self) {
        // (Whether the invocation is the first of its workgroup, whose word the outputs the whole workgroup states are.)
        if self.mesh.is_some() {
            self.global_decls.push("var<private> _wm_lead: bool;".to_string());
        }
        match self.mesh {
            Some(MeshStage::Mesh) => {
                // The number of this workgroup among those the pass runs, the task workgroup that launched it, and the number of
                // vertices and primitives the shader said it outputs (`OpSetMeshOutputsEXT`).
                self.global_decls.push("var<private> _wm_g: u32;".to_string());
                self.global_decls.push("var<private> _wt_t: u32;".to_string());
                self.global_decls.push("var<workgroup> _wm_cnt: vec2<u32>;".to_string());
            }
            Some(MeshStage::Task) => self.global_decls.push("var<workgroup> _wt_dim: vec3<u32>;".to_string()),
            None => {}
        }
    }

    /// The module's declarations as the embedder needs them (`None` for a shader that is not a task or mesh shader). The built-ins
    /// of the blocks `body` never refers to are not outputs (glslang declares all the members of a block).
    pub(crate) fn mesh_finish(&mut self, body: &str) -> Option<MeshInfo> {
        self.mesh?;
        let mut info = self.mesh_info.clone();
        info.builtins.retain(|b| {
            let (prefix, suffix) = b.acc.split_once("$k").unwrap_or((&b.acc, ""));
            let used = body.split(prefix).skip(1).any(|rest| suffix.is_empty() || rest.lines().next().is_some_and(|l| l.contains(suffix)));
            if !used {
                if let Some((name, _)) = mesh_builtin(b.builtin) {
                    if !name.is_empty() {
                        self.builtin_outputs.shift_remove(name);
                    }
                }
            }
            used
        });
        let (mut offset, mut align) = (0, 4);
        for m in &info.members {
            offset = round_up(offset, m.align) + m.bytes;
            align = align.max(m.align);
        }
        info.out_bytes = round_up(offset.max(4), align);
        Some(info)
    }

    /// The size and alignment in bytes of a value of type `ty` in a buffer, as the WGSL type of it lays it out (a boolean is a word).
    pub(crate) fn mesh_layout(&self, ty: u32) -> R<(i64, i64)> {
        self.enter()?;
        let r = self.mesh_layout_inner(ty);
        self.leave();
        r
    }

    fn mesh_layout_inner(&self, ty: u32) -> R<(i64, i64)> {
        Ok(match self.t(ty)? {
            SType::Bool => (4, 4),
            SType::Int { width, .. } | SType::Float { width } => {
                if width == 64 {
                    (8, 8)
                } else {
                    (4, 4)
                }
            }
            SType::Vector { comp, n } => {
                if self.is64(comp) {
                    (8 * n, 8)
                } else {
                    match n {
                        2 => (8, 8),
                        3 => (12, 16),
                        _ => (16, 16),
                    }
                }
            }
            SType::Matrix { col, n } => {
                let SType::Vector { n: rows, .. } = self.t(col)? else { return fail("a matrix of something but vectors") };
                if self.is_double(col) {
                    (8 * rows * n, 8)
                } else if rows == 2 {
                    (8 * n, 8)
                } else {
                    (16 * n, 16)
                }
            }
            SType::Array { elem, len } => {
                let (size, align) = self.mesh_layout(elem)?;
                (round_up(size, align) * len, align)
            }
            SType::Struct { members } => {
                let (mut offset, mut align) = (0, 1);
                for m in &members {
                    let (size, a) = self.mesh_layout(*m)?;
                    offset = round_up(offset, a) + size;
                    align = align.max(a);
                }
                (round_up(offset, align), align)
            }
            o => return fail(format!("type {} cannot be an output of a mesh shader", o.k())),
        })
    }

    /// Whether a value of type `ty` has a boolean in it.
    fn has_bool(&self, ty: u32) -> R<bool> {
        self.enter()?;
        let r = match self.t(ty)? {
            SType::Bool => Ok(true),
            SType::Vector { comp, .. } => Ok(self.scalar_kind_of(comp) == Some(ScalarKind::Bool)),
            SType::Array { elem, .. } | SType::RuntimeArray { elem } => self.has_bool(elem),
            SType::Struct { members } => {
                let mut found = Ok(false);
                for m in &members {
                    match self.has_bool(*m) {
                        Ok(false) => {}
                        other => {
                            found = other;
                            break;
                        }
                    }
                }
                found
            }
            _ => Ok(false),
        };
        self.leave();
        r
    }

    /// The representation of a value of type `ty` in a buffer (what `natural_rep` gives, but for the booleans, which are words)
    /// and the WGSL type of it.
    pub(crate) fn storage_rep(&mut self, ty: u32) -> R<(RepRef, String)> {
        if !self.has_bool(ty)? {
            return self.natural_rep(ty);
        }
        self.enter()?;
        let r = self.storage_rep_inner(ty);
        self.leave();
        r
    }

    fn storage_rep_inner(&mut self, ty: u32) -> R<(RepRef, String)> {
        match self.t(ty)? {
            SType::Bool => Ok((Rc::new(Rep::Bool), "u32".to_string())),
            SType::Array { elem, len } => {
                let el = self.storage_rep(elem)?;
                let wgsl = format!("array<{}, {len}>", el.1);
                Ok((Rc::new(Rep::Arr { elem: el.0, wrap: false, wgsl: wgsl.clone(), elem_type: elem, len }), wgsl))
            }
            SType::Struct { members } => {
                let fns = self.field_names(ty)?;
                let mut fields = Vec::new();
                let mut lines = Vec::new();
                for (i, m) in members.iter().enumerate() {
                    let f = self.storage_rep(*m)?;
                    lines.push(format!("  {}: {},", fns[i], f.1));
                    fields.push(f.0);
                }
                let name = format!("{}s", self.struct_name(ty));
                if self.struct_done.insert(name.clone()) {
                    self.struct_defs.push(format!("struct {name} {{\n{}\n}}", lines.join("\n")));
                }
                Ok((Rc::new(Rep::Struct { wgsl: name.clone(), fields, names: fns, ty }), name))
            }
            _ => fail("a vector of booleans cannot be an output of a mesh shader"),
        }
    }

    /// Declares the output variable `g` of a mesh shader as the member `name` of `_WMOut`: its pointer, and the expression of the
    /// array of the vertices (or primitives) the workgroup outputs.
    pub(crate) fn mesh_member(&mut self, g: &Global, name: &str) -> R<(String, RepRef)> {
        if g.init.is_some() {
            return fail("the outputs of a mesh shader cannot have initializers");
        }
        let (rep, wgsl) = self.storage_rep(g.pointee)?;
        let (bytes, align) = self.mesh_layout(g.pointee)?;
        self.mesh_info.members.push(MeshMember { name: name.to_string(), wgsl, bytes, align });
        Ok((format!("_wmo[_wm_g].{name}"), rep))
    }

    /// Whether `g` is an array of blocks of built-ins (`gl_MeshVerticesEXT`, `gl_MeshPrimitivesEXT`).
    pub(crate) fn is_mesh_builtin_block(&self, g: &Global) -> R<bool> {
        let SType::Array { elem, .. } = self.t(g.pointee)? else { return Ok(false) };
        Ok(matches!(self.t(elem)?, SType::Struct { .. }) && self.member_deco(elem, 0, Decoration::BuiltIn).is_some())
    }

    /// An output of a mesh shader that is a built-in, or an array of blocks of them.
    pub(crate) fn declare_mesh_builtin_output(&mut self, g: &Global) -> R<()> {
        let SType::Array { elem, .. } = self.t(g.pointee)? else { return fail("the outputs of a mesh shader are arrays") };
        let name = self.var_name(g.id, "mb");
        let (base, rep) = self.mesh_member(g, &name)?;
        self.global_vals.insert(g.id, Val::Ptr(Ptr::reference(base.clone(), rep, g.pointee)));
        let array_len = |s: &Self, ty: u32| match s.t(ty) {
            Ok(SType::Array { len, .. }) => len,
            _ => 0,
        };
        if let Some(b) = self.deco0(g.id, Decoration::BuiltIn) {
            let len = array_len(self, elem);
            return self.mesh_builtin_output(b, format!("{base}[$k]"), len);
        }
        let SType::Struct { members } = self.t(elem)? else { return fail("an output of a mesh shader is an array of blocks of built-ins") };
        let fns = self.field_names(elem)?;
        for (i, m) in members.iter().enumerate() {
            let Some(b) = self.member_deco0(elem, i, Decoration::BuiltIn) else { continue };
            let len = array_len(self, *m);
            self.mesh_builtin_output(b, format!("{base}[$k].{}", fns[i]), len)?;
        }
        Ok(())
    }

    fn mesh_builtin_output(&mut self, b: u32, acc: String, len: i64) -> R<()> {
        if nv_unused_builtin(b) {
            return Ok(());
        }
        let Some((name, per_primitive)) = mesh_builtin(b) else { return fail(format!("built-in {b} is not an output of a mesh shader")) };
        if !name.is_empty() {
            self.builtin_outputs.insert(name.to_string());
        }
        self.mesh_info.builtins.push(MeshBuiltinOut { builtin: b, per_primitive, acc, len });
        Ok(())
    }

    /// `SPV_NV_mesh_shader`: `gl_TaskCountNV`, the number of mesh workgroups a task workgroup launches (a row of them: the
    /// dimensions are `_wt_dim`), and `gl_PrimitiveCountNV`, the primitives of a mesh workgroup (`_wm_cnt.y`). Both are variables
    /// a shader stores to, in the invocations of the workgroup that say so (they all say the same). `false` for anything else.
    pub(crate) fn declare_nv_count(&mut self, g: &Global, builtin: u32) -> R<bool> {
        let target = match (self.mesh, builtin) {
            (Some(MeshStage::Task), BuiltIn::TaskCountNV) => {
                self.mesh_info.emits = true;
                "_wt_dim.x"
            }
            (Some(MeshStage::Mesh), BuiltIn::PrimitiveCountNV) => "_wm_cnt.y",
            _ => return Ok(false),
        };
        let (rep, _) = self.natural_rep(g.pointee)?;
        self.global_vals.insert(g.id, Val::Ptr(Ptr::reference(target, rep, g.pointee)));
        Ok(true)
    }

    /// Whether `g` is what a task shader hands to its mesh shaders in `SPV_NV_mesh_shader`: a variable (or a block of them) decorated
    /// `PerTaskNV`, an output of the task shader and an input of the mesh shader.
    pub(crate) fn is_per_task(&self, g: &Global) -> bool {
        self.deco(g.id, Decoration::PerTaskNV).is_some() || self.member_deco(g.pointee, 0, Decoration::PerTaskNV).is_some()
    }

    /// The payload variable (`TaskPayloadWorkgroupEXT`, or `PerTaskNV` in NV's): workgroup memory of a task shader, which the mesh
    /// shaders it launches read from the table of payloads.
    pub(crate) fn declare_task_payload(&mut self, g: &Global) -> R<()> {
        let Some(stage) = self.mesh else { return fail("a task payload outside of a task or mesh shader") };
        // (8 and 16-bit components keep their size, in words that the shaders reach by offset like the memory of a workgroup.)
        if self.env == SpirvEnv::Vulkan && (self.has_narrow_scalars(g.pointee) || self.features.shared_in_buffer) {
            return self.declare_raw_task_payload(g, stage);
        }
        let (rep, wgsl) = self.storage_rep(g.pointee)?;
        let (bytes, align) = self.mesh_layout(g.pointee)?;
        let name = self.var_name(g.id, "payload");
        let mut hand_over = None;
        let p = if stage == MeshStage::Task {
            self.global_decls.push(format!("var<workgroup> {name}: {wgsl};"));
            // (A payload with atomic words is handed over by a function that copies them one by one.)
            if self.declare_atomic_hand_over(&rep, g.pointee, "_wt_hand", &name, "_wt_pay")? {
                hand_over = Some("_wt_hand".to_string());
            }
            Ptr::reference(name.clone(), rep, g.pointee)
        } else {
            let mut p = Ptr::reference("_wt_pay[_wt_t]", rep, g.pointee);
            p.readonly = true;
            p
        };
        self.global_vals.insert(g.id, Val::Ptr(p));
        // (The size of an element of the table of payloads: the array stride of the type.)
        self.mesh_info.payload = Some(MeshPayload { var: name, wgsl, bytes: round_up(bytes, align), hand_over });
        Ok(())
    }

    /// The payload of 8 or 16-bit components as words: an array of atomic words the task shader hands over to the table, and the
    /// word `i` of its element `_wt_t` for the mesh shader.
    fn declare_raw_task_payload(&mut self, g: &Global, stage: MeshStage) -> R<()> {
        let name = self.var_name(g.id, "payload");
        let mut hand_over = None;
        let words = if stage == MeshStage::Task && self.features.shared_in_buffer {
            let words = ((self.wg_layout(g.pointee)?.0 + 3) / 4).max(1);
            let (p, at) = self.wg_buffer_ptr(g.pointee, words, None);
            self.global_vals.insert(g.id, Val::Ptr(p));
            self.global_decls.push(format!(
                "fn _wt_hand(vk_i: u32) {{\n  for (var vk_k = 0u; vk_k < {words}u; vk_k++) {{ _wt_pay[vk_i][vk_k] = atomicLoad(&_wg_mem[(_wg_b + {at}u) / 4u + vk_k]); }}\n}}"
            ));
            hand_over = Some("_wt_hand".to_string());
            words
        } else if stage == MeshStage::Task {
            let words = self.declare_packed_words(g, &name)?;
            self.global_decls.push(format!(
                "fn _wt_hand(vk_i: u32) {{\n  for (var vk_k = 0u; vk_k < {words}u; vk_k++) {{ _wt_pay[vk_i][vk_k] = atomicLoad(&{name}[vk_k]); }}\n}}"
            ));
            hand_over = Some("_wt_hand".to_string());
            words
        } else {
            let words = ((self.wg_layout(g.pointee)?.0 + 3) / 4).max(1);
            self.global_decls.push(format!("fn {name}_ld(i: u32) -> u32 {{ return _wt_pay[_wt_t][min(i, {}u)]; }}", words - 1));
            let mut p = Ptr::new(PKind::Raw, "", rep_nat(), g.pointee);
            p.raw = Some(Box::new(RawPtr::root(&name)));
            p.readonly = true;
            self.global_vals.insert(g.id, Val::Ptr(p));
            words
        };
        self.mesh_info.payload = Some(MeshPayload { var: name, wgsl: format!("array<u32, {words}>"), bytes: words * 4, hand_over });
        Ok(())
    }

    /// `OpSetMeshOutputsEXT`: the vertices and primitives the workgroup outputs (every invocation says the same; the first one's word
    /// is the one that counts, which is what a shader that does not agree gets).
    pub(crate) fn emit_set_mesh_outputs(&mut self, ins: &Instruction) -> R<()> {
        if self.mesh != Some(MeshStage::Mesh) {
            return fail("OpSetMeshOutputsEXT is only allowed in mesh shaders");
        }
        let w = &ins.w;
        let vertices = self.as_kind(w[0], ScalarKind::Uint)?;
        let primitives = self.as_kind(w[1], ScalarKind::Uint)?;
        let (mv, mp) = (self.mesh_info.max_vertices, self.mesh_info.max_primitives);
        self.emit(&format!("if (_wm_lead) {{ _wm_cnt = vec2<u32>(min({vertices}, {mv}u), min({primitives}, {mp}u)); }}"));
        Ok(())
    }

    /// `OpEmitMeshTasksEXT`: the number of mesh workgroups the task workgroup launches (every invocation says the same, the first
    /// one's counts); the shader
    /// ends, and the embedder's entry point stores them with the payload.
    pub(crate) fn emit_mesh_tasks(&mut self, w: &[u32]) -> R<()> {
        if self.mesh != Some(MeshStage::Task) {
            return fail("OpEmitMeshTasksEXT is only allowed in task shaders");
        }
        let x = self.as_kind(w[0], ScalarKind::Uint)?;
        let y = self.as_kind(w[1], ScalarKind::Uint)?;
        let z = self.as_kind(w[2], ScalarKind::Uint)?;
        self.mesh_info.emits = true;
        self.emit(&format!("if (_wm_lead) {{ _wt_dim = vec3<u32>({x}, {y}, {z}); }}"));
        Ok(())
    }

    /// Execution modes of a mesh shader.
    pub(crate) fn mesh_mode(&mut self, mode: u32, count: u32) -> bool {
        use crate::spirv::spirv::ExecutionMode as M;
        use crate::translator::stage_types::MeshPrimitive as P;
        if self.mesh != Some(MeshStage::Mesh) {
            return false;
        }
        match mode {
            M::OutputVertices => self.mesh_info.max_vertices = i64::from(count),
            M::OutputPrimitivesEXT => self.mesh_info.max_primitives = i64::from(count),
            M::OutputPoints => self.mesh_info.primitive = P::Points,
            M::OutputLinesEXT => self.mesh_info.primitive = P::Lines,
            M::OutputTrianglesEXT => self.mesh_info.primitive = P::Triangles,
            _ => return false,
        }
        true
    }
}
