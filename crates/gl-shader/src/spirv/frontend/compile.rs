//! Compilation: entry point compile(), execution modes, prescan. Ports `src/spirv/frontend/compile.ts`.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::layout::LayoutEmitter;
use crate::spirv::spirv::{BuiltIn, Decoration, ExecutionMode, ExecutionModel, ImageOperands, Instruction, Op, StorageClass as SC};
use crate::translator::stage_types::{
    DescriptorTable, FragCoordConvention, GsInput, GsOutput, ShaderStage, SpirvEnv, TessDomain, TessOrder, TessSpacing, TranslatedStage, XfbDeclInfo,
};
use crate::translator::util::INF_VAR;
use crate::types::round_up;

use super::base::SpirvFrontend;
use super::calls_atomics::{LockKeys, LOCKS_BY_ADDRESS};
use super::ir::*;
use super::types::cval_number;

/// The image operands of the Vulkan memory model: the access is seen by the other invocations (and orders against theirs).
const ORDERING_OPERANDS: u32 =
    ImageOperands::MakeTexelAvailable | ImageOperands::MakeTexelVisible | ImageOperands::NonPrivateTexel | ImageOperands::VolatileTexel;

impl SpirvFrontend {
    // ===========================================================================
    // Compilation

    pub fn compile(mut self, entry_name: &str) -> R<TranslatedStage> {
        self.parse()?;
        // (A task or mesh shader is the entry point of either extension's execution model.)
        let (model, nv_model) = match self.mesh {
            Some(crate::translator::stage_types::MeshStage::Task) => (ExecutionModel::TaskEXT, ExecutionModel::TaskNV),
            Some(crate::translator::stage_types::MeshStage::Mesh) => (ExecutionModel::MeshEXT, ExecutionModel::MeshNV),
            None => (stage_model(self.stage), u32::MAX),
        };
        let Some(ep_idx) = self.entry_points.iter().position(|e| e.name == entry_name && (e.model == model || e.model == nv_model)) else {
            return fail(format!("no {} entry point named '{entry_name}'", self.stage.as_str()));
        };
        self.mesh_info.nv = self.entry_points[ep_idx].model == nv_model;
        let ep_fn = self.entry_points[ep_idx].fn_;
        let ep_iface = self.entry_points[ep_idx].iface.clone();

        // Reachable functions and referenced globals.
        let mut reach: Vec<Rc<SpvFn>> = Vec::new();
        let mut seen: HashSet<u32> = HashSet::new();
        self.visit_fn(ep_fn, &mut reach, &mut seen)?;
        self.heap_resources(&reach)?;
        let mut used: HashSet<u32> = ep_iface.iter().copied().collect();
        for f in &reach {
            for b in &f.blocks {
                for i in b.phis.iter().chain(b.body.iter()).chain(std::iter::once(&b.term)) {
                    for x in i.w.iter() {
                        if self.globals.contains_key(x) {
                            used.insert(*x);
                        }
                    }
                }
            }
            for v in &f.vars {
                if v.w.len() > 3 && self.globals.contains_key(&v.w[3]) {
                    used.insert(v.w[3]);
                }
            }
        }
        used.extend(self.heap_arrays.values().map(|(array, _)| *array));
        // Loose default-block uniforms with an explicit location are uniforms of the program even when the entry point
        // does not use them (glUniform* at their location is no error; piglit arb_spirv_extensions post_depth_coverage).
        let gl: Vec<Global> = self.globals.values().cloned().collect();
        for g in &gl {
            if g.sc == SC::UniformConstant && self.deco(g.id, Decoration::Location).is_some() && !self.contains_opaque_type(g.pointee) {
                used.insert(g.id);
            }
        }

        self.execution_modes(ep_fn)?;
        self.mesh_prepare();
        self.find_aborting(&reach);
        self.find_barriers(&reach);
        self.find_sg_fns(&reach);
        self.clock_used = reach.iter().any(|f| f.blocks.iter().any(|b| b.body.iter().any(|i| i.op == Op::ReadClockKHR)));
        self.prescan(&reach)?;
        self.scan_opaque_flow(&reach);
        let mut used_globals: Vec<Global> = gl.into_iter().collect();
        used_globals.sort_by_key(|g| g.id);
        let used_globals: Vec<Global> = used_globals.into_iter().filter(|g| used.contains(&g.id)).collect();
        self.plan_components(&used_globals)?;
        self.vp_setup(&used_globals, &reach)?;
        self.wide_setup(&used_globals)?;
        self.plan_workgroup_shared(&used_globals)?;
        for g in &used_globals {
            self.declare_global(g)?;
        }
        let mut main_name = String::new();
        for f in &reach {
            let name = self.fn_name(f.id);
            if f.id == ep_fn {
                main_name = name;
            }
            self.emit_function(f, f.id == ep_fn)?;
        }
        self.emit_alias_variants()?;

        // Accesses are known exactly: storage blocks this stage never writes are bound read-only (a read-write
        // binding would conflict with the read-only one of a vertex shader using the same buffer).
        for b in &self.blocks {
            let mut b = b.borrow_mut();
            if b.kind == crate::translator::stage_types::BlockKind::Ssbo && !b.written {
                b.readonly = true;
            }
        }
        // Built-ins and features the GLSL emitters used through the translator (subgroup operations: the
        // gl_SubGroupInvocationARB / gl_SubGroupSizeARB privates the linker assigns, gl_LocalInvocationIndex, ...).
        if self.tr.enables.contains("subgroups") {
            self.enables.insert("subgroups".to_string());
        }
        let tri_inputs: Vec<String> = self.tr.builtin_inputs.iter().cloned().collect();
        for n in tri_inputs {
            if self.builtin_inputs.contains(&n) || self.builtin_outputs.contains(&n) {
                continue;
            }
            let prefix = format!("var<private> {n}:");
            if let Some(decl) = self.tr.globals.iter().find(|g| g.starts_with(&prefix)) {
                let decl = decl.clone();
                self.global_decls.push(decl);
            }
            self.builtin_inputs.insert(n);
        }
        // The group memory of a compute derivative group (the derivatives and quad operations exchange values through it), and the
        // word that the condition of a branch with a barrier in it goes through.
        for prefix in ["var<workgroup> _w_dsh:", "var<workgroup> _w_uc:"] {
            if let Some(decl) = self.tr.globals.iter().find(|g| g.starts_with(prefix)) {
                let decl = decl.clone();
                self.global_decls.push(decl);
            }
        }
        // The state of the emulated subgroups (`gl_shader::subgroup_emu`), or of the predicated functions on native ones.
        let emulated = self.tr.enables.contains(crate::subgroup_emu::ENABLE);
        if emulated {
            self.enables.insert(crate::subgroup_emu::ENABLE.to_string());
        }
        if emulated || self.tr.enables.contains(crate::subgroup_emu::PREDICATED) {
            let decls: Vec<String> = self.tr.globals.iter().filter(|g| g.starts_with("var<private> _wsg_") || g.starts_with("var<workgroup> _wsg_")).cloned().collect();
            self.global_decls.extend(decls);
        }
        let mut parts: Vec<String> = Vec::new();
        if self.features.wide_indexing {
            parts.push(super::raw::WIDE_HELPERS.to_string());
        }
        parts.extend(self.struct_defs.iter().cloned());
        parts.extend(self.global_decls.iter().cloned());
        parts.extend(self.tr.helper_defs.values().cloned());
        parts.extend(self.fn_texts.iter().cloned());
        parts.extend(self.vp_dispatchers());
        if self.bda_used {
            self.enables.insert("bda".to_string());
        }
        if self.bda_writes {
            self.enables.insert("bda_write".to_string());
        }
        if self.abort_used {
            self.enables.insert("abort".to_string());
        }
        if let Some(LockKeys::By(space)) = &self.lock_keys {
            self.enables.insert(format!("{LOCKS_BY_ADDRESS}{space}"));
        }
        let mut body = parts.join("\n");
        if body.contains(INF_VAR) {
            body = format!("var<private> {INF_VAR}: u32 = 0x7f800000u;\n{body}");
        }
        let half_vectors = body.contains("spvF16x2") || body.contains("spvF16x4");
        if half_vectors {
            body = format!("{}\n{body}", super::narrow::F16_VEC_BITS);
        }
        if half_vectors || body.contains("spvF16Enc(") || body.contains("spvF16Dec(") {
            body = format!("{}\n{body}", super::narrow::F16_BITS);
        }
        let mesh = self.mesh_finish(&body);
        let layout = std::mem::replace(&mut self.tr.layout, LayoutEmitter::with_names(self.tr.names.clone()));
        let coherent_fence = layout.fence;
        let mut st = TranslatedStage::new(self.stage, 460, layout);
        st.es_version = 0;
        st.spirv = true;
        st.body = body;
        st.inputs = self.inputs.clone();
        st.outputs = self.outputs.clone();
        st.builtin_inputs = self.builtin_inputs.clone();
        st.builtin_outputs = self.builtin_outputs.clone();
        st.builtin_sampling = self.builtin_sampling.clone();
        st.default_uniforms = self.default_uniforms.clone();
        st.samplers = self.tr.samplers.clone();
        st.images = self.tr.images.clone();
        st.blocks = self.blocks.clone();
        st.atomic_counters = self.atomic_counters.values().cloned().collect();
        st.workgroup_size = self.workgroup_size;
        st.shared_bytes = self.wg_buffer_bytes as u32;
        st.workgroup_bytes = (self.workgroup_bytes + self.wg_shared_words * 4) as u32;
        st.derivative_group = self.tr.derivative_group;
        st.enables = self.enables.clone();
        st.early_fragment_tests = self.early_fragment_tests;
        st.post_depth_coverage = self.post_depth_coverage;
        st.interlock = self.interlock;
        st.const_pool = self.const_pool.clone();
        st.main_fn = main_name;
        st.main_args = Vec::new();
        st.uses_default_block = self.uses_default_block || self.tr.uses_default_block;
        st.warnings = self.warnings.iter().chain(self.tr.warnings.iter()).cloned().collect();
        st.writes_frag_depth = self.writes_frag_depth;
        st.coherent_fence = coherent_fence;
        st.frag_coord_convention = if self.origin_upper_left || self.pixel_center_integer {
            Some(FragCoordConvention { upper_left: self.origin_upper_left, center_integer: self.pixel_center_integer })
        } else {
            None
        };
        st.workgroup_size_declared = self.stage == ShaderStage::Compute;
        st.geometry = if self.stage == ShaderStage::Geometry { Some(self.gs.clone()) } else { None };
        st.mesh = mesh;
        st.tess = if self.stage == ShaderStage::TessControl || self.stage == ShaderStage::TessEvaluation { Some(self.tess.clone()) } else { None };
        st.xfb_decl = if self.xfb_mode && !self.xfb_items.is_empty() { Some(self.xfb_decl()?) } else { None };
        // Textures read by sparse lookups (bound with a page residency record).
        st.sparse_tex = Some(self.tr.sparse_tex_vars.clone());
        if self.env == SpirvEnv::Vulkan {
            st.descriptors = Some(DescriptorTable {
                entries: self.descriptors.clone(),
                tile_reads: self.tile_reads.clone(),
                tile_non_coherent: self.tile_non_coherent,
                sampler_pairs: self.sampler_pairs.clone(),
                push_constants: self.push_blocks.iter().find(|p| p.bank == 0).cloned(),
                push_banks: self.push_blocks.iter().filter(|p| p.bank != 0).cloned().collect(),
                open_heap: self.heap_open.clone(),
                bindless: self.uses_bindless,
                bindless_storage: self.uses_bindless_storage,
                bindless_samplers: self.bindless_samplers.iter().copied().collect(),
            });
        }
        Ok(st)
    }

    fn visit_fn(&self, id: u32, reach: &mut Vec<Rc<SpvFn>>, seen: &mut HashSet<u32>) -> R<()> {
        if !seen.insert(id) {
            return Ok(());
        }
        let Some(f) = self.functions.get(&id).cloned() else { return fail(format!("missing function {id}")) };
        reach.push(f.clone());
        for b in &f.blocks {
            for i in &b.body {
                if i.op == Op::FunctionCall {
                    self.visit_fn(i.w[2], reach, seen)?;
                } else if i.op == Op::CooperativeMatrixPerElementOpEXT {
                    self.visit_fn(i.w[3], reach, seen)?;
                } else if i.op == Op::CooperativeMatrixReduceEXT {
                    self.visit_fn(i.w[4], reach, seen)?;
                }
            }
        }
        Ok(())
    }

    /// Transform feedback layout from the Xfb decorations (indexed by GL binding point).
    pub(crate) fn xfb_decl(&self) -> R<XfbDeclInfo> {
        let mut strides: Vec<i64> = Vec::new();
        let mut set: Vec<bool> = Vec::new();
        for it in &self.xfb_items {
            let n = match &it.ty {
                crate::types::GType::Vector(_, n) => *n as i64,
                _ => 1,
            };
            let end = it.offset.saturating_add(4 * n);
            let b = it.buffer.max(0) as usize;
            // (A sparse array in the TS: a hostile buffer index must not allocate; GL has at most 4 buffers.)
            if b > 4096 {
                return fail(format!("transform feedback buffer {b} is out of range"));
            }
            if strides.len() <= b {
                strides.resize(b + 1, 0);
                set.resize(b + 1, false);
            }
            let prev = if set[b] { strides[b] } else { 0 };
            strides[b] = prev.max(self.xfb_strides.get(&it.buffer).copied().unwrap_or_else(|| round_up(end, 4)));
            set[b] = true;
        }
        let mut varyings = self.xfb_varyings.clone();
        varyings.sort_by(|a, b| a.buffer.cmp(&b.buffer).then(a.offset.cmp(&b.offset)));
        Ok(XfbDeclInfo { items: self.xfb_items.clone(), strides, varyings })
    }

    pub(crate) fn fn_name(&self, id: u32) -> String {
        let s = sanitize(self.names.get(&id).map(|s| s.as_str()));
        format!("{}_{id}", if s.is_empty() { "fn" } else { &s })
    }

    pub(crate) fn execution_modes(&mut self, fn_: u32) -> R<()> {
        let modes: Vec<(u32, Vec<u32>)> = self.modes.get(&fn_).map(|v| v.iter().map(|m| (m.mode, m.args.clone())).collect()).unwrap_or_default();
        for (mode, args) in modes {
            let a = |i: usize| args.get(i).copied().unwrap_or(0);
            if self.mesh_mode(mode, a(0)) {
                continue;
            }
            match mode {
                ExecutionMode::LocalSize => self.workgroup_size = [a(0) as i64, a(1) as i64, a(2) as i64],
                ExecutionMode::LocalSizeId => {
                    self.workgroup_size = [self.const_int(a(0))? as i64, self.const_int(a(1))? as i64, self.const_int(a(2))? as i64];
                }
                // SPV_KHR_compute_shader_derivatives: the compute shader differentiates (and quads) by the group.
                ExecutionMode::DerivativeGroupQuadsKHR => self.tr.derivative_group = Some(crate::translator::base_types::DerivativeGroup::Quads),
                ExecutionMode::DerivativeGroupLinearKHR => self.tr.derivative_group = Some(crate::translator::base_types::DerivativeGroup::Linear),
                // SPV_KHR_maximal_reconvergence: the functions with subgroup operations are emitted predicated (see `predicated`).
                ExecutionMode::MaximallyReconvergesKHR => self.tr.maximal_reconvergence = true,
                ExecutionMode::EarlyFragmentTests => self.early_fragment_tests = true,
                // SPV_AMD_shader_early_and_late_fragment_tests: the tests come before the shader (and again after it).
                ExecutionMode::EarlyAndLateFragmentTestsAMD => {
                    self.enables.insert("_early_and_late".to_string());
                }
                // SPV_KHR_post_depth_coverage (ARB_post_depth_coverage).
                ExecutionMode::PostDepthCoverage => {
                    self.post_depth_coverage = true;
                    self.early_fragment_tests = true;
                }
                ExecutionMode::PixelInterlockOrderedEXT
                | ExecutionMode::PixelInterlockUnorderedEXT
                | ExecutionMode::SampleInterlockOrderedEXT
                | ExecutionMode::SampleInterlockUnorderedEXT
                | ExecutionMode::ShadingRateInterlockOrderedEXT
                | ExecutionMode::ShadingRateInterlockUnorderedEXT => self.interlock = true,
                ExecutionMode::NonCoherentColorAttachmentReadEXT => self.tile_non_coherent |= 1,
                ExecutionMode::NonCoherentDepthAttachmentReadEXT => self.tile_non_coherent |= 2,
                ExecutionMode::NonCoherentStencilAttachmentReadEXT => self.tile_non_coherent |= 4,
                // The shader replaces the depth (whether it writes it or not): the depth it has is not the rasterized one.
                ExecutionMode::DepthReplacing => {
                    self.enables.insert("_depth_replacing".to_string());
                }
                ExecutionMode::DenormFlushToZero => match a(0) {
                    16 => self.ftz16 = true,
                    32 => self.ftz32 = true,
                    _ => {}
                },
                ExecutionMode::FPFastMathDefault => {
                    let flags = self.const_int(a(1))? as u32;
                    self.fm_defaults.insert(a(0), flags);
                }
                ExecutionMode::PixelCenterInteger => self.pixel_center_integer = true,
                ExecutionMode::OriginUpperLeft => self.origin_upper_left = true,
                ExecutionMode::Xfb => self.xfb_mode = true,
                ExecutionMode::Invocations => self.gs.invocations = a(0) as i64,
                ExecutionMode::InputPoints => self.set_gs_input(GsInput::Points, 1),
                ExecutionMode::InputLines => self.set_gs_input(GsInput::Lines, 2),
                ExecutionMode::InputLinesAdjacency => self.set_gs_input(GsInput::LinesAdjacency, 4),
                ExecutionMode::InputTrianglesAdjacency => self.set_gs_input(GsInput::TrianglesAdjacency, 6),
                ExecutionMode::Triangles => {
                    if self.stage == ShaderStage::Geometry {
                        self.set_gs_input(GsInput::Triangles, 3);
                    } else {
                        self.tess.domain = TessDomain::Triangles;
                        self.tess.domain_declared = true;
                    }
                }
                ExecutionMode::Quads => {
                    self.tess.domain = TessDomain::Quads;
                    self.tess.domain_declared = true;
                }
                ExecutionMode::Isolines => {
                    self.tess.domain = TessDomain::Isolines;
                    self.tess.domain_declared = true;
                }
                ExecutionMode::OutputVertices => {
                    if self.stage == ShaderStage::Geometry {
                        self.gs.max_vertices = a(0) as i64;
                        self.gs.max_vertices_declared = true;
                    } else {
                        self.tess.out_vertices = a(0) as i64;
                    }
                }
                ExecutionMode::OutputPoints => self.set_gs_output(GsOutput::Points),
                ExecutionMode::OutputLineStrip => self.set_gs_output(GsOutput::LineStrip),
                ExecutionMode::OutputTriangleStrip => self.set_gs_output(GsOutput::TriangleStrip),
                ExecutionMode::SpacingEqual => self.tess.spacing = TessSpacing::Equal,
                ExecutionMode::SpacingFractionalEven => self.tess.spacing = TessSpacing::FractionalEven,
                ExecutionMode::SpacingFractionalOdd => self.tess.spacing = TessSpacing::FractionalOdd,
                ExecutionMode::VertexOrderCw => self.tess.order = TessOrder::Cw,
                ExecutionMode::VertexOrderCcw => self.tess.order = TessOrder::Ccw,
                ExecutionMode::PointMode => self.tess.point_mode = true,
                _ => {}
            }
        }
        // A constant decorated BuiltIn WorkgroupSize overrides the execution mode.
        for (id, c) in &self.consts {
            if self.deco0(*id, Decoration::BuiltIn) == Some(BuiltIn::WorkgroupSize) {
                if let CVal::A(v) = &c.v {
                    let g = |i: usize| v.get(i).map(cval_number).unwrap_or(f64::NAN) as i64;
                    self.workgroup_size = [g(0), g(1), g(2)];
                }
            }
        }
        // (The derivatives and quad operations of a compute shader are built by the translator, which needs its size.)
        if self.stage == ShaderStage::Compute {
            self.tr.workgroup_size = self.workgroup_size;
            self.tr.workgroup_size_declared = true;
        }
        Ok(())
    }

    fn set_gs_input(&mut self, input: GsInput, verts: i64) {
        self.gs.input = input;
        self.gs.verts = verts;
        self.gs.input_declared = true;
    }

    fn set_gs_output(&mut self, output: GsOutput) {
        self.gs.output = output;
        self.gs.output_declared = true;
    }

    /// Mark memory locations accessed atomically and image access modes.
    pub(crate) fn prescan(&mut self, fns: &[Rc<SpvFn>]) -> R<()> {
        // A stage without a barrier orders the accesses the Vulkan memory model orders by data dependence (see `fence_atomic`), and
        // so does a compute shader whose ordering reaches other workgroups: its barrier only orders those of its workgroup.
        if self.mm_ordered && (self.stage != ShaderStage::Compute || self.mm_wide) {
            self.tr.layout.fence = true;
        }
        let mut chains: HashMap<u32, Instruction> = HashMap::new();
        let mut loads: HashMap<u32, u32> = HashMap::new();
        for f in fns {
            for b in &f.blocks {
                for i in &b.body {
                    if i.op == Op::AccessChain || i.op == Op::InBoundsAccessChain {
                        chains.insert(i.w[1], i.clone());
                    }
                    if i.op == Op::Load || i.op == Op::CopyObject || i.op == Op::Image || i.op == Op::SampledImage {
                        loads.insert(i.w[1], i.w[2]);
                    }
                }
            }
        }
        let (heap_arrays, heap_alias) = (self.heap_arrays.clone(), self.heap_alias.clone());
        let root_var = |mut id: u32| -> u32 {
            for _ in 0..64 {
                // (The image the code reaches in an array of the heap is that array; one it reaches again is the first.)
                if let Some((array, _)) = heap_arrays.get(&id) {
                    return *array;
                }
                if let Some(first) = heap_alias.get(&id) {
                    return *first;
                }
                if let Some(c) = chains.get(&id) {
                    id = c.w[2];
                    continue;
                }
                if let Some(l) = loads.get(&id) {
                    id = *l;
                    continue;
                }
                break;
            }
            id
        };
        for f in fns {
            for b in &f.blocks {
                for i in &b.body {
                    if i.op == Op::ImageTexelPointer || i.op == Op::UntypedImageTexelPointerEXT {
                        // (The untyped one has the type of the image before the pointer.)
                        self.texel_pointers.insert(i.w[1]);
                        self.image_atomics.insert(root_var(i.w[if i.op == Op::ImageTexelPointer { 2 } else { 3 }]));
                    }
                }
            }
        }
        for f in fns {
            for b in &f.blocks {
                for i in &b.body {
                    if i.op >= Op::AtomicLoad && i.op <= Op::AtomicXor || matches!(i.op, Op::AtomicFMinEXT | Op::AtomicFMaxEXT | Op::AtomicFAddEXT) {
                        let ptr = if i.op == Op::AtomicStore { i.w[0] } else { i.w[2] };
                        if !self.texel_pointers.contains(&ptr) {
                            self.mark_atomic(ptr, &chains)?;
                        }
                    } else if matches!(
                        i.op,
                        Op::ImageSampleDrefImplicitLod
                            | Op::ImageSampleDrefExplicitLod
                            | Op::ImageSampleProjDrefImplicitLod
                            | Op::ImageSampleProjDrefExplicitLod
                            | Op::ImageDrefGather
                            | Op::ImageSparseSampleDrefImplicitLod
                            | Op::ImageSparseSampleDrefExplicitLod
                            | Op::ImageSparseDrefGather
                    ) {
                        self.dref_images.insert(root_var(i.w[2]));
                    } else if i.op == Op::ImageRead {
                        self.image_reads.insert(root_var(i.w[2]));
                        if i.w.get(4).is_some_and(|m| m & ORDERING_OPERANDS != 0) {
                            self.image_ordered.insert(root_var(i.w[2]));
                        }
                    } else if i.op == Op::ImageWrite {
                        self.image_writes.insert(root_var(i.w[0]));
                        if i.w.get(3).is_some_and(|m| m & ORDERING_OPERANDS != 0) {
                            self.image_ordered.insert(root_var(i.w[0]));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn mark_atomic(&mut self, ptr: u32, chains: &HashMap<u32, Instruction>) -> R<()> {
        let mut path: Vec<u32> = Vec::new();
        let mut id = ptr;
        let mut guard = 0usize;
        // (An access chain whose base is itself, directly or not, never ends in the TS; it must not run quadratically here.)
        let mut seen: HashSet<u32> = HashSet::new();
        while let Some(c) = chains.get(&id) {
            if !seen.insert(id) {
                return fail("cyclic access chain");
            }
            let mut np: Vec<u32> = c.w.sub(3).to_vec();
            np.extend(path);
            path = np;
            id = c.w[2];
            guard += 1;
            if guard > 1 << 20 {
                break;
            }
        }
        let Some(g) = self.globals.get(&id).cloned() else {
            // A pointer that is a value (a device address, a variable pointer) points into a raw block: the atomic
            // words need no declaration.
            if self.result_types.get(&ptr).is_some_and(|t| self.is_psb_type(*t)) || self.untyped_mode() || self.caps.contains(&super::varptr::CAP_VARIABLE_POINTERS) || self.caps.contains(&super::varptr::CAP_VARIABLE_POINTERS_STORAGE_BUFFER) {
                return Ok(());
            }
            return fail("atomic operation on a non-global pointer");
        };
        if g.sc == SC::AtomicCounter {
            return Ok(());
        }
        if path.is_empty() {
            self.atomic_keys.insert(format!("V{id}"));
            return Ok(());
        }
        let mut ty = g.pointee;
        let mut key = String::new();
        for ix in path {
            let t = self.t(ty)?;
            match t {
                SType::Struct { members } => {
                    let k = self.const_int(ix)?;
                    key = format!("S{ty}.{}", crate::jsnum::fmt(k));
                    ty = members.get(k as usize).copied().unwrap_or(UNDEF);
                }
                SType::Array { elem, .. } | SType::RuntimeArray { elem } => {
                    key = format!("A{ty}");
                    ty = elem;
                }
                SType::Vector { .. } if !key.is_empty() => {
                    break; // a component: the vector is stored as atomic words (atomicLaid)
                }
                _ => return fail("atomic operations on vector components are not supported"),
            }
        }
        self.atomic_keys.insert(key);
        Ok(())
    }
}
