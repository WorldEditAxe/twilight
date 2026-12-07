//! SPIR-V frontend: the `SpirvFrontend` struct (state of the TS partial-class chain, declared in
//! `src/spirv/frontend/base.ts`) and its constructor and decoration accessors. The `impl` blocks live in one file per
//! TS part.
#![allow(dead_code)]
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::{IndexMap, IndexSet};

use crate::subgroup::{subgroup_extensions, PARTITIONED_EXTENSION};
use crate::translator::stage_types::{
    AtomicCounterResourceRef, BlockResourceRef, DefaultUniformDeclRef, DescriptorEntry, GeometryInfo, InterfaceVarRef, PushBlock,
    MeshInfo, MeshStage, ShaderStage, SpirvEnv, TessInfo, TranslateFeatures, TranslateOptions, XfbItem, XfbVarying,
};
use crate::translator::Translator;

use super::ir::*;
use crate::spirv::spirv::{Instruction, SpirvModule};

pub(crate) struct EntryPointInfo {
    pub model: u32,
    pub fn_: u32,
    pub name: String,
    pub iface: Vec<u32>,
}

pub(crate) struct ExecMode {
    pub mode: u32,
    pub args: Vec<u32>,
}

pub(crate) struct ConstEntry {
    pub ty: u32,
    pub v: CVal,
    pub spec: bool,
}

#[derive(Default)]
pub(crate) struct HelperEntry {
    pub ld: Option<String>,
    pub st: Option<String>,
}

pub struct SpirvFrontend {
    pub(crate) tr: Translator,
    pub(crate) module: SpirvModule,
    pub(crate) stage: ShaderStage,
    /// The values of the specialization constants by id (64-bit constants take two words, the first in the low half).
    pub(crate) spec: HashMap<u32, u64>,
    /// The data of the specialization constants of arrays (`OpSpecConstantDataKHR`) by id.
    pub(crate) spec_data: HashMap<u32, Vec<u8>>,
    pub(crate) features: TranslateFeatures,
    /// The environment the module is written for (OpenGL, or Vulkan: descriptors, push constants, separate samplers).
    pub(crate) env: SpirvEnv,
    /// Vulkan environment: the descriptors the stage uses, and its push constant block.
    pub(crate) descriptors: Vec<DescriptorEntry>,
    /// The (texture, sampler) variables of the separate images and samplers the code samples together.
    pub(crate) sampler_pairs: Vec<(String, String)>,
    /// The attachments the shader reads as tile images, and which of their reads are not coherent (see `DescriptorTable`).
    pub(crate) tile_reads: Vec<crate::translator::TileRead>,
    pub(crate) tile_non_coherent: u8,
    /// Vulkan environment: the push constant blocks, one for each bank (`VK_NV_push_constant_bank`; bank 0 without the extension).
    pub(crate) push_blocks: Vec<PushBlock>,
    /// Vulkan environment: image variables looked up with a depth comparison (their texture is a depth texture).
    pub(crate) dref_images: HashSet<u32>,
    /// Vulkan environment: sampler variables used with such an image (comparison samplers).
    pub(crate) dref_samplers: HashSet<u32>,
    /// Vulkan environment: the variables each function parameter passed images or samplers can hold (see `opaque_params.rs`).
    pub(crate) param_roots: HashMap<u32, Vec<u32>>,

    // Module tables
    pub(crate) names: HashMap<u32, String>,
    pub(crate) member_names: HashMap<u32, Vec<Option<String>>>,
    pub(crate) decos: HashMap<u32, IndexMap<u32, Vec<u32>>>,
    pub(crate) member_decos: HashMap<u32, HashMap<u32, IndexMap<u32, Vec<u32>>>>,
    pub(crate) ext_imports: HashMap<u32, String>,
    pub(crate) entry_points: Vec<EntryPointInfo>,
    pub(crate) modes: HashMap<u32, Vec<ExecMode>>,
    pub(crate) types: HashMap<u32, SType>,
    /// The FPEncoding operand of the OpTypeFloat instructions that have one (bfloat16 is 0, the float8 formats 4214 / 4215).
    pub(crate) fenc: HashMap<u32, u32>,
    /// The types of the OCP microscaling formats (SPV_EXT_ocp_microscaling_types), by id: the FPEncoding. They are kept as the
    /// unsigned integers that hold their bits (see `mx.rs`).
    pub(crate) mx: HashMap<u32, u32>,
    pub(crate) consts: IndexMap<u32, ConstEntry>,
    pub(crate) undefs: HashMap<u32, u32>,
    pub(crate) globals: IndexMap<u32, Global>,
    pub(crate) functions: IndexMap<u32, Rc<SpvFn>>,
    pub(crate) result_types: HashMap<u32, u32>,
    /// The ids given to the scalars a loop over a long vector names (`lane_loops.rs`).
    pub(crate) lane_ids: u32,
    /// The first comparison of the header block of the loop being opened takes its constant through the opaque call
    /// (`emit_loop_inner`).
    pub(crate) opaque_bound: bool,
    pub(crate) def_inst: HashMap<u32, Instruction>,

    // Output
    pub(crate) struct_defs: Vec<String>,
    pub(crate) struct_done: HashSet<String>,
    pub(crate) global_decls: Vec<String>,
    pub(crate) fn_texts: Vec<String>,
    pub(crate) warnings: Vec<String>,
    pub(crate) inputs: Vec<InterfaceVarRef>,
    pub(crate) outputs: Vec<InterfaceVarRef>,
    pub(crate) builtin_inputs: IndexSet<String>,
    pub(crate) builtin_outputs: IndexSet<String>,
    pub(crate) builtin_sampling: Vec<(String, &'static str)>,
    pub(crate) default_uniforms: Vec<DefaultUniformDeclRef>,
    pub(crate) blocks: Vec<BlockResourceRef>,
    pub(crate) atomic_counters: IndexMap<i64, AtomicCounterResourceRef>,
    pub(crate) enables: IndexSet<String>,
    pub(crate) uses_default_block: bool,
    pub(crate) writes_frag_depth: bool,
    pub(crate) early_fragment_tests: bool,
    pub(crate) post_depth_coverage: bool,
    /// The fragment shader has a critical section (`SPV_EXT_fragment_shader_interlock`).
    pub(crate) interlock: bool,
    /// DenormFlushToZero for 16 and 32-bit floats: every value of the type that enters the shader or comes out of an
    /// instruction has its denormal flushed (see `flush_denormals`).
    pub(crate) ftz16: bool,
    pub(crate) ftz32: bool,
    /// The result of the instruction being emitted when the instruction cannot make a narrow value that is not one already
    /// (see `keeps_narrow_values`): `def` leaves it unrounded.
    pub(crate) exact_result: Option<u32>,
    /// SPV_KHR_float_controls2: the fast-math flags the entry point gives a float type (FPFastMathDefault), by type id.
    pub(crate) fm_defaults: HashMap<u32, u32>,
    /// The results of the float additions, subtractions (2) and multiplications (1) translated so far: an operation that
    /// does not allow contraction or reassociation does not see them through the compiler's rewrites (see `fcmp`).
    pub(crate) fm_producers: HashMap<u32, u8>,
    pub(crate) workgroup_size: [i64; 3],
    pub(crate) gs: GeometryInfo,
    pub(crate) tess: TessInfo,
    /// A task or mesh shader (`VK_EXT_mesh_shader`; the stage is `Compute`) and what it declares (see `mesh.rs`).
    pub(crate) mesh: Option<MeshStage>,
    pub(crate) mesh_info: MeshInfo,
    /// Xfb execution mode: outputs decorated with XfbBuffer / Offset are captured.
    pub(crate) xfb_mode: bool,
    pub(crate) xfb_strides: HashMap<i64, i64>,
    pub(crate) xfb_items: Vec<XfbItem>,
    pub(crate) xfb_varyings: Vec<XfbVarying>,
    /// gl_FragCoord conventions (PixelCenterInteger, OriginUpperLeft): applied by the linker.
    pub(crate) pixel_center_integer: bool,
    pub(crate) origin_upper_left: bool,
    /// Statements run at the start of the entry point function.
    pub(crate) main_prologue: Vec<String>,
    pub(crate) subgroup_builtins: HashSet<String>,
    /// The module reads images by hand (see `bindless`).
    pub(crate) uses_bindless: bool,
    /// ... and storage images, through the arena.
    pub(crate) uses_bindless_storage: bool,
    /// The samplers with a binding of their own that a bindless image is looked up with.
    pub(crate) bindless_samplers: std::collections::BTreeSet<(u32, u32)>,
    /// Interface variables stored in location groups (Component decorations).
    pub(crate) component_ptrs: HashMap<u32, Ptr>,
    /// Interface blocks stored as location groups, by the id of the block variable.
    pub(crate) split_blocks: HashMap<u32, SplitBlock>,
    /// The next id made up for a variable or type the module does not have (0: not yet counted).
    pub(crate) synth_next: u32,

    // Naming / caches
    pub(crate) struct_names: HashMap<u32, String>,
    pub(crate) field_name_cache: HashMap<u32, Vec<String>>,
    pub(crate) const_names: HashMap<u32, String>,
    pub(crate) laid_cache: HashMap<String, Laid>,
    pub(crate) nat_rep_cache: HashMap<u32, (RepRef, String)>,
    /// Keyed by the identity of the representation object (kept alive in the value).
    pub(crate) helper_names: HashMap<usize, (RepRef, HelperEntry)>,
    /// The helper functions loading and storing whole arrays and structures of raw blocks, by (variable, type, layout).
    pub(crate) raw_helpers: HashMap<String, String>,
    /// The names (`c<id>`) of the constant arrays too long for a WGSL array type, by the id of the constant (see `big_const`).
    pub(crate) big_consts: HashMap<String, u32>,
    /// The first word, in `const_pool`, of each chunk of the long constant arrays whose items are in the pool (see
    /// `TranslateFeatures::const_pool`), by the name of the array.
    pub(crate) big_bases: HashMap<String, Vec<usize>>,
    /// The words of the pool.
    pub(crate) const_pool: Vec<u32>,
    /// OpCapability values of the module.
    pub(crate) caps: HashSet<u32>,
    /// The module uses the Vulkan memory model's ordering (see `orders_memory`): its storage blocks are atomic words.
    pub(crate) mm_ordered: bool,
    /// Some ordering of the module is between invocations of different workgroups (a scope wider than the workgroup, see
    /// `orders_widely`): a compute shader orders its accesses by data dependence, as the stages without a barrier do.
    pub(crate) mm_wide: bool,
    /// Variable pointers (see `varptr.rs`): the module uses them, the WGSL variables of the storage buffers a pointer can
    /// reach (a pointer's slot is the index), their blocks, the number of bits naming the slot, and what was emitted.
    pub(crate) vp_mode: bool,
    pub(crate) vp_roots: Vec<String>,
    /// Per root: its storage block (None: a Workgroup variable).
    pub(crate) vp_blocks: Vec<Option<BlockResourceRef>>,
    /// Workgroup variables are raw word arrays too (pointers into them are selected at run time).
    pub(crate) wg_mode: bool,
    /// The one workgroup array that all Workgroup variables of explicit layout (`WorkgroupMemoryExplicitLayoutKHR`) are
    /// views of, and its length in words (0: the module has none).
    pub(crate) wg_shared: Option<String>,
    pub(crate) wg_shared_words: i64,
    /// The raw arrays of workgroup memory: no block of the embedder's, so no wrapper of its checks their range.
    pub(crate) wg_raw_names: Vec<String>,
    /// The bytes of the workgroup variables of the shader.
    pub(crate) workgroup_bytes: i64,
    /// The bytes given out of the part of a workgroup in the buffer of `TranslateFeatures::shared_in_buffer`.
    pub(crate) wg_buffer_bytes: i64,
    /// ... and where the shared words of the variables of explicit layout are in it.
    pub(crate) wg_buffer_view: Option<i64>,
    pub(crate) vp_bits: u32,
    /// The buffers of the descriptor heaps (in the device address space) have a slot of their own, after the buffers' (see `vp_enc`).
    pub(crate) vp_arena: bool,
    pub(crate) vp_used: bool,
    /// The module dereferences PhysicalStorageBuffer pointers (see `varptr.rs`).
    pub(crate) bda_used: bool,
    /// The module has the instruction `OpAbortKHR` in a function the entry point reaches (see `abort.rs`).
    pub(crate) abort_used: bool,
    /// The functions that may abort: those with the instruction and those that call one of them.
    pub(crate) aborting: HashSet<u32>,
    /// The functions that meet a barrier: those with an OpControlBarrier and those that call one of them.
    pub(crate) barrier_fns: HashSet<u32>,
    /// The functions emitted predicated: with emulated subgroups, those that run subgroup operations and those that call one of
    /// them (see `gl_shader::subgroup_emu`).
    pub(crate) sg_fns: HashSet<u32>,
    /// A function the entry point reaches reads the shader clock (`OpReadClockKHR`): every iteration of a loop advances it (see
    /// `clock_function`), so that it counts the work between two reads.
    pub(crate) clock_used: bool,
    /// The module stores through, or does an atomic read-modify-write on, a device address.
    pub(crate) bda_writes: bool,
    /// How the module's 64-bit atomic operations on device memory choose their lock (see `lock_slot`); `None` until it has one.
    pub(crate) lock_keys: Option<super::calls_atomics::LockKeys>,
    pub(crate) vp_stores: bool,
    pub(crate) vp_atomics: IndexMap<&'static str, super::varptr::VpAtomic>,
    pub(crate) counter: i64,
    pub(crate) non_finite: bool,
    pub(crate) atomic_keys: HashSet<String>,
    pub(crate) image_reads: HashSet<u32>,
    pub(crate) image_writes: HashSet<u32>,
    /// Image variables read or written with the Vulkan memory model's ordering operands (NonPrivateTexel, MakeTexelAvailable / Visible,
    /// VolatileTexel): other invocations see the accesses, so the image is buffer-backed with atomic accesses as a coherent one is.
    pub(crate) image_ordered: HashSet<u32>,
    /// Image variables accessed through OpImageTexelPointer (image atomics: buffer-backed images).
    pub(crate) image_atomics: HashSet<u32>,
    pub(crate) texel_pointers: HashSet<u32>,

    // Per-function emission state
    pub(crate) values: HashMap<u32, Val>,
    pub(crate) global_vals: HashMap<u32, Val>,
    /// The elements of a heap's array of images or samplers that the code indexes at run time (`heap_resources`): the pointer
    /// to an element, the variable that is the whole array and the id of the index.
    pub(crate) heap_arrays: HashMap<u32, (u32, u32)>,
    /// The pointers to an image or a sampler of a heap that the code makes again for one it made before (`heap_resources`): the
    /// variable of the first.
    pub(crate) heap_alias: HashMap<u32, u32>,
    /// The variables `heap_resources` made, by the heap, the byte offset and the type they stand for.
    pub(crate) heap_vars: HashMap<(&'static str, u32, u32), u32>,
    /// The bindings of the run-time sized arrays among them (`DescriptorTable::open_heap`).
    pub(crate) heap_open: Vec<u32>,
    /// The module-scope variables each function names, with the functions it calls (`alias_params`).
    pub(crate) named_globals: HashMap<u32, Rc<HashSet<u32>>>,
    /// The copies of functions made for calls with aliasing pointers: the name of each by function and parameter binding, the ones
    /// not emitted yet, and the one being emitted.
    pub(crate) alias_variants: HashMap<(u32, Vec<super::alias_params::ParamBind>), String>,
    pub(crate) alias_queue: Vec<(Rc<SpvFn>, Vec<super::alias_params::ParamBind>, String)>,
    pub(crate) alias_variant_of: Option<(String, Vec<super::alias_params::ParamBind>)>,
    pub(crate) cur: FnState,

    /// Nesting depth of the recursive type walks, and whether a walk that cannot report an error overflowed.
    pub(crate) depth: std::cell::Cell<u32>,
    pub(crate) overflow: std::cell::Cell<bool>,
    /// Recursive-walk steps taken so far (`enter` calls): bounds the exponential walks of cyclic type graphs.
    pub(crate) steps: std::cell::Cell<u64>,
}

/// Total recursive-walk steps per compilation (a real module takes a few thousand).
const MAX_STEPS: u64 = 20_000_000;

impl SpirvFrontend {
    pub fn new(module: SpirvModule, stage: ShaderStage, spec: HashMap<u32, u64>, opts: TranslateOptions) -> SpirvFrontend {
        let features = opts.features;
        let env = opts.spirv_env;
        let spec_data = opts.spec_data.clone();
        let mesh = opts.mesh;
        let mut tr = Translator::new(stage, Rc::new(IndexSet::new()), opts);
        tr.glsl_source = false;
        // GroupNonUniform instructions are lowered through the GLSL GL_KHR_shader_subgroup emitter.
        for e in subgroup_extensions().into_iter().chain(std::iter::once(PARTITIONED_EXTENSION.to_string())) {
            tr.glsl_extensions.insert(e, "enable".to_string());
        }
        // Explicit-LOD lookups of 2D array and cube shadow samplers (a vertex shader's texture() of one is OpImageSampleDrefExplicitLod).
        tr.glsl_extensions.insert("GL_EXT_texture_shadow_lod".to_string(), "enable".to_string());
        let dummy = Rc::new(SpvFn { id: 0, ret: 0, params: Vec::new(), vars: Vec::new(), blocks: Vec::new(), by_label: HashMap::new() });
        let mut enables = IndexSet::new();
        enables.insert("diagnostic".to_string());
        let gs = GeometryInfo { streams: Some(1), ..GeometryInfo::default() };
        SpirvFrontend {
            tr,
            module,
            stage,
            spec,
            spec_data,
            features,
            env,
            descriptors: Vec::new(),
            sampler_pairs: Vec::new(),
            tile_reads: Vec::new(),
            tile_non_coherent: 0,
            push_blocks: Vec::new(),
            dref_images: HashSet::new(),
            dref_samplers: HashSet::new(),
            param_roots: HashMap::new(),
            names: HashMap::new(),
            member_names: HashMap::new(),
            decos: HashMap::new(),
            member_decos: HashMap::new(),
            ext_imports: HashMap::new(),
            entry_points: Vec::new(),
            modes: HashMap::new(),
            types: HashMap::new(),
            fenc: HashMap::new(),
            mx: HashMap::new(),
            consts: IndexMap::new(),
            undefs: HashMap::new(),
            globals: IndexMap::new(),
            functions: IndexMap::new(),
            result_types: HashMap::new(),
            lane_ids: 0,
            opaque_bound: false,
            def_inst: HashMap::new(),
            struct_defs: Vec::new(),
            struct_done: HashSet::new(),
            global_decls: Vec::new(),
            fn_texts: Vec::new(),
            warnings: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            builtin_inputs: IndexSet::new(),
            builtin_outputs: IndexSet::new(),
            builtin_sampling: Vec::new(),
            default_uniforms: Vec::new(),
            blocks: Vec::new(),
            atomic_counters: IndexMap::new(),
            enables,
            uses_default_block: false,
            writes_frag_depth: false,
            early_fragment_tests: false,
            post_depth_coverage: false,
            interlock: false,
            ftz16: false,
            ftz32: false,
            exact_result: None,
            fm_defaults: HashMap::new(),
            fm_producers: HashMap::new(),
            workgroup_size: [1, 1, 1],
            gs,
            tess: TessInfo::default(),
            mesh,
            mesh_info: MeshInfo { stage: mesh.unwrap_or_default(), ..MeshInfo::default() },
            xfb_mode: false,
            xfb_strides: HashMap::new(),
            xfb_items: Vec::new(),
            xfb_varyings: Vec::new(),
            pixel_center_integer: false,
            origin_upper_left: false,
            main_prologue: Vec::new(),
            subgroup_builtins: HashSet::new(),
            uses_bindless: false,
            uses_bindless_storage: false,
            bindless_samplers: Default::default(),
            component_ptrs: HashMap::new(),
            split_blocks: HashMap::new(),
            synth_next: 0,
            struct_names: HashMap::new(),
            field_name_cache: HashMap::new(),
            const_names: HashMap::new(),
            laid_cache: HashMap::new(),
            nat_rep_cache: HashMap::new(),
            helper_names: HashMap::new(),
            raw_helpers: HashMap::new(),
            big_consts: HashMap::new(),
            big_bases: HashMap::new(),
            const_pool: Vec::new(),
            caps: HashSet::new(),
            mm_ordered: false,
            mm_wide: false,
            vp_mode: false,
            vp_roots: Vec::new(),
            vp_blocks: Vec::new(),
            wg_mode: false,
            wg_shared: None,
            wg_shared_words: 0,
            wg_raw_names: Vec::new(),
            wg_buffer_bytes: 0,
            workgroup_bytes: 0,
            wg_buffer_view: None,
            vp_bits: 1,
            vp_arena: false,
            vp_used: false,
            bda_used: false,
            abort_used: false,
            aborting: HashSet::new(),
            barrier_fns: HashSet::new(),
            sg_fns: HashSet::new(),
            clock_used: false,
            bda_writes: false,
            lock_keys: None,
            vp_stores: false,
            vp_atomics: IndexMap::new(),
            counter: 0,
            non_finite: false,
            atomic_keys: HashSet::new(),
            image_reads: HashSet::new(),
            image_writes: HashSet::new(),
            image_ordered: HashSet::new(),
            image_atomics: HashSet::new(),
            texel_pointers: HashSet::new(),
            values: HashMap::new(),
            global_vals: HashMap::new(),
            heap_arrays: HashMap::new(),
            heap_alias: HashMap::new(),
            heap_vars: HashMap::new(),
            heap_open: Vec::new(),
            named_globals: HashMap::new(),
            alias_variants: HashMap::new(),
            alias_queue: Vec::new(),
            alias_variant_of: None,
            depth: std::cell::Cell::new(0),
            overflow: std::cell::Cell::new(false),
            steps: std::cell::Cell::new(0),
            cur: FnState {
                fn_: dummy, out: Vec::new(), depth: 1, hoist: HashSet::new(), hoist_decls: IndexMap::new(), loops: Vec::new(),
                breakables: Vec::new(), in_continuing: false, is_main: false, diverged: false, ret: 0, park: None,
                pred: false, pbreak: Vec::new(), plb: Vec::new(), pcont: Vec::new(),
            },
        }
    }

    /// Enter one level of a recursive walk (`leave` when done); a JS stack overflow past the limit.
    pub(crate) fn enter(&self) -> R<()> {
        // A cyclic type graph (hostile module) makes the walks exponential in the depth limit: the TS never finishes
        // (or overflows its stack); a step budget ends them with the same stack-overflow error.
        self.steps.set(self.steps.get() + 1);
        if self.depth.get() >= MAX_DEPTH || self.steps.get() > MAX_STEPS {
            return Err(stack_overflow());
        }
        self.depth.set(self.depth.get() + 1);
        Ok(())
    }

    pub(crate) fn leave(&self) {
        self.depth.set(self.depth.get().saturating_sub(1));
    }

    /// `this.deco(id, d)`: the decoration's operand words, when decorated.
    pub(crate) fn deco(&self, id: u32, d: u32) -> Option<&Vec<u32>> {
        self.decos.get(&id)?.get(&d)
    }

    /// `this.deco(id, d)?.[0]`.
    pub(crate) fn deco0(&self, id: u32, d: u32) -> Option<u32> {
        self.deco(id, d)?.first().copied()
    }

    pub(crate) fn member_deco(&self, id: u32, m: usize, d: u32) -> Option<&Vec<u32>> {
        self.member_decos.get(&id)?.get(&(m as u32))?.get(&d)
    }

    /// `this.memberDeco(id, m, d)?.[0]`.
    pub(crate) fn member_deco0(&self, id: u32, m: usize, d: u32) -> Option<u32> {
        self.member_deco(id, m, d)?.first().copied()
    }
}
