//! The `Translator` struct: the state of the whole TS partial-class chain (every field declared in
//! `src/glsl/translator/base.ts`; the later TS parts declare none) and its constructor. The `impl` blocks live in
//! `base.rs` (diagnostics, scopes, hoisting, ...) and one file per later TS part; `protected` / `private` are
//! `pub(crate)`.
#![allow(dead_code)] // fields are used by the method bodies still to be ported
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::{IndexMap, IndexSet};

use crate::ast::{FunctionDecl, MemberDecl, TranslationUnit};
use crate::layout::LayoutEmitter;
use crate::names::NameMapper;
use crate::types::{BlockLayout, StructType};

use super::base_types::{
    BindlessDefaults, BindlessTable, BlockSig, CallArgRoot, ClipCullUse, ClipUse, DefaultLayoutNames, DerivativeGroup, GlobalInit,
    GatherLod, ImageParamName, LegacyRedecl, SubFn, SubType, XfbRange,
};
use super::stage_types::{
    AtomicCounterResourceRef, BlockResourceRef, DefaultUniformDeclRef, FbFetch, GeometryInfo, ImageResourceRef, InterfaceVarRef,
    SamplerResource, ShaderStage, SubroutineInfo, SubroutineUniformDeclRef, TessInfo, TranslateOptions, XfbDecl,
};
use super::symbols::{Dir, FuncOverload, FuncOverloadRef, LoopCtx, PtrKey, Scope, Sym, VarSym};
use crate::ast::Expr;

/// The GLSL -> WGSL translator of one shader stage (state of the whole TS partial-class chain).
pub struct Translator {
    pub stage: ShaderStage,
    /// Identifiers of the source (NameMapper's used set; `usesPrecise`).
    pub(crate) identifiers: Rc<IndexSet<String>>,
    pub(crate) opts: TranslateOptions,
    pub names: Rc<RefCell<NameMapper>>,
    pub layout: LayoutEmitter,
    /// Scope stack (`scopes[0]` is the global scope); symbols of each scope in declaration order.
    pub(crate) scopes: Vec<Scope>,
    /// Next `Scope::id`.
    pub(crate) next_scope_id: u32,
    pub(crate) structs: IndexMap<String, Rc<StructType>>,
    pub(crate) struct_defs: Vec<String>,
    pub(crate) globals: Vec<String>,
    pub(crate) functions: Vec<String>,
    pub(crate) prologue: Vec<String>,
    pub(crate) helper_defs: IndexMap<String, String>,
    /// The lookups by hand of the dynamically indexed array of samplers whose elements are being emitted (see `texture_dyn`).
    pub(crate) dyn_manual: Option<crate::builtins::texture_dyn::DynManual>,
    pub warnings: Vec<String>,
    pub(crate) current_fn: Option<FuncOverloadRef>,
    pub(crate) loop_stack: Vec<LoopCtx>,
    pub(crate) atomic_names: IndexSet<String>,
    /// Names `a` of atomic operands `a.x`: atomic if `a` is an integer vector (see atomic_target).
    pub(crate) atomic_vector_roots: IndexSet<String>,
    /// Roots of assignment / increment targets (`name` or `instance.member`), see coherent buffer members.
    pub(crate) written_roots: IndexSet<String>,
    /// The stage calls memoryBarrier() / memoryBarrierBuffer() / groupMemoryBarrier() (coherent member fences).
    pub(crate) calls_memory_barrier: bool,
    /// Uniform compute builtins passed as parameters (WGSL treats private variables as non-uniform).
    pub(crate) uniform_params: Vec<String>,
    pub(crate) image_loads: IndexSet<String>,
    pub(crate) image_stores: IndexSet<String>,
    pub(crate) image_atomics: IndexSet<String>,

    // Results
    pub(crate) inputs: Vec<InterfaceVarRef>,
    pub(crate) outputs: Vec<InterfaceVarRef>,
    pub(crate) builtin_inputs: IndexSet<String>,
    pub(crate) builtin_outputs: IndexSet<String>,
    pub(crate) default_uniforms: Vec<DefaultUniformDeclRef>,
    /// Default-block uniform symbols -> their declaration (activity tracking, see DefaultUniformDecl.use).
    pub(crate) uniform_decls: HashMap<PtrKey<VarSym>, DefaultUniformDeclRef>,
    /// `Expr::id` of the identifier being evaluated as the base of an index expression.
    pub(crate) index_base: Option<u32>,
    pub(crate) function_names: IndexMap<String, Sym>,
    /// The identifier being evaluated (compatBuiltin).
    pub(crate) builtin_ident: Option<Expr>,
    pub(crate) samplers: Vec<SamplerResource>,
    /// The sampler variable of the texture lookup being emitted (empty outside one, or without a separate sampler): the
    /// state record its lookups read is the pair's (`sampler_state`).
    pub(crate) lookup_smp: String,
    /// The layer (an `i32` expression) the pooled array of textures being looked up is read at, which is the element of the shader's
    /// array: the sampler state record is that many after the array's first (`sampler_state`), and a texel buffer's texels are in
    /// that layer of the array. None outside such a lookup.
    pub(crate) pool_layer: Option<String>,
    /// A Vulkan lookup is being emitted the way the hardware makes it, as if its sampler had no state to emulate (the plain
    /// alternative of `emit_texture`): `sampler_state` names no record.
    pub(crate) plain_lookup: bool,
    pub(crate) images: Vec<ImageResourceRef>,
    pub(crate) blocks: Vec<BlockResourceRef>,
    pub(crate) atomic_counters: IndexMap<i64, AtomicCounterResourceRef>,
    /// Next default atomic counter offset per binding (GLSL 4.60 §4.4.6.3).
    pub(crate) atomic_next_offset: IndexMap<i64, i64>,
    pub(crate) workgroup_size: [i64; 3],
    pub(crate) enables: IndexSet<String>,
    pub(crate) early_fragment_tests: bool,
    pub(crate) post_depth_coverage: bool,
    /// INTEL_conservative_rasterization: layout(inner_coverage) in;
    pub(crate) inner_coverage: bool,
    /// ARB_bindless_texture: `layout(bindless_*) uniform;` defaults.
    pub(crate) bindless_defaults: BindlessDefaults,
    /// ARB_fragment_shader_interlock: calls of begin / end seen in main().
    pub(crate) interlock_begin: i64,
    pub(crate) interlock_end: i64,
    pub(crate) interlock_used: bool,
    pub(crate) fb_fetch: Option<FbFetch>,
    /// ESSL 1.00 redeclaration of gl_LastFragData (EXT_shader_framebuffer_fetch): Some(coherent). Without one, the
    /// built-in array exists only under GL_EXT_shader_framebuffer_fetch.
    pub(crate) last_frag_data_redecl: Option<bool>,
    pub(crate) blend_support: i64,
    pub(crate) num_views: Option<i64>,
    pub(crate) link_errors: Vec<String>,
    pub(crate) uses_default_block: bool,
    pub(crate) used_resources: IndexSet<String>,
    pub(crate) writes_frag_depth: bool,
    /// `Std140` / `Std430`.
    pub(crate) default_block_layout: BlockLayout,
    pub(crate) default_ubo_layout: BlockLayout,
    pub(crate) default_ssbo_layout: BlockLayout,
    /// Declared default block layouts (`layout(std140) uniform;`): GLSL's default is shared.
    pub(crate) default_layout_names: DefaultLayoutNames,
    pub(crate) default_ubo_row_major: bool,
    pub(crate) default_ssbo_row_major: bool,
    pub(crate) main_fn: String,
    /// User function overloads called anywhere in the shader.
    pub(crate) called_overloads: IndexSet<PtrKey<FuncOverload>>,
    pub(crate) gs: GeometryInfo,
    pub(crate) gs_in_set: bool,
    pub(crate) tess: TessInfo,
    // Subroutines
    pub(crate) sub_types: IndexMap<String, SubType>,
    pub(crate) sub_fns: Vec<SubFn>,
    pub(crate) sub_uniforms: Vec<SubroutineUniformDeclRef>,
    pub(crate) sub_info: Option<SubroutineInfo>,
    /// OpenGL ES Shading Language version of the source (100 or 300), 0 for desktop GLSL.
    pub es_version: i32,
    /// False when driven by the SPIR-V frontend (its constants are not GLSL constant expressions).
    pub glsl_source: bool,
    /// `SPV_AMD_texture_gather_bias_lod`: the level of detail the next gather is made at (set by the SPIR-V frontend for the one
    /// call it makes): the code of the `Lod` operand, or of the `Bias` operand (the level is then the one the coordinates' derivatives
    /// select, plus the bias).
    pub(crate) gather_lod: Option<GatherLod>,
    /// ESSL extensions enabled by #extension (and available).
    pub es_ext_enabled: IndexSet<String>,
    /// Bytes of the shared variables declared so far.
    pub(crate) shared_bytes: i64,
    /// Geometry shader: current default output stream (layout(stream = N) out;).
    pub(crate) gs_out_stream: i64,
    /// GL_ARB_cull_distance enabled by #extension (gl_CullDistance in desktop GLSL before 4.50).
    pub cull_distance_ext: bool,
    /// Explicit sizes of gl_ClipDistance / gl_CullDistance (redeclarations).
    pub(crate) clip_cull_declared: IndexMap<String, i64>,
    /// Use of gl_ClipDistance / gl_CullDistance: largest constant index, first dynamic index line.
    pub(crate) clip_cull_use: IndexMap<String, ClipCullUse>,
    /// Compatibility built-ins are available (TranslateOptions.compatibility and a compatibility-capable version).
    pub compat: bool,
    /// Desktop GLSL extensions enabled with #extension (enable / require / warn).
    pub desktop_extensions: IndexSet<String>,
    /// Redeclared legacy built-ins (gl_TexCoord size, interpolation qualifiers of the color varyings).
    pub(crate) legacy_redecl: IndexMap<String, LegacyRedecl>,
    /// gl_TexCoord elements a fragment shader reads (None: indexed dynamically, so all of them).
    pub(crate) tex_coord_reads: Option<IndexSet<i64>>,
    /// Largest constant index + 1 used with each identifier (sizes implicitly sized arrays).
    pub(crate) implicit_sizes: IndexMap<String, i64>,
    /// Explicit array sizes declared per name (see noteArraySizes).
    pub(crate) redecl_sizes: IndexMap<String, i64>,
    /// Unsized arrays that may still be redeclared with a size: name -> `Scope::id` of their scope.
    pub(crate) resizable: IndexMap<String, u32>,
    /// Arrays declared without a size and sized by their constant indices: they cannot be indexed dynamically.
    pub(crate) implicit_arrays: IndexSet<String>,
    /// Implicitly sized members of named interface blocks (`instance.member`).
    pub(crate) implicit_members: IndexSet<String>,
    /// Built-in state uniforms declared only for emulation (not reported as active unless the shader uses them).
    pub(crate) hidden_uniforms: IndexSet<String>,
    /// Declarations directly in a switch body, hoisted in front of the switch: keyed by the address of the `VarDecl`
    /// (`decl as *const VarDecl as usize`; the TS `Set<VarDecl>` is by identity).
    pub(crate) hoisted_decls: HashSet<usize>,
    /// ESSL default precisions (precision statements and the predeclared ones), by 'float' / 'int' / opaque type name.
    pub(crate) default_precision: IndexMap<String, String>,
    pub(crate) struct_name_cache: Option<IndexSet<String>>,
    /// Memory qualifiers of buffer block members: `instance.member` (named blocks) or `.member`.
    pub(crate) buffer_member_memory: IndexMap<String, IndexSet<String>>,
    pub(crate) in_length: bool,

    // -- transform feedback layout qualifiers (GLSL 4.60 section 4.4.2.1)
    pub(crate) xfb_default_buffer: i64,
    pub(crate) xfb_strides: IndexMap<i64, i64>,
    pub(crate) xfb_ranges: Vec<XfbRange>,
    /// Outputs captured with layout(xfb_offset) (in-shader transform feedback), in declaration order.
    pub(crate) xfb_decls: Vec<XfbDecl>,

    /// Block names declared so far (they may not be reused for other global names).
    pub(crate) block_names: IndexSet<String>,
    pub(crate) declaring_block: String,
    /// Members of a redeclared gl_PerVertex block, by direction.
    pub(crate) per_vertex_redeclared: IndexMap<Dir, IndexSet<String>>,
    /// Shader object (unit) of the stage that redeclared each gl_PerVertex block.
    pub(crate) per_vertex_units: IndexMap<Dir, usize>,
    /// gl_ClipDistance size of a redeclared input gl_PerVertex block (-1: unsized), or None if not redeclared.
    pub(crate) in_clip_distance_size: Option<i64>,
    /// Struct names declared in each scope (redefinition in the same scope is an error), by `Scope::id`.
    pub(crate) structs_by_scope: HashMap<u32, IndexMap<String, Vec<MemberDecl>>>,
    /// Sizes of redeclared gl_ClipDistance / gl_CullDistance (-1: unsized).
    pub(crate) distance_sizes: IndexMap<String, i64>,
    /// Instance names of per-vertex tessellation control output blocks.
    pub(crate) tcs_out_instances: IndexSet<String>,
    /// Layout qualifiers of the first gl_FragCoord redeclaration.
    pub(crate) frag_coord_layout: Option<String>,
    /// Built-in variables redeclared individually (e.g. `out float gl_ClipDistance[4];`).
    pub(crate) redeclared_builtins: IndexSet<String>,

    // -- entry
    pub(crate) unit: Option<Rc<TranslationUnit>>,
    pub(crate) version: i32,
    /// Index of the compilation unit being translated (several shader objects of one stage are linked together).
    pub(crate) unit_index: usize,
    /// Set while indexing the data part of a dynamically indexed structure array with opaque members.
    pub(crate) no_opaque_dyn: bool,
    pub(crate) unit_count: usize,
    /// Functions defined by the shader objects of the stage, as `name(param base type names)`.
    pub(crate) defined_signatures: IndexSet<String>,
    pub(crate) clip_use: ClipUse,
    /// Interface qualifiers (centroid, invariant, interpolation) of the varyings declared by each shader object of the stage.
    pub(crate) global_quals: IndexMap<String, String>,
    /// Initializer (flattened constant, or '<expr>') of each initialized global and the shader object declaring it.
    pub(crate) global_inits: IndexMap<String, GlobalInit>,
    /// Compilation unit that declared each global variable / block.
    pub(crate) global_owner: IndexMap<String, usize>,
    /// Location / component / index qualifiers of each in / out global (shader objects of the stage must agree).
    pub(crate) io_layout_sigs: IndexMap<String, String>,
    /// First explicit location beyond the stage's limits, or other error reported when linking.
    pub(crate) location_limit_error: Option<String>,
    /// Canonical description of each declared block (cross-unit redeclarations must match).
    pub(crate) block_sigs: IndexMap<String, BlockSig>,
    /// Calls to user functions: (function, argument index, root variable of the argument), for image access propagation.
    pub(crate) call_arg_roots: Vec<CallArgRoot>,
    /// Image-typed parameters of user functions (by declaration order).
    pub(crate) image_param_names: Vec<ImageParamName>,
    /// Inner-scope structure redeclarations: GLSL name -> internal name, by `Scope::id`.
    pub(crate) struct_aliases: HashMap<u32, IndexMap<String, String>>,
    pub(crate) struct_alias_count: usize,
    /// Shader objects (unit indices) using gl_FragDepth, and the depth layout gl_FragDepth was redeclared with.
    pub(crate) frag_depth_use_units: IndexSet<usize>,
    pub(crate) frag_depth_layout: Option<String>,
    /// NV_viewport_array2: layout of a gl_Layer redeclaration ('viewport_relative' or '').
    pub(crate) layer_layout: Option<String>,
    /// layout(local_size_variable) in; (GL_ARB_compute_variable_group_size).
    pub variable_group_size: bool,
    /// GL_NV_compute_shader_derivatives arrangement of a compute shader.
    pub(crate) derivative_group: Option<DerivativeGroup>,
    /// SPV_KHR_maximal_reconvergence: the entry point has `MaximallyReconvergesKHR` (see `Translator::sg_native_predicated`).
    pub(crate) maximal_reconvergence: bool,
    /// #extension behaviors of the source(s) being translated (desktop GLSL).
    pub glsl_extensions: IndexMap<String, String>,
    pub(crate) workgroup_size_declared: bool,
    /// Vertex count of the geometry shader input primitive declared anywhere in the stage's sources.
    pub(crate) gs_declared_verts: Option<i64>,
    /// Size of the first explicitly sized geometry shader input.
    pub(crate) gs_first_input_size: Option<i64>,
    pub(crate) gs_unsized_inputs: IndexSet<String>,
    pub(crate) tess_vertices_declared: bool,
    /// Tessellation evaluation layouts declared so far (primitive mode, spacing, vertex order).
    pub(crate) tess_layout_decls: IndexMap<String, String>,
    pub(crate) gs_invocations_declared: bool,
    /// Static call graph (function key -> callee keys, `subroutine:T` for calls through subroutine uniforms of type T).
    pub(crate) call_graph: IndexMap<String, IndexSet<String>>,
    pub(crate) called_from_function: IndexSet<String>,
    /// The use keys of the symbols each function names (`reachable_uses`), and of those named outside any function.
    pub(crate) fn_uses: IndexMap<String, IndexSet<String>>,
    pub(crate) global_uses: IndexSet<String>,
    pub(crate) current_sub_call_type: Option<String>,
    /// Functions called from main() but never defined (computed before emitUndefinedStubs).
    pub(crate) undefined_functions: Vec<String>,
    /// Functions with image parameters (emitted per set of image arguments).
    pub(crate) image_fns: Vec<FuncOverloadRef>,
    /// The function whose body is being emitted (TS `currentBody = d.body`; see lengthOnlyLocal).
    pub(crate) current_body: Option<Rc<FunctionDecl>>,
    /// Texture variables whose residency the shader queries (ARB_sparse_texture2 lookups).
    pub sparse_tex_vars: IndexSet<String>,
    /// Identifiers of the source (the bindless slot budget counts its sampler / image type names).
    pub source_idents: Option<Rc<IndexSet<String>>>,
    /// ARB_bindless_texture dispatch tables of this stage, by type name: the slot handles.
    pub(crate) bindless_tables: IndexMap<String, BindlessTable>,
    /// Nesting depth of flow control statements, and whether main() returned before (for barrier() rules).
    pub(crate) flow_depth: i64,
    pub(crate) main_returned: bool,
    pub(crate) atomics_used: Option<bool>,
    /// The fragment shader contains `discard` (prescan).
    pub(crate) has_discard: bool,
    /// Functions reaching barrier() (computed lazily, see reachesBarrier).
    pub(crate) barrier_fns: Option<IndexSet<String>>,
    pub(crate) barrier_depth: i64,
    /// `Expr::id`s of expressions allowed to name a block instance (operands of member selection / block array indexing).
    pub(crate) block_operands: HashSet<u32>,
    /// builtinVariable: gl_FragDepth requested as ESSL 1.00 gl_FragDepthEXT.
    pub(crate) frag_depth_ext: bool,
    /// A compatibility geometry shader called EmitVertex(): `_w_compat_emit()` precedes it.
    pub compat_emit_used: bool,
    /// Set while evaluating an out / inout argument: index variables are copied (see call).
    pub(crate) snapshot_indices: bool,
    /// An error of a helper whose signature cannot return one (`helper_guard`, called by `loop_guards`): the caller
    /// of `loop_guards` takes and returns it (statements.rs).
    pub(crate) deferred_error: Option<crate::error::CompileError>,
    /// (Added for types.rs) identity of the member list of each struct declared per scope: the TS compares the
    /// `MemberDecl[]` arrays by identity (`prevMembers !== members`); here (scope id, name) -> (data pointer, length).
    pub(crate) struct_decl_ids: HashMap<(u32, String), (usize, usize)>,
    /// (Added for interfaces.rs) keeps the temporary member lists of interface blocks alive so that the pointers in
    /// `struct_decl_ids` are never reused by another allocation.
    pub(crate) keep_members: Vec<Rc<Vec<MemberDecl>>>,
}

impl Translator {
    /// TS constructor: `new Translator(stage, identifiers, opts)`.
    pub fn new(stage: ShaderStage, identifiers: Rc<IndexSet<String>>, opts: TranslateOptions) -> Translator {
        let names = Rc::new(RefCell::new(NameMapper::new(identifiers.iter().cloned())));
        let mut layout = LayoutEmitter::with_names(names.clone());
        layout.half_emu = opts.features.shader_f16 == Some(false);
        let dl = opts.default_block_layout.clone();
        let default_layout_names = match dl {
            Some(l) => DefaultLayoutNames { uniform: l.clone(), buffer: l },
            None => DefaultLayoutNames { uniform: "shared".to_string(), buffer: "shared".to_string() },
        };
        Translator {
            stage,
            identifiers,
            opts,
            names,
            layout,
            scopes: vec![Scope { id: 0, syms: IndexMap::new() }],
            next_scope_id: 1,
            structs: IndexMap::new(),
            struct_defs: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            prologue: Vec::new(),
            helper_defs: IndexMap::new(),
            dyn_manual: None,
            warnings: Vec::new(),
            current_fn: None,
            loop_stack: Vec::new(),
            atomic_names: IndexSet::new(),
            atomic_vector_roots: IndexSet::new(),
            written_roots: IndexSet::new(),
            calls_memory_barrier: false,
            uniform_params: Vec::new(),
            image_loads: IndexSet::new(),
            image_stores: IndexSet::new(),
            image_atomics: IndexSet::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            builtin_inputs: IndexSet::new(),
            builtin_outputs: IndexSet::new(),
            default_uniforms: Vec::new(),
            uniform_decls: HashMap::new(),
            index_base: None,
            function_names: IndexMap::new(),
            builtin_ident: None,
            samplers: Vec::new(),
            lookup_smp: String::new(),
            pool_layer: None,
            plain_lookup: false,
            images: Vec::new(),
            blocks: Vec::new(),
            atomic_counters: IndexMap::new(),
            atomic_next_offset: IndexMap::new(),
            workgroup_size: [1, 1, 1],
            enables: IndexSet::new(),
            early_fragment_tests: false,
            post_depth_coverage: false,
            inner_coverage: false,
            bindless_defaults: BindlessDefaults::default(),
            interlock_begin: 0,
            interlock_end: 0,
            interlock_used: false,
            fb_fetch: None,
            last_frag_data_redecl: None,
            blend_support: 0,
            num_views: None,
            link_errors: Vec::new(),
            uses_default_block: false,
            used_resources: IndexSet::new(),
            writes_frag_depth: false,
            default_block_layout: BlockLayout::Std140,
            default_ubo_layout: BlockLayout::Std140,
            default_ssbo_layout: BlockLayout::Std430,
            default_layout_names,
            default_ubo_row_major: false,
            default_ssbo_row_major: false,
            main_fn: String::new(),
            called_overloads: IndexSet::new(),
            gs: GeometryInfo::default(),
            gs_in_set: false,
            tess: TessInfo::default(),
            sub_types: IndexMap::new(),
            sub_fns: Vec::new(),
            sub_uniforms: Vec::new(),
            sub_info: None,
            es_version: 0,
            glsl_source: true,
            gather_lod: None,
            es_ext_enabled: IndexSet::new(),
            shared_bytes: 0,
            gs_out_stream: 0,
            cull_distance_ext: false,
            clip_cull_declared: IndexMap::new(),
            clip_cull_use: IndexMap::new(),
            compat: false,
            desktop_extensions: IndexSet::new(),
            legacy_redecl: IndexMap::new(),
            tex_coord_reads: Some(IndexSet::new()),
            implicit_sizes: IndexMap::new(),
            redecl_sizes: IndexMap::new(),
            resizable: IndexMap::new(),
            implicit_arrays: IndexSet::new(),
            implicit_members: IndexSet::new(),
            hidden_uniforms: IndexSet::new(),
            hoisted_decls: HashSet::new(),
            default_precision: IndexMap::new(),
            struct_name_cache: None,
            buffer_member_memory: IndexMap::new(),
            in_length: false,
            xfb_default_buffer: 0,
            xfb_strides: IndexMap::new(),
            xfb_ranges: Vec::new(),
            xfb_decls: Vec::new(),
            block_names: IndexSet::new(),
            declaring_block: String::new(),
            per_vertex_redeclared: IndexMap::new(),
            per_vertex_units: IndexMap::new(),
            in_clip_distance_size: None,
            structs_by_scope: HashMap::new(),
            distance_sizes: IndexMap::new(),
            tcs_out_instances: IndexSet::new(),
            frag_coord_layout: None,
            redeclared_builtins: IndexSet::new(),
            unit: None,
            version: 460,
            unit_index: 0,
            no_opaque_dyn: false,
            unit_count: 1,
            defined_signatures: IndexSet::new(),
            clip_use: ClipUse::default(),
            global_quals: IndexMap::new(),
            global_inits: IndexMap::new(),
            global_owner: IndexMap::new(),
            io_layout_sigs: IndexMap::new(),
            location_limit_error: None,
            block_sigs: IndexMap::new(),
            call_arg_roots: Vec::new(),
            image_param_names: Vec::new(),
            struct_aliases: HashMap::new(),
            struct_alias_count: 0,
            frag_depth_use_units: IndexSet::new(),
            frag_depth_layout: None,
            layer_layout: None,
            variable_group_size: false,
            derivative_group: None,
            maximal_reconvergence: false,
            glsl_extensions: IndexMap::new(),
            workgroup_size_declared: false,
            gs_declared_verts: None,
            gs_first_input_size: None,
            gs_unsized_inputs: IndexSet::new(),
            tess_vertices_declared: false,
            tess_layout_decls: IndexMap::new(),
            gs_invocations_declared: false,
            call_graph: IndexMap::new(),
            called_from_function: IndexSet::new(),
            fn_uses: IndexMap::new(),
            global_uses: IndexSet::new(),
            current_sub_call_type: None,
            undefined_functions: Vec::new(),
            image_fns: Vec::new(),
            current_body: None,
            sparse_tex_vars: IndexSet::new(),
            source_idents: None,
            bindless_tables: IndexMap::new(),
            flow_depth: 0,
            main_returned: false,
            atomics_used: None,
            has_discard: false,
            barrier_fns: None,
            barrier_depth: 0,
            block_operands: HashSet::new(),
            frag_depth_ext: false,
            compat_emit_used: false,
            snapshot_indices: false,
            deferred_error: None,
            struct_decl_ids: HashMap::new(),
            keep_members: Vec::new(),
        }
    }

}
