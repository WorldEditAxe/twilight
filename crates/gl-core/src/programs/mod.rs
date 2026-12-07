//! Shader and program objects: compile and link through gl-shader (the `programs` subsystem).
//!
//! Ports `src/gl/programs/*.ts` (this wave: `shaders.ts`, `include.ts`, `objects.ts`, `link.ts`,
//! `shader-objects-arb.ts`, `compile-threads.ts` and the limit helpers of `modules.ts`) and the object records
//! `GLShader` / `GLProgram` of `src/gl/objects.ts`, plus the per-context fields of `context-programs.ts`.
//!
//! Files (TS file -> Rust file):
//!   shaders.ts, compile-threads.ts -> `shaders.rs`
//!   spirv/gl.ts                    -> `spirv.rs`
//!   include.ts                     -> `include.rs`
//!   objects.ts                     -> `objects.rs`
//!   link.ts                        -> `link.rs`, `link_xfb.rs` (transform feedback layout at link)
//!   shader-objects-arb.ts          -> `shader_objects_arb.rs`
//!   modules.ts (limit helpers)     -> `limits.rs`
//!   uniforms.ts                    -> `uniforms.rs`
//!   program-uniforms.ts            -> `program_uniforms.rs`
//!   uniform-queries.ts             -> `uniform_queries.rs`
//!   uniforms-int64.ts              -> `uniforms_int64.rs`
//!   programs/subroutines.ts, subroutines.ts -> `subroutines.rs`
//!   programs/interface.ts          -> `interface.rs`
//!   program-interface.ts           -> `program_interface.rs`, `program_interface_io.rs`
//!   programs/pipelines.ts          -> `pipelines.rs`
//!   programs/binary.ts             -> `binary.rs`
//!   program-binary.ts              -> `program_binary.rs`
//!   modules.ts (the rest)          -> `modules.rs`
//!   stage-module.ts                -> `stage_module.rs`
//!
//! Shaders and programs live in one table of the share group ([`ShaderOrProgram`]); the per-context state is
//! [`ProgramState`] (`ctx.programs`).

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use gl_shader::linker::{ProgramLayout, StageMap, StageModule};
use gl_shader::pulling::CaptureItem;
use gl_shader::translator::{ShaderStage, TranslatedStage};
use indexmap::IndexMap;

use crate::enums::*;
use crate::object_table::ObjectTable;
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

pub mod binary;
pub mod include;
pub mod interface;
pub mod limits;
pub mod link;
pub mod link_xfb;
pub mod modules;
pub mod objects;
pub mod pipelines;
pub mod program_binary;
pub mod program_interface;
mod program_interface_io;
pub mod shader_objects_arb;
pub mod shaders;
pub mod spirv;
pub mod subroutines;
pub mod program_uniforms;
pub mod uniform_queries;
pub mod uniforms;
pub mod uniforms_int64;
#[cfg(test)]
mod interface_tests;
pub mod stage_module;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod uniform_tests;

pub use include::{IncludeEnv, NamedString};
pub use shaders::{ExtensionMacros, GlslCompileOptions, GlslSettings};

/// A value holding gl-shader data (`Rc` / `RefCell` graphs, so it is `!Send`) that is stored in the share group's
/// tables anyway.
///
/// **Invariant** (CONVENTIONS.md, "Shared objects and gl-shader values"): a `Locked<T>` is only stored inside
/// [`ShareTables`] (the objects of a share group) and only touched while the caller holds the share-group mutex
/// (`let share = self.share_ref(); let t = share.lock();`). No `Rc` (or anything containing one) obtained
/// from it may outlive the guard or be stored outside the tables; results taken out of the lock must be plain
/// `Send` data. Under that discipline every `Rc` count is only changed by the thread that holds the mutex, which
/// is what makes the `Send` impl sound. This is the one place where `unsafe` is accepted in gl-core.
pub struct Locked<T>(T);

impl<T> Locked<T> {
    pub fn new(v: T) -> Self {
        Locked(v)
    }

    pub fn into_inner(self) -> T {
        self.0
    }
}

// SAFETY: see the type's documentation: the wrapped value is only accessed under the share-group mutex, so the
// non-atomic reference counts inside it are never touched from two threads at once.
unsafe impl<T> Send for Locked<T> {}

impl<T> Deref for Locked<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for Locked<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Default> Default for Locked<T> {
    fn default() -> Self {
        Locked(T::default())
    }
}

impl<T> std::fmt::Debug for Locked<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Locked(..)")
    }
}

/// An entry of the shared shader / program name space (TS `shadersAndPrograms`).
#[derive(Debug)]
pub enum ShaderOrProgram {
    Shader(Shader),
    Program(Program),
}

/// The gl-shader stage of a shader type enum (TS `GLShader.stage`); `None` for a type that is no shader type.
pub fn stage_of_type(ty: GLenum) -> Option<ShaderStage> {
    match ty {
        GL_VERTEX_SHADER => Some(ShaderStage::Vertex),
        GL_FRAGMENT_SHADER => Some(ShaderStage::Fragment),
        GL_COMPUTE_SHADER => Some(ShaderStage::Compute),
        GL_GEOMETRY_SHADER => Some(ShaderStage::Geometry),
        GL_TESS_CONTROL_SHADER => Some(ShaderStage::TessControl),
        GL_TESS_EVALUATION_SHADER => Some(ShaderStage::TessEvaluation),
        // EXT_mesh_shader: both run as compute shaders (their own link handles them, see `mesh`).
        GL_MESH_SHADER_EXT | GL_TASK_SHADER_EXT => Some(ShaderStage::Compute),
        _ => None,
    }
}

/// SPIR-V state of a shader (ARB_gl_spirv; TS `SpirvShaderState`, kept in a WeakMap there).
#[derive(Clone, Debug, Default)]
pub struct SpirvState {
    /// The module (`glShaderBinary`).
    pub words: Vec<u32>,
    /// `glSpecializeShader` was called.
    pub specialized: bool,
    /// `glSpecializeShader` arguments (program binaries re-specialize from them).
    pub entry: Option<String>,
    pub spec: Option<Vec<(u32, u32)>>,
}

/// A shader object (TS `GLShader`).
#[derive(Debug)]
pub struct Shader {
    pub name: u32,
    /// `GL_VERTEX_SHADER`, ...
    pub ty: GLenum,
    /// The gl-shader stage of `ty` (TS getter `stage`).
    pub stage: ShaderStage,
    pub source: String,
    /// Source of the last glCompileShader (program binaries snapshot it at link time).
    pub compiled_source: String,
    /// #include environment of the last compile (GL_ARB_shading_language_include: the named strings at that
    /// time and the search paths; TS `include`, a resolver closure).
    pub include: Option<IncludeEnv>,
    /// The translation of the last successful compile (`Rc`: the linker's `StageMap` shares it).
    pub compiled: Option<Locked<Rc<TranslatedStage>>>,
    pub compile_status: bool,
    pub info_log: String,
    pub delete_pending: bool,
    /// Programs the shader is attached to.
    pub attached_count: u32,
    /// SPIR-V binary state (`glShaderBinary`), `None` for GLSL shaders.
    pub spirv: Option<SpirvState>,
    /// EXT_mesh_shader: the rewritten mesh / task shader of the last successful compile.
    pub mesh: Option<crate::mesh::MeshShaderInfo>,
    pub task: Option<crate::mesh::TaskShaderInfo>,
}

impl Shader {
    pub fn new(name: u32, ty: GLenum) -> Option<Shader> {
        Some(Shader {
            name,
            ty,
            stage: stage_of_type(ty)?,
            source: String::new(),
            compiled_source: String::new(),
            include: None,
            compiled: None,
            compile_status: false,
            info_log: String::new(),
            delete_pending: false,
            attached_count: 0,
            spirv: None,
            mesh: None,
            task: None,
        })
    }
}

/// ARB_geometry_shader4 program parameters (`GEOMETRY_VERTICES_OUT_ARB`, `GEOMETRY_INPUT_TYPE_ARB`,
/// `GEOMETRY_OUTPUT_TYPE_ARB`), applied at the next link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gs4Params {
    pub vertices_out: i64,
    pub input_type: GLenum,
    pub output_type: GLenum,
}

impl Default for Gs4Params {
    fn default() -> Self {
        Gs4Params { vertices_out: 0, input_type: GL_TRIANGLES, output_type: GL_TRIANGLE_STRIP }
    }
}

/// One transform feedback varying as a program resource (`glGetTransformFeedbackVarying`; element of the TS
/// `xfb.varyings`).
#[derive(Clone, Debug)]
pub struct XfbVaryingInfo {
    pub name: String,
    pub size: i64,
    /// GL type enum (0 for gl_SkipComponents / gl_NextBuffer).
    pub ty: u32,
    /// Explicit buffer / byte offset (shader-declared captures and SPIR-V); `None`: laid out in order.
    pub buffer: Option<i64>,
    pub offset: Option<i64>,
}

/// The transform feedback layout fixed at link (TS `GLProgram.xfb`): items and strides per program buffer index.
#[derive(Debug)]
pub struct XfbLayout {
    /// The captured values (their types hold gl-shader `Rc`s).
    pub items: Locked<Vec<CaptureItem>>,
    /// Byte stride per program buffer index.
    pub strides: Vec<u32>,
    /// Maps a buffer index to its GL binding point when they differ (SPIR-V XfbBuffer decorations may skip binding
    /// points).
    pub bindings: Option<Vec<u32>>,
    pub varyings: Vec<XfbVaryingInfo>,
}

impl XfbLayout {
    /// TS `xfbBindingOf`: the GL transform feedback binding point of buffer index `k`.
    pub fn binding_of(&self, k: u32) -> u32 {
        self.bindings.as_ref().and_then(|b| b.get(k as usize).copied()).unwrap_or(k)
    }
}

/// One shader of a program binary snapshot (TS `ProgramBinarySnapshot.shaders` element).
#[derive(Clone, Debug)]
pub struct SnapshotShader {
    pub ty: GLenum,
    pub source: String,
    /// A specialized SPIR-V module: (words, entry point, specialization constants).
    pub spirv: Option<(Vec<u32>, String, Vec<(u32, u32)>)>,
}

/// Link inputs of the last successful link (TS `ProgramBinarySnapshot`; serialized by glGetProgramBinary, a
/// later wave).
#[derive(Clone, Debug, Default)]
pub struct ProgramBinarySnapshot {
    pub shaders: Vec<SnapshotShader>,
    pub attrib_bindings: Vec<(String, u32)>,
    pub frag_data_bindings: Vec<(String, u32, u32)>,
    pub tf_varyings: Vec<String>,
    pub tf_mode: GLenum,
    pub separable: bool,
}

/// A shader module (and its interface info) built for one variant of a program (TS `GLProgram.modules` value, filled
/// by `stage_module.rs`): the GPU shader module (a lease from the device-wide cache) and the module's binding table.
/// Both are plain `Send` data.
#[derive(Clone, Debug)]
pub struct ProgramModule {
    pub module: gpu::ModuleRef,
    pub info: std::sync::Arc<StageModule>,
}

/// A program object (TS `GLProgram`).
#[derive(Debug)]
pub struct Program {
    pub name: u32,
    /// The object's identity (`object_table::next_object_uid`): caches keyed by program name compare it.
    pub(crate) uid: u64,
    /// Attached shader names, in attach order (TS `shaders`, a `Set<GLShader>`).
    pub shaders: Vec<u32>,
    pub link_status: bool,
    pub validate_status: bool,
    pub info_log: String,
    /// The linked reflection (`None` before the first successful link; it stays after a failed relink).
    pub layout: Option<Locked<Rc<ProgramLayout>>>,
    /// CPU copy of the default uniform block.
    pub uniform_data: Vec<u8>,
    /// The sampler state records a draw template wrote into `uniform_data` last (see
    /// `draw::stages::apply_sampler_records`): `uniform_data` holds them while this is set. Cleared by other writes
    /// of the records and by a new `uniform_data`.
    pub(crate) sampler_records: Option<std::sync::Arc<[(usize, [u8; 4])]>>,
    /// Bumped whenever `uniform_data` changes.
    pub uniform_version: u64,
    /// Bumped when sampler/image uniform bindings change. These changes require rebuilding bind groups.
    pub resource_version: u64,
    /// Current binding points (glUniformBlockBinding / glShaderStorageBlockBinding).
    pub ubo_bindings: Vec<i64>,
    pub ssbo_bindings: Vec<i64>,
    /// glBindAttribLocation bindings, in call order.
    pub attrib_bindings: IndexMap<String, i64>,
    /// glBindFragDataLocation(Indexed): name -> (location, index).
    pub frag_data_bindings: IndexMap<String, (i64, i64)>,
    /// GL_PROGRAM_SEPARABLE as last set.
    pub separable: bool,
    /// GL_PROGRAM_SEPARABLE of the linked binary (the query and pipelines use the latched value).
    pub separable_linked: bool,
    /// Linked without a vertex shader (draws render nothing).
    pub no_vertex_stage: bool,
    /// Linked from SPIR-V shaders: resource names are not reflected (ARB_gl_spirv).
    pub from_spirv: bool,
    /// GL_PROGRAM_BINARY_RETRIEVABLE_HINT: the queried state, which takes the set hint at the next successful link.
    pub binary_retrievable: bool,
    pub binary_retrievable_hint: bool,
    /// Shader modules keyed by variant (the module wave).
    pub modules: gpu::FxHashMap<String, ProgramModule>,
    pub delete_pending: bool,
    /// Contexts (of the share group) the program is current in: deleted ones live until no context uses them.
    pub use_count: u32,
    /// Increments on every successful link.
    pub link_generation: u64,
    /// Stages linked into this program (snapshot at link time).
    pub linked_stages: Locked<StageMap>,
    /// Images forced buffer-backed per stage (images of different formats on one texture region,
    /// `upgradeMixedImages`).
    pub forced_buffered: Option<IndexMap<ShaderStage, Vec<String>>>,
    /// ARB_geometry_shader4 program parameters.
    pub gs4: Gs4Params,
    /// glTransformFeedbackVaryings (applied at link).
    pub tf_varyings: Vec<String>,
    /// `GL_INTERLEAVED_ATTRIBS` or `GL_SEPARATE_ATTRIBS`.
    pub tf_mode: GLenum,
    /// Linked transform feedback layout.
    pub xfb: Option<XfbLayout>,
    /// Link inputs of the last successful link (serialized by glGetProgramBinary).
    pub binary_snapshot: Option<ProgramBinarySnapshot>,
    /// Linked from a program binary (`glProgramBinary`) and not relinked since (QCOM_extended_get2).
    pub from_binary: bool,
    /// Samplers some stage uses, by link generation (cache of `pipelines::sampler_unit_conflict`; TS
    /// `activeSamplerCache`).
    pub active_samplers: std::cell::RefCell<Option<(u64, std::sync::Arc<[usize]>)>>,
    /// What every draw reads of the layout, by link generation (see [`Program::draw_facts`]).
    pub draw_facts: std::cell::Cell<Option<(u64, DrawFacts)>>,
    /// The last answer of `Context::varyings_spill` with this program as the fragment stage.
    pub spill_memo: std::cell::RefCell<Option<Locked<SpillMemo>>>,
    /// The last varyings of a draw that is not pulled with this program as the fragment stage (see [`DrawVaryingsMemo`]).
    pub varyings_memo: std::cell::RefCell<Option<Locked<DrawVaryingsMemo>>>,
    /// The vertex shader inputs by link generation (cache of `Context::vertex_attrib_facts`).
    pub attr_facts: std::cell::RefCell<Option<(u64, std::sync::Arc<crate::draw::vertex_input::AttrFacts>)>>,
    /// Uniform location of every uniform name (and `name[i]`) of the default block, built at link (TS
    /// `uniformLocationNames`, a per-program WeakMap in the share group).
    pub uniform_location_names: HashMap<String, i64>,
    /// The state the compatibility built-in uniforms were last written for (TS `builtinVersion`, shared with the
    /// program; the key names the writing context).
    pub builtin_version: Option<BuiltinKey>,
    /// The same for the ARB / ATI program parameters of an internal program.
    pub arb_version: String,
    /// EXT_mesh_shader: the link result of a program with a mesh shader (its internal programs).
    pub mesh: Option<crate::mesh::MeshProgram>,
}

/// Whether the varyings of a draw spilled, for one vertex layout and the fragment layout it was asked with (the cache of
/// `Context::varyings_spill`). It holds both layouts, so their addresses identify them while the memo exists.
pub struct SpillMemo {
    pub vsl: Rc<ProgramLayout>,
    pub fsl: Rc<ProgramLayout>,
    /// The draw state the answer depends on besides the layouts: see `SpillKey`.
    pub key: crate::draw::SpillKey,
    pub spilled: bool,
}

/// What the compatibility built-in uniforms of a program were written for (TS `builtinVersion`): the writing context, the
/// fixed-function state version, the rasterization values the uniforms carry (as bits), the fragment color clamping and the link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinKey {
    pub serial: u64,
    pub version: u64,
    pub point_size: u64,
    pub fade: u64,
    pub clamp: bool,
    pub link_generation: u64,
}

/// The varyings of a draw that is not pulled, for one vertex layout and the fragment layout it was asked with: what such a draw
/// takes from them (the assignment fitted into the inter-stage variables, the emulation varyings, whether they spilled, the
/// pieces of the module keys) depends on the two layouts and on `SpillKey` only. Both layouts are held, so their addresses
/// identify them while the memo exists.
pub struct DrawVaryingsMemo {
    pub vsl: Rc<ProgramLayout>,
    pub fsl: Rc<ProgramLayout>,
    pub key: crate::draw::SpillKey,
    pub varyings: Rc<gl_shader::linker::VaryingAssignment>,
    pub extras: gl_shader::pulling::VaryingExtras,
    pub spilled: bool,
    /// `fit_key(varyings)` and `extras.key()`.
    pub fit_key: Rc<str>,
    pub extras_key: Rc<str>,
}

/// What a draw reads of a linked program's layout every time (found once per link).
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawFacts {
    pub vs: bool,
    pub tcs: bool,
    pub tes: bool,
    pub gs: bool,
    pub fs: bool,
    pub cs: bool,
    /// A sampler or image sits in a bindless table slot (a unit from `BINDLESS_UNIT_BASE`).
    pub bindless: bool,
    /// How many image uniforms the program has.
    pub images: usize,
}

impl Program {
    /// [`DrawFacts`] of the program's layout; `None` for a program that is not linked.
    pub fn draw_facts(&self) -> Option<DrawFacts> {
        if let Some((g, f)) = self.draw_facts.get() {
            if g == self.link_generation {
                return Some(f);
            }
        }
        let l = self.layout.as_ref()?;
        let has = |s: ShaderStage| l.stages.keys().any(|k| *k == s);
        let base = gl_shader::types_layout::BINDLESS_UNIT_BASE;
        let f = DrawFacts {
            vs: has(ShaderStage::Vertex),
            tcs: has(ShaderStage::TessControl),
            tes: has(ShaderStage::TessEvaluation),
            gs: has(ShaderStage::Geometry),
            fs: has(ShaderStage::Fragment),
            cs: has(ShaderStage::Compute),
            bindless: l.samplers.iter().any(|s| s.unit >= base) || l.images.iter().any(|i| i.unit >= base),
            images: l.images.len(),
        };
        self.draw_facts.set(Some((self.link_generation, f)));
        Some(f)
    }

    pub fn new(name: u32) -> Program {
        Program {
            name,
            uid: crate::object_table::next_object_uid(),
            shaders: Vec::new(),
            link_status: false,
            validate_status: false,
            info_log: String::new(),
            layout: None,
            uniform_data: vec![0; 16],
            sampler_records: None,
            uniform_version: 0,
            resource_version: 0,
            ubo_bindings: Vec::new(),
            ssbo_bindings: Vec::new(),
            attrib_bindings: IndexMap::new(),
            frag_data_bindings: IndexMap::new(),
            separable: false,
            separable_linked: false,
            no_vertex_stage: false,
            from_spirv: false,
            binary_retrievable: false,
            binary_retrievable_hint: false,
            modules: Default::default(),
            delete_pending: false,
            use_count: 0,
            link_generation: 0,
            linked_stages: Locked::default(),
            forced_buffered: None,
            gs4: Gs4Params::default(),
            tf_varyings: Vec::new(),
            tf_mode: GL_INTERLEAVED_ATTRIBS,
            xfb: None,
            binary_snapshot: None,
            from_binary: false,
            active_samplers: std::cell::RefCell::new(None),
            draw_facts: std::cell::Cell::new(None),
            attr_facts: std::cell::RefCell::new(None),
            spill_memo: std::cell::RefCell::new(None),
            varyings_memo: std::cell::RefCell::new(None),
            uniform_location_names: HashMap::new(),
            builtin_version: None,
            arb_version: String::new(),
            mesh: None,
        }
    }
}

/// Selected subroutine functions of one stage, valid for one program and link generation (TS `subroutineSel`
/// value; reset on program change).
#[derive(Clone, Debug, Default)]
pub struct SubroutineSelection {
    pub program: u32,
    pub generation: u64,
    pub selection: Vec<u32>,
}

/// The per-context state of the programs subsystem (the fields of TS `GLContextPrograms`).
#[derive(Debug)]
pub struct ProgramState {
    /// The program of `glUseProgram` (0: none; TS `currentProgram`).
    pub current_program: u32,
    /// The bound program pipeline: the name of an entry of `pipelines` (0: none), or
    /// [`pipelines::EXT_SSO_PIPELINE`] while the implicit EXT_separate_shader_objects pipeline is bound (TS
    /// `currentPipeline`; resolve it with [`ProgramState::current_pipeline_ref`]).
    pub current_pipeline: u32,
    /// The program pipeline objects of this context (TS `pipelines`).
    pub pipelines: ObjectTable<pipelines::ProgramPipeline>,
    /// EXT_separate_shader_objects: the implicit pipeline of glUseShaderProgramEXT (created at first use; TS
    /// `extSsoPipeline`).
    pub ext_sso_pipeline: Option<pipelines::ProgramPipeline>,
    /// The program being linked (stage translations take its ARB_geometry_shader4 parameters; 0: none).
    pub linking_program: u32,
    /// Named strings by tree location ("/a/b", normalized: no '.' / '..' tokens). Per context, as in the TS
    /// (`namedStrings` is a context field).
    pub named_strings: HashMap<String, NamedString>,
    /// Values of GLSL built-in constants overriding those derived from glGet*, for embedders that advertise lower
    /// limits than the context (such as a WebGL layer).
    pub glsl_constant_overrides: HashMap<String, i64>,
    /// GLSL compile settings for embedders (see [`GlslCompileOptions`]).
    pub glsl_compile_options: GlslCompileOptions,
    pub shader_f16_enabled: bool,
    /// Macros predefined in every shader (one per supported GLSL extension).
    pub glsl_extension_macros: ExtensionMacros,
    /// The built-in constants derived from glGet* (computed at the first compile; TS `builtinConstantCache`).
    pub builtin_constant_cache: Option<HashMap<String, i64>>,
    /// Subroutine selections per stage (TS `subroutineSel`).
    pub subroutine_sel: HashMap<ShaderStage, SubroutineSelection>,
    /// KHR_parallel_shader_compile: the thread count the application asked for, as a GLint (initially 0xFFFFFFFF:
    /// the implementation's choice; TS `maxShaderCompilerThreads`).
    pub max_shader_compiler_threads: i32,
}

impl ProgramState {
    pub fn new(native_es: bool) -> ProgramState {
        let (glsl_compile_options, glsl_extension_macros) = shaders::profile_defaults(native_es);
        ProgramState {
            current_program: 0,
            current_pipeline: 0,
            pipelines: ObjectTable::new(),
            ext_sso_pipeline: None,
            linking_program: 0,
            named_strings: HashMap::new(),
            glsl_constant_overrides: HashMap::new(),
            glsl_compile_options,
            shader_f16_enabled: true,
            glsl_extension_macros,
            builtin_constant_cache: None,
            subroutine_sel: HashMap::new(),
            max_shader_compiler_threads: -1,
        }
    }
}

impl ShareTables {
    /// TS `shader(name, fn)`: the shader of `name`. INVALID_VALUE for a name that is neither a shader nor a
    /// program, INVALID_OPERATION for a program.
    pub(crate) fn shader(&self, name: u32, func: &str) -> GlResult<&Shader> {
        match self.shaders_and_programs.get(name) {
            Some(ShaderOrProgram::Shader(s)) => Ok(s),
            Some(ShaderOrProgram::Program(_)) => Err(GlError::invalid_operation(format!("{func}: {name} is not a shader"))),
            None => Err(GlError::invalid_value(format!("{func}: {name} is not a shader or program"))),
        }
    }

    pub(crate) fn shader_mut(&mut self, name: u32, func: &str) -> GlResult<&mut Shader> {
        match self.shaders_and_programs.get_mut(name) {
            Some(ShaderOrProgram::Shader(s)) => Ok(s),
            Some(ShaderOrProgram::Program(_)) => Err(GlError::invalid_operation(format!("{func}: {name} is not a shader"))),
            None => Err(GlError::invalid_value(format!("{func}: {name} is not a shader or program"))),
        }
    }

    /// TS `program(name, fn)`: the program of `name` (INVALID_VALUE / INVALID_OPERATION as for [`Self::shader`]).
    pub(crate) fn program(&self, name: u32, func: &str) -> GlResult<&Program> {
        match self.shaders_and_programs.get(name) {
            Some(ShaderOrProgram::Program(p)) => Ok(p),
            Some(ShaderOrProgram::Shader(_)) => Err(GlError::invalid_operation(format!("{func}: {name} is not a program"))),
            None => Err(GlError::invalid_value(format!("{func}: {name} is not a shader or program"))),
        }
    }

    pub(crate) fn program_mut(&mut self, name: u32, func: &str) -> GlResult<&mut Program> {
        match self.shaders_and_programs.get_mut(name) {
            Some(ShaderOrProgram::Program(p)) => Ok(p),
            Some(ShaderOrProgram::Shader(_)) => Err(GlError::invalid_operation(format!("{func}: {name} is not a program"))),
            None => Err(GlError::invalid_value(format!("{func}: {name} is not a shader or program"))),
        }
    }

    /// The program of `name` if there is one (no error).
    pub(crate) fn program_opt(&self, name: u32) -> Option<&Program> {
        match self.shaders_and_programs.get(name) {
            Some(ShaderOrProgram::Program(p)) => Some(p),
            _ => None,
        }
    }

    pub(crate) fn program_opt_mut(&mut self, name: u32) -> Option<&mut Program> {
        match self.shaders_and_programs.get_mut(name) {
            Some(ShaderOrProgram::Program(p)) => Some(p),
            _ => None,
        }
    }

    /// TS `destroyProgram`: detaches the shaders (deleting those that were waiting for it) and removes the
    /// program.
    pub(crate) fn destroy_program(&mut self, name: u32) {
        let Some(ShaderOrProgram::Program(p)) = self.shaders_and_programs.remove(name) else { return };
        // EXT_mesh_shader: the internal programs of a mesh program go with it.
        if let Some(m) = &p.mesh {
            for n in [Some(m.compute), Some(m.render), m.task.as_ref().map(|t| t.1)].into_iter().flatten() {
                self.destroy_program(n);
            }
        }
        for sn in &p.shaders {
            let gone = match self.shaders_and_programs.get_mut(*sn) {
                Some(ShaderOrProgram::Shader(s)) => {
                    s.attached_count = s.attached_count.saturating_sub(1);
                    s.delete_pending && s.attached_count == 0
                }
                _ => false,
            };
            if gone {
                self.shaders_and_programs.remove(*sn);
            }
        }
    }
}

/// A context goes away: it no longer uses its current program (a deleted program then dies).
pub(crate) fn on_context_drop(ctx: &mut Context) {
    let name = std::mem::take(&mut ctx.programs.current_program);
    if name == 0 {
        return;
    }
    let share = ctx.share_ref();
    let mut t = share.lock();
    let dead = match t.program_opt_mut(name) {
        Some(p) => {
            p.use_count = p.use_count.saturating_sub(1);
            p.delete_pending && p.use_count == 0
        }
        None => false,
    };
    if dead {
        t.destroy_program(name);
    }
}

/// The single supported program binary format (`GL_PROGRAM_BINARY_FORMATS`; TS `GL_PROGRAM_BINARY_FORMAT_TWILIGHT`).
pub const GL_PROGRAM_BINARY_FORMAT_TWILIGHT: u32 = 0x10b1a;

/// `glGet*` of the programs subsystem's state; `None`: not one of its pnames.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<crate::Values>> {
    use crate::Value::*;
    let es = ctx.is_native_es();
    let one = |v: crate::Value| Some(Ok(crate::Values::new(&[v])));
    match pname {
        // With the implicit EXT_separate_shader_objects pipeline bound, the current program is its active program.
        GL_CURRENT_PROGRAM => {
            let p = &ctx.programs;
            let cur = match (p.current_program, p.ext_sso_bound(), &p.ext_sso_pipeline) {
                (0, true, Some(pp)) => pp.active_program,
                (c, _, _) => c,
            };
            one(Int(i64::from(cur)))
        }
        GL_PROGRAM_PIPELINE_BINDING => one(Int(if ctx.programs.ext_sso_bound() { 0 } else { i64::from(ctx.programs.current_pipeline) })),
        GL_MAX_SHADER_COMPILER_THREADS_KHR => one(Int(i64::from(ctx.programs.max_shader_compiler_threads))),
        GL_NUM_PROGRAM_BINARY_FORMATS => one(Int(1)),
        GL_NUM_SHADER_BINARY_FORMATS => one(Int(if es { 0 } else { 1 })),
        GL_PROGRAM_BINARY_FORMATS => one(Enum(GL_PROGRAM_BINARY_FORMAT_TWILIGHT)),
        GL_SHADER_BINARY_FORMATS if es => Some(Ok(crate::Values::new(&[]))),
        GL_SHADER_BINARY_FORMATS => one(Enum(GL_SHADER_BINARY_FORMAT_SPIR_V)),
        _ => None,
    }
}
