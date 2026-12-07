//! Linker types: header constants, program layout records and stage module options. Ports `src/glsl/linker/types.ts`
//! (plus `GsOptions`, `GsRecordLayout` and `VertexCacheLayout` of `geometry.ts`, which types.ts refers to and which
//! are declared here so that this file compiles on its own; `linker::geometry` should re-export them).
//!
//! Conventions of the port:
//! * Stage maps (`Partial<Record<ShaderStage, TranslatedStage>>`) are [`StageMap`] = `IndexMap<ShaderStage,
//!   Rc<TranslatedStage>>` (insertion order = the JS object's key order, which error precedence depends on).
//! * JS numbers that are integers (locations, offsets, sizes, indices) are `i64`; real-valued ones are `f64`.
//!   `Record<number, T>` is `BTreeMap<i64, T>` (integer keys iterate ascending in JS).
//! * `GPUTextureFormat` is its string spelling.
//! * Optional fields `x?: T` are `Option<T>`; `x?: boolean` is `bool` (false = absent).
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use indexmap::IndexMap;

use crate::pulling::{CaptureConfig, PullConfig, VaryingExtras};
use crate::tessellation::stages::RecordLayout;
use crate::tessellation::tes::{TesCapture, TesControlPoints, TesEntryOptions, TesOutput, TesXfb};
use crate::tessellation::TcsEntryOptions;
use crate::translator::stage_types::{BlockKind, BlockResMember, ImageAccessKind};
use crate::translator::stage_types::InterfaceVarRef;
use crate::translator::{DefaultUniformDecl, ShaderStage, TranslatedStage};
use crate::types::{BlockLayout, GType, ImageType, SamplerType};

/// `Partial<Record<ShaderStage, TranslatedStage>>`.
pub type StageMap = IndexMap<ShaderStage, Rc<TranslatedStage>, crate::fx::FxBuildHasher>;

/// Size of the per-draw header at the start of every default uniform block.
pub const DRAW_HEADER_BYTES: i64 = 128;
/// GL_MAX_UNIFORM_LOCATIONS.
pub const MAX_UNIFORM_LOCATIONS: i64 = 16384;
/// Size of the emulated sampler state record (border color, swizzle, flags, LOD bias, wrap/filter/compare, LOD range) per sampler.
pub const SAMPLER_STATE_BYTES: i64 = 48;

/// WGSL declarations shared by every module. Header fields:
/// a = (baseVertex, baseInstance, drawID, flags)  flags: 1 depth [0,1] clip, 2 upper-left origin, 4 program point size
/// b = (depthNear, depthFar, lineWidth, pointSize)
/// c = (viewport x, y, width, height)
/// d = (samples, GS layer filter, GS viewport filter, alpha test reference)
/// e = (draw framebuffer height, polygon offset constant (window z), reserved...)
/// f = (EXT_depth_bounds_test min, max, reserved...)
pub const COMMON_WGSL: &str = "struct _WHeader { a: vec4<i32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>, f: vec4<f32>, g: vec4<f32>, h: vec4<f32> }\nstruct _WSmpState { border: vec4<f32>, p: vec4<i32>, l: vec4<f32> }";

pub const HDR_FLAG_DEPTH_ZERO_TO_ONE: i64 = 1;
pub const HDR_FLAG_UPPER_LEFT: i64 = 2;
pub const HDR_FLAG_PROGRAM_POINT_SIZE: i64 = 4;
/// The viewport's depth range is the GL depth range (WebGPU clips before it and, with GL_DEPTH_CLAMP, clamps fragment
/// depths to it); the vertex stage outputs [0, 1] depths (reversed when near > far) instead of applying the range.
pub const HDR_FLAG_DEPTH_RANGE_VIEWPORT: i64 = 8;
/// GL_DEPTH_CLAMP on a device without WebGPU depth-clip-control: the vertex stage compresses the viewport depth
/// (see `depth_clamp.rs`) so that primitives beyond the near / far planes are not clipped; the fragment stage
/// (`ModuleOptions.depth_clamp`) restores and clamps it.
pub const HDR_FLAG_DEPTH_CLAMP_EMU: i64 = 16;
/// Bits 24..27 of the header flags: OVR_multiview view index (gl_ViewID_OVR).
pub const HDR_VIEW_SHIFT: i64 = 24;
// Bit 31 of the header flags stays 0: `precise` products XOR with it (the translator's _wpz).

/// `Partial<Record<ShaderStage, number>>` of the limits in [`LinkOptions`] (absent: no limit).
pub type StageLimits = IndexMap<ShaderStage, i64>;

/// `Partial<Record<ShaderStage, number>> & { combined?: number }`.
#[derive(Clone, Debug, Default)]
pub struct StageLimitsCombined {
    pub stages: StageLimits,
    pub combined: Option<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct LinkOptions {
    /// glBindAttribLocation bindings.
    pub attrib_locations: Option<IndexMap<String, i64>>,
    /// glBindFragDataLocation(Indexed) bindings: name -> (location, index).
    pub frag_data_locations: Option<IndexMap<String, (i64, i64)>>,
    /// GL_MAX_VERTEX_ATTRIBS: attribute locations at or above it fail the link.
    pub max_vertex_attribs: Option<i64>,
    /// GL_MAX_UNIFORM_LOCATIONS: uniform locations at or above it fail the link.
    pub max_uniform_locations: Option<i64>,
    /// GL_MAX_*_UNIFORM_COMPONENTS: default block uniforms a stage uses beyond it fail the link.
    pub max_uniform_components: Option<StageLimits>,
    /// GL_MAX_*_IMAGE_UNIFORMS and GL_MAX_COMBINED_IMAGE_UNIFORMS: active image uniforms beyond them fail the link.
    pub max_image_uniforms: Option<StageLimitsCombined>,
    /// The storage textures a stage can bind: the image uniforms past them are bound as buffers (see `buffered_image_mismatch`).
    pub max_storage_textures: Option<i64>,
    /// The storage textures the device has (texture-formats-tier1 / tier2): an image one stage writes and another reads is read-write in the
    /// program's one binding, buffer-backed in every stage when the device has no read-write storage texture of its format.
    pub storage_caps: Option<crate::image_codec::StorageCaps>,
    /// GL_MAX_*TEXTURE_IMAGE_UNITS by stage and combined: more active samplers fail the link.
    pub max_texture_units: Option<StageLimitsCombined>,
    /// GL_MAX_COMBINED_ATOMIC_COUNTERS / _BUFFERS: more counters or buffers in all stages together fail the link.
    pub max_combined_atomic_counters: Option<MaxAtomicCounters>,
    /// GL_MAX_*_UNIFORM_BLOCKS / GL_MAX_*_SHADER_STORAGE_BLOCKS and their combined limits (active blocks).
    pub max_uniform_blocks: Option<StageLimitsCombined>,
    pub max_storage_blocks: Option<StageLimitsCombined>,
    /// GL_MAX_UNIFORM_BLOCK_SIZE / GL_MAX_SHADER_STORAGE_BLOCK_SIZE: larger blocks fail the link.
    pub max_block_size: Option<MaxBlockSize>,
    /// GL_PROGRAM_SEPARABLE: stages may be missing their neighbours (supplied by other programs of a pipeline).
    pub separable: bool,
    /// A program the application made separable: gl_PerVertex members need redeclared blocks (GL 4.6 section 7.4.1).
    pub per_vertex_redeclaration: bool,
    /// Compatibility profile: a program without shaders links (fixed-function processing).
    pub allow_empty: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct MaxAtomicCounters {
    pub counters: i64,
    pub buffers: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct MaxBlockSize {
    pub ubo: i64,
    pub ssbo: i64,
}

/// A GL-visible active uniform (default block or block member).
#[derive(Clone, Debug)]
pub struct UniformInfo {
    pub name: String,
    pub ty: GType,
    pub gl_type: u32,
    /// Array size (1 for non-arrays).
    pub size: i64,
    /// Byte offset (default block or within its block).
    pub offset: i64,
    pub array_stride: i64,
    pub matrix_stride: i64,
    /// -1 for the default uniform block.
    pub block_index: i64,
    /// Base location in the default block, -1 for block members.
    pub location: i64,
    /// First sampler / image index (per array element consecutive) for opaque uniforms.
    pub sampler_index: Option<i64>,
    pub image_index: Option<i64>,
    pub atomic_counter_binding: Option<i64>,
    /// Compatibility built-in state uniform (gl_ModelViewMatrix, ...): location -1, set by the context.
    pub builtin: bool,
    /// Half float components stored as floats (emulated half floats).
    pub half_as_float: bool,
}

/// A leaf of a compatibility built-in uniform in the default block (filled from fixed-function state).
#[derive(Clone, Debug)]
pub struct BuiltinUniformLeaf {
    pub name: String,
    pub ty: GType,
    pub size: i64,
    pub offset: i64,
    pub array_stride: i64,
    pub matrix_stride: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformLocationInfo {
    pub uniform: i64,
    pub element: i64,
}

/// `ProgramSampler.vars` element.
#[derive(Clone, Debug)]
pub struct SamplerVar {
    pub stage: ShaderStage,
    pub tex_var: String,
    pub smp_var: String,
}

#[derive(Clone, Debug)]
pub struct ProgramSampler {
    pub gl_name: String,
    pub ty: SamplerType,
    /// Current texture unit (set with glUniform1i).
    pub unit: i64,
    /// Per stage WGSL variables.
    pub vars: Vec<SamplerVar>,
}

/// `{ stage, wgslVar }` (images, atomic counter buffers).
#[derive(Clone, Debug)]
pub struct StageVar {
    pub stage: ShaderStage,
    pub wgsl_var: String,
}

#[derive(Clone, Debug)]
pub struct ProgramImage {
    pub gl_name: String,
    pub ty: ImageType,
    /// GPUTextureFormat spelling.
    pub format: String,
    /// 'read' | 'write' | 'read_write'.
    pub access: ImageAccessKind,
    pub unit: i64,
    pub vars: Vec<StageVar>,
    /// Backed by a storage buffer (image atomics emulation).
    pub buffered: bool,
    /// Multisample image: no binding, only the state record (width, height, layers, samples).
    pub size_only: bool,
    /// Declared without a format qualifier (writeonly): the module variant takes the bound unit's format.
    pub formatless: bool,
}

/// `ProgramBlock.vars` element.
#[derive(Clone, Debug)]
pub struct BlockVar {
    pub stage: ShaderStage,
    pub wgsl_var: String,
    pub writable: bool,
}

/// `ProgramBlock.members` element (the same record as the translator's `BlockResource.members`).
pub type BlockMember = BlockResMember;

#[derive(Clone, Debug)]
pub struct ProgramBlock {
    pub kind: BlockKind,
    pub name: String,
    pub size: i64,
    pub binding: i64,
    pub members: Vec<BlockMember>,
    /// 'std140' | 'std430'.
    pub layout: BlockLayout,
    pub vars: Vec<BlockVar>,
    /// Indices of the block's members in `uniforms` (UBOs only).
    pub uniform_indices: Vec<i64>,
    /// GL_BUFFER_DATA_SIZE when it differs from `size` (SPIR-V explicit layouts).
    pub data_size: Option<i64>,
}

#[derive(Clone, Debug)]
pub struct AttributeInfo {
    /// Referenced by the vertex shader code.
    pub referenced: bool,
    pub name: String,
    pub ty: GType,
    pub gl_type: u32,
    pub size: i64,
    pub location: i64,
    /// Compatibility built-in attribute: the vertex array slot it reads (FF_ATTRIB); `location` is only its shader location.
    pub slot: Option<i64>,
    /// layout(component): first component of the location read.
    pub component: Option<i64>,
}

#[derive(Clone, Debug)]
pub struct FragOutputInfo {
    pub name: String,
    pub ty: GType,
    pub location: i64,
    pub index: i64,
    pub accessor: String,
    /// layout(component) (declared outputs only).
    pub component: Option<i64>,
    /// gl_FragColor: written to every color buffer.
    pub broadcast: bool,
    /// Declared `inout` (framebuffer fetch): starts with the framebuffer's value.
    pub fetch: bool,
}

/// `ProgramLayout.defaultMembers` element: a `DefaultUniformDecl` plus its offset in the default block (-1: inactive).
/// The decl is a copy (TS: spread) of the first stage's; the linker merges `location` / `init` of later stages into it.
#[derive(Clone, Debug)]
pub struct DefaultMember {
    pub decl: DefaultUniformDecl,
    pub offset: i64,
}

/// `ProgramLayout.defaultInit` element.
#[derive(Clone, Debug)]
pub struct DefaultInit {
    pub offset: i64,
    pub data: Vec<u8>,
}

/// `ProgramLayout.atomicCounterBuffers` element.
#[derive(Clone, Debug)]
pub struct AtomicCounterBuffer {
    pub binding: i64,
    pub vars: Vec<StageVar>,
    pub data_size: i64,
}

/// Reflection for a linked GL program (one or more stages).
#[derive(Clone)]
pub struct ProgramLayout {
    pub stages: StageMap,
    pub attributes: Vec<AttributeInfo>,
    pub frag_outputs: Vec<FragOutputInfo>,
    /// The declared fragment outputs when outputs sharing locations were grouped (reflection, glGetFragDataLocation).
    pub frag_outputs_reflect: Option<Vec<FragOutputInfo>>,
    pub uniforms: Vec<UniformInfo>,
    pub locations: Vec<Option<UniformLocationInfo>>,
    /// Explicit locations of inactive uniforms: glUniform* calls on them are ignored without an error (None: absent).
    pub inactive_locations: Option<BTreeSet<i64>>,
    /// Default uniform block: size and per-stage WGSL members.
    pub default_block_size: i64,
    /// Offset of the emulated sampler state table (one record per entry of `samplers`).
    pub sampler_state_offset: i64,
    /// Offset of the image dimension table (one vec4<u32> per entry of `images`).
    pub image_state_offset: i64,
    /// Offset of the subroutine selection table (one vec4<u32> per subroutine uniform location, stages concatenated).
    pub subroutine_state_offset: i64,
    /// First table entry of each stage's subroutine uniform locations.
    pub subroutine_base: IndexMap<ShaderStage, i64>,
    pub default_members: Vec<DefaultMember>,
    /// Initial values of uniforms with initializers: offset -> bytes.
    pub default_init: Vec<DefaultInit>,
    pub samplers: Vec<ProgramSampler>,
    pub images: Vec<ProgramImage>,
    pub uniform_blocks: Vec<ProgramBlock>,
    pub storage_blocks: Vec<ProgramBlock>,
    pub atomic_counter_buffers: Vec<AtomicCounterBuffer>,
    pub workgroup_size: [i64; 3],
    /// GL_ARB_compute_variable_group_size (workgroupSize is then [0, 0, 0], as GL_COMPUTE_WORK_GROUP_SIZE reports).
    pub variable_group_size: bool,
    /// Varying assignment, recomputed for separable pipelines.
    pub varyings: Rc<VaryingAssignment>,
    /// Leaves of the compatibility built-in uniforms (including hidden ones) with their default block offsets.
    pub builtin_uniforms: Vec<BuiltinUniformLeaf>,
}

/// Varying assignment of a program's interface. (The TS `fitCache` WeakMap memoising [`crate::linker::fit_varyings`] by
/// assignment identity is omitted: it only saves recomputation. TS code that keys other caches by the identity of a
/// `VaryingAssignment` has to use [`crate::linker::fit_key`]-style content keys instead.)
#[derive(Clone, Debug, Default)]
pub struct VaryingAssignment {
    /// Fragment input name -> location.
    pub locations: IndexMap<String, i64>,
    /// Producer (vertex / geometry / tessellation evaluation) output name -> location, for the outputs the fragment stage consumes.
    pub outputs: IndexMap<String, i64>,
    /// Fragment input name -> producer output name (matched inputs).
    pub producers: Option<IndexMap<String, String>>,
    /// Producer output name -> the fragment input it feeds, when their interpolation differs (see matchVaryings).
    pub consumers: Option<IndexMap<String, InterfaceVarRef>>,
    /// Component packing, used when the varyings need more locations than the draw can use (WebGPU's inter-stage
    /// variables, minus emulation varyings and built-ins; GL counts components, GL_MAX_VARYING_COMPONENTS):
    /// see fitVaryings.
    pub packed: Option<PackedVaryings>,
}

/// Scalar kind of a packed location: flat locations of every type are u32 (bit casts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackScalar {
    Float,
    Uint,
}

impl PackScalar {
    /// 'float' | 'uint'.
    pub fn as_str(self) -> &'static str {
        match self {
            PackScalar::Float => "float",
            PackScalar::Uint => "uint",
        }
    }
}

/// `PackedLoc.sampling`: '' = pixel center (or per-sample with sample shading), 'centroid', 'sample'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackSampling {
    Center,
    Centroid,
    Sample,
}

impl PackSampling {
    pub fn as_str(self) -> &'static str {
        match self {
            PackSampling::Center => "",
            PackSampling::Centroid => "centroid",
            PackSampling::Sample => "sample",
        }
    }
}

/// One packed location: a vec4 of one scalar kind, interpolation and sampling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedLoc {
    pub s: PackScalar,
    /// Interpolation attribute ('', ' @interpolate(linear)', ' @interpolate(flat)').
    pub interp: String,
    /// Sampling of float locations.
    pub sampling: PackSampling,
    /// Spilled: no inter-stage variable. The fragment stage reads the component values of the primitive's
    /// vertices from the vertex records of the draw and interpolates them with emulated barycentrics.
    pub spilled: bool,
}

/// `{ loc, comp }`: placement of one component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackPlace {
    pub loc: i64,
    pub comp: i64,
}

#[derive(Clone, Debug)]
pub struct PackedVaryings {
    /// Fragment input name -> per-slot, per-component placement.
    pub inputs: IndexMap<String, Vec<Vec<PackPlace>>>,
    /// Producer output name -> per-slot, per-component placement.
    pub outputs: IndexMap<String, Vec<Vec<PackPlace>>>,
    /// Packed locations (real ones first, then the spilled ones).
    pub locs: Vec<PackedLoc>,
    /// Number of real (inter-stage) locations.
    pub real: i64,
}

// ---------------------------------------------------------------------------
// WGSL module generation

/// EXT_fragment_shading_rate: the draw call rate (packed like gl_ShadingRateEXT: log2 width << 2 | log2 height),
/// the two combiner operations (0 keep, 1 replace, 2 min, 3 max, 4 mul) and the shading rate attachment's texel
/// size (the attachment is bound as _wsrt).
#[derive(Clone, Debug)]
pub struct FsrOptions {
    pub rate: i64,
    pub ops: [i64; 2],
    /// (texelWidth, texelHeight).
    pub attachment: Option<(i64, i64)>,
}

/// Name of the primitive shading rate output (and of the hidden fragment input reading it).
pub const PRIMITIVE_SHADING_RATE: &str = "gl_PrimitiveShadingRateEXT";

/// `BindingKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    Default, Ubo, Ssbo, Texture, Sampler, Image, Imagebuf, Atomic, Pull, Vbuf, Ibuf, Xfb,
    Gsparams, Gscache, Gsout, Gsidx, Tsparams, Tscache, Tscp, Tspatch, Tsargs, Tsout, Tspre, Vcache,
    Earlydepth, Earlystencil, Earlymarker, Fbfetch, Spill, Fsstat, Sparseres, Sparseresimg, Fsrimg, Cubefaces,
    Bordertex, Atomicpack, Lock64, Imagepool, Blockpool, Sharedmem, Virtualbase, Largepiece,
}

impl BindingKind {
    /// The TS spelling.
    pub fn as_str(self) -> &'static str {
        use BindingKind::*;
        match self {
            Default => "default", Ubo => "ubo", Ssbo => "ssbo", Texture => "texture", Sampler => "sampler", Image => "image",
            Imagepool => "imagepool", Blockpool => "blockpool", Sharedmem => "sharedmem", Virtualbase => "virtualbase", Largepiece => "largepiece", Imagebuf => "imagebuf", Atomic => "atomic", Pull => "pull", Vbuf => "vbuf", Ibuf => "ibuf", Xfb => "xfb",
            Gsparams => "gsparams", Gscache => "gscache", Gsout => "gsout", Gsidx => "gsidx", Tsparams => "tsparams",
            Tscache => "tscache", Tscp => "tscp", Tspatch => "tspatch", Tsargs => "tsargs", Tsout => "tsout", Tspre => "tspre",
            Vcache => "vcache", Earlydepth => "earlydepth", Earlystencil => "earlystencil", Earlymarker => "earlymarker",
            Fbfetch => "fbfetch", Spill => "spill", Fsstat => "fsstat", Sparseres => "sparseres", Sparseresimg => "sparseresimg",
            Fsrimg => "fsrimg", Cubefaces => "cubefaces", Bordertex => "bordertex", Atomicpack => "atomicpack", Lock64 => "lock64",
        }
    }
}

/// The locks of the 64-bit storage atomics each buffer variable owns: the element picks one (see `Translator::lock64`).
pub const LOCK64_STRIPES: i64 = 128;
/// Words of the lock buffer: 64 buffer variables, [`LOCK64_STRIPES`] locks each.
pub const LOCK64_COUNT: i64 = 64 * LOCK64_STRIPES;

#[derive(Clone, Debug)]
pub struct BindingSlot {
    pub binding: i64,
    pub kind: BindingKind,
    /// Index into the program's samplers/images/uniformBlocks/storageBlocks/atomicCounterBuffers.
    pub index: i64,
    pub writable: bool,
    /// Multisample array textures: the layer bound at this slot (one 2D multisampled texture per layer).
    pub layer: Option<i64>,
    /// Uniform block bound as a read-only storage buffer (more blocks than WebGPU uniform buffer slots).
    pub storage: bool,
    /// Multisample sampler bound to an emulated (per-sample layered) texture: a texture_2d_array.
    pub ms_layered: bool,
    /// Image declared read-write for several aliased images (see ModuleOptions.imageAliases).
    pub read_write: bool,
}

#[derive(Clone, Debug)]
pub struct StageModule {
    pub stage: ShaderStage,
    pub code: String,
    pub entry_point: String,
    pub bindings: Vec<BindingSlot>,
    /// The default block binding is an array of this many per-draw records ([`ModuleOptions::draw_records`] applied;
    /// 0: one block).
    pub draw_records: i64,
    /// The module declares the default block (a binding of its own group, or the one of [`ModuleOptions::default_group`]): a
    /// fragment stage that does not has no use for the vertex group's binding being visible to it (a binding visible to a stage
    /// counts against that stage's uniform buffer limit).
    pub reads_default: bool,
}

/// Header word (`_w_hdr.f.w`) that marks a window of per-draw records: nonzero in the first record of a window, zero in a
/// block of its own.
pub const HDR_RECORDS_WORD: usize = 23;

/// Per-draw records of the default block ([`ModuleOptions::draw_records`]). The binding is an array of `count` blocks (the
/// stride: the block's size); a draw binds either a block of its own (record 0, header word [`HDR_RECORDS_WORD`] zero) or
/// a window of records whose first record has that word set, and then reads record `instance_index` (the draw's first
/// instance: such draws are drawn with one instance and no instance-rate vertex buffers). gl_InstanceID is then 0 and
/// gl_InstanceIndex the base instance of the header. The fragment stage gets the record index from the vertex stage, a flat
/// `u32` at `location` (`None`: no fragment stage reads it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawRecords {
    pub count: i64,
    pub location: Option<i64>,
}

/// `VertexInputFormat.kind` / `FbFetchColor.kind`: 'float' | 'sint' | 'uint'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    Float,
    Sint,
    Uint,
}

/// `VertexInputFormat.normalize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalize32 {
    Unorm32,
    Snorm32,
    /// GL_INT_2_10_10_10_REV / GL_UNSIGNED_INT_2_10_10_10_REV fetched as one 32-bit word, unpacked to four floats
    /// (normalized or not; `bgra`: the GL_BGRA component order).
    Packed1010102 { signed: bool, normalized: bool, bgra: bool },
    /// GL_FIXED (16.16 fixed point) fetched as 32-bit integers.
    Fixed,
}

/// Per-location vertex input format override: scalar kind and component count actually fed by the vertex buffer.
#[derive(Clone, Debug)]
pub struct VertexInputFormat {
    pub kind: InputKind,
    pub components: i64,
    /// Normalize 32-bit integers to float in the shader (GL_INT / GL_UNSIGNED_INT with normalized = true).
    pub normalize: Option<Normalize32>,
}

/// `ModuleOptions.outputCast` value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputCast {
    I32,
    U32,
}

/// `ModuleOptions.outputFactors` value.
#[derive(Clone, Debug)]
pub struct OutputFactor {
    pub f: Vec<f64>,
    pub lo: f64,
    pub hi: f64,
}

/// `ModuleOptions.msEmuSample`.
#[derive(Clone, Copy, Debug)]
pub struct MsEmuSample {
    pub index: i64,
    pub count: i64,
    pub per_sample: bool,
    /// Programmable sample locations (ARB_sample_locations) of the `count` samples: positions within the pixel
    /// (as `gl_SamplePosition`). `None`: the standard pattern.
    pub positions: Option<[(f64, f64); 32]>,
}

impl MsEmuSample {
    /// Position within the pixel of sample `k`: its programmed location, else the standard pattern.
    pub fn position(&self, k: i64) -> (f64, f64) {
        match self.positions {
            Some(t) if (0..self.count.min(32)).contains(&k) => t[k as usize],
            _ => super::gl_support::sample_position(self.count, k),
        }
    }
}

/// `ModuleOptions.fbFetch.colors` value.
#[derive(Clone, Debug)]
pub struct FbFetchColor {
    pub kind: InputKind,
    pub samples: i64,
    pub layered: bool,
}

#[derive(Clone, Debug, Default)]
pub struct FbFetchOptions {
    pub colors: BTreeMap<i64, FbFetchColor>,
    pub depth: Option<i64>,
    pub stencil: Option<i64>,
    pub layered: bool,
    /// EXT_depth_bounds_test: fragments whose stored depth (the depth snapshot) is outside [min, max] (header `f.xy`: the bounds
    /// change from draw to draw, so they are not in the source) are discarded.
    pub depth_bounds: bool,
}

/// `ModuleOptions.earlyTests.stencil`.
#[derive(Clone, Debug)]
pub struct EarlyStencil {
    pub op: String,
    pub reference: i64,
    pub mask: i64,
}

/// `ModuleOptions.earlyTests.marker.emu`.
#[derive(Clone, Copy, Debug)]
pub struct MarkerEmu {
    pub count: i64,
    pub index: i64,
}

/// One texture of a texture held in pieces (`gpu::TexturePiece`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LargePiece {
    pub layer0: i64,
    pub layers: i64,
    pub level0: i64,
    pub levels: i64,
    pub x0: i64,
    pub y0: i64,
    pub width: i64,
    pub height: i64,
}

/// A sampler of a texture held in pieces: its index, the size of the texture's level 0, its layers, the view's levels and first level.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LargeSampler {
    pub index: i64,
    pub width: i64,
    pub height: i64,
    pub layers: i64,
    pub levels: i64,
    pub base: i64,
    pub pieces: Vec<LargePiece>,
}

/// `ModuleOptions.earlyTests.marker`.
#[derive(Clone, Copy, Debug)]
pub struct EarlyMarker {
    pub samples: i64,
    /// The shader runs for every fragment and the samples left out are dropped after it (its side effects happen as for tests after it); else before it.
    pub late: bool,
    pub emu: Option<MarkerEmu>,
}

/// layout(early_fragment_tests) emulation: the depth / stencil tests evaluated by the shader against the buffers before
/// the draw (bound as textures) ahead of its side effects. Comparison operators are WGSL ('<', '==', ...; 'false' /
/// 'true' for NEVER / ALWAYS).
#[derive(Clone, Debug)]
pub struct EarlyTests {
    pub depth: Option<String>,
    pub stencil: Option<EarlyStencil>,
    /// Instead of the tests: a marker of the samples that passed them in a depth / stencil-only pass (multisampled
    /// targets, ARB_post_depth_coverage): `samples` of the (natively multisampled) marker, or emulated multisampling
    /// (`emu`: the GL sample count, one marker layer per sample; the pass draws sample `index`).
    pub marker: Option<EarlyMarker>,
}

/// `ModuleOptions.sparseImages` value.
#[derive(Clone, Copy, Debug)]
pub struct SparseImage {
    pub level: i64,
    pub layer: i64,
}

/// `ModuleOptions.lineStipple`.
#[derive(Clone, Copy, Debug)]
pub struct LineStipple {
    pub pattern: i64,
    pub factor: i64,
}

/// `ModuleOptions.depthClip`.
#[derive(Clone, Copy, Debug)]
pub struct DepthClip {
    /// The clipped plane's window depth (a JS number: any depth).
    pub plane: f64,
    pub below: bool,
}

/// `ModuleOptions.depthClamp`: GL_DEPTH_CLAMP without depth-clip-control (see `depth_clamp.rs`).
#[derive(Clone, Copy, Debug)]
pub struct DepthClampEmu {
    /// The viewport's depth range, `[min(n, f), max(n, f)]`.
    pub lo: f64,
    pub hi: f64,
    /// The draw has a depth attachment with a depth aspect: the stage writes `frag_depth` (WebGPU rejects the output
    /// otherwise).
    pub write: bool,
    /// AMD_depth_clamp_separate with one plane clamped: the other plane's window depth, and whether the depths below it
    /// (else above it) are clipped. The restored depth is tested against it before it is clamped.
    pub clip: Option<(f64, bool)>,
}

/// `ModuleOptions.polygonOffset`: the polygon offset of a draw applied by the fragment stage (GL 4.6 14.6.5, eq. 14.13),
/// where WebGPU's depth bias cannot represent it exactly. The stage writes `frag_depth = clamp(z + o, 0, 1)` with `z`
/// the rasterized (clipped) window depth and `o = m * factor + r * units` (clamped by `clamp`), `m = max(|dz/dx|,
/// |dz/dy|)` from the window depth's derivatives (polygons drawn as lines / points: the source polygon's, `slope`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolygonOffsetEmu {
    /// GL's factor (0 for polygons drawn as lines / points whose slope no stage sees: geometry / tessellation outputs).
    pub factor: f64,
    /// GL's units.
    pub units: f64,
    /// `r` of a fixed-point depth buffer; `None`: a floating-point one, `r = 2^(e - 23)` with `e` the exponent of the
    /// fragment's depth.
    pub r: Option<f64>,
    /// GL's offset clamp (0: none).
    pub clamp: f64,
    /// A polygon drawn as lines / points (polygon mode LINE / POINT): `m` is the source polygon's, computed by the pulled
    /// vertex stage from its three window positions and passed as the flat varying `VaryingExtras::polygon_slope`
    /// (derivatives of the line's / point's own depth are meaningless). Without that varying the slope part is left out.
    pub slope: bool,
    /// The depth range `(n, f)` the stage applies itself (a range narrower than [0, 1]: the viewport takes depths [0, 1]
    /// so that WebGPU clamps the offset depth to [0, 1] as GL does, not to the depth range): the window depth becomes `n
    /// + (f - n) * z` before the offset. `None`: applied by the viewport (or by `depth_range_map` for gl_FragDepth
    /// writers, which then takes precedence).
    pub range: Option<(f64, f64)>,
    /// A natively multisampled (4x) draw whose fragment stage runs per sample: the depth is moved from the position the
    /// stage sees to the sample's standard location along the polygon's plane, so that every sample keeps its own depth.
    pub per_sample: bool,
}

/// `ModuleOptions.windowRects`.
#[derive(Clone, Debug)]
pub struct WindowRects {
    pub inclusive: bool,
    pub rects: Vec<Vec<f64>>,
}

/// `ModuleOptions.tes`: `Omit<TesEntryOptions, 'outputs' | 'epilogue'>`; [`TesModuleOptions::entry_options`] adds them.
#[derive(Clone, Debug, Default)]
pub struct TesModuleOptions {
    pub cp: TesControlPoints,
    pub patch: Option<RecordLayout>,
    pub cp_count: u32,
    pub capture: Option<TesCapture>,
    pub xfb: Option<TesXfb>,
    pub extras: Option<VaryingExtras>,
    pub clip_distances: bool,
}

impl TesModuleOptions {
    /// `{ ...o.tes, outputs, epilogue }`.
    pub fn entry_options<'a>(&self, outputs: Vec<TesOutput>, epilogue: Box<dyn Fn(&str) -> Vec<String> + 'a>) -> TesEntryOptions<'a> {
        TesEntryOptions {
            cp: self.cp.clone(), patch: self.patch.clone(), cp_count: self.cp_count, outputs, epilogue, capture: self.capture.clone(), xfb: self.xfb.clone(),
            extras: self.extras.clone(), clip_distances: self.clip_distances,
        }
    }
}

#[derive(Clone, Default)]
pub struct ModuleOptions {
    /// Work group size of a compute shader with a variable size (GL_ARB_compute_variable_group_size).
    pub workgroup_size: Option<[i64; 3]>,
    /// Height of the render target (fragment shaders whose gl_FragCoord is redeclared with origin_upper_left).
    pub frag_coord_height: Option<i64>,
    /// Fragment stage drawn without a depth attachment: gl_FragDepth writes have no effect (no frag_depth output, which
    /// WebGPU rejects without a depth-stencil state).
    pub no_depth_output: bool,
    /// Fragment stage: gl_FrontFacing is this constant (polygons of one facing rasterized as lines or points).
    pub front_facing: Option<bool>,
    /// Bind group index for this stage.
    pub group: i64,
    /// The default block is read from binding 0 of this group, which another stage's module declares and binds (the vertex
    /// stage of the same program: one dynamic offset for both stages), instead of a binding of this stage's group.
    pub default_group: Option<i64>,
    /// Per-draw records of the default block (see [`DrawRecords`]): the vertex stage of a plain draw, and the fragment stage
    /// that reads the block through the vertex group's binding (`default_group`).
    pub draw_records: Option<DrawRecords>,
    /// For vertex stages: format fed at each location. Missing entries use the shader's type.
    pub vertex_inputs: Option<BTreeMap<i64, VertexInputFormat>>,
    /// Fragment outputs: which locations have color attachments (others are dropped).
    pub color_targets: Option<BTreeSet<i64>>,
    /// Integer outputs written to attachments of the other signedness: their bits as this WGSL type (by location).
    pub output_cast: Option<BTreeMap<i64, OutputCast>>,
    /// Varying assignment (vertex outputs / fragment inputs).
    pub varyings: Option<Rc<VaryingAssignment>>,
    /// Fragment stage, spilled varyings: record word of each component of each spilled packed location (-1: unused).
    pub spill_words: Option<Vec<Vec<i64>>>,
    /// Fragment stage: count invocations in a storage counter (GL_FRAGMENT_SHADER_INVOCATIONS).
    pub count_invocations: bool,
    /// Images bound to sparse textures (by layout image index): level and first layer of the binding. Stores and
    /// atomics test the page residency of their texel.
    pub sparse_images: Option<BTreeMap<i64, SparseImage>>,
    /// Atomic counter buffers bound at offsets that are not storage-aligned: word bias of each (by buffer index).
    pub atomic_bias: Option<BTreeMap<i64, i64>>,
    /// Atomic counter buffers sharing another one's binding (index -> that buffer's index; see atomicCounterRanges).
    pub atomic_aliases: Option<BTreeMap<i64, i64>>,
    /// Storage blocks bound to one buffer (index -> group: the first such block): every block of a group with a written
    /// block binds read-write where the stage can write (WebGPU rejects writable and read-only bindings of a buffer
    /// in a synchronization scope).
    pub ssbo_groups: Option<BTreeMap<i64, i64>>,
    /// Storage blocks of one layout bound to the same buffer range (index -> the first such block, whose binding they use).
    pub ssbo_aliases: Option<BTreeMap<i64, i64>>,
    /// The stage's atomic counter buffers share one storage binding (kind 'atomicpack', laid out by
    /// atomicPackLayout): the stage would otherwise exceed the WebGPU per-stage storage buffer limit.
    pub atomic_pack: bool,
    /// EXT_fragment_shading_rate state of the draw (absent: 1x1 shading).
    pub fsr: Option<FsrOptions>,
    /// Vertex pulling configuration (vertex stage).
    pub pull: Option<PullConfig>,
    /// Transform feedback capture (vertex stage as a compute shader; requires `pull`).
    pub capture: Option<CaptureConfig>,
    /// Geometry shader emulation parameters (geometry stage).
    pub gs: Option<GsOptions>,
    /// Tessellation emulation (tess control / evaluation stages). TS: `tes` is `Omit<TesEntryOptions, 'outputs' | 'epilogue'>`.
    /// (`Rc`: `TcsEntryOptions` is not `Clone`.)
    pub tcs: Option<Rc<TcsEntryOptions>>,
    pub tes: Option<TesModuleOptions>,
    /// Extra emulation varyings (both stages must agree).
    pub extras: Option<VaryingExtras>,
    /// The device supports the clip-distances feature.
    pub clip_distances_builtin: bool,
    /// The draw's color/depth targets are single-sampled (gl_SampleMask is ignored).
    pub single_sample: bool,
    /// Force per-sample shading (GL_SAMPLE_SHADING).
    pub sample_shading: bool,
    /// GL_SAMPLE_ALPHA_TO_ONE emulation with this many samples (0 = off): float color outputs get alpha 1.
    pub alpha_to_one_samples: i64,
    /// In-shader GL_SAMPLE_ALPHA_TO_COVERAGE with this many samples (0 = off): the coverage mask is
    /// computed from the alpha of color output 0 (before alpha-to-one) and written to sample_mask.
    pub alpha_to_coverage_samples: i64,
    /// NV_alpha_to_coverage_dither_control ENABLE: the covered sample count dithered with a 4x4 ordered pattern.
    pub alpha_to_coverage_dither: bool,
    /// Blend source factors applied in the shader (by color location): the rgb output is clamped to [lo, hi] (the
    /// fixed-point range of the target) and multiplied by f (the draw's blending then uses source factor ONE).
    pub output_factors: Option<BTreeMap<i64, OutputFactor>>,
    /// ARB_shader_stencil_export: the pass of stencil bit n (0-7) discards fragments whose gl_FragStencilRefARB has bit n
    /// clear (-1: the first pass, which writes reference 0).
    pub stencil_export_bit: Option<i64>,
    /// ARB_bindless_texture draws with more handles than table slots, one pass per table chunk: discard the fragments
    /// whose lookups missed the chunk; later passes (1) also those without a lookup (drawn by the first pass).
    pub bindless_pass: Option<u8>,
    /// Color outputs (by location) of normalized formats stored as floats: clamped to [lo, 1].
    pub norm_clamp: Option<BTreeMap<i64, f64>>,
    /// Logic-op emulation: write a coverage marker (vec4(1)) to this color location.
    pub coverage_output: Option<i64>,
    /// Exact GL_SAMPLES_PASSED on a device whose occlusion queries are booleans: write vec4(1) to this color location (an
    /// additively blended count target of the draw: blending happens for the samples that passed the tests).
    pub count_output: Option<i64>,
    /// A device without dual-source blending: the output with index 1 goes to the color location [`crate::linker::fragment_outputs::dual_output_location`].
    pub dual_emulated: bool,
    /// Emulated multisampling: this draw renders sample `index` of `count` into single-sample targets (the
    /// viewport is moved so that pixel centers are the sample's position). gl_SampleID / gl_SamplePosition /
    /// gl_SampleMaskIn are constants, gl_FragCoord is corrected, and coverage masks (gl_SampleMask,
    /// alpha-to-coverage) discard the fragment when they exclude the sample. `perSample`: the GL fragment
    /// shader runs per sample (gl_FragCoord is the sample position).
    pub ms_emu_sample: Option<MsEmuSample>,
    /// GL_MULTISAMPLE disabled on emulated (per-sample pass) storage with a side-effecting fragment shader: the pass of
    /// sample N reports gl_SampleMaskIn = 1 << N, so the separate invocations cover disjoint samples.
    pub sample_mask_in_bit: Option<i64>,
    /// GL_SAMPLE_MASK value ANDed into gl_SampleMaskIn.
    pub sample_mask_in: Option<i64>,
    /// Indices (ProgramLayout.samplers) of sampler2DMS samplers bound to emulated multisample textures.
    pub ms_layered: Option<Vec<i64>>,
    /// Images declared read-write (they stand for several images of different accesses, see imageAliases).
    pub image_read_write: Option<Vec<i64>>,
    /// Images bound to the same texture image as another one of the stage: they use that image's variable.
    pub image_aliases: Option<BTreeMap<i64, i64>>,
    /// Integer multisample samplers bound to textures of the other signedness (declared as such, loads bitcast).
    pub ms_sign_flip: Option<Vec<i64>>,
    /// Indices (ProgramLayout.samplers) of float cube map samplers filtered without seamless filtering
    /// (TEXTURE_CUBE_MAP_SEAMLESS disabled): each also binds a 2D array view of its faces (see nsCubeHelpers).
    pub ns_cube: Option<Vec<i64>>,
    /// Indices of float 1D / 2D samplers bound to compatibility textures with stored border texels while a wrap
    /// mode reaches them (GL_CLAMP / CLAMP_TO_BORDER): each also binds the border store (see borderTexelHelpers).
    pub border_texels: Option<Vec<i64>>,
    /// Indices of 2D (array) shadow samplers whose sampler state has a nonzero GL_TEXTURE_LOD_BIAS: only their implicit-LOD
    /// lookups keep the comparison by hand (`_wsb_<tex>` true); the others compile without it (see `shadow_lookup`).
    pub shadow_bias: Option<Vec<i64>>,
    /// Framebuffer fetch: the snapshots of the framebuffer the fragment shader reads (see fb-fetch.ts), by draw buffer
    /// (color: the attachment's kind and sample count) and of the depth / stencil buffer (sample count); bound as
    /// 'fbfetch' (index: draw buffer, 8 depth, 9 stencil).
    pub fb_fetch: Option<FbFetchOptions>,
    pub early_tests: Option<EarlyTests>,
    /// The fragment stage writes one to this color location, in place of what the shader writes there.
    pub fragment_mark: Option<i64>,
    /// Storage formats of format-less images (by program image index), from the bound image units.
    pub image_formats: Option<BTreeMap<i64, String>>,
    /// Buffer-backed images (by image index): texel layout of the bound storage when it is not the declared format
    /// (another format of the same texel size, or a fallback storage format).
    pub image_codecs: Option<BTreeMap<i64, String>>,
    /// Buffer-backed images larger than one storage buffer binding, by image index: `(n, words, pitch)`, the words in `n` buffers of `words`
    /// words each (one: a single buffer), rows of `pitch` bytes (packed, not the 256-byte multiple of the image state).
    pub image_chunks: Option<BTreeMap<i64, (u32, u32, u32)>>,
    /// Buffer-backed images sharing another's buffer binding (same texture region): image index -> the first one.
    pub image_buf_aliases: Option<BTreeMap<i64, i64>>,
    /// Buffer-backed images that share buffers, where their own would pass the device's limit: per image, the pool (0 read-write words,
    /// 1 read-write signed words, 2 read-only words) and its first word in it.
    pub image_pool: Option<BTreeMap<i64, (u8, u64)>>,
    /// Storage blocks of a compute stage past what the device's storage buffers hold: they are members of one binding, sized for the ranges bound
    /// now. Per block, the bytes of its range and where in the binding it starts.
    pub block_pool: Option<BTreeMap<i64, (u64, u64)>>,
    /// What the device's compute stage holds, for a shader that asks more than it has but less than OpenGL's minimums: the sizes of a workgroup, its
    /// invocations and its workgroup storage (see [`virtual_workgroup`]).
    pub compute_limits: Option<([i64; 3], i64, i64)>,
    /// The cube samplers of `ns_cube` filtered by hand that filter across the edges of the faces.
    pub ns_cube_seamless: Option<Vec<i64>>,
    /// Samplers of textures held in pieces (`large_sampler.rs`).
    pub large_samplers: Option<Vec<LargeSampler>>,
    /// WebGPU uniform buffers per shader stage (device limit): uniform blocks beyond the slots left by the
    /// module's internal uniform buffers become read-only storage buffers with the same (std140) layout.
    pub max_uniform_buffers: Option<i64>,
    /// WebGPU maxUniformBufferBindingSize: a larger default uniform block (GL_MAX_*_UNIFORM_COMPONENTS counts std140
    /// array elements of 16 bytes) is bound as a read-only storage buffer with the same layout.
    pub max_uniform_binding_size: Option<i64>,
    /// Compatibility: glShadeModel(GL_FLAT) makes the legacy color varyings (gl_FrontColor, ...) flat.
    pub flat_legacy_colors: bool,
    /// Compatibility: alpha test function (glAlphaFunc with GL_ALPHA_TEST enabled); reference in header d.w.
    pub alpha_test: Option<i64>,
    /// Compatibility alpha test against a fixed-point draw buffer 0 (or none: 8 bits; GL 4.6 compatibility 17.3.2): the
    /// alpha bits and whether the buffer is signed normalized. The fragment alpha and the reference (header d.w,
    /// clamped to [0, 1]) are both converted to that fixed-point representation and compared as integers. `None`: a
    /// floating-point buffer 0, compared as floats (the alpha unclamped unless fragment color clamping applies).
    pub alpha_test_fixed: Option<(u32, bool)>,
    /// Compatibility: gl_TexCoord[i] inputs replaced by the point sprite coordinate (bit i).
    pub coord_replace: Option<i64>,
    /// Compatibility: GL_CLAMP_FRAGMENT_COLOR clamps floating-point color outputs to [0, 1].
    pub clamp_fragment_color: bool,
    /// Compatibility GL_POLYGON_STIPPLE: 32 row masks (bit x of row y draws window pixels (x, y) mod 32).
    pub polygon_stipple: Option<Vec<i64>>,
    /// Compatibility GL_LINE_STIPPLE (reads extras.lineCoord).
    pub line_stipple: Option<LineStipple>,
    /// GL_LINE_SMOOTH / GL_POINT_SMOOTH / GL_POLYGON_SMOOTH (single-sampled targets): the alpha is multiplied by
    /// the exact area of the pixel square covered by the primitive's region (extras.lineCoord / polygonSmooth; points:
    /// clamp(radius - distance, 0, 1) of the pixel center, extras.pointSmooth); fragments without coverage are discarded.
    pub line_smooth: bool,
    pub point_smooth: bool,
    /// Compatibility profile multisample points without point sprites (GL 4.6 compatibility 14.4.3): discs of the
    /// point's diameter; only the samples inside are covered (extras.pointSmooth). Value: the sample count.
    pub point_disc: Option<i64>,
    pub polygon_smooth: bool,
    /// INTEL_conservative_rasterization: triangles drawn enlarged (like polygonSmooth); fragments whose pixel square
    /// the original triangle does not touch are discarded, the others fully covered; with layout(inner_coverage),
    /// gl_SampleMaskIn is empty unless the pixel square is fully covered.
    pub conservative: bool,
    /// AMD_depth_clamp_separate with one side clamped (the draw is unclipped in depth): fragments beyond the other plane
    /// ('near' / 'far', in window depth against the depth range) are discarded, as clipping would.
    pub depth_clip: Option<DepthClip>,
    /// GL_DEPTH_CLAMP emulated (the device lacks depth-clip-control): the vertex stage compressed the depth (header flag
    /// `HDR_FLAG_DEPTH_CLAMP_EMU`); the fragment stage restores it, clamps it to the depth range and writes it as
    /// `frag_depth`.
    pub depth_clamp: Option<DepthClampEmu>,
    /// Polygon offset applied by the fragment stage (see [`PolygonOffsetEmu`]; with `depth_clamp` after the restore, the
    /// sum clamped to the depth range). The window depth the stage sees (gl_FragCoord.z, the emulated early tests) is the offset one.
    pub polygon_offset: Option<PolygonOffsetEmu>,
    /// EXT_window_rectangles: fragments inside (exclusive) / outside (inclusive) the rectangles are discarded.
    pub window_rects: Option<WindowRects>,
}

// ---------------------------------------------------------------------------
// Geometry shader emulation records (geometry.ts; declared here because ModuleOptions refers to them)

/// `GsRecordLayout.leaves` element.
#[derive(Clone, Debug)]
pub struct GsRecordLeaf {
    pub name: String,
    pub leaf: i64,
    pub acc: String,
    pub ty: GType,
    pub word: i64,
}

#[derive(Clone, Debug)]
pub struct GsRecordLayout {
    /// Words per output vertex record.
    pub stride: i64,
    /// Output leaves: word offset in the record.
    pub leaves: Vec<GsRecordLeaf>,
    /// Word offset of the primitive id.
    pub prim_word: i64,
    /// Word offset of gl_PrimitiveShadingRateEXT (-1: the records carry none).
    pub rate_word: i64,
    /// Word offsets of gl_Layer and gl_ViewportIndex.
    pub layer_word: i64,
    pub viewport_word: i64,
    /// First word of gl_ClipDistance[0..7] / gl_CullDistance[0..7] (-1 when not written).
    pub clip_word: i64,
    pub cull_word: i64,
    /// Word offset of gl_PointSize (-1 when not written).
    pub psize_word: i64,
}

/// `VertexCacheLayout.items` element.
#[derive(Clone, Debug)]
pub struct VertexCacheItem {
    pub name: String,
    pub acc: String,
    pub ty: GType,
    pub word: i64,
}

/// Vertex cache record (vertex shader outputs consumed by the geometry shader).
#[derive(Clone, Debug)]
pub struct VertexCacheLayout {
    pub stride: i64,
    /// gl_Position at word 0, gl_PointSize at 4, then gl_ClipDistance[0..7] / gl_CullDistance[0..7] (when written), outputs.
    pub items: Vec<VertexCacheItem>,
}

/// `GsOptions.drawMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GsDrawMode {
    Points, Lines, LineStrip, LineLoop, LinesAdjacency, LineStripAdjacency, Triangles, TriangleStrip, TriangleFan,
    TrianglesAdjacency, TriangleStripAdjacency,
}

impl GsDrawMode {
    pub fn as_str(self) -> &'static str {
        use GsDrawMode::*;
        match self {
            Points => "points", Lines => "lines", LineStrip => "line_strip", LineLoop => "line_loop",
            LinesAdjacency => "lines_adjacency", LineStripAdjacency => "line_strip_adjacency", Triangles => "triangles",
            TriangleStrip => "triangle_strip", TriangleFan => "triangle_fan", TrianglesAdjacency => "triangles_adjacency",
            TriangleStripAdjacency => "triangle_strip_adjacency",
        }
    }
    pub fn parse(s: &str) -> Option<GsDrawMode> {
        use GsDrawMode::*;
        Some(match s {
            "points" => Points, "lines" => Lines, "line_strip" => LineStrip, "line_loop" => LineLoop,
            "lines_adjacency" => LinesAdjacency, "line_strip_adjacency" => LineStripAdjacency, "triangles" => Triangles,
            "triangle_strip" => TriangleStrip, "triangle_fan" => TriangleFan, "triangles_adjacency" => TrianglesAdjacency,
            "triangle_strip_adjacency" => TriangleStripAdjacency,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct GsOptions {
    /// Draw primitive mode (sequence -> input vertices mapping).
    pub draw_mode: GsDrawMode,
    pub cache: VertexCacheLayout,
    pub record: GsRecordLayout,
    /// Output index count per GS invocation.
    pub indices_per_invocation: i64,
    /// Cache word holding a validity flag (tessellation output with slack slots): primitives whose first vertex has 0 are skipped.
    pub valid_word: Option<i64>,
    /// Vertex streams recorded (1-4): the point lists of streams 1..3 start at index buffer words
    /// _WGsParams.p0..p2 (max_vertices entries per invocation, unused entries set to the dead slot).
    pub streams: Option<i64>,
    /// GL_FIRST_VERTEX_CONVENTION: the emitted primitives keep their oldest vertex first in the index list (WebGPU's
    /// flat interpolation reads the first), and odd triangles of strips with adjacency take their provoking vertex as
    /// input vertex 0 (piglit gl-3.2-adj-prims pv-first).
    pub provoking_first: bool,
    /// The vertices 1 and 2 of the triangles the draw feeds are swapped (a tessellated draw whose upper left domain origin
    /// reverses the winding the tessellator generates).
    pub reverse_winding: bool,
}

/// A workgroup larger than the device's, run as several: the size of the workgroups the device runs, and how many of them make one, per dimension.
pub fn virtual_workgroup(size: [i64; 3], dims: [i64; 3], invocations: i64) -> Option<([i64; 3], [i64; 3])> {
    if size.iter().zip(dims).all(|(&s, d)| s <= d) && size.iter().product::<i64>() <= invocations {
        return None;
    }
    // (Sizes that divide the shader's: its workgroup is whole numbers of the device's, and no invocation is left over.)
    let divisor = |s: i64, most: i64| (1..=s.max(1)).rev().find(|d| s % d == 0 && *d <= most).unwrap_or(1);
    let mut real = [divisor(size[0], dims[0]), divisor(size[1], dims[1]), divisor(size[2], dims[2])];
    while real.iter().product::<i64>() > invocations {
        let most = (0..3).max_by_key(|&i| real[i]).unwrap_or(0);
        real[most] = divisor(real[most], real[most] - 1);
    }
    let many = [size[0] / real[0], size[1] / real[1], size[2] / real[2]];
    Some((real, many))
}
