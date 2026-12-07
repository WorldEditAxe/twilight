//! Translation results and options of one GLSL / SPIR-V shader stage. Ports `src/glsl/translator/stage-types.ts`.
//!
//! Records the translator keeps mutating after storing them in a list or map (`InterfaceVar`, `BlockResource`,
//! `ImageResource`, `AtomicCounterResource`, `DefaultUniformDecl`, `SubroutineUniformDecl`) are shared as
//! `Rc<RefCell<..>>` (`*Ref` aliases); keep `borrow_mut()` scopes short.
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};

use crate::layout::LayoutEmitter;
use crate::preprocessor::IncludeResolved;
use crate::types::{BlockLayout, GType, ImageType, SamplerType};

/// Declares a string-literal union as an enum with the TS spelling (`as_str` / `parse`).
macro_rules! str_enum {
    ($(#[$m:meta])* $name:ident { $($var:ident = $s:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name { $($var),+ }
        impl $name {
            /// The TS spelling.
            pub fn as_str(self) -> &'static str {
                match self { $($name::$var => $s),+ }
            }
            pub fn parse(s: &str) -> Option<$name> {
                match s { $($s => Some($name::$var),)+ _ => None }
            }
        }
    };
}

str_enum!(
    /// TS `ShaderStage`.
    ShaderStage {
        Vertex = "vertex", Fragment = "fragment", Compute = "compute", Geometry = "geometry",
        TessControl = "tess_control", TessEvaluation = "tess_evaluation",
    }
);
str_enum!(
    /// `InterfaceVar.interpolation`.
    InterpolationKind { Perspective = "perspective", Linear = "linear", Flat = "flat" }
);
str_enum!(TessDomain { Triangles = "triangles", Quads = "quads", Isolines = "isolines" });
str_enum!(TessSpacing { Equal = "equal", FractionalEven = "fractional_even", FractionalOdd = "fractional_odd" });
str_enum!(TessOrder { Ccw = "ccw", Cw = "cw" });
str_enum!(GsInput {
    Points = "points", Lines = "lines", LinesAdjacency = "lines_adjacency", Triangles = "triangles",
    TrianglesAdjacency = "triangles_adjacency",
});
str_enum!(GsOutput { Points = "points", LineStrip = "line_strip", TriangleStrip = "triangle_strip" });
str_enum!(
    /// `ImageResource.access`.
    ImageAccessKind { Read = "read", Write = "write", ReadWrite = "read_write" }
);
str_enum!(
    /// `BlockResource.kind`.
    BlockKind { Ubo = "ubo", Ssbo = "ssbo" }
);

/// KHR_blend_equation_advanced layout qualifiers -> bits of the advanced equations they allow (bit i: BLEND_ADVANCED_EQUATIONS[i]).
pub static BLEND_SUPPORT_BITS: &[(&str, i64)] = &[
    ("blend_support_multiply", 1 << 0), ("blend_support_screen", 1 << 1), ("blend_support_overlay", 1 << 2),
    ("blend_support_darken", 1 << 3), ("blend_support_lighten", 1 << 4), ("blend_support_colordodge", 1 << 5),
    ("blend_support_colorburn", 1 << 6), ("blend_support_hardlight", 1 << 7), ("blend_support_softlight", 1 << 8),
    ("blend_support_difference", 1 << 9), ("blend_support_exclusion", 1 << 10), ("blend_support_hsl_hue", 1 << 11),
    ("blend_support_hsl_saturation", 1 << 12), ("blend_support_hsl_color", 1 << 13), ("blend_support_hsl_luminosity", 1 << 14),
    ("blend_support_all_equations", 0x7fff),
];

/// `BLEND_SUPPORT_BITS[name]`.
pub fn blend_support_bit(name: &str) -> Option<i64> {
    BLEND_SUPPORT_BITS.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

/// Array size used for unsized tessellation inputs (gl_MaxPatchVertices).
pub const MAX_PATCH_VERTICES: i64 = 32;

/// An interface variable (stage input / output). Shared and mutated (`written`, `referenced`, `accessor`, ...).
#[derive(Clone, Debug)]
pub struct InterfaceVar {
    /// GLSL name used for interface matching ("Block.member" for block members).
    pub name: String,
    pub ty: GType,
    pub location: Option<i64>,
    /// WGSL expression of the private variable holding the value.
    pub accessor: String,
    pub interpolation: InterpolationKind,
    /// 'centroid' | 'sample'.
    pub sampling: Option<String>,
    /// Fragment output index (dual-source blending).
    pub index: Option<i64>,
    /// Geometry shader input: one value per input vertex; `accessor` contains `$k` for the vertex index.
    pub per_vertex: bool,
    /// Tessellation per-patch variable (`patch in` / `patch out`).
    pub patch: bool,
    /// Geometry shader output: vertex stream (layout(stream = N)).
    pub stream: Option<i64>,
    /// Referenced by the shader code (an active input).
    pub referenced: bool,
    /// Fragment output declared `inout` (EXT_shader_framebuffer_fetch): starts with the framebuffer's value.
    pub fetch: bool,
    /// Member of a block without an instance name (the API names it by its member name alone).
    pub anonymous_block: bool,
    /// Output statically written by the shader code.
    pub written: bool,
    /// Internal interface variable (the fragment stage's primitive shading rate): not a program resource.
    pub hidden: bool,
    /// Compatibility built-in attribute (gl_Vertex, gl_Normal, ...): conventional array slot it reads (FF_ATTRIB).
    pub builtin_slot: Option<i64>,
    /// Compatibility legacy varying (gl_FrontColor, gl_TexCoord[i], ...): matched by name; a fragment input
    /// without a producer reads zero instead of failing the link.
    pub legacy: bool,
    /// Legacy color varying: flat shaded with glShadeModel(GL_FLAT) unless `interpolation_explicit`.
    pub legacy_color: bool,
    /// The interpolation was given by a qualifier (not the default).
    pub interpolation_explicit: bool,
    /// Legacy color varyings: interpolation qualifier of the (re)declaration ('default' when none).
    pub legacy_qualifier: Option<String>,
    /// layout(component = N) (ARB_enhanced_layouts): first component of each location.
    pub component: Option<i64>,
    /// Per-vertex variables: number of vertices of the private array.
    pub vertex_count: Option<i64>,
    /// Declared interpolation and auxiliary storage qualifiers, when not the default `smooth`.
    pub aux_qual: Option<String>,
    /// ESSL precision (separate programs' interfaces match in it).
    pub precision: Option<String>,
    /// Declared invariant (in the declaration or by an `invariant name;` statement).
    pub invariant: bool,
    /// Location group (see groupLocations): its members as "location offset:component:type".
    pub group_members: Option<Vec<String>>,
    /// Centroid / sample-qualified fragment input used by interpolateAt*: private variable (same type) the fragment
    /// entry fills with the value at the pixel center, from which interpolateAt* extrapolates.
    pub center_shadow: Option<String>,
}

pub type InterfaceVarRef = Rc<RefCell<InterfaceVar>>;

impl InterfaceVar {
    /// The required fields; every optional one absent / false.
    pub fn new(name: impl Into<String>, ty: GType, location: Option<i64>, accessor: impl Into<String>, interpolation: InterpolationKind) -> InterfaceVar {
        InterfaceVar {
            name: name.into(), ty, location, accessor: accessor.into(), interpolation, sampling: None, index: None,
            per_vertex: false, patch: false, stream: None, referenced: false, fetch: false, anonymous_block: false,
            written: false, hidden: false, builtin_slot: None, legacy: false, legacy_color: false,
            interpolation_explicit: false, legacy_qualifier: None, component: None, vertex_count: None, aux_qual: None,
            precision: None, invariant: false, group_members: None, center_shadow: None,
        }
    }
    pub fn into_ref(self) -> InterfaceVarRef {
        Rc::new(RefCell::new(self))
    }
}

/// `TessInfo.constLevels`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConstLevels {
    pub outer: Vec<Option<f64>>,
    pub inner: Vec<Option<f64>>,
    pub dynamic: bool,
    /// Levels assigned a scalar default-block uniform (by GL name): read from the program's uniforms at draw time.
    pub outer_u: Option<Vec<Option<String>>>,
    pub inner_u: Option<Vec<Option<String>>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TessInfo {
    /// TCS: output patch size.
    pub out_vertices: i64,
    /// TES: domain and spacing.
    pub domain: TessDomain,
    pub spacing: TessSpacing,
    pub order: TessOrder,
    pub point_mode: bool,
    /// TES: the primitive mode was declared (required for linking).
    pub domain_declared: bool,
    /// TCS: tessellation levels when every write assigns a constant to a constant index.
    pub const_levels: Option<ConstLevels>,
}

impl Default for TessInfo {
    /// The translator's initial value: `{ outVertices: 0, domain: 'triangles', spacing: 'equal', order: 'ccw', pointMode: false }`.
    fn default() -> TessInfo {
        TessInfo {
            out_vertices: 0, domain: TessDomain::Triangles, spacing: TessSpacing::Equal, order: TessOrder::Ccw,
            point_mode: false, domain_declared: false, const_levels: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GeometryInfo {
    pub input: GsInput,
    pub verts: i64,
    pub output: GsOutput,
    pub max_vertices: i64,
    /// layout(max_vertices) was declared (it may be 0).
    pub max_vertices_declared: bool,
    pub invocations: i64,
    /// Output primitive / input primitive declared (both are required to link).
    pub output_declared: bool,
    pub input_declared: bool,
    /// Number of vertex streams the shader emits to (1 + the highest stream of EmitStreamVertex).
    pub streams: Option<i64>,
}

impl Default for GeometryInfo {
    /// The translator's initial value: `{ input: 'triangles', verts: 3, output: 'triangle_strip', maxVertices: 0, invocations: 1 }`.
    fn default() -> GeometryInfo {
        GeometryInfo {
            input: GsInput::Triangles, verts: 3, output: GsOutput::TriangleStrip, max_vertices: 0,
            max_vertices_declared: false, invocations: 1, output_declared: false, input_declared: false, streams: None,
        }
    }
}

/// `VK_EXT_mesh_shader`: the stage of a mesh pipeline a SPIR-V entry point is. WebGPU has neither; both are translated as
/// compute shaders (see [`MeshInfo`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshStage {
    Task,
    #[default]
    Mesh,
}

/// The primitives a mesh shader outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshPrimitive {
    Points,
    Lines,
    #[default]
    Triangles,
}

impl MeshPrimitive {
    /// Vertices of a primitive.
    pub fn vertices(self) -> i64 {
        match self {
            MeshPrimitive::Points => 1,
            MeshPrimitive::Lines => 2,
            MeshPrimitive::Triangles => 3,
        }
    }
}

/// A member of `_WMOut`, the struct of the outputs one mesh workgroup writes: the stage declares no storage of its own for them
/// (a workgroup's outputs are far larger than its shared memory), the pass that runs it binds the buffer `_wmo` of these.
#[derive(Clone, Debug)]
pub struct MeshMember {
    pub name: String,
    /// The WGSL type of the member (a type a buffer can hold: a boolean is a word).
    pub wgsl: String,
    /// The size and alignment in bytes of that type.
    pub bytes: i64,
    pub align: i64,
}

/// A built-in a mesh shader outputs. `acc` reads it: `$k` stands for the index of the vertex (or primitive, if `per_primitive`).
#[derive(Clone, Debug)]
pub struct MeshBuiltinOut {
    /// The SPIR-V `BuiltIn` value.
    pub builtin: u32,
    pub per_primitive: bool,
    pub acc: String,
    /// Elements of the array a clip or cull distance is (the shader's declared length).
    pub len: i64,
}

/// A mesh shader's declarations and the interface of the stage with the passes that run it. The stage is a compute shader
/// whose `main_fn` the entry the embedder makes calls for each invocation of a workgroup (a task shader's too). The module
/// refers to these names the embedder declares: `_wm_g` (the number of the workgroup in the batch the pass runs: the outputs are
/// `_wmo[_wm_g]`), `_wt_t` (the task workgroup that launched this one, whose payload is `_wt_pay[_wt_t]`).
#[derive(Clone, Debug, Default)]
pub struct MeshInfo {
    pub stage: MeshStage,
    pub max_vertices: i64,
    pub max_primitives: i64,
    pub primitive: MeshPrimitive,
    /// The members of `_WMOut`, in the order of the struct, and its size in bytes.
    pub members: Vec<MeshMember>,
    pub out_bytes: i64,
    /// The built-ins written to the members (`gl_Position` and the like are fields of the vertices' blocks).
    pub builtins: Vec<MeshBuiltinOut>,
    /// The payload variable of the task shader (a workgroup variable: its name) or the mesh shader (read from `_wt_pay`), the
    /// WGSL type that holds it and its size in bytes.
    pub payload: Option<MeshPayload>,
    /// The module calls `OpEmitMeshTasksEXT` (a task shader) or stores `gl_TaskCountNV`: it stores the number of workgroups to `_wt_dim`.
    pub emits: bool,
    /// The module is a `SPV_NV_mesh_shader` one: a task shader launches `gl_TaskCountNV` workgroups in a row, a mesh shader says
    /// how many primitives it outputs (`gl_PrimitiveCountNV`, which stores to `_wm_cnt.y`) but not how many vertices (all of the
    /// declared maximum are), and its primitives' indices are one flat array of the corners (`gl_PrimitiveIndicesNV`).
    pub nv: bool,
}

/// The payload a task shader hands to the mesh workgroups it launches.
#[derive(Clone, Debug)]
pub struct MeshPayload {
    pub var: String,
    pub wgsl: String,
    /// The bytes between two payloads in the table (the size of the type, rounded to its alignment).
    pub bytes: i64,
    /// The function that copies the variable to an element of the table, for a type with atomic words (`None`: an assignment does).
    pub hand_over: Option<String>,
}

/// `DefaultUniformDecl.use`: `max` the highest constant index of an array used only with constant indices
/// (-1: wholly used; -2: the `ud.use ??= { max: -2 }` placeholder of an indexed array).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformUse {
    pub max: i64,
}

#[derive(Clone, Debug)]
pub struct DefaultUniformDecl {
    pub name: String,
    pub ty: GType,
    /// WGSL field name inside the default uniform struct.
    pub member: String,
    pub location: Option<i64>,
    pub binding: Option<i64>,
    /// Compatibility built-in state uniform (gl_ModelViewMatrix, ...): no location, filled by the context.
    pub builtin: bool,
    /// Built-in uniform used only by emulation code (e.g. gl_ClipPlane for user clip planes): not an active uniform.
    pub hidden: bool,
    /// ESSL precision (uniforms of the same name in different stages agree on it, ESSL 3.00 section 4.5.3).
    pub precision: Option<String>,
    /// Type of the stored value when it differs (emulated half floats: floats).
    pub storage_type: Option<GType>,
    /// Use by the shader code (plain, non-opaque uniforms): None when not referenced.
    pub use_: Option<UniformUse>,
    /// Initial value (TS cast property `init`, set by uniformVar: constant initializer, or the unit of a bound bindless handle).
    pub init: Option<crate::consteval::ConstVal>,
}

pub type DefaultUniformDeclRef = Rc<RefCell<DefaultUniformDecl>>;

#[derive(Clone, Debug)]
pub struct SamplerResource {
    /// Full GL uniform name of this sampler, e.g. "tex", "texs[2]", "material.diffuse".
    pub gl_name: String,
    pub ty: SamplerType,
    pub tex_var: String,
    pub smp_var: String,
    /// layout(binding = N) initial texture unit.
    pub binding: Option<i64>,
}

#[derive(Clone, Debug)]
pub struct ImageResource {
    pub gl_name: String,
    pub ty: ImageType,
    pub wgsl_var: String,
    /// GPUTextureFormat spelling (`rgba8unorm`, ...).
    pub format: String,
    pub access: ImageAccessKind,
    pub binding: Option<i64>,
    /// Texels kept in a storage buffer (image atomics, formats / accesses without storage textures, coherent images).
    pub buffered: bool,
    /// Multisample image (no WebGPU equivalent): only imageSize / imageSamples, answered from the image state record.
    pub size_only: bool,
    /// writeonly image declared without a format qualifier: stores use the format of the bound image unit.
    pub formatless: bool,
}

pub type ImageResourceRef = Rc<RefCell<ImageResource>>;

/// `BlockResource.members` element.
#[derive(Clone, Debug)]
pub struct BlockResMember {
    pub name: String,
    pub ty: GType,
    pub offset: i64,
    pub precision: Option<String>,
}

#[derive(Clone, Debug)]
pub struct BlockResource {
    pub kind: BlockKind,
    /// GL block name, "Name[i]" for arrays.
    pub block_name: String,
    /// Instance name as written in GLSL (for program interface queries), may be empty.
    pub instance_name: String,
    pub wgsl_var: String,
    pub struct_name: String,
    pub binding: Option<i64>,
    /// `Std140` or `Std430`.
    pub layout: BlockLayout,
    /// The declared layout qualifier (shared, packed, std140 or std430; explicit or the default one).
    pub layout_name: Option<String>,
    /// Block-level layout(row_major) (matching blocks agree on it in ESSL).
    pub row_major: bool,
    pub size: i64,
    pub members: Vec<BlockResMember>,
    pub readonly: bool,
    pub written: bool,
    /// GL_BUFFER_DATA_SIZE when it differs from `size` (SPIR-V explicit layouts: no trailing array / matrix padding).
    pub data_size: Option<i64>,
    /// Vulkan environment: the block is a plain word array (`array<u32>`, `array<vec4<u32>, N>` for a uniform block) the
    /// shader accesses through the accessors `<wgsl_var>_ld`, `_st`, `_and` and `_or` (explicit layouts WGSL cannot
    /// express: 8/16-bit members, scalar block layout).
    pub raw: bool,
}

pub type BlockResourceRef = Rc<RefCell<BlockResource>>;

/// `AtomicCounterResource.counters` element.
#[derive(Clone, Debug)]
pub struct AtomicCounterDecl {
    pub name: String,
    pub offset: i64,
    /// 0 for non-arrays.
    pub array_size: i64,
    /// Array dimensions (outermost first) of arrays of arrays of counters.
    pub dims: Option<Vec<i64>>,
}

#[derive(Clone, Debug)]
pub struct AtomicCounterResource {
    pub binding: i64,
    pub wgsl_var: String,
    /// Counters declared at this binding (GL reflection).
    pub counters: Option<Vec<AtomicCounterDecl>>,
    /// Bytes of the buffer the shader accesses (SPIR-V modules, which report no counter list).
    pub data_size: Option<i64>,
}

pub type AtomicCounterResourceRef = Rc<RefCell<AtomicCounterResource>>;

/// `TranslatedStage.fbFetch` (also the translator's `fb_fetch` field).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbFetch {
    pub coherent: bool,
    pub last_frag_data: bool,
    pub depth: bool,
    pub stencil: bool,
}

/// `TranslatedStage.fragCoordConvention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragCoordConvention {
    pub upper_left: bool,
    pub center_integer: bool,
}

/// An output captured by layout(xfb_offset): GL name, WGSL accessor and type, buffer, byte offset and vertex stream.
#[derive(Clone, Debug)]
pub struct XfbDecl {
    pub name: String,
    pub acc: String,
    pub ty: GType,
    pub buffer: i64,
    pub offset: i64,
    pub stream: i64,
}

/// `TranslatedStage.xfb`. `strides` is a JS `Record<number, number>`: integer keys iterate in ascending order.
#[derive(Clone, Debug, Default)]
pub struct XfbInfo {
    pub decls: Vec<XfbDecl>,
    pub strides: BTreeMap<i64, i64>,
}

/// `TranslatedStage.xfbDecl.items` element (SPIR-V).
#[derive(Clone, Debug)]
pub struct XfbItem {
    pub buffer: i64,
    pub offset: i64,
    pub acc: String,
    pub ty: GType,
    pub stream: Option<i64>,
}

/// `TranslatedStage.xfbDecl.varyings` element (SPIR-V).
#[derive(Clone, Debug)]
pub struct XfbVarying {
    pub name: String,
    pub size: i64,
    /// GL type enum (TS field `type`).
    pub gl_type: i64,
    pub buffer: i64,
    pub offset: i64,
}

/// SPIR-V (GL_ARB_gl_spirv): transform feedback declared by XfbBuffer / XfbStride / Offset decorations.
#[derive(Clone, Debug, Default)]
pub struct XfbDeclInfo {
    pub items: Vec<XfbItem>,
    pub strides: Vec<i64>,
    pub varyings: Vec<XfbVarying>,
}

/// `SubroutineInfo.functions` element.
#[derive(Clone, Debug)]
pub struct SubroutineFnInfo {
    pub name: String,
    pub index: i64,
    pub types: Vec<String>,
}

/// `SubroutineInfo.uniforms` element.
#[derive(Clone, Debug)]
pub struct SubroutineUniformInfo {
    pub name: String,
    pub ty: String,
    pub location: i64,
    pub size: i64,
    pub arrayed: bool,
    pub compatible: Vec<i64>,
    pub dims: Option<Vec<i64>>,
}

/// Subroutine reflection of one stage. Selections live in the `_w_sub` table of the default uniform block.
#[derive(Clone, Debug, Default)]
pub struct SubroutineInfo {
    /// Subroutine functions with their stage-local index.
    pub functions: Vec<SubroutineFnInfo>,
    /// Subroutine uniforms; `location` is the first of `size` consecutive locations.
    pub uniforms: Vec<SubroutineUniformInfo>,
    /// Number of subroutine uniform locations (GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS).
    pub num_locations: i64,
}

/// A subroutine uniform of the translation unit (shared: `VarSym.subroutine`, `Translator.sub_uniforms`).
#[derive(Clone, Debug)]
pub struct SubroutineUniformDecl {
    pub name: String,
    /// Subroutine type name.
    pub ty: String,
    pub size: i64,
    /// Array dimensions (outermost first).
    pub dims: Vec<i64>,
    pub arrayed: bool,
    pub location: Option<i64>,
    /// WGSL const holding the location (assigned once all uniforms are known).
    pub loc_const: String,
    /// Name of the dispatch helper, once a call needs it.
    pub dispatcher: Option<String>,
    pub line: i64,
}

pub type SubroutineUniformDeclRef = Rc<RefCell<SubroutineUniformDecl>>;

/// `TranslatedStage.ioReflect`: the declared inputs / outputs when variables were merged into location groups.
#[derive(Clone, Default)]
pub struct IoReflect {
    pub inputs: Vec<InterfaceVarRef>,
    pub outputs: Vec<InterfaceVarRef>,
}

/// The environment a SPIR-V module is written for: what its resources are addressed by and which sampling semantics
/// apply. `OpenGl` is GL_ARB_gl_spirv (bindings, combined image samplers, GL sampler state); `Vulkan` is the Vulkan
/// environment (descriptor sets, separate images and samplers, push constants, input attachments, samplers that are
/// objects of their own: the translated code samples natively).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpirvEnv {
    #[default]
    OpenGl,
    Vulkan,
}

/// What kind of descriptor a [`DescriptorEntry`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorKind {
    UniformBuffer,
    StorageBuffer,
    CombinedImageSampler,
    SampledImage,
    Sampler,
    StorageImage,
    InputAttachment,
    /// SPV_ARM_tensors: a tensor, whose memory is a raw block next to a record of its sizes and strides.
    Tensor,
}

/// From this many elements on an array of sampled images or samplers is read by hand whatever the pipeline binds (`spirv::frontend::bindless`):
/// a handle for each of its elements would be too many.
pub const BINDLESS_ALWAYS_FROM: i64 = 4096;

/// One descriptor (one array element) a SPIR-V module in the Vulkan environment statically uses.
#[derive(Clone, Debug)]
pub struct DescriptorEntry {
    pub set: u32,
    pub binding: u32,
    /// Index in the descriptor array (0 for a single descriptor).
    pub element: u32,
    /// Length of the descriptor array (1 for a single descriptor).
    pub count: u32,
    pub kind: DescriptorKind,
    /// The WGSL variable: a buffer block's variable, a (combined or separate) image's texture variable, a storage
    /// image's variable, or a sampler's variable.
    pub var: String,
    /// The sampler variable of a combined image sampler.
    pub sampler_var: Option<String>,
    /// The sampled image's type (combined image samplers, sampled images, input attachments).
    pub sampler_type: Option<SamplerType>,
    /// A sampler used for depth comparison.
    pub comparison: bool,
    /// Input attachments: the `InputAttachmentIndex`.
    pub input_attachment_index: Option<u32>,
}

/// The push constant block of a Vulkan-environment stage.
#[derive(Clone, Debug)]
pub struct PushBlock {
    /// The WGSL variable the code reads it through.
    pub var: String,
    /// Its WGSL struct.
    pub struct_name: String,
    /// Bytes up to the end of the last member.
    pub size: i64,
    /// A raw word array (`struct_name` is empty): the shader reads it through `<var>_ld(word)`.
    pub raw: bool,
    /// The bank (`VK_NV_push_constant_bank`) the block is in: 0 for the push constants of a pipeline layout without banks.
    pub bank: u32,
    /// The byte of the bank the block starts at (`MemberOffsetNV` of the variable), `size` included. A block that does not start at
    /// the bank's first byte is raw.
    pub offset: i64,
}

/// The attachment a tile image read (`VK_EXT_shader_tile_image`) reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TileTarget {
    /// The color attachment at the fragment output location.
    Color(u32),
    Depth,
    Stencil,
}

/// An attachment a fragment shader reads at its own pixel (`OpColorAttachmentReadEXT` and its depth and stencil forms): the
/// embedder gives the texture `var` (a `texture_2d_array` with a layer for each sample) a copy of the attachment taken before the
/// draw.
#[derive(Clone, Debug)]
pub struct TileRead {
    pub target: TileTarget,
    pub var: String,
    /// The type of the texels of the attachment as the shader reads them.
    pub sampled: crate::types::SampledKind,
}

/// The WGSL variable of the copy of a tile image target.
pub fn tile_var(target: TileTarget) -> String {
    match target {
        TileTarget::Color(l) => format!("vk_tile_c{l}"),
        TileTarget::Depth => "vk_tile_d".to_string(),
        TileTarget::Stencil => "vk_tile_s".to_string(),
    }
}

/// How a SPIR-V module in the Vulkan environment addresses its resources (descriptor set and binding). The translator
/// names the WGSL variables; the embedder's linker places them.
#[derive(Clone, Debug, Default)]
pub struct DescriptorTable {
    pub entries: Vec<DescriptorEntry>,
    /// The attachments the shader reads as tile images (they are not descriptors).
    pub tile_reads: Vec<TileRead>,
    /// The tile reads of these attachments are not coherent: bit 0 color, 1 depth, 2 stencil.
    pub tile_non_coherent: u8,
    /// The (texture variable, sampler variable) pairs of separate images and samplers the code samples together.
    pub sampler_pairs: Vec<(String, String)>,
    pub push_constants: Option<PushBlock>,
    /// The push constant blocks of the banks after the first (`push_constants` is the block of bank 0).
    pub push_banks: Vec<PushBlock>,
    /// The bindings (`NATIVE_RESOURCE_BINDING` or `NATIVE_SAMPLER_BINDING` plus a byte offset) of the run-time sized arrays of images
    /// and samplers the module reaches through the descriptor heaps by itself: as long as `TranslateFeatures::heap_lengths` says,
    /// else a window of their first elements.
    pub open_heap: Vec<u32>,
    /// The module reads images by hand (`spirv::frontend::bindless`).
    pub bindless: bool,
    /// ... and storage images and texel buffers, through the arena.
    pub bindless_storage: bool,
    /// The samplers bound for other lookups that those images are looked up with.
    pub bindless_samplers: Vec<(u32, u32)>,
}

/// Translation result of one stage. Clone: the shared records (`Rc`s) stay shared, as with a JS object spread.
#[derive(Clone)]
pub struct TranslatedStage {
    /// Errors reported when the program links rather than when the shader compiles (GLSL permits either): atomic
    /// counters beyond the stage's counter buffer size, a per-stage resource limit drivers check in the linker.
    pub link_errors: Option<Vec<String>>,
    pub stage: ShaderStage,
    pub version: i32,
    /// Struct definitions, globals, helpers and functions. Resource declarations and the entry point are added at link time.
    pub body: String,
    /// Interior mutability: the linker adds block struct definitions while building a module from a shared stage.
    pub layout_emitter: RefCell<LayoutEmitter>,
    pub inputs: Vec<InterfaceVarRef>,
    pub outputs: Vec<InterfaceVarRef>,
    pub builtin_inputs: IndexSet<String>,
    pub builtin_outputs: IndexSet<String>,
    /// Vertex stages: the `flat` outputs whose value is the same for every vertex of a draw instance (see
    /// [`super::uniform_values`]), for which the provoking vertex does not matter.
    pub instance_uniform_outputs: IndexSet<String>,
    /// The sampling (`centroid` or `sample`) a SPIR-V shader decorated a built-in input with (the barycentric
    /// coordinates, which GLSL cannot qualify).
    pub builtin_sampling: Vec<(String, &'static str)>,
    /// NV_viewport_array2: gl_Layer is relative to the viewport index (layout(viewport_relative)).
    pub viewport_relative_layer: bool,
    pub default_uniforms: Vec<DefaultUniformDeclRef>,
    /// DefaultUniformDecl.use is tracked (GLSL stages; not SPIR-V).
    pub uniform_use: bool,
    pub samplers: Vec<SamplerResource>,
    pub images: Vec<ImageResourceRef>,
    pub blocks: Vec<BlockResourceRef>,
    pub atomic_counters: Vec<AtomicCounterResourceRef>,
    pub workgroup_size: [i64; 3],
    /// The bytes of the part of a workgroup in the buffer of `TranslateFeatures::shared_in_buffer`.
    pub shared_bytes: u32,
    /// The bytes of the workgroup variables, wherever they are.
    pub workgroup_bytes: u32,
    /// GL_NV_compute_shader_derivatives / SPV_KHR_compute_shader_derivatives: how the invocations of a compute shader group into
    /// quads (2x2 in local x / y, or 4 consecutive local indices).
    pub derivative_group: Option<super::base_types::DerivativeGroup>,
    pub enables: IndexSet<String>,
    pub early_fragment_tests: bool,
    /// ARB_post_depth_coverage: layout(post_depth_coverage) in; (implies early fragment tests).
    pub post_depth_coverage: bool,
    /// ARB_fragment_shader_interlock (NV_fragment_shader_interlock, INTEL_fragment_shader_ordering): the shader has a
    /// critical section; the draw serializes overlapping fragments.
    pub interlock: bool,
    /// INTEL_conservative_rasterization: layout(inner_coverage) in;
    pub inner_coverage: bool,
    /// Framebuffer fetch (EXT_shader_framebuffer_fetch(_non_coherent), ARM_shader_framebuffer_fetch_depth_stencil).
    pub fb_fetch: Option<FbFetch>,
    /// GL_ARB_compute_variable_group_size: the work group size is given by each dispatch.
    pub variable_group_size: bool,
    /// OVR_multiview: layout(num_views = N) in; of a vertex shader.
    pub num_views: Option<i64>,
    /// KHR_blend_equation_advanced: bit set of `BLEND_SUPPORT_BITS` (None: no layout(blend_support_*) declared).
    pub blend_support: Option<i64>,
    /// Name of the WGSL function implementing GLSL main().
    pub main_fn: String,
    /// Builtins passed as arguments to main (compute uniform builtins).
    pub main_args: Vec<String>,
    /// Whether the default uniform block (including the draw-info header) is referenced.
    pub uses_default_block: bool,
    /// Translated from a SPIR-V module (GL_ARB_gl_spirv): names are debug information, not matched at link time.
    pub spirv: bool,
    /// Resources the stage statically uses (GL REFERENCED_BY_*): `uniform:<name>`, `block:<block name>`, `ac:<binding>`.
    pub used_resources: Option<IndexSet<String>>,
    /// The use keys of the symbols code reachable from `main` names (`uniform:<name>`; `used_resources` counts every function).
    /// `None` when the stage cannot tell.
    pub reachable_uses: Option<IndexSet<String>>,
    /// Memory barriers order the atomic words of coherent buffer members (LayoutEmitter.fence, memoryFenceDecls).
    pub coherent_fence: bool,
    pub warnings: Vec<String>,
    /// User functions that are called but only declared (a link error: one shader object per stage).
    pub undefined_functions: Option<Vec<String>>,
    /// Whether gl_FragDepth is written in a fragment shader.
    pub writes_frag_depth: bool,
    /// Fragment shaders: gl_FragCoord conventions (layout(origin_upper_left) / layout(pixel_center_integer)).
    pub frag_coord_convention: Option<FragCoordConvention>,
    /// Compute shaders: whether a local size layout was declared (a link error otherwise).
    pub workgroup_size_declared: bool,
    pub geometry: Option<GeometryInfo>,
    pub tess: Option<TessInfo>,
    /// A task or mesh shader (translated as a compute shader).
    pub mesh: Option<MeshInfo>,
    /// Shader subroutines (ARB_shader_subroutine) of this stage, if any are declared.
    pub subroutines: Option<SubroutineInfo>,
    /// Members of explicitly redeclared gl_PerVertex blocks (sorted), by direction.
    pub per_vertex_in: Option<Vec<String>>,
    pub per_vertex_out: Option<Vec<String>>,
    /// The shader code accesses gl_ClipVertex / gl_ClipDistance (a shader may not write both: GLSL 1.30 section 7.1).
    pub uses_clip_vertex: bool,
    pub uses_clip_distance: bool,
    /// Layout qualifiers of a redeclared gl_FragCoord (ARB_fragment_coord_conventions).
    pub frag_coord_layout: Option<Vec<String>>,
    /// Sizes of the gl_ClipDistance / gl_CullDistance outputs: redeclared, else implied by the highest index used.
    pub distance_sizes: Option<IndexMap<String, i64>>,
    /// OpenGL ES Shading Language version (100 or 300) for an ESSL source, 0 for desktop GLSL.
    pub es_version: i32,
    /// Compiled for a native OpenGL ES context (TranslateOptions.esOnly), not the WebGL layer.
    pub es_only: bool,
    /// Texture variables read by ARB_sparse_texture2 lookups (bound with a page residency record).
    pub sparse_tex: Option<IndexSet<String>>,
    /// ARB_geometry_shader4 geometry shader (its primitives and vertex count are program parameters).
    pub geometry4: bool,
    /// Fragment shader enabling GL_EXT_fragment_shading_rate (otherwise gl_FragCoord forces 1x1 shading).
    pub shading_rate_ext: bool,
    /// The declared inputs / outputs when variables sharing locations were merged into location groups.
    pub io_reflect: Option<IoReflect>,
    /// An explicit input / output location beyond the stage's limits (reported when linking).
    pub location_limit_error: Option<String>,
    /// In-shader transform feedback (ARB_enhanced_layouts): captured outputs and declared buffer strides.
    pub xfb: Option<XfbInfo>,
    /// SPIR-V transform feedback declarations.
    pub xfb_decl: Option<XfbDeclInfo>,
    /// Descriptor sets, bindings and push constants of a SPIR-V stage in the Vulkan environment.
    pub descriptors: Option<DescriptorTable>,
    /// Whether `body` mentions `_wcofs` (read per draw: found on first use; the body is final once translated).
    wcofs: std::cell::OnceCell<bool>,
    /// See [`TranslatedStage::draw_header_words`].
    header_words: std::cell::OnceCell<u8>,
    /// The words of the storage buffer `vk_kc` (see [`TranslateFeatures::const_pool`]): the items of the constant arrays too long
    /// for a WGSL value, each array's chunks one after the other.
    pub const_pool: Vec<u32>,
}

impl TranslatedStage {
    /// The body uses the window-coordinate offset (`_wcofs`).
    pub fn uses_wcofs(&self) -> bool {
        *self.wcofs.get_or_init(|| self.body.contains("_wcofs"))
    }

    /// The words of the per-draw header the stage reads that a draw's own parameters set: bit 0 the base vertex, bit 1
    /// the base instance, bit 2 the draw id (`gl_BaseVertex`, `gl_BaseInstance` / `gl_InstanceID`, `gl_DrawID`). Every
    /// bit for a stage other than the vertex stage (which this does not know).
    pub fn draw_header_words(&self) -> u8 {
        *self.header_words.get_or_init(|| {
            if self.stage != ShaderStage::Vertex {
                return 0b111;
            }
            let has = |n: &str| self.builtin_inputs.contains(n);
            u8::from(has("gl_BaseVertex")) | (u8::from(has("gl_BaseInstance") || has("gl_InstanceID")) << 1) | (u8::from(has("gl_DrawID")) << 2)
        })
    }

    /// A stage with every optional / flag field empty; the translator fills it in.
    pub fn new(stage: ShaderStage, version: i32, layout_emitter: LayoutEmitter) -> TranslatedStage {
        TranslatedStage {
            link_errors: None, stage, version, body: String::new(), layout_emitter: RefCell::new(layout_emitter), inputs: Vec::new(), outputs: Vec::new(),
            builtin_inputs: IndexSet::new(), builtin_outputs: IndexSet::new(), instance_uniform_outputs: IndexSet::new(), builtin_sampling: Vec::new(), viewport_relative_layer: false,
            default_uniforms: Vec::new(), uniform_use: false, samplers: Vec::new(), images: Vec::new(), blocks: Vec::new(),
            atomic_counters: Vec::new(), workgroup_size: [1, 1, 1], shared_bytes: 0, workgroup_bytes: 0, derivative_group: None, enables: IndexSet::new(), early_fragment_tests: false,
            post_depth_coverage: false, interlock: false, inner_coverage: false, fb_fetch: None, variable_group_size: false,
            num_views: None, blend_support: None, main_fn: String::new(), main_args: Vec::new(), uses_default_block: false,
            spirv: false, used_resources: None, reachable_uses: None, coherent_fence: false, warnings: Vec::new(), undefined_functions: None,
            writes_frag_depth: false, frag_coord_convention: None, workgroup_size_declared: false, geometry: None, tess: None, mesh: None,
            subroutines: None, per_vertex_in: None, per_vertex_out: None, uses_clip_vertex: false, uses_clip_distance: false,
            frag_coord_layout: None, distance_sizes: None, es_version: 0, es_only: false, sparse_tex: None, geometry4: false,
            shading_rate_ext: false, io_reflect: None, location_limit_error: None, xfb: None, xfb_decl: None, descriptors: None, wcofs: std::cell::OnceCell::new(), header_words: std::cell::OnceCell::new(), const_pool: Vec::new(),
        }
    }
}

/// GL_ARB_shading_language_include resolver: `(path, angled, from)` -> resolved string or an error message
/// (the preprocessor's `IncludeFn`, shared).
pub type IncludeResolver = Rc<dyn Fn(&str, bool, Option<&str>) -> Result<IncludeResolved, String>>;
/// A validation hook: returns an error message to reject the construct.
pub type OperatorHook = Rc<dyn Fn(&str, &[GType], i32) -> Option<String>>;
pub type BlockLayoutHook = Rc<dyn Fn(&str, &str, i32) -> Option<String>>;

/// Embedder validation hooks (e.g. a WebGL layer's restrictions on top of ESSL). A hook returns an error
/// message to reject the construct, or None to accept it.
#[derive(Clone, Default)]
pub struct GlslValidationHooks {
    /// `?:` (operands: second and third expressions) or `,` (all operands): `(op, operand types, es version)`.
    pub operator: Option<OperatorHook>,
    /// Uniform/buffer block with an explicit layout qualifier: `(layout, storage "uniform" | "buffer", es version)`.
    pub block_layout: Option<BlockLayoutHook>,
}

/// A few descriptor bindings `(set, binding)`: the uniform blocks a Vulkan stage binds as storage buffers (at most 16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BindingSet([Option<(u32, u32)>; 16]);

impl BindingSet {
    pub fn contains(&self, set: u32, binding: u32) -> bool {
        self.0.contains(&Some((set, binding)))
    }

    pub fn is_empty(&self) -> bool {
        self.0[0].is_none()
    }

    /// Adds a binding (a seventeenth is dropped).
    pub fn insert(&mut self, set: u32, binding: u32) {
        if !self.contains(set, binding) {
            if let Some(slot) = self.0.iter_mut().find(|s| s.is_none()) {
                *slot = Some((set, binding));
            }
        }
    }

    pub fn union(mut self, other: BindingSet) -> BindingSet {
        for (set, binding) in other.0.into_iter().flatten() {
            self.insert(set, binding);
        }
        self
    }
}

/// A few descriptor bindings with a length each (at most 8): the run-time sized arrays of images and samplers that a Vulkan module
/// reaches through the descriptor heaps at a byte offset of their own are as long as the heaps hold descriptors for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BindingLengths([Option<(u32, u32)>; 8]);

impl BindingLengths {
    pub fn get(&self, binding: u32) -> Option<u32> {
        self.0.iter().flatten().find(|e| e.0 == binding).map(|e| e.1)
    }

    pub fn is_empty(&self) -> bool {
        self.0[0].is_none()
    }

    /// Sets the length of a binding (a ninth is dropped).
    pub fn insert(&mut self, binding: u32, len: u32) {
        match self.0.iter_mut().find(|e| e.is_some_and(|e| e.0 == binding)) {
            Some(e) => *e = Some((binding, len)),
            None => {
                if let Some(slot) = self.0.iter_mut().find(|s| s.is_none()) {
                    *slot = Some((binding, len));
                }
            }
        }
    }

    /// The longer of the two lengths of each binding either has.
    pub fn union(mut self, other: BindingLengths) -> BindingLengths {
        for (binding, len) in other.0.into_iter().flatten() {
            if self.get(binding).is_none_or(|n| n < len) {
                self.insert(binding, len);
            }
        }
        self
    }
}

/// `TranslateOptions.features`. `shader_f16`: `None` = undefined (the TS tests `=== false`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TranslateFeatures {
    pub clip_distances: bool,
    pub dual_source_blending: bool,
    /// Formats the device cannot filter are filtered by hand: also across the edges of the faces of a cube map.
    pub hand_seamless_cubes: bool,
    /// The device has no subgroups: GL_ARB_shader_ballot sees every invocation as a subgroup of its own.
    pub no_subgroups: bool,
    pub primitive_index: bool,
    pub storage_tier1: bool,
    pub storage_tier2: bool,
    /// Vulkan robustBufferAccess2: every uniform and storage block is a raw word array whose accessors read zeros and
    /// write nothing past the range the embedder gives them (`<var>_n()` words), atomics included.
    pub robust_buffers: bool,
    /// Vulkan 64-bit indexing (`VK_EXT_shader_64bit_indexing`, which the pipeline asks for or the module's `Shader64BitIndexingEXT`
    /// execution mode does): the byte offsets into raw blocks are 64-bit, so a block may be larger than 4 GiB. A 32-bit access chain index
    /// is extended by its signedness and multiplied by the stride in 64 bits, a 64-bit one is kept whole, and a location is then
    /// two words: the accessors are asked for the word of it (a `u32`, so a block holds up to 16 GiB; a location past that is the
    /// word `0xffffffff`, which no block has, so it reads zeros and writes nothing). It goes with `robust_buffers`, whose accessors check
    /// the word against the `<var>_n()` the embedder gives. Not available with variable or untyped pointers that are selected or passed on
    /// at run time, cooperative vectors, raw access chains, tensors and descriptor heaps.
    pub wide_indexing: bool,
    /// Vulkan: these uniform blocks are raw word arrays bound as storage buffers (a stage with more uniform blocks than
    /// WebGPU has uniform buffers).
    pub uniform_storage: BindingSet,
    /// Vulkan: these storage images and storage texel buffers are buffer-backed, as GLSL's images are (a stage with more of
    /// them than WebGPU has storage textures).
    pub buffered_images: BindingSet,
    /// Vulkan: the arrays of at least this many sampled images, combined image samplers and uniform texel buffers (2D, not shadow,
    /// not multisampled: the others are not pooled) are one texture array whose layers are the elements, as the pipeline of a stage
    /// that has more of them than WebGPU has sampled textures binds them (0: none). A lookup of an element reads the layer of its
    /// index, and its sampler state record is the one `layer` records after the array's first.
    pub pool_textures_from: u32,
    /// The storage images and storage texel buffers are read through the arena, whatever their number (a stage has no room for a buffer for
    /// each).
    pub storage_table: bool,
    /// The workgroup memory of a task or mesh shader is in a storage buffer, a part for each workgroup: the adapter's workgroup storage has
    /// no room for what a device must offer them.
    pub shared_in_buffer: bool,
    /// The bindings `pool_textures_from` does not take.
    pub pool_excluded: BindingSet,
    /// Vulkan: a combined image sampler of an integer texture has no sampler (the lookups of such a texture are made by hand, from the
    /// texels and the sampler state record), because the stages have more samplers than WebGPU has; a gather of one cannot be made.
    pub sampler_less_ints: bool,
    /// Vulkan robustImageAccess2 and nullDescriptor: image reads outside the view (or of a null view) return zeros,
    /// writes and atomics there do nothing.
    pub robust_images: bool,
    /// Vulkan sampler reduction modes (VK_EXT_sampler_filter_minmax): the sampler state record says per sampler whether a
    /// lookup takes the minimum or maximum of the texels it filters; those lookups are made by hand.
    pub filter_minmax: bool,
    /// Vulkan cubic filtering (VK_EXT_filter_cubic): lookups of samplers whose record says so (flags 1 << 22 and 1 << 23, a
    /// cubic magnification or minification filter) are made by hand, with Catmull-Rom weights.
    pub filter_cubic: bool,
    /// WGSL f16 ('shader-f16'); Some(false): half floats are emulated in f32.
    pub shader_f16: Option<bool>,
    /// Vulkan fragment shading rate (VK_KHR_fragment_shading_rate): a fragment shader may shade a fragment of several pixels on
    /// one invocation of its quad, the leader (`_wfsr_lead`, `_wfsr_killed`: the embedder declares both). The effects of the
    /// others on memory (stores and atomics to buffers and images) are skipped, and a kill or demote is the whole fragment's.
    pub fragment_rate: bool,
    /// Vulkan multisampled images are drawn one sample at a time, so a fragment shader would run once per covered sample: the
    /// embedder (`vk_ms_lead`, `vk_ms_put`, `vk_ms_take`: it declares them) says which invocation shades a fragment first; the
    /// others skip the effects of the shader on memory (stores and atomics to buffers and images) and take the results the first
    /// one gave its atomic operations, in order. Marks the stage `_ms_once` in `enables` when it has such an effect.
    pub ms_once: bool,
    /// Vulkan: the items of a constant array too long for a WGSL value are words of a storage buffer the embedder binds
    /// (`vk_kc`, an `array<u32>`; the words are [`TranslatedStage::const_pool`]) instead of constant arrays in the shader, which
    /// some compilers keep in memory of every thread (the compiler of NVIDIA does: a shader with 256 KiB of them loses the
    /// device in a later submission).
    pub const_pool: bool,
    /// Vulkan descriptor heaps: the lengths of the run-time sized arrays of images and samplers the module reaches through the
    /// heaps by itself (by `NATIVE_RESOURCE_BINDING` or `NATIVE_SAMPLER_BINDING` plus the byte offset of the array), as the heaps
    /// hold descriptors for them. An array that is not in it is a window of its first elements.
    pub heap_lengths: BindingLengths,
    /// Calls of side-effect-free user functions that read textures are evaluated before the non-uniform `if` statements
    /// they are in, and the branches use the results (see `hoist_calls`): a workaround for drivers that mis-compile
    /// texture reads in non-uniform branches (the embedder decides by the adapter).
    pub hoist_texture_calls: bool,
}

/// `TranslateOptions.geometry4`.
#[derive(Clone, Copy, Debug)]
pub struct Geometry4Options {
    pub input: GsInput,
    pub output: GsOutput,
    pub max_vertices: i64,
}

#[derive(Clone, Default)]
pub struct TranslateOptions {
    pub defines: IndexMap<String, String>,
    /// GL_ARB_shading_language_include: resolver of #include paths.
    pub include: Option<IncludeResolver>,
    /// Enabled optional WGSL features.
    pub features: TranslateFeatures,
    /// The bytes of the specialization constants by id that name an array of data (`OpSpecConstantDataKHR`).
    pub spec_data: HashMap<u32, Vec<u8>>,
    /// Images (uniform base names) to back with storage buffers even where the stage alone would not need it.
    pub force_buffered_images: Vec<String>,
    /// Values of integer built-in constants (gl_Max*), normally the context's glGet* limits.
    pub constants: Option<HashMap<String, i64>>,
    /// Compile a source without #version as OpenGL ES Shading Language 1.00 (an ES context's default).
    pub default_es: bool,
    /// OpenGL ES context: desktop GLSL versions are rejected.
    pub es_only: bool,
    /// Layout of uniform / buffer blocks without a layout qualifier ("shared" or "std140"; None: default shared).
    pub default_block_layout: Option<String>,
    /// Shader extensions available to ESSL sources (their macros are defined).
    pub es_extensions: Option<Vec<String>>,
    /// Reject identifiers longer than this (ESSL 3.00 caps them at 1024 characters); 0 = no limit.
    pub max_identifier_length: usize,
    /// Embedder validation hooks.
    pub hooks: Option<GlslValidationHooks>,
    /// Compatibility profile context: shaders of GLSL 1.10-1.40 and `#version 150+ compatibility` get the
    /// compatibility built-ins.
    pub compatibility: bool,
    /// ARB_geometry_shader4 program parameters of the program being linked.
    pub geometry4: Option<Geometry4Options>,
    /// ARB_geometry_shader4 shader compiled alone: the gl_VerticesIn value to assume (default 6).
    pub geometry4_vertices_in: Option<i64>,
    /// The environment of a SPIR-V module (see [`SpirvEnv`]).
    pub spirv_env: SpirvEnv,
    /// A SPIR-V task or mesh entry point (`VK_EXT_mesh_shader`) is translated, as the compute shader that runs it.
    pub mesh: Option<MeshStage>,
}

/// Default integer built-in constants (used when the caller does not pass the context's limits).
pub static BUILTIN_CONSTANTS: &[(&str, i64)] = &[
    ("gl_MaxVertexAttribs", 32), ("gl_MaxVertexUniformVectors", 4096), ("gl_MaxFragmentUniformVectors", 4096),
    ("gl_MaxVertexUniformComponents", 16384), ("gl_MaxFragmentUniformComponents", 16384), ("gl_MaxComputeUniformComponents", 16384),
    ("gl_MaxVaryingComponents", 64), ("gl_MaxVaryingFloats", 64), ("gl_MaxVaryingVectors", 16),
    ("gl_MaxVertexOutputComponents", 64), ("gl_MaxFragmentInputComponents", 64), ("gl_MaxVertexOutputVectors", 16), ("gl_MaxFragmentInputVectors", 16),
    ("gl_MaxTextureImageUnits", 16), ("gl_MaxVertexTextureImageUnits", 16), ("gl_MaxCombinedTextureImageUnits", 80),
    ("gl_MaxComputeTextureImageUnits", 16), ("gl_MaxGeometryTextureImageUnits", 16), ("gl_MaxTessControlTextureImageUnits", 16), ("gl_MaxTessEvaluationTextureImageUnits", 16),
    ("gl_MaxDrawBuffers", 8), ("gl_MaxDualSourceDrawBuffersEXT", 1), ("gl_MaxClipDistances", 8), ("gl_MaxCullDistances", 8), ("gl_MaxCombinedClipAndCullDistances", 8),
    ("gl_MinProgramTexelOffset", -8), ("gl_MaxProgramTexelOffset", 7),
    ("gl_MaxImageUnits", 8), ("gl_MaxVertexImageUniforms", 4), ("gl_MaxFragmentImageUniforms", 4), ("gl_MaxComputeImageUniforms", 4), ("gl_MaxCombinedImageUniforms", 8),
    ("gl_MaxAtomicCounterBindings", 8), ("gl_MaxSamples", 32), ("gl_MaxViewports", 16), ("gl_MaxPatchVertices", 32), ("gl_MaxTessGenLevel", 64), ("gl_MaxTessPatchComponents", 120),
    ("gl_MaxGeometryOutputVertices", 256), ("gl_MaxVertexStreams", 4), ("gl_MaxGeometryTotalOutputComponents", 1024), ("gl_MaxGeometryInputComponents", 128), ("gl_MaxGeometryOutputComponents", 128),
    ("gl_MaxTransformFeedbackBuffers", 4), ("gl_MaxTransformFeedbackInterleavedComponents", 128),
    // Tessellation, geometry and vertex stages with side effects run as compute passes, so every stage
    // has image, atomic counter and storage resources (a GL context overrides these with its limits).
    ("gl_MaxTessControlInputComponents", 128), ("gl_MaxTessControlOutputComponents", 128), ("gl_MaxTessControlUniformComponents", 1024),
    ("gl_MaxTessControlTotalOutputComponents", 4096), ("gl_MaxTessControlImageUniforms", 4), ("gl_MaxTessControlAtomicCounters", 8), ("gl_MaxTessControlAtomicCounterBuffers", 8),
    ("gl_MaxTessEvaluationInputComponents", 128), ("gl_MaxTessEvaluationOutputComponents", 128), ("gl_MaxTessEvaluationUniformComponents", 1024),
    ("gl_MaxTessEvaluationImageUniforms", 4), ("gl_MaxTessEvaluationAtomicCounters", 8), ("gl_MaxTessEvaluationAtomicCounterBuffers", 8),
    ("gl_MaxGeometryUniformComponents", 1024), ("gl_MaxGeometryVaryingComponents", 128), ("gl_MaxGeometryImageUniforms", 4),
    ("gl_MaxGeometryAtomicCounters", 8), ("gl_MaxGeometryAtomicCounterBuffers", 8),
    ("gl_MaxVertexAtomicCounters", 8), ("gl_MaxVertexAtomicCounterBuffers", 8), ("gl_MaxFragmentAtomicCounters", 8), ("gl_MaxFragmentAtomicCounterBuffers", 8),
    ("gl_MaxComputeAtomicCounters", 8), ("gl_MaxComputeAtomicCounterBuffers", 8), ("gl_MaxCombinedAtomicCounters", 8), ("gl_MaxCombinedAtomicCounterBuffers", 8),
    ("gl_MaxAtomicCounterBufferSize", 16384), ("gl_MaxImageSamples", 0), ("gl_MaxCombinedShaderOutputResources", 16),
    ("gl_MaxCombinedImageUnitsAndFragmentOutputs", 8), ("gl_MaxTransformFeedbackSeparateComponents", 4),
    // EXT_fragment_shading_rate: bits of gl_ShadingRateEXT / gl_PrimitiveShadingRateEXT.
    ("gl_ShadingRateFlag2VerticalPixelsEXT", 1), ("gl_ShadingRateFlag4VerticalPixelsEXT", 2),
    ("gl_ShadingRateFlag2HorizontalPixelsEXT", 4), ("gl_ShadingRateFlag4HorizontalPixelsEXT", 8),
];

static BUILTIN_CONSTANT_MAP: LazyLock<HashMap<&'static str, i64>> = LazyLock::new(|| BUILTIN_CONSTANTS.iter().copied().collect());

/// `BUILTIN_CONSTANTS[name]`.
pub fn builtin_constant_default(name: &str) -> Option<i64> {
    BUILTIN_CONSTANT_MAP.get(name).copied()
}
