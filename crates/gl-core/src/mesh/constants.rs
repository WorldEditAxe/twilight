//! EXT_mesh_shader emulation limits, storage bindings and the shader / program records of the mesh subsystem.
//!
//! Ports `src/gl/mesh/constants.ts` (the `GL_*_EXT` enumerants are in `crate::enums`).

use crate::buffers::MAX_SSBO_BINDINGS;

pub const MAX_MESH_VERTICES: i64 = 256;
pub const MAX_MESH_PRIMITIVES: i64 = 256;
pub const MAX_MESH_INVOCATIONS: i64 = 128;
pub const MAX_TASK_INVOCATIONS: i64 = 128;
pub const MAX_MESH_GROUPS: i64 = 65535;
pub const MAX_TOTAL_GROUPS: i64 = 4194304;
/// GL_MAX_TASK_PAYLOAD_SIZE_EXT (the EXT_mesh_shader minimum).
pub const MAX_PAYLOAD: i64 = 16384;
/// GL_MAX_MESH_OUTPUT_MEMORY_SIZE_EXT: outputs live in storage buffers; the limit is the minimum.
pub const MAX_OUTPUT_MEMORY: i64 = 32768;
/// Workgroup memory the generated mesh shader declares itself (counters, primitive built-ins).
pub const MESH_RESERVED_SHARED: i64 = 16 + 16 * MAX_MESH_PRIMITIVES;
/// Workgroup memory the generated task shader declares itself (the EmitMeshTasksEXT dimensions).
pub const TASK_RESERVED_SHARED: i64 = 16;
/// Bytes of records allocated for the mesh work groups of a draw with a task shader (see `mesh_capacity`).
pub const TASK_RECORD_BUDGET: i64 = 64 << 20;
/// Storage buffer bindings of the internal buffers (the last six).
pub const VTX_BINDING: usize = MAX_SSBO_BINDINGS - 2;
pub const PRIM_BINDING: usize = MAX_SSBO_BINDINGS - 1;
pub const PAY_BINDING: usize = MAX_SSBO_BINDINGS - 3;
pub const CNT_BINDING: usize = MAX_SSBO_BINDINGS - 4;
pub const OFF_BINDING: usize = MAX_SSBO_BINDINGS - 5;
pub const ARGS_BINDING: usize = MAX_SSBO_BINDINGS - 6;
pub const INTERNAL_BINDINGS: [usize; 6] = [VTX_BINDING, PRIM_BINDING, PAY_BINDING, CNT_BINDING, OFF_BINDING, ARGS_BINDING];

/// One per-vertex / per-primitive output array of a mesh shader.
#[derive(Clone, Debug)]
pub struct MeshOutput {
    pub name: String,
    pub ty: String,
    /// Array dimensions after the per-vertex / per-primitive one (`out vec4 x[][2]`: "[2]").
    pub arr: String,
    /// Qualifiers carried to the generated vertex shader output (location, interpolation).
    pub quals: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PayloadDecl {
    pub ty: String,
    pub name: String,
    pub arr: String,
}

/// The output primitive type of a mesh shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshPrim {
    Triangles,
    Lines,
    Points,
}

impl MeshPrim {
    /// Vertices per primitive.
    pub fn vpp(self) -> i64 {
        match self {
            MeshPrim::Triangles => 3,
            MeshPrim::Lines => 2,
            MeshPrim::Points => 1,
        }
    }

    /// The type of the index record member.
    pub fn idx_type(self) -> &'static str {
        match self {
            MeshPrim::Triangles => "uvec3",
            MeshPrim::Lines => "uvec2",
            MeshPrim::Points => "uint",
        }
    }

    /// The GL draw mode.
    pub fn mode(self) -> u32 {
        match self {
            MeshPrim::Triangles => crate::enums::GL_TRIANGLES,
            MeshPrim::Lines => crate::enums::GL_LINES,
            MeshPrim::Points => crate::enums::GL_POINTS,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeshShaderInfo {
    pub compute: String,
    pub vertex_outputs: Vec<MeshOutput>,
    pub primitive_outputs: Vec<MeshOutput>,
    pub max_vertices: i64,
    pub max_primitives: i64,
    pub prim: MeshPrim,
    pub local_size: [i64; 3],
    /// Global declarations (#define lines, structs, constants) the output types may need.
    pub globals: String,
    /// The shader reads gl_ViewID_OVR.
    pub uses_view: bool,
    pub payload: Option<PayloadDecl>,
}

#[derive(Clone, Debug)]
pub struct TaskShaderInfo {
    pub compute: String,
    pub local_size: [i64; 3],
    pub payload: Option<PayloadDecl>,
}

/// A uniform of a mesh program: synthetic locations `base..base + size` routed to the internal programs.
#[derive(Clone, Debug)]
pub struct MeshUniform {
    pub name: String,
    pub size: i64,
    pub base: i64,
    /// (internal program name, its uniform location).
    pub targets: Vec<(u32, i64)>,
}

/// The link result of a program with a mesh shader (TS `MeshProgram`; the internal programs are named).
#[derive(Clone, Debug)]
pub struct MeshProgram {
    pub info: MeshShaderInfo,
    /// The task shader's info and its compute program.
    pub task: Option<(TaskShaderInfo, u32)>,
    pub compute: u32,
    pub render: u32,
    /// Record strides (bytes) of the vertex / primitive / payload records.
    pub vtx_stride: i64,
    pub prim_stride: i64,
    pub pay_stride: i64,
    pub uniforms: Vec<MeshUniform>,
}

/// Per-context state of the mesh subsystem (the fields of TS `GLContextMesh`).
#[derive(Debug, Default)]
pub struct MeshState {
    /// The vertex array object of the generated vertex shader's draws (0: not created yet).
    pub vao: u32,
    /// Internal buffers by storage binding: (buffer name, allocated size).
    pub buffers: std::collections::HashMap<usize, (u32, i64)>,
    /// The internal program summing the task work groups (0: not created yet).
    pub prep_program: u32,
}
