//! EXT_mesh_shader: task and mesh shaders.
//!
//! WebGPU has no task or mesh stage; both run as compute shaders and a generated vertex shader feeds the program's
//! fragment shader:
//!
//! - The mesh shader (`rewrite_mesh_shader`) writes its outputs straight into storage buffers of records: per work
//!   group max_vertices vertex records (gl_Position, gl_PointSize and the per-vertex `out` arrays) and max_primitives
//!   primitive records (the indices, a valid flag and the per-primitive outputs). An epilogue run once every
//!   invocation is done marks the primitives below the SetMeshOutputsEXT count that are not culled as valid.
//! - The vertex shader (`mesh_vertex_shader`) pulls one primitive corner per vertex from these records (invalid
//!   primitives move outside the clip volume); glDraw*MeshTasks* end in a list draw of work groups * max_primitives
//!   primitives.
//! - A task shader (`rewrite_task_shader`) keeps its payload (taskPayloadSharedEXT) in workgroup memory and, once
//!   every invocation is done, stores it and its EmitMeshTasksEXT dimensions per task work group. A one-invocation
//!   compute pass (`prep_shader`) sums the mesh work groups the task work groups launched into a table of first mesh
//!   work groups and writes the indirect dispatch of the mesh shader and the indirect draw. Each mesh work group finds
//!   its task work group in the table (binary search) for its payload, gl_WorkGroupID and gl_NumWorkGroups. The
//!   records hold at most `mesh_capacity` mesh work groups per draw; mesh work groups beyond it are dropped.
//! - gl_DrawID (glMultiDraw*: one draw per command) is a uniform of the compute shaders; OVR_multiview: a mesh shader
//!   reading gl_ViewID_OVR runs once per view into its own records, which the vertex shader selects by its view.
//!
//! The program object routes uniform locations to the internal programs.
//!
//! Files (TS file -> Rust file):
//!   mesh/constants.ts            -> `constants.rs`
//!   mesh/wgsl.ts                 -> `wgsl.rs`
//!   mesh/draw.ts, meshDraw       -> `draw.rs`
//!   context-mesh.ts (programs)   -> `programs.rs` (compile / link / uniforms / glGetProgramiv)
//!   context-mesh.ts getParameter -> [`get_state`]
//!
//! Hooks into other modules: `Context::compile_shader` / `link_program` (programs/shaders.rs, link.rs), the uniform
//! setters and `get_uniform` (programs/uniforms.rs, uniform_queries.rs), `get_program_iv` (programs/objects.rs),
//! `Context::get` (query.rs), `draw_pre_hook` (draw/hooks.rs: regular draws with a mesh program are errors).

pub mod constants;
pub mod draw;
pub mod programs;
pub mod wgsl;
#[cfg(test)]
mod tests;

pub use constants::*;

use crate::enums::*;
use crate::framebuffers::MAX_VIEWS_OVR;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlResult};

/// `glGet*` of the mesh shader limits; `None`: not one of its pnames (TS `getParameter` of `GLContextMesh`).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let shared = ctx.limits().max_compute_workgroup_storage_size as i64;
    let one = |v: i64| Some(Ok(Values::new(&[Value::Int(v)])));
    let flag = |v: bool| Some(Ok(Values::new(&[Value::Bool(v)])));
    let three = |v: [i64; 3]| Some(Ok(Values::new(&v.map(Value::Int))));
    match pname {
        GL_MAX_MESH_OUTPUT_VERTICES_EXT => one(MAX_MESH_VERTICES),
        GL_MAX_MESH_OUTPUT_PRIMITIVES_EXT => one(MAX_MESH_PRIMITIVES),
        GL_MAX_MESH_WORK_GROUP_INVOCATIONS_EXT | GL_MAX_PREFERRED_MESH_WORK_GROUP_INVOCATIONS_EXT => one(MAX_MESH_INVOCATIONS),
        GL_MAX_TASK_WORK_GROUP_INVOCATIONS_EXT | GL_MAX_PREFERRED_TASK_WORK_GROUP_INVOCATIONS_EXT => one(MAX_TASK_INVOCATIONS),
        GL_MAX_MESH_WORK_GROUP_TOTAL_COUNT_EXT | GL_MAX_TASK_WORK_GROUP_TOTAL_COUNT_EXT => one(MAX_TOTAL_GROUPS),
        GL_MAX_MESH_WORK_GROUP_COUNT_EXT | GL_MAX_TASK_WORK_GROUP_COUNT_EXT => three([MAX_MESH_GROUPS; 3]),
        GL_MAX_MESH_WORK_GROUP_SIZE_EXT => three([MAX_MESH_INVOCATIONS, MAX_MESH_INVOCATIONS, 64.min(MAX_MESH_INVOCATIONS)]),
        GL_MAX_TASK_WORK_GROUP_SIZE_EXT => three([MAX_TASK_INVOCATIONS, MAX_TASK_INVOCATIONS, 64.min(MAX_TASK_INVOCATIONS)]),
        // Task shaders hold the payload in workgroup memory; mesh shaders read it from a storage buffer and write their
        // outputs to storage buffers (only the counters and primitive built-ins take workgroup memory).
        GL_MAX_TASK_PAYLOAD_SIZE_EXT => one(MAX_PAYLOAD.min(shared - TASK_RESERVED_SHARED)),
        GL_MAX_TASK_SHARED_MEMORY_SIZE_EXT | GL_MAX_TASK_PAYLOAD_AND_SHARED_MEMORY_SIZE_EXT => one(shared - TASK_RESERVED_SHARED),
        GL_MAX_MESH_SHARED_MEMORY_SIZE_EXT => one(shared - MESH_RESERVED_SHARED),
        GL_MAX_MESH_PAYLOAD_AND_SHARED_MEMORY_SIZE_EXT => one(shared - MESH_RESERVED_SHARED + MAX_PAYLOAD.min(shared)),
        GL_MAX_MESH_OUTPUT_MEMORY_SIZE_EXT => one(MAX_OUTPUT_MEMORY),
        GL_MAX_MESH_PAYLOAD_AND_OUTPUT_MEMORY_SIZE_EXT => one(MAX_OUTPUT_MEMORY + MAX_PAYLOAD.min(shared)),
        // gl_Position and gl_PointSize take one location each besides the vertex shader outputs.
        GL_MAX_MESH_OUTPUT_COMPONENTS_EXT => one(ctx.get_limit(GL_MAX_VERTEX_OUTPUT_COMPONENTS) + 8),
        GL_MAX_MESH_OUTPUT_LAYERS_EXT => one(1),
        GL_MAX_MESH_MULTIVIEW_VIEW_COUNT_EXT => one(i64::from(MAX_VIEWS_OVR)),
        GL_MESH_OUTPUT_PER_VERTEX_GRANULARITY_EXT | GL_MESH_OUTPUT_PER_PRIMITIVE_GRANULARITY_EXT => one(1),
        GL_MESH_PREFERS_LOCAL_INVOCATION_VERTEX_OUTPUT_EXT
        | GL_MESH_PREFERS_LOCAL_INVOCATION_PRIMITIVE_OUTPUT_EXT
        | GL_MESH_PREFERS_COMPACT_VERTEX_OUTPUT_EXT
        | GL_MESH_PREFERS_COMPACT_PRIMITIVE_OUTPUT_EXT => flag(false),
        _ => None,
    }
}
