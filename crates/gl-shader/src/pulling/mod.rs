//! Vertex pulling (port of `src/glsl/pulling.ts`, the facade of `src/glsl/pulling/`): the vertex stage fetches its
//! attributes from storage buffers instead of WebGPU vertex buffers. This emulates GL features WebGPU vertex input
//! cannot express (instance divisors > 1, every GL attribute format, unaligned strides/offsets) and lets the vertex
//! stage remap `vertex_index` to emulate primitive processing: provoking-vertex selection, gl_PrimitiveID, triangle
//! fans / line loops / polygon modes without CPU index rewriting, wide lines and large points (quads, with
//! gl_PointCoord).
//!
//! This module is the public interface; the implementation lives in the submodules:
//!   config   pull configuration types, uniform layout, vertex record layout, primitive counting and topology.
//!   decode   attribute format decoding and the WGSL decode helpers.
//!   capture  transform feedback / geometry capture compute entry.
//!   entry    the pulled vertex entry point generator.

pub mod capture;
pub mod config;
pub mod decode;
pub mod entry;

pub use config::{
    primitive_count, pull_topology, pulled_vertex_count, vertex_record_stride, write_pull_index_limit, write_pull_limit, write_pull_prim_base, write_pull_uniform, CaptureConfig, CaptureItem,
    FaceFilter, PullAttrib, PullConfig, PullConstKind, PullIndex, PullOutput, PullPolygon, PullPrim, PullTopology,
    PullUniformAttr, PullUniformParams, VaryingExtras, PRIM_WORD_SHIFT, PULL_UNIFORM_BYTES, PULL_WGSL_STRUCTS, VERTEX_RECORD_HEADER,
};
pub use decode::PULL_HELPERS;
pub use entry::{pulled_vertex_entry, IoLeaf, PullBindings, PullEntryInput, PullOutputVar};
pub use crate::translator::stage_types::InterfaceVar;
