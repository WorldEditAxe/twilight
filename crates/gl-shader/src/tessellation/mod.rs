//! Tessellation emulation (port of `src/glsl/tessellation.ts`, the facade of `src/glsl/tessellation/`).
//!
//! * The tessellation control shader runs as a compute shader with one workgroup per patch (so barrier() and the
//!   shared gl_out[] / per-vertex outputs behave as in GL). It writes the output control points and per-patch data
//!   (tessellation levels, patch outputs) to buffers and computes the number of primitives the fixed-function
//!   tessellator will produce.
//! * The fixed-function tessellator is procedural: given a patch's levels and a primitive (or point) index it
//!   computes the domain coordinate of each primitive corner directly. It reproduces the D3D11 reference tessellator
//!   (the one Mesa uses) exactly: 16.16 fixed point vertex placement (fractional spacing with two shorter symmetric
//!   segments, exactly symmetric coordinates), concentric rings, the ruler-function stitching of the outer edges
//!   (each depends only on its own outer level and the inner level) and its point order.
//! * The tessellation evaluation shader runs in the vertex stage of the final draw, which is an indirect draw with
//!   one instance per patch and the maximum vertex count as computed by the TCS.
//!
//! This module is the public interface; the implementation lives in the submodules:
//!   tessellator  TESS_PARAMS, the WGSL tessellator generator, output primitive helpers and memoized CPU counts.
//!   reference    CPU reference tessellator (D3D11 fixed-function port).
//!   stages       record layouts, TCS entry, prefix and expand modules.
//!   tes          tessellation evaluation shader vertex entry.

pub mod reference;
pub mod stages;
pub mod tes;
pub mod tessellator;

pub use reference::{tess_coord_ref, tess_levels_ref, tessellate_ref, TessCtx, TessLevelsRef, TessRef};
pub use stages::{
    read_words, tcs_entry, tcs_record_layouts, tess_expand_module, tess_prefix_module, write_words, Leaves, RecordLayout, TcsBindings,
    TcsEntryOptions, TessRecordLayouts, WordItem, TESS_PREFIX_HEADER,
};
pub use tes::{
    tes_vertex_entry, TesBindings, TesCapture, TesCaptureItem, TesControlPoints, TesEntryOptions, TesOutput, TesXfb, TesXfbItem,
};
pub use tessellator::{
    tess_count_cpu, tess_counts, tess_output_prim, tess_output_verts, tess_point_count_cpu, tess_verts_per_prim, tess_vertex_count_cpu,
    tessellator_wgsl, TessCounts, TESS_PARAMS_BYTES, TESS_PARAMS_WGSL, TESS_PRIM_BASE_AT,
};
