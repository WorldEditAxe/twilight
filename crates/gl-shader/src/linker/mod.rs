//! Program linking: interface matching, binding assignment, GL reflection and generation of complete WGSL modules
//! (resource declarations + entry points). Ports `src/glsl/linker.ts` (the facade) and `src/glsl/linker/*.ts`.
//!
//! Files (TS file -> Rust file):
//!   types.ts        -> types.rs         header constants, program layout records and stage module options
//!   varyings.ts     -> varyings.rs      varying location counting, packing, spilling and fitting
//!   io.ts           -> io.rs            link errors, GL type enums, uniform / interface leaves and slots, location allocation
//!   matching.ts     -> matching.rs      interface checks and vertex output to fragment input matching
//!   link-program.ts -> link_program.rs  linkProgram: reflection, binding assignment and interface checks of a program
//!   stage-module.ts, vertex.ts, fragment.ts, geometry.ts -> (second half of the linker port)
//!
//! Stage maps are [`StageMap`] (`IndexMap<ShaderStage, Rc<TranslatedStage>>`).
pub mod depth_clamp;
pub mod fragment;
pub mod fragment_outputs;
pub mod geometry;
pub mod gl_support;
pub mod io;
pub mod large_sampler;
pub mod link_program;
pub mod link_program_blocks;
pub mod link_program_init;
pub mod link_program_io;
pub mod matching;
pub mod stage_module;
pub mod stage_module_helpers;
pub mod types;
pub mod varyings;
pub mod vertex;

pub use io::{allocate, allocate_default, enumerate_leaves, gl_components, gl_type_enum, io_leaves, io_slots, IoLeaf, IoSlot, Leaf, LinkError};
pub use link_program::link_program;
pub use matching::{
    check_group_match, check_interface_blocks, check_io_qualifiers, check_location_aliasing, io_type_equals, match_producer, match_varyings,
    struct_precisions, unmatched_input_error, with_primitive_shading_rate,
};
pub use types::*;
pub use varyings::{
    fit_key, fit_varyings, max_varying_locations, pack_class, pack_comp, pack_varyings, packed_input_value, packed_output_fields,
    set_max_varying_locations, spill_choice, spilled_varyings, varying_component_count, varying_location_count, OutputField, SpilledKinds,
    MAX_VARYING_LOCATIONS,
};
