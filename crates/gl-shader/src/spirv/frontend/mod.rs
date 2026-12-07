//! SPIR-V -> WGSL frontend (GL_ARB_gl_spirv). Ports `src/spirv/frontend.ts` (the facade) and `src/spirv/frontend/*.ts`.
//!
//! Produces a `TranslatedStage` with the same shape as the GLSL translator: a WGSL main function operating on
//! module-scope private variables for every stage input/output (builtins use the GLSL names the linker expects) plus
//! the resource reflection (default uniforms, combined image samplers, storage images, uniform/storage blocks with
//! their explicit SPIR-V layouts, atomic counters). The linker then adds bindings and the entry point exactly as for
//! GLSL shaders.
//!
//! Structured control flow is rebuilt from the merge instructions (OpSelectionMerge / OpLoopMerge) into WGSL
//! if/switch/loop+continuing. SSA values become `let`s, or function-scope `var`s when they are used outside the block
//! defining them; OpPhi values are carried in variables assigned on each edge.
//!
//! The implementation, one file per TS file (the TS class chain is one `SpirvFrontend` struct with an `impl` block per file):
//!   ir              internal module model types, small helpers and constant tables
//!   entry           spirv_module_info, compile_spirv, SpirvModuleInfo, SpirvCompileResult
//!   base            state (struct), decorations
//!   parse           module parsing, constant folding
//!   types           SPIR-V type queries, GLSL type mapping, constants
//!   memory          explicit layouts, load/store helpers, pointers
//!   raw             raw word-array blocks (Vulkan: layouts WGSL cannot express)
//!   narrow          8/16-bit integers and 16-bit floats (kept as 32-bit values, normalized after every instruction)
//!   compile         compile(), execution modes, prescan
//!   globals         global variables, builtins, interfaces (+ globals_blocks: blocks, uniform constants, opaque handles)
//!   control_flow    function emission, hoisting, output helpers, structured control flow
//!   instructions    the per-instruction emitter (emit_inst)
//!   subgroup_int64  subgroup and 64-bit integer instructions
//!   doubles         double-precision instructions
//!   dot_product    integer dot product instructions (SPV_KHR_integer_dot_product)
//!   components      location components (Component decoration)
//!   calls_atomics   calls, atomics, GLSL.std.450
//!   images          image instructions
//!   raw, narrow     word-array blocks, 8/16-bit values
//!   varptr          variable pointers into storage buffers
//!   untyped         untyped pointers (SPV_KHR_untyped_pointers)
//!   abort           OpAbortKHR (SPV_KHR_abort)
//!   mesh            task and mesh shaders (SPV_EXT_mesh_shader)
//!   alias_params    calls whose pointer arguments are one variable
//!   mx              the OCP microscaling formats (SPV_EXT_ocp_microscaling_types)
//!   qcom_image      image processing (SPV_QCOM_image_processing, _2): weight sampling, box filter, block matching
//!   lane_loops      the instructions on long vectors of many components, as loops (see long_vectors)

pub mod abort;
pub mod alias_params;
pub mod amd;
pub mod base;
pub mod calls_atomics;
pub mod components;
pub mod compile;
pub mod coopmat;
pub mod coopvec;
pub mod control_flow;
pub mod dot_product;
pub mod doubles;
pub mod entry;
pub mod globals;
pub mod globals_blocks;
pub mod graph;
pub mod bindless;
pub mod heap;
pub mod images;
pub mod instructions;
pub mod ir;
pub mod lane_loops;
pub mod long_vectors;
pub mod memory;
pub mod mesh;
pub mod mx;
pub mod narrow;
pub mod opaque_params;
pub mod parse;
pub mod predicated;
pub mod qcom_image;
pub mod raw;
pub mod raw_chain;
pub mod subgroup_int64;
pub mod tensors;
pub mod types;
pub mod untyped;
pub mod varptr;

pub use base::SpirvFrontend;
pub use entry::{compile_spirv, spirv_module_info, SpirvCompileResult, SpirvEntryPoint, SpirvModuleInfo};
