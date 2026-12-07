//! GLSL 4.60 -> WGSL translator (one shader stage). Port of `src/glsl/translator.ts` (the facade) and
//! `src/glsl/translator/*.ts`.
//!
//! Strategy: the GLSL `main` becomes an ordinary WGSL function operating on module-scope private variables for every
//! stage input/output and builtin variable; the linker adds the entry point that copies interface values in and out, and
//! the resource (binding) declarations. Expressions are lowered so that GLSL side effects inside expressions, swizzle
//! assignment, out/inout parameters, switch fallthrough etc. map onto WGSL's statement-oriented rules.
//!
//! This module is the public interface; the implementation lives in the submodules:
//!   stage_types   translation results and options (TranslatedStage, InterfaceVar, ...)
//!   symbols       emitted values (EV), symbols, small language tables
//!   util          WGSL literals, swizzles, location counting, opaque WGSL types
//!   ast_walk      AST traversal helpers
//!   compile       compile_glsl / compile_glsl_units (preprocess, parse, translate)
//!   hoist_calls   AST rewrite: texture-reading calls evaluated before non-uniform `if`s (a driver workaround)
//! and the `Translator` struct (state of the TS partial-class chain, defined in base.rs) with one `impl Translator`
//! block per TS file, in chain order:
//!   base          state, diagnostics, scopes, hoisting, buffer access checks
//!   extensions    layout values, extension checks, half / int64 / derivative / subgroup support
//!   types         type resolution, structures, array sizing
//!   per_vertex    transform feedback, gl_PerVertex / clip & cull distances, shared variables
//!   resources     buffered images, bindless handles, dynamically indexed blocks
//!   builtin_vars  built-in variables and compatibility-profile built-ins
//!   calls         function calls and constructors
//!   access        indexing, member access, length()
//!   assignment    conversions, l-values, stores, ++/--
//!   expressions   expression dispatch, identifiers, operators
//!   statements    statements and control flow
//!   functions     function definitions, subroutines, call graph checks
//!   interfaces    interface variables, uniforms, opaque types, interface blocks
//!   globals       qualifier declarations, global variables, qualifier checks
//!   unit          translation units, prescan, link-time checks

pub mod access;
pub mod assignment;
pub mod ast_walk;
pub mod base;
#[cfg(test)]
mod base_tests;
pub mod base_state;
pub mod base_types;
pub mod builtin_vars;
pub mod builtin_vars_compat;
pub mod calls;
pub mod compile;
pub mod expressions;
pub mod extensions;
pub mod functions;
pub mod functions_subroutines;
pub mod globals;
pub mod globals_checks;
pub mod globals_vars;
pub mod hoist_calls;
pub mod interfaces;
pub mod interfaces_blocks;
pub mod per_vertex;
pub mod resources;
pub mod stage_types;
pub mod statements;
pub mod statements_decl;
pub mod symbols;
pub mod types;
pub mod uniform_values;
pub mod unit;
pub mod unit_layout;
pub mod unit_prescan;
pub mod util;

pub use base::Translator;
pub use compile::{compile_glsl, compile_glsl_units, CompileResult};
pub use stage_types::{
    blend_support_bit, builtin_constant_default, AtomicCounterResource, BindingLengths, BindingSet, BlockResource, DefaultUniformDecl, DescriptorEntry,
    DescriptorKind, DescriptorTable, tile_var, TileRead, TileTarget, GeometryInfo, GlslValidationHooks, ImageResource, InterfaceVar, InterpolationKind, PushBlock, SamplerResource,
    ShaderStage, SpirvEnv, SubroutineInfo, TessInfo, MeshBuiltinOut, MeshInfo, MeshMember, MeshPayload, MeshPrimitive, MeshStage, TranslateOptions, TranslatedStage, XfbDecl, BLEND_SUPPORT_BITS,
    MAX_PATCH_VERTICES,
};
pub use symbols::{Handle, VarSym, EV};
pub use util::{
    array_element_count, array_leaf, attrib_location_count, const_code, float_literal, half_literal, indent, int_literal,
    location_count, location_leaves, parenthesize, sampler_wgsl_type, texture_wgsl_type, IMAGE_FORMATS, INF_VAR,
};

pub use crate::consteval::{convert_scalar, ConstVal};
pub use crate::layout::MemRep;
