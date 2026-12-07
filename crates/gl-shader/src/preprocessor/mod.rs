//! GLSL 4.60 preprocessor (GLSL 4.60 spec §3.3, C99-style preprocessing).
//! Ports `src/glsl/preprocessor.ts` (facade) and `src/glsl/preprocessor/entry.ts`.
//!
//! The output keeps exactly the same number of lines as the input so that the compiler can report original
//! line numbers:
//!  - directive lines and lines of skipped groups become empty lines,
//!  - comments become a single space (newlines inside block comments are kept in place on code lines, and
//!    appended at the end of directive lines),
//!  - removed line continuations and multi-line macro invocations are padded with newlines after the end of
//!    the logical line.
//!
//! Module layout (parallel to `src/glsl/preprocessor/`):
//!   types        options and result
//!   lexer        tokens, logical lines and the source lexer
//!   macros       extension macro lists, token streams, macro / conditional records, token helpers, emit
//!   base         `Preprocessor` state, constructor, built-in macros, diagnostics
//!   expand       driver, #include, macro expansion
//!   directives   directive dispatch, #define / #undef / #extension / #version / #line
//!   conditionals `#if` expression evaluation
//! The TS partial-class chain is one struct with an `impl` block per file.

mod base;
mod conditionals;
mod directives;
mod expand;
mod lexer;
mod macros;
mod types;

pub use macros::GLSL_EXTENSION_MACROS;
pub use types::{IncludeFn, IncludeResolved, PreprocessOptions, PreprocessResult};

use base::Preprocessor;

pub fn preprocess(source: &str, options: &PreprocessOptions) -> PreprocessResult {
    let mut pp = Preprocessor::new(options);
    let code = pp.run(source);
    PreprocessResult {
        code,
        version: pp.version,
        profile: pp.profile,
        extensions: pp.extensions,
        pragmas: pp.pragmas,
        errors: pp.errors,
        warnings: pp.warnings,
    }
}
