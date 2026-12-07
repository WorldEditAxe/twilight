//! Preprocessor option and result types. Ports `src/glsl/preprocessor/types.ts`.
use indexmap::IndexMap;

/// One resolved `#include`: the named string's text and its tree location.
pub struct IncludeResolved {
    pub text: String,
    pub location: String,
}

/// GL_ARB_shading_language_include resolver: `(path, angled, from)` -> resolved string or an error message.
/// `from` is the tree location of the including string (`None` for the shader's own source strings).
pub type IncludeFn<'a> = dyn Fn(&str, bool, Option<&str>) -> Result<IncludeResolved, String> + 'a;

#[derive(Default)]
pub struct PreprocessOptions<'a> {
    /// Extra object-like macros, e.g. `FOO` -> `1`.
    pub defines: IndexMap<String, String>,
    /// Treat a source without #version as OpenGL ES Shading Language 1.00 (`#version 100`).
    pub default_es: bool,
    /// OpenGL ES context: only ESSL versions (100, 300 es, 310 es, 320 es) are accepted.
    pub es_only: bool,
    /// Maximum identifier length (any identifier token outside skipped groups); 0 = no limit.
    pub max_identifier_length: usize,
    /// Shader extensions available to ESSL sources: each defines its macro, and `#extension <other> : require`
    /// is an error. Desktop GLSL sources are not affected.
    pub es_extensions: Option<Vec<String>>,
    /// GL_ARB_shading_language_include resolver.
    pub include: Option<&'a IncludeFn<'a>>,
}

pub struct PreprocessResult {
    /// Preprocessed source, with exactly as many lines as the input.
    pub code: String,
    /// From #version (default 110 if absent). Kept as `i32` because the TS value is `parseIntLiteral(..) | 0`.
    pub version: i32,
    /// "core" | "compatibility" | "es" | None (not given).
    pub profile: Option<String>,
    /// #extension name -> behavior ("enable" | "require" | "warn" | "disable"), in insertion order.
    pub extensions: IndexMap<String, String>,
    /// #pragma lines (text after #pragma), in order.
    pub pragmas: Vec<String>,
    /// Messages in the driver style "ERROR: 0:<line>: <message>".
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}
