//! Compile errors (TS `CompileError` in `src/glsl/lexer.ts`, plus the internal errors `throw new Error(...)`).

use std::fmt;

/// An error that aborts a translation. `internal` marks what the TS code throws as a plain `Error` (reported as
/// "internal compiler error: ..."), as opposed to a `CompileError` with a source line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub line: i64,
    pub message: String,
    pub internal: bool,
}

impl CompileError {
    /// TS `new CompileError(line, message)`.
    pub fn new(line: i64, message: impl Into<String>) -> Self {
        CompileError { line, message: message.into(), internal: false }
    }
    /// TS `new Error(message)` thrown inside the compiler.
    pub fn internal(message: impl Into<String>) -> Self {
        CompileError { line: 0, message: message.into(), internal: true }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.internal {
            write!(f, "internal compiler error: {}", self.message)
        } else {
            write!(f, "{}: {}", self.line, self.message)
        }
    }
}

impl std::error::Error for CompileError {}

pub type Result<T, E = CompileError> = std::result::Result<T, E>;
