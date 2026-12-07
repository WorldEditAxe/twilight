//! GL errors: values returned by commands, and the per-context error flags.

use std::borrow::Cow;

use crate::enums::*;
use crate::types::GLenum;

/// A GL error: the error code and a message for the debug log.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GlError {
    pub code: GLenum,
    pub message: Cow<'static, str>,
}

macro_rules! constructors {
    ($($(#[$m:meta])* $name:ident = $code:ident;)*) => {
        impl GlError {
            $($(#[$m])* pub fn $name(msg: impl Into<Cow<'static, str>>) -> Self {
                GlError { code: $code, message: msg.into() }
            })*
        }
    };
}

constructors! {
    /// `GL_INVALID_ENUM`.
    invalid_enum = GL_INVALID_ENUM;
    /// `GL_INVALID_VALUE`.
    invalid_value = GL_INVALID_VALUE;
    /// `GL_INVALID_OPERATION`.
    invalid_operation = GL_INVALID_OPERATION;
    /// `GL_OUT_OF_MEMORY`.
    out_of_memory = GL_OUT_OF_MEMORY;
    /// `GL_INVALID_FRAMEBUFFER_OPERATION`.
    invalid_framebuffer_operation = GL_INVALID_FRAMEBUFFER_OPERATION;
    /// `GL_CONTEXT_LOST`.
    context_lost = GL_CONTEXT_LOST;
}

impl std::fmt::Display for GlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GL error 0x{:04X}: {}", self.code, self.message)
    }
}

impl std::error::Error for GlError {}

/// The result of a GL command.
pub type GlResult<T> = Result<T, GlError>;

/// The error flags of a context: desktop GL (Mesa, NVIDIA) keeps one flag holding the first error until
/// `glGetError`; ES keeps one flag per error code. `glGetError` returns and clears one.
#[derive(Default, Debug, Clone)]
pub(crate) struct ErrorState {
    /// Distinct pending codes, oldest first.
    pending: Vec<GLenum>,
}

impl ErrorState {
    /// Sets the flag of `code`: with `per_code` flags no effect when it is already set, else when any flag is.
    pub fn set(&mut self, code: GLenum, per_code: bool) {
        if if per_code { !self.pending.contains(&code) } else { self.pending.is_empty() } {
            self.pending.push(code);
        }
    }

    /// Returns and clears the oldest flag; `GL_NO_ERROR` when none is set.
    pub fn pop(&mut self) -> GLenum {
        if self.pending.is_empty() {
            GL_NO_ERROR
        } else {
            self.pending.remove(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_are_distinct_and_oldest_first() {
        let mut e = ErrorState::default();
        assert_eq!(e.pop(), GL_NO_ERROR);
        e.set(GL_INVALID_VALUE, true);
        e.set(GL_INVALID_ENUM, true);
        e.set(GL_INVALID_VALUE, true);
        assert_eq!(e.pop(), GL_INVALID_VALUE);
        assert_eq!(e.pop(), GL_INVALID_ENUM);
        assert_eq!(e.pop(), GL_NO_ERROR);
    }

    #[test]
    fn one_flag_keeps_the_first_error() {
        let mut e = ErrorState::default();
        e.set(GL_INVALID_ENUM, false);
        e.set(GL_INVALID_VALUE, false);
        assert_eq!(e.pop(), GL_INVALID_ENUM);
        assert_eq!(e.pop(), GL_NO_ERROR);
        e.set(GL_INVALID_VALUE, false);
        assert_eq!(e.pop(), GL_INVALID_VALUE);
    }

    #[test]
    fn constructors_carry_codes() {
        assert_eq!(GlError::invalid_enum("x").code, GL_INVALID_ENUM);
        assert_eq!(GlError::context_lost(String::from("lost")).code, 0x0507);
        assert_eq!(GlError::out_of_memory("m").code, GL_OUT_OF_MEMORY);
    }
}
