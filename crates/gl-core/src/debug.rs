//! The KHR_debug message log (phase 1: errors only).

use std::collections::VecDeque;

use crate::enums::*;
use crate::types::GLenum;

/// Messages kept before the oldest is dropped.
const LOG_CAPACITY: usize = 64;

/// `GL_MAX_DEBUG_MESSAGE_LENGTH`.
const MAX_MESSAGE_LENGTH: usize = 1024;

/// One debug message.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DebugMessage {
    pub source: GLenum,
    pub ty: GLenum,
    pub id: u32,
    pub severity: GLenum,
    pub text: String,
}

/// The message log of a context.
#[derive(Default, Debug, Clone)]
pub(crate) struct DebugLog {
    messages: VecDeque<DebugMessage>,
}

impl DebugLog {
    /// Appends a message; a full log drops the new message (as the TS engine's `debugLog`, which is read with
    /// `glGetDebugMessageLog`: GL 4.6 section 20.2 keeps the oldest). Texts are cut to the maximum message length.
    pub fn push(&mut self, mut m: DebugMessage) {
        if self.messages.len() >= LOG_CAPACITY {
            return;
        }
        if m.text.len() >= MAX_MESSAGE_LENGTH {
            let mut n = MAX_MESSAGE_LENGTH - 1;
            while !m.text.is_char_boundary(n) {
                n -= 1;
            }
            m.text.truncate(n);
        }
        self.messages.push_back(m);
    }

    /// `GL_DEBUG_LOGGED_MESSAGES`.
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// `GL_DEBUG_NEXT_LOGGED_MESSAGE_LENGTH`: the oldest message's length with its terminator (0: none).
    pub fn next_length(&self) -> usize {
        self.messages.front().map_or(0, |m| m.text.len() + 1)
    }

    /// Logs a GL error (API source, error type, high severity).
    pub fn push_error(&mut self, code: GLenum, text: &str) {
        self.push(DebugMessage {
            source: GL_DEBUG_SOURCE_API,
            ty: GL_DEBUG_TYPE_ERROR,
            id: code,
            severity: GL_DEBUG_SEVERITY_HIGH,
            text: text.to_owned(),
        });
    }

    /// Takes all messages, oldest first.
    pub fn take(&mut self) -> Vec<DebugMessage> {
        self.messages.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_and_drained() {
        let mut l = DebugLog::default();
        for i in 0..70 {
            l.push_error(GL_INVALID_ENUM, &format!("m{i}"));
        }
        let m = l.take();
        assert_eq!(m.len(), 64);
        assert_eq!(m[0].text, "m0");
        assert_eq!(m[63].text, "m63");
        assert_eq!(m[0].severity, GL_DEBUG_SEVERITY_HIGH);
        assert!(l.take().is_empty());
    }
}
