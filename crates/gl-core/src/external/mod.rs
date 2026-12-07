//! State of the extension subsystems of phase 5 that have no other home: external memory objects and semaphores,
//! bindless handles and EGL image siblings.

pub(crate) mod memory_objects;
mod small;
pub mod egl_image;

/// The extension state of a context (`Context::ext`).
#[derive(Debug, Default)]
pub(crate) struct ExtState {
    pub memory: memory_objects::MemoryState,
    pub bindless: crate::bindless::BindlessState,
}
