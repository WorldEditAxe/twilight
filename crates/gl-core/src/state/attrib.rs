//! Snapshot helpers of the private fields of [`State`] for the attribute stacks (`compat/attrib_stacks.rs`; TS
//! `registerCoreAttribGroups` copies `enables` and `hints` whole).

use super::State;
use crate::types::GLenum;

impl State {
    /// Every capability of [`super::CAPS`] (the TS `enables` set, in table order).
    pub(crate) fn enables_snapshot(&self) -> Vec<bool> {
        self.enables.to_vec()
    }

    /// Restores [`State::enables_snapshot`].
    pub(crate) fn restore_enables(&mut self, saved: &[bool]) {
        for (d, s) in self.enables.iter_mut().zip(saved) {
            *d = *s;
        }
    }

    /// The mode of every hint target (the TS `hints` map).
    pub(crate) fn hints_snapshot(&self) -> Vec<GLenum> {
        self.hints.to_vec()
    }

    /// Restores [`State::hints_snapshot`].
    pub(crate) fn restore_hints(&mut self, saved: &[GLenum]) {
        for (d, s) in self.hints.iter_mut().zip(saved) {
            *d = *s;
        }
    }
}
