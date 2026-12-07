//! The GL scenarios of part 2, one module per emulation family.

use super::harness::Scenario;

mod basic;
mod gs_tess;
mod misc;
mod redirects;
mod stages;

pub fn all() -> Vec<Scenario> {
    let mut v = Vec::new();
    v.extend(basic::scenarios());
    v.extend(stages::scenarios());
    v.extend(redirects::scenarios());
    v.extend(misc::scenarios());
    v
}
