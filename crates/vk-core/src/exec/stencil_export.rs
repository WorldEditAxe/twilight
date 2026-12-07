//! The steps a draw is made of when its fragment shader exports the stencil reference (`VK_EXT_shader_stencil_export`): WebGPU has one
//! reference for a draw and the shader one for each fragment, so each step keeps the fragments whose reference is the one the step
//! needs and discards the others (see `Exec::stencil_export_steps`).
//!
//! - A test that is always or never, with operations that keep, zero, replace or invert, acts on the bits of the stencil one by one:
//!   16 steps, one for each bit and the value it takes in the reference, each writing that one bit through the write mask.
//! - A test that compares the stored value with the reference, or operations that replace next to others that read the stored value
//!   (increment, decrement), take the reference whole: a step for each value of the bits the compare masks and the replaced bits
//!   hold, the draw's reference being that value, so that the pipeline's own test and operations are exact.
//! - A test and operations that never look at the reference (always, with keep, zero, invert, increment or decrement) are one step.

use gpu::{CompareFunction as C, StencilFaceState, StencilOperation as O};

/// The number a step that takes the reference whole has where the number of the bit it writes is: the value it takes is that of the
/// reference in its low byte, then the mask of the bits that matter.
pub(super) const WHOLE: u32 = 8;

/// The steps of a draw with the stencil test and operations of the two faces: for each, the state, the compare mask and the write
/// mask (`None`: one step, with the draw's reference).
pub(super) fn steps(faces: [(StencilFaceState, u32, u32); 2]) -> Vec<Option<(u32, u32)>> {
    let reads = |s: &StencilFaceState| !matches!(s.compare, C::Always | C::Never);
    let ops = |s: &StencilFaceState| [s.fail_op, s.depth_fail_op, s.pass_op];
    // The bits of the reference that the test compares and the operations that replace write.
    let seen = faces.iter().fold(0, |m, (s, read, write)| {
        m | if reads(s) { *read } else { 0 } | if ops(s).contains(&O::Replace) { *write } else { 0 }
    }) & 0xFF;
    if seen == 0 {
        return vec![None];
    }
    if faces.iter().all(|(s, ..)| !reads(s) && ops(s).iter().all(|o| matches!(o, O::Keep | O::Zero | O::Replace | O::Invert))) {
        return (0..8).flat_map(|bit| (0..2).map(move |value| Some((bit, value)))).collect();
    }
    (0..256).filter(|value| value & !seen == 0).map(|value| Some((WHOLE, value | seen << 8))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(compare: C, ops: [O; 3]) -> StencilFaceState {
        StencilFaceState { compare, fail_op: ops[0], depth_fail_op: ops[1], pass_op: ops[2] }
    }

    #[test]
    fn a_test_and_operations_on_single_bits_are_sixteen_steps_of_a_bit_and_its_value() {
        let f = face(C::Always, [O::Keep, O::Keep, O::Replace]);
        let s = steps([(f, 0xFF, 0xFF); 2]);
        assert_eq!(s.len(), 16);
        assert_eq!((s[0], s[1], s[15]), (Some((0, 0)), Some((0, 1)), Some((7, 1))));
    }

    #[test]
    fn a_test_and_operations_that_never_look_at_the_reference_are_one_step() {
        let f = face(C::Always, [O::Keep, O::IncrementClamp, O::DecrementWrap]);
        assert_eq!(steps([(f, 0xFF, 0xFF); 2]), vec![None]);
        // (Nor does a reference that no mask of a replace or a compare lets through.)
        let g = face(C::Greater, [O::Keep, O::Keep, O::Replace]);
        assert_eq!(steps([(g, 0, 0); 2]), vec![None]);
    }

    #[test]
    fn a_compare_of_the_stored_value_takes_the_reference_whole_in_a_step_for_each_value_of_the_bits_it_sees() {
        let g = face(C::Greater, [O::Keep, O::Replace, O::Replace]);
        let all = steps([(g, 0xFF, 0xFF); 2]);
        assert_eq!(all.len(), 256);
        assert!(all.iter().enumerate().all(|(v, s)| *s == Some((WHOLE, v as u32 | 0xFF00))));
        // A compare mask of two bits, and no replace: four values.
        let few = steps([(face(C::Greater, [O::Keep, O::Keep, O::IncrementClamp]), 0x03, 0xFF); 2]);
        assert_eq!(few, (0..4).map(|v| Some((WHOLE, v | 0x0300))).collect::<Vec<_>>());
    }

    #[test]
    fn the_faces_share_the_steps_by_the_bits_either_of_them_sees() {
        let back = face(C::Equal, [O::Keep, O::Keep, O::Keep]);
        let front = face(C::Always, [O::Keep, O::Keep, O::Keep]);
        assert_eq!(steps([(front, 0xFF, 0xFF), (back, 0x80, 0xFF)]), vec![Some((WHOLE, 0x8000)), Some((WHOLE, 0x8080))]);
    }

    #[test]
    fn a_replace_next_to_an_operation_that_reads_the_stored_value_takes_the_reference_whole_by_the_write_mask() {
        let f = face(C::Always, [O::Keep, O::IncrementWrap, O::Replace]);
        let s = steps([(f, 0xFF, 0x0F); 2]);
        assert_eq!(s.len(), 16);
        assert_eq!((s[0], s[15]), (Some((WHOLE, 0x0F00)), Some((WHOLE, 0x0F0F))));
    }
}
