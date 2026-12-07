//! Tests of the state a submission leaves for the next one to its queue (`VK_NV_command_buffer_inheritance`) and of the
//! viewports a secondary command buffer inherits (`VK_NV_inherited_viewport_scissor`).

#[cfg(test)]
mod tests {
    use super::super::*;

    fn viewport(width: f32) -> VkViewport {
        VkViewport { x: 0.0, y: 0.0, width, height: 4.0, minDepth: 0.0, maxDepth: 1.0 }
    }

    /// Runs a submission to the queue `queue` that sets the viewport and the push constants, and one that only looks.
    fn submissions(features: &[&'static str], queue_of_second: u64) -> (Vec<f32>, u8) {
        let (dev, _null) = crate::testutil::test_device_with(features);
        let first = [Cmd::SetViewport { first: 0, viewports: vec![viewport(3.0)], with_count: true }, Cmd::PushConstants { offset: 0, data: vec![7].into(), bank: 0 }];
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.inherit(1);
        ex.run(&first);
        ex.leave(1);
        ex.finish();
        let mut ex = Exec::new(&dev, &mut stream);
        ex.inherit(queue_of_second);
        (ex.viewports.iter().map(|v| v.width).collect(), ex.push[0])
    }

    #[test]
    fn a_secondary_that_inherits_the_viewports_has_as_many_as_it_says_and_the_values_set_before_the_count_shrank() {
        let (dev, _null) = crate::testutil::test_device_with(&[]);
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        let counted = |ex: &Exec| ex.viewports.iter().take(ex.viewport_count).map(|v| v.width).collect::<Vec<_>>();
        // (The primary sets three, narrows the count to a bogus one, and a secondary sets the first again.)
        ex.run(&[
            Cmd::SetViewport { first: 0, viewports: vec![viewport(1.0), viewport(2.0), viewport(3.0)], with_count: true },
            Cmd::SetViewport { first: 0, viewports: vec![viewport(9.0)], with_count: true },
            Cmd::SetViewport { first: 0, viewports: vec![viewport(4.0)], with_count: true },
        ]);
        assert_eq!(counted(&ex), vec![4.0]);
        ex.run(&[Cmd::InheritViewportScissor { count: 3 }]);
        assert_eq!(counted(&ex), vec![4.0, 2.0, 3.0]);
        // Setting some without a count never lowers it.
        ex.run(&[Cmd::SetViewport { first: 1, viewports: vec![viewport(5.0)], with_count: false }]);
        assert_eq!(counted(&ex), vec![4.0, 5.0, 3.0]);
        ex.finish();
    }

    #[test]
    fn a_submission_starts_from_the_state_the_last_one_to_its_queue_left() {
        assert_eq!(submissions(&["commandBufferInheritance"], 1), (vec![3.0], 7));
    }

    #[test]
    fn a_submission_to_another_queue_starts_clean() {
        assert_eq!(submissions(&["commandBufferInheritance"], 2), (Vec::new(), 0));
    }

    #[test]
    fn a_device_without_the_feature_starts_every_submission_clean() {
        assert_eq!(submissions(&[], 1), (Vec::new(), 0));
    }
}
