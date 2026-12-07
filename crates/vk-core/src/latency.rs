//! Low latency (`VK_NV_low_latency2`) on the virtual display of a swapchain.
//!
//! The application brackets the stages of a frame with markers; the swapchain keeps the time of each marker for the frames it
//! was given, and reports them back. The device has no render queue of its own to pace, so the sleep only keeps the
//! minimum interval the application asked for between two of its frames. The driver, OS-queue and GPU stages of a report are
//! those of the application's own markers (the submit stage gives the driver and OS queue, the span from the end of the submit
//! to the start of the present gives the GPU): nothing here measures them.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use vk_types::*;

use crate::present_timing::now;
use crate::util::lock;

/// The frames a swapchain remembers the markers of.
const FRAMES: usize = 64;
const MARKERS: usize = 12;

#[derive(Clone, Copy, Debug)]
struct Frame {
    present_id: u64,
    /// The time in microseconds of each marker (`VkLatencyMarkerNV`) of the frame, zero for one not set.
    times: [u64; MARKERS],
}

#[derive(Default)]
struct State {
    /// The swapchain was made for low latency mode and the mode is switched on.
    enabled: bool,
    boost: bool,
    min_interval_us: u32,
    /// The time the application was last let go of the sleep, in nanoseconds.
    last_wake: Option<u64>,
    frames: VecDeque<Frame>,
}

pub struct Latency {
    state: Mutex<State>,
}

impl Latency {
    pub fn new() -> Latency {
        Latency { state: Mutex::new(State::default()) }
    }

    /// `vkSetLatencySleepModeNV` (no info switches the mode off).
    pub fn set_sleep_mode(&self, info: Option<&VkLatencySleepModeInfoNV>) {
        let mut s = lock(&self.state);
        match info {
            Some(i) => (s.enabled, s.boost, s.min_interval_us) = (i.lowLatencyMode != 0, i.lowLatencyBoost != 0, i.minimumIntervalUs),
            None => (s.enabled, s.boost, s.min_interval_us) = (false, false, 0),
        }
    }

    /// The sleep mode: whether it is on, whether it boosts, the minimum interval.
    pub fn sleep_mode(&self) -> (bool, bool, u32) {
        let s = lock(&self.state);
        (s.enabled, s.boost, s.min_interval_us)
    }

    /// `vkLatencySleepNV`: waits until the minimum interval since the last frame's wake is over.
    pub fn sleep(&self) {
        let wait = {
            let s = lock(&self.state);
            match (s.enabled, s.last_wake) {
                (true, Some(last)) if s.min_interval_us > 0 => (last + s.min_interval_us as u64 * 1000).saturating_sub(now()),
                _ => 0,
            }
        };
        if wait > 0 {
            crate::clock::sleep(Duration::from_nanos(wait));
        }
        lock(&self.state).last_wake = Some(now());
    }

    /// `vkSetLatencyMarkerNV`.
    pub fn set_marker(&self, present_id: u64, marker: VkLatencyMarkerNV) {
        let Some(slot) = usize::try_from(marker).ok().filter(|m| *m < MARKERS) else { return };
        let t = (now() / 1000).max(1);
        let mut s = lock(&self.state);
        if !s.frames.iter().any(|f| f.present_id == present_id) {
            if s.frames.len() == FRAMES {
                s.frames.pop_front();
            }
            s.frames.push_back(Frame { present_id, times: [0; MARKERS] });
        }
        if let Some(f) = s.frames.iter_mut().find(|f| f.present_id == present_id) {
            f.times[slot] = t;
        }
    }

    /// `vkGetLatencyTimingsNV`: the frames oldest first.
    pub fn reports(&self) -> Vec<VkLatencyTimingsFrameReportNV> {
        let s = lock(&self.state);
        s.frames.iter().map(report).collect()
    }
}

fn report(f: &Frame) -> VkLatencyTimingsFrameReportNV {
    let at = |m: VkLatencyMarkerNV| f.times[m as usize];
    let (submit_start, submit_end) = (at(VK_LATENCY_MARKER_RENDERSUBMIT_START_NV), at(VK_LATENCY_MARKER_RENDERSUBMIT_END_NV));
    let (present_start, present_end) = (at(VK_LATENCY_MARKER_PRESENT_START_NV), at(VK_LATENCY_MARKER_PRESENT_END_NV));
    VkLatencyTimingsFrameReportNV {
        sType: VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV,
        pNext: std::ptr::null_mut(),
        presentID: f.present_id,
        inputSampleTimeUs: at(VK_LATENCY_MARKER_INPUT_SAMPLE_NV),
        simStartTimeUs: at(VK_LATENCY_MARKER_SIMULATION_START_NV),
        simEndTimeUs: at(VK_LATENCY_MARKER_SIMULATION_END_NV),
        renderSubmitStartTimeUs: submit_start,
        renderSubmitEndTimeUs: submit_end,
        presentStartTimeUs: present_start,
        presentEndTimeUs: present_end,
        driverStartTimeUs: submit_start,
        driverEndTimeUs: submit_end,
        osRenderQueueStartTimeUs: submit_end,
        osRenderQueueEndTimeUs: submit_end,
        gpuRenderStartTimeUs: submit_end,
        gpuRenderEndTimeUs: present_start,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_reports_the_times_of_its_markers_in_order() {
        let l = Latency::new();
        for m in [VK_LATENCY_MARKER_SIMULATION_START_NV, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV, VK_LATENCY_MARKER_PRESENT_START_NV] {
            l.set_marker(7, m);
            std::thread::sleep(Duration::from_millis(2));
        }
        l.set_marker(8, VK_LATENCY_MARKER_SIMULATION_START_NV);
        let r = l.reports();
        assert_eq!(r.iter().map(|f| f.presentID).collect::<Vec<_>>(), [7, 8]);
        let f = &r[0];
        assert!(f.simStartTimeUs > 0 && f.simStartTimeUs < f.renderSubmitStartTimeUs && f.renderSubmitStartTimeUs < f.renderSubmitEndTimeUs && f.renderSubmitEndTimeUs < f.presentStartTimeUs);
        assert_eq!((f.presentEndTimeUs, f.inputSampleTimeUs), (0, 0));
        assert_eq!((f.driverStartTimeUs, f.gpuRenderEndTimeUs), (f.renderSubmitStartTimeUs, f.presentStartTimeUs));
    }

    #[test]
    fn only_the_last_frames_are_kept() {
        let l = Latency::new();
        for id in 0..FRAMES as u64 + 5 {
            l.set_marker(id, VK_LATENCY_MARKER_PRESENT_END_NV);
        }
        let r = l.reports();
        assert_eq!((r.len(), r[0].presentID), (FRAMES, 5));
    }

    #[test]
    fn the_sleep_keeps_the_minimum_interval_between_two_frames() {
        let l = Latency::new();
        l.set_sleep_mode(Some(&VkLatencySleepModeInfoNV { sType: VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV, pNext: std::ptr::null(), lowLatencyMode: 1, lowLatencyBoost: 0, minimumIntervalUs: 20_000 }));
        l.sleep();
        let start = now();
        l.sleep();
        assert!(now() - start >= 19_000_000, "{}", now() - start);
        l.set_sleep_mode(None);
        assert_eq!(l.sleep_mode(), (false, false, 0));
    }
}
