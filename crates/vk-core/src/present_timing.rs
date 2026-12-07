//! Presentation timing (`VK_EXT_present_timing`, and the queries of `VK_GOOGLE_display_timing` over the same schedule).
//!
//! The emulator has no display, so a swapchain has a virtual one: a panel with a fixed refresh rate whose refresh
//! cycles start at the creation of the swapchain. A present is dequeued when its rendering is done (the present
//! call has read the image back by then), shown at the first refresh cycle that the order of the presents and the
//! target time the application asked for allow, and its first pixel is visible a little after the cycle starts. The
//! stages of a present are timed on the host's clock, so the application can calibrate its own clocks against them
//! (`vkGetCalibratedTimestampsKHR` reads the same clocks), and a result is there once the host's clock has passed the
//! last stage of its present, as it would be on a display.
//!
//! All times are nanoseconds of the monotonic raw clock inside this module; a result is converted to the time domain
//! the present asked for when it is reported.

use std::collections::VecDeque;
use std::sync::Mutex;

use vk_types::*;

use crate::misc_ext::host_time;
use crate::util::lock;

/// The refresh cycle of the virtual panel: 60 Hz.
pub const REFRESH_DURATION_NS: u64 = 16_666_667;
/// From the start of a refresh cycle to its first pixel being visible.
const VISIBLE_LATENCY_NS: u64 = 1_000_000;
/// From the end of the queue operations to the request being dequeued by the presentation engine.
const DEQUEUE_DELAY_NS: u64 = 20_000;

pub const PRESENT_STAGES: VkPresentStageFlagsEXT = VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT
    | VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT
    | VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT
    | VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;

/// The monotonic raw clock the schedule is kept in.
pub fn now() -> u64 {
    host_time(VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR)
}

/// The time domains a swapchain reports in, with the ids that name them (stable for the life of the swapchain). The
/// first is the one a present falls back to when it names an id that is not one of these.
pub fn time_domains() -> Vec<(VkTimeDomainKHR, u64)> {
    let mut out = vec![(VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT, 1), (VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT, 2)];
    for (i, d) in crate::misc_ext::time_domains().into_iter().filter(|d| !matches!(*d, VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT | VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT)).enumerate() {
        out.push((d, 3 + i as u64));
    }
    out
}

/// How far the clock of `domain` is from the schedule's clock now (the two are read together). `device` is the offset of the
/// device's domain where that is the GPU's clock ([`crate::misc_ext::device_clock_offset`]).
fn domain_offset(domain: VkTimeDomainKHR, device: Option<i128>) -> i128 {
    if matches!(domain, VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT | VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT | VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR) {
        return 0;
    }
    if let (VK_TIME_DOMAIN_DEVICE_KHR, Some(o)) = (domain, device) {
        return o;
    }
    let raw = now();
    host_time(domain) as i128 - raw as i128
}

/// What a present asks of the timing (`VkPresentTimingInfoEXT`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub flags: VkPresentTimingInfoFlagsEXT,
    pub target_time: u64,
    pub time_domain_id: u64,
    pub stage_queries: VkPresentStageFlagsEXT,
    pub target_stage: VkPresentStageFlagsEXT,
    pub present_id: u64,
    /// `VkPresentTimeGOOGLE`: the id and the time (in `CLOCK_MONOTONIC`) of a present of `VK_GOOGLE_display_timing`.
    pub google: Option<(u32, u64)>,
}

impl Request {
    pub fn from_vk(i: &VkPresentTimingInfoEXT, present_id: u64) -> Request {
        Request {
            flags: i.flags,
            target_time: i.targetTime,
            time_domain_id: i.timeDomainId,
            stage_queries: i.presentStageQueries & PRESENT_STAGES,
            target_stage: i.targetTimeDomainPresentStage,
            present_id,
            google: None,
        }
    }
}

/// The times of the stages of one present, on the schedule's clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stages {
    pub queue_end: u64,
    pub dequeued: u64,
    pub first_pixel_out: u64,
    pub first_pixel_visible: u64,
}

impl Stages {
    fn get(&self, stage: VkPresentStageFlagsEXT) -> u64 {
        match stage {
            VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT => self.queue_end,
            VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT => self.dequeued,
            VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT => self.first_pixel_out,
            _ => self.first_pixel_visible,
        }
    }
}

struct Record {
    present_id: u64,
    target_time: u64,
    domain: VkTimeDomainKHR,
    domain_id: u64,
    stages: Stages,
    queried: VkPresentStageFlagsEXT,
}

/// A record the application can read (`VkPastPresentationTimingEXT`).
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub present_id: u64,
    pub target_time: u64,
    pub domain: VkTimeDomainKHR,
    pub domain_id: u64,
    /// (stage, time in the domain), one for each queried stage, in the order of the stage bits.
    pub stages: Vec<(VkPresentStageFlagsEXT, u64)>,
}

/// A record of `VK_GOOGLE_display_timing` (`VkPastPresentationTimingGOOGLE`), on the schedule's clock.
struct GoogleRecord {
    present_id: u32,
    desired: u64,
    actual: u64,
    earliest: u64,
    margin: u64,
}

struct State {
    queue_size: u32,
    /// Slots taken by records the application has not read yet.
    records: VecDeque<Record>,
    google: VecDeque<GoogleRecord>,
    /// The stages of the last present of the swapchain.
    last: Option<Stages>,
}

pub struct Timing {
    /// Where the refresh cycles of the virtual panel start.
    epoch: u64,
    state: Mutex<State>,
    /// The device whose time domain the results may be asked in (its timestamps may be the GPU's clock).
    device: Option<std::sync::Weak<crate::device::Device>>,
}

impl Timing {
    pub fn new() -> Timing {
        Timing { epoch: now(), state: Mutex::new(State { queue_size: 0, records: VecDeque::new(), google: VecDeque::new(), last: None }), device: None }
    }

    /// The timing of a swapchain of `dev`.
    pub fn for_device(dev: &std::sync::Arc<crate::device::Device>) -> Timing {
        Timing { device: Some(std::sync::Arc::downgrade(dev)), ..Timing::new() }
    }

    /// The offset of the device's time domain (see [`domain_offset`]), when it is asked for.
    fn device_offset(&self, domain: VkTimeDomainKHR) -> Option<i128> {
        if domain != VK_TIME_DOMAIN_DEVICE_KHR {
            return None;
        }
        self.device.as_ref()?.upgrade().and_then(|d| crate::misc_ext::device_clock_offset(&d))
    }

    /// `vkSetSwapchainPresentTimingQueueSizeEXT`: `VK_NOT_READY` (and nothing changes) when more results than fit are waiting.
    pub fn set_queue_size(&self, size: u32) -> VkResult {
        let mut st = lock(&self.state);
        if (size as usize) < st.records.len() {
            return VK_NOT_READY;
        }
        st.queue_size = size;
        VK_SUCCESS
    }

    /// Whether a present with `req` has a slot for its results (it needs none when it asks for no stage).
    pub fn check_slot(&self, req: &Request) -> VkResult {
        if req.stage_queries & PRESENT_STAGES == 0 {
            return VK_SUCCESS;
        }
        let st = lock(&self.state);
        if st.records.len() >= st.queue_size as usize {
            VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT
        } else {
            VK_SUCCESS
        }
    }

    /// The first refresh cycle that starts at or after `t`.
    fn cycle_at_or_after(&self, t: u64) -> u64 {
        self.epoch + t.saturating_sub(self.epoch).div_ceil(REFRESH_DURATION_NS) * REFRESH_DURATION_NS
    }

    /// The refresh cycle that starts nearest to `t`.
    fn cycle_nearest(&self, t: u64) -> u64 {
        self.epoch + ((t.saturating_sub(self.epoch) + REFRESH_DURATION_NS / 2) / REFRESH_DURATION_NS) * REFRESH_DURATION_NS
    }

    /// Times a present whose rendering was done at `ready` on a swapchain presenting in `mode`, and keeps its results
    /// (when it asks for any).
    pub fn schedule(&self, mode: VkPresentModeKHR, req: &Request, ready: u64) -> Result<Stages, VkResult> {
        let domains = time_domains();
        // (A present of the Google extension names its time on `CLOCK_MONOTONIC`, for the first pixel to be visible.)
        let req = &match req.google {
            Some((_, desired)) if req.target_time == 0 => Request { target_time: desired, flags: 0, time_domain_id: domains.iter().find(|d| d.0 == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR).map_or(0, |d| d.1), ..*req },
            _ => *req,
        };
        let (domain, domain_id) = domains.iter().copied().find(|d| d.1 == req.time_domain_id).unwrap_or(domains[0]);
        let mut st = lock(&self.state);
        let queried = req.stage_queries & PRESENT_STAGES;
        if queried != 0 && st.records.len() >= st.queue_size as usize {
            return Err(VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT);
        }
        let last = st.last;
        let queue_end = ready.max(last.map_or(0, |l| l.queue_end + 1));
        let dequeued = (queue_end + DEQUEUE_DELAY_NS).max(last.map_or(0, |l| l.dequeued + 1));
        // The stage the target time is for: the application names one of the stages in the domain of the stages, the
        // other domains are of the image becoming visible.
        let stage = if domain == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT && req.target_stage != 0 { req.target_stage } else { VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT };
        // The target as a time of the schedule's clock; the first refresh cycle of the stage's own time.
        let want_out = if req.target_time == 0 {
            0
        } else {
            let target = if req.flags & VK_PRESENT_TIMING_INFO_PRESENT_AT_RELATIVE_TIME_BIT_EXT != 0 {
                last.map_or(ready, |l| l.get(stage)) as i128 + req.target_time as i128
            } else {
                req.target_time as i128 - domain_offset(domain, self.device_offset(domain))
            };
            let target = target.max(0) as u64;
            match stage {
                VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT => target.saturating_sub(VISIBLE_LATENCY_NS),
                _ => target,
            }
        };
        let floor = last.map_or(0, |l| l.first_pixel_out);
        // The cycle the present is shown in when nothing is asked for but to be shown.
        let next_out = |from: u64| -> u64 {
            if mode == VK_PRESENT_MODE_IMMEDIATE_KHR {
                // No wait for the refresh: the image is scanned out where it is.
                from.max(floor + 1)
            } else {
                self.cycle_at_or_after(from.max(floor + REFRESH_DURATION_NS))
            }
        };
        let earliest_out = next_out(dequeued);
        let out = if want_out == 0 {
            earliest_out
        } else if mode == VK_PRESENT_MODE_IMMEDIATE_KHR {
            next_out(dequeued.max(want_out))
        } else if req.flags & VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT != 0 {
            earliest_out.max(self.cycle_nearest(want_out))
        } else {
            earliest_out.max(self.cycle_at_or_after(want_out))
        };
        let stages = Stages { queue_end, dequeued, first_pixel_out: out, first_pixel_visible: out + VISIBLE_LATENCY_NS };
        st.last = Some(stages);
        if queried != 0 {
            st.records.push_back(Record { present_id: req.present_id, target_time: req.target_time, domain, domain_id, stages, queried });
        }
        if let Some((id, desired)) = req.google {
            let earliest = earliest_out + VISIBLE_LATENCY_NS;
            st.google.push_back(GoogleRecord { present_id: id, desired, actual: stages.first_pixel_visible, earliest, margin: earliest.saturating_sub(queue_end) });
        }
        Ok(stages)
    }

    /// The results that are there (the last stage of their present has passed), in the order of the presents.
    pub fn done(&self) -> Vec<Report> {
        let raw = now();
        let st = lock(&self.state);
        let mut out = Vec::new();
        for r in st.records.iter() {
            if r.stages.first_pixel_visible > raw {
                break;
            }
            let offset = domain_offset(r.domain, self.device_offset(r.domain));
            let stages = (0..4)
                .map(|b| 1u32 << b)
                .filter(|b| r.queried & b != 0)
                .map(|b| (b, (r.stages.get(b) as i128 + offset).max(1) as u64))
                .collect();
            out.push(Report { present_id: r.present_id, target_time: r.target_time, domain: r.domain, domain_id: r.domain_id, stages });
        }
        out
    }

    /// The `VK_GOOGLE_display_timing` results that are there, in the order of the presents, as `VkPastPresentationTimingGOOGLE`
    /// values in `CLOCK_MONOTONIC` (they are taken: the next call has the ones after them).
    pub fn take_google(&self, max: Option<usize>) -> (Vec<VkPastPresentationTimingGOOGLE>, bool) {
        let raw = now();
        let offset = domain_offset(VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, None);
        let mut st = lock(&self.state);
        let ready = st.google.iter().take_while(|g| g.actual <= raw).count();
        let n = max.map_or(ready, |m| m.min(ready));
        let conv = |t: u64| (t as i128 + offset).max(1) as u64;
        let out = st
            .google
            .iter()
            .take(n)
            .map(|g| VkPastPresentationTimingGOOGLE {
                presentID: g.present_id,
                desiredPresentTime: g.desired,
                actualPresentTime: conv(g.actual),
                earliestPresentTime: conv(g.earliest),
                presentMargin: g.margin,
            })
            .collect();
        if max.is_some() {
            st.google.drain(..n);
        }
        (out, n < ready)
    }

    /// Frees the slots of the first `n` results (the application has them).
    pub fn release(&self, n: usize) {
        let mut st = lock(&self.state);
        for _ in 0..n.min(st.records.len()) {
            st.records.pop_front();
        }
    }

    /// The times of the last present.
    pub fn last(&self) -> Option<Stages> {
        lock(&self.state).last
    }
}

impl Default for Timing {
    fn default() -> Timing {
        Timing::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(stages: VkPresentStageFlagsEXT) -> Request {
        Request { stage_queries: stages, time_domain_id: 1, ..Default::default() }
    }

    #[test]
    fn a_present_needs_a_slot_for_its_results() {
        let t = Timing::new();
        let r = req(VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT);
        assert_eq!(t.check_slot(&r), VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT);
        assert_eq!(t.set_queue_size(2), VK_SUCCESS);
        assert!(t.schedule(VK_PRESENT_MODE_FIFO_KHR, &r, now()).is_ok());
        assert!(t.schedule(VK_PRESENT_MODE_FIFO_KHR, &r, now()).is_ok());
        assert_eq!(t.check_slot(&r), VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT);
        assert_eq!(t.schedule(VK_PRESENT_MODE_FIFO_KHR, &r, now()).err(), Some(VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT));
        // (A present that asks for no stage takes no slot.)
        assert_eq!(t.check_slot(&req(0)), VK_SUCCESS);
        assert_eq!(t.set_queue_size(1), VK_NOT_READY);
        t.release(1);
        assert_eq!(t.set_queue_size(1), VK_SUCCESS);
    }

    #[test]
    fn stages_are_ordered_and_a_cycle_apart_in_fifo() {
        let t = Timing::new();
        t.set_queue_size(8);
        let a = t.schedule(VK_PRESENT_MODE_FIFO_KHR, &req(PRESENT_STAGES), now()).unwrap();
        let b = t.schedule(VK_PRESENT_MODE_FIFO_KHR, &req(PRESENT_STAGES), now()).unwrap();
        assert!(a.queue_end <= a.dequeued && a.dequeued <= a.first_pixel_out && a.first_pixel_out < a.first_pixel_visible);
        assert_eq!(b.first_pixel_out - a.first_pixel_out, REFRESH_DURATION_NS);
        assert!(b.queue_end > a.queue_end && b.first_pixel_visible > a.first_pixel_visible);
    }

    #[test]
    fn a_target_time_is_not_shown_before() {
        let t = Timing::new();
        t.set_queue_size(8);
        let ready = now();
        let target = ready + 5 * REFRESH_DURATION_NS + 123;
        let r = Request { target_time: target, target_stage: VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT, ..req(PRESENT_STAGES) };
        let s = t.schedule(VK_PRESENT_MODE_FIFO_KHR, &r, ready).unwrap();
        assert!(s.first_pixel_visible >= target);
        assert!(s.first_pixel_visible - target < REFRESH_DURATION_NS);
        // Relative to the present before: the same target again, a time later.
        let r2 = Request { flags: VK_PRESENT_TIMING_INFO_PRESENT_AT_RELATIVE_TIME_BIT_EXT, target_time: 2 * REFRESH_DURATION_NS, ..req(PRESENT_STAGES) };
        let s2 = t.schedule(VK_PRESENT_MODE_FIFO_KHR, &r2, ready).unwrap();
        assert!(s2.first_pixel_visible >= s.first_pixel_visible + 2 * REFRESH_DURATION_NS);
    }

    #[test]
    fn results_are_there_once_the_time_has_passed() {
        let t = Timing::new();
        t.set_queue_size(4);
        let r = Request { present_id: 9, ..req(VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT | VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT) };
        let s = t.schedule(VK_PRESENT_MODE_FIFO_KHR, &r, now()).unwrap();
        // The cycle after the present has not started yet, or only just.
        while now() < s.first_pixel_visible {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let done = t.done();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].present_id, 9);
        assert_eq!(done[0].stages.iter().map(|s| s.0).collect::<Vec<_>>(), vec![VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT, VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT]);
        t.release(1);
        assert!(t.done().is_empty());
    }
}
