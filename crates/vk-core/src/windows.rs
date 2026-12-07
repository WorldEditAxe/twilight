//! 64-bit indexing: buffers and binding ranges larger than one WebGPU buffer or binding can hold.
//!
//! WebGPU limits what one buffer (`maxBufferSize`) and one storage binding (`maxStorageBufferBindingSize`) can be, and its shaders
//! index in 32 bits. A `VkBuffer` of several GiB, and a storage descriptor whose range is several GiB (what
//! `shaderBuffer64BitIndexing`, `VK_EXT_shader_64bit_indexing`, lets a shader address), are held in two levels:
//!
//! - A buffer of more than `segment` bytes would be several WebGPU buffers, its **segments**. A buffer is one WebGPU buffer here (at most
//!   the adapter's `maxBufferSize`, which the device reports), so a range is always in segment 0: the geometry keeps the notion for
//!   adapters whose buffers are smaller than their bindings' sum.
//! - A storage binding of more than `single` bytes (or one whose range crosses the end of a segment) is bound as several
//!   **windows**, each a binding of the pipeline's own: the buffer is cut into a grid of windows of `window` bytes starting at its first
//!   byte (window `g` is bytes `[g * window, (g + 1) * window)`), and the range is spread over the windows it touches. `window` divides
//!   `segment`, so a window is always inside one segment. The shader declares one variable per window and its accessors choose the
//!   window from the 64-bit element position (`vk_shader::link::declare_windowed_raw`); the state record of the binding has the number
//!   of words of the range and where the range starts in its first window (the *phase*), so the bounds checks use the true size.
//!
//! The grid starts at the buffer's first byte, not at the descriptor's offset: the bind offsets of the windows are multiples of the
//! window size, which is a multiple of 256 (`minStorageBufferOffsetAlignment`), whatever offset the descriptor has.
//!
//! The geometry is derived from the adapter's limits. It can be made smaller for tests, to exercise a many-window device on a small
//! machine: the environment variable [`WINDOW_ENV`] is read when a device is created (a test knob, not a feature: it makes the device
//! behave as if the adapter's binding limit were that many bytes) and [`SEGMENT_ENV`] likewise for the buffer limit.

use gpu::Limits;

/// Test knob: the size in bytes of a storage binding and of a window (rounded down to a multiple of 256, at most what the adapter gives).
pub const WINDOW_ENV: &str = "VK_TWILIGHT_WINDOW_BYTES";

/// Test knob: the number of windows in a segment (a buffer of more windows than this is several WebGPU buffers).
pub const SEGMENT_ENV: &str = "VK_TWILIGHT_SEGMENT_WINDOWS";

/// The smallest window: the alignment WebGPU guarantees for the offsets of storage bindings.
pub const MIN_WINDOW: u64 = 256;

/// The most bytes a window-spread binding can hold: its words are counted in 32 bits (the state record has the count, and the window
/// choice does its arithmetic on 32-bit words and a 32-bit phase), so it is `2^32 - 1` words.
pub const MAX_RANGE_BYTES: u64 = (u32::MAX as u64 - 1) * 4;

/// The geometry of the device's windows and segments (see the module's documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// The most a single WebGPU storage binding holds (the adapter's `maxStorageBufferBindingSize` and `maxBufferSize`, or the test knob): a
    /// range of more bytes is spread over windows.
    pub single: u64,
    /// The size of a window: a multiple of 256, at most `single`.
    pub window: u64,
    /// The size of a segment: a multiple of `window`. A buffer of more bytes is several WebGPU buffers.
    pub segment: u64,
}

impl Geometry {
    /// The geometry of an adapter with `limits`, the knobs applied (`window_knob`: bytes, `segment_knob`: windows in a segment).
    pub fn resolve(limits: &Limits, window_knob: Option<u64>, segment_knob: Option<u64>) -> Geometry {
        let adapter = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size).max(MIN_WINDOW);
        let single = match window_knob {
            Some(w) => w.clamp(MIN_WINDOW, adapter),
            None => adapter,
        };
        let window = (single & !(MIN_WINDOW - 1)).max(MIN_WINDOW);
        let single = single.max(window);
        // (A segment is the largest buffer the adapter makes, in whole windows; at least one.)
        let fit = (limits.max_buffer_size / window).max(1);
        let windows = match segment_knob {
            Some(m) => m.clamp(1, fit),
            None => fit,
        };
        Geometry { single, window, segment: window * windows }
    }

    /// The geometry of an adapter with `limits`, with the knobs [`WINDOW_ENV`] and [`SEGMENT_ENV`] read from the environment.
    pub fn from_env(limits: &Limits) -> Geometry {
        let read = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&v| v > 0);
        let mut g = Geometry::resolve(limits, read(WINDOW_ENV), read(SEGMENT_ENV));
        // (A test knob: buffers of pieces smaller than a window, so that small buffers of the CTS are in several.)
        if let Some(bytes) = read("VK_TWILIGHT_PIECE_BYTES") {
            g.segment = bytes.next_multiple_of(256);
            g.single = g.single.min(g.segment);
            g.window = g.window.min(g.segment);
        }
        g
    }

    /// The number of WebGPU buffers (segments) of a buffer of `bytes` bytes.
    pub fn segment_count(&self, bytes: u64) -> u64 {
        bytes.div_ceil(self.segment).max(1)
    }

    /// The segment bytes `[offset, offset + len)` of a buffer are in, when they are all in one.
    pub fn segment_of(&self, offset: u64, len: u64) -> Option<u64> {
        let first = offset / self.segment;
        (len == 0 || (offset + len - 1) / self.segment == first).then_some(first)
    }

    /// Where a binding of bytes `[offset, offset + len)` of a buffer of `buffer_bytes` bytes has to be spread over windows rather than
    /// bound as one: `None` when one WebGPU binding holds it.
    pub fn spread(&self, offset: u64, len: u64) -> bool {
        len > self.single || self.segment_of(offset, len).is_none()
    }

    /// The windows a range of bytes `[offset, offset + len)` of a buffer is spread over (`len` and `offset` multiples of 4, the range
    /// within the buffer). `None` when it is too long for the 32-bit word counts.
    pub fn plan(&self, offset: u64, len: u64) -> Option<RangePlan> {
        let first = offset / self.window;
        let phase = offset - first * self.window;
        if phase / 4 + len / 4 > u64::from(u32::MAX) - 1 {
            return None;
        }
        let count = (phase + len).div_ceil(self.window).max(1);
        Some(RangePlan { first, phase, count: u32::try_from(count).ok()?, len })
    }

    /// What `windows` bindings hold of a range of bytes `[offset, offset + len)` of a buffer (`offset` a multiple of 4): the plan of the
    /// windows that are bound (at most `windows` of them) and the bytes of the range they hold, all of it or the part before the end of
    /// the last window (a range longer than that, or than the words a 32-bit count holds, reads zeros and writes nothing past it). The bind
    /// group and the descriptor's state record take it from here, so they agree.
    pub fn cover(&self, offset: u64, len: u64, windows: u32) -> (RangePlan, u64) {
        let phase = offset % self.window;
        let most = (u64::from(windows.max(1)) * self.window).min(MAX_RANGE_BYTES + phase).saturating_sub(phase) & !3;
        let len = len.min(most);
        let plan = self.plan(offset, len).unwrap_or(RangePlan { first: offset / self.window, phase, count: 1, len: 0 });
        (plan, len)
    }

    /// The WebGPU binding of window `k` of `plan` (in a buffer whose segment `i` is the buffer `segments[i]`): the segment, the offset in it
    /// and the size. The last window is as long as the range reaches.
    pub fn window(&self, plan: &RangePlan, k: u32) -> WindowBinding {
        let grid = (plan.first + u64::from(k)) * self.window;
        let segment = grid / self.segment;
        let end = plan.first * self.window + plan.phase + plan.len;
        let size = (grid + self.window).min(end) - grid;
        WindowBinding { segment: segment as usize, offset: grid - segment * self.segment, size: size.max(4) }
    }
}

/// How a range of a buffer is spread over windows (see [`Geometry::plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RangePlan {
    /// The grid window the range starts in.
    pub first: u64,
    /// The bytes of the first window before the range starts.
    pub phase: u64,
    /// The windows the range touches.
    pub count: u32,
    /// The bytes of the range.
    pub len: u64,
}

/// The WebGPU binding of one window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowBinding {
    /// The segment of the buffer the window is in.
    pub segment: usize,
    /// Its offset in the segment (a multiple of the window size, so of 256).
    pub offset: u64,
    /// Its size in bytes.
    pub size: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(binding: u64, buffer: u64) -> Limits {
        Limits { max_storage_buffer_binding_size: binding, max_buffer_size: buffer, ..Limits::default() }
    }

    #[test]
    fn the_window_is_the_binding_limit_in_whole_alignments() {
        let g = Geometry::resolve(&limits(0x7fff_fffc, 1 << 40), None, None);
        assert_eq!(g.single, 0x7fff_fffc);
        assert_eq!(g.window, 0x7fff_ff00);
        assert_eq!(g.window % 256, 0);
        assert_eq!(g.segment % g.window, 0);
        assert!(g.segment <= 1 << 40);
        // (A buffer limit below the binding limit is the binding's.)
        let g = Geometry::resolve(&limits(1 << 30, 1 << 28), None, None);
        assert_eq!((g.single, g.window, g.segment), (1 << 28, 1 << 28, 1 << 28));
    }

    #[test]
    fn the_knobs_make_the_device_smaller_never_larger() {
        let l = limits(1 << 30, 1 << 40);
        let g = Geometry::resolve(&l, Some(65536), Some(4));
        assert_eq!((g.single, g.window, g.segment), (65536, 65536, 4 * 65536));
        // A window that is not a multiple of 256 keeps the binding size, and a window in whole alignments.
        let g = Geometry::resolve(&l, Some(65536 + 100), None);
        assert_eq!((g.single, g.window), (65536 + 100, 65536));
        // More than the adapter gives is what it gives.
        assert_eq!(Geometry::resolve(&l, Some(1 << 40), None).single, 1 << 30);
        // The smallest window is the alignment.
        assert_eq!(Geometry::resolve(&l, Some(7), Some(0)).window, 256);
        // Segments are at most what the adapter's buffer holds.
        let g = Geometry::resolve(&limits(1 << 20, 1 << 22), Some(1 << 20), Some(1000));
        assert_eq!(g.segment, 1 << 22);
    }

    fn tiny() -> Geometry {
        // Windows of 1 KiB, segments of 4 windows.
        Geometry::resolve(&limits(1 << 20, 1 << 30), Some(1024), Some(4))
    }

    #[test]
    fn a_range_is_spread_over_the_windows_it_touches() {
        let g = tiny();
        assert!(!g.spread(0, 1024));
        assert!(g.spread(0, 1028));
        assert!(!g.spread(4096, 1024), "a range inside the second segment");
        assert!(g.spread(4096 - 512, 1024), "a range that crosses the end of a segment");
        let p = g.plan(0, 1028).unwrap();
        assert_eq!((p.first, p.phase, p.count), (0, 0, 2));
        // A range that starts inside a window: the windows are the grid's, the phase is how far in it starts.
        let p = g.plan(3000, 3000).unwrap();
        assert_eq!((p.first, p.phase, p.count), (2, 952, 4));
        // (The range ends at byte 6000, in window 5: windows 2 to 5.)
        let w: Vec<_> = (0..p.count).map(|k| g.window(&p, k)).collect();
        assert_eq!(w[0], WindowBinding { segment: 0, offset: 2048, size: 1024 });
        assert_eq!(w[1], WindowBinding { segment: 0, offset: 3072, size: 1024 });
        assert_eq!(w[2], WindowBinding { segment: 1, offset: 0, size: 1024 });
        assert_eq!(w[3], WindowBinding { segment: 1, offset: 1024, size: 6000 - 5120 });
        // The windows cover the range exactly: the first starts at or before it, the last ends where it does.
        let covered: u64 = w.iter().map(|w| w.size).sum();
        assert_eq!(covered, p.phase + p.len);
    }

    #[test]
    fn the_bind_offsets_of_the_windows_are_aligned_whatever_the_range_offset() {
        let g = Geometry::resolve(&limits(0x7fff_fffc, 1 << 40), None, None);
        for offset in [0u64, 4, 256, 260, 0x1234_5678 & !3, 5 << 30] {
            let p = g.plan(offset, 8 << 30).unwrap();
            for k in 0..p.count {
                let w = g.window(&p, k);
                assert_eq!(w.offset % 256, 0, "offset {offset} window {k}");
                assert!(w.size <= g.window && w.size >= 4);
            }
            assert_eq!(p.count as u64, (p.phase + p.len).div_ceil(g.window));
        }
    }

    #[test]
    fn a_range_of_more_than_32_bit_words_has_no_plan() {
        let g = tiny();
        assert!(g.plan(0, MAX_RANGE_BYTES).is_some());
        assert!(g.plan(0, MAX_RANGE_BYTES + 8).is_none());
        // The phase counts too (a range that starts at a window of the grid has none).
        assert!(g.plan(1024, MAX_RANGE_BYTES).is_some());
        assert!(g.plan(1024 + 8, MAX_RANGE_BYTES).is_none());
    }

    #[test]
    fn the_windows_bound_cover_what_they_can_of_a_range() {
        let g = tiny();
        // All of a range that fits the windows.
        let (p, len) = g.cover(3000, 3000, 4);
        assert_eq!((p.first, p.phase, p.count, len), (2, 952, 4, 3000));
        // A range longer than the windows: the part before the end of the last one.
        let (p, len) = g.cover(3000, 10_000, 2);
        assert_eq!((p.count, len), (2, 2 * 1024 - 952));
        // (One window, starting at the grid.)
        assert_eq!(g.cover(0, 4096, 1).1, 1024);
        // An empty range binds the window it starts in.
        let (p, len) = g.cover(512, 0, 3);
        assert_eq!((p.count, len), (1, 0));
    }

    #[test]
    fn the_segment_of_a_range() {
        let g = tiny();
        assert_eq!(g.segment_count(1), 1);
        assert_eq!(g.segment_count(4096), 1);
        assert_eq!(g.segment_count(4097), 2);
        assert_eq!(g.segment_of(4096, 4096), Some(1));
        assert_eq!(g.segment_of(4000, 200), None);
    }
}
