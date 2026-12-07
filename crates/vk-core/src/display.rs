//! Displays (`VK_KHR_display`, `VK_KHR_get_display_properties2`, `VK_EXT_direct_mode_display`, `VK_EXT_display_surface_counter`,
//! `VK_EXT_display_control`): the screens the platform layer has, which a swapchain can fill without a window system.
//!
//! The platform registers a [`DisplayProvider`] (vk-api registers the framebuffer of the guest); without one, or with one that has no
//! screen, the extensions are not offered. A display runs in one mode and has one plane that shows the whole region of that mode: the
//! plane takes no scaling, offset or blending, so a swapchain on it is as large as the mode and the presenter writes it out as it is.

use std::ffi::CString;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use vk_types::*;

use crate::handle::np_handle;
use crate::util::lock;

/// One screen, as the platform layer describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayDesc {
    pub name: String,
    /// The visible region of the mode, in pixels.
    pub resolution: (u32, u32),
    /// The size of the screen in millimetres.
    pub size_mm: (u32, u32),
    /// The refresh rate in millihertz (the unit of `VkDisplayModeParametersKHR::refreshRate`).
    pub refresh_mhz: u32,
}

/// The screens of the platform. Implemented by the platform layer.
pub trait DisplayProvider: Send + Sync {
    fn displays(&self) -> Vec<DisplayDesc>;
}

pub struct Display {
    pub index: usize,
    pub desc: DisplayDesc,
    pub name: CString,
}

/// The mode a display runs in (its only one).
pub struct DisplayMode {
    pub display: usize,
    pub extent: (u32, u32),
    pub refresh_mhz: u32,
}

np_handle!(Display, VkDisplayKHR);
np_handle!(DisplayMode, VkDisplayModeKHR);

/// A display with its mode and the handles of both (made once: a query finds the same handles every time).
#[derive(Clone)]
pub struct Entry {
    pub display: Arc<Display>,
    pub handle: VkDisplayKHR,
    pub mode: Arc<DisplayMode>,
    pub mode_handle: VkDisplayModeKHR,
}

struct State {
    provider: Option<Arc<dyn DisplayProvider>>,
    table: Option<Arc<Vec<Entry>>>,
}

static STATE: Mutex<State> = Mutex::new(State { provider: None, table: None });

/// Registers (or removes) the provider; the displays are asked for again by the next query.
pub fn set_display_provider(p: Option<Arc<dyn DisplayProvider>>) {
    let mut s = lock(&STATE);
    s.provider = p;
    s.table = None;
}

/// The displays of the provider (asked for once per registration).
pub fn displays() -> Arc<Vec<Entry>> {
    let mut s = lock(&STATE);
    if let Some(t) = &s.table {
        return t.clone();
    }
    let descs = s.provider.as_ref().map(|p| p.displays()).unwrap_or_default();
    let table: Vec<Entry> = descs
        .into_iter()
        .enumerate()
        .map(|(index, desc)| {
            let mode = Arc::new(DisplayMode { display: index, extent: desc.resolution, refresh_mhz: desc.refresh_mhz });
            let name = CString::new(desc.name.replace('\0', "")).unwrap_or_default();
            let display = Arc::new(Display { index, desc, name });
            Entry { handle: display.clone().into_vk(), mode_handle: mode.clone().into_vk(), display, mode }
        })
        .collect();
    let table = Arc::new(table);
    s.table = Some(table.clone());
    table
}

/// Whether there is a screen (the display extensions are offered then).
pub fn available() -> bool {
    !displays().is_empty()
}

/// The entry of the display behind a handle.
pub fn entry_of(display: VkDisplayKHR) -> Option<Entry> {
    displays().iter().find(|e| e.handle == display).cloned()
}

/// The entry whose mode is behind a handle.
pub fn entry_of_mode(mode: VkDisplayModeKHR) -> Option<Entry> {
    displays().iter().find(|e| e.mode_handle == mode).cloned()
}

/// The vertical blanks since the process asked first: the counter of `VK_EXT_display_control` (the screen is refreshed at its rate
/// from then on, and the emulator has no vertical blank to count but the time that has passed).
pub fn vblank_count(refresh_mhz: u32) -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = *START.get_or_init(Instant::now);
    (start.elapsed().as_micros() * refresh_mhz as u128 / 1_000_000_000) as u64
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tests that register a provider take this: the registration is the process's.
    pub(crate) static GUARD: Mutex<()> = Mutex::new(());

    pub(crate) struct Fixed(pub Vec<DisplayDesc>);

    impl DisplayProvider for Fixed {
        fn displays(&self) -> Vec<DisplayDesc> {
            self.0.clone()
        }
    }

    pub(crate) fn screen(name: &str, w: u32, h: u32) -> DisplayDesc {
        DisplayDesc { name: name.into(), resolution: (w, h), size_mm: (w * 25 / 96, h * 25 / 96), refresh_mhz: 60_000 }
    }

    #[test]
    fn a_provider_with_a_screen_makes_the_extensions_available() {
        let _g = lock(&GUARD);
        set_display_provider(None);
        assert!(!available());
        set_display_provider(Some(Arc::new(Fixed(vec![screen("fb0", 640, 480)]))));
        assert!(available());
        let t = displays();
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].display.desc.resolution, (640, 480));
        assert_eq!(t[0].display.name.to_str(), Ok("fb0"));
        set_display_provider(None);
        assert!(!available());
    }

    #[test]
    fn a_query_finds_the_same_handles_every_time() {
        let _g = lock(&GUARD);
        set_display_provider(Some(Arc::new(Fixed(vec![screen("a", 320, 200), screen("b", 800, 600)]))));
        let first: Vec<_> = displays().iter().map(|e| (e.handle, e.mode_handle)).collect();
        let again: Vec<_> = displays().iter().map(|e| (e.handle, e.mode_handle)).collect();
        assert_eq!(first, again);
        assert_ne!(first[0].0, first[1].0);
        assert_eq!(entry_of(first[1].0).map(|e| e.display.index), Some(1));
        assert_eq!(entry_of_mode(first[0].1).map(|e| e.mode.extent), Some((320, 200)));
        assert!(entry_of(VkDisplayKHR(12345)).is_none());
        set_display_provider(None);
    }

    #[test]
    fn the_vblank_counter_does_not_go_backwards() {
        let a = vblank_count(60_000);
        std::thread::sleep(std::time::Duration::from_millis(40));
        let b = vblank_count(60_000);
        assert!(b >= a + 1, "{a} {b}");
    }
}
