//! The Vulkan C ABI of the emulator: every `vk*` entry point (generated shims over `vk_core::api`), the loader's ICD
//! interface and `vkGet*ProcAddr`. Built as a `cdylib` it is a Vulkan driver (an ICD): point a manifest at the
//! library and the loader finds it, see `README.md`.
//!
//! The driver needs a WebGPU adapter: the platform registers one with [`vk_core::adapter::set_adapter_provider`]
//! (the `dawn` feature does it for the desktop, over Dawn; the `browser` feature for the guest, over its WebGPU device, and
//! gives the frames of its windows to the X11 and Wayland libraries of `native/`).

#[cfg(feature = "browser")]
mod browser;
#[cfg(feature = "dawn")]
mod dawn;
#[cfg(any(feature = "dawn", feature = "browser"))]
mod dl;
#[cfg(target_os = "linux")]
mod fbdev;
pub mod gen;
pub mod icd;
#[cfg(feature = "browser")]
mod present;

pub use vk_core;

/// Runs once before the first command reaches the driver: registers the platform's adapter provider.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        #[cfg(feature = "dawn")]
        dawn::install();
        #[cfg(feature = "browser")]
        browser::install();
        #[cfg(target_os = "linux")]
        fbdev::install();
        // (After the framebuffer: the window presenter hands the frames of display surfaces on to the presenter it finds.)
        #[cfg(feature = "browser")]
        present::install();
    });
}
