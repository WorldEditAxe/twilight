//! The guest's presenter: the frames of the application's windows go to X11 (Xlib and xcb surfaces) and Wayland.
//!
//! The window system code is C++ and shared with the GL front ends (`native/`: `present.cpp`), in a library for each
//! system that the driver opens when the first frame is presented to a window of that system. The driver itself needs
//! neither libX11 nor libwayland-client, and a program that presents to no window, or to one of the other system, loads
//! neither. The libraries are installed beside the driver (`libvulkan_twilight_x11.so`, `libvulkan_twilight_wayland.so`);
//! without one the frames for its windows are dropped, as they are with no presenter at all (`Swapchain::last_frame` has them).

use std::borrow::Cow;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use vk_core::vk_types::*;
use vk_core::wsi::{set_presenter, Frame, Presenter, Surface, SurfaceKind};

pub(crate) fn install() {
    set_presenter(Some(Arc::new(Windows { display: vk_core::wsi::presenter(), ..Default::default() })));
}

type PutXlib = unsafe extern "C" fn(*mut c_void, u64, *const u8, c_int, c_int) -> c_int;
type ForgetXlib = unsafe extern "C" fn(*mut c_void, u64);
type PutXcb = unsafe extern "C" fn(*mut c_void, u32, *const u8, c_int, c_int) -> c_int;
type ForgetXcb = unsafe extern "C" fn(*mut c_void, u32);
type PutWayland = unsafe extern "C" fn(*mut c_void, *mut c_void, *const u8, c_int, c_int, c_int, c_int) -> c_int;
type ForgetWayland = unsafe extern "C" fn(*mut c_void, *mut c_void);

/// `libvulkan_twilight_x11.so` (`native/x11.cpp`).
struct X11 {
    put_xlib: PutXlib,
    forget_xlib: ForgetXlib,
    put_xcb: PutXcb,
    forget_xcb: ForgetXcb,
}

/// `libvulkan_twilight_wayland.so` (`native/wayland.cpp`).
struct Wayland {
    put: PutWayland,
    forget: ForgetWayland,
}

#[derive(Default)]
struct Windows {
    /// The presenter of the display surfaces (`fbdev.rs`, when the framebuffer is offered as a display).
    display: Option<Arc<dyn Presenter>>,
    x11: OnceLock<Option<X11>>,
    wayland: OnceLock<Option<Wayland>>,
}

impl Windows {
    fn x11(&self) -> Option<&X11> {
        self.x11
            .get_or_init(|| {
                let lib = open("libvulkan_twilight_x11.so", "X11 windows")?;
                // SAFETY: the symbols are the exports of native/x11.cpp, with the signatures of the types above.
                unsafe {
                    Some(X11 {
                        put_xlib: symbol(lib, c"vkt_x11_put_xlib")?,
                        forget_xlib: symbol(lib, c"vkt_x11_forget_xlib")?,
                        put_xcb: symbol(lib, c"vkt_x11_put_xcb")?,
                        forget_xcb: symbol(lib, c"vkt_x11_forget_xcb")?,
                    })
                }
            })
            .as_ref()
    }

    fn wayland(&self) -> Option<&Wayland> {
        self.wayland
            .get_or_init(|| {
                let lib = open("libvulkan_twilight_wayland.so", "Wayland surfaces")?;
                // SAFETY: the symbols are the exports of native/wayland.cpp, with the signatures of the types above.
                unsafe { Some(Wayland { put: symbol(lib, c"vkt_wl_put")?, forget: symbol(lib, c"vkt_wl_forget")? }) }
            })
            .as_ref()
    }
}

impl Presenter for Windows {
    fn wants(&self, kind: &SurfaceKind) -> bool {
        match kind {
            // (The frames of a headless surface are dropped below.)
            SurfaceKind::Headless => false,
            SurfaceKind::Display { .. } => self.display.as_ref().is_some_and(|p| p.wants(kind)),
            _ => true,
        }
    }

    fn present(&self, surface: &Surface, frame: &Frame) {
        if let SurfaceKind::Display { .. } = surface.kind {
            if let Some(p) = &self.display {
                p.present(surface, frame);
            }
            return;
        }
        let (w, h) = (frame.width as c_int, frame.height as c_int);
        let pixels = bgra8(frame);
        if w <= 0 || h <= 0 || pixels.len() < w as usize * h as usize * 4 {
            return;
        }
        let px = pixels.as_ptr();
        // SAFETY (all three): `px` holds `w` x `h` pixels; the connection, display and surface are the application's, alive as
        // long as its surface is (a surface is destroyed before its window and connection), and the library copies the pixels
        // before it returns.
        match surface.kind {
            SurfaceKind::Xcb { connection, window } => {
                if let Some(x) = self.x11() {
                    unsafe { (x.put_xcb)(connection as *mut c_void, window, px, w, h) };
                }
            }
            SurfaceKind::Xlib { display, window } => {
                if let Some(x) = self.x11() {
                    unsafe { (x.put_xlib)(display as *mut c_void, window, px, w, h) };
                }
            }
            SurfaceKind::Wayland { display, surface } => {
                if let Some(wl) = self.wayland() {
                    // A queue-ordered present waits for the compositor to show the previous frame (the frame callback).
                    let interval = matches!(frame.info.present_mode, VK_PRESENT_MODE_FIFO_KHR | VK_PRESENT_MODE_FIFO_RELAXED_KHR) as c_int;
                    let alpha = (frame.info.composite_alpha != VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) as c_int;
                    unsafe { (wl.put)(display as *mut c_void, surface as *mut c_void, px, w, h, alpha, interval) };
                }
            }
            SurfaceKind::Headless | SurfaceKind::Display { .. } => {}
        }
    }

    fn forget(&self, kind: &SurfaceKind) {
        if let (SurfaceKind::Display { .. }, Some(p)) = (kind, &self.display) {
            p.forget(kind);
            return;
        }
        // (A library that was never opened has nothing for the surface.)
        // SAFETY: as in `present`.
        match *kind {
            SurfaceKind::Xcb { connection, window } => {
                if let Some(x) = self.x11.get().and_then(Option::as_ref) {
                    unsafe { (x.forget_xcb)(connection as *mut c_void, window) };
                }
            }
            SurfaceKind::Xlib { display, window } => {
                if let Some(x) = self.x11.get().and_then(Option::as_ref) {
                    unsafe { (x.forget_xlib)(display as *mut c_void, window) };
                }
            }
            SurfaceKind::Wayland { display, surface } => {
                if let Some(wl) = self.wayland.get().and_then(Option::as_ref) {
                    unsafe { (wl.forget)(display as *mut c_void, surface as *mut c_void) };
                }
            }
            SurfaceKind::Headless | SurfaceKind::Display { .. } => {}
        }
    }
}

extern "C" {
    fn dlopen(file: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

/// Opens the presenter library `name` (it stays open): beside this library, where the package puts it, else by name on the
/// loader's path. Says why not once when it cannot be (`what`: what it presents to).
fn open(name: &str, what: &str) -> Option<*mut c_void> {
    let beside = crate::dl::library_path().and_then(|p| Some(p.parent()?.join(name)));
    let mut why = None;
    for path in beside.into_iter().chain([PathBuf::from(name)]) {
        let file = CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: `file` is NUL-terminated.
        let lib = unsafe { dlopen(file.as_ptr(), RTLD_NOW) };
        if !lib.is_null() {
            return Some(lib);
        }
        // SAFETY: dlerror returns NUL-terminated text (or null) that is read at once.
        why = unsafe { dlerror().as_ref().map(|e| CStr::from_ptr(e).to_string_lossy().into_owned()) };
    }
    eprintln!("twilight vulkan: cannot present to {what}: {name} ({})", why.unwrap_or_default());
    None
}

/// The function `name` of an open library, as the function pointer type `T`.
///
/// # Safety
/// `T` must be the function pointer type of the export.
unsafe fn symbol<T: Copy>(lib: *mut c_void, name: &CStr) -> Option<T> {
    assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
    // SAFETY: `lib` is a handle from dlopen and `name` is NUL-terminated.
    let f = unsafe { dlsym(lib, name.as_ptr()) };
    if f.is_null() {
        eprintln!("twilight vulkan: the presenter library has no {}", name.to_string_lossy());
        return None;
    }
    // SAFETY: a function pointer type of the size of a pointer, which the caller says `f` is.
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&f) })
}

/// The frame as B8G8R8A8 rows (the bytes of an X11 ZPixmap of a 24-bit visual and of Wayland's XRGB8888).
fn bgra8(frame: &Frame) -> Cow<'_, [u8]> {
    let texels = |n| frame.data.chunks_exact(n);
    match frame.format {
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB => Cow::Owned(texels(4).flat_map(|p| [p[2], p[1], p[0], p[3]]).collect()),
        // Ten bits a channel, two of alpha: the top eight bits of the color, the alpha spread over its range.
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => Cow::Owned(
            texels(4)
                .flat_map(|p| {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    [(v >> 22) as u8, (v >> 12) as u8, (v >> 2) as u8, ((v >> 30) * 85) as u8]
                })
                .collect(),
        ),
        // Half floats: clamped to the range of the screen, and encoded when the color space is linear.
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            let linear = matches!(
                frame.info.color_space,
                VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
                    | VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT
                    | VK_COLOR_SPACE_BT709_LINEAR_EXT
                    | VK_COLOR_SPACE_BT2020_LINEAR_EXT
                    | VK_COLOR_SPACE_ADOBERGB_LINEAR_EXT
            );
            let channel = |p: &[u8]| {
                let v = half_to_f32(u16::from_le_bytes([p[0], p[1]])).clamp(0.0, 1.0);
                let v = if linear && v > 0.0031308 { 1.055 * v.powf(1.0 / 2.4) - 0.055 } else if linear { 12.92 * v } else { v };
                (v * 255.0 + 0.5) as u8
            };
            Cow::Owned(texels(8).flat_map(|p| [channel(&p[4..]), channel(&p[2..]), channel(&p[0..]), channel(&p[6..])]).collect())
        }
        // B8G8R8A8, UNORM or SRGB (the bytes are the encoded values either way).
        _ => Cow::Borrowed(&frame.data),
    }
}

fn half_to_f32(h: u16) -> f32 {
    let (sign, exp, frac) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let magnitude = match exp {
        0 => frac * 2f32.powi(-24),
        0x1f => if frac == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}
