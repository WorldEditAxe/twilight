//! The framebuffer of the guest (`/dev/fb0`, or the file `TWILIGHT_VK_FBDEV` names) as the display of the driver: the display
//! extensions list it as one display with the mode it runs in, and a swapchain on its plane is written into the mapped screen.
//!
//! The guest's framebuffer is a 32-bit XRGB screen that the host paints onto its canvas; the device is shared and mapped writable,
//! so the frame is drawn into the mapping and nothing has to be flushed (kernel `docs/FRAMEBUFFER.md`). On a desktop the driver
//! does not take a framebuffer on its own (it would draw over the console): the `fbdev` feature, or the variable, asks for it.

use std::ffi::{c_int, c_ulong, c_void, CString};
use std::sync::{Arc, Mutex};

use vk_core::display::{DisplayDesc, DisplayProvider};
use vk_core::wsi::{Frame, Presenter, Surface, SurfaceKind};
use vk_types::*;

/// Names another framebuffer device; its being set makes the driver offer it as a display.
const PATH_VARIABLE: &str = "TWILIGHT_VK_FBDEV";
const DEFAULT_PATH: &str = "/dev/fb0";

const FBIOGET_VSCREENINFO: c_ulong = 0x4600;
const FBIOGET_FSCREENINFO: c_ulong = 0x4602;
const O_RDONLY: c_int = 0;
const O_RDWR: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn open(path: *const std::ffi::c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

/// `struct fb_bitfield`.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bitfield {
    offset: u32,
    length: u32,
    msb_right: u32,
}

/// `struct fb_var_screeninfo`.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VarScreenInfo {
    xres: u32,
    yres: u32,
    xres_virtual: u32,
    yres_virtual: u32,
    xoffset: u32,
    yoffset: u32,
    bits_per_pixel: u32,
    grayscale: u32,
    red: Bitfield,
    green: Bitfield,
    blue: Bitfield,
    transp: Bitfield,
    nonstd: u32,
    activate: u32,
    height: u32,
    width: u32,
    accel_flags: u32,
    pixclock: u32,
    left_margin: u32,
    right_margin: u32,
    upper_margin: u32,
    lower_margin: u32,
    hsync_len: u32,
    vsync_len: u32,
    sync: u32,
    vmode: u32,
    rotate: u32,
    colorspace: u32,
    reserved: [u32; 4],
}

/// `struct fb_fix_screeninfo`.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FixScreenInfo {
    id: [u8; 16],
    smem_start: usize,
    smem_len: u32,
    kind: u32,
    type_aux: u32,
    visual: u32,
    xpanstep: u16,
    ypanstep: u16,
    ywrapstep: u16,
    line_length: u32,
    mmio_start: usize,
    mmio_len: u32,
    accel: u32,
    capabilities: u16,
    reserved: [u16; 2],
}

/// Where the channels of a 32-bit screen pixel are: the bit offsets of the red, green and blue bytes, and of the alpha byte if the
/// screen has one (the other byte is left zero).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PixelLayout {
    red: u32,
    green: u32,
    blue: u32,
    alpha: Option<u32>,
}

impl PixelLayout {
    /// The layout of a screen with 8 bits per color channel in 32 bits per pixel; `None` for any other.
    fn of(var: &VarScreenInfo) -> Option<PixelLayout> {
        let byte = |b: &Bitfield| (b.length == 8 && b.offset % 8 == 0 && b.offset <= 24).then_some(b.offset);
        let alpha = (var.transp.length == 8).then(|| byte(&var.transp)).flatten();
        let layout = PixelLayout { red: byte(&var.red)?, green: byte(&var.green)?, blue: byte(&var.blue)?, alpha };
        let mut taken = [layout.red, layout.green, layout.blue];
        taken.sort_unstable();
        (var.bits_per_pixel == 32 && taken.windows(2).all(|w| w[0] != w[1]) && alpha.is_none_or(|a| !taken.contains(&a))).then_some(layout)
    }
}

/// A half-precision float as a single-precision one.
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    f32::from_bits(match (exp, man) {
        (0, 0) => sign,
        (0, mut m) => {
            // (A subnormal: the mantissa is shifted up until its leading bit is the implicit one.)
            let mut e = 127 - 15 + 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7fc0_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    })
}

/// The 8-bit channel of a color in 0..1 (a value outside it is clamped).
fn unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// How many bytes a pixel of a swapchain `format` takes in a frame, if the screen can show the format.
fn pixel_size(format: VkFormat) -> Option<usize> {
    match format {
        VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB | VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A2B10G10R10_UNORM_PACK32 => Some(4),
        VK_FORMAT_R16G16B16A16_SFLOAT => Some(8),
        _ => None,
    }
}

/// The 8-bit red, green and blue of a pixel of a frame of `format` (`px` has `pixel_size` bytes).
fn rgb(format: VkFormat, px: &[u8]) -> [u8; 3] {
    match format {
        VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB => [px[2], px[1], px[0]],
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            [((v & 0x3ff) >> 2) as u8, (((v >> 10) & 0x3ff) >> 2) as u8, (((v >> 20) & 0x3ff) >> 2) as u8]
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            let c = |i: usize| unorm8(half_to_f32(u16::from_le_bytes([px[2 * i], px[2 * i + 1]])));
            [c(0), c(1), c(2)]
        }
        _ => [px[0], px[1], px[2]],
    }
}

/// Converts one row of a frame to the pixels of the screen; the screen is opaque (a screen with an alpha byte gets 255).
fn convert_row(format: VkFormat, src: &[u8], layout: PixelLayout, dst: &mut [u8]) {
    let Some(size) = pixel_size(format) else { return };
    for (px, out) in src.chunks_exact(size).zip(dst.chunks_exact_mut(4)) {
        let [r, g, b] = rgb(format, px);
        let v = (r as u32) << layout.red | (g as u32) << layout.green | (b as u32) << layout.blue | layout.alpha.map_or(0, |a| 0xff << a);
        out.copy_from_slice(&v.to_le_bytes());
    }
}

fn path() -> String {
    std::env::var(PATH_VARIABLE).ok().filter(|p| !p.is_empty()).unwrap_or_else(|| DEFAULT_PATH.to_string())
}

/// An open framebuffer device with its screen mapped.
struct Screen {
    fd: c_int,
    map: *mut c_void,
    len: usize,
}

// SAFETY: the mapping and the descriptor belong to the struct alone; they are used under the mutex of `SCREEN`.
unsafe impl Send for Screen {}

impl Drop for Screen {
    fn drop(&mut self) {
        // SAFETY: the mapping and the descriptor were made by `Screen::open`.
        unsafe {
            munmap(self.map, self.len);
            close(self.fd);
        }
    }
}

fn var_of(fd: c_int) -> Option<VarScreenInfo> {
    let mut var = VarScreenInfo::default();
    // SAFETY: the request fills a `fb_var_screeninfo`.
    (unsafe { ioctl(fd, FBIOGET_VSCREENINFO, &mut var as *mut VarScreenInfo) } == 0).then_some(var)
}

fn fix_of(fd: c_int) -> Option<FixScreenInfo> {
    let mut fix = FixScreenInfo::default();
    // SAFETY: the request fills a `fb_fix_screeninfo`.
    (unsafe { ioctl(fd, FBIOGET_FSCREENINFO, &mut fix as *mut FixScreenInfo) } == 0).then_some(fix)
}

impl Screen {
    fn open() -> Option<Screen> {
        let path = CString::new(path()).ok()?;
        // SAFETY: a NUL-terminated path.
        let fd = unsafe { open(path.as_ptr(), O_RDWR) };
        if fd < 0 {
            return None;
        }
        let Some(fix) = fix_of(fd) else {
            // SAFETY: the descriptor was opened above.
            unsafe { close(fd) };
            return None;
        };
        let len = fix.smem_len as usize;
        // SAFETY: a shared mapping of the device, as an application of the framebuffer makes it.
        let map = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
        if map == MAP_FAILED {
            // SAFETY: the descriptor was opened above.
            unsafe { close(fd) };
            return None;
        }
        Some(Screen { fd, map, len })
    }
}

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);

/// The device opened to ask for its geometry, with no mapping: a shared mapping of the screen is registered with the framebuffer
/// driver, which compares the screen with it, and asking which extensions the driver offers (every application does, through the
/// loader) must leave a screen that something else is drawing on as it is.
struct Probe(c_int);

impl Probe {
    fn open() -> Option<Probe> {
        let path = CString::new(path()).ok()?;
        // SAFETY: a NUL-terminated path.
        let fd = unsafe { open(path.as_ptr(), O_RDONLY) };
        (fd >= 0).then_some(Probe(fd))
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        // SAFETY: the descriptor was opened by `Probe::open`.
        unsafe { close(self.0) };
    }
}

/// The framebuffer as the one display of the driver.
struct Framebuffer;

impl DisplayProvider for Framebuffer {
    fn displays(&self) -> Vec<DisplayDesc> {
        let Some(probe) = Probe::open() else { return Vec::new() };
        let (Some(var), Some(fix)) = (var_of(probe.0), fix_of(probe.0)) else { return Vec::new() };
        if fix.smem_len == 0 || PixelLayout::of(&var).is_none() || var.xres == 0 || var.yres == 0 {
            return Vec::new();
        }
        // (A screen that does not know its size is taken for a 96 dpi one.)
        let mm = |known: u32, pixels: u32| if known != 0 && known < 100_000 { known } else { pixels * 254 / 960 };
        let total = (var.xres + var.left_margin + var.right_margin + var.hsync_len) as u128 * (var.yres + var.upper_margin + var.lower_margin + var.vsync_len) as u128;
        let refresh_mhz = if var.pixclock != 0 { (1_000_000_000_000_000u128 / (var.pixclock as u128 * total)) as u32 } else { 0 };
        let name = path().rsplit('/').next().unwrap_or_default().to_string();
        vec![DisplayDesc {
            name,
            resolution: (var.xres, var.yres),
            size_mm: (mm(var.width, var.xres), mm(var.height, var.yres)),
            refresh_mhz: if refresh_mhz == 0 { 60_000 } else { refresh_mhz },
        }]
    }
}

/// Writes a frame to the screen, from its top left corner (the part that does not fit is left out).
fn present(frame: &Frame) {
    let mut guard = SCREEN.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Screen::open();
    }
    let Some(screen) = guard.as_ref() else { return };
    // The mode may have been set since the last frame: the geometry is asked for every time.
    let (Some(var), Some(fix)) = (var_of(screen.fd), fix_of(screen.fd)) else { return };
    let (Some(layout), Some(size)) = (PixelLayout::of(&var), pixel_size(frame.format)) else { return };
    if frame.data.len() < frame.width as usize * frame.height as usize * size {
        return;
    }
    let stride = fix.line_length as usize;
    let origin = var.yoffset as usize * stride + var.xoffset as usize * 4;
    let width = frame.width.min(var.xres) as usize;
    for y in 0..(frame.height.min(var.yres) as usize) {
        let dst_start = origin + y * stride;
        let Some(dst) = (dst_start + width * 4 <= screen.len).then(|| {
            // SAFETY: the row lies within the mapping (checked above), which only this function writes under the lock.
            unsafe { std::slice::from_raw_parts_mut((screen.map as *mut u8).add(dst_start), width * 4) }
        }) else {
            return;
        };
        let src_start = y * frame.width as usize * size;
        convert_row(frame.format, &frame.data[src_start..src_start + width * size], layout, dst);
    }
}

/// Writes the frames of display surfaces to the framebuffer.
struct FramebufferPresenter;

impl Presenter for FramebufferPresenter {
    fn wants(&self, kind: &SurfaceKind) -> bool {
        matches!(kind, SurfaceKind::Display { .. })
    }

    fn present(&self, surface: &Surface, frame: &Frame) {
        if matches!(surface.kind, SurfaceKind::Display { .. }) {
            present(frame);
        }
    }
}

/// Offers the framebuffer as the display when the build or the environment asks for it.
pub(crate) fn install() {
    if cfg!(feature = "fbdev") || std::env::var_os(PATH_VARIABLE).is_some_and(|p| !p.is_empty()) {
        vk_core::display::set_display_provider(Some(Arc::new(Framebuffer)));
        vk_core::wsi::set_presenter(Some(Arc::new(FramebufferPresenter)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xrgb() -> PixelLayout {
        PixelLayout { red: 16, green: 8, blue: 0, alpha: None }
    }

    #[test]
    fn the_layout_of_the_guest_screen_is_xrgb_and_other_depths_are_refused() {
        let mut var = VarScreenInfo { bits_per_pixel: 32, ..Default::default() };
        var.red = Bitfield { offset: 16, length: 8, msb_right: 0 };
        var.green = Bitfield { offset: 8, length: 8, msb_right: 0 };
        var.blue = Bitfield { offset: 0, length: 8, msb_right: 0 };
        assert_eq!(PixelLayout::of(&var), Some(xrgb()));
        var.transp = Bitfield { offset: 24, length: 8, msb_right: 0 };
        assert_eq!(PixelLayout::of(&var), Some(PixelLayout { alpha: Some(24), ..xrgb() }));
        var.transp = Bitfield { offset: 16, length: 8, msb_right: 0 };
        assert_eq!(PixelLayout::of(&var), None, "the alpha byte is the red one");
        var.transp = Bitfield::default();
        var.bits_per_pixel = 16;
        assert_eq!(PixelLayout::of(&var), None);
    }

    #[test]
    fn a_row_is_converted_to_the_pixels_of_the_screen() {
        let mut out = [0u8; 8];
        // B, G, R, A in the frame; B, G, R, X on the screen.
        convert_row(VK_FORMAT_B8G8R8A8_UNORM, &[1, 2, 3, 77, 10, 20, 30, 77], xrgb(), &mut out);
        assert_eq!(out, [1, 2, 3, 0, 10, 20, 30, 0]);
        convert_row(VK_FORMAT_R8G8B8A8_SRGB, &[1, 2, 3, 77, 10, 20, 30, 77], xrgb(), &mut out);
        assert_eq!(out, [3, 2, 1, 0, 30, 20, 10, 0]);
        convert_row(VK_FORMAT_R8G8B8A8_UNORM, &[1, 2, 3, 77, 0, 0, 0, 0], PixelLayout { alpha: Some(24), ..xrgb() }, &mut out);
        assert_eq!(out, [3, 2, 1, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn the_wide_formats_are_reduced_to_eight_bits() {
        let mut out = [0u8; 4];
        // A2B10G10R10: red 1023, green 512, blue 0.
        let v: u32 = 0x3ff | (512 << 10) | (3 << 30);
        convert_row(VK_FORMAT_A2B10G10R10_UNORM_PACK32, &v.to_le_bytes(), xrgb(), &mut out);
        assert_eq!(out, [0, 128, 255, 0]);
        // R16G16B16A16_SFLOAT: 1.0 is 0x3c00, 0.5 is 0x3800, 2.0 clamps, -1.0 clamps.
        let px: Vec<u8> = [0x3c00u16, 0x3800, 0x4000, 0x3c00].iter().flat_map(|h| h.to_le_bytes()).collect();
        convert_row(VK_FORMAT_R16G16B16A16_SFLOAT, &px, xrgb(), &mut out);
        assert_eq!(out, [255, 128, 255, 0]);
        let neg: Vec<u8> = [0xbc00u16, 0, 0, 0].iter().flat_map(|h| h.to_le_bytes()).collect();
        convert_row(VK_FORMAT_R16G16B16A16_SFLOAT, &neg, xrgb(), &mut out);
        assert_eq!(out, [0, 0, 0, 0]);
    }

    #[test]
    fn half_floats_convert_exactly() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
        assert!(half_to_f32(0x7e00).is_nan());
        assert_eq!(half_to_f32(0), 0.0);
    }

    #[test]
    fn a_screen_that_cannot_be_opened_is_no_display() {
        // (A path that is no device: the provider has no screen, and the extensions stay off.)
        std::env::set_var(PATH_VARIABLE, "/nonexistent/fb");
        assert!(Framebuffer.displays().is_empty());
        std::env::remove_var(PATH_VARIABLE);
    }
}
