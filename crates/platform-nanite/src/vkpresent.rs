//! Vulkan's presentation into the guest's X windows: a swapchain of an Xlib or XCB surface hands each frame here (vk-core's
//! `Presenter`, after the readback), and it goes into the window with `PutImage` on this module's own X connection ([`crate::x11`]),
//! as EGL's window surfaces do. The window is an XID, the same on every connection; the guest's `Display *` and
//! `xcb_connection_t *` are not used.

use vk_api::vk_core::wsi::{Frame, Presenter, Surface, SurfaceKind};

pub struct X11Presenter;

fn window(kind: &SurfaceKind) -> Option<u32> {
    match *kind {
        SurfaceKind::Xcb { window, .. } => Some(window),
        SurfaceKind::Xlib { window, .. } => Some(window as u32),
        _ => None,
    }
}

impl Presenter for X11Presenter {
    fn wants(&self, kind: &SurfaceKind) -> bool {
        window(kind).is_some()
    }

    fn present(&self, surface: &Surface, frame: &Frame) {
        let Some(win) = window(&surface.kind) else { return };
        let (w, h) = (frame.width, frame.height);
        let n = w as usize * h as usize * 4;
        if frame.data.len() < n {
            return;
        }
        // X's 32-bit pixels are B, G, R, X in memory: RGBA formats are swapped
        let rgba = matches!(frame.format, 37 | 41 | 43 | 64);
        let mut px;
        let data: &[u8] = if rgba {
            px = frame.data[..n].to_vec();
            for p in px.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
            &px
        } else {
            &frame.data[..n]
        };
        let shown = crate::x11::with(|c| {
            let (_, _, depth) = c.geometry(win)?;
            c.put_image(win, depth, w, h, data)?;
            c.sync()
        });
        if shown.is_none() {
            crate::host::log(&format!("twilight: a Vulkan frame ({w}x{h}) could not be put into window {win:#x}"));
        }
    }

    fn forget(&self, kind: &SurfaceKind) {
        if let Some(win) = window(kind) {
            crate::x11::with(|c| {
                c.forget(win);
                Some(())
            });
        }
    }
}
