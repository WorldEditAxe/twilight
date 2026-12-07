//! The C ABI the EGL / GLX front ends (`native/src/bridge_rust.cpp`) use: contexts with a window system
//! configuration, drawables, swaps, flush / finish, EGL images and the flush hook. Declared in
//! `include/twilight.h`; the semantics are those of `native/src/bridge.h`.

use std::sync::atomic::{AtomicUsize, Ordering};

use gl_core::{ContextAttribs, Profile};

use crate::surfaces::{self, CtxConfig};
use crate::{adapter, guarded, set_error};

/// `twilight_ctx_params`: what `bridge.h` `ContextParams` carries (all `int`s).
#[repr(C)]
pub struct CtxParams {
    pub width: i32,
    pub height: i32,
    pub red: i32,
    pub green: i32,
    pub blue: i32,
    pub alpha: i32,
    pub depth: i32,
    pub stencil: i32,
    pub samples: i32,
    pub major: i32,
    pub minor: i32,
    /// 0 core, 1 compatibility.
    pub profile: i32,
    /// `EGL_CONTEXT_FLAGS_KHR` bits: debug 1, forward compatible 2, robust access 4; plus no error 8, lose context on
    /// reset 0x10, release behavior none 0x20 (bridge.h flags; the front ends' conventions).
    pub flags: i32,
    /// 0 OpenGL, 1 OpenGL ES.
    pub api: i32,
    /// The handle of the context whose objects are shared, or 0.
    pub share: u32,
    /// 0 / 1: separate front and back buffers; 2: single-buffered.
    pub double_buffered: i32,
    pub accum_bits: i32,
}

/// Creates a context with a window system configuration. 0 on failure (see `twilight_last_error`).
///
/// # Safety
/// `p` must be null or point to a `twilight_ctx_params`.
#[no_mangle]
pub unsafe extern "C" fn twilight_ctx_create(p: *const CtxParams) -> u32 {
    // SAFETY: the pointer is valid by contract.
    let Some(p) = (unsafe { p.as_ref() }) else { return 0 };
    guarded("twilight_ctx_create", 0, || {
        let a = match adapter() {
            Ok(a) => a,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        if p.major < 1 || p.minor < 0 {
            set_error("invalid context version");
            return 0;
        }
        let profile = if p.api == 1 {
            Profile::Es
        } else if p.profile == 1 {
            Profile::Compatibility
        } else {
            Profile::Core
        };
        let attribs = ContextAttribs {
            profile,
            major: p.major as u32,
            minor: p.minor as u32,
            width: p.width.max(1) as u32,
            height: p.height.max(1) as u32,
            debug: p.flags & 1 != 0,
            forward_compatible: p.flags & 2 != 0,
            robust_access: p.flags & 4 != 0,
            no_error: p.flags & 8 != 0,
            lose_context_on_reset: p.flags & 0x10 != 0,
            depth: p.depth > 0,
            stencil: p.stencil > 0,
            alpha: p.alpha > 0,
            color_format: surfaces::config_color_format(p.red, p.green, p.blue, p.alpha),
            samples: p.samples.max(0) as u32,
            double_buffered: p.double_buffered != 2,
            preserve_drawing_buffer: true,
            egl_images: true,
            // EGL ES contexts (EGL_OPENGL_ES_API) are native OpenGL ES.
            api_gles: profile == Profile::Es,
            accum_bits: if profile == Profile::Compatibility { p.accum_bits.max(0) as u32 } else { 0 },
            ..ContextAttribs::default()
        };
        match gl_api::runtime::create_context(a, &attribs, p.share) {
            Some(h) => {
                surfaces::register_context(
                    h,
                    CtxConfig {
                        format: surfaces::config_color_format(p.red, p.green, p.blue, p.alpha),
                        depth: p.depth > 0,
                        stencil: p.stencil > 0,
                        samples: p.samples.max(0) as u32,
                        double_buffered: p.double_buffered != 2,
                    },
                );
                h
            }
            None => {
                set_error("context creation failed (unknown or busy share context)");
                0
            }
        }
    })
}

/// Destroys a context made by [`twilight_ctx_create`] (deferred while it is current on a thread). The drawables of
/// the process go with its last context.
#[no_mangle]
pub extern "C" fn twilight_ctx_destroy(ctx: u32) -> i32 {
    guarded("twilight_ctx_destroy", 0, || {
        gl_api::runtime::with_context_present(ctx, |c| c.flush());
        surfaces::unregister_context(ctx);
        let ok = gl_api::runtime::destroy_context(ctx);
        ok as i32
    })
}

/// `bridge.h` `bindSurfaces`. `flags`: bit 0 init, bits 1-12 / 13-24 the drawable configurations (`SurfaceCfg`).
#[no_mangle]
pub extern "C" fn twilight_surface_bind(ctx: u32, draw: i32, dw: i32, dh: i32, read: i32, rw: i32, rh: i32, flags: u32) {
    guarded("twilight_surface_bind", (), || surfaces::bind(ctx, draw, dw, dh, read, rw, rh, flags));
}

/// `bridge.h` `destroySurface` (the front ends' process-wide drawable ids; `twilight_surface_destroy` is the
/// embedding API's destroy of a surface handle).
#[no_mangle]
pub extern "C" fn twilight_drawable_destroy(ctx: u32, id: i32) {
    guarded("twilight_drawable_destroy", (), || surfaces::destroy(ctx, id));
}

/// `bridge.h` `readSurface`: on success returns 1 and sets `*data` (free with [`twilight_surface_free`], `4 * w * h`
/// bytes of BGRA rows from the top), `*w`, `*h`; 0 when there is no such drawable.
///
/// # Safety
/// `data`, `w` and `h` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn twilight_surface_read(ctx: u32, id: i32, front: i32, data: *mut *mut u8, w: *mut i32, h: *mut i32) -> i32 {
    if data.is_null() || w.is_null() || h.is_null() {
        return 0;
    }
    guarded("twilight_surface_read", 0, || match surfaces::read(ctx, id, front != 0) {
        Some((width, height, px)) => {
            let b: Box<[u8]> = px.into_boxed_slice();
            // SAFETY: the out pointers are valid by contract; the leaked box is freed by twilight_surface_free.
            unsafe {
                *w = width as i32;
                *h = height as i32;
                *data = Box::into_raw(b).cast::<u8>();
            }
            1
        }
        None => 0,
    })
}

/// Frees the pixels of [`twilight_surface_read`] (`len` = `4 * w * h`).
///
/// # Safety
/// `data` must come from `twilight_surface_read` with that length, and be freed once.
#[no_mangle]
pub unsafe extern "C" fn twilight_surface_free(data: *mut u8, len: usize) {
    if !data.is_null() {
        // SAFETY: reconstructs the box leaked by twilight_surface_read.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(data, len)) });
    }
}

/// `bridge.h` `writeSurface`: BGRA rows from the top into a color buffer.
///
/// # Safety
/// `pixels` must be null or valid for `4 * width * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_surface_write(ctx: u32, id: i32, front: i32, width: i32, height: i32, pixels: *const u8) {
    if pixels.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let n = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    // SAFETY: valid for n bytes by contract.
    let px = unsafe { std::slice::from_raw_parts(pixels, n) };
    guarded("twilight_surface_write", (), || surfaces::write(ctx, id, front != 0, width as u32, height as u32, px));
}

/// `bridge.h` `setSurface`: the context's own default framebuffer takes this size.
#[no_mangle]
pub extern "C" fn twilight_surface_set(ctx: u32, width: i32, height: i32) {
    guarded("twilight_surface_set", (), || surfaces::set_surface(ctx, width, height));
}

/// `bridge.h` `swapBuffers`.
#[no_mangle]
pub extern "C" fn twilight_swap(ctx: u32, exchange: i32) {
    guarded("twilight_swap", (), || surfaces::swap(ctx, exchange != 0));
}

/// `glFlush` of context `ctx` without it being current (submits its recorded work).
#[no_mangle]
pub extern "C" fn twilight_ctx_flush(ctx: u32) {
    guarded("twilight_ctx_flush", (), || {
        gl_api::runtime::with_context_present(ctx, |c| c.flush());
    });
}

/// `glFinish` of context `ctx` (waits for the GPU).
#[no_mangle]
pub extern "C" fn twilight_ctx_finish(ctx: u32) {
    guarded("twilight_ctx_finish", (), || {
        gl_api::runtime::with_context(ctx, |c| {
            let r = c.finish();
            c.record(r);
        });
    });
}

/// `bridge.h` `eglImageOp`: op 1 creates an image of object `name` (EGL `target`, `level`) of context `src`: returns
/// its handle (> 0) or minus the EGL error; op 2 destroys image `name` (1: done).
#[no_mangle]
pub extern "C" fn twilight_egl_image(op: i32, src: u32, target: u32, name: u32, level: i32) -> i64 {
    match op {
        1 => gl_api::runtime::with_context(src, |c| {
            let h = c.create_egl_image(target, name, level);
            // The copy that makes the image's storage must be submitted before another context uses it.
            c.flush();
            h
        })
        .unwrap_or(-0x300C),
        2 => i64::from(gl_core::external::egl_image::destroy_egl_image(i64::from(name))),
        _ => 0,
    }
}

static FLUSH_HOOK: AtomicUsize = AtomicUsize::new(0);

fn flush_trampoline(finish: bool) {
    let h = FLUSH_HOOK.load(Ordering::Acquire);
    if h != 0 {
        // SAFETY: only valid `extern "C" fn(i32)` pointers are stored (see twilight_set_flush_hook).
        let f: extern "C" fn(i32) = unsafe { std::mem::transmute::<usize, extern "C" fn(i32)>(h) };
        f(finish as i32);
    }
}

/// Sets the function called after `glFlush` / `glFinish` (on the calling thread, once the command returned;
/// `finish` is 1 for `glFinish`). NULL removes it.
#[no_mangle]
pub extern "C" fn twilight_set_flush_hook(hook: Option<extern "C" fn(finish: i32)>) {
    FLUSH_HOOK.store(hook.map_or(0, |f| f as usize), Ordering::Release);
    gl_api::runtime::set_flush_hook(hook.map(|_| flush_trampoline as fn(bool)));
}
