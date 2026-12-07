//! The window-system drawable API of the embedding interface (`include/twilight.h`): surfaces (shared default
//! framebuffers), binding them to contexts, swaps and pixel transfer. What the EGL / GLX front ends call where the TS
//! front end used `GL46.createSurface` / `bindSurface` / `swapBuffers` / `readSurfacePixels` (`tools/native/server.mjs`).
//!
//! Surface handles are process-wide (`gl_api::runtime::add_surface`): any context of the process may bind one, and a
//! destroyed handle's surface lives until the contexts bound to it unbind it.

use gl_core::framebuffers::SurfaceConfig;

use crate::{guarded, set_error};

const GL_RGBA8: u32 = 0x8058;
const GL_RGB8: u32 = 0x8051;

/// The configuration a surface-attribute list (keys `TWILIGHT_ATTR_ALPHA` .. `TWILIGHT_ATTR_COLOR_FORMAT`) makes of
/// `base`; `Err` carries the message for `twilight_last_error`.
fn parse(base: SurfaceConfig, list: &[(i32, i32)]) -> Result<SurfaceConfig, String> {
    let mut c = base;
    let mut alpha = None;
    let mut format = None;
    for &(key, v) in list {
        match key {
            8 => alpha = Some(v != 0),
            9 => c.depth = v != 0,
            10 => c.stencil = v != 0,
            11 => {
                if v < 0 {
                    return Err("Twilight: negative sample count".into());
                }
                c.samples = SurfaceConfig::sample_count(v as u32);
            }
            12 => c.double_buffered = v != 0,
            13 => c.stereo = v != 0,
            14 => {
                if v < 0 {
                    return Err("Twilight: negative color format".into());
                }
                format = (v != 0).then_some(v as u32);
            }
            _ => return Err(format!("Twilight: unknown surface attribute {key}")),
        }
    }
    match (format, alpha) {
        (Some(f), _) => c.color_format = f,
        // ALPHA without a format: the RGBA8 / RGB8 pair (other formats keep theirs).
        (None, Some(a)) if matches!(c.color_format, GL_RGBA8 | GL_RGB8) => c.color_format = if a { GL_RGBA8 } else { GL_RGB8 },
        _ => {}
    }
    Ok(c)
}

/// Creates a surface (a default framebuffer of `width` x `height`, cleared) with the configuration of context `ctx`,
/// changed by the (key, value) pairs of `attribs` (null: none; terminated by key 0; keys `TWILIGHT_ATTR_ALPHA`,
/// `_DEPTH`, `_STENCIL`, `_SAMPLES`, `_DOUBLE_BUFFER`, `_STEREO`, `_COLOR_FORMAT`). Returns its handle (>= 1), or 0 and
/// a last error.
///
/// # Safety
/// `attribs` must be null or point to a list terminated by key 0.
#[no_mangle]
pub unsafe extern "C" fn twilight_surface_create(ctx: u32, width: i32, height: i32, attribs: *const i32) -> u32 {
    let mut list = Vec::new();
    if !attribs.is_null() {
        let mut i = 0usize;
        // SAFETY: the list is terminated by key 0 by contract.
        unsafe {
            while *attribs.add(i) != 0 {
                list.push((*attribs.add(i), *attribs.add(i + 1)));
                i += 2;
            }
        }
    }
    guarded("twilight_surface_create", 0, || {
        if width < 1 || height < 1 {
            set_error("Twilight: invalid surface size");
            return 0;
        }
        let r = gl_api::runtime::with_context(ctx, |c| {
            let config = parse(c.own_surface_config(), &list)?;
            Ok::<_, String>(c.create_surface(width as u32, height as u32, Some(config)))
        });
        match r {
            None => {
                set_error("Twilight: unknown or busy context");
                0
            }
            Some(Err(m)) => {
                set_error(m);
                0
            }
            Some(Ok(s)) => gl_api::runtime::add_surface(s),
        }
    })
}

/// Destroys a surface handle. Contexts still bound to it keep it until they bind another one. 1 on success.
#[no_mangle]
pub extern "C" fn twilight_surface_destroy(surface: u32) -> i32 {
    guarded("twilight_surface_destroy", 0, || {
        let ok = gl_api::runtime::remove_surface(surface);
        if !ok {
            set_error("Twilight: unknown surface");
        }
        ok as i32
    })
}

/// Recreates the buffers of a surface at a new size (the contents are cleared). Contexts that drew to the surface
/// should have flushed (`glFlush`) first. 1 on success.
#[no_mangle]
pub extern "C" fn twilight_surface_resize(surface: u32, width: i32, height: i32) -> i32 {
    guarded("twilight_surface_resize", 0, || {
        if width < 1 || height < 1 {
            set_error("Twilight: invalid surface size");
            return 0;
        }
        let Some(s) = gl_api::runtime::surface(surface) else {
            set_error("Twilight: unknown surface");
            return 0;
        };
        s.resize(width as u32, height as u32);
        1
    })
}

/// Makes `draw` (0: the context's own buffers) the draw framebuffer and `read` (0: the same as `draw`) the read
/// framebuffer of the context (eglMakeCurrent / glXMakeContextCurrent drawables). Submits the context's pending work.
/// 1 on success.
#[no_mangle]
pub extern "C" fn twilight_bind_surface(ctx: u32, draw: u32, read: u32) -> i32 {
    guarded("twilight_bind_surface", 0, || {
        let lookup = |h: u32| if h == 0 { Ok(None) } else { gl_api::runtime::surface(h).map(Some).ok_or("Twilight: unknown surface") };
        let both = lookup(draw).and_then(|d| if read == 0 || read == draw { Ok((d.clone(), d)) } else { lookup(read).map(|r| (d, r)) });
        let (d, r) = match both {
            Ok(p) => p,
            Err(m) => {
                set_error(m);
                return 0;
            }
        };
        if gl_api::runtime::with_context(ctx, |c| c.bind_surface(d, r)).is_none() {
            set_error("Twilight: unknown or busy context");
            return 0;
        }
        1
    })
}

/// The size of a surface. 1 on success.
///
/// # Safety
/// `width` and `height` must be null or valid for writes.
#[no_mangle]
pub unsafe extern "C" fn twilight_surface_size(surface: u32, width: *mut i32, height: *mut i32) -> i32 {
    guarded("twilight_surface_size", 0, || {
        let Some(s) = gl_api::runtime::surface(surface) else {
            set_error("Twilight: unknown surface");
            return 0;
        };
        let (w, h) = s.size();
        // SAFETY: valid for writes by contract.
        unsafe {
            if !width.is_null() {
                *width = w as i32;
            }
            if !height.is_null() {
                *height = h as i32;
            }
        }
        1
    })
}

/// Sets the viewport and scissor box of `ctx` to `0, 0, width, height` (the first time a window system context is made
/// current). 1 on success.
#[no_mangle]
pub extern "C" fn twilight_init_viewport(ctx: u32, width: i32, height: i32) -> i32 {
    guarded("twilight_init_viewport", 0, || {
        if width < 1 || height < 1 {
            set_error("Twilight: invalid size");
            return 0;
        }
        gl_api::runtime::with_context(ctx, |c| c.init_viewport(width as u32, height as u32)).is_some() as i32
    })
}

/// `eglSwapBuffers` / `glXSwapBuffers` of the draw framebuffer of `ctx`: a double-buffered one shows the back buffers in
/// the front buffers (and keeps them) or, with `exchange` non-zero (`GLX_SWAP_EXCHANGE_OML`), trades them; a context
/// created without `TWILIGHT_ATTR_PRESERVE_DRAWING_BUFFER` has its back buffers cleared afterwards. Submits all the
/// work. 1 on success.
#[no_mangle]
pub extern "C" fn twilight_swap_buffers(ctx: u32, exchange: i32) -> i32 {
    guarded("twilight_swap_buffers", 0, || {
        if gl_api::threaded::queue_present(ctx, move |c| c.swap_buffers(exchange != 0)) {
            return 1;
        }
        if gl_api::runtime::with_context_present(ctx, |c| c.swap_buffers(exchange != 0)).is_none() {
            set_error("Twilight: unknown or busy context");
            return 0;
        }
        1
    })
}

/// Reads a color buffer of a surface (0: the draw framebuffer of `ctx`; `front` non-zero: the front buffer of a
/// double-buffered one, what a window shows after a swap) as 8-bit BGRA rows from top to bottom into `bgra` (`cap`
/// bytes), blocking until the GPU has produced them. Returns `width * 65536 + height` on success (so the caller learns
/// the size), 0 on failure (`cap` too small, unknown handle, device lost).
///
/// # Safety
/// `bgra` must be valid for writes of `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_read_surface(ctx: u32, surface: u32, front: i32, bgra: *mut u8, cap: i32) -> i32 {
    guarded("twilight_read_surface", 0, || {
        let s = match surface {
            0 => None,
            h => match gl_api::runtime::surface(h) {
                Some(s) => Some(s),
                None => {
                    set_error("Twilight: unknown surface");
                    return 0;
                }
            },
        };
        if bgra.is_null() || cap < 0 {
            set_error("Twilight: invalid pixel buffer");
            return 0;
        }
        let r = gl_api::runtime::with_context(ctx, |c| {
            let _scope = gpu::allow_blocking();
            c.read_surface_pixels(s.as_ref(), front != 0)
        });
        match r {
            None => {
                set_error("Twilight: unknown or busy context");
                0
            }
            Some(Err(e)) => {
                set_error(e.message.to_string());
                0
            }
            Some(Ok(px)) => {
                if px.data.len() > cap as usize {
                    set_error(format!("Twilight: pixel buffer too small: {} bytes needed", px.data.len()));
                    return 0;
                }
                // SAFETY: valid for `cap` >= the data length by contract.
                unsafe { std::ptr::copy_nonoverlapping(px.data.as_ptr(), bgra, px.data.len()) };
                (px.width * 65536 + px.height) as i32
            }
        }
    })
}

/// Writes 8-bit BGRA rows (top to bottom, `width` x `height`) into a color buffer of a surface (0: the draw framebuffer
/// of `ctx`; `front`: its front buffer): the initial contents of a GLX pixmap drawable. 1 on success.
///
/// # Safety
/// `bgra` must be valid for reads of `width * height * 4` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_write_surface(ctx: u32, surface: u32, front: i32, width: i32, height: i32, bgra: *const u8) -> i32 {
    guarded("twilight_write_surface", 0, || {
        if bgra.is_null() || width < 1 || height < 1 {
            set_error("Twilight: invalid pixel data");
            return 0;
        }
        let s = match surface {
            0 => None,
            h => match gl_api::runtime::surface(h) {
                Some(s) => Some(s),
                None => {
                    set_error("Twilight: unknown surface");
                    return 0;
                }
            },
        };
        let len = width as usize * height as usize * 4;
        // SAFETY: valid for reads of `len` bytes by contract.
        let data = unsafe { std::slice::from_raw_parts(bgra, len) };
        match gl_api::runtime::with_context(ctx, |c| c.write_surface_pixels(s.as_ref(), front != 0, width as u32, height as u32, data)) {
            None => {
                set_error("Twilight: unknown or busy context");
                0
            }
            Some(Err(e)) => {
                set_error(e.message.to_string());
                0
            }
            Some(Ok(())) => 1,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> SurfaceConfig {
        SurfaceConfig { color_format: GL_RGBA8, depth: true, stencil: true, samples: 1, double_buffered: false, stereo: false }
    }

    #[test]
    fn attribute_lists_adjust_the_config() {
        assert_eq!(parse(base(), &[]).unwrap(), base());
        let c = parse(base(), &[(8, 0), (9, 0), (11, 8), (12, 1), (13, 1)]).unwrap();
        assert_eq!((c.color_format, c.depth, c.samples, c.double_buffered, c.stereo), (GL_RGB8, false, 8, true, true));
        // The sample count is kept (WebGPU's 4 natively, the others emulated); counts between two round up.
        assert_eq!(parse(base(), &[(11, 2)]).unwrap().samples, 2);
        assert_eq!(parse(base(), &[(11, 3)]).unwrap().samples, 4);
        assert_eq!(parse(base(), &[(11, 32)]).unwrap().samples, 32);
        // An explicit format wins over ALPHA; other formats are kept by ALPHA.
        assert_eq!(parse(base(), &[(8, 0), (14, 0x8D62)]).unwrap().color_format, 0x8D62);
        let c = parse(SurfaceConfig { color_format: 0x8D62, ..base() }, &[(8, 0)]).unwrap();
        assert_eq!(c.color_format, 0x8D62);
        assert!(parse(base(), &[(1, 4)]).is_err());
        assert!(parse(base(), &[(11, -1)]).is_err());
    }
}
