//! Default framebuffer configuration and surfaces for the wasm build: `twilight_context_create_attribs` and the
//! `twilight_surface_*` / `twilight_bind_surface` / `twilight_read_surface` / `twilight_write_surface` exports, mirroring
//! `platform-desktop/src/{attribs,surface}.rs` (same key lists, `include/twilight.h`) over the process-wide surface
//! registry of `gl_api::runtime`. The facade (`js/facade.mjs`) wraps them as `gl.createSurface` / `bindSurface` ...
//! (TS `src/gl/framebuffers/default.ts`). Failures return 0 and leave a message for [`twilight_last_error`].
//!
//! `twilight_read_surface` waits for the GPU: the loader wraps it with JSPI (`promising`), like the blocking commands.

use std::cell::RefCell;
use std::sync::Arc;

use gl_core::framebuffers::{Surface, SurfaceConfig};
use gl_core::{ContextAttribs, Profile};

const GL_RGBA8: u32 = 0x8058;
const GL_RGB8: u32 = 0x8051;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(m: impl Into<String>) {
    LAST_ERROR.with(|e| *e.borrow_mut() = m.into());
}

/// Copies the message of the last failed surface / attribute call into `dst` (at most `cap` bytes); returns its full
/// length.
///
/// # Safety
/// `dst` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_last_error(dst: *mut u8, cap: u32) -> u32 {
    LAST_ERROR.with(|m| {
        let m = m.borrow();
        let n = m.len().min(cap as usize);
        // SAFETY: `dst` has room for `cap >= n` bytes.
        unsafe { std::ptr::copy_nonoverlapping(m.as_ptr(), dst, n) };
        m.len() as u32
    })
}

/// The (key, value) pairs of `n` int32s at `p` (`n` counts ints; a pair with key 0 is dropped).
///
/// # Safety
/// `p` points to `n` readable int32s (or is null with `n == 0`).
unsafe fn pairs(p: *const i32, n: u32) -> Vec<(i32, i32)> {
    if p.is_null() {
        return Vec::new();
    }
    // SAFETY: per the contract.
    let s = unsafe { std::slice::from_raw_parts(p, n as usize) };
    s.chunks_exact(2).map(|c| (c[0], c[1])).filter(|&(k, _)| k != 0).collect()
}

/// The context attributes of a key / value list (keys `TWILIGHT_ATTR_*` of `include/twilight.h`) and its share handle.
/// The tri-state of the attribute keys `TWILIGHT_ATTR_CLIENT_ARRAYS` / `_DEFAULT_VERTEX_ARRAY`: 1 on, 2 off, else unset.
fn tri_key(v: i32) -> Option<bool> {
    match v {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

fn parse_context(list: &[(i32, i32)]) -> Result<(ContextAttribs, u32), String> {
    let mut a = ContextAttribs::default();
    let mut share = 0u32;
    for &(key, v) in list {
        let nonneg = |what: &str| if v < 0 { Err(format!("Twilight: negative {what}")) } else { Ok(v as u32) };
        let flag = v != 0;
        match key {
            1 | 2 => {
                if v < 1 {
                    return Err("Twilight: invalid framebuffer size".into());
                }
                if key == 1 {
                    a.width = v as u32;
                } else {
                    a.height = v as u32;
                }
            }
            3 => {
                a.profile = match v {
                    0 => Profile::Core,
                    1 => Profile::Compatibility,
                    2 => Profile::Es,
                    _ => return Err("Twilight: invalid profile".into()),
                }
            }
            4 => {
                if v < 1 {
                    return Err("Twilight: invalid major version".into());
                }
                a.major = v as u32;
            }
            5 => a.minor = nonneg("minor version")?,
            6 => {
                a.debug = v & 1 != 0;
                a.forward_compatible = v & 2 != 0;
            }
            7 => share = nonneg("share handle")?,
            8 => a.alpha = flag,
            9 => a.depth = flag,
            10 => a.stencil = flag,
            11 => a.samples = nonneg("sample count")?,
            12 => a.double_buffered = flag,
            13 => a.stereo = flag,
            14 => a.color_format = nonneg("color format")?,
            15 => a.shadow_buffers = flag,
            16 => a.lose_context_on_reset = flag,
            17 => a.robust_access = flag,
            18 => a.no_error = flag,
            19 => a.preserve_drawing_buffer = flag,
            20 => a.api_gles = flag,
            // 0: the flavour's default, 1: on, 2: off.
            21 => a.client_arrays = tri_key(v),
            22 => a.default_vertex_array = tri_key(v),
            23 => a.egl_images = flag,
            24 => a.accum_bits = nonneg("accumulation bits")?,
            26 => a.default_textures = flag,
            25 => {
                if !(1..=32).contains(&v) { return Err("Twilight: max vertex attributes must be 1..32".into()); }
                a.max_vertex_attribs = v as u32;
            }
            _ => return Err(format!("Twilight: unknown context attribute {key}")),
        }
    }
    if a.color_format == GL_RGB8 {
        a.alpha = false;
    }
    if a.color_format != 0 && gl_core::formats::format_info(a.color_format, gpu::Features::default()).is_none() {
        return Err("Twilight: unknown default framebuffer color format".into());
    }
    Ok((a, share))
}

/// Creates a context from `n` int32s of (key, value) pairs at `attribs` (keys of `include/twilight.h`; unlisted keys
/// keep their defaults) and, optionally, lowered limits (`limits_ptr` / `limits_len`: the string of
/// `twilight_context_create_ex`). Returns the handle, or 0 and a last error.
///
/// # Safety
/// `attribs` points to `n` readable int32s (or is null with `n == 0`); `limits_ptr` to `limits_len` bytes (or null).
#[no_mangle]
pub unsafe extern "C" fn twilight_context_create_attribs(attribs: *const i32, n: u32, limits_ptr: *const u8, limits_len: u32) -> u32 {
    // SAFETY: per the contract.
    let list = unsafe { pairs(attribs, n) };
    let (mut a, share) = match parse_context(&list) {
        Ok(p) => p,
        Err(m) => {
            set_error(m);
            return 0;
        }
    };
    match crate::parse_limits(limits_ptr, limits_len) {
        Some(l) => a.limits_override = l,
        None => {
            set_error("Twilight: bad limits string");
            return 0;
        }
    }
    let Some(adapter) = crate::ADAPTER.get() else {
        set_error("Twilight: not initialised");
        return 0;
    };
    match gl_api::runtime::create_context(adapter.clone(), &a, share) {
        Some(h) => h,
        None => {
            set_error("Twilight: context creation failed (unknown or busy share context)");
            0
        }
    }
}

/// The configuration a surface attribute list (keys 8..14) makes of `base`.
fn parse_surface(base: SurfaceConfig, list: &[(i32, i32)]) -> Result<SurfaceConfig, String> {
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
                c.samples = if v > 1 { 4 } else { 1 };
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
        (None, Some(a)) if matches!(c.color_format, GL_RGBA8 | GL_RGB8) => c.color_format = if a { GL_RGBA8 } else { GL_RGB8 },
        _ => {}
    }
    Ok(c)
}

/// A surface (a default framebuffer of `width` x `height`, cleared) with the configuration of context `ctx` changed by
/// `n` int32s of (key, value) pairs (keys 8..14). Returns its handle (>= 1), or 0 and a last error.
///
/// # Safety
/// `attribs` points to `n` readable int32s (or is null with `n == 0`).
#[no_mangle]
pub unsafe extern "C" fn twilight_surface_create(ctx: u32, width: i32, height: i32, attribs: *const i32, n: u32) -> u32 {
    // SAFETY: per the contract.
    let list = unsafe { pairs(attribs, n) };
    if width < 1 || height < 1 {
        set_error("Twilight: invalid surface size");
        return 0;
    }
    let r = gl_api::runtime::with_context(ctx, |c| {
        let config = parse_surface(c.own_surface_config(), &list)?;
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
}

/// Destroys a surface handle (contexts still bound to it keep it until they bind another one). 1 on success.
#[no_mangle]
pub extern "C" fn twilight_surface_destroy(surface: u32) -> i32 {
    let ok = gl_api::runtime::remove_surface(surface);
    if !ok {
        set_error("Twilight: unknown surface");
    }
    ok as i32
}

/// Recreates the buffers of a surface at a new size (cleared). 1 on success.
#[no_mangle]
pub extern "C" fn twilight_surface_resize(surface: u32, width: i32, height: i32) -> i32 {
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
}

/// Makes `draw` (0: the context's own buffers) the draw and `read` (0: the same as `draw`) the read framebuffer of
/// `ctx`. 1 on success.
#[no_mangle]
pub extern "C" fn twilight_bind_surface(ctx: u32, draw: u32, read: u32) -> i32 {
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
}

/// The size of a surface as `width * 65536 + height`, or 0 for an unknown handle.
#[no_mangle]
pub extern "C" fn twilight_surface_size(surface: u32) -> u32 {
    match gl_api::runtime::surface(surface) {
        Some(s) => {
            let (w, h) = s.size();
            w * 65536 + h
        }
        None => {
            set_error("Twilight: unknown surface");
            0
        }
    }
}

/// Viewport and scissor box of `ctx` = `0, 0, width, height`. 1 on success.
#[no_mangle]
pub extern "C" fn twilight_init_viewport(ctx: u32, width: i32, height: i32) -> i32 {
    if width < 1 || height < 1 {
        set_error("Twilight: invalid size");
        return 0;
    }
    gl_api::runtime::with_context(ctx, |c| c.init_viewport(width as u32, height as u32)).is_some() as i32
}

fn surface_arg(surface: u32) -> Result<Option<Arc<Surface>>, ()> {
    match surface {
        0 => Ok(None),
        h => match gl_api::runtime::surface(h) {
            Some(s) => Ok(Some(s)),
            None => {
                set_error("Twilight: unknown surface");
                Err(())
            }
        },
    }
}

/// Reads a color buffer of a surface (0: the draw framebuffer of `ctx`; `front`: the front buffer of a double-buffered
/// one) as 8-bit BGRA rows from top to bottom into `bgra` (`cap` bytes), waiting for the GPU (JSPI). Returns
/// `width * 65536 + height`, or 0 on failure.
///
/// # Safety
/// `bgra` is valid for writes of `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_read_surface(ctx: u32, surface: u32, front: i32, bgra: *mut u8, cap: i32) -> i32 {
    let Ok(s) = surface_arg(surface) else { return 0 };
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
}

/// Writes 8-bit BGRA rows (top to bottom, `width` x `height`) into a color buffer of a surface (0: the draw
/// framebuffer of `ctx`). 1 on success.
///
/// # Safety
/// `bgra` is valid for reads of `width * height * 4` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_write_surface(ctx: u32, surface: u32, front: i32, width: i32, height: i32, bgra: *const u8) -> i32 {
    if bgra.is_null() || width < 1 || height < 1 {
        set_error("Twilight: invalid pixel data");
        return 0;
    }
    let Ok(s) = surface_arg(surface) else { return 0 };
    // SAFETY: valid for reads by contract.
    let data = unsafe { std::slice::from_raw_parts(bgra, width as usize * height as usize * 4) };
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> SurfaceConfig {
        SurfaceConfig { color_format: GL_RGBA8, depth: true, stencil: true, samples: 1, double_buffered: false, stereo: false }
    }

    #[test]
    fn surface_attributes() {
        let c = parse_surface(base(), &[(8, 0), (11, 8), (12, 1)]).unwrap();
        assert_eq!((c.color_format, c.samples, c.double_buffered), (GL_RGB8, 4, true));
        assert_eq!(parse_surface(base(), &[(8, 0), (14, 0x8D62)]).unwrap().color_format, 0x8D62);
        assert!(parse_surface(base(), &[(1, 4)]).is_err());
    }

    #[test]
    fn context_attributes() {
        let (a, s) = parse_context(&[(1, 8), (2, 4), (12, 1), (11, 4), (14, 0x8D62), (19, 0), (7, 3)]).unwrap();
        assert_eq!((a.width, a.height, a.double_buffered, a.samples, a.color_format, a.preserve_drawing_buffer, s), (8, 4, true, 4, 0x8D62, false, 3));
        assert!(parse_context(&[(14, 0x1234)]).is_err());
        assert!(parse_context(&[(99, 1)]).is_err());
        let (a, _) = parse_context(&[(14, GL_RGB8 as i32)]).unwrap();
        assert!(!a.alpha);
    }

    #[test]
    fn pair_lists_skip_terminators() {
        let l = [8, 1, 0, 0, 9, 0];
        // SAFETY: a valid array.
        assert_eq!(unsafe { pairs(l.as_ptr(), 6) }, vec![(8, 1), (9, 0)]);
    }
}
