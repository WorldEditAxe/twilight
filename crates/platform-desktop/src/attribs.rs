//! `twilight_context_create_attribs`: context creation from a 0-terminated list of (key, value) int32 pairs
//! (keys: `TWILIGHT_ATTR_*` in `include/twilight.h`). Counterpart of the TS `GL46ContextOptions` / surface config.

use gl_core::{ContextAttribs, Profile};

use crate::{create_with, guarded, set_error};

const GL_RGB8: u32 = 0x8051;

/// What gl-core cannot provide, as an error message; `None` when the configuration is supported. Every default
/// framebuffer configuration is: color formats are the sized formats of gl-core's format table (an unknown one is
/// RGBA8), sample counts above 1 are created as the power of two at least the count (4 natively, the others emulated), stereo
/// has real left / right buffers.
pub(crate) fn unsupported(a: &ContextAttribs) -> Option<&'static str> {
    if a.color_format != 0 && gl_core::formats::format_info(a.color_format, gpu::Features::default()).is_none() {
        return Some("Twilight: unknown default framebuffer color format");
    }
    None
}

/// The tri-state of the attribute keys `TWILIGHT_ATTR_CLIENT_ARRAYS` / `_DEFAULT_VERTEX_ARRAY`: 1 on, 2 off, else unset.
fn tri_key(v: i32) -> Option<bool> {
    match v {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// Parses the attribute list; `Err` carries the message for `twilight_last_error`.
fn parse(list: &[(i32, i32)]) -> Result<(ContextAttribs, u32), String> {
    let mut a = ContextAttribs::default();
    let mut share = 0u32;
    let mut api_set = false;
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
            8 => {
                a.alpha = flag;
            }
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
            20 => {
                a.api_gles = flag;
                api_set = true;
            }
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
    // The desktop embedding API's ES profile is a native OpenGL ES context (as twilight_context_create) unless
    // TWILIGHT_ATTR_API says otherwise.
    if a.profile == Profile::Es && !api_set {
        a.api_gles = true;
    }
    // GL_RGB8 means no alpha.
    if a.color_format == GL_RGB8 {
        a.alpha = false;
    }
    Ok((a, share))
}

/// Creates a context from a 0-terminated (key, value) int32 list (null: all defaults). Returns the handle, or 0 and a
/// last error (unknown key, invalid or not yet supported value).
///
/// # Safety
/// `attribs` must be null or point to a list terminated by key 0 (`TWILIGHT_ATTR_NONE`).
#[no_mangle]
pub unsafe extern "C" fn twilight_context_create_attribs(attribs: *const i32) -> u32 {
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
    guarded("twilight_context_create_attribs", 0, || match parse(&list) {
        Err(m) => {
            set_error(m);
            0
        }
        Ok((a, share)) => match unsupported(&a) {
            Some(m) => {
                set_error(m);
                0
            }
            None => create_with(&a, share),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_values() {
        let (a, s) = parse(&[]).unwrap();
        assert_eq!(a, ContextAttribs::default());
        assert_eq!(s, 0);
        let (a, s) = parse(&[(1, 128), (3, 2), (4, 3), (5, 2), (7, 5), (9, 0), (14, GL_RGB8 as i32)]).unwrap();
        assert_eq!((a.width, a.profile, a.major, a.minor, s, a.depth, a.alpha), (128, Profile::Es, 3, 2, 5, false, false));
    }

    #[test]
    fn rejects() {
        assert!(parse(&[(99, 1)]).is_err());
        assert!(parse(&[(1, -3)]).is_err());
        assert!(parse(&[(3, 7)]).is_err());
        // Multisampling, stereo and the small / float color formats are supported; unknown formats are not.
        let (a, _) = parse(&[(11, 4), (13, 1), (14, 0x8D62), (19, 0)]).unwrap();
        assert!(unsupported(&a).is_none());
        assert!(!a.preserve_drawing_buffer);
        let (a, _) = parse(&[(14, 0x1234)]).unwrap();
        assert!(unsupported(&a).is_some());
        let (a, _) = parse(&[(12, 1), (17, 1), (18, 1), (16, 1)]).unwrap();
        assert!(unsupported(&a).is_none());
    }
}
