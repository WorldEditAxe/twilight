//! EGL 1.5 over Twilight's contexts and surfaces, for the guest's `libEGL.so.1`.
//!
//! One display (any native display, the X11, surfaceless and device platforms: the handle 1). Configurations are fixed (below),
//! RGBA8 or RGB8 with or without depth and stencil, four-sample ones too; each is for OpenGL, OpenGL ES 1, 2 and 3. A context is a
//! Twilight context (ES on Twilight's ES flavour); a surface is a Twilight surface, made when it is first bound (EGL lets a surface
//! be made before any context, Twilight makes surfaces from a context). A window surface is a window of the guest's X server: at
//! each `eglSwapBuffers` its pixels are read back and put into the window ([`crate::x11`]), and its size follows the window's.
//!
//! Handles the guest holds are small numbers (`EGLDisplay`, `EGLConfig`, `EGLContext`, `EGLSurface`, `EGLSync`), passed as words.
//! Arrays of handles and `EGLAttrib` lists are guest words ([`crate::host::word`]).

use crate::host::{self, g2h};
use platform_web::surface as tws;
use std::cell::RefCell;
use std::collections::HashMap;

const EGL_SUCCESS: i32 = 0x3000;
const EGL_NOT_INITIALIZED: i32 = 0x3001;
const EGL_BAD_ACCESS: i32 = 0x3002;
const EGL_BAD_ALLOC: i32 = 0x3003;
const EGL_BAD_ATTRIBUTE: i32 = 0x3004;
const EGL_BAD_CONFIG: i32 = 0x3005;
const EGL_BAD_CONTEXT: i32 = 0x3006;
const EGL_BAD_DISPLAY: i32 = 0x3008;
const EGL_BAD_MATCH: i32 = 0x3009;
const EGL_BAD_NATIVE_WINDOW: i32 = 0x300B;
const EGL_BAD_PARAMETER: i32 = 0x300C;
const EGL_BAD_SURFACE: i32 = 0x300D;

const EGL_BUFFER_SIZE: i32 = 0x3020;
const EGL_ALPHA_SIZE: i32 = 0x3021;
const EGL_BLUE_SIZE: i32 = 0x3022;
const EGL_GREEN_SIZE: i32 = 0x3023;
const EGL_RED_SIZE: i32 = 0x3024;
const EGL_DEPTH_SIZE: i32 = 0x3025;
const EGL_STENCIL_SIZE: i32 = 0x3026;
const EGL_CONFIG_CAVEAT: i32 = 0x3027;
const EGL_CONFIG_ID: i32 = 0x3028;
const EGL_LEVEL: i32 = 0x3029;
const EGL_MAX_PBUFFER_HEIGHT: i32 = 0x302A;
const EGL_MAX_PBUFFER_PIXELS: i32 = 0x302B;
const EGL_MAX_PBUFFER_WIDTH: i32 = 0x302C;
const EGL_NATIVE_RENDERABLE: i32 = 0x302D;
const EGL_NATIVE_VISUAL_ID: i32 = 0x302E;
const EGL_NATIVE_VISUAL_TYPE: i32 = 0x302F;
const EGL_SAMPLES: i32 = 0x3031;
const EGL_SAMPLE_BUFFERS: i32 = 0x3032;
const EGL_SURFACE_TYPE: i32 = 0x3033;
const EGL_TRANSPARENT_TYPE: i32 = 0x3034;
const EGL_NONE: i32 = 0x3038;
const EGL_BIND_TO_TEXTURE_RGB: i32 = 0x3039;
const EGL_BIND_TO_TEXTURE_RGBA: i32 = 0x303A;
const EGL_MIN_SWAP_INTERVAL: i32 = 0x303B;
const EGL_MAX_SWAP_INTERVAL: i32 = 0x303C;
const EGL_LUMINANCE_SIZE: i32 = 0x303D;
const EGL_ALPHA_MASK_SIZE: i32 = 0x303E;
const EGL_COLOR_BUFFER_TYPE: i32 = 0x303F;
const EGL_RENDERABLE_TYPE: i32 = 0x3040;
const EGL_MATCH_NATIVE_PIXMAP: i32 = 0x3041;
const EGL_CONFORMANT: i32 = 0x3042;
const EGL_RGB_BUFFER: i32 = 0x308E;
const EGL_DONT_CARE: i32 = -1;

const EGL_PBUFFER_BIT: i32 = 0x1;
const EGL_WINDOW_BIT: i32 = 0x4;
const EGL_OPENGL_ES_BIT: i32 = 0x1;
const EGL_OPENGL_ES2_BIT: i32 = 0x4;
const EGL_OPENGL_BIT: i32 = 0x8;
const EGL_OPENGL_ES3_BIT: i32 = 0x40;
const RENDERABLE: i32 = EGL_OPENGL_ES_BIT | EGL_OPENGL_ES2_BIT | EGL_OPENGL_BIT | EGL_OPENGL_ES3_BIT;

const EGL_VENDOR: i32 = 0x3053;
const EGL_VERSION: i32 = 0x3054;
const EGL_EXTENSIONS: i32 = 0x3055;
const EGL_CLIENT_APIS: i32 = 0x308D;
const EGL_HEIGHT: i32 = 0x3056;
const EGL_WIDTH: i32 = 0x3057;
const EGL_LARGEST_PBUFFER: i32 = 0x3058;
const EGL_RENDER_BUFFER: i32 = 0x3086;
const EGL_BACK_BUFFER: i32 = 0x3084;
const EGL_SINGLE_BUFFER: i32 = 0x3085;
const EGL_SWAP_BEHAVIOR: i32 = 0x3093;
const EGL_BUFFER_DESTROYED: i32 = 0x3095;
const EGL_CONTEXT_CLIENT_TYPE: i32 = 0x3097;
const EGL_CONTEXT_CLIENT_VERSION: i32 = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30FB;
const EGL_CONTEXT_FLAGS_KHR: i32 = 0x30FC;
const EGL_CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
const EGL_CONTEXT_OPENGL_DEBUG: i32 = 0x31B0;
const EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE: i32 = 0x31B1;
const EGL_CONTEXT_OPENGL_ROBUST_ACCESS: i32 = 0x31B2;
const EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY: i32 = 0x31BD;
const EGL_CONTEXT_OPENGL_NO_ERROR_KHR: i32 = 0x31B3;
const EGL_OPENGL_ES_API: u32 = 0x30A0;
const EGL_OPENGL_API: u32 = 0x30A2;
const EGL_DRAW: i32 = 0x3059;
const EGL_READ: i32 = 0x305A;
const EGL_GL_COLORSPACE: i32 = 0x309D;

const EGL_PLATFORM_X11: u32 = 0x31D5;
const EGL_PLATFORM_SURFACELESS: u32 = 0x31DD;
const EGL_PLATFORM_DEVICE: u32 = 0x313F;
const EGL_PLATFORM_GBM: u32 = 0x31D7;

const EGL_SYNC_FENCE: u32 = 0x30F9;
const EGL_SYNC_STATUS: i32 = 0x30F1;
const EGL_SIGNALED: i32 = 0x30F2;
const EGL_SYNC_TYPE: i32 = 0x30F7;
const EGL_SYNC_CONDITION: i32 = 0x30F8;
const EGL_SYNC_PRIOR_COMMANDS_COMPLETE: i32 = 0x30F0;
const EGL_CONDITION_SATISFIED: i32 = 0x30F6;

const DISPLAY: u32 = 1;

/// A configuration: color bits (r, g, b, a), depth, stencil, samples.
#[derive(Clone, Copy)]
pub(crate) struct Config {
    pub rgba: [i32; 4],
    pub depth: i32,
    pub stencil: i32,
    pub samples: i32,
}

pub(crate) const CONFIGS: [Config; 8] = [
    Config { rgba: [8, 8, 8, 8], depth: 24, stencil: 8, samples: 0 },
    Config { rgba: [8, 8, 8, 0], depth: 24, stencil: 8, samples: 0 },
    Config { rgba: [8, 8, 8, 8], depth: 0, stencil: 0, samples: 0 },
    Config { rgba: [8, 8, 8, 0], depth: 0, stencil: 0, samples: 0 },
    Config { rgba: [8, 8, 8, 8], depth: 24, stencil: 0, samples: 0 },
    Config { rgba: [8, 8, 8, 0], depth: 24, stencil: 0, samples: 0 },
    Config { rgba: [8, 8, 8, 8], depth: 24, stencil: 8, samples: 4 },
    Config { rgba: [8, 8, 8, 0], depth: 24, stencil: 8, samples: 4 },
];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Window(u32),
    Pbuffer,
}

struct Surf {
    kind: Kind,
    config: usize,
    width: u32,
    height: u32,
    /// The window's depth (for PutImage).
    depth: u8,
    /// Twilight's surface, once made.
    tw: u32,
    /// A context has set its viewport to this surface's size.
    viewport_set: Vec<u32>,
    pixels: Vec<u8>,
}

struct Ctx {
    tw: u32,
    config: usize,
    api: u32,
    version: (i32, i32),
}

struct Sync {
    signaled: bool,
}

#[derive(Default)]
struct State {
    error: i32,
    api: u32,
    initialized: bool,
    next: u32,
    surfaces: HashMap<u32, Surf>,
    contexts: HashMap<u32, Ctx>,
    syncs: HashMap<u32, Sync>,
    current: (u32, u32, u32),
}

thread_local! {
    static S: RefCell<State> = RefCell::new(State { error: EGL_SUCCESS, api: EGL_OPENGL_ES_API, next: 1, ..State::default() });
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    S.with(|s| f(&mut s.borrow_mut()))
}

fn fail<R>(code: i32, r: R) -> R {
    with(|s| s.error = code);
    r
}

fn ok<R>(r: R) -> R {
    with(|s| s.error = EGL_SUCCESS);
    r
}

/// An `EGLint` attribute list (pairs ending at EGL_NONE).
///
/// # Safety
/// `p` is null or a list ending at EGL_NONE.
unsafe fn int_list(p: *const i32) -> Vec<(i32, i32)> {
    let mut v = Vec::new();
    if p.is_null() {
        return v;
    }
    let mut i = 0;
    // SAFETY: per the contract.
    unsafe {
        while *p.add(i) != EGL_NONE && i < 512 {
            v.push((*p.add(i), *p.add(i + 1)));
            i += 2;
        }
    }
    v
}

/// An `EGLAttrib` list (guest words) at guest address `g`.
///
/// # Safety
/// `g` is 0 or a guest list ending at EGL_NONE.
unsafe fn attrib_list(g: u32) -> Vec<(i32, i32)> {
    let mut v = Vec::new();
    if g == 0 {
        return v;
    }
    let mut i = 0;
    // SAFETY: per the contract.
    unsafe {
        while host::guest_word(u64::from(g), i) as i32 != EGL_NONE && i < 512 {
            v.push((host::guest_word(u64::from(g), i) as i32, host::guest_word(u64::from(g), i + 1) as i32));
            i += 2;
        }
    }
    v
}

pub(crate) fn visual() -> u32 {
    crate::x11::with(|c| Some(c.root_visual)).unwrap_or(0)
}

pub(crate) fn config_attrib(i: usize, attr: i32) -> Option<i32> {
    let c = CONFIGS[i];
    Some(match attr {
        EGL_BUFFER_SIZE => c.rgba.iter().sum(),
        EGL_RED_SIZE => c.rgba[0],
        EGL_GREEN_SIZE => c.rgba[1],
        EGL_BLUE_SIZE => c.rgba[2],
        EGL_ALPHA_SIZE => c.rgba[3],
        EGL_DEPTH_SIZE => c.depth,
        EGL_STENCIL_SIZE => c.stencil,
        EGL_SAMPLES => c.samples,
        EGL_SAMPLE_BUFFERS => i32::from(c.samples > 0),
        EGL_CONFIG_ID => i as i32 + 1,
        EGL_CONFIG_CAVEAT => EGL_NONE,
        EGL_LEVEL | EGL_LUMINANCE_SIZE | EGL_ALPHA_MASK_SIZE | EGL_MIN_SWAP_INTERVAL => 0,
        EGL_MAX_SWAP_INTERVAL => 1,
        EGL_MAX_PBUFFER_WIDTH | EGL_MAX_PBUFFER_HEIGHT => 8192,
        EGL_MAX_PBUFFER_PIXELS => 8192 * 8192,
        EGL_NATIVE_RENDERABLE => 1,
        EGL_NATIVE_VISUAL_ID => visual() as i32,
        EGL_NATIVE_VISUAL_TYPE => 4, // TrueColor
        EGL_SURFACE_TYPE => EGL_WINDOW_BIT | EGL_PBUFFER_BIT,
        EGL_TRANSPARENT_TYPE => EGL_NONE,
        EGL_BIND_TO_TEXTURE_RGB | EGL_BIND_TO_TEXTURE_RGBA => 0,
        EGL_COLOR_BUFFER_TYPE => EGL_RGB_BUFFER,
        EGL_RENDERABLE_TYPE | EGL_CONFORMANT => RENDERABLE,
        _ => return None,
    })
}

fn matches(i: usize, want: &[(i32, i32)]) -> bool {
    for &(k, v) in want {
        if v == EGL_DONT_CARE {
            continue;
        }
        let Some(have) = config_attrib(i, k) else { continue };
        let good = match k {
            EGL_RED_SIZE | EGL_GREEN_SIZE | EGL_BLUE_SIZE | EGL_ALPHA_SIZE | EGL_DEPTH_SIZE | EGL_STENCIL_SIZE | EGL_BUFFER_SIZE
            | EGL_SAMPLES | EGL_SAMPLE_BUFFERS => have >= v,
            EGL_SURFACE_TYPE | EGL_RENDERABLE_TYPE | EGL_CONFORMANT => have & v == v,
            EGL_CONFIG_ID | EGL_NATIVE_VISUAL_ID | EGL_LEVEL | EGL_COLOR_BUFFER_TYPE | EGL_TRANSPARENT_TYPE | EGL_CONFIG_CAVEAT => have == v,
            EGL_NATIVE_RENDERABLE => v == 0 || have != 0,
            EGL_MATCH_NATIVE_PIXMAP => true,
            _ => true,
        };
        if !good {
            return false;
        }
    }
    true
}

fn check_display(dpy: u32) -> bool {
    if dpy != DISPLAY {
        return fail(EGL_BAD_DISPLAY, false);
    }
    if !with(|s| s.initialized) {
        return fail(EGL_NOT_INITIALIZED, false);
    }
    true
}

fn config_index(c: u32) -> Option<usize> {
    let i = c as usize;
    (1..=CONFIGS.len()).contains(&i).then(|| i - 1)
}

#[no_mangle]
pub extern "C" fn eglGetError() -> i32 {
    with(|s| std::mem::replace(&mut s.error, EGL_SUCCESS))
}

#[no_mangle]
pub extern "C" fn eglGetDisplay(_native: u32) -> u32 {
    ok(DISPLAY)
}

#[no_mangle]
pub extern "C" fn eglGetPlatformDisplay(platform: u32, _native: u32, _attribs: u32) -> u32 {
    match platform {
        EGL_PLATFORM_X11 | EGL_PLATFORM_SURFACELESS | EGL_PLATFORM_DEVICE | EGL_PLATFORM_GBM => ok(DISPLAY),
        _ => fail(EGL_BAD_PARAMETER, 0),
    }
}

/// # Safety
/// `attribs` is null or an EGLint list.
#[no_mangle]
pub unsafe extern "C" fn eglGetPlatformDisplayEXT(platform: u32, native: u32, _attribs: *const i32) -> u32 {
    eglGetPlatformDisplay(platform, native, 0)
}

/// # Safety
/// `major` and `minor` are null or writable.
#[no_mangle]
pub unsafe extern "C" fn eglInitialize(dpy: u32, major: *mut i32, minor: *mut i32) -> u32 {
    if dpy != DISPLAY {
        return fail(EGL_BAD_DISPLAY, 0);
    }
    with(|s| s.initialized = true);
    // SAFETY: per the contract.
    unsafe {
        if !major.is_null() {
            *major = 1;
        }
        if !minor.is_null() {
            *minor = 5;
        }
    }
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglTerminate(dpy: u32) -> u32 {
    if dpy != DISPLAY {
        return fail(EGL_BAD_DISPLAY, 0);
    }
    with(|s| s.initialized = false);
    ok(1)
}

static CLIENT_EXTENSIONS: &[u8] = b"EGL_EXT_client_extensions EGL_EXT_platform_base EGL_KHR_platform_x11 EGL_EXT_platform_x11 EGL_MESA_platform_surfaceless EGL_EXT_platform_device EGL_KHR_debug\0";
static DISPLAY_EXTENSIONS: &[u8] = b"EGL_KHR_create_context EGL_KHR_surfaceless_context EGL_KHR_no_config_context EGL_KHR_fence_sync EGL_KHR_reusable_sync EGL_KHR_wait_sync EGL_KHR_gl_colorspace EGL_EXT_create_context_robustness EGL_KHR_create_context_no_error EGL_KHR_get_all_proc_addresses EGL_KHR_client_get_all_proc_addresses\0";

#[no_mangle]
pub extern "C" fn eglQueryString(dpy: u32, name: i32) -> *const u8 {
    if dpy == 0 && name == EGL_EXTENSIONS {
        return ok(CLIENT_EXTENSIONS.as_ptr());
    }
    if dpy == 0 && name == EGL_VERSION {
        return ok(b"1.5 Twilight\0".as_ptr());
    }
    if !check_display(dpy) {
        return std::ptr::null();
    }
    ok(match name {
        EGL_VENDOR => b"Twilight\0".as_ptr(),
        EGL_VERSION => b"1.5 Twilight\0".as_ptr(),
        EGL_EXTENSIONS => DISPLAY_EXTENSIONS.as_ptr(),
        EGL_CLIENT_APIS => b"OpenGL OpenGL_ES\0".as_ptr(),
        _ => return fail(EGL_BAD_PARAMETER, std::ptr::null()),
    })
}

/// Writes configuration handles to a guest array of `size` words; their number to `num`.
///
/// # Safety
/// `configs` is 0 or a guest array of `size` words; `num` null or writable.
unsafe fn put_configs(list: &[usize], configs: u32, size: i32, num: *mut i32) {
    let n = if configs == 0 { list.len() } else { list.len().min(size.max(0) as usize) };
    if configs != 0 {
        let p = g2h::<u8>(u64::from(configs));
        for (k, &i) in list.iter().take(n).enumerate() {
            // SAFETY: per the contract.
            unsafe { host::write_word(p.add(k * host::word() as usize), i as u64 + 1) };
        }
    }
    if !num.is_null() {
        // SAFETY: per the contract.
        unsafe { *num = n as i32 };
    }
}

/// # Safety
/// See [`put_configs`].
#[no_mangle]
pub unsafe extern "C" fn eglGetConfigs(dpy: u32, configs: u32, size: i32, num: *mut i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    if num.is_null() {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    let all: Vec<usize> = (0..CONFIGS.len()).collect();
    // SAFETY: per the contract.
    unsafe { put_configs(&all, configs, size, num) };
    ok(1)
}

/// # Safety
/// `attribs` is null or an EGLint list; see [`put_configs`].
#[no_mangle]
pub unsafe extern "C" fn eglChooseConfig(dpy: u32, attribs: *const i32, configs: u32, size: i32, num: *mut i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    if num.is_null() {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    // SAFETY: per the contract.
    let want = unsafe { int_list(attribs) };
    // EGL's default is EGL_WINDOW_BIT and EGL_OPENGL_ES_BIT, both of which every configuration has.
    let mut list: Vec<usize> = (0..CONFIGS.len()).filter(|&i| matches(i, &want)).collect();
    // EGL's order: smaller buffers first where nothing was asked (no samples, then fewer depth and stencil bits)
    let asked = |k: i32| want.iter().any(|&(a, v)| a == k && v > 0);
    list.sort_by_key(|&i| {
        let c = CONFIGS[i];
        (c.samples, if asked(EGL_DEPTH_SIZE) { 0 } else { c.depth }, if asked(EGL_STENCIL_SIZE) { 0 } else { c.stencil }, i)
    });
    // SAFETY: per the contract.
    unsafe { put_configs(&list, configs, size, num) };
    ok(1)
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn eglGetConfigAttrib(dpy: u32, config: u32, attr: i32, value: *mut i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some(i) = config_index(config) else { return fail(EGL_BAD_CONFIG, 0) };
    let Some(v) = config_attrib(i, attr) else { return fail(EGL_BAD_ATTRIBUTE, 0) };
    if value.is_null() {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    // SAFETY: per the contract.
    unsafe { *value = v };
    ok(1)
}

fn new_handle(s: &mut State) -> u32 {
    let h = s.next;
    s.next += 1;
    h
}

fn window_surface(dpy: u32, config: u32, window: u32, attrs: &[(i32, i32)]) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some(ci) = config_index(config) else { return fail(EGL_BAD_CONFIG, 0) };
    if window == 0 {
        return fail(EGL_BAD_NATIVE_WINDOW, 0);
    }
    for &(k, _) in attrs {
        if !matches!(k, EGL_RENDER_BUFFER | EGL_GL_COLORSPACE | 0x3087 /* VG colorspace */ | 0x3088) {
            return fail(EGL_BAD_ATTRIBUTE, 0);
        }
    }
    // The window may not be on the server yet: the program's own connection has not sent it (a program that opened EGL with the
    // default display, whose connection the front library cannot flush). The surface is made all the same, and takes the window's size
    // at the next make current or swap.
    let (w, h, depth) = match crate::x11::with(|c| c.geometry(window)) {
        Some(g) => g,
        None if crate::x11::with(|_| Some(())).is_some() => (1, 1, 24),
        None => {
            host::log(&format!("twilight: EGL window surface: the X server cannot be reached (DISPLAY {:?})", host::getenv("DISPLAY")));
            return fail(EGL_BAD_NATIVE_WINDOW, 0);
        }
    };
    with(|s| {
        let hdl = new_handle(s);
        s.surfaces.insert(hdl, Surf { kind: Kind::Window(window), config: ci, width: w.max(1), height: h.max(1), depth, tw: 0, viewport_set: Vec::new(), pixels: Vec::new() });
        s.error = EGL_SUCCESS;
        hdl
    })
}

/// # Safety
/// `attribs` is null or an EGLint list.
#[no_mangle]
pub unsafe extern "C" fn eglCreateWindowSurface(dpy: u32, config: u32, window: u32, attribs: *const i32) -> u32 {
    // SAFETY: per the contract.
    window_surface(dpy, config, window, &unsafe { int_list(attribs) })
}

/// The platform form: `window` points to the guest's `Window` (an XID in a word).
///
/// # Safety
/// `attribs` is 0 or a guest EGLAttrib list; `window` a guest word.
#[no_mangle]
pub unsafe extern "C" fn eglCreatePlatformWindowSurface(dpy: u32, config: u32, window: u32, attribs: u32) -> u32 {
    if window == 0 {
        return fail(EGL_BAD_NATIVE_WINDOW, 0);
    }
    // SAFETY: per the contract.
    let xid = unsafe { host::guest_word(u64::from(window), 0) } as u32;
    // SAFETY: as above.
    window_surface(dpy, config, xid, &unsafe { attrib_list(attribs) })
}

/// # Safety
/// `attribs` is null or an EGLint list; `window` a guest word.
#[no_mangle]
pub unsafe extern "C" fn eglCreatePlatformWindowSurfaceEXT(dpy: u32, config: u32, window: u32, attribs: *const i32) -> u32 {
    if window == 0 {
        return fail(EGL_BAD_NATIVE_WINDOW, 0);
    }
    // SAFETY: per the contract.
    let xid = unsafe { host::guest_word(u64::from(window), 0) } as u32;
    // SAFETY: as above.
    window_surface(dpy, config, xid, &unsafe { int_list(attribs) })
}

/// # Safety
/// `attribs` is null or an EGLint list.
#[no_mangle]
pub unsafe extern "C" fn eglCreatePbufferSurface(dpy: u32, config: u32, attribs: *const i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some(ci) = config_index(config) else { return fail(EGL_BAD_CONFIG, 0) };
    let (mut w, mut h) = (0, 0);
    // SAFETY: per the contract.
    for (k, v) in unsafe { int_list(attribs) } {
        match k {
            EGL_WIDTH => w = v,
            EGL_HEIGHT => h = v,
            EGL_LARGEST_PBUFFER | EGL_GL_COLORSPACE | 0x3080 | 0x3081 | 0x3082 => {}
            _ => return fail(EGL_BAD_ATTRIBUTE, 0),
        }
    }
    if w < 0 || h < 0 {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    with(|s| {
        let hdl = new_handle(s);
        s.surfaces.insert(hdl, Surf { kind: Kind::Pbuffer, config: ci, width: w.max(1) as u32, height: h.max(1) as u32, depth: 24, tw: 0, viewport_set: Vec::new(), pixels: Vec::new() });
        s.error = EGL_SUCCESS;
        hdl
    })
}

#[no_mangle]
pub extern "C" fn eglCreatePixmapSurface(_dpy: u32, _config: u32, _pixmap: u32, _attribs: u32) -> u32 {
    fail(EGL_BAD_MATCH, 0)
}

#[no_mangle]
pub extern "C" fn eglCreatePlatformPixmapSurface(_dpy: u32, _config: u32, _pixmap: u32, _attribs: u32) -> u32 {
    fail(EGL_BAD_MATCH, 0)
}

#[no_mangle]
pub extern "C" fn eglCreatePbufferFromClientBuffer(_dpy: u32, _t: u32, _b: u32, _c: u32, _a: u32) -> u32 {
    fail(EGL_BAD_PARAMETER, 0)
}

#[no_mangle]
pub extern "C" fn eglDestroySurface(dpy: u32, surface: u32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some(s) = with(|s| s.surfaces.remove(&surface)) else { return fail(EGL_BAD_SURFACE, 0) };
    if s.tw != 0 {
        tws::twilight_surface_destroy(s.tw);
    }
    if let Kind::Window(w) = s.kind {
        crate::x11::with(|c| {
            c.forget(w);
            Some(())
        });
    }
    ok(1)
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn eglQuerySurface(dpy: u32, surface: u32, attr: i32, value: *mut i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let v = with(|s| {
        let sf = s.surfaces.get(&surface)?;
        Some(match attr {
            EGL_WIDTH => Ok(sf.width as i32),
            EGL_HEIGHT => Ok(sf.height as i32),
            EGL_CONFIG_ID => Ok(sf.config as i32 + 1),
            EGL_RENDER_BUFFER => Ok(if matches!(sf.kind, Kind::Window(_)) { EGL_BACK_BUFFER } else { EGL_SINGLE_BUFFER }),
            EGL_SWAP_BEHAVIOR => Ok(EGL_BUFFER_DESTROYED),
            EGL_LARGEST_PBUFFER => Ok(0),
            0x3090 | 0x3091 | 0x3092 => Ok(-1), // horizontal/vertical resolution, pixel aspect ratio: unknown
            0x3099 => Ok(0x309A),               // EGL_MULTISAMPLE_RESOLVE: default
            EGL_GL_COLORSPACE => Ok(0x3089),    // linear
            _ => Err(()),
        })
    });
    match v {
        None => fail(EGL_BAD_SURFACE, 0),
        Some(Err(())) => fail(EGL_BAD_ATTRIBUTE, 0),
        Some(Ok(v)) => {
            if !value.is_null() {
                // SAFETY: per the contract.
                unsafe { *value = v };
            }
            ok(1)
        }
    }
}

#[no_mangle]
pub extern "C" fn eglSurfaceAttrib(dpy: u32, surface: u32, _attr: i32, _value: i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    if with(|s| s.surfaces.contains_key(&surface)) { ok(1) } else { fail(EGL_BAD_SURFACE, 0) }
}

#[no_mangle]
pub extern "C" fn eglBindTexImage(_dpy: u32, _surface: u32, _buffer: i32) -> u32 {
    fail(EGL_BAD_MATCH, 0)
}

#[no_mangle]
pub extern "C" fn eglReleaseTexImage(_dpy: u32, _surface: u32, _buffer: i32) -> u32 {
    fail(EGL_BAD_MATCH, 0)
}

#[no_mangle]
pub extern "C" fn eglBindAPI(api: u32) -> u32 {
    if api != EGL_OPENGL_ES_API && api != EGL_OPENGL_API {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    with(|s| s.api = api);
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglQueryAPI() -> u32 {
    with(|s| s.api)
}

/// # Safety
/// `attribs` is null or an EGLint list.
#[no_mangle]
pub unsafe extern "C" fn eglCreateContext(dpy: u32, config: u32, share: u32, attribs: *const i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    // EGL_NO_CONFIG_KHR: the first configuration's buffers for the context's own
    let ci = if config == 0 { 0 } else {
        match config_index(config) {
            Some(i) => i,
            None => return fail(EGL_BAD_CONFIG, 0),
        }
    };
    let api = with(|s| s.api);
    let (mut major, mut minor, mut profile_mask, mut flags) = (if api == EGL_OPENGL_ES_API { 1 } else { 1 }, 0, 1, 0);
    let (mut robust, mut no_error) = (false, false);
    // SAFETY: per the contract.
    for (k, v) in unsafe { int_list(attribs) } {
        match k {
            EGL_CONTEXT_CLIENT_VERSION => major = v,
            EGL_CONTEXT_MINOR_VERSION => minor = v,
            EGL_CONTEXT_OPENGL_PROFILE_MASK => profile_mask = v,
            EGL_CONTEXT_FLAGS_KHR => flags = v,
            EGL_CONTEXT_OPENGL_DEBUG => flags |= i32::from(v != 0),
            EGL_CONTEXT_OPENGL_FORWARD_COMPATIBLE => flags |= 2 * i32::from(v != 0),
            EGL_CONTEXT_OPENGL_ROBUST_ACCESS => robust = v != 0,
            EGL_CONTEXT_OPENGL_NO_ERROR_KHR => no_error = v != 0,
            EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY | 0x3138 /* EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY_EXT */ | 0x30BF /* robust EXT */ => {}
            _ => return fail(EGL_BAD_ATTRIBUTE, 0),
        }
    }
    let share_tw = if share == 0 { 0 } else {
        match with(|s| s.contexts.get(&share).map(|c| c.tw)) {
            Some(t) => t,
            None => return fail(EGL_BAD_CONTEXT, 0),
        }
    };
    let c = CONFIGS[ci];
    // profile: 0 core, 1 compatibility, 2 ES
    let (profile, gles) = if api == EGL_OPENGL_ES_API {
        (2, 1)
    } else if profile_mask & 1 != 0 && (major, minor) >= (3, 2) {
        (0, 0)
    } else {
        (1, 0)
    };
    // An OpenGL context without a version: the newest Twilight has (EGL: "the version returned may be any version compatible").
    if api == EGL_OPENGL_API && (major, minor) < (3, 2) {
        (major, minor) = (4, 6);
    }
    if api == EGL_OPENGL_ES_API && major == 3 && minor == 0 {
        minor = 2;
    }
    let list: Vec<i32> = vec![
        1, 1, 2, 1, 3, profile, 4, major, 5, minor, 6, flags & 3, 7, share_tw as i32,
        8, i32::from(c.rgba[3] > 0), 9, i32::from(c.depth > 0), 10, i32::from(c.stencil > 0), 11, c.samples,
        17, i32::from(robust || flags & 4 != 0), 18, i32::from(no_error), 20, gles,
    ];
    // SAFETY: a valid list of pairs.
    let tw = unsafe { tws::twilight_context_create_attribs(list.as_ptr(), list.len() as u32, std::ptr::null(), 0) };
    if tw == 0 {
        let mut msg = vec![0u8; 256];
        // SAFETY: a valid buffer.
        let n = unsafe { tws::twilight_last_error(msg.as_mut_ptr(), msg.len() as u32) } as usize;
        host::log(&format!("twilight: eglCreateContext: {}", String::from_utf8_lossy(&msg[..n.min(msg.len())])));
        return fail(EGL_BAD_MATCH, 0);
    }
    with(|s| {
        let h = new_handle(s);
        s.contexts.insert(h, Ctx { tw, config: ci, api, version: (major, minor) });
        s.error = EGL_SUCCESS;
        h
    })
}

#[no_mangle]
pub extern "C" fn eglDestroyContext(dpy: u32, ctx: u32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some(c) = with(|s| s.contexts.remove(&ctx)) else { return fail(EGL_BAD_CONTEXT, 0) };
    if with(|s| s.current.2 == ctx) {
        platform_web::twilight_make_current(0);
        with(|s| s.current = (0, 0, 0));
    }
    platform_web::twilight_context_destroy(c.tw);
    ok(1)
}

/// Twilight's surface of an EGL surface, made with `tw_ctx`'s configuration the first time.
fn tw_surface(handle: u32, tw_ctx: u32) -> Option<u32> {
    let (tw, w, h, config) = with(|s| s.surfaces.get(&handle).map(|sf| (sf.tw, sf.width, sf.height, sf.config)))?;
    if tw != 0 {
        return Some(tw);
    }
    let c = CONFIGS[config];
    let list = [8, i32::from(c.rgba[3] > 0), 9, i32::from(c.depth > 0), 10, i32::from(c.stencil > 0), 11, c.samples];
    // SAFETY: a valid list of pairs.
    let t = unsafe { tws::twilight_surface_create(tw_ctx, w as i32, h as i32, list.as_ptr(), list.len() as u32) };
    if t == 0 {
        return None;
    }
    with(|s| s.surfaces.get_mut(&handle).map(|sf| sf.tw = t));
    Some(t)
}

#[no_mangle]
pub extern "C" fn eglMakeCurrent(dpy: u32, draw: u32, read: u32, ctx: u32) -> u32 {
    if ctx == 0 {
        if draw != 0 || read != 0 {
            return fail(EGL_BAD_MATCH, 0);
        }
        platform_web::twilight_make_current(0);
        with(|s| s.current = (0, 0, 0));
        return ok(1);
    }
    if !check_display(dpy) {
        return 0;
    }
    let Some(tw) = with(|s| s.contexts.get(&ctx).map(|c| c.tw)) else { return fail(EGL_BAD_CONTEXT, 0) };
    if (draw == 0) != (read == 0) {
        return fail(EGL_BAD_MATCH, 0);
    }
    if draw != 0 && !with(|s| s.surfaces.contains_key(&draw) && s.surfaces.contains_key(&read)) {
        return fail(EGL_BAD_SURFACE, 0);
    }
    // the window's size now (a resize is seen at a make current and a swap)
    if draw != 0 {
        follow_window(draw);
        if read != draw {
            follow_window(read);
        }
    }
    let (d, r) = if draw == 0 { (0, 0) } else {
        match (tw_surface(draw, tw), tw_surface(read, tw)) {
            (Some(d), Some(r)) => (d, r),
            _ => return fail(EGL_BAD_ALLOC, 0),
        }
    };
    if platform_web::twilight_make_current(tw) == 0 {
        return fail(EGL_BAD_ACCESS, 0);
    }
    if tws::twilight_bind_surface(tw, d, r) == 0 {
        return fail(EGL_BAD_MATCH, 0);
    }
    // the viewport is the surface's size the first time a context is bound to it
    if draw != 0 {
        let first = with(|s| {
            let sf = s.surfaces.get_mut(&draw)?;
            if sf.viewport_set.contains(&ctx) {
                return None;
            }
            sf.viewport_set.push(ctx);
            Some((sf.width, sf.height))
        });
        if let Some((w, h)) = first {
            tws::twilight_init_viewport(tw, w as i32, h as i32);
        }
    }
    with(|s| s.current = (draw, read, ctx));
    ok(1)
}

/// A window surface takes its window's size (when the X server says it changed).
fn follow_window(handle: u32) {
    let Some((Kind::Window(win), w0, h0, tw)) = with(|s| s.surfaces.get(&handle).map(|sf| (sf.kind, sf.width, sf.height, sf.tw))) else { return };
    let Some((w, h, depth)) = crate::x11::with(|c| c.geometry(win)) else { return };
    let (w, h) = (w.max(1), h.max(1));
    with(|s| s.surfaces.get_mut(&handle).map(|sf| sf.depth = depth));
    if (w, h) != (w0, h0) {
        if tw != 0 {
            tws::twilight_surface_resize(tw, w as i32, h as i32);
        }
        with(|s| s.surfaces.get_mut(&handle).map(|sf| { sf.width = w; sf.height = h; }));
        // a surface made before its window was there (1 x 1): the viewport a context took from it is the window's now
        if (w0, h0) == (1, 1) {
            let cur = with(|s| if s.current.0 == handle { s.contexts.get(&s.current.2).map(|c| c.tw) } else { None });
            if let Some(ctx) = cur {
                tws::twilight_init_viewport(ctx, w as i32, h as i32);
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn eglGetCurrentContext() -> u32 {
    with(|s| s.current.2)
}

#[no_mangle]
pub extern "C" fn eglGetCurrentSurface(which: i32) -> u32 {
    with(|s| match which {
        EGL_DRAW => s.current.0,
        EGL_READ => s.current.1,
        _ => 0,
    })
}

#[no_mangle]
pub extern "C" fn eglGetCurrentDisplay() -> u32 {
    with(|s| if s.current.2 != 0 { DISPLAY } else { 0 })
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn eglQueryContext(dpy: u32, ctx: u32, attr: i32, value: *mut i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some((config, api, version)) = with(|s| s.contexts.get(&ctx).map(|c| (c.config, c.api, c.version))) else { return fail(EGL_BAD_CONTEXT, 0) };
    let v = match attr {
        EGL_CONFIG_ID => config as i32 + 1,
        EGL_CONTEXT_CLIENT_TYPE => api as i32,
        EGL_CONTEXT_CLIENT_VERSION => version.0,
        EGL_RENDER_BUFFER => {
            let d = with(|s| if s.current.2 == ctx { s.surfaces.get(&s.current.0).map(|sf| sf.kind) } else { None });
            match d {
                Some(Kind::Window(_)) => EGL_BACK_BUFFER,
                Some(Kind::Pbuffer) => EGL_BACK_BUFFER,
                None => EGL_NONE,
            }
        }
        _ => return fail(EGL_BAD_ATTRIBUTE, 0),
    };
    if !value.is_null() {
        // SAFETY: per the contract.
        unsafe { *value = v };
    }
    ok(1)
}

fn finish() {
    // SAFETY: a GL command without arguments; nothing happens without a current context.
    unsafe { gl_api::gen::entry::glFinish() }
}

#[no_mangle]
pub extern "C" fn eglWaitClient() -> u32 {
    finish();
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglWaitGL() -> u32 {
    finish();
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglWaitNative(_engine: i32) -> u32 {
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglSwapBuffers(dpy: u32, surface: u32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    let Some((kind, tw, w, h, depth)) = with(|s| s.surfaces.get(&surface).map(|sf| (sf.kind, sf.tw, sf.width, sf.height, sf.depth))) else {
        return fail(EGL_BAD_SURFACE, 0);
    };
    let ctx = with(|s| if s.current.0 == surface { s.contexts.get(&s.current.2).map(|c| c.tw) } else { None });
    let Some(ctx) = ctx else { return fail(EGL_BAD_SURFACE, 0) };
    let Kind::Window(win) = kind else {
        // a pbuffer has no back buffer to show
        return ok(1);
    };
    if tw != 0 {
        let mut px = with(|s| s.surfaces.get_mut(&surface).map(|sf| std::mem::take(&mut sf.pixels))).unwrap_or_default();
        px.resize(w as usize * h as usize * 4, 0);
        // SAFETY: a buffer of the size asked.
        let r = unsafe { tws::twilight_read_surface(ctx, tw, 0, px.as_mut_ptr(), px.len() as i32) };
        if r != 0 {
            let (pw, ph) = ((r as u32) >> 16, (r as u32) & 0xFFFF);
            crate::x11::with(|c| {
                c.put_image(win, depth, pw, ph, &px[..pw as usize * ph as usize * 4])?;
                c.sync()
            });
        }
        with(|s| s.surfaces.get_mut(&surface).map(|sf| sf.pixels = px));
    }
    follow_window(surface);
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglCopyBuffers(_dpy: u32, _surface: u32, _pixmap: u32) -> u32 {
    fail(EGL_BAD_MATCH, 0)
}

#[no_mangle]
pub extern "C" fn eglSwapInterval(dpy: u32, _interval: i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglReleaseThread() -> u32 {
    platform_web::twilight_make_current(0);
    with(|s| s.current = (0, 0, 0));
    ok(1)
}

fn new_sync(dpy: u32, kind: u32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    if kind != EGL_SYNC_FENCE {
        return fail(EGL_BAD_ATTRIBUTE, 0);
    }
    // (glFlush: what was asked before it is on its way; a wait finishes it)
    // SAFETY: a GL command without arguments.
    unsafe { gl_api::gen::entry::glFlush() };
    with(|s| {
        let h = new_handle(s);
        s.syncs.insert(h, Sync { signaled: false });
        s.error = EGL_SUCCESS;
        h
    })
}

#[no_mangle]
pub extern "C" fn eglCreateSync(dpy: u32, kind: u32, _attribs: u32) -> u32 {
    new_sync(dpy, kind)
}

#[no_mangle]
pub extern "C" fn eglCreateSyncKHR(dpy: u32, kind: u32, _attribs: u32) -> u32 {
    new_sync(dpy, kind)
}

#[no_mangle]
pub extern "C" fn eglDestroySync(dpy: u32, sync: u32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    if with(|s| s.syncs.remove(&sync)).is_some() { ok(1) } else { fail(EGL_BAD_PARAMETER, 0) }
}

#[no_mangle]
pub extern "C" fn eglDestroySyncKHR(dpy: u32, sync: u32) -> u32 {
    eglDestroySync(dpy, sync)
}

#[no_mangle]
pub extern "C" fn eglClientWaitSync(dpy: u32, sync: u32, _flags: i32, _timeout: u64) -> i32 {
    if !check_display(dpy) {
        return 0;
    }
    if !with(|s| s.syncs.contains_key(&sync)) {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    finish();
    with(|s| s.syncs.get_mut(&sync).map(|y| y.signaled = true));
    ok(EGL_CONDITION_SATISFIED)
}

#[no_mangle]
pub extern "C" fn eglClientWaitSyncKHR(dpy: u32, sync: u32, flags: i32, timeout: u64) -> i32 {
    eglClientWaitSync(dpy, sync, flags, timeout)
}

#[no_mangle]
pub extern "C" fn eglWaitSync(dpy: u32, sync: u32, _flags: i32) -> u32 {
    if !check_display(dpy) {
        return 0;
    }
    if with(|s| s.syncs.contains_key(&sync)) { ok(1) } else { fail(EGL_BAD_PARAMETER, 0) }
}

#[no_mangle]
pub extern "C" fn eglWaitSyncKHR(dpy: u32, sync: u32, flags: i32) -> u32 {
    eglWaitSync(dpy, sync, flags)
}

fn sync_attrib(dpy: u32, sync: u32, attr: i32) -> Option<i32> {
    if !check_display(dpy) {
        return None;
    }
    let Some(signaled) = with(|s| s.syncs.get(&sync).map(|y| y.signaled)) else { return fail(EGL_BAD_PARAMETER, None) };
    match attr {
        EGL_SYNC_TYPE => Some(EGL_SYNC_FENCE as i32),
        EGL_SYNC_STATUS => Some(if signaled { EGL_SIGNALED } else { 0x30F3 }),
        EGL_SYNC_CONDITION => Some(EGL_SYNC_PRIOR_COMMANDS_COMPLETE),
        _ => fail(EGL_BAD_ATTRIBUTE, None),
    }
}

/// `value`: an `EGLAttrib` (a guest word).
///
/// # Safety
/// `value` is a writable guest word.
#[no_mangle]
pub unsafe extern "C" fn eglGetSyncAttrib(dpy: u32, sync: u32, attr: i32, value: u32) -> u32 {
    let Some(v) = sync_attrib(dpy, sync, attr) else { return 0 };
    // SAFETY: per the contract.
    unsafe { host::write_word(g2h(u64::from(value)), v as i64 as u64) };
    ok(1)
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn eglGetSyncAttribKHR(dpy: u32, sync: u32, attr: i32, value: *mut i32) -> u32 {
    let Some(v) = sync_attrib(dpy, sync, attr) else { return 0 };
    // SAFETY: per the contract.
    unsafe { *value = v };
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglCreateImage(_dpy: u32, _ctx: u32, _target: u32, _buffer: u32, _attribs: u32) -> u32 {
    fail(EGL_BAD_PARAMETER, 0)
}

#[no_mangle]
pub extern "C" fn eglCreateImageKHR(_dpy: u32, _ctx: u32, _target: u32, _buffer: u32, _attribs: u32) -> u32 {
    fail(EGL_BAD_PARAMETER, 0)
}

#[no_mangle]
pub extern "C" fn eglDestroyImage(_dpy: u32, _image: u32) -> u32 {
    fail(EGL_BAD_PARAMETER, 0)
}

#[no_mangle]
pub extern "C" fn eglDestroyImageKHR(dpy: u32, image: u32) -> u32 {
    eglDestroyImage(dpy, image)
}

/// The guest's address of a function of the guest's libraries (those nanite wrapped), 0 if there is none.
///
/// # Safety
/// `name` is null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn eglGetProcAddress(name: *const u8) -> u32 {
    if name.is_null() {
        return 0;
    }
    // SAFETY: per the contract.
    let n = unsafe { std::ffi::CStr::from_ptr(name.cast()) };
    host::proc_address(n.to_bytes())
}

/// One device, the GPU of the browser.
///
/// # Safety
/// `devices` is 0 or a guest array of `max` words; `num` writable.
#[no_mangle]
pub unsafe extern "C" fn eglQueryDevicesEXT(max: i32, devices: u32, num: *mut i32) -> u32 {
    if num.is_null() {
        return fail(EGL_BAD_PARAMETER, 0);
    }
    let n = if devices == 0 { 1 } else { i32::from(max > 0) };
    if devices != 0 && n > 0 {
        // SAFETY: per the contract.
        unsafe { host::write_word(g2h(u64::from(devices)), 1) };
    }
    // SAFETY: per the contract.
    unsafe { *num = n };
    ok(1)
}

#[no_mangle]
pub extern "C" fn eglQueryDeviceStringEXT(_device: u32, name: i32) -> *const u8 {
    match name {
        EGL_EXTENSIONS => ok(b"\0".as_ptr()),
        _ => fail(EGL_BAD_PARAMETER, std::ptr::null()),
    }
}

#[no_mangle]
pub extern "C" fn eglQueryDisplayAttribEXT(_dpy: u32, _attr: i32, _value: u32) -> u32 {
    fail(EGL_BAD_ATTRIBUTE, 0)
}

#[no_mangle]
pub extern "C" fn eglQueryDeviceAttribEXT(_device: u32, _attr: i32, _value: u32) -> u32 {
    fail(EGL_BAD_ATTRIBUTE, 0)
}

/// The EGL functions and their signatures for nanite (`gen.py` copies this list into `sigs.txt`).
pub const SIGNATURES: &[(&str, &str)] = &[
    ("eglGetError", ":i"), ("eglGetDisplay", "l:l"), ("eglGetPlatformDisplay", "ill:l"), ("eglGetPlatformDisplayEXT", "iln:l"),
    ("eglInitialize", "lnn:i"), ("eglTerminate", "l:i"), ("eglQueryString", "li:P"), ("eglGetConfigs", "llin:i"),
    ("eglChooseConfig", "lnlin:i"), ("eglGetConfigAttrib", "llin:i"), ("eglCreateWindowSurface", "llln:l"),
    ("eglCreatePlatformWindowSurface", "llll:l"), ("eglCreatePlatformWindowSurfaceEXT", "llln:l"), ("eglCreatePbufferSurface", "lln:l"),
    ("eglCreatePixmapSurface", "llll:l"), ("eglCreatePlatformPixmapSurface", "llll:l"), ("eglCreatePbufferFromClientBuffer", "lilll:l"),
    ("eglDestroySurface", "ll:i"), ("eglQuerySurface", "llin:i"), ("eglSurfaceAttrib", "llii:i"), ("eglBindTexImage", "lli:i"),
    ("eglReleaseTexImage", "lli:i"), ("eglBindAPI", "i:i"), ("eglQueryAPI", ":i"), ("eglCreateContext", "llln:l"),
    ("eglDestroyContext", "ll:i"), ("eglMakeCurrent", "llll:i"), ("eglGetCurrentContext", ":l"), ("eglGetCurrentSurface", "i:l"),
    ("eglGetCurrentDisplay", ":l"), ("eglQueryContext", "llin:i"), ("eglWaitClient", ":i"), ("eglWaitGL", ":i"), ("eglWaitNative", "i:i"),
    ("eglSwapBuffers", "ll:i"), ("eglCopyBuffers", "lll:i"), ("eglSwapInterval", "li:i"), ("eglReleaseThread", ":i"),
    ("eglCreateSync", "lil:l"), ("eglCreateSyncKHR", "lil:l"), ("eglDestroySync", "ll:i"), ("eglDestroySyncKHR", "ll:i"),
    ("eglClientWaitSync", "llij:i"), ("eglClientWaitSyncKHR", "llij:i"), ("eglWaitSync", "lli:i"), ("eglWaitSyncKHR", "lli:i"),
    ("eglGetSyncAttrib", "llil:i"), ("eglGetSyncAttribKHR", "llin:i"), ("eglCreateImage", "lllll:l"), ("eglCreateImageKHR", "lllll:l"),
    ("eglDestroyImage", "ll:i"), ("eglDestroyImageKHR", "ll:i"), ("eglGetProcAddress", "n:l"), ("eglQueryDevicesEXT", "iln:i"),
    ("eglQueryDeviceStringEXT", "li:P"), ("eglQueryDisplayAttribEXT", "lil:i"), ("eglQueryDeviceAttribEXT", "lil:i"),
];
