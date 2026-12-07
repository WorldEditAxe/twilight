//! GLX 1.4 for the guest's libGL.so.1, over this module's EGL ([`crate::egl`]): a GLX context is an EGL context of the OpenGL API (an
//! ES one for GLX_CONTEXT_ES2_PROFILE_BIT_EXT), a drawable (an X window, a GLX window, a GLX pbuffer) an EGL surface made the first time
//! it is bound, and `glXSwapBuffers` the window surface's swap, which puts the frame into the window. The configurations are EGL's, each
//! with the X screen's root visual. What has to be guest code (an XVisualInfo from the program's Xlib, arrays it frees with XFree, the
//! flush of its X connection) is in nanite's front library (nanite/guest/twilight-front.c), which calls the `__nb_*` functions here.

use crate::egl::{self, CONFIGS};
use crate::host::{self, g2h};
use std::cell::RefCell;
use std::collections::HashMap;

const DPY: u32 = 1;

const GLX_USE_GL: i32 = 1;
const GLX_BUFFER_SIZE: i32 = 2;
const GLX_LEVEL: i32 = 3;
const GLX_RGBA: i32 = 4;
const GLX_DOUBLEBUFFER: i32 = 5;
const GLX_STEREO: i32 = 6;
const GLX_AUX_BUFFERS: i32 = 7;
const GLX_RED_SIZE: i32 = 8;
const GLX_GREEN_SIZE: i32 = 9;
const GLX_BLUE_SIZE: i32 = 10;
const GLX_ALPHA_SIZE: i32 = 11;
const GLX_DEPTH_SIZE: i32 = 12;
const GLX_STENCIL_SIZE: i32 = 13;
const GLX_ACCUM_RED_SIZE: i32 = 14;
const GLX_ACCUM_ALPHA_SIZE: i32 = 17;
const GLX_CONFIG_CAVEAT: i32 = 0x20;
const GLX_X_VISUAL_TYPE: i32 = 0x22;
const GLX_TRANSPARENT_TYPE: i32 = 0x23;
const GLX_TRANSPARENT_INDEX_VALUE: i32 = 0x24;
const GLX_TRANSPARENT_ALPHA_VALUE: i32 = 0x28;
const GLX_NONE: i32 = 0x8000;
const GLX_TRUE_COLOR: i32 = 0x8002;
const GLX_VISUAL_ID: i32 = 0x800B;
const GLX_DRAWABLE_TYPE: i32 = 0x8010;
const GLX_RENDER_TYPE: i32 = 0x8011;
const GLX_X_RENDERABLE: i32 = 0x8012;
const GLX_FBCONFIG_ID: i32 = 0x8013;
const GLX_RGBA_TYPE: i32 = 0x8014;
const GLX_MAX_PBUFFER_WIDTH: i32 = 0x8016;
const GLX_MAX_PBUFFER_HEIGHT: i32 = 0x8017;
const GLX_MAX_PBUFFER_PIXELS: i32 = 0x8018;
const GLX_PRESERVED_CONTENTS: i32 = 0x801B;
const GLX_LARGEST_PBUFFER: i32 = 0x801C;
const GLX_WIDTH: i32 = 0x801D;
const GLX_HEIGHT: i32 = 0x801E;
const GLX_SCREEN: i32 = 0x800C;
const GLX_SAMPLE_BUFFERS: i32 = 100000;
const GLX_SAMPLES: i32 = 100001;
const GLX_FRAMEBUFFER_SRGB_CAPABLE: i32 = 0x20B2;
const GLX_DONT_CARE: i32 = -1;
const GLX_WINDOW_BIT: i32 = 1;
const GLX_PBUFFER_BIT: i32 = 4;
const GLX_RGBA_BIT: i32 = 1;
const GLX_VENDOR: i32 = 1;
const GLX_VERSION: i32 = 2;
const GLX_EXTENSIONS: i32 = 3;
const GLX_CONTEXT_MAJOR_VERSION_ARB: i32 = 0x2091;
const GLX_CONTEXT_MINOR_VERSION_ARB: i32 = 0x2092;
const GLX_CONTEXT_FLAGS_ARB: i32 = 0x2094;
const GLX_CONTEXT_PROFILE_MASK_ARB: i32 = 0x9126;
const GLX_RENDER_TYPE_ARB: i32 = 0x8011;

/// EGL's
const EGL_NONE: i32 = 0x3038;

#[derive(Default)]
struct State {
    /// the configurations of the last choice (`__nb_glx_fetch`)
    chosen: Vec<usize>,
    /// drawable (an XID, or a pbuffer's id) -> (EGL surface, configuration)
    surfaces: HashMap<u32, u32>,
    /// GLX context (an EGL context) -> its configuration
    contexts: HashMap<u32, usize>,
    current: (u32, u32, u32),
    next_pbuffer: u32,
    initialized: bool,
}

thread_local! {
    static S: RefCell<State> = RefCell::new(State { next_pbuffer: 0x7f00_0000, ..State::default() });
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    S.with(|s| f(&mut s.borrow_mut()))
}

fn init() {
    if !with(|s| std::mem::replace(&mut s.initialized, true)) {
        // SAFETY: null outputs.
        unsafe { egl::eglInitialize(DPY, std::ptr::null_mut(), std::ptr::null_mut()) };
    }
}

/// A GLX attribute list (pairs ending at None, 0), with `legacy` the glXChooseVisual form (GLX_RGBA, GLX_DOUBLEBUFFER and GLX_STEREO
/// alone, true when present).
///
/// # Safety
/// `p` is null or a list ending at 0.
unsafe fn attribs(p: *const i32, legacy: bool) -> Vec<(i32, i32)> {
    let mut v = Vec::new();
    if p.is_null() {
        return v;
    }
    let mut i = 0;
    // SAFETY: per the contract.
    unsafe {
        while *p.add(i) != 0 && i < 512 {
            let k = *p.add(i);
            if legacy && matches!(k, GLX_RGBA | GLX_DOUBLEBUFFER | GLX_STEREO | GLX_USE_GL) {
                v.push((k, 1));
                i += 1;
            } else {
                v.push((k, *p.add(i + 1)));
                i += 2;
            }
        }
    }
    v
}

fn attrib(i: usize, a: i32) -> Option<i32> {
    let c = CONFIGS[i];
    Some(match a {
        GLX_USE_GL | GLX_RGBA | GLX_DOUBLEBUFFER | GLX_X_RENDERABLE => 1,
        GLX_BUFFER_SIZE => c.rgba.iter().sum(),
        GLX_LEVEL | GLX_STEREO | GLX_AUX_BUFFERS | GLX_TRANSPARENT_INDEX_VALUE..=GLX_TRANSPARENT_ALPHA_VALUE => 0,
        GLX_RED_SIZE => c.rgba[0],
        GLX_GREEN_SIZE => c.rgba[1],
        GLX_BLUE_SIZE => c.rgba[2],
        GLX_ALPHA_SIZE => c.rgba[3],
        GLX_DEPTH_SIZE => c.depth,
        GLX_STENCIL_SIZE => c.stencil,
        GLX_ACCUM_RED_SIZE..=GLX_ACCUM_ALPHA_SIZE => 0,
        GLX_SAMPLE_BUFFERS => i32::from(c.samples > 0),
        GLX_SAMPLES => c.samples,
        GLX_CONFIG_CAVEAT | GLX_TRANSPARENT_TYPE => GLX_NONE,
        GLX_X_VISUAL_TYPE => GLX_TRUE_COLOR,
        GLX_VISUAL_ID => egl::visual() as i32,
        GLX_DRAWABLE_TYPE => GLX_WINDOW_BIT | GLX_PBUFFER_BIT,
        GLX_RENDER_TYPE => GLX_RGBA_BIT,
        GLX_FBCONFIG_ID => i as i32 + 1,
        GLX_SCREEN => 0,
        GLX_MAX_PBUFFER_WIDTH | GLX_MAX_PBUFFER_HEIGHT => 8192,
        GLX_MAX_PBUFFER_PIXELS => 8192 * 8192,
        GLX_FRAMEBUFFER_SRGB_CAPABLE => 0,
        _ => return None,
    })
}

/// The configurations that have what `want` asks, the smallest buffers first where nothing was asked.
fn choose(want: &[(i32, i32)]) -> Vec<usize> {
    let mut v: Vec<usize> = (0..CONFIGS.len())
        .filter(|&i| {
            want.iter().all(|&(k, w)| {
                if w == GLX_DONT_CARE {
                    return true;
                }
                match (k, attrib(i, k)) {
                    (GLX_DOUBLEBUFFER | GLX_STEREO | GLX_LEVEL | GLX_X_RENDERABLE | GLX_CONFIG_CAVEAT | GLX_TRANSPARENT_TYPE | GLX_RGBA, _) => true,
                    (GLX_DRAWABLE_TYPE | GLX_RENDER_TYPE, Some(h)) => h & w == w,
                    (GLX_X_VISUAL_TYPE | GLX_FBCONFIG_ID | GLX_VISUAL_ID, Some(h)) => h == w,
                    (_, Some(h)) => h >= w,
                    (_, None) => true,
                }
            })
        })
        .collect();
    let asked = |k: i32| want.iter().any(|&(a, w)| a == k && w > 0);
    v.sort_by_key(|&i| {
        let c = CONFIGS[i];
        (c.samples, if asked(GLX_DEPTH_SIZE) { 0 } else { c.depth }, if asked(GLX_STENCIL_SIZE) { 0 } else { c.stencil }, if asked(GLX_ALPHA_SIZE) { 0 } else { c.rgba[3] }, i)
    });
    v
}

fn config_index(c: u32) -> Option<usize> {
    let i = c as usize;
    (1..=CONFIGS.len()).contains(&i).then(|| i - 1)
}

/// The visual (its X id) of the best configuration, for the front's XGetVisualInfo; 0 if none fits.
///
/// # Safety
/// `list` is null or a GLX attribute list.
#[no_mangle]
pub unsafe extern "C" fn nb_glXChooseVisual(_dpy: u32, _screen: i32, list: *const i32) -> u32 {
    init();
    // SAFETY: per the contract.
    let want = unsafe { attribs(list, true) };
    if choose(&want).is_empty() { 0 } else { egl::visual() }
}

/// The number of configurations that fit (they are kept for `__nb_glx_fetch`).
///
/// # Safety
/// `list` is null or a GLX attribute list.
#[no_mangle]
pub unsafe extern "C" fn nb_glXChooseFBConfig(_dpy: u32, _screen: i32, list: *const i32) -> i32 {
    init();
    // SAFETY: per the contract.
    let v = choose(&unsafe { attribs(list, false) });
    let n = v.len() as i32;
    with(|s| s.chosen = v);
    n
}

#[no_mangle]
pub extern "C" fn nb_glXGetFBConfigs(_dpy: u32, _screen: i32) -> i32 {
    init();
    with(|s| s.chosen = (0..CONFIGS.len()).collect());
    CONFIGS.len() as i32
}

/// Writes the configurations of the last choice to the guest's array of `n` words.
///
/// # Safety
/// `out` is a guest array of `n` words.
#[no_mangle]
pub unsafe extern "C" fn nb_glx_fetch(out: u32, n: i32) {
    let v = with(|s| s.chosen.clone());
    let p = g2h::<u8>(u64::from(out));
    for (k, &i) in v.iter().take(n.max(0) as usize).enumerate() {
        // SAFETY: per the contract.
        unsafe { host::write_word(p.add(k * host::word() as usize), i as u64 + 1) };
    }
}

#[no_mangle]
pub extern "C" fn nb_glXGetVisualFromFBConfig(_dpy: u32, config: u32) -> u32 {
    if config_index(config).is_some() { egl::visual() } else { 0 }
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn glXGetFBConfigAttrib(_dpy: u32, config: u32, a: i32, value: *mut i32) -> i32 {
    let Some(i) = config_index(config) else { return 5 /* GLXBadFBConfig-ish: GLX_BAD_ATTRIBUTE */ };
    match attrib(i, a) {
        Some(v) => {
            // SAFETY: per the contract.
            unsafe { *value = v };
            0
        }
        None => 2, // GLX_BAD_ATTRIBUTE
    }
}

/// `vis` is the guest's XVisualInfo (any of the root visual's: every configuration has it).
///
/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn glXGetConfig(_dpy: u32, vis: u32, a: i32, value: *mut i32) -> i32 {
    if vis == 0 {
        return 7; // GLX_BAD_VISUAL
    }
    match attrib(0, a) {
        Some(v) => {
            // SAFETY: per the contract.
            unsafe { *value = v };
            0
        }
        None => 2,
    }
}

/// A context (an EGL context) of configuration `cfg`, OpenGL or (`es`) OpenGL ES, with EGL's attributes `extra`.
fn context(cfg: usize, share: u32, es: bool, extra: &[i32]) -> u32 {
    init();
    let api = egl::eglQueryAPI();
    egl::eglBindAPI(if es { 0x30A0 } else { 0x30A2 });
    let mut list = extra.to_vec();
    list.push(EGL_NONE);
    // SAFETY: a list ending at EGL_NONE.
    let c = unsafe { egl::eglCreateContext(DPY, cfg as u32 + 1, share, list.as_ptr()) };
    egl::eglBindAPI(api);
    if c != 0 {
        with(|s| s.contexts.insert(c, cfg));
    }
    c
}

#[no_mangle]
pub extern "C" fn glXCreateContext(_dpy: u32, _vis: u32, share: u32, _direct: i32) -> u32 {
    context(0, share, false, &[])
}

#[no_mangle]
pub extern "C" fn glXCreateNewContext(_dpy: u32, config: u32, _render_type: i32, share: u32, _direct: i32) -> u32 {
    context(config_index(config).unwrap_or(0), share, false, &[])
}

/// # Safety
/// `list` is null or a GLX attribute list.
#[no_mangle]
pub unsafe extern "C" fn glXCreateContextAttribsARB(_dpy: u32, config: u32, share: u32, _direct: i32, list: *const i32) -> u32 {
    let (mut major, mut minor, mut flags, mut mask) = (1, 0, 0, 1);
    // SAFETY: per the contract.
    for (k, v) in unsafe { attribs(list, false) } {
        match k {
            GLX_CONTEXT_MAJOR_VERSION_ARB => major = v,
            GLX_CONTEXT_MINOR_VERSION_ARB => minor = v,
            GLX_CONTEXT_FLAGS_ARB => flags = v,
            GLX_CONTEXT_PROFILE_MASK_ARB => mask = v,
            GLX_RENDER_TYPE_ARB => {}
            _ => {}
        }
    }
    let es = mask & 4 != 0;
    let extra = [0x3098, major, 0x30FB, minor, 0x30FC, flags & 7, 0x30FD, if es { 1 } else { mask & 3 }];
    context(config_index(config).unwrap_or(0), share, es, if es { &extra[..4] } else { &extra })
}

#[no_mangle]
pub extern "C" fn glXDestroyContext(_dpy: u32, ctx: u32) {
    with(|s| s.contexts.remove(&ctx));
    egl::eglDestroyContext(DPY, ctx);
}

/// The EGL surface of a drawable (a window's, made now with the context's configuration).
fn surface(drawable: u32, cfg: usize) -> u32 {
    if drawable == 0 {
        return 0;
    }
    if let Some(s) = with(|s| s.surfaces.get(&drawable).copied()) {
        return s;
    }
    // SAFETY: no attributes.
    let s = unsafe { egl::eglCreateWindowSurface(DPY, cfg as u32 + 1, drawable, std::ptr::null()) };
    if s != 0 {
        with(|st| st.surfaces.insert(drawable, s));
    }
    s
}

fn make_current(draw: u32, read: u32, ctx: u32) -> i32 {
    init();
    if ctx == 0 {
        egl::eglMakeCurrent(DPY, 0, 0, 0);
        with(|s| s.current = (0, 0, 0));
        return 1;
    }
    let cfg = with(|s| s.contexts.get(&ctx).copied()).unwrap_or(0);
    let (d, r) = (surface(draw, cfg), surface(read, cfg));
    if (draw != 0 && d == 0) || (read != 0 && r == 0) {
        return 0;
    }
    let ok = egl::eglMakeCurrent(DPY, d, r, ctx);
    if ok != 0 {
        with(|s| s.current = (draw, read, ctx));
    }
    ok as i32
}

#[no_mangle]
pub extern "C" fn nb_glXMakeCurrent(_dpy: u32, drawable: u32, ctx: u32) -> i32 {
    make_current(drawable, drawable, ctx)
}

#[no_mangle]
pub extern "C" fn nb_glXMakeContextCurrent(_dpy: u32, draw: u32, read: u32, ctx: u32) -> i32 {
    make_current(draw, read, ctx)
}

#[no_mangle]
pub extern "C" fn nb_glXSwapBuffers(_dpy: u32, drawable: u32) {
    if let Some(s) = with(|st| st.surfaces.get(&drawable).copied()) {
        egl::eglSwapBuffers(DPY, s);
    }
}

#[no_mangle]
pub extern "C" fn nb_glXCreateWindow(_dpy: u32, _config: u32, win: u32, _attribs: u32) -> u32 {
    win
}

#[no_mangle]
pub extern "C" fn glXDestroyWindow(_dpy: u32, win: u32) {
    if let Some(s) = with(|st| st.surfaces.remove(&win)) {
        egl::eglDestroySurface(DPY, s);
    }
}

/// A pbuffer: an EGL pbuffer surface, known by an id of this module's.
///
/// # Safety
/// `list` is null or a GLX attribute list.
#[no_mangle]
pub unsafe extern "C" fn glXCreatePbuffer(_dpy: u32, config: u32, list: *const i32) -> u32 {
    init();
    let (mut w, mut h) = (1, 1);
    // SAFETY: per the contract.
    for (k, v) in unsafe { attribs(list, false) } {
        match k {
            GLX_WIDTH => w = v,
            GLX_HEIGHT => h = v,
            GLX_PRESERVED_CONTENTS | GLX_LARGEST_PBUFFER => {}
            _ => {}
        }
    }
    let list = [0x3057, w, 0x3056, h, EGL_NONE];
    // SAFETY: a list ending at EGL_NONE.
    let s = unsafe { egl::eglCreatePbufferSurface(DPY, config_index(config).unwrap_or(0) as u32 + 1, list.as_ptr()) };
    if s == 0 {
        return 0;
    }
    with(|st| {
        st.next_pbuffer += 1;
        let id = st.next_pbuffer;
        st.surfaces.insert(id, s);
        id
    })
}

#[no_mangle]
pub extern "C" fn glXDestroyPbuffer(dpy: u32, pb: u32) {
    glXDestroyWindow(dpy, pb);
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn glXQueryDrawable(_dpy: u32, drawable: u32, a: i32, value: *mut u32) {
    let Some(s) = with(|st| st.surfaces.get(&drawable).copied()) else { return };
    let mut v = 0i32;
    let ea = match a {
        GLX_WIDTH => 0x3057,
        GLX_HEIGHT => 0x3056,
        _ => return,
    };
    // SAFETY: a local.
    unsafe { egl::eglQuerySurface(DPY, s, ea, &mut v) };
    // SAFETY: per the contract.
    unsafe { *value = v as u32 };
}

/// # Safety
/// `value` is writable.
#[no_mangle]
pub unsafe extern "C" fn glXQueryContext(_dpy: u32, ctx: u32, a: i32, value: *mut i32) -> i32 {
    let Some(cfg) = with(|s| s.contexts.get(&ctx).copied()) else { return 8 /* GLXBadContext */ };
    let v = match a {
        GLX_FBCONFIG_ID => cfg as i32 + 1,
        GLX_RENDER_TYPE => GLX_RGBA_TYPE,
        GLX_SCREEN => 0,
        _ => return 2,
    };
    // SAFETY: per the contract.
    unsafe { *value = v };
    0
}

#[no_mangle]
pub extern "C" fn glXIsDirect(_dpy: u32, _ctx: u32) -> i32 {
    1
}

#[no_mangle]
pub extern "C" fn glXGetCurrentContext() -> u32 {
    with(|s| s.current.2)
}

#[no_mangle]
pub extern "C" fn glXGetCurrentDrawable() -> u32 {
    with(|s| s.current.0)
}

#[no_mangle]
pub extern "C" fn glXGetCurrentReadDrawable() -> u32 {
    with(|s| s.current.1)
}

/// # Safety
/// `err` and `ev` are null or writable.
#[no_mangle]
pub unsafe extern "C" fn glXQueryExtension(_dpy: u32, err: *mut i32, ev: *mut i32) -> i32 {
    // SAFETY: per the contract.
    unsafe {
        if !err.is_null() {
            *err = 0;
        }
        if !ev.is_null() {
            *ev = 0;
        }
    }
    1
}

/// # Safety
/// `major` and `minor` are null or writable.
#[no_mangle]
pub unsafe extern "C" fn glXQueryVersion(_dpy: u32, major: *mut i32, minor: *mut i32) -> i32 {
    // SAFETY: per the contract.
    unsafe {
        if !major.is_null() {
            *major = 1;
        }
        if !minor.is_null() {
            *minor = 4;
        }
    }
    1
}

static EXTENSIONS: &[u8] = b"GLX_ARB_create_context GLX_ARB_create_context_profile GLX_ARB_get_proc_address GLX_ARB_multisample GLX_EXT_create_context_es2_profile GLX_EXT_create_context_es_profile GLX_EXT_swap_control GLX_EXT_visual_info GLX_MESA_swap_control GLX_SGI_swap_control GLX_SGIX_fbconfig GLX_SGIX_pbuffer\0";

#[no_mangle]
pub extern "C" fn glXQueryExtensionsString(_dpy: u32, _screen: i32) -> *const u8 {
    EXTENSIONS.as_ptr()
}

fn string(name: i32) -> *const u8 {
    match name {
        GLX_VENDOR => b"Twilight\0".as_ptr(),
        GLX_VERSION => b"1.4\0".as_ptr(),
        GLX_EXTENSIONS => EXTENSIONS.as_ptr(),
        _ => std::ptr::null(),
    }
}

#[no_mangle]
pub extern "C" fn glXGetClientString(_dpy: u32, name: i32) -> *const u8 {
    string(name)
}

#[no_mangle]
pub extern "C" fn glXQueryServerString(_dpy: u32, _screen: i32, name: i32) -> *const u8 {
    string(name)
}

#[no_mangle]
pub extern "C" fn glXWaitGL() {
    egl::eglWaitGL();
}

#[no_mangle]
pub extern "C" fn glXWaitX() {}

#[no_mangle]
pub extern "C" fn glXSwapIntervalEXT(_dpy: u32, _drawable: u32, _interval: i32) {}

#[no_mangle]
pub extern "C" fn glXSwapIntervalMESA(_interval: u32) -> i32 {
    0
}

#[no_mangle]
pub extern "C" fn glXGetSwapIntervalMESA() -> i32 {
    1
}

#[no_mangle]
pub extern "C" fn glXSwapIntervalSGI(_interval: i32) -> i32 {
    0
}

#[no_mangle]
pub extern "C" fn glXSelectEvent(_dpy: u32, _drawable: u32, _mask: u32) {}

/// # Safety
/// `mask` is null or writable.
#[no_mangle]
pub unsafe extern "C" fn glXGetSelectedEvent(_dpy: u32, _drawable: u32, mask: u32) {
    if mask != 0 {
        // SAFETY: per the contract (an unsigned long of the guest's).
        unsafe { host::write_word(g2h(u64::from(mask)), 0) };
    }
}

#[no_mangle]
pub extern "C" fn glXCopyContext(_dpy: u32, _src: u32, _dst: u32, _mask: u32) {}

/// X pixmaps are not drawn into (no GLX pixmaps): 0.
#[no_mangle]
pub extern "C" fn glXCreateGLXPixmap(_dpy: u32, _vis: u32, _pixmap: u32) -> u32 {
    0
}

#[no_mangle]
pub extern "C" fn glXCreatePixmap(_dpy: u32, _config: u32, _pixmap: u32, _attribs: u32) -> u32 {
    0
}

#[no_mangle]
pub extern "C" fn glXDestroyGLXPixmap(_dpy: u32, _p: u32) {}

#[no_mangle]
pub extern "C" fn glXDestroyPixmap(_dpy: u32, _p: u32) {}

/// Fonts are not made into display lists here.
#[no_mangle]
pub extern "C" fn glXUseXFont(_font: u32, _first: i32, _count: i32, _base: i32) {}

/// The guest's address of a wrapped GL function (the front answers for its own GLX and EGL ones first).
///
/// # Safety
/// `name` is null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn nb_glXGetProcAddress(name: *const u8) -> u32 {
    // SAFETY: per the contract.
    unsafe { egl::eglGetProcAddress(name) }
}

/// The functions and signatures for nanite (gen.py copies them into sigs.txt): name, signature, export ("" when the same).
pub const SIGNATURES: &[(&str, &str, &str)] = &[
    ("__nb_glXChooseVisual", "lin:l", "nb_glXChooseVisual"), ("__nb_glXChooseFBConfig", "lin:i", "nb_glXChooseFBConfig"),
    ("__nb_glXGetFBConfigs", "li:i", "nb_glXGetFBConfigs"), ("__nb_glx_fetch", "li:v", "nb_glx_fetch"),
    ("__nb_glXGetVisualFromFBConfig", "ll:l", "nb_glXGetVisualFromFBConfig"), ("__nb_glXMakeCurrent", "lll:i", "nb_glXMakeCurrent"),
    ("__nb_glXMakeContextCurrent", "llll:i", "nb_glXMakeContextCurrent"), ("__nb_glXSwapBuffers", "ll:v", "nb_glXSwapBuffers"),
    ("__nb_glXCreateWindow", "llll:l", "nb_glXCreateWindow"), ("__nb_glXGetProcAddress", "n:l", "nb_glXGetProcAddress"),
    ("__nb_eglGetDisplay", "l:l", "eglGetDisplay"), ("__nb_eglGetPlatformDisplay", "ill:l", "eglGetPlatformDisplay"),
    ("__nb_eglGetPlatformDisplayEXT", "iln:l", "eglGetPlatformDisplayEXT"), ("__nb_eglCreateWindowSurface", "llln:l", "eglCreateWindowSurface"),
    ("__nb_eglCreatePlatformWindowSurface", "llll:l", "eglCreatePlatformWindowSurface"),
    ("__nb_eglCreatePlatformWindowSurfaceEXT", "llln:l", "eglCreatePlatformWindowSurfaceEXT"), ("__nb_eglMakeCurrent", "llll:i", "eglMakeCurrent"),
    ("__nb_eglSwapBuffers", "ll:i", "eglSwapBuffers"), ("__nb_eglGetProcAddress", "n:l", "eglGetProcAddress"),
    ("glXGetFBConfigAttrib", "llin:i", ""), ("glXGetConfig", "llin:i", ""), ("glXCreateContext", "llli:l", ""),
    ("glXCreateNewContext", "llili:l", ""), ("glXCreateContextAttribsARB", "lllin:l", ""), ("glXDestroyContext", "ll:v", ""),
    ("glXDestroyWindow", "ll:v", ""), ("glXCreatePbuffer", "lln:l", ""), ("glXDestroyPbuffer", "ll:v", ""), ("glXQueryDrawable", "llin:v", ""),
    ("glXQueryContext", "llin:i", ""), ("glXIsDirect", "ll:i", ""), ("glXGetCurrentContext", ":l", ""), ("glXGetCurrentDrawable", ":l", ""),
    ("glXGetCurrentReadDrawable", ":l", ""), ("glXQueryExtension", "lnn:i", ""), ("glXQueryVersion", "lnn:i", ""),
    ("glXQueryExtensionsString", "li:P", ""), ("glXGetClientString", "li:P", ""), ("glXQueryServerString", "lii:P", ""),
    ("glXWaitGL", ":v", ""), ("glXWaitX", ":v", ""), ("glXSwapIntervalEXT", "lli:v", ""), ("glXSwapIntervalMESA", "i:i", ""),
    ("glXGetSwapIntervalMESA", ":i", ""), ("glXSwapIntervalSGI", "i:i", ""), ("glXSelectEvent", "lll:v", ""), ("glXGetSelectedEvent", "lll:v", ""),
    ("glXCopyContext", "llll:v", ""), ("glXCreateGLXPixmap", "lll:l", ""), ("glXCreatePixmap", "llll:l", ""), ("glXDestroyGLXPixmap", "ll:v", ""),
    ("glXDestroyPixmap", "ll:v", ""), ("glXUseXFont", "liii:v", ""),
];
