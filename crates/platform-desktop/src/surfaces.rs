//! Window system drawables of the process (GLX windows / pixmaps / pbuffers, EGL surfaces) for the C++ front ends
//! (`native/src/{egl,glx}.cpp` through `bridge_rust.cpp`). Port of the drawable handlers of
//! `tools/native/server.mjs` (`__bindSurface`, `__destroySurface`, `__readSurface`, `__writeSurface`, `__swap`,
//! `__surface`, `__sync`), implemented on gl-core's shared default framebuffers ([`Surface`], phase 6): a drawable
//! is a `Surface` that the process registry (`gl_api::runtime::add_surface`) also knows by a handle.
//!
//! This registry holds the per-context configuration (color format, depth, stencil, double buffering, samples) the C++
//! side gave at creation, and the drawables by their process-wide ids (`bridge.h` `newSurfaceId`). A drawable is created
//! by the first context bound to it with that context's configuration (overridden by the `SURFACE_*` bits of the
//! binding), resized when a binding names another size, and destroyed once the client destroyed it and no context is
//! bound to it.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use gl_core::enums::*;
use gl_core::framebuffers::{Surface, SurfaceConfig};
use gl_core::Context;

/// A context's window system configuration (`bridge.h` `ContextParams`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CtxConfig {
    pub format: u32,
    pub depth: bool,
    pub stencil: bool,
    pub samples: u32,
    pub double_buffered: bool,
}

struct Drawable {
    surface: Arc<Surface>,
    /// The handle of the surface in the `gl_api::runtime` registry (so that the `twilight_*surface*` functions of the
    /// embedding API reach the drawables of the front ends too).
    handle: u32,
    users: HashSet<u32>,
    dead: bool,
}

#[derive(Default)]
struct Registry {
    contexts: HashMap<u32, CtxConfig>,
    surfaces: HashMap<i32, Drawable>,
    /// The (draw, read) drawable ids each context is bound to.
    bound: HashMap<u32, (i32, i32)>,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn reg() -> MutexGuard<'static, Option<Registry>> {
    let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Registry::default);
    g
}

macro_rules! r {
    ($g:expr) => {
        $g.as_mut().expect("registry")
    };
}

/// The GL color format of an EGL / GLX configuration (`configColorFormat` of server.mjs).
pub(crate) fn config_color_format(r: i32, g: i32, b: i32, a: i32) -> u32 {
    match (r, g, b) {
        (5, 6, 5) => GL_RGB565,
        (4, 4, 4) => GL_RGBA4,
        (5, 5, 5) => GL_RGB5_A1,
        (10, _, _) => GL_RGB10_A2,
        (16, _, _) => {
            if a > 0 {
                GL_RGBA16F
            } else {
                GL_RGB16F
            }
        }
        _ => {
            if a > 0 {
                GL_RGBA8
            } else {
                GL_RGB8
            }
        }
    }
}

/// Registers a context's configuration.
pub(crate) fn register_context(handle: u32, cfg: CtxConfig) {
    r!(reg()).contexts.insert(handle, cfg);
}

/// The configuration of context `handle`.
pub(crate) fn context_config(handle: u32) -> Option<CtxConfig> {
    r!(reg()).contexts.get(&handle).copied()
}

/// Forgets a context: it no longer uses its drawables. When it was the last context of the process, the drawables go
/// too (their handles leave the runtime registry; the surfaces are released when the last reference drops).
pub(crate) fn unregister_context(handle: u32) {
    let mut g = reg();
    let rg = r!(g);
    rg.contexts.remove(&handle);
    rg.bound.remove(&handle);
    for s in rg.surfaces.values_mut() {
        s.users.remove(&handle);
    }
    if rg.contexts.is_empty() {
        for (_, d) in rg.surfaces.drain() {
            gl_api::runtime::remove_surface(d.handle);
        }
    }
}

const SURFACE_FORMATS: [u32; 8] = [0, GL_RGBA8, GL_RGB8, GL_RGB565, GL_RGBA4, GL_RGB5_A1, GL_RGB10_A2, GL_RGBA16F];

/// The surface configuration of a binding (`drawableConfig` of server.mjs; `bits` are `bridge.h` `SurfaceCfg`).
fn surface_config(ctx: &CtxConfig, bits: u32) -> SurfaceConfig {
    let mut c = SurfaceConfig {
        color_format: ctx.format,
        depth: ctx.depth,
        stencil: ctx.stencil,
        samples: SurfaceConfig::sample_count(ctx.samples),
        double_buffered: ctx.double_buffered,
        stereo: false,
    };
    if bits & 1 != 0 {
        c.double_buffered = false;
    }
    let fmt = SURFACE_FORMATS[((bits >> 2) & 7) as usize];
    if fmt != 0 {
        c.color_format = fmt;
    }
    if bits & 256 != 0 {
        c.depth = bits & 32 != 0;
        c.stencil = bits & 64 != 0;
        // The sample count (bits 9-14 of the drawable's EGL config; a multisampled config without a count is 4).
        c.samples = if bits & 128 != 0 {
            let n = (bits >> 9) & 63;
            SurfaceConfig::sample_count(if n == 0 { 4 } else { n })
        } else {
            1
        };
    }
    if bits & 2 != 0 {
        match c.color_format {
            GL_RGBA8 => c.color_format = GL_SRGB8_ALPHA8,
            GL_RGB8 => c.color_format = GL_SRGB8,
            _ => {}
        }
    }
    c
}

/// The drawable `id`, created or resized (contents lost) to w x h by `ctx` (`surfaceFor` of server.mjs).
fn surface_for(ctx: &mut Context, handle: u32, id: i32, w: i32, h: i32, bits: u32) -> Option<Arc<Surface>> {
    let (w, h) = (w.max(1) as u32, h.max(1) as u32);
    let existing = r!(reg()).surfaces.get(&id).map(|s| s.surface.clone());
    match existing {
        Some(s) => {
            if s.size() != (w, h) {
                flush_all_contexts(ctx);
                s.resize(w, h);
            }
            Some(s)
        }
        None => {
            let cfg = context_config(handle)?;
            let s = ctx.create_surface(w, h, Some(surface_config(&cfg, bits)));
            let sh = gl_api::runtime::add_surface(s.clone());
            r!(reg()).surfaces.insert(id, Drawable { surface: s.clone(), handle: sh, users: HashSet::new(), dead: false });
            Some(s)
        }
    }
}

/// Drops the drawables the client destroyed that no context is bound to any more (pending work of the contexts that
/// drew to them is submitted first).
fn reap(ctx: &mut Context) {
    let doomed: Vec<i32> = {
        let g = reg();
        g.as_ref().map_or_else(Vec::new, |rg| rg.surfaces.iter().filter(|(_, s)| s.dead && s.users.is_empty()).map(|(i, _)| *i).collect())
    };
    for id in doomed {
        flush_all_contexts(ctx);
        if let Some(d) = r!(reg()).surfaces.remove(&id) {
            gl_api::runtime::remove_surface(d.handle);
        }
    }
}

/// Submits the pending work of the calling context `ctx` (already borrowed) and of every other context that can be
/// reached (not current on another thread).
fn flush_all_contexts(ctx: &mut Context) {
    ctx.flush();
    let handles: Vec<u32> = r!(reg()).contexts.keys().copied().collect();
    for h in handles {
        gl_api::runtime::with_context_present(h, |c| c.flush());
    }
}

/// `__bindSurface`: the default framebuffer of `handle` becomes drawable `draw` (reads: `read`); 0: the context's own
/// buffers. `flags`: bit 0 init (viewport and scissor = the draw size), bits 1-12 / 13-24 the drawables'
/// configurations.
pub(crate) fn bind(handle: u32, draw: i32, dw: i32, dh: i32, read: i32, rw: i32, rh: i32, flags: u32) {
    gl_api::runtime::with_context(handle, |ctx| {
        let d = if draw != 0 { surface_for(ctx, handle, draw, dw, dh, (flags >> 1) & 0xfff) } else { None };
        let rd = if read == draw {
            d.clone()
        } else if read != 0 {
            surface_for(ctx, handle, read, rw, rh, (flags >> 13) & 0xfff)
        } else {
            None
        };
        {
            let mut g = reg();
            let rg = r!(g);
            if let Some((a, b)) = rg.bound.remove(&handle) {
                for id in [a, b] {
                    if let Some(s) = rg.surfaces.get_mut(&id) {
                        s.users.remove(&handle);
                    }
                }
            }
            if d.is_some() {
                let rid = if rd.is_some() { read } else { draw };
                rg.bound.insert(handle, (draw, rid));
                for id in [draw, rid] {
                    if let Some(s) = rg.surfaces.get_mut(&id) {
                        s.users.insert(handle);
                    }
                }
            }
        }
        let bound_drawable = d.is_some();
        // (With a draw drawable, a missing read drawable reads the draw one.)
        let rd = if bound_drawable { rd.or_else(|| d.clone()) } else { None };
        ctx.bind_surface(d, rd);
        if !bound_drawable && draw == 0 && dw > 0 && dh > 0 {
            // The context's own buffers (surfaceless / EGL pbuffer path): follow the given size.
            let a = ctx.attribs();
            if (a.width, a.height) != (dw as u32, dh as u32) {
                ctx.resize(dw as u32, dh as u32);
            }
        }
        if flags & 1 != 0 && dw > 0 && dh > 0 {
            ctx.init_viewport(dw as u32, dh as u32);
        }
        // (Newly created or resized buffers are cleared before another context draws to them.)
        ctx.flush();
        reap(ctx);
    });
}

/// `__destroySurface`: the client destroyed drawable `id`; it goes once no context is bound to it.
pub(crate) fn destroy(handle: u32, id: i32) {
    gl_api::runtime::with_context(handle, |ctx| {
        if let Some(s) = r!(reg()).surfaces.get_mut(&id) {
            s.dead = true;
        }
        reap(ctx);
    });
}

fn drawable(id: i32) -> Option<Arc<Surface>> {
    r!(reg()).surfaces.get(&id).map(|s| s.surface.clone())
}

/// `__readSurface`: BGRA rows from the top of drawable `id` (0: the default framebuffer of `handle`).
pub(crate) fn read(handle: u32, id: i32, front: bool) -> Option<(u32, u32, Vec<u8>)> {
    let d = if id != 0 { Some(drawable(id)?) } else { None };
    gl_api::runtime::with_context(handle, |ctx| {
        let _scope = gpu::allow_blocking();
        ctx.read_surface_pixels(d.as_ref(), front)
    })?
    .ok()
    .map(|p| (p.width, p.height, p.data))
}

/// `__writeSurface`.
pub(crate) fn write(handle: u32, id: i32, front: bool, w: u32, h: u32, bgra: &[u8]) {
    let d = if id != 0 {
        match drawable(id) {
            Some(d) => Some(d),
            None => return,
        }
    } else {
        None
    };
    gl_api::runtime::with_context(handle, |ctx| {
        let _ = ctx.write_surface_pixels(d.as_ref(), front, w, h, bgra);
    });
}

/// `__swap`: swaps the buffers of the drawable `handle` draws to and submits.
pub(crate) fn swap(handle: u32, exchange: bool) {
    // (Queued behind the frame's commands when they run on the context's worker thread: see `gl_api::threaded`.)
    if gl_api::threaded::queue_present(handle, move |ctx| ctx.swap_buffers(exchange)) {
        return;
    }
    gl_api::runtime::with_context_present(handle, |ctx| ctx.swap_buffers(exchange));
}

/// `__surface`: the context's own default framebuffer takes this size.
pub(crate) fn set_surface(handle: u32, w: i32, h: i32) {
    if w <= 0 || h <= 0 {
        return;
    }
    // (A present when the size is the same: only a resize changes more than the default framebuffer's buffers.)
    gl_api::runtime::with_context_present(handle, |ctx| {
        let a = ctx.attribs();
        if (a.width, a.height) != (w as u32, h as u32) {
            ctx.resize(w as u32, h as u32);
            ctx.after_external_call();
        }
    });
}
