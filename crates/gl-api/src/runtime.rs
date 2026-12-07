//! The context registry and command dispatch.
//!
//! Contexts are created with [`create_context`] and named by `u32` handles (>= 1). A thread makes one current
//! with [`make_current`]; the generated entry points then run through [`dispatch`], which hands the command's
//! implementation a `&mut Context`.
//!
//! # Why handing out `&mut Context` is sound
//!
//! * The registry owns each context as a raw heap pointer (`NonNull<Context>`, from `Box::into_raw`). It never
//!   dereferences it.
//! * A context is dereferenced only by the thread it is current on. `make_current` records the owning thread in
//!   the registry (under the registry mutex) and fails if another thread owns it, so at most one thread holds a
//!   pointer to a context at a time.
//! * On that thread, the `busy` flag keeps `&mut Context` unique: a re-entrant call (for example JavaScript
//!   calling in while a JSPI-suspended command is pending) finds `busy` set, is counted and returns its default
//!   without creating a second reference.
//! * A context is freed only when it is not current anywhere: [`destroy_context`] on a current context only marks
//!   it delete-pending, and the release (`make_current(0)`, making another context current, or the owning thread
//!   exiting) destroys it.

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread::ThreadId;

use std::sync::Arc;

use gl_core::compat::dispatch::F_BLOCKING;
use gl_core::compat::ListFn;
use gl_core::framebuffers::Surface;
use gl_core::{Context, ContextAttribs, ShareGroup};
use gpu::SharedAdapter;

use crate::gen::commands::{COMMAND_NAMES, DRAW_PLAN_PRESERVING, N_COMMANDS};

/// A registry entry.
struct Entry {
    /// From `Box::into_raw`; freed with `Box::from_raw` when destroyed.
    ptr: NonNull<Context>,
    /// The context's share group (read by `create_context` without touching the context itself).
    share: Arc<ShareGroup>,
    /// The thread the context is current on.
    owner: Option<ThreadId>,
    /// `destroy_context` was called while the context was current.
    delete_pending: bool,
}

struct Registry {
    next: u32,
    entries: BTreeMap<u32, Entry>,
}

// SAFETY: the pointers are only dereferenced by the owning thread (see the module docs), and `Context` is `Send`.
unsafe impl Send for Registry {}

static CONTEXTS: Mutex<Registry> = Mutex::new(Registry { next: 1, entries: BTreeMap::new() });

fn registry() -> MutexGuard<'static, Registry> {
    CONTEXTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Frees a context taken out of the registry. Called without the registry lock held (dropping may be slow).
fn destroy(ptr: NonNull<Context>) {
    // SAFETY: `ptr` came from `Box::into_raw`, was removed from the registry (so nobody else can reach it), and
    // was not current on any thread.
    drop(unsafe { Box::from_raw(ptr.as_ptr()) });
}

/// The per-thread state: the current context, the busy flag and the threaded dispatch of the current context.
pub(crate) struct Current {
    pub(crate) ctx: Cell<Option<(u32, NonNull<Context>)>>,
    pub(crate) busy: Cell<bool>,
    pub(crate) threaded: std::cell::UnsafeCell<Option<Box<crate::threaded::Threaded>>>,
}

impl Drop for Current {
    /// A thread that exits with a context current releases it (otherwise it would stay owned forever).
    fn drop(&mut self) {
        // (The worker runs what is queued before the context can go.)
        crate::threaded::shutdown(&self.threaded);
        if let Some((handle, _)) = self.ctx.take() {
            release(handle);
        }
    }
}

thread_local! {
    pub(crate) static CURRENT: Current = const { Current { ctx: Cell::new(None), busy: Cell::new(false), threaded: std::cell::UnsafeCell::new(None) } };
}

/// Marks `handle` as current on no thread; destroys it when delete-pending.
fn release(handle: u32) {
    let mut doomed = None;
    {
        let mut reg = registry();
        if let Some(e) = reg.entries.get_mut(&handle) {
            e.owner = None;
            if e.delete_pending {
                doomed = reg.entries.remove(&handle).map(|e| e.ptr);
            }
        }
    }
    if let Some(ptr) = doomed {
        destroy(ptr);
    }
}

/// Creates a context sharing objects with `share` (0: none). Returns its handle (>= 1), or `None` for an unknown or
/// delete-pending share context. The share group comes from the registry entry (the share context itself is not
/// touched), so the share context may be current on any thread.
pub fn create_context(adapter: SharedAdapter, attribs: &ContextAttribs, share: u32) -> Option<u32> {
    let group = if share == 0 {
        None
    } else {
        let reg = registry();
        let e = reg.entries.get(&share)?;
        if e.delete_pending {
            return None;
        }
        Some(e.share.clone())
    };
    let mut ctx = Box::new(Context::new(adapter, attribs, group));
    // Every command of the context comes through `dispatch` (and `with_context` reports the embedder's own calls).
    ctx.enable_draw_templates();
    let share = ctx.share_group().clone();
    let ptr = NonNull::from(Box::leak(ctx));
    let mut reg = registry();
    let handle = reg.next;
    reg.next += 1;
    reg.entries.insert(handle, Entry { ptr, share, owner: None, delete_pending: false });
    Some(handle)
}

/// Destroys a context. A context that is current on a thread is destroyed when that thread releases it.
/// Returns false for an unknown handle (or one already being destroyed).
pub fn destroy_context(handle: u32) -> bool {
    let mut doomed = None;
    {
        let mut reg = registry();
        let Some(e) = reg.entries.get_mut(&handle) else { return false };
        if e.delete_pending {
            return false;
        }
        if e.owner.is_some() {
            e.delete_pending = true;
        } else {
            doomed = reg.entries.remove(&handle).map(|e| e.ptr);
        }
    }
    if let Some(ptr) = doomed {
        destroy(ptr);
    }
    true
}

/// Makes `handle` the current context of this thread (0 releases the current one). Fails (false) for an unknown
/// or delete-pending handle, a context current on another thread, or a call from inside a command.
pub fn make_current(handle: u32) -> bool {
    CURRENT.try_with(|cur| {
        if cur.busy.get() {
            return false;
        }
        let old = cur.ctx.get().map(|(h, _)| h);
        if old == Some(handle) {
            return true;
        }
        // (The queued commands of the context that stops being current run first.)
        crate::threaded::shutdown(&cur.threaded);
        if handle != 0 {
            let me = std::thread::current().id();
            let mut reg = registry();
            let Some(e) = reg.entries.get_mut(&handle) else { return false };
            if e.delete_pending || e.owner.is_some_and(|t| t != me) {
                return false;
            }
            e.owner = Some(me);
            cur.ctx.set(Some((handle, e.ptr)));
        } else {
            cur.ctx.set(None);
        }
        if let Some(old) = old {
            release(old);
        }
        true
    })
    .unwrap_or(false)
}

/// The handle of this thread's current context, 0 for none.
pub fn current() -> u32 {
    CURRENT.try_with(|c| c.ctx.get().map_or(0, |(h, _)| h)).unwrap_or(0)
}

/// Clears the busy flag when dropped (also on unwind).
struct BusyGuard<'a>(&'a Cell<bool>);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

/// Name prefixes of the commands that cannot change whether a framebuffer is complete (they attach, specify or
/// delete no image): draws, buffer, vertex array and binding commands, state setters and queries. Every other
/// command drops the contexts' cached framebuffer statuses (`Context::begin_gl_command_with`).
const FB_STATUS_SAFE_PREFIXES: &[&str] = &[
    "glDrawArrays", "glDrawElements", "glDrawRangeElements", "glDrawTransformFeedback", "glMultiDraw",
    "glUniform", "glProgramUniform", "glUseProgram", "glBindProgramPipeline",
    "glBindVertexArray", "glBindBuffer", "glBufferData", "glBufferSubData", "glNamedBufferData",
    "glNamedBufferSubData", "glMapBuffer", "glMapNamedBuffer", "glUnmapBuffer", "glUnmapNamedBuffer",
    "glFlushMappedBufferRange", "glFlushMappedNamedBufferRange", "glInvalidateBuffer",
    "glVertexAttrib", "glEnableVertexAttribArray", "glDisableVertexAttribArray", "glVertexArray",
    "glBindVertexBuffer", "glVertexBindingDivisor", "glPrimitiveRestartIndex",
    "glActiveTexture", "glClientActiveTexture", "glBindTexture", "glBindSampler", "glBindImageTexture",
    "glSamplerParameter", "glEnable", "glDisable", "glBlend", "glColorMask", "glDepthFunc", "glDepthMask",
    "glDepthRange", "glStencil", "glCullFace", "glFrontFace", "glPolygonMode", "glPolygonOffset", "glLineWidth",
    "glPointSize", "glPointParameter", "glScissor", "glViewport", "glClearColor", "glClearDepth", "glClearStencil",
    "glSampleCoverage", "glSampleMask", "glMinSampleShading", "glProvokingVertex", "glLogicOp", "glHint",
    "glClipControl", "glPatchParameter", "glPixelStore", "glGetError", "glGetIntegerv", "glGetFloatv",
    "glGetBooleanv", "glGetDoublev", "glGetUniformLocation", "glGetAttribLocation",
    "glFlush", "glFinish", "glMemoryBarrier", "glDispatchCompute", "glBeginQuery", "glEndQuery",
    "glQueryCounter", "glGetQueryObject", "glFenceSync", "glClientWaitSync", "glWaitSync", "glDeleteSync",
    "glBindTransformFeedback", "glBeginTransformFeedback", "glEndTransformFeedback",
    "glPauseTransformFeedback", "glResumeTransformFeedback", "glBeginConditionalRender",
    "glEndConditionalRender",
    // The fixed-function vertex and matrix state of compatibility contexts.
    "glMatrixMode", "glLoadMatrix", "glLoadIdentity", "glMultMatrix", "glPushMatrix", "glPopMatrix",
    "glTranslate", "glRotate", "glScale", "glOrtho", "glFrustum", "glColor3", "glColor4", "glColorPointer",
    "glVertex2", "glVertex3", "glVertex4", "glVertexPointer", "glTexCoord", "glMultiTexCoord", "glNormal",
    "glSecondaryColor", "glFogCoord", "glBegin", "glEnd", "glEnableClientState", "glDisableClientState",
    "glTexEnv", "glAlphaFunc", "glFog", "glLight", "glMaterial", "glShadeModel", "glTexGen", "glRect",
];

/// The commands that change nothing a draw template depends on besides what its key holds (the bindings) or what a
/// replay refreshes (the default uniforms): draws, default-uniform setters, binds. Every other command invalidates the
/// context's draw templates (see `Context::begin_gl_command_full`). Indirect draws and `glUseProgramStages` are out.
const TEMPLATE_SAFE_PREFIXES: &[&str] = &[
    "glDrawArrays", "glDrawElements", "glDrawRangeElements", "glMultiDrawArrays", "glMultiDrawElements",
    "glUniform1", "glUniform2", "glUniform3", "glUniform4", "glUniformMatrix",
    "glProgramUniform1", "glProgramUniform2", "glProgramUniform3", "glProgramUniform4", "glProgramUniformMatrix",
    "glBindTexture", "glActiveTexture", "glBindSampler", "glBindVertexArray", "glUseProgram", "glBindBuffer",
    "glBindFramebuffer", "glGetError",
    // Writes into a buffer's store: a template holds the GPU buffer, which only glBufferData / glBufferStorage replace
    // (persistent mappings are uploaded before each submit, by replays as by the full path).
    "glMapBuffer", "glMapNamedBuffer", "glUnmapBuffer", "glUnmapNamedBuffer", "glFlushMappedBufferRange",
    "glFlushMappedNamedBufferRange", "glBufferSubData", "glNamedBufferSubData",
    // New stores of buffers: the key holds the GPU buffer of every buffer a template reads (vertex, element, uniform).
    "glBufferData", "glNamedBufferData", "glBufferStorage", "glNamedBufferStorage",
    // Vertex array state and current attribute values: the key holds the vertex array as the program reads it (a
    // replay moves the vertex buffers with the binding offsets and uploads the current values).
    "glVertexAttrib", "glVertexArray", "glVertexBindingDivisor", "glBindVertexBuffer", "glEnableVertexAttribArray",
    "glDisableVertexAttribArray", "glEnableVertexArrayAttrib", "glDisableVertexArrayAttrib",
    // The draw buffers of the bound framebuffer are in the key; clears only record GPU work.
    "glDrawBuffer", "glNamedFramebufferDrawBuffer", "glClear",
    // Queries: draws while one is active take the full path; ending one or reading its result changes no draw state.
    "glBeginQuery", "glEndQuery", "glGetQueryObject", "glGetQueryiv",
    // Texture parameters and framebuffer attachments: they invalidate the templates themselves when they change
    // something (`Context::tex_parameter`, `set_attachment`); setting what is set leaves them. glFlush submits.
    "glTexParameter", "glTextureParameter", "glFramebufferTexture", "glNamedFramebufferTexture",
    "glFramebufferRenderbuffer", "glNamedFramebufferRenderbuffer", "glFlush",
    // New names and objects; deleted buffers and vertex arrays (the key holds buffer names with their GPU buffers and
    // the vertex array's contents: a reused name has another key). Not deleted textures (the key names textures).
    "glGenBuffers", "glCreateBuffers", "glGenVertexArrays", "glCreateVertexArrays", "glGenTextures", "glCreateTextures",
    "glGenFramebuffers", "glCreateFramebuffers", "glGenQueries", "glCreateQueries", "glDeleteBuffers",
    "glDeleteVertexArrays", "glDeleteQueries",
    // Sync objects, pixel stores (no draw reads them), blits (write their destination's contents; templates sample no
    // texture of an alias group).
    "glFenceSync", "glClientWaitSync", "glWaitSync", "glDeleteSync", "glIsSync", "glGetSynciv", "glPixelStore",
    "glBlitFramebuffer", "glBlitNamedFramebuffer",
    // Mipmap generation writes levels; it invalidates the templates itself when the storage changes shape. Texel
    // writes likewise (`Context::texel_write_done`).
    "glGenerateMipmap", "glGenerateTextureMipmap", "glTexSubImage", "glTextureSubImage", "glCompressedTexSubImage",
    "glCompressedTextureSubImage",
    // Compute dispatches and barriers record GPU work (and end the pass); templates bind no storage block, image or
    // bindless handle a dispatch could change (the indirect dispatch is out with the other Indirect commands).
    "glDispatchCompute", "glMemoryBarrier", "glTextureBarrier",
    // Program queries change nothing; image copies write texels only (as blits do).
    "glGetActiveUniform", "glGetActiveAttrib", "glGetUniformLocation", "glGetAttribLocation", "glGetProgramiv",
    "glGetShaderiv", "glGetUniformBlockIndex", "glGetActiveUniformBlock", "glGetProgramResource", "glGetIntegerv",
    "glGetFloatv", "glGetBooleanv", "glGetString", "glCopyImageSubData",
];

/// The commands that change only the context's rasterization / fragment state (`gl_core::State`): the draw templates
/// are keyed with its fingerprint, so these leave them valid. A name matches its base, optionally followed by `i`
/// (indexed forms) and an upper-case vendor suffix (`glEnablei`, `glBlendFuncSeparateEXT`); `glEnableVertexAttribArray`
/// and the like do not match. (`glEnable` / `glDisable` of the compatibility profile's fixed-function capabilities,
/// kept outside that state, invalidate the templates themselves.)
const STATE_ONLY_COMMANDS: &[&str] = &[
    "glEnable", "glDisable", "glDepthMask", "glDepthFunc", "glCullFace", "glFrontFace", "glLineWidth", "glSampleCoverage",
    "glMinSampleShading", "glLogicOp", "glProvokingVertex", "glClipControl", "glDepthBoundsEXT", "glClearColor",
    "glClearDepth", "glClearDepthf", "glClearStencil", "glBlendColor", "glBlendFunc", "glBlendFuncSeparate",
    "glBlendEquation", "glBlendEquationSeparate", "glColorMask", "glDepthRange", "glDepthRangef", "glDepthRangeArrayv",
    "glDepthRangeIndexed", "glStencilFunc", "glStencilFuncSeparate", "glStencilOp", "glStencilOpSeparate",
    "glStencilMask", "glStencilMaskSeparate", "glPolygonOffset", "glPolygonOffsetClamp", "glViewport",
    "glViewportArrayv", "glViewportIndexedf", "glViewportIndexedfv", "glScissor", "glScissorArrayv", "glScissorIndexed",
    "glScissorIndexedv", "glSampleMaski",
    // (The key holds the core polygon mode; compatibility templates refuse polygon modes other than FILL.)
    "glPolygonMode",
];

/// Whether command `cmd` is one of `STATE_ONLY_COMMANDS` (a bitmap built on first use).
fn state_only(cmd: usize) -> bool {
    static BITS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let bits = BITS.get_or_init(|| {
        let mut bits = vec![0u64; N_COMMANDS.div_ceil(64)];
        for (i, name) in COMMAND_NAMES.iter().enumerate() {
            let matches = STATE_ONLY_COMMANDS.iter().any(|base| {
                name.strip_prefix(base).is_some_and(|rest| {
                    let rest = rest.strip_prefix('i').unwrap_or(rest);
                    rest.chars().all(|c| c.is_ascii_uppercase())
                })
            });
            if matches {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        bits
    });
    bits.get(cmd / 64).is_some_and(|w| w & (1 << (cmd % 64)) != 0)
}

/// Opens the command scope of command `cmd` with its classifications (plan preservation, framebuffer status, draw
/// templates).
fn begin_classified(ctx: &mut Context, cmd: usize, preserve: bool) {
    let c = command_class(cmd);
    let fb_safe = c & CLASS_FB_STATUS_SAFE != 0;
    if c & CLASS_STATE_ONLY != 0 {
        ctx.begin_gl_command_state(preserve, fb_safe);
        return;
    }
    let tsafe = c & CLASS_TEMPLATE_SAFE != 0;
    if !tsafe {
        ctx.note_template_breaking_command(COMMAND_NAMES.get(cmd).copied().unwrap_or("?"));
    }
    ctx.begin_gl_command_keyed(preserve, fb_safe, tsafe, tsafe && c & CLASS_KEY_NEUTRAL != 0);
}

const CLASS_STATE_ONLY: u8 = 1;
const CLASS_TEMPLATE_SAFE: u8 = 2;
const CLASS_KEY_NEUTRAL: u8 = 4;
const CLASS_FB_STATUS_SAFE: u8 = 8;

/// The classifications of command `cmd` as bits (`CLASS_*`: [`state_only`], [`template_safe`], [`key_neutral`],
/// [`fb_status_safe`]), from one table built on first use (a command looks up one byte).
fn command_class(cmd: usize) -> u8 {
    static CLASSES: std::sync::OnceLock<Box<[u8]>> = std::sync::OnceLock::new();
    let t = CLASSES.get_or_init(|| {
        (0..N_COMMANDS)
            .map(|i| {
                (if state_only(i) { CLASS_STATE_ONLY } else { 0 })
                    | (if template_safe(i) { CLASS_TEMPLATE_SAFE } else { 0 })
                    | (if key_neutral(i) { CLASS_KEY_NEUTRAL } else { 0 })
                    | (if fb_status_safe(i) { CLASS_FB_STATUS_SAFE } else { 0 })
            })
            .collect()
    });
    t.get(cmd).copied().unwrap_or(0)
}

/// Whether command `cmd` changes nothing a draw template's key is built from: direct draws, glGetError and the
/// default-uniform setters (not glUniform1i / glUniform1iv, which may set the unit of a sampler).
fn key_neutral(cmd: usize) -> bool {
    static BITS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let bits = BITS.get_or_init(|| {
        const NEUTRAL: &[&str] = &[
            "glDrawArrays", "glDrawElements", "glDrawRangeElements", "glMultiDrawArrays", "glMultiDrawElements", "glGetError",
            "glUniform1", "glUniform2", "glUniform3", "glUniform4", "glUniformMatrix",
            "glProgramUniform1", "glProgramUniform2", "glProgramUniform3", "glProgramUniform4", "glProgramUniformMatrix",
        ];
        let mut bits = vec![0u64; N_COMMANDS.div_ceil(64)];
        for (i, name) in COMMAND_NAMES.iter().enumerate() {
            let base = name.trim_end_matches("ARB").trim_end_matches("EXT");
            let sampler_setter = matches!(base, "glUniform1i" | "glUniform1iv" | "glProgramUniform1i" | "glProgramUniform1iv");
            if NEUTRAL.iter().any(|p| name.starts_with(p)) && !name.contains("Indirect") && !sampler_setter {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        bits
    });
    bits.get(cmd / 64).is_some_and(|w| w & (1 << (cmd % 64)) != 0)
}

/// Whether command `cmd` is one of `TEMPLATE_SAFE_PREFIXES` (a bitmap built on first use).
fn template_safe(cmd: usize) -> bool {
    static BITS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let bits = BITS.get_or_init(|| {
        let mut bits = vec![0u64; N_COMMANDS.div_ceil(64)];
        for (i, name) in COMMAND_NAMES.iter().enumerate() {
            let safe = TEMPLATE_SAFE_PREFIXES.iter().any(|p| name.starts_with(p)) && !name.contains("Indirect") && !name.starts_with("glUseProgramStages");
            if safe {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        bits
    });
    bits.get(cmd / 64).is_some_and(|w| w & (1 << (cmd % 64)) != 0)
}

/// Whether command `cmd` is one of `FB_STATUS_SAFE_PREFIXES` (a bitmap built on first use). `glEndList` and
/// `glDrawBuffer(s)` match no prefix.
fn fb_status_safe(cmd: usize) -> bool {
    static BITS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let bits = BITS.get_or_init(|| {
        let mut bits = vec![0u64; N_COMMANDS.div_ceil(64)];
        for (i, name) in COMMAND_NAMES.iter().enumerate() {
            let safe = FB_STATUS_SAFE_PREFIXES.iter().any(|p| name.starts_with(p))
                && !name.starts_with("glEndList");
            if safe {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        bits
    });
    bits.get(cmd / 64).is_some_and(|w| w & (1 << (cmd % 64)) != 0)
}

/// Runs `f` on `handle` if it is current on this thread, or current on none (it is then borrowed for the call).
/// Returns `None` when the context does not exist, is current on another thread, or is already in use.
pub fn with_context<R>(handle: u32, f: impl FnOnce(&mut Context) -> R) -> Option<R> {
    with_context_as(handle, false, f)
}

/// [`with_context`] for the embedder's present (`swap_buffers`) or flush of the context: only the default
/// framebuffer's buffers change (the context's draw templates stay, see `Context::after_present`).
pub fn with_context_present<R>(handle: u32, f: impl FnOnce(&mut Context) -> R) -> Option<R> {
    with_context_as(handle, true, f)
}

fn with_context_as<R>(handle: u32, present: bool, f: impl FnOnce(&mut Context) -> R) -> Option<R> {
    crate::threaded::sync(usize::MAX);
    let after = |ctx: &mut Context| if present { ctx.after_present() } else { ctx.after_external_call() };
    let cur_hit = CURRENT
        .try_with(|c| match c.ctx.get() {
            Some((h, p)) if h == handle => Some(p),
            _ => None,
        })
        .unwrap_or(None);
    if let Some(ptr) = cur_hit {
        let mut f = Some(f);
        return CURRENT
            .try_with(|c| {
                if c.busy.replace(true) {
                    return None;
                }
                let _g = BusyGuard(&c.busy);
                // SAFETY: the context is current on this thread and `busy` was clear, so no other reference to it
                // exists; it is not freed while current (see the module docs).
                let ctx = unsafe { &mut *ptr.as_ptr() };
                ctx.begin_gl_command_full(false, false, true);
                ctx.end_gl_command();
                let r = (f.take().unwrap())(ctx);
                after(ctx);
                Some(r)
            })
            .unwrap_or(None);
    }
    // Not current here: borrow it from the registry if it is owned by nobody.
    let ptr = {
        let mut reg = registry();
        let e = reg.entries.get_mut(&handle)?;
        if e.owner.is_some() || e.delete_pending {
            return None;
        }
        e.owner = Some(std::thread::current().id());
        e.ptr
    };
    struct Unclaim(u32);
    impl Drop for Unclaim {
        fn drop(&mut self) {
            release(self.0);
        }
    }
    let _unclaim = Unclaim(handle);
    // SAFETY: the registry now records this thread as the owner, so no other thread dereferences the pointer, and
    // the context cannot be freed before `_unclaim` releases it. This thread has no other reference to it: it is
    // not current here.
    let ctx = unsafe { &mut *ptr.as_ptr() };
    ctx.begin_gl_command_full(false, false, true);
    ctx.end_gl_command();
    let r = f(ctx);
    after(ctx);
    Some(r)
}

// -- surfaces (window system drawables)

/// The process-wide surface registry: handles (>= 1) of the default framebuffers GLX / EGL drawables share. A surface
/// is an `Arc`: a destroyed handle only leaves the registry, and contexts still bound to the surface keep it (and its
/// GPU textures) alive until they bind something else or are destroyed.
struct SurfaceRegistry {
    next: u32,
    entries: BTreeMap<u32, Arc<Surface>>,
}

static SURFACES: Mutex<SurfaceRegistry> = Mutex::new(SurfaceRegistry { next: 1, entries: BTreeMap::new() });

fn surfaces() -> MutexGuard<'static, SurfaceRegistry> {
    SURFACES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Registers a surface and returns its handle (>= 1).
pub fn add_surface(s: Arc<Surface>) -> u32 {
    let mut reg = surfaces();
    let h = reg.next;
    reg.next += 1;
    reg.entries.insert(h, s);
    h
}

/// The surface behind a handle.
pub fn surface(handle: u32) -> Option<Arc<Surface>> {
    surfaces().entries.get(&handle).cloned()
}

/// Removes a surface from the registry (false: unknown handle). Contexts bound to it keep it until they unbind.
pub fn remove_surface(handle: u32) -> bool {
    let removed = surfaces().entries.remove(&handle);
    // (Dropped without the registry lock: the last reference releases GPU objects.)
    removed.is_some()
}

static REENTRANT_CALLS: AtomicU64 = AtomicU64::new(0);

/// How many commands were refused because they re-entered the engine while another command was running.
pub fn reentrant_calls() -> u64 {
    REENTRANT_CALLS.load(Ordering::Relaxed)
}

fn panic_message(p: &(dyn Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_string()
    }
}

/// Runs command number `cmd` (an index into `COMMAND_NAMES`) on the current context: `f` receives it. Without a
/// current context, or on a re-entrant call, the command does nothing and returns `default`. A panic in `f` is
/// caught, recorded as an error on the context (`GL_OUT_OF_MEMORY`) and turns into `default`.
pub fn dispatch<R>(cmd: usize, default: R, f: impl FnOnce(&mut Context) -> R) -> R {
    crate::threaded::sync(cmd);
    let r = dispatch_inner(cmd, default, true, f);
    run_flush_hook();
    r
}

/// `TWILIGHT_CALL_COUNTS=1`: the calls of each command, the most frequent ones printed on stderr every 5 s (what a program
/// calls per frame: the commands worth a fast path).
fn count_call(cmd: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TWILIGHT_CALL_COUNTS").is_some_and(|v| v != "0")) {
        return;
    }
    static COUNTS: [AtomicU64; N_COMMANDS] = [const { AtomicU64::new(0) }; N_COMMANDS];
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if let Some(c) = COUNTS.get(cmd) {
        c.fetch_add(1, Ordering::Relaxed);
    }
    if TOTAL.fetch_add(1, Ordering::Relaxed) % 4096 != 0 {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *last {
        None => *last = Some(now),
        Some(t) if now.duration_since(t).as_secs() >= 5 => {
            *last = Some(now);
            let mut v: Vec<(u64, usize)> = COUNTS.iter().enumerate().map(|(i, c)| (c.swap(0, Ordering::Relaxed), i)).filter(|x| x.0 > 0).collect();
            v.sort_unstable_by(|a, b| b.cmp(a));
            let all: u64 = v.iter().map(|x| x.0).sum();
            let top: Vec<String> = v.iter().take(60).map(|(n, i)| format!("{} {n}", COMMAND_NAMES.get(*i).copied().unwrap_or("?"))).collect();
            eprintln!("Twilight: calls in the last 5 s: {all} | {}", top.join(", "));
        }
        _ => {}
    }
}

/// `TWILIGHT_CALL_COUNTS=1`, threaded dispatch: the commands that made the application's thread wait for the worker (they
/// run on the application's thread), printed with the call counts.
pub(crate) fn count_drain(cmd: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TWILIGHT_CALL_COUNTS").is_some_and(|v| v != "0")) {
        return;
    }
    static COUNTS: [AtomicU64; N_COMMANDS + 1] = [const { AtomicU64::new(0) }; N_COMMANDS + 1];
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if let Some(c) = COUNTS.get(cmd.min(N_COMMANDS)) {
        c.fetch_add(1, Ordering::Relaxed);
    }
    if TOTAL.fetch_add(1, Ordering::Relaxed) % 256 != 0 {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *last {
        None => *last = Some(now),
        Some(t) if now.duration_since(t).as_secs() >= 5 => {
            *last = Some(now);
            let mut v: Vec<(u64, usize)> = COUNTS.iter().enumerate().map(|(i, c)| (c.swap(0, Ordering::Relaxed), i)).filter(|x| x.0 > 0).collect();
            v.sort_unstable_by(|a, b| b.cmp(a));
            let all: u64 = v.iter().map(|x| x.0).sum();
            let top: Vec<String> = v.iter().take(40).map(|(n, i)| format!("{} {n}", COMMAND_NAMES.get(*i).copied().unwrap_or("(embedder)"))).collect();
            eprintln!("Twilight: waits for the worker in the last 5 s: {all} | {}", top.join(", "));
        }
        _ => {}
    }
}

/// `begin`: the command scope is opened here with the command's classifications (else `f` opens it).
fn dispatch_inner<R>(cmd: usize, default: R, begin: bool, f: impl FnOnce(&mut Context) -> R) -> R {
    count_call(cmd);
    // A command called after this thread's thread-locals were destroyed (an exit handler of a C++ static, run after
    // the main thread's TLS destructors) has no context: it returns the default.
    let mut default = Some(default);
    let r = CURRENT.try_with(|cur| {
        let Some((_, ptr)) = cur.ctx.get() else { return default.take().unwrap() };
        if cur.busy.replace(true) {
            REENTRANT_CALLS.fetch_add(1, Ordering::Relaxed);
            return default.take().unwrap();
        }
        let _g = BusyGuard(&cur.busy);
        // SAFETY: the context is current on this thread (only this thread dereferences it), `busy` was clear so
        // no other reference to it exists, and it is not freed while current (see the module docs).
        let ctx = unsafe { &mut *ptr.as_ptr() };
        let compat_only = crate::gen::commands::COMPAT_ONLY_BITS.get(cmd / 64).is_some_and(|word| word & (1 << (cmd % 64)) != 0);
        if compat_only && !ctx.is_compat_profile() {
            ctx.error(gl_core::GlError::invalid_operation(format!("{}: requires a compatibility context", COMMAND_NAMES[cmd])));
            return default.take().unwrap();
        }
        let preserve = DRAW_PLAN_PRESERVING.get(cmd / 64).is_some_and(|word| word & (1 << (cmd % 64)) != 0);
        if !preserve {
            ctx.note_plan_dropping_command(COMMAND_NAMES.get(cmd).copied().unwrap_or("?"));
        }
        if begin {
            begin_classified(ctx, cmd, preserve);
        }
        let result = catch_unwind(AssertUnwindSafe(|| f(&mut *ctx)));
        ctx.end_gl_command();
        match result {
            Ok(r) => r,
            Err(p) => {
                ctx.begin_gl_command(false);
                ctx.end_gl_command();
                let name = COMMAND_NAMES.get(cmd).copied().unwrap_or("?");
                ctx.panicked(name, &panic_message(&*p));
                default.take().unwrap()
            }
        }
    });
    match r {
        Ok(r) => r,
        Err(_) => default.take().unwrap(),
    }
}

/// Runs a command queued by the threaded dispatch on the worker thread (`run`: the command, which runs it on the context it
/// is given and drops itself when given none): in a command scope of its own, as [`dispatch_inner`] opens it on the
/// application's thread. (The queue holds no command while a display list is compiled or between glBegin and glEnd, see
/// `threaded`.)
pub(crate) fn run_deferred(ctx: &mut Context, cmd: usize, run: impl FnOnce(Option<&mut Context>)) {
    count_call(cmd);
    let compat_only = crate::gen::commands::COMPAT_ONLY_BITS.get(cmd / 64).is_some_and(|word| word & (1 << (cmd % 64)) != 0);
    if compat_only && !ctx.is_compat_profile() {
        ctx.error(gl_core::GlError::invalid_operation(format!("{}: requires a compatibility context", COMMAND_NAMES[cmd])));
        run(None);
        return;
    }
    let preserve = DRAW_PLAN_PRESERVING.get(cmd / 64).is_some_and(|word| word & (1 << (cmd % 64)) != 0);
    if !preserve {
        ctx.note_plan_dropping_command(COMMAND_NAMES.get(cmd).copied().unwrap_or("?"));
    }
    debug_assert!(!ctx.compat_gate_active(), "a queued command while a list is compiled or inside glBegin / glEnd");
    begin_classified(ctx, cmd, preserve);
    let result = catch_unwind(AssertUnwindSafe(|| run(Some(&mut *ctx))));
    ctx.end_gl_command();
    if let Err(p) = result {
        ctx.begin_gl_command(false);
        ctx.end_gl_command();
        let name = COMMAND_NAMES.get(cmd).copied().unwrap_or("?");
        ctx.panicked(name, &panic_message(&*p));
    }
}

/// The function called after `glFlush` / `glFinish` (window systems present front buffer rendering then).
static FLUSH_HOOK: Mutex<Option<fn(finish: bool)>> = Mutex::new(None);

thread_local! {
    /// 0: nothing pending, 1: a `glFlush` ran, 2: a `glFinish` ran (the hook is called when the command is done).
    static FLUSH_PENDING: Cell<u8> = const { Cell::new(0) };
}

/// Sets the flush hook (`None` removes it). It runs on the calling thread after the command, outside the command's
/// context borrow, so it may call [`with_context`] and the platform layer's entry points.
pub fn set_flush_hook(hook: Option<fn(finish: bool)>) {
    *FLUSH_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = hook;
}

/// Asks for the flush hook to run once the current command returns (called by `glFlush` / `glFinish`).
pub fn request_flush_hook(finish: bool) {
    FLUSH_PENDING.with(|p| p.set(if finish { 2 } else { 1 }));
}

fn run_flush_hook() {
    let p = FLUSH_PENDING.with(|p| p.replace(0));
    if p != 0 {
        let hook = *FLUSH_HOOK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = hook {
            h(p == 2);
        }
    }
}

thread_local! {
    /// The facade asked for blocking commands to be tried synchronously (see [`dispatch_blocking`]).
    static TRY_SYNC_MODE: Cell<bool> = const { Cell::new(false) };
    /// The last blocking command could not finish without waiting and was rolled back.
    static LAST_WOULD_BLOCK: Cell<bool> = const { Cell::new(false) };
    /// The deferred read the last blocking command registered (0: none), see [`last_call_deferred`].
    static LAST_DEFERRED: Cell<u32> = const { Cell::new(0) };
}

/// Switches the "try synchronously" mode of blocking commands on this thread (the JS facade sets it around a call
/// of the plain, non-`promising` export).
pub fn set_try_sync(on: bool) {
    TRY_SYNC_MODE.with(|m| m.set(on));
}

/// Whether the last blocking command run in try-sync mode had to wait: its effects were rolled back and it must be
/// run again (blocking).
pub fn last_call_would_block() -> bool {
    LAST_WOULD_BLOCK.with(|m| m.get())
}

/// The deferred read (`Context::complete_deferred`) the last blocking command registered, 0 for none. A command in
/// try-sync mode whose readback is not complete yet validates, starts the readback and returns; its result lands
/// in client memory when the deferred read completes.
pub fn last_call_deferred() -> u32 {
    LAST_DEFERRED.with(|m| m.get())
}

/// [`dispatch`] for a command that may wait for the GPU.
///
/// Normally it runs inside `gpu::allow_blocking()`. In try-sync mode ([`set_try_sync`]) it runs inside
/// `gpu::try_sync()` instead: a wait that cannot complete immediately makes the backend note a would-block, and
/// the command's error state is rolled back ([`Context::rollback`]) and `default` returned; [`last_call_would_block`]
/// then says the command has to be repeated. A command must therefore not change GL state before its first wait.
/// A command that deferred its readback instead leaves the id in [`last_call_deferred`].
pub fn dispatch_blocking<R>(cmd: usize, default: R, f: impl FnOnce(&mut Context) -> R) -> R {
    LAST_DEFERRED.with(|m| m.set(0));
    if !TRY_SYNC_MODE.with(|m| m.get()) {
        LAST_WOULD_BLOCK.with(|m| m.set(false));
        let _scope = gpu::allow_blocking();
        return dispatch(cmd, default, f);
    }
    let _scope = gpu::try_sync();
    let r = dispatch(cmd, None, |ctx| {
        let cp = ctx.checkpoint();
        let first = ctx.last_deferred_id();
        let r = f(ctx);
        if gpu::would_block_hit() {
            ctx.rollback(cp);
            ctx.cancel_deferred_since(first);
            None
        } else {
            LAST_DEFERRED.with(|m| m.set(ctx.take_started_deferred()));
            Some(r)
        }
    });
    LAST_WOULD_BLOCK.with(|m| m.set(r.is_none() && gpu::would_block_hit()));
    r.unwrap_or(default)
}

// ---------------------------------------------------------------------------------------------------------------
// Compatibility dispatch: glBegin/glEnd gating and display list compilation (TS `installDispatch`).
// ---------------------------------------------------------------------------------------------------------------

/// Whether the current context of this thread is compiling a display list or between glBegin and glEnd. False
/// without a current context or on a re-entrant call (the dispatch below refuses those anyway).
fn gate_active() -> bool {
    CURRENT.try_with(|cur| match cur.ctx.get() {
        // SAFETY: the context is current on this thread and `busy` is clear, so no `&mut Context` exists; the
        // shared reference lives for this read only.
        Some((_, ptr)) if !cur.busy.get() => unsafe { ptr.as_ref() }.compat_gate_active(),
        _ => false,
    })
    .unwrap_or(false)
}

/// An element count from a GL size argument: negative is empty.
#[inline]
pub fn len_of(n: i64) -> usize {
    usize::try_from(n).unwrap_or(0)
}

/// The product of element counts, `None` when it does not fit (the command is then not captured).
#[inline]
pub fn mul_len(factors: &[usize]) -> Option<usize> {
    factors.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
}

/// The client data of one pointer argument of a compiled command, owned by the replay closure.
///
/// `Null` stays null; `Offset` is a buffer offset (a pixel unpack / element array buffer is bound), kept as an
/// integer and passed back unchanged.
pub enum ListData<T> {
    Null,
    Owned(Vec<T>),
    Offset(usize),
}

impl<T> ListData<T> {
    /// Copies the pointer argument as sized by the command (a null pointer stays null).
    ///
    /// # Safety
    /// For `Elems(n)`, `p` is null or readable for `n` elements (the GL client's contract for the command).
    pub unsafe fn capture(p: *const T, size: crate::imp::list_size::ListSize) -> Option<ListData<T>> {
        use crate::imp::list_size::ListSize;
        if p.is_null() {
            return Some(ListData::Null);
        }
        match size {
            ListSize::Keep => Some(ListData::Offset(p as usize)),
            ListSize::Elems(n) => {
                let bytes = n.checked_mul(std::mem::size_of::<T>())?;
                let mut v: Vec<T> = Vec::new();
                v.try_reserve_exact(n).ok()?;
                // SAFETY: `v` has room for `n` elements; the source is readable for `bytes` bytes (caller's
                // contract); bytewise copying needs no alignment, and every pointee type is plain data.
                unsafe {
                    std::ptr::copy_nonoverlapping(p.cast::<u8>(), v.as_mut_ptr().cast::<u8>(), bytes);
                    v.set_len(n);
                }
                Some(ListData::Owned(v))
            }
        }
    }

    /// The pointer to pass back to the command (null for a null original).
    pub fn as_ptr(&self) -> *const T {
        match self {
            ListData::Null => std::ptr::null(),
            ListData::Owned(v) => v.as_ptr(),
            ListData::Offset(o) => *o as *const T,
        }
    }
}

/// [`dispatch`] / [`dispatch_blocking`] for an implemented command of the compatibility dispatcher: while no list
/// is compiled and no glBegin is open it is the plain dispatch (one test); otherwise the TS wrapper applies:
/// `LIST_COMPILE_ERROR`, recording into the list (`capture` makes the replay, `None`: not capturable, the command
/// runs now), `GL_COMPILE` returning without executing, and the glBegin/glEnd check. `flags` are the `F_*` bits
/// of `gl_core::compat::dispatch`, `target` the first argument for the proxy flags.
pub fn dispatch_listed<R>(
    cmd: usize,
    default: R,
    flags: u32,
    target: u32,
    f: impl FnOnce(&mut Context) -> R,
    capture: impl FnOnce(&Context) -> Option<ListFn>,
) -> R {
    crate::threaded::sync(cmd);
    if flags & F_BLOCKING != 0 {
        if gate_active() {
            let name = COMMAND_NAMES.get(cmd).copied().unwrap_or("?");
            let run = dispatch(cmd, false, |ctx| ctx.gate_decide(name, flags, target, capture));
            if !run {
                return default;
            }
        }
        return dispatch_blocking(cmd, default, f);
    }

    // On the common path this folds the compatibility gate probe into the ordinary dispatch. The previous wrapper
    // performed a separate TLS lookup just to discover that no display list / glBegin gate was active, then looked
    // the current context up again in `dispatch`. The gate itself remains inside the command boundary so list
    // compilation and begin/end validation observe the same profile and error handling as before.
    let mut f = Some(f);
    let mut capture = Some(capture);
    let preserve = crate::gen::commands::DRAW_PLAN_PRESERVING
        .get(cmd / 64)
        .is_some_and(|word| word & (1 << (cmd % 64)) != 0);
    // (The scope is opened below, after the gate: once.)
    let result = dispatch_inner(cmd, None, false, |ctx| {
        if ctx.compat_gate_active() {
            // The legacy wrapper used a separate dispatch for this gate stage, so its API scope ended before the
            // command body got a fresh scope. Preserve that invalidation boundary for captured draws. (Recording or
            // allowing the command changes no framebuffer: its framebuffer statuses stay as safe as the command.)
            begin_classified(ctx, cmd, false);
            let name = COMMAND_NAMES.get(cmd).copied().unwrap_or("?");
            let replay = capture.take().expect("command gate is entered at most once");
            let run = ctx.gate_decide(name, flags, target, replay);
            ctx.end_gl_command();
            if !run {
                return None;
            }
        }
        begin_classified(ctx, cmd, preserve);
        Some(f.take().expect("command body is executed at most once")(ctx))
    });
    run_flush_hook();
    result.unwrap_or(default)
}

/// [`dispatch_listed`] for a command that is not compiled into lists (`NOT_COMPILED`, or whose pointer arguments
/// cannot be sized): the glBegin/glEnd check and `LIST_COMPILE_ERROR` still apply.
pub fn dispatch_gated<R>(cmd: usize, default: R, flags: u32, target: u32, f: impl FnOnce(&mut Context) -> R) -> R {
    dispatch_listed(cmd, default, flags, target, f, |_| None)
}

static UNIMPLEMENTED: [AtomicU64; N_COMMANDS] = [const { AtomicU64::new(0) }; N_COMMANDS];

/// The body of a command without an implementation: counts the call, records `GL_INVALID_OPERATION` on the
/// current context and returns `default`.
pub fn unimplemented<R>(cmd: usize, default: R) -> R {
    if let Some(counter) = UNIMPLEMENTED.get(cmd) {
        counter.fetch_add(1, Ordering::Relaxed);
    }
    let name = COMMAND_NAMES.get(cmd).copied().unwrap_or("?");
    dispatch(cmd, (), |ctx| ctx.unimplemented(name));
    default
}

/// The commands that were called without an implementation, with their call counts.
pub fn unimplemented_calls() -> Vec<(&'static str, u64)> {
    UNIMPLEMENTED
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let n = c.load(Ordering::Relaxed);
            (n > 0).then(|| (COMMAND_NAMES[i], n))
        })
        .collect()
}
