//! [`Context`]: the state of one GL context, as a struct of subsystems.
//!
//! The commands live next to their subsystem (`state.rs`, `framebuffers/`, `query.rs`, `strings.rs`) as
//! `impl Context` blocks; this file has the context itself, the error and debug plumbing and flush / finish.

use std::sync::Arc;

use gpu::{CommandStream, Limits, SharedAdapter, TextureId, WaitResult};

use crate::debug::DebugLog;
use crate::error::ErrorState;
use crate::state::State;
use crate::strings::Strings;
use crate::types::GLenum;
use crate::{DebugMessage, GlError, GlResult, ShareGroup};

/// The API a context implements.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Profile {
    Core,
    Compatibility,
    Es,
}

/// What a context is created with.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ContextAttribs {
    pub profile: Profile,
    pub major: u32,
    pub minor: u32,
    /// Size of the default framebuffer.
    pub width: u32,
    pub height: u32,
    /// A debug context (`GL_CONTEXT_FLAG_DEBUG_BIT`, `GL_DEBUG_OUTPUT` initially on).
    pub debug: bool,
    pub forward_compatible: bool,
    /// The default framebuffer has a depth buffer.
    pub depth: bool,
    /// The default framebuffer has a stencil buffer.
    pub stencil: bool,
    /// The default framebuffer has an alpha channel (`alpha: false`: an RGB8 back buffer, alpha reads as 1).
    pub alpha: bool,
    /// Buffers allocated by this context keep a CPU shadow of their contents (`shadowBuffers`, default on); off, reads
    /// go to the GPU.
    pub shadow_buffers: bool,
    /// Lowered device limits as (index into `gpu::Limits::NAMES`, value) pairs (`GL46ContextOptions.limits`). The
    /// context's effective limits are the adapter's lowered by these, never raised ([`Context::limits`]).
    pub limits_override: Vec<(usize, u64)>,
    /// Maximum generic vertex attributes exposed by the context (1..32).
    pub max_vertex_attribs: u32,
    /// Name-zero texture objects are available (off for WebGL semantics).
    pub default_textures: bool,
    /// `api: 'gles'` of the TS options: with `profile: Es`, a native OpenGL ES context (EGL / GLES programs: ES version
    /// and extension strings, default vertex array, client arrays). `Es` without it is the WebGL-style ES layer.
    pub api_gles: bool,
    /// `clientArrays` option (client-side vertex / index arrays with vertex array object 0); `None`: the default
    /// ([`Context::client_arrays_enabled`]).
    pub client_arrays: Option<bool>,
    /// `defaultVertexArray` option (vertex array object 0 is a default vertex array); `None`: the default
    /// ([`Context::default_vertex_array`]).
    pub default_vertex_array: Option<bool>,
    /// The embedder's EGL supplies EGL images (`eglImages`): native ES contexts advertise `GL_OES_EGL_image`.
    pub egl_images: bool,
    /// Default framebuffer configuration (phase 6; the EGL/GLX config or glcts render config). `samples`: 0 or 1 is
    /// single-sampled, otherwise the sample count of the default framebuffer (TS `antialias`: 4).
    pub samples: u32,
    /// Separate front and back color buffers (`GL_DOUBLEBUFFER`); swaps copy back to front (TS `doubleBuffered`).
    pub double_buffered: bool,
    /// Left and right color buffers (`GL_STEREO`).
    pub stereo: bool,
    /// GL internal format of the default color buffer (`GL_RGBA8`, `GL_RGB8`, `GL_RGB565`, `GL_RGBA4`, `GL_RGB5_A1`,
    /// `GL_RGB10_A2`, `GL_RGBA16F`; TS `SurfaceConfig.colorFormat`); 0 = derived from `alpha` (RGBA8 / RGB8).
    pub color_format: u32,
    /// `GL_LOSE_CONTEXT_ON_RESET` reset notification strategy (robust context).
    pub lose_context_on_reset: bool,
    /// `GL_CONTEXT_FLAG_ROBUST_ACCESS_BIT`.
    pub robust_access: bool,
    /// `GL_CONTEXT_FLAG_NO_ERROR_BIT` (KHR_no_error).
    pub no_error: bool,
    /// Swaps keep the back buffer's contents (TS `preserveDrawingBuffer`, default on); off, the back buffers are cleared
    /// after each swap.
    pub preserve_drawing_buffer: bool,
    /// Bits per accumulation buffer component of the default framebuffer (compatibility profile; 0: none).
    pub accum_bits: u32,
    /// Callback ID for reading client memory in wasm (platform-web's `readClientMemory` option).
    /// When set, `Context::read_client` calls the registered callback instead of directly reading memory.
    pub read_client_memory_id: Option<u32>,
}

impl Default for ContextAttribs {
    fn default() -> Self {
        ContextAttribs {
            profile: Profile::Core,
            major: 4,
            minor: 6,
            width: 64,
            height: 64,
            debug: false,
            forward_compatible: false,
            depth: true,
            stencil: true,
            alpha: true,
            shadow_buffers: true,
            limits_override: Vec::new(),
            max_vertex_attribs: 32,
            default_textures: true,
            api_gles: false,
            client_arrays: None,
            default_vertex_array: None,
            egl_images: false,
            samples: 0,
            double_buffered: false,
            stereo: false,
            color_format: 0,
            lose_context_on_reset: false,
            robust_access: false,
            no_error: false,
            preserve_drawing_buffer: true,
            accum_bits: 0,
            read_client_memory_id: None,
        }
    }
}

/// The error-reporting state of a context at a point in time (see [`Context::checkpoint`]).
#[derive(Clone, Debug)]
pub struct Checkpoint {
    errors: ErrorState,
    debug: DebugLog,
    khr_log: std::collections::VecDeque<DebugMessage>,
    last_error: Option<GlError>,
}

/// One GL context. `Send`, not `Sync`: one thread uses it at a time.
pub struct Context {
    pub(crate) attribs: ContextAttribs,
    pub(crate) adapter: SharedAdapter,
    /// The adapter's limits lowered by `attribs.limits_override`: what GL behaviour reads (see [`Context::limits`]).
    pub(crate) limits: Limits,
    pub(crate) share: Arc<ShareGroup>,
    pub(crate) stream: CommandStream,
    pub(crate) errors: ErrorState,
    /// The newest error recorded since [`Context::take_last_error`]: the JS facade's `throwOnError` reads it.
    pub(crate) last_error: Option<GlError>,
    pub(crate) debug: DebugLog,
    /// KHR_debug state (callback, filters, groups, message log, labels).
    pub(crate) dbg: crate::debug_api::DebugApi,
    /// Memory objects, bindless handles, shading rate attachments (phase 5 extensions).
    pub(crate) ext: crate::external::ExtState,
    pub(crate) state: State,
    pub(crate) strings: Strings,
    pub(crate) buffers: crate::buffers::BufferBindings,
    pub(crate) textures: crate::textures::TextureBindings,
    pub(crate) framebuffers: crate::framebuffers::FramebufferState,
    pub(crate) passes: crate::passes::Passes,
    /// Shader and program state of this context (the objects are in the share group).
    pub(crate) programs: crate::programs::ProgramState,
    pub(crate) vertex: crate::vertex::VertexState,
    pub(crate) xfb: crate::xfb::XfbState,
    pub(crate) queries: crate::queries::QueryState,
    /// NV_fence / APPLE_fence objects.
    pub(crate) legacy_fences: crate::legacy_fence::LegacyFences,
    /// GL_PGI_misc_hints, GL_QCOM_tiled_rendering and GL_ARM_shader_core_properties state (`legacy_hints.rs`).
    pub(crate) legacy_hints: crate::legacy_hints::LegacyHints,
    /// GL_SGIX_async, GL_SGIX_instruments state (`legacy_sgi.rs`).
    pub(crate) legacy_sgi: crate::legacy_sgi::LegacySgi,
    /// GL_SUN_global_alpha and GL_3DFX_tbuffer state (`legacy_ff.rs`).
    pub(crate) legacy_ff: crate::legacy_ff::LegacyFf,
    /// Range hints and client element arrays of the vendor extensions (`legacy_arrays.rs`).
    pub(crate) legacy_arrays: crate::legacy_arrays::LegacyArrays,
    /// Draw-time state: pipeline and bind group caches, the open pass, emulation state (`draw/`).
    pub(crate) draw: crate::draw::DrawState,
    /// EXT_mesh_shader emulation state.
    pub(crate) mesh: crate::mesh::MeshState,
    /// Sparse texture bookkeeping (dirty textures, the zero page buffer), see `textures/sparse.rs`.
    pub(crate) sparse: crate::textures::SparseCtx,
    /// Readbacks whose completion is deferred (see `readback.rs`).
    pub(crate) deferred: crate::readback::DeferredReads,
    /// Compatibility-profile state (`compat/`).
    pub(crate) compat: crate::compat::Compat,
    /// Callback for reading client memory (wasm `readClientMemory` option).
    pub(crate) read_client_memory: Option<Arc<dyn Fn(usize, usize) -> Option<Vec<u8>> + Send + Sync>>,
    /// The adapter's `out_of_memory_count` this context has reported (see [`Context::device_out_of_memory`]).
    pub(crate) oom_seen: u64,
    /// Per format of `draw::bias_probe::PROBED_FORMATS`: the measured step of the pipeline's depth bias, GL's `r` of the format
    /// where it is native (see [`Context::depth_bias_step`]).
    pub(crate) depth_bias_probed: std::cell::Cell<[crate::draw::bias_probe::BiasStep; 3]>,
}

const _: fn() = || {
    fn is_send<T: Send>() {}
    is_send::<Context>();
};

impl ContextAttribs {
    /// A native OpenGL ES context (TS `nativeES`: `profile === 'es' && api === 'gles'`).
    pub fn is_native_es(&self) -> bool {
        self.profile == Profile::Es && self.api_gles
    }

    /// TS `clientArrays`: client-side arrays with vertex array object 0 (default: compat profile and native ES).
    pub fn client_arrays_enabled(&self) -> bool {
        self.client_arrays.unwrap_or(self.profile == Profile::Compatibility || self.is_native_es())
    }

    /// TS `options.defaultVertexArray`: vertex array object 0 is a default vertex array (default: compat profile and
    /// native ES).
    pub fn default_vertex_array_enabled(&self) -> bool {
        self.default_vertex_array.unwrap_or(self.profile == Profile::Compatibility || self.is_native_es())
    }

    /// TS `esVersion`: 0 on desktop, the requested 200..=320 on a native ES context (default 320), 300 on a
    /// WebGL-style ES context.
    pub fn es_version(&self) -> u32 {
        if self.profile != Profile::Es {
            0
        } else if self.api_gles && (2..=3).contains(&self.major) {
            self.major * 100 + self.minor.min(9) * 10
        } else if self.api_gles {
            320
        } else {
            300
        }
    }
}

impl Context {
    /// Any ES context (TS `es`): native or WebGL-style.
    pub fn is_es(&self) -> bool {
        self.attribs.profile == Profile::Es
    }

    /// A native OpenGL ES context (TS `nativeES`).
    pub fn is_native_es(&self) -> bool {
        self.attribs.is_native_es()
    }

    /// TS `esVersion` (0 desktop; native ES 200..=320; WebGL-style 300).
    pub fn es_version(&self) -> u32 {
        self.attribs.es_version()
    }

    /// TS `gl31Compat`: a compatibility context requested as 3.1 reports OpenGL 3.1 (3.1 has no profiles).
    pub fn gl31_compat(&self) -> bool {
        self.is_compat() && !self.attribs.api_gles && self.attribs.major == 3 && self.attribs.minor == 1
    }

    /// TS `clientArrays`: client-side arrays with vertex array object 0 (default: compat profile and native ES).
    pub fn client_arrays_enabled(&self) -> bool {
        self.attribs.client_arrays_enabled()
    }

    /// TS `options.defaultVertexArray`: vertex array object 0 is a default vertex array (default: compat profile
    /// and native ES).
    pub fn default_vertex_array(&self) -> bool {
        self.attribs.default_vertex_array_enabled()
    }

    /// Creates a context in the share group `share` (`None`: a new group). Pass another context's
    /// [`Context::share_group`] to share its objects.
    pub fn new(adapter: SharedAdapter, attribs: &ContextAttribs, share: Option<Arc<ShareGroup>>) -> Context {
        let limits = adapter.limits().lowered(&attribs.limits_override);
        let max_viewport = limits.max_texture_dimension_2d.min(u64::from(u32::MAX)) as u32;
        let framebuffers = crate::framebuffers::FramebufferState::new(adapter.as_ref(), attribs.width, attribs.height, crate::framebuffers::SurfaceConfig::of(attribs));
        let mut ctx = Context {
            attribs: attribs.clone(),
            share: share.unwrap_or_else(|| Arc::new(ShareGroup::new())),
            stream: CommandStream::new(adapter.clone()),
            errors: ErrorState::default(),
            last_error: None,
            oom_seen: adapter.out_of_memory_count_async(),
            depth_bias_probed: std::cell::Cell::new([crate::draw::bias_probe::BiasStep::Unprobed; 3]),
            debug: DebugLog::default(),
            dbg: Default::default(),
            ext: Default::default(),
            state: State::new(attribs.width, attribs.height, max_viewport, attribs.debug),
            strings: Strings::new(attribs, adapter.features(), adapter.info().subgroup_max_size, &adapter.info().renderer(crate::VERSION)),
            buffers: Default::default(),
            textures: crate::textures::TextureBindings::new(attribs.is_native_es()),
            framebuffers,
            passes: Default::default(),
            programs: crate::programs::ProgramState::new(attribs.is_native_es()),
            vertex: crate::vertex::VertexState::new(attribs),
            xfb: crate::xfb::XfbState::new(),
            queries: Default::default(),
            legacy_fences: Default::default(),
            legacy_hints: Default::default(),
            legacy_sgi: Default::default(),
            legacy_ff: Default::default(),
            legacy_arrays: Default::default(),
            draw: crate::draw::DrawState::new(&adapter),
            mesh: crate::mesh::MeshState::default(),
            sparse: Default::default(),
            deferred: Default::default(),
            compat: Default::default(),
            read_client_memory: None,
            adapter,
            limits,
        };
        if ctx.is_native_es() {
            // OpenGL ES always encodes writes to sRGB images (FRAMEBUFFER_SRGB_EXT of EXT_sRGB_write_control starts
            // enabled) and filters cube maps seamlessly.
            ctx.state.set_cap(crate::enums::GL_FRAMEBUFFER_SRGB, true);
            ctx.state.set_cap(crate::enums::GL_TEXTURE_CUBE_MAP_SEAMLESS, true);
        }
        ctx.framebuffers.default.record_initial_clear(&mut ctx.stream);
        ctx.share.context_created();
        ctx
    }

    pub fn attribs(&self) -> &ContextAttribs {
        &self.attribs
    }

    /// The effective device limits: the adapter's, lowered by the context option (never raised). Every GL limit
    /// and validation reads these, not `adapter().limits()`.
    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    pub fn adapter(&self) -> &SharedAdapter {
        &self.adapter
    }

    pub fn share_group(&self) -> &Arc<ShareGroup> {
        &self.share
    }

    /// Sets the callback for reading client memory (wasm `readClientMemory` option).
    pub fn set_read_client_memory(&mut self, callback: Option<Arc<dyn Fn(usize, usize) -> Option<Vec<u8>> + Send + Sync>>) {
        self.read_client_memory = callback;
    }

    /// The callback of [`Context::set_read_client_memory`].
    pub fn read_client_memory_hook(&self) -> Option<Arc<dyn Fn(usize, usize) -> Option<Vec<u8>> + Send + Sync>> {
        self.read_client_memory.clone()
    }

    /// Whether client addresses are read through an embedder callback instead of native pointers.
    pub fn has_read_client_memory(&self) -> bool {
        self.read_client_memory.is_some()
    }

    /// Reads an embedder-owned address without dereferencing it as native memory.
    pub fn read_registered_client_memory(&self, addr: usize, len: usize) -> Option<Vec<u8>> {
        let bytes = self.read_client_memory.as_ref()?(addr, len)?;
        (bytes.len() >= len).then(|| bytes[..len].to_vec())
    }

    /// Reallocates the context's own default framebuffer (its contents are cleared; surfaces bound as the default
    /// framebuffer are not touched). Viewport and scissor keep their values, as in GL.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.draw.single_plan = None;
        self.submit();
        self.framebuffers.default.release(self.adapter.as_ref());
        self.attribs.width = width;
        self.attribs.height = height;
        let config = self.framebuffers.default.config;
        self.framebuffers.default = crate::framebuffers::DefaultFramebuffer::new(self.adapter.as_ref(), width, height, config);
        self.framebuffers.default.record_initial_clear(&mut self.stream);
    }

    /// The image of the context's own default framebuffer that is presented (the back left buffer; its resolve
    /// texture when multisampled).
    pub fn default_color_texture(&self) -> TextureId {
        self.framebuffers.default.color_buf().image().0
    }

    // -- the API boundary

    /// Records the error of a failed command.
    pub fn record(&mut self, r: GlResult<()>) {
        self.submit_if_wanted();
        if !self.draw.single_plan_allowed || r.is_err() {
            self.draw.single_plan = None;
        }
        if let Err(e) = r {
            self.error(e);
        }
    }

    /// Starts a GL API command. The dispatcher permits plan reuse only for draws and default-uniform setters;
    /// every other command invalidates before execution, including setters that have no result to record.
    /// Direct core callers use the ordinary draw path unless they also maintain this API command boundary.
    pub fn begin_gl_command(&mut self, preserve_draw_plan: bool) {
        self.begin_gl_command_with(preserve_draw_plan, false);
    }

    /// [`Context::begin_gl_command`] for a command that the dispatcher knows cannot change whether a framebuffer is
    /// complete (`fb_status_safe`: draws, binds of buffers and textures, state setters): framebuffer statuses
    /// computed since the last other command of the share group are reused. Any other command invalidates them
    /// at its start and its end.
    pub fn begin_gl_command_with(&mut self, preserve_draw_plan: bool, fb_status_safe: bool) {
        self.begin_gl_command_full(preserve_draw_plan, fb_status_safe, false);
    }

    /// [`Context::begin_gl_command_full`] for a command that changes `Context::state` only (enables, blending, depth,
    /// stencil, viewports, ...): the draw templates stay, keyed with the state's fingerprint (`State::fingerprint`).
    pub fn begin_gl_command_state(&mut self, preserve_draw_plan: bool, fb_status_safe: bool) {
        self.begin_gl_command_full(preserve_draw_plan, fb_status_safe, true);
        self.draw.state_dirty = true;
        self.draw.key_dirty = true;
    }

    /// [`Context::begin_gl_command_with`] for a command that the dispatcher knows changes nothing a draw template
    /// depends on but what a template's key holds (`template_safe`: draws, default-uniform setters, binds). Any other
    /// command invalidates the templates (it moves the state generation they are keyed with).
    pub fn begin_gl_command_full(&mut self, preserve_draw_plan: bool, fb_status_safe: bool, template_safe: bool) {
        self.begin_gl_command_keyed(preserve_draw_plan, fb_status_safe, template_safe, false);
    }

    /// [`Context::begin_gl_command_full`]; `key_neutral`: the command changes nothing the key of a draw template is
    /// built from (draws, and default-uniform setters other than the integer ones that may set a sampler's unit), so
    /// the next draw may reuse the key of the last one (see `draw_body::template_key_cached`).
    pub fn begin_gl_command_keyed(&mut self, preserve_draw_plan: bool, fb_status_safe: bool, template_safe: bool, key_neutral: bool) {
        if !key_neutral {
            self.draw.key_dirty = true;
        }
        if !template_safe {
            self.move_template_gen();
        }
        // (Set by the draw command that looks up its template, for that command's draw only.)
        self.draw.template_pending = false;
        self.draw.template_check = None;
        self.share.begin_command(!self.share.has_shared_contexts());
        self.draw.single_plan_allowed = preserve_draw_plan;
        if !preserve_draw_plan {
            self.draw.single_plan = None;
            self.draw.single_plan_ready = false;
            self.draw.pool_free = None;
        }
        self.draw.fb_status_safe = fb_status_safe;
        if !fb_status_safe {
            self.share.bump_fb_epoch();
        }
    }

    /// The share group without a reference count of its own (the clone-then-lock pattern: the guard borrows the
    /// handle, not `self`). The handle must not outlive the call: the context keeps the group alive, and never
    /// replaces it.
    pub(crate) fn share_ref(&self) -> ShareRef {
        ShareRef(Arc::as_ptr(&self.share))
    }

    /// Moves the state generation the draw templates are keyed with: this context's, and the share group's when other
    /// contexts share its objects (their templates read the same buffers and textures).
    pub(crate) fn move_template_gen(&mut self) {
        self.draw.state_gen = self.draw.state_gen.wrapping_add(1);
        if self.share.has_shared_contexts() {
            self.share.bump_template_gen();
        }
    }

    /// Turns on draw templates (prepared draws replayed by later draws with the same bindings): for a context whose every
    /// command comes through [`Context::begin_gl_command_full`] with its classification (the GL API dispatcher). A
    /// context that is also called directly must not have them: a direct state change moves nothing they are keyed with.
    pub fn enable_draw_templates(&mut self) {
        self.draw.templates_enabled = std::env::var_os("TWILIGHT_DRAW_TEMPLATES").is_none_or(|v| v != "0");
    }

    /// Called after the embedder presented the default framebuffer or flushed the context outside a GL command
    /// (`swap_buffers`, `flush`): what changed is the default framebuffer's buffers.
    pub fn after_present(&mut self) {
        self.draw.key_dirty = true;
        self.share.bump_fb_epoch();
        self.draw.default_fb_epoch = self.draw.default_fb_epoch.wrapping_add(1);
    }

    /// Called after the embedder ran code on the context outside a GL command (window-system calls: EGL images,
    /// surfaces): drops what the command scopes cache (framebuffer statuses).
    pub fn after_external_call(&mut self) {
        self.draw.key_dirty = true;
        self.share.bump_fb_epoch();
        crate::planlog::internal_move("embedder call");
        self.move_template_gen();
    }

    /// `GL_OUT_OF_MEMORY` when GPU allocations failed since the last look (the adapter's `out_of_memory_count` grew): a buffer or
    /// texture WebGPU could not make is an invalid object, and the work that uses it does not happen. Allocations of
    /// `gpu::LARGE_ALLOCATION` bytes or more are covered as soon as they were made, smaller ones once the device reported them.
    /// The count is taken as reported (each failure is reported once, by the context that looks first after it).
    pub(crate) fn device_out_of_memory(&mut self, cmd: &str) -> Option<GlError> {
        let n = self.adapter.out_of_memory_count();
        self.out_of_memory_from(n, cmd)
    }

    /// [`Context::device_out_of_memory`] from the failures the adapter already knows, without waiting for anything (an adapter
    /// whose device is in another process answers from what that process published: no round trip after a large creation).
    /// Exact after a completed future (readback, fence) submitted after the creations: the GPU process publishes a request's
    /// outcome before it handles the next one.
    pub(crate) fn device_out_of_memory_published(&mut self, cmd: &str) -> Option<GlError> {
        let n = self.adapter.out_of_memory_count_async();
        self.out_of_memory_from(n, cmd)
    }

    /// Records [`Context::device_out_of_memory`] as the context's error (a sync point: `glGetError`, `glFinish`, fence waits, query
    /// results).
    pub(crate) fn out_of_memory_sync_point(&mut self, cmd: &str) {
        if let Some(e) = self.device_out_of_memory(cmd) {
            self.error(e);
        }
    }

    fn out_of_memory_from(&mut self, n: u64, cmd: &str) -> Option<GlError> {
        if n <= self.oom_seen {
            return None;
        }
        let failed = n - self.oom_seen;
        self.oom_seen = n;
        Some(GlError::out_of_memory(format!("{cmd}: {failed} GPU allocation(s) failed: out of GPU memory")))
    }

    /// Ends the API command scope, also called by the dispatcher after a caught panic.
    pub fn end_gl_command(&mut self) {
        // An allocation (glBufferData, glTexStorage*, glRenderbufferStorage*, page commitment, the engine's own stores) that the
        // GPU could not make is reported (GL 4.6 2.3.1: after GL_OUT_OF_MEMORY the GL state is undefined) instead of going on
        // silently with an invalid object. Here only as far as the adapter already knows (no wait for the GPU process after a
        // large creation: 2.3.1 lets OUT_OF_MEMORY be generated at any time, "may be generated"); the failures it does not know
        // yet are waited for at the next point where the application could observe the outcome: glGetError, readbacks
        // (`wait_readback`, deferred reads, coherent copy-backs, glRenderMode), glFinish, fence waits and query results (see
        // `out_of_memory_sync_point`), so GL_NO_ERROR is never returned for a failed allocation and no stale data is seen first.
        if let Some(e) = self.device_out_of_memory_published("GL command") {
            self.error(e);
        }
        self.share.end_command();
        self.draw.single_plan_allowed = false;
        if !self.draw.fb_status_safe {
            self.share.bump_fb_epoch();
        }
        self.draw.fb_status_safe = false;
    }

    /// Sets the error flag and logs a debug message.
    pub fn error(&mut self, e: GlError) {
        #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
        {
            // TWILIGHT_LOG_ERRORS=1: print every recorded error (a debugging aid for native test runs).
            static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *LOG.get_or_init(|| std::env::var_os("TWILIGHT_LOG_ERRORS").is_some()) {
                eprintln!("Twilight: GL error 0x{:X}: {}", e.code, e.message);
            }
        }
        self.errors.set(e.code, self.attribs.profile == Profile::Es);
        self.debug.push_error(e.code, &e.message);
        {
            use crate::enums::{GL_DEBUG_SEVERITY_HIGH, GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_ERROR};
            self.debug_message(GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_ERROR, e.code, GL_DEBUG_SEVERITY_HIGH, &e.message);
        }
        self.last_error = Some(e);
    }

    /// Takes the newest error recorded since the last call (it stays in the `glGetError` flags). The JS facade
    /// polls this after each command to implement `throwOnError`.
    pub fn take_last_error(&mut self) -> Option<GlError> {
        self.last_error.take()
    }

    /// Snapshots the error flags, the debug log and the pending `throwOnError` error. A command that turns out to
    /// have to wait (try-sync mode, see `gpu::try_sync`) is undone with [`Context::rollback`] and re-run, so it
    /// must not have changed anything else before its first wait.
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint { errors: self.errors.clone(), debug: self.debug.clone(), khr_log: self.dbg.log_snapshot(), last_error: self.last_error.clone() }
    }

    /// Restores the state saved by [`Context::checkpoint`]: errors recorded since are forgotten.
    pub fn rollback(&mut self, cp: Checkpoint) {
        self.errors = cp.errors;
        self.debug = cp.debug;
        self.dbg.restore_log(cp.khr_log);
        self.last_error = cp.last_error;
    }

    /// A command the engine does not implement: `GL_INVALID_OPERATION`.
    pub fn unimplemented(&mut self, command: &'static str) {
        self.error(GlError::invalid_operation(format!("{command} is not implemented")));
    }

    /// A panic inside a command: `GL_OUT_OF_MEMORY`.
    pub fn panicked(&mut self, command: &'static str, msg: &str) {
        self.error(GlError::out_of_memory(format!("{command} panicked: {msg}")));
    }

    /// `glGetError`: returns and clears the oldest error flag.
    pub fn get_error(&mut self) -> GLenum {
        // (An allocation failure the end of its command did not know yet: see `end_gl_command`.)
        self.out_of_memory_sync_point("glGetError");
        self.errors.pop()
    }

    /// Takes the debug messages logged so far, oldest first.
    pub fn take_debug_messages(&mut self) -> Vec<DebugMessage> {
        self.debug.take()
    }

    // -- flush and finish

    /// Submits when the stream asked for it (arena full, many passes: the stream never submits by itself, so
    /// that every submission goes through [`Context::submit`] and its persistent-mapping hooks). Called after
    /// each command by [`Context::record`]; loops that record many passes inside one command may call it too.
    pub fn submit_if_wanted(&mut self) {
        if self.stream.flush_wanted() {
            self.submit();
        }
    }

    /// `glFlush`: submits the recorded work.
    pub fn flush(&mut self) {
        self.submit();
    }

    /// `glFinish`: submits and waits until the GPU is done.
    ///
    /// In try-sync mode (the browser facade's first attempt) it does not wait: the completion is deferred like a
    /// readback ([`Context::finish_deferred`]), so the call returns at once and later GL calls may run meanwhile.
    pub fn finish(&mut self) -> GlResult<()> {
        if gpu::try_sync_active() {
            self.finish_deferred();
            return Ok(());
        }
        self.submit();
        let adapter = self.adapter.clone();
        let f = adapter.on_submitted_work_done();
        let r = crate::waitlog::timed(1, || adapter.wait(f, u64::MAX));
        adapter.release_future(f);
        crate::buffers::wait_copy_backs(self);
        match r {
            WaitResult::Completed => {
                self.wait_occlusion_reads();
                // (The work is done: the waits for allocation outcomes cost nothing more. See `end_gl_command`.)
                self.out_of_memory_sync_point("glFinish");
                Ok(())
            }
            WaitResult::Lost => Err(GlError::context_lost("glFinish: the device was lost")),
            // A host that cannot block (browser without JSPI): glFinish returns no data, so a flush is all it can
            // and needs to do; reporting an error would break applications that call it every frame.
            WaitResult::WouldBlock => Ok(()),
            WaitResult::TimedOut => Err(GlError::invalid_operation("glFinish: timed out")),
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        crate::framebuffers::on_context_drop(self);
        crate::textures::on_context_drop(self);
        crate::buffers::on_context_drop(self);
        crate::programs::on_context_drop(self);
        crate::xfb::on_context_drop(self);
        crate::queries::on_context_drop(self);
        crate::draw::on_context_drop(self);
        self.drop_deferred();
        self.submit();
        self.passes.release(self.adapter.as_ref());
        self.framebuffers.default.release(self.adapter.as_ref());
    }
}

/// A context over a [`gpu::testing::NullAdapter`] with the default attributes (64x64, core 4.6).
#[cfg(test)]
pub(crate) fn test_context() -> (Context, Arc<gpu::testing::NullAdapter>) {
    test_context_with(|_| {})
}

/// Like [`test_context`] with the attributes adjusted by `f`.
#[cfg(test)]
pub(crate) fn test_context_with(f: impl FnOnce(&mut ContextAttribs)) -> (Context, Arc<gpu::testing::NullAdapter>) {
    let adapter = Arc::new(gpu::testing::NullAdapter::default());
    let mut attribs = ContextAttribs::default();
    f(&mut attribs);
    let mut ctx = Context::new(adapter.clone(), &attribs, None);
    // The default framebuffer's initial clear is not part of what the tests look at (those of `default.rs` use
    // `Context::new` directly).
    ctx.submit();
    adapter.clear_submitted();
    (ctx, adapter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::*;

    #[test]
    fn error_flags_and_debug_messages() {
        let (mut c, _) = test_context();
        assert_eq!(c.get_error(), GL_NO_ERROR);
        c.record(Ok(()));
        c.record(Err(GlError::invalid_value("bad value")));
        c.error(GlError::invalid_enum("bad enum"));
        c.error(GlError::invalid_value("again"));
        c.unimplemented("glFoo");
        // Desktop GL keeps the first error until glGetError.
        assert_eq!(c.get_error(), GL_INVALID_VALUE);
        assert_eq!(c.get_error(), GL_NO_ERROR);
        c.panicked("glBar", "boom");
        assert_eq!(c.get_error(), GL_OUT_OF_MEMORY);
        let m = c.take_debug_messages();
        assert_eq!(m.len(), 5);
        assert_eq!(m[0].text, "bad value");
        assert_eq!((m[0].source, m[0].ty, m[0].severity), (GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_ERROR, GL_DEBUG_SEVERITY_HIGH));
        assert_eq!(m[3].text, "glFoo is not implemented");
        assert!(m[4].text.contains("boom"));
        assert!(c.take_debug_messages().is_empty());
    }

    #[test]
    fn last_error_is_taken_once() {
        let (mut c, _) = test_context();
        assert!(c.take_last_error().is_none());
        c.error(GlError::invalid_value("a"));
        c.error(GlError::invalid_enum("b"));
        let e = c.take_last_error().unwrap();
        assert_eq!((e.code, &*e.message), (GL_INVALID_ENUM, "b"));
        assert!(c.take_last_error().is_none());
        // The flags are untouched.
        assert_eq!(c.get_error(), GL_INVALID_VALUE);
    }

    #[test]
    fn rollback_forgets_errors_since_the_checkpoint() {
        let (mut c, _) = test_context();
        c.error(GlError::invalid_value("before"));
        let cp = c.checkpoint();
        c.error(GlError::invalid_enum("during"));
        c.rollback(cp);
        assert_eq!(c.take_last_error().unwrap().message, "before");
        assert_eq!(c.get_error(), GL_INVALID_VALUE);
        assert_eq!(c.get_error(), GL_NO_ERROR);
        assert_eq!(c.take_debug_messages().len(), 1);
    }

    #[test]
    fn flush_finish_and_share() {
        let (mut c, a) = test_context();
        c.clear(GL_COLOR_BUFFER_BIT).unwrap();
        c.flush();
        assert_eq!(a.submitted().len(), 1);
        c.clear(GL_COLOR_BUFFER_BIT).unwrap();
        c.finish().unwrap();
        assert_eq!(a.submitted().len(), 2);
        let d = Context::new(a.clone(), &ContextAttribs::default(), Some(c.share_group().clone()));
        assert!(Arc::ptr_eq(c.share_group(), d.share_group()));
        let e = Context::new(a, &ContextAttribs::default(), None);
        assert!(!Arc::ptr_eq(c.share_group(), e.share_group()));
    }

    #[test]
    fn resize_recreates_the_framebuffer() {
        let (mut c, _) = test_context();
        let old = c.default_color_texture();
        c.resize(32, 16);
        assert_ne!(c.default_color_texture(), old);
        assert_eq!((c.framebuffers.default.width, c.framebuffers.default.height), (32, 16));
        assert_eq!((c.attribs().width, c.attribs().height), (32, 16));
    }

    fn max_texture_size(c: &mut Context) -> i64 {
        match c.get(GL_MAX_TEXTURE_SIZE).unwrap().as_slice() {
            [crate::Value::Int(i)] => *i,
            other => panic!("unexpected {other:?}"),
        }
    }

    fn tex_image_2d(c: &mut Context, size: i32) -> GlResult<()> {
        use crate::textures::PixelSrc;
        c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, size, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)
    }

    #[test]
    fn limits_override_lowers_gl_limits_and_validation() {
        let idx = gpu::Limits::index_of("maxTextureDimension2D").unwrap();
        let (mut c, _) = test_context_with(|a| a.limits_override = vec![(idx, 1024)]);
        assert_eq!(c.limits().max_texture_dimension_2d, 1024);
        assert_eq!(max_texture_size(&mut c), 1024);
        let tex = c.gen_textures(1).unwrap();
        c.bind_texture(GL_TEXTURE_2D, tex[0]).unwrap();
        tex_image_2d(&mut c, 1024).unwrap();
        assert_eq!(tex_image_2d(&mut c, 1025).unwrap_err().code, GL_INVALID_VALUE);
    }

    #[test]
    fn limits_override_never_raises() {
        let idx = gpu::Limits::index_of("maxTextureDimension2D").unwrap();
        let (mut c, adapter) = test_context_with(|a| a.limits_override = vec![(idx, 1 << 30)]);
        assert_eq!(c.limits(), gpu::GraphicsAdapter::limits(adapter.as_ref()));
        assert_eq!(max_texture_size(&mut c), 8192);
    }
}

/// See [`Context::share_ref`]. Not `Clone`, not `Send`: it stays in the method that made it.
pub(crate) struct ShareRef(*const ShareGroup);

impl std::ops::Deref for ShareRef {
    type Target = ShareGroup;
    fn deref(&self) -> &ShareGroup {
        // SAFETY: the context that made the handle holds the group (`Arc`) for longer than the handle lives (see
        // `Context::share_ref`).
        unsafe { &*self.0 }
    }
}
