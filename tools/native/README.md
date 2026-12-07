# Native OpenGL programs (and Piglit) on twilight

A drop-in `libEGL.so.1` / `libGL.so.1` / `libOpenGL.so.0` / `libGLESv2.so.2` that runs unmodified
native OpenGL programs on twilight's `GL46` (WebGPU through Dawn, in Node), so that suites written
for real drivers (Piglit, demos, applications) measure twilight's core and compatibility profile
behaviour.

## Architecture

```
native program (Piglit test, demo, ...)
  └─ waffle / direct EGL ──► libEGL.so.1 ─┐   all names are symlinks to one library,
     GL entry points    ──► libGL.so.1  ─┤   build/libtwilight-native.so
                            libOpenGL.so.0┘
       src/egl.cpp     EGL 1.5: one display (default, EGL_PLATFORM_SURFACELESS_MESA,
                       EGL_PLATFORM_DEVICE_EXT, X11, Wayland), 88 configs (RGBA8 / RGB8 / RGB565 / RGBA4 / RGB5_A1 / RGB10_A2 / RGBA16F), pbuffer, window
                       and surfaceless contexts, EGL_KHR_create_context (versions, profiles, flags)
       src/glx.cpp     GLX 1.4 (client side): FBConfigs, contexts, sharing, windows / pixmaps /
                       pbuffers, swaps, GLX extensions (see "Window systems")
       src/present.cpp presentation into X11 windows / pixmaps (MIT-SHM) and Wayland surfaces
       src/bridge.cpp  GL RPC client (wire format and marshalling of tools/glcts)
       gen/glstubs.inc every gl.xml command (3299 exported entry points: all GL versions,
                       compatibility profile, all extensions); extension aliases with a
                       compatible signature are forwarded to the core command
            │  Unix socket: one connection per context ($TWILIGHT_NATIVE_SOCKET, or a server
            │  leased from a pool with flock: $TWILIGHT_NATIVE_POOL), or - without either -
            │  function calls into the in-process engine (src/inproc.cpp: Node embedded)
            ▼
server.mjs (Node): one Dawn device, one GL46 per EGL context (requested size, config,
       API, version, profile and context flags passed in the GL46 options); executes calls
       in order, awaits async readbacks; per-context statistics (JSON lines)
pool.mjs: N servers (restarted after crashes and every --max-clients contexts)
glvnd/libGLX_twilight.so.0, libEGL_twilight.so.0: the same front ends as a libglvnd vendor
```

* **Unimplemented commands never crash.** When a context is created the server sends a bitmap of the
  commands `GL46` implements. Any other command (e.g. `glBegin`, `glVertexPointer`,
  `glMatrixMode`, NV/AMD extensions) only sends `__unimpl`: the server raises
  `GL_INVALID_OPERATION` and counts the call; outputs are left untouched and the return value is 0.
  Commands whose pointer arguments cannot be sized from gl.xml (mostly vendor extension commands,
  see `gen.mjs` with `VERBOSE=1`) are reported the same way as "unmarshalable". `glBitmap` and
  `glPolygonStipple` are sized as GL_BITMAP images with the unpack state (or take a pixel unpack
  buffer offset). `glSelectBuffer` / `glFeedbackBuffer` keep the client pointer in the shim; the
  server returns the values with `glRenderMode`, which writes them there. EGL has no accumulation
  buffer configs (waffle refuses them), so `glAccum` is only covered by the unit tests.
* **Profiles.** `EGL_CONTEXT_OPENGL_PROFILE_MASK` (and versions < 3.2, or non-forward-compatible
  3.0/3.1) select core or compatibility. The server passes `profile: 'core' | 'compatibility' | 'es'`,
  `version`, `api` and `contextFlags` in the `GL46` options (`profile: 'compatibility'` enables the compatibility profile commands) and, for
  compatibility contexts, `defaultVertexArray: true` (VAO 0 is usable). `GL_VERSION` and
  `GL_CONTEXT_PROFILE_MASK` are whatever GL46 reports (currently "4.6.0 Core Profile" in both).
* **Default framebuffer** = the EGL pbuffer bound as draw surface: created with its size and the
  config's alpha/depth/stencil/samples (configs: RGBA8 or RGB8, depth/stencil none, D24, D24S8,
  0 or 4 samples); it is resized (`GL46.resize`, contents lost) when a context is bound to a surface of
  another size. Surfaceless binding keeps the previous default framebuffer. `eglSwapBuffers` =
  `GL46.swapBuffers()` (pbuffers keep their contents).
* **Buffer mappings** live in the client: writes reach the server at unmap / flush, and for persistent
  mappings before every command (changed bytes only). GPU results reach persistent mappings at
  `glFinish` / `glClientWaitSync` / `glGetSynciv` (when the buffer changed since the last pull), and
  persistent *coherent read-only* mappings are a memfd shared with the server (opened through
  `/proc/<pid>/fd`), which writes the bytes the GPU changed into it as soon as the submitted work completes:
  an application polling such a mapping sees GPU writes without any GL call. `glFlush` sends the queued
  commands to the server at once.
* **Statistics.** With `--stats file` the server appends one JSON line per context: process id and
  command line, API/version/profile/flags, config, number of calls and swaps, unimplemented and
  unmarshalable commands with call counts, JS exceptions, the 20 most frequent GL errors raised by
  twilight, WebGPU validation errors, notes (e.g. "shared context requested").
  `summarize.mjs` joins them with Piglit's results by process id.
* **GPU memory isolation.** `GL46` has no destructor and its device listener keeps every instance (and
  its GPU objects) alive, so each context gets a proxy of the device that records the textures,
  buffers, query sets and listeners it creates; they are destroyed / removed when the client
  disconnects. The proxy also enforces a per-context budget (`TWILIGHT_NATIVE_GPU_BUDGET_MB`, default
  2048) on live GPU memory plus memory destroyed or uploaded since the last queue submit (Dawn only
  frees it after a submit completes): over budget, `createTexture` / `createBuffer` / `writeTexture` /
  `writeBuffer` throw (the GL call is abandoned, the context's statistics note it). Without this,
  one test (Piglit's `streaming-texture-leak`, which never gets a draw through) exhausts the 16 GB
  GPU and Dawn devices of *other* servers fail all later allocations. A server that sees
  `VK_ERROR_OUT_OF_DEVICE_MEMORY` anyway exits once idle and is restarted.

## Window systems: GLX, EGL windows, presentation

`src/glx.cpp` is a client-side GLX 1.4 (like Mesa's Xlib driver: the X server's GLX extension is not used) and
`src/egl.cpp` adds EGL window surfaces on the X11 and Wayland platforms (and X11 pixmap surfaces, presented when
flushed like GLX pixmaps; EGL share contexts share objects as GLX ones do); `src/present.cpp` presents to both.
`test/eglx11.c` checks EGL windows (swaps, resizing) and pixmaps with XGetImage.

* **Drawables are shared.** GLX windows / X windows / GLX pixmaps / pbuffers and EGL window surfaces are
  *drawables* of the client process on the server (`__bindSurface`: `GL46.createSurface` / `bindSurface`): every
  context made current to one draws to the same buffers, and a drawable keeps its contents when contexts switch
  drawables (glXMakeContextCurrent with a separate read drawable is supported). They are destroyed with the
  process's last context or when no context is bound to them after the client destroyed them. EGL pbuffers are
  drawables too (several contexts render to one pbuffer; separate front and back buffers, swaps copy back to front); surfaceless contexts keep the per-context
  default framebuffer. EGL drawables take their surface's config (color format, depth / stencil, samples) and
  colorspace (EGL_GL_COLORSPACE_SRGB: sRGB color buffers).
* **Presentation** reads the front buffer back after `glXSwapBuffers` / `eglSwapBuffers` (`__readSurface`: the GPU
  converts it to top-down BGRA, one `mapAsync`) and draws it into the window: `XShmPutImage` (MIT-SHM, SysV
  segment per window) or `XPutImage` (remote displays), or a `wl_shm` buffer attached to the `wl_surface`
  (private event queue, two/three buffers, frame callbacks for swap intervals). There is no Dawn surface: the
  Node `webgpu` package exposes no surface API (`wgpuInstanceCreateSurface` is inside `dawn.node`, not exported;
  JS has no `GPUCanvasContext`). Single-buffered windows and GLX pixmaps are presented at `glFlush` / `glFinish`
  / `glXWaitGL` / release; GLX pixmaps start with the X pixmap's contents (and `glXWaitX` reloads them).
  Cost: a 30x30 window swaps at ~1900/s in-process; glxgears runs at the 60 Hz pace.
* **Swaps** copy back to front (`GLX_SWAP_COPY_OML`, back buffer preserved, `GLX_BACK_BUFFER_AGE_EXT` 1);
  the `GLX_SWAP_EXCHANGE_OML` configs exchange the buffers. Windows are resized when a swap / make current
  finds a new size (XGetGeometry, `wl_egl_window` size). Swap intervals (`GLX_EXT/MESA/SGI_swap_control`,
  `eglSwapInterval`, default 1; `vblank_mode=0` or `TWILIGHT_SWAP_INTERVAL=n` override) pace swaps on a virtual
  60 Hz refresh (X11) or the compositor's frame callbacks (Wayland); `GLX_OML_sync_control` /
  `GLX_SGI_video_sync` count that refresh (UST of each refresh start, drift-free absolute deadlines).
* **GLX contexts** (`glXCreateContext`, `glXCreateNewContext`: 4.6 compatibility, `MESA_GL_VERSION_OVERRIDE`;
  `glXCreateContextAttribsARB`: versions, core / compatibility / ES profiles, debug / forward-compatible / robust
  flags, reset strategy, no-error, release behaviour, `GLX_EXT_no_config_context`) connect when created;
  share lists share objects (`GL46` share groups: buffers, textures, samplers, renderbuffers, shaders / programs,
  syncs, display lists, ARB / ATI programs; one server process per client process holds them). Errors are X
  protocol errors with the codes of the server's GLX extension (or private codes without one), delivered to the
  application's error handler as the X server would (BadMatch, BadValue, GLXBadContext, GLXBadProfileARB, ...).
* **FBConfigs / visuals**: RGB(A)8 x depth/stencil none / D24 / D24S8 x 0 / 4 samples x single / double buffered x
  no / 16-bit accumulation buffer (+ exchange-swap variants), each attached to a 24-bit TrueColor visual of the
  screen (distinct visuals when the server has enough, e.g. Xvfb with its GLX visuals; `glXChooseVisual` returns
  the chosen config's visual and remembers the pairing).
* **Extensions**: GLX_ARB_create_context(_profile, _robustness, _no_error), ARB_context_flush_control,
  ARB_get_proc_address, ARB_multisample, ARB/EXT_framebuffer_sRGB, EXT_create_context_es(2)_profile,
  EXT_no_config_context, EXT_import_context (indirect contexts are published on the root window and can be imported
  by other clients), EXT_swap_control(_tear), EXT_buffer_age, EXT_texture_from_pixmap (2D / rectangle, RGB / RGBA,
  Y inverted), EXT_visual_info / rating, INTEL_swap_event, MESA_copy_sub_buffer, MESA_query_renderer,
  MESA_swap_control, OML_swap_method, OML_sync_control, SGI_make_current_read, SGI_swap_control, SGI_video_sync,
  SGIX_fbconfig, SGIX_pbuffer; `glXUseXFont` (glBitmap display lists from the X font). EGL: EGL_KHR/EXT_platform_x11
  and _wayland.
* **Threads**: contexts are current to one thread at a time; GLX calls are serialized; `XInitThreads`
  programs work (16-thread Piglit tests pass). A forked child does not use its parent's contexts.

## In-process mode

By default (no `TWILIGHT_NATIVE_SOCKET` / `TWILIGHT_NATIVE_POOL`; or `TWILIGHT_NATIVE_MODE=inproc|server`) the shim
loads `libtwilight-inproc.so` (next to it, or `$TWILIGHT_NATIVE_INPROC_LIB`), which embeds Node (`libnode`, the
`node` package's shared library: `/usr/include/node`, `libnode.so.127`) and imports `server.mjs` in the program
(`inproc-boot.cjs`; repository: `$TWILIGHT_ROOT`, default the tree the shim was built from). The wire format is
unchanged: the shim hands its encoded commands to the server's connection handler with a function call
(`node::MakeCallback`, which also runs the promise jobs), replies come back through a native function, and while a
reply is awaited (GPU readbacks) the shim runs the event loop. A helper thread runs the loop while the program does
not call GL (persistent coherent mappings, Dawn callbacks). Node runs on the threads calling GL (an engine lock and
`v8::Locker` serialize contexts current on different threads). Why not a dedicated JS thread: a reply would still
cost two thread switches; on the calling thread a round trip is a function call. libnode's symbols are made global
for native addons (`dawn.node` resolves the Node-API globally).

Drivers using EGL themselves: NVIDIA's Vulkan ICD bootstraps through `libEGL.so.1`, which in a program linked
against this shim *is* the shim; EGL calls made while the engine runs on that thread go to the system's
`libEGL.so.1` (`TWILIGHT_SYSTEM_LIBEGL`). The first context of a process starts Node and the device (~250 ms).

Measured with `test/callbench.c` (EGL surfaceless core context, RTX 4060 Ti, build server pinned to 12 CPUs):

| per call | server mode (socket) | in-process |
| --- | --- | --- |
| queued command (`glUniform1f`) | 0.49 - 0.72 us | 0.46 us |
| round trip (`glGetIntegerv`) | 15.6 - 18.3 us | 4.3 - 5.7 us |
| 1-point `glDrawArrays` | 14 - 26 us | 27 - 34 us |

Round trips are 3-4x cheaper in-process; queued commands cost the same (the JS work dominates); draws are cheaper
in server mode, where the client and the server work in parallel (in-process the program's thread does both).

## libglvnd vendor library

`build.sh` also builds `<out>/glvnd/libGLX_twilight.so.0` and `libEGL_twilight.so.0` (one library,
`src/glvnd.cpp`: `__glx_Main` / `__egl_Main`) and the EGL vendor file `50_twilight.json`, so the system's libglvnd
(`libGL.so.1`, `libGLX.so.0`, `libEGL.so.1`, `libOpenGL.so.0`) dispatches to twilight next to Mesa / NVIDIA:

```sh
LD_LIBRARY_PATH=<out>/glvnd __GLX_VENDOR_LIBRARY_NAME=twilight glxgears
__EGL_VENDOR_LIBRARY_FILENAMES=<out>/glvnd/50_twilight.json[:<other vendors>] LD_LIBRARY_PATH=<out>/glvnd ./egl-program
```

(Or install the JSON in `/usr/share/glvnd/egl_vendor.d` and the libraries in the library path.) GLX extension
functions (`glXCreateContextAttribsARB`, ...) and EGL extension functions are dispatched to this vendor. With the
in-process engine the EGL vendor starts it at `eglInitialize`, before libglvnd is inside a make-current, and
answers the EGL calls the Vulkan driver makes inside the engine without forwarding them (libEGL dispatches them
to every vendor).

## GPU environment of unmodified programs (Rust library)

The Rust library (`rust/crates/gpu-dawn/src/env.rs`, run in its GPU process `twilight-gpu` or, without one, in the
program) prepares what the build server's `nvenv.sh` sets by
hand, before Dawn creates its instance (all skipped with `TWILIGHT_NO_GPU_ENV=1`): when `VK_DRIVER_FILES` /
`VK_ICD_FILENAMES` are unset and no standard ICD directory holds an NVIDIA ICD, the NVIDIA ICD files of
`$TWILIGHT_ICD_DIR`, `$TWILIGHT_CTS_DIR/icd` or `~/twilight-cts/icd` become `VK_DRIVER_FILES`; the NVIDIA driver
libraries (no RUNPATH, `LD_LIBRARY_PATH` cannot change after start) are `dlopen`ed from their directory first
(dependencies and the `libnvidia-*` libraries the driver loads by name); the glvnd EGL vendor file `egl/10_nvidia.json`
next to the ICD directory (or `$TWILIGHT_EGL_VENDOR_DIR`) is selected through `__EGL_VENDOR_LIBRARY_FILENAMES` during the
bring-up only. The driver's own EGL calls inside the engine reach the system libEGL through `realEGL`
(`bridge_rust.cpp`, `TWILIGHT_SYSTEM_LIBEGL`). Selected as a glvnd vendor (`__EGL_VENDOR_LIBRARY_FILENAMES` set by the user),
the user's list must include the NVIDIA vendor file.

## Build

Needs a C++17 compiler and Node (no GL/EGL headers). Optional: Xlib / MIT-SHM / Xlib-XCB headers for GLX
(`libx11-dev libxext-dev libx11-xcb-dev`), `libwayland-dev` for EGL on Wayland, `libnode-dev` for the in-process
engine, `libglvnd-dev` for the vendor libraries (`build.sh` reports what it leaves out):

```sh
tools/native/build.sh [out-dir]         # default tools/native/build
```

`build.sh` first generates `gen/glstubs.inc` and `gen/commands.json` (not committed: 2.6 MB) with
`gen.mjs` from gl.xml (`$GL_XML`, or downloaded to `gen/gl.xml` at the revision tools/glcts uses,
OpenGL-Registry 7d0cb181dace7461bc4f26650fec71efeacc18a5). The server reads `gen/commands.json`, so
it must run from a tree where the shim was built (or `node tools/native/gen.mjs gl.xml` was run).
The repository copy the server runs from needs `dist/` (`npm run build`) and `node_modules`.

## Run a program

```sh
. ~/twilight-cts/nvenv.sh                         # build server: RTX 4060 Ti (server only!)
node tools/native/server.mjs --socket /tmp/n.sock --stats /tmp/n.jsonl &
TWILIGHT_NATIVE_SOCKET=/tmp/n.sock LD_LIBRARY_PATH=tools/native/build ./program
```

Smoke test (`test/smoke.c`: EGL surfaceless + pbuffer, core 4.6 and compatibility 3.3 contexts,
clear + shader triangle checked with `glReadPixels`, `glBegin` must give `GL_INVALID_OPERATION`, persistent
mappings updated by GPU copies):

```sh
cc -o /tmp/smoke tools/native/test/smoke.c -Ltools/native/build -lEGL -lGL
TWILIGHT_NATIVE_SOCKET=/tmp/n.sock LD_LIBRARY_PATH=tools/native/build /tmp/smoke   # "smoke: ok"
```

Server environment: `TWILIGHT_NATIVE_TRACE=file` (every call, `TWILIGHT_NATIVE_TRACE_ERRORS=1` for
errors only), `TWILIGHT_NATIVE_DUMP=dir` (writes the default framebuffer as PPM at the first 3 swaps
and every 1000th up to 5000), `TWILIGHT_ADAPTER_INFO=1`, `TWILIGHT_NATIVE_MEMLOG=file` (one line per closed
connection: RSS, V8 heap / external / ArrayBuffer memory, live contexts and drawables; `TWILIGHT_NATIVE_MEMLOG_GC=1`
collects garbage first; works in-process too). Client environment:
`TWILIGHT_NATIVE_VERBOSE=1` (warnings), `TWILIGHT_NATIVE_STATS=1` (call / round-trip counts).
Keep `nvenv.sh`'s `LD_LIBRARY_PATH` away from the client and the shim's away from Node.

## Window system tests

```sh
Xvfb :13 -screen 0 1280x1024x24 -nolisten tcp &       # (build server: ~/hosttools/enter Xvfb ...)
cc -o glxsmoke tools/native/test/glxsmoke.c -Lbuild -lGL -lX11
DISPLAY=:13 LD_LIBRARY_PATH=build ./glxsmoke          # "glxsmoke: ok" (in-process; TWILIGHT_NATIVE_SOCKET=... for a server)
DISPLAY=:13 LD_LIBRARY_PATH=build glxgears -info; glxinfo -B
cc -DUSE_SDL -o sdlsample tools/native/test/wsample.c $(pkg-config --cflags --libs sdl2)     # and -DUSE_GLFW / glfw3
DISPLAY=:13 LD_LIBRARY_PATH=build ./sdlsample         # GLX; SDL_VIDEO_X11_FORCE_EGL=1: EGL on X11
weston --backend=headless --socket=w0 & WAYLAND_DISPLAY=w0 SDL_VIDEODRIVER=wayland LD_LIBRARY_PATH=build ./sdlsample
```

Piglit's `glx@` group: build Piglit with `-DPIGLIT_USE_X11=ON -DPIGLIT_BUILD_GLX_TESTS=ON` (the GLX test targets
are enough: `ninja $(ninja -t targets all | grep -oE '^bin/glx-[a-zA-Z0-9_-]+' | sort -u)`) and run

```sh
DISPLAY=:13 PIGLIT_BUILD=<piglit build> SHIM_LIB=build tools/native/piglit-glx.sh <results> [MODE=inproc]
```

(it starts an Xvfb when `DISPLAY` is unset, and a pool of 2 servers in server mode). Results on the build
server (Xvfb, RTX 4060 Ti): 111 pass / 0 fail / 12 skip of 123 in server mode; skips: `glx-copy-sub-buffer
samples=6/8/16/32` (no such configs), `glx-multithread-makecurrent-1..4` (GLX_MESA_multithread_makecurrent: a
context current in several threads at once), `glx-swap-event --event` / `--interval-0` (Piglit passes `-fbo`,
which the test rejects; both pass when run without it), `glx-egl-switch-context` (needs Piglit's EGL tests).
In-process mode: 109 pass, except `glx_ext_import_context@make current, single process` (fail: a forked child
cannot use the engine its parent started) and `glx_arb_create_context_no_error@no error` (warn: Piglit does not see
GL_KHR_no_error there although the context lists it; passes in server mode).

## Piglit

Build (build server, no root: tools from `~/hosttools`, see the global notes):

```sh
# packages unpacked into ~/hosttools/root: libwaffle-dev libwaffle-1-0 waffle-utils libegl-dev libgl-dev
#   libopengl-dev libgles-dev libglvnd-dev mesa-common-dev libpng-dev python3-mako python3-numpy spirv-tools
#   (+ libopenblas0-pthread, symlinks libblas.so.3 / liblapack.so.3 / libopenblas.so.0) ninja-build
curl -sSL https://gitlab.freedesktop.org/mesa/piglit/-/archive/main/piglit-main.tar.gz | tar xz -C ~/piglit
~/hosttools/enter cmake -S ~/piglit/piglit-main -B ~/piglit/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPIGLIT_USE_WAFFLE=ON -DPIGLIT_USE_GBM=OFF -DPIGLIT_USE_WAYLAND=OFF -DPIGLIT_USE_X11=OFF \
  -DPIGLIT_BUILD_GLX_TESTS=OFF -DPIGLIT_BUILD_EGL_TESTS=ON -DPIGLIT_BUILD_GL_TESTS=ON \
  -DPIGLIT_BUILD_GLES1_TESTS=OFF -DPIGLIT_BUILD_GLES2_TESTS=OFF -DPIGLIT_BUILD_GLES3_TESTS=OFF \
  -DPIGLIT_BUILD_CL_TESTS=OFF -DPIGLIT_BUILD_VK_TESTS=OFF -DPIGLIT_BUILD_DMA_BUF_TESTS=OFF
taskset -c 0,1,12-23 ~/hosttools/enter ninja -C ~/piglit/build -k 0   # the EGL tests need X11: 11 fail to link
```

Run (pool of 7 servers, 6 Piglit jobs; the script starts the pool, runs Piglit and summarizes):

```sh
tools/native/build.sh ~/native-shim/lib
SHIM_LIB=~/native-shim/lib tools/native/piglit-run.sh ~/piglit/results/full
# same filters as:  piglit run quick -p surfaceless_egl -j 6 --timeout 120
#   -x '^glx@' -x '^wgl@' -x '^spec@egl' -x '^spec@!opengl es' -x '^spec@glsl-es-' -x '^spec@oes_' -x '^spec@khr_gles'
# with PIGLIT_PLATFORM=surfaceless_egl PIGLIT_NO_WINDOW=1 TWILIGHT_NATIVE_POOL=<pool> LD_LIBRARY_PATH=<shim>
# extra arguments go to "piglit run" (e.g. -t '^spec@arb_texture_rg@'); summary: <results>/summary.txt
node tools/native/summarize.mjs --results <results> --stats <results>.stats   # re-summarize
```

To separate flaky from stable failures, rerun the failures with fewer jobs (`piglit run ... -j 4
--test-list failed.txt <results>-rerun`) and summarize both: `summarize.mjs --results <results>
--stats <results>.stats --rerun <results>-rerun --rerun-stats <results>-rerun.stats` lists the outcome
changes and reports the rerun's outcomes for those tests.

* `PIGLIT_NO_WINDOW=1` is required with `surfaceless_egl`: without it every test that does not use
  `-fbo` aborts in piglit's (empty) surfaceless event loop. Tests that require a displayed window
  (`read-front`, `drawbuffer-modes`, `masked-clear`, `gl30basic`, `swapbuffers-behavior`, `fbo-sys-blit`, ...)
  abort there anyway; `tools/native/piglit-sl-display.sh <shim-dir>/piglit-util` builds a copy of Piglit's
  `libpiglitutil_gl.so.0` whose surfaceless event loop runs them once, as the GBM platform does, and
  `piglit-run.sh` puts it on the tests' `LD_LIBRARY_PATH` (`PIGLIT_UTIL_LIB`). The default framebuffer is
  double-buffered (GL46 `doubleBuffered`): GL_FRONT / GL_BACK / GL_FRONT_AND_BACK select separate buffers and
  `eglSwapBuffers` copies the back buffer to the front.
* Piglit test bug fixed in our build: the same script builds `<shim-dir>/piglit-util/texelFetch`, which
  `piglit-run.sh` puts in place of the build's `bin/texelFetch`. The test draws one row of (height + 1)
  pixels per sample into its 900x600 window but checks that the rows fit using `miplevels` before
  `compute_miplevel_info()` sets it, so at 32 samples with the default texture height 32 the probes of samples
  >= 18 land outside the window (`arb_texture_multisample texelfetch@32-*`, 18 tests). The patch (a text
  substitution of `texelFetch.c`, recompiled and relinked from the build's other objects) checks with the sample
  count and lowers the texture height until every sample row fits (17 at 32 samples); other sample counts and
  samplers are unchanged.
* `wflinfo` (waffle-utils) must be on the PATH (inside `~/hosttools/enter`): Piglit's fast skip
  otherwise assumes GL/GLSL 0.0 and skips every shader_runner test. It runs through the shim too.
* `spirv-as` (spirv-tools) is needed by the `arb_gl_spirv` shader tests.
* Do not pass `-c` (all concurrent): it also runs the tests Piglit marks as not concurrent-safe
  (`max-texture-size`, ...) in parallel.
* Each test process leases one server for its lifetime (crashes release it); a server that dies fails only
  the test(s) connected to it and is restarted. A lost Dawn device (a GPU hang reset: `VK_ERROR_DEVICE_LOST`)
  does not end the server: the contexts created on it report `GL_UNKNOWN_CONTEXT_RESET` and skip their work
  until their clients disconnect, and new clients get a new device.
* `pool.mjs` kills a server whose resident memory exceeds `--rss-limit-mb` (5120; logged with the
  client's command line in `<pool>/kills.log` and `<stats>/kills.log`): twilight needs > 5 GB for
  shaders calling `inverse(dmat4)`. Idle servers above `--recycle-rss-mb` (1536) are restarted.

## Limitations

* EGL: one native display at a time per process for the X11 / Wayland platforms; pixmap surfaces on X11 only.
* Presentation copies every frame through the CPU (readback, then XShm / wl_shm); no zero-copy path (no Dawn
  surface API in Node, see above). No GLX pixmaps of depths other than the visual's (depth-32 pixmaps for
  texture_from_pixmap RGBA work).
* glXCopyContext does not copy state. GLX_EXT_import_context contexts imported by another process get a context
  of the same config without the state.
* GLFW on Wayland crashes in `glfwInit` under a headless weston (before any GL call); SDL2 on Wayland works.
* Client-side vertex arrays / client index arrays (compatibility profile) are marshalled per draw:
  in a compatibility context every draw command (`glDrawArrays*`, `glDrawElements*`,
  `glDrawRangeElements*`, `glMultiDraw*`, `glArrayElement`) is first sent as a *probe* (id bit 30,
  reply wanted). The server runs the command's vertex fetch planning without drawing
  (`GL46.clientMemoryProbe`) and replies with the client memory ranges (address, length) it reads
  and does not have yet; the shim sends them with `__clientData` and probes again (client indices
  first, then the vertices they reference) until nothing is missing, then sends the command.
  `GL46` reads the memory through the `readClientMemory` option; it is dropped after the next
  non-internal command. Cost: one round trip (two with client indices) per draw in compatibility
  contexts. Pointers stay native addresses (`glGetPointerv` returns them).
* GLES contexts (EGL_OPENGL_ES_API, 2.0 / 3.x) are plain GL46 contexts with `api: 'gles'` in the options.
* Context flags (debug, robust, no-error, forward-compatible) reach GL46 only as options.
* EGL sync objects are signaled at creation (after a `glFinish`).
* EGL images (EGL_KHR_image_base, EGL_KHR_gl_texture_2D_image / _cubemap_image / _renderbuffer_image, GL_OES_EGL_image in
  ES contexts): an image of a single-level 2D texture or a renderbuffer shares its storage; an image of a level of a
  mipmapped texture or of a cube map face is a copy made at eglCreateImage, which every sibling made from the image
  (glEGLImageTargetTexture2DOES / glEGLImageTargetRenderbufferStorageOES, in any context of the process) shares.
  Re-specifying a sibling orphans it. No pixmap / native buffer images.
* The per-context GPU memory budget (2 GiB by default) turns legitimate huge allocations into
  `GL_OUT_OF_MEMORY` (Piglit: `max-ssbo-size`, `texture-buffer-size-clamp`); raise it with
  `TWILIGHT_NATIVE_GPU_BUDGET_MB` when running such tests alone.
* Tests that need a displayed window (`requires_displayed_window`) abort in Piglit's surfaceless
  framework (`read-front`, `masked-clear`, ...).
* One thread per context at a time (EGL rules); different threads may use different contexts.

## On the Rust engine

The same front ends (`egl.cpp`, `glx.cpp`, `present.cpp`, `glvnd.cpp`) also build into the Rust desktop library
(`rust/crates/platform-desktop`): `src/bridge_rust.cpp` implements `bridge.h` over the C ABI of that library
(`include/twilight.h`: `twilight_ctx_create`, `twilight_surface_bind`, `twilight_swap`, ...), in process, with no server and
no Node. `build.rs` compiles the sources with `$CXX`; `rust/crates/platform-desktop/native/build-libs.sh [out]` builds
the library and the names programs load (`libEGL.so.1`, `libGL.so.1`, ... symlinks to `libtwilight.so`) and the glvnd
vendor library. Tests: `rust/crates/platform-desktop/tests-c/{egl,glx}.c`.
