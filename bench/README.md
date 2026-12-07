# twb: Twilight benchmarks

One runner (`./twb`) for every benchmark of Twilight, as a pair of runs of the same program: on the **native** driver
(the host GPU's Mesa/NVIDIA OpenGL or Vulkan) and on **Twilight** (OpenGL or Vulkan on Dawn on the same host Vulkan
driver). The number every table is about is the **overhead**: `native fps / Twilight fps` (1.0 = parity; the goal is
below 2.0). Lower is better; a result is only a result when its picture was checked.

    ./twb list                                  # every benchmark: suite/name, apis, status of its install
    ./twb fetch games/supertuxkart              # download + verify + unpack a game (into $TWB_GAMES)
    ./twb run games/supertuxkart --api gl       # native, then Twilight, then the table
    ./twb run games --api gl,vk -t native,twilight -c full,fast,unsafe
    ./twb run games/redeclipse -a gl --env TWILIGHT_PIPELINE_LOG=1   # extra environment for the Twilight side (repeatable)
    ./twb run games --prime never               # no untimed first run that fills Dawn's pipeline cache (default: auto, once)
    ./twb run micro -f 'gfx_*' ; ./twb compare results/<run>
    ./twb profile games/supertuxkart -a gl      # where Twilight's CPU time goes (sampling profiler, no perf needed)
    ./twb cts try 'dEQP-VK.api.smoke.*'         # Vulkan CTS on the build server (try / sweep / status / fails)
    ./twb piglit run <name>                     # OpenGL piglit on the build server (run / status / compare)

## Layout

    bench/
      twb                     the command (python3, standard library; Pillow only for picture checks)
      twblib/                 targets (env of native / Twilight), run loop, result schema, report
      probe/                  libtwprobe.so (LD_PRELOAD: SDL_GL_SwapWindow / glXSwapBuffers / eglSwapBuffers) and the Vulkan
                              layer VK_LAYER_TWB_probe (vkQueuePresentKHR): frame times, a picture, the end of the run
      games/<id>/             one directory per game, see below
      micro/                  micro benchmarks: small real-world demos of GPU features, one manifest per group
      results/<run>/          raw output of runs (JSONL, frame-time files, pictures, logs); summary.md per run

The benchmarks (`./twb list` shows their installs):

| suite | what | API | bound |
|---|---|---|---|
| `games/supertuxkart` | SuperTuxKart 1.5, AI race on black_forest, max graphics | GL | GPU |
| `games/unvanquished` | Unvanquished 0.56.2, plat23, 16 bots, follow camera | GL | mixed |
| `games/redeclipse` | Red Eclipse 2.0, 16 bots, TV spectator camera | GL | CPU |
| `games/stuntrally3` | Stunt Rally 3.3 (Ogre-Next, OpenGL 4.5 core) | GL | GPU |
| `games/veloren` | Veloren weekly, singleplayer world seed 1, character at the spawn point (in the world, never the menu) | VK | GPU |
| `games/0ad` | 0 A.D. 0.28 skirmish with PetraBot AIs, fixed camera, very high settings, MSAA 4x | GL, VK | CPU |
| `games/freecad` | FreeCAD 1.1, the EngineBlock example, orbiting camera (GLX through `mod/glx2egl.c`) | GL | CPU |
| `games/glmark2` | 16 glmark2 scenes in one run; `scenes.py <result dir>` splits the fps per scene | GL | mixed |
| `games/vkquake`, `games/calib-gl` | vkQuake timedemo demo1; a spinning triangle fan (probe calibration) | VK; GL | - |
| `micro/gl`, `micro/vk` | 74 GL and 56 Vulkan micro benchmarks, one GPU feature each (`micro/micro.json`) | GL, VK | gpu / mixed / cpu |

## Targets, API, conformance

| axis | values | what `twb` sets |
|---|---|---|
| target | `native`, `twilight` | `native`: the host driver (`/usr/share/vulkan/icd.d/radeon_icd.json`, system Mesa EGL/GL). `twilight`: GL = `LD_LIBRARY_PATH=$TWILIGHT_GL_LIB` (libEGL.so.1 / libGL.so.1 / libGLX.so.0 -> libtwilight.so), Vulkan = `VK_DRIVER_FILES=$TWILIGHT_TARGET/twilight_icd.json` + `LD_LIBRARY_PATH=$DAWN_DIR/lib` + `TWILIGHT_VK_HOST_DRIVERS=<host icd>` |
| api | `gl`, `vk` | which API the game renders with (`launch.sh` receives it) |
| conformance | `full` (default), `fast`, `unsafe` | `TWILIGHT_CONFORMANCE` (Twilight only; native ignores it) |

Defaults on the workstation: `TWILIGHT_GL_LIB=/home/agent/gl-local/lib`, `TWILIGHT_TARGET=/home/agent/vk-local`,
`DAWN_DIR=/home/agent/browser-linux-alpine/build/scratch-dawn/install`. The GPU is the passed-through Radeon 780M, reached
as `sudo -n -u agent -g render env XDG_RUNTIME_DIR=/tmp ...` (the shell is not in the `render` group). Every run goes
through `flock /tmp/twb-gpu.lock` (timing runs corrupt each other when they overlap) and a memory cap
(`systemd-run --user --scope -p MemoryMax=6G`, the workstation has 8 GB).

## Where the runs happen

The game benchmarks run on the **build server** (RTX 4060 Ti, 24 cores, NVIDIA driver; it also builds Twilight, so the workstation's
8 GB are not shared with a release build). The micro benchmarks run on this workstation's iGPU with the same `twb run micro`.
Two scripts move the work; both use `SSH_ASKPASS` for the server's password and `~/.claude/BUILD-SERVER.md`'s pinning (cores
`0,1,12-23` only: the others mis-execute) and `builds.slice`:

    ./server-build.sh all                       # rsync crates/ vulkan/ test/ to ~/tw-bm, build the GL and Vulkan libraries there
    ./server-build.sh test -p gl-core draw::    # cargo test --release in that copy (the first line of output is the summary)
    ./server-build.sh fetch                     # copy the built libraries here (for the micro benchmarks)
    ./remote.sh sync                            # copy this directory and the game installs ($TWB_GAMES) to ~/twb-run/bench, ~/twb-games
    ./remote.sh env ; ./remote.sh libs          # write ~/twb-run/env.sh; point ~/twb-run/vk at the built Vulkan library
    ./remote.sh bg NAME run games -a gl,vk      # a detached `twb run` there; ./remote.sh log NAME ; ./remote.sh fetch (results back)
    ./remote.sh sh '<command>'                  # any command with the environment of env.sh

The builds use the Dawn copied to `~/dawn-twb/install` (the local build with the worker-pool patch of
`examples/raytracer/dawn-patches`), so the bindings and the loaded library agree; `server-build.sh` and the benchmarks hold
`/tmp/twb-gpu.lock` there as they do here. Knobs that make the same `twb` run on either machine (`twblib/config.py`):

| variable | meaning |
|---|---|
| `TWB_GPU_WRAP=none` | no `sudo -g render` wrapper (the server user is in the `render` group) |
| `TWB_TASKSET=0,1,12-23` | run the games under `taskset -c` |
| `TWB_EXTRA_LD=<dirs>` | appended to every run's `LD_LIBRARY_PATH` (the NVIDIA userspace, libraries the games expect and the server lacks: `~/twb-libs`) |
| `TWB_GAMES`, `TWB_RESULTS`, `TWB_PROBE`, `TWB_DISPLAY`, `TWB_MEM_CAP` | where the installs, results and probe are, the Xvfb, the memory cap |

## A game: `games/<id>/`

    game.json     metadata (below)
    fetch.sh      fetch.sh DEST          download (pinned URL + sha256), verify, unpack into DEST; idempotent
    prepare.sh    prepare.sh DEST USER [API]   install the harness mod and the config into the game / its user dir; idempotent
    launch.sh     launch.sh DEST USER API W H   exec the game: the scenario, no menus, vsync off, window W x H
    mod/          the benchmark harness mod (scripts, maps, configs, patches, demo files): the scenario lives here
    README.md     what the scenario is, how deterministic it is, the video path used, known problems

`game.json`:

    { "id": "supertuxkart", "title": "SuperTuxKart 1.4", "apis": ["gl"], "size": [1280, 720],
      "frames": { "warmup": 300, "measure": 2000 }, "timeout": 420, "shot": 1500,
      "bytes": 700000000, "license": "GPL" }

Optional keys: `env` / `env_gl` / `env_vk` (environment of the game; `{sdl}`, `{dest}`, `{user}` are replaced), `headless`, and labels for the
result line: `"tags": ["menu"]` (every api) and `"tags_vk": ["DI off"]` (one api) appear in the table as `games/veloren [menu]`.

`twb` runs, for each target: `fetch` if DEST is missing, `prepare.sh`, then `launch.sh` under the environment above plus

| variable | meaning |
|---|---|
| `TWB_TARGET`, `TWB_API`, `TWB_CONFORMANCE` | the axes |
| `TWB_OUT` | path prefix: the probe writes `$TWB_OUT.frames` (one u64 ns timestamp per presented frame), `$TWB_OUT.ppm` / `.png` (the picture at `shot`), `$TWB_OUT.json` (counts, cpu time) |
| `TWB_WARMUP`, `TWB_FRAMES`, `TWB_SHOT` | frames to skip, frames to measure, the frame to save (from `game.json`) |
| `TWB_EXIT=1` | the probe ends the process (`_exit(0)`) after the measured frames: the game needs no end-of-benchmark logic |
| `LD_PRELOAD=.../libtwprobe.so`, `VK_ADD_LAYER_PATH`, `VK_INSTANCE_LAYERS=VK_LAYER_TWB_probe` | the probe |
| `TWB_HEADLESS=1` | (Vulkan layer) turn the game's X11/Wayland surface into `VK_EXT_headless_surface`: the window exists for input, the images are not presented to a server that cannot show them (Xvfb has no DRI3). A driver without that extension (NVIDIA's) gets the layer's own window system instead: see below |
| `TWB_FAKE_WSI=1` | (Vulkan layer, with `TWB_HEADLESS=1`) use the layer's own window system on any driver (to test it where the headless extension exists) |
| `DISPLAY=:99` | the shared Xvfb (1280x720, GLX). Do not kill it |

The result line of a run (`results/<run>/games.jsonl`):
`{suite, bench, api, target, conformance, device, status: ok|fail|crash|timeout|unsupported, reason, frames, fps_avg, ft_ms: {min, p50, p95, p99, max}, cpu_s, wall_s, shot, rss_mb, gpu_busy, gpu_mhz, gpu_samples}`.
`gpu_busy` (percent) and `gpu_mhz` (shader clock) are the means of the amdgpu sysfs counters (`gpu_busy_percent`, `pp_dpm_sclk`),
sampled every 50 ms while the measured frames run (the probe opens the gate file `TWILIGHT_PROFILE_GATE` for them). A target whose
GPU is busy for the whole window is GPU bound; a Twilight run at low `gpu_busy` next to a native run at a high one is waiting for
its CPU side (the game process, the GPU process, or a synchronisation point), which is where the overhead is. The table adds a
`gpu busy % n/t` column (native / Twilight) when the counters exist (AMD GPUs only; other GPUs have no columns).
A game run is valid when the probe saw `warmup + measure` frames, the picture is not blank (`twb` checks that the
picture has real content: more than 8 distinct colours on a 320x180 grid and a spread of gray levels; and, between targets, that
the two pictures are similar after a blur: it reports the number, it does not fail the run on it) and the device is not a CPU
renderer (a game whose Vulkan or GL setup fails can fall back to llvmpipe and still draw: the run is a `fail` with the device in
the reason). The picture check works without Pillow (the build server has none): a plain-Python PPM reader and PNG writer.

### The layer's own window system (`twb_vk.c`, drivers without `VK_EXT_headless_surface`)

NVIDIA's Vulkan instance offers only the xlib / xcb / wayland surface extensions, and a surface made on Xvfb (no DRI3) cannot
report its capabilities: games stop at device selection (0 A.D. asserts, Veloren panics, others fall back to llvmpipe silently).
When the driver lacks the headless extension the layer provides the window system itself:

* surfaces are layer objects (`vkCreate*SurfaceKHR` of any kind): capabilities, formats (B8G8R8A8_SRGB first), present modes
  (IMMEDIATE, MAILBOX, FIFO) and `currentExtent` 0xFFFFFFFF (the game picks its size) are answered by the layer;
* a swapchain is 3 to 8 device-local images (the usage gets `TRANSFER_SRC` for the picture); `vkAcquireNextImageKHR` hands out
  the next free image (waiting for the earlier present of it) and signals the game's semaphore or fence with an empty submit on a
  queue the layer adds to the first family at `vkCreateDevice`;
* `vkQueuePresentKHR` waits for the game's semaphores on that queue, counts the frame, takes the picture at `TWB_SHOT` and
  completes the image: nothing reaches a display, so the measured frame time is the game's and the GPU's (no compositor or X
  server is in the loop), the same on the native and the Twilight side.

Tested with vkcube (`TWB_HEADLESS=1 TWB_FAKE_WSI=1`) on the Radeon 780M, and with 0 A.D. and Veloren on the RTX 4060 Ti.

## Video path of a game (the one fact every game needs)

Twilight's OpenGL renders to its own offscreen framebuffers; `glXSwapBuffers` / `eglSwapBuffers` only flip them. So a GL game
does not need a working X display for rendering on Twilight. The native side must run on the GPU as well, not on llvmpipe
(Xvfb has no DRI3: GLX there is software). Use the path that gives a GPU context on both:

* GL, SDL2 games: `SDL_VIDEODRIVER=offscreen` (EGL pbuffer; Twilight's libEGL.so.1 serves it, Mesa's EGL serves the native
  side on the render node), or the X11 driver with `EGL` / `GLX` where the game needs it. Games that bundle their own SDL2 are
  redirected to a build with the offscreen driver with `SDL_DYNAMIC_API=/home/agent/vkq/sdl2dev/lib/libSDL2.so` (SDL2 >= 2.0.2).
* Vulkan games: the window is made on `DISPLAY=:99`; presentation goes through `TWB_HEADLESS=1` (the layer) on both targets.

Each game's `README.md` records what it uses and why.

## Micro benchmarks: `micro/`

Small programs, each of one GPU feature, with a CPU reference check, in a mix of GPU-bound (bandwidth, compute, fill, MSAA,
deferred, shadows) and CPU-bound (draw calls, state changes, pipeline/shader creation, uploads, queries, fences) ones. The
existing suites live here as groups of this one runner (`micro/micro.json` is the registry; every entry says its `bound`
tag, `gpu`, `mixed` or `cpu`):

* `micro/vk`: vkbench (groups A compute / B graphics / C cpu); built by `twb build micro` (needs glslangValidator)
* `micro/gl`: glbench (A / B / C) and `examples/drawcalls` (`dc_*`)

`twb run micro` runs them through the same targets, conformance levels and result schema (`fps_avg` = 1000 / median wall ms).
Old results are in `results/legacy/`.

## Profiling

`twb profile games/<id> -a gl|vk [-c level] [--hz 500] [--top 30]` runs the game on Twilight with `TWILIGHT_PROFILE=<prefix>`:
a SIGPROF sampler inside Twilight (`crates/gpu/src/profile.rs`, in the application process and in the GPU process; Linux glibc,
no `perf`, no ptrace, which the workstation forbids) writes the sampled stacks, the memory maps and the thread names; `twb`
turns them into a report with `llvm-symbolizer` (the libraries are built with line tables): self time per module, the hottest
functions and source files, Twilight's functions including their callees, and the threads. `twb profile report --prefix
results/<run>/raw/<game>-<api>-prof` prints an old profile again. The samples are of CPU time, so waiting for the GPU is not in
them: read them next to the frame time. Other modes: `--api-time` (Vulkan: time inside each entry point, `VK_TWILIGHT_API_TIME`),
`--tool callgrind|perf` (valgrind / perf, where installed: the build server's `~/hosttools`).

## Environment knobs of Twilight that matter for timing

Read by Twilight's libraries (not by `twb`); all are exact at every conformance level, they only change when work happens:

| variable | default | effect |
|---|---|---|
| `TWILIGHT_PAGE_TRACKING=0` | on | GL persistent mappings >= 256 KiB: the kernel (userfaultfd write-protect + `PAGEMAP_SCAN`, Linux >= 6.7, no privileges) says which pages the program wrote, so a fence compares those pages and not the whole mapping. `0` compares everything (the old cost: 88% of Stunt Rally 3's game process) |
| `TWILIGHT_ASYNC_PIPELINES=0` | on | Dawn's `Create*PipelineAsync` (native only): a pipeline compiles on Dawn's worker threads and the first command list that uses it waits. `0` compiles inside the create call, with the GPU process's main lock held |
| `TWILIGHT_PIPELINE_LOG=1` | off | one stderr line per finished pipeline compile (milliseconds after the request, the GL programs and WGSL sizes) and per use that had to wait; per render pipeline that was not in the cache, the fields in which it differs from the last one made with the same two shader modules (`render pipeline miss #n ...: differs in: depth_stencil ...`); per shader module that was not in the cache, the source lines that differ from the last module of the same label (`shader module miss #n of 'program 404 fragment' ...`). A program with a thousand modules has a per-draw value in its source: that is how the depth bounds of Red Eclipse's lights were found |
| `TWILIGHT_DAWN_WORKERS=n` | min(8, hardware threads / 2) | the size of Dawn's worker pool, which compiles the pipelines and shader modules asked for asynchronously (it was 2) |
| `TWILIGHT_DAWN_CACHE_DIR=<dir>` | `~/.cache/twilight/dawn` | where Dawn's persistent cache of compiled pipelines and shader modules lives; a fresh directory is a cold start |
| `TWILIGHT_DAWN_CACHE=0` | on | no persistent cache (every run compiles everything again) |
| `TWILIGHT_LOG_ERRORS=1` | off | every GL error and every WebGPU validation error on stderr. Run each game once with it: an invalid command buffer is dropped whole by Dawn and the fps of such a run means nothing (0 A.D.'s GPU skinning was dropped twice per frame before its aliased storage blocks were merged) |
| `TWILIGHT_GPU_PROFILE_DIR=<dir>` | off | GPU timestamps per command buffer (`TWILIGHT_GPU_PROFILE_MODE=pass`: per pass) in `<dir>/gpu-profile-<pid>.jsonl`, with the render pipelines of each pass (`pipelines`, matched to programs by `TWILIGHT_PIPELINE_LOG`) and the copies of each command buffer by source and destination buffer label (`mix`); take the largest file (each GPU process writes one). This is how STK's shadow lookups (86% of its GPU time) and 0 A.D.'s 1.9 GB of copies per frame were found |
| `VK_TWILIGHT_EXEC_TIMES=1` | off | Vulkan: every 5 s, the time per draw in each step of the submission's translation (`vulkan/vk-core/src/exec/times.rs`), the time per kind of recorded command and the bind group cache hits |
| `TWILIGHT_RESOURCE_LOG=1` | off | every 5 s, on stderr of the GPU process (the game's log), the eight most frequent GPU-side events of that window: buffers and textures created (by label, with the total megabytes), and submissions, command buffers, queue writes, readbacks and the empty submit-and-tick that follows every 16 releases. A program that creates GPU objects every frame shows up here at once (Red Eclipse's occlusion queries: 15 000 flushes in 5 s) |

A first run of a game on a machine is cold (its pipelines compile and fill the cache) and later runs are warm (the compiled pipelines come from
the cache in a few milliseconds). That changes how timing runs compare: the warm-up frames already exclude the compile cost from the measured
fps, but the wall time up to the first frame does not; give a cold start its own cache directory (`TWILIGHT_DAWN_CACHE_DIR=<fresh dir>`).
A game run that is not warm is not a result (Unvanquished's first run had a median frame of 5 ms and a 375 ms p99, every stall a compile),
so `twb run` primes first: for each game, API, conformance level and set of Twilight libraries it runs the scenario once untimed
(three times the game's timeout at most) and remembers that in `<cache dir>/twb-primed/`. `--prime always` repeats it, `--prime never`
measures a cold start.

## CTS and piglit

`twb cts` and `twb piglit` are the entry points to the conformance suites that run on the build server (`vulkan/cts/*.sh`,
`~/tw-tools/suite-fast.sh`). They sync, build and start detached runs and show status; they do not run anything by themselves
beyond what is asked. `-c full|fast|unsafe` passes `TWILIGHT_CONFORMANCE` to the driver: a conformance run is a `full` run, the
other levels show what dropping features does to the counts.

    ./twb cts try 'dEQP-VK.api.smoke.*' --run-env VK_TWILIGHT_DEBUG=1      # a few cases now, each failure explained
    ./twb cts sweep NAME [--group-of N,M] [--cases FILE]                     # long run in the background
    ./twb cts status NAME ; ./twb cts fails NAME [depth] [--list]
    ./twb piglit run NAME [--tree fin] [--jobs 4] [--args '-t ^spec@glsl-4.50@'] [--isolated] [--audit 1] [--chunk 250] [--gpu-lock]
    ./twb piglit status NAME ; ./twb piglit compare NAME                     # next to the last verified baseline (59,116 results)

Why a full piglit run took 100 minutes: every test is a process and every process starts the library's GPU process, whose Vulkan
start-up on the NVIDIA driver is about 1,100 RM ioctls (~130 ms of kernel time, 643 of them RM controls answered by the GSP). Those
serialize across processes: one test is 0.12 s alone, and 1, 4, 8 or 14 concurrent ones all finish 8-10 tests/s (59,116 tests =
99 minutes at `--jobs 4`, with the four jobs busy the whole time; more jobs only add contention, holding the device files open or
the Dawn cache directory change nothing). So `twb piglit run` by default lets the 36,600 shader_runner tests of a directory share a
process (Piglit's `--process-isolation false`, its own MultiShaderTest, ~7 ms a test: the GPU process boots once per directory),
which leaves about 23,500 one-process tests. A directory with thousands of heavy tests (arb_vertex_attrib_64bit `vs_in` has 9,313,
glsl-4.20 `vs_in` 8,705, ~0.13 s each in the process: real pipelines) would run for 20 minutes in one process, past the 900 s timeout
and with the other jobs idle, so a directory of more than `--chunk` (250) tests is split into chunks that the jobs run in parallel
(`tools/native/piglit-chunked.py`, names `<group>#chunk<NNN>`; `--chunk 0` turns it off). A shared process can change a verdict (a
test that leaves state behind: six glsl-1.10 tests failed after `glsl-fs-fragdata-mrt-alpha-target`), so every verdict that is not
a pass runs again one process each, and so does a sample of the passes (`--audit`, percent, at least 100): the results hold the
one-process verdict wherever there is one, and `summary.txt` says how many verdicts the re-run changed and how many audited passes
differed. `--isolated` is Piglit's usual one process per test; use it for a run that is a proof. Test names are `spec@group@test`
in lower case, so a subset is `-t '^spec@glsl-1.10@'` (a filter that ends in a shared directory's name with `$` does not match its
chunks). Measured, 4 jobs, same verdicts test by test as the one-process-per-test run: glsl-1.10 217 s -> 61 s (2,423 tests),
glsl-1.50 310 -> 188 s (3,577), tessellation 189 -> 158 s (1,811), the three together 716 -> 249 s with chunking (7,811),
arb_vertex_attrib_64bit (9,343 tests, 9,313 of them one directory) ~1,000 s -> 339 s, ext_framebuffer_multisample 111 s -> 111 s
(no shader_runner tests, nothing to share). The full suite has not been run this way: from these, an estimated 45-50 minutes instead of 99. The scripts are `tools/native/piglit-run.sh`
(`PIGLIT_ISOLATION=0`, `PIGLIT_AUDIT`, `PIGLIT_CHUNK`), `piglit-chunked.py` and `piglit-reduced.mjs`; `twb piglit run` copies them
into the tree first (`--no-sync` leaves the tree's own).
`--gpu-lock` holds `/tmp/twb-gpu.lock` for the whole run (the benchmarks take the same lock).

## Conformance

`TWILIGHT_CONFORMANCE` selects how much of the API Twilight emulates exactly (read once per process, by `vk-core`, `gl-core`
and `gpu-dawn`; `docs/conformance.md` lists everything each level changes):

* `full` (default): everything that is implemented is advertised and exact.
* `fast`: extensions and features that are very hard to emulate (sparse resources, shading rates, mesh shaders, interlock,
  conservative rasterization, cooperative matrices, ...) are **not advertised**: nothing reports support for them; programs see an
  implementation without them and use their fallbacks.
* `unsafe`: advertises what `fast` does and takes shortcuts that can hurt correctness but stay inside what WebGPU (Dawn)
  supports: robust vertex fetches the host cannot prove in range are left to WebGPU's own vertex fetch (provable ones are native
  at every level; the exact block and image checks stay, see docs/conformance.md). Only what the
  WebGPU specification allows, so every shortcut works in a browser too (no Dawn toggles beyond the spec). Never the default; never
  used for conformance runs.
