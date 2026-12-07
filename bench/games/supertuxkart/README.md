# SuperTuxKart 1.5 (OpenGL)

An AI-only race on `black_forest` (10 karts, expert AI, all graphics options at maximum), 1280x720, no vsync, no frame cap.
The camera follows one AI kart, nobody touches a key. The frame time is measured over 2000 frames after 300 warm-up frames
(`game.json`); the picture is taken at frame 1500.

    ./twb run games/supertuxkart -a gl            # native, then Twilight

## Files

| file | what |
|---|---|
| `fetch.sh DEST` | downloads `SuperTuxKart-1.5-linux-x86_64.tar.gz` from the GitHub release (pinned URL, sha256 `57090b6c...401b`, 735 MB), unpacks into DEST (default `/home/agent/twb-games/supertuxkart`) |
| `prepare.sh DEST USER` | writes `USER/config-0.10/config.xml` from `mod/config.xml` (every run, so the config never drifts) and builds the two preload libraries below into `USER/lib` |
| `launch.sh DEST USER API W H` | `exec`s `bin/supertuxkart -N --track=black_forest --numkarts=10 --difficulty=2 --profile-time=3600 --seed=1 --screensize=WxH` with the video path, the clock and the display shim set |
| `mod/config.xml` | the user config: audio off, 1280x720, `max_fps=1000`, `swap-interval-vsync=0`, geometry level 5, dynamic lights, glow, bloom, light shaft, DoF, SSR, SSAO, MLAA, motion blur, PCSS shadows 2048, anisotropic 16 |
| `mod/vclock.c` | frame-locked game clock (LD_PRELOAD, see Determinism) |
| `mod/sdl_display.c` | SDL display shim (LD_PRELOAD, see Video path) |
| `diag/` | the diagnostics behind "Twilight problems": `glstr.c` (makes `GL_VERSION` contain "Mesa"), `glspy.c` (reads the shadow map back), `glspy_pixels.c` (reads the light buffer back after the sun draw), `depth_attached.c` / `depth_tex2d.c` (the minimal repro of problem 3), the shadow and PCSS repros |

`--profile-time=N` is STK's own benchmark mode: no menus, all karts driven by the AI, the camera follows a kart, the race
runs for N seconds of game time (the probe ends the process long before: `TWB_EXIT=1`). There is no intro movie and no first-run
dialog with this config. `SDL_AUDIODRIVER=dummy ALSOFT_DRIVERS=null`: no audio. `-N` (`--no-network`) and no server in the
command line: no network.

## Video path

`SDL_VIDEODRIVER=offscreen` (EGL pbuffer; the bundled SDL 2.32.0 of STK has the driver, no `SDL_DYNAMIC_API` needed).
Native: Mesa radeonsi on the render node (`GL_RENDERER` = `AMD Radeon 780M Graphics (radeonsi, phoenix, ACO, ...)`, GL 4.6 core,
Mesa 26.0.8). Twilight: `LD_LIBRARY_PATH=/home/agent/gl-local/lib` (`Twilight [0.1.0] <-> radv: Mesa 26.0.8`, GL 4.6.0 core
profile). Both logged by the game (`results/*.log`, "IrrDriver: OpenGL renderer").

The offscreen driver reports one fixed 1024x768 display and STK clamps its window to the display. `mod/sdl_display.c` makes every
SDL display query report at least `TWB_DISPLAY_W x TWB_DISPLAY_H` (set by `launch.sh` from W/H): the window and the render
target are 1280x720 (the probe's picture is 1280x720).

## Determinism

STK advances its race by the wall-clock time between frames, so frame N shows a different moment on a 70 fps and on a 30 fps
target. `mod/vclock.c` (LD_PRELOAD, built by `prepare.sh`) makes the clocks that **the game's own code** reads advance 8.33 ms per
presented frame (`TWB_VCLOCK_STEP_NS`, a simulated 120 Hz), starting from the first swap: frame N is the same simulated moment on
every target. Only calls from the game's executable and from libstdc++ copies see the virtual clock, and only on the thread that
swaps; the probe, SDL, libc and the GL driver read the real clock, so frame-time statistics are real.
Details that mattered: STK's main loop takes `std::chrono::steady_clock` from a libstdc++ that is statically linked into its
bundled `libopenal.so.1`, so the `std::chrono` symbols are interposed too; `usleep`/`nanosleep`/`SDL_Delay` of the game add their
duration to the virtual clock (its frame limiter spins on them); the virtual clock runs at most 0.5 s ahead of the real one
(loading screens swap far faster than the step); `TWB_VCLOCK_FIXED_TIME` pins `time()`/the wall clock to a fixed epoch so that
seeds taken from the time of day are the same in every run.

Measured: the race timer in the picture (HUD) is identical in every run (frame 1500 = `00:07.233`), and the kart order, camera
and track section are the same on native and on Twilight. **The race is not bit-exact**: STK's AI and effects use random numbers
that the seed does not fully pin (two native runs at the same frame differ in kart lateral position; mean absolute pixel
difference 20-30 of 255 on the full frame, 6.6 with the fixed epoch at frame 800). The scene content and its cost are the same
within the run-to-run spread below.

## Results

1280x720, 2000 frames after 300 warm-up, `TWB_VCLOCK_STEP_NS=8333333`, workstation shared with other agents (their runs are
serialised with `flock /tmp/twb-gpu.lock`, but the CPU is not otherwise idle). Raw: `results/{native,twilight}-run{1,2,3}.{frames,json,log,stats,png}`.

**Libraries before the Mesa-version fix** (`GL_VERSION` without "Mesa": STK ran without buffer storage, S3TC and geometry shaders):

| run | native fps | p50 ms | p95 ms | Twilight fps | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| 1 | 69.4 | 14.25 | 18.62 | 27.6 | 32.57 | 51.77 |
| 2 | 69.6 | 14.32 | 18.93 | 28.4 | 32.95 | 48.37 |
| 3 | 70.3 | 13.95 | 18.49 | 31.4 | 27.95 | 46.55 |
| mean | **69.8** | 14.17 | 18.68 | **29.1** | 31.16 | 48.90 |

Spread of fps over the 3 runs: native 69.4-70.3 (1.3 %), Twilight 27.6-31.4 (13 %).
**Overhead (native fps / Twilight fps) = 2.40** (p50 frame time ratio 2.2, p95 2.6). The goal is below 2.
One run through the harness (`./twb run games/supertuxkart -a gl`, same libraries): 69.5 fps vs 28.2 fps, overhead 2.47.

**Libraries of 2026-10-27 10:22 (Mesa version in `GL_VERSION`, PBO extensions, range-synced persistent mappings):** STK now
detects buffer storage, S3TC and geometry shaders and takes the faster-looking paths, and Twilight gets slower:
`twb run games/supertuxkart -a gl -t twilight` = **18.0 fps** (p50 54.96 ms, p95 68.70 ms, p99 74.99 ms, GPU busy 58 %, 112.9 s
of CPU for 2000 frames; `results/newlibs-twilight.*`), against 28.2 fps before. With the native 69.5 fps that is an overhead of
**3.9**. (Native is unchanged: its GL_VERSION always had "Mesa".) The picture is the same as before (Picture check).

**Libraries of 2026-10-27 11:41 (read-only depth attachment when a draw samples the texture its depth attachment views, written-page
tracking for persistent mappings, asynchronous pipeline creation):** the lighting pass now gets the real scene depth and the picture
is right (Picture check). `twb run games/supertuxkart -a gl -t twilight`: **16.0 fps** (p50 62.94 ms, p95 76.91 ms, p99 82.03 ms,
GPU busy 62 %, 115.8 s of CPU; `results/fix1-twilight.*`); with native 69.5 fps the overhead is **4.3**. The frame is slower than before the fix because the lighting pass now does its real work with a real depth (PCSS filtering,
fog from the real distance, soft particles) instead of shading a scene whose positions were all at the camera; the GPU is 62 % busy,
so the frame is not purely GPU-bound (the rest is waiting on the CPU side; not profiled here: `./twb profile games/supertuxkart -a gl`).


## Picture check

`results/native-run*.png` and `results/twilight-run*.png` (frame 1500, race time `00:07.233`): both are real scenes (a wooden
bridge in the forest, karts on it, HUD with minimap and speedometer), none is blank; the kart positions differ a little between
runs (the AI is not bit-exact, see Determinism).

* Libraries before 2026-10-27 11:41 (`twilight-run*.png`, `newlibs-twilight.png`): Twilight's picture **lacked** the sun (no sunlit
  patches, no cast shadows, the whole scene darker and bluer), the atmospheric haze (the far hill sharp instead of hazy blue), the
  exhaust smoke behind the karts, and the minimap's transparency (a dark box behind it). One cause: problem 3 below.
* Libraries of 11:41 (`fix1-twilight.png`): sunlit dappled patches on the bridge, tree shadows, haze on the far hill, exhaust and
  dust puffs, a transparent minimap with the white track outline: the same picture as `native-run1.png` (checked by eye; the kart
  positions differ). `twb` reports a mean difference between the two pictures after blurring; look at the pictures, not at that number.

## Twilight problems

1. **STK switched features off because of Twilight's version string** (found, cause confirmed, FIXED in the libraries
   installed 2026-10-27 10:22). STK's `data/graphical_restrictions.xml` has rules like `<card contains="Mesa" os="linux"
   version="<10.3" disable="BufferStorage">` / `disable="GeometryShader"` / `disable="TextureCompressionS3TC"` /
   `disable="DriverRecentEnough"`; it matches `contains="Mesa"` against `GL_RENDERER` (`Twilight [0.1.0] <-> radv: Mesa 26.0.8-...`)
   and parses the driver version from `GL_VERSION` looking for the word `Mesa`. `4.6.0 Core Profile Twilight 0.1.0` has none, so the
   version was 0, every "older than Mesa 10.3 / 11.2" rule applied and STK logged `Driver is too old!`. Now `GL_VERSION` is
   `4.6.0 Core Profile Mesa 26.0.8 (Twilight 0.1.0)` and the log shows ARB Buffer Storage, EXT Texture Compression S3TC, Geometry
   Shaders, ARB Pixel Buffer Object, ARB Texture Storage, ... all Present (`results/diag-newlibs-features.txt`).
2. **`GL_ARB_pixel_buffer_object` / `GL_EXT_pixel_buffer_object` were missing from the extension list** (FIXED in the same libraries).
3. **Sun, shadows, haze, exhaust smoke, minimap box: reading the scene depth texture while it is attached to the bound framebuffer
   returned about 0** (cause found, minimal repro in `diag/depth_attached.c`; FIXED in the libraries of 2026-10-27 11:41: the repro
   prints 0.2998 on both targets and STK's picture is right). The cause on Twilight's side: `GL_DEPTH24_STENCIL8` maps to
   `depth24plus-stencil8`, whose depth aspect cannot be copied, so the feedback snapshot skipped it and the binding fell back to a
   dummy texture; the fix opens such a pass with a read-only depth/stencil attachment.
   STK's lighting framebuffer `FBO_COMBINED_DIFFUSE_SPECULAR` (RTT_DIFFUSE + RTT_SPECULAR, RGBA16F, two draw buffers) has the
   scene's `GL_DEPTH24_STENCIL8` 2D texture attached as its depth-stencil attachment. The sun pass (`sunlightshadow[pcss].frag`)
   draws a fullscreen triangle into it with depth test off, depth mask off and blend ONE,ONE, and reads that same texture as
   `uniform sampler2D dtex` (nearest sampler object, unit 1) to rebuild the view-space position (`getPosFromUVDepth`). GL allows
   this (nothing writes the attachment); WebGPU does not allow one texture to be a render attachment and a sampled texture in one
   pass. On Mesa `dtex.x` is 0.72..1.0 over the scene; on Twilight it is 0.04..0.06 everywhere (measured by reading the light
   buffer back after the sun draw with a debug shader: `dtex`, view-space z and the shadow-space coordinate `p1.xy` are almost
   constant over the screen on Twilight and vary widely on native). A scene with every position at about the camera has no
   cascade hit (`factor` = 0: no sun, no shadow), no fog distance (no haze), no soft-particle depth difference (smoke invisible)
   and wrong SSAO. Repro: `diag/depth_attached.c` (second pass with 2 RGBA16F targets + the same depth texture as depth-stencil
   attachment, `texture(dtex, uv).x`): native 0.2998, Twilight 0.0000; `diag/depth_tex2d.c` (same without the depth attachment on
   the second FBO): 0.3 on both. No GL error is raised.
   What it is not (all identical native vs Twilight, `diag/`): the shadow depth array and its rendering (read back after the shadow
   pass: layer means 0.958 / 0.940 / 0.873 / 0.742 on both), `glFramebufferTextureLayer` and geometry-shader `gl_Layer` into a
   `DEPTH24_STENCIL8` array, `sampler2DArrayShadow` with sampler objects (also one array on units 8 and 16: Twilight's
   `GL_MAX_TEXTURE_IMAGE_UNITS` is 16, unit 16 works), comparison lookups with constant coordinates in the real pass, the PCSS
   shader constructs (`inverse(transpose(mat2))`, global `vec2[]` initialisers, `dFdx(vec3)`).
4. The minimap's dark box and the missing smoke went away with the fix of 3. (both are drawn by passes that read the scene depth);
   with the shadows switched off the box was still there before the fix (`results/diag-exA.png`), which is consistent.

## Orphaned processes on timeout

STK ignores SIGTERM while it spins in its frame limiter. A runner that kills only the process it started leaves the game
running (it holds the GPU lock's GPU). Kill the whole process group (or `kill -9` after `timeout -k`).
