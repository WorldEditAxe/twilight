# Stunt Rally 3 (games/stuntrally3)

Stunt Rally 3.3 (Ogre-Next 3.0, OpenGL 4.5 core): a rally game with a physically based renderer, HDR, SSAO, cascaded and spot shadows,
dense vegetation, reflections and a car with a lot of lights. The GPU is the limit on the iGPU at 1280x720.

**OpenGL only.** The official 3.3 Linux release (the only prebuilt one) ships `RenderSystem_GL3Plus` and `Plugin_ParticleFX` and nothing else:
`plugins.cfg` has the Vulkan line commented out, the binary has no Vulkan strings, and the upstream `docs/Developing.md` says the Vulkan
render system is work in progress and that MyGUI does not work on it under Linux. Building Ogre-Next's Vulkan plugin from source is outside
the rules of this harness (prebuilt releases only), so this game is benchmarked with `--api gl` only (`game.json`: `"apis": ["gl"]`).

## Files

| file | what |
|---|---|
| `fetch.sh DEST` | downloads `StuntRally-3.3-Linux.txz` (SourceForge, 2,347,819,784 bytes, a gzip tar despite the name), checks its sha256 (`6a509094...326fbb`), unpacks into DEST (`bin/Release/stuntrally3`, `lib/`, `data/`, ...) |
| `prepare.sh DEST USER` | builds `mod/glx2egl.c` into `USER/lib/`, writes `game.cfg` and `ogre.cfg` (`mod/mkcfg.py`) and creates the XDG directories under USER |
| `launch.sh DEST USER API W H` | runs the game on the scenario (independent of `twb`; the driver and the probe come from the environment) |
| `mod/mkcfg.py` | the configuration: graphics preset 4 ("Higher", the tables of `src/common/GuiCom_Presets.cpp`), autostart of the track, no Ogre dialog, no welcome screen, 1280x720, no vsync, no FSAA, sRGB |
| `mod/glx2egl.c` | GLX on top of EGL pbuffers (an `LD_PRELOAD` library), see "Video path" |
| `results/` | raw numbers and pictures (below) |

## Scenario

* `misc.autostart = on` starts a race by itself (`App::NewGame` with `game.track`, `car1.car`, `game.num_laps`): track `Jng13-Tropic`
  (jungle: dense vegetation, water, the heaviest of the standard tracks at this preset), car `HI`, 2 laps, 1 local player, no countdown
  (`game.pre_time = 0`), first-person-less default chase camera, HUD on. No menu, no dialog, no network, audio device `dummy`.
* The game has no command-line option for a benchmark or a replay (replays are loaded through the GUI only), so the scene is the start
  line: the car stands still and the camera does not move. The frame content is the same in every frame (apart from the lap timer, vegetation
  wind and the water), which makes the repeats very close. A moving camera would need synthetic input; see "What is left".
* Window 1280x720 (`ogre.cfg`, `Video Mode=1280 x 720`), `VSync=No`, `FSAA=0`, `sRGB Gamma Conversion=Yes`; the game's own FPS cap is off
  (`tweak.fps = 0`).

## Video path

Ogre-Next's GL3+ plugin creates its context through GLX on an SDL X11 window (`glXChooseFBConfig`, `glXCreateContextAttribsARB`,
`glXMakeCurrent`, `glXSwapBuffers`, ...). Xvfb (`:99`) has no DRI3, so a native GLX context there would be llvmpipe, and Twilight's
`libGL`/`libGLX` export no GLX function except `glXGetProcAddress(ARB)` (the first error without the shim is
`symbol lookup error: undefined symbol: glXGetCurrentDisplay`).

`mod/glx2egl.c` is a small `LD_PRELOAD` library that implements the GLX entry points the game uses on top of EGL: one fake
`GLXFBConfig`, `glXCreateContextAttribsARB` -> `eglCreateContext` (version and profile), `glXMakeCurrent` -> one EGL **pbuffer** per
drawable (sized with `XGetGeometry`), `glXSwapBuffers` -> `eglSwapBuffers`. It uses the EGL surfaceless platform on the native target (Mesa
radeonsi) and Twilight's EGL on the other, so presentation is headless on both. `launch.sh` sets `SDL_VIDEODRIVER=x11` (the SDL window is a
real X window on `:99`, only used as the parent handle and for its size; twb sets `offscreen` for the other OpenGL games, which Ogre cannot
use) and puts the shim after the probe in `LD_PRELOAD`, so the probe sees `glXSwapBuffers` first.

EGL pbuffer swaps do not block, so a GPU-bound game would run ahead of the GPU on the native driver and report too high a frame rate. The shim
therefore paces itself: it inserts a fence after every swap and waits for the fence of `TWB_GLX_INFLIGHT` frames ago (default 2; 0 = no
pacing). Twilight's swap does not need it but is paced the same way, so both targets see the same loop.

## Results

RESULTS_PLACEHOLDER

## Twilight problems

PROBLEMS_PLACEHOLDER

## Reproduce

```
./twb fetch games/stuntrally3
./twb run games/stuntrally3 --api gl            # native and Twilight
./twb profile games/stuntrally3 -a gl --frames 20 --warmup 5   # where the Twilight time goes
```

Overrides for experiments (environment of `prepare.sh`): `TWB_SR3_PRESET` (0..7, default 4), `TWB_SR3_TRACK`, `TWB_SR3_CAR`, `TWB_SR3_LAPS`,
`TWB_SR3_SET` (`section.key:value,...` added to `game.cfg`); `TWB_GLX_INFLIGHT`, `TWB_GLX_VERBOSE`, `TWB_GLX_SRGB=0` (shim; by default its pbuffers are
sRGB (`EGL_GL_COLORSPACE_SRGB`), as its GLX config is `GLX_FRAMEBUFFER_SRGB_CAPABLE`: a linear pbuffer made the Twilight frames too dark,
since NVIDIA encodes sRGB even on a linear default framebuffer and a conforming GL does not).

## What is left

* A moving camera (the car driving the track): the game's built-in "perf test" drives the car by itself but is started with a key chord
  (`ctrl` + a key in `Gui_KeyPress.cpp`), so it needs a synthetic X key event; a recorded replay needs the same to load it.
* A Vulkan run needs a source build of Ogre-Next's Vulkan render system and of Stunt Rally 3 against it.
