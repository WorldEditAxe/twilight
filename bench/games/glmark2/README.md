# glmark2 (OpenGL 2.0 / GLX build, 16 scenes in one run)

glmark2 2023.01 (the Ubuntu `glmark2-x11` package: the desktop-OpenGL, GLX flavour), run once through the scene list of
`mod/scenes.txt` at 1280x720, vsync off, no input:

    clear (padding, 100 frames: the probe's warm-up)
    build:use-vbo=true  texture  shading:shading=phong  bump  effect2d  pulsar  desktop  buffer  ideas  jellyfish  terrain
    shadow  refract  conditionals  function  loop           (16 scenes, 1000 frames each)
    clear (padding, 20 frames: the probe's last frame)

    ./twb run games/glmark2 -a gl -t native,twilight -n 1

## Shape of the measurement

twb's probe measures swap timing of the whole process, so the harness is one continuous run, not one run per scene: every scene is a
fixed number of frames (`nframes=1000`, which overrides glmark2's own duration), the first `clear` scene is the warm-up (100 frames)
and the 16 real scenes are exactly the 16000 measured frames. The row in twb's table is therefore the aggregate over the scenes (frames
per second over the whole window; the heavy scenes dominate it, the light ones are call-overhead-bound), and
`scenes.py` cuts the same run into scenes for the per-scene numbers:

    python3 -I games/glmark2/scenes.py results/<run>      # per-scene fps for native and Twilight + overhead per scene

The cut uses the probe's frame times (`raw/glmark2-gl-<target>-<k>.frames`) and the GLX shim's context marks (`.marks`: glmark2 makes a
new GL context for every scene, and the shim writes the swap number of every context creation). glmark2's own per-scene
`FPS` lines are in the run's log (`raw/glmark2-gl-<target>-<k>.log`) as extra data; they exclude each scene's set-up, like `scenes.py`
does (its numbers are the frames 2..1000 of the scene, from the probe's clock).

## Pieces

- `fetch.sh`: the `glmark2-x11` and `glmark2-data` packages of the Ubuntu 26.04 archive (sha256 pinned), unpacked with `dpkg-deb -x`
  (no root; libjpeg8 / libpng16 / libX11 come from the host) to `$TWB_GAMES/glmark2`.
- `prepare.sh`: builds `libtwb_glx2egl.so` from `mod/glx2egl.c` and copies the scene list into the user directory.
- `launch.sh`: `LD_PRELOAD` the shim behind the probe, then `glmark2 --data-path ... --size WxH -f scenes.txt`. Overrides:
  `GLMARK2_SCENES` (another scene file), `GLMARK2_ARGS`.
- `mod/glx2egl.c`: the GLX-on-EGL shim (same file as `games/freecad/mod/glx2egl.c`; the idea is from `games/stuntrally3`). The shared Xvfb has
  no GLX acceleration, so the GLX calls are served from EGL pbuffers: the host's NVIDIA EGL on the native target, Twilight's
  `libEGL` on the other. Both targets run the same GLX-level code, so the comparison is GL-on-EGL native vs Twilight. Details for glmark2:
  `TWB_GLX_DLOPEN=1` (glmark2 `dlopen()`s "libGL.so" itself and would get Twilight's own GLX implementation, or the host's libGL, instead of
  the shim and the probe: the shim hands it the global scope), `TWB_GLX_STENCIL=0` (glmark2 refuses a GLX configuration that
  has a stencil buffer), and a pacing fence of two frames in flight (`TWB_GLX_INFLIGHT`, 0 turns it off), because
  `eglSwapBuffers` on a pbuffer does not block and a light scene would run arbitrarily far ahead of the GPU.

## The picture

`game.json` has `"shot": 9600`: the middle of the `jellyfish` scene (the first frame of `ideas`, where the default would land, is black
by design). A `--frames` below 9500 takes no picture.

## Notes

- `-a gl` only. glmark2 also has an OpenGL ES 2.0 build (`glmark2-es2-x11`), which needs EGL window surfaces and is not used here.
- The light scenes (build, texture, shading, ... a few thousand triangles) run at 20 000 - 60 000 frames per second natively, so their
  Twilight overhead is dominated by the fixed cost of a frame (swap, submit, pacing fence), not by the scene.
