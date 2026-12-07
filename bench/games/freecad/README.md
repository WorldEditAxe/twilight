# freecad (FreeCAD 1.1.4, an OpenGL application workload)

The CAD application FreeCAD (Qt 6.8, Coin3D 4.0, OpenGL compatibility profile, GL 2.0 contexts) in its normal GUI, with its bundled
example `EngineBlock.FCStd` (36 objects, the PartDesign workbench) on the screen at 1280x720. The camera of the 3D view orbits the
model, one step per presented frame: 0.6 degrees per frame, one revolution in the 600 measured frames. The measured frames are
the 3D view's redraws (Coin3D re-renders the whole scene graph for every camera step: display lists / vertex arrays of the
tessellated solids, edges, the navigation cube, the gradient background), presented with the whole Qt window.

    ./twb run games/freecad -a gl -t native,twilight -n 1

## Where the pieces are

- `fetch.sh`: downloads the official `FreeCAD_1.1.4-Linux-x86_64-py311.AppImage` (821 MB, sha256 pinned) from the FreeCAD GitHub
  release and unpacks it with `unsquashfs` (no FUSE, no root) to `$TWB_GAMES/freecad`. Needs `python3`, `unsquashfs`, `curl`.
  The AppImage is a conda environment; its copies of libGL / libGLX / libGLdispatch / libOpenGL / libEGL are deleted after the
  unpack: FreeCAD's binaries find their libraries by RPATH (which wins over `LD_LIBRARY_PATH`), so the bundled GL libraries would
  hide the host's on the native target and Twilight's on the other.
- `prepare.sh`: a fresh FreeCAD home in the user directory (parameters `mod/user.cfg`: no splash, no update check, no autosave,
  English, no anti-aliasing), and two small libraries built with `cc` (`libtwb_glx2egl.so`, `libtwb_gate.so`).
- `launch.sh`: environment (Qt xcb on the shared Xvfb, Qt's `xcb_glx` integration, fonts from the host), `LD_PRELOAD` of the
  gate, the probe and the GLX shim, then `freecad -u user.cfg -s system.cfg bench.py`.
- `mod/bench.py`: the macro. FreeCAD imports it as a module once it is up; it resizes the main window to 1280x720, opens the
  example, `viewIsometric(); fitAll()`, and starts a 0 ms Qt timer that sets the camera (pivy / Coin `SoCamera`) for the swap number
  the gate reports: frame i is at angle `(i - warm-up) * 0.6` degrees about the vertical axis through the centre of the model's
  bounding box, the same work in every run (the camera is stepped from a Qt timer, so the angle in the picture of one target can differ by some degrees from the other's). Environment overrides: `TWB_FC_SCENE` (another file of
  `usr/share/examples`, without `.FCStd`; only EngineBlock is validated), `TWB_FC_STEP`, `TWB_FC_DOCKS=0`, `TWB_FC_VERBOSE=0`.
- `mod/gate.c` (`libtwb_gate.so`): a GUI application presents hundreds of frames while it starts (35 on llvmpipe, ~350 on the
  NVIDIA driver; the probe counts from the first swap). The gate defines `glXSwapBuffers` in front of the probe and swallows the
  start-up swaps until the macro calls `twb_gate_open()` (the example is on screen); after that every swap goes to the probe, and
  the gate's counter is the frame number the macro orbits by.
- `mod/glx2egl.c` (`libtwb_glx2egl.so`): the GLX-on-EGL shim (the idea and most of the code from `games/stuntrally3`). The Xvfb the
  benchmark shares has no GLX acceleration (no DRI3, no NVIDIA GLX), so a plain GLX context would be llvmpipe. The shim exports
  the GLX API Qt's `xcb_glx` and Coin3D use (FBConfigs, `glXCreateContext`, `glXCreateNewContext`, pbuffers, window / pixmap stubs,
  swap interval, ...) and renders into EGL pbuffers of the window's size (surfaceless EGL platform: the host's NVIDIA EGL on the
  native target, Twilight's `libEGL` on the other), re-creating the pbuffer when the X window is resized. Nothing is presented to X:
  Qt composes the whole top-level window with OpenGL (the 3D view is a GL widget inside it), so each swap presents the complete
  window, and the probe's picture (a `glReadPixels` of the back buffer) shows all of it. Contexts without a version / profile are
  compatibility contexts of the highest version, like Mesa's.

## What the picture shows

The picture twb saves (frame `TWB_SHOT`, the middle of the measured frames) is a `glReadPixels` of the GL back buffer, which holds
the whole window as Qt composed it: menu / tool bars, the model tree, the 3D view with EngineBlock, the navigation cube, and the
Tasks dock on the right (a Qt panel stacked over the 3D view). Check it after a change: the model must be fully rendered (shaded
cylinders with black edge lines, a green part below), not a splash, a start page, a black or white rectangle.

## Notes

- `-a gl` only (FreeCAD has no Vulkan back end).
- The first start of a fresh home prints "Migrating Start Workbench to Start command... done."; that is normal.
- The run's log keeps the macro's `[twb-fc]` lines (orbit centre and radius, `orbit started (gate opened)`), and an
  `EXCEPTION` traceback if the macro failed.
- Debugging without the GPU: the macro and the shim work on Mesa's llvmpipe as well (set `__EGL_VENDOR_LIBRARY_FILENAMES` to the
  Mesa vendor file and `LIBGL_ALWAYS_SOFTWARE=1`), at a few frames per second.
