#!/bin/bash
# launch.sh DEST USER API W H: the glmark2 benchmark scenario (see README.md): the 16 scenes of mod/scenes.txt in one run, each a
# fixed number of frames (nframes), W x H window, vsync off, no input, no network.
# Environment (set by twb): LD_PRELOAD (frame probe), LD_LIBRARY_PATH (Twilight's GL libraries on the Twilight target), DISPLAY.
# Overrides for experiments: GLMARK2_SCENES (another scene file), GLMARK2_ARGS (more glmark2 arguments), TWB_GLX_VERBOSE=1.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}; W=${4:-1280}; H=${5:-720}
[ "$API" = gl ] || { echo "glmark2: only api=gl (this is the OpenGL 2.0 / GLX build; the OpenGL ES 2.0 build needs EGL window surfaces)" >&2; exit 2; }
# video path: a real X window on the shared Xvfb (glmark2's GLX canvas wants a window), the GLX calls land in the EGL pbuffer shim
# (mod/glx2egl.c, built by prepare.sh): the host's EGL on the native target, Twilight's libEGL on the other, nothing is presented to X.
# The shim comes after the probe in LD_PRELOAD, so the probe sees glXSwapBuffers first.
export LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$USER_DIR/lib/libtwb_glx2egl.so
export TWB_GLX_DLOPEN=1   # (glmark2 dlopen()s libGL itself: it gets the preloaded shim and probe, not the host's or Twilight's libGL)
export TWB_GLX_STENCIL=0   # (glmark2 refuses a GLX configuration with a stencil buffer)
export HOME=$USER_DIR/home XDG_CACHE_HOME=$USER_DIR/home/.cache
[ -n "${TWB_OUT:-}" ] && rm -f "$TWB_OUT.marks"   # (the shim appends the context marks there)
cd "$USER_DIR"
# shellcheck disable=SC2086
exec "$DEST/usr/bin/glmark2" --data-path "$DEST/usr/share/glmark2" --size "${W}x${H}" -f "${GLMARK2_SCENES:-$USER_DIR/scenes.txt}" ${GLMARK2_ARGS:-}
