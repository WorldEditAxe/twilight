#!/bin/bash
# launch.sh DEST USER API W H: exec Stunt Rally 3 on the benchmark scenario (see README.md). GL only: the Linux release has no
# Vulkan render system. The environment (driver, probe) is set by the caller.
set -eu
# Twilight's persistent Dawn cache (compiled pipelines, see bench/README.md) lives in $XDG_CACHE_HOME or $HOME/.cache; this script moves both into
# the per-run user dir, which twb deletes before every run, so the cache would be cold every time. Keep it where it was (twb may set it itself).
export TWILIGHT_DAWN_CACHE_DIR=${TWILIGHT_DAWN_CACHE_DIR:-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/twilight/dawn}
DEST=$1 USER_DIR=$2 API=$3 W=${4:-1280} H=${5:-720}
[ "$API" = gl ] || { echo "stuntrally3: only --api gl (the Linux release ships RenderSystem_GL3Plus only)" >&2; exit 2; }
export XDG_CONFIG_HOME=$USER_DIR/config XDG_CACHE_HOME=$USER_DIR/cache XDG_DATA_HOME=$USER_DIR/data
export SDL_AUDIODRIVER=${SDL_AUDIODRIVER:-dummy}
# Ogre-Next's GL3+ plugin wants an X11 window with a GLX context: a real SDL x11 window on the Xvfb of the caller (DISPLAY), the GLX
# calls land in the EGL pbuffer shim; the offscreen driver twb sets for other OpenGL games cannot give Ogre a parent window handle
export SDL_VIDEODRIVER=x11
export LD_LIBRARY_PATH=$DEST/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# GLX on EGL (mod/glx2egl.c, built by prepare.sh): after the probe in LD_PRELOAD, so the probe sees glXSwapBuffers first
export LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$USER_DIR/lib/libtwb_glx2egl.so
cd "$DEST"
exec "$DEST/bin/Release/stuntrally3"
