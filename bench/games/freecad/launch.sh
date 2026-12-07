#!/bin/bash
# launch.sh DEST USER API W H: the FreeCAD benchmark scenario (see README.md). FreeCAD's GUI starts on the shared Xvfb, opens
# the bundled EngineBlock.FCStd and a startup macro (mod/bench.py, copied to USER by prepare.sh) orbits the camera around it as
# fast as the program can render. No menus, no input, no network.
# Environment (set by twb): LD_PRELOAD (frame probe), LD_LIBRARY_PATH (Twilight's GL libraries on the Twilight target), DISPLAY.
# Overrides for experiments: TWB_FC_SCENE (see bench.py), TWB_GLX_VERBOSE=1 (the GLX shim logs), TWB_FC_VERBOSE=1 (the macro logs).
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}; W=${4:-1280}; H=${5:-720}
[ "$API" = gl ] || { echo "freecad: only api=gl (FreeCAD's 3D view is Coin3D on OpenGL)" >&2; exit 2; }
# user data of this run: FreeCAD's config / data / cache directories, everything under USER (twb rebuilds USER before every run)
export HOME=$USER_DIR/home XDG_CONFIG_HOME=$USER_DIR/home/.config XDG_DATA_HOME=$USER_DIR/home/.local/share XDG_CACHE_HOME=$USER_DIR/home/.cache
export FREECAD_USER_HOME=$USER_DIR/home FREECAD_USER_DATA=$USER_DIR/home/data FREECAD_USER_TEMP=$USER_DIR/home/tmp
# what AppRun of the AppImage sets (the binaries find their libraries through their rpath)
export PYTHONHOME=$DEST/usr PATH_TO_FREECAD_LIBDIR=$DEST/usr/lib PYTHONNOUSERSITE=1
export FONTCONFIG_FILE=/etc/fonts/fonts.conf FONTCONFIG_PATH=/etc/fonts
# video path: Qt's xcb platform on the shared Xvfb (a real X window for input, size and the parent handle) with its GLX
# integration; the GLX calls land in the EGL pbuffer shim (mod/glx2egl.c, built by prepare.sh), so no GLX-capable X server is needed
# and nothing is presented to X: the host's EGL on the native target, Twilight's libEGL on the other. LD_PRELOAD order: the gate
# (mod/gate.c: the probe sees no frame until the macro opens it), the probe, the shim.
export QT_QPA_PLATFORM=xcb QT_XCB_GL_INTEGRATION=xcb_glx QT_QPA_PLATFORMTHEME= QT_AUTO_SCREEN_SCALE_FACTOR=0 QT_SCALE_FACTOR=1
export QT_ENABLE_HIGHDPI_SCALING=0 QT_LOGGING_RULES="${QT_LOGGING_RULES:-*.debug=false;qt.qpa.*=false}"
export TWB_DISPLAY_W=$W TWB_DISPLAY_H=$H
export TWB_GLX_SHIM=$USER_DIR/lib/libtwb_glx2egl.so
export LD_PRELOAD=$USER_DIR/lib/libtwb_gate.so${LD_PRELOAD:+:$LD_PRELOAD}:$TWB_GLX_SHIM
[ -n "${TWB_OUT:-}" ] && rm -f "$TWB_OUT.marks"   # (the shim appends the context marks there)
cd "$USER_DIR"
exec "$DEST/usr/bin/freecad" -u "$USER_DIR/user.cfg" -s "$USER_DIR/system.cfg" "$USER_DIR/bench.py"
