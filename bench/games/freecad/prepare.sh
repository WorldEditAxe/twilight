#!/bin/bash
# prepare.sh DEST USER: install the harness into the user directory USER (idempotent, resets the configuration every time):
#   USER/lib/libtwb_glx2egl.so   GLX-on-EGL shim (mod/glx2egl.c), preloaded by launch.sh
#   USER/lib/libtwb_gate.so      holds the probe back until the macro opens it (mod/gate.c)
#   USER/user.cfg, system.cfg    FreeCAD's parameter files (mod/user.cfg: no splash / start page / tips / update checks, ...)
#   USER/bench.py                the startup macro (mod/bench.py): opens the model, sizes the window, orbits the camera
#   USER/home/                   FreeCAD's HOME (config, data, cache, temp)
# DEST (the unpacked AppImage) is not modified.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/usr/bin/freecad" ] || { echo "prepare: $DEST has no usr/bin/freecad (run fetch.sh)" >&2; exit 1; }
mkdir -p "$USER_DIR/lib" "$USER_DIR/home/.config" "$USER_DIR/home/.local/share" "$USER_DIR/home/.cache" "$USER_DIR/home/data" "$USER_DIR/home/tmp"
for m in glx2egl:glx2egl.c gate:gate.c; do
  out=libtwb_${m%%:*}.so src=$here/mod/${m#*:}
  if [ ! -e "$USER_DIR/lib/$out" ] || [ "$src" -nt "$USER_DIR/lib/$out" ]; then
    cc -O2 -fPIC -shared -Wall -o "$USER_DIR/lib/$out.tmp" "$src" -ldl -lpthread
    mv "$USER_DIR/lib/$out.tmp" "$USER_DIR/lib/$out"
  fi
done
cp "$here/mod/user.cfg" "$USER_DIR/user.cfg"
printf '%s\n' "<?xml version='1.0' encoding='utf-8'?>" '<FCParameters><FCParamGroup Name="Root"/></FCParameters>' > "$USER_DIR/system.cfg"
cp "$here/mod/bench.py" "$USER_DIR/bench.py"
echo "prepare: freecad user dir $USER_DIR ready"
