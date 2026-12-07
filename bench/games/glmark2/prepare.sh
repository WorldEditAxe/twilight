#!/bin/bash
# prepare.sh DEST USER: install the harness into the user directory USER (idempotent):
#   USER/lib/libtwb_glx2egl.so   GLX-on-EGL shim (mod/glx2egl.c), preloaded by launch.sh
#   USER/scenes.txt              the scene list (mod/scenes.txt)
# DEST (the unpacked packages) is not modified.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/usr/bin/glmark2" ] || { echo "prepare: $DEST has no usr/bin/glmark2 (run fetch.sh)" >&2; exit 1; }
mkdir -p "$USER_DIR/lib" "$USER_DIR/home/.cache"
if [ ! -e "$USER_DIR/lib/libtwb_glx2egl.so" ] || [ "$here/mod/glx2egl.c" -nt "$USER_DIR/lib/libtwb_glx2egl.so" ]; then
  cc -O2 -fPIC -shared -Wall -o "$USER_DIR/lib/libtwb_glx2egl.so.tmp" "$here/mod/glx2egl.c" -ldl -lpthread
  mv "$USER_DIR/lib/libtwb_glx2egl.so.tmp" "$USER_DIR/lib/libtwb_glx2egl.so"
fi
cp "$here/mod/scenes.txt" "$USER_DIR/scenes.txt"
echo "prepare: glmark2 user dir $USER_DIR ready"
