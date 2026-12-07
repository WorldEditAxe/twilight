#!/bin/bash
# prepare.sh DEST USER: install the harness into the user directory USER (idempotent, resets the config every time):
#   USER/config-0.10/config.xml   mod/config.xml: max graphics, 1280x720, vsync off, no fps cap, audio off
#   USER/lib/libtwb_vclock.so     frame-locked game clock (mod/vclock.c)
#   USER/lib/libtwb_sdl_display.so  SDL reports a display at least W x H, so the offscreen window keeps its size
# DEST (the unpacked game) is not modified.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/bin/supertuxkart" ] || { echo "prepare: $DEST has no bin/supertuxkart (run fetch.sh)" >&2; exit 1; }
mkdir -p "$USER_DIR/config-0.10" "$USER_DIR/lib" "$USER_DIR/cache"
cp "$here/mod/config.xml" "$USER_DIR/config-0.10/config.xml"
for m in vclock sdl_display; do
  if [ ! -e "$USER_DIR/lib/libtwb_$m.so" ] || [ "$here/mod/$m.c" -nt "$USER_DIR/lib/libtwb_$m.so" ]; then
    cc -O2 -Wall -shared -fPIC -o "$USER_DIR/lib/libtwb_$m.so.tmp" "$here/mod/$m.c" -ldl
    mv "$USER_DIR/lib/libtwb_$m.so.tmp" "$USER_DIR/lib/libtwb_$m.so"
  fi
done
echo "prepare: supertuxkart user dir $USER_DIR ready"
