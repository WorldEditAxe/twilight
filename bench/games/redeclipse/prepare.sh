#!/bin/bash
# prepare.sh DEST USER: install the harness into the user directory USER (idempotent, resets the config every time):
#   USER/home/config.cfg, USER/home/twb.cfg   mod/config.cfg (persistent options before the UI starts), mod/twb.cfg (the scenario)
#   USER/lib/libSDL2_mixer-2.0.so.0           silent stub of the SDL2_mixer library the 2019 binary links (mod/sdl_mixer_stub.c)
#   USER/lib/libtwb_vclock.so                 frame-locked game clock (mod/vclock.c)
#   USER/lib/libtwb_sdl_display.so            SDL reports a display of at least W x H, refresh 60 (mod/sdl_display.c)
# DEST (the unpacked game) is not modified.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/bin/amd64/redeclipse_linux" ] || { echo "prepare: $DEST has no bin/amd64/redeclipse_linux (run fetch.sh)" >&2; exit 1; }
[ -e "$DEST/bin/amd64/libSDL2_image-2.0.so.0" ] || { echo "prepare: $DEST lacks libSDL2_image-2.0.so.0 (run fetch.sh)" >&2; exit 1; }
mkdir -p "$USER_DIR/home" "$USER_DIR/lib"
rm -f "$USER_DIR/home/config.cfg" "$USER_DIR/home/log.txt"
cp "$here/mod/config.cfg" "$here/mod/twb.cfg" "$USER_DIR/home/"
build() { # build OUT SOURCE [extra cc flags]
  out=$1 src=$2; shift 2
  if [ ! -e "$USER_DIR/lib/$out" ] || [ "$src" -nt "$USER_DIR/lib/$out" ]; then
    cc -O2 -Wall -shared -fPIC "$@" -o "$USER_DIR/lib/$out.tmp" "$src"
    mv "$USER_DIR/lib/$out.tmp" "$USER_DIR/lib/$out"
  fi
}
build libSDL2_mixer-2.0.so.0 "$here/mod/sdl_mixer_stub.c" -Wl,-soname,libSDL2_mixer-2.0.so.0
build libtwb_vclock.so "$here/mod/vclock.c" -ldl
build libtwb_sdl_display.so "$here/mod/sdl_display.c" -ldl
echo "prepare: redeclipse user dir $USER_DIR ready"
