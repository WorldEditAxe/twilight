#!/bin/bash
# prepare.sh DEST USER [API]: install the harness into the user directory USER (idempotent, resets the config every time):
#   USER/config/0ad/config/user.cfg   mod/user.cfg.in: 1280x720, vsync off, no frame cap, high graphics, no splash screen, audio off
#   USER/lib/libtwb_sdl_display.so    SDL reports a display at least W x H, so the offscreen window keeps its size; the game's crash dialog (xmessage) ends at once (mod/sdl_display.c)
# API gl|vk selects the renderer backend of the game. Environment: TWB_W, TWB_H (default 1280x720), AD_AA (antialiasing, default
# msaa4), AD_SCALE (renderer.scale, default 1.0), AD_ZOOM (camera distance, default 300),
# AD_VK_NODI (default true: renderer.backend.vulkan.disabledescriptorindexing, the game's own path without the 16384-element texture arrays, on both targets; false = the default path of the game). DEST (the unpacked game) is not modified.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/usr/bin/pyrogenesis" ] || { echo "prepare: $DEST has no usr/bin/pyrogenesis (run fetch.sh)" >&2; exit 1; }
case "$API" in gl) BACKEND=gl;; vk) BACKEND=vulkan;; *) echo "prepare: api must be gl or vk" >&2; exit 2;; esac
mkdir -p "$USER_DIR/config/0ad/config" "$USER_DIR/data/0ad" "$USER_DIR/lib"
sed -e "s|@W@|${TWB_W:-1280}|" -e "s|@H@|${TWB_H:-720}|" -e "s|@BACKEND@|$BACKEND|" -e "s|@AA@|${AD_AA:-msaa4}|" \
    -e "s|@NODI@|${AD_VK_NODI:-true}|" -e "s|@SCALE@|${AD_SCALE:-1.0}|" -e "s|@ZOOM@|${AD_ZOOM:-300.0}|" "$here/mod/user.cfg.in" > "$USER_DIR/config/0ad/config/user.cfg"
if [ ! -e "$USER_DIR/lib/libtwb_sdl_display.so" ] || [ "$here/mod/sdl_display.c" -nt "$USER_DIR/lib/libtwb_sdl_display.so" ]; then
  cc -O2 -Wall -shared -fPIC -o "$USER_DIR/lib/libtwb_sdl_display.so.tmp" "$here/mod/sdl_display.c" -ldl
  mv "$USER_DIR/lib/libtwb_sdl_display.so.tmp" "$USER_DIR/lib/libtwb_sdl_display.so"
fi
echo "prepare: 0ad user dir $USER_DIR ready (backend $BACKEND)"
