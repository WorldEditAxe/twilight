#!/bin/bash
# launch.sh DEST USER API W H: the Unvanquished benchmark scenario. Map plat23 with 8 bots per team, the local client is a
# spectator that follows the bots (the game's own follow camera): no input, no menus. Fixed size, vsync off, no frame cap,
# no sound, no network (-noforward: no other instance gets the commands).
# Environment (set by twb): LD_PRELOAD (frame probe), LD_LIBRARY_PATH (Twilight's GL libraries on the Twilight target).
# Overrides for experiments: UNV_MAP (default plat23), TWB_VCLOCK_STEP_NS (default 8333333; 0 = real time).
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}; W=${4:-1280}; H=${5:-720}
[ "$API" = gl ] || { echo "unvanquished: only api=gl" >&2; exit 2; }
# video path: SDL 3's offscreen driver, which is linked into the daemon binary (EGL pbuffer; Mesa radeonsi native, Twilight's libEGL on the other target)
export SDL_VIDEODRIVER=${SDL_VIDEODRIVER:-offscreen} SDL_AUDIODRIVER=dummy
export TWB_DISPLAY_W=$W TWB_DISPLAY_H=$H TWB_VCLOCK_STEP_NS=${TWB_VCLOCK_STEP_NS:-8333333} TWB_VCLOCK_FIXED_TIME=${TWB_VCLOCK_FIXED_TIME:-1790000000}
# the daemon's SDL 3 gets eglSwapBuffers with dlsym(handle, ...), which bypasses symbol interposition: libtwb_dlsym.so answers those
# lookups with the probe's / the clock's hooks
export LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$USER_DIR/lib/libtwb_vclock.so:$USER_DIR/lib/libtwb_dlsym.so
cd "$DEST"
exec "$DEST/daemon" -noforward -nocrashhandler -homepath "$USER_DIR/home" -libpath "$DEST" -pakpath "$DEST/pkg" \
  -set common.framerate.max 0 -set r_swapInterval 0 -set r_fullscreen 0 -set r_mode -1 -set r_customwidth "$W" -set r_customheight "$H" \
  -set audio.volume.master 0 -set g_bot_defaultFill 8 +devmap "${UNV_MAP:-plat23}" +delay 600f follownext
