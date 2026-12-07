#!/bin/bash
# launch.sh DEST USER API W H: the Red Eclipse benchmark scenario. A free-for-all deathmatch of 16 bots on one map; the local
# player is a TV spectator (the game's camera director): no input, no menus (mod/twb.cfg). Fixed size, vsync off, no frame cap,
# no sound, no network.
# Environment (set by twb): LD_PRELOAD (frame probe), LD_LIBRARY_PATH (Twilight's GL libraries on the Twilight target).
# Overrides for experiments: RE_MAP (default ennui), TWB_VCLOCK_STEP_NS (default 4000000 = 250 simulated fps; 0 = real time).
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}; W=${4:-1280}; H=${5:-720}
[ "$API" = gl ] || { echo "redeclipse: only api=gl" >&2; exit 2; }
# video path: SDL's offscreen driver (EGL pbuffer: Mesa radeonsi on the native target, Twilight's libEGL on the other)
export SDL_VIDEODRIVER=${SDL_VIDEODRIVER:-offscreen} SDL_AUDIODRIVER=dummy
export TWB_DISPLAY_W=$W TWB_DISPLAY_H=$H TWB_VCLOCK_STEP_NS=${TWB_VCLOCK_STEP_NS:-4000000} TWB_VCLOCK_FIXED_TIME=${TWB_VCLOCK_FIXED_TIME:-1790000000}
export LD_LIBRARY_PATH=$USER_DIR/lib:$DEST/bin/amd64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$USER_DIR/lib/libtwb_vclock.so:$USER_DIR/lib/libtwb_sdl_display.so
cd "$DEST"      # the game looks for config/version.cfg from the working directory
exec "$DEST/bin/amd64/redeclipse_linux" "-h$USER_DIR/home" "-dw$W" "-dh$H" -df0 "-xtwb_map=\"${RE_MAP:-ennui}\"; exec twb.cfg"
