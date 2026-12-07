#!/bin/bash
# launch.sh DEST USER API W H: the SuperTuxKart benchmark scenario. AI-only profile race (all karts are driven by the AI,
# the camera follows one), track black_forest, 10 karts, expert difficulty, fixed seed, no menus, no audio, no network.
# Environment (set by twb): LD_PRELOAD (frame probe), LD_LIBRARY_PATH (Twilight's GL libraries on the Twilight target).
# Overrides for experiments: STK_TRACK, STK_KARTS, STK_EXTRA (more game arguments), TWB_VCLOCK_STEP_NS (default 8333333 =
# 120 simulated fps; 0 = real time).
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}; W=${4:-1280}; H=${5:-720}
[ "$API" = gl ] || { echo "supertuxkart: only api=gl exists (STK 1.5's Vulkan renderer is not used here)" >&2; exit 2; }
export SUPERTUXKART_DATADIR=$DEST SUPERTUXKART_ASSETS_DIR=$DEST/data/ SUPERTUXKART_SAVEDIR=$USER_DIR XDG_CACHE_HOME=$USER_DIR/cache
# video path: SDL's offscreen driver (an EGL pbuffer: Mesa radeonsi on the native target, Twilight's libEGL on the other)
export SDL_VIDEODRIVER=${SDL_VIDEODRIVER:-offscreen} SDL_AUDIODRIVER=dummy ALSOFT_DRIVERS=null
export TWB_DISPLAY_W=$W TWB_DISPLAY_H=$H TWB_VCLOCK_STEP_NS=${TWB_VCLOCK_STEP_NS:-8333333} TWB_VCLOCK_FIXED_TIME=${TWB_VCLOCK_FIXED_TIME:-1790000000}
export LD_LIBRARY_PATH=$DEST/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$USER_DIR/lib/libtwb_vclock.so:$USER_DIR/lib/libtwb_sdl_display.so
cd "$DEST"
exec "$DEST/bin/supertuxkart" -N --track="${STK_TRACK:-black_forest}" --numkarts="${STK_KARTS:-10}" --difficulty=2 \
  --profile-time=3600 --seed=1 --screensize="${W}x${H}" --log=2 ${STK_EXTRA:-}
