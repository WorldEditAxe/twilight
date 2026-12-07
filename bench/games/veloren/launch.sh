#!/bin/bash
# launch.sh DEST USER API W H: run Veloren's client (veloren-voxygen) with the settings of prepare.sh. Vulkan only (wgpu on Vulkan).
# The environment (Vulkan driver or Twilight, the probe layer, DISPLAY) is set by the caller (twb).
#
# VELOREN_MODE=world (default) enter the world by itself: voxygen has no command-line way to start a game, so a small XTest driver
#                     (mod/xdrive.py, synthetic X input on $DISPLAY) clicks "Singleplayer", selects the world "twb" (fixed seed, made by
#                     prepare.sh), presses "Play" (the game starts its own server in-process and generates the world, about 7 s),
#                     waits for the log line "Client connected", clicks "Create new character", picks a random name with the dice
#                     button next to the name field (typed text does not reach the game through XTest), creates the character ("Create")
#                     and enters the world ("Enter World"). The character then stands at the spawn point and does not move; the
#                     frames after that are the scenario.
# VELOREN_MODE=menu  stay in the main menu (a UI scene that the game caps at 60 fps)
# VELOREN_STEPS overrides the driver script (xdrive steps separated by |, see mod/xdrive.py).
set -eu
# Twilight's persistent Dawn cache (compiled pipelines, see bench/README.md) lives in $XDG_CACHE_HOME or $HOME/.cache; this script moves both into
# the per-run user dir, which twb deletes before every run, so the cache would be cold every time. Keep it where it was (twb may set it itself).
export TWILIGHT_DAWN_CACHE_DIR=${TWILIGHT_DAWN_CACHE_DIR:-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/twilight/dawn}
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-vk}; W=${4:-1280}; H=${5:-720}
[ "$API" = vk ] || { echo "veloren: only --api vk (wgpu on Vulkan)" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
export HOME=$USER_DIR/home VELOREN_USERDATA=$USER_DIR/ud WGPU_BACKEND=vulkan
export RUST_LOG=${RUST_LOG:-warn,veloren_voxygen=info,veloren_server=info,veloren_client=info,veloren_world=info}
LOG=$USER_DIR/ud/voxygen/logs/$(date +%Y-%m-%d)_voxygen.log
if [ "${VELOREN_MODE:-world}" = world ]; then
  if [ -n "${VELOREN_STEPS:-}" ]; then IFS='|' read -ra steps <<< "$VELOREN_STEPS"   # steps separated by |
  else steps=("log:$LOG,Rgba16Float,60" wait:12 "click:$((W / 2)),$((H / 2 + 1))" wait:3   # main menu: Singleplayer
              click:150,108 wait:2 click:458,155                                                     # map list: the world "twb", Play
              "log:$LOG,Client connected,${VELOREN_LOAD_S:-90}" wait:4                              # world generated, character selection
              click:146,138 wait:3 click:513,685 wait:1 click:1222,701 wait:4 click:797,693); fi
  python3 -I "$here/mod/xdrive.py" "${steps[@]}" > "$USER_DIR/xdrive.log" 2>&1 &
fi
cd "$DEST"
exec "$DEST/veloren-voxygen"
