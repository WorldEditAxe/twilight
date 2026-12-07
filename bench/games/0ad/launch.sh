#!/bin/bash
# launch.sh DEST USER API W H: the 0 A.D. benchmark scenario. A skirmish map starts by itself (-autostart): player 1 is the local
# player and stays idle at its base, the other players are PetraBot AIs (fixed map seed 0, fixed AI seed 0, fixed civilisations).
# The camera is the game's start camera on player 1's base, zoomed out by the user.cfg of prepare.sh. No menu, no audio, no network.
# Environment (set by twb): LD_PRELOAD (frame probe), LD_LIBRARY_PATH (Twilight's GL libraries), SDL_VIDEODRIVER=offscreen and
# SDL_DYNAMIC_API (--api gl: the game's bundled SDL 2.0 is replaced by a newer one that has the offscreen GL driver), the Vulkan
# layer variables (--api vk). Overrides for experiments:
#   AD_MAP      map, default skirmishes/obedska_bog_4p (TYPEDIR/NAME as for -autostart; random maps get AD_SIZE and AD_PLAYERS)
#   AD_PLAYERS  number of players (default: from the map name, NNp); players 2..N are AIs
#   AD_EXTRA    more game arguments
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-gl}; W=${4:-1280}; H=${5:-720}
case "$API" in gl|vk) ;; *) echo "0ad: api must be gl or vk, not $API" >&2; exit 2;; esac
MAP=${AD_MAP:-skirmishes/obedska_bog_4p}
PLAYERS=${AD_PLAYERS:-}
if [ -z "$PLAYERS" ]; then
  PLAYERS=$(printf '%s' "$MAP" | sed -n 's/.*_\([0-9]\)p$/\1/p'); PLAYERS=${PLAYERS:-4}
fi
export XDG_CONFIG_HOME=$USER_DIR/config XDG_DATA_HOME=$USER_DIR/data XDG_STATE_HOME=$USER_DIR/state
# the compiled-XML cache of the game (a minute of work on a first start) is kept next to the game, not in the user directory that twb recreates
export XDG_CACHE_HOME=${TWB_0AD_CACHE:-$DEST.cache}
mkdir -p "$XDG_CACHE_HOME"
export SDL_AUDIODRIVER=dummy ALSOFT_DRIVERS=null
export TWB_DISPLAY_W=$W TWB_DISPLAY_H=$H
export LD_LIBRARY_PATH=$DEST/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# (gl: the display size and WM info wrappers; both APIs: the crash dialog of the game, xmessage, does not wait for a click)
export LD_PRELOAD=${LD_PRELOAD:+$LD_PRELOAD:}$USER_DIR/lib/libtwb_sdl_display.so
args=(-quickstart -nosound "-autostart=$MAP" -autostart-seed=0 -autostart-aiseed=0 -autostart-victory=endless)
civs=(athen mace rome pers cart iber spart gaul)
for ((p = 1; p <= PLAYERS; p++)); do
  args+=("-autostart-civ=$p:${civs[$(( (p - 1) % ${#civs[@]} ))]}")
  [ "$p" -gt 1 ] && args+=("-autostart-ai=$p:petra" "-autostart-aidiff=$p:3")
done
case "$MAP" in random/*) args+=("-autostart-size=${AD_SIZE:-256}" "-autostart-players=$PLAYERS");; esac
cd "$DEST/usr/bin"
# shellcheck disable=SC2086
exec ./pyrogenesis "${args[@]}" ${AD_EXTRA:-}
