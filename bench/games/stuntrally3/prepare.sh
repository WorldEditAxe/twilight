#!/bin/bash
# prepare.sh DEST USER: install the harness mod of the Stunt Rally 3 benchmark. Idempotent; DEST (the unpacked game) is not modified.
#   USER/config/stuntrally3/{game.cfg,ogre.cfg}  the scenario and the graphics preset (mod/mkcfg.py)
#   USER/data/stuntrally3/                        the game's user data (replays, ghosts, records)
#   USER/lib/libtwb_glx2egl.so                    GLX-on-EGL shim (mod/glx2egl.c), preloaded by launch.sh
# Scenario options (environment): TWB_SR3_PRESET (graphics preset 0..7, default 4 Higher), TWB_SR3_TRACK, TWB_SR3_CAR,
# TWB_SR3_LAPS, TWB_SR3_SET (extra "section.key:value,..." for game.cfg).
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$USER_DIR/config/stuntrally3" "$USER_DIR/cache" "$USER_DIR/data/stuntrally3/replays" "$USER_DIR/lib"
if [ ! -e "$USER_DIR/lib/libtwb_glx2egl.so" ] || [ "$here/mod/glx2egl.c" -nt "$USER_DIR/lib/libtwb_glx2egl.so" ]; then
  gcc -O2 -fPIC -shared -Wall -o "$USER_DIR/lib/libtwb_glx2egl.so" "$here/mod/glx2egl.c" -ldl -lpthread
fi
python3 -I "$here/mod/mkcfg.py" "$DEST" "$USER_DIR/config/stuntrally3" \
  preset="${TWB_SR3_PRESET:-4}" track="${TWB_SR3_TRACK:-Jng13-Tropic}" car="${TWB_SR3_CAR:-HI}" laps="${TWB_SR3_LAPS:-2}" \
  set="${TWB_SR3_SET:-}"
[ -d "$here/mod/replays" ] && cp -f "$here"/mod/replays/*.rpl "$USER_DIR/data/stuntrally3/replays/" 2>/dev/null || true
echo "prepare: Stunt Rally 3 benchmark configured in $USER_DIR"
