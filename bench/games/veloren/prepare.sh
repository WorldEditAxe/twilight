#!/bin/bash
# prepare.sh DEST USER [API]: install the harness into the user directory USER (idempotent, resets the settings every time):
#   USER/ud/voxygen/settings.ron   mod/settings.ron.in: 1280x720 window, vsync off (present mode Immediate), no frame cap, audio output off,
#                                  no disclaimer, no Discord, server 127.0.0.1 / user "twbbench"; terrain view distance VELOREN_VIEW (default 16)
#   USER/ud/voxygen/profile.ron    the default profile with the tutorial hints off
#   USER/ud/singleplayer_worlds/   one world "twb" with the fixed seed VELOREN_SEED (default 1), created fresh every time (no saved character)
# DEST (the unpacked game) is not modified. The game reads the settings from VELOREN_USERDATA (set in launch.sh).
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}; API=${3:-vk}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/veloren-voxygen" ] || { echo "prepare: $DEST has no veloren-voxygen (run fetch.sh)" >&2; exit 1; }
[ "$API" = vk ] || { echo "prepare: veloren is a Vulkan (wgpu) game: --api vk only" >&2; exit 2; }
mkdir -p "$USER_DIR/ud/voxygen" "$USER_DIR/home" "$USER_DIR/screenshots"
sed -e "s|@W@|${TWB_W:-1280}|" -e "s|@H@|${TWB_H:-720}|" -e "s|@VIEW@|${VELOREN_VIEW:-16}|" -e "s|@USER@|$USER_DIR|" \
  "$here/mod/settings.ron.in" > "$USER_DIR/ud/voxygen/settings.ron"
cp "$here/mod/profile.ron.in" "$USER_DIR/ud/voxygen/profile.ron"
# The singleplayer menu lists the directories of singleplayer_worlds that have a meta.ron; the server fills in the rest (settings, map,
# the database of characters) when the world is played. A fresh directory every time: no character from an earlier run.
rm -rf "$USER_DIR/ud/singleplayer_worlds"
mkdir -p "$USER_DIR/ud/singleplayer_worlds/world-twb"
printf '(\n    version: 2,\n    name: "twb",\n    gen_opts: None,\n    seed: %s,\n    day_length: 30.0,\n)\n' "${VELOREN_SEED:-1}" \
  > "$USER_DIR/ud/singleplayer_worlds/world-twb/meta.ron"
echo "prepare: veloren user dir $USER_DIR ready"
