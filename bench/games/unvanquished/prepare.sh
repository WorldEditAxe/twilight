#!/bin/bash
# prepare.sh DEST USER: install the harness into the home path USER (idempotent):
#   USER/lib/libtwb_vclock.so     frame-locked game clock (mod/vclock.c)
#   USER/lib/libtwb_dlsym.so      lets the probe and the clock see the swaps of the statically linked SDL 3 (mod/dlsym_hook.c)
# The scenario is on the command line of launch.sh. The game keeps its own state in USER/home (RSA keys, the GLSL cache); DEST (the
# unpacked game) is not modified.
set -eu
DEST=${1:?DEST}; USER_DIR=${2:?USER}
here=$(cd "$(dirname "$0")" && pwd)
[ -x "$DEST/daemon" ] || { echo "prepare: $DEST has no daemon (run fetch.sh)" >&2; exit 1; }
mkdir -p "$USER_DIR/home" "$USER_DIR/lib"
for m in vclock:vclock.c dlsym:dlsym_hook.c; do
  out=libtwb_${m%%:*}.so src=$here/mod/${m#*:}
  if [ ! -e "$USER_DIR/lib/$out" ] || [ "$src" -nt "$USER_DIR/lib/$out" ]; then
    cc -O2 -Wall -shared -fPIC -o "$USER_DIR/lib/$out.tmp" "$src" -ldl
    mv "$USER_DIR/lib/$out.tmp" "$USER_DIR/lib/$out"
  fi
done
echo "prepare: unvanquished home path $USER_DIR ready"
