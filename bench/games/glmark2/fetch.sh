#!/bin/bash
# fetch.sh [DEST]: glmark2 2023.01 (Ubuntu 26.04 "resolute" universe packages glmark2-x11 = the OpenGL 2.0 / GLX build, and
# glmark2-data = its models, textures and shaders). Nothing is installed: both .debs are downloaded from archive.ubuntu.com,
# verified against their pinned sha256 and UNPACKED with dpkg-deb -x into DEST (usr/bin/glmark2, usr/share/glmark2). The program needs
# libpng16, libjpeg8, libX11 and libGL, which the host has (libGL comes from LD_LIBRARY_PATH on the Twilight target).
# Idempotent: when DEST/.twb-fetched exists nothing is done. The .debs are cached in <parent of DEST>/.dl. Downloaded files are
# untrusted data: nothing from DEST is executed here.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/glmark2}
POOL=http://archive.ubuntu.com/ubuntu/pool/universe/g/glmark2
BIN=glmark2-x11_2023.01+dfsg-3_amd64.deb
BIN_SHA=d74fae09182d0dcb030228f600be1afe1c5211732b13245495c3155dc1e01559
DATA=glmark2-data_2023.01+dfsg-3_all.deb
DATA_SHA=3e2a79ae5874015d5ea36e4ce1aef73b234b15cc03ea97eb707b8201dcfd4718
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
command -v dpkg-deb >/dev/null || { echo "fetch: dpkg-deb is needed to unpack the packages" >&2; exit 1; }
parent=$(dirname "$DEST"); dl=$parent/.dl
mkdir -p "$dl"
get() { # NAME SHA
  local name=$1 sha=$2 f=$dl/$1
  if ! { [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; }; then
    for try in 1 2 3 4 5; do
      curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -o "$f" "$POOL/$name" && break
      echo "fetch: download of $name failed (try $try)" >&2; sleep 5
    done
    { [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; } || { echo "fetch: sha256 mismatch for $f (want $sha)" >&2; exit 1; }
  fi
}
get "$BIN" "$BIN_SHA"
get "$DATA" "$DATA_SHA"
rm -rf "$DEST"; mkdir -p "$DEST"
dpkg-deb -x "$dl/$BIN" "$DEST"
dpkg-deb -x "$dl/$DATA" "$DEST"
[ -x "$DEST/usr/bin/glmark2" ] && [ -d "$DEST/usr/share/glmark2/shaders" ] || { echo "fetch: unexpected package layout in $DEST" >&2; exit 1; }
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: glmark2 2023.01 unpacked in $DEST"
