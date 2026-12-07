#!/bin/bash
# fetch.sh [DEST]: download Red Eclipse 2.0.0 (official GitHub release, "nix" = Linux tarball), verify its sha256, unpack into DEST.
# Idempotent: when DEST/.twb-fetched exists nothing is done. The archive is cached in <parent of DEST>/.dl (verified every time,
# kept for a re-fetch). Downloaded files are untrusted data: nothing from DEST is executed here.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/redeclipse}
NAME=redeclipse_2.0.0_nix.tar.bz2
URL=https://github.com/redeclipse/base/releases/download/v2.0.0/$NAME
SHA256=b15c14214e4b86c232828b39d3531fa9217b41bc695892f10166aef746387190
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
parent=$(dirname "$DEST"); dl=$parent/.dl
mkdir -p "$dl"
f=$dl/$NAME
check() { [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$SHA256" ]; }
if ! check; then
  for try in 1 2 3 4 5; do
    curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$URL" && break
    echo "fetch: download failed (try $try)" >&2; sleep 5
  done
  check || { echo "fetch: sha256 mismatch for $f (want $SHA256)" >&2; exit 1; }
fi
rm -rf "$DEST"; mkdir -p "$DEST"
tar -xjf "$f" -C "$DEST" --strip-components=1
[ -x "$DEST/redeclipse.sh" ] || [ -d "$DEST/bin" ] || { echo "fetch: unexpected archive layout in $DEST" >&2; exit 1; }

# The 2019 binary needs libSDL2_image-2.0.so.0 (and libSDL2_mixer, replaced by a silent stub in prepare.sh), neither of which is
# on this workstation, and nothing can be installed. The Ubuntu 26.04 package of SDL2_image is downloaded, verified and UNPACKED
# (dpkg-deb -x, nothing is installed) and its library copied next to the game binary.
IMG_DEB=libsdl2-image-2.0-0_2.8.8+dfsg-2_amd64.deb
IMG_URL=http://archive.ubuntu.com/ubuntu/pool/universe/libs/libsdl2-image/$IMG_DEB
IMG_SHA256=5bd0504c2578e65b33c58c23ecfb9cff75fb7f227f6f0802d80a66e2611f641f
d=$dl/$IMG_DEB
imgcheck() { [ -f "$d" ] && [ "$(sha256sum "$d" | cut -d' ' -f1)" = "$IMG_SHA256" ]; }
if ! imgcheck; then
  curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -o "$d" "$IMG_URL"
  imgcheck || { echo "fetch: sha256 mismatch for $d" >&2; exit 1; }
fi
x=$(mktemp -d "$parent/.re-img.XXXXXX"); trap 'rm -rf "$x"' EXIT
dpkg-deb -x "$d" "$x"
cp -L "$x"/usr/lib/x86_64-linux-gnu/libSDL2_image-2.0.so.0 "$DEST/bin/amd64/libSDL2_image-2.0.so.0"
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: Red Eclipse 2.0.0 unpacked in $DEST"
