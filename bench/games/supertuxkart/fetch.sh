#!/bin/bash
# fetch.sh [DEST]: download SuperTuxKart 1.5 (official GitHub release, Linux x86_64), verify its sha256, unpack into DEST.
# Idempotent: when DEST/.twb-fetched exists nothing is done. The archive is cached in <parent of DEST>/.dl (verified every time,
# kept for a re-fetch). Downloaded files are untrusted data: nothing from DEST is executed here.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/supertuxkart}
URL=https://github.com/supertuxkart/stk-code/releases/download/1.5/SuperTuxKart-1.5-linux-x86_64.tar.gz
SHA256=57090b6c2163eb691f20104ae9712204acbb4e8341059dee0a5ff5315efc401b
NAME=SuperTuxKart-1.5-linux-x86_64.tar.gz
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
tar -xzf "$f" -C "$DEST" --strip-components=1
[ -x "$DEST/bin/supertuxkart" ] || { echo "fetch: no bin/supertuxkart in the archive" >&2; exit 1; }
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: SuperTuxKart 1.5 unpacked in $DEST"
