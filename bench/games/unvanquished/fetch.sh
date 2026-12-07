#!/bin/bash
# fetch.sh [DEST]: download Unvanquished 0.56.2 (official GitHub release zip: engine for Linux amd64 + game packages), verify its
# sha256 (and the release's own sha512), unpack into DEST (outer zip, then linux-amd64.zip into the same directory).
# Idempotent: when DEST/.twb-fetched exists nothing is done. The archive is cached in <parent of DEST>/.dl. Downloaded files
# are untrusted data: nothing from DEST is executed here.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/unvanquished}
VER=0.56.2
NAME=unvanquished_$VER.zip
URL=https://github.com/Unvanquished/Unvanquished/releases/download/v$VER/$NAME
SHA256=81a82712e774a9c11bbe4ad9e34fc6eca0ec92e69a72cb2a9f320fadf5db66ff
SHA512=4d453e2991f433fe49aa0f767c842298dc71691640beb4d905ef9984fb9cdc08078dd037bdb35662800c9546dcf1234453a850f1164ca42e2521474c1fa70830
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
parent=$(dirname "$DEST"); dl=$parent/.dl
mkdir -p "$dl"
f=$dl/$NAME
check() { [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$SHA256" ] && [ "$(sha512sum "$f" | cut -d' ' -f1)" = "$SHA512" ]; }
if ! check; then
  for try in 1 2 3 4 5; do
    curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$URL" && break
    echo "fetch: download failed (try $try)" >&2; sleep 5
  done
  check || { echo "fetch: checksum mismatch for $f" >&2; exit 1; }
fi
rm -rf "$DEST"; mkdir -p "$DEST"
scratch=$(mktemp -d "$parent/.unv-x.XXXXXX"); trap 'rm -rf "$scratch"' EXIT
unzip -q "$f" -d "$scratch"
mv "$scratch/unvanquished_$VER"/* "$DEST/"
unzip -q -o "$DEST/linux-amd64.zip" -d "$DEST"
[ -x "$DEST/daemon" ] || [ -x "$DEST/daemonded" ] || { echo "fetch: no daemon binary after unpacking linux-amd64.zip" >&2; ls "$DEST" >&2; exit 1; }
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: Unvanquished $VER unpacked in $DEST"
