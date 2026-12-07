#!/bin/bash
# fetch.sh [DEST]: download Stunt Rally 3.3 (official release, Linux binaries archive from SourceForge), verify its sha256, unpack
# into DEST. Idempotent: when DEST/.twb-fetched exists nothing is done. The archive (2.3 GB; the file is named .txz but is a gzip
# tar) is kept in DEST.download next to DEST so that an interrupted download resumes; it is removed after the unpack unless
# TWB_KEEP_DOWNLOAD=1. Downloaded files are untrusted data: nothing from DEST is executed here.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/stuntrally3}
URL=https://downloads.sourceforge.net/project/stuntrally/3.3/StuntRally-3.3-Linux.txz
SHA256=6a509094158c21d40ba9cfb7487c0d10763699dbf117a435daad9309cb326fbb   # computed on 2026-10-27 (2347819784 bytes)
NAME=StuntRally-3.3-Linux.txz
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
parent=$(dirname "$DEST"); mkdir -p "$parent"
dl=$DEST.download; mkdir -p "$dl"
f=$dl/$NAME
check() { [ -s "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$SHA256" ]; }
if ! check; then
  for try in 1 2 3 4 5; do
    curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 -C - -o "$f" "$URL" && break
    echo "fetch: download failed (try $try)" >&2; sleep 5
  done
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$SHA256" ] || { echo "fetch: sha256 mismatch: got $got, want $SHA256" >&2; exit 1; }
fi
rm -rf "$DEST"; mkdir -p "$DEST"
tar -xf "$f" -C "$DEST" --strip-components=1
[ -x "$DEST/stuntrally3.sh" ] || [ -f "$DEST/stuntrally3.sh" ] || { echo "fetch: no stuntrally3.sh in the archive" >&2; exit 1; }
[ "${TWB_KEEP_DOWNLOAD:-0}" = 1 ] || rm -rf "$dl"
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: Stunt Rally 3.3 unpacked in $DEST"
