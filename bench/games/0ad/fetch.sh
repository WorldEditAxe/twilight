#!/bin/bash
# fetch.sh [DEST]: download 0 A.D. 0.28.0 (official release, x86_64 AppImage from releases.wildfiregames.com), verify its sha256
# (the one the project publishes next to it) and unpack it into DEST WITHOUT running it: the squashfs image that follows the ELF
# runtime is read with unsquashfs at the offset computed from the ELF header (python3 -I), nothing from the download is executed.
# Idempotent: when DEST/.twb-fetched exists nothing is done. The AppImage (1.8 GB) is kept in DEST.download so that an interrupted
# download resumes; it is removed after the unpack unless TWB_KEEP_DOWNLOAD=1.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/0ad}
URL=https://releases.wildfiregames.com/0ad-0.28.0-x86_64.AppImage
SHA256=869dd85adcb4e02b7dc8f76853a20003b1c50e328fc43b3a12336f33570add18   # = 0ad-0.28.0-x86_64.AppImage.sha256sum of the project
NAME=0ad-0.28.0-x86_64.AppImage
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
command -v unsquashfs >/dev/null || { echo "fetch: unsquashfs is needed (squashfs-tools)" >&2; exit 1; }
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
# offset of the squashfs image = end of the ELF (section headers table)
off=$(python3 -I - "$f" <<'PY'
import struct, sys
with open(sys.argv[1], "rb") as fh:
    h = fh.read(64)
assert h[:4] == b"\x7fELF" and h[4] == 2, "not a 64-bit ELF"
shoff = struct.unpack_from("<Q", h, 0x28)[0]
shentsize, shnum = struct.unpack_from("<HH", h, 0x3A)
print(shoff + shentsize * shnum)
PY
)
rm -rf "$DEST"
unsquashfs -q -o "$off" -d "$DEST" "$f" >/dev/null
[ -x "$DEST/usr/bin/pyrogenesis" ] || [ -x "$DEST/AppRun" ] || { echo "fetch: no pyrogenesis / AppRun in the image" >&2; exit 1; }
[ "${TWB_KEEP_DOWNLOAD:-0}" = 1 ] || rm -rf "$dl"
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: 0 A.D. 0.28.0 unpacked in $DEST"
