#!/bin/bash
# fetch.sh [DEST]: download the FreeCAD 1.1.4 AppImage (official GitHub release, x86_64, conda build: Qt 6.8.3, Coin3D 4.0.3,
# Python 3.11), verify its sha256, unpack the AppImage's squashfs into DEST (no FUSE, and the AppImage runtime is not run: the
# squashfs starts right after the runtime's ELF image, whose end is read from its header), and take out the bundled OpenGL
# dispatch libraries (below). Idempotent: when DEST/.twb-fetched exists nothing is done. The archive is cached in
# <parent of DEST>/.dl. Downloaded files are untrusted data: nothing from DEST is executed here.
#
# The bundled libGL / libGLX / libGLdispatch / libOpenGL / libEGL (conda's libglvnd) are deleted from DEST/usr/lib. The binaries
# find their libraries through DT_RPATH, which is searched before LD_LIBRARY_PATH, so as shipped the app would always use its
# own libglvnd and never Twilight's libGL / libEGL (and, on the native target, a glvnd that is not the host's would not find the
# host's vendor libraries). Without them the dynamic linker takes libGL.so.1 and friends from LD_LIBRARY_PATH (Twilight) or from
# the host (native): this is also what the AppImage project's own exclude list does for these libraries.
set -eu
DEST=${1:-${TWB_GAMES:-/home/agent/twb-games}/freecad}
VER=1.1.4
NAME=FreeCAD_$VER-Linux-x86_64-py311.AppImage
URL=https://github.com/FreeCAD/FreeCAD/releases/download/$VER/$NAME
SHA256=f6dc6ba676e5ac96a565ebc8d657232f94c6158e85b4352141bd1a46f6b43434
[ -e "$DEST/.twb-fetched" ] && { echo "fetch: $DEST is already fetched"; exit 0; }
command -v unsquashfs >/dev/null || { echo "fetch: unsquashfs (squashfs-tools) is needed to unpack the AppImage" >&2; exit 1; }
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
# the offset of the squashfs: the end of the runtime's ELF image = section header table offset + entry size * count
off=$(python3 -I -c '
import struct, sys
with open(sys.argv[1], "rb") as fh:
    h = fh.read(64)
assert h[:4] == b"\x7fELF" and h[4] == 2, "not an ELF64 file"
shoff = struct.unpack("<Q", h[0x28:0x30])[0]
shentsize, shnum = struct.unpack("<HH", h[0x3A:0x3E])
print(shoff + shentsize * shnum)' "$f")
scratch=$(mktemp -d "$parent/.fc-x.XXXXXX"); trap 'rm -rf "$scratch"' EXIT
unsquashfs -no-progress -o "$off" -d "$scratch/root" "$f" >/dev/null
[ -x "$scratch/root/usr/bin/freecad" ] || { echo "fetch: no usr/bin/freecad in the AppImage (offset $off)" >&2; exit 1; }
rm -rf "$DEST"; mkdir -p "$DEST"
mv "$scratch/root"/* "$DEST/"
cd "$DEST/usr/lib"
rm -f libGL.so libGL.so.1* libGLX.so libGLX.so.0* libGLdispatch.so* libOpenGL.so libOpenGL.so.0* libEGL.so libEGL.so.1*
[ -f "$DEST/usr/share/examples/EngineBlock.FCStd" ] || { echo "fetch: the example models are missing in $DEST" >&2; exit 1; }
date -u +%FT%TZ > "$DEST/.twb-fetched"
echo "fetch: FreeCAD $VER unpacked in $DEST"
