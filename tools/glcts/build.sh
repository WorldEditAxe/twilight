#!/bin/sh
# Builds glcts (VK-GL-CTS) in one of two configurations.
# Usage: tools/glcts/build.sh [--stock] <VK-GL-CTS checkout> [build dir] [parallel jobs]
#   (default)  target "wgpu": the twilight RPC bridge platform (TS engine through server.mjs) plus the dlopen platform
#              for the Rust engine (TWILIGHT_GLCTS_ENGINE=rust); build dir default <CTS>/build-wgpu.
#   --stock    target "wgpu-stock": the CTS's standard EGL surfaceless / pbuffer platform, no twilight code in the
#              binary. It runs on whatever libEGL.so.1 / libGLESv2.so.2 the dynamic loader finds (the Rust libraries
#              through LD_LIBRARY_PATH, or the glvnd vendor selection); build dir default <CTS>/build-stock.
#              Needs the EGL / GLES2 / GLES3 headers and libraries (on the build server: run inside ~/hosttools/enter).
# The checkout needs its external sources: python3 external/fetch_sources.py
set -e
TARGET=wgpu
EXTRA=
DIR=target
if [ "$1" = "--stock" ]; then
  TARGET=wgpu-stock
  EXTRA=-DGLES_ALLOW_DIRECT_LINK=ON
  DIR=target-stock
  shift
fi
CTS=$(cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$TARGET" = wgpu ]; then DEFBUILD=$CTS/build-wgpu; else DEFBUILD=$CTS/build-stock; fi
BUILD=${2:-$DEFBUILD}
JOBS=${3:-$(nproc)}

# Install the target (a symlink keeps it in sync with this repository).
if [ ! -e "$CTS/targets/$TARGET" ]; then
  ln -s "$HERE/$DIR" "$CTS/targets/$TARGET"
fi

mkdir -p "$BUILD"
cd "$BUILD"
if [ ! -f CMakeCache.txt ]; then
  cmake "$CTS" -DDEQP_TARGET=$TARGET $EXTRA -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
fi
cmake --build . --target glcts -j "$JOBS"
echo "glcts: $BUILD/external/openglcts/modules/glcts"
