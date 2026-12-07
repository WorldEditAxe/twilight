#!/bin/bash
# Builds Twilight's desktop libGL.so.1 (OpenGL 4.6 / EGL on Dawn) and its GPU process, and gives the library the names
# programs link against (libEGL.so.1, ...), all in <twilight>/target/release, which is where the Makefile's
# raytracer-twilight looks (TWILIGHT_LIB). Needs Dawn: build-dawn.sh, or DAWN_DIR=<a Dawn install: lib/ and include/>.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tw=$(cd "$here/../.." && pwd)
repo=$(cd "$tw/.." && pwd)
export DAWN_DIR=${DAWN_DIR:-$repo/build/scratch-dawn/install}
if [ ! -e "$DAWN_DIR/lib/libwebgpu_dawn.so" ]; then
    echo "no Dawn in $DAWN_DIR (lib/libwebgpu_dawn.so): run build-dawn.sh first" >&2
    exit 2
fi
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$tw/target}
export TMPDIR=${TMPDIR:-$repo/build/scratch-dawn/tmp}
mkdir -p "$TMPDIR"
cd "$tw"
cargo build --release -p platform-desktop -p gpu-remote
rel=$CARGO_TARGET_DIR/release
cp "$rel/libGL.so" "$rel/libGL.so.1"
for l in libEGL.so.1 libEGL.so libOpenGL.so.0 libOpenGL.so libGLESv2.so.2 libGLESv2.so libGLX.so.0 libGLX.so libGL.so; do
    ln -sf libGL.so.1 "$rel/$l"
done
ls -la "$rel"/libGL.so.1 "$rel"/libEGL.so.1 "$rel"/twilight-gpu
