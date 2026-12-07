#!/bin/bash
# Builds Dawn (the revision gpu-dawn's ffi.rs is generated from) as libwebgpu_dawn.so with only the Vulkan backend,
# and installs it where twilight's gpu-dawn crate looks: $DAWN_DIR/{lib,include} (default: <repo>/build/scratch-dawn/install).
#
#   ./build-dawn.sh            fetch (once), configure, build, install
#
# Scratch and logs stay under <repo>/build/scratch-dawn (never the host /tmp). JOBS (default 4) limits the compile
# parallelism: tint's translation units need about a gigabyte each, which is what limits an 8 GB workstation.
set -euo pipefail
REV=80ee0043018a51532ea0fa2e77496cc66634157e
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
root=$repo/build/scratch-dawn
src=$root/dawn
bld=$root/build
export DAWN_DIR=${DAWN_DIR:-$root/install}
export TMPDIR=$root/tmp
mkdir -p "$TMPDIR"

if [ ! -d "$src/.git" ]; then
    git init -q "$src"
    git -C "$src" remote add origin https://dawn.googlesource.com/dawn
fi
if [ "$(git -C "$src" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$REV" ]; then
    git -C "$src" fetch --depth 1 origin "$REV"
    git -C "$src" checkout -q FETCH_HEAD
fi

# Twilight's patches to Dawn (dawn-patches/*.patch, in order), applied once.
for p in "$here"/dawn-patches/*.patch; do
    [ -e "$p" ] || continue
    if git -C "$src" apply --check -R "$p" 2>/dev/null; then
        :   # already applied
    else
        git -C "$src" apply "$p"
    fi
done

cmake -S "$src" -B "$bld" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld \
    -DCMAKE_INSTALL_PREFIX="$DAWN_DIR" \
    -DDAWN_FETCH_DEPENDENCIES=ON \
    -DDAWN_BUILD_MONOLITHIC_LIBRARY=SHARED \
    -DDAWN_ENABLE_INSTALL=ON \
    -DDAWN_ENABLE_VULKAN=ON -DDAWN_ENABLE_NULL=ON \
    -DDAWN_ENABLE_D3D11=OFF -DDAWN_ENABLE_D3D12=OFF -DDAWN_ENABLE_METAL=OFF \
    -DDAWN_ENABLE_DESKTOP_GL=OFF -DDAWN_ENABLE_OPENGLES=OFF -DDAWN_ENABLE_SWIFTSHADER=OFF \
    -DDAWN_USE_X11=OFF -DDAWN_USE_WAYLAND=OFF -DDAWN_USE_GLFW=OFF \
    -DDAWN_BUILD_SAMPLES=OFF -DDAWN_BUILD_TESTS=OFF -DDAWN_BUILD_BENCHMARKS=OFF -DDAWN_BUILD_NODE_BINDINGS=OFF \
    -DDAWN_BUILD_PROTOBUF=OFF -DTINT_BUILD_IR_BINARY=OFF \
    -DTINT_BUILD_TESTS=OFF -DTINT_BUILD_CMD_TOOLS=OFF -DTINT_BUILD_BENCHMARKS=OFF

cmake --build "$bld" -j "${JOBS:-4}"
cmake --install "$bld"
ls -la "$DAWN_DIR/lib" "$DAWN_DIR/include/webgpu/webgpu.h"
echo "DAWN BUILD DONE: $DAWN_DIR"
