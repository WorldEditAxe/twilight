#!/bin/sh
# Builds libGL.so.1 (release), compiles smoke.c against it and runs it. Needs DAWN_DIR (default ~/dawn-build/install)
# and the NVIDIA Vulkan environment (~/twilight-cts/nvenv.sh) on the server.
set -e
here=$(cd "$(dirname "$0")" && pwd)
. "$HOME/twilight-cts/nvenv.sh"
tgt=${CARGO_TARGET_DIR:-$here/../../../target}
cd "$here/.." && cargo build -p platform-desktop --release
rel=$tgt/release
cp "$rel/libGL.so" "$rel/libGL.so.1"
echo "exported gl* symbols: $(nm -D --defined-only "$rel/libGL.so.1" | grep -c ' T gl')"
cc -O1 -Wall -o "$rel/smoke" "$here/smoke.c" -L"$rel" -lGL
# our directory first: nvenv.sh's LD_LIBRARY_PATH holds the NVIDIA userspace, which must not shadow libGL.so.1.
LD_LIBRARY_PATH="$rel:$LD_LIBRARY_PATH" exec "$rel/smoke"
