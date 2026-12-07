#!/usr/bin/env bash
# Fetches Khronos' VK-GL-CTS at $CTS_TAG with its external sources and configures the Vulkan test binary (deqp-vk).
#   ~/hosttools/enter ./fetch.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/env.sh"
if [ ! -d "$CTS_DIR/.git" ]; then
    git clone --depth 1 --branch "$CTS_TAG" https://github.com/KhronosGroup/VK-GL-CTS.git "$CTS_DIR"
fi
cd "$CTS_DIR"
[ -f external/.fetched-$CTS_TAG ] || { python3 external/fetch_sources.py && touch "external/.fetched-$CTS_TAG"; }
# The local changes to the suite (patches/, see its README): the headless WSI display, diagnostics, and the corrections of two wrong
# reference computations. Applied once to a fresh clone.
[ -f external/.patched-$CTS_TAG ] || {
    for p in "$here"/patches/*.patch; do git apply "$p"; done
    touch "external/.patched-$CTS_TAG"
}
# surfaceless: Vulkan through the system loader, no window system (the WSI tests use VK_EXT_headless_surface).
# -O1 -g0: the tests spend their time in the driver; this keeps the compile and its memory small.
capped cmake -S "$CTS_DIR" -B "$CTS_BUILD" -G Ninja \
    -DDEQP_TARGET=surfaceless -DSELECTED_BUILD_TARGETS=deqp-vk -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS_RELEASE="-O1 -g0" -DCMAKE_CXX_FLAGS_RELEASE="-O1 -g0" \
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld -Wl,--no-keep-memory"
