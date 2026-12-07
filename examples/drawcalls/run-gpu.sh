#!/bin/bash
# run-gpu.sh MODE [drawcalls options]: drawcalls-gl on the build server's NVIDIA GPU, pinned to the good cores.
#   MODE = native         NVIDIA's own OpenGL 4.6 (libEGL_nvidia through glvnd)
#   MODE = twilight:DIR   Twilight's libraries in DIR (libEGL.so.1 / libGL.so.1 -> Dawn -> NVIDIA Vulkan)
# Needs ~/tw-tools/env.sh (the NVIDIA driver root and ICD files) and the headers' include directory next to this one.
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:?mode}; shift
source "${TW_ENV:-$HOME/tw-tools/env.sh}"
case "$mode" in
native) ;;
twilight:*) export LD_LIBRARY_PATH=${mode#twilight:}:$LD_LIBRARY_PATH ;;
*) echo "mode: native | twilight:DIR" >&2; exit 2 ;;
esac
exec ${PIN-taskset -c 0,1,12-23} "$here/drawcalls-gl" "$@"
