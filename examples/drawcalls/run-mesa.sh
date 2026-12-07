#!/bin/sh
# Runs drawcalls-mesa on Mesa. A GPU's own Mesa driver is used when MESA_ENV=native; the default is Mesa's software
# OpenGL 4.6: the zink driver (OpenGL on Vulkan) over lavapipe (Vulkan on the CPU). llvmpipe, Mesa's other software
# driver, stops at OpenGL 4.5 and is refused by the program.
# PIN is a prefix for the command, for pinning the run to CPUs: PIN="taskset -c 0,1,12-23" ./run-mesa.sh
here=$(cd "$(dirname "$0")" && pwd)
if [ "${MESA_ENV:-software}" = software ]; then
    icd=${LVP_ICD:-$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)}
    export LIBGL_ALWAYS_SOFTWARE=1 MESA_LOADER_DRIVER_OVERRIDE=zink
    [ -n "$icd" ] && export VK_ICD_FILENAMES=$icd
fi
exec ${PIN:-} "$here/drawcalls-mesa" "$@"
