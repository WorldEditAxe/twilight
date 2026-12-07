#!/bin/sh
# Runs raytracer-twilight: OpenGL 4.6 from Twilight's libGL / libEGL over Dawn. Dawn drives Vulkan: a GPU's own driver
# when TWILIGHT_ENV=native; the default is lavapipe, Mesa's Vulkan on the CPU (as run-mesa.sh's software default).
here=$(cd "$(dirname "$0")" && pwd)
if [ "${TWILIGHT_ENV:-software}" = software ] && [ -z "$VK_ICD_FILENAMES$VK_DRIVER_FILES" ]; then
    icd=${LVP_ICD:-$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)}
    [ -n "$icd" ] && export VK_ICD_FILENAMES=$icd
fi
exec "$here/raytracer-twilight" -o "${OUT:-$here/out/twilight.png}" "$@"
