#!/usr/bin/env bash
# Runs a share of the CTS (see sweep.py) against the emulator in the capped scope; results in $CTS_RESULTS/<name>.
#   ./sweep.sh <name> [sweep.py arguments]       e.g.   ./sweep.sh pass1 --group-of 0,100
set -euo pipefail
. "$(dirname "$0")/env.sh"
name=${1:?name}; shift
use_icd
capped python3 "$(dirname "$0")/sweep.py" "${CTS_RESULTS:-$HOME/vkcts-results}/$name" \
    --deqp "$CTS_BUILD/external/vulkancts/modules/vulkan/deqp-vk" --mustpass "$MUSTPASS" "$@"
