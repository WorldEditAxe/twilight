#!/usr/bin/env bash
# Builds deqp-vk (hours: leave it running; it resumes where it stopped).
#   setsid nohup ~/hosttools/enter ./build.sh > ~/vkcts-build.log 2>&1 &
set -euo pipefail
. "$(dirname "$0")/env.sh"
capped ninja -C "$CTS_BUILD" -j "$CTS_JOBS" deqp-vk
