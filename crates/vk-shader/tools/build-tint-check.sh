#!/bin/sh
# Builds tools/bin/tint-check from tint_check.cc against the static libraries of the scratch Dawn build.
# DAWN_SRC / DAWN_BUILD override the locations. Takes about a minute and ~1 GB of RAM.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=/home/agent/browser-linux-alpine/build/scratch-dawn
DAWN_SRC=${DAWN_SRC:-$root/dawn}
DAWN_BUILD=${DAWN_BUILD:-$root/build}
mkdir -p "$here/bin"
libs=$(find "$DAWN_BUILD/src/tint" "$DAWN_BUILD/third_party" -name 'libtint_*.a' -o -name 'libSPIRV-Tools*.a' -o -name 'libabsl_*.a' | sort)
# shellcheck disable=SC2086
nice -n 10 clang++ -std=c++20 -O1 -fno-exceptions -fno-rtti -DNDEBUG -w \
  -DTINT_BUILD_GLSL_VALIDATOR=1 -DTINT_BUILD_GLSL_WRITER=0 -DTINT_BUILD_HLSL_WRITER=0 -DTINT_BUILD_IR_BINARY=0 \
  -DTINT_BUILD_IS_LINUX=1 -DTINT_BUILD_IS_MAC=0 -DTINT_BUILD_IS_WIN=0 -DTINT_BUILD_MSL_WRITER=0 \
  -DTINT_BUILD_NULL_WRITER=1 -DTINT_BUILD_SPV_READER=1 -DTINT_BUILD_SPV_WRITER=1 -DTINT_BUILD_WGSL_READER=1 \
  -DTINT_BUILD_WGSL_WRITER=1 -DTINT_ENABLE_IR_DUMPING=1 -DTINT_ENABLE_IR_VALIDATION_ASSERTS=1 \
  -I"$DAWN_SRC" -I"$DAWN_SRC/include" "$here/tint_check.cc" -o "$here/bin/tint-check" \
  -Wl,--start-group $libs -Wl,--end-group -lpthread
echo "built $here/bin/tint-check"
