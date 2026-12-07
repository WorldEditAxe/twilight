#!/bin/bash
# Incremental engine build on the build server (development): applies the patches to a clean checkout, regenerates the import
# list and build.ninja, and runs ninja. build.sh does all of it from scratch.
#   dev-build.sh <work dir>     (port files in <work>/port, RBDOOM-3-BFG in <work>/src, wasi-sdk in <work>/wasi-sdk)
set -euo pipefail
WORK=$1; shift
PORT=$WORK/port
SRC=$WORK/src
B=$WORK/build
PIN=${PIN:-taskset -c 0,1,12-23}
REGION_BASE=${REGION_BASE:-18087952}
TABLE_BASE=${TABLE_BASE:-65536}
STACK_SIZE=${STACK_SIZE:-$((8 << 20))}
mkdir -p "$B"
# patches: reapplied only when they changed
sum=$(cat "$PORT"/patches/*.patch | sha256sum | cut -c1-16)
if [ "$(cat "$B/patches.sum" 2>/dev/null)" != "$sum" ]; then
	git -C "$SRC" checkout -q -- neo
	git -C "$SRC/neo/extern/nvrhi" checkout -q -- .
	for p in "$PORT"/patches/*.patch; do git -C "$SRC" apply --whitespace=nowarn "$p"; done
	echo "$sum" > "$B/patches.sum"
fi
{ cat "$PORT/twilight-vk-exports.txt"; echo vkCreateCanvasSurfaceTWILIGHT; } > "$B/imports.txt"
python3 "$PORT/tools/gen-ninja.py" "$SRC/neo" "$PORT/web" "$WORK/wasi-sdk" "$B" "$REGION_BASE" "$STACK_SIZE" "$TABLE_BASE"
$PIN "$WORK/bin/ninja" -C "$B" -j14 -k 0 "$@" 2>&1 | grep -v "^\[" | head -300
