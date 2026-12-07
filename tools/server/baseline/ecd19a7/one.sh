#!/bin/bash
# one.sh <tree> <KHR case> [timeout s] [glcts]: one KHR-GL46 case against a fresh glcts server of <tree>.
T=$1; CASE=$2; TO=${3:-300}; B=${4:-$HOME/baseline/ecd19a7/glcts/glcts}
cd $T || exit 1
. ~/wgpu2ogl-cts/nvenv.sh
SOCK=$HOME/rerun-r9/tmp/one-$$.sock
taskset -c 0,1,12-23 ~/wgpu2ogl-cts/bin/node --max-old-space-size=2048 tools/glcts/server.mjs --socket $SOCK > $HOME/rerun-r9/tmp/one-server-$$.log 2>&1 &
SP=$!
sleep 3
cd ~/rerun-r2/build/external/openglcts/modules
Q=$HOME/rerun-r9/tmp/one-$$.qpa
env -u LD_LIBRARY_PATH WGPU2OGL_GLCTS_SOCKET=$SOCK timeout $TO taskset -c 0,1,12-23 $B --deqp-case=$CASE --deqp-surface-width=64 --deqp-surface-height=64 --deqp-log-filename=$Q > $HOME/rerun-r9/tmp/one-$$.out 2>&1
rc=$?
kill $SP 2>/dev/null
echo "$CASE rc=$rc $(grep -o 'StatusCode="[A-Za-z]*"' $Q | tail -1) $(grep -o '<Result StatusCode="[A-Za-z]*">[^<]*' $Q | tail -1 | cut -c1-200)"
echo "qpa: $Q  log: $HOME/rerun-r9/tmp/one-$$.out"
