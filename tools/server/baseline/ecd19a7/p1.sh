#!/bin/bash
# p1.sh <tree> <shimdir> <piglit binary + args>: one Piglit program against a fresh native server of <tree>.
T=$1; S=$2; shift 2
cd $T || exit 1
SOCK=$HOME/rerun-r9/tmp/p1-$$.sock
L=$HOME/rerun-r9/tmp/p1-server-$$.log
( . ~/wgpu2ogl-cts/nvenv.sh; exec taskset -c 0,1,12-23 ~/wgpu2ogl-cts/bin/node --max-old-space-size=2048 tools/native/server.mjs --socket $SOCK ) > $L 2>&1 &
SP=$!
sleep 3
cd ~/piglit/build
PIGLIT_PLATFORM=surfaceless_egl PIGLIT_NO_WINDOW=1 WGPU2OGL_NATIVE_SOCKET=$SOCK LD_LIBRARY_PATH=$S timeout ${P1_TIMEOUT:-300} taskset -c 0,1,12-23 ~/hosttools/enter "$@"
echo "rc=$?"
kill $SP
tail -5 $L
