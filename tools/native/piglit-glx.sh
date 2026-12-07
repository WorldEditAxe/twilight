#!/bin/sh
# Runs Piglit's glx@ tests (window system tests: GLX through the native shim, presentation into X windows) on an X
# server and summarizes the results.
#
# Usage: tools/native/piglit-glx.sh <results-dir> [piglit args...]
# Environment (defaults in brackets):
#   PIGLIT_SRC   Piglit source tree                                   [~/piglit/piglit-main]
#   PIGLIT_BUILD Piglit build tree configured with PIGLIT_USE_X11=ON PIGLIT_BUILD_GLX_TESTS=ON (see README)
#   SHIM_LIB     directory with libGL.so.1 etc.                       [tools/native/build]
#   DISPLAY      X server to use; unset: an Xvfb started on :$XVFB_DISPLAY [99] for the run
#   MODE         server (a pool of POOL_SIZE servers) or inproc (Node embedded in each test)   [server]
#   POOL_DIR / POOL_SIZE / JOBS                                       [/tmp/twilight-glx-pool / 2 / 2]
#   ENGINE       ts (default) or rust: the Rust engine in the test process (no pool; RUST_LIB=<dir with the Rust libGL.so.1 etc.>;
#                the GPU environment applies to the tests, LD_LIBRARY_PATH = RUST_LIB first; statistics in <results-dir>.stats;
#                MODE is ignored). See rust-env.sh.
#   GPU_ENV / WRAP / PIN: as in piglit-run.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
RESULTS=$(realpath -m "$1"); shift
PIGLIT_SRC=${PIGLIT_SRC:-$HOME/piglit/piglit-main}
PIGLIT_BUILD=${PIGLIT_BUILD:-$HOME/piglit/build-glx}
SHIM_LIB=${SHIM_LIB:-$here/build}
MODE=${MODE:-server}
ENGINE=${ENGINE:-ts}
POOL_DIR=${POOL_DIR:-/tmp/twilight-glx-pool}
POOL_SIZE=${POOL_SIZE:-2}
JOBS=${JOBS:-2}
PIGLIT_TIMEOUT=${PIGLIT_TIMEOUT:-120}
[ -z "${GPU_ENV+x}" ] && [ -f "$HOME/twilight-cts/nvenv.sh" ] && GPU_ENV=$HOME/twilight-cts/nvenv.sh
[ -z "${WRAP+x}" ] && [ -x "$HOME/hosttools/enter" ] && WRAP=$HOME/hosttools/enter
PIN=${PIN-0,1,12-23}
TS=""; [ -n "$PIN" ] && TS="taskset -c $PIN"
STATS="$RESULTS.stats"
mkdir -p "$STATS"
PIDS=""
trap 'for p in $PIDS; do kill $p 2>/dev/null || true; done' EXIT INT TERM

if [ -z "$DISPLAY" ]; then
    XVFB_DISPLAY=${XVFB_DISPLAY:-99}
    $WRAP Xvfb ":$XVFB_DISPLAY" -screen 0 1280x1024x24 -nolisten tcp > "$RESULTS.xvfb.log" 2>&1 &
    PIDS="$PIDS $!"
    export DISPLAY=":$XVFB_DISPLAY"
    # Wait until the X server takes connections (a fixed sleep let the first test run too early on a loaded machine:
    # "couldn't open display").
    i=0
    until python3 -c "import socket,sys; socket.socket(socket.AF_UNIX).connect('/tmp/.X11-unix/X$XVFB_DISPLAY')" 2>/dev/null || [ $i -ge 150 ]; do
        sleep 0.2; i=$((i+1))
    done
    sleep 1
fi

if [ "$ENGINE" = rust ]; then
    . "$here/rust-env.sh"
    CLIENT_ENV=$RUST_ENV
elif [ "$MODE" = server ]; then
    ( [ -n "$GPU_ENV" ] && . "$GPU_ENV"; exec $TS node "$here/pool.mjs" --dir "$POOL_DIR" --size "$POOL_SIZE" --stats "$STATS" --max-clients 300 ) \
        > "$RESULTS.pool.log" 2>&1 &
    PIDS="$PIDS $!"
    sleep 3
    CLIENT_ENV="TWILIGHT_NATIVE_POOL=$POOL_DIR LD_LIBRARY_PATH=$SHIM_LIB"
else
    # In-process: the tests load Dawn themselves (the GPU environment goes to them).
    GPU_LD=$( [ -n "$GPU_ENV" ] && . "$GPU_ENV"; echo "$LD_LIBRARY_PATH")
    GPU_VARS=$( [ -n "$GPU_ENV" ] && . "$GPU_ENV"; env | grep -E '^(VK_|__EGL_)' | tr '\n' ' ')
    CLIENT_ENV="TWILIGHT_NATIVE_MODE=inproc LD_LIBRARY_PATH=$SHIM_LIB${GPU_LD:+:$GPU_LD} $GPU_VARS"
fi

# (The opengl profile holds the glx@ group; shader tests are not loaded.)
cd "$PIGLIT_SRC"
run_status=0
env PIGLIT_BUILD_DIR=$PIGLIT_BUILD PIGLIT_PLATFORM=glx $CLIENT_ENV \
    $TS $WRAP python3 piglit run -p glx -j "$JOBS" --timeout "$PIGLIT_TIMEOUT" -l dummy -o -t '^glx@' "$@" opengl "$RESULTS" \
    || { run_status=$?; echo "piglit exited with $run_status"; }
$WRAP python3 piglit summary console -s "$RESULTS" > "$RESULTS/summary.txt" 2>&1 || true
python3 - "$RESULTS" <<'EOF' || true
import json, sys, os, glob, collections
d = sys.argv[1]
f = os.path.join(d, 'results.json')
if not os.path.exists(f):
    cands = sorted(glob.glob(os.path.join(d, 'results.json*')))
    f = cands[0] if cands else None
if f and f.endswith('.json'):
    r = json.load(open(f))
    c = collections.Counter(t['result'] for t in r['tests'].values())
    print('glx@ results:', dict(c))
    for n, t in sorted(r['tests'].items()):
        if t['result'] not in ('pass', 'skip'):
            print('  ', t['result'], n)
EOF
echo "summary: $RESULTS/summary.txt"
node "$here/summarize.mjs" --check --results "$RESULTS" --stats "$STATS" --out "$RESULTS/summary.txt" --json "$RESULTS/summary.json" > /dev/null || run_status=1
# Stop the helpers here; under set -e a kill of one that has already gone (rc 1) must not end the script with status 1.
for p in $PIDS; do kill $p 2>/dev/null || true; done
trap - EXIT INT TERM
exit "$run_status"
