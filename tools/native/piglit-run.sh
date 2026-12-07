#!/bin/sh
# Runs a Piglit profile (OpenGL tests only) against twilight through the native shim and
# summarizes the results.
#
# Usage: tools/native/piglit-run.sh <results-dir> [piglit args...]
# Environment (defaults in brackets):
#   PIGLIT_SRC      Piglit source tree                     [~/piglit/piglit-main]
#   PIGLIT_BUILD    Piglit build tree                      [~/piglit/build]
#   PIGLIT_PROFILE  quick or all (full exhaustive tests)    [quick]
#   PIGLIT_TIMEOUT  per-test timeout in seconds             [120]
#   SHIM_LIB        directory with libEGL.so.1 etc.        [tools/native/build]
#   POOL_DIR        server pool directory                  [/tmp/twilight-pool]
#   POOL_SIZE       servers                                [7]
#   JOBS            Piglit jobs                            [6]
#   GPU_ENV         script sourced for the servers only    [~/twilight-cts/nvenv.sh if present]
#   WRAP            command prefix for Python/tests        [~/hosttools/enter if present]
#   PIN             CPU list for taskset                   [0,1,12-23 on the build server; empty: none]
#   POOL_ARGS       extra pool.mjs arguments (e.g. --recycle-rss-mb 1024)
#   ENGINE          ts (default: server pool + shim) or rust (the Rust engine in the test process: no pool, the GPU
#                   environment applies to the tests themselves; see rust-env.sh)
#   RUST_LIB        ENGINE=rust: directory with the Rust libGL.so.1, libEGL.so.1, libOpenGL.so.0, libGLESv2.so.2 (first in
#                   LD_LIBRARY_PATH, then PIGLIT_UTIL_LIB, then the GPU env's; SHIM_LIB is unused). The engine writes
#                   its statistics to <results-dir>.stats (TWILIGHT_STATS_DIR), read by summarize.mjs.
#   PIGLIT_UTIL_LIB directory with a libpiglitutil_gl.so.0 that runs tests requiring a displayed window on the
#                   surfaceless platform (tools/native/piglit-sl-display.sh)  [$SHIM_LIB/piglit-util if present]
#   PIGLIT_ISOLATION 1: one process per test (Piglit's default; what a proof run uses). 0: reduced-process run: the
#                   shader_runner tests of a directory share a process (piglit run --process-isolation false), then every
#                   verdict that is not a pass and a sample of the passes are run again one process each, and the results
#                   (<results-dir>/results.json.bz2) hold one entry per test with those verdicts (tools/native/piglit-reduced.mjs;
#                   <results-dir>.reduced and <results-dir>.rerun keep the two runs). A test process starts the GPU process, and
#                   the driver's start-up there serializes across processes (about 110 ms of kernel time each, 9-10 tests/s whatever
#                   JOBS is), so this should take about 45-50 minutes for the 59,000 tests instead of 100 (estimated from subsets that run 2.9-3.6x faster; no full run yet).  [1]
#   PIGLIT_CHUNK    PIGLIT_ISOLATION=0: a directory of more than this many shader_runner tests is split into chunks of about equal size
#                   that run in parallel, in a process each (tools/native/piglit-chunked.py); 0: one process per directory. A directory
#                   of thousands of tests that each build pipelines (arb_vertex_attrib_64bit vs_in, glsl-4.20 vs_in) takes
#                   20 minutes in one process, past PIGLIT_TIMEOUT.  [250]
#   PIGLIT_AUDIT    PIGLIT_ISOLATION=0: percent of the passing tests that are run again one process each, to check that they pass
#                   alone too (at least 100)  [1]
# Statistics: <results-dir>.stats/; summary: <results-dir>/summary.txt (+ summary.json).
set -e
here=$(cd "$(dirname "$0")" && pwd)
RESULTS=$(realpath -m "$1"); shift
PIGLIT_SRC=${PIGLIT_SRC:-$HOME/piglit/piglit-main}
PIGLIT_BUILD=${PIGLIT_BUILD:-$HOME/piglit/build}
PIGLIT_PROFILE=${PIGLIT_PROFILE:-quick}
PIGLIT_TIMEOUT=${PIGLIT_TIMEOUT:-120}
SHIM_LIB=${SHIM_LIB:-$here/build}
POOL_DIR=${POOL_DIR:-/tmp/twilight-pool}
POOL_SIZE=${POOL_SIZE:-7}
JOBS=${JOBS:-6}
[ -z "${GPU_ENV+x}" ] && [ -f "$HOME/twilight-cts/nvenv.sh" ] && GPU_ENV=$HOME/twilight-cts/nvenv.sh
[ -z "${WRAP+x}" ] && [ -x "$HOME/hosttools/enter" ] && WRAP=$HOME/hosttools/enter
PIN=${PIN-0,1,12-23}
[ -z "${PIGLIT_UTIL_LIB+x}" ] && [ -f "$SHIM_LIB/piglit-util/libpiglitutil_gl.so.0" ] && PIGLIT_UTIL_LIB=$SHIM_LIB/piglit-util
ENGINE=${ENGINE:-ts}
TS=""; [ -n "$PIN" ] && TS="taskset -c $PIN"
STATS="$RESULTS.stats"
mkdir -p "$STATS"

# A few tests in the OpenGL profile use GLUT directly even with the
# surfaceless platform. They still need an X display for their windows.
PIGLIT_XVFB_PID=""
POOL_PID=""
OVERLAY_TMP=""
trap 'if [ -n "$POOL_PID" ]; then kill "$POOL_PID" 2>/dev/null || true; fi; if [ -n "$PIGLIT_XVFB_PID" ]; then kill "$PIGLIT_XVFB_PID" 2>/dev/null || true; fi; if [ -n "$OVERLAY_TMP" ]; then rm -rf "$OVERLAY_TMP"; fi' EXIT INT TERM
if [ -z "${DISPLAY:-}" ]; then
    display_file="$STATS/xvfb-display"
    : > "$display_file"
    $WRAP Xvfb -displayfd 3 -screen 0 1280x1024x24 -nolisten tcp \
        3> "$display_file" > "$RESULTS.xvfb.log" 2>&1 &
    PIGLIT_XVFB_PID=$!
    attempts=0
    while [ ! -s "$display_file" ]; do
        if ! kill -0 "$PIGLIT_XVFB_PID" 2>/dev/null || [ "$attempts" -ge 20 ]; then
            echo "Piglit Xvfb failed to start; see $RESULTS.xvfb.log" >&2
            exit 2
        fi
        sleep 1
        attempts=$((attempts + 1))
    done
    export DISPLAY=":$(cat "$display_file")"
fi

if [ "$ENGINE" = rust ]; then
    # The engine runs in the test process: no pool; the tests get the GPU environment (our libraries first).
    [ -z "${PIGLIT_UTIL_LIB+x}" ] && [ -f "${RUST_LIB:-/nonexistent}/piglit-util/libpiglitutil_gl.so.0" ] && PIGLIT_UTIL_LIB=$RUST_LIB/piglit-util
    . "$here/rust-env.sh"
    ENGINE_ENV=$RUST_ENV
else
    # Server pool (GPU environment for Node only; never for the clients).
    ( [ -n "$GPU_ENV" ] && . "$GPU_ENV"; exec $TS node "$here/pool.mjs" --dir "$POOL_DIR" --size "$POOL_SIZE" --stats "$STATS" --max-clients 300 $POOL_ARGS ) \
        > "$RESULTS.pool.log" 2>&1 &
    POOL_PID=$!
    sleep 3
    ENGINE_ENV="TWILIGHT_NATIVE_POOL=$POOL_DIR LD_LIBRARY_PATH=$SHIM_LIB${PIGLIT_UTIL_LIB:+:$PIGLIT_UTIL_LIB}"
fi

# Shader tests are referenced relative to the build tree.
for d in "$PIGLIT_SRC"/tests/*/; do
    n=$(basename "$d"); [ -e "$PIGLIT_BUILD/tests/$n" ] || ln -s "$d" "$PIGLIT_BUILD/tests/$n"
done

# Piglit bugs in test arguments, worked around by wrapping the executable in an overlay of the build tree:
# all.py passes arb_geometry_shader4-program-parameter-vertices-out's 'tf 1' / 'tf max' as one argument (the test
# expects two), so the wrapper splits its first argument.
OVERLAY="$STATS/build-overlay"
if [ "${PIGLIT_ISOLATION:-1}" = 0 ]; then
    # Piglit's Python profiles (tests/shader.py, tests/glslparser.py), which a run without process isolation loads in place of
    # the precompiled ones, open the generated tests as <build dir>/<path relative to the source tree>: that resolves only for
    # a build directory next to the source directory (../<name>), so the overlay goes there for this run.
    OVERLAY="$(dirname "$PIGLIT_SRC")/build-overlay-$$"
    OVERLAY_TMP="$OVERLAY"
fi
rm -rf "$OVERLAY"; mkdir -p "$OVERLAY/bin"
for e in "$PIGLIT_BUILD"/*; do
    if [ "$(basename "$e")" != bin ]; then ln -s "$e" "$OVERLAY/"; fi
done
for e in "$PIGLIT_BUILD"/bin/*; do ln -s "$e" "$OVERLAY/bin/"; done
# Piglit test fixes built by the utility helpers (texelFetch: sample rows at high sample counts).
for t in texelFetch windowoverlap; do
    if [ -n "$PIGLIT_UTIL_LIB" ] && [ -x "$PIGLIT_UTIL_LIB/$t" ]; then rm -f "$OVERLAY/bin/$t"; ln -s "$PIGLIT_UTIL_LIB/$t" "$OVERLAY/bin/$t"; fi
done
# Keep this correction local to the run, including when no utility overlay was
# prepared. The upstream executable requests an indexed visual and misses -auto
# when Piglit also supplies -fbo.
if [ -e "$PIGLIT_BUILD/bin/windowoverlap" ] && \
    { [ -z "${PIGLIT_UTIL_LIB:-}" ] || [ ! -x "$PIGLIT_UTIL_LIB/windowoverlap" ]; }; then
    PIGLIT_BUILD="$PIGLIT_BUILD" WRAP="$WRAP" \
        sh "$here/piglit-windowoverlap.sh" "$STATS/windowoverlap-fixed"
    rm -f "$OVERLAY/bin/windowoverlap"
    ln -s "$STATS/windowoverlap-fixed/windowoverlap" "$OVERLAY/bin/windowoverlap"
fi
for t in arb_geometry_shader4-program-parameter-vertices-out; do
    if [ ! -e "$PIGLIT_BUILD/bin/$t" ]; then continue; fi
    rm -f "$OVERLAY/bin/$t"
    printf '#!/bin/sh\n# Piglit all.py passes "tf 1" as one argument: split the first argument into words.\na=$1; shift\nexec "%s" $a "$@"\n' "$PIGLIT_BUILD/bin/$t" > "$OVERLAY/bin/$t"
    chmod +x "$OVERLAY/bin/$t"
done

cd "$PIGLIT_SRC"
run_status=0
# piglit_run <results-dir> [piglit run arguments]: the profile, with the platform, jobs, timeout and test filters of this script.
RUNNER=piglit
piglit_run() {
    dir=$1; shift
    env PIGLIT_BUILD_DIR=$OVERLAY PIGLIT_PLATFORM=surfaceless_egl PIGLIT_NO_WINDOW=1 \
        $ENGINE_ENV \
        $TS $WRAP python3 $RUNNER run -p surfaceless_egl -j "$JOBS" --timeout "$PIGLIT_TIMEOUT" -l dummy -o \
        -x '^glx@' -x '^wgl@' -x '^spec@egl' -x '^spec@!opengl es' -x '^spec@glsl-es-' -x '^spec@oes_' -x '^spec@khr_gles' \
        "$@" "$PIGLIT_PROFILE" "$dir"
}
if [ "${PIGLIT_ISOLATION:-1}" = 0 ]; then
    # Reduced-process run (see the header): shared processes first, then the doubtful verdicts and an audit sample alone.
    FIRST="$RESULTS.reduced"; RERUN="$RESULTS.rerun"; LIST="$RESULTS.rerun.txt"
    rm -rf "$FIRST" "$RERUN" "$RESULTS"
    RUNNER="$here/piglit-chunked.py" # Piglit, with the groups of more than PIGLIT_CHUNK files split into chunks
    piglit_run "$FIRST" --process-isolation false "$@" || { run_status=$?; echo "piglit (shared processes) exited with $run_status"; }
    RUNNER=piglit
    node "$here/piglit-reduced.mjs" list --results "$FIRST" --out "$LIST" --audit "${PIGLIT_AUDIT:-1}"
    if [ -s "$LIST" ]; then
        piglit_run "$RERUN" --process-isolation true "$@" --test-list "$LIST" || { run_status=$?; echo "piglit (re-run one process each) exited with $run_status"; }
    fi
    node "$here/piglit-reduced.mjs" merge --reduced "$FIRST" --isolated "$RERUN" --list "$LIST" --out "$RESULTS" || run_status=1
else
    piglit_run "$RESULTS" "$@" || { run_status=$?; echo "piglit exited with $run_status"; }
fi

node "$here/summarize.mjs" --check --results "$RESULTS" --stats "$STATS" --out "$RESULTS/summary.txt" --json "$RESULTS/summary.json" > /dev/null || run_status=1
echo "summary: $RESULTS/summary.txt"
exit "$run_status"
