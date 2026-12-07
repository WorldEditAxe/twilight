#!/bin/bash
# Desktop C tests of the Rust libGL.so.1 (Dawn on the NVIDIA GPU). Builds libGL.so.1 once (release), compiles every
# tests-c/*.c (one executable per file; check.h supplies main) and runs them all, then prints a summary.
# Usage: run.sh [file-substring [test-name-substring]]   e.g. run.sh buffers map_
# The test files compile and run in parallel (TESTS_C_JOBS at a time, default 6; each file is its own process
# with its own context); their logs are printed in file order afterwards.
# Needs DAWN_DIR (default ~/dawn-build/install) and the NVIDIA Vulkan environment (~/twilight-cts/nvenv.sh).
here=$(cd "$(dirname "$0")" && pwd)
. "$HOME/twilight-cts/nvenv.sh"
tgt=${CARGO_TARGET_DIR:-$here/../../../target}
# gpu-remote too: the library starts the twilight-gpu beside it, and a stale copy would run the tests on an old device layer.
(cd "$here/.." && cargo build -p platform-desktop -p gpu-remote --release) || { echo "FAIL: cargo build"; exit 2; }
rel=$tgt/release
cp "$rel/libGL.so" "$rel/libGL.so.1" || exit 2
# One library under every name programs load (the front ends of tools/native are in it): see ../native/build-libs.sh.
for l in libEGL.so.1 libEGL.so libOpenGL.so.0 libOpenGL.so libGLESv2.so.2 libGLESv2.so libGLESv1_CM.so.1 libGLESv1_CM.so libGLX.so.0 libGLX.so; do ln -sf libGL.so.1 "$rel/$l"; done
out=$rel/tests-c
mkdir -p "$out"
status=0
total=0
# GLX tests need an X server: the build server runs Xvfb from ~/hosttools (a headless X server).
xvfb=
if [ -z "$DISPLAY" ] && [ -x "$HOME/hosttools/enter" ] && ls "$HOME/hosttools/root/usr/bin/Xvfb" >/dev/null 2>&1; then
    # -displayfd reports the allocated display only after Xvfb is ready, so tests need no startup delay.
    coproc XVFB { exec setsid "$HOME/hosttools/enter" Xvfb -displayfd 3 -screen 0 1280x1024x24 -nolisten tcp 3>&1 >/dev/null 2>&1; }
    xvfb=$XVFB_PID
    if ! read -r -t 10 xvfb_display <&"${XVFB[0]}"; then
        echo "FAIL: Xvfb did not report a ready display"
        kill -TERM -- "-$xvfb" 2>/dev/null
        wait "$xvfb" 2>/dev/null
        exit 2
    fi
    export DISPLAY=":$xvfb_display"
fi
cleanup_xvfb() {
    if [ -n "$xvfb" ]; then
        kill -TERM -- "-$xvfb" 2>/dev/null
        wait "$xvfb" 2>/dev/null
        xvfb=
    fi
}
trap cleanup_xvfb EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
jobs=${TESTS_C_JOBS:-6}
# Compiles and runs one test file; leaves $out/$name.log and $out/$name.rc (the exit code; "compile" when it did not build).
one() {
    local src=$1 name extra rc
    name=$(basename "$src" .c)
    extra=
    case "$name" in glx) xd=$HOME/hosttools/root/usr/lib/x86_64-linux-gnu; extra="-L$xd -Wl,-rpath,$xd -lX11";; esac
    if ! cc -O1 -Wall -Wextra -Wno-unused-parameter -I"$here" -o "$out/$name" "$src" -L"$rel" -lEGL -lGL $extra -lm > "$out/$name.log" 2>&1; then
        echo compile > "$out/$name.rc"; return
    fi
    # our directory first: nvenv.sh's LD_LIBRARY_PATH holds the NVIDIA userspace, which must not shadow libGL.so.1.
    LD_LIBRARY_PATH="$rel:$LD_LIBRARY_PATH" timeout 600 "$out/$name" $TEST_FILTER > "$out/$name.log" 2>&1
    echo $? > "$out/$name.rc"
}
TEST_FILTER=$2
names=()
pids=()
# Wait for one of the test workers only. Xvfb is a separate coprocess and must never participate in this job limit or
# final wait. `wait -n -p` also returns the completed PID so the active set stays exact.
wait_test() {
    local finished
    if ! wait -n -p finished "${pids[@]}"; then
        # A worker may already have been reaped by a signal trap or another wait. Fall back to one tracked PID so the
        # scheduler cannot spin with an unchanged active set.
        finished=${pids[0]}
        wait "$finished" 2>/dev/null || true
    fi
    local remaining=()
    local pid
    for pid in "${pids[@]}"; do
        [ "$pid" = "$finished" ] || remaining+=("$pid")
    done
    pids=("${remaining[@]}")
}
for src in "$here"/*.c; do
    name=$(basename "$src" .c)
    case "$name" in *"$1"*) ;; *) continue ;; esac
    names+=("$name")
    rm -f "$out/$name.rc"
    while [ "${#pids[@]}" -ge "$jobs" ]; do wait_test; done
    one "$src" &
    pids+=("$!")
done
while [ "${#pids[@]}" -gt 0 ]; do wait_test; done
for name in "${names[@]}"; do
    rc=$(cat "$out/$name.rc" 2>/dev/null || echo missing)
    if [ "$rc" = compile ]; then
        cat "$out/$name.log"; echo "FAIL $name: compile"; status=1; continue
    fi
    echo "=== $name"
    cat "$out/$name.log"
    [ "$rc" = 0 ] || { echo "FAIL $name (exit $rc)"; status=1; }
    total=$((total + 1))
done
cleanup_xvfb
echo "=== $total test files run: $([ $status -eq 0 ] && echo ALL PASSED || echo FAILURES)"
exit $status
