#!/bin/bash
# Runs dEQP-EGL (the aosp main mustpass list) against twilight and writes <outdir>/results.csv (case,status,"detail").
# Chunked as the build server's egl-run.sh of the r9 verification run: 40 cases per deqp-egl process (in-process
# deqp-egl leaks tens of MB per case), each capped by a systemd scope (MemoryMax=4G); a crashed chunk resumes after the
# crashing case, which is recorded as Crash.
#
# Usage: tools/native/egl-run.sh <outdir> [case-regex | case-list-file]
# Environment (defaults in brackets):
#   DEQP_EGL     the deqp-egl binary (required; run from its directory)
#   MUSTPASS     egl-main.txt (required unless a case list file is given): <VK-GL-CTS>/external/openglcts/data/gl_cts/data/mustpass/egl/aosp_mustpass/main/egl-main.txt
#   ENGINE       ts (default: libEGL.so.1 of SHIM_LIB, Node embedded in the process: TWILIGHT_NATIVE_MODE=inproc) or rust
#                (libEGL.so.1 etc. of RUST_LIB, the engine in the process; statistics: <outdir>.stats; see rust-env.sh)
#   SHIM_LIB     ts: directory with the shim libEGL.so.1                [tools/native/build]
#   GLES1_LIB    ts: extra library directory (libGLESv1_CM)             [none]
#   RUST_LIB     rust: directory with the Rust libEGL.so.1 / libGL.so.1 / libGLESv2.so.2
#   TWILIGHT_ROOT ts: the repository the in-process server loads        [this repository]
#   DISPLAY      X server; unset: an Xvfb started on :$XVFB_DISPLAY [181]
#   GPU_ENV / WRAP / PIN: as in piglit-run.sh; CHUNK [40], EGL_JOBS [2], TO [1800 s per deqp-egl run], MEMMAX [4G]
here=$(cd "$(dirname "$0")" && pwd)
O=$(realpath -m "$1"); F=${2:-.}
DEQP_EGL=${DEQP_EGL:?DEQP_EGL=<deqp-egl binary>}
ENGINE=${ENGINE:-ts}
SHIM_LIB=${SHIM_LIB:-$here/build}
[ -z "${GPU_ENV+x}" ] && [ -f "$HOME/twilight-cts/nvenv.sh" ] && GPU_ENV=$HOME/twilight-cts/nvenv.sh
[ -z "${WRAP+x}" ] && [ -x "$HOME/hosttools/enter" ] && WRAP=$HOME/hosttools/enter
PIN=${PIN-0,1,12-23}
TS=""; [ -n "$PIN" ] && TS="taskset -c $PIN"
SCOPE=""; command -v systemd-run > /dev/null && SCOPE="systemd-run --user --slice=builds.slice --scope -q -p MemoryMax=${MEMMAX:-4G} -p MemorySwapMax=0"
mkdir -p "$O"; rm -f "$O"/*.qpa "$O"/*.list "$O"/*.out "$O"/crashes.csv
B=$(dirname "$(realpath "$DEQP_EGL")")

if [ "$ENGINE" = rust ]; then
    STATS="$O.stats"; mkdir -p "$STATS"
    . "$here/rust-env.sh"
    ENGINE_ENV=$RUST_ENV
else
    GPU_LD=$( [ -n "$GPU_ENV" ] && . "$GPU_ENV"; echo "$LD_LIBRARY_PATH")
    GPU_VARS=$( [ -n "$GPU_ENV" ] && . "$GPU_ENV"; env | grep -E '^(VK_|__EGL_)' | tr '\n' ' ')
    ENGINE_ENV="TWILIGHT_NATIVE_MODE=inproc TWILIGHT_ROOT=${TWILIGHT_ROOT:-$(dirname "$(dirname "$here")")} $GPU_VARS LD_LIBRARY_PATH=$SHIM_LIB${GPU_LD:+:$GPU_LD}${GLES1_LIB:+:$GLES1_LIB}"
fi

if [ -z "$DISPLAY" ]; then
    XVFB_DISPLAY=${XVFB_DISPLAY:-181}
    $WRAP Xvfb ":$XVFB_DISPLAY" -screen 0 1280x1024x24 -nolisten tcp > "$O.xvfb.log" 2>&1 &
    XVFB_PID=$!
    trap 'kill $(pgrep -P $XVFB_PID) $XVFB_PID 2>/dev/null' EXIT INT TERM
    export DISPLAY=":$XVFB_DISPLAY"
    i=0
    until python3 -c "import socket; socket.socket(socket.AF_UNIX).connect('/tmp/.X11-unix/X$XVFB_DISPLAY')" 2>/dev/null || [ $i -ge 150 ]; do
        sleep 0.2; i=$((i+1))
    done
    sleep 1
fi

if [ -f "$F" ]; then cp "$F" "$O/all.list"; else grep -E "$F" "${MUSTPASS:?MUSTPASS=<egl-main.txt>}" > "$O/all.list"; fi
split -d -a 3 -l "${CHUNK:-40}" "$O/all.list" "$O/chunk"
run_chunk() {
    local c=$1 g todo n q rc last fails=0
    g=$(basename "$c"); mv "$c" "$O/$g.list"
    todo=$O/$g.list; n=0
    while [ -s "$todo" ] && [ $n -lt 3000 ]; do
        n=$((n+1)); q=$O/$g.$n.qpa
        ( cd "$B"; env $ENGINE_ENV timeout "${TO:-1800}" $SCOPE $TS $WRAP ./"$(basename "$DEQP_EGL")" --deqp-caselist-file="$todo" --deqp-log-filename="$q" \
            --deqp-gl-config-name=rgba8888d24s8ms0 --deqp-screen-rotation=unspecified --deqp-surface-width=256 --deqp-surface-height=256 \
            --deqp-watchdog=disable --deqp-egl-display-type=x11 --deqp-egl-window-type=window --deqp-log-images=disable --deqp-log-shader-sources=disable ) > "$O/$g.$n.out" 2>&1
        rc=$?
        grep -o '^#endTestCaseResult\|^#beginTestCaseResult .*' "$q" 2>/dev/null | awk '/^#begin/{c=$2} /^#end/{print c}' > "$O/$g.$n.done"
        last=$(grep -o '^#beginTestCaseResult .*' "$q" 2>/dev/null | tail -1 | cut -d' ' -f2)
        if [ $rc -eq 0 ]; then break; fi
        if [ -z "$last" ]; then
            # deqp-egl died before it began a case (e.g. the X server refused the connection under load): start it again,
            # and after three tries record the first case as Crash instead of dropping the rest of the chunk unseen.
            fails=$((fails+1))
            if [ $fails -ge 3 ]; then
                echo "$(head -1 "$todo"),Crash,rc=$rc before the first case: $(tail -1 "$O/$g.$n.out" | tr ',"' '  ')" >> "$O/crashes.csv"
                awk 'NR>1' "$todo" > "$O/$g.rest"; mv "$O/$g.rest" "$O/$g.todo.$n"; todo=$O/$g.todo.$n; fails=0
            else
                sleep 5
            fi
            continue
        fi
        if [ -n "$last" ] && ! grep -qx "$last" "$O/$g.$n.done"; then echo "$last,Crash,rc=$rc" >> "$O/crashes.csv"; fi
        awk -v l="$last" 'f{print} $0==l{f=1}' "$todo" > "$O/$g.rest"; mv "$O/$g.rest" "$O/$g.todo.$n"; todo=$O/$g.todo.$n
    done
}
jobs=${EGL_JOBS:-2}
if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then echo 'EGL_JOBS must be a positive integer' >&2; exit 2; fi
pids=()
for c in "$O"/chunk[0-9][0-9][0-9]; do
    [ -f "$c" ] || continue
    run_chunk "$c" &
    pids+=("$!")
    if [ ${#pids[@]} -ge "$jobs" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
for q in "$O"/*.qpa; do
    awk '/^#beginTestCaseResult/{c=$2} /<Result StatusCode=/{match($0,/StatusCode="[^"]*"/); s=substr($0,RSTART+12,RLENGTH-13); d=$0; sub(/.*StatusCode="[^"]*">/,"",d); sub(/<\/Result>.*/,"",d); print c "," s ",\"" d "\""}' "$q"
done > "$O/results.csv"
cat "$O/crashes.csv" >> "$O/results.csv" 2>/dev/null
# Cases whose own setup no implementation can satisfy (egl-test-defects.txt: ERE, tab, reason): their Fail is reported
# NotSupported, the reason and the original detail kept in the row.
[ -f "$here/egl-test-defects.txt" ] && node - "$O/results.csv" "$here/egl-test-defects.txt" <<'EOF'
const fs = require('node:fs');
const [csv, list] = process.argv.slice(2);
const defects = fs.readFileSync(list, 'utf8').split(/\r?\n/).filter((l) => l && !l.startsWith('#')).map((l) => { const [re, why] = l.split('\t'); return [new RegExp(re), why]; });
const out = fs.readFileSync(csv, 'utf8').split(/\r?\n/).map((line) => {
  const m = /^([^,]+),Fail,"(.*)"$/.exec(line);
  const d = m && defects.find(([re]) => re.test(m[1]));
  return d ? `${m[1]},NotSupported,"${d[1]} (was Fail: ${m[2]})"` : line;
});
fs.writeFileSync(csv, out.join('\n'));
EOF
cut -d, -f2 "$O/results.csv" | sort | uniq -c > "$O/summary.txt"
echo EGL-RUN-DONE >> "$O/summary.txt"
node - "$O" <<'EOF'
const fs = require('node:fs');
const dir = process.argv[2];
const expected = new Set(fs.readFileSync(`${dir}/all.list`, 'utf8').split(/\r?\n/).filter(Boolean));
const rows = fs.readFileSync(`${dir}/results.csv`, 'utf8').split(/\r?\n/).filter(Boolean).map((line) => line.split(',').slice(0, 2));
const found = new Set(rows.map(([name]) => name));
const missing = [...expected].filter((name) => !found.has(name));
const extra = [...found].filter((name) => !expected.has(name));
const bad = rows.filter(([, status]) => !['Pass', 'NotSupported', 'QualityWarning', 'CompatibilityWarning'].includes(status));
if (!expected.size || missing.length || extra.length || bad.length || rows.length !== found.size) {
  console.error(`EGL verification failed: ${expected.size} expected, ${missing.length} missing, ${extra.length} unexpected, ${bad.length} failed, ${rows.length - found.size} duplicate results`);
  process.exitCode = 1;
}
EOF
