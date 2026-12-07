#!/bin/bash
# Runs the vitest suite against the Rust engine (the wasm build through the JS facade) ON THE BUILD SERVER.
#
#   run-vitest.sh <tree> [test files...]
#     <tree>        a directory on the server holding the repository files: src/, test/, tools/, vitest*.ts, package*.json,
#                   tsconfig.json and rust/crates/{platform-web,gpu-web}/js (vitest-remote.sh copies them there)
#     test files    paths like test/gl-validation.test.ts (default: test/rust/selected.txt)
#   env:  TWILIGHT_WASM   the wasm (default: ~/port-rust/target-p2-facade/wasm32-unknown-unknown/wasm/platform_web.wasm)
#         VT_NAME         use ~/port-rust/vitest-$VT_NAME as the working directory (parallel runs; default: vitest)
#         VITEST_MAX_WORKERS (default 3)
#
# Sets up ~/port-rust/vitest/ once (package.json + `npm ci` with Node 26 from ~/port-rust/node/bin), syncs the tree
# into the working directory, runs `vitest run --config vitest.rust.config.ts` on the NVIDIA Vulkan device pinned to
# the good cores inside builds.slice, and prints a per-file pass/fail summary (summarize-vitest.mjs).
set -u
shopt -s extglob
TREE="${1:?usage: run-vitest.sh <tree> [test files...]}"
shift
# Accept newline-delimited test lists (comments and blank lines are ignored).
if [ $# -gt 0 ]; then
  expanded=()
  for arg in "$@"; do
    if [ -f "$arg" ] && [[ "$arg" == *.txt ]]; then
      while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        line="${line##+([[:space:]])}"
        line="${line%%+([[:space:]])}"
        [ -n "$line" ] && expanded+=("$line")
      done < "$arg"
    else
      expanded+=("$arg")
    fi
  done
  set -- "${expanded[@]}"
fi
BASE="$HOME/port-rust/vitest"
DIR="$BASE${VT_NAME:+-$VT_NAME}"
WASM="${TWILIGHT_WASM:-$HOME/port-rust/target-p2-facade/wasm32-unknown-unknown/wasm/platform_web.wasm}"
export PATH="$HOME/port-rust/node/bin:$PATH"
[ -f "$WASM" ] || { echo "wasm not found: $WASM" >&2; exit 2; }

if [ ! -d "$BASE/node_modules/vitest" ]; then
  mkdir -p "$BASE"
  cp "$TREE/package.json" "$TREE/package-lock.json" "$BASE/"
  (cd "$BASE" && npm ci) || { echo "npm ci failed" >&2; exit 2; }
fi
mkdir -p "$DIR"
# The sources change every run; node_modules is shared.
rsync -a --delete --exclude node_modules --exclude 'rust/crates/*/target' --exclude results \
  "$TREE/src" "$TREE/test" "$TREE/tools" "$TREE/tsconfig.json" "$TREE/package.json" "$TREE/vitest.config.ts" "$TREE/vitest.rust.config.ts" "$DIR/" || exit 2
mkdir -p "$DIR/rust/crates"
for c in platform-web gpu-web; do
  mkdir -p "$DIR/rust/crates/$c"
  rsync -a --delete "$TREE/rust/crates/$c/js" "$DIR/rust/crates/$c/" || exit 2
done
[ "$DIR" = "$BASE" ] || ln -sfn "$BASE/node_modules" "$DIR/node_modules"

cd "$DIR" || exit 2
. "$HOME/twilight-cts/nvenv.sh"
export TWILIGHT_WASM="$WASM"
export VITEST_MAX_WORKERS="${VITEST_MAX_WORKERS:-3}"
if [ $# -gt 0 ]; then
  VITEST_RUST_INCLUDE="$(IFS=,; echo "$*")"
  export VITEST_RUST_INCLUDE
fi
mkdir -p results
OUT="results/vitest-$(date +%H%M%S).json"
echo "# node $(node --version); wasm $WASM ($(stat -c %s "$WASM") bytes); workers $VITEST_MAX_WORKERS"
systemd-run --user --slice=builds.slice --scope -q taskset -c 0,1,12-23 \
  npx vitest run --config vitest.rust.config.ts --reporter=json --outputFile="$OUT" > results/vitest.log 2>&1
rc=$?
node "$(dirname "$(readlink -f "$0")")/summarize-vitest.mjs" "$OUT" || { tail -40 results/vitest.log; exit 2; }
exit $rc
