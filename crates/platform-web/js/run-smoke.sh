#!/bin/bash
# Runs the browser-build smoke test on the build server (Node 26, Dawn as navigator.gpu through `webgpu`).
#   bash ~/port-rust/ws/webplat/rust/crates/platform-web/js/run-smoke.sh [path/to/platform_web.wasm]
# Copies platform-web/js and gpu-web/js side by side below ~/port-rust/smoke (so `import 'webgpu'` resolves to
# ~/port-rust/node_modules and `../../gpu-web/js/...` resolves as in the repository), then runs the smoke test with
# JSPI and with the loader forced off JSPI (Node 26 has no flag to turn JSPI off).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATES="$(cd "$HERE/../.." && pwd)"
WASM="${1:-$HOME/port-rust/target-webplat/wasm32-unknown-unknown/wasm/platform_web.wasm}"
DEST="$HOME/port-rust/smoke"
. ~/twilight-cts/nvenv.sh
NODE="$HOME/port-rust/node/bin/node"
rm -rf "$DEST"; mkdir -p "$DEST/platform-web" "$DEST/gpu-web"
cp -r "$CRATES/platform-web/js" "$DEST/platform-web/js"
cp -r "$CRATES/gpu-web/js" "$DEST/gpu-web/js"
cd "$DEST/platform-web/js" || exit 1
echo "# node $($NODE --version); wasm $WASM ($(stat -c %s "$WASM") bytes)"
rc=0
echo "=== JSPI (default)"
taskset -c 0,1,12-23 "$NODE" smoke.mjs "$WASM" || rc=1
echo "=== no JSPI (loader option jspi: false)"
taskset -c 0,1,12-23 "$NODE" smoke.mjs "$WASM" --no-jspi || rc=1
echo "=== Vulkan (JSPI), with GL in the same module"
taskset -c 0,1,12-23 "$NODE" vk-smoke.mjs "$WASM" || rc=1
exit $rc
