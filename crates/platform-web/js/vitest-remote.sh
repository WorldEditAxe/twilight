#!/bin/sh
# Workstation side of run-vitest.sh: copies the repository files of a work copy to the build server and runs the
# vitest suite there against the Rust engine.
#   vitest-remote.sh <work copy dir> <server name> [test files...]
# e.g. vitest-remote.sh /home/agent/p2/w/facade p2-facade test/rust/facade.test.ts
# The wasm is the one `cargo.sh <copy> <name> build -p platform-web --target wasm32-unknown-unknown --profile wasm` built
# (~/port-rust/target-<name>/wasm32-unknown-unknown/wasm/platform_web.wasm), or $TWILIGHT_WASM (a server path).
src=${1:?work copy dir}; n=${2:?server name}; shift 2
rs=/home/agent/p2/bin/rs.sh
$rs "mkdir -p ~/port-rust/ws/$n/vt/rust/crates/platform-web ~/port-rust/ws/$n/vt/rust/crates/gpu-web" || exit 1
SSH_ASKPASS=/home/agent/p2/bin/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0 rsync -a --delete -e "ssh -o StrictHostKeyChecking=no" \
  --exclude node_modules --exclude results \
  "$src/src" "$src/test" "$src/tools" "$src/package.json" "$src/package-lock.json" "$src/tsconfig.json" "$src/vitest.config.ts" "$src/vitest.rust.config.ts" \
  "agent@192.168.0.5:port-rust/ws/$n/vt/" 2>&1 | tail -3
for c in platform-web gpu-web; do
  SSH_ASKPASS=/home/agent/p2/bin/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0 rsync -a --delete -e "ssh -o StrictHostKeyChecking=no" \
    "$src/rust/crates/$c/js" "agent@192.168.0.5:port-rust/ws/$n/vt/rust/crates/$c/" 2>&1 | tail -3
done
args=""
for f in "$@"; do args="$args '$f'"; done
$rs "VITEST_MAX_WORKERS=${VITEST_MAX_WORKERS:-3} TWILIGHT_WASM=\${TWILIGHT_WASM:-\$HOME/port-rust/target-$n/wasm32-unknown-unknown/wasm/platform_web.wasm} VT_NAME=$n bash ~/port-rust/ws/$n/vt/rust/crates/platform-web/js/run-vitest.sh ~/port-rust/ws/$n/vt $args"
