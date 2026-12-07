#!/bin/sh
# Runs tests-c/run.sh on the build server inside the memory-limited slice, pinned to the good CPUs.
# Run it ON the server: ~/port-rust/ws/<name>/rust/crates/platform-desktop/tests-c/srv.sh [args of run.sh]
# The cargo target dir is ~/port-rust/target-<name> (the workspace dir name), or $CARGO_TARGET_DIR.
here=$(cd "$(dirname "$0")" && pwd)
name=$(basename "$(cd "$here/../../../.." && pwd)")
export PATH=$HOME/.cargo/bin:$HOME/port-rust/node/bin:$PATH
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/port-rust/target-$name} CARGO_BUILD_JOBS=6 DAWN_DIR=$HOME/dawn-build/install CARGO_TERM_COLOR=never
exec systemd-run --user --slice=builds.slice --scope -q taskset -c 0,1,12-23 "$here/run.sh" "$@"
