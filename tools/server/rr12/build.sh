#!/bin/bash
# rr12: GPU process (gpu-remote) + inline guard layer build and tests.
set -e
source /home/agent/wgpu2ogl-cts/nvenv.sh
export PATH=/home/agent/.cargo/bin:/home/agent/port-rust/node/bin:$PATH
export CARGO_TARGET_DIR=/home/agent/rr12/target CARGO_BUILD_JOBS=8 DAWN_DIR=/home/agent/dawn-build/install CARGO_TERM_COLOR=never NO_GLVND=1
cd /home/agent/rr12/repo/rust/crates/platform-desktop
bash native/build-libs.sh /home/agent/rr12/lib
cd /home/agent/rr12/repo/rust
cargo test --release -p gpu-remote -p vk-inline-guard -p gpu -p gl-shader -p gl-core -- --nocapture > /home/agent/rr12/unit-tests.log 2>&1
echo BUILD-DONE
