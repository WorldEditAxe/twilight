#!/bin/bash
# server-build.sh gl | vk | all | fetch | test <cargo test args>
#
# Builds Twilight's libraries (and runs its unit tests) on the build server instead of this workstation (8 GB of RAM: a release
# build here competes with the games being measured). The game benchmarks run on the server too (remote.sh), on the libraries built in
# ~/tw-bm there; `fetch` copies them here for the microbenchmarks, which run on this workstation's iGPU.
#
#   gl     build libtwilight.so, twilight-gpu, libtwilight_vklayer.so in ~/tw-bm/lib on the server
#   vk     build libvk_api.so in ~/tw-bm/vk-target/release on the server
#   all    both
#   fetch  copy the built libraries to $TWILIGHT_GL_LIB (default ~/gl-local/lib) and $TWILIGHT_TARGET/target/release (default ~/vk-local)
#   test   cargo test --release <args> in the server's copy of the tree (e.g.  test -p gl-core buffers::)
#   vktest the same in the Vulkan workspace (e.g.  vktest -p vk-core)
#   (test and vktest run with TWILIGHT_SUBMIT_US=0: unit tests compare recorded submissions, which the 1 ms submit interval would split)
#   webcheck  cargo check of the browser build (platform-web for wasm32-unknown-unknown): shared crates must compile there
#   websmoke  build the browser wasm (platform-web, profile wasm) in ~/tw-bm/web-target and run platform-web/js/run-smoke.sh on it
#          (Node with Dawn's `webgpu` package as navigator.gpu, JSPI and no JSPI)
#   guestcheck  cargo check of the browser-Linux guest's drivers (wasm32-unknown-linux-musl, `browser` features: vk-api and
#          platform-desktop) with the guest's own Rust toolchain ($TW_GUEST_RUST on the server, default ~/bla-vk3/build/out/rust)
#   (TW_FETCH=1 makes gl, vk and all fetch what they built)
#
# The sources are copied to ~/tw-bm on the server (target directories stay there: builds are incremental). Builds run pinned to
# the server's good cores in its builds.slice (see ~/.claude/BUILD-SERVER.md). Libraries are installed by rename, so programs that
# have the old ones mapped keep running. The server's libraries find Dawn through $DAWN_DIR/lib here (twb sets LD_LIBRARY_PATH).
set -e
HOST=${TW_BUILD_HOST:-agent@192.168.0.5}
export SSH_ASKPASS=${SSH_ASKPASS:-$HOME/fxw-askpass.sh} SSH_ASKPASS_REQUIRE=force
SSH_OPTS=(-o PreferredAuthentications=password -o PubkeyAuthentication=no -o StrictHostKeyChecking=no)
here=$(cd "$(dirname "$0")/.." && pwd)
GL_LIB=${TWILIGHT_GL_LIB:-$HOME/gl-local/lib}
VK_DIR=${TWILIGHT_TARGET:-$HOME/vk-local}/target/release

remote() { ssh "${SSH_OPTS[@]}" "$HOST" "$@" </dev/null; }

sync_sources() {
    cd "$here"
    remote 'mkdir -p ~/tw-bm'
    rsync -aR --exclude='target/' --exclude='/vulkan/target-*/' --exclude='/vulkan/cts' -e "ssh ${SSH_OPTS[*]}" crates test Cargo.toml Cargo.lock vulkan "$HOST:tw-bm/"
}

fetch() { # remote path, local dir, name
    scp -q "${SSH_OPTS[@]}" "$HOST:$1" "$2/.new-$3"
    mv -f "$2/.new-$3" "$2/$3"
}

# (The build and the run use the Dawn that was copied to ~/dawn-twb/install: the local build of Dawn with the worker-pool patch of
# examples/raytracer/dawn-patches; the bindings are generated from its headers. The lock is the one of the benchmark runs.)
SERVER_SETUP='source ~/tw-tools/env.sh; export DAWN_DIR=$HOME/dawn-twb/install CARGO_BUILD_JOBS=14 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=14 CARGO_PROFILE_RELEASE_DEBUG=line-tables-only'

server_cargo() { # shell commands run on the server in the builds slice, pinned, holding the benchmark lock
    remote "flock /tmp/twb-gpu.lock systemd-run --user --scope -q --slice=builds.slice taskset -c 0,1,12-23 bash -c '$SERVER_SETUP; $1'"
}

fetch_gl() {
    mkdir -p "$GL_LIB"
    for f in libtwilight.so twilight-gpu libtwilight_vklayer.so; do fetch "tw-bm/lib/$f" "$GL_LIB" "$f"; done
    for l in libEGL.so.1 libEGL.so libGL.so.1 libGL.so libOpenGL.so.0 libOpenGL.so libGLESv2.so.2 libGLESv2.so libGLESv1_CM.so.1 libGLESv1_CM.so libGLX.so.0 libGLX.so; do
        ln -sf libtwilight.so "$GL_LIB/$l"
    done
    echo "gl libraries installed in $GL_LIB"
}

fetch_vk() {
    mkdir -p "$VK_DIR"
    fetch "tw-bm/vk-target/release/libvk_api.so" "$VK_DIR" libvk_api.so
    fetch "tw-bm/vk-target/release/twilight-gpu" "$VK_DIR" twilight-gpu
    echo "vulkan library installed in $VK_DIR"
}

build_gl() {
    server_cargo 'export CARGO_TARGET_DIR=$HOME/tw-bm/target; cd ~/tw-bm/crates/platform-desktop && bash native/build-libs.sh $HOME/tw-bm/lib 2>&1 | tail -n 25'
    [ -z "${TW_FETCH:-}" ] || fetch_gl
}

build_vk() {
    server_cargo 'export CARGO_TARGET_DIR=$HOME/tw-bm/vk-target; cd ~/tw-bm/vulkan && cargo build --release -p vk-api -p gpu-remote --features vk-api/dawn 2>&1 | tail -n 25'
    [ -z "${TW_FETCH:-}" ] || fetch_vk
}

case "${1:-}" in
    gl)   sync_sources; build_gl ;;
    vk)   sync_sources; build_vk ;;
    all)  sync_sources; build_gl; build_vk ;;
    fetch) fetch_gl; fetch_vk ;;
    test) shift; sync_sources; server_cargo "export TWILIGHT_SUBMIT_US=0 CARGO_TARGET_DIR=\$HOME/tw-bm/target; cd ~/tw-bm && cargo test --release $* 2>&1 | grep -E \"^test result|FAILED|panicked|^error|left:|right:|^failures:\"" ;;
    webcheck) shift; sync_sources; server_cargo "export CARGO_TARGET_DIR=\$HOME/tw-bm/web-target; cd ~/tw-bm && cargo check --target wasm32-unknown-unknown -p platform-web $* 2>&1 | grep -E \"^(error|warning: unused)|^ *--> |Finished|could not compile\" | head -60" ;;
    websmoke) shift; sync_sources; server_cargo "export CARGO_TARGET_DIR=\$HOME/tw-bm/web-target; cd ~/tw-bm && cargo build --target wasm32-unknown-unknown -p platform-web --profile wasm $* 2>&1 | grep -E \"^error|^ *--> |Finished|could not compile\" | head -40; bash ~/tw-bm/crates/platform-web/js/run-smoke.sh \$HOME/tw-bm/web-target/wasm32-unknown-unknown/wasm/platform_web.wasm 2>&1 | tail -n 60" ;;
    guestcheck) shift; sync_sources; server_cargo "g=\${TW_GUEST_RUST:-\$HOME/bla-vk3/build/out/rust}; export PATH=\$g/bin:\$PATH RUSTC=\$g/bin/rustc CARGO_TARGET_DIR=\$HOME/tw-bm/guest-target TWILIGHT_NO_NATIVE=1; f() { cargo check --offline --target wasm32-unknown-linux-musl --no-default-features --features browser \"\$@\" 2>&1 | grep -E \"^(error|warning: unused)|^ *--> |Finished|could not compile\" | head -60; }; rustc -V; cd ~/tw-bm/vulkan && f -p vk-api $*; cd ~/tw-bm && f -p platform-desktop $*" ;;
    vktest) shift; sync_sources; server_cargo "export TWILIGHT_SUBMIT_US=0 CARGO_TARGET_DIR=\$HOME/tw-bm/vk-target; cd ~/tw-bm/vulkan && cargo test --release $* 2>&1 | grep -E \"^test result|FAILED|panicked|^error|left:|right:|^failures:\"" ;;
    *)    sed -n '2,13p' "$0"; exit 2 ;;
esac
