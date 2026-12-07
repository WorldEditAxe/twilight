#!/bin/bash
# remote.sh sync | libs | env | run <twb args> | bg NAME <twb args> | log NAME | fetch | sh <command>
#
# Runs the game benchmarks on the build server (RTX 4060 Ti, 24 cores) instead of this workstation (iGPU, 8 GB of RAM); the
# microbenchmarks (`twb run micro`) stay here. The libraries come from server-build.sh (~/tw-bm on the server).
#
#   sync   copy the harness (this directory, without results) and the game installs ($TWB_GAMES here, without downloads and
#          per-run user directories) to ~/twb-run/bench and ~/twb-games on the server (incremental: only changes are sent)
#   libs   point ~/twb-run/vk at the Vulkan library built by `server-build.sh vk` (the ICD file and gpu process next to it)
#   env    write ~/twb-run/env.sh: the NVIDIA userspace of the server (~/twilight-cts/nvenv.sh), the paths twb reads, no GPU
#          wrapper (no sudo/render group needed there) and the pinning to the good cores (BUILD-SERVER.md)
#   run    `twb <args>` on the server in the foreground, e.g.  remote.sh run run games/supertuxkart -a gl -n 3
#   bg     the same, detached (setsid nohup), log in ~/twb-run/logs/NAME.log; `log NAME` follows it
#   fetch  copy the results back to ./results
#   sh     any command on the server with the environment of env.sh
set -e
HOST=${TW_BUILD_HOST:-agent@192.168.0.5}
export SSH_ASKPASS=${SSH_ASKPASS:-$HOME/fxw-askpass.sh} SSH_ASKPASS_REQUIRE=force
SSH_OPTS=(-o PreferredAuthentications=password -o PubkeyAuthentication=no -o StrictHostKeyChecking=no)
here=$(cd "$(dirname "$0")" && pwd)
GAMES=${TWB_GAMES:-$HOME/twb-games}
CORES=${TWB_SERVER_CORES:-0,1,12-23}

remote() { ssh "${SSH_OPTS[@]}" "$HOST" "$@" </dev/null; }
quote() { local a; for a in "$@"; do printf '%q ' "$a"; done; }
rsync_to() { rsync -a --info=stats1 -e "ssh ${SSH_OPTS[*]}" "$@" | grep -E 'Number of (regular )?files transferred|Total transferred file size' || true; }

sync_all() {
    remote 'mkdir -p ~/twb-run/bench ~/twb-run/logs ~/twb-games'
    rsync_to --exclude=results/ --exclude=__pycache__/ --exclude='server-build.sh' "$here/" "$HOST:twb-run/bench/"
    rsync_to --exclude='*.download' --exclude='*-user' --exclude='_user' "$GAMES/" "$HOST:twb-games/"
}

link_libs() {
    remote 'mkdir -p ~/twb-run/vk && cd ~/twb-run/vk && ln -sfn ~/tw-bm/vk-target target && cat > twilight_icd.json <<EOF
{
    "file_format_version": "1.0.0",
    "ICD": { "library_path": "/home/agent/twb-run/vk/target/release/libvk_api.so", "api_version": "1.4.0" }
}
EOF
ls -l ~/twb-run/vk/target/release/libvk_api.so ~/twb-run/vk/target/release/twilight-gpu | cut -c1-120'
}

write_env() {
    remote "mkdir -p ~/twb-run && cat > ~/twb-run/env.sh <<'EOF'
source /home/agent/twilight-cts/nvenv.sh
export TWB_GAMES=/home/agent/twb-games TWB_RESULTS=/home/agent/twb-run/results TWB_PROBE=/home/agent/twb-run/bench/probe/build
export TWILIGHT_GL_LIB=/home/agent/tw-bm/lib TWILIGHT_TARGET=/home/agent/twb-run/vk DAWN_DIR=/home/agent/dawn-twb/install
export TWB_GPU_WRAP=none TWB_TASKSET=$CORES TWB_HOST_ICD=\$VK_DRIVER_FILES TWB_EXTRA_LD=/home/agent/twilight-cts/nvroot/usr/lib/x86_64-linux-gnu:/home/agent/twb-libs
export TWB_DISPLAY=:99 TWB_MEM_CAP=14G
EOF
test -s ~/twb-run/env.sh && echo written ~/twb-run/env.sh"
}

case "${1:-}" in
    sync)  sync_all ;;
    libs)  link_libs ;;
    env)   write_env ;;
    run)   shift; remote "source ~/twb-run/env.sh && cd ~/twb-run/bench && ./twb $(quote "$@")" ;;
    bg)    name=${2:?name}; shift 2
           remote "{ source ~/twb-run/env.sh && cd ~/twb-run/bench && exec setsid ./twb $(quote "$@"); } > ~/twb-run/logs/$name.log 2>&1 < /dev/null & echo started $name" ;;
    log)   remote "tail -n ${LINES_SHOWN:-40} ~/twb-run/logs/${2:?name}.log" ;;
    fetch) mkdir -p "$here/results"; rsync -a -e "ssh ${SSH_OPTS[*]}" "$HOST:twb-run/results/" "$here/results/" && echo "results copied to $here/results" ;;
    sh)    shift; remote "source ~/twb-run/env.sh && $*" ;;
    *)     sed -n '2,19p' "$0"; exit 2 ;;
esac
