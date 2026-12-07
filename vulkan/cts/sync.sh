#!/usr/bin/env bash
# Runs on the workstation: copies the emulator's sources and these scripts to the build server (never build output).
#   SSH_ASKPASS=$HOME/fxw-askpass.sh SSH_ASKPASS_REQUIRE=force ./sync.sh
# CTS_TREE=<name> copies to ~/<name> instead of ~/vk-emulator (use the same CTS_TREE for build-icd.sh and run.sh).
set -euo pipefail
host=${CTS_HOST:-agent@192.168.0.5}
ssh=(ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no "$host")
cd "$(dirname "$0")/../.."
tar cz --exclude=target --exclude='target-*' --exclude=node_modules --exclude='*.log' --exclude=__pycache__ Cargo.toml Cargo.lock crates vulkan test/fixtures | "${ssh[@]}" 'mkdir -p ~/'"${CTS_TREE:-vk-emulator}"'/twilight && tar xz -C ~/'"${CTS_TREE:-vk-emulator}"'/twilight'
tar cz -C vulkan/cts . | "${ssh[@]}" 'mkdir -p ~/vkcts-scripts && tar xz -C ~/vkcts-scripts'
