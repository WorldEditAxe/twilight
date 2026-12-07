# Shared by the CTS scripts. Meant to run on the build server (192.168.0.5), inside `~/hosttools/enter`.
export CTS_TAG=${CTS_TAG:-vulkan-cts-1.4.7.0}
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export CTS_DIR=${CTS_DIR:-$HOME/vkcts}
export CTS_BUILD=${CTS_BUILD:-$CTS_DIR/build}
# Memory cap of everything the CTS runs: the machine's builds.slice belongs to the project builds and is left alone.
export CTS_MEMORY_MAX=${CTS_MEMORY_MAX:-5G}
export CTS_MEMORY_HIGH=${CTS_MEMORY_HIGH:-4G}
# CPUs 2-11 of this machine mis-execute: only 0,1 and 12-23.
export CTS_CPUS=${CTS_CPUS:-0,1,12-23}
export CTS_JOBS=${CTS_JOBS:-3}
# Every device a test creates keeps file descriptors of the graphics driver: the default limit of 1024 ends a long run.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

# capped <command...>: lowest priority, pinned, in a scope of its own with a hard memory cap.
capped() {
    systemd-run --user --scope --quiet -p MemoryMax="$CTS_MEMORY_MAX" -p MemoryHigh="$CTS_MEMORY_HIGH" -p MemorySwapMax=0 -p CPUWeight=1 -- \
        nice -n 19 taskset -c "$CTS_CPUS" "$@"
}

# The emulator (copy of ../ on the server) and what it builds.
# CTS_TREE names the copy (default vk-emulator): a second copy lets a quick try run while a sweep uses the first.
export CTS_TREE=${CTS_TREE:-vk-emulator}
export VK_SRC=${VK_SRC:-$HOME/$CTS_TREE/twilight}
export VK_TARGET=${VK_TARGET:-$HOME/$CTS_TREE/target}
export DAWN_DIR=${DAWN_DIR:-$HOME/dawn-build/install}

# Makes the Vulkan loader (and so deqp-vk) use the emulator's driver.
use_icd() {
    export VK_DRIVER_FILES=$VK_TARGET/twilight_icd.json VK_ICD_FILENAMES=$VK_TARGET/twilight_icd.json
    export LD_LIBRARY_PATH=$DAWN_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
}
export MUSTPASS=${MUSTPASS:-$CTS_DIR/external/vulkancts/mustpass/main}
