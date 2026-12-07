#!/usr/bin/env bash
# Builds the Vulkan driver (libvk_api.so) and its GPU process (twilight-gpu, Dawn, beside the library) and writes the
# driver's ICD manifest.
#   ./build-icd.sh
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$VK_SRC"
# The release settings the driver had as a workspace of its own (no LTO, 16 codegen units, no debug info), which the CTS
# sweeps ran against; the workspace's release profile (thin LTO) is the GL libraries'.
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=false \
    CARGO_TARGET_DIR="$VK_TARGET" capped cargo build --release -j 2 -p vk-api -p gpu-remote --features vk-api/dawn
cat > "$VK_TARGET/twilight_icd.json" <<JSON
{
    "file_format_version": "1.0.0",
    "ICD": { "library_path": "$VK_TARGET/release/libvk_api.so", "api_version": "1.4.0" }
}
JSON
echo "ICD manifest: $VK_TARGET/twilight_icd.json"
