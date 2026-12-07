#!/usr/bin/env bash
# Rebuilds the .spv next to each GLSL source with the Vulkan SDK's glslang (Vulkan 1.2 environment, SPIR-V 1.5).
#   GLSLANG=/path/to/glslang ./regen.sh
set -euo pipefail
cd "$(dirname "$0")"
glslang=${GLSLANG:-/home/agent/bla-docker1/build/out/host/glslang/bin/glslang}
for f in *.vert *.frag *.comp *.tesc *.tese *.geom; do
    "$glslang" -V --target-env vulkan1.2 "$f" -o "$f.spv"
done
# SPIR-V assembly: what no GLSL front end emits (variable pointers).
spirv_as=${SPIRV_AS:-$(dirname "$glslang")/spirv-as}
for f in *.spvasm; do
    "$spirv_as" --target-env vulkan1.2 "$f" -o "${f%.spvasm}.spv"
done
# HLSL: glslang's HLSL front end puts the tessellation modes on the hull (control) shader only.
"$glslang" -D -V --target-env vulkan1.2 -S tesc -e main hull.tesc.hlsl -o hull.tesc.spv
"$glslang" -D -V --target-env vulkan1.2 -S tese -e main domain.tese.hlsl -o domain.tese.spv
# The geometry shader the CTS compiles from HLSL (positions as plain SV_POSITION inputs, not a gl_PerVertex block).
"$glslang" -D -V --target-env vulkan1.2 -S geom -e main position.geom.hlsl -o position.geom.spv
