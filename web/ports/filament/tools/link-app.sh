#!/bin/bash
# Compiles the viewer (src/) and links it with Filament's libraries into filament.wasm, a module that runs inside
# Twilight's linear memory as the playground's C programs do:
#   --import-memory                 the memory is Twilight's
#   --global-base=$GLOBAL_BASE      data and stack in the block the page reserves with loadTwilight({ reserve })
#   --import-table --table-base     its functions in Twilight's function table, from PROGRAM_TABLE_BASE on: the function
#                                   pointers of Twilight's vkGetInstanceProcAddr are callable here (BlueVK loads through it)
#   vk* / twilight_* imports        bound by name to Twilight's exports (the WSI ones to the page's JavaScript)
#   wasi_snapshot_preview1 imports  Emscripten's standalone libc (fd_write, clock_time_get ...): a few lines in the page
# Emscripten's libraries and headers are used, without its JavaScript runtime and without dlmalloc (src/runtime.c).
#
#   link-app.sh <filament source> <wasm build dir> <out dir>
set -euo pipefail
FIL=$1
BUILD=$2
OUT=$3
HERE=$(cd "$(dirname "$0")/.." && pwd)
# loadTwilight({ reserve: RESERVE }) returns this address with @worldeditaxe/twilight-web 0.4.1 (the first allocation
# of the module; filament.ts checks it before instantiating).
GLOBAL_BASE=${GLOBAL_BASE:-18087952}
# PROGRAM_TABLE_BASE of the package: the program's functions come after Twilight's in Twilight's table.
TABLE_BASE=65536
STACK=${STACK:-4194304}

: "${EMSDK:?source emsdk_env.sh first}"
SYSROOT=$EMSDK/upstream/emscripten/cache/sysroot
LLVM=$EMSDK/upstream/bin
mkdir -p "$OUT" "$BUILD/app"
# What may stay undefined (an import): the canvas surface (the page's window system) and Twilight's allocator. The Vulkan
# commands come from vkGetInstanceProcAddr (BlueVKTwilight.cpp imports it).
{ echo vkCreateCanvasSurfaceTWILIGHT; echo twilight_alloc; echo twilight_free; } > "$BUILD/app/imports.txt"

INC=(
  -I"$FIL/filament/include" -I"$FIL/filament/backend/include" -I"$FIL/libs/utils/include" -I"$FIL/libs/math/include"
  -I"$FIL/libs/bluevk/include" -I"$FIL/libs/gltfio/include" -I"$FIL/libs/camutils/include" -I"$FIL/libs/image/include"
  -I"$FIL/libs/ktxreader/include" -I"$FIL/libs/filabridge/include" -I"$FIL/third_party/robin-map/include"
  -I"$BUILD/filament" -I"$BUILD/filament/backend"
)
FLAGS=(-O2 -fno-exceptions -fno-rtti -DNDEBUG -DFILAMENT_DRIVER_SUPPORTS_VULKAN -mbulk-memory -mnontrapping-fptoint)

em++ -std=c++20 "${FLAGS[@]}" "${INC[@]}" -c "$HERE/src/viewer.cpp" -o "$BUILD/app/viewer.o"
em++ -std=c++20 "${FLAGS[@]}" "${INC[@]}" -c "$HERE/src/VulkanPlatformTwilight.cpp" -o "$BUILD/app/platform.o"
emcc "${FLAGS[@]}" -c "$HERE/src/runtime.c" -o "$BUILD/app/runtime.o"

LIBS=(
  filament/libfilament.a filament/backend/libbackend.a libs/bluevk/libbluevk.a libs/filabridge/libfilabridge.a
  libs/filaflat/libfilaflat.a libs/gltfio/libgltfio_core.a libs/geometry/libgeometry.a libs/camutils/libcamutils.a
  libs/ktxreader/libktxreader.a libs/image/libimage.a libs/uberz/libuberzlib.a libs/utils/libutils.a libs/math/libmath.a
  third_party/basisu/tnt/libbasis_transcoder.a third_party/draco/tnt/libdracodec.a
  third_party/meshoptimizer/tnt/libmeshoptimizer.a third_party/mikktspace/libmikktspace.a
  third_party/smol-v/tnt/libsmol-v.a third_party/stb/tnt/libstb.a third_party/zstd/tnt/libzstd.a
)

# The page calls the fv_* exports (export_name in viewer.cpp) and __wasm_call_ctors; everything else is internal.
"$LLVM/wasm-ld" -o "$OUT/filament.wasm" \
  --import-memory --no-entry --global-base="$GLOBAL_BASE" --no-stack-first -z stack-size="$STACK" \
  --import-table --table-base="$TABLE_BASE" --export=__wasm_call_ctors --export=__heap_base --export=__data_end --export=__stack_pointer \
  --gc-sections --strip-debug --allow-undefined-file="$BUILD/app/imports.txt" \
  "$BUILD/app/viewer.o" "$BUILD/app/platform.o" "$BUILD/app/runtime.o" \
  "${LIBS[@]/#/$BUILD/}" "${LIBS[@]/#/$BUILD/}" "${LIBS[@]/#/$BUILD/}" \
  -L"$SYSROOT/lib/wasm32-emscripten" -lstandalonewasm-nocatch -lstubs -lc -lclang_rt.builtins \
  -lc++-noexcept -lc++abi-noexcept
echo "linked $OUT/filament.wasm ($(stat -c %s "$OUT/filament.wasm") bytes)"
