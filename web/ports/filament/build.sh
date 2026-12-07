#!/bin/bash
# Builds Filament for Twilight (Vulkan backend, wasm32) and the demo's assets, into static/ports/filament/.
#
#   ./build.sh                       # everything, in $WORK (default ./.work), output in $OUT
#   ./remote.sh                      # the same on the build server (see README.md), output copied back
#
# Steps (each skipped when its output exists; delete it to redo):
#   1. Filament v1.81.0 (FILAMENT_COMMIT), the patches/ applied, BlueVK's platform file for Twilight
#      (src/BlueVKTwilight.cpp)
#   2. emsdk (EMSDK_VERSION) and ninja
#   3. host tools, natively (matc, cmgen, resgen, uberz ...): clang with libc++ (HOST_LIBCXX: a directory holding
#      include/c++/v1 and lib/libc++.a when the system has none)
#   4. Filament's libraries for wasm32 (Emscripten toolchain, -DWASM=1, Vulkan on, OpenGL off, materials as SPIR-V for
#      the desktop shader model)
#   5. filament.wasm: the viewer (src/) linked into Twilight's memory (tools/link-app.sh)
#   6. the ground material (matc), gltfio's ubershader archive, the models (glTF-Sample-Assets at ASSETS_COMMIT), the
#      environments (Poly Haven HDRIs through cmgen), manifest.json
#
# Environment: WORK, OUT, JOBS, PIN (a prefix for heavy commands, e.g. "taskset -c 0,1,12-23"), HOST_LIBCXX.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/.work}
OUT=${OUT:-$HERE/../../static/ports/filament}
JOBS=${JOBS:-$(nproc)}
PIN=${PIN:-}

FILAMENT_TAG=v1.81.0
FILAMENT_COMMIT=22c5385ad79d62893d2c49b8fa9b2c0f9112b1cc
EMSDK_VERSION=7.0.1
NINJA_VERSION=1.13.1
ASSETS_COMMIT=e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea
# Bytes the page reserves in Twilight's memory for the module's data and stack (loadTwilight({ reserve })), and the
# address that block has with @worldeditaxe/twilight-web 0.4.1 (filament.ts checks it).
RESERVE=16777216
export GLOBAL_BASE=${GLOBAL_BASE:-18087952}

mkdir -p "$WORK" "$OUT"
cd "$WORK"
FIL=$WORK/filament
log() { printf '\n== %s\n' "$*"; }

# -- 1. Filament ------------------------------------------------------------------------------------------------------
if [ ! -d "$FIL" ]; then
  log "Filament $FILAMENT_TAG"
  git clone -q --depth 1 --branch "$FILAMENT_TAG" https://github.com/google/filament.git "$FIL"
  [ "$(git -C "$FIL" rev-parse HEAD)" = "$FILAMENT_COMMIT" ] || { echo "unexpected Filament commit"; exit 1; }
  for p in "$HERE"/patches/*.patch; do git -C "$FIL" apply "$p"; done
fi
cp "$HERE/src/BlueVKTwilight.cpp" "$FIL/libs/bluevk/src/"
rm -f "$FIL/libs/bluevk/src/BlueVKTwilightTable.inc"

# -- 2. emsdk, ninja --------------------------------------------------------------------------------------------------
if [ ! -d emsdk ]; then
  log "emsdk $EMSDK_VERSION"
  git clone -q --depth 1 https://github.com/emscripten-core/emsdk.git
  (cd emsdk && ./emsdk install "$EMSDK_VERSION" > /dev/null && ./emsdk activate "$EMSDK_VERSION" > /dev/null)
fi
if [ ! -x bin/ninja ]; then
  mkdir -p bin
  curl -sfL -o ninja.zip "https://github.com/ninja-build/ninja/releases/download/v$NINJA_VERSION/ninja-linux.zip"
  python3 -c 'import zipfile; zipfile.ZipFile("ninja.zip").extractall("bin")' && chmod +x bin/ninja && rm ninja.zip
fi
export PATH=$WORK/bin:$PATH

# -- 3. host tools ----------------------------------------------------------------------------------------------------
if [ ! -x host/tools/matc/matc ]; then
  log "host tools"
  mkdir -p host
  CXXFLAGS_HOST=""; LDFLAGS_HOST=""
  if [ -n "${HOST_LIBCXX:-}" ]; then
    CXXFLAGS_HOST="-nostdinc++ -isystem $HOST_LIBCXX/include/c++/v1 -Wno-unused-command-line-argument"
    LDFLAGS_HOST="-L$HOST_LIBCXX/lib"
  fi
  (cd host && CC=clang CXX=clang++ cmake -G Ninja "$FIL" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="$CXXFLAGS_HOST" -DCMAKE_EXE_LINKER_FLAGS="$LDFLAGS_HOST" \
      -DFILAMENT_SKIP_SAMPLES=ON -DFILAMENT_SUPPORTS_VULKAN=OFF -DFILAMENT_SUPPORTS_OPENGL=OFF \
      -DFILAMENT_BUILD_TESTING=OFF -DFILAMENT_SKIP_SDL2=ON -DFILAMENT_SUPPORTS_XCB=OFF -DFILAMENT_SUPPORTS_XLIB=OFF \
      -DFILAMENT_EXPORT_PREBUILT_EXECUTABLES=ON -DFILAMENT_EXPORT_PREBUILT_EXECUTABLES_DIR=out/host-tools > /dev/null
    $PIN ninja -j"$JOBS" matc cmgen resgen uberz glslminifier filamesh mipgen)
fi

# -- 4. Filament for wasm32 + Vulkan ----------------------------------------------------------------------------------
# shellcheck disable=SC1091
source emsdk/emsdk_env.sh > /dev/null 2>&1
if [ ! -f wasm/libs/gltfio/libgltfio_core.a ]; then
  log "Filament libraries (wasm32, Vulkan)"
  mkdir -p wasm
  (cd wasm && cmake -G Ninja "$FIL" -DCMAKE_TOOLCHAIN_FILE="$EMSDK/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake" \
      -DCMAKE_BUILD_TYPE=Release -DWASM=1 -DFILAMENT_SUPPORTS_VULKAN=ON -DFILAMENT_SUPPORTS_OPENGL=OFF \
      -DFILAMENT_MATC_TARGET=desktop -DFILAMENT_BUILD_TESTING=OFF -DFILAMENT_SKIP_SAMPLES=ON \
      -DFILAMENT_IMPORT_PREBUILT_EXECUTABLES_DIR=out/host-tools > /dev/null
    $PIN ninja -j"$JOBS" filament gltfio_core uberarchive ktxreader camutils image stb)
fi

# -- 5. filament.wasm -------------------------------------------------------------------------------------------------
log "filament.wasm"
$PIN "$HERE/tools/link-app.sh" "$FIL" "$WORK/wasm" "$OUT"

# -- 6. assets --------------------------------------------------------------------------------------------------------
log "materials"
host/tools/matc/matc -a vulkan -p desktop -o "$OUT/ground.filamat" "$HERE/src/ground.mat"
cp wasm/libs/gltfio/default.uberz "$OUT/"

log "models"
if [ ! -d gsa ]; then
  git clone -q --filter=blob:none --sparse https://github.com/KhronosGroup/glTF-Sample-Assets.git gsa
  git -C gsa checkout -q "$ASSETS_COMMIT"
fi
python3 - "$HERE/assets.json" > models.txt <<'EOF'
import json, sys
for m in json.load(open(sys.argv[1]))['models']: print(m['id'], m['src'])
EOF
git -C gsa sparse-checkout set $(awk '{ split($2, p, "/"); print p[1] "/" p[2] }' models.txt)
if ! python3 -c 'import PIL' 2> /dev/null && [ ! -d pylib ]; then
  url=$(curl -s https://pypi.org/pypi/pillow/json | python3 -c 'import json, sys, sysconfig
tag = "cp%d%d" % sys.version_info[:2]
print([u["url"] for u in json.load(sys.stdin)["urls"] if f"{tag}-{tag}-manylinux" in u["filename"] and "x86_64" in u["filename"]][0])')
  curl -sfL -o pillow.whl "$url" && python3 -c 'import zipfile; zipfile.ZipFile("pillow.whl").extractall("pylib")'
fi
mkdir -p "$OUT/models"
while read -r id src; do
  case "$src" in
    *.glb) cp "gsa/$src" "$OUT/models/$id.glb" ;;
    *.gltf) PYTHONPATH=$WORK/pylib python3 "$HERE/tools/pack-glb.py" "gsa/$src" "$OUT/models/$id.glb" --quality 88 ;;
  esac
done < models.txt

log "environments"
mkdir -p hdri "$OUT/ibl"
python3 - "$HERE/assets.json" > ibls.txt <<'EOF'
import json, sys
for e in json.load(open(sys.argv[1]))['ibls']: print(e['id'], e['polyhaven'])
EOF
while read -r id ph; do
  [ -f "hdri/$ph.hdr" ] || curl -sfL -o "hdri/$ph.hdr" "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/${ph}_2k.hdr"
  rm -rf "cm/$id"
  # Reflections and irradiance (spherical harmonics) at 256 as gltf_viewer's; the background at 512, unblurred.
  $PIN host/tools/cmgen/cmgen -q --deploy="cm/$id/ibl" --format=ktx --size=256 --extract-blur=0.1 "hdri/$ph.hdr"
  $PIN host/tools/cmgen/cmgen -q --deploy="cm/$id/sky" --format=ktx --size=512 "hdri/$ph.hdr"
  # (cmgen names its files after the --deploy directory)
  cp "cm/$id/ibl/ibl_ibl.ktx" "$OUT/ibl/${id}_ibl.ktx"
  cp "cm/$id/sky/sky_skybox.ktx" "$OUT/ibl/${id}_skybox.ktx"
done < ibls.txt

python3 "$HERE/tools/manifest.py" "$OUT" "$HERE/assets.json" "$FILAMENT_COMMIT" "${FILAMENT_TAG#v}" "$RESERVE"
# Cloudflare serves files up to 25 MiB.
find "$OUT" -type f -size +25M | grep . && { echo "files over 25 MiB"; exit 1; }
log "done: $OUT"
