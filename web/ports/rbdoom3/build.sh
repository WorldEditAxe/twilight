#!/usr/bin/env bash
# Builds RBDOOM-3-BFG for the browser (wasm32, Vulkan through NVRHI and Twilight) and the demo's game data archive.
#
#   taskset -c 0,1,12-23 ./build.sh         # everything, into ../../static/ports/rbdoom3/
#   WORK=/tmp/d3 JOBS=14 ./build.sh          # another work directory (downloads, sources, objects; default ./work)
#   DEMO_EXE=/path/to/d3demo.exe ./build.sh  # the Doom 3 demo installer (2004): its data is the demo's level
#   GENERATED=/path/to/generated ...         # optional: the engine's converted files from a browser run (README)
#
# Needs: bash, curl, git, python3 (with Pillow, for the font), cmake and a host C++ compiler (for ShaderMake), unzip,
# sha256sum. Everything else is downloaded and checked against its SHA-256 (wasi-sdk, DirectXShaderCompiler, ninja,
# Liberation fonts), and RBDOOM-3-BFG is checked out at the commit below with its submodules, patches/*.patch applied.
# The Doom 3 demo installer is not downloaded by this script (its URL is not stable): give its path in DEMO_EXE.
# See README.md.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/../../static/ports/rbdoom3}"
JOBS="${JOBS:-$(nproc)}"
DEMO_EXE="${DEMO_EXE:-}"

RBDOOM_REPO=https://github.com/RobertBeckebans/RBDOOM-3-BFG.git
RBDOOM_COMMIT=ea29c006e84fedcc0e7c173c383a087ce0a8c0d5 # 2026-08-07, 1.6.0
WASI_SDK_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-x86_64-linux.tar.gz
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
DXC_URL=https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2607/linux_dxc_2026_07_29.x86_x64.tar.gz
DXC_SHA=55665c87824051ed4774ff3280a79ccbbb7d39243b9736ca5e98222134112d54
NINJA_URL=https://github.com/ninja-build/ninja/releases/download/v1.13.1/ninja-linux.zip
NINJA_SHA=
FONT_URL=https://github.com/liberationfonts/liberation-fonts/files/7261482/liberation-fonts-ttf-2.1.5.tar.gz
FONT_SHA=7191c669bf38899f73a2094ed00f7b800553364f90e2637010a69c0e268f25d0
DEMO_EXE_SHA=98640f6db9c443411e94bbfee3464a56999cbde3958c0da5ea7399158092f004
# The map the page starts (maps/game/<name>.map in the demo's pk4).
MAP=game/demo_mars_city1

# The program's data (32 MiB) and stack (8 MiB) live in the block the page reserves in Twilight's memory,
# loadTwilight({ reserve }): its first allocation, so its address depends only on Twilight's wasm. This is the address
# for @worldeditaxe/twilight-web 0.4.0 (rbdoom3.ts checks it before running).
REGION_BASE="${REGION_BASE:-18087952}"
STACK_SIZE=$((8 << 20))

mkdir -p "$WORK/dl" "$OUT"
cd "$WORK"

fetch() { # url sha256 file (an empty sha256 is printed, not checked)
	if [ ! -f "dl/$3" ]; then
		echo "downloading $1"
		curl -fsSL -o "dl/$3" "$1"
	fi
	if [ -n "$2" ]; then echo "$2  dl/$3" | sha256sum -c --quiet -; else sha256sum "dl/$3"; fi
}

# -- tools and sources --------------------------------------------------------------------------------------------------
fetch "$WASI_SDK_URL" "$WASI_SDK_SHA" wasi-sdk.tar.gz
fetch "$DXC_URL" "$DXC_SHA" dxc.tar.gz
fetch "$NINJA_URL" "$NINJA_SHA" ninja.zip
fetch "$FONT_URL" "$FONT_SHA" liberation-fonts.tar.gz
[ -d wasi-sdk ] || { mkdir wasi-sdk && tar xzf dl/wasi-sdk.tar.gz -C wasi-sdk --strip-components=1; }
[ -d dxc ] || { mkdir dxc && tar xzf dl/dxc.tar.gz -C dxc --strip-components=1; }
[ -x bin/ninja ] || { mkdir -p bin && unzip -q -o dl/ninja.zip -d bin && chmod +x bin/ninja; }
[ -d fonts ] || { mkdir fonts && tar xzf dl/liberation-fonts.tar.gz -C fonts --strip-components=1; }
if [ ! -d src ]; then
	git clone -q "$RBDOOM_REPO" src
	git -C src checkout -q "$RBDOOM_COMMIT"
	git -C src submodule update -q --init --depth 1 neo/extern/nvrhi neo/extern/ShaderMake
	git -C src/neo/extern/nvrhi submodule update -q --init --depth 1 thirdparty/Vulkan-Headers
fi
[ "$(git -C src rev-parse HEAD)" = "$RBDOOM_COMMIT" ] || { echo "unexpected RBDOOM-3-BFG commit"; exit 1; }
# the engine: patched afresh (dev-build.sh applies the patches and runs the engine's ninja build)
rm -f build/patches.sum
mkdir -p port && rsync -a --delete "$HERE"/ port/ --exclude work

# -- shaders: HLSL to SPIR-V with ShaderMake and DXC, as neo/compileshaders.cmake does ------------------------------------
if [ ! -x shadermake/ShaderMake ]; then
	mkdir -p shadermake
	(cd shadermake && PATH="$WORK/bin:$PATH" cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$WORK/shadermake" "$WORK/src/neo/extern/ShaderMake" > /dev/null && "$WORK/bin/ninja" ShaderMake > /dev/null)
fi
rm -rf shaders && mkdir shaders
(cd src/neo/shaders && "$WORK/shadermake/ShaderMake" --config=shaders.cfg --out="$WORK/shaders/spirv" --platform=SPIRV --binaryBlob \
	--outputExt=.bin --retryCount=20 -I . -D SPIRV --vulkanVersion=1.2 --shaderModel=6_0 -O3 --WX --matrixRowMajor \
	--tRegShift=0 --sRegShift=128 --bRegShift=256 --uRegShift=384 --compiler="$WORK/dxc/bin/dxc" > shadermake.log)
echo "shaders: $(find shaders -name '*.bin' | wc -l) SPIR-V blobs"

# -- the engine ----------------------------------------------------------------------------------------------------------
REGION_BASE=$REGION_BASE STACK_SIZE=$STACK_SIZE PIN="" "$HERE/tools/dev-build.sh" "$WORK" -j"$JOBS"
cp build/rbdoom3.wasm "$OUT/rbdoom3.wasm"

# -- the data --------------------------------------------------------------------------------------------------------------
# The demo's pk4, from its installer (a Wise installer: deflate streams, read by tools/wise-extract.py, never run).
[ -n "$DEMO_EXE" ] || { echo "DEMO_EXE: the path of the Doom 3 demo installer (d3demo.exe)"; exit 1; }
echo "$DEMO_EXE_SHA  $DEMO_EXE" | sha256sum -c --quiet -
[ -f demo/demo00.pk4 ] || python3 "$HERE/tools/wise-extract.py" "$DEMO_EXE" demo
# The fonts the BFG Edition has and the 2004 data has not, from Liberation Sans (SIL OFL 1.1).
python3 "$HERE/tools/make-font.py" fonts/LiberationSans-Regular.ttf extra Arial_Narrow
# RBDOOM's base/ (its defs, scripts and materials win), the fonts, the shaders, then the demo's files; in the order a
# run of the map first read them (tools/boot-order.txt, recorded with the page's trace()).
python3 "$HERE/tools/make-data.py" --out "$OUT" --exclude _tb/ --order "$HERE/tools/boot-order.txt" \
	src/base extra renderprogs2/spirv=shaders/spirv ${GENERATED:+generated=$GENERATED} demo/demo00.pk4
python3 "$HERE/tools/manifest.py" "$OUT" "$REGION_BASE" "$RBDOOM_COMMIT" "$MAP"
cp src/LICENSE.md "$OUT/LICENSE-RBDOOM-3-BFG.txt"
cp src/LICENSE_EXCEPTIONS.md "$OUT/LICENSE-EXCEPTIONS-RBDOOM-3-BFG.txt"
cp "$HERE/LICENSE-DOOM3-DEMO.txt" "$OUT/LICENSE-DOOM3-DEMO.txt"
cp src/neo/extern/nvrhi/LICENSE.txt "$OUT/LICENSE-NVRHI.txt"
cp fonts/LICENSE "$OUT/LICENSE-Liberation-Fonts-OFL.txt"
echo "done: $OUT (pack it with: node ports/pack-store.mjs rbdoom3)"
