#!/usr/bin/env bash
# Builds vkmark (the Vulkan benchmark) for the browser: wasm32, Vulkan through Twilight, with Assimp for its models.
#
#   ./build.sh                 # everything, into ../../static/ports/vkmark/
#   WORK=/tmp/v ./build.sh     # another work directory (downloads, sources, objects; default ./work)
#   JOBS=14 ./build.sh         # parallel compiles (default: nproc)
#
# Needs: bash, curl, git, python3, cmake, make, sha256sum. wasi-sdk is downloaded and checked against its SHA-256;
# vkmark, Vulkan-Headers (with vulkan.hpp), glm and Assimp are checked out at the commits below, vkmark with
# patches/*.patch applied. See README.md.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/../../static/ports/vkmark}"
JOBS="${JOBS:-$(nproc)}"
WEB_H="$HERE/../sdl2/include"               # web.h, the page's imports
MALLOC_WEB="$HERE/../sdl2/src/malloc_web.c" # the heap: Twilight's allocator

VKMARK_REPO=https://github.com/vkmark/vkmark.git
VKMARK_COMMIT=83a128d65b1adddfacb4fa2e555a7e90817a7266 # 2025-09-09
VULKAN_HEADERS_REPO=https://github.com/KhronosGroup/Vulkan-Headers.git
VULKAN_HEADERS_COMMIT=b5c8f996196ba4aa6d8f97e52b5d3b6e70f7e4e2 # v1.4.341, as vkQuake's
GLM_REPO=https://github.com/g-truc/glm.git
GLM_COMMIT=8d1fd52e5ab5590e2c81768ace50c72bae28f2ed # 1.0.3
ASSIMP_REPO=https://github.com/assimp/assimp.git
ASSIMP_COMMIT=a79ff6bbce54d3e01186a918dc6374ed55317426 # v6.0.6
WASI_SDK_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-x86_64-linux.tar.gz
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4

# Where the program finds its data (SPIR-V shaders, models, textures) in the page's file system: the manifest's files
# (data/...) go under /vkmark (the page's root).
DATA_DIR=/vkmark/data

# The program's data and stack live in the block the page reserves in Twilight's memory (loadTwilight({ reserve })),
# whose address depends only on Twilight's wasm; the page checks it against the manifest before running. Functions go
# into Twilight's table from PROGRAM_TABLE_BASE on.
REGION_BASE="${REGION_BASE:-18087952}"
TABLE_BASE=65536
STACK_SIZE=$((2 << 20))

mkdir -p "$WORK/dl" "$OUT"
cd "$WORK"

fetch() { # url sha256 file
	if [ ! -f "dl/$3" ] || ! echo "$2  dl/$3" | sha256sum -c --quiet - 2>/dev/null; then
		echo "downloading $1"
		curl -fsSL -o "dl/$3" "$1"
	fi
	echo "$2  dl/$3" | sha256sum -c --quiet -
}
checkout() { # dir repo commit
	if [ ! -d "$1" ]; then
		git init -q "$1"
		git -C "$1" fetch -q --depth 1 "$2" "$3"
		git -C "$1" checkout -q FETCH_HEAD
	fi
	git -C "$1" reset -q --hard "$3"
	git -C "$1" clean -qfdx
}

# -- tools and sources --------------------------------------------------------------------------------------------------
fetch "$WASI_SDK_URL" "$WASI_SDK_SHA" wasi-sdk.tar.gz
[ -d wasi-sdk ] || { mkdir wasi-sdk && tar xzf dl/wasi-sdk.tar.gz -C wasi-sdk --strip-components=1; }
checkout vkmark "$VKMARK_REPO" "$VKMARK_COMMIT"
checkout Vulkan-Headers "$VULKAN_HEADERS_REPO" "$VULKAN_HEADERS_COMMIT"
checkout glm "$GLM_REPO" "$GLM_COMMIT"
checkout assimp "$ASSIMP_REPO" "$ASSIMP_COMMIT"
for p in "$HERE"/patches/*.patch; do git -C vkmark apply --whitespace=nowarn "$p"; done

W="$WORK/wasi-sdk"
CC="$W/bin/clang"
CXX="$W/bin/clang++"
SYSROOT="$W/share/wasi-sysroot"
SRC="$WORK/vkmark/src"
B="$WORK/build"
rm -rf "$B"
mkdir -p "$B/obj" "$B/gen"

# vkmark and Assimp report errors with C++ exceptions (vulkan.hpp's vk::SystemError, Assimp's DeadlyImportError):
# WebAssembly exception handling (-fwasm-exceptions), in its current form (exnref, try_table): wasi-sdk's libc++,
# libc++abi and libunwind are built with it, and a module may not mix it with the legacy instructions clang still
# emits by default.
EH=(-fwasm-exceptions -mllvm -wasm-use-legacy-eh=false)
TARGET=(--target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -DNDEBUG -mbulk-memory -mnontrapping-fptoint -msign-ext
	-D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS)

# -- Assimp: the 3DS and PLY importers vkmark's models need, no exporters ------------------------------------------------
# (Its poly2tri uses std::ostream without including <ostream>, which libc++ no longer brings in through other headers.)
cmake -S assimp -B "$B/assimp" -G "Unix Makefiles" \
	-DCMAKE_TOOLCHAIN_FILE="$W/share/cmake/wasi-sdk-p1.cmake" -DWASI_SDK_PREFIX="$W" -DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_C_FLAGS="${TARGET[*]:1}" -DCMAKE_CXX_FLAGS="${TARGET[*]:1} ${EH[*]} -include ostream" \
	-DBUILD_SHARED_LIBS=OFF -DASSIMP_BUILD_TESTS=OFF -DASSIMP_BUILD_ASSIMP_TOOLS=OFF -DASSIMP_BUILD_SAMPLES=OFF \
	-DASSIMP_INSTALL=OFF -DASSIMP_NO_EXPORT=ON -DASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT=OFF \
	-DASSIMP_BUILD_3DS_IMPORTER=ON -DASSIMP_BUILD_PLY_IMPORTER=ON -DASSIMP_BUILD_ZLIB=ON \
	-DASSIMP_WARNINGS_AS_ERRORS=OFF -DASSIMP_INJECT_DEBUG_POSTFIX=OFF -DASSIMP_IGNORE_GIT_HASH=ON > "$B/assimp-cmake.log"
make -C "$B/assimp" -j"$JOBS" assimp > "$B/assimp-make.log"
ASSIMP_LIBS=$(find "$B/assimp" -name 'libassimp*.a' -o -name 'libzlibstatic*.a' | sort)
echo "assimp: $(echo $ASSIMP_LIBS | xargs -n1 basename | tr '\n' ' ')"

# -- vkmark ---------------------------------------------------------------------------------------------------------------
# The Vulkan format names (format_map_gen.h), from the registry, as meson.build does.
python3 "$SRC/gen_format_map.py" "$WORK/Vulkan-Headers/registry/vk.xml" "$B/gen/format_map_gen.h"
VERSION=$(sed -n "s/^ *version *: *'\([^']*\)'.*/\1/p" "$WORK/vkmark/meson.build" | head -1)

# meson.build's core, vkutil and scene sources and main.cpp, upstream's swapchain window system, and this port's web
# window system (web/*.cpp) in place of window_system_loader.cpp (dlopen'ed plugins). vulkan.hpp without its
# DynamicLoader (dlopen of libvulkan): the commands are called directly, as imports.
meson_files() { # variable
	python3 - "$SRC/meson.build" "$1" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
m = re.search(r'\b' + re.escape(sys.argv[2]) + r'\s*=\s*files\((.*?)\)', text, re.S)
print('\n'.join(re.findall(r"'([^']+)'", m.group(1))))
EOF
}
{
	meson_files core_sources | grep -v '^window_system_loader.cpp$'
	meson_files vkutil_sources
	meson_files scene_sources
	echo main.cpp
	echo ws/swapchain_window_system.cpp
} | sed "s#^#$SRC/#" > "$B/cxx-sources.txt"
ls "$HERE"/web/*.cpp >> "$B/cxx-sources.txt"
{ echo "$MALLOC_WEB"; ls "$HERE"/web/*.c; } > "$B/c-sources.txt"

CXXFLAGS=(
	"${TARGET[@]}" "${EH[@]}" -std=c++17
	-DVKMARK_WINDOW_SYSTEM_DIR='""' -DVKMARK_DATA_DIR="\"$DATA_DIR\"" -DVKMARK_VERSION_STR="\"$VERSION\""
	-DVULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL=0 -include "$SRC/pch/cpp_pch.h"
	-I"$SRC" -I"$SRC/ws" -I"$B/gen" -I"$HERE/web" -I"$WEB_H"
	-I"$WORK/Vulkan-Headers/include" -I"$WORK/glm" -I"$WORK/assimp/include" -I"$B/assimp/include"
	-Wno-deprecated-declarations
)
CFLAGS=("${TARGET[@]}" -std=gnu11 -include web.h -I"$WEB_H" -Wno-everything)
printf '%s\n' "${CXXFLAGS[@]}" > "$B/cxxflags.txt"
printf '%s\n' "${CFLAGS[@]}" > "$B/cflags.txt"
export B
build() { # flags-file compiler < sources
	xargs -a /dev/stdin -d '\n' -P "$JOBS" -I{} bash -c '
		f="{}"; o="$B/obj/$(echo "$f" | md5sum | cut -c1-8)-$(basename "${f%.*}").o"
		mapfile -t flags < "'"$1"'"
		"'"$2"'" "${flags[@]}" -c "$f" -o "$o" || { echo "FAILED: $f" >&2; exit 1; }'
}
build "$B/cflags.txt" "$CC" < "$B/c-sources.txt"
build "$B/cxxflags.txt" "$CXX" < "$B/cxx-sources.txt"
echo "compiled $(ls "$B"/obj/*.o | wc -l) objects"

# Linked into Twilight's memory: data and stack at REGION_BASE (the page's reserved block), the heap from Twilight's
# allocator (malloc_web.c), and into Twilight's function table (--import-table, from TABLE_BASE on). vulkan.hpp calls
# the vk* commands directly: each is an import the page binds to Twilight's export of that name.
"$CXX" "${TARGET[@]}" "${EH[@]}" "$B"/obj/*.o $ASSIMP_LIBS -o "$B/vkmark.wasm" \
	-Wl,--import-memory -Wl,--global-base="$REGION_BASE" -Wl,--no-stack-first -Wl,-z,stack-size="$STACK_SIZE" \
	-Wl,--allow-undefined -Wl,--export=__heap_base -Wl,--export=__data_end -Wl,--export=__stack_pointer \
	-Wl,--import-table -Wl,--table-base="$TABLE_BASE" -Wl,--strip-debug \
	-lunwind -lwasi-emulated-signal -lwasi-emulated-process-clocks -lm
# One kind of exception handling: browsers refuse a module that mixes the legacy instructions with try_table.
if "$W/bin/llvm-objdump" -d "$B/vkmark.wasm" | grep -qwE 'try|delegate|rethrow'; then
	echo "vkmark.wasm has legacy exception-handling instructions" >&2; exit 1
fi
python3 - "$B/vkmark.wasm" <<'EOF'
import sys
# Every import the program has must be Twilight's memory or function table, a WASI call, a vk* command, or the page's
# (web.h, twilight_*): an undefined symbol of the C or C++ library would show up here as an env import.
data = open(sys.argv[1], 'rb').read()
i = 8
def leb():
    global i
    v = s = 0
    while True:
        b = data[i]; i += 1; v |= (b & 0x7f) << s; s += 7
        if not b & 0x80: return v
def name():
    global i
    n = leb(); s = data[i:i + n].decode(); i += n; return s
bad, vk, counts = [], [], {}
while i < len(data):
    sid = data[i]; i += 1; size = leb(); end = i + size
    if sid == 2:
        for _ in range(leb()):
            mod, nm = name(), name(); kind = data[i]; i += 1
            if kind == 0: leb()
            elif kind == 1: i += 1; f = data[i]; i += 1; leb(); (leb() if f & 1 else None)
            elif kind == 2: f = data[i]; i += 1; leb(); (leb() if f & 1 else None)
            elif kind == 3: i += 2
            elif kind == 4: i += 1; leb()
            counts[mod] = counts.get(mod, 0) + 1
            if mod == 'env' and nm.startswith('vk'): vk.append(nm)
            ok = mod in ('wasi_snapshot_preview1', 'web', 'twilight') or (mod == 'env' and (nm in ('memory', '__indirect_function_table') or nm.startswith('vk')))
            if not ok: bad.append(f'{mod}.{nm}')
    i = end
print('imports:', ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
print('vulkan:', ' '.join(sorted(vk)))
if bad: sys.exit('undefined symbols that are not imports of the page: ' + ', '.join(bad))
EOF

# -- output: the program, its data (upstream's SPIR-V shaders, models, textures), the manifest ---------------------------
rm -rf "$OUT/data" "$OUT/vkmark.wasm" "$OUT/manifest.json"
cp "$B/vkmark.wasm" "$OUT/vkmark.wasm"
mkdir -p "$OUT/data/shaders"
cp "$WORK"/vkmark/data/shaders/*.spv "$OUT/data/shaders/"
cp -r "$WORK/vkmark/data/models" "$WORK/vkmark/data/textures" "$OUT/data/"
# The licences: vkmark's LGPL-2.1, and those of what is linked in (Assimp's BSD-3-Clause, glm's MIT, stb_image's
# MIT/public domain notice is in vkmark's source).
cp "$WORK/vkmark/COPYING-LGPL2.1" "$OUT/LICENSE-vkmark.txt"
cp "$WORK/assimp/LICENSE" "$OUT/LICENSE-assimp.txt"
cp "$WORK/glm/copying.txt" "$OUT/LICENSE-glm.txt"
python3 - "$OUT" "$VKMARK_COMMIT" "$VERSION" "$REGION_BASE" <<'EOF'
import hashlib, json, os, sys
out, commit, version, base = sys.argv[1:]
wasm = os.path.join(out, 'vkmark.wasm')
files = []
for root, _, names in os.walk(os.path.join(out, 'data')):
    for n in sorted(names):
        p = os.path.join(root, n)
        files.append({'path': os.path.relpath(p, out), 'size': os.path.getsize(p), 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()})
files.sort(key=lambda f: f['path'])
manifest = {
    'engine': {'name': 'vkmark', 'version': version, 'commit': commit},
    'wasm': {'file': 'vkmark.wasm', 'size': os.path.getsize(wasm), 'sha256': hashlib.sha256(open(wasm, 'rb').read()).hexdigest(), 'regionBase': int(base)},
    'files': files,
}
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
print(f'{out}: vkmark.wasm {manifest["wasm"]["size"] / 1048576:.1f} MiB, data {len(files)} files {sum(f["size"] for f in files) / 1048576:.1f} MiB')
EOF
