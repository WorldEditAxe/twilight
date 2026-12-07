#!/usr/bin/env bash
# Builds glmark2 (the OpenGL ES 2.0 flavour, glmark2-es2) for the browser: wasm32, OpenGL ES through Twilight.
#
#   ./build.sh                 # everything, into ../../static/ports/glmark2/
#   WORK=/tmp/g ./build.sh     # another work directory (downloads, sources, objects; default ./work)
#   JOBS=14 ./build.sh         # parallel compiles (default: nproc)
#
# Needs: bash, curl, git, python3, sha256sum. wasi-sdk is downloaded and checked against its SHA-256, glmark2 is
# checked out at the commit below with patches/*.patch applied; its bundled libpng, zlib and libjpeg-turbo are used.
# See README.md.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/../../static/ports/glmark2}"
JOBS="${JOBS:-$(nproc)}"
WEB_H="$HERE/../sdl2/include"           # web.h, the page's imports
MALLOC_WEB="$HERE/../sdl2/src/malloc_web.c" # the heap: Twilight's allocator

GLMARK2_REPO=https://github.com/glmark2/glmark2.git
GLMARK2_COMMIT=22c527cb0556f3a1ac4445aaa52cc532760928d5 # 2025-09-29
WASI_SDK_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-x86_64-linux.tar.gz
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4

# Where the program finds its data (shaders, models, textures) in the page's file system: the manifest's files (data/...)
# go under /glmark2 (the page's root).
DATA_PATH=/glmark2/data

# The program's data and stack live in the block the page reserves in Twilight's memory (loadTwilight({ reserve })),
# whose address depends only on Twilight's wasm; the page checks it against the manifest before running. Functions go
# into Twilight's table from PROGRAM_TABLE_BASE on, so the GL functions web_gl_proc returns are callable entries.
REGION_BASE="${REGION_BASE:-18087952}"
TABLE_BASE=65536
STACK_SIZE=$((1 << 20))

mkdir -p "$WORK/dl" "$OUT"
cd "$WORK"

fetch() { # url sha256 file
	if [ ! -f "dl/$3" ] || ! echo "$2  dl/$3" | sha256sum -c --quiet - 2>/dev/null; then
		echo "downloading $1"
		curl -fsSL -o "dl/$3" "$1"
	fi
	echo "$2  dl/$3" | sha256sum -c --quiet -
}

# -- tools and sources --------------------------------------------------------------------------------------------------
fetch "$WASI_SDK_URL" "$WASI_SDK_SHA" wasi-sdk.tar.gz
[ -d wasi-sdk ] || { mkdir wasi-sdk && tar xzf dl/wasi-sdk.tar.gz -C wasi-sdk --strip-components=1; }
if [ ! -d glmark2 ]; then
	git init -q glmark2
	git -C glmark2 fetch -q --depth 1 "$GLMARK2_REPO" "$GLMARK2_COMMIT"
	git -C glmark2 checkout -q FETCH_HEAD
fi
git -C glmark2 reset -q --hard "$GLMARK2_COMMIT"
git -C glmark2 clean -qfdx
for p in "$HERE"/patches/*.patch; do git -C glmark2 apply --whitespace=nowarn "$p"; done

CC="$WORK/wasi-sdk/bin/clang"
CXX="$WORK/wasi-sdk/bin/clang++"
SYSROOT="$WORK/wasi-sdk/share/wasi-sysroot"
SRC="$WORK/glmark2/src"
B="$WORK/build"
rm -rf "$B"
mkdir -p "$B/obj"

VERSION=$(sed -n "s/^ *version *: *'\([^']*\)'.*/\1/p" "$WORK/glmark2/meson.build" | head -1)

# -- the sources: meson.build's lists ----------------------------------------------------------------------------------
# common_sources (scenes, libmatrix, canvas, ...), the bundled libraries, glad's GLES 2 loader, main.cpp, and this
# port's native and GL state (web/*.cpp) in place of an X11/Wayland/DRM one with EGL.
meson_list() { # file variable
	python3 - "$1" "$2" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
m = re.search(r'\b' + re.escape(sys.argv[2]) + r'\s*=\s*\[(.*?)\]', text, re.S)
print('\n'.join(re.findall(r"'([^']+)'", m.group(1))))
EOF
}
{
	meson_list "$SRC/meson.build" common_sources | sed "s#^#$SRC/#"
	echo "$SRC/main.cpp"
	ls "$HERE"/web/*.cpp
} > "$B/cxx-sources.txt"
{
	meson_list "$SRC/libpng/meson.build" libpng_local_sources | sed "s#^#$SRC/libpng/#"
	meson_list "$SRC/zlib/meson.build" zlib_local_sources | sed "s#^#$SRC/zlib/#"
	meson_list "$SRC/libjpeg-turbo/meson.build" libjpeg_turbo_local_sources | sed "s#^#$SRC/libjpeg-turbo/#"
	echo "$SRC/glad/src/gles2.c"
	echo "$MALLOC_WEB"
	ls "$HERE"/web/*.c
} > "$B/c-sources.txt"

COMMON=(
	--target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -DNDEBUG
	-D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_GETPID
	-mbulk-memory -mnontrapping-fptoint -msign-ext -mllvm -wasm-enable-sjlj
	-I"$SRC/glad/include" -I"$SRC/libpng" -I"$SRC/zlib" -I"$SRC/libjpeg-turbo" -I"$WEB_H"
)
CXXFLAGS=(
	"${COMMON[@]}" -std=c++17 -fno-exceptions
	-DGLMARK2_USE_GLESv2 -DGLMARK2_USE_WEB -DGLMARK2_EXECUTABLE='"glmark2-es2-web"'
	-DGLMARK_VERSION="\"$VERSION\"" -DGLMARK_DATA_PATH="\"$DATA_PATH\""
	-I"$SRC" -I"$SRC/libmatrix" -I"$SRC/scene-ideas" -I"$SRC/scene-terrain" -I"$HERE/web"
	-Wno-deprecated-declarations
)
# zlib's gz* files need unistd.h for lseek's prototype (an implicit one has the wrong type); malloc_web.c calls
# web_fatal, declared in web.h.
CFLAGS=("${COMMON[@]}" -std=gnu11 -DZ_HAVE_UNISTD_H -include web.h -Wno-everything)
printf '%s\n' "${CXXFLAGS[@]}" > "$B/cxxflags.txt"
printf '%s\n' "${CFLAGS[@]}" > "$B/cflags.txt"
export CC CXX B
build() { # flags-file compiler source...
	local flags="$1" comp="$2"; shift 2
	xargs -a /dev/stdin -d '\n' -P "$JOBS" -I{} bash -c '
		f="{}"; o="$B/obj/$(echo "$f" | md5sum | cut -c1-8)-$(basename "${f%.*}").o"
		mapfile -t flags < "'"$flags"'"
		"'"$comp"'" "${flags[@]}" -c "$f" -o "$o" || { echo "FAILED: $f" >&2; exit 1; }'
}
build "$B/cflags.txt" "$CC" < "$B/c-sources.txt"
build "$B/cxxflags.txt" "$CXX" < "$B/cxx-sources.txt"
echo "compiled $(ls "$B"/obj/*.o | wc -l) objects"

# Linked into Twilight's memory: data and stack at REGION_BASE (the page's reserved block), the heap from Twilight's
# allocator (malloc_web.c), and into Twilight's function table (--import-table, from TABLE_BASE on). Each gl* command
# is reached through glad's pointers, which web_gl_proc fills with Twilight's table entries.
"$CXX" --target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -fno-exceptions \
	"$B"/obj/*.o -o "$B/glmark2-es2.wasm" \
	-Wl,--import-memory -Wl,--global-base="$REGION_BASE" -Wl,--no-stack-first -Wl,-z,stack-size="$STACK_SIZE" \
	-Wl,--allow-undefined -Wl,--export=__heap_base -Wl,--export=__data_end -Wl,--export=__stack_pointer \
	-Wl,--import-table -Wl,--table-base="$TABLE_BASE" -Wl,--strip-debug \
	-lsetjmp -lwasi-emulated-signal -lwasi-emulated-process-clocks -lwasi-emulated-getpid -lm
python3 - "$B/glmark2-es2.wasm" <<'EOF'
import sys
# Every import the program has must be Twilight's memory or function table, a WASI call, or the page's (web.h,
# twilight_*): an undefined symbol of the C or C++ library would show up here as an env import.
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
bad = []
counts = {}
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
            ok = mod in ('wasi_snapshot_preview1', 'web', 'twilight') or (mod == 'env' and nm in ('memory', '__indirect_function_table'))
            if not ok: bad.append(f'{mod}.{nm}')
    i = end
print('imports:', ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
if bad: sys.exit('undefined symbols that are not imports of the page: ' + ', '.join(bad))
EOF

# -- output: the program, its data, the manifest ---------------------------------------------------------------------------
rm -rf "$OUT/data" "$OUT/glmark2-es2.wasm" "$OUT/manifest.json"
cp "$B/glmark2-es2.wasm" "$OUT/glmark2-es2.wasm"
cp -r "$WORK/glmark2/data" "$OUT/data"
rm -f "$OUT/data/meson.build"
# The licences: glmark2's GPL-3.0, the SGI Free Software License B of the ideas scene, and the bundled libraries'.
cp "$WORK/glmark2/COPYING" "$OUT/LICENSE-glmark2.txt"
cp "$WORK/glmark2/COPYING.SGI" "$OUT/LICENSE-glmark2-SGI.txt"
cp "$SRC/libpng/LICENSE" "$OUT/LICENSE-libpng.txt"
cp "$SRC/libjpeg-turbo/LICENSE.md" "$OUT/LICENSE-libjpeg-turbo.txt"
sed -n '/Copyright/,$p' "$SRC/zlib/zlib.h" | sed -n '1,/\*\//p' > "$OUT/LICENSE-zlib.txt"
python3 - "$OUT" "$GLMARK2_COMMIT" "$VERSION" "$REGION_BASE" <<'EOF'
import hashlib, json, os, sys
out, commit, version, base = sys.argv[1:]
wasm = os.path.join(out, 'glmark2-es2.wasm')
files = []
for root, _, names in os.walk(os.path.join(out, 'data')):
    for n in sorted(names):
        p = os.path.join(root, n)
        files.append({'path': os.path.relpath(p, out), 'size': os.path.getsize(p), 'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()})
files.sort(key=lambda f: f['path'])
manifest = {
    'engine': {'name': 'glmark2', 'version': version, 'commit': commit},
    'wasm': {'file': 'glmark2-es2.wasm', 'size': os.path.getsize(wasm), 'sha256': hashlib.sha256(open(wasm, 'rb').read()).hexdigest(), 'regionBase': int(base)},
    'files': files,
}
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
print(f'{out}: glmark2-es2.wasm {manifest["wasm"]["size"] / 1048576:.1f} MiB, data {len(files)} files {sum(f["size"] for f in files) / 1048576:.1f} MiB')
EOF
