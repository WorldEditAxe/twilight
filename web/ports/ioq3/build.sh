#!/usr/bin/env bash
# Builds ioquake3 (the OpenGL 1 renderer) for the browser, OpenGL through Twilight, and the OpenArena data of the demo.
#
#   ./build.sh                 # everything, into ../../static/ports/ioq3/
#   WORK=/tmp/q ./build.sh     # another work directory (downloads, sources, objects; default ./work)
#   JOBS=14 ./build.sh         # parallel compiles (default: nproc)
#   WASI_SDK=~/wasi-sdk ./build.sh   # an unpacked wasi-sdk 34 instead of downloading it
#
# Needs: bash, curl, git, python3, unzip, zip, sha256sum. Everything else is downloaded and checked against its SHA-256
# (wasi-sdk, SDL2 through ../sdl2/build-sdl2.sh, OpenArena 0.8.8), and ioquake3 is checked out at the commit below,
# with patches/*.patch applied. See README.md.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/../../static/ports/ioq3}"
JOBS="${JOBS:-$(nproc)}"

IOQ3_REPO=https://github.com/ioquake/ioq3.git
IOQ3_COMMIT=52088b9eae247d8e321c8dc1fb49a879652854f9
WASI_SDK_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-x86_64-linux.tar.gz
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
OPENARENA_URL=https://download.tuxfamily.org/openarena/rel/088/openarena-0.8.8.zip
OPENARENA_SHA=5a8faf7f5b51f351b0a1618c06b6b98a5f1a6758f1d39818de2c87df2a0bac4a

# The program's data and stack live in the block the page reserves in Twilight's memory (loadTwilight({ reserve })):
# its first allocation, so its address depends only on Twilight's wasm. The address for @worldeditaxe/twilight-web
# 0.4.x, as the other ports.
REGION_BASE="${REGION_BASE:-18087952}"
# The program imports Twilight's function table and puts its own functions from this index on: the function pointers
# SDL_GL_GetProcAddress returns are entries of that table.
TABLE_BASE=65536
STACK_SIZE=$((8 << 20))

mkdir -p "$WORK/dl" "$OUT"
cd "$WORK"

fetch() { # url sha256 file
	if [ ! -f "dl/$3" ] || ! echo "$2  dl/$3" | sha256sum -c --quiet - 2>/dev/null; then
		echo "downloading $1"
		curl -fsSL --retry 3 -o "dl/$3" "$1"
	fi
	echo "$2  dl/$3" | sha256sum -c --quiet -
}

# -- tools and sources --------------------------------------------------------------------------------------------------
if [ -n "${WASI_SDK:-}" ]; then
	ln -sfn "$WASI_SDK" wasi-sdk
else
	fetch "$WASI_SDK_URL" "$WASI_SDK_SHA" wasi-sdk.tar.gz
	[ -d wasi-sdk ] || { mkdir wasi-sdk && tar xzf dl/wasi-sdk.tar.gz -C wasi-sdk --strip-components=1; }
fi
fetch "$OPENARENA_URL" "$OPENARENA_SHA" openarena-0.8.8.zip
if [ ! -d ioq3 ]; then
	git init -q ioq3
	git -C ioq3 fetch -q --depth 1 "$IOQ3_REPO" "$IOQ3_COMMIT"
	git -C ioq3 checkout -q FETCH_HEAD
fi
git -C ioq3 reset -q --hard "$IOQ3_COMMIT"
git -C ioq3 clean -qfdx
for p in "$HERE"/patches/*.patch; do git -C ioq3 apply --whitespace=nowarn "$p"; done

CC="$WORK/wasi-sdk/bin/clang"
SYSROOT="$WORK/wasi-sdk/share/wasi-sysroot"
SRC="$WORK/ioq3/code"
B="$WORK/build"

# SDL2 with Twilight's video, audio and timer drivers (shared by the ports).
JOBS="$JOBS" bash "$HERE/../sdl2/build-sdl2.sh" "$WORK/sdl2" "$WORK/sdl2/prefix" "$CC"
SDL="$WORK/sdl2/prefix"

rm -rf "$B"
mkdir -p "$B/obj"

# -- the engine -----------------------------------------------------------------------------------------------------------
# The client of cmake/client.cmake with the OpenGL 1 renderer linked in (cmake/renderer_gl1.cmake), as upstream's
# USE_RENDERER_DLOPEN=OFF build, without OpenAL, HTTP, VoIP, Mumble and Opus; the QVMs run in the bytecode interpreter
# (vm_interpreted.c: no compiler for wasm). net_ip.c is replaced by web/net_web.c (UDP through the page's WISP proxy,
# and the loopback); sys_unix.c is upstream's with patch 0001; the console is con_passive.c (stdout), as upstream's
# Emscripten build.
{
	for f in cm_load cm_patch cm_polylib cm_test cm_trace cmd common cvar files md4 md5 msg net_chan huffman q_math \
		q_shared unzip ioapi vm vm_interpreted; do echo "$SRC/qcommon/$f.c"; done
	for f in con_log con_passive sys_main sys_unix; do echo "$SRC/sys/$f.c"; done
	for f in sv_bot sv_client sv_ccmds sv_game sv_init sv_main sv_net_chan sv_snapshot sv_world; do echo "$SRC/server/$f.c"; done
	ls "$SRC"/botlib/*.c
	for f in cl_cgame cl_cin cl_console cl_input cl_keys cl_main cl_net_chan cl_parse cl_scrn cl_ui cl_avi snd_adpcm \
		snd_dma snd_mem snd_mix snd_wavelet snd_main snd_codec snd_codec_wav snd_codec_ogg snd_openal; do echo "$SRC/client/$f.c"; done
	for f in sdl_input sdl_snd sdl_gamma sdl_glimp; do echo "$SRC/sdl/$f.c"; done
	for f in tr_font tr_image_bmp tr_image_jpg tr_image_pcx tr_image_png tr_image_pvr tr_image_tga tr_noise puff; do
		echo "$SRC/renderercommon/$f.c"; done
	ls "$SRC"/renderergl1/tr_*.c
	ls "$HERE"/web/*.c
} > "$B/engine.txt"
{
	ls "$SRC"/thirdparty/zlib-*/*.c
	ls "$SRC"/thirdparty/jpeg-*/j*.c
	ls "$SRC"/thirdparty/libogg-*/src/*.c
	ls "$SRC"/thirdparty/libvorbis-*/lib/*.c
} > "$B/thirdparty.txt"

COMMON=(
	--target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -fno-strict-aliasing -fwrapv -fno-common
	-D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_GETPID -DNDEBUG
	-mbulk-memory -mnontrapping-fptoint -msign-ext -mllvm -wasm-enable-sjlj
)
INCLUDES=(
	-I"$SDL/include/SDL2" -I"$SRC/qcommon" -I"$HERE/web"
	-I"$(echo "$SRC"/thirdparty/zlib-*)" -I"$(echo "$SRC"/thirdparty/jpeg-*)"
	-I"$(echo "$SRC"/thirdparty/libogg-*)/include" -I"$(echo "$SRC"/thirdparty/libvorbis-*)/include"
	-I"$(echo "$SRC"/thirdparty/libvorbis-*)/lib"
)
ENGINE_FLAGS=(
	"${COMMON[@]}" "${INCLUDES[@]}" -DBOTLIB -DUSE_CODEC_VORBIS -DNO_GZIP -DUSE_INTERNAL_JPEG -DPRODUCT_VERSION='"1.36_web"'
	-Wno-unused-function -Wno-deprecated-non-prototype -Wno-format-security -Wno-incompatible-pointer-types
	-Wno-pointer-sign -Wno-unknown-pragmas -Wno-dangling-else
)
THIRDPARTY_FLAGS=("${COMMON[@]}" "${INCLUDES[@]}" -DNO_GZIP -w)
export CC B
printf '%s\n' "${ENGINE_FLAGS[@]}" > "$B/engine-flags.txt"
printf '%s\n' "${THIRDPARTY_FLAGS[@]}" > "$B/thirdparty-flags.txt"
compile_list() { # list flags-file
	xargs -a "$1" -d '\n' -P "$JOBS" -I{} bash -c '
		f="{}"; o="$B/obj/$(echo "$f" | md5sum | cut -c1-8)-$(basename "$f" .c).o"
		mapfile -t flags < "'"$2"'"
		"$CC" "${flags[@]}" -c "$f" -o "$o" || { echo "FAILED: $f" >&2; exit 1; }'
}
compile_list "$B/thirdparty.txt" "$B/thirdparty-flags.txt"
compile_list "$B/engine.txt" "$B/engine-flags.txt"
echo "compiled $(ls "$B"/obj/*.o | wc -l) objects"

# Linked into Twilight's memory: data and stack at REGION_BASE (the page's reserved block), the heap from Twilight's
# allocator (../sdl2/src/malloc_web.c), and into Twilight's function table (--import-table, from TABLE_BASE on). Every
# undefined gl* symbol is an import the page binds to Twilight's export of that name (SDL's video driver needs none
# itself; the renderer gets its functions from SDL_GL_GetProcAddress, entries of the shared table).
"$CC" "${COMMON[@]}" -c "$SDL/lib/twilight_malloc.c" -o "$B/malloc_web.o"
"$CC" --target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 \
	"$B"/obj/*.o "$B/malloc_web.o" "$SDL/lib/libSDL2.a" -o "$B/ioquake3.wasm" \
	-Wl,--import-memory -Wl,--global-base="$REGION_BASE" -Wl,--no-stack-first -Wl,-z,stack-size="$STACK_SIZE" \
	-Wl,--allow-undefined -Wl,--export=__heap_base -Wl,--export=__data_end -Wl,--export=__stack_pointer \
	-Wl,--import-table -Wl,--table-base="$TABLE_BASE" -Wl,--strip-debug \
	-lsetjmp -lwasi-emulated-signal -lwasi-emulated-mman -lwasi-emulated-process-clocks -lwasi-emulated-getpid -lm
python3 - "$B/ioquake3.wasm" <<'EOF'
import sys
# Every import the program has must be Twilight's memory or function table, a WASI call, a gl* command, the page's
# (web.h, twilight_*) or the WISP network's (web/net_web.c, the page's ioq3/wisp.ts).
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
            counts[mod] = counts.get(mod, 0) + 1
            ok = mod in ('wasi_snapshot_preview1', 'web', 'twilight', 'wisp') or (mod == 'env' and (nm in ('memory', '__indirect_function_table') or nm.startswith('gl')))
            if not ok: bad.append(f'{mod}.{nm}')
    i = end
print('imports:', ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
if bad: sys.exit('undefined symbols that are not imports of the page: ' + ', '.join(bad))
EOF
[ -n "${ENGINE_ONLY:-}" ] && { echo "$B/ioquake3.wasm"; exit 0; }

# -- the data -------------------------------------------------------------------------------------------------------------
# A subset of OpenArena 0.8.8's baseoa (tools/make_paks.py): everything but the alternative player skins, the
# attract-mode demos and the intro video, with these maps and what only the other maps use left out.
MAPS="oa_dm1 oa_dm2 oa_dm4 oa_dm7 aggressor oasago2"
rm -rf oa
mkdir oa
unzip -q dl/openarena-0.8.8.zip 'openarena-0.8.8/baseoa/*' openarena-0.8.8/COPYING openarena-0.8.8/CREDITS \
	openarena-0.8.8/README openarena-0.8.8/readme_088.txt -d oa
python3 "$HERE/tools/make_paks.py" oa/openarena-0.8.8/baseoa "$B/baseoa" $MAPS

# -- output: the program, the pk3s and the manifest the page reads (glport/runner.ts) ------------------------------------
rm -rf "$OUT/baseoa" "$OUT/ioquake3.wasm" "$OUT/manifest.json"
mkdir -p "$OUT/baseoa"
cp "$B/ioquake3.wasm" "$OUT/"
cp "$B"/baseoa/*.pk3 "$OUT/baseoa/"
# The licences go with the files they cover: ioquake3's GPL-2.0, OpenArena's GPL-2.0 (its README and credits list the
# artists and the few assets under other free licences).
cp "$WORK/ioq3/COPYING.txt" "$OUT/LICENSE-ioquake3.txt"
cp oa/openarena-0.8.8/COPYING "$OUT/LICENSE-OpenArena.txt"
cp oa/openarena-0.8.8/CREDITS "$OUT/CREDITS-OpenArena.txt"
cp oa/openarena-0.8.8/README "$OUT/README-OpenArena.txt"
cp oa/openarena-0.8.8/readme_088.txt "$OUT/README-OpenArena-0.8.8.txt"
python3 - "$OUT" "$REGION_BASE" "$IOQ3_COMMIT" <<'PY'
import hashlib, json, os, sys
out, base, commit = sys.argv[1:]
def entry(path):
    data = open(os.path.join(out, path), 'rb').read()
    return {'path': path, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
wasm = entry('ioquake3.wasm')
manifest = {
    'engine': {'name': 'ioquake3', 'commit': commit},
    'wasm': {'file': wasm['path'], 'size': wasm['size'], 'sha256': wasm['sha256'], 'regionBase': int(base)},
    'files': [entry('baseoa/' + p) for p in sorted(os.listdir(os.path.join(out, 'baseoa')))],
}
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
total = wasm['size'] + sum(f['size'] for f in manifest['files'])
print(f"{out}: ioquake3.wasm {wasm['size'] / 1048576:.1f} MiB, " + ', '.join(f"{f['path']} {f['size'] / 1048576:.1f} MiB" for f in manifest['files']) + f"; download {total / 1048576:.1f} MiB")
PY
