#!/usr/bin/env bash
# Builds PrBoom+ for the browser (wasm32, its OpenGL renderer through Twilight, SDL2 from ../sdl2) and the game data of
# the demo: id Software's DOOM shareware IWAD v1.9 (Episode 1), which id lets anyone redistribute.
#
#   ./build.sh                       # everything, into ../../static/ports/prboom/
#   WORK=/tmp/p ./build.sh           # another work directory (downloads, sources, objects; default ./work)
#   WASI_SDK=/opt/wasi-sdk ./build.sh  # an unpacked wasi-sdk 34 instead of downloading it
#   JOBS=14 ./build.sh               # parallel compiles (default: nproc)
#
# Needs: bash, curl, git, python3, a host C compiler (cc) for PrBoom+'s rdatawad, ar, zstd, xz, gzip, sha256sum, md5sum.
# The rest is downloaded and checked against its SHA-256 (wasi-sdk, SDL2 in ../sdl2/build-sdl2.sh, Mesa's GLU, the
# shareware WAD), and
# PrBoom+ is checked out at the commit below, with patches/*.patch applied. See README.md.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/../../static/ports/prboom}"
JOBS="${JOBS:-$(nproc)}"

PRBOOM_REPO=https://github.com/coelckers/prboom-plus.git
PRBOOM_COMMIT=969515162c5aebea4ad7a125ee178dcad3d576ad # v2.6.66
WASI_SDK_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-x86_64-linux.tar.gz
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
GLU_URL=https://archive.mesa3d.org/glu/glu-9.0.3.tar.xz
GLU_SHA=bd43fe12f374b1192eb15fe20e45ff456b9bc26ab57f0eee919f96ca0f8a330f
# DOOM1.WAD, shareware v1.9, as Debian/Ubuntu package it (unmodified, with id's licence and John Carmack's note that it
# is freely distributable in the package's copyright file). The WAD inside must be exactly v1.9: checked below.
DOOM_DEB_URL=http://archive.ubuntu.com/ubuntu/pool/multiverse/d/doom-wad-shareware/doom-wad-shareware_1.9.fixed-5_all.deb
DOOM_DEB_SHA=e1bf852017336240260465dea5975fa11e5f8c39c8de0fc1110e60b5a65178c6
DOOM1_WAD_SHA=1d7d43be501e67d927e415e0b8f3e29c3bf33075e859721816f652a526cac771
DOOM1_WAD_MD5=f0cefca49926d00903cf57551d901abe # the v1.9 shareware DOOM1.WAD, 4196020 bytes

# The program's data and stack live in the block the page reserves in Twilight's memory, loadTwilight({ reserve }):
# its first allocation, so its address depends only on Twilight's wasm (the page checks it before running).
REGION_BASE="${REGION_BASE:-18087952}"
# Its functions go into Twilight's function table from this index on (PROGRAM_TABLE_BASE of the package).
TABLE_BASE=65536
STACK_SIZE=$((4 << 20))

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
if [ -z "${WASI_SDK:-}" ]; then
	fetch "$WASI_SDK_URL" "$WASI_SDK_SHA" wasi-sdk.tar.gz
	[ -d wasi-sdk ] || { mkdir wasi-sdk && tar xzf dl/wasi-sdk.tar.gz -C wasi-sdk --strip-components=1; }
	WASI_SDK="$WORK/wasi-sdk"
fi
fetch "$GLU_URL" "$GLU_SHA" glu.tar.xz
fetch "$DOOM_DEB_URL" "$DOOM_DEB_SHA" doom-wad-shareware.deb
rm -rf glu doom
mkdir glu doom
tar xJf dl/glu.tar.xz -C glu --strip-components=1
(cd doom && ar x ../dl/doom-wad-shareware.deb data.tar.zst && zstd -dcq data.tar.zst | tar x \
	./usr/share/games/doom/doom1.wad ./usr/share/doc/doom-wad-shareware/copyright)
DOOM1_WAD="$WORK/doom/usr/share/games/doom/doom1.wad"
echo "$DOOM1_WAD_SHA  $DOOM1_WAD" | sha256sum -c --quiet -
echo "$DOOM1_WAD_MD5  $DOOM1_WAD" | md5sum -c --quiet -
if [ ! -d prboom-plus ]; then
	git init -q prboom-plus
	git -C prboom-plus fetch -q --depth 1 "$PRBOOM_REPO" "$PRBOOM_COMMIT"
	git -C prboom-plus checkout -q FETCH_HEAD
fi
git -C prboom-plus reset -q --hard "$PRBOOM_COMMIT"
git -C prboom-plus clean -qfdx
shopt -s nullglob
for p in "$HERE"/patches/*.patch; do git -C prboom-plus apply --whitespace=nowarn "$p"; done

CC="$WASI_SDK/bin/clang"
CXX="$WASI_SDK/bin/clang++"
SYSROOT="$WASI_SDK/share/wasi-sysroot"
SRC="$WORK/prboom-plus/prboom2"
B="$WORK/build"
PREFIX="$WORK/prefix"
rm -rf "$B"
mkdir -p "$B/obj" "$B/include/GL"

# -- SDL2 with the Twilight drivers ---------------------------------------------------------------------------------------
JOBS="$JOBS" "$HERE/../sdl2/build-sdl2.sh" "$WORK/sdl2" "$PREFIX" "$CC"

# GL/gl.h: SDL_opengl.h is Mesa's gl.h (and glext.h) as SDL ships it; GLU and PrBoom+ include <GL/gl.h>.
cat > "$B/include/GL/gl.h" <<'EOF'
/* <GL/gl.h> for the web build: SDL's copy of Mesa's gl.h and glext.h. The GL commands are the page's: Twilight's. */
#include <SDL_opengl.h>
EOF
cp "$WORK/glu/include/GL/glu.h" "$B/include/GL/"

# PrBoom+'s config.h (cmake/config.h.cin), for wasi-libc.
cat > "$B/include/config.h" <<'EOF'
#define PACKAGE_NAME "PrBoom-Plus"
#define PACKAGE_TARNAME "prboom-plus"
#define PACKAGE_VERSION "2.6.66"
#define PACKAGE_HOMEPAGE "https://github.com/coelckers/prboom-plus"
#define PACKAGE_STRING "PrBoom-Plus 2.6.66"
#define DOOMWADDIR "/doom"
#define PRBOOMDATADIR "/doom"
#define HAVE_GETOPT
#define HAVE_USLEEP
#define HAVE_MKSTEMP
#define HAVE_UNISTD_H
#define HAVE_DIRENT_H
#define SIMPLECHECKS
#define ZONEIDCHECK
EOF

# -wasm-enable-sjlj: GLU's tessellator recovers from errors with setjmp/longjmp (wasm exceptions, -lsetjmp).
COMMON=(--target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -DNDEBUG -D_GNU_SOURCE
	-D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_GETPID
	-fno-common -mbulk-memory -mnontrapping-fptoint -msign-ext -mllvm -wasm-enable-sjlj
	-I"$B/include" -I"$PREFIX/include/SDL2")
CFLAGS=("${COMMON[@]}" -std=gnu11 -ffast-math -DHAVE_CONFIG_H -Dstricmp=strcasecmp -Dstrnicmp=strncasecmp
	-DGL_DOOM -DUSE_SHADERS -DUSE_FBO_TECHNIQUE -DUSE_GLU_IMAGESCALE -DUSE_GLU_MIPMAP -DUSE_GLU_TESS -DUSE_EXPERIMENTAL_MUSIC
	-I"$SRC/src" -Wno-everything)
CXXFLAGS=("${COMMON[@]}" -std=gnu++14 -fno-exceptions -fno-rtti -ffast-math -DHAVE_CONFIG_H -Dstricmp=strcasecmp
	-Dstrnicmp=strncasecmp -I"$SRC/src" -Wno-everything)
GLUFLAGS=("${COMMON[@]}" -std=gnu99 -DLIBRARYBUILD -I"$WORK/glu/include" -I"$WORK/glu/src/include" -Wno-everything)

# -- the sources ------------------------------------------------------------------------------------------------------
# PrBoom+'s game (src/CMakeLists.txt: COMMON_SRC, d_client.c, w_memcache.c (no mmap), mus2mid, SDL/, PCSOUND's SDL
# driver, TEXTSCREEN, MUSIC, the GL renderer), GLU's tessellator and utility library, and the heap.
python3 - "$SRC/src/CMakeLists.txt" > "$B/sources.txt" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
def block(name):
    m = re.search(r'set\(%s\s*\n(.*?)\)' % name, text, re.S)
    return [w for w in m.group(1).split() if not w.startswith('$')]
srcs = block('COMMON_SRC') + ['d_client.c', 'w_memcache.c'] + block('MUS2MID_SRC') + block('SDLDOOM_SOURCES') \
     + ['PCSOUND/pcsound.c', 'PCSOUND/pcsound_sdl.c'] + block('TEXTSCREEN_SOURCES') + block('DOOMMUSIC_SOURCES')
gl = re.search(r'if\(OPENGL_FOUND AND OPENGL_GLU_FOUND\)\s*set\(SOURCES\s*\$\{SOURCES\}(.*?)\)', text, re.S).group(1).split()
for s in srcs + gl:
    if s.endswith(('.c', '.cpp')):
        print(s)
PY
{
	sed "s#^#$SRC/src/#" "$B/sources.txt"
	echo "$PREFIX/lib/twilight_malloc.c"
	ls "$HERE"/web/*.c
} > "$B/all-sources.txt"
ls "$WORK"/glu/src/libtess/*.c "$WORK"/glu/src/libutil/*.c | grep -v priorityq-heap.c > "$B/glu-sources.txt"

printf '%s\n' "${CFLAGS[@]}" > "$B/cflags.txt"
printf '%s\n' "${CXXFLAGS[@]}" > "$B/cxxflags.txt"
printf '%s\n' "${GLUFLAGS[@]}" > "$B/gluflags.txt"
export CC CXX B
compile() { # flags-file source
	local f="$2" o="$B/obj/$(echo "$2" | md5sum | cut -c1-8)-$(basename "${2%.*}").o" cc="$CC" flags
	mapfile -t flags < "$1"
	[[ "$f" == *.cpp ]] && cc="$CXX"
	"$cc" "${flags[@]}" -c "$f" -o "$o" || { echo "FAILED: $f" >&2; return 1; }
}
export -f compile
{ sed "s#^#$B/cflags.txt\t#" "$B/all-sources.txt" | grep -v '\.cpp$'; grep '\.cpp$' "$B/all-sources.txt" | sed "s#^#$B/cxxflags.txt\t#"; sed "s#^#$B/gluflags.txt\t#" "$B/glu-sources.txt"; } \
	| xargs -d '\n' -P "$JOBS" -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r flags src <<< "{}"; compile "$flags" "$src"'
echo "compiled $(ls "$B"/obj/*.o | wc -l) objects"

# -- link -------------------------------------------------------------------------------------------------------------------
# Into Twilight's memory: data and stack at REGION_BASE (the page's reserved block), the heap from Twilight's allocator
# (twilight_malloc.c), and into Twilight's function table (--import-table, from TABLE_BASE on). Every gl* command the
# program and GLU call is an import of env, which the page binds to Twilight's export of that name; the rest comes
# through SDL_GL_GetProcAddress (web.gl_proc).
"$CXX" --target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -fno-exceptions \
	"$B"/obj/*.o "$PREFIX/lib/libSDL2.a" -o "$B/prboom-plus.wasm" \
	-Wl,--import-memory -Wl,--global-base="$REGION_BASE" -Wl,--no-stack-first -Wl,-z,stack-size="$STACK_SIZE" \
	-Wl,--allow-undefined -Wl,--export=__heap_base -Wl,--export=__data_end -Wl,--export=__stack_pointer \
	-Wl,--import-table -Wl,--table-base="$TABLE_BASE" -Wl,--strip-debug \
	-lsetjmp -lwasi-emulated-signal -lwasi-emulated-mman -lwasi-emulated-process-clocks -lwasi-emulated-getpid -lm
python3 - "$B/prboom-plus.wasm" <<'EOF'
import sys
# Every import must be Twilight's memory, function table or allocator, a WASI call, a gl* command, or the page's (web.h).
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
            ok = mod in ('wasi_snapshot_preview1', 'web') or (mod == 'twilight' and nm in ('twilight_alloc', 'twilight_free')) \
                or (mod == 'env' and (nm in ('memory', '__indirect_function_table') or nm.startswith('gl')))
            if not ok: bad.append(f'{mod}.{nm}')
    i = end
print('imports:', ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
if bad: sys.exit('undefined symbols that are not imports of the page: ' + ', '.join(bad))
EOF

# -- prboom-plus.wad: PrBoom+'s own lumps, made by its rdatawad (built for this machine) as data/CMakeLists.txt does ----
cc -O2 -o "$B/rdatawad" -I"$B/include" "$SRC"/data/rd_*.c
python3 - "$SRC/data/CMakeLists.txt" > "$B/wad-args.txt" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
vars = {}
for m in re.finditer(r'set\((\w+)\s*(.*?)\)', text, re.S):
    words = re.findall(r'"[^"]*"|\S+', m.group(2))
    out = []
    for w in words:
        w = w.strip('"')
        ref = re.fullmatch(r'\$\{(\w+)\}', w)
        if ref: out += vars.get(ref.group(1), [])
        else: out.append(w)
    vars[m.group(1)] = out
print('\n'.join(vars['WAD_CMDLINE']))
PY
(cd "$SRC/data" && xargs -a "$B/wad-args.txt" -d '\n' "$B/rdatawad" -I "$SRC/data" -o "$B/prboom-plus.wad")

# -- output: the program, its WAD, the shareware IWAD (gzipped), the licences, the manifest ---------------------------------
rm -rf "$OUT"/prboom-plus.wasm "$OUT"/*.wad "$OUT"/*.wad.gz "$OUT"/manifest.json
cp "$B/prboom-plus.wasm" "$OUT/prboom-plus.wasm"
cp "$B/prboom-plus.wad" "$OUT/prboom-plus.wad"
gzip -9 -n -c "$DOOM1_WAD" > "$OUT/doom1.wad.gz"
cp "$SRC/COPYING" "$OUT/LICENSE-PrBoom-Plus.txt"
rm -f "$OUT/LICENSE-Freedoom.txt" "$OUT/CREDITS-Freedoom.txt"
{
	echo "DOOM shareware v1.9 (doom1.wad, md5 $DOOM1_WAD_MD5): id Software's licence, as shipped in"
	echo "$DOOM_DEB_URL"
	echo "(/usr/share/doc/doom-wad-shareware/copyright, unchanged below)."
	echo
	cat "$WORK/doom/usr/share/doc/doom-wad-shareware/copyright"
} > "$OUT/LICENSE-DOOM-shareware.txt"
# GLU's licence, the header of each of its files.
sed -n '1,/\*\//p' "$WORK/glu/src/libutil/glue.c" > "$OUT/LICENSE-GLU.txt"
python3 - "$OUT" "$B" "$DOOM1_WAD" "$REGION_BASE" "$PRBOOM_COMMIT" <<'EOF'
import hashlib, json, os, sys
out, b, iwad, base, commit = sys.argv[1:]
def entry(path, file, gz=False):
    data = open(file, 'rb').read()
    e = {'path': path, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    if gz: e['gzip'] = True
    return e
wasm = os.path.join(out, 'prboom-plus.wasm')
manifest = {
    'engine': {'name': 'PrBoom+', 'commit': commit},
    'wasm': {'file': 'prboom-plus.wasm', 'size': os.path.getsize(wasm), 'sha256': hashlib.sha256(open(wasm, 'rb').read()).hexdigest(), 'regionBase': int(base)},
    'files': [entry('prboom-plus.wad', os.path.join(out, 'prboom-plus.wad')), entry('doom1.wad', iwad, True)],
}
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
download = manifest['wasm']['size'] + os.path.getsize(os.path.join(out, 'prboom-plus.wad')) + os.path.getsize(os.path.join(out, 'doom1.wad.gz'))
print(f'{out}: prboom-plus.wasm {manifest["wasm"]["size"] / 1048576:.1f} MiB, doom1.wad {os.path.getsize(iwad) / 1048576:.1f} MiB '
      f'(gzip {os.path.getsize(os.path.join(out, "doom1.wad.gz")) / 1048576:.1f} MiB); download {download / 1048576:.1f} MiB')
EOF
