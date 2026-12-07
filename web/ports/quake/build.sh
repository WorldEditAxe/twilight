#!/usr/bin/env bash
# Builds vkQuake for the browser (wasm32, Vulkan through Twilight) and the demo's data, id Software's Quake shareware.
#
#   ./build.sh                 # everything, into ../../static/ports/quake/
#   WORK=/tmp/q ./build.sh     # another work directory (downloads, sources, objects; default ./work)
#   JOBS=14 ./build.sh         # parallel compiles (default: nproc)
#   ENGINE_WASM=/path/vkquake.wasm ./build.sh   # reuse an engine built by this script (same commit, patches and
#                              # REGION_BASE: the page checks the base), and only redo the data and the output
#
# Needs: bash, curl, git, python3, make, a host C compiler (cc) for vkQuake's two build tools and lhasa, unzip, gzip,
# split, sha256sum, md5sum. Everything else is downloaded and checked against its SHA-256 (wasi-sdk, glslang,
# Vulkan-Headers, the Quake shareware, lhasa), and
# vkQuake is checked out at the commit below, with patches/*.patch applied. See README.md.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/../../static/ports/quake}"
JOBS="${JOBS:-$(nproc)}"

VKQUAKE_REPO=https://github.com/Novum/vkQuake.git
VKQUAKE_COMMIT=cd49f016939242e2e50276fe2881ff71278f12c3
WASI_SDK_URL=https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-34/wasi-sdk-34.0-x86_64-linux.tar.gz
WASI_SDK_SHA=b761e3a0721dbae9c09a0059e5fdb2bf917d1b4a8a7b430fb3b5aafb0984b2c4
GLSLANG_URL=https://github.com/KhronosGroup/glslang/releases/download/16.6.0/glslang-16.6.0-linux-x86_64-release.tar.gz
GLSLANG_SHA=2c34071f56ecf39d16233294d3739cf43f981fd39080f2fd9dccb782101191ce
VULKAN_HEADERS_REPO=https://github.com/KhronosGroup/Vulkan-Headers.git
VULKAN_HEADERS_COMMIT=b5c8f996196ba4aa6d8f97e52b5d3b6e70f7e4e2 # v1.4.341
# Quake shareware v1.06 (Episode 1, "Dimension of the Doomed"), as id Software released it: quake106.zip holds
# resource.1, an LHA self-extracting archive with id1/pak0.pak and the licence texts. The pak is shipped unmodified
# (the shareware licence allows only that), and checked: its size, MD5 (the well-known v1.06 one) and SHA-256.
QUAKE_URL=https://archive.org/download/Quake_802/quake106.zip
QUAKE_SHA=ec6c9d34b1ae0252ac0066045b6611a7919c2a0d78a3a66d9387a8f597553239
PAK0_SIZE=18689235
PAK0_MD5=5906e5998fc3d896ddaf5e6a62e03abb
PAK0_SHA=35a9c55e5e5a284a159ad2a62e0e8def23d829561fe2f54eb402dbc0a9a946af
LHASA_URL=https://github.com/fragglet/lhasa/releases/download/v0.4.0/lhasa-0.4.0.tar.gz
LHASA_SHA=a7fc883c304c508562fb93fa307a4c342b0c886fcc265f28b92dc0c39220c5b3

# The program's data and stack live in the block the page reserves in Twilight's memory, loadTwilight({ reserve }):
# its first allocation, so its address depends only on Twilight's wasm (the page checks it before running). This is
# the address for @worldeditaxe/twilight-web 0.4.0 and 0.4.1.
REGION_BASE="${REGION_BASE:-18087952}"
# The program imports Twilight's function table and puts its own functions from this index on (PROGRAM_TABLE_BASE of
# the package): the function pointers vkGetInstanceProcAddr returns are entries the program can call.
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
fetch "$WASI_SDK_URL" "$WASI_SDK_SHA" wasi-sdk.tar.gz
fetch "$GLSLANG_URL" "$GLSLANG_SHA" glslang.tar.gz
fetch "$QUAKE_URL" "$QUAKE_SHA" quake106.zip
fetch "$LHASA_URL" "$LHASA_SHA" lhasa.tar.gz
[ -d wasi-sdk ] || { mkdir wasi-sdk && tar xzf dl/wasi-sdk.tar.gz -C wasi-sdk --strip-components=1; }
[ -d glslang ] || { mkdir glslang && tar xzf dl/glslang.tar.gz -C glslang; }
if [ ! -x lhasa/src/lha ]; then
	rm -rf lhasa && mkdir lhasa && tar xzf dl/lhasa.tar.gz -C lhasa --strip-components=1
	(cd lhasa && ./configure -q --disable-shared >/dev/null && make -s -j"$JOBS" >/dev/null)
fi
if [ ! -d Vulkan-Headers ]; then
	git init -q Vulkan-Headers
	git -C Vulkan-Headers fetch -q --depth 1 "$VULKAN_HEADERS_REPO" "$VULKAN_HEADERS_COMMIT"
	git -C Vulkan-Headers checkout -q FETCH_HEAD
fi
if [ ! -d vkQuake ]; then
	git init -q vkQuake
	git -C vkQuake fetch -q --depth 1 "$VKQUAKE_REPO" "$VKQUAKE_COMMIT"
	git -C vkQuake checkout -q FETCH_HEAD
fi
git -C vkQuake reset -q --hard "$VKQUAKE_COMMIT"
git -C vkQuake clean -qfdx
for p in "$HERE"/patches/*.patch; do git -C vkQuake apply --whitespace=nowarn "$p"; done

CC="$WORK/wasi-sdk/bin/clang"
SYSROOT="$WORK/wasi-sdk/share/wasi-sysroot"
GLSLANG="$WORK/glslang/bin/glslangValidator"
SRC="$WORK/vkQuake"
B="$WORK/build"

if [ -n "${ENGINE_WASM:-}" ]; then
	cp "$ENGINE_WASM" "$WORK/engine-reused.wasm"
	rm -rf "$B"
	mkdir -p "$B"
	cp "$WORK/engine-reused.wasm" "$B/vkquake.wasm"
	echo "reusing the engine $ENGINE_WASM (linked for REGION_BASE=$REGION_BASE, which the page checks)"
else
rm -rf "$B"
mkdir -p "$B/shaders" "$B/obj"

# -- shaders: GLSL to SPIR-V to C arrays, as meson.build does (without spirv-opt) ---------------------------------------
cc -O2 -o "$B/bintoc" "$SRC/Shaders/bintoc.c" -lm
cc -O2 -o "$B/mkpak" "$SRC/Misc/vq_pak/mkpak.c"
python3 "$HERE/tools/meson_lists.py" "$SRC/meson.build" shaders > "$B/shaders.txt"
python3 - "$B/shaders.txt" "$GLSLANG" "$B/bintoc" "$SRC" "$B/shaders" "$JOBS" <<'PY'
import concurrent.futures, subprocess, sys
listing, glslang, bintoc, src, out, jobs = sys.argv[1:]
def build(line):
    source, name, args = line.rstrip('\n').split('\t')
    subprocess.run([glslang, '-V', '--quiet', *args.split(), '-o', f'{out}/{name}.spv', f'{src}/{source}'], check=True)
    subprocess.run([bintoc, f'{name}.spv', f'{name}_spv', f'{name}.c'], cwd=out, check=True)
with concurrent.futures.ThreadPoolExecutor(int(jobs)) as pool:
    list(pool.map(build, open(listing)))
PY
echo "shaders: $(ls "$B"/shaders/*.spv | wc -l) SPIR-V modules"

# vkQuake's own pak (its menu graphics and default config), embedded in the program as upstream does.
(cd "$B" && ./mkpak vkquake.pak "$SRC/Misc/vq_pak" "$SRC/Misc/vq_pak/vq_pak_contents.txt" vkquake.pak.d && ./bintoc -c vkquake.pak vkquake.pak embedded_pak.c)

# -- the engine -----------------------------------------------------------------------------------------------------------
# Upstream's engine files, minus the platform files the web layer replaces (web/*.c: SDL, input, sound, main loop,
# system, tasks, network).
REPLACED='in_sdl.c|in_sdl2.c|in_sdl3.c|snd_sdl.c|snd_sdl3.c|main_sdl.c|tasks.c|cd_null.c'
python3 "$HERE/tools/meson_lists.py" "$SRC/meson.build" sources | grep -Ev "/($REPLACED)\$" > "$B/sources.txt"
{
	sed "s#^#$SRC/#" "$B/sources.txt"
	echo "$SRC/Quake/cd_null.c"
	ls "$HERE"/web/*.c
	ls "$B"/shaders/*.c
	echo "$B/embedded_pak.c"
} > "$B/all-sources.txt"

CFLAGS=(
	--target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 -std=gnu11
	-DUSE_SDL3 -DPLATFORM_UNIX=1 -DUSE_CODEC_WAVE -D_FILE_OFFSET_BITS=64 -DNDEBUG
	-D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_GETPID
	-fno-common -fno-omit-frame-pointer -mbulk-memory -mnontrapping-fptoint -msign-ext -mllvm -wasm-enable-sjlj
	-I"$HERE/web/include" -I"$HERE/web" -I"$WORK/Vulkan-Headers/include" -I"$SRC/Quake" -I"$SRC/Shaders"
	-Wno-trigraphs -Wno-unused-function -Wno-deprecated-non-prototype -Wno-unknown-pragmas -Wno-#pragma-messages
)
export CC
printf '%s\n' "${CFLAGS[@]}" > "$B/cflags.txt"
xargs -a "$B/all-sources.txt" -d '\n' -P "$JOBS" -I{} bash -c '
	f="{}"; o="'"$B"'/obj/$(echo "$f" | md5sum | cut -c1-8)-$(basename "$f" .c).o"
	mapfile -t flags < "'"$B"'/cflags.txt"
	"$CC" "${flags[@]}" -c "$f" -o "$o" || { echo "FAILED: $f" >&2; exit 1; }'
echo "compiled $(ls "$B"/obj/*.o | wc -l) objects"

# Linked into Twilight's memory: data and stack at REGION_BASE (the page's reserved block), the heap from Twilight's
# allocator (web/malloc_web.c), and into Twilight's function table (--import-table, from TABLE_BASE on). The engine
# loads Vulkan as on the desktop, through vkGetInstanceProcAddr (from SDL_Vulkan_GetVkGetInstanceProcAddr), the one vk*
# import it needs; the page binds every vk* import to Twilight's export of that name.
"$CC" --target=wasm32-wasip1 --sysroot="$SYSROOT" -O2 -g0 \
	"$B"/obj/*.o -o "$B/vkquake.wasm" \
	-Wl,--import-memory -Wl,--global-base="$REGION_BASE" -Wl,--no-stack-first -Wl,-z,stack-size="$STACK_SIZE" \
	-Wl,--allow-undefined -Wl,--export=__heap_base -Wl,--export=__data_end -Wl,--export=__stack_pointer \
	-Wl,--import-table -Wl,--table-base="$TABLE_BASE" -Wl,--strip-debug \
	-lsetjmp -lwasi-emulated-signal -lwasi-emulated-mman -lwasi-emulated-process-clocks -lwasi-emulated-getpid -lm
fi
python3 - "$B/vkquake.wasm" <<'EOF'
import sys
# Every import the program has must be Twilight's memory or function table, a WASI call, a vk* command, or the page's
# (web.h, twilight_*).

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
            ok = mod in ('wasi_snapshot_preview1', 'web', 'twilight') or (mod == 'env' and (nm in ('memory', '__indirect_function_table') or nm.startswith('vk')))
            if not ok: bad.append(f'{mod}.{nm}')
    i = end
print('imports:', ', '.join(f'{k} {v}' for k, v in sorted(counts.items())))
if bad: sys.exit('undefined symbols that are not imports of the page: ' + ', '.join(bad))
EOF

# -- the data: the shareware's id1/pak0.pak, as it is -------------------------------------------------------------------
# No pak of our own beside it: a second pak in id1 makes the engine call the game modified, which the shareware refuses
# to run. The web build's one setting (host_maxfps 0) is on the command line the page passes instead.
rm -rf shareware && mkdir -p shareware
unzip -q -o dl/quake106.zip resource.1 -d shareware
(cd shareware && ../lhasa/src/lha -xq resource.1 id1/pak0.pak licinfo.txt slicnse.txt order.txt)
[ "$(stat -c %s shareware/id1/pak0.pak)" = "$PAK0_SIZE" ] || { echo "id1/pak0.pak: not $PAK0_SIZE bytes" >&2; exit 1; }
echo "$PAK0_MD5  shareware/id1/pak0.pak" | md5sum -c --quiet -
echo "$PAK0_SHA  shareware/id1/pak0.pak" | sha256sum -c --quiet -
cp shareware/id1/pak0.pak "$B/pak0.pak"

# -- output: the program, and the pak gzipped in parts under Cloudflare's 25 MiB per file ---------------------------------
rm -f "$OUT"/vkquake.wasm "$OUT"/pak0.pak.gz.* "$OUT"/manifest.json
cp "$B/vkquake.wasm" "$OUT/vkquake.wasm"
# The licences go with the files they cover: vkQuake's GPL-2.0, and the shareware's own licence agreement (slicnse.txt),
# with id's overview of its licences (licinfo.txt) and the order information (order.txt), as the package has them.
cp "$SRC/LICENSE.txt" "$OUT/LICENSE-vkQuake.txt"
for f in slicnse.txt licinfo.txt order.txt; do
	printf '==== %s (from the Quake shareware v1.06, quake106.zip) ====\n\n' "$f"
	tr -d '\r' < "shareware/$f"
	printf '\n\n'
done > "$OUT/LICENSE-Quake-shareware.txt"
gzip -9 -n -c "$B/pak0.pak" > "$B/pak0.pak.gz"
split -b 20M -d -a 2 "$B/pak0.pak.gz" "$OUT/pak0.pak.gz."
python3 - "$OUT" "$B/pak0.pak" "$B/vkquake.wasm" "$REGION_BASE" "$VKQUAKE_COMMIT" <<'EOF'
import hashlib, json, os, sys
out, pak, wasm, base, commit = sys.argv[1:]
parts = sorted(p for p in os.listdir(out) if p.startswith('pak0.pak.gz.'))
manifest = {
    'engine': {'name': 'vkQuake', 'commit': commit},
    'wasm': {'file': 'vkquake.wasm', 'size': os.path.getsize(wasm), 'sha256': hashlib.sha256(open(wasm, 'rb').read()).hexdigest(), 'regionBase': int(base)},
    'files': [{
        'path': 'id1/pak0.pak', 'size': os.path.getsize(pak), 'sha256': hashlib.sha256(open(pak, 'rb').read()).hexdigest(),
        'gzip': [{'file': p, 'size': os.path.getsize(os.path.join(out, p))} for p in parts],
    }],
}
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
total = manifest['wasm']['size'] + sum(p['size'] for p in manifest['files'][0]['gzip'])
print(f'{out}: vkquake.wasm {manifest["wasm"]["size"] / 1048576:.1f} MiB, pak0.pak {manifest["files"][0]["size"] / 1048576:.1f} MiB '
      f'(gzip {sum(p["size"] for p in manifest["files"][0]["gzip"]) / 1048576:.1f} MiB in {len(parts)} parts); download {total / 1048576:.1f} MiB')
EOF
