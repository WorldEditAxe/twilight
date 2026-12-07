#!/bin/bash
# Builds the demo into dist/ (static files: serve them with ./serve.py or any web server).
#   dist/app.mjs, app.wasm   app.c + malloc.c compiled by Emscripten: an OpenGL 4.6 core program linked into Twilight's memory
#   dist/app.json            where it was linked (regionBase) and the size of its block, for main.mjs
#   dist/index.html, main.mjs   the page
#   dist/twilight-web/       Twilight's browser package (packages/web/dist: its JS and platform_web.wasm)
#
# Needs emcc (the Emscripten SDK: `source emsdk_env.sh`, or EMSDK=<emsdk directory>) and a built packages/web
# (`npm run build` there; TWILIGHT_WEB=<a twilight-web dist directory> uses another one).
#
# The program is not linked against Emscripten's GL library (which implements OpenGL ES over WebGL). It runs in
# Twilight's linear memory like the ports of the demo site: its data and stack in a block Twilight reserves at startup
# (REGION_BASE, REGION_SIZE), its heap from Twilight's allocator (malloc.c), and each gl* function it calls imported
# from Twilight's exports (twilight-pre.js).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DIST="$HERE/dist"
TWILIGHT_WEB="${TWILIGHT_WEB:-$ROOT/packages/web/dist}"
# The block's address: what loadTwilight({ reserve }) returns in every page for this platform_web.wasm (main.mjs
# checks it and names the right value if it differs).
REGION_BASE="${REGION_BASE:-18087952}"
REGION_SIZE=$((32 << 20))
STACK_SIZE=$((1 << 20))
INITIAL_MEMORY=$((64 << 20))

if ! command -v emcc >/dev/null && [ -n "${EMSDK:-}" ] && [ -f "$EMSDK/emsdk_env.sh" ]; then
  # shellcheck disable=SC1091
  source "$EMSDK/emsdk_env.sh" >/dev/null
fi
if ! command -v emcc >/dev/null; then
  echo "emcc not found: install the Emscripten SDK and source its emsdk_env.sh (or set EMSDK)" >&2
  exit 1
fi
if [ ! -f "$TWILIGHT_WEB/index.js" ] || [ ! -f "$TWILIGHT_WEB/platform_web.wasm" ]; then
  echo "$TWILIGHT_WEB has no built package: run npm run build in packages/web (or set TWILIGHT_WEB)" >&2
  exit 1
fi

rm -rf "$DIST"
mkdir -p "$DIST"

#   -sIMPORTED_MEMORY -sGLOBAL_BASE   data and stack in Twilight's memory, at the reserved block
#   -sMALLOC=none                     malloc.c instead (Twilight's allocator)
#   -sAUTO_JS_LIBRARIES=0             no Emscripten GL (WebGL) library: gl* stay imports, filled with Twilight's exports
#   -sERROR_ON_UNDEFINED_SYMBOLS=0    those imports (gl*, twilight_*) are not Emscripten's to define
#   -sEXIT_RUNTIME                    exit() and a return from main reach the page (onExit)
#   -sJSPI                            main runs under WebAssembly.promising: a GL call that waits for the GPU, and the
#                                     wait for the next frame, suspend it
emcc "$HERE/app.c" "$HERE/malloc.c" -O2 -I"$ROOT/examples/raytracer/third_party/include" -o "$DIST/app.mjs" \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createApp -sENVIRONMENT=web -sJSPI=1 \
  -sIMPORTED_MEMORY=1 -sINITIAL_MEMORY=$INITIAL_MEMORY -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB \
  -sGLOBAL_BASE=$REGION_BASE -sSTACK_SIZE=$STACK_SIZE -sMALLOC=none \
  -sAUTO_JS_LIBRARIES=0 -sERROR_ON_UNDEFINED_SYMBOLS=0 -sWARN_ON_UNDEFINED_SYMBOLS=0 -sEXIT_RUNTIME=1 \
  -sEXPORTED_FUNCTIONS=_main,_frame_count -sINCOMING_MODULE_JS_API=canvas,wasmMemory,instantiateWasm,print,printErr,onExit,onAbort \
  --pre-js "$HERE/twilight-pre.js"

# The memory import: Twilight's memory has no maximum, and a memory import that declares one only accepts memories
# that do; drop it (the limits become "at least INITIAL_MEMORY"). Then check that data and stack fit in the block.
python3 - "$DIST/app.wasm" "$REGION_BASE" "$REGION_SIZE" <<'EOF'
import sys
path, base, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
b = bytearray(open(path, 'rb').read())

def uleb(buf, p):
    r = s = 0
    while True:
        x = buf[p]; p += 1
        r |= (x & 127) << s; s += 7
        if not x & 128: return r, p

def enc(n):
    out = bytearray()
    while True:
        x = n & 127; n >>= 7
        out.append(x | (128 if n else 0))
        if not n: return out

def sections(buf):
    p = 8
    while p < len(buf):
        sid = buf[p]; n, q = uleb(buf, p + 1)
        yield sid, p, q, q + n
        p = q + n

out = bytearray(b[:8]); fixed = False; stack_top = data_end = None
for sid, start, body, end in sections(b):
    if sid == 2:  # imports
        p = body; count, p = uleb(b, p); new = bytearray(enc(count))
        for _ in range(count):
            e0 = p
            for _ in range(2):  # module, name
                n, p = uleb(b, p); p += n
            kind = b[p]; p += 1
            if kind == 2:  # memory: limits
                flags = b[p]; mn, q = uleb(b, p + 1)
                if flags & 1:
                    mx, q = uleb(b, q)
                new += b[e0:p] + bytes([flags & ~1]) + enc(mn); p = q; fixed = bool(flags & 1); continue
            if kind == 0: _, p = uleb(b, p)
            elif kind == 1: p += 1; flags = b[p]; p += 1; _, p = uleb(b, p); p = uleb(b, p)[1] if flags & 1 else p
            elif kind == 3: p += 2
            elif kind == 4: p += 1; _, p = uleb(b, p)
            new += b[e0:p]
        out += bytes([2]) + enc(len(new)) + new
        continue
    if sid == 6:  # globals: the first is __stack_pointer (i32.const top of the stack)
        p = body; _, p = uleb(b, p); p += 2
        if b[p] == 0x41:
            v, _ = uleb(b, p + 1)
            stack_top = v
    out += b[start:end]
open(path, 'wb').write(out)
print(f'app.wasm: memory import maximum {"dropped" if fixed else "absent"}; stack top {stack_top}, block {base}..{base + size}')
if stack_top is None or not (base < stack_top <= base + size):
    sys.exit('app.wasm: its stack is not inside the block Twilight reserves (check REGION_BASE, STACK_SIZE)')
EOF
printf '{ "regionBase": %d, "region": %d, "initialMemory": %d }\n' "$REGION_BASE" "$REGION_SIZE" "$INITIAL_MEMORY" > "$DIST/app.json"

cp "$HERE/index.html" "$HERE/main.mjs" "$DIST/"
cp -r "$TWILIGHT_WEB" "$DIST/twilight-web"
echo "dist/: $(du -sh "$DIST" | cut -f1)"
