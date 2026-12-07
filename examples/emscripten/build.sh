#!/bin/bash
# Builds the demo into dist/ (static files: serve them with ./serve.py or any web server).
#   dist/examples/emscripten/app.mjs, app.wasm   app.c compiled by Emscripten (GLES3, WebGL 2 through the page's context)
#   dist/examples/emscripten/platform_web.wasm   Twilight's browser build (crates/platform-web, wasm32-unknown-unknown, profile wasm)
#   dist/examples/emscripten/{index.html,main.mjs,twilight-webgl2.mjs}   the page and the WebGL 2 object over Twilight
#   dist/crates/{platform-web,gpu-web}/js, dist/tools/cts/webgl-constants.mjs   the JS those import (the repository's layout)
#
# Needs emcc (the Emscripten SDK: https://emscripten.org/docs/getting_started/downloads.html; `source emsdk_env.sh`, or
# EMSDK=<emsdk directory>). TWILIGHT_WASM=<file> uses a built platform_web.wasm instead of building it with cargo;
# WASM_OPT=0 skips wasm-opt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TARGET=wasm32-unknown-unknown
DIST="$HERE/dist"
OUT="$DIST/examples/emscripten"

if ! command -v emcc >/dev/null && [ -n "${EMSDK:-}" ] && [ -f "$EMSDK/emsdk_env.sh" ]; then
  # shellcheck disable=SC1091
  source "$EMSDK/emsdk_env.sh" >/dev/null
fi
if ! command -v emcc >/dev/null; then
  echo "emcc not found: install the Emscripten SDK and source its emsdk_env.sh (or set EMSDK)" >&2
  exit 1
fi

rm -rf "$DIST"
mkdir -p "$OUT" "$DIST/crates/platform-web/js/gen" "$DIST/crates/gpu-web/js/gen" "$DIST/tools/cts"

# The program. MIN/MAX_WEBGL_VERSION=2: GLES3 over a WebGL 2 context; GL_PREINITIALIZED_CONTEXT: Emscripten takes the
# context from Module.preinitializedWebGLContext (main.mjs) instead of calling canvas.getContext.
emcc "$HERE/app.c" -O2 -o "$OUT/app.mjs" \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createApp -sENVIRONMENT=web \
  -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2 -sGL_PREINITIALIZED_CONTEXT=1 \
  -sALLOW_MEMORY_GROWTH=1 -sEXPORTED_FUNCTIONS=_main,_frame_count

# Twilight.
if [ -n "${TWILIGHT_WASM:-}" ]; then
  WASM="$TWILIGHT_WASM"
else
  if command -v rustup >/dev/null && ! rustup target list --installed | grep -qx "$TARGET"; then
    rustup target add "$TARGET"
  fi
  (cd "$ROOT" && cargo build --profile wasm -p platform-web --target "$TARGET")
  WASM="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/wasm/platform_web.wasm"
fi
if [ "${WASM_OPT:-1}" != 0 ] && command -v wasm-opt >/dev/null && wasm-opt -O3 "$WASM" -o "$OUT/platform_web.wasm"; then
  echo "wasm-opt -O3: $(stat -c %s "$WASM") -> $(stat -c %s "$OUT/platform_web.wasm") bytes"
else
  cp "$WASM" "$OUT/platform_web.wasm"
  echo "platform_web.wasm: $(stat -c %s "$OUT/platform_web.wasm") bytes"
fi

# The page and the JS it imports, in the layout of the repository (the modules import each other by relative path).
cp "$HERE/index.html" "$HERE/main.mjs" "$HERE/twilight-webgl2.mjs" "$OUT/"
JS="$ROOT/crates/platform-web/js"
cp "$JS"/{loader,facade,facade-error,facade-marshal,facade-perf,facade-special}.mjs "$DIST/crates/platform-web/js/"
cp "$JS"/gen/{commands,ts-sigs}.mjs "$DIST/crates/platform-web/js/gen/"
cp "$ROOT/crates/gpu-web/js"/{gpu-imports,gpu-decode}.mjs "$DIST/crates/gpu-web/js/"
cp "$ROOT/crates/gpu-web/js/gen"/*.mjs "$DIST/crates/gpu-web/js/gen/"
cp "$ROOT/tools/cts/webgl-constants.mjs" "$DIST/tools/cts/"
echo "dist/ ready: ./serve.py, then open the printed URL in a browser with WebGPU"
