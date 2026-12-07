# Emscripten on Twilight

An Emscripten program written for OpenGL ES 3.0 (`<GLES3/gl3.h>`) running on Twilight as its OpenGL provider. The C code
(`app.c`) is an ordinary Emscripten GLES3 program: it asks for a WebGL 2 context with `emscripten_webgl_create_context`
and calls `glXxx`. Nothing in it, in Emscripten's runtime or in Emscripten's GL library is changed. The page gives Emscripten
a WebGL 2 context object that is backed by Twilight instead of the browser's WebGL:

```
app.c (GLES3)  ->  Emscripten's GL library  ->  twilight-webgl2.mjs  ->  Twilight's JS facade  ->  Twilight (wasm)  ->  WebGPU
                   (marshals the C arguments,    (WebGL2 interface over    (crates/platform-web/    (ES 3.0 context,
                    calls GLctx.bindBuffer ...)   an ES 3.0 context)         js/facade.mjs)          GLSL -> WGSL)
```

The hook is Emscripten's own: `-sGL_PREINITIALIZED_CONTEXT` makes `emscripten_webgl_create_context` use
`Module.preinitializedWebGLContext` instead of `canvas.getContext('webgl2')` (`main.mjs` sets it).

The program draws a 5 x 4 grid of lit, textured cubes: instanced attributes and `glDrawElementsInstanced`, a vertex array
object, a std140 uniform block updated every frame with `glBufferSubData`, a 2D texture with mip levels, depth testing and
face culling.

## Build and run

```sh
source <emsdk>/emsdk_env.sh       # emcc (tested with Emscripten 6.0.12)
./build.sh                        # app.c -> dist/, plus Twilight's wasm (cargo build --profile wasm -p platform-web)
./serve.py                        # http://localhost:8000/ in a browser with WebGPU
```

`TWILIGHT_WASM=<platform_web.wasm> ./build.sh` uses a wasm that is already built (the sandbox's, `target/.../wasm/`);
`WASM_OPT=0` skips `wasm-opt`. `dist/` is a folder of static files in the layout of the repository (the modules import each
other by relative path), so any static web server serves it.

`./check.mjs` opens the built page in Playwright's Chromium on SwiftShader WebGPU (no GPU needed) and checks that the
program gets Twilight's strings from `glGetString`, reaches its main loop without a GL error, and draws a lit, textured,
depth-tested picture that animates (`test-results/frame-a.png`, `frame-b.png`):

```sh
NODE_PATH=<a node_modules with playwright> node check.mjs
```

## Using it in your own program

1. Compile with `-sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2 -sGL_PREINITIALIZED_CONTEXT=1` (see `build.sh`; `-sMODULARIZE`
   is what lets the page pass the context in).
2. In the page, before the module starts:

   ```js
   import { loadTwilight } from '.../crates/platform-web/js/loader.mjs';
   import { createTwilightWebGL2, presentToCanvas } from './twilight-webgl2.mjs';

   const loaded = await loadTwilight({ wasm: 'platform_web.wasm' });
   const webgl = await createTwilightWebGL2(canvas, loaded, { depth: true, stencil: false });
   const Module = await createApp({ canvas, preinitializedWebGLContext: webgl });
   ```
3. Present the frames: `presentToCanvas(webgl)` once per animation frame (see `main.mjs`).

## Differences from a browser's WebGL 2 context

- **Presentation.** Twilight's default framebuffer is not a canvas surface. `presentToCanvas` reads it back with
  `glReadPixels` (completes asynchronously) and draws it into the canvas with a **2D** context, so the canvas never gets
  a WebGL context. That is a copy per frame: fine for a demo, not how an application would present.
- **Readbacks are asynchronous.** `readPixels` and `getBufferSubData` return at once and the data lands in the destination
  array later (`await webgl.idle()` waits for them). A program that reads pixels and uses them in the same frame needs
  Asyncify or JSPI (`-sJSPI`) and a wrapper that awaits `idle()`; this demo does not read anything back.
- **No image sources.** `texImage2D` takes typed arrays (what Emscripten passes for `glTexImage2D`); `HTMLImageElement`,
  `ImageBitmap`, video and canvas sources throw. `UNPACK_FLIP_Y_WEBGL` and `UNPACK_PREMULTIPLY_ALPHA_WEBGL` are accepted
  without effect. The context is never lost.
- **Extensions.** `getSupportedExtensions()` lists the WebGL extensions whose ES counterpart Twilight's ES 3.0 context
  has (`EXT_color_buffer_float`, ...); `getExtension` returns an empty object for those and `null` for the others.
- **Validation.** The error rules are those of the ES 3.0 context. The few places where WebGL is stricter than ES (some
  ESSL restrictions, extra error conditions) are checked by Twilight's WebGL conformance harness (`tools/cts`), not by
  this thin object.
- Client-side vertex arrays (`glVertexAttribPointer` with a pointer into the C heap) are not supported, as in WebGL itself:
  use buffers.

## Files

| file | |
|---|---|
| `app.c` | the program: GLES3, no Twilight code |
| `twilight-webgl2.mjs` | `TwilightWebGL2` (the WebGL2RenderingContext interface over a facade ES 3.0 context), `createTwilightWebGL2`, `presentToCanvas` |
| `index.html`, `main.mjs` | the page: loads Twilight, creates the context, starts the program, presents the frames |
| `build.sh`, `serve.py`, `check.mjs` | build into `dist/`, serve it, headless check |
