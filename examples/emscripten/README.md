# Emscripten + OpenGL 4.6 on Twilight

A C program built with Emscripten against **desktop OpenGL 4.6 core** (`<GL/glcorearb.h>`, `#version 460 core`), running
in a browser on Twilight, which translates it to WebGPU. There is no WebGL anywhere: the program is not linked against
Emscripten's GL library (that one implements OpenGL ES over WebGL), and its GL calls go straight into Twilight.

```
app.c (OpenGL 4.6 core)  --wasm-to-wasm calls-->  Twilight (platform_web.wasm)  -->  WebGPU  -->  the canvas
```

`app.c` moves 32768 particles with a compute shader and draws them GPU-driven: the compute pass sorts them into three
classes with `atomicAdd` on the instance counts of the indirect draw commands, and one `glMultiDrawElementsIndirectCount`
per frame draws all three (the draw count is read from a `GL_PARAMETER_BUFFER`), the vertex shader picking each particle
with `gl_BaseInstance + gl_InstanceID` and its class's mesh scale and color with `gl_DrawID`. The floor is a mipmapped
texture with `GL_TEXTURE_MAX_ANISOTROPY`. Those three are what OpenGL 4.6 made core (`ARB_shader_draw_parameters`,
`ARB_indirect_parameters`, `ARB_texture_filter_anisotropic`); the rest is 4.3 to 4.5: compute shaders, shader storage
buffers and atomics, direct state access (`glCreate*`, `glNamed*`, `glVertexArray*`, `glTexture*`), immutable storage,
explicit locations and bindings. The program refuses a context below 4.6 core.

## How it runs

The program runs in Twilight's linear memory, the way the ports of the demo site do (`web/ports`):

- **Memory.** `-sIMPORTED_MEMORY`: the module's memory is Twilight's. Its data and stack are linked at `-sGLOBAL_BASE`, the
  address of a 32 MiB block Twilight reserves before anything else (`loadTwilight({ reserve })`, the same address in
  every page for one `platform_web.wasm`; `main.mjs` checks it and names the right `REGION_BASE` when it differs).
- **Heap.** `-sMALLOC=none` and `malloc.c`: every allocation comes from Twilight's allocator (`twilight_alloc`), since
  the memory above the block is Twilight's.
- **GL.** `-sAUTO_JS_LIBRARIES=0 -sERROR_ON_UNDEFINED_SYMBOLS=0`: each `gl*` function stays a wasm import, and
  `twilight-pre.js` (`Module.instantiateWasm`) fills it with Twilight's export of that name. A GL call is one call from
  one wasm module to the other, with the program's pointers (the same memory). A `gl*` function Twilight does not have
  is an error at startup, not a stub.
- **Waiting.** `-sJSPI`: `main` runs under `WebAssembly.promising`. A GL call that has to wait for the GPU suspends it
  (Twilight's own JSPI imports), and so does `twilight_swap_and_wait()`, the page's import that presents the frame and
  returns at the next animation frame. So `main` is an ordinary `for (;;)` render loop, no `emscripten_set_main_loop`.
- **Presenting.** The context is made on the canvas (`createGLSync({ canvas, profile: 'core', version: [4, 6] })` of
  Twilight's browser package): the default framebuffer is a WebGPU swap chain, `swapBuffers` presents it. Nothing is
  read back.
- Emscripten's runtime keeps views of the memory (`HEAPU8` ...); Twilight grows the memory itself, so `twilight-pre.js`
  renews them before each runtime call (`fd_write` for `printf` ...).

The memory import that Emscripten declares has a maximum, which a memory without one (Twilight's) does not satisfy:
`build.sh` drops it from `app.wasm` and checks that the stack lies inside the reserved block.

## Build and run

```sh
source <emsdk>/emsdk_env.sh   # emcc (tested with Emscripten 7.0.1)
(cd ../../packages/web && npm run build)   # Twilight's browser package, with platform_web.wasm
./build.sh                    # dist/: app.mjs + app.wasm, app.json, the page, twilight-web/
./serve.py                    # http://localhost:8000/ in a browser with WebGPU and JSPI (Chrome 137+)
```

`TWILIGHT_WEB=<dir>` uses another build of the package; `REGION_BASE=<n>` links for another block address (`main.mjs`
says which one when the page's `platform_web.wasm` reserves elsewhere).

`./check.mjs` opens the built page in Chromium on SwiftShader WebGPU (no GPU needed) and checks that the program got an
OpenGL 4.6 core context, reached its render loop without a GL error, draws particles of all three classes over the floor,
and animates (`test-results/frame-a.png`, `frame-b.png`):

```sh
NODE_PATH=<a node_modules with playwright> CHROME=<chrome or chrome-headless-shell> node check.mjs
```

## Files

| file | |
|---|---|
| `app.c` | the program: OpenGL 4.6 core, no Twilight code but the two page imports (`twilight_swap_and_wait`, `twilight_canvas_size`) |
| `malloc.c` | `malloc` and friends on Twilight's allocator |
| `twilight-pre.js` | `--pre-js`: instantiates the program with Twilight's exports as its `gl*` imports |
| `index.html`, `main.mjs` | the page: loads Twilight, reserves the block, makes the 4.6 context on the canvas, starts the program |
| `build.sh`, `serve.py`, `check.mjs` | build into `dist/`, serve it, headless check |
