# Khronos OpenGL CTS (glcts) against twilight

Runs the official VK-GL-CTS OpenGL 4.6 conformance tests (`KHR-GL46.*`) on twilight's `GL46`
(WebGPU through Dawn, the `webgpu` npm package).

## Architecture

```
glcts (C++, unmodified test code)
  └─ dEQP target "wgpu" (target/wgpu.cmake, platform/tcuWgpuPlatform.cpp)
       glu::RenderContext whose glw::Functions table points at generated RPC stubs
       (platform/wgpuGLStubs.inl, one per GL 4.6 core command + 481 extension aliases)
  └─ platform/wgpuBridge.cpp: batching, Unix-socket transport, pointer marshalling,
       client-side shadows for mapped buffers, debug-callback delivery
            │  Unix domain socket ($TWILIGHT_GLCTS_SOCKET), one connection per GL context
            ▼
server.mjs (Node): one Dawn device, one GL46 per connection; executes calls in order,
       awaits async readbacks (glReadPixels, glGetTexImage, glGetBufferSubData, maps,
       query results, fences) before replying
```

* `gen.mjs` reads gl.xml and generates `platform/wgpuGLStubs.inl` and `commands.json` (the wire
  description used by the server). Both are committed; regenerate after changing the rules:
  `node tools/glcts/gen.mjs path/to/gl.xml`. Use the gl.xml revision VK-GL-CTS was generated
  from (`scripts/opengl/src_util.py`, currently OpenGL-Registry 7d0cb181dace7461bc4f26650fec71efeacc18a5):
  `curl -O https://raw.githubusercontent.com/KhronosGroup/OpenGL-Registry/7d0cb181dace7461bc4f26650fec71efeacc18a5/xml/gl.xml`
* Calls without results are batched (flushed at 1 MiB or at the next call that needs a reply);
  calls returning data, or that must block (`glFinish`, `glClientWaitSync`, `GL_QUERY_RESULT`),
  are round trips. While a debug callback is installed every call is a round trip so messages
  reach the callback before the GL call returns.
* Pointer marshalling (rules in `gen.mjs`):
  * arrays: gl.xml `len` expressions, plus hand-written counts for `COMPSIZE(pname)` parameters
    (tex/sampler parameters, `glClearBuffer*`, `glPatchParameterfv`, viewport/scissor/depth arrays);
  * strings / string arrays (with optional lengths); `glShaderSource` lengths are applied client side;
  * pixel uploads (`glTex*Image*`, `glTextureSubImage*`): one round trip asks the server for the
    byte size under the current unpack state (twilight's own `clientImageSize`) or whether a
    pixel unpack buffer is bound (the pointer is then an offset); compressed uploads send `imageSize`
    bytes, or the span selected by the unpack state when `GL_UNPACK_COMPRESSED_BLOCK_*` are set
    (also asked through `__pixelSize`); clear values (`glClearTex*`, `glClearBuffer*Data`) send one texel;
  * pixel readbacks (`glReadPixels`, `glGetTexImage` family): the server sizes and fills the
    buffer, or passes the offset through when a pixel pack buffer is bound. Uncompressed readbacks are
    returned as segmented blobs (the byte ranges the pack layout writes), so bytes skipped by
    `GL_PACK_ROW_LENGTH` / skips / image height keep their client contents; the bridge announces
    support with bit 30 of `__create`'s flags;
  * vertex attrib pointers, element indices and indirect pointers are passed as offsets
    (client-side arrays are not core);
  * outputs are copied back from the reply (capped by the caller's `bufSize` where GL has one);
    outputs are left untouched when the call generated a GL error, as GL requires;
  * `glMapBuffer*`: the client gets a 64-byte-aligned shadow copy filled with the buffer contents
    (GPU-written contents are read back first); writes go back on unmap / `glFlushMappedBufferRange`.
    Persistent mappings: client writes are pushed before every later GL call, GPU writes are
    pulled after `glFinish` / `glClientWaitSync` / `glGetSynciv`;
  * `glGetString*` results are cached client side so the returned pointers stay valid.
* twilight's JS API differences (`glGetIntegerv` returning values, `glGetShaderInfoLog` returning a
  string, async readbacks, ...) are adapted in `server.mjs` (`special` handlers); everything else
  maps 1:1 to the `GL46` method of the same name.
* When a GL buffer that twilight only has on the GPU is needed synchronously (pixel unpack
  buffers, maps), the server reads it back first (`ensureShadow`).

## Build (build server: 192.168.0.5, see the global notes on CPU pinning)

```sh
git clone --depth 1 https://github.com/KhronosGroup/VK-GL-CTS ~/glcts/VK-GL-CTS
cd ~/glcts/VK-GL-CTS && python3 external/fetch_sources.py
# glcts with the wgpu target (symlinks tools/glcts/target to <cts>/targets/wgpu):
taskset -c 0,1,12-23 tools/glcts/build.sh ~/glcts/VK-GL-CTS ~/glcts/build 14
# -> ~/glcts/build/external/openglcts/modules/glcts
```

The repository copy used by the server needs `dist/` (`npm run build`) and `node_modules`.

## Run

```sh
. ~/twilight-cts/nvenv.sh            # build server: use the RTX 4060 Ti (otherwise llvmpipe)
node tools/glcts/run.mjs --glcts ~/glcts/build/external/openglcts/modules/glcts \
     --cts ~/glcts/VK-GL-CTS --groups 'KHR-GL46.*' --out cts-out-gl46 --jobs 6 --taskset 0,1,12-23
```

* `--groups` takes comma-separated globs (`KHR-GL46.texture_view,KHR-GL46.shaders*`) over the
  mustpass list `external/openglcts/data/gl_cts/data/mustpass/gl/khronos_mustpass/4.6.1.x/gl46-main.txt`
  (or `--caselist <file>`).
* Defaults follow the Khronos GL 4.6 submission's main config: `rgba8888d24s8ms0`, 64x64 window
  (`--config`, `--width`, `--height`).
* Each worker owns a `server.mjs` process and runs glcts on chunks of consecutive cases of one
  group: up to `--chunk` (1000) cases and about `--chunk-seconds` (90) of estimated run time.
  Estimates come from `durations.txt` (`--durations`): the cases that took over a second in an
  earlier full run (regenerate it from a run's `qpa/` TestDuration values); other cases count as
  `--default-duration` (0.1 s). Chunks run longest first, so slow groups (copy_image,
  packed_pixels, gpu_shader_fp64) are spread over all workers instead of ending the run on one.
  When glcts stops early (crash, fatal error, the abort after a failed state reset) the
  chunk resumes after the last finished case; the case in flight is recorded as `Crash`, or
  `Timeout` when the qpa log does not grow for `--case-timeout` seconds (default 60). The slow
  lane: chunks with a case listed in `durations.txt` allow `--slow-factor` (4) times its duration,
  up to `--slow-timeout` (900 s). Servers are restarted after a crash and recycled every
  `--server-recycle` (100) glcts processes. `--gate <file>`: no glcts is started while the file
  contains `pause` (memory gate of `tools/run-suites.mjs`).
* Output: `summary.txt` (per-group counts, largest failure clusters, most frequent GL errors raised
  by twilight, bridge problems), `failures.txt`, `results.csv`, `results.json`, raw `qpa/*.qpa`,
  `logs/`. `--summarize` rebuilds the summary from an existing output directory.

Single test by hand:

```sh
node tools/glcts/server.mjs --socket /tmp/gl.sock &
cd ~/glcts/build/external/openglcts/modules
TWILIGHT_GLCTS_SOCKET=/tmp/gl.sock ./glcts --deqp-case=KHR-GL46.info.* --deqp-surface-width=64 --deqp-surface-height=64
```

Debugging: `GLCTS_TRACE=/tmp/trace.txt` on the server logs every call with its arguments and every
GL error with twilight's message; `TWILIGHT_GLCTS_STATS=1` on glcts prints call / round-trip counts.

## Rust engine, stock platform (default for `--engine rust`)

`tools/glcts/build.sh --stock <VK-GL-CTS> [build dir] [jobs]` builds a second glcts (target `wgpu-stock`,
`target-stock/wgpu-stock.cmake`, `-DGLES_ALLOW_DIRECT_LINK=ON`) with the CTS's own EGL surfaceless / pbuffer platform:
no twilight code in the binary. It links `libEGL.so.1` / `libGLESv2.so.2` through the dynamic loader and creates GL
contexts with `EGL_OPENGL_API` + `EGL_KHR_create_context`, so it runs on the Rust libraries with only
`LD_LIBRARY_PATH=<dir of build-libs.sh output>` (or the glvnd vendor selection). On the build server it needs the
headers and tools of `~/hosttools`: `~/hosttools/enter tools/glcts/build.sh --stock ...` (the surfaceless platform has no
windows: runs use `--deqp-surface-type=pbuffer`; no `nvenv.sh` is needed, the library finds the Vulkan ICD itself,
see tools/native/README.md "GPU environment").

`run.mjs --engine rust` and `run-suites.mjs --engine rust` use it by default: `--glcts-stock <that binary>`
(`$GLCTS_STOCK`) and `--rust-lib <dir>`. `--rust-platform dlopen` keeps the custom platform of the section below
(`--glcts` = the `wgpu` target's binary, the library dlopen'ed through `TWILIGHT_RUST_LIBGL`).

## Rust engine (dlopen platform)

The same glcts binary can run against the Rust engine (`rust/crates/platform-desktop`, desktop `libGL.so.1`)
instead of the TS engine; the engine is chosen at run time, when the first context is created
(`platform/wgpuRust.cpp`, `platform/tcuWgpuPlatform.cpp`). Dawn runs inside the glcts process: no server, no sockets.

```sh
# build the library (release) and name it libGL.so.1
cargo build -p platform-desktop --release && cp target/release/libGL.so target/release/libGL.so.1
# glcts is built as above (one binary for both engines); then, on the GPU machine:
. ~/twilight-cts/nvenv.sh
node tools/glcts/run.mjs --engine rust --rust-lib target/release/libGL.so.1 --glcts <build>/external/openglcts/modules/glcts \
     --cts <VK-GL-CTS> --groups 'KHR-GL46.info.*' --out cts-out-rust --jobs 1 --taskset 0,1,12-23
```

* `run.mjs --engine rust --rust-lib <libGL.so.1 or its directory>`: no `server.mjs`; every glcts process gets the
  environment below. Chunking, crash / timeout recovery, outputs and `--gate` are unchanged.
* `TWILIGHT_GLCTS_ENGINE=rust` selects the Rust engine (otherwise the RPC bridge to the TS engine is used);
  `TWILIGHT_RUST_LIBGL=<full path of libGL.so.1>` is required with it (dlopen'ed with `RTLD_NOW | RTLD_LOCAL`).
  `LD_LIBRARY_PATH` should start with the library's directory so that nothing else named `libGL.so.1` (the GPU
  userspace of `nvenv.sh`) shadows it for Dawn's own dependencies; `run.mjs` does that.
* The render config is passed to `twilight_context_create_attribs` (size, alpha / depth / stencil, samples, ES as profile
  ES 3.2, core version, debug / forward-compatible / robust / no-error flags, `LOSE_CONTEXT_ON_RESET`, the shared
  context's handle). The engine refuses configurations it does not provide yet (multisampled or stereo default
  framebuffers, other colour formats); the case is then `NotSupported` with the engine's message.
* By hand: `TWILIGHT_GLCTS_ENGINE=rust TWILIGHT_RUST_LIBGL=/path/libGL.so.1 LD_LIBRARY_PATH=/path:$LD_LIBRARY_PATH
  ./glcts --deqp-case='KHR-GL46.info.*' --deqp-surface-width=64 --deqp-surface-height=64`.
* `postIterate` only calls `glFlush` (no swap).

## Targeted verification between full runs

`tools/verify-targeted.mjs` checks a fix batch against only the test groups its changes are likely to touch,
compared with the last full run (a full run is still the final check before wrap-up):

```sh
node tools/verify-targeted.mjs plan ecd19a7..fix-r10            # changed paths -> rule -> case patterns per suite
node tools/verify-targeted.mjs lists ecd19a7..fix-r10 --baseline ~/rerun-r9 --cts ~/rerun-r2/cts --out ~/v-r10/t \
     [--focus 'khr,single,gles31,gles31-khr:atomic|arrays_of_arrays']   # -> t/lists/<suite>.txt, t/run.sh
TREE=... GLCTS=... CTS=... SHIM=... JOBS=2 ~/v-r10/t/run.sh     # glcts suites + Piglit; dEQP-EGL: see the comment in run.sh
node tools/verify-targeted.mjs compare --baseline ~/rerun-r9 --new ~/v-r10/t [--older ~/rerun-r8] [--expect cases.txt]
```

* The path table (`RULES` in the script) maps paths to suites and case-name regexes: `src/glsl/*`, `src/spirv/*`,
  program files -> shader groups of KHR-GL46 / KHR-Single / dEQP-GLES* / KHR-GLES* / Piglit glsl / WebGL glsl pages;
  `src/gl/context-draw.ts` and draw helpers -> draw / rasterization groups; resource / format files -> texture, FBO
  and pixel groups; compat / legacy files -> Piglit compat groups; `tools/native/src/egl.cpp` -> dEQP-EGL surface,
  swap, color_clears, render, image, sharing groups + Piglit window-system tests (`!opengl 1.0`, front / swap,
  blits, fast_color_clear); `tools/glcts/platform` -> relink glcts, then context / info groups; `tools/cts` -> WebGL
  pages. Docs and `test/` map to nothing (vitest covers them); an unmapped path is reported as such.
* Cases come from the baseline run's results (`results.csv` / `piglit.tsv`, full-run layout of `tools/run-suites.mjs`
  plus `es/`, `khrx/`, `egl/`), or from the mustpass lists for suites the baseline lacks. Shader changes give large
  sets; `--focus` narrows them to the feature the fix is about.
* `compare` reports, per suite, cases that passed in the baseline (Pass / NotSupported / QualityWarning / Piglit pass
  or skip) and no longer do, pass -> skip changes, and fixed cases; `--older` fills in suites or cases the baseline
  has not reached. It exits with status 1 on a regression or an `--expect` case not passing.
* It is a heuristic: a change in shared code (`context-base.ts`, the native bridge, the translator's common paths) can
  break suites the table does not list.

## GTF-GL46

The `GTF-GL46.*` groups (`gl46-gtf-main.txt`) need the Khronos-member-only `kc-cts` sources
(`external/kc-cts`), which are not in the public VK-GL-CTS repository, so they are not built.

## Bridge limitations

* Shared contexts are refused (NotSupported); set `TWILIGHT_GLCTS_ALLOW_SHARED=1` to get an
  unshared context instead.
* Default framebuffer: RGBA8 with or without alpha, D24S8 or none, 0 or 4 samples; float
  configs are NotSupported.
* Context flags (debug, robust, no-error, reset notification) are not forwarded to `GL46`.
* Only one thread per process may issue GL calls (contexts are switched with makeCurrent).
* Non-core extension entry points without a core alias are not provided (NULL).
* Persistent coherent mappings are synchronized at GL call boundaries (client writes) and at
  fence/finish points (GPU writes), not continuously.
* `glGetCompressedTex*Image` sizes mirror twilight's implementation (every layer / slice / face of the level).
