# Filament on Twilight

[Google Filament](https://github.com/google/filament) (a physically based real-time renderer) running in the browser on
**its own Vulkan backend**, through Twilight (Vulkan → WebGPU). The demo is a glTF viewer after Filament's
`samples/gltf_viewer.cpp`; its page is `src/lib/demos/twilight/filament/`, and this folder builds what it loads,
`static/ports/filament/`.

- Filament **v1.81.0**, commit `22c5385ad79d62893d2c49b8fa9b2c0f9112b1cc`
- Emscripten **7.0.1** (its clang 24, libc++ and libc headers and libraries; none of its JavaScript runtime)
- Twilight: `@worldeditaxe/twilight-web` **0.4.1** (`vendor/`)
- Models: Khronos [glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) at
  `e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea`; environments: [Poly Haven](https://polyhaven.com) HDRIs (2k)

## Build

    ./build.sh            # on any x86-64 Linux with git, cmake, clang, python3, curl (about 10 minutes on 14 cores)
    ./remote.sh           # the same on the build server, output copied back (BUILD_HOST=agent@192.168.0.5)
    node ../pack-store.mjs filament   # packs the output into ../../static/ports/filament/store/, which the page reads

`build.sh` works in `.work/` (git-ignored) and writes `../../static/ports/filament/` (packed into `store/` for the page,
see "Publishing"):

| File | |
| --- | --- |
| `filament.wasm` | Filament + gltfio + camutils + the viewer, 4.1 MB |
| `default.uberz` | gltfio's ubershader archive, compiled by matc for Vulkan (SPIR-V), desktop shader model |
| `ground.filamat` | the shadow-catching ground (`src/ground.mat`) |
| `models/*.glb` | the models (Flight Helmet packed into one .glb, its opaque PNGs re-encoded as JPEG: 47 → 12 MB) |
| `ibl/*_ibl.ktx`, `ibl/*_skybox.ktx` | cmgen output: reflections (256², prefiltered mips) + spherical harmonics; the background (512²) |
| `manifest.json` | sizes, credits, the address the wasm is linked at |

Every file is under Cloudflare's 25 MiB limit (the build checks). What the page downloads before the first frame: the
wasm, the archive, the ground, the Flight Helmet and Venice Sunset, about 25 MB; the rest on demand (69 MB in all).

## Publishing: the FragmentedFS store

The page does not fetch these files directly. `ports/pack-store.mjs` packs all 17 into a
[FragmentedFS](../../../fragmentedfs) store (the `fragmentedfs` package, vendored in `website/vendor/`):

    static/ports/filament/store/
      metadata.pack.0     the documents of every file (size, SHA-256, its blobs and theirs), one binary file (3 KB)
      blobs/<32 hex>      the contents in blobs of at most 4 MiB: 26 blobs, 69.3 MiB

The packer checks the new store against what it packed (every blob's hash, every file hashed again) before it replaces
the old one. `filament.ts` reads it through `src/lib/demos/twilight/port-store.ts` (`httpFragmentStore`, SHA-256
verification on): opening it fetches the metadata pack, then `manifest.json`, the wasm, the archive and the ground; a
model or an environment is fetched when it is first selected (Flight Helmet: 3 blobs, side by side). Blobs are kept in
the Cache Storage (a cache named after the pack's hash, so a repacked store replaces it); a second visit fetches only the
metadata pack (revalidated: a 304). Every pack names its blobs afresh (random names), so a repack, even of the same
build, is a new download for visitors.

**Git.** `static/ports/*/*` is ignored (except `*.txt`): neither the build output nor the store is committed. To
regenerate: `./build.sh` (or `./remote.sh`), then `node ../pack-store.mjs filament` (from `website/`:
`node ports/pack-store.mjs filament`; `npm install` first, for the `fragmentedfs` package).

**Deployment.** Two ways to get the store to visitors:

1. *With the site* (what works today, no code change): the Cloudflare build (`npm run deploy`) uploads `static/`, so
   the machine that deploys runs `build.sh` and the pack step first (or restores `static/ports/filament/` from an
   earlier build and runs only the pack step). Every blob is at most 4 MiB, far under the 25 MiB per file limit.
   `static/.assetsignore` keeps the raw build output out of the upload, and `static/_headers` marks blobs immutable.
2. *On the package host* (recommended): upload `store/` once per build to `packages.sparkpowered.org` (for example
   `lib/ports/filament/store/`, next to the Ubuntu root's store, already read cross-origin with CORS) and point `BASE`
   in `filament.ts` at it. Site deploys then need neither the toolchains nor the binaries, and the blob names, so
   visitors' caches, survive site deploys and change only with a new build.

## How it runs

The program is linked as the playground's C programs are (`demo/README.md`, "How C runs"):

- **Memory**: `--import-memory`; the module's data and 4 MB stack live in a block the page reserves with
  `loadTwilight({ reserve })` (the first allocation of the module, so its address is fixed for a given Twilight build:
  `--global-base=18087952` for 0.4.1, checked by `filament.ts`). The heap is Twilight's allocator (`src/runtime.c`
  replaces malloc; Emscripten's dlmalloc would grow the memory as if it owned it).
- **Function table**: `--import-table --table-base=65536`: the program's functions are entries of Twilight's table after
  Twilight's own, so the function pointers Twilight's `vkGetInstanceProcAddr` returns are callable from the program.
- **Vulkan**: BlueVK loads every command as on Linux, through `vkGetInstanceProcAddr`, the program's one Vulkan import
  (bound to Twilight's export); the calls through the pointers it gets are direct wasm-to-wasm calls. The window-system
  commands are the page's: `createVk` (`@worldeditaxe/twilight-web/vulkan`) implements `VK_TWILIGHT_canvas_surface`
  (`vkCreateInstance`, `vkEnumerateInstanceExtensionProperties`, `vkCreateCanvasSurfaceTWILIGHT`, the swapchain and
  surface queries, `vkAcquireNextImageKHR`, `vkQueuePresentKHR`), and `filament.ts` hooks those into Twilight
  (`loaded.hookVulkan`), so the pointers BlueVK gets for them reach `createVk`.
- **Waits** (fences, `vkQueueSubmit`, ...) suspend the module through JSPI: `fv_*` are called through
  `WebAssembly.promising`, one at a time, inside Twilight's blocking scope. JSPI is required (Chrome / Edge 137+).
- **Threads**: none. Filament's single-threaded configuration (its web build's: `UTILS_HAS_THREADING` is 0 under
  Emscripten without pthreads): the driver runs in the calling thread, `Engine::execute()` after each frame. No
  SharedArrayBuffer, no cross-origin isolation.
- **WASI**: Emscripten's standalone libc imports seven `wasi_snapshot_preview1` functions (`fd_write` for the log,
  `clock_time_get` ...), implemented in `filament.ts`.

## Changes to Filament

- `patches/0001-bluevk-twilight-platform.patch` + `src/BlueVKTwilight.cpp`: BlueVK's platform file for the web, next to
  its Linux, Windows and macOS ones (CMake picks it for `WASM`): there is no library to dlopen, so `getInstanceProcAddr()`
  is the address of the imported `vkGetInstanceProcAddr`, where the Linux file has `dlsym(libvulkan,
  "vkGetInstanceProcAddr")`. BlueVK itself, and VMA (`VMA_DYNAMIC_VULKAN_FUNCTIONS`), load through it unchanged.
- `patches/0002-matc-target-option.patch`: `FILAMENT_MATC_TARGET`, to compile materials for the desktop shader model,
  which the Vulkan driver reports, although a WASM build is a "mobile" target.
- `patches/0003-third-party-libcxx-includes.patch`: two missing includes (`<exception>` in basisu, `<algorithm>` in
  draco) that Emscripten 7's libc++ no longer brings in transitively.
- `src/VulkanPlatformTwilight.*`: a `VulkanPlatform` whose surface is the canvas (`vkCreateCanvasSurfaceTWILIGHT`; the
  canvas is a handle, 1, which the page maps to its element). Instance, device and the swapchain are Filament's own
  code (`VulkanPlatform.cpp`, `VulkanPlatformSwapChainImpl.cpp`), resizes included (out-of-date swapchains are
  recreated).

The rest of Filament is built unchanged with `-DWASM=1 -DFILAMENT_SUPPORTS_VULKAN=ON -DFILAMENT_SUPPORTS_OPENGL=OFF`.

## Licences

- Filament: Apache License 2.0 (`LICENSE` in its repository); its third-party code under their own permissive licences
  (gltfio uses cgltf (MIT), stb_image (public domain / MIT), meshoptimizer (MIT), draco and basisu (Apache-2.0),
  zstd (BSD), VulkanMemoryAllocator (MIT), smol-v (MIT)). The files in `src/` and `tools/` are Apache-2.0 as well.
- Models (see `assets.json`): Damaged Helmet, theblueturtle_ / ctxwing, CC BY 4.0 and CC BY-NC 4.0 as the Khronos
  repository lists them; Flight Helmet, Toy Car, Sheen Chair (Wayfair), Lantern (Microsoft, Frank Galligan): CC0 1.0.
- Environments: Poly Haven, CC0 1.0 (Venice Sunset, Spruit Sunrise: Greg Zaal; Studio Small 08: Sergej Majboroda;
  Kloofendal 48d Partly Cloudy (Pure Sky): Greg Zaal, Jarod Guest).
