# vkQuake in the browser (Vulkan through Twilight)

The source of the website's Quake demo (`src/lib/demos/twilight/quake/`): [vkQuake](https://github.com/Novum/vkQuake)
compiled to wasm32 and rendering with Vulkan on WebGPU through Twilight (`@worldeditaxe/twilight-web` 0.4.1), with the
Quake shareware data (id Software, v1.06, Episode 1). This folder plus the upstream commit below is
the corresponding source of `static/ports/quake/vkquake.wasm`.

    taskset -c 0,1,12-23 ./build.sh     # downloads, builds, writes ../../static/ports/quake/
    WORK=/tmp/q OUT=/tmp/out JOBS=14 ./build.sh
    ENGINE_WASM=/path/to/vkquake.wasm ./build.sh   # data and output only, with an engine this script built
    node ../pack-store.mjs quake         # packs that into ../../static/ports/quake/store/, which the page reads

The binaries are not in git: see "Publishing" below.

## What is used

| | Version | Licence |
| --- | --- | --- |
| vkQuake | commit `cd49f016939242e2e50276fe2881ff71278f12c3` (2026-11-25, 1.37.1) | GPL-2.0-or-later |
| Quake shareware | v1.06, `quake106.zip` from archive.org (SHA-256 `ec6c9d34…553239`); its `id1/pak0.pak` (18689235 bytes, MD5 `5906e599…abb`, SHA-256 `35a9c55e…a946af`) | id Software's shareware licence (`slicnse.txt`): free distribution of the unmodified shareware, no commercial use |
| lhasa | 0.4.0 (unpacks the shareware's LHA archive at build time) | ISC |
| wasi-sdk | 34 (Clang 23, wasi-libc) | Apache-2.0 with LLVM exception, and others |
| glslang | 16.6.0 (`glslangValidator`, GLSL to SPIR-V at build time) | BSD-3-Clause and others |
| Vulkan-Headers | v1.4.341 | Apache-2.0 / MIT |
| this folder | | GPL-2.0-or-later, as vkQuake |

All downloads are checked against their SHA-256 in `build.sh`.

## How it fits together

- **Linking.** The program is linked with `--import-memory` into Twilight's linear memory: its data (30 MiB) and stack
  (4 MiB) at `--global-base=18087952`, the block the page reserves with `loadTwilight({ reserve })` (Twilight's first
  allocation, so its address depends only on Twilight's wasm; `quake.ts` checks it before running). The heap is
  Twilight's allocator (`web/malloc_web.c`): wasi-libc's malloc would take the memory past the program's data, which is
  Twilight's. Its functions go into Twilight's function table (`--import-table --table-base=65536`, after Twilight's
  own). Every undefined `vk*` symbol is an import that the page binds to Twilight's export of that name, called
  directly (wasm to wasm) inside one blocking scope (`loaded.beginProgram()`): a command that waits for the GPU
  suspends the C stack through JSPI.
- **Window system.** `VK_TWILIGHT_canvas_surface`: the engine creates its surface through SDL as usual; the SDL shim
  (`web/sdl_web.c`) calls `vkCreateCanvasSurfaceTWILIGHT` (declared for C in `web/include/vk_twilight.h`, with the
  canvas named by a number), and the page passes that call, with the canvas, to `createVk(loaded)` of
  `@worldeditaxe/twilight-web/vulkan`, which also owns the surface's swapchain calls (`vkCreateSwapchainKHR`,
  `vkAcquireNextImageKHR`, `vkQueuePresentKHR`: the canvas shows the image, a resize gives `VK_ERROR_OUT_OF_DATE_KHR`);
  the page hooks those commands into Twilight (`loaded.hookVulkan`), so the function pointers the engine gets for them
  reach `createVk` too.
- **Loading Vulkan** is upstream's: `SDL_Vulkan_GetVkGetInstanceProcAddr` (`web/sdl_web.c`) gives the imported
  `vkGetInstanceProcAddr`, and the engine calls the function pointers it returns, which are entries of the shared table.
- **Platform layer** (`web/`, replacing SDL and the platform files; `web.h` lists what the page provides):
  `main_web.c` (the same frame loop, ending each pass in `web_wait_frame`, a JSPI import resumed at the next animation
  frame, so nothing blocks the page), `in_web.c` (keys as SDL scancodes mapped by upstream's `in_sdl.h`, mouse with
  pointer lock, wheel, resize), `snd_web.c` (the mixer's ring buffer, pulled once per frame into an AudioWorklet,
  ScriptProcessor fallback), `tasks_web.c` (vkQuake's task system on one thread: a task runs when it is ready),
  `sys_web.c` (from `sys_sdl_unix.c`), `net_web.c` (loopback only: single player), `sdl_web.c` and
  `include/SDL3/*.h` (the SDL3 subset the engine files call), `include/netdb.h` (a stub wasi-libc lacks).
- **Files.** wasi-libc over the page's in-memory file system (`wasi.ts`): `/quake/id1/pak0.pak`, and what the engine
  writes (`vkQuake.cfg`, saves, screenshots in `/quake/id1/` and `/home/quake/`) kept in IndexedDB.
- **Threads.** None: SDL threads run to completion when created, locks are free, the background saver is not started
  (patch 0002 writes the save where it is requested).
- **Exceptions.** Quake's `setjmp`/`longjmp` (aborting a server) use WebAssembly exception handling
  (`-mllvm -wasm-enable-sjlj`, `-lsetjmp`).

## Patches to vkQuake (`patches/`)

(Patch 0001, which made the engine take the prototypes' addresses instead of `vkGet*ProcAddr`'s function pointers, is
gone: Twilight's pointers are callable from the program since 0.4.1.)

2. `0002-save-without-a-thread.patch` (`host_cmd.c`, +8 lines): under `__wasm__`, no save thread; the save is written
   by the same function, called once where the save is requested.

3. `0003-post-effects.patch` (`gl_vidsdl.c`, `r_passes.c`, `r_passes.h`, `gl_rmisc.c`, `Shaders/screen_effects.inc`):
   under `__wasm__`, four console variables, `r_bloom`, `r_sharpen`, `r_colorgrade` and `r_vignette` (each 0 to 1,
   default 0), applied in vkQuake's own screen-effects compute pass (the one that does the underwater warp and the
   8-bit palette), which runs whenever one of them is above 0. One pass, no new render targets: contrast-adaptive
   sharpening (after AMD's CAS), a bloom from 40 taps on a blue-noise-rotated spiral (6% of the screen's height) with a
   screen blend, a colour grade (saturation, cool shadows and warm highlights, a soft S-curve) and a vignette. Four
   more floats of push constants (64 bytes in all).
4. `0004-lit-files-toggle.patch` (`gl_model.c`): under `__wasm__`, `r_litfiles` (default 1); 0 skips the maps'
   `.lit` files, so the next map loads with the original white light.
5. `0005-sound-resampling-step.patch` (`snd_mem.c`): the sounds (11025 Hz files) are resampled once, at load, to the
   AudioContext's rate, which the browser picks (44.1, 48 or 96 kHz). Upstream steps through the source with 8 bits of
   fraction, so the step is truncated whenever the ratio is not a multiple of 1/256: at 48 kHz every sound played 1.4%
   (a quarter tone) flat and lost its end. The step has 32 bits of fraction instead.

The page's Graphics panel (`src/lib/demos/twilight/quake/graphics.ts`) sets these and upstream's own variables
(`vid_filter`, `vid_anisotropic`, `vid_fsaa`, `r_width`/`r_height`, `r_upscalefilter`, `vid_palettize`, `r_particles`,
`r_lerpmodels`/`r_lerpmove`/`r_lerpturn`, `r_waterwarp`, `r_dynamic`, `fov`) in four presets: Retro, Classic (the
defaults, as the demo was), Enhanced and Cinematic. vkQuake's SSAO (`r_ssao`) needs subgroup operations, which Twilight
does not offer, and its ray-traced shadows need ray queries: neither is available here.

Everything else of the engine is compiled as upstream has it; `tools/meson_lists.py` reads the shader and source lists
from vkQuake's `meson.build`, so the same 80 SPIR-V modules and engine files are built (without `spirv-opt`).

## The data

The shareware's `id1/pak0.pak`, as id Software released it: Episode 1 (the start map and `e1m1` to `e1m8`), and the
three recorded demos (`demo1` to `demo3`), which `quake.rc` plays in attract mode behind the menu. `build.sh` takes
`resource.1` (an LHA self-extracting archive) out of `quake106.zip`, unpacks it with lhasa (built from its release
tarball), and refuses a pak that is not the v1.06 one (size, MD5 and SHA-256). The pak is not modified, and nothing is
added beside it: the shareware licence allows the shareware to be passed on only unmodified, and the engine treats a
second pak in `id1` as a modified game, which the shareware does not run. The web build's one setting,
`host_maxfps 0` (the page's animation frames pace the game), is on the command line `quake.ts` passes. The licence
agreement (`slicnse.txt`), id's overview of its licences (`licinfo.txt`) and the order information (`order.txt`) go,
in that order, into `static/ports/quake/LICENSE-Quake-shareware.txt`, which the page links to.

`build.sh` writes the pak gzipped (in parts of at most 20 MiB); the store holds it whole as `id1/pak0.pak.gz`, and the
page streams it through a `DecompressionStream`.

## Publishing: the FragmentedFS store

The page does not fetch `build.sh`'s output directly. `ports/pack-store.mjs` packs it into a
[FragmentedFS](../../../fragmentedfs) store (the `fragmentedfs` package, vendored in `website/vendor/`):

    static/ports/quake/store/
      metadata.pack.0     the documents of every file (size, SHA-256, its blobs and theirs), one binary file (< 1 KB)
      blobs/<32 hex>      the contents in blobs of at most 4 MiB: 5 blobs, 10.6 MiB
    static/ports/quake/*.txt   the licences, plain files (the page links to them; in git)

In the store: `manifest.json`, `vkquake.wasm` (one blob) and `id1/pak0.pak.gz` (the parts joined, 3 blobs). The packer
checks the new store against what it packed (every blob's hash, every file hashed again) before it replaces the old one.
`quake.ts` reads it through `src/lib/demos/twilight/port-store.ts` (`httpFragmentStore` with SHA-256 verification on):
opening it fetches the metadata pack; the wasm and the pak's blobs are then fetched side by side, the pak decompressed
in order as they arrive, with progress by bytes. Blobs are kept in the Cache Storage (a cache named after the pack's
hash, so a repacked store replaces it); a second visit fetches only the metadata pack (revalidated: a 304).

Every pack names its blobs afresh (random names), so a repack, even of the same build, is a new download for visitors.

**Git.** `static/ports/*/*` is ignored except the `*.txt` files: neither the build output nor the store is committed.
To regenerate: `./build.sh`, then `node ../pack-store.mjs quake` (from `website/`: `node ports/pack-store.mjs quake`;
`npm install` first, for the `fragmentedfs` package).

**Deployment.** Two ways to get the store to visitors:

1. *With the site* (what works today, no code change): the Cloudflare build (`npm run deploy`) uploads `static/`, so
   the machine that deploys runs `build.sh` and the pack step first (or restores `static/ports/quake/` from an earlier
   build and runs only the pack step). Every blob is at most 4 MiB, far under the 25 MiB per file limit.
   `static/.assetsignore` keeps the raw build output out of the upload, and `static/_headers` marks blobs immutable.
2. *On the package host* (recommended): upload `store/` once per build to `packages.sparkpowered.org` (for example
   `lib/ports/quake/store/`, next to the Ubuntu root's store, already read cross-origin with CORS) and point `ASSETS`
   in `quake.ts` at it (the licence texts stay on the site). Site deploys then need neither the toolchains nor the
   binaries, and the blob names, so visitors' caches, survive site deploys and change only with a new build.

## Known limits

- No music: Quake's soundtrack was CD audio, which the shareware does not include.
- Needs JSPI (Chrome / Edge 137+) for the C program to wait for the GPU and for the next frame.
- No multiplayer (no sockets on a page), no gamepads, no clipboard.
