# RBDOOM-3-BFG in the browser (Vulkan through NVRHI and Twilight)

The source of the website's Doom 3 demo (`src/lib/demos/twilight/rbdoom3/`):
[RBDOOM-3-BFG](https://github.com/RobertBeckebans/RBDOOM-3-BFG), Robert Beckebans' modernised Doom 3 BFG Edition engine,
compiled to wasm32 and rendering with **its Vulkan renderer** (NVIDIA's NVRHI over Vulkan) on WebGPU through Twilight
(`@worldeditaxe/twilight-web` 0.4.3). The level is the first map of the 2004 Doom 3 demo. This folder plus the upstream
commit below is the corresponding source of `static/ports/rbdoom3/rbdoom3.wasm`.

    DEMO_EXE=/path/to/d3demo.exe [GENERATED=dir] ./build.sh  # downloads, builds, writes ../../static/ports/rbdoom3/
    node ../pack-store.mjs rbdoom3                                 # packs that into ../../static/ports/rbdoom3/store/

As far as we know this is the first port of RBDOOM-3-BFG to WebAssembly, and the first Doom 3 in a browser on Vulkan (the
earlier one, d3wasm, is dhewm3 on WebGL). The binaries and the game data are not in git: see "Publishing".

## What is used

| | Version | Licence |
| --- | --- | --- |
| RBDOOM-3-BFG | commit `ea29c006e84fedcc0e7c173c383a087ce0a8c0d5` (2026-08-07, 1.6.0) with its submodules NVRHI (`dafbd40`) and ShaderMake (`1386777`) | GPL-3.0 with the id Software additional terms; the exceptions in its `LICENSE_EXCEPTIONS.md`; NVRHI and ShaderMake MIT |
| wasi-sdk | 34 (Clang 23, wasi-libc, libc++ with exceptions) | Apache-2.0 with LLVM exception, and others |
| DirectXShaderCompiler | v1.9.2607 (Linux, HLSL to SPIR-V at build time) | University of Illinois/NCSA and MIT |
| Liberation Sans | 2.1.5 (the BFG Edition's default font, made from it by `tools/make-font.py`) | SIL Open Font License 1.1 |
| Doom 3 demo | `d3demo.exe` (2004), SHA-256 `98640f6d…f004`: its `demo00.pk4` | id Software's Limited Use Software License Agreement (`LICENSE-DOOM3-DEMO.txt`): free non-commercial distribution with the agreement; not GPL |
| this folder | | GPL-3.0-or-later, as RBDOOM-3-BFG |

## How it fits together

The pattern is the vkQuake port's (`../quake/README.md`):

- **Linking.** `--import-memory` and `--import-table` (at `--table-base=65536`) into Twilight's memory and function table: the program's data (32 MiB, much of it idLib's static
  buffers) and stack (8 MiB) at `--global-base=18087952`, the block the page reserves with `loadTwilight({ reserve })`;
  the heap is Twilight's allocator (`web/malloc_web.c`, which also answers wasi-libc's internal `__libc_malloc`). Every
  undefined `vk*` symbol is an import bound to Twilight's export of that name (`--allow-undefined-file` with the list of
  Twilight's exports, `twilight-vk-exports.txt`, so anything else undefined is a link error).
- **C++.** C++17 with exceptions (idLib's `idException`) and `setjmp`: WebAssembly exception handling in its
  standardised form (`-fwasm-exceptions -mllvm -wasm-use-legacy-eh=false`, `try_table`/`exnref`), which is how wasi-sdk
  34's libc++ is built; mixing the legacy form in fails to compile in the browser.
- **No loader.** The program shares Twilight's function table, so Twilight's own `vkGetInstanceProcAddr` and
  `vkGetDeviceProcAddr` hand out pointers the program can call directly; `vulkan.hpp`'s dispatcher, NVRHI and VMA are
  initialised from it (patch 0002) instead of dlopen'ing a loader library. Non-dispatchable handles are 64-bit integers on wasm32 (`VULKAN_HPP_TYPESAFE_CONVERSION=1` gives vulkan.hpp the
  implicit conversions 64-bit targets have).
- **Window system.** `VK_TWILIGHT_canvas_surface` (`web/web_vkimp.cpp`, replacing `sys/sdl/sdl_vkimp.cpp`): the surface
  is the page's canvas, its size the canvas's drawing buffer (the page sets it at a fixed scale of its CSS size and the
  engine resizes its swapchain when it changes). `rbdoom3.ts` passes the window-system calls to `createVk` of
  `@worldeditaxe/twilight-web/vulkan`, as `quake.ts` does.
- **Platform layer** (`web/`, replacing SDL and the POSIX files; `web.h` lists what the page provides):
  `web_main.cpp` (`main()` and the `Sys_*` services: paths, files, the clock, and the frame loop, which ends each pass
  in `web_wait_frame`, a JSPI import resumed at the next animation frame), `web_events.cpp` (keys as SDL scancodes mapped
  with upstream's `sdl2_scancode_mappings.h`, mouse with pointer lock, wheel, resize, focus), `al_web.c` + `include/AL/`
  (the OpenAL 1.1 subset that upstream's OpenAL backend uses, as a small software mixer whose output an AudioWorklet
  plays), `idlib/web_thread.cpp` (idLib's threads, signals, mutexes and atomics on one thread), `net_web.cpp`
  (addresses, and a loopback `idUDP`: the session opens a port even to play alone).
- **Files.** wasi-libc over the page's file system (`wasi.ts`): the game data mounted under `/doom3/base` as lazy files
  (a file's bytes are fetched when it is first read: `fd_read` is imported through JSPI and may wait; an open alone, which
  the engine does a lot to learn a file's size or date, fetches nothing), names matched
  without regard to case when there is no exact match, what the engine writes under `/home/doom3` kept in IndexedDB.
- **Threads.** None: the job lists run where they are submitted (`jobs_numThreads` is forced to 0) and idSysThread's
  worker threads run their work where it is signalled (patch 0001). No SharedArrayBuffer, no cross-origin isolation.

## Patches to RBDOOM-3-BFG (`patches/`)

Every change is under `#if defined( __wasm__ )`, so the patched tree still builds for the desktop. None of them works
around Twilight: what Twilight lacked was fixed in Twilight (below).

1. `0001-single-threaded-workers-and-jobs.patch` (`idlib/Thread.cpp`, `idlib/ParallelJobList.cpp`): a worker thread's
   `Run()` happens in `SignalWork()`; job lists always run on the submitting thread.
2. `0002-vulkan-without-a-loader-library.patch` (`sys/DeviceManager_VK.cpp`): `vkGetInstanceProcAddr` is the one the
   program is linked to (Twilight's) instead of one from a dlopen'ed loader.
3. `0003-nvrhi-32-bit-vulkan-handles.patch` (NVRHI's Vulkan backend): object naming took handles as pointers, and a few
   `nullptr` handle arguments; both assume 64-bit pointers.
4. `0004-ogg-vorbis-sounds.patch` (`sound/OpenAL/AL_SoundSample.cpp`, `sound/snd_emitter.cpp`): the 2004 data's sounds
   are Ogg Vorbis files, which the BFG Edition no longer reads; they are decoded with the Vorbis decoder already in
   `libs/oggvorbis`, with the amplitude envelope the BFG Edition ships precomputed (lights that flicker with a sound read
   it). The scripts wait for sounds to end, so the intro's timing depends on it. Each sound keeps its own rate (most are
   22050 Hz mono, some 11025 or 44100 Hz): `al_web.c` resamples every buffer from that rate to the AudioContext's.
5. `0005-no-invisible-menus.patch` (`d3xp/menus/MenuHandler_Shell.cpp`, `framework/Common_dialog.cpp`, `d3xp/Player.cpp`,
   `d3xp/MultiplayerGame.cpp`, `d3xp/Game_local.*`): the BFG Edition's menus, dialogs, PDA and HUD are Flash files the
   demo's data does not have. Entered without them, each was an invisible screen that stopped the game or held the player
   still, with nothing to say how to leave it (Esc's pause menu, the "dead" screen, the saving and error dialogs, the PDA
   that the first one picked up opens, the chat line of `t` and `y`). Now a screen whose file is missing is not entered:
   Esc only skips cinematics, and after dying, fire restarts the map (or it restarts by itself ten seconds later), as the
   2004 game's restart screen did.

## What Twilight needed (fixed in Twilight 0.4.2 and 0.4.3)

- **Comparison samplers in plain bindings.** Upstream creates its plain samplers after the shadow-compare sampler
  without resetting the compare, and gives depth images comparison samplers; a Vulkan driver ignores the compare for a
  plain lookup, WebGPU refuses the bind group. Twilight now binds a variant of the sampler without the comparison where
  the shader's binding is a plain one (`vk-core` `resource.rs` `Sampler::gpu_for`).
- **Timestamp queries.** NVRHI polls its GPU timers without the WAIT bit until they are ready; Twilight answered
  `VK_NOT_READY` until a readback that only the page's event loop can complete, so the poll spun forever. Timestamps are
  now read back asynchronously after each submission, and a query answers `VK_NOT_READY` at most once per submission.
- **Buffer device addresses.** NVRHI asks for device addresses on its upload buffers; the address arena was 1 GiB and ran
  out while a level loaded (`vkAllocateMemory` failed). It now spans the 32-bit address space.
- **Mapped memory** (0.4.3). Twilight finds what a program wrote to mapped memory by comparing it with what the GPU has at
  each submit, only where the batch's commands read it, except for buffers with a device address, which were compared
  whole. NVRHI gives every buffer an address, so all of its mapped upload and vertex buffers were hashed several times a
  frame: half of the frame's time. A buffer with an address is now compared whole only when a shader of the batch
  dereferences addresses (RBDOOM's do not), which doubled the frame rate (30 to 55-60 fps at 1200x705 on a Radeon 780M).
- **Timestamps in render passes** (0.4.3): NVRHI's GPU timers no longer split a pass (which stores and reloads the
  attachments, costly on tiling GPUs such as Apple's).

Everything else (the renderer with its PBR lighting, shadow maps, SSAO, TAA, filmic tone mapping, light grid; the game
code; the decl system; the GUI system) is compiled as upstream has it. The shaders are compiled at build time from
upstream's HLSL to SPIR-V with ShaderMake and DXC exactly as `neo/compileshaders.cmake` does (135 blobs, 5.3 MiB), and
read by the engine from `base/renderprogs2/spirv/`. Twilight translates them to WGSL when the pipelines are created.

## The data (`tools/make-data.py`)

One archive, `data.bin` (each file deflated on its own when that saves at least a tenth) with its index `data.json`, made
from, in order of priority: RBDOOM-3-BFG's own `base/` (its decls, scripts and materials, which the engine's game code
matches; its TrenchBroom files are left out), the Arial_Narrow font (`tools/make-font.py`, from Liberation Sans: the
BFG Edition's default font, which the 2004 data does not have), the compiled shaders, and the demo's `demo00.pk4`
(extracted from its installer by `tools/wise-extract.py`, without running it). And, when `GENERATED=<dir>` is given to `build.sh`, the
files the engine itself writes under `base/generated/` the first time it runs the map (the 2004 textures converted to
the BFG Edition's compressed `.bimage` files, models and animations to its binary forms: 3074 files, 135 MB): the DXT
encoder runs in wasm and takes minutes, so the published archive carries its output. To make them, run the page without
them (the dev build exposes the running engine as `window.doom3`) and save `doom3.written('/doom3/base/generated/')`
under `<dir>`. Conversions on the way: the language file
from Latin-1 to UTF-8 (the BFG Edition reads only UTF-8 or ASCII); and the material files both RBDOOM's `base/` and the
demo have (`materials/characters.mtr`, `char_common.mtr` and a few others) are merged material by material. RBDOOM's are
the BFG Edition's, and some of their materials name the BFG Edition's reworked textures, which the 2004 data does not
have: the characters' skins, heads, eyes and teeth (`marine_new.tga` where the 2004 file has `marine.tga`). An image the
engine cannot load is a blank one, and a blank diffuse map (stored as YCoCg) decodes to pure blue: every marine and
scientist rendered solid blue. So each material is RBDOOM's version unless it names images no source has and the demo's
version of the same material names fewer (`make-data.py` prints the materials it takes from the demo: 31).

The files a run of the map read, in the order it first read them (`tools/boot-order.txt`, recorded with the page's
`trace()`), come first in the archive; the page downloads that part before the engine starts and the rest only if the
engine opens a file of it.

## Known limits

- The BFG Edition's menus, HUD and PDA are Flash (SWF) files of the commercial game: the demo has none, so there is no
  main menu, HUD or PDA (patch 5 keeps the game out of them). The page starts the map directly; Esc skips the intro and
  the cinematics; the page's pause button pauses. The 2004 data's own GUIs (the screens in the world) work.
- No Bink videos (the BFG Edition's), and no environment-probe bakes (RBDOOM bakes them with a command the page does not
  run): image-based lighting falls back to the defaults.
- The 2004 textures are converted to the BFG Edition's compressed `.bimage` files once, by a browser run of the map
  whose output (`generated/`) goes into the archive, so the page's load is about 25 s after the download.
- Single-threaded: the engine's jobs (culling, shadow volumes, skinning) all run on the page's thread.
- Needs JSPI (Chrome / Edge 137+) for the engine to wait for the GPU, for files and for the next frame.
- No multiplayer, gamepads or clipboard.

## Publishing: the FragmentedFS store

As the vkQuake port: `ports/pack-store.mjs rbdoom3` packs `static/ports/rbdoom3/` (manifest.json, rbdoom3.wasm,
data.bin, data.json) into `static/ports/rbdoom3/store/`, which the page reads through
`src/lib/demos/twilight/port-store.ts` (blobs of at most 4 MiB, verified, kept in the Cache Storage). The licence texts
(`*.txt`) stay plain files next to the store. `static/ports/*/*` is ignored by git except the `*.txt` files.
