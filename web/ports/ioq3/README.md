# ioquake3 in the browser (OpenGL through Twilight)

The source of the website's ioquake3 demo (`src/lib/demos/twilight/ioq3/`):
[ioquake3](https://github.com/ioquake/ioq3) compiled to wasm32, its OpenGL 1 renderer drawing with OpenGL on WebGPU
through Twilight, with the free [OpenArena](https://openarena.ws/) 0.8.8 game data. This folder plus the upstream
commit below is the corresponding source of `static/ports/ioq3/ioquake3.wasm`.

    taskset -c 0,1,12-23 ./build.sh     # downloads, builds, writes ../../static/ports/ioq3/
    WORK=/tmp/q OUT=/tmp/out JOBS=14 WASI_SDK=~/wasi-sdk ./build.sh
    ENGINE_ONLY=1 ./build.sh            # the program only (no data)
    node ../pack-store.mjs ioq3         # packs that into ../../static/ports/ioq3/store/, which the page reads

The binaries and the pk3s are not in git (`static/ports/*/*` is ignored but for the licence texts).

## What is used

| | Version | Licence |
| --- | --- | --- |
| ioquake3 | commit `52088b9eae247d8e321c8dc1fb49a879652854f9` (2026-11-04), with its bundled zlib 1.3.1, libjpeg 9f, libogg 1.3.6, libvorbis 1.3.7 | GPL-2.0-or-later (engine); zlib, IJG, BSD-3-Clause |
| OpenArena | 0.8.8, `openarena-0.8.8.zip` (SHA-256 `5a8faf7f…0bac4a`) | GPL-2.0 (see its README and CREDITS for the few assets under other free licences) |
| SDL2 | 2.32.10 with the Twilight drivers of `../sdl2/` | zlib |
| wasi-sdk | 34 | Apache-2.0 with LLVM exception, and others |
| this folder | | GPL-2.0-or-later, as ioquake3 |

## How it fits together

- **Program.** ioquake3's client (`cmake/client.cmake`: client, local server, bot library) with the OpenGL 1 renderer
  linked in (upstream's `USE_RENDERER_DLOPEN=OFF`), without OpenAL, HTTP downloads, VoIP, Mumble and Opus. The game
  code is OpenArena's QVMs (cgame, qagame, ui), run by ioquake3's bytecode interpreter (`vm_interpreted.c`; there is no
  QVM compiler for wasm). OpenArena runs as a standalone game: `+set com_basegame baseoa`.
- **Linking** is the other ports': `--import-memory` into Twilight's memory, data and stack (36.4 MiB) at
  `--global-base=18087952` in the block the page reserves (the page gives 40 MiB), the heap Twilight's allocator
  (`../sdl2/src/malloc_web.c`), the functions in Twilight's table (`--import-table --table-base=65536`). The renderer
  gets every GL function from `SDL_GL_GetProcAddress` (entries of the shared table, Twilight's exports), so the
  program imports no `gl*` symbol directly. `setjmp`/`longjmp` (`Com_Error`) use WebAssembly exception handling.
- **SDL2** is `../sdl2/` (the canvas as the one window, the GL context through `web.h`, `SDL_GL_SwapWindow` shows the
  frame and returns at the next animation frame by JSPI, sound mixed once per frame into an AudioWorklet). The page
  side is the shared runner `src/lib/demos/twilight/glport/runner.ts`.
- **Frame loop.** Upstream's `while (1) Com_Frame();` (`sys_main.c`) unchanged: each frame ends in the swap, which
  yields to the browser. `com_maxfps` defaults to 0 under WASI, as upstream does for Emscripten (patch 0001).
- **Network** (`web/net_web.c`, replacing `qcommon/net_ip.c`): UDP through a WISP proxy. The page
  (`src/lib/demos/twilight/ioq3/wisp.ts`) asks the router `https://wisp.q13x.com/closest` for the nearest WISP server
  (then its alternatives), keeps one WebSocket to it, and opens one WISP UDP stream (type 0x02) per remote address,
  each DATA packet a real datagram. `Sys_SendPacket` sends on the stream of the address, `NET_Sleep` hands what came
  back to the client or server as `NET_Event` does, names are resolved by a DNS query to 1.1.1.1 through the proxy.
  The masters (`sv_master1` dpmaster.deathmask.net, `sv_master2` master.ioquake3.org) give the internet server list.
  Local games and bots use upstream's loopback and need no proxy; without one (router unreachable) only they work.
  IPv4 only; no LAN broadcast and no listening server (nothing can reach a page from outside).
- **OpenArena servers.** OpenArena 0.8.8 servers report protocol 71 but speak Quake III's protocol-68 netchan
  (without ioquake3's protocol-71 checksum). The page starts the engine with `com_legacyprotocol 71` (the legacy,
  checksum-less netchan, with 71 in the connect request) and so `com_protocol 72`, and sets `protocol 71`, which
  OpenArena's menus use for the server browser's master query.
- **Pure servers.** Most OpenArena servers are pure (`sv_pure 1`): a client may only use files from pk3s with the
  checksums of the server's own, the original OpenArena pk3s. The demo's data is a repacked subset (below), so pure
  servers do not accept it; it joins unpure servers (on a shipped map, or one the server lets it download). Shipping
  the original pk3s would take 382 MB, over the demo's budget.
- **Files.** wasi-libc over the page's in-memory file system: `/ioq3/baseoa/*.pk3` (`fs_basepath /ioq3`), the home
  `/home/ioq3` (`fs_homepath`); `baseoa/q3config.cfg` is kept in IndexedDB.

## The data (`tools/make_paks.py`)

OpenArena 0.8.8's `baseoa` is 409 MB; the site's budget for this demo is 250 MB. The pk3s are merged in load order
(as the game would see them) and written as two pk3s (pak0.pk3 204 MB, pak1-maps.pk3 5 MB) without:
`pak2-players-mature.pk3` (alternative skins), the attract-mode demos and intro video, and every map but
oa_dm1, oa_dm2, oa_dm4, oa_dm7, aggressor and oasago2, with their level shots, arena scripts and the textures only the
other maps use (found through the shaders of each BSP); `scripts/arenas.txt` lists only the shipped maps. Online
servers often run other maps: `cl_allowDownload 1` fetches them from servers that offer downloads.

Why not the Quake III Arena demo's `demoq3/pak0.pk3` (id's `linuxq3ademo-1.11-6.x86.gz.sh`): its licence (the
Limited Use Software License Agreement in `Help/Q3A_EULA.txt`) allows copying and distributing it free of charge for
non-commercial purposes with the agreement (section 3), but forbids publicly displaying the software (section 2.j),
which a public web page running it, and the site's screenshots of it, do; its 1999 QVMs also do not run on ioquake3,
and almost no internet servers are left for the demo's protocol.

## Patches to ioquake3 (`patches/`)

1. `0001-wasi-platform.patch` (`q_platform.h`, `common.c`, `sys_unix.c`): a `__wasi__` platform block (OS "wasi", arch
   wasm32, little endian); `com_maxfps` 0 by default as for Emscripten; no `umask`; in `sys_unix.c`, what wasi-libc and a
   page lack: no child processes (`Sys_Exec` fails, so dialogs print instead), no XDG migration script, no user database
   (`Sys_GetCurrentUser` is "player"), no named pipes, and the program is the only process (`Sys_PIDIsRunning`).
