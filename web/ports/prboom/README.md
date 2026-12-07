# PrBoom+ on Twilight

[PrBoom+](https://github.com/coelckers/prboom-plus) 2.6.66 (commit `969515162c5aebea4ad7a125ee178dcad3d576ad`) built
for the browser with its OpenGL renderer, with id Software's DOOM shareware v1.9 (`doom1.wad`, Episode 1, md5
`f0cefca49926d00903cf57551d901abe`) as the game data. `build.sh` takes it from Ubuntu's `doom-wad-shareware`
1.9.fixed-5 package (pinned by SHA-256, the WAD checked by SHA-256 and md5), which also carries id's licence and John
Carmack's note that the shareware WAD is freely distributable: `LICENSE-DOOM-shareware.txt`.
The page is `/demos/prboom/` (`src/lib/demos/twilight/prboom/`).

## How it runs

- The engine, Mesa's GLU 9.0.3 (its tessellator and `libutil`: `gluTess*`, `gluScaleImage`, `gluBuild2DMipmaps`,
  `gluErrorString`) and SDL2 2.32.10 with the Twilight drivers of `../sdl2/` are compiled to one wasm32-wasip1 module
  with wasi-sdk 34, linked into Twilight's memory (`--import-memory --global-base=$REGION_BASE`) and function table
  (`--import-table --table-base=65536`), its heap Twilight's allocator (`../sdl2/src/malloc_web.c`).
- Every `gl*` symbol the engine and GLU call is an import of `env` that the page binds to Twilight's export of that name
  (no stubs: a missing one is an error at start); the extension functions the engine loads with
  `SDL_GL_GetProcAddress` are Twilight's exports put in the function table (`web.gl_proc`). The context is a
  compatibility profile (PrBoom+'s GL renderer is fixed-function OpenGL 1.x with `GL_ARB_shader_objects` and
  `GL_EXT_framebuffer_object`).
- The page side is the shared runner of SDL2 ports, `src/lib/demos/twilight/glport/runner.ts` (it implements
  `../sdl2/include/web.h`). `SDL_GL_SwapWindow` shows the frame and resumes the program at the next animation frame,
  `SDL_Delay` is a page timer: both suspend the C stack with JSPI, so the game's endless loop runs unchanged.
- Sound: SDL's audio callback (effects, and the music through PrBoom+'s OPL2 emulation, dbopl, with the WAD's GENMIDI)
  runs once per frame into an AudioWorklet.
- Files: `/doom/doom1.wad` and `/doom/prboom-plus.wad` (made here with PrBoom+'s `rdatawad`), `HOME=/home/doom`;
  the config and saves in `/home/doom/.prboom-plus/` are kept in IndexedDB (database `prboom-web`).
- Arguments: `-iwad doom1.wad -vidmode gl -geom <canvas width>x<canvas height>w`. The canvas's drawing buffer keeps
  the size it started with (the browser scales it when the window changes).

## Changes to upstream

- `patches/0001-capture-without-processes.patch`: video capture (`-viddump`) needs to start an encoder process; a web
  page has none, so starting it fails with a message (instead of `fork`/`pipe`, which wasi-libc lacks).
- `patches/0002-music-opl2-by-default.patch`: the default MIDI player is `opl2` (upstream's `sdl` needs SDL_mixer,
  which is not built).
- `patches/0003-cheat-handlers-one-type.patch`: the cheat handlers (`m_cheat.c`) were declared without prototypes
  and called through one pointer with an int or a string, whatever each one takes; WebAssembly checks the type of an
  indirect call, so typing a cheat (`iddqd`) stopped the program ("function signature mismatch"). Every handler now
  takes `(char *buf, int arg)`.
- `web/libc_web.c`: `mkstemp` (POSIX, over `open(O_CREAT | O_EXCL)`) and `system` (no shell: `system(NULL)` is 0, a
  command fails with `ENOSYS`), which wasi-libc lacks.

Not built: SDL_mixer, SDL_image, SDL_net (no network game), FluidSynth, libmad, vorbis, DUMB, PortMidi, ALSA (those
music players report themselves missing, as upstream does without them). The software renderer modes (8/15/16/32 bit)
need an SDL renderer on a window surface, which the Twilight video driver does not provide: the demo always starts in
GL mode, and switching to a software mode in the options does not work.

## Build

```sh
./build.sh                         # into ../../static/ports/prboom/ (WORK=./work for downloads and objects)
node ../pack-store.mjs prboom      # static/ports/prboom/ -> static/ports/prboom/store/
```

`WASI_SDK=/path` uses an unpacked wasi-sdk 34; `REGION_BASE` must match where Twilight reserves the program's block
(the page checks it and names the right value). The build is checked: every import of the module must be Twilight's
memory, table or allocator, a WASI call, a `gl*` command or one of `web.h`.

Output: `prboom-plus.wasm` (2.0 MiB), `prboom-plus.wad`, `doom1.wad.gz` (4.0 MiB, 1.7 MiB gzipped),
`manifest.json`, and the licences (`LICENSE-PrBoom-Plus.txt` GPL-2.0, `LICENSE-DOOM-shareware.txt` id Software's
shareware licence, `LICENSE-GLU.txt` SGI Free Software License B 2.0). The download is 4.0 MiB.
