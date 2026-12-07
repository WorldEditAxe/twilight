# glmark2 in a web page, on Twilight

[glmark2](https://github.com/glmark2/glmark2), the OpenGL (ES) 2.0 benchmark, built for the browser: its C++ compiled to
wasm32 with wasi-sdk and linked into Twilight's memory, rendering with OpenGL ES 2.0 that Twilight translates to WebGPU
inside the page. It runs glmark2's default benchmark (the 33 scene settings of `default-benchmarks.h`), prints each
scene's frame rate and the glmark2 score, as the desktop program does.

- Upstream: glmark2 at commit `22c527cb0556f3a1ac4445aaa52cc532760928d5` (2025-09-29, version 2023.01), GPL-3.0-or-later
  (the ideas scene's models are under the SGI Free Software License B). Its bundled libpng, zlib and libjpeg-turbo are
  used as they are.
- Flavour: `glmark2-es2` (the GLES 2.0 build, glad's `gles2` loader), with this folder's native state and GL state in
  place of an X11, Wayland or DRM one with EGL:
  - `web/native-state-web.cpp`: the window is the page's canvas, at the size the page gave it; Escape ends the run.
  - `web/gl-state-web.cpp`: one OpenGL ES 2.0 context on the canvas (`web_gl_create`), glad loading every command
    through `web_gl_proc` (Twilight's functions as entries of the shared function table), the swap showing the frame
    and returning at the next animation frame (`web_swap_and_wait`, suspending with JSPI), so the benchmark's loop
    yields to the browser once per frame.
  - A page has one GL context, so the web flavour always runs with `--reuse-context` (glmark2's Android build does the
    same); by default the desktop program makes a new context for each scene.
  - `web/libc_malloc_web.c`: wasi-libc's internal allocator names onto the web heap (`../sdl2/src/malloc_web.c`,
    Twilight's allocator).
- `patches/0001-web-flavour-without-exceptions.patch`: `main.cpp` learns the web flavour (`GLMARK2_USE_WEB`), and the
  three places that throw or catch C++ exceptions (option parsing, a directory listing) work without them, as wasi-sdk
  builds with `-fno-exceptions` here: an invalid option value prints its message and exits, as the uncaught exception
  would.
- The page's imports are those of `../sdl2/include/web.h` (`gl_create`, `gl_proc`, `swap_and_wait`, `canvas_size`,
  `poll_event`, `fatal`), implemented by the shared runner (`src/lib/demos/twilight/glport/`).

## Build

    ./build.sh              # into ../../static/ports/glmark2/
    node ../pack-store.mjs glmark2

`build.sh` downloads wasi-sdk 34 (checked against its SHA-256), checks glmark2 out at the commit above, applies
`patches/`, compiles meson.build's source lists, links, checks that every import is the page's, Twilight's or WASI's,
and writes `glmark2-es2.wasm`, glmark2's `data/` (shaders, models, textures; read from `/glmark2/data` in the page's
file system), `manifest.json` and the licences. `pack-store.mjs` packs it into the FragmentedFS store the page reads.

`REGION_BASE` is the address of the block the page reserves in Twilight's memory for the program's data and stack; it
depends on Twilight's wasm, and the page refuses to run a program linked for another address.

## Results

Frame rates are bounded by the display's refresh rate: the browser presents at each animation frame, and a page cannot
turn vsync off (what glmark2 calls "Failed to set swap interval" on the desktop). Scores are comparable between
browsers and machines with the same refresh rate, not with a desktop glmark2 score.
