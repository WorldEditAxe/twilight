# vkmark in a web page, on Twilight

[vkmark](https://github.com/vkmark/vkmark), the Vulkan benchmark, built for the browser: its C++ compiled to wasm32 with
wasi-sdk and linked into Twilight's memory, calling Vulkan directly (vulkan.hpp's static dispatch: each `vk*` command is
an import the page binds to Twilight's export of that name), Twilight translating Vulkan to WebGPU inside the page. It
runs vkmark's default benchmark (the 13 scene settings of `default_benchmarks.cpp`), prints each scene's frame rate and
the vkmark score, as the desktop program does.

- Upstream: vkmark at commit `83a128d65b1adddfacb4fa2e555a7e90817a7266` (2025-09-09, version 2025.01), LGPL-2.1-or-later.
  Linked in: Assimp v6.0.6 (BSD-3-Clause; only its 3DS and PLY importers, for vkmark's models), glm 1.0.3 (MIT),
  Vulkan-Headers v1.4.341 (vulkan.hpp, and vk.xml for vkmark's generated format table). The SPIR-V shaders are the ones
  upstream ships in `data/shaders/`.
- Window system: on the desktop vkmark loads its window systems as plugins with dlopen (xcb, wayland, kms, display,
  headless). Here one is built in, `web/web_window_system.cpp`, which gives `WindowSystemLoader` a body without dlopen:
  - upstream's `SwapchainWindowSystem` (a swapchain on a surface) over `web/web_native_system.cpp`, whose surface is the
    page's canvas: `vkCreateCanvasSurfaceTWILIGHT` of VK_TWILIGHT_canvas_surface (`../quake/web/include/vk_twilight.h`),
    at the canvas's drawing-buffer size; Escape ends the run;
  - after each `vkQueuePresentKHR` the program waits for the browser's next animation frame (`web_wait_frame`, a
    suspending import, JSPI), so the benchmark's endless frame loop yields to the page once per frame.
- `patches/0001-no-signals-on-wasi.patch`: WASI has no `sigaction`; the run is stopped with Escape instead of SIGINT.
- C++ exceptions: vkmark (vulkan.hpp's `vk::SystemError`, its own errors per scene) and Assimp use them, so the build uses
  WebAssembly exception handling (`-fwasm-exceptions`, wasi-sdk's libc++ and libunwind built with it).
- `web/libc_malloc_web.c`: wasi-libc's internal allocator names onto the web heap (`../sdl2/src/malloc_web.c`,
  Twilight's allocator).
- The page: `src/lib/demos/twilight/vkmark/`, on the shared runner `src/lib/demos/twilight/glport/runner.ts` with its
  `vulkan` option (`glport/vulkan.ts`: the vk* imports, and the window-system commands through `createVk`, as vkQuake's
  page has them).

## Build

    ./build.sh              # into ../../static/ports/vkmark/
    node ../pack-store.mjs vkmark

`build.sh` downloads wasi-sdk 34 (checked against its SHA-256), checks the sources out at the commits above, applies
`patches/`, builds Assimp with CMake, compiles meson.build's source lists, links, checks that every import is the
page's, Twilight's (memory, table, `vk*`) or WASI's, and writes `vkmark.wasm`, vkmark's `data/` (read from
`/vkmark/data` in the page's file system), `manifest.json` and the licences.

## Results

Frame rates are bounded by the display's refresh rate: each frame waits for the browser's next animation frame.
