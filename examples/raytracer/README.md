# OpenGL 4.6 raytracer

A progressive path tracer (a Cornell box) written as OpenGL 4.6 compute shaders, built twice from one source:

| binary               | links                                            | runs on                                                |
|----------------------|--------------------------------------------------|--------------------------------------------------------|
| `raytracer-mesa`     | the system `libEGL.so.1` (glvnd; Mesa behind it) | Mesa 26.0.8: zink (OpenGL on Vulkan) over lavapipe     |
| `raytracer-twilight` | Twilight's `libEGL.so.1` / `libGL.so.1` (rpath)  | Twilight, whose `libGL.so.1` links Dawn (`libwebgpu_dawn.so`, Vulkan backend, lavapipe here) |

    ./build-dawn.sh       # once: Dawn (the revision gpu-dawn's ffi.rs is generated from) into build/scratch-dawn/install
    ./build-twilight.sh   # once: Twilight's desktop libGL.so.1 + twilight-gpu into ../../target/release
    make                  # both binaries (make mesa / make twilight for one)
    ./run-mesa.sh         # out/mesa.png        (-w -h -s samples -d depth -p samples per pass -o file -q)
    ./run-twilight.sh     # out/twilight.png
    ./check.sh            # builds, renders with both, and checks them (below)
    ./dump-wgsl.sh        # the WGSL Twilight generates from the two compute shaders: out/raytrace.wgsl, out/resolve.wgsl (and a copy of the GLSL)

Each run prints the context it got (`GL_VENDOR`, `GL_RENDERER`, `GL_VERSION`, GLSL version) and refuses anything below
OpenGL 4.6.

## What it uses

`raytracer.c` makes a headless 4.6 core context with EGL (surfaceless where the display offers it, else a pbuffer) and
loads every entry point with `eglGetProcAddress`, so neither build needs a GL loader library. The Khronos headers are in
`third_party/include`. From OpenGL: direct state access (`glCreateBuffers`, `glNamedBufferStorage`, `glCreateTextures`,
`glTextureStorage2D`, `glGetTextureImage`), compute shaders (`glDispatchCompute`), shader storage buffers (scene and
accumulation), a uniform block (camera, light), image load/store (the RGBA8 result), an explicit uniform location, and
`glMemoryBarrier` between the passes. Both shaders are `#version 460 core`.

`raytrace.comp`: one invocation per pixel, `-p` samples per dispatch summed into an SSBO, so a render is several
dispatches. Spheres and triangles come from storage buffers; a rectangular area light is sampled with next-event
estimation; materials are diffuse (with a checker option), metal with fuzz, and glass (Fresnel, refraction, total
internal reflection); Russian roulette from the fourth bounce. The random numbers are integer PCG hashes, so a run is
reproducible on any implementation up to float rounding. `resolve.comp` divides, tone maps (ACES) and writes sRGB with
`imageStore`.

## What `check.sh` verifies

- `raytracer-mesa` links the system libEGL and `raytracer-twilight` links Twilight's libEGL / libGL and, through it,
  Dawn; each run's `GL_VERSION` / `GL_RENDERER` names its own implementation, and both are 4.6.
- `compare.py --check` on each image: the left wall is red, the right wall green, the light white, the ceiling lit but
  dimmer than the light, the floor lit and checkered, a plausible mean brightness (a flat gray image fails the wall, light,
  ceiling and checker conditions, and a red/green swap fails both wall conditions).
- `compare.py a b --min-psnr 30` between the two images. On this machine the 64 spp pair is at 66.6 dB and the 256 spp
  pair at 75.2 dB (RMSE 0.04 of 255): same algorithm, same integer random numbers, a few pixels differ by float rounding
  in a chaotic path (largest difference 18 levels at 256 spp). The two outputs are not bit-identical.

## Notes

- **Mesa's llvmpipe is OpenGL 4.5** (Mesa 26.0.8 here), and asking it for 4.6 fails with `EGL_BAD_MATCH`. A real 4.6
  from Mesa without a GPU is zink on lavapipe, which `run-mesa.sh` selects (`LIBGL_ALWAYS_SOFTWARE=1`,
  `MESA_LOADER_DRIVER_OVERRIDE=zink`, lavapipe's ICD); `MESA_ENV=native` leaves the choice to Mesa (a GPU's own driver).
  No `MESA_GL_VERSION_OVERRIDE` is used: the version is the driver's own.
- Both versions end on the same CPU Vulkan implementation here (lavapipe), so this machine shows that the two OpenGL
  front ends agree, not how fast their GPU paths are. `TWILIGHT_ENV=native` leaves Dawn on the system's Vulkan drivers.
- Twilight runs its GPU work in `twilight-gpu` next to `libGL.so.1`; `TWILIGHT_GPU_PROCESS=0` runs it in the process.
- `build-dawn.sh` builds with `JOBS=4` (tint's translation units need about a gigabyte each) and keeps its sources,
  objects and install under `<repo>/build/scratch-dawn` (1.5 GB, after the build).
