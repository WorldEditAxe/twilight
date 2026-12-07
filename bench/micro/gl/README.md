# glbench: real-world OpenGL benchmarks

The OpenGL counterpart of `twilight/vulkan/bench`. It runs the same GL 4.6 program on a native OpenGL implementation (NVIDIA's
driver on the build server's RTX 4060 Ti; Mesa radeonsi on the workstation's Radeon 780M) and on Twilight's `libEGL.so.1` /
`libGL.so.1` (OpenGL on Dawn on Vulkan), checks every result against a CPU reference, and puts the two in a table, worst
ratio first. The point is to find where Twilight is slowest relative to the native driver.

Three groups, as in the Vulkan suite:

* **A compute** (21): bandwidth, tiled matmul, subgroup reduce / scan, radix sort, atomics, n-body, mandelbrot, image blur,
  FFT, 16 / 8 / 64 bit storage and atomics, texture and bindless sampling, pointer chasing.
* **B graphics** (20): instanced, deferred (MSAA), shadow, GPU driven, mesh / task, multiview, tessellation, geometry,
  transform feedback, per-draw data, bindless, persistent uploads, PBO transfers, timer queries.
* **C CPU / call overhead** (11 here + 22 from `examples/drawcalls`): shader compile + link + first draw, program binaries,
  pipeline states, framebuffer switches, fences, small copies and uploads. The 22 call-overhead tests of
  [`../drawcalls`](../drawcalls) are not rewritten: `twb run micro/gl` runs `drawcalls-gl` and appends its tests as `dc_<test>` lines
  (`tools/drawcalls2jsonl.py`), so one table holds all 74.

## Build and run

Through the runner, which builds the suite, runs every benchmark in its own process on both targets and prints the table:

    ../../twb run micro/gl                            # native, then Twilight, then the overhead table
    ../../twb run micro/gl -g A -f 'mem_*,matmul*' -s 0.25 --repeat 5 -t twilight -c full,fast,unsafe
    ../../twb compare ../../results/<run> [--md]      # a table again, from the lines of one or more runs (median of repeats)
    make ; ./build/glbench --list | --info | --filter F --group ABC --scale X --repeat N --cap S --json FILE    # by hand

`-f` takes names / substrings / globs, `-g` groups, `-s` the problem size and call count multiplier (the same for both sides),
`--repeat` timed iterations (15), `--cap` seconds of timing per benchmark (4), `--timeout` per benchmark process (150). The
runner writes `results/<run>/micro.jsonl` (one line per benchmark and target, the schema of the other suites; `fps_avg` =
1000 / median wall ms), `raw/` (each process's log), and `summary.md`. The 22 call-overhead tests of
[`../../../examples/drawcalls`](../../../examples/drawcalls) run as `dc_<test>` (`tools/drawcalls2jsonl.py` turns their output
into lines of the glbench schema). On the build server, `TWB_TASKSET=0,1,12-23` pins the runs to its good cores; on the
workstation the GPU is reached through the `render` group, which `twb` does itself (README of `bench/`).

`overhead = native throughput / Twilight throughput` (median wall clock of one iteration), so 3.0x means Twilight takes three
times as long and 1.0x is parity. Benchmarks that are not `ok` on one side are listed after the table with the status
(`unsupported`, `fail`, `crash`, `timeout`) and the reason. Every line carries the `GL_RENDERER` string (`device`), so numbers
of different GPUs are never mixed up.

## What one benchmark does

Every benchmark runs in its own process (a crash or a lost device costs one line). Its first iteration is validated against a
CPU reference and a wrong result is a `fail` (nothing wrong is timed); then warm-up and timed iterations until `--repeat` or
`--cap` seconds. The JSON line has `wall_min / wall_med / wall_p95` (ms of one iteration: the GL calls plus the `glFinish`
that drains them), `gpu_min / gpu_med` (a `GL_TIME_ELAPSED` query around the iteration, `-1` where it is not meaningful or
reads 0), `rec_med` (issuing the calls) and `sub_med` (`glFinish`), the work per iteration and the throughput in the
benchmark's unit (GB/s, GFLOP/s, Minst/s, Mdraw/s, ...).

Validation: exact integer results or dyadic floats where the arithmetic allows (copy, saxpy, matmul, scans, sort, histograms,
blur, atomics, texture sums); a stated tolerance where it does not (n-body 2e-3 relative, FFT 1e-4 of the RMS, mandelbrot
99% of pixels within 2 iterations). The graphics scenes are pixel aligned rectangles with a unique depth each, painted by a CPU
`Canvas` with the same depth test, so the image is compared pixel for pixel (tolerance 0). Shader compile benchmarks generate GLSL
with exact `uint` arithmetic and fresh constants for every iteration (no shader cache can answer them) and compare the
rendered colour with the CPU evaluation of the same chain.

Support is decided by the extension strings, not by entry points (glvnd hands out stubs for every `gl*` name): a benchmark
whose extension is not in `GL_EXTENSIONS` reports `unsupported` with the extensions it looked for. Sizes are capped at 64 MiB
per buffer so every implementation fits; `--scale` shrinks or grows them.

## The benchmarks

| group | name | what it does | extension / feature |
|---|---|---|---|
| A | `mem_copy` `mem_saxpy` `mem_strided` | vec4 copy, saxpy over three streams, gather with stride 33 words (64 MiB) | |
| A | `matmul_tiled` | fp32 matmul, 64x64 shared memory tiles, 4x4 per thread | |
| A | `reduce_subgroup` `scan_subgroup` | `subgroupAdd` sum; inclusive scan with `subgroupInclusiveAdd` (3 dispatches) | GL_KHR_shader_subgroup |
| A | `radix_sort` | 8 passes of 4 bit digits: ballot count, scan, stable scatter | GL_KHR_shader_subgroup |
| A | `histogram` `image_atomics` `atomic_counters` | shared + global atomics; `imageAtomicAdd` r32ui; one contended `atomicCounterIncrement` | ARB_shader_image_load_store, ARB_shader_atomic_counters |
| A | `nbody` `mandelbrot` | all pairs ALU kernel; divergent escape time | |
| A | `blur_gauss` | separable 9 tap filter on `r32f` storage images | ARB_shader_image_load_store |
| A | `fft` | Stockham radix-2, a dispatch per stage (up to 2^20 points) | |
| A | `f16_storage` `i8_storage` `i64_atomics` | `f16vec4` buffers; `uint8_t` buffer reads; 64 bit `atomicAdd` / `atomicMax` | AMD_gpu_shader_half_float or EXT explicit types / int8 / NV_shader_atomic_int64 |
| A | `tex_sample` | bilinear `textureLod` throughput | |
| A | `tex_bindless` `tex_bindless_16` | 256 / 16 bindless textures from a handle array in a buffer | ARB_bindless_texture |
| A | `ssbo_chase` | dependent loads through a random cycle (latency) | |
| B | `gfx_instanced` | rectangles with `glDrawArraysInstanced`, depth test | |
| B | `gfx_deferred_msaa` | 2 colour targets + depth with 4x MSAA, `glBlitFramebuffer` resolve, compute lighting | ARB_texture_multisample |
| B | `gfx_shadow` | depth only pass, then `sampler2DShadow` lookups | |
| B | `gfx_gpu_driven` `gfx_gpu_driven_nocount` | compute culling writes indirect commands; `glMultiDrawElementsIndirectCountARB` / `glMultiDrawElementsIndirect` | ARB_indirect_parameters, ARB_multi_draw_indirect |
| B | `gfx_mesh` `gfx_mesh_task` | 64 thread mesh workgroups draw 16 rectangles; with a task shader that culls 1/4 of the groups | GL_EXT_mesh_shader |
| B | `gfx_multiview` | one draw into 4 array layers | GL_OVR_multiview2 |
| B | `gfx_tessellation` `gfx_geometry` | quad patches at level 4x4; points expanded by a geometry shader | ARB_tessellation_shader |
| B | `gfx_xfb` | transform feedback capture, rasterizer discard | ARB_enhanced_layouts |
| B | `gfx_draw_ubo_range` `gfx_draw_ssbo_baseinstance` `gfx_multidraw_drawid` | per-draw data: `glBindBufferRange` of a UBO; SSBO indexed by `gl_BaseInstance`; SSBO indexed by `gl_DrawID` with one `glMultiDrawArraysIndirect` | |
| B | `gfx_bindless` `gfx_bindless_16` | 64 / 16 resident bindless textures picked per instance in the fragment shader | ARB_bindless_texture |
| B | `xfer_persistent` | 8 frames x 4 MiB through a persistent coherent mapping (ring of 3, fences) | ARB_buffer_storage |
| B | `xfer_tex_pbo` `xfer_tex_direct` | 16 MiB texture upload + readback through PBOs / client memory | |
| B | `timer_queries` | 500 `GL_TIME_ELAPSED` queries around small draws, results read back; the intervals of sequential draws must not add up to more than the iteration took | ARB_timer_query |
| C | `shader_first_use_small` `_mid` `_large` | generated GLSL of 8 / 200 / 1500 functions: compile, link, first draw, `glFinish` | |
| C | `program_binary` | `glGetProgramBinary` once, then `glProgramBinary` + first draw per iteration | ARB_get_program_binary |
| C | `pipeline_warm` `pipeline_cold` | 64 colour mask x blend x depth func combinations over 8 rounds; a new program with 8 combinations per iteration | |
| C | `fbo_switch_tiny` | 64 framebuffers of 8x8, a bind + draw each | |
| C | `fence_roundtrip` `fence_pipeline` | dispatch + `glFenceSync` + `glClientWaitSync`; 4 fences in flight | ARB_sync |
| C | `buffer_copy_small` `tex_subimage_small` | 4096 x `glCopyNamedBufferSubData` (256 B); 1024 x `glTextureSubImage2D` (16x16) | |
| C | `dc_*` (22) | `examples/drawcalls`: draw / state / bind / buffer update / clear / compute dispatch call overhead, end to end ns per call | |

## Notes

* GLSL is `#version 460 core` with `layout(location = N) uniform` where the Vulkan suite uses push constants, set with
  `glProgramUniform*`. `gl_SubgroupID` is `gl_LocalInvocationIndex / gl_SubgroupSize` (GL_KHR_shader_subgroup has no
  subgroup id). Clip z is `2 z - 1`, so the window depth is the painter's `z`.
* `i64_atomics` tries `uint64_t` atomics and falls back to `int64_t` (Mesa has only the signed overloads of
  GL_NV_shader_atomic_int64; the values stay below 2^63, so add and max agree). The note of the result says which one ran.
* The `_16` bindless variants exist because Twilight's bindless textures go through per-draw dispatch tables of at most 16
  slots per sampler type and stage (`BINDLESS_STAGE_UNITS` in `gl-shader/src/types_layout.rs`): with more resident textures
  a handle past the 16th samples as 0, so the 256 / 64 texture versions are the ones that show the limit.
* Not exposed by Twilight (so `unsupported` there): `i8_storage` needs `GL_EXT_shader_explicit_arithmetic_types_int8` or
  `GL_NV_gpu_shader5`; neither is in its extension list. NVIDIA's `GL_NV_shader_buffer_load` pointer chasing and cooperative
  matrices have no GL counterpart here and are not part of the suite.
* Mesa radeonsi on the Radeon 780M: every mesh shader draw loses the context ("The CS has cancelled because the context is
  lost"), also a one triangle shader, so `gfx_mesh` / `gfx_mesh_task` report `unsupported` there (`GLBENCH_FORCE_MESH=1` tries).
  Its `gl_DrawID` is also wrong in the non-indirect `glMultiDrawArrays` after about 470 draws, which is why `gfx_multidraw_drawid`
  uses the indirect form. radeonsi has no `GL_OVR_multiview2`, no fp16 / int8 arithmetic extension.
* A context without a surface has no complete default framebuffer: every benchmark draws into its own framebuffer object, and
  an empty vertex array object is bound for attribute-less draws (the core profile requires one).
* Group C numbers of the `dc_*` tests are the end-to-end figure of `drawcalls` (issue + `glFinish`, per call); the issue-only
  time is in `rec_med`. They use the default call counts (`--scale` does not change them).
* `tools/gen_gl_funcs.py` regenerates `src/gl_funcs.inc` (all GL 4.6 entry points, loaded with `eglGetProcAddress`) from the
  Khronos header of `examples/raytracer/third_party/include`.
