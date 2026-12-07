# OpenGL call-overhead benchmark

`drawcalls` issues very many small GL calls and very high draw counts, and measures the CPU cost per call. It is built
twice from one source, like `examples/raytracer`:

| binary               | links                                            | runs on                                                                 |
|----------------------|--------------------------------------------------|-------------------------------------------------------------------------|
| `drawcalls-mesa`     | the system `libEGL.so.1` (glvnd; Mesa behind it) | Mesa 26.0.8: zink (OpenGL on Vulkan) over lavapipe                      |
| `drawcalls-twilight` | Twilight's `libEGL.so.1` / `libGL.so.1` (rpath)  | Twilight, whose `libGL.so.1` links Dawn (Vulkan backend, lavapipe here) |

    make                  # both binaries (make mesa / make twilight for one)
    ./run-mesa.sh         # all tests, text table: name, calls per round, ns per call, min, max, finish ms
    ./run-twilight.sh
    ./check.sh            # builds, runs both with -n 200 -r 2 -j, checks linkage, contexts and errors, prints compare.py's table

Options (both binaries): `-t name` (repeatable; default all tests), `-n iterations` (overrides every test's default),
`-r rounds` (default 7), `-j` (one JSON object per test on stdout; the context lines go to stderr).

    ./run-mesa.sh -n 100000 -r 7 -j > out/mesa.json
    ./run-twilight.sh -n 100000 -r 7 -j > out/twilight.json
    python3 -I compare.py out/mesa.json out/twilight.json

The run scripts take two environment variables. `PIN` is a command prefix for pinning the run to CPUs (empty by
default), for example `PIN="taskset -c 0,1,12-23" ./run-mesa.sh -j`. `MESA_ENV=native` and `TWILIGHT_ENV=native` leave
the Vulkan driver choice to the system instead of lavapipe; `LVP_ICD` picks another lavapipe ICD file.

Results on a real GPU (Twilight before and after the call-overhead work, against NVIDIA's OpenGL), what changed and where
the remaining cost is: [`FINDINGS.md`](FINDINGS.md). `make gl` builds `drawcalls-gl` (no rpath) and `run-gpu.sh` runs it
on either implementation.

## What is measured

Every test is a loop of N iterations, run R times after one warm-up round. Each round starts after a `glFinish()`
that drains the previous round's work, then times the loop of GL calls only (`CLOCK_MONOTONIC`, the **issue** time),
then calls `glFinish()` and times that separately (the **finish** time). Per round, the **end-to-end** time is issue +
finish. The output gives, over the rounds, the median, min and max of the issue and end-to-end ns per call, and the
median finish time in ms. The JSON carries the same as `ns_per_call` (issue), `end_to_end_ns_per_call` and their min
and max.
Every target is a 64x64 RGBA8 framebuffer and every draw is one 3-vertex triangle, so the GPU work per call is
negligible. The code calls through the loaded function pointers, and the values the loops read are added to a volatile
sink, so the compiler cannot drop them.

| test                         | default N | what the timed loop does                                                                              |
|------------------------------|-----------|-------------------------------------------------------------------------------------------------------|
| `draw_arrays`                | 100000    | `glDrawArrays` of one triangle                                                                        |
| `draw_elements`              | 100000    | `glDrawElements` of one triangle                                                                      |
| `draw_instanced_1`           | 100000    | `glDrawArraysInstanced`, 1 instance                                                                   |
| `draw_instanced_64`          | 100000    | `glDrawArraysInstanced`, 64 instances                                                                 |
| `multi_draw`                 | 100000    | 16 `glMultiDrawArrays` calls per round, each with N/16 ranges (N triangles per round)                 |
| `multi_draw_indirect`        | 100000    | `glMultiDrawElementsIndirect` of 1024 indirect entries; N/1024 calls per round                        |
| `draw_uniform`               | 100000    | `glUniform4f` then `glDrawArrays`                                                                     |
| `draw_uniform_block`         | 100000    | `glNamedBufferSubData` (16 bytes) of a uniform block, then `glDrawArrays`                             |
| `draw_bind_vao`              | 100000    | `glBindVertexArray` (one of 8 VAOs, each with its own buffer), then `glDrawArrays`                    |
| `draw_bind_program`          | 100000    | `glUseProgram` (one of 4 programs), then `glDrawArrays`                                               |
| `draw_bind_texture`          | 100000    | `glBindTextureUnit` (one of 16 4x4 textures), then `glDrawArrays` with a sampling shader              |
| `draw_state_toggle`          | 100000    | blend enable, blend func, depth mask, depth func, viewport, scissor and color mask changes, each draw |
| `state_only`                 | 1000000   | no draws: N/5 iterations of enable, disable, viewport, blend color and clear color (N calls)          |
| `getters`                    | 100000    | `glGetError`, `glGetIntegerv(GL_VIEWPORT)`, `glGetString(GL_VERSION)`                                 |
| `buffer_update_subdata64`    | 100000    | `glNamedBufferSubData` of 64 bytes                                                                    |
| `buffer_update_subdata4k`    | 100000    | `glNamedBufferSubData` of 4 KB                                                                        |
| `buffer_update_map`          | 100000    | `glMapNamedBufferRange` (write, unsynchronized) and `glUnmapNamedBuffer` of a persistent-coherent buffer |
| `clear_fbo`                  | 100000    | `glClear(GL_COLOR_BUFFER_BIT)`                                                                        |
| `clear_named_fbo`            | 100000    | `glClearNamedFramebufferfv(GL_COLOR)`                                                                 |
| `compute_dispatch`           | 100000    | `glDispatchCompute(1,1,1)` of a one-word SSBO shader, no barrier                                      |
| `compute_dispatch_barrier`   | 100000    | the same, with `glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT)` after each dispatch                   |
| `readback_sync`              | 200       | `glFinish` and a 16-byte `glGetNamedBufferSubData` per iteration: the sync round trip, marked `sync` |

`calls per round` is the number of GL calls the timed loop issues; the ns per call figures are the round's time divided
by it. `readback_sync` is a sync measurement: its `glFinish()` is inside the loop, so its end-to-end figure is its issue
figure, and it is marked `sync`. A test that
cannot run is printed as `UNSUPPORTED` with the reason (a missing entry point, a shader that does not build, or the
first GL error with its call name), the others still run, and the exit status is 1.

## Reading the numbers

- **Issue** is the CPU time of the calls as the program makes them. An implementation that defers its work does little
  here. **End-to-end** is issue + `glFinish()`: all the work the calls cause, which is the fair number to compare.
  Compare end-to-end figures across implementations, and read issue as the call overhead on the calling thread only.
- Deferral is real here. Mesa (zink over lavapipe) records draws at issue time and does the rasterisation at
  `glFinish()`. `draw_arrays` with N = 5000 measured 21.6 ns per call in issue and 31.1 ms in finish: about 6 us per
  draw end-to-end, almost all of it in finish. Twilight measured 8.1 us per call in issue and 32.8 ms in finish, about
  14.7 us per draw end-to-end. The issue column alone makes Mesa look several hundred times cheaper than it is.
- What end-to-end includes on this machine: there is no GPU, so the rasterisation is software. Both builds run on
  lavapipe, the CPU Vulkan implementation, so end-to-end includes the lavapipe rasterisation of 3-vertex triangles into
  a 64x64 target, the Vulkan submission and the thread work. The GPU side is therefore CPU time of a software
  rasteriser, not a GPU cost.
- `compare.py` prints two tables: the issue ratio and the end-to-end ratio, both twilight / mesa. Above 1 means Twilight
  spends more time per call. Use the end-to-end table for the comparison.
- Small counts (`-n 200`, as `check.sh` uses) are for checking only. Use the defaults, or larger counts, for numbers,
  and run pinned with `PIN`, several rounds, and no other load.

## Caveats

- There is no GPU here. Both builds end on the same CPU Vulkan implementation (lavapipe), so the GPU time is software
  rasterisation. Only the CPU side of the calls is meaningful, and only for comparing the two OpenGL front ends.
- The numbers are not comparable across machines, and not across Mesa and Twilight as a claim about GPU performance.
- The `-j` JSON from the earlier version of this program has no `end_to_end_*` fields; `compare.py` prints
  `no field` for those rows.
- Twilight's Dawn prints two `Warning: maxDynamic...` lines on stderr at start. They are not GL errors.
- Each binary refuses anything below OpenGL 4.6, like `examples/raytracer`. `GL_VERSION` is printed at start.
