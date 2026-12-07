# Draw call and state overhead: findings

The current draw-plan build was validated on 2026-10-13 on the build server's RTX 4060 Ti. All 207,862 native compliance
cases completed with zero failures, crashes, regressions, missing baseline cases or newly unsupported cases. The first
tables below describe the earlier optimization; the current follow-up has its own real-GPU tables and validation results.
The initial lavapipe investigation is retained at the end.

## Setup

- Machine: the build server (Intel i7-13700KF, NVIDIA RTX 4060 Ti, driver 610.57.04), pinned to CPUs 0,1,12-23 (the
  cores that pass the stress runs; see the build-server notes), no other load.
- Three configurations, one binary (`drawcalls-gl`, built with `make gl`, run by `run-gpu.sh`):
  - **native**: NVIDIA's OpenGL 4.6 through glvnd (`./run-gpu.sh native`).
  - **before**: Twilight's libraries built from the tree as it was when the work began (Dawn's Vulkan backend on the
    NVIDIA driver, the GPU work in the `twilight-gpu` process, the default).
  - **after**: Twilight's libraries built from the tree with the work in it (`./run-gpu.sh twilight:DIR`).
- `-r 7`, default iteration counts, one warm-up round and a `glFinish` before each round. The tables give medians of
  the 7 rounds, ns per GL call; "after" is shown for two complete runs. **Issue** is the loop of GL calls alone,
  **end-to-end** is issue plus the `glFinish` that drains the work (see `README.md`: the fair comparison for drivers
  that defer work).

## Results (real GPU, ns per call)

Issue time, the CPU cost of the calls on the calling thread:

| test | native | before | after | gain |
|---|---:|---:|---:|---:|
| `draw_arrays` | 15.7 | 6,761 | 2,193 | 3.1x |
| `draw_elements` | 18.8 | 7,100 | 2,211 | 3.2x |
| `draw_instanced_1` | 16.5 | 6,834 | 2,180 | 3.1x |
| `draw_instanced_64` | 16.4 | 6,826 | 2,184 | 3.1x |
| `draw_uniform` (uniform + draw) | 16.1 | 3,582 | 1,311 | 2.7x |
| `draw_uniform_block` | 25.7 | 3,915 | 1,289 | 3.0x |
| `draw_bind_vao` | 16.7 | 3,398 | 1,105 | 3.1x |
| `draw_bind_program` | 256.1 | 3,714 | 1,244 | 3.0x |
| `draw_bind_texture` | 26.3 | 4,456 | 1,477 | 3.0x |
| `draw_state_toggle` | 42.3 | 969 | 337 | 2.9x |
| `multi_draw` (per call of 6,250 ranges) | 5,837 | 43,974,848 | 455,825 | 96x |
| `multi_draw_indirect` (per call of 1,024 draws) | 38 | 7,627,428 | 124,447 | 61x |
| `clear_fbo` | 104.0 | 651 | 465 | 1.4x |
| `clear_named_fbo` | 121.3 | 646 | 466 | 1.4x |
| `compute_dispatch` | 327.5 | 1,572 | 964 | 1.6x |
| `compute_dispatch_barrier` | 164.2 | 793 | 485 | 1.6x |
| `state_only` | 7.0 | 22.4 | 23.5 | 1.0x |
| `getters` | 8.7 | 52.4 | 47.9 | 1.1x |
| `buffer_update_subdata64` | 45.5 | 72.1 | 70.4 | 1.0x |
| `buffer_update_subdata4k` | 196.8 | 2,617 | 2,543 | 1.0x |
| `buffer_update_map` | 33.4 | 107.9 | 105.1 | 1.0x |
| `readback_sync` | 36.7 | 2,390 | 2,359 | 1.0x |

End-to-end (issue + `glFinish`), the cost of the work the calls cause:

| test | native | before | after | gain |
|---|---:|---:|---:|---:|
| `draw_arrays` | 97.5 | 7,030 | 2,359 | 3.0x |
| `draw_elements` | 101.1 | 7,972 | 2,383 | 3.3x |
| `draw_uniform` | 27.1 | 3,683 | 1,365 | 2.7x |
| `draw_bind_texture` | 26.7 | 4,929 | 1,955 | 2.5x |
| `multi_draw` (per call of 6,250 ranges) | 531,739 | 45,015,189 | 1,484,898 | 30x |
| `multi_draw_indirect` (per call of 1,024 draws) | 85,948 | 7,824,541 | 287,591 | 27x |
| `clear_fbo` | 104.2 | 653 | 466 | 1.4x |
| `compute_dispatch` | 892.0 | 1,784 | 1,334 | 1.3x |
| `buffer_update_map` | 33.4 | 1,157 | 1,153 | 1.0x |

Per inner draw, the two multi-draw tests cost 73 ns (`glMultiDrawArrays`) and 121 ns (`glMultiDrawElementsIndirect`)
to issue, and 238 ns and 281 ns end-to-end. NVIDIA's driver needs 85 ns and 84 ns end-to-end per inner draw. Before the
work they cost 7,036 ns and 7,449 ns to issue.

## CPU-layer follow-up (2026-10-13)

Consecutive ordinary GL draws now reuse a prepared plan. Default-uniform updates refresh dynamic offsets; sampler/image
uniform changes rebuild resources. The dispatcher invalidates before every other GL command, including void setters such
as `glColorMask`. Direct core calls use the full draw path. Share groups that have had multiple contexts and contexts with
pinned buffers use the full path, because resources can change without a local GL state command. Plan capture starts only
on the second consecutive eligible draw, avoiding allocations in alternating bind/draw loops.

Pass continuation compares attachments before allocating the owned pass descriptor. Framebuffer size checks track minimum
and maximum dimensions instead of allocating a size list. Uniform refresh reads program versions once and avoids visiting
the same program twice when both stages use it.

Release `gl-core` null adapter, `CALLBENCH_N=50000`, `CALLBENCH_ROUNDS=11`, serial tests, median ns per call. The controlled
baseline disables independent draw-plan reuse and restores the preceding pass-continuation implementation, while keeping
the corrected benchmark API command boundaries. Multi-draw is per inner draw; mixed loops are divided by their GL call
counts (two for uniform/texture/UBO/program, four for state toggle).

| bench | controlled baseline | final | speedup |
|---|---:|---:|---:|
| `draw_arrays` (default framebuffer) | 2268.5 | 141.0 | 16.1x |
| `draw_fbo` | 2485.2 | 143.2 | 17.4x |
| `draw_real` (64x64 FBO) | 2483.2 | 110.3 | 22.5x |
| `draw_uniform` | 1192.0 | 142.3 | 8.4x |
| `multi_draw_arrays_x16` | 271.6 | 258.2 | 1.05x |
| `draw_bind_program` | 1211.6 | 1252.4 | 0.97x |
| `draw_state_toggle` | 623.6 | 625.4 | 1.00x |
| `draw_textured` | 1380.8 | 1416.8 | 0.97x |
| `draw_ubo` | 1198.8 | 1199.5 | 1.00x |
| `state_only` | 17.1 | 17.5 | 0.98x |

These measure the CPU layer without Dawn or GPU execution. Binding/state changes still require full preparation and show
no measured improvement. Earlier texture/UBO/state microbenchmarks skipped API invalidation and replayed stale plans; their
56–75 ns results have been withdrawn. The corrected loops above record every command like the GL API.

The physical-GPU tables above measure the preceding change set. The follow-up was subsequently measured on the same
RTX 4060 Ti using the same benchmark binary, default iteration counts and seven rounds, then repeated on the new build.
The baseline already includes the earlier typed-key and multi-draw work.

| test | previous issue ns/call | new issue | repeat issue | previous end-to-end ns/call | new end-to-end | repeat end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| `draw_arrays` | 2179.7 | 80.6 | 87.1 | 2350.5 | 244.1 | 252.0 |
| `draw_elements` | 2206.1 | 98.6 | 94.0 | 2388.1 | 256.9 | 253.0 |
| `draw_instanced_1` | 2163.9 | 82.0 | 81.3 | 2790.5 | 245.6 | 245.2 |
| `draw_instanced_64` | 2171.9 | 81.9 | 81.1 | 7591.7 | 5499.2 | 5525.7 |
| `draw_uniform` | 1290.0 | 228.8 | 231.8 | 1342.3 | 340.3 | 341.0 |
| `draw_uniform_block` | 1288.4 | 1290.5 | 1293.3 | 1946.8 | 1933.0 | 1941.2 |
| `draw_bind_vao` | 1107.4 | 1129.5 | 1109.3 | 1228.2 | 1250.0 | 1228.8 |
| `draw_bind_program` | 1243.2 | 1273.0 | 1258.7 | 1811.1 | 1813.8 | 1811.5 |
| `draw_bind_texture` | 1490.1 | 1480.4 | 1457.6 | 1964.3 | 1954.1 | 1935.6 |
| `multi_draw` | 451990.1 | 401778.8 | 396284.8 | 1480249.7 | 1427145.0 | 1424786.6 |
| `multi_draw_indirect` | 123704.4 | 114844.5 | 115542.9 | 285644.7 | 278072.7 | 277149.4 |

Plain array and indexed draws are 9.3–9.6x faster end-to-end (first run), and uniform-plus-draw is 3.9x faster.
Instancing 64 triangles remains dominated by GPU work and improves 1.38x end-to-end. Binding-changing loops show no
substantial gain. Other issue measurements range from about 2% faster to 6% slower; the raw files retain every test,
including state-only at 23.6 → 24.8/24.9 ns and 4 KiB uploads at 2553.8 → 2627.1/2635.8 ns. No benchmark was unsupported
or raised a GL error.

End-to-end means CPU issue plus driver/process work and `glFinish`, not isolated GPU execution time. These measurements
do not establish the new target of within ±30% of native driver overhead after excluding WebGPU provider overhead.

Native validation: 205,601 Pass/pass, 1,032 NotSupported, 1,202 skip, 23 QualityWarning and 4 CompatibilityWarning across
OpenGL 4.6, Single/NoContext, all GLES lists and extensions, default-framebuffer ms4, Piglit, EGL and GLX. Every baseline
case is present with no regressions or newly lost support. Additionally, 1,232 release unit/integration tests passed
(12 ignored) and 307 desktop C tests passed across 29 files. The C-test library matches the benchmark/suite snapshot.
Piglit includes windowoverlap without the earlier extra exclusion. WebGL/Wasm/Vitest were excluded per the native-only
scope. Native compliance took 154.7 minutes.

The exact tested desktop libraries are archived on the server in
`/home/agent/tw-runs/draw-plan-native-20261013/twilight-native-validated.tar.gz`; SHA-256:
`933834b3a8e38e79a5b7a2bc01dcc3086a9ae221e7931f7c1f77ecd2d41b8fbf`. The archive includes the library bundle, source patch,
hashes and case comparison. Dawn and the NVIDIA runtime remain external dependencies. Complete case results and raw
benchmark files have been retrieved to `examples/drawcalls/out/remote-native-20261013/`; `RESULTS.md` summarizes them.

What the numbers say:

1. **A draw is 3x cheaper to issue and a multi-draw call is 60 to 100x cheaper**, but a single `glDrawArrays` still costs
   about 140 times NVIDIA's 16 ns. The call is a CPU-side emulation of a state machine: it checks the GL state,
   finds the shader variants and the pipeline, builds bind groups and records the commands. The part that is still
   per draw is described below.
2. **Calls that need no GPU command are at native cost.** `state_only` (23.5 ns against 7.0) and `getters` are within
   a few ns of native; the cost there is the entry-point lock and `catch_unwind`.
3. **Uploads and readback were never the draw path.** `buffer_update_subdata*`, `buffer_update_map` and `readback_sync` did
   not change: their cost is in Dawn's staging and the GPU round trip (`buffer_update_map` is 105 ns to issue and 1.15 us
   end-to-end against 33 ns native). That is a separate piece of work.
4. **Clears and compute dispatches improved 1.4x and 1.6x** from the same trimming (framebuffer and pass setup), and are now
   4.5x and 3x native.

## What changed

All of it is CPU work on the draw path, none of it changes what is drawn. Unit tests run on the null adapter
(`crates/gl-core/src/draw/bench_tests.rs`, `cargo test --release -p gl-core callbench -- --ignored --nocapture`)
count instructions under callgrind (`CALLBENCH_N=4000 CALLBENCH_ROUNDS=1`, Ir per iteration):

| bench | at the start | now |
|---|---:|---:|
| `callbench_draw_arrays` (default framebuffer; the start figure used a stub VAO, now a real one, ~2k Ir dearer) | 122,010 | 27,330 |
| `callbench_draw_real` (the `drawcalls` setup: its shaders, a 64x64 texture FBO) | | 32,530 |
| `callbench_draw_textured` | 57,328 | 35,287 |
| `callbench_multi_draw_arrays` (16 draws) | 126,269 | 50,116 |

1. **No strings on the draw path.** The shader module, fragment variant and pipeline keys were built from `format!`
   output (a Debug print of `VaryingExtras` per draw, joined `Vec<String>`s); they are now integers and typed keys, with a
   `KeyBuf` for the few that stay text. Samplers, views and attachment sets use `FxHashMap` / `FxHashSet` with small typed
   keys.
2. **Facts per link, not per draw.** `Program` keeps what the draw reads about its stages (`DrawFacts`: stages, bindless,
   image count; vertex attribute facts and their distinct locations; the varying spill memo; active samplers), keyed by link
   generation. `core_active_stages`, `bindless_prepare_draw`, `upgrade_active_mixed_images` and the image-attachment checks
   no longer scan the share tables.
3. **The per-draw header is shared.** The 80-byte uniform header holds base vertex, base instance and draw id; the
   vertex stage reads each only if it uses `gl_BaseVertex`, `gl_BaseInstance` / `gl_InstanceID` or `gl_DrawID`
   (`TranslatedStage::draw_header_words`). Unread words are zeroed, so consecutive draws of such shaders hit the
   uniform-slot cache instead of writing a new slot.
4. **Fewer allocations.** `VaoSnapshot` drops trailing default slots; `framebuffer_status`, `fb_ms_emu`,
   `restore_attached_orphans`, `sampler_unit_conflict`, the program lists and key buffers use stack arrays, counters or
   preallocated capacity.
5. **Multi-draw plans.** `glMultiDrawArrays`, `glMultiDrawElements`, `glMultiDrawArraysIndirect` and
   `glMultiDrawElementsIndirect` (CPU-readable commands) set up the first qualifying draw as before and keep its result as
   a `DrawPlan` (render targets, VAO snapshot, vertex inputs, staged pipeline and bindings). The following draws of the call
   take `draw_from_plan` at the top of `Context::draw`: they redo only the index plan, the vertex range check, the pass
   begin and the command record (about 1.5k Ir against 28k). A plan is dropped when the call ends or the arena epoch
   changes (a submit), and is never made for draws that need per-draw uniforms (shaders reading `gl_DrawID` or the base
   vertex / instance builtins), queries, conditional rendering, transform feedback, primitive restart or strips with
   indices, 8-bit indices, client arrays or nested emulation redirects. The unit tests check that the recorded command
   streams equal one-by-one draws (`multi_draw_*` in `draw/tests.rs`).

## Where the time goes now

`callbench_draw_real` is 32.5k Ir, about 2.2 us on this machine. Callgrind (`prof.sh`, null adapter) puts about 12k in
`prepare_draw_state` (stage modules 2.4k, render pipeline 1.3k, fragment variant 1k, bind groups, uniform slot), 3.6k in the
render targets, 2k each in `plan_pull` and `vertex_inputs`, 1.7k in the VAO snapshot, and about 52 heap allocations per
draw (`finish_grow` 17, key `concat` 8, vertex inputs 4). Nothing is above 8% of the draw; the rest is a flat list of 100 to
500 Ir items.

## Continuing toward native overhead

The conservative draw plan described above is implemented and validated. It preserves plans only across draw commands
and default-uniform updates; binding or state changes rebuild the full draw path. Separate caches for each state group
remain future work and are not included in the measured gains.

The next target is Twilight's own CPU overhead within ±30% of native OpenGL, excluding the WebGPU provider. Plain draw
issue time is currently 81–87 ns versus NVIDIA's 16 ns. The completed null-adapter instruction profile identifies repeated
pass-state comparisons, dynamic-state calculations and program-version lookups on unchanged draws. Those are candidates
for further work, with command-stream equivalence and full native validation required for any resulting build.

## Reproduce

    cd examples/drawcalls && make gl                   # one binary without an rpath
    ./run-gpu.sh native -r 7 -j        > out/native.json     # NVIDIA's OpenGL
    ./run-gpu.sh twilight:/path/to/lib -r 7 -j > out/after.json
    python3 -I compare.py out/native.json out/after.json

`run-gpu.sh` takes the GPU driver environment from `~/tw-tools/env.sh` (build server) and pins to `0,1,12-23` unless `PIN`
is set. For the instruction counts: `cargo test --release -p gl-core callbench_draw_real -- --ignored --nocapture` for
times, and the same test under `valgrind --tool=callgrind` with `CALLBENCH_N=4000 CALLBENCH_ROUNDS=1` for Ir per
iteration. Under callgrind the real library can also be profiled with `drawcalls-gl -t draw_arrays -n N -r 1`; the program runs
each test twice per iteration count (one warm-up round and one timed round), so halve a difference between two values of N.

## First look (2026-10-12, lavapipe, before the work)

On the workstation (no GPU; Mesa as zink over lavapipe against Twilight as Dawn's Vulkan backend over lavapipe) a
`glDrawArrays` cost 8.0 us to issue on Twilight against 6.2 us end-to-end on Mesa, which defers its work to `glFinish`.
The GPU process split was not the cause (8.1 us in process as well), nor was the GPU side (the `glFinish` part was the
same 6.4 and 6.2 us per draw), nor state calls (27 to 41 ns against 18). Stack sampling of 34 draw-path stacks put 17 of
24 in `prepare_draw_state`, 13 of them inside the `format!` of `VaryingExtras` per draw, and the rest in per-draw string
keys, `ModuleOptions` clones and pass handling. That is what the first change above removed; the plan items it listed
(remember the previous draw's setup, structured keys, batch multi-draws, skip commands that change nothing, trim the
state-call path) became the list under "What changed" and "Further steps".
