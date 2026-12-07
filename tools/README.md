# Conformance suites: runners and run scripts

Scripts that run the OpenGL / GLES / WebGL conformance suites and compare their results. They were
moved here (copied; the originals are still where they were) from **twilight** (`~/twilight/tools`,
commit 1221176 plus its uncommitted `tools/native/README.md` and `rust-env.sh`) and from the build
server (192.168.0.5, 2026-10-11). They were written for twilight, which has a TypeScript engine and
a Rust engine; the Rust engine is the code that is now `twilight/crates` (the build server's
`~/rr12/repo/rust/crates` has the same eleven crates). The newest full run, **rr12 (2026-10-08, Rust
engine)**, is the Twilight result; rr9 (2026-10-04) was the TypeScript engine.

| Path | What it is |
|---|---|
| `glcts/` | Khronos glcts / dEQP target platform that bridges to the GL implementation; `run.mjs` runs KHR-GL46, KHR-GLES, dEQP-GLES2/3/31, dEQP-EGL; case lists in `lists/`; its README describes the bridge, the run layout and the outputs (`summary.txt`, `results.csv`) |
| `native/` | Piglit runner (GL core and compat, GLX) with its pool, summaries and server statistics |
| `cts/` | WebGL CTS runner (`run-all.mjs`: webgl1, gles3, conformance2 pages) |
| `run-suites.mjs` | runs KHR-GL46, Piglit and WebGL under a memory budget, in the full-run layout |
| `suite-results.mjs` | reads each suite's result files into one case -> status map and compares two |
| `verify-targeted.mjs` | from changed paths builds targeted case lists and compares with a full run |
| `compare-engines.mjs` | compares the results of two engines |
| `server/` | the scripts of the build server runs: `baseline/ecd19a7/` (setup, per-suite wrappers, README), `rerun-r9/` (launch, phase 2, 3, 3b, the dEQP-EGL runner, analysis scripts in `an/`), `rerun-r8/`, `v-r10/egl-chunk.sh` |

Not moved (not suite runners): `tools/golden`, `tools/bench`, `tools/coverage.mjs` and the three
`gen-*.mjs` registry generators, which stay in twilight.

## Before they run against Twilight

- **Hard-coded paths.** `glcts/README.md`, `run-suites.mjs`, `native/README.md`,
  `native/piglit-run.sh`, `native/piglit-glx.sh`, `native/piglit-sl-display.sh`,
  `verify-targeted.mjs` and `suite-results.mjs` name `/home/agent/...`, `~/twilight`, `~/glcts`,
  `~/piglit`, `~/rerun-rN` and `~/twilight-cts`. The suites themselves (the VK-GL-CTS checkout in
  `~/glcts`, Piglit in `~/piglit`, the WebGL CTS and Node in `~/twilight-cts`) are on the build
  server and were not copied.
- **The bridge.** `glcts/platform` and `glcts/server.mjs` talk to twilight's context-creation call;
  Twilight's entry points (libtwilight.so, EGL/GLX front ends) need a platform file of their own.

## Latest full run, Rust engine (build server `~/rr12/full`, 2026-10-08; notes in `server/rr12/full/RESULTS.md`)

Uncommitted working tree (rr10 patch, texture-env-combine and inline-guard fixes), 179.9 min, peak
16.1 GiB, GPU process (gpu-remote) on an RTX 4060 Ti (Dawn/Vulkan). Baseline: rr10 (`server/rr10`).

| Suite | Pass | NotSupported / skip | Warnings | Fail / timeout |
|---|---|---|---|---|
| KHR-GL46 | 19,494 | 220 | 0 | 0 |
| Piglit (59,115) | 57,715 | 1,400 skip | 0 | 0 (texture-env-combine timeout now passes) |
| KHR-Single-GL46 | 11,348 | 0 | 0 | 0 (10 subgroup timeouts now pass; 88 -> 32 min) |
| KHR-NoContext | 35 | 1 | 0 | 0 |
| dEQP-GLES2 | 16,986 | 170 | 9 | 0 |
| dEQP-GLES3 | 44,688 | 78 | 12 | 0 |
| dEQP-GLES31 | 37,751 | 50 | 1 | 0 |
| KHR-GLES2 / 3 / 31 / 32 | 439 / 6,475 / 4,094 / 1,399 | 34 / 23 / 7 / 6 | 0 | 0 |
| KHR-GLESEXT | 1,095 | 2 | 0 | 0 |
| dEQP-EGL | 3,178 | 934 | 5 | 0 |
| Piglit GLX | 114 | 7 skip | 0 | 1 flaky (`glx_arb_sync_control@timing`, also failed in rr9) |
| WebGL (dEQP-GLES3 / conformance2 / WebGL1) | 24,304 / 299,762 / 86,328 cases | | | 0 |

What was skipped or NotSupported in that run, and why: `SKIPS.md`.

## Earlier full run, TypeScript engine (`~/rerun-r9`, 2026-10-04, twilight master ecd19a7)

| Suite | Cases | Pass | Fail | Not supported / skip |
|---|---|---|---|---|
| KHR-GL46 (glcts) | 19,714 | 19,490 | 1 (`shader_atomic_counters`: GLSL errors) | 223 |
| Piglit core + compat | 44,277 | 42,737 | 7 | 1,533 skip (96.5% pass, 100% excluding skips) |
| dEQP-GLES2 | 17,165 | 16,986 | 0 (6 QualityWarning, 3 CompatibilityWarning) | 170 |
| dEQP-GLES3 | 44,778 | 44,688 | 0 (11 QualityWarning, 1 CompatibilityWarning) | 78 |
| WebGL CTS conformance2 | 261,167 | 261,165 | 2 | (1027 of 1029 pages fully passing) |
| WebGL CTS gles3 | 24,304 | 24,304 | 0 | (759 of 759 pages) |
| WebGL CTS webgl1 | 71,269 | 71,261 | 8 (+3 pages incomplete) | (867 of 875 pages) |

The rerun-r9 README on the server (`server/rerun-r9/README`) has the ES31/32, KHR-Single, EGL and
comparison with r8.
