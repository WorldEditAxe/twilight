# rr12 full suite run — 2026-10-08 (Rust engine; rr10 patch + texture-env-combine + inline-guard fixes)
Uncommitted working tree; 179.9 min, peak 16.1 GiB. Baseline: rr10 (~/rr10/full/RESULTS.md).

| Suite | Pass | NotSupported/Skip | Warn | Fail/Timeout | vs rr10 |
|---|---|---|---|---|---|
| KHR-GL46 | 19,494 | 220 | 0 | 0 | identical |
| Piglit (59,115) | 57,715 | 1,400 skip | 0 | 0 | texture-env-combine timeout -> pass |
| KHR-Single-GL46 | 11,348 | 0 | 0 | 0 | 10 subgroups timeouts -> pass (88 -> 32 min) |
| KHR-NoContext | 35 | 1 | 0 | 0 | identical |
| dEQP-GLES2 | 16,986 | 170 | 9 | 0 | identical |
| dEQP-GLES3 | 44,688 | 78 | 12 | 0 | identical (incl. flush_wait Compat warning) |
| dEQP-GLES31 | 37,751 | 50 | 1 | 0 | identical |
| KHR-GLES2/3/31/32 | 439/6,475/4,094/1,399 | 34/23/7/6 | 0 | 0 | identical |
| GLESEXT | 1,095 | 2 | 0 | 0 | identical |
| dEQP-EGL | 3,178 | 934 | 5 | 0 | identical |
| Piglit GLX | 114 | 7 skip | 0 | 1 flaky | glx_arb_sync_control@timing flake (see below) |
| WebGL dEQP-GLES3 / conf2 / WebGL1 | 24,304 / 299,762 / 86,328 cases | | | 0 | identical |

GLX: `timing -msc-delta 1` failed; 3 reruns: run1 `-divisor 1` fail, run2 all pass, run3 `-msc-delta 1` fail.
Pre-existing flaky timing family (failed in rr9 too), not caused by these fixes.
