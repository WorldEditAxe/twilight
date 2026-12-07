# rr10 full suite run — 2026-10-08 (Rust engine, GPU process + DontInline layer, uncommitted patch)
Build server, RTX 4060 Ti (Dawn/Vulkan). 245.4 min total, peak 13.6 GiB. Baseline: rr9 (~/rr9/official-conformance-full).
Record only — nothing fixed.

| Suite | Pass | NotSupported/Skip | Warn | Fail/Timeout/Crash | vs rr9 |
|---|---|---|---|---|---|
| KHR-GL46 | 19,494 | 220 | 0 | 0 | identical |
| Piglit (59,115) | 57,714 | 1,400 skip | 0 | 1 timeout | 4 explosion tests now pass; timeout also in rr9 |
| KHR-Single-GL46 | 11,338 | 0 | 0 | 10 timeout (subgroups dvec) | 4 fewer timeouts (14 -> 10) |
| dEQP-GLES2 | 16,986 | 170 | 9 (3 Compat, 6 Quality) | 0 | identical |
| dEQP-GLES3 | 44,688 | 78 | 12 (11 Quality, 1 Compat) | 0 | new Compat warn: flush_finish.flush_wait |
| dEQP-GLES31 | 37,751 | 50 | 1 Quality | 0 | identical |
| KHR-GLES2 / 3 / 31 / 32 | 439 / 6,475 / 4,094 / 1,399 | 34 / 23 / 7 / 6 | 0 | 0 | identical |
| GLESEXT | 1,095 | 2 | 0 | 0 | identical |
| KHR-NoContext | 35 | 1 | 0 | 0 | identical |
| dEQP-EGL | 3,178 | 934 | 5 Quality | 0 | identical statuses |
| Piglit GLX | 115 | 7 skip | 0 | 0 | arb_sync_control timing fail->pass; context-flush-control crash->skip |
| WebGL dEQP-GLES3 | 759/759 pages (24,304 cases) | | | 0 | |
| WebGL conformance2 | 1,184/1,184 pages (299,762 cases) | | | 0 | |
| WebGL1 | 887/887 pages (86,328 cases) | | | 0 | |

Non-pass list:
- Piglit timeout: spec@ext_texture_env_combine@texture-env-combine (900 s; rr9 in-process also timed out; TS engine passes)
- KHR-Single timeouts (10): KHR-Single-GL46.subgroups.* (see ~/rr10/full/khrx/single/failures.txt)
- dEQP-GLES3 Compat warning: dEQP-GLES3.functional.flush_finish.flush_wait (was Pass in rr9; timing-based)
Data: ~/rr10/full on 192.168.0.5 (results.csv / *.tsv / summary.txt per suite); log ~/rr10/full.log.
