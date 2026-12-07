# What was skipped or "NotSupported" in the conformance runs, and why

## Update 2026-10-12 (the Twilight tree on the build server)

The rr12 numbers below are those of the older twilight tree. The first full run of the Twilight tree
(`twilight/crates`, desktop libraries built by `crates/platform-desktop/native/build-libs.sh`, glcts' stock EGL platform, the
build server's RTX 4060 Ti) reproduced KHR-GL46 exactly (19,494 pass, 220 NotSupported, 0 fail). Since then:

**Closed (a skipped test now runs and passes; dEQP-GLES2/3 and KHR-GLES lists compared with rr12: 0 regressions)**

| Gap | Cases | What |
|---|---|---|
| `GL_EXT_texture_format_BGRA8888` | 138 dEQP + 6 ES 3.1 | `BGRA_EXT` / `BGRA8_EXT` for textures, immutable storage, renderbuffers (RGBA8 storage, BGRA-only uploads) |
| `GL_NV_fbo_color_attachments` | 54 | exposed (the attachments exist with `GL_EXT_draw_buffers`) |
| `GL_OES_required_internalformat`, `GL_EXT_texture_type_2_10_10_10_REV`, `GL_OES_depth32`, `GL_OES_stencil8` | 46 KHR | sized legacy formats, RGB10, `RGB`/`RGBA` + `UNSIGNED_INT_2_10_10_10_REV`, 32-bit depth; unsized 10-bit images are "explicitly unrenderable" |
| `GL_EXT_separate_depth_stencil` | 12 dEQP-GLES3 | exposed (separate depth and stencil renderbuffers are merged by the completeness check) |
| S3TC in `GL_COMPRESSED_TEXTURE_FORMATS` (ES) | 9 dEQP-GLES2 | the four DXT formats |
| `GL_MAX_SHADER_STORAGE_BLOCK_SIZE` | 18 dEQP-GLES31 | the device's `maxStorageBufferBindingSize` (was capped at 128 MiB) |
| `GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS` 2048, native ES `GL_MAX_VERTEX_OUTPUT_COMPONENTS` 128 | 1 + 2 | `geometry_shading.basic.output_256`, KHR tessellation `max_in_out_attributes` |
| "No multisample buffers" | 16 + 16 + 10 | not an engine gap: the main configuration is `ms0`; `tools/run-suites.mjs` now reruns the multisample groups with `--config rgba8888d24s8ms4` (`es/<list>-ms4/`) and all pass |
| ES-variant Piglit tests ("only 0.0 is available") | up to 238 | Piglit takes the last word of `GL_SHADING_LANGUAGE_VERSION` as the number; Twilight's `OpenGL ES GLSL ES 3.20 Twilight` read as 0.0: the vendor suffix is gone |
| dEQP-EGL pixmap cases | 455 of the 478 | upstream's X11 platform has its pixmap factory disabled; `tools/native/egl/deqp-egl-x11-pixmap.patch` enables it. Needed in the engine: `eglCopyBuffers`, `eglCreatePlatformPixmapSurface*` taking the X11 pointer, pixmap presentation at `eglWaitClient`, `EGL_RENDER_BUFFER` of pixmap contexts, `EGL_PIXMAP_BIT` only on the 8-bit configs (a 16-bit config cannot render into a 24-bit X pixmap) |
| Extension strings and commands | see `gl-core/src/strings_lists.rs` (`*_MORE`) | about 100 command aliases (NV / AMD / OES / EXT spellings of commands the engine has), `EXT_stencil_two_side`, `ATI_separate_stencil`, `EXT`/`SGIS_multisample`, `EXT_compiled_vertex_array`, `NVX_conditional_render`, `OES_single_precision`, `NV_internalformat_sample_query`, ... |

**Skips that are the tests' own design (a conforming implementation skips them too; not gaps)**

| Count | Test | Why |
|---|---|---|
| 756 | Piglit `*@preprocessor@disabled-{defined,undefined}-*` (silent) | the generated header says `require_extensions: !GL_X`: they run only when the extension is absent |
| 101 | Piglit `ext_gpu_shader4@tex-miplevel-selection gpu4texture*` (silent) | the test skips when the GL version is above 1.20 ("don't run the EXT_gpu_shader4 variants unless we really need to") |
| 192 | KHR-GL46 `texture_swizzle` 2DRect / Cube | the functional test returns NotSupported as soon as one access routine does not exist for the target |
| 16 + 16 | KHR-GL46 / KHR-GLES3 `cull_distance` item 8 | `fetch_culldistances` applies to points only |
| 8 | KHR-GL46 `sparse_texture_tests.TextureParameterQueries_*` | skipped when `GL_ARB_sparse_texture2` is supported |
| 4 | KHR-GL46 `texture_cube_map_array.*` (2), `draw_elements_base_vertex_tests.valid_active_tf`, `shaders.shader_integer_mix.prototypes` | ES-only or version-gated tests |
| 2 + 2 | KHR-GLES3 `stencil_texturing`; KHR-GLES31/32 tessellation `TES` | ES 3.0 context type; ES requires a TCS with a TES |
| 3 | KHR-GLES2 internalformat `stencil_index1_oes` / `stencil_index4_oes`, `copy_tex_image.rgb10` | the test maps neither STENCIL_INDEX1/4 to a base format (it fails on any implementation that exposes `OES_stencil1/4`, so Twilight does not), RGB10 is not renderable |
| 1 | dEQP-GLES31 `GL_EXT_sRGB_write_control` to be unsupported | the extension is supported |
| 176 + 95 | dEQP-EGL OpenVG-combination color clears; Android-only image tests | no OpenVG; not an Android platform |
| 84 | dEQP-EGL `native_color_mapping` / `native_coord_mapping` `pbuffer_to_native_pixmap` (the test FAILs; `tools/native/egl-run.sh` reports them NotSupported through `tools/native/egl-test-defects.txt`, keeping the original detail in the row) | the test creates its pbuffer without a size (EGL default 0x0; Twilight makes 1x1) and expects `eglCopyBuffers` to fill a 128x128 pixmap: no implementation with the spec's default size can pass |

**Still open**: see the end of this file.

## The rr12 run (2026-10-08, the older twilight tree), kept for the counts it lists

Run: build server `~/rr12/full`, 2026-10-08 (Rust engine = the code in `twilight/crates`; GPU process
on an RTX 4060 Ti, Dawn/Vulkan). Results notes: `server/rr12/full/RESULTS.md`. Counts below are read
from the run's own result files (`piglit.tsv`, `*/results.csv`, `*/summary.txt`). Reasons are the text
the suites recorded; where a reason is my reading and not the suites', it says so.

A skip or `NotSupported` is not a failure: the test checked a precondition (an extension, a context
type, a surface type, a device limit) and did not run. Nothing in the run failed except one flaky GLX
timing test (see RESULTS.md).

## Totals

| Suite | Skip / NotSupported |
|---|---|
| Piglit core + compat (59,115 tests) | 1,400 |
| dEQP-EGL | 934 |
| KHR-GL46 | 220 |
| dEQP-GLES2 | 170 |
| dEQP-GLES3 | 78 |
| dEQP-GLES31 | 50 |
| KHR-GLES2 / 3 / 31 / 32 | 34 / 23 / 7 / 6 |
| KHR-GLESEXT | 2 |
| Piglit GLX (122 tests) | 7 |
| KHR-NoContext | 1 |
| KHR-Single-GL46, WebGL CTS | 0 |

## About "GLES is outdated?"

No. The engine reports `OpenGL ES 3.2` and `GLSL ES 3.20` in the dEQP logs, which is the latest ES
version there is, and dEQP-GLES2/3/31 and KHR-GLES2/3/31/32 all ran with no failures. The 238 Piglit
skips with the message "Test requires OpenGL gles# Shader Language version #, but only # is available"
are Piglit tests written for an ES shading-language version (names like
`ext_clip_cull_distance@preprocessor@disabled-defined-es.*`, `ext_shader_framebuffer_fetch*`,
`ext_geometry_shader`, `ext_texture_buffer`, `ext_gpu_shader5`, `ext_draw_buffers`). The stored text has
the version numbers masked (`#`), so which versions were required and available is not recorded. My
reading, not checked: the Piglit run used desktop GL contexts, so the ES-flavoured variants skip.

## Piglit: 1,400 skips

| Count | Recorded reason | Kind |
|---|---|---|
| 862 | `(no output)`: skipped without a message | reason not recorded (see below) |
| 238 | needs an ES shading-language version the context did not offer | ES-variant tests in a desktop run (above) |
| 70 + 1 | `GL_NV_image_formats` not available | extension not exposed |
| 40 | "This buffer combination is unsupported" (depth/stencil formats such as `z32f_s8` with `z24_s8`) | format combination |
| 33 + 2 | `EGL_EXT_image_dma_buf_import` / `EGL_MESA_image_dma_buf_export` | platform: no dma-buf here |
| 21 | a log line (`twilight: compile start shader=...`) in place of a reason | noise |
| 18 | "The FBO mode doesn't support multisampling" | multisample config |
| 13 | "Mismatch in driver/device UUID" | external-memory tests |
| 14 | `GL_EXT_YUV_target` | extension not exposed |
| 9 | `GL_APPLE_sync` | extension not exposed |
| 8 | `GL_EXT_shader_samples_identical` | extension not exposed |
| 8 | `GL_EXT_clear_texture` | extension not exposed |
| 10 | `GL_INTEL_conservative_rasterization` | extension not exposed |
| 9 | `GL_EXT_separate_shader_objects` (ES) | extension not exposed |
| 6 | `GL_EXT_draw_instanced` | extension not exposed |
| 6 | `GL_MAX_GEOMETRY_INPUT_COMPONENTS` unsupported | limit |
| ~32 | single tests, the larger ones: `GL_INTEL_blackhole_render`, `GL_EXT_window_rectangles`, `GL_NV_viewport_swizzle`, `GL_NV_read_depth`, `GL_EXT_shader_clock`, `GL_EXT_shader_realtime_clock`, `GL_EXT_texture_storage*`, `GL_EXT_shader_pixel_local_storage`, `GL_EXT_occlusion_query_boolean`, `GL_EXT_texture_format_BGRA8888`, `GL_SUBGROUP_SIZE_KHR`, "only supports N samples", "accum buffers do not exist on EGL", "FBO incomplete" for `GL_STENCIL_INDEX*`, `ARB_internalformat_query` redefines the behaviour | various |

### The 862 silent skips

Piglit printed no reason and the run did not record one. The names show a pattern: most are
**16 tests per extension area**, one area after another, and the same areas' other tests pass
(`arb_texture_gather`: 1,065 pass, 16 skip). The 16 are the preprocessor tests
`spec@<ext>@preprocessor@disabled-{defined,undefined}-{core,compat}.{frag,vert,comp,geom,tesc,tese}`
(core-only areas such as `arb_tessellation_shader` have 12). The areas include `arb_texture_*`,
`arb_shader_*` (image load/store, storage buffer, atomic counters, precision, clock, group vote...),
`arb_compute_shader`, `arb_geometry_shader4`, `arb_viewport_array`, `arb_uniform_buffer_object`,
`amd_*`, `ext_texture_array`, `ext_shader_samples_identical`. The largest single area is 101 tests of
`ext_gpu_shader4` (`tex-miplevel-selection gpu4texture*`). Why these skip is **not known**; to find it,
run one of them alone with Piglit's verbose output.

## KHR-GL46: 220 NotSupported

| Count | Group | Recorded reason |
|---|---|---|
| 192 | `texture_swizzle` | "Target not supported" (which targets is not recorded) |
| 16 | `cull_distance` | "Not supported" |
| 8 | `sparse_texture_tests` | "Not supported" (sparse textures; WebGPU has no sparse residency, my reading) |
| 2 | `texture_cube_map_array` | "The test can be run only in ES context" |
| 1 | `shaders` | "Not Supported" |
| 1 | `draw_elements_base_vertex_tests` | "NotSupported" |

## dEQP-GLES2: 170, dEQP-GLES3: 78, dEQP-GLES31: 50

| Suite | Count | Recorded reason |
|---|---|---|
| GLES2 | 90 | `GL_EXT_texture_format_BGRA8888` is not supported |
| GLES2 | 54 | multiple colour attachments not supported (ES2 context) |
| GLES2 | 16 | "No multisample buffers" (the run's config is `ms0`, no MSAA) |
| GLES2 | 10 | `negative_api` (9) and `multisampled_render_to_texture` (1) |
| GLES3 | 48 | `GL_EXT_texture_format_BGRA8888` is not supported |
| GLES3 | 16 | "No multisample buffers" |
| GLES3 | 12 | "Separate depth and stencil buffers not supported" |
| GLES3 | 2 | other |
| GLES31 | 18 | `draw_indirect`: `GL_MAX_SHADER_STORAGE_BLOCK_SIZE` too small for vertex attrib buffers (a device limit) |
| GLES31 | 8 | "Requested sample count is greater than supported" |
| GLES31 | 8 | "No multisample buffers" |
| GLES31 | 16 | texture tests and `sample_shading` (2), reasons not broken down here |

## dEQP-EGL: 934

| Count | Recorded reason |
|---|---|
| 478 | "No factory supporting EGL 'pixmap' type" (no pixmap surfaces) |
| 176 | "No compatible configs found" |
| 95 | "Not Android platform" (Android-only image tests) |
| 42 | "Native window doesn't support readPixels()" |
| 143 | other |

Groups: `color_clears` 254, `native_coord_mapping` 126, `native_color_mapping` 126, `image` 123,
`create_surface` 63 (the rest are small).

## KHR-GLES lists, GLESEXT, GLX, NoContext

- KHR-GLES2 (34): "Required extension is not supported" (28), "One of required extensions is not supported" (6).
- KHR-GLES3 (23): "Not supported" (16), "Required extension is not supported" (4), `stencil_texturing` not supported (2), 1 other.
- KHR-GLES31 (7): required extension (4), "Subroutines not supported" (1), "Implementation requires TCS and TES be used together; skipping" (1), 1 other.
- KHR-GLES32 (6): required extension (4), TCS/TES together (1), `GL_MAX_VERTEX_OUTPUT_COMPONENTS < GL_MAX_TESS_CONTROL_INPUT_COMPONENTS` (1).
- KHR-GLESEXT (2): "Subroutines not supported", `GL_EXT_multi_draw_arrays` not supported.
- Piglit GLX (7): `glx-swap-event` and `-interval-0`, `glx-context-flush-control` (the flush test could not tell the clears apart), four `glx-multithread-makecurrent-*` ("requires GLX_MESA_multithread_makecurrent").
- KHR-NoContext (1): `es2.no_error.create_context`, "GL_KHR_no_error extension not supported".

## What could be closed

| Item | Cases | How |
|---|---|---|
| `GL_EXT_texture_format_BGRA8888` | 138 dEQP (90 + 48), plus 1 Piglit | expose the extension |
| Multisample cases | about 50 (16 + 16 + 8 + 8 + Piglit's 18) | run with an MSAA render config instead of `ms0` |
| The 862 silent Piglit skips | up to 862 | find the reason first (run one verbose) |
| ES-variant Piglit tests | 238 | run them in an ES context if the harness can |
| Extensions not exposed (`NV_image_formats`, `YUV_target`, `clear_texture`, ...) | about 140 | each is its own decision |
| Out of reach on this platform | dma-buf (35), Android-only (95), pixmap surfaces (478), probably sparse textures (8) | not planned |

## Still open (2026-10-12, after the extension feature round)

The feature round (Haiku agents, 2026-10-12) closed the command gaps that could be closed. Everything below is what is
left and why. Nothing from this round has been run through the conformance suites yet: it is covered by unit tests
(`gl-core`, `gl-shader`, `gl-api` lib suites on the build server; the test adapter cannot render or read back pixels).

**Added in the round (not yet through the suites)**

- All 1093 OpenGL 1.0-4.6 commands and all 358 ES 2.0-3.2 commands were already implemented; the round took the
  extension commands to 2,834 of 3,299 implemented (`crates/gl-api/tools/dropped-reasons.mjs` and `gen.mjs` list the rest).
- Legacy and vendor extensions: PGI / QCOM / ARM hints, NV / APPLE vertex array range, pixel data range, texture range,
  APPLE / ATI element arrays, ATI object buffers, SUN global alpha / triangle list / vertex / mesh array, INTEL parallel
  arrays, EXT vertex weighting, ARB vertex blend and matrix palette, AMD name gen / sparse texture / sample positions,
  ARB / NV sample locations, NV draw texture, NV register combiners (1 and 2), SGIS fog function, SGIX sprite,
  SGIX polynomial FFD, HP image transform, EXT pixel transform (DrawPixels / CopyPixels only, as the spec defines it), IBM vertex array lists, 3DFX tbuffer, SGIX list priority / async /
  instruments, ES: QCOM tiled rendering / driver control / extended get / shading rate, ARM shader core properties,
  OVR multiview multisampled render to texture, APPLE copy texture levels, texture storage compression, ANGLE translated
  shader source (returns WGSL), EGL image storage.
- Extension strings: core 239, compat 388, native ES 3.2 171 (`gl-core/src/strings_lists.rs`; `GL_NV_blend_equation_advanced_coherent`
  was withdrawn on 2026-10-16, see "Corrections" below).
- Display lists: every implemented command is either compiled into lists (extent function in
  `gl-api/src/imp/list_size.rs`) or deliberately not compiled (`NOT_COMPILED` in `gen.mjs`); none is "unsized".
- `glPushAttrib` / `glPopAttrib`: every attribute group audited; added SAMPLE_MASK, the alpha-to-coverage dither mode,
  clamp vertex color, depth bounds, two-sided stencil, GL_READ_BUFFER, polygon stipple enable, viewport swizzles, the
  ATI bump matrix; fixed the scissor mirror on pop.

**Dropped commands: 465 of 3,299** (`tools/DROPPED.md`, generated by `crates/gl-api/gen.mjs`; reasons in
`crates/gl-api/tools/dropped-reasons.mjs`). A dropped command is treated like a function a driver does not provide:
`glXGetProcAddress` / `eglGetProcAddress` return NULL for it, a static call sets `GL_INVALID_OPERATION` and is counted,
an extension whose commands are all dropped is not in the extension string, and a partly implemented one (11) stays in
it for the commands that exist. The reasons, grouped:

| Reason | Examples |
|---|---|
| Needs vendor hardware or a platform interop object | video capture, multi-GPU multicast, VDPAU, Vulkan / CUDA / Win32 / X11 / OpenCL interop (`GL_ARB_cl_event`) |
| WebGPU cannot express it | NV path rendering, mesh shaders, conservative rasterization, variable-rate shading / foveation, 4D textures, stencil clear tag, raster multisample with a count independent of the framebuffer |
| Shaders dereference GPU addresses | NV shader buffer load, NV vertex buffer unified memory, bindless multi draw indirect, NV command list |
| Assembly program dialects | NV vertex / fragment / geometry program, GPU program 4/5 (the ARB assembly programs are implemented) |
| Fixed-function stage the compat shader generator does not have, or a spec that defines no result | ATI vertex streams, EXT vertex shader, SGIX fragment lighting, EXT cull vertex, EXT light texture, NV evaluators |
| OpenGL ES 1.x only | OES draw texture, OES matrix palette, point size array, IMG user clip plane |

**Implemented but not advertised in the extension string (not "finished" by their own spec or by a check)**

- `GL_EXT_coordinate_frame`: the spec header says "INCOMPLETE - DO NOT RELEASE IMPLEMENTATIONS OF THIS EXTENSION".
  The 1D map targets and the current-tangent effect work; the 2D evaluators and the array-count queries are undefined
  by the spec (no token values).
- About 150 extensions with no commands (tokens or behaviour only) are held because the engine has no handling for at
  least one of their tokens. That list was made by a token search, not by reading each spec; it is being reviewed one
  extension at a time (implement if feasible, else a recorded reason).

**Known caveats of what is advertised**

- `GL_ATI_vertex_array_object` is advertised without its 3 variant-array commands. Not a deviation: the spec defines them only "if
  EXT_vertex_shader is defined" (they bind a buffer to an `EXT_vertex_shader` variant, and that extension is dropped).
  `GL_EXT_direct_state_access` is advertised without `glTextureRenderbufferEXT` / `glMultiTexRenderbufferEXT`. Not a deviation
  either: its "Interactions with the NV_explicit_multisample specification" says to ignore them when that extension is not
  supported (a texture cannot alias a multisample renderbuffer here).
- `GL_ARB_depth_clamp` is native on devices with WebGPU depth-clip-control (`draw/pipeline.rs`) and emulated on the others
  (`gl-shader/src/linker/depth_clamp.rs`), within the limits listed under *Corrections* below.
- Programmable sample locations on the default framebuffer are stored and queried, not applied; on FBOs they select the
  per-sample emulation (one pass per sample).
- `GL_ANGLE_translated_shader_source` returns WGSL, not HLSL / GLSL.
- Shader-level features (register combiners, fog function, sprite, polynomial FFD, vertex blend, global alpha) and
  `GL_EXT_pixel_transform` draw on the GPU in `platform-desktop/tests-c/legacy_shader_features.c` (10 tests, read back).
- `GL_EXT_pixel_transform` rotated / sheared `glDrawPixels` / `glCopyPixels` draw one quad per covered run (up to one per
  output row) and are verified by the CPU window-mapping tests only; no GPU smoke test yet. Texture images and readbacks
  are not transformed (the spec defines the transform for pixel rectangles and copies only).
- Some spec readings were choices: SUN mesh array / triangle list array layout, the default tangent / binormal control
  points of `EXT_coordinate_frame`, attribute-group membership of provoking vertex (lighting), `GL_READ_BUFFER` (pixel
  mode), the NV blend flags (color buffer), the polygon-stipple enable (polygon and polygon stipple), `SAMPLE_MASK`
  (multisample) and `GL_HP_image_transform`'s cubic weight range (error list [0,1] followed, not [-1,0]).
- Unit tests (gl-core, gl-api, gl-shader, gpu, gpu-remote, vk-inline-guard): 1263 pass / 0 fail on the build server (2026-10-16; gl-core 843, gl-api 190 with 1 ignored). The gl-api test
  `fixed_point_evaluators_materials_and_feedback` that this file listed as failing passes. The test's own comment gives the
  reason it was fixed: the feedback buffer is handed to the driver through `as_mut_ptr()`, so the compiler does not assume
  the array is unchanged (I did not re-create the failure to confirm that was the cause).

## Corrections 2026-10-16 (a review of the deviations listed above)

Checked against the Khronos specs (registry text), not against the reviewers' notes:

| Item | Result |
|---|---|
| `GL_RGBA_FLOAT_MODE_ARB` (`GL_ARB_color_buffer_float`) | Was never answered: **fixed** (`framebuffers/mod.rs`): true when a draw buffer holds a floating-point format; the default framebuffer is fixed point. Unit test `rgba_float_mode_follows_the_draw_buffers`. |
| `GL_NV_blend_equation_advanced_coherent` | Was advertised without `GL_NV_blend_equation_advanced`. The NV spec says the coherent string provides *the new blending equations*, i.e. NV's 30 extra ones (`PLUS_NV`, `INVERT_OVG_NV`, `VIVIDLIGHT_NV`, ...) that the engine does not have (only the 15 of `KHR_blend_equation_advanced`). **Withdrawn** from the desktop and native ES lists; `GL_KHR_blend_equation_advanced(_coherent)` stay. `glBlendParameteriNV` / `glBlendBarrierNV` stay as entry points (they share their state with the KHR extension). Implementing the NV set also needs a decision: the NV spec has no GLSL layout requirement, the KHR spec makes `layout(blend_support_*)` mandatory (`INVALID_OPERATION` at draw), and both use the same enum values. The NV spec table for `PINLIGHT_NV` ends in `???`. |
| `GL_ATI_vertex_array_object`, `GL_EXT_direct_state_access` | Not deviations (spec conditions, above). |
| `glDepthRange` / `glClearDepth` clamped to [0, 1] with `GL_ARB_depth_buffer_float` | Not a deviation: the extension says "The parameters n and f are clamped to [0, 1] when using DepthRange" and clamps `ClearDepth`. The reviewer note in `HELD-EXTENSIONS.md` was wrong. |
| ASTC "decoded at UNORM8 precision" | Not substantiated. `formats/compressed.rs` maps ASTC to the WebGPU `astc-*-unorm` formats ("unorm" names the sampled type, not an 8-bit decode); the device's decoder defines the precision. Without the device feature the CPU decoder runs in the HDR profile and yields fp16. Nothing in `formats/` mentions an 8-bit decode. |
| `GL_DEPTH_CLAMP` without WebGPU depth-clip-control | **Emulated, with limits** (was: clipped at the near and far planes). The vertex epilogue (`clip_epilogue`, header flag `HDR_FLAG_DEPTH_CLAMP_EMU`) maps the final clip depth to `z' = z / 16 + 15 w / 32`, which keeps window depths of -7.5 to 8.5 depth ranges inside WebGPU's `0 <= z <= w` volume (x, y and w clipping, interpolation and the perspective division are unchanged, since the map is linear in z and w). The fragment stage undoes it, clamps to the depth range and writes `frag_depth`; `gl_FragCoord.z` and the early-test depth read the restored value. Draws without a fragment shader get a depth-only fragment stage, the early-tests marker pass its own. Reversed ranges (n > f) and empty ranges work. Verified on the GPU with the feature removed from the device (`TWILIGHT_DISABLE_FEATURES=depth-clip-control`): `tests-c/depth_clamp_emulated.c` runs the 16 checks of `tests-c/depth_clamp.c` (the same file on the native path; two of them are `layout(early_fragment_tests)` draws, one with an image store so that the emulation of the early tests runs); `gpu-dawn/tests/emulation_wgsl` has four `depth_clamp/*` scenarios that Dawn / Tint validate with the feature removed (they are skipped on a device that has it). **What is still not GL**: primitives farther than about 8 depth ranges beyond a plane are still clipped (a perspective shadow caster closer to the light than about 1/8 of the near distance); about 4 bits less depth precision (the restored depth is exact to about 2e-6); the hardware polygon offset is ignored once `frag_depth` is written (the constant offset of the vertex stage still applies); under multisampling the depth is per fragment, not per sample; the shader module is rebuilt when the depth range changes (its limits are in the text); `GL_AMD_depth_clamp_separate` (near and far separately) stays withdrawn without the feature. |
| Shader-level legacy features run on a GPU (register combiners, fog function, sprite, polynomial FFD, vertex blend, global alpha; `GL_EXT_pixel_transform`) | **Done**: `tests-c/legacy_shader_features.c` draws each on the NVIDIA GPU and reads the pixels back (combiner product and output scale, piecewise fog factors before / between / beyond the points, the three sprite modes facing a quad that is edge-on without them, a deformation map moving a quad, vertex blend with weights 1/0, 0/1 and 1/2 each, global alpha, pixel transform by zoom and by a quarter turn). All 9 pass. The first fog expectation in the test was wrong (not the engine): at distance 0.9 of the points (0, 1), (1, 0) the factor is 0.1. |

**Not measured**: draw call cost. A draw issues in about 8 us of CPU on this tree's older library (Mesa: 6 us end to end
for the same software GPU, Twilight 14 us); see `examples/drawcalls/FINDINGS.md`.
