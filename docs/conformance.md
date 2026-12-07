# Conformance levels

`TWILIGHT_CONFORMANCE=full|fast|unsafe` picks how much of OpenGL / Vulkan Twilight emulates exactly. It is read once per
process (`gpu::Conformance::get()`, which an embedder may fix first with `Conformance::set`) by `gl-core`, `vk-core` and
`gpu-dawn`; the GPU process of the Vulkan driver inherits it from the environment. `twb run ... -c full,fast,unsafe` runs
a benchmark at each level; `twb cts ... -c` and `twb piglit run -c` pass the level to the suites (a conformance run is a
`full` run: the other levels exist to see what dropping the features changes).

| level | what it means |
|---|---|
| `full` (default) | everything implemented is advertised and exact |
| `fast` | the extensions and features that are very hard to emulate are **not advertised**: nothing reports support for them |
| `unsafe` | `fast`, plus shortcuts that can hurt correctness but stay inside what WebGPU (Dawn) supports |

## `fast`: what is not advertised

Entry points stay callable; the extension strings, feature bits and queue flags are what change, so programs take their
fallbacks. Only things outside the core version Twilight reports are dropped (Vulkan 1.4 line rasterization, geometry and
tessellation shaders, YCbCr conversion stay).

**Vulkan** (`vulkan/vk-core/src/conformance.rs`, the lists `FAST_DROPPED_EXTENSIONS` and `FAST_DROPPED_FEATURES`; checked by a
unit test against the extension table): fragment shading rate and density maps (`VK_KHR_fragment_shading_rate`,
`VK_EXT_fragment_density_map*`, ...), conservative rasterization, post-depth coverage, sample locations, discard rectangles,
the NV viewport / coverage / representative-fragment extensions, advanced blending, custom resolve, multisampled
render-to-single-sampled, fragment shader interlock, rasterization-order attachment access, tile image, mesh and task
shaders, device generated commands, transform feedback, cooperative matrix / vector, bfloat16, float8, long vectors,
partitioned subgroups, tensors and data graphs, performance queries, memory decompression, placed mappings; and the core
sparse features (`sparseBinding`, `sparseResidency*`, `shaderResourceResidency`) with the sparse queue flag.

**OpenGL** (`crates/gl-core/src/strings.rs`, `FAST_DROPPED_EXTENSIONS`): sparse texture / buffer, fragment shading rate, mesh
shaders, bindless textures, fragment shader interlock / ordering, conservative raster, post-depth coverage, viewport swizzle,
sample locations, window rectangles, advanced blend equations, 64-bit shader integers and float atomics.

## `unsafe`: the shortcuts

`unsafe` follows WebGPU's own rules where Twilight would otherwise emulate more than WebGPU promises, so it works the same in the
browser and in native Dawn. Where a check or a copy exists only to be exact, it is not made.

* **Robustness** (`vulkan/vk-core/src/conformance.rs` `webgpu_robustness`, used by `pipeline::robustness`): an application that
  enables `robustBufferAccess2` or `vertexAttributeRobustness` (or asks for robust vertex inputs per pipeline,
  `VK_EXT_pipeline_robustness`) gets WebGPU's own vertex fetch for every draw: a fetch outside its vertex buffer reads some value
  of the buffer (or the draw is dropped) instead of zeros. At every level a draw whose fetches are proven inside its vertex buffers
  on the host (its vertex and instance range, the indices the host knows: `vulkan/vk-core/src/vertex_bounds.rs`,
  `Exec::prove_vertex_range`) is drawn natively anyway; `unsafe` only also draws the unproven ones (indirect draws, indices only
  the GPU wrote) without pulling them. The exact checks of uniform and storage blocks and of image lookups stay at every level:
  WebGPU's clamped values change what shaders compute (Veloren's clouds pass, a raymarch, took 2.6 ms a frame exact and 7-30 ms
  with clamped texels and words). Measured (RTX 4060 Ti, native 189.7): Veloren 47.6 / 49.4 fps at `full` with every robust draw
  pulled, 71-121 fps at `full` with the proof; `unsafe` with WebGPU's image and buffer robustness ran at 53-54 fps. Leaving
  robustness2 out of `fast` instead does not help: wgpu then compiles its own bounds checks into every shader (naga's
  bounds-check policies), and Veloren ran at 25 fps; `fast` keeps advertising it.
* **Persistent mappings** (`gl-core/src/buffers/mapping.rs`): a read or copy of a buffer looks only at the range it reads, not at
  every mapped buffer (`sync_persistent_range`); this one is exact and is on at every level.
* **No native-only shortcuts.** Every `unsafe` shortcut is behaviour the WebGPU specification itself allows, so it holds in a
  browser exactly as in native Dawn; Dawn toggles outside the spec (`skip_validation`, `disable_robustness`,
  `disable_workgroup_init`) are never used.
* Further shortcuts are added where a profile (`twb profile`) shows a measured gain, each listed here when it lands.

Never use `unsafe` for conformance runs.
