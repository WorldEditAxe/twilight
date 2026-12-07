# Twilight

OpenGL 4.6 (core and compatibility), GLX/EGL and Vulkan 1.4 on WebGPU.

    crates/gpu            the GraphicsAdapter interface between the GL engine and a WebGPU
    crates/gl-shader      GLSL / ESSL / SPIR-V / ARB programs / fixed function to WGSL
    crates/gl-core        the GL state machine
    crates/gl-api         the GL entry points (generated from gl.xml)
    crates/gpu-dawn       the adapter over webgpu.h: Dawn on the desktop; with the `browser`
                          feature, libwebgpu.so.1 of webgpu-browser, which is /dev/webgpu
    crates/gpu-remote     the desktop's GPU process (not used in the guest)
    crates/gpu-web        the adapter over the imports of a page's navigator.gpu (platform-web)
    crates/platform-desktop   libGL.so.1 / libEGL.so.1 / ...: the Rust entry points and
                          native/src, the GLX and EGL front ends (C++)
    crates/platform-web   the browser build (wasm32-unknown-unknown): one module with OpenGL and Vulkan
    crates/platform-nanite   platform-web inside a nanite process (twilight-nanite.wasm): a position-independent library in the
                          process's memory, with EGL, GLX and the conversions of a 64-bit guest's calls, for programs of every
                          architecture (nanite/visor/TWILIGHT.md)
    crates/vk-types       Vulkan types, constants and command signatures (generated from vk.xml)
    crates/vk-shader      SPIR-V (Vulkan environment) to WGSL
    crates/vk-core        the Vulkan engine over gpu::GraphicsAdapter
    crates/vk-decode      CPU decoders of the block-compressed texture formats
    crates/vk-api         the Vulkan C ABI: every vk* symbol and the loader's ICD interface
                          (vulkan/README.md: design, status and the CTS scripts)

In a wasm32 Linux guest (`twilight-run <program>`) the path is

    GL call -> gl-core -> gpu-dawn -> libwebgpu.so.1 -> /dev/webgpu -> the page's navigator.gpu

and nothing else: no GPU process, Dawn, Vulkan or EGL driver. `GL_RENDERER` is
`Twilight [<version>] <-> <gpu> [<browser>]`: the version is Twilight's, the GPU and the browser are
reported by the host.

All WGSL is machine-generated at run time (there are no `.wgsl` files). Every module starts with comment lines naming
its generator, its source file and what it is for (`crates/gl-shader/src/provenance.rs`; `tag_wgsl!` in a generator),
so a dumped module (`TWILIGHT_DUMP_WGSL=1`) or a Tint error leads back to the code:

    // Machine-generated WGSL: Twilight (OpenGL on WebGPU) builds this text at run time; do not edit it by hand.
    // Generator: gl_core::fb_fetch::snapshot_wgsl
    // Source:    crates/gl-core/src/fb_fetch.rs
    // Purpose:   render pass that copies one attachment of the draw framebuffer ...

    cargo build --release -p platform-desktop --no-default-features --features browser

(for wasm32-unknown-linux-musl; the recipe does it). `cfg(target_arch = "wasm32")` in gl-api
and gl-core means the browser build only: `all(target_arch = "wasm32", not(target_os = "linux"))`.
