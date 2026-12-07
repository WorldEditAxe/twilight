//! With the `dawn` feature the library links gpu-remote, which links `libwebgpu_dawn.so`; the library gets an rpath
//! to it so the loader finds both without `LD_LIBRARY_PATH` (`$DAWN_DIR/lib`; the GPU process finds it itself). With the
//! `browser` feature it is named `libvulkan_twilight.so`, the name the guest's package installs it under (libwebgpu.so.1 is
//! found by the target's linker).

fn main() {
    println!("cargo:rerun-if-env-changed=DAWN_DIR");
    // The ELF driver only: the browser page's build (wasm32-unknown-unknown, inside platform-web's module) has no dynamic loader.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    // The library's own references to its entry points (the addresses `vk_icdGetInstanceProcAddr` returns) bind to its own definitions:
    // an application that links the loader has the loader's `vkCreateInstance` and the others first in the global scope, and the
    // loader would call itself.
    println!("cargo:rustc-link-arg-cdylib=-Wl,-Bsymbolic");
    if std::env::var_os("CARGO_FEATURE_BROWSER").is_some() {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-soname,libvulkan_twilight.so");
    }
    if std::env::var_os("CARGO_FEATURE_DAWN").is_none() {
        return;
    }
    let dir = std::env::var("DAWN_DIR").unwrap_or_else(|_| format!("{}/dawn-build/install", std::env::var("HOME").unwrap_or_default()));
    println!("cargo:rustc-link-arg-cdylib=-Wl,-rpath,{dir}/lib");
}
