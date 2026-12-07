//! The GPU process binary finds `libwebgpu_dawn.so` through an rpath (from gpu-dawn's `links` metadata).

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_WEBGPU_DAWN_LIB_DIR");
    if let Ok(dir) = std::env::var("DEP_WEBGPU_DAWN_LIB_DIR") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
        println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{dir}");
    }
}
