//! Links `libwebgpu_dawn.so` from `$DAWN_DIR/lib` (default `$HOME/dawn-build/install`).
//!
//! Dependents that produce binaries (platform-desktop) add an rpath from `DEP_WEBGPU_DAWN_LIB_DIR`; this crate's
//! own test binaries get one here.

fn main() {
    if std::env::var_os("CARGO_FEATURE_BROWSER").is_some() {
        // libwebgpu.so.1 of webgpu-browser, found by the target's linker (the sysroot's /usr/lib).
        println!("cargo:rerun-if-env-changed=WEBGPU_BROWSER_LIB_DIR");
        if let Ok(dir) = std::env::var("WEBGPU_BROWSER_LIB_DIR") {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:lib_dir={dir}");
        } else {
            println!("cargo:lib_dir=");
        }
        println!("cargo:rustc-link-lib=dylib=webgpu");
        return;
    }
    println!("cargo:rerun-if-env-changed=DAWN_DIR");
    let dir = std::env::var("DAWN_DIR").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        format!("{home}/dawn-build/install")
    });
    let lib = format!("{dir}/lib");
    println!("cargo:rustc-link-search=native={lib}");
    println!("cargo:rustc-link-lib=dylib=webgpu_dawn");
    println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{lib}");
    println!("cargo:lib_dir={lib}");
}
