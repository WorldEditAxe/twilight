//! With the `dawn` feature the tests link `libwebgpu_dawn.so`; give them an rpath to it, as `gpu-dawn`'s own tests get.

fn main() {
    println!("cargo:rerun-if-env-changed=DAWN_DIR");
    if std::env::var_os("CARGO_FEATURE_DAWN").is_none() {
        return;
    }
    let dir = std::env::var("DAWN_DIR").unwrap_or_else(|_| format!("{}/dawn-build/install", std::env::var("HOME").unwrap_or_default()));
    println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{dir}/lib");
}
