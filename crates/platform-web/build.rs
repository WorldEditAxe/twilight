//! The wasm build's stack: the GLSL compiler recurses up to its nesting limit (gl-shader bounds the AST height so
//! that accepted shaders need at most ~7 MB in optimized builds); wasm-ld's default is 1 MB. 16 MB of linear memory
//! is reserved for the shadow stack.
//!
//! The function table is exported and growable (see below).
fn main() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        println!("cargo:rustc-cdylib-link-arg=-zstack-size=16777216");
        // The function table is exported and can grow: a C program that runs in the module's memory imports it (linked
        // with --import-table and a --table-base above the module's entries), so that the function pointers of
        // vkGetInstanceProcAddr are entries it can call (src/hooks.rs, js/loader.mjs `programTable`).
        println!("cargo:rustc-cdylib-link-arg=--export-table");
        println!("cargo:rustc-cdylib-link-arg=--growable-table");
    }
}
