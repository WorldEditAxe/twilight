//! Link arguments of the desktop libGL: soname `libGL.so.1`, an rpath to Dawn's `libwebgpu_dawn.so` (from
//! gpu-dawn's `links` metadata) and `$ORIGIN`.
//!
//! The window system front ends of the TS native shim (`native/src/{egl,glx,present}.cpp`) and their bridge
//! to the Rust engine (`bridge_rust.cpp`) are compiled here with `$CXX` (default `g++`) and linked into the same
//! library, so one `libGL.so.1` exports `gl*`, `egl*`, `glX*` and `twilight_*` (`native/build-libs.sh` makes the
//! other library names). GLX needs the Xlib / MIT-SHM / Xlib-XCB headers, EGL on Wayland `wayland-client.h`; both
//! are looked up in the system and then in `$TWILIGHT_NATIVE_PREFIX` / `~/hosttools/root/usr` (a `dpkg -x` prefix,
//! see the build server notes). `TWILIGHT_NO_NATIVE=1` skips the front ends (headless library only).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SOURCES: [&str; 5] = ["bridge_rust.cpp", "egl.cpp", "present.cpp", "glx.cpp", "glvnd.cpp"];

/// Building for another machine than this one (the guest's wasm32): headers are checked, nothing is linked or run.
fn cross() -> bool {
    std::env::var("TARGET") != std::env::var("HOST")
}

fn wasm() -> bool {
    std::env::var("TARGET").is_ok_and(|t| t.starts_with("wasm32"))
}

fn try_compile(cxx: &str, code: &str, flags: &[String], libs: &[&str]) -> bool {
    let (mode, libs): (&[&str], &[&str]) = if cross() { (&["-fsyntax-only"], &[]) } else { (&["-o", "/dev/null"], libs) };
    let mut child = match Command::new(cxx)
        .args(["-x", "c++", "-"])
        .args(mode)
        .args(flags)
        .args(libs)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    {
        use std::io::Write;
        if let Some(mut si) = child.stdin.take() {
            let _ = si.write_all(code.as_bytes());
        }
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

/// Include / library flags of a package prefix that has the headers (system first, then the prefixes).
fn find_prefix(cxx: &str, code: &str, libs: &[&str], prefixes: &[PathBuf]) -> Option<Vec<String>> {
    if try_compile(cxx, code, &[], libs) {
        return Some(Vec::new());
    }
    for p in prefixes {
        let inc = p.join("include");
        let mut flags = vec![format!("-I{}", inc.display())];
        for l in ["lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu", "lib"] {
            let d = p.join(l);
            if d.is_dir() {
                flags.push(format!("-L{}", d.display()));
            }
        }
        if inc.is_dir() && try_compile(cxx, code, &flags, libs) {
            return Some(flags);
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_WEBGPU_DAWN_LIB_DIR");
    println!("cargo:rerun-if-env-changed=TWILIGHT_GLVND");
    // TWILIGHT_GLVND=1: the libglvnd vendor library (`native/build-libs.sh`): the same front ends with glvnd.cpp.
    let soname = if glvnd() { "libtwilight-glvnd.so" } else { "libGL.so.1" };
    println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,{soname}");
    let dawn = std::env::var("DEP_WEBGPU_DAWN_LIB_DIR").unwrap_or_default();
    // rustc-link-arg covers the cdylib, the integration tests and examples.
    if !dawn.is_empty() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dawn}");
    }
    if !wasm() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
    native();
}

fn glvnd() -> bool {
    std::env::var("TWILIGHT_GLVND").is_ok_and(|v| !v.is_empty() && v != "0")
}

fn native() {
    println!("cargo:rerun-if-env-changed=TWILIGHT_NO_NATIVE");
    println!("cargo:rerun-if-env-changed=TWILIGHT_NATIVE_PREFIX");
    println!("cargo:rerun-if-env-changed=CXX");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("native/src");
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed=native/exports.map");
    println!("cargo:rerun-if-changed=native/glvnd.map");
    if std::env::var("TWILIGHT_NO_NATIVE").is_ok_and(|v| !v.is_empty() && v != "0") || !src.is_dir() {
        return;
    }
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "g++".into());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut prefixes: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("TWILIGHT_NATIVE_PREFIX") {
        prefixes.push(PathBuf::from(p));
    }
    if let Ok(h) = std::env::var("HOME") {
        prefixes.push(Path::new(&h).join("hosttools/root/usr"));
    }
    let mut flags: Vec<String> =
        ["-std=c++17", "-O2", "-g", "-fPIC", "-fvisibility=hidden", "-Wall", "-Wno-unused-function", "-Wno-unused-parameter"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    // The target's flags for its C++ (the wasm32 guest's atomics, bulk memory and exceptions), as cc-rs reads them.
    if let Ok(target) = std::env::var("TARGET") {
        let var = format!("CXXFLAGS_{}", target.replace('-', "_"));
        println!("cargo:rerun-if-env-changed={var}");
        if let Ok(extra) = std::env::var(&var) {
            flags.extend(extra.split_whitespace().map(String::from));
        }
    }
    let mut srcs: Vec<&str> = vec!["bridge_rust.cpp", "egl.cpp", "present.cpp"];
    let mut libs: Vec<String> = Vec::new();
    if glvnd() {
        let code = "#include <glvnd/libglxabi.h>\n#include <glvnd/libeglabi.h>\nint main(void){return 0;}\n";
        match find_prefix(&cxx, code, &[], &prefixes) {
            Some(f) => {
                flags.extend(f);
                flags.push("-DWB_GLVND".into());
                srcs.push("glvnd.cpp");
            }
            None => panic!("TWILIGHT_GLVND: no libglvnd headers (libglvnd-dev)"),
        }
    }

    let x_code = "#include <X11/Xlib.h>\n#include <X11/extensions/XShm.h>\n#include <X11/Xlib-xcb.h>\nint main(void){return 0;}\n";
    let xlibs = ["-lX11", "-lXext", "-lX11-xcb", "-lxcb"];
    if let Some(f) = find_prefix(&cxx, x_code, &xlibs, &prefixes) {
        flags.extend(f.clone());
        flags.push("-DWB_HAVE_GLX".into());
        srcs.push("glx.cpp");
        libs.extend(f.into_iter().filter(|a| a.starts_with("-L")));
        libs.extend(xlibs.iter().map(|s| s.to_string()));
    } else {
        println!("cargo:warning=no Xlib / MIT-SHM headers: building without GLX");
    }
    let w_code = "#include <wayland-client.h>\nint main(void){return 0;}\n";
    if let Some(f) = find_prefix(&cxx, w_code, &["-lwayland-client"], &prefixes) {
        for a in f {
            if !flags.contains(&a) {
                if a.starts_with("-L") {
                    libs.push(a.clone());
                }
                flags.push(a);
            }
        }
        flags.push("-DWB_HAVE_WAYLAND".into());
        libs.push("-lwayland-client".into());
    } else {
        println!("cargo:warning=no Wayland headers: EGL without the Wayland platform");
    }

    let mut objs = Vec::new();
    for s in &srcs {
        debug_assert!(SOURCES.contains(s));
        let o = out.join(format!("{}.o", s.trim_end_matches(".cpp")));
        let ok = Command::new(&cxx)
            .args(&flags)
            .arg("-c")
            .arg(src.join(s))
            .arg("-o")
            .arg(&o)
            .status()
            .map(|st| st.success())
            .unwrap_or(false);
        if !ok {
            println!("cargo:warning=compiling native/src/{s} failed: the library has no EGL / GLX front ends");
            return;
        }
        objs.push(o);
    }
    for o in &objs {
        println!("cargo:rustc-cdylib-link-arg={}", o.display());
    }
    for l in &libs {
        println!("cargo:rustc-cdylib-link-arg={l}");
    }
    println!("cargo:rustc-cdylib-link-arg=-lstdc++");
    println!("cargo:rustc-cdylib-link-arg=-ldl");
    println!("cargo:rustc-cdylib-link-arg=-lpthread");
    // The C++ symbols are invisible to rustc's own export list: a second version script exports them.
    let map = if glvnd() { "native/glvnd.map" } else { "native/exports.map" };
    println!("cargo:rustc-cdylib-link-arg=-Wl,--version-script={}", manifest.join(map).display());
    if wasm() {
        // wasm-ld has no use for the version script: it exports the C++ front ends' default-visibility symbols
        // (egl*, glX*) only with --export-dynamic (rustc exports the Rust ones itself).
        println!("cargo:rustc-cdylib-link-arg=-Wl,--export-dynamic");
    }
    if glvnd() {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");
    }
    // X libraries found in a prefix are needed at run time too.
    if !wasm() {
        for l in libs.iter().filter(|a| a.starts_with("-L")) {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,{}", &l[2..]);
        }
    }
}
