//! The GPU environment of an unmodified program (used by the desktop libGL in process and by the GPU process of
//! `gpu-remote`): what the build server's `~/twilight-cts/nvenv.sh` sets by hand
//! (a Vulkan ICD file, the NVIDIA libraries' dependencies, the glvnd EGL vendor file the NVIDIA Vulkan driver
//! bootstraps through), found by the library itself before Dawn creates its instance.
//!
//! Rules (all skipped with `TWILIGHT_NO_GPU_ENV=1`):
//! * `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` already set: the user chose the driver; only the dependency preload below
//!   applies to it.
//! * Otherwise the standard ICD directories (`~/.local/share/vulkan/icd.d`, `$XDG_DATA_HOME`/`$XDG_DATA_DIRS`,
//!   `/etc/vulkan/icd.d`, `/usr/share/vulkan/icd.d`, `/usr/local/share/vulkan/icd.d`) are probed: when one of them holds
//!   an NVIDIA ICD the Vulkan loader finds it itself and nothing is set. When none does, the additional locations
//!   (`$TWILIGHT_ICD_DIR`, `$TWILIGHT_CTS_DIR/icd`, `~/twilight-cts/icd`: the layout of nvenv.sh) are probed and the NVIDIA
//!   ICD files found there become `VK_DRIVER_FILES` (exclusive, like nvenv.sh).
//! * `__EGL_VENDOR_LIBRARY_FILENAMES` unset and an NVIDIA ICD chosen from an additional location: the NVIDIA driver
//!   bootstraps through the *system's* glvnd libEGL (this library answers EGL calls made inside the engine through
//!   `realEGL`, tools/native/src/bridge_rust.cpp), which must know the NVIDIA EGL vendor file (`egl/10_nvidia.json` next
//!   to the ICD directory). It is set for the duration of the bring-up and removed afterwards ([`GpuEnv::finish`]), so
//!   child processes and the program's own EGL discovery are unaffected.
//! * The NVIDIA libraries have no RUNPATH: their dependencies (`libnvidia-glsi.so.*`, ...) are found through
//!   `LD_LIBRARY_PATH` in nvenv.sh, which cannot be changed after process start. The library `dlopen`s the ICD (and the
//!   EGL vendor library) itself and, when a dependency is missing, loads it from the same directory first (by the
//!   name the dynamic linker reports), recursively; loaded objects match their later `NEEDED` entries by soname.
//!
//! When the program is itself selected as a glvnd EGL vendor (`__EGL_VENDOR_LIBRARY_FILENAMES` set), that variable is
//! left alone: the NVIDIA vendor file must be part of the user's list (see tools/native/README.md).

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

#[link(name = "dl")]
extern "C" {
    fn dlopen(file: *const c_char, flags: c_int) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_LAZY: c_int = 1;

fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from)
}

/// Standard Vulkan ICD directories (what the loader searches on Linux), in its order.
fn standard_icd_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(h) = home() {
        v.push(h.join(".local/share/vulkan/icd.d"));
    }
    if let Some(x) = std::env::var_os("XDG_DATA_HOME").filter(|x| !x.is_empty()) {
        v.push(PathBuf::from(x).join("vulkan/icd.d"));
    }
    v.push("/etc/vulkan/icd.d".into());
    let dirs = std::env::var("XDG_DATA_DIRS").unwrap_or_default();
    for d in dirs.split(':').filter(|d| !d.is_empty()) {
        v.push(Path::new(d).join("vulkan/icd.d"));
    }
    v.push("/usr/local/share/vulkan/icd.d".into());
    v.push("/usr/share/vulkan/icd.d".into());
    v
}

/// Additional ICD directories (the layout of the build server's nvenv.sh).
fn extra_icd_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os("TWILIGHT_ICD_DIR").filter(|x| !x.is_empty()) {
        v.push(PathBuf::from(d));
    }
    if let Some(d) = std::env::var_os("TWILIGHT_CTS_DIR").filter(|x| !x.is_empty()) {
        v.push(PathBuf::from(d).join("icd"));
    }
    if let Some(h) = home() {
        v.push(h.join("twilight-cts/icd"));
    }
    v
}

/// The NVIDIA ICD files (`*.json` whose name mentions nvidia) of a directory.
fn nvidia_icds(dir: &Path) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().to_ascii_lowercase();
            if n.ends_with(".json") && n.contains("nvidia") {
                v.push(e.path());
            }
        }
    }
    v.sort();
    v
}

/// The `library_path` string of an ICD / vendor JSON file (a plain scan: the files are tiny and flat), made absolute
/// against the file's directory when relative and a path (a bare soname is left for the loader).
fn library_path(json: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(json).ok()?;
    let at = text.find("\"library_path\"")?;
    let rest = &text[at + "\"library_path\"".len()..];
    let rest = rest[rest.find(':')? + 1..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let p = &rest[..rest.find('"')?];
    if p.is_empty() {
        return None;
    }
    let p = PathBuf::from(p);
    if p.is_absolute() || !p.to_string_lossy().contains('/') {
        Some(p)
    } else {
        Some(json.parent()?.join(p))
    }
}

/// `dlopen`s `path`; on a missing dependency reported by the dynamic linker that exists in `dir`, loads that first
/// (recursively, bounded) and retries. Loaded objects stay loaded. True when `path` is loaded.
fn load_with_deps(path: &Path, dir: &Path, depth: u32) -> bool {
    let Ok(c) = CString::new(path.to_string_lossy().as_bytes()) else { return false };
    for _ in 0..16 {
        // SAFETY: c is a NUL-terminated path; the handle is intentionally kept (never dlclosed).
        let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
        if !h.is_null() {
            return true;
        }
        if depth == 0 {
            return false;
        }
        // SAFETY: dlerror returns null or a NUL-terminated message valid until the next dl* call; copied at once.
        let msg = unsafe {
            let e = dlerror();
            if e.is_null() {
                return false;
            }
            CStr::from_ptr(e).to_string_lossy().into_owned()
        };
        // "<path>: libfoo.so.1: cannot open shared object file: No such file or directory" (glibc).
        let Some(end) = msg.find(": cannot open shared object file") else { return false };
        let before = &msg[..end];
        let name = before.rsplit(": ").next().unwrap_or(before).trim();
        if name.is_empty() || name.contains('/') {
            return false;
        }
        let dep = dir.join(name);
        if !dep.exists() || !load_with_deps(&dep, dir, depth - 1) {
            return false;
        }
    }
    false
}

/// A driver directory outside the system library paths (a `dpkg -x` copy of a driver): its libraries are loaded by
/// name at run time too (`libnvidia-eglcore.so.*`, `libnvidia-glvkspirv.so.*`, ... through `dlopen` without a
/// path), which only `LD_LIBRARY_PATH` at process start would resolve. Loading them first (local, lazy) makes the
/// later `dlopen`s by name find them by soname. Only the NVIDIA libraries needed for Vulkan / EGL are loaded.
fn preload_driver_dir(dir: &Path) {
    let s = dir.to_string_lossy();
    if ["/usr/lib", "/lib", "/usr/lib64", "/lib64", "/usr/local/lib"].iter().any(|p| s.starts_with(p) && !s.contains("/home")) {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut names: Vec<String> = rd
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| vulkan_egl_dependency(n))
        .collect();
    names.sort();
    for n in names {
        load_with_deps(&dir.join(n), dir, 4);
    }
}

// Only libraries dynamically opened by the Vulkan/EGL driver need this fallback.
// Loading every NVIDIA library also pulls in CUDA, ray tracing and Vulkan SC,
// permanently consuming address space even when none of those APIs is used.
fn vulkan_egl_dependency(name: &str) -> bool {
    ["eglcore", "glcore", "glsi", "glvkspirv", "gpucomp", "allocator", "tls"]
        .iter()
        .any(|component| name.starts_with(&format!("libnvidia-{component}.so.")))
}

/// Environment changes of one bring-up, undone by [`GpuEnv::finish`].
pub struct GpuEnv {
    set_egl_vendor: bool,
}

impl GpuEnv {
    /// Prepares the environment for Dawn's instance creation (see the module documentation).
    pub fn prepare() -> GpuEnv {
        let mut g = GpuEnv { set_egl_vendor: false };
        if std::env::var("TWILIGHT_NO_GPU_ENV").is_ok_and(|v| !v.is_empty() && v != "0") {
            return g;
        }
        let user_icd = ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"].iter().find_map(|n| std::env::var(n).ok().filter(|v| !v.is_empty()));
        let mut icds: Vec<PathBuf> = Vec::new();
        let mut from_extra: Option<PathBuf> = None;
        if let Some(list) = user_icd {
            icds.extend(list.split(':').filter(|s| !s.is_empty()).map(PathBuf::from));
        } else if !standard_icd_dirs().iter().any(|d| !nvidia_icds(d).is_empty()) {
            for d in extra_icd_dirs() {
                let found = nvidia_icds(&d);
                if !found.is_empty() {
                    let list: Vec<String> = found.iter().map(|p| p.to_string_lossy().into_owned()).collect();
                    std::env::set_var("VK_DRIVER_FILES", list.join(":"));
                    icds = found;
                    from_extra = Some(d);
                    break;
                }
            }
        }
        // The ICD libraries need their dependencies (no RUNPATH, LD_LIBRARY_PATH cannot be changed any more).
        for icd in &icds {
            // An ICD file may also be a directory entry of the user's list: files only.
            if let Some(lib) = library_path(icd) {
                if lib.is_absolute() {
                    if let Some(d) = lib.parent() {
                        load_with_deps(&lib, d, 8);
                        preload_driver_dir(d);
                    }
                }
            }
        }
        // The EGL vendor file of the NVIDIA driver (see the module documentation).
        if from_extra.is_some() && !env_set("__EGL_VENDOR_LIBRARY_FILENAMES") {
            let mut cands: Vec<PathBuf> = Vec::new();
            if let Some(d) = std::env::var_os("TWILIGHT_EGL_VENDOR_DIR").filter(|x| !x.is_empty()) {
                cands.push(PathBuf::from(d).join("10_nvidia.json"));
            }
            if let Some(d) = &from_extra {
                if let Some(p) = d.parent() {
                    cands.push(p.join("egl/10_nvidia.json"));
                }
            }
            if let Some(json) = cands.into_iter().find(|p| p.is_file()) {
                if let Some(lib) = library_path(&json) {
                    if let (true, Some(d)) = (lib.is_absolute(), lib.parent()) {
                        load_with_deps(&lib, d, 8);
                        preload_driver_dir(d);
                    }
                }
                std::env::set_var("__EGL_VENDOR_LIBRARY_FILENAMES", &json);
                g.set_egl_vendor = true;
            }
        }
        g
    }

    /// Undoes the temporary changes (the EGL vendor selection); the Vulkan driver choice stays.
    pub fn finish(self) {
        if self.set_egl_vendor {
            std::env::remove_var("__EGL_VENDOR_LIBRARY_FILENAMES");
        }
    }
}

/// The layer of `crates/vk-inline-guard` (its manifest name).
pub const INLINE_GUARD_LAYER: &str = "VK_LAYER_TWILIGHT_inline_guard";
/// The shared object of the layer, looked up in a given directory.
pub const INLINE_GUARD_LIBRARY: &str = "libtwilight_vklayer.so";

/// A loaded inline guard: the manifest directory and the variables to restore ([`InlineGuard::finish`]).
pub struct InlineGuard {
    dir: PathBuf,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

/// Makes the Vulkan loader put the inline guard layer (`libtwilight_vklayer.so` in `dir`, see
/// `crates/vk-inline-guard`) into the instance Dawn creates next: writes a manifest for it into a private temporary
/// directory and adds it to `VK_ADD_LAYER_PATH` / `VK_INSTANCE_LAYERS`. `None` (nothing changed) when the layer is
/// absent or `TWILIGHT_NO_INLINE_GUARD` is set. Call [`InlineGuard::finish`] once the instance exists.
pub fn enable_inline_guard(dir: &Path) -> Option<InlineGuard> {
    if std::env::var("TWILIGHT_NO_INLINE_GUARD").is_ok_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    let lib = dir.join(INLINE_GUARD_LIBRARY);
    let lib = std::fs::canonicalize(&lib).ok().filter(|p| p.is_file())?;
    let tmp = std::env::temp_dir().join(format!("twilight-layer-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).ok()?;
    let lib_json = lib.to_string_lossy().replace('\\', "\\\\").replace('"', "\\\"");
    let manifest = format!(
        "{{\"file_format_version\":\"1.1.2\",\"layer\":{{\"name\":\"{INLINE_GUARD_LAYER}\",\"type\":\"GLOBAL\",\
         \"library_path\":\"{lib_json}\",\"api_version\":\"1.3.0\",\"implementation_version\":\"1\",\
         \"description\":\"Twilight: DontInline for explosive call graphs\"}}}}\n"
    );
    if std::fs::write(tmp.join("inline_guard.json"), manifest).is_err() {
        let _ = std::fs::remove_dir_all(&tmp);
        return None;
    }
    let mut g = InlineGuard { dir: tmp.clone(), saved: Vec::new() };
    for (name, add) in [("VK_ADD_LAYER_PATH", tmp.to_string_lossy().into_owned()), ("VK_INSTANCE_LAYERS", INLINE_GUARD_LAYER.to_string())] {
        let old = std::env::var_os(name);
        let value = match old.as_ref().map(|v| v.to_string_lossy().into_owned()).filter(|v| !v.is_empty()) {
            Some(v) => format!("{add}:{v}"),
            None => add,
        };
        std::env::set_var(name, value);
        g.saved.push((name, old));
    }
    Some(g)
}

impl InlineGuard {
    /// Restores the variables and removes the manifest (the instance keeps the loaded layer).
    pub fn finish(self) {
        for (name, old) in self.saved {
            match old {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preload_only_vulkan_egl_dependencies() {
        for component in ["eglcore", "glcore", "glsi", "glvkspirv", "gpucomp", "allocator", "tls"] {
            assert!(vulkan_egl_dependency(&format!("libnvidia-{component}.so.610.57.04")));
        }
        for component in ["rtcore", "vksc-core", "ngx", "api", "present", "egl-wayland"] {
            assert!(!vulkan_egl_dependency(&format!("libnvidia-{component}.so.610.57.04")));
        }
        assert!(!vulkan_egl_dependency("libcuda.so.1"));
    }

    #[test]
    fn library_path_scan() {
        let dir = std::env::temp_dir().join(format!("gpu_env_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("x_icd.json");
        std::fs::write(&f, "{\"ICD\": {\"library_path\" : \"libGLX_nvidia.so.0\", \"api_version\": \"1.4\"}}").unwrap();
        assert_eq!(library_path(&f), Some(PathBuf::from("libGLX_nvidia.so.0")));
        std::fs::write(&f, "{\"ICD\":{\"library_path\":\"./lib/a.so\"}}").unwrap();
        assert_eq!(library_path(&f), Some(dir.join("./lib/a.so")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
