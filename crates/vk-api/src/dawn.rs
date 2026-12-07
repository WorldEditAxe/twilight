//! The desktop driver's adapter: Dawn in a GPU process of its own (`twilight-gpu` of gpu-remote), shared by every
//! instance (a new one once its device is lost, see `vk_core::adapter::shared`).
//!
//! Dawn's Vulkan backend opens a Vulkan instance through the loader that called this driver, and the loader holds a
//! lock for the whole of its calls into a driver: Dawn inside the program would wait for the program, which waits for
//! Dawn. In its own process it has a loader of its own, and the driver's libraries stay out of the program.

use std::path::PathBuf;
use std::sync::Arc;

use gpu::SharedAdapter;
use gpu_remote::{RemoteAdapter, SERVER_EXE};

/// Names another GPU process executable (default: `twilight-gpu` beside this library).
const SERVER_VARIABLE: &str = "TWILIGHT_VK_GPU_SERVER";
/// The drivers (`VK_DRIVER_FILES` syntax) the GPU process uses; default: the system's.
const HOST_DRIVERS_VARIABLE: &str = "TWILIGHT_VK_HOST_DRIVERS";
/// The Dawn toggles the GPU process enables (comma separated), and the one that lets modules skip the uniformity analysis.
const TOGGLES_VARIABLE: &str = "TWILIGHT_DAWN_TOGGLES";
const UNIFORMITY_TOGGLE: &str = "allow_unsafe_apis";
/// `1`: the GPU process runs without that toggle and the shaders keep to the analysis, as in a browser (to test that path here).
const STRICT_WGSL_VARIABLE: &str = "TWILIGHT_VK_STRICT_WGSL";
/// The loader's variables that select drivers. The program points them at this driver, which the GPU process must
/// not load again (it would start a GPU process of its own, and so on).
const DRIVER_VARIABLES: [&str; 3] = ["VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES"];

pub(crate) fn install() {
    vk_core::adapter::set_adapter_provider(vk_core::adapter::shared(open));
    // (The framebuffer's presenter, installed next when it is wanted, takes the display surfaces.)
    vk_core::wsi::set_presenter(Some(Arc::new(NoWindows)));
}

/// The desktop driver shows the frames of no window: a present reads nothing back (the readback is a round trip to the GPU for
/// every frame, which a program that renders ahead of the GPU waits for).
struct NoWindows;

impl vk_core::wsi::Presenter for NoWindows {
    fn wants(&self, _: &vk_core::wsi::SurfaceKind) -> bool {
        false
    }

    fn present(&self, _: &vk_core::wsi::Surface, _: &vk_core::wsi::Frame) {}
}

fn open() -> Option<SharedAdapter> {
    let Some(exe) = server_exe() else {
        eprintln!("twilight vulkan: no {SERVER_EXE} beside the library (set {SERVER_VARIABLE})");
        return None;
    };
    let mut env: Vec<(String, Option<String>)> = DRIVER_VARIABLES.iter().map(|k| (k.to_string(), None)).collect();
    if let Some(host) = std::env::var_os(HOST_DRIVERS_VARIABLE) {
        env.push(("VK_DRIVER_FILES".into(), Some(host.to_string_lossy().into_owned())));
    }
    // Vulkan shaders put barriers in control flow that is uniform only by the program's logic: WebGPU's uniformity analysis
    // rejects them unless the device allows its (unsafe) option to skip the analysis.
    let strict = std::env::var_os(STRICT_WGSL_VARIABLE).is_some_and(|v| v == "1");
    vk_core::adapter::set_uniformity_opt_out(!strict);
    let toggles = match std::env::var(TOGGLES_VARIABLE) {
        Ok(t) if !t.is_empty() && !strict => format!("{t},{UNIFORMITY_TOGGLE}"),
        Ok(t) if !t.is_empty() => t,
        _ if strict => String::new(),
        _ => UNIFORMITY_TOGGLE.to_string(),
    };
    env.push((TOGGLES_VARIABLE.into(), Some(toggles)));
    match RemoteAdapter::spawn(&exe, &env) {
        Ok(a) => Some(Arc::new(a) as SharedAdapter),
        Err(e) => {
            eprintln!("twilight vulkan: no WebGPU adapter: {e}");
            None
        }
    }
}

fn server_exe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(SERVER_VARIABLE).filter(|p| !p.is_empty()) {
        return Some(p.into());
    }
    let exe = crate::dl::library_path()?.parent()?.join(SERVER_EXE);
    exe.is_file().then_some(exe)
}
