//! Where the engine gets its `gpu::GraphicsAdapter`. The platform layer (Dawn on the desktop, the WebGPU imports in
//! the browser guest) registers a provider; tests install an adapter for the current thread.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use gpu::SharedAdapter;

/// Whether the shaders may skip WGSL's uniformity analysis (the platform's WebGPU takes `enable chromium_disable_uniformity_analysis`):
/// see `vk_shader::set_uniformity_opt_out`. A browser's WebGPU does not.
pub use vk_shader::set_uniformity_opt_out;

type Provider = Arc<dyn Fn() -> Option<SharedAdapter> + Send + Sync>;

static PROVIDER: Mutex<Option<Provider>> = Mutex::new(None);

thread_local! {
    static THREAD_ADAPTER: RefCell<Option<SharedAdapter>> = const { RefCell::new(None) };
}

/// Registers the function that creates (or returns the shared) adapter when a `VkInstance` is created.
pub fn set_adapter_provider(p: impl Fn() -> Option<SharedAdapter> + Send + Sync + 'static) {
    *PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(p));
}

/// A provider that shares one adapter, made by `open` when first asked for, among everything that asks; once that adapter's WebGPU
/// device is lost, the next to ask gets a new one (the logical devices of the lost one stay lost, see
/// `PhysicalDevice::device_adapter`). That `open` found no adapter is kept.
pub fn shared(open: fn() -> Option<SharedAdapter>) -> impl Fn() -> Option<SharedAdapter> + Send + Sync + 'static {
    let cell: Mutex<Option<Option<SharedAdapter>>> = Mutex::new(None);
    move || {
        let mut c = cell.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(&*c, Some(Some(a)) if a.device_lost().is_some()) {
            *c = None;
        }
        c.get_or_insert_with(open).clone()
    }
}

/// Makes instances created on this thread use `adapter` (tests); `None` removes the override.
pub fn set_thread_adapter(adapter: Option<SharedAdapter>) {
    THREAD_ADAPTER.with(|a| *a.borrow_mut() = adapter);
}

/// The adapter for a new instance: the thread override, else the registered provider's.
pub fn acquire() -> Option<SharedAdapter> {
    if let Some(a) = THREAD_ADAPTER.with(|a| a.borrow().clone()) {
        return Some(a);
    }
    // The lock is not held while the provider runs: creating an adapter may re-enter the driver (through the loader).
    let provider = PROVIDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    provider.and_then(|p| p())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu::testing::NullAdapter;

    static OPENED: Mutex<Vec<Arc<NullAdapter>>> = Mutex::new(Vec::new());

    fn open() -> Option<SharedAdapter> {
        let a = Arc::new(NullAdapter::default());
        OPENED.lock().unwrap().push(a.clone());
        Some(a)
    }

    #[test]
    fn the_shared_adapter_is_opened_once_and_again_after_its_device_is_lost() {
        let provider = shared(open);
        let first = provider().unwrap();
        assert!(Arc::ptr_eq(&first, &provider().unwrap()));
        assert_eq!(OPENED.lock().unwrap().len(), 1);
        OPENED.lock().unwrap()[0].lose();
        let second = provider().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(second.device_lost().is_none());
        assert!(Arc::ptr_eq(&second, &provider().unwrap()));
        assert_eq!(OPENED.lock().unwrap().len(), 2);
    }
}
