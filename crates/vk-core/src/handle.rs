//! Vulkan handles. Dispatchable handles point to a heap object that starts with the loader's dispatch slot;
//! non-dispatchable handles are `u64`s holding `Arc::into_raw` of the object.

use std::ffi::c_void;

/// The value an ICD puts in the dispatch slot of every dispatchable object it creates; the loader replaces it with
/// its own dispatch table pointer (`vk_icdNegotiateLoaderICDInterfaceVersion` documentation).
pub const ICD_LOADER_MAGIC: usize = 0x01CD_C0DE;

/// A dispatchable object: the loader's slot, then the engine's data.
#[repr(C)]
pub struct Dispatchable<T> {
    loader_data: usize,
    pub inner: T,
}

impl<T> Dispatchable<T> {
    /// Allocates the object and returns the handle value.
    pub fn alloc(inner: T) -> *mut c_void {
        Box::into_raw(Box::new(Dispatchable { loader_data: ICD_LOADER_MAGIC, inner })) as *mut c_void
    }

    /// The data of the object behind a handle.
    ///
    /// # Safety
    /// `p` must be a live handle returned by [`Dispatchable::alloc`] for the same `T`.
    pub unsafe fn get<'a>(p: *mut c_void) -> &'a T {
        // SAFETY: per the contract above.
        unsafe { &(*(p as *const Dispatchable<T>)).inner }
    }

    /// Frees the object behind a handle.
    ///
    /// # Safety
    /// `p` must be a live handle returned by [`Dispatchable::alloc`] for the same `T`, not used afterwards.
    pub unsafe fn free(p: *mut c_void) {
        if !p.is_null() {
            // SAFETY: per the contract above.
            drop(unsafe { Box::from_raw(p as *mut Dispatchable<T>) });
        }
    }

    /// Drops the data of the object behind a handle but keeps its memory, loader slot included, for a while
    /// ([`RETIRED_KEPT`] retirements).
    ///
    /// The loader looks a device up by reading the dispatch slot of every device on its list (under a lock that
    /// `vkDestroyDevice` does not take), and takes a device off the list only after the driver destroyed it: a thread
    /// creating a device can read the slot of one another thread is destroying. Freed at once, the slot of a small
    /// object holds the allocator's mangled free-list link, which the loader then follows
    /// (`dEQP-VK.api.object_management.multithreaded_per_thread_resources.device` crashed in it).
    ///
    /// # Safety
    /// As for [`Dispatchable::free`].
    pub unsafe fn retire(p: *mut c_void) {
        if p.is_null() {
            return;
        }
        // SAFETY: per the contract above; the memory is freed below with the layout it was allocated with.
        unsafe { std::ptr::drop_in_place(&mut (*(p as *mut Dispatchable<T>)).inner) };
        let layout = std::alloc::Layout::new::<Dispatchable<T>>();
        let mut kept = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        kept.push_back((p as usize, layout));
        while kept.len() > RETIRED_KEPT {
            let (q, layout) = kept.pop_front().unwrap();
            // SAFETY: allocated by `Box::new` with this layout, its data dropped in `retire`.
            unsafe { std::alloc::dealloc(q as *mut u8, layout) };
        }
    }
}

/// How many retired dispatchable objects keep their memory.
pub const RETIRED_KEPT: usize = 256;

/// The memory of retired dispatchable objects, oldest first.
static RETIRED: std::sync::Mutex<std::collections::VecDeque<(usize, std::alloc::Layout)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Implements the conversions between an `Arc<$ty>` and the non-dispatchable handle type `$vk`.
macro_rules! np_handle {
    ($ty:ty, $vk:ident) => {
        impl $ty {
            /// The handle owning this reference.
            pub fn into_vk(self: std::sync::Arc<Self>) -> $vk {
                $vk(std::sync::Arc::into_raw(self) as usize as u64)
            }

            /// The object behind a (non-null, live) handle.
            ///
            /// # Safety
            /// `h` must come from `into_vk` and not have been destroyed.
            #[allow(clippy::missing_safety_doc)]
            pub unsafe fn from_vk<'a>(h: $vk) -> &'a $ty {
                // SAFETY: per the contract above.
                unsafe { &*(h.0 as usize as *const $ty) }
            }

            /// A new reference to the object behind a handle.
            ///
            /// # Safety
            /// As for `from_vk`.
            #[allow(clippy::missing_safety_doc)]
            pub unsafe fn arc_from_vk(h: $vk) -> std::sync::Arc<$ty> {
                let p = h.0 as usize as *const $ty;
                // SAFETY: per the contract above.
                unsafe {
                    std::sync::Arc::increment_strong_count(p);
                    std::sync::Arc::from_raw(p)
                }
            }

            /// Drops the handle's reference (a null handle is ignored).
            ///
            /// # Safety
            /// As for `from_vk`; the handle must not be used afterwards.
            #[allow(clippy::missing_safety_doc)]
            pub unsafe fn destroy_vk(h: $vk) {
                if h.0 != 0 {
                    // SAFETY: per the contract above.
                    drop(unsafe { std::sync::Arc::from_raw(h.0 as usize as *const $ty) });
                }
            }
        }
    };
}
pub(crate) use np_handle;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retired_object_drops_its_data_and_keeps_its_loader_slot() {
        let data = std::sync::Arc::new(5u32);
        let p = Dispatchable::<std::sync::Arc<u32>>::alloc(data.clone());
        // The loader puts its dispatch pointer in the slot.
        // SAFETY: a live handle, its first word the loader slot.
        unsafe { *(p as *mut usize) = 0x1234_5678 };
        // SAFETY: a live handle, not used afterwards but to read the slot while it is kept.
        unsafe { Dispatchable::<std::sync::Arc<u32>>::retire(p) };
        assert_eq!(std::sync::Arc::strong_count(&data), 1);
        // SAFETY: fewer than RETIRED_KEPT objects retired since, so the memory is still kept.
        assert_eq!(unsafe { *(p as *const usize) }, 0x1234_5678);
    }
}
