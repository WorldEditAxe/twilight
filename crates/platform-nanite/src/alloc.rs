//! The module's heap: dlmalloc over mappings of the guest's address space (`nanite_twl.map`, an anonymous mapping nanite makes
//! as the guest's `mmap` would, named `[twilight]` in /proc/PID/maps). So every block is a guest address too, and a pointer this
//! module hands the guest (a string, a mapped buffer) needs no copy. The memory grows by mappings of at least 4 MiB and never
//! goes back (as Rust's own allocator on wasm). One thread: the process's (nanite runs its threads on one wasm stack).

#[cfg(target_arch = "wasm32")]
mod imp {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;

    /// The guest mappings dlmalloc takes its memory from.
    struct GuestPages;

    const CHUNK: usize = 4 << 20;

    // SAFETY: a mapping is fresh zeroed memory of the size asked, aligned to a page, owned by this allocator from then on.
    unsafe impl dlmalloc::Allocator for GuestPages {
        fn alloc(&self, size: usize) -> (*mut u8, usize, u32) {
            let size = size.max(CHUNK).next_multiple_of(65536);
            let p = crate::host::map(size);
            if p.is_null() { (core::ptr::null_mut(), 0, 0) } else { (p, size, 0) }
        }
        fn remap(&self, _ptr: *mut u8, _old: usize, _new: usize, _can_move: bool) -> *mut u8 { core::ptr::null_mut() }
        fn free_part(&self, _ptr: *mut u8, _old: usize, _new: usize) -> bool { false }
        fn free(&self, _ptr: *mut u8, _size: usize) -> bool { false }
        fn can_release_part(&self, _flags: u32) -> bool { false }
        fn allocates_zeros(&self) -> bool { true }
        fn page_size(&self) -> usize { 65536 }
    }

    struct Heap(UnsafeCell<dlmalloc::Dlmalloc<GuestPages>>);
    // SAFETY: the module runs on one thread (see the module's documentation).
    unsafe impl Sync for Heap {}

    static HEAP: Heap = Heap(UnsafeCell::new(dlmalloc::Dlmalloc::new_with_allocator(GuestPages)));

    struct Global;

    // SAFETY: dlmalloc's contract, on one thread.
    unsafe impl GlobalAlloc for Global {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            // SAFETY: one thread; layout passed through.
            unsafe { (*HEAP.0.get()).malloc(l.size(), l.align()) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            // SAFETY: as above.
            unsafe { (*HEAP.0.get()).calloc(l.size(), l.align()) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            // SAFETY: as above; `p` came from this allocator with `l`.
            unsafe { (*HEAP.0.get()).free(p, l.size(), l.align()) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            // SAFETY: as above.
            unsafe { (*HEAP.0.get()).realloc(p, l.size(), l.align(), n) }
        }
    }

    #[global_allocator]
    static GLOBAL: Global = Global;
}
