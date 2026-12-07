//! Host memory of the application's allocator (`VkAllocationCallbacks`). An object made with an allocator takes one block of
//! it for its record (its handle and the scope it lives in), kept until the object is destroyed; the state of the object lives
//! in the emulator's own heap, so the reallocation and internal allocation callbacks are never called. A creation whose block
//! the allocator refuses fails with `VK_ERROR_OUT_OF_HOST_MEMORY` before it makes anything.
//!
//! The exported entry points of the commands that make and destroy objects call [`made`] and [`released`] (`vk-types/gen.mjs`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use vk_types::*;

/// The bytes of a record: the handle, then the scope.
const RECORD_SIZE: usize = 16;
const RECORD_ALIGN: usize = 16;

/// A block of the application's allocator, and the callbacks that gave it (they free it).
struct Block {
    callbacks: VkAllocationCallbacks,
    ptr: *mut c_void,
}

// SAFETY: the block is only handed back to the callbacks that made it; the application's allocator must be callable from any
// thread (the specification requires it).
unsafe impl Send for Block {}

impl Block {
    /// A record of `scope` from `callbacks`, or `None` when the allocator has none to give.
    ///
    /// # Safety
    /// `callbacks` must be a valid allocator whose `pfnAllocation` is set.
    unsafe fn new(callbacks: &VkAllocationCallbacks, scope: VkSystemAllocationScope) -> Option<Block> {
        let allocate = callbacks.pfnAllocation?;
        // SAFETY: per the contract above.
        let ptr = unsafe { allocate(callbacks.pUserData, RECORD_SIZE, RECORD_ALIGN, scope) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: the block holds `RECORD_SIZE` bytes at `RECORD_ALIGN`.
        unsafe { (ptr as *mut u64).add(1).write(scope as u64) };
        Some(Block { callbacks: *callbacks, ptr })
    }

    fn record(&self, handle: u64) {
        // SAFETY: the block holds `RECORD_SIZE` bytes at `RECORD_ALIGN`.
        unsafe { (self.ptr as *mut u64).write(handle) };
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Some(free) = self.callbacks.pfnFree {
            // SAFETY: the block came from the allocation callback of the same callbacks.
            unsafe { free(self.callbacks.pUserData, self.ptr) };
        }
    }
}

/// The records of the live objects, by handle.
static LIVE: Mutex<Option<HashMap<u64, Block>>> = Mutex::new(None);

/// How many records there are: an application that gave no allocator never takes the lock.
static RECORDS: AtomicUsize = AtomicUsize::new(0);

/// The value of a handle: a dispatchable one is a pointer, a non-dispatchable one 64 bits.
fn bits<H: Copy>(handle: &H) -> u64 {
    // SAFETY: a handle is plain data of the size it is read as.
    unsafe {
        match size_of::<H>() {
            8 => std::ptr::read_unaligned(handle as *const H as *const u64),
            4 => std::ptr::read_unaligned(handle as *const H as *const u32) as u64,
            _ => 0,
        }
    }
}

/// Makes `count` objects with `call`, which writes their handles to `out`: each takes a block of `scope` from `allocator` first
/// (none when the application gave none), and keeps it while its handle lives. The handles `call` leaves null (a pipeline of a
/// batch that failed) have none.
///
/// # Safety
/// `allocator` is null or valid, `out` has room for `count` handles, and `call` makes the objects the entry point is for.
pub unsafe fn made<H: Copy>(
    allocator: *const VkAllocationCallbacks,
    scope: VkSystemAllocationScope,
    out: *mut H,
    count: usize,
    call: impl FnOnce() -> VkResult,
) -> VkResult {
    // SAFETY: per the contract above.
    let Some(callbacks) = (unsafe { allocator.as_ref() }).filter(|a| a.pfnAllocation.is_some()) else {
        return call();
    };
    if out.is_null() || count == 0 {
        return call();
    }
    // (A handle is written when its object is made: the ones left null are the objects that were not, also when a block is refused:
    // an application destroys the handles of a batch that failed.)
    // SAFETY: `out` has room for `count` handles.
    unsafe { std::ptr::write_bytes(out, 0, count) };
    let mut blocks = Vec::with_capacity(count);
    for _ in 0..count {
        // SAFETY: `pfnAllocation` is set.
        match unsafe { Block::new(callbacks, scope) } {
            Some(b) => blocks.push(b),
            None => return VK_ERROR_OUT_OF_HOST_MEMORY,
        }
    }
    let result = call();
    let mut unused = Vec::new();
    {
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let live = live.get_or_insert_with(HashMap::new);
        for (i, block) in blocks.into_iter().enumerate() {
            // SAFETY: `out` has room for `count` handles.
            let handle = bits(unsafe { &*out.add(i) });
            if handle == 0 {
                unused.push(block);
            } else {
                block.record(handle);
                match live.insert(handle, block) {
                    Some(old) => unused.push(old),
                    None => {
                        RECORDS.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    drop(unused);
    result
}

/// Gives back the block of the object `handle` is of (none when it was made without an allocator), as its destruction begins.
pub fn released<H: Copy>(handle: H) {
    if RECORDS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let block = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|live| live.remove(&bits(&handle)));
    if block.is_some() {
        RECORDS.fetch_sub(1, Ordering::Relaxed);
    }
    drop(block);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An allocator that counts its live blocks and refuses the allocation numbered `fail` (when it is set).
    struct Counting {
        live: AtomicUsize,
        calls: AtomicUsize,
        fail: usize,
    }

    unsafe extern "system" fn allocate(user: *mut c_void, size: usize, alignment: usize, _scope: VkSystemAllocationScope) -> *mut c_void {
        // SAFETY: the tests pass a `Counting`.
        let a = unsafe { &*(user as *const Counting) };
        if a.calls.fetch_add(1, Ordering::SeqCst) == a.fail {
            return std::ptr::null_mut();
        }
        a.live.fetch_add(1, Ordering::SeqCst);
        // SAFETY: a power of two alignment and a size.
        unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(size, alignment).unwrap()) as *mut c_void }
    }

    unsafe extern "system" fn free(user: *mut c_void, memory: *mut c_void) {
        // SAFETY: the tests pass a `Counting`, and the block came from `allocate` with the layout of a record.
        unsafe {
            (&*(user as *const Counting)).live.fetch_sub(1, Ordering::SeqCst);
            std::alloc::dealloc(memory as *mut u8, std::alloc::Layout::from_size_align(RECORD_SIZE, RECORD_ALIGN).unwrap());
        }
    }

    fn callbacks(a: &Counting) -> VkAllocationCallbacks {
        VkAllocationCallbacks {
            pUserData: a as *const Counting as *mut c_void,
            pfnAllocation: Some(allocate),
            pfnReallocation: None,
            pfnFree: Some(free),
            pfnInternalAllocation: None,
            pfnInternalFree: None,
        }
    }

    fn counting(fail: usize) -> Counting {
        Counting { live: AtomicUsize::new(0), calls: AtomicUsize::new(0), fail }
    }

    #[test]
    fn an_object_keeps_a_block_until_it_is_destroyed() {
        let a = counting(usize::MAX);
        let cb = callbacks(&a);
        let mut handle = 0u64;
        let out = &mut handle as *mut u64;
        // `call` makes nothing here: no handle, so the block goes back at once.
        let r = unsafe { made(&cb, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, out, 1, || VK_SUCCESS) };
        assert_eq!(r, VK_SUCCESS);
        assert_eq!(a.live.load(Ordering::SeqCst), 0);
        // The handles of the tests are values of their own (the tests run together).
        let r = unsafe {
            made(&cb, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, out, 1, || {
                *out = 0x1000_0001;
                VK_SUCCESS
            })
        };
        assert_eq!(r, VK_SUCCESS);
        assert_eq!(a.live.load(Ordering::SeqCst), 1);
        released(0x1000_0001u64);
        assert_eq!(a.live.load(Ordering::SeqCst), 0);
        // Destroying an object that has no block (made without an allocator) is nothing.
        released(0x1000_0002u64);
    }

    #[test]
    fn an_allocator_that_refuses_fails_the_creation_before_it_makes_anything() {
        let a = counting(0);
        let cb = callbacks(&a);
        let mut handle = 0u64;
        let mut made_something = false;
        let r = unsafe {
            made(&cb, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, &mut handle as *mut u64, 1, || {
                made_something = true;
                VK_SUCCESS
            })
        };
        assert_eq!(r, VK_ERROR_OUT_OF_HOST_MEMORY);
        assert!(!made_something);
        assert_eq!(a.live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_batch_gives_back_the_blocks_of_the_objects_it_did_not_make() {
        // The fourth block is refused: the three before it go back and nothing is made.
        let a = counting(3);
        let cb = callbacks(&a);
        let mut handles = [7u64; 4];
        let r = unsafe { made(&cb, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, handles.as_mut_ptr(), 4, || VK_SUCCESS) };
        assert_eq!(r, VK_ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(a.live.load(Ordering::SeqCst), 0);
        // The handles of the batch are null: an application destroys the ones it finds.
        assert_eq!(handles, [0; 4]);
        // Two of three made: the third's block goes back at once.
        let a = counting(usize::MAX);
        let cb = callbacks(&a);
        let mut handles = [0u64; 3];
        let out = handles.as_mut_ptr();
        let r = unsafe {
            made(&cb, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, out, 3, || {
                *out = 0x2000_0001;
                *out.add(1) = 0x2000_0002;
                VK_PIPELINE_COMPILE_REQUIRED
            })
        };
        assert_eq!(r, VK_PIPELINE_COMPILE_REQUIRED);
        assert_eq!(a.live.load(Ordering::SeqCst), 2);
        released(0x2000_0001u64);
        released(0x2000_0002u64);
        assert_eq!(a.live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn no_allocator_means_no_blocks() {
        let mut handle = 0u64;
        let out = &mut handle as *mut u64;
        let r = unsafe {
            made(std::ptr::null(), VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, out, 1, || {
                *out = 0x3000_0001;
                VK_SUCCESS
            })
        };
        assert_eq!((r, handle), (VK_SUCCESS, 0x3000_0001));
        released(0x3000_0001u64);
    }
}
