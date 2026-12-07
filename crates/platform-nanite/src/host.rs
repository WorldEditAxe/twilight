//! What the visor gives the module (`nanite_twl` imports) and the guest's address space.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "nanite_twl")]
extern "C" {
    /// A fresh anonymous read/write mapping of the guest's (`len` bytes): its host address, or 0.
    #[link_name = "map"]
    fn host_map(len: u32) -> u32;
    /// A system call of the process (the vkernel's numbers, asm-generic), its pointers in this memory. One that would wait
    /// suspends the module (JSPI) until it can be made.
    #[link_name = "syscall"]
    fn host_syscall(nr: u32, a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> i32;
    /// A line on the visor's log (the machine's console in Node, the browser's console).
    #[link_name = "log"]
    fn host_log(ptr: *const u8, len: u32);
    /// The process's environment variable `name`: its length (copied to `out` up to `cap`), or -1.
    #[link_name = "getenv"]
    fn host_getenv(name: *const u8, len: u32, out: *mut u8, cap: u32) -> i32;
    /// nanite's single-memory mode (`nanite_wrap_translate`): this memory is the machine's window, and the guest's address `g` is
    /// at the window address this answers (the rest of its mapping in one run after it), 0 for none (nanite's `nanite_twl_g2h`).
    #[link_name = "g2h"]
    fn host_g2h(g: u64) -> u32;
    /// The other way: the guest's address of an address of this memory, 0 for none (`nanite_twl_h2g`).
    #[link_name = "h2g"]
    fn host_h2g(p: u32) -> u64;
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    pub unsafe fn host_map(_: u32) -> u32 { 0 }
    pub unsafe fn host_syscall(_: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32) -> i32 { -38 }
    pub unsafe fn host_log(p: *const u8, n: u32) {
        // SAFETY: the caller's slice.
        eprintln!("{}", String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p, n as usize) }));
    }
    pub unsafe fn host_getenv(_: *const u8, _: u32, _: *mut u8, _: u32) -> i32 { -1 }
    pub unsafe fn host_g2h(g: u64) -> u32 { g as u32 }
    pub unsafe fn host_h2g(p: u32) -> u64 { u64::from(p) }
}
#[cfg(not(target_arch = "wasm32"))]
use native::*;

thread_local! {
    static BASE: Cell<u32> = const { Cell::new(0) };
    static WORD: Cell<u32> = const { Cell::new(8) };
    static XL: Cell<bool> = const { Cell::new(false) };
    static BINDS: RefCell<HashMap<Vec<u8>, u32>> = RefCell::new(HashMap::new());
}

pub fn set_guest(base: u32, word: u32) {
    BASE.with(|b| b.set(base));
    WORD.with(|w| w.set(word));
}

/// nanite's single-memory mode: guest pointers are translated by nanite (`host_g2h`, `host_h2g`), not by a base.
pub fn set_translate(on: bool) { XL.with(|x| x.set(on)); }
pub fn translated() -> bool { XL.with(Cell::get) }

/// The guest's word in bytes (8 for x86-64, arm64, riscv64; 4 for the 32-bit ones).
pub fn word() -> u32 { WORD.with(Cell::get) }

/// Where the guest's address 0 is in this memory.
pub fn base() -> u32 { BASE.with(Cell::get) }

/// A guest pointer (its low 32 bits: nanite's guests live below 4 GiB of this memory) as a pointer of this module; null stays null.
pub fn g2h<T>(g: u64) -> *mut T {
    if g == 0 { std::ptr::null_mut() } else if translated() {
        // SAFETY: an import taking a number.
        unsafe { host_g2h(g) as usize as *mut T }
    } else { (g as u32).wrapping_add(base()) as usize as *mut T }
}

/// A pointer of this module as the guest's; null stays null.
pub fn h2g<T>(p: *const T) -> u32 {
    if p.is_null() { 0 } else if translated() {
        // SAFETY: as above.
        unsafe { host_h2g(p as usize as u32) as u32 }
    } else { (p as usize as u32).wrapping_sub(base()) }
}

/// The guest word at `p` (a host pointer), zero-extended.
///
/// # Safety
/// `p` is readable for a guest word.
pub unsafe fn read_word(p: *const u8) -> u64 {
    // SAFETY: per the contract.
    unsafe { if word() == 8 { std::ptr::read_unaligned(p as *const u64) } else { u64::from(std::ptr::read_unaligned(p as *const u32)) } }
}

/// Writes a guest word at `p`.
///
/// # Safety
/// `p` is writable for a guest word.
pub unsafe fn write_word(p: *mut u8, v: u64) {
    // SAFETY: per the contract.
    unsafe { if word() == 8 { std::ptr::write_unaligned(p as *mut u64, v) } else { std::ptr::write_unaligned(p as *mut u32, v as u32) } }
}

/// The `i`th guest word of the array at guest address `g`.
///
/// # Safety
/// The array has at least `i + 1` words.
pub unsafe fn guest_word(g: u64, i: usize) -> u64 {
    // SAFETY: per the contract.
    unsafe { read_word(g2h::<u8>(g).add(i * word() as usize)) }
}

pub fn bind(name: &[u8], pc: u32) {
    BINDS.with(|b| b.borrow_mut().insert(name.to_vec(), pc));
}

/// The guest's address of a wrapped function, or 0.
pub fn proc_address(name: &[u8]) -> u32 {
    BINDS.with(|b| b.borrow().get(name).copied().unwrap_or(0))
}

pub fn map(len: usize) -> *mut u8 {
    // SAFETY: a plain import taking a number.
    unsafe { host_map(len as u32) as usize as *mut u8 }
}

pub fn syscall(nr: u32, a: [u32; 6]) -> i32 {
    // SAFETY: the caller passes pointers of this memory where the call takes them.
    unsafe { host_syscall(nr, a[0], a[1], a[2], a[3], a[4], a[5]) }
}

pub fn log(s: &str) {
    // SAFETY: a valid slice.
    unsafe { host_log(s.as_ptr(), s.len() as u32) }
}

/// The process's environment variable `name`: from /proc/self/environ (the program's own, after any exec), else what the host
/// knows of the process.
pub fn getenv(name: &str) -> Option<String> {
    let path = b"/proc/self/environ\0";
    let fd = syscall(nr::OPENAT, [-100i32 as u32, path.as_ptr() as usize as u32, 0x80000, 0, 0, 0]);
    if fd >= 0 {
        let mut all = Vec::new();
        let mut buf = vec![0u8; 4096];
        loop {
            let n = syscall(nr::READ, [fd as u32, buf.as_mut_ptr() as usize as u32, buf.len() as u32, 0, 0, 0]);
            if n <= 0 {
                break;
            }
            all.extend_from_slice(&buf[..n as usize]);
        }
        syscall(nr::CLOSE, [fd as u32, 0, 0, 0, 0, 0]);
        if !all.is_empty() {
            let key = format!("{name}=");
            return all.split(|&c| c == 0).find(|e| e.starts_with(key.as_bytes())).map(|e| String::from_utf8_lossy(&e[key.len()..]).into_owned());
        }
    }
    host_env(name)
}

fn host_env(name: &str) -> Option<String> {
    let mut buf = vec![0u8; 512];
    // SAFETY: valid slices.
    let n = unsafe { host_getenv(name.as_ptr(), name.len() as u32, buf.as_mut_ptr(), buf.len() as u32) };
    if n < 0 { return None; }
    let n = n as usize;
    if n > buf.len() {
        buf.resize(n, 0);
        // SAFETY: as above.
        unsafe { host_getenv(name.as_ptr(), name.len() as u32, buf.as_mut_ptr(), buf.len() as u32) };
    }
    buf.truncate(n);
    String::from_utf8(buf).ok()
}

/// asm-generic system call numbers (the vkernel's).
pub mod nr {
    pub const READ: u32 = 63;
    pub const WRITE: u32 = 64;
    pub const CLOSE: u32 = 57;
    pub const OPENAT: u32 = 56;
    pub const SOCKET: u32 = 198;
    pub const CONNECT: u32 = 203;
    pub const FCNTL: u32 = 25;
}
