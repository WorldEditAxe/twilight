//! Vulkan for the guest: its calls converted between its layout and wasm32's (`gen-vk.mjs` makes the tables and the `nb_vk*`
//! functions nanite calls).
//!
//! A 64-bit guest's structures have 8-byte pointers, `size_t` and dispatchable handles: what a call hands over is copied into
//! wasm32 structures for the call (a [`Frame`] holds them), deep: nested structures, arrays behind pointers with their count
//! member, `pNext` chains by `sType` (a structure this module does not know is left out of the chain, as a driver ignores it). What
//! the call writes (structures behind non-const pointers, handles, `void **` and `size_t *`) is copied back into the guest's, its
//! own pointers and `pNext` kept. A dispatchable handle is a pointer of this module, zero-extended for the guest. Allocation callbacks
//! are dropped (the implementation allocates as without them), as are function pointers in structures (the guest's code cannot be
//! called from here: a debug messenger stays silent).
//!
//! A 32-bit guest (arm, riscv32) lays its structures out as wasm32 does: its pointers are only translated. (x86-32 aligns 64-bit
//! members to 4 bytes: its structures with such members are not converted.)

use crate::host::{self, g2h, h2g};

/// One field of a structure whose layout differs (gen-vk.mjs): kind `k`, guest and wasm offsets, element sizes, count or byte length
/// `n`, structure index `s`, and `len`: the count member of a pointer (guest offset << 4 | its size), or -1.
pub struct F {
    pub k: u8,
    pub g: u32,
    pub w: u32,
    pub gs: u32,
    pub ws: u32,
    pub n: u32,
    pub s: u32,
    pub len: i32,
}

pub struct S {
    pub name: &'static str,
    pub gsize: u32,
    pub wsize: u32,
    pub walign: u32,
    pub f: &'static [F],
}

#[path = "gen/vk_structs.rs"]
mod tables;
#[path = "gen/vk_cmds.rs"]
mod cmds;

use tables::{CHAIN, STRUCTS};

const COPY: u8 = 0;
const WORD: u8 = 1;
const DISP: u8 = 2;
const PFN: u8 = 3;
const NEST: u8 = 4;
const PTR_RAW: u8 = 5;
const PTR_STRUCT: u8 = 6;
const PTR_DISP: u8 = 7;
const PTR_STRS: u8 = 8;
const PNEXT: u8 = 9;
const PTR_ZERO: u8 = 10;
const UNION: u8 = 11;

/// A value of `T` (4 bytes: a handle of this module, an enum, a pointer) from a u32.
#[inline]
pub fn t4<T>(v: u32) -> T {
    debug_assert_eq!(std::mem::size_of::<T>(), 4);
    // SAFETY: the generated calls pass 4-byte types here.
    unsafe { std::mem::transmute_copy(&v) }
}

/// A value of `T` (8 bytes: a non-dispatchable handle, a VkDeviceSize) from a u64.
#[inline]
pub fn t8<T>(v: u64) -> T {
    debug_assert_eq!(std::mem::size_of::<T>(), 8);
    // SAFETY: the generated calls pass 8-byte types here.
    unsafe { std::mem::transmute_copy(&v) }
}

/// A 4-byte result as a u32.
#[inline]
pub fn t4r<T>(v: T) -> u32 {
    debug_assert_eq!(std::mem::size_of::<T>(), 4);
    // SAFETY: as above.
    unsafe { std::mem::transmute_copy(&v) }
}

/// An 8-byte result as a u64.
#[inline]
pub fn t8r<T>(v: T) -> u64 {
    debug_assert_eq!(std::mem::size_of::<T>(), 8);
    // SAFETY: as above.
    unsafe { std::mem::transmute_copy(&v) }
}

fn lp64() -> bool {
    host::word() == 8
}

unsafe fn rd(p: *const u8, size: u8) -> u64 {
    // SAFETY: the caller's pointer.
    unsafe {
        match size {
            1 => u64::from(*p),
            2 => u64::from(std::ptr::read_unaligned(p as *const u16)),
            4 => u64::from(std::ptr::read_unaligned(p as *const u32)),
            _ => std::ptr::read_unaligned(p as *const u64),
        }
    }
}

unsafe fn wr32(p: *mut u8, v: u32) {
    // SAFETY: the caller's pointer.
    unsafe { std::ptr::write_unaligned(p as *mut u32, v) }
}

unsafe fn wr64(p: *mut u8, v: u64) {
    // SAFETY: the caller's pointer.
    unsafe { std::ptr::write_unaligned(p as *mut u64, v) }
}

/// The guest pointer at `p` (8 bytes) as a pointer of this module.
unsafe fn gptr(p: *const u8) -> *mut u8 {
    // SAFETY: the caller's pointer.
    g2h(unsafe { rd(p, 8) })
}

fn chain_entry(stype: u32) -> Option<&'static (u32, u32, u32, u32)> {
    CHAIN.binary_search_by_key(&stype, |e| e.0).ok().map(|i| &CHAIN[i])
}

enum Back {
    Structs { g: *mut u8, w: *mut u8, s: u32, n: usize },
    Disp { g: *mut u8, w: *mut u8, n: usize },
    Words { g: *mut u8, w: *mut u8, n: usize },
    Ptr { g: *mut u8, w: *mut u8 },
}

/// What one call converted: the wasm32 copies (freed at the end) and what goes back to the guest after the call.
pub struct Frame {
    bufs: Vec<Vec<u64>>,
    backs: Vec<Back>,
}

impl Default for Frame {
    fn default() -> Self {
        Self::new()
    }
}

impl Frame {
    pub fn new() -> Frame {
        Frame { bufs: Vec::new(), backs: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize) -> *mut u8 {
        let mut v = vec![0u64; bytes.div_ceil(8).max(1)];
        let p = v.as_mut_ptr() as *mut u8;
        self.bufs.push(v);
        p
    }

    /// A pointer argument whose data is the same either side.
    pub fn raw(&mut self, g: u32) -> u32 {
        g2h::<u8>(u64::from(g)) as usize as u32
    }

    /// The count at guest address `g` + `off` (a `uint32_t *` count argument, or a member of a structure argument), 0 for NULL.
    pub fn count(g: u32, off: u32, size: u32) -> usize {
        if g == 0 {
            return 0;
        }
        let size = if size == 8 && !lp64() { 4 } else { size };
        // SAFETY: the guest's argument.
        unsafe { rd(g2h::<u8>(u64::from(g)).add(off as usize), size as u8) as usize }
    }

    /// `n` structures of table `s` at guest address `g`, as wasm32 copies; `out`: written back after the call.
    pub fn structs(&mut self, g: u32, s: u32, n: usize, out: bool) -> u32 {
        if g == 0 || !lp64() || n == 0 {
            return self.raw(g);
        }
        let t = &STRUCTS[s as usize];
        let w = self.alloc(t.wsize as usize * n);
        let gp = g2h::<u8>(u64::from(g));
        for i in 0..n {
            // SAFETY: the guest's array of `n`, a fresh one here.
            unsafe { self.conv_in(t, gp.add(i * t.gsize as usize), w.add(i * t.wsize as usize)) };
        }
        if out {
            self.backs.push(Back::Structs { g: gp, w, s, n });
        }
        w as usize as u32
    }

    /// `n` dispatchable handles the call reads.
    pub fn disp_in(&mut self, g: u32, n: usize) -> u32 {
        if g == 0 || !lp64() {
            return self.raw(g);
        }
        let w = self.alloc(4 * n.max(1));
        let gp = g2h::<u8>(u64::from(g));
        for i in 0..n {
            // SAFETY: the guest's array of `n`.
            unsafe { wr32(w.add(4 * i), rd(gp.add(8 * i), 8) as u32) };
        }
        w as usize as u32
    }

    /// Room for `n` dispatchable handles the call writes.
    pub fn disp_out(&mut self, g: u32, n: usize) -> u32 {
        if g == 0 || !lp64() {
            return self.raw(g);
        }
        let w = self.disp_in(g, n);
        self.backs.push(Back::Disp { g: g2h(u64::from(g)), w: w as usize as *mut u8, n });
        w
    }

    /// `n` `size_t` values (read, and with `out` written back).
    pub fn words(&mut self, g: u32, n: usize, out: bool) -> u32 {
        if g == 0 || !lp64() {
            return self.raw(g);
        }
        let w = self.alloc(4 * n.max(1));
        let gp = g2h::<u8>(u64::from(g));
        for i in 0..n {
            // SAFETY: the guest's array of `n`.
            unsafe { wr32(w.add(4 * i), rd(gp.add(8 * i), 8) as u32) };
        }
        if out {
            self.backs.push(Back::Words { g: gp, w, n });
        }
        w as usize as u32
    }

    /// `n` string pointers.
    pub fn strings(&mut self, g: u32, n: usize) -> u32 {
        if g == 0 || !lp64() {
            return self.raw(g);
        }
        let w = self.alloc(4 * n.max(1));
        let gp = g2h::<u8>(u64::from(g));
        for i in 0..n {
            // SAFETY: the guest's array of `n`.
            unsafe { wr32(w.add(4 * i), gptr(gp.add(8 * i)) as usize as u32) };
        }
        w as usize as u32
    }

    /// A `void **` the call writes a pointer to (vkMapMemory): the guest gets it as its own.
    pub fn out_pointer(&mut self, g: u32) -> u32 {
        if g == 0 {
            return 0;
        }
        let w = self.alloc(4);
        self.backs.push(Back::Ptr { g: g2h(u64::from(g)), w });
        w as usize as u32
    }

    /// The count of a pointer member (`len`), from the guest's structure at `gp`.
    unsafe fn member_count(gp: *const u8, len: i32) -> usize {
        if len < 0 {
            return 1;
        }
        // SAFETY: a member of the guest's structure.
        unsafe { rd(gp.add((len >> 4) as usize), (len & 15) as u8) as usize }
    }

    /// One structure, guest to wasm32, with everything it points to.
    ///
    /// # Safety
    /// `gp` is a guest structure of table `t`; `wp` has room for one of its wasm32 size.
    unsafe fn conv_in(&mut self, t: &S, gp: *const u8, wp: *mut u8) {
        for f in t.f {
            // SAFETY: offsets within the structures (the tables are computed from vk.xml).
            unsafe {
                let (src, dst) = (gp.add(f.g as usize), wp.add(f.w as usize));
                match f.k {
                    COPY | UNION => std::ptr::copy_nonoverlapping(src, dst, f.n as usize),
                    WORD | DISP => {
                        for i in 0..f.n as usize {
                            wr32(dst.add(4 * i), rd(src.add(8 * i), 8) as u32);
                        }
                    }
                    PFN if f.s != 0 && rd(src, 8) != 0 => wr32(dst, noop(f.s)),
                    PFN | PTR_ZERO => std::ptr::write_bytes(dst, 0, 4 * f.n as usize),
                    NEST => {
                        let s = &STRUCTS[f.s as usize];
                        for i in 0..f.n as usize {
                            self.conv_in(s, src.add(i * s.gsize as usize), dst.add(i * s.wsize as usize));
                        }
                    }
                    PTR_RAW => wr32(dst, gptr(src) as usize as u32),
                    PTR_STRUCT => {
                        let p = gptr(src);
                        let n = Self::member_count(gp, f.len);
                        if p.is_null() || n == 0 {
                            wr32(dst, 0);
                        } else {
                            let s = &STRUCTS[f.s as usize];
                            let w = self.alloc(s.wsize as usize * n);
                            for i in 0..n {
                                self.conv_in(s, p.add(i * s.gsize as usize), w.add(i * s.wsize as usize));
                            }
                            wr32(dst, w as usize as u32);
                        }
                    }
                    PTR_DISP | PTR_STRS => {
                        let p = gptr(src);
                        let n = Self::member_count(gp, f.len);
                        if p.is_null() {
                            wr32(dst, 0);
                        } else {
                            let w = self.alloc(4 * n.max(1));
                            for i in 0..n {
                                let v = if f.k == PTR_DISP { rd(p.add(8 * i), 8) as u32 } else { gptr(p.add(8 * i)) as usize as u32 };
                                wr32(w.add(4 * i), v);
                            }
                            wr32(dst, w as usize as u32);
                        }
                    }
                    PNEXT => {
                        // the first node of the chain this module knows (the others are dropped); its own pNext carries on
                        let mut p = gptr(src);
                        let mut out = 0u32;
                        while !p.is_null() {
                            let st = rd(p, 4) as u32;
                            if let Some(&(_, s, gsize, wsize)) = chain_entry(st) {
                                let w = self.alloc(wsize as usize);
                                if s == u32::MAX {
                                    std::ptr::copy_nonoverlapping(p, w, gsize.min(wsize) as usize);
                                } else {
                                    self.conv_in(&STRUCTS[s as usize], p, w);
                                }
                                out = w as usize as u32;
                                break;
                            }
                            p = gptr(p.add(8));
                        }
                        wr32(dst, out);
                    }
                    _ => {}
                }
            }
        }
    }

    /// One structure, wasm32 back to the guest's: what the call wrote. The guest's pointers stay its own.
    ///
    /// # Safety
    /// As [`Frame::conv_in`], the other way.
    unsafe fn conv_out(&mut self, t: &S, wp: *const u8, gp: *mut u8) {
        for f in t.f {
            // SAFETY: as in conv_in.
            unsafe {
                let (src, dst) = (wp.add(f.w as usize), gp.add(f.g as usize));
                match f.k {
                    COPY | UNION => std::ptr::copy_nonoverlapping(src, dst, f.n as usize),
                    WORD | DISP => {
                        for i in 0..f.n as usize {
                            wr64(dst.add(8 * i), u64::from(rd(src.add(4 * i), 4) as u32));
                        }
                    }
                    NEST => {
                        let s = &STRUCTS[f.s as usize];
                        for i in 0..f.n as usize {
                            self.conv_out(s, src.add(i * s.wsize as usize), dst.add(i * s.gsize as usize));
                        }
                    }
                    PTR_STRUCT => {
                        let (gq, wq) = (gptr(dst), rd(src, 4) as usize as *const u8);
                        if !gq.is_null() && !wq.is_null() {
                            let s = &STRUCTS[f.s as usize];
                            let n = Self::member_count(gp, f.len);
                            for i in 0..n {
                                self.conv_out(s, wq.add(i * s.wsize as usize), gq.add(i * s.gsize as usize));
                            }
                        }
                    }
                    PTR_DISP => {
                        let (gq, wq) = (gptr(dst), rd(src, 4) as usize as *const u8);
                        if !gq.is_null() && !wq.is_null() {
                            for i in 0..Self::member_count(gp, f.len) {
                                wr64(gq.add(8 * i), u64::from(rd(wq.add(4 * i), 4) as u32));
                            }
                        }
                    }
                    PNEXT => {
                        // the guest's first known node and the copy made of it
                        let mut p = gptr(dst);
                        let w = rd(src, 4) as usize as *const u8;
                        while !p.is_null() && !w.is_null() {
                            let st = rd(p, 4) as u32;
                            if let Some(&(_, s, gsize, wsize)) = chain_entry(st) {
                                if s == u32::MAX {
                                    // (sType and pNext are not in such a structure's bytes past them: copy what follows)
                                    let skip = 16usize.min(gsize as usize);
                                    let _ = wsize;
                                    std::ptr::copy_nonoverlapping(w.add(8), p.add(skip), gsize as usize - skip);
                                } else {
                                    self.conv_out(&STRUCTS[s as usize], w, p);
                                }
                                break;
                            }
                            p = gptr(p.add(8));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Writes back what the call wrote.
    pub fn finish(mut self) {
        let backs = std::mem::take(&mut self.backs);
        for b in backs {
            // SAFETY: the guest's pointers and this frame's copies, as recorded.
            unsafe {
                match b {
                    Back::Structs { g, w, s, n } => {
                        let t = &STRUCTS[s as usize];
                        for i in 0..n {
                            self.conv_out(t, w.add(i * t.wsize as usize), g.add(i * t.gsize as usize));
                        }
                    }
                    Back::Disp { g, w, n } | Back::Words { g, w, n } => {
                        for i in 0..n {
                            wr64(g.add(8 * i), u64::from(rd(w.add(4 * i), 4) as u32));
                        }
                    }
                    Back::Ptr { g, w } => {
                        let p = rd(w, 4) as u32;
                        host::write_word(g, if p == 0 { 0 } else { u64::from(h2g(p as usize as *const u8)) });
                    }
                }
            }
        }
    }
}

// The guest's callbacks cannot be called from here (they are guest code): a callback the implementation must be given gets one of
// these, which does nothing (a debug messenger then stays silent).
unsafe extern "C" fn noop_debug_report(_: u32, _: u32, _: u64, _: usize, _: i32, _: *const u8, _: *const u8, _: *mut u8) -> u32 { 0 }
unsafe extern "C" fn noop_debug_utils(_: u32, _: u32, _: *const u8, _: *mut u8) -> u32 { 0 }
unsafe extern "C" fn noop_memory_report(_: *const u8, _: *mut u8) {}

fn noop(which: u32) -> u32 {
    match which {
        1 => noop_debug_report as *const () as usize as u32,
        2 => noop_debug_utils as *const () as usize as u32,
        _ => noop_memory_report as *const () as usize as u32,
    }
}

/// The guest's address of a function of its libvulkan that Twilight has (`get` says whether it does), or 0.
fn proc_address(name: u32, has: impl FnOnce(*const std::ffi::c_char) -> bool) -> u32 {
    if name == 0 {
        return 0;
    }
    let p = g2h::<std::ffi::c_char>(u64::from(name));
    if !has(p) {
        return 0;
    }
    // SAFETY: a NUL-terminated guest string.
    let n = unsafe { std::ffi::CStr::from_ptr(p) };
    host::proc_address(n.to_bytes())
}

/// # Safety
/// `name` is a guest string.
#[no_mangle]
pub unsafe extern "C" fn nb_vkGetInstanceProcAddr(instance: u32, name: u32) -> u32 {
    proc_address(name, |p| unsafe { vk_api::icd::vkGetInstanceProcAddr(t4(instance), p) }.is_some())
}

/// # Safety
/// `name` is a guest string.
#[no_mangle]
pub unsafe extern "C" fn nb_vkGetDeviceProcAddr(device: u32, name: u32) -> u32 {
    proc_address(name, |p| unsafe { vk_api::icd::vkGetDeviceProcAddr(t4(device), p) }.is_some())
}
