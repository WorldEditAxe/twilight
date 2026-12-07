//! A connection of the module's own to the guest's X server ($DISPLAY), through the process's system calls: what a window surface
//! shows is put into the window with `PutImage` (the window is an XID, the same on any connection, so the guest's `Display *` is
//! never looked at). Only what that needs: the setup, `GetGeometry`, `CreateGC`, `PutImage`.

use crate::host::{self, nr};
use std::cell::RefCell;

pub struct Conn {
    fd: i32,
    seq: u16,
    /// The longest request, in bytes.
    max_req: usize,
    /// Bits per pixel of each depth's ZPixmap format.
    bpp: Vec<(u8, u8)>,
    next_id: u32,
    id_mask: u32,
    /// Bytes read past a reply (events, errors).
    pending: Vec<u8>,
    /// Graphics contexts made, by drawable.
    gcs: Vec<(u32, u32)>,
    /// The first screen's root visual and depth.
    pub root_visual: u32,
    pub root_depth: u8,
}

thread_local! {
    static CONN: RefCell<Option<Conn>> = const { RefCell::new(None) };
}

/// Runs `f` on the connection, made on first use. None when there is no X server to reach.
pub fn with<R>(f: impl FnOnce(&mut Conn) -> Option<R>) -> Option<R> {
    CONN.with(|c| {
        let mut c = c.borrow_mut();
        if c.is_none() {
            *c = Conn::open();
        }
        let r = f(c.as_mut()?);
        if r.is_none() {
            // a connection that failed once is made again next time
            if let Some(conn) = c.take() {
                host::syscall(nr::CLOSE, [conn.fd as u32, 0, 0, 0, 0, 0]);
            }
        }
        r
    })
}

fn write_all(fd: i32, mut b: &[u8]) -> bool {
    while !b.is_empty() {
        let n = host::syscall(nr::WRITE, [fd as u32, b.as_ptr() as usize as u32, b.len() as u32, 0, 0, 0]);
        if n <= 0 {
            return false;
        }
        b = &b[n as usize..];
    }
    true
}

fn read_exact(fd: i32, out: &mut [u8]) -> bool {
    let mut at = 0;
    while at < out.len() {
        let n = host::syscall(nr::READ, [fd as u32, out[at..].as_mut_ptr() as usize as u32, (out.len() - at) as u32, 0, 0, 0]);
        if n <= 0 {
            return false;
        }
        at += n as usize;
    }
    true
}

fn pad4(n: usize) -> usize { (4 - n % 4) % 4 }

/// The display number of `$DISPLAY` (":0", ":1.0", "unix:0"); None for a TCP display.
fn display_number(d: &str) -> Option<u32> {
    let (host, rest) = d.rsplit_once(':')?;
    if !(host.is_empty() || host == "unix") {
        return None;
    }
    rest.split('.').next()?.parse().ok()
}

/// The MIT-MAGIC-COOKIE-1 of display `n` in the Xauthority file, if there is one.
fn cookie(n: u32) -> Option<Vec<u8>> {
    let path = host::getenv("XAUTHORITY").or_else(|| host::getenv("HOME").map(|h| format!("{h}/.Xauthority")))?;
    let data = read_file(&path)?;
    let mut i = 0;
    let field = |i: &mut usize| -> Option<Vec<u8>> {
        let n = u16::from_be_bytes([*data.get(*i)?, *data.get(*i + 1)?]) as usize;
        let v = data.get(*i + 2..*i + 2 + n)?.to_vec();
        *i += 2 + n;
        Some(v)
    };
    let want = n.to_string().into_bytes();
    while i + 2 <= data.len() {
        i += 2; // family
        let _addr = field(&mut i)?;
        let num = field(&mut i)?;
        let name = field(&mut i)?;
        let key = field(&mut i)?;
        if (num == want || num.is_empty()) && name == b"MIT-MAGIC-COOKIE-1" {
            return Some(key);
        }
    }
    None
}

fn read_file(path: &str) -> Option<Vec<u8>> {
    let p = format!("{path}\0");
    let fd = host::syscall(nr::OPENAT, [-100i32 as u32, p.as_ptr() as usize as u32, 0x80000, 0, 0, 0]);
    if fd < 0 {
        return None;
    }
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = host::syscall(nr::READ, [fd as u32, buf.as_mut_ptr() as usize as u32, buf.len() as u32, 0, 0, 0]);
        if n <= 0 {
            break;
        }
        out.extend_from_slice(&buf[..n as usize]);
    }
    host::syscall(nr::CLOSE, [fd as u32, 0, 0, 0, 0, 0]);
    Some(out)
}

impl Conn {
    fn open() -> Option<Conn> {
        let n = display_number(&host::getenv("DISPLAY")?)?;
        // AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK: a call that would wait answers EAGAIN, and the host waits for the machine
        // to move on (nanite_twl.syscall), not the kernel's wait for the process's task (which the program's own calls share)
        let fd = host::syscall(nr::SOCKET, [1, 1 | 0x80000 | 0x800, 0, 0, 0, 0]);
        if fd < 0 {
            return None;
        }
        let path = format!("/tmp/.X11-unix/X{n}");
        let connect = |abstract_ns: bool| {
            let mut sa = vec![0u8; 110];
            sa[0] = 1; // AF_UNIX
            let at = if abstract_ns { 3 } else { 2 };
            sa[at..at + path.len()].copy_from_slice(path.as_bytes());
            let len = (at + path.len() + usize::from(!abstract_ns)) as u32;
            host::syscall(nr::CONNECT, [fd as u32, sa.as_ptr() as usize as u32, len, 0, 0, 0]) == 0
        };
        if !connect(false) && !connect(true) {
            host::syscall(nr::CLOSE, [fd as u32, 0, 0, 0, 0, 0]);
            return None;
        }
        let key = cookie(n);
        let (name, data): (&[u8], Vec<u8>) = match &key { Some(k) => (b"MIT-MAGIC-COOKIE-1", k.clone()), None => (b"", Vec::new()) };
        let mut req = vec![b'l', 0];
        req.extend_from_slice(&11u16.to_le_bytes());
        req.extend_from_slice(&0u16.to_le_bytes());
        req.extend_from_slice(&(name.len() as u16).to_le_bytes());
        req.extend_from_slice(&(data.len() as u16).to_le_bytes());
        req.extend_from_slice(&[0, 0]);
        req.extend_from_slice(name);
        req.resize(req.len() + pad4(name.len()), 0);
        req.extend_from_slice(&data);
        req.resize(req.len() + pad4(data.len()), 0);
        let close = || { host::syscall(nr::CLOSE, [fd as u32, 0, 0, 0, 0, 0]); };
        if !write_all(fd, &req) {
            close();
            return None;
        }
        let mut head = [0u8; 8];
        if !read_exact(fd, &mut head) {
            close();
            return None;
        }
        let extra = u16::from_le_bytes([head[6], head[7]]) as usize * 4;
        let mut body = vec![0u8; extra];
        if !read_exact(fd, &mut body) || head[0] != 1 {
            host::log(&format!("twilight: the X server refused the connection: {}", String::from_utf8_lossy(&body[..usize::from(head[1]).min(body.len())])));
            close();
            return None;
        }
        let rd32 = |o: usize| u32::from_le_bytes(body[o..o + 4].try_into().unwrap());
        let rd16 = |o: usize| u16::from_le_bytes(body[o..o + 2].try_into().unwrap());
        let (id_base, id_mask) = (rd32(4), rd32(8));
        let max_req = rd16(18) as usize * 4;
        let vendor_len = rd16(16) as usize;
        let nformats = body[21] as usize;
        let fo = 32 + vendor_len + pad4(vendor_len);
        let bpp = (0..nformats).map(|i| (body[fo + i * 8], body[fo + i * 8 + 1])).collect();
        // the first screen: root, colormap, white, black, input masks, size, size in mm, map counts, root visual, ..., root depth
        let so = fo + nformats * 8;
        let (root_visual, root_depth) = if body.len() >= so + 40 { (rd32(so + 32), body[so + 38]) } else { (0, 24) };
        Some(Conn { fd, seq: 0, max_req, bpp, next_id: id_base, id_mask, pending: Vec::new(), gcs: Vec::new(), root_visual, root_depth })
    }

    fn send(&mut self, req: &[u8]) -> Option<u16> {
        self.seq = self.seq.wrapping_add(1);
        write_all(self.fd, req).then_some(self.seq)
    }

    /// The reply to request `seq` (its 32 bytes and what follows), skipping events; None on an error for it.
    fn reply(&mut self, seq: u16) -> Option<Vec<u8>> {
        loop {
            let mut head = [0u8; 32];
            if !read_exact(self.fd, &mut head) {
                return None;
            }
            let s = u16::from_le_bytes([head[2], head[3]]);
            match head[0] {
                1 => {
                    let extra = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize * 4;
                    let mut v = head.to_vec();
                    v.resize(32 + extra, 0);
                    if !read_exact(self.fd, &mut v[32..]) {
                        return None;
                    }
                    if s == seq {
                        return Some(v);
                    }
                    host::log(&format!("twilight: X: a reply to request {s} on fd {} while waiting for {seq} (not this connection's?)", self.fd));
                }
                0 if s == seq => return None,
                0 => host::log(&format!("twilight: X: error {} for request {s} on fd {} while waiting for {seq}", head[1], self.fd)),
                _ => self.pending.clear(),
            }
        }
    }

    fn new_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = (self.next_id & !self.id_mask) | ((self.next_id + 1) & self.id_mask);
        id
    }

    /// Width, height and depth of a drawable.
    pub fn geometry(&mut self, drawable: u32) -> Option<(u32, u32, u8)> {
        let mut r = vec![14, 0];
        r.extend_from_slice(&2u16.to_le_bytes());
        r.extend_from_slice(&drawable.to_le_bytes());
        let seq = self.send(&r)?;
        let v = self.reply(seq)?;
        Some((u32::from(u16::from_le_bytes([v[16], v[17]])), u32::from(u16::from_le_bytes([v[18], v[19]])), v[1]))
    }

    fn gc_for(&mut self, drawable: u32) -> Option<u32> {
        if let Some(&(_, g)) = self.gcs.iter().find(|(d, _)| *d == drawable) {
            return Some(g);
        }
        let gc = self.new_id();
        let mut r = vec![55, 0];
        r.extend_from_slice(&4u16.to_le_bytes());
        r.extend_from_slice(&gc.to_le_bytes());
        r.extend_from_slice(&drawable.to_le_bytes());
        r.extend_from_slice(&0u32.to_le_bytes());
        self.send(&r)?;
        self.gcs.push((drawable, gc));
        Some(gc)
    }

    /// Forgets the graphics context of a drawable that is gone.
    pub fn forget(&mut self, drawable: u32) {
        if let Some(i) = self.gcs.iter().position(|(d, _)| *d == drawable) {
            let (_, gc) = self.gcs.remove(i);
            let mut r = vec![60, 0];
            r.extend_from_slice(&2u16.to_le_bytes());
            r.extend_from_slice(&gc.to_le_bytes());
            let _ = self.send(&r);
        }
    }

    /// Puts `width` x `height` BGRA rows (top to bottom) into the drawable at (0, 0), of depth `depth`.
    pub fn put_image(&mut self, drawable: u32, depth: u8, width: u32, height: u32, bgra: &[u8]) -> Option<()> {
        let gc = self.gc_for(drawable)?;
        let bpp = self.bpp.iter().find(|(d, _)| *d == depth).map_or(32, |&(_, b)| b);
        if bpp != 32 {
            return None;
        }
        let row = width as usize * 4;
        let rows_per = ((self.max_req - 24) / row).max(1);
        let mut y = 0usize;
        let mut req = Vec::new();
        while y < height as usize {
            let n = rows_per.min(height as usize - y);
            let len = 24 + n * row;
            req.clear();
            req.extend_from_slice(&[72, 2]); // PutImage, ZPixmap
            req.extend_from_slice(&((len / 4) as u16).to_le_bytes());
            req.extend_from_slice(&drawable.to_le_bytes());
            req.extend_from_slice(&gc.to_le_bytes());
            req.extend_from_slice(&(width as u16).to_le_bytes());
            req.extend_from_slice(&(n as u16).to_le_bytes());
            req.extend_from_slice(&0i16.to_le_bytes());
            req.extend_from_slice(&(y as i16).to_le_bytes());
            req.extend_from_slice(&[0, depth, 0, 0]);
            req.extend_from_slice(&bgra[y * row..(y + n) * row]);
            self.send(&req)?;
            y += n;
        }
        Some(())
    }

    /// Waits until the server has handled everything sent (a round trip): a frame is on screen before the next is drawn.
    pub fn sync(&mut self) -> Option<()> {
        // GetInputFocus
        let seq = self.send(&[43, 0, 1, 0])?;
        self.reply(seq).map(|_| ())
    }
}
