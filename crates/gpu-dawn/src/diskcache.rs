//! Dawn's persistent blob cache: compiled shaders and pipelines kept on disk between runs.
//!
//! Dawn gives the driver its own `VkPipelineCache` objects, and Mesa's on-disk shader cache is not consulted for pipelines made
//! with one the application owns: without a blob cache every run compiles every pipeline again (a heavy one takes seconds in
//! the driver; a game asks for dozens when it loads). With the callbacks below Dawn stores each pipeline's `VkPipelineCache`
//! data (and the compiled shader modules) under its cache key and finds them again the next time, as a browser does.
//!
//! Layout: one file per key in `$TWILIGHT_DAWN_CACHE_DIR`, else `$XDG_CACHE_HOME/twilight/dawn`, else `~/.cache/twilight/dawn`;
//! the file holds the key itself (a name collision is a miss, not wrong data) and then the value. Dawn adds a hash to the value
//! and checks it on load, so a damaged file is a miss too. Files are written whole under a temporary name and renamed, so
//! processes that share the directory never see half of one. `TWILIGHT_DAWN_CACHE=0` turns the cache off.
//!
//! The directory is bounded, as a browser's GPU cache is: `TWILIGHT_DAWN_CACHE_MAX_MB` (default 4096). A hit refreshes the
//! file's modification time, and once a process has written a sixteenth of the limit (and when it opens the cache) a
//! background thread sums the directory and deletes the least recently used files down to three quarters of the limit.
//! Without this a run of millions of one-off pipelines (a conformance suite) fills the disk.

use std::ffi::c_void;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::SystemTime;

use crate::convert::{sv, zeroed};
use crate::ffi::*;

const MAGIC: u32 = 0x5457_4443; // "TWDC"
const HEADER: usize = 8;

fn dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if std::env::var("TWILIGHT_DAWN_CACHE").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
        let d = var("TWILIGHT_DAWN_CACHE_DIR")
            .or_else(|| var("XDG_CACHE_HOME").map(|x| x.join("twilight/dawn")))
            .or_else(|| var("HOME").map(|h| h.join(".cache/twilight/dawn")))?;
        fs::create_dir_all(&d).ok()?;
        trim_soon(&d);
        Some(d)
    })
    .as_ref()
}

/// The most bytes the directory may hold.
fn limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("TWILIGHT_DAWN_CACHE_MAX_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096);
        mb.max(1) << 20
    })
}

/// Bytes this process wrote since its last trim.
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static TRIMMING: AtomicBool = AtomicBool::new(false);

/// Starts a trim of `dir` on a background thread, unless one is already running in this process.
fn trim_soon(dir: &Path) {
    if TRIMMING.swap(true, Ordering::AcqRel) {
        return;
    }
    let dir = dir.to_path_buf();
    let spawned = std::thread::Builder::new().name("dawn-cache-trim".into()).spawn(move || {
        trim(&dir, limit());
        TRIMMING.store(false, Ordering::Release);
    });
    if spawned.is_err() {
        TRIMMING.store(false, Ordering::Release);
    }
}

/// Deletes the least recently used files of `dir` until it holds at most three quarters of `max` bytes; does nothing when it
/// already holds at most `max`. Temporary files of writers are left alone.
fn trim(dir: &Path, max: u64) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for e in entries.flatten() {
        if e.file_name().to_string_lossy().starts_with(".tmp-") {
            continue;
        }
        let Ok(m) = e.metadata() else { continue };
        if !m.is_file() {
            continue;
        }
        total += m.len();
        files.push((m.modified().unwrap_or(SystemTime::UNIX_EPOCH), m.len(), e.path()));
    }
    if total <= max {
        return;
    }
    files.sort_unstable_by_key(|f| f.0);
    let target = max / 4 * 3;
    for (_, len, path) in files {
        if total <= target {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total -= len;
        }
    }
}

/// The file name of `key`: 128 bits of two FNV-1a variants, in hex.
fn name(key: &[u8]) -> String {
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut b: u64 = 0x8422_2325_cbf2_9ce4;
    for &x in key {
        a = (a ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
        b = (b.rotate_left(5) ^ u64::from(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    format!("{a:016x}{b:016x}")
}

/// The value stored under `key`: its size, and its bytes when `out` is given (at most `out.len()`).
fn read(key: &[u8], out: Option<&mut [u8]>) -> usize {
    let Some(dir) = dir() else { return 0 };
    let Ok(mut f) = fs::File::open(dir.join(name(key))) else { return 0 };
    let mut head = vec![0u8; HEADER + key.len()];
    if f.read_exact(&mut head).is_err()
        || u32::from_le_bytes([head[0], head[1], head[2], head[3]]) != MAGIC
        || u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize != key.len()
        || head[HEADER..] != *key
    {
        return 0;
    }
    let Ok(len) = f.metadata().map(|m| m.len() as usize) else { return 0 };
    let size = len.saturating_sub(HEADER + key.len());
    if let Some(out) = out {
        let n = size.min(out.len());
        if f.read_exact(&mut out[..n]).is_err() {
            return 0;
        }
        // a hit keeps the file young for the trim
        let _ = f.set_modified(SystemTime::now());
    }
    size
}

fn write(key: &[u8], value: &[u8]) {
    let Some(dir) = dir() else { return };
    let file = dir.join(name(key));
    let tmp = dir.join(format!(".tmp-{}-{:?}", std::process::id(), std::thread::current().id()));
    let result = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&MAGIC.to_le_bytes())?;
        f.write_all(&(key.len() as u32).to_le_bytes())?;
        f.write_all(key)?;
        f.write_all(value)?;
        drop(f);
        fs::rename(&tmp, &file)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
        return;
    }
    let bytes = (HEADER + key.len() + value.len()) as u64;
    if WRITTEN.fetch_add(bytes, Ordering::Relaxed) + bytes >= limit() / 16 {
        WRITTEN.store(0, Ordering::Relaxed);
        trim_soon(dir);
    }
}

unsafe extern "C" fn load(key_size: usize, key: *const u8, value_size: usize, value: *mut u8, _u1: *mut c_void, _u2: *mut c_void) -> usize {
    // SAFETY: Dawn passes a readable key of `key_size` bytes and, when `value_size` is not 0, a writable buffer of that size.
    let (key, out) = unsafe {
        (std::slice::from_raw_parts(key, key_size), (value_size != 0 && !value.is_null()).then(|| std::slice::from_raw_parts_mut(value, value_size)))
    };
    read(key, out)
}

unsafe extern "C" fn store(key_size: usize, key: *const u8, value_size: usize, value: *const u8, _u1: *mut c_void, _u2: *mut c_void) {
    if value_size == 0 || value.is_null() {
        return;
    }
    // SAFETY: Dawn passes readable buffers of the sizes it gives.
    let (key, value) = unsafe { (std::slice::from_raw_parts(key, key_size), std::slice::from_raw_parts(value, value_size)) };
    write(key, value);
}

/// The device descriptor extension that connects Dawn to the cache; `None` when the cache is off or has no directory.
pub fn descriptor() -> Option<WGPUDawnCacheDeviceDescriptor> {
    dir()?;
    let mut d: WGPUDawnCacheDeviceDescriptor = zeroed();
    d.chain.sType = WGPUSType_DawnCacheDeviceDescriptor;
    d.isolationKey = sv("Twilight");
    d.dawnLoadCacheDataCallbackInfo.callback = Some(load);
    d.dawnStoreCacheDataCallbackInfo.callback = Some(store);
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_value_is_found_by_its_key_only() {
        let d = std::env::temp_dir().join(format!("twilight-diskcache-test-{}", std::process::id()));
        std::env::set_var("TWILIGHT_DAWN_CACHE_DIR", &d);
        let key = b"some key with a version 12345".to_vec();
        assert_eq!(read(&key, None), 0, "a miss before the store");
        write(&key, b"the compiled bytes");
        assert_eq!(read(&key, None), 18);
        let mut out = [0u8; 18];
        assert_eq!(read(&key, Some(&mut out)), 18);
        assert_eq!(&out, b"the compiled bytes");
        assert_eq!(read(b"another key", None), 0);
        // a file that was damaged or belongs to another key is a miss
        let file = d.join(name(&key));
        fs::write(&file, b"junk").unwrap();
        assert_eq!(read(&key, None), 0);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_trim_deletes_the_least_recently_used_files() {
        let d = std::env::temp_dir().join(format!("twilight-diskcache-trim-{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        let t0 = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        for i in 0..8u64 {
            let p = d.join(format!("f{i}"));
            fs::write(&p, [0u8; 100]).unwrap();
            fs::File::options().write(true).open(&p).unwrap().set_modified(t0 + std::time::Duration::from_secs(i)).unwrap();
        }
        fs::write(d.join(".tmp-1-x"), [0u8; 100]).unwrap();
        trim(&d, 1000); // 800 bytes: under the limit, nothing goes
        assert_eq!(fs::read_dir(&d).unwrap().count(), 9);
        trim(&d, 400); // down to 300 bytes: the five oldest go, the temporary file stays
        let mut left: Vec<String> = fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, [".tmp-1-x", "f5", "f6", "f7"]);
        let _ = fs::remove_dir_all(&d);
    }
}
