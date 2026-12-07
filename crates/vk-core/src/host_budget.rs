//! The host memory the process can count on: the most a host-visible `VkDeviceMemory` can take.
//!
//! The memory the application maps (`vkMapMemory`) is a zero-filled region of the process, the shadow (see [`crate::memory`]): its
//! pages exist as the application writes them, so an untouched allocation costs nothing, but one the application fills costs all of
//! it. A memory object the host could never hold in full is refused at the mapping with `VK_ERROR_OUT_OF_HOST_MEMORY`, as an
//! implementation whose memory is the host's does: the application then gets the error it handles (the conformance tests that make
//! buffers of several GiB take it as "not supported") instead of a process that the kernel stalls at its memory limit and kills.
//!
//! The bound is the least of
//! - the address space of the target (4 GiB in a 32-bit process, as the Linux guest of the browser is: wasm32),
//! - the memory the kernel reports (`/proc/meminfo`; in that guest it is the guest's RAM),
//! - the memory limit of the process's cgroup or of one it is in (`memory.max` of cgroup v2: a container, a systemd scope).
//!
//! Where none of them is known (a target that is not Linux) it is the address space alone.

use std::sync::OnceLock;

/// The most bytes of host memory one mapping can have: see the module's documentation. Found once.
pub fn capacity() -> u64 {
    static CAPACITY: OnceLock<u64> = OnceLock::new();
    *CAPACITY.get_or_init(detect)
}

fn detect() -> u64 {
    let address_space = usize::MAX as u64;
    os_limit().map_or(address_space, |limit| limit.min(address_space))
}

/// The least of the memory the kernel reports and the cgroup limits, where the target has them to ask.
#[cfg(target_os = "linux")]
fn os_limit() -> Option<u64> {
    let total = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| meminfo_total(&t));
    match (total, cgroup_limit()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

#[cfg(not(target_os = "linux"))]
fn os_limit() -> Option<u64> {
    None
}

/// `MemTotal` of the text of `/proc/meminfo`, in bytes.
#[cfg(target_os = "linux")]
fn meminfo_total(text: &str) -> Option<u64> {
    let line = text.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
    let mut words = line.split_whitespace();
    let value: u64 = words.next()?.parse().ok()?;
    let unit = match words.next() {
        Some("kB") => 1024,
        None => 1,
        Some(_) => return None,
    };
    value.checked_mul(unit)
}

/// The path of the process's cgroup in the text of `/proc/self/cgroup` (cgroup v2: the line `0::<path>`).
#[cfg(target_os = "linux")]
fn cgroup_v2_path(text: &str) -> Option<&str> {
    let path = text.lines().find_map(|l| l.strip_prefix("0::"))?;
    // (A cgroup that was removed while the process is in it is listed with " (deleted)" after the path.)
    Some(path.strip_suffix(" (deleted)").unwrap_or(path))
}

/// A `memory.max` file's text: the limit in bytes, or `None` for `max` (no limit) and for anything else.
#[cfg(target_os = "linux")]
fn cgroup_limit_value(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// The least `memory.max` of the process's cgroup and of the ones above it (a limit above applies to the process as well).
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let mut dir = cgroup_v2_path(&own)?.trim_end_matches('/').to_string();
    let mut limit: Option<u64> = None;
    loop {
        if let Some(v) = std::fs::read_to_string(format!("/sys/fs/cgroup{dir}/memory.max")).ok().and_then(|t| cgroup_limit_value(&t)) {
            limit = Some(limit.map_or(v, |l| l.min(v)));
        }
        match dir.rfind('/') {
            Some(i) => dir.truncate(i),
            None => break,
        }
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_capacity_is_a_memory_the_process_can_address() {
        assert!(capacity() > 0);
        assert!(capacity() <= usize::MAX as u64);
        // (Found once.)
        assert_eq!(capacity(), capacity());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_memory_the_kernel_reports_is_in_bytes() {
        let text = "MemTotal:       32010120 kB\nMemFree:         1000000 kB\n";
        assert_eq!(meminfo_total(text), Some(32_010_120 * 1024));
        assert_eq!(meminfo_total("MemTotal: 512\n"), Some(512));
        assert_eq!(meminfo_total("MemTotal: 5 MB\n"), None);
        assert_eq!(meminfo_total("MemFree: 5 kB\n"), None);
        assert_eq!(meminfo_total("MemTotal: x kB\n"), None);
        // On Linux the kernel's own file is what the capacity is bound by.
        let own = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| meminfo_total(&t));
        assert!(own.is_none_or(|total| capacity() <= total));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_cgroup_of_the_process_is_the_v2_line() {
        let text = "12:memory:/old\n0::/user.slice/run-r1.scope\n";
        assert_eq!(cgroup_v2_path(text), Some("/user.slice/run-r1.scope"));
        assert_eq!(cgroup_v2_path("0::/a/b (deleted)\n"), Some("/a/b"));
        assert_eq!(cgroup_v2_path("0::/\n"), Some("/"));
        assert_eq!(cgroup_v2_path("1:name=systemd:/x\n"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_cgroup_limit_is_a_number_of_bytes_or_max() {
        assert_eq!(cgroup_limit_value("5368709120\n"), Some(5 << 30));
        assert_eq!(cgroup_limit_value("max\n"), None);
        assert_eq!(cgroup_limit_value(""), None);
    }
}
