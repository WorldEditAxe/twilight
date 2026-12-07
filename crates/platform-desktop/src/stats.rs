//! Engine statistics for tools/native/summarize.mjs (the Rust counterpart of `writeStats` in tools/native/server.mjs).
//!
//! When the environment variable `TWILIGHT_STATS_DIR` is set while the library loads, an `atexit` hook appends one
//! JSON line to `<dir>/stats-rust-<pid>.jsonl` at process exit. The line has the fields summarize.mjs joins and
//! reads from the server's lines: `info` (`pid=<pid> cmd=<command line>`), `profile`, `unimplemented`
//! (`{command: calls}` from `gl_api::runtime::unimplemented_calls`). Everything is best effort: no panics, IO errors
//! are ignored. A process that dies by a signal or `_exit` writes nothing (the test then has no statistics).

use std::fmt::Write as _;
use std::io::Write as _;

extern "C" {
    fn atexit(cb: extern "C" fn()) -> i32;
}

#[used]
#[link_section = ".init_array"]
static INIT: extern "C" fn() = init;

extern "C" fn init() {
    if std::env::var_os("TWILIGHT_STATS_DIR").is_some_and(|d| !d.is_empty()) {
        // SAFETY: `atexit` is given a function with the C ABI that lives for the whole process.
        unsafe {
            atexit(at_exit);
        }
    }
}

extern "C" fn at_exit() {
    let _ = std::panic::catch_unwind(write_stats);
}

/// JSON string literal of `s`.
fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The line written at exit: `unimplemented` is `(command, calls)` pairs.
fn record(pid: u32, cmdline: &str, unimplemented: &[(&str, u64)]) -> String {
    let mut s = String::new();
    let info = json_str(&format!("pid={pid} cmd={cmdline}"));
    let _ = write!(s, "{{\"engine\":\"rust\",\"info\":{info},\"api\":\"gl\",\"profile\":\"rust\",\"unimplemented\":{{");
    for (i, (name, n)) in unimplemented.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{}:{n}", json_str(name));
    }
    s.push_str("}}\n");
    s
}

fn write_stats() {
    let Some(dir) = std::env::var_os("TWILIGHT_STATS_DIR").filter(|d| !d.is_empty()) else {
        return;
    };
    let pid = std::process::id();
    let cmdline = std::fs::read("/proc/self/cmdline")
        .map(|b| String::from_utf8_lossy(&b).replace('\0', " ").trim_end().to_string())
        .unwrap_or_default();
    let line = record(pid, &cmdline, &gl_api::runtime::unimplemented_calls());
    let path = std::path::Path::new(&dir).join(format!("stats-rust-{pid}.jsonl"));
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_is_one_json_line() {
        let r = record(42, "a \"b\"", &[("glFoo", 3), ("glBar", 1)]);
        assert_eq!(
            r,
            "{\"engine\":\"rust\",\"info\":\"pid=42 cmd=a \\\"b\\\"\",\"api\":\"gl\",\"profile\":\"rust\",\"unimplemented\":{\"glFoo\":3,\"glBar\":1}}\n"
        );
        assert_eq!(r.matches('\n').count(), 1);
    }
}
