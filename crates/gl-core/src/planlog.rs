//! `TWILIGHT_PLAN_LOG=1`: how the draws of a program use the replay of the last draw's plan, printed on stderr every 5 s: the
//! draws replayed and prepared in full, why a draw left no plan for the next one, and the commands that dropped a plan.
//! A diagnostic for the draw fast path (what a wider replay would have to keep).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Default)]
struct Log {
    replayed: u64,
    templated: u64,
    full: u64,
    no_plan: HashMap<&'static str, u64>,
    template: HashMap<&'static str, u64>,
    gen_by: HashMap<&'static str, u64>,
    dropped_by: HashMap<&'static str, u64>,
    last: Option<Instant>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_PLAN_LOG").is_some_and(|v| v != "0"))
}

fn with(f: impl FnOnce(&mut Log)) {
    let mut g = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let log = g.get_or_insert_with(Log::default);
    f(log);
    let now = Instant::now();
    if now.duration_since(*log.last.get_or_insert(now)).as_secs() >= 5 {
        log.last = Some(now);
        let top = |m: &mut HashMap<&'static str, u64>| {
            let mut v: Vec<_> = m.drain().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter().take(12).map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")
        };
        eprintln!(
            "Twilight: draw plans in the last 5 s: replayed {} templated {} full {} | no plan: {} | dropped by: {} | template lookups: {} | generation moved by: {}",
            std::mem::take(&mut log.replayed),
            std::mem::take(&mut log.templated),
            std::mem::take(&mut log.full),
            top(&mut log.no_plan),
            top(&mut log.dropped_by),
            top(&mut log.template),
            top(&mut log.gen_by)
        );
    }
}

pub(crate) fn replayed() {
    with(|l| l.replayed += 1);
}

pub(crate) fn full() {
    with(|l| l.full += 1);
}

pub(crate) fn no_plan(reason: &'static str) {
    with(|l| *l.no_plan.entry(reason).or_default() += 1);
}

pub(crate) fn dropped_by(command: &'static str) {
    with(|l| *l.dropped_by.entry(command).or_default() += 1);
}

/// A draw command answered by the replay of the last plan (`result`: its outcome).
pub(crate) fn note_replay(result: &crate::GlResult<()>) {
    if on() && result.is_ok() {
        replayed();
    }
}

impl crate::Context {
    /// Called by the dispatcher at the start of a command that moves the state generation of the draw templates.
    #[inline]
    pub fn note_template_breaking_command(&self, name: &'static str) {
        if on() {
            with(|l| *l.gen_by.entry(name).or_default() += 1);
        }
    }

    /// Called by the dispatcher at the start of a command that does not keep the draw plan: counts it when it drops one.
    #[inline]
    pub fn note_plan_dropping_command(&self, name: &'static str) {
        if on() && self.draw.single_plan.is_some() {
            dropped_by(name);
        }
    }
}

/// A draw command answered by a draw template.
pub(crate) fn note_template() {
    if on() {
        with(|l| l.templated += 1);
    }
}

/// The outcome of a draw command's template lookup (`hit`, `miss`, or why the draw has none).
pub(crate) fn template_lookup(outcome: &'static str) {
    if on() {
        with(|l| *l.template.entry(outcome).or_default() += 1);
    }
}

/// Missing template keys, one in 20011 (40 of them): what changes between draws.
/// (With the state fingerprint the key holds the hash of, `fp`.)
pub(crate) fn sample_key(key: &[u32], fp: &[u32]) {
    if !on() {
        return;
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if (n % 20011 == 0 && n / 20011 < 40) || (300_000..300_300).contains(&n) {
        eprintln!("Twilight: template miss key {key:?} state {fp:?}");
    }
}

/// The state generation of the draw templates moved inside a command (what moved it).
pub(crate) fn internal_move(what: &'static str) {
    if on() {
        with(|l| *l.gen_by.entry(what).or_default() += 1);
    }
}

/// The depths of a draw a template is not made of for its nesting (printed for the first 20).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_depths(api: u32, draw: u32, legacy: u32, overridden: bool, internal: u32, raster: Option<String>, split: Option<u32>, stencil_split: bool) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if on() && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        eprintln!("Twilight: template nesting: api {api} draw {draw} legacy {legacy} override {overridden} internal {internal} split {split:?} stencil split {stencil_split} raster {raster:?}");
    }
}
