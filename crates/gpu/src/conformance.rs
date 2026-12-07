//! The conformance level (`TWILIGHT_CONFORMANCE=full|fast|unsafe`), read once per process by every layer.
//!
//! * [`Conformance::Full`] (the default): everything that is implemented is advertised and exact.
//! * [`Conformance::Fast`]: the extensions and features that are very hard to emulate (the ones that make Twilight build extra
//!   passes, pull vertices, rewrite draws or keep per-draw state for them) are **not advertised**: nothing reports support for
//!   them, so programs see an implementation without them and take their fallbacks. The lists are in `vk-core`
//!   (`conformance.rs`) and `gl-core` (`strings.rs`); core features of the versions Twilight reports stay (geometry and
//!   tessellation shaders, YCbCr conversion, ...).
//! * [`Conformance::Unsafe`]: advertises what `fast` does and takes shortcuts that can hurt correctness but stay inside what
//!   WebGPU supports: the emulation that goes beyond WebGPU's own rules is not made (the exact robustness of VK_EXT_robustness2
//!   is WebGPU's clamping), which holds in the browser too. Only what the WebGPU specification allows: no shortcut that a browser
//!   would not have (no Dawn toggles beyond the spec). The layers above list their shortcuts under [`Conformance::shortcuts`].
//!   Never for conformance runs.
//!
//! The level is a property of the process, as the other `TWILIGHT_*` variables are. An embedder that wants another level sets it
//! before the first context or instance with [`Conformance::set`].

use std::sync::OnceLock;

/// How much of the API is emulated exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Conformance {
    #[default]
    Full,
    Fast,
    Unsafe,
}

static LEVEL: OnceLock<Conformance> = OnceLock::new();

impl Conformance {
    /// The level of this process: what [`Conformance::set`] gave, else `TWILIGHT_CONFORMANCE` (`full`, `fast` or `unsafe`,
    /// case-insensitive; anything else is `full` with a warning on stderr), else `full`.
    pub fn get() -> Conformance {
        *LEVEL.get_or_init(|| match std::env::var("TWILIGHT_CONFORMANCE") {
            Ok(v) if !v.trim().is_empty() => Conformance::parse(&v).unwrap_or_else(|| {
                eprintln!("Twilight: TWILIGHT_CONFORMANCE={v:?} is not full, fast or unsafe: using full");
                Conformance::Full
            }),
            _ => Conformance::Full,
        })
    }

    /// Sets the level of this process; `false` when it was already read (or set), which keeps its value.
    pub fn set(level: Conformance) -> bool {
        LEVEL.set(level).is_ok()
    }

    /// `full`, `fast` or `unsafe` (case-insensitive).
    pub fn parse(s: &str) -> Option<Conformance> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Some(Conformance::Full),
            "fast" => Some(Conformance::Fast),
            "unsafe" => Some(Conformance::Unsafe),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Conformance::Full => "full",
            Conformance::Fast => "fast",
            Conformance::Unsafe => "unsafe",
        }
    }

    /// Whether the extensions and features that are very hard to emulate are left out of what is advertised (`fast`, `unsafe`).
    pub fn drops_hard_extensions(self) -> bool {
        self != Conformance::Full
    }

    /// Whether the correctness shortcuts are taken (`unsafe`).
    pub fn shortcuts(self) -> bool {
        self == Conformance::Unsafe
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_parse_and_order() {
        assert_eq!(Conformance::parse(" Fast "), Some(Conformance::Fast));
        assert_eq!(Conformance::parse("UNSAFE"), Some(Conformance::Unsafe));
        assert_eq!(Conformance::parse("full"), Some(Conformance::Full));
        assert_eq!(Conformance::parse("quick"), None);
        assert!(Conformance::Full < Conformance::Fast && Conformance::Fast < Conformance::Unsafe);
        assert!(!Conformance::Full.drops_hard_extensions() && Conformance::Fast.drops_hard_extensions());
        assert!(!Conformance::Fast.shortcuts() && Conformance::Unsafe.shortcuts());
        assert_eq!(Conformance::default(), Conformance::Full);
    }
}
