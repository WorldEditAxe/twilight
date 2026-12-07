//! Progress traces of shader compilation and module building, for debugging a native run. Off unless
//! `TWILIGHT_TRACE` is set (as `TWILIGHT_LOG_ERRORS` switches on the error log): a program that links a shader
//! per frame would otherwise write three lines to stderr for each stage.

/// Whether `TWILIGHT_TRACE` is set (read once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_TRACE").is_some_and(|v| !v.is_empty() && v != "0"))
}
