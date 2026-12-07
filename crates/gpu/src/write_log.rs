//! Which textures commands write, for a driver that keeps copies of their texels elsewhere and has to know when they go stale. Off (and
//! free) until the first such copy is made.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::fx::FxHashMap;
use crate::{TextureId, TextureViewId};

static ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct Log {
    textures: Vec<TextureId>,
    /// A write through a view whose texture is not known: anything may have changed.
    unknown: bool,
    views: Option<FxHashMap<TextureViewId, TextureId>>,
}

static LOG: Mutex<Log> = Mutex::new(Log { textures: Vec::new(), unknown: false, views: None });

fn log() -> std::sync::MutexGuard<'static, Log> {
    LOG.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn activate() {
    ACTIVE.store(true, Ordering::Relaxed);
}

pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// `view` is a view of `texture`. (Called as views are made, whether or not the log is active: a view made before it was has to be known.)
pub fn note_view(view: TextureViewId, texture: TextureId) {
    log().views.get_or_insert_with(FxHashMap::default).insert(view, texture);
}

pub fn note_texture(texture: TextureId) {
    if active() {
        log().textures.push(texture);
    }
}

/// A render pass writes `view`.
pub fn note_attachment(view: TextureViewId) {
    if active() {
        let mut l = log();
        match l.views.as_ref().and_then(|m| m.get(&view)).copied() {
            Some(t) => l.textures.push(t),
            None => l.unknown = true,
        }
    }
}

/// What was written since the last call: the textures, and whether something else may have been.
pub fn take() -> (Vec<TextureId>, bool) {
    let mut l = log();
    let unknown = std::mem::take(&mut l.unknown);
    (std::mem::take(&mut l.textures), unknown)
}
