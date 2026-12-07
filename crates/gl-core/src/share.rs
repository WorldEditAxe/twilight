//! The object tables shared between the contexts of a share group.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use gpu::TextureId;

use crate::buffers::Buffer;
use crate::framebuffers::Renderbuffer;
use crate::samplers::Sampler;
use crate::sync::Sync;
use crate::textures::Texture;
use crate::programs::ShaderOrProgram;
use crate::ObjectTable;

/// The shared tables.
///
/// Locking pattern: commands that also record GPU work clone the `Arc` first, so the guard borrows the local
/// clone and not `self`: `let share = self.share_ref(); let mut t = share.lock(); self.stream.command(..);`.
/// Never call another method that locks the share group while holding the guard (a second guard on one thread panics).
#[derive(Default, Debug)]
pub struct ShareTables {
    /// Compatibility display-list names and compiled commands.
    pub display_lists: crate::compat::display_lists::Lists,
    pub buffers: ObjectTable<Buffer>,
    pub textures: ObjectTable<Texture>,
    pub renderbuffers: ObjectTable<Renderbuffer>,
    pub samplers: ObjectTable<Sampler>,
    /// Shader and program objects share one name space (GL 4.6 section 7.1): `glIsShader(program)` is false,
    /// `glAttachShader(program, program)` is INVALID_OPERATION.
    pub shaders_and_programs: ObjectTable<ShaderOrProgram>,
    pub syncs: ObjectTable<Sync>,
    /// ARB_vertex_program / ARB_fragment_program objects (TS `arbPrograms`; `compat/arb_program.rs`).
    pub arb_programs: std::collections::BTreeMap<u32, crate::compat::ArbProgramObject>,
    /// ATI_fragment_shader shaders (TS `atiShaders`; `compat/ati.rs`).
    pub ati_shaders: std::collections::BTreeMap<u32, gl_shader::arbprogram::AtiShader>,
    /// Deleted renderbuffers / textures that a framebuffer of the deleting context still has attached: GL keeps them
    /// alive until they are detached (GL 4.6 section 5.1.2). Only attachment lookups see them.
    pub zombie_renderbuffers: HashMap<u32, Renderbuffer>,
    pub zombie_textures: HashMap<u32, Texture>,
    /// Zombies are keyed by an internal name (the deleted name can be reused at once: ES binds ungenerated names);
    /// the original GL name of each, for attachment queries.
    pub zombie_origin: HashMap<u32, u32>,
    zombie_next: u32,
    /// How many texture objects (live or deleted-but-attached) share each GPU texture (`glTextureView`).
    pub(crate) texture_refs: TextureRefs,
}

/// Reference counts of GPU textures that more than one texture object uses. A GPU texture without an entry has
/// one user (its owner), so only views cost memory. Interior mutability: callers hold the tables by shared
/// reference while a deleted texture is released.
#[derive(Default, Debug)]
pub(crate) struct TextureRefs(Mutex<HashMap<TextureId, u32>>);

impl TextureRefs {
    /// A texture view starts using `gpu`.
    pub(crate) fn add_user(&self, gpu: TextureId) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()).entry(gpu).or_insert(1) += 1;
    }

    /// The storage `old` was replaced by the GPU texture `new` (emulated multisample conversion): its users follow.
    pub(crate) fn rekey(&self, old: TextureId, new: TextureId) {
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = m.remove(&old) {
            m.insert(new, n);
        }
    }

    /// A user of `gpu` goes away; true when it was the last one (the GPU texture must then be released).
    pub(crate) fn release_user(&self, gpu: TextureId) -> bool {
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match m.get(&gpu).copied().unwrap_or(1) {
            0 | 1 => {
                m.remove(&gpu);
                true
            }
            n => {
                m.insert(gpu, n - 1);
                false
            }
        }
    }

    /// The number of users of `gpu`.
    #[cfg(test)]
    pub(crate) fn users(&self, gpu: TextureId) -> u32 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).get(&gpu).copied().unwrap_or(1)
    }
}

impl ShareTables {
    /// Whether some of the linked programs `progs` has a bindless table slot (a sampler or image in a unit from
    /// `BINDLESS_UNIT_BASE`).
    pub(crate) fn any_program_bindless(&self, progs: &[u32]) -> bool {
        progs.iter().any(|&p| self.program_opt(p).and_then(|p| p.draw_facts()).is_some_and(|f| f.bindless))
    }

    /// A fresh internal name for a deleted object that stays alive (attached to a framebuffer) under `name`.
    pub(crate) fn new_zombie_key(&mut self, name: u32) -> u32 {
        self.zombie_next += 1;
        let key = 0xF000_0000u32.wrapping_add(self.zombie_next);
        self.zombie_origin.insert(key, name);
        key
    }

    /// The renderbuffer a framebuffer attachment names: live, or deleted but still attached.
    pub(crate) fn attached_renderbuffer(&self, name: u32) -> Option<&Renderbuffer> {
        self.renderbuffers.get(name).or_else(|| self.zombie_renderbuffers.get(&name))
    }

    pub(crate) fn attached_renderbuffer_mut(&mut self, name: u32) -> Option<&mut Renderbuffer> {
        match self.renderbuffers.get_mut(name) {
            Some(r) => Some(r),
            None => self.zombie_renderbuffers.get_mut(&name),
        }
    }

    /// The texture a framebuffer attachment names: live, or deleted but still attached.
    pub(crate) fn attached_texture(&self, name: u32) -> Option<&Texture> {
        self.textures.get(name).or_else(|| self.zombie_textures.get(&name))
    }

    pub(crate) fn attached_texture_mut(&mut self, name: u32) -> Option<&mut Texture> {
        match self.textures.get_mut(name) {
            Some(t) => Some(t),
            None => self.zombie_textures.get_mut(&name),
        }
    }
}

/// What contexts created with the same share context have in common.
#[derive(Default, Debug)]
pub struct ShareGroup {
    tables: crate::tables_lock::TablesLock<ShareTables>,
    contexts_created: AtomicUsize,
    /// Bumped at the start and end of every GL command (of any context of the group) that may change whether a
    /// framebuffer is complete: framebuffer statuses cached under a value are valid while it stays the same.
    fb_epoch: AtomicU64,
    /// Moved by a command of any context of the group that may change what a draw template of another depends on
    /// (with several contexts: see `Context::move_template_gen`).
    template_gen: AtomicU64,
    /// EGL image siblings of the group's textures and renderbuffers (the objects are shared, so are their siblings).
    egl: Mutex<crate::external::egl_image::EglState>,
    /// A buffer of the group was given immutable storage (`glBufferStorage`).
    ever_immutable: std::sync::atomic::AtomicBool,
}

impl ShareGroup {
    pub(crate) fn context_created(&self) {
        self.contexts_created.fetch_add(1, Ordering::Relaxed);
    }

    /// Once shared, resources may have changed in another context even if that context was since destroyed.
    pub(crate) fn has_shared_contexts(&self) -> bool {
        self.contexts_created.load(Ordering::Relaxed) > 1
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn note_immutable_buffer(&self) {
        self.ever_immutable.store(true, Ordering::Relaxed);
    }

    pub(crate) fn ever_immutable_buffer(&self) -> bool {
        self.ever_immutable.load(Ordering::Relaxed)
    }

    /// See `fb_epoch`.
    pub(crate) fn fb_epoch(&self) -> u64 {
        self.fb_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn template_gen(&self) -> u64 {
        self.template_gen.load(Ordering::Acquire)
    }

    pub(crate) fn bump_template_gen(&self) {
        self.template_gen.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn bump_fb_epoch(&self) {
        self.fb_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Locks the EGL image sibling state (a leaf lock: never take the tables' lock while holding it).
    pub(crate) fn egl(&self) -> MutexGuard<'_, crate::external::egl_image::EglState> {
        self.egl.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The start of a GL command of a context of the group on this thread (`sticky`: the context is the group's only
    /// one: the tables it locks stay locked until the end of the command, see `tables_lock`).
    pub(crate) fn begin_command(&self, sticky: bool) {
        self.tables.begin_command(sticky);
    }

    /// The end of a GL command of a context of the group on this thread.
    pub(crate) fn end_command(&self) {
        self.tables.end_command();
    }

    /// Locks the tables (within a GL command of an unshared context they stay locked until its end: see
    /// `tables_lock`).
    pub fn lock(&self) -> crate::tables_lock::TablesGuard<'_, ShareTables> {
        self.tables.lock()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_and_recover_from_poison() {
        let g = std::sync::Arc::new(ShareGroup::new());
        assert_eq!(g.lock().buffers.gen_names(1), vec![1]);
        let g2 = g.clone();
        let _ = std::thread::spawn(move || {
            let _l = g2.lock();
            panic!("poison");
        })
        .join();
        assert_eq!(g.lock().buffers.gen_names(1), vec![2]);
    }
}
