//! The texture part of `glPushAttrib(GL_TEXTURE_BIT)`: the active unit, the texture bindings of every unit and the
//! parameters of the bound textures (TS `registerCoreAttribGroups`, `GL_TEXTURE_BIT` group).

use super::object::TextureParams;
use super::{MAX_TEXTURE_UNITS, TARGETS};
use crate::types::GLenum;
use crate::Context;

/// Saved texture bindings and parameters.
#[derive(Clone, Debug)]
pub(crate) struct TextureAttrib {
    active: usize,
    /// Per unit, the texture name bound to each of [`TARGETS`].
    bound: Vec<[u32; TARGETS.len()]>,
    /// The parameters of every bound texture: (name, target of the binding, parameters).
    params: Vec<(u32, GLenum, TextureParams)>,
}

impl Context {
    /// Saves the texture state of `GL_TEXTURE_BIT`.
    pub(crate) fn save_texture_attrib(&self) -> TextureAttrib {
        let t = &self.textures;
        let bound: Vec<[u32; TARGETS.len()]> = (0..MAX_TEXTURE_UNITS)
            .map(|u| {
                let mut b = [0; TARGETS.len()];
                for (i, &target) in TARGETS.iter().enumerate() {
                    b[i] = t.bound_name(u, target);
                }
                b
            })
            .collect();
        let mut params: Vec<(u32, GLenum, TextureParams)> = Vec::new();
        let share = self.share.lock();
        for b in &bound {
            for (i, &name) in b.iter().enumerate() {
                let target = TARGETS[i];
                if params.iter().any(|(n, tg, _)| *n == name && (name != 0 || *tg == target)) {
                    continue;
                }
                let found = if name == 0 { t.defaults.get(&target) } else { share.textures.get(name) };
                if let Some(tex) = found {
                    params.push((name, target, tex.params.clone()));
                }
            }
        }
        TextureAttrib { active: t.active, bound, params }
    }

    /// Restores [`Context::save_texture_attrib`] (a texture deleted since reads as unbound again).
    pub(crate) fn restore_texture_attrib(&mut self, s: TextureAttrib) {
        self.textures.active = s.active;
        {
            let share = self.share.lock();
            for (u, b) in s.bound.iter().enumerate() {
                for (i, &name) in b.iter().enumerate() {
                    let live = name == 0 || share.textures.get(name).is_some();
                    self.textures.set_bound(u, TARGETS[i], if live { name } else { 0 });
                }
            }
        }
        for (name, target, p) in s.params {
            if name == 0 {
                if let Some(t) = self.textures.defaults.get_mut(&target) {
                    t.params = p;
                }
            } else if let Some(t) = self.share.lock().textures.get_mut(name) {
                t.params = p;
            }
        }
    }
}
