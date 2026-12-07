//! Texture priorities and residency of the compatibility profile (`glPrioritizeTextures`, `glAreTexturesResident`;
//! port of `src/gl/compat/legacy-textures.ts`). The `GL_TEXTURE_PRIORITY` / `GL_GENERATE_MIPMAP` parameters are
//! `textures/params.rs`; `GL_GENERATE_MIPMAP` regeneration is `textures/legacy.rs`.

use super::pixel_transfer::clamp01;
use crate::{Context, GlError, GlResult};

impl Context {
    /// `glPrioritizeTextures`: names that are not textures are ignored.
    pub fn prioritize_textures(&mut self, textures: &[u32], priorities: &[f32]) -> GlResult<()> {
        self.compat_only("glPrioritizeTextures")?;
        let share = self.share_ref();
        let mut t = share.lock();
        for (&name, &p) in textures.iter().zip(priorities) {
            if name == 0 {
                continue;
            }
            if let Some(tex) = t.textures.get_mut(name) {
                tex.params.priority = Some(clamp01(f64::from(p)) as f32);
            }
        }
        Ok(())
    }

    /// `glAreTexturesResident`: all textures are resident (`GL_TRUE`, without touching the residences array);
    /// `GL_INVALID_VALUE` for a name that is not a texture.
    pub fn are_textures_resident(&mut self, textures: &[u32]) -> GlResult<bool> {
        self.compat_only("glAreTexturesResident")?;
        for &name in textures {
            if name == 0 || !self.is_texture(name) {
                return Err(GlError::invalid_value("glAreTexturesResident: invalid texture name"));
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::enums::*;
    use crate::textures::TexRef;
    use crate::Profile;

    #[test]
    fn priorities_and_residency() {
        let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        let names = c.gen_textures(2).unwrap();
        for &n in &names {
            c.bind_texture(GL_TEXTURE_2D, n).unwrap();
        }
        assert_eq!(c.are_textures_resident(&names), Ok(true));
        c.prioritize_textures(&[names[0], 0, 9999], &[2.0, 0.5, 0.5]).unwrap();
        let p = |c: &mut Context, n| c.with_texture(TexRef::Named(n), "t", |_, t| Ok(t.params.priority)).unwrap();
        assert_eq!(p(&mut c, names[0]), Some(1.0));
        assert_eq!(p(&mut c, names[1]), None);
        assert_eq!(c.are_textures_resident(&[names[0], 0]).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.are_textures_resident(&[12345]).unwrap_err().code, GL_INVALID_VALUE);
        let (mut core, _) = test_context();
        assert_eq!(core.prioritize_textures(&[], &[]).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(core.are_textures_resident(&[]).unwrap_err().code, GL_INVALID_OPERATION);
    }
}
