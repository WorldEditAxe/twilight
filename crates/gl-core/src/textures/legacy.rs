//! Compatibility profile texture state that acts on writes: `GL_GENERATE_MIPMAP` (port of `legacyLevelChanged` of
//! `src/gl/compat/legacy-textures.ts`).

use super::{is_cube_face, TexRef};
use crate::enums::*;
use crate::Context;

impl Context {
    /// `GL_GENERATE_MIPMAP`: a write to the base level image (`glTexImage*`, `glTexSubImage*`, `glCompressedTex(Sub)Image*`,
    /// `glCopyTex(Sub)Image*`)
    /// regenerates the mipmap levels above it; errors are ignored. `r` names the texture the command wrote
    /// (cube face targets resolve to the cube map). Called by the upload commands of this module; the one caller
    /// outside it is `copy_from_framebuffer` (`framebuffers/copy_tex.rs`), after a successful copy.
    pub(crate) fn legacy_level_changed(&mut self, r: TexRef, level: i32) {
        if !self.is_compat() || level < 0 {
            return;
        }
        let r = match r {
            TexRef::Bound(t) if is_cube_face(t) => TexRef::Bound(GL_TEXTURE_CUBE_MAP),
            TexRef::Unit(u, t) if is_cube_face(t) => TexRef::Unit(u, GL_TEXTURE_CUBE_MAP),
            other => other,
        };
        let regenerate = self
            .with_texture(r, "GL_GENERATE_MIPMAP", |ctx, tex| {
                let Some(info) = tex.format.filter(|_| tex.gpu.is_some()) else { return Ok(false) };
                // Compressed images too (GL 4.6 8.14.5: any 8.5 - 8.7 specification command), where glGenerateMipmap
                // builds their levels on the CPU (S3TC / RGTC / BPTC / FXT1).
                if !tex.params.generate_mipmap || level != tex.params.base_level || (info.compressed.is_some() && !ctx.cpu_mipmappable(tex)) {
                    return Ok(false);
                }
                if matches!(tex.target, GL_TEXTURE_RECTANGLE | GL_TEXTURE_BUFFER) || tex.samples > 1 {
                    return Ok(false);
                }
                // A cube map regenerates once its faces are all defined (glGenerateMipmap checks cube completeness).
                let l = level as u32;
                if tex.target == GL_TEXTURE_CUBE_MAP && (0..6).any(|f| !tex.cube_faces.get(&(l * 6 + f)).is_some_and(|fi| fi.width > 0)) {
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap_or(false);
        if regenerate {
            let _ = self.generate_mipmap(r);
        }
    }
}
