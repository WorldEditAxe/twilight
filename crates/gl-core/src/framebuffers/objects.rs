//! Framebuffer objects: names, binding and attachments (port of `src/gl/framebuffers/objects.ts`).

use super::{Attachment, Framebuffer, MAX_DRAW_BUFFERS};
use crate::enums::*;
use crate::textures::{cube_face_index, is_cube_face};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Which entry point attaches a texture: it decides the extra validation and the error of a missing texture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TexAttach {
    /// `glFramebufferTexture`, `glNamedFramebufferTexture`.
    Texture,
    /// `glFramebufferTexture1D`.
    Tex1D,
    /// `glFramebufferTexture2D`.
    Tex2D,
    /// `glFramebufferTexture3D`.
    Tex3D,
    /// `glFramebufferTextureLayer`, `glNamedFramebufferTextureLayer`.
    Layer,
    /// `glFramebufferTextureMultiviewOVR` (OVR_multiview): layers `layer .. layer + n` of a 2D array texture, one
    /// per view (see `multiview.rs`).
    Multiview(u32),
}

impl Context {
    /// `glGenFramebuffers`.
    pub fn gen_framebuffers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        self.new_framebuffers(n, false, "glGenFramebuffers")
    }

    /// `glCreateFramebuffers`.
    pub fn create_framebuffers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        self.new_framebuffers(n, true, "glCreateFramebuffers")
    }

    fn new_framebuffers(&mut self, n: i32, bound: bool, cmd: &str) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value(format!("{cmd}: n < 0")))?;
        let names = self.framebuffers.objects.gen_names(n);
        for &name in &names {
            let mut f = Framebuffer::new(name);
            f.ever_bound = bound;
            self.framebuffers.objects.insert(name, f);
        }
        Ok(names)
    }

    /// `glDeleteFramebuffers`: a deleted bound framebuffer is unbound.
    pub fn delete_framebuffers(&mut self, names: &[u32]) {
        for &name in names.iter().filter(|&&n| n != 0) {
            if self.framebuffers.objects.remove(name).is_none() {
                continue;
            }
            if self.framebuffers.draw == name {
                self.framebuffers.draw = 0;
            }
            if self.framebuffers.read == name {
                self.framebuffers.read = 0;
            }
        }
        self.sweep_zombies();
    }

    /// `glIsFramebuffer`: true for names bound at least once.
    pub fn is_framebuffer(&self, name: u32) -> bool {
        self.framebuffers.objects.get(name).is_some_and(|f| f.ever_bound)
    }

    /// `glBindFramebuffer`. As the TS, an unknown name is reported before an invalid target (and the name's
    /// framebuffer counts as bound either way).
    pub fn bind_framebuffer(&mut self, target: GLenum, name: u32) -> GlResult<()> {
        if name != 0 {
            // Compatibility and ES: a name that was never generated creates the framebuffer.
            if self.legacy_formats() && !self.framebuffers.objects.is_name(name) {
                self.framebuffers.objects.insert(name, Framebuffer::new(name));
            }
            match self.framebuffers.objects.get_mut(name) {
                Some(f) => f.ever_bound = true,
                None => return Err(GlError::invalid_operation("glBindFramebuffer: invalid framebuffer name")),
            }
        }
        if !matches!(target, GL_FRAMEBUFFER | GL_DRAW_FRAMEBUFFER | GL_READ_FRAMEBUFFER) {
            return Err(GlError::invalid_enum("glBindFramebuffer: invalid target"));
        }
        // GL_QCOM_tiled_rendering: a change of the render target ends the tile.
        if (target != GL_READ_FRAMEBUFFER && name != self.framebuffers.draw) || (target != GL_DRAW_FRAMEBUFFER && name != self.framebuffers.read) {
            self.legacy_hints.end_tile();
        }
        if target != GL_READ_FRAMEBUFFER {
            self.framebuffers.draw = name;
        }
        if target != GL_DRAW_FRAMEBUFFER {
            self.framebuffers.read = name;
        }
        Ok(())
    }

    /// The framebuffer bound to `target` (`GL_FRAMEBUFFER` is the draw binding).
    pub(crate) fn fb_of_target(&self, target: GLenum, cmd: &str) -> GlResult<u32> {
        match target {
            GL_FRAMEBUFFER | GL_DRAW_FRAMEBUFFER => Ok(self.framebuffers.draw),
            GL_READ_FRAMEBUFFER => Ok(self.framebuffers.read),
            _ => Err(GlError::invalid_enum(format!("{cmd}: invalid target"))),
        }
    }

    /// The framebuffer a DSA command names (0: the default framebuffer).
    pub(crate) fn fb_of_name(&self, name: u32, cmd: &str) -> GlResult<u32> {
        if name == 0 || self.framebuffers.objects.is_object(name) {
            Ok(name)
        } else {
            Err(GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))
        }
    }

    /// Validates an attachment point of framebuffer `fb` (GL 4.6 sections 9.2.7 / 9.2.8).
    fn check_attachment_point(&self, fb: u32, attachment: GLenum, cmd: &str) -> GlResult<()> {
        if fb == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: cannot modify the default framebuffer")));
        }
        if (GL_COLOR_ATTACHMENT0..=GL_COLOR_ATTACHMENT0 + 31).contains(&attachment) {
            if attachment >= GL_COLOR_ATTACHMENT0 + self.max_color_attachments() {
                return Err(GlError::invalid_operation(format!("{cmd}: color attachment index >= GL_MAX_COLOR_ATTACHMENTS")));
            }
            return Ok(());
        }
        if matches!(attachment, GL_DEPTH_ATTACHMENT | GL_STENCIL_ATTACHMENT | GL_DEPTH_STENCIL_ATTACHMENT) {
            return Ok(());
        }
        Err(GlError::invalid_enum(format!("{cmd}: invalid attachment")))
    }

    fn set_attachment(&mut self, fb: u32, attachment: GLenum, a: Option<Attachment>) {
        // (The draw templates' key holds the draw framebuffer's attachments: see `draw_body::template_key`.)
        let Some(f) = self.framebuffers.objects.get_mut(fb) else { return };
        match attachment {
            GL_DEPTH_ATTACHMENT => f.depth = a,
            GL_STENCIL_ATTACHMENT => f.stencil = a,
            GL_DEPTH_STENCIL_ATTACHMENT => {
                f.depth = a;
                f.stencil = a;
            }
            p if p >= GL_COLOR_ATTACHMENT0 && ((p - GL_COLOR_ATTACHMENT0) as usize) < MAX_DRAW_BUFFERS => {
                f.color[(p - GL_COLOR_ATTACHMENT0) as usize] = a;
            }
            _ => {}
        }
        self.sweep_zombies();
    }

    /// Whether a framebuffer of this context has an attachment selected by `f`.
    pub(crate) fn attached_anywhere(&self, f: impl Fn(&Attachment) -> bool) -> bool {
        self.framebuffers.objects.iter().any(|(_, fb)| fb.attachments().any(|a| f(&a)))
    }

    /// Points the attachments of every framebuffer of this context that name texture / renderbuffer `from` at `to`.
    pub(crate) fn rekey_attachments(&mut self, texture: bool, from: u32, to: u32) {
        let names: Vec<u32> = self.framebuffers.objects.iter().map(|(n, _)| n).collect();
        for n in names {
            if let Some(fb) = self.framebuffers.objects.get_mut(n) {
                fb.rename_attachment(texture, from, to);
            }
        }
    }

    /// Releases the deleted renderbuffers / textures that no framebuffer has attached any more.
    pub(crate) fn sweep_zombies(&mut self) {
        let share = self.share_ref();
        let mut t = share.lock();
        if t.zombie_renderbuffers.is_empty() && t.zombie_textures.is_empty() {
            return;
        }
        let gone_rbs: Vec<u32> =
            t.zombie_renderbuffers.keys().copied().filter(|&n| !self.attached_anywhere(|a| matches!(a, Attachment::Renderbuffer { name } if *name == n))).collect();
        for n in gone_rbs {
            t.zombie_origin.remove(&n);
            if let Some(mut rb) = t.zombie_renderbuffers.remove(&n) {
                let shared = super::renderbuffers::gpu_shared(&t, &[], rb.gpu);
                rb.release(&mut self.stream, shared);
            }
        }
        let gone_texs: Vec<u32> =
            t.zombie_textures.keys().copied().filter(|&n| !self.attached_anywhere(|a| matches!(a, Attachment::Texture { name, .. } if *name == n))).collect();
        for n in gone_texs {
            t.zombie_origin.remove(&n);
            if let Some(tex) = t.zombie_textures.remove(&n) {
                self.release_deleted_texture(&t, tex);
            }
        }
    }

    /// Common part of `glFramebufferTexture*`: `textarget` is the texture target of `glFramebufferTexture{1D,2D,3D}`
    /// (0 otherwise); `layer` the layer / slice (`None`: `glFramebufferTexture`, layered for layered targets).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn framebuffer_texture(
        &mut self,
        fb: u32,
        attachment: GLenum,
        texture: u32,
        level: i32,
        layer: Option<i32>,
        textarget: GLenum,
        kind: TexAttach,
        msaa: u32,
        cmd: &str,
    ) -> GlResult<()> {
        match kind {
            TexAttach::Tex1D if textarget != GL_TEXTURE_1D => {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid texture target")))
            }
            TexAttach::Tex2D
                if !(matches!(textarget, GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE | GL_TEXTURE_2D_MULTISAMPLE) || is_cube_face(textarget)) =>
            {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid texture target")))
            }
            TexAttach::Tex3D if textarget != GL_TEXTURE_3D => {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid texture target")))
            }
            _ => {}
        }
        self.check_attachment_point(fb, attachment, cmd)?;
        if texture == 0 {
            self.set_attachment(fb, attachment, None);
            return Ok(());
        }
        let lim = self.tex_limits();
        let (es, native_es) = (self.is_es(), self.is_native_es());
        let attached = {
            let t = self.share.lock();
            // gl(Named)FramebufferTexture report a nonexistent texture name as INVALID_VALUE; the *Texture1D/2D/3D
            // and *TextureLayer commands report INVALID_OPERATION (GL 4.6 section 9.2.8).
            let Some(tex) = t.textures.get(texture).filter(|t| t.target != 0) else {
                let code = if t.textures.get(texture).is_none() && kind == TexAttach::Texture { GL_INVALID_VALUE } else { GL_INVALID_OPERATION };
                return Err(GlError { code, message: format!("{cmd}: invalid texture").into() });
            };
            let target = tex.target;
            if textarget != 0 && (if is_cube_face(textarget) { GL_TEXTURE_CUBE_MAP } else { textarget }) != target {
                return Err(GlError::invalid_operation(format!("{cmd}: texture target mismatch")));
            }
            if target == GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_operation(format!("{cmd}: buffer textures cannot be attached")));
            }
            let layer_targets = [
                GL_TEXTURE_3D,
                GL_TEXTURE_2D_ARRAY,
                GL_TEXTURE_1D_ARRAY,
                GL_TEXTURE_CUBE_MAP_ARRAY,
                GL_TEXTURE_2D_MULTISAMPLE_ARRAY,
                GL_TEXTURE_CUBE_MAP,
            ];
            if kind == TexAttach::Layer && !layer_targets.contains(&target) {
                return Err(GlError::invalid_operation(format!("{cmd}: texture is not a 3D, array or cube map texture")));
            }
            if matches!(kind, TexAttach::Multiview(_)) && target != GL_TEXTURE_2D_ARRAY {
                return Err(GlError::invalid_operation(format!("{cmd}: texture is not a 2D array texture")));
            }
            let max_size = if target == GL_TEXTURE_3D { lim.dim_3d } else { lim.dim_2d };
            let single_level = matches!(target, GL_TEXTURE_RECTANGLE | GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
            if level < 0 || level as u32 > max_size.max(1).ilog2() || (single_level && level != 0) {
                return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
            }
            // Immutable-format textures: only their levels (ES 3.0 accepts any level of the 1D / 2D / 3D commands
            // and makes the attachment incomplete instead; glFramebufferTexture only takes the immutable levels).
            if tex.immutable && (!es || (native_es && kind == TexAttach::Texture)) && !single_level {
                let n = tex.view_of.map_or(tex.immutable_levels, |v| v.num_levels);
                if level as u32 >= n {
                    return Err(GlError::invalid_value(format!("{cmd}: level {level} is not a level of the immutable texture")));
                }
            }
            if matches!(kind, TexAttach::Layer | TexAttach::Multiview(_)) {
                let l = layer.unwrap_or(0);
                let max_layers = match target {
                    GL_TEXTURE_3D => lim.dim_3d,
                    GL_TEXTURE_CUBE_MAP => 6,
                    GL_TEXTURE_CUBE_MAP_ARRAY => lim.layers / 6 * 6,
                    _ => lim.layers,
                };
                if l < 0 || l as u32 >= max_layers {
                    return Err(GlError::invalid_value(format!("{cmd}: invalid layer")));
                }
            }
            // `glFramebufferTexture` attaches every layer of a layered target; 3D slices and cube faces of the
            // 1D / 2D / 3D commands are single layers.
            let layered = kind == TexAttach::Texture && layer_targets.contains(&target);
            let mut l = layer.unwrap_or(0).max(0) as u32;
            if textarget != 0 && is_cube_face(textarget) {
                l = cube_face_index(textarget);
            }
            let views = if let TexAttach::Multiview(n) = kind { n } else { 0 };
            // EXT_multisampled_render_to_texture: only a single-sample 2D (or cube face) image can get the implicit
            // multisample buffer.
            if msaa > 0 && crate::textures::is_multisample_target(target) {
                return Err(GlError::invalid_operation(format!("{cmd}: a multisample texture cannot be rendered to with implicit multisampling")));
            }
            Attachment::Texture { name: texture, level: level as u32, layer: if layered { None } else { Some(l) }, views, msaa }
        };
        self.set_attachment(fb, attachment, Some(attached));
        Ok(())
    }

    /// Common part of `glFramebufferRenderbuffer`.
    pub(crate) fn framebuffer_renderbuffer(&mut self, fb: u32, attachment: GLenum, rbtarget: GLenum, renderbuffer: u32, cmd: &str) -> GlResult<()> {
        if rbtarget != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid renderbuffer target")));
        }
        self.check_attachment_point(fb, attachment, cmd)?;
        if renderbuffer == 0 {
            self.set_attachment(fb, attachment, None);
            return Ok(());
        }
        // A generated name is a renderbuffer object only once bound (GL 4.6 section 9.2.4).
        if !self.share.lock().renderbuffers.get(renderbuffer).is_some_and(|r| r.ever_bound) {
            return Err(GlError::invalid_operation(format!("{cmd}: invalid renderbuffer")));
        }
        self.set_attachment(fb, attachment, Some(Attachment::Renderbuffer { name: renderbuffer }));
        Ok(())
    }

    /// `glFramebufferTexture`, `1D`, `2D`, `3D` and `Layer` on the framebuffer bound to `target`.
    #[allow(clippy::too_many_arguments)]
    pub fn framebuffer_texture_target(
        &mut self,
        target: GLenum,
        attachment: GLenum,
        textarget: GLenum,
        texture: u32,
        level: i32,
        layer: Option<i32>,
        kind: TexAttach,
        cmd: &str,
    ) -> GlResult<()> {
        self.framebuffer_texture_target_ms(target, attachment, textarget, texture, level, layer, kind, 0, cmd)
    }

    /// `glFramebufferTexture2DMultisampleEXT` / `IMG` (EXT_multisampled_render_to_texture): as `glFramebufferTexture2D`,
    /// with an implicit multisample buffer of `samples` samples (0: none). The engine renders the image
    /// single-sampled (the extension lets the implicit buffer be discarded on resolve); the count is what
    /// `GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT` reports and completeness compares.
    pub fn framebuffer_texture_2d_multisample(&mut self, target: GLenum, attachment: GLenum, textarget: GLenum, texture: u32, level: i32, samples: i32) -> GlResult<()> {
        let cmd = "glFramebufferTexture2DMultisampleEXT";
        if samples < 0 || samples as u32 > super::renderbuffers::MAX_SAMPLES {
            return Err(GlError::invalid_value(format!("{cmd}: samples exceeds GL_MAX_SAMPLES_EXT")));
        }
        let msaa = if samples == 0 { 0 } else { super::renderbuffers::round_sample_count(samples as u32).max(1) };
        self.framebuffer_texture_target_ms(target, attachment, textarget, texture, level, Some(0), TexAttach::Tex2D, msaa, cmd)
    }

    /// `framebuffer_texture_target` with the implicit multisample count of the attachment.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn framebuffer_texture_target_ms(
        &mut self,
        target: GLenum,
        attachment: GLenum,
        textarget: GLenum,
        texture: u32,
        level: i32,
        layer: Option<i32>,
        kind: TexAttach,
        msaa: u32,
        cmd: &str,
    ) -> GlResult<()> {
        let fb = self.fb_of_target(target, cmd)?;
        // OES_texture_3D (OpenGL ES): a textarget other than TEXTURE_3D, or not matching the texture, is
        // INVALID_OPERATION.
        if self.is_native_es() && kind == TexAttach::Tex3D {
            let other = texture != 0 && self.share.lock().textures.get(texture).is_some_and(|t| t.target != 0 && t.target != GL_TEXTURE_3D);
            if textarget != GL_TEXTURE_3D || other {
                return Err(GlError::invalid_operation(format!("{cmd}: textarget is not TEXTURE_3D or does not match the texture")));
            }
        }
        self.framebuffer_texture(fb, attachment, texture, level, layer, textarget, kind, msaa, cmd)
    }

    /// `glNamedFramebufferTexture`,`glNamedFramebufferTextureLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn named_framebuffer_texture(&mut self, framebuffer: u32, attachment: GLenum, texture: u32, level: i32, layer: Option<i32>, kind: TexAttach, cmd: &str) -> GlResult<()> {
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.framebuffer_texture(fb, attachment, texture, level, layer, 0, kind, 0, cmd)
    }

    /// `glFramebufferTextureFaceARB` (ARB_geometry_shader4): one face of a cube map, as `glFramebufferTexture2D` with
    /// the face target.
    pub fn framebuffer_texture_face(&mut self, target: GLenum, attachment: GLenum, texture: u32, level: i32, face: GLenum) -> GlResult<()> {
        let cmd = "glFramebufferTextureFaceARB";
        if !is_cube_face(face) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid face")));
        }
        self.framebuffer_texture_target(target, attachment, face, texture, level, Some(0), TexAttach::Tex2D, cmd)
    }

    /// `glFramebufferRenderbuffer`.
    pub fn framebuffer_renderbuffer_target(&mut self, target: GLenum, attachment: GLenum, rbtarget: GLenum, renderbuffer: u32) -> GlResult<()> {
        let cmd = "glFramebufferRenderbuffer";
        let fb = self.fb_of_target(target, cmd)?;
        self.framebuffer_renderbuffer(fb, attachment, rbtarget, renderbuffer, cmd)
    }

    /// `glNamedFramebufferRenderbuffer`.
    pub fn named_framebuffer_renderbuffer(&mut self, framebuffer: u32, attachment: GLenum, rbtarget: GLenum, renderbuffer: u32) -> GlResult<()> {
        let cmd = "glNamedFramebufferRenderbuffer";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.framebuffer_renderbuffer(fb, attachment, rbtarget, renderbuffer, cmd)
    }
}
