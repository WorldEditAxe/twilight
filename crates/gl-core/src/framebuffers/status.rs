//! Framebuffer completeness, attachment and framebuffer parameters, invalidation (port of
//! `src/gl/framebuffers/status.ts`).
//!
//! Separate depth and stencil renderbuffers are complete: the status check merges them into one combined
//! storage (see `merge.rs`). Not ported: OVR_multiview and shading-rate attachments (out of scope), emulated
//! multisampling.

use super::renderbuffers::{component_sizes, depth_bits};
use super::targets::{attachment_info, AttInfo};
use super::{Attachment, MAX_DRAW_BUFFERS};
use crate::enums::*;
use crate::formats::{gl_renderable, ComponentKind};
use crate::textures::TexRef;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The queries every attachment of the default framebuffer answers.
const DEFAULT_COMMON: [GLenum; 9] = [
    GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE,
    GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE,
    GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING,
];
const TEXTURE_ONLY: [GLenum; 7] = [
    GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT,
    GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR,
    GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR,
    GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL,
    GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE,
    GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER,
    GL_FRAMEBUFFER_ATTACHMENT_LAYERED,
];
const SIZE_PNAMES: [GLenum; 4] = [
    GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE,
    GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE,
];

fn component_type(kind: ComponentKind) -> GLenum {
    match kind {
        ComponentKind::Unorm => GL_UNSIGNED_NORMALIZED,
        ComponentKind::Snorm => GL_SIGNED_NORMALIZED,
        ComponentKind::Float => GL_FLOAT,
        ComponentKind::Uint => GL_UNSIGNED_INT,
        ComponentKind::Sint => GL_INT,
    }
}

/// OpenGL ES 3.2 section 9.4: only the color- / depth- / stencil-renderable formats of table 8.10 (the luminance /
/// alpha formats and unsized float images are not renderable); a non-base level of a mutable texture needs a mipmap
/// complete texture, a layered cube map attachment a cube complete one (ES 3.2 section 9.4.1).
fn es_attachment_complete(t: &crate::ShareTables, a: &Attachment, i: &AttInfo, info: &crate::formats::FormatInfo, es2: bool) -> bool {
    let base = if info.depth || info.stencil { crate::textures::es_depth_stencil_renderable } else { crate::textures::es_color_renderable };
    let set = |f| base(f) && !(es2 && crate::textures::es2_unrenderable(f));
    let Attachment::Texture { name, level, layer, .. } = *a else {
        return info.legacy.is_none() && set(i.internal);
    };
    let Some(tex) = t.attached_texture(name) else { return false };
    let unsized_float = tex.level_info(level).is_some_and(|l| l.es_unsized_float);
    if info.legacy.is_some() || !set(i.internal) || unsized_float {
        return false;
    }
    if tex.immutable {
        return true;
    }
    let base = tex.params.base_level.max(0) as u32;
    let complete_with = |min_filter: GLenum, base_level: i32| {
        let mut p = tex.params.clone();
        p.min_filter = min_filter;
        p.base_level = base_level;
        tex.is_complete(&p)
    };
    if level != base && !complete_with(GL_NEAREST_MIPMAP_NEAREST, tex.params.base_level) {
        return false;
    }
    !(tex.target == GL_TEXTURE_CUBE_MAP && layer.is_none() && !complete_with(GL_NEAREST, level as i32))
}

/// GL 4.6 section 9.4.1, the level rules of attachment completeness: for a mutable texture the attached level is in
/// [level_base, q] (q of section 8.14.3) and a level other than level_base needs a mipmap complete texture; a layered
/// attachment needs a base complete texture at level_base and a mipmap complete one at other levels (immutable
/// textures are always both, see `Texture::is_complete`).
fn desktop_level_complete(t: &crate::ShareTables, a: &Attachment, i: &AttInfo) -> bool {
    let Attachment::Texture { name, level, .. } = *a else { return true };
    let Some(tex) = t.attached_texture(name) else { return false };
    if tex.samples > 1 || tex.target == GL_TEXTURE_BUFFER {
        return true;
    }
    let base = tex.params.base_level.max(0) as u32;
    let complete_with = |min_filter: GLenum| {
        let mut p = tex.params.clone();
        p.min_filter = min_filter;
        tex.is_complete(&p)
    };
    if !tex.immutable {
        if level < base || i64::from(level) > i64::from(tex.params.max_level) {
            return false;
        }
        if level != base {
            // q = min(p, level_max), p = level_base + the mip chain length of the level_base image - 1.
            let Some(b) = tex.level_info(base).filter(|b| b.width > 0) else { return false };
            let size = match tex.target {
                GL_TEXTURE_RECTANGLE => 1,
                GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY => b.width,
                GL_TEXTURE_3D => b.width.max(b.height).max(b.depth),
                _ => b.width.max(b.height),
            };
            let chain = 32 - size.max(1).leading_zeros();
            if level - base >= chain || !complete_with(GL_NEAREST_MIPMAP_NEAREST) {
                return false;
            }
        }
    }
    !i.layered || complete_with(if level == base { GL_NEAREST } else { GL_NEAREST_MIPMAP_NEAREST })
}

impl Context {
    /// `glCheckFramebufferStatus` of framebuffer `fb` (GL 4.6 section 9.4.2); recomputed on every call (cheap).
    pub(crate) fn framebuffer_status(&self, fb: u32) -> GLenum {
        let Some(f) = self.framebuffers.get(fb) else { return 0 };
        if fb == 0 {
            return GL_FRAMEBUFFER_COMPLETE;
        }
        let t = self.share.lock();
        let det = |a: Option<Attachment>| a.and_then(|a| attachment_info(&t, &a).map(|i| (a, i)));
        let atts: Vec<(Attachment, AttInfo)> = f.attachments().filter_map(|a| det(Some(a)).filter(|_| true)).collect();
        // (The attachments' images were found above: later lookups are of that list, not of the tables again.)
        let det_in = |a: Option<Attachment>| a.and_then(|a| atts.iter().find(|(x, _)| *x == a).copied());
        if atts.is_empty() {
            return if f.default_width > 0 && f.default_height > 0 { GL_FRAMEBUFFER_COMPLETE } else { GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT };
        }
        let mut first: Option<(u32, u32, u32, u32)> = None;
        // Samples of an attachment as GL sees them for the size rules: emulated storage counts its samples too.
        let samples_of = |i: &AttInfo| i.ms_emu.map_or(i.gpu_samples, |e| e.samples);
        for (a, i) in &atts {
            let Some(info) = i.info.filter(|_| i.has_storage && i.width > 0 && i.height > 0) else {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            };
            // Multisample arrays with more samples x layers than WebGPU array layers cannot be rendered to.
            if i.ms_emu.is_some_and(|e| e.wrap != 0) {
                return GL_FRAMEBUFFER_UNSUPPORTED;
            }
            if let Attachment::Texture { layer: Some(l), .. } = *a {
                if i.target != GL_TEXTURE_CUBE_MAP && l >= i.layers {
                    return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
                }
            }
            // Of the legacy formats only ALPHA ones stored as RGBA are color-renderable.
            if !gl_renderable(&info) || info.legacy.is_some_and(|l| l.base != GL_ALPHA || info.components != 4) {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
            if self.is_native_es() && !es_attachment_complete(&t, a, i, &info, self.es_version() < 300) {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
            if !self.is_native_es() && !desktop_level_complete(&t, a, i) {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
            match first {
                None => first = Some((i.width, i.height, samples_of(i), i.gl_samples.max(i.implicit_samples))),
                Some((w, h, s, gs)) => {
                    // (EXT_multisampled_render_to_texture: an implicit multisample texture counts its samples.)
                    if gs != i.gl_samples.max(i.implicit_samples) {
                        return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;
                    }
                    // Differently sized attachments are complete; multisample ones are not supported.
                    if (w != i.width || h != i.height) && (s > 1 || samples_of(i) > 1) {
                        return GL_FRAMEBUFFER_UNSUPPORTED;
                    }
                }
            }
        }
        // GL 4.6 section 9.4.2: multisample textures agree on fixed sample locations, which renderbuffers require.
        let mut fixed_first: Option<bool> = None;
        let mut fixed_mixed = false;
        for (_, i) in atts.iter().filter(|(a, i)| matches!(a, Attachment::Texture { .. }) && samples_of(i) > 1) {
            match fixed_first {
                None => fixed_first = Some(i.fixed_sample_locations),
                Some(f0) => fixed_mixed |= i.fixed_sample_locations != f0,
            }
        }
        if let Some(f0) = fixed_first {
            if fixed_mixed || (!f0 && atts.iter().any(|(a, _)| matches!(a, Attachment::Renderbuffer { .. }))) {
                return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;
            }
        }
        // NV_framebuffer_multisample_coverage: with such a renderbuffer attached, RENDERBUFFER_COLOR_SAMPLES_NV is the same
        // for all the attached renderbuffers.
        let (mut nv_coverage, mut rb_samples, mut rb_differ) = (false, None::<u32>, false);
        for rb in atts
            .iter()
            .filter_map(|(a, _)| if let Attachment::Renderbuffer { name } = a { t.attached_renderbuffer(*name) } else { None })
            .filter(|rb| rb.samples > 0)
        {
            nv_coverage |= rb.nv_coverage;
            let s = rb.storage_samples.unwrap_or(rb.samples);
            match rb_samples {
                None => rb_samples = Some(s),
                Some(first) => rb_differ |= s != first,
            }
        }
        if nv_coverage && rb_differ {
            return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;
        }
        for a in f.color.iter().copied().flatten() {
            if det_in(Some(a)).and_then(|(_, i)| i.info).is_some_and(|i| i.depth || i.stencil) {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
        }
        if let Some((_, i)) = det_in(f.depth) {
            if !i.info.is_some_and(|i| i.depth) {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
        }
        if let Some((_, i)) = det_in(f.stencil) {
            if !i.info.is_some_and(|i| i.stencil) {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
        }
        if let (Some((d, di)), Some((s, si))) = (det_in(f.depth), det_in(f.stencil)) {
            // Separate depth and stencil renderbuffers share one combined storage (merged by `framebuffer_status_mut`).
            // Other separate images are complete too: they render through a combined stand-in (`merge.rs`), which
            // emulated multisample images do not get.
            let mergeable = matches!((d, s), (Attachment::Renderbuffer { .. }, Attachment::Renderbuffer { .. })) && super::merge::mergeable(&t, d.name(), s.name());
            let multisample = |i: &AttInfo| samples_of(i) > 1 || i.ms_emu.is_some();
            if d != s && !mergeable && (multisample(&di) || multisample(&si)) {
                return GL_FRAMEBUFFER_UNSUPPORTED;
            }
        }
        if f.color.iter().flatten().count() > self.max_color_attachments() as usize {
            return GL_FRAMEBUFFER_UNSUPPORTED;
        }
        // GL 4.6 section 9.4.2: layered attachments are all or none; layered color attachments share a target.
        let layered = atts.iter().filter(|(_, i)| i.layered).count();
        if layered != 0 && layered != atts.len() {
            return GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS;
        }
        let mut layered_target: Option<GLenum> = None;
        for (_, i) in f.color.iter().copied().flatten().filter_map(|a| det_in(Some(a))).filter(|(_, i)| i.layered) {
            match layered_target {
                None => layered_target = Some(i.target),
                Some(t0) if t0 != i.target => return GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS,
                Some(_) => {}
            }
        }
        // All populated color textures come from the same target kind with respect to 3D (a slice of a 3D texture
        // next to 2D textures is incomplete, KHR-GL46 direct_state_access framebuffers_check_status).
        let (mut any_3d, mut all_3d) = (false, true);
        for (_, i) in f.color.iter().copied().flatten().filter(|a| matches!(a, Attachment::Texture { .. })).filter_map(|a| det_in(Some(a))) {
            any_3d |= i.is_3d;
            all_3d &= i.is_3d;
        }
        if any_3d && !all_3d {
            return GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS;
        }
        // OVR_multiview: every attachment has the same number of views (or none is multiview), and the layers exist.
        let views = |a: &Attachment| if let Attachment::Texture { views, .. } = *a { views } else { 0 };
        if atts.iter().any(|(a, _)| views(a) != views(&atts[0].0)) {
            return GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR;
        }
        for (a, i) in &atts {
            if let Attachment::Texture { layer: Some(l), views: n @ 1.., .. } = *a {
                if l + n > i.layers {
                    return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
                }
            }
        }
        GL_FRAMEBUFFER_COMPLETE
    }

    /// [`Context::framebuffer_status`] after rebuilding the storage around attached texture levels that a later,
    /// inconsistent level specification took it from (the attached level stays a valid attachment: GL keeps every
    /// specified level image).
    pub(crate) fn framebuffer_status_mut(&mut self, fb: u32) -> GLenum {
        let epoch = self.draw.fb_status_safe.then(|| self.share.fb_epoch());
        if let (Some(e), Some((f, ce, s))) = (epoch, self.draw.fb_status_cache) {
            if f == fb && ce == e {
                return s;
            }
        }
        let status = self.framebuffer_status_uncached(fb);
        if let Some(e) = epoch {
            self.draw.fb_status_cache = Some((fb, e, status));
        }
        status
    }

    fn framebuffer_status_uncached(&mut self, fb: u32) -> GLenum {
        self.restore_attached_orphans(fb);
        let status = self.framebuffer_status(fb);
        if status != GL_FRAMEBUFFER_COMPLETE {
            return status;
        }
        // A complete framebuffer with separate depth and stencil renderbuffers that can share storage: give them one
        // storage now (the others render through a combined stand-in, see `merge.rs`).
        let pair = self
            .framebuffers
            .get(fb)
            .and_then(|f| match (f.depth, f.stencil) {
                (Some(Attachment::Renderbuffer { name: d }), Some(Attachment::Renderbuffer { name: s })) if d != s => Some((d, s)),
                _ => None,
            })
            .filter(|&(d, s)| super::merge::mergeable(&self.share.lock(), d, s));
        match pair {
            Some((d, s)) if !self.merge_depth_stencil(d, s) => GL_FRAMEBUFFER_UNSUPPORTED,
            _ => status,
        }
    }

    pub(super) fn restore_attached_orphans(&mut self, fb: u32) {
        let Some(f) = self.framebuffers.get(fb) else { return };
        // (A framebuffer has at most MAX_DRAW_BUFFERS colors, a depth and a stencil attachment: no allocation.)
        let mut levels = [(0u32, 0u32); MAX_DRAW_BUFFERS + 2];
        let mut n = 0;
        for a in f.attachments() {
            if let Attachment::Texture { name, level, .. } = a {
                if n < levels.len() {
                    levels[n] = (name, level);
                    n += 1;
                }
            }
        }
        for &(name, level) in &levels[..n] {
            // (An error means the texture is gone or has no target: nothing to restore.)
            let _ = self.with_texture(TexRef::Named(name), "glCheckFramebufferStatus", |ctx, tex| {
                ctx.restore_orphan_level(tex, level);
                Ok(())
            });
        }
    }

    /// `glCheckFramebufferStatus`.
    pub fn check_framebuffer_status(&mut self, target: GLenum) -> GlResult<GLenum> {
        let fb = self.fb_of_target(target, "glCheckFramebufferStatus")?;
        Ok(self.framebuffer_status_mut(fb))
    }

    /// `glCheckNamedFramebufferStatus`.
    pub fn check_named_framebuffer_status(&mut self, framebuffer: u32, target: GLenum) -> GlResult<GLenum> {
        if !matches!(target, GL_FRAMEBUFFER | GL_DRAW_FRAMEBUFFER | GL_READ_FRAMEBUFFER) {
            return Err(GlError::invalid_enum("glCheckNamedFramebufferStatus: invalid target"));
        }
        let fb = self.fb_of_name(framebuffer, "glCheckNamedFramebufferStatus")?;
        Ok(self.framebuffer_status_mut(fb))
    }

    /// `glGetFramebufferAttachmentParameteriv`.
    pub fn get_framebuffer_attachment_parameter(&mut self, target: GLenum, attachment: GLenum, pname: GLenum) -> GlResult<i32> {
        let fb = self.fb_of_target(target, "glGetFramebufferAttachmentParameteriv")?;
        self.attachment_param(fb, attachment, pname, "glGetFramebufferAttachmentParameteriv")
    }

    /// `glGetNamedFramebufferAttachmentParameteriv`.
    pub fn get_named_framebuffer_attachment_parameter(&mut self, framebuffer: u32, attachment: GLenum, pname: GLenum) -> GlResult<i32> {
        let cmd = "glGetNamedFramebufferAttachmentParameteriv";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.attachment_param(fb, attachment, pname, cmd)
    }

    fn attachment_param(&self, fb: u32, attachment: GLenum, pname: GLenum, cmd: &str) -> GlResult<i32> {
        if fb == 0 {
            return self.default_attachment_param(attachment, pname, cmd);
        }
        let f = self.framebuffers.get(fb).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))?;
        let valid = DEFAULT_COMMON.contains(&pname) || TEXTURE_ONLY.contains(&pname) || pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME;
        let a = if (GL_COLOR_ATTACHMENT0..GL_COLOR_ATTACHMENT0 + 32).contains(&attachment) {
            if attachment >= GL_COLOR_ATTACHMENT0 + self.max_color_attachments() {
                return Err(GlError::invalid_operation(format!("{cmd}: color attachment out of range")));
            }
            f.color[(attachment - GL_COLOR_ATTACHMENT0) as usize]
        } else if attachment == GL_DEPTH_ATTACHMENT {
            f.depth
        } else if attachment == GL_STENCIL_ATTACHMENT {
            f.stencil
        } else if attachment == GL_DEPTH_STENCIL_ATTACHMENT {
            // Depth and stencil must be the same object; levels and layers may differ.
            let same = matches!((f.depth, f.stencil), (Some(d), Some(s)) if d.same_object(&s));
            if (f.depth.is_some() || f.stencil.is_some()) && !same {
                return Err(GlError::invalid_operation(format!("{cmd}: depth and stencil attachments differ")));
            }
            if pname == GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE {
                return Err(GlError::invalid_operation(format!("{cmd}: COMPONENT_TYPE of DEPTH_STENCIL_ATTACHMENT")));
            }
            f.depth
        } else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid attachment")));
        };
        let t = self.share.lock();
        // An object another context deleted is gone: detached.
        let a = a.filter(|a| attachment_info(&t, a).is_some());
        // Without an attached object only OBJECT_TYPE / OBJECT_NAME may be queried.
        if a.is_none() && pname != GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE && pname != GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME {
            return Err(GlError::invalid_operation(format!("{cmd}: no attachment")));
        }
        if !valid {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
        }
        let Some(a) = a else {
            return Ok(if pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE { GL_NONE as i32 } else { 0 });
        };
        let i = attachment_info(&t, &a).ok_or_else(|| GlError::invalid_operation("no attachment"))?;
        let texture = matches!(a, Attachment::Texture { .. });
        if !texture && TEXTURE_ONLY.contains(&pname) {
            return Err(GlError::invalid_enum(format!("{cmd}: texture parameter of a renderbuffer attachment")));
        }
        let info = i.gl_info;
        let v: u32 = match pname {
            GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE => if texture { GL_TEXTURE } else { GL_RENDERBUFFER },
            GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME => t.zombie_origin.get(&a.name()).copied().unwrap_or(a.name()),
            GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL => match a {
                Attachment::Texture { level, .. } => level,
                _ => 0,
            },
            GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE => match a {
                Attachment::Texture { layer, .. } if i.target == GL_TEXTURE_CUBE_MAP => GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer.unwrap_or(0),
                _ => 0,
            },
            GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER => match a {
                Attachment::Texture { layer, .. } => layer.unwrap_or(0),
                _ => 0,
            },
            GL_FRAMEBUFFER_ATTACHMENT_LAYERED => u32::from(i.layered),
            GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT => i.implicit_samples,
            GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_NUM_VIEWS_OVR => match a {
                Attachment::Texture { views, .. } => views,
                _ => 0,
            },
            GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_BASE_VIEW_INDEX_OVR => match a {
                Attachment::Texture { layer, views, .. } if views > 0 => layer.unwrap_or(0),
                _ => 0,
            },
            GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING => if info.is_some_and(|i| i.srgb) { GL_SRGB } else { GL_LINEAR },
            GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE => info.map_or(GL_NONE, |i| component_type(i.kind)),
            p if SIZE_PNAMES.contains(&p) => {
                let idx = SIZE_PNAMES.iter().position(|&x| x == p).unwrap_or(0);
                info.map_or(0, |i| component_sizes(&i, false)[idx])
            }
            GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE => info.map_or(0, |i| depth_bits(&i)),
            GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE => u32::from(info.is_some_and(|i| i.stencil)) * 8,
            _ => return Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
        };
        Ok(v as i32)
    }

    /// The default framebuffer's attachments.
    fn default_attachment_param(&self, attachment: GLenum, pname: GLenum, cmd: &str) -> GlResult<i32> {
        // GL 4.6 table 9.1 (AUXi in the compatibility profile only; LEFT / RIGHT are not names of one buffer).
        let allowed = [GL_FRONT_LEFT, GL_FRONT_RIGHT, GL_BACK_LEFT, GL_BACK_RIGHT, GL_FRONT, GL_BACK, GL_DEPTH, GL_STENCIL];
        let aux = (GL_AUX0..=GL_AUX3).contains(&attachment) && self.is_compat();
        if !allowed.contains(&attachment) && !aux {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid attachment for the default framebuffer")));
        }
        if !DEFAULT_COMMON.contains(&pname) && pname != GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname for the default framebuffer")));
        }
        let (is_depth, is_stencil) = (attachment == GL_DEPTH, attachment == GL_STENCIL);
        // A buffer the default framebuffer does not have: OBJECT_TYPE is NONE, OBJECT_NAME zero and every other query
        // is INVALID_OPERATION (GL 4.6 section 9.2.3): a depth or stencil buffer the context was created without, the
        // right buffers of a mono context, the auxiliary buffers (GL_AUX_BUFFERS is 0). (A single-buffered context
        // has its one color buffer under both the front and the back names, as glDrawBuffer / glReadBuffer do.)
        let cfg = self.surface_config();
        let right = matches!(attachment, GL_FRONT_RIGHT | GL_BACK_RIGHT);
        let missing = (is_depth && !cfg.depth) || (is_stencil && !cfg.stencil) || (right && !cfg.stereo) || aux;
        if missing {
            return match pname {
                GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE => Ok(GL_NONE as i32),
                GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME => Ok(0),
                _ => Err(GlError::invalid_operation(format!("{cmd}: the default framebuffer has no such buffer"))),
            };
        }
        // (OBJECT_NAME is not a query of FRAMEBUFFER_DEFAULT images.)
        if pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname for the default framebuffer")));
        }
        let color = !is_depth && !is_stencil;
        let sizes = cfg.sizes();
        let v = match pname {
            GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE => GL_FRAMEBUFFER_DEFAULT,
            GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING => {
                if color && self.format_of(cfg.color_format).is_some_and(|i| i.srgb) { GL_SRGB } else { GL_LINEAR }
            }
            GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE => {
                if color && matches!(cfg.color_format, GL_RGBA16F | GL_RGB16F) { GL_FLOAT } else { GL_UNSIGNED_NORMALIZED }
            }
            p if SIZE_PNAMES.contains(&p) => {
                if color { sizes[SIZE_PNAMES.iter().position(|&x| x == p).unwrap_or(0)] } else { 0 }
            }
            GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE => if cfg.depth { 24 } else { 0 },
            GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE if cfg.stencil => 8,
            _ => 0,
        };
        Ok(v as i32)
    }

    /// `GL_RED_BITS` .. `GL_STENCIL_BITS` (compatibility and ES): bit depths of the draw framebuffer's buffers.
    pub(crate) fn framebuffer_bits(&self, pname: GLenum) -> u32 {
        let fb = self.framebuffers.draw;
        let color = [GL_RED_BITS, GL_GREEN_BITS, GL_BLUE_BITS, GL_ALPHA_BITS].iter().position(|&p| p == pname);
        if let Some(c) = color {
            // The window system's buffers report the nominal sizes of the configuration, in ES as well (TS `surfaceColorSizes`).
            if fb == 0 {
                return self.default_draw().config.sizes()[c];
            }
            let Some(f) = self.framebuffers.get(fb) else { return 0 };
            // The first draw buffer with an attachment stands for the color buffers' common format.
            let point = if fb == 0 {
                GL_BACK
            } else {
                let idx = f
                    .draw_buffers
                    .iter()
                    .filter_map(|&b| b.checked_sub(GL_COLOR_ATTACHMENT0))
                    .find(|&i| (i as usize) < MAX_DRAW_BUFFERS && f.color[i as usize].is_some());
                match idx {
                    Some(i) => GL_COLOR_ATTACHMENT0 + i,
                    None => return 0,
                }
            };
            return self
                .fb_image_info(fb, point)
                .and_then(|i| i.gl_info)
                .map_or(0, |i| component_sizes(&i, !self.is_es())[c]);
        }
        let stencil = pname == GL_STENCIL_BITS;
        let point = if stencil { GL_STENCIL_ATTACHMENT } else { GL_DEPTH_ATTACHMENT };
        let info = self.fb_image_info(fb, point).and_then(|i| i.gl_info);
        if stencil {
            u32::from(info.is_some_and(|i| i.stencil)) * 8
        } else {
            info.map_or(0, |i| depth_bits(&i))
        }
    }

    /// `glFramebufferParameteri`, `glNamedFramebufferParameteri` (`fb` resolved by the caller).
    pub(crate) fn framebuffer_parameter(&mut self, fb: u32, pname: GLenum, param: i32, cmd: &str) -> GlResult<()> {
        // ARB_sample_locations lets the default framebuffer have the two sample location switches.
        let locations = matches!(pname, GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB | GL_FRAMEBUFFER_SAMPLE_LOCATION_PIXEL_GRID_ARB);
        if fb == 0 && !locations {
            return Err(GlError::invalid_operation(format!("{cmd}: invalid framebuffer")));
        }
        let lim = self.tex_limits();
        // GL 4.6 section 9.2.1: values outside [0, GL_MAX_FRAMEBUFFER_*] are INVALID_VALUE.
        let max = match pname {
            GL_FRAMEBUFFER_DEFAULT_WIDTH | GL_FRAMEBUFFER_DEFAULT_HEIGHT => i64::from(lim.dim_2d),
            GL_FRAMEBUFFER_DEFAULT_LAYERS => i64::from(lim.layers),
            GL_FRAMEBUFFER_DEFAULT_SAMPLES => i64::from(super::renderbuffers::MAX_SAMPLES),
            _ => i64::MAX,
        };
        if param < 0 || i64::from(param) > max {
            return Err(GlError::invalid_value(format!("{cmd}: value {param} out of range [0, {max}]")));
        }
        let f = self.framebuffers.get_mut(fb).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))?;
        let p = param as u32;
        match pname {
            GL_FRAMEBUFFER_DEFAULT_WIDTH => f.default_width = p,
            GL_FRAMEBUFFER_DEFAULT_HEIGHT => f.default_height = p,
            GL_FRAMEBUFFER_DEFAULT_LAYERS => f.default_layers = p,
            GL_FRAMEBUFFER_DEFAULT_SAMPLES => f.default_samples = p,
            GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS => f.default_fixed_sample_locations = p != 0,
            GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB => f.sample_locations.programmable = p != 0,
            GL_FRAMEBUFFER_SAMPLE_LOCATION_PIXEL_GRID_ARB => f.sample_locations.grid = p != 0,
            _ => return Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
        }
        Ok(())
    }

    /// `glFramebufferParameteri`.
    pub fn framebuffer_parameteri(&mut self, target: GLenum, pname: GLenum, param: i32) -> GlResult<()> {
        let fb = self.fb_of_target(target, "glFramebufferParameteri")?;
        self.framebuffer_parameter(fb, pname, param, "glFramebufferParameteri")
    }

    /// `glNamedFramebufferParameteri`.
    pub fn named_framebuffer_parameteri(&mut self, framebuffer: u32, pname: GLenum, param: i32) -> GlResult<()> {
        let fb = self.fb_of_name(framebuffer, "glNamedFramebufferParameteri")?;
        self.framebuffer_parameter(fb, pname, param, "glNamedFramebufferParameteri")
    }

    fn framebuffer_param(&mut self, fb: u32, pname: GLenum, cmd: &str) -> GlResult<i32> {
        let defaults = [
            GL_FRAMEBUFFER_DEFAULT_WIDTH,
            GL_FRAMEBUFFER_DEFAULT_HEIGHT,
            GL_FRAMEBUFFER_DEFAULT_LAYERS,
            GL_FRAMEBUFFER_DEFAULT_SAMPLES,
            GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS,
        ];
        if fb == 0 && defaults.contains(&pname) {
            return Err(GlError::invalid_operation(format!("{cmd}: the default framebuffer has no default dimensions")));
        }
        let f = self.framebuffers.get(fb).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid framebuffer")))?;
        Ok(match pname {
            GL_FRAMEBUFFER_DEFAULT_WIDTH => f.default_width as i32,
            GL_FRAMEBUFFER_DEFAULT_HEIGHT => f.default_height as i32,
            GL_FRAMEBUFFER_DEFAULT_LAYERS => f.default_layers as i32,
            GL_FRAMEBUFFER_DEFAULT_SAMPLES => f.default_samples as i32,
            GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS => i32::from(f.default_fixed_sample_locations),
            GL_FRAMEBUFFER_PROGRAMMABLE_SAMPLE_LOCATIONS_ARB => i32::from(f.sample_locations.programmable),
            GL_FRAMEBUFFER_SAMPLE_LOCATION_PIXEL_GRID_ARB => i32::from(f.sample_locations.grid),
            GL_DOUBLEBUFFER => 1,
            GL_SAMPLES | GL_SAMPLE_BUFFERS => {
                let (n, ms) = self.fb_sample_info(fb);
                let ms = (n > 1 || ms) && self.framebuffer_status(fb) == GL_FRAMEBUFFER_COMPLETE;
                if !ms {
                    0
                } else if pname == GL_SAMPLES {
                    n as i32
                } else {
                    1
                }
            }
            GL_STEREO => i32::from(fb == 0 && self.surface_config().stereo),
            GL_IMPLEMENTATION_COLOR_READ_FORMAT | GL_IMPLEMENTATION_COLOR_READ_TYPE => {
                let (rf, rt) = self.color_read_format_type_of(fb);
                (if pname == GL_IMPLEMENTATION_COLOR_READ_FORMAT { rf } else { rt }) as i32
            }
            _ => return Err(GlError::invalid_enum(format!("{cmd}: invalid pname"))),
        })
    }

    /// `glGetFramebufferParameteriv`.
    pub fn get_framebuffer_parameter(&mut self, target: GLenum, pname: GLenum) -> GlResult<i32> {
        let cmd = "glGetFramebufferParameteriv";
        let fb = self.fb_of_target(target, cmd)?;
        self.framebuffer_param(fb, pname, cmd)
    }

    /// `glGetNamedFramebufferParameteriv`.
    pub fn get_named_framebuffer_parameter(&mut self, framebuffer: u32, pname: GLenum) -> GlResult<i32> {
        let cmd = "glGetNamedFramebufferParameteriv";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.framebuffer_param(fb, pname, cmd)
    }

    /// Validation of `glInvalidate*Framebuffer*` (the contents stay defined: invalidation is a hint, not acted
    /// on, a store op of false would only save bandwidth).
    fn invalidate_framebuffer(&self, fb: u32, attachments: &[GLenum], (w, h): (i32, i32), cmd: &str) -> GlResult<()> {
        if w < 0 || h < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative count or size")));
        }
        for &a in attachments {
            if fb == 0 {
                if !matches!(a, GL_COLOR | GL_DEPTH | GL_STENCIL) {
                    return Err(GlError::invalid_enum(format!("{cmd}: invalid attachment for the default framebuffer")));
                }
            } else if (GL_COLOR_ATTACHMENT0..=GL_COLOR_ATTACHMENT0 + 31).contains(&a) {
                if a >= GL_COLOR_ATTACHMENT0 + self.max_color_attachments() {
                    return Err(GlError::invalid_operation(format!("{cmd}: color attachment index >= GL_MAX_COLOR_ATTACHMENTS")));
                }
            } else if !matches!(a, GL_DEPTH_ATTACHMENT | GL_STENCIL_ATTACHMENT | GL_DEPTH_STENCIL_ATTACHMENT) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid attachment")));
            }
        }
        Ok(())
    }

    /// `glInvalidateFramebuffer`, `glInvalidateSubFramebuffer` (`size`: the sub-rectangle's width and height).
    pub fn invalidate_framebuffer_target(&mut self, target: GLenum, attachments: &[GLenum], size: (i32, i32), cmd: &str) -> GlResult<()> {
        let fb = self.fb_of_target(target, cmd)?;
        self.invalidate_framebuffer(fb, attachments, size, cmd)
    }

    /// `glInvalidateNamedFramebufferData`, `glInvalidateNamedFramebufferSubData`.
    pub fn invalidate_named_framebuffer(&mut self, framebuffer: u32, attachments: &[GLenum], size: (i32, i32), cmd: &str) -> GlResult<()> {
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.invalidate_framebuffer(fb, attachments, size, cmd)
    }
}

#[cfg(test)]
mod tests {
    use crate::context::{test_context, test_context_with};
    use crate::enums::*;
    use crate::framebuffers::TexAttach;
    use crate::textures::{ParamVariant, PixelSrc, TexRef};
    use crate::types::GLenum;
    use crate::{Context, ContextAttribs, Profile};

    fn status(c: &mut Context) -> GLenum {
        c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap()
    }

    fn attach(c: &mut Context, t: u32, level: i32) {
        c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, level, Some(0), TexAttach::Tex2D, "t").unwrap();
    }

    fn param(c: &mut Context, pname: GLenum, v: i32) {
        c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), pname, &[f64::from(v)], ParamVariant::I).unwrap();
    }

    #[test]
    fn desktop_attached_levels_of_mutable_textures_follow_the_level_range_and_mipmap_completeness() {
        let (mut c, _) = test_context();
        let f = c.gen_framebuffers(1).unwrap()[0];
        c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
        let t = c.gen_textures(1).unwrap()[0];
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        for (level, n) in [(0, 8), (1, 4)] {
            c.tex_image(2, GL_TEXTURE_2D, level, GL_RGBA8, n, n, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
        }
        attach(&mut c, t, 0);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
        // Level 1 of a texture that is not mipmap complete (levels 2 and 3 are missing).
        attach(&mut c, t, 1);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
        param(&mut c, GL_TEXTURE_MAX_LEVEL, 1);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
        // Level 1 above level_max.
        param(&mut c, GL_TEXTURE_MAX_LEVEL, 0);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
        // Level 1 as level_base; level 0 below it.
        param(&mut c, GL_TEXTURE_MAX_LEVEL, 1000);
        param(&mut c, GL_TEXTURE_BASE_LEVEL, 1);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
        attach(&mut c, t, 0);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
        // Immutable textures: any of their levels.
        let im = c.gen_textures(1).unwrap()[0];
        c.bind_texture(GL_TEXTURE_2D, im).unwrap();
        c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 2, GL_RGBA8, 8, 8, 1).unwrap();
        param(&mut c, GL_TEXTURE_BASE_LEVEL, 1);
        attach(&mut c, im, 0);
        assert_eq!(status(&mut c), GL_FRAMEBUFFER_COMPLETE);
    }

    #[test]
    fn default_framebuffer_attachment_names_of_table_9_1() {
        let q = |c: &mut Context, att, pname| c.get_framebuffer_attachment_parameter(GL_FRAMEBUFFER, att, pname);
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        // Mono: the right buffers are not there.
        for att in [GL_FRONT_RIGHT, GL_BACK_RIGHT, GL_AUX0, GL_AUX3] {
            assert_eq!(q(&mut c, att, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap(), GL_NONE as i32);
            assert_eq!(q(&mut c, att, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap(), 0);
            assert_eq!(q(&mut c, att, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE).unwrap_err().code, GL_INVALID_OPERATION);
        }
        assert_eq!(q(&mut c, GL_BACK_LEFT, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap() as u32, GL_FRAMEBUFFER_DEFAULT);
        assert_eq!(q(&mut c, GL_BACK_LEFT, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME).unwrap_err().code, GL_INVALID_ENUM);
        for att in [GL_LEFT, GL_RIGHT, GL_FRONT_AND_BACK] {
            assert_eq!(q(&mut c, att, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap_err().code, GL_INVALID_ENUM);
        }
        // AUXi is a name of the compatibility profile only.
        let (mut core, _) = test_context();
        assert_eq!(q(&mut core, GL_AUX0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE).unwrap_err().code, GL_INVALID_ENUM);
    }
}
