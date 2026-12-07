//! OVR_multiview / OVR_multiview2, the GL side (port of `glFramebufferTextureMultiviewOVR` in
//! `src/gl/framebuffers/objects.ts`, the view rules of `status.ts`, `targets.ts` and `draw/layered.ts`).
//!
//! A multiview attachment is `Attachment::Texture { layer: Some(base), views: n, .. }` of a 2D array texture: view
//! `v` renders to layer `base + v`. Completeness (`status.rs`): every attachment has the same view count
//! (`GL_FRAMEBUFFER_INCOMPLETE_VIEW_TARGETS_OVR`) and the layers `base .. base + n` exist
//! (`GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT`).
//!
//! **Per-view state for the draw path (phase 4).** `FramebufferState::mv_view` (`Context::mv_view()`) is the view being
//! rendered, `None` outside a per-view loop. While it is `Some(v)`, [`Context::resolve_image`] (hence
//! `fb_targets`) resolves a multiview attachment to layer `base + min(v, views - 1)`; with `None` it resolves view 0
//! (what reads use). Clears of a multiview framebuffer (`glClear*` and the named variants, `clear.rs`) already run
//! once per view. A draw into a multiview framebuffer must do the same as the TS `drawPerView`: take
//! [`Context::fb_view_count`] of the draw framebuffer, require that the program's `num_views` equals it
//! (`GL_INVALID_OPERATION` otherwise), and for `v in 0..views` call [`Context::with_mv_view`] (or set/restore
//! `mv_view`), re-resolve the targets (`fb_targets`) and issue the draw with `gl_ViewID_OVR = v` (draw header);
//! statistics, queries and transform feedback see only the first view's draw. Sampling a 2D array texture that is
//! also bound as the framebuffer's attachment uses `base_layer + min(mv_view, num_layers - 1)` (TS `bindings.ts`).
//!
//! Also here: `glGet` of `GL_MAX_VIEWS_OVR` and of the AMD_framebuffer_multisample_advanced limits.

use super::objects::TexAttach;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MAX_VIEWS_OVR` (the view index travels in 4 bits of the TS engine's draw header).
pub const MAX_VIEWS_OVR: u32 = 6;

impl Context {
    /// `glFramebufferTextureMultiviewOVR`.
    pub fn framebuffer_texture_multiview(&mut self, target: GLenum, attachment: GLenum, texture: u32, level: i32, base_view_index: i32, num_views: i32) -> GlResult<()> {
        let cmd = "glFramebufferTextureMultiviewOVR";
        let fb = self.fb_of_target(target, cmd)?;
        self.multiview_attach(fb, attachment, texture, level, base_view_index, num_views, cmd)
    }

    /// `glNamedFramebufferTextureMultiviewOVR`.
    pub fn named_framebuffer_texture_multiview(&mut self, framebuffer: u32, attachment: GLenum, texture: u32, level: i32, base_view_index: i32, num_views: i32) -> GlResult<()> {
        let cmd = "glNamedFramebufferTextureMultiviewOVR";
        let fb = self.fb_of_name(framebuffer, cmd)?;
        self.multiview_attach(fb, attachment, texture, level, base_view_index, num_views, cmd)
    }

    /// `glFramebufferTextureMultisampleMultiviewOVR` (OVR_multiview_multisampled_render_to_texture): the multiview
    /// attachment of `glFramebufferTextureMultiviewOVR` with the implicit multisample count of `samples`.
    pub fn framebuffer_texture_multisample_multiview(&mut self, target: GLenum, attachment: GLenum, texture: u32, level: i32, samples: i32, base_view_index: i32, num_views: i32) -> GlResult<()> {
        let cmd = "glFramebufferTextureMultisampleMultiviewOVR";
        if samples < 0 || samples as u32 > super::renderbuffers::MAX_SAMPLES {
            return Err(GlError::invalid_value(format!("{cmd}: samples exceeds GL_MAX_SAMPLES")));
        }
        let msaa = if samples == 0 { 0 } else { super::renderbuffers::round_sample_count(samples as u32).max(1) };
        let fb = self.fb_of_target(target, cmd)?;
        self.multiview_attach_ms(fb, attachment, texture, level, msaa, base_view_index, num_views, cmd)
    }

    #[allow(clippy::too_many_arguments)]
    fn multiview_attach(&mut self, fb: u32, attachment: GLenum, texture: u32, level: i32, base: i32, num_views: i32, cmd: &str) -> GlResult<()> {
        self.multiview_attach_ms(fb, attachment, texture, level, 0, base, num_views, cmd)
    }

    #[allow(clippy::too_many_arguments)]
    fn multiview_attach_ms(&mut self, fb: u32, attachment: GLenum, texture: u32, level: i32, msaa: u32, base: i32, num_views: i32, cmd: &str) -> GlResult<()> {
        if texture != 0 {
            if num_views < 1 || num_views as u32 > MAX_VIEWS_OVR {
                return Err(GlError::invalid_value(format!("{cmd}: numViews must be in [1, GL_MAX_VIEWS_OVR]")));
            }
            let layers = i64::from(self.tex_limits().layers);
            if base < 0 || i64::from(base) + i64::from(num_views) > layers {
                return Err(GlError::invalid_value(format!("{cmd}: baseViewIndex + numViews exceeds GL_MAX_ARRAY_TEXTURE_LAYERS")));
            }
        }
        self.framebuffer_texture(fb, attachment, texture, level, Some(base), 0, TexAttach::Multiview(num_views.max(0) as u32), msaa, cmd)
    }

    /// OVR_multiview: the number of views of framebuffer `fb`'s attachments (0 when it is not a multiview
    /// framebuffer and for the default framebuffer).
    pub fn fb_view_count(&self, fb: u32) -> u32 {
        if fb == 0 {
            return 0;
        }
        self.framebuffers.objects.get(fb).map_or(0, |f| {
            f.attachments()
                .find_map(|a| if let super::Attachment::Texture { views, .. } = a { Some(views).filter(|&v| v > 0) } else { None })
                .unwrap_or(0)
        })
    }

    /// The view being rendered (`None` outside a per-view loop; see the module documentation).
    pub fn mv_view(&self) -> Option<u32> {
        self.framebuffers.mv_view
    }

    /// Runs `f` with `mv_view` set to `view` and restores the previous value afterwards.
    pub fn with_mv_view<R>(&mut self, view: u32, f: impl FnOnce(&mut Context) -> R) -> R {
        let prev = self.framebuffers.mv_view.replace(view);
        let r = f(self);
        self.framebuffers.mv_view = prev;
        r
    }
}

/// `glGet*` of the multiview and AMD_framebuffer_multisample_advanced limits; `None`: not one of them.
pub(crate) fn get_state(_ctx: &Context, pname: GLenum) -> Option<GlResult<Values>> {
    let int = |v: u32| Some(Ok(Values::new(&[Value::Int(i64::from(v))])));
    match pname {
        GL_MAX_VIEWS_OVR => int(MAX_VIEWS_OVR),
        // AMD_framebuffer_multisample_advanced (desktop and native ES alike, as its ES_MORE string): the maximum
        // coverage, storage and depth / stencil sample counts, and the supported (samples, storage samples,
        // depth / stencil samples) modes.
        GL_MAX_COLOR_FRAMEBUFFER_SAMPLES_AMD | GL_MAX_COLOR_FRAMEBUFFER_STORAGE_SAMPLES_AMD | GL_MAX_DEPTH_STENCIL_FRAMEBUFFER_SAMPLES_AMD => {
            int(super::renderbuffers::MAX_SAMPLES)
        }
        GL_NUM_SUPPORTED_MULTISAMPLE_MODES_AMD => int(super::renderbuffers::SUPPORTED_SAMPLE_COUNTS.len() as u32),
        GL_SUPPORTED_MULTISAMPLE_MODES_AMD => {
            let v: Vec<Value> = super::renderbuffers::SUPPORTED_SAMPLE_COUNTS.iter().flat_map(|&n| [n, n, n]).map(|n| Value::Int(i64::from(n))).collect();
            Some(Ok(Values::new(&v)))
        }
        _ => None,
    }
}
