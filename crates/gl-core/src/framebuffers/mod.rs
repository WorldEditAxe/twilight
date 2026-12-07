//! Framebuffer and renderbuffer objects (GL 4.6 chapter 9), clears, reads and blits (chapters 17-18).
//!
//! * `objects`: framebuffer names, binding and attachments. `renderbuffers`: renderbuffer objects and storage.
//! * `status`: completeness, attachment / framebuffer parameter queries, invalidation.
//! * `targets`: the draw framebuffer as GPU render targets ([`DrawTargets`], what the draw path renders to) and
//!   the read framebuffer's images ([`Image`]).
//! * `draw_buffers`: `glDrawBuffer(s)`, `glReadBuffer`. `clear`: `glClear*`. `read_pixels`: `glReadPixels`.
//! * `blit`: `glBlitFramebuffer` (`blit_ms`: its multisample paths). `copy_tex`: `glCopyTex*Image*`. `default`: the default framebuffer.
//!
//! Framebuffer objects are per context (container objects), renderbuffers and textures are shared: attachments
//! store names, and a name whose object is gone (deleted, possibly by another context) reads as detached.
//!
//! Locking: functions here that resolve attachments lock the share group; the ones that take a closure under
//! `Context::with_texture` (copies into textures) resolve their sources first.

mod blit;
mod blit_es;
mod blit_ms;
pub(crate) mod clear;
mod copy_tex;
mod default;
mod draw_buffers;
mod indexed;
mod merge;
mod multiview;
mod objects;
pub(crate) mod read_pixels;
mod renderbuffers;
mod status;
mod surface;
pub(crate) mod targets;
#[cfg(test)]
mod tests;

use gpu::GraphicsAdapter;

use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult, ObjectTable};

pub(crate) use default::{Buf, DefaultFramebuffer, DEPTH_STENCIL_FORMAT};
pub use default::{color_sizes, SurfaceConfig};
pub use surface::{Surface, SurfacePixels};
pub(crate) use indexed::FbOps;
pub use indexed::MAX_VIEWPORTS;
pub use multiview::MAX_VIEWS_OVR;
pub use objects::TexAttach;
pub use renderbuffers::Renderbuffer;
pub(crate) use renderbuffers::{component_sizes, srgb_pair};
pub use targets::{AttachmentProxy, ColorTarget, DepthTarget, DrawTargets, NormKind, SplitPart};
pub(crate) use targets::attachment_info;

/// Draw buffers and color attachment points a framebuffer has (`min(GL_MAX_COLOR_ATTACHMENTS, 8)`).
pub const MAX_DRAW_BUFFERS: usize = 8;

/// What is attached to an attachment point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Attachment {
    /// A level of a texture: `layer` is the layer / cube face / 3D slice, `None` for a layered attachment (every
    /// layer of the level: `glFramebufferTexture` of a 3D, array or cube map texture).
    /// `views` (OVR_multiview): the number of views, layers `layer .. layer + views` one per view; 0 otherwise.
    /// `msaa` (EXT_multisampled_render_to_texture): the sample count of the implicit multisample buffer of
    /// `glFramebufferTexture2DMultisampleEXT` (0: none). The engine renders such an attachment single-sampled, which
    /// the extension allows (the multisample buffer may be discarded when it is resolved); the count is what GL
    /// reports and what completeness compares.
    Texture { name: u32, level: u32, layer: Option<u32>, views: u32, msaa: u32 },
    /// A renderbuffer.
    Renderbuffer { name: u32 },
}

impl Attachment {
    /// The texture or renderbuffer name.
    pub fn name(&self) -> u32 {
        match *self {
            Attachment::Texture { name, .. } | Attachment::Renderbuffer { name } => name,
        }
    }

    /// Appends the attachment `a` as words (kind, name, level, layer, views, samples) to `out` (a draw template's key).
    pub(crate) fn key_words(a: &Option<Attachment>, out: &mut Vec<u32>) {
        match *a {
            None => out.extend_from_slice(&[0, 0, 0, 0, 0, 0]),
            Some(Attachment::Texture { name, level, layer, views, msaa }) => out.extend_from_slice(&[1, name, level, layer.unwrap_or(u32::MAX), views, msaa]),
            Some(Attachment::Renderbuffer { name }) => out.extend_from_slice(&[2, name, 0, 0, 0, 0]),
        }
    }

    /// Whether both attach the same object (levels and layers aside).
    pub(crate) fn same_object(&self, other: &Attachment) -> bool {
        matches!((self, other), (Attachment::Texture { name: a, .. }, Attachment::Texture { name: b, .. }) if a == b)
            || matches!((self, other), (Attachment::Renderbuffer { name: a }, Attachment::Renderbuffer { name: b }) if a == b)
    }
}

/// A framebuffer object (name 0: the default framebuffer, which only has draw / read buffer state).
#[derive(Clone, Debug)]
pub struct Framebuffer {
    /// The GL name (0: default framebuffer).
    pub name: u32,
    /// Bound at least once (or created with `glCreateFramebuffers`): `glIsFramebuffer`.
    pub(crate) ever_bound: bool,
    pub(crate) color: [Option<Attachment>; MAX_DRAW_BUFFERS],
    pub(crate) depth: Option<Attachment>,
    pub(crate) stencil: Option<Attachment>,
    pub(crate) draw_buffers: [GLenum; MAX_DRAW_BUFFERS],
    pub(crate) read_buffer: GLenum,
    /// `GL_FRAMEBUFFER_DEFAULT_*` (ARB_framebuffer_no_attachments).
    pub(crate) default_width: u32,
    pub(crate) default_height: u32,
    pub(crate) default_layers: u32,
    pub(crate) default_samples: u32,
    pub(crate) default_fixed_sample_locations: bool,
    /// ARB_sample_locations: the programmable sample location table and switches.
    pub(crate) sample_locations: crate::sample_locations::SampleLocations,
    /// EXT_fragment_shading_rate_attachment (`glFramebufferShadingRateEXT`).
    pub(crate) shading_rate: Option<ShadingRateAttachment>,
    /// The object label (`glObjectLabel`).
    pub label: String,
}

/// The shading rate attachment of a framebuffer (TS `GLFramebuffer.shadingRate`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ShadingRateAttachment {
    /// The texture's name (an immutable `GL_R8UI` 2D or 2D array texture).
    pub texture: u32,
    pub base_layer: u32,
    pub num_layers: u32,
    pub texel_width: u32,
    pub texel_height: u32,
}

impl Framebuffer {
    pub(crate) fn new(name: u32) -> Self {
        let mut draw_buffers = [GL_NONE; MAX_DRAW_BUFFERS];
        draw_buffers[0] = if name == 0 { GL_BACK } else { GL_COLOR_ATTACHMENT0 };
        Framebuffer {
            name,
            ever_bound: name == 0,
            color: [None; MAX_DRAW_BUFFERS],
            depth: None,
            stencil: None,
            draw_buffers,
            read_buffer: if name == 0 { GL_BACK } else { GL_COLOR_ATTACHMENT0 },
            default_width: 0,
            default_height: 0,
            default_layers: 0,
            default_samples: 0,
            default_fixed_sample_locations: false,
            sample_locations: Default::default(),
            shading_rate: None,
            label: String::new(),
        }
    }

    /// The attachment at a color / depth / stencil attachment point (`GL_DEPTH_STENCIL_ATTACHMENT`: the depth one).
    pub(crate) fn attachment_at(&self, point: GLenum) -> Option<Attachment> {
        match point {
            GL_DEPTH_ATTACHMENT | GL_DEPTH_STENCIL_ATTACHMENT => self.depth,
            GL_STENCIL_ATTACHMENT => self.stencil,
            p if (GL_COLOR_ATTACHMENT0..GL_COLOR_ATTACHMENT0 + MAX_DRAW_BUFFERS as u32).contains(&p) => {
                self.color[(p - GL_COLOR_ATTACHMENT0) as usize]
            }
            _ => None,
        }
    }

    /// Every attached attachment: colors, then depth, then stencil.
    pub(crate) fn attachments(&self) -> impl Iterator<Item = Attachment> + '_ {
        self.color.iter().copied().chain([self.depth, self.stencil]).flatten()
    }

    /// The attachment the read buffer names (`None`: `GL_NONE`, a default framebuffer buffer or nothing attached).
    pub(crate) fn read_attachment(&self) -> Option<Attachment> {
        let b = self.read_buffer;
        if (GL_COLOR_ATTACHMENT0..GL_COLOR_ATTACHMENT0 + MAX_DRAW_BUFFERS as u32).contains(&b) {
            self.color[(b - GL_COLOR_ATTACHMENT0) as usize]
        } else {
            None
        }
    }

    /// Points the attachments of texture (or renderbuffer) `from` at `to`.
    pub(crate) fn rename_attachment(&mut self, texture: bool, from: u32, to: u32) {
        for a in self.color.iter_mut().chain([&mut self.depth, &mut self.stencil]) {
            match a {
                Some(Attachment::Texture { name, .. }) if texture && *name == from => *name = to,
                Some(Attachment::Renderbuffer { name }) if !texture && *name == from => *name = to,
                _ => {}
            }
        }
    }

    pub(crate) fn detach(&mut self, f: impl Fn(&Attachment) -> bool) {
        for a in self.color.iter_mut().chain([&mut self.depth, &mut self.stencil]) {
            if a.as_ref().is_some_and(&f) {
                *a = None;
            }
        }
    }
}

/// The framebuffer objects and bindings of a context (framebuffers are container objects: not shared).
#[derive(Debug)]
pub struct FramebufferState {
    pub(crate) objects: ObjectTable<Framebuffer>,
    /// The draw / read framebuffer bindings (0: the default framebuffer).
    pub(crate) draw: u32,
    pub(crate) read: u32,
    /// The renderbuffer bound to `GL_RENDERBUFFER`.
    pub(crate) renderbuffer: u32,
    /// The default framebuffer's textures and its draw / read buffer state.
    pub(crate) default: DefaultFramebuffer,
    /// The surfaces bound as the default framebuffer for drawing / reading (`None`: the context's own buffers).
    pub(crate) draw_surface: Option<std::sync::Arc<Surface>>,
    pub(crate) read_surface: Option<std::sync::Arc<Surface>>,
    pub(crate) default_fb: Framebuffer,
    /// `GL_CLAMP_READ_COLOR`.
    pub(crate) clamp_read_color: GLenum,
    /// OVR_multiview: the view being rendered (`None` outside a per-view loop; see `multiview.rs`).
    pub(crate) mv_view: Option<u32>,
}

impl FramebufferState {
    pub(crate) fn new(adapter: &dyn GraphicsAdapter, width: u32, height: u32, config: SurfaceConfig) -> Self {
        FramebufferState {
            objects: ObjectTable::new(),
            draw: 0,
            read: 0,
            renderbuffer: 0,
            default: DefaultFramebuffer::new(adapter, width, height, config),
            draw_surface: None,
            read_surface: None,
            default_fb: Framebuffer::new(0),
            clamp_read_color: GL_FIXED_ONLY,
            mv_view: None,
        }
    }

    /// The framebuffer `name` (0: the default framebuffer).
    pub(crate) fn get(&self, name: u32) -> Option<&Framebuffer> {
        if name == 0 {
            Some(&self.default_fb)
        } else {
            self.objects.get(name)
        }
    }

    pub(crate) fn get_mut(&mut self, name: u32) -> Option<&mut Framebuffer> {
        if name == 0 {
            Some(&mut self.default_fb)
        } else {
            self.objects.get_mut(name)
        }
    }
}

impl Context {
    /// `min(GL_MAX_COLOR_ATTACHMENTS, 8)`: color attachments and draw buffers.
    pub(crate) fn max_color_attachments(&self) -> u32 {
        (self.limits().max_color_attachments.min(MAX_DRAW_BUFFERS as u64)) as u32
    }

    /// `GL_CLAMP_READ_COLOR` (`GL_TRUE`, `GL_FALSE` or `GL_FIXED_ONLY`).
    pub(crate) fn clamp_read_color(&self) -> GLenum {
        self.framebuffers.clamp_read_color
    }

    /// `glClampColor`: `GL_CLAMP_READ_COLOR` is used by reads; the compatibility profile's vertex and fragment color
    /// clamps are stored for `glGet` (and the fixed-function code).
    pub fn clamp_color(&mut self, target: GLenum, clamp: GLenum) -> GlResult<()> {
        if !matches!(clamp, GL_TRUE | GL_FALSE | GL_FIXED_ONLY) {
            return Err(GlError::invalid_enum("glClampColor: invalid clamp"));
        }
        match target {
            GL_CLAMP_READ_COLOR => {
                self.framebuffers.clamp_read_color = clamp;
                Ok(())
            }
            GL_CLAMP_VERTEX_COLOR | GL_CLAMP_FRAGMENT_COLOR if self.is_compat() => {
                self.set_clamp_color(target, clamp);
                Ok(())
            }
            _ => Err(GlError::invalid_enum("glClampColor: invalid target")),
        }
    }

    /// The name of the draw framebuffer (0: default).
    pub fn draw_framebuffer_name(&self) -> u32 {
        self.framebuffers.draw
    }

    /// The name of the read framebuffer (0: default).
    pub fn read_framebuffer_name(&self) -> u32 {
        self.framebuffers.read
    }

    /// The name of the renderbuffer bound to `GL_RENDERBUFFER`.
    pub fn bound_renderbuffer_name(&self) -> u32 {
        self.framebuffers.renderbuffer
    }
}

/// `glGet*` of framebuffer state (bindings, draw / read buffers); `None`: not a framebuffer pname.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if let Some(r) = indexed::get_state(ctx, pname).or_else(|| multiview::get_state(ctx, pname)) {
        return Some(r);
    }
    let one = |v: Value| Some(Ok(Values::new(&[v])));
    let int = |v: u32| Value::Int(i64::from(v));
    let lim = ctx.tex_limits();
    let compat_or_es = ctx.is_compat() || ctx.is_native_es();
    match pname {
        GL_DRAW_FRAMEBUFFER_BINDING => one(int(ctx.framebuffers.draw)),
        GL_READ_FRAMEBUFFER_BINDING => one(int(ctx.framebuffers.read)),
        GL_RENDERBUFFER_BINDING => one(int(ctx.framebuffers.renderbuffer)),
        GL_DRAW_BUFFER => one(Value::Enum(ctx.framebuffers.get(ctx.framebuffers.draw)?.draw_buffers[0])),
        p if (GL_DRAW_BUFFER0..GL_DRAW_BUFFER0 + MAX_DRAW_BUFFERS as u32).contains(&p) => {
            one(Value::Enum(ctx.framebuffers.get(ctx.framebuffers.draw)?.draw_buffers[(p - GL_DRAW_BUFFER0) as usize]))
        }
        GL_READ_BUFFER => one(Value::Enum(ctx.framebuffers.get(ctx.framebuffers.read)?.read_buffer)),
        GL_MAX_DRAW_BUFFERS | GL_MAX_COLOR_ATTACHMENTS => one(int(ctx.max_color_attachments())),
        GL_MAX_FRAMEBUFFER_WIDTH | GL_MAX_FRAMEBUFFER_HEIGHT => one(int(lim.dim_2d)),
        GL_MAX_FRAMEBUFFER_LAYERS => one(int(lim.layers)),
        GL_MAX_FRAMEBUFFER_SAMPLES | GL_MAX_SAMPLES => one(int(renderbuffers::MAX_SAMPLES)),
        // NV_framebuffer_multisample_coverage: the (coverage samples, color samples) pairs of the supported modes - every
        // supported count with each supported count up to it.
        GL_MAX_MULTISAMPLE_COVERAGE_MODES_NV if !ctx.is_es() => one(int(renderbuffers::coverage_modes().len() as u32)),
        GL_MULTISAMPLE_COVERAGE_MODES_NV if !ctx.is_es() => {
            let v: Vec<Value> = renderbuffers::coverage_modes().into_iter().flat_map(|(c, k)| [int(c), int(k)]).collect();
            Some(Ok(Values::new(&v)))
        }
        // ARB_sample_locations: zero for an incomplete draw framebuffer.
        GL_SAMPLE_LOCATION_SUBPIXEL_BITS_ARB | GL_SAMPLE_LOCATION_PIXEL_GRID_WIDTH_ARB | GL_SAMPLE_LOCATION_PIXEL_GRID_HEIGHT_ARB => {
            one(int(ctx.sample_location_limit(pname)))
        }
        GL_PROGRAMMABLE_SAMPLE_LOCATION_TABLE_SIZE_ARB => one(int(crate::sample_locations::TABLE_SIZE)),
        // AMD_framebuffer_sample_positions: one-pixel pattern and the subsample step.
        GL_PIXELS_PER_SAMPLE_PATTERN_X_AMD | GL_PIXELS_PER_SAMPLE_PATTERN_Y_AMD => one(int(crate::sample_locations::PATTERN_PIXELS)),
        GL_SUBSAMPLE_DISTANCE_AMD => one(Value::Float(f64::from(crate::sample_locations::SUBSAMPLE_DISTANCE))),
        GL_STEREO => one(Value::Bool(ctx.framebuffers.draw == 0 && ctx.surface_config().stereo)),
        // EXT_framebuffer_sRGB: framebuffer objects can encode sRGB; the window system's back buffer is linear.
        GL_FRAMEBUFFER_SRGB_CAPABLE_EXT => one(Value::Bool(ctx.framebuffers.draw != 0)),
        // EXT_packed_float: per component of draw buffer 0, whether it holds signed values (signed normalized, signed
        // integer and 16 / 32-bit float formats).
        GL_RGBA_SIGNED_COMPONENTS_EXT => {
            use crate::formats::ComponentKind::{Float, Sint, Snorm};
            let fb = ctx.framebuffers.draw;
            let draw0 = ctx.framebuffers.get(fb)?.draw_buffers[0];
            let info = if fb == 0 || draw0 < GL_COLOR_ATTACHMENT0 { None } else { ctx.fb_image_info(fb, draw0).and_then(|i| i.info) };
            let signed: [bool; 4] = match info {
                Some(i) => {
                    let sizes = renderbuffers::component_sizes(&i, !ctx.is_es());
                    std::array::from_fn(|k| sizes[k] != 0 && (matches!(i.kind, Sint | Snorm) || (i.kind == Float && matches!(sizes[k], 16 | 32))))
                }
                None => [false; 4],
            };
            Some(Ok(Values::new(&signed.map(|b| Value::Int(i64::from(b))))))
        }
        // EXT_texture_integer `GL_RGBA_INTEGER_MODE_EXT`: some draw buffer holds integer values.
        GL_RGBA_INTEGER_MODE_EXT => {
            let fb = ctx.framebuffers.draw;
            let bufs = ctx.framebuffers.get(fb)?.draw_buffers;
            let integer = bufs.iter().any(|&b| {
                b != GL_NONE
                    && ctx.fb_image_info(fb, b).and_then(|i| i.info).is_some_and(|i| matches!(i.kind, crate::formats::ComponentKind::Sint | crate::formats::ComponentKind::Uint))
            });
            one(Value::Bool(integer))
        }
        // ARB_color_buffer_float `GL_RGBA_FLOAT_MODE_ARB`: some draw buffer holds floating-point values.
        GL_RGBA_FLOAT_MODE_ARB => {
            let fb = ctx.framebuffers.draw;
            let bufs = ctx.framebuffers.get(fb)?.draw_buffers;
            let float = bufs.iter().any(|&b| {
                b != GL_NONE && ctx.fb_image_info(fb, b).and_then(|i| i.info).is_some_and(|i| i.kind == crate::formats::ComponentKind::Float)
            });
            one(Value::Bool(float))
        }
        GL_CLAMP_READ_COLOR => one(Value::Enum(ctx.framebuffers.clamp_read_color)),
        GL_SAMPLES | GL_SAMPLE_BUFFERS => {
            let draw = ctx.framebuffers.draw;
            let (n, ms) = ctx.fb_sample_info(draw);
            let ms = (n > 1 || ms) && ctx.framebuffer_status_mut(draw) == GL_FRAMEBUFFER_COMPLETE;
            one(int(if !ms {
                0
            } else if pname == GL_SAMPLES {
                n
            } else {
                1
            }))
        }
        GL_RED_BITS | GL_GREEN_BITS | GL_BLUE_BITS | GL_ALPHA_BITS | GL_DEPTH_BITS | GL_STENCIL_BITS if compat_or_es => {
            one(int(ctx.framebuffer_bits(pname)))
        }
        GL_IMPLEMENTATION_COLOR_READ_FORMAT | GL_IMPLEMENTATION_COLOR_READ_TYPE => {
            let (f, t) = ctx.color_read_format_type();
            one(Value::Enum(if pname == GL_IMPLEMENTATION_COLOR_READ_FORMAT { f } else { t }))
        }
        _ => None,
    }
}

/// Detaches a deleted texture from the framebuffers bound in the deleting context (GL 4.6 section 5.1.2); other
/// framebuffers keep the name, which reads as detached once the object is gone. Called by `glDeleteTextures` with
/// the share group locked: this must not lock it.
pub(crate) fn on_texture_deleted(ctx: &mut Context, name: u32) {
    let (draw, read) = (ctx.framebuffers.draw, ctx.framebuffers.read);
    for n in [draw, read] {
        if n == 0 {
            continue;
        }
        if let Some(fb) = ctx.framebuffers.objects.get_mut(n) {
            fb.detach(|a| matches!(a, Attachment::Texture { name: t, .. } if *t == name));
        }
    }
}

/// Releases the context's own GPU objects when it is destroyed (and, with the last context of the share group,
/// the renderbuffers).
pub(crate) fn on_context_drop(ctx: &mut Context) {
    if std::sync::Arc::strong_count(&ctx.share) == 1 {
        let share = ctx.share_ref();
        let mut t = share.lock();
        let names: Vec<u32> = t.renderbuffers.iter().map(|(n, _)| n).collect();
        for n in names {
            if let Some(mut rb) = t.renderbuffers.remove(n) {
                let shared = renderbuffers::gpu_shared(&t, &[], rb.gpu);
                rb.release(&mut ctx.stream, shared);
            }
        }
        // (Merged depth / stencil storage may be shared between zombies: release each texture once.)
        let mut released = std::collections::HashSet::new();
        for (_, mut rb) in std::mem::take(&mut t.zombie_renderbuffers) {
            let shared = rb.gpu.is_some_and(|g| !released.insert(g));
            rb.release(&mut ctx.stream, shared);
        }
        for (_, mut tex) in std::mem::take(&mut t.zombie_textures) {
            tex.release(&mut ctx.stream);
        }
    }
}
