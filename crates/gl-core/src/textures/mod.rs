//! Texture objects (GL 4.6 chapter 8): objects, units, storage, uploads, downloads, parameters, clears.
//!
//! * `object`: [`Texture`], [`LevelInfo`], [`TextureParams`] and the helpers other subsystems use (level
//!   extents, GPU level / layer mapping, the view cache, attachment views).
//! * `units`: names, the texture units ([`TextureBindings`]), binding, deletion, image units, and the lookup
//!   [`Context::with_texture`].
//! * `storage`: GPU texture creation (mutable and immutable storage), level consistency and reallocation.
//! * `image`: the `glTexImage*` / `glTexStorage*` / `glTexSubImage*` validation front ends.
//! * `upload`: client data / pixel unpack buffer -> texels -> GPU.
//! * `get`: `glGetTexImage` and friends.
//! * `compressed`, `get_compressed`, `copy_emulated`: compressed images (`glCompressedTex*`, `glGetCompressedTex*`, online
//!   compression, CPU-decoded formats and their copies).
//! * `params`: texture and level parameters.
//! * `clear`: `glClearTex*Image`, `glInvalidateTex*`.
//! * `buffer`: buffer textures (state only: sampling is the draw path's business).
//! * `ms_emulated`: emulated multisample images (one array layer per sample), conversions, MS clears / copies.
//! * `views`: `glTextureView` (views of one GPU texture; other formats of the view class through `alias` groups).
//! * `alias`: texture alias groups (one storage in several texel formats, synchronized by bit copies).
//! * `legacy`: compatibility profile texture state that acts on writes (`GL_GENERATE_MIPMAP`).
//! * `sparse`, `sparse_pages`: sparse textures (ARB_sparse_texture*): page commitment, scrubbing, residency records.
//! * `passes_glue`: the only calls into the internal passes (depth / stencil uploads and depth reads).
//!
//! GPU layout (as the TS engine): 1D textures are 2D textures of height 1, 1D arrays 2D arrays of height 1,
//! cube maps 2D arrays of 6 layers (cube arrays: 6 x N), 3D textures 3D. Level 0 sizes live in
//! [`Texture::width`] / `height` / `depth` (`depth`: layers or depth).
//!
//! Locking: commands run inside [`Context::with_texture`], which holds the share group's lock while the closure
//! runs. The closure gets `&mut Context` as well as the texture and must NOT call anything that locks the share
//! group (`pixel_unpack_data`, `buffer_written_by_gpu`, ... run before or after it).

pub(crate) mod alias;
mod attrib;
mod border;
mod buffer;
mod clear;
mod compressed;
mod copy_emulated;
mod copy_image;
mod es;
mod ext_dsa;
pub(crate) mod get;
mod get_compressed;
mod image;
mod immutable;
mod internalformat;
mod legacy;
mod mipmap;
mod ms_clear;
mod ms_emulated;
mod object;
mod params;
mod passes_glue;
mod proxy;
mod sparse;
mod sparse_pages;
mod storage;
mod units;
mod upload;
mod views;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlResult};

pub use ms_emulated::MsEmu;
pub use object::{BorderKind, LevelInfo, Texture, TextureParams};
pub(crate) use object::SliceMirror;
pub use params::{param_len, ParamVariant};
pub(crate) use sparse::SparseCtx;
pub use units::{ImageUnit, TexRef};
pub(crate) use units::IMAGE_UNIT_FORMATS;

pub(crate) use attrib::TextureAttrib;
pub(crate) use ms_emulated::{ms_usage, needs_emulation, MsObj};
pub(crate) use upload::Region;
pub(crate) use image::compressed_sub_region_ok;
pub(crate) use es::{bgra_storage as es_bgra_storage, es2_unrenderable, copy_tex_image_error as es_copy_tex_image_error, client_type_ok as es_client_type_ok, es_color_renderable, es_depth_stencil_renderable, es_read_format_ok, es_renderable};
pub(crate) use params::{buffer_texel_size, sampler_state_value, set_sampler_state};

/// `GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS` (96: the ES 3.2 minimum with geometry and tessellation, 6 stages x 16).
pub const MAX_TEXTURE_UNITS: usize = 96;
/// `GL_MAX_IMAGE_UNITS`.
pub const MAX_IMAGE_UNITS: usize = 8;
/// `GL_MAX_3D_TEXTURE_SIZE` cap (the TS engine's: deeper 3D render targets stall Dawn / Vulkan).
pub const MAX_3D_TEXTURE_SIZE: u64 = 2048;
/// `GL_MAX_TEXTURE_SIZE` cap (the TS engine's: a 32768 square would be 4 GiB).
pub const MAX_2D_TEXTURE_SIZE: u64 = 16384;
/// `GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT`.
pub const TEXTURE_BUFFER_OFFSET_ALIGNMENT: u64 = 256;
/// Texture storage larger than this is `GL_OUT_OF_MEMORY` up front (WebGPU reports OOM asynchronously).
pub(crate) const MAX_TEXTURE_BYTES: u64 = 1 << 30;

/// The texture targets with a binding point per unit.
pub(crate) const TARGETS: [GLenum; 11] = [
    GL_TEXTURE_1D,
    GL_TEXTURE_2D,
    GL_TEXTURE_3D,
    GL_TEXTURE_1D_ARRAY,
    GL_TEXTURE_2D_ARRAY,
    GL_TEXTURE_RECTANGLE,
    GL_TEXTURE_CUBE_MAP,
    GL_TEXTURE_CUBE_MAP_ARRAY,
    GL_TEXTURE_BUFFER,
    GL_TEXTURE_2D_MULTISAMPLE,
    GL_TEXTURE_2D_MULTISAMPLE_ARRAY,
];

/// Index of a texture target in [`TARGETS`].
pub(crate) fn target_index(target: GLenum) -> Option<usize> {
    TARGETS.iter().position(|&t| t == target)
}

/// Whether `t` is a texture target (cube faces are not).
pub(crate) fn is_texture_target(t: GLenum) -> bool {
    target_index(t).is_some()
}

/// Whether `t` is one of the six cube map face targets.
pub(crate) fn is_cube_face(t: GLenum) -> bool {
    (GL_TEXTURE_CUBE_MAP_POSITIVE_X..=GL_TEXTURE_CUBE_MAP_NEGATIVE_Z).contains(&t)
}

/// The cube map face index (0-5) of a face target (meaningless for other targets).
pub(crate) fn cube_face_index(t: GLenum) -> u32 {
    t.wrapping_sub(GL_TEXTURE_CUBE_MAP_POSITIVE_X)
}

/// Whether `target` is a multisample texture target.
pub(crate) fn is_multisample_target(t: GLenum) -> bool {
    t == GL_TEXTURE_2D_MULTISAMPLE || t == GL_TEXTURE_2D_MULTISAMPLE_ARRAY
}

/// The targets a texture view of a texture of target `t` may have (GL 4.6 table 8.21).
pub(crate) fn valid_view_targets(t: GLenum) -> &'static [GLenum] {
    match t {
        GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY => &[GL_TEXTURE_1D, GL_TEXTURE_1D_ARRAY],
        GL_TEXTURE_2D => &[GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY],
        GL_TEXTURE_3D => &[GL_TEXTURE_3D],
        GL_TEXTURE_RECTANGLE => &[GL_TEXTURE_RECTANGLE],
        GL_TEXTURE_CUBE_MAP | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => {
            &[GL_TEXTURE_CUBE_MAP, GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP_ARRAY]
        }
        GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => &[GL_TEXTURE_2D_MULTISAMPLE, GL_TEXTURE_2D_MULTISAMPLE_ARRAY],
        _ => &[],
    }
}

/// The targets of `glTexImage{1,2,3}D` and friends: dimension 1, 2 (cube faces included) or 3.
pub(crate) fn valid_target_for_dims(target: GLenum, dims: u32) -> bool {
    match dims {
        1 => target == GL_TEXTURE_1D,
        2 => matches!(target, GL_TEXTURE_2D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE) || is_cube_face(target),
        _ => matches!(target, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY),
    }
}

/// Where client pixels of an upload come from.
#[derive(Clone, Copy, Debug)]
pub enum PixelSrc<'a> {
    /// A null pointer: no data (storage is specified, contents undefined).
    None,
    /// Client memory (at least [`Context::unpack_image_size`] bytes when valid).
    Client(&'a [u8]),
    /// A byte offset into the buffer bound to `GL_PIXEL_UNPACK_BUFFER`.
    Offset(u64),
}

/// Where a texture download writes.
#[derive(Debug)]
pub enum PixelDst<'a> {
    /// A null pointer: nothing is written (the command still validates).
    None,
    /// Client memory (the size [`Context::get_tex_image_size`] returns).
    Client(&'a mut [u8]),
    /// Client memory that stays valid until the command's deferred completion (see `readback.rs`): in try-sync
    /// mode a readback that is not complete yet does not block, it finishes through
    /// [`Context::complete_deferred`](crate::Context::complete_deferred).
    Deferred(crate::readback::ClientMem),
    /// A byte offset into the buffer bound to `GL_PIXEL_PACK_BUFFER`.
    Offset(u64),
}

/// The texture units and texture bindings of a context.
#[derive(Debug)]
pub struct TextureBindings {
    /// The active unit (`GL_ACTIVE_TEXTURE - GL_TEXTURE0`).
    pub(crate) active: usize,
    units: Vec<units::Unit>,
    /// The default texture objects (name 0) per target: per-context state, not shared.
    pub(crate) defaults: HashMap<GLenum, Texture>,
    pub(crate) images: Vec<ImageUnit>,
    /// The initial state of an image unit (what unbinding resets to).
    pub(crate) unbound_image: ImageUnit,
    /// The results of the last proxy texture commands.
    pub(crate) proxies: proxy::ProxyState,
}

impl Default for TextureBindings {
    fn default() -> Self {
        TextureBindings::new(false)
    }
}

impl TextureBindings {
    /// The bindings of a new context (`es`: OpenGL ES, whose image units start with `GL_R32UI` instead of
    /// `GL_R8`).
    pub(crate) fn new(es: bool) -> Self {
        let unbound = ImageUnit { format: if es { GL_R32UI } else { GL_R8 }, ..ImageUnit::default() };
        TextureBindings {
            active: 0,
            units: vec![units::Unit::default(); MAX_TEXTURE_UNITS],
            defaults: HashMap::new(),
            images: vec![unbound; MAX_IMAGE_UNITS],
            unbound_image: unbound,
            proxies: proxy::ProxyState::default(),
        }
    }
}

/// The device limits of textures as GL sees them (capped as the TS engine does).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TexLimits {
    pub dim_2d: u32,
    pub dim_3d: u32,
    pub layers: u32,
    /// Texels of a buffer texture (`GL_MAX_TEXTURE_BUFFER_SIZE`): rows of 4096 in a 2D texture of the device's own size (one texture, not pieces).
    pub buffer_texels: u64,
}

impl TexLimits {
    pub fn of(limits: &gpu::Limits) -> Self {
        let cap = |v: u64, c: u64| v.min(c).min(u64::from(u32::MAX)) as u32;
        TexLimits {
            dim_2d: cap(limits.max_texture_dimension_2d, MAX_2D_TEXTURE_SIZE),
            dim_3d: cap(limits.max_texture_dimension_3d, MAX_3D_TEXTURE_SIZE),
            layers: cap(limits.max_texture_array_layers, u64::from(u32::MAX)),
            buffer_texels: 4096 * u64::from(cap(limits.max_texture_dimension_2d, MAX_2D_TEXTURE_SIZE)),
        }
    }
}

impl Context {
    /// The device limits of textures (`GL_MAX_TEXTURE_SIZE` etc.).
    pub(crate) fn tex_limits(&self) -> TexLimits {
        let mut l = TexLimits::of(self.limits());
        l.buffer_texels = TexLimits::of(self.adapter.device_limits()).buffer_texels.min(l.buffer_texels);
        // (A buffer texture of that many texels of the largest format, 16 bytes, is a buffer the device has, with the 16 bytes past each
        // store (`gpu_size_of`): GL 4.6 8.9.)
        let max_store = self.limits().max_buffer_size.min(self.adapter.device_limits().max_buffer_size).saturating_sub(16);
        // (A power of two, as the other sizes, so that a buffer of the maximum size divides into rows like a texture's.)
        let fit = (max_store / 16).max(1);
        l.buffer_texels = l.buffer_texels.min(1u64 << (63 - fit.leading_zeros())).max(65536);
        l
    }

    /// The name of the texture bound to `target` on unit `unit` (0: none, the default texture is used).
    pub fn bound_texture_name(&self, unit: usize, target: GLenum) -> u32 {
        self.textures.bound_name(unit, target)
    }

    /// The sampler object bound to unit `unit` (0: none).
    pub fn bound_sampler_name(&self, unit: usize) -> u32 {
        self.textures.sampler_name(unit)
    }

    /// The active texture unit.
    pub fn active_texture_unit(&self) -> usize {
        self.textures.active
    }
}

/// `glGet*` of texture state (active unit, bindings, limits); `None`: not a texture pname.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let l = ctx.tex_limits();
    let lim = ctx.limits();
    let per_stage = lim.max_sampled_textures_per_shader_stage.min(lim.max_samplers_per_shader_stage) as i64;
    let one = |v: Value| Some(Ok(Values::new(&[v])));
    let b = &ctx.textures;
    let binding = |t: GLenum| one(Value::Int(i64::from(b.bound_name(b.active, t))));
    match pname {
        GL_ACTIVE_TEXTURE => one(Value::Enum(GL_TEXTURE0 + b.active as u32)),
        GL_TEXTURE_BINDING_1D => binding(GL_TEXTURE_1D),
        GL_TEXTURE_BINDING_2D => binding(GL_TEXTURE_2D),
        GL_TEXTURE_BINDING_3D => binding(GL_TEXTURE_3D),
        GL_TEXTURE_BINDING_1D_ARRAY => binding(GL_TEXTURE_1D_ARRAY),
        GL_TEXTURE_BINDING_2D_ARRAY => binding(GL_TEXTURE_2D_ARRAY),
        GL_TEXTURE_BINDING_RECTANGLE => binding(GL_TEXTURE_RECTANGLE),
        GL_TEXTURE_BINDING_CUBE_MAP => binding(GL_TEXTURE_CUBE_MAP),
        GL_TEXTURE_BINDING_CUBE_MAP_ARRAY => binding(GL_TEXTURE_CUBE_MAP_ARRAY),
        GL_TEXTURE_BINDING_BUFFER => binding(GL_TEXTURE_BUFFER),
        GL_TEXTURE_BINDING_2D_MULTISAMPLE => binding(GL_TEXTURE_2D_MULTISAMPLE),
        GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY => binding(GL_TEXTURE_2D_MULTISAMPLE_ARRAY),
        GL_SAMPLER_BINDING => one(Value::Int(i64::from(b.sampler_name(b.active)))),
        // ARB_texture_buffer_object: the buffer and the internal format of the buffer texture bound to the active unit.
        GL_TEXTURE_BUFFER_DATA_STORE_BINDING | GL_TEXTURE_BUFFER_FORMAT_ARB => {
            let name = b.bound_name(b.active, GL_TEXTURE_BUFFER);
            let compat = ctx.is_compat();
            let bt = ctx.share.lock().textures.get(name).and_then(|t| t.buffer);
            if pname == GL_TEXTURE_BUFFER_DATA_STORE_BINDING {
                one(Value::Int(i64::from(bt.map_or(0, |t| t.buffer))))
            } else {
                // (GL_LUMINANCE8 in the compatibility profile, as the TypeScript engine reports.)
                let fallback = if compat { 0x8040 } else { GL_R8 };
                one(Value::Enum(bt.map(|t| t.internal_format).filter(|&f| f != 0).unwrap_or(fallback)))
            }
        }
        GL_MAX_3D_TEXTURE_SIZE => one(Value::Int(i64::from(l.dim_3d))),
        GL_MAX_ARRAY_TEXTURE_LAYERS => one(Value::Int(i64::from(l.layers))),
        GL_MAX_CUBE_MAP_TEXTURE_SIZE | GL_MAX_RECTANGLE_TEXTURE_SIZE => one(Value::Int(i64::from(l.dim_2d))),
        GL_MAX_TEXTURE_BUFFER_SIZE => one(Value::Int(l.buffer_texels as i64)),
        GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT => one(Value::Int(TEXTURE_BUFFER_OFFSET_ALIGNMENT as i64)),
        GL_MAX_TEXTURE_IMAGE_UNITS
        | GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS
        | GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS
        | GL_MAX_GEOMETRY_TEXTURE_IMAGE_UNITS
        | GL_MAX_TESS_CONTROL_TEXTURE_IMAGE_UNITS
        | GL_MAX_TESS_EVALUATION_TEXTURE_IMAGE_UNITS => one(Value::Int(per_stage)),
        GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS => one(Value::Int(MAX_TEXTURE_UNITS as i64)),
        GL_MAX_TEXTURE_LOD_BIAS | GL_MAX_TEXTURE_MAX_ANISOTROPY => one(Value::Float(16.0)),
        GL_MAX_COLOR_TEXTURE_SAMPLES | GL_MAX_DEPTH_TEXTURE_SAMPLES | GL_MAX_INTEGER_SAMPLES => one(Value::Int(32)),
        GL_MAX_IMAGE_UNITS => one(Value::Int(MAX_IMAGE_UNITS as i64)),
        _ => None,
    }
}

/// `glGet*i_v` of indexed texture state (image unit bindings); `None`: not a texture pname.
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    // The texture and sampler bindings of a texture unit (GL 4.6 table 23.8, indexed by unit).
    let target = match pname {
        GL_TEXTURE_BINDING_1D => Some(GL_TEXTURE_1D),
        GL_TEXTURE_BINDING_2D => Some(GL_TEXTURE_2D),
        GL_TEXTURE_BINDING_3D => Some(GL_TEXTURE_3D),
        GL_TEXTURE_BINDING_1D_ARRAY => Some(GL_TEXTURE_1D_ARRAY),
        GL_TEXTURE_BINDING_2D_ARRAY => Some(GL_TEXTURE_2D_ARRAY),
        GL_TEXTURE_BINDING_RECTANGLE => Some(GL_TEXTURE_RECTANGLE),
        GL_TEXTURE_BINDING_CUBE_MAP => Some(GL_TEXTURE_CUBE_MAP),
        GL_TEXTURE_BINDING_CUBE_MAP_ARRAY => Some(GL_TEXTURE_CUBE_MAP_ARRAY),
        GL_TEXTURE_BINDING_BUFFER => Some(GL_TEXTURE_BUFFER),
        GL_TEXTURE_BINDING_2D_MULTISAMPLE => Some(GL_TEXTURE_2D_MULTISAMPLE),
        GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY => Some(GL_TEXTURE_2D_MULTISAMPLE_ARRAY),
        GL_SAMPLER_BINDING => Some(0),
        _ => None,
    };
    if let Some(target) = target {
        let unit = index as usize;
        if unit >= MAX_TEXTURE_UNITS {
            return Some(Err(crate::GlError::invalid_value(format!("glGet*i_v: index {index} out of range"))));
        }
        let b = &ctx.textures;
        let name = if target == 0 { b.sampler_name(unit) } else { b.bound_name(unit, target) };
        return Some(Ok(Values::new(&[Value::Int(i64::from(name))])));
    }
    units::image_unit_state(ctx, pname, index)
}

/// Releases the context's own GPU objects when it is destroyed (the default textures; when it is the last context
/// of its share group also the shared textures).
pub(crate) fn on_context_drop(ctx: &mut Context) {
    ctx.sparse.release(&mut ctx.stream);
    let defaults: Vec<Texture> = ctx.textures.defaults.drain().map(|(_, t)| t).collect();
    for mut t in defaults {
        t.release(&mut ctx.stream);
    }
    if std::sync::Arc::strong_count(&ctx.share) == 1 {
        let share = ctx.share_ref();
        let mut t = share.lock();
        let names: Vec<u32> = t.textures.iter().map(|(n, _)| n).collect();
        for n in names {
            if let Some(mut tex) = t.textures.remove(n) {
                tex.release(&mut ctx.stream);
            }
        }
    }
}
