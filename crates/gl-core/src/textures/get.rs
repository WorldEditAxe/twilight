//! Texture image readback: `glGetTexImage`, `glGetnTexImage`, `glGetTextureImage`, `glGetTextureSubImage`
//! (port of `src/gl/textures/get-image.ts`). These commands block (they are on the blocking list).
//!
//! Each command validates inside `with_texture` (copying what it needs out of the texture), then reads the texels
//! back (read steps, `readback.rs`, in bands of rows to bound the staging memory) and converts them into client
//! memory, or into the pixel pack buffer. When the GPU texel layout equals the requested client layout (an identity
//! conversion), the copy goes from the texture into the pack buffer without any readback: straight when the rows
//! are 256-byte aligned, otherwise through a scratch buffer and one buffer copy per row. Natively compressed
//! textures are read as blocks and decoded (`get_compressed.rs`). `GL_PACK_INVERT_MESA` reverses the rows of each
//! image (in the conversion, or by copying rows in reverse order).

use gpu::{BufferCopy, Command, Extent3d, Origin3d, ReadSource, TextureAspect, TextureCopy, TextureId};

use super::get_compressed::{readback_info, CompressedRegion};
use super::object::Texture;
use super::passes_glue;
use crate::passes::StagedTexels;
use crate::readback::{ClientMem, OutMem, ReadStep, StepFn};
use super::upload::format_error;
use super::{cube_face_index, is_cube_face, PixelDst, TexRef};
use crate::enums::*;
use crate::formats::{
    client_datum_size, client_desc, client_image_segments, client_image_size, compute_layout, convert_readback, format_type_error,
    gpu_desc, is_integer_client_format, Chan, ClientKind, ComponentKind, FormatInfo, TexelLayout,
};
use crate::state::PixelStore;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Bytes of staging memory one readback band may use.
const READBACK_BATCH_BYTES: u64 = 32 << 20;

/// What a texture readback covers, as the command specifies it.
#[derive(Clone, Copy, Debug)]
enum Area {
    /// The whole image of `level` (`glGetTexImage`, `glGetTextureImage`).
    Whole,
    /// A box of it (`glGetTextureSubImage`).
    Sub { x: i32, y: i32, z: i32, w: i32, h: i32, d: i32 },
}

/// Everything a readback needs from the texture, copied out under the share lock.
#[derive(Clone, Copy, Debug)]
struct Plan {
    gpu: TextureId,
    info: FormatInfo,
    mip: u32,
    /// GPU layer (or 3D slice) of the first image.
    layer0: u32,
    x: u32,
    /// GPU y of the first row (0 for 1D arrays, whose rows are layers).
    y: u32,
    w: u32,
    /// Rows per image (GL rows of the destination: layers of a 1D array count in `layers`).
    rows: u32,
    layers: u32,
    one_d_array: bool,
    store: PixelStore,
    format: GLenum,
    type_: GLenum,
    /// Bytes of client memory the transfer touches.
    need: usize,
    /// Size of the level (the shader staging of depth / stencil reads needs it).
    level_size: (u32, u32),
}

fn pack_datum(type_: GLenum) -> u64 {
    u64::from(client_datum_size(type_).clamp(1, 4))
}

/// Whether the client `(format, type)` layout equals the texel layout of the format, so that texel rows can be
/// copied to the client as they are (a conservative version of the converter's identity test).
pub(super) fn layouts_identical(info: &FormatInfo, format: GLenum, type_: GLenum, store: &PixelStore) -> bool {
    if store.swap_bytes || !cfg!(target_endian = "little") || info.legacy.is_some() || info.depth || info.stencil {
        return false;
    }
    let Some(d) = client_desc(format, type_) else { return false };
    let g = gpu_desc(info.gpu);
    let TexelLayout::Chan(c) = g.layout else { return false };
    if d.kind != ClientKind::Color || d.packed || d.n != usize::from(g.n) || info.components != g.n || d.slots[..d.n] != g.order[..d.n] {
        return false;
    }
    let int = d.integer;
    let ok = match c {
        Chan::U8N => type_ == GL_UNSIGNED_BYTE && !int,
        Chan::U8 => type_ == GL_UNSIGNED_BYTE && int,
        Chan::S8N => type_ == GL_BYTE && !int,
        Chan::S8 => type_ == GL_BYTE && int,
        Chan::U16N => type_ == GL_UNSIGNED_SHORT && !int,
        Chan::U16 => type_ == GL_UNSIGNED_SHORT && int,
        Chan::S16N => type_ == GL_SHORT && !int,
        Chan::S16 => type_ == GL_SHORT && int,
        Chan::F16 => type_ == GL_HALF_FLOAT,
        Chan::F32 => type_ == GL_FLOAT,
        Chan::U32 => type_ == GL_UNSIGNED_INT && int,
        Chan::S32 => type_ == GL_INT && int,
        Chan::St8 => false,
    };
    ok && matches!(info.kind, ComponentKind::Uint | ComponentKind::Sint) == int
}

impl Context {
    /// `glGetTexImage`: the whole image of `level` of the texture bound to `target`.
    pub fn get_tex_image(&mut self, target: GLenum, level: i32, format: GLenum, type_: GLenum, dst: PixelDst<'_>) -> GlResult<()> {
        self.get_image(TexRef::Bound(target), "glGetTexImage", level, Area::Whole, format, type_, Some(dst)).map(|_| ())
    }

    /// Bytes `glGetTexImage` writes (after the validation of the command; errors as the command's).
    pub fn get_tex_image_size(&mut self, target: GLenum, level: i32, format: GLenum, type_: GLenum) -> GlResult<usize> {
        self.get_image(TexRef::Bound(target), "glGetTexImage", level, Area::Whole, format, type_, None)
    }

    /// `glGetTextureImage`.
    pub fn get_texture_image(&mut self, texture: u32, level: i32, format: GLenum, type_: GLenum, dst: PixelDst<'_>) -> GlResult<()> {
        self.get_image(TexRef::Named(texture), "glGetTextureImage", level, Area::Whole, format, type_, Some(dst)).map(|_| ())
    }

    /// Bytes `glGetTextureImage` writes.
    pub fn get_texture_image_size(&mut self, texture: u32, level: i32, format: GLenum, type_: GLenum) -> GlResult<usize> {
        self.get_image(TexRef::Named(texture), "glGetTextureImage", level, Area::Whole, format, type_, None)
    }

    /// `glGetTextureSubImage`.
    #[allow(clippy::too_many_arguments)]
    pub fn get_texture_sub_image(
        &mut self,
        texture: u32,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        format: GLenum,
        type_: GLenum,
        dst: PixelDst<'_>,
    ) -> GlResult<()> {
        let area = Area::Sub { x, y, z, w, h, d };
        self.get_image(TexRef::Named(texture), "glGetTextureSubImage", level, area, format, type_, Some(dst)).map(|_| ())
    }

    /// Bytes `glGetTextureSubImage` writes.
    pub fn get_texture_sub_image_size(&mut self, texture: u32, level: i32, (x, y, z): (i32, i32, i32), (w, h, d): (i32, i32, i32), format: GLenum, type_: GLenum) -> GlResult<usize> {
        let area = Area::Sub { x, y, z, w, h, d };
        self.get_image(TexRef::Named(texture), "glGetTextureSubImage", level, area, format, type_, None)
    }

    /// Validates a readback and, with a destination, performs it. Returns the bytes of client memory involved.
    #[allow(clippy::too_many_arguments)]
    fn get_image(&mut self, r: TexRef, cmd: &'static str, level: i32, area: Area, format: GLenum, type_: GLenum, dst: Option<PixelDst<'_>>) -> GlResult<usize> {
        self.scrub_sparse();
        if let TexRef::Bound(target) = r {
            let ok = matches!(
                target,
                GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_3D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_RECTANGLE
            ) || is_cube_face(target);
            if !ok {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
            }
        }
        let plan = self.with_texture(r, cmd, |ctx, tex| ctx.plan_get_image(cmd, r, tex, level, area, format, type_))?;
        let Some(dst) = dst else { return Ok(plan.need) };
        self.read_image(cmd, &plan, dst)?;
        Ok(plan.need)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_get_image(&mut self, cmd: &str, r: TexRef, tex: &mut Texture, level: i32, area: Area, format: GLenum, type_: GLenum) -> GlResult<Plan> {
        let (compat, es) = (self.is_compat(), self.is_es());
        let dsa = matches!(r, TexRef::Named(_));
        let call_target = if let TexRef::Bound(t) = r { t } else { tex.target };
        let face_call = is_cube_face(call_target);
        let tt = tex.target;
        if dsa && !matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_3D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_RECTANGLE) {
            return Err(GlError::invalid_operation(format!("{cmd}: the texture target cannot be read back")));
        }
        if level >= 0 {
            self.restore_orphan_level(tex, level as u32);
        }
        let max_index = self.max_level_index(tt);
        // Level checks differ per command.
        let li = if level >= 0 { tex.level_info(level as u32).copied() } else { None };
        let (x, y, z, w, h, d) = match area {
            Area::Whole => {
                let Some(li) = li else {
                    return Err(match (dsa, level < 0 || level as u32 > max_index || (tt == GL_TEXTURE_RECTANGLE && level != 0)) {
                        (true, false) => GlError::invalid_operation(format!("{cmd}: level not defined")),
                        _ => GlError::invalid_value(format!("{cmd}: level not defined")),
                    });
                };
                let level = level as u32;
                if dsa && !cube_level_complete(tex, level) {
                    return Err(GlError::invalid_operation(format!("{cmd}: the cube map is not cube complete")));
                }
                let d = match tt {
                    GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => tex.depth,
                    GL_TEXTURE_3D => (tex.depth >> level).max(1),
                    GL_TEXTURE_CUBE_MAP if dsa => 6,
                    _ => 1,
                };
                // A face of an incomplete cube map has its own size: no more than it is returned.
                let face = if face_call { tex.cube_faces.get(&(level * 6 + cube_face_index(call_target))) } else { None };
                let w = face.map_or(li.width, |f| f.width.min(li.width));
                let hh = face.map_or(li.height, |f| f.height.min(li.height));
                let h = match tt {
                    GL_TEXTURE_1D => 1,
                    GL_TEXTURE_1D_ARRAY => tex.depth,
                    _ => hh,
                };
                (0, 0, 0, w, h, if face_call { 1 } else { d })
            }
            Area::Sub { x, y, z, w, h, d } => {
                self.check_sub_image_region(cmd, tex, level, (x, y, z), (w, h, d))?;
                if !cube_level_complete(tex, level as u32) {
                    return Err(GlError::invalid_operation(format!("{cmd}: the cube map is not cube complete")));
                }
                (x as u32, y as u32, z as u32, w as u32, h as u32, d as u32)
            }
        };
        let level = level as u32;
        let ft_err = format_type_error(format, type_, compat, !es);
        if ft_err != 0 {
            return Err(GlError {
                code: ft_err,
                message: format!("{cmd}: invalid format/type 0x{format:X}/0x{type_:X}").into(),
            });
        }
        let (Some(gpu), Some(info)) = (tex.gpu, tex.format) else {
            return Err(GlError::invalid_operation(format!("{cmd}: texture has no storage")));
        };
        // (`gpu` is read: refresh the copy of an alias group.)
        self.alias_sync(tex);
        // CPU-decoded compressed formats hold plain texels on the GPU.
        let info = readback_info(&info);
        // GL 4.6 8.11.4: the format must match the base internal format's kind.
        let bad = match format {
            GL_DEPTH_COMPONENT => !info.depth,
            GL_STENCIL_INDEX => !info.stencil,
            GL_DEPTH_STENCIL => !(info.depth && info.stencil),
            _ => info.depth || info.stencil || is_integer_client_format(format) != matches!(info.kind, ComponentKind::Sint | ComponentKind::Uint),
        };
        if bad {
            return Err(GlError::invalid_operation(format!("{cmd}: format 0x{format:X} does not match the texture's internal format")));
        }
        let one_d_array = tt == GL_TEXTURE_1D_ARRAY;
        let level_size = {
            let e = tex.gpu_extent(level);
            (e.width, e.height)
        };
        let (layers, rows, y_gpu, layer_gl) = if face_call {
            (1, h, y, cube_face_index(call_target))
        } else if one_d_array {
            (h, 1, 0, y)
        } else if matches!(tt, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_CUBE_MAP) {
            (d, h, y, z)
        } else {
            (1, h, y, 0)
        };
        let mut store = self.state.pack;
        let multi_image = matches!(tt, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY) || (tt == GL_TEXTURE_CUBE_MAP && !face_call);
        if !multi_image {
            store.image_height = 0;
            store.skip_images = 0;
        }
        let need = client_image_size(w, h, if one_d_array { 1 } else { layers }, format, type_, &store).unwrap_or(u64::MAX);
        let need = usize::try_from(need).map_err(|_| GlError::invalid_operation(format!("{cmd}: image too large")))?;
        if w == 0 || h == 0 || d == 0 {
            return Ok(Plan { gpu, info, mip: tex.gpu_level(level), layer0: 0, x, y: y_gpu, w, rows, layers: 0, one_d_array, store, format, type_, need, level_size });
        }
        let layer0 = if tt == GL_TEXTURE_3D { layer_gl } else { tex.gpu_layer(layer_gl) };
        Ok(Plan { gpu, info, mip: tex.gpu_level(level), layer0, x, y: y_gpu, w, rows, layers, one_d_array, store, format, type_, need, level_size })
    }

    /// The `glGetTextureSubImage` region checks (GL 4.6 8.11.4).
    fn check_sub_image_region(&self, cmd: &str, tex: &Texture, level: i32, (x, y, z): (i32, i32, i32), (w, h, d): (i32, i32, i32)) -> GlResult<()> {
        let tt = tex.target;
        if tt == GL_TEXTURE_BUFFER || super::is_multisample_target(tt) {
            return Err(GlError::invalid_operation(format!("{cmd}: buffer and multisample textures have no images to read")));
        }
        if level < 0 || level as u32 > self.max_level_index(tt) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
        }
        if x < 0 || y < 0 || z < 0 || w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
        }
        if tt == GL_TEXTURE_1D && (y != 0 || h != 1) {
            return Err(GlError::invalid_value(format!("{cmd}: 1D textures need yoffset 0 and height 1")));
        }
        if matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE) && (z != 0 || d != 1) {
            return Err(GlError::invalid_value(format!("{cmd}: this target needs zoffset 0 and depth 1")));
        }
        let Some(li) = tex.level_info(level as u32).filter(|_| tex.gpu.is_some()) else {
            // An undefined level has no texels (as in Mesa): a non-empty region exceeds it.
            if w != 0 && h != 0 && d != 0 {
                return Err(GlError::invalid_value(format!("{cmd}: level {level} is not defined")));
            }
            return Err(GlError::invalid_value(format!("{cmd}: level {level} is not defined")));
        };
        let lh = match tt {
            GL_TEXTURE_1D => 1,
            GL_TEXTURE_1D_ARRAY => tex.depth,
            _ => li.height,
        };
        let ld = match tt {
            GL_TEXTURE_3D => (tex.depth >> level).max(1),
            GL_TEXTURE_CUBE_MAP => 6,
            GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => tex.depth,
            _ => 1,
        };
        if i64::from(x) + i64::from(w) > i64::from(li.width) || i64::from(y) + i64::from(h) > i64::from(lh) || i64::from(z) + i64::from(d) > i64::from(ld) {
            return Err(GlError::invalid_value(format!("{cmd}: region exceeds the image")));
        }
        Ok(())
    }

    /// Reads the planned region and writes it to `dst` (a [`PixelDst::Deferred`] destination may complete later,
    /// see `readback.rs`).
    fn read_image(&mut self, cmd: &'static str, p: &Plan, dst: PixelDst<'_>) -> GlResult<()> {
        let need = p.need as u64;
        match dst {
            PixelDst::None => Ok(()),
            PixelDst::Client(out) => {
                if (out.len() as u64) < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: destination too small")));
                }
                if p.layers == 0 {
                    return Ok(());
                }
                let steps = self.plan_image_steps(cmd, p, OutMem::Client(ClientMem::from_slice(&mut out[..p.need])))?;
                self.run_read_steps(steps, cmd, false)
            }
            PixelDst::Deferred(mem) => {
                if (mem.len() as u64) < need {
                    return Err(GlError::invalid_operation(format!("{cmd}: destination too small")));
                }
                if p.layers == 0 {
                    return Ok(());
                }
                let steps = self.plan_image_steps(cmd, p, OutMem::Client(mem))?;
                self.run_read_steps(steps, cmd, true)
            }
            PixelDst::Offset(off) => {
                if off % pack_datum(p.type_) != 0 {
                    return Err(GlError::invalid_operation(format!("{cmd}: pack buffer offset is not a multiple of the type size")));
                }
                let Some(target) = self.pixel_pack_target(off, need, cmd)? else {
                    return Err(GlError::invalid_operation(format!("{cmd}: no destination")));
                };
                if p.layers == 0 {
                    return Ok(());
                }
                if self.try_copy_to_pack_buffer(p, &target) {
                    self.buffer_written_by_gpu(target.name);
                    return Ok(());
                }
                // Bytes skipped by the pack layout keep their contents.
                let gaps = client_image_segments(p.w, p.rows, if p.one_d_array { 1 } else { p.layers }, p.format, p.type_, &p.store).is_some();
                let buf = if gaps { self.read_buffer_range(target.name, off, need, cmd)? } else { vec![0u8; p.need] };
                let out = OutMem::shared(buf);
                let mut steps = self.plan_image_steps(cmd, p, out.clone())?;
                let name = target.name;
                steps.push(ReadStep {
                    srcs: Vec::new(),
                    staged: Vec::new(),
                    apply: Box::new(move |ctx, _| {
                        ctx.write_buffer_bytes(name, off, &out.take_shared());
                        Ok(())
                    }),
                });
                self.run_read_steps(steps, cmd, true)
            }
        }
    }

    /// The steps that read the planned region and convert it into `out` (the client memory of the transfer), layer
    /// by layer and band by band.
    fn plan_image_steps(&mut self, cmd: &'static str, p: &Plan, out: OutMem) -> GlResult<Vec<ReadStep>> {
        let info = p.info;
        let combined = info.depth && info.stencil;
        let stencil_only = p.format == GL_STENCIL_INDEX && combined;
        let wants_stencil = combined && matches!(p.format, GL_DEPTH_STENCIL | GL_STENCIL_INDEX);
        let layout = compute_layout(p.w, p.rows, crate::formats::client_pixel_size(p.format, p.type_), &p.store)
            .ok_or_else(|| GlError::invalid_operation(format!("{cmd}: image too large")))?;
        let invert = p.store.invert && !p.one_d_array;
        let row_bytes = (u64::from(p.w) * u64::from(info.bytes_per_texel.max(1))).next_multiple_of(256);
        let band_rows = if info.depth || info.stencil {
            p.rows
        } else if let Some(c) = info.compressed {
            // Decoded rows are float32 texels (16 bytes); bands cover whole block rows.
            let rows = (READBACK_BATCH_BYTES / (u64::from(p.w) * 16).max(1)).max(u64::from(c.block_height));
            (rows / u64::from(c.block_height) * u64::from(c.block_height)).min(u64::from(p.rows)) as u32
        } else {
            (READBACK_BATCH_BYTES / row_bytes).max(1).min(u64::from(p.rows)) as u32
        };
        let mut steps = Vec::new();
        for l in 0..p.layers {
            let (sub_off, mut sub_store) = if p.one_d_array {
                let mut s = p.store;
                s.image_height = 0;
                s.skip_images = 0;
                s.skip_rows += l as i32;
                s.invert = false;
                (0usize, s)
            } else {
                let mut s = p.store;
                s.image_height = 0;
                s.skip_images = 0;
                (((p.store.skip_images.max(0) as u64 + u64::from(l)) * layout.image_stride) as usize, s)
            };
            let layer = p.layer0 + l;
            let base_skip_rows = sub_store.skip_rows;
            let mut r0 = 0;
            while r0 < p.rows {
                let rh = band_rows.min(p.rows - r0);
                // Inverted: the band holds the rows the last bands would hold in GL order.
                sub_store.skip_rows = base_skip_rows + (if invert { p.rows - r0 - rh } else { r0 }) as i32;
                let origin = Origin3d { x: p.x, y: p.y + r0, z: layer };
                let size = Extent3d { width: p.w, height: rh, depth_or_array_layers: 1 };
                let region = (p.x, p.y + r0, p.w, rh);
                let mut srcs = Vec::new();
                let mut staged = Vec::new();
                // Staged depth16 regions come back as floats and are converted to 16-bit texels on arrival.
                let mut fix_depth16 = false;
                let has_main = !stencil_only;
                let mut compressed: Option<CompressedRegion> = None;
                if has_main {
                    if info.compressed.is_some() {
                        // Natively compressed: the blocks are read and decoded in the conversion.
                        let (src, region) = self.plan_compressed_region(cmd, p.gpu, &info, p.mip, layer, region, p.level_size)?;
                        srcs.push(src);
                        compressed = Some(region);
                    } else if info.depth {
                        let s = passes_glue::read_depth(self, p.gpu, info.gpu, p.mip, layer, region, p.level_size);
                        fix_depth16 = s.texels == StagedTexels::F32 && info.gpu == gpu::TextureFormat::Depth16Unorm;
                        srcs.push(s.source);
                        staged.push(s);
                    } else if info.stencil {
                        let s = passes_glue::read_stencil(self, p.gpu, info.gpu, p.mip, layer, region, p.level_size);
                        srcs.push(s.source);
                        staged.push(s);
                    } else {
                        srcs.push(ReadSource::Texture { texture: p.gpu, mip_level: p.mip, origin, size, aspect: TextureAspect::All, bytes_per_texel: info.bytes_per_texel });
                    }
                }
                if wants_stencil {
                    let s = passes_glue::read_stencil(self, p.gpu, info.gpu, p.mip, layer, region, p.level_size);
                    srcs.push(s.source);
                    staged.push(s);
                }
                let (w, format, type_, store, out) = (p.w, p.format, p.type_, sub_store, out.clone());
                let need = p.need;
                let apply: StepFn = Box::new(move |_, data| {
                    let mut it = data.into_iter();
                    let (mut main, mut bpr, mut main_skip) = (Vec::new(), 0usize, 0usize);
                    let mut conv_info = info;
                    if has_main {
                        let (rb, d) = it.next().ok_or_else(|| GlError::out_of_memory(format!("{cmd}: missing readback data")))?;
                        (main, bpr) = (d, rb.bytes_per_row as usize);
                        if fix_depth16 {
                            (main, bpr) = depth16_from_floats(&main, bpr, w as usize, rh as usize);
                        }
                        if let Some(region) = &compressed {
                            let rows = region.decode(cmd, &main)?;
                            (main, bpr, main_skip, conv_info) = (rows.data, rows.bytes_per_row, rows.skip, rows.info);
                        }
                    }
                    let stencil = if wants_stencil {
                        let (rb, d) = it.next().ok_or_else(|| GlError::out_of_memory(format!("{cmd}: missing readback data")))?;
                        let sb = rb.bytes_per_row as usize;
                        let mut tight = Vec::with_capacity(w as usize * rh as usize);
                        for row in 0..rh as usize {
                            tight.extend_from_slice(&d[row * sb..row * sb + w as usize]);
                        }
                        Some(tight)
                    } else {
                        None
                    };
                    out.with(need, |o| convert_readback(&main[main_skip.min(main.len())..], bpr, w, rh, 1, &conv_info, format, type_, &store, &mut o[sub_off..], stencil.as_deref(), false))
                        .map_err(|e| format_error(cmd, e))
                });
                steps.push(ReadStep { srcs, staged, apply });
                r0 += rh;
            }
        }
        Ok(steps)
    }

    /// The pack buffer path without a readback: records copies from the texture into the buffer when the texel
    /// layout is the client layout (an identity conversion). Rows of 256-byte aligned pitch are copied straight;
    /// otherwise (unaligned strides, skipped pixels / rows, 1D arrays) a layer goes through a scratch buffer with
    /// aligned rows and one buffer copy per row, which also allows `GL_PACK_INVERT_MESA` (rows in reverse order).
    /// False (nothing recorded): the caller reads back and converts (other layouts, destinations or rows that are
    /// not multiples of 4 bytes, depth / stencil).
    fn try_copy_to_pack_buffer(&mut self, p: &Plan, t: &crate::buffers::PackTarget) -> bool {
        let info = &p.info;
        if info.depth || info.stencil || info.compressed.is_some() || info.legacy.is_some() || !info.copy_src || !layouts_identical(info, p.format, p.type_, &p.store) {
            return false;
        }
        let bpt = u64::from(info.bytes_per_texel);
        let Some(layout) = compute_layout(p.w, p.rows, bpt as u32, &p.store) else { return false };
        let row_bytes = u64::from(p.w) * bpt;
        // The layers of a 1D array are rows of the client image.
        let layer_step = if p.one_d_array { layout.row_stride } else { layout.image_stride };
        let invert = p.store.invert && !p.one_d_array;
        let (rows, layers) = (u64::from(p.rows), u64::from(p.layers));
        let first = t.offset + layout.start;
        if !first.is_multiple_of(4) || !layout.row_stride.is_multiple_of(4) || !row_bytes.is_multiple_of(4) || !layer_step.is_multiple_of(4) {
            return false;
        }
        let end = first + (layers - 1) * layer_step + (rows - 1) * layout.row_stride + row_bytes;
        if end > t.gpu_size {
            return false;
        }
        for l in 0..layers {
            let src = TextureCopy { texture: p.gpu, mip_level: p.mip, origin: Origin3d { x: p.x, y: p.y, z: p.layer0 + l as u32 }, aspect: TextureAspect::All };
            let size = Extent3d { width: p.w, height: p.rows, depth_or_array_layers: 1 };
            let dst_off = first + l * layer_step;
            if !invert && (rows == 1 || layout.row_stride % 256 == 0) && dst_off.is_multiple_of(bpt) {
                let bytes_per_row = if rows == 1 { row_bytes.next_multiple_of(256) } else { layout.row_stride } as u32;
                self.stream.command(Command::CopyTextureToBuffer { src, dst: BufferCopy { buffer: t.gpu, offset: dst_off, bytes_per_row, rows_per_image: p.rows }, size });
                continue;
            }
            // Through a temporary buffer with 256-byte rows, then row by row into place.
            let pitch = row_bytes.next_multiple_of(256);
            let tmp = self.stream.temp_buffer("Twilight texture readback", pitch * rows, gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST);
            self.stream.command(Command::CopyTextureToBuffer { src, dst: BufferCopy { buffer: tmp, offset: 0, bytes_per_row: pitch as u32, rows_per_image: p.rows }, size });
            for r in 0..rows {
                let dr = if invert { rows - 1 - r } else { r };
                self.stream.command(Command::CopyBufferToBuffer { src: tmp, src_offset: r * pitch, dst: t.gpu, dst_offset: dst_off + dr * layout.row_stride, size: row_bytes });
            }
        }
        true
    }
}

/// Whether level `level` of a mutable cube map has six faces specified alike (always true for other textures).
pub(crate) fn cube_level_complete(t: &Texture, level: u32) -> bool {
    if t.target != GL_TEXTURE_CUBE_MAP || t.immutable {
        return true;
    }
    let f0 = t.cube_faces.get(&(level * 6));
    (0..6).all(|f| match (t.cube_faces.get(&(level * 6 + f)), f0) {
        (Some(fi), Some(f0)) => fi.width == f0.width && fi.height == f0.height && fi.internal_format == f0.internal_format,
        _ => false,
    })
}

/// A partial depth16unorm region was staged as float depth: back to 16-bit normalized texels (rows padded to 256
/// bytes). Returns the texels and their row pitch.
pub(crate) fn depth16_from_floats(data: &[u8], bpr: usize, w: usize, h: usize) -> (Vec<u8>, usize) {
    let out_bpr = (w * 2).next_multiple_of(256);
    let mut out = vec![0u8; out_bpr * h];
    for row in 0..h {
        for x in 0..w {
            let o = row * bpr + x * 4;
            let f = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
            let v = (f.clamp(0.0, 1.0) * 65535.0).round() as u16;
            out[row * out_bpr + x * 2..row * out_bpr + x * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    (out, out_bpr)
}
