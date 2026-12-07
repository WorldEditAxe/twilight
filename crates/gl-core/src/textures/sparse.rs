//! Sparse textures (ARB_sparse_texture, ARB_sparse_texture2, the GL side of ARB_sparse_texture_clamp): page
//! commitment, scrubbing of uncommitted pages and the GPU residency record. Port of `src/gl/textures/sparse.ts`
//! (page tracking: `sparse_pages.rs`, from `src/gl/sparse.ts`).
//!
//! Sparse textures are fully allocated. Uncommitted pages always read as zero (ARB_sparse_texture2): decommitting
//! a page clears it, and every write that may reach uncommitted pages (`alias_write`, i.e. uploads, copies,
//! mipmap generation, framebuffer rendering, image stores) marks the texture dirty; [`Context::scrub_sparse`]
//! clears the uncommitted pages of the dirty textures (copies of a zero buffer, recorded in stream order) and runs
//! before everything that reads a texture.
//!
//! For the draw path (phase 4):
//! * `Context::scrub_sparse()` must run before draws and dispatches (readers of sampled textures and image units);
//!   it is a no-op when nothing is dirty. The GL commands that read textures (`glGetTexImage`, `glReadPixels`,
//!   blits, `glCopyImageSubData`, `glCopyTexSubImage`, `glGenerateMipmap`) already call it.
//! * `Context::sparse_residency_buffer(name)` is the storage buffer of the residency record of a sparse texture
//!   (`None` for other textures; bind `nonSparseResidency`, a 64 byte buffer of zeros, then): the words are
//!   `SparseTexture::residency_words` (the layout `gl-shader`'s `residencyFunction` reads). It is refreshed
//!   (a stream-ordered buffer upload) when commitment changed since the last call.
//! * Writes through shader image stores must call `alias_write` for the texture (as everywhere), which marks a
//!   sparse texture dirty.

use gpu::{buffer_usage, BufferDesc, BufferId, Command, Extent3d, Origin3d, Resource, TextureAspect, TextureCopy, TextureFormat};

use super::sparse_pages::{is_sparse_target, virtual_page_size, Region, SparseTexture};
use super::{Texture, TexRef};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MAX_SPARSE_3D_TEXTURE_SIZE_ARB` cap.
const SPARSE_MAX_3D_SIZE: u32 = 2048;

/// Per-context sparse bookkeeping.
#[derive(Default)]
pub(crate) struct SparseCtx {
    /// Sparse textures (names of roots) written since their uncommitted pages were last cleared.
    dirty: Vec<u32>,
    /// A buffer of zeros (COPY_SRC) and its size, the source of the page clears.
    zero: Option<(BufferId, u64)>,
}

impl SparseCtx {
    /// Releases the zero buffer (context teardown).
    pub(crate) fn release(&mut self, stream: &mut gpu::CommandStream) {
        if let Some((b, _)) = self.zero.take() {
            stream.release_after_submit(Resource::Buffer(b));
        }
    }
}

impl Texture {
    #[allow(dead_code)] // for the EGL image front end (phase 5)
    /// Whether the texture has sparse storage (EGL images and the like are refused for these).
    pub(crate) fn is_sparse(&self) -> bool {
        self.sparse.is_some()
    }

    /// The sparse texture whose pages writes to this texture reach: itself, or the root of a texture view.
    pub(crate) fn sparse_root_name(&self) -> Option<u32> {
        if self.sparse.is_some() {
            Some(self.name)
        } else {
            self.sparse_root
        }
    }

    /// Creates the page tracking of a sparse texture of `target` (after the storage was allocated).
    pub(crate) fn init_sparse(&mut self, page: [u32; 3], target: GLenum, (w, h, d): (u32, u32, u32), levels: u32) {
        let layers = match target {
            GL_TEXTURE_CUBE_MAP => 6,
            GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY | GL_TEXTURE_3D => d,
            _ => 1,
        };
        self.sparse = Some(SparseTexture::new(page, w, h, layers, levels, target == GL_TEXTURE_3D));
    }

    /// `glTexParameter*` of `GL_TEXTURE_SPARSE_ARB` / `GL_VIRTUAL_PAGE_SIZE_INDEX_ARB` (texture state fixed by the
    /// storage command): `None` for other parameters.
    pub(crate) fn sparse_param_set(&mut self, pname: GLenum, values: &[f64], cmd: &str) -> Option<GlResult<()>> {
        if pname != GL_TEXTURE_SPARSE_ARB && pname != GL_VIRTUAL_PAGE_SIZE_INDEX_ARB {
            return None;
        }
        // JS `Math.round` of the first value.
        let v = values.first().map_or(0.0, |v| (v + 0.5).floor()) as i64;
        if self.immutable {
            return Some(Err(GlError::invalid_operation(format!("{cmd}: the parameter cannot change after the storage is immutable"))));
        }
        if pname == GL_TEXTURE_SPARSE_ARB {
            if v != 0 && !is_sparse_target(self.target) {
                return Some(Err(GlError::invalid_value(format!("{cmd}: the target does not support sparse textures"))));
            }
            self.sparse_param = v != 0;
        } else {
            self.page_size_index = v as i32;
        }
        Some(Ok(()))
    }

    /// The value of `GL_TEXTURE_SPARSE_ARB`, `GL_VIRTUAL_PAGE_SIZE_INDEX_ARB` or `GL_NUM_SPARSE_LEVELS_ARB`.
    pub(crate) fn sparse_param_get(&self, pname: GLenum) -> Option<i64> {
        match pname {
            GL_TEXTURE_SPARSE_ARB => Some(i64::from(self.sparse_param)),
            GL_VIRTUAL_PAGE_SIZE_INDEX_ARB => Some(i64::from(self.page_size_index)),
            GL_NUM_SPARSE_LEVELS_ARB => Some(self.sparse.as_ref().map_or(0, |s| i64::from(s.num_sparse_levels))),
            _ => None,
        }
    }
}

impl Context {
    /// The storage-time rules of `GL_TEXTURE_SPARSE_ARB` (`glTexStorage*`): the format needs virtual page sizes, the
    /// index must be one of them, and the size must be within the sparse limits (ARB_sparse_texture2: any size,
    /// partial pages at the edges). `Ok(None)` for a texture that is not sparse.
    pub(crate) fn sparse_storage_page(&self, cmd: &str, tex: &Texture, internalformat: GLenum, (w, h, d): (i32, i32, i32)) -> GlResult<Option<[u32; 3]>> {
        if !tex.sparse_param {
            return Ok(None);
        }
        let tt = tex.target;
        let page = virtual_page_size(tt, internalformat).filter(|_| tex.page_size_index == 0);
        let Some(page) = page else {
            return Err(GlError::invalid_operation(format!("{cmd}: no virtual page size {} for this format", tex.page_size_index)));
        };
        let layered = matches!(tt, GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
        let l = self.tex_limits();
        let max = i64::from(if tt == GL_TEXTURE_3D { SPARSE_MAX_3D_SIZE } else { l.dim_2d });
        if i64::from(w) > max || i64::from(h) > max || (tt == GL_TEXTURE_3D && i64::from(d) > max) {
            return Err(GlError::invalid_value(format!("{cmd}: size exceeds the sparse texture limit")));
        }
        if layered && d as u32 > l.layers {
            return Err(GlError::invalid_value(format!("{cmd}: too many layers for a sparse texture")));
        }
        Ok(Some(page))
    }

    /// A write may reach uncommitted pages of the sparse texture behind `tex` (itself or the root of a view):
    /// they are cleared again before the next read (`scrub_sparse`). Called by `alias_write`.
    pub(crate) fn sparse_note_write(&mut self, tex: &Texture) {
        let Some(root) = tex.sparse_root_name() else { return };
        // A root knows whether anything is uncommitted; for a view the scrub finds out.
        if tex.sparse.as_ref().is_some_and(SparseTexture::all_committed) {
            return;
        }
        if !self.sparse.dirty.contains(&root) {
            self.sparse.dirty.push(root);
        }
    }

    /// Clears the uncommitted pages of the sparse textures written since the last scrub (before anything reads
    /// them). Must not be called while the share group is locked (inside `with_texture`).
    pub(crate) fn scrub_sparse(&mut self) {
        if self.sparse.dirty.is_empty() {
            return;
        }
        let list = std::mem::take(&mut self.sparse.dirty);
        let share = self.share_ref();
        let t = share.lock();
        for name in list {
            let Some(tex) = t.textures.get(name).or_else(|| t.zombie_textures.get(&name)) else { continue };
            let Some(s) = tex.sparse.as_ref() else { continue };
            let regions: Vec<(u32, Region)> = (0..s.levels.len() as u32).flat_map(|l| s.uncommitted_regions(l).into_iter().map(move |r| (l, r))).collect();
            for (level, r) in regions {
                self.zero_texture_region(tex, level, r);
            }
        }
    }

    /// Clears a region of a level (`z`: depth or layer) to zero bits (sparse textures: uncommitted pages).
    pub(crate) fn zero_texture_region(&mut self, tex: &Texture, level: u32, r: Region) {
        let Some(info) = tex.format else { return };
        // Multisample storage cannot be a copy destination: uncommitted pages of multisample textures only stay
        // zero because shader stores and atomics skip them.
        if info.bytes_per_texel == 0 || info.compressed.is_some() || info.stencil || tex.samples > 1 || tex.ms_emu.is_some() || !info.copy_dst {
            return;
        }
        if r.w == 0 || r.h == 0 || r.d == 0 || (info.depth && info.gpu != TextureFormat::Depth16Unorm) {
            return;
        }
        let Some(gpu) = tex.gpu else { return };
        if info.depth {
            // WebGPU copies into depth formats must cover the whole subresource: write partial regions as float depth.
            let ext = tex.gpu_extent(level);
            if r.x != 0 || r.y != 0 || r.w != ext.width || r.h != ext.height {
                let zeros = vec![0.0f32; r.w as usize * r.h as usize * r.d as usize];
                super::passes_glue::upload_depth(self, gpu, info.gpu, tex.gpu_level(level), tex.gpu_layer(r.z), (r.x, r.y), (r.w, r.h, r.d), (ext.width, ext.height), &zeros);
                return;
            }
        }
        let bpr = (r.w * info.bytes_per_texel).next_multiple_of(256);
        let size = u64::from(bpr) * u64::from(r.h) * u64::from(r.d);
        let zero = match self.sparse.zero {
            Some((b, n)) if n >= size => b,
            old => {
                if let Some((b, _)) = old {
                    self.stream.release_after_submit(Resource::Buffer(b));
                }
                let n = size.max(1 << 16);
                let b = self.adapter.create_buffer(&BufferDesc { label: "Twilight zero pages", size: n, usage: buffer_usage::COPY_SRC });
                self.sparse.zero = Some((b, n));
                b
            }
        };
        let aspect = if info.depth { TextureAspect::DepthOnly } else { TextureAspect::All };
        self.stream.command(Command::CopyBufferToTexture {
            src: gpu::BufferCopy { buffer: zero, offset: 0, bytes_per_row: bpr, rows_per_image: r.h },
            dst: TextureCopy { texture: gpu, mip_level: tex.gpu_level(level), origin: Origin3d { x: r.x, y: r.y, z: tex.gpu_layer(r.z) }, aspect },
            size: Extent3d { width: r.w, height: r.h, depth_or_array_layers: r.d },
        });
    }

    /// `glTexPageCommitmentARB` (`TexRef::Bound`) and `glTexturePageCommitmentEXT` (`TexRef::Named`).
    #[allow(clippy::too_many_arguments)]
    pub fn tex_page_commitment(&mut self, r: TexRef, level: i32, (x, y, z): (i32, i32, i32), (w, h, d): (i32, i32, i32), commit: bool) -> GlResult<()> {
        let cmd = if matches!(r, TexRef::Named(_)) { "glTexturePageCommitmentEXT" } else { "glTexPageCommitmentARB" };
        if let TexRef::Bound(target) = r {
            if !is_sparse_target(target) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
        }
        self.with_texture(r, cmd, |ctx, tex| ctx.page_commitment(cmd, tex, level, [x, y, z], [w, h, d], commit))
    }

    #[allow(clippy::too_many_arguments)]
    fn page_commitment(&mut self, cmd: &str, tex: &mut Texture, level: i32, off: [i32; 3], size: [i32; 3], commit: bool) -> GlResult<()> {
        if !tex.immutable {
            return Err(GlError::invalid_operation(format!("{cmd}: the texture storage is not immutable")));
        }
        let Some(s) = tex.sparse.as_mut() else {
            return Err(GlError::invalid_operation(format!("{cmd}: the texture is not sparse")));
        };
        if level < 0 || level as usize >= s.levels.len() {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
        }
        if off.iter().chain(size.iter()).any(|&v| v < 0) {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
        }
        let lv = s.levels[level as usize];
        let [sx, sy, sz] = s.page;
        let ([x, y, z], [w, h, d]) = (off.map(|v| v as u32), size.map(|v| v as u32));
        if u64::from(x) + u64::from(w) > u64::from(lv.w) || u64::from(y) + u64::from(h) > u64::from(lv.h) || u64::from(z) + u64::from(d) > u64::from(lv.d) {
            return Err(GlError::invalid_operation(format!("{cmd}: the region exceeds the level")));
        }
        if x % sx != 0 || y % sy != 0 || z % sz != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: the offsets must be multiples of the page size")));
        }
        if (w % sx != 0 && x + w != lv.w) || (h % sy != 0 && y + h != lv.h) || (d % sz != 0 && z + d != lv.d) {
            return Err(GlError::invalid_operation(format!("{cmd}: the size must be a multiple of the page size")));
        }
        if w == 0 || h == 0 || d == 0 {
            return Ok(());
        }
        let pages = s.commit(level as u32, x, y, z, w, h, d, commit);
        let regions: Vec<(u32, Region)> = pages.iter().map(|p| (p.level, s.page_region(*p))).collect();
        // Decommitted pages read as zero again (ARB_sparse_texture2).
        for (l, r) in regions {
            self.zero_texture_region(tex, l, r);
        }
        // Refresh the residency record now (ordered after the commands already recorded): rewriting it while a draw
        // binds it could need a copy, which cannot be recorded once the draw's render pass is open.
        if tex.sparse.as_ref().is_some_and(|s| s.gpu.is_some() && s.gpu_stale) {
            self.refresh_residency(tex);
        }
        Ok(())
    }

    /// The GPU residency record of the sparse texture `name` (`SparseTexture::residency_words`), refreshed after
    /// commitment changes; `None` when the texture is not sparse. Not callable while the share group is locked.
    #[allow(dead_code)] // tests and callers outside the share lock
    pub(crate) fn sparse_residency_buffer(&mut self, name: u32) -> Option<BufferId> {
        let share = self.share_ref();
        let mut t = share.lock();
        let tex = t.textures.get_mut(name)?;
        self.refresh_residency(tex)
    }

    pub(crate) fn refresh_residency(&mut self, tex: &mut Texture) -> Option<BufferId> {
        let s = tex.sparse.as_mut()?;
        if s.gpu.is_none() || s.gpu_stale {
            let words = s.residency_words();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let need = bytes.len() as u64;
            if s.gpu.is_none() || s.gpu_size < need {
                if let Some(old) = s.gpu.take() {
                    self.stream.release_after_submit(Resource::Buffer(old));
                }
                s.gpu = Some(self.adapter.create_buffer(&BufferDesc { label: "Twilight sparse residency", size: need, usage: buffer_usage::STORAGE | buffer_usage::COPY_DST }));
                s.gpu_size = need;
            }
            if let Some(g) = s.gpu {
                self.stream.upload_buffer(g, 0, &bytes);
            }
            s.gpu_stale = false;
        }
        s.gpu
    }
}
