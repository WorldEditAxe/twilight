//! EGL images (EGL_KHR_image_base, EGL_KHR_gl_texture_2D_image / _cubemap_image / _renderbuffer_image,
//! GL_OES_EGL_image): port of `src/gl/egl-image.ts` and `src/gl/framebuffers/egl-image.ts`.
//!
//! An image is one 2D image of a texture level / cube map face or a renderbuffer, shared by the GL objects made from
//! it (its siblings) in any context of the process that uses the same device. The storage is pinned
//! (`gpu::pin_texture`): releasing a sibling never destroys it (the memory is not reclaimed).
//! Re-specifying an image of a sibling texture orphans it ([`Context::orphan_egl_image`], TS `orphanEGLImage`); the
//! texture image commands call it.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use gpu::{Command, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureId};

use crate::enums::*;
use crate::formats::FormatInfo;
use crate::textures::{LevelInfo, TexRef};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

const BAD_ACCESS: i64 = -0x3002;
const BAD_ALLOC: i64 = -0x3003;
const BAD_MATCH: i64 = -0x3009;
const BAD_PARAMETER: i64 = -0x300c;

/// The storage of an EGL image.
#[derive(Clone, Debug)]
struct EglImage {
    gpu: TextureId,
    info: FormatInfo,
    level: LevelInfo,
    sized_format: GLenum,
    width: u32,
    height: u32,
}

struct Registry {
    next: u32,
    images: HashMap<u32, EglImage>,
}

static IMAGES: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(|| Registry { next: 1, images: HashMap::new() }))
}

fn register(img: EglImage) -> i64 {
    with_registry(|r| {
        let h = r.next;
        r.next += 1;
        r.images.insert(h, img);
        i64::from(h)
    })
}

fn lookup(handle: u64) -> Option<EglImage> {
    let h = u32::try_from(handle).ok()?;
    with_registry(|r| r.images.get(&h).cloned())
}

/// `eglDestroyImage`: the handle is invalid from now on; siblings keep the storage.
pub fn destroy_egl_image(handle: i64) -> bool {
    let Ok(h) = u32::try_from(handle) else { return false };
    with_registry(|r| r.images.remove(&h).is_some())
}

/// Siblings of EGL images in a context (TS `eglSiblings` / `eglSibling`).
#[derive(Debug, Default)]
pub(crate) struct EglState {
    /// Texture name -> sibling keys (`None`: the whole texture is a sibling, `Some((level, face))`: that image).
    pub textures: HashMap<u32, HashSet<Option<(u32, u32)>>>,
    pub renderbuffers: HashSet<u32>,
}

/// Where the image of a texture level lives.
struct Source {
    gpu: TextureId,
    mip: u32,
    layer: u32,
    direct: bool,
    info: FormatInfo,
    level: LevelInfo,
}

impl Context {
    /// `eglCreateImage` of a GL object of this context: `EGL_GL_TEXTURE_2D_KHR` (0x30B1),
    /// `EGL_GL_TEXTURE_CUBE_MAP_*_KHR` (0x30B3 - 0x30B8) or `EGL_GL_RENDERBUFFER_KHR` (0x30B9), `name` the object,
    /// `level` `EGL_GL_TEXTURE_LEVEL_KHR`. Returns the image handle (> 0) or minus the EGL error. The image's storage
    /// is the object's when it is one 2D image already; otherwise (a level of a mipmapped texture, a cube map face)
    /// a copy made now, which the image's siblings share.
    pub fn create_egl_image(&mut self, target: u32, name: u32, level: i32) -> i64 {
        self.end_pass();
        if target == 0x30b9 {
            return self.egl_image_of_renderbuffer(name);
        }
        let face: i64 = if (0x30b3..=0x30b8).contains(&target) { i64::from(target - 0x30b3) } else { -1 };
        if target != 0x30b1 && face < 0 {
            return BAD_PARAMETER;
        }
        let src = match self.egl_source_of_texture(name, level, face) {
            Ok(s) => s,
            Err(e) => return e,
        };
        let key = Some((level.max(0) as u32, face.max(0) as u32));
        let (gpu, copied) = if src.direct {
            (src.gpu, false)
        } else {
            let (w, h) = (src.level.width, src.level.height);
            let usage = self.storage_usage(&src.info, false);
            let tmp = self.adapter.create_texture(&TextureDesc {
                label: "EGL image",
                size: Extent3d::d2(w, h),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: src.info.gpu,
                usage,
                view_formats: Vec::new(),
            });
            let copy = |t: TextureId, mip: u32, z: u32| TextureCopy { texture: t, mip_level: mip, origin: Origin3d { x: 0, y: 0, z }, aspect: TextureAspect::All };
            self.stream.command(Command::CopyTextureToTexture { src: copy(src.gpu, src.mip, src.layer), dst: copy(tmp, 0, 0), size: Extent3d::d2(w, h) });
            (tmp, true)
        };
        let _ = (copied, BAD_ALLOC);
        self.share.egl().textures.entry(name).or_default().insert(key);
        gpu::pin_texture(gpu);
        let sized = if src.level.internal_format != 0 { src.level.internal_format } else { GL_RGBA8 };
        register(EglImage { gpu, info: src.info, sized_format: sized, width: src.level.width, height: src.level.height, level: src.level })
    }

    fn egl_image_of_renderbuffer(&mut self, name: u32) -> i64 {
        let share = self.share_ref();
        let t = share.lock();
        let Some(r) = t.renderbuffers.get(name).filter(|_| name != 0) else { return BAD_PARAMETER };
        let Some(info) = r.info else { return BAD_PARAMETER };
        if r.samples > 1 || r.ms_emu.is_some() {
            return BAD_PARAMETER;
        }
        let Some(gpu) = r.gpu.filter(|_| r.width != 0 && r.height != 0) else { return BAD_PARAMETER };
        if self.share.egl().renderbuffers.contains(&name) {
            return BAD_ACCESS;
        }
        if r.gl_info.is_some() {
            return BAD_MATCH; // (merged depth / stencil storage)
        }
        let img = EglImage {
            gpu,
            info,
            sized_format: r.internal_format,
            width: r.width,
            height: r.height,
            level: LevelInfo::new(r.width, r.height, 1, r.internal_format),
        };
        drop(t);
        self.share.egl().renderbuffers.insert(name);
        gpu::pin_texture(gpu);
        register(img)
    }

    fn egl_source_of_texture(&self, name: u32, level: i32, face: i64) -> Result<Source, i64> {
        let t = self.share.lock();
        let want = if face >= 0 { GL_TEXTURE_CUBE_MAP } else { GL_TEXTURE_2D };
        let Some(tex) = t.textures.get(name).filter(|x| name != 0 && x.target == want) else { return Err(BAD_PARAMETER) };
        if level < 0 {
            return Err(BAD_MATCH);
        }
        let lv = level as u32;
        let li = if face >= 0 {
            tex.cube_faces.get(&(lv * 6 + face as u32)).or_else(|| if tex.immutable { tex.level_info(lv) } else { None })
        } else {
            tex.level_info(lv)
        };
        let (Some(li), Some(info)) = (li.filter(|l| l.width > 0 && l.height > 0), tex.format) else {
            return Err(if level == 0 { BAD_PARAMETER } else { BAD_MATCH });
        };
        // EGL_KHR_gl_texture_2D_image: level 0 of an incomplete texture that has other levels is not allowed.
        if level == 0 && tex.level_info.iter().skip(1).any(|l| l.as_ref().is_some_and(|l| l.width > 0)) && !complete_for_image(tex) {
            return Err(BAD_PARAMETER);
        }
        let key = Some((lv, face.max(0) as u32));
        if self.share.egl().textures.get(&name).is_some_and(|s| s.contains(&None) || s.contains(&key)) {
            return Err(BAD_ACCESS);
        }
        if info.compressed.is_some() || tex.samples > 1 || tex.ms_emu.is_some() || tex.view_of.is_some() || tex.sparse.is_some() {
            return Err(BAD_MATCH);
        }
        // The GPU texture holding the image: the level's own when the storage was rebuilt around it, else the texture's.
        let loose = if tex.orphan_levels.contains_key(&lv) { tex.loose_levels.get(&lv).copied() } else { None };
        let Some(gpu) = loose.or(tex.gpu) else { return Err(BAD_PARAMETER) };
        let (mip, layer) = if loose.is_some() { (0, 0) } else { (lv, face.max(0) as u32) };
        if mip >= if loose.is_some() { 1 } else { tex.levels.max(1) } {
            return Err(BAD_MATCH);
        }
        let single = loose.is_none() && tex.levels <= 1 && tex.target == GL_TEXTURE_2D && tex.depth <= 1 && tex.alias.is_none() && tex.border_store.is_none();
        Ok(Source { gpu, mip, layer, direct: single || (loose.is_some() && tex.target == GL_TEXTURE_2D), info, level: li.clone() })
    }

    /// Re-specifying an image of an EGL image sibling orphans it (EGL_KHR_image_base): the texture stops sharing the
    /// image's storage (it gets new storage) and is no longer a sibling (TS `orphanEGLImage`).
    pub(crate) fn orphan_egl_image(&mut self, tex: &mut crate::textures::Texture, target: GLenum, level: u32) {
        let share = self.share_ref();
        let mut egl = share.egl();
        let Some(set) = egl.textures.get_mut(&tex.name) else { return };
        let face = if (GL_TEXTURE_CUBE_MAP_POSITIVE_X..=GL_TEXTURE_CUBE_MAP_NEGATIVE_Z).contains(&target) { target - GL_TEXTURE_CUBE_MAP_POSITIVE_X } else { 0 };
        set.remove(&Some((level, face)));
        let pinned = tex.gpu.is_some_and(gpu::is_pinned);
        if set.contains(&None) || pinned {
            egl.textures.remove(&tex.name);
            drop(egl);
            if pinned {
                // The storage is the image's: kept alive by its pin (the release skips it).
                tex.release_views(&mut self.stream);
                tex.gpu = None;
                tex.generation += 1;
            }
        } else if set.is_empty() {
            egl.textures.remove(&tex.name);
        }
    }

    /// `glEGLImageTargetTexture2DOES`: the texture bound to `GL_TEXTURE_2D` becomes a sibling of the image (its level
    /// 0 is the image's storage; other levels are dropped).
    pub fn egl_image_target_texture_2d(&mut self, target: GLenum, image: u64) -> GlResult<()> {
        const F: &str = "glEGLImageTargetTexture2DOES";
        if target != GL_TEXTURE_2D {
            return Err(GlError::invalid_enum(format!("{F}: target must be GL_TEXTURE_2D")));
        }
        self.egl_image_target_storage(TexRef::Bound(target), F, image, false)
    }

    /// `glEGLImageTargetTexStorageEXT` / `glEGLImageTargetTextureStorageEXT` (EGL_image_storage): the texture
    /// `r` gets the image's storage as immutable storage (one level). `cmd` names the command in errors.
    #[allow(non_snake_case)]
    pub(crate) fn egl_image_target_storage(&mut self, r: TexRef, F: &str, image: u64, immutable: bool) -> GlResult<()> {
        let Some(img) = lookup(image) else {
            return Err(GlError::invalid_value(format!("{F}: not a valid EGL image")));
        };
        self.end_pass();
        let name = self.with_texture(r, F, |ctx, tex| {
            if tex.immutable {
                return Err(GlError::invalid_operation(format!("{F}: the texture has immutable storage")));
            }
            if img.info.stencil && !img.info.depth {
                return Err(GlError::invalid_operation(format!("{F}: a stencil image cannot be a texture")));
            }
            // The previous storage goes (as with re-specification); the image's is shared.
            if tex.gpu != Some(img.gpu) {
                ctx.release_storage(tex);
            } else {
                tex.release_views(&mut ctx.stream);
            }
            for (_, l) in tex.loose_levels.drain() {
                ctx.stream.release_after_submit(gpu::Resource::Texture(l));
            }
            tex.orphan_levels.clear();
            tex.ms_emu = None;
            tex.alias = None;
            tex.border_store = None;
            tex.gpu = Some(img.gpu);
            tex.format = Some(img.info);
            tex.width = img.width;
            tex.height = img.height;
            tex.depth = 1;
            tex.levels = 1;
            tex.samples = 1;
            tex.level_info = vec![Some(img.level.clone())];
            tex.cube_faces.clear();
            tex.compressed_shadow.clear();
            tex.immutable = immutable;
            tex.immutable_levels = u32::from(immutable);
            tex.generation += 1;
            tex.version += 1;
            Ok(tex.name)
        })?;
        self.share.egl().textures.insert(name, HashSet::from([None]));
        Ok(())
    }

    /// `glEGLImageTargetRenderbufferStorageOES`: the bound renderbuffer becomes a sibling of the image.
    pub fn egl_image_target_renderbuffer_storage(&mut self, target: GLenum, image: u64) -> GlResult<()> {
        const F: &str = "glEGLImageTargetRenderbufferStorageOES";
        if target != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum(format!("{F}: target must be GL_RENDERBUFFER")));
        }
        let Some(img) = lookup(image) else {
            return Err(GlError::invalid_value(format!("{F}: not a valid EGL image")));
        };
        let name = self.framebuffers.renderbuffer;
        if name == 0 {
            return Err(GlError::invalid_operation(format!("{F}: no renderbuffer bound")));
        }
        if !crate::formats::gl_renderable(&img.info) {
            return Err(GlError::invalid_operation(format!("{F}: the image format is not renderable")));
        }
        self.end_pass();
        let share = self.share_ref();
        let mut t = share.lock();
        let Some(r) = t.renderbuffers.get_mut(name) else {
            return Err(GlError::invalid_operation(format!("{F}: no renderbuffer bound")));
        };
        if r.gpu != Some(img.gpu) {
            r.release(&mut self.stream, false);
        } else {
            r.views.drain().for_each(|(_, v)| self.stream.release_after_submit(gpu::Resource::TextureView(v)));
        }
        r.gpu = Some(img.gpu);
        r.width = img.width;
        r.height = img.height;
        r.samples = 0;
        r.storage_samples = None;
        r.gpu_samples = 1;
        r.ms_emu = None;
        r.internal_format = img.sized_format;
        r.requested_format = img.sized_format;
        r.info = Some(img.info);
        r.gl_info = None;
        r.generation += 1;
        drop(t);
        self.share.egl().renderbuffers.insert(name);
        Ok(())
    }
}

/// A texture whose levels form a complete mipmap chain from level 0.
fn complete_for_image(t: &crate::textures::Texture) -> bool {
    let Some(base) = t.level_info(0) else { return false };
    let (mut w, mut h) = (base.width, base.height);
    let mut l = 1;
    loop {
        if w == 1 && h == 1 {
            return true;
        }
        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
        match t.level_info(l) {
            Some(li) if li.width == w && li.height == h && li.internal_format == base.internal_format => {}
            _ => return false,
        }
        l += 1;
    }
}
