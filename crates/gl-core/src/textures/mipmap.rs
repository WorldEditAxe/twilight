//! `glGenerateMipmap`, `glGenerateTextureMipmap` (port of `src/gl/textures/mipmap.ts`): the levels above the base
//! level are rendered by the passes (bilinear / nearest downsampling, box-filtered depth, 3D box filter).
//! Compressed formats: S3TC / RGTC / BPTC / FXT1 levels are built on the CPU (`Context::compressed_mipmaps`), the
//! others are `GL_INVALID_OPERATION`.

use gpu::{Extent3d, Feature};

use super::get::cube_level_complete;
use super::object::LevelInfo;
use super::storage::max_levels_for;
use super::TexRef;
use crate::enums::*;
use crate::formats::{gl_renderable, ComponentKind, SampleType};
use crate::passes::SampleKind;
use crate::{Context, GlError, GlResult};

impl Context {
    /// A portability message: the format cannot be rendered into, so no levels are generated (no GL error).
    fn warn_mipmap_skipped(&mut self, cmd: &str, info: &crate::formats::FormatInfo) {
        self.debug.push(crate::DebugMessage {
            source: GL_DEBUG_SOURCE_API,
            ty: GL_DEBUG_TYPE_PORTABILITY,
            id: 0,
            severity: GL_DEBUG_SEVERITY_MEDIUM,
            text: format!("{cmd}: format {} is not renderable; mipmaps not generated", info.gpu.as_str()),
        });
        let text = format!("{cmd}: format {} is not renderable; mipmaps not generated", info.gpu.as_str());
        self.debug_warn(&text);
    }

    /// `glGenerateMipmap` (`TexRef::Bound`) and `glGenerateTextureMipmap` (`TexRef::Named`).
    pub fn generate_mipmap(&mut self, r: TexRef) -> GlResult<()> {
        let cmd = if matches!(r, TexRef::Named(_)) { "glGenerateTextureMipmap" } else { "glGenerateMipmap" };
        self.scrub_sparse();
        self.with_texture(r, cmd, |ctx, tex| {
            // (The draw templates stay valid unless the storage changed shape: see the dispatcher's `TEMPLATE_SAFE_PREFIXES`.)
            let shape = |t: &super::object::Texture| (t.gpu, t.levels, format!("{:?}", t.level_info));
            let before = shape(tex);
            let r = (|| -> GlResult<()> {
            ctx.alias_write(tex);
            // (A base level that is not defined leaves the levels as they are, and is not an error: GL 4.6 section 8.14.4.)
            let (Some(gpu), Some(info)) = (tex.gpu, tex.format) else {
                return Ok(());
            };
            // Desktop GL generates the levels of S3TC / RGTC / BPTC / FXT1 textures (decoded, filtered and encoded on the
            // CPU from the kept blocks, see `compressed.rs`); the other compressed formats cannot be mipmapped.
            if info.compressed.is_some() && !ctx.cpu_mipmappable(tex) {
                return Err(GlError::invalid_operation(format!("{cmd}: compressed textures cannot be mipmapped")));
            }
            let tt = tex.target;
            if tt == GL_TEXTURE_CUBE_MAP && !tex.immutable {
                let base = tex.params.base_level.max(0) as u32;
                let complete = cube_level_complete(tex, base) && tex.cube_faces.get(&(base * 6)).is_some_and(|f| f.width > 0);
                if !complete {
                    return Err(GlError::invalid_operation(format!("{cmd}: the cube map is not cube complete")));
                }
            }
            // Integer, stencil and packed depth / stencil formats cannot be mipmapped (as Mesa).
            if matches!(info.kind, ComponentKind::Sint | ComponentKind::Uint) || info.stencil {
                return Err(GlError::invalid_operation(format!("{cmd}: integer and stencil textures cannot be mipmapped")));
            }
            if matches!(tt, GL_TEXTURE_RECTANGLE | GL_TEXTURE_BUFFER) || tex.samples > 1 {
                return Err(GlError::invalid_operation(format!("{cmd}: invalid target")));
            }
            let base = (tex.params.base_level.max(0) as u32).min(tex.levels.saturating_sub(1));
            let Some(li) = tex.level_info(base).copied().filter(|l| l.width > 0 && l.height > 0 && l.depth > 0) else {
                return Ok(());
            };
            if !tex.immutable {
                // Mutable textures: the levels above the base are defined by this call.
                let full = max_levels_for(tt, li.width, li.height, li.depth);
                for l in 1..full {
                    if base + l >= tex.levels {
                        break;
                    }
                    let n = LevelInfo {
                        width: (li.width >> l).max(1),
                        height: if matches!(tt, GL_TEXTURE_1D_ARRAY) { li.height } else { (li.height >> l).max(1) },
                        depth: if tt == GL_TEXTURE_3D { (li.depth >> l).max(1) } else { li.depth },
                        border: 0,
                        ..li
                    };
                    tex.set_level_info(base + l, n);
                    if tt == GL_TEXTURE_CUBE_MAP {
                        for f in 0..6 {
                            tex.cube_faces.insert((base + l) * 6 + f, LevelInfo { depth: 1, ..n });
                        }
                    }
                }
            }
            let last = (tex.levels - 1).min(tex.params.max_level.max(0) as u32);
            if last <= base {
                return Ok(());
            }
            if info.compressed.is_some() {
                return ctx.compressed_mipmaps(cmd, tex, base, last);
            }
            let levels = last - base + 1;
            let gpu_base = tex.gpu_level(base);
            let first_layer = if tt != GL_TEXTURE_3D { tex.view_of.map_or(0, |v| v.min_layer) } else { 0 };
            let min_level = tex.view_of.map_or(0, |v| v.min_level);
            let extent = Extent3d {
                width: tex.width << min_level,
                height: if matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) { 1 } else { tex.height << min_level },
                depth_or_array_layers: if tt == GL_TEXTURE_3D { tex.depth << min_level } else { tex.depth },
            };
            if tt == GL_TEXTURE_3D {
                // RGB9_E5 renders through an RGBA16F stand-in.
                if !crate::formats::gl_renderable(&info) || info.depth {
                    ctx.warn_mipmap_skipped(cmd, &info);
                    return Ok(());
                }
                ctx.generate_3d_mipmaps(gpu, info.gpu, extent, gpu_base, levels);
            } else if info.depth && info.renderable {
                ctx.generate_depth_mipmaps(gpu, info.gpu, (extent.width, extent.height), gpu_base, levels, tex.depth.max(1), first_layer);
            } else if !gl_renderable(&info) || info.depth {
                ctx.warn_mipmap_skipped(cmd, &info);
                return Ok(());
            } else {
                let f32_filterable = ctx.adapter.features().has(Feature::Float32Filterable) && info.gpu.as_str().ends_with("32float");
                let kind = if info.sample_type == SampleType::UnfilterableFloat && !f32_filterable {
                    SampleKind::Unfilterable
                } else {
                    SampleKind::Float
                };
                ctx.generate_mipmaps(gpu, info.gpu, (extent.width, extent.height), gpu_base, levels, tex.depth.max(1), kind, first_layer);
            }
            tex.touch();
            Ok(())
            })();
            if shape(tex) != before {
                crate::planlog::internal_move("mipmap storage change");
                ctx.move_template_gen();
            }
            r
        })
    }
}
