//! Multisample sources of `glBlitFramebuffer` (see `blit.rs`): resolves, `GL_SCALED_RESOLVE_*` blits, multisample to
//! multisample copies and blits into emulated multisample destinations.
//!
//! Sources are natively multisampled textures (4 samples, loaded as `texture_multisampled_2d`) or emulated images
//! (a 2D-array view with one layer per sample). A float color resolve averages the samples (a native 4-sample
//! image of a format the render pass can resolve uses that hardware resolve); integer, depth and stencil images
//! read sample 0, as the TS engine does.

use gpu::{Command, Extent3d, Origin3d, TextureAspect, TextureCopy};

use super::blit::{Rects, Temps};
use super::targets::{ColorTarget, Image};
use crate::enums::*;
use crate::formats::ComponentKind;
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, SampleSel, SrcMs, Swizzle};
use crate::{Context, GlResult};

/// How a blit reads `img` (multisample or not) into a destination of `dst_samples` GPU samples, or into the layers
/// of `sample` of an emulated destination.
pub(super) fn ms_blit(img: &Image, dst_samples: u32, sample: Option<u32>) -> MsBlit {
    let src = if img.emu.is_some() {
        SrcMs::Layered
    } else if img.samples > 1 {
        SrcMs::Native
    } else {
        SrcMs::Single
    };
    let sel = match (sample, dst_samples > 1) {
        (Some(_), _) => SampleSel::Fixed,
        (None, true) => SampleSel::PerSample,
        (None, false) => SampleSel::Resolve,
    };
    MsBlit { src, sel, sample: sample.unwrap_or(0), samples: img.emu.map_or(img.samples.max(1), |e| e.samples), dst_samples }
}

/// Whether a render pass can resolve a multisampled image of the format: only the formats of the "resolve" column
/// of the WebGPU texture format table; snorm, 16-bit unorm and 32-bit float images are averaged by the blit shader
/// like emulated images.
fn render_pass_resolvable(gpu_format: &str) -> bool {
    matches!(
        gpu_format,
        "r8unorm" | "rg8unorm" | "rgba8unorm" | "rgba8unorm-srgb" | "bgra8unorm" | "bgra8unorm-srgb" | "rgb10a2unorm"
            | "r16float" | "rg16float" | "rgba16float" | "rg11b10ufloat"
    )
}

impl Context {
    /// A multisample color source into a color target: `dst_samples` are the GPU samples of the target, `sample`
    /// the sample whose layers an emulated multisample destination is being written (`dst` is its view).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn blit_color_ms(&mut self, src: &Image, dst: &ColorTarget, dst_samples: u32, r: &Rects, sample: Option<u32>, temps: &mut Temps, cmd: &str) -> GlResult<()> {
        let ms = ms_blit(src, dst_samples, sample);
        let alpha_only = src.info.legacy.is_some_and(|l| l.base == GL_ALPHA) && src.info.components == 4;
        let single_dst = dst_samples <= 1 && sample.is_none();
        let same = src.texture == dst.texture && (src.emu.is_some() || (src.level == dst.level && src.layer == dst.layer));
        if single_dst && r.scaled {
            // The destination bilinearly filters the grid of the samples of a pixel.
            let source = BlitSource { view: src.view, kind: SampleKind::Unfilterable, width: src.width, height: src.height, clip_to_source: false };
            let target = BlitTarget {
                color_mask: if dst.no_alpha { 7 } else { 15 },
                depth_slice: dst.depth_slice,
                ..BlitTarget::color(dst.view, dst.format, dst.width, dst.height)
            };
            self.scaled_resolve(&source, src.emu.is_some(), ms.samples, &target, r.srcf(), r.dstf(), r.scissor);
            return Ok(());
        }
        // A natively multisampled float image: the render pass resolve, then a plain blit of the result.
        if single_dst
            && src.emu.is_none()
            && matches!(src.info.kind, ComponentKind::Unorm | ComponentKind::Float | ComponentKind::Snorm)
            && !src.info.depth
            && !src.info.stencil
            && render_pass_resolvable(src.info.gpu.as_str())
        {
            let resolved = self.resolve_msaa(temps, src, cmd)?;
            return self.blit_color_plain(resolved, dst, 1, r, temps);
        }
        let mut s = *src;
        // Between two natively multisampled images of one format: a copy of the whole image.
        let whole = r.one_to_one() == Some((s.width, s.height)) && r.src[..2] == [0, 0] && r.dst[..2] == [0, 0];
        if dst_samples > 1 && src.emu.is_none() && !alpha_only && !same && whole && s.info.gpu == dst.info.gpu && r.scissor.is_none() && (dst.width, dst.height) == (s.width, s.height) && self.stream.gate_armed().is_none() {
            self.copy_color(&s, dst, (s.width, s.height), [0, 0], [0, 0]);
            return Ok(());
        }
        // Emulated to emulated of one format: copy the sample layers of the region in one go (with the first sample).
        if let (Some(emu), Some(sm), Some((w, h))) = (src.emu, sample, r.one_to_one()) {
            let in_bounds = r.src[0] >= 0 && r.src[1] >= 0 && r.src[2] <= s.width as i32 && r.src[3] <= s.height as i32 && r.dst[0] >= 0 && r.dst[1] >= 0 && r.dst[2] <= dst.width as i32 && r.dst[3] <= dst.height as i32;
            if !same && !alpha_only && !dst.no_alpha && r.scissor.is_none() && in_bounds && s.info.gpu == dst.info.gpu && s.format == dst.format && self.stream.gate_armed().is_none() {
                if sm == 0 {
                    self.stream.command(Command::CopyTextureToTexture {
                        src: TextureCopy { texture: s.texture, mip_level: s.level, origin: Origin3d { x: r.src[0] as u32, y: r.src[1] as u32, z: s.layer }, aspect: TextureAspect::All },
                        dst: TextureCopy { texture: dst.texture, mip_level: dst.level, origin: Origin3d { x: r.dst[0] as u32, y: r.dst[1] as u32, z: dst.layer }, aspect: TextureAspect::All },
                        size: Extent3d { width: w, height: h, depth_or_array_layers: emu.samples },
                    });
                }
                return Ok(());
            }
        }
        // WebGPU cannot sample a subresource a pass renders to.
        if same {
            s = self.snapshot_image(temps, &s);
        }
        let kind = SampleKind::of_format(s.format);
        let source = BlitSource { view: s.view, kind, width: s.width, height: s.height, clip_to_source: true };
        let target = BlitTarget {
            view: dst.view,
            format: dst.format,
            width: dst.width,
            height: dst.height,
            depth: false,
            depth_slice: dst.depth_slice,
            color_mask: if dst.no_alpha { 7 } else { 15 },
            swizzle: if alpha_only { Swizzle(*b"000w") } else { Swizzle::IDENTITY },
        };
        self.blit_ms(&source, ms, &target, r.srcf(), r.dstf(), false, r.scissor);
        Ok(())
    }
}
