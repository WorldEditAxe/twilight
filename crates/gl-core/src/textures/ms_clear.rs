//! `glClearTexImage` / `glClearTexSubImage` of multisample textures (port of the multisample branches of
//! `src/gl/textures/clear-tex.ts`).
//!
//! WebGPU cannot write multisampled textures, so the texel is written into every sample slot of the emulated
//! storage (`ms_emulated.rs`: one array layer per sample of each GL layer, wrapped storage places slots side by
//! side in x). Color texels are plain texture uploads; depth / stencil texels take the same three paths as
//! `Context::write_texels` (a copy where WebGPU allows it, else the depth / stencil upload passes of `passes/`),
//! once per slot.

use gpu::{Extent3d, Origin3d, TextureAspect, TextureCopy, TextureFormat, TextureId};

use super::object::Texture;
use super::passes_glue;
use super::upload::{pad_rows, padded_row_bytes};
use crate::formats::FormatInfo;
use crate::{Context, GlError, GlResult};

impl Context {
    /// Clears a region of a multisample texture to one texel in every sample. `origin` / `size` are in GL layers
    /// (`origin.z` counts from the view's first layer: the caller's GL coordinates), `plane` holds the texel
    /// replicated over `size` in the GPU texel format (float depth for formats WebGPU cannot copy into) and
    /// `stencil` the stencil bytes of combined formats that need them separately. Natively multisampled textures
    /// are converted to emulated storage first (a view's root converts, see [`Context::emulate_if_native_ms`]).
    pub(crate) fn clear_ms(&mut self, tex: &mut Texture, origin: Origin3d, size: Extent3d, plane: &[u8], stencil: Option<&[u8]>, cmd: &str) -> GlResult<()> {
        let Some(info) = tex.format else { return Ok(()) };
        self.convert_texture(tex);
        let (Some(emu), Some(gpu)) = (tex.ms_emu, tex.gpu) else {
            return Err(GlError::invalid_operation(format!("{cmd}: multisample texture clear not supported for this texture")));
        };
        self.alias_write(tex);
        let base = tex.view_of.map_or(0, |v| v.min_layer) + origin.z;
        let per_layer = (size.width * size.height) as usize;
        let layers = size.depth_or_array_layers.max(1) as usize;
        let texel_bytes = plane.len() / (per_layer * layers).max(1);
        let ext = (emu.gpu_width(tex.width), tex.height);
        for l in 0..size.depth_or_array_layers {
            let texels = &plane[..per_layer * texel_bytes];
            let st = stencil.map(|s| &s[..per_layer]);
            for s in 0..emu.samples {
                let (z, x) = emu.slot((base + l) * emu.samples + s, tex.width);
                self.write_slot(gpu, &info, z, (origin.x + x, origin.y), (size.width, size.height), ext, texels, st);
            }
        }
        tex.touch();
        Ok(())
    }

    /// One sample slot (array layer `z`) of emulated storage: the paths of `write_texels` for the slot's region.
    #[allow(clippy::too_many_arguments)]
    fn write_slot(&mut self, gpu: TextureId, info: &FormatInfo, z: u32, (x, y): (u32, u32), (w, h): (u32, u32), level_size: (u32, u32), texels: &[u8], stencil: Option<&[u8]>) {
        let partial = x != 0 || y != 0 || w != level_size.0 || h != level_size.1;
        let dims = (w, h, 1);
        let f32s = |b: &[u8]| -> Vec<f32> { (0..b.len() / 4).map(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])).collect() };
        if !info.copy_dst {
            passes_glue::upload_depth(self, gpu, info.gpu, 0, z, (x, y), dims, level_size, &f32s(texels));
            if let Some(st) = stencil {
                passes_glue::upload_stencil(self, gpu, info.gpu, 0, z, (x, y), dims, level_size, st);
            }
        } else if info.depth && !info.stencil && info.gpu == TextureFormat::Depth16Unorm && partial {
            let d: Vec<f32> = (0..texels.len() / 2).map(|i| f32::from(u16::from_le_bytes([texels[2 * i], texels[2 * i + 1]])) / 65535.0).collect();
            passes_glue::upload_depth(self, gpu, info.gpu, 0, z, (x, y), dims, level_size, &d);
        } else if info.stencil && !info.depth && partial {
            passes_glue::upload_stencil(self, gpu, info.gpu, 0, z, (x, y), dims, level_size, texels);
        } else {
            let row_bytes = w * info.bytes_per_texel;
            let padded = pad_rows(texels, row_bytes, h);
            let aspect = if info.depth && info.stencil { TextureAspect::DepthOnly } else { TextureAspect::All };
            self.stream.upload_texture(
                &padded,
                padded_row_bytes(row_bytes),
                h,
                TextureCopy { texture: gpu, mip_level: 0, origin: Origin3d { x, y, z }, aspect },
                Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
    }
}
