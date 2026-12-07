//! The textures module's only dependency on the internal GPU passes (`crate::passes`): uploads into depth /
//! stencil aspects WebGPU cannot copy into, and reads of depth / stencil aspects (shader staging when the
//! aspect is not copyable or the region is partial).

use gpu::{TextureFormat, TextureId};

use crate::passes::StagedRead;
use crate::Context;

/// Uploads float depth texels (`w * h * layers`, tightly packed, row by row, layer by layer) into the depth
/// aspect of level `level`, layers `layer..layer + layers` of `dst`. `level_size` is the size of the level.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_depth(
    ctx: &mut Context,
    dst: TextureId,
    format: TextureFormat,
    level: u32,
    layer: u32,
    (x, y): (u32, u32),
    (w, h, layers): (u32, u32, u32),
    level_size: (u32, u32),
    texels_f32: &[f32],
) {
    ctx.write_depth(dst, format, level, layer, (x, y), (w, h, layers), level_size, texels_f32);
}

/// Uploads stencil bytes (`w * h * layers`, tightly packed) into the stencil aspect.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_stencil(
    ctx: &mut Context,
    dst: TextureId,
    format: TextureFormat,
    level: u32,
    layer: u32,
    (x, y): (u32, u32),
    (w, h, layers): (u32, u32, u32),
    level_size: (u32, u32),
    bytes: &[u8],
) {
    ctx.write_stencil(dst, format, level, layer, (x, y), (w, h, layers), level_size, bytes);
}

/// Stages the depth of a region of one layer for a readback.
pub(crate) fn read_depth(
    ctx: &mut Context,
    src: TextureId,
    format: TextureFormat,
    level: u32,
    layer: u32,
    region: (u32, u32, u32, u32),
    level_size: (u32, u32),
) -> StagedRead {
    ctx.read_depth(src, format, level, layer, region, level_size)
}

/// Stages the stencil of a region of one layer for a readback.
pub(crate) fn read_stencil(
    ctx: &mut Context,
    src: TextureId,
    format: TextureFormat,
    level: u32,
    layer: u32,
    region: (u32, u32, u32, u32),
    level_size: (u32, u32),
) -> StagedRead {
    ctx.read_stencil(src, format, level, layer, region, level_size)
}
