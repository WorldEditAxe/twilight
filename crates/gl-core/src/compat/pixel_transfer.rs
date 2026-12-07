//! Pixel transfer state: pixel zoom, `glPixelTransfer`, pixel maps (`glPixelMap*` / `glGetPixelMap*`). Port of
//! `src/gl/compat/pixel-transfer.ts`.

use crate::enums::*;
use crate::query::Value;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Largest pixel map (`GL_MAX_PIXEL_MAP_TABLE`).
pub const MAX_PIXEL_MAP_TABLE: usize = 256;

/// The ten pixel maps in GL enum order (`GL_PIXEL_MAP_I_TO_I` .. `GL_PIXEL_MAP_A_TO_A`).
pub(crate) const PIXEL_MAPS: [GLenum; 10] = [
    GL_PIXEL_MAP_I_TO_I,
    GL_PIXEL_MAP_S_TO_S,
    GL_PIXEL_MAP_I_TO_R,
    GL_PIXEL_MAP_I_TO_G,
    GL_PIXEL_MAP_I_TO_B,
    GL_PIXEL_MAP_I_TO_A,
    GL_PIXEL_MAP_R_TO_R,
    GL_PIXEL_MAP_G_TO_G,
    GL_PIXEL_MAP_B_TO_B,
    GL_PIXEL_MAP_A_TO_A,
];

/// The `GL_PIXEL_MAP_*_SIZE` queries, in the order of [`PIXEL_MAPS`].
pub(crate) const PIXEL_MAP_SIZES: [GLenum; 10] = [
    GL_PIXEL_MAP_I_TO_I_SIZE,
    GL_PIXEL_MAP_S_TO_S_SIZE,
    GL_PIXEL_MAP_I_TO_R_SIZE,
    GL_PIXEL_MAP_I_TO_G_SIZE,
    GL_PIXEL_MAP_I_TO_B_SIZE,
    GL_PIXEL_MAP_I_TO_A_SIZE,
    GL_PIXEL_MAP_R_TO_R_SIZE,
    GL_PIXEL_MAP_G_TO_G_SIZE,
    GL_PIXEL_MAP_B_TO_B_SIZE,
    GL_PIXEL_MAP_A_TO_A_SIZE,
];

/// The value type of a pixel map command (`kind` of the TS: `'f' | 'ui' | 'us'`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapKind {
    F,
    Ui,
    Us,
}

impl MapKind {
    /// Bytes per value in client memory.
    pub fn elem(self) -> usize {
        match self {
            MapKind::F | MapKind::Ui => 4,
            MapKind::Us => 2,
        }
    }
}

/// Where `glGetPixelMap*` writes.
#[derive(Debug)]
pub enum MapDst<'a> {
    /// A null pointer (nothing is written).
    None,
    /// Client memory (the command's own size: [`Context::pixel_map_bytes`]).
    Client(&'a mut [u8]),
    /// A byte offset into the buffer bound to `GL_PIXEL_PACK_BUFFER`.
    Offset(u64),
}

/// `glPixelTransfer` state (TS `pixelTransfer`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PixelTransfer {
    pub map_color: bool,
    pub map_stencil: bool,
    pub index_shift: i32,
    pub index_offset: i32,
    pub scale: [f64; 4],
    pub bias: [f64; 4],
    pub depth_scale: f64,
    pub depth_bias: f64,
}

impl Default for PixelTransfer {
    fn default() -> Self {
        PixelTransfer {
            map_color: false,
            map_stencil: false,
            index_shift: 0,
            index_offset: 0,
            scale: [1.0; 4],
            bias: [0.0; 4],
            depth_scale: 1.0,
            depth_bias: 0.0,
        }
    }
}

/// The pixel state of a compatibility context.
#[derive(Clone, Debug)]
pub(crate) struct PixelState {
    /// `GL_ZOOM_X`, `GL_ZOOM_Y`.
    pub zoom: [f64; 2],
    pub transfer: PixelTransfer,
    /// The pixel maps (I_TO_I .. A_TO_A); initial size 1 holding 0.
    pub maps: [Vec<f32>; 10],
}

impl Default for PixelState {
    fn default() -> Self {
        PixelState { zoom: [1.0; 2], transfer: PixelTransfer::default(), maps: std::array::from_fn(|_| vec![0.0]) }
    }
}

pub(crate) fn clamp01(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

/// Which transfer operations `pixel_transfer_active` asks about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TransferKind {
    Color,
    Depth,
    Index,
}

fn map_index(map: GLenum, cmd: &str) -> GlResult<usize> {
    PIXEL_MAPS.iter().position(|&m| m == map).ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid map 0x{map:x}")))
}

/// The integer maximum a color map normalizes `kind` values by (index maps keep integers: 1).
fn norm_of(kind: MapKind, i: usize) -> f64 {
    if kind == MapKind::F || i < 2 {
        1.0
    } else if kind == MapKind::Ui {
        4_294_967_295.0
    } else {
        65535.0
    }
}

impl Context {
    /// `glPixelZoom`.
    pub fn pixel_zoom(&mut self, x: f64, y: f64) -> GlResult<()> {
        self.compat_only("glPixelZoom")?;
        self.compat.pixel.zoom = [x, y];
        // EXT_pixel_transform: PixelZoom sets the top of the pixel transform matrix stack to the scale matrix.
        self.compat.pixel_legacy.matrix.set_top([x, 0.0, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        Ok(())
    }

    /// `glPixelTransferf` / `glPixelTransferi`.
    pub fn pixel_transfer(&mut self, pname: GLenum, param: f64) -> GlResult<()> {
        self.compat_only("glPixelTransfer")?;
        let t = &mut self.compat.pixel.transfer;
        // (`Math.trunc`: a saturating cast here, NaN is 0.)
        let trunc = param.trunc() as i32;
        match pname {
            GL_MAP_COLOR => t.map_color = param != 0.0,
            GL_MAP_STENCIL => t.map_stencil = param != 0.0,
            GL_INDEX_SHIFT => t.index_shift = trunc,
            GL_INDEX_OFFSET => t.index_offset = trunc,
            GL_RED_SCALE => t.scale[0] = param,
            GL_GREEN_SCALE => t.scale[1] = param,
            GL_BLUE_SCALE => t.scale[2] = param,
            GL_ALPHA_SCALE => t.scale[3] = param,
            GL_RED_BIAS => t.bias[0] = param,
            GL_GREEN_BIAS => t.bias[1] = param,
            GL_BLUE_BIAS => t.bias[2] = param,
            GL_ALPHA_BIAS => t.bias[3] = param,
            GL_DEPTH_SCALE => t.depth_scale = param,
            GL_DEPTH_BIAS => t.depth_bias = param,
            _ => {
                // The imaging subset's post-convolution / post-color-matrix scale and bias.
                if self.imaging_pixel_transfer(pname, param) {
                    return Ok(());
                }
                return Err(GlError::invalid_enum(format!("glPixelTransfer: invalid pname 0x{pname:x}")));
            }
        }
        Ok(())
    }

    /// The pixel transfer state is not the identity for color / depth / index groups (TS `pixelTransferActive`).
    pub(crate) fn pixel_transfer_active(&self, kind: TransferKind) -> bool {
        let t = &self.compat.pixel.transfer;
        match kind {
            TransferKind::Color => t.map_color || t.scale.iter().any(|&v| v != 1.0) || t.bias.iter().any(|&v| v != 0.0),
            TransferKind::Depth => t.depth_scale != 1.0 || t.depth_bias != 0.0,
            TransferKind::Index => t.index_shift != 0 || t.index_offset != 0 || t.map_stencil,
        }
    }

    /// `glPixelMap{fv,uiv,usv}`: integer forms map the full integer range to [0, 1] for the color maps. `values`
    /// holds `mapsize` values of `kind` (little endian); `None`: a null pointer.
    pub fn pixel_map(&mut self, cmd: &str, map: GLenum, mapsize: i32, kind: MapKind, values: PixelMapSrc<'_>) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = map_index(map, cmd)?;
        if mapsize < 1 || mapsize as usize > MAX_PIXEL_MAP_TABLE {
            return Err(GlError::invalid_value(format!("{cmd}: invalid map size")));
        }
        let n = mapsize as usize;
        // The index maps need power-of-two sizes.
        if i < 6 && (n & (n - 1)) != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: index map sizes must be powers of two")));
        }
        let bytes = match values {
            PixelMapSrc::Bytes(b) => Some(b.to_vec()),
            // GL 4.6 8.4.3: an unpack buffer offset must be a multiple of the datum size.
            PixelMapSrc::Offset(o) if o % kind.elem() as u64 != 0 => {
                return Err(GlError::invalid_operation(format!("{cmd}: the offset is not a multiple of the datum size")));
            }
            PixelMapSrc::Offset(o) => self.pixel_unpack_data(o, (n * kind.elem()) as u64, cmd)?,
            PixelMapSrc::None => None,
        };
        let Some(bytes) = bytes else {
            return Err(GlError::invalid_operation(format!("{cmd}: no client data")));
        };
        if bytes.len() < n * kind.elem() {
            return Err(GlError::invalid_operation(format!("{cmd}: client data too small (need {} bytes)", n * kind.elem())));
        }
        let norm = norm_of(kind, i);
        let mut out = vec![0f32; n];
        for (k, o) in out.iter_mut().enumerate() {
            let p = k * kind.elem();
            let v = match kind {
                MapKind::F => f64::from(f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]])),
                MapKind::Ui => f64::from(u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]])),
                MapKind::Us => f64::from(u16::from_le_bytes([bytes[p], bytes[p + 1]])),
            };
            *o = if i >= 2 && kind == MapKind::F { clamp01(v) as f32 } else { (v / norm) as f32 };
        }
        self.compat.pixel.maps[i] = out;
        Ok(())
    }

    /// The size of a pixel map in values (0 for an invalid map enum).
    pub fn pixel_map_size(&self, map: GLenum) -> usize {
        PIXEL_MAPS.iter().position(|&m| m == map).map_or(0, |i| self.compat.pixel.maps[i].len())
    }

    /// Bytes `glGetPixelMap` of `kind` writes to client memory (0 for an invalid map enum).
    pub fn pixel_map_bytes(&self, map: GLenum, kind: MapKind) -> usize {
        self.pixel_map_size(map) * kind.elem()
    }

    /// `glGetPixelMap{fv,uiv,usv}` and, with `buf_size`, `glGetnPixelMap*` (INVALID_OPERATION when the map needs more
    /// than `buf_size` bytes of client memory).
    pub fn get_pixel_map(&mut self, cmd: &str, map: GLenum, kind: MapKind, buf_size: Option<i32>, dst: MapDst<'_>) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = map_index(map, cmd)?;
        let m = &self.compat.pixel.maps[i];
        let need = m.len() * kind.elem();
        if let Some(b) = buf_size {
            if !self.has_pack_buffer() && usize::try_from(b).map_or(true, |b| need > b) {
                return Err(GlError::invalid_operation(format!("{cmd}: bufSize too small")));
            }
        }
        // GL 4.6 8.4.3.1: a pack buffer offset must be a multiple of the datum size.
        if let MapDst::Offset(off) = dst {
            if off % kind.elem() as u64 != 0 {
                return Err(GlError::invalid_operation(format!("{cmd}: the offset is not a multiple of the datum size")));
            }
        }
        let norm = norm_of(kind, i);
        let mut bytes = Vec::with_capacity(need);
        for &v in m {
            match kind {
                MapKind::F => bytes.extend_from_slice(&v.to_le_bytes()),
                // (`Math.round`: halves go up; `>>> 0` on the unsigned forms.)
                MapKind::Ui => bytes.extend_from_slice(&(js_round(f64::from(v) * norm) as i64 as u32).to_le_bytes()),
                MapKind::Us => bytes.extend_from_slice(&(js_round(f64::from(v) * norm) as i64 as u16).to_le_bytes()),
            }
        }
        match dst {
            MapDst::None => {}
            MapDst::Client(out) => {
                let n = out.len().min(bytes.len());
                out[..n].copy_from_slice(&bytes[..n]);
            }
            MapDst::Offset(off) => {
                let Some(t) = self.pixel_pack_target(off, bytes.len() as u64, cmd)? else {
                    return Err(GlError::invalid_operation(format!("{cmd}: no destination")));
                };
                self.write_buffer_bytes(t.name, off, &bytes);
            }
        }
        Ok(())
    }

    /// `glGet*` of the pixel transfer state (`None`: not one of its pnames).
    pub(crate) fn pixel_state_value(&self, pname: GLenum) -> Option<Value> {
        let p = &self.compat.pixel;
        let t = &p.transfer;
        Some(match pname {
            GL_ZOOM_X => Value::Float(p.zoom[0]),
            GL_ZOOM_Y => Value::Float(p.zoom[1]),
            GL_MAP_COLOR => Value::Bool(t.map_color),
            GL_MAP_STENCIL => Value::Bool(t.map_stencil),
            GL_INDEX_SHIFT => Value::Int(i64::from(t.index_shift)),
            GL_INDEX_OFFSET => Value::Int(i64::from(t.index_offset)),
            GL_RED_SCALE => Value::Float(t.scale[0]),
            GL_GREEN_SCALE => Value::Float(t.scale[1]),
            GL_BLUE_SCALE => Value::Float(t.scale[2]),
            GL_ALPHA_SCALE => Value::Float(t.scale[3]),
            GL_RED_BIAS => Value::Float(t.bias[0]),
            GL_GREEN_BIAS => Value::Float(t.bias[1]),
            GL_BLUE_BIAS => Value::Float(t.bias[2]),
            GL_ALPHA_BIAS => Value::Float(t.bias[3]),
            GL_DEPTH_SCALE => Value::Float(t.depth_scale),
            GL_DEPTH_BIAS => Value::Float(t.depth_bias),
            GL_MAX_PIXEL_MAP_TABLE => Value::Int(MAX_PIXEL_MAP_TABLE as i64),
            _ => {
                let i = PIXEL_MAP_SIZES.iter().position(|&s| s == pname)?;
                Value::Int(p.maps[i].len() as i64)
            }
        })
    }
}

/// The source of `glPixelMap*` values.
#[derive(Clone, Copy, Debug)]
pub enum PixelMapSrc<'a> {
    /// A null pointer.
    None,
    /// Client memory (at least `mapsize` values).
    Bytes(&'a [u8]),
    /// A byte offset into the buffer bound to `GL_PIXEL_UNPACK_BUFFER`.
    Offset(u64),
}

/// JS `Math.round` (halves round up).
pub(crate) fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    #[test]
    fn core_profile_rejects() {
        let (mut c, _) = test_context();
        assert_eq!(c.pixel_zoom(1.0, 1.0).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.pixel_transfer(GL_RED_SCALE, 2.0).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn initial_values_and_transfer() {
        let mut c = compat();
        assert_eq!(c.pixel_state_value(GL_ZOOM_X), Some(Value::Float(1.0)));
        assert_eq!(c.pixel_state_value(GL_RED_SCALE), Some(Value::Float(1.0)));
        assert_eq!(c.pixel_state_value(GL_DEPTH_BIAS), Some(Value::Float(0.0)));
        assert_eq!(c.pixel_state_value(GL_MAX_PIXEL_MAP_TABLE), Some(Value::Int(256)));
        assert_eq!(c.pixel_state_value(GL_PIXEL_MAP_I_TO_I_SIZE), Some(Value::Int(1)));
        assert!(!c.pixel_transfer_active(TransferKind::Color));
        c.pixel_transfer(GL_RED_SCALE, 2.0).unwrap();
        assert!(c.pixel_transfer_active(TransferKind::Color));
        assert!(!c.pixel_transfer_active(TransferKind::Depth));
        c.pixel_transfer(GL_INDEX_OFFSET, 3.7).unwrap();
        assert_eq!(c.pixel_state_value(GL_INDEX_OFFSET), Some(Value::Int(3)));
        assert!(c.pixel_transfer_active(TransferKind::Index));
        c.pixel_transfer(GL_MAP_COLOR, 1.0).unwrap();
        assert_eq!(c.pixel_state_value(GL_MAP_COLOR), Some(Value::Bool(true)));
        assert_eq!(c.pixel_transfer(0x1234, 1.0).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn map_sizes_and_power_of_two() {
        let mut c = compat();
        let v = f32b(&[0.0; 8]);
        assert_eq!(c.pixel_map("glPixelMapfv", 0x1234, 1, MapKind::F, PixelMapSrc::Bytes(&v)).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_I_TO_I, 0, MapKind::F, PixelMapSrc::Bytes(&v)).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_I_TO_I, 257, MapKind::F, PixelMapSrc::Bytes(&v)).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_I_TO_R, 3, MapKind::F, PixelMapSrc::Bytes(&v)).unwrap_err().code, GL_INVALID_VALUE);
        // The color-to-color maps take any size.
        c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_R_TO_R, 3, MapKind::F, PixelMapSrc::Bytes(&v)).unwrap();
        assert_eq!(c.pixel_map_size(GL_PIXEL_MAP_R_TO_R), 3);
        assert_eq!(c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_R_TO_R, 3, MapKind::F, PixelMapSrc::None).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_R_TO_R, 3, MapKind::F, PixelMapSrc::Bytes(&v[..8])).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn map_values_clamp_and_normalize() {
        let mut c = compat();
        // Color maps clamp float values; index maps keep them.
        c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_R_TO_R, 2, MapKind::F, PixelMapSrc::Bytes(&f32b(&[-1.0, 2.0]))).unwrap();
        c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_I_TO_I, 2, MapKind::F, PixelMapSrc::Bytes(&f32b(&[-1.0, 7.0]))).unwrap();
        let mut out = [0u8; 8];
        c.get_pixel_map("glGetPixelMapfv", GL_PIXEL_MAP_R_TO_R, MapKind::F, None, MapDst::Client(&mut out)).unwrap();
        assert_eq!(out, f32b(&[0.0, 1.0])[..]);
        c.get_pixel_map("glGetPixelMapfv", GL_PIXEL_MAP_I_TO_I, MapKind::F, None, MapDst::Client(&mut out)).unwrap();
        assert_eq!(out, f32b(&[-1.0, 7.0])[..]);
        // usv: the full 16-bit range maps to [0, 1] for color maps.
        let us: Vec<u8> = [0u16, 65535].iter().flat_map(|v| v.to_le_bytes()).collect();
        c.pixel_map("glPixelMapusv", GL_PIXEL_MAP_G_TO_G, 2, MapKind::Us, PixelMapSrc::Bytes(&us)).unwrap();
        c.get_pixel_map("glGetPixelMapfv", GL_PIXEL_MAP_G_TO_G, MapKind::F, None, MapDst::Client(&mut out)).unwrap();
        assert_eq!(out, f32b(&[0.0, 1.0])[..]);
        let mut o16 = [0u8; 4];
        c.get_pixel_map("glGetPixelMapusv", GL_PIXEL_MAP_G_TO_G, MapKind::Us, None, MapDst::Client(&mut o16)).unwrap();
        assert_eq!(o16, [0, 0, 255, 255]);
        // ui: index maps keep integers.
        let ui: Vec<u8> = [5u32, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        c.pixel_map("glPixelMapuiv", GL_PIXEL_MAP_S_TO_S, 2, MapKind::Ui, PixelMapSrc::Bytes(&ui)).unwrap();
        c.get_pixel_map("glGetPixelMapuiv", GL_PIXEL_MAP_S_TO_S, MapKind::Ui, None, MapDst::Client(&mut out)).unwrap();
        assert_eq!(out, ui[..]);
    }

    #[test]
    fn buffer_offsets_must_be_datum_aligned() {
        // GL 4.6 8.4.3 / 8.4.3.1: INVALID_OPERATION for an offset that is not a multiple of the datum size.
        let mut c = compat();
        assert_eq!(c.pixel_map("glPixelMapfv", GL_PIXEL_MAP_R_TO_R, 1, MapKind::F, PixelMapSrc::Offset(2)).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.pixel_map("glPixelMapusv", GL_PIXEL_MAP_R_TO_R, 1, MapKind::Us, PixelMapSrc::Offset(1)).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.get_pixel_map("glGetPixelMapuiv", GL_PIXEL_MAP_I_TO_I, MapKind::Ui, None, MapDst::Offset(6)).unwrap_err().code, GL_INVALID_OPERATION);
    }

    #[test]
    fn getn_checks_buf_size() {
        let mut c = compat();
        let mut out = [0u8; 4];
        assert_eq!(c.get_pixel_map("glGetnPixelMapfv", GL_PIXEL_MAP_I_TO_I, MapKind::F, Some(3), MapDst::Client(&mut out)).unwrap_err().code, GL_INVALID_OPERATION);
        c.get_pixel_map("glGetnPixelMapfv", GL_PIXEL_MAP_I_TO_I, MapKind::F, Some(4), MapDst::Client(&mut out)).unwrap();
    }
}
