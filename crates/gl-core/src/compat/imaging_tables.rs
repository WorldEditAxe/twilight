//! Color tables (`GL_COLOR_TABLE`, `GL_POST_CONVOLUTION_COLOR_TABLE`, `GL_POST_COLOR_MATRIX_COLOR_TABLE` and their
//! proxies): `glColorTable`, `glColorSubTable`, `glCopyColorTable`, `glCopyColorSubTable`, the parameters and the
//! getters. Port of the color table section of `src/gl/context-imaging.ts`.

use super::imaging::{PROXY_TABLES, TABLES};
use super::imaging_ops::*;
use super::pixel_transfer::clamp01;
use crate::enums::*;
use crate::textures::{PixelDst, PixelSrc};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

fn is_pow2(v: i32) -> bool {
    v > 0 && (v & (v - 1)) == 0
}

/// Index into `ImagingState::tables` of a table / proxy target (`proxy`: proxies are allowed).
fn table_index(cmd: &str, target: GLenum, proxy: bool) -> GlResult<usize> {
    if let Some(i) = TABLES.iter().position(|&t| t == target) {
        return Ok(i);
    }
    if proxy {
        if let Some(i) = PROXY_TABLES.iter().position(|&t| t == target) {
            return Ok(TABLES.len() + i);
        }
    }
    Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:x}")))
}

fn is_proxy(i: usize) -> bool {
    i >= TABLES.len()
}

impl Context {
    /// Stores RGBA groups as color table entries: scaled, biased, clamped and reduced to the base format (TS
    /// `tableEntries`).
    fn table_entries(&self, i: usize, mut groups: Vec<f32>) -> Vec<f32> {
        let t = &self.compat.imaging.tables[i];
        scale_bias(&mut groups, &t.scale, &t.bias);
        for v in groups.iter_mut() {
            *v = clamp01(f64::from(*v)) as f32;
        }
        rebase(&groups, t.base)
    }

    /// Validation of `glColorTable` / `glCopyColorTable`: the table index, or `None` after a proxy was set to the
    /// "too large" state (TS `defineTable`).
    fn define_table(&mut self, cmd: &str, target: GLenum, internalformat: GLenum, width: i32) -> GlResult<Option<usize>> {
        let i = table_index(cmd, target, true)?;
        if imaging_format(internalformat, true).is_none() {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        }
        if width < 0 || (width != 0 && !is_pow2(width)) {
            return Err(GlError::invalid_value(format!("{cmd}: width must be 0 or a power of two")));
        }
        if width as u32 > MAX_COLOR_TABLE_WIDTH {
            if is_proxy(i) {
                let t = &mut self.compat.imaging.tables[i];
                t.width = 0;
                t.internalformat = 0;
                t.data = Vec::new();
                return Ok(None);
            }
            return Err(GlError { code: GL_TABLE_TOO_LARGE, message: format!("{cmd}: table too large").into() });
        }
        Ok(Some(i))
    }

    /// `glColorTable`.
    pub fn color_table(&mut self, target: GLenum, internalformat: GLenum, width: i32, format: GLenum, type_: GLenum, table: PixelSrc<'_>) -> GlResult<()> {
        let cmd = "glColorTable";
        self.compat_only(cmd)?;
        table_index(cmd, target, true)?;
        let Some((base, _)) = imaging_format(internalformat, true) else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        };
        self.imaging_check_format(cmd, format, type_)?;
        let Some(i) = self.define_table(cmd, target, internalformat, width)? else { return Ok(()) };
        let w = width as u32;
        if is_proxy(i) {
            let t = &mut self.compat.imaging.tables[i];
            t.width = w;
            t.internalformat = internalformat;
            t.base = base;
            t.data = Vec::new();
            return Ok(());
        }
        let groups = if w > 0 { self.imaging_unpack(cmd, width, 1, format, type_, table)? } else { Vec::new() };
        let t = &mut self.compat.imaging.tables[i];
        t.width = w;
        t.internalformat = internalformat;
        t.base = base;
        let data = self.table_entries(i, groups);
        self.compat.imaging.tables[i].data = data;
        Ok(())
    }

    /// `glColorSubTable`.
    pub fn color_sub_table(&mut self, target: GLenum, start: i32, count: i32, format: GLenum, type_: GLenum, data: PixelSrc<'_>) -> GlResult<()> {
        let cmd = "glColorSubTable";
        self.compat_only(cmd)?;
        let i = table_index(cmd, target, false)?;
        self.imaging_check_format(cmd, format, type_)?;
        let width = i64::from(self.compat.imaging.tables[i].width);
        if start < 0 || count < 0 || i64::from(start) + i64::from(count) > width {
            return Err(GlError::invalid_value(format!("{cmd}: entries out of range")));
        }
        if count == 0 {
            return Ok(());
        }
        let groups = self.imaging_unpack(cmd, count, 1, format, type_, data)?;
        let entries = self.table_entries(i, groups);
        self.set_table_entries(i, start as usize, &entries);
        Ok(())
    }

    fn set_table_entries(&mut self, i: usize, start: usize, entries: &[f32]) {
        let d = &mut self.compat.imaging.tables[i].data;
        let at = start * 4;
        if let Some(dst) = d.get_mut(at..at + entries.len()) {
            dst.copy_from_slice(entries);
        }
    }

    /// `glCopyColorTable`: reads the framebuffer (a blocking command).
    pub fn copy_color_table(&mut self, target: GLenum, internalformat: GLenum, x: i32, y: i32, width: i32) -> GlResult<()> {
        let cmd = "glCopyColorTable";
        self.compat_only(cmd)?;
        if PROXY_TABLES.contains(&target) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let Some(i) = self.define_table(cmd, target, internalformat, width)? else { return Ok(()) };
        let Some((base, _)) = imaging_format(internalformat, true) else { return Ok(()) };
        let Some(groups) = self.read_color_groups(x, y, width, 1, cmd)? else { return Ok(()) };
        let t = &mut self.compat.imaging.tables[i];
        t.width = width as u32;
        t.internalformat = internalformat;
        t.base = base;
        let data = self.table_entries(i, groups);
        self.compat.imaging.tables[i].data = data;
        Ok(())
    }

    /// `glCopyColorSubTable`: reads the framebuffer (a blocking command).
    pub fn copy_color_sub_table(&mut self, target: GLenum, start: i32, x: i32, y: i32, width: i32) -> GlResult<()> {
        let cmd = "glCopyColorSubTable";
        self.compat_only(cmd)?;
        let i = table_index(cmd, target, false)?;
        let tw = i64::from(self.compat.imaging.tables[i].width);
        if start < 0 || width < 0 || i64::from(start) + i64::from(width) > tw {
            return Err(GlError::invalid_value(format!("{cmd}: entries out of range")));
        }
        if width == 0 {
            return Ok(());
        }
        let Some(groups) = self.read_color_groups(x, y, width, 1, cmd)? else { return Ok(()) };
        let entries = self.table_entries(i, groups);
        self.set_table_entries(i, start as usize, &entries);
        Ok(())
    }

    /// `glColorTableParameter{fv,iv}`: `params` holds the four values of scale / bias (the C entry points read 4).
    pub fn color_table_parameter(&mut self, cmd: &str, target: GLenum, pname: GLenum, params: &[f64]) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = table_index(cmd, target, false)?;
        if pname != GL_COLOR_TABLE_SCALE && pname != GL_COLOR_TABLE_BIAS {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
        }
        let v: [f64; 4] = std::array::from_fn(|k| params.get(k).copied().unwrap_or(f64::NAN));
        let t = &mut self.compat.imaging.tables[i];
        if pname == GL_COLOR_TABLE_SCALE {
            t.scale = v;
        } else {
            t.bias = v;
        }
        Ok(())
    }

    /// Number of values `glColorTableParameter*` reads for `pname` (0: an invalid pname, nothing is read).
    pub fn color_table_parameter_count(pname: GLenum) -> usize {
        if pname == GL_COLOR_TABLE_SCALE || pname == GL_COLOR_TABLE_BIAS {
            4
        } else {
            0
        }
    }

    /// `glGetColorTableParameter{fv,iv}` (`int`: rounded integers for the vector values).
    pub fn get_color_table_parameter(&mut self, cmd: &str, target: GLenum, pname: GLenum, int: bool) -> GlResult<Vec<f64>> {
        self.compat_only(cmd)?;
        let i = table_index(cmd, target, true)?;
        let t = &self.compat.imaging.tables[i];
        let sizes = component_sizes(t.internalformat);
        let size = |k: usize| f64::from(if t.width > 0 { sizes[k] } else { 0 });
        let round = |v: [f64; 4]| -> Vec<f64> { v.iter().map(|&x| if int { super::pixel_transfer::js_round(x) } else { x }).collect() };
        match pname {
            GL_COLOR_TABLE_SCALE if !is_proxy(i) => return Ok(round(t.scale)),
            GL_COLOR_TABLE_BIAS if !is_proxy(i) => return Ok(round(t.bias)),
            GL_COLOR_TABLE_FORMAT => return Ok(vec![f64::from(t.internalformat)]),
            GL_COLOR_TABLE_WIDTH => return Ok(vec![f64::from(t.width)]),
            GL_COLOR_TABLE_RED_SIZE | GL_COLOR_TABLE_GREEN_SIZE | GL_COLOR_TABLE_BLUE_SIZE | GL_COLOR_TABLE_ALPHA_SIZE | GL_COLOR_TABLE_LUMINANCE_SIZE | GL_COLOR_TABLE_INTENSITY_SIZE => {
                return Ok(vec![size((pname - GL_COLOR_TABLE_RED_SIZE) as usize)]);
            }
            _ => {}
        }
        Err(GlError::invalid_enum(format!("{cmd}: invalid pname")))
    }

    /// Bytes `glGetColorTable` writes to client memory (0 for an invalid target / format).
    pub fn color_table_pack_bytes(&self, target: GLenum, format: GLenum, type_: GLenum) -> usize {
        match table_index("", target, false) {
            Ok(i) => self.imaging_pack_bytes(self.compat.imaging.tables[i].width, 1, format, type_),
            Err(_) => 0,
        }
    }

    /// `glGetColorTable` and, with `buf_size`, `glGetnColorTable`.
    pub fn get_color_table(&mut self, cmd: &str, target: GLenum, format: GLenum, type_: GLenum, buf_size: Option<i32>, table: PixelDst<'_>) -> GlResult<()> {
        self.compat_only(cmd)?;
        let i = table_index(cmd, target, false)?;
        self.imaging_check_format(cmd, format, type_)?;
        let t = &self.compat.imaging.tables[i];
        let groups = return_groups(&t.data, t.base);
        let w = t.width;
        self.imaging_pack(cmd, &groups, w, u32::from(w > 0), format, type_, table, buf_size)
    }
}
