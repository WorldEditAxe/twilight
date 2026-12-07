//! The `glDraw*` / `glMultiDraw*` entry points and indirect draw argument handling. Port of
//! `src/gl/draw/commands.ts`.
//!
//! The entry points return `GlResult<()>` for the API layer to record. Multi-draws record the error of each
//! failing draw themselves (the GL continues with the next one) and succeed.

use std::sync::Arc;

use super::types::{DrawOpts, GpuIndirect, Indices, ADJACENCY_MODES, LEGACY_MODES};
use crate::enums::*;
use crate::mappings::draw_mode;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Where an indirect draw's commands are (TS `indirect: number` plus the compatibility client memory).
#[derive(Clone, Debug)]
pub enum IndirectSrc {
    /// A byte offset into `GL_DRAW_INDIRECT_BUFFER`.
    Offset(u64),
    /// Compatibility / ES without a buffer: the command words in client memory (copied by the API layer: all the
    /// commands of the call).
    Client(Arc<[u8]>),
}

/// `GL_PARAMETER_BUFFER` draw counts of the `*IndirectCount` draws: (buffer name, byte offset).
pub type CountGate = (u32, u64);

fn words(bytes: &[u8], at: usize, n: usize) -> Option<Vec<u32>> {
    let s = bytes.get(at..at + n * 4)?;
    Some(s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

impl Context {
    /// Whether the bound vertex array has an element array buffer (the `indices` argument of the element draws is
    /// then an offset, else client memory).
    pub fn has_element_buffer(&self) -> bool {
        self.vao_element_buffer() != 0
    }

    // -- public draw entry points ---------------------------------------------------

    /// `glDrawArrays`.
    pub fn draw_arrays(&mut self, mode: GLenum, first: i32, count: i32) -> GlResult<()> {
        if first < 0 {
            return Err(GlError::invalid_value("glDrawArrays: negative first"));
        }
        if let Some(result) = self.draw_arrays_from_single_plan(mode, first, count, 1, 0) {
            crate::planlog::note_replay(&result);
            return result;
        }
        if let Some(result) = self.draw_from_template(mode, super::draw_body::TemplateDraw::Arrays { first, count, instances: 1, base_instance: 0 }) {
            return result;
        }
        self.draw("glDrawArrays", mode, DrawOpts { first: i64::from(first), count: i64::from(count), ..DrawOpts::default() })
    }

    /// `glDrawArraysInstanced` and `glDrawArraysInstancedBaseInstance` (`cmd` names the command).
    pub fn draw_arrays_instanced(&mut self, cmd: &str, mode: GLenum, first: i32, count: i32, instances: i32, base_instance: u32) -> GlResult<()> {
        if let Some(result) = self.draw_arrays_from_single_plan(mode, first, count, instances, base_instance) {
            crate::planlog::note_replay(&result);
            return result;
        }
        if let Some(result) = self.draw_from_template(mode, super::draw_body::TemplateDraw::Arrays { first, count, instances, base_instance }) {
            return result;
        }
        self.draw(cmd, mode, DrawOpts { first: i64::from(first), count: i64::from(count), instances: i64::from(instances), base_instance, ..DrawOpts::default() })
    }

    /// `glDrawElements`.
    pub fn draw_elements(&mut self, mode: GLenum, count: i32, ty: GLenum, indices: Indices) -> GlResult<()> {
        if let Some(result) = self.draw_elements_from_single_plan(mode, count, ty, &indices, 1, 0, 0) {
            crate::planlog::note_replay(&result);
            return result;
        }
        match &indices {
            Indices::Offset(offset) => {
                if let Some(result) = self.draw_from_template(mode, super::draw_body::TemplateDraw::Elements { count, ty, offset: *offset, instances: 1, base_vertex: 0, base_instance: 0 }) {
                    return result;
                }
            }
            Indices::Client(bytes) => {
                if let Some(result) = self.draw_from_template_client_indices(mode, super::draw_body::TemplateDraw::Elements { count, ty, offset: 0, instances: 1, base_vertex: 0, base_instance: 0 }, bytes) {
                    return result;
                }
            }
            Indices::None => {}
        }
        self.draw("glDrawElements", mode, DrawOpts::elements(i64::from(count), ty, indices, 1))
    }

    /// `glDrawElementsBaseVertex`, `glDrawElementsInstanced`, `glDrawElementsInstancedBaseVertex`,
    /// `glDrawElementsInstancedBaseInstance` and `glDrawElementsInstancedBaseVertexBaseInstance` (`cmd` names the
    /// command).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_elements_instanced(&mut self, cmd: &str, mode: GLenum, count: i32, ty: GLenum, indices: Indices, instances: i32, base_vertex: i32, base_instance: u32) -> GlResult<()> {
        if let Some(result) = self.draw_elements_from_single_plan(mode, count, ty, &indices, instances, base_vertex, base_instance) {
            crate::planlog::note_replay(&result);
            return result;
        }
        match &indices {
            Indices::Offset(offset) => {
                if let Some(result) = self.draw_from_template(mode, super::draw_body::TemplateDraw::Elements { count, ty, offset: *offset, instances, base_vertex, base_instance }) {
                    return result;
                }
            }
            Indices::Client(bytes) => {
                if let Some(result) = self.draw_from_template_client_indices(mode, super::draw_body::TemplateDraw::Elements { count, ty, offset: 0, instances, base_vertex, base_instance }, bytes) {
                    return result;
                }
            }
            Indices::None => {}
        }
        self.draw(cmd, mode, DrawOpts { base_vertex, base_instance, ..DrawOpts::elements(i64::from(count), ty, indices, i64::from(instances)) })
    }

    /// `glDrawRangeElements` and `glDrawRangeElementsBaseVertex`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_range_elements(&mut self, cmd: &str, mode: GLenum, start: u32, end: u32, count: i32, ty: GLenum, indices: Indices, base_vertex: i32) -> GlResult<()> {
        if end < start {
            return Err(GlError::invalid_value(format!("{cmd}: end < start")));
        }
        match &indices {
            Indices::Offset(offset) => {
                if let Some(result) = self.draw_from_template(mode, super::draw_body::TemplateDraw::Elements { count, ty, offset: *offset, instances: 1, base_vertex, base_instance: 0 }) {
                    return result;
                }
            }
            Indices::Client(bytes) => {
                if let Some(result) = self.draw_from_template_client_indices(mode, super::draw_body::TemplateDraw::Elements { count, ty, offset: 0, instances: 1, base_vertex, base_instance: 0 }, bytes) {
                    return result;
                }
            }
            Indices::None => {}
        }
        self.draw(cmd, mode, DrawOpts { base_vertex, ..DrawOpts::elements(i64::from(count), ty, indices, 1) })
    }

    /// Whether the mode and index type of an element draw are valid (the API layer reads client index memory only
    /// for draws that pass the argument checks).
    pub fn element_draw_args_valid(&self, mode: GLenum, ty: GLenum) -> bool {
        (draw_mode(mode).is_some() || ADJACENCY_MODES.contains(&mode) || mode == GL_PATCHES || (self.is_compat() && LEGACY_MODES.contains(&mode)))
            && matches!(ty, GL_UNSIGNED_BYTE | GL_UNSIGNED_SHORT | GL_UNSIGNED_INT)
    }

    /// Errors of the glMultiDraw* commands, reported once before any draw (GL 4.6 10.4) (TS `multiDrawCheck`).
    fn multi_draw_check(&self, func: &str, mode: GLenum, count: Option<&[i32]>, drawcount: i32, ty: Option<GLenum>) -> GlResult<()> {
        if draw_mode(mode).is_none() && !ADJACENCY_MODES.contains(&mode) && mode != GL_PATCHES && !(self.is_compat() && LEGACY_MODES.contains(&mode)) {
            return Err(GlError::invalid_enum(format!("{func}: invalid mode 0x{mode:x}")));
        }
        if let Some(t) = ty {
            if !matches!(t, GL_UNSIGNED_BYTE | GL_UNSIGNED_SHORT | GL_UNSIGNED_INT) {
                return Err(GlError::invalid_enum(format!("{func}: invalid index type")));
            }
        }
        if drawcount < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative drawcount")));
        }
        for i in 0..drawcount as usize {
            if count.and_then(|c| c.get(i)).is_none_or(|&c| c < 0) {
                return Err(GlError::invalid_value(format!("{func}: negative count")));
            }
        }
        Ok(())
    }

    /// `glMultiDrawArrays` (`first` `None`: all 0).
    pub fn multi_draw_arrays(&mut self, mode: GLenum, first: Option<&[i32]>, count: &[i32], drawcount: i32) -> GlResult<()> {
        self.multi_draw_check("glMultiDrawArrays", mode, Some(count), drawcount, None)?;
        let batch = self.batch_begin();
        for i in 0..drawcount as usize {
            let r = self.draw("glMultiDrawArrays", mode, DrawOpts { first: i64::from(first.and_then(|f| f.get(i)).copied().unwrap_or(0)), count: i64::from(count[i]), draw_id: i as u32, ..DrawOpts::default() });
            self.record(r);
        }
        self.batch_end(batch);
        Ok(())
    }

    /// `glMultiDrawElements` and `glMultiDrawElementsBaseVertex` (`indices`: one per draw).
    pub fn multi_draw_elements(&mut self, cmd: &str, mode: GLenum, count: &[i32], ty: GLenum, indices: &[Indices], drawcount: i32, base_vertex: Option<&[i32]>) -> GlResult<()> {
        self.multi_draw_check(cmd, mode, Some(count), drawcount, Some(ty))?;
        let batch = self.batch_begin();
        for i in 0..drawcount as usize {
            let ind = indices.get(i).cloned().unwrap_or_default();
            let bv = base_vertex.and_then(|b| b.get(i)).copied().unwrap_or(0);
            let r = self.draw(cmd, mode, DrawOpts { base_vertex: bv, draw_id: i as u32, ..DrawOpts::elements(i64::from(count[i]), ty, ind, 1) });
            self.record(r);
        }
        self.batch_end(batch);
        Ok(())
    }

    // -- indirect draws ---------------------------------------------------------------

    /// Validates an indirect draw (GL 4.6 10.4): the command must lie inside the bound DRAW_INDIRECT_BUFFER at a
    /// multiple of 4 (TS `indirectBuffer`). Returns the buffer's name.
    fn indirect_buffer(&self, func: &str, offset: u64, size: u64) -> GlResult<u32> {
        let name = self.bound_buffer_name(GL_DRAW_INDIRECT_BUFFER);
        let t = self.share.lock();
        let b = t.buffers.get(name).filter(|b| b.gpu.is_some()).ok_or_else(|| GlError::invalid_operation(format!("{func}: no GL_DRAW_INDIRECT_BUFFER bound")))?;
        if offset % 4 != 0 {
            return Err(GlError::invalid_value(format!("{func}: offset must be a non-negative multiple of 4")));
        }
        if offset + size > b.size {
            return Err(GlError::invalid_operation(format!("{func}: command exceeds the indirect buffer")));
        }
        if b.is_mapped_non_persistent() {
            return Err(GlError::invalid_operation(format!("{func}: indirect buffer is mapped")));
        }
        Ok(name)
    }

    /// Checks shared by all indirect draws before the command is read (TS `indirectPrecheck`).
    fn indirect_precheck(&self, func: &str, mode: GLenum, ty: Option<GLenum>) -> GlResult<()> {
        self.indirect_enum_check(func, mode, ty)?;
        self.vao_bound_for_draw(func)?;
        if ty.is_some() && self.vao_element_buffer() == 0 {
            return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound")));
        }
        Ok(())
    }

    /// The mode and index type of an indirect draw: validated by glMultiDraw*Indirect* before any draw, also when
    /// there are none (GL 4.6 10.4: "if (mode [or type] is invalid) generate appropriate error").
    fn indirect_enum_check(&self, func: &str, mode: GLenum, ty: Option<GLenum>) -> GlResult<()> {
        if draw_mode(mode).is_none() && !ADJACENCY_MODES.contains(&mode) && mode != GL_PATCHES && !(self.is_compat() && LEGACY_MODES.contains(&mode)) {
            return Err(GlError::invalid_enum(format!("{func}: invalid mode 0x{mode:x}")));
        }
        if let Some(t) = ty {
            if !matches!(t, GL_UNSIGNED_BYTE | GL_UNSIGNED_SHORT | GL_UNSIGNED_INT) {
                return Err(GlError::invalid_enum(format!("{func}: invalid index type")));
            }
        }
        Ok(())
    }

    /// The indirect command words when the buffer contents are known on the CPU (TS `indirectWords`).
    fn indirect_words(&self, buffer: u32, offset: u64, n: usize) -> Option<Vec<u32>> {
        let t = self.share.lock();
        let b = t.buffers.get(buffer).filter(|b| b.shadow_valid)?;
        words(&b.shadow, offset as usize, n)
    }


    /// One indirect array draw (TS `drawArraysIndirect`).
    fn draw_arrays_indirect_one(&mut self, func: &str, mode: GLenum, src: &IndirectSrc, index: usize, stride: u64, draw_id: u32, gate: Option<CountGate>) -> GlResult<()> {
        self.indirect_precheck(func, mode, None)?;
        let cmd_offset = index as u64 * stride;
        if gate.is_none() {
            let cw = match src {
                IndirectSrc::Client(b) => Some(words(b, cmd_offset as usize, 4).ok_or_else(|| GlError::invalid_operation(format!("{func}: the command memory cannot be read")))?),
                IndirectSrc::Offset(_) => None,
            };
            if let Some(w) = cw {
                return self.draw(func, mode, DrawOpts { first: i64::from(w[2]), count: i64::from(w[0]), instances: i64::from(w[1]), base_instance: w[3], draw_id, ..DrawOpts::default() });
            }
        }
        let IndirectSrc::Offset(base) = src else { return Err(GlError::invalid_operation(format!("{func}: no GL_DRAW_INDIRECT_BUFFER bound"))) };
        let offset = base + cmd_offset;
        if gate.is_none() {
            if let Some(w) = self.client_indirect_words(func, offset, 4) {
                let w = w?;
                return self.draw(func, mode, DrawOpts { first: i64::from(w[2]), count: i64::from(w[0]), instances: i64::from(w[1]), base_instance: w[3], draw_id, ..DrawOpts::default() });
            }
        }
        let b = self.indirect_buffer(func, offset, 16)?;
        if gate.is_none() {
            // Contents known on the CPU: draw directly (covers modes WebGPU indirect draws cannot express).
            if let Some(w) = self.indirect_words(b, offset, 4) {
                return self.draw(func, mode, DrawOpts { first: i64::from(w[2]), count: i64::from(w[0]), instances: i64::from(w[1]), base_instance: w[3], draw_id, ..DrawOpts::default() });
            }
        }
        let gpu = self.indirect_gpu(b, offset, gate, draw_id)?;
        self.draw(func, mode, DrawOpts { count: 1, indirect: Some(gpu), draw_id, ..DrawOpts::default() })
    }

    /// The GPU description of an indirect command (TS `{ buffer, offset, count, drawIndex }`).
    fn indirect_gpu(&self, buffer: u32, offset: u64, gate: Option<CountGate>, draw_index: u32) -> GlResult<Arc<GpuIndirect>> {
        let t = self.share.lock();
        let g = t.buffers.get(buffer).and_then(|b| b.gpu()).ok_or_else(|| GlError::invalid_operation("indirect buffer has no storage"))?;
        let mut ind = GpuIndirect::new(buffer, g.0, offset);
        if let Some((cb, co)) = gate {
            let cg = t.buffers.get(cb).and_then(|b| b.gpu()).ok_or_else(|| GlError::invalid_operation("parameter buffer has no storage"))?;
            ind.count = Some((cb, cg.0, co));
            ind.draw_index = Some(draw_index);
        }
        Ok(Arc::new(ind))
    }

    /// One indirect element draw (TS `drawElementsIndirect`).
    #[allow(clippy::too_many_arguments)]
    fn draw_elements_indirect_one(&mut self, func: &str, mode: GLenum, ty: GLenum, src: &IndirectSrc, index: usize, stride: u64, draw_id: u32, gate: Option<CountGate>) -> GlResult<()> {
        self.indirect_precheck(func, mode, Some(ty))?;
        let size = u64::from(super::types::index_size(Some(ty)));
        let cmd_offset = index as u64 * stride;
        let elements = |w: &[u32]| DrawOpts {
            base_vertex: w[3] as i32,
            base_instance: w[4],
            draw_id,
            ..DrawOpts::elements(i64::from(w[0]), ty, Indices::Offset(u64::from(w[2]) * size), i64::from(w[1]))
        };
        if gate.is_none() {
            if let IndirectSrc::Client(b) = src {
                let w = words(b, cmd_offset as usize, 5).ok_or_else(|| GlError::invalid_operation(format!("{func}: the command memory cannot be read")))?;
                return self.draw(func, mode, elements(&w));
            }
        }
        let IndirectSrc::Offset(base) = src else { return Err(GlError::invalid_operation(format!("{func}: no GL_DRAW_INDIRECT_BUFFER bound"))) };
        let offset = base + cmd_offset;
        if gate.is_none() {
            if let Some(w) = self.client_indirect_words(func, offset, 5) {
                return self.draw(func, mode, elements(&w?));
            }
        }
        let b = self.indirect_buffer(func, offset, 20)?;
        if gate.is_none() {
            if let Some(w) = self.indirect_words(b, offset, 5) {
                return self.draw(func, mode, elements(&w));
            }
        }
        let gpu = self.indirect_gpu(b, offset, gate, draw_id)?;
        self.draw(func, mode, DrawOpts { count: 1, index_type: Some(ty), indices: Indices::Offset(0), indirect: Some(gpu), draw_id, ..DrawOpts::default() })
    }

    /// `glDrawArraysIndirect`.
    pub fn draw_arrays_indirect(&mut self, mode: GLenum, src: IndirectSrc) -> GlResult<()> {
        self.es_indirect_ok("glDrawArraysIndirect", false)?;
        self.draw_arrays_indirect_one("glDrawArraysIndirect", mode, &src, 0, 16, 0, None)
    }

    /// `glDrawElementsIndirect`.
    pub fn draw_elements_indirect(&mut self, mode: GLenum, ty: GLenum, src: IndirectSrc) -> GlResult<()> {
        self.es_indirect_ok("glDrawElementsIndirect", true)?;
        self.draw_elements_indirect_one("glDrawElementsIndirect", mode, ty, &src, 0, 20, 0, None)
    }

    /// `glMultiDrawArraysIndirect`.
    pub fn multi_draw_arrays_indirect(&mut self, mode: GLenum, src: IndirectSrc, drawcount: i32, stride: i32) -> GlResult<()> {
        self.multi_draw_arrays_indirect_gated("glMultiDrawArraysIndirect", mode, src, drawcount, stride, None)
    }

    fn multi_draw_arrays_indirect_gated(&mut self, func: &str, mode: GLenum, src: IndirectSrc, drawcount: i32, stride: i32, gate: Option<CountGate>) -> GlResult<()> {
        self.indirect_enum_check(func, mode, None)?;
        // GL 4.6 10.4: drawcount must be positive (desktop; the *IndirectCount draws pass their maxdrawcount, which may
        // be 0, as a gated drawcount).
        if drawcount < 0 || (drawcount == 0 && gate.is_none() && !self.is_native_es()) {
            return Err(GlError::invalid_value(format!("{func}: drawcount is not positive")));
        }
        if stride % 4 != 0 || stride < 0 {
            return Err(GlError::invalid_value(format!("{func}: stride must be a multiple of 4")));
        }
        let s = if stride == 0 { 16 } else { stride as u64 };
        let batch = self.batch_begin();
        for i in 0..drawcount as usize {
            let r = self.draw_arrays_indirect_one(func, mode, &src, i, s, i as u32, gate);
            self.record(r);
        }
        self.batch_end(batch);
        Ok(())
    }

    /// `glMultiDrawElementsIndirect`.
    pub fn multi_draw_elements_indirect(&mut self, mode: GLenum, ty: GLenum, src: IndirectSrc, drawcount: i32, stride: i32) -> GlResult<()> {
        self.multi_draw_elements_indirect_gated("glMultiDrawElementsIndirect", mode, ty, src, drawcount, stride, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn multi_draw_elements_indirect_gated(&mut self, func: &str, mode: GLenum, ty: GLenum, src: IndirectSrc, drawcount: i32, stride: i32, gate: Option<CountGate>) -> GlResult<()> {
        self.indirect_enum_check(func, mode, Some(ty))?;
        // GL 4.6 10.4: drawcount must be positive (desktop; the *IndirectCount draws pass their maxdrawcount, which may
        // be 0, as a gated drawcount).
        if drawcount < 0 || (drawcount == 0 && gate.is_none() && !self.is_native_es()) {
            return Err(GlError::invalid_value(format!("{func}: drawcount is not positive")));
        }
        if stride % 4 != 0 || stride < 0 {
            return Err(GlError::invalid_value(format!("{func}: stride must be a multiple of 4")));
        }
        let s = if stride == 0 { 20 } else { stride as u64 };
        let batch = self.batch_begin();
        for i in 0..drawcount as usize {
            let r = self.draw_elements_indirect_one(func, mode, ty, &src, i, s, i as u32, gate);
            self.record(r);
        }
        self.batch_end(batch);
        Ok(())
    }

    /// `glMultiDrawArraysIndirectCount`.
    pub fn multi_draw_arrays_indirect_count(&mut self, mode: GLenum, offset: u64, drawcount: u64, maxdrawcount: i32, stride: i32) -> GlResult<()> {
        let s = if stride == 0 { 16 } else { stride };
        let n = self.indirect_count(drawcount, maxdrawcount, offset, s, 16, "glMultiDrawArraysIndirectCount")?;
        match n {
            // Draw count written by the GPU: maxdrawcount draws, each skipped on the GPU unless its index is below
            // the count.
            None => {
                let gate = (self.bound_buffer_name(GL_PARAMETER_BUFFER), drawcount);
                self.multi_draw_arrays_indirect_gated("glMultiDrawArraysIndirectCount", mode, IndirectSrc::Offset(offset), maxdrawcount, stride, Some(gate))
            }
            Some(n) if n > 0 => self.multi_draw_arrays_indirect(mode, IndirectSrc::Offset(offset), n, stride),
            Some(_) => Ok(()),
        }
    }

    /// `glMultiDrawElementsIndirectCount`.
    pub fn multi_draw_elements_indirect_count(&mut self, mode: GLenum, ty: GLenum, offset: u64, drawcount: u64, maxdrawcount: i32, stride: i32) -> GlResult<()> {
        let s = if stride == 0 { 20 } else { stride };
        let n = self.indirect_count(drawcount, maxdrawcount, offset, s, 20, "glMultiDrawElementsIndirectCount")?;
        match n {
            None => {
                let gate = (self.bound_buffer_name(GL_PARAMETER_BUFFER), drawcount);
                self.multi_draw_elements_indirect_gated("glMultiDrawElementsIndirectCount", mode, ty, IndirectSrc::Offset(offset), maxdrawcount, stride, Some(gate))
            }
            Some(n) if n > 0 => self.multi_draw_elements_indirect(mode, ty, IndirectSrc::Offset(offset), n, stride),
            Some(_) => Ok(()),
        }
    }

    /// Draw count of the *IndirectCount draws (GL 4.6 10.4): the count, or `None` when only the GPU knows it (TS
    /// `indirectCount`).
    fn indirect_count(&self, offset: u64, max: i32, indirect: u64, stride: i32, cmd_size: u64, func: &str) -> GlResult<Option<i32>> {
        if offset % 4 != 0 {
            return Err(GlError::invalid_value(format!("{func}: drawcount offset must be a multiple of 4")));
        }
        if max < 0 || stride % 4 != 0 {
            return Err(GlError::invalid_value(format!("{func}: negative maxdrawcount or unaligned stride")));
        }
        // Both names before locking: bound_buffer_name locks the share group itself (the mutex is not re-entrant).
        let pname = self.bound_buffer_name(GL_PARAMETER_BUFFER);
        let iname = self.bound_buffer_name(GL_DRAW_INDIRECT_BUFFER);
        let t = self.share.lock();
        let b = t.buffers.get(pname).ok_or_else(|| GlError::invalid_operation(format!("{func}: no GL_PARAMETER_BUFFER bound")))?;
        if offset + 4 > b.size {
            return Err(GlError::invalid_operation(format!("{func}: drawcount offset exceeds the parameter buffer")));
        }
        let ib = t.buffers.get(iname).ok_or_else(|| GlError::invalid_operation(format!("{func}: no GL_DRAW_INDIRECT_BUFFER bound")))?;
        if max > 0 && indirect + (i64::from(max) as u64 - 1) * stride as u64 + cmd_size > ib.size {
            return Err(GlError::invalid_operation(format!("{func}: maxdrawcount commands exceed the indirect buffer")));
        }
        if !b.shadow_valid {
            return Ok(if max > 0 { None } else { Some(0) });
        }
        let v = words(&b.shadow, offset as usize, 1).map_or(0, |w| w[0]);
        Ok(Some((v.min(max as u32)) as i32))
    }
}

#[cfg(test)]
mod indirect_count_tests {
    use super::IndirectSrc;
    use crate::context::test_context;
    use crate::enums::*;

    #[test]
    fn multi_draw_indirect_needs_a_positive_drawcount_and_valid_enums() {
        let (mut c, _) = test_context();
        let code = |r: crate::GlResult<()>| r.unwrap_err().code;
        assert_eq!(code(c.multi_draw_arrays_indirect(GL_TRIANGLES, IndirectSrc::Offset(0), 0, 0)), GL_INVALID_VALUE);
        assert_eq!(code(c.multi_draw_elements_indirect(GL_TRIANGLES, GL_UNSIGNED_INT, IndirectSrc::Offset(0), 0, 0)), GL_INVALID_VALUE);
        // The mode and type are checked whatever the drawcount.
        assert_eq!(code(c.multi_draw_arrays_indirect(0x1234, IndirectSrc::Offset(0), 0, 0)), GL_INVALID_ENUM);
        assert_eq!(code(c.multi_draw_elements_indirect(GL_TRIANGLES, GL_FLOAT, IndirectSrc::Offset(0), 0, 0)), GL_INVALID_ENUM);
    }
}
