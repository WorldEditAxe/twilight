//! SGI state of the compatibility profile: the display list priorities of `GL_SGIX_list_priority`, the asynchronous
//! markers of `GL_SGIX_async` and the instruments of `GL_SGIX_instruments`.
//!
//! The engine executes commands in order, so an asynchronous command is complete as soon as it is issued. The engine
//! has no hardware instruments: the spec allows an implementation with none, and then no measurement is ever written.

use std::collections::BTreeSet;
use std::collections::VecDeque;

use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::{GLenum, GLfloat, GLint, GLsizei, GLuint};
use crate::{Context, GlError, GlResult};

/// The priority of a display list until glListParameter sets it (`GL_SGIX_list_priority`).
const DEFAULT_LIST_PRIORITY: f32 = 1.0;

/// The instrument state of `GL_SGIX_instruments`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Instruments {
    /// No glInstrumentsBufferSGIX yet.
    #[default]
    Unset,
    /// A buffer is set and the instruments are not running.
    Idle,
    /// glStartInstrumentsSGIX was called and glStopInstrumentsSGIX was not.
    Started,
}

/// The state of this module, per context.
#[derive(Debug, Default)]
pub(crate) struct LegacySgi {
    /// `ASYNC_MARKER_SGIX`: the marker of the last glAsyncMarkerSGIX.
    async_marker: GLuint,
    /// The markers reserved by glGenAsyncMarkersSGIX.
    async_reserved: BTreeSet<GLuint>,
    /// The markers issued and not yet reported complete, oldest first.
    async_pending: VecDeque<GLuint>,
    instruments: Instruments,
    /// `INSTRUMENT_BUFFER_POINTER_SGIX`: the buffer of glInstrumentsBufferSGIX (its address, 0 for none).
    instrument_buffer: usize,
}

impl LegacySgi {
    /// The address of the instrument buffer (`glGetPointerv` of `INSTRUMENT_BUFFER_POINTER_SGIX`).
    pub(crate) fn instrument_buffer(&self) -> usize {
        self.instrument_buffer
    }
}

/// `glGet*` of the markers and instruments; `None`: not one of them.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    match pname {
        GL_ASYNC_MARKER_SGIX => Some(Ok(Values::new(&[Value::Int(ctx.legacy_sgi.async_marker.into())]))),
        // No measurement is ever written (no instruments).
        GL_INSTRUMENT_MEASUREMENTS_SGIX => Some(Ok(Values::new(&[Value::Int(0)]))),
        _ => None,
    }
}

/// The list and pname check of the glListParameter and glGetListParameter commands.
fn check_list_parameter(cmd: &str, list: GLuint, pname: GLenum) -> GlResult<()> {
    if list == 0 {
        return Err(GlError::invalid_value(format!("{cmd}: list 0")));
    }
    if pname != GL_LIST_PRIORITY_SGIX {
        return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
    }
    Ok(())
}

impl Context {
    /// `glListParameterfSGIX`: sets the priority (clamped to [0, 1]) of a display list. A list that does not exist
    /// is not an error and the priority is not kept.
    pub fn set_list_priority(&mut self, cmd: &str, list: GLuint, pname: GLenum, param: GLfloat) -> GlResult<()> {
        self.compat_only(cmd)?;
        check_list_parameter(cmd, list, pname)?;
        let priority = if param.is_nan() { 0.0 } else { param.clamp(0.0, 1.0) };
        let mut tables = self.share.lock();
        let lists = &mut tables.display_lists;
        if lists.map.contains_key(&list) {
            lists.priority.insert(list, priority);
        }
        Ok(())
    }

    /// `glGetListParameterfvSGIX` / `glGetListParameterivSGIX`: the priority of a display list.
    pub fn list_priority(&mut self, cmd: &str, list: GLuint, pname: GLenum) -> GlResult<f32> {
        self.compat_only(cmd)?;
        check_list_parameter(cmd, list, pname)?;
        Ok(self.share.lock().display_lists.priority.get(&list).copied().unwrap_or(DEFAULT_LIST_PRIORITY))
    }

    /// `glAsyncMarkerSGIX`: issues a marker, which is complete at once.
    pub fn async_marker(&mut self, marker: GLuint) -> GlResult<()> {
        self.compat_only("glAsyncMarkerSGIX")?;
        self.legacy_sgi.async_marker = marker;
        self.legacy_sgi.async_pending.push_back(marker);
        Ok(())
    }

    /// `glFinishAsyncSGIX` / `glPollAsyncSGIX`: the oldest completed marker. Every issued marker is complete, so
    /// neither command blocks.
    pub fn take_async_marker(&mut self, cmd: &str) -> GlResult<Option<GLuint>> {
        self.compat_only(cmd)?;
        Ok(self.legacy_sgi.async_pending.pop_front())
    }

    /// `glGenAsyncMarkersSGIX`: reserves `range` consecutive markers that are neither reserved nor in use, and
    /// returns the first of them, or 0 when there is no such run (marker 0 is never reserved).
    pub fn gen_async_markers(&mut self, range: GLsizei) -> GlResult<GLuint> {
        self.compat_only("glGenAsyncMarkersSGIX")?;
        if range <= 0 {
            return Ok(0);
        }
        let range = u64::from(range.unsigned_abs());
        let sgi = &mut self.legacy_sgi;
        let occupied: BTreeSet<GLuint> = sgi.async_reserved.iter().chain(sgi.async_pending.iter()).copied().collect();
        let mut start: u64 = 1;
        for &m in &occupied {
            let m = u64::from(m);
            if m < start {
                continue;
            }
            if m >= start + range {
                break;
            }
            start = m + 1;
        }
        if start + range - 1 > u64::from(u32::MAX) {
            return Ok(0);
        }
        sgi.async_reserved.extend((start..start + range).map(|m| m as GLuint));
        Ok(start as GLuint)
    }

    /// `glDeleteAsyncMarkersSGIX`: releases the reservation of `range` markers from `marker`. A marker in use stays
    /// in use until it is reported complete.
    pub fn delete_async_markers(&mut self, marker: GLuint, range: GLsizei) -> GlResult<()> {
        self.compat_only("glDeleteAsyncMarkersSGIX")?;
        if range <= 0 {
            return Ok(());
        }
        let end = u64::from(marker) + u64::from(range.unsigned_abs());
        self.legacy_sgi.async_reserved.retain(|&m| !(u64::from(marker)..end).contains(&u64::from(m)));
        Ok(())
    }

    /// `glIsAsyncMarkerSGIX`: whether a marker is reserved or in use.
    pub fn is_async_marker(&mut self, marker: GLuint) -> GlResult<bool> {
        self.compat_only("glIsAsyncMarkerSGIX")?;
        let sgi = &self.legacy_sgi;
        Ok(sgi.async_reserved.contains(&marker) || sgi.async_pending.contains(&marker))
    }

    /// `glInstrumentsBufferSGIX`: sets the buffer of the measurements and stops the instruments.
    pub fn instruments_buffer(&mut self, size: GLsizei, buffer: usize) -> GlResult<()> {
        self.compat_only("glInstrumentsBufferSGIX")?;
        if size < 0 {
            return Err(GlError::invalid_value("glInstrumentsBufferSGIX: negative size"));
        }
        self.legacy_sgi.instruments = Instruments::Idle;
        self.legacy_sgi.instrument_buffer = buffer;
        Ok(())
    }

    /// `glStartInstrumentsSGIX`.
    pub fn start_instruments(&mut self) -> GlResult<()> {
        self.compat_only("glStartInstrumentsSGIX")?;
        match self.legacy_sgi.instruments {
            Instruments::Unset => Err(GlError::invalid_operation("glStartInstrumentsSGIX: no instruments buffer")),
            Instruments::Started => Err(GlError::invalid_operation("glStartInstrumentsSGIX: already started")),
            Instruments::Idle => {
                self.legacy_sgi.instruments = Instruments::Started;
                Ok(())
            }
        }
    }

    /// `glStopInstrumentsSGIX`.
    pub fn stop_instruments(&mut self) -> GlResult<()> {
        self.compat_only("glStopInstrumentsSGIX")?;
        if self.legacy_sgi.instruments != Instruments::Started {
            return Err(GlError::invalid_operation("glStopInstrumentsSGIX: not started"));
        }
        self.legacy_sgi.instruments = Instruments::Idle;
        Ok(())
    }

    /// `glReadInstrumentsSGIX`: needs a buffer and stopped instruments. Writes nothing (no instruments).
    pub fn read_instruments(&mut self) -> GlResult<()> {
        self.compat_only("glReadInstrumentsSGIX")?;
        match self.legacy_sgi.instruments {
            Instruments::Unset => Err(GlError::invalid_operation("glReadInstrumentsSGIX: no instruments buffer")),
            Instruments::Started => Err(GlError::invalid_operation("glReadInstrumentsSGIX: instruments are running")),
            Instruments::Idle => Ok(()),
        }
    }

    /// `glPollInstrumentsSGIX` and `glGetInstrumentsSGIX`: no measurement is ever complete, so the result is 0.
    pub fn poll_instruments(&mut self, cmd: &str) -> GlResult<GLint> {
        self.compat_only(cmd)?;
        Ok(0)
    }
}
