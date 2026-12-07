//! Display lists: glGenLists, glNewList / glEndList, glCallList(s), glListBase, glDeleteLists, glIsList (port of
//! `src/gl/compat/display-lists.ts`; the list name decoding is `decodeListNames` of `src/gl/legacy-prims.ts`).
//!
//! The commands of a list are recorded by the gl-api dispatcher (see `dispatch.rs`) and replayed here.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::Arc;

use super::dispatch::{ListCompile, ListItem};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `MAX_LIST_NESTING` (legacy-vertex-types.ts): deeper glCallList calls are ignored.
pub const MAX_LIST_NESTING: u32 = 64;

/// The ranges `glGenLists` serves (the TS loops over a JS number range; this keeps hostile ranges from
/// allocating without bound).
const MAX_GEN_RANGE: u32 = 1 << 24;

/// The display lists of a share group: name -> commands. Generated lists are empty.
#[derive(Default)]
pub struct Lists {
    pub(crate) map: BTreeMap<u32, Arc<Vec<ListItem>>>,
    /// The priorities set by glListParameter (GL_SGIX_list_priority); a list without one has the default.
    pub(crate) priority: BTreeMap<u32, f32>,
}

impl std::fmt::Debug for Lists {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lists").field("count", &self.map.len()).finish()
    }
}

/// Bytes per name of a glCallLists type (`bytesPer` of `decodeListNames`), 0 for an invalid type.
pub fn list_name_size(type_: GLenum) -> usize {
    match type_ {
        GL_BYTE | GL_UNSIGNED_BYTE => 1,
        GL_SHORT | GL_UNSIGNED_SHORT | GL_2_BYTES => 2,
        GL_3_BYTES => 3,
        GL_INT | GL_UNSIGNED_INT | GL_FLOAT | GL_4_BYTES => 4,
        _ => 0,
    }
}

/// `decodeListNames`: the names of `bytes` (little endian, as many as fit, at most `n`).
fn decode_names(n: usize, type_: GLenum, bytes: &[u8], size: usize) -> Vec<f64> {
    let count = n.min(bytes.len() / size);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let b = &bytes[i * size..(i + 1) * size];
        out.push(match type_ {
            GL_BYTE => f64::from(b[0] as i8),
            GL_UNSIGNED_BYTE => f64::from(b[0]),
            GL_SHORT => f64::from(i16::from_le_bytes([b[0], b[1]])),
            GL_UNSIGNED_SHORT => f64::from(u16::from_le_bytes([b[0], b[1]])),
            GL_INT => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            GL_UNSIGNED_INT => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            GL_FLOAT => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])).trunc(),
            GL_2_BYTES => f64::from(b[0]) * 256.0 + f64::from(b[1]),
            GL_3_BYTES => f64::from(b[0]) * 65536.0 + f64::from(b[1]) * 256.0 + f64::from(b[2]),
            _ => f64::from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])),
        });
    }
    out
}

impl Context {
    /// `glGenLists`.
    pub fn gen_lists(&mut self, range: i32) -> GlResult<u32> {
        self.compat_only("glGenLists")?;
        if range < 0 {
            return Err(GlError::invalid_value("glGenLists: negative range"));
        }
        if range == 0 {
            return Ok(0);
        }
        let range = range as u32;
        let mut tables = self.share.lock();
        let map = &mut tables.display_lists.map;
        let mut base: u64 = 1;
        loop {
            match map.range(base as u32..).next() {
                Some((&k, _)) if u64::from(k) < base + u64::from(range) => base = u64::from(k) + 1,
                _ => break,
            }
            if base > u64::from(u32::MAX) {
                break;
            }
        }
        if range > MAX_GEN_RANGE || base + u64::from(range) - 1 > u64::from(u32::MAX) {
            return Err(GlError::out_of_memory("glGenLists: out of display list names"));
        }
        let empty: Arc<Vec<ListItem>> = Arc::new(Vec::new());
        for i in 0..u64::from(range) {
            map.insert((base + i) as u32, empty.clone());
        }
        Ok(base as u32)
    }

    /// `glNewList`.
    pub fn new_list(&mut self, list: u32, mode: GLenum) -> GlResult<()> {
        self.compat_only("glNewList")?;
        if list == 0 {
            return Err(GlError::invalid_value("glNewList: list 0"));
        }
        if mode != GL_COMPILE && mode != GL_COMPILE_AND_EXECUTE {
            return Err(GlError::invalid_enum("glNewList: invalid mode"));
        }
        if self.compat.gate.compile.is_some() {
            return Err(GlError::invalid_operation("glNewList: a display list is already being defined"));
        }
        self.compat.gate.compile = Some(ListCompile { list, mode, items: Vec::new() });
        Ok(())
    }

    /// `glEndList`.
    pub fn end_list(&mut self) -> GlResult<()> {
        self.compat_only("glEndList")?;
        let Some(c) = self.compat.gate.compile.take() else {
            return Err(GlError::invalid_operation("glEndList: no display list is being defined"));
        };
        self.share.lock().display_lists.map.insert(c.list, Arc::new(c.items));
        Ok(())
    }

    /// `glCallList`. Commands not allowed between glBegin and glEnd raise GL_INVALID_OPERATION and are skipped.
    pub fn call_list(&mut self, list: u32) -> GlResult<()> {
        self.compat_only("glCallList")?;
        self.exec_list(list);
        Ok(())
    }

    fn exec_list(&mut self, list: u32) {
        if self.compat.gate.nesting >= MAX_LIST_NESTING {
            return;
        }
        let items = self.share.lock().display_lists.map.get(&list).cloned();
        let Some(items) = items else { return };
        self.compat.gate.nesting += 1;
        let r = catch_unwind(AssertUnwindSafe(|| {
            for item in items.iter() {
                if self.compat.gate.in_begin_end && !item.in_begin_end {
                    self.error(GlError::invalid_operation(format!("{}: not allowed between glBegin and glEnd (display list {list})", item.name)));
                    continue;
                }
                (item.run)(self);
            }
        }));
        self.compat.gate.nesting -= 1;
        if let Err(p) = r {
            resume_unwind(p);
        }
    }

    /// `glCallLists`: `bytes` is the client array (`None`: a null pointer, no names), already limited to what
    /// the caller can read.
    pub fn call_lists(&mut self, n: i32, type_: GLenum, bytes: Option<&[u8]>) -> GlResult<()> {
        self.compat_only("glCallLists")?;
        if n < 0 {
            return Err(GlError::invalid_value("glCallLists: negative n"));
        }
        let size = list_name_size(type_);
        if size == 0 {
            return Err(GlError::invalid_enum("glCallLists: invalid type"));
        }
        let Some(bytes) = bytes else { return Ok(()) };
        let base = f64::from(self.compat.gate.base);
        for name in decode_names(n as usize, type_, bytes, size) {
            // `(base + name) >>> 0`
            let v = base + name;
            let id = if v.is_finite() { v.rem_euclid(4294967296.0) as u32 } else { 0 };
            self.exec_list(id);
        }
        Ok(())
    }

    /// `glListBase`.
    pub fn list_base(&mut self, base: u32) -> GlResult<()> {
        self.compat_only("glListBase")?;
        self.compat.gate.base = base;
        Ok(())
    }

    /// `glDeleteLists`.
    pub fn delete_lists(&mut self, list: u32, range: i32) -> GlResult<()> {
        self.compat_only("glDeleteLists")?;
        if range < 0 {
            return Err(GlError::invalid_value("glDeleteLists: negative range"));
        }
        let end = u64::from(list) + range as u64;
        let mut tables = self.share.lock();
        let lists = &mut tables.display_lists;
        let doomed: Vec<u32> = lists.map.range(list..).take_while(|(&k, _)| u64::from(k) < end).map(|(&k, _)| k).collect();
        for k in doomed {
            lists.map.remove(&k);
            lists.priority.remove(&k);
        }
        Ok(())
    }

    /// `glIsList`.
    pub fn is_list(&mut self, list: u32) -> GlResult<bool> {
        self.compat_only("glIsList")?;
        Ok(self.share.lock().display_lists.map.contains_key(&list))
    }
}

/// Bytes of client memory of one texel (`glClearTexImage` data: the pixel store does not apply); 0 for an
/// invalid `(format, type)`. Used to size the data of a command compiled into a list.
pub fn texel_client_size(format: GLenum, type_: GLenum) -> usize {
    let store = crate::state::PixelStore::default();
    crate::formats::client_image_size(1, 1, 1, format, type_, &store).map_or(0, |n| usize::try_from(n).unwrap_or(0))
}

/// `glGet*` of the display list state (`GL_LIST_INDEX`, `GL_LIST_MODE`, `GL_LIST_BASE`, `GL_MAX_LIST_NESTING`).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let v = match pname {
        GL_LIST_BASE => Value::Int(i64::from(ctx.compat.gate.base)),
        GL_LIST_INDEX => Value::Int(i64::from(ctx.compat.gate.compile.as_ref().map_or(0, |c| c.list))),
        GL_LIST_MODE => Value::Enum(ctx.compat.gate.compile.as_ref().map_or(0, |c| c.mode)),
        GL_MAX_LIST_NESTING => Value::Int(i64::from(MAX_LIST_NESTING)),
        _ => return None,
    };
    Some(Ok(Values::new(&[v])))
}
