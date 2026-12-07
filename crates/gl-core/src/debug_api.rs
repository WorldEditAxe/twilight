//! KHR_debug / EXT_debug_label / EXT_debug_marker / APPLE_object_purgeable (port of `src/gl/debug/*.ts` and
//! `debugMessage` of `src/gl/base/errors.ts`).
//!
//! [`Context::debug_message`] is the TS `debugMessage`: a message is generated only while `GL_DEBUG_OUTPUT` is on and
//! passes the `glDebugMessageControl` filter of the current debug group; it then goes to the callback or, without
//! one, into the message log (`glGetDebugMessageLog`). The callback of a desktop library is a C function the API
//! layer wraps in a [`DebugSink`]; without a sink (wasm: the JS facade owns the callback) the messages queue up for
//! [`Context::take_callback_messages`].

use std::collections::{HashMap, HashSet, VecDeque};

use crate::debug::DebugMessage;
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult, Value, Values};

/// `GL_MAX_DEBUG_MESSAGE_LENGTH`.
pub const MAX_DEBUG_MESSAGE_LENGTH: usize = 1024;
/// `GL_MAX_DEBUG_LOGGED_MESSAGES`.
pub const MAX_DEBUG_LOGGED_MESSAGES: usize = 64;
/// `GL_MAX_DEBUG_GROUP_STACK_DEPTH`.
pub const MAX_DEBUG_GROUP_STACK_DEPTH: usize = 64;
/// `GL_MAX_LABEL_LENGTH`.
pub const MAX_LABEL_LENGTH: usize = 256;
/// Messages queued for the facade while no sink is installed (oldest dropped beyond this).
const MAX_QUEUED_MESSAGES: usize = 1024;
/// Label namespace of sync objects (`glObjectPtrLabel`).
const SYNC_IDENTIFIER: u32 = u32::MAX;
const APPLE_BUFFER_OBJECT: GLenum = 0x85b3;
const APPLE_PURGEABLE: GLenum = 0x8a1d;
const APPLE_VOLATILE: GLenum = 0x8a1a;
const APPLE_RETAINED: GLenum = 0x8a1b;
const APPLE_RELEASED: GLenum = 0x8a19;
const APPLE_UNDEFINED: GLenum = 0x8a1c;

/// A delivery function for debug messages (the desktop API layer wraps the application's C callback in one).
pub type DebugSink = Box<dyn FnMut(&DebugMessage) + Send>;

/// A `glDebugMessageControl` rule.
#[derive(Clone, Debug)]
struct Rule {
    source: GLenum,
    ty: GLenum,
    severity: GLenum,
    ids: Option<HashSet<u32>>,
    enabled: bool,
}

/// A group pushed with `glPushDebugGroup`.
#[derive(Clone, Debug)]
struct Group {
    source: GLenum,
    id: u32,
    message: String,
}

/// The KHR_debug state of a context (the log of GL errors for the host stays in `debug::DebugLog`).
pub(crate) struct DebugApi {
    /// The application's callback and user parameter as raw values (`glGetPointerv`).
    pub callback: usize,
    pub user_param: usize,
    sink: Option<DebugSink>,
    queue: Vec<DebugMessage>,
    groups: Vec<Group>,
    /// Rules per group level, oldest first; the last matching rule decides.
    rules: Vec<Vec<Rule>>,
    log: VecDeque<DebugMessage>,
    labels: HashMap<(u32, u32), String>,
    purgeable: HashSet<(u32, u32)>,
}

impl Default for DebugApi {
    fn default() -> Self {
        DebugApi {
            callback: 0,
            user_param: 0,
            sink: None,
            queue: Vec::new(),
            groups: Vec::new(),
            rules: vec![Vec::new()],
            log: VecDeque::new(),
            labels: HashMap::new(),
            purgeable: HashSet::new(),
        }
    }
}

impl DebugApi {
    /// Whether the filter of the current group lets a message through.
    fn enabled(&self, source: GLenum, ty: GLenum, id: u32, severity: GLenum) -> bool {
        let rules = self.rules.last().map_or(&[][..], |r| r.as_slice());
        for r in rules.iter().rev() {
            if r.source != GL_DONT_CARE && r.source != source {
                continue;
            }
            if r.ty != GL_DONT_CARE && r.ty != ty {
                continue;
            }
            let hit = match &r.ids {
                Some(ids) => ids.contains(&id),
                None => r.severity == GL_DONT_CARE || r.severity == severity,
            };
            if !hit {
                continue;
            }
            return r.enabled;
        }
        // Initially every message is enabled except those of low severity (GL 4.6 section 20.4).
        severity != GL_DEBUG_SEVERITY_LOW
    }

    /// A snapshot of the message log (for `Context::checkpoint`).
    pub(crate) fn log_snapshot(&self) -> VecDeque<DebugMessage> {
        self.log.clone()
    }

    pub(crate) fn restore_log(&mut self, log: VecDeque<DebugMessage>) {
        self.log = log;
    }
}

const SOURCES: [GLenum; 6] = [
    GL_DEBUG_SOURCE_API,
    GL_DEBUG_SOURCE_WINDOW_SYSTEM,
    GL_DEBUG_SOURCE_SHADER_COMPILER,
    GL_DEBUG_SOURCE_THIRD_PARTY,
    GL_DEBUG_SOURCE_APPLICATION,
    GL_DEBUG_SOURCE_OTHER,
];
const TYPES: [GLenum; 9] = [
    GL_DEBUG_TYPE_ERROR,
    GL_DEBUG_TYPE_DEPRECATED_BEHAVIOR,
    GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR,
    GL_DEBUG_TYPE_PORTABILITY,
    GL_DEBUG_TYPE_PERFORMANCE,
    GL_DEBUG_TYPE_OTHER,
    GL_DEBUG_TYPE_MARKER,
    GL_DEBUG_TYPE_PUSH_GROUP,
    GL_DEBUG_TYPE_POP_GROUP,
];
const SEVERITIES: [GLenum; 4] = [GL_DEBUG_SEVERITY_HIGH, GL_DEBUG_SEVERITY_MEDIUM, GL_DEBUG_SEVERITY_LOW, GL_DEBUG_SEVERITY_NOTIFICATION];

/// `glGet*` of the debug log and group state.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let int = |v: usize| Some(Ok(Values::new(&[Value::Int(v as i64)])));
    match pname {
        GL_DEBUG_LOGGED_MESSAGES => int(ctx.dbg.log.len()),
        GL_DEBUG_NEXT_LOGGED_MESSAGE_LENGTH => int(ctx.dbg.log.front().map_or(0, |m| m.text.len() + 1)),
        GL_DEBUG_GROUP_STACK_DEPTH => int(ctx.dbg.groups.len() + 1),
        _ => None,
    }
}

fn err(code: GLenum, message: impl Into<std::borrow::Cow<'static, str>>) -> GlError {
    GlError { code, message: message.into() }
}

fn cut(text: &[u8], length: i32) -> String {
    let t = if length >= 0 { &text[..text.len().min(length as usize)] } else { text };
    String::from_utf8_lossy(t).into_owned()
}

impl Context {
    // -- messages

    /// TS `debugMessage`: delivers or logs a message (see the module docs).
    pub fn debug_message(&mut self, source: GLenum, ty: GLenum, id: u32, severity: GLenum, text: &str) {
        if !self.is_enabled(GL_DEBUG_OUTPUT).unwrap_or(false) || !self.dbg.enabled(source, ty, id, severity) {
            return;
        }
        if self.dbg.callback != 0 {
            let msg = DebugMessage { source, ty, id, severity, text: text.to_owned() };
            if let Some(mut sink) = self.dbg.sink.take() {
                sink(&msg);
                if self.dbg.sink.is_none() {
                    self.dbg.sink = Some(sink);
                }
            } else {
                if self.dbg.queue.len() >= MAX_QUEUED_MESSAGES {
                    self.dbg.queue.remove(0);
                }
                self.dbg.queue.push(msg);
            }
        } else if self.dbg.log.len() < MAX_DEBUG_LOGGED_MESSAGES {
            let mut t = text.to_owned();
            if t.len() >= MAX_DEBUG_MESSAGE_LENGTH {
                let mut n = MAX_DEBUG_MESSAGE_LENGTH - 1;
                while !t.is_char_boundary(n) {
                    n -= 1;
                }
                t.truncate(n);
            }
            self.dbg.log.push_back(DebugMessage { source, ty, id, severity, text: t });
        }
    }

    /// `warn` of the TS context: a portability message of medium severity.
    pub fn debug_warn(&mut self, text: &str) {
        self.debug_message(GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_PORTABILITY, 0, GL_DEBUG_SEVERITY_MEDIUM, text);
    }

    /// `glDebugMessageCallback`: `callback` / `user_param` are the raw values `glGetPointerv` reports; `sink`
    /// delivers (None: queue for the facade, see [`Context::take_callback_messages`]).
    pub fn set_debug_callback(&mut self, callback: usize, user_param: usize, sink: Option<DebugSink>) {
        self.dbg.callback = callback;
        self.dbg.user_param = user_param;
        self.dbg.sink = if callback != 0 { sink } else { None };
        self.dbg.queue.clear();
    }

    /// Messages that wait for a callback the facade owns (oldest first).
    pub fn take_callback_messages(&mut self) -> Vec<DebugMessage> {
        std::mem::take(&mut self.dbg.queue)
    }

    /// `glDebugMessageControl`: `ids` are the `count` message ids (already read by the caller).
    pub fn debug_message_control(&mut self, source: GLenum, ty: GLenum, severity: GLenum, count: i32, ids: &[u32], enabled: bool) -> GlResult<()> {
        const F: &str = "glDebugMessageControl";
        if source != GL_DONT_CARE && !SOURCES.contains(&source) {
            return Err(GlError::invalid_enum(format!("{F}: invalid source")));
        }
        if ty != GL_DONT_CARE && !TYPES.contains(&ty) {
            return Err(GlError::invalid_enum(format!("{F}: invalid type")));
        }
        if severity != GL_DONT_CARE && !SEVERITIES.contains(&severity) {
            return Err(GlError::invalid_enum(format!("{F}: invalid severity")));
        }
        if count < 0 {
            return Err(GlError::invalid_value(format!("{F}: negative count")));
        }
        // Message ids need a specific source and type, and no severity (GL 4.6 section 20.4).
        if count > 0 && (source == GL_DONT_CARE || ty == GL_DONT_CARE || severity != GL_DONT_CARE) {
            return Err(GlError::invalid_operation(format!("{F}: ids need a source and a type, and severity GL_DONT_CARE")));
        }
        let list = if count > 0 {
            let mut s: HashSet<u32> = ids.iter().copied().take(count as usize).collect();
            if ids.len() < count as usize {
                s.insert(0);
            }
            Some(s)
        } else {
            None
        };
        if let Some(r) = self.dbg.rules.last_mut() {
            r.push(Rule { source, ty, severity, ids: list, enabled });
        }
        Ok(())
    }

    /// `glDebugMessageInsert`: `message` is already cut to `length` (or NUL-terminated when `length` < 0).
    pub fn debug_message_insert(&mut self, source: GLenum, ty: GLenum, id: u32, severity: GLenum, length: i32, message: &[u8]) -> GlResult<()> {
        const F: &str = "glDebugMessageInsert";
        if source != GL_DEBUG_SOURCE_APPLICATION && source != GL_DEBUG_SOURCE_THIRD_PARTY {
            return Err(GlError::invalid_enum(format!("{F}: invalid source")));
        }
        if !TYPES.contains(&ty) {
            return Err(GlError::invalid_enum(format!("{F}: invalid type")));
        }
        if !SEVERITIES.contains(&severity) {
            return Err(GlError::invalid_enum(format!("{F}: invalid severity")));
        }
        let text = cut(message, length);
        if (if length >= 0 { length as usize } else { text.len() }) >= MAX_DEBUG_MESSAGE_LENGTH {
            return Err(GlError::invalid_value(format!("{F}: message too long")));
        }
        self.debug_message(source, ty, id, severity, &text);
        Ok(())
    }

    /// `glGetDebugMessageLog`: removes up to `count` messages; with `buf_size` (the caller passes it when it has a
    /// message buffer) it stops at the first whose text, with its terminator, no longer fits.
    pub fn get_debug_message_log(&mut self, count: u32, buf_size: Option<i32>) -> GlResult<Vec<DebugMessage>> {
        if buf_size.is_some_and(|b| b < 0) {
            return Err(GlError::invalid_value("glGetDebugMessageLog: bufSize < 0"));
        }
        let mut out = Vec::new();
        let mut used = 0usize;
        while (out.len() as u64) < u64::from(count) {
            let Some(front) = self.dbg.log.front() else { break };
            let len = front.text.len() + 1;
            if buf_size.is_some_and(|b| used + len > b as usize) {
                break;
            }
            used += len;
            if let Some(m) = self.dbg.log.pop_front() {
                out.push(m);
            }
        }
        Ok(out)
    }

    /// `glPushDebugGroup`: `message` is already cut to `length`.
    pub fn push_debug_group(&mut self, source: GLenum, id: u32, length: i32, message: &[u8]) -> GlResult<()> {
        const F: &str = "glPushDebugGroup";
        if source != GL_DEBUG_SOURCE_APPLICATION && source != GL_DEBUG_SOURCE_THIRD_PARTY {
            return Err(GlError::invalid_enum(format!("{F}: invalid source")));
        }
        let text = cut(message, length);
        if (if length >= 0 { length as usize } else { text.len() }) >= MAX_DEBUG_MESSAGE_LENGTH {
            return Err(GlError::invalid_value(format!("{F}: message too long")));
        }
        if self.dbg.groups.len() + 1 >= MAX_DEBUG_GROUP_STACK_DEPTH {
            return Err(err(GL_STACK_OVERFLOW, format!("{F}: stack overflow")));
        }
        self.dbg.groups.push(Group { source, id, message: text.clone() });
        // The new group starts with a copy of the enclosing group's message filter.
        let copy = self.dbg.rules.last().cloned().unwrap_or_default();
        self.dbg.rules.push(copy);
        self.debug_message(source, GL_DEBUG_TYPE_PUSH_GROUP, id, GL_DEBUG_SEVERITY_NOTIFICATION, &text);
        // (TODO(p5:ext): the TS engine also ends the pass and pushes a WebGPU debug group; the gpu layer has no markers.)
        Ok(())
    }

    /// `glPopDebugGroup`.
    pub fn pop_debug_group(&mut self) -> GlResult<()> {
        let Some(g) = self.dbg.groups.pop() else {
            return Err(err(GL_STACK_UNDERFLOW, "glPopDebugGroup: stack underflow"));
        };
        // The popped group's filter goes first: the message is generated with the enclosing group's filter.
        if self.dbg.rules.len() > 1 {
            self.dbg.rules.pop();
        }
        self.debug_message(g.source, GL_DEBUG_TYPE_POP_GROUP, g.id, GL_DEBUG_SEVERITY_NOTIFICATION, &g.message);
        Ok(())
    }

    // -- labels

    /// TS `labelTarget`: whether `name` is an existing object of the KHR_debug namespace `identifier`.
    fn label_target(&mut self, f: &str, identifier: GLenum, name: u32, missing: GLenum) -> GlResult<()> {
        let exists = match identifier {
            GL_SHADER => self.is_shader(name),
            GL_PROGRAM => self.is_program(name),
            // EXT_debug_label (`missing` is GL_INVALID_OPERATION): a generated name that was never bound is an object too.
            GL_BUFFER => self.is_buffer(name) || (missing == GL_INVALID_OPERATION && self.share.lock().buffers.is_name(name)),
            GL_TEXTURE => self.is_texture(name),
            GL_SAMPLER => self.is_sampler(name),
            GL_RENDERBUFFER => self.is_renderbuffer(name),
            GL_FRAMEBUFFER => self.is_framebuffer(name),
            GL_VERTEX_ARRAY => self.is_vertex_array(name),
            GL_PROGRAM_PIPELINE => self.is_program_pipeline(name),
            GL_QUERY => self.is_query(name),
            GL_TRANSFORM_FEEDBACK => self.is_transform_feedback(name),
            0x82e7 /* GL_DISPLAY_LIST */ if self.is_compat() => {
                if !self.is_list(name).unwrap_or(false) {
                    return Err(GlError::invalid_value(format!("{f}: no such display list")));
                }
                true
            }
            _ => return Err(GlError::invalid_enum(format!("{f}: invalid identifier"))),
        };
        if !exists || name == 0 {
            let what = match identifier {
                GL_SHADER => "shader",
                GL_PROGRAM => "program",
                _ => "object",
            };
            return Err(err(missing, format!("{f}: no such {what}")));
        }
        Ok(())
    }

    /// EXT_debug_label object types (the KHR_debug identifiers are accepted too).
    fn ext_label_type(ty: GLenum) -> GLenum {
        match ty {
            0x9151 => GL_BUFFER,
            0x8b48 => GL_SHADER,
            0x8b40 => GL_PROGRAM,
            0x9154 => GL_VERTEX_ARRAY,
            0x9153 => GL_QUERY,
            0x8a4f => GL_PROGRAM_PIPELINE,
            t => t,
        }
    }

    /// TS `setLabel`.
    fn set_label(&mut self, f: &str, key: (u32, u32), length: i32, label: Option<&[u8]>) -> GlResult<()> {
        let Some(label) = label else {
            self.dbg.labels.remove(&key);
            return Ok(());
        };
        let text = cut(label, length);
        if (if length >= 0 { length as usize } else { text.len() }) >= MAX_LABEL_LENGTH {
            return Err(GlError::invalid_value(format!("{f}: label too long")));
        }
        self.dbg.labels.insert(key, text);
        Ok(())
    }

    /// `glObjectLabel`.
    pub fn object_label(&mut self, identifier: GLenum, name: u32, length: i32, label: Option<&[u8]>) -> GlResult<()> {
        const F: &str = "glObjectLabel";
        self.label_target(F, identifier, name, GL_INVALID_VALUE)?;
        self.set_label(F, (identifier, name), length, label)
    }

    /// `glGetObjectLabel`.
    pub fn get_object_label(&mut self, identifier: GLenum, name: u32, buf_size: i32) -> GlResult<String> {
        const F: &str = "glGetObjectLabel";
        self.label_target(F, identifier, name, GL_INVALID_VALUE)?;
        if buf_size < 0 {
            return Err(GlError::invalid_value(format!("{F}: negative bufSize")));
        }
        Ok(self.dbg.labels.get(&(identifier, name)).cloned().unwrap_or_default())
    }

    /// `glLabelObjectEXT`: a missing object is `GL_INVALID_OPERATION`.
    pub fn label_object_ext(&mut self, ty: GLenum, object: u32, length: i32, label: Option<&[u8]>) -> GlResult<()> {
        const F: &str = "glLabelObjectEXT";
        let id = Self::ext_label_type(ty);
        if id == 0x82e7 {
            return Err(GlError::invalid_enum(format!("{F}: invalid identifier")));
        }
        self.label_target(F, id, object, GL_INVALID_OPERATION)?;
        if length < 0 && label.is_some() {
            return Err(GlError::invalid_value(format!("{F}: negative length")));
        }
        self.set_label(F, (id, object), if length == 0 { -1 } else { length }, label)
    }

    /// `glGetObjectLabelEXT`.
    pub fn get_object_label_ext(&mut self, ty: GLenum, object: u32, buf_size: i32) -> GlResult<String> {
        const F: &str = "glGetObjectLabelEXT";
        let id = Self::ext_label_type(ty);
        if id == 0x82e7 {
            return Err(GlError::invalid_enum(format!("{F}: invalid identifier")));
        }
        self.label_target(F, id, object, GL_INVALID_OPERATION)?;
        if buf_size < 0 {
            return Err(GlError::invalid_value(format!("{F}: negative bufSize")));
        }
        Ok(self.dbg.labels.get(&(id, object)).cloned().unwrap_or_default())
    }

    /// `glObjectPtrLabel` (sync objects; `sync` is the object's name).
    pub fn object_ptr_label(&mut self, sync: u32, length: i32, label: Option<&[u8]>) -> GlResult<()> {
        const F: &str = "glObjectPtrLabel";
        if !self.is_sync(sync) {
            return Err(GlError::invalid_value(format!("{F}: not a sync object")));
        }
        self.set_label(F, (SYNC_IDENTIFIER, sync), length, label)
    }

    /// `glGetObjectPtrLabel`.
    pub fn get_object_ptr_label(&mut self, sync: u32, buf_size: i32) -> GlResult<String> {
        const F: &str = "glGetObjectPtrLabel";
        if !self.is_sync(sync) {
            return Err(GlError::invalid_value(format!("{F}: not a sync object")));
        }
        if buf_size < 0 {
            return Err(GlError::invalid_value(format!("{F}: negative bufSize")));
        }
        Ok(self.dbg.labels.get(&(SYNC_IDENTIFIER, sync)).cloned().unwrap_or_default())
    }

    // -- APPLE_object_purgeable

    fn purgeable_object(&mut self, f: &str, ty: GLenum, name: u32) -> GlResult<(u32, u32)> {
        let (id, exists) = match ty {
            APPLE_BUFFER_OBJECT => (GL_BUFFER, self.is_buffer(name)),
            GL_TEXTURE => (GL_TEXTURE, self.is_texture(name)),
            GL_RENDERBUFFER => (GL_RENDERBUFFER, self.is_renderbuffer(name)),
            _ => return Err(GlError::invalid_enum(format!("{f}: invalid object type"))),
        };
        if name == 0 || !exists {
            return Err(GlError::invalid_value(format!("{f}: no such object")));
        }
        Ok((id, name))
    }

    /// `glObjectPurgeableAPPLE`.
    pub fn object_purgeable_apple(&mut self, ty: GLenum, name: u32, option: GLenum) -> GlResult<GLenum> {
        const F: &str = "glObjectPurgeableAPPLE";
        let key = self.purgeable_object(F, ty, name)?;
        if option != APPLE_RELEASED && option != APPLE_VOLATILE {
            return Err(GlError::invalid_enum(format!("{F}: invalid option")));
        }
        if !self.dbg.purgeable.insert(key) {
            return Err(GlError::invalid_operation(format!("{F}: the object is already purgeable")));
        }
        Ok(APPLE_VOLATILE)
    }

    /// `glObjectUnpurgeableAPPLE`.
    pub fn object_unpurgeable_apple(&mut self, ty: GLenum, name: u32, option: GLenum) -> GlResult<GLenum> {
        const F: &str = "glObjectUnpurgeableAPPLE";
        let key = self.purgeable_object(F, ty, name)?;
        if option != APPLE_RETAINED && option != APPLE_UNDEFINED {
            return Err(GlError::invalid_enum(format!("{F}: invalid option")));
        }
        if !self.dbg.purgeable.remove(&key) {
            return Err(GlError::invalid_operation(format!("{F}: the object is not purgeable")));
        }
        Ok(option)
    }

    /// `glGetObjectParameterivAPPLE`.
    pub fn get_object_parameter_apple(&mut self, ty: GLenum, name: u32, pname: GLenum) -> GlResult<i32> {
        const F: &str = "glGetObjectParameterivAPPLE";
        let key = self.purgeable_object(F, ty, name)?;
        if pname != APPLE_PURGEABLE {
            return Err(GlError::invalid_enum(format!("{F}: invalid pname")));
        }
        Ok(i32::from(self.dbg.purgeable.contains(&key)))
    }

    // -- robustness

    /// `glGetGraphicsResetStatus`: `GL_UNKNOWN_CONTEXT_RESET` once the device is lost.
    pub fn graphics_reset_status(&self) -> GLenum {
        if self.adapter.device_lost().is_some() {
            GL_UNKNOWN_CONTEXT_RESET
        } else {
            GL_NO_ERROR
        }
    }

    /// The raw `glGetPointerv` value of the debug callback pnames (`None`: not one).
    pub(crate) fn debug_pointer(&self, pname: GLenum) -> Option<usize> {
        match pname {
            GL_DEBUG_CALLBACK_FUNCTION => Some(self.dbg.callback),
            GL_DEBUG_CALLBACK_USER_PARAM => Some(self.dbg.user_param),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::test_context_with;

    #[test]
    fn log_filter_and_groups() {
        let (mut c, _) = test_context_with(|a| a.debug = true);
        c.debug_message_insert(GL_DEBUG_SOURCE_APPLICATION, GL_DEBUG_TYPE_OTHER, 7, GL_DEBUG_SEVERITY_HIGH, -1, b"hi").unwrap();
        c.debug_message_insert(GL_DEBUG_SOURCE_APPLICATION, GL_DEBUG_TYPE_OTHER, 8, GL_DEBUG_SEVERITY_LOW, -1, b"low").unwrap();
        assert_eq!(c.get(GL_DEBUG_LOGGED_MESSAGES).unwrap().len(), 1);
        c.push_debug_group(GL_DEBUG_SOURCE_APPLICATION, 1, -1, b"g").unwrap();
        c.debug_message_control(GL_DONT_CARE, GL_DONT_CARE, GL_DONT_CARE, 0, &[], false).unwrap();
        c.debug_message_insert(GL_DEBUG_SOURCE_APPLICATION, GL_DEBUG_TYPE_OTHER, 9, GL_DEBUG_SEVERITY_HIGH, -1, b"off").unwrap();
        c.pop_debug_group().unwrap();
        let m = c.get_debug_message_log(10, Some(1000)).unwrap();
        assert_eq!(m.iter().map(|m| m.text.as_str()).collect::<Vec<_>>(), ["hi", "g", "g"]);
        assert_eq!(c.pop_debug_group().unwrap_err().code, GL_STACK_UNDERFLOW);
    }

    #[test]
    fn labels() {
        let (mut c, _) = test_context_with(|_| {});
        let b = c.create_buffers(1).unwrap()[0];
        c.object_label(GL_BUFFER, b, -1, Some(b"buf")).unwrap();
        assert_eq!(c.get_object_label(GL_BUFFER, b, 10).unwrap(), "buf");
        assert_eq!(c.object_label(GL_BUFFER, 999, -1, Some(b"x")).unwrap_err().code, GL_INVALID_VALUE);
    }
}
