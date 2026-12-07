//! The scenario harness: a GL context over a recording adapter, and helpers to write GL scenarios compactly.

use std::ffi::c_void;
use std::sync::Arc;

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::*;
use gl_core::{Context, ContextAttribs, Profile, Value};
use gpu_dawn::DawnAdapter;

use super::rec::Rec;

/// Which context a scenario runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Api {
    /// Core profile 4.6.
    Core,
    /// Compatibility profile 4.6.
    Compat,
    /// ES 3.2.
    Es,
}

pub struct Scenario {
    pub name: String,
    pub api: Api,
    /// Substrings of which each must appear in the WGSL of some module the scenario created (proof that the
    /// emulation was reached).
    pub markers: &'static [&'static str],
    pub run: Box<dyn Fn(&mut Sc)>,
}

/// A scenario from a closure.
pub fn scn(name: impl Into<String>, api: Api, markers: &'static [&'static str], f: impl Fn(&mut Sc) + 'static) -> Scenario {
    Scenario { name: name.into(), api, markers, run: Box::new(f) }
}

/// A scenario in progress.
pub struct Sc {
    pub c: Context,
    pub rec: Arc<Rec>,
    /// GL errors, failed compiles / links and other scenario-side problems.
    pub problems: Vec<String>,
    pub step_name: String,
    /// Set by a scenario that cannot run on this device: the reason (not a failure).
    pub skipped: Option<String>,
}

impl Sc {
    pub fn new(dawn: &Arc<DawnAdapter>, api: Api) -> Sc {
        let rec = Rec::new(dawn.clone());
        let attribs = match api {
            Api::Core => ContextAttribs { profile: Profile::Core, major: 4, minor: 6, width: 64, height: 64, debug: true, ..ContextAttribs::default() },
            Api::Compat => ContextAttribs { profile: Profile::Compatibility, major: 4, minor: 6, width: 64, height: 64, debug: true, ..ContextAttribs::default() },
            Api::Es => ContextAttribs { profile: Profile::Es, major: 3, minor: 2, width: 64, height: 64, debug: true, ..ContextAttribs::default() },
        };
        let c = Context::new(rec.clone(), &attribs, None);
        Sc { c, rec, problems: Vec::new(), step_name: String::new(), skipped: None }
    }

    /// Names the next group of calls: the errors Dawn reports meanwhile are attributed to it.
    pub fn step(&mut self, name: &str) {
        self.check_gl();
        self.c.submit();
        self.rec.settle("step end");
        self.step_name = name.to_string();
        self.rec.set_step(name);
    }

    /// Drains `glGetError` and the debug log; every error is a problem of the scenario.
    pub fn check_gl(&mut self) {
        let mut errs = Vec::new();
        loop {
            let e = self.c.get_error();
            if e == GL_NO_ERROR || errs.len() > 8 {
                break;
            }
            errs.push(e);
        }
        let msgs = self.c.take_debug_messages();
        if !errs.is_empty() {
            let texts: Vec<String> = msgs.iter().map(|m| m.text.clone()).collect();
            self.problems.push(format!("[{}] GL error(s) {:?}: {}", self.step_name, errs.iter().map(|e| format!("0x{e:04x}")).collect::<Vec<_>>(), texts.join(" | ")));
        }
    }

    pub fn skip(&mut self, why: &str) {
        self.skipped = Some(why.to_string());
    }

    pub fn finish(&mut self) {
        self.check_gl();
        let _ = self.c.finish();
        self.rec.settle("finish");
        self.check_gl();
    }

    pub fn problem(&mut self, what: impl Into<String>) {
        let w = what.into();
        self.problems.push(format!("[{}] {w}", self.step_name));
    }

    /// Compiles and links a program; problems are recorded (and 0 returned) when it does not link.
    pub fn program(&mut self, stages: &[(GLenum, &str)]) -> u32 {
        let c = &mut self.c;
        let mut shaders = Vec::new();
        let mut bad: Option<String> = None;
        for (ty, src) in stages {
            let s = c.create_shader(*ty).unwrap();
            c.shader_source(s, 1, &[src.to_string()]).unwrap();
            let _ = c.compile_shader(s);
            if c.get_shader_iv(s, GL_COMPILE_STATUS).unwrap_or(0) != 1 {
                bad = Some(format!("shader 0x{ty:x} does not compile: {}", c.get_shader_info_log(s).unwrap_or_default()));
            }
            shaders.push(s);
        }
        let p = c.create_program();
        for s in &shaders {
            c.attach_shader(p, *s).unwrap();
        }
        if bad.is_none() {
            let _ = c.link_program(p);
            let ok = c.get_program_iv(p, GL_LINK_STATUS).map(|v| v.as_slice().first().cloned() == Some(Value::Int(1))).unwrap_or(false);
            if !ok {
                bad = Some(format!("program does not link: {}", c.get_program_info_log(p).unwrap_or_default()));
            }
        }
        if let Some(b) = bad {
            self.problem(b);
            return 0;
        }
        p
    }

    /// A program with transform feedback varyings (set before the link).
    pub fn xfb_program(&mut self, stages: &[(GLenum, &str)], varyings: &[&str], mode: GLenum) -> u32 {
        let c = &mut self.c;
        let mut shaders = Vec::new();
        let mut bad: Option<String> = None;
        for (ty, src) in stages {
            let s = c.create_shader(*ty).unwrap();
            c.shader_source(s, 1, &[src.to_string()]).unwrap();
            let _ = c.compile_shader(s);
            if c.get_shader_iv(s, GL_COMPILE_STATUS).unwrap_or(0) != 1 {
                bad = Some(format!("shader 0x{ty:x} does not compile: {}", c.get_shader_info_log(s).unwrap_or_default()));
            }
            shaders.push(s);
        }
        let p = c.create_program();
        for s in &shaders {
            c.attach_shader(p, *s).unwrap();
        }
        let names: Vec<String> = varyings.iter().map(|s| s.to_string()).collect();
        let _ = c.transform_feedback_varyings(p, names.len() as i32, &names, mode);
        if bad.is_none() {
            let _ = c.link_program(p);
            let ok = c.get_program_iv(p, GL_LINK_STATUS).map(|v| v.as_slice().first().cloned() == Some(Value::Int(1))).unwrap_or(false);
            if !ok {
                bad = Some(format!("program does not link: {}", c.get_program_info_log(p).unwrap_or_default()));
            }
        }
        if let Some(b) = bad {
            self.problem(b);
            return 0;
        }
        p
    }

    /// A buffer bound to `target` with `data`.
    pub fn buffer(&mut self, target: GLenum, data: &[u8]) -> u32 {
        let mut b = 0;
        // SAFETY: `b` is a valid out pointer for one name; `data` is valid for its length.
        unsafe {
            glGenBuffers(&mut self.c, 1, &mut b);
            glBindBuffer(&mut self.c, target, b);
            glBufferData(&mut self.c, target, data.len() as isize, data.as_ptr().cast::<c_void>(), GL_DYNAMIC_DRAW);
        }
        b
    }

    /// An empty buffer of `size` bytes bound to `target`.
    pub fn buffer_empty(&mut self, target: GLenum, size: usize) -> u32 {
        let mut b = 0;
        // SAFETY: `b` is a valid out pointer for one name.
        unsafe {
            glGenBuffers(&mut self.c, 1, &mut b);
            glBindBuffer(&mut self.c, target, b);
            glBufferData(&mut self.c, target, size as isize, std::ptr::null(), GL_DYNAMIC_DRAW);
        }
        b
    }

    /// A vertex array bound, with attribute 0 fed by `data` (floats of `size` components) and an element buffer when
    /// `indices` is given (u16 / u32 by `ty`).
    pub fn vao(&mut self) -> u32 {
        let mut v = 0;
        // SAFETY: `v` is a valid out pointer for one name.
        unsafe { glGenVertexArrays(&mut self.c, 1, &mut v) };
        glBindVertexArray(&mut self.c, v);
        v
    }

    /// Attribute `index` of `size` floats from a new buffer holding `data`.
    pub fn attrib_f32(&mut self, index: u32, size: i32, data: &[f32]) -> u32 {
        let b = self.buffer(GL_ARRAY_BUFFER, &f32_bytes(data));
        // SAFETY: with an array buffer bound the pointer is an offset.
        unsafe { glVertexAttribPointer(&mut self.c, index, size, GL_FLOAT, 0, 0, std::ptr::null()) };
        glEnableVertexAttribArray(&mut self.c, index);
        b
    }

    /// Integer attribute `index` of `size` 32-bit components.
    pub fn attrib_u32(&mut self, index: u32, size: i32, data: &[u32]) -> u32 {
        let b = self.buffer(GL_ARRAY_BUFFER, &u32_bytes(data));
        // SAFETY: with an array buffer bound the pointer is an offset.
        unsafe { glVertexAttribIPointer(&mut self.c, index, size, GL_UNSIGNED_INT, 0, std::ptr::null()) };
        glEnableVertexAttribArray(&mut self.c, index);
        b
    }

    pub fn element_u16(&mut self, idx: &[u16]) -> u32 {
        let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.buffer(GL_ELEMENT_ARRAY_BUFFER, &bytes)
    }

    pub fn element_u32(&mut self, idx: &[u32]) -> u32 {
        self.buffer(GL_ELEMENT_ARRAY_BUFFER, &u32_bytes(idx))
    }

    pub fn element_u8(&mut self, idx: &[u8]) -> u32 {
        self.buffer(GL_ELEMENT_ARRAY_BUFFER, idx)
    }

    /// A 2D texture with `levels` levels of `format` (sized internal format), `w` x `h`.
    pub fn tex2d(&mut self, format: GLenum, w: i32, h: i32) -> u32 {
        let mut t = 0;
        // SAFETY: `t` is a valid out pointer for one name.
        unsafe { glGenTextures(&mut self.c, 1, &mut t) };
        glBindTexture(&mut self.c, GL_TEXTURE_2D, t);
        glTexStorage2D(&mut self.c, GL_TEXTURE_2D, 1, format, w, h);
        t
    }

    /// A framebuffer (bound) with texture `tex` as color attachment 0.
    pub fn fbo_color(&mut self, tex: u32) -> u32 {
        let mut f = 0;
        // SAFETY: `f` is a valid out pointer for one name.
        unsafe { glGenFramebuffers(&mut self.c, 1, &mut f) };
        glBindFramebuffer(&mut self.c, GL_FRAMEBUFFER, f);
        glFramebufferTexture2D(&mut self.c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        f
    }

    pub fn framebuffer_complete(&mut self) -> bool {
        self.c.check_framebuffer_status(GL_FRAMEBUFFER).ok() == Some(GL_FRAMEBUFFER_COMPLETE)
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Positions of a unit triangle fan / strip / list in clip space: `n` vertices (vec4), spread on a circle.
pub fn ring(n: usize) -> Vec<f32> {
    let mut v = Vec::new();
    for i in 0..n {
        let a = i as f32 / n.max(1) as f32 * std::f32::consts::TAU;
        v.extend([0.8 * a.cos(), 0.8 * a.sin(), 0.0, 1.0]);
    }
    v
}

pub const VS_POS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n";
pub const FS_RED: &str = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0, 0.0, 0.0, 1.0); }\n";
pub const VS_POS_ES: &str = "#version 320 es\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n";
pub const FS_RED_ES: &str = "#version 320 es\nprecision highp float;\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0, 0.0, 0.0, 1.0); }\n";
