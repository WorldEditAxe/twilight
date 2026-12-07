//! Tests of the shader / program commands' pointer handling, through the generated C ABI.

use std::ffi::{c_char, CStr};
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

use crate::gen::entry::*;
use crate::runtime;

fn current() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs::default(), 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn release(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

const VS: &[u8] = b"#version 450\nlayout(location = 0) in vec4 p;\nout vec4 v;\nvoid main() { v = p; gl_Position = p; }\n\0";
const FS: &[u8] = b"#version 450\nin vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v; }\n\0";

/// # Safety
/// A context is current.
unsafe fn compile(ty: GLenum, parts: &[&[u8]]) -> u32 {
    // SAFETY: the callers' sources are NUL terminated.
    unsafe {
        let s = glCreateShader(ty);
        let ptrs: Vec<*const c_char> = parts.iter().map(|p| p.as_ptr().cast()).collect();
        glShaderSource(s, ptrs.len() as i32, ptrs.as_ptr(), std::ptr::null());
        glCompileShader(s);
        s
    }
}

use gl_core::types::GLenum;

#[test]
fn shader_source_info_log_and_link_through_the_c_abi() {
    let h = current();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        // The source is split over two strings.
        let (a, b) = VS.split_at(20);
        let mut a = a.to_vec();
        a.push(0);
        let vs = compile(GL_VERTEX_SHADER, &[&a, b]);
        let fs = compile(GL_FRAGMENT_SHADER, &[FS]);
        let mut ok = 0;
        glGetShaderiv(vs, GL_COMPILE_STATUS, &mut ok);
        assert_eq!(ok, 1);
        let p = glCreateProgram();
        glAttachShader(p, vs);
        glAttachShader(p, fs);
        glLinkProgram(p);
        glGetProgramiv(p, GL_LINK_STATUS, &mut ok);
        assert_eq!(ok, 1);
        glUseProgram(p);
        assert_eq!(glGetError(), GL_NO_ERROR);
        let mut names = [0u32; 4];
        let mut n = -1;
        glGetAttachedShaders(p, 4, &mut n, names.as_mut_ptr());
        assert_eq!((n, &names[..2]), (2, &[vs, fs][..]));
        glGetAttachedShaders(p, 1, &mut n, names.as_mut_ptr());
        assert_eq!(n, 1);

        // glGetShaderSource: the whole text, a truncated one, and the length queries.
        let mut len = 0;
        glGetShaderiv(vs, GL_SHADER_SOURCE_LENGTH, &mut len);
        assert_eq!(len as usize, VS.len());
        let mut buf = vec![0x7fu8; len as usize];
        let mut got = -1;
        glGetShaderSource(vs, len, &mut got, buf.as_mut_ptr().cast());
        assert_eq!(got as usize, VS.len() - 1);
        assert_eq!(CStr::from_bytes_until_nul(&buf).unwrap().to_bytes(), &VS[..VS.len() - 1]);
        let mut small = [0x7fu8; 8];
        glGetShaderSource(vs, 8, &mut got, small.as_mut_ptr().cast());
        assert_eq!((got, small[7]), (7, 0));
        glGetShaderSource(vs, -1, &mut got, small.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_VALUE);

        // A failing compile reports through the info log (length first, then the text).
        let bad = compile(GL_FRAGMENT_SHADER, &[b"#version 450\nvoid main() { nope = 1; }\n\0"]);
        glGetShaderiv(bad, GL_COMPILE_STATUS, &mut ok);
        assert_eq!(ok, 0);
        glGetShaderiv(bad, GL_INFO_LOG_LENGTH, &mut len);
        assert!(len > 1);
        let mut log = vec![0u8; len as usize];
        glGetShaderInfoLog(bad, len, &mut got, log.as_mut_ptr().cast());
        assert_eq!(got, len - 1);
        assert!(String::from_utf8_lossy(&log).contains("nope"));
        // Info log of a program that is a shader: INVALID_OPERATION.
        glGetProgramInfoLog(bad, len, &mut got, log.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glUseProgram(0);
        glDeleteProgram(p);
        assert_eq!(glIsProgram(p), 0);
        assert_eq!(glIsShader(vs), 1, "the shader is deleted by the application");
    }
    release(h);
}

#[test]
fn shader_source_with_lengths_and_named_strings() {
    let h = current();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let s = glCreateShader(GL_VERTEX_SHADER);
        let a = b"abcdef";
        let b = b"XYZ\0";
        let ptrs = [a.as_ptr().cast::<c_char>(), b.as_ptr().cast::<c_char>()];
        let lens = [3, -1];
        glShaderSource(s, 2, ptrs.as_ptr(), lens.as_ptr());
        let mut got = 0;
        let mut buf = [0u8; 16];
        glGetShaderSource(s, 16, &mut got, buf.as_mut_ptr().cast());
        assert_eq!(&buf[..got as usize], b"abcXYZ");

        let name = b"/dir/./file";
        glNamedStringARB(GL_SHADER_INCLUDE_ARB, name.len() as i32, name.as_ptr().cast(), 4, b"1234567".as_ptr().cast());
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsNamedStringARB(-1, b"/dir/file\0".as_ptr().cast()), 1);
        let mut n = 0;
        glGetNamedStringivARB(-1, b"/dir/file\0".as_ptr().cast(), GL_NAMED_STRING_LENGTH_ARB, &mut n);
        assert_eq!(n, 5);
        glGetNamedStringARB(-1, b"/dir/file\0".as_ptr().cast(), 16, &mut n, buf.as_mut_ptr().cast());
        assert_eq!(&buf[..n as usize], b"1234");
        glNamedStringARB(GL_SHADER_INCLUDE_ARB, -1, b"relative\0".as_ptr().cast(), -1, b"x\0".as_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glDeleteNamedStringARB(-1, b"/dir/file\0".as_ptr().cast());
        assert_eq!(glIsNamedStringARB(-1, b"/dir/file\0".as_ptr().cast()), 0);
    }
    release(h);
}

#[test]
fn arb_handles_precision_and_binary_errors() {
    let h = current();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let s = glCreateShaderObjectARB(GL_VERTEX_SHADER);
        let p = glCreateProgramObjectARB();
        glAttachObjectARB(p, s);
        let mut v = 0;
        glGetObjectParameterivARB(p, GL_OBJECT_TYPE_ARB, &mut v);
        assert_eq!(v as u32, GL_PROGRAM_OBJECT_ARB);
        glGetObjectParameterivARB(p, GL_ATTACHED_SHADERS, &mut v);
        assert_eq!(v, 1);
        let mut f = 0.0f32;
        glGetObjectParameterfvARB(s, GL_OBJECT_SUBTYPE_ARB, &mut f);
        assert_eq!(f as u32, GL_VERTEX_SHADER);
        let mut objs = [0u32; 2];
        let mut n = 0;
        glGetAttachedObjectsARB(p, 2, &mut n, objs.as_mut_ptr());
        assert_eq!((n, objs[0]), (1, s));
        glDeleteObjectARB(s);
        glDeleteObjectARB(p);
        assert_eq!(glGetError(), GL_NO_ERROR);
        glDeleteObjectARB(999);
        assert_eq!(glGetError(), GL_INVALID_VALUE);

        let (mut range, mut prec) = ([0, 0], 0);
        glGetShaderPrecisionFormat(GL_FRAGMENT_SHADER, GL_HIGH_FLOAT, range.as_mut_ptr(), &mut prec);
        assert_eq!((range, prec), ([127, 127], 23));
        // A binary of an unsupported format.
        glShaderBinary(0, std::ptr::null(), 0x1234, std::ptr::null(), 0);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glReleaseShaderCompiler();
        glMaxShaderCompilerThreadsKHR(2);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    release(h);
}
