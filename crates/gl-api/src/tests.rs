//! Tests through the generated C ABI. Cargo runs each test on its own thread, so the thread-local current
//! context of one test does not leak into another; the registry and the unimplemented counters are global.

use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

use crate::gen::commands::{proc_address, COMMAND_NAMES, DROPPED};
use crate::gen::entry::*;
use crate::runtime;

fn new_context() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    runtime::create_context(adapter, &ContextAttribs::default(), 0).expect("context")
}

fn calls(name: &str) -> u64 {
    runtime::unimplemented_calls().iter().find(|(n, _)| *n == name).map_or(0, |(_, c)| *c)
}

#[test]
fn color_mask_between_draws_rebuilds_the_pipeline() {
    let adapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter.clone(), &ContextAttribs::default(), 0).unwrap();
    runtime::with_context(h, |c| {
        let p = c.create_program();
        for (ty, src) in [
            (GL_VERTEX_SHADER, "#version 450\nlayout(location=0) in vec4 pos; void main() { gl_Position=pos; }"),
            (GL_FRAGMENT_SHADER, "#version 450\nlayout(location=0) out vec4 color; void main() { color=vec4(1); }"),
        ] {
            let s = c.create_shader(ty).unwrap();
            c.shader_source(s, 1, &[src.into()]).unwrap();
            c.compile_shader(s).unwrap();
            c.attach_shader(p, s).unwrap();
        }
        c.link_program(p).unwrap();
        c.use_program(p).unwrap();
        let b = c.create_buffers(1).unwrap()[0];
        c.buffer_data(gl_core::buffers::BufRef::Named(b), 48, Some(&[0; 48]), GL_STATIC_DRAW).unwrap();
        let vao = c.create_vertex_arrays(1).unwrap()[0];
        c.vertex_array_vertex_buffer(vao, 0, b, 0, 16).unwrap();
        c.vertex_array_attrib_format(vao, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
        c.enable_vertex_array_attrib(vao, 0, true).unwrap();
        c.bind_vertex_array(vao).unwrap();
    }).unwrap();
    assert!(runtime::make_current(h));
    // SAFETY: all arguments are plain values.
    unsafe {
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glColorMask(0, 0, 0, 0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFlush();
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    // (A pass that starts after a submit sets its pipeline again: the distinct pipelines are counted.)
    let mut pipelines: Vec<_> = adapter.submitted().into_iter().flat_map(|l| l.commands).filter_map(|cmd| match cmd {
        gpu::Command::SetRenderPipeline(p) => Some(p),
        _ => None,
    }).collect();
    pipelines.dedup();
    assert_eq!(pipelines.len(), 2);
    assert_ne!(pipelines[0], pipelines[1]);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn clear_color_round_trips_through_the_c_abi() {
    let h = new_context();
    assert!(runtime::make_current(h));
    let mut v = [0.0f32; 4];
    // SAFETY: `v` has room for the four values of GL_COLOR_CLEAR_VALUE.
    unsafe {
        glClearColor(0.25, 0.5, 0.75, 1.0);
        glGetFloatv(GL_COLOR_CLEAR_VALUE, v.as_mut_ptr());
    }
    assert_eq!(v, [0.25, 0.5, 0.75, 1.0]);
    // SAFETY: plain value arguments.
    assert_eq!(unsafe { glGetError() }, GL_NO_ERROR);
    assert!(runtime::make_current(0));
    assert!(runtime::destroy_context(h));
}

#[test]
fn get_string_and_enable() {
    let h = new_context();
    assert!(runtime::make_current(h));
    // SAFETY: plain value arguments; the string is NUL-terminated and lives as long as the context.
    unsafe {
        let p = glGetString(GL_VERSION);
        assert!(!p.is_null());
        assert!(!std::ffi::CStr::from_ptr(p.cast()).to_bytes().is_empty());
        glEnable(GL_SCISSOR_TEST);
        assert_eq!(glIsEnabled(GL_SCISSOR_TEST), 1);
        glDisable(GL_SCISSOR_TEST);
        assert_eq!(glIsEnabled(GL_SCISSOR_TEST), 0);
        assert!(glGetString(0xDEAD).is_null());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
    }
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn unimplemented_command_sets_invalid_operation_and_counts() {
    let h = new_context();
    assert!(runtime::make_current(h));
    let before = calls("glPathCoverDepthFuncNV");
    // SAFETY: plain value argument.
    unsafe {
        glPathCoverDepthFuncNV(0);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    assert_eq!(calls("glPathCoverDepthFuncNV"), before + 1);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn no_current_context_returns_defaults() {
    assert_eq!(runtime::current(), 0);
    // SAFETY: plain value arguments / null pointers that are never dereferenced.
    unsafe {
        assert_eq!(glGetError(), 0);
        assert!(glGetString(GL_VERSION).is_null());
        assert_eq!(glIsEnabled(GL_BLEND), 0);
        glClear(GL_COLOR_BUFFER_BIT);
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, std::ptr::null_mut());
    }
}

#[test]
fn core_profile_rejects_compatibility_commands_before_reading_arguments() {
    let h = new_context();
    assert!(runtime::make_current(h));
    // SAFETY: null pointers must be rejected by profile validation before any access.
    unsafe {
        glClipPlane(GL_CLIP_DISTANCE0, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glGetLightfv(GL_LIGHT0, GL_AMBIENT, std::ptr::null_mut());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glColorTable(0, 0, 0, 0, 0, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glBlendColor(0.25, 0.5, 0.75, 1.0);
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn try_sync_blocking_commands_roll_back_when_they_would_block() {
    let h = new_context();
    assert!(runtime::make_current(h));
    runtime::set_try_sync(true);
    // A command that hits a would-block: its error is forgotten and the default is returned.
    let r = runtime::dispatch_blocking(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 5u32, |ctx| {
        ctx.error(gl_core::GlError::invalid_value("x"));
        gpu::note_would_block();
        9
    });
    assert_eq!(r, 5);
    assert!(runtime::last_call_would_block());
    // SAFETY: plain value arguments.
    assert_eq!(unsafe { glGetError() }, GL_NO_ERROR);
    // One that completes keeps its result and its errors.
    let r = runtime::dispatch_blocking(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 5u32, |ctx| {
        assert!(gpu::try_sync_active() && !gpu::blocking_allowed());
        ctx.error(gl_core::GlError::invalid_enum("y"));
        9
    });
    assert_eq!(r, 9);
    assert!(!runtime::last_call_would_block());
    // SAFETY: plain value arguments.
    assert_eq!(unsafe { glGetError() }, GL_INVALID_ENUM);
    // Normal mode: a blocking scope, no rollback.
    runtime::set_try_sync(false);
    let r = runtime::dispatch_blocking(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 5u32, |_| {
        assert!(gpu::blocking_allowed() && !gpu::try_sync_active());
        9
    });
    assert_eq!(r, 9);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn deferred_reads_are_reported_and_completed_by_handle() {
    let h = new_context();
    assert!(runtime::make_current(h));
    runtime::set_try_sync(true);
    let src = gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 4 };
    // A command that starts a deferred read: the id is reported, the call did not "would block".
    let id = runtime::dispatch_blocking(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 0u32, |ctx| ctx.read_deferred(&src, Box::new(|_, _, _| Ok(()))));
    assert!(id != 0);
    assert_eq!(runtime::last_call_deferred(), id);
    assert!(!runtime::last_call_would_block());
    // It completes through the context handle (the adapter's futures are complete).
    assert_eq!(runtime::with_context(h, |c| c.complete_deferred(id).is_some()), Some(true));
    assert_eq!(runtime::with_context(h, |c| c.has_deferred(id)), Some(false));
    // The next blocking command resets the report.
    runtime::dispatch_blocking(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), (), |_| ());
    assert_eq!(runtime::last_call_deferred(), 0);
    // A command that deferred and then would block is rolled back, its deferred read cancelled.
    let r = runtime::dispatch_blocking(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 0u32, |ctx| {
        let id = ctx.read_deferred(&src, Box::new(|_, _, _| Ok(())));
        gpu::note_would_block();
        id
    });
    assert_eq!(r, 0);
    assert_eq!(runtime::last_call_deferred(), 0);
    assert!(runtime::last_call_would_block());
    assert_eq!(runtime::with_context(h, |c| c.has_deferred(c.last_deferred_id())), Some(false));
    runtime::set_try_sync(false);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn panic_in_dispatch_is_caught() {
    let h = new_context();
    assert!(runtime::make_current(h));
    let r = runtime::dispatch(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 7u32, |_| panic!("boom"));
    assert_eq!(r, 7);
    // The busy flag is clear again and the error was recorded.
    // SAFETY: plain value arguments.
    assert_eq!(unsafe { glGetError() }, GL_OUT_OF_MEMORY);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn reentrant_call_returns_default() {
    let h = new_context();
    assert!(runtime::make_current(h));
    let before = runtime::reentrant_calls();
    let r = runtime::dispatch(COMMAND_NAMES.binary_search(&"glFinish").unwrap(), 1u32, |_| {
        // SAFETY: plain value arguments.
        unsafe { glEnable(GL_BLEND) };
        assert!(!runtime::make_current(0));
        2
    });
    assert_eq!(r, 2);
    assert_eq!(runtime::reentrant_calls(), before + 1);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn registry_lifecycle() {
    let a = new_context();
    let b = new_context();
    assert_ne!(a, b);
    assert!(runtime::make_current(a));
    assert_eq!(runtime::current(), a);
    // Current on this thread: another thread cannot take it.
    assert!(!std::thread::spawn(move || runtime::make_current(a)).join().unwrap());
    // Destroying a current context is deferred until it is released.
    assert!(runtime::destroy_context(a));
    assert!(!runtime::destroy_context(a));
    // SAFETY: plain value arguments.
    assert_eq!(unsafe { glGetError() }, GL_NO_ERROR);
    assert!(runtime::make_current(b));
    assert!(!runtime::make_current(a), "a is destroyed once released");
    assert_eq!(runtime::with_context(b, |c| c.get_error()), Some(GL_NO_ERROR));
    assert!(runtime::make_current(0));
    // Not current anywhere: with_context borrows it.
    assert_eq!(runtime::with_context(b, |c| c.get_error()), Some(GL_NO_ERROR));
    assert!(runtime::destroy_context(b));
    assert!(runtime::with_context(b, |_| ()).is_none());
    assert!(!runtime::make_current(b));
}

#[test]
fn share_context_and_exiting_thread_releases() {
    let a = new_context();
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let b = runtime::create_context(adapter, &ContextAttribs::default(), a).expect("shared context");
    assert_ne!(a, b);
    std::thread::spawn(move || assert!(runtime::make_current(a))).join().unwrap();
    // The thread exited with `a` current: it was released, so this thread can take it.
    assert!(runtime::make_current(a));
    runtime::make_current(0);
    runtime::destroy_context(a);
    runtime::destroy_context(b);
}

/// The names of the generated entry points in src/gen/entry.rs whose body is the "not implemented" stub.
fn entry_stubs(src: &str) -> std::collections::HashSet<&str> {
    let mut stubs = std::collections::HashSet::new();
    // Each entry point is one `#[no_mangle]` item: `pub unsafe extern "system" fn NAME(...) { body }`.
    for item in src.split("#[no_mangle]").skip(1) {
        let name = item.split("fn ").nth(1).and_then(|s| s.split('(').next()).expect("entry point name");
        if item.contains("crate::runtime::unimplemented(") {
            stubs.insert(name);
        }
    }
    stubs
}

#[test]
fn proc_address_lookup() {
    use std::ffi::c_void;
    assert!(!proc_address(b"glClear").is_null());
    assert_eq!(proc_address(b"glClear"), glClear as *const c_void);
    assert!(proc_address(b"glNope").is_null());
    assert!(proc_address(b"").is_null());
    assert!(COMMAND_NAMES.windows(2).all(|w| w[0] < w[1]));

    // Implemented extension commands resolve to their entry points.
    assert_eq!(proc_address(b"glFramebufferSampleLocationsfvARB"), glFramebufferSampleLocationsfvARB as *const c_void);
    assert_eq!(proc_address(b"glHintPGI"), glHintPGI as *const c_void);

    // A dropped command (GL_NV_path_rendering is not implemented): NULL from the lookup, its index is in DROPPED,
    // and its entry point is still exported as the unimplemented stub.
    let path = COMMAND_NAMES.binary_search(&"glPathCoverDepthFuncNV").expect("glPathCoverDepthFuncNV is a command");
    assert!(DROPPED.contains(&path));
    assert!(proc_address(b"glPathCoverDepthFuncNV").is_null());
    let stubs = entry_stubs(include_str!("gen/entry.rs"));
    assert!(stubs.contains("glPathCoverDepthFuncNV"));

    // DROPPED is exactly the set of commands whose entry point is the stub, and the lookup agrees with it.
    assert_eq!(stubs.len(), DROPPED.len());
    assert!(DROPPED.windows(2).all(|w| w[0] < w[1]));
    for (i, name) in COMMAND_NAMES.iter().enumerate() {
        let stub = stubs.contains(name);
        assert_eq!(DROPPED.contains(&i), stub, "{name}: DROPPED disagrees with its entry point");
        assert_eq!(proc_address(name.as_bytes()).is_null(), stub, "{name}: proc_address disagrees with DROPPED");
    }
}

#[test]
fn read_pixels_checks_buffer_size() {
    let h = new_context();
    assert!(runtime::make_current(h));
    let mut buf = [0u8; 4];
    // SAFETY: `buf` is 4 bytes, enough for one RGBA8 pixel; the too-small readn is rejected before writing.
    unsafe {
        glReadnPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, 4, buf.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, buf.as_mut_ptr().cast());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glClearColor(1.0, 0.0, 0.0, 1.0);
        glClear(GL_COLOR_BUFFER_BIT);
        glFlush();
        glFinish();
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    assert_eq!(crate::imp::value_count(&mut dummy_ctx(), GL_COLOR_CLEAR_VALUE), 4);
    runtime::make_current(0);
    runtime::destroy_context(h);
}

fn dummy_ctx() -> gl_core::Context {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    gl_core::Context::new(adapter, &ContextAttribs::default(), None)
}

#[test]
fn buffers_through_the_c_abi() {
    let h = new_context();
    assert!(runtime::make_current(h));
    let mut name = 0u32;
    let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let mut out = [0u8; 4];
    let mut size = 0i32;
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: every pointer is to a live local of the size the command reads or writes.
    unsafe {
        glGenBuffers(1, &mut name);
        assert_ne!(name, 0);
        assert_eq!(glIsBuffer(name), 0);
        glBindBuffer(GL_ARRAY_BUFFER, name);
        assert_eq!(glIsBuffer(name), 1);
        glBufferData(GL_ARRAY_BUFFER, 8, data.as_ptr().cast(), GL_STATIC_DRAW);
        glGetBufferSubData(GL_ARRAY_BUFFER, 2, 4, out.as_mut_ptr().cast());
        assert_eq!(out, [3, 4, 5, 6]);
        glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &mut size);
        assert_eq!(size, 8);
        let p = glMapBufferRange(GL_ARRAY_BUFFER, 0, 4, GL_MAP_READ_BIT).cast::<u8>();
        assert_eq!(std::slice::from_raw_parts(p, 4), [1, 2, 3, 4]);
        glGetBufferPointerv(GL_ARRAY_BUFFER, GL_BUFFER_MAP_POINTER, &mut ptr);
        assert_eq!(ptr.cast::<u8>(), p);
        assert_eq!(glUnmapBuffer(GL_ARRAY_BUFFER), 1);
        assert_eq!(glUnmapBuffer(GL_ARRAY_BUFFER), 0);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &mut size);
        assert_eq!(size as u32, name);
        glDeleteBuffers(1, &name);
        assert_eq!(glIsBuffer(name), 0);
        glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &mut size);
        assert_eq!(size, 0);
        glDeleteBuffers(-1, &name);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        // An alias dispatches to the core command.
        glBindBufferARB(GL_ARRAY_BUFFER, 12345);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn fences_through_the_c_abi() {
    let h = new_context();
    assert!(runtime::make_current(h));
    // SAFETY: plain values and live locals.
    unsafe {
        let s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        assert!(!s.is_null());
        assert_eq!(glIsSync(s), 1);
        assert_eq!(glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 0), GL_ALREADY_SIGNALED);
        let (mut len, mut v) = (-1, -1);
        glGetSynciv(s, GL_SYNC_STATUS, 1, &mut len, &mut v);
        assert_eq!((len, v as u32), (1, GL_SIGNALED));
        glGetSynciv(s, GL_OBJECT_TYPE, 0, &mut len, &mut v);
        assert_eq!((len, v as u32), (0, GL_SIGNALED));
        glWaitSync(s, 0, GL_TIMEOUT_IGNORED);
        assert_eq!(glGetError(), GL_NO_ERROR);
        glDeleteSync(s);
        assert_eq!(glIsSync(s), 0);
        assert_eq!(glClientWaitSync(s, 0, 0), GL_WAIT_FAILED);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        assert!(glFenceSync(0x1234, 0).is_null());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glDeleteSync(std::ptr::null());
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn fixed_function_state_through_the_c_abi() {
    use gl_core::Profile;
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let attribs = ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() };
    let h = runtime::create_context(adapter, &attribs, 0).expect("context");
    assert!(runtime::make_current(h));
    // SAFETY: the arrays have room for the values of each query.
    unsafe {
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glTranslatef(1.0, 2.0, 3.0);
        let mut m = [0f32; 16];
        glGetFloatv(GL_PROJECTION_MATRIX, m.as_mut_ptr());
        assert_eq!(m[12..15], [1.0, 2.0, 3.0]);
        let amb = [0.25f32, 0.5, 0.75, 1.0];
        glLightfv(GL_LIGHT0, GL_AMBIENT, amb.as_ptr());
        let mut out = [0f32; 4];
        glGetLightfv(GL_LIGHT0, GL_AMBIENT, out.as_mut_ptr());
        assert_eq!(out, amb);
        glMaterialf(GL_FRONT, GL_SHININESS, 64.0);
        let mut s = [0f32; 1];
        glGetMaterialfv(GL_FRONT, GL_SHININESS, s.as_mut_ptr());
        assert_eq!(s[0], 64.0);
        let dist = [0.0f32, 1.0, 0.5];
        glPointParameterfv(GL_POINT_DISTANCE_ATTENUATION, dist.as_ptr());
        let mut a = [0f32; 3];
        glGetFloatv(GL_POINT_DISTANCE_ATTENUATION, a.as_mut_ptr());
        assert_eq!(a, dist);
        glEnable(GL_LIGHTING);
        assert_eq!(glIsEnabled(GL_LIGHTING), 1);
        glMatrixTranslatefEXT(GL_TEXTURE0 + 1, 4.0, 0.0, 0.0);
        glActiveTexture(GL_TEXTURE0 + 1);
        glMatrixMode(GL_TEXTURE);
        glGetFloatv(GL_TEXTURE_MATRIX, m.as_mut_ptr());
        assert_eq!(m[12], 4.0);
        assert_eq!(glGetError(), GL_NO_ERROR);
        for _ in 0..40 {
            glPushMatrix();
        }
        assert_eq!(glGetError(), GL_STACK_OVERFLOW);
        glMatrixMode(0x1234);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
    }
    runtime::make_current(0);
    runtime::destroy_context(h);
}
