//! Runs the GLSL compiler, linker and module emission on a stack of known size.
//!
//! gl-shader bounds AST height at 768 levels and every pass recurses on the native stack. Accepted inputs fit in
//! 8 MB in release builds but debug builds need up to about 256 MB, while application threads calling libGL can
//! have small stacks (Rust threads 2 MB, musl 128 KB). On desktop targets [`on_compiler_stack`] therefore runs the
//! work on a scoped worker thread with a fixed stack: 256 MiB with `debug_assertions`, 16 MiB otherwise. The stack
//! is a virtual reservation (pages are committed only when touched). On wasm the stack is set by a linker argument
//! and the closure runs in place.

/// Runs `f` on the compiler stack and returns its result. Panics propagate to the caller. On wasm, and when the
/// thread cannot be spawned, `f` runs on the current thread.
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub(crate) fn on_compiler_stack<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Stack size of the compiler thread (virtual reservation only).
#[cfg(all(not(all(target_arch = "wasm32", not(target_os = "linux"))), debug_assertions))]
const STACK: usize = 256 << 20;
#[cfg(all(not(all(target_arch = "wasm32", not(target_os = "linux"))), not(debug_assertions)))]
const STACK: usize = 16 << 20;

/// Moves a `!Send` value to the compiler thread.
///
/// SAFETY: the calling thread stays blocked inside `std::thread::scope` for the whole call, so nothing touches the
/// moved or borrowed values (`Rc` graphs, references into the share tables) concurrently; spawn and join give
/// happens-before edges in both directions; and gl-shader keeps no thread-local state that references them (its
/// thread-locals hold plain `Cell`s and caches of plain data, and the scoped thread's TLS is destroyed before the
/// join returns).
#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
struct AssertSend<T>(T);
#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
unsafe impl<T> Send for AssertSend<T> {}

#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
thread_local! {
    /// Set on the compiler thread: nested calls (a mesh link calling the link of its internal program) run in place.
    static ON_COMPILER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` on the compiler stack and returns its result. Panics propagate to the caller. On wasm, and when the
/// thread cannot be spawned, `f` runs on the current thread.
#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
pub(crate) fn on_compiler_stack<R>(f: impl FnOnce() -> R) -> R {
    use std::cell::RefCell;
    if ON_COMPILER.with(std::cell::Cell::get) {
        return f();
    }
    let f_slot = RefCell::new(Some(f));
    let r_slot: RefCell<Option<R>> = RefCell::new(None);
    // The share tables this thread keeps locked (a GL command, see `tables_lock`) belong to the compiler thread for
    // the call; `by` is that thread's token, for giving them back.
    let lent = crate::tables_lock::lend();
    let by = std::cell::Cell::new(0usize);
    let shared = AssertSend((&f_slot, &r_slot, &lent, &by));
    let spawned = std::thread::scope(|s| {
        let h = std::thread::Builder::new().name("twilight-compile".to_string()).stack_size(STACK).spawn_scoped(s, move || {
            let shared = shared;
            ON_COMPILER.with(|c| c.set(true));
            let (f_slot, r_slot, lent, by) = shared.0;
            by.set(crate::tables_lock::thread_token());
            lent.adopt();
            let f = f_slot.borrow_mut().take().expect("the work runs once");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            lent.leave();
            match r {
                Ok(r) => *r_slot.borrow_mut() = Some(r),
                Err(p) => std::panic::resume_unwind(p),
            }
        });
        match h {
            Ok(h) => Some(h.join()),
            Err(_) => None,
        }
    });
    lent.restore(by.get());
    let spawned = match spawned {
        Some(Err(p)) => std::panic::resume_unwind(p),
        Some(Ok(())) => true,
        None => false,
    };
    if spawned {
        r_slot.into_inner().expect("the compiler thread stored its result")
    } else {
        let f = f_slot.into_inner().expect("the work did not run");
        f()
    }
}

#[cfg(test)]
mod tests {
    use crate::context::test_context;
    use crate::enums::*;
    use crate::Context;

    const VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n";

    fn compile(c: &mut Context, ty: u32, src: &str) -> (u32, bool, String) {
        let s = c.create_shader(ty).unwrap();
        c.shader_source(s, 1, &[src.to_string()]).unwrap();
        c.compile_shader(s).unwrap();
        let ok = c.get_shader_iv(s, GL_COMPILE_STATUS).unwrap() == 1;
        (s, ok, c.get_shader_info_log(s).unwrap())
    }

    /// Runs `f` on a thread with a 256 KiB stack.
    fn small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new().stack_size(256 << 10).spawn(f).unwrap().join().unwrap()
    }

    fn nested_ifs(n: usize) -> String {
        format!("#version 450\nlayout(location = 0) out vec4 o;\nvoid main() {{\n{}{{ o = vec4(1.0); }}\n}}\n", "if (true) ".repeat(n))
    }

    fn nested_calls(n: usize) -> String {
        format!("#version 450\nlayout(location = 0) out vec4 o;\nvoid main() {{\no = {}1.0{};\n}}\n", "vec4(".repeat(n), ").xxxx".repeat(n))
    }

    fn compile_and_link(fs: String) -> (bool, String) {
        let (mut c, _) = test_context();
        let (v, vok, vlog) = compile(&mut c, GL_VERTEX_SHADER, VS);
        assert!(vok, "{vlog}");
        let (f, fok, flog) = compile(&mut c, GL_FRAGMENT_SHADER, &fs);
        if !fok {
            return (false, flog);
        }
        let p = c.create_program();
        c.attach_shader(p, v).unwrap();
        c.attach_shader(p, f).unwrap();
        c.link_program(p).unwrap();
        let linked = c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0] == crate::Value::Int(1);
        (linked, c.get_program_info_log(p).unwrap())
    }

    #[test]
    fn deep_nesting_compiles_and_links_on_a_small_stack() {
        for fs in [nested_ifs(250), nested_calls(120)] {
            let (ok, log) = small_stack(move || compile_and_link(fs));
            assert!(ok, "{log}");
        }
    }

    #[test]
    fn too_deep_shader_fails_to_compile() {
        let (ok, log) = small_stack(|| {
            let (mut c, _) = test_context();
            let mut fs = String::from("#version 450\nlayout(location = 0) out vec4 o;\nvoid main() {\n");
            fs.push_str(&"if (true) {\n".repeat(5000));
            fs.push_str("o = vec4(1.0);\n");
            fs.push_str(&"}\n".repeat(5000));
            fs.push_str("}\n");
            let (_, ok, log) = compile(&mut c, GL_FRAGMENT_SHADER, &fs);
            (ok, log)
        });
        assert!(!ok);
        assert!(log.contains("Maximum call stack size exceeded"), "{log}");
    }

    #[test]
    fn panics_propagate() {
        let r = std::panic::catch_unwind(|| super::on_compiler_stack(|| -> u32 { panic!("boom") }));
        assert!(r.is_err());
        assert_eq!(super::on_compiler_stack(|| std::rc::Rc::new(5)).as_ref(), &5);
    }
}
