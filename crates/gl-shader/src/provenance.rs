//! Provenance headers of machine-generated WGSL.
//!
//! No WGSL of the engine is written as a `.wgsl` file: every module is text built at run time by a Rust function,
//! from the GL state, a translated GLSL program or a fixed template. A module is tagged with `//` comment lines that
//! name its generator, the source file the generator lives in and what the module is for, so that a dumped module
//! (`TWILIGHT_DUMP_WGSL`), a Tint / Dawn error or a captured trace leads back to the code that produced it:
//!
//! ```text
//! // Machine-generated WGSL: Twilight (OpenGL on WebGPU) builds this text at run time; do not edit it by hand.
//! // Generator: gl_core::fb_fetch::snapshot_wgsl
//! // Source:    crates/gl-core/src/fb_fetch.rs
//! // Purpose:   copies one framebuffer attachment into a snapshot texture that fragment shaders read back.
//! ```
//!
//! The header depends on the generator only (never on the instance: no program names or ids), so two generated
//! modules with the same body stay identical text and share one shader module in the cache. [`tag_wgsl!`] names the
//! generator and the file itself (`type_name_of_val` of a local item, `file!()`), so they cannot go stale.

/// First line of every header: [`is_tagged`] looks for it.
pub const MARK: &str = "// Machine-generated WGSL: Twilight (OpenGL on WebGPU) builds this text at run time; do not edit it by hand.";

/// Longest line of a header (the purpose is wrapped to it).
const WIDTH: usize = 118;

/// The module path of the function that expanded [`tag_wgsl!`]: `type_name` of its local item, less the item, the
/// closure and the `<impl Type>` segments.
fn generator_name(item_path: &str) -> String {
    let mut s = item_path;
    loop {
        match s.strip_suffix("::__here").or_else(|| s.strip_suffix("::{{closure}}")) {
            Some(t) => s = t,
            None => break,
        }
    }
    // `a::<impl a::Type>::method`: the impl segment is dropped (its brackets nest).
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("<impl ") {
        out.push_str(&rest[..i]);
        let mut depth = 0;
        let mut end = rest.len();
        for (k, c) in rest[i..].char_indices() {
            match c {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i + k + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        rest = rest[end..].strip_prefix("::").unwrap_or(&rest[end..]);
    }
    out.push_str(rest);
    out
}

/// `file!()` from the `crates/` directory on (the path is relative to the workspace, or absolute in some builds).
fn source_path(file: &str) -> &str {
    file.rfind("crates/").map_or(file, |i| &file[i..])
}

/// `purpose`, wrapped after `// Purpose:   ` with the continuation lines aligned under the text.
fn wrapped(label: &str, text: &str) -> String {
    let lead = format!("// {label:<11}");
    let indent = format!("//{}", " ".repeat(lead.len() - 2));
    let mut out = String::new();
    let mut line = lead;
    let mut fresh = true;
    for word in text.split_whitespace() {
        if !fresh && line.len() + 1 + word.len() > WIDTH {
            out.push_str(&line);
            out.push('\n');
            line = indent.clone();
            fresh = true;
        }
        if !fresh {
            line.push(' ');
        }
        line.push_str(word);
        fresh = false;
    }
    out.push_str(&line);
    out.push('\n');
    out
}

/// The header of a module made by function `item_path` (see [`tag_wgsl!`]) in `file`; `also` are further source files
/// that the module's text comes from (templates, helpers).
pub fn header(item_path: &str, file: &str, also: &[&str], purpose: &str) -> String {
    let mut h = format!("{MARK}\n// Generator: {}\n// Source:    {}\n", generator_name(item_path), source_path(file));
    if !also.is_empty() {
        h.push_str(&wrapped("See also:", &also.join(", ")));
    }
    h.push_str(&wrapped("Purpose:", purpose));
    h
}

/// `wgsl` behind its header.
pub fn tag(item_path: &str, file: &str, also: &[&str], purpose: &str, wgsl: &str) -> String {
    let mut s = header(item_path, file, also, purpose);
    s.push_str(wgsl);
    s
}

/// Whether `wgsl` starts with a provenance header.
pub fn is_tagged(wgsl: &str) -> bool {
    wgsl.starts_with(MARK)
}

/// Tags the WGSL text built by the calling function with its provenance header: `tag_wgsl!("what it is for", text)`,
/// or with further source files, `tag_wgsl!("what it is for", text, also = &["crates/gl-shader/src/linker/types.rs"])`
/// (`also` is anything that casts to `&[&str]`). `text` is anything that derefs to `str`; the result is a `String`.
#[macro_export]
macro_rules! tag_wgsl {
    (@also) => {
        &[] as &[&str]
    };
    (@also $also:expr) => {
        $also as &[&str]
    };
    ($purpose:expr, $wgsl:expr $(, also = $also:expr)? $(,)?) => {{
        fn __here() {}
        $crate::provenance::tag(::std::any::type_name_of_val(&__here), file!(), $crate::tag_wgsl!(@also $($also)?), $purpose, &$wgsl)
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make() -> String {
        crate::tag_wgsl!("copies one attachment into a snapshot texture.", "@fragment fn main() {}")
    }

    #[test]
    fn names_the_generator_and_the_file() {
        let w = make();
        let mut lines = w.lines();
        assert_eq!(lines.next(), Some(MARK));
        assert_eq!(lines.next(), Some("// Generator: gl_shader::provenance::tests::make"));
        assert_eq!(lines.next(), Some("// Source:    crates/gl-shader/src/provenance.rs"));
        assert_eq!(lines.next(), Some("// Purpose:   copies one attachment into a snapshot texture."));
        assert_eq!(lines.next(), Some("@fragment fn main() {}"));
        assert!(is_tagged(&w) && !is_tagged("@fragment fn main() {}"));
    }

    #[test]
    fn closures_and_extra_files() {
        let w = (|| crate::tag_wgsl!("x", "", also = &["crates/a.rs", "crates/b.rs"]))();
        assert!(w.contains("// Generator: gl_shader::provenance::tests::closures_and_extra_files\n"), "{w}");
        assert!(w.contains("// See also:  crates/a.rs, crates/b.rs\n// Purpose:   x\n"), "{w}");
    }

    #[test]
    fn generator_names() {
        assert_eq!(generator_name("gl_core::fb_fetch::snapshot_wgsl::__here"), "gl_core::fb_fetch::snapshot_wgsl");
        assert_eq!(generator_name("a::f::{{closure}}::{{closure}}::__here"), "a::f");
        assert_eq!(generator_name("gl_core::draw::pipeline::<impl gl_core::context::Context<T>>::render_pipeline::__here"), "gl_core::draw::pipeline::render_pipeline");
        assert_eq!(generator_name("m::<impl m::A>::f::{{closure}}::__here"), "m::f");
    }

    #[test]
    fn wraps_long_purposes_and_stays_a_comment() {
        let purpose = "word ".repeat(60);
        let h = header("a::b::__here", "/home/u/twilight/crates/gl-core/src/x.rs", &[], &purpose);
        assert!(h.contains("// Source:    crates/gl-core/src/x.rs\n"), "{h}");
        for l in h.lines() {
            assert!(l.starts_with("//") && l.len() <= WIDTH, "{l}");
        }
        assert!(h.lines().count() > 5, "{h}");
        assert!(h.contains("\n//            word"), "continuation lines align under the text: {h}");
    }

    /// The header must not contain what the engine's text transformations or the marker scans look for.
    #[test]
    fn header_text_is_inert() {
        let h = header("gl_core::x::__here", "crates/gl-core/src/x.rs", &[], "a purpose");
        for banned in ["@compute", "@vertex", "@fragment", "textureLoad", "unpremultiply", "f16", "/*", "*/"] {
            assert!(!h.contains(banned), "{banned}");
        }
    }

    /// The extra source files that the stage modules list exist (the paths are relative to the workspace).
    #[test]
    fn listed_source_files_exist() {
        use crate::translator::stage_types::ShaderStage::*;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for s in [Vertex, Fragment, Compute, Geometry, TessControl, TessEvaluation] {
            for f in crate::linker::stage_module::stage_sources(s) {
                assert!(root.join(f).exists(), "{f} (listed for {s:?})");
            }
        }
    }
}
