//! Unit expectations of `fp64lib` that do not come from the TS dump (that comparison lives in the
//! `gl-shader-golden` harness).
use gl_shader::fp64lib::{fp64_helper, fp64_source, HelperSink};

#[test]
fn helper_dependencies_and_unknown_names() {
    assert!(fp64_source(&["nope"]).is_err());
    struct Sink(Vec<String>);
    impl HelperSink for Sink {
        fn helper(&mut self, name: &str, _text: &str) -> String {
            self.0.push(name.to_string());
            name.to_string()
        }
    }
    let mut s = Sink(Vec::new());
    assert_eq!(fp64_helper(&mut s, "_u64_shrj").unwrap(), "_u64_shrj");
    assert_eq!(s.0, ["_u64_shr", "_u64_shl", "_u64_shrj"]);
}
