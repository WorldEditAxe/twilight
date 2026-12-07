//! Smoke tests of the ported parts of `base.rs` (state, scopes, hoisting, helpers).
use std::rc::Rc;

use indexmap::IndexSet;

use crate::fp64lib::HelperSink;
use crate::types::{FLOAT, INT};

use super::base::Translator;
use super::stage_types::{ShaderStage, TranslateOptions};
use super::symbols::{Storage, Sym, VarSym, EV};

fn translator() -> Translator {
    let idents: IndexSet<String> = ["main", "x", "precise"].iter().map(|s| s.to_string()).collect();
    Translator::new(ShaderStage::Fragment, Rc::new(idents), TranslateOptions::default())
}

#[test]
fn hoist_and_fresh() {
    let mut tr = translator();
    let mut pre = Vec::new();
    let mut simple = EV::new("x", FLOAT);
    simple.simple = true;
    // A simple value is not hoisted unless a snapshot is requested.
    assert_eq!(tr.hoist(&simple, &mut pre, false).unwrap().code, "x");
    assert!(pre.is_empty());
    let h = tr.hoist(&simple, &mut pre, true).unwrap();
    assert!(h.simple && h.code.starts_with("_wt"));
    assert_eq!(pre, vec![format!("let {} = x;", h.code)]);
    assert!(tr.uses_precise());
}

#[test]
fn scopes_declare_and_lookup() {
    let mut tr = translator();
    let sym = Sym::Var(VarSym::new("a", INT, Storage::Local, "a").into_ref());
    tr.declare("a", sym.clone(), 3).unwrap();
    assert!(tr.lookup("a").is_some());
    let err = tr.declare("a", sym, 4).unwrap_err();
    assert_eq!((err.line, err.message.as_str()), (4, "'a': redefinition"));
    tr.push_scope();
    assert!(tr.lookup("a").is_some());
    assert_eq!(tr.scopes[1].id, 1);
    tr.pop_scope();
}

#[test]
fn helpers_are_registered_once() {
    let mut tr = translator();
    assert_eq!(HelperSink::helper(&mut tr, "_h", "fn _h() {}"), "_h");
    assert_eq!(HelperSink::helper(&mut tr, "_h", "other"), "_h");
    assert_eq!(tr.helper_defs["_h"], "fn _h() {}");
}

#[test]
fn extension_enabled_uses_all() {
    let mut tr = translator();
    assert!(!tr.extension_enabled("GL_ARB_foo"));
    tr.glsl_extensions.insert("all".into(), "warn".into());
    assert!(tr.extension_enabled("GL_ARB_foo"));
    tr.glsl_extensions.insert("GL_ARB_foo".into(), "disable".into());
    assert!(!tr.extension_enabled("GL_ARB_foo"));
}
