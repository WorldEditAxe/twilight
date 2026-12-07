//! Differential test of the preprocessor against the captured TS results
//! (`<GL_SHADER_CORPUS>/preprocessor.preprocess.jsonl`). Run with `-- --ignored --nocapture`.
use std::collections::BTreeMap;

use gl_shader::preprocessor::{preprocess, IncludeResolved, PreprocessOptions};
use serde_json::Value;

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().map(|s| s.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default()
}

#[test]
#[ignore]
fn preprocessor_corpus() {
    let dir = std::env::var("GL_SHADER_CORPUS").unwrap_or_else(|_| "/home/agent/p3/corpus".to_string());
    let text = std::fs::read_to_string(format!("{dir}/preprocessor.preprocess.jsonl")).expect("corpus file");
    let (mut total, mut ok) = (0usize, 0usize);
    let mut shown = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let rec: Value = serde_json::from_str(line).unwrap();
        total += 1;
        let args = &rec["in"]["args"];
        let source = args[0].as_str().unwrap();
        let opt = &args[1];
        let includes: Vec<Value> = rec["in"]["includes"].as_array().cloned().unwrap_or_default();
        let resolver = |path: &str, angled: bool, from: Option<&str>| -> Result<IncludeResolved, String> {
            for inc in &includes {
                let a = inc.as_array().unwrap();
                if a[0].as_str() == Some(path) && a[1].as_bool() == Some(angled) && a[2].as_str() == from {
                    return match &a[3] {
                        Value::String(s) => Err(s.clone()),
                        o => Ok(IncludeResolved {
                            text: o["text"].as_str().unwrap_or("").to_string(),
                            location: o["location"].as_str().unwrap_or("").to_string(),
                        }),
                    };
                }
            }
            Err("<unrecorded include>".to_string())
        };
        let mut o = PreprocessOptions::default();
        if let Some(m) = opt["defines"].as_object() {
            for (k, v) in m {
                o.defines.insert(k.clone(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()));
            }
        }
        o.default_es = opt["defaultES"].as_bool().unwrap_or(false);
        o.es_only = opt["esOnly"].as_bool().unwrap_or(false);
        o.max_identifier_length = opt["maxIdentifierLength"].as_u64().unwrap_or(0) as usize;
        if opt["esExtensions"].is_array() {
            o.es_extensions = Some(strs(&opt["esExtensions"]));
        }
        if opt["include"].is_string() {
            o.include = Some(&resolver);
        }
        let r = preprocess(source, &o);
        let exp = &rec["out"]["ret"];
        let exp_ext: BTreeMap<String, String> = exp["extensions"]
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect())
            .unwrap_or_default();
        let got_ext: BTreeMap<String, String> = r.extensions.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut bad: Vec<&str> = Vec::new();
        if exp["code"].as_str() != Some(r.code.as_str()) {
            bad.push("code");
        }
        if exp["version"].as_i64() != Some(r.version as i64) {
            bad.push("version");
        }
        if exp["profile"].as_str() != r.profile.as_deref() {
            bad.push("profile");
        }
        if exp_ext != got_ext {
            bad.push("extensions");
        }
        if strs(&exp["pragmas"]) != r.pragmas {
            bad.push("pragmas");
        }
        if strs(&exp["errors"]) != r.errors {
            bad.push("errors");
        }
        if strs(&exp["warnings"]) != r.warnings {
            bad.push("warnings");
        }
        if bad.is_empty() {
            ok += 1;
        } else if shown < 5 {
            shown += 1;
            println!("MISMATCH {} fields {:?}\n  source: {:?}", rec["id"], bad, source.chars().take(300).collect::<String>());
            println!("  expected errors {:?} warnings {:?}", exp["errors"], exp["warnings"]);
            println!("  got      errors {:?} warnings {:?}", r.errors, r.warnings);
            if bad.contains(&"code") {
                println!("  expected code {:?}\n  got code      {:?}", exp["code"], r.code);
            }
        }
    }
    println!("preprocessor corpus: {ok}/{total} match");
    assert_eq!(ok, total, "{} mismatches", total - ok);
}
