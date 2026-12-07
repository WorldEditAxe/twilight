//! Validates the WGSL of the draw emulations of the Rust engine with Tint (through Dawn).
//!
//! Part 1: every variant of the pure generators (`gl_core::wgsl_variants::all_emulation_wgsl`) becomes a shader
//! module and a pipeline per entry point. Part 2: GL scenarios driven through a real `gl_core::Context` over a
//! recording adapter; every shader module / pipeline / bind group / submission the engine creates is validated and
//! its errors are attributed to the scenario step that caused them.
//!
//! Failing modules are written to `$EMU_FAILED_DIR` (default `rust/target/emulation-wgsl-failed/`). The test passes (with a message) when no Dawn adapter exists.

/// A scenario: `sc!("name", Api::Core, ["marker"], |s| { ... })`.
macro_rules! sc {
    ($name:expr, $api:expr, $markers:expr, |$s:ident| $body:expr) => {
        $crate::harness::Scenario {
            name: ($name).to_string(),
            api: $api,
            markers: &$markers,
            run: {
                #[allow(unused_variables, unused_mut)]
                fn f($s: &mut $crate::harness::Sc) { $body }
                Box::new(f)
            },
        }
    };
}

#[path = "emulation_wgsl/harness.rs"]
mod harness;
#[path = "emulation_wgsl/util.rs"]
mod util;
#[path = "emulation_wgsl/rec.rs"]
mod rec;
#[path = "emulation_wgsl/scan.rs"]
mod scan;
#[path = "emulation_wgsl/scenarios/mod.rs"]
mod scenarios;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use gl_core::wgsl_variants::all_emulation_wgsl;
use gpu::GraphicsAdapter;
use gpu_dawn::{DawnAdapter, DawnOptions};

use harness::Sc;
use rec::{Failure, Rec};

fn failed_dir() -> std::path::PathBuf {
    // EMU_FAILED_DIR, else <target>/emulation-wgsl-failed next to the workspace.
    let d = std::env::var_os("EMU_FAILED_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/emulation-wgsl-failed"));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' }).collect()
}

fn first_lines(s: &str, n: usize) -> String {
    s.lines().filter(|l| !l.trim().is_empty()).take(n).collect::<Vec<_>>().join("\n      ")
}

#[derive(Default)]
struct Report {
    /// (case, errors)
    failures: Vec<(String, Vec<String>)>,
    p1_cases: usize,
    p1_unique: usize,
    p1_pipelines: usize,
    p1_modules_no_entry: usize,
    p2_scenarios: usize,
    p2_skipped: Vec<(String, String)>,
    p2_modules: usize,
    p2_unique: std::collections::HashSet<String>,
    p2_pipelines: usize,
    p2_bind_groups: usize,
}

fn part1(dawn: &Arc<DawnAdapter>, rep: &mut Report) {
    let t0 = Instant::now();
    let cases = all_emulation_wgsl();
    let mut names = std::collections::HashSet::new();
    for c in &cases {
        assert!(names.insert(c.name.clone()), "duplicate case name {}", c.name);
    }
    rep.p1_cases = cases.len();
    let rec = Rec::new(dawn.clone());
    // text -> (first case, failed?)
    let mut seen: HashMap<String, (String, bool)> = HashMap::new();
    let dir = failed_dir();
    for case in cases {
        if let Some((first, failed)) = seen.get(&case.wgsl) {
            if *failed {
                rep.failures.push((case.name.clone(), vec![format!("same WGSL as the failing case {first}")]));
            }
            continue;
        }
        rep.p1_unique += 1;
        rec.set_step(&case.name);
        let m = rec.create_shader_module(&gpu::ShaderModuleDesc { label: case.name.clone(), wgsl: case.wgsl.clone() });
        let n = scan::create_pipelines(rec.as_ref(), &case.name, &case.wgsl, m);
        if n == 0 {
            rep.p1_modules_no_entry += 1;
        }
        rep.p1_pipelines += n;
        rec.settle("case");
        let fails = rec.take_failures();
        let failed = !fails.is_empty();
        if failed {
            let _ = std::fs::write(dir.join(format!("p1_{}.wgsl", sanitize(&case.name))), &case.wgsl);
            rep.failures.push((case.name.clone(), fails.iter().map(|f| format!("{}: {}", f.site, f.message)).collect()));
        }
        seen.insert(case.wgsl, (case.name, failed));
        if rec.device_lost().is_some() {
            rep.failures.push(("device".into(), vec![format!("device lost in part 1: {:?}", rec.device_lost())]));
            break;
        }
    }
    eprintln!("part 1: {} cases, {} distinct modules, {} pipelines, {:.1}s", rep.p1_cases, rep.p1_unique, rep.p1_pipelines, t0.elapsed().as_secs_f64());
}

fn part2(dawn: &Arc<DawnAdapter>, rep: &mut Report) {
    let filter = std::env::var("EMU_FILTER").ok();
    let dir = failed_dir();
    let all = scenarios::all();
    let mut names = std::collections::HashSet::new();
    for s in &all {
        assert!(names.insert(s.name.clone()), "duplicate scenario name {}", s.name);
    }
    for sc in all {
        if let Some(f) = &filter {
            if !sc.name.contains(f.as_str()) {
                continue;
            }
        }
        let t0 = Instant::now();
        let mut s = Sc::new(dawn, sc.api);
        s.rec.set_step("setup");
        // A scenario that panics is a failure of that scenario, not of the run.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (sc.run)(&mut s);
            if s.skipped.is_none() {
                s.finish();
            }
        }));
        let mut errors: Vec<String> = Vec::new();
        if let Err(p) = r {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|x| x.to_string())).unwrap_or_default();
            errors.push(format!("scenario panicked: {msg}"));
        }
        if let Some(why) = s.skipped.take() {
            rep.p2_skipped.push((sc.name.clone(), why));
            continue;
        }
        rep.p2_scenarios += 1;
        let (modules, failures, np_r, np_c, nbg, bad): (Vec<(String, String)>, Vec<Failure>, usize, usize, usize, Vec<usize>) = {
            let mut st = s.rec.state();
            (st.modules.clone(), std::mem::take(&mut st.failures), st.render_pipelines, st.compute_pipelines, st.bind_groups, st.bad_modules.clone())
        };
        rep.p2_modules += modules.len();
        for (_, w) in &modules {
            rep.p2_unique.insert(w.clone());
        }
        rep.p2_pipelines += np_r + np_c;
        rep.p2_bind_groups += nbg;
        for p in &s.problems {
            errors.push(format!("scenario: {p}"));
        }
        // Every module the engine creates names its generator, source file and purpose (gl_shader/src/provenance.rs).
        for (label, w) in &modules {
            if !w.starts_with("// Machine-generated WGSL") {
                errors.push(format!("module {label:?} has no provenance header (starts with: {:?})", w.lines().next().unwrap_or("")));
            }
        }
        for m in sc.markers {
            if !modules.iter().any(|(_, w)| w.contains(m)) {
                errors.push(format!("the emulation was not reached: no module contains {m:?} ({} modules were created)", modules.len()));
            }
        }
        let mut write_idx: Vec<usize> = bad;
        for f in &failures {
            errors.push(format!("{}: {}", f.site, f.message));
            // Module indices named in the site (`#N`).
            for part in f.site.split('#').skip(1) {
                let n: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(i) = n.parse::<usize>() {
                    write_idx.push(i);
                }
            }
        }
        write_idx.sort_unstable();
        write_idx.dedup();
        eprintln!(
            "  scenario {:<48} {:>3} modules {:>3}+{:<3} pipelines {:>5.1}s {}",
            sc.name,
            modules.len(),
            np_r,
            np_c,
            t0.elapsed().as_secs_f64(),
            if errors.is_empty() { "ok" } else { "FAILED" }
        );
        if !errors.is_empty() {
            for i in write_idx {
                if let Some((label, w)) = modules.get(i) {
                    let _ = std::fs::write(dir.join(format!("p2_{}__{}_{}.wgsl", sanitize(&sc.name), i, sanitize(label))), w);
                }
            }
            rep.failures.push((format!("scenario {}", sc.name), errors));
        }
        if s.rec.device_lost().is_some() {
            rep.failures.push(("device".into(), vec![format!("device lost after scenario {}: {:?}", sc.name, s.rec.device_lost())]));
            break;
        }
    }
}

#[test]
fn emulation_wgsl_validates_on_dawn() {
    let dawn = match DawnAdapter::new(&DawnOptions::default()) {
        Ok(a) => Arc::new(a),
        Err(e) => {
            eprintln!("emulation_wgsl: skipped, no Dawn adapter: {e}");
            return;
        }
    };
    eprintln!("adapter: {:?}", dawn.info());
    let mut rep = Report::default();
    if std::env::var("EMU_PART").map_or(true, |p| p == "1" || p == "all") {
        part1(&dawn, &mut rep);
    }
    if std::env::var("EMU_PART").map_or(true, |p| p == "2" || p == "all") {
        part2(&dawn, &mut rep);
    }
    eprintln!("\n==== summary ====");
    eprintln!(
        "part 1: {} cases, {} distinct WGSL modules validated, {} pipelines ({} modules without entry points)",
        rep.p1_cases, rep.p1_unique, rep.p1_pipelines, rep.p1_modules_no_entry
    );
    eprintln!(
        "part 2: {} scenarios run, {} module creations ({} distinct WGSL texts), {} pipelines, {} bind groups",
        rep.p2_scenarios,
        rep.p2_modules,
        rep.p2_unique.len(),
        rep.p2_pipelines,
        rep.p2_bind_groups
    );
    for (n, why) in &rep.p2_skipped {
        eprintln!("skipped scenario {n}: {why}");
    }
    if !rep.failures.is_empty() {
        eprintln!("\n{} failing case(s):", rep.failures.len());
        for (name, errs) in &rep.failures {
            eprintln!("  FAIL {name}");
            for e in errs.iter().take(4) {
                eprintln!("      {}", first_lines(e, 6));
            }
            if errs.len() > 4 {
                eprintln!("      ... {} more", errs.len() - 4);
            }
        }
    }
    assert!(rep.failures.is_empty(), "{} case(s) failed (modules in {})", rep.failures.len(), failed_dir().display());
}
