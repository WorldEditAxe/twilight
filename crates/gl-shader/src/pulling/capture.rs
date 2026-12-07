//! Vertex pulling: transform feedback / geometry capture compute entry and its word helpers.
//! Ports `src/glsl/pulling/capture.ts`.
use super::config::{vertex_record_stride, CaptureConfig, PullConfig, PullPrim, VERTEX_RECORD_HEADER};
use crate::types::{scalar_kind, wgsl_scalar, GType, ScalarKind};
use crate::{CompileError, Result};

/// `captureEntry`: `outputs` are the `(field, type)` pairs of the vertex outputs.
pub fn capture_entry(cfg: &PullConfig, cap: &CaptureConfig, g: u32, _pv_tri: &str, outputs: &[(&str, &GType)]) -> Result<String> {
    let mut out: Vec<String> = Vec::new();
    let al = |b: usize| cap.alias.as_ref().and_then(|a| a.get(b)).copied().unwrap_or(b as u32) as usize;
    for b in 0..cap.strides.len() {
        if al(b) == b {
            let binding = cap.bindings.as_ref().and_then(|v| v.get(b)).ok_or_else(|| CompileError::internal("capture bindings missing"))?;
            out.push(format!("@group({g}) @binding({binding}) var<storage, read_write> _wxb{b}: array<u32>;"));
        }
    }
    let is_tri = matches!(cfg.prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan);
    let is_line = matches!(cfg.prim, PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop);
    let mut m: Vec<String> = Vec::new();
    m.push("  let n = gid.x + gid.y * nwg.x * 64u;".into());
    m.push("  if (n >= _wpl.total) { return; }".into());
    m.push("  let inst = n / _wpl.vertsPerInstance + _wpl.baseInstance;".into());
    m.push("  let v = n % _wpl.vertsPerInstance;".into());
    if is_tri {
        m.push("  let seq = _w_tri(v / 3u, v % 3u);".into());
    } else if is_line {
        m.push("  let seq = _w_seg(v / 2u, v % 2u);".into());
    } else {
        m.push("  let seq = v;".into());
    }
    m.push("  let o = _w_runvs(_w_elem(seq), inst);".into());
    if cap.vertex_record {
        let rb = match cap.record {
            Some(r) => al(r as usize),
            None => 0,
        };
        let stride = vertex_record_stride(outputs.iter().map(|o| o.1));
        m.push(if cap.record.is_some() {
            format!("  let r = ((inst - _wpl.baseInstance) * _wpl.count + seq) * {stride}u;")
        } else {
            format!("  let r = n * {stride}u;")
        });
        let put = |m: &mut Vec<String>, v: &str, t: &GType, w: u32| {
            for (k, f) in component_words(t).iter().enumerate() {
                m.push(format!("  _wxb{rb}[r + {}u] = {};", w + k as u32, f(v)));
            }
        };
        let f4 = GType::Vector(ScalarKind::Float, 4);
        put(&mut m, "o.pos", &f4, 0);
        put(&mut m, "o.psize", &GType::Scalar(ScalarKind::Float), 4);
        put(&mut m, "o.cd0", &f4, 5);
        put(&mut m, "o.cd1", &f4, 9);
        put(&mut m, "o.cu0", &f4, 13);
        put(&mut m, "o.cu1", &f4, 17);
        let mut w = VERTEX_RECORD_HEADER;
        for (field, ty) in outputs {
            put(&mut m, &format!("o.{field}"), ty, w);
            w += if let GType::Vector(_, n) = ty { *n } else { 1 };
        }
    }
    for (i, c) in cap.items.iter().enumerate() {
        let b = c.buffer as usize;
        let words = component_words(&c.ty);
        for (k, f) in words.iter().enumerate() {
            let val = f(&format!("o._wx{i}"));
            let stride = cap.strides.get(b).ok_or_else(|| CompileError::internal("capture stride missing"))?;
            m.push(format!("  _wxb{}[(_wpl.xfbBase[{b}] + n * {stride}u + {}u) >> 2u] = {val};", al(b), c.offset + 4 * k as u32));
        }
    }
    out.push(format!("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{\n{}\n}}", m.join("\n")));
    Ok(out.join("\n"))
}

/// Per-component u32 conversions of a scalar/vector value.
fn component_words(t: &GType) -> Vec<Box<dyn Fn(&str) -> String>> {
    let n = if let GType::Vector(_, n) = t { *n } else { 1 };
    let s = scalar_kind(t);
    (0..n)
        .map(|k| {
            let f: Box<dyn Fn(&str) -> String> = Box::new(move |v: &str| {
                let sel = if n == 1 { v.to_string() } else { format!("{v}.{}", ['x', 'y', 'z', 'w'][k as usize]) };
                match s {
                    Some(ScalarKind::Uint) => sel,
                    Some(ScalarKind::Bool) => format!("u32({sel})"),
                    _ => format!("bitcast<u32>({sel})"),
                }
            });
            f
        })
        .collect()
}

pub fn io_type_of(t: &GType) -> Result<String> {
    match t {
        GType::Scalar(s) => Ok(wgsl_scalar(*s).to_string()),
        GType::Vector(s, n) => Ok(format!("vec{n}<{}>", wgsl_scalar(*s))),
        _ => Err(CompileError::internal("bad interface type")),
    }
}
