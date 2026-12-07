//! Transform feedback layout computed at link (the helper functions at the end of `src/gl/programs/link.ts`):
//! `glTransformFeedbackVaryings` names, shader-declared captures (`xfb_offset`) and SPIR-V `Xfb` decorations.
//!
//! Errors are plain messages: the link puts them in the info log (`error: <message>`).

use gl_shader::linker::{gl_type_enum, io_leaves};
use gl_shader::names::wgsl_field_name;
use gl_shader::pulling::CaptureItem;
use gl_shader::translator::stage_types::{XfbDeclInfo, XfbInfo};
use gl_shader::translator::{array_leaf, ShaderStage, TranslatedStage};
use gl_shader::types::{component_count, contains64, GType, ScalarKind};

use super::{Locked, XfbLayout, XfbVaryingInfo};
use crate::enums::*;

/// One name segment of a varying with its array indices (`a[1][2]`).
struct Seg {
    name: String,
    idx: Vec<usize>,
}

/// Parses `^([A-Za-z_]\w*)((?:\[\d+\])*)$`.
fn parse_segment(part: &str) -> Option<Seg> {
    let mut chars = part.char_indices().peekable();
    let (_, c0) = chars.next()?;
    if !(c0.is_ascii_alphabetic() || c0 == '_') {
        return None;
    }
    let mut end = part.len();
    while let Some((i, c)) = chars.peek().copied() {
        if c.is_ascii_alphanumeric() || c == '_' {
            chars.next();
        } else {
            end = i;
            break;
        }
    }
    let name = part[..end].to_string();
    let mut rest = &part[end..];
    let mut idx = Vec::new();
    while !rest.is_empty() {
        let inner = rest.strip_prefix('[')?;
        let close = inner.find(']')?;
        let digits = &inner[..close];
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        idx.push(digits.parse::<usize>().ok()?);
        rest = &inner[close + 1..];
    }
    Some(Seg { name, idx })
}

/// Resolve one glTransformFeedbackVaryings name: a built-in or user output (an anonymous block member, or
/// Block.member for a named block) followed by array indices and struct member selections, ending in a basic type
/// or an array of a basic type (GL 4.6 section 11.1.2.1; ARB_transform_feedback3 / GL_EXT_transform_feedback).
fn resolve_xfb_varying(st: &TranslatedStage, raw: &str) -> Result<(GType, String), String> {
    let mut segs: Vec<Seg> = Vec::new();
    for part in raw.split('.') {
        segs.push(parse_segment(part).ok_or_else(|| format!("transform feedback varying '{raw}' is not a valid name"))?);
    }
    let first_name = segs[0].name.clone();
    let first_idx = segs[0].idx.clone();
    let float = GType::Scalar(ScalarKind::Float);
    let distance = first_name == "gl_ClipDistance" || first_name == "gl_CullDistance";
    let builtin: Option<GType> = if first_name == "gl_Position" {
        Some(GType::Vector(ScalarKind::Float, 4))
    } else if first_name == "gl_PointSize" {
        Some(float.clone())
    } else if distance {
        let n = st.distance_sizes.as_ref().and_then(|d| d.get(&first_name)).copied().unwrap_or(8);
        Some(GType::array(float.clone(), n))
    } else if ["gl_Layer", "gl_ViewportIndex", "gl_PrimitiveID"].contains(&first_name.as_str()) && st.stage != ShaderStage::Fragment {
        Some(GType::Scalar(ScalarKind::Int))
    } else {
        None
    };
    // Compatibility legacy varyings (outputs named gl_FrontColor, gl_TexCoord[i], ...).
    let legacy: Vec<_> = st
        .outputs
        .iter()
        .filter(|o| {
            let o = o.borrow();
            o.legacy && (o.name == first_name || o.name.starts_with(&format!("{first_name}[")))
        })
        .cloned()
        .collect();
    let mut ty: GType;
    let mut acc: String;
    let rest: Vec<Seg>;
    let mut segs_it = segs.into_iter();
    let _first = segs_it.next();
    let tail: Vec<Seg> = segs_it.collect();
    if let Some(b) = builtin {
        if !st.builtin_outputs.contains(&first_name) {
            return Err(format!("transform feedback varying '{raw}' is not written by the vertex shader"));
        }
        ty = b;
        acc = first_name.clone();
        rest = std::iter::once(Seg { name: String::new(), idx: first_idx }).chain(tail).collect();
    } else if !legacy.is_empty() {
        let whole = legacy.iter().find(|o| o.borrow().name == first_name);
        if let Some(w) = whole {
            ty = w.borrow().ty.clone();
            acc = w.borrow().accessor.clone();
        } else {
            // gl_TexCoord: one output per element (accessor `<array>[i]`).
            let e0 = legacy.iter().find(|o| o.borrow().name == format!("{first_name}[0]"));
            let Some(e0) = e0.filter(|o| o.borrow().accessor.ends_with("[0]")) else {
                return Err(format!("transform feedback varying '{raw}' is not an output of the vertex shader"));
            };
            ty = GType::array(e0.borrow().ty.clone(), legacy.len() as i64);
            let a = e0.borrow().accessor.clone();
            acc = a[..a.len() - 3].to_string();
        }
        rest = std::iter::once(Seg { name: String::new(), idx: first_idx }).chain(tail).collect();
    } else {
        // Block members are named Block.member, or Block[i].member for elements of an instanced block array.
        let two_name = tail.first().map(|s1| {
            format!("{first_name}{}.{}", first_idx.iter().map(|i| format!("[{i}]")).collect::<String>(), s1.name)
        });
        let outs: Vec<_> = match &st.io_reflect {
            Some(r) => r.outputs.clone(),
            None => st.outputs.clone(),
        };
        let named = two_name.as_ref().and_then(|n| outs.iter().find(|o| &o.borrow().name == n)).cloned();
        let v = named
            .clone()
            .or_else(|| outs.iter().find(|o| o.borrow().name == first_name).cloned())
            .or_else(|| {
                outs.iter()
                    .find(|o| {
                        let o = o.borrow();
                        o.anonymous_block && o.name.ends_with(&format!(".{first_name}")) && {
                            let head = &o.name[..o.name.len() - first_name.len() - 1];
                            !head.contains('.') && !head.contains('[')
                        }
                    })
                    .cloned()
            });
        let Some(v) = v.filter(|_| !first_name.starts_with("gl_")) else {
            return Err(format!("transform feedback varying '{raw}' is not an output of the vertex shader"));
        };
        ty = v.borrow().ty.clone();
        acc = v.borrow().accessor.clone();
        let mut tail = tail;
        if named.is_some() {
            let s1 = tail.remove(0);
            rest = std::iter::once(Seg { name: String::new(), idx: s1.idx }).chain(tail).collect();
        } else {
            rest = std::iter::once(Seg { name: String::new(), idx: first_idx }).chain(tail).collect();
        }
    }
    for seg in rest {
        if !seg.name.is_empty() {
            let GType::Struct(s) = &ty else {
                return Err(format!("transform feedback varying '{raw}': '{}' is not a structure member", seg.name));
            };
            let Some(f) = s.fields.iter().find(|x| x.name == seg.name) else {
                return Err(format!("transform feedback varying '{raw}': no member '{}'", seg.name));
            };
            let fty = f.ty.clone();
            acc = format!("{acc}.{}", wgsl_field_name(&f.name));
            ty = fty;
        }
        for i in seg.idx {
            let GType::Array(of, n) = &ty else {
                return Err(format!("transform feedback varying '{raw}': invalid array index"));
            };
            if i as i64 >= *n {
                return Err(format!("transform feedback varying '{raw}': invalid array index"));
            }
            let of = (**of).clone();
            ty = of;
            acc = format!("{acc}[{i}]");
        }
    }
    let leaf = if let GType::Array(of, _) = &ty { (**of).clone() } else { ty.clone() };
    if matches!(leaf, GType::Struct(_) | GType::Array(..)) {
        return Err(format!("transform feedback varying '{raw}' must be a basic type or an array of a basic type"));
    }
    Ok((ty, acc))
}

/// Capture layout of SPIR-V Xfb decorations: buffers are compacted to the binding points in use (`bindings` maps
/// them back), varyings carry their explicit buffer / offset.
pub(super) fn spirv_xfb(d: &XfbDeclInfo) -> XfbLayout {
    let mut used: Vec<i64> = d.items.iter().map(|it| it.buffer).chain(d.varyings.iter().map(|v| v.buffer)).collect();
    used.sort_unstable();
    used.dedup();
    let idx = |b: i64| used.iter().position(|x| *x == b).map_or(-1, |i| i as i64);
    XfbLayout {
        items: Locked::new(
            d.items
                .iter()
                .map(|it| CaptureItem {
                    buffer: idx(it.buffer) as u32,
                    offset: it.offset as u32,
                    acc: it.acc.clone(),
                    ty: it.ty.clone(),
                    stream: it.stream.map(|s| s as u32),
                })
                .collect(),
        ),
        strides: used.iter().map(|b| d.strides.get(*b as usize).copied().unwrap_or(0) as u32).collect(),
        bindings: Some(used.iter().map(|b| *b as u32).collect()),
        varyings: d
            .varyings
            .iter()
            .map(|v| XfbVaryingInfo { name: v.name.clone(), size: v.size, ty: v.gl_type as u32, buffer: Some(idx(v.buffer)), offset: Some(v.offset) })
            .collect(),
    }
}

fn set_stride(strides: &mut Vec<u32>, buffer: usize, v: u32) {
    if strides.len() <= buffer {
        strides.resize(buffer + 1, 0);
    }
    strides[buffer] = strides[buffer].max(v);
}

/// Transform feedback layout declared in the shader (ARB_enhanced_layouts xfb_buffer / xfb_offset / xfb_stride):
/// each captured output at its offset; buffer strides as declared, else the end of the last capture (rounded to 8
/// bytes when it captures doubles). Buffers without captures have stride 0 (not used).
pub(super) fn xfb_from_shader(x: &XfbInfo) -> XfbLayout {
    let mut items: Vec<CaptureItem> = Vec::new();
    let mut strides: Vec<u32> = Vec::new();
    let mut varyings: Vec<XfbVaryingInfo> = Vec::new();
    let mut decls: Vec<_> = x.decls.iter().collect();
    decls.sort_by_key(|d| (d.buffer, d.offset));
    let mut dbl: Vec<i64> = Vec::new();
    for d in decls {
        let mut off = d.offset;
        for leaf in io_leaves(&d.ty, &d.acc) {
            // Doubles (vec2<u32> bit leaves) are 8-byte aligned in the buffer (GLSL 4.60 section 4.4.2.1).
            if leaf.comp.is_some() {
                off = (off + 7) / 8 * 8;
            }
            items.push(CaptureItem {
                buffer: d.buffer as u32,
                offset: off as u32,
                acc: leaf.acc.clone(),
                ty: leaf.ty.clone(),
                stream: if d.stream != 0 { Some(d.stream as u32) } else { None },
            });
            off += 4 * i64::from(component_count(&leaf.ty));
        }
        if contains64(&d.ty) {
            dbl.push(d.buffer);
        }
        set_stride(&mut strides, d.buffer as usize, off as u32);
        // Program resources: one per basic-type member of a captured structure.
        rec_varyings(&d.name, &d.ty, d.offset, d.buffer, &mut varyings);
    }
    for b in 0..strides.len() {
        let declared = x.strides.get(&(b as i64)).copied();
        // A buffer with a declared stride but nothing captured into it is not used (no binding needed, nothing
        // written: VK-GL-CTS enhanced_layouts.xfb_stride_of_empty_list*).
        strides[b] = if !items.iter().any(|it| it.buffer == b as u32) {
            0
        } else if let Some(d) = declared {
            d as u32
        } else if dbl.contains(&(b as i64)) {
            (strides[b] + 7) / 8 * 8
        } else {
            strides[b]
        };
    }
    XfbLayout { items: Locked::new(items), strides, bindings: None, varyings }
}

fn rec_varyings(name: &str, t: &GType, mut offset: i64, buffer: i64, out: &mut Vec<XfbVaryingInfo>) -> i64 {
    match t {
        GType::Struct(s) => {
            for f in &s.fields {
                offset = rec_varyings(&format!("{name}.{}", f.name), &f.ty, offset, buffer, out);
            }
            offset
        }
        GType::Array(of, n) if matches!(array_leaf(t), GType::Struct(_)) => {
            for i in 0..*n {
                offset = rec_varyings(&format!("{name}[{i}]"), of, offset, buffer, out);
            }
            offset
        }
        _ => {
            let leaf = if let GType::Array(of, _) = t { (**of).clone() } else { t.clone() };
            let size = if let GType::Array(_, n) = t { *n } else { 1 };
            out.push(XfbVaryingInfo { name: name.to_string(), size, ty: gl_type_enum(&leaf), buffer: Some(buffer), offset: Some(offset) });
            offset + io_leaves(t, "").iter().map(|l| 4 * i64::from(component_count(&l.ty))).sum::<i64>()
        }
    }
}

/// The layout of `glTransformFeedbackVaryings` names (TS `computeXfb`).
pub(crate) fn compute_xfb(st: &TranslatedStage, names: &[String], separate: bool, max_separate_components: i64) -> Result<XfbLayout, String> {
    let mut items: Vec<CaptureItem> = Vec::new();
    let mut strides: Vec<u32> = Vec::new();
    let mut varyings: Vec<XfbVaryingInfo> = Vec::new();
    let mut buffer: usize = 0;
    let mut offset: u32 = 0;
    for raw in names {
        let skip = raw.len() == 18 && raw.starts_with("gl_SkipComponents") && matches!(raw.as_bytes()[17], b'1'..=b'4');
        if skip {
            if separate {
                return Err(format!("{raw} is only valid with GL_INTERLEAVED_ATTRIBS"));
            }
            let n = i64::from(raw.as_bytes()[raw.len() - 1] - b'0');
            offset += 4 * n as u32;
            varyings.push(XfbVaryingInfo { name: raw.clone(), size: n, ty: GL_NONE, buffer: None, offset: None });
            continue;
        }
        if raw == "gl_NextBuffer" {
            if separate {
                return Err("gl_NextBuffer is only valid with GL_INTERLEAVED_ATTRIBS".to_string());
            }
            set_stride(&mut strides, buffer, offset);
            buffer += 1;
            offset = 0;
            varyings.push(XfbVaryingInfo { name: raw.clone(), size: 0, ty: GL_NONE, buffer: None, offset: None });
            continue;
        }
        let (ty, acc) = resolve_xfb_varying(st, raw)?;
        // Vertex stream of the output (geometry shaders).
        let outs: Vec<_> = match &st.io_reflect {
            Some(r) => r.outputs.clone(),
            None => st.outputs.clone(),
        };
        let stream = outs
            .iter()
            .find(|o| {
                let o = o.borrow();
                acc == o.accessor || acc.starts_with(&format!("{}[", o.accessor)) || acc.starts_with(&format!("{}.", o.accessor))
            })
            .and_then(|o| o.borrow().stream)
            .unwrap_or(0);
        if separate && varyings.iter().any(|x| x.ty != GL_NONE) {
            set_stride(&mut strides, buffer, offset);
            buffer += 1;
            offset = 0;
        }
        let leaves = io_leaves(&ty, &acc);
        // GL 4.6 §11.1.2.1: every varying captured into one buffer must come from the same vertex stream.
        if let Some(prev) = items.iter().find(|it| it.buffer as usize == buffer) {
            let ps = prev.stream.unwrap_or(0);
            if i64::from(ps) != stream {
                return Err(format!("transform feedback varying '{raw}' is from vertex stream {stream} but buffer {buffer} captures stream {ps}"));
            }
        }
        for leaf in &leaves {
            items.push(CaptureItem {
                buffer: buffer as u32,
                offset,
                acc: leaf.acc.clone(),
                ty: leaf.ty.clone(),
                stream: if stream != 0 { Some(stream as u32) } else { None },
            });
            offset += 4 * component_count(&leaf.ty);
        }
        let (lt, size) = if let GType::Array(of, n) = &ty { ((**of).clone(), *n) } else { (ty.clone(), 1) };
        varyings.push(XfbVaryingInfo { name: raw.clone(), size, ty: gl_type_enum(&lt), buffer: None, offset: None });
    }
    set_stride(&mut strides, buffer, offset);
    // Limits: GL_MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS (128), _SEPARATE_COMPONENTS (64; ES 4),
    // _SEPARATE_ATTRIBS / _BUFFERS (4); a varying may only be captured once.
    let mut seen: Vec<&str> = Vec::new();
    for v in &varyings {
        if v.ty == GL_NONE {
            continue;
        }
        if seen.contains(&v.name.as_str()) {
            return Err(format!("transform feedback varying '{}' is specified more than once", v.name));
        }
        seen.push(&v.name);
    }
    if strides.len() > 4 {
        return Err("too many transform feedback buffers".to_string());
    }
    if separate {
        if strides.iter().any(|s| i64::from(*s) / 4 > max_separate_components) {
            return Err("a transform feedback varying exceeds GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS".to_string());
        }
    } else if strides.iter().any(|s| *s / 4 > 128) {
        // (Per buffer: ARB_transform_feedback3 - interleaved varyings split by gl_NextBuffer count per buffer.)
        return Err("transform feedback varyings exceed GL_MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS".to_string());
    }
    Ok(XfbLayout { items: Locked::new(items), strides, bindings: None, varyings })
}
