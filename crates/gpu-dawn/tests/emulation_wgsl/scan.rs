//! A small WGSL scanner: finds the entry points and the resource bindings of a module and derives explicit pipeline
//! layouts and pipeline states, so that every entry point of an enumerated module can be compiled into a pipeline
//! (the gpu descriptors have no `layout: 'auto'`).

use gpu::*;

#[derive(Clone, Debug)]
enum Kind {
    Buffer(BufferBindingType),
    Sampler(SamplerBindingType),
    Texture { st: SampleType, dim: ViewDimension, ms: bool },
    Storage { access: StorageTextureAccess, format: TextureFormat, dim: ViewDimension },
}

#[derive(Clone, Debug)]
struct Binding {
    group: u32,
    binding: u32,
    kind: Kind,
}

fn bytes_after(s: &str, from: usize, pat: &str) -> Option<usize> {
    s[from..].find(pat).map(|i| from + i)
}

/// Strips `//` comments (the generated modules have few; the scanner must not see keywords inside them).
fn strip_line_comments(s: &str) -> String {
    s.lines().map(|l| l.find("//").map_or(l, |i| &l[..i])).collect::<Vec<_>>().join("\n")
}

fn parse_texture(ty: &str, has_filtering_sampler: bool) -> Option<Kind> {
    let ty = ty.trim();
    let (name, args) = match ty.find('<') {
        Some(i) => (&ty[..i], ty[i + 1..ty.len() - 1].to_string()),
        None => (ty, String::new()),
    };
    let dim = |d: &str| match d {
        "1d" => ViewDimension::D1,
        "2d" => ViewDimension::D2,
        "2d_array" => ViewDimension::D2Array,
        "3d" => ViewDimension::D3,
        "cube" => ViewDimension::Cube,
        "cube_array" => ViewDimension::CubeArray,
        _ => ViewDimension::D2,
    };
    let scalar_st = |a: &str| match a.trim() {
        "i32" => SampleType::Sint,
        "u32" => SampleType::Uint,
        _ => {
            if has_filtering_sampler {
                SampleType::Float
            } else {
                SampleType::UnfilterableFloat
            }
        }
    };
    if let Some(d) = name.strip_prefix("texture_storage_") {
        let mut it = args.split(',').map(str::trim);
        let fmt = it.next()?;
        let acc = match it.next()? {
            "read" => StorageTextureAccess::ReadOnly,
            "read_write" => StorageTextureAccess::ReadWrite,
            _ => StorageTextureAccess::WriteOnly,
        };
        let format = TextureFormat::ALL.iter().copied().find(|f| f.as_str() == fmt)?;
        return Some(Kind::Storage { access: acc, format, dim: dim(d) });
    }
    if name == "texture_depth_multisampled_2d" {
        return Some(Kind::Texture { st: SampleType::Depth, dim: ViewDimension::D2, ms: true });
    }
    if let Some(d) = name.strip_prefix("texture_depth_") {
        return Some(Kind::Texture { st: SampleType::Depth, dim: dim(d), ms: false });
    }
    if name == "texture_multisampled_2d" {
        return Some(Kind::Texture { st: scalar_st(&args), dim: ViewDimension::D2, ms: true });
    }
    if let Some(d) = name.strip_prefix("texture_") {
        return Some(Kind::Texture { st: scalar_st(&args), dim: dim(d), ms: false });
    }
    None
}

fn parse_bindings(src: &str) -> Vec<Binding> {
    let has_filtering = src.contains(": sampler;") || src.contains(": sampler\n");
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(i) = bytes_after(src, pos, "@group(") {
        pos = i + 7;
        let num = |s: &str, at: usize| -> Option<(u32, usize)> {
            let end = at + s[at..].find(')')?;
            Some((s[at..end].trim().parse().ok()?, end + 1))
        };
        let Some((group, p)) = num(src, pos) else { continue };
        let Some(b) = bytes_after(src, p, "@binding(") else { continue };
        let Some((binding, p)) = num(src, b + 9) else { continue };
        let Some(end) = bytes_after(src, p, ";") else { continue };
        let decl = src[p..end].trim();
        let Some(rest) = decl.strip_prefix("var") else { continue };
        let kind = if let Some(r) = rest.strip_prefix('<') {
            let close = r.find('>').unwrap_or(0);
            let space = &r[..close];
            if space.starts_with("uniform") {
                Kind::Buffer(BufferBindingType::Uniform)
            } else if space.contains("read_write") {
                Kind::Buffer(BufferBindingType::Storage)
            } else {
                Kind::Buffer(BufferBindingType::ReadOnlyStorage)
            }
        } else {
            let ty = rest.rsplit_once(':').map_or("", |(_, t)| t.trim());
            if ty == "sampler" {
                Kind::Sampler(SamplerBindingType::Filtering)
            } else if ty == "sampler_comparison" {
                Kind::Sampler(SamplerBindingType::Comparison)
            } else if let Some(k) = parse_texture(ty, has_filtering) {
                k
            } else {
                continue;
            }
        };
        out.push(Binding { group, binding, kind });
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

pub fn entries(src: &str) -> Vec<(Stage, String)> {
    let mut out = Vec::new();
    for (attr, st) in [("@vertex", Stage::Vertex), ("@fragment", Stage::Fragment), ("@compute", Stage::Compute)] {
        let mut pos = 0;
        while let Some(i) = bytes_after(src, pos, attr) {
            pos = i + attr.len();
            let Some(f) = bytes_after(src, pos, "fn ") else { break };
            let name: String = src[f + 3..].trim_start().chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            if !name.is_empty() {
                out.push((st.clone(), name));
            }
        }
    }
    out
}

/// The text between the parentheses of `fn name(...)` and what follows up to the body's `{`.
fn signature(src: &str, name: &str) -> Option<(String, String)> {
    let at = src.find(&format!("fn {name}("))?;
    let open = at + format!("fn {name}(").len();
    let mut depth = 1;
    let mut close = open;
    for (i, c) in src[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = open + i;
                    break;
                }
            }
            _ => {}
        }
    }
    let params = src[open..close].to_string();
    let after = &src[close + 1..];
    let ret = after[..after.find('{').unwrap_or(0)].trim().trim_start_matches("->").trim().to_string();
    Some((params, ret))
}

/// (location, type text) of the `@location(N) name: type` items of a parameter list / struct body.
fn locations(list: &str) -> Vec<(u32, String)> {
    let mut v = Vec::new();
    let mut pos = 0;
    while let Some(i) = bytes_after(list, pos, "@location(") {
        pos = i + 10;
        let Some(e) = bytes_after(list, pos, ")") else { break };
        let Ok(loc) = list[pos..e].trim().parse::<u32>() else { continue };
        let rest = &list[e + 1..];
        let rest = rest.trim_start();
        // Optional `@interpolate(...)` / `@invariant` between the location and the name.
        let mut rest = rest;
        while rest.starts_with('@') {
            let n = rest.find(|c: char| c == ')' || c.is_whitespace()).unwrap_or(rest.len());
            rest = rest[n..].trim_start_matches(')').trim_start();
        }
        // A return type has no `name:` in front of the type.
        let head: String = rest.chars().take_while(|c| *c != '<' && *c != ',' && *c != '\n').collect();
        let (named, rest_ty) = if head.contains(':') { (true, rest) } else { (false, "") };
        let ty = match rest_ty.split_once(':').filter(|_| named).or(if named { None } else { Some(("", rest)) }) {
            Some((_, t)) => {
                let mut depth = 0i32;
                let mut end = t.len();
                for (k, c) in t.char_indices() {
                    match c {
                        '<' => depth += 1,
                        '>' => depth -= 1,
                        ',' | '}' | '\n' if depth <= 0 => {
                            end = k;
                            break;
                        }
                        _ => {}
                    }
                }
                t[..end].trim().to_string()
            }
            None => String::new(),
        };
        v.push((loc, ty));
    }
    v
}

fn struct_body(src: &str, name: &str) -> Option<String> {
    let at = src.find(&format!("struct {name}"))?;
    let open = bytes_after(src, at, "{")?;
    let close = bytes_after(src, open, "}")?;
    Some(src[open + 1..close].to_string())
}

/// `@location` items of a parameter list or a return type, following one level of struct indirection.
fn io_locations(src: &str, text: &str) -> Vec<(u32, String)> {
    let direct = locations(text);
    if !direct.is_empty() {
        return direct;
    }
    // `name: StructName` parameters / `StructName` return.
    let mut v = Vec::new();
    for item in text.split(',') {
        let ty = item.rsplit(':').next().unwrap_or("").trim();
        let ty = if item.contains(':') { ty } else { item.trim() };
        if ty.chars().next().is_some_and(|c| c.is_alphabetic()) {
            if let Some(b) = struct_body(src, ty) {
                v.extend(locations(&b));
            }
        }
    }
    v
}

fn vertex_format(ty: &str) -> Option<VertexFormat> {
    use VertexFormat::*;
    Some(match ty.replace(' ', "").as_str() {
        "f32" => Float32,
        "vec2<f32>" => Float32x2,
        "vec3<f32>" => Float32x3,
        "vec4<f32>" => Float32x4,
        "u32" => Uint32,
        "vec2<u32>" => Uint32x2,
        "vec3<u32>" => Uint32x3,
        "vec4<u32>" => Uint32x4,
        "i32" => Sint32,
        "vec2<i32>" => Sint32x2,
        "vec3<i32>" => Sint32x3,
        "vec4<i32>" => Sint32x4,
        _ => return None,
    })
}

fn target_format(ty: &str) -> TextureFormat {
    let t = ty.replace(' ', "");
    let (scalar, comps) = match t.strip_prefix("vec").and_then(|r| r.split_once('<')) {
        Some((n, s)) => (s.trim_end_matches('>').to_string(), n.parse::<u32>().unwrap_or(4)),
        None => (t.clone(), 1),
    };
    match (scalar.as_str(), comps) {
        ("i32", 1) => TextureFormat::R8Sint,
        ("i32", 2) => TextureFormat::Rg8Sint,
        ("i32", _) => TextureFormat::Rgba8Sint,
        ("u32", 1) => TextureFormat::R8Uint,
        ("u32", 2) => TextureFormat::Rg8Uint,
        ("u32", _) => TextureFormat::Rgba8Uint,
        (_, 1) => TextureFormat::R8Unorm,
        (_, 2) => TextureFormat::Rg8Unorm,
        _ => TextureFormat::Rgba8Unorm,
    }
}

/// Creates a pipeline for every entry point group of the module (a render pipeline for the first vertex entry with
/// the first fragment entry, a compute pipeline per compute entry). Returns the number of pipelines created.
pub fn create_pipelines(a: &dyn GraphicsAdapter, label: &str, wgsl: &str, module: ShaderModuleId) -> usize {
    let src = strip_line_comments(wgsl);
    let ents = entries(&src);
    if ents.is_empty() {
        return 0;
    }
    let binds = parse_bindings(&src);
    let ngroups = binds.iter().map(|b| b.group + 1).max().unwrap_or(0);
    let mut created = 0;
    let layout_for = |vis_of: &dyn Fn(&Kind) -> u32| -> PipelineLayoutId {
        let mut bgls = Vec::new();
        for g in 0..ngroups {
            let entries: Vec<BindGroupLayoutEntry> = binds
                .iter()
                .filter(|b| b.group == g)
                .filter_map(|b| {
                    let visibility = vis_of(&b.kind);
                    if visibility == 0 {
                        return None;
                    }
                    let ty = match &b.kind {
                        Kind::Buffer(t) => BindingType::Buffer { ty: *t, has_dynamic_offset: false, min_binding_size: 0 },
                        Kind::Sampler(t) => BindingType::Sampler(*t),
                        Kind::Texture { st, dim, ms } => BindingType::Texture { sample_type: *st, view_dimension: *dim, multisampled: *ms },
                        Kind::Storage { access, format, dim } => BindingType::StorageTexture { access: *access, format: *format, view_dimension: *dim },
                    };
                    Some(BindGroupLayoutEntry { binding: b.binding, visibility, ty })
                })
                .collect();
            bgls.push(a.create_bind_group_layout(&BindGroupLayoutDesc { entries }));
        }
        a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: bgls })
    };
    for (st, name) in ents.iter().filter(|(s, _)| *s == Stage::Compute) {
        let _ = st;
        let layout = layout_for(&|_| shader_stage::COMPUTE);
        a.create_compute_pipeline(&ComputePipelineDesc {
            label: format!("{label}:{name}"),
            layout,
            compute: ProgrammableStage { module, entry_point: name.clone() },
        });
        created += 1;
    }
    let vs = ents.iter().find(|(s, _)| *s == Stage::Vertex).map(|(_, n)| n.clone());
    let fs = ents.iter().find(|(s, _)| *s == Stage::Fragment).map(|(_, n)| n.clone());
    if let Some(vs) = vs {
        let has_fs = fs.is_some();
        let layout = layout_for(&|k| match k {
            // Writable resources are not visible to the vertex stage.
            Kind::Buffer(BufferBindingType::Storage) | Kind::Storage { access: StorageTextureAccess::WriteOnly | StorageTextureAccess::ReadWrite, .. } => {
                if has_fs {
                    shader_stage::FRAGMENT
                } else {
                    0
                }
            }
            _ => shader_stage::VERTEX | if has_fs { shader_stage::FRAGMENT } else { 0 },
        });
        let (vparams, _) = signature(&src, &vs).unwrap_or_default();
        let vin = io_locations(&src, &vparams);
        let attributes: Vec<VertexAttribute> =
            vin.iter().filter_map(|(loc, ty)| vertex_format(ty).map(|format| VertexAttribute { format, offset: 0, shader_location: *loc })).collect();
        let vertex_buffers = if attributes.is_empty() { vec![] } else { vec![VertexBufferLayout { array_stride: 16, step_instance: false, attributes }] };
        let mut targets: Vec<Option<ColorTargetState>> = Vec::new();
        let mut depth = false;
        let mut fragment = None;
        if let Some(fs) = &fs {
            let (fparams, fret) = signature(&src, fs).unwrap_or_default();
            let _ = fparams;
            if fret.contains("frag_depth") || struct_body(&src, fret.split_whitespace().last().unwrap_or("")).is_some_and(|b| b.contains("frag_depth")) {
                depth = true;
            }
            let outs = io_locations(&src, &fret);
            let n = outs.iter().map(|(l, _)| l + 1).max().unwrap_or(0);
            targets = (0..n).map(|_| None).collect();
            for (l, ty) in &outs {
                targets[*l as usize] = Some(ColorTargetState { format: target_format(ty), blend: None, write_mask: 0xf });
            }
            fragment = Some(ProgrammableStage { module, entry_point: fs.clone() });
        }
        let ms = src.contains("sample_index") || src.contains("builtin(sample_mask)");
        // Passes without color outputs (stencil blits) write a depth-stencil attachment.
        let depth_only = !depth && targets.is_empty();
        let depth_stencil = (depth || depth_only).then_some(DepthStencilState {
            format: if depth_only { TextureFormat::Depth24PlusStencil8 } else { TextureFormat::Depth32Float },
            depth_write_enabled: true,
            depth_compare: CompareFunction::Always,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        });
        a.create_render_pipeline(&RenderPipelineDesc {
            label: format!("{label}:{vs}"),
            layout,
            vertex: ProgrammableStage { module, entry_point: vs },
            vertex_buffers,
            fragment,
            targets,
            primitive: PrimitiveState::default(),
            depth_stencil,
            multisample: MultisampleState { count: if ms { 4 } else { 1 }, mask: !0, alpha_to_coverage_enabled: false },
        });
        created += 1;
    }
    created
}
