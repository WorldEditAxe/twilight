//! Storage texture types and image load / store / atomic calls. Ports `src/glsl/builtins/image.ts`.

use crate::error::{CompileError, Result};
use crate::image_codec::image_format_desc;
use crate::translator::symbols::EV;
use crate::translator::Translator;
use crate::types::{vec, GType, ImageType, SampledKind, SamplerDim, BOOL, FLOAT, INT, UINT, VOID};

use super::signatures::BUFFER_TEXTURE_WIDTH;

/// WGSL storage texture type of an image (`format`: GPUTextureFormat spelling, `access`: "read" | "write" | "read_write").
pub fn image_wgsl_type(it: &ImageType, format: &str, access: &str) -> String {
    let dim = match it.dim {
        SamplerDim::D1 | SamplerDim::D2 | SamplerDim::Rect | SamplerDim::Buffer => {
            if it.arrayed || it.ms { "2d_array" } else { "2d" }
        }
        SamplerDim::D3 => "3d",
        SamplerDim::Cube => "2d_array",
    };
    format!("texture_storage_{dim}<{format}, {access}>")
}

fn simple_ev(code: String, ty: GType) -> EV {
    let mut r = EV::new(code, ty);
    r.simple = true;
    r
}

const XYZW: [&str; 4] = ["x", "y", "z", "w"];

fn arg_at<T>(v: &[T], i: usize) -> Result<&T> {
    v.get(i).ok_or_else(|| CompileError::internal("Cannot read properties of undefined"))
}

/// `guard(xy)` of emitImage: sparse textures (ARB_sparse_texture2): stores and atomics skip uncommitted texels (guard
/// defined by the linker; always true unless the image unit has a sparse texture bound).
fn guard(tr: &mut Translator, pre: &mut Vec<String>, cs: usize, it: &ImageType, layer: &str, v: &str, xy: &str) -> Result<String> {
    let c = tr.hoist(&EV::new(xy, vec(crate::types::ScalarKind::Int, if cs == 3 { 3 } else { 2 })), pre, false)?.code;
    let z = if cs == 3 {
        format!("{c}.z")
    } else if layer.is_empty() {
        "0i".to_string()
    } else {
        layer.to_string()
    };
    let y = if cs == 1 && it.dim != SamplerDim::Buffer { "0i".to_string() } else { format!("{c}.y") };
    Ok(format!("_wgi_{v}({c}.x, {y}, {z})"))
}

/// imageLoad / imageStore / imageSize / imageSamples / imageAtomic*. `res`: TS optional out-holder `{ code }` (sparse
/// lookups read the residency guard code from it after the call).
pub fn emit_image(tr: &mut Translator, name: &str, args: &[EV], line: i64, pre: &mut Vec<String>, mut res: Option<&mut String>) -> Result<Option<EV>> {
    // ARB_bindless_texture: through a handle value (dispatched over the stage's table of the type).
    if let Some(GType::Image(it)) = args.first().map(|a| &a.ty) {
        if it.bh {
            return tr.bindless_call(args, line, pre, &mut |tr, a, p| emit_image(tr, name, a, line, p, res.as_deref_mut()));
        }
    }
    let img = match args.first() {
        Some(i) if matches!(i.ty, GType::Image(_)) && i.handles.as_ref().map(|h| !h.is_empty()).unwrap_or(false) => i,
        _ => return tr.fail(line, format!("{name}: first argument must be an image")),
    };
    let GType::Image(it) = &img.ty else { unreachable!() };
    let it = *it;
    if name == "imageSize" && tr.es_version == 0 && tr.glsl_version() < 430 && !tr.desktop_extensions.contains("GL_ARB_shader_image_size") {
        return tr.fail(line, "imageSize() requires GLSL 4.30 or GL_ARB_shader_image_size");
    }
    let v = img.handles.as_ref().map(|h| h[0].tex.clone()).unwrap_or_default();
    let vec4_t = vec(it.s.scalar(), 4);
    // GLSL 4.60 section 8.12: loads and atomics need a readable image, stores and atomics a writable one.
    let mem = img.root.as_ref().and_then(|r| r.borrow().memory.clone());
    let atomic = name.starts_with("imageAtomic");
    if mem.as_ref().map(|m| m.contains("writeonly")).unwrap_or(false) && (name == "imageLoad" || atomic) {
        return tr.fail(line, format!("{name}: the image is writeonly"));
    }
    if mem.as_ref().map(|m| m.contains("readonly")).unwrap_or(false) && (name == "imageStore" || atomic) {
        return tr.fail(line, format!("{name}: the image is readonly"));
    }
    // GL_NV_shader_atomic_float: imageAtomicAdd / imageAtomicExchange on float images.
    let nv_float = tr.es_version == 0 && tr.extension_enabled("GL_NV_shader_atomic_float");
    // (The minimum and maximum of float images are the extension of the buffers' float minimum and maximum.)
    let float_minmax = tr.es_version == 0 && tr.extension_enabled("GL_INTEL_shader_atomic_float_minmax") && matches!(name, "imageAtomicMin" | "imageAtomicMax");
    if atomic && it.s == SampledKind::Float && !matches!(name, "imageAtomicExchange" | "imageAtomicLoadSPV") && !(nv_float && name == "imageAtomicAdd") && !float_minmax {
        return tr.fail(line, format!("{name} requires an integer image"));
    }
    // GL_EXT_shader_image_load_store: the wrapping increment / decrement of unsigned images.
    if name == "imageAtomicIncWrap" || name == "imageAtomicDecWrap" {
        if !tr.extension_enabled("GL_EXT_shader_image_load_store") {
            return tr.fail(line, format!("{name}() requires GL_EXT_shader_image_load_store"));
        }
        if it.s != SampledKind::Uint {
            return tr.fail(line, format!("{name}() requires an unsigned integer image"));
        }
    }
    if name == "imageAtomicExchange"
        && it.s == SampledKind::Float
        && !nv_float
        && !tr.extension_enabled("GL_ARB_ES3_1_compatibility")
        && !(if tr.es_version != 0 { tr.es_version >= 320 || tr.es_ext_enabled.contains("GL_OES_shader_image_atomic") } else { tr.glsl_version() >= 450 })
    {
        return tr.fail(line, "imageAtomicExchange() on a float image requires GLSL 4.50");
    }
    if it.ms {
        // Image state record of a multisample image: (width, height, layers, samples).
        let d = format!("_u._w_img[0u/*@img:{v}*/]");
        tr.use_default_block();
        // Buffer-backed images keep (width, height, layers * samples, row pitch | samples) in the record (the pitch in
        // bytes is a multiple of 256; the low bits hold the sample count).
        let bufd = tr.buffered_image(&v).is_some();
        let n_s = if bufd { format!("max({d}.w & 255u, 1u)") } else { format!("max({d}.w, 1u)") };
        let layers = if bufd { format!("({d}.z / {n_s})") } else { format!("{d}.z") };
        // A null descriptor (Vulkan nullDescriptor) is a stand-in image its record flags (bit 19 of y): no size, no samples.
        let robust = tr.robust_images();
        if name == "imageSize" {
            let size = if it.arrayed {
                EV::new(format!("vec3<i32>(vec2<i32>({d}.xy), i32({layers}))"), vec(crate::types::ScalarKind::Int, 3))
            } else {
                EV::new(format!("vec2<i32>({d}.xy)"), vec(crate::types::ScalarKind::Int, 2))
            };
            if robust {
                let zero = tr.wgsl_type(&size.ty)?;
                return Ok(Some(EV::new(format!("select({}, {zero}(), ({d}.y & 524288u) != 0u)", size.code), size.ty)));
            }
            return Ok(Some(size));
        }
        if name == "imageSamples" {
            // (The clamped count is the divisor of the layers only: a null descriptor has no samples.)
            let count = if bufd { format!("({d}.w & 255u)") } else { format!("{d}.w") };
            let count = if robust { format!("select({count}, 0u, ({d}.y & 524288u) != 0u)") } else { count };
            return Ok(Some(EV::new(format!("i32({count})"), INT)));
        }
        if args.get(2).is_none() {
            return tr.fail(line, format!("{name}: missing sample argument"));
        }
        // The image is bound as the per-sample layers of its emulated multisample texture (GL layer L, sample s
        // at layer L * samples + s of the view): access it as a layered 2D image.
        let pc = tr.coerce(arg_at(args, 1)?, &vec(crate::types::ScalarKind::Int, if it.arrayed { 3 } else { 2 }), line)?;
        let p = tr.hoist(&pc, pre, false)?;
        let smp = tr.coerce(&args[2], &INT, line)?.code;
        let layer = if it.arrayed {
            // (A sample past the count of the image is out of it, not a sample of the next layer: -1 is no layer of any image.)
            let smp = tr.hoist(&EV::new(smp, INT), pre, false)?.code;
            format!("select(-1i, {}.z * i32({n_s}) + {smp}, u32({smp}) < {n_s})", p.code)
        } else {
            smp
        };
        let mut p3 = EV::new(
            format!("vec3<i32>({}, {layer})", if it.arrayed { format!("{}.xy", p.code) } else { p.code.clone() }),
            vec(crate::types::ScalarKind::Int, 3),
        );
        if it.arrayed && !bufd {
            // Arrays of more sample slots than array layers (GLTexture.msWrap): slot g at layer g % layers, in the block of
            // columns g / layers (the width d.x apart); the slots of other arrays are all in block 0.
            let g = tr.hoist(&EV::new(layer.clone(), INT), pre, false)?.code;
            let m = tr.hoist(&EV::new(format!("max(i32(textureNumLayers({v})), 1i)"), INT), pre, false)?.code;
            p3 = EV::new(
                format!("vec3<i32>({}.x + i32({d}.x) * ({g} / {m}), {}.y, {g} % {m})", p.code, p.code),
                vec(crate::types::ScalarKind::Int, 3),
            );
        }
        let at = ImageType { ms: false, arrayed: true, dim: SamplerDim::D2, ..it };
        let mut a0 = img.clone();
        a0.ty = GType::Image(at);
        let mut nargs = vec![a0, p3];
        nargs.extend(args.iter().skip(3).cloned());
        return emit_image(tr, name, &nargs, line, pre, res);
    }
    if name == "imageSize" && tr.buffered_image(&v).is_some() {
        let d = format!("_u._w_img[0u/*@img:{v}*/]");
        let i2 = vec(crate::types::ScalarKind::Int, 2);
        let i3 = vec(crate::types::ScalarKind::Int, 3);
        return Ok(Some(match it.dim {
            // Buffer images: the texel count is in z (x / y: the 2D mirror's width and height).
            SamplerDim::Buffer => EV::new(format!("i32({d}.z)"), INT),
            SamplerDim::D1 => {
                if it.arrayed {
                    EV::new(format!("vec2<i32>(i32({d}.x), i32({d}.z))"), i2)
                } else {
                    EV::new(format!("i32({d}.x)"), INT)
                }
            }
            SamplerDim::D3 => EV::new(format!("vec3<i32>({d}.xyz)"), i3),
            SamplerDim::Cube => {
                if it.arrayed {
                    EV::new(format!("vec3<i32>(vec2<i32>({d}.xy), i32({d}.z / 6u))"), i3)
                } else {
                    EV::new(format!("vec2<i32>({d}.xy)"), i2)
                }
            }
            _ => {
                if it.arrayed {
                    EV::new(format!("vec3<i32>({d}.xyz)"), i3)
                } else {
                    EV::new(format!("vec2<i32>({d}.xy)"), i2)
                }
            }
        }));
    }
    if name == "imageSize" && it.dim == SamplerDim::Buffer && tr.vulkan_env() {
        // Texel count from the descriptor's record in the engine's state buffer (`p.w`, like a sampled buffer's).
        return Ok(Some(EV::new(format!("vk_state.smp[0u/*@smp:{v}*/].p.w"), INT)));
    }
    if name == "imageSize" && it.dim == SamplerDim::Buffer {
        // Texel count from the image state record (the texture is a 2D mirror of the buffer).
        tr.use_default_block();
        return Ok(Some(EV::new(format!("i32(_u._w_img[0u/*@img:{v}*/].x)"), INT)));
    }
    if name == "imageSize" {
        let dims = format!("textureDimensions({v})");
        let i2 = vec(crate::types::ScalarKind::Int, 2);
        let i3 = vec(crate::types::ScalarKind::Int, 3);
        let size = match it.dim {
            SamplerDim::D1 | SamplerDim::Buffer => {
                if it.arrayed {
                    EV::new(format!("vec2<i32>(i32({dims}.x), i32(textureNumLayers({v})))"), i2)
                } else {
                    EV::new(format!("i32({dims}.x)"), INT)
                }
            }
            SamplerDim::D3 => EV::new(format!("vec3<i32>({dims})"), i3),
            SamplerDim::Cube => {
                if it.arrayed {
                    EV::new(format!("vec3<i32>(vec2<i32>({dims}), i32(textureNumLayers({v})) / 6i)"), i3)
                } else {
                    EV::new(format!("vec2<i32>({dims})"), i2)
                }
            }
            _ => {
                if it.arrayed {
                    EV::new(format!("vec3<i32>(vec2<i32>({dims}), i32(textureNumLayers({v})))"), i3)
                } else {
                    EV::new(format!("vec2<i32>({dims})"), i2)
                }
            }
        };
        // A null descriptor (Vulkan nullDescriptor) is a stand-in image its record flags: the size is zero.
        if tr.robust_images() {
            let state = format!("vk_state.smp[0u/*@smp:{v}*/]");
            let zero = tr.wgsl_type(&size.ty)?;
            return Ok(Some(EV::new(format!("select({}, {zero}(), ({state}.p.y & 524288) != 0)", size.code), size.ty)));
        }
        return Ok(Some(size));
    }
    if name == "imageSamples" {
        return tr.fail(line, "imageSamples() is not supported");
    }
    let cs: usize = match it.dim {
        SamplerDim::D1 | SamplerDim::Buffer => 1,
        SamplerDim::D3 => 3,
        _ => 2,
    };
    let layered = it.arrayed || it.dim == SamplerDim::Cube;
    let n = cs + if layered { 1 } else { 0 };
    let pc = tr.coerce(arg_at(args, 1)?, &vec(crate::types::ScalarKind::Int, n as u32), line)?;
    let p = tr.hoist(&pc, pre, false)?;
    let coords: String;
    let mut layer = String::new();
    let c = |i: usize| if n == 1 { p.code.clone() } else { format!("{}.{}", p.code, XYZW.get(i).copied().unwrap_or("undefined")) };
    if it.dim == SamplerDim::Buffer {
        coords = format!("vec2<i32>({} % {BUFFER_TEXTURE_WIDTH}i, {} / {BUFFER_TEXTURE_WIDTH}i)", c(0), c(0));
    } else if cs == 1 {
        coords = format!("vec2<i32>({}, 0i)", c(0));
        if layered {
            layer = c(1);
        }
    } else {
        coords = if cs == 2 {
            if n == 2 { p.code.clone() } else { format!("{}.xy", p.code) }
        } else if n == 3 {
            p.code.clone()
        } else {
            format!("{}.xyz", p.code)
        };
        if layered {
            layer = c(cs);
            if it.dim == SamplerDim::Cube && it.arrayed {
                layer = c(2);
            }
        }
    }
    let loc = if !layer.is_empty() { format!("{coords}, {layer}") } else { coords.clone() };
    let buf = tr.buffered_image(&v);
    if let Some(buf) = buf {
        // Storage-buffer backed image (image-codec.ts): state = (width, height, layers, row pitch in bytes | samples).
        let buf_format = buf.borrow().format.clone();
        let dims = format!("_u._w_img[0u/*@img:{v}*/]");
        let ly = if layer.is_empty() { "0i".to_string() } else { layer.clone() };
        let cxy = if cs == 1 && it.dim != SamplerDim::Buffer { format!("vec2<i32>({}, 0i)", c(0)) } else { coords.clone() };
        let vt = vec(it.s.scalar(), 4);
        let sc = match it.s {
            SampledKind::Float => FLOAT,
            SampledKind::Int => INT,
            SampledKind::Uint => UINT,
        };
        let zero = match it.s {
            SampledKind::Float => "0.0f",
            SampledKind::Int => "0i",
            SampledKind::Uint => "0u",
        };
        let to_val = |x: &str| if buf_format == "r32float" { format!("bitcast<u32>({x})") } else { x.to_string() };
        let from_val = |x: &str| if buf_format == "r32float" { format!("bitcast<f32>({x})") } else { x.to_string() };
        // Accesses outside the bound image (or without a valid binding: zero dimensions) read zero and write nothing
        // (GL 4.6 §8.26); the buffer index alone would reach other texels.
        let zc = if cs == 3 { format!("({cxy}).z") } else { ly.clone() };
        let yc = if cs == 1 && it.dim != SamplerDim::Buffer { "0i".to_string() } else { format!("({cxy}).y") };
        // Buffer images: the texel index against the texel count (the mirror's last row is partly past the buffer).
        let inb = if it.dim == SamplerDim::Buffer {
            tr.hoist(&EV::new(format!("(u32({}) < {dims}.z)", c(0)), BOOL), pre, false)?.code
        } else {
            tr.hoist(&EV::new(format!("(all(vec2<u32>(vec2<i32>(({cxy}).x, {yc})) < {dims}.xy) && u32({zc}) < {dims}.z)"), BOOL), pre, false)?.code
        };
        let gd = guard(tr, pre, cs, &it, &layer, &v, &cxy)?;
        let g = format!("({gd} && {inb})");
        if let Some(r) = res.as_deref_mut() {
            *r = g.clone();
        }
        let p3 = format!("vec3<u32>(u32(({cxy}).x), u32({yc}), u32({zc}))");
        if name == "imageLoad" {
            // Invalid accesses read a zero texel of the format (missing alpha reads one).
            let d = image_format_desc(&buf_format);
            let one = match it.s {
                SampledKind::Float => "1.0f",
                SampledKind::Int => "1i",
                SampledKind::Uint => "1u",
            };
            let wv = tr.wgsl_type(&vt)?;
            // (Vulkan: a format-less image is coded in the format of the bound view, so its zero texel is up to the module's
            // `_wiz_` function.)
            let formatless = tr.vulkan_env() && tr.images.iter().any(|i| i.borrow().formatless && i.borrow().wgsl_var == v);
            let z = if formatless {
                format!("_wiz_{v}()")
            } else if d.map(|d| d.bits.len() < 4).unwrap_or(false) {
                format!("{wv}({zero}, {zero}, {zero}, {one})")
            } else {
                format!("{wv}()")
            };
            return Ok(Some(EV::new(format!("select({z}, _wil_{v}({p3}), {inb})"), vt)));
        }
        if name == "imageStore" {
            let data = tr.coerce(arg_at(args, 2)?, &vt, line)?.code;
            pre.push(format!("if ({g}) {{ _wis_{v}({p3}, {data}); }}"));
            return Ok(Some(EV::new("", VOID)));
        }
        // Atomics: r32 formats, one word per texel.
        let ix = tr.fresh("t");
        // (SPIR-V's 64-bit image atomics: a texel is two words. The caller does the operation on them under a lock, and gets the
        // index of the first one and whether the access is valid.)
        // (A texel is two words, but for the 32-bit texels of a pair of halves.)
        let words = if name == "imageTexelWordsSPV" && buf_format != "rg16float" { " * 2u" } else { "" };
        pre.push(format!("let {ix} = (u32({zc}) * {dims}.y + u32({yc})) * (({dims}.w & 0xffffff00u) >> 2u) + u32(({cxy}).x){words} + _w_fz;"));
        if name == "imageTexelWordsSPV" {
            return Ok(Some(EV::new(format!("vec2<u32>({ix}, select(0u, 1u, {g}))"), vec(crate::types::ScalarKind::Uint, 2))));
        }
        let rf = format!("&{v}[{ix}]");
        let op: Option<&str> = match name {
            "imageAtomicAdd" => Some("atomicAdd"),
            "imageAtomicMin" => Some("atomicMin"),
            "imageAtomicMax" => Some("atomicMax"),
            "imageAtomicAnd" => Some("atomicAnd"),
            "imageAtomicOr" => Some("atomicOr"),
            "imageAtomicXor" => Some("atomicXor"),
            "imageAtomicExchange" => Some("atomicExchange"),
            _ => None,
        };
        // An atomic on an uncommitted texel of a sparse texture does nothing and returns 0.
        let guarded = |tr: &mut Translator, pre: &mut Vec<String>, op: String| -> Result<EV> {
            let r = tr.fresh("t");
            let w = tr.fresh("t");
            pre.push(format!("var {r}: {} = {zero};", tr.wgsl_type(&sc)?));
            pre.push(format!("if ({g}) {{ let {w} = {op}; _w_acc = _w_acc | bitcast<u32>({w}); {r} = {}; }}", from_val(&w)));
            Ok(simple_ev(r, sc.clone()))
        };
        // (SPIR-V's OpAtomicLoad: the texel's word, for the float images too.)
        if name == "imageAtomicLoadSPV" {
            return guarded(tr, pre, format!("atomicLoad({rf})")).map(Some);
        }
        if name == "imageAtomicCompSwap" {
            let cmp = to_val(&tr.coerce(arg_at(args, 2)?, &sc, line)?.code);
            let val = to_val(&tr.coerce(arg_at(args, 3)?, &sc, line)?.code);
            return guarded(tr, pre, format!("atomicCompareExchangeWeak({rf}, {cmp}, {val}).old_value")).map(Some);
        }
        let float_op = match name {
            "imageAtomicAdd" if tr.extension_enabled("GL_NV_shader_atomic_float") => Some("{o} + {val}"),
            "imageAtomicMin" if tr.extension_enabled("GL_INTEL_shader_atomic_float_minmax") => Some("min({o}, {val})"),
            "imageAtomicMax" if tr.extension_enabled("GL_INTEL_shader_atomic_float_minmax") => Some("max({o}, {val})"),
            _ => None,
        };
        if let (Some(op), "r32float", 0) = (float_op, buf_format.as_str(), tr.es_version) {
            // Float add, minimum and maximum: a compare-exchange loop on the texel's bits (helper invocations skip it).
            let cv = tr.coerce(arg_at(args, 2)?, &sc, line)?;
            let val = tr.hoist(&cv, pre, false)?.code;
            let r = tr.fresh("t");
            let o = tr.fresh("o");
            let helper = tr.helper_invocation_code()?;
            let hg = helper.as_deref().filter(|h| !h.is_empty()).map(|h| format!(" && !{h}")).unwrap_or_default();
            pre.push(format!("var {r}: f32 = 0.0f;"));
            pre.push(format!("if ({g}{hg}) {{"));
            pre.push(format!("  var {o} = atomicLoad({rf});"));
            pre.push("  loop {".to_string());
            let next = op.replace("{o}", &format!("bitcast<f32>({o})")).replace("{val}", &val);
            pre.push(format!("    let x = atomicCompareExchangeWeak({rf}, {o}, bitcast<u32>({next}));"));
            pre.push("    if (x.exchanged) { break; }".to_string());
            pre.push(format!("    {o} = x.old_value;"));
            pre.push("  }".to_string());
            pre.push(format!("  _w_acc = _w_acc | {o};"));
            pre.push(format!("  {r} = bitcast<f32>({o});"));
            pre.push("}".to_string());
            return Ok(Some(simple_ev(r, sc)));
        }
        if name == "imageAtomicIncWrap" || name == "imageAtomicDecWrap" {
            // Compare-exchange loops (as NVIDIA: IncWrap wraps to 0 once the old value reaches <wrap>, DecWrap to <wrap> from 0
            // or values above it; piglit ext_shader_image_load_store image_functions).
            let cv = tr.coerce(arg_at(args, 2)?, &UINT, line)?;
            let wrap = tr.hoist(&cv, pre, false)?.code;
            let r = tr.fresh("t");
            let o = tr.fresh("o");
            let helper = tr.helper_invocation_code()?;
            let hg = helper.as_deref().filter(|h| !h.is_empty()).map(|h| format!(" && !{h}")).unwrap_or_default();
            let next = if name == "imageAtomicIncWrap" {
                format!("select({o} + 1u, 0u, {o} >= {wrap})")
            } else {
                format!("select({o} - 1u, {wrap}, {o} == 0u || {o} > {wrap})")
            };
            pre.push(format!("var {r}: u32 = 0u;"));
            pre.push(format!("if ({g}{hg}) {{"));
            pre.push(format!("  var {o} = atomicLoad({rf});"));
            pre.push("  loop {".to_string());
            pre.push(format!("    let x = atomicCompareExchangeWeak({rf}, {o}, {next});"));
            pre.push("    if (x.exchanged) { break; }".to_string());
            pre.push(format!("    {o} = x.old_value;"));
            pre.push("  }".to_string());
            pre.push(format!("  _w_acc = _w_acc | {o};"));
            pre.push(format!("  {r} = {o};"));
            pre.push("}".to_string());
            return Ok(Some(simple_ev(r, UINT)));
        }
        if let Some(op) = op {
            if buf_format == "r32float" && name != "imageAtomicExchange" {
                return tr.fail(line, format!("{name} requires an integer image"));
            }
            let val = to_val(&tr.coerce(arg_at(args, 2)?, &sc, line)?.code);
            return guarded(tr, pre, format!("{op}({rf}, {val})")).map(Some);
        }
        return Ok(None);
    }
    if name == "imageLoad" {
        if let Some(r) = res.as_deref_mut() {
            *r = guard(tr, pre, cs, &it, &layer, &v, &coords)?;
        }
        if tr.robust_images() {
            // Outside the image (the embedder's guard) a load reads zeros.
            let gd = guard(tr, pre, cs, &it, &layer, &v, &coords)?;
            let wv = tr.wgsl_type(&vec4_t)?;
            // (A format without alpha reads one there: the zero texel of the format.)
            let alpha = tr.images.iter().find_map(|i| {
                let i = i.borrow();
                (i.wgsl_var == v).then(|| image_format_desc(&i.format).is_some_and(|d| d.bits.len() < 4))
            });
            let one = match it.s {
                SampledKind::Float => "1.0f",
                SampledKind::Int => "1i",
                SampledKind::Uint => "1u",
            };
            let oob = if alpha == Some(true) { format!("{wv}(0, 0, 0, {one})") } else { format!("{wv}()") };
            return Ok(Some(EV::new(format!("select({oob}, textureLoad({v}, {loc}), {gd})"), vec4_t)));
        }
        return Ok(Some(EV::new(format!("textureLoad({v}, {loc})"), vec4_t)));
    }
    if name == "imageStore" {
        let data = tr.coerce(arg_at(args, 2)?, &vec4_t, line)?.code;
        let gd = guard(tr, pre, cs, &it, &layer, &v, &coords)?;
        pre.push(format!("if ({gd}) {{ textureStore({v}, {loc}, {data}); }}"));
        return Ok(Some(EV::new("", VOID)));
    }
    if name.starts_with("imageAtomic") {
        return tr.fail(line, format!("{name}() is not supported (WGSL has no image atomics)"));
    }
    Ok(None)
}
