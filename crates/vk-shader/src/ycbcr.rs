//! Y'CbCr conversion (`VK_KHR_sampler_ycbcr_conversion`) in WGSL.
//!
//! A combined image sampler whose (immutable) sampler has a conversion reads the planes of the image with
//! `textureLoad`, reconstructs the chroma of every luma texel (explicitly: the nearest chroma texel, or the bilinear
//! blend of the four around the sample point), filters the reconstructed texels itself, and then expands the range and
//! converts the model. The calls the translated code makes on the combined image (`textureSample`, `textureSampleBias`,
//! `textureSampleLevel`, `textureSampleGrad`; an image with a conversion has one level) are redirected to that function
//! (see [`rewrite_calls`]); the planes after the first are further textures next to the first ([`declare`]).

use std::fmt::Write;

/// How the texels of the image hold the components (the plane textures of `vk-core`'s `ycbcr`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Planes {
    /// One texture whose channels are the components (R, G, B, A) of the format: no subsampling.
    Single,
    /// Y in the first texture; Cb and Cr in the red and green channels of the second.
    Two,
    /// Y, Cb and Cr in the red channel of one texture each.
    Three,
    /// One texture of half the width whose texels are (G0, B, G1, R): two luma texels, Cb and Cr.
    Yuyv,
    /// One texture of half the width whose texels are (B, G0, R, G1).
    Uyvy,
}

impl Planes {
    /// The textures after the first.
    pub fn extra(self) -> usize {
        match self {
            Planes::Two => 1,
            Planes::Three => 2,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Model {
    RgbIdentity,
    YcbcrIdentity,
    Bt601,
    Bt709,
    Bt2020,
}

/// Where a component of the converted color comes from (the conversion's component mapping).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Source {
    Zero,
    One,
    /// The sampled channel: 0 is R (Cr), 1 is G (Y), 2 is B (Cb), 3 is A.
    Channel(u8),
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Conversion {
    pub planes: Planes,
    /// The chroma planes have half the luma width / height.
    pub subsampled: (bool, bool),
    pub model: Model,
    /// ITU narrow range (else full).
    pub narrow: bool,
    /// The bits of a component.
    pub bits: u32,
    /// The components sit in the high bits of 16-bit texels (the 10 and 12 bit formats).
    pub high_bits: bool,
    /// The texture of a single plane has an alpha channel (else its alpha is the 1 the texture gives, which the scale of the
    /// bits leaves alone).
    pub alpha: bool,
    /// The chroma samples are cosited with the even luma samples (else at the midpoint), per axis.
    pub cosited: (bool, bool),
    /// The chroma planes are filtered linearly when reconstructed (else nearest).
    pub chroma_linear: bool,
    /// The chroma is reconstructed at the luma texels before they are filtered (else it is filtered at its own
    /// coordinates, together with the luma). Only a subsampled image has a difference.
    pub explicit: bool,
    /// The luma (and the reconstructed chroma) is filtered linearly (else nearest).
    pub linear: bool,
    /// The sources of R, G, B and A of the converted color.
    pub components: [Source; 4],
    /// The image is an array of layers: the calls take the layer, which the functions keep in a variable of their own.
    pub arrayed: bool,
}

/// The WGSL type of the texture of a plane.
fn texture_type(arrayed: bool) -> &'static str {
    if arrayed {
        "texture_2d_array<f32>"
    } else {
        "texture_2d<f32>"
    }
}

/// Where the textures of the planes after the first are bound, in the group of the first.
pub fn plane_var(var: &str, plane: usize) -> String {
    format!("{var}_p{plane}")
}

fn f(v: f32) -> String {
    format!("{v:?}f")
}

impl Conversion {
    /// The factor that turns a normalized texel of a plane into the value of the component's own bits (a 10 or 12 bit
    /// component in the high bits of 16 is `v * 64 / 65535`, not `v / 1023`).
    fn scale(&self) -> f32 {
        match (self.high_bits, self.bits) {
            (true, 10) => 65535.0 / 65472.0,
            (true, 12) => 65535.0 / 65520.0,
            _ => 1.0,
        }
    }

    fn has_chroma(&self) -> bool {
        !matches!(self.planes, Planes::Single)
    }

    /// The chroma is reconstructed as part of the filtering (the conversion does not force explicit reconstruction).
    fn implicit(&self) -> bool {
        self.has_chroma() && (self.subsampled.0 || self.subsampled.1) && !self.explicit
    }

    /// The body of `{n}_sample` for implicit reconstruction: the luma is filtered at the sample point with the texture
    /// filter, the chroma at the sample point moved into the chroma plane's coordinates with the chroma filter (a nearest
    /// chroma filter may behave as if the chroma samples were at the midpoint, which keeps the texel under the point).
    fn implicit_filter(&self, n: &str, size: &str) -> String {
        let (sx, sy) = self.subsampled;
        let luma = if self.linear {
            format!(
                "let p = q - vec2<f32>(0.5f); let b = floor(p); let t = p - b; let i = i32(b.x); let j = i32(b.y); \
                 let y = mix(mix({n}_y(i, j), {n}_y(i + 1, j), t.x), mix({n}_y(i, j + 1), {n}_y(i + 1, j + 1), t.x), t.y);"
            )
        } else {
            format!("let y = {n}_y(i32(floor(q.x)), i32(floor(q.y)));")
        };
        let axis = |v: &str, sub: bool, cosited: bool| match (sub, cosited && self.chroma_linear) {
            (false, _) => format!("q.{v}"),
            (true, true) => format!("0.5f * (q.{v} + 0.5f)"),
            (true, false) => format!("0.5f * q.{v}"),
        };
        let cq = format!("vec2<f32>({}, {})", axis("x", sx, self.cosited.0), axis("y", sy, self.cosited.1));
        let chroma = |c: u8| {
            if self.chroma_linear {
                format!("{n}_cl({c}i, cq)")
            } else {
                format!("{n}_c({c}i, i32(floor(cq.x)), i32(floor(cq.y)))")
            }
        };
        let comps: Vec<String> = self
            .components
            .iter()
            .map(|s| match s {
                Source::Zero => "0.0f".to_string(),
                Source::One => "1.0f".to_string(),
                Source::Channel(c) => format!("v[{c}]"),
            })
            .collect();
        format!(
            "let q = c * {size}; {luma} let cq = {cq}; let v = vec4<f32>({cr}, y, {cb}, 1.0f); return {n}_cv(vec4<f32>({comps}));",
            cr = chroma(0),
            cb = chroma(2),
            comps = comps.join(", ")
        )
    }

    /// The expression of the component `c` at the luma texel `(i, j)`.
    fn source(&self, n: &str, s: Source) -> String {
        match s {
            Source::Zero => "0.0f".into(),
            Source::One => "1.0f".into(),
            Source::Channel(c) => match (self.planes, c) {
                (Planes::Single, c) => format!("{n}_l0(vec2<i32>(i, j))[{c}]"),
                (_, 3) => "1.0f".into(),
                (Planes::Yuyv, 1) => format!("select({n}_l0(vec2<i32>(i >> 1u, j)).b, {n}_l0(vec2<i32>(i >> 1u, j)).r, (i & 1) == 0)"),
                (Planes::Uyvy, 1) => format!("select({n}_l0(vec2<i32>(i >> 1u, j)).a, {n}_l0(vec2<i32>(i >> 1u, j)).g, (i & 1) == 0)"),
                (_, 1) => format!("{n}_l0(vec2<i32>(i, j)).r"),
                (_, c) => format!("{n}_rc({c}, i, j)"),
            },
        }
    }

    /// The functions that sample the image `n`: `{n}_s` (`textureSample`), `{n}_sb` (bias), `{n}_sl` (level) and `{n}_sg`
    /// (gradients) take the arguments of the calls they replace.
    pub fn functions(&self, n: &str) -> String {
        let mut w = String::new();
        let scale = self.scale();
        let load = |w: &mut String, plane: usize| {
            let t = if plane == 0 { n.to_string() } else { plane_var(n, plane) };
            let mul = match (scale == 1.0, self.alpha || plane > 0) {
                (true, _) => String::new(),
                (false, true) => format!(" * {}", f(scale)),
                (false, false) => format!(" * vec4<f32>({s}, {s}, {s}, 1.0f)", s = f(scale)),
            };
            let layer = if self.arrayed { format!("clamp({n}_layer, 0i, i32(textureNumLayers({t})) - 1i), ") } else { String::new() };
            let _ = writeln!(w, "fn {n}_l{plane}(p: vec2<i32>) -> vec4<f32> {{ return textureLoad({t}, clamp(p, vec2<i32>(0i), vec2<i32>(textureDimensions({t})) - vec2<i32>(1i)), {layer}0i){mul}; }}");
        };
        if self.arrayed {
            let _ = writeln!(w, "var<private> {n}_layer: i32;");
        }
        for plane in 0..=self.planes.extra() {
            load(&mut w, plane);
        }
        if self.has_chroma() {
            // The chroma texel (ci, cj) of the plane(s): component 2 is Cb, 0 is Cr.
            let body = match self.planes {
                Planes::Two => format!("let t = {n}_l1(vec2<i32>(ci, cj)); return select(t.g, t.r, c == 2);"),
                Planes::Three => format!("if (c == 2) {{ return {n}_l1(vec2<i32>(ci, cj)).r; }} return {n}_l2(vec2<i32>(ci, cj)).r;"),
                Planes::Yuyv => format!("let t = {n}_l0(vec2<i32>(ci, cj)); return select(t.a, t.g, c == 2);"),
                Planes::Uyvy => format!("let t = {n}_l0(vec2<i32>(ci, cj)); return select(t.b, t.r, c == 2);"),
                Planes::Single => unreachable!(),
            };
            let _ = writeln!(w, "fn {n}_c(c: i32, ci: i32, cj: i32) -> f32 {{ {body} }}");
            let (sx, sy) = self.subsampled;
            let mut rc = String::new();
            if !self.chroma_linear || (!sx && !sy) {
                // The chroma texel under the luma texel.
                let ci = if sx { "i >> 1u" } else { "i" };
                let cj = if sy { "j >> 1u" } else { "j" };
                let _ = write!(rc, "return {n}_c(c, {ci}, {cj});");
            } else {
                // Bilinear blend of the chroma texels around the luma texel's position: the chroma sample k sits at luma
                // texel 2k (cosited) or between 2k and 2k + 1 (midpoint).
                let axis = |v: &str, sub: bool, cosited: bool| -> (String, String) {
                    if !sub {
                        return (format!("{v}"), "0.0f".into());
                    }
                    let origin = if cosited { "0.5f" } else { "1.0f" };
                    (format!("i32(floor((f32({v}) + 0.5f - {origin}) * 0.5f))"), format!("fract((f32({v}) + 0.5f - {origin}) * 0.5f)"))
                };
                let (bi, fx) = axis("i", sx, self.cosited.0);
                let (bj, fy) = axis("j", sy, self.cosited.1);
                let _ = write!(
                    rc,
                    "let bi = {bi}; let bj = {bj}; let fx = {fx}; let fy = {fy}; \
                     return mix(mix({n}_c(c, bi, bj), {n}_c(c, bi + 1, bj), fx), mix({n}_c(c, bi, bj + 1), {n}_c(c, bi + 1, bj + 1), fx), fy);"
                );
            }
            let _ = writeln!(w, "fn {n}_rc(c: i32, i: i32, j: i32) -> f32 {{ {rc} }}");
        }
        // The components of the texel (i, j), the mapping applied.
        let comps: Vec<String> = self.components.iter().map(|s| self.source(n, *s)).collect();
        let _ = writeln!(w, "fn {n}_px(i: i32, j: i32) -> vec4<f32> {{ return vec4<f32>({}); }}", comps.join(", "));
        let _ = writeln!(w, "fn {n}_cv(v: vec4<f32>) -> vec4<f32> {{ {} }}", self.convert());
        let size = match self.planes {
            Planes::Yuyv | Planes::Uyvy => format!("vec2<f32>(f32(textureDimensions({n}).x) * 2.0f, f32(textureDimensions({n}).y))"),
            _ => format!("vec2<f32>(textureDimensions({n}))"),
        };
        if self.implicit() {
            let _ = writeln!(w, "fn {n}_y(i: i32, j: i32) -> f32 {{ return {}; }}", self.source(n, Source::Channel(1)));
            let _ = writeln!(
                w,
                "fn {n}_cl(c: i32, q: vec2<f32>) -> f32 {{ let p = q - vec2<f32>(0.5f); let b = floor(p); let t = p - b; let i = i32(b.x); let j = i32(b.y); \
                 return mix(mix({n}_c(c, i, j), {n}_c(c, i + 1, j), t.x), mix({n}_c(c, i, j + 1), {n}_c(c, i + 1, j + 1), t.x), t.y); }}"
            );
        }
        let filter = if self.implicit() {
            self.implicit_filter(n, &size)
        } else if self.linear {
            format!(
                "let p = c * {size} - vec2<f32>(0.5f); let b = floor(p); let t = p - b; let i = i32(b.x); let j = i32(b.y); \
                 let top = mix({n}_px(i, j), {n}_px(i + 1, j), t.x); let bot = mix({n}_px(i, j + 1), {n}_px(i + 1, j + 1), t.x); \
                 return {n}_cv(mix(top, bot, t.y));"
            )
        } else {
            format!("let q = c * {size}; let i = i32(floor(q.x)); let j = i32(floor(q.y)); return {n}_cv({n}_px(i, j));")
        };
        let _ = writeln!(w, "fn {n}_sample(c: vec2<f32>) -> vec4<f32> {{ {filter} }}");
        // The size of the image: a packed format's texture is half the width.
        let dims = match self.planes {
            Planes::Yuyv | Planes::Uyvy => "vec2<u32>(textureDimensions(t).x * 2u, textureDimensions(t).y)",
            _ => "textureDimensions(t)",
        };
        // The calls' arguments after the coordinates: the layer of an array comes first, into the variable the loads read.
        let ty = texture_type(self.arrayed);
        let (layer_arg, set_layer) = if self.arrayed { (", a: i32".to_string(), format!("{n}_layer = a; ")) } else { (String::new(), String::new()) };
        let _ = writeln!(w, "fn {n}_dims(t: {ty}) -> vec2<u32> {{ return {dims}; }}");
        let _ = writeln!(w, "fn {n}_dimsl(t: {ty}, l: i32) -> vec2<u32> {{ return {dims}; }}");
        let _ = writeln!(w, "fn {n}_s(t: {ty}, s: sampler, c: vec2<f32>{layer_arg}) -> vec4<f32> {{ {set_layer}return {n}_sample(c); }}");
        let _ = writeln!(w, "fn {n}_sb(t: {ty}, s: sampler, c: vec2<f32>{layer_arg}, b: f32) -> vec4<f32> {{ {set_layer}return {n}_sample(c); }}");
        let _ = writeln!(w, "fn {n}_sl(t: {ty}, s: sampler, c: vec2<f32>{layer_arg}, l: f32) -> vec4<f32> {{ {set_layer}return {n}_sample(c); }}");
        let _ = writeln!(w, "fn {n}_sg(t: {ty}, s: sampler, c: vec2<f32>{layer_arg}, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {{ {set_layer}return {n}_sample(c); }}");
        w
    }

    /// The body of the function that expands the range and converts the model of `v` (R = Cr, G = Y, B = Cb).
    fn convert(&self) -> String {
        if self.model == Model::RgbIdentity {
            return "return v;".into();
        }
        let range = (1u32 << self.bits) as f32 - 1.0;
        let up = (1u32 << self.bits.saturating_sub(8)) as f32;
        let (luma, chroma) = if self.narrow {
            (
                format!("(v.g * {r} - {o}) / {d}", r = f(range), o = f(16.0 * up), d = f(219.0 * up)),
                // (cr, cb)
                format!("(CH * {r} - {o}) / {d}", r = f(range), o = f(128.0 * up), d = f(224.0 * up)),
            )
        } else {
            ("v.g".to_string(), format!("CH - {}", f((1u32 << (self.bits - 1)) as f32 / range)))
        };
        let cr = chroma.replace("CH", "v.r");
        let cb = chroma.replace("CH", "v.b");
        let mut s = format!("let y = {luma}; let cr = {cr}; let cb = {cb}; ");
        match self.model {
            Model::YcbcrIdentity => {
                s.push_str("return vec4<f32>(clamp(cr, -0.5f, 0.5f), clamp(y, 0.0f, 1.0f), clamp(cb, -0.5f, 0.5f), v.a);");
            }
            m => {
                let (kr, kb, gb, gr) = match m {
                    Model::Bt601 => (1.402, 1.772, 0.202008 / 0.587, 0.419198 / 0.587),
                    Model::Bt709 => (1.5748, 1.8556, 0.13397432 / 0.7152, 0.33480248 / 0.7152),
                    _ => (1.4746, 1.8814, 0.11156702 / 0.6780, 0.38737742 / 0.6780),
                };
                let _ = write!(
                    s,
                    "let yc = clamp(y, 0.0f, 1.0f); let crc = clamp(cr, -0.5f, 0.5f); let cbc = clamp(cb, -0.5f, 0.5f); \
                     return vec4<f32>(clamp(vec3<f32>(yc + {kr} * crc, yc - {gb} * cbc - {gr} * crc, yc + {kb} * cbc), vec3<f32>(0.0f), vec3<f32>(1.0f)), v.a);",
                    kr = f(kr),
                    kb = f(kb),
                    gb = f(gb as f32),
                    gr = f(gr as f32)
                );
            }
        }
        s
    }
}

/// The declarations of the textures of the planes after the first of the image `var`, at `slots` in `group`.
pub fn declare(out: &mut String, var: &str, group: u32, slots: &[u32], arrayed: bool) {
    for (i, slot) in slots.iter().enumerate() {
        let _ = writeln!(out, "@group({group}) @binding({slot}) var {}: {};", plane_var(var, i + 1), texture_type(arrayed));
    }
}

/// `body` with the sampling calls on the image `var` redirected to the functions of [`Conversion::functions`].
pub fn rewrite_calls(body: &str, var: &str) -> String {
    let mut out = body.to_string();
    for (call, to) in [("textureSampleBias", "sb"), ("textureSampleLevel", "sl"), ("textureSampleGrad", "sg"), ("textureSample", "s")] {
        out = out.replace(&format!("{call}({var},"), &format!("{var}_{to}({var},"));
    }
    // The size of the image (its one level): the whole image's, not the first texture's.
    out = out.replace(&format!("textureDimensions({var},"), &format!("{var}_dimsl({var},"));
    out = out.replace(&format!("textureDimensions({var})"), &format!("{var}_dims({var})"));
    out.replace(&format!("textureNumLevels({var})"), "1u")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversion(planes: Planes) -> Conversion {
        Conversion {
            planes,
            subsampled: (true, true),
            model: Model::Bt709,
            narrow: true,
            bits: 8,
            high_bits: false,
            alpha: true,
            cosited: (false, false),
            chroma_linear: false,
            explicit: true,
            linear: false,
            components: [Source::Channel(0), Source::Channel(1), Source::Channel(2), Source::Channel(3)],
            arrayed: false,
        }
    }

    #[test]
    fn calls_on_the_image_are_redirected_and_others_are_not() {
        let body = "a = textureSampleBias(tex_t, tex_s, c, 0.0f); b = textureSample(other_t, other_s, c); d = textureSampleLevel(tex_t, tex_s, c, 1.0f);";
        let r = rewrite_calls(body, "tex_t");
        assert!(r.contains("tex_t_sb(tex_t, tex_s, c, 0.0f)"), "{r}");
        assert!(r.contains("tex_t_sl(tex_t,"), "{r}");
        assert!(r.contains("textureSample(other_t,"), "{r}");
    }

    #[test]
    fn the_size_of_a_converted_image_is_the_whole_images() {
        let body = "a = textureDimensions(tex_t); b = textureDimensions(tex_t, 0i); c = textureDimensions(other_t); n = textureNumLevels(tex_t);";
        let r = rewrite_calls(body, "tex_t");
        assert!(r.contains("tex_t_dims(tex_t)") && r.contains("tex_t_dimsl(tex_t, 0i)"), "{r}");
        assert!(r.contains("textureDimensions(other_t)") && r.contains("n = 1u;"), "{r}");
        // A packed format's texture is half the width: the size doubles it.
        let packed = conversion(Planes::Yuyv).functions("t");
        assert!(packed.contains("fn t_dims(t: texture_2d<f32>) -> vec2<u32> { return vec2<u32>(textureDimensions(t).x * 2u"), "{packed}");
        assert!(conversion(Planes::Three).functions("t").contains("fn t_dims(t: texture_2d<f32>) -> vec2<u32> { return textureDimensions(t); }"));
    }

    #[test]
    fn three_planes_declare_their_textures_and_read_cb_from_the_second() {
        let w = conversion(Planes::Three).functions("t");
        assert!(w.contains("textureLoad(t_p1,"), "{w}");
        assert!(w.contains("textureLoad(t_p2,"), "{w}");
        assert!(w.contains("fn t_c(c: i32, ci: i32, cj: i32)"), "{w}");
        assert!(w.contains("if (c == 2) { return t_l1("), "{w}");
        let mut d = String::new();
        declare(&mut d, "t", 1, &[4, 5], false);
        assert_eq!(d, "@group(1) @binding(4) var t_p1: texture_2d<f32>;\n@group(1) @binding(5) var t_p2: texture_2d<f32>;\n");
    }

    #[test]
    fn linear_chroma_places_samples_by_their_location() {
        let mut c = conversion(Planes::Two);
        c.chroma_linear = true;
        c.cosited = (true, false);
        let w = c.functions("t");
        // Cosited along x: the chroma sample k is at luma 2k, so the blend runs from (i + 0.5 - 0.5) / 2; at the midpoint of y
        // from (j + 0.5 - 1) / 2.
        assert!(w.contains("floor((f32(i) + 0.5f - 0.5f) * 0.5f)"), "{w}");
        assert!(w.contains("floor((f32(j) + 0.5f - 1.0f) * 0.5f)"), "{w}");
    }

    #[test]
    fn implicit_reconstruction_filters_the_chroma_at_its_own_coordinates() {
        let mut c = conversion(Planes::Two);
        c.explicit = false;
        c.linear = true;
        c.chroma_linear = true;
        c.cosited = (true, false);
        let w = c.functions("t");
        // Cosited along x: 0.5 * (u + 0.5); at the midpoint of y: 0.5 * v. The chroma is blended by `t_cl`, the luma by `t_y`.
        assert!(w.contains("let cq = vec2<f32>(0.5f * (q.x + 0.5f), 0.5f * q.y);"), "{w}");
        assert!(w.contains("fn t_cl(c: i32, q: vec2<f32>) -> f32"), "{w}");
        assert!(w.contains("fn t_y(i: i32, j: i32) -> f32 { return t_l0(vec2<i32>(i, j)).r; }"), "{w}");
        assert!(w.contains("let v = vec4<f32>(t_cl(0i, cq), y, t_cl(2i, cq), 1.0f);"), "{w}");
        // A nearest chroma filter keeps the texel under the point (as if the samples were at the midpoint).
        c.chroma_linear = false;
        let w = c.functions("t");
        assert!(w.contains("let cq = vec2<f32>(0.5f * q.x, 0.5f * q.y);"), "{w}");
        assert!(w.contains("t_c(0i, i32(floor(cq.x)), i32(floor(cq.y)))"), "{w}");
        // Forced explicit reconstruction (or an image without subsampling) keeps the reconstruct-then-filter path.
        c.explicit = true;
        assert!(!c.functions("t").contains("fn t_cl("));
    }

    #[test]
    fn an_array_keeps_its_layer_in_a_variable_the_loads_read() {
        let mut c = conversion(Planes::Two);
        c.arrayed = true;
        let w = c.functions("t");
        assert!(w.contains("var<private> t_layer: i32;"), "{w}");
        assert!(w.contains("textureLoad(t_p1, clamp(p, vec2<i32>(0i), vec2<i32>(textureDimensions(t_p1)) - vec2<i32>(1i)), clamp(t_layer, 0i, i32(textureNumLayers(t_p1)) - 1i), 0i)"), "{w}");
        assert!(w.contains("fn t_s(t: texture_2d_array<f32>, s: sampler, c: vec2<f32>, a: i32) -> vec4<f32> { t_layer = a; return t_sample(c); }"), "{w}");
        assert!(w.contains("fn t_sg(t: texture_2d_array<f32>, s: sampler, c: vec2<f32>, a: i32, dx: vec2<f32>, dy: vec2<f32>)"), "{w}");
        let mut d = String::new();
        declare(&mut d, "t", 1, &[4], true);
        assert_eq!(d, "@group(1) @binding(4) var t_p1: texture_2d_array<f32>;\n");
        // A plain image has no layer.
        assert!(!conversion(Planes::Two).functions("t").contains("t_layer"));
    }

    #[test]
    fn packed_formats_take_luma_by_the_parity_of_the_texel() {
        let w = conversion(Planes::Yuyv).functions("t");
        assert!(w.contains("select(t_l0(vec2<i32>(i >> 1u, j)).b, t_l0(vec2<i32>(i >> 1u, j)).r, (i & 1) == 0)"), "{w}");
        assert!(w.contains("f32(textureDimensions(t).x) * 2.0f"), "{w}");
    }

    #[test]
    fn ten_bit_planes_are_scaled_to_their_own_bits() {
        let mut c = conversion(Planes::Three);
        c.bits = 10;
        c.high_bits = true;
        let w = c.functions("t");
        assert!(w.contains(&format!("* {}", f(65535.0 / 65472.0))), "{w}");
    }

    #[test]
    fn the_scale_of_the_bits_leaves_the_alpha_of_a_texture_without_one() {
        let mut c = conversion(Planes::Single);
        c.bits = 10;
        c.high_bits = true;
        c.alpha = false;
        let w = c.functions("t");
        let s = f(65535.0 / 65472.0);
        assert!(w.contains(&format!("* vec4<f32>({s}, {s}, {s}, 1.0f)")), "{w}");
        c.alpha = true;
        assert!(c.functions("t").contains(&format!("{{ return textureLoad(t, clamp(p, vec2<i32>(0i), vec2<i32>(textureDimensions(t)) - vec2<i32>(1i)), 0i) * {s}; }}")));
    }

    #[test]
    fn the_identity_model_returns_the_texel() {
        let mut c = conversion(Planes::Single);
        c.model = Model::RgbIdentity;
        let w = c.functions("t");
        assert!(w.contains("fn t_cv(v: vec4<f32>) -> vec4<f32> { return v; }"), "{w}");
    }

    #[test]
    fn a_component_mapping_picks_or_replaces_channels() {
        let mut c = conversion(Planes::Single);
        c.components = [Source::Channel(2), Source::One, Source::Zero, Source::Channel(3)];
        let w = c.functions("t");
        assert!(w.contains("return vec4<f32>(t_l0(vec2<i32>(i, j))[2], 1.0f, 0.0f, t_l0(vec2<i32>(i, j))[3]);"), "{w}");
    }
}
