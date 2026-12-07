//! Vertex pulling: attribute format decoding and the WGSL decode helpers. Ports `src/glsl/pulling/decode.ts`.
use super::config::PullAttrib;

// GL enums (src/gl/constants.ts).
pub const GL_BYTE: u32 = 0x1400;
pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
pub const GL_SHORT: u32 = 0x1402;
pub const GL_UNSIGNED_SHORT: u32 = 0x1403;
pub const GL_INT: u32 = 0x1404;
pub const GL_UNSIGNED_INT: u32 = 0x1405;
pub const GL_FLOAT: u32 = 0x1406;
pub const GL_DOUBLE: u32 = 0x140A;
pub const GL_HALF_FLOAT: u32 = 0x140B;
pub const GL_FIXED: u32 = 0x140C;
pub const GL_BGRA: u32 = 0x80E1;
/// Not an OpenGL attribute size: three components stored blue, green, red (Vulkan's `B8G8R8` formats).
pub const GL_BGR: u32 = 0x80E0;
/// Not an OpenGL enum: the type of normalized unsigned bytes whose first three components (not the alpha) are sRGB-encoded and read
/// as linear values (Vulkan's sRGB vertex formats of a device with `VK_KHR_maintenance10`).
pub const PULL_SRGB8: u32 = 0x7F00_0001;
pub const GL_INT_2_10_10_10_REV: u32 = 0x8D9F;
pub const GL_UNSIGNED_INT_2_10_10_10_REV: u32 = 0x8368;
pub const GL_UNSIGNED_INT_10F_11F_11F_REV: u32 = 0x8C3B;

pub fn type_size(ty: u32) -> u32 {
    match ty {
        GL_BYTE | GL_UNSIGNED_BYTE | PULL_SRGB8 => 1,
        GL_SHORT | GL_UNSIGNED_SHORT | GL_HALF_FLOAT => 2,
        GL_DOUBLE => 8,
        _ => 4,
    }
}

/// The bytes an attribute takes from its vertex: a packed 32-bit word, else its components of the type.
pub fn attrib_bytes(a: &PullAttrib) -> u32 {
    if a.ty == GL_INT_2_10_10_10_REV || a.ty == GL_UNSIGNED_INT_2_10_10_10_REV || a.ty == GL_UNSIGNED_INT_10F_11F_11F_REV {
        return 4;
    }
    (match a.size {
        GL_BGRA => 4,
        GL_BGR => 3,
        n => n,
    }) * type_size(a.ty)
}

/// Result of [`decode_attrib`]: the code and its scalar type ('f32' | 'i32' | 'u32').
pub struct Decoded {
    pub code: String,
    pub scalar: &'static str,
}

/// WGSL expression yielding vec4<T> (T = f32, i32 or u32) for an attribute at byte address `addr`.
pub fn decode_attrib(a: &PullAttrib, rd: &dyn Fn(&str) -> String, addr: &str) -> Decoded {
    let bgra = a.size == GL_BGRA;
    // (The blue-first orders swap the first and the third component.)
    let swapped = bgra || a.size == GL_BGR;
    let n = match a.size {
        GL_BGRA => 4,
        GL_BGR => 3,
        n => n,
    };
    let cs = type_size(a.ty);
    let at = |c: u32| if c == 0 { addr.to_string() } else { format!("({addr} + {}u)", c * cs) };
    let mut comps: Vec<String> = Vec::new();
    let mut scalar: &'static str = "f32";
    let norm = a.normalized && !a.integer;
    let packed = a.ty == GL_INT_2_10_10_10_REV || a.ty == GL_UNSIGNED_INT_2_10_10_10_REV || a.ty == GL_UNSIGNED_INT_10F_11F_11F_REV;
    if packed {
        let w = rd(addr);
        if a.ty == GL_UNSIGNED_INT_10F_11F_11F_REV {
            return Decoded { code: format!("vec4<f32>(_w_r11g11b10({w}), 1.0f)"), scalar: "f32" };
        }
        let signed = a.ty == GL_INT_2_10_10_10_REV;
        let bits = [10u32, 10, 10, 2];
        let shifts = [0u32, 10, 20, 30];
        for c in 0..4 {
            let b = bits[c];
            if signed {
                let v = format!("(bitcast<i32>({w} << {}u) >> {}u)", 32 - b - shifts[c], 32 - b);
                comps.push(if norm {
                    format!("max(f32({v}) / {}.0f, -1.0f)", (1u32 << (b - 1)) - 1)
                } else if a.integer {
                    v
                } else {
                    format!("f32({v})")
                });
            } else {
                let v = format!("(({w} >> {}u) & {}u)", shifts[c], (1u32 << b) - 1);
                comps.push(if norm {
                    format!("(f32({v}) / {}.0f)", (1u32 << b) - 1)
                } else if a.integer {
                    v
                } else {
                    format!("f32({v})")
                });
            }
        }
        scalar = if a.integer { if signed { "i32" } else { "u32" } } else { "f32" };
        if swapped {
            comps.swap(0, 2);
        }
        return Decoded { code: format!("vec4<{scalar}>({})", comps.join(", ")), scalar };
    }
    for c in 0..n {
        let p = at(c);
        let v: String = match a.ty {
            GL_FLOAT => format!("bitcast<f32>({})", rd(&p)),
            GL_HALF_FLOAT => format!("unpack2x16float({} & 0xffffu).x", rd(&p)),
            GL_DOUBLE => format!("_w_f64({}, {})", rd(&p), rd(&format!("({p} + 4u)"))),
            GL_FIXED => format!("(f32(bitcast<i32>({})) / 65536.0f)", rd(&p)),
            GL_UNSIGNED_BYTE => {
                let u = format!("({} & 0xffu)", rd(&p));
                if a.integer { u } else if norm { format!("(f32({u}) / 255.0f)") } else { format!("f32({u})") }
            }
            PULL_SRGB8 => {
                let u = format!("(f32({} & 0xffu) / 255.0f)", rd(&p));
                if c < 3 { format!("_w_srgb({u})") } else { u }
            }
            GL_BYTE => {
                let i = format!("(bitcast<i32>({} << 24u) >> 24u)", rd(&p));
                if a.integer { i } else if norm { format!("max(f32({i}) / 127.0f, -1.0f)") } else { format!("f32({i})") }
            }
            GL_UNSIGNED_SHORT => {
                let u = format!("({} & 0xffffu)", rd(&p));
                if a.integer { u } else if norm { format!("(f32({u}) / 65535.0f)") } else { format!("f32({u})") }
            }
            GL_SHORT => {
                let i = format!("(bitcast<i32>({} << 16u) >> 16u)", rd(&p));
                if a.integer { i } else if norm { format!("max(f32({i}) / 32767.0f, -1.0f)") } else { format!("f32({i})") }
            }
            GL_UNSIGNED_INT => {
                let u = rd(&p);
                if a.integer { u } else if norm { format!("(f32({u}) / 4294967295.0f)") } else { format!("f32({u})") }
            }
            GL_INT => {
                let i = format!("bitcast<i32>({})", rd(&p));
                if a.integer { i } else if norm { format!("max(f32({i}) / 2147483647.0f, -1.0f)") } else { format!("f32({i})") }
            }
            _ => "0.0f".to_string(),
        };
        comps.push(v);
    }
    if a.integer {
        scalar = if a.ty == GL_BYTE || a.ty == GL_SHORT || a.ty == GL_INT { "i32" } else { "u32" };
    }
    let zero = match scalar { "f32" => "0.0f", "i32" => "0i", _ => "0u" };
    let one = match scalar { "f32" => "1.0f", "i32" => "1i", _ => "1u" };
    while comps.len() < 4 {
        comps.push(if comps.len() == 3 { one } else { zero }.to_string());
    }
    if swapped {
        comps.swap(0, 2);
    }
    Decoded { code: format!("vec4<{scalar}>({})", comps.join(", ")), scalar }
}

pub const PULL_HELPERS: &str = r#"fn _w_f64(lo: u32, hi: u32) -> f32 {
  let sign = hi & 0x80000000u;
  let e = (hi >> 20u) & 0x7ffu;
  let m = ((hi & 0xfffffu) << 3u) | (lo >> 29u);
  if (e == 0u) { return bitcast<f32>(sign); }
  if (e == 0x7ffu) { return bitcast<f32>(sign | 0x7f800000u | select(0u, 0x400000u, m != 0u)); }
  let e32 = i32(e) - 896;
  if (e32 >= 255) { return bitcast<f32>(sign | 0x7f800000u); }
  if (e32 <= 0) { return bitcast<f32>(sign); }
  return bitcast<f32>(sign | (u32(e32) << 23u) | m);
}
fn _w_uf(v: u32, mb: u32) -> f32 {
  let e = v >> mb;
  let m = f32(v & ((1u << mb) - 1u)) / f32(1u << mb);
  if (e == 0u) { return m * exp2(-14.0f); }
  if (e == 31u) { return 65504.0f; }
  return exp2(f32(e) - 15.0f) * (1.0f + m);
}
fn _w_r11g11b10(w: u32) -> vec3<f32> {
  return vec3<f32>(_w_uf(w & 0x7ffu, 6u), _w_uf((w >> 11u) & 0x7ffu, 6u), _w_uf(w >> 22u, 5u));
}
fn _w_srgb(x: f32) -> f32 {
  return select(pow((x + 0.055f) / 1.055f, 2.4f), x / 12.92f, x <= 0.04045f);
}"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pulling::config::PullConstKind;

    fn attrib(ty: u32, size: u32, normalized: bool, integer: bool) -> PullAttrib {
        PullAttrib { location: 0, constant: false, const_kind: PullConstKind::Float, slot: 0, ty, size, normalized, integer }
    }

    fn decode(a: &PullAttrib) -> String {
        decode_attrib(a, &|e: &str| format!("rd({e})"), "a").code
    }

    #[test]
    fn three_bytes_stored_blue_first_come_out_red_first() {
        let a = attrib(GL_UNSIGNED_BYTE, GL_BGR, false, false);
        assert_eq!(attrib_bytes(&a), 3);
        assert_eq!(decode(&a), "vec4<f32>(f32((rd((a + 2u)) & 0xffu)), f32((rd((a + 1u)) & 0xffu)), f32((rd(a) & 0xffu)), 1.0f)");
        // The integer ones fill the alpha with an integer one.
        let sint = attrib(GL_BYTE, GL_BGR, false, true);
        assert!(decode(&sint).starts_with("vec4<i32>((bitcast<i32>(rd((a + 2u)) << 24u) >> 24u), "), "{}", decode(&sint));
        assert!(decode(&sint).ends_with(", 1i)"));
    }

    #[test]
    fn srgb_bytes_are_linearized_but_for_the_alpha() {
        let four = attrib(PULL_SRGB8, GL_BGRA, true, false);
        assert_eq!(attrib_bytes(&four), 4);
        let code = decode(&four);
        assert_eq!(code.matches("_w_srgb(").count(), 3, "{code}");
        // The alpha is the last component, read from the fourth byte as it is.
        assert!(code.ends_with(", (f32(rd((a + 3u)) & 0xffu) / 255.0f))"), "{code}");
        assert!(code.starts_with("vec4<f32>(_w_srgb((f32(rd((a + 2u)) & 0xffu) / 255.0f)), "), "{code}");
        // One component: the red one is linearized, the rest is the default.
        let one = decode(&attrib(PULL_SRGB8, 1, true, false));
        assert_eq!(one, "vec4<f32>(_w_srgb((f32(rd(a) & 0xffu) / 255.0f)), 0.0f, 0.0f, 1.0f)");
        assert!(PULL_HELPERS.contains("fn _w_srgb(x: f32) -> f32"));
    }
}
