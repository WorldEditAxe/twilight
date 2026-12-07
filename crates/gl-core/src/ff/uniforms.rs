//! Values of the compatibility GLSL built-in uniforms (GLSL 1.20 section 7.5) from the fixed-function state (port of
//! `src/gl/ff/uniforms.ts`). Programs keep them in their default uniform block (see the linker's
//! `BuiltinUniformLeaf`); the context writes the leaves before a draw when the state changed.

use gl_shader::ff::TexFormatClass;
use gl_shader::linker::BuiltinUniformLeaf;
use gl_shader::types::GType;

use super::math::{invert, multiply, transpose, Mat4};
use super::state::{FFState, Vec4};
use crate::enums::*;

/// Context values the built-in uniforms need besides [`FFState`].
#[derive(Clone, Copy, Debug)]
pub struct BuiltinExtras {
    pub point_size: f64,
    pub point_fade_threshold: f64,
}

/// Derived matrices of one state version.
#[derive(Clone, Debug)]
struct Derived {
    mv: Mat4,
    p: Mat4,
    mvp: Mat4,
    mv_inv: Mat4,
    p_inv: Mat4,
    mvp_inv: Mat4,
    normal: [f64; 9],
    normal_scale: f64,
    tex: Vec<Mat4>,
    tex_inv: Vec<Mat4>,
}

fn mul3(a: Vec4, b: Vec4) -> Vec4 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

/// `Math.min(1, Math.max(0, x))` (NaN stays NaN).
pub(crate) fn clamp01(x: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(0.0).min(1.0)
    }
}

/// `name` is `prefix[N].rest`: `(N, rest)`.
fn indexed<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let r = name.strip_prefix(prefix)?.strip_prefix('[')?;
    let close = r.find(']')?;
    let digits = &r[..close];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let rest = r[close + 1..].strip_prefix('.')?;
    // (A huge index parses as "no such element".)
    Some((digits.parse::<usize>().unwrap_or(usize::MAX), rest))
}

pub struct BuiltinUniforms {
    derived: Option<Derived>,
    derived_version: u64,
    /// Fragment color clamping applies: `gl_TextureEnvColor` and `gl_Fog.color` are clamped to [0, 1]
    /// (ARB_color_buffer_float).
    pub clamp_colors: bool,
}

impl Default for BuiltinUniforms {
    fn default() -> Self {
        Self::new()
    }
}

impl BuiltinUniforms {
    pub fn new() -> Self {
        BuiltinUniforms { derived: None, derived_version: 0, clamp_colors: true }
    }

    fn col(&self, v: Vec4) -> Vec<f64> {
        if self.clamp_colors {
            v.iter().map(|&x| clamp01(x)).collect()
        } else {
            v.to_vec()
        }
    }

    fn refresh(&mut self, ff: &FFState) {
        if self.derived.is_some() && self.derived_version == ff.version {
            return;
        }
        let mv = if ff.sprite.enabled { crate::sgix_sprite::sprite_modelview(ff.modelview.top(), &ff.sprite) } else { *ff.modelview.top() };
        let p = *ff.projection.top();
        let mvp = multiply(&p, &mv);
        let mv_inv = invert(&mv);
        // GL 4.6 compatibility 12.1.1: RESCALE_NORMAL factor 1 / |third row of the inverse's upper 3x3|.
        let normal_scale = 1.0 / super::math::js_hypot(&[mv_inv[2], mv_inv[6], mv_inv[10]]);
        let tex: Vec<Mat4> = ff.tex_units.iter().map(|u| *u.matrix.top()).collect();
        self.derived = Some(Derived {
            mv,
            p,
            mvp,
            mv_inv,
            p_inv: invert(&p),
            mvp_inv: invert(&mvp),
            // gl_NormalMatrix: upper 3x3 of the 4x4 inverse transpose, as Mesa and NVIDIA compute it (equal to the
            // inverse transpose of the upper 3x3 for affine model-view matrices; Piglit built-in-matrix-state checks it).
            normal: [mv_inv[0], mv_inv[4], mv_inv[8], mv_inv[1], mv_inv[5], mv_inv[9], mv_inv[2], mv_inv[6], mv_inv[10]],
            normal_scale: if normal_scale.is_finite() { normal_scale } else { 1.0 },
            tex_inv: tex.iter().map(invert).collect(),
            tex,
        });
        self.derived_version = ff.version;
    }

    /// Value of a matrix built-in (column-major), or `None`.
    fn matrix(&self, base: &str, i: usize) -> Option<Mat4> {
        let d = self.derived.as_ref()?;
        let s = base.strip_prefix("gl_")?;
        let at = s.find("Matrix")?;
        let (what, suffix) = (&s[..at], &s[at + 6..]);
        let (mat, inv) = match what {
            "ModelView" => (d.mv, d.mv_inv),
            "Projection" => (d.p, d.p_inv),
            "ModelViewProjection" => (d.mvp, d.mvp_inv),
            "Texture" => (*d.tex.get(i).or(d.tex.first())?, *d.tex_inv.get(i).or(d.tex_inv.first())?),
            _ => return None,
        };
        Some(match suffix {
            "Inverse" => inv,
            "Transpose" => transpose(&mat),
            "InverseTranspose" => transpose(&inv),
            "" => mat,
            _ => return None,
        })
    }

    /// Light products for face `f` (0 front, 1 back) (GLSL 1.20 section 7.5).
    fn light_product(ff: &FFState, f: usize, i: usize, which: &str) -> Option<Vec<f64>> {
        let m = &ff.materials[f];
        let l = ff.lights.get(i)?;
        let (mv, lv) = match which {
            "ambient" => (m.ambient, l.ambient),
            "diffuse" => (m.diffuse, l.diffuse),
            "specular" => (m.specular, l.specular),
            _ => return None,
        };
        // The alpha is the material's (as Mesa and NVIDIA do; Piglit built-in-uniform-state checks it).
        let mut p = mul3(mv, lv);
        p[3] = mv[3];
        Some(p.to_vec())
    }

    fn scene_color(ff: &FFState, f: usize) -> Vec<f64> {
        let m = &ff.materials[f];
        let a = ff.light_model.ambient;
        vec![m.emission[0] + m.ambient[0] * a[0], m.emission[1] + m.ambient[1] * a[1], m.emission[2] + m.ambient[2] * a[2], m.diffuse[3]]
    }

    /// Values (floats) of one element of a non-matrix built-in leaf, or `None` if unknown.
    fn value(&self, ff: &FFState, name: &str, extras: &BuiltinExtras) -> Option<Vec<f64>> {
        if let Some((i, field)) = indexed(name, "gl_LightSource") {
            let l = ff.lights.get(i)?;
            return match field {
                "ambient" => Some(l.ambient.to_vec()),
                "diffuse" => Some(l.diffuse.to_vec()),
                "specular" => Some(l.specular.to_vec()),
                "position" => Some(l.position.to_vec()),
                "halfVector" => {
                    // Infinite viewer half vector: normalize(normalize(direction to the light) + (0, 0, 1)).
                    let p = l.position;
                    let len = nz(super::math::js_hypot(&[p[0], p[1], p[2]]));
                    let h = [p[0] / len, p[1] / len, p[2] / len + 1.0];
                    let hl = nz(super::math::js_hypot(&h));
                    Some(vec![h[0] / hl, h[1] / hl, h[2] / hl, 1.0])
                }
                "spotDirection" => Some(l.spot_direction.to_vec()),
                "spotExponent" => Some(vec![l.spot_exponent]),
                "spotCutoff" => Some(vec![l.spot_cutoff]),
                "spotCosCutoff" => Some(vec![gl_shader::jsmath::cos((l.spot_cutoff * std::f64::consts::PI) / 180.0)]),
                "constantAttenuation" => Some(vec![l.constant_attenuation]),
                "linearAttenuation" => Some(vec![l.linear_attenuation]),
                "quadraticAttenuation" => Some(vec![l.quadratic_attenuation]),
                _ => None,
            };
        }
        for (prefix, f) in [("gl_FrontMaterial.", 0usize), ("gl_BackMaterial.", 1)] {
            if let Some(field) = name.strip_prefix(prefix) {
                let m = &ff.materials[f];
                return match field {
                    "shininess" => Some(vec![m.shininess]),
                    "ambient" => Some(m.ambient.to_vec()),
                    "diffuse" => Some(m.diffuse.to_vec()),
                    "specular" => Some(m.specular.to_vec()),
                    "emission" => Some(m.emission.to_vec()),
                    _ => None,
                };
            }
        }
        for (prefix, f) in [("gl_FrontLightProduct", 0usize), ("gl_BackLightProduct", 1)] {
            if let Some((i, field)) = indexed(name, prefix) {
                return Self::light_product(ff, f, i, field);
            }
        }
        match name {
            "gl_FrontLightModelProduct.sceneColor" => return Some(Self::scene_color(ff, 0)),
            "gl_BackLightModelProduct.sceneColor" => return Some(Self::scene_color(ff, 1)),
            "gl_LightModel.ambient" => return Some(ff.light_model.ambient.to_vec()),
            "gl_NormalScale" => return Some(vec![self.derived.as_ref()?.normal_scale]),
            _ => {}
        }
        if let Some(field) = name.strip_prefix("gl_Fog.") {
            let f = &ff.fog;
            return match field {
                "color" => Some(self.col(f.color)),
                "density" => Some(vec![f.density]),
                "start" => Some(vec![f.start]),
                "end" => Some(vec![f.end]),
                "scale" => Some(vec![1.0 / (f.end - f.start)]),
                _ => None,
            };
        }
        if let Some(field) = name.strip_prefix("gl_Point.") {
            let p = &ff.point;
            return match field {
                "size" => Some(vec![extras.point_size]),
                "sizeMin" => Some(vec![p.size_min]),
                "sizeMax" => Some(vec![p.size_max]),
                "fadeThresholdSize" => Some(vec![extras.point_fade_threshold]),
                "distanceConstantAttenuation" => Some(vec![p.distance_attenuation[0]]),
                "distanceLinearAttenuation" => Some(vec![p.distance_attenuation[1]]),
                "distanceQuadraticAttenuation" => Some(vec![p.distance_attenuation[2]]),
                _ => None,
            };
        }
        None
    }

    /// Values of element `i` of an array built-in (`gl_ClipPlane[i]`, `gl_TextureEnvColor[i]`, `gl_EyePlaneS[i]`, ...).
    fn array_value(&self, ff: &FFState, base: &str, i: usize) -> Option<Vec<f64>> {
        match base {
            "gl_ClipPlane" => return ff.clip_planes.get(i).map(|p| p.to_vec()),
            "gl_TextureEnvColor" => return ff.tex_units.get(i).map(|u| self.col(u.env.color)),
            _ => {}
        }
        let (eye, rest) = if let Some(r) = base.strip_prefix("gl_EyePlane") {
            (true, r)
        } else {
            (false, base.strip_prefix("gl_ObjectPlane")?)
        };
        let c = ["S", "T", "R", "Q"].iter().position(|&s| s == rest)?;
        let g = &ff.tex_units.get(i)?.gen[c];
        Some(if eye { g.eye_plane } else { g.object_plane }.to_vec())
    }

    /// Writes every built-in leaf of a program's default block into `dv` (its uniform data); returns whether
    /// anything changed.
    pub fn write(&mut self, ff: &FFState, leaves: &[BuiltinUniformLeaf], dv: &mut [u8], extras: &BuiltinExtras) -> bool {
        self.refresh(ff);
        let mut changed = false;
        let mut put = |off: i64, v: f64| {
            if off < 0 || off as usize + 4 > dv.len() {
                return;
            }
            let o = off as usize;
            let f = (v as f32).to_le_bytes();
            if dv[o..o + 4] != f {
                dv[o..o + 4].copy_from_slice(&f);
                changed = true;
            }
        };
        for leaf in leaves {
            if leaf.offset < 0 {
                continue;
            }
            let arr = leaf.name.strip_suffix("[0]");
            let base = arr.unwrap_or(&leaf.name);
            for i in 0..leaf.size.max(0) {
                let off = leaf.offset.saturating_add(i.saturating_mul(leaf.array_stride));
                match &leaf.ty {
                    GType::Matrix(_) => {
                        if base == "gl_NormalMatrix" {
                            if let Some(d) = &self.derived {
                                for c in 0..3i64 {
                                    for r in 0..3i64 {
                                        put(off + c * leaf.matrix_stride + r * 4, d.normal[(c * 3 + r) as usize]);
                                    }
                                }
                            }
                            continue;
                        }
                        let Some(mat) = self.matrix(base, i as usize) else { continue };
                        for c in 0..4i64 {
                            for r in 0..4i64 {
                                put(off + c * leaf.matrix_stride + r * 4, mat[(c * 4 + r) as usize]);
                            }
                        }
                    }
                    ty => {
                        let v = if arr.is_some() { self.array_value(ff, base, i as usize) } else { self.value(ff, &leaf.name, extras) };
                        let Some(v) = v else { continue };
                        let n = if let GType::Vector(_, n) = ty { *n as i64 } else { 1 };
                        for k in 0..n {
                            put(off + k * 4, v.get(k as usize).copied().unwrap_or(0.0));
                        }
                    }
                }
            }
        }
        changed
    }
}

/// `x || 1` of the TS (a zero length counts as 1).
fn nz(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        1.0
    } else {
        x
    }
}

/// Base internal format class of a texture image (internal format enum), `GL_DEPTH_TEXTURE_MODE` applied to depth
/// formats (`texFormatClass`; the class table is GL 4.6 compatibility table 16.1).
pub fn tex_format_class(internal_format: u32, depth_mode: u32) -> TexFormatClass {
    match internal_format {
        GL_ALPHA | GL_ALPHA4 | GL_ALPHA8 | GL_ALPHA12 | GL_ALPHA16 | 0x8a1f | 0x8816 | GL_COMPRESSED_ALPHA => TexFormatClass::A,
        GL_LUMINANCE | GL_LUMINANCE4 | GL_LUMINANCE8 | GL_LUMINANCE12 | GL_LUMINANCE16 | 0x881e | 0x8818 | GL_COMPRESSED_LUMINANCE
        | GL_SLUMINANCE | GL_SLUMINANCE8 => TexFormatClass::L,
        GL_LUMINANCE_ALPHA | GL_LUMINANCE4_ALPHA4 | GL_LUMINANCE6_ALPHA2 | GL_LUMINANCE8_ALPHA8 | GL_LUMINANCE12_ALPHA4
        | GL_LUMINANCE12_ALPHA12 | GL_LUMINANCE16_ALPHA16 | 0x881f | 0x8819 | GL_COMPRESSED_LUMINANCE_ALPHA | GL_SLUMINANCE_ALPHA
        | GL_SLUMINANCE8_ALPHA8 => TexFormatClass::LA,
        GL_INTENSITY | GL_INTENSITY4 | GL_INTENSITY8 | GL_INTENSITY12 | GL_INTENSITY16 | 0x881d | 0x8817 | GL_COMPRESSED_INTENSITY => {
            TexFormatClass::I
        }
        GL_DEPTH_COMPONENT | GL_DEPTH_COMPONENT16 | GL_DEPTH_COMPONENT24 | GL_DEPTH_COMPONENT32 | GL_DEPTH_COMPONENT32F | GL_DEPTH_STENCIL
        | GL_DEPTH24_STENCIL8 | GL_DEPTH32F_STENCIL8 => match depth_mode {
            GL_ALPHA => TexFormatClass::A,
            GL_INTENSITY => TexFormatClass::I,
            GL_RED => TexFormatClass::Rgb,
            _ => TexFormatClass::L,
        },
        GL_RGB | GL_RED | GL_RG | GL_R8 | GL_RG8 | GL_RGB8 | GL_R3_G3_B2 | GL_RGB4 | GL_RGB5 | GL_RGB10 | GL_RGB12 | GL_RGB16 | GL_R16
        | GL_RG16 | GL_R16F | GL_RG16F | GL_RGB16F | GL_R32F | GL_RG32F | GL_RGB32F | GL_R11F_G11F_B10F | GL_RGB9_E5 | GL_SRGB | GL_SRGB8
        | GL_RGB565 | GL_R8_SNORM | GL_RG8_SNORM | GL_RGB8_SNORM | GL_R16_SNORM | GL_RG16_SNORM | GL_RGB16_SNORM | GL_COMPRESSED_RGB
        | GL_COMPRESSED_RED | GL_COMPRESSED_RG | GL_COMPRESSED_SRGB | GL_COMPRESSED_RED_RGTC1 | GL_COMPRESSED_SIGNED_RED_RGTC1
        | GL_COMPRESSED_RG_RGTC2 | GL_COMPRESSED_SIGNED_RG_RGTC2 | GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT | GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT
        | GL_COMPRESSED_RGB8_ETC2 | GL_COMPRESSED_SRGB8_ETC2 | GL_COMPRESSED_R11_EAC | GL_COMPRESSED_SIGNED_R11_EAC | GL_COMPRESSED_RG11_EAC
        | GL_COMPRESSED_SIGNED_RG11_EAC | 0x83f0 | 0x8c4c => TexFormatClass::Rgb,
        _ => TexFormatClass::Rgba,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::math::{scale, translate};

    fn leaf(name: &str, ty: GType, size: i64, offset: i64, stride: i64, mstride: i64) -> BuiltinUniformLeaf {
        BuiltinUniformLeaf { name: name.to_string(), ty, size, offset, array_stride: stride, matrix_stride: mstride }
    }

    fn f32_at(b: &[u8], off: usize) -> f32 {
        f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    #[test]
    fn writes_matrices_vectors_and_arrays() {
        let mut ff = FFState::default();
        ff.modelview.set_top(multiply(&translate(1.0, 2.0, 3.0), &scale(2.0, 2.0, 2.0)));
        ff.fog.color = [2.0, 0.5, -1.0, 1.0];
        ff.clip_planes[1] = [1.0, 2.0, 3.0, 4.0];
        let mat = gl_shader::types::MatrixType { c: 4, r: 4, row_major: false, d: false, h: false };
        let v4 = GType::Vector(gl_shader::types::ScalarKind::Float, 4);
        let leaves = vec![
            leaf("gl_ModelViewMatrix", GType::Matrix(mat), 1, 0, 64, 16),
            leaf("gl_Fog.color", v4.clone(), 1, 64, 16, 0),
            leaf("gl_ClipPlane[0]", v4, 2, 80, 16, 0),
        ];
        let mut data = vec![0u8; 128];
        let mut b = BuiltinUniforms::new();
        let extras = BuiltinExtras { point_size: 1.0, point_fade_threshold: 1.0 };
        assert!(b.write(&ff, &leaves, &mut data, &extras));
        assert_eq!(f32_at(&data, 0), 2.0);
        assert_eq!(f32_at(&data, 12 * 4), 1.0);
        // Fog color is clamped to [0, 1] by default.
        assert_eq!([f32_at(&data, 64), f32_at(&data, 68), f32_at(&data, 72)], [1.0, 0.5, 0.0]);
        assert_eq!(f32_at(&data, 96), 1.0);
        assert_eq!(f32_at(&data, 108), 4.0);
        // Nothing changed: no rewrite.
        assert!(!b.write(&ff, &leaves, &mut data, &extras));
        b.clamp_colors = false;
        assert!(b.write(&ff, &leaves, &mut data, &extras));
        assert_eq!(f32_at(&data, 64), 2.0);
    }

    #[test]
    fn name_parsing_and_classes() {
        assert_eq!(indexed("gl_LightSource[3].ambient", "gl_LightSource"), Some((3, "ambient")));
        assert_eq!(indexed("gl_LightSource[x].ambient", "gl_LightSource"), None);
        assert_eq!(tex_format_class(GL_ALPHA8, GL_LUMINANCE), TexFormatClass::A);
        assert_eq!(tex_format_class(GL_DEPTH_COMPONENT24, GL_INTENSITY), TexFormatClass::I);
        assert_eq!(tex_format_class(GL_DEPTH_COMPONENT24, GL_LUMINANCE), TexFormatClass::L);
        assert_eq!(tex_format_class(GL_RGB8, GL_LUMINANCE), TexFormatClass::Rgb);
        assert_eq!(tex_format_class(GL_RGBA8, GL_LUMINANCE), TexFormatClass::Rgba);
    }
}
