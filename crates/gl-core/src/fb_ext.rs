//! Framebuffer and draw extensions with logic of their own: NV_draw_texture.

use crate::compat::internal_draw::InternalDrawExtra;
use crate::draw::DrawOpts;
use crate::enums::*;
use crate::textures::MAX_TEXTURE_UNITS;
use crate::types::{GLenum, GLint};
use crate::{Context, GlError, GlResult};

/// The `glDrawTextureNV` rectangle: the corners in order (x0, y0), (x0, y1), (x1, y1), (x1, y0) with their texture
/// coordinates, as a triangle strip. The corner of each strip vertex is picked by the two bits of its index.
const DRAW_TEXTURE_VS: &str = r#"#version 460 core
uniform vec4 uRect;
uniform vec4 uST;
uniform float uZ;
uniform vec2 uFb;
out vec2 vST;
void main() {
  bool hx = (gl_VertexID & 1) != 0;
  bool hy = (gl_VertexID & 2) != 0;
  vec2 c = vec2(hx ? uRect.z : uRect.x, hy ? uRect.w : uRect.y);
  vST = vec2(hx ? uST.z : uST.x, hy ? uST.w : uST.y);
  gl_Position = vec4(c / uFb * 2.0 - 1.0, uZ * 2.0 - 1.0, 1.0);
}"#;

/// The fragments take the texel of the sampler (no fragment shader or fixed-function texturing applies).
fn draw_texture_fs(rect: bool) -> String {
    let (sampler, ty) = if rect { ("uTex", "sampler2DRect") } else { ("uTex", "sampler2D") };
    format!(
        "#version 460 core\nuniform {ty} {sampler};\nin vec2 vST;\nlayout(location = 0) out vec4 oColor[8];\nvoid main() {{\n  vec4 c = texture({sampler}, vST);\n  for (int i = 0; i < 8; i++) oColor[i] = c;\n}}"
    )
}

impl Context {
    /// `glExtGetTexturesQCOM`: the names of the existing texture objects, in name order.
    pub fn ext_texture_names(&self) -> Vec<u32> {
        self.share.lock().textures.iter().map(|(n, _)| n).collect()
    }

    /// `glExtGetBuffersQCOM`: the names of the existing buffer objects, in name order.
    pub fn ext_buffer_names(&self) -> Vec<u32> {
        self.share.lock().buffers.iter().map(|(n, _)| n).collect()
    }

    /// `glExtGetRenderbuffersQCOM`: the names of the existing renderbuffer objects, in name order.
    pub fn ext_renderbuffer_names(&self) -> Vec<u32> {
        self.share.lock().renderbuffers.iter().map(|(n, _)| n).collect()
    }

    /// `glExtGetFramebuffersQCOM`: the names of the existing framebuffer objects, in name order.
    pub fn ext_framebuffer_names(&self) -> Vec<u32> {
        self.framebuffers.objects.iter().map(|(n, _)| n).collect()
    }

    /// The texture bound to `target` in the active unit (`glExtGetTexSubImageQCOM` reads it); `GL_INVALID_ENUM` when
    /// `target` is no texture target or nothing is bound.
    pub fn ext_bound_texture(&self, target: GLenum) -> GlResult<u32> {
        match self.textures.bound_name(self.textures.active, target) {
            0 => Err(GlError::invalid_enum("glExtGetTexSubImageQCOM: no texture bound to the target")),
            name => Ok(name),
        }
    }

    /// `glExtGetBufferPointervQCOM`: the mapping pointer of the buffer bound to `target` (`GL_ARRAY_BUFFER` or
    /// `GL_ELEMENT_ARRAY_BUFFER`), null when it is not mapped.
    pub fn ext_buffer_pointer(&mut self, target: GLenum) -> GlResult<*mut u8> {
        if target != GL_ARRAY_BUFFER && target != GL_ELEMENT_ARRAY_BUFFER {
            return Err(GlError::invalid_enum("glExtGetBufferPointervQCOM: invalid target"));
        }
        self.buffer_pointer(crate::buffers::BufRef::Target(target), GL_BUFFER_MAP_POINTER)
    }

    /// `glExtGetTexLevelParameterivQCOM`: a level parameter of texture `texture` (the QCOM tokens of the texture's
    /// width, height, depth, internal format, target, level count, and whether the object and the level exist).
    /// The format and type tokens are not supported (their values are not derivable from the engine's formats).
    pub fn ext_tex_level_parameter(&mut self, texture: u32, face: GLenum, level: i32, pname: GLenum) -> GlResult<i32> {
        const CMD: &str = "glExtGetTexLevelParameterivQCOM";
        let (target, levels, has_level) = {
            let t = self.share.lock();
            let tex = t.textures.get(texture).ok_or_else(|| GlError::invalid_value(format!("{CMD}: not a texture object")))?;
            (tex.target, tex.levels, level >= 0 && tex.level_info(level as u32).is_some())
        };
        if target == 0 {
            return Err(GlError::invalid_enum(format!("{CMD}: texture has no target")));
        }
        if target == GL_TEXTURE_CUBE_MAP && !(GL_TEXTURE_CUBE_MAP_POSITIVE_X..=GL_TEXTURE_CUBE_MAP_NEGATIVE_Z).contains(&face) {
            return Err(GlError::invalid_value(format!("{CMD}: face is not a cube map face")));
        }
        if level < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: negative level")));
        }
        let std = match pname {
            GL_TEXTURE_OBJECT_VALID_QCOM => return Ok(1),
            GL_TEXTURE_TARGET_QCOM => return Ok(target as i32),
            GL_TEXTURE_NUM_LEVELS_QCOM => return Ok(levels as i32),
            GL_TEXTURE_IMAGE_VALID_QCOM => return Ok(i32::from(has_level)),
            GL_TEXTURE_WIDTH_QCOM => GL_TEXTURE_WIDTH,
            GL_TEXTURE_HEIGHT_QCOM => GL_TEXTURE_HEIGHT,
            GL_TEXTURE_DEPTH_QCOM => GL_TEXTURE_DEPTH,
            GL_TEXTURE_INTERNAL_FORMAT_QCOM => GL_TEXTURE_INTERNAL_FORMAT,
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        };
        let v = self.get_tex_level_parameter(crate::textures::TexRef::Named(texture), level, std)?;
        Ok(match v.as_slice().first() {
            Some(crate::query::Value::Int(i)) => *i as i32,
            Some(crate::query::Value::Enum(e)) => *e as i32,
            _ => 0,
        })
    }

    /// `glBlendParameteriNV` (NV_blend_equation_advanced): `GL_BLEND_OVERLAP_NV` selects the overlap weights of the
    /// advanced equations. `GL_BLEND_PREMULTIPLIED_SRC_NV` selects whether the source color is premultiplied; FALSE
    /// multiplies it by its alpha before the composite.
    pub fn blend_parameteri(&mut self, pname: GLenum, value: GLint) -> GlResult<()> {
        const CMD: &str = "glBlendParameteriNV";
        match pname {
            GL_BLEND_OVERLAP_NV => match value as GLenum {
                GL_UNCORRELATED_NV | GL_DISJOINT_NV | GL_CONJOINT_NV if value >= 0 => {
                    self.state.frag.blend_overlap = value as GLenum;
                    Ok(())
                }
                _ => Err(GlError::invalid_enum(format!("{CMD}: invalid overlap mode"))),
            },
            GL_BLEND_PREMULTIPLIED_SRC_NV => match value {
                1 => {
                    self.state.frag.blend_premultiplied = true;
                    Ok(())
                }
                0 => {
                    self.state.frag.blend_premultiplied = false;
                    Ok(())
                }
                _ => Err(GlError::invalid_enum(format!("{CMD}: the value is not a boolean"))),
            },
            _ => Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
    }

    /// `glDrawTextureNV` (NV_draw_texture, compatibility profile): the screen-aligned rectangle (`x0`, `y0`)-(`x1`, `y1`)
    /// at window depth `z`, filled with `texture` sampled through `sampler` (0: the texture's own parameters) at the
    /// coordinates interpolated from (`s0`, `t0`) to (`s1`, `t1`). The fragments go through the per-fragment operations
    /// (blending, depth, stencil, scissor, sample mask), not through fragment shaders or fixed-function texturing.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_texture_nv(&mut self, texture: u32, sampler: u32, x0: f32, y0: f32, x1: f32, y1: f32, z: f32, s0: f32, t0: f32, s1: f32, t1: f32) -> GlResult<()> {
        const CMD: &str = "glDrawTextureNV";
        self.compat_only(CMD)?;
        let (target, compare_ref) = {
            let t = self.share.lock();
            let tex = t.textures.get(texture).ok_or_else(|| GlError::invalid_value(format!("{CMD}: texture is not a texture object")))?;
            if !matches!(tex.target, GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE) {
                return Err(GlError::invalid_operation(format!("{CMD}: texture is neither TEXTURE_2D nor TEXTURE_RECTANGLE")));
            }
            if sampler == 0 {
                (tex.target, tex.params.compare_mode == GL_COMPARE_REF_TO_TEXTURE)
            } else {
                let s = t.samplers.get(sampler).ok_or_else(|| GlError::invalid_value(format!("{CMD}: sampler is neither zero nor a sampler object")))?;
                (tex.target, s.params.compare_mode == GL_COMPARE_REF_TO_TEXTURE)
            }
        };
        if compare_ref {
            return Err(GlError::invalid_operation(format!("{CMD}: the texture compare mode is COMPARE_REF_TO_TEXTURE")));
        }
        if !self.share.lock().textures.get(texture).is_some_and(|tex| tex.is_complete(&tex.params)) {
            return Err(GlError::invalid_operation(format!("{CMD}: texture is not complete")));
        }
        // RASTERIZER_DISCARD ignores the command (after its errors).
        if self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
            return Ok(());
        }
        let rect = target == GL_TEXTURE_RECTANGLE;
        let fs = draw_texture_fs(rect);
        let unit = MAX_TEXTURE_UNITS - 1;
        let key = if rect { "NV_draw_texture:rect" } else { "NV_draw_texture:2d" };
        let prog = self.internal_program(key, DRAW_TEXTURE_VS, &fs, &[("uTex", unit as i32)]).map_err(|e| GlError::invalid_operation(format!("{CMD}: {e}")))?;
        let saved_rect = self.textures.bound_name(unit, GL_TEXTURE_RECTANGLE);
        let r = self.with_internal_draw(prog, &[texture], &InternalDrawExtra::default(), |c, fw, fh| {
            c.textures.set_sampler(unit, sampler);
            if rect {
                c.textures.set_bound(unit, GL_TEXTURE_RECTANGLE, texture);
            }
            c.set_internal_uniform_f(prog, "uRect", &[x0, y0, x1, y1]);
            c.set_internal_uniform_f(prog, "uST", &[s0, t0, s1, t1]);
            c.set_internal_uniform_f(prog, "uZ", &[z]);
            c.set_internal_uniform_f(prog, "uFb", &[fw as f32, fh as f32]);
            c.draw(CMD, GL_TRIANGLE_STRIP, DrawOpts { first: 0, count: 4, skip_accounting: true, ..Default::default() })
        });
        if rect {
            self.textures.set_bound(unit, GL_TEXTURE_RECTANGLE, saved_rect);
        }
        r
    }
}
