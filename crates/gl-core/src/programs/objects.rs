//! Program objects: create, delete, attach, bind locations, parameters, validate, program queries.
//!
//! Ports `src/gl/programs/objects.ts`.

use gl_shader::translator::stage_types::{GsInput, GsOutput, TessDomain, TessOrder, TessSpacing};
use gl_shader::translator::ShaderStage;

use super::interface::active_attributes;
use super::link::{sampler_conflict, GS4_INPUT_TYPE, GS4_OUTPUT_TYPE, GS4_VERTICES_OUT};
use super::{Program, ShaderOrProgram};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult, Profile};

/// `Math.max(0, ...names.map(len + 1))` (SPIR-V programs reflect no names: the longest name is the empty string).
fn max_name_length<'a>(names: impl Iterator<Item = &'a str>, from_spirv: bool) -> i64 {
    names.map(|n| if from_spirv { 1 } else { n.len() as i64 + 1 }).max().unwrap_or(0).max(0)
}

fn b<T: Into<i64>>(x: T) -> i64 {
    x.into()
}

fn one(v: i64) -> GlResult<Values> {
    Ok(Values::new(&[Value::Int(v)]))
}

impl Context {
    /// `glCreateProgram`.
    pub fn create_program(&mut self) -> u32 {
        let share = self.share_ref();
        let mut t = share.lock();
        let name = t.shaders_and_programs.gen_names(1)[0];
        t.shaders_and_programs.insert(name, ShaderOrProgram::Program(Program::new(name)));
        name
    }

    /// `glDeleteProgram`: a program that is current in this or another context of the share group is deleted once
    /// no context uses it.
    pub fn delete_program(&mut self, program: u32) -> GlResult<()> {
        if program == 0 {
            return Ok(());
        }
        // (A program a pipeline of this context uses survives its deletion: the TS pipelines hold the objects.)
        let current = self.programs.current_program == program || self.pipelines_use(program);
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glDeleteProgram")?;
        p.delete_pending = true;
        if current || p.use_count > 0 {
            return Ok(());
        }
        t.destroy_program(program);
        Ok(())
    }

    /// `glIsProgram`.
    pub fn is_program(&self, name: u32) -> bool {
        let share = self.share_ref();
        let t = share.lock();
        t.program_opt(name).is_some()
    }

    /// `glAttachShader`.
    pub fn attach_shader(&mut self, program: u32, shader: u32) -> GlResult<()> {
        let default_es = self.programs.glsl_compile_options.default_es;
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program(program, "glAttachShader")?;
        let s = t.shader(shader, "glAttachShader")?;
        if p.shaders.contains(&shader) {
            return Err(GlError::invalid_operation("glAttachShader: already attached"));
        }
        // GL 4.6 section 7.3: several shader objects of one type may be attached (linked together as one stage);
        // OpenGL ES (and WebGL) allow one per type.
        if default_es {
            for o in &p.shaders {
                if matches!(t.shaders_and_programs.get(*o), Some(ShaderOrProgram::Shader(x)) if x.ty == s.ty) {
                    return Err(GlError::invalid_operation("glAttachShader: a shader of this type is already attached"));
                }
            }
        }
        t.program_mut(program, "glAttachShader")?.shaders.push(shader);
        t.shader_mut(shader, "glAttachShader")?.attached_count += 1;
        Ok(())
    }

    /// `glDetachShader`.
    pub fn detach_shader(&mut self, program: u32, shader: u32) -> GlResult<()> {
        let share = self.share_ref();
        let mut t = share.lock();
        t.program(program, "glDetachShader")?;
        t.shader(shader, "glDetachShader")?;
        let p = t.program_mut(program, "glDetachShader")?;
        let Some(i) = p.shaders.iter().position(|s| *s == shader) else {
            return Err(GlError::invalid_operation("glDetachShader: not attached"));
        };
        p.shaders.remove(i);
        let s = t.shader_mut(shader, "glDetachShader")?;
        s.attached_count = s.attached_count.saturating_sub(1);
        if s.delete_pending && s.attached_count == 0 {
            t.shaders_and_programs.remove(shader);
        }
        Ok(())
    }

    /// `glGetAttachedShaders`: the attached shader names in attach order.
    pub fn get_attached_shaders(&mut self, program: u32) -> GlResult<Vec<u32>> {
        let share = self.share_ref();
        let t = share.lock();
        Ok(t.program(program, "glGetAttachedShaders")?.shaders.clone())
    }

    /// `glBindAttribLocation`.
    pub fn bind_attrib_location(&mut self, program: u32, index: u32, name: &str) -> GlResult<()> {
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glBindAttribLocation")?;
        if name.starts_with("gl_") {
            return Err(GlError::invalid_operation("glBindAttribLocation: reserved name"));
        }
        if index as usize >= self.vertex.limit {
            return Err(GlError::invalid_value("glBindAttribLocation: invalid index"));
        }
        p.attrib_bindings.insert(name.to_string(), i64::from(index));
        Ok(())
    }

    /// `glBindFragDataLocation`.
    pub fn bind_frag_data_location(&mut self, program: u32, color: u32, name: &str) -> GlResult<()> {
        self.bind_frag_data_location_indexed(program, color, 0, name)
    }

    /// `glBindFragDataLocationIndexed`.
    pub fn bind_frag_data_location_indexed(&mut self, program: u32, color_number: u32, index: u32, name: &str) -> GlResult<()> {
        let max_draw_buffers = self.get_limit(GL_MAX_DRAW_BUFFERS);
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glBindFragDataLocationIndexed")?;
        // GL 4.6 §15.2.3: colorNumber below MAX_DRAW_BUFFERS (MAX_DUAL_SOURCE_DRAW_BUFFERS for index 1), index 0 or 1.
        if index != 0 && index != 1 {
            return Err(GlError::invalid_value("glBindFragDataLocationIndexed: index must be 0 or 1"));
        }
        if i64::from(color_number) >= if index != 0 { 1 } else { max_draw_buffers } {
            return Err(GlError::invalid_value("glBindFragDataLocation: colorNumber out of range"));
        }
        if name.starts_with("gl_") {
            return Err(GlError::invalid_operation("glBindFragDataLocation: reserved name"));
        }
        p.frag_data_bindings.insert(name.to_string(), (i64::from(color_number), i64::from(index)));
        Ok(())
    }

    /// `glProgramParameteri`.
    pub fn program_parameteri(&mut self, program: u32, pname: GLenum, value: i32) -> GlResult<()> {
        let compat = self.attribs.profile == Profile::Compatibility;
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glProgramParameteri")?;
        if (pname == GL_PROGRAM_SEPARABLE || pname == GL_PROGRAM_BINARY_RETRIEVABLE_HINT) && value != 0 && value != 1 {
            return Err(GlError::invalid_value("glProgramParameteri: value must be GL_TRUE or GL_FALSE"));
        }
        match pname {
            GL_PROGRAM_SEPARABLE => p.separable = value != 0,
            // (effective at the next link, piglit retrievable_hint)
            GL_PROGRAM_BINARY_RETRIEVABLE_HINT => p.binary_retrievable_hint = value != 0,
            // ARB_geometry_shader4 (compatibility profile): the geometry shader's primitives and vertex count, used by
            // the next link.
            GS4_VERTICES_OUT if compat => {
                if !(0..=256 /* GL_MAX_GEOMETRY_OUTPUT_VERTICES */).contains(&value) {
                    return Err(GlError::invalid_value("glProgramParameteri: invalid GEOMETRY_VERTICES_OUT_ARB"));
                }
                p.gs4.vertices_out = i64::from(value);
            }
            GS4_INPUT_TYPE if compat => {
                let v = value as u32;
                if ![GL_POINTS, GL_LINES, GL_LINES_ADJACENCY, GL_TRIANGLES, GL_TRIANGLES_ADJACENCY].contains(&v) {
                    return Err(GlError::invalid_value("glProgramParameteri: invalid GEOMETRY_INPUT_TYPE_ARB"));
                }
                p.gs4.input_type = v;
            }
            GS4_OUTPUT_TYPE if compat => {
                let v = value as u32;
                if ![GL_POINTS, GL_LINE_STRIP, GL_TRIANGLE_STRIP].contains(&v) {
                    return Err(GlError::invalid_value("glProgramParameteri: invalid GEOMETRY_OUTPUT_TYPE_ARB"));
                }
                p.gs4.output_type = v;
            }
            _ => return Err(GlError::invalid_enum("glProgramParameteri: invalid pname")),
        }
        Ok(())
    }

    /// `glValidateProgram`.
    pub fn validate_program(&mut self, program: u32) -> GlResult<()> {
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glValidateProgram")?;
        p.validate_status = p.link_status;
        let linked = p.link_status && p.layout.is_some();
        let conflict = if linked { sampler_conflict(&t, &[program]) } else { None };
        if let Some(c) = conflict {
            let p = t.program_mut(program, "glValidateProgram")?;
            p.validate_status = false;
            p.info_log = format!("{}validation failed: {c}\n", p.info_log);
        }
        Ok(())
    }

    /// `glGetProgramiv` (a work group size returns three values).
    pub fn get_program_iv(&mut self, program: u32, pname: GLenum) -> GlResult<Values> {
        let compat = self.attribs.profile == Profile::Compatibility;
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetProgramiv")?;
        let l = p.layout.as_deref();
        let from_spirv = p.from_spirv;
        if let Some(r) = crate::mesh::programs::program_iv(p, pname) {
            return r;
        }
        match pname {
            GL_DELETE_STATUS => one(b(p.delete_pending)),
            GL_LINK_STATUS => one(b(p.link_status)),
            GL_COMPLETION_STATUS_KHR => one(1),
            GL_VALIDATE_STATUS => one(b(p.validate_status)),
            GL_INFO_LOG_LENGTH => one(b(super::shaders::log_length(&p.info_log))),
            GL_ATTACHED_SHADERS => one(p.shaders.len() as i64),
            GL_ACTIVE_ATTRIBUTES => one(l.map_or(0, |l| active_attributes(l, from_spirv).len() as i64)),
            // SPIR-V programs reflect no names: the longest name is the empty string (ARB_gl_spirv).
            GL_ACTIVE_ATTRIBUTE_MAX_LENGTH => {
                one(l.map_or(0, |l| max_name_length(active_attributes(l, from_spirv).iter().map(|a| a.name.as_str()), from_spirv)))
            }
            GL_ACTIVE_UNIFORMS => one(l.map_or(0, |l| l.uniforms.len() as i64)),
            GL_ACTIVE_UNIFORM_MAX_LENGTH => one(l.map_or(0, |l| max_name_length(l.uniforms.iter().map(|u| u.name.as_str()), from_spirv))),
            GL_ACTIVE_UNIFORM_BLOCKS => one(l.map_or(0, |l| l.uniform_blocks.len() as i64)),
            GL_ACTIVE_UNIFORM_BLOCK_MAX_NAME_LENGTH => {
                one(l.map_or(0, |l| max_name_length(l.uniform_blocks.iter().map(|u| u.name.as_str()), from_spirv)))
            }
            GL_ACTIVE_ATOMIC_COUNTER_BUFFERS => one(l.map_or(0, |l| l.atomic_counter_buffers.len() as i64)),
            GL_COMPUTE_WORK_GROUP_SIZE => match l {
                Some(l) if p.link_status && l.stages.contains_key(&ShaderStage::Compute) => {
                    Ok(Values::new(&l.workgroup_size.map(Value::Int)))
                }
                _ => Err(GlError::invalid_operation("glGetProgramiv: program has no linked compute shader")),
            },
            GL_GEOMETRY_VERTICES_OUT | GL_GEOMETRY_INPUT_TYPE | GL_GEOMETRY_OUTPUT_TYPE | GL_GEOMETRY_SHADER_INVOCATIONS => {
                let gi = if p.link_status { l.and_then(|l| l.stages.get(&ShaderStage::Geometry)).and_then(|s| s.geometry.as_ref()) } else { None };
                let Some(gi) = gi else {
                    return Err(GlError::invalid_operation("glGetProgramiv: program has no linked geometry shader"));
                };
                match pname {
                    GL_GEOMETRY_VERTICES_OUT => one(gi.max_vertices),
                    GL_GEOMETRY_SHADER_INVOCATIONS => one(gi.invocations),
                    GL_GEOMETRY_OUTPUT_TYPE => one(b(match gi.output {
                        GsOutput::Points => GL_POINTS,
                        GsOutput::LineStrip => GL_LINE_STRIP,
                        GsOutput::TriangleStrip => GL_TRIANGLE_STRIP,
                    })),
                    _ => one(b(match gi.input {
                        GsInput::Points => GL_POINTS,
                        GsInput::Lines => GL_LINES,
                        GsInput::LinesAdjacency => GL_LINES_ADJACENCY,
                        GsInput::Triangles => GL_TRIANGLES,
                        GsInput::TrianglesAdjacency => GL_TRIANGLES_ADJACENCY,
                    })),
                }
            }
            GL_TESS_CONTROL_OUTPUT_VERTICES => {
                let tc = if p.link_status { l.and_then(|l| l.stages.get(&ShaderStage::TessControl)).and_then(|s| s.tess.as_ref()) } else { None };
                match tc {
                    Some(t) => one(t.out_vertices),
                    None => Err(GlError::invalid_operation("glGetProgramiv: program has no linked tessellation control shader")),
                }
            }
            GL_TESS_GEN_MODE | GL_TESS_GEN_SPACING | GL_TESS_GEN_VERTEX_ORDER | GL_TESS_GEN_POINT_MODE => {
                let te = if p.link_status { l.and_then(|l| l.stages.get(&ShaderStage::TessEvaluation)).and_then(|s| s.tess.as_ref()) } else { None };
                let Some(te) = te else {
                    return Err(GlError::invalid_operation("glGetProgramiv: program has no linked tessellation evaluation shader"));
                };
                match pname {
                    GL_TESS_GEN_MODE => one(b(match te.domain {
                        TessDomain::Triangles => GL_TRIANGLES,
                        TessDomain::Quads => GL_QUADS,
                        TessDomain::Isolines => GL_ISOLINES,
                    })),
                    GL_TESS_GEN_SPACING => one(b(match te.spacing {
                        TessSpacing::Equal => GL_EQUAL,
                        TessSpacing::FractionalEven => GL_FRACTIONAL_EVEN,
                        TessSpacing::FractionalOdd => GL_FRACTIONAL_ODD,
                    })),
                    GL_TESS_GEN_VERTEX_ORDER => one(b(if te.order == TessOrder::Cw { GL_CW } else { GL_CCW })),
                    _ => one(b(te.point_mode)),
                }
            }
            // The state latched by the last link (KHR sepshaderobjs: false without a linked binary), also false once
            // glProgramParameteri cleared the flag (piglit ValidateProgramPipeline).
            GL_PROGRAM_SEPARABLE => one(b(p.link_status && p.separable_linked && p.separable)),
            GL_PROGRAM_BINARY_RETRIEVABLE_HINT => one(b(p.binary_retrievable)),
            GL_PROGRAM_BINARY_LENGTH => one(super::binary::binary_length(p)),
            GL_TRANSFORM_FEEDBACK_BUFFER_MODE => one(b(p.tf_mode)),
            GL_ACTIVE_VARYINGS_NV if compat => one(crate::nv_transform_feedback::active_varyings_nv(p).0 as i64),
            GL_ACTIVE_VARYING_MAX_LENGTH_NV if compat => one(crate::nv_transform_feedback::active_varyings_nv(p).1 as i64),
            GL_TRANSFORM_FEEDBACK_VARYINGS => one(p.xfb.as_ref().map_or(0, |x| x.varyings.len() as i64)),
            GL_TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH => {
                one(p.xfb.as_ref().map_or(0, |x| max_name_length(x.varyings.iter().map(|v| v.name.as_str()), from_spirv)))
            }
            GS4_VERTICES_OUT if compat => one(p.gs4.vertices_out),
            GS4_INPUT_TYPE if compat => one(b(p.gs4.input_type)),
            GS4_OUTPUT_TYPE if compat => one(b(p.gs4.output_type)),
            _ => Err(GlError::invalid_enum("glGetProgramiv: invalid pname")),
        }
    }

    /// `glGetProgramInfoLog`.
    pub fn get_program_info_log(&mut self, program: u32) -> GlResult<String> {
        let share = self.share_ref();
        let t = share.lock();
        Ok(t.program(program, "glGetProgramInfoLog")?.info_log.clone())
    }
}
