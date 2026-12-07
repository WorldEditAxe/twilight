//! Program introspection: active attributes, uniforms and blocks, and the program interface query API.
//!
//! Ports `src/gl/programs/interface.ts`. Every query answers from the linked `ProgramLayout` under the share lock and
//! returns plain data; a GL error is an `Err` (the API layer records it and returns the command's default).
//! `active_attributes` / `ActiveAttribute` (used by glGetProgramiv too) live here.

use gl_shader::linker::{FragOutputInfo, ProgramLayout};
use gl_shader::translator::util::attrib_location_count;
use gl_shader::translator::ShaderStage;
use gl_shader::types::GType;

use super::program_interface::{
    io_location, is_program_interface, is_resource_property, program_resources, resource_index, strip_index_suffix, uniform_property_value,
    PropValue, ProgramResource,
};
use super::subroutines::{subroutine_interface, subroutine_uniform_location};
use super::Program;
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// An active vertex shader input (TS `activeAttributes` element).
#[derive(Clone, Debug)]
pub struct ActiveAttribute {
    pub name: String,
    pub size: i64,
    pub gl_type: u32,
    pub location: i64,
}

/// `{ name, size, type }` of glGetActiveAttrib / glGetActiveUniform (TS `ActiveInfo`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveInfo {
    pub name: String,
    pub size: i32,
    pub ty: GLenum,
}

const BUILTIN_VERTEX_INPUTS: [&str; 5] = ["gl_VertexID", "gl_InstanceID", "gl_DrawID", "gl_BaseVertex", "gl_BaseInstance"];

/// Active vertex shader inputs: the user attributes followed by the built-in inputs the vertex shader uses (GL 4.6
/// section 11.1.1 enumerates gl_VertexID / gl_InstanceID too; their location is -1).
pub(crate) fn active_attributes(l: &ProgramLayout, from_spirv: bool) -> Vec<ActiveAttribute> {
    let builtins: Vec<ActiveAttribute> = match l.stages.get(&ShaderStage::Vertex) {
        Some(v) => BUILTIN_VERTEX_INPUTS
            .iter()
            .filter(|n| v.builtin_inputs.contains(**n))
            .map(|n| ActiveAttribute { name: (*n).to_string(), size: 1, gl_type: GL_INT, location: -1 })
            .collect(),
        None => Vec::new(),
    };
    // Compatibility built-in attributes (gl_Vertex, ...) are active attributes without a location. Attributes the
    // shader never reads are not active (piglit getactiveattrib; SPIR-V modules carry no usage information).
    let mut out: Vec<ActiveAttribute> = l
        .attributes
        .iter()
        .filter(|a| from_spirv || a.referenced)
        .map(|a| ActiveAttribute { name: a.name.clone(), size: a.size, gl_type: a.gl_type, location: if a.slot.is_some() { -1 } else { a.location } })
        .collect();
    out.extend(builtins);
    out
}

/// User-defined fragment output named `name` ("out", "out[i]" for array element i); built-in outputs ("gl_" names)
/// have no location (TS `findFragOutput`).
fn find_frag_output<'a>(l: &'a ProgramLayout, name: &str) -> Option<(&'a FragOutputInfo, i64)> {
    if name.starts_with("gl_") {
        return None;
    }
    let (base, element, indexed) = match strip_index_suffix(name) {
        Some((b, d)) => (b, d.parse::<i64>().unwrap_or(i64::MAX), true),
        None => (name, 0, false),
    };
    let output = l.frag_outputs_reflect.as_ref().unwrap_or(&l.frag_outputs).iter().find(|o| o.name == base)?;
    if indexed && !matches!(&output.ty, GType::Array(_, n) if element < *n) {
        return None;
    }
    Some((output, element))
}

/// Reported name of a resource of a SPIR-V program: none (ARB_gl_spirv).
fn spirv_name(from_spirv: bool, name: &str) -> String {
    if from_spirv {
        String::new()
    } else {
        name.to_string()
    }
}

/// TS `uniformProperty`: INVALID_ENUM for a property that does not apply.
fn uniform_property(p: &Program, l: &ProgramLayout, u: &gl_shader::linker::UniformInfo, pname: GLenum) -> GlResult<i64> {
    uniform_property_value(p.from_spirv, l, u, pname).ok_or_else(|| GlError::invalid_enum("invalid uniform property"))
}

/// The resources of `iface` with the SPIR-V rule applied: resources of a program linked from SPIR-V have no names
/// (NAME_LENGTH 1: the empty string; TS `interfaceResources`).
fn interface_resources<'a>(p: &'a Program, iface: GLenum, func: &str) -> GlResult<Vec<ProgramResource<'a>>> {
    let Some(list) = program_resources(p, iface) else {
        return Err(GlError::invalid_enum(format!("{func}: invalid program interface 0x{iface:x}")));
    };
    if p.from_spirv {
        return Ok(list
            .into_iter()
            .map(|r| ProgramResource::new("", move |pn| if pn == GL_NAME_LENGTH { PropValue::One(1) } else { r.prop(pn) }))
            .collect());
    }
    Ok(list)
}

fn layout_of(p: &Program) -> Option<&ProgramLayout> {
    p.layout.as_ref().map(|l| -> &ProgramLayout { l })
}

fn is_no_name_interface(iface: GLenum) -> bool {
    iface == GL_ATOMIC_COUNTER_BUFFER || iface == GL_TRANSFORM_FEEDBACK_BUFFER
}

impl Context {
    // -- attributes / frag data -------------------------------------------------------------------------------

    /// `glGetAttribLocation`.
    pub fn get_attrib_location(&mut self, program: u32, name: &str) -> GlResult<i32> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetAttribLocation")?;
        let (true, Some(l)) = (p.link_status, layout_of(p)) else {
            return Err(GlError::invalid_operation("glGetAttribLocation: program not linked"));
        };
        let mut attrs = l.attributes.iter().filter(|a| a.slot.is_none());
        if let Some(a) = attrs.clone().find(|a| a.name == name) {
            return Ok(a.location as i32);
        }
        // Element of an attribute array: "name[i]" (each element takes the locations of one element type).
        let Some((base, digits)) = strip_index_suffix(name) else { return Ok(-1) };
        let k = digits.parse::<i64>().unwrap_or(i64::MAX);
        let Some(a) = attrs.find(|a| a.name == base) else { return Ok(-1) };
        if k >= a.size {
            return Ok(-1);
        }
        Ok((a.location + k * attrib_location_count(&a.ty)) as i32)
    }

    /// `glGetActiveAttrib`.
    pub fn get_active_attrib(&mut self, program: u32, index: u32) -> GlResult<ActiveInfo> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetActiveAttrib")?;
        let a = layout_of(p).and_then(|l| active_attributes(l, p.from_spirv).into_iter().nth(index as usize));
        let Some(a) = a else { return Err(GlError::invalid_value("glGetActiveAttrib: index out of range")) };
        // ARB_gl_spirv: resources of SPIR-V programs have no names.
        let name = if p.from_spirv {
            String::new()
        } else if a.size > 1 {
            format!("{}[0]", a.name)
        } else {
            a.name
        };
        Ok(ActiveInfo { name, size: a.size as i32, ty: a.gl_type })
    }

    /// `glGetFragDataLocation`.
    pub fn get_frag_data_location(&mut self, program: u32, name: &str) -> GlResult<i32> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetFragDataLocation")?;
        if !p.link_status {
            return Err(GlError::invalid_operation("glGetFragDataLocation: program not linked"));
        }
        let Some(l) = layout_of(p) else { return Ok(-1) };
        Ok(find_frag_output(l, name).map_or(-1, |(o, element)| (o.location + element) as i32))
    }

    /// `glGetFragDataIndex`.
    pub fn get_frag_data_index(&mut self, program: u32, name: &str) -> GlResult<i32> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetFragDataIndex")?;
        if !p.link_status {
            return Err(GlError::invalid_operation("glGetFragDataIndex: program not linked"));
        }
        let Some(l) = layout_of(p) else { return Ok(-1) };
        Ok(find_frag_output(l, name).map_or(-1, |(o, _)| o.index as i32))
    }

    // -- uniforms -----------------------------------------------------------------------------------------------

    /// `glGetUniformLocation`.
    pub fn get_uniform_location(&mut self, program: u32, name: &str) -> GlResult<i32> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetUniformLocation")?;
        if !p.link_status {
            return Err(GlError::invalid_operation("glGetUniformLocation: program not linked"));
        }
        Ok(p.uniform_location_names.get(name).map_or(-1, |l| *l as i32))
    }

    /// `glGetActiveUniform`.
    pub fn get_active_uniform(&mut self, program: u32, index: u32) -> GlResult<ActiveInfo> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetActiveUniform")?;
        let Some(u) = layout_of(p).and_then(|l| l.uniforms.get(index as usize)) else {
            return Err(GlError::invalid_value("glGetActiveUniform: index out of range"));
        };
        Ok(ActiveInfo { name: spirv_name(p.from_spirv, &u.name), size: u.size as i32, ty: u.gl_type })
    }

    /// `glGetActiveUniformName`.
    pub fn get_active_uniform_name(&mut self, program: u32, index: u32) -> GlResult<String> {
        Ok(self.get_active_uniform(program, index)?.name)
    }

    /// `glGetUniformIndices` (`GL_INVALID_INDEX` for a name that is not an active uniform).
    pub fn get_uniform_indices(&mut self, program: u32, count: i32, names: &[String]) -> GlResult<Vec<u32>> {
        if count < 0 {
            return Err(GlError::invalid_value("glGetUniformIndices: uniformCount is negative"));
        }
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetUniformIndices")?;
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let n = names.get(i).map(String::as_str);
            let idx = match (p.from_spirv, layout_of(p), n) {
                (false, Some(l), Some(n)) => l.uniforms.iter().position(|u| u.name == n || u.name.strip_suffix("[0]") == Some(n)),
                _ => None,
            };
            out.push(idx.map_or(GL_INVALID_INDEX, |i| i as u32));
        }
        Ok(out)
    }

    /// `glGetActiveUniformsiv`.
    pub fn get_active_uniforms_iv(&mut self, program: u32, count: i32, indices: &[u32], pname: GLenum) -> GlResult<Vec<i32>> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetActiveUniformsiv")?;
        let Some(l) = layout_of(p) else { return Ok(Vec::new()) };
        let mut out = Vec::new();
        for i in 0..count.max(0) as usize {
            let u = indices.get(i).and_then(|k| l.uniforms.get(*k as usize));
            let Some(u) = u else { return Err(GlError::invalid_value("glGetActiveUniformsiv: index out of range")) };
            out.push(uniform_property(p, l, u, pname)? as i32);
        }
        Ok(out)
    }

    // -- uniform blocks -------------------------------------------------------------------------------------------

    /// `glGetUniformBlockIndex` (`GL_INVALID_INDEX` for an unknown block).
    pub fn get_uniform_block_index(&mut self, program: u32, name: &str) -> GlResult<u32> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetUniformBlockIndex")?;
        let i = layout_of(p).and_then(|l| l.uniform_blocks.iter().position(|b| b.name == name));
        Ok(i.map_or(GL_INVALID_INDEX, |i| i as u32))
    }

    /// `glGetActiveUniformBlockName`.
    pub fn get_active_uniform_block_name(&mut self, program: u32, index: u32) -> GlResult<String> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetActiveUniformBlockName")?;
        let Some(b) = layout_of(p).and_then(|l| l.uniform_blocks.get(index as usize)) else {
            return Err(GlError::invalid_value("glGetActiveUniformBlockName: invalid block index"));
        };
        Ok(spirv_name(p.from_spirv, &b.name))
    }

    /// `glGetActiveUniformBlockiv` (several values for `GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES`).
    pub fn get_active_uniform_block_iv(&mut self, program: u32, index: u32, pname: GLenum) -> GlResult<Vec<i32>> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetActiveUniformBlockiv")?;
        let Some(b) = layout_of(p).and_then(|l| l.uniform_blocks.get(index as usize)) else {
            return Err(GlError::invalid_value("glGetActiveUniformBlockiv: invalid block index"));
        };
        let referenced = |stage: ShaderStage| Ok(vec![i32::from(b.vars.iter().any(|v| v.stage == stage))]);
        match pname {
            GL_UNIFORM_BLOCK_BINDING => Ok(vec![p.ubo_bindings.get(index as usize).copied().unwrap_or(0) as i32]),
            GL_UNIFORM_BLOCK_DATA_SIZE => Ok(vec![b.data_size.unwrap_or(b.size) as i32]),
            GL_UNIFORM_BLOCK_NAME_LENGTH => Ok(vec![if p.from_spirv { 1 } else { b.name.len() as i32 + 1 }]),
            GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS => Ok(vec![b.uniform_indices.len() as i32]),
            GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES => Ok(b.uniform_indices.iter().map(|i| *i as i32).collect()),
            GL_UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER => referenced(ShaderStage::Vertex),
            GL_UNIFORM_BLOCK_REFERENCED_BY_TESS_CONTROL_SHADER => referenced(ShaderStage::TessControl),
            GL_UNIFORM_BLOCK_REFERENCED_BY_TESS_EVALUATION_SHADER => referenced(ShaderStage::TessEvaluation),
            GL_UNIFORM_BLOCK_REFERENCED_BY_GEOMETRY_SHADER => referenced(ShaderStage::Geometry),
            GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER => referenced(ShaderStage::Fragment),
            GL_UNIFORM_BLOCK_REFERENCED_BY_COMPUTE_SHADER => referenced(ShaderStage::Compute),
            _ => Err(GlError::invalid_enum("glGetActiveUniformBlockiv: invalid pname")),
        }
    }

    /// `glUniformBlockBinding`.
    pub fn uniform_block_binding(&mut self, program: u32, index: u32, binding: u32) -> GlResult<()> {
        let max = self.get_limit(GL_MAX_UNIFORM_BUFFER_BINDINGS);
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glUniformBlockBinding")?;
        if p.layout.is_none() || index as usize >= p.ubo_bindings.len() {
            return Err(GlError::invalid_value("glUniformBlockBinding: invalid block index"));
        }
        if i64::from(binding) >= max {
            return Err(GlError::invalid_value("glUniformBlockBinding: invalid binding"));
        }
        p.ubo_bindings[index as usize] = i64::from(binding);
        Ok(())
    }

    /// `glShaderStorageBlockBinding`.
    pub fn shader_storage_block_binding(&mut self, program: u32, index: u32, binding: u32) -> GlResult<()> {
        let max = self.get_limit(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS);
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, "glShaderStorageBlockBinding")?;
        if p.layout.is_none() || index as usize >= p.ssbo_bindings.len() {
            return Err(GlError::invalid_value("glShaderStorageBlockBinding: invalid block index"));
        }
        if i64::from(binding) >= max {
            return Err(GlError::invalid_value("glShaderStorageBlockBinding: invalid binding"));
        }
        p.ssbo_bindings[index as usize] = i64::from(binding);
        Ok(())
    }

    /// `glGetActiveAtomicCounterBufferiv` (several values for `..._ACTIVE_ATOMIC_COUNTER_INDICES`).
    pub fn get_active_atomic_counter_buffer_iv(&mut self, program: u32, index: u32, pname: GLenum) -> GlResult<Vec<i32>> {
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, "glGetActiveAtomicCounterBufferiv")?;
        let l = layout_of(p);
        let Some((l, b)) = l.and_then(|l| l.atomic_counter_buffers.get(index as usize).map(|b| (l, b))) else {
            return Err(GlError::invalid_value("glGetActiveAtomicCounterBufferiv: invalid index"));
        };
        let referenced = |stage: ShaderStage| Ok(vec![i32::from(b.vars.iter().any(|v| v.stage == stage))]);
        let counters = || l.uniforms.iter().enumerate().filter(|(_, u)| u.atomic_counter_binding == Some(b.binding));
        match pname {
            GL_ATOMIC_COUNTER_BUFFER_BINDING => Ok(vec![b.binding as i32]),
            GL_ATOMIC_COUNTER_BUFFER_DATA_SIZE => Ok(vec![b.data_size as i32]),
            GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTERS => Ok(vec![counters().count() as i32]),
            GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTER_INDICES => Ok(counters().map(|(k, _)| k as i32).collect()),
            GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_VERTEX_SHADER => referenced(ShaderStage::Vertex),
            GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TESS_CONTROL_SHADER => referenced(ShaderStage::TessControl),
            GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TESS_EVALUATION_SHADER => referenced(ShaderStage::TessEvaluation),
            GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_GEOMETRY_SHADER => referenced(ShaderStage::Geometry),
            GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_FRAGMENT_SHADER => referenced(ShaderStage::Fragment),
            GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_COMPUTE_SHADER => referenced(ShaderStage::Compute),
            _ => Err(GlError::invalid_enum("glGetActiveAtomicCounterBufferiv: invalid pname")),
        }
    }

    // -- program interface queries --------------------------------------------------------------------------------

    /// `glGetProgramInterfaceiv`.
    pub fn get_program_interface_iv(&mut self, program: u32, program_interface: GLenum, pname: GLenum) -> GlResult<i32> {
        const FN: &str = "glGetProgramInterfaceiv";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        // An interface or pname that does not apply is INVALID_OPERATION here (ARB_program_interface_query:
        // "INVALID_OPERATION is generated by GetProgramInterfaceiv if the parameter <pname> is not supported for the
        // interface"), as Mesa (piglit arb_program_interface_query-getprograminterfaceiv).
        if !is_program_interface(program_interface) {
            return Err(GlError::invalid_operation(format!("{FN}: invalid program interface 0x{program_interface:x}")));
        }
        let list = interface_resources(p, program_interface, FN)?;
        let unnamed = is_no_name_interface(program_interface);
        let with_variables =
            matches!(program_interface, GL_UNIFORM_BLOCK | GL_SHADER_STORAGE_BLOCK | GL_ATOMIC_COUNTER_BUFFER | GL_TRANSFORM_FEEDBACK_BUFFER);
        let sub_uniform = subroutine_interface(program_interface).is_some_and(|(_, uniform)| uniform);
        match pname {
            GL_ACTIVE_RESOURCES => Ok(list.len() as i32),
            GL_MAX_NAME_LENGTH => {
                if unnamed {
                    return Err(GlError::invalid_operation(format!("{FN}: GL_MAX_NAME_LENGTH is not available for this interface")));
                }
                Ok(list.iter().map(|x| x.name.len() as i32 + 1).max().unwrap_or(0).max(0))
            }
            GL_MAX_NUM_ACTIVE_VARIABLES => {
                if !with_variables {
                    return Err(GlError::invalid_operation(format!("{FN}: GL_MAX_NUM_ACTIVE_VARIABLES is not available for this interface")));
                }
                Ok(list.iter().map(|x| x.prop(GL_NUM_ACTIVE_VARIABLES).num(0) as i32).max().unwrap_or(0).max(0))
            }
            GL_MAX_NUM_COMPATIBLE_SUBROUTINES => {
                if !sub_uniform {
                    return Err(GlError::invalid_operation(format!("{FN}: GL_MAX_NUM_COMPATIBLE_SUBROUTINES is not available for this interface")));
                }
                Ok(list.iter().map(|x| x.prop(GL_NUM_COMPATIBLE_SUBROUTINES).num(0) as i32).max().unwrap_or(0).max(0))
            }
            _ => Err(GlError::invalid_operation(format!("{FN}: invalid pname"))),
        }
    }

    /// `glGetProgramResourceIndex` (`GL_INVALID_INDEX` for an unknown name).
    pub fn get_program_resource_index(&mut self, program: u32, program_interface: GLenum, name: &str) -> GlResult<u32> {
        const FN: &str = "glGetProgramResourceIndex";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        if is_no_name_interface(program_interface) {
            return Err(GlError::invalid_enum(format!("{FN}: interface has no names")));
        }
        let list = interface_resources(p, program_interface, FN)?;
        // SPIR-V programs have no resource names (ARB_gl_spirv).
        if p.from_spirv {
            return Ok(GL_INVALID_INDEX);
        }
        // GL 4.6 section 7.3.1.3: TRANSFORM_FEEDBACK_VARYING names match exactly (no "[0]" appended).
        let exact_only = program_interface == GL_TRANSFORM_FEEDBACK_VARYING;
        Ok(resource_index(&list, name).filter(|&i| !exact_only || list[i].name == name).map_or(GL_INVALID_INDEX, |i| i as u32))
    }

    /// `glGetProgramResourceName`.
    pub fn get_program_resource_name(&mut self, program: u32, program_interface: GLenum, index: u32) -> GlResult<String> {
        const FN: &str = "glGetProgramResourceName";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        if is_no_name_interface(program_interface) {
            return Err(GlError::invalid_enum(format!("{FN}: interface has no names")));
        }
        let list = interface_resources(p, program_interface, FN)?;
        match list.get(index as usize) {
            Some(r) => Ok(r.name.clone()),
            None => Err(GlError::invalid_value(format!("{FN}: invalid index"))),
        }
    }

    /// `glGetProgramResourceiv`: all values of the requested properties (the API layer applies `bufSize`).
    pub fn get_program_resource_iv(&mut self, program: u32, program_interface: GLenum, index: u32, prop_count: i32, props: &[GLenum]) -> GlResult<Vec<i32>> {
        const FN: &str = "glGetProgramResourceiv";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        let list = interface_resources(p, program_interface, FN)?;
        let Some(r) = list.get(index as usize) else {
            return Err(GlError::invalid_value(format!("{FN}: invalid index")));
        };
        if prop_count <= 0 {
            return Err(GlError::invalid_value(format!("{FN}: propCount must be positive")));
        }
        let mut out = Vec::new();
        for i in 0..prop_count as usize {
            let pn = props.get(i).copied().unwrap_or(0);
            if !is_resource_property(pn) {
                return Err(GlError::invalid_enum(format!("{FN}: invalid property 0x{pn:x}")));
            }
            match r.prop(pn) {
                PropValue::None => {
                    return Err(GlError::invalid_operation(format!("{FN}: property 0x{pn:x} is not available for this interface")));
                }
                PropValue::One(v) => out.push(v as i32),
                PropValue::Many(v) => out.extend(v.into_iter().map(|x| x as i32)),
            }
        }
        Ok(out)
    }

    /// `glGetProgramResourceLocation`.
    pub fn get_program_resource_location(&mut self, program: u32, program_interface: GLenum, name: &str) -> GlResult<i32> {
        const FN: &str = "glGetProgramResourceLocation";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        let si = subroutine_interface(program_interface);
        let has_locations = matches!(program_interface, GL_UNIFORM | GL_PROGRAM_INPUT | GL_PROGRAM_OUTPUT) || si.is_some_and(|(_, uniform)| uniform);
        if !has_locations {
            return Err(GlError::invalid_enum(format!("{FN}: interface has no locations")));
        }
        let (true, Some(l)) = (p.link_status, layout_of(p)) else {
            return Err(GlError::invalid_operation(format!("{FN}: program is not linked")));
        };
        // SPIR-V programs have no resource names (ARB_gl_spirv).
        if p.from_spirv {
            return Ok(-1);
        }
        if program_interface == GL_UNIFORM {
            return Ok(p.uniform_location_names.get(name).map_or(-1, |l| *l as i32));
        }
        if let Some((stage, true)) = si {
            return Ok(subroutine_uniform_location(l.stages.get(&stage).and_then(|s| s.subroutines.as_ref()), name) as i32);
        }
        if name.starts_with("gl_") {
            return Ok(-1);
        }
        let list = interface_resources(p, program_interface, FN).unwrap_or_default();
        Ok(io_location(&list, name) as i32)
    }

    /// `glGetProgramResourceLocationIndex`.
    pub fn get_program_resource_location_index(&mut self, program: u32, program_interface: GLenum, name: &str) -> GlResult<i32> {
        const FN: &str = "glGetProgramResourceLocationIndex";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        if program_interface != GL_PROGRAM_OUTPUT {
            return Err(GlError::invalid_enum(format!("{FN}: interface must be GL_PROGRAM_OUTPUT")));
        }
        let (true, Some(l)) = (p.link_status, layout_of(p)) else {
            return Err(GlError::invalid_operation(format!("{FN}: program is not linked")));
        };
        if name.starts_with("gl_") || !l.stages.contains_key(&ShaderStage::Fragment) || p.from_spirv {
            return Ok(-1);
        }
        let list = interface_resources(p, program_interface, FN).unwrap_or_default();
        if io_location(&list, name) < 0 {
            return Ok(-1);
        }
        let base = match strip_index_suffix(name) {
            Some((b, _)) => b,
            None => name,
        };
        Ok(resource_index(&list, base).map_or(-1, |i| list[i].prop(GL_LOCATION_INDEX).num(-1) as i32))
    }
}
