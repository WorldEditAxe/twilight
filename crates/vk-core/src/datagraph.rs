//! Data graphs (`VK_ARM_data_graph`, `VK_ARM_data_graph_instruction_set_tosa`): pipelines that run a graph of TOSA operators on tensors.
//!
//! A graph pipeline is made from a SPIR-V module that holds the graph (`OpGraphARM`, the `TOSA.001000.1` instruction set), parsed by
//! [`vk_shader::spirv_graph::parse_graph`] with the specialization constants applied. The tensors the graph reads and writes are the
//! application's, named by (set, binding) and described when the pipeline is made, with the sizes, strides and tiling the application will
//! bind; the constants come with the create info. A dispatch runs the graph on the host ([`crate::tosa`]) over the tensors of the descriptor
//! sets bound to `VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM`, the way `vkCmdCopyTensorARM` moves tensors on the host: the arithmetic of the
//! operators (8-bit and 48-bit integers, a half float rounded after every operation, strides that leave gaps) is what the conformance
//! reference computes and WGSL cannot promise.
//!
//! A session (`VkDataGraphPipelineSessionARM`) is the memory a pipeline's dispatches use between operators. The intermediate tensors of the
//! host interpreter live in host memory, so the memory the application binds to the session is accepted and recorded, and holds nothing.

use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::{Arc, Mutex};

use vk_shader::spirv_graph::{parse_graph, GraphModule, GraphSource};
use vk_types::*;

use crate::handle::np_handle;
use crate::memory::DeviceMemory;
use crate::pipeline::{Pipeline, ShaderModule};
use crate::tensor::{max_size, Shape};
use crate::tosa::{self, HostTensor};
use crate::util::{diag, find, slice};

/// The bytes of a pipeline identifier (`VK_DATA_GRAPH_PIPELINE_PROPERTY_IDENTIFIER_ARM`).
pub const IDENTIFIER_SIZE: usize = 16;

/// Bytes of alignment of the memory of a session.
pub const SESSION_ALIGNMENT: u64 = 256;

/// A tensor a graph pipeline reads or writes: where it is bound and what it looks like.
#[derive(Clone, Debug)]
pub struct Resource {
    pub set: u32,
    pub binding: u32,
    pub element: u32,
    pub format: VkFormat,
    pub tiling: VkTensorTilingARM,
    pub shape: Shape,
}

/// A graph pipeline's contents.
pub struct DataGraph {
    pub module: GraphModule,
    pub resources: Vec<Resource>,
    /// The constants of the pipeline by id, read from their data with the strides of their descriptions.
    pub constants: HashMap<u32, HostTensor>,
    /// What the pipeline cache knows the pipeline by: the module, its specialization, the resources and the constants.
    pub key: [u8; 16],
    pub flags: VkPipelineCreateFlags2,
    pub log: String,
    /// The bytes of the tensors between operators.
    pub transient: u64,
}

/// A 128-bit digest (two FNV-1a runs with different bases).
pub struct Digest(u64, u64);

impl Default for Digest {
    fn default() -> Self {
        Digest(0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4)
    }
}

impl Digest {
    pub fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
            self.1 = (self.1 ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5);
        }
    }

    pub fn number(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    pub fn finish(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.0.to_le_bytes());
        out[8..].copy_from_slice(&self.1.to_le_bytes());
        out
    }
}

impl DataGraph {
    /// The graph a create info describes.
    ///
    /// # Safety
    /// `ci` must be a valid create info whose chain and arrays are valid.
    pub unsafe fn from_create_info(ci: &VkDataGraphPipelineCreateInfoARM) -> Result<DataGraph, VkResult> {
        // SAFETY: a valid chain.
        let Some(info) = (unsafe { find::<VkDataGraphPipelineShaderModuleCreateInfoARM>(ci.pNext) }) else {
            diag("a data graph pipeline needs a VkDataGraphPipelineShaderModuleCreateInfoARM");
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        };
        let words: Vec<u32> = if info.module.0 != 0 {
            // SAFETY: a live module.
            unsafe { ShaderModule::from_vk(info.module) }.words.to_vec()
        } else if let Some(m) = unsafe { find::<VkShaderModuleCreateInfo>(ci.pNext) } {
            // SAFETY: `codeSize` bytes of code.
            unsafe { slice(m.pCode, (m.codeSize / 4) as u32) }.to_vec()
        } else {
            diag("a data graph pipeline names no shader module and chains no VkShaderModuleCreateInfo");
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        };
        let entry = if info.pName.is_null() {
            None
        } else {
            // SAFETY: a NUL-terminated name.
            Some(unsafe { CStr::from_ptr(info.pName as *const c_char) }.to_string_lossy().into_owned())
        };

        // The specialization constants by id, as numbers (a boolean is a 32-bit word).
        let mut spec: HashMap<u32, u64> = HashMap::new();
        let mut digest = Digest::default();
        digest.bytes(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        digest.bytes(entry.as_deref().unwrap_or("").as_bytes());
        if !info.pSpecializationInfo.is_null() {
            // SAFETY: a valid specialization info.
            let s = unsafe { &*info.pSpecializationInfo };
            let data: &[u8] = if s.pData.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(s.pData as *const u8, s.dataSize) } };
            let mut entries: Vec<&VkSpecializationMapEntry> = unsafe { slice(s.pMapEntries, s.mapEntryCount) }.iter().collect();
            entries.sort_by_key(|e| e.constantID);
            for e in entries {
                let Some(bytes) = data.get(e.offset as usize..e.offset as usize + e.size) else {
                    diag(&format!("the specialization constant {} reads past the data", e.constantID));
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                };
                let mut v = [0u8; 8];
                let n = bytes.len().min(8);
                v[..n].copy_from_slice(&bytes[..n]);
                spec.insert(e.constantID, u64::from_le_bytes(v));
                digest.number(u64::from(e.constantID));
                digest.bytes(bytes);
            }
        }

        let module = parse_graph(&words, entry.as_deref(), &|id| spec.get(&id).copied()).map_err(|e| {
            diag(&format!("the data graph module is not a graph this device runs: {}", e.message));
            VK_ERROR_INITIALIZATION_FAILED
        })?;
        for node in &module.nodes {
            if !tosa::supported(node.op) {
                diag(&format!("the TOSA operator {} ({}) is not supported", tosa::name(node.op), node.op));
                return Err(VK_ERROR_FEATURE_NOT_PRESENT);
            }
        }

        // The tensors of the application.
        let mut resources = Vec::new();
        // SAFETY: `resourceInfoCount` infos.
        for ri in unsafe { slice(ci.pResourceInfos, ci.resourceInfoCount) } {
            // SAFETY: a valid chain.
            let Some(desc) = (unsafe { find::<VkTensorDescriptionARM>(ri.pNext) }) else {
                diag("a data graph resource info has no tensor description");
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            };
            // SAFETY: a valid description.
            let shape = unsafe { Shape::from_description(desc, max_size(u64::MAX))? };
            resources.push(Resource { set: ri.descriptorSet, binding: ri.binding, element: ri.arrayElement, format: desc.format, tiling: desc.tiling, shape });
        }
        for r in &resources {
            digest.number((u64::from(r.set) << 32) | u64::from(r.binding));
            digest.number(u64::from(r.element));
            digest.number(r.format as u64);
            digest.number(r.tiling as u64);
            for (d, s) in r.shape.dims.iter().zip(&r.shape.strides) {
                digest.number(*d);
                digest.number(*s);
            }
        }
        for i in module.inputs.iter().chain(&module.outputs) {
            let Some(r) = resources.iter().find(|r| r.set == i.set && r.binding == i.binding) else {
                diag(&format!("the graph tensor {} (set {}, binding {}) has no resource info", i.name, i.set, i.binding));
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            };
            let dims: Vec<usize> = r.shape.dims.iter().map(|&d| d as usize).collect();
            if dims != i.ty.shape || r.shape.element != tosa::element_size(i.ty.elem) as u64 {
                diag(&format!(
                    "the graph tensor {} is {:?} of {:?} but its resource info describes {:?} of {} byte elements",
                    i.name, i.ty.shape, i.ty.elem, dims, r.shape.element
                ));
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
        }

        // The constants.
        let mut constants = HashMap::new();
        // SAFETY: `constantCount` constants.
        for c in unsafe { slice(info.pConstants, info.constantCount) } {
            // SAFETY: a valid chain.
            let Some(desc) = (unsafe { find::<VkTensorDescriptionARM>(c.pNext) }) else {
                diag(&format!("the constant {} has no tensor description", c.id));
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            };
            // SAFETY: a valid description.
            let shape = unsafe { Shape::from_description(desc, max_size(u64::MAX))? };
            if c.pConstantData.is_null() {
                diag(&format!("the constant {} has no data", c.id));
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            // SAFETY: the data holds the tensor the description says.
            let mem = unsafe { std::slice::from_raw_parts(c.pConstantData as *const u8, shape.size as usize) };
            digest.number(u64::from(c.id));
            digest.number(desc.format as u64);
            digest.bytes(mem);
            let used = module.values.iter().find(|v| matches!(v.source, GraphSource::Constant(id) if id == c.id));
            let Some(used) = used else { continue };
            if used.ty.shape.iter().product::<usize>() as u64 != shape.elements() || tosa::element_size(used.ty.elem) as u64 != shape.element {
                diag(&format!("the constant {} is {:?} of {:?} but its description is {:?} of {} byte elements", c.id, used.ty.shape, used.ty.elem, shape.dims, shape.element));
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            let strides: Vec<usize> = shape.strides.iter().map(|&s| s as usize).collect();
            let dims: Vec<usize> = shape.dims.iter().map(|&d| d as usize).collect();
            let mut t = HostTensor::load(used.ty.elem, &dims, &strides, mem);
            t.shape = used.ty.shape.clone();
            constants.insert(c.id, t);
        }
        for v in &module.values {
            if let GraphSource::Constant(id) = v.source {
                if !constants.contains_key(&id) {
                    diag(&format!("the graph constant {id} has no data"));
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                }
            }
        }

        // What lives between operators.
        let transient = module
            .values
            .iter()
            .enumerate()
            .filter(|(i, v)| matches!(v.source, GraphSource::Node(_)) && !module.output_values.contains(i))
            .map(|(_, v)| v.ty.elements() as u64 * tosa::element_size(v.ty.elem) as u64)
            .map(|b| crate::util::align_up(b, 16))
            .sum();

        let ops: Vec<&str> = module.nodes.iter().map(|n| tosa::name(n.op)).collect();
        let log = format!(
            "TOSA graph \"{}\": {} input(s), {} output(s), {} constant(s), operators {}; run by the host interpreter, {} bytes between operators\n",
            module.name,
            module.inputs.len(),
            module.outputs.len(),
            constants.len(),
            ops.join(", "),
            transient
        );
        Ok(DataGraph { module, resources, constants, key: digest.finish(), flags: ci.flags, log, transient })
    }

    /// The identifier of the pipeline: its key, with no byte that is 0x7F.
    pub fn identifier(&self) -> [u8; IDENTIFIER_SIZE] {
        let mut id = self.key;
        for b in &mut id {
            if *b == 0x7F {
                *b = 0x7E;
            }
        }
        id
    }

    /// The properties `vkGetDataGraphPipelineAvailablePropertiesARM` lists.
    pub fn available_properties() -> [VkDataGraphPipelinePropertyARM; 2] {
        [VK_DATA_GRAPH_PIPELINE_PROPERTY_CREATION_LOG_ARM, VK_DATA_GRAPH_PIPELINE_PROPERTY_IDENTIFIER_ARM]
    }

    /// Whether the property `p` is text, and its bytes (a text ends with NUL).
    pub fn property(&self, p: VkDataGraphPipelinePropertyARM) -> Option<(bool, Vec<u8>)> {
        match p {
            VK_DATA_GRAPH_PIPELINE_PROPERTY_CREATION_LOG_ARM => {
                let mut v = self.log.clone().into_bytes();
                v.push(0);
                Some((true, v))
            }
            VK_DATA_GRAPH_PIPELINE_PROPERTY_IDENTIFIER_ARM => Some((false, self.identifier().to_vec())),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------------------------------------------

/// The memory bound to one object of a bind point of a session.
pub struct BoundMemory {
    pub bind_point: VkDataGraphPipelineSessionBindPointARM,
    pub object: u32,
    pub memory: Arc<DeviceMemory>,
    pub offset: u64,
}

/// `VkDataGraphPipelineSessionARM`.
pub struct Session {
    pub pipeline: Arc<Pipeline>,
    pub flags: VkDataGraphPipelineSessionCreateFlagsARM,
    pub bound: Mutex<Vec<BoundMemory>>,
}

np_handle!(Session, VkDataGraphPipelineSessionARM);

impl Session {
    /// The graph of the session's pipeline.
    pub fn graph(&self) -> Option<&Arc<DataGraph>> {
        match &self.pipeline.kind {
            crate::pipeline::Kind::DataGraph(g) => Some(g),
            _ => None,
        }
    }

    /// The bind points the session has: one for the tensors between operators, when there are any.
    pub fn bind_points(&self) -> Vec<VkDataGraphPipelineSessionBindPointRequirementARM> {
        match self.graph() {
            Some(g) if g.transient > 0 => vec![VkDataGraphPipelineSessionBindPointRequirementARM {
                sType: VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM,
                pNext: std::ptr::null_mut(),
                bindPoint: VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM,
                bindPointType: VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM,
                numObjects: 1,
            }],
            _ => Vec::new(),
        }
    }

    /// The memory the object `object` of the bind point `bind_point` needs.
    pub fn requirements(&self, bind_point: VkDataGraphPipelineSessionBindPointARM, object: u32) -> VkMemoryRequirements {
        let size = match self.graph() {
            Some(g) if bind_point == VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM && object == 0 => crate::util::align_up(g.transient, SESSION_ALIGNMENT),
            _ => 0,
        };
        VkMemoryRequirements { size, alignment: SESSION_ALIGNMENT, memoryTypeBits: if size == 0 { 0 } else { crate::memory::UNPROTECTED_TYPE_BITS } }
    }

    /// Records the memory bound to an object; false for a bind point or object the session does not have.
    pub fn bind(&self, bind_point: VkDataGraphPipelineSessionBindPointARM, object: u32, memory: Arc<DeviceMemory>, offset: u64) -> bool {
        if self.bind_points().iter().all(|b| b.bindPoint != bind_point) || object != 0 {
            return false;
        }
        let mut bound = crate::util::lock(&self.bound);
        bound.retain(|b| !(b.bind_point == bind_point && b.object == object));
        bound.push(BoundMemory { bind_point, object, memory, offset });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    /// The opcodes and decorations the module below uses.
    #[allow(non_upper_case_globals, non_snake_case)]
    mod Op {
        pub const ExtInstImport: u32 = 11;
        pub const ExtInst: u32 = 12;
        pub const Capability: u32 = 17;
        pub const TypeInt: u32 = 21;
        pub const TypeArray: u32 = 28;
        pub const TypePointer: u32 = 32;
        pub const Constant: u32 = 43;
        pub const ConstantComposite: u32 = 44;
        pub const Variable: u32 = 59;
        pub const Decorate: u32 = 71;
        pub const TypeTensorARM: u32 = 4163;
        pub const GraphConstantARM: u32 = 4181;
        pub const GraphEntryPointARM: u32 = 4182;
        pub const GraphARM: u32 = 4183;
        pub const GraphInputARM: u32 = 4184;
        pub const GraphSetOutputARM: u32 = 4185;
        pub const GraphEndARM: u32 = 4186;
        pub const TypeGraphARM: u32 = 4190;
    }
    #[allow(non_upper_case_globals, non_snake_case)]
    mod Decoration {
        pub const Binding: u32 = 33;
        pub const DescriptorSet: u32 = 34;
    }

    fn ins(op: u32, ops: &[u32]) -> Vec<u32> {
        let mut v = vec![((ops.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(ops);
        v
    }

    fn string(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// A graph of one input of 2x2 `i32` elements and a constant (id 3) of the same type: their `ADD` is the output.
    fn module() -> Vec<u32> {
        let (tosa, i32t, c2, shape_t, shape, tt, ptr, vin, vout, gt, g) = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        let (inp, cst, add, idx0, idx1, cid) = (12, 13, 14, 15, 16, 17);
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 40, 0];
        m.extend(ins(Op::Capability, &[4191]));
        let mut imp = vec![tosa];
        imp.extend(string("TOSA.001000.1"));
        m.extend(ins(Op::ExtInstImport, &imp));
        let mut ep = vec![g];
        ep.extend(string("main"));
        ep.extend([vin, vout]);
        m.extend(ins(Op::GraphEntryPointARM, &ep));
        for (v, binding) in [(vin, 0), (vout, 1)] {
            m.extend(ins(Op::Decorate, &[v, Decoration::Binding, binding]));
            m.extend(ins(Op::Decorate, &[v, Decoration::DescriptorSet, 0]));
        }
        m.extend(ins(Op::TypeInt, &[i32t, 32, 0]));
        m.extend(ins(Op::Constant, &[i32t, c2, 2]));
        m.extend(ins(Op::TypeArray, &[shape_t, i32t, c2]));
        m.extend(ins(Op::ConstantComposite, &[shape_t, shape, c2, c2]));
        m.extend(ins(Op::TypeTensorARM, &[tt, i32t, c2, shape]));
        m.extend(ins(Op::TypePointer, &[ptr, 0, tt]));
        m.extend(ins(Op::Variable, &[ptr, vin, 0]));
        m.extend(ins(Op::Variable, &[ptr, vout, 0]));
        m.extend(ins(Op::TypeGraphARM, &[gt, 1, tt, tt]));
        m.extend(ins(Op::Constant, &[i32t, idx0, 0]));
        m.extend(ins(Op::Constant, &[i32t, idx1, 1]));
        m.extend(ins(Op::Constant, &[i32t, cid, 3]));
        // (The graph constants are in the module, before the graph, as the CTS writes them.)
        m.extend(ins(Op::GraphConstantARM, &[tt, cst, 3]));
        m.extend(ins(Op::GraphARM, &[gt, g]));
        m.extend(ins(Op::GraphInputARM, &[tt, inp, idx0]));
        m.extend(ins(Op::ExtInst, &[tt, add, tosa, 14, inp, cst]));
        m.extend(ins(Op::GraphSetOutputARM, &[add, idx0]));
        m.extend(ins(Op::GraphEndARM, &[]));
        m
    }

    fn graph(strides: Option<[i64; 2]>, constant: [i32; 4]) -> Result<DataGraph, VkResult> {
        let words = module();
        let dims = [2i64, 2];
        let desc = |strides: Option<&[i64; 2]>| VkTensorDescriptionARM {
            sType: VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
            pNext: std::ptr::null(),
            tiling: VK_TENSOR_TILING_LINEAR_ARM,
            format: VK_FORMAT_R32_SINT,
            dimensionCount: 2,
            pDimensions: dims.as_ptr(),
            pStrides: strides.map_or(std::ptr::null(), |s| s.as_ptr()),
            usage: VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM,
        };
        let (d_in, d_out, d_const) = (desc(strides.as_ref()), desc(None), desc(None));
        let resource = |d: &VkTensorDescriptionARM, binding| VkDataGraphPipelineResourceInfoARM {
            sType: VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_ARM,
            pNext: d as *const _ as *const c_void,
            descriptorSet: 0,
            binding,
            arrayElement: 0,
        };
        let resources = [resource(&d_in, 0), resource(&d_out, 1)];
        let constant_data = constant;
        let constants = [VkDataGraphPipelineConstantARM {
            sType: VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_ARM,
            pNext: &d_const as *const _ as *const c_void,
            id: 3,
            pConstantData: constant_data.as_ptr() as *const c_void,
        }];
        let code = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            codeSize: words.len() * 4,
            pCode: words.as_ptr(),
        };
        let info = VkDataGraphPipelineShaderModuleCreateInfoARM {
            sType: VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SHADER_MODULE_CREATE_INFO_ARM,
            pNext: &code as *const _ as *const c_void,
            module: VkShaderModule(0),
            pName: c"main".as_ptr(),
            pSpecializationInfo: std::ptr::null(),
            constantCount: 1,
            pConstants: constants.as_ptr(),
        };
        let ci = VkDataGraphPipelineCreateInfoARM {
            sType: VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CREATE_INFO_ARM,
            pNext: &info as *const _ as *const c_void,
            flags: 0,
            layout: VkPipelineLayout(0),
            resourceInfoCount: 2,
            pResourceInfos: resources.as_ptr(),
        };
        // SAFETY: a create info made above, whose arrays outlive the call.
        unsafe { DataGraph::from_create_info(&ci) }
    }

    #[test]
    fn a_create_info_makes_a_graph_that_runs() {
        let g = graph(None, [10, 20, 30, 40]).unwrap();
        assert_eq!((g.module.inputs.len(), g.module.outputs.len(), g.module.nodes.len()), (1, 1, 1));
        assert_eq!(g.transient, 0);
        let input = HostTensor::from_ints(vk_shader::spirv_graph::GraphElem::I32, vec![2, 2], vec![1, 2, 3, 4]);
        let out = tosa::run(&g.module, &[input], &g.constants).unwrap();
        assert_eq!(out[0].data, tosa::Data::Int(vec![11, 22, 33, 44]));
        assert!(g.log.contains("ADD"));
    }

    #[test]
    fn the_key_names_what_the_pipeline_cache_knows_a_pipeline_by() {
        let a = graph(None, [10, 20, 30, 40]).unwrap();
        // The same create info is the same pipeline.
        assert_eq!(a.key, graph(None, [10, 20, 30, 40]).unwrap().key);
        // Other strides of an input, or another constant, are another one.
        assert_ne!(a.key, graph(Some([24, 4]), [10, 20, 30, 40]).unwrap().key);
        assert_ne!(a.key, graph(None, [10, 20, 30, 41]).unwrap().key);
        // The identifier has no 0x7F byte, whatever the key.
        let mut g = graph(None, [10, 20, 30, 40]).unwrap();
        g.key = [0x7F; 16];
        assert!(!g.identifier().contains(&0x7F));
    }

    #[test]
    fn properties_are_the_log_and_the_identifier() {
        let g = graph(None, [1, 2, 3, 4]).unwrap();
        let (text, log) = g.property(VK_DATA_GRAPH_PIPELINE_PROPERTY_CREATION_LOG_ARM).unwrap();
        assert!(text && log.last() == Some(&0) && !log.contains(&0x7F));
        let (text, id) = g.property(VK_DATA_GRAPH_PIPELINE_PROPERTY_IDENTIFIER_ARM).unwrap();
        assert!(!text && id.len() == IDENTIFIER_SIZE);
        assert!(g.property(1_000_676_000).is_none());
    }
}
