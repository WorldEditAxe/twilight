//! Pipelines with a mesh shader (and a task shader).
//!
//! WebGPU has neither stage: the task shader and the mesh shader run as compute passes ahead of the draw, and the draw reads the
//! vertices the mesh shader made through the list of its primitives (see `vk_shader::mesh` for the shaders). This is what a
//! pipeline keeps of that: the stages as the generators take them, and the WebGPU layouts and pipelines of the passes for the draws
//! it is used with.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use vk_shader::{BindingMap, MeshFacts, MeshInput, MeshPassOptions, StageRef, TaskFacts};
use vk_types::*;

use crate::descriptor::GroupSpec;
use crate::device::Device;
use crate::geometry::StageData;
use crate::pipeline::StageSetup;
use crate::tessellation::{compute_pass, standalone_pass, TessPass};
use crate::util::{diag, lock};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MeshPass {
    /// The mesh shader (with a task shader before it), counting the primitives it makes when asked to.
    Mesh(MeshPassOptions),
    Task,
}

/// The WebGPU objects for one assignment of unfilterable-float bindings (see `Pipeline::binding_variant`).
pub struct MeshVariant {
    /// The application groups of the passes of the mesh stage and of the task stage.
    mesh: Arc<Vec<GroupSpec>>,
    task: Option<Arc<Vec<GroupSpec>>>,
    passes: Mutex<HashMap<MeshPass, Arc<TessPass>>>,
}

pub struct Mesh {
    pub facts: MeshFacts,
    /// What the task shader declares (the pipeline has one).
    pub task_facts: Option<TaskFacts>,
    /// The WebGPU group the emulation buffers are bound to.
    pub extra_group: u32,
    mesh: StageData,
    task: Option<StageData>,
    variants: Mutex<HashMap<u64, Arc<MeshVariant>>>,
    modules: Mutex<HashMap<MeshPass, Arc<vk_shader::PassModule>>>,
    prefix: Mutex<Option<Arc<TessPass>>>,
}

/// What `build` needs of the pipeline's stages: the mesh stage, and the task stage when there is one, with the binding maps the
/// groups gave them.
pub(crate) struct MeshStages<'a> {
    pub mesh: (&'a StageSetup, &'a BindingMap),
    pub task: Option<(&'a StageSetup, &'a BindingMap)>,
}

impl Mesh {
    /// The variant for the application groups `groups` (the key is the mask of unfilterable-float bindings).
    pub fn variant(&self, dev: &Device, groups: &[GroupSpec], mask: u64) -> Arc<MeshVariant> {
        if let Some(v) = lock(&self.variants).get(&mask) {
            return v.clone();
        }
        // (Each pass binds just the descriptors of its own stage.)
        let v = Arc::new(MeshVariant {
            mesh: crate::descriptor::stage_groups(dev, groups, &self.mesh.map),
            task: self.task.as_ref().map(|t| crate::descriptor::stage_groups(dev, groups, &t.map)),
            passes: Mutex::new(HashMap::new()),
        });
        lock(&self.variants).insert(mask, v.clone());
        v
    }

    fn input<'a>(&'a self) -> MeshInput<'a> {
        let stage = |s: &'a StageData| StageRef { words: &s.words, entry: &s.entry, spec: &s.spec, robust: s.map.robust };
        MeshInput {
            mesh: stage(&self.mesh),
            task: self.task.as_ref().map(stage),
            mesh_map: &self.mesh.map,
            task_map: self.task.as_ref().map(|t| &t.map),
            extra_group: self.extra_group,
        }
    }

    /// The module of the pass `key`; `None` when it cannot be made.
    fn module(&self, key: MeshPass) -> Option<Arc<vk_shader::PassModule>> {
        if let Some(m) = lock(&self.modules).get(&key) {
            return Some(m.clone());
        }
        let input = self.input();
        let result = match key {
            MeshPass::Mesh(opts) => vk_shader::mesh_pass(&input, self.task.is_some(), &opts),
            MeshPass::Task => vk_shader::task_pass(&input),
        };
        let m = match result {
            Ok(m) => Arc::new(m),
            Err(e) => {
                diag(&format!("mesh pass: {e}"));
                return None;
            }
        };
        if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("vk-core: ---- WGSL of mesh pass {key:?}\n{}\nvk-core: ---- end", m.wgsl);
        }
        lock(&self.modules).insert(key, m.clone());
        Some(m)
    }

    /// The pass that turns the counts of the task workgroups into the first mesh workgroup of each (it binds nothing of the
    /// application's).
    pub fn prefix(&self, dev: &Device) -> Arc<TessPass> {
        lock(&self.prefix).get_or_insert_with(|| standalone_pass(dev, &vk_shader::prefix_pass(), "vk mesh prefix")).clone()
    }
}

impl MeshVariant {
    /// The application groups of the mesh pass and of the task pass (when the pipeline has a task shader).
    pub(crate) fn pass_groups(&self) -> (&[GroupSpec], Option<&[GroupSpec]>) {
        (&self.mesh, self.task.as_ref().map(|t| t.as_slice()))
    }

    /// The compute pass `key` for this variant (created on first use); `None` when its module cannot be made.
    pub fn pass(&self, dev: &Device, m: &Mesh, key: MeshPass) -> Option<Arc<TessPass>> {
        if let Some(p) = lock(&self.passes).get(&key) {
            return Some(p.clone());
        }
        let module = m.module(key)?;
        let (groups, label) = match key {
            MeshPass::Mesh(_) => (&self.mesh, "vk mesh pass"),
            MeshPass::Task => (self.task.as_ref()?, "vk task pass"),
        };
        let p = compute_pass(dev, groups, m.extra_group, &module, label);
        lock(&self.passes).insert(key, p.clone());
        Some(p)
    }
}

/// Generates the passes of a pipeline with a mesh shader.
pub(crate) fn build(dev: &Device, stages: &MeshStages, extra_group: u32) -> Result<Mesh, VkResult> {
    if extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
        diag("a pipeline with a mesh shader needs one more descriptor set than the device allows");
        return Err(VK_ERROR_TOO_MANY_OBJECTS);
    }
    let mesh = StageData::new(stages.mesh.0, stages.mesh.1);
    let task = stages.task.map(|(s, map)| StageData::new(s, map));
    fn stage(s: &StageData) -> StageRef<'_> {
        StageRef { words: &s.words, entry: &s.entry, spec: &s.spec, robust: s.map.robust }
    }
    let facts = vk_shader::mesh_facts(&stage(&mesh)).map_err(|e| {
        diag(&format!("mesh shader: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    let task_facts = match &task {
        Some(t) => Some(vk_shader::task_facts(&stage(t)).map_err(|e| {
            diag(&format!("task shader: {e}"));
            VK_ERROR_INVALID_SHADER_NV
        })?),
        None => None,
    };
    let m = Mesh {
        facts,
        task_facts,
        extra_group,
        mesh,
        task,
        variants: Mutex::new(HashMap::new()),
        modules: Mutex::new(HashMap::new()),
        prefix: Mutex::new(None),
    };
    // (A module that cannot be made is a pipeline that cannot be created.)
    m.module(MeshPass::Mesh(MeshPassOptions { count: false })).ok_or(VK_ERROR_INVALID_SHADER_NV)?;
    if m.task.is_some() {
        m.module(MeshPass::Task).ok_or(VK_ERROR_INVALID_SHADER_NV)?;
    }
    Ok(m)
}

/// The most vertices and the most primitives a mesh workgroup may output, the memory its outputs may take, and the payload a task
/// workgroup may hand over (the outputs, the records and the lists the passes write are storage buffers, so these only bound what
/// one workgroup needs of them). The memory holds the 2048 vertices of a position and a point size (32 bytes) that the tests of the
/// limits fill; a workgroup that fills it with locations instead outputs more of them than the 30 inter-stage variables of the
/// adapter hold, and the fragment shader reads the ones past those from the vertex records (`vk_shader::Barycentric::spilled`).
const MAX_OUTPUT: u32 = 2048;
const MAX_OUTPUT_MEMORY: u32 = 65536;
const MAX_PAYLOAD: u32 = 16384;
/// The workgroup storage a task or mesh pass keeps for itself: the launch the task shader emits (`_wt_dim`) or the counts the mesh
/// shader sets (`_wm_cnt`), rounded up.
const RESERVED: u32 = 16;
/// The workgroup memory every device offers task and mesh shaders, in all (`maxTaskPayloadAndSharedMemorySize`).
const SHARED_MEMORY: u32 = 32768;

/// Whether the workgroup memory of the task and mesh shaders of an adapter with `limits` is in a buffer.
pub fn shared_in_buffer(limits: &gpu::Limits) -> bool {
    (limits.max_compute_workgroup_storage_size as u32).saturating_sub(RESERVED) < SHARED_MEMORY
}

/// Whether every fragment input of a mesh pipeline is read from the vertex records, however few there are (the environment has
/// `VK_TWILIGHT_MESH_SPILL`): to run the tests on the path of the inputs that do not fit the inter-stage variables.
pub fn spill_all() -> bool {
    std::env::var_os("VK_TWILIGHT_MESH_SPILL").is_some()
}

/// `VkPhysicalDeviceMeshShaderPropertiesEXT`. The invocations of a workgroup and its shared memory are the device's compute ones (the
/// task and the mesh shader are compute shaders here), its dimensions only have to give that many invocations (the passes run
/// one-dimensional workgroups); the task payload is a variable of the task shader's workgroup storage
/// (so it shares that storage with the task shader's own), the mesh shader reads it from a buffer; the outputs of a workgroup are
/// in buffers too, so no limit applies to their sizes but the ones above.
pub fn properties(pd: &crate::instance::PhysicalDevice, v: &mut VkPhysicalDeviceMeshShaderPropertiesEXT, views: u32) {
    let l = pd.adapter.limits();
    let storage = (l.max_compute_workgroup_storage_size as u32).saturating_sub(RESERVED);
    let invocations = (l.max_compute_invocations_per_workgroup as u32).min(l.max_compute_workgroup_size_x as u32);
    let size = [invocations; 3];
    let groups = [vk_shader::MESH_GROUP_COUNT; 3];
    v.maxTaskWorkGroupTotalCount = vk_shader::MESH_GROUP_TOTAL;
    v.maxTaskWorkGroupCount = groups;
    v.maxTaskWorkGroupInvocations = invocations;
    v.maxTaskWorkGroupSize = size;
    // (What the adapter's workgroup storage has no room for is in a buffer: see `vk_shader::Robust::shared_in_buffer`.)
    let storage = if shared_in_buffer(pd.adapter.limits()) { SHARED_MEMORY } else { storage };
    v.maxTaskPayloadSize = MAX_PAYLOAD.min(storage);
    v.maxTaskSharedMemorySize = storage;
    v.maxTaskPayloadAndSharedMemorySize = storage;
    v.maxMeshWorkGroupTotalCount = vk_shader::MESH_GROUP_TOTAL;
    v.maxMeshWorkGroupCount = groups;
    v.maxMeshWorkGroupInvocations = invocations;
    v.maxMeshWorkGroupSize = size;
    v.maxMeshSharedMemorySize = storage;
    v.maxMeshPayloadAndSharedMemorySize = v.maxMeshSharedMemorySize + v.maxTaskPayloadSize;
    v.maxMeshOutputMemorySize = MAX_OUTPUT_MEMORY;
    v.maxMeshPayloadAndOutputMemorySize = v.maxMeshOutputMemorySize + MAX_PAYLOAD;
    // (A vertex's outputs are all stored, and the fragment shader reads the ones the adapter has no inter-stage variable for from the
    // records: see `vk_shader::Barycentric::spilled`.)
    v.maxMeshOutputComponents = 128;
    v.maxMeshOutputVertices = MAX_OUTPUT;
    v.maxMeshOutputPrimitives = MAX_OUTPUT;
    // (The layer is a word of the primitive's record, read by the draw, which has as many layers as the framebuffer has.)
    v.maxMeshOutputLayers = l.max_texture_array_layers as u32;
    v.maxMeshMultiviewViewCount = views;
    v.meshOutputPerVertexGranularity = 1;
    v.meshOutputPerPrimitiveGranularity = 1;
    v.maxPreferredTaskWorkGroupInvocations = invocations.min(64);
    v.maxPreferredMeshWorkGroupInvocations = invocations.min(64);
    v.prefersLocalInvocationVertexOutput = 1;
    v.prefersLocalInvocationPrimitiveOutput = 1;
    v.prefersCompactVertexOutput = 0;
    v.prefersCompactPrimitiveOutput = 0;
}

/// `VkPhysicalDeviceMeshShaderPropertiesNV`: the same limits as the EXT structure's, as the NV extension states them.
pub fn properties_nv(pd: &crate::instance::PhysicalDevice, v: &mut VkPhysicalDeviceMeshShaderPropertiesNV, views: u32) {
    // SAFETY: plain data; `properties` sets every field.
    let mut e: VkPhysicalDeviceMeshShaderPropertiesEXT = unsafe { core::mem::zeroed() };
    properties(pd, &mut e, views);
    // (The workgroups of an NV draw are a row, `maxDrawMeshTasksCount` of them at most; a task workgroup launches a row too.)
    v.maxDrawMeshTasksCount = e.maxMeshWorkGroupCount[0];
    v.maxTaskWorkGroupInvocations = e.maxTaskWorkGroupInvocations;
    v.maxTaskWorkGroupSize = e.maxTaskWorkGroupSize;
    v.maxTaskTotalMemorySize = e.maxTaskPayloadAndSharedMemorySize;
    v.maxTaskOutputCount = e.maxMeshWorkGroupCount[0];
    v.maxMeshWorkGroupInvocations = e.maxMeshWorkGroupInvocations;
    v.maxMeshWorkGroupSize = e.maxMeshWorkGroupSize;
    // (The outputs are in buffers: the shared memory and the output memory are both there, side by side.)
    v.maxMeshTotalMemorySize = e.maxMeshSharedMemorySize + e.maxMeshOutputMemorySize;
    v.maxMeshOutputVertices = e.maxMeshOutputVertices;
    v.maxMeshOutputPrimitives = e.maxMeshOutputPrimitives;
    v.maxMeshMultiviewViewCount = e.maxMeshMultiviewViewCount;
    v.meshOutputPerVertexGranularity = e.meshOutputPerVertexGranularity;
    v.meshOutputPerPrimitiveGranularity = e.meshOutputPerPrimitiveGranularity;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn properties_of_null_device(views: u32) -> (VkPhysicalDeviceMeshShaderPropertiesEXT, gpu::Limits) {
        let (dev, _null) = crate::testutil::test_device_null();
        // SAFETY: plain data; `properties` sets every field.
        let mut p: VkPhysicalDeviceMeshShaderPropertiesEXT = unsafe { core::mem::zeroed() };
        properties(&dev.physical, &mut p, views);
        (p, dev.adapter.limits().clone())
    }

    #[test]
    fn the_workgroups_of_the_task_and_mesh_shaders_are_the_adapters_compute_ones_less_what_the_passes_keep() {
        let (p, l) = properties_of_null_device(6);
        let invocations = (l.max_compute_invocations_per_workgroup as u32).min(l.max_compute_workgroup_size_x as u32);
        let storage = l.max_compute_workgroup_storage_size as u32 - RESERVED;
        assert_eq!((p.maxTaskWorkGroupInvocations, p.maxMeshWorkGroupInvocations), (invocations, invocations));
        // (The passes run one-dimensional workgroups: any dimension may hold all the invocations.)
        assert_eq!((p.maxTaskWorkGroupSize, p.maxMeshWorkGroupSize), ([invocations; 3], [invocations; 3]));
        let storage = if shared_in_buffer(&l) { SHARED_MEMORY } else { storage };
        assert_eq!((p.maxTaskSharedMemorySize, p.maxMeshSharedMemorySize, p.maxTaskPayloadAndSharedMemorySize), (storage, storage, storage));
        // The payload is a variable of the task shader's workgroup storage, so the limit of the payload and the shared memory is that storage.
        assert!(p.maxTaskPayloadSize <= storage && p.maxTaskPayloadSize <= MAX_PAYLOAD);
        assert_eq!(p.maxMeshPayloadAndSharedMemorySize, p.maxMeshSharedMemorySize + p.maxTaskPayloadSize);
    }

    #[test]
    fn the_outputs_of_a_workgroup_are_bounded_by_the_memory_that_holds_the_most_vertices() {
        let (p, l) = properties_of_null_device(6);
        assert_eq!((p.maxMeshOutputVertices, p.maxMeshOutputPrimitives), (MAX_OUTPUT, MAX_OUTPUT));
        assert_eq!(p.maxMeshOutputMemorySize, MAX_OUTPUT_MEMORY);
        assert_eq!(p.maxMeshPayloadAndOutputMemorySize, MAX_OUTPUT_MEMORY + MAX_PAYLOAD);
        assert_eq!(p.maxMeshOutputLayers, l.max_texture_array_layers as u32);
        // (2048 vertices of a position and a point size fill the memory: more vertices would not fit it.)
        assert!(u64::from(p.maxMeshOutputVertices) * 32 <= u64::from(p.maxMeshOutputMemorySize));
        assert_eq!((p.meshOutputPerVertexGranularity, p.meshOutputPerPrimitiveGranularity), (1, 1));
    }

    #[test]
    fn the_launch_limits_are_the_specifications_and_the_views_are_the_devices() {
        let (p, _) = properties_of_null_device(6);
        assert_eq!(p.maxTaskWorkGroupCount, [65535; 3]);
        assert_eq!(p.maxMeshWorkGroupCount, [65535; 3]);
        assert_eq!((p.maxTaskWorkGroupTotalCount, p.maxMeshWorkGroupTotalCount), (1 << 22, 1 << 22));
        assert_eq!(p.maxMeshMultiviewViewCount, 6);
        let (p, _) = properties_of_null_device(1);
        assert_eq!(p.maxMeshMultiviewViewCount, 1);
    }
}
