//! Pulled draws: the vertex shader fetches its own attributes and assembles the primitives (see `vk_shader::pulled`).
//!
//! A pipeline keeps the vertex stage it was made from; the module of a pulled draw is generated when a draw needs one
//! (polygon mode LINE or POINT, ...) and kept for the next draw that needs the same.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use gpu::{shader_stage, BindGroupLayoutRef, ComputePipelineDesc, ComputePipelineRef, ModuleRef, PipelineLayoutId, PipelineLayoutRef, ProgrammableStage, ShaderModuleDesc, ShaderModuleId};
use vk_shader::{BindingMap, CaptureSpec, ExtraBinding, PulledConfig, PulledInput, Stage, StageRef, VertexAttrib, XfbSpec, ENTRY_POINT};
use vk_types::*;

use crate::descriptor::GroupSpec;
use crate::device::Device;
use crate::formats;
use crate::pipeline::StageSetup;
use crate::tessellation::{extra_bgl, TessAttrib, TessSlot, MAX_PULL_SLOTS, MERGED_BINDING};
use crate::util::{diag, lock};

/// The vertex input a vertex shader pulls: the attributes it reads and the vertex buffer slots behind them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fetch {
    /// Where each attribute starts in its slot's vertex binding.
    pub attribs: Vec<TessAttrib>,
    /// The vertex bindings the attributes come from.
    pub slots: Vec<TessSlot>,
    /// The same attributes as the shader generators take them.
    pub pulled: Vec<VertexAttrib>,
}

impl Fetch {
    /// The attributes at `locations` of the vertex input `bindings` / `attributes` (`divisors` of the instance-rate
    /// bindings: no entry is a divisor of 1). `linear_srgb`: the sRGB formats are read as linear values (see
    /// [`formats::pull_format`]).
    pub fn new(
        locations: &[u32],
        bindings: &[VkVertexInputBindingDescription],
        attributes: &[VkVertexInputAttributeDescription],
        divisors: &[VkVertexInputBindingDivisorDescription],
        linear_srgb: bool,
        max_slots: usize,
    ) -> Result<Fetch, VkResult> {
        let mut f = Fetch::default();
        for a in attributes.iter().filter(|a| locations.contains(&a.location)) {
            let Some(format) = formats::pull_format(a.format, linear_srgb) else {
                diag(&format!("vertex format {} is not supported", a.format));
                return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
            };
            let b = bindings.iter().find(|b| b.binding == a.binding).ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            let slot = match f.slots.iter().position(|s| s.binding == a.binding) {
                Some(s) => s,
                None => {
                    // A divisor of 0 (instance rate zero) is the first instance's vertex for every instance: the
                    // pulling code's per-vertex rate is its divisor 0, so the largest divisor stands in.
                    let divisor = if b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE {
                        divisors.iter().find(|d| d.binding == b.binding).map_or(1, |d| if d.divisor == 0 { u32::MAX } else { d.divisor })
                    } else {
                        0
                    };
                    f.slots.push(TessSlot { binding: b.binding, stride: b.stride, divisor });
                    f.slots.len() - 1
                }
            };
            let s = f.slots[slot];
            f.attribs.push(TessAttrib { location: a.location, slot, offset: a.offset, binding: s.binding, stride: s.stride, divisor: s.divisor });
            f.pulled.push(VertexAttrib { location: a.location, slot: slot as u32, format });
        }
        // More bindings than the stage has storage buffers for: every attribute reads the one buffer the draw gathers them in.
        if f.slots.len() > max_slots {
            f.slots = vec![TessSlot { binding: MERGED_BINDING, stride: 0, divisor: 0 }];
            for a in &mut f.attribs {
                a.slot = 0;
            }
            for p in &mut f.pulled {
                p.slot = 0;
            }
        }
        Ok(f)
    }
}

/// The pulled vertex modules of one pipeline.
pub struct PullSource {
    /// The stage whose outputs are drawn (the last one before the rasterizer).
    stage: Stage,
    words: Arc<Vec<u32>>,
    entry: String,
    spec: HashMap<u32, Vec<u8>>,
    map: BindingMap,
    /// The WebGPU group of the extra bindings.
    pub extra_group: u32,
    modules: Mutex<HashMap<PulledConfig, Arc<PulledMod>>>,
    captures: Mutex<HashMap<CaptureSpec, Arc<CaptureMod>>>,
    xfbs: Mutex<HashMap<XfbSpec, Arc<CaptureMod>>>,
}

/// The vertex shader as a compute pass writing the vertex records (see `vk_shader::capture_module`).
pub struct CaptureMod {
    pub id: u64,
    /// Words of a record.
    pub record_words: u32,
    module: ModuleRef,
    pub bgl: BindGroupLayoutRef,
    pub extras: Vec<ExtraBinding>,
    pipelines: Mutex<HashMap<u64, (ComputePipelineRef, Arc<Vec<GroupSpec>>)>>,
}

impl CaptureMod {
    /// The pipeline for the application groups `groups` (`mask`: the unfilterable-float bindings they were made for), and the
    /// groups of the stage `source` runs that it binds.
    pub fn pipeline(&self, dev: &Device, source: &PullSource, mask: u64, groups: &[GroupSpec]) -> (ComputePipelineRef, Arc<Vec<GroupSpec>>) {
        if let Some(p) = lock(&self.pipelines).get(&mask) {
            return p.clone();
        }
        let stage = crate::descriptor::stage_groups(dev, groups, &source.map);
        let bgls = crate::descriptor::pass_layouts(&stage, source.extra_group, &self.bgl);
        let layout = dev.cache.pipeline_layout(&dev.adapter, &bgls);
        let desc = ComputePipelineDesc {
            label: "vk vertex capture".into(),
            layout: PipelineLayoutId(0),
            compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() },
        };
        let p = (dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &self.module), stage);
        lock(&self.pipelines).insert(mask, p.clone());
        p
    }
}

/// A generated pulled vertex module with the layouts it is used with.
pub struct PulledMod {
    pub id: u64,
    pub cfg: PulledConfig,
    pub module: ModuleRef,
    pub bgl: BindGroupLayoutRef,
    pub extras: Vec<ExtraBinding>,
    layouts: Mutex<HashMap<u64, PipelineLayoutRef>>,
}

impl PullSource {
    pub(crate) fn new(vs: &StageSetup, map: BindingMap, extra_group: u32) -> PullSource {
        PullSource { stage: vs.stage, words: vs.words.clone(), entry: vs.entry.clone(), spec: vs.spec.clone(), map, extra_group, modules: Mutex::new(HashMap::new()), captures: Mutex::new(HashMap::new()), xfbs: Mutex::new(HashMap::new()) }
    }

    /// Where the values at the locations of the stage's outputs start in its vertex records.
    pub fn record_words(&self) -> Result<Vec<(u32, u32)>, vk_shader::ShaderError> {
        let input = PulledInput { stage: self.stage, vs: StageRef { words: &self.words, entry: &self.entry, spec: &self.spec, robust: self.map.robust }, map: &self.map, extra_group: self.extra_group };
        vk_shader::record_words(&input)
    }

    /// The module for draws `cfg` describes (generated on first use); `None` when it cannot be made.
    pub fn module(&self, dev: &Device, cfg: &PulledConfig) -> Option<Arc<PulledMod>> {
        if let Some(m) = lock(&self.modules).get(cfg) {
            return Some(m.clone());
        }
        if self.extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
            diag("a pulled draw needs one more descriptor set than the device allows");
            return None;
        }
        let input = PulledInput { stage: self.stage, vs: StageRef { words: &self.words, entry: &self.entry, spec: &self.spec, robust: self.map.robust }, map: &self.map, extra_group: self.extra_group };
        let generated = match vk_shader::pulled_module(&input, cfg) {
            Ok(m) => m,
            Err(e) => {
                diag(&format!("pulled vertex stage: {e}"));
                return None;
            }
        };
        if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("vk-core: ---- WGSL of pulled vertex stage {cfg:?}\n{}\nvk-core: ---- end", generated.wgsl);
        }
        let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk pulled vertex".to_string(), wgsl: generated.wgsl });
        // (A fragment shader that reads the vertex records of its primitive sees the bindings too.)
        let visibility = if self.map.barycentric.is_some() { shader_stage::VERTEX | shader_stage::FRAGMENT } else { shader_stage::VERTEX };
        let bgl = extra_bgl(dev, &generated.extras, visibility);
        let m = Arc::new(PulledMod { id: dev.next_id(), cfg: cfg.clone(), module, bgl, extras: generated.extras, layouts: Mutex::new(HashMap::new()) });
        lock(&self.modules).insert(cfg.clone(), m.clone());
        Some(m)
    }
}

impl PullSource {
    /// The capture pass for draws `spec` describes (generated on first use); `None` when it cannot be made.
    pub fn capture(&self, dev: &Device, spec: &CaptureSpec) -> Option<Arc<CaptureMod>> {
        if let Some(m) = lock(&self.captures).get(spec) {
            return Some(m.clone());
        }
        if self.extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
            diag("a vertex capture pass needs one more descriptor set than the device allows");
            return None;
        }
        let input = PulledInput { stage: self.stage, vs: StageRef { words: &self.words, entry: &self.entry, spec: &self.spec, robust: self.map.robust }, map: &self.map, extra_group: self.extra_group };
        let (generated, record_words) = match vk_shader::capture_module(&input, spec).and_then(|m| Ok((m, vk_shader::capture_record_words(&input)?))) {
            Ok(m) => m,
            Err(e) => {
                diag(&format!("vertex capture pass: {e}"));
                return None;
            }
        };
        if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("vk-core: ---- WGSL of vertex capture pass\n{}\nvk-core: ---- end", generated.wgsl);
        }
        let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk vertex capture".to_string(), wgsl: generated.wgsl });
        let bgl = extra_bgl(dev, &generated.extras, shader_stage::COMPUTE);
        let m = Arc::new(CaptureMod { id: dev.next_id(), record_words, module, bgl, extras: generated.extras, pipelines: Mutex::new(HashMap::new()) });
        lock(&self.captures).insert(spec.clone(), m.clone());
        Some(m)
    }
}

impl PullSource {
    /// The transform feedback capture pass for draws `spec` describes (generated on first use); `None` when it cannot be made.
    pub fn xfb(&self, dev: &Device, spec: &XfbSpec) -> Option<Arc<CaptureMod>> {
        if let Some(m) = lock(&self.xfbs).get(spec) {
            return Some(m.clone());
        }
        if self.extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
            diag("a transform feedback pass needs one more descriptor set than the device allows");
            return None;
        }
        let input = PulledInput { stage: self.stage, vs: StageRef { words: &self.words, entry: &self.entry, spec: &self.spec, robust: self.map.robust }, map: &self.map, extra_group: self.extra_group };
        let generated = match vk_shader::xfb_module(&input, spec) {
            Ok(m) => m,
            Err(e) => {
                diag(&format!("transform feedback pass: {e}"));
                return None;
            }
        };
        if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("vk-core: ---- WGSL of transform feedback pass {spec:?}\n{}\nvk-core: ---- end", generated.wgsl);
        }
        let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk transform feedback".to_string(), wgsl: generated.wgsl });
        let bgl = extra_bgl(dev, &generated.extras, shader_stage::COMPUTE);
        let m = Arc::new(CaptureMod { id: dev.next_id(), record_words: 0, module, bgl, extras: generated.extras, pipelines: Mutex::new(HashMap::new()) });
        lock(&self.xfbs).insert(spec.clone(), m.clone());
        Some(m)
    }
}

impl PulledMod {
    /// The pipeline layout of the pulled draw for the application groups `groups` (`mask`: the unfilterable-float
    /// bindings they were made for).
    pub fn layout(&self, dev: &Device, mask: u64, extra_group: u32, groups: &[GroupSpec]) -> PipelineLayoutRef {
        if let Some(l) = lock(&self.layouts).get(&mask) {
            return l.clone();
        }
        let bgls = crate::descriptor::pass_layouts(groups, extra_group, &self.bgl);
        let l = dev.cache.pipeline_layout(&dev.adapter, &bgls);
        lock(&self.layouts).insert(mask, l.clone());
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(n: u32) -> (Vec<u32>, Vec<VkVertexInputBindingDescription>, Vec<VkVertexInputAttributeDescription>) {
        let bindings = (0..n).map(|b| VkVertexInputBindingDescription { binding: b, stride: 16, inputRate: VK_VERTEX_INPUT_RATE_VERTEX }).collect();
        let attributes = (0..n).map(|l| VkVertexInputAttributeDescription { location: l, binding: l, format: VK_FORMAT_R32_SFLOAT, offset: 4 }).collect();
        ((0..n).collect(), bindings, attributes)
    }

    #[test]
    fn each_binding_gets_a_slot_up_to_the_storage_buffer_budget() {
        let (locations, bindings, attributes) = input(MAX_PULL_SLOTS as u32);
        let f = Fetch::new(&locations, &bindings, &attributes, &[], false, MAX_PULL_SLOTS).unwrap();
        assert_eq!(f.slots.len(), MAX_PULL_SLOTS);
        assert!(f.slots.iter().all(|s| s.binding != MERGED_BINDING && s.stride == 16));
        assert_eq!(f.attribs[3].slot, 3);
        assert_eq!((f.attribs[3].binding, f.attribs[3].stride), (3, 16));
    }

    #[test]
    fn more_bindings_than_the_budget_are_read_through_one_merged_slot() {
        let (locations, bindings, attributes) = input(16);
        let f = Fetch::new(&locations, &bindings, &attributes, &[], false, MAX_PULL_SLOTS).unwrap();
        assert_eq!(f.slots.len(), 1);
        assert_eq!(f.slots[0].binding, MERGED_BINDING);
        // Every attribute keeps the binding, stride and offset it is gathered by, but reads slot 0.
        assert!(f.attribs.iter().all(|a| a.slot == 0));
        assert!(f.pulled.iter().all(|p| p.slot == 0));
        assert_eq!((f.attribs[9].binding, f.attribs[9].stride, f.attribs[9].offset), (9, 16, 4));
    }
}
