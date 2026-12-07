use super::*;
use crate::testing::NullAdapter;

fn adapter() -> (Arc<NullAdapter>, SharedAdapter) {
    let a = Arc::new(NullAdapter::default());
    (a.clone(), a)
}

fn module(code: &str) -> ShaderModuleDesc {
    ShaderModuleDesc { label: "m".into(), wgsl: code.into() }
}

#[test]
fn lru_keeps_the_most_recently_used() {
    let mut l: Lru<u32, &str> = Lru::new(2);
    assert_eq!(l.insert(1, "a"), None);
    assert_eq!(l.insert(2, "b"), None);
    // Refresh 1: 2 becomes the oldest.
    assert_eq!(l.get(&1), Some(&"a"));
    assert_eq!(l.insert(3, "c"), Some("b"));
    assert!(l.contains(&1) && l.contains(&3) && !l.contains(&2));
    assert_eq!(l.len(), 2);
    // `peek` does not refresh: 1 is still the oldest.
    assert_eq!(l.peek(&1), Some(&"a"));
    assert_eq!(l.insert(4, "d"), Some("a"));
}

#[test]
fn a_weighted_lru_keeps_within_its_budget_but_the_newest() {
    let mut l: Lru<u32, &str> = Lru::with_budget(10, 100);
    assert!(l.insert_weighted(1, "a", 40).is_empty());
    assert!(l.insert_weighted(2, "b", 40).is_empty());
    assert_eq!(l.get(&1), Some(&"a"));
    // 120 > 100: the one used longest ago (2) leaves.
    assert_eq!(l.insert_weighted(3, "c", 40), vec!["b"]);
    assert_eq!(l.weight(), 80);
    // An entry over the whole budget stays alone.
    assert_eq!(l.insert_weighted(4, "d", 500), vec!["a", "c"]);
    assert_eq!((l.len(), l.weight()), (1, 500));
    // Replacing and removing give their weight back.
    assert_eq!(l.insert_weighted(4, "e", 10), vec!["d"]);
    assert_eq!(l.weight(), 10);
    assert_eq!(l.remove(&4), Some("e"));
    assert_eq!(l.weight(), 0);
}

#[test]
fn big_modules_are_not_kept_past_the_cache_budget() {
    let (_, a) = adapter();
    let c = ObjectCache::new();
    let big = |i: usize| format!("// {i}\n{}", "x".repeat((MAX_MODULE_BYTES / 4) as usize));
    for i in 0..8 {
        drop(c.shader_module(&a, &module(&big(i))));
    }
    assert!(c.sizes().modules <= 4);
    // The newest is still a hit.
    let misses = c.stats().module_misses;
    drop(c.shader_module(&a, &module(&big(7))));
    assert_eq!(c.stats().module_misses, misses);
}

#[test]
fn lru_insert_refreshes_and_returns_the_replaced_value() {
    let mut l: Lru<u32, u32> = Lru::new(2);
    l.insert(1, 10);
    l.insert(2, 20);
    assert_eq!(l.insert(1, 11), Some(10));
    assert_eq!(l.len(), 2);
    // 2 is oldest now.
    assert_eq!(l.insert(3, 30), Some(20));
    assert_eq!(l.get(&1), Some(&11));
    assert_eq!(l.remove(&1), Some(11));
    assert_eq!(l.remove(&1), None);
    assert_eq!(l.drain(), vec![30]);
    assert!(l.is_empty());
    assert_eq!(l.get(&3), None);
}

#[test]
fn lru_borrowed_lookups() {
    let mut l: Lru<Arc<str>, u32> = Lru::new(4);
    l.insert(Arc::from("abc"), 1);
    assert_eq!(l.get("abc"), Some(&1));
    assert_eq!(l.get("abd"), None);
    let mut k: Lru<Arc<[u32]>, u32> = Lru::new(4);
    k.insert(Arc::from([1, 2, 3]), 7);
    assert_eq!(k.get(&[1u32, 2, 3][..]), Some(&7));
}

#[test]
fn modules_hit_by_source_and_evict_with_release() {
    let (n, a) = adapter();
    let c = ObjectCache::new();
    let m1 = c.shader_module(&a, &module("fn a() {}"));
    let m2 = c.shader_module(&a, &ShaderModuleDesc { label: "other label".into(), wgsl: "fn a() {}".into() });
    assert!(Arc::ptr_eq(&m1, &m2));
    assert_eq!(n.shaders().len(), 1);
    assert_eq!((c.stats().module_hits, c.stats().module_misses), (1, 1));
    let m3 = c.shader_module(&a, &module("fn b() {}"));
    assert_ne!(m1.id(), m3.id());
    assert_eq!(c.sizes().modules, 2);
    assert!(n.released().is_empty());
    // Dropping every lease keeps the cached object alive; only eviction releases it.
    let id1 = m1.id();
    drop((m1, m2, m3));
    assert!(n.released().is_empty());
    for i in 0..MAX_MODULES {
        c.shader_module(&a, &module(&format!("fn x{i}() {{}}")));
    }
    assert_eq!(c.sizes().modules, MAX_MODULES);
    assert!(n.released().contains(&Resource::ShaderModule(id1)), "the oldest module was released");
    assert_eq!(n.released().len(), 2, "a and b are gone, nothing else");
}

#[test]
fn evicted_objects_stay_valid_while_leased() {
    let (n, a) = adapter();
    let c = ObjectCache::new();
    let held = c.shader_module(&a, &module("fn held() {}"));
    for i in 0..MAX_MODULES {
        c.shader_module(&a, &module(&format!("fn y{i}() {{}}")));
    }
    // Evicted from the cache, but not released: a context still holds it.
    assert!(!n.released().contains(&Resource::ShaderModule(held.id())));
    let id = held.id();
    drop(held);
    assert!(n.released().contains(&Resource::ShaderModule(id)));
}

fn entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: shader_stage::FRAGMENT,
        ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 0 },
    }
}

#[test]
fn layouts_are_keyed_by_contents() {
    let (_n, a) = adapter();
    let c = ObjectCache::new();
    let l1 = c.bind_group_layout(&a, &BindGroupLayoutDesc { entries: vec![entry(0)] });
    let l2 = c.bind_group_layout(&a, &BindGroupLayoutDesc { entries: vec![entry(0)] });
    let l3 = c.bind_group_layout(&a, &BindGroupLayoutDesc { entries: vec![entry(1)] });
    assert!(Arc::ptr_eq(&l1, &l2));
    assert!(!Arc::ptr_eq(&l1, &l3));
    let p1 = c.pipeline_layout(&a, &[l1.clone(), l3.clone()]);
    let p2 = c.pipeline_layout(&a, &[l2.clone(), l3.clone()]);
    let p3 = c.pipeline_layout(&a, &[l3.clone(), l1.clone()]);
    assert!(Arc::ptr_eq(&p1, &p2));
    assert!(!Arc::ptr_eq(&p1, &p3), "order matters");
    let s = c.stats();
    assert_eq!((s.layout_hits, s.layout_misses), (2, 4));
    assert_eq!(c.sizes().bind_group_layouts, 2);
    assert_eq!(c.sizes().pipeline_layouts, 2);
}

fn render_desc() -> RenderPipelineDesc {
    RenderPipelineDesc {
        label: "p".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: vec![],
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    }
}

#[test]
fn render_pipelines_hit_on_equal_descriptors_and_contents() {
    let (_n, a) = adapter();
    let c = ObjectCache::new();
    let bgl = c.bind_group_layout(&a, &BindGroupLayoutDesc { entries: vec![entry(0)] });
    let layout = c.pipeline_layout(&a, &[bgl]);
    let vs = c.shader_module(&a, &module("vs"));
    let fs = c.shader_module(&a, &module("fs"));
    let p1 = c.render_pipeline(&a, &render_desc(), &layout, &vs, Some(&fs));
    // Labels are ignored.
    let relabeled = RenderPipelineDesc { label: "another".into(), ..render_desc() };
    let p2 = c.render_pipeline(&a, &relabeled, &layout, &vs, Some(&fs));
    assert!(Arc::ptr_eq(&p1, &p2));
    // A different layout object with equal contents is the same key.
    let bgl2 = c.bind_group_layout(&a, &BindGroupLayoutDesc { entries: vec![entry(0)] });
    let layout2 = c.pipeline_layout(&a, &[bgl2]);
    assert!(Arc::ptr_eq(&layout, &layout2));
    // Any field difference, another module or another entry point misses.
    let mut blended = render_desc();
    blended.multisample.alpha_to_coverage_enabled = true;
    let p3 = c.render_pipeline(&a, &blended, &layout, &vs, Some(&fs));
    let p4 = c.render_pipeline(&a, &render_desc(), &layout, &fs, Some(&fs));
    let mut entry_point = render_desc();
    entry_point.vertex.entry_point = "vs2".into();
    let p5 = c.render_pipeline(&a, &entry_point, &layout, &vs, Some(&fs));
    let p6 = c.render_pipeline(&a, &render_desc(), &layout, &vs, None);
    for p in [&p3, &p4, &p5, &p6] {
        assert!(!Arc::ptr_eq(&p1, p));
    }
    let s = c.stats();
    assert_eq!((s.pipeline_hits, s.pipeline_misses), (1, 5));
    assert_eq!(c.sizes().render_pipelines, 5);
}

#[test]
fn compute_pipelines() {
    let (n, a) = adapter();
    let c = ObjectCache::new();
    let layout = c.pipeline_layout(&a, &[]);
    let m = c.shader_module(&a, &module("cs"));
    let d = ComputePipelineDesc {
        label: "c".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let p1 = c.compute_pipeline(&a, &d, &layout, &m);
    let p2 = c.compute_pipeline(&a, &ComputePipelineDesc { label: "x".into(), ..d.clone() }, &layout, &m);
    assert!(Arc::ptr_eq(&p1, &p2));
    let other =
        ComputePipelineDesc { compute: ProgrammableStage { entry_point: "main2".into(), ..d.compute.clone() }, ..d.clone() };
    let p3 = c.compute_pipeline(&a, &other, &layout, &m);
    assert!(!Arc::ptr_eq(&p1, &p3));
    // A pipeline is released when the cache and every context dropped it.
    let id = p3.id();
    drop(p3);
    assert!(!n.released().contains(&Resource::ComputePipeline(id)));
    c.clear();
    assert!(n.released().contains(&Resource::ComputePipeline(id)));
}

#[test]
fn pipeline_eviction_releases() {
    let (n, a) = adapter();
    let c = ObjectCache::new();
    let layout = c.pipeline_layout(&a, &[]);
    let m = c.shader_module(&a, &module("cs"));
    let mut first = None;
    for i in 0..=MAX_PIPELINES {
        let d = ComputePipelineDesc {
            label: String::new(),
            layout: PipelineLayoutId(0),
            compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: format!("e{i}") },
        };
        let p = c.compute_pipeline(&a, &d, &layout, &m);
        if i == 0 {
            first = Some(p.id());
        }
    }
    assert_eq!(c.sizes().compute_pipelines, MAX_PIPELINES);
    assert_eq!(n.released(), vec![Resource::ComputePipeline(first.unwrap())]);
}

#[test]
fn cache_is_shareable_between_threads() {
    fn check<T: Send + Sync>() {}
    check::<ObjectCache>();
    check::<ModuleRef>();
}
