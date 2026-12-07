//! `analyze` over the glslang-built fixtures in `tests/fixtures` (rebuild them with `regen.sh`).

mod common;

use vk_shader::{analyze, lock_by_address, ImageDim, ImageFacts, IoVar, Resource, ResourceKind, SampleKind, ShaderInfo, StorageAccess, TessFacts, TessPrim};

fn info(name: &str) -> ShaderInfo {
    analyze(&common::words(name), "main", common::stage_of(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn facts(sample_type: SampleKind, dim: ImageDim, arrayed: bool) -> ImageFacts {
    ImageFacts { sample_type, dim, arrayed, multisampled: false, format: None }
}

fn io(location: u32, scalar: SampleKind, components: u32) -> IoVar {
    IoVar { location, index: 0, scalar, components, patch: false }
}

fn res(set: u32, binding: u32, count: u32, kind: ResourceKind) -> Resource {
    Resource { set, binding, count, kind, sparse: false }
}

#[test]
fn the_early_test_modes_and_the_effects_they_decide_are_facts_of_the_shader() {
    let early = info("early.frag");
    assert!(early.early_fragment_tests && early.effects && early.discards && !early.early_and_late, "{early:?}");
    let late = info("early_late.frag");
    assert!(late.early_and_late && !late.early_fragment_tests && late.effects && late.discards, "{late:?}");
    // A shader with neither mode, and one with the mode but nothing to decide, have the flags clear.
    let plain = info("tile_image.frag");
    assert!(!plain.early_fragment_tests && !plain.early_and_late && !plain.depth_replacing, "{plain:?}");
    // A shader that writes the depth declares that it replaces it.
    assert!(info("depth_late.frag").depth_replacing, "the depth is replaced");
}

#[test]
fn vertex_with_uniform_buffer_and_push_constants() {
    let i = info("push_ubo.vert");
    assert_eq!(i.resources, vec![res(0, 0, 1, ResourceKind::UniformBuffer { size: 64 })]);
    assert_eq!(i.push_constant_bytes, 16);
    assert_eq!(i.inputs, vec![io(0, SampleKind::Float, 3), io(1, SampleKind::Float, 2)]);
    assert_eq!(i.outputs, vec![io(0, SampleKind::Float, 2)]);
    assert!(i.builtins_in.contains(&"gl_VertexIndex".to_string()));
    assert!(i.builtins_out.contains(&"gl_Position".to_string()));
}

#[test]
fn matrix_inputs_take_one_location_per_column() {
    let i = info("matrix.vert");
    let mut want: Vec<IoVar> = (0..4).map(|l| io(l, SampleKind::Float, 4)).collect();
    want.push(io(4, SampleKind::Sint, 2));
    assert_eq!(i.inputs, want);
    assert_eq!(i.outputs, vec![io(0, SampleKind::Sint, 2), io(1, SampleKind::Float, 3), io(2, SampleKind::Float, 2), io(3, SampleKind::Float, 2)]);
    assert_eq!(i.push_constant_bytes, 0);
}

#[test]
fn separate_and_combined_samplers() {
    let i = info("mixed_samplers.frag");
    let f = facts(SampleKind::Float, ImageDim::D2, false);
    assert_eq!(
        i.resources,
        vec![
            res(0, 1, 1, ResourceKind::SampledImage(f.clone())),
            res(0, 3, 1, ResourceKind::Sampler { comparison: false }),
            res(1, 2, 1, ResourceKind::CombinedImageSampler(f)),
        ]
    );
    assert_eq!(i.inputs, vec![io(0, SampleKind::Float, 2)]);
    assert_eq!(i.outputs, vec![io(0, SampleKind::Float, 4)]);
}

#[test]
fn lookups_report_dimension_and_depth() {
    let i = info("lookups.frag");
    let kind = |set_binding: u32| i.resources.iter().find(|r| r.binding == set_binding).unwrap().kind.clone();
    assert_eq!(kind(0), ResourceKind::CombinedImageSampler(facts(SampleKind::Depth, ImageDim::D2, false)));
    assert_eq!(kind(1), ResourceKind::CombinedImageSampler(facts(SampleKind::Float, ImageDim::Cube, false)));
    assert_eq!(kind(2), ResourceKind::CombinedImageSampler(facts(SampleKind::Float, ImageDim::D2, true)));
    assert_eq!(kind(4), ResourceKind::CombinedImageSampler(facts(SampleKind::Float, ImageDim::D3, false)));
    assert!(i.builtins_out.contains(&"gl_FragDepth".to_string()));
    assert!(i.builtins_in.contains(&"gl_FragCoord".to_string()));
}

#[test]
fn compute_with_storage_resources() {
    let i = info("storage.comp");
    let mut image = facts(SampleKind::Float, ImageDim::D2, false);
    image.format = Some("rgba8unorm".to_string());
    assert_eq!(
        i.resources,
        vec![
            res(0, 0, 1, ResourceKind::StorageBuffer { size: 4, writable: true }),
            // (A runtime array's minimum is one element: a vec4.)
            res(0, 1, 1, ResourceKind::StorageBuffer { size: 16, writable: false }),
            res(0, 2, 1, ResourceKind::StorageImage(image, StorageAccess::WriteOnly)),
            res(0, 3, 1, ResourceKind::CombinedImageSampler(facts(SampleKind::Float, ImageDim::D2, false))),
        ]
    );
    assert_eq!(i.workgroup_size, [64, 1, 1]);
    assert_eq!(i.push_constant_bytes, 8);
}

#[test]
fn input_attachment_keeps_its_index() {
    let i = info("subpass.frag");
    assert_eq!(i.resources, vec![res(0, 0, 1, ResourceKind::InputAttachment { index: 0, facts: facts(SampleKind::Float, ImageDim::D2, false) })]);
}

#[test]
fn dual_source_outputs_share_a_location() {
    let i = info("dual.frag");
    let want = |index| IoVar { location: 0, index, scalar: SampleKind::Float, components: 4, patch: false };
    assert_eq!(i.outputs, vec![want(0), want(1)]);
}

#[test]
fn descriptor_arrays_are_one_resource() {
    let i = info("array.frag");
    let f = facts(SampleKind::Float, ImageDim::D2, false);
    assert_eq!(
        i.resources,
        vec![
            res(0, 0, 3, ResourceKind::CombinedImageSampler(f.clone())),
            res(0, 1, 2, ResourceKind::SampledImage(f)),
            res(0, 2, 1, ResourceKind::Sampler { comparison: false }),
        ]
    );
    assert_eq!(i.push_constant_bytes, 4);
}

#[test]
fn a_comparison_sampler_is_recognised_through_its_image() {
    let i = info("compare.frag");
    assert_eq!(
        i.resources,
        vec![
            res(0, 0, 1, ResourceKind::SampledImage(facts(SampleKind::Depth, ImageDim::D2, false))),
            res(0, 1, 1, ResourceKind::Sampler { comparison: true }),
        ]
    );
    assert_eq!(i.outputs, vec![io(0, SampleKind::Float, 1)]);
}

#[test]
fn combined_shadow_samplers_are_depth_and_mixed_outputs_keep_their_types() {
    let i = info("interp.frag");
    assert_eq!(i.resources[0].kind, ResourceKind::CombinedImageSampler(facts(SampleKind::Depth, ImageDim::D2, false)));
    assert_eq!(i.resources[1].kind, ResourceKind::CombinedImageSampler(facts(SampleKind::Float, ImageDim::D2, true)));
    assert_eq!(i.outputs, vec![io(0, SampleKind::Float, 4), io(1, SampleKind::Sint, 4)]);
}

#[test]
fn garbage_is_an_error() {
    assert!(analyze(&[0x0723_0203, 0, 0], "main", vk_shader::Stage::Vertex).is_err());
    assert!(analyze(&common::words("push_ubo.vert"), "missing", vk_shader::Stage::Vertex).is_err());
    assert!(analyze(&common::words("push_ubo.vert"), "main", vk_shader::Stage::Compute).is_err());
}

#[test]
fn texel_buffers_are_resources_of_their_own() {
    let i = info("texel.comp");
    let mut rgba8 = facts(SampleKind::Float, ImageDim::D2, false);
    rgba8.format = Some("rgba8unorm".into());
    let mut r32ui = facts(SampleKind::Uint, ImageDim::D2, false);
    r32ui.format = Some("r32uint".into());
    assert_eq!(
        i.resources,
        vec![
            res(0, 0, 1, ResourceKind::UniformTexelBuffer(facts(SampleKind::Float, ImageDim::D2, false))),
            res(0, 1, 1, ResourceKind::StorageTexelBuffer(rgba8, StorageAccess::WriteOnly)),
            res(0, 2, 1, ResourceKind::StorageTexelBuffer(r32ui, StorageAccess::ReadOnly)),
        ]
    );
}

#[test]
fn a_sampler_buffer_is_a_texel_buffer_without_a_sampler() {
    let i = info("texel_combined.frag");
    assert_eq!(i.resources, vec![res(0, 3, 1, ResourceKind::UniformTexelBuffer(facts(SampleKind::Float, ImageDim::D2, false)))]);
}

#[test]
fn tessellation_stages_report_their_interface_and_primitives() {
    let c = info("tri.tesc");
    assert_eq!(c.tess, Some(TessFacts { out_vertices: 3, prim: TessPrim::Triangles }));
    assert_eq!(c.inputs, vec![io(0, SampleKind::Float, 4)]);
    assert_eq!(c.outputs, vec![io(0, SampleKind::Float, 4), IoVar { patch: true, ..io(1, SampleKind::Float, 4) }]);
    assert_eq!(c.push_constant_bytes, 8);
    let e = info("tri.tese");
    assert_eq!(e.tess.map(|t| t.prim), Some(TessPrim::Triangles));
    assert_eq!(e.inputs, vec![io(0, SampleKind::Float, 4), IoVar { patch: true, ..io(1, SampleKind::Float, 4) }]);
    assert_eq!(e.outputs, vec![io(0, SampleKind::Float, 4)]);
    assert_eq!(info("iso.tese").tess.map(|t| t.prim), Some(TessPrim::Lines));
    assert_eq!(info("points.tese").tess.map(|t| t.prim), Some(TessPrim::Points));
    assert_eq!(info("quad.tesc").tess.map(|t| t.out_vertices), Some(4));
    assert_eq!(info("quad.tese").resources.len(), 1);
}

#[test]
fn unbounded_descriptor_arrays_are_as_long_as_the_layout_says() {
    let words = common::words("runtime_array.frag");
    // (Without a length the frontend cannot place one binding per element.)
    assert!(analyze(&words, "main", vk_shader::Stage::Fragment).is_err());
    let sized = vk_shader::size_runtime_descriptor_arrays(&words, &|set, binding| (set == 0).then_some([0, 5, 3][binding as usize])).expect("two unbounded arrays");
    let i = analyze(&sized, "main", vk_shader::Stage::Fragment).unwrap();
    assert_eq!(i.resources.len(), 3);
    assert_eq!((i.resources[1].binding, i.resources[1].count), (1, 5));
    assert_eq!((i.resources[2].binding, i.resources[2].count), (2, 3));
    assert!(matches!(i.resources[2].kind, ResourceKind::StorageBuffer { .. }));
    // A module without them is left as it is, and so is one whose layout has no such binding.
    assert!(vk_shader::size_runtime_descriptor_arrays(&common::words("push_ubo.vert"), &|_, _| Some(4)).is_none());
    assert!(vk_shader::size_runtime_descriptor_arrays(&words, &|_, _| None).is_none());
}

#[test]
fn declarations_of_a_mutable_binding_get_a_binding_of_their_own() {
    let words = common::words("aliased.comp");
    let tagged = vk_shader::tag_mutable_bindings(&words, &|set, binding| set == 0 && binding == 0).expect("three declarations at binding 0");
    let i = analyze(&tagged, "main", vk_shader::Stage::Compute).unwrap();
    // (The kinds: sampler 1, sampled image 2, storage buffer 8.)
    let tag = |kind: u32| kind << vk_shader::TAG_SHIFT;
    let at: Vec<(u32, u32)> = i.resources.iter().map(|r| (r.binding, r.count)).collect();
    assert_eq!(at, vec![(1, 1), (tag(1), 2), (tag(2), 2), (tag(8), 2)]);
    assert!(matches!(i.resources[1].kind, ResourceKind::Sampler { .. }));
    assert!(matches!(i.resources[2].kind, ResourceKind::SampledImage(_)));
    assert!(matches!(i.resources[3].kind, ResourceKind::StorageBuffer { writable: false, .. }));
    assert!(i.resources.iter().all(|r| vk_shader::real_binding(r.binding) <= 1));
    // The other binding is not mutable and keeps its number, and a module without a mutable binding is left as it is.
    assert!(vk_shader::tag_mutable_bindings(&words, &|_, _| false).is_none());
}

#[test]
fn the_64_bit_atomics_of_a_module_tell_the_address_space_they_take_their_lock_by() {
    // (A module whose operations all have an address in one space: the words of its one block, the device's.)
    let raw = info("atomic_int64_raw.comp");
    assert!(raw.locks && raw.lock_space.as_deref().is_some_and(|s| s.starts_with(vk_shader::RAW_SPACE)), "{raw:?}");
    let bda = info("atomic_int64_bda.comp");
    assert!(bda.locks && bda.lock_space.as_deref() == Some("bda"), "{bda:?}");
    // ... else it has none: an operation on a typed variable or an image has no address, two spaces may be one memory.
    let image = info("atomic_int64_image.comp");
    assert!(image.locks && image.lock_space.is_none(), "{image:?}");
    let typed = info("atomic_int64.comp");
    assert!(typed.locks && typed.lock_space.is_none(), "{typed:?}");
    let (mixed, two) = (info("atomic_int64_mixed.comp"), info("atomic_int64_raw2.comp"));
    assert!(mixed.locks && mixed.lock_space.is_none() && two.locks && two.lock_space.is_none(), "{mixed:?} {two:?}");
    assert!(!info("float_atomics.comp").locks);
}

#[test]
fn the_stages_of_a_pipeline_take_locks_by_address_when_they_all_have_one_in_one_space() {
    let (raw, bda, image, typed) = (info("atomic_int64_raw.comp"), info("atomic_int64_bda.comp"), info("atomic_int64_image.comp"), info("atomic_int64.comp"));
    let none = info("float_atomics.comp");
    assert!(lock_by_address([&raw]) && lock_by_address([&bda]) && !lock_by_address([&image]));
    // (A stage that does no such operations does not count.)
    assert!(lock_by_address([&none, &raw]));
    assert!(!lock_by_address([&typed]) && !lock_by_address([&none]) && !lock_by_address([]));
    // The device's addresses mean the same in every stage; the words of a block count from its descriptor's range.
    assert!(lock_by_address([&bda, &bda]));
    assert!(!lock_by_address([&raw, &raw]));
    // Two spaces, or a stage without addresses, take the first lock in all of them.
    assert!(!lock_by_address([&bda, &raw]) && !lock_by_address([&bda, &typed]) && !lock_by_address([&typed, &bda]));
}
