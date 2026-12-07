//! `generate` over the fixtures: what the module declares and where; the pass through Tint is in `dawn.rs`.

mod common;

use std::collections::HashMap;

use vk_shader::{analyze, generate, BindingMap, ResourceKind, Stage, ENTRY_POINT, VK_STATE_BINDING};

fn module(name: &str, edit: impl FnOnce(&mut BindingMap)) -> String {
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = analyze(&w, "main", stage).unwrap();
    let mut map = common::binding_map(&info);
    edit(&mut map);
    generate(&w, "main", stage, &HashMap::new(), &map).unwrap_or_else(|e| panic!("{name}: {e}")).wgsl
}

fn plain(name: &str) -> String {
    module(name, |_| {})
}

#[test]
fn the_entry_point_is_vk_main_and_nothing_else_is_an_entry() {
    for name in common::FIXTURES {
        let w = plain(name);
        assert_eq!(w.matches("@vertex").count() + w.matches("@fragment").count() + w.matches("@compute").count(), 1, "{name}");
        assert!(w.contains(&format!("fn {ENTRY_POINT}(")), "{name}");
    }
    let (words, stage) = (common::words("push_ubo.vert"), Stage::Vertex);
    let m = generate(&words, "main", stage, &HashMap::new(), &common::binding_map(&analyze(&words, "main", stage).unwrap())).unwrap();
    assert_eq!(m.entry_point, ENTRY_POINT);
}

#[test]
fn push_constants_and_the_y_flip_come_from_the_state_buffer() {
    let w = plain("push_ubo.vert");
    assert!(w.contains(&format!("@group(0) @binding({VK_STATE_BINDING}) var<storage, read> vk_state: VkState;")), "{w}");
    assert!(w.contains("struct VkState { @size(256) pc: PC_"), "{w}");
    assert!(w.contains("vk_state.pc.tint"), "{w}");
    assert!(w.contains("vk_p.y = vk_p.y * vk_state.y_flip;"), "{w}");
    // The push block is read through the state buffer: no variable of its own.
    assert!(!w.contains("var<storage, read> pc_"), "{w}");
}

#[test]
fn only_the_stage_the_engine_picks_flips_y() {
    let w = module("push_ubo.vert", |m| m.flip_y = false);
    assert!(!w.contains("vk_state.y_flip"), "{w}");
    // Push constants alone still need the buffer.
    assert!(w.contains("var<storage, read> vk_state"), "{w}");
}

#[test]
fn the_viewport_swizzle_and_w_scaling_are_applied_to_the_clip_position_before_the_flip() {
    let w = module("push_ubo.vert", |m| m.viewport_nv = true);
    assert!(w.contains("nv: vec4<u32>"), "{w}");
    assert!(w.contains("fn vk_nv_position(p: vec4<f32>) -> vec4<f32> {"), "{w}");
    let nv = w.find("vk_p = vk_nv_position(vk_p);").unwrap_or_else(|| panic!("{w}"));
    assert!(nv < w.find("vk_p.y = vk_p.y * vk_state.y_flip;").unwrap(), "the swizzle is of the Vulkan clip space: {w}");
    // A device without the extensions pays nothing.
    let w = plain("push_ubo.vert");
    assert!(!w.contains("vk_nv_position"), "{w}");
}

#[test]
fn a_fragment_shader_discards_what_is_inside_the_exclusive_scissor_of_the_draw() {
    let w = module("dual.frag", |m| m.discard_rects = true);
    assert!(w.contains("(vk_state.drects[0] & 4u) != 0u"), "{w}");
    assert!(w.contains("let vk_eb = 66u;"), "the scissor follows the sixteen rectangles: {w}");
    assert!(!plain("dual.frag").contains("drects"));
}

#[test]
fn no_state_buffer_when_nothing_reads_it() {
    assert!(!plain("dual.frag").contains("vk_state"));
}

#[test]
fn an_input_attachment_is_read_through_the_swizzle_of_its_view() {
    // A format whose texture has another channel order (A8_UNORM in a red texture) reads through the swizzle in the sampler state
    // record of its view, also as an input attachment.
    let w = plain("subpass.frag");
    assert!(w.contains("struct _WSmpState") && w.contains("fn _w_swz_f32("), "{w}");
    assert!(w.contains("vk_state.smp[") && !w.contains("@smp:"), "{w}");
}

#[test]
fn a_device_with_unrestricted_depth_ranges_maps_the_fragment_depth_back_from_the_attachment() {
    // A ranged depth attachment stores the depth in a range of its own: the fragment coordinate's depth is the stored one.
    let w = module("interp.frag", |m| m.robust.depth_range = true);
    assert!(w.contains("gl_FragCoord.z = vk_state.depth_store.x + gl_FragCoord.z / vk_state.depth_store.y;"), "{w}");
}

#[test]
fn a_draw_that_maps_its_depth_in_the_fragment_stage_reads_and_exports_the_mapped_depth() {
    // The depth the rasterizer interpolated is mapped into the viewport's range for each fragment: the fragment coordinate has the
    // mapped one, and a module that exports no depth exports it (the hardware limits it to 0..1, as the attachment does).
    let w = module("interp.frag", |m| m.depth_map = true);
    assert!(w.contains("gl_FragCoord.z = vk_state.depth_min + gl_FragCoord.z * vk_state.depth_scale;"), "{w}");
    assert!(w.contains("@builtin(frag_depth) vk_fd: f32") && w.contains("vk_out.vk_fd = vk_state.depth_min + vk_in.vk_fc.z * vk_state.depth_scale;"), "{w}");
    // A shader without the fragment coordinate still gets the position, for its depth.
    let w = module("dual.frag", |m| m.depth_map = true);
    assert!(w.contains("@builtin(position) vk_dp: vec4<f32>") && w.contains("vk_out.vk_fd = vk_state.depth_min + vk_in.vk_dp.z * vk_state.depth_scale;"), "{w}");
    // A shader that exports a depth of its own keeps it; one with early fragment tests, and a pass without depth, export none.
    let w = module("depth_late.frag", |m| m.depth_map = true);
    assert!(w.contains("vk_out.vk_fd = select(gl_FragDepth,") && !w.contains("vk_state.depth_min + vk_in"), "{w}");
    let w = module("early_depth.frag", |m| m.depth_map = true);
    assert!(!w.contains("@builtin(frag_depth)"), "{w}");
    let w = module("interp.frag", |m| {
        m.depth_map = true;
        m.drop_frag_depth = true;
    });
    assert!(!w.contains("@builtin(frag_depth)"), "{w}");
    // Without the mapping a module is what it was.
    let w = plain("dual.frag");
    assert!(!w.contains("frag_depth") && !w.contains("vk_state.depth_min"), "{w}");
    // The vertex stage leaves the depth to the fragment stage and scales the bias by the factor into the depth it stores.
    let w = plain("push_ubo.vert");
    assert!(w.contains("(vk_state.depth_bias_mode & 24u) != 0u"), "{w}");
}

#[test]
fn sampling_reads_the_sampler_state_record() {
    let w = plain("mixed_samplers.frag");
    assert!(w.contains("struct _WSmpState"), "{w}");
    assert!(w.contains("smp: array<_WSmpState,"), "{w}");
    assert!(w.contains("vk_state.smp["), "{w}");
    assert!(!w.contains("@smp:"), "markers are resolved: {w}");
}

#[test]
fn descriptors_sit_at_the_slots_of_the_binding_map() {
    let w = plain("array.frag");
    // texs[0..3] take slots 0..6 as texture + sampler, imgs[0..2] 6 and 7, the sampler 8.
    for (i, (tex, smp)) in [(0, 1), (2, 3), (4, 5)].into_iter().enumerate() {
        assert!(w.contains(&format!("@group(0) @binding({tex}) var texs_{i}_t: texture_2d<f32>;")), "{w}");
        assert!(w.contains(&format!("@group(0) @binding({smp}) var texs_{i}_s: sampler;")), "{w}");
    }
    assert!(w.contains("@group(0) @binding(6) var imgs_0_t: texture_2d<f32>;"), "{w}");
    assert!(w.contains("@group(0) @binding(7) var imgs_1_t: texture_2d<f32>;"), "{w}");
    assert!(w.contains("@group(0) @binding(8) var smp_s: sampler;"), "{w}");
}

#[test]
fn another_group_is_honoured() {
    let w = module("mixed_samplers.frag", |m| {
        for e in &mut m.entries {
            e.group = 3;
            e.resource += 10;
            e.sampler = e.sampler.map(|s| s + 10);
        }
    });
    // `tex` is set 1's first descriptor: slots 0 and 1 before the shift.
    assert!(w.contains("@group(3) @binding(10) var tex_t: texture_2d<f32>;"), "{w}");
    assert!(w.contains("@group(3) @binding(11) var tex_s: sampler;"), "{w}");
}

#[test]
fn storage_access_follows_the_map() {
    let w = plain("storage.comp");
    assert!(w.contains("var<storage, read_write> a_"), "{w}");
    assert!(w.contains("var<storage, read> b_"), "{w}");
    assert!(w.contains("texture_storage_2d<rgba8unorm, write>"), "{w}");
    assert!(w.contains("@compute @workgroup_size(64, 1, 1)"), "{w}");
}

#[test]
fn depth_comparison_declares_depth_textures_and_comparison_samplers() {
    let w = plain("compare.frag");
    assert!(w.contains("var depth_t: texture_depth_2d;"), "{w}");
    assert!(w.contains("var cmp_s: sampler_comparison;"), "{w}");
    assert!(w.contains("textureSampleCompare("), "{w}");
    let w = plain("interp.frag");
    assert!(w.contains("texture_depth_2d;") && w.contains("sampler_comparison;"), "{w}");
}

#[test]
fn input_attachments_are_read_at_the_pixel_of_the_invocation() {
    let w = plain("subpass.frag");
    assert!(w.contains("var prev_t: texture_2d<f32>;"), "{w}");
    assert!(w.contains("textureLoad(prev_t, vec2<i32>(gl_SubpassCoord)"), "{w}");
    assert!(w.contains("@builtin(position) vk_dp") && w.contains("gl_SubpassCoord = vk_in.vk_dp.xy;"), "{w}");
}

#[test]
fn a_coarse_fragment_reads_its_input_attachment_at_the_middle_of_its_pixels() {
    // (Not at the fragment coordinate, which for the invocation of a quad that is not lined up with the others of it is a fragment
    // away, and may be outside the attachment.)
    let w = module("subpass.frag", coarse);
    assert!(w.contains("textureLoad(prev_t, vec2<i32>(gl_SubpassCoord)") && w.contains("gl_SubpassCoord = vk_in.vk_dp.xy;"), "{w}");
    assert!(w.contains("if (_wfsr_coarse) { gl_SubpassCoord = _wfsr_sub; }"), "{w}");
    // (A fragment placed from its own group is read where it is placed, kept inside the attachment: see the test after.)
    assert!(w.contains("_wfsr_own = own;"), "{w}");
    assert!(w.contains("_wfsr_sub = vec2<f32>(select(pos.x, origin.x + 1.5f, w2), select(pos.y, origin.y + 1.5f, h2));"), "{w}");
    assert!(!w.contains("gl_FragCoord"), "{w}");
}

#[test]
fn dual_source_outputs_are_blend_sources() {
    let w = plain("dual.frag");
    assert!(w.starts_with("enable dual_source_blending;"), "{w}");
    assert!(w.contains("@location(0) @blend_src(0) vk_o0: vec4<f32>"), "{w}");
    assert!(w.contains("@location(0) @blend_src(1) vk_o1: vec4<f32>"), "{w}");
}

#[test]
fn dual_source_outputs_written_by_components_are_two_blend_sources() {
    // (The components of each source share location 0 with the other source's: the index keeps them apart.)
    let w = plain("dual_scalar.frag");
    assert!(w.starts_with("enable dual_source_blending;"), "{w}");
    assert!(w.contains("@location(0) @blend_src(0) vk_o0: vec4<f32>"), "{w}");
    assert!(w.contains("@location(0) @blend_src(1) vk_o1: vec4<f32>"), "{w}");
    assert!(w.contains("var<private> spv_cg_out0: array<vec4<f32>, 1>;"), "{w}");
    assert!(w.contains("var<private> spv_cg_out0_i1: array<vec4<f32>, 1>;"), "{w}");
    assert!(w.contains("vk_out.vk_o0 = spv_cg_out0[0];") && w.contains("vk_out.vk_o1 = spv_cg_out0_i1[0];"), "{w}");
}

#[test]
fn interpolation_follows_the_decorations() {
    let v = plain("matrix.vert");
    assert!(v.contains("@location(0) @interpolate(flat) vk_o0: vec2<i32>"), "{v}");
    assert!(v.contains("@location(2) @interpolate(linear) vk_o2: vec2<f32>"), "{v}");
    assert!(v.contains("@location(3) @interpolate(perspective, centroid) vk_o3: vec2<f32>"), "{v}");
    let f = plain("interp.frag");
    assert!(f.contains("@location(0) @interpolate(flat) vk_i0: vec2<i32>"), "{f}");
    assert!(f.contains("@location(2) @interpolate(linear) vk_i2: vec2<f32>"), "{f}");
    assert!(f.contains("@location(3) @interpolate(perspective, centroid) vk_i3: vec2<f32>"), "{f}");
    assert!(f.contains("@builtin(front_facing) vk_ff: bool"), "{f}");
    // No OpenGL sampler state, draw header or default block leaks into a Vulkan module.
    assert!(!f.contains("_w_smp") && !f.contains("_WHeader"), "{f}");
}

#[test]
fn matrix_inputs_are_filled_column_by_column() {
    let v = plain("matrix.vert");
    for c in 0..4 {
        assert!(v.contains(&format!("@location({c}) vk_a{c}: vec4<f32>")), "{v}");
        assert!(v.contains(&format!("model_40[{c}] = vk_in.vk_a{c};")) || v.contains(&format!("[{c}] = vk_in.vk_a{c};")), "{v}");
    }
    assert!(v.contains("@builtin(instance_index) vk_ii: u32"), "{v}");
}

#[test]
fn a_descriptor_missing_from_the_map_is_an_error() {
    let (w, stage) = (common::words("storage.comp"), Stage::Compute);
    let mut map = common::binding_map(&analyze(&w, "main", stage).unwrap());
    map.entries.retain(|e| e.binding != 2);
    let e = generate(&w, "main", stage, &HashMap::new(), &map).unwrap_err();
    assert!(e.0.contains("binding 2"), "{e}");
}

#[test]
fn push_constants_without_a_state_buffer_are_an_error() {
    let (w, stage) = (common::words("storage.comp"), Stage::Compute);
    let mut map = common::binding_map(&analyze(&w, "main", stage).unwrap());
    map.vk_state = None;
    assert!(generate(&w, "main", stage, &HashMap::new(), &map).is_err());
}

#[test]
fn more_than_256_bytes_of_push_constants_is_an_error() {
    let (w, stage) = (common::words("bigpush.vert"), Stage::Vertex);
    // `analyze` reports the size so the engine can reject the pipeline layout; `generate` refuses the module.
    let info = analyze(&w, "main", stage).unwrap();
    assert_eq!(info.push_constant_bytes, 272);
    let e = generate(&w, "main", stage, &HashMap::new(), &common::binding_map(&info)).unwrap_err();
    assert!(e.0.contains("push constants"), "{e}");
}

#[test]
fn texel_buffers_are_2d_textures_addressed_by_row() {
    let w = plain("texel.comp");
    assert!(w.contains("var src"), "{w}");
    assert!(w.contains("texture_2d<f32>;"), "{w}");
    assert!(w.contains("texture_storage_2d<rgba8unorm, write>"), "{w}");
    assert!(w.contains("texture_storage_2d<r32uint, read>"), "{w}");
    // Texel i is at (i % 4096, i / 4096); the count is in the descriptor's state record, not the mirror's size.
    assert!(w.contains("% 4096i") && w.contains("/ 4096i"), "{w}");
    assert!(w.contains("vk_state.smp[") && w.contains("].p.w"), "{w}");
    assert!(!w.contains("textureDimensions(src"), "{w}");
}

#[test]
fn a_sampler_buffer_declares_the_texture_only() {
    let w = plain("texel_combined.frag");
    assert!(w.contains("var tb_t: texture_2d<f32>;"), "{w}");
    assert!(!w.contains("sampler"), "{w}");
    assert!(w.contains("vk_state.smp[") && w.contains("].p.w"), "{w}");
}

#[test]
fn a_fetch_from_a_float_image_reads_a_float_texture_whatever_format_is_bound() {
    // (A depth image bound to such a binding is read as a float texture, the depth in red; a ranged one is read from a texture of
    // its depths made as `R32Float`: the module does not change.)
    let w = plain("depth_fetch.frag");
    assert!(w.contains("_t: texture_2d<f32>;"), "{w}");
    assert!(w.contains("textureLoad(tex"), "{w}");
    assert!(!w.contains("texture_depth"), "{w}");
}

#[test]
fn outputs_after_unread_64_bit_ones_keep_their_own_locations() {
    // CTS transform_feedback.fuzz: a block whose first member holds a dmat3x4 (six locations) before a mat2 and a mat4x2.
    let w = plain("xfb_dmat_block.vert");
    let out = w.split("struct VkVertexOut {").nth(1).and_then(|s| s.split('}').next()).unwrap_or("");
    let mut locations: Vec<&str> = out.lines().filter_map(|l| l.trim().strip_prefix("@location(")).filter_map(|l| l.split(')').next()).collect();
    let all = locations.len();
    locations.sort_unstable();
    locations.dedup();
    assert_eq!(locations.len(), all, "{w}");
    assert!(locations.contains(&"9"), "the mat4x2 starts after the dmat3x4 (1..=6) and the mat2 (7, 8): {w}");
}

#[test]
fn a_constant_index_past_the_end_of_an_array_reads_the_last_element() {
    // Constant indices out of range are undefined in SPIR-V; WGSL rejects them while it makes the module.
    let w = plain("const_index_out_of_range.comp");
    let reads: Vec<&str> = w.lines().filter(|l| l.trim_start().starts_with("let v") && l.contains("a_")).collect();
    assert_eq!(reads.len(), 2, "{w}");
    for read in reads {
        assert!(read.trim_end().ends_with("[3];"), "{read}: {w}");
    }
}

#[test]
fn integral_outputs_of_a_vertex_stage_are_flat_whatever_the_variable_says() {
    // The frontend makes a variable flat only when all its leaves are integers; a structure of integers and floats is not.
    let w = plain("mixed_int_outputs.vert");
    let out = w.split("struct VkVertexOut {").nth(1).and_then(|s| s.split('}').next()).unwrap_or("");
    for field in ["@location(1) @interpolate(flat)", "@location(2) @interpolate(flat)"] {
        assert!(out.contains(field), "{field}: {w}");
    }
    for field in ["@location(3) ", "@location(4) "] {
        let line = out.lines().find(|l| l.contains(field)).unwrap_or_else(|| panic!("{field}: {w}"));
        assert!(!line.contains("@interpolate"), "{line}: {w}");
    }
}

#[test]
fn a_scalar_layout_block_is_a_word_array_at_the_declared_offsets() {
    let w = plain("scalar.comp");
    // The writable block is atomic words (sub-word stores need and/or); the read-only one plain words; the UBO vec4s.
    assert!(w.contains("var<storage, read_write> o_") && w.contains(": array<atomic<u32>>;"), "{w}");
    assert!(w.contains("var<storage, read> i_") && w.contains(": array<u32>;"), "{w}");
    assert!(w.contains(": array<vec4<u32>, 2>;"), "{w}");
    // scalar layout: head 0, v[0] 1..=3, v[1] 4..=6, tail 7; i.m[1].z is the last of 12 words.
    for store in ["_st(0u,", "_st(4u,", "_st(5u,", "_st(6u,", "_st(7u,"] {
        assert!(w.contains(store), "{store}: {w}");
    }
    assert!(w.contains("_ld(11u)"), "{w}");
    // The vec3 array stride is 12 bytes: u.w[1] starts at word 4 of the uniform block.
    assert!(w.contains("_ld(4u)") && w.contains("_ld(6u)"), "{w}");
}

#[test]
fn narrow_storage_is_read_and_written_by_sub_word_masks() {
    let w = plain("narrow.comp");
    // d: f16vec3 at 0, int16 s[3] at 6, uint8 b[5] at 12, float f at 20.
    assert!(w.contains("_and(0u, ~(0xffffu << 0u))") && w.contains("_and(0u, ~(0xffffu << 16u))"), "{w}");
    assert!(w.contains("_and(4u, ~(0xffu << 0u))"), "{w}");
    assert!(w.contains("_st(5u,"), "{w}");
    // Push constants are words in the state buffer: ushort n at 0, int8 m at byte 2.
    assert!(w.contains("fn pc_") && w.contains("vk_state.pc[i]"), "{w}");
    assert!(w.contains("(pc_47_ld(0u) >> 16u) & 0xffu") || w.contains(">> 16u) & 0xffu"), "{w}");
    // Half arithmetic is rounded back to half after each operation.
    assert!(w.contains("fn spvF16(") && w.contains("spvF16("), "{w}");
    // The signed 16-bit value stays sign extended.
    assert!(w.contains("<< 16u) >> 16u"), "{w}");
}

#[test]
fn variable_pointers_into_storage_buffers_are_slots_and_offsets_dispatched_over_the_roots() {
    let w = plain("vptr.comp");
    // Both blocks are roots of the dispatch: a pointer is a u32 (slot in the top bits, byte offset below).
    assert!(w.contains("fn vpd_") && w.contains("_ld(") && w.contains("_st("), "{w}");
    // The loaded and stored value goes through the dispatching accessors, not through one buffer.
    assert!(w.contains("vpd_"), "{w}");
    // A null pointer is all ones.
    assert!(w.contains("0xffffffffu"), "{w}");
}

#[test]
fn variable_pointers_into_workgroup_memory_make_the_variables_atomic_word_arrays() {
    let w = plain("wgptr.comp");
    assert_eq!(w.matches("var<workgroup>").count(), 2, "{w}");
    assert!(w.contains(": array<atomic<u32>, 4>;"), "{w}");
    assert!(w.contains("atomicStore(") && w.contains("atomicLoad("), "{w}");
}

/// Like the engine in a robust pipeline: every descriptor has a state record (the valid range of buffers, the size of images).
fn robust(m: &mut BindingMap, buffers: bool, images: bool) {
    m.robust = vk_shader::Robust { buffers, images, vertex: false, ..Default::default() };
    for e in m.entries.iter_mut().filter(|e| e.state.is_none()) {
        e.state = Some(m.state_records);
        m.state_records += 1;
    }
}

#[test]
fn robust_buffers_are_raw_blocks_checked_against_their_valid_range() {
    let w = module("storage.comp", |m| robust(m, true, false));
    // The valid word count is the state record's p.x; every access, atomics included, checks it.
    assert!(w.contains("fn a_45_n() -> u32 { return u32(vk_state.smp[1u].p.x); }"), "{w}");
    assert!(w.contains("fn a_45_ld(i: u32) -> u32 { if (i < a_45_n())"), "{w}");
    assert!(w.contains("fn a_45_atomicAdd(i: u32, v: u32) -> u32 { if (i < a_45_n()) { return atomicAdd("), "{w}");
    // A uniform block is read through a read-only storage binding, so a buffer smaller than the block binds.
    assert!(w.contains("var<storage, read> b_81: array<u32>;"), "{w}");
    assert!(w.contains("fn b_81_ld(i: u32) -> u32 { if (i < b_81_n())"), "{w}");
    // No access goes around the accessors.
    let outside: String = w.lines().filter(|l| !l.starts_with("fn a_45_") && !l.starts_with("fn b_81_")).collect::<Vec<_>>().join("\n");
    assert!(!outside.contains("a_45[") && !outside.contains("b_81["), "{outside}");
    // The same shader without robustness reads the blocks as it likes.
    let plain = plain("storage.comp");
    assert!(!plain.contains("a_45_n()"), "{plain}");
}

#[test]
fn a_sparse_checked_block_reads_zero_and_writes_nothing_where_no_memory_is_bound() {
    let w = module("storage.comp", |m| {
        robust(m, true, false);
        m.robust.sparse_buffers = true;
        // The writable block (set 0, binding 0) has the record of the ranges that memory is bound to.
        for e in m.entries.iter_mut().filter(|e| e.set == 0 && e.binding == 0) {
            e.residency = Some(100);
        }
    });
    assert!(w.contains("var<storage, read> a_45_res: array<u32>;") && w.contains("@binding(100) var<storage, read> a_45_res"), "{w}");
    assert!(w.contains("fn a_45_ok(i: u32) -> bool"), "{w}");
    // Every access, atomics included, needs the word to be in the range and in a bound range.
    assert!(w.contains("fn a_45_ld(i: u32) -> u32 { if (i < a_45_n() && a_45_ok(i))"), "{w}");
    assert!(w.contains("fn a_45_st(i: u32, v: u32) { if (i < a_45_n() && a_45_ok(i))"), "{w}");
    assert!(w.contains("fn a_45_atomicAdd(i: u32, v: u32) -> u32 { if (i < a_45_n() && a_45_ok(i))"), "{w}");
    // The block without a record is checked against its range only.
    assert!(w.contains("fn b_81_ld(i: u32) -> u32 { if (i < b_81_n()) {"), "{w}");
    // And a pipeline that does not check sparse buffers has no record to search.
    let plain = module("storage.comp", |m| robust(m, true, false));
    assert!(!plain.contains("_ok(") && !plain.contains("_res"), "{plain}");
}

#[test]
fn a_range_that_ends_inside_a_word_keeps_the_bytes_after_it_out_of_the_stores() {
    let w = module("storage.comp", |m| robust(m, true, false));
    // The record counts the word the range ends in (p.x); its bytes (p.z) tell which of the word's bits are in the range.
    assert!(w.contains("fn a_45_keep(i: u32) -> u32 { let r = u32(vk_state.smp[1u].p.z) & 3u; return select(0xffffffffu, (1u << (r * 8u)) - 1u, r != 0u && i + 1u == a_45_n()); }"), "{w}");
    // A store of a whole word merges it with the word's bytes that lie past the range, an AND keeps them, an OR leaves them out.
    assert!(w.contains("let k = a_45_keep(i); if (k == 0xffffffffu) { atomicStore(&a_45[i], v); } else { _ = atomicAnd(&a_45[i], ~k); _ = atomicOr(&a_45[i], v & k); }"), "{w}");
    assert!(w.contains("_ = atomicAnd(&a_45[i], m | ~a_45_keep(i));"), "{w}");
    assert!(w.contains("_ = atomicOr(&a_45[i], m & a_45_keep(i));"), "{w}");
}

#[test]
fn buffers_kept_in_the_arena_have_no_binding_and_read_it_from_their_record() {
    let w = module("storage.comp", |m| {
        robust(m, true, false);
        m.robust.arena_buffers = true;
        m.bda = Some((0, vk_shader::VK_ARENA_BINDING));
        m.bda_writable = true;
    });
    // The record says how many words exist (p.x) and where they start in the arena (p.y).
    assert!(w.contains("fn a_45_b() -> u32 { return u32(vk_state.smp[1u].p.y); }"), "{w}");
    assert!(w.contains("fn a_45_ld(i: u32) -> u32 { if (i < a_45_n()) { return bda_ld(a_45_b() + i); } return 0u; }"), "{w}");
    assert!(w.contains("fn a_45_st(i: u32, v: u32) { if (i < a_45_n()) { let k = a_45_keep(i); if (k == 0xffffffffu) { bda_st(a_45_b() + i, v); }"), "{w}");
    assert!(w.contains("fn a_45_or(i: u32, m: u32) { if (i < a_45_n()) { bda_or(a_45_b() + i, m & a_45_keep(i)); } }"), "{w}");
    assert!(w.contains("fn a_45_atomicAdd(i: u32, v: u32) -> u32 { if (i < a_45_n()) { return bda_atomicAdd(a_45_b() + i, v); } return 0u; }"), "{w}");
    // The arena declares the atomic the block calls, and neither block has a binding of its own.
    assert!(w.contains("fn bda_atomicAdd(i: u32, v: u32) -> u32"), "{w}");
    assert!(!w.contains("var<storage, read_write> a_45") && !w.contains("var<storage, read> b_81"), "{w}");
}

#[test]
fn robust_images_are_bounds_checked_by_the_module() {
    let w = module("texel.comp", |m| robust(m, false, true));
    // A texel buffer is as long as its record says, a storage image as large as its dimensions.
    assert!(w.contains("_wt0 < vk_state.smp[0u].p.w"), "{w}");
    // A texel outside a view reads zeros, and one in alpha when the format has none (the record's flag, or the format of a
    // storage image).
    assert!(w.contains("select(vec4<f32>(f32(), f32(), f32(), f32((vk_state.smp[0u].p.y >> 18) & 1)), _w_tfix0(textureLoad(src_t, "), "{w}");
    // (A texel buffer of a format whose mirror texture has another channel order reads through its record's swizzle.)
    assert!(w.contains("_w_tfix0(textureLoad(src_t, vec2<i32>(_wt0 % 4096i, _wt0 / 4096i), 0i), vk_state.smp[0u])"), "{w}");
    assert!(w.contains("select(vec4<u32>(0, 0, 0, 1u), textureLoad(counts, "), "{w}");
    assert!(w.contains("if (_wgi_dst(_wt4.x, _wt4.y, 0i)) { textureStore(dst, "), "{w}");
    assert!(w.contains("fn _wgi_counts(x: i32, y: i32, z: i32) -> bool { return x >= 0i && y >= 0i && u32(y) * 4096u + u32(x) < u32(vk_state.smp[2u].p.w); }"), "{w}");
    let storage = module("storage.comp", |m| robust(m, false, true));
    assert!(storage.contains("all(vec2<u32>(v68) < textureDimensions(tex_t, 0i))"), "{storage}");
    // Without it the texel fetch is the plain WebGPU one.
    assert!(!plain("texel.comp").contains("_wt0 < vk_state.smp"), "{}", plain("texel.comp"));
}

#[test]
fn samplers_of_a_device_with_reduction_modes_may_take_the_minimum_or_maximum_of_the_texels() {
    let reduced = module("mixed_samplers.frag", |m| m.robust.filter_minmax = true);
    // The lookup is made twice: by the hardware sampler, and by hand (textureLoad) where the record's flags 1 << 20 and
    // 1 << 21 ask for a reduction; the level of detail is computed before the branch, where the derivatives are uniform.
    assert!(reduced.contains("fn _w_red(a: vec4<f32>, b: vec4<f32>, w: f32, red: i32) -> vec4<f32>"), "{reduced}");
    assert!(reduced.contains("fn _w_msmp_2d_c("), "{reduced}");
    assert!(reduced.contains("let red = (st.p.y >> 20u) & 3i;"), "{reduced}");
    assert!(reduced.contains("p.y & 32505856) != 0"), "{reduced}");
    assert!(reduced.contains("textureSampleGrad(t2_t, smp_s, "), "{reduced}");
    // Without them the module is the hardware lookup alone.
    let plain = plain("mixed_samplers.frag");
    assert!(!plain.contains("_w_red") && !plain.contains("_w_msmp_2d_c") && !plain.contains("32505856"), "{plain}");
}

#[test]
fn a_dynamically_indexed_array_of_samplers_makes_its_lookup_by_hand_once() {
    let w = module("array.frag", |m| m.robust.filter_minmax = true);
    // The cases of the `switch` hold the hardware sampling only; the lookup by hand (which the drivers would inline into each
    // case) is made before it, by a copy of its functions that reads the element through the functions of the array.
    assert!(!w.contains("_w_msmp_2d_c(texs_0_t") && !w.contains("_w_msmp_2d_c(texs_1_t"), "{w}");
    let copy = w.lines().find(|l| l.starts_with("fn _w_msmp_2d_c_wd")).unwrap_or_else(|| panic!("{w}"));
    assert!(copy.contains("(t: i32, uv: vec2<f32>,"), "{copy}");
    for f in ["_dim(i: i32, l: i32) -> vec2<u32>", "_lv(i: i32) -> u32", "_ld(i: i32, w: vec2<i32>, l: i32) -> vec4<f32>", "_st(i: i32) -> _WSmpState"] {
        assert!(w.contains(f), "{f}: {w}");
    }
    assert!(w.contains("textureSampleGrad(texs_1_t, texs_1_s, "), "{w}");
    // (The copies call each other, and read the texels through the array.)
    assert!(w.contains("_ld(t, w, l)"), "{w}");
    // The lookup of the element `texs[2]`, which is not indexed dynamically, stays in place.
    assert!(w.contains("_w_msmp_2d_c(texs_2_t, "), "{w}");
    // Without a reduction the cases are the hardware lookup alone.
    let plain = plain("array.frag");
    assert!(!plain.contains("_w_msmp_2d_c") && !plain.contains("_wd"), "{plain}");
}

#[test]
fn the_cases_of_a_dynamically_indexed_array_of_samplers_hold_the_sampling_calls_alone() {
    let w = module("array.frag", |m| m.robust.filter_minmax = true);
    // The level of detail, the border fixes and the mix of the two levels are made once, before the lookups of the elements,
    // which hold the sampling calls and nothing else (a driver inlines what a case holds into each of the cases).
    for l in w.lines().filter(|l| l.contains("texs_1_t")) {
        assert!(!l.contains("dpdx") && !l.contains("_w_lvl") && !l.contains("_w_tfix2") && !l.contains("_w_unorm2"), "{l}");
    }
    // (An array of up to eight elements is sampled in every element and the one the index names is selected: a `switch` around
    // the call gave zero texels in some lanes of a quad on the software back end.)
    assert!(w.contains(" = textureSampleGrad(texs_1_t, texs_1_s, _wt") && w.contains("= select(select(_wt"), "{w}");
    assert!(!w.contains("case 1i: { _wt"), "{w}");
    // (The two levels of the mix are two sets of cases, made when the sampler asks for the mix.)
    assert_eq!(w.matches("textureSampleLevel(texs_1_t, texs_1_s, ").count(), 2, "{w}");
    assert!(w.contains("_w_tfix2(_wt"), "{w}");
}

#[test]
fn a_cube_map_of_a_device_with_reduction_modes_is_read_by_hand_from_the_array_of_its_faces() {
    let w = module("lookups.frag", |m| {
        m.robust.filter_minmax = true;
        for e in m.entries.iter_mut().filter(|e| e.binding == 1) {
            e.faces = Some(40);
        }
    });
    // The faces are a binding of their own next to the cube map; a texel past an edge is the one of the face on the other
    // side of it, one past a corner the average of the other three.
    assert!(w.contains("@group(0) @binding(40) var cube_t_f: texture_2d_array<f32>;") || w.contains("binding(40) var "), "{w}");
    assert!(w.contains("fn _w_cubeedge(face: i32, s: i32, t: i32, n: i32) -> vec3<i32>"), "{w}");
    assert!(w.contains("fn _w_cubered("), "{w}");
    assert!(w.contains("_f, "), "{w}");
    // The code of a lookup is inlined into the shader where it is made (a cube map in an array of them, indexed several times,
    // took the drivers half a minute to compile): the texels are read by one loop of the count the filter has, the levels by
    // another, and the edges are looked up at one place.
    assert!(w.contains("for (var q = 0i; q < select(1i, 4i, lin); q++) {"), "{w}");
    assert!(w.contains("for (var i = 0i; i < select(2i, 1i, wl <= 0.0f); i++) {"), "{w}");
    assert_eq!(w.matches("_w_cubeedge(face, ").count(), 1, "{w}");
    assert_eq!(w.matches("_w_cubered_l(t, f, ").count(), 1, "{w}");
    // The hardware lookup stays for the samplers that do not reduce.
    assert!(w.contains("textureSample"), "{w}");
}

#[test]
fn samplers_of_a_device_with_cubic_filtering_weigh_the_sixteen_texels_by_catmull_rom() {
    let w = module("mixed_samplers.frag", |m| m.robust.filter_cubic = true);
    // The record's flags 1 << 22 (magnification) and 1 << 23 (minification) pick the hand-made lookup, whose level takes the
    // filter of the lookup (`cub`).
    assert!(w.contains("fn _w_cr(a: f32) -> vec4<f32>"), "{w}");
    assert!(w.contains("let magCub = (st.p.y & 4194304i) != 0i;"), "{w}");
    assert!(w.contains("lin: bool, cub: bool, off: vec2<i32>"), "{w}");
    assert!(w.contains("let w = wx[k] * wy[j];"), "{w}");
    assert!(w.contains("p.y & 32505856) != 0"), "{w}");
    // Without a reduction mode the cubic lookup only weighs.
    assert!(!w.contains("_w_red"), "{w}");
}

#[test]
fn a_64_bit_vector_member_is_not_relaxed_to_a_runtime_array() {
    let w = plain("i64vec.comp");
    // The member is written as an array of two 64-bit values; only a block's trailing array may become runtime-sized.
    assert!(w.contains("array<vec2<u32>, 2>"), "{w}");
    assert!(!w.contains("m0: array<vec2<u32>>"), "{w}");
}

#[test]
fn device_addresses_are_arena_offsets_read_through_the_arena_binding() {
    let w = plain("bda.comp");
    // The arena sits in the state buffer's group; a pointer is the byte offset of its address in it.
    assert!(w.contains("@group(0) @binding(998) var<storage, read_write> bda: array<atomic<u32>>;"), "{w}");
    assert!(w.contains("fn bda_ld(i: u32) -> u32"), "{w}");
    // A pointer stored in the push block is its low word; a pointer stored to memory is the offset and the address's high word.
    assert!(w.contains("let v25 = pc_20_ld(0u);"), "{w}");
    assert!(w.contains("bda_st((((v78 + 8u) + 4u) >> 2u), 1u);"), "{w}");
    // A 64-bit integer converted to a pointer keeps the low word.
    assert!(w.contains("let v67 = (v66).x;"), "{w}");
    // Only the atomic the shader uses is wrapped.
    assert!(w.contains("fn bda_atomicAdd("), "{w}");
    assert!(!w.contains("fn bda_atomicXor("), "{w}");
    assert!(!w.contains("enable bda"), "{w}");
}

#[test]
fn a_buffer_descriptor_of_the_heap_gives_the_address_of_its_buffer() {
    // The descriptor sits 64 bytes (the specialization constant's default) into the heap; its address is 8 bytes into it.
    let w = plain("heap_buffer.comp");
    assert!(w.contains("let _whp0 = bda_ld(((vk_state.heap.x + 72u) >> 2u));"), "{w}");
    assert!(w.contains("var<storage, read_write> bda: array<atomic<u32>>;"), "{w}");
    assert!(w.contains("heap: vec4<u32>"), "{w}");
    // The buffer's fourth word.
    assert!(w.contains("bda_st(((_whp0 + 12u) >> 2u), 51966u);"), "{w}");
}

#[test]
fn the_strides_of_the_arrays_of_the_heap_come_from_the_descriptor_size() {
    // heap[1][2]: the inner stride is the size of a descriptor (32 bytes), the outer one three of them; the address is 8
    // bytes into the descriptor.
    let w = plain("heap_array.comp");
    assert!(w.contains("let _whp0 = bda_ld(((vk_state.heap.x + 168u) >> 2u));"), "{w}");
    assert!(w.contains("bda_st((_whp0 >> 2u), 42u);"), "{w}");
}

#[test]
fn a_shader_with_device_addresses_needs_the_arena_binding() {
    let (w, stage) = (common::words("bda.comp"), Stage::Compute);
    let info = analyze(&w, "main", stage).unwrap();
    assert!(info.bda);
    assert!(!analyze(&common::words("narrow.comp"), "main", stage).unwrap().bda);
    let mut map = common::binding_map(&info);
    map.bda = None;
    let err = generate(&w, "main", stage, &HashMap::new(), &map).unwrap_err();
    assert!(err.to_string().contains("arena"), "{err}");
}

#[test]
fn a_logical_copy_to_a_type_of_another_layout_builds_the_members_one_by_one() {
    // `Foo new_foo = foo.f[i]` copies a block member's structure to a function variable's (distinct WGSL types), with
    // a device address as its only member: the address is extracted from the loaded value and stored as a word.
    let w = plain("copy_struct.comp");
    assert!(w.contains("let _wcl0 = v25;"), "{w}");
    assert!(w.contains("Foo_7(_wcl0.b_)") || w.contains("(_wcl0.b_)"), "{w}");
    assert!(w.contains("bda_st((v29 >> 2u), bitcast<u32>(2i));"), "{w}");
}

#[test]
fn a_shader_that_writes_the_sample_mask_applies_alpha_to_coverage_itself() {
    // A multisampled image is drawn one sample at a time: the sample is covered when the shader's mask has its bit and it is
    // among the first of the samples the alpha of the first color output covers, in the number of samples the state buffer's
    // fragment flags hold.
    let w = module("samplemask.frag", |m| m.alpha_to_coverage = true);
    assert!(w.contains("@builtin(sample_mask) vk_sm: u32"), "{w}");
    assert!(w.contains("var vk_cv = true;") && w.contains("vk_out.vk_sm = select(0u, 1u, vk_cv);"), "{w}");
    assert!(w.contains("(vk_state.frag & 1u) != 0u") && w.contains("vk_cv = vk_cv && ((vk_state.frag >> 16u) & 255u) < u32(round(clamp(f32(vk_out.vk_o0.w), 0.0, 1.0) * f32(n)))"), "{w}");
    assert!(w.contains(">> 5u]) >> (((vk_state.frag >> 16u) & 255u) & 31u)) & 1u) != 0u"), "{w}");
    // Pipelines that cannot turn it on leave the alpha as it is.
    assert!(!plain("samplemask.frag").contains("(vk_state.frag & 1u)"));
}

#[test]
fn alpha_to_one_replaces_the_alpha_of_the_first_output_after_the_coverage_took_it() {
    let w = module("samplemask.frag", |m| (m.alpha_to_coverage, m.alpha_to_one, m.coverage_in_shader) = (true, true, true));
    let (coverage, one) = (w.find("vk_cv = vk_cv &&").expect("coverage"), w.find("vk_out.vk_o0.w = 1.0;").expect("alpha to one"));
    assert!(coverage < one, "{w}");
    assert!(w.contains("(vk_state.frag & 2u) != 0u"), "{w}");
    // Without a sample mask and without alpha-to-coverage only the replacement is the shader's.
    let w = module("pointcoord.frag", |m| m.alpha_to_one = true);
    assert!(!w.contains("vk_out.vk_sm") && w.contains("vk_out.vk_o0.w = 1.0;") && w.contains("(vk_state.frag & 2u)"), "{w}");
    // A pipeline that may turn both on takes the coverage before the alpha is replaced.
    let w = module("pointcoord.frag", |m| (m.alpha_to_coverage, m.alpha_to_one, m.coverage_in_shader) = (true, true, true));
    assert!(w.contains("var vk_cv = true;") && w.contains("vk_out.vk_sm = select(0u, 1u, vk_cv);"), "{w}");
    assert!(w.find("vk_cv = vk_cv &&").unwrap() < w.find("vk_out.vk_o0.w = 1.0;").unwrap(), "{w}");
    // (An integer output has no alpha to replace.)
    assert!(!module("compare.frag", |m| m.alpha_to_one = true).contains("vk_state.frag"));
}

#[test]
fn sample_shading_puts_the_fragment_coordinate_at_the_sample_being_shaded() {
    // The layer of a sample has the pixel center where the sample is: the position of the sample (which the state buffer holds) is
    // added to the pixel.
    let w = module("interp.frag", |m| m.per_sample = true);
    assert!(w.contains("gl_FragCoord = vec4<f32>(floor(gl_FragCoord.xy) + vk_state.sample_pos, gl_FragCoord.z, gl_FragCoord.w);"), "{w}");
    assert!(!w.contains("@builtin(sample_index)"), "{w}");
    // Shading once per pixel keeps the coordinate WebGPU gives.
    assert!(!plain("interp.frag").contains("floor(gl_FragCoord.xy)"));
}

#[test]
fn a_fragment_output_narrower_than_its_target_is_padded_to_the_targets_width() {
    // WebGPU wants an output with at least the components of the target's format; Vulkan leaves the others undefined.
    let w = module("compare.frag", |m| m.target_components = vec![(0, 4)]);
    assert!(w.contains("@location(0) vk_o0: vec4<f32>") && w.contains("vk_out.vk_o0 = vec4<f32>(") && w.contains(", 0.0, 0.0, 1.0);"), "{w}");
    // A target of fewer components, or none known, leaves the output alone.
    assert!(plain("compare.frag").contains("@location(0) vk_o0: f32"));
    assert!(module("compare.frag", |m| m.target_components = vec![(0, 1)]).contains("@location(0) vk_o0: f32"));
    // (Outputs that already have them are as they were.)
    assert!(module("interp.frag", |m| m.target_components = vec![(0, 4), (1, 4)]).contains("vk_out.vk_o1 = icolor_"));
}

#[test]
fn an_output_to_an_integer_target_is_converted_to_its_type_or_given_its_bits() {
    // A float output is converted to the integer type of its target, and an integer of the other signedness keeps its bits.
    let w = module("interp.frag", |m| m.int_targets = vec![(0, false), (1, false)]);
    assert!(w.contains("@location(0) vk_o0: vec4<u32>") && w.contains("vk_out.vk_o0 = vec4<u32>("), "{w}");
    assert!(w.contains("@location(1) vk_o1: vec4<u32>") && w.contains("vk_out.vk_o1 = bitcast<vec4<u32>>(icolor_"), "{w}");
    // An integer output of the signedness of its target is as it was.
    let same = module("interp.frag", |m| m.int_targets = vec![(1, true)]);
    assert!(same.contains("@location(1) vk_o1: vec4<i32>") && same.contains("vk_out.vk_o1 = icolor_"), "{same}");
    assert!(!same.contains("bitcast<vec4<i32>>"), "{same}");
}

#[test]
fn an_integer_output_to_a_scaled_target_is_converted_to_the_floats_it_counts() {
    // Scaled formats hold whole numbers as floats; callers write them with integers, which count what they hold.
    let w = module("interp.frag", |m| m.scaled_targets = vec![1]);
    assert!(w.contains("@location(1) vk_o1: vec4<f32>") && w.contains("vk_out.vk_o1 = vec4<f32>(icolor_"), "{w}");
    // The other locations, and a float output, are as they were.
    assert!(w.contains("@location(0) vk_o0: vec4<f32>"), "{w}");
    assert!(plain("interp.frag").contains("vk_out.vk_o1 = icolor_"));
}

#[test]
fn an_output_to_a_target_that_keeps_alpha_alone_has_its_alpha_moved_to_red() {
    // An alpha-only format (A8_UNORM) is a red texture: the target takes red, the blend factors that read the output's alpha its alpha.
    let w = module("interp.frag", |m| m.alpha_targets = vec![0]);
    let line = w.lines().find(|l| l.contains("vk_out.vk_o0 = ")).unwrap_or_else(|| panic!("{w}"));
    assert!(line.contains("vec4<f32>((") && line.contains(").a, 0.0f, 0.0f, (") && line.trim_end().ends_with(").a);"), "{line}");
    // The other locations, and the same output to another format, are as they were.
    assert!(w.contains("vk_out.vk_o1 = icolor_"), "{w}");
    let other = plain("interp.frag");
    assert!(!other.contains(").a, 0.0f, 0.0f, ("), "{other}");
}

#[test]
fn a_group_of_targets_has_the_outputs_of_its_locations_counted_from_the_first() {
    // The color attachments past a pass's targets are drawn by passes of their own: a module has the outputs of its group.
    let all = plain("interp.frag");
    assert!(all.contains("@location(0) vk_o0") && all.contains("@location(1) vk_o1"), "{all}");
    let second = module("interp.frag", |m| m.output_slots = Some((1, 1)));
    assert!(second.contains("@location(0) vk_o1") && !second.contains("vk_o0"), "{second}");
    let first = module("interp.frag", |m| m.output_slots = Some((0, 1)));
    assert!(first.contains("@location(0) vk_o0") && !first.contains("vk_o1"), "{first}");
    // (Outputs of a location past every group are dropped.)
    assert!(!module("interp.frag", |m| m.output_slots = Some((2, 1))).contains("vk_o"));
}

#[test]
fn a_storage_image_without_a_format_is_decoded_by_the_format_code_of_its_record() {
    let w = plain("formatless.comp");
    // The texels are words in a buffer (the engine copies them there), whatever the view's format.
    assert!(w.contains("var<storage, read_write> src") && w.contains(": array<atomic<u32>>;"), "{w}");
    assert!(!w.contains("texture_storage_2d"), "{w}");
    // The float image has the helpers of the normalized and floating-point formats, the unsigned one those of the unsigned formats.
    let src = w.lines().find(|l| l.contains("fn _wil_") && l.contains("vec4<f32>")).expect("a float load");
    let dst = w.lines().find(|l| l.contains("fn _wis_") && l.contains("vec4<u32>")).expect("an unsigned store");
    assert!(src.contains("p: vec3<u32>") && dst.contains("c: vec4<u32>"), "{w}");
    for (name, wanted) in [("rgba8unorm", true), ("rg11b10ufloat", true), ("r32float", true), ("rgba8uint", false), ("r32sint", false)] {
        let at = vk_shader::storage_codec_index(name).unwrap();
        assert_eq!(w.contains(&format!("_wil_src_c{at}(")), wanted, "{name}\n{w}");
    }
    for (name, wanted) in [("rgba8uint", true), ("r32uint", true), ("rgba8unorm", false), ("rgba8sint", false)] {
        let at = vk_shader::storage_codec_index(name).unwrap();
        assert_eq!(w.contains(&format!("_wis_dst_c{at}(")), wanted, "{name}\n{w}");
    }
    // The format code is read from the record's third LOD word, where the engine writes it.
    assert!(w.contains("switch bitcast<u32>(vk_state.smp["), "{w}");
    assert!(w.contains("].l.z)"), "{w}");
    assert_eq!(vk_shader::IMAGE_CODEC_OFFSET, vk_shader::SAMPLER_STATE_BYTES as usize - 8);
    // A load outside the image reads zero, with an alpha of one where the format of the view has none (r32float, rg8unorm: the
    // one-and two-component codecs).
    let zero = w.split("fn _wiz_src() -> vec4<f32> {").nth(1).and_then(|f| f.split("\n}").next()).expect("the zero texel of the float image");
    assert!(zero.contains("return vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);") && zero.contains("default: { return vec4<f32>(); }"), "{w}");
    for (name, one) in [("r32float", true), ("rg8unorm", true), ("rgba8unorm", false), ("rgba16float", false)] {
        let at = vk_shader::storage_codec_index(name).unwrap();
        let listed = zero.lines().find(|l| l.contains("case ")).is_some_and(|l| l.split(':').next().unwrap().split(", ").any(|c| c.trim().trim_start_matches("case ") == format!("{at}u")));
        assert_eq!(listed, one, "{name}\n{zero}");
    }
}

#[test]
fn float_atomics_are_loops_on_the_bits_of_the_word() {
    let w = plain("float_atomics.comp");
    // A float of a buffer or of shared memory is the bits of an atomic word: nothing is `atomic<f32>`.
    assert!(!w.contains("atomic<f32>"), "{w}");
    assert!(w.contains("var<workgroup>") && w.contains("atomic<u32>"), "{w}");
    // The sum, minimum and maximum retry a compare-exchange of the new bits until the word was what they read.
    for op in ["bitcast<f32>(", ") + ", "min(bitcast<f32>(", "max(bitcast<f32>("] {
        assert!(w.contains(op), "{op}\n{w}");
    }
    assert!(w.matches("atomicCompareExchangeWeak(").count() >= 6, "{w}");
    // The exchange moves the bits; the plain read of the shared float turns them back.
    assert!(w.contains("atomicExchange(") && w.contains("bitcast<f32>(atomicLoad("), "{w}");
    assert!(w.contains("bitcast<u32>("), "{w}");
}

#[test]
fn atomics_on_64_bit_values_hold_a_lock_while_they_read_and_write_the_two_words() {
    let (words, stage) = (common::words("atomic_int64.comp"), common::stage_of("atomic_int64.comp"));
    let info = analyze(&words, "main", stage).unwrap();
    assert!(info.locks, "the stage needs the lock of the device");
    let w = plain("atomic_int64.comp");
    // The lock of the device is a binding of the state group, the one of the workgroup a variable of the module; the 64-bit
    // members of the buffer and the shared variable are two atomic words (WGSL has no atomic of 64 bits).
    assert!(w.contains(&format!("@group(0) @binding({}) var<storage, read_write> _wl64: array<atomic<u32>, {}>;", vk_shader::VK_LOCKS_BINDING, vk_shader::VK_LOCK_SLOTS)), "{w}");
    assert!(w.contains("var<workgroup> _wl64s: atomic<u32>;") && w.contains("var<workgroup> v_31: array<atomic<u32>, 2>;"), "{w}");
    assert!(w.contains("m0: array<atomic<u32>, 2>") && !w.contains("atomic<u64>") && !w.contains("atomic<f64>"), "{w}");
    // Seven operations on the buffer and two on shared memory each take their lock (a compare-exchange from free to taken, in a
    // loop that gives up), and give it back.
    // (A typed location has no address to choose a lock by, so the operations on the device take the first of them.)
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64[0u], 0u, 1u)").count(), 7, "{w}");
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64s, 0u, 1u)").count(), 2, "{w}");
    assert_eq!(w.matches("atomicStore(&_wl64[0u],").count(), 7, "{w}");
    assert!(w.contains("fn _wl64_slot(k: u32) -> u32 { return 0u; }"), "{w}");
    assert_eq!(w.matches(">= 1048576u").count(), 9, "{w}");
    // The words are reached through the index the lock's compare-exchange returned (zero), and the lock is given back with a value
    // that depends on what the writes returned.
    assert!(w.contains("atomicLoad(&blk_4.m0[0u + ") && w.contains("atomicExchange(&blk_4.m0[1u + "), "{w}");
    assert!(w.contains(") & _wa"), "{w}");
    // The arithmetic is the 64-bit integer library's, the double's the software double's.
    for op in ["_u64_add(", "_l_lt(", "_u64_lt(", "_d_add(", "all("] {
        assert!(w.contains(op), "{op}\n{w}");
    }
    // A module without such atomics has neither lock.
    let plain_module = plain("float_atomics.comp");
    assert!(!plain_module.contains("_wl64"), "{plain_module}");
}

#[test]
fn a_switch_on_a_64_bit_selector_goes_through_the_number_of_the_arm_its_value_takes() {
    let w = plain("switch_int64.comp");
    // (WGSL cannot switch on the two words of the integer: the arm is picked by comparing them, then switched on.)
    assert!(w.contains("switch (_sw"), "{w}");
    // The literals have two words each: 1 and 2 go to the same arm, 2^32 and 2^64 - 1 to one of their own.
    assert!(w.contains("all(") && w.contains("vec2<u32>(1u, 0u)") && w.contains("vec2<u32>(0u, 1u)") && w.contains("vec2<u32>(4294967295u, 4294967295u)"), "{w}");
    assert_eq!(w.matches("case 0u:").count() + w.matches("case 1u:").count() + w.matches("case 2u:").count(), 3, "{w}");
    assert!(w.contains("case 3u, default:"), "{w}");
}

#[test]
fn raw_blocks_and_device_addresses_do_64_bit_atomics_on_their_words_under_the_lock_their_address_hashes_to() {
    // A raw block (it has a 16-bit member): the 64-bit members start at words 2, 4 and 6, and an atomic works on the word and the one
    // after it.
    let w = plain("atomic_int64_raw.comp");
    assert!(w.contains("atomicLoad(&blk_4[(2u + 0u + ") && w.contains("atomicExchange(&blk_4[(2u + 1u + "), "{w}");
    assert!(w.contains("atomicLoad(&blk_4[(6u + 1u + ") && w.contains("_d_add("), "{w}");
    // Every operation has the address of its location, the word of the block it starts at, and takes the lock that hashes to: the
    // operations on different locations do not wait for each other.
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64[_wa").count(), 6, "{w}");
    for word in ["2u", "4u", "6u"] {
        assert!(w.contains(&format!(" = _wl64_slot({word});")), "{word}\n{w}");
    }
    assert_eq!(w.matches(" = _wl64_slot(").count(), 6, "{w}");
    let hash = format!("fn _wl64_slot(k: u32) -> u32 {{ return (k * 2654435761u) >> {}u; }}", 32 - vk_shader::VK_LOCK_SLOTS.trailing_zeros());
    assert!(w.contains(&hash), "{w}");
    // An address of the device address space goes through the wrappers of the arena, and is hashed as it is.
    let (words, stage) = (common::words("atomic_int64_bda.comp"), Stage::Compute);
    let info = analyze(&words, "main", stage).unwrap();
    assert!(info.bda && info.bda_writes && info.locks);
    let w = plain("atomic_int64_bda.comp");
    assert!(w.contains("bda_atomicLoad(") && w.contains("bda_atomicExchange("), "{w}");
    assert!(w.contains(&format!("@binding({}) var<storage, read_write> _wl64: array<atomic<u32>, {}>;", vk_shader::VK_LOCKS_BINDING, vk_shader::VK_LOCK_SLOTS)), "{w}");
    assert_eq!(w.matches(" = _wl64_slot(").count(), 2, "{w}");
    assert!(w.contains(&hash), "{w}");
    // (A module without the binding for the lock is an error, not a module that cannot take it.)
    let mut map = common::binding_map(&info);
    map.locks = None;
    let err = generate(&words, "main", stage, &HashMap::new(), &map).unwrap_err();
    assert!(err.to_string().contains("no lock"), "{err}");
}

#[test]
fn a_module_with_64_bit_atomics_in_two_address_spaces_takes_one_lock_for_all_of_them() {
    // The words of a block and the device address space may be the same memory: an address in one means nothing in the other.
    let w = plain("atomic_int64_mixed.comp");
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64[_wa").count(), 2, "{w}");
    assert!(w.contains("fn _wl64_slot(k: u32) -> u32 { return 0u; }"), "{w}");
}

#[test]
fn a_module_with_64_bit_atomics_on_two_blocks_takes_one_lock_for_all_of_them() {
    // Two descriptors may bind one memory at different offsets: the words of the two blocks have no common address.
    let w = plain("atomic_int64_raw2.comp");
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64[_wa").count(), 3, "{w}");
    assert!(w.contains("fn _wl64_slot(k: u32) -> u32 { return 0u; }"), "{w}");
}

#[test]
fn images_of_64_bit_integers_are_two_words_a_texel_and_their_atomics_hold_the_lock() {
    let (words, stage) = (common::words("atomic_int64_image.comp"), common::stage_of("atomic_int64_image.comp"));
    let info = analyze(&words, "main", stage).unwrap();
    assert!(info.locks, "the stage needs the lock of the device");
    // Every image the atomics use is a buffer of the words of its texels, of the two channel format of the texture.
    for r in &info.resources {
        if let vk_shader::ResourceKind::BufferedStorageImage(f) | vk_shader::ResourceKind::BufferedTexelBuffer(f) = &r.kind {
            assert!(matches!(f.format.as_deref(), Some("rg32uint" | "rg32sint")), "{:?}", r.kind);
        }
    }
    let w = plain("atomic_int64_image.comp");
    // The operations on the two images and the image buffer (an add, a compare-exchange, a minimum, an exchange, a load and a store,
    // a maximum and an add) each take the lock, on the first word of the texel (the texel's two words after the coordinates) and the
    // one after it; a texel that is not in the image is not touched.
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64[0u], 0u, 1u)").count(), 8, "{w}");
    assert_eq!(w.matches(") * 2u + _w_fz;").count(), 8, "{w}");
    assert!(w.contains("atomicLoad(&img3[") && w.contains("+ 1u + ") && w.contains("= !(_wa64"), "{w}");
    assert!(w.contains("_u64_add(") && w.contains("_l_lt(") && w.contains("_u64_lt("), "{w}");
    // The reads are the first two channels as the value (a vector of 64-bit values has zeros and a one after it), the writes put
    // the value in them; the signed image goes through the bits.
    assert!(w.contains("array<vec2<u32>, 4>((select(vec4<u32>(0u, 0u, 0u, 1u), _wil_img3(") && w.contains(".xy, vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(1u, 0u))"), "{w}");
    assert!(w.contains("bitcast<vec2<u32>>((select(vec4<i32>(0i, 0i, 0i, 1i), _wil_img4(") && w.contains("vec4<i32>(bitcast<vec2<i32>>((v58)[0]), 0i, 0i)"), "{w}");
    assert!(w.contains("vec4<u32>((v56)[0], 0u, 0u)"), "{w}");
}

#[test]
fn atomics_on_arrays_of_64_bit_images_choose_the_buffer_of_the_element_at_run_time() {
    let w = plain("atomic_int64_image_array.comp");
    let info = analyze(&common::words("atomic_int64_image_array.comp"), "main", Stage::Compute).unwrap();
    // Every element of the two arrays is a buffer of the words of its texels (four unsigned images and three signed ones).
    let buffered = |count| info.resources.iter().filter(|r| r.count == count && matches!(r.kind, ResourceKind::BufferedStorageImage(_))).count();
    assert_eq!((buffered(4), buffered(3)), (1, 1), "{:?}", info.resources);
    // The texel is found in the element the invocation indexes, by a `switch` over the elements' records; the words of the texel are
    // loaded and exchanged by two functions of each array that switch over the buffers (the last one takes an index past the end).
    assert!(w.contains("fn _wiw_img3_0_4_ld(k: i32, i: u32) -> u32 {") && w.contains("fn _wiw_img3_0_4_xc(k: i32, i: u32, x: u32) -> u32 {"), "{w}");
    assert!(w.contains("    case 2i: { return atomicLoad(&img3_2[i]); }\n    default: { return atomicLoad(&img3_3[i]); }"), "{w}");
    assert!(w.contains("    case 1i: { return atomicExchange(&img4_1[i], x); }\n    default: { return atomicExchange(&img4_2[i], x); }"), "{w}");
    assert!(w.contains("_wgi_img3_0(") && w.contains("_wgi_img3_3(") && w.contains("_wgi_img4_2("), "{w}");
    // The four operations (an or, an add, a compare-exchange, a minimum) each hold the lock and go through the functions, not a buffer.
    assert_eq!(w.matches("atomicCompareExchangeWeak(&_wl64[0u], 0u, 1u)").count(), 4, "{w}");
    assert_eq!((w.matches("_wiw_img3_0_4_ld(_wa").count(), w.matches("_wiw_img3_0_4_xc(_wa").count()), (6, 6), "{w}");
    assert_eq!((w.matches("_wiw_img4_0_3_ld(_wa").count(), w.matches("_wiw_img4_0_3_xc(_wa").count()), (2, 2), "{w}");
    assert!(!w.contains("atomicLoad(&img3_0[_wa64"), "{w}");
}

/// Like the engine for an array of buffered storage images that share one buffer: every element has a state record, the array is
/// in `pooled_images`.
fn pooled(name: &str) -> String {
    module(name, |m| {
        robust(m, false, true);
        m.robust.pooled_images.insert(0, 0);
    })
}

#[test]
fn the_elements_of_a_pooled_array_of_images_are_parts_of_one_buffer_that_their_records_say_the_start_of() {
    let w = pooled("image_atomic_array.comp");
    // One buffer for the 20 elements, not one each: the one of the first element, whose part is the start of the buffer.
    assert_eq!(w.matches("var<storage, read_write>").count(), 1, "{w}");
    assert!(w.contains("var<storage, read_write> img4_0: array<atomic<u32>>;"), "{w}");
    assert!(!w.contains("img4_1:") && !w.contains("img4_19:"), "{w}");
    // Element 0 starts at the first word; every other element's texel is that far into the buffer, from the word its record has
    // (the first word of the record, the one the engine puts the start of the element's part in).
    assert!(w.contains("&img4_0[bitcast<u32>(vk_state.smp[1u].border.x) + ("), "{w}");
    assert!(w.contains("&img4_0[bitcast<u32>(vk_state.smp[19u].border.x) + ("), "{w}");
    assert!(!w.contains("&img4_1[") && !w.contains("&img4_19["), "{w}");
    // The size of an element is still the one its record has.
    assert!(w.contains("bitcast<vec4<u32>>(vk_state.smp[19u].p)"), "{w}");
    // The same shader with the buffers of the elements of its own has a buffer for each.
    let own = module("image_atomic_array.comp", |m| robust(m, false, true));
    assert_eq!(own.matches("var<storage, read_write>").count(), 20, "{own}");
    assert!(!own.contains("border.x) + ("), "{own}");
}

#[test]
fn the_elements_of_a_pooled_array_of_64_bit_images_are_two_words_a_texel_of_one_buffer() {
    let w = pooled("image_atomic_array_u64.comp");
    // One buffer of words for the 20 elements (and the lock of the 64-bit atomics).
    assert_eq!(w.matches("var<storage, read_write>").count(), 2, "{w}");
    assert_eq!(w.matches(": array<atomic<u32>>;").count(), 1, "{w}");
    assert!(w.contains("var<storage, read_write> img4_0: array<atomic<u32>>;"), "{w}");
    assert!(w.contains("&img4_0[bitcast<u32>(vk_state.smp[19u].border.x) + ("), "{w}");
    assert!(!w.contains("&img4_1[") && !w.contains("&img4_19["), "{w}");
    // The elements are still chosen at run time, by the functions that load and exchange a word of the texel of an element.
    assert!(w.contains("fn _wiw_img4_0_20_ld(") && w.contains("fn _wiw_img4_0_20_xc("), "{w}");
}

#[test]
fn an_element_of_an_array_of_images_goes_to_a_function_as_its_index() {
    let w = plain("image_array_param.comp");
    // The invocation passes the index it has at run time and the other call the place of the constant element; the function that
    // only passes its parameter on takes the index too.
    assert!(w.contains("fn_28((0i + i32(v25) * 1i));") && w.contains("fn_31(2i);"), "{w}");
    assert!(w.contains("fn fn_28(a32_i: i32) {\n  fn_31(a32_i);"), "{w}");
    // The function with the atomic picks the buffer of the element (a buffer of the texels cannot be an argument) by a `switch`.
    assert!(w.contains("fn fn_31(a35_i: i32) {") && w.contains("switch (i32(a35_i)) {"), "{w}");
    for k in 0..4 {
        assert!(w.contains(&format!("atomicOr(&img3_{k}[")), "{k}: {w}");
    }
}

#[test]
fn half_float_atomics_are_compare_exchange_loops_on_the_16_bits_of_a_word() {
    let w = plain("atomic_float16.comp");
    // No 16-bit atomic: the half is the 16 bits at the shift its byte offset gives (bit 1 of the offset), cut out of the word, operated
    // on as a float, rounded to half precision and put back in a compare-exchange that keeps the other 16 bits.
    assert!(!w.contains("atomic<f16>") && !w.contains("atomic<u16>"), "{w}");
    assert!(w.contains(") & 2u) << 3u;") && w.contains("spvF16Dec((") && w.contains("& ~(0xffffu << "), "{w}");
    // Add, minimum, maximum, exchange and two stores on the buffer, an add and a maximum on shared memory; the load is a read.
    assert_eq!(w.matches("atomicCompareExchangeWeak(").count(), 8, "{w}");
    assert!(w.contains("spvF16Enc(spvF16((") && w.contains("spvF16Enc(min(") && w.contains("spvF16Enc(max("), "{w}");
    assert!(w.contains("(atomicLoad(&blk_4[0u]) >> "), "{w}");
    // The helpers that turn the bits into the float and back are in the module.
    assert!(w.contains("fn spvF16Enc(") && w.contains("fn spvF16Dec("), "{w}");
}

#[test]
fn the_amd_trinary_minmax_and_nv_sm_builtins_instructions() {
    let w = plain("vendor_amd_nv.comp");
    // The smallest and the largest of three are two nested operations, the middle is the largest of the smallest of two and the
    // smallest of the largest of those two with the third.
    assert!(w.contains("= min(min(_wt30, _wt31), _wt32);") && w.contains("= max(max(_wt33, _wt34), _wt35);"), "{w}");
    assert!(w.contains("= max(min(_wt36, _wt37), min(max(_wt36, _wt37), _wt38));"), "{w}");
    assert!(w.contains("= min(min(_wt39, _wt310), _wt311);") && w.contains("= max(min(_wt321, _wt322), min(max(_wt321, _wt322), _wt323));"), "{w}");
    // The device is one multiprocessor of one warp: the counts are 1, the identifiers 0 (SMID 5377, count 5375, warp 5376, warps 5374).
    assert!(w.contains("var<private> spvBuiltin5377: u32 = u32(0u);") && w.contains("var<private> spvBuiltin5376: u32 = u32(0u);"), "{w}");
    assert!(w.contains("var<private> spvBuiltin5375: u32 = u32(1u);") && w.contains("var<private> spvBuiltin5374: u32 = u32(1u);"), "{w}");
}

#[test]
fn the_amd_gcn_shader_and_shader_ballot_instructions() {
    let w = plain("amd_shader.comp");
    // The face and the coordinates on it come from one function of the direction; the time is the shader clock.
    assert!(w.contains("fn spvCubeFace(p: vec3<f32>) -> vec3<f32> {") && w.contains("spvCubeFace(v41).x") && w.contains("spvCubeFace(v41).yz"), "{w}");
    assert!(w.contains("= _w_clock();"), "{w}");
    // A swizzle is a shuffle to the invocation the lane and the constant name (within four, or within 32 for the masked one).
    assert!(w.contains("& ~3u) | bitcast<vec4<u32>>(c37)[spvSg_gl_SubgroupInvocationID & 3u])"), "{w}");
    assert!(w.contains("& ~31u) | ((((((spvSg_gl_SubgroupInvocationID & 31u) & _wm2.x) | _wm2.y) ^ _wm2.z)) & 31u))"), "{w}");
    assert!(w.contains("= subgroupShuffle(_wt0, _wt1);") && w.contains("= subgroupShuffle(_wt3, _wt4);"), "{w}");
    // The write is a select by the lane, the count the bits of the mask below it.
    assert!(w.contains("select(v43, v44, spvSg_gl_SubgroupInvocationID == bitcast<u32>(2u))"), "{w}");
    assert!(w.contains("countOneBits(_wmask5.x & select(0xffffffffu,") && w.contains("countOneBits(_wmask5.y & select(0u,"), "{w}");
    // The group operations of AMD are the subgroup ones: a reduction, an inclusive and an exclusive scan.
    assert!(w.contains("= subgroupAdd(_wt6);"), "{w}");
    assert!(w.contains("_wsgj11 <= gl_SubGroupInvocationARB") && w.contains("_wsgj18 < gl_SubGroupInvocationARB"), "{w}");
}

#[test]
fn a_gather_at_a_level_of_detail_reads_the_level_by_hand() {
    let w = module("amd_gather_lod.frag", |_| {});
    // The level is the sampler-clamped, nearest one; the texels are read at it (WebGPU's gather reads the base level).
    assert!(w.contains("fn _w_gath_lvl(nl: i32, lam: f32, st: _WSmpState) -> i32 {"), "{w}");
    assert!(w.contains("fn _w_gathl_2d_f(t: texture_2d<f32>, uv: vec2<f32>, ly: i32, lv: i32, off: vec2<i32>,") && w.contains("textureLoad(t, w, lv)"), "{w}");
    assert_eq!(w.matches("= _w_gathl_2d_f(").count() + w.matches("select(_w_gathl_2d_f(").count(), 2, "{w}");
    // The explicit level of detail adds the sampler's bias, the Bias operand is added to the level the derivatives select.
    assert!(w.contains("_w_gath_lvl(i32(textureNumLevels(") && w.contains("bitcast<f32>("), "{w}");
    assert!(w.contains("(1.5f + bitcast<f32>(vk_state.smp[0u].p.z))") && w.contains(".y + 0.5f)"), "{w}");
    assert!(w.contains("fn _w_qlod(") && w.contains("dpdx("), "{w}");
    // The gather without the operands is the hardware's.
    assert_eq!(w.matches("_w_gath_lvl(").count(), 3, "one definition and two gathers: {w}");
    assert!(w.contains("textureGather(1i"), "{w}");
}

#[test]
fn an_early_fragment_shader_tests_its_fragment_against_the_attachments_before_its_body() {
    let w = module("early.frag", |m| {
        m.dst = vk_shader::DstReads { depth: Some((0, 6)), stencil: Some((0, 7)), early: true, ..Default::default() };
    });
    // The textures of the copies and the comparison helpers.
    assert!(w.contains("@group(0) @binding(6) var vk_dstz: texture_depth_2d;") && w.contains("@group(0) @binding(7) var vk_dsts: texture_2d<u32>;"), "{w}");
    assert!(w.contains("fn vk_early_cmp_f(op: u32, a: f32, b: f32) -> bool {") && w.contains("fn vk_early_cmp_u(op: u32, a: u32, b: u32) -> bool {"), "{w}");
    // The tests come before the body (which counts the fragment), in the entry point: the facing picks the face's stencil word.
    let entry = &w[w.find("fn vk_main(").expect("entry")..];
    let (depth, stencil, body) = (entry.find("vk_ezf").expect("depth test"), entry.find("vk_esw").expect("stencil test"), entry.find("fn_").expect("body call"));
    assert!(depth < body && stencil < body, "{entry}");
    assert!(entry.contains("select(vk_state.dst[5u], vk_state.dst[4u], vk_in.vk_ff)") && w.contains("@builtin(front_facing) vk_ff: bool"), "{w}");
    // A depth held as integers is compared as the integers.
    assert!(entry.contains("vk_ezb = (vk_state.dst[3u] >> 8u) & 31u"), "{entry}");
    // Without the tests the module has none of that.
    let plain = module("early.frag", |_| {});
    assert!(!plain.contains("vk_early_cmp") && !plain.contains("vk_ezf"), "{plain}");
}

#[test]
fn the_depth_bounds_test_follows_a_shader_with_effects_and_leads_one_without() {
    let depth = |m: &mut BindingMap| m.dst = vk_shader::DstReads { depth: Some((0, 6)), ..Default::default() };
    // The effects on memory of a shader that does not ask for its early tests are made for the fragments the test stops: the test is in
    // the epilogue, after the body.
    let w = module("atomic_float_add_helper.frag", depth);
    let entry = &w[w.find("fn vk_main(").expect("entry")..];
    let (body, test) = (entry.find("();").expect("body call"), entry.find("vk_zd").expect("depth bounds test"));
    assert!(body < test, "{entry}");
    // A shader without effects, the test is ahead of the body.
    let w = module("compare.frag", depth);
    let entry = &w[w.find("fn vk_main(").expect("entry")..];
    let (body, test) = (entry.find("();").expect("body call"), entry.find("vk_zd").expect("depth bounds test"));
    assert!(test < body, "{entry}");
    // A shader that asks for its early tests has the test ahead of its body whatever it does.
    let w = module("early.frag", depth);
    let entry = &w[w.find("fn vk_main(").expect("entry")..];
    let (body, test) = (entry.find("();").expect("body call"), entry.find("vk_zd").expect("depth bounds test"));
    assert!(test < body, "{entry}");
}

#[test]
fn the_depth_a_shader_with_early_fragment_tests_writes_is_not_exported() {
    // Without early tests the depth the shader writes is the one tested and stored.
    let late = plain("depth_late.frag");
    assert!(late.contains("@builtin(frag_depth)"), "{late}");
    // With them it has no effect: the rasterized depth is, which a module gets from exporting none.
    let early = plain("early_depth.frag");
    assert!(!early.contains("@builtin(frag_depth)") && !early.contains("vk_fd"), "{early}");
}

#[test]
fn the_amd_fragment_mask_is_the_identity_and_a_fragment_is_a_sample() {
    let w = plain("amd_fragment_mask.frag");
    // Each sample of a pixel is its own fragment, four bits a sample.
    assert!(w.contains("let v21 = 0x76543210u;"), "{w}");
    // The fetch of fragment `i` is the load of sample `i`.
    assert!(w.contains("_wms_load_tex4_t(_wt0, 0i, i32(v22))"), "{w}");
}

#[test]
fn a_comparison_of_a_cube_map_at_the_level_the_gradients_choose_is_by_hand_and_seamless() {
    let w = module("cube_shadow_grad.frag", |m| {
        m.robust.filter_minmax = true;
        for e in m.entries.iter_mut().filter(|e| e.binding == 0) {
            e.faces = Some(40);
        }
    });
    // The hardware compares the first level only: the lookup is the one of the faces, whatever the sampler says (its record
    // says whether a texel past the edge of a face is the next face's).
    assert!(w.contains(" = _wnsc_tex") && !w.contains("textureSampleCompare"), "{w}");
    assert!(w.contains("fn _w_cubedir(face: i32, s: vec2<f32>) -> vec3<f32>"), "{w}");
    assert!(w.contains("if ((st.p.y & 33554432i) == 0i && !(all(i >= vec2<i32>(0i)) && all(i < vec2<i32>(n)))) {"), "{w}");
    assert!(w.contains("return _w_nsc_d_x(t, j, f, l, rf, st);"), "{w}");
}

#[test]
fn a_comparison_at_level_zero_is_the_hardware_s_where_the_sampler_and_the_view_select_level_zero() {
    // HLSL's SampleCmpLevelZero (the PCF taps of shadow maps): the hardware compares level 0 of the view with the magnification
    // filter, which is the lookup wherever the level of detail (with the sampler's bias and range, and the view's minimum level)
    // selects level 0 alone and the filter is that one; by hand elsewhere, for a mirror-clamp address mode, and for a border one
    // where the footprint reaches past the edge.
    let w = plain("shadow_lod0.frag");
    let line = w.lines().find(|l| l.contains("textureSampleCompareLevel(")).unwrap_or_else(|| panic!("{w}"));
    assert!(line.trim_start().starts_with("if (vk_plain[0u] || ((max(") && line.contains("textureNumLevels(") && line.contains("& 896i) == 0i"), "{line}");
    // (A pipeline whose draw has a sampler that needs none of it sets `vk_plain` for its record: the condition is then true.)
    assert!(w.contains("const vk_plain = array<bool, 1>(false);"), "{w}");
    let made = vk_shader::plain_variant(&w, 1).unwrap();
    assert!(made.contains("const vk_plain = array<bool, 1>(true);") && !made.contains("array<bool, 1>(false)"), "{made}");
    assert!(vk_shader::plain_variant(&w, 0).is_none(), "the module as it is");
    // A border address mode is the hardware's where the linear footprint is half a texel inside the image (the clamp to the edge
    // then reads the same texels), or the nearest texel inside it.
    assert!(line.contains("& 7i) == 0i || ") && line.contains(">= vec2<f32>(0.5f)") && line.contains("- vec2<f32>(0.5f)"), "{line}");
    assert!(line.contains("} else {") && line.contains("_w_msmp_2d_f("), "the comparison by hand in the other branch: {line}");
    assert!(w.contains("let _wt") && w.contains(".l.x, ") && w.contains(".l.y);"), "the level of detail is clamped to the sampler's range: {w}");
}

#[test]
fn the_lookups_of_a_comparison_by_hand_read_their_texels_and_levels_by_loops() {
    // The code of a lookup is inlined into the shader at each one of them, and the cases of an array of shadow samplers each hold
    // one (eight of them, indexed four times, took NVIDIA's compiler 80 seconds, and 4 GB for cube maps): the texels of the
    // footprint are read by one loop, and the levels by another, so that a lookup holds one call of the texel function.
    let flat = module("shadow_2d.frag", |m| m.robust.filter_minmax = true);
    let lookup = flat.lines().filter(|l| l.contains("_w_msmp_2d_f_t(")).count();
    assert!(flat.contains("var cs: array<f32, 4>;") && flat.contains("for (var q = 0i; q < nt; q++) {"), "{flat}");
    assert_eq!(lookup, 2, "the definition and the one call: {flat}");
    assert!(flat.contains("for (var i = 0i; i < 2i; i++) {") && flat.contains("a = select(r, mix(a, r, wl), i == 1i);"), "{flat}");
    let cube = module("cube_shadow_grad.frag", |m| {
        m.robust.filter_minmax = true;
        for e in m.entries.iter_mut().filter(|e| e.binding == 0) {
            e.faces = Some(40);
        }
    });
    assert_eq!(cube.matches("_w_nsc_d_t(").count(), 3, "the definition, the call of the loop and the one of the gather's: {cube}");
    assert_eq!(cube.matches("_w_nsc_d_x(").count(), 2, "the definition and the one call: {cube}");
    assert_eq!(cube.matches("_w_nsc_d_l(").count(), 2, "the definition and the one call: {cube}");
    assert!(cube.contains("var cs: array<f32, 4>;") && cube.contains("a = select(r, mix(a, r, wl), i == 1i);"), "{cube}");
}

#[test]
fn a_shader_that_only_queries_a_multisampled_image_has_the_records_its_helpers_read() {
    let w = plain("ms_query.frag");
    // The size and the sample count of the image's layers are the texture's layers over the count the record holds.
    assert!(w.contains("fn _wms_size_tex") && w.contains("vk_state.smp[0u].p.w"), "{w}");
    assert!(w.contains(", smp: array<_WSmpState, 1>") && w.contains("struct _WSmpState"), "{w}");
}

#[test]
fn long_vectors_are_arrays_and_their_instructions_act_on_each_component() {
    let w = plain("long_vector.comp");
    // WGSL has no vector of 8 or 5 components: the buffer members, the shared variable and the function's values are arrays.
    assert!(w.contains("m0: array<f32, 8>") && w.contains("m10: array<i32, 8>") && w.contains("m11: array<u32, 8>") && w.contains("m21: array<f32, 5>"), "{w}");
    assert!(w.contains("var<workgroup> ") && w.contains(": array<f32, 8>;"), "{w}");
    assert!(!w.contains("vec8") && !w.contains("vec5"), "{w}");
    // The count of the last is the specialization constant's (6 by default); one component is an array of one.
    assert!(w.contains("var<private> ") && w.contains(": array<f32, 6>;"), "{w}");
    assert!(w.contains("array<f32, 1>("), "{w}");
    // Arithmetic is one operation per component on the components taken out of the operands; a select by a vector is eight selects.
    assert!(w.contains("v72[0]") && w.contains("v72[7]") && w.contains("array<f32, 8>(v"), "{w}");
    assert!(w.matches("select(").count() >= 8, "{w}");
    // A dynamic component is read and written through a variable of the function.
    assert!(w.lines().any(|l| l.starts_with("  var v_") && l.ends_with(": array<f32, 8>;")), "{w}");
    // The function's parameters and result are the arrays.
    assert!(w.contains("-> array<f32, 8> {"), "{w}");
}

#[test]
fn the_long_vector_instructions_with_more_than_one_scalar_instruction_per_component() {
    let w = plain("long_vector_ext.comp");
    // 16 components are an array of 16, and one component an array of one.
    assert!(w.contains("m9: array<f32, 16>") && w.contains("m11: array<f32, 1>"), "{w}");
    // Modf and Frexp, in the form with a pointer and the one with a struct, are one per component (8 + 8 each); the struct's two
    // members are taken from each component's own struct and put together as two arrays.
    assert!(w.matches("modf(").count() >= 16 && w.matches("frexp(").count() >= 16, "{w}");
    // Refract has one square root of the discriminant, reflected and refracted vectors one product per component.
    assert_eq!(w.matches("sqrt(").count(), 1, "{w}");
    assert!(!w.contains("vec8") && !w.contains("vec16"), "{w}");
}

#[test]
fn long_vectors_in_uniform_and_push_constant_blocks_and_in_a_runtime_array() {
    let w = plain("long_vector_uniform.comp");
    // The uniform block is read a word at a time (its 8 floats are packed: the array stride would be 16 in a uniform buffer), the push
    // constants are in the state buffer, and the buffer is an unsized array of arrays of 8 floats.
    assert!(w.contains("-> array<f32, 8> {") && w.contains("bitcast<f32>(blk_3_ld("), "{w}");
    assert!(w.contains("vk_state.pc.m0") && w.contains("m0: array<array<f32, 8>>,"), "{w}");
    // The component of a local long vector is a write to the variable's element.
    assert!(w.lines().any(|l| l.starts_with("  v_") && l.contains("[3] = ")), "{w}");
}

#[test]
fn a_vote_on_a_long_vector_is_a_vote_on_each_component_put_together() {
    let w = plain("long_vector_vote.frag");
    // Four votes on vectors of 8 (a constant, a construct, a block member and a local value) are 4 * 8 votes on a component each...
    assert!(!w.contains("vec8") && w.contains("array<i32, 8>"), "{w}");
    assert_eq!(w.matches("subgroupAll((").count(), 32, "{w}");
    assert_eq!(w.matches("subgroupBroadcastFirst(").count(), 32, "{w}");
    // ... joined by AND (7 for each vote), and the result is the vote's bool.
    assert_eq!(w.matches(" & v").count(), 28, "{w}");
    assert!(w.contains("let v35 = (") && w.contains("let v38 = ("), "{w}");
}

#[test]
fn the_instructions_on_long_vectors_of_many_components_are_loops() {
    let w = plain("long_vector_loop.comp");
    // 128 components are past the point where each component has its own instruction: addition, scalar times vector, a clamp, a
    // comparison, a select, a conversion and a bitcast are a loop each (one scalar instruction in the body), and no component is named.
    assert!(w.contains("m0: array<f32, 128>") && w.contains("m4: array<i32, 128>") && w.contains("m5: array<u32, 128>"), "{w}");
    assert_eq!(w.matches("< 128u; ").count(), 7, "{w}");
    assert!(w.contains("(_wll2[_wli1] + _wll3[_wli1])") && w.contains("clamp(") && w.contains("select(") && w.contains("bitcast<u32>(_wll"), "{w}");
    // (A construct of 128 scalars is the constructor: it is from 256 that they are stored one at a time.)
    assert!(w.contains("array<f32, 128>(v") && !w.contains("spvOpaqueZero"), "{w}");
}

#[test]
fn a_construct_of_many_components_is_stored_at_places_the_compiler_cannot_know() {
    let w = plain("long_vector_spread.comp");
    // Past 256 components the driver's compiler makes as many values of an array built at constant places, and takes minutes over a
    // thousand: no constructor names them, each is stored right after the load that made it, at `k + zero`, the zero of the state
    // buffer (its compiler cannot know it).
    assert!(!w.contains("array<f32, 256>(v") && w.contains("spvOpaqueZero = _w_fsrc();") && w.contains("fn _w_fsrc()"), "{w}");
    assert!(w.contains("(0u + v") && w.contains("(255u + v"), "{w}");
    let stores: Vec<usize> = w.lines().enumerate().filter(|(_, l)| l.starts_with("  v_") && l.contains("] = v")).map(|(i, _)| i).collect();
    assert_eq!(stores.len(), 256, "{w}");
    assert!(stores.windows(2).all(|p| p[1] - p[0] <= 4), "{w}");
}

#[test]
fn a_long_vector_of_two_to_four_components_is_the_vector() {
    // The count of `%vnf` is a specialization constant: with 3 it is a vec3, not an array.
    let (w, stage) = (common::words("long_vector.comp"), Stage::Compute);
    let map = common::binding_map(&analyze(&w, "main", stage).unwrap());
    let spec: HashMap<u32, Vec<u8>> = HashMap::from([(0, 3u32.to_le_bytes().to_vec())]);
    let wgsl = generate(&w, "main", stage, &spec, &map).unwrap().wgsl;
    assert!(wgsl.contains("var<private> ") && wgsl.contains(": vec3<f32>;"), "{wgsl}");
    assert!(!wgsl.contains(": array<f32, 6>;"), "{wgsl}");
}

#[test]
fn a_struct_of_atomics_is_copied_one_word_at_a_time() {
    let w = plain("shared_atomic_struct.comp");
    // The copy into and out of the shared struct reads and writes each atomic word of the array and the integer.
    assert!(w.contains("for (var ") && w.contains("atomicLoad(&") && w.contains("atomicStore(&"), "{w}");
    assert!(w.contains("var<workgroup>"), "{w}");
}

#[test]
fn storage_codecs_are_all_formats_the_image_codecs_know() {
    for name in vk_shader::STORAGE_CODECS {
        assert!(gl_shader::image_codec::image_format_desc(name).is_some(), "{name}");
        assert_eq!(vk_shader::storage_codec_index(name).map(|i| vk_shader::STORAGE_CODECS[i as usize]), Some(*name));
    }
    assert_eq!(vk_shader::storage_codec_index("rgb9e5ufloat"), None);
}

#[test]
fn cooperative_matrices_are_arrays_each_invocation_holds_whole() {
    let w = plain("coopmat.comp");
    // A 16x16 half matrix is 256 components (half values are rounded floats), the 16x8 ones 128.
    assert!(w.contains("array<f32, 256>") && w.contains("array<f32, 128>"), "{w}");
    // Loads and stores walk the rows and columns with the stride; a column major matrix swaps the products.
    assert!(w.contains("_wcr") && w.contains("_wcc") && w.contains("* _wcs"), "{w}");
    assert!(w.contains(" * _wcs") && w.contains(" + _wcr"), "{w}");
    // The product is accumulated in single precision and rounded to the component type; the 8-bit one in 32-bit integers.
    assert!(w.contains("var _wacc") && w.contains(": f32 = _wcc") && w.contains(": i32 = 0i;"), "{w}");
    // The saturating form clamps at the extremes of 32 bits.
    assert!(w.contains("2147483647i") && w.contains("0x80000000u"), "{w}");
    // OpCooperativeMatrixLengthKHR is the number of components every invocation holds.
    assert!(w.contains("256u"), "{w}");
}

#[test]
fn bfloat16_and_float8_are_floats_rounded_to_their_format() {
    let w = plain("float8.comp");
    // Each format has a rounding function, applied to every value the module defines; E4M3 also (de)codes its bits.
    assert!(w.contains("fn spvBF16(") && w.contains("fn spvE5M2(") && w.contains("fn spvE4M3(") && w.contains("fn spvE4M3Dec("), "{w}");
    assert!(w.contains("spvE4M3(") && w.contains("spvE5M2(") && w.contains("spvBF16("), "{w}");
    // Blocks holding them are raw words: bfloat16 shifts to the upper half, E5M2 is a half's upper byte, E4M3 is coded.
    assert!(w.contains("<< 16u)") && w.contains("<< 8u).x") && w.contains("spvE4M3Enc("), "{w}");
    // WGSL rejects a NaN or infinity built from constants ("value nan cannot be represented as 'f32'"): the helpers
    // make theirs from a word that is only known at run time.
    assert!(!w.contains("bitcast<f32>(0x7f") && !w.contains("bitcast<f32>(0xff"), "{w}");
}

#[test]
fn the_shading_rate_a_fragment_reads_is_the_one_rate_of_the_device() {
    let w = plain("shading_rate.frag");
    // A private variable, zero from the start: a coarse fragment would shade several pixels at once, the device has only
    // 1x1 and that rate is zero. Nothing computes a rate (that is the GL driver's emulation of coarse fragments).
    assert!(w.contains("var<private> gl_ShadingRateEXT: i32;") && !w.contains("_wsr"), "{w}");
}

fn coarse(m: &mut BindingMap) {
    m.robust.fragment_rate = true;
    m.fsr = Some(vk_shader::FragmentRate { primitive_varying: Some(3), attachment: Some((0, 5)), density: None });
}

#[test]
fn a_device_with_shading_rates_runs_a_coarse_fragment_on_one_invocation_of_its_quad() {
    let w = module("fragment_rate.frag", coarse);
    // The rate is worked out first, from the draw's words, the primitive's varying and the attachment.
    assert!(w.contains("@location(3) @interpolate(flat) vk_fpr: u32"), "{w}");
    assert!(w.contains("@group(0) @binding(5) var vk_fsra: texture_2d<u32>;"), "{w}");
    assert!(w.contains("vk_fsr_setup(vk_f, vk_in.vk_fc.xy, vk_cm, vk_d.x * vk_d.y > 1u);"), "{w}");
    // A rate of 2x2 pixels is 2x1 for the draws whose samples make a mask of more than a word.
    let clamp = format!("if ((vk_w0 & {}u) != 0u && vk_f.x == 2u && vk_f.y == 2u) {{ vk_f.y = 1u; }}", vk_shader::FSR_NO_2X2);
    assert!(w.contains(&clamp) && w.find(&clamp) < w.find("vk_fsr_setup(vk_f, vk_in.vk_fc.xy"), "{w}");
    assert!(w.contains("quadBroadcast"), "{w}");
    assert!(w.contains("enable subgroups;"), "{w}");
    // The fragment coordinate is the invocation's position in the quad, the interpolated input is moved to it.
    assert!(w.contains("gl_FragCoord = vec4<f32>(vk_in.vk_fc.xy + _wfsr_shift"), "{w}");
    assert!(w.contains("vk_fsr_s2(vk_in.vk_i0)"), "{w}");
    // The fragment's memory effects are the executor's alone, and its kill is the whole group's.
    let guard = w.find("if (_wfsr_lead) {").expect("the atomic is guarded");
    assert!(w[guard..].contains("atomicAdd(") && w[guard..].find("atomicAdd(") < w[guard..].find('}'), "{w}");
    assert!(w.contains("_wfsr_killed = true;"), "{w}");
    assert!(w.contains("if (_wfsr_coarse) { vk_out.vk_o0 = vk_fsr_bc_vec4_f32_(vk_out.vk_o0, _wfsr_exec); }"), "{w}");
    // The reads of the rate give the one that was worked out.
    assert!(w.contains("gl_ShadingRateEXT = i32(_wfsr_rate);"), "{w}");
}

fn dense(m: &mut BindingMap) {
    m.robust.fragment_rate = true;
    m.fsr = Some(vk_shader::FragmentRate { primitive_varying: None, attachment: None, density: Some((0, 6)) });
}

#[test]
fn a_fragment_density_map_gives_the_fragment_its_area_from_the_texel_of_its_region() {
    let w = module("fragment_density.frag", dense);
    assert!(w.contains("@group(0) @binding(6) var vk_fsrd: texture_2d<f32>;"), "{w}");
    // The region of the pixel (the map shifted by the offset of the draw), the texel of the region, a density of one half or
    // less on an axis being a fragment of two pixels on it.
    assert!(w.contains("vk_state.fdm.x") && w.contains("vk_state.fdm.y") && w.contains("textureLoad(vk_fsrd, vk_dc, 0).xy"), "{w}");
    assert!(w.contains("vk_dv.x > 0.0 && vk_dv.x <= 0.5"), "{w}");
    // The coarse rate is the finer of none and the density's, so a draw without a map keeps the rate it has.
    assert!(w.contains("max(vk_fsr_combine("), "{w}");
    // The built-ins: the size of the fragment from the rate that was worked out, the invocations from the draw.
    assert!(w.contains("gl_FragSizeEXT = vec2<i32>(i32(1u << (_wfsr_rate >> 2u)), i32(1u << (_wfsr_rate & 3u)));"), "{w}");
    assert!(w.contains("gl_FragInvocationCountEXT = i32(max(vk_state.fdm.w, 1u));"), "{w}");
}

#[test]
fn without_a_density_map_a_fragment_is_one_pixel_with_one_invocation() {
    let w = plain("fragment_density.frag");
    assert!(w.contains("var<private> gl_FragSizeEXT: vec2<i32> = vec2<i32>(1i, 1i);"), "{w}");
    assert!(w.contains("var<private> gl_FragInvocationCountEXT: i32 = 1i;"), "{w}");
    assert!(!w.contains("vk_fsrd") && !w.contains("_wfsr"), "{w}");
    // (A device with shading rates but no density map in the pipeline reads no texture either.)
    let w = module("fragment_density.frag", coarse_without_attachment);
    assert!(!w.contains("vk_fsrd") && w.contains("gl_FragSizeEXT = vec2<i32>("), "{w}");
}

fn coarse_without_attachment(m: &mut BindingMap) {
    m.robust.fragment_rate = true;
    m.fsr = Some(vk_shader::FragmentRate { primitive_varying: None, attachment: None, density: None });
}

#[test]
fn the_lanes_of_a_quad_are_on_a_lattice_unless_the_density_map_places_them_from_their_own_executors() {
    let w = module("fragment_rate.frag", coarse);
    // The lanes of the groups of a quad are a fragment apart, from the same anchor: the derivatives between the groups are those of
    // fragments that are neighbours.
    assert!(w.contains("let q = center - vec2<f32>(f32(rx), f32(ry)) * size;"), "{w}");
    assert!(w.contains("_wfsr_shift = q + vec2<f32>(f32(lx), f32(ly)) * size - pos;"), "{w}");
    // Where the density map asks for the coarse fragment, a lane is a fragment's width from the executor of its own group, which is at
    // the center of its fragment (the two groups of a quad that a triangle's edge cuts along its diagonal each cover one pixel).
    assert!(w.contains("if (own) {"), "{w}");
    assert!(w.contains("let at = vec2<f32>(f32(lx), f32(ly)) - vec2<f32>(f32(exec & 1u), f32(exec >> 1u));"), "{w}");
    assert!(w.contains("origin + vec2<f32>(1.0f, 1.0f) + at * size - pos"), "{w}");
}

#[test]
fn a_coarse_fragment_reads_an_input_attachment_inside_the_attachment() {
    let w = module("subpass.frag", coarse);
    // The fragment of two pixels at the edge of an attachment of an odd number of pixels is centered on the edge: the pixel the
    // attachment is read at is kept inside.
    let moved = w.find("gl_SubpassCoord = _wfsr_sub;").expect("moved to its place");
    let kept = w.find("if (_wfsr_coarse && _wfsr_own) { gl_SubpassCoord = min(gl_SubpassCoord, vec2<f32>(textureDimensions(prev_t)) - vec2<f32>(0.5f)); }").expect("kept inside");
    assert!(moved < kept && w.contains("textureLoad(prev_t, vec2<i32>(gl_SubpassCoord)"), "{w}");
    // Nothing is read, or the fragment is a pixel: the pixel is not touched.
    assert!(!module("fragment_rate.frag", coarse).contains("min(gl_SubpassCoord,"));
    assert!(!plain("subpass.frag").contains("min(gl_SubpassCoord,"));
}

#[test]
fn a_coarse_fragment_reads_a_sample_mask_of_the_pixels_it_covers() {
    let w = module("sample_mask_in.frag", coarse);
    // The shader is not shaded per pixel for reading the mask: the mask is the group's covered pixels.
    assert!(w.contains("vk_fsr_setup(vk_f, vk_in.vk_dp.xy, vk_cm, vk_d.x * vk_d.y > 1u);"), "{w}");
    assert!(w.contains("if (_wfsr_coarse) { for (var vk_w = 0u; vk_w < 8u; vk_w = vk_w + 1u) { gl_SampleMaskIn[vk_w] = bitcast<i32>(_wfsr_mask[vk_w]); } }"), "{w}");
    // Without shading rates it is the bit of the sample the draw is for, as before.
    assert!(!plain("sample_mask_in.frag").contains("_wfsr_mask"));
}

#[test]
fn a_coarse_fragment_covers_its_pixels_by_the_bits_of_the_mask_its_executor_wrote() {
    let w = module("samplemask.frag", coarse);
    assert!(w.contains("if (_wfsr_coarse) { vk_cv = ((vk_fsr_bc_u32(bitcast<u32>(gl_SampleMask[_wfsr_bit >> 5u]), _wfsr_exec) >> (_wfsr_bit & 31u)) & 1u) != 0u; }"), "{w}");
    assert!(!plain("samplemask.frag").contains("_wfsr_bit"));
}

#[test]
fn a_vertex_stage_that_is_not_pulled_passes_zeros_for_every_conservative_varying_the_fragment_stage_reads() {
    let w = module("push_ubo.vert", |m| m.conservative = Some(4));
    for decl in [
        "@location(4) @interpolate(linear) vk_crv0: vec4<f32>",
        "@location(5) @interpolate(linear) vk_crv1: vec2<f32>",
        "@location(6) @interpolate(flat) vk_cav0: vec4<f32>",
        "@location(7) @interpolate(flat) vk_cav1: vec2<f32>",
    ] {
        assert!(w.contains(decl), "{decl}: {w}");
    }
    assert!(w.contains("vk_out.vk_cav0 = vec4<f32>(0.0f, 0.0f, 0.0f, 0.0f);"), "{w}");
    assert!(!plain("push_ubo.vert").contains("vk_cav"));
}

fn once(m: &mut BindingMap) {
    m.robust.ms_once = true;
    m.ms_cache = Some((0, vk_shader::VK_MS_BINDING));
    m.ms_tag_varying = Some(4);
}

#[test]
fn the_samples_of_a_fragment_make_its_effects_on_memory_once() {
    let w = module("fragment_rate.frag", once);
    // The records of the pixels, found by the tag of the primitive the vertex stage passes on.
    assert!(w.contains("@group(0) @binding(996) var<storage, read_write> vk_ms_cache: array<u32>;"), "{w}");
    assert!(w.contains("@location(4) @interpolate(flat) vk_mst: u32"), "{w}");
    assert!(w.contains("vk_ms_lead = false;"), "{w}");
    // The atomic runs for the invocation that leads and leaves its result in the records, the others take it from there.
    let guard = w.find("if (vk_ms_lead) {").expect("the atomic is guarded");
    assert!(w[guard..].contains("atomicAdd(") && w[guard..].contains("vk_ms_put(") && w[guard..].contains("vk_ms_take()"), "{w}");
    // (The invocation of any sample still runs the rest: the derivatives and the colour are its own.)
    assert!(w.contains("dpdx") || w.contains("dFdx") || w.contains("textureSample"), "{w}");
    // A draw that is not multisampled has no records.
    let plain = plain("fragment_rate.frag");
    assert!(!plain.contains("vk_ms_") && !plain.contains("vk_mst"), "{plain}");
}

#[test]
fn the_mask_of_a_fragment_is_worked_out_from_the_offsets_to_the_vertices_of_its_triangle() {
    let w = module("sample_mask_in.frag", |m| m.conservative = Some(6));
    // The offsets are the conservative rasterization's varyings; the other samples of the draw are tested against the triangle.
    assert!(w.contains("@location(6) @interpolate(linear) vk_cr0: vec4<f32>"), "{w}");
    assert!(w.contains("fn vk_sample_at(") && w.contains("fn vk_mask_tri("), "{w}");
    assert!(w.contains("if (vk_state.sm.x != 0u) {") && w.contains("gl_SampleMaskIn[0] = bitcast<i32>(vk_m[0]);"), "{w}");
    // Without the varyings (or a shader that does not read the mask) the helpers are not there.
    assert!(!plain("sample_mask_in.frag").contains("vk_mask_tri"));
    assert!(!module("compare.frag", |m| m.conservative = Some(6)).contains("vk_mask_tri"));
}

#[test]
fn the_mask_after_the_depth_and_stencil_tests_keeps_the_samples_that_pass_them() {
    use vk_shader::{DstReads, SampleKind, TileTarget, TileTexture};
    let post = |m: &mut BindingMap| {
        m.conservative = Some(6);
        m.dst = DstReads {
            post_depth: true,
            tile: vec![
                TileTexture { target: TileTarget::Depth, texture: (0, 20), kind: SampleKind::Depth },
                TileTexture { target: TileTarget::Stencil, texture: (0, 21), kind: SampleKind::Uint },
            ],
            ..Default::default()
        };
    };
    let w = module("post_depth_coverage.frag", post);
    // The copies of the depth and the stencil have a layer for each sample; the function tests a sample against its layer.
    assert!(w.contains("@group(0) @binding(20) var vk_tile_d: texture_depth_2d_array;") && w.contains("@group(0) @binding(21) var vk_tile_s: texture_2d_array<u32>;"), "{w}");
    assert!(w.contains("fn vk_early_cmp_f(op: u32, a: f32, b: f32) -> bool {") && w.contains("fn vk_post_depth(xy: vec2<i32>, t: u32, z: f32, front: bool) -> bool {"), "{w}");
    let function = &w[w.find("fn vk_post_depth(").expect("function")..];
    let function = &function[..function.find("\n}\n").expect("end")];
    assert!(function.contains("textureLoad(vk_tile_d, xy, t, 0)") && function.contains("textureLoad(vk_tile_s, xy, t, 0).x"), "{function}");
    // The words of the early tests say which are made, and the facing picks the stencil word of the face.
    assert!(function.contains("(vk_state.dst[3u] & 16u) != 0u") && function.contains("(vk_state.dst[3u] & 1u) != 0u"), "{function}");
    assert!(function.contains("select(vk_state.dst[5u], vk_state.dst[4u], front)") && function.contains("vk_early_cmp_f((vk_state.dst[3u] >> 1u) & 7u, vk_pzf, vk_pzs)"), "{function}");
    // The depth bounds are tested on the depth of the sample too.
    assert!(function.contains("(vk_state.dst[0u] & 1u) != 0u && (vk_pzd < bitcast<f32>(vk_state.dst[1u])"), "{function}");
    // A sample the triangle covers is in the mask when it passes: the depth there follows the slopes of the depth in the window from the
    // depth of the sample being shaded, and the sample being shaded is in the mask (its output is dropped when it fails).
    let entry = &w[w.find("fn vk_main(").expect("entry")..];
    assert!(entry.contains("let vk_gz = vec2<f32>(dpdxFine(vk_in.vk_dp.z), dpdyFine(vk_in.vk_dp.z));"), "{entry}");
    assert!(entry.contains("vk_mask_tri(vk_a - vk_d, vk_b - vk_d, vk_c - vk_d) && vk_post_depth(vec2<i32>(vk_in.vk_dp.xy), vk_t, vk_in.vk_dp.z + dot(vk_gz, vk_d), vk_in.vk_ff)"), "{entry}");
    assert!(entry.contains("var vk_m = array<u32, 2>();"), "{entry}");
    assert_eq!(w.matches("@builtin(front_facing) vk_ff: bool").count(), 1, "{w}");
    // Without a stencil copy the facing does not matter; without the copies, or for a shader that reads the mask before the tests, the mask
    // is the one of the samples the triangle covers.
    let depth_only = module("post_depth_coverage.frag", |m| {
        post(m);
        m.dst.tile.pop();
    });
    assert!(depth_only.contains("vk_post_depth(vec2<i32>(vk_in.vk_dp.xy), vk_t, vk_in.vk_dp.z + dot(vk_gz, vk_d), true)") && !depth_only.contains("vk_ff"), "{depth_only}");
    let none = module("post_depth_coverage.frag", |m| {
        post(m);
        m.dst.tile.clear();
    });
    assert!(none.contains("fn vk_mask_tri(") && !none.contains("vk_post_depth") && !none.contains("vk_gz"), "{none}");
    let before = module("sample_mask_in.frag", post);
    assert!(before.contains("fn vk_mask_tri(") && !before.contains("&& vk_post_depth("), "{before}");
}

#[test]
fn the_samples_of_a_coarse_fragment_are_the_bits_of_its_pixels_above_one_another() {
    let w = module("sample_mask_in.frag", coarse);
    // The pass is for one sample of the image: its bit of each covered pixel of the fragment, the last pixel in raster order lowest.
    assert!(w.contains("let samples = max((vk_state.frag >> 8u) & 255u, 1u);"), "{w}");
    assert!(w.contains("let b = sample + samples * (area - 1u - p);") && w.contains("covered[b >> 5u] = covered[b >> 5u] | (1u << (b & 31u));"), "{w}");
    assert!(w.contains("_wfsr_bit = sample + samples * (area - 1u - ("), "{w}");
    // The mask of the output is read at the same bit, so a pass of any sample finds its own.
    assert!(module("samplemask.frag", coarse).contains(">> (_wfsr_bit & 31u)) & 1u) != 0u; }"));
}

#[test]
fn the_passes_of_a_coarse_fragment_of_a_multisampled_image_interpolate_at_one_place() {
    let w = module("fragment_rate.frag", coarse);
    // A pass interpolates at the sample it is for; the varying is moved to the center of the fragment, whatever the sample.
    assert!(w.contains("_wfsr_vshift = _wfsr_shift + (vec2<f32>(0.5f, 0.5f) - vk_state.sample_pos);"), "{w}");
    assert!(w.contains("return v + dpdxFine(v) * _wfsr_vshift.x + dpdyFine(v) * _wfsr_vshift.y;"), "{w}");
    // The fragment coordinate is the pixel's center moved by the lane's way to the fragment (the sample is not in it).
    assert!(w.contains("gl_FragCoord = vec4<f32>(vk_in.vk_fc.xy + _wfsr_shift"), "{w}");
    // (Every fragment of four pixels has the bits for its samples, whatever the image's: the rate is not cut for the mask.)
    assert!(!w.contains("vk_f.x * vk_f.y > 2u"), "{w}");
}

#[test]
fn the_records_of_the_samples_of_a_coarse_fragment_are_those_of_its_first_pixel_made_by_its_executor() {
    let w = module("fragment_rate.frag", |m| {
        coarse(m);
        once(m);
    });
    assert!(w.contains("if (_wfsr_coarse) { vk_mp = _wfsr_origin; }"), "{w}");
    // Only the executor of the fragment claims the records: the others (one of whom may be in the same pass) would race it.
    assert!(w.contains("} else if (!_wfsr_coarse || _wfsr_lead) {"), "{w}");
    // The effects are the executor's, on the first sample that finds the records free, and the others take the results from them.
    assert!(w.contains("if (_wfsr_lead && vk_ms_lead) {") && w.contains("vk_ms_take()"), "{w}");
    // Without shading rates a pixel has its own records, as before.
    let w = module("fragment_rate.frag", once);
    assert!(!w.contains("_wfsr") && w.contains("vk_ms_lead = false;\n  } else {\n    vk_ms_cache[vk_ms_base] = vk_state.ms.x;"), "{w}");
}

#[test]
fn the_other_pixels_of_a_coarse_fragment_have_their_samples_tested_against_the_triangle() {
    let w = module("sample_mask_in.frag", |m| {
        coarse(m);
        m.conservative = Some(6);
    });
    // Each pixel of the fragment, the offset to it added to the one between the samples; the pass's own pixels keep their bits.
    assert!(w.contains("if (_wfsr_coarse) {\n    let vk_fw = 1u << (_wfsr_rate >> 2u);"), "{w}");
    assert!(w.contains("let vk_d = vk_sample_at(vk_t) - vk_own + vk_o;"), "{w}");
    assert!(w.contains("let vk_bi = vk_t + (vk_state.sm.x - 1u) * (vk_fw * vk_fh - 1u - vk_k);"), "{w}");
    assert!(w.contains("var vk_fm = _wfsr_mask;") && !w.contains("vk_post_depth"), "{w}");
    // The mask of the pixels of the pass alone is what a draw without the table of samples has.
    assert!(w.contains("if (_wfsr_coarse && vk_state.sm.x == 0u) { for (var vk_w = 0u; vk_w < 8u; vk_w = vk_w + 1u) { gl_SampleMaskIn[vk_w] = bitcast<i32>(_wfsr_mask[vk_w]); } }"), "{w}");
}

#[test]
fn the_pixels_of_a_coarse_fragment_that_the_primitive_overlaps_are_the_ones_its_group_counts() {
    let w = module("sample_mask_in.frag", |m| {
        coarse(m);
        m.conservative = Some(6);
    });
    // The offsets to the vertices are worked out before the rate, and an invocation covers its pixel where the primitive overlaps (or
    // covers, with underestimation) the box around it: the executor of the fragment is one of those.
    let at = |s: &str| w.find(s).unwrap_or_else(|| panic!("{s}\n{w}"));
    assert!(at("let vk_co0 = ") < at("vk_fsr_setup(vk_f,"), "{w}");
    assert!(w.contains("let vk_cv = select(0u, 1u, vk_in.vk_hm != 0u && (vk_state.cons.x < 0.5f || vk_cons_test(vk_co0, vk_co1, vk_state.cons.y, vk_state.cons.x > 1.5f)));"), "{w}");
    // (The pixel's own test uses them as they are; a pixel at another place is tested with them moved: `vk_cons_at`.)
    assert_eq!(w.matches("let vk_co0 = ").count(), 1, "{w}");
    assert!(w.contains("fn vk_cons_at(o0: vec4<f32>, o1: vec2<f32>, d: vec2<f32>, reach: f32, covered: bool) -> bool {"), "{w}");
    // Without a rate the test works its offsets out itself.
    let w = module("sample_mask_in.frag", |m| m.conservative = Some(6));
    assert!(w.contains("{ let vk_cs = ") && !w.contains("vk_cons_at(vk_co0"), "{w}");
}

#[test]
fn the_mask_of_a_coarse_fragment_after_the_depth_test_keeps_the_samples_of_its_pixels_that_pass_it() {
    use vk_shader::{DstReads, SampleKind, TileTarget, TileTexture};
    let w = module("post_depth_coverage.frag", |m| {
        coarse(m);
        m.conservative = Some(6);
        m.dst = DstReads { post_depth: true, tile: vec![TileTexture { target: TileTarget::Depth, texture: (0, 20), kind: SampleKind::Depth }], ..Default::default() };
    });
    // Every sample of every pixel of the fragment is tested, the one of the pass included (the rasterizer's coverage of it is in
    // `_wfsr_mask`, but the pixel may fail the depth test): the pixel is the one the fragment has at that place, the depth that of the
    // sample moved along the slopes of the depth in the window.
    assert!(w.contains("var vk_fm = array<u32, 8>();") && w.contains("let vk_xy = vec2<i32>(_wfsr_origin) + vk_px;"), "{w}");
    assert!(w.contains("((_wfsr_mask[vk_bi >> 5u] >> (vk_bi & 31u)) & 1u) != 0u || vk_mask_tri_in(vk_a - vk_d, vk_b - vk_d, vk_c - vk_d)) && vk_post_depth(vk_xy, vk_t, vk_in.vk_dp.z + dot(vk_gz, vk_d), true)"), "{w}");
}

#[test]
fn a_draw_without_shading_rates_is_shaded_as_before() {
    let w = plain("fragment_rate.frag");
    assert!(!w.contains("_wfsr") && !w.contains("vk_fsr") && !w.contains("quadBroadcast"), "{w}");
}

#[test]
fn the_rate_the_vertex_stage_writes_for_the_primitive_is_a_flat_varying() {
    let w = module("fragment_rate.vert", |m| {
        m.robust.fragment_rate = true;
        m.fsr = Some(vk_shader::FragmentRate { primitive_varying: Some(3), attachment: None, density: None });
    });
    assert!(w.contains("@location(3) @interpolate(flat) vk_prv: u32"), "{w}");
    assert!(w.contains("vk_out.vk_prv = u32(gl_PrimitiveShadingRateEXT);"), "{w}");
    assert!(!plain("fragment_rate.vert").contains("vk_prv"));
}

#[test]
fn per_vertex_inputs_and_barycentric_weights_are_read_from_the_vertex_records() {
    // The three vertices' values come from the records the previous stage wrote (where `words` says), the weights from
    // two varyings; the interpolated input stays a varying.
    let w = module("barycentric.frag", |m| {
        m.barycentric = Some(vk_shader::Barycentric { records: 2, perspective: Some(3), linear: Some(4), buffer: (1, 1), sampling: ("", ""), centroid: None, spilled: vec![], locations: vec![0], words: vec![(0, 21), (1, 23)] });
    });
    assert!(w.contains("@group(1) @binding(1) var<storage, read> _wsbuf: array<u32>;"), "{w}");
    assert!(w.contains("@location(2) @interpolate(flat) vk_spi: vec4<u32>"), "{w}");
    // Vertex k's value of location 0 is two words from word 21 of its record.
    for (k, v) in ["x", "y", "z"].into_iter().enumerate() {
        assert!(w.contains(&format!("data_14[{k}] = vec2<f32>(bitcast<f32>(_wsbuf[vk_in.vk_spi.{v} + 21u]), bitcast<f32>(_wsbuf[vk_in.vk_spi.{v} + 22u]));")), "{w}");
    }
    assert!(!w.contains("vk_i0"), "{w}");
    assert!(w.contains("@location(1) vk_i1: f32"), "{w}");
    // The weights of the second and third vertex; the first has the rest.
    assert!(w.contains("@location(3) vk_spb: vec2<f32>") && w.contains("@location(4) @interpolate(linear) vk_spl: vec2<f32>"), "{w}");
    assert!(w.contains("gl_BaryCoordEXT = vec3<f32>(1.0f - vk_in.vk_spb.x - vk_in.vk_spb.y, vk_in.vk_spb.x, vk_in.vk_spb.y);"), "{w}");
}

#[test]
fn inputs_that_did_not_fit_the_inter_stage_variables_are_interpolated_from_the_vertex_records() {
    // All three inputs are read from the records (where `words` says), whatever their interpolation: the flat one at the
    // provoking vertex, the others with the weights of the second and third vertex, the first having the rest.
    let w = module("spill.frag", |m| {
        m.barycentric = Some(vk_shader::Barycentric {
            records: 3,
            perspective: Some(4),
            linear: Some(5),
            buffer: (1, 1),
            sampling: ("", ""),
            centroid: None,
            spilled: vec![0, 1, 2],
            locations: vec![],
            words: vec![(0, 21), (1, 25), (2, 27)],
        });
    });
    assert!(!w.contains("vk_i0") && !w.contains("vk_i1") && !w.contains("vk_i2"), "{w}");
    assert!(w.contains("@location(3) @interpolate(flat) vk_spi: vec4<u32>"), "{w}");
    assert!(w.contains("@location(4) vk_spb: vec2<f32>") && w.contains("@location(5) @interpolate(linear) vk_spl: vec2<f32>"), "{w}");
    // (The weights are no builtin the shader reads.)
    assert!(!w.contains("gl_BaryCoord"), "{w}");
    assert!(w.contains("let vk_pv = select(vk_in.vk_spi.x, vk_in.vk_spi.z, (vk_state.frag & 2147483648u) != 0u);"), "{w}");
    assert!(w.contains("vec4<u32>(_wsbuf[vk_pv + 21u], _wsbuf[vk_pv + 22u], _wsbuf[vk_pv + 23u], _wsbuf[vk_pv + 24u])"), "{w}");
    let at = |v: &str, word: u32| format!("vec2<f32>(bitcast<f32>(_wsbuf[vk_in.vk_spi.{v} + {word}u]), bitcast<f32>(_wsbuf[vk_in.vk_spi.{v} + {}u]))", word + 1);
    assert!(
        w.contains(&format!(
            "({} * (1.0f - vk_in.vk_spb.x - vk_in.vk_spb.y) + {} * vk_in.vk_spb.x + {} * vk_in.vk_spb.y)",
            at("x", 25),
            at("y", 25),
            at("z", 25)
        )),
        "{w}"
    );
    assert!(w.contains("(bitcast<f32>(_wsbuf[vk_in.vk_spi.x + 27u]) * (1.0f - vk_in.vk_spl.x - vk_in.vk_spl.y) + bitcast<f32>(_wsbuf[vk_in.vk_spi.y + 27u]) * vk_in.vk_spl.x"), "{w}");
}

#[test]
fn flat_inputs_that_did_not_fit_need_no_weights() {
    let w = module("spill.frag", |m| {
        m.barycentric = Some(vk_shader::Barycentric {
            records: 3,
            perspective: None,
            linear: None,
            buffer: (1, 1),
            sampling: ("", ""),
            centroid: None,
            spilled: vec![0],
            locations: vec![],
            words: vec![(0, 21)],
        });
    });
    // (The two others stay varyings.)
    assert!(w.contains("@location(1) vk_i1: vec2<f32>") && w.contains("@location(2) @interpolate(linear) vk_i2: f32"), "{w}");
    assert!(!w.contains("vk_spb") && !w.contains("vk_spl") && !w.contains("vk_i0"), "{w}");
    assert!(w.contains("_wsbuf[vk_pv + 24u]"), "{w}");
}

#[test]
fn a_spilled_location_the_previous_stage_does_not_write_reads_zeros() {
    let w = module("spill.frag", |m| {
        m.barycentric = Some(vk_shader::Barycentric {
            records: 3,
            perspective: None,
            linear: None,
            buffer: (1, 1),
            sampling: ("", ""),
            centroid: None,
            spilled: vec![0],
            locations: vec![],
            words: vec![],
        });
    });
    assert!(w.contains("= vec4<u32>();") && !w.contains("_wsbuf[vk_pv"), "{w}");
}

#[test]
fn an_explicit_vertex_parameter_is_read_at_the_vertex_the_shader_picks() {
    let words = common::words("amd_explicit_vertex.frag");
    // The input is a per-vertex one for the pipeline (the previous stage's records are read), though its type is one value's.
    assert_eq!(analyze(&words, "main", Stage::Fragment).unwrap().per_vertex_inputs, vec![1]);
    let w = module("amd_explicit_vertex.frag", |m| {
        m.barycentric = Some(vk_shader::Barycentric { records: 2, perspective: None, linear: None, centroid: None, buffer: (1, 1), sampling: ("", ""), spilled: vec![], locations: vec![1], words: vec![(1, 21)] });
    });
    assert!(w.contains(": array<vec4<f32>, 3>;"), "{w}");
    for k in 0..3 {
        assert!(w.contains(&format!("[min(u32({k}u), 2u)]")), "{w}");
    }
    // Vertex k's value is four words from word 21 of its record.
    assert!(w.contains("bitcast<f32>(_wsbuf[vk_in.vk_spi.z + 24u])"), "{w}");
}

#[test]
fn per_vertex_inputs_without_records_are_an_error() {
    let words = common::words("barycentric.frag");
    let e = generate(&words, "main", Stage::Fragment, &HashMap::new(), &BindingMap::default()).unwrap_err();
    assert!(e.0.contains("vertex records"), "{e}");
}

#[test]
fn per_vertex_locations_are_a_fact_of_the_fragment_shader() {
    let info = analyze(&common::words("barycentric.frag"), "main", Stage::Fragment).unwrap();
    assert_eq!(info.per_vertex_inputs, vec![0]);
    assert!(info.builtins_in.iter().any(|b| b == "gl_BaryCoordEXT") && info.builtins_in.iter().any(|b| b == "gl_BaryCoordNoPerspEXT"));
}

#[test]
fn weights_are_read_at_a_sample_the_centroid_or_an_offset() {
    let w = module("barycentric_sample.frag", |m| {
        m.barycentric = Some(vk_shader::Barycentric { records: 2, perspective: Some(3), linear: Some(4), centroid: Some(5), buffer: (1, 1), sampling: ("", ""), spilled: vec![], locations: vec![0], words: vec![(0, 21)] });
    });
    // The sample count is the state buffer's (OpenGL keeps it in the default block); the offsets of the samples are made by the
    // entry, the position of the sample being shaded is the state buffer's.
    assert!(!w.contains("_u._w_"), "{w}");
    assert!(w.contains("fn _w_sofs(") && w.contains("_w_sofs(u32(v") && w.contains("f32((vk_state.frag >> 8u) & 255u)"), "{w}");
    assert!(w.contains("var<private> _W_IPOFS: vec2<f32>;"), "{w}");
    assert!(!w.contains("@builtin(sample_index)") && !w.contains("@builtin(sample_mask)"), "{w}");
    // The inputs are evaluated at the sample the draw is made for, so the way to the center is minus its offset.
    assert!(w.contains("_W_IPOFS = vec2<f32>(0.5f, 0.5f) - vk_state.sample_pos;") && w.contains("gl_SamplePosition = vk_state.sample_pos;"), "{w}");
    // The perspective weights are moved from the screen-linear ones and corrected with the w of the three vertices.
    assert!(w.contains("fn _w_bary_at(o: vec2<f32>)") && w.contains("_w_bary_at(_w_sofs(u32("), "{w}");
    assert!(w.contains("_wbinvw = vec3<f32>(1.0f / bitcast<f32>(_wsbuf[vk_in.vk_spi.x + 3u]), 1.0f / bitcast<f32>(_wsbuf[vk_in.vk_spi.y + 3u]),"), "{w}");
    // The centroid is the rasterizer's: the weights come from a centroid-sampled varying, nothing from the coverage.
    assert!(w.contains("@location(5) @interpolate(linear, centroid) vk_spk: vec2<f32>") && !w.contains("_wcofs"), "{w}");
}

#[test]
fn the_centroid_weights_come_from_a_centroid_sampled_varying() {
    let c = common::words("barycentric_centroid.frag");
    let info = analyze(&c, "main", Stage::Fragment).unwrap();
    assert!(info.builtins_in.iter().any(|b| b == "_w_bary_centroid"));
    let mut map = common::binding_map(&info);
    map.barycentric = Some(vk_shader::Barycentric { records: 2, perspective: Some(3), linear: Some(4), centroid: Some(5), buffer: (1, 1), sampling: ("", ""), spilled: vec![], locations: vec![0], words: vec![(0, 21)] });
    let w = generate(&c, "main", Stage::Fragment, &HashMap::new(), &map).unwrap().wgsl;
    // The perspective-correct weights at the centroid: the screen-linear ones there, corrected with the w of the vertices.
    assert!(w.contains("@location(5) @interpolate(linear, centroid) vk_spk: vec2<f32>"), "{w}");
    assert!(w.contains("fn _w_bary_c() -> vec3<f32>") && w.matches("_w_bary_c()").count() >= 2, "{w}");
    assert!(w.contains("_wbinvw = vec3<f32>(1.0f / bitcast<f32>(_wsbuf[vk_in.vk_spi.x + 3u]),"), "{w}");
    assert!(!w.contains("@builtin(sample_mask)") && !w.contains("@builtin(sample_index)") && !w.contains("_wcofs"), "{w}");
}

#[test]
fn weights_with_a_sampling_qualifier_are_interpolated_that_way() {
    let words = common::words("barycentric_qualified.frag");
    let info = analyze(&words, "main", Stage::Fragment).unwrap();
    assert_eq!(info.barycentric_sampling, ("centroid", "sample"));
    let mut map = common::binding_map(&info);
    map.barycentric = Some(vk_shader::Barycentric { records: 2, perspective: Some(3), linear: Some(4), buffer: (1, 1), sampling: info.barycentric_sampling, centroid: None, spilled: vec![], locations: vec![], words: vec![] });
    let w = generate(&words, "main", Stage::Fragment, &HashMap::new(), &map).unwrap().wgsl;
    assert!(w.contains("@location(3) @interpolate(perspective, centroid) vk_spb: vec2<f32>"), "{w}");
    assert!(w.contains("@location(4) @interpolate(linear, sample) vk_spl: vec2<f32>"), "{w}");
}

#[test]
fn the_amd_barycentric_built_ins_are_the_weights_of_the_second_and_third_vertex() {
    let words = common::words("amd_barycentric.frag");
    let info = analyze(&words, "main", Stage::Fragment).unwrap();
    assert!(info.builtins_in.iter().any(|b| b == "gl_BaryCoordEXT") && info.builtins_in.iter().any(|b| b == "gl_BaryCoordNoPerspEXT"));
    assert_eq!(info.barycentric_sampling, ("centroid", "sample"));
    let mut map = common::binding_map(&info);
    map.barycentric = Some(vk_shader::Barycentric { records: 2, perspective: Some(3), linear: Some(4), buffer: (1, 1), sampling: info.barycentric_sampling, centroid: None, spilled: vec![], locations: vec![], words: vec![] });
    let w = generate(&words, "main", Stage::Fragment, &HashMap::new(), &map).unwrap().wgsl;
    assert!(w.contains("@location(3) @interpolate(perspective, centroid) vk_spb: vec2<f32>"), "{w}");
    assert!(w.contains("@location(4) @interpolate(linear, sample) vk_spl: vec2<f32>"), "{w}");
    // The value read is the last two of the three weights (the first vertex has what is left of one).
    assert!(w.contains("gl_BaryCoordEXT.yz") && w.contains("gl_BaryCoordNoPerspEXT.yz"), "{w}");
}

#[test]
fn a_workgroup_variable_has_no_initializer_in_wgsl() {
    let w = plain("workgroup_null_init.comp");
    // (The initializer of a workgroup variable is the null constant: the memory starts as zeros in WGSL.)
    let line = w.lines().find(|l| l.starts_with("var<workgroup>")).unwrap_or_else(|| panic!("{w}"));
    assert!(line.ends_with(": array<vec4<u32>, 1024>;"), "{line}");
}

#[test]
fn a_fence_in_uniform_flow_is_the_barrier_of_the_workgroup() {
    let w = plain("fences.comp");
    // WGSL has no fences: the release, the acquire and the `memoryBarrierBuffer()` at the top level are a storage and a
    // workgroup barrier each; the ones in `if (i == 0)` stay out.
    assert_eq!(w.matches("storageBarrier();").count(), 3, "{w}");
    assert_eq!(w.matches("workgroupBarrier();").count(), 3, "{w}");
    // The release is ahead of the store of the guard, the acquire behind the load of the partner's.
    let (release, store) = (w.find("storageBarrier();").unwrap(), w.find("atomicStore(").unwrap());
    assert!(release < store, "{w}");
    let (load, acquire) = (w.find("atomicLoad(").unwrap(), w.rfind("storageBarrier();").unwrap());
    assert!(load < acquire, "{w}");
}

#[test]
fn a_release_and_an_acquire_between_workgroups_order_the_accesses_by_data_dependence() {
    // The barrier of the workgroup orders nothing between workgroups, and WGSL has no wider fence: the release and the acquire at
    // queue family scope each make the fence value, which the accesses after them depend on, out of the results of the ones
    // before.
    let w = plain("message_passing.comp");
    let fence = "_w_fz = _w_acc * _w_fsrc();";
    assert_eq!(w.matches(fence).count(), 2, "{w}");
    let (release, acquire) = (w.find(fence).unwrap(), w.rfind(fence).unwrap());
    let set = w.find("bitcast<u32>(1u)").or_else(|| w.find(", 1u")).unwrap_or_else(|| panic!("{w}"));
    let take = w.find("bitcast<u32>(2u)").or_else(|| w.find(", 2u")).unwrap_or_else(|| panic!("{w}"));
    assert!(release < set && set < take && take < acquire, "{w}");
    // The guard's atomics feed the state the fence is made of.
    assert!(w[set..take].contains("_w_acc = _w_acc |"), "{w}");
}

#[test]
fn a_release_and_an_acquire_in_the_workgroup_are_its_barrier_only() {
    let w = plain("message_passing_workgroup.comp");
    assert!(!w.contains("_w_fz = _w_acc"), "{w}");
    assert_eq!(w.matches("storageBarrier();").count(), 2, "{w}");
}

#[test]
fn a_fence_behind_a_conditional_exit_is_not_a_barrier() {
    let w = plain("fence_after_exit.comp");
    assert!(!w.contains("storageBarrier();") && !w.contains("workgroupBarrier();"), "{w}");
}

#[test]
fn the_samples_of_every_count_are_at_distinct_positions_inside_the_pixel() {
    for count in [2u32, 4, 8, 16, 32, 64] {
        let mut seen = std::collections::HashSet::new();
        for i in 0..count {
            let (x, y) = vk_shader::sample_position(count, i);
            assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y), "{count} samples: sample {i} at ({x}, {y})");
            assert!(seen.insert((x.to_bits(), y.to_bits())), "{count} samples: sample {i} repeats a position");
        }
    }
}

#[test]
fn the_samples_of_a_large_count_share_no_coordinate() {
    // (An edge that crosses a pixel at an angle can then have any number of the samples on its one side: a test of
    // interpolation at the samples tells 33 values apart in 32 samples only if it can.)
    for count in [32u32, 64] {
        let positions: Vec<(f32, f32)> = (0..count).map(|i| vk_shader::sample_position(count, i)).collect();
        for coordinate in [|p: &(f32, f32)| p.0.to_bits(), |p: &(f32, f32)| p.1.to_bits()] {
            let distinct: std::collections::HashSet<u32> = positions.iter().map(coordinate).collect();
            assert_eq!(distinct.len(), count as usize, "{count} samples");
        }
    }
}

#[test]
fn the_samples_of_a_large_count_are_as_many_in_every_half_and_quarter_of_the_pixel_and_as_many_odd_as_even() {
    // (A primitive that covers a half or a quarter of the pixel, or a whole number of them, then has the same number of the samples
    // that a sample mask of alternate bits keeps, whatever the primitive: a test that counts the colors of such draws against those
    // of the draw without the mask finds no more of them.)
    for count in [32u32, 64] {
        let positions: Vec<(f32, f32)> = (0..count).map(|i| vk_shader::sample_position(count, i)).collect();
        assert!(positions.iter().all(|&(x, y)| (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y)), "{count} samples");
        let kept = |inside: &dyn Fn(&(f32, f32)) -> bool| {
            let of: Vec<usize> = (0..count as usize).filter(|&i| inside(&positions[i])).collect();
            (of.len(), of.iter().filter(|&&i| i % 2 == 1).count())
        };
        for (name, inside) in [
            ("left", &(|p: &(f32, f32)| p.0 < 0.5) as &dyn Fn(&(f32, f32)) -> bool),
            ("upper", &|p: &(f32, f32)| p.1 < 0.5),
            ("upper left", &|p: &(f32, f32)| p.0 < 0.5 && p.1 < 0.5),
            ("upper right", &|p: &(f32, f32)| p.0 >= 0.5 && p.1 < 0.5),
            ("lower left", &|p: &(f32, f32)| p.0 < 0.5 && p.1 >= 0.5),
            ("lower right", &|p: &(f32, f32)| p.0 >= 0.5 && p.1 >= 0.5),
        ] {
            let (all, odd) = kept(inside);
            let share = if name.contains(' ') { 4 } else { 2 };
            assert_eq!((all, odd), ((count / share) as usize, (count / share / 2) as usize), "{count} samples, {name}");
        }
    }
}

/// A fragment shader whose only output is the stencil reference it exports: `OpStore %ref %one` in a module with no color or depth output.
fn stencil_ref_only_fragment() -> Vec<u32> {
    fn op(code: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![(operands.len() as u32 + 1) << 16 | code];
        v.extend_from_slice(operands);
        v
    }
    fn text(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        bytes.resize(bytes.len().div_ceil(4) * 4, 0);
        bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    // Ids: 1 main, 2 reference variable, 3 void, 4 function type, 5 int, 6 pointer, 7 constant, 8 label.
    let mut w = vec![0x0723_0203, 0x0001_0000, 0, 9, 0];
    w.extend(op(17, &[1])); // Shader
    w.extend(op(17, &[5013])); // StencilExportEXT
    w.extend(op(10, &text("SPV_EXT_shader_stencil_export")));
    w.extend(op(14, &[0, 1]));
    w.extend(op(15, &[&[4, 1][..], &text("main"), &[2]].concat())); // Fragment
    w.extend(op(16, &[1, 7])); // OriginUpperLeft
    w.extend(op(16, &[1, 5027])); // StencilRefReplacingEXT
    w.extend(op(71, &[2, 11, 5014])); // BuiltIn FragStencilRefEXT
    w.extend(op(19, &[3]));
    w.extend(op(33, &[4, 3]));
    w.extend(op(21, &[5, 32, 1]));
    w.extend(op(32, &[6, 3, 5]));
    w.extend(op(59, &[6, 2, 3]));
    w.extend(op(43, &[5, 7, 1]));
    w.extend(op(54, &[3, 1, 0, 4]));
    w.extend(op(248, &[8]));
    w.extend(op(62, &[2, 7]));
    w.extend(op(253, &[]));
    w.extend(op(56, &[]));
    w
}

#[test]
fn a_stencil_reference_alone_still_discards_the_fragments_outside_the_step() {
    let w = stencil_ref_only_fragment();
    let info = analyze(&w, "main", Stage::Fragment).unwrap();
    let map = common::binding_map(&info);
    let wgsl = generate(&w, "main", Stage::Fragment, &HashMap::new(), &map).unwrap().wgsl;
    // (No output struct: the step test is all the entry point has after the shader.)
    assert!(!wgsl.contains("-> VkFragmentOut"), "{wgsl}");
    assert!(wgsl.contains("discard;") && wgsl.contains("gl_FragStencilRefARB"), "{wgsl}");
    assert!(wgsl.contains("vk_state.frag"), "{wgsl}");
    // A step of a whole reference keeps the fragments whose reference has the step's value in the bits of its mask.
    let exact = format!("(vk_state.frag & {}u) != 0u && (u32(gl_FragStencilRefARB) & ((vk_state.dst[{}u] >> 8u) & 255u)) != (vk_state.dst[{}u] & 255u)", vk_shader::FRAGMENT_STENCIL_EXACT, vk_shader::DST_STENCIL_STEP_WORD, vk_shader::DST_STENCIL_STEP_WORD);
    assert!(wgsl.contains(&exact), "{wgsl}");
}

#[test]
fn an_array_of_constant_data_is_stored_and_a_specialization_replaces_its_bytes() {
    let name = "constant_data.comp";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    let map = common::binding_map(&info);
    let plain = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    // ("abcd", little endian.)
    assert!(plain.contains(&u32::from_le_bytes(*b"abcd").to_string()), "{plain}");
    assert!(plain.contains(&u32::from_le_bytes(*b"yz\0\0").to_string()), "{plain}");
    // A specialization names the item count and all the bytes of the data.
    let mut spec: HashMap<u32, Vec<u8>> = HashMap::new();
    spec.insert(0, 8u32.to_le_bytes().to_vec());
    spec.insert(1, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ\0\0\0\0\0\0".to_vec());
    let specialized = vk_shader::generate(&w, "main", stage, &spec, &map).unwrap().wgsl;
    assert!(specialized.contains(&u32::from_le_bytes(*b"ABCD").to_string()), "{specialized}");
    assert!(!specialized.contains(&u32::from_le_bytes(*b"abcd").to_string()), "{specialized}");
}

#[test]
fn an_abort_stores_its_message_in_the_fault_buffer_and_stops_the_invocation() {
    let name = "abort_const.comp";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    assert!(info.abort);
    let map = common::binding_map(&info);
    let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    // The frame: 2 words of length, then the message (48 bytes of text, 18 words of data) rounded to eight bytes.
    let frame = 2 + (48 + 18 * 4) / 8 * 2;
    assert!(wgsl.contains(&format!("_wfault_reserve({frame}u)")), "{wgsl}");
    assert!(wgsl.contains(&format!("_wfault_st(ab0, {}u);", 48 + 18 * 4)) || wgsl.contains(&format!("{}u);", 48 + 18 * 4)), "{wgsl}");
    assert!(wgsl.contains("var<storage, read_write> _wfault: array<atomic<u32>>;"), "{wgsl}");
    assert!(wgsl.contains("_wabrt = true;"), "{wgsl}");
    // The data of the message reached the buffer (0xDEADBEEF), stored by the helper of the layout type.
    assert!(wgsl.contains(&0xdeadbeefu32.to_string()), "{wgsl}");
}

#[test]
fn a_caller_of_a_function_that_aborts_stops_with_it() {
    let name = "abort_call.comp";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    assert!(info.abort);
    let map = common::binding_map(&info);
    let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    assert!(wgsl.contains("if (_wabrt) {"), "{wgsl}");
    let after_call = wgsl.split("if (_wabrt) {").nth(1).unwrap();
    assert!(after_call.trim_start().starts_with("return;"), "{wgsl}");
    // A shader that never aborts has no fault buffer.
    let plain = common::words("constant_data.comp");
    let info = vk_shader::analyze(&plain, "main", Stage::Compute).unwrap();
    assert!(!info.abort);
}

#[test]
fn signed_64_bit_constant_data_is_stored_as_words() {
    let name = "constant_data_i64.comp";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    let map = common::binding_map(&info);
    let plain = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    assert!(plain.contains(&u32::from_le_bytes(*b"abcd").to_string()), "{plain}");
    assert!(plain.contains(&u32::from_le_bytes(*b"uvwx").to_string()), "{plain}");
    // (Two items of other text: the count 2 and the data replace the declared ones.)
    let mut spec: HashMap<u32, Vec<u8>> = HashMap::new();
    spec.insert(0, 2u32.to_le_bytes().to_vec());
    spec.insert(1, b"ABCDEFGHIJKLMNOP".to_vec());
    let specialized = vk_shader::generate(&w, "main", stage, &spec, &map).unwrap().wgsl;
    assert!(specialized.contains(&u32::from_le_bytes(*b"ABCD").to_string()), "{specialized}");
    assert!(!specialized.contains(&u32::from_le_bytes(*b"abcd").to_string()), "{specialized}");
    // A specialization of one byte reaches the data as well (CTS: `specialization.count_and_data.width_1`).
    let mut one: HashMap<u32, Vec<u8>> = HashMap::new();
    one.insert(0, 1u32.to_le_bytes().to_vec());
    one.insert(1, b"A".to_vec());
    let narrow = vk_shader::generate(&w, "main", stage, &one, &map).unwrap().wgsl;
    assert!(narrow.contains("65u") || narrow.contains("65"), "{narrow}");
}

#[test]
fn a_constant_array_longer_than_wgsl_allows_is_stored_in_chunks() {
    let name = "long_array.comp";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    let map = common::binding_map(&info);
    let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    // No array type has more items than WGSL allows; the chunks are 16384 items, and the last one holds the rest. The items
    // are 8 bits wide: four to a word (a word per item would be 280 KB of private memory for every invocation).
    assert!(!wgsl.contains("array<i32, 70000>"), "{}", &wgsl[..400]);
    assert!(wgsl.contains("array<u32, 4096>") && wgsl.contains("array<u32, 1116>"), "{}", &wgsl[..400]);
    assert!(wgsl.contains("bitcast<i32>("), "{}", &wgsl[..800]);
    assert!(wgsl.contains("spvRawSt0(0u);"), "{}", &wgsl[..400]);
    assert!(wgsl.contains("+ 65536u"), "{}", &wgsl[..400]);
}

#[test]
fn a_constant_array_beyond_the_scalar_limit_is_stored_to_a_typed_block_in_chunks() {
    for (name, per_chunk, chunks) in [("long_array_u32.comp", 16384, 3), ("long_array_i64.comp", 8192, 3)] {
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let map = common::binding_map(&info);
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        // (Tint rejects a constructor or a `let` of a type of more than 32767 scalar elements.)
        assert_eq!(wgsl.matches("const c").count(), chunks, "{name}: {}", &wgsl[..300]);
        assert!(!wgsl.contains("= v"), "{name}: {}", &wgsl[..300]);
        assert!(wgsl.contains(&format!("for (var i = 0u; i < {per_chunk}u; i++) {{ blk_2.m0[i + 0u] = c")), "{name}");
        assert!(wgsl.contains(&format!("blk_2.m0[i + {per_chunk}u] = c")), "{name}");
    }
}

#[test]
fn the_items_of_a_long_constant_array_are_words_of_a_pool_where_the_pipeline_binds_one() {
    // (The words of the pool: four 8-bit items to a word, a word for a 32-bit item, two for a 64-bit item.)
    for (name, words, read) in [("long_array.comp", 17500, "bitcast<i32>(("), ("long_array_u32.comp", 40000, "= vk_kc[0u + "), ("long_array_i64.comp", 40000, "vec2<u32>(vk_kc[")] {
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        assert_eq!(info.const_pool.len(), words, "{name}");
        let mut map = common::binding_map(&info);
        let own = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        assert!(own.contains("const c") && !own.contains("vk_kc"), "{name}: {}", &own[..300]);
        let binding = vk_shader::consts_binding(stage);
        map.consts = Some((0, binding));
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        assert!(!wgsl.contains("const c"), "{name}: {}", &wgsl[..300]);
        assert!(wgsl.contains(&format!("@group(0) @binding({binding}) var<storage, read> vk_kc: array<u32>;")), "{name}");
        assert!(wgsl.contains(read), "{name}: {wgsl}");
    }
    // A map without the binding keeps the arrays in the shader: a stage with no long constant array has no pool.
    let plain = common::words("constant_data.comp");
    assert!(vk_shader::analyze(&plain, "main", Stage::Compute).unwrap().const_pool.is_empty());
}

#[test]
fn tile_image_reads_load_the_copies_of_the_attachments_at_the_fragments_pixel() {
    use vk_shader::{SampleKind, TileTarget, TileTexture};
    let name = "tile_image.frag";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    // The reads are of the color attachment of location 1, the depth and the stencil; only the depth is non-coherent.
    let mut targets: Vec<TileTarget> = info.tile.reads.iter().map(|r| r.target).collect();
    targets.sort();
    assert_eq!(targets, [TileTarget::Color(1), TileTarget::Depth, TileTarget::Stencil]);
    assert_eq!(info.tile.non_coherent, 2);
    assert!(info.tile.coherent());
    // (Tile images are not descriptors.)
    assert!(info.resources.is_empty(), "{:?}", info.resources);
    let mut map = common::binding_map(&info);
    map.dst.tile = vec![
        TileTexture { target: TileTarget::Color(1), texture: (0, 20), kind: SampleKind::Float },
        TileTexture { target: TileTarget::Depth, texture: (0, 21), kind: SampleKind::Depth },
        TileTexture { target: TileTarget::Stencil, texture: (0, 22), kind: SampleKind::Uint },
    ];
    let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    assert!(wgsl.contains("@group(0) @binding(20) var vk_tile_c1: texture_2d_array<f32>;"), "{wgsl}");
    assert!(wgsl.contains("@group(0) @binding(21) var vk_tile_d: texture_depth_2d_array;"), "{wgsl}");
    assert!(wgsl.contains("@group(0) @binding(22) var vk_tile_s: texture_2d_array<u32>;"), "{wgsl}");
    // The sample operand picks the layer (clamped to the layers the copy has); without one it is the sample being shaded.
    assert!(wgsl.contains("textureLoad(vk_tile_c1, vec2<i32>(gl_FragCoord.xy), clamp("), "{wgsl}");
    assert!(wgsl.contains("textureNumLayers(vk_tile_c1)"), "{wgsl}");
    assert!(wgsl.contains("textureLoad(vk_tile_d, vec2<i32>(gl_FragCoord.xy), clamp(gl_SampleID"), "{wgsl}");
    // A ranged depth image stores the depth affinely: the read maps it back.
    assert!(wgsl.contains("/ vk_state.depth_store.y + vk_state.depth_store.x, (vk_state.frag & 4u) != 0u)"), "{wgsl}");
    assert!(wgsl.contains("textureLoad(vk_tile_s, vec2<i32>(gl_FragCoord.xy), clamp(") && wgsl.contains(".x"), "{wgsl}");
}

#[test]
fn the_images_and_samplers_of_the_heaps_are_variables_with_the_binding_of_their_offset() {
    let resources = |n: &str| analyze(&common::words(n), "main", Stage::Compute).unwrap().resources;
    let r = resources("heap_sampler.comp");
    assert!(r.iter().any(|r| (r.set, r.binding) == (0, vk_shader::NATIVE_RESOURCE_BINDING) && matches!(r.kind, ResourceKind::SampledImage(_))), "{r:?}");
    assert!(r.iter().any(|r| (r.set, r.binding) == (0, vk_shader::NATIVE_SAMPLER_BINDING) && matches!(r.kind, ResourceKind::Sampler { .. })), "{r:?}");
    // A texel buffer, written, and one the code takes the address of a texel of for an atomic.
    let r = resources("heap_texel_buffer.comp");
    assert!(r.iter().any(|r| r.binding == vk_shader::NATIVE_RESOURCE_BINDING && matches!(r.kind, ResourceKind::StorageTexelBuffer(..))), "{r:?}");
    let r = resources("heap_texel_atomic.comp");
    assert!(r.iter().any(|r| r.binding == vk_shader::NATIVE_RESOURCE_BINDING && matches!(r.kind, ResourceKind::BufferedTexelBuffer(_))), "{r:?}");
    let w = plain("heap_texel_atomic.comp");
    assert!(w.contains("atomicAdd(&img16["), "{w}");
}

#[test]
fn an_untyped_pointer_parameter_takes_the_image_each_call_passes() {
    // One call passes an image of the heap, the other a variable of a set and binding.
    let w = plain("heap_call_binding.comp");
    assert!(w.contains("fn fn_25(a26_t: texture_2d<u32>)"), "{w}");
    assert!(w.contains("fn_25(tex32_t)") && w.contains("fn_25(tex4_t)"), "{w}");
}

#[test]
fn the_length_of_an_array_in_a_buffer_of_the_heap_is_from_the_range_of_its_descriptor() {
    let w = plain("heap_array_length.comp");
    assert!(w.contains("let _whn1 = bda_ld(((vk_state.heap.x + 80u) >> 2u));"), "{w}");
    assert!(w.contains("(max(_whn1, ((_whp0 + 16u) - _whp0)) - ((_whp0 + 16u) - _whp0)) / 16u)"), "{w}");
}

#[test]
fn buffers_of_the_heap_passed_to_a_function_are_a_slot_of_the_variable_pointers() {
    // The only "buffers" are those of the heap, in the device address space: the slot after the real ones.
    let w = plain("heap_call_buffer.comp");
    assert!(w.contains("fn_26((0u + _whp0), (0u + _whp2))"), "{w}");
    assert!(w.contains("case 0u: { return bda_ld(i & 0x1fffffffu); }"), "{w}");
}

#[test]
fn an_integer_texture_sampled_with_each_sampler_of_an_array_reads_the_record_of_that_pair() {
    let w = module("sampler_array_int.comp", |m| {
        m.pairs = (0..8).map(|k| vk_shader::PairState { texture: (0, 0, 0), sampler: (0, 1, k), state: 10 + k }).collect();
    });
    for k in 10..18 {
        assert!(w.contains(&format!("vk_state.smp[{k}u]")), "record {k}: {w}");
    }
}

#[test]
fn an_array_of_images_of_the_heap_indexed_at_run_time_is_a_window_of_the_heap() {
    let r = analyze(&common::words("heap_dynamic_image.comp"), "main", Stage::Compute).unwrap().resources;
    let array = r.iter().find(|r| (r.set, r.binding) == (0, vk_shader::NATIVE_RESOURCE_BINDING)).unwrap_or_else(|| panic!("{r:?}"));
    assert!(matches!(array.kind, ResourceKind::StorageTexelBuffer(..) | ResourceKind::BufferedTexelBuffer(_)), "{array:?}");
    assert_eq!(array.count, 4, "{array:?}");
    let w = plain("heap_dynamic_image.comp");
    assert!(w.contains("img") && w.contains("textureStore") || w.contains("atomicStore"), "{w}");
}

#[test]
fn an_image_and_a_sampler_indexed_by_different_values_are_chosen_among_all_their_pairs() {
    let w = plain("pair_arrays.comp");
    // (4 images x 3 samplers: eleven cases and the default.)
    assert!(w.contains("case 10i:") && !w.contains("case 11i:") && w.contains("texs_3_t") && w.contains("smps_2_s"), "{w}");
}

#[test]
fn an_image_of_the_heap_reached_again_is_one_variable() {
    for name in ["heap_msaa_read.comp", "heap_msaa_glsl.comp"] {
        let r = analyze(&common::words(name), "main", Stage::Compute).unwrap().resources;
        let images: Vec<_> = r.iter().filter(|r| r.binding >= vk_shader::NATIVE_RESOURCE_BINDING).collect();
        assert_eq!(images.len(), 1, "{name}: {images:?}");
        let w = plain(name);
        // (One declaration of the image, four fetches from it.)
        assert_eq!(w.matches("var tex").count(), 1, "{name}: {w}");
        assert_eq!(w.matches("(_wms_load_tex").count(), 4, "{name}: {w}");
    }
}

#[test]
fn a_multisampled_storage_image_is_the_array_of_its_samples_with_the_size_and_samples_of_its_record() {
    let r = analyze(&common::words("msaa_storage.comp"), "main", Stage::Compute).unwrap().resources;
    let images: Vec<_> = r.iter().filter(|r| matches!(&r.kind, ResourceKind::StorageImage(f, _) if f.multisampled)).collect();
    assert_eq!(images.len(), 2, "{r:?}");
    let w = plain("msaa_storage.comp");
    // (A plane of the array for each sample, in the one WebGPU texture the sample layers make.)
    assert_eq!(w.matches("texture_storage_2d_array<r32float, read_write>").count(), 2, "{w}");
    // (The sizes and the sample count come from the record of the descriptor, the layer of an arrayed image is layer * samples + sample.)
    assert!(w.contains("bitcast<vec4<u32>>(vk_state.smp[") && !w.contains("_u._w_"), "{w}");
    assert!(w.contains("textureNumLayers(img5)") && w.contains(".w, 1u)"), "{w}");
}

#[test]
fn the_storage_images_a_pipeline_spills_are_buffers_whatever_their_format() {
    // (Two multisampled r32float images, read and written with plain accesses: WebGPU's own storage textures.)
    let native = plain("msaa_storage.comp");
    assert_eq!(native.matches("texture_storage_2d_array<r32float, read_write>").count(), 2, "{native}");
    let w = module("msaa_storage.comp", |m| {
        robust(m, false, false);
        m.robust.buffered_images.insert(0, 0);
    });
    // The image at binding 0 is a buffer of words now, the one at binding 2 is still a texture.
    assert!(w.contains("var<storage, read_write> img3: array<atomic<u32>>"), "{w}");
    assert_eq!(w.matches("texture_storage_2d_array<r32float, read_write>").count(), 1, "{w}");
}

#[test]
fn a_multisampled_storage_image_in_a_format_webgpu_lacks_is_a_buffer_of_its_sample_layers() {
    let r = analyze(&common::words("msaa_storage_buffered.comp"), "main", Stage::Compute).unwrap().resources;
    assert_eq!(r.iter().filter(|r| matches!(&r.kind, ResourceKind::BufferedStorageImage(f) if f.multisampled)).count(), 2, "{r:?}");
    let w = plain("msaa_storage_buffered.comp");
    assert!(w.contains("var<storage, read_write> img3: array<atomic<u32>>") && !w.contains("_u._w_"), "{w}");
    // (The sample count is in the low bits of the record's pitch word.)
    assert!(w.contains("& 255u"), "{w}");
}

#[test]
fn an_atomic_on_a_texel_of_a_multisampled_storage_image_picks_the_sample_layer() {
    let r = analyze(&common::words("msaa_storage_atomic.comp"), "main", Stage::Compute).unwrap().resources;
    assert!(matches!(&r[0].kind, ResourceKind::BufferedStorageImage(f) if f.multisampled), "{r:?}");
    let w = plain("msaa_storage_atomic.comp");
    assert!(w.contains("atomicAdd(&img3[") && !w.contains("_u._w_"), "{w}");
}

#[test]
fn the_ocp_microscaling_formats_are_their_bits_decoded_by_the_conversion() {
    let w = plain("ocp_microscaling.comp");
    // (A 4 or 6-bit float is cut out of a word: the field's width as the mask.)
    assert!(w.contains(">> u32(_wbx0)) & u32(15u)") && w.contains("& u32(63u)"), "{w}");
    // (The bytes are loaded as bytes, and every format is read by its own function.)
    for decode in ["spvMxE2M1(v", "spvMxE2M3(v", "spvMxE3M2(v", "spvMxE8M0(v", "spvMxInt8(v"] {
        assert!(w.contains(&format!("= {decode}")), "{decode}: {w}");
    }
    assert!(w.contains("0xffu") && !w.contains("f32(v3"), "{w}");
}

#[test]
fn the_bits_of_a_word_are_the_4_and_6_bit_microscaling_values_of_a_vector() {
    // (A byte as two 4-bit values: the first the low half.)
    let w = plain("mx_unpack_fp4_scalar.comp");
    assert!(w.contains("vec2<u32>(") && w.contains(">> 4u"), "{w}");
    // (Three bytes as four 6-bit values: the second takes two bits of the first byte and four of the next.)
    let w = plain("mx_unpack_fp6_vec4.comp");
    assert!(w.contains("vec4<u32>(") && w.contains("<< 2u") && w.contains("0x3u"), "{w}");
    // (A long vector is an array: the whole word becomes 8, and 3 words 16.)
    let w = plain("mx_unpack_fp4_long.comp");
    assert!(w.contains("array<u32, 8>("), "{w}");
    let w = plain("mx_unpack_fp6_long.comp");
    assert!(w.contains("array<u32, 16>("), "{w}");
    // (OpBitcastExtractEXT of a long vector acts on each component.)
    plain("mx_extract_fp4_long.comp");
}

#[test]
fn the_lanes_of_a_long_conversion_keep_its_saturation() {
    let w = plain("float8_saturate_long.comp");
    assert!(w.matches("spvE5M2s(").count() >= 8, "{w}");
    // (A NaN is the quiet NaN of its sign: its payload alone would be cut off by the format and leave an infinity.)
    assert!(w.contains("bitcast<f32>(s | 0x7fc00000u)"), "{w}");
}

#[test]
fn the_store_of_a_structure_without_members_writes_nothing() {
    let w = plain("empty_struct_function.comp");
    // (The buffer keeps the word at the place of the empty member: only the members around it are stored.)
    assert!(!w.contains("blk_42.m1 ="), "{w}");
    assert!(w.contains("blk_42.m0 = 1u;") && w.contains("blk_42.m2 = 1u;"), "{w}");
}

#[test]
fn a_projective_lookup_of_a_1d_texture_in_compute_divides_a_scalar() {
    let w = plain("texture_proj_1d_compute.comp");
    // (The coordinate is one component: WGSL has no vec1, and the quad derivatives of it are a scalar's.)
    assert!(!w.contains("vec1<"), "{w}");
    assert!(w.contains("_w_dsh[gl_LocalInvocationIndex] = vec4<f32>(_wt"), "{w}");
}

#[test]
fn a_mirror_clamp_with_a_texel_offset_folds_by_the_size_of_each_level() {
    let w = plain("texture_mirror_offset.frag");
    // (The hardware adds the offset in the texels of the level it reads: the fold takes the offset over that level's size.)
    assert!(w.contains("& 896) != 0 || ("), "{w}");
    assert!(w.matches("_w_mcte2(").count() >= 3, "{w}");
    assert!(w.contains(") / vec2<f32>(textureDimensions(") && w.contains("i32(_wt"), "{w}");
}

#[test]
fn a_narrow_constant_is_extended_from_its_own_width() {
    let w = plain("spec_uconvert_negative.comp");
    // (-4096 as 16 bits: the zero extension is 61440, the sign extension -4096; the 32-bit word of the constant holds the same bits.)
    assert!(w.contains("61440u"), "{w}");
    assert!(w.contains("-4096i"), "{w}");
}

#[test]
fn a_constant_converted_to_a_narrow_signed_integer_is_wrapped_by_the_mask_of_its_bits() {
    // (A constant `i32` shifted left into its sign, or a `u32` that loses bits, is an error of WebGPU's constant evaluation: the
    // wrap masks the low bits and flips and takes off the sign bit.)
    let w = plain("narrow_const_wrap.comp");
    assert!(w.contains("((((128i) & i32(0xffi)) ^ i32(0x80i)) - i32(0x80i))"), "{w}");
    assert!(!w.contains("<< u32(24u)"), "{w}");
}

#[test]
fn the_reflection_of_a_scalar_multiplies_the_normal_by_the_product_before_it_doubles_it() {
    // (`2 * N * N` overflows for an N of 2^63 although the reflection `I - 2 * (N * I) * N` is finite.)
    let w = plain("reflect_scalar.comp");
    assert!(w.contains("(v18 - 2.0f * (v19 * v18) * v19)"), "{w}");
}

#[test]
fn an_input_array_picked_at_run_time_is_extrapolated_element_by_element_and_the_indexed_one_kept() {
    // (The pixels of a quad pick different elements: the derivatives of the picked inputs are not those of one input.)
    let w = plain("interpolate_indexed.frag");
    for k in 0..3 {
        assert!(w.contains(&format!("let _wt{} = in_3[{k}];", 2 * k)), "{w}");
    }
    assert!(w.contains("let _wisel6 = min(u32(v23), 2u);"), "{w}");
    assert!(w.contains("_wisel6 == 1u), (_wt0 + dpdx(_wt0)"), "{w}");
}

#[test]
fn a_stage_made_with_view_index_from_device_index_reads_the_index_of_the_device() {
    let (w, stage) = (common::words("view_index.frag"), Stage::Fragment);
    let wgsl = |w: &[u32]| {
        let map = common::binding_map(&analyze(w, "main", stage).unwrap());
        generate(w, "main", stage, &HashMap::new(), &map).unwrap().wgsl
    };
    let own = wgsl(&w);
    assert!(own.contains("gl_ViewIndex = "), "{own}");
    // (Every command runs once, as the device 0 of its group.)
    let moved = vk_shader::view_index_as_device_index(&w).expect("the module reads the view index");
    let device = wgsl(&moved);
    assert!(!device.contains("gl_ViewIndex") && device.contains("var<private> gl_DeviceIndex: i32 = 0i;"), "{device}");
    assert!(vk_shader::view_index_as_device_index(&moved).is_none());
}

/// The store of the folded constant in the module of `quantize_f16.comp` with its specialization constant set to the float whose
/// bits are `bits`.
fn quantized_spec(bits: u32) -> String {
    let (w, stage) = (common::words("quantize_f16.comp"), Stage::Compute);
    let map = common::binding_map(&analyze(&w, "main", stage).unwrap());
    let spec = HashMap::from([(0, bits.to_le_bytes().to_vec())]);
    let wgsl = generate(&w, "main", stage, &spec, &map).unwrap().wgsl;
    wgsl.lines().find(|l| l.contains("blk_2.m1 =")).unwrap_or_else(|| panic!("{wgsl}")).trim().to_string()
}

#[test]
fn quantizing_a_specialization_constant_folds_to_the_half_float_nearest_to_it() {
    // (1 + 6144 / 2^23 is three quarters of the way to the next half float: it rounds up to 1 + 1 / 1024.)
    assert_eq!(quantized_spec(0x3f80_1800), "blk_2.m1 = 1.0009765625f;");
    // A value past the range of a half float is an infinity, an infinity and a NaN stay (WGSL has no literal of either).
    assert_eq!(quantized_spec(0x4780_0000), "blk_2.m1 = bitcast<f32>(spvFBits.x);", "65536");
    assert_eq!(quantized_spec(0xc780_0000), "blk_2.m1 = bitcast<f32>(spvFBits.y);", "-65536");
    assert_eq!(quantized_spec(0x7f80_0000), "blk_2.m1 = bitcast<f32>(spvFBits.x);", "an infinity");
    assert_eq!(quantized_spec(0x7fc1_0000), "blk_2.m1 = bitcast<f32>(spvFBits.z);", "a NaN");
    // A half denormal (2^-16, and the largest one) is flushed to zero, the smallest half normal (2^-14) is not.
    assert_eq!(quantized_spec(0x3780_0000), "blk_2.m1 = 0.0f;");
    assert_eq!(quantized_spec(0x387f_c000), "blk_2.m1 = 0.0f;");
    assert_eq!(quantized_spec(0x3880_0000), "blk_2.m1 = 0.00006103515625f;");
}

#[test]
fn quantizing_a_value_is_made_on_its_bits_not_by_the_builtin() {
    let w = plain("quantize_f16.comp");
    // (The builtin leaves a result beyond the range of a half float to the adapter: an infinity did not always stay one.)
    assert!(!w.contains("quantizeToF16"), "{w}");
    assert!(w.contains("fn spvF16f(x: f32) -> f32 {") && w.contains("spvF16f(") && w.contains("spvF16fv2("), "{w}");
}

#[test]
fn an_undefined_value_of_a_type_wgsl_cannot_hold_defines_nothing() {
    // (An image, a sampler, a sampled image, a pointer, an array without a size and a structure of one: no `let`, no `array<f32>()`.)
    let w = plain("undef_opaque.comp");
    assert!(w.contains("fn fn_1() {\n  blk_2.m0 = 1.0f;\n  return;\n}"), "{w}");
    assert!(!w.contains("array<"), "{w}");
}

#[test]
fn an_infinity_or_a_nan_constant_is_hidden_from_the_compiler_in_an_operation_with_a_value_of_the_run() {
    let w = plain("inf_operand.comp");
    // (The driver's compiler assumes there are none: `inf + x` was garbage out of one adapter's.)
    assert!(w.contains("(spvOpq(bitcast<f32>(spvFBits.x)) + "), "{w}");
    assert!(w.contains(" * spvOpq(bitcast<f32>(spvFBits.y)))"), "{w}");
    assert!(w.contains("(spvOpq(bitcast<f32>(spvFBits.z ^ 0x80000u)) + "), "{w}");
    // A finite constant is an operand as it was, and the zero the call mixes in is the state buffer's.
    assert!(w.contains("(2.0f + ") && w.matches("spvOpq(bitcast<f32>(spvFBits").count() == 3, "{w}");
    assert!(w.contains("fn spvOpq(x: f32) -> f32") && w.contains("fn _w_fsrc() -> u32 { return vk_state.fence_zero; }"), "{w}");
}

#[test]
fn a_constant_that_wgsl_would_refuse_when_it_creates_the_module_goes_through_the_opaque_call() {
    let w = plain("const_eval_hidden.comp");
    // The cosh of a constant is an infinity; the exponent past 128 of ldexp and the equal edges of smoothstep are undefined in
    // SPIR-V (the other operands are values of the run, and stay what they are).
    assert!(w.contains("let _wo0 = spvOpq(100.0f);") && w.contains(" = cosh(_wo0);"), "{w}");
    assert!(w.contains("let _wo1 = spvOpqI(10000i);") && w.contains("ldexp(v28, _wo1)"), "{w}");
    assert!(w.contains("let _wo2 = spvOpq(1.0f);") && w.contains("smoothstep(_wo2, _wo2, v28)"), "{w}");
    // The bits of -1 are those of a NaN, a shift by 32 and a field past the end of the word are undefined.
    assert!(w.contains("bitcast<f32>(spvOpqI((-1i)))"), "{w}");
    assert!(w.contains("(v30 << spvOpqU(32u))"), "{w}");
    assert!(w.contains("extractBits(v30, u32(spvOpqI((-1i))), u32(spvOpqI(1i)))"), "{w}");
    assert!(w.contains("fn spvOpqI(x: i32) -> i32") && w.contains("fn spvOpqU(x: u32) -> u32 { return x | _w_fsrc(); }"), "{w}");
}

#[test]
fn a_loop_nothing_leaves_gets_an_exit_that_is_never_taken() {
    let w = plain("loop_without_exit.comp");
    // (WGSL refuses a loop that does not exit.)
    assert!(w.contains("loop {\n      if (false) { break; }\n"), "{w}");
    // A loop with an exit is left as it was.
    assert!(!plain("nested_loops_constant_bounds.comp").contains("if (false)"));
}

#[test]
fn a_component_of_a_vector_variable_picked_by_a_value_of_the_run_is_stored_with_the_whole_vector() {
    let w = plain("vector_dynamic_store.comp");
    // (A store at the index into the vector was written to its first component when an array was stored at the same index.)
    assert!(w.contains("let _wk0 = min(u32(v23), 1u);"), "{w}");
    assert!(w.contains("v_21 = select(v_21, vec2<f32>(1.0f), vec2<bool>(_wk0 == 0u, _wk0 == 1u));"), "{w}");
    assert!(!w.contains("v_21[v23]"), "{w}");
}

#[test]
fn the_bound_of_every_eighth_loop_in_a_chain_of_nested_loops_goes_through_the_opaque_call() {
    let w = plain("nested_loops_constant_bounds.comp");
    // (Ten loops of one pass each: the eighth has the bound the compiler cannot see.)
    assert_eq!(w.matches("loop {").count(), 10, "{w}");
    assert_eq!(w.matches("< spvOpqI(1i))").count(), 1, "{w}");
    assert_eq!(w.matches("< 1i)").count(), 9, "{w}");
    assert!(w.contains("(v70 < spvOpqI(1i))"), "{w}");
}

#[test]
fn the_extended_multiplication_of_vectors_of_five_components_is_one_multiplication_for_each_component() {
    let w = plain("mul_extended_long.comp");
    // (The vectors are arrays: the helper takes the scalars, and the two halves are arrays again.)
    assert_eq!(w.matches("_w_imulext(_wmx").count(), 5, "{w}");
    assert_eq!(w.matches("_w_umulext(_wmx").count(), 5, "{w}");
    assert_eq!(w.matches("= S_44(_wmx").count(), 5, "{w}");
    assert!(w.contains("blk_2.m2 = ") && w.contains("blk_2.m7 = "), "{w}");
}

#[test]
fn an_operation_on_specialized_16_bit_integers_reads_and_wraps_to_their_width() {
    let (w, stage) = (common::words("spec_narrow_ops.comp"), Stage::Compute);
    let map = common::binding_map(&analyze(&w, "main", stage).unwrap());
    // (-4 and 2 as the two bytes each that a specialization gives a 16-bit constant.)
    let spec = HashMap::from([(0, (-4i16).to_le_bytes().to_vec()), (1, 2i16.to_le_bytes().to_vec())]);
    let wgsl = generate(&w, "main", stage, &spec, &map).unwrap().wgsl;
    let stores: Vec<&str> = wgsl.lines().filter(|l| l.trim_start().starts_with("blk_2.m")).map(str::trim).collect();
    // -4 >> 2 arithmetically is -1, logically 0x3fff; -4 / 2 is -2 signed, 0xfffc / 2 = 32766 unsigned; 16383 + 32766 wraps to -16387.
    assert_eq!(stores, ["blk_2.m0 = (-1i);", "blk_2.m1 = 16383i;", "blk_2.m2 = (-2i);", "blk_2.m3 = 32766i;", "blk_2.m4 = (-16387i);"], "{wgsl}");
}

#[test]
fn a_barrier_behind_conditions_that_differ_follows_the_selection_and_leaves_them_as_they_are() {
    let w = plain("barrier_diverged.comp");
    // The conditions are the shader's own (`a1[i] == 0`, `a2[i] == 0`: not the same for every invocation, and none reaches the
    // barrier in the workgroup where they differ), the invocation that reaches the barrier sets a flag and leaves the arm, ...
    assert!(w.contains("let v40 = (v38 == 0u);\n  if (v40) {") && w.contains("let v49 = (v48 == 0u);\n    if (v49) {"), "{w}");
    assert_eq!(w.matches("_wpark0 = true;").count(), 1, "{w}");
    // ... and after the selections the flag, through the one load that is uniform, tells whether the workgroup goes on to the barrier
    // and to the rest of the arm (the load of the shared array reversed).
    let uniform = w.find("\n  _w_uc = select(0u, 1u, _wpark0);\n  if (workgroupUniformLoad(&_w_uc) != 0u) {\n").expect("the flag is loaded");
    let (barrier, rest) = (w.find("\n    workgroupBarrier();").expect("the barrier"), w.find("s_57[v69]").expect("the rest of the arm"));
    assert!(w.find("_wpark0 = true;").unwrap() < uniform && uniform < barrier && barrier < rest, "{w}");
    assert_eq!(w.matches("workgroupBarrier();").count(), 1, "{w}");
    // (One load for the flag; main's workgroup id comes through one more, made where main begins: see
    // `WORKGROUP_UNIFORM_INPUTS` of the frontend.)
    assert_eq!(w.matches("workgroupUniformLoad(&_w_uc)").count(), 1, "{w}");
    assert_eq!(w.matches("workgroupUniformLoad(").count(), 2, "{w}");
    assert!(w.contains("var _wwgu_gl_WorkGroupID: vec3<u32> = workgroupUniformLoad(&_wwgu_w_gl_WorkGroupID);"), "{w}");
    // (The flag is down again when the selection is made once more, in a loop.)
    assert!(w[rest..].contains("\n  _wpark0 = false;\n"), "{w}");
}

#[test]
fn a_barrier_behind_a_condition_gets_the_condition_through_the_uniform_load() {
    let w = plain("barrier_branches.comp");
    // The selection, the switch (its selector is signed: through its bits) and the one that calls a function with a barrier...
    assert_eq!(w.matches("workgroupUniformLoad(&_w_uc)").count(), 3, "{w}");
    assert!(w.contains("_w_uc = select(0u, 1u, ") && w.contains("var<workgroup> _w_uc: u32;"), "{w}");
    assert!(w.contains("_w_uc = bitcast<u32>(") && w.contains("switch (bitcast<i32>(workgroupUniformLoad(&_w_uc))) {"), "{w}");
    assert!(w.contains("if ((workgroupUniformLoad(&_w_uc) != 0u)) {"), "{w}");
    // ... and the selection without one keeps its own.
    assert!(w.contains("if (v37) {") && w.matches("workgroupBarrier();").count() == 3, "{w}");
}

#[test]
fn a_private_variable_holding_a_pointer_to_workgroup_memory_holds_its_encoding() {
    let w = plain("private_pointer_variable.comp");
    // (The encoding is the slot of the workgroup array, the second of the module's buffers, in the top bits and the byte offset.)
    assert!(w.contains("var<private> v_4: u32 = 1073741824u;"), "{w}");
    assert!(w.contains("let v18 = bitcast<f32>(vpd_ld((v17 >> 2u)));"), "{w}");
}

#[test]
fn debug_information_after_the_terminator_of_a_function_is_no_instruction_of_the_module() {
    let w = plain("nonsemantic_after_return.comp");
    assert!(w.contains("let v22 = fn_16();\n  blk_3.m0 = 1.0f;"), "{w}");
}

#[test]
fn an_operation_that_allows_no_contraction_is_not_a_part_of_a_fused_multiply_add() {
    let w = plain("no_contraction.comp");
    // The decorated product is a value the compiler cannot look into, ...
    assert!(w.contains("let v4 = spvOpq(v20 * v22);\n  let v23 = (v4 + (-1.0f));"), "{w}");
    // ... a decorated sum takes the product as one, ...
    assert!(w.contains("let v5 = (spvOpq(v25) + (-1.0f));"), "{w}");
    // ... and the pair of neither is as it was.
    assert!(w.contains("let v27 = (v20 * v22);\n  let v28 = (v27 + (-1.0f));"), "{w}");
}

#[test]
fn an_array_stride_on_a_pointer_into_workgroup_memory_is_ignored() {
    let w = plain("workgroup_bad_stride.comp");
    // (The stride of 8 bytes of the decoration, against the 4 of an `u32`: the pointer to the next element is 4 bytes on.)
    assert!(w.contains("fn fn_29(a30: u32) -> u32 {\n  let v33 = vpd_ld(((a30 + 4u) >> 2u));"), "{w}");
}

#[test]
fn a_saturating_dot_product_with_a_narrow_result_saturates_at_the_width_of_the_result() {
    let w = plain("dot_acc_sat_narrow.comp");
    assert!(w.contains("clamp(select(select(_wd4, 2147483647i, (_wd2 > 0i) & (_wd4 < _wd3)), (-2147483647i - 1i), (_wd2 < 0i) & (_wd4 > _wd3)), -128i, 127i)"), "{w}");
    assert!(w.contains("(_wd9 > _wd8)), -32768i, 32767i)"), "{w}");
    assert!(w.contains("min(select(_wd14, 4294967295u, _wd14 < _wd12), 255u)"), "{w}");
}

#[test]
fn an_extended_multiplication_of_narrow_and_64_bit_integers_is_made_at_their_width() {
    let w = plain("mul_extended_narrow.comp");
    // The 8-bit halves of the product of two signed ones, and the 16-bit halves of the one of two unsigned ones.
    assert!(w.contains("S_14(((((_wmx0) & i32(0xffi)) ^ i32(0x80i)) - i32(0x80i)), (((((_wmx0 >> 8u)) & i32(0xffi)) ^ i32(0x80i)) - i32(0x80i)))"), "{w}");
    assert!(w.contains("S_15(((_wmx1) & u32(0xffffu)), (((_wmx1 >> 16u)) & u32(0xffffu)))"), "{w}");
    // The 64-bit ones: the high half of the signed product is the unsigned one less each operand that is negative.
    assert!(w.contains("let _wmx4 = _u64_mul128(_wmx2, _wmx3);\n  let v55 = S_16(_wmx4.xy, _wmx4.zw);"), "{w}");
    assert!(w.contains("S_17(_wmx7.xy, _u64_sub(_u64_sub(_wmx7.zw, select(vec2<u32>(0u, 0u), _wmx6, ((_wmx5.y & 0x80000000u) != 0u))), select(vec2<u32>(0u, 0u), _wmx5, ((_wmx6.y & 0x80000000u) != 0u))))"), "{w}");
}

#[test]
fn the_trinary_minimum_and_maximum_of_doubles_are_those_of_the_double_emulation() {
    let w = plain("amd_trinary_f64.comp");
    assert!(w.contains("let _wt0 = _d_min(v19, v21);\n  let _wt1 = _d_min(_wt0, v23);"), "{w}");
    assert!(w.contains("let _wt2 = _d_max(v19, v21);\n  let _wt3 = _d_max(_wt2, v23);"), "{w}");
    assert!(w.contains("let _wt6 = _d_min(_wt5, v23);\n  let _wt7 = _d_max(_wt4, _wt6);"), "{w}");
}

#[test]
fn a_structure_without_members_is_a_word_nothing_reads() {
    let w = plain("empty_struct_copy.comp");
    // (The copy of the block is made of the value structure of each member, the empty ones included.)
    assert!(w.contains("struct S_19 {\n  spvEmpty: u32,\n}"), "{w}");
}

#[test]
fn a_float_converted_past_the_range_of_an_integer_is_its_largest_value() {
    let w = plain("float_to_int_range.comp");
    // (WGSL clamps to the largest single below 2^31 and 2^32.)
    assert!(w.contains("select(vec4<i32>(") && w.contains("vec4<i32>(2147483647i)") && w.contains(">= vec4<f32>(2147483648.0)"), "{w}");
    assert!(w.contains("select(vec4<u32>(") && w.contains("vec4<u32>(4294967295u)") && w.contains(">= vec4<f32>(4294967296.0)"), "{w}");
    assert!(w.contains("u32(4294967295u)") && w.contains(">= f32(4294967296.0)") && w.contains(">= f32(2147483648.0)"), "{w}");
}

#[test]
fn a_buffer_of_an_untyped_variable_is_found_as_a_heap_variable() {
    let vars = vk_shader::heap_variables(&common::words("heap_msaa_read.comp"));
    assert_eq!(vars.len(), 1, "{vars:?}");
    assert_eq!((vars[0].set, vars[0].binding), (0, 0));
    assert_eq!(vars[0].class, vk_shader::RESOURCE_READ_WRITE_STORAGE_BUFFER);
}

#[test]
fn coverage_to_color_replaces_the_output_the_state_names_with_the_mask_of_the_covered_samples() {
    // The mask starts as the sample of the draw (the pixel's other samples are added by the offsets of a triangle, as for
    // `gl_SampleMaskIn`), and the output at the location in the fragment flags takes it in its first component.
    let w = module("shading_rate.frag", |m| m.coverage_to_color = true);
    assert!(w.contains("var vk_covm = 1u << (((vk_state.frag >> 16u) & 255u) & 31u);"), "{w}");
    assert!(w.contains("if ((vk_state.frag & 8u) != 0u) {") && w.contains("let vk_cl = (vk_state.frag >> 4u) & 15u;"), "{w}");
    assert!(w.contains("if (vk_cl == 0u) { vk_out.vk_o0 = vec4<u32>(vk_cvm, 0u, 0u, 0u); }"), "{w}");
    // (A shader that does not read the mask has no mask input.)
    assert!(!w.contains("gl_SampleMaskIn"), "{w}");
    // The shader's own mask and alpha-to-coverage take samples out of it.
    let w = module("samplemask.frag", |m| (m.coverage_to_color, m.alpha_to_coverage) = (true, true));
    assert!(w.contains("var vk_ak = 0xffffffffu;") && w.contains("vk_ak = select((1u << k) - 1u, 0xffffffffu, k >= 32u);"), "{w}");
    assert!(w.contains("var vk_cvm = vk_covm & vk_ak;") && w.contains("vk_cvm = vk_cvm & bitcast<u32>(gl_SampleMask[0]);"), "{w}");
    assert!(w.contains("if (vk_cl == 0u) { vk_out.vk_o0 = vec4<f32>(f32(vk_cvm), 0.0f, 0.0f, 0.0f); }"), "{w}");
    // A pipeline that cannot turn it on has none of it.
    assert!(!plain("compare.frag").contains("vk_covm"));
}

#[test]
fn cooperative_vectors_are_loops_over_their_components_and_the_matrix_is_read_from_the_buffer_bytes() {
    let w = plain("coopvec.comp");
    // The 8 half components are an array of floats, the 4 of the result a vec4 (the long vectors' representation).
    assert!(w.contains("array<f32, 8>") && w.contains("vec4<f32>"), "{w}");
    // The load reads the halves at the byte offset, in the word they lie in.
    assert!(w.contains("spvF16Dec(((inputA_") && w.contains("_wco0 + _wci2 * 2u"), "{w}");
    // The matrix and the bias are half floats read from the bytes of their buffers; a stride of 0 is the packed rows.
    assert!(w.contains("select(_wcms4, 16u, _wcms4 == 0u)") && w.contains("spvF16Dec(((inputB_") && w.contains("spvF16Dec(((inputC_"), "{w}");
    // The sum is accumulated in single precision and rounded to a half.
    assert!(w.contains("var _wacc") && w.contains("_wcv9[_wcr10] = spvF16(_wacc11);"), "{w}");
    // The Workgroup array of halves is a word array like any other narrow one, the store replaces its half of the word.
    assert!(w.contains("sharedA_72_and(") && w.contains("sharedA_72_or("), "{w}");
    // The reduction and the outer product add to halves with a compare-exchange loop on the word.
    assert!(w.matches("atomicCompareExchangeWeak(&").count() == 2 && w.contains("&outputO_87[") && w.contains("&inputC_51["), "{w}");
}

#[test]
fn cooperative_vectors_of_integers_saturate_to_the_interpretation_and_add_in_32_bits() {
    let w = plain("coopvec_int.comp");
    // Eight-bit components are read sign-extended from their byte.
    assert!(w.contains("& 0xffu) << 24u) >> 24u)"), "{w}");
    // The input is clamped to the 8-bit range and the products are summed in 32-bit integers on top of the bias word.
    assert!(w.contains("clamp(") && w.contains("-128i, 127i)") && w.contains(": i32 = bitcast<i32>(inputC_"), "{w}");
    // The packed input takes four lanes from each 32-bit component.
    assert!(w.contains(">> 2u] >> ((_wck") && w.contains("& 3u) << 3u)) & 0xffu)"), "{w}");
    // A column major, transposed matrix is walked by column; the Workgroup array of words is read as it is, a device address through the arena.
    assert!(w.contains("_wcr28 * select(_wcms23, 16u, _wcms23 == 0u)") && w.contains("packedIn_73[(") && w.contains("bda_ld("), "{w}");
    // The 8-bit float matrix is decoded through the E4M3 helper; the optimal layout pads the 16 byte rows to 16 bytes.
    assert!(w.contains("spvE4M3Dec(") && w.contains("_wcr42 * 16u"), "{w}");
    // The reduction of integers is an atomic add on the word.
    assert!(w.contains("_ = atomicAdd(&outputO_62["), "{w}");
}

#[test]
fn nv_cooperative_matrices_are_the_same_arrays_with_the_layout_and_signedness_of_the_nv_operands() {
    let w = plain("coopmat_nv.comp");
    // The 16x16 half matrix, the 16x8 ones and the 16x16 integer ones are arrays of their components.
    assert!(w.contains("array<f32, 256>") && w.contains("array<f32, 128>") && w.contains("array<i32, 256>"), "{w}");
    // The stride is the operand next to the pointer; the boolean that follows picks the column major walk.
    assert!(w.contains("_wcr") && w.contains("_wcc") && w.contains("* _wcs"), "{w}");
    // The product of the 8-bit matrices is summed in signed 32-bit integers (the matrices are signed by their component type).
    assert!(w.contains(": f32 = _wcc") && w.contains(": i32 = 0i;"), "{w}");
    // OpCooperativeMatrixLengthNV is the number of components every invocation holds (16 x 8).
    assert!(w.contains("128u"), "{w}");
}

#[test]
fn a_double_converted_to_half_toward_zero_goes_through_a_single_that_does_not_overflow() {
    // The single comes from the double rounded to odd; a double past the largest half (65504) is still a finite single there, so the
    // truncation that follows gives the largest half (an infinity would stay an infinity). Past the largest single, the largest single.
    let w = plain("double_to_half_rtz.comp");
    assert!(w.contains("spvF16z(_w_dhodd("), "{w}");
    assert!(w.contains("if (e >= 128) { return bitcast<f32>(s | 0x7f7fffffu); }"), "{w}");
    assert!(!w.contains("if (e >= 16) {"), "{w}");
}

#[test]
fn push_constant_banks_are_members_of_the_state_buffer_after_its_records() {
    let words = common::words("push_constant_banks.comp");
    let info = analyze(&words, "main", Stage::Compute).unwrap();
    assert_eq!(info.push_banks, 3);
    assert_eq!(info.push_constant_bytes, 20);
    let w = plain("push_constant_banks.comp");
    // Bank 0 is where the push constants always were; the others follow the state records (the gap stands for them), the bank no
    // shader block names is a plain array of words, and a block that starts at a byte of its bank reads the words from there.
    assert!(w.contains("pc: PushConstantBank0"), "{w}");
    assert!(w.contains("_records: array<vec4<u32>, 3>, pcb1: array<u32, 64>, pcb2: array<u32, 64>, "), "{w}");
    assert!(w.contains("@size(256) pcb3: PushConstantBank3"), "{w}");
    assert!(w.contains("vk_state.pcb1[i + 4u]"), "{w}");
    assert!(w.contains("vk_state.pcb3.pad") || w.contains("vk_state.pcb3.data"), "{w}");
    assert!(w.contains("vk_state.pc.data"), "{w}");
}

#[test]
fn an_image_write_of_a_long_vector_takes_its_first_four_components() {
    // (`OpTypeVector %uint 5` is an array once the long vectors are lowered; the CTS writes one to an `R32_UINT` and an `R64_UINT` image.)
    let w = common::wgsl("image_write_vec5.comp");
    assert!(w.contains("textureStore(img4, _wt0, vec4<u32>(vec4<u32>((v58)[0], (v58)[1], (v58)[2], (v58)[3])))") || w.contains("vec4<u32>((v58)[0], (v58)[1], (v58)[2], (v58)[3])"), "{w}");
    assert!(!w.contains("vec4<u32>(v58"), "{w}");
    let w = common::wgsl("image_write_vec5_u64.comp");
    assert!(w.contains("vec4<u32>((v68)[0], 0u, 0u)"), "{w}");
}

#[test]
fn a_64_bit_integer_image_without_a_format_is_written_as_two_words() {
    // (The CTS robustness2 `no_fmt_qual` r64i cases: the format is the bound view's, two 32-bit words a texel.)
    let w = common::wgsl("image_write_u64_noformat.comp");
    assert!(w.contains("vec4<u32>((v68)[0], 0u, 0u)"), "{w}");
    // (The helpers that code the texel for each format take texels of the component type: unsigned for an unsigned image.)
    assert!(w.lines().any(|l| l.starts_with("fn _wis_img") && l.contains("(p: vec3<u32>, c: vec4<u32>)")), "{w}");
    assert!(!w.contains("c: vec4<f32>"), "{w}");
}

#[test]
fn a_64_bit_integer_image_without_a_format_reads_the_alpha_of_its_texel() {
    // (A null descriptor has no format: the CTS robustness2 `no_fmt_qual` cases read zero in all four channels. An image with a
    // format reads one past the two words of the texel; here the format is the bound view's, and its codec gives the alpha.)
    let w = common::wgsl("image_read_u64_noformat.comp");
    assert!(w.contains("_wil_img") && w.contains("_wiz_img"), "{w}");
    assert!(w.contains("let _wwide"), "{w}");
    assert!(w.contains(").w, 0u)"), "{w}");
    assert!(!w.contains("vec2<u32>(1u, 0u))"), "{w}");
}

#[test]
fn a_helper_invocation_leaves_the_loop_that_emulates_an_atomic_float_add() {
    // (A helper invocation does not perform the exchange of the loop, which then never ends: on the GPU it hangs the device.)
    let w = common::wgsl("atomic_float_add_helper.frag");
    let at = w.find("loop {").unwrap_or_else(|| panic!("{w}"));
    let first = w[at..].lines().nth(1).unwrap_or_default();
    assert!(first.contains("gl_HelperInvocation") && first.contains("break;"), "{first}\n{w}");
}

#[test]
fn a_demoted_invocation_reads_the_helper_built_in_as_true() {
    // (SPIR-V 1.6's volatile load of the built-in: the invocation is a helper one from the demote on.)
    let w = common::wgsl("helper_after_demote.frag");
    assert!(w.contains("(gl_HelperInvocation || _w_demoted)"), "{w}");
    // (Without a demote the built-in is what the fragment entry set.)
    let w = common::wgsl("atomic_float_add_helper.frag");
    assert!(!w.contains("_w_demoted"), "{w}");
}

#[test]
fn an_atomic_maximum_is_ordered_by_its_opcode_not_by_the_type_of_the_memory() {
    let w = common::wgsl("atomic_minmax_order.comp");
    // (WGSL orders an atomic<i32> as signed and an atomic<u32> as unsigned: the other order is a compare-exchange loop.)
    assert!(!w.contains("atomicMax(") && !w.contains("atomicMin("), "{w}");
    assert!(w.contains("max(bitcast<u32>("), "{w}");
    assert!(w.contains("min(bitcast<i32>("), "{w}");
    assert!(w.matches("atomicCompareExchangeWeak(").count() == 2, "{w}");
}

#[test]
fn a_tensor_is_a_storage_block_next_to_a_record_of_its_sizes_and_strides() {
    let words = common::words("tensor.comp");
    let info = analyze(&words, "main", Stage::Compute).unwrap();
    assert!(matches!(info.resources[0].kind, ResourceKind::Tensor { writable: true }), "{:?}", info.resources);
    let w = plain("tensor.comp");
    assert!(w.contains("var<storage, read_write> tens_12: array<atomic<u32>>;"), "{w}");
    // The sizes are the first six words of the record and the byte strides the six after them.
    assert!(w.contains("fn tens_12_tdim(i: u32) -> u32"), "{w}");
    assert!(w.contains("case 5u: { return bitcast<u32>(vk_state.smp[0u].p.y); }"), "{w}");
    assert!(w.contains("fn tens_12_tstr(i: u32) -> u32"), "{w}");
    assert!(w.contains("case 5u: { return bitcast<u32>(vk_state.smp[0u].l.w); }"), "{w}");
    assert!(w.contains("smp: array<_WSmpState, 1>"), "{w}");
    // A coordinate past the size reads zero and is not written; the byte offset is the sum of the coordinates by the strides.
    assert!(w.contains("_wtc6[2] < tens_12_tdim(2u)"), "{w}");
    assert!(w.contains("_wtc6[0] * tens_12_tstr(0u) + _wtc6[1] * tens_12_tstr(1u) + _wtc6[2] * tens_12_tstr(2u)"), "{w}");
    assert!(w.contains("tens_12_st("), "{w}");
}

#[test]
fn tensors_of_every_element_type_are_read_and_written_in_bounds_with_an_out_of_bounds_value() {
    let words = common::words("tensor_ops.comp");
    let info = analyze(&words, "main", Stage::Compute).unwrap();
    let writable: Vec<_> = info.resources.iter().filter_map(|r| match r.kind {
        ResourceKind::Tensor { writable } => Some((r.binding, r.count, writable)),
        _ => None,
    }).collect();
    // (Only the tensors the shader writes are writable; the array of three is written through its second element.)
    assert_eq!(writable, vec![(0, 1, false), (1, 1, true), (2, 1, true), (3, 1, false), (4, 3, true)]);
    let w = plain("tensor_ops.comp");
    // The tensor the shader does not write is read-only storage and an out of bounds read gives the value of the operand.
    assert!(w.contains("var<storage, read> t8_11: array<u32>;"), "{w}");
    assert!(w.contains("var _wtr1 = 7u;"), "{w}");
    // A bool is a byte; a half is two (its word is replaced under a mask).
    assert!(w.contains("tb_23_and(") && w.contains("select(0u, 1u, _wtv9) <<"), "{w}");
    assert!(w.contains("tf_46_and(") && w.contains("spvF16Dec("), "{w}");
    // A 64-bit integer is two words.
    assert!(w.contains("vec2<u32>(t64_60_ld("), "{w}");
    // The elements of a run along the last dimension are each in bounds or not, and an array of tensors indexed at run time is a switch.
    assert!(w.contains("tarr_70_0_tdim(1u) > 3u"), "{w}");
    assert!(w.contains("switch (i32(v79))"), "{w}");
    assert!(w.contains("smp: array<_WSmpState, 7>"), "{w}");
}

#[test]
fn the_tensors_of_a_pipeline_that_pools_them_are_words_of_one_buffer_from_the_base_the_second_record_gives() {
    // Sixteen tensors, four of them written, in one stage.
    let words = common::tensors_module(16, 4);
    let info = analyze(&words, "main", Stage::Compute).unwrap();
    let writable: Vec<bool> = info.resources.iter().filter_map(|r| match r.kind {
        ResourceKind::Tensor { writable } => Some(writable),
        _ => None,
    }).collect();
    assert_eq!(writable.len(), 16);
    assert_eq!(writable.iter().filter(|w| **w).count(), 4);
    let map = common::pooled_tensor_binding_map(&info);
    assert_eq!(map.state_records, 32);
    let w = generate(&words, "main", Stage::Compute, &HashMap::new(), &map).unwrap().wgsl;
    // One buffer for all of them (read-write: the pool is read-only unless a tensor is written), at the slot of the first.
    assert_eq!(w.matches("var<storage, read_write> vk_tp: array<atomic<u32>>;").count(), 1, "{w}");
    assert!(w.contains("@group(0) @binding(0) var<storage, read_write> vk_tp"), "{w}");
    assert_eq!(w.matches("<storage").count(), 3, "the pool, the data and the state: {w}");
    // The words of a tensor are the words of the pool from the base of the record after its shape's; the shape is in the record before.
    for t in 0..16 {
        let var = w.lines().find_map(|l| l.strip_prefix(&format!("fn t{t}_")).and_then(|r| r.split_once("_tb()")).map(|(id, _)| format!("t{t}_{id}"))).unwrap_or_else(|| panic!("t{t}: {w}"));
        assert!(w.contains(&format!("fn {var}_tb() -> u32 {{ return bitcast<u32>(vk_state.smp[{}u].border.x); }}", 2 * t + 1)), "{var}: {w}");
        assert!(w.contains(&format!("fn {var}_ld(i: u32) -> u32 {{ return atomicLoad(&vk_tp[{var}_tb() + i]); }}")), "{var}: {w}");
        assert!(w.contains(&format!("vk_state.smp[{}u].p.y", 2 * t)), "the shape of {var}: {w}");
    }
    assert!(w.contains("smp: array<_WSmpState, 32>"), "{w}");
    // A pool nothing writes is read-only.
    let words = common::tensors_module(6, 0);
    let info = analyze(&words, "main", Stage::Compute).unwrap();
    let w = generate(&words, "main", Stage::Compute, &HashMap::new(), &common::pooled_tensor_binding_map(&info)).unwrap().wgsl;
    assert_eq!(w.matches("var<storage, read> vk_tp: array<u32>;").count(), 1, "{w}");
    assert!(!w.contains("atomicLoad(&vk_tp"), "{w}");
    // Without the pool each tensor has a buffer of its own.
    let mut map = common::binding_map(&info);
    map.robust.pooled_tensors = false;
    let w = generate(&words, "main", Stage::Compute, &HashMap::new(), &map).unwrap().wgsl;
    assert!(!w.contains("vk_tp"), "{w}");
}

#[test]
fn qcom_box_filter_loops_over_the_texels_the_box_covers_and_reads_the_sampler_record() {
    let words = common::words("qcom_box.frag");
    let info = analyze(&words, "main", Stage::Fragment).unwrap();
    // The image and the sampler are two descriptors; the pair has a record (the address modes, the reduction, the swizzle).
    assert!(info.resources.iter().any(|r| matches!(r.kind, ResourceKind::SampledImage(_))), "{:?}", info.resources);
    let w = plain("qcom_box.frag");
    assert!(w.contains("fn _w_qc_idx(i: i32, n: i32, m: i32) -> i32"), "{w}");
    assert!(w.contains("fn _w_qc_fin(v: vec4<f32>, st: _WSmpState, one: bool) -> vec4<f32>"), "{w}");
    assert!(w.contains("vk_state.smp[0u]"), "{w}");
    assert!(!w.contains("@smp:"), "markers are resolved: {w}");
    // The box starts half its size before the coordinate, its edges are weighted by the 8-bit fractions, and the sum is of the area.
    assert!(w.contains("floor(fract(_wqb0o) * 256.0f) / 256.0f"), "{w}");
    assert!(w.contains("/ (_wqb0b.x * _wqb0b.y)"), "{w}");
    assert!(w.contains("textureLoad(tex_t, vec2<i32>(_wqb0jx, _wqb0jy), 0i)"), "{w}");
    // The reduction mode is the record's flag; a texture without alpha has one.
    assert!(w.contains("(_wqb0s.p.y >> 20) & 3"), "{w}");
    assert!(w.contains("262144"), "{w}");
}

#[test]
fn qcom_weight_sampling_reads_the_kernel_of_the_phase_from_the_weight_image() {
    // A kernel of a 2D array: a layer for each phase.
    let w = plain("qcom_weighted.frag");
    assert!(w.contains("vk_state.smp[0u]") && w.contains("vk_state.smp[1u]"), "the image's and the weight image's records: {w}");
    // The filter (its center, size and phases) is the weight view's, in the record word at byte 40 (the fifth of the sampler records' floats `l.z`).
    assert!(w.contains("bitcast<u32>(_wqw0ws.l.z)"), "{w}");
    assert!(w.contains("textureLoad(kernelTexture_t, vec2<i32>(_wqw0x, _wqw0y), _wqw0ph.y * _wqw0pc + _wqw0ph.x, 0i).x"), "{w}");
    assert!(w.contains("@group(0) @binding(1) var kernelTexture_t: texture_2d_array<f32>;"), "{w}");
    // A separable kernel: a 1D array of two layers (horizontal, vertical) with the weights of four taps next to each other for each phase.
    let w = plain("qcom_weighted_separable.frag");
    assert!(w.contains("_wqw0pc * 4 * (_wqw0x / 4) + _wqw0ph.x * 4 + (_wqw0x % 4)"), "{w}");
    assert!(w.contains("textureLoad(kernelTexture_t, vec2<i32>(_wqw0kx, 0i), 0i, 0i).x * textureLoad(kernelTexture_t, vec2<i32>(_wqw0ky, 0i), 1i, 0i).x"), "{w}");
}

#[test]
fn qcom_block_matching_takes_the_swizzle_of_the_target_and_squares_for_ssd_only() {
    let w = plain("qcom_match.frag");
    // The target and the reference are two textures; the state is the target's pair.
    assert!(w.contains("var target_t: texture_2d<f32>;") && w.contains("var reference_t: texture_2d<f32>;"), "{w}");
    assert!(w.contains("let _wqm0e = abs(textureLoad(reference_t, _wqm0rc + vec2<i32>(_wqm0x, _wqm0y), 0i) - _wqm0t);"), "{w}");
    // SAD sums the differences, SSD their squares (and squares the least or greatest one).
    assert!(w.contains("_wqm0sum = _wqm0sum + _wqm0e;"), "{w}");
    assert!(w.contains("_wqm1sum = _wqm1sum + _wqm1e * _wqm1e;"), "{w}");
    assert!(w.contains("_wqm1v = _wqm1mn * _wqm1mn;") && w.contains("_wqm0v = _wqm0mn;"), "{w}");
    assert!(w.contains("_w_qc_fin(_wqm0v, _wqm0ts, true)"), "{w}");
}

#[test]
fn qcom_block_match_window_and_gather_search_the_window_of_the_sampler_and_four_positions() {
    let w = plain("qcom_match2.frag");
    // The window is the sampler's, in the record word; the first least (or greatest) metric wins and its position is the result.
    assert!(w.contains("bitcast<u32>(_wqm0ts.l.z)"), "{w}");
    assert!(w.contains("if (select((_wqm0m < _wqm0best), (_wqm0m > _wqm0best), _wqm0big))"), "{w}");
    assert!(w.contains("vec4<f32>(_wqm0best, f32(_wqm0at.x), f32(_wqm0at.y), 0.0f)"), "{w}");
    // Gather: the metric at four positions in a row, the first component of each.
    assert!(w.contains("for (var _wqm1k = 0; _wqm1k < 4; _wqm1k++)"), "{w}");
    assert!(w.contains("_wqm1out[_wqm1k] = _wqm1v.x;"), "{w}");
}

#[test]
fn a_raw_access_chain_addresses_the_block_by_bytes_and_checks_the_range_its_operand_names() {
    let w = module("raw_access_chain.comp", |m| robust(m, true, false));
    // Every block of the module is a raw block of words; the descriptor's range in bytes is the state record's p.z.
    assert!(w.contains("_bytes() -> u32 { return u32(vk_state.smp[") && w.contains("].p.z); }"), "{w}");
    // Per component: each 16-bit scalar of the vector (at its own bytes) is read as zero past the range.
    assert!(w.contains("select(i32(), ") && w.contains(" + 2u <= "), "{w}");
    // Per element: the store is made if the element (16 bytes from the element's start) ends in the range.
    assert!(w.contains(" + 1u) * 8u) <= "), "{w}");
    // The stride, the index and the offset make the byte offset.
    assert!(w.contains("16u * u32(") && w.contains(") + 4u)"), "{w}");
    // The access with no robustness operand is not checked (its words are those of the accessors).
    assert!(w.contains("vec2<u32>(blk_3_ld(2u), blk_3_ld(3u))"), "{w}");
}

#[test]
fn a_raw_access_chain_of_a_vector_of_64_bit_integers_selects_each_component_past_the_range() {
    let w = module("raw_access_chain_wide.comp", |m| robust(m, true, false));
    // (WGSL has no `select` of an array: the vector is built of components that are zero past the range.)
    assert!(!w.contains("select(array<"), "{w}");
    assert!(w.matches("select(vec2<u32>(), vec2<u32>(").count() >= 2, "{w}");
}

#[test]
fn a_raw_access_chain_of_a_module_that_is_not_robust_is_not_checked() {
    let w = plain("raw_access_chain.comp");
    assert!(!w.contains("_bytes()"), "{w}");
}

#[test]
fn the_atomics_on_two_half_floats_are_a_compare_exchange_loop_on_their_word() {
    let w = plain("atomic_f16_vector.comp");
    // The halves are decoded from the word, combined, rounded and put back; the loop ends when the exchange took.
    assert!(w.contains("spvF16x2Dec(") && w.contains("spvF16x2Enc("), "{w}");
    assert!(w.contains("atomicCompareExchangeWeak("), "{w}");
    // (Four halves are two words under the lock of the 64-bit atomics, the one the address of the words hashes to.)
    assert!(w.contains("spvF16x4Enc(spvF16x4Dec(") && w.contains("atomicCompareExchangeWeak(&_wl64[_wa"), "{w}");
    assert!(w.contains("fn spvF16x4Dec(b: vec2<u32>) -> vec4<f32>") && w.contains("fn spvF16Enc("), "{w}");
}

#[test]
fn the_atomics_on_the_halves_of_an_image_texel_work_on_the_words_of_the_buffer_that_holds_it() {
    // Four halves are two words, and the lock of the 64-bit atomics orders the whole texel.
    let w = plain("atomic_f16_vector_image.comp");
    assert!(w.contains("spvF16x4Enc(spvF16x4Dec(") && w.contains("atomicCompareExchangeWeak(&_wl64[0u], 0u, 1u)"), "{w}");
    // Two halves are the word of the texel.
    let w = plain("atomic_f16_vector_image2.comp");
    assert!(w.contains("spvF16x2Enc(") && w.contains("atomicCompareExchangeWeak(&"), "{w}");
    assert!(!w.contains("_wl64"), "{w}");
}

#[test]
fn a_lookup_whose_record_needs_no_emulation_is_the_hardware_s_in_the_variant_that_says_so() {
    let w = plain("lookups.frag");
    // Each float lookup of a texture with a record is in two branches: the hardware's, then the emulated one.
    let guard = w.find("if (vk_plain[").unwrap_or_else(|| panic!("{w}"));
    let (plain_branch, rest) = w[guard..].split_once("} else {").unwrap();
    assert!(plain_branch.contains("textureSample") && !plain_branch.contains("vk_state.smp[") && !plain_branch.contains("_w_tfix"), "{plain_branch}");
    assert!(rest[..rest.find("\n}").unwrap()].contains("vk_state.smp["), "the emulated branch reads the record: {rest}");
    // The module the pipeline is made with emulates every lookup; a variant names the records that need nothing.
    let records = w.split("const vk_plain = array<bool, ").nth(1).and_then(|r| r.split('>').next()).and_then(|n| n.parse::<u32>().ok()).unwrap();
    assert!(w.contains(&format!("const vk_plain = array<bool, {records}>({});", vec!["false"; records as usize].join(", "))), "{w}");
    let made = vk_shader::plain_variant(&w, 0b1).unwrap();
    assert!(made.contains(&format!("const vk_plain = array<bool, {records}>(true{});", ", false".repeat(records as usize - 1))), "{made}");
    // A fragment shader's implicit lookup is `textureSample` in the plain branch, not gradients made by hand.
    assert!(w.lines().any(|l| l.contains(" = textureSample(")), "{w}");
}

#[test]
fn a_texel_offset_moves_the_footprint_the_border_and_the_mirror_clamp_are_made_for() {
    let w = plain("lookups.frag");
    // The hardware takes the offset itself; the fold of a mirror clamp (the offset folded in, then handed back) and the
    // border blend (the footprint where the offset puts it, in texels of the level it blends at) are given the same offset.
    assert!(w.contains("fn _w_mcte2(c: vec2<f32>, o: vec2<f32>, f: i32) -> vec2<f32>"), "{w}");
    assert!(w.contains("r[i] = abs(r[i] + o[i]) - o[i];"), "{w}");
    assert!(w.contains(") / vec2<f32>(textureDimensions(arr_t, 0i))), vk_state.smp[2u].p.y);"), "{w}");
    assert!(w.contains(" + vec2<f32>(c") && w.contains(") / vec2<f32>(textureDimensions(arr_t, i32(_wt") && w.contains(".x))))"), "{w}");
    // A lookup without an offset folds by nothing.
    assert!(w.contains("vec3<f32>(0.0f), vk_state.smp[3u].p.y);"), "{w}");
}

#[test]
fn pointers_that_are_one_variable_go_to_a_copy_of_the_function_that_names_it_once() {
    // func(&a, &a): the copy has the one pointer, and the call with two variables is of the function itself.
    let wgsl = plain("alias_params.comp");
    let calls: Vec<&str> = wgsl.lines().filter(|l| l.contains("= fn_") && l.contains("(&v_")).collect();
    assert_eq!(calls.len(), 2, "{wgsl}");
    let (same, apart) = (calls[0], calls[1]);
    assert!(same.contains("_a0(&v_28);"), "{same}\n{wgsl}");
    assert!(apart.contains("fn_32(&v_28, &v_29);"), "{apart}\n{wgsl}");
    assert!(wgsl.contains("_a0(a7: ptr<function, f32>) -> f32 {"), "{wgsl}");
    // Both stores in the copy go through the one pointer.
    let copy = wgsl.split("_a0(a7").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(copy.contains("(*a7) = 5.0f;") && copy.contains("(*a7) = 2.0f;"), "{copy}");
}

#[test]
fn a_pointer_to_a_module_variable_the_function_names_is_not_a_parameter() {
    let wgsl = plain("alias_global.comp");
    let call = wgsl.lines().find(|l| l.contains("let v") && l.contains("_a0(")).unwrap_or_else(|| panic!("{wgsl}"));
    assert!(call.contains("_a0();"), "{call}\n{wgsl}");
    // The Function variable goes by pointer as it did.
    assert!(wgsl.lines().any(|l| l.contains("= fn_") && l.contains("(&v_")), "{wgsl}");
    let copy = wgsl.split("_a0()").nth(1).unwrap().split("\n}").next().unwrap();
    assert!(!copy.contains("a1"), "{copy}");
}

fn info_of(name: &str) -> vk_shader::ShaderInfo {
    analyze(&common::words(name), "main", common::stage_of(name)).unwrap()
}

#[test]
fn the_outputs_wider_than_the_fragment_inputs_are_found_by_location() {
    let (vs, fs) = (info_of("legal_mismatch.vert"), info_of("legal_mismatch.frag"));
    // The float takes a vec3 and the ivec2 an ivec4; the vec4 is as wide as its output.
    assert_eq!(vk_shader::wider_outputs(&fs, &vs), [(0, 3), (1, 4)]);
    // A fragment shader that declares more than the stage wrote is reading what nothing wrote: left as it is.
    let mut narrow = vs.clone();
    narrow.outputs[0].components = 1;
    narrow.outputs[1].components = 2;
    assert!(vk_shader::wider_outputs(&fs, &narrow).is_empty());
    // An output of another type is no match for the input.
    let mut other = vs.clone();
    other.outputs[0].scalar = vk_shader::SampleKind::Uint;
    assert_eq!(vk_shader::wider_outputs(&fs, &other), [(1, 4)]);
    // Outputs of several streams of a geometry shader that share a location and differ in width are not taken.
    let mut streams = vs.clone();
    let mut second = streams.outputs[0].clone();
    second.components = 4;
    streams.outputs.push(second);
    assert_eq!(vk_shader::wider_outputs(&fs, &streams), [(1, 4)]);
    // A per-patch output is not an input of the fragment shader.
    let mut patch = vs.clone();
    patch.outputs[1].patch = true;
    assert_eq!(vk_shader::wider_outputs(&fs, &patch), [(0, 3)]);
}

#[test]
fn a_fragment_input_with_fewer_components_than_its_output_is_declared_as_wide_and_takes_its_own() {
    let (vs, fs) = (info_of("legal_mismatch.vert"), info_of("legal_mismatch.frag"));
    let apart = plain("legal_mismatch.frag");
    assert!(apart.contains("@location(0) vk_i0: f32,") && apart.contains("@location(1) @interpolate(flat) vk_i1: vec2<i32>,"), "{apart}");
    let w = module("legal_mismatch.frag", |m| m.input_components = vk_shader::wider_outputs(&fs, &vs));
    assert!(w.contains("@location(0) vk_i0: vec3<f32>,"), "{w}");
    // (An integer input is flat either way.)
    assert!(w.contains("@location(1) @interpolate(flat) vk_i1: vec4<i32>,"), "{w}");
    assert!(w.contains("@location(2) vk_i2: vec4<f32>,"), "{w}");
    assert!(w.contains(" = vk_in.vk_i0.x;") && w.contains(" = vk_in.vk_i1.xy;") && w.contains(" = vk_in.vk_i2;"), "{w}");
}

#[test]
fn the_padded_input_of_a_location_group_is_declared_as_wide_as_the_output_it_takes() {
    let fs = info_of("component_block.frag");
    // (A block with a member that has a component is a set of location groups: each of its locations is a vec4.)
    assert_eq!(fs.inputs.iter().map(|i| (i.location, i.components)).collect::<Vec<_>>(), [(0, 4), (1, 4)]);
    let output = |location, components| vk_shader::IoVar { location, index: 0, scalar: vk_shader::SampleKind::Float, components, patch: false };
    let mut vs = fs.clone();
    vs.outputs = vec![output(0, 2), output(1, 4)];
    assert_eq!(vk_shader::wider_outputs(&fs, &vs), [(0, 2)]);
    let apart = plain("component_block.frag");
    assert!(apart.contains("@location(0) vk_i0: vec4<f32>,"), "{apart}");
    let w = module("component_block.frag", |m| m.input_components = vk_shader::wider_outputs(&fs, &vs));
    assert!(w.contains("@location(0) vk_i0: vec2<f32>,") && w.contains("@location(1) vk_i1: vec4<f32>,"), "{w}");
    assert!(w.contains(" = vec4<f32>(vk_in.vk_i0, 0.0, 1.0);") && w.contains(" = vk_in.vk_i1;"), "{w}");
}

#[test]
fn the_vertex_outputs_a_fragment_shader_reads_with_fewer_components_keep_theirs() {
    let (vs, fs) = (info_of("legal_mismatch.vert"), info_of("legal_mismatch.frag"));
    let w = module("legal_mismatch.vert", |m| m.output_interpolation = fs.input_interpolation.clone());
    assert!(w.contains("@location(0) vk_o0: vec3<f32>,") && w.contains("@location(1) @interpolate(flat) vk_o1: vec4<i32>,"), "{w}");
    // The vertex stage's outputs are what the fragment module's inputs are declared from.
    assert_eq!(vs.outputs.iter().map(|o| (o.location, o.components)).collect::<Vec<_>>(), [(0, 3), (1, 4), (2, 4)]);
}

#[test]
fn an_array_of_textures_past_the_threshold_binds_nothing_and_is_read_by_hand() {
    let w = module("array.frag", |m| {
        m.robust.pool_textures_from = 2;
        let table = |binding, kind| vk_shader::BindlessTable { set: 0, binding, kind };
        m.bindless = Some(vk_shader::BindlessMap { group: 0, tables: vec![table(0, 'T'), table(0, 'S'), table(1, 'T'), table(2, 'S')] });
    });
    // The elements are found through the table of the draw: no texture or sampler of them is bound.
    assert!(!w.contains("texs_0_t") && !w.contains("texs_2_t") && !w.contains("imgs_1_t"), "{w}");
    assert!(w.contains("const _BLK_0_0_T"), "{w}");
    // Below the threshold the arrays are what they were.
    let w = module("array.frag", |m| m.robust.pool_textures_from = 4);
    assert!(w.contains("var texs_0_t: texture_2d<f32>;") && w.contains("var texs_2_t: texture_2d<f32>;") && !w.contains("_BLK_"), "{w}");
}

/// Exact occlusion queries and fragment shader invocations: the count output comes after everything that can discard the fragment
/// (here the sample mask's), the invocation counter is bumped before the shader runs.
#[test]
fn the_count_output_and_the_invocation_counter() {
    let w = module("samplemask.frag", |m| {
        m.count_output = Some(5);
        m.count_invocations = Some((1, vk_shader::VK_COUNT_BINDING));
    });
    assert!(w.contains("@location(5) vk_cnt: vec4<f32>") && w.contains("vk_out.vk_cnt = vec4<f32>(1.0f);"), "{w}");
    assert!(w.find("vk_out.vk_cnt =").unwrap() > w.find("vk_out.vk_sm =").unwrap(), "{w}");
    assert!(w.contains(&format!("@group(1) @binding({}) var<storage, read_write> vk_count_inv: array<atomic<u32>>;", vk_shader::VK_COUNT_BINDING)), "{w}");
    let bump = w.find("atomicAdd(&vk_count_inv[0], 1u);").expect("the counter is bumped");
    let entry = w.find(&format!("fn {ENTRY_POINT}(")).unwrap();
    assert!(bump > entry && bump < w.find("var vk_out: VkFragmentOut;").unwrap(), "{w}");
    // Neither without the options.
    let plain = plain("samplemask.frag");
    assert!(!plain.contains("vk_cnt") && !plain.contains("vk_count_inv"), "{plain}");
}

#[test]
fn a_module_that_reconverges_maximally_is_predicated_on_native_subgroups() {
    let w = plain("maximal_reconvergence.comp");
    // The control flow is the same for the whole subgroup: a loop goes on while an invocation of the subgroup is in it, the early
    // return and the break only make the invocation inactive.
    assert!(w.contains("if (!subgroupAny(_wsg_act)) { break; }"), "{w}");
    assert!(w.contains("var<private> _wsg_act: bool = true;"), "{w}");
    // The operations leave the inactive invocations out: the first active one is elected (and broadcasts), a reduction gives them
    // the identity, a ballot their false.
    let out = "(!(_wsg_act && _wsg_live))";
    assert!(w.contains(&format!("_w_sglsb(subgroupBallot(!{out}))")), "{w}");
    assert!(w.contains(&format!("(!{out} && gl_SubGroupInvocationARB == _wsgf")), "{w}");
    assert!(w.contains("subgroupAdd(select(0u, ") && w.contains(&format!(", !{out}))")), "{w}");
    assert!(w.contains(&format!(" && !{out}))")) && w.contains("= subgroupBallot((_wt"), "{w}");
    assert!(w.contains("subgroupShuffle("), "{w}");
    // Native subgroups: no emulated exchange, the entry point has the subgroup builtins.
    assert!(!w.contains("fn _wsg_put(") && !w.contains("_wsg_any(") && !w.contains("subgroupElect()"), "{w}");
}
