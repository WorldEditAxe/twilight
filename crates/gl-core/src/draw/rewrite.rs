//! Index rewrites on the GPU (GPU-written commands or index data): primitive restart, adjacency primitives without
//! a geometry shader, quads / quad strips / polygons. Port of `src/gl/draw/rewrite.ts` (the WGSL is
//! `../indirect.rs`).
//!
//! The rewritten index list is drawn as the element buffer of the vertex array: `DrawState::element_override` names a
//! scratch entry of the share group's buffer table ([`INTERNAL_ELEMENT_BUFFER`]) that `Context::vao_snapshot`
//! reports instead of the vertex array's element buffer (the TS swaps `vao.elementBuffer` around the draw).

use std::sync::Arc;

use gpu::{
    buffer_usage, shader_stage, BindGroupDesc, BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, BufferDesc,
    BufferId, Command, ComputePipelineDesc, ProgrammableStage, Resource, ShaderModuleDesc,
};

use super::emu_util::{Dispatch, RawBinding};
use super::types::{DrawOpts, GpuIndirect, IndCtx, Indices, ADJACENCY_MODES, LEGACY_MODES};
use crate::buffers::Buffer;
use crate::enums::*;
use crate::indirect::{
    patch_uniform, rewrite_max_per_element, rewrite_module, rewrite_out_mode, PatchCommand, RewriteKey, RewritePolygon, REWRITE_UNIFORM_BYTES,
};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The name of the scratch element array buffer of a rewritten draw in the share group's buffer table (outside the
/// range the name allocator reaches).
pub const INTERNAL_ELEMENT_BUFFER: u32 = 0xffff_fff0;

/// Mode names of the GPU index rewrite (TS `REWRITE_MODES`).
pub fn rewrite_mode_name(mode: GLenum) -> Option<&'static str> {
    Some(match mode {
        GL_POINTS => "points",
        GL_LINES => "lines",
        GL_LINE_STRIP => "line_strip",
        GL_LINE_LOOP => "line_loop",
        GL_TRIANGLES => "triangles",
        GL_TRIANGLE_STRIP => "triangle_strip",
        GL_TRIANGLE_FAN => "triangle_fan",
        GL_LINES_ADJACENCY => "lines_adjacency",
        GL_LINE_STRIP_ADJACENCY => "line_strip_adjacency",
        GL_TRIANGLES_ADJACENCY => "triangles_adjacency",
        GL_TRIANGLE_STRIP_ADJACENCY => "triangle_strip_adjacency",
        0x0007 => "quads",
        0x0008 => "quad_strip",
        0x0009 => "polygon",
        _ => return None,
    })
}

/// The GL mode of a list mode the rewrite produces (TS `REWRITE_OUT_ENUMS`).
pub fn rewrite_out_enum(name: &str) -> GLenum {
    match name {
        "points" => GL_POINTS,
        "lines" => GL_LINES,
        "lines_adjacency" => GL_LINES_ADJACENCY,
        "triangles_adjacency" => GL_TRIANGLES_ADJACENCY,
        _ => GL_TRIANGLES,
    }
}

fn bgl_entry(binding: u32, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 0 } }
}

/// Draws a mode WebGPU cannot (quads, polygons, adjacency without a geometry shader, restart with GPU-only
/// indices) through a GPU rewrite: a compute pass turns the draw into an index list and a derived indirect command
/// (`rewrite_module`), then the list is drawn (TS `drawRewritten`).
pub(crate) fn draw_rewritten(ctx: &mut Context, func: &str, mode_enum: GLenum, opts: DrawOpts) -> GlResult<()> {
    draw_rewritten_with(ctx, func, mode_enum, opts, false)
}

/// [`draw_rewritten`]; `masked`: compatibility triangles with edge flags, quads, quad strips and polygons in polygon
/// mode LINE / POINT whose primitive restart is still to apply ([`draw_masked_polygons`] with restart): rewritten into
/// their triangles with the masks of their edges / corners ([`RewritePolygon::Masked`]) and drawn as edge-masked
/// triangles, which keep the polygons' facing, culling, flat shading and the slope part of the polygon offset.
fn draw_rewritten_with(ctx: &mut Context, func: &str, mode_enum: GLenum, opts: DrawOpts, masked: bool) -> GlResult<()> {
    let isz = opts.index_size();
    let vao = ctx.vao_snapshot();
    let share = ctx.share_ref();
    let eb: Option<(BufferId, u64)> = if isz > 0 { share.lock().buffers.get(vao.element_buffer).and_then(|b| b.gpu()) } else { None };
    // An incomplete framebuffer is reported before the element array (dEQP negative_vertex_array draw_elements).
    let fb = ctx.framebuffers.draw;
    if fb != 0 && ctx.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
        return Err(GlError::invalid_framebuffer_operation(format!("{func}: framebuffer incomplete")));
    }
    if isz > 0 && eb.is_none() {
        return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound")));
    }
    let ic = rewrite_command(ctx, &opts, isz);
    let restart = ctx.restart_value(opts.index_type);
    let stages = ctx.active_stages();
    let mut key = RewriteKey {
        mode: rewrite_mode_name(mode_enum).unwrap_or(""),
        isz,
        restart: restart.is_some(),
        gs_adjacency: stages.gs.is_some(),
        polygon: match ctx.state.raster.polygon_mode {
            GL_LINE => RewritePolygon::Line,
            GL_POINT => RewritePolygon::Point,
            _ => RewritePolygon::Fill,
        },
        provoking_last: ctx.state.raster.provoking_vertex == GL_LAST_VERTEX_CONVENTION,
        edge_flags: false,
    };
    if masked {
        key.polygon = RewritePolygon::Masked;
    } else if !LEGACY_MODES.contains(&mode_enum) {
        key.polygon = RewritePolygon::Fill;
    }
    // (Edge flags apply to independent triangles, quads and polygons, not quad strips: GL 4.6 compatibility 10.1.17.)
    let efs = if key.polygon != RewritePolygon::Fill && mode_enum != GL_QUAD_STRIP { ctx.edge_flag_source() } else { None };
    if efs.is_some() {
        key.edge_flags = true;
    }
    let bound = ctx.indirect_bound(&ic, 16);
    let cap = u64::from(rewrite_max_per_element(&key)) * u64::from(bound.0) + 8;
    let idx = ctx.adapter.create_buffer(&BufferDesc { label: "rewritten indices", size: cap * 4, usage: buffer_usage::STORAGE | buffer_usage::INDEX });
    let cmd = ctx.scratch_args(20, "rewritten command");
    let mut entries = vec![
        bgl_entry(0, BufferBindingType::ReadOnlyStorage),
        bgl_entry(1, BufferBindingType::ReadOnlyStorage),
        bgl_entry(2, BufferBindingType::Uniform),
        bgl_entry(3, BufferBindingType::ReadOnlyStorage),
        bgl_entry(4, BufferBindingType::Storage),
        bgl_entry(5, BufferBindingType::Storage),
    ];
    if efs.is_some() {
        entries.push(bgl_entry(6, BufferBindingType::ReadOnlyStorage));
    }
    let lkey = if efs.is_some() { "rewrite-ef" } else { "rewrite" };
    let bgl = ctx.bind_group_layout(entries, lkey);
    let pkey = format!("rewrite|{}", key.json());
    let pipeline = match ctx.draw.compute_pipelines.get(&pkey) {
        Some(p) => p.clone(),
        None => {
            let pl = ctx.pipeline_layout_of(&[bgl.clone()], lkey);
            let wgsl = rewrite_module(&key).map_err(GlError::invalid_operation)?;
            let module = ctx.draw.cache.shader_module(&ctx.adapter, &ShaderModuleDesc { label: "index rewrite".into(), wgsl });
            let desc = ComputePipelineDesc { label: "index rewrite".into(), layout: pl.id(), compute: ProgrammableStage { module: module.id(), entry_point: "main".into() } };
            let p = ctx.draw.cache.compute_pipeline(&ctx.adapter, &desc, &pl, &module);
            ctx.draw.compute_pipelines.insert(pkey, p.clone());
            p
        }
    };
    let ind = ic.ind.clone();
    let mut u = patch_uniform(
        &PatchCommand {
            offset: ind.offset,
            indexed: isz > 0,
            index_size: isz,
            draw_id: ind.draw_index.unwrap_or(0),
            count_word: ind.count.map_or(0xffff_ffff, |c| (c.2 >> 2) as u32),
            n_max: bound.0,
            inst_max: bound.1,
            index_base: 0,
        },
        &[],
    );
    u.truncate(REWRITE_UNIFORM_BYTES / 4);
    u[8] = restart.unwrap_or(0);
    u[9] = cap as u32;
    if let Some((_, off, stride)) = efs {
        u[10] = off as u32;
        u[11] = stride as u32;
    }
    let bytes: Vec<u8> = u.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ub = ctx.stream.temp_buffer("rewrite parameters", REWRITE_UNIFORM_BYTES as u64, buffer_usage::UNIFORM | buffer_usage::COPY_DST);
    ctx.adapter.write_buffer(ub, 0, &bytes);
    let cnt = match ind.count {
        Some((_, b, _)) => b,
        None => ctx.dummy_buffer(16),
    };
    let src = match eb {
        Some((b, _)) => b,
        None => ctx.dummy_buffer(16),
    };
    ctx.end_pass();
    ctx.get_encoder();
    let whole = |binding: u32, buffer: BufferId| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset: 0, size: None } };
    let mut group_entries = vec![whole(0, ind.gpu), whole(1, cnt), whole(2, ub), whole(3, src), whole(4, idx), whole(5, cmd)];
    if let Some((b, _, _)) = efs {
        group_entries.push(whole(6, b));
    }
    let group = ctx.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries: group_entries });
    ctx.stream.begin_compute_pass();
    ctx.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
    ctx.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    ctx.stream.pass_command(Command::Dispatch { x: 1, y: 1, z: 1 });
    ctx.stream.end_pass();
    // Released only once the commands that use it are recorded (an empty stream releases at once).
    ctx.stream.release_after_submit(Resource::BindGroup(group));
    // The index list stands in for the element buffer of the vertex array while the list is drawn.
    let mut scratch = Buffer::new();
    scratch.gpu = Some(idx);
    scratch.gpu_size = cap * 4;
    scratch.size = cap * 4;
    scratch.shadow_valid = false;
    // (The masked list is read with its masks by the pulled draw, which knows it by its name: `plan_pull`'s edge_mask.)
    let scratch_name = if masked { MASKED_ELEMENT_BUFFER } else { INTERNAL_ELEMENT_BUFFER };
    share.lock().buffers.insert(scratch_name, scratch);
    let saved = ctx.draw.element_override.replace(scratch_name);
    let out = rewrite_out_enum(rewrite_out_mode(&key));
    let mut gpu_cmd = GpuIndirect::new(0, cmd, 0);
    gpu_cmd.draw_index = None;
    // Quads / quad strips / polygons drawn as their edges / vertices keep their polygon offset (GL 4.6 14.6.5; the units
    // part: no stage of the line / point list sees the polygon's plane).
    let saved_prim = ctx.draw.offset_prim_mode;
    if LEGACY_MODES.contains(&mode_enum) && matches!(key.polygon, RewritePolygon::Line | RewritePolygon::Point) {
        ctx.draw.offset_prim_mode = Some(mode_enum);
    }
    // gl_PrimitiveID counts the quads / polygons: the masked list's words carry each triangle's primitive (`prim_words`,
    // polygons split by restart too); the divisor serves a draw from vertex records, which reads no words.
    let prim_divisor = match mode_enum {
        GL_QUADS | GL_QUAD_STRIP if masked => Some(2),
        _ => None,
    };
    let r = ctx.draw(
        func,
        out,
        DrawOpts {
            count: 1,
            index_type: Some(GL_UNSIGNED_INT),
            indices: Indices::Offset(0),
            indirect: Some(Arc::new(gpu_cmd)),
            draw_id: opts.draw_id,
            restart_resolved: true,
            skip_accounting: opts.skip_accounting,
            edge_mask: masked,
            prim_divisor,
            prim_words: masked,
            ..DrawOpts::default()
        },
    );
    ctx.draw.offset_prim_mode = saved_prim;
    ctx.draw.element_override = saved;
    if masked {
        share.lock().buffers.remove(MASKED_ELEMENT_BUFFER);
    } else if saved.is_none() {
        share.lock().buffers.remove(INTERNAL_ELEMENT_BUFFER);
    }
    // Released once the commands that use it are recorded (an empty stream releases at once).
    ctx.stream.release_after_submit(Resource::Buffer(idx));
    r
}

/// The command of a draw for a GPU rewrite: the GPU-written one, or one known on the CPU written to a buffer like it.
fn rewrite_command(ctx: &mut Context, opts: &DrawOpts, isz: u32) -> IndCtx {
    match (&opts.indirect, ctx.draw.gpu_header.as_ref()) {
        (Some(ind), Some(h)) if Arc::ptr_eq(&h.ind, ind) => h.clone(),
        _ => {
            // A command known on the CPU: written to a buffer like a GPU one.
            let words: Vec<u32> = if isz > 0 {
                vec![opts.count as u32, opts.instances as u32, (opts.indices.offset() / u64::from(isz)) as u32, opts.base_vertex as u32, opts.base_instance]
            } else {
                vec![opts.count as u32, opts.instances as u32, opts.first as u32, opts.base_instance]
            };
            let mut bytes = [0u8; 32];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let b = ctx.stream.temp_buffer("rewrite command", 32, buffer_usage::STORAGE | buffer_usage::COPY_DST);
            ctx.adapter.write_buffer(b, 0, &bytes);
            let ind = GpuIndirect::new(0, b, 0);
            ind.set_bound((opts.count.clamp(1, i64::from(u32::MAX)) as u32, opts.instances.clamp(1, i64::from(u32::MAX)) as u32));
            IndCtx { ind: Arc::new(ind), isz }
        }
    }
}

/// The scratch element array buffer of [`draw_masked_polygons`] (next to [`INTERNAL_ELEMENT_BUFFER`], which the
/// rewrite of a draw it may be nested in holds).
pub const MASKED_ELEMENT_BUFFER: u32 = 0xffff_ffef;

/// Compatibility profile, polygon mode LINE / POINT, no geometry / tessellation stage: independent triangles with edge
/// flags (an edge flag array, or a FALSE current edge flag: `edge_flag_source`), quads, quad strips and polygons whose
/// index data or command exists only on the GPU (the others are decomposed on the CPU, `convert_legacy_draw`), without
/// primitive restart applied on the CPU. They are decomposed on the GPU like the CPU does it (`decompose_legacy_edges`):
/// triangles, each with the mask of its edges / corners the polygon mode draws ([`draw_masked_polygons`]; with primitive
/// restart still to apply, by the single-workgroup index rewrite, [`RewritePolygon::Masked`]).
pub(crate) fn masked_polygons_wanted(ctx: &Context, mode: GLenum, opts: &DrawOpts) -> bool {
    if !matches!(mode, GL_TRIANGLES | GL_QUADS | GL_QUAD_STRIP | GL_POLYGON) || opts.edge_mask || !ctx.is_compat() || ctx.compat.imm.sources.is_some() {
        return false;
    }
    if !matches!(ctx.state.raster.polygon_mode, GL_LINE | GL_POINT) {
        return false;
    }
    if opts.index_type.is_some_and(|t| !matches!(t, GL_UNSIGNED_BYTE | GL_UNSIGNED_SHORT | GL_UNSIGNED_INT)) {
        return false;
    }
    let st = ctx.active_stages();
    if st.gs.is_some() || st.tes.is_some() {
        return false;
    }
    // (Triangles without edge flags: every edge is a boundary edge, the plain polygon mode draw is exact.)
    mode != GL_TRIANGLES || ctx.edge_flag_source().is_some()
}

/// Compatibility quads, quad strips and polygons whose index data or command exists only on the GPU, filled, with a
/// fragment stage reading gl_PrimitiveID: decomposed like [`masked_polygons_wanted`]'s (the masks unused), so that each
/// triangle's word carries its quad / polygon (GL 4.6 compatibility 10.1: a quad, a polygon is one primitive; polygons
/// split by primitive restart are numbered in order), which the plain rewrite into triangles cannot say.
pub(crate) fn primitive_words_wanted(ctx: &Context, mode: GLenum, opts: &DrawOpts) -> bool {
    if !matches!(mode, GL_QUADS | GL_QUAD_STRIP | GL_POLYGON) || opts.edge_mask || opts.restart_resolved || !ctx.is_compat() || ctx.compat.imm.sources.is_some() {
        return false;
    }
    if opts.index_type.is_some_and(|t| !matches!(t, GL_UNSIGNED_BYTE | GL_UNSIGNED_SHORT | GL_UNSIGNED_INT)) {
        return false;
    }
    let st = ctx.active_stages();
    if st.gs.is_some() || st.tes.is_some() {
        return false;
    }
    st.fs.is_some_and(|fp| ctx.with_stage(fp, gl_shader::translator::ShaderStage::Fragment, |s| s.builtin_inputs.contains("gl_PrimitiveID")).unwrap_or(false))
}

/// The draw of [`masked_polygons_wanted`]: a compute pass writes the triangles of the polygons (`u32` values of the
/// index data, or first + position) followed by one mask per triangle (bits 0-2: its edges from corner k to k + 1 that
/// are polygon boundary edges with their edge flag set; bits 3-5: its corners drawn as polygon vertices in GL_POINT
/// mode), and the indexed command drawing them; the list is drawn as edge-masked triangles (`DrawOpts::edge_mask`), so
/// the polygon mode keeps the triangles' facing, culling and flat shading and the polygon offset its slope part.
pub(crate) fn draw_masked_polygons(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    if !opts.restart_resolved && ctx.restart_value(opts.index_type).is_some() {
        // Primitive restart splits the polygons: the segments are found by the rewrite pass, which writes the same
        // triangles and masks.
        return draw_rewritten_with(ctx, func, mode, opts, true);
    }
    let isz = opts.index_size();
    let vao = ctx.vao_snapshot();
    let share = ctx.share_ref();
    let eb: Option<(BufferId, u64)> = if isz > 0 { share.lock().buffers.get(vao.element_buffer).and_then(|b| b.gpu()) } else { None };
    if isz > 0 && eb.is_none() {
        return Err(GlError::invalid_operation(format!("{func}: no element array buffer bound")));
    }
    let ic = rewrite_command(ctx, &opts, isz);
    let efs = if mode == GL_QUAD_STRIP { None } else { ctx.edge_flag_source() };
    let provoking_last = ctx.state.raster.provoking_vertex == GL_LAST_VERTEX_CONVENTION;
    let bound = ctx.indirect_bound(&ic, 16);
    // (At most one triangle per element: n / 3, n / 2, n - 2.)
    let cap = u64::from(bound.0) * 4 + 8;
    let idx = ctx.adapter.create_buffer(&BufferDesc { label: "masked polygon indices", size: cap * 4, usage: buffer_usage::STORAGE | buffer_usage::INDEX });
    let cmd = ctx.scratch_args(20, "masked polygon command");
    let ind = ic.ind.clone();
    let mut u = patch_uniform(
        &PatchCommand {
            offset: ind.offset,
            indexed: isz > 0,
            index_size: isz,
            draw_id: ind.draw_index.unwrap_or(0),
            count_word: ind.count.map_or(0xffff_ffff, |c| (c.2 >> 2) as u32),
            n_max: bound.0,
            inst_max: bound.1,
            index_base: 0,
        },
        &[],
    );
    u.truncate(REWRITE_UNIFORM_BYTES / 4);
    u[9] = cap as u32;
    if let Some((_, off, stride)) = efs {
        u[10] = off as u32;
        u[11] = stride as u32;
    }
    let ub = ctx.temp_words("masked polygon parameters", buffer_usage::UNIFORM, &u);
    let cnt = match ind.count {
        Some((_, b, _)) => b,
        None => ctx.dummy_buffer(16),
    };
    let src = match eb {
        Some((b, _)) => b,
        None => ctx.dummy_buffer(16),
    };
    let mut bindings = vec![RawBinding::ro(0, ind.gpu), RawBinding::ro(1, cnt), RawBinding::uniform(2, ub), RawBinding::ro(3, src), RawBinding::rw(4, idx), RawBinding::rw(5, cmd)];
    if let Some((b, _, _)) = efs {
        bindings.push(RawBinding::ro(6, b));
    }
    let key = format!("masked-polygons|{mode}|{isz}|{provoking_last}|{}", efs.is_some());
    ctx.run_raw_compute(&key, "masked polygons", || masked_polygons_module(mode, isz, provoking_last, efs.is_some()), &bindings, Dispatch::Threads(u64::from(bound.0.max(1))));
    let mut scratch = Buffer::new();
    scratch.gpu = Some(idx);
    scratch.gpu_size = cap * 4;
    scratch.size = cap * 4;
    scratch.shadow_valid = false;
    share.lock().buffers.insert(MASKED_ELEMENT_BUFFER, scratch);
    let saved = ctx.draw.element_override.replace(MASKED_ELEMENT_BUFFER);
    let mut gpu_cmd = GpuIndirect::new(0, cmd, 0);
    gpu_cmd.draw_index = None;
    // gl_PrimitiveID counts the quads / polygons (`convert_legacy_draw`; one polygon per draw without restart).
    let prim_divisor = match mode {
        GL_QUADS | GL_QUAD_STRIP => Some(2),
        GL_POLYGON => Some(u32::MAX),
        _ => None,
    };
    let r = ctx.draw(
        func,
        GL_TRIANGLES,
        DrawOpts {
            count: 1,
            index_type: Some(GL_UNSIGNED_INT),
            indices: Indices::Offset(0),
            indirect: Some(Arc::new(gpu_cmd)),
            draw_id: opts.draw_id,
            restart_resolved: true,
            skip_accounting: opts.skip_accounting,
            edge_mask: true,
            prim_divisor,
            prim_words: true,
            ..DrawOpts::default()
        },
    );
    ctx.draw.element_override = saved;
    share.lock().buffers.remove(MASKED_ELEMENT_BUFFER);
    ctx.stream.release_after_submit(Resource::Buffer(idx));
    r
}

/// The compute module of [`draw_masked_polygons`]: one thread per output triangle (`T`), polygon `P` of the draw with
/// `m` corners, triangle `t` of its fan, the corners rotated to the provoking vertex as `decompose_legacy_edges` does.
pub(crate) fn masked_polygons_module(mode: GLenum, isz: u32, provoking_last: bool, ef: bool) -> String {
    let elem = match isz {
        4 => "return ib[(ioff >> 2u) + i];",
        2 => "let a = ioff + i * 2u;\n  return (ib[a >> 2u] >> ((a & 2u) * 8u)) & 0xffffu;",
        1 => "let a = ioff + i;\n  return (ib[a >> 2u] >> ((a & 3u) * 8u)) & 0xffu;",
        _ => "return first + i;",
    };
    // (Polygons, corners, the position of corner j of polygon P in the draw, and the provoking corner.)
    let (polys, m, corner, prov) = match mode {
        GL_TRIANGLES => ("n / 3u", "3u", "3u * P + j", if provoking_last { 2 } else { 0 }),
        GL_QUADS => ("n / 4u", "4u", "4u * P + j", if provoking_last { 3 } else { 0 }),
        // (Corners i, i + 1, i + 3, i + 2 of the strip: j ^ (j >> 1).)
        GL_QUAD_STRIP => ("select(0u, (n - 2u) / 2u, n >= 4u)", "4u", "2u * P + (j ^ (j >> 1u))", if provoking_last { 2 } else { 0 }),
        _ => ("select(0u, 1u, n >= 3u)", "n", "j", 0),
    };
    // Edge flags apply to independent triangles, quads and polygons (GL 4.6 compatibility 10.1.17), not quad strips.
    let fl = if ef && mode != GL_QUAD_STRIP {
        "let a = p.q0 + (elem(pos) + bvx) * p.q1;\n  return ((ef[a >> 2u] >> ((a & 3u) * 8u)) & 0xffu) != 0u;"
    } else {
        "return true;"
    };
    let rot = if provoking_last { prov + 1 } else { prov };
    let body = if provoking_last {
        "let i = t;
  let a = q(P, i);
  let b = q(P, i + 1u);
  let c = q(P, m - 1u);
  let last = i + 1u == m - 2u;
  let e0 = bit(fl(a));
  let e1 = bit(last && fl(q(P, m - 2u)));
  let e2 = bit(i == 0u && fl(c));
  let e5 = bit(last && fl(c));
  let mask = e0 | (e1 << 1u) | (e2 << 2u) | (e0 << 3u) | (e1 << 4u) | (e5 << 5u);"
    } else {
        "let i = t + 1u;
  let a = q(P, 0u);
  let b = q(P, i);
  let c = q(P, i + 1u);
  let e = bit(i == 1u && fl(a)) | (bit(fl(b)) << 1u) | (bit(i + 1u == m - 1u && fl(c)) << 2u);
  let mask = e | (e << 3u);"
    };
    let text = format!(
        "struct _P {{ o: u32, indexed: u32, isz: u32, drawId: u32, cw: u32, nMax: u32, instMax: u32, ibase: u32, rv: u32, cap: u32, q0: u32, q1: u32 }}
@group(0) @binding(0) var<storage, read> cmd: array<u32>;
@group(0) @binding(1) var<storage, read> cnt: array<u32>;
@group(0) @binding(2) var<uniform> p: _P;
@group(0) @binding(3) var<storage, read> ib: array<u32>;
@group(0) @binding(4) var<storage, read_write> outIdx: array<u32>;
@group(0) @binding(5) var<storage, read_write> outCmd: array<u32>;
{efdecl}
var<private> n: u32;
var<private> ioff: u32;
var<private> first: u32;
var<private> bvx: u32;
fn elem(i: u32) -> u32 {{
  {elem}
}}
fn fl(pos: u32) -> bool {{
  {fl}
}}
fn bit(x: bool) -> u32 {{ return select(0u, 1u, x); }}
fn corner(P: u32, j: u32) -> u32 {{ return {corner}; }}
fn q(P: u32, j: u32) -> u32 {{ return corner(P, ({rot}u + j) % ({m})); }}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
  let T = gid.x + gid.y * nwg.x * 64u;
  let o = p.o;
  n = cmd[o];
  var inst = cmd[o + 1u];
  var fi = 0u; var bv = 0u; var bi = 0u;
  if (p.indexed != 0u) {{ fi = cmd[o + 2u]; bv = cmd[o + 3u]; bi = cmd[o + 4u]; }} else {{ first = cmd[o + 2u]; bi = cmd[o + 3u]; }}
  bvx = select(0u, bv, p.indexed != 0u);
  if (p.cw != 0xffffffffu && p.drawId >= cnt[p.cw]) {{ n = 0u; inst = 0u; }}
  n = min(n, p.nMax); inst = min(inst, p.instMax);
  ioff = p.ibase + fi * p.isz;
  let m = {m};
  let polys = {polys};
  let per = select(1u, m - 2u, polys > 0u);
  let tris = min(polys * per, p.cap / 4u);
  if (T == 0u) {{ outCmd[0] = 3u * tris; outCmd[1] = inst; outCmd[2] = 0u; outCmd[3] = bv; outCmd[4] = bi; }}
  if (T >= tris) {{ return; }}
  let P = T / per;
  let t = T % per;
  {body}
  outIdx[3u * T] = elem(a);
  outIdx[3u * T + 1u] = elem(b);
  outIdx[3u * T + 2u] = elem(c);
  outIdx[3u * tris + T] = mask | (P << {shift}u);
}}
",
        efdecl = if ef && mode != GL_QUAD_STRIP { "@group(0) @binding(6) var<storage, read> ef: array<u32>;" } else { "" },
        // (Each triangle's mask word carries its GL primitive P from bit 6 on: `PullConfig::prim_words`.)
        shift = gl_shader::pulling::PRIM_WORD_SHIFT,
    );
    gl_shader::tag_wgsl!(
        "compute pass that decomposes compatibility triangles / quads / quad strips / polygons drawn in polygon mode LINE or \
         POINT, whose index data or command exists only on the GPU, into triangles with the masks of the edges and corners \
         the polygon mode draws (boundary edges with their edge flags set), and the indirect command drawing them.",
        text
    )
}

/// Draws of adjacency primitives without a geometry shader (GL 4.6 10.1.11-14): rewritten as lists of the
/// non-adjacent vertices. Index data must be readable on the CPU. `None`: nothing to draw (TS
/// `resolveAdjacencyDraw`).
pub(crate) fn resolve_adjacency_draw(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<Option<(GLenum, DrawOpts)>> {
    debug_assert!(ADJACENCY_MODES.contains(&mode));
    if opts.indirect.is_some() {
        return Err(GlError::invalid_operation(format!("{func}: indirect adjacency draws without a geometry shader are not supported")));
    }
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let at0: Box<dyn Fn(usize) -> u32> = if let Some(ty) = opts.index_type {
        let n = opts.count.max(0) as usize;
        let client: Option<Arc<[u8]>> = match &opts.indices {
            Indices::Client(b) => Some(b.clone()),
            _ => None,
        };
        let src: Vec<u32> = if n > 0 {
            let eb = ctx.vao_element_buffer();
            match ctx.read_indices(eb, client.as_deref(), ty, opts.indices.offset(), opts.count, func)? {
                Some(v) => v,
                None => return Ok(None),
            }
        } else {
            Vec::new()
        };
        // Primitive restart splits the index list into independent sequences.
        let restart = ctx.restart_value(opts.index_type);
        let mut s0 = 0;
        if let Some(r) = restart {
            for (i, v) in src.iter().enumerate().take(n) {
                if *v == r {
                    segs.push((s0, i));
                    s0 = i + 1;
                }
            }
        }
        segs.push((s0, n));
        Box::new(move |i| src[i])
    } else {
        let first = opts.first;
        segs.push((0, opts.count.max(0) as usize));
        Box::new(move |i| (first + i as i64) as u32)
    };
    let mut out: Vec<u32> = Vec::new();
    let mut out_mode = if matches!(mode, GL_LINES_ADJACENCY | GL_LINE_STRIP_ADJACENCY) { GL_LINES } else { GL_TRIANGLES };
    for (s0, e0) in segs {
        let n = e0 - s0;
        let at = |i: usize| at0(s0 + i);
        match mode {
            GL_LINES_ADJACENCY => {
                out_mode = GL_LINES;
                let mut i = 0;
                while i + 3 < n {
                    out.extend([at(i + 1), at(i + 2)]);
                    i += 4;
                }
            }
            GL_LINE_STRIP_ADJACENCY => {
                out_mode = GL_LINES;
                let mut i = 1;
                while i + 2 < n {
                    out.extend([at(i), at(i + 1)]);
                    i += 1;
                }
            }
            GL_TRIANGLES_ADJACENCY => {
                out_mode = GL_TRIANGLES;
                let mut i = 0;
                while i + 5 < n {
                    out.extend([at(i), at(i + 2), at(i + 4)]);
                    i += 6;
                }
            }
            _ => {
                out_mode = GL_TRIANGLES;
                let tris = if n >= 6 { (n - 4) / 2 } else { 0 };
                for i in 0..tris {
                    if i % 2 == 1 {
                        out.extend([at(2 * i + 2), at(2 * i), at(2 * i + 4)]);
                    } else {
                        out.extend([at(2 * i), at(2 * i + 2), at(2 * i + 4)]);
                    }
                }
            }
        }
    }
    let mut o = opts.clone();
    o.first = 0;
    o.count = out.len() as i64;
    o.index_type = Some(GL_UNSIGNED_INT);
    o.indices = Indices::Client(out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into());
    o.restart_resolved = true;
    Ok(Some((out_mode, o)))
}


/// Adjacency strips with primitive restart feeding a geometry shader, index data readable on the CPU: split into
/// adjacency lists (the vertex order of the GPU rewrite, `indirect.rs` `rewrite_module`); primitive IDs keep counting
/// across the restarts. `None`: nothing to draw.
pub(crate) fn resolve_adjacency_strip_lists(ctx: &mut Context, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<Option<(GLenum, DrawOpts)>> {
    let ty = opts.index_type.unwrap_or(GL_UNSIGNED_INT);
    let client: Option<Arc<[u8]>> = match &opts.indices {
        Indices::Client(b) => Some(b.clone()),
        _ => None,
    };
    let n = opts.count.max(0) as usize;
    let eb = ctx.vao_element_buffer();
    let src: Vec<u32> = match ctx.read_indices(eb, client.as_deref(), ty, opts.indices.offset(), opts.count, func)? {
        Some(v) => v,
        None => return Ok(None),
    };
    let restart = ctx.restart_value(opts.index_type);
    let provoking_last = ctx.state.raster.provoking_vertex == GL_LAST_VERTEX_CONVENTION;
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut s0 = 0;
    if let Some(r) = restart {
        for (i, v) in src.iter().enumerate().take(n) {
            if *v == r {
                segs.push((s0, i));
                s0 = i + 1;
            }
        }
    }
    segs.push((s0, n.min(src.len())));
    let mut out: Vec<u32> = Vec::new();
    for (a, b) in segs {
        let len = b.saturating_sub(a);
        let at = |i: usize| src[a + i];
        if mode == GL_LINE_STRIP_ADJACENCY {
            for k in 0..len.saturating_sub(3) {
                out.extend([at(k), at(k + 1), at(k + 2), at(k + 3)]);
            }
        } else {
            let mut q = 0usize;
            while 2 * q + 5 < len {
                let last = 2 * q + 7 >= len;
                let m = 2 * q;
                let sel = |last: bool, a5: usize, a6: usize| if last { a5 } else { a6 };
                let mut v: [usize; 6] = if q == 0 && last {
                    [0, 1, 2, 5, 4, 3]
                } else if q == 0 {
                    [0, 1, 2, 6, 4, 3]
                } else if q % 2 == 1 {
                    let mut v = [m + 2, m - 2, m, m + 3, m + 4, sel(last, m + 5, m + 6)];
                    if !provoking_last {
                        v = [v[2], v[3], v[4], v[5], v[0], v[1]];
                    }
                    v
                } else {
                    [m, m - 2, m + 2, sel(last, m + 5, m + 6), m + 4, m + 3]
                };
                out.extend(v.iter_mut().map(|x| at(*x)));
                q += 1;
            }
        }
    }
    if out.is_empty() {
        return Ok(None);
    }
    let mut o = opts.clone();
    o.first = 0;
    o.count = out.len() as i64;
    o.index_type = Some(GL_UNSIGNED_INT);
    o.indices = Indices::Client(out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into());
    o.restart_resolved = true;
    Ok(Some((if mode == GL_LINE_STRIP_ADJACENCY { GL_LINES_ADJACENCY } else { GL_TRIANGLES_ADJACENCY }, o)))
}
