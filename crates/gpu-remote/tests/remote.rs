//! The remote adapter against a real GPU process (`twilight-gpu` of this package; the build server sources the
//! NVIDIA environment). Skipped when the GPU process finds no adapter.

use std::path::Path;

use gpu::*;
use gpu_remote::{RemoteAdapter, NO_ADAPTER};

fn adapter() -> Option<RemoteAdapter> {
    match RemoteAdapter::spawn(Path::new(env!("CARGO_BIN_EXE_twilight-gpu")), &[]) {
        Ok(a) => Some(a),
        Err(e) if e.starts_with(NO_ADAPTER) => {
            eprintln!("skipped: {e}");
            None
        }
        Err(e) => panic!("GPU process: {e}"),
    }
}

const W: u32 = 4;

fn target(a: &RemoteAdapter) -> (TextureId, TextureViewId) {
    let tex = a.create_texture(&TextureDesc {
        label: "target",
        size: Extent3d::d2(W, W),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
        view_formats: vec![],
    });
    (tex, a.create_texture_view(tex, &TextureViewDesc::default()))
}

fn pixel(data: &[u8], x: u32, y: u32) -> [u8; 4] {
    let o = (y * 256 + x * 4) as usize;
    [data[o], data[o + 1], data[o + 2], data[o + 3]]
}

fn read_buffer(a: &RemoteAdapter, buffer: BufferId, offset: u64, size: u64) -> Vec<u8> {
    let rb = a.readback(&ReadSource::Buffer { buffer, offset, size });
    assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
    a.take_readback(rb.id).expect("buffer data")
}

#[test]
fn info_matches_the_device() {
    let Some(a) = adapter() else { return };
    assert_eq!(a.info().backend, "vulkan");
    assert!(a.limits().max_texture_dimension_2d >= 8192);
    assert!(a.limits().max_buffer_size >= 268_435_456);
    assert!(a.device_lost().is_none());
}

#[test]
fn clear_present_and_readback() {
    let Some(a) = adapter() else { return };
    let (tex, view) = target(&a);
    let pass = Command::BeginRenderPass(RenderPassDesc {
        color: vec![Some(ColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            load: LoadOp::Clear([0.0, 1.0, 0.0, 1.0]),
            store: true,
        })],
        depth_stencil: None,
        occlusion_query_set: None,
    });
    a.submit(CommandList { writes: vec![], commands: vec![pass, Command::EndRenderPass] });
    let s = a.create_surface(&SurfaceDesc { width: W, height: W, format: TextureFormat::Rgba8Unorm });
    let Presented::Readback(rb) = a.present(s, tex);
    assert_eq!(rb.bytes_per_row, 256);
    assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
    assert!(a.poll(rb.future));
    let data = a.take_readback(rb.id).expect("data");
    assert_eq!(data.len() as u64, rb.size);
    assert_eq!(pixel(&data, 3, 3), [0, 255, 0, 255]);
    assert_eq!(a.take_readback(rb.id), None, "taken once");
    a.release_surface(s);
    assert!(a.take_errors().is_empty());
}

#[test]
fn writes_copies_and_large_data() {
    let Some(a) = adapter() else { return };
    let usage = buffer_usage::COPY_DST | buffer_usage::COPY_SRC;
    let big = 3 << 20;
    let src = a.create_buffer(&BufferDesc { label: "src", size: big, usage });
    let dst = a.create_buffer(&BufferDesc { label: "dst", size: big, usage });
    // Large data goes around the request buffer; small writes ride in it.
    let pattern: Vec<u8> = (0..big as usize).map(|i| (i * 7 % 251) as u8).collect();
    a.write_buffer(src, 0, &pattern);
    a.write_buffer(src, 8, &[1, 2, 3, 4]);
    // Writes of a submission, then its commands: two writes into dst, then a copy over part of them.
    a.submit(CommandList {
        writes: vec![
            BufferWrite { buffer: dst, offset: 0, data: vec![9; 16] },
            BufferWrite { buffer: dst, offset: 16, data: vec![8; 16] },
        ],
        commands: vec![Command::CopyBufferToBuffer { src, src_offset: 1024, dst, dst_offset: 20, size: big - 1024 }],
    });
    let head = read_buffer(&a, dst, 0, 32);
    assert_eq!(&head[..20], &[9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8]);
    assert_eq!(&head[20..], &pattern[1024..1036]);
    let all = read_buffer(&a, src, 0, big);
    assert_eq!(&all[8..12], &[1, 2, 3, 4]);
    assert_eq!(&all[12..], &pattern[12..]);
    let f = a.on_submitted_work_done();
    assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
    a.release_future(f);
    a.release(Resource::Buffer(src));
    a.release(Resource::Buffer(dst));
    assert!(a.take_errors().is_empty());
}

#[test]
fn errors_cross_the_process() {
    let Some(a) = adapter() else { return };
    let _bad = a.create_buffer(&BufferDesc { label: "bad", size: 16, usage: buffer_usage::MAP_READ | buffer_usage::UNIFORM });
    let f = a.on_submitted_work_done();
    assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
    a.poll(f);
    assert!(!a.take_errors().is_empty(), "the invalid buffer must be reported");
    assert!(a.take_errors().is_empty(), "take_errors drains");
    // A released texture's view: the client's handle no longer maps to anything.
    let (tex, _) = target(&a);
    a.release(Resource::Texture(tex));
    let _v = a.create_texture_view(tex, &TextureViewDesc::default());
    assert!(!a.take_errors().is_empty());
    assert!(a.device_lost().is_none());
}

/// Piglit's glsl-fs-inline-explosion in WGSL: 2^64 calls once inlined. The inline guard layer next to the GPU
/// process marks the chain DontInline, so the driver builds the pipeline (without it, NVIDIA's compiler runs out of
/// memory).
#[test]
fn explosive_call_graph_compiles() {
    let Some(a) = adapter() else { return };
    let mut wgsl = String::from("var<private> c: vec4<f32>;\nfn g64() { c = exp(c); }\n");
    for i in (0..64).rev() {
        wgsl += &format!("fn g{i}() {{ g{0}(); g{0}(); }}\n", i + 1);
    }
    wgsl += "@fragment fn fs(@location(0) t: vec4<f32>) -> @location(0) vec4<f32> {\n  c = vec4<f32>(0.1, 0.2, 0.3, 0.4);\n  \
             if (t.x > 2.0) { g0(); }\n  return c;\n}\n\
             @vertex fn vs(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return p; }\n";
    let wgsl = wgsl.replace("@vertex fn vs(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return p; }",
        "struct O { @builtin(position) p: vec4<f32>, @location(0) t: vec4<f32> }\n@vertex fn vs(@location(0) p: vec4<f32>) -> O { return O(p, p); }");
    let module = a.create_shader_module(&ShaderModuleDesc { label: "explosion".into(), wgsl });
    let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![] });
    let started = std::time::Instant::now();
    a.create_render_pipeline(&RenderPipelineDesc {
        label: "explosion".into(),
        layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: vec![VertexBufferLayout {
            array_stride: 16,
            step_instance: false,
            attributes: vec![VertexAttribute { format: VertexFormat::Float32x4, offset: 0, shader_location: 0 }],
        }],
        fragment: Some(ProgrammableStage { module, entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xf })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    });
    let f = a.on_submitted_work_done();
    assert_eq!(a.wait(f, 120_000_000_000), WaitResult::Completed);
    let errors = a.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    eprintln!("pipeline of the 64-level call chain: {:?}", started.elapsed());
    assert!(started.elapsed().as_secs() < 60);
}

/// A program that only polls submitted work (no other request) sees it complete: the GPU process publishes the completion, or
/// answers the poll once it has nothing else of the program's to do.
#[test]
fn polled_work_completes() {
    let Some(a) = adapter() else { return };
    let (tex, view) = target(&a);
    for _ in 0..20 {
        a.submit(CommandList {
            writes: vec![],
            commands: vec![
                Command::BeginRenderPass(RenderPassDesc {
                    color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0, 1.0, 0.0, 1.0]), store: true })],
                    depth_stencil: None,
                    occlusion_query_set: None,
                }),
                Command::EndRenderPass,
            ],
        });
    }
    let f = a.on_submitted_work_done();
    let started = std::time::Instant::now();
    while !a.poll(f) {
        assert!(started.elapsed().as_secs() < 30, "the poll never saw the work complete");
        std::thread::yield_now();
    }
    assert!(a.poll(f));
    assert_eq!(a.wait(f, 0), WaitResult::Completed);
    a.release_future(f);
    a.release(Resource::Texture(tex));
    assert!(a.take_errors().is_empty());
}

/// Readbacks that are only polled complete in order with their data: the GPU process publishes every future without being
/// asked (`FEATURE_READBACK_RING`), the program does not ask it for each poll.
#[test]
fn polled_readbacks_complete() {
    let Some(a) = adapter() else { return };
    let b = a.create_buffer(&BufferDesc { label: "polled", size: 4096, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
    let mut reads = Vec::new();
    for i in 0..300u32 {
        a.write_buffer(b, 0, &i.to_le_bytes().repeat(4));
        reads.push((i, a.readback(&ReadSource::Buffer { buffer: b, offset: 0, size: 16 })));
        if i % 7 == 0 {
            // (work-done futures in between, in the same order as the readbacks)
            let f = a.on_submitted_work_done();
            let started = std::time::Instant::now();
            while !a.poll(f) {
                assert!(started.elapsed().as_secs() < 30, "a work-done future was never seen complete");
            }
            a.release_future(f);
        }
    }
    let started = std::time::Instant::now();
    for (i, rb) in reads {
        while !a.poll(rb.future) {
            assert!(started.elapsed().as_secs() < 30, "readback {i} was never seen complete");
        }
        let d = a.take_readback(rb.id).expect("data of a completed readback");
        assert_eq!(d[..4], i.to_le_bytes(), "readback {i}");
    }
    assert!(a.take_errors().is_empty());
}

/// Small readbacks taken, released untaken, and taken late (their slots on the shared page taken by later ones) all give the
/// right data, many more than there are slots.
#[test]
fn readback_slots_are_reused() {
    let Some(a) = adapter() else { return };
    let b = a.create_buffer(&BufferDesc { label: "slots", size: 4096, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
    let mut late = Vec::new();
    for i in 0..1000u32 {
        a.write_buffer(b, 0, &i.to_le_bytes().repeat(8));
        let rb = a.readback(&ReadSource::Buffer { buffer: b, offset: 0, size: 32 });
        match i % 4 {
            0 => {
                assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
                assert_eq!(a.take_readback(rb.id).expect("data")[..4], i.to_le_bytes(), "readback {i}");
            }
            1 => a.release_readback(rb.id),
            2 => late.push((i, rb)),
            _ => {
                let started = std::time::Instant::now();
                while !a.poll(rb.future) {
                    assert!(started.elapsed().as_secs() < 30);
                }
                assert_eq!(a.take_readback(rb.id).expect("data")[..4], i.to_le_bytes(), "readback {i}");
            }
        }
    }
    for (i, rb) in late {
        assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
        assert_eq!(a.take_readback(rb.id).expect("late data")[..4], i.to_le_bytes(), "late readback {i}");
    }
    assert!(a.take_errors().is_empty());
}

/// Large request bytes go through the bulk ring: writes and submission uploads that wrap it many times each land where they
/// were written, in order.
#[test]
fn bulk_ring_requests_wrap_in_order() {
    let Some(a) = adapter() else { return };
    let usage = buffer_usage::COPY_DST | buffer_usage::COPY_SRC;
    let size = (3 << 20) + 4100;
    let bufs: Vec<BufferId> = (0..3).map(|_| a.create_buffer(&BufferDesc { label: "bulk", size, usage })).collect();
    let data = |round: usize| -> Vec<u8> { (0..size as usize).map(|i| (i * 13 + round * 31) as u8).collect() };
    let mut cmds = CommandList { writes: vec![], commands: vec![] };
    for round in 0..14 {
        let d = data(round);
        if round % 2 == 0 {
            a.write_buffer(bufs[round % 3], 0, &d);
        } else {
            // (An upload ahead of a submission's own writes, as the engine's arena.)
            cmds.writes.push(BufferWrite { buffer: bufs[round % 3], offset: 4096, data: d[4096..8192].to_vec() });
            a.submit_from(Some((bufs[round % 3], &d)), &mut cmds);
        }
    }
    for k in 0..3 {
        let round = (11..14).find(|r| r % 3 == k).unwrap();
        let got = read_buffer(&a, bufs[k], 0, size);
        assert!(got == data(round), "buffer {k} holds round {round}");
    }
    assert!(a.take_errors().is_empty());
}

/// A stream's arena in the bulk ring (`arena_memory`): filled in place, named by its submission; other ring traffic made
/// while it is held (and handled before its submission) does not overwrite it.
#[test]
fn arena_memory_is_submitted_where_it_is() {
    let Some(a) = adapter() else { return };
    let usage = buffer_usage::COPY_DST | buffer_usage::COPY_SRC;
    let len = 4 << 20;
    let arena = a.create_buffer(&BufferDesc { label: "arena", size: len as u64, usage });
    let other = a.create_buffer(&BufferDesc { label: "other", size: 3 << 20, usage });
    let mut cmds = CommandList { writes: vec![], commands: vec![] };
    for round in 0..6usize {
        let Some(p) = a.arena_memory(len) else {
            eprintln!("skipped: no bulk ring");
            return;
        };
        // SAFETY: `len` bytes given to this caller until the submission below.
        let mem = unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), len) };
        for (i, b) in mem.iter_mut().enumerate() {
            *b = (i * 7 + round) as u8;
        }
        // Ring traffic while the arena is held: more than the ring holds, handled before the arena's submission.
        for k in 0..8u8 {
            a.write_buffer(other, 0, &vec![k.wrapping_add(round as u8); 3 << 20]);
        }
        let used = len - 4096;
        cmds.writes.push(BufferWrite { buffer: arena, offset: used as u64, data: vec![0xAB; 4096] });
        a.submit_from(Some((arena, &mem[..used])), &mut cmds);
        let got = read_buffer(&a, arena, 0, len as u64);
        assert!(got[..used].iter().enumerate().all(|(i, &b)| b == (i * 7 + round) as u8), "round {round}: the arena's bytes");
        assert!(got[used..].iter().all(|&b| b == 0xAB), "round {round}: the submission's own write");
    }
    assert!(a.take_errors().is_empty());
}
