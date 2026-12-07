//! Tests: sparse textures (ARB_sparse_texture*): parameters, storage rules, queries, commitment bookkeeping, the
//! zeroing of decommitted / uncommitted pages in stream order and the residency record.

use super::*;

fn set(c: &mut Context, t: u32, pname: GLenum, v: f64) -> GlResult<()> {
    c.tex_parameter(TexRef::Named(t), pname, &[v], ParamVariant::Iv)
}

fn get(c: &mut Context, t: u32, pname: GLenum) -> i64 {
    ints(&c.get_tex_parameter(TexRef::Named(t), pname, ParamVariant::Iv).unwrap())[0]
}

/// A sparse texture with storage (`d`: depth / layers for the 3D forms).
fn sparse_tex(c: &mut Context, target: GLenum, fmt: GLenum, levels: i32, (w, h, d): (i32, i32, i32)) -> u32 {
    let t = c.create_textures(target, 1).unwrap()[0];
    set(c, t, GL_TEXTURE_SPARSE_ARB, 1.0).unwrap();
    let dims = if matches!(target, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY) { 3 } else { 2 };
    c.tex_storage(dims, TexRef::Named(t), levels, fmt, w, h, d).unwrap();
    t
}

fn commit(c: &mut Context, t: u32, level: i32, off: (i32, i32, i32), size: (i32, i32, i32), on: bool) -> GlResult<()> {
    c.tex_page_commitment(TexRef::Named(t), level, off, size, on)
}

/// The commands submitted since the previous call (`seen`: how many were returned before).
fn fresh(c: &mut Context, a: &Adapter, seen: &mut usize) -> Vec<Command> {
    let all = commands(c, a);
    let new = all[*seen..].to_vec();
    *seen = all.len();
    new
}

type Copy = (u32, (u32, u32, u32), (u32, u32, u32), u32);

/// `(mip level, origin, size, bytes per row)` of every copy into `id`.
fn copies_into(cmds: &[Command], id: gpu::TextureId) -> Vec<Copy> {
    cmds.iter()
        .filter_map(|c| match c {
            Command::CopyBufferToTexture { src, dst, size } if dst.texture == id => {
                Some((dst.mip_level, (dst.origin.x, dst.origin.y, dst.origin.z), (size.width, size.height, size.depth_or_array_layers), src.bytes_per_row))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn sparse_parameters() {
    let (mut c, _a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    assert_eq!((get(&mut c, t, GL_TEXTURE_SPARSE_ARB), get(&mut c, t, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB), get(&mut c, t, GL_NUM_SPARSE_LEVELS_ARB)), (0, 0, 0));
    set(&mut c, t, GL_TEXTURE_SPARSE_ARB, 1.0).unwrap();
    set(&mut c, t, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB, 3.0).unwrap();
    assert_eq!((get(&mut c, t, GL_TEXTURE_SPARSE_ARB), get(&mut c, t, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB)), (1, 3));
    // Targets without sparse support.
    let t1 = c.create_textures(GL_TEXTURE_1D, 1).unwrap()[0];
    assert_eq!(err_code(set(&mut c, t1, GL_TEXTURE_SPARSE_ARB, 1.0)), GL_INVALID_VALUE);
    set(&mut c, t1, GL_TEXTURE_SPARSE_ARB, 0.0).unwrap();
    // Fixed once the storage is immutable.
    let t2 = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t2), 1, GL_RGBA8, 4, 4, 1).unwrap();
    assert_eq!(err_code(set(&mut c, t2, GL_TEXTURE_SPARSE_ARB, 1.0)), GL_INVALID_OPERATION);
    assert_eq!(err_code(set(&mut c, t2, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB, 0.0)), GL_INVALID_OPERATION);
    assert_eq!(get(&mut c, t2, GL_TEXTURE_SPARSE_ARB), 0);
    // Through the bound-texture command too.
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_SPARSE_ARB, &[0.0], ParamVariant::Iv).unwrap();
    assert_eq!(get(&mut c, t, GL_TEXTURE_SPARSE_ARB), 0);
}

#[test]
fn sparse_storage_rules() {
    let (mut c, _a) = test_context();
    // No virtual page sizes for RGB8, a non-zero index is not one of the page sizes.
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    set(&mut c, t, GL_TEXTURE_SPARSE_ARB, 1.0).unwrap();
    assert_eq!(err_code(c.tex_storage(2, TexRef::Named(t), 1, GL_RGB8, 256, 256, 1)), GL_INVALID_OPERATION);
    set(&mut c, t, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB, 1.0).unwrap();
    assert_eq!(err_code(c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 256, 256, 1)), GL_INVALID_OPERATION);
    set(&mut c, t, GL_VIRTUAL_PAGE_SIZE_INDEX_ARB, 0.0).unwrap();
    // A texture smaller than a page is allowed (ARB_sparse_texture2): all mip tail.
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 20, 20, 1).unwrap();
    assert_eq!(get(&mut c, t, GL_NUM_SPARSE_LEVELS_ARB), 0);
    assert_eq!(get(&mut c, t, GL_TEXTURE_IMMUTABLE_FORMAT), 1);
}

#[test]
fn num_sparse_levels() {
    let (mut c, _a) = test_context();
    // 512x256 RGBA8 (128x128 pages): levels 0 and 1 are whole pages, level 2 (128x64) starts the tail.
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 5, (512, 256, 1));
    assert_eq!(get(&mut c, t, GL_NUM_SPARSE_LEVELS_ARB), 2);
    let t = sparse_tex(&mut c, GL_TEXTURE_CUBE_MAP, GL_R8, 9, (256, 256, 1));
    assert_eq!(get(&mut c, t, GL_NUM_SPARSE_LEVELS_ARB), 1);
    let t = sparse_tex(&mut c, GL_TEXTURE_3D, GL_RGBA8, 3, (64, 64, 40));
    assert_eq!(get(&mut c, t, GL_NUM_SPARSE_LEVELS_ARB), 2);
    let t = sparse_tex(&mut c, GL_TEXTURE_2D_ARRAY, GL_RGBA16F, 4, (256, 128, 3));
    assert_eq!(get(&mut c, t, GL_NUM_SPARSE_LEVELS_ARB), 2);
}

#[test]
fn virtual_page_size_queries() {
    let (mut c, _a) = test_context();
    let q = |c: &mut Context, target, fmt, p| ints(&c.get_internalformat(target, fmt, p).unwrap())[0];
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_NUM_VIRTUAL_PAGE_SIZES_ARB), 1);
    let xyz = |c: &mut Context, target, fmt| [GL_VIRTUAL_PAGE_SIZE_X_ARB, GL_VIRTUAL_PAGE_SIZE_Y_ARB, GL_VIRTUAL_PAGE_SIZE_Z_ARB].map(|p| q(c, target, fmt, p));
    assert_eq!(xyz(&mut c, GL_TEXTURE_2D, GL_RGBA8), [128, 128, 1]);
    assert_eq!(xyz(&mut c, GL_TEXTURE_2D_ARRAY, GL_R8), [256, 256, 1]);
    assert_eq!(xyz(&mut c, GL_TEXTURE_3D, GL_RGBA8), [32, 32, 16]);
    assert_eq!(xyz(&mut c, GL_TEXTURE_3D, GL_RGBA32F), [16, 16, 16]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGB8, GL_NUM_VIRTUAL_PAGE_SIZES_ARB), 0);
    assert_eq!(xyz(&mut c, GL_TEXTURE_2D, GL_RGB8), [0, 0, 0]);
}

#[test]
fn page_commitment_errors() {
    let (mut c, _a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 1, (300, 200, 1));
    assert_eq!(err_code(c.tex_page_commitment(TexRef::Bound(GL_TEXTURE_1D), 0, (0, 0, 0), (1, 1, 1), true)), GL_INVALID_ENUM);
    assert_eq!(err_code(commit(&mut c, t, 1, (0, 0, 0), (128, 128, 1), true)), GL_INVALID_VALUE, "level");
    assert_eq!(err_code(commit(&mut c, t, -1, (0, 0, 0), (128, 128, 1), true)), GL_INVALID_VALUE, "level");
    assert_eq!(err_code(commit(&mut c, t, 0, (-128, 0, 0), (128, 128, 1), true)), GL_INVALID_VALUE, "negative");
    assert_eq!(err_code(commit(&mut c, t, 0, (256, 0, 0), (128, 128, 1), true)), GL_INVALID_OPERATION, "exceeds the level");
    assert_eq!(err_code(commit(&mut c, t, 0, (64, 0, 0), (128, 128, 1), true)), GL_INVALID_VALUE, "offset");
    assert_eq!(err_code(commit(&mut c, t, 0, (0, 0, 0), (100, 128, 1), true)), GL_INVALID_OPERATION, "size");
    assert_eq!(err_code(commit(&mut c, t, 0, (0, 0, 0), (128, 128, 2), true)), GL_INVALID_OPERATION, "depth exceeds the level");
    // The partial edge page may end at the level edge.
    commit(&mut c, t, 0, (256, 128, 0), (44, 72, 1), true).unwrap();
    // Empty regions do nothing.
    commit(&mut c, t, 0, (0, 0, 0), (0, 128, 1), true).unwrap();
    // Not sparse / not immutable.
    let plain = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    assert_eq!(err_code(commit(&mut c, plain, 0, (0, 0, 0), (0, 0, 0), true)), GL_INVALID_OPERATION);
    c.tex_storage(2, TexRef::Named(plain), 1, GL_RGBA8, 4, 4, 1).unwrap();
    assert_eq!(err_code(commit(&mut c, plain, 0, (0, 0, 0), (0, 0, 0), true)), GL_INVALID_OPERATION);
    let mutable = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    set(&mut c, mutable, GL_TEXTURE_SPARSE_ARB, 1.0).unwrap();
    assert_eq!(err_code(commit(&mut c, mutable, 0, (0, 0, 0), (0, 0, 0), true)), GL_INVALID_OPERATION);
    assert_eq!(err_code(commit(&mut c, 9999, 0, (0, 0, 0), (0, 0, 0), true)), GL_INVALID_OPERATION);
    // The bound-texture form.
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.tex_page_commitment(TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (128, 128, 1), true).unwrap();
}

#[test]
fn decommitting_a_page_clears_it_in_stream_order() {
    let (mut c, a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 1, (256, 256, 1));
    let id = textures_of(&a)[0].0;
    commit(&mut c, t, 0, (0, 0, 0), (256, 256, 1), true).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(copies_into(&cmds, id).is_empty(), "committing clears nothing");
    // Decommit one page, then one that is already decommitted (nothing to clear).
    commit(&mut c, t, 0, (128, 128, 0), (128, 128, 1), false).unwrap();
    commit(&mut c, t, 0, (128, 128, 0), (128, 128, 1), false).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(copies_into(&cmds, id), vec![(0, (128, 128, 0), (128, 128, 1), 512)]);
}

#[test]
fn partial_pages_and_arrays_clear_their_own_extent() {
    let (mut c, a) = test_context();
    // 300x200 RGBA8 array of 3 layers.
    let t = sparse_tex(&mut c, GL_TEXTURE_2D_ARRAY, GL_RGBA8, 1, (300, 200, 3));
    let id = textures_of(&a)[0].0;
    commit(&mut c, t, 0, (0, 0, 0), (300, 200, 3), true).unwrap();
    commands(&mut c, &a);
    commit(&mut c, t, 0, (256, 128, 1), (44, 72, 2), false).unwrap();
    let cmds = commands(&mut c, &a);
    // One page per layer: 44x72 (176 bytes per row round up to 256).
    assert_eq!(copies_into(&cmds, id), vec![(0, (256, 128, 1), (44, 72, 1), 256), (0, (256, 128, 2), (44, 72, 1), 256)]);
}

#[test]
fn mip_tail_commits_and_clears_as_a_unit() {
    let (mut c, a) = test_context();
    // 256x256 RGBA8, 4 levels: levels 0, 1 are sparse, 2 (64x64) and 3 form the tail.
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 4, (256, 256, 1));
    let id = textures_of(&a)[0].0;
    commit(&mut c, t, 2, (0, 0, 0), (64, 64, 1), true).unwrap();
    commands(&mut c, &a);
    commit(&mut c, t, 3, (0, 0, 0), (32, 32, 1), false).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(copies_into(&cmds, id), vec![(2, (0, 0, 0), (64, 64, 1), 256), (3, (0, 0, 0), (32, 32, 1), 256)]);
}

#[test]
fn writes_to_uncommitted_pages_are_scrubbed_before_reads() {
    let (mut c, a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 1, (256, 256, 1));
    let id = textures_of(&a)[0].0;
    commit(&mut c, t, 0, (0, 0, 0), (128, 128, 1), true).unwrap();
    let mut seen = 0;
    fresh(&mut c, &a, &mut seen);
    // The upload covers committed and uncommitted pages.
    c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (256, 256, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&vec![7u8; 256 * 256 * 4])).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    assert_eq!(copies_into(&cmds, id).len(), 1, "no clear before something reads");
    let mut out = vec![0u8; 256 * 256 * 4];
    c.get_texture_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    // Uncommitted page runs: page (1,0) in the first page row, the whole second page row.
    assert_eq!(copies_into(&cmds, id), vec![(0, (128, 0, 0), (128, 128, 1), 512), (0, (0, 128, 0), (256, 128, 1), 1024)]);
    // Clean until the next write.
    c.get_texture_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut out)).unwrap();
    assert!(copies_into(&fresh(&mut c, &a, &mut seen), id).is_empty());
    // A fully committed texture needs no scrub.
    commit(&mut c, t, 0, (0, 0, 0), (256, 256, 1), true).unwrap();
    c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (1, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[1, 2, 3, 4])).unwrap();
    c.scrub_sparse();
    let cmds = fresh(&mut c, &a, &mut seen);
    assert_eq!(copies_into(&cmds, id).len(), 1, "only the upload");
}

#[test]
fn writes_through_a_view_dirty_the_root() {
    let (mut c, a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 1, (256, 256, 1));
    let id = textures_of(&a)[0].0;
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, GL_TEXTURE_2D, t, GL_RGBA8, 0, 1, 0, 1).unwrap();
    commands(&mut c, &a);
    c.tex_sub_image(2, TexRef::Named(v), 0, (0, 0, 0), (4, 4, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[1u8; 64])).unwrap();
    c.scrub_sparse();
    let cmds = commands(&mut c, &a);
    // The upload and the clears of everything uncommitted: one run per page row.
    assert_eq!(copies_into(&cmds, id).len(), 1 + 2);
}

#[test]
fn deleted_textures_are_not_scrubbed() {
    let (mut c, a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 1, (256, 256, 1));
    c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (4, 4, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&[1u8; 64])).unwrap();
    c.delete_textures(&[t]);
    c.scrub_sparse();
    let n = commands(&mut c, &a).iter().filter(|x| matches!(x, Command::CopyBufferToTexture { .. })).count();
    assert_eq!(n, 1, "only the upload");
}

#[test]
fn multisample_pages_are_not_cleared() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_2D_MULTISAMPLE, 1).unwrap()[0];
    set(&mut c, t, GL_TEXTURE_SPARSE_ARB, 1.0).unwrap();
    c.tex_storage_multisample(2, TexRef::Named(t), 4, GL_RGBA8, 256, 256, 1, true).unwrap();
    commands(&mut c, &a);
    commit(&mut c, t, 0, (0, 0, 0), (256, 256, 1), true).unwrap();
    commit(&mut c, t, 0, (0, 0, 0), (256, 256, 1), false).unwrap();
    c.scrub_sparse();
    assert!(commands(&mut c, &a).iter().all(|x| !matches!(x, Command::CopyBufferToTexture { .. })));
}

#[test]
fn depth16_partial_pages_are_cleared_by_depth_writes_not_copies() {
    let (mut c, a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_DEPTH_COMPONENT16, 1, (512, 256, 1));
    let id = textures_of(&a)[0].0;
    commit(&mut c, t, 0, (0, 0, 0), (512, 256, 1), true).unwrap();
    commands(&mut c, &a);
    commit(&mut c, t, 0, (0, 0, 0), (256, 128, 1), false).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(copies_into(&cmds, id).is_empty(), "a partial depth subresource cannot be a copy destination");
}

#[test]
fn residency_record() {
    let (mut c, a) = test_context();
    let t = sparse_tex(&mut c, GL_TEXTURE_2D, GL_RGBA8, 3, (256, 256, 1));
    assert!(c.sparse_residency_buffer(999).is_none());
    let plain = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(plain), 1, GL_RGBA8, 4, 4, 1).unwrap();
    assert!(c.sparse_residency_buffer(plain).is_none());
    let mut seen = 0;
    fresh(&mut c, &a, &mut seen);
    let b = c.sparse_residency_buffer(t).expect("a record");
    assert_eq!(c.sparse_residency_buffer(t), Some(b), "cached");
    let cmds = fresh(&mut c, &a, &mut seen);
    let ups: Vec<_> = cmds.iter().filter(|x| matches!(x, Command::CopyBufferToBuffer { dst, .. } if *dst == b)).collect();
    // 3 levels (2x2, 1x1, 1x1 pages) and one bitmap word: 8 + 12 + 1 words.
    assert_eq!(ups.len(), 1);
    assert!(matches!(ups[0], Command::CopyBufferToBuffer { size: 84, dst_offset: 0, .. }));
    // A commit refreshes the record at once (not at the next draw).
    commit(&mut c, t, 0, (128, 128, 0), (128, 128, 1), true).unwrap();
    let cmds = fresh(&mut c, &a, &mut seen);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::CopyBufferToBuffer { dst, .. } if *dst == b)).count(), 1);
    assert_eq!(c.sparse_residency_buffer(t), Some(b));
    assert!(fresh(&mut c, &a, &mut seen).is_empty());
}
