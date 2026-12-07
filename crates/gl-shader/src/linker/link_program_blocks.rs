//! Interface blocks and atomic counters of a program. Part of `src/glsl/linker/link-program.ts` (`linkProgram`,
//! "-- blocks" and "-- atomic counters").
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::IndexMap;
use regex::Regex;

use crate::linker::io::{enumerate_leaves, gl_type_enum, Leaf, LinkError};
use crate::linker::types::*;
use crate::translator::stage_types::BlockKind;
use crate::translator::{ShaderStage, TranslatedStage};
use crate::types::{has_row_major, type_name, BlockLayout, GType};

/// `(\[\d+\])+$` (trailing array subscripts).
static TRAILING_DIMS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\[\d+\])+$").unwrap());
static ANY_DIM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\d+\]").unwrap());
static INDEXED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[[1-9]\d*\]|\]\[").unwrap());
static DIM_NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[(\d+)\]").unwrap());

/// `TRAILING_DIMS.replace(s, "")`: the dimensions are at the end of `s`, so there is nothing to find unless it ends in `]`.
fn without_trailing_dims(s: &str) -> std::borrow::Cow<'_, str> {
    if s.ends_with(']') {
        TRAILING_DIMS.replace(s, "")
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// Declared layout qualifier / row_major of each program block (ESSL: all declarations agree).
struct PbMeta {
    layout_name: Option<String>,
    row_major: bool,
}

/// Program uniform / storage blocks (merged by name over the stages) and the block members as uniforms.
pub(crate) fn link_blocks(
    list: &[Rc<TranslatedStage>],
    by_name: &IndexMap<String, usize>,
    uniforms: &mut Vec<UniformInfo>,
) -> Result<(Vec<ProgramBlock>, Vec<ProgramBlock>), LinkError> {
    let mut uniform_blocks: Vec<ProgramBlock> = Vec::new();
    let mut storage_blocks: Vec<ProgramBlock> = Vec::new();
    let mut ubo_meta: Vec<PbMeta> = Vec::new();
    let mut ssbo_meta: Vec<PbMeta> = Vec::new();
    let mut block_binding: IndexMap<String, Option<i64>> = IndexMap::new();
    let mut instanced: IndexMap<String, bool> = IndexMap::new();
    // Members of blocks without an instance name (the global namespace): the block declaring each.
    let mut anon_members: IndexMap<String, String> = IndexMap::new();
    for st in list {
        for br in &st.blocks {
            let b = br.borrow();
            let is_ubo = b.kind == BlockKind::Ubo;
            // Matching blocks must agree on having an instance name; members of blocks without one share
            // the global namespace with default-block uniforms.
            let key = format!("{}:{}", b.kind.as_str(), b.block_name);
            if let Some(&prev) = instanced.get(&key) {
                if prev != !b.instance_name.is_empty() {
                    return Err(LinkError::new(format!("block '{}' is declared with and without an instance name", b.block_name)));
                }
            }
            instanced.insert(key.clone(), !b.instance_name.is_empty());
            // SPIR-V modules have no meaningful names (blocks match by binding, members may be unnamed), and the
            // elements of one block array declare the same members.
            if b.instance_name.is_empty() && !st.spirv {
                let decl_key = without_trailing_dims(&key).into_owned();
                for m in &b.members {
                    if by_name.contains_key(&m.name) {
                        return Err(LinkError::new(format!("'{}' is declared both as a uniform and as a member of block '{}'", m.name, b.block_name)));
                    }
                    if let Some(other) = anon_members.get(&m.name) {
                        if *other != decl_key {
                            return Err(LinkError::new(format!(
                                "'{}' is a member of two blocks without instance names ('{}' and '{}')",
                                m.name,
                                other.split(':').nth(1).unwrap_or(""),
                                b.block_name
                            )));
                        }
                    }
                    anon_members.insert(m.name.clone(), decl_key.clone());
                }
            }
            let (arr, meta) = if is_ubo { (&mut uniform_blocks, &mut ubo_meta) } else { (&mut storage_blocks, &mut ssbo_meta) };
            let bkey = format!("{}:{}", if is_ubo { 'u' } else { 's' }, b.block_name);
            let pbi = match arr.iter().position(|x| x.name == b.block_name) {
                None => {
                    arr.push(ProgramBlock {
                        kind: b.kind, name: b.block_name.clone(), size: b.size, binding: b.binding.unwrap_or(0), members: b.members.clone(), layout: b.layout,
                        vars: Vec::new(), uniform_indices: Vec::new(), data_size: b.data_size,
                    });
                    meta.push(PbMeta { layout_name: b.layout_name.clone(), row_major: b.row_major });
                    arr.len() - 1
                }
                Some(i) => {
                    let pb = &arr[i];
                    let differs = pb.size != b.size
                        || pb.members.len() != b.members.len()
                        || pb.members.iter().zip(&b.members).any(|(m, n)| {
                            m.name != n.name || m.offset != n.offset || type_name(&m.ty) != type_name(&n.ty) || has_row_major(&m.ty) != has_row_major(&n.ty)
                        });
                    let cur = block_binding.get(&bkey).copied();
                    if differs {
                        return Err(LinkError::new(format!("block '{}' is declared differently in different stages", b.block_name)));
                    } else if b.binding.is_some() && cur != Some(None) && cur != Some(b.binding) {
                        return Err(LinkError::new(format!("block '{}' has different bindings in different stages", b.block_name)));
                    } else if st.es_version != 0
                        && ((b.layout_name.is_some() && meta[i].layout_name.is_some() && meta[i].layout_name != b.layout_name) || meta[i].row_major != b.row_major)
                    {
                        // ESSL 3.00 section 4.3.7: matching blocks have the same layout qualifiers.
                        return Err(LinkError::new(format!("block '{}' is declared with different layout qualifiers in different stages", b.block_name)));
                    } else if st.es_version == 300 && !st.es_only && pb.members.iter().enumerate().any(|(k, m)| m.precision != b.members.get(k).and_then(|x| x.precision.clone())) {
                        // WebGL 2 (ESSL 3.00): matching block members must have the same precision. (Native OpenGL ES does not
                        // require it: KHR-GLES3 uniform_block.common.precision_matching; ESSL 3.10 dropped the rule.)
                        return Err(LinkError::new(format!("block '{}' members are declared with different precisions in different stages", b.block_name)));
                    }
                    i
                }
            };
            if !block_binding.contains_key(&bkey) || (block_binding.get(&bkey) == Some(&None) && b.binding.is_some()) {
                block_binding.insert(bkey, b.binding);
                if let Some(bd) = b.binding {
                    arr[pbi].binding = bd;
                }
            }
            arr[pbi].vars.push(BlockVar {
                stage: st.stage,
                wgsl_var: b.wgsl_var.clone(),
                writable: b.kind == BlockKind::Ssbo && !b.readonly && (b.written || st.stage != ShaderStage::Vertex),
            });
        }
    }
    // Block members as uniforms (UBOs).
    for bi in 0..uniform_blocks.len() {
        // Members of a block array are active uniforms once (GL 4.6 section 7.3.1.1): elements after the first
        // share the first element's.
        let name = uniform_blocks[bi].name.clone();
        let first = if name.contains(']') && INDEXED.is_match(&name) {
            let target = ANY_DIM.replace_all(&name, "[0]").into_owned();
            uniform_blocks.iter().position(|x| x.name == target)
        } else {
            None
        };
        if let Some(f) = first {
            if f != bi {
                let idx = uniform_blocks[f].uniform_indices.clone();
                uniform_blocks[bi].uniform_indices.extend(idx);
                continue;
            }
        }
        let inst = list.iter().flat_map(|s| s.blocks.iter()).find(|b| b.borrow().block_name == name).map(|b| !b.borrow().instance_name.is_empty());
        let prefix = if inst == Some(true) { format!("{}.", without_trailing_dims(&name)) } else { String::new() };
        let members = uniform_blocks[bi].members.clone();
        for m in &members {
            let mut leaves: Vec<Leaf> = Vec::new();
            enumerate_leaves(&format!("{prefix}{}", m.name), &m.ty, m.offset, BlockLayout::Std140, &mut leaves)?;
            for leaf in leaves {
                uniform_blocks[bi].uniform_indices.push(uniforms.len() as i64);
                uniforms.push(UniformInfo {
                    name: leaf.name, gl_type: gl_type_enum(&leaf.ty), ty: leaf.ty, size: leaf.size, offset: leaf.offset, array_stride: leaf.array_stride,
                    matrix_stride: leaf.matrix_stride, block_index: bi as i64, location: -1, sampler_index: None, image_index: None, atomic_counter_binding: None,
                    builtin: false, half_as_float: false,
                });
            }
        }
    }

    // A block array declared in several stages has the same size everywhere (GLSL 4.60 section 4.3.9).
    for kind in [BlockKind::Ubo, BlockKind::Ssbo] {
        let mut sizes: IndexMap<String, String> = IndexMap::new();
        for st in list {
            let mut counts: IndexMap<String, Vec<i64>> = IndexMap::new();
            for b in &st.blocks {
                let b = b.borrow();
                if b.kind != kind {
                    continue;
                }
                let base = without_trailing_dims(&b.block_name).into_owned();
                let dims = counts.entry(base.clone()).or_default();
                // (A block name without dimensions has no subscripts to read.)
                let subscripts = &b.block_name[base.len()..];
                if !subscripts.is_empty() {
                    for (k, m) in DIM_NUM.captures_iter(subscripts).enumerate() {
                        let v: i64 = m[1].parse().unwrap_or(i64::MAX - 1);
                        if k >= dims.len() {
                            dims.resize(k + 1, 0);
                        }
                        dims[k] = dims[k].max(v + 1);
                    }
                }
            }
            for (base, dims) in counts {
                let joined = dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                if let Some(prev) = sizes.get(&base) {
                    if *prev != joined {
                        return Err(LinkError::new(format!("block '{base}' is declared with different array sizes in different stages")));
                    }
                }
                sizes.insert(base, joined);
            }
        }
    }
    Ok((uniform_blocks, storage_blocks))
}

/// Atomic counter buffers (merged by binding); the counters are active uniforms without locations.
pub(crate) fn link_atomic_counters(
    list: &[Rc<TranslatedStage>],
    by_name: &IndexMap<String, usize>,
    uniforms: &mut Vec<UniformInfo>,
) -> Result<Vec<AtomicCounterBuffer>, LinkError> {
    let mut ac_map: IndexMap<i64, AtomicCounterBuffer> = IndexMap::new();
    // name -> (binding, offset, arraySize)
    let mut ac_seen: IndexMap<String, (i64, i64, i64)> = IndexMap::new();
    for st in list {
        for ac in &st.atomic_counters {
            let ac = ac.borrow();
            let e = ac_map.entry(ac.binding).or_insert_with(|| AtomicCounterBuffer { binding: ac.binding, vars: Vec::new(), data_size: 4 });
            e.vars.push(StageVar { stage: st.stage, wgsl_var: ac.wgsl_var.clone() });
            if let Some(ds) = ac.data_size.filter(|d| *d != 0) {
                e.data_size = e.data_size.max(ds);
            }
            // Atomic counters are active uniforms without locations (GL 4.6 7.3.1).
            for c in ac.counters.iter().flatten() {
                e.data_size = e.data_size.max(c.offset + 4 * c.array_size.max(1));
                // A uniform of the same name in another stage has a different type (GLSL 4.60 section 4.3.5).
                if by_name.contains_key(&c.name) {
                    return Err(LinkError::new(format!("uniform '{}' has different types in different stages", c.name)));
                }
                if let Some(seen) = ac_seen.get(&c.name) {
                    // GLSL 4.60 section 4.4.6.1: a counter declared in several stages has the same binding and offset everywhere.
                    if seen.0 != ac.binding || seen.1 != c.offset || seen.2 != c.array_size {
                        return Err(LinkError::new(format!("atomic counter '{}' has different bindings, offsets or sizes in different stages", c.name)));
                    }
                    continue;
                }
                // Distinct counters of a binding (declared by different stages) may not overlap (piglit multiple-defs).
                let end = c.offset + 4 * c.array_size.max(1);
                for (n, o) in &ac_seen {
                    if o.0 == ac.binding && c.offset < o.1 + 4 * o.2.max(1) && o.1 < end {
                        return Err(LinkError::new(format!("atomic counters '{}' and '{}' overlap at binding {}", n, c.name, ac.binding)));
                    }
                }
                ac_seen.insert(c.name.clone(), (ac.binding, c.offset, c.array_size));
                let mk = |name: String, size: i64, offset: i64, array_stride: i64| UniformInfo {
                    name, ty: GType::AtomicUint, gl_type: 0x92DB, size, offset, array_stride, matrix_stride: 0, block_index: -1, location: -1,
                    sampler_index: None, image_index: None, atomic_counter_binding: Some(ac.binding), builtin: false, half_as_float: false,
                };
                if let Some(dims) = &c.dims {
                    // Arrays of arrays: one active uniform per innermost array (GL 4.6 section 7.3.1.1), name[i][j]...[0].
                    let inner = dims.last().copied().unwrap_or(0);
                    let outer = &dims[..dims.len().saturating_sub(1)];
                    let count: i64 = outer.iter().product();
                    for f in 0..count {
                        let mut rest = f;
                        let mut suffix = String::new();
                        for d in (0..outer.len()).rev() {
                            suffix = format!("[{}]{}", rest % outer[d], suffix);
                            rest /= outer[d];
                        }
                        uniforms.push(mk(format!("{}{}[0]", c.name, suffix), inner, c.offset + 4 * inner * f, 4));
                    }
                    continue;
                }
                uniforms.push(mk(
                    if c.array_size != 0 { format!("{}[0]", c.name) } else { c.name.clone() },
                    c.array_size.max(1),
                    c.offset,
                    if c.array_size != 0 { 4 } else { 0 },
                ));
            }
        }
    }
    Ok(ac_map.into_values().collect())
}
