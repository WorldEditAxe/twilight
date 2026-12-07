//! Descriptor heaps in the executor: the heaps bound, and the set a pipeline for a heap reads from them and from the push data
//! (see [`crate::heap`]).

use super::*;
use crate::descriptor::Descriptor;
use crate::heap::{Fetched, HeapBind, Memory};
use crate::pipeline::PipelineLayout;

/// The set of a plan and what it was read from.
pub(super) struct HeapSet {
    set: Arc<DescriptorSet>,
    raw: Vec<Vec<Fetched>>,
}

/// The memory a plan is read from, as the commands before the draw left it.
struct HeapMemory<'e, 'a> {
    exec: &'e mut Exec<'a>,
}

impl HeapMemory<'_, '_> {
    fn heap(&mut self, heap: Option<HeapBind>, offset: u64, len: u64) -> Vec<u8> {
        let mut bytes = match heap {
            Some(h) if offset < h.size => self.exec.buffer_contents(&h.buffer, h.offset + offset, len.min(h.size - offset)),
            _ => Vec::new(),
        };
        bytes.resize(len as usize, 0);
        bytes
    }
}

impl Memory for HeapMemory<'_, '_> {
    fn resource_heap(&mut self, offset: u64, len: u64) -> Vec<u8> {
        let heap = self.exec.heap_resource.clone();
        self.heap(heap, offset, len)
    }

    fn sampler_heap(&mut self, offset: u64, len: u64) -> Vec<u8> {
        let heap = self.exec.heap_sampler.clone();
        self.heap(heap, offset, len)
    }

    fn resource_heap_at(&self, offset: u64) -> Option<(u64, u64)> {
        let h = self.exec.heap_resource.as_ref()?;
        (offset < h.size).then(|| (h.address + offset, h.size - offset))
    }

    fn push(&self, bank: u32, offset: u32, len: u32) -> Vec<u8> {
        let mut out = vec![0u8; len as usize];
        let o = offset as usize;
        let push = match bank as usize {
            0 => Some(&self.exec.push),
            b => self.exec.push_banks.get(b - 1),
        };
        if let Some(push) = push.filter(|p| o < p.len()) {
            let n = out.len().min(push.len() - o);
            out[..n].copy_from_slice(&push[o..o + n]);
        }
        out
    }

    fn device(&mut self, address: u64, len: u64) -> Vec<u8> {
        match self.exec.dev.resolve_address(address, len) {
            Some((buffer, offset)) => {
                let mut bytes = self.exec.buffer_contents(&buffer, offset, len.min(buffer.size.saturating_sub(offset)));
                bytes.resize(len as usize, 0);
                bytes
            }
            None => vec![0; len as usize],
        }
    }
}

impl Exec<'_> {
    /// `pipe`, or the pipeline of its shaders whose unbounded arrays of descriptors are as long as the heaps hold descriptors for (see
    /// [`crate::heap::array_extents`]), as the heaps are now: a mapping gives such an array the bindings it spans, which is one for a
    /// mapping of an array in the heap.
    pub(super) fn with_heap_arrays(&mut self, pipe: Arc<Pipeline>) -> Arc<Pipeline> {
        if !pipe.keeps_heap_arrays() {
            return pipe;
        }
        let (Some(plan), Some(set_layout)) = (pipe.layout.heap.clone(), pipe.layout.sets.first().cloned()) else { return pipe };
        let extents = crate::heap::array_extents(&mut HeapMemory { exec: self }, &plan, &set_layout);
        if extents.is_empty() {
            return pipe;
        }
        pipe.heap_array_variant(&extents).unwrap_or(pipe)
    }

    /// Binds the set of a pipeline for a descriptor heap, made from the heaps and the push data as they are now, ahead of a draw or a
    /// dispatch (the heaps may have been written by the commands before).
    pub(super) fn resolve_heap(&mut self, layout: &Arc<PipelineLayout>, bp: usize) {
        let (Some(plan), Some(set_layout)) = (layout.heap.clone(), layout.sets.first().cloned()) else { return };
        let mut fetched: Vec<Vec<Fetched>> = Vec::with_capacity(set_layout.bindings.len());
        {
            let mut mem = HeapMemory { exec: self };
            for lb in &set_layout.bindings {
                let Some(b) = plan.binding(lb.binding) else {
                    fetched.push(Vec::new());
                    continue;
                };
                let n = if lb.ty == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK { 1 } else { lb.count };
                fetched.push((0..n).map(|e| crate::heap::fetch(&mut mem, b, lb, e)).collect());
            }
        }
        if std::env::var_os("VK_TWILIGHT_HEAP_TRACE").is_some() {
            for (lb, f) in set_layout.bindings.iter().zip(&fetched) {
                for (element, f) in f.iter().enumerate() {
                    diag(&format!("heap: binding {} ({:#x}) element {element}: main {:02x?} sampler {:02x?} inline {:?}", lb.binding, lb.ty, &f.main[..f.main.len().min(24)], &f.sampler[..f.sampler.len().min(24)], f.inline));
                }
            }
        }
        let dev = self.dev;
        let entry = self.heap_sets.entry(plan.id).or_insert_with(|| HeapSet { set: DescriptorSet::new(dev, &set_layout), raw: Vec::new() });
        if entry.raw != fetched {
            let mut data = lock(&entry.set.data);
            let mut changed = false;
            let mut retired = Vec::new();
            for (bi, lb) in set_layout.bindings.iter().enumerate() {
                for (element, f) in fetched[bi].iter().enumerate() {
                    if entry.raw.get(bi).and_then(|r| r.get(element)) == Some(f) {
                        continue;
                    }
                    let descriptor = match &f.inline {
                        Some(bytes) => Descriptor::Inline(bytes.clone()),
                        None => {
                            let chunk = (!f.main.is_empty()).then_some(&f.main[..]);
                            let sampler = (!f.sampler.is_empty()).then_some(&f.sampler[..]);
                            crate::descbuf::decode_heap_element(dev, lb, element, chunk, sampler)
                        }
                    };
                    if let Some(slot) = data.slots[bi].get_mut(element) {
                        let old = std::mem::replace(slot, descriptor);
                        // (The mirror of a texel buffer view goes with the view.)
                        if matches!(old, Descriptor::TexelBuffer(_)) {
                            retired.push(old);
                        }
                        changed = true;
                    }
                }
            }
            if changed {
                data.version += 1;
            }
            drop(data);
            entry.raw = fetched;
            self.heap_retired.extend(retired);
        }
        let set = self.heap_sets[&plan.id].set.clone();
        if self.sets[bp].is_empty() {
            self.sets[bp].resize_with(1, || None);
        }
        self.sets[bp][0] = Some(BoundSet { set, dynamic: Vec::new() });
    }
}
