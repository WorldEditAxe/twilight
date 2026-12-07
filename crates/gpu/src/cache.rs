//! Content-keyed caches of GPU objects, shared by the contexts of one adapter. Port of `src/gl/gpu-cache.ts`
//! (`LruCache`, `GPUObjectCache`).
//!
//! Compiling WGSL into pipelines (Tint and the driver) dominates the CPU time of short-lived contexts. Contexts
//! generate the same modules (fixed-function, blit, clear and copy shaders, common GLSL programs) and pipelines
//! over and over; Dawn deduplicates identical objects only while one is still alive.
//!
//! # Ownership: leases
//!
//! The TS cache hands out garbage-collected objects. Here every object is a [`Lease`]: an `Arc` around the handle
//! that releases it (`adapter.release`) when the last clone is dropped. The cache keeps one clone per entry, so an
//! entry evicted from the (LRU bounded) cache is released as soon as no context still holds it: a context can keep
//! using the id of its lease for as long as it holds the lease, evicted or not. gl-core keeps its own per-context
//! caches (keyed by its own objects, as the TS does) holding leases, in front of this one. Leases of one cache must
//! not outlive the adapter they were created through (they hold it).
//!
//! # Keys
//!
//! Modules are keyed by WGSL source, bind group layouts by their entries, pipeline layouts by the contents of their
//! layouts, pipelines by their full descriptor (labels ignored) with the contents of the layout and modules in place
//! of their ids. All of it comes from the canonical wire encoding of the descriptors ([`crate::wire`]), so equal keys
//! mean equal words: no hash collisions. Dependencies are passed as leases (never as raw ids), which is how the cache
//! knows their contents; the id fields of the descriptors are overwritten.
//!
//! # Deviation from the TS cache
//!
//! The TS shares an object only once it is known to be valid (module: no compilation error and no device error
//! meanwhile; pipeline: an asynchronous creation of the same descriptor succeeded), so that a later context still
//! sees the validation messages of an invalid object. That needs a non-draining look at the device errors and an
//! asynchronous creation, neither of which the interface has (`take_errors` drains errors that GL contexts must
//! see), so objects are shared at once. An invalid module or pipeline therefore reports its error to the context that
//! created it only; later contexts get the same invalid object silently (their draws with it fail validation
//! as the first one's did).

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::*;

/// `TWILIGHT_PIPELINE_LOG`: a shader module that was not in the cache, and the lines in which its source differs from the previous
/// module of the same label (a game whose one program makes a thousand modules has a value that varies in the source).
fn log_module_miss(label: &str, wgsl: &str) {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TWILIGHT_PIPELINE_LOG").is_some()) {
        return;
    }
    static LAST: Mutex<Option<HashMap<String, (String, u32)>>> = Mutex::new(None);
    let mut guard = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    let Some((prev, n)) = map.get(label) else {
        map.insert(label.to_string(), (wgsl.to_string(), 1));
        return;
    };
    let n = n + 1;
    let (a, b): (Vec<&str>, Vec<&str>) = (prev.lines().collect(), wgsl.lines().collect());
    let differing: Vec<String> = (0..a.len().max(b.len()))
        .filter(|&i| a.get(i) != b.get(i))
        .map(|i| format!("line {}: `{}` -> `{}`", i + 1, a.get(i).copied().unwrap_or(""), b.get(i).copied().unwrap_or("")))
        .collect();
    let shown: Vec<&str> = differing.iter().take(4).map(|d| d.as_str()).collect();
    eprintln!("Twilight: shader module miss #{n} of `{label}` ({} KB): {} lines differ from the previous one: {}", wgsl.len() / 1024, differing.len(), shown.join(" | "));
    map.insert(label.to_string(), (wgsl.to_string(), n));
}

/// `TWILIGHT_PIPELINE_LOG`: a render pipeline that was not in the cache, and the fields in which it differs from the previous one made
/// with the same two shader modules (a game that makes a hundred pipelines of one shader pair has a draw state that varies).
fn log_render_miss(neutral: &RenderPipelineDesc, layout_key: &[u32], vertex_key: &[u32], fragment_key: &[u32]) {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TWILIGHT_PIPELINE_LOG").is_some()) {
        return;
    }
    type Last = HashMap<(Vec<u32>, Vec<u32>), (RenderPipelineDesc, Vec<u32>, u32)>;
    static LAST: Mutex<Option<Last>> = Mutex::new(None);
    let mut guard = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    let modules = (vertex_key.to_vec(), fragment_key.to_vec());
    let (count, diff) = match map.get(&modules) {
        None => (1, "first with these shader modules".to_string()),
        Some((prev, prev_layout, n)) => {
            let mut diff: Vec<String> = Vec::new();
            if prev_layout != layout_key {
                diff.push("layout".into());
            }
            if prev.vertex_buffers != neutral.vertex_buffers {
                diff.push(format!("vertex_buffers {:?} -> {:?}", prev.vertex_buffers, neutral.vertex_buffers));
            }
            if prev.targets != neutral.targets {
                diff.push(format!("targets {:?} -> {:?}", prev.targets, neutral.targets));
            }
            if prev.primitive != neutral.primitive {
                diff.push(format!("primitive {:?} -> {:?}", prev.primitive, neutral.primitive));
            }
            if prev.depth_stencil != neutral.depth_stencil {
                diff.push(format!("depth_stencil {:?} -> {:?}", prev.depth_stencil, neutral.depth_stencil));
            }
            if prev.multisample != neutral.multisample {
                diff.push(format!("multisample {:?} -> {:?}", prev.multisample, neutral.multisample));
            }
            (n + 1, format!("differs in: {}", diff.join("; ")))
        }
    };
    eprintln!("Twilight: render pipeline miss #{count} of vs#{} fs#{}: {diff}", vertex_key.first().copied().unwrap_or(0), fragment_key.first().copied().unwrap_or(0));
    map.insert(modules, (neutral.clone(), layout_key.to_vec(), count));
}

/// Limit of the module cache (`MAX_MODULES` of `gpu-cache.ts`).
pub const MAX_MODULES: usize = 1024;
/// Limit of each pipeline cache (`MAX_PIPELINES`).
pub const MAX_PIPELINES: usize = 1024;
/// Limit of each layout cache.
pub const MAX_LAYOUTS: usize = 1024;
/// Limit of the table of module sources and their ids (pipeline keys; `4 * MAX_MODULES` in the TS).
pub const MAX_SOURCE_IDS: usize = 4 * MAX_MODULES;
/// The most WGSL the cached modules may have, and the cached pipelines (each weighs the WGSL of its modules): what the GPU process
/// keeps of a module or a pipeline nobody holds any more (the compiler's program, the driver's binary) grows with its source, and a
/// thousand modules of a hundred kilobytes each kept for reuse would be gigabytes (the compiler's and the driver's share is tens of
/// times the source: a few megabytes of source kept is a few hundred megabytes of process). Objects in use are not affected: their
/// holders keep them alive, the cache only decides what is kept for a later creation of the same source.
pub const MAX_MODULE_BYTES: u64 = 4 << 20;
pub const MAX_PIPELINE_BYTES: u64 = 4 << 20;

/// A map keeping its `limit` most recently used entries (`LruCache` of `gpu-cache.ts`).
///
/// [`Lru::get`] refreshes the entry; [`Lru::insert`] makes the entry the newest and, when the map is over its
/// limit, removes the oldest one and returns it, so that the caller can release GPU objects.
///
/// A lookup only stamps the entry with the current tick (the lookups of a draw are the hot path); `order` lists the
/// entries by the tick they were last put in order, which is no later than their last use. Eviction takes the first
/// of `order`, and when the entry was used since, moves it to its last use and looks again: the first entry found
/// unused since is the one with the oldest use.
pub struct Lru<K, V> {
    limit: usize,
    /// The most total weight the entries may have (see [`Lru::insert_weighted`]).
    budget: u64,
    weight: u64,
    tick: u64,
    map: FxHashMap<K, Entry<V>>,
    /// Entries by the tick they were last put in order, oldest first.
    order: BTreeMap<u64, K>,
}

struct Entry<V> {
    value: V,
    /// Tick of the last use.
    used: u64,
    /// The tick the entry has in `order`.
    ordered: u64,
    weight: u64,
}

impl<K: Hash + Eq + Clone, V> Lru<K, V> {
    /// An empty map holding at most `limit` entries (at least 1).
    pub fn new(limit: usize) -> Self {
        Self::with_budget(limit, u64::MAX)
    }

    /// An empty map holding at most `limit` entries (at least 1) whose weights add up to at most `budget` (the newest entry
    /// stays whatever it weighs).
    pub fn with_budget(limit: usize, budget: u64) -> Self {
        Lru { limit: limit.max(1), budget, weight: 0, tick: 0, map: FxHashMap::default(), order: BTreeMap::new() }
    }

    /// The total weight of the entries.
    pub fn weight(&self) -> u64 {
        self.weight
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Whether `key` is present (does not refresh it).
    pub fn contains<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.contains_key(key)
    }

    /// The value of `key` without refreshing it.
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.get(key).map(|e| &e.value)
    }

    /// The value of `key`, which becomes the most recently used entry.
    pub fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.tick += 1;
        let entry = self.map.get_mut(key)?;
        entry.used = self.tick;
        Some(&entry.value)
    }

    /// Stores `value` as the newest entry. Returns what leaves the map: the value replaced under the same key, else
    /// the oldest entry when the map exceeds its limit.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.insert_weighted(key, value, 0).into_iter().next()
    }

    /// [`Lru::insert`] of an entry of `weight`: the entries used longest ago leave until the map is within its limit and its budget.
    /// Returns what left: the value replaced under the same key, else the evicted ones, oldest first.
    pub fn insert_weighted(&mut self, key: K, value: V, weight: u64) -> Vec<V> {
        self.tick += 1;
        let tick = self.tick;
        self.weight += weight;
        let replaced = self.map.insert(key.clone(), Entry { value, used: tick, ordered: tick, weight }).map(|old| {
            self.order.remove(&old.ordered);
            self.weight -= old.weight;
            old.value
        });
        self.order.insert(tick, key);
        if let Some(old) = replaced {
            return vec![old];
        }
        let mut out = Vec::new();
        while self.map.len() > self.limit || (self.weight > self.budget && self.map.len() > 1) {
            match self.evict_oldest() {
                Some(v) => out.push(v),
                None => break,
            }
        }
        out
    }

    /// Removes the entry used longest ago.
    fn evict_oldest(&mut self) -> Option<V> {
        loop {
            let (ordered, k) = self.order.pop_first()?;
            let used = self.map.get(&k)?.used;
            if used == ordered {
                let e = self.map.remove(&k)?;
                self.weight -= e.weight;
                return Some(e.value);
            }
            // Used since: its place is its last use.
            if let Some(e) = self.map.get_mut(&k) {
                e.ordered = used;
            }
            self.order.insert(used, k);
        }
    }

    /// Removes `key`.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let ordered = self.map.get(key)?.ordered;
        self.order.remove(&ordered);
        let e = self.map.remove(key)?;
        self.weight -= e.weight;
        Some(e.value)
    }

    /// Removes every entry, oldest first.
    pub fn drain(&mut self) -> Vec<V> {
        self.order.clear();
        self.weight = 0;
        let mut entries: Vec<Entry<V>> = std::mem::take(&mut self.map).into_values().collect();
        entries.sort_by_key(|e| e.used);
        entries.into_iter().map(|e| e.value).collect()
    }
}

/// A handle of a cacheable object kind.
pub trait CacheId: Copy + Send + Sync + 'static {
    /// The resource to release.
    fn resource(self) -> Resource;
}

macro_rules! cache_ids {
    ($($t:ident => $r:ident,)*) => {$(
        impl CacheId for $t {
            fn resource(self) -> Resource {
                Resource::$r(self)
            }
        }
    )*};
}

cache_ids! {
    ShaderModuleId => ShaderModule,
    BindGroupLayoutId => BindGroupLayout,
    PipelineLayoutId => PipelineLayout,
    RenderPipelineId => RenderPipeline,
    ComputePipelineId => ComputePipeline,
}

/// A GPU object owned by clones of an `Arc`: released when the last one is dropped (see the module documentation).
pub struct Lease<I: CacheId> {
    adapter: SharedAdapter,
    id: I,
    /// The content key of modules (a unique number), bind group layouts and pipeline layouts (their contents);
    /// empty for pipelines.
    key: Arc<[u32]>,
    /// The bytes of WGSL of a module, or of the modules of a pipeline (see [`MAX_MODULE_BYTES`]); 0 for layouts.
    weight: u64,
    /// The WGSL of a module (None for the other objects).
    source: Option<Arc<str>>,
}

impl<I: CacheId> Lease<I> {
    /// The handle. Valid while the lease (or a clone of its `Arc`) is alive.
    pub fn id(&self) -> I {
        self.id
    }

    /// The WGSL a module was made from (None for the other objects).
    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }
}

impl<I: CacheId> Drop for Lease<I> {
    fn drop(&mut self) {
        self.adapter.release(self.id.resource());
    }
}

impl<I: CacheId + std::fmt::Debug> std::fmt::Debug for Lease<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lease({:?})", self.id)
    }
}

pub type ModuleRef = Arc<Lease<ShaderModuleId>>;
pub type BindGroupLayoutRef = Arc<Lease<BindGroupLayoutId>>;
pub type PipelineLayoutRef = Arc<Lease<PipelineLayoutId>>;
pub type RenderPipelineRef = Arc<Lease<RenderPipelineId>>;
pub type ComputePipelineRef = Arc<Lease<ComputePipelineId>>;

/// Hit and miss counters (`GPUObjectCacheStats`; there is no `rejected`, see the module documentation).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CacheStats {
    pub module_hits: u64,
    pub module_misses: u64,
    pub layout_hits: u64,
    pub layout_misses: u64,
    pub pipeline_hits: u64,
    pub pipeline_misses: u64,
}

/// Entries per cache.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CacheSizes {
    pub modules: usize,
    pub bind_group_layouts: usize,
    pub pipeline_layouts: usize,
    pub render_pipelines: usize,
    pub compute_pipelines: usize,
}

struct State {
    modules: Lru<Arc<str>, ModuleRef>,
    /// Ids of module sources (pipeline keys): an evicted id only causes misses.
    source_ids: Lru<Arc<str>, u64>,
    next_source_id: u64,
    bgls: Lru<Arc<[u32]>, BindGroupLayoutRef>,
    pipeline_layouts: Lru<Arc<[u32]>, PipelineLayoutRef>,
    render: Lru<Arc<[u32]>, RenderPipelineRef>,
    compute: Lru<Arc<[u32]>, ComputePipelineRef>,
    stats: CacheStats,
}

/// Device-wide caches of shader modules, layouts and pipelines, shared by the contexts of one adapter
/// (`Arc<ObjectCache>`; the platform layer creates one per adapter). Thread-safe: one internal lock, held while
/// objects are created (the adapter serializes its calls anyway).
pub struct ObjectCache {
    state: Mutex<State>,
}

impl Default for ObjectCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Words of `f`'s encoding.
fn words(f: impl FnOnce(&mut WireWriter)) -> Vec<u32> {
    let mut w = WireWriter::new();
    f(&mut w);
    w.words
}

impl ObjectCache {
    pub fn new() -> Self {
        ObjectCache {
            state: Mutex::new(State {
                modules: Lru::with_budget(MAX_MODULES, MAX_MODULE_BYTES),
                source_ids: Lru::with_budget(MAX_SOURCE_IDS, 4 * MAX_MODULE_BYTES),
                next_source_id: 1,
                bgls: Lru::new(MAX_LAYOUTS),
                pipeline_layouts: Lru::new(MAX_LAYOUTS),
                render: Lru::with_budget(MAX_PIPELINES, MAX_PIPELINE_BYTES),
                compute: Lru::with_budget(MAX_PIPELINES, MAX_PIPELINE_BYTES),
                stats: CacheStats::default(),
            }),
        }
    }

    fn st(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Hit and miss counters.
    pub fn stats(&self) -> CacheStats {
        self.st().stats
    }

    /// Entries per cache.
    pub fn sizes(&self) -> CacheSizes {
        let s = self.st();
        CacheSizes {
            modules: s.modules.len(),
            bind_group_layouts: s.bgls.len(),
            pipeline_layouts: s.pipeline_layouts.len(),
            render_pipelines: s.render.len(),
            compute_pipelines: s.compute.len(),
        }
    }

    /// Drops every entry (objects still held by leases stay alive until those are dropped).
    pub fn clear(&self) {
        let mut s = self.st();
        s.modules.drain();
        s.source_ids.drain();
        s.bgls.drain();
        s.pipeline_layouts.drain();
        s.render.drain();
        s.compute.drain();
    }

    /// The module of `desc.wgsl` (the label is ignored: the first creator's label stays on the shared module).
    pub fn shader_module(&self, a: &SharedAdapter, desc: &ShaderModuleDesc) -> ModuleRef {
        let mut s = self.st();
        if let Some(m) = s.modules.get(desc.wgsl.as_str()) {
            let m = m.clone();
            s.stats.module_hits += 1;
            return m;
        }
        s.stats.module_misses += 1;
        log_module_miss(&desc.label, &desc.wgsl);
        let code: Arc<str> = Arc::from(desc.wgsl.as_str());
        // Pipelines are keyed by module source (they are verified on their own).
        let uid = match s.source_ids.get(&*code) {
            Some(id) => *id,
            None => {
                let id = s.next_source_id;
                s.next_source_id += 1;
                s.source_ids.insert_weighted(code.clone(), id, code.len() as u64);
                id
            }
        };
        let weight = code.len() as u64;
        let m = Arc::new(Lease { adapter: a.clone(), id: a.create_shader_module(desc), key: Arc::from([uid as u32, (uid >> 32) as u32]), weight, source: Some(code.clone()) });
        s.modules.insert_weighted(code, m.clone(), weight);
        m
    }

    /// The bind group layout with these entries.
    pub fn bind_group_layout(&self, a: &SharedAdapter, desc: &BindGroupLayoutDesc) -> BindGroupLayoutRef {
        let key: Arc<[u32]> = words(|w| encode_bind_group_layout_desc(w, desc)).into();
        let mut s = self.st();
        if let Some(l) = s.bgls.get(&*key) {
            let l = l.clone();
            s.stats.layout_hits += 1;
            return l;
        }
        s.stats.layout_misses += 1;
        let l = Arc::new(Lease { adapter: a.clone(), id: a.create_bind_group_layout(desc), key: key.clone(), weight: 0, source: None });
        s.bgls.insert(key, l.clone());
        l
    }

    /// The pipeline layout made of `layouts` (explicit layouts with equal entries are interchangeable in WebGPU, so
    /// the key is the entries of each bind group layout, in order).
    pub fn pipeline_layout(&self, a: &SharedAdapter, layouts: &[BindGroupLayoutRef]) -> PipelineLayoutRef {
        let mut key: Vec<u32> = vec![layouts.len() as u32];
        for l in layouts {
            key.push(l.key.len() as u32);
            key.extend_from_slice(&l.key);
        }
        let key: Arc<[u32]> = key.into();
        let mut s = self.st();
        if let Some(l) = s.pipeline_layouts.get(&*key) {
            let l = l.clone();
            s.stats.layout_hits += 1;
            return l;
        }
        s.stats.layout_misses += 1;
        let desc = PipelineLayoutDesc { bind_group_layouts: layouts.iter().map(|l| l.id).collect() };
        let l = Arc::new(Lease { adapter: a.clone(), id: a.create_pipeline_layout(&desc), key: key.clone(), weight: 0, source: None });
        s.pipeline_layouts.insert(key, l.clone());
        l
    }

    /// The render pipeline of `desc` made with `layout` and the modules (the `layout` and `module` ids of `desc` are
    /// replaced by theirs; the label is ignored for the lookup and used by the first creator).
    pub fn render_pipeline(
        &self,
        a: &SharedAdapter,
        desc: &RenderPipelineDesc,
        layout: &PipelineLayoutRef,
        vertex: &ModuleRef,
        fragment: Option<&ModuleRef>,
    ) -> RenderPipelineRef {
        let mut d = desc.clone();
        d.layout = layout.id;
        d.vertex.module = vertex.id;
        if let (Some(f), Some(m)) = (d.fragment.as_mut(), fragment) {
            f.module = m.id;
        }
        let mut neutral = d.clone();
        neutral.label = String::new();
        neutral.layout = PipelineLayoutId(0);
        neutral.vertex.module = ShaderModuleId(0);
        if let Some(f) = neutral.fragment.as_mut() {
            f.module = ShaderModuleId(0);
        }
        let fragment_key = fragment.map_or(&[0, 0][..], |m| &m.key[..]);
        let key: Arc<[u32]> = {
            let mut k = words(|w| encode_render_pipeline_desc(w, &neutral));
            k.extend_from_slice(&layout.key);
            k.extend_from_slice(&vertex.key);
            k.extend_from_slice(fragment_key);
            k.into()
        };
        let mut s = self.st();
        if let Some(p) = s.render.get(&*key) {
            let p = p.clone();
            s.stats.pipeline_hits += 1;
            return p;
        }
        s.stats.pipeline_misses += 1;
        log_render_miss(&neutral, &layout.key, &vertex.key, fragment_key);
        let weight = vertex.weight + fragment.map_or(0, |f| f.weight);
        let p = Arc::new(Lease { adapter: a.clone(), id: a.create_render_pipeline(&d), key: Arc::from([]), weight, source: None });
        s.render.insert_weighted(key, p.clone(), weight);
        p
    }

    /// The compute pipeline of `desc` made with `layout` and `module` (their ids replace those of `desc`).
    pub fn compute_pipeline(
        &self,
        a: &SharedAdapter,
        desc: &ComputePipelineDesc,
        layout: &PipelineLayoutRef,
        module: &ModuleRef,
    ) -> ComputePipelineRef {
        let mut d = desc.clone();
        d.layout = layout.id;
        d.compute.module = module.id;
        let key: Arc<[u32]> = {
            let mut k = words(|w| {
                // Entry point only: label and ids come from the leases.
                w.str(&d.compute.entry_point);
            });
            k.extend_from_slice(&layout.key);
            k.extend_from_slice(&module.key);
            k.into()
        };
        let mut s = self.st();
        if let Some(p) = s.compute.get(&*key) {
            let p = p.clone();
            s.stats.pipeline_hits += 1;
            return p;
        }
        s.stats.pipeline_misses += 1;
        let weight = module.weight;
        let p = Arc::new(Lease { adapter: a.clone(), id: a.create_compute_pipeline(&d), key: Arc::from([]), weight, source: None });
        s.compute.insert_weighted(key, p.clone(), weight);
        p
    }
}

#[cfg(test)]
mod tests;
