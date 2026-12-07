//! Query object commands: `glGenQueries` .. `glEndConditionalRender`. Ports `src/gl/queries/queries.ts`.

use super::{is_occlusion_target, query_key, GpuRead, PendingCount};
use super::{IdleTime, Pending, Query};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::xfb::MAX_VERTEX_STREAMS;
use crate::{Context, GlError, GlResult};

use gpu::ReadSource;

/// The storage representation required by a query-result API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryBufferResultType {
    Signed32,
    Unsigned32,
    Signed64,
    Unsigned64,
}

impl QueryBufferResultType {
    fn bytes(self) -> u64 {
        match self {
            Self::Signed32 | Self::Unsigned32 => 4,
            Self::Signed64 | Self::Unsigned64 => 8,
        }
    }

    fn encode(self, value: u64) -> Vec<u8> {
        match self {
            Self::Signed32 => (value.min(i32::MAX as u64) as i32).to_le_bytes().to_vec(),
            Self::Unsigned32 => (value.min(u32::MAX as u64) as u32).to_le_bytes().to_vec(),
            Self::Signed64 => (value.min(i64::MAX as u64) as i64).to_le_bytes().to_vec(),
            Self::Unsigned64 => value.to_le_bytes().to_vec(),
        }
    }
}

/// The pipeline statistics targets (ARB_pipeline_statistics_query).
const PIPELINE_STATISTICS_TARGETS: [GLenum; 11] = [
    GL_VERTICES_SUBMITTED,
    GL_PRIMITIVES_SUBMITTED,
    GL_VERTEX_SHADER_INVOCATIONS,
    GL_TESS_CONTROL_SHADER_PATCHES,
    GL_TESS_EVALUATION_SHADER_INVOCATIONS,
    GL_GEOMETRY_SHADER_INVOCATIONS,
    GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED,
    GL_FRAGMENT_SHADER_INVOCATIONS,
    GL_COMPUTE_SHADER_INVOCATIONS,
    GL_CLIPPING_INPUT_PRIMITIVES,
    GL_CLIPPING_OUTPUT_PRIMITIVES,
];

/// Query targets of `glBeginQuery` (GL 4.6 section 4.2).
pub fn is_query_target(target: GLenum) -> bool {
    matches!(
        target,
        GL_SAMPLES_PASSED
            | GL_ANY_SAMPLES_PASSED
            | GL_ANY_SAMPLES_PASSED_CONSERVATIVE
            | GL_PRIMITIVES_GENERATED
            | GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN
            | GL_TIME_ELAPSED
            | GL_TRANSFORM_FEEDBACK_OVERFLOW
            | GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW
    ) || PIPELINE_STATISTICS_TARGETS.contains(&target)
}

/// The targets that take a vertex stream index.
fn is_indexed_target(target: GLenum) -> bool {
    matches!(target, GL_PRIMITIVES_GENERATED | GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN | GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW)
}

fn index_limit(target: GLenum) -> u32 {
    if is_indexed_target(target) {
        MAX_VERTEX_STREAMS
    } else {
        1
    }
}

/// The pnames of `glGetQueryObject*` / `glGetQueryBufferObject*`.
fn is_object_pname(pname: GLenum) -> bool {
    matches!(pname, GL_QUERY_RESULT_AVAILABLE | GL_QUERY_RESULT | GL_QUERY_RESULT_NO_WAIT | GL_QUERY_TARGET)
}

const CONDITIONAL_MODES: [GLenum; 8] = [
    GL_QUERY_WAIT,
    GL_QUERY_NO_WAIT,
    GL_QUERY_BY_REGION_WAIT,
    GL_QUERY_BY_REGION_NO_WAIT,
    GL_QUERY_WAIT_INVERTED,
    GL_QUERY_NO_WAIT_INVERTED,
    GL_QUERY_BY_REGION_WAIT_INVERTED,
    GL_QUERY_BY_REGION_NO_WAIT_INVERTED,
];

impl Context {
    /// `glGenQueries`.
    pub fn gen_queries(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glGenQueries: n < 0"))?;
        let names = self.queries.objects.gen_names(n);
        for &name in &names {
            self.queries.objects.insert(name, Query::new());
        }
        Ok(names)
    }

    /// `glCreateQueries`.
    pub fn create_queries(&mut self, target: GLenum, n: i32) -> GlResult<Vec<u32>> {
        if !is_query_target(target) && target != GL_TIMESTAMP {
            return Err(GlError::invalid_enum("glCreateQueries: invalid target"));
        }
        if n < 0 {
            return Err(GlError::invalid_value("glCreateQueries: n < 0"));
        }
        let names = self.gen_queries(n)?;
        for &name in &names {
            if let Some(q) = self.queries.objects.get_mut(name) {
                q.target = target;
                q.ever_bound = true;
                // A new query object holds the (available) result 0.
                q.available = true;
            }
        }
        Ok(names)
    }

    /// `glDeleteQueries`.
    pub fn delete_queries(&mut self, names: &[u32]) {
        for &name in names {
            let Some(q) = self.queries.objects.get(name) else { continue };
            let key = query_key(q.target, q.index);
            if q.active && self.queries.active.get(&key) == Some(&name) {
                self.queries.active.remove(&key);
            }
            self.release_pending(name);
            if let Some(q) = self.queries.objects.remove(name) {
                if let Some(b) = q.stat_buffer {
                    self.stream.release_after_submit(gpu::Resource::Buffer(b));
                }
            }
        }
    }

    /// `glIsQuery`.
    pub fn is_query(&self, name: u32) -> bool {
        self.queries.objects.get(name).is_some_and(|q| q.ever_bound)
    }

    /// `glBeginQuery` / `glBeginQueryIndexed` (GL 4.6 section 4.2). Queries on vertex streams 1-3 never count
    /// anything: only stream 0 is rasterized and geometry shader output on other streams is dropped.
    pub fn begin_query(&mut self, target: GLenum, index: u32, id: u32, cmd: &str) -> GlResult<()> {
        if !is_query_target(target) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:x}")));
        }
        if index >= index_limit(target) {
            let what = if is_indexed_target(target) { "GL_MAX_VERTEX_STREAMS" } else { "1 for this target" };
            return Err(GlError::invalid_value(format!("{cmd}: index must be less than {what}")));
        }
        let key = query_key(target, index);
        // Compatibility profile: a name that is not a query object (never generated, or deleted) creates one, as the
        // glBind* commands do (Mesa); the core profile requires generated names.
        if id != 0 && !self.queries.objects.is_object(id) && self.attribs.profile == crate::Profile::Compatibility && !self.queries.active.contains_key(&key) {
            self.queries.objects.insert(id, Query::new());
        }
        let Some(q) = self.queries.objects.get(id) else {
            return Err(GlError::invalid_operation(format!("{cmd}: {id} is not a query object name")));
        };
        if self.queries.active.contains_key(&key) {
            return Err(GlError::invalid_operation(format!("{cmd}: a query is already active for this target")));
        }
        if q.active {
            return Err(GlError::invalid_operation(format!("{cmd}: the query is already active")));
        }
        // (The two "any samples" occlusion targets may reuse each other's objects: GL 4.6 section 4.2.)
        let any_samples = |t: GLenum| matches!(t, GL_ANY_SAMPLES_PASSED | GL_ANY_SAMPLES_PASSED_CONSERVATIVE);
        if q.target != 0 && q.target != target && !(any_samples(q.target) && any_samples(target)) {
            return Err(GlError::invalid_operation(format!("{cmd}: query target mismatch")));
        }
        if self.queries.conditional.is_some_and(|(c, _)| c == id) {
            return Err(GlError::invalid_operation(format!("{cmd}: the query is the one conditional rendering uses")));
        }
        let occ = is_occlusion_target(target);
        if occ && self.active_occlusion_query().is_some() {
            return Err(GlError::invalid_operation(format!("{cmd}: only one occlusion query can be active")));
        }
        // GL_TIME_ELAPSED starts at a timestamp of the GPU's clock, or (without timestamps) when the earlier work is done.
        let gpu_pair = if target == GL_TIME_ELAPSED { self.begin_gpu_timer() } else { None };
        let idle = if target == GL_TIME_ELAPSED && gpu_pair.is_none() { Some(self.idle_time()) } else { None };
        let now = match idle {
            Some(IdleTime::Done(t)) => t,
            _ => crate::clock::now_ns(),
        };
        // (A restarted query drops what it was still waiting for.)
        self.release_pending(id);
        // Exact GL_SAMPLES_PASSED where the backend's occlusion queries are booleans (`exact_samples`).
        let exact = target == GL_SAMPLES_PASSED && self.exact_samples_emulated();
        if let Some(q) = self.queries.objects.get_mut(id) {
            q.exact = exact;
            q.target = target;
            q.index = index;
            q.ever_bound = true;
            q.active = true;
            q.available = false;
            q.result = 0;
            q.cpu_count = 0;
            q.slots.clear();
            q.generation = q.generation.wrapping_add(1);
            q.occ_inflight = 0;
            q.occ_last = 0;
            q.cpu_start_ns = now;
            q.gpu_pair = gpu_pair;
            q.start_future = None;
            if let Some(b) = q.stat_buffer.take() {
                self.stream.release_after_submit(gpu::Resource::Buffer(b));
            }
        }
        if let Some(IdleTime::Deferred(f)) = idle {
            // Until the earlier work is done the start is the issue time; the completion corrects it.
            if let Some(q) = self.queries.objects.get_mut(id) {
                q.start_future = Some(f);
            }
            self.defer_after(f, true, move |c| {
                let now = crate::clock::now_ns();
                if let Some(q) = c.queries.objects.get_mut(id).filter(|q| q.start_future == Some(f)) {
                    q.start_future = None;
                    q.cpu_start_ns = now;
                }
            });
        }
        self.queries.active.insert(key, id);
        // Occlusion queries need a query set on the render pass: restart the pass lazily.
        if occ {
            self.query_end_pass();
        }
        Ok(())
    }

    /// `glEndQuery` / `glEndQueryIndexed`.
    pub fn end_query(&mut self, target: GLenum, index: u32, cmd: &str) -> GlResult<()> {
        if !is_query_target(target) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:x}")));
        }
        if index >= index_limit(target) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
        }
        let key = query_key(target, index);
        if !self.queries.active.contains_key(&key) {
            return Err(GlError::invalid_operation(format!("{cmd}: no active query for this target")));
        }
        // GL_TIME_ELAPSED ends at a timestamp of the GPU's clock, or (the CPU clock) when the work of the query is done.
        let name = self.queries.active.get(&key).copied().unwrap_or(0);
        let gpu_pair = if target == GL_TIME_ELAPSED { self.queries.objects.get_mut(name).and_then(|q| q.gpu_pair.take()) } else { None };
        let elapsed_end = if target == GL_TIME_ELAPSED && gpu_pair.is_none() { Some(self.idle_time()) } else { None };
        let Some(name) = self.queries.active.remove(&key) else { return Ok(()) };
        if let Some(q) = self.queries.objects.get_mut(name) {
            q.active = false;
        }
        // (Whatever completes its result, it is reported available after the queries of its type that ended before it.)
        self.order_query_end(name);
        if let Some(pair) = gpu_pair {
            self.end_gpu_timer(name, pair);
            return Ok(());
        }
        if is_occlusion_target(target) {
            self.query_end_pass();
            if self.end_exact_query(name) {
                return Ok(());
            }
            // (Slots a readback owns count as slots: the query is available when the readbacks are applied.)
            let (no_slots, last_read) = self.queries.objects.get(name).map_or((false, 0), |q| (q.slots.is_empty() && q.occ_inflight == 0, q.occ_last));
            if let Some(q) = self.queries.objects.get_mut(name).filter(|q| q.slots.is_empty() && q.occ_inflight > 0) {
                q.pending = Pending::Occlusion(last_read);
            }
            if no_slots {
                if let Some(q) = self.queries.objects.get_mut(name) {
                    // (The TS engine reports 0 here, losing the count of slots resolved by an earlier submission while
                    // the query was active.)
                    q.result = if q.target == GL_SAMPLES_PASSED { q.cpu_count } else { u64::from(q.cpu_count > 0) };
                    q.available = true;
                }
            }
            return Ok(());
        }
        if let Some(end) = elapsed_end {
            let start_ns = self.queries.objects.get(name).map_or(0, |q| q.cpu_start_ns);
            match end {
                IdleTime::Done(t) => self.finish_query(name, t.saturating_sub(start_ns)),
                IdleTime::Deferred(future) => {
                    if let Some(q) = self.queries.objects.get_mut(name) {
                        q.pending = Pending::Elapsed { future, start_ns };
                    }
                    self.defer_after(future, false, move |c| {
                        let now = crate::clock::now_ns();
                        let start = c.queries.objects.get(name).map_or(0, |q| q.cpu_start_ns);
                        if c.queries.objects.get(name).is_some_and(|q| matches!(q.pending, Pending::Elapsed { future: f, .. } if f == future)) {
                            c.adapter.release_future(future);
                            if let Some(q) = c.queries.objects.get_mut(name) {
                                q.pending = Pending::None;
                            }
                            c.finish_query(name, now.saturating_sub(start));
                        }
                    });
                }
                // A host that cannot block: the span ends when the result is first looked at.
                IdleTime::Unavailable => {
                    let future = self.adapter.on_submitted_work_done();
                    if let Some(q) = self.queries.objects.get_mut(name) {
                        q.pending = Pending::Elapsed { future, start_ns };
                    }
                }
            }
            return Ok(());
        }
        // Counts the draw path queued for readback after the next submit (geometry / tessellation emulation).
        if self.query_reads_pending(name) {
            self.submit();
        }
        // Fragment shader invocations: the counter the draws' fragment shaders incremented.
        let stat = self.queries.objects.get_mut(name).and_then(|q| q.stat_buffer.take());
        if let Some(buf) = stat {
            self.submit();
            let readback = self.adapter.readback(&ReadSource::Buffer { buffer: buf, offset: 0, size: 4 });
            self.stream.release_after_submit(gpu::Resource::Buffer(buf));
            if let Some(q) = self.queries.objects.get_mut(name) {
                q.gpu_reads.push(GpuRead { readback, scale: 1 });
            }
        }
        // Counts known only on the GPU: indirect dispatch sizes (pending_counts) and tessellation / geometry
        // emulation counters (gpu_reads, 4-byte readbacks), added to the CPU count.
        let Some(q) = self.queries.objects.get_mut(name) else { return Ok(()) };
        let counts: Vec<PendingCount> = std::mem::take(&mut q.pending_counts);
        let reads: Vec<GpuRead> = std::mem::take(&mut q.gpu_reads);
        q.result = q.cpu_count;
        if counts.is_empty() && reads.is_empty() {
            q.available = true;
            return Ok(());
        }
        q.available = false;
        let base = q.cpu_count;
        q.pending = Pending::Counts { counts, reads, base };
        Ok(())
    }

    /// `glQueryCounter`.
    pub fn query_counter(&mut self, id: u32, target: GLenum) -> GlResult<()> {
        const CMD: &str = "glQueryCounter";
        if target != GL_TIMESTAMP {
            return Err(GlError::invalid_enum(format!("{CMD}: target must be GL_TIMESTAMP")));
        }
        // (Compatibility profile: an unused name becomes a TIMESTAMP query, as it does for glBeginQuery.)
        if id != 0 && !self.queries.objects.is_object(id) && self.attribs.profile == crate::Profile::Compatibility {
            self.queries.objects.insert(id, Query::new());
        }
        let Some(q) = self.queries.objects.get(id) else {
            return Err(GlError::invalid_operation(format!("{CMD}: invalid query")));
        };
        if q.active {
            return Err(GlError::invalid_operation(format!("{CMD}: the query is active")));
        }
        if q.target != 0 && q.target != GL_TIMESTAMP {
            return Err(GlError::invalid_operation(format!("{CMD}: query target mismatch")));
        }
        // The counter is the time when everything before it is done.
        let idle = self.idle_time();
        self.release_pending(id);
        if let Some(q) = self.queries.objects.get_mut(id) {
            q.target = target;
            q.ever_bound = true;
            q.available = false;
        }
        self.order_query_end(id);
        match idle {
            IdleTime::Done(t) => self.finish_query(id, t),
            IdleTime::Deferred(future) => {
                if let Some(q) = self.queries.objects.get_mut(id) {
                    q.pending = Pending::Timestamp { future };
                }
                self.defer_after(future, false, move |c| {
                    let now = crate::clock::now_ns();
                    if c.queries.objects.get(id).is_some_and(|q| matches!(q.pending, Pending::Timestamp { future: f } if f == future)) {
                        c.adapter.release_future(future);
                        if let Some(q) = c.queries.objects.get_mut(id) {
                            q.pending = Pending::None;
                        }
                        c.finish_query(id, now);
                    }
                });
            }
            // A host that cannot block (a browser without JSPI): the clock is read when the result is first looked at.
            IdleTime::Unavailable => {
                let future = self.adapter.on_submitted_work_done();
                if let Some(q) = self.queries.objects.get_mut(id) {
                    q.pending = Pending::Timestamp { future };
                }
            }
        }
        Ok(())
    }

    // -- queries of queries

    /// `glGetQueryiv` / `glGetQueryIndexediv`.
    pub fn get_query(&self, target: GLenum, index: u32, pname: GLenum, cmd: &str) -> GlResult<Values> {
        if !is_query_target(target) && target != GL_TIMESTAMP {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if pname != GL_CURRENT_QUERY && pname != GL_QUERY_COUNTER_BITS {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
        }
        if index >= index_limit(target) {
            return Err(GlError::invalid_value(format!("{cmd}: index must be less than GL_MAX_VERTEX_STREAMS")));
        }
        let v = if pname == GL_CURRENT_QUERY {
            if target == GL_TIMESTAMP {
                0
            } else {
                self.queries.active.get(&query_key(target, index)).copied().unwrap_or(0)
            }
        } else if target == GL_TIMESTAMP || target == GL_TIME_ELAPSED {
            64
        } else if matches!(
            target,
            GL_TRANSFORM_FEEDBACK_OVERFLOW | GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW | GL_ANY_SAMPLES_PASSED | GL_ANY_SAMPLES_PASSED_CONSERVATIVE
        ) {
            1
        } else {
            32
        };
        Ok(Values::new(&[Value::Int(i64::from(v))]))
    }

    /// `glGetQueryObject{i,ui,i64,ui64}v`: the value of `pname` of query `id` (a blocking command for
    /// `GL_QUERY_RESULT`). `GL_QUERY_RESULT_NO_WAIT` and `GL_QUERY_RESULT_AVAILABLE` poll.
    pub fn get_query_object(&mut self, id: u32, pname: GLenum, cmd: &str) -> GlResult<u64> {
        Ok(self.get_query_object_written(id, pname, cmd)?.unwrap_or(0))
    }

    /// [`Context::get_query_object`] with `None` where nothing is to be written: `GL_QUERY_RESULT_NO_WAIT` of a result that is not
    /// available yet leaves the application's value as it was (GL 4.6 section 4.2.3).
    pub fn get_query_object_written(&mut self, id: u32, pname: GLenum, cmd: &str) -> GlResult<Option<u64>> {
        let Some(q) = self.queries.objects.get(id).filter(|q| q.ever_bound) else {
            return Err(GlError::invalid_operation(format!("{cmd}: invalid query")));
        };
        if !is_object_pname(pname) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
        }
        if q.active {
            return Err(GlError::invalid_operation(format!("{cmd}: query is active")));
        }
        if pname == GL_QUERY_TARGET {
            return Ok(Some(u64::from(q.target)));
        }
        if self.query_waits_for_flush(id) {
            self.flush();
        }
        let available = match pname {
            GL_QUERY_RESULT => {
                self.wait_query(id, cmd)?;
                self.queries.objects.get(id).is_some_and(|q| q.available)
            }
            _ => self.update_query(id),
        };
        // (A result the application sees: allocation failures are reported by now, see `Context::end_gl_command`.)
        if available {
            self.out_of_memory_sync_point(cmd);
        }
        let q = self.queries.objects.get(id);
        let result = q.filter(|_| available).map(|q| q.result);
        Ok(match pname {
            GL_QUERY_RESULT_AVAILABLE => Some(u64::from(available)),
            GL_QUERY_RESULT_NO_WAIT => result,
            _ => Some(result.unwrap_or(0)),
        })
    }

    /// `glGetQueryBufferObject{i,ui,i64,ui64}v` (GL 4.6 section 4.2.3): the result is written into `buffer` at
    /// `offset` (`bits` wide). The write goes through the buffer's shadow and a stream-ordered upload.
    pub fn get_query_buffer_object(
        &mut self,
        id: u32,
        buffer: u32,
        pname: GLenum,
        offset: i64,
        result_type: QueryBufferResultType,
        cmd: &str,
    ) -> GlResult<()> {
        if !self.queries.objects.get(id).is_some_and(|q| q.ever_bound) {
            return Err(GlError::invalid_operation(format!("{cmd}: {id} is not a query object")));
        }
        let size = {
            let t = self.share.lock();
            if !t.buffers.is_name(buffer) || buffer == 0 {
                return Err(GlError::invalid_operation(format!("{cmd}: {buffer} is not a buffer object")));
            }
            t.buffers.get(buffer).map_or(0, |b| b.size())
        };
        if !is_object_pname(pname) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
        }
        if offset < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset")));
        }
        if offset as u64 + result_type.bytes() > size {
            return Err(GlError::invalid_operation(format!("{cmd}: the result does not fit in the buffer")));
        }
        let active = self.queries.objects.get(id).is_some_and(|q| q.active);
        if active {
            return Err(GlError::invalid_operation(format!("{cmd}: the query is active")));
        }
        // NO_WAIT leaves the buffer unchanged while the result is unavailable.
        if pname == GL_QUERY_RESULT_NO_WAIT && !self.update_query(id) {
            return Ok(());
        }
        let v = self.get_query_object(id, pname, cmd)?;
        let data = result_type.encode(v);
        self.write_buffer_bytes(buffer, offset as u64, &data);
        Ok(())
    }

    // -- conditional rendering

    /// `glBeginConditionalRender`.
    pub fn begin_conditional_render(&mut self, id: u32, mode: GLenum) -> GlResult<()> {
        const CMD: &str = "glBeginConditionalRender";
        if !CONDITIONAL_MODES.contains(&mode) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid mode")));
        }
        let Some(q) = self.queries.objects.get(id).filter(|q| q.ever_bound) else {
            return Err(GlError::invalid_value(format!("{CMD}: invalid query")));
        };
        if self.queries.conditional.is_some() {
            return Err(GlError::invalid_operation(format!("{CMD}: conditional rendering is already active")));
        }
        if q.active {
            return Err(GlError::invalid_operation(format!("{CMD}: query is active")));
        }
        let ok = is_occlusion_target(q.target)
            || matches!(q.target, GL_PRIMITIVES_GENERATED | GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN | GL_TRANSFORM_FEEDBACK_OVERFLOW | GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW);
        if !ok {
            return Err(GlError::invalid_operation(format!("{CMD}: invalid query target")));
        }
        self.queries.conditional = Some((id, mode));
        self.release_condition_predicate();
        Ok(())
    }

    /// `glEndConditionalRender`.
    pub fn end_conditional_render(&mut self) -> GlResult<()> {
        if self.queries.conditional.take().is_none() {
            return Err(GlError::invalid_operation("glEndConditionalRender: not active"));
        }
        self.release_condition_predicate();
        Ok(())
    }

    /// Whether a draw is executed under the current conditional render, decided on the CPU: the query result decides (not yet
    /// available: waited for in the WAIT modes, else draw). (`conditionalPass` of `statistics.ts`; the draw path decides through
    /// `conditional_render_discards`, which predicates the command on the GPU instead when the result is not known here: see
    /// `conditional`.)
    pub fn conditional_pass(&mut self) -> bool {
        let Some((id, mode)) = self.queries.conditional else { return true };
        // (The result decides, whether or not its availability still waits for earlier queries.)
        if !self.poll_query(id) {
            // The WAIT modes wait for the result (GL 4.6 10.9): a result still on its way would render what the
            // result says to discard. NO_WAIT modes (and a host that cannot block) draw.
            let wait_mode = matches!(mode, GL_QUERY_WAIT | GL_QUERY_WAIT_INVERTED | GL_QUERY_BY_REGION_WAIT | GL_QUERY_BY_REGION_WAIT_INVERTED);
            let done = wait_mode && self.wait_query(id, "conditional render").is_ok() && self.queries.objects.get(id).is_some_and(|q| q.available);
            if !done {
                return true;
            }
        }
        let inverted = matches!(
            mode,
            GL_QUERY_WAIT_INVERTED | GL_QUERY_NO_WAIT_INVERTED | GL_QUERY_BY_REGION_WAIT_INVERTED | GL_QUERY_BY_REGION_NO_WAIT_INVERTED
        );
        let result = self.queries.objects.get(id).map_or(0, |q| q.result);
        (result != 0) != inverted
    }
}
