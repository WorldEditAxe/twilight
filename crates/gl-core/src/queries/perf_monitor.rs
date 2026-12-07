//! AMD_performance_monitor and INTEL_performance_query over Twilight's own counters. Ports
//! `src/gl/queries/perf-monitor.ts` and `src/gl/perf-monitor.ts`: one group / query ("Twilight") of counters the
//! context keeps itself (WebGPU exposes no hardware counters): the elapsed time of the monitored interval and the
//! draw calls and compute dispatches made in it.

use std::collections::{BTreeMap, BTreeSet};

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The group id (any value; 0 is not used so that it reads as "no group").
pub const PERF_GROUP: u32 = 1;

/// Context counters at a point in time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PerfSnapshot {
    pub time_ns: u64,
    pub draws: u64,
    pub dispatches: u64,
}

/// The draw and dispatch counts the draw path maintains (`perfStats` of the TS engine).
/// `draws` is incremented by every draw not marked `skipAccounting` (draw/draw.rs), `dispatches` by every dispatch (draw/compute.rs).
#[derive(Clone, Copy, Default, Debug)]
pub struct PerfStats {
    pub draws: u64,
    pub dispatches: u64,
}

/// One counter of the group.
pub struct PerfCounter {
    pub name: &'static str,
    /// `GL_UNSIGNED_INT`, `GL_UNSIGNED_INT64_AMD` or `GL_PERCENTAGE_AMD`.
    pub ty: GLenum,
    /// The value over an interval from the counter snapshots at its start and end.
    pub value: fn(&PerfSnapshot, &PerfSnapshot) -> u64,
}

/// The counters of the group (the counter id is the index).
pub static PERF_COUNTERS: [PerfCounter; 3] = [
    PerfCounter { name: "elapsed time (ns)", ty: GL_UNSIGNED_INT64_AMD, value: |a, b| b.time_ns.saturating_sub(a.time_ns) },
    PerfCounter { name: "draw calls", ty: GL_UNSIGNED_INT, value: |a, b| u64::from(b.draws.wrapping_sub(a.draws) as u32) },
    PerfCounter { name: "compute dispatches", ty: GL_UNSIGNED_INT, value: |a, b| u64::from(b.dispatches.wrapping_sub(a.dispatches) as u32) },
];

/// Bytes of a counter's range (`GL_COUNTER_RANGE_AMD`: two values of its type).
pub fn counter_range(c: &PerfCounter) -> Vec<u8> {
    let mut out = Vec::new();
    match c.ty {
        GL_UNSIGNED_INT64_AMD => {
            out.extend(0u64.to_le_bytes());
            out.extend(u64::MAX.to_le_bytes());
        }
        GL_UNSIGNED_INT => {
            out.extend(0u32.to_le_bytes());
            out.extend(u32::MAX.to_le_bytes());
        }
        _ => {
            out.extend(0f32.to_le_bytes());
            out.extend(100f32.to_le_bytes());
        }
    }
    out
}

/// The result of a monitor: per selected counter (ascending), group id, counter id and the value of its type.
pub fn monitor_result(counters: &[u32], start: &PerfSnapshot, end: &PerfSnapshot) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &i in counters {
        let c = &PERF_COUNTERS[i as usize];
        let v = (c.value)(start, end);
        bytes.extend(PERF_GROUP.to_le_bytes());
        bytes.extend(i.to_le_bytes());
        match c.ty {
            GL_UNSIGNED_INT64_AMD => bytes.extend(v.to_le_bytes()),
            GL_UNSIGNED_INT => bytes.extend((v as u32).to_le_bytes()),
            _ => bytes.extend((v as f32).to_le_bytes()),
        }
    }
    bytes
}

/// Offset and size of each counter in an INTEL performance query's data (counters at their own alignment).
pub fn perf_query_layout() -> [(u32, u32); 3] {
    let mut off = 0u32;
    let mut out = [(0, 0); 3];
    for (i, c) in PERF_COUNTERS.iter().enumerate() {
        let size = if c.ty == GL_UNSIGNED_INT64_AMD { 8 } else { 4 };
        off = off.div_ceil(size) * size;
        out[i] = (off, size);
        off += size;
    }
    out
}

/// Bytes of an INTEL performance query's data.
pub const PERF_QUERY_SIZE: u32 = 16;

/// An AMD performance monitor.
#[derive(Default, Debug)]
pub(crate) struct PerfMonitor {
    counters: BTreeSet<u32>,
    active: Option<PerfSnapshot>,
    result: Option<Vec<u8>>,
}

/// An INTEL performance query instance.
#[derive(Default, Debug)]
pub(crate) struct PerfQuery {
    active: Option<PerfSnapshot>,
    result: Option<Vec<u8>>,
}

/// The performance monitor state of a context.
#[derive(Debug)]
pub struct PerfState {
    pub stats: PerfStats,
    monitors: BTreeMap<u32, PerfMonitor>,
    next_monitor: u32,
    queries: BTreeMap<u32, PerfQuery>,
    next_query: u32,
}

impl Default for PerfState {
    fn default() -> Self {
        PerfState { stats: PerfStats::default(), monitors: BTreeMap::new(), next_monitor: 1, queries: BTreeMap::new(), next_query: 1 }
    }
}

/// What `glGetPerfQueryInfoINTEL` reports.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PerfQueryInfo {
    pub name: &'static str,
    pub data_size: u32,
    pub no_counters: u32,
    pub no_instances: u32,
    pub caps_mask: u32,
}

/// What `glGetPerfCounterInfoINTEL` reports.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PerfCounterInfo {
    pub name: &'static str,
    pub desc: &'static str,
    pub offset: u32,
    pub data_size: u32,
    pub ty: GLenum,
    pub data_type: GLenum,
    pub raw_max: u64,
}

impl Context {
    fn perf_snapshot(&self) -> PerfSnapshot {
        PerfSnapshot { time_ns: crate::clock::now_ns(), draws: self.queries.perf.stats.draws, dispatches: self.queries.perf.stats.dispatches }
    }

    /// The counters the draw path increments.
    pub fn perf_stats_mut(&mut self) -> &mut PerfStats {
        &mut self.queries.perf.stats
    }

    fn perf_group(cmd: &str, group: u32) -> GlResult<()> {
        if group != PERF_GROUP {
            return Err(GlError::invalid_value(format!("{cmd}: invalid group")));
        }
        Ok(())
    }

    fn perf_counter(cmd: &str, group: u32, counter: u32) -> GlResult<&'static PerfCounter> {
        Self::perf_group(cmd, group)?;
        PERF_COUNTERS.get(counter as usize).ok_or_else(|| GlError::invalid_value(format!("{cmd}: invalid counter")))
    }

    /// Whether `monitor` names a performance monitor.
    pub fn perf_monitor_exists(&self, monitor: u32) -> bool {
        self.queries.perf.monitors.contains_key(&monitor)
    }

    // -- AMD_performance_monitor

    /// `glGetPerfMonitorGroupsAMD`: the performance monitor groups.
    pub fn get_perf_monitor_groups(&self) -> Vec<u32> {
        vec![PERF_GROUP]
    }

    /// `glGetPerfMonitorCountersAMD`: the counters of a group and the number that can be active together.
    pub fn get_perf_monitor_counters(&self, group: u32) -> GlResult<(Vec<u32>, i32)> {
        Self::perf_group("glGetPerfMonitorCountersAMD", group)?;
        Ok(((0..PERF_COUNTERS.len() as u32).collect(), PERF_COUNTERS.len() as i32))
    }

    /// `glGetPerfMonitorGroupStringAMD`.
    pub fn get_perf_monitor_group_string(&self, group: u32) -> GlResult<&'static str> {
        Self::perf_group("glGetPerfMonitorGroupStringAMD", group)?;
        Ok("Twilight")
    }

    /// `glGetPerfMonitorCounterStringAMD`.
    pub fn get_perf_monitor_counter_string(&self, group: u32, counter: u32) -> GlResult<&'static str> {
        Ok(Self::perf_counter("glGetPerfMonitorCounterStringAMD", group, counter)?.name)
    }

    /// `glGetPerfMonitorCounterInfoAMD`: `GL_COUNTER_TYPE_AMD` (the type enum) or `GL_COUNTER_RANGE_AMD` (minimum
    /// and maximum of the counter's type) as bytes.
    pub fn get_perf_monitor_counter_info(&self, group: u32, counter: u32, pname: GLenum) -> GlResult<Vec<u8>> {
        let c = Self::perf_counter("glGetPerfMonitorCounterInfoAMD", group, counter)?;
        match pname {
            GL_COUNTER_TYPE_AMD => Ok(c.ty.to_le_bytes().to_vec()),
            GL_COUNTER_RANGE_AMD => Ok(counter_range(c)),
            _ => Err(GlError::invalid_enum("glGetPerfMonitorCounterInfoAMD: invalid pname")),
        }
    }

    /// `glGenPerfMonitorsAMD`.
    pub fn gen_perf_monitors(&mut self, n: i32) -> GlResult<Vec<u32>> {
        if n < 0 {
            return Err(GlError::invalid_value("glGenPerfMonitorsAMD: negative count"));
        }
        let p = &mut self.queries.perf;
        let mut out = Vec::new();
        for _ in 0..n {
            let id = p.next_monitor;
            p.next_monitor += 1;
            p.monitors.insert(id, PerfMonitor::default());
            out.push(id);
        }
        Ok(out)
    }

    /// `glDeletePerfMonitorsAMD`: stops at the first invalid monitor.
    pub fn delete_perf_monitors(&mut self, monitors: &[u32]) -> GlResult<()> {
        for m in monitors {
            if self.queries.perf.monitors.remove(m).is_none() {
                return Err(GlError::invalid_value("glDeletePerfMonitorsAMD: invalid monitor"));
            }
        }
        Ok(())
    }

    /// `glSelectPerfMonitorCountersAMD`.
    pub fn select_perf_monitor_counters(&mut self, monitor: u32, enable: bool, group: u32, counters: &[u32]) -> GlResult<()> {
        const CMD: &str = "glSelectPerfMonitorCountersAMD";
        if !self.queries.perf.monitors.contains_key(&monitor) {
            return Err(GlError::invalid_value(format!("{CMD}: invalid monitor")));
        }
        Self::perf_group(CMD, group)?;
        if counters.iter().any(|&c| c as usize >= PERF_COUNTERS.len()) {
            return Err(GlError::invalid_value(format!("{CMD}: invalid counter")));
        }
        let snap = self.perf_snapshot();
        let Some(m) = self.queries.perf.monitors.get_mut(&monitor) else { return Ok(()) };
        for &c in counters {
            if enable {
                m.counters.insert(c);
            } else {
                m.counters.remove(&c);
            }
        }
        // Changing the selection discards the results (and restarts an active measurement).
        m.result = None;
        if m.active.is_some() {
            m.active = Some(snap);
        }
        Ok(())
    }

    /// `glBeginPerfMonitorAMD`.
    pub fn begin_perf_monitor(&mut self, monitor: u32) -> GlResult<()> {
        let snap = self.perf_snapshot();
        let Some(m) = self.queries.perf.monitors.get_mut(&monitor) else {
            return Err(GlError::invalid_value("glBeginPerfMonitorAMD: invalid monitor"));
        };
        if m.active.is_some() {
            return Err(GlError::invalid_operation("glBeginPerfMonitorAMD: the monitor is active"));
        }
        m.result = None;
        m.active = Some(snap);
        Ok(())
    }

    /// `glEndPerfMonitorAMD`.
    pub fn end_perf_monitor(&mut self, monitor: u32) -> GlResult<()> {
        let end = self.perf_snapshot();
        let Some(m) = self.queries.perf.monitors.get_mut(&monitor) else {
            return Err(GlError::invalid_value("glEndPerfMonitorAMD: invalid monitor"));
        };
        let Some(start) = m.active.take() else {
            return Err(GlError::invalid_operation("glEndPerfMonitorAMD: the monitor is not active"));
        };
        let ids: Vec<u32> = m.counters.iter().copied().collect();
        m.result = Some(monitor_result(&ids, &start, &end));
        Ok(())
    }

    /// `glGetPerfMonitorCounterDataAMD`: `GL_PERFMON_RESULT_AVAILABLE_AMD`, `GL_PERFMON_RESULT_SIZE_AMD` or
    /// `GL_PERFMON_RESULT_AMD`: the bytes written (whole 32-bit values, at most `data_size`).
    pub fn get_perf_monitor_counter_data(&self, monitor: u32, pname: GLenum, data_size: i32) -> GlResult<Vec<u8>> {
        const CMD: &str = "glGetPerfMonitorCounterDataAMD";
        let Some(m) = self.queries.perf.monitors.get(&monitor) else {
            return Err(GlError::invalid_value(format!("{CMD}: invalid monitor")));
        };
        let mut data = match pname {
            GL_PERFMON_RESULT_AVAILABLE_AMD => u32::from(m.result.is_some()).to_le_bytes().to_vec(),
            GL_PERFMON_RESULT_SIZE_AMD => (m.result.as_ref().map_or(0, Vec::len) as u32).to_le_bytes().to_vec(),
            GL_PERFMON_RESULT_AMD => m.result.clone().unwrap_or_else(|| vec![0; 4]),
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        };
        let max = (data_size.max(0) as usize / 4) * 4;
        data.truncate(max);
        Ok(data)
    }

    // -- INTEL_performance_query

    /// `glGetFirstPerfQueryIdINTEL`.
    pub fn get_first_perf_query_id(&self) -> u32 {
        1
    }

    /// `glGetNextPerfQueryIdINTEL`: 0 after the last query.
    pub fn get_next_perf_query_id(&self, query_id: u32) -> GlResult<u32> {
        if query_id != 1 {
            return Err(GlError::invalid_value("glGetNextPerfQueryIdINTEL: invalid query"));
        }
        Ok(0)
    }

    /// `glGetPerfQueryIdByNameINTEL`.
    pub fn get_perf_query_id_by_name(&self, name: &str) -> GlResult<u32> {
        if name != "Twilight" {
            return Err(GlError::invalid_value("glGetPerfQueryIdByNameINTEL: no such query"));
        }
        Ok(1)
    }

    /// `glGetPerfQueryInfoINTEL`.
    pub fn get_perf_query_info(&self, query_id: u32) -> GlResult<PerfQueryInfo> {
        if query_id != 1 {
            return Err(GlError::invalid_value("glGetPerfQueryInfoINTEL: invalid query"));
        }
        Ok(PerfQueryInfo {
            name: "Twilight",
            data_size: PERF_QUERY_SIZE,
            no_counters: PERF_COUNTERS.len() as u32,
            no_instances: self.queries.perf.queries.len() as u32,
            // SINGLE_CONTEXT
            caps_mask: 0,
        })
    }

    /// `glGetPerfCounterInfoINTEL`.
    pub fn get_perf_counter_info(&self, query_id: u32, counter_id: u32) -> GlResult<PerfCounterInfo> {
        const CMD: &str = "glGetPerfCounterInfoINTEL";
        if query_id != 1 {
            return Err(GlError::invalid_value(format!("{CMD}: invalid query")));
        }
        let idx = counter_id.wrapping_sub(1) as usize;
        let Some(c) = PERF_COUNTERS.get(idx) else {
            return Err(GlError::invalid_value(format!("{CMD}: invalid counter")));
        };
        let (offset, size) = perf_query_layout()[idx];
        Ok(PerfCounterInfo {
            name: c.name,
            desc: c.name,
            offset,
            data_size: size,
            // GL_PERFQUERY_COUNTER_RAW_INTEL; GL_PERFQUERY_COUNTER_DATA_UINT64_INTEL / _UINT32_INTEL
            ty: 0x94f4,
            data_type: if size == 8 { 0x94f9 } else { 0x94f8 },
            raw_max: 0,
        })
    }

    /// `glCreatePerfQueryINTEL`.
    pub fn create_perf_query(&mut self, query_id: u32) -> GlResult<u32> {
        if query_id != 1 {
            return Err(GlError::invalid_value("glCreatePerfQueryINTEL: invalid query"));
        }
        let p = &mut self.queries.perf;
        let h = p.next_query;
        p.next_query += 1;
        p.queries.insert(h, PerfQuery::default());
        Ok(h)
    }

    /// `glDeletePerfQueryINTEL`.
    pub fn delete_perf_query(&mut self, handle: u32) -> GlResult<()> {
        if self.queries.perf.queries.remove(&handle).is_none() {
            return Err(GlError::invalid_value("glDeletePerfQueryINTEL: invalid query handle"));
        }
        Ok(())
    }

    /// `glBeginPerfQueryINTEL`.
    pub fn begin_perf_query(&mut self, handle: u32) -> GlResult<()> {
        let snap = self.perf_snapshot();
        let Some(q) = self.queries.perf.queries.get_mut(&handle) else {
            return Err(GlError::invalid_value("glBeginPerfQueryINTEL: invalid query handle"));
        };
        if q.active.is_some() {
            return Err(GlError::invalid_operation("glBeginPerfQueryINTEL: the query is active"));
        }
        q.result = None;
        q.active = Some(snap);
        Ok(())
    }

    /// `glEndPerfQueryINTEL`.
    pub fn end_perf_query(&mut self, handle: u32) -> GlResult<()> {
        let end = self.perf_snapshot();
        let Some(q) = self.queries.perf.queries.get_mut(&handle) else {
            return Err(GlError::invalid_value("glEndPerfQueryINTEL: invalid query handle"));
        };
        let Some(start) = q.active.take() else {
            return Err(GlError::invalid_operation("glEndPerfQueryINTEL: the query is not active"));
        };
        let mut out = vec![0u8; PERF_QUERY_SIZE as usize];
        for (i, c) in PERF_COUNTERS.iter().enumerate() {
            let (offset, size) = perf_query_layout()[i];
            let v = (c.value)(&start, &end);
            let o = offset as usize;
            if size == 8 {
                out[o..o + 8].copy_from_slice(&v.to_le_bytes());
            } else {
                out[o..o + 4].copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        q.result = Some(out);
        Ok(())
    }

    /// `glGetPerfQueryDataINTEL`: the query's data (empty: not available).
    pub fn get_perf_query_data(&self, handle: u32, data_size: i32) -> GlResult<Vec<u8>> {
        let Some(q) = self.queries.perf.queries.get(&handle) else {
            return Err(GlError::invalid_value("glGetPerfQueryDataINTEL: invalid query handle"));
        };
        let Some(r) = &q.result else { return Ok(Vec::new()) };
        Ok(r[..r.len().min(data_size.max(0) as usize)].to_vec())
    }
}
