//! AMD_performance_monitor and INTEL_performance_query over the context's own counters (one group / query,
//! "Twilight": elapsed time, draw calls, compute dispatches).

use std::ffi::c_void;
use std::slice;

use gl_core::types::*;
use gl_core::{Context, GlError};

use super::cstr::{read_cstr, write_cstr};

/// Copies `src` to `dst` (at most `cap` bytes) and returns the number of bytes copied.
///
/// # Safety
/// `dst` is null or points to `cap` writable bytes.
unsafe fn copy_bytes(src: &[u8], dst: *mut c_void, cap: usize) -> usize {
    let n = src.len().min(cap);
    if !dst.is_null() && n > 0 {
        // SAFETY: the caller guarantees `cap >= n` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.cast::<u8>(), n) };
    }
    n
}

/// `glGetPerfMonitorGroupsAMD`.
///
/// # Safety
/// `num_groups` is null or points to one `GLint`; `groups` is null or points to `groups_size` values.
pub unsafe fn glGetPerfMonitorGroupsAMD(ctx: &mut Context, num_groups: *mut GLint, groups_size: GLsizei, groups: *mut GLuint) {
    let g = ctx.get_perf_monitor_groups();
    // SAFETY: forwarded contract.
    unsafe {
        if !num_groups.is_null() {
            num_groups.write(g.len() as GLint);
        }
        if !groups.is_null() && groups_size > 0 {
            for (i, v) in g.iter().take(groups_size as usize).enumerate() {
                groups.add(i).write(*v);
            }
        }
    }
}

/// `glGetPerfMonitorCountersAMD`.
///
/// # Safety
/// `num_counters` and `max_active` are null or point to one `GLint`; `counters` is null or points to
/// `counter_size` values.
pub unsafe fn glGetPerfMonitorCountersAMD(ctx: &mut Context, group: GLuint, num_counters: *mut GLint, max_active: *mut GLint, counter_size: GLsizei, counters: *mut GLuint) {
    match ctx.get_perf_monitor_counters(group) {
        Ok((list, max)) => {
            // SAFETY: forwarded contract.
            unsafe {
                if !num_counters.is_null() {
                    num_counters.write(list.len() as GLint);
                }
                if !max_active.is_null() {
                    max_active.write(max);
                }
                if !counters.is_null() && counter_size > 0 {
                    for (i, v) in list.iter().take(counter_size as usize).enumerate() {
                        counters.add(i).write(*v);
                    }
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetPerfMonitorGroupStringAMD`.
///
/// # Safety
/// `length` is null or points to one `GLsizei`; `group_string` is null or points to `buf_size` bytes.
pub unsafe fn glGetPerfMonitorGroupStringAMD(ctx: &mut Context, group: GLuint, buf_size: GLsizei, length: *mut GLsizei, group_string: *mut GLchar) {
    match ctx.get_perf_monitor_group_string(group) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_cstr(s, buf_size, length, group_string) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetPerfMonitorCounterStringAMD`.
///
/// # Safety
/// `length` is null or points to one `GLsizei`; `counter_string` is null or points to `buf_size` bytes.
pub unsafe fn glGetPerfMonitorCounterStringAMD(ctx: &mut Context, group: GLuint, counter: GLuint, buf_size: GLsizei, length: *mut GLsizei, counter_string: *mut GLchar) {
    match ctx.get_perf_monitor_counter_string(group, counter) {
        // SAFETY: forwarded contract.
        Ok(s) => unsafe { write_cstr(s, buf_size, length, counter_string) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetPerfMonitorCounterInfoAMD`: `data` receives the counter's type (one `GLenum`) or its range (two values of its
/// type).
///
/// # Safety
/// `data` is null or points to room for the value of `pname`.
pub unsafe fn glGetPerfMonitorCounterInfoAMD(ctx: &mut Context, group: GLuint, counter: GLuint, pname: GLenum, data: *mut c_void) {
    match ctx.get_perf_monitor_counter_info(group, counter, pname) {
        Ok(b) => {
            // SAFETY: forwarded contract.
            unsafe { copy_bytes(&b, data, b.len()) };
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGenPerfMonitorsAMD`.
///
/// # Safety
/// `monitors` is null or points to room for `n` names.
pub unsafe fn glGenPerfMonitorsAMD(ctx: &mut Context, n: GLsizei, monitors: *mut GLuint) {
    match ctx.gen_perf_monitors(n) {
        Ok(names) => {
            if !monitors.is_null() {
                // SAFETY: the caller guarantees room for the names.
                unsafe { slice::from_raw_parts_mut(monitors, names.len()) }.copy_from_slice(&names);
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glDeletePerfMonitorsAMD`.
///
/// # Safety
/// `monitors` is null or points to `n` names.
pub unsafe fn glDeletePerfMonitorsAMD(ctx: &mut Context, n: GLsizei, monitors: *mut GLuint) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glDeletePerfMonitorsAMD: negative count"));
    }
    let names: &[u32] = if monitors.is_null() {
        &[]
    } else {
        // SAFETY: the caller guarantees `n` names.
        unsafe { slice::from_raw_parts(monitors, n as usize) }
    };
    let r = ctx.delete_perf_monitors(names);
    ctx.record(r);
}

/// `glSelectPerfMonitorCountersAMD`.
///
/// # Safety
/// `counter_list` is null or points to `num_counters` values.
pub unsafe fn glSelectPerfMonitorCountersAMD(ctx: &mut Context, monitor: GLuint, enable: GLboolean, group: GLuint, num_counters: GLint, counter_list: *mut GLuint) {
    if num_counters < 0 {
        return ctx.error(GlError::invalid_value("glSelectPerfMonitorCountersAMD: negative counter count"));
    }
    let list: Vec<u32> = if counter_list.is_null() {
        vec![u32::MAX; num_counters as usize]
    } else {
        // SAFETY: the caller guarantees `num_counters` values.
        unsafe { slice::from_raw_parts(counter_list, num_counters as usize) }.to_vec()
    };
    let r = ctx.select_perf_monitor_counters(monitor, enable != 0, group, &list);
    ctx.record(r);
}

/// `glBeginPerfMonitorAMD`.
pub fn glBeginPerfMonitorAMD(ctx: &mut Context, monitor: GLuint) {
    let r = ctx.begin_perf_monitor(monitor);
    ctx.record(r);
}

/// `glEndPerfMonitorAMD`.
pub fn glEndPerfMonitorAMD(ctx: &mut Context, monitor: GLuint) {
    let r = ctx.end_perf_monitor(monitor);
    ctx.record(r);
}

/// `glGetPerfMonitorCounterDataAMD`.
///
/// # Safety
/// `data` is null or points to `data_size` bytes; `bytes_written` is null or points to one `GLint`.
pub unsafe fn glGetPerfMonitorCounterDataAMD(ctx: &mut Context, monitor: GLuint, pname: GLenum, data_size: GLsizei, data: *mut GLuint, bytes_written: *mut GLint) {
    match ctx.get_perf_monitor_counter_data(monitor, pname, data_size) {
        // "It is an INVALID_OPERATION error for <data> to be NULL."
        Ok(_) if data.is_null() => ctx.error(GlError::invalid_operation("glGetPerfMonitorCounterDataAMD: data is NULL")),
        Ok(b) => {
            // SAFETY: forwarded contract.
            unsafe {
                let n = copy_bytes(&b, data.cast::<c_void>(), b.len());
                if !bytes_written.is_null() {
                    bytes_written.write(if data.is_null() { 0 } else { n as GLint });
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetFirstPerfQueryIdINTEL`.
///
/// # Safety
/// `query_id` is null or points to one `GLuint`.
pub unsafe fn glGetFirstPerfQueryIdINTEL(ctx: &mut Context, query_id: *mut GLuint) {
    if !query_id.is_null() {
        // SAFETY: the caller guarantees room for one value.
        unsafe { query_id.write(ctx.get_first_perf_query_id()) };
    }
}

/// `glGetNextPerfQueryIdINTEL`.
///
/// # Safety
/// `next_query_id` is null or points to one `GLuint`.
pub unsafe fn glGetNextPerfQueryIdINTEL(ctx: &mut Context, query_id: GLuint, next_query_id: *mut GLuint) {
    match ctx.get_next_perf_query_id(query_id) {
        Ok(n) => {
            if !next_query_id.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { next_query_id.write(n) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetPerfQueryIdByNameINTEL`.
///
/// # Safety
/// `query_name` is null or NUL-terminated; `query_id` is null or points to one `GLuint`.
pub unsafe fn glGetPerfQueryIdByNameINTEL(ctx: &mut Context, query_name: *mut GLchar, query_id: *mut GLuint) {
    if query_name.is_null() {
        return;
    }
    // SAFETY: the caller guarantees a NUL-terminated name.
    let name = unsafe { read_cstr(query_name) };
    match ctx.get_perf_query_id_by_name(&name) {
        Ok(id) => {
            if !query_id.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { query_id.write(id) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetPerfQueryInfoINTEL`.
///
/// # Safety
/// The pointers are null or valid for their values; `query_name` holds `query_name_length` bytes.
pub unsafe fn glGetPerfQueryInfoINTEL(
    ctx: &mut Context,
    query_id: GLuint,
    query_name_length: GLuint,
    query_name: *mut GLchar,
    data_size: *mut GLuint,
    no_counters: *mut GLuint,
    no_instances: *mut GLuint,
    caps_mask: *mut GLuint,
) {
    match ctx.get_perf_query_info(query_id) {
        Ok(i) => {
            // SAFETY: forwarded contract.
            unsafe {
                write_cstr(i.name, query_name_length.min(i32::MAX as u32) as GLsizei, std::ptr::null_mut(), query_name);
                for (p, v) in [(data_size, i.data_size), (no_counters, i.no_counters), (no_instances, i.no_instances), (caps_mask, i.caps_mask)] {
                    if !p.is_null() {
                        p.write(v);
                    }
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glGetPerfCounterInfoINTEL`.
///
/// # Safety
/// The pointers are null or valid for their values; the name and description buffers hold their given lengths.
pub unsafe fn glGetPerfCounterInfoINTEL(
    ctx: &mut Context,
    query_id: GLuint,
    counter_id: GLuint,
    counter_name_length: GLuint,
    counter_name: *mut GLchar,
    counter_desc_length: GLuint,
    counter_desc: *mut GLchar,
    counter_offset: *mut GLuint,
    counter_data_size: *mut GLuint,
    counter_type_enum: *mut GLuint,
    counter_data_type_enum: *mut GLuint,
    raw_counter_max_value: *mut GLuint64,
) {
    match ctx.get_perf_counter_info(query_id, counter_id) {
        Ok(i) => {
            // SAFETY: forwarded contract.
            unsafe {
                write_cstr(i.name, counter_name_length.min(i32::MAX as u32) as GLsizei, std::ptr::null_mut(), counter_name);
                write_cstr(i.desc, counter_desc_length.min(i32::MAX as u32) as GLsizei, std::ptr::null_mut(), counter_desc);
                for (p, v) in [(counter_offset, i.offset), (counter_data_size, i.data_size), (counter_type_enum, i.ty), (counter_data_type_enum, i.data_type)] {
                    if !p.is_null() {
                        p.write(v);
                    }
                }
                if !raw_counter_max_value.is_null() {
                    raw_counter_max_value.write(i.raw_max);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glCreatePerfQueryINTEL`.
///
/// # Safety
/// `query_handle` is null or points to one `GLuint`.
pub unsafe fn glCreatePerfQueryINTEL(ctx: &mut Context, query_id: GLuint, query_handle: *mut GLuint) {
    match ctx.create_perf_query(query_id) {
        Ok(h) => {
            if !query_handle.is_null() {
                // SAFETY: the caller guarantees room for one value.
                unsafe { query_handle.write(h) };
            }
        }
        Err(e) => ctx.error(e),
    }
}

/// `glDeletePerfQueryINTEL`.
pub fn glDeletePerfQueryINTEL(ctx: &mut Context, query_handle: GLuint) {
    let r = ctx.delete_perf_query(query_handle);
    ctx.record(r);
}

/// `glBeginPerfQueryINTEL`.
pub fn glBeginPerfQueryINTEL(ctx: &mut Context, query_handle: GLuint) {
    let r = ctx.begin_perf_query(query_handle);
    ctx.record(r);
}

/// `glEndPerfQueryINTEL`.
pub fn glEndPerfQueryINTEL(ctx: &mut Context, query_handle: GLuint) {
    let r = ctx.end_perf_query(query_handle);
    ctx.record(r);
}

/// `glGetPerfQueryDataINTEL`.
///
/// # Safety
/// `data` is null or points to `data_size` bytes; `bytes_written` is null or points to one `GLuint`.
pub unsafe fn glGetPerfQueryDataINTEL(ctx: &mut Context, query_handle: GLuint, flags: GLuint, data_size: GLsizei, data: *mut c_void, bytes_written: *mut GLuint) {
    let _ = flags;
    match ctx.get_perf_query_data(query_handle, data_size) {
        Ok(b) => {
            // SAFETY: forwarded contract.
            unsafe {
                let n = copy_bytes(&b, data, b.len());
                if !bytes_written.is_null() {
                    bytes_written.write(n as GLuint);
                }
            }
        }
        Err(e) => ctx.error(e),
    }
}
