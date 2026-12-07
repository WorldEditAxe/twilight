// AMD_performance_monitor / INTEL_performance_query in the TS calling convention: the multi-value results of the C
// commands (counts + arrays, byte data with a written length, structs of out parameters) become arrays, objects and
// Uint8Arrays; an error (the call raised a GL error) gives null where the TS method returns null.
import { Frame } from './facade-marshal.mjs';

const dec = new TextDecoder();
const GL_COUNTER_RANGE_AMD = 0x8bc1;
const GL_COUNTER_TYPE_AMD = 0x8bc0;
const GL_UNSIGNED_INT64_AMD = 0x8bc2;

const u32 = (env, p, n) => new Uint32Array(env.mem(), p, n);
const cstr = (env, p, max) => {
  const u8 = new Uint8Array(env.mem(), p, max);
  const n = u8.indexOf(0);
  return dec.decode(u8.subarray(0, n < 0 ? max : n));
};

/** () -> number[] */
function groups(env, c) {
  return () => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(4 + 4 * 16);
      u32(env, p, 17).fill(0);
      return env.exec(c.name, [p, 16, p + 4], () => {
        const n = Math.min(new Int32Array(env.mem(), p, 1)[0], 16);
        return Array.from(u32(env, p + 4, Math.max(n, 0)));
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** (group) -> { counters, maxActive } | null */
function counters(env, c) {
  return (group) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(8 + 4 * 64);
      u32(env, p, 66).fill(0);
      return env.exec(c.name, [group, p, p + 4, 64, p + 8], (_, err) => {
        if (err) return null;
        const [n, max] = new Int32Array(env.mem(), p, 2);
        return { counters: Array.from(u32(env, p + 8, Math.min(Math.max(n, 0), 64))), maxActive: max };
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** (group, counter, pname) -> Uint8Array | null: the counter type, or its range (two values of its type). */
function counterInfo(env, c) {
  return (group, counter, pname) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(16);
      new Uint8Array(env.mem(), p, 16).fill(0);
      let size = 4;
      if (pname === GL_COUNTER_RANGE_AMD) {
        // The range holds two values of the counter's type.
        env.x.glGetPerfMonitorCounterInfoAMD(group, counter, GL_COUNTER_TYPE_AMD, p);
        size = u32(env, p, 1)[0] === GL_UNSIGNED_INT64_AMD ? 16 : 8;
        new Uint8Array(env.mem(), p, 16).fill(0);
      }
      return env.exec(c.name, [group, counter, pname, p], (_, err) => (err ? null : new Uint8Array(env.mem().slice(p, p + size))), () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** (monitor, pname, dataSize) / (queryHandle, flags, dataSize) -> Uint8Array | null: byte data with the written length. */
function bytesData(env, c) {
  return (a, b, dataSize) => {
    env.enter();
    const size = Math.max(0, Math.trunc(Number(dataSize)) || 0);
    const frame = new Frame(env);
    try {
      const p = frame.alloc(Math.max(size, 4) + 4);
      const written = p + Math.max(size, 4);
      new Uint8Array(env.mem(), p, Math.max(size, 4) + 4).fill(0);
      return env.exec(c.name, [a, b, size, p, written], (_, err) => {
        if (err) return null;
        const n = u32(env, written, 1)[0];
        return new Uint8Array(env.mem().slice(p, p + Math.min(n, size)));
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** (queryId) -> { name, dataSize, noCounters, noInstances, capsMask } | null */
function queryInfo(env, c) {
  return (queryId) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(16 + 64);
      new Uint8Array(env.mem(), p, 80).fill(0);
      return env.exec(c.name, [queryId, 64, p + 16, p, p + 4, p + 8, p + 12], (_, err) => {
        if (err) return null;
        const [dataSize, noCounters, noInstances, capsMask] = u32(env, p, 4);
        return { name: cstr(env, p + 16, 64), dataSize, noCounters, noInstances, capsMask };
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** (queryId, counterId) -> { name, desc, offset, dataSize, type, dataType, rawMax } | null */
function counterInfoIntel(env, c) {
  return (queryId, counterId) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const p = frame.alloc(48 + 64 + 128);
      new Uint8Array(env.mem(), p, 48 + 64 + 128).fill(0);
      // p: offset, dataSize, type, dataType (u32 each); p + 16: rawMax (u64); p + 48: name; p + 112: description.
      return env.exec(c.name, [queryId, counterId, 64, p + 48, 128, p + 112, p, p + 4, p + 8, p + 12, p + 16], (_, err) => {
        if (err) return null;
        const [offset, dataSize, type, dataType] = u32(env, p, 4);
        const rawMax = Number(new BigUint64Array(env.mem(), p + 16, 1)[0]);
        return { name: cstr(env, p + 48, 64), desc: cstr(env, p + 112, 128), offset, dataSize, type, dataType, rawMax };
      }, () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** (name: string) -> number | () -> number | (queryId) -> number: one id through an out parameter (0 on an error). */
function idOut(env, c, withIn, withName) {
  return (arg) => {
    env.enter();
    const frame = new Frame(env);
    try {
      const out = frame.alloc(8);
      u32(env, out, 1)[0] = 0;
      const raw = withName ? [frame.cstr(String(arg)), out] : withIn ? [arg, out] : [out];
      return env.exec(c.name, raw, () => u32(env, out, 1)[0], () => frame.free());
    } catch (e) { frame.free(); throw e; }
  };
}

/** The wrapper of performance monitor command `c` in the TS convention, or null when the generic shapes handle it. */
export function perfCommand(env, c) {
  switch (c.name) {
    case 'glGetPerfMonitorGroupsAMD': return groups(env, c);
    case 'glGetPerfMonitorCountersAMD': return counters(env, c);
    case 'glGetPerfMonitorCounterInfoAMD': return counterInfo(env, c);
    case 'glGetPerfMonitorCounterDataAMD': case 'glGetPerfQueryDataINTEL': return bytesData(env, c);
    case 'glGetPerfQueryInfoINTEL': return queryInfo(env, c);
    case 'glGetPerfCounterInfoINTEL': return counterInfoIntel(env, c);
    case 'glGetFirstPerfQueryIdINTEL': return idOut(env, c, false, false);
    case 'glGetNextPerfQueryIdINTEL': case 'glCreatePerfQueryINTEL': return idOut(env, c, true, false);
    case 'glGetPerfQueryIdByNameINTEL': return idOut(env, c, false, true);
    default: return null;
  }
}
