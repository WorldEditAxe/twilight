// Replays the steps written by `TWILIGHT_WIRE_SAMPLES=samples.jsonl cargo test -p gpu write_js_samples` (Rust-encoded
// descriptors and commands) against a real WebGPU device (Dawn via the `webgpu` npm package) through
// gpu-imports.mjs, with a fake linear memory.
//
// usage: node test-imports.mjs samples.jsonl     (run from a directory under ~/port-rust so `webgpu` resolves)

import { readFileSync } from 'node:fs';
import { create, globals } from 'webgpu';
import { createGpuImports } from './gpu-imports.mjs';

Object.assign(globalThis, globals);
// Dawn's Node binding crashes when these are collected: keep them referenced until the end.
const gpu = create([]);
const adapter = await gpu.requestAdapter();
const device = await adapter.requestDevice();
const memory = new WebAssembly.Memory({ initial: 16 });
const { imports, waitAsync, waitNoJspi } = createGpuImports(device, { memory: () => memory });

let failures = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok || !detail ? '' : ': ' + detail}`);
  if (!ok) failures++;
};

// Memory layout: words at 1 KiB, write table at 256 KiB, write data at 512 KiB, readback destination at 768 KiB.
const WORDS = 1024, TABLE = 1 << 18, DATA = 1 << 19, DST = 3 << 18;
const putWords = (w) => { new Uint32Array(memory.buffer, WORDS, w.length).set(w); return w.length; };

const steps = readFileSync(process.argv[2], 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
for (const s of steps) {
  if (s.op === 'create') {
    imports.create(s.kind, s.id, WORDS, putWords(s.words));
  } else if (s.op === 'submit') {
    let off = DATA;
    const table = [];
    for (const w of s.writes) {
      new Uint8Array(memory.buffer, off, w.data.length).set(w.data);
      table.push(w.buffer, w.offset % 4294967296, Math.floor(w.offset / 4294967296), off, w.data.length);
      off += w.data.length;
    }
    new Uint32Array(memory.buffer, TABLE, table.length).set(table);
    imports.submit(WORDS, putWords(s.words), s.writes.length, TABLE);
  } else if (s.op === 'readback') {
    imports.readback(s.id, s.future, WORDS, putWords(s.words));
    const code = await waitAsync(s.future, 10000);
    check(`readback ${s.id}: wait completed`, code === 0, `code ${code}`);
    check(`readback ${s.id}: future_state`, imports.future_state(s.future) === 1);
    check(`readback ${s.id}: waitNoJspi`, waitNoJspi(s.future) === 0);
    const taken = imports.readback_take(s.id, DST, s.size);
    check(`readback ${s.id}: take`, taken === 1);
    check(`readback ${s.id}: second take`, imports.readback_take(s.id, DST, s.size) === 0);
    const data = new Uint8Array(memory.buffer, DST, s.size);
    if (s.check.kind === 'pixels') {
      const { width, height, rgba } = s.check;
      let bad = null;
      for (let y = 0; y < height && !bad; y++) for (let x = 0; x < width && !bad; x++) {
        for (let c = 0; c < 4; c++) {
          if (Math.abs(data[y * s.bytes_per_row + x * 4 + c] - rgba[c]) > 1) { bad = `pixel ${x},${y}: ${[...data.subarray(y * s.bytes_per_row + x * 4, y * s.bytes_per_row + x * 4 + 4)]}`; break; }
        }
      }
      check(`readback ${s.id}: pixels ${rgba}`, !bad, bad);
    } else {
      check(`readback ${s.id}: bytes`, s.check.bytes.every((b, i) => data[i] === b), `${[...data]}`);
    }
    imports.future_release(s.future);
  }
}

// Failed and unknown objects, errors, device queries.
check('future_state of an unknown future is 2', imports.future_state(12345) === 2);
check('waitNoJspi on a pending future would block', (() => { imports.on_submitted_work_done(500); const r = waitNoJspi(500); return r === 2 || r === 0; })());
check('wait for submitted work done', (await waitAsync(500, 5000)) === 0);
check('wait with a timeout on a completed future', (await waitAsync(500, 0)) === 0);
imports.future_release(500);
check('no error yet', imports.take_error(DST, 256) === -1);
imports.create(1, 900, WORDS, putWords([0, 4, 0, 0xffff0000]));  // a buffer with invalid usage bits
await device.queue.onSubmittedWorkDone();
await new Promise((r) => setTimeout(r, 50));
const n = imports.take_error(DST, 256);
check('uncaptured validation error is reported', n > 0, `n=${n}`);
if (n > 0) console.log('     ' + new TextDecoder().decode(new Uint8Array(memory.buffer, DST, n)).slice(0, 100));
check('device_lost is 0', imports.device_lost() === 0);
check('limit(maxTextureDimension2D) >= 4096', imports.limit(1) >= 4096, `${imports.limit(1)}`);
check('has_feature(core-features-and-limits or depth-clip-control) is 0/1', [0, 1].includes(imports.has_feature(2)));
const vn = imports.adapter_info(4, DST, 64);
check('adapter_info backend is webgpu', new TextDecoder().decode(new Uint8Array(memory.buffer, DST, vn)) === 'webgpu');
imports.release(1, 1);
imports.release(2, 1);

console.log(failures === 0 ? 'ALL OK' : `${failures} FAILED`);
void gpu; void adapter;
process.exit(failures === 0 ? 0 : 1);
