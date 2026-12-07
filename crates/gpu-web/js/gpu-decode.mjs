// Decoders of the wire encoding written by rust/crates/gpu/src/wire (mirror of its documentation: words are
// little-endian u32; u64 / f64 are two words low first; Option is a presence word then the value; strings are a
// byte length then packed UTF-8; lists a count then items; enums the webgpu.h discriminant; see wire/mod.rs).
// Descriptors decode into plain WebGPU JS descriptor objects, commands execute straight into a command encoder.

import * as E from './gen/enums.mjs';

const dv = new DataView(new ArrayBuffer(8));
const utf8 = new TextDecoder();

/** Reads words from a Uint32Array. */
export class WordReader {
  /** @param {Uint32Array} words */
  constructor(words) {
    this.w = words;
    this.pos = 0;
  }
  get done() { return this.pos >= this.w.length; }
  u32() {
    if (this.pos >= this.w.length) throw new Error('wire: read past the end');
    return this.w[this.pos++];
  }
  i32() { return this.u32() | 0; }
  f32() { dv.setUint32(0, this.u32(), true); return dv.getFloat32(0, true); }
  u64() { const lo = this.u32(); return lo + this.u32() * 4294967296; }
  f64() { dv.setUint32(0, this.u32(), true); dv.setUint32(4, this.u32(), true); return dv.getFloat64(0, true); }
  bool() { return this.u32() !== 0; }
  str() {
    const len = this.u32();
    const n = (len + 3) >>> 2;
    if (this.pos + n > this.w.length) throw new Error('wire: string past the end');
    const bytes = new Uint8Array(this.w.buffer, this.w.byteOffset + this.pos * 4, len);
    this.pos += n;
    return utf8.decode(bytes);
  }
  /** An enum: its JS name from a gen/enums.mjs table. */
  en(table) {
    const raw = this.u32();
    const name = table[raw];
    if (name === undefined) throw new Error(`wire: bad enum value ${raw}`);
    return name;
  }
  /** Option<T>: `undefined` when absent. */
  opt(f) { return this.u32() ? f(this) : undefined; }
  list(f) { const n = this.u32(); const out = []; for (let i = 0; i < n; i++) out.push(f(this)); return out; }
  optU32() { return this.opt((r) => r.u32()); }
  optU64() { return this.opt((r) => r.u64()); }
  f64x4() { return [this.f64(), this.f64(), this.f64(), this.f64()]; }
}

export const KIND = {
  buffer: 1, texture: 2, textureView: 3, sampler: 4, shaderModule: 5, bindGroupLayout: 6,
  pipelineLayout: 7, renderPipeline: 8, computePipeline: 9, bindGroup: 10, querySet: 11,
};

// ---- descriptors -------------------------------------------------------------------------------------------

export function decodeBuffer(r) {
  return { label: r.str(), size: r.u64(), usage: r.u32() };
}

export function decodeTexture(r) {
  const label = r.str();
  const size = [r.u32(), r.u32(), r.u32()];
  return {
    label, size, mipLevelCount: r.u32(), sampleCount: r.u32(), dimension: r.en(E.TextureDimension),
    format: r.en(E.TextureFormat), usage: r.u32(), viewFormats: r.list((r) => r.en(E.TextureFormat)),
  };
}

/** @returns {{ texture: number, desc: object }} */
export function decodeTextureView(r) {
  const texture = r.u32();
  return {
    texture,
    desc: {
      format: r.opt((r) => r.en(E.TextureFormat)), dimension: r.opt((r) => r.en(E.ViewDimension)),
      aspect: r.en(E.TextureAspect), baseMipLevel: r.u32(), mipLevelCount: r.optU32(),
      baseArrayLayer: r.u32(), arrayLayerCount: r.optU32(),
    },
  };
}

export function decodeSampler(r) {
  return {
    addressModeU: r.en(E.AddressMode), addressModeV: r.en(E.AddressMode), addressModeW: r.en(E.AddressMode),
    magFilter: r.en(E.FilterMode), minFilter: r.en(E.FilterMode), mipmapFilter: r.en(E.FilterMode),
    lodMinClamp: r.f32(), lodMaxClamp: r.f32(), compare: r.opt((r) => r.en(E.CompareFunction)),
    maxAnisotropy: r.u32(),
  };
}

export function decodeQuerySet(r) {
  return { label: r.str(), type: r.en(E.QueryKind), count: r.u32() };
}

export function decodeShaderModule(r) {
  return { label: r.str(), code: r.str() };
}

export function decodeBindGroupLayout(r) {
  return {
    entries: r.list((r) => {
      const e = { binding: r.u32(), visibility: r.u32() };
      switch (r.u32()) {
        case 0:
          e.buffer = { type: r.en(E.BufferBindingType), hasDynamicOffset: r.bool(), minBindingSize: r.u64() };
          break;
        case 1: e.sampler = { type: r.en(E.SamplerBindingType) }; break;
        case 2:
          e.texture = { sampleType: r.en(E.SampleType), viewDimension: r.en(E.ViewDimension), multisampled: r.bool() };
          break;
        case 3:
          e.storageTexture = {
            access: r.en(E.StorageTextureAccess), format: r.en(E.TextureFormat), viewDimension: r.en(E.ViewDimension),
          };
          break;
        default: throw new Error('wire: bad binding type tag');
      }
      return e;
    }),
  };
}

/** @returns {number[]} bind group layout ids */
export function decodePipelineLayout(r) {
  return r.list((r) => r.u32());
}

const stage = (r, objs) => ({ module: objs.get(KIND.shaderModule, r.u32()), entryPoint: r.str() });
const stencilFace = (r) => ({
  compare: r.en(E.CompareFunction), failOp: r.en(E.StencilOperation), depthFailOp: r.en(E.StencilOperation),
  passOp: r.en(E.StencilOperation),
});
const blendComponent = (r) => ({
  operation: r.en(E.BlendOperation), srcFactor: r.en(E.BlendFactor), dstFactor: r.en(E.BlendFactor),
});

export function decodeRenderPipeline(r, objs) {
  const label = r.str();
  const layout = objs.get(KIND.pipelineLayout, r.u32());
  const vertex = stage(r, objs);
  vertex.buffers = r.list((r) => ({
    arrayStride: r.u64(), stepMode: r.bool() ? 'instance' : 'vertex',
    attributes: r.list((r) => ({ format: r.en(E.VertexFormat), offset: r.u64(), shaderLocation: r.u32() })),
  }));
  const fragment = r.opt((r) => stage(r, objs));
  const targets = r.list((r) => r.opt((r) => ({
    format: r.en(E.TextureFormat),
    blend: r.opt((r) => ({ color: blendComponent(r), alpha: blendComponent(r) })),
    writeMask: r.u32(),
  })) ?? null);
  if (fragment) fragment.targets = targets;
  const primitive = {
    topology: r.en(E.PrimitiveTopology), stripIndexFormat: r.opt((r) => r.en(E.IndexFormat)),
    frontFace: r.bool() ? 'ccw' : 'cw', cullMode: r.en(E.CullMode), unclippedDepth: r.bool(),
  };
  const depthStencil = r.opt((r) => ({
    format: r.en(E.TextureFormat), depthWriteEnabled: r.bool(), depthCompare: r.en(E.CompareFunction),
    stencilFront: stencilFace(r), stencilBack: stencilFace(r), stencilReadMask: r.u32(), stencilWriteMask: r.u32(),
    depthBias: r.i32(), depthBiasSlopeScale: r.f32(), depthBiasClamp: r.f32(),
  }));
  const multisample = { count: r.u32(), mask: r.u32(), alphaToCoverageEnabled: r.bool() };
  return { label, layout, vertex, fragment, primitive, depthStencil, multisample };
}

export function decodeComputePipeline(r, objs) {
  return { label: r.str(), layout: objs.get(KIND.pipelineLayout, r.u32()), compute: stage(r, objs) };
}

export function decodeBindGroup(r, objs) {
  const layout = objs.get(KIND.bindGroupLayout, r.u32());
  const entries = r.list((r) => {
    const binding = r.u32();
    switch (r.u32()) {
      case 0: {
        const buffer = objs.get(KIND.buffer, r.u32());
        return { binding, resource: { buffer, offset: r.u64(), size: r.optU64() } };
      }
      case 1: return { binding, resource: objs.get(KIND.sampler, r.u32()) };
      case 2: return { binding, resource: objs.get(KIND.textureView, r.u32()) };
      default: throw new Error('wire: bad binding resource tag');
    }
  });
  return { layout, entries };
}

/** A read source: `{ buffer, offset, size }` or a texture copy source with its layout. */
export function decodeReadSource(r) {
  if (r.u32() === 0) return { kind: 'buffer', buffer: r.u32(), offset: r.u64(), size: r.u64() };
  const texture = r.u32();
  const mipLevel = r.u32();
  const origin = [r.u32(), r.u32(), r.u32()];
  const size = [r.u32(), r.u32(), r.u32()];
  return { kind: 'texture', texture, mipLevel, origin, size, aspect: r.en(E.TextureAspect), bytesPerTexel: r.u32() };
}

// ---- commands ----------------------------------------------------------------------------------------------

const loadOp = (r, value) => (r.u32() === 0 ? { op: 'load' } : { op: 'clear', value: value(r) });

function renderPassDescriptor(r, objs) {
  const colorAttachments = r.list((r) => r.opt((r) => {
    const view = objs.get(KIND.textureView, r.u32());
    const resolve = r.optU32();
    const depthSlice = r.optU32();
    const load = loadOp(r, (r) => r.f64x4());
    const a = { view, loadOp: load.op, storeOp: r.bool() ? 'store' : 'discard' };
    if (resolve !== undefined) a.resolveTarget = objs.get(KIND.textureView, resolve);
    if (depthSlice !== undefined) a.depthSlice = depthSlice;
    if (load.op === 'clear') a.clearValue = load.value;
    return a;
  }) ?? null);
  const depthStencilAttachment = r.opt((r) => {
    const a = { view: objs.get(KIND.textureView, r.u32()) };
    const depth = r.opt((r) => ({ load: loadOp(r, (r) => r.f32()), store: r.bool() }));
    const stencil = r.opt((r) => ({ load: loadOp(r, (r) => r.u32()), store: r.bool() }));
    const depthReadOnly = r.bool();
    const stencilReadOnly = r.bool();
    // A read-only or absent aspect has no load / store ops.
    if (depthReadOnly) a.depthReadOnly = true;
    else if (depth) {
      a.depthLoadOp = depth.load.op;
      a.depthStoreOp = depth.store ? 'store' : 'discard';
      if (depth.load.op === 'clear') a.depthClearValue = depth.load.value;
    }
    if (stencilReadOnly) a.stencilReadOnly = true;
    else if (stencil) {
      a.stencilLoadOp = stencil.load.op;
      a.stencilStoreOp = stencil.store ? 'store' : 'discard';
      if (stencil.load.op === 'clear') a.stencilClearValue = stencil.load.value;
    }
    return a;
  });
  const occlusionQuerySet = r.optU32();
  const d = { colorAttachments };
  if (depthStencilAttachment) d.depthStencilAttachment = depthStencilAttachment;
  if (occlusionQuerySet !== undefined) d.occlusionQuerySet = objs.get(KIND.querySet, occlusionQuerySet);
  return d;
}

const bufferCopy = (r, objs) => ({
  buffer: objs.get(KIND.buffer, r.u32()), offset: r.u64(), bytesPerRow: r.u32(), rowsPerImage: r.u32(),
});
const textureCopy = (r, objs) => ({
  texture: objs.get(KIND.texture, r.u32()), mipLevel: r.u32(), origin: [r.u32(), r.u32(), r.u32()],
  aspect: r.en(E.TextureAspect),
});
const extent = (r) => [r.u32(), r.u32(), r.u32()];

/**
 * Executes the encoded commands into `encoder`. Pass commands go to the open render or compute pass.
 * @param {WordReader} r
 * @param {GPUCommandEncoder} encoder
 * @param {{ get(kind: number, id: number): any }} objs
 */
export function executeCommands(r, encoder, objs) {
  let pass = null;
  const get = (kind) => objs.get(kind, r.u32());
  while (!r.done) {
    const op = r.u32();
    switch (op) {
      case 1: pass = encoder.beginRenderPass(renderPassDescriptor(r, objs)); break;
      case 2: case 4: pass.end(); pass = null; break;
      case 3: pass = encoder.beginComputePass(); break;
      case 5: pass.setPipeline(get(KIND.renderPipeline)); break;
      case 6: pass.setPipeline(get(KIND.computePipeline)); break;
      case 7: {
        const index = r.u32();
        const group = get(KIND.bindGroup);
        pass.setBindGroup(index, group, r.list((r) => r.u32()));
        break;
      }
      case 8: pass.setViewport(r.f32(), r.f32(), r.f32(), r.f32(), r.f32(), r.f32()); break;
      case 9: pass.setScissorRect(r.u32(), r.u32(), r.u32(), r.u32()); break;
      case 10: pass.setStencilReference(r.u32()); break;
      case 11: pass.setBlendConstant(r.f64x4()); break;
      case 12: {
        const slot = r.u32();
        const buffer = get(KIND.buffer);
        pass.setVertexBuffer(slot, buffer, r.u64(), r.optU64());
        break;
      }
      case 13: {
        const buffer = get(KIND.buffer);
        const format = r.en(E.IndexFormat);
        pass.setIndexBuffer(buffer, format, r.u64(), r.optU64());
        break;
      }
      case 14: pass.draw(r.u32(), r.u32(), r.u32(), r.u32()); break;
      case 15: pass.drawIndexed(r.u32(), r.u32(), r.u32(), r.i32(), r.u32()); break;
      case 16: pass.dispatchWorkgroups(r.u32(), r.u32(), r.u32()); break;
      case 17: {
        const src = get(KIND.buffer);
        const srcOffset = r.u64();
        const dst = get(KIND.buffer);
        encoder.copyBufferToBuffer(src, srcOffset, dst, r.u64(), r.u64());
        break;
      }
      case 18: { const s = bufferCopy(r, objs); const d = textureCopy(r, objs); encoder.copyBufferToTexture(s, d, extent(r)); break; }
      case 19: { const s = textureCopy(r, objs); const d = bufferCopy(r, objs); encoder.copyTextureToBuffer(s, d, extent(r)); break; }
      case 20: { const s = textureCopy(r, objs); const d = textureCopy(r, objs); encoder.copyTextureToTexture(s, d, extent(r)); break; }
      case 21: {
        const buffer = get(KIND.buffer);
        encoder.clearBuffer(buffer, r.u64(), r.optU64());
        break;
      }
      case 22: { const b = get(KIND.buffer); pass.drawIndirect(b, r.u64()); break; }
      case 23: { const b = get(KIND.buffer); pass.drawIndexedIndirect(b, r.u64()); break; }
      case 24: { const b = get(KIND.buffer); pass.dispatchWorkgroupsIndirect(b, r.u64()); break; }
      case 25: pass.beginOcclusionQuery(r.u32()); break;
      case 26: pass.endOcclusionQuery(); break;
      case 27: {
        const set = get(KIND.querySet);
        const first = r.u32();
        const count = r.u32();
        const dst = get(KIND.buffer);
        encoder.resolveQuerySet(set, first, count, dst, r.u64());
        break;
      }
      case 28: {
        // WebGPU writes timestamps only at the beginning or end of a pass: an empty compute pass.
        const set = get(KIND.querySet);
        encoder.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: r.u32() } }).end();
        break;
      }
      default: throw new Error(`wire: unknown opcode ${op}`);
    }
  }
  // A malformed list that leaves a pass open: close it so the encoder can finish.
  if (pass) pass.end();
}
