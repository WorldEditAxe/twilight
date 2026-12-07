// Dev only: where the GPU's time goes on machines we cannot run here, measured on the page itself. Every render and compute
// pass the page encodes gets WebGPU timestamps at its start and end (`timestamp-query`, the feature Twilight asks for), and
// the time is added up by what the pass is: its attachments (format, size, load and store operations), its draws or
// dispatches and the pipelines it used. Without timestamps, the time between the completions of successive submissions
// stands in. The WebGPU prototypes are wrapped once, before Twilight makes its device; the device is the one Twilight
// made (the first that encodes commands). Passes that already carry timestamps (Twilight's own, for the engine's GPU
// timers) are left alone and counted as untimed.

/** What a pass was, and what it cost so far. */
interface PassStat {
	ms: number;
	n: number;
	draws: number;
	tris: number;
	dispatches: number;
	/** Draws or dispatches by pipeline id. */
	pipes: Map<number, number>;
}

/** A pass being encoded: its signature, the query index of its start, its counts. */
interface OpenPass {
	sig: string;
	index: number;
	draws: number;
	tris: number;
	dispatches: number;
	pipes: Map<number, number>;
}

export interface PassTime {
	/** 'timestamps', 'submissions' (no timestamp-query) or 'none' (no device yet). */
	mode(): string;
	/** The device's adapter info, features and the limits that differ from WebGPU's defaults. */
	device(): string | null;
	/** The passes by GPU milliseconds, per frame over `frames` frames, and the totals; then starts counting again. */
	report(frames: number, top?: number): string;
	/** The WGSL of the pipelines that used most of the GPU's time (each once over the page's life): [label, code]. */
	expensiveShaders(count: number, maxChars: number): [string, string][];
}

const QUERIES = 4096;

let installed: PassTime | null = null;

export function installPassTime(): PassTime {
	if (installed) return installed;
	const codeOf = new WeakMap<GPUShaderModule, string>();
	const pipeId = new WeakMap<object, number>();
	const pipeShaders: { label: string; modules: [string, string][] }[] = [];
	const texOf = new WeakMap<GPUTextureView, { texture: GPUTexture; mip: number }>();
	const canvasTextures = new WeakSet<GPUTexture>();
	const stats = new Map<string, PassStat>();
	const posted = new Set<number>();
	let device: GPUDevice | null = null;
	let querySet: GPUQuerySet | null = null;
	let nextQuery = 0;
	let untimed = 0;
	let timedPasses = 0;
	let canvasPasses = 0;
	let submissions = 0;
	let submitMs = 0;
	let lastDone = 0;
	const toMap: (() => void)[] = [];

	const wrap = <T extends object>(proto: T, name: string, make: (orig: (...a: any[]) => any) => (...a: any[]) => any) => {
		const p = proto as Record<string, any>;
		if (typeof p[name] === 'function') p[name] = make(p[name]);
	};

	wrap(GPUDevice.prototype, 'createShaderModule', (orig) => function (this: GPUDevice, d: GPUShaderModuleDescriptor) {
		const m = orig.call(this, d);
		codeOf.set(m, d.code);
		return m;
	});
	const notePipeline = (p: object, label: string, stages: (GPUProgrammableStage | undefined)[]) => {
		pipeId.set(p, pipeShaders.length);
		const modules = stages.filter((s): s is GPUProgrammableStage => !!s).map((s) => [s.entryPoint ?? 'main', codeOf.get(s.module) ?? ''] as [string, string]);
		pipeShaders.push({ label, modules });
	};
	wrap(GPUDevice.prototype, 'createRenderPipeline', (orig) => function (this: GPUDevice, d: GPURenderPipelineDescriptor) {
		const p = orig.call(this, d);
		notePipeline(p, `render ${d.label ?? ''}`, [d.vertex, d.fragment]);
		return p;
	});
	wrap(GPUDevice.prototype, 'createComputePipeline', (orig) => function (this: GPUDevice, d: GPUComputePipelineDescriptor) {
		const p = orig.call(this, d);
		notePipeline(p, `compute ${d.label ?? ''}`, [d.compute]);
		return p;
	});
	wrap(GPUCanvasContext.prototype, 'getCurrentTexture', (orig) => function (this: GPUCanvasContext) {
		const t = orig.call(this);
		canvasTextures.add(t);
		return t;
	});
	wrap(GPUTexture.prototype, 'createView', (orig) => function (this: GPUTexture, d?: GPUTextureViewDescriptor) {
		const v = orig.call(this, d);
		texOf.set(v, { texture: this, mip: d?.baseMipLevel ?? 0 });
		return v;
	});

	const viewName = (v: GPUTextureView | GPUTexture | undefined) => {
		const t = v && texOf.get(v as GPUTextureView);
		if (!t) return '?';
		const x = t.texture;
		const size = `${Math.max(1, x.width >> t.mip)}x${Math.max(1, x.height >> t.mip)}`;
		return `${canvasTextures.has(x) ? 'CANVAS ' : ''}${x.format} ${size}${x.sampleCount > 1 ? ` x${x.sampleCount}` : ''}`;
	};

	/** Starts timing a pass of `encoder` (null when it cannot be timed). */
	const open = (desc: { timestampWrites?: unknown } | undefined, sig: string): { desc: any; pass: OpenPass } | null => {
		if (!querySet || desc?.timestampWrites || nextQuery + 2 > QUERIES) {
			untimed++;
			return null;
		}
		const index = nextQuery;
		nextQuery += 2;
		timedPasses++;
		const pass = { sig, index, draws: 0, tris: 0, dispatches: 0, pipes: new Map<number, number>() };
		return { desc: { ...desc, timestampWrites: { querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 } }, pass };
	};

	wrap(GPUDevice.prototype, 'createCommandEncoder', (orig) => function (this: GPUDevice, d?: GPUCommandEncoderDescriptor) {
		if (!device) {
			device = this;
			if (this.features.has('timestamp-query')) querySet = this.createQuerySet({ type: 'timestamp', count: QUERIES });
		}
		const e = orig.call(this, d);
		if (this === device) (e as any).__passes = [] as OpenPass[];
		return e;
	});

	wrap(GPUCommandEncoder.prototype, 'beginRenderPass', (orig) => function (this: GPUCommandEncoder, d: GPURenderPassDescriptor) {
		const list = (this as any).__passes as OpenPass[] | undefined;
		if (!list) return orig.call(this, d);
		const parts: string[] = [];
		for (const a of d.colorAttachments) {
			if (!a) continue;
			if (canvasTextures.has(texOf.get(a.view as GPUTextureView)?.texture as GPUTexture)) canvasPasses++;
			parts.push(`${viewName(a.view as GPUTextureView)} ${a.loadOp}/${a.storeOp}${a.resolveTarget ? ` resolve ${viewName(a.resolveTarget as GPUTextureView)}` : ''}`);
		}
		const z = d.depthStencilAttachment;
		if (z) parts.push(`Z ${viewName(z.view as GPUTextureView)} d ${z.depthReadOnly ? 'ro' : `${z.depthLoadOp ?? '-'}/${z.depthStoreOp ?? '-'}`} s ${z.stencilReadOnly ? 'ro' : `${z.stencilLoadOp ?? '-'}/${z.stencilStoreOp ?? '-'}`}`);
		const timed = open(d, `R ${parts.join(' + ')}`);
		const pass = orig.call(this, timed ? timed.desc : d);
		if (timed) {
			list.push(timed.pass);
			(pass as any).__pass = timed.pass;
		}
		return pass;
	});
	wrap(GPUCommandEncoder.prototype, 'beginComputePass', (orig) => function (this: GPUCommandEncoder, d?: GPUComputePassDescriptor) {
		const list = (this as any).__passes as OpenPass[] | undefined;
		if (!list) return orig.call(this, d);
		const timed = open(d, 'C');
		const pass = orig.call(this, timed ? timed.desc : d);
		if (timed) {
			list.push(timed.pass);
			(pass as any).__pass = timed.pass;
		}
		return pass;
	});
	for (const proto of [GPURenderPassEncoder.prototype, GPUComputePassEncoder.prototype]) {
		wrap(proto, 'setPipeline', (orig) => function (this: any, p: object) {
			if (this.__pass) this.__pipe = pipeId.get(p) ?? -1;
			return orig.call(this, p);
		});
	}
	const count = (pass: any, tris: number, dispatch: boolean) => {
		const o = pass.__pass as OpenPass | undefined;
		if (!o) return;
		if (dispatch) o.dispatches++;
		else {
			o.draws++;
			o.tris += tris;
		}
		o.pipes.set(pass.__pipe ?? -1, (o.pipes.get(pass.__pipe ?? -1) ?? 0) + 1);
	};
	wrap(GPURenderPassEncoder.prototype, 'draw', (orig) => function (this: any, v: number, i = 1, ...rest: number[]) {
		count(this, (v * i) / 3, false);
		return orig.call(this, v, i, ...rest);
	});
	wrap(GPURenderPassEncoder.prototype, 'drawIndexed', (orig) => function (this: any, n: number, i = 1, ...rest: number[]) {
		count(this, (n * i) / 3, false);
		return orig.call(this, n, i, ...rest);
	});
	wrap(GPUComputePassEncoder.prototype, 'dispatchWorkgroups', (orig) => function (this: any, ...a: number[]) {
		count(this, 0, true);
		return orig.apply(this, a);
	});

	// The encoder's timestamps go to a buffer of their own, read once the submission has run.
	wrap(GPUCommandEncoder.prototype, 'finish', (orig) => function (this: GPUCommandEncoder, d?: GPUCommandBufferDescriptor) {
		const list = (this as any).__passes as OpenPass[] | undefined;
		if (list?.length && querySet && device) {
			const lo = Math.min(...list.map((p) => p.index));
			const hi = Math.max(...list.map((p) => p.index)) + 2;
			const size = (hi - lo) * 8;
			const resolve = device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
			const read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
			this.resolveQuerySet(querySet, lo, hi - lo, resolve, 0);
			this.copyBufferToBuffer(resolve, 0, read, 0, size);
			const passes = list.splice(0);
			toMap.push(() => {
				read.mapAsync(GPUMapMode.READ).then(
					() => {
						const v = new BigUint64Array(read.getMappedRange());
						for (const p of passes) {
							const a = v[p.index - lo], b = v[p.index - lo + 1];
							const ms = b > a ? Number(b - a) / 1e6 : 0;
							const s = stats.get(p.sig + pipesKey(p.pipes)) ?? { ms: 0, n: 0, draws: 0, tris: 0, dispatches: 0, pipes: new Map() };
							s.ms += ms;
							s.n++;
							s.draws += p.draws;
							s.tris += p.tris;
							s.dispatches += p.dispatches;
							for (const [k, c] of p.pipes) s.pipes.set(k, (s.pipes.get(k) ?? 0) + c);
							stats.set(p.sig + pipesKey(p.pipes), s);
						}
						read.unmap();
						read.destroy();
						resolve.destroy();
					},
					() => {
						read.destroy();
						resolve.destroy();
					}
				);
			});
		}
		if (nextQuery > QUERIES - 512) nextQuery = 0;
		return orig.call(this, d);
	});
	// The pipelines a pass used, as part of its key: the same attachments drawn with other programs are another pass.
	const pipesKey = (pipes: Map<number, number>) => ` {${[...pipes.keys()].sort((a, b) => a - b).slice(0, 6).join(',')}${pipes.size > 6 ? ',…' : ''}}`;

	wrap(GPUQueue.prototype, 'submit', (orig) => function (this: GPUQueue, buffers: Iterable<GPUCommandBuffer>) {
		const r = orig.call(this, buffers);
		while (toMap.length) toMap.shift()!();
		if (device && !querySet && this === device.queue) {
			// No timestamps: the time between the completions of successive submissions.
			const submitted = performance.now();
			submissions++;
			void this.onSubmittedWorkDone().then(() => {
				const now = performance.now();
				submitMs += now - Math.max(lastDone, submitted);
				lastDone = now;
			});
		}
		return r;
	});

	const reset = () => {
		stats.clear();
		untimed = timedPasses = canvasPasses = submissions = 0;
		submitMs = 0;
	};

	installed = {
		mode: () => (!device ? 'none' : querySet ? 'timestamps' : 'submissions'),
		device() {
			if (!device) return null;
			const d = device as GPUDevice & { adapterInfo?: GPUAdapterInfo };
			const info = d.adapterInfo ? { vendor: d.adapterInfo.vendor, architecture: d.adapterInfo.architecture, device: d.adapterInfo.device, description: d.adapterInfo.description } : null;
			const limits: Record<string, number> = {};
			for (const k in d.limits) limits[k] = Number((d.limits as unknown as Record<string, number>)[k]);
			return `adapter=${JSON.stringify(info)} features=${[...d.features].sort().join(',')} limits=${JSON.stringify(limits)} canvasFormat=${navigator.gpu.getPreferredCanvasFormat()}`;
		},
		report(frames, top = 30) {
			const f = Math.max(1, frames);
			const rows = [...stats.entries()].sort((a, b) => b[1].ms - a[1].ms);
			const total = rows.reduce((s, [, v]) => s + v.ms, 0);
			const fmt = (x: number) => (x < 10 ? x.toFixed(2) : x.toFixed(0));
			const lines = rows.slice(0, top).map(([k, s]) => {
				const pipes = [...s.pipes.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([p, c]) => `p${p}:${fmt(c / f)}`).join(' ');
				return `  ${fmt(s.ms / f)}ms ${fmt(s.n / f)}x ${s.draws ? `draws ${fmt(s.draws / f)} tris ${fmt(s.tris / f)}` : `disp ${fmt(s.dispatches / f)}`} | ${k} | ${pipes}`;
			});
			const head = querySet
				? `gpu passes: ${fmt(total / f)} ms/frame timed over ${frames} frames, ${fmt(timedPasses / f)} passes/frame timed, ${fmt(untimed / f)} untimed, ${fmt(canvasPasses / f)} on the canvas`
				: `gpu (no timestamp-query): ${fmt(submitMs / f)} ms/frame between submission completions, ${fmt(submissions / f)} submissions/frame`;
			reset();
			return [head, ...lines].join('\n');
		},
		expensiveShaders(count, maxChars) {
			// The pipelines by the time of the passes they drew in, shared by their draws.
			const cost = new Map<number, number>();
			for (const s of stats.values()) {
				const all = [...s.pipes.values()].reduce((a, b) => a + b, 0) || 1;
				for (const [p, c] of s.pipes) cost.set(p, (cost.get(p) ?? 0) + (s.ms * c) / all);
			}
			const out: [string, string][] = [];
			for (const [p] of [...cost.entries()].sort((a, b) => b[1] - a[1])) {
				if (out.length >= count) break;
				if (p < 0 || posted.has(p)) continue;
				posted.add(p);
				const info = pipeShaders[p];
				if (!info) continue;
				for (const [entry, code] of info.modules) out.push([`p${p} ${info.label} ${entry} (${code.length} chars)`, code.slice(0, maxChars)]);
			}
			return out;
		}
	};
	return installed;
}
