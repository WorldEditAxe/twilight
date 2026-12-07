// Doom 3's sound on the page: the output of al_web.c (the OpenAL subset under RBDOOM-3-BFG's OpenAL backend, a small
// software mixer: 16-bit stereo at the AudioContext's rate) played by an AudioWorklet, or by a ScriptProcessorNode where
// there is no AudioWorklet. From the vkQuake port.
//
// The engine asks once per frame how many frames the page wants (`wanted`: enough to keep about 60 ms queued) and
// pushes them; the queue is played on the audio thread. It also asks the rate every frame (`rate`): the mixer resamples
// each buffer from its own rate to the context's, whatever rate the browser gave the context (44.1, 48 or 96 kHz).

const TARGET_SECONDS = 0.06;
const MAX_SECONDS = 0.25;

const WORKLET = `
class Doom3Out extends AudioWorkletProcessor {
	constructor() {
		super();
		this.chunks = [];
		this.at = 0;
		this.queued = 0;
		this.played = 0;
		this.peak = 0;
		this.frames = 0;
		this.port.onmessage = (e) => {
			this.chunks.push(e.data);
			this.queued += e.data.length / 2;
			const max = ${MAX_SECONDS} * sampleRate;
			while (this.queued > max && this.chunks.length > 1) {
				const c = this.chunks.shift();
				this.queued -= (c.length - this.at) / 2;
				this.at = 0;
			}
		};
	}
	process(_inputs, outputs) {
		const out = outputs[0];
		const l = out[0], r = out[1] || out[0];
		for (let i = 0; i < l.length; i++) {
			const c = this.chunks[0];
			if (!c) { l[i] = 0; r[i] = 0; continue; }
			l[i] = c[this.at];
			r[i] = c[this.at + 1];
			const a = Math.abs(l[i]) + Math.abs(r[i]);
			if (a > this.peak) this.peak = a;
			this.at += 2;
			this.queued--;
			this.played++;
			if (this.at >= c.length) { this.chunks.shift(); this.at = 0; }
		}
		this.frames += l.length;
		if (this.frames >= 2048) {
			this.port.postMessage({ queued: this.queued, played: this.played, peak: this.peak / 2 });
			this.frames = 0;
			this.peak = 0;
		}
		return true;
	}
}
registerProcessor('doom3-out', Doom3Out);
`;

export interface AudioStats {
	/** Frames pushed by the engine so far. */
	pushed: number;
	/** Root mean square of the last pushed second (0..1). */
	rms: number;
	/** Peak of what the audio thread played in its last report (0..1), and frames it played. */
	playedPeak: number;
	played: number;
	kind: 'worklet' | 'script' | 'none';
	/** The context's sample rate, and the rate the engine mixed its last frames at (0 before any). */
	rate: number;
	mixerRate: number;
	/** mixerRate / rate: 1 when the mixer renders at the rate the context plays (above 1, everything sounds high). */
	pitch: number;
}

export class Doom3Audio {
	readonly ctx: AudioContext | null;
	private gain: GainNode | null = null;
	private node: AudioWorkletNode | null = null;
	private script: ScriptProcessorNode | null = null;
	private scriptChunks: Float32Array[] = [];
	private scriptAt = 0;
	/** Frames queued on the audio side as of `reportTime`. */
	private queued = 0;
	private reportTime = 0;
	private sumSquares = 0;
	private sumFrames = 0;
	readonly stats: AudioStats = { pushed: 0, rms: 0, playedPeak: 0, played: 0, kind: 'none', rate: 0, mixerRate: 0, pitch: 0 };
	/** The latest one made (dev diagnostics read its rate before the engine runs). */
	static latest: Doom3Audio | null = null;

	/** Made in a click handler: browsers start an AudioContext only after a user gesture. */
	constructor() {
		let ctx: AudioContext | null = null;
		try {
			ctx = new AudioContext({ latencyHint: 'interactive' });
		} catch {
			ctx = null;
		}
		this.ctx = ctx;
		Doom3Audio.latest = this;
		if (ctx) {
			this.stats.rate = ctx.sampleRate;
			this.gain = ctx.createGain();
			this.gain.connect(ctx.destination);
		}
	}

	async start(): Promise<void> {
		const ctx = this.ctx;
		if (!ctx || !this.gain) return;
		void ctx.resume();
		try {
			const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
			await ctx.audioWorklet.addModule(url);
			URL.revokeObjectURL(url);
			this.node = new AudioWorkletNode(ctx, 'doom3-out', { numberOfInputs: 0, outputChannelCount: [2] });
			this.node.port.onmessage = (e: MessageEvent<{ queued: number; played: number; peak: number }>) => {
				this.queued = e.data.queued;
				this.reportTime = ctx.currentTime;
				this.stats.playedPeak = e.data.peak;
				this.stats.played = e.data.played;
			};
			this.node.connect(this.gain);
			this.stats.kind = 'worklet';
		} catch {
			// No AudioWorklet (an old browser, an insecure context): the deprecated ScriptProcessorNode on this thread.
			const script = ctx.createScriptProcessor(1024, 0, 2);
			script.onaudioprocess = (e) => this.scriptProcess(e.outputBuffer);
			script.connect(this.gain);
			this.script = script;
			this.stats.kind = 'script';
		}
	}

	/** The rate the engine mixes at: the context's own, read from the context itself each time (0 without one). */
	get rate(): number {
		const rate = this.ctx?.sampleRate ?? 0;
		this.stats.rate = rate;
		return rate;
	}

	/** Frames to push now to keep about TARGET_SECONDS queued. */
	wanted(): number {
		const ctx = this.ctx;
		if (!ctx || this.stats.kind === 'none' || ctx.state !== 'running') return 0;
		const rate = ctx.sampleRate;
		const queued = this.script
			? this.scriptChunks.reduce((n, c) => n + c.length / 2, 0) - this.scriptAt / 2
			: Math.max(0, this.queued - (ctx.currentTime - this.reportTime) * rate);
		return Math.max(0, Math.floor(TARGET_SECONDS * rate - queued));
	}

	/** Interleaved stereo, signed 16 bit, mixed at `mixRate` Hz (played at the context's rate: they should be equal). */
	push(samples: Int16Array, mixRate: number): void {
		if (this.ctx) {
			this.stats.mixerRate = mixRate;
			this.stats.pitch = mixRate / this.ctx.sampleRate;
		}
		const f = new Float32Array(samples.length);
		let sq = 0;
		for (let i = 0; i < samples.length; i++) {
			const v = samples[i] / 32768;
			f[i] = v;
			sq += v * v;
		}
		const frames = samples.length / 2;
		this.stats.pushed += frames;
		this.sumSquares += sq;
		this.sumFrames += frames;
		if (this.ctx && this.sumFrames >= this.ctx.sampleRate) {
			this.stats.rms = Math.sqrt(this.sumSquares / (this.sumFrames * 2));
			this.sumSquares = 0;
			this.sumFrames = 0;
		}
		if (this.node) {
			this.node.port.postMessage(f, [f.buffer]);
			this.queued += frames;
		} else if (this.script) this.scriptChunks.push(f);
	}

	private scriptProcess(buffer: AudioBuffer): void {
		const l = buffer.getChannelData(0), r = buffer.getChannelData(1);
		for (let i = 0; i < l.length; i++) {
			const c = this.scriptChunks[0];
			if (!c) { l[i] = r[i] = 0; continue; }
			l[i] = c[this.scriptAt];
			r[i] = c[this.scriptAt + 1];
			this.scriptAt += 2;
			if (this.scriptAt >= c.length) { this.scriptChunks.shift(); this.scriptAt = 0; }
		}
		this.stats.played += l.length;
	}

	setMuted(muted: boolean): void {
		if (this.gain && this.ctx) this.gain.gain.setTargetAtTime(muted ? 0 : 1, this.ctx.currentTime, 0.02);
	}

	async suspend(paused: boolean): Promise<void> {
		if (!this.ctx) return;
		if (paused) await this.ctx.suspend();
		else await this.ctx.resume();
	}

	close(): void {
		this.node?.disconnect();
		this.script?.disconnect();
		void this.ctx?.close();
		if (Doom3Audio.latest === this) Doom3Audio.latest = null;
	}
}
