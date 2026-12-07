// The sound of the reef, synthesized with WebAudio: nothing is recorded.
//
// What a diver hears, from the bottom up:
//   * a low rumble that swells and fades: distant surf and the ocean's own noise, all below 150 Hz;
//   * the wash of waves on the surface overhead, every eight seconds or so, in step with the swell that sways the corals;
//   * the crackle: snapping shrimp. Thousands of them live in a reef, each click the collapse of a cavitation bubble:
//     a millisecond of broadband noise. Together they sound like frying; it is the signature of a healthy reef;
//   * bubbles: each one rings at a pitch set by its size (Minnaert: about 3.26 / radius Hz with the radius in metres),
//     a damped tone that rises a little as it leaves;
//   * now and then a fish's low knocking, and rarely a whale, far off;
//   * when the diver, swimming free, skims the bottom: the touch of a fin or a hand on what is there, a hiss of sand, the
//     clink of coral rubble, the rasp of rock, through the same water as everything else.
// Water carries low frequencies far and swallows the high ones, and everything reflects between the surface and the
// seabed: so all of it goes through a low-pass filter and a reverb whose impulse response is generated here too.

import type { Seabed } from './scene/terrain';

const rand = (lo: number, hi: number): number => lo + (hi - lo) * Math.random();

// The mix: the level of each continuous layer, and of the two paths out.
// Balanced by measurement (ReefAudio.render): about -21 dBFS RMS overall, the rumble no more than 6 dB over the rest.
const RUMBLE = 0.2, BODY = 0.17, WASH = 0.16, DRY = 0.8, WET = 0.55;
/** The diver's touches on the seabed, before the sea's low-pass. */
const TOUCH = 0.55;
/** Each seabed's level, relative to the others (rock's knock and rasp lie low, where the ear is less keen). */
const TOUCH_LEVEL: Record<Seabed, number> = { sand: 1, rubble: 0.75, rock: 3 };

/** The layers of the soundscape, for switching them on one at a time (the offline render that measures them). */
export type Layer = 'rumble' | 'body' | 'wash' | 'shrimp' | 'bubbles' | 'knocks' | 'whale';
export const LAYERS: Layer[] = ['rumble', 'body', 'wash', 'shrimp', 'bubbles', 'knocks', 'whale'];

export class ReefAudio {
	#ctx: BaseAudioContext | null = null;
	#master: GainNode | null = null;
	#dry: GainNode | null = null;
	#wet: GainNode | null = null;
	#timer: ReturnType<typeof setInterval> | null = null;
	#clicks: AudioBuffer[] = [];
	/** The seabed's touches (a few variants of each ground), the low thud of a bump, and where they go in: the sea's
	 *  low-pass, so that they are as muffled as everything else down here. */
	#touches: Record<Seabed, AudioBuffer[]> | null = null;
	#bump: AudioBuffer | null = null;
	#sea: BiquadFilterNode | null = null;
	#side = 1;
	#sources: AudioScheduledSourceNode[] = [];
	#muted = false;
	#layers = new Set<Layer>(LAYERS);
	// When the next of each event is due (context time).
	#nextClick = 0;
	#nextBubbles = 0;
	#nextKnock = 0;
	#nextWhale = 0;
	#volume = 1;

	get started(): boolean {
		return this.#ctx !== null;
	}

	get muted(): boolean {
		return this.#muted;
	}

	/** Builds the graph and starts it. Call from a click: browsers only let audio begin on a user's gesture. */
	async start(): Promise<void> {
		if (this.#ctx) return;
		const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
		if (!Ctx) return;
		const ctx = new Ctx();
		this.#build(ctx, 2.5);
		// Events are scheduled a little ahead of time, on the audio clock.
		this.#timer = setInterval(() => {
			if (ctx.state === 'running') this.#schedule(ctx, ctx.currentTime + 0.3);
		}, 120);
		if (ctx.state === 'suspended') await ctx.resume();
	}

	/**
	 * The same soundscape rendered faster than real time into a buffer, with all layers or only some: this is how the
	 * mix is measured (levels, spectrum, that every layer sounds) without anyone listening.
	 */
	static async render(seconds: number, layers: Layer[] = LAYERS, sampleRate = 48000): Promise<AudioBuffer> {
		const ctx = new OfflineAudioContext(2, Math.floor(seconds * sampleRate), sampleRate);
		const audio = new ReefAudio();
		audio.#layers = new Set(layers);
		audio.#build(ctx, 0.05);
		// Offline there is no clock to follow: schedule every event of the whole stretch at once.
		audio.#schedule(ctx, seconds);
		return ctx.startRendering();
	}

	/** One touch on the seabed alone (no other layer), through the sea's low-pass and reverb, rendered offline. */
	static async renderTouch(seabed: Seabed, strength: number, bump = false, sampleRate = 48000): Promise<AudioBuffer> {
		const ctx = new OfflineAudioContext(2, Math.floor(1.6 * sampleRate), sampleRate);
		const audio = new ReefAudio();
		audio.#layers = new Set();
		audio.#build(ctx, 0.001);
		audio.contact(seabed, strength, bump);
		return ctx.startRendering();
	}

	#build(ctx: BaseAudioContext, fadeIn: number): void {
		this.#ctx = ctx;
		const now = ctx.currentTime;
		const on = (layer: Layer): boolean => this.#layers.has(layer);

		// master <- limiter <- (dry + reverb) <- the sea's low-pass <- everything
		const master = (this.#master = ctx.createGain());
		master.gain.value = 0;
		master.gain.linearRampToValueAtTime(this.#muted ? 0 : this.#volume, now + fadeIn);
		const limiter = ctx.createDynamicsCompressor();
		limiter.threshold.value = -14;
		limiter.knee.value = 6;
		limiter.ratio.value = 8;
		limiter.attack.value = 0.002;
		limiter.release.value = 0.2;
		limiter.connect(master).connect(ctx.destination);
		const reverb = ctx.createConvolver();
		reverb.buffer = this.#impulse(ctx, 3.2);
		const dry = (this.#dry = ctx.createGain());
		const wet = (this.#wet = ctx.createGain());
		dry.gain.value = DRY;
		wet.gain.value = WET;
		dry.connect(limiter);
		wet.connect(reverb).connect(limiter);
		const sea = ctx.createBiquadFilter();
		sea.type = 'lowpass';
		sea.frequency.value = 2600;
		sea.Q.value = 0.4;
		sea.connect(dry);
		sea.connect(wet);
		this.#sea = sea;

		if (on('rumble')) {
			// The rumble: brown noise under 110 Hz, breathing slowly.
			const rumble = this.#noise(ctx, 'brown', 9);
			const rumbleLow = ctx.createBiquadFilter();
			rumbleLow.type = 'lowpass';
			rumbleLow.frequency.value = 110;
			const rumbleGain = ctx.createGain();
			rumbleGain.gain.value = RUMBLE;
			this.#lfo(ctx, 0.05, RUMBLE * 0.35, rumbleGain.gain);
			this.#lfo(ctx, 0.017, 30, rumbleLow.frequency);
			rumble.connect(rumbleLow).connect(rumbleGain).connect(sea);
		}
		if (on('body')) {
			// The body of the water: pink noise around 300 Hz, very quiet.
			const body = this.#noise(ctx, 'pink', 7);
			const bodyBand = ctx.createBiquadFilter();
			bodyBand.type = 'bandpass';
			bodyBand.frequency.value = 320;
			bodyBand.Q.value = 0.5;
			const bodyGain = ctx.createGain();
			bodyGain.gain.value = BODY;
			this.#lfo(ctx, 0.083, BODY * 0.4, bodyGain.gain);
			body.connect(bodyBand).connect(bodyGain).connect(sea);
		}
		if (on('wash')) {
			// Surface wash: a band of noise that rises and falls with the swell (0.75 rad/s, as in reef.ts) and drifts in pitch.
			const wash = this.#noise(ctx, 'pink', 11);
			const washBand = ctx.createBiquadFilter();
			washBand.type = 'bandpass';
			washBand.frequency.value = 900;
			washBand.Q.value = 0.7;
			const washGain = ctx.createGain();
			washGain.gain.value = WASH;
			this.#lfo(ctx, 0.75 / (2 * Math.PI), WASH * 0.75, washGain.gain);
			this.#lfo(ctx, 0.031, 350, washBand.frequency);
			const washPan = ctx.createStereoPanner();
			this.#lfo(ctx, 0.043, 0.6, washPan.pan);
			wash.connect(washBand).connect(washGain).connect(washPan).connect(sea);
		}

		// Shrimp clicks: a few variants of a millisecond of filtered noise, made once.
		for (let i = 0; i < 6; i++) this.#clicks.push(this.#click(ctx, rand(0.0012, 0.004), rand(2200, 5200)));
		const seabeds: Seabed[] = ['sand', 'rubble', 'rock'];
		this.#touches = Object.fromEntries(seabeds.map((s) => [s, [0, 1, 2, 3].map(() => touch(ctx, s))])) as Record<Seabed, AudioBuffer[]>;
		this.#bump = bumpThud(ctx);

		this.#nextClick = now + 0.3;
		this.#nextBubbles = now + rand(2, 5);
		this.#nextKnock = now + rand(6, 12);
		this.#nextWhale = now + rand(14, 22);
	}

	/**
	 * The diver touched the seabed (camera.ts): a brush of a fin or a hand along it, or a bump coming down onto it, on
	 * sand, rubble or rock. Left and right in turn; harder is louder; each time a different variant at a different rate.
	 */
	contact(seabed: Seabed, strength: number, bump: boolean): void {
		const ctx = this.#ctx;
		if (!ctx || !this.#touches || !this.#sea || (ctx instanceof AudioContext && ctx.state !== 'running')) return;
		this.#side = -this.#side;
		const play = (buffer: AudioBuffer, gain: number, pan: number): void => {
			const source = ctx.createBufferSource(), level = ctx.createGain(), place = ctx.createStereoPanner();
			source.buffer = buffer;
			source.playbackRate.value = rand(0.88, 1.12);
			level.gain.value = gain;
			place.pan.value = pan;
			source.connect(level).connect(place).connect(this.#sea!);
			source.start();
		};
		const variants = this.#touches[seabed];
		play(variants[Math.floor(Math.random() * variants.length)], TOUCH * TOUCH_LEVEL[seabed] * (0.35 + 0.65 * strength) * rand(0.85, 1.15), this.#side * 0.3);
		if (bump && this.#bump) play(this.#bump, TOUCH * (0.5 + 0.5 * strength), 0);
	}

	setMuted(muted: boolean): void {
		this.#muted = muted;
		const ctx = this.#ctx, master = this.#master;
		if (!ctx || !master) return;
		master.gain.cancelScheduledValues(ctx.currentTime);
		master.gain.setTargetAtTime(muted ? 0 : this.#volume, ctx.currentTime, 0.25);
	}

	/** Silences the reef while it is not shown, and brings it back. */
	async setActive(active: boolean): Promise<void> {
		const ctx = this.#ctx;
		if (!(ctx instanceof AudioContext) || ctx.state === 'closed') return;
		if (active && ctx.state === 'suspended') await ctx.resume();
		if (!active && ctx.state === 'running') await ctx.suspend();
	}

	async dispose(): Promise<void> {
		if (this.#timer) clearInterval(this.#timer);
		this.#timer = null;
		for (const s of this.#sources) {
			try { s.stop(); } catch { /* not started */ }
		}
		this.#sources = [];
		const ctx = this.#ctx;
		this.#ctx = this.#master = this.#dry = this.#wet = null;
		if (ctx instanceof AudioContext && ctx.state !== 'closed') await ctx.close();
	}

	// -- building blocks ------------------------------------------------------------------------------------------------

	/** A looping noise source, different in each ear. */
	#noise(ctx: BaseAudioContext, colour: 'brown' | 'pink', seconds: number): AudioBufferSourceNode {
		const length = Math.floor(ctx.sampleRate * seconds);
		const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
		for (let channel = 0; channel < 2; channel++) {
			const data = buffer.getChannelData(channel);
			if (colour === 'brown') {
				let last = 0;
				for (let i = 0; i < length; i++) {
					last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02;
					data[i] = last * 3.5;
				}
			} else {
				// Paul Kellet's pink noise filter.
				let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
				for (let i = 0; i < length; i++) {
					const white = Math.random() * 2 - 1;
					b0 = 0.99886 * b0 + white * 0.0555179; b1 = 0.99332 * b1 + white * 0.0750759; b2 = 0.969 * b2 + white * 0.153852;
					b3 = 0.8665 * b3 + white * 0.3104856; b4 = 0.55 * b4 + white * 0.5329522; b5 = -0.7616 * b5 - white * 0.016898;
					data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
					b6 = white * 0.115926;
				}
			}
			// Cross-fade the end into the start so that the loop has no seam.
			const fade = Math.floor(ctx.sampleRate * 0.5);
			for (let i = 0; i < fade; i++) {
				const t = i / fade;
				data[i] = data[i] * t + data[length - fade + i] * (1 - t);
			}
		}
		const source = ctx.createBufferSource();
		source.buffer = buffer;
		source.loop = true;
		source.loopEnd = (length - Math.floor(ctx.sampleRate * 0.5)) / ctx.sampleRate;
		source.start();
		this.#sources.push(source);
		return source;
	}

	/** A slow sine added to `param`. */
	#lfo(ctx: BaseAudioContext, hertz: number, depth: number, param: AudioParam): void {
		const osc = ctx.createOscillator();
		osc.frequency.value = hertz;
		const gain = ctx.createGain();
		gain.gain.value = depth;
		osc.connect(gain).connect(param);
		osc.start();
		this.#sources.push(osc);
	}

	/**
	 * The reverb of a shallow sea: sound bounces between the surface and the bottom. Decaying noise, darker as it decays,
	 * with a few early reflections.
	 */
	#impulse(ctx: BaseAudioContext, seconds: number): AudioBuffer {
		const length = Math.floor(ctx.sampleRate * seconds);
		const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
		for (let channel = 0; channel < 2; channel++) {
			const data = buffer.getChannelData(channel);
			let low = 0;
			for (let i = 0; i < length; i++) {
				const t = i / length;
				// A one-pole low-pass whose cutoff falls with time: the tail keeps only the lows.
				const k = 0.5 * Math.pow(1 - t, 3) + 0.02;
				low += k * (Math.random() * 2 - 1 - low);
				data[i] = low * Math.pow(1 - t, 2.4) * 1.6;
			}
			for (const [ms, gain] of [[23, 0.5], [41, -0.38], [67, 0.3], [110, -0.22], [173, 0.15]]) {
				const at = Math.floor((ms + channel * 7) * 0.001 * ctx.sampleRate);
				if (at < length) data[at] += gain;
			}
		}
		return buffer;
	}

	/** One shrimp snap: a burst of band-limited noise with an instant attack. */
	#click(ctx: BaseAudioContext, seconds: number, hertz: number): AudioBuffer {
		const length = Math.max(8, Math.floor(ctx.sampleRate * seconds * 4));
		const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
		const data = buffer.getChannelData(0);
		const decay = ctx.sampleRate * seconds;
		for (let i = 0; i < length; i++) {
			const ring = Math.sin((2 * Math.PI * hertz * i) / ctx.sampleRate);
			data[i] = (0.6 * (Math.random() * 2 - 1) + 0.6 * ring) * Math.exp(-i / decay);
		}
		return buffer;
	}

	#out(ctx: BaseAudioContext, pan: number, dry: number, wet: number): GainNode | null {
		if (!this.#dry || !this.#wet) return null;
		const input = ctx.createGain();
		const panner = ctx.createStereoPanner();
		panner.pan.value = pan;
		const toDry = ctx.createGain(), toWet = ctx.createGain();
		toDry.gain.value = dry;
		toWet.gain.value = wet;
		input.connect(panner);
		panner.connect(toDry).connect(this.#dry);
		panner.connect(toWet).connect(this.#wet);
		return input;
	}

	// -- events ---------------------------------------------------------------------------------------------------------

	/** Schedules every event due before `horizon` (context time). */
	#schedule(ctx: BaseAudioContext, horizon: number): void {
		const on = (layer: Layer): boolean => this.#layers.has(layer);
		while (this.#nextClick < horizon) {
			if (on('shrimp')) this.#snap(ctx, this.#nextClick);
			// About fourteen snaps a second, in flurries: the gaps are exponentially distributed and sometimes very short.
			const flurry = Math.random() < 0.3 ? 0.012 : 0.095;
			this.#nextClick += -Math.log(1 - Math.random()) * flurry + 0.002;
		}
		while (this.#nextBubbles < horizon) {
			if (on('bubbles')) this.#bubbles(ctx, this.#nextBubbles);
			this.#nextBubbles += rand(5, 13);
		}
		while (this.#nextKnock < horizon) {
			if (on('knocks')) this.#knock(ctx, this.#nextKnock);
			this.#nextKnock += rand(11, 26);
		}
		while (this.#nextWhale < horizon) {
			if (on('whale')) this.#whale(ctx, this.#nextWhale);
			this.#nextWhale += rand(45, 95);
		}
	}

	#snap(ctx: BaseAudioContext, when: number): void {
		// Most shrimp are far away (quiet, all reverb); a few are close.
		const near = Math.pow(Math.random(), 5);
		const out = this.#out(ctx, rand(-0.9, 0.9), 0.25 + 0.75 * near, 0.5);
		if (!out) return;
		const source = ctx.createBufferSource();
		source.buffer = this.#clicks[Math.floor(Math.random() * this.#clicks.length)];
		source.playbackRate.value = rand(0.75, 1.4);
		const gain = ctx.createGain();
		gain.gain.value = 0.09 + 0.34 * near;
		// The far ones lose their top end in the water.
		const filter = ctx.createBiquadFilter();
		filter.type = 'lowpass';
		filter.frequency.value = 2500 + 9000 * near;
		// Past the sea's low-pass: a snap is the one bright sound down here.
		source.connect(filter).connect(gain).connect(out);
		source.start(when);
	}

	/** A stream of bubbles: a few dozen damped tones, each rising in pitch, the stream itself drifting upward. */
	#bubbles(ctx: BaseAudioContext, when: number): void {
		const out = this.#out(ctx, rand(-0.7, 0.7), 0.6, 0.5);
		if (!out) return;
		const count = Math.floor(rand(8, 32)), loud = rand(0.16, 0.36);
		let t = when;
		for (let i = 0; i < count; i++) {
			const radius = rand(0.0025, 0.009);                       // metres
			const pitch = 3.26 / radius;
			const length = rand(0.035, 0.09);
			const osc = ctx.createOscillator();
			osc.frequency.setValueAtTime(pitch, t);
			osc.frequency.exponentialRampToValueAtTime(pitch * rand(1.15, 1.6), t + length);
			const gain = ctx.createGain();
			gain.gain.setValueAtTime(0, t);
			gain.gain.linearRampToValueAtTime(loud * rand(0.4, 1) * (radius / 0.009), t + 0.004);
			gain.gain.exponentialRampToValueAtTime(0.0001, t + length);
			osc.connect(gain).connect(out);
			osc.start(t);
			osc.stop(t + length + 0.02);
			t += rand(0.025, 0.16) * (0.6 + i / count);
		}
	}

	/** A fish's drumming: a short train of low thumps (damselfish and groupers do this with their swim bladder). */
	#knock(ctx: BaseAudioContext, when: number): void {
		const out = this.#out(ctx, rand(-0.6, 0.6), 0.5, 0.8);
		if (!out) return;
		const pulses = Math.floor(rand(3, 8)), pitch = rand(70, 130), gap = rand(0.07, 0.13), loud = rand(0.2, 0.4);
		for (let i = 0; i < pulses; i++) {
			const t = when + i * gap;
			const osc = ctx.createOscillator();
			osc.frequency.setValueAtTime(pitch * 1.6, t);
			osc.frequency.exponentialRampToValueAtTime(pitch, t + 0.04);
			const gain = ctx.createGain();
			gain.gain.setValueAtTime(0, t);
			gain.gain.linearRampToValueAtTime(loud, t + 0.006);
			gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.07);
			osc.connect(gain).connect(out);
			osc.start(t);
			osc.stop(t + 0.1);
		}
	}

	/** A whale, kilometres away: a slow moan that slides in pitch, with a fainter overtone, nearly all reverb. */
	#whale(ctx: BaseAudioContext, when: number): void {
		const out = this.#out(ctx, rand(-0.5, 0.5), 0.12, 1.0);
		if (!out) return;
		const notes = Math.floor(rand(1, 4));
		let t = when;
		for (let n = 0; n < notes; n++) {
			const length = rand(1.8, 4.2), from = rand(110, 240), to = from * rand(0.7, 1.7);
			const filter = ctx.createBiquadFilter();
			filter.type = 'lowpass';
			filter.frequency.value = 600;
			const gain = ctx.createGain();
			gain.gain.setValueAtTime(0, t);
			gain.gain.linearRampToValueAtTime(0.22, t + length * 0.3);
			gain.gain.setValueAtTime(0.22, t + length * 0.6);
			gain.gain.linearRampToValueAtTime(0, t + length);
			filter.connect(gain).connect(out);
			const vibrato = ctx.createOscillator();
			vibrato.frequency.value = rand(3.5, 5.5);
			const depth = ctx.createGain();
			depth.gain.value = from * 0.012;
			vibrato.connect(depth);
			for (const [harmonic, level] of [[1, 1], [2, 0.3], [3, 0.12]]) {
				const osc = ctx.createOscillator();
				osc.type = harmonic === 1 ? 'triangle' : 'sine';
				osc.frequency.setValueAtTime(from * harmonic, t);
				osc.frequency.exponentialRampToValueAtTime(to * harmonic, t + length * 0.8);
				depth.connect(osc.frequency);
				const level_ = ctx.createGain();
				level_.gain.value = level;
				osc.connect(level_).connect(filter);
				osc.start(t);
				osc.stop(t + length + 0.05);
			}
			vibrato.start(t);
			vibrato.stop(t + length + 0.05);
			t += length + rand(0.4, 1.6);
		}
	}
}

// -- touching the bottom --------------------------------------------------------------------------------------------
// Made once per context, sample by sample: filtered noise for the hiss and rasp, damped sines for what clinks or knocks.

/** A second-order filter (Robert Bristow-Johnson's formulas), in place. */
function filter(data: Float32Array, rate: number, type: 'lowpass' | 'bandpass' | 'highpass', frequency: number, q: number): Float32Array {
	const w = (2 * Math.PI * frequency) / rate, c = Math.cos(w), alpha = Math.sin(w) / (2 * q);
	const [b0, b1, b2] = type === 'lowpass' ? [(1 - c) / 2, 1 - c, (1 - c) / 2] : type === 'highpass' ? [(1 + c) / 2, -(1 + c), (1 + c) / 2] : [alpha, 0, -alpha];
	const a0 = 1 + alpha, a1 = -2 * c, a2 = 1 - alpha;
	let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
	for (let i = 0; i < data.length; i++) {
		const x = data[i], y = (b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
		x2 = x1; x1 = x; y2 = y1; y1 = y;
		data[i] = y;
	}
	return data;
}

/** Adds noise coloured by `colour` at `at` seconds: rising over `attack`, dying with time constant `decay`. */
function hiss(out: Float32Array, rate: number, at: number, attack: number, decay: number, loud: number, colour: (n: Float32Array) => Float32Array): void {
	const start = Math.floor(at * rate), n = Math.min(out.length - start, Math.floor((attack + 6 * decay) * rate));
	if (n <= 0) return;
	const noise = new Float32Array(n);
	for (let i = 0; i < n; i++) noise[i] = Math.random() * 2 - 1;
	colour(noise);
	for (let i = 0; i < n; i++) {
		const t = i / rate;
		out[start + i] += noise[i] * (t < attack ? (t / attack) ** 2 : Math.exp(-(t - attack) / decay)) * loud;
	}
}

/** Adds a damped sine at `at` seconds. */
function knock(out: Float32Array, rate: number, at: number, frequency: number, decay: number, loud: number): void {
	const start = Math.floor(at * rate), n = Math.min(out.length - start, Math.floor(decay * 7 * rate));
	for (let i = 0; i < n; i++) out[start + i] += Math.sin((2 * Math.PI * frequency * i) / rate) * Math.exp(-i / (decay * rate)) * Math.min(1, i / (0.0008 * rate)) * loud;
}

/** One touch on the seabed, peaking at 0.7. */
function touch(ctx: BaseAudioContext, seabed: Seabed): AudioBuffer {
	const rate = ctx.sampleRate, out = new Float32Array(Math.floor(0.5 * rate));
	if (seabed === 'sand') {
		// Sand: a soft hiss as the grains are swept, a puff of the cloud lifting, many fine grains under it.
		hiss(out, rate, 0.005, rand(0.03, 0.06), rand(0.07, 0.11), 1.4, (n) => filter(filter(n, rate, 'bandpass', rand(500, 800), 0.6), rate, 'lowpass', 2200, 0.7));
		hiss(out, rate, 0.002, 0.01, 0.06, 0.6, (n) => filter(n, rate, 'lowpass', 300, 0.8));
		for (let k = 0; k < 30; k++) hiss(out, rate, 0.01 + 0.18 * Math.random() ** 1.4, 0.0003, rand(0.0008, 0.003), rand(0.05, 0.25), (n) => filter(n, rate, 'bandpass', rand(1500, 3500), 1.2));
	} else if (seabed === 'rubble') {
		// Rubble: bits of dead coral knocked together, clinking; a scrape under them.
		hiss(out, rate, 0.004, 0.012, 0.05, 0.6, (n) => filter(n, rate, 'bandpass', rand(900, 1400), 0.9));
		for (let k = 0, count = 6 + Math.floor(Math.random() * 6); k < count; k++) knock(out, rate, 0.006 + 0.22 * Math.random() ** 1.3, rand(1200, 3600), rand(0.002, 0.006), rand(0.15, 0.45));
		for (let k = 0; k < 3; k++) knock(out, rate, 0.004 + 0.12 * Math.random(), rand(500, 900), rand(0.004, 0.008), rand(0.15, 0.3));
	} else {
		// Rock: a dull knock, then the rasp of a fin edge over its rough, crusted face.
		knock(out, rate, 0.004, rand(150, 200), 0.02, 0.6);
		knock(out, rate, 0.004, rand(380, 480), 0.01, 0.3);
		hiss(out, rate, 0.008, 0.02, 0.06, 0.5, (n) => filter(n, rate, 'bandpass', rand(800, 1200), 1.2));
		for (let k = 0; k < 45; k++) hiss(out, rate, 0.01 + 0.17 * Math.random(), 0.0003, rand(0.001, 0.003), rand(0.1, 0.35), (n) => filter(n, rate, 'bandpass', rand(700, 2200), 1.5));
	}
	return monoBuffer(ctx, out);
}

/** The body coming down onto the bottom: a low, soft thud. */
function bumpThud(ctx: BaseAudioContext): AudioBuffer {
	const rate = ctx.sampleRate, out = new Float32Array(Math.floor(0.4 * rate));
	knock(out, rate, 0.003, 62, 0.06, 1);
	hiss(out, rate, 0.003, 0.004, 0.05, 0.5, (n) => filter(n, rate, 'lowpass', 350, 0.8));
	return monoBuffer(ctx, out);
}

function monoBuffer(ctx: BaseAudioContext, data: Float32Array): AudioBuffer {
	let max = 1e-9;
	for (const v of data) max = Math.max(max, Math.abs(v));
	for (let i = 0; i < data.length; i++) data[i] *= 0.7 / max;
	const buffer = ctx.createBuffer(1, data.length, ctx.sampleRate);
	buffer.copyToChannel(data as Float32Array<ArrayBuffer>, 0);
	return buffer;
}

