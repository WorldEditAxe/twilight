// The soundscape of the alley, synthesized: no samples, only noise, oscillators and filters.
//
// Every source that has a place in the scene (awnings, drips, transformers, bar doors, vending machines, vents, the
// train) goes through a PannerNode and is heard from where the camera is; rain, traffic and the far siren are diffuse
// stereo beds. The same graph runs live (an AudioContext) and offline (an OfflineAudioContext, to measure the mix).
//
//   layers ──▶ bus ──▶ low cut ──▶ high shelf ──▶ compressor ──▶ master gain ──▶ soft clip ──▶ destination

import { TRAIN, trainX, DEFAULT_SOUND_MAP } from './scene/timeline';
import type { SoundMap, Vec3 } from './scene/timeline';
import type { Surface } from './scene/physics';
import { STEP_RATE, synthesizeSteps, synthesizeStepsOffThread, type StepSounds } from './footsteps';

export interface Listener {
	position: Vec3;
	forward: Vec3;
	up: Vec3;
}

export const LAYERS = ['rain', 'awning', 'drips', 'traffic', 'train', 'neon', 'music', 'vending', 'siren', 'steam'] as const;
export type Layer = (typeof LAYERS)[number];

export interface Soundscape {
	/**
	 * Call every frame (live) or at intervals (offline): moves the listener and the train (position and doppler from
	 * `trainX(sceneTime)`) and schedules the one-shots (drips, clacks, notes, sirens) a little ahead. `at` is the
	 * context time the update is for: the current time by default, a future time to lay a whole render out in advance.
	 */
	update(listener: Listener, sceneTime: number, at?: number): void;
	stop(): void;
}

export interface Measure {
	rmsDb: number;
	peakDb: number;
}

/** How loud each layer is in the mix (linear, before the master chain). The rain is the bed; the train is the event. */
const MIX: Record<Layer, number> = {
	rain: 0.19,
	awning: 1,
	drips: 0.5,
	traffic: 0.13,
	train: 0.75,
	neon: 0.16,
	music: 0.3,
	vending: 0.07,
	siren: 0.035,
	steam: 0.15
};
const MASTER_GAIN = 1.35;
/** The soft clipper is linear up to KNEE and never goes above CEILING (-1.4 dBFS). */
const CLIP_KNEE = 0.6;
const CLIP_CEILING = 0.85;

const SOUND_SPEED = 343;
/** One-shots are scheduled this far ahead of the update's time. */
const LOOK_AHEAD = 0.3;
/** Panners per kind of source: with more places than this in the map, the nearest ones to the listener sound. */
const MAX_VOICES = 4;

type Rng = () => number;

/** A small seeded generator (mulberry32): the same seed renders the same sound. */
function mulberry32(seed: number): Rng {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

const hash01 = (i: number): number => {
	const s = Math.sin(i * 12.9898 + 4.1) * 43758.5453;
	return s - Math.floor(s);
};
const distance = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const smooth = (x: number): number => {
	const t = Math.min(1, Math.max(0, x));
	return t * t * (3 - 2 * t);
};
const midi = (note: number): number => 440 * 2 ** ((note - 69) / 12);

function chain(...nodes: AudioNode[]): AudioNode {
	for (let i = 0; i + 1 < nodes.length; i++) nodes[i].connect(nodes[i + 1]);
	return nodes[nodes.length - 1];
}

function place(panner: PannerNode, p: Vec3, at: number): void {
	if (panner.positionX) {
		panner.positionX.setValueAtTime(p[0], at);
		panner.positionY.setValueAtTime(p[1], at);
		panner.positionZ.setValueAtTime(p[2], at);
	} else panner.setPosition(p[0], p[1], p[2]);
}

/** The nodes of one soundscape: creates them, remembers them, and takes them all down in `stop()`. */
class Graph {
	private readonly nodes: AudioNode[] = [];
	private readonly sources = new Set<AudioScheduledSourceNode>();
	private readonly last = new WeakMap<AudioParam, number>();
	readonly t0: number;

	constructor(
		readonly ctx: BaseAudioContext,
		readonly hrtf: boolean
	) {
		this.t0 = ctx.currentTime;
	}

	keep<T extends AudioNode>(node: T): T {
		this.nodes.push(node);
		return node;
	}

	gain(value: number): GainNode {
		const node = this.keep(this.ctx.createGain());
		node.gain.value = value;
		return node;
	}

	filter(type: BiquadFilterType, frequency: number, q = 0.707, gainDb = 0): BiquadFilterNode {
		const node = this.keep(this.ctx.createBiquadFilter());
		node.type = type;
		node.frequency.value = frequency;
		node.Q.value = q;
		node.gain.value = gainDb;
		return node;
	}

	/** An oscillator that runs for the life of the graph. */
	osc(type: OscillatorType, frequency: number): OscillatorNode {
		const node = this.keep(this.ctx.createOscillator());
		node.type = type;
		node.frequency.value = frequency;
		node.start(this.t0);
		this.sources.add(node);
		return node;
	}

	/** A looping buffer that runs for the life of the graph, started `offset` (0..1) of the way into it. */
	loop(buffer: AudioBuffer, rate = 1, offset = 0): AudioBufferSourceNode {
		const node = this.keep(this.ctx.createBufferSource());
		node.buffer = buffer;
		node.loop = true;
		node.playbackRate.value = rate;
		node.start(this.t0, offset * buffer.duration);
		this.sources.add(node);
		return node;
	}

	/** A slow oscillator added to a parameter: `param` wobbles by ±`depth` around its value. */
	lfo(param: AudioParam, frequency: number, depth: number): void {
		chain(this.osc('sine', frequency), this.gain(depth)).connect(param);
	}

	/** Registers a started one-shot: when it ends, it and the nodes after it (`tail`) are disconnected. */
	shot(source: AudioScheduledSourceNode, ...tail: AudioNode[]): void {
		this.sources.add(source);
		source.onended = () => {
			this.sources.delete(source);
			source.disconnect();
			for (const node of tail) node.disconnect();
		};
	}

	/** Moves a parameter towards `value` smoothly; does nothing when it is already going there. */
	glide(param: AudioParam, value: number, at: number, timeConstant = 0.05): void {
		const before = this.last.get(param);
		if (before !== undefined && Math.abs(before - value) <= 1e-5 * Math.max(1, Math.abs(value))) return;
		this.last.set(param, value);
		param.setTargetAtTime(value, at, timeConstant);
	}

	stop(): void {
		for (const source of this.sources) {
			source.onended = null;
			try {
				source.stop();
			} catch {
				// Not started or already stopped.
			}
			source.disconnect();
		}
		this.sources.clear();
		for (const node of this.nodes) node.disconnect();
		this.nodes.length = 0;
	}
}

// ---- Generated buffers ----------------------------------------------------------------------------------------------

/** White noise, each channel its own (so a stereo one is decorrelated: wide, with no centre). */
function noiseBuffer(ctx: BaseAudioContext, rng: Rng, seconds: number, channels: number): AudioBuffer {
	const buffer = ctx.createBuffer(channels, Math.floor(seconds * ctx.sampleRate), ctx.sampleRate);
	for (let c = 0; c < channels; c++) {
		const data = buffer.getChannelData(c);
		for (let i = 0; i < data.length; i++) data[i] = rng() * 2 - 1;
	}
	return buffer;
}

/**
 * Raindrops: `perSecond` tiny decaying noise bursts at random times, a few loud and most of them soft. Wrapped around
 * the end so the loop has no seam.
 */
function dropsBuffer(ctx: BaseAudioContext, rng: Rng, seconds: number, channels: number, perSecond: number, minMs: number, maxMs: number, power: number): AudioBuffer {
	const rate = ctx.sampleRate;
	const buffer = ctx.createBuffer(channels, Math.floor(seconds * rate), rate);
	for (let c = 0; c < channels; c++) {
		const data = buffer.getChannelData(c);
		for (let n = Math.floor(seconds * perSecond); n > 0; n--) {
			const start = Math.floor(rng() * data.length);
			const length = Math.max(2, Math.floor((rate * (minMs + rng() * (maxMs - minMs))) / 1000));
			const amplitude = rng() ** power;
			for (let i = 0; i < length; i++) data[(start + i) % data.length] += amplitude * (rng() * 2 - 1) * Math.exp((-5 * i) / length);
		}
	}
	return buffer;
}

/** A control signal for a failing neon tube: about 1 with a nervous ripple, and now and then a short brown-out. */
function flickerBuffer(ctx: BaseAudioContext, rng: Rng, seconds: number): AudioBuffer {
	const rate = ctx.sampleRate;
	const buffer = ctx.createBuffer(1, Math.floor(seconds * rate), rate);
	const data = buffer.getChannelData(0);
	const segment = Math.floor(rate / 100);
	let target = 1;
	let value = 1;
	let dropout = 0;
	for (let i = 0; i < data.length; i++) {
		if (i % segment === 0) {
			if (dropout > 0) dropout--;
			else if (rng() < 0.012 && i < data.length - rate / 2) dropout = 3 + Math.floor(rng() * 8);
			target = dropout > 0 ? 0.2 + 0.3 * rng() : 0.9 + 0.2 * rng();
		}
		value += (target - value) * 0.01;
		data[i] = value;
	}
	return buffer;
}

/** A wheel over a rail joint: a click, a low thump of the axle, a short ring of the rail. */
function clackBuffer(ctx: BaseAudioContext, rng: Rng): AudioBuffer {
	const rate = ctx.sampleRate;
	const buffer = ctx.createBuffer(1, Math.floor(0.14 * rate), rate);
	const data = buffer.getChannelData(0);
	let low = 0;
	for (let i = 0; i < data.length; i++) {
		const t = i / rate;
		low += (rng() * 2 - 1 - low) * 0.25;
		data[i] = low * Math.exp(-t / 0.007) + 0.8 * Math.sin(2 * Math.PI * 135 * t) * Math.exp(-t / 0.03) + 0.12 * Math.sin(2 * Math.PI * 1870 * t) * Math.exp(-t / 0.018);
	}
	return buffer;
}

/** The impulse response of a city at night: two seconds of noise dying away and getting duller. */
function reverbBuffer(ctx: BaseAudioContext, rng: Rng): AudioBuffer {
	const rate = ctx.sampleRate;
	const buffer = ctx.createBuffer(2, Math.floor(2.4 * rate), rate);
	for (let c = 0; c < 2; c++) {
		const data = buffer.getChannelData(c);
		let low = 0;
		for (let i = 0; i < data.length; i++) {
			const t = i / rate;
			low += (rng() * 2 - 1 - low) * (0.5 * Math.exp(-t / 0.8) + 0.05);
			data[i] = low * Math.exp(-t / 0.45) * Math.min(1, t / 0.02);
		}
	}
	return buffer;
}

// ---- Placed sources -------------------------------------------------------------------------------------------------

interface Voice {
	/** What plays here connects to this. */
	input: GainNode;
	panner: PannerNode;
	/** The place in the map this voice sounds from, and the one it is moving to (the same unless it is swapping). */
	index: number;
	next: number;
	/** When the voice, faded out, jumps to `next`; -1 when it is not swapping. */
	swapAt: number;
}

/**
 * A few panners for many places: each voice sits at one of the nearest places to the listener. When the listener
 * walks away from one and towards another, the voice fades out, jumps, and fades back in: no click.
 */
class Pool {
	readonly voices: Voice[] = [];
	private primed = false;
	private seen: Vec3 = [0, 0, 0];

	constructor(
		private readonly g: Graph,
		private readonly positions: Vec3[],
		out: AudioNode,
		refDistance: number,
		rolloff: number,
		hrtf = false
	) {
		for (let i = 0; i < Math.min(positions.length, MAX_VOICES); i++) {
			const input = g.gain(1);
			const panner = g.keep(g.ctx.createPanner());
			panner.panningModel = hrtf && g.hrtf ? 'HRTF' : 'equalpower';
			panner.distanceModel = 'inverse';
			panner.refDistance = refDistance;
			panner.rolloffFactor = rolloff;
			place(panner, positions[i], g.t0);
			chain(input, panner, out);
			this.voices.push({ input, panner, index: i, next: i, swapAt: -1 });
		}
	}

	follow(p: Vec3, at: number): void {
		const { voices, positions } = this;
		if (positions.length <= voices.length) return;
		const swapping = voices.some((v) => v.swapAt >= 0);
		if (this.primed && !swapping && distance(p, this.seen) < 0.2) return;
		this.seen = [p[0], p[1], p[2]];
		const d = positions.map((q) => distance(p, q));
		const nearest = d
			.map((_, i) => i)
			.sort((a, b) => d[a] - d[b])
			.slice(0, voices.length);
		if (!this.primed) {
			this.primed = true;
			voices.forEach((v, i) => {
				v.index = v.next = nearest[i];
				place(v.panner, positions[v.index], at);
			});
			return;
		}
		const held = new Set(voices.map((v) => v.next));
		for (const v of voices) {
			if (v.swapAt >= 0) {
				if (at < v.swapAt) continue;
				place(v.panner, positions[v.next], at);
				v.index = v.next;
				v.swapAt = -1;
				v.input.gain.setTargetAtTime(1, at, 0.08);
				continue;
			}
			if (nearest.includes(v.index)) continue;
			const candidate = nearest.find((i) => !held.has(i));
			// Half a metre of hysteresis, or a listener standing between two places would make the voice flap.
			if (candidate === undefined || d[candidate] + 0.5 > d[v.index]) continue;
			held.delete(v.index);
			held.add(candidate);
			v.next = candidate;
			v.swapAt = at + 0.35;
			v.input.gain.setTargetAtTime(0, at, 0.06);
		}
	}
}

// ---- The layers -----------------------------------------------------------------------------------------------------

/** What a layer is built from. */
interface Kit {
	g: Graph;
	map: SoundMap;
	rng: Rng;
	/** Five seconds of white noise, mono and decorrelated stereo. */
	mono: AudioBuffer;
	stereo: AudioBuffer;
	bufferRng: Rng;
}
/** A layer's per-update work, if it has any. */
type Update = (listener: Listener, sceneTime: number, at: number) => void;
type Build = (kit: Kit, out: AudioNode) => Update | void;

/**
 * Rain, the bed: band-limited stereo noise (the far roar of the whole city being rained on), swelling and dulling
 * slowly with the gusts, a darker body under it, and on top the patter of single drops on the ground nearby.
 */
const rain: Build = ({ g, stereo, bufferRng }, out) => {
	const ctx = g.ctx;
	const lowpass = g.filter('lowpass', 2600, 0.5);
	const bed = g.gain(0.5);
	chain(g.loop(stereo), g.filter('highpass', 380, 0.5), lowpass, bed, out);
	// Two gusts of unrelated periods: the sum never quite repeats.
	g.lfo(bed.gain, 0.071, 0.09);
	g.lfo(bed.gain, 0.173, 0.05);
	g.lfo(lowpass.frequency, 0.071, 450);
	g.lfo(lowpass.frequency, 0.113, 250);
	chain(g.loop(stereo, 0.61, 0.5), g.filter('lowpass', 480, 0.6), g.gain(0.55), out);
	// Drops on the asphalt and in the puddles: dense, bright, but rolled off before it hisses.
	const patter = dropsBuffer(ctx, bufferRng, 7, 2, 420, 0.6, 3.5, 3);
	chain(g.loop(patter), g.filter('highpass', 1900, 0.6), g.filter('lowpass', 6500, 0.5), g.gain(0.8), out);
};

/**
 * Rain on the metal awnings: a stream of random hits rings three narrow resonators (the modes of a steel sheet, not
 * harmonic) and a wide one for the slap of the water itself. One set per awning, tuned a little differently.
 */
const awning: Build = ({ g, map, rng, bufferRng }, out) => {
	const pool = new Pool(g, map.awnings, out, 2, 1.2, true);
	if (pool.voices.length === 0) return;
	const hits = dropsBuffer(g.ctx, bufferRng, 6, 1, 130, 1, 4, 1);
	const modes = [1, 1.83, 2.71, 4.14];
	for (const voice of pool.voices) {
		const source = g.loop(hits, 0.9 + 0.25 * rng(), rng());
		const tune = 205 * (0.85 + 0.4 * rng());
		modes.forEach((mode, i) => {
			chain(source, g.filter('bandpass', tune * mode, 12 + 4 * i), g.gain(9 / (1 + 0.4 * i)), voice.input);
		});
		chain(source, g.filter('bandpass', 900, 1), g.gain(0.25), voice.input);
	}
	return (listener, _sceneTime, at) => pool.follow(listener.position, at);
};

/**
 * Drips into puddles: each one a sine that dips and then chirps upwards while it dies in a tenth of a second (the
 * bubble the drop traps under the water gets stiffer as it shrinks). Every drip place has its own pitch and pace.
 */
const drips: Build = ({ g, map, rng }, out) => {
	const ctx = g.ctx;
	const pool = new Pool(g, map.drips, out, 1.5, 1, true);
	if (pool.voices.length === 0) return;
	const next = pool.voices.map(() => g.t0 + 0.2 + rng() * 1.2);
	const plip = (voice: Voice, t: number, amplitude: number): void => {
		const f = (850 + 750 * rng()) * (0.75 + 0.6 * hash01(voice.index));
		const osc = ctx.createOscillator();
		const envelope = ctx.createGain();
		osc.frequency.setValueAtTime(f * 1.15, t);
		osc.frequency.exponentialRampToValueAtTime(f * 0.86, t + 0.012);
		osc.frequency.exponentialRampToValueAtTime(f * 1.9, t + 0.1);
		envelope.gain.setValueAtTime(0, t);
		envelope.gain.linearRampToValueAtTime(amplitude, t + 0.003);
		envelope.gain.exponentialRampToValueAtTime(0.001, t + 0.11);
		chain(osc, envelope, voice.input);
		osc.start(t);
		osc.stop(t + 0.12);
		g.shot(osc, envelope);
	};
	return (listener, _sceneTime, at) => {
		pool.follow(listener.position, at);
		pool.voices.forEach((voice, i) => {
			if (next[i] < at) next[i] = at + rng() * 0.3;
			while (next[i] < at + LOOK_AHEAD) {
				if (voice.swapAt < 0) {
					const amplitude = 0.35 + 0.65 * rng();
					plip(voice, next[i], amplitude);
					// Often a smaller drop follows the first.
					if (rng() < 0.3) plip(voice, next[i] + 0.07 + 0.08 * rng(), amplitude * 0.5);
				}
				next[i] += 0.3 - 0.9 * Math.log(1 - rng());
			}
		});
	};
};

/**
 * The city beyond the alley: a rumble with no direction (noise under 150 Hz, and a hum of everything above it), and
 * every few seconds a car on the wet avenue: a swell of low-passed noise that crosses from one side to the other.
 */
const traffic: Build = ({ g, rng, mono, stereo }, out) => {
	const ctx = g.ctx;
	chain(g.loop(stereo, 0.5, 0.2), g.filter('lowpass', 130, 0.7), g.gain(1.6), out);
	const hum = g.gain(0.4);
	chain(g.loop(stereo, 0.8, 0.7), g.filter('lowpass', 420, 0.5), hum, out);
	g.lfo(hum.gain, 0.05, 0.12);
	const bell = new Float32Array(33);
	for (let i = 0; i < bell.length; i++) bell[i] = Math.sin((Math.PI * i) / (bell.length - 1)) ** 2;
	let next = g.t0 + 0.5 + rng() * 2;
	return (_listener, _sceneTime, at) => {
		if (next < at) next = at;
		while (next < at + LOOK_AHEAD) {
			const t = next;
			const seconds = 5 + 4 * rng();
			const side = rng() < 0.5 ? -1 : 1;
			const source = ctx.createBufferSource();
			source.buffer = mono;
			source.loop = true;
			// Tyres on a wet road: the hiss rises as the car comes and falls, lower, as it leaves.
			const band = ctx.createBiquadFilter();
			band.type = 'bandpass';
			band.Q.value = 0.6;
			const centre = 380 + 300 * rng();
			band.frequency.setValueAtTime(centre * 0.7, t);
			band.frequency.linearRampToValueAtTime(centre * 1.25, t + seconds * 0.5);
			band.frequency.linearRampToValueAtTime(centre * 0.6, t + seconds);
			const swell = ctx.createGain();
			swell.gain.value = 0;
			const level = 0.5 + 0.5 * rng();
			swell.gain.setValueCurveAtTime(bell.map((v) => v * level), t, seconds);
			const pan = ctx.createStereoPanner();
			pan.pan.setValueAtTime(-0.7 * side, t);
			pan.pan.linearRampToValueAtTime(0.7 * side, t + seconds);
			chain(source, band, swell, pan, out);
			source.start(t, rng() * mono.duration);
			source.stop(t + seconds + 0.05);
			g.shot(source, band, swell, pan);
			next += 3.5 + 6 * rng();
		}
	};
};

/** Rail joints, in metres: with 20 m/s, a "ta-tak" every 0.625 s. And the two axles of a bogie, and the next bogie. */
const JOINT = 12.5;
const CLACKS: [number, number][] = [
	[0, 1],
	[2.2, 0.85],
	[6.4, 0.5],
	[8.6, 0.4]
];
/** The train is as loud as its sources up to this distance (m), then falls as 1/d. */
const TRAIN_NEAR = 14;
const WHINE = 430;

/**
 * The train on the viaduct: wheels on rails (a low rumble, a mid roar, a thin hiss of steel), the clack of the rail
 * joints at the rate the speed sets, and the whine of the traction motors. It is one source at the middle of the train.
 * A PannerNode places it but has no doppler, so the pitch is ours: every frequency of the train is multiplied by
 * c / (c + v), v the speed at which the train's distance to the listener grows. Far away, air and walls dull it.
 */
const train: Build = ({ g, rng, mono, bufferRng }, out) => {
	const ctx = g.ctx;
	const clack = clackBuffer(ctx, bufferRng);
	const sum = g.gain(1);
	const air = g.filter('lowpass', 800, 0.5);
	const level = g.gain(0);
	const panner = g.keep(ctx.createPanner());
	panner.panningModel = g.hrtf ? 'HRTF' : 'equalpower';
	panner.rolloffFactor = 0; // the distance is in `level` and `air`
	place(panner, [TRAIN.from, TRAIN.y, TRAIN.z], g.t0);
	// A shudder in everything, as the cars rock.
	const rock = g.gain(1);
	g.lfo(rock.gain, 3.1, 0.25);
	chain(sum, rock, air, level, panner, out);

	// [filter, its frequency at rest]: all of them follow the doppler factor.
	const bands: [BiquadFilterNode, number][] = [];
	const noise = (type: BiquadFilterType, frequency: number, q: number, gain: number, offset: number): void => {
		const filter = g.filter(type, frequency, q);
		bands.push([filter, frequency]);
		chain(g.loop(mono, 1, offset), filter, g.gain(gain), sum);
	};
	noise('lowpass', 150, 0.9, 2.6, 0);
	noise('bandpass', 560, 0.8, 0.9, 0.3);
	noise('bandpass', 2700, 2.5, 0.16, 0.6);

	const motor = g.osc('triangle', WHINE);
	const overtone = g.osc('sawtooth', WHINE * 2.005);
	chain(motor, g.gain(0.13), sum);
	chain(overtone, g.filter('lowpass', 1800, 0.7), g.gain(0.025), sum);

	const interval = JOINT / TRAIN.speed;
	let pass = NaN;
	let joint = 0;
	return (listener, sceneTime, at) => {
		const x = trainX(sceneTime);
		if (x === null) {
			g.glide(level.gain, 0, at, 0.1);
			return;
		}
		const p = listener.position;
		const dx = x - p[0];
		const d = Math.hypot(dx, TRAIN.y - p[1], TRAIN.z - p[2]) || 1;
		const receding = (TRAIN.speed * dx) / d;
		const doppler = SOUND_SPEED / (SOUND_SPEED + receding);
		const tau = ((sceneTime % TRAIN.period) + TRAIN.period) % TRAIN.period;
		const fade = smooth(tau / 1.5) * smooth((TRAIN.pass - tau) / 1.5);

		if (panner.positionX) g.glide(panner.positionX, x, at, 0.03);
		else panner.setPosition(x, TRAIN.y, TRAIN.z);
		g.glide(level.gain, (fade * TRAIN_NEAR) / Math.max(d, TRAIN_NEAR), at, 0.04);
		g.glide(air.frequency, Math.min(9000, Math.max(500, (9000 * TRAIN_NEAR * 1.5) / d)), at, 0.04);
		g.glide(motor.frequency, WHINE * doppler, at, 0.03);
		g.glide(overtone.frequency, WHINE * 2.005 * doppler, at, 0.03);
		for (const [filter, frequency] of bands) g.glide(filter.frequency, frequency * doppler, at, 0.03);

		// The joints, in the scene's time (so they stay with the picture), played `ahead` seconds from `at`.
		const start = sceneTime - tau;
		if (start !== pass || joint * interval < tau - 0.1 || joint * interval > tau + 1) {
			pass = start;
			joint = Math.ceil(tau / interval);
		}
		for (; joint * interval < tau + LOOK_AHEAD; joint++) {
			for (const [metres, amplitude] of CLACKS) {
				const ahead = joint * interval + metres / TRAIN.speed - tau;
				if (ahead < 0) continue;
				const source = ctx.createBufferSource();
				source.buffer = clack;
				source.playbackRate.value = doppler * (0.94 + 0.12 * rng());
				const hit = ctx.createGain();
				hit.gain.value = amplitude * (0.75 + 0.25 * rng()) * 0.25;
				chain(source, hit, sum);
				source.start(at + ahead);
				g.shot(source, hit);
			}
		}
	};
};

/**
 * Neon transformers: mains hum (Tokyo is on 50 Hz, so the iron sings at 100) as a sine for the body and a sawtooth
 * for the buzz, its high harmonics pushed forward; each tube flickers on its own and spits a crackle now and then.
 */
const neon: Build = ({ g, map, rng, bufferRng }, out) => {
	const pool = new Pool(g, map.transformers, out, 1.2, 1.6, true);
	if (pool.voices.length === 0) return;
	const flicker = flickerBuffer(g.ctx, bufferRng, 6);
	const crackle = dropsBuffer(g.ctx, bufferRng, 5, 1, 7, 0.2, 0.8, 1.5);
	const hum = g.gain(1);
	chain(g.osc('sine', 100), g.gain(0.5), hum);
	chain(g.osc('sawtooth', 100), g.filter('highpass', 280, 0.7), g.filter('peaking', 2400, 1, 9), g.filter('lowpass', 5500, 0.7), g.gain(0.3), hum);
	chain(g.osc('square', 50), g.filter('bandpass', 650, 2), g.gain(0.1), hum);
	for (const voice of pool.voices) {
		// The flicker buffer is the gain: the tube's hum is multiplied by it.
		const tube = g.gain(0);
		g.loop(flicker, 0.8 + 0.4 * rng(), rng()).connect(tube.gain);
		chain(hum, tube, voice.input);
		chain(g.loop(crackle, 0.8 + 0.4 * rng(), rng()), g.gain(0.5), voice.input);
	}
	return (listener, _sceneTime, at) => pool.follow(listener.position, at);
};

/** The song behind the bar doors, in sixteenth notes at 100 bpm: IV-V-iii-vi in C, the progression of city pop. */
const STEP = 60 / 100 / 4;
const ROOTS = [41, 43, 40, 45]; // F2 G2 E2 A2
const CHORDS = [
	[57, 60, 64], // Fmaj7 without its root
	[59, 62, 67], // G
	[55, 59, 62], // Em7
	[55, 60, 64] // Am7
];
/** The bass per sixteenth: semitones above the root, or -1 for a rest. */
const BASS = [0, -1, -1, 0, -1, -1, 12, -1, 0, -1, -1, 0, -1, 7, 12, -1];

/**
 * Music through a wall: a little sequencer (kick on every beat, a syncopated bass, chord stabs, a snare) played into
 * a resonant low-pass at 330 Hz, which is what a closed door leaves of a band: the kick, the bass, a blur of the rest.
 */
const music: Build = ({ g, map, mono }, out) => {
	const ctx = g.ctx;
	const pool = new Pool(g, map.bars, out, 1.5, 1.5);
	if (pool.voices.length === 0) return;
	const band = g.gain(1);
	const wall = chain(band, g.filter('lowpass', 330, 2.5), g.filter('lowpass', 520, 0.7));
	for (const voice of pool.voices) wall.connect(voice.input);

	/** An oscillator (or several) with a pluck envelope. */
	const note = (type: OscillatorType, frequencies: number[], t: number, seconds: number, amplitude: number, drop = 1): void => {
		const envelope = ctx.createGain();
		envelope.gain.setValueAtTime(0, t);
		envelope.gain.linearRampToValueAtTime(amplitude, t + 0.004);
		envelope.gain.exponentialRampToValueAtTime(0.001, t + seconds);
		envelope.connect(band);
		for (const frequency of frequencies) {
			const osc = ctx.createOscillator();
			osc.type = type;
			osc.frequency.setValueAtTime(frequency * drop, t);
			if (drop !== 1) osc.frequency.exponentialRampToValueAtTime(frequency, t + 0.09);
			osc.connect(envelope);
			osc.start(t);
			osc.stop(t + seconds + 0.01);
			g.shot(osc, envelope);
		}
	};
	const snare = (t: number): void => {
		const source = ctx.createBufferSource();
		source.buffer = mono;
		const envelope = ctx.createGain();
		envelope.gain.setValueAtTime(0.5, t);
		envelope.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
		chain(source, envelope, band);
		source.start(t, (t * 0.37) % 4);
		source.stop(t + 0.15);
		g.shot(source, envelope);
	};

	let step = 0;
	let next = g.t0 + 0.1;
	return (listener, _sceneTime, at) => {
		pool.follow(listener.position, at);
		if (next < at) {
			// Updates stopped for a while: skip what was missed, keep the beat.
			const missed = Math.ceil((at - next) / STEP);
			step += missed;
			next += missed * STEP;
		}
		for (; next < at + LOOK_AHEAD; next += STEP, step++) {
			const s = step % 16;
			const bar = Math.floor(step / 16) % 4;
			if (s % 4 === 0) note('sine', [48], next, 0.3, 1.2, 2.8); // the kick: a sine falling from 134 to 48 Hz
			if (s === 4 || s === 12) snare(next);
			if (BASS[s] >= 0) note('sawtooth', [midi(ROOTS[bar] + BASS[s])], next, 0.26, 0.5);
			if (s === 2 || s === 10) note('sawtooth', CHORDS[bar].map(midi), next, 0.32, 0.12);
		}
	};
};

/**
 * Vending machines: the compressor of the fridge is a 50 Hz motor (the fundamental and a few harmonics, loaded a
 * little unevenly), and a fan pushes air through the grille.
 */
const vending: Build = ({ g, map, mono }, out) => {
	const pool = new Pool(g, map.vending, out, 0.8, 2.5);
	if (pool.voices.length === 0) return;
	const hum = g.gain(1);
	g.lfo(hum.gain, 0.9, 0.08);
	chain(g.osc('sine', 50), g.gain(1), hum);
	chain(g.osc('sine', 100), g.gain(0.6), hum);
	chain(g.osc('triangle', 150), g.gain(0.3), hum);
	chain(g.osc('sawtooth', 200), g.filter('lowpass', 700, 0.7), g.gain(0.1), hum);
	chain(g.loop(mono, 1, 0.45), g.filter('bandpass', 520, 0.6), g.gain(0.3), hum);
	for (const voice of pool.voices) hum.connect(voice.input);
	return (listener, _sceneTime, at) => pool.follow(listener.position, at);
};

const SIREN_HIGH = 960;
const SIREN_LOW = 770;

/**
 * A siren, far off, every 30 to 60 seconds: the two notes of a Japanese ambulance (960 and 770 Hz, "pii-poo"), or
 * sometimes the wail of a patrol car. Streets of wet concrete away: low-passed, mostly reverberation, drifting.
 */
const siren: Build = ({ g, rng, bufferRng }, out) => {
	const ctx = g.ctx;
	const streets = g.filter('lowpass', 1500, 0.6);
	const pan = g.keep(ctx.createStereoPanner());
	const reverb = g.keep(ctx.createConvolver());
	reverb.buffer = reverbBuffer(ctx, bufferRng);
	chain(streets, g.gain(0.35), pan, out);
	chain(streets, reverb, g.gain(1.2), pan);
	let next = g.t0 + 19 + 4 * rng();
	let count = 0;
	return (_listener, _sceneTime, at) => {
		if (next < at) next = at;
		if (next > at + LOOK_AHEAD) return;
		const t = next;
		const seconds = 8 + 4 * rng();
		const osc = ctx.createOscillator();
		osc.type = 'triangle';
		// It passes somewhere: a hair sharp when it starts, flat when it ends.
		const drift = (u: number): number => 1.012 - 0.024 * u;
		if (count++ % 3 === 2) {
			for (let u = 0; u < seconds; u += 3.6) {
				osc.frequency.setValueAtTime(620 * drift(u / seconds), t + u);
				osc.frequency.exponentialRampToValueAtTime(1320 * drift(u / seconds), t + u + 1.5);
				osc.frequency.exponentialRampToValueAtTime(620 * drift(u / seconds), t + u + 3.6);
			}
		} else {
			for (let u = 0, high = true; u < seconds; u += 0.65, high = !high) {
				osc.frequency.setValueAtTime((high ? SIREN_HIGH : SIREN_LOW) * drift(u / seconds), t + u);
			}
		}
		const envelope = ctx.createGain();
		envelope.gain.setValueAtTime(0, t);
		envelope.gain.linearRampToValueAtTime(1, t + 2.5);
		envelope.gain.setValueAtTime(1, t + seconds - 3.5);
		envelope.gain.linearRampToValueAtTime(0, t + seconds);
		const from = rng() * 1.4 - 0.7;
		pan.pan.setValueAtTime(from, t);
		pan.pan.linearRampToValueAtTime(Math.max(-0.8, Math.min(0.8, from + (rng() < 0.5 ? -0.6 : 0.6))), t + seconds);
		chain(osc, envelope, streets);
		osc.start(t);
		osc.stop(t + seconds + 0.05);
		g.shot(osc, envelope);
		next = t + 30 + 30 * rng();
	};
};

/** Steam vents: a soft hiss (noise above 2 kHz, centred around 5), breathing a little. */
const steam: Build = ({ g, map, mono }, out) => {
	const pool = new Pool(g, map.vents, out, 1, 2);
	if (pool.voices.length === 0) return;
	const hiss = g.gain(0.8);
	g.lfo(hiss.gain, 0.31, 0.2);
	chain(g.loop(mono, 1, 0.8), g.filter('highpass', 1800, 0.7), g.filter('bandpass', 4800, 0.5), hiss);
	for (const voice of pool.voices) hiss.connect(voice.input);
	return (listener, _sceneTime, at) => pool.follow(listener.position, at);
};

const BUILDERS: Record<Layer, Build> = { rain, awning, drips, traffic, train, neon, music, vending, siren, steam };

// ---- The whole graph ------------------------------------------------------------------------------------------------

/** Linear up to the knee, then bending over to the ceiling: whatever comes in, the peak stays under it. */
function softClipCurve(): Float32Array<ArrayBuffer> {
	const curve = new Float32Array(4097);
	for (let i = 0; i < curve.length; i++) {
		const x = (2 * i) / (curve.length - 1) - 1;
		const a = Math.abs(x);
		const room = CLIP_CEILING - CLIP_KNEE;
		curve[i] = Math.sign(x) * (a <= CLIP_KNEE ? a : CLIP_KNEE + room * Math.tanh((a - CLIP_KNEE) / room));
	}
	return curve;
}

/**
 * Builds the whole graph on any BaseAudioContext (live or offline) into `destination`. `only`: build just that
 * layer (for measuring).
 */
export function buildSoundscape(ctx: BaseAudioContext, destination: AudioNode, map: SoundMap, options: { only?: Layer; seed?: number } = {}): Soundscape {
	const seed = options.seed ?? 20771;
	// HRTF panning needs its database, loaded in the background: live only. Offline renders pan by equal power.
	const offline = typeof OfflineAudioContext !== 'undefined' && ctx instanceof OfflineAudioContext;
	const g = new Graph(ctx, !offline);

	// The master chain: no subsonics, the top tamed, a compressor for when the train comes, and a hard promise.
	const bus = g.gain(1);
	const compressor = g.keep(ctx.createDynamicsCompressor());
	compressor.threshold.value = -14;
	compressor.knee.value = 12;
	compressor.ratio.value = 3;
	compressor.attack.value = 0.008;
	compressor.release.value = 0.3;
	const clip = g.keep(ctx.createWaveShaper());
	clip.curve = softClipCurve();
	chain(bus, g.filter('highpass', 32), g.filter('highshelf', 6500, 0.707, -3), compressor, g.gain(MASTER_GAIN), clip, destination);

	// The noise is the same in every build; each layer draws its events from its own stream, so a layer rendered
	// alone is the layer as it sounds in the mix.
	const bufferRng = mulberry32(977);
	const mono = noiseBuffer(ctx, bufferRng, 5, 1);
	const stereo = noiseBuffer(ctx, bufferRng, 5, 2);
	const updates: Update[] = [];
	LAYERS.forEach((layer, i) => {
		if (options.only && options.only !== layer) return;
		const out = g.gain(MIX[layer]);
		out.connect(bus);
		const update = BUILDERS[layer]({ g, map, rng: mulberry32(seed + 7919 * (i + 1)), mono, stereo, bufferRng: mulberry32(977 + 31 * (i + 1)) }, out);
		if (update) updates.push(update);
	});

	let stopped = false;
	return {
		update(listener, sceneTime, at = ctx.currentTime) {
			if (stopped) return;
			try {
				const ears = ctx.listener;
				const [p, f, u] = [listener.position, listener.forward, listener.up];
				if (ears.positionX) {
					const params = [ears.positionX, ears.positionY, ears.positionZ, ears.forwardX, ears.forwardY, ears.forwardZ, ears.upX, ears.upY, ears.upZ];
					[...p, ...f, ...u].forEach((value, i) => g.glide(params[i], value, at, 0.03));
				} else {
					ears.setPosition(p[0], p[1], p[2]);
					ears.setOrientation(f[0], f[1], f[2], u[0], u[1], u[2]);
				}
				for (const update of updates) update(listener, sceneTime, at);
			} catch {
				// A frame of sound bookkeeping is never worth breaking the picture for.
			}
		},
		stop() {
			stopped = true;
			g.stop();
		}
	};
}

// ---- Live -----------------------------------------------------------------------------------------------------------

/** The soundscape on the page's speakers: started by a click, muted, paused with the demo. */
export class NeonAudio {
	private map: SoundMap;
	private ctx: AudioContext | null = null;
	/** fade (the 2 s fade-in) ▶ mute ▶ speakers; each soundscape has its own gain in front, to cross-fade maps. */
	private fade: GainNode | null = null;
	private mute: GainNode | null = null;
	private scape: Soundscape | null = null;
	private scapeGain: GainNode | null = null;
	private muted = false;
	private timers = new Set<ReturnType<typeof setTimeout>>();
	/** Indoors: the street is heard through a wall (a low-pass on everything outside), and the shop has its own sound. */
	private wall: BiquadFilterNode | null = null;
	private rooms: GainNode[] = [];
	private interior = 0;
	private hits: AudioNode | null = null;
	/** The footsteps' recordings (footsteps.ts), once synthesized; and which foot is next. */
	private steps: StepBuffers | null = null;
	private leftFoot = false;

	constructor(map: SoundMap = DEFAULT_SOUND_MAP) {
		this.map = map;
	}

	/** Before or after start; after, the new places fade in over the old ones. */
	setMap(map: SoundMap): void {
		this.map = map;
		if (this.ctx) this.mount(0.4);
	}

	/** Call from a user gesture. Resolves without sound where there is no Web Audio. */
	async start(): Promise<void> {
		try {
			if (!this.ctx) {
				const scope = globalThis as unknown as { AudioContext?: typeof AudioContext; webkitAudioContext?: typeof AudioContext };
				const Context = scope.AudioContext ?? scope.webkitAudioContext;
				if (!Context) return;
				const ctx = new Context({ latencyHint: 'playback' });
				this.ctx = ctx;
				this.fade = ctx.createGain();
				this.mute = ctx.createGain();
				this.mute.gain.value = this.muted ? 0 : 1;
				this.wall = ctx.createBiquadFilter();
				this.wall.type = 'lowpass';
				this.wall.frequency.value = 20000;
				// (the last thing before the speakers: the same soft ceiling the soundscape has, now over it and the short sounds together)
				const ceiling = ctx.createWaveShaper();
				ceiling.curve = softClipCurve();
				this.fade.connect(this.wall).connect(this.mute).connect(ceiling).connect(ctx.destination);
				this.rooms = [roomTone(ctx, 0), roomTone(ctx, 1), roomTone(ctx, 2)];
				for (const room of this.rooms) room.connect(this.mute);
				this.fade.gain.setValueAtTime(0, ctx.currentTime);
				this.fade.gain.linearRampToValueAtTime(1, ctx.currentTime + 2);
				this.mount(0);
				void synthesizeStepsOffThread().then((sounds) => {
					if (this.ctx === ctx) this.steps = stepBuffers(ctx, sounds);
				});
			}
			await this.ctx.resume();
		} catch {
			// No sound, then: the demo goes on.
		}
	}

	/** Which interior the listener is in: 0 the street, 1 the konbini, 2 the ramen bar, 3 the arcade. */
	setInterior(interior: number): void {
		if (interior === this.interior || !this.ctx || !this.wall) return;
		this.interior = interior;
		const now = this.ctx.currentTime;
		this.wall.frequency.setTargetAtTime(interior ? 650 : 20000, now, 0.25);
		this.rooms.forEach((room, i) => room.gain.setTargetAtTime(interior === i + 1 ? 1 : 0, now, 0.3));
	}

	/** A short sound somewhere in the street: a footstep or a landing on a surface, a thing struck, a splash. It is
	 *  heard from where it happened (a panner at `at`, fading with distance), through a limiter of its own. */
	hit(type: HitType, what: string, strength: number, at: Vec3): void {
		const ctx = this.ctx;
		if (!ctx || ctx.state !== 'running' || !this.mute) return;
		this.hits ??= hitBus(ctx, this.mute);
		// The walker's own steps and landings: what is underfoot, left foot then right (until the recordings are
		// ready, a moment after the start, the plain bursts stand in).
		if ((type === 'step' || type === 'land') && this.steps && what in this.steps.steps) {
			this.leftFoot = !this.leftFoot;
			playStep(ctx, this.hits, this.steps, what as Surface, strength, this.leftFoot, type === 'land', ctx.currentTime, Math.random);
			return;
		}
		playHit(ctx, this.hits, type, what, strength, at, ctx.currentTime, true);
	}

	/** Smooth: no click. */
	setMuted(muted: boolean): void {
		this.muted = muted;
		if (this.ctx && this.mute) this.mute.gain.setTargetAtTime(muted ? 0 : 1, this.ctx.currentTime, 0.08);
	}

	/** Suspends or resumes the context when the demo is paused or off screen. */
	async setActive(active: boolean): Promise<void> {
		const ctx = this.ctx;
		if (!ctx || ctx.state === 'closed') return;
		try {
			if (active) await ctx.resume();
			else await ctx.suspend();
		} catch {
			// Closed meanwhile.
		}
	}

	/** Each rendered frame. Does nothing before `start()` or while suspended. */
	update(listener: Listener, sceneTime: number): void {
		if (this.ctx?.state === 'running') this.scape?.update(listener, sceneTime);
	}

	async dispose(): Promise<void> {
		for (const timer of this.timers) clearTimeout(timer);
		this.timers.clear();
		this.scape?.stop();
		this.scape = null;
		this.scapeGain?.disconnect();
		this.fade?.disconnect();
		this.wall?.disconnect();
		for (const room of this.rooms) room.disconnect();
		this.rooms = [];
		this.wall = null;
		this.mute?.disconnect();
		const ctx = this.ctx;
		this.ctx = this.fade = this.mute = this.scapeGain = null;
		try {
			if (ctx && ctx.state !== 'closed') await ctx.close();
		} catch {
			// Already closed.
		}
	}

	/** Builds a soundscape for the current map, fading it in over `seconds` and the previous one out. */
	private mount(seconds: number): void {
		const { ctx, fade } = this;
		if (!ctx || !fade) return;
		const now = ctx.currentTime;
		const [old, oldGain] = [this.scape, this.scapeGain];
		if (old && oldGain) {
			oldGain.gain.setTargetAtTime(0, now, seconds / 4);
			const timer = setTimeout(() => {
				this.timers.delete(timer);
				old.stop();
				oldGain.disconnect();
			}, seconds * 1500);
			this.timers.add(timer);
		}
		const gain = ctx.createGain();
		gain.gain.setValueAtTime(seconds > 0 ? 0 : 1, now);
		if (seconds > 0) gain.gain.linearRampToValueAtTime(1, now + seconds);
		gain.connect(fade);
		this.scapeGain = gain;
		try {
			this.scape = buildSoundscape(ctx, gain, this.map);
		} catch {
			this.scape = null; // a browser without one of the nodes: silence
		}
	}
}

export type HitType = 'step' | 'land' | 'impact' | 'splash';

/** Where the short sounds go: a gain, then a limiter (a kicked can next to the ear must not clip the mix). */
function hitBus(ctx: BaseAudioContext, destination: AudioNode): AudioNode {
	const bus = ctx.createGain(), limiter = ctx.createDynamicsCompressor();
	bus.gain.value = 0.5;
	limiter.threshold.value = -16;
	limiter.knee.value = 6;
	limiter.ratio.value = 14;
	limiter.attack.value = 0.002;
	limiter.release.value = 0.12;
	bus.connect(limiter).connect(destination);
	return bus;
}

const bursts = new WeakMap<BaseAudioContext, AudioBuffer>();
// [filter, frequency, Q, seconds, level, ring frequency (0: none)]: what each surface and each thing sounds like.
const HIT_VOICES: Record<string, [BiquadFilterType, number, number, number, number, number]> = {
	asphalt: ['bandpass', 1900, 0.7, 0.09, 0.2, 0], puddle: ['bandpass', 2600, 0.5, 0.2, 0.3, 0], metal: ['bandpass', 1300, 9, 0.22, 0.3, 410],
	tile: ['highpass', 2400, 0.7, 0.045, 0.16, 0], wood: ['lowpass', 520, 1.2, 0.09, 0.3, 150],
	soft: ['lowpass', 1500, 0.6, 0.13, 0.26, 0], box: ['lowpass', 420, 1.5, 0.11, 0.3, 120], plastic: ['bandpass', 760, 5, 0.12, 0.28, 300],
	can: ['bandpass', 3300, 11, 0.16, 0.26, 2700], glass: ['bandpass', 4200, 16, 0.26, 0.2, 3300]
};

/**
 * One short sound at `at`, starting at `when`: a burst of noise shaped by a filter (what it is made of) and an
 * envelope (how hard), some with a ring to them, through a panner (equal power offline, HRTF live).
 */
function playHit(ctx: BaseAudioContext, out: AudioNode, type: HitType, what: string, strength: number, at: Vec3, when: number, hrtf: boolean, rng: () => number = Math.random): void {
	const [filterType, frequency, q, seconds, level, ring] = HIT_VOICES[type === 'splash' ? 'puddle' : what] ?? HIT_VOICES.asphalt;
	const gain = level * (0.35 + 0.65 * strength) * (type === 'land' ? 1.6 : type === 'splash' ? 1.3 : 1);
	const length = seconds * (type === 'land' || type === 'splash' ? 1.8 : 1);
	let burst = bursts.get(ctx);
	if (!burst) {
		burst = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
		const data = burst.getChannelData(0), noise = mulberry32(8123);
		for (let i = 0; i < data.length; i++) data[i] = noise() * 2 - 1;
		bursts.set(ctx, burst);
	}
	const panner = ctx.createPanner();
	panner.panningModel = hrtf ? 'HRTF' : 'equalpower';
	panner.distanceModel = 'inverse';
	panner.refDistance = 1.6;
	panner.rolloffFactor = 1.4;
	panner.maxDistance = 60;
	panner.positionX.value = at[0]; panner.positionY.value = at[1]; panner.positionZ.value = at[2];
	panner.connect(out);
	const source = ctx.createBufferSource(), filter = ctx.createBiquadFilter(), envelope = ctx.createGain();
	source.buffer = burst;
	filter.type = filterType;
	filter.frequency.value = frequency * (0.9 + 0.2 * rng());
	filter.Q.value = q;
	envelope.gain.setValueAtTime(gain, when);
	envelope.gain.exponentialRampToValueAtTime(0.0005, when + length);
	source.connect(filter).connect(envelope).connect(panner);
	source.start(when, rng() * 0.5, length + 0.02);
	if (ring || type === 'land') {
		// The body of it: a struck can rings, a landing thumps.
		const osc = ctx.createOscillator(), body = ctx.createGain();
		osc.frequency.setValueAtTime(type === 'land' ? 95 : ring * (0.92 + 0.16 * rng()), when);
		if (type === 'land') osc.frequency.exponentialRampToValueAtTime(45, when + 0.12);
		body.gain.setValueAtTime(gain * (type === 'land' ? 0.9 : 0.45), when);
		body.gain.exponentialRampToValueAtTime(0.0005, when + (type === 'land' ? 0.16 : length * 1.5));
		osc.connect(body).connect(panner);
		osc.start(when);
		osc.stop(when + length * 1.5 + 0.2);
	}
}

/** The footsteps as buffers of one context. */
interface StepBuffers {
	steps: Record<Surface, AudioBuffer[]>;
	landing: AudioBuffer[];
}

function stepBuffers(ctx: BaseAudioContext, sounds: StepSounds): StepBuffers {
	const mono = (data: Float32Array): AudioBuffer => {
		const buffer = ctx.createBuffer(1, data.length, STEP_RATE);
		buffer.copyToChannel(data as Float32Array<ArrayBuffer>, 0);
		return buffer;
	};
	const steps = Object.fromEntries(Object.entries(sounds.steps).map(([surface, variants]) => [surface, variants.map(mono)])) as Record<Surface, AudioBuffer[]>;
	return { steps, landing: sounds.landing.map(mono) };
}

/** How loud each ground is underfoot, relative to the others (each recording peaks at the same level). */
const STEP_LEVEL: Record<Surface, number> = {
	asphalt: 0.8, puddle: 1, concrete: 0.8, stairs: 0.9, manhole: 0.9, grate: 0.85, metal: 0.9, tile: 1, wood: 0.85, plastic: 0.75, cardboard: 0.75, carpet: 0.6, tatami: 0.7
};
const STEP_GAIN = 1;

/**
 * One footstep at `when`: the listener's own, so close and just off centre, left foot then right. A harder step is
 * louder and brighter (a low-pass opens with the force); the variant, rate and level are drawn anew each time, so no
 * two are alike. A landing is both feet, a few hundredths of a second apart, over the thump of the body.
 */
function playStep(ctx: BaseAudioContext, out: AudioNode, buffers: StepBuffers, surface: Surface, force: number, left: boolean, landing: boolean, when: number, rng: () => number): void {
	const play = (buffer: AudioBuffer, at: number, gain: number, pan: number, rate: number): void => {
		const source = ctx.createBufferSource(), tone = ctx.createBiquadFilter(), level = ctx.createGain(), place = ctx.createStereoPanner();
		source.buffer = buffer;
		source.playbackRate.value = rate;
		tone.type = 'lowpass';
		tone.frequency.value = 1800 + 16000 * force * force;
		tone.Q.value = 0.5;
		level.gain.value = gain;
		place.pan.value = pan;
		source.connect(tone).connect(place).connect(level).connect(out);
		source.start(at);
	};
	const variants = buffers.steps[surface];
	const pick = (): AudioBuffer => variants[Math.floor(rng() * variants.length)];
	const force01 = Math.min(1, Math.max(0, force));
	const loud = STEP_GAIN * (0.35 + 0.65 * force01) * STEP_LEVEL[surface] * (0.85 + 0.3 * rng());
	const side = left ? -0.18 : 0.18;
	play(pick(), when, loud, side, 0.92 + 0.16 * rng());
	if (!landing) return;
	play(pick(), when + 0.02 + 0.04 * rng(), loud * 0.8, -side, 0.88 + 0.12 * rng());
	play(buffers.landing[Math.floor(rng() * buffers.landing.length)], when, STEP_GAIN * (0.5 + 0.5 * force01), 0, 0.9 + 0.2 * rng());
}

/** One footstep (or a landing) alone, rendered offline: how the test scripts check each ground's sound. */
export async function renderStep(surface: Surface, force: number, landing = false, seed = 1): Promise<Float32Array[]> {
	const ctx = new OfflineAudioContext(2, Math.ceil(1.2 * OFFLINE_RATE), OFFLINE_RATE);
	const bus = hitBus(ctx, ctx.destination);
	playStep(ctx, bus, stepBuffers(ctx, synthesizeSteps()), surface, force, seed % 2 === 0, landing, 0.05, mulberry32(seed));
	const buffer = await ctx.startRendering();
	return [buffer.getChannelData(0), buffer.getChannelData(1)];
}

/**
 * The mix with someone walking about and knocking things in it, rendered offline and measured: the usual soundscape
 * plus a footstep every 0.45 s (several grounds in turn, a landing now and then) and a thing struck every 0.8 s, one to
 * five metres from the listener.
 */
export async function renderOfflineWithHits(seconds: number): Promise<{ sampleRate: number; channels: Float32Array[]; mix: Measure; hitsAlone: Measure }> {
	const render = async (withScape: boolean): Promise<Float32Array[]> => {
		const ctx = new OfflineAudioContext(2, Math.ceil(seconds * OFFLINE_RATE), OFFLINE_RATE);
		const ceiling = ctx.createWaveShaper();
		ceiling.curve = softClipCurve();
		ceiling.connect(ctx.destination);
		const scape = buildSoundscape(ctx, withScape ? ceiling : ctx.createGain(), DEFAULT_SOUND_MAP);
		for (let t = 0; t < seconds; t += 0.05) scape.update(OFFLINE_LISTENER, t, t);
		const bus = hitBus(ctx, ceiling), rng = mulberry32(31337), steps = stepBuffers(ctx, synthesizeSteps());
		const surfaces: Surface[] = ['asphalt', 'puddle', 'concrete', 'manhole', 'grate', 'tile', 'wood'], things = ['soft', 'box', 'plastic', 'metal', 'can', 'glass'];
		const [x, , z] = OFFLINE_LISTENER.position;
		for (let t = 0.3, i = 0; t < seconds - 0.5; t += 0.45, i++) playStep(ctx, bus, steps, surfaces[Math.floor(i / 6) % surfaces.length], 0.5 + 0.5 * rng(), i % 2 === 0, i % 9 === 8, t, rng);
		for (let t = 0.7, i = 0; t < seconds - 0.5; t += 0.8, i++) {
			const angle = rng() * 6.283, far = 1 + 4 * rng();
			playHit(ctx, bus, 'impact', things[i % things.length], 0.4 + 0.6 * rng(), [x + Math.cos(angle) * far, 0.3, z + Math.sin(angle) * far], t, false, rng);
		}
		const buffer = await ctx.startRendering();
		scape.stop();
		return [buffer.getChannelData(0), buffer.getChannelData(1)];
	};
	const channels = await render(true);
	return { sampleRate: OFFLINE_RATE, channels, mix: measure(channels), hitsAlone: measure(await render(false)) };
}

/**
 * The sound of being inside a shop, as a gain (silent until the listener walks in):
 *   0 the konbini: the fridges' compressors and the tubes' faint whine;
 *   1 the ramen bar: broth at a rolling boil and something frying;
 *   2 the arcade: a dozen machines' jingles at once, over a thump.
 */
function roomTone(ctx: AudioContext, kind: number): GainNode {
	const out = ctx.createGain();
	out.gain.value = 0;
	const noise = ctx.createBuffer(1, ctx.sampleRate * 3, ctx.sampleRate);
	const data = noise.getChannelData(0);
	const rng = mulberry32(4411 + kind);
	for (let i = 0; i < data.length; i++) data[i] = rng() * 2 - 1;
	const hiss = (type: BiquadFilterType, frequency: number, q: number, level: number, wobble = 0): void => {
		const source = ctx.createBufferSource();
		source.buffer = noise;
		source.loop = true;
		const filter = ctx.createBiquadFilter();
		filter.type = type;
		filter.frequency.value = frequency;
		filter.Q.value = q;
		const gain = ctx.createGain();
		gain.gain.value = level;
		if (wobble) {
			const lfo = ctx.createOscillator(), depth = ctx.createGain();
			lfo.frequency.value = wobble;
			depth.gain.value = level * 0.6;
			lfo.connect(depth).connect(gain.gain);
			lfo.start();
		}
		source.connect(filter).connect(gain).connect(out);
		source.start();
	};
	const tone = (type: OscillatorType, frequency: number, level: number, pulse = 0): void => {
		const osc = ctx.createOscillator(), gain = ctx.createGain();
		osc.type = type;
		osc.frequency.value = frequency;
		gain.gain.value = pulse ? 0 : level;
		if (pulse) {
			// (a square LFO opens and shuts the note: a machine's jingle, of a sort)
			const lfo = ctx.createOscillator(), depth = ctx.createGain();
			lfo.type = 'square';
			lfo.frequency.value = pulse;
			depth.gain.value = level;
			lfo.connect(depth).connect(gain.gain);
			lfo.start();
		}
		osc.connect(gain).connect(out);
		osc.start();
	};
	if (kind === 0) {
		tone('sine', 100, 0.035); tone('sine', 200, 0.012); tone('sine', 9200, 0.0012);
		hiss('bandpass', 420, 0.8, 0.02);
	} else if (kind === 1) {
		hiss('bandpass', 5200, 0.9, 0.022, 0.7); hiss('lowpass', 260, 0.7, 0.05, 2.3); hiss('bandpass', 900, 2, 0.012, 5.1);
	} else {
		[[523, 3.1], [659, 4.3], [784, 2.2], [988, 5.7], [1319, 3.7], [1568, 6.1], [392, 1.9]].forEach(([f, p]) => tone('square', f, 0.006, p));
		tone('sine', 55, 0.05, 2); hiss('highpass', 6000, 0.7, 0.006, 8);
	}
	return out;
}

// ---- Offline --------------------------------------------------------------------------------------------------------

const OFFLINE_RATE = 48000;
const OFFLINE_LISTENER: Listener = { position: [0, 1.6, 8], forward: [0, 0, -1], up: [0, 1, 0] };

function measure(channels: Float32Array[]): Measure {
	let peak = 0;
	let sum = 0;
	let count = 0;
	for (const data of channels) {
		for (let i = 0; i < data.length; i++) {
			const a = Math.abs(data[i]);
			if (a > peak) peak = a;
			sum += a * a;
		}
		count += data.length;
	}
	const db = (x: number): number => 20 * Math.log10(Math.max(x, 1e-10));
	return { rmsDb: db(Math.sqrt(sum / Math.max(1, count))), peakDb: db(peak) };
}

async function renderLayers(seconds: number, map: SoundMap, startTime: number, only?: Layer): Promise<Float32Array[]> {
	const ctx = new OfflineAudioContext(2, Math.ceil(seconds * OFFLINE_RATE), OFFLINE_RATE);
	const scape = buildSoundscape(ctx, ctx.destination, map, { only });
	// The same updates a live demo makes each frame, 20 a second, all laid out on the timeline before rendering.
	for (let t = 0; t < seconds; t += 0.05) scape.update(OFFLINE_LISTENER, startTime + t, t);
	const buffer = await ctx.startRendering();
	scape.stop();
	return [buffer.getChannelData(0), buffer.getChannelData(1)];
}

/**
 * Renders `seconds` of the soundscape with an OfflineAudioContext (stereo, 48 kHz), the listener standing at
 * [0, 1.6, 8] looking down -Z, scene time starting at `startTime` (0: the train passes during the first 17 s), with
 * DEFAULT_SOUND_MAP unless a map is given. Returns the mix, its measures, and each layer rendered alone and measured.
 */
export async function renderOffline(seconds: number, options: { map?: SoundMap; startTime?: number } = {}): Promise<{ sampleRate: number; channels: Float32Array[]; mix: Measure; layers: Record<Layer, Measure> }> {
	const map = options.map ?? DEFAULT_SOUND_MAP;
	const startTime = options.startTime ?? 0;
	const channels = await renderLayers(seconds, map, startTime);
	const layers = {} as Record<Layer, Measure>;
	for (const layer of LAYERS) layers[layer] = measure(await renderLayers(seconds, map, startTime, layer));
	return { sampleRate: OFFLINE_RATE, channels, mix: measure(channels), layers };
}

/** 16-bit PCM WAV bytes. */
export function encodeWav(channels: Float32Array[], sampleRate: number): Uint8Array {
	const frames = channels[0]?.length ?? 0;
	const block = channels.length * 2;
	const bytes = new Uint8Array(44 + frames * block);
	const view = new DataView(bytes.buffer);
	const text = (offset: number, s: string): void => {
		for (let i = 0; i < s.length; i++) bytes[offset + i] = s.charCodeAt(i);
	};
	text(0, 'RIFF');
	view.setUint32(4, 36 + frames * block, true);
	text(8, 'WAVEfmt ');
	view.setUint32(16, 16, true);
	view.setUint16(20, 1, true); // PCM
	view.setUint16(22, channels.length, true);
	view.setUint32(24, sampleRate, true);
	view.setUint32(28, sampleRate * block, true);
	view.setUint16(32, block, true);
	view.setUint16(34, 16, true);
	text(36, 'data');
	view.setUint32(40, frames * block, true);
	for (let i = 0; i < frames; i++) {
		for (let c = 0; c < channels.length; c++) {
			const v = Math.max(-1, Math.min(1, channels[c][i]));
			view.setInt16(44 + i * block + c * 2, Math.round(v * 32767), true);
		}
	}
	return bytes;
}
