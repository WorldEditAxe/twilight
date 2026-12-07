// The valley's sound, all synthesized: the river's burble, the roar of the falls, wind in the leaves, dry leaves
// rustling, birds. Each layer is computed once, sample by sample, into a buffer that loops (or, for the birds, into
// a handful of calls played at random moments); WebAudio then only mixes them, by where the listener stands: the
// river and the falls get louder, brighter and move across the stereo field as the camera approaches and turns;
// the wind follows the same gusts that bend the trees (gust() in world.ts).
//
// On foot, every step is heard, by what is underfoot (camera.ts reads it from the ground): the crunch of leaf litter,
// dry grass brushing, the thud of soil, a squelch of mud, gravel grinding, a tap on rock, a splash, a slosh.
//
// The same graph can be rendered offline (render()), which is how its loudness was measured.

import { clamp, Random, type Vec3 } from './math';
import { bankDistance, FALLS, gust, riverX, waterLevel } from './world';
import type { Surface } from './camera';

export const LAYERS = ['river', 'falls', 'wind', 'rustle', 'birds'] as const;
export type Layer = (typeof LAYERS)[number];
export const SURFACES: Surface[] = ['leaves', 'grass', 'dirt', 'mud', 'gravel', 'rock', 'splash', 'wade'];

/** Where the listener is: position, and the unit vector to its right. */
export interface Listener {
	position: Vec3;
	right: Vec3;
}

const RATE = 44100;
const MASTER = 1.0;

// -- signal building blocks -------------------------------------------------------------------------------------------

function whiteNoise(n: number, random: Random): Float32Array {
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = random.next() * 2 - 1;
	return out;
}

/** Noise with equal power per octave (Paul Kellet's filter). */
function pinkNoise(n: number, random: Random): Float32Array {
	const out = new Float32Array(n);
	let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
	for (let i = 0; i < n; i++) {
		const w = random.next() * 2 - 1;
		b0 = 0.99886 * b0 + w * 0.0555179;
		b1 = 0.99332 * b1 + w * 0.0750759;
		b2 = 0.969 * b2 + w * 0.153852;
		b3 = 0.8665 * b3 + w * 0.3104856;
		b4 = 0.55 * b4 + w * 0.5329522;
		b5 = -0.7616 * b5 - w * 0.016898;
		out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11;
		b6 = w * 0.115926;
	}
	return out;
}

/** A second-order filter (Robert Bristow-Johnson's formulas), applied in place. */
function biquad(data: Float32Array, type: 'lowpass' | 'highpass' | 'bandpass', frequency: number, q: number): Float32Array {
	const w = (2 * Math.PI * frequency) / RATE, c = Math.cos(w), alpha = Math.sin(w) / (2 * q);
	let b0: number, b1: number, b2: number;
	if (type === 'lowpass') { b0 = (1 - c) / 2; b1 = 1 - c; b2 = b0; }
	else if (type === 'highpass') { b0 = (1 + c) / 2; b1 = -(1 + c); b2 = b0; }
	else { b0 = alpha; b1 = 0; b2 = -alpha; }
	const a0 = 1 + alpha, a1 = -2 * c, a2 = 1 - alpha;
	let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
	for (let i = 0; i < data.length; i++) {
		const x = data[i];
		const y = (b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
		x2 = x1; x1 = x; y2 = y1; y1 = y;
		data[i] = y;
	}
	return data;
}

/** Makes a buffer loop without a click: its tail is faded into its head. Returns the shortened loop. */
function seamless(data: Float32Array, overlap: number): Float32Array {
	const n = data.length - overlap, out = data.slice(0, n);
	for (let i = 0; i < overlap; i++) {
		const t = i / overlap;
		out[i] = data[i] * Math.sqrt(t) + data[n + i] * Math.sqrt(1 - t);
	}
	return out;
}

type Stereo = [Float32Array, Float32Array];

/** Bubbles: what makes running water sound like water. Each is a short tone that rises a little as it dies away
 *  (an air bubble ringing as it closes), at a random pitch and place. They wrap around the end, so the loop is seamless. */
function bubbles(out: Stereo, random: Random, perSecond: number, lowest: number, octaves: number, loudness: number): void {
	const n = out[0].length, count = Math.round((n / RATE) * perSecond);
	for (let k = 0; k < count; k++) {
		const start = random.int(n), f0 = lowest * Math.pow(2, random.next() * octaves);
		const seconds = (0.008 + 0.05 * random.next()) * Math.sqrt(900 / f0), length = Math.floor(seconds * RATE * 3);
		const amplitude = loudness * (0.15 + 0.85 * random.next() * random.next()), pan = random.next();
		const left = Math.cos(pan * Math.PI / 2) * amplitude, right = Math.sin(pan * Math.PI / 2) * amplitude;
		let phase = 0;
		for (let i = 0; i < length; i++) {
			const t = i / RATE;
			phase += (2 * Math.PI * f0 * (1 + 0.3 * t / seconds)) / RATE;
			const s = Math.sin(phase) * Math.exp(-t / (seconds * 0.4)) * Math.min(1, t / 0.0015);
			const j = (start + i) % n;
			out[0][j] += s * left;
			out[1][j] += s * right;
		}
	}
}

// -- the layers -------------------------------------------------------------------------------------------------------

function riverLoop(): Stereo {
	const seconds = 14, overlap = RATE, n = seconds * RATE + overlap, random = new Random(101);
	const out = [0, 1].map(() => {
		// The rush of the current: a soft hiss without much bass or sparkle.
		const rush = biquad(biquad(pinkNoise(n, random), 'highpass', 300, 0.7), 'lowpass', 3800, 0.7);
		// It swells and ebbs a little, as water does over stones.
		for (let i = 0; i < n; i++) rush[i] *= 0.55 * (0.8 + 0.2 * Math.sin(i / RATE * 1.9 + 1) * Math.sin(i / RATE * 0.63));
		return seamless(rush, overlap);
	}) as Stereo;
	bubbles(out, random, 85, 380, 2.3, 0.2);
	return out;
}

function fallsLoop(): Stereo {
	const seconds = 11, overlap = RATE, n = seconds * RATE + overlap, random = new Random(202);
	const out = [0, 1].map(() => {
		const roar = biquad(biquad(pinkNoise(n, random), 'highpass', 90, 0.7), 'lowpass', 7500, 0.6);
		const rumble = biquad(whiteNoise(n, random), 'lowpass', 140, 0.8);
		for (let i = 0; i < n; i++) roar[i] = roar[i] * 0.85 + rumble[i] * 1.4;
		return seamless(roar, overlap);
	}) as Stereo;
	bubbles(out, random, 420, 260, 3.2, 0.07);
	return out;
}

function windLoop(): Stereo {
	const seconds = 19, overlap = 2 * RATE, n = seconds * RATE + overlap, random = new Random(303);
	return [0, 1].map((channel) => {
		// Leaves in wind: a broad hiss around 1 to 5 kHz; under it, the air itself.
		const pink = pinkNoise(n, random);
		const hiss = biquad(Float32Array.from(pink), 'bandpass', 1500, 0.5);
		const high = biquad(Float32Array.from(pink), 'bandpass', 4200, 0.7);
		const low = biquad(biquad(pinkNoise(n, random), 'lowpass', 320, 0.7), 'highpass', 60, 0.7);
		for (let i = 0; i < n; i++) {
			const t = i / RATE;
			const waver = 0.75 + 0.25 * Math.sin(t * 0.9 + channel * 1.3) * Math.sin(t * 0.37 + 2);
			hiss[i] = (hiss[i] * 1.5 + high[i] * 1.1 * waver) * waver + low[i] * 0.8;
		}
		return seamless(hiss, overlap);
	}) as Stereo;
}

function rustleLoop(): Stereo {
	const n = 16 * RATE, random = new Random(404);
	const out: Stereo = [new Float32Array(n), new Float32Array(n)];
	// Dry leaves knocking together: bursts of bright crackle.
	for (let k = 0; k < 46; k++) {
		const start = random.int(n), length = Math.floor((0.25 + 1.1 * random.next()) * RATE);
		const burst = biquad(whiteNoise(length, random), 'highpass', 2600 + 2500 * random.next(), 0.8);
		const pan = random.next(), loud = 0.25 + 0.75 * random.next();
		let flutter = 0, target = 0;
		for (let i = 0; i < length; i++) {
			if (i % 600 === 0) target = random.next() * random.next();
			flutter += (target - flutter) * 0.004;
			const t = i / length, envelope = Math.sin(Math.PI * t) ** 2;
			const s = burst[i] * flutter * envelope * loud;
			const j = (start + i) % n;
			out[0][j] += s * Math.cos(pan * Math.PI / 2);
			out[1][j] += s * Math.sin(pan * Math.PI / 2);
		}
	}
	return out;
}

/** A tone whose pitch follows `pitch(t)` (Hz) with loudness `level(t)`, `seconds` long. */
function tone(seconds: number, pitch: (t: number) => number, level: (t: number) => number): Float32Array {
	const n = Math.floor(seconds * RATE), out = new Float32Array(n);
	let phase = 0;
	for (let i = 0; i < n; i++) {
		const t = i / RATE, u = t / seconds;
		phase += (2 * Math.PI * pitch(u)) / RATE;
		// Rounded on and off; a little of the octave above, as a syrinx has.
		const edge = Math.min(1, u / 0.12, (1 - u) / 0.2);
		out[i] = (Math.sin(phase) + 0.12 * Math.sin(2 * phase)) * level(u) * edge * edge * (3 - 2 * edge);
	}
	return out;
}

/** Notes one after another, with gaps; then the wood answers: a few faint, duller echoes. */
function phrase(notes: { gap: number; sound: Float32Array }[]): Float32Array {
	let length = Math.floor(0.4 * RATE);
	for (const note of notes) length += Math.floor(note.gap * RATE) + note.sound.length;
	const dry = new Float32Array(length);
	let at = 0;
	for (const note of notes) {
		at += Math.floor(note.gap * RATE);
		dry.set(note.sound, at);
		at += note.sound.length;
	}
	const echo = biquad(Float32Array.from(dry), 'lowpass', 2800, 0.7), out = Float32Array.from(dry);
	for (const [delay, gain] of [[0.071, 0.2], [0.153, 0.11], [0.262, 0.06]]) {
		const d = Math.floor(delay * RATE);
		for (let i = d; i < length; i++) out[i] += echo[i - d] * gain;
	}
	return out;
}

function birdCalls(): Float32Array[] {
	const random = new Random(505);
	const calls: Float32Array[] = [];
	// A chickadee's two clear whistles, the second lower.
	calls.push(phrase([
		{ gap: 0, sound: tone(0.36, (u) => 3950 - 60 * u, () => 0.8) },
		{ gap: 0.09, sound: tone(0.42, (u) => 3380 - 40 * u, (u) => 0.75 - 0.2 * u) }
	]));
	// A robin's warble: short notes that slide up or down, each with a quick tremor.
	for (let v = 0; v < 2; v++) {
		const notes = [];
		for (let k = 0, count = 6 + random.int(4); k < count; k++) {
			const from = 2300 + 1700 * random.next(), to = from * (0.78 + 0.5 * random.next()), tremor = 28 + 14 * random.next();
			notes.push({ gap: 0.05 + 0.08 * random.next(), sound: tone(0.09 + 0.09 * random.next(), (u) => (from + (to - from) * u) * (1 + 0.025 * Math.sin(u * tremor)), () => 0.7) });
		}
		calls.push(phrase(notes));
	}
	// A wren's trill: one quick falling note, many times.
	{
		const notes = [];
		for (let k = 0, count = 15 + random.int(6); k < count; k++) notes.push({ gap: 0.028, sound: tone(0.042, (u) => 5100 - 900 * u - 12 * k, () => 0.55) });
		calls.push(phrase(notes));
	}
	// Thin high "tsip" calls.
	calls.push(phrase([0, 1, 2].map((k) => ({ gap: k ? 0.16 + 0.1 * random.next() : 0, sound: tone(0.05, (u) => 7300 - 1500 * u, () => 0.45) }))));
	// A woodpecker drumming, far off: knocks on a resonant trunk, dying away.
	{
		const n = Math.floor(1.0 * RATE), drum = new Float32Array(n);
		for (let k = 0; k < 17; k++) {
			const start = Math.floor(k * (0.052 + k * 0.0007) * RATE), f = 950 + 60 * random.next();
			for (let i = 0; i < 1500 && start + i < n; i++) drum[start + i] += Math.sin((2 * Math.PI * f * i) / RATE) * Math.exp(-i / 190) * (1 - k / 26) * 0.8;
		}
		calls.push(phrase([{ gap: 0, sound: biquad(drum, 'lowpass', 2400, 0.7) }]));
	}
	return calls;
}

// -- footsteps --------------------------------------------------------------------------------------------------------
//
// A step is two contacts: the heel strikes, then the weight rolls onto the ball of the foot a tenth of a second
// later, softer. Each contact is built from three kinds of sound, mixed by what the ground is:
//   * the body: the ground taking the weight, a low damped thump (deep and dull on soft ground, short on rock);
//   * resonances: things that ring when struck, as damped sines (pebbles knocking, a hollow under rock);
//   * texture: noise, either as a smooth burst through a filter (grass brushing a boot, water thrown up) or as many
//     tiny bursts, each a few milliseconds long (leaves cracking, stones grinding).
// Every variant draws its own timings, pitches and densities, and playback varies them again (rate, level, tone).

/** A damped sine at `at` seconds: something with a body ringing once. `glide` bends the pitch over the ring (down
 *  for a soft thing giving way, negative: up, as an air pocket closing does). */
function ring(out: Float32Array, at: number, frequency: number, decay: number, loud: number, glide = 0): void {
	const start = Math.floor(at * RATE), n = Math.min(out.length - start, Math.floor(decay * 7 * RATE));
	let phase = 0;
	for (let i = 0; i < n; i++) {
		const t = i / RATE;
		phase += (2 * Math.PI * frequency * (1 - glide * Math.min(1, t / (decay * 3)))) / RATE;
		out[start + i] += Math.sin(phase) * Math.exp(-t / decay) * Math.min(1, t / 0.0007) * loud;
	}
}

/** Filtered noise with a smooth envelope at `at`: rises over `attack`, dies with time constant `decay`. */
function swish(out: Float32Array, random: Random, at: number, attack: number, decay: number, loud: number, colour: (noise: Float32Array) => Float32Array): void {
	const start = Math.floor(at * RATE), n = Math.min(out.length - start, Math.floor((attack + decay * 6) * RATE));
	if (n <= 0) return;
	const burst = colour(whiteNoise(n, random));
	for (let i = 0; i < n; i++) {
		const t = i / RATE, rise = t < attack ? (t / attack) ** 2 : 1;
		out[start + i] += burst[i] * rise * Math.exp(-Math.max(0, t - attack) / decay) * loud;
	}
}

/** Many tiny bursts of noise from `at` on, bunched towards its start over `spread` seconds: things cracking and
 *  grinding under a sole. Each is coloured by `colour` and dies in about a third of its length. */
function crackle(out: Float32Array, random: Random, at: number, spread: number, count: number, longest: number, loud: number, colour: (burst: Float32Array) => Float32Array): void {
	for (let k = 0; k < count; k++) {
		const start = Math.floor((at + spread * random.next() ** 1.6) * RATE), length = Math.floor((0.0012 + longest * random.next()) * RATE);
		if (start >= out.length) continue;
		const burst = colour(whiteNoise(length, random)), level = loud * (0.25 + 0.75 * random.next() * random.next());
		for (let i = 0; i < length && start + i < out.length; i++) out[start + i] += burst[i] * Math.exp(-i / (length * 0.3)) * level;
	}
}

/** Scales a sound so that its loudest sample is `peak` (the surfaces' relative levels are set in tread()). */
function normalize(data: Float32Array, peak: number): Float32Array {
	let max = 1e-9;
	for (const v of data) max = Math.max(max, Math.abs(v));
	for (let i = 0; i < data.length; i++) data[i] *= peak / max;
	return data;
}

const VARIANTS = 6;

/** Each kind of ground: how long a step on it rings out, and how one is made (heel at `heel`, ball at `ball`). */
const STEP_RECIPES: Record<Surface, { seconds: number; make: (out: Float32Array, random: Random, heel: number, ball: number) => void }> = {
	// Dry leaf litter: a papery crunch, many brittle cracks spread over the roll of the foot, and now and then a twig.
	leaves: {
		seconds: 0.5,
		make: (out, random, heel, ball) => {
			const crack = (b: Float32Array) => biquad(biquad(b, 'bandpass', 1900 + 4200 * random.next(), 0.9), 'highpass', 900, 0.7);
			crackle(out, random, heel, 0.16, 34 + random.int(16), 0.009, 0.9, crack);
			crackle(out, random, ball, 0.14, 22 + random.int(12), 0.007, 0.65, crack);
			swish(out, random, heel, 0.02, 0.07, 0.12, (b) => biquad(b, 'bandpass', 3200, 0.5));
			if (random.next() < 0.35) ring(out, ball + 0.02 * random.next(), 1600 + 1400 * random.next(), 0.004, 0.35);
			ring(out, heel, 72 + 14 * random.next(), 0.022, 0.32, 0.25);
		}
	},
	// Dry grass: stems brushing the boot and bending flat; a soft, high hiss with a few fine snaps, over a muffled thud.
	grass: {
		seconds: 0.42,
		make: (out, random, heel, ball) => {
			const hiss = (b: Float32Array) => biquad(biquad(b, 'bandpass', 4200 + 1800 * random.next(), 0.7), 'lowpass', 9000, 0.7);
			swish(out, random, heel - 0.025, 0.035, 0.05, 0.42, hiss);
			swish(out, random, ball - 0.01, 0.03, 0.06, 0.3, hiss);
			crackle(out, random, heel, 0.12, 8 + random.int(8), 0.003, 0.35, (b) => biquad(b, 'highpass', 5000, 0.7));
			ring(out, heel, 66 + 12 * random.next(), 0.03, 0.28, 0.3);
		}
	},
	// Firm soil: mostly the thud of the weight, a dull knock, and a little grit scuffed under the sole.
	dirt: {
		seconds: 0.3,
		make: (out, random, heel, ball) => {
			ring(out, heel, 88 + 18 * random.next(), 0.026, 0.3, 0.3);
			swish(out, random, heel, 0.001, 0.018, 3, (b) => biquad(b, 'bandpass', 550 + 250 * random.next(), 0.7));
			swish(out, random, heel, 0.0005, 0.006, 1, (b) => biquad(b, 'lowpass', 2600, 0.7));
			crackle(out, random, heel + 0.004, 0.06, 8 + random.int(6), 0.004, 0.6, (b) => biquad(b, 'bandpass', 1500 + 2200 * random.next(), 1.2));
			ring(out, ball, 110 + 20 * random.next(), 0.016, 0.2, 0.3);
			swish(out, random, ball, 0.012, 0.03, 0.4, (b) => biquad(b, 'bandpass', 2600, 0.6));
		}
	},
	// Damp soil at the water's edge: the sole smacks into it, sinks with a wet squelch, and comes out with a suck.
	mud: {
		seconds: 0.55,
		make: (out, random, heel, ball) => {
			ring(out, heel, 70 + 12 * random.next(), 0.034, 0.45, 0.4);
			swish(out, random, heel, 0.0006, 0.007, 0.7, (b) => biquad(b, 'bandpass', 1300 + 500 * random.next(), 0.8));
			// The squelch: a resonance in the squeezed mud, rising as it is pressed out.
			swish(out, random, heel + 0.01, 0.018, 0.05, 1.1, (b) => biquad(biquad(b, 'bandpass', 380 + 180 * random.next(), 2.4), 'lowpass', 1400, 0.7));
			ring(out, heel + 0.03, 260 + 80 * random.next(), 0.03, 0.22, -0.7);
			// The suck as the foot lifts.
			const lift = ball + 0.16 + 0.07 * random.next();
			swish(out, random, lift, 0.025, 0.03, 0.6, (b) => biquad(b, 'bandpass', 700 + 300 * random.next(), 1.6));
			ring(out, lift + 0.02, 420 + 160 * random.next(), 0.012, 0.3, -0.9);
			crackle(out, random, heel + 0.015, 0.12, 8, 0.004, 0.12, (b) => biquad(b, 'bandpass', 2500, 1.0));
		}
	},
	// River gravel: stones grinding on stones, the clack of pebbles knocked together, a firm thud under it.
	gravel: {
		seconds: 0.38,
		make: (out, random, heel, ball) => {
			const grind = (b: Float32Array) => biquad(b, 'bandpass', 900 + 3400 * random.next(), 1.4);
			crackle(out, random, heel, 0.13, 26 + random.int(12), 0.007, 0.85, grind);
			crackle(out, random, ball, 0.1, 16 + random.int(8), 0.006, 0.6, grind);
			for (let k = 0, n = 5 + random.int(5); k < n; k++) ring(out, heel + 0.16 * random.next() ** 1.5, 2200 + 3300 * random.next(), 0.0018 + 0.0025 * random.next(), 0.22 + 0.25 * random.next());
			ring(out, heel, 96 + 16 * random.next(), 0.02, 0.3, 0.3);
		}
	},
	// Bare wet rock: a hard, short heel tap with a hollow knock in it, grit scraping under the sole, the ball's lighter tap.
	rock: {
		seconds: 0.26,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.0003, 0.0022, 1.2, (b) => biquad(b, 'highpass', 1200, 0.7));
			ring(out, heel, 210 + 70 * random.next(), 0.009, 0.25);
			ring(out, heel, 1500 + 700 * random.next(), 0.0022, 0.3);
			ring(out, heel, 560 + 180 * random.next(), 0.005, 0.35);
			ring(out, heel, 120 + 20 * random.next(), 0.014, 0.3, 0.2);
			swish(out, random, heel + 0.004, 0.006, 0.02, 0.12, (b) => biquad(b, 'highpass', 3200, 0.7));
			swish(out, random, ball, 0.0003, 0.0014, 0.45, (b) => biquad(b, 'highpass', 1600, 0.7));
			ring(out, ball, 300 + 90 * random.next(), 0.006, 0.3);
			// (it is wet: the sole smacks a little)
			swish(out, random, heel + 0.002, 0.001, 0.006, 0.18, (b) => biquad(b, 'bandpass', 1800, 0.9));
		}
	},
	// Ankle-deep water: the foot slaps the surface and throws it up in a bright splash, drops fall back, bubbles ring.
	splash: {
		seconds: 0.6,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.003, 0.05, 0.9, (b) => biquad(biquad(b, 'bandpass', 1300 + 700 * random.next(), 0.55), 'lowpass', 6500, 0.7));
			swish(out, random, heel + 0.01, 0.006, 0.09, 0.32, (b) => biquad(b, 'highpass', 3000, 0.7));
			// Drops falling back, and the bubbles pulled under: short tones rising as they die.
			for (let k = 0, n = 14 + random.int(10); k < n; k++) ring(out, heel + 0.04 + 0.36 * random.next() ** 1.3, 900 + 2800 * random.next(), 0.004 + 0.01 * random.next(), 0.08 + 0.18 * random.next(), -0.25);
			// The gravel under the water, dull.
			crackle(out, random, ball, 0.07, 8, 0.005, 0.25, (b) => biquad(b, 'lowpass', 1600, 0.8));
			ring(out, heel, 80 + 14 * random.next(), 0.02, 0.35, 0.3);
		}
	},
	// Knee-deep: no slap, the leg pushes through the water: a slow low slosh, a swirl after it, deeper bubbles.
	wade: {
		seconds: 0.9,
		make: (out, random, heel) => {
			const slosh = (b: Float32Array) => biquad(biquad(b, 'bandpass', 420 + 220 * random.next(), 0.9), 'lowpass', 1800, 0.7);
			swish(out, random, heel - 0.04, 0.07, 0.11, 0.9, slosh);
			swish(out, random, heel + 0.16 + 0.06 * random.next(), 0.06, 0.12, 0.5, slosh);
			swish(out, random, heel, 0.05, 0.12, 0.16, (b) => biquad(b, 'bandpass', 2200, 0.6));
			for (let k = 0, n = 10 + random.int(8); k < n; k++) ring(out, heel + 0.05 + 0.5 * random.next(), 320 + 900 * random.next(), 0.008 + 0.014 * random.next(), 0.1 + 0.2 * random.next(), -0.3);
		}
	}
};

/** One footstep on each kind of ground, several variants of each (no two steps sound alike); and the thump of the
 *  body landing after a fall, played under both feet. */
function footsteps(): { steps: Record<Surface, Float32Array[]>; landing: Float32Array[] } {
	const random = new Random(606);
	const steps = {} as Record<Surface, Float32Array[]>;
	for (const surface of SURFACES) {
		const recipe = STEP_RECIPES[surface];
		steps[surface] = Array.from({ length: VARIANTS }, () => {
			const out = new Float32Array(Math.floor(recipe.seconds * RATE));
			const heel = 0.004 + 0.004 * random.next();
			recipe.make(out, random, heel, heel + 0.075 + 0.05 * random.next());
			return normalize(out, 0.7);
		});
	}
	const landing = [0, 1, 2].map(() => {
		const out = new Float32Array(Math.floor(0.3 * RATE));
		ring(out, 0.002, 54 + 10 * random.next(), 0.05, 1, 0.35);
		swish(out, random, 0.002, 0.002, 0.03, 0.5, (b) => biquad(b, 'lowpass', 320, 0.8));
		return normalize(out, 0.7);
	});
	return { steps, landing };
}

export interface Sounds {
	river: Stereo;
	falls: Stereo;
	wind: Stereo;
	rustle: Stereo;
	birds: Float32Array[];
	steps: Record<Surface, Float32Array[]>;
	landing: Float32Array[];
}
let sounds: Promise<Sounds> | null = null;

/** Computes every buffer, in one go (audio-worker.ts runs this off the main thread). */
export function synthesizeAll(): Sounds {
	return { river: riverLoop(), falls: fallsLoop(), wind: windLoop(), rustle: rustleLoop(), birds: birdCalls(), ...footsteps() };
}

/** The same on this thread, letting the page breathe between layers (where there are no module workers). */
async function synthesizeHere(): Promise<Sounds> {
	const pause = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));
	const river = riverLoop();
	await pause();
	const falls = fallsLoop();
	await pause();
	const wind = windLoop();
	await pause();
	const rustle = rustleLoop();
	await pause();
	return { river, falls, wind, rustle, birds: birdCalls(), ...footsteps() };
}

/** Computes the buffers (once). Synthesis takes over a second of computing: it runs in a worker, so that the page
 *  meanwhile starts the GL context and builds the valley. The same code with the same seeds: the same samples. */
function synthesize(): Promise<Sounds> {
	sounds ??= new Promise<Sounds>((resolve, reject) => {
		let worker: Worker;
		try {
			worker = new Worker(new URL('./audio-worker.ts', import.meta.url), { type: 'module' });
		} catch {
			synthesizeHere().then(resolve, reject);
			return;
		}
		const fallBack = (): void => {
			worker.terminate();
			synthesizeHere().then(resolve, reject);
		};
		worker.onmessage = (event: MessageEvent<Sounds>) => {
			worker.terminate();
			resolve(event.data);
		};
		worker.onerror = fallBack;
		worker.onmessageerror = fallBack;
	});
	return sounds;
}

// -- the mix ----------------------------------------------------------------------------------------------------------

/** How loud, how bright and where in the stereo field each source is, for a listener. */
function mixFor(listener: Listener, time: number): Record<Layer, { gain: number; pan: number; cutoff: number }> {
	const [x, y, z] = listener.position;
	// The river: nearest water is straight across to the centre line (it also sounds from up and down stream).
	const cx = riverX(z), above = Math.max(0, y - waterLevel(z));
	const away = Math.hypot(Math.max(0, bankDistance(x, z)), above * 0.7);
	const river = 1 / (1 + (away / 9) ** 2) * 0.9 + 0.1 / (1 + (away / 60) ** 2);
	const side = clamp(((cx - x) * listener.right[0]) / 6, -1, 1) * Math.min(1, Math.abs(cx - x) / 4);
	// The falls: one place.
	const fz = (FALLS[0].z + FALLS[1].z) / 2, fx = riverX(fz), fy = waterLevel(fz);
	const dx = fx - x, dy = fy - y, dz = fz - z, d = Math.hypot(dx, dy, dz);
	const falls = 1 / (1 + (d / 11) ** 2);
	const fallsPan = clamp((dx * listener.right[0] + dz * listener.right[2]) / Math.max(d, 4), -1, 1) * 0.85;
	const g = gust(x, z, time);
	// Higher up, more wind and less water.
	const height = clamp(above / 25, 0, 1);
	return {
		river: { gain: 0.5 * river, pan: side * 0.6, cutoff: 1500 + 9000 / (1 + away / 12) },
		falls: { gain: 0.9 * falls, pan: fallsPan, cutoff: 900 + 12000 / (1 + d / 14) },
		wind: { gain: (0.07 + 0.36 * g * g) * (1 + 0.6 * height), pan: 0.25 * Math.sin(time * 0.13), cutoff: 2500 + 5000 * g },
		rustle: { gain: 0.04 + 0.32 * g * g, pan: 0, cutoff: 12000 },
		birds: { gain: 0.7 - 0.2 * falls, pan: 0, cutoff: 12000 }
	};
}

interface Voice {
	gain: GainNode;
	filter: BiquadFilterNode;
	pan: StereoPannerNode;
}

/** Builds the graph on `context` (live or offline). */
type Solo = Layer | 'steps' | null;
interface Graph {
	voices: Record<Layer, Voice>;
	master: GainNode;
	sources: AudioBufferSourceNode[];
	birds: AudioBuffer[];
	/** Footsteps: where they are mixed in, the recordings per surface, and the body's thump on landing. */
	stepsOut: GainNode;
	steps: Record<Surface, AudioBuffer[]>;
	landing: AudioBuffer[];
}

function build(context: BaseAudioContext, s: Sounds, solo: Solo): Graph {
	const master = context.createGain();
	master.gain.value = MASTER;
	// A gentle limiter, so that standing in the spray of the falls cannot clip.
	const limiter = context.createDynamicsCompressor();
	limiter.threshold.value = -9;
	limiter.knee.value = 6;
	limiter.ratio.value = 12;
	limiter.attack.value = 0.004;
	limiter.release.value = 0.2;
	master.connect(limiter).connect(context.destination);
	const voices = {} as Record<Layer, Voice>;
	const sources: AudioBufferSourceNode[] = [];
	for (const layer of LAYERS) {
		const gain = context.createGain(), filter = context.createBiquadFilter(), pan = context.createStereoPanner();
		gain.gain.value = 0;
		filter.type = 'lowpass';
		filter.Q.value = 0.5;
		filter.connect(pan).connect(gain);
		if (!solo || solo === layer) gain.connect(master);
		voices[layer] = { gain, filter, pan };
		if (layer === 'birds') continue;
		const stereo = s[layer];
		const buffer = context.createBuffer(2, stereo[0].length, RATE);
		buffer.copyToChannel(stereo[0] as Float32Array<ArrayBuffer>, 0);
		buffer.copyToChannel(stereo[1] as Float32Array<ArrayBuffer>, 1);
		const source = context.createBufferSource();
		source.buffer = buffer;
		source.loop = true;
		source.connect(filter);
		source.start();
		sources.push(source);
	}
	const birds = s.birds.map((call) => {
		const buffer = context.createBuffer(1, call.length, RATE);
		buffer.copyToChannel(call as Float32Array<ArrayBuffer>, 0);
		return buffer;
	});
	const mono = (data: Float32Array): AudioBuffer => {
		const buffer = context.createBuffer(1, data.length, RATE);
		buffer.copyToChannel(data as Float32Array<ArrayBuffer>, 0);
		return buffer;
	};
	const stepsOut = context.createGain();
	stepsOut.gain.value = 0.55;
	if (!solo || solo === 'steps') stepsOut.connect(master);
	const steps = Object.fromEntries(SURFACES.map((surface) => [surface, s.steps[surface].map(mono)])) as Record<Surface, AudioBuffer[]>;
	return { voices, master, sources, birds, stepsOut, steps, landing: s.landing.map(mono) };
}

/** How loud each ground is underfoot, relative to the others (each recording peaks at the same level). */
const STEP_LEVEL: Record<Surface, number> = { leaves: 1, grass: 0.7, dirt: 0.75, mud: 0.85, gravel: 1, rock: 0.75, splash: 1.1, wade: 0.9 };

/**
 * One footstep at `when`: the listener's own, so close and just off centre, left foot then right. A harder step is
 * louder and brighter (a low-pass opens with the force); rate and level vary a little, so no two are alike. A landing
 * is both feet, a few hundredths of a second apart, over the thump of the body.
 */
function tread(context: BaseAudioContext, graph: Graph, surface: Surface, force: number, left: boolean, random: Random, when: number, landing = false): void {
	const play = (buffer: AudioBuffer, at: number, gain: number, pan: number, rate: number): void => {
		const source = context.createBufferSource(), tone = context.createBiquadFilter(), level = context.createGain(), place = context.createStereoPanner();
		source.buffer = buffer;
		source.playbackRate.value = rate;
		tone.type = 'lowpass';
		tone.frequency.value = 1800 + 16000 * force * force;
		tone.Q.value = 0.5;
		level.gain.value = gain;
		place.pan.value = pan;
		source.connect(tone).connect(place).connect(level).connect(graph.stepsOut);
		source.start(at);
	};
	const variants = graph.steps[surface];
	const pick = (): AudioBuffer => variants[random.int(variants.length)];
	const loud = (0.3 + 0.7 * force) * STEP_LEVEL[surface] * (0.85 + 0.3 * random.next());
	const side = left ? -0.18 : 0.18;
	play(pick(), when, loud, side, 0.92 + 0.16 * random.next());
	if (!landing) return;
	play(pick(), when + 0.02 + 0.04 * random.next(), loud * 0.8, -side, 0.88 + 0.12 * random.next());
	play(graph.landing[random.int(graph.landing.length)], when, 0.5 + 0.5 * force, 0, 0.9 + 0.2 * random.next());
}

/** One bird call at `when`: somewhere to the left or right, nearer or farther. */
function sing(context: BaseAudioContext, birds: AudioBuffer[], into: AudioNode, random: Random, when: number): void {
	const source = context.createBufferSource();
	// Songbirds mostly; the woodpecker (the last call) now and then.
	source.buffer = birds[random.next() < 0.1 ? birds.length - 1 : random.int(birds.length - 1)];
	source.playbackRate.value = 0.94 + 0.12 * random.next();
	const far = random.next();
	const gain = context.createGain(), pan = context.createStereoPanner(), air = context.createBiquadFilter();
	gain.gain.value = 0.3 * (1 - 0.75 * far);
	pan.pan.value = random.signed() * 0.9;
	air.type = 'lowpass';
	air.frequency.value = 9000 - 5500 * far;
	source.connect(air).connect(pan).connect(gain).connect(into);
	source.start(when);
}

function apply(voices: Record<Layer, Voice>, listener: Listener, time: number, at: number, smooth: number): void {
	const mix = mixFor(listener, time);
	for (const layer of LAYERS) {
		const v = voices[layer], m = mix[layer];
		if (smooth > 0) {
			v.gain.gain.setTargetAtTime(m.gain, at, smooth);
			v.pan.pan.setTargetAtTime(m.pan, at, smooth);
			v.filter.frequency.setTargetAtTime(m.cutoff, at, smooth);
		} else {
			v.gain.gain.setValueAtTime(m.gain, at);
			v.pan.pan.setValueAtTime(m.pan, at);
			v.filter.frequency.setValueAtTime(m.cutoff, at);
		}
	}
}

export class Soundscape {
	private context: AudioContext | null = null;
	private voices: Record<Layer, Voice> | null = null;
	private master: GainNode | null = null;
	private birds: AudioBuffer[] = [];
	private graph: Graph | null = null;
	private leftFoot = false;
	private sources: AudioBufferSourceNode[] = [];
	private readonly random = new Random(Date.now() & 0xffff);
	private nextBird = 0;
	private muted = false;
	private disposed = false;

	/** Call from a click: browsers only let sound start on a gesture. */
	async start(muted: boolean): Promise<void> {
		this.muted = muted;
		const Context = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
		if (!Context) return;
		const context = (this.context = new Context({ sampleRate: RATE }));
		void context.resume();
		const s = await synthesize();
		if (this.disposed) return;
		const graph = build(context, s, null);
		this.graph = graph;
		this.voices = graph.voices;
		this.master = graph.master;
		this.birds = graph.birds;
		this.sources = graph.sources;
		// Fade in over two seconds.
		graph.master.gain.setValueAtTime(0, context.currentTime);
		graph.master.gain.linearRampToValueAtTime(this.muted ? 0 : MASTER, context.currentTime + 2);     // (muted meanwhile, perhaps)
		this.nextBird = context.currentTime + 1.5;
	}

	/** Every frame: follow the listener, and keep the birds singing. */
	update(listener: Listener, time: number): void {
		const context = this.context;
		if (!context || !this.voices || context.state !== 'running') return;
		apply(this.voices, listener, time, context.currentTime, 0.12);
		if (context.currentTime > this.nextBird - 0.5) {
			sing(context, this.birds, this.voices.birds.filter, this.random, this.nextBird);
			// Birds answer each other in bursts, then leave a silence.
			this.nextBird += this.random.next() < 0.45 ? 0.7 + 1.3 * this.random.next() : 2.5 + 6 * this.random.next();
		}
	}

	/** A foot came down (camera.ts says on what, how hard, and whether it is a landing). */
	step(surface: Surface, force: number, landing = false): void {
		const context = this.context;
		if (!context || !this.graph || context.state !== 'running') return;
		this.leftFoot = !this.leftFoot;
		tread(context, this.graph, surface, force, this.leftFoot, this.random, context.currentTime, landing);
	}

	setMuted(muted: boolean): void {
		this.muted = muted;
		if (!this.context || !this.master) return;
		this.master.gain.cancelScheduledValues(this.context.currentTime);
		this.master.gain.setTargetAtTime(muted ? 0 : MASTER, this.context.currentTime, 0.08);
	}

	/** Pauses or resumes with the picture. */
	setRunning(running: boolean): void {
		const context = this.context;
		if (!context || this.disposed) return;
		if (running && context.state === 'suspended') {
			void context.resume();
			this.nextBird = Math.max(this.nextBird, context.currentTime + 1);
		} else if (!running && context.state === 'running') void context.suspend();
	}

	dispose(): void {
		this.disposed = true;
		for (const source of this.sources) source.stop();
		void this.context?.close();
		this.context = null;
	}
}

/**
 * Renders `seconds` of the soundscape as a listener at a fixed place would hear it, without playing it.
 * `solo` renders one layer alone; `walking` adds footsteps on that ground at a walking pace (solo 'steps': only
 * them). Used to measure levels and to export a WAV.
 */
export async function render(seconds: number, listener: Listener, solo: Solo = null, walking: Surface | null = null): Promise<Stereo> {
	const s = await synthesize();
	const context = new OfflineAudioContext(2, Math.floor(seconds * RATE), RATE);
	const graph = build(context, s, solo);
	// The wind's gusts, in steps of a twentieth of a second.
	for (let t = 0; t < seconds; t += 0.05) apply(graph.voices, listener, t, t, 0);
	const random = new Random(77);
	for (let t = 1.2; t < seconds; t += random.next() < 0.45 ? 0.7 + 1.3 * random.next() : 2.5 + 6 * random.next()) sing(context, graph.birds, graph.voices.birds.filter, random, t);
	if (walking) for (let t = 0.5, n = 0; t < seconds; t += 0.34 * (0.95 + 0.1 * random.next()), n++) tread(context, graph, walking, 0.7, (n & 1) === 0, random, t);
	const buffer = await context.startRendering();
	return [buffer.getChannelData(0), buffer.getChannelData(1)];
}

/** One footstep (or a landing) alone, rendered offline: how the test scripts check each ground's sound. */
export async function renderStep(surface: Surface, force: number, landing = false, seed = 1): Promise<Stereo> {
	const s = await synthesize();
	const context = new OfflineAudioContext(2, Math.floor(1.2 * RATE), RATE);
	const graph = build(context, s, 'steps');
	tread(context, graph, surface, force, seed % 2 === 0, new Random(seed), 0.05, landing);
	const buffer = await context.startRendering();
	return [buffer.getChannelData(0), buffer.getChannelData(1)];
}
