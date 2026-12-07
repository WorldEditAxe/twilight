// The walker's footsteps, synthesized: one recording per kind of ground underfoot (scene/physics.ts says which), each
// in several variants, computed once in a worker (footsteps.worker.ts) and then only played (audio.ts).
//
// A step is two contacts: the heel strikes, then the weight rolls onto the ball of the foot a tenth of a second
// later, softer. Each contact is made of three kinds of sound, mixed by what the ground is:
//   * the body: the ground taking the weight, a low damped thump (short on concrete, hollow on boards);
//   * resonances: what rings when struck, as damped sines (a cast-iron manhole cover, the bars of a drain, a plank);
//   * texture: noise, as a smooth filtered burst (the wet sole slapping and peeling off, water thrown up) or as many
//     tiny bursts a few milliseconds long (grit crunching under the sole, cardboard crumpling).
// It rains: everything outdoors is wet, and sounds it.

import type { Surface } from './scene/physics';

export const STEP_RATE = 44100;
const RATE = STEP_RATE;
const VARIANTS = 6;

export const SURFACES: Surface[] = ['asphalt', 'puddle', 'concrete', 'stairs', 'manhole', 'grate', 'metal', 'tile', 'wood', 'plastic', 'cardboard', 'carpet', 'tatami'];

export interface StepSounds {
	steps: Record<Surface, Float32Array[]>;
	/** The thump of the body landing after a fall, played under both feet. */
	landing: Float32Array[];
}

/** A small seeded generator (mulberry32): the same seed, the same sounds. */
class Random {
	#a: number;
	constructor(seed: number) {
		this.#a = seed >>> 0;
	}
	next(): number {
		this.#a = (this.#a + 0x6d2b79f5) >>> 0;
		let t = this.#a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	}
	int(n: number): number {
		return Math.floor(this.next() * n);
	}
}

// -- building blocks --------------------------------------------------------------------------------------------------

function whiteNoise(n: number, random: Random): Float32Array {
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = random.next() * 2 - 1;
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

/** A damped sine at `at` seconds: something with a body ringing once. `glide` bends the pitch over the ring (down
 *  for a thing giving way, negative: up, as a closing air pocket does). */
function ring(out: Float32Array, at: number, frequency: number, decay: number, loud: number, glide = 0): void {
	const start = Math.floor(at * RATE), n = Math.min(out.length - start, Math.floor(decay * 7 * RATE));
	let phase = 0;
	for (let i = 0; i < n; i++) {
		const t = i / RATE;
		phase += (2 * Math.PI * frequency * (1 - glide * Math.min(1, t / (decay * 3)))) / RATE;
		out[start + i] += Math.sin(phase) * Math.exp(-t / decay) * Math.min(1, t / 0.0007) * loud;
	}
}

/** Several damped sines at once: a struck plate or bar, its partials not in harmony (`spread` detunes them). */
function strike(out: Float32Array, random: Random, at: number, partials: [frequency: number, decay: number, loud: number][], loud: number, spread = 0.04): void {
	for (const [f, decay, level] of partials) ring(out, at, f * (1 + spread * (random.next() * 2 - 1)), decay, level * loud);
}

/** Filtered noise with a smooth envelope at `at`: rises over `attack`, dies with time constant `decay`. */
function swish(out: Float32Array, random: Random, at: number, attack: number, decay: number, loud: number, colour: (noise: Float32Array) => Float32Array): void {
	const start = Math.floor(Math.max(0, at) * RATE), n = Math.min(out.length - start, Math.floor((attack + decay * 6) * RATE));
	if (n <= 0) return;
	const burst = colour(whiteNoise(n, random));
	for (let i = 0; i < n; i++) {
		const t = i / RATE, rise = t < attack ? (t / attack) ** 2 : 1;
		out[start + i] += burst[i] * rise * Math.exp(-Math.max(0, t - attack) / decay) * loud;
	}
}

/** Many tiny bursts of noise from `at` on, bunched towards its start over `spread` seconds: grit, crumpling. */
function crackle(out: Float32Array, random: Random, at: number, spread: number, count: number, longest: number, loud: number, colour: (burst: Float32Array) => Float32Array): void {
	for (let k = 0; k < count; k++) {
		const start = Math.floor((at + spread * random.next() ** 1.6) * RATE), length = Math.floor((0.0012 + longest * random.next()) * RATE);
		if (start >= out.length) continue;
		const burst = colour(whiteNoise(length, random)), level = loud * (0.25 + 0.75 * random.next() * random.next());
		for (let i = 0; i < length && start + i < out.length; i++) out[start + i] += burst[i] * Math.exp(-i / (length * 0.3)) * level;
	}
}

/** A hard sole's click: a millisecond or two of bright noise. */
function click(out: Float32Array, random: Random, at: number, loud: number, from = 1500, decay = 0.0016): void {
	swish(out, random, at, 0.0002, decay, loud, (b) => biquad(b, 'highpass', from, 0.7));
}

/** The wet sole: water squeezed out from under it as it lands, and the suck as it peels off. */
function wet(out: Float32Array, random: Random, heel: number, ball: number, loud: number): void {
	swish(out, random, heel + 0.001, 0.002, 0.022, 0.5 * loud, (b) => biquad(b, 'highpass', 4200 + 1500 * random.next(), 0.7));
	swish(out, random, ball + 0.06 + 0.04 * random.next(), 0.012, 0.018, 0.35 * loud, (b) => biquad(b, 'bandpass', 3000 + 1500 * random.next(), 0.9));
}

/** Scales a sound so that its loudest sample is `peak` (relative levels are set where it is played). */
function normalize(data: Float32Array, peak: number): Float32Array {
	let max = 1e-9;
	for (const v of data) max = Math.max(max, Math.abs(v));
	for (let i = 0; i < data.length; i++) data[i] *= peak / max;
	return data;
}

// -- the grounds ------------------------------------------------------------------------------------------------------

type Recipe = { seconds: number; make: (out: Float32Array, random: Random, heel: number, ball: number) => void };

const RECIPES: Record<Surface, Recipe> = {
	// Wet asphalt: a gritty, slightly dull slap; the sole squeezes water out, grit crunches, the ball peels off.
	asphalt: {
		seconds: 0.36,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.0005, 0.011, 1.6, (b) => biquad(b, 'bandpass', 1500 + 700 * random.next(), 0.7));
			click(out, random, heel, 0.4, 2000);
			crackle(out, random, heel, 0.05, 10 + random.int(6), 0.003, 0.35, (b) => biquad(b, 'bandpass', 2200 + 3000 * random.next(), 1.3));
			ring(out, heel, 92 + 16 * random.next(), 0.018, 0.25, 0.3);
			swish(out, random, ball, 0.0005, 0.008, 0.9, (b) => biquad(b, 'bandpass', 1800 + 600 * random.next(), 0.7));
			wet(out, random, heel, ball, 1);
		}
	},
	// A puddle: the foot comes down into water over asphalt: a splash, drops falling back, a few bubbles.
	puddle: {
		seconds: 0.55,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.0005, 0.008, 0.7, (b) => biquad(b, 'bandpass', 1500, 0.7));
			swish(out, random, heel + 0.002, 0.003, 0.04, 1.4, (b) => biquad(biquad(b, 'bandpass', 1300 + 800 * random.next(), 0.55), 'lowpass', 7000, 0.7));
			swish(out, random, heel + 0.01, 0.006, 0.07, 0.4, (b) => biquad(b, 'highpass', 3200, 0.7));
			for (let k = 0, n = 12 + random.int(10); k < n; k++) ring(out, heel + 0.03 + 0.32 * random.next() ** 1.3, 900 + 3000 * random.next(), 0.003 + 0.008 * random.next(), 0.06 + 0.16 * random.next(), -0.25);
			swish(out, random, ball, 0.004, 0.03, 0.5, (b) => biquad(b, 'bandpass', 1800, 0.6));
			ring(out, heel, 150 + 30 * random.next(), 0.01, 0.2);
		}
	},
	// Concrete (the gutters, the yards, a planter): harder and brighter than asphalt, with a scuff of grit.
	concrete: {
		seconds: 0.32,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.0003, 0.006, 1.2, (b) => biquad(b, 'bandpass', 2400 + 800 * random.next(), 0.8));
			click(out, random, heel, 0.7, 1800);
			ring(out, heel, 135 + 25 * random.next(), 0.014, 0.3, 0.2);
			crackle(out, random, heel + 0.003, 0.07, 12 + random.int(8), 0.003, 0.4, (b) => biquad(b, 'bandpass', 2500 + 3500 * random.next(), 1.3));
			swish(out, random, heel + 0.01, 0.01, 0.025, 0.25, (b) => biquad(b, 'bandpass', 3200, 0.7));
			swish(out, random, ball, 0.0003, 0.005, 0.7, (b) => biquad(b, 'bandpass', 2800, 0.8));
			wet(out, random, heel, ball, 0.5);
		}
	},
	// Concrete steps: the toe catches the riser with a scuff, then the weight comes down hard on the tread.
	stairs: {
		seconds: 0.34,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.012, 0.02, 0.45, (b) => biquad(b, 'bandpass', 2200 + 900 * random.next(), 0.8));
			const tread = heel + 0.04 + 0.02 * random.next();
			swish(out, random, tread, 0.0003, 0.007, 1.3, (b) => biquad(b, 'bandpass', 2000 + 700 * random.next(), 0.8));
			click(out, random, tread, 0.7, 1600);
			ring(out, tread, 110 + 20 * random.next(), 0.022, 0.25, 0.25);
			crackle(out, random, tread, 0.05, 8, 0.003, 0.3, (b) => biquad(b, 'bandpass', 3000 + 2500 * random.next(), 1.3));
			swish(out, random, Math.max(ball, tread + 0.07), 0.0003, 0.005, 0.5, (b) => biquad(b, 'bandpass', 2600, 0.8));
		}
	},
	// A cast-iron manhole cover: a heavy clank that rings, and the lid rocking in its frame a moment later.
	manhole: {
		seconds: 0.5,
		make: (out, random, heel, ball) => {
			const iron: [number, number, number][] = [[330, 0.05, 0.55], [790, 0.035, 0.4], [1460, 0.02, 0.28], [2350, 0.012, 0.18], [3700, 0.006, 0.1]];
			click(out, random, heel, 0.8, 1200);
			strike(out, random, heel, iron, 1);
			ring(out, heel, 75 + 10 * random.next(), 0.02, 0.5, 0.2);
			const rock = heel + 0.022 + 0.02 * random.next();
			click(out, random, rock, 0.45, 1500);
			strike(out, random, rock, iron, 0.45, 0.06);
			click(out, random, ball, 0.35, 1800);
			strike(out, random, ball, iron, 0.25, 0.06);
			wet(out, random, heel, ball, 0.6);
		}
	},
	// A drain grating: thin bars ring higher and shorter than the cover, and buzz against their frame.
	grate: {
		seconds: 0.42,
		make: (out, random, heel, ball) => {
			const bars: [number, number, number][] = [[880, 0.028, 0.35], [1720, 0.02, 0.32], [2900, 0.012, 0.22], [4150, 0.008, 0.14]];
			click(out, random, heel, 0.8, 1600);
			strike(out, random, heel, bars, 1, 0.07);
			for (let k = 0, n = 3 + random.int(3), t = heel + 0.01; k < n; k++, t += 0.007 + 0.009 * random.next()) click(out, random, t, 0.3 * (1 - k / n), 2500, 0.001);
			ring(out, heel, 95, 0.015, 0.3, 0.2);
			click(out, random, ball, 0.4, 2000);
			strike(out, random, ball, bars, 0.35, 0.07);
			wet(out, random, heel, ball, 0.8);
		}
	},
	// Sheet metal (a vending machine's top, an air conditioner): hollow, booming, quick to die under the sole.
	metal: {
		seconds: 0.45,
		make: (out, random, heel, ball) => {
			const sheet: [number, number, number][] = [[175, 0.05, 0.3], [410, 0.04, 0.35], [1090, 0.02, 0.4], [2300, 0.01, 0.25], [3900, 0.005, 0.12]];
			click(out, random, heel, 0.6, 1400);
			strike(out, random, heel, sheet, 1, 0.08);
			click(out, random, ball, 0.3, 1800);
			strike(out, random, ball, sheet, 0.4, 0.08);
		}
	},
	// Shop tiles: a crisp click, the slight hollow of a tile on its bed, and the room answering.
	tile: {
		seconds: 0.32,
		make: (out, random, heel, ball) => {
			click(out, random, heel, 1.3, 2500, 0.0012);
			ring(out, heel, 2600 + 800 * random.next(), 0.003, 0.3);
			ring(out, heel, 850 + 200 * random.next(), 0.006, 0.25);
			ring(out, heel, 140 + 20 * random.next(), 0.012, 0.12);
			click(out, random, ball, 0.6, 2800, 0.001);
			ring(out, ball, 2900 + 600 * random.next(), 0.0025, 0.15);
			// A small room: the click comes back off the walls, duller each time.
			const dry = out.slice();
			for (const [delay, gain] of [[0.009, 0.28], [0.017, 0.2], [0.029, 0.13], [0.043, 0.08]]) {
				const d = Math.floor(delay * RATE), echo = biquad(dry.slice(), 'lowpass', 5000 - delay * 60000, 0.7);
				for (let i = d; i < out.length; i++) out[i] += echo[i - d] * gain;
			}
		}
	},
	// Boards (the izakaya's floor, the pallets): a hollow knock of planks over a void, now and then a creak.
	wood: {
		seconds: 0.42,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.0003, 0.0025, 1.2, (b) => biquad(b, 'lowpass', 3500, 0.7));
			strike(out, random, heel, [[105, 0.03, 0.25], [230, 0.02, 0.35], [470, 0.012, 0.4], [960, 0.006, 0.25], [1900, 0.003, 0.12]], 1, 0.1);
			swish(out, random, ball, 0.0003, 0.0018, 0.4, (b) => biquad(b, 'lowpass', 3500, 0.7));
			strike(out, random, ball, [[140, 0.02, 0.4], [320, 0.012, 0.25]], 0.6, 0.1);
			if (random.next() < 0.4) {
				// The creak: a nail sliding in its hole, stick and slip, tens of times a second.
				const at = ball + 0.02, rate = 45 + 50 * random.next(), creak = new Float32Array(Math.floor(0.14 * RATE));
				for (let t = 0; t < 0.14; t += 1 / (rate * (1 + 0.6 * t))) creak[Math.floor(t * RATE)] += Math.sin((Math.PI * t) / 0.14);
				biquad(biquad(creak, 'bandpass', 650 + 400 * random.next(), 5), 'bandpass', 1100, 1.5);
				const start = Math.floor(at * RATE);
				for (let i = 0; i < creak.length && start + i < out.length; i++) out[start + i] += creak[i] * 2.5;
			}
		}
	},
	// A plastic crate: a hollow, papery-bright knock, the frame flexing.
	plastic: {
		seconds: 0.26,
		make: (out, random, heel, ball) => {
			swish(out, random, heel, 0.0003, 0.003, 0.7, (b) => biquad(b, 'bandpass', 1600, 0.8));
			strike(out, random, heel, [[270, 0.016, 0.6], [650, 0.01, 0.4], [1350, 0.006, 0.25]], 1, 0.08);
			strike(out, random, ball, [[300, 0.012, 0.4], [720, 0.008, 0.25]], 0.5, 0.08);
		}
	},
	// Cardboard: a soft thud, the box buckling, its walls crumpling.
	cardboard: {
		seconds: 0.36,
		make: (out, random, heel, ball) => {
			ring(out, heel, 120 + 20 * random.next(), 0.02, 0.25, 0.3);
			swish(out, random, heel, 0.002, 0.03, 1.2, (b) => biquad(b, 'bandpass', 800 + 300 * random.next(), 0.7));
			crackle(out, random, heel + 0.005, 0.15, 16 + random.int(8), 0.006, 0.5, (b) => biquad(b, 'bandpass', 1300 + 2500 * random.next(), 1.0));
			swish(out, random, ball, 0.004, 0.03, 0.5, (b) => biquad(b, 'bandpass', 1000, 0.7));
		}
	},
	// Carpet tiles over a slab (an office, a parlour): the pile swallows the click; what is left is a soft, dull pad of
	// the heel, the brush of the sole across the loops, and the slab under it all, very low.
	carpet: {
		seconds: 0.34,
		make: (out, random, heel, ball) => {
			ring(out, heel, 70 + 14 * random.next(), 0.022, 0.42, 0.25);
			swish(out, random, heel, 0.003, 0.02, 0.8, (b) => biquad(b, 'lowpass', 900 + 300 * random.next(), 0.7));
			swish(out, random, heel + 0.01, 0.012, 0.05, 0.35, (b) => biquad(b, 'bandpass', 2600 + 800 * random.next(), 0.6));
			swish(out, random, ball, 0.004, 0.022, 0.45, (b) => biquad(b, 'lowpass', 1100, 0.7));
		}
	},
	// Tatami: woven rush over a core of straw, on boards. The foot presses the straw (a soft, dry crunch, short), the rush
	// rasps a little under the sole, and the boards beneath give the faintest hollow knock.
	tatami: {
		seconds: 0.38,
		make: (out, random, heel, ball) => {
			ring(out, heel, 96 + 20 * random.next(), 0.02, 0.3, 0.2);
			swish(out, random, heel, 0.002, 0.016, 0.9, (b) => biquad(b, 'bandpass', 700 + 250 * random.next(), 0.8));
			crackle(out, random, heel + 0.004, 0.07, 9 + random.int(6), 0.003, 0.3, (b) => biquad(b, 'bandpass', 3200 + 2500 * random.next(), 1.4));
			swish(out, random, ball, 0.006, 0.035, 0.5, (b) => biquad(b, 'bandpass', 2400 + 700 * random.next(), 0.7));
			crackle(out, random, ball, 0.05, 5 + random.int(4), 0.0025, 0.2, (b) => biquad(b, 'bandpass', 4000 + 2000 * random.next(), 1.4));
		}
	}
};

/** Every ground's steps, several variants of each (no two steps sound alike), and the landing thump. */
export function synthesizeSteps(): StepSounds {
	const random = new Random(9011);
	const steps = {} as Record<Surface, Float32Array[]>;
	for (const surface of SURFACES) {
		const recipe = RECIPES[surface];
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

/** The same in a worker (about 50 ms of computing kept off the page's thread); on this thread where there are none. */
export function synthesizeStepsOffThread(): Promise<StepSounds> {
	let worker: Worker;
	try {
		worker = new Worker(new URL('./footsteps.worker.ts', import.meta.url), { type: 'module' });
	} catch {
		return Promise.resolve(synthesizeSteps());
	}
	return new Promise((resolve) => {
		worker.onmessage = (event: MessageEvent<StepSounds>) => { worker.terminate(); resolve(event.data); };
		worker.onerror = (event) => { event.preventDefault(); worker.terminate(); resolve(synthesizeSteps()); };
	});
}
