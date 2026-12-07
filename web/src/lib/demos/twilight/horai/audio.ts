/**
 * Hōrai — procedural WebAudio soundscape (no samples: everything is synthesized).
 *
 * Graph:
 *
 *   spatial + garden voices ─┬────────────────► air ─► medium ─► master ─► compressor ─► out
 *                            └► wet ─► convolver ─┘     ▲         ▲
 *   the second island's machines ► town ────────────────┘         │
 *   underwater bed, bubbles ──────────────────────────────────────┤
 *   pad, cosmic wind, dome hum, shimmer, rumbles ─┬► space ─► spaceMedium
 *                                                 └► far ─► hall ─┘ (into `space`)
 *
 *   master   fade-in / mute.
 *   medium   lowpass, 20 kHz in air, ~500 Hz with the head under water.
 *   air      follows `inside`: the garden fades out in vacuum.
 *   wet      reverb send bus into a synthetic 1.8 s stereo impulse (returns into `air`).
 *   space    the bed under the garden: it is what is left in vacuum. Its level follows the mix (quiet near the house
 *            and the lake, growing towards the island's rim, full outside the domes); muffled under water.
 *   far      send into `hall`, a second convolver with a dark 6.5 s impulse: the size of the place.
 *
 * Steady layers (looped noise buffers and oscillators; about 100 nodes in all, most of them oscillators and gains):
 *   wind      tree panner ◄ pink → lowpass "body" + pink → 2–7 kHz band-pass "leaves";
 *             plus a non-spatial stereo bed. Gain and cutoff follow `gust`.
 *   waterfall panner ◄ pink → highpass 500 → lowpass 6 k, plus a low rumble.
 *   under     brown noise → lowpass, fades in under water, straight to master.
 *   pad       five voices a detuned fifth apart over a 48.6 Hz fundamental (so: fifths and ninths, none of them
 *             pure), each a pair of oscillators with a few soft harmonics, one per ear, beating slowly against each
 *             other. Every voice swells and recedes by itself over tens of seconds (periods with no common multiple)
 *             and drifts a few cents, and the sum goes through a slowly swept lowpass; two resonant bands of noise
 *             breathe above it and deep noise lies under it. Mostly heard through the hall.
 *   cosmic    the wind between the worlds: stereo brown noise through a resonant lowpass that opens and closes in
 *             long swells, with a thin band of whistle on top.
 *   hum       the dome's field: two buzzing oscillators 0.11 Hz apart (the beat) and a fizz of noise, from a panner
 *             that slides over the skin of the nearest dome to the point closest to the listener.
 *   town      the second island: fluorescent tubes, a vending machine's compressor, an air conditioner's fan.
 *
 * One-shot voices, scheduled on the AudioContext clock from update() with a
 * 0.2 s look-ahead and released in `onended`:
 *   laps (shore panner), bird phrases (one panner per phrase), cricket bouts
 *   (three fixed panners), fūrin strikes, bubbles, splashes, swim strokes, and footsteps: each foot the walker
 *   puts down (camera.ts) sounds of what it lands on (STEPS below: grass, gravel, earth, sand, stone, boards, mats,
 *   tiles, concrete, asphalt, steel, shallow water, carpet, rubber), no two alike;
 *   in space: glassy tones, telemetry (bits of narrow-band noise), static crackle, whistlers (falling tones, as
 *   in VLF recordings of lightning), and every 30 to 90 s the rumble of an asteroid passing.
 *
 * Coordinates are passed through untouched: metres, y up, and WebAudio's
 * right-handed listener convention (forward/up vectors as given).
 */

export type Vec3 = [number, number, number];

export interface AudioPlaces {
	tree: Vec3; // canopy centre of the giant sakura (≈ 20 m above ground)
	canopyRadius: number;
	lake: Vec3; // lake centre at water level (y = 0)
	lakeRadius: number; // ≈ 16 m
	waterfall: Vec3; // where the stream falls off the island's edge
	house: Vec3;
	furin: Vec3; // the glass wind chime under the house's eave
	domes: { centre: Vec3; radius: number }[]; // the bubbles of air: their skins hum
	town?: Vec3; // the middle of the second island's street: its machines
}

/** The layers `solo()` can single out (for measurements). */
export type Layer = 'garden' | 'pad' | 'cosmic' | 'shimmer' | 'rumble' | 'hum' | 'town';
/** ... or 'space': the whole space bed (pad, cosmic wind, shimmer, rumbles, hum) without the garden and the town. */
export type Solo = Layer | 'space';
/** The one-shots of the space bed, which `trigger()` plays on demand. */
export type SpaceEvent = 'glass' | 'telemetry' | 'crackle' | 'whistler' | 'rumble';

export interface AudioFrame {
	time: number; // s
	dt: number;
	eye: Vec3;
	forward: Vec3;
	up: Vec3; // listener
	gust: number; // 0..1 wind strength right now (the same value sways the foliage)
	daylight: number; // 0 night .. 1 day
	underwater: boolean; // the listener's head is under the lake's surface
	swimming: boolean; // in the lake (at the surface or below)
	inside: number; // 1 inside the air of either island's dome .. 0 out in vacuum (the camera can fly outside)
	edge: number; // 0 in the middle of an island (the house, the lake) .. 1 at its rim and beyond
	speed: number; // the walker's horizontal speed in m/s (0 in the cinematic camera)
}

/** Overall level after the fade-in (the compressor only catches peaks). */
const MASTER = 1.5;
/** One-shot voices are scheduled this far ahead of the audio clock. */
const LOOKAHEAD = 0.2;
const FADE_IN = 2.0;
const TAU = Math.PI * 2;

type Rnd = () => number;

function mulberry32(seed: number): Rnd {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/** Clamp to 0..1; NaN becomes 0. */
function clamp01(x: number): number {
	return x > 0 ? (x < 1 ? x : 1) : 0;
}

function finite3(v: Vec3): boolean {
	return Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2]);
}

/** Paul Kellet's pink noise filter over white noise. */
function fillPink(d: Float32Array, rnd: Rnd): void {
	let b0 = 0;
	let b1 = 0;
	let b2 = 0;
	let b3 = 0;
	let b4 = 0;
	let b5 = 0;
	let b6 = 0;
	for (let i = 0; i < d.length; i++) {
		const w = rnd() * 2 - 1;
		b0 = 0.99886 * b0 + w * 0.0555179;
		b1 = 0.99332 * b1 + w * 0.0750759;
		b2 = 0.969 * b2 + w * 0.153852;
		b3 = 0.8665 * b3 + w * 0.3104856;
		b4 = 0.55 * b4 + w * 0.5329522;
		b5 = -0.7616 * b5 - w * 0.016898;
		d[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
		b6 = w * 0.115926;
	}
}

/** Leaky integrator: brown noise without the DC drift. */
function fillBrown(d: Float32Array, rnd: Rnd): void {
	let y = 0;
	for (let i = 0; i < d.length; i++) {
		y = (y + 0.02 * (rnd() * 2 - 1)) / 1.02;
		d[i] = y;
	}
}

/** A seamlessly looping noise buffer (the tail is cross-faded into the head), RMS ≈ 0.2. */
function makeNoise(
	ctx: BaseAudioContext,
	seconds: number,
	channels: number,
	kind: 'pink' | 'brown',
	rnd: Rnd
): AudioBuffer {
	const n = Math.floor(ctx.sampleRate * seconds);
	const f = Math.floor(ctx.sampleRate * 0.25);
	const buf = ctx.createBuffer(channels, n, ctx.sampleRate);
	const raw = new Float32Array(n + f);
	for (let c = 0; c < channels; c++) {
		if (kind === 'pink') fillPink(raw, rnd);
		else fillBrown(raw, rnd);
		const out = buf.getChannelData(c);
		let sum = 0;
		for (let i = 0; i < n; i++) {
			let s = raw[i] ?? 0;
			if (i < f) {
				const u = i / f;
				s = s * Math.sqrt(u) + (raw[n + i] ?? 0) * Math.sqrt(1 - u);
			}
			out[i] = s;
			sum += s * s;
		}
		const k = 0.2 / (Math.sqrt(sum / n) || 1);
		for (let i = 0; i < n; i++) {
			const s = (out[i] ?? 0) * k;
			out[i] = s > 1 ? 1 : s < -1 ? -1 : s;
		}
	}
	return buf;
}

/** Soft outdoor-ish impulse: decaying stereo noise whose highs die first, no slap at the onset. */
function makeImpulse(ctx: BaseAudioContext, rnd: Rnd): AudioBuffer {
	const sr = ctx.sampleRate;
	const n = Math.floor(sr * 1.8);
	const buf = ctx.createBuffer(2, n, sr);
	for (let c = 0; c < 2; c++) {
		const d = buf.getChannelData(c);
		let lp = 0;
		for (let i = 0; i < n; i++) {
			const t = i / sr;
			lp += (rnd() * 2 - 1 - lp) * (0.08 + 0.55 * Math.exp(-t * 3.2));
			const onset = Math.min(1, t / 0.012);
			const tail = Math.min(1, (n - i) / (sr * 0.05));
			d[i] = lp * onset * tail * Math.exp(-t * 3.8); // −60 dB at 1.8 s
		}
	}
	return buf;
}

/**
 * The hall the space bed sounds in: 6.5 s of stereo noise that blooms (no onset at all), darkens as it decays (the
 * lowpass closes from about 3 kHz to 500 Hz) and is 60 dB down at its end.
 */
function makeSpaceImpulse(ctx: BaseAudioContext, rnd: Rnd): AudioBuffer {
	const sr = ctx.sampleRate;
	const n = Math.floor(sr * 6.5);
	const buf = ctx.createBuffer(2, n, sr);
	const k = 48000 / sr;
	for (let c = 0; c < 2; c++) {
		const d = buf.getChannelData(c);
		let a = 0, b = 0;
		for (let i = 0; i < n; i++) {
			const t = i / sr;
			const open = Math.min(1, (0.06 + 0.36 * Math.exp(-t * 0.8)) * k);
			a += (rnd() * 2 - 1 - a) * open;
			b += (a - b) * open;
			const onset = Math.min(1, t / 0.09);
			const tail = Math.min(1, (n - i) / (sr * 0.2));
			d[i] = b * onset * onset * tail * Math.exp(-t * 0.82);
		}
	}
	return buf;
}

function setPannerPos(p: PannerNode, v: Vec3): void {
	if (!finite3(v)) return;
	if (p.positionX !== undefined) {
		p.positionX.value = v[0];
		p.positionY.value = v[1];
		p.positionZ.value = v[2];
	} else {
		p.setPosition(v[0], v[1], v[2]);
	}
}

function setListener(l: AudioListener, eye: Vec3, fwd: Vec3, up: Vec3): void {
	if (!finite3(eye) || !finite3(fwd) || !finite3(up)) return;
	if (l.positionX !== undefined) {
		l.positionX.value = eye[0];
		l.positionY.value = eye[1];
		l.positionZ.value = eye[2];
		l.forwardX.value = fwd[0];
		l.forwardY.value = fwd[1];
		l.forwardZ.value = fwd[2];
		l.upX.value = up[0];
		l.upY.value = up[1];
		l.upZ.value = up[2];
	} else {
		// Older Firefox / Safari.
		l.setPosition(eye[0], eye[1], eye[2]);
		l.setOrientation(fwd[0], fwd[1], fwd[2], up[0], up[1], up[2]);
	}
}

// -- footsteps ---------------------------------------------------------------------------------------------------------

/** What a foot can land on (the same names as surfaces.ts). */
export type StepSurface =
	| 'grass' | 'gravel' | 'dirt' | 'sand' | 'stone' | 'wood' | 'tatami' | 'tile' | 'concrete' | 'asphalt' | 'metal'
	| 'water' | 'carpet' | 'rubber';

/** One foot coming down (camera.ts Footstep): which side (-1 left, 1 right, 0 both), how hard, and for a landing how far the fall. */
export interface StepEvent {
	surface: StepSurface;
	side: number;
	effort: number;
	landing: number;
}

/**
 * How a step sounds on a surface. A footstep is three things in quick succession: the heel's impact (a thump: noise
 * through a lowpass, a few hundredths of a second), what the surface answers with (a hollow board, a ringing plate, a
 * hard click: resonant bands of the same noise), and what the sole does to it (a scuff of noise, or the surface's
 * loose grains shifting: many tiny bursts). Levels are linear gains; frequencies in Hz; times in seconds.
 */
interface StepRecipe {
	/** The impact: level, lowpass cutoff, decay. */
	thump: [number, number, number];
	/** Resonances excited by the impact: level, centre, Q, decay each. */
	bands?: [number, number, number, number][];
	/** Ringing partials (sines) for what keeps sounding after the foot has landed: level, frequency, decay each. */
	ring?: [number, number, number][];
	/** The sole's scuff: level, band centre, Q, attack, decay. */
	scuff?: [number, number, number, number, number];
	/** Loose material: how many grains, level, highpass, over how long, each grain's decay. */
	grains?: [number, number, number, number, number];
	/** A second, lighter contact as the foot rolls from heel to toe: its level against the first, and how much brighter. */
	toe?: [number, number];
	/** How much of it the room or the garden answers (the reverb send). */
	wet: number;
}

const STEPS: Record<StepSurface, StepRecipe> = {
	// Turf gives: a dull thud, then blades brushing the shoe.
	grass: { thump: [0.34, 250, 0.036], scuff: [0.085, 3400, 0.5, 0.022, 0.05], grains: [4, 0.05, 4200, 0.1, 0.012], wet: 0.1 },
	// Gravel: hardly any thud, all crunch: a dozen stones shifting against each other for a tenth of a second.
	gravel: { thump: [0.16, 320, 0.03], scuff: [0.12, 2300, 0.6, 0.004, 0.06], grains: [13, 0.3, 2400, 0.15, 0.009], toe: [0.6, 1.2], wet: 0.12 },
	// Trodden earth: firmer than turf, a dry scrape, a few crumbs.
	dirt: { thump: [0.38, 330, 0.034], scuff: [0.09, 1100, 0.7, 0.006, 0.045], grains: [3, 0.06, 2600, 0.07, 0.01], toe: [0.35, 1.3], wet: 0.1 },
	// Sand: the foot sinks; a long soft hiss and next to no impact.
	sand: { thump: [0.2, 190, 0.045], scuff: [0.15, 1700, 0.45, 0.03, 0.085], grains: [5, 0.04, 3200, 0.14, 0.014], wet: 0.06 },
	// Stone: a hard, short click with the grit under the sole.
	stone: { thump: [0.26, 520, 0.018], bands: [[0.3, 1750, 3, 0.016], [0.12, 3300, 4, 0.01]], grains: [2, 0.035, 3800, 0.05, 0.008], toe: [0.45, 1.25], wet: 0.2 },
	// Boards over a void (a veranda, a bridge): a hollow knock, the deck booming under it.
	wood: { thump: [0.3, 400, 0.04], bands: [[0.25, 185, 9, 0.085], [0.14, 690, 6, 0.035], [0.07, 1450, 5, 0.02]], toe: [0.5, 1.15], wet: 0.16 },
	// Tatami: woven rush over packed straw swallows nearly everything.
	tatami: { thump: [0.22, 165, 0.05], scuff: [0.045, 620, 0.6, 0.014, 0.05], wet: 0.05 },
	// Glazed tiles: a bright tick, and the room rings with it.
	tile: { thump: [0.22, 480, 0.018], bands: [[0.26, 2350, 4, 0.013], [0.1, 4100, 5, 0.008]], toe: [0.5, 1.2], wet: 0.34 },
	// Concrete: a dry, dead tap.
	concrete: { thump: [0.24, 400, 0.026], bands: [[0.13, 1250, 1.6, 0.018]], grains: [2, 0.03, 4000, 0.05, 0.008], toe: [0.4, 1.25], wet: 0.24 },
	// Asphalt: duller than concrete, with grit rolling under the sole.
	asphalt: { thump: [0.32, 340, 0.03], scuff: [0.08, 1900, 0.6, 0.005, 0.04], grains: [4, 0.045, 3400, 0.07, 0.009], toe: [0.4, 1.2], wet: 0.14 },
	// Steel plate: a clank, then the plate's own notes (no two of them in tune) dying away.
	metal: {
		thump: [0.28, 330, 0.03], bands: [[0.2, 2600, 5, 0.04]],
		ring: [[0.075, 312, 0.24], [0.06, 547, 0.2], [0.045, 868, 0.15], [0.032, 1317, 0.11], [0.02, 2090, 0.07]], toe: [0.45, 1.1], wet: 0.3
	},
	// Ankle-deep water: a slosh, the splash falling back, a bubble or two.
	water: { thump: [0.2, 230, 0.05], scuff: [0.42, 1300, 0.7, 0.018, 0.13], grains: [7, 0.12, 2000, 0.28, 0.03], wet: 0.2 },
	// Carpet: a thud felt more than heard.
	carpet: { thump: [0.11, 150, 0.05], scuff: [0.03, 480, 0.6, 0.012, 0.045], wet: 0.03 },
	// A playground's rubber crumb: springy, close, a little squeak of the sole.
	rubber: { thump: [0.24, 270, 0.04], scuff: [0.05, 850, 1, 0.008, 0.04], wet: 0.06 }
};

/** An envelope of `count` grains over `dur` seconds, as a curve for setValueCurveAtTime: each a spike that dies away in `decay`. */
function grainCurve(count: number, dur: number, decay: number, rnd: Rnd): Float32Array {
	const n = 160, curve = new Float32Array(n);
	for (let k = 0; k < count; k++) {
		// Most of the grains come early, as the weight comes down; stragglers after.
		const at = Math.pow(rnd(), 1.6) * dur * 0.85, level = 0.35 + 0.65 * rnd();
		for (let i = Math.floor((at / dur) * n); i < n; i++) {
			const e = level * Math.exp(-((i / n) * dur - at) / (decay * (0.6 + 0.8 * rnd())));
			if (e < 0.01) break;
			curve[i] = Math.max(curve[i] ?? 0, e);
		}
	}
	curve[0] = 0;
	curve[n - 1] = 0;
	return curve;
}

/**
 * Schedules one footstep at time t on any audio context (the live one, or an offline one for a test recording). Returns
 * the sources it started and every node it made, so that the caller can release them when they have ended.
 */
function synthStep(
	ctx: BaseAudioContext, pink: AudioBuffer, dry: AudioNode, wet: AudioNode | null, t: number, step: StepEvent, rnd: Rnd
): { sources: AudioScheduledSourceNode[]; nodes: AudioNode[] } {
	const sources: AudioScheduledSourceNode[] = [], nodes: AudioNode[] = [];
	const recipe = STEPS[step.surface] ?? STEPS.grass;
	const effort = clamp01(step.effort), landing = clamp01(step.landing);
	const make = <T extends AudioNode>(n: T, dest: AudioNode): T => {
		n.connect(dest);
		nodes.push(n);
		return n;
	};
	// Left foot, right foot: a little to either side; a landing in the middle.
	let out: AudioNode;
	if (typeof ctx.createStereoPanner === 'function') {
		const p = ctx.createStereoPanner();
		p.pan.value = step.side * 0.14;
		out = make(p, dry);
	} else out = make(ctx.createGain(), dry);
	if (wet) {
		const send = make(ctx.createGain(), wet);
		send.gain.value = recipe.wet;
		out.connect(send);
	}
	const noise = (dest: AudioNode, at: number, dur: number, rate: number) => {
		const src = ctx.createBufferSource();
		src.buffer = pink;
		src.playbackRate.value = rate;
		src.connect(dest);
		src.start(at, rnd() * Math.max(0, pink.duration - dur * rate - 0.05), dur * rate);
		sources.push(src);
	};
	const filter = (type: BiquadFilterType, freq: number, q: number, dest: AudioNode): BiquadFilterNode => {
		const f = make(ctx.createBiquadFilter(), dest);
		f.type = type;
		f.frequency.value = Math.min(freq, ctx.sampleRate * 0.45);
		f.Q.value = q;
		return f;
	};
	/** A gain that jumps to `peak` at `at` (over `attack`) and dies away with time constant `decay`. */
	const hit = (dest: AudioNode, at: number, peak: number, attack: number, decay: number): GainNode => {
		const a = make(ctx.createGain(), dest);
		a.gain.value = 0;
		a.gain.setValueAtTime(0, at);
		a.gain.linearRampToValueAtTime(peak, at + attack);
		a.gain.setTargetAtTime(0, at + attack, decay);
		return a;
	};
	// No two steps alike: the weight on the foot, where on the sole it lands, what exactly is under it.
	const weight = (0.72 + 0.5 * rnd()) * (0.75 + 0.35 * effort) * (1 + 0.55 * landing);
	const tune = () => 0.86 + 0.28 * rnd();

	const contact = (at: number, level: number, bright: number) => {
		const [tl, tf, td] = recipe.thump;
		noise(filter('lowpass', tf * tune() * bright * (1 - 0.25 * landing), 0.7, hit(out, at, tl * level * 2.2, 0.004, td * (1 + 0.6 * landing))), at, 0.35, 0.7 + 0.5 * rnd());
		for (const [bl, bf, bq, bd] of recipe.bands ?? [])
			noise(filter('bandpass', bf * tune() * bright, bq, hit(out, at, bl * level * 6 * Math.sqrt(bq), 0.002, bd)), at, bd * 8 + 0.05, 0.8 + 0.4 * rnd());
		for (const [rl, rf, rd] of recipe.ring ?? []) {
			const osc = ctx.createOscillator();
			osc.frequency.value = rf * (0.94 + 0.12 * rnd());
			osc.connect(hit(out, at, rl * level * (0.5 + rnd()), 0.003, rd * (0.7 + 0.6 * rnd())));
			osc.start(at);
			osc.stop(at + rd * 7);
			sources.push(osc);
		}
		if (recipe.scuff) {
			const [sl, sf, sq, sa, sd] = recipe.scuff;
			const band = filter('bandpass', sf * tune() * bright, sq, hit(out, at + 0.004, sl * level * 3, sa, sd * (0.8 + 0.5 * rnd())));
			// (Water: the slosh falls in pitch as the splash drops back.)
			if (step.surface === 'water') band.frequency.exponentialRampToValueAtTime(sf * 0.4, at + 0.35);
			noise(band, at, sa + sd * 7 + 0.05, 0.85 + 0.4 * rnd());
		}
		if (recipe.grains) {
			const [gn, gl, gf, gd, gdecay] = recipe.grains;
			const count = Math.max(1, Math.round(gn * (0.6 + 0.8 * rnd()) * (1 + landing)));
			const amp = make(ctx.createGain(), out);
			amp.gain.value = 0;
			amp.gain.setValueCurveAtTime(grainCurve(count, gd, gdecay, rnd).map((x) => x * gl * level * 4), at + 0.003, gd);
			noise(filter('highpass', gf * tune(), 0.8, amp), at, gd + 0.05, 1 + 0.5 * rnd());
		}
	};

	contact(t, weight, 1);
	// Heel, then toe: at a walk the ball of the foot follows the heel; at a run the foot lands flat.
	if (recipe.toe && !landing && effort < 0.75) contact(t + 0.075 + 0.05 * rnd() - 0.035 * effort, weight * recipe.toe[0] * (0.7 + 0.6 * rnd()), recipe.toe[1]);
	if (step.surface === 'water')
		for (let i = 1 + Math.floor(rnd() * 2.5); i > 0; i--) {
			const osc = ctx.createOscillator(), at = t + 0.07 + rnd() * 0.25, f = 340 + rnd() * 380, d = 0.04 + 0.05 * rnd();
			osc.frequency.setValueAtTime(f, at);
			osc.frequency.exponentialRampToValueAtTime(f * (2 + rnd()), at + d);
			osc.connect(hit(out, at, 0.05 * weight, d * 0.3, d * 0.3));
			osc.start(at);
			osc.stop(at + d * 2.5);
			sources.push(osc);
		}
	if (landing) {
		// Both feet and the body's weight: the second foot a moment after the first, and a deep thud under them.
		contact(t + 0.022 + 0.02 * rnd(), weight * 0.8, 0.9);
		const osc = ctx.createOscillator();
		osc.frequency.setValueAtTime(105, t);
		osc.frequency.exponentialRampToValueAtTime(46, t + 0.13);
		osc.connect(hit(out, t, (step.surface === 'water' ? 0.12 : 0.28) * (0.4 + 0.6 * landing), 0.006, 0.05));
		osc.start(t);
		osc.stop(t + 0.3);
		sources.push(osc);
	}
	return { sources, nodes };
}

interface Band {
	filter: BiquadFilterNode;
	amp: GainNode;
}

interface Graph {
	ctx: AudioContext;
	/** The last node before the speakers (the compressor): measurements tap it. */
	out: AudioNode;
	master: GainNode;
	air: GainNode;
	medium: BiquadFilterNode;
	wet: GainNode;
	pink: AudioBuffer;
	windBody: Band;
	windLeaf: Band;
	windBed: Band;
	lakePanner: PannerNode;
	furinPanner: PannerNode;
	underBed: GainNode;
	/** The space bed's bus and its own "medium" (muffled under water). */
	space: GainNode;
	spaceMedium: BiquadFilterNode;
	brown: AudioBuffer;
	pad: GainNode;
	padFilter: BiquadFilterNode;
	padVoices: PadVoice[];
	breath: Band[];
	cosmicLow: Band;
	cosmicHigh: Band;
	shimmer: GainNode;
	rumble: GainNode;
	hum: GainNode;
	humPanner: PannerNode;
	town: GainNode | null;
	/** Looping sources and oscillators that live as long as the graph. */
	steady: AudioScheduledSourceNode[];
}

/** One voice of the pad: an oscillator for each ear, and how it drifts. */
interface PadVoice {
	oscs: [OscillatorNode, OscillatorNode];
	amps: [GainNode, GainNode];
	level: number;
	period: number; // s, of its swell
	phase: number;
}

/**
 * The pad's voices: [Hz, level, the period of its swell in s]. Each is a slightly narrow fifth above the one before,
 * so the stack spells fifths and ninths that never quite lock; the upper ones carry it on small speakers.
 */
const PAD: ReadonlyArray<readonly [number, number, number]> = [
	[48.6, 0.8, 61.3],
	[72.7, 0.85, 43.9],
	[109.6, 0.8, 29.7],
	[163.9, 0.6, 37.1],
	[246.4, 0.4, 23.3]
];

/** The nodes of a one-shot voice; they are disconnected when its last source ends. */
interface Voice {
	nodes: AudioNode[];
	pending: number;
}

interface Cricket {
	panner: PannerNode;
	freq: number;
	pulses: number; // per chirp
	pulseLen: number;
	pulsePeriod: number;
	chirpGap: number;
	next: number;
}

interface Perch {
	pos: Vec3;
	species: 0 | 1 | 2; // tseep, warble, bush warbler
	pitch: number;
}

/** [frequency Hz, relative level, decay s] of the fūrin's inharmonic partials. */
const FURIN_PARTIALS: ReadonlyArray<readonly [number, number, number]> = [
	[2100, 1.0, 2.6],
	[2104.5, 0.5, 2.3], // beats against the fundamental: glass shimmer
	[3300, 0.55, 2.0],
	[5300, 0.32, 1.5],
	[6600, 0.18, 1.1],
	[8800, 0.1, 0.8]
];

export class HoraiAudio {
	private readonly places: AudioPlaces;
	private readonly rnd: Rnd = mulberry32((Math.random() * 0xffffffff) >>> 0);
	private g: Graph | null = null;
	private startPromise: Promise<void> | null = null;
	private destroyed = false;
	private muted = false;
	private paused = false;

	private readonly live = new Set<AudioScheduledSourceNode>();
	private readonly targets = new Map<AudioParam, number>();
	private crickets: Cricket[] = [];
	private perches: Perch[] = [];
	private readonly lakePos: Vec3;

	// Generator clocks, in AudioContext time.
	private nextLap = 0;
	private nextBird = 0;
	private nextBubble = 0;
	private nextChime = 0;
	private nextSlow = 0;
	private nextDrift = 0;
	private nextSpark = 0;
	private nextWhistler = 0;
	private nextRumble = 0;
	private soloed: Solo | null = null;
	private readonly humPos: Vec3 = [0, 0, 0];
	/** Signed distance from the listener to the nearest dome's skin (negative inside), from the last frame. */
	private skin = -1e3;
	private stepPhase = 0.7;
	private stepSide = 1;
	private audible = true;
	private prevUnder: boolean | null = null;
	private prevSwim: boolean | null = null;

	constructor(places: AudioPlaces) {
		this.places = places;
		this.lakePos = [places.lake[0] + places.lakeRadius, places.lake[1], places.lake[2]];
	}

	/**
	 * For measurements (nobody can listen to a headless browser): records what goes to the speakers for `seconds`
	 * and resolves with the samples. `strike` rings the wind chime at that many seconds in, so that a recording made
	 * to check its level is sure to contain it.
	 */
	record(seconds: number, strike?: number): Promise<{ sampleRate: number; left: Float32Array; right: Float32Array }> {
		const g = this.g;
		if (!g) return Promise.reject(new Error('audio not started'));
		const { ctx } = g;
		const total = Math.floor(seconds * ctx.sampleRate);
		const left = new Float32Array(total), right = new Float32Array(total);
		const tap = ctx.createScriptProcessor(4096, 2, 2);
		const sink = ctx.createGain();
		sink.gain.value = 0;
		g.out.connect(tap);
		tap.connect(sink);
		sink.connect(ctx.destination);
		if (strike !== undefined) this.chime(g, ctx.currentTime + strike, 0.8);
		let at = 0;
		return new Promise((resolve) => {
			tap.onaudioprocess = (e) => {
				const l = e.inputBuffer.getChannelData(0), r = e.inputBuffer.getChannelData(1);
				const n = Math.min(l.length, total - at);
				left.set(l.subarray(0, n), at);
				right.set(r.subarray(0, n), at);
				at += n;
				if (at >= total) {
					tap.onaudioprocess = null;
					g.out.disconnect(tap);
					tap.disconnect();
					sink.disconnect();
					resolve({ sampleRate: ctx.sampleRate, left, right });
				}
			};
		});
	}

	/** For measurements: only this layer sounds (null: all of them again). Takes a second to settle. */
	solo(layer: Solo | null): void {
		this.soloed = layer;
	}

	/** For measurements: plays one of the space bed's one-shots `delay` seconds from now. */
	trigger(event: SpaceEvent, delay = 0.05): void {
		const g = this.g;
		if (!g || this.destroyed) return;
		const t = g.ctx.currentTime + Math.max(0.01, delay);
		if (event === 'glass') this.glass(g, t);
		else if (event === 'telemetry') this.telemetry(g, t);
		else if (event === 'crackle') this.crackle(g, t);
		else if (event === 'whistler') this.whistler(g, t);
		else this.asteroid(g, t);
	}

	private on(layer: Layer): number {
		const s = this.soloed;
		return s === null || s === layer || (s === 'space' && layer !== 'garden' && layer !== 'town') ? 1 : 0;
	}

	get started(): boolean {
		return this.g !== null;
	}

	/** Call from a user gesture (click). Creates/resumes the AudioContext, builds the graph, fades in. Safe to call twice. */
	start(): Promise<void> {
		if (this.destroyed) return Promise.resolve();
		const g = this.g;
		if (g) {
			// Already built: a second gesture only has to get the context running.
			if (!this.paused && g.ctx.state === 'suspended') return g.ctx.resume().catch(() => {});
			return Promise.resolve();
		}
		this.startPromise ??= this.begin();
		return this.startPromise;
	}

	private async begin(): Promise<void> {
		if (typeof window === 'undefined') return;
		const w = window as Window & { webkitAudioContext?: typeof AudioContext };
		const Ctor: typeof AudioContext | undefined = window.AudioContext ?? w.webkitAudioContext;
		if (!Ctor) return;
		let ctx: AudioContext;
		try {
			ctx = new Ctor({ latencyHint: 'balanced' });
		} catch {
			try {
				ctx = new Ctor();
			} catch {
				return;
			}
		}
		const g = this.build(ctx);
		this.g = g;
		const now = ctx.currentTime;
		this.nextSpark = now + 3 + this.rnd() * 4;
		this.nextWhistler = now + 9 + this.rnd() * 20;
		this.nextRumble = now + 14 + this.rnd() * 26;
		g.master.gain.setValueAtTime(0, now);
		if (!this.muted) g.master.gain.linearRampToValueAtTime(MASTER, now + FADE_IN);
		try {
			if (this.paused) await ctx.suspend();
			else if (ctx.state !== 'running') await ctx.resume();
		} catch {
			// Not allowed yet (no gesture): the next start() resumes it.
		}
	}

	private build(ctx: AudioContext): Graph {
		const P = this.places;
		const rnd = this.rnd;
		const steady: AudioScheduledSourceNode[] = [];

		const gain = (value: number, dest: AudioNode): GainNode => {
			const n = ctx.createGain();
			n.gain.value = value;
			n.connect(dest);
			return n;
		};
		const filter = (type: BiquadFilterType, freq: number, q: number, dest: AudioNode) => {
			const n = ctx.createBiquadFilter();
			n.type = type;
			n.frequency.value = freq;
			n.Q.value = q;
			n.connect(dest);
			return n;
		};
		// Different rates and offsets keep loops of the same buffer uncorrelated.
		const loop = (buffer: AudioBuffer, rate: number, dest: AudioNode): AudioBufferSourceNode => {
			const n = ctx.createBufferSource();
			n.buffer = buffer;
			n.loop = true;
			n.playbackRate.value = rate;
			n.connect(dest);
			n.start(0, rnd() * buffer.duration);
			steady.push(n);
			return n;
		};

		// Master bus.
		const comp = ctx.createDynamicsCompressor();
		comp.threshold.value = -16;
		comp.knee.value = 14;
		comp.ratio.value = 3.5;
		comp.attack.value = 0.012;
		comp.release.value = 0.3;
		comp.connect(ctx.destination);
		const master = gain(0, comp);
		const medium = filter('lowpass', 20000, 0.5, master);
		const air = gain(1, medium);
		const conv = ctx.createConvolver();
		conv.buffer = makeImpulse(ctx, rnd);
		conv.connect(air);
		const wet = gain(0.3, conv);

		const pink = makeNoise(ctx, 6, 1, 'pink', rnd);
		const pinkStereo = makeNoise(ctx, 7, 2, 'pink', rnd);
		const brown = makeNoise(ctx, 5, 1, 'brown', rnd);

		// Wind in the sakura, plus a wide bed that is everywhere.
		const treePanner = this.panner(ctx, P.tree, Math.max(1, P.canopyRadius), 1);
		treePanner.connect(air);
		const bodyGain = gain(0.15, treePanner);
		const bodyFilter = filter('lowpass', 400, 0.5, bodyGain);
		loop(pink, 0.83, bodyFilter);
		const leafGain = gain(0.04, treePanner);
		const leafFilter = filter('bandpass', 3400, 0.7, leafGain);
		loop(pink, 1.12, leafFilter);
		const bedGain = gain(0.05, air);
		const bedFilter = filter('lowpass', 420, 0.5, bedGain);
		loop(pinkStereo, 0.9, bedFilter);

		// Waterfall: hiss + faint rumble from one source.
		const fallPanner = this.panner(ctx, P.waterfall, 7, 1.3);
		fallPanner.connect(air);
		const hiss = filter('highpass', 500, 0.5, filter('lowpass', 6000, 0.5, gain(0.6, fallPanner)));
		const fall = loop(pink, 1.31, hiss);
		fall.connect(filter('lowpass', 110, 0.5, gain(0.45, fallPanner)));

		// Destinations of the one-shot voices.
		const lakePanner = this.panner(ctx, this.lakePos, 5, 1);
		lakePanner.connect(air);
		const furinPanner = this.panner(ctx, P.furin, 2.5, 1);
		furinPanner.connect(air);
		furinPanner.connect(wet);

		// Crickets at fixed spots in the grass around the lake (same spots every visit).
		const place = mulberry32(0x40a1);
		const kinds: ReadonlyArray<readonly [number, number, number, number, number]> = [
			[4600, 3, 0.016, 0.024, 0.28],
			[4150, 4, 0.018, 0.027, 0.38],
			[5050, 14, 0.011, 0.017, 0.9] // a longer trill
		];
		this.crickets = kinds.map(([freq, pulses, pulseLen, pulsePeriod, chirpGap]) => {
			const a = place() * TAU;
			const r = P.lakeRadius * (1.2 + 0.5 * place());
			const pos: Vec3 = [P.lake[0] + Math.cos(a) * r, P.lake[1] + 0.2, P.lake[2] + Math.sin(a) * r];
			const panner = this.panner(ctx, pos, 8, 1);
			panner.connect(air);
			return { panner, freq, pulses, pulseLen, pulsePeriod, chirpGap, next: 0 };
		});

		// Birds keep a perch for a while, like real ones.
		const species: ReadonlyArray<0 | 1 | 2> = [0, 0, 1, 1, 2];
		this.perches = species.map((s) => ({ pos: this.perchPos(), species: s, pitch: 0.9 + 0.2 * rnd() }));

		// ── The space bed. It ignores the air: this is what is left in vacuum. ──
		const spaceMedium = filter('lowpass', 20000, 0.5, master);
		const space = gain(0.4, spaceMedium);
		const hall = ctx.createConvolver();
		hall.buffer = makeSpaceImpulse(ctx, rnd);
		hall.connect(space);
		const far = gain(1, hall);

		// The pad. Every voice is two oscillators, one in each ear, a fraction of a hertz apart: the beat between
		// them is what makes it wide. A few soft harmonics instead of a pure sine give the lowpass something to sweep.
		const pad = gain(0.045, space);
		pad.connect(gain(1.6, far));
		const padFilter = filter('lowpass', 420, 0.6, pad);
		const ears = ctx.createChannelMerger(2);
		ears.connect(padFilter);
		const soft = ctx.createPeriodicWave(new Float32Array(7), new Float32Array([0, 1, 0.2, 0.09, 0.045, 0.02, 0.01]));
		const padVoices = PAD.map(([freq, level, period]): PadVoice => {
			const beat = 0.06 + 0.2 * rnd(); // Hz
			const ear = (input: number, f: number): [OscillatorNode, GainNode] => {
				const amp = ctx.createGain();
				amp.gain.value = 0;
				amp.connect(ears, 0, input);
				const osc = ctx.createOscillator();
				osc.setPeriodicWave(soft);
				osc.frequency.value = f;
				osc.connect(amp);
				osc.start();
				steady.push(osc);
				return [osc, amp];
			};
			const [lo, la] = ear(0, freq - beat / 2), [ro, ra] = ear(1, freq + beat / 2);
			return { oscs: [lo, ro], amps: [la, ra], level, period, phase: rnd() * TAU };
		});
		// Its breath: two narrow bands of noise that wander around the upper voices.
		const breath: Band[] = [0, 1].map((i) => {
			const amp = gain(0, pad);
			return { filter: filter('bandpass', i ? 500 : 330, 9, amp), amp };
		});
		const air2 = loop(pinkStereo, 0.61, breath[0]!.filter);
		air2.connect(breath[1]!.filter);
		// And the depth under it.
		const deep = loop(brown, 0.5, filter('lowpass', 80, 0.5, gain(1.1, pad)));

		// Underwater bed shares the brown source.
		const underBed = gain(0, master);
		deep.connect(filter('lowpass', 180, 0.7, underBed));

		// The cosmic wind: far lower and slower than the wind in the leaves.
		const brownStereo = makeNoise(ctx, 9, 2, 'brown', rnd);
		const cosmicLowGain = gain(0, space);
		cosmicLowGain.connect(far);
		const cosmicLowFilter = filter('lowpass', 140, 1.6, cosmicLowGain);
		loop(brownStereo, 0.8, cosmicLowFilter);
		const cosmicHighGain = gain(0, space);
		cosmicHighGain.connect(far);
		const cosmicHighFilter = filter('bandpass', 600, 2.2, cosmicHighGain);
		loop(pinkStereo, 0.43, cosmicHighFilter);

		// Buses of the one-shots: sparkle lives almost entirely in the hall, the rumbles mostly dry.
		const shimmer = gain(1, far);
		shimmer.connect(gain(0.35, space));
		const rumble = gain(1, space);
		rumble.connect(gain(0.3, far));

		// The dome's hum, on its skin: mains-like, the second harmonic strongest, two of them 0.11 Hz apart so that the
		// harmonics beat at different slow rates; and a fizz like a discharge.
		const humPanner = this.panner(ctx, [0, 0, 1e4], 6, 0.6);
		humPanner.connect(space);
		humPanner.connect(gain(0.4, far));
		const hum = gain(0, humPanner);
		const buzz = ctx.createPeriodicWave(new Float32Array(10), new Float32Array([0, 0.45, 1, 0.3, 0.5, 0.14, 0.28, 0.08, 0.12, 0.05]));
		for (const f of [50, 50.11]) {
			const osc = ctx.createOscillator();
			osc.setPeriodicWave(buzz);
			osc.frequency.value = f;
			osc.connect(hum);
			osc.start();
			steady.push(osc);
		}
		loop(pink, 0.97, filter('bandpass', 2900, 5, gain(0.5, hum)));

		// The second island's machines, in its air: the buzz of fluorescent tubes (a sawtooth at twice the mains
		// frequency, only its upper harmonics), a vending machine's compressor, an air conditioner's fan.
		let town: GainNode | null = null;
		if (P.town) {
			const townPanner = this.panner(ctx, P.town, 7, 1);
			townPanner.connect(medium);
			townPanner.connect(wet);
			town = gain(0, townPanner);
			const tube = ctx.createOscillator();
			tube.type = 'sawtooth';
			tube.frequency.value = 100;
			tube.connect(filter('bandpass', 2600, 0.9, gain(0.05, town)));
			tube.start();
			steady.push(tube);
			const compressor = ctx.createOscillator();
			compressor.setPeriodicWave(buzz);
			compressor.frequency.value = 49.6;
			compressor.connect(filter('lowpass', 380, 0.5, gain(0.1, town)));
			compressor.start();
			steady.push(compressor);
			loop(pink, 0.74, filter('bandpass', 430, 0.6, gain(0.5, town)));
		}

		return {
			ctx,
			out: comp,
			master,
			air,
			medium,
			wet,
			pink,
			windBody: { filter: bodyFilter, amp: bodyGain },
			windLeaf: { filter: leafFilter, amp: leafGain },
			windBed: { filter: bedFilter, amp: bedGain },
			lakePanner,
			furinPanner,
			underBed,
			space,
			spaceMedium,
			brown,
			pad,
			padFilter,
			padVoices,
			breath,
			cosmicLow: { filter: cosmicLowFilter, amp: cosmicLowGain },
			cosmicHigh: { filter: cosmicHighFilter, amp: cosmicHighGain },
			shimmer,
			rumble,
			hum,
			humPanner,
			town,
			steady
		};
	}

	/** Every rendered frame. Cheap. No-op before start(). */
	update(frame: AudioFrame): void {
		const g = this.g;
		if (!g || this.destroyed || g.ctx.state !== 'running') return;
		const ctx = g.ctx;
		const now = ctx.currentTime;
		const rnd = this.rnd;
		const P = this.places;
		const gust = clamp01(frame.gust);
		const day = clamp01(frame.daylight);
		const inside = clamp01(frame.inside);
		const edge = clamp01(frame.edge);
		const dt = Number.isFinite(frame.dt) ? Math.min(Math.max(frame.dt, 0), 0.25) : 0;
		const speed = Number.isFinite(frame.speed) ? frame.speed : 0;
		const audible = inside > 0.04; // no point in garden one-shots out in vacuum

		setListener(ctx.listener, frame.eye, frame.forward, frame.up);

		// Medium: air ↔ water.
		const under = frame.underwater;
		this.glide(g.medium.frequency, under ? 500 : 20000, now, 0.05);
		this.glide(g.wet.gain, under ? 0.08 : 0.3, now, 0.1);
		this.glide(g.underBed.gain, under ? 0.14 * this.on('garden') : 0, now, 0.15);
		const airLevel = Math.pow(inside, 1.5) * (under ? 0.8 : 1);
		this.glide(g.air.gain, airLevel * this.on('garden'), now, 0.1);
		this.glide(g.spaceMedium.frequency, under ? 320 : 20000, now, 0.05);

		// The dome's hum comes from the nearest point of the nearest dome's skin.
		if (finite3(frame.eye)) {
			let skin = Infinity;
			for (const dome of P.domes) {
				const x = frame.eye[0] - dome.centre[0], y = frame.eye[1] - dome.centre[1], z = frame.eye[2] - dome.centre[2];
				const r = Math.hypot(x, y, z);
				if (r < 1e-3 || Math.abs(r - dome.radius) >= Math.abs(skin)) continue;
				skin = r - dome.radius;
				const k = dome.radius / r;
				this.humPos[0] = dome.centre[0] + x * k;
				this.humPos[1] = dome.centre[1] + y * k;
				this.humPos[2] = dome.centre[2] + z * k;
			}
			if (Number.isFinite(skin)) {
				this.skin = skin;
				setPannerPos(g.humPanner, this.humPos);
			}
		}

		// Wind: gusts open the filters and bring the leaves up; a slow flutter keeps it alive.
		const gs = gust * (0.85 + 0.15 * Math.sin(now * 1.7 + 2 * Math.sin(now * 0.53)));
		this.glide(g.windBody.amp.gain, 0.15 + 0.6 * gs, now, 0.3);
		this.glide(g.windBody.filter.frequency, 350 + 900 * gs, now, 0.3);
		this.glide(g.windLeaf.amp.gain, 0.04 + 0.9 * Math.pow(gs, 1.4), now, 0.2);
		this.glide(g.windLeaf.filter.frequency, 3000 + 2200 * gs, now, 0.25);
		// (The bed is everywhere, so it is the one garden sound that has to be told to thin out towards the rim.)
		this.glide(g.windBed.amp.gain, (0.05 + 0.12 * gust) * (1 - 0.6 * edge), now, 0.4);
		this.glide(g.windBed.filter.frequency, 380 + 700 * gust, now, 0.4);

		// Laps come from the shore point nearest the listener.
		const dx = frame.eye[0] - P.lake[0];
		const dz = frame.eye[2] - P.lake[2];
		const d = Math.hypot(dx, dz);
		if (d > 0.5 && Number.isFinite(d)) {
			const k = Math.min(1, dt * 4);
			const lp = this.lakePos;
			lp[0] += (P.lake[0] + (dx / d) * P.lakeRadius - lp[0]) * k;
			lp[2] += (P.lake[2] + (dz / d) * P.lakeRadius - lp[2]) * k;
			setPannerPos(g.lakePanner, lp);
		}
		if (this.due(this.nextLap, now)) {
			const t = Math.max(this.nextLap, now + 0.01);
			if (audible) this.lap(g, t, 0.75 + 0.5 * gust);
			this.nextLap = t + 0.5 + rnd() * rnd() * 2.6;
		}

		// Birds by day.
		if (day > 0.08 && audible) {
			if (this.nextBird < now) this.nextBird = now + 0.5 + rnd() * 4;
			if (this.due(this.nextBird, now)) {
				const end = this.birdPhrase(g, this.nextBird, Math.pow(day, 0.7));
				this.nextBird = end + (2 + rnd() * 8) / (0.3 + 0.7 * day);
			}
		}

		// Insects by night.
		const night = 1 - day;
		if (night > 0.1 && audible) {
			for (const c of this.crickets) {
				if (c.next < now) c.next = now + 0.2 + rnd() * 3;
				if (this.due(c.next, now)) {
					const end = this.cricketBout(g, c, c.next, night);
					c.next = end + 0.8 + rnd() * rnd() * 6;
				}
			}
		}

		// Bubbles drifting past while submerged.
		if (under) {
			if (this.nextBubble < now) this.nextBubble = now + 0.2 + rnd();
			if (this.due(this.nextBubble, now)) {
				const v: Voice = { nodes: [], pending: 0 };
				const out = this.pan(g, v, rnd() * 1.4 - 0.7, g.master);
				let t = this.nextBubble;
				for (let i = 1 + Math.floor(rnd() * 4); i > 0; i--) {
					const f0 = 280 + rnd() * 260;
					this.blip(g, v, out, t, f0, f0 * (2 + rnd()), 0.05 + rnd() * 0.07, 0.03 + rnd() * 0.05);
					t += 0.05 + rnd() * 0.16;
				}
				this.nextBubble = t + 0.4 + rnd() * 2.4;
			}
		}

		// Entering the water.
		const swim = frame.swimming;
		if (this.prevUnder !== null && this.prevSwim !== null) {
			if (swim && !this.prevSwim) this.makeSplash(g, frame.eye, 0.7, now + 0.01);
			else if (under && !this.prevUnder) this.makeSplash(g, frame.eye, 0.35, now + 0.01);
		}
		this.prevUnder = under;
		this.prevSwim = swim;

		// Strokes in the lake. (Footsteps come from the walker itself, one for each foot it puts down: footstep().)
		this.audible = audible;
		if (swim && speed > 0.5 && audible) {
			this.stepPhase += Math.min(1.2, 0.5 + 0.2 * speed) * dt;
			if (this.stepPhase >= 1) {
				this.stepPhase %= 1;
				this.stepSide = -this.stepSide;
				this.stroke(g, now + 0.01);
			}
		} else {
			this.stepPhase = 0.7; // the first stroke comes soon after setting off
		}

		// The space bed's one-shots. They are heard everywhere (their bus follows the mix), so they always play.
		if (this.due(this.nextSpark, now)) {
			const t = Math.max(this.nextSpark, now + 0.01);
			const r = rnd();
			if (r < 0.55) this.glass(g, t);
			else if (r < 0.8) this.telemetry(g, t);
			else this.crackle(g, t);
			this.nextSpark = t + 2.5 + rnd() * 7;
		}
		if (this.due(this.nextWhistler, now)) {
			const t = Math.max(this.nextWhistler, now + 0.01);
			this.whistler(g, t);
			this.nextWhistler = t + 18 + rnd() * 34;
		}
		if (this.due(this.nextRumble, now)) {
			const t = Math.max(this.nextRumble, now + 0.01);
			this.nextRumble = t + this.asteroid(g, t) + 30 + rnd() * 60;
		}

		// 4 Hz: the slow life of the space bed. Nothing in it repeats: the periods have no common multiple.
		if (now >= this.nextDrift) {
			this.nextDrift = now + 0.25;
			const wave = (period: number, phase: number): number => 0.5 + 0.5 * Math.sin((now * TAU) / period + phase);
			// The mix: a third of the bed near the house and the lake, most of it at the rim, all of it in vacuum.
			const bed = (0.36 + 0.44 * Math.pow(edge, 1.5)) * inside + (1 - inside);
			this.glide(g.space.gain, bed * 0.3 * (under ? 0.5 : 1), now, 0.7);

			for (const v of g.padVoices) {
				this.glide(v.amps[0].gain, v.level * (0.3 + 0.7 * wave(v.period, v.phase)), now, 1);
				this.glide(v.amps[1].gain, v.level * (0.3 + 0.7 * wave(v.period * 1.1347, v.phase + 2.1)), now, 1);
				const cents = 13 * Math.sin((now * TAU) / (v.period * 2.718) + v.phase * 3);
				this.glide(v.oscs[0].detune, cents, now, 2);
				this.glide(v.oscs[1].detune, cents, now, 2);
			}
			this.glide(g.pad.gain, 0.045 * this.on('pad'), now, 0.3);
			this.glide(g.padFilter.frequency, 230 + 520 * wave(53.7, 1) * wave(89.3, 4), now, 1);
			const [b0, b1] = g.breath;
			if (b0 && b1) {
				this.glide(b0.filter.frequency, 300 + 130 * wave(67.1, 0.3), now, 1);
				this.glide(b0.amp.gain, 2.4 * Math.pow(wave(34.3, 2.2), 2), now, 1);
				this.glide(b1.filter.frequency, 470 + 260 * wave(41.9, 5), now, 1);
				this.glide(b1.amp.gain, 1.7 * Math.pow(wave(27.1, 0.9), 2), now, 1);
			}

			// The cosmic wind breathes: long swells, never the same length twice.
			const swell = Math.pow(wave(19.3, 0.5 + 1.7 * Math.sin(now / 31.7)), 1.6);
			const c = this.on('cosmic');
			this.glide(g.cosmicLow.amp.gain, c * (0.1 + 0.42 * swell), now, 1);
			this.glide(g.cosmicLow.filter.frequency, 85 + 260 * swell * (0.6 + 0.4 * wave(47.3, 3)), now, 1);
			const thin = Math.pow(wave(26.9, 2.4 + 1.3 * Math.sin(now / 43.1)), 3);
			this.glide(g.cosmicHigh.amp.gain, c * (0.012 + 0.11 * thin), now, 1);
			this.glide(g.cosmicHigh.filter.frequency, 420 + 520 * wave(71.3, 1.1), now, 1.5);

			this.glide(g.shimmer.gain, this.on('shimmer'), now, 0.2);
			this.glide(g.rumble.gain, this.on('rumble'), now, 0.2);

			// The hum: faint all along the rim, clear within some twenty metres of the skin (on either side of it),
			// and at its strongest when passing through.
			const s = this.skin;
			const near = 1 - (s < 0 ? clamp01(-s / 34) : clamp01(s / 22));
			const level = Math.max(0.3 * edge * edge * inside, near * near * (3 - 2 * near));
			this.glide(g.hum.gain, 0.085 * level * this.on('hum'), now, 0.5);

			// The second island's machines carry about as far as its streets do.
			if (g.town && P.town) {
				const d = Math.hypot(frame.eye[0] - P.town[0], frame.eye[1] - P.town[1], frame.eye[2] - P.town[2]);
				const reach = Number.isFinite(d) ? 1 - clamp01((d - 30) / 40) : 0;
				// A fluorescent tube's buzz is never quite steady.
				const flicker = 0.9 + 0.1 * Math.sin(now * 3.1 + 2 * Math.sin(now * 0.7));
				this.glide(g.town.gain, 0.7 * airLevel * reach * flicker * this.on('town'), now, 0.4);
			}
		}

		// 10 Hz housekeeping: the chime's dice.
		if (now >= this.nextSlow) {
			const elapsed = Math.min(0.5, now - this.nextSlow + 0.1);
			this.nextSlow = now + 0.1;

			// Strikes per second: rare in calm air, frequent in a strong gust.
			const p = (0.012 + 0.5 * gust * gust) * elapsed;
			if (audible && now >= this.nextChime && rnd() < p) {
				const r = rnd();
				const strikes = r < 0.6 ? 1 : r < 0.88 ? 2 : 3;
				let t = now + 0.02;
				let strength = 0.35 + 0.65 * rnd() * (0.4 + 0.6 * gust);
				for (let i = 0; i < strikes; i++) {
					this.chime(g, t, strength);
					t += 0.09 + rnd() * 0.22;
					strength *= 0.5 + 0.4 * rnd();
				}
				this.nextChime = t + 0.6;
			}
		}
	}

	/** A fish jumping / the player entering the water: a short splash at `at`, strength 0..1. */
	splash(at: Vec3, strength: number): void {
		const g = this.g;
		if (!g || this.destroyed || g.ctx.state !== 'running' || !finite3(at)) return;
		const s = clamp01(strength);
		if (s > 0) this.makeSplash(g, at, s, g.ctx.currentTime + 0.01);
	}

	/** Smooth ramp, not a click. */
	setMuted(muted: boolean): void {
		this.muted = muted;
		const g = this.g;
		if (!g || this.destroyed) return;
		const p = g.master.gain;
		const now = g.ctx.currentTime;
		// Take over from the fade-in (or an earlier ramp) at its current value.
		if (typeof p.cancelAndHoldAtTime === 'function') {
			p.cancelAndHoldAtTime(now);
		} else {
			const v = p.value;
			p.cancelScheduledValues(now);
			p.setValueAtTime(v, now);
		}
		p.setTargetAtTime(muted ? 0 : MASTER, now, 0.12);
	}

	/** Suspend/resume when the demo is paused (offscreen). */
	setPaused(paused: boolean): void {
		this.paused = paused;
		const g = this.g;
		if (!g || this.destroyed) return;
		if (paused && g.ctx.state === 'running') void g.ctx.suspend().catch(() => {});
		else if (!paused && g.ctx.state === 'suspended') void g.ctx.resume().catch(() => {});
	}

	/** Stops everything and closes the context. */
	destroy(): void {
		if (this.destroyed) return;
		this.destroyed = true;
		const g = this.g;
		this.g = null;
		this.targets.clear();
		this.crickets = [];
		this.perches = [];
		if (!g) return;
		const stopAll = (): void => {
			for (const s of [...g.steady, ...this.live]) {
				s.onended = null;
				try {
					s.stop();
				} catch {
					// Already stopped.
				}
				s.disconnect();
			}
			this.live.clear();
			g.master.disconnect();
			if (g.ctx.state !== 'closed') void g.ctx.close().catch(() => {});
		};
		if (g.ctx.state === 'running' && typeof window !== 'undefined') {
			// A 60 ms fade so that stopping does not click.
			const now = g.ctx.currentTime;
			g.master.gain.cancelScheduledValues(now);
			g.master.gain.setTargetAtTime(0, now, 0.015);
			window.setTimeout(stopAll, 80);
		} else {
			stopAll();
		}
	}

	// ── helpers ────────────────────────────────────────────────────────────

	/** setTargetAtTime, skipped while the target has not really changed. */
	private glide(param: AudioParam, value: number, now: number, tc: number): void {
		const last = this.targets.get(param);
		if (last !== undefined && Math.abs(value - last) <= 0.004 * Math.max(Math.abs(value), 1e-4)) return;
		this.targets.set(param, value);
		param.setTargetAtTime(value, now, tc);
	}

	private due(next: number, now: number): boolean {
		return next < now + LOOKAHEAD;
	}

	private panner(ctx: AudioContext, pos: Vec3, ref: number, rolloff: number): PannerNode {
		const p = ctx.createPanner();
		p.panningModel = 'equalpower';
		p.distanceModel = 'inverse';
		p.refDistance = ref;
		p.rolloffFactor = rolloff;
		setPannerPos(p, pos);
		return p;
	}

	/** Registers a one-shot source: when the voice's last source ends, all its nodes are released. */
	private own(v: Voice, src: AudioScheduledSourceNode): void {
		v.pending++;
		this.live.add(src);
		src.onended = () => {
			src.onended = null;
			this.live.delete(src);
			src.disconnect();
			if (--v.pending <= 0) {
				for (const n of v.nodes) n.disconnect();
				v.nodes.length = 0;
			}
		};
	}

	private node<T extends AudioNode>(v: Voice, n: T, dest: AudioNode): T {
		n.connect(dest);
		v.nodes.push(n);
		return n;
	}

	/** A stretch of pink noise from a random place in the buffer. */
	private burst(g: Graph, v: Voice, dest: AudioNode, t: number, dur: number, rate: number): void {
		const src = g.ctx.createBufferSource();
		src.buffer = g.pink;
		src.playbackRate.value = rate;
		src.connect(dest);
		const room = Math.max(0, g.pink.duration - dur * rate - 0.05);
		src.start(t, this.rnd() * room, dur * rate);
		this.own(v, src);
	}

	/** Non-spatial left/right placement (plain gain where StereoPanner is missing). */
	private pan(g: Graph, v: Voice, value: number, dest: AudioNode): AudioNode {
		if (typeof g.ctx.createStereoPanner !== 'function') return this.node(v, g.ctx.createGain(), dest);
		const p = g.ctx.createStereoPanner();
		p.pan.value = value;
		return this.node(v, p, dest);
	}

	/** A bubble: a short sine chirp rising in pitch. */
	private blip(
		g: Graph,
		v: Voice,
		dest: AudioNode,
		t: number,
		f0: number,
		f1: number,
		dur: number,
		peak: number
	): void {
		const osc = g.ctx.createOscillator();
		const amp = this.node(v, g.ctx.createGain(), dest);
		amp.gain.value = 0;
		amp.gain.setValueAtTime(0, t);
		amp.gain.linearRampToValueAtTime(peak, t + dur * 0.2);
		amp.gain.linearRampToValueAtTime(0, t + dur);
		osc.frequency.setValueAtTime(f0, t);
		osc.frequency.exponentialRampToValueAtTime(f1, t + dur);
		osc.connect(amp);
		osc.start(t);
		osc.stop(t + dur + 0.01);
		this.own(v, osc);
	}

	/** A swell on a gain: 0 → peak → 0 over `dur`, with the peak `skew` (0..1) of the way through. */
	private swell(p: AudioParam, t: number, dur: number, peak: number, skew = 0.5, power = 2): void {
		const n = 48;
		const curve = new Float32Array(n);
		const e = Math.log(0.5) / Math.log(skew);
		for (let i = 1; i < n - 1; i++) curve[i] = peak * Math.pow(Math.sin(Math.PI * Math.pow(i / (n - 1), e)), power);
		p.value = 0;
		p.setValueCurveAtTime(curve, t, dur);
	}

	/** A looping stretch of noise for a long one-shot. */
	private longNoise(v: Voice, buffer: AudioBuffer, dest: AudioNode, t: number, dur: number, rate: number): void {
		const src = this.g!.ctx.createBufferSource();
		src.buffer = buffer;
		src.loop = true;
		src.playbackRate.value = rate;
		src.connect(dest);
		src.start(t, this.rnd() * buffer.duration);
		src.stop(t + dur);
		this.own(v, src);
	}

	// ── voices of the space bed ────────────────────────────────────────────

	/** A glassy tone somewhere far off: a pair of beating sines and an inharmonic overtone, slow to appear, long to go. */
	private glass(g: Graph, t: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const out = this.pan(g, v, rnd() * 1.8 - 0.9, g.shimmer);
		const notes = rnd() < 0.3 ? 2 : 1;
		let f = 1500 * Math.pow(4, rnd());
		for (let i = 0; i < notes; i++) {
			const attack = 0.05 + rnd() * rnd() * 0.9;
			const decay = 0.5 + rnd() * 1.4;
			const peak = 0.034 * (0.5 + 0.5 * rnd()) * Math.sqrt(2000 / f);
			const partials: [number, number, number][] = [[1, 1, 1], [1 + 0.0012 + 0.003 * rnd(), 0.6, 1], [2.76, 0.28, 0.45], [5.4, 0.1, 0.25]];
			for (const [ratio, level, life] of partials) {
				if (f * ratio > 15000) continue;
				const amp = this.node(v, ctx.createGain(), out);
				amp.gain.value = 0;
				amp.gain.setValueAtTime(0, t);
				amp.gain.linearRampToValueAtTime(peak * level, t + attack);
				amp.gain.setTargetAtTime(0, t + attack, decay * life);
				const osc = ctx.createOscillator();
				osc.frequency.value = f * ratio;
				osc.connect(amp);
				osc.start(t);
				osc.stop(t + attack + decay * life * 7);
				this.own(v, osc);
			}
			t += 0.3 + rnd() * 1.2;
			f *= rnd() < 0.5 ? 1.335 + 0.03 * rnd() : 0.66 + 0.02 * rnd();
		}
	}

	/**
	 * Telemetry from somewhere: a burst of bits, each a few hundredths of a second of very narrow-band noise at one
	 * of two frequencies (or silence); now and then a few quick rising chirps instead.
	 */
	private telemetry(g: Graph, t: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const out = this.pan(g, v, rnd() * 1.8 - 0.9, g.shimmer);
		const f0 = 1300 * Math.pow(3.2, rnd());
		if (rnd() < 0.3) {
			const n = 2 + Math.floor(rnd() * 4), dur = 0.07 + rnd() * 0.1, gap = dur * (1.3 + rnd());
			for (let i = 0; i < n; i++) this.blip(g, v, out, t + i * gap, f0, f0 * (1.5 + 0.6 * rnd()), dur, 0.02);
			return;
		}
		const f1 = f0 * (1.1 + 0.22 * rnd());
		const bits = 5 + Math.floor(rnd() * 14);
		const baud = 0.026 + rnd() * 0.05;
		const peak = 1.5 * (0.6 + 0.4 * rnd());
		const amp = this.node(v, ctx.createGain(), out);
		amp.gain.value = 0;
		amp.gain.setValueAtTime(0, t);
		const bp = this.node(v, ctx.createBiquadFilter(), amp);
		bp.type = 'bandpass';
		bp.Q.value = 30;
		bp.frequency.value = f0;
		for (let i = 0; i < bits; i++) {
			const at = t + i * baud;
			bp.frequency.setValueAtTime(rnd() < 0.5 ? f0 : f1, at);
			amp.gain.setTargetAtTime(i === 0 || rnd() < 0.72 ? peak : 0, at, 0.003);
		}
		amp.gain.setTargetAtTime(0, t + bits * baud, 0.004);
		this.burst(g, v, bp, t, bits * baud + 0.05, 1);
	}

	/** Static: a scatter of very short ticks of high-passed noise. */
	private crackle(g: Graph, t: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const out = this.pan(g, v, rnd() * 1.8 - 0.9, g.shimmer);
		const dur = 0.4 + rnd() * 1.5;
		const amp = this.node(v, ctx.createGain(), out);
		amp.gain.value = 0;
		amp.gain.setValueAtTime(0, t);
		const hp = this.node(v, ctx.createBiquadFilter(), amp);
		hp.type = 'bandpass';
		hp.Q.value = 0.8;
		hp.frequency.value = 2500 + rnd() * 3500;
		const ticks: number[] = [];
		for (let i = 6 + Math.floor(rnd() * 22); i > 0; i--) ticks.push(t + rnd() * rnd() * dur);
		ticks.sort((a, b) => a - b);
		for (const at of ticks) {
			amp.gain.setValueAtTime(0.25 * (0.2 + 0.8 * rnd() * rnd()), at);
			amp.gain.setTargetAtTime(0, at, 0.0015 + rnd() * 0.005);
		}
		this.burst(g, v, hp, t, dur + 0.1, 1.3);
	}

	/**
	 * A whistler: a tone that falls from several kilohertz to about one, fast at first and then ever more slowly
	 * (lightning's radio pulse after its low frequencies have fallen behind the high ones along a field line).
	 */
	private whistler(g: Graph, t: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const side = rnd() < 0.5 ? -1 : 1;
		const f0 = 4500 + rnd() * 4000, f1 = 650 + rnd() * 800;
		const dur = 1.6 + rnd() * 2.6;
		const sharp = 3 + rnd() * 4;
		const n = 64;
		const fall = new Float32Array(n);
		for (let i = 0; i < n; i++) fall[i] = f1 + (f0 - f1) / Math.pow(1 + sharp * (i / (n - 1)), 2);
		const echoes = rnd() < 0.4 ? 2 : 1;
		for (let i = 0; i < echoes; i++) {
			const at = t + i * (0.5 + rnd() * 0.6);
			const out = this.pan(g, v, side * (i ? -0.5 : 0.7) * (0.5 + 0.5 * rnd()), g.shimmer);
			const amp = this.node(v, ctx.createGain(), out);
			this.swell(amp.gain, at, dur, (i ? 0.011 : 0.026) * (0.6 + 0.4 * rnd()), 0.3, 1.5);
			const osc = ctx.createOscillator();
			osc.frequency.value = f0;
			osc.frequency.setValueCurveAtTime(fall, at, dur);
			osc.connect(amp);
			osc.start(at);
			osc.stop(at + dur + 0.02);
			this.own(v, osc);
		}
	}

	/**
	 * An asteroid passing: 6 to 12 s of rumble that rises and falls and crosses from one side to the other. Three
	 * parts: brown noise under a lowpass that opens as it comes near, a sub-bass tone that sinks as it goes by, and
	 * a low-mid band of noise that carries it on small speakers. Returns its length.
	 */
	private asteroid(g: Graph, t: number): number {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const dur = 6 + rnd() * 6;
		const size = 0.6 + 0.4 * rnd();
		const skew = 0.35 + 0.3 * rnd();
		const from = (rnd() < 0.5 ? -1 : 1) * (0.5 + 0.4 * rnd());
		const out = this.pan(g, v, from, g.rumble);
		if ('pan' in out) {
			const pan = (out as StereoPannerNode).pan;
			pan.setValueAtTime(from, t);
			pan.linearRampToValueAtTime(-from * (0.6 + 0.4 * rnd()), t + dur);
		}
		const peakAt = t + dur * skew;

		const low = this.node(v, ctx.createGain(), out);
		this.swell(low.gain, t, dur, 0.36 * size, skew, 2);
		const lp = this.node(v, ctx.createBiquadFilter(), low);
		lp.type = 'lowpass';
		lp.Q.value = 0.9;
		const top = 80 + rnd() * 80;
		lp.frequency.setValueAtTime(42, t);
		lp.frequency.exponentialRampToValueAtTime(top, peakAt);
		lp.frequency.exponentialRampToValueAtTime(38, t + dur);
		this.longNoise(v, g.brown, lp, t, dur, 0.7 + 0.5 * rnd());

		const sub = this.node(v, ctx.createGain(), out);
		this.swell(sub.gain, t, dur, 0.03 * size, skew, 3);
		const osc = ctx.createOscillator();
		const f = 27 + rnd() * 16;
		osc.frequency.setValueAtTime(f * 1.05, t);
		osc.frequency.linearRampToValueAtTime(f * 0.93, t + dur);
		osc.connect(sub);
		osc.start(t);
		osc.stop(t + dur + 0.02);
		this.own(v, osc);

		const mid = this.node(v, ctx.createGain(), out);
		this.swell(mid.gain, t, dur, 0.12 * size, skew, 3);
		const bp = this.node(v, ctx.createBiquadFilter(), mid);
		bp.type = 'bandpass';
		bp.Q.value = 0.9;
		const fm = 150 + rnd() * 110;
		bp.frequency.setValueAtTime(fm * 0.7, t);
		bp.frequency.linearRampToValueAtTime(fm, peakAt);
		bp.frequency.linearRampToValueAtTime(fm * 0.6, t + dur);
		this.longNoise(v, g.pink, bp, t, dur, 0.5 + 0.3 * rnd());
		return dur;
	}

	// ── voices ─────────────────────────────────────────────────────────────

	/** One soft lap against the shore: a slow swell of band-passed noise, drifting up in pitch. */
	private lap(g: Graph, t: number, level: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const dur = 0.7 + rnd() * 0.9;
		const peak = level * (0.35 + 0.5 * rnd());
		const amp = this.node(v, ctx.createGain(), g.lakePanner);
		amp.gain.value = 0;
		const n = 24;
		const curve = new Float32Array(n);
		const skew = 0.55 + 0.4 * rnd(); // rises faster than it recedes
		for (let i = 0; i < n; i++) {
			curve[i] = peak * Math.pow(Math.sin(Math.PI * Math.pow(i / (n - 1), skew)), 1.6);
		}
		curve[n - 1] = 0;
		amp.gain.setValueCurveAtTime(curve, t, dur);
		const bp = this.node(v, ctx.createBiquadFilter(), amp);
		bp.type = 'bandpass';
		bp.Q.value = 1.1 + rnd();
		const f = 320 + rnd() * 900;
		bp.frequency.setValueAtTime(f, t);
		bp.frequency.linearRampToValueAtTime(Math.min(1500, f * (1.2 + 0.5 * rnd())), t + dur);
		this.burst(g, v, bp, t, dur, 0.7 + 0.6 * rnd());
		// Now and then a little gloop of trapped air.
		if (rnd() < 0.22) {
			const f0 = 240 + rnd() * 200;
			this.blip(g, v, g.lakePanner, t + dur * (0.3 + 0.4 * rnd()), f0, f0 * 1.7, 0.06, 0.03 * level);
		}
	}

	/** Noise burst with a falling band-pass sweep, a low plop and a few bubbles. */
	private makeSplash(g: Graph, at: Vec3, s: number, t: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const out = this.node(v, this.panner(ctx, at, 3, 1), g.air);
		out.connect(g.wet);

		const dur = 0.9 + 0.6 * s;
		const amp = this.node(v, ctx.createGain(), out);
		amp.gain.value = 0;
		amp.gain.setValueAtTime(0, t);
		amp.gain.linearRampToValueAtTime(0.5 + 1.7 * s, t + 0.008);
		amp.gain.setTargetAtTime(0, t + 0.008, 0.09 + 0.13 * s);
		const bp = this.node(v, ctx.createBiquadFilter(), amp);
		bp.type = 'bandpass';
		bp.Q.value = 0.7;
		bp.frequency.setValueAtTime(1800 + 2600 * s, t);
		bp.frequency.exponentialRampToValueAtTime(350, t + 0.45 + 0.3 * s);
		this.burst(g, v, bp, t, dur, 0.9 + 0.3 * rnd());

		// The body of water closing: a short falling thump.
		const thump = ctx.createOscillator();
		const thumpAmp = this.node(v, ctx.createGain(), out);
		thumpAmp.gain.value = 0;
		thumpAmp.gain.setValueAtTime(0, t);
		thumpAmp.gain.linearRampToValueAtTime(0.3 * s, t + 0.012);
		thumpAmp.gain.exponentialRampToValueAtTime(0.0005, t + 0.16);
		thump.frequency.setValueAtTime(170, t);
		thump.frequency.exponentialRampToValueAtTime(60, t + 0.14);
		thump.connect(thumpAmp);
		thump.start(t);
		thump.stop(t + 0.18);
		this.own(v, thump);

		for (let i = 2 + Math.floor(s * 4); i > 0; i--) {
			const f0 = 300 + rnd() * 320;
			this.blip(g, v, out, t + 0.06 + rnd() * 0.45, f0, f0 * (2 + rnd()), 0.05 + rnd() * 0.06, 0.12 * s);
		}
	}

	/** A foot comes down (camera.ts says when, and on what): the sound of that step, of that surface. */
	footstep(step: StepEvent): void {
		const g = this.g;
		if (!g || this.destroyed || g.ctx.state !== 'running' || !this.audible) return;
		const { sources, nodes } = synthStep(g.ctx, g.pink, g.air, g.wet, g.ctx.currentTime + 0.012, step, this.rnd);
		const v: Voice = { nodes, pending: 0 };
		for (const src of sources) this.own(v, src);
	}

	/**
	 * For tests (nobody can listen to a headless browser): `count` steps on a surface, rendered offline exactly as
	 * footstep() plays them, every 0.5 s; the last one a landing if `landing` is given. Needs no running audio.
	 */
	async renderSteps(surface: StepSurface, count = 4, effort = 0.4, landing = 0): Promise<{ sampleRate: number; left: Float32Array; right: Float32Array }> {
		const rate = 48000, seconds = count * 0.5 + 0.6;
		const ctx = new OfflineAudioContext(2, Math.floor(rate * seconds), rate);
		const rnd = mulberry32(977 + surface.length * 131 + surface.charCodeAt(0));
		const pink = makeNoise(ctx, 4, 1, 'pink', rnd);
		for (let i = 0; i < count; i++)
			synthStep(ctx, pink, ctx.destination, null, 0.05 + i * 0.5, { surface, side: i % 2 ? 1 : -1, effort, landing: i === count - 1 ? landing : 0 }, rnd);
		const out = await ctx.startRendering();
		return { sampleRate: rate, left: out.getChannelData(0), right: out.getChannelData(1) };
	}

	/** A swimming stroke: a gentle swish of water. */
	private stroke(g: Graph, t: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const out = this.pan(g, v, this.stepSide * 0.3, g.air);
		const dur = 0.6 + rnd() * 0.2;
		const amp = this.node(v, ctx.createGain(), out);
		amp.gain.value = 0;
		amp.gain.setValueAtTime(0, t);
		amp.gain.linearRampToValueAtTime(0.4 + 0.25 * rnd(), t + 0.14);
		amp.gain.setTargetAtTime(0, t + 0.14, 0.11);
		const bp = this.node(v, ctx.createBiquadFilter(), amp);
		bp.type = 'bandpass';
		bp.Q.value = 0.9;
		const f = 550 + rnd() * 250;
		bp.frequency.setValueAtTime(f, t);
		bp.frequency.linearRampToValueAtTime(f * 2, t + 0.2);
		bp.frequency.linearRampToValueAtTime(f * 1.2, t + dur);
		this.burst(g, v, bp, t, dur, 0.8 + 0.3 * rnd());
		if (rnd() < 0.4) {
			const f0 = 320 + rnd() * 250;
			this.blip(g, v, out, t + 0.15 + rnd() * 0.2, f0, f0 * 2.2, 0.06, 0.04);
		}
	}

	/** One strike of the glass chime: inharmonic partials, each with its own decay. */
	private chime(g: Graph, t: number, strength: number): void {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const long = 0.75 + 0.4 * rnd();
		for (const [freq, level, decay] of FURIN_PARTIALS) {
			const dur = decay * long;
			const a = 0.11 * strength * level * (0.8 + 0.4 * rnd());
			const amp = this.node(v, ctx.createGain(), g.furinPanner);
			amp.gain.value = 0;
			amp.gain.setValueAtTime(0, t);
			amp.gain.linearRampToValueAtTime(a, t + 0.002);
			amp.gain.exponentialRampToValueAtTime(a * 0.001, t + dur);
			const osc = ctx.createOscillator();
			osc.frequency.value = freq * (1 + (rnd() - 0.5) * 0.004);
			osc.connect(amp);
			osc.start(t);
			osc.stop(t + dur + 0.02);
			this.own(v, osc);
		}
	}

	/** A bout of cricket chirps: one tone, gated into groups of short pulses. Returns its end time. */
	private cricketBout(g: Graph, c: Cricket, t0: number, level: number): number {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const v: Voice = { nodes: [], pending: 0 };
		const amp = this.node(v, ctx.createGain(), c.panner);
		amp.gain.value = 0;
		const peak = 0.06 * level * (0.7 + 0.3 * rnd());
		const chirps = c.pulses > 8 ? 1 + Math.floor(rnd() * 3) : 3 + Math.floor(rnd() * 8);
		let t = t0;
		for (let i = 0; i < chirps; i++) {
			for (let p = 0; p < c.pulses; p++) {
				const a = peak * (0.5 + (0.5 * (p + 1)) / c.pulses) * (0.9 + 0.2 * rnd());
				amp.gain.setValueAtTime(0, t);
				amp.gain.linearRampToValueAtTime(a, t + 0.004);
				amp.gain.linearRampToValueAtTime(a * 0.7, t + c.pulseLen * 0.7);
				amp.gain.linearRampToValueAtTime(0, t + c.pulseLen);
				t += c.pulsePeriod * (0.97 + 0.06 * rnd());
			}
			t += c.chirpGap * (0.85 + 0.3 * rnd());
		}
		const osc = ctx.createOscillator();
		osc.frequency.value = c.freq * (1 + (rnd() - 0.5) * 0.012);
		osc.connect(amp);
		osc.start(t0);
		osc.stop(t + 0.02);
		this.own(v, osc);
		return t;
	}

	private perchPos(): Vec3 {
		const P = this.places;
		const rnd = this.rnd;
		const a = rnd() * TAU;
		const r = P.canopyRadius * (0.3 + 0.9 * Math.sqrt(rnd()));
		return [
			P.tree[0] + Math.cos(a) * r,
			P.tree[1] + (rnd() - 0.6) * 0.6 * P.canopyRadius,
			P.tree[2] + Math.sin(a) * r
		];
	}

	/**
	 * One bird phrase from one sine: every note is a frequency curve (sweep, bend,
	 * vibrato) and an amplitude curve. Returns the phrase's end time.
	 */
	private birdPhrase(g: Graph, t0: number, level: number): number {
		const rnd = this.rnd;
		const ctx = g.ctx;
		const perch = this.perches[Math.floor(rnd() * this.perches.length)];
		if (!perch) return t0;
		if (rnd() < 0.15) perch.pos = this.perchPos(); // flew to another branch

		const v: Voice = { nodes: [], pending: 0 };
		const out = this.node(v, this.panner(ctx, perch.pos, 12, 0.8), g.air);
		out.connect(g.wet);
		const amp = this.node(v, ctx.createGain(), out);
		amp.gain.value = 0;
		const osc = ctx.createOscillator();
		osc.connect(amp);

		const L = 0.16 * level * (0.7 + 0.3 * rnd());
		let t = Math.max(t0, ctx.currentTime + 0.01);
		const note = (
			dur: number,
			f0: number,
			f1: number,
			peak: number,
			gap: number,
			bend = 0,
			vib = 0,
			vibHz = 0,
			swell = false
		): void => {
			const n = Math.max(8, Math.ceil(dur * 400));
			const fc = new Float32Array(n);
			const ac = new Float32Array(n);
			const ph = rnd() * TAU;
			const att = swell ? 0.12 : 0.2;
			const rel = swell ? 0.06 : 0.35;
			for (let i = 0; i < n; i++) {
				const u = i / (n - 1);
				fc[i] =
					f0 *
					Math.pow(f1 / f0, u) *
					(1 + bend * Math.sin(Math.PI * u)) *
					(1 + vib * Math.sin(ph + TAU * vibHz * u * dur));
				const e = Math.min(1, u / att, (1 - u) / rel);
				ac[i] = peak * e * e * (3 - 2 * e) * (swell ? 0.3 + 0.7 * u * u : 1 - 0.3 * u);
			}
			osc.frequency.setValueCurveAtTime(fc, t, dur);
			amp.gain.setValueCurveAtTime(ac, t, dur);
			t += dur + gap;
		};

		const p = perch.pitch;
		if (perch.species === 0) {
			// Tseep: one to three thin, falling chirps.
			const f = 7600 * p;
			for (let i = 1 + Math.floor(rnd() * 3); i > 0; i--) {
				const f0 = f * (0.97 + 0.06 * rnd());
				note(0.05 + rnd() * 0.05, f0, f0 * (0.74 + 0.08 * rnd()), L * 0.6, 0.09 + rnd() * 0.17, 0.04);
			}
		} else if (perch.species === 1) {
			// Warble: three to six quick notes hopping around a centre pitch.
			const base = 3200 * p;
			for (let i = 3 + Math.floor(rnd() * 4); i > 0; i--) {
				const fa = base * (0.8 + 0.5 * rnd());
				const fb = fa * (rnd() < 0.5 ? 0.75 + 0.15 * rnd() : 1.15 + 0.25 * rnd());
				note(
					0.06 + rnd() * 0.09,
					fa,
					fb,
					L * (0.55 + 0.45 * rnd()),
					0.03 + rnd() * 0.06,
					(rnd() - 0.5) * 0.16,
					0.01,
					28
				);
			}
		} else {
			// Japanese bush warbler: "hoo…" swelling whistle, then "ho-ke-kyo".
			const f = 1650 * p;
			note(0.75 + rnd() * 0.5, f * 0.99, f * 1.012, L, 0.035, 0, 0.004, 6, true);
			note(0.07, f * 1.3, f * 1.45, L, 0.02);
			note(0.1, f * 2.35, f * 2.0, L, 0.02, 0.12);
			note(0.17, f * 1.9, f * 1.05, L * 0.9, 0.02, 0.05);
		}

		osc.start(t0);
		osc.stop(t + 0.03);
		this.own(v, osc);
		return t;
	}
}
