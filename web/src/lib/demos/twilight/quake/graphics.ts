// The demo's graphics settings: a few presets over vkQuake's own console variables, plus the web build's post effects
// (ports/quake/patches/0003-post-effects.patch: r_bloom, r_sharpen, r_vignette, r_colorgrade) and its switch for the
// maps' coloured light (0004-lit-files-toggle.patch: r_litfiles). Applied as console commands; the render scale is
// a fixed fraction of the canvas that the user picks, never changed by the page on its own.

export interface Graphics {
	/** Texture filtering: Quake's nearest texels ('pixels'), or bilinear ('smooth'). vid_filter */
	filter: 'pixels' | 'smooth';
	/** Anisotropic filtering of the textures (the GPU's most, 16x here). vid_anisotropic */
	anisotropic: boolean;
	/** Multisample anti-aliasing: off or 4x (what WebGPU offers). vid_fsaa */
	msaa: 0 | 4;
	/** The scene's resolution, as a fraction of the canvas's (the menus and the status bar stay sharp). r_width, r_height */
	scale: 1 | 0.75 | 0.5 | 0.35;
	/** How a scaled scene is enlarged: whole pixels ('blocky') or Catmull-Rom ('smooth'). r_upscalefilter */
	upscale: 'blocky' | 'smooth';
	/** The 256-colour palette of the original game, dithered. vid_palettize */
	palette: boolean;
	/** Particles drawn as squares, as in the software renderer, or as round soft dots. r_particles */
	particles: 'square' | 'round';
	/** Smooth animation and movement of models (interpolated between the server's 10 Hz frames). r_lerpmodels, r_lerpmove, r_lerpturn */
	smooth: boolean;
	/** Underwater: the whole screen wobbles (1) or the view's field of view does (2). r_waterwarp */
	waterwarp: 1 | 2;
	/** Light from rockets, explosions and muzzle flashes. r_dynamic */
	dynamic: boolean;
	/** Ambient occlusion on the models (vkQuake's entity SSAO, a compute pass on subgroup operations). r_ssao */
	ssao: boolean;
	/** The maps' coloured light (.lit files, for maps that have them: the shareware's do not), from the next map loaded; off is the original white light. r_litfiles */
	coloured: boolean;
	/** Horizontal field of view in degrees (at 4:3; wider screens see more). fov */
	fov: number;
	/** The post effects, 0 to 1 each. */
	bloom: number;
	sharpen: number;
	vignette: number;
	grade: number;
}

export type PresetId = 'retro' | 'classic' | 'enhanced' | 'cinematic';

const CLASSIC: Graphics = {
	filter: 'pixels',
	anisotropic: true,
	msaa: 4,
	scale: 1,
	upscale: 'blocky',
	palette: false,
	particles: 'square',
	smooth: true,
	waterwarp: 1,
	dynamic: true,
	ssao: false,
	coloured: true,
	fov: 90,
	bloom: 0,
	sharpen: 0,
	vignette: 0,
	grade: 0
};

export const PRESETS: { id: PresetId; name: string; title: string; graphics: Graphics }[] = [
	{
		id: 'retro',
		name: 'Retro',
		title: 'Quake in 1996, as its software renderer drew it: half resolution, the 256-colour palette, no filtering, white light',
		graphics: { ...CLASSIC, anisotropic: false, msaa: 0, scale: 0.5, palette: true, smooth: false, coloured: false }
	},
	{
		id: 'classic',
		name: 'Classic',
		title: 'The demo as it was: vkQuake’s defaults, crisp texels, 4x MSAA, coloured light, no post effects',
		graphics: CLASSIC
	},
	{
		id: 'enhanced',
		name: 'Enhanced',
		title: 'Smooth filtered textures, ambient occlusion on the models, sharpening, a soft bloom on lights, a light colour grade, round particles, a wider view',
		graphics: { ...CLASSIC, filter: 'smooth', upscale: 'smooth', particles: 'round', waterwarp: 2, ssao: true, fov: 100, bloom: 0.45, sharpen: 0.6, vignette: 0.25, grade: 0.4 }
	},
	{
		id: 'cinematic',
		name: 'Cinematic',
		title: 'The original texels with ambient occlusion on the models, a strong bloom, colour grade and vignette',
		graphics: { ...CLASSIC, particles: 'round', ssao: true, fov: 95, bloom: 0.85, sharpen: 0.3, vignette: 0.6, grade: 0.85 }
	}
];

export const DEFAULT_PRESET: PresetId = 'classic';

export const presetOf = (g: Graphics): PresetId | null =>
	PRESETS.find((p) => (Object.keys(p.graphics) as (keyof Graphics)[]).every((k) => p.graphics[k] === g[k]))?.id ?? null;

/** The console commands for the settings, given the canvas's size (for the render scale). */
export function graphicsCommands(g: Graphics, width: number, height: number): string[] {
	const on = (b: boolean) => (b ? 1 : 0);
	const smooth = on(g.smooth);
	return [
		`vid_filter ${g.filter === 'pixels' ? 1 : 0}`,
		`vid_anisotropic ${on(g.anisotropic)}`,
		`vid_fsaa ${g.msaa}`,
		...scaleCommands(g, width, height),
		`r_upscalefilter ${g.upscale === 'smooth' ? 1 : 0}`,
		`vid_palettize ${on(g.palette)}`,
		`r_particles ${g.particles === 'square' ? 2 : 1}`,
		`r_lerpmodels ${smooth}; r_lerpmove ${smooth}; r_lerpturn ${smooth}`,
		`r_waterwarp ${g.waterwarp}`,
		`r_dynamic ${on(g.dynamic)}`,
		`r_ssao ${on(g.ssao)}`,
		`r_litfiles ${on(g.coloured)}`,
		`fov ${g.fov}`,
		`r_bloom ${g.bloom}; r_sharpen ${g.sharpen}; r_vignette ${g.vignette}; r_colorgrade ${g.grade}`
	];
}

/** The render size for the scale: -1 (the canvas's own) at full scale. */
export function scaleCommands(g: Graphics, width: number, height: number): string[] {
	if (g.scale === 1) return ['r_width -1; r_height -1'];
	return [`r_width ${Math.round(width * g.scale)}; r_height ${Math.round(height * g.scale)}`];
}

/** The viewer's last settings (kept in this browser only; any failure gives the default preset). */
const KEY = 'quake-graphics';
export function loadGraphics(): Graphics {
	try {
		const saved = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Partial<Graphics> | null;
		if (saved && typeof saved === 'object') return { ...CLASSIC, ...saved };
	} catch {
		/* no storage, or not ours */
	}
	return { ...CLASSIC };
}
export function saveGraphics(g: Graphics): void {
	try {
		localStorage.setItem(KEY, JSON.stringify(g));
	} catch {
		/* private window: not kept */
	}
}
