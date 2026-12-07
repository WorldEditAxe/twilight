import { base } from '#lib/base.ts';
import type { Demo } from './types';

/*
 * Screenshots of every demo, captured on a real GPU by scripts/thumbs.mjs (run it again to recapture):
 *   static/thumbs/<id>.webp        960×540, the poster
 *   static/thumbs/<id>-480.webp    480×270, for small cards
 *   static/thumbs/<id>-<n>.webp    480×270 stills, cross-faded as a preview on hover (n = 1..frames)
 * Kept here rather than in each demo's folder, so that the demos' own files stay theirs.
 */
export const THUMBS: Record<string, { frames: number }> = {
	horai: { frames: 3 },
	'autumn-river': { frames: 3 },
	'neon-rain': { frames: 3 },
	'coral-reef': { frames: 3 },
	filament: { frames: 3 },
	quake: { frames: 3 },
	rbdoom3: { frames: 3 },
	glmark2: { frames: 3 },
	vkmark: { frames: 3 },
	ioq3: { frames: 3 },
	prboom: { frames: 3 }
};

export interface Thumbs {
	poster: string;
	small: string;
	frames: string[];
}

export function thumbsFor(id: string): Thumbs | null {
	const t = THUMBS[id];
	if (!t) return null;
	return {
		poster: `${base}/thumbs/${id}.webp`,
		small: `${base}/thumbs/${id}-480.webp`,
		frames: Array.from({ length: t.frames }, (_, i) => `${base}/thumbs/${id}-${i + 1}.webp`)
	};
}

/** The demo with its captured poster, unless it names one of its own. */
export const withThumbs = (demo: Demo): Demo =>
	demo.poster || !THUMBS[demo.id] ? demo : { ...demo, poster: `${base}/thumbs/${demo.id}.webp` };
