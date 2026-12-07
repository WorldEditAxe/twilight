import type { Component } from 'svelte';

export type Project = 'spark' | 'nanite' | 'twilight';

export type SourceLang = 'ts' | 'js' | 'glsl' | 'c' | 'sh' | 'svelte' | 'json' | 'text';

export interface DemoSource {
	/** File name shown on the tab, e.g. "reef.ts" or "shaders/water.frag". */
	name: string;
	lang: SourceLang;
	code: string;
}

/** Props every live demo component receives. */
export interface DemoProps {
	/** True on the demo's own page (/demos/[id]); false when embedded in a project page. */
	full?: boolean;
}

export interface Demo {
	/** URL slug: /demos/<id>. Unique across projects. */
	id: string;
	project: Project;
	title: string;
	/** One line for cards. */
	tagline: string;
	/** A paragraph for the demo's page. */
	description: string;
	/** Short chips: API, architecture, size... */
	tags: string[];
	/** Rough download, shown before starting (e.g. "7 MB"). */
	weight?: string;
	/** A static image in /static used on cards (optional; cards fall back to an animated logo panel). */
	poster?: string;
	/** The live demo; omitted for demos that only run in the playground. */
	component?: () => Promise<{ default: Component<DemoProps> }>;
	/** The demo's source files, loaded on demand (use `?raw` imports). */
	sources: () => Promise<DemoSource[]>;
	/** Optional notes on requirements (WebGPU, JSPI, a desktop browser...). */
	requires?: string;
}

export const PROJECT_META: Record<Project, { name: string; href: string; color: string }> = {
	spark: { name: 'Spark Linux', href: '/spark', color: 'var(--color-spark)' },
	nanite: { name: 'Nanite', href: '/nanite', color: 'var(--color-nanite)' },
	twilight: { name: 'Twilight', href: '/', color: 'var(--color-twilight)' }
};
